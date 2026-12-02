import boto3
import numpy as np
import pandas as pd
import pytest
from moto import mock_aws

from alpha_edge.market.build_silver_usd_v3 import POLICY, convert, prepare_rates, run
from alpha_edge.market.lakehouse_v3.storage import put_json, put_parquet, verified_frame


def official_rates():
    return prepare_rates(
        pd.DataFrame(
            [
                {"currency": currency, "date": date, provider: rate, "yahoo": 99.0}
                for currency, provider in POLICY["providers"].items()
                for date, rate in [("2024-01-05", 1.0), ("2024-01-08", 2.0), ("2024-01-09", 3.0)]
            ]
        )
    )


def sample(currency="EUR", symbol="DB1.DE"):
    days = ["2024-01-05", "2024-01-08", "2024-01-09", "2024-01-16"]
    frame = pd.DataFrame(
        {
            "asset_id": "test",
            "provider_symbol": symbol,
            "session_date": days,
            "currency_original": currency,
            "production_eligible": False,
            "candidate_expected_session": True,
            "candidate_origin": "bronze",
            "historical_quarantine": False,
            "candidate_total_return": [np.nan, 0.1, 0.1, 0.1],
            "candidate_price_return": [np.nan, 0.1, 0.1, 0.1],
            "candidate_reference_return": [np.nan, 0.1, 0.1, 0.1],
        }
    )
    for col in ("open", "high", "low", "close", "segment_adjusted_close", "adjusted_close"):
        frame[f"candidate_{col}"] = [100, 110, 121, 133.1]
    calendar = frame[["asset_id", "session_date"]].copy()
    calendar["ohlc_eligible"] = True
    calendar["scheduled_market_close_utc"] = [d + "T16:30:00+00:00" for d in days]
    return frame, calendar


def test_official_policy_asof_and_no_stale_conversion():
    frame, calendar = sample()
    result = convert(frame, calendar, official_rates(), asset_id="test")
    pd.testing.assert_frame_equal(result[frame.columns], frame)
    assert result.usd_eod_close.iloc[1] == 220
    assert result.usd_eod_total_return.iloc[1] == pytest.approx(1.2)
    assert result.usd_close_close.iloc[1] == 110
    assert result.usd_close_fx_status.iloc[1] == "prior_reference"
    assert result.usd_close_fx_age_days.iloc[1] == 3
    assert result.usd_close_close.iloc[2] == 242
    assert result.usd_eod_fx_status.iloc[3] == "stale_reference"
    assert np.isnan(result.usd_eod_total_return.iloc[3])
    assert result.usd_close_fx_status.iloc[0] == "before_reference_coverage"
    assert not result.usd_observation_time_verified.any()


def test_quarantine_boundary_and_usd_identity():
    frame, calendar = sample("USD", "SPY")
    frame.loc[1, "historical_quarantine"] = True
    frame.loc[3, "candidate_residual_boundary_review"] = True
    result = convert(frame, calendar, official_rates(), asset_id="test")
    assert result.usd_eod_close.iloc[0] == 100
    assert np.isnan(result.usd_eod_close.iloc[1])
    assert result.usd_eod_total_return.isna().all()
    assert result.usd_eod_fx_rate.eq(1).all()


@pytest.mark.parametrize(
    "currency,symbol,status", [("GBP", "TEST.L", "unsupported_currency"), ("USD", "USDJPY=X", "fx_instrument_excluded")]
)
def test_unsupported_or_fx_instrument(currency, symbol, status):
    frame, calendar = sample(currency, symbol)
    result = convert(frame, calendar, official_rates(), asset_id="test")
    assert result.usd_eod_fx_status.eq(status).all()
    assert result.usd_eod_close.isna().all()


def test_missing_scheduled_close_and_missing_local_return():
    frame, calendar = sample()
    calendar.loc[1, "scheduled_market_close_utc"] = None
    frame.loc[2, "candidate_total_return"] = np.nan
    result = convert(frame, calendar, official_rates(), asset_id="test")
    assert result.usd_close_fx_status.iloc[1] == "missing_cutoff"
    assert np.isnan(result.usd_close_total_return.iloc[2])
    assert np.isnan(result.usd_eod_total_return.iloc[2])
    assert result.usd_eod_segment_id.iloc[1] != result.usd_eod_segment_id.iloc[2]


@mock_aws
def test_s3_pinned_candidate_dry_run_and_immutable_output():
    s3 = boto3.client("s3", region_name="us-east-1")
    bucket = "test-alpha-edge"
    s3.create_bucket(Bucket=bucket)
    frame, calendar = sample()
    source = put_parquet(s3, bucket, "market/lake_v3/silver/test/local.parquet", frame)
    cal = put_parquet(s3, bucket, "market/lake_v3/silver/test/calendar.parquet", calendar)
    rate_frame = pd.DataFrame(
        [
            {"currency": currency, "date": date, provider: rate}
            for currency, provider in POLICY["providers"].items()
            for date, rate in [("2024-01-05", 1.0), ("2024-01-08", 2.0)]
        ]
    )
    rate_ref = put_parquet(s3, bucket, "market/lake_v3/silver/test/rates.parquet", rate_frame)
    audit = put_json(
        s3,
        bucket,
        "market/lake_v3/silver/test/fx.json",
        {
            "schema": "alpha_edge_fx_reference_audit_v1",
            "production_eligible": False,
            "rates": rate_ref,
            "currencies": {
                currency: {"source_evidence": {provider: {"source": "fixture"}}}
                for currency, provider in POLICY["providers"].items()
            },
        },
    )
    plan = put_json(
        s3,
        bucket,
        "market/lake_v3/silver/test/plan.json",
        {"assets": [{"asset_id": "test", "output": source, "calendar": cal, "candidate_rows": len(frame)}]},
    )
    args = (s3, bucket, plan, audit, "test-run", ["test"], 1)
    dry = run(*args, False)
    assert not s3.list_objects_v2(Bucket=bucket, Prefix="market/lake_v3/silver/usd_candidates/").get("Contents")
    assert dry["assets"][0]["eod"]["total_returns"] == 2
    result = run(*args, True)
    assert result["production_eligible"] is False
    assert result["manifest"] == run(*args, True)["manifest"]
    output = verified_frame(s3, bucket, result["assets"][0]["output"])
    pd.testing.assert_frame_equal(output[frame.columns], frame)
