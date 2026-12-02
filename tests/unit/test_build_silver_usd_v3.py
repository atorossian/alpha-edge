import boto3
import numpy as np
import pandas as pd
import pytest
from moto import mock_aws

from alpha_edge.market import build_silver_usd_v3 as builder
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


def crypto_sample():
    frame, calendar = sample("USD", "BTC-USD")
    for data in (frame, calendar):
        data["asset_id"] = "CRYPTO:BTC-USD"
        data["provider"] = "yahoo_finance"
        data["interval"] = "1d"
        data["currency_original"] = "USD"
        data["source_timestamp"] = data.session_date + "T00:00:00+00:00"
    calendar["calendar_id"] = "CRYPTO_24_7"
    calendar["scheduled_market_close_utc"] = None
    return frame, calendar


def test_crypto_utc_boundary_preserves_eod_and_local_returns():
    frame, calendar = crypto_sample()
    result = convert(frame, calendar, official_rates(), asset_id="CRYPTO:BTC-USD")
    assert result.usd_close_valuation_at.eq(pd.to_datetime(frame.session_date, utc=True) + pd.Timedelta(days=1)).all()
    assert result.usd_close_fx_status.eq("usd_identity").all()
    for field in ("close", "total_return", "price_return", "reference_return", "segment_adjusted_close"):
        pd.testing.assert_series_equal(result["usd_close_" + field], result["usd_eod_" + field], check_names=False)
    pd.testing.assert_frame_equal(result[frame.columns], frame)
    assert not result.usd_observation_time_verified.any()


@pytest.mark.parametrize("bad_label", ["2024-01-08T00:00:00", "2024-01-08T00:00:00+01:00", "2024-01-08T01:00:00+00:00"])
def test_invalid_crypto_source_label_does_not_invent_cutoff(bad_label):
    frame, calendar = crypto_sample()
    frame.loc[1, "source_timestamp"] = bad_label
    result = convert(frame, calendar, official_rates(), asset_id="CRYPTO:BTC-USD")
    assert result.usd_close_fx_status.iloc[1] == "missing_cutoff"
    assert result.usd_close_total_return.iloc[1:3].isna().all()


def test_crypto_calendar_and_quarantine_restrictions_preserved():
    frame, calendar = crypto_sample()
    calendar.loc[1, "calendar_id"] = "NYSE"
    frame.loc[2, "historical_quarantine"] = True
    result = convert(frame, calendar, official_rates(), asset_id="CRYPTO:BTC-USD")
    assert result.usd_close_fx_status.iloc[1] == "missing_cutoff"
    assert np.isnan(result.usd_close_close.iloc[2])
    assert result.usd_close_total_return.isna().all()


@mock_aws
def test_s3_pinned_candidate_dry_run_and_immutable_output(monkeypatch):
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

    # Simulate the prior full-universe v1 manifest with a missing crypto cutoff.
    crypto, crypto_cal = crypto_sample()
    crypto_ref = put_parquet(s3, bucket, "market/lake_v3/silver/test/crypto.parquet", crypto)
    crypto_cal_ref = put_parquet(s3, bucket, "market/lake_v3/silver/test/crypto-cal.parquet", crypto_cal)
    full_plan = put_json(
        s3,
        bucket,
        "market/lake_v3/silver/test/full-plan.json",
        {
            "assets": [
                {"asset_id": "test", "output": source, "calendar": cal, "candidate_rows": len(frame)},
                {
                    "asset_id": "CRYPTO:BTC-USD",
                    "output": crypto_ref,
                    "calendar": crypto_cal_ref,
                    "candidate_rows": len(crypto),
                },
            ]
        },
    )
    boundary = builder.crypto_daily_close
    monkeypatch.setattr(builder, "POLICY", builder.POLICY_V1)
    monkeypatch.setattr(builder, "crypto_daily_close", lambda out, calendar, day, cal_day, close, **kw: close)
    old = run(s3, bucket, full_plan, audit, "old-run", None, 1, True)
    monkeypatch.setattr(builder, "POLICY", POLICY)
    monkeypatch.setattr(builder, "crypto_daily_close", boundary)
    new = run(s3, bucket, full_plan, audit, "new-run", None, 1, True, old["manifest"])
    assert new["reused_asset_count"] == 1
    assert new["rebuilt_asset_count"] == 1
    assert new["assets"][0]["output"] == old["assets"][0]["output"]
    assert old["assets"][1]["close"]["total_returns"] == 0
    assert new["assets"][1]["close"]["total_returns"] == new["assets"][1]["eod"]["total_returns"] == 3
    with pytest.raises(ValueError, match="exact pinned"):
        run(s3, bucket, full_plan, audit, "bad-run", None, 1, False, new["manifest"])
