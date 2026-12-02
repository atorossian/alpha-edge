"""FX comparisons have explicit directions, common dates and source lineage."""

from types import SimpleNamespace

import boto3
import pandas as pd
import pytest
from moto import mock_aws

from alpha_edge.market import audit_fx_reference_sources_v3 as audit
from alpha_edge.market import ingest_bronze_full_history as bronze
from alpha_edge.market import reference_source_v3 as reference
from alpha_edge.market.lakehouse_v3.storage import verified_frame


def series(dates, values):
    return pd.Series(values, index=pd.to_datetime(dates), dtype=float)


def test_quote_direction_cross_rate_and_missing_alignment():
    usd = series(["2020-01-01", "2020-01-02"], [1.2, 1.3])
    local = series(["2020-01-01", "2020-01-03"], [120, 130])
    cross = audit.cross_ecb(usd, local)
    assert cross.dropna().to_dict() == {pd.Timestamp("2020-01-01"): 0.01}
    assert audit.normalized(local, "JPY", "inverse").iloc[0] == pytest.approx(1 / 120)
    assert audit.normalized(usd, "EUR", "direct").iloc[0] == pytest.approx(1.2)


def test_duplicate_and_invalid_observations_not_used():
    raw, stats = audit.raw_series(["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-03"], [1.1, 1.2, 0, 1.3])
    assert stats["duplicate_rows"] == 2
    assert stats["invalid_or_missing_rows"] == 1
    assert audit.normalized(raw, "EUR", "direct").dropna().tolist() == [1.3]


def test_large_moves_remain_diagnostic_and_metrics_do_not_fill():
    a = series(["2020-01-01", "2020-01-02", "2020-01-06"], [1.0, 2.0, 2.1])
    b = series(["2020-01-01", "2020-01-03", "2020-01-06"], [1.0, 2.0, 2.0])
    assert audit.normalized(a, "EUR", "direct").iloc[1] == 2
    result = audit.pair_metrics(a, b)
    assert result["shared"] == 2
    assert result["left_only"] == result["right_only"] == 1
    assert result["max_abs_pct"] == pytest.approx(5)
    assert result["above_1pct"] == 1


def test_wrong_yahoo_aud_mapping_is_not_compared():
    run = {"run_id": "old-yahoo"}
    selection = (run, [{"asset_id": "same-id", "yahoo_ticker": "AUD-USD"}])
    data, evidence = audit.read_market(None, None, "yahoo", selection, "AUD")
    assert data.empty
    assert evidence["status"] == "not_in_pinned_run"


def test_official_ingestion_and_comparison_s3_only(monkeypatch):
    def get(url, params, **kwargs):
        if "fred" in url:
            body = f"observation_date,{params['id']}\n2020-01-02,2\n2020-01-03,.\n2020-01-06,3\n"
        else:
            dims = url.rsplit("/", 1)[-1].replace(".", ",")
            body = (
                "FREQ,CURRENCY,CURRENCY_DENOM,EXR_TYPE,EXR_SUFFIX,TIME_PERIOD,OBS_VALUE\n"
                f"{dims},2020-01-02,2\n{dims},2020-01-06,3\n"
            )
        return SimpleNamespace(status_code=200, content=body.encode())

    monkeypatch.setattr(reference.requests, "get", get)
    with mock_aws():
        s3 = boto3.client("s3", region_name="eu-west-1")
        bucket = "alpha-edge-algo"
        s3.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": "eu-west-1"})
        for provider in ("fred", "ecb"):
            report = bronze.ingest(
                s3,
                bucket,
                fingerprint=None,
                run_id=f"{provider}-test",
                end="2020-01-07",
                provider=provider,
                execute=True,
                pause_seconds=0,
            )
            assert report["succeeded"] == 6

        calls = []
        monkeypatch.setattr(audit, "market_selection", lambda s3, bucket, provider, run_id: run_id)

        def read_market(s3, bucket, provider, selection, currency):
            calls.append((provider, selection, currency))
            return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="date")), {"status": "not_in_pinned_run"}

        monkeypatch.setattr(
            audit,
            "read_market",
            read_market,
        )
        args = dict(
            fred_run="fred-test",
            ecb_run="ecb-test",
            yahoo_run="yahoo-test",
            aud_yahoo_run="aud-test",
            eodhd_run="eodhd-test",
            run_id="audit-test",
            mxn_yahoo_run="mxn-yahoo-test",
            mxn_eodhd_run="mxn-eodhd-test",
        )
        dry = audit.audit(s3, bucket, **args)
        assert s3.list_objects_v2(Bucket=bucket, Prefix=audit.SCOPE)["KeyCount"] == 0
        assert dry["currencies"]["EUR"]["pairs"]["fred_vs_ecb"]["max_abs_pct"] == 0
        assert dry["currencies"]["MXN"]["common_providers"] == ["fred", "ecb"]
        assert ("yahoo", "mxn-yahoo-test", "MXN") in calls
        assert ("eodhd", "mxn-eodhd-test", "MXN") in calls
        assert ("yahoo", "aud-test", "AUD") in calls
        assert dry["currencies"]["MXN"]["pairs"]["fred_vs_yahoo"]["status"] == "unavailable"
        executed = audit.audit(s3, bucket, **args, execute=True)
        frame = verified_frame(s3, bucket, executed["rates"])
        assert set(frame.currency) == set(audit.PAIRS)
        assert frame.yahoo.isna().all()
        assert executed["production_eligible"] is False
