"""Reference-series adapters and shared Bronze ingestion, offline only."""

import json
from types import SimpleNamespace

import boto3
import pytest
from moto import mock_aws

from alpha_edge.market import ingest_bronze_full_history as bronze
from alpha_edge.market import reference_source_v3 as reference
from alpha_edge.market.economic_series_registry_v3 import default_registry, records
from alpha_edge.market.lakehouse_v3.storage import verified_bytes

BUCKET = "alpha-edge-algo"
END = "2026-11-20"
START = "2026-11-17"


def sample(provider, series):
    if provider == "fred":
        return f"observation_date,{series}\n2026-11-17,1.2\n2026-11-18,.\n2026-11-19,1.3\n".encode()
    dims = series.replace(".", ",")
    return (
        "FREQ,CURRENCY,CURRENCY_DENOM,EXR_TYPE,EXR_SUFFIX,TIME_PERIOD,OBS_VALUE\n"
        f"{dims},2026-11-17,1.2\n{dims},2026-11-18,\n{dims},2026-11-19,1.3\n"
    ).encode()


@pytest.mark.parametrize("provider", ["fred", "ecb"])
def test_shared_ingest_dry_run_resume_verify_and_corruption(provider, monkeypatch):
    calls = []

    def get(url, params, **kwargs):
        assert kwargs["allow_redirects"] is False
        series = params["id"] if provider == "fred" else url.rsplit("/", 1)[-1]
        assert params["cosd" if provider == "fred" else "startPeriod"] == START
        assert params["coed" if provider == "fred" else "endPeriod"] == "2026-11-19"
        calls.append(series)
        return SimpleNamespace(status_code=200, content=sample(provider, series))

    monkeypatch.setattr(reference.requests, "get", get)
    with mock_aws():
        s3 = boto3.client("s3", region_name="eu-west-1")
        s3.create_bucket(Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": "eu-west-1"})
        args = dict(
            fingerprint=None,
            run_id="reference-test",
            end=END,
            start=START,
            provider=provider,
            pause_seconds=0,
            retry_count=0,
        )
        dry = bronze.ingest(s3, BUCKET, **args)
        assert dry["selected"] == 6
        assert dry["writes"] == 0 and not calls
        assert s3.list_objects_v2(Bucket=BUCKET)["KeyCount"] == 0
        result = bronze.ingest(s3, BUCKET, **args, execute=True)
        assert result["succeeded"] == 6 and result["failed"] == 0
        assert len(calls) == 6
        resumed = bronze.ingest(s3, BUCKET, **args, execute=True)
        assert resumed["already_committed"] == 6 and len(calls) == 6
        verify = bronze.verify(s3, BUCKET, fingerprint=None, run_id=args["run_id"], provider=provider)
        assert verify["state"] == "pass" and verify["committed"] == 6
        root = bronze._root(provider)
        config = json.loads(bronze._read(s3, BUCKET, f"{root}/runs/reference-test/run.json"))
        record = records(default_registry(), provider, "fx")[0]
        key = bronze._target_prefix(args["run_id"], record["asset_id"], provider) + "/manifest.json"
        receipt = json.loads(bronze._read(s3, BUCKET, key))
        assert receipt["registry_version"] == config["registry_version"]
        assert receipt["production_eligible"] is False
        assert receipt["validation"]["missing_rows"] == 1
        assert verified_bytes(s3, BUCKET, receipt["data"]) == sample(provider, record["provider_symbol"])
        with pytest.raises(bronze.BronzeIngestError, match="different selection"):
            bronze.ingest(s3, BUCKET, **{**args, "start": "2026-11-16"}, execute=True)
        s3.put_object(Bucket=BUCKET, Key=receipt["data"]["key"], Body=b"corrupted")
        verification = bronze.verify(s3, BUCKET, fingerprint=None, run_id=args["run_id"], provider=provider)
        assert verification["corrupt"] == 1 and verification["state"] == "incomplete"


def test_rejects_wrong_series_duplicate_and_future_date():
    fred = records(default_registry(), "fred", "fx")[0]
    series = fred["provider_symbol"]
    for payload in [
        b"observation_date,WRONG\n2026-11-17,1.2\n",
        f"observation_date,{series}\n2026-11-17,1.2\n2026-11-17,1.3\n".encode(),
        f"observation_date,{series}\n2026-11-20,1.2\n".encode(),
    ]:
        with pytest.raises(ValueError):
            reference.validate_csv(payload, fred, END, START)
    ecb = records(default_registry(), "ecb", "fx")[0]
    with pytest.raises(ValueError, match="series identity"):
        reference.validate_csv(sample("ecb", "D.ZZZ.EUR.SP00.A"), ecb, END)


def test_registry_has_explicit_direction_and_no_tradable_asset_ids():
    fred = {r["currency"]: r for r in records(default_registry(), "fred", "fx")}
    assert (fred["JPY"]["numerator"], fred["JPY"]["denominator"]) == ("JPY", "USD")
    assert (fred["EUR"]["numerator"], fred["EUR"]["denominator"]) == ("USD", "EUR")
    assert "MXN" in fred
    assert all(r["asset_id"].startswith("ECON:") for r in fred.values())
