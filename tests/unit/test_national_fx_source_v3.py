"""National FX provider integration, using mocked HTTP and S3."""

import json
from datetime import datetime
from types import SimpleNamespace

import boto3
import pandas as pd
import pytest
from moto import mock_aws

from alpha_edge.market import audit_fx_reference_sources_v3 as audit
from alpha_edge.market import ingest_bronze_full_history as bronze
from alpha_edge.market import national_fx_source_v3 as national
from alpha_edge.market.economic_series_registry_v3 import default_registry, records
from alpha_edge.market.lakehouse_v3.storage import verified_bytes


@pytest.mark.parametrize("provider,currency", [("bcb", "BRL"), ("banxico", "MXN")])
def test_national_provider_shared_ingest_resume_compare(provider, currency, monkeypatch):
    calls = []

    def get(url, params, headers, **kwargs):
        assert not kwargs["allow_redirects"]
        if provider == "bcb":
            assert headers == {"Accept": "application/json"}
            day = params["dataInicial"]
            body = [{"data": day, "valor": "5.0000"}]
        else:
            assert headers["Bmx-Token"] == "mock-token"
            assert "mock-token" not in url
            day = datetime.fromisoformat(url.split("/")[-2]).strftime("%d/%m/%Y")
            body = {"bmx": {"series": [{"idSerie": "SF43718", "datos": [{"fecha": day, "dato": "5.0000"}]}]}}
        calls.append(url)
        return SimpleNamespace(status_code=200, content=json.dumps(body).encode())

    monkeypatch.setattr(national.requests, "get", get)
    with mock_aws():
        bucket = "alpha-edge-algo"
        s3 = boto3.client("s3", region_name="eu-west-1")
        s3.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": "eu-west-1"})
        if provider == "banxico":
            boto3.client("ssm", region_name="eu-west-1").put_parameter(
                Name=national.BANXICO_PARAMETER, Value="mock-token", Type="SecureString"
            )
        args = dict(
            fingerprint=None,
            run_id=f"{provider}-test",
            end="2021-01-01",
            start="2010-01-01",
            provider=provider,
            pause_seconds=0,
            retry_count=0,
        )
        assert bronze.ingest(s3, bucket, **args)["writes"] == 0 and not calls
        result = bronze.ingest(s3, bucket, **args, execute=True)
        assert result["succeeded"] == 1 and len(calls) == 3
        resumed = bronze.ingest(s3, bucket, **args, execute=True)
        assert resumed["already_committed"] == 1 and len(calls) == 3
        assert bronze.verify(s3, bucket, fingerprint=None, run_id=args["run_id"], provider=provider)["state"] == "pass"
        raw, record, ref, stats = audit.read_official(s3, bucket, provider, args["run_id"])[currency]
        assert audit.normalized(raw, currency, "inverse").dropna().tolist() == [0.2] * 3
        assert stats["valid_rows"] == 3
        payload = verified_bytes(s3, bucket, ref["data"])
        assert b"mock-token" not in payload
        corrupted = json.loads(payload)
        corrupted["chunks"][0]["raw_json"] = "[]"
        with pytest.raises(ValueError, match="checksum"):
            national.validate_national(json.dumps(corrupted).encode(), record, args["end"], args["start"])


def test_legacy_currency_period_cannot_be_mislabeled():
    bcb = records(default_registry(), "bcb", "fx")[0]
    with pytest.raises(ValueError, match="modern currency"):
        list(national.windows(bcb, "2000-01-01", "1990-01-01"))


def test_banxico_identity_and_return_disagreement():
    with pytest.raises(ValueError, match="identity"):
        list(national.parse_response("banxico", '{"bmx":{"series":[{"idSerie":"wrong","datos":[]}]}}', "SF43718"))
    dates = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    a = pd.Series([1.0, 1.01, 1.02], index=dates)
    b = pd.Series([2.0, 2.02, 2.04], index=dates)
    assert audit.return_disagreement(a, b)["p95_abs_bps"] == pytest.approx(0)
    b.iloc[-1] = 2.0
    assert audit.return_disagreement(a, b)["max_abs_bps"] > 100
    assert audit.return_disagreement(a.drop(dates[1]), b)["observations"] == 0
