import boto3
import pytest
from moto import mock_aws

from alpha_edge.market import run_bronze_daily as daily
from alpha_edge.market.lakehouse_v3.storage import put_json, read_json


@mock_aws
def test_initialize_checks_seed_before_writing_policy(monkeypatch):
    s3 = boto3.client("s3", region_name="us-east-1")
    bucket = "bronze-test"
    s3.create_bucket(Bucket=bucket)
    options = dict(
        yahoo_parent="verified-seed",
        yahoo_fallbacks=[],
        reference_version="reference",
        mapping_version="mapping",
        initial_start="2026-11-07",
    )
    with pytest.raises(daily.LakehouseError, match="Unknown Yahoo seed run"):
        daily.initialize(s3, bucket, **options)
    put_json(
        s3,
        bucket,
        f"{daily.provider_job.BRONZE_ROOT}/runs/verified-seed/run.json",
        {"schema": "alpha_edge_full_history_run_v1", "run_id": "verified-seed", "requested_asset_ids": ["one"]},
    )
    monkeypatch.setattr(daily, "reference_registry", lambda *_: ({}, "reference"))
    monkeypatch.setattr(daily, "load_active", lambda *_: ({"assets": ["one"]}, {}))
    monkeypatch.setattr(daily, "load_mapping", lambda *_, **kwargs: ["one"])
    daily.initialize(s3, bucket, **options)
    policy = read_json(s3, bucket, daily.POLICY_KEY)
    assert policy["yahoo_parent_run_id"] == "verified-seed"
    assert set(policy["initial_start"]) == set(daily.SOURCES) - {"yahoo"}


@mock_aws
def test_daily_plan_pins_inputs_and_retries_only_unfinished_providers(monkeypatch):
    s3 = boto3.client("s3", region_name="us-east-1")
    bucket = "bronze-test"
    s3.create_bucket(Bucket=bucket)
    policy = {
        "schema": daily.POLICY_SCHEMA,
        "yahoo_parent_run_id": "verified-seed",
        "eodhd_mapping_version": "mapping",
        "reference_registry_version": "reference",
        "initial_start": {source: "2026-11-07" for source in daily.SOURCES if source != "yahoo"},
    }
    put_json(s3, bucket, daily.POLICY_KEY, policy)
    active = {"source_fingerprint": "universe"}
    pointer = {"registry_sha256": "calendars", **active}
    monkeypatch.setattr(daily, "load_active", lambda *_: (active, pointer))
    calls = []
    yahoo_failure = True
    eodhd_failure = True

    def yahoo_ingest(client, **kwargs):
        calls.append(("yahoo", kwargs["execute"], kwargs["fingerprint"], kwargs["parent_run_id"]))
        return {"state": "complete", "failed": int(yahoo_failure)}

    def provider_ingest(client, **kwargs):
        calls.append((kwargs["provider"], kwargs["execute"], kwargs["fingerprint"], kwargs["start"]))
        return {"state": "complete", "failed": int(eodhd_failure and kwargs["provider"] == "eodhd")}

    monkeypatch.setattr(daily.yahoo_job, "ingest", yahoo_ingest)
    monkeypatch.setattr(
        daily.yahoo_job,
        "verify",
        lambda *args, **kwargs: {
            "committed": 1,
            "corrupt": 0,
            "replay_candidates": [{"asset_id": "asset"}],
            "review_required": [],
        },
    )
    monkeypatch.setattr(daily.provider_job, "ingest", provider_ingest)
    monkeypatch.setattr(daily.provider_job, "verify", lambda *args, **kwargs: {"state": "pass"})

    dry_run = daily.run(s3, bucket, end="2026-11-19")
    assert s3.list_objects_v2(Bucket=bucket, Prefix=f"{daily.DAILY_ROOT}/runs/")["KeyCount"] == 0
    first = daily.run(s3, bucket, end="2026-11-19", execute=True)
    assert first["plan_key"] == dry_run["plan_key"]
    assert first["providers"]["yahoo"]["failed"] == 1
    assert first["providers"]["eodhd"]["failed"] == 1
    assert first["providers"]["banxico"]["failed"] == 0
    assert first["providers"]["yahoo"]["replay_assets"] == 1

    preview = daily._build_plan(s3, bucket, "2026-11-20")
    assert preview["sources"]["yahoo"]["inputs"]["parent_run_id"] == first["run_id"]
    assert preview["sources"]["eodhd"]["inputs"]["start"] == "2026-11-07"
    assert preview["sources"]["fred"]["inputs"]["start"] == "2026-11-09"

    active["source_fingerprint"] = "changed"
    calls.clear()
    yahoo_failure = eodhd_failure = False
    resumed = daily.run(s3, bucket, end="2026-11-19", execute=True)
    assert all(report["failed"] == 0 for report in resumed["providers"].values())
    assert {call[0] for call in calls} == {"yahoo", "eodhd"}
    assert all(call[2] == "universe" for call in calls)
    assert read_json(s3, bucket, first["plan_key"])["sources"]["yahoo"]["identity"]["fingerprint"] == "universe"

    calls.clear()
    daily.run(s3, bucket, end="2026-11-19", execute=True)
    assert calls == []
