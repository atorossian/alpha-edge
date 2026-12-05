import json
from collections import Counter

import boto3
import pandas as pd
import pytest
from moto import mock_aws

from alpha_edge.market.build_gold_indicators_v3 import AUDIT_SCOPE, GOLD_SCOPE, SCOPE, run
from alpha_edge.market.gold_indicators_v3 import PREFIX
from alpha_edge.market.lakehouse_v3.storage import LakehouseError, put_json, put_parquet, read_json, verified_frame
from test_gold_indicators_v3 import sample


def fixture(s3, bucket, *, audit_changes=None, version="test", transform=None, create_bucket=True):
    if create_bucket:
        s3.create_bucket(Bucket=bucket)
    assets = []
    reports = []
    totals = Counter()
    root = f"{GOLD_SCOPE}/runs/{version}-gold"
    for aid in ("EQHtest", "CRYPTO:BTC-USD"):
        frame = sample(asset=aid)
        frame.loc[10, "candidate_expected_session"] = False
        frame.loc[10:11, PREFIX + "total_log_return"] = float("nan")
        frame.loc[50, "historical_quarantine"] = True
        frame.loc[50:51, PREFIX + "total_log_return"] = float("nan")
        if transform is not None:
            frame = transform(frame)
        output = put_parquet(s3, bucket, f"{root}/objects/{len(assets)}/gold.parquet", frame)
        counts = {PREFIX + "total_log_return": int(frame[PREFIX + "total_log_return"].count())}
        assets.append({"asset_id": aid, "output": output, "calendar": {}, "rows": len(frame), "return_counts": counts})
        reports.append({"asset_id": aid, "rows": len(frame), "failures": {}, "return_counts": counts})
        totals.update(counts)
    eligibility = {"production_eligible": False, "observation_time_verified": False}
    gold = put_json(
        s3,
        bucket,
        f"{root}/manifest.json",
        {
            "schema": "alpha_edge_gold_returns_v1",
            **eligibility,
            "silver": {},
            "selected": [a["asset_id"] for a in assets],
            "assets": assets,
        },
    )
    gold.pop("bytes")
    audit = put_json(
        s3,
        bucket,
        f"{AUDIT_SCOPE}/runs/{version}-audit/manifest.json",
        {
            "schema": "alpha_edge_gold_return_acceptance_v1",
            **eligibility,
            "gold": gold,
            "silver": {},
            "state": "pass",
            "full_universe": True,
            "asset_count": len(assets),
            "passed_assets": len(assets),
            "failed_assets": 0,
            "failures": {},
            "failed_asset_details": [],
            "rows": sum(a["rows"] for a in assets),
            "return_counts": dict(totals),
            "assets": reports,
            **(audit_changes or {}),
        },
    )
    audit.pop("bytes")
    return {"gold_ref": gold, "audit_ref": audit}


@mock_aws
def test_dry_run_and_immutable_candidate():
    s3 = boto3.client("s3", region_name="us-east-1")
    bucket = "test-alpha-edge"
    refs = fixture(s3, bucket)
    dry = run(s3, bucket, "test-run", workers=2, **refs)
    assert dry["asset_count"] == 2
    assert dry["source_rows"] == 540
    assert dry["rows"] == 538
    assert dry["excluded_non_session_rows"] == 2
    assert dry["held_rows"] == 2
    assert not s3.list_objects_v2(Bucket=bucket, Prefix=SCOPE).get("Contents")
    result = run(s3, bucket, "test-run", workers=2, execute=True, **refs)
    assert result["manifest"] == run(s3, bucket, "test-run", workers=1, execute=True, **refs)["manifest"]
    persisted = read_json(s3, bucket, result["manifest"]["key"])
    assert persisted["gold"] == refs["gold_ref"]
    assert persisted["acceptance"] == refs["audit_ref"]
    assert persisted["production_eligible"] is False
    assert persisted["observation_time_verified"] is False
    for asset in persisted["assets"]:
        original = verified_frame(s3, bucket, asset["source"])
        output = verified_frame(s3, bucket, asset["output"])
        expected = original.loc[original.candidate_expected_session].reset_index(drop=True)
        pd.testing.assert_series_equal(
            output.gold_total_log_return_1d, expected[PREFIX + "total_log_return"], check_names=False
        )
        assert output.available_at_utc.isna().all()
        assert output.close.isna().sum() == 1
    with pytest.raises(LakehouseError, match="Immutable S3 collision"):
        run(s3, bucket, "test-run", only=["EQHtest"], workers=1, execute=True, **refs)


@mock_aws
def test_subset_and_invalid_asset_selection():
    s3 = boto3.client("s3", region_name="us-east-1")
    bucket = "test-alpha-edge"
    refs = fixture(s3, bucket)
    doc = run(s3, bucket, "test-pilot", only=["EQHtest"], workers=1, **refs)
    assert doc["asset_count"] == 1
    assert doc["full_universe"] is False
    with pytest.raises(ValueError, match="selection"):
        run(s3, bucket, "test-pilot", only=["unknown"], workers=1, execute=True, **refs)
    assert not s3.list_objects_v2(Bucket=bucket, Prefix=SCOPE).get("Contents")


@pytest.mark.parametrize("changes", [{"state": "fail"}, {"full_universe": False}, {"rows": 1}, {"assets": []}])
@mock_aws
def test_invalid_acceptance_blocks_all_writes(changes):
    s3 = boto3.client("s3", region_name="us-east-1")
    bucket = "test-alpha-edge"
    refs = fixture(s3, bucket, audit_changes=changes)
    with pytest.raises(ValueError):
        run(s3, bucket, "test-run", workers=1, execute=True, **refs)
    assert not s3.list_objects_v2(Bucket=bucket, Prefix=SCOPE).get("Contents")


@mock_aws
def test_corrupt_source_blocks_manifest():
    s3 = boto3.client("s3", region_name="us-east-1")
    bucket = "test-alpha-edge"
    refs = fixture(s3, bucket)
    manifest = json.loads(s3.get_object(Bucket=bucket, Key=refs["gold_ref"]["key"])["Body"].read())
    s3.put_object(Bucket=bucket, Key=manifest["assets"][0]["output"]["key"], Body=b"corrupt")
    with pytest.raises(LakehouseError, match="Corrupt S3 artifact"):
        run(s3, bucket, "test-run", workers=1, execute=True, **refs)
    keys = [x["Key"] for x in s3.list_objects_v2(Bucket=bucket, Prefix=SCOPE).get("Contents", [])]
    assert f"{SCOPE}/runs/test-run/manifest.json" not in keys


@mock_aws
def test_corrupt_acceptance_receipt_blocks_all_writes():
    s3 = boto3.client("s3", region_name="us-east-1")
    bucket = "test-alpha-edge"
    refs = fixture(s3, bucket)
    s3.put_object(Bucket=bucket, Key=refs["audit_ref"]["key"], Body=b"corrupt")
    with pytest.raises(LakehouseError, match="Corrupt S3 artifact"):
        run(s3, bucket, "test-run", workers=1, execute=True, **refs)
    assert not s3.list_objects_v2(Bucket=bucket, Prefix=SCOPE).get("Contents")
