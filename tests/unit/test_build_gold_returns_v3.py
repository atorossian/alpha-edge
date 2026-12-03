import boto3
from moto import mock_aws

from alpha_edge.market.build_gold_returns_v3 import SCOPE, run
from alpha_edge.market.build_silver_usd_v3 import POLICY
from alpha_edge.market.lakehouse_v3.storage import put_json, put_parquet, verified_frame
from test_gold_returns_v3 import sample


@mock_aws
def test_pinned_gold_candidate_is_immutable_and_dry_run_is_read_only():
    s3 = boto3.client("s3", region_name="us-east-1")
    bucket = "test-alpha-edge"
    s3.create_bucket(Bucket=bucket)
    frame = sample()
    source = put_parquet(s3, bucket, "market/lake_v3/silver/test/usd.parquet", frame)
    manifest = put_json(
        s3,
        bucket,
        "market/lake_v3/silver/test/manifest.json",
        {
            "schema": "alpha_edge_silver_usd_candidate_v1",
            "policy": POLICY,
            "production_eligible": False,
            "observation_time_verified": False,
            "selected": ["test"],
            "assets": [{"asset_id": "test", "output": source, "calendar": {}, "rows": len(frame)}],
        },
    )
    dry = run(s3, bucket, manifest, "test-run", workers=1)
    assert dry["assets"][0]["return_counts"]["gold_usd_eod_total_return"] == 1
    assert not s3.list_objects_v2(Bucket=bucket, Prefix=SCOPE).get("Contents")
    result = run(s3, bucket, manifest, "test-run", workers=1, execute=True)
    assert result["production_eligible"] is False
    assert result["manifest"] == run(s3, bucket, manifest, "test-run", workers=1, execute=True)["manifest"]
    output = verified_frame(s3, bucket, result["assets"][0]["output"])
    assert len(output) == len(frame)
