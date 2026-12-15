from unittest.mock import Mock

import boto3
import pytest
from moto import mock_aws

from alpha_edge.market import publish_daily_v3 as release
from alpha_edge.market.lakehouse_v3.storage import ROOT, LakehouseError, put_json


@mock_aws
def test_daily_release_approval_activation_and_rollback():
    bucket = "test-daily-release"
    s3 = boto3.client("s3", region_name="us-east-1")
    s3.create_bucket(Bucket=bucket)
    kms = Mock()
    kms.sign.side_effect = lambda **kwargs: {"Signature": kwargs["Message"]}
    kms.verify.side_effect = lambda **kwargs: {"SignatureValid": kwargs["Message"] == kwargs["Signature"]}

    def make(cutoff, *, fail=False):
        root = f"{ROOT}/gold/daily/v1/runs/{cutoff}"
        assets = [{"asset_id": "one"}]

        def save(key, body):
            return put_json(s3, bucket, f"{root}/{key}.json", body)

        bronze = save(
            "bronze",
            {
                "schema": "alpha_edge_bronze_daily_replay_inputs_v1",
                "run_id": f"bronze-daily-{cutoff}",
                "verification": {"expected": 1, "committed": 1, "state": "pass", "review_required": []},
            },
        )
        inputs = save("inputs", {"bronze_replay": bronze, "end_exclusive": cutoff})
        silver = save("silver", {"assets": assets})
        gold = save("gold", {"assets": assets, "silver": silver})
        audit = {
            "state": "pass",
            "full_universe": True,
            "asset_count": 1,
            "passed_assets": 1,
            "failed_assets": 0,
            "gold": gold,
            "assets": assets,
        }
        returns_audit = save(
            "return-audit",
            {
                **audit,
                "schema": release.AUDITS[0][1],
                "silver": silver,
            },
        )
        indicator = save("indicators", {"assets": assets, "gold": gold, "acceptance": returns_audit})
        indicator_audit = save(
            "indicator-audit",
            {
                **audit,
                "schema": release.AUDITS[1][1],
                "indicator": indicator,
                "acceptance": returns_audit,
                "state": "fail" if fail else "pass",
            },
        )
        return save(
            "receipt",
            {
                "schema": "alpha_edge_daily_promotion_receipt_v1",
                "state": "candidate_pass",
                "bronze_replay": bronze,
                "inputs": inputs,
                "silver_usd": silver,
                "gold_returns": gold,
                "gold_returns_audit": returns_audit,
                "gold_indicators": indicator,
                "gold_indicators_audit": indicator_audit,
            },
        )

    def signed(cutoff):
        document = release.candidate(s3, bucket, make(cutoff))
        return release.approve(s3, kms, bucket, "review-key", document)

    with pytest.raises(LakehouseError, match="audit"):
        release.candidate(s3, bucket, make("2026-12-07", fail=True))
    first = signed("2026-12-08")
    second = signed("2026-12-09")
    assert release.publish(s3, kms, bucket, "review-key", first, expected="none")["state"] == "preview"
    assert release.current(s3, bucket) == (None, None)
    release.publish(s3, kms, bucket, "review-key", first, expected="none", execute=True)
    with pytest.raises(LakehouseError, match="pointer has changed"):
        release.publish(s3, kms, bucket, "review-key", second, expected="none", execute=True)
    release.publish(s3, kms, bucket, "review-key", second, expected=first["sha256"], execute=True)
    assert release.load_active_release(s3, kms, bucket, "review-key")["end_exclusive"] == "2026-12-09"
    release.publish(s3, kms, bucket, "review-key", None, expected=second["sha256"], execute=True, rollback=True)
    assert release.load_active_release(s3, kms, bucket, "review-key")["end_exclusive"] == "2026-12-08"
    kms.verify.side_effect = None
    kms.verify.return_value = {"SignatureValid": False}
    with pytest.raises(LakehouseError, match="signature"):
        release.publish(s3, kms, bucket, "review-key", second, expected=first["sha256"], execute=True)
