import boto3
import numpy as np
import pandas as pd
import pytest
from moto import mock_aws

from alpha_edge.market.audit_gold_indicators_v3 import run as audit
from alpha_edge.market.build_gold_indicators_v3 import run as build
from alpha_edge.market.gold_indicators_v3 import PREFIX, build_indicators
from alpha_edge.market.lakehouse_v3.storage import verified_frame
from test_build_gold_indicators_v3 import fixture
from test_gold_indicators_v3 import sample


@pytest.mark.parametrize("change", ["revision", "append", "gap_recovery", "ohlc", "quarantine"])
def test_segment_replay_matches_full_rebuild(change):
    old = sample(600)
    old.loc[300, PREFIX + "total_log_return"] = np.nan
    old_output = build_indicators(old)
    new = old.copy()
    if change == "revision":
        new.loc[400, PREFIX + "total_log_return"] = 0.02
    elif change == "append":
        extra = sample(601).iloc[-1:]
        new = pd.concat([new, extra], ignore_index=True)
    elif change == "gap_recovery":
        new.loc[300, PREFIX + "total_log_return"] = 0.001
    elif change == "ohlc":
        new.loc[400, PREFIX + "segment_adjusted_high"] *= 1.03
    else:
        new.loc[400, "historical_quarantine"] = True
    stats = {}
    replay = build_indicators(new, prior_source=old, prior_output=old_output, replay_stats=stats)
    pd.testing.assert_frame_equal(replay, build_indicators(new), check_exact=True)
    assert stats["rebuilt_segments"] >= 1
    assert stats["reused_segments"] == (0 if change == "gap_recovery" else 1)


@mock_aws
def test_accepted_snapshot_replay_and_repeat():
    s3 = boto3.client("s3", region_name="us-east-1")
    bucket = "test-alpha-edge"
    refs = fixture(s3, bucket)
    old = build(s3, bucket, "test-old", execute=True, workers=1, **refs)
    receipt = audit(s3, bucket, old["manifest"], "test-old-audit", execute=True, workers=1)
    assert receipt["state"] == "pass"

    def revise(frame):
        if frame.asset_id.iloc[0] == "EQHtest":
            frame.loc[100, PREFIX + "total_log_return"] = 0.02
        return frame

    new_refs = fixture(s3, bucket, version="new", transform=revise, create_bucket=False)
    params = {**new_refs, "previous_ref": old["manifest"], "replay_receipt": receipt["receipt"]}
    result = build(s3, bucket, "test-new", execute=True, workers=1, **params)
    assert result["reused_assets"] == 1
    assert result["rebuilt_assets"] == ["EQHtest"]
    assert result["rebuilt_segments"] == 1
    assert result["assets"][0]["output"] == old["assets"][0]["output"]
    assert result["assets"][0]["source"] != old["assets"][0]["source"]
    output = verified_frame(s3, bucket, result["assets"][1]["output"])
    source = verified_frame(s3, bucket, result["assets"][1]["source"])
    pd.testing.assert_frame_equal(output, build_indicators(source), check_exact=True)
    new_receipt = audit(s3, bucket, result["manifest"], "test-new-audit", execute=True, workers=1)
    assert new_receipt["state"] == "pass"
    # A repaired/replayed parent may itself refer to earlier immutable objects.
    again = build(
        s3,
        bucket,
        "test-again",
        execute=True,
        workers=1,
        **new_refs,
        previous_ref=result["manifest"],
        replay_receipt=new_receipt["receipt"],
    )
    assert again["reused_assets"] == 2
    assert again["rebuilt_segments"] == 0
    assert audit(s3, bucket, again["manifest"], "test-again-audit", workers=1)["state"] == "pass"
