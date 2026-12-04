import boto3
import numpy as np
import pytest
from moto import mock_aws

from alpha_edge.market.audit_gold_indicators_v3 import AUDIT_SCOPE, run
from alpha_edge.market.build_gold_indicators_v3 import run as build
from alpha_edge.market.gold_indicator_acceptance_v3 import inspect_asset
from alpha_edge.market.gold_indicators_v3 import PREFIX, build_indicators
from alpha_edge.market.lakehouse_v3.storage import LakehouseError, verified_frame
from test_build_gold_indicators_v3 import fixture
from test_gold_indicators_v3 import sample


@pytest.mark.parametrize("asset", ["EQHtest", "CRYPTO:BTC-USD"])
def test_independent_reference_with_gaps_and_variable_returns(asset):
    source = sample(600, asset=asset)
    rng = np.random.default_rng(42)
    source.loc[1:, PREFIX + "total_log_return"] = rng.normal(0.001, 0.02, len(source) - 1)
    source.loc[100, PREFIX + "total_log_return"] = np.nan
    source.loc[320:330, "historical_quarantine"] = True
    source.loc[400, "candidate_expected_session"] = False
    source.loc[500:, PREFIX + "segment_id"] = "separate"
    output = build_indicators(source)
    assert inspect_asset(source, output)["failures"] == {}
    output.loc[40, "macd_signal"] += 0.05
    output.loc[321, "close"] = 100.0
    assert inspect_asset(source, output)["failures"] == {"close": 1, "macd_signal": 1}


def test_flat_and_all_held():
    source = sample()
    source.loc[1:, PREFIX + "total_log_return"] = 0.0
    assert inspect_asset(source, build_indicators(source))["failures"] == {}
    source["historical_quarantine"] = True
    assert inspect_asset(source, build_indicators(source))["failures"] == {}


@mock_aws
def test_s3_readback_and_receipt():
    s3 = boto3.client("s3", region_name="us-east-1")
    bucket = "test-alpha-edge"
    refs = fixture(s3, bucket)
    candidate = build(s3, bucket, "test-candidate", workers=1, execute=True, **refs)
    params = {"gold_ref": refs["gold_ref"], "acceptance_ref": refs["audit_ref"]}
    result = run(s3, bucket, candidate["manifest"], "test-audit", workers=2, **params)
    assert result["state"] == "pass"
    assert result["rows"] == 538
    assert not s3.list_objects_v2(Bucket=bucket, Prefix=AUDIT_SCOPE).get("Contents")
    result = run(s3, bucket, candidate["manifest"], "test-audit", workers=1, execute=True, **params)
    assert (
        result["receipt"]
        == run(s3, bucket, candidate["manifest"], "test-audit", workers=2, execute=True, **params)["receipt"]
    )
    asset = candidate["assets"][0]
    assert len(verified_frame(s3, bucket, asset["output"])) == asset["rows"]
    s3.put_object(Bucket=bucket, Key=asset["output"]["key"], Body=b"corrupt")
    with pytest.raises(LakehouseError, match="Corrupt S3 artifact"):
        run(s3, bucket, candidate["manifest"], "test-corrupt", workers=1, execute=True, **params)
