import json
from unittest.mock import Mock

import pytest

from alpha_edge.market import promote_daily_v3 as promotion
from alpha_edge.market.lakehouse_v3.storage import LakehouseError, check_id


@pytest.fixture
def scenario(monkeypatch):
    end = "2026-12-08"
    run_id = f"bronze-daily-{end}"
    replay_ref = {"key": "replay/abc.json", "sha256": "abc"}
    bronze = {
        "run_id": run_id,
        "end_exclusive": end,
        "providers": {"yahoo": {"state": "complete", "replay_input_key": replay_ref["key"]}},
    }
    objects = {
        "inputs": {
            "schema": promotion.INPUT_SCHEMA,
            "end_exclusive": end,
            "bronze_replay": replay_ref,
            "adjusted_plan": {"key": "adjusted"},
            "fx_audit": {"key": "fx"},
        },
        replay_ref["key"]: {
            "schema": "alpha_edge_bronze_daily_replay_inputs_v1",
            "run_id": run_id,
            "source_fingerprint": "fingerprint",
            "verification": {
                "run_id": run_id,
                "source_fingerprint": "fingerprint",
                "state": "pass",
                "expected": 1,
                "review_required": [],
                "replay_candidates": [{"asset_id": "one", "bronze_data": {"key": "delta"}}],
            },
        },
        "adjusted": {"assets": [{"asset_id": "one", "bronze_data": {"key": "delta"}}], "bronze_replay": replay_ref},
    }
    monkeypatch.setattr(promotion, "verified_bytes", lambda _, b, ref: json.dumps(objects[ref["key"]]).encode())
    monkeypatch.setattr(promotion.ingest_bronze_full_history, "load_universe", lambda *_: ([{"asset_id": "one"}], {}))
    return bronze, objects


def test_incomplete_bronze_and_missing_silver_inputs_block(monkeypatch, scenario):
    prepare = Mock(return_value={"state": "candidate_written", "manifest": "sessions"})
    monkeypatch.setattr(promotion.prepare_daily_silver_v3, "run", prepare)
    bronze, _ = scenario
    assert promotion.run(None, "bucket", bronze, None, 4)["stage"] == "silver"
    bronze["providers"]["eodhd"] = {"state": "completed_with_failures", "failed": 1}
    assert promotion.run(None, "bucket", bronze, None, 4)["stage"] == "bronze"
    prepare.assert_called_once()


def test_rejects_stale_population(scenario):
    bronze, objects = scenario
    objects["adjusted"]["assets"] = [{"asset_id": "another"}]
    with pytest.raises(LakehouseError, match="population"):
        promotion.run(None, "bucket", bronze, {"key": "inputs"}, 4)


@pytest.mark.parametrize("audit_state", ["pass", "fail"])
def test_acceptance_gates_and_receipt(monkeypatch, scenario, audit_state):
    bronze, _ = scenario

    def silver_run(s3, bucket, plan, fx, run_id, only, workers, execute):
        check_id(run_id)
        assert plan == {"key": "adjusted"} and fx == {"key": "fx"} and execute
        return {"manifest": "silver"}

    monkeypatch.setattr(promotion.build_silver_usd_v3, "run", silver_run)
    monkeypatch.setattr(promotion.build_gold_returns_v3, "run", Mock(return_value={"manifest": "returns"}))
    monkeypatch.setattr(
        promotion.audit_gold_returns_v3, "run", Mock(return_value={"state": audit_state, "receipt": "accepted_returns"})
    )
    indicators = Mock(return_value={"manifest": "indicators"})
    monkeypatch.setattr(promotion.build_gold_indicators_v3, "run", indicators)
    monkeypatch.setattr(
        promotion.audit_gold_indicators_v3,
        "run",
        Mock(return_value={"state": "pass", "receipt": "accepted_indicators"}),
    )
    save = Mock(return_value={"key": "receipt"})
    monkeypatch.setattr(promotion, "put_json", save)
    report = promotion.run(None, "bucket", bronze, {"key": "inputs"}, 4)
    if audit_state == "fail":
        assert report["state"] == "failed"
        indicators.assert_not_called()
        save.assert_not_called()
    else:
        assert report["state"] == "candidate_pass"
        assert not report["production_eligible"]
        assert indicators.call_args.kwargs["audit_ref"] == "accepted_returns"
        assert save.call_args.args[-1]["gold_indicators_audit"] == "accepted_indicators"


def test_automatic_inputs_use_daily_sessions_and_official_fx(monkeypatch, scenario):
    bronze, objects = scenario
    bronze["promotion_seed"] = {"key": "seed"}
    objects["seed"] = {"adjustment_audit": {"key": "actions"}, "fx_audit": {"key": "historic-fx"}}
    prepare = Mock(return_value={"state": "candidate_written", "manifest": {"key": "sessions"}})
    fx = Mock(return_value={"key": "fx"})
    adjusted = Mock(return_value={"state": "candidate_written", "manifest": {"key": "adjusted"}})
    monkeypatch.setattr(promotion.prepare_daily_silver_v3, "run", prepare)
    monkeypatch.setattr(promotion.prepare_daily_fx_v3, "build", fx)
    monkeypatch.setattr(promotion.prepare_daily_adjusted_v3, "build", adjusted)

    def save(s3, bucket, key, report):
        objects[key] = report
        return {"key": key}

    monkeypatch.setattr(promotion, "put_json", save)
    silver = Mock(return_value={"manifest": "silver"})
    monkeypatch.setattr(promotion.build_silver_usd_v3, "run", silver)
    monkeypatch.setattr(promotion.build_gold_returns_v3, "run", Mock(return_value={"manifest": "gold"}))
    monkeypatch.setattr(
        promotion.audit_gold_returns_v3, "run", Mock(return_value={"state": "fail", "receipt": "failed"})
    )
    report = promotion.run(None, "bucket", bronze, None, 4)
    assert report["stage"] == "gold_returns_audit"
    assert fx.call_args.args[-1] == {"key": "historic-fx"}
    assert adjusted.call_args.args[2:4] == ({"key": "sessions"}, {"key": "actions"})
    assert silver.call_args.args[2:4] == ({"key": "adjusted"}, {"key": "fx"})
