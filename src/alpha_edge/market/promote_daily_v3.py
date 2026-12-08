"""Build and audit daily Silver and Gold candidates from prepared replay inputs."""

import json
from pathlib import PurePosixPath

from alpha_edge.market import (
    audit_gold_indicators_v3,
    audit_gold_returns_v3,
    build_gold_indicators_v3,
    build_gold_returns_v3,
    build_silver_usd_v3,
    ingest_bronze_full_history,
    prepare_daily_adjusted_v3,
    prepare_daily_fx_v3,
    prepare_daily_silver_v3,
)
from alpha_edge.market.lakehouse_v3.storage import (
    ROOT,
    LakehouseError,
    digest,
    json_bytes,
    put_json,
    verified_bytes,
)

INPUT_SCHEMA = "alpha_edge_daily_promotion_inputs_v1"


def run(s3, bucket, bronze, inputs_ref, workers):
    """Promote a complete Bronze cutoff using its prepared adjusted and FX inputs."""
    providers = bronze["providers"]
    if any(row.get("state") != "complete" or row.get("failed") for row in providers.values()):
        return {"state": "blocked", "stage": "bronze", "reason": "Incomplete Bronze provider run"}

    key = providers["yahoo"]["replay_input_key"]
    replay_ref = {"key": key, "sha256": PurePosixPath(key).stem}
    replay = json.loads(verified_bytes(s3, bucket, replay_ref))
    verification = replay["verification"]
    if (
        replay.get("schema") != "alpha_edge_bronze_daily_replay_inputs_v1"
        or replay.get("run_id") != bronze["run_id"]
        or verification.get("state") != "pass"
        or verification.get("run_id") != bronze["run_id"]
        or verification.get("source_fingerprint") != replay.get("source_fingerprint")
    ):
        raise LakehouseError("Expected complete replay evidence for this Bronze run")
    if verification["review_required"]:
        return {"state": "blocked", "stage": "bronze", "reason": "Unresolved Bronze overlap review"}
    if inputs_ref is None:
        sessions = prepare_daily_silver_v3.run(s3, bucket, bronze, replay_ref, replay, workers)
        if sessions["state"] == "failed":
            return {"state": "failed", "stage": "silver_sessions", **sessions}
        seed_ref = bronze.get("promotion_seed")
        if seed_ref is None:
            return {
                "state": "blocked",
                "stage": "silver",
                "reason": "Daily promotion seed has not been configured",
                "silver_sessions": sessions,
            }
        seed = json.loads(verified_bytes(s3, bucket, seed_ref))
        try:
            fx_ref = prepare_daily_fx_v3.build(s3, bucket, bronze, seed["fx_audit"])
        except LakehouseError as exc:
            return {"state": "blocked", "stage": "silver_fx", "reason": str(exc), "silver_sessions": sessions}
        adjusted = prepare_daily_adjusted_v3.build(s3, bucket, sessions["manifest"], seed["adjustment_audit"], workers)
        if adjusted["state"] != "candidate_written":
            return {"state": "blocked", "stage": "silver_adjusted", "adjusted": adjusted, "fx_audit": fx_ref}
        inputs = {
            "schema": INPUT_SCHEMA,
            "bronze_replay": replay_ref,
            "end_exclusive": bronze["end_exclusive"],
            "adjusted_plan": adjusted["manifest"],
            "fx_audit": fx_ref,
        }
        key = f"{prepare_daily_silver_v3.SCOPE}/inputs/{digest(json_bytes(inputs))}.json"
        inputs_ref = put_json(s3, bucket, key, inputs)

    inputs = json.loads(verified_bytes(s3, bucket, inputs_ref))
    if (
        inputs.get("schema") != INPUT_SCHEMA
        or inputs.get("bronze_replay") != replay_ref
        or inputs.get("end_exclusive") != bronze["end_exclusive"]
    ):
        raise LakehouseError("Promotion inputs do not match this Bronze cutoff")
    plan_ref, fx_ref = inputs["adjusted_plan"], inputs["fx_audit"]
    plan = json.loads(verified_bytes(s3, bucket, plan_ref))
    universe, _ = ingest_bronze_full_history.load_universe(s3, bucket, replay["source_fingerprint"])
    expected = {row["asset_id"] for row in universe}
    assets = {row["asset_id"]: row for row in plan["assets"]}
    if (
        not expected
        or len(expected) != verification["expected"]
        or len(plan["assets"]) != len(expected)
        or set(assets) != expected
    ):
        raise LakehouseError("Adjusted plan does not cover the expected Bronze population")
    if plan.get("bronze_replay") != replay_ref:
        raise LakehouseError("Adjusted plan does not identify this Bronze replay")

    for change in verification["replay_candidates"]:
        asset = assets.get(change["asset_id"], {})
        if asset.get("bronze_data") != change["bronze_data"]:
            raise LakehouseError(f"Adjusted replay lineage mismatch for {change['asset_id']}")

    # A corrected input gets a new immutable candidate namespace on the same day.
    run_id = f"daily-{bronze['end_exclusive']}-{digest(json_bytes([plan_ref, fx_ref, replay_ref]))[:47]}"
    silver = build_silver_usd_v3.run(s3, bucket, plan_ref, fx_ref, run_id, None, workers, True)["manifest"]
    gold = build_gold_returns_v3.run(s3, bucket, silver, run_id, workers=workers, execute=True)["manifest"]
    returns_audit = audit_gold_returns_v3.run(s3, bucket, gold, run_id, workers=workers, execute=True)
    if returns_audit["state"] != "pass":
        return {"state": "failed", "stage": "gold_returns_audit", "receipt": returns_audit["receipt"]}

    returns_receipt = returns_audit["receipt"]
    indicators = build_gold_indicators_v3.run(
        s3, bucket, run_id, workers=workers, execute=True, gold_ref=gold, audit_ref=returns_receipt
    )["manifest"]
    indicators_audit = audit_gold_indicators_v3.run(
        s3,
        bucket,
        indicators,
        run_id,
        workers=workers,
        execute=True,
        gold_ref=gold,
        acceptance_ref=returns_receipt,
    )
    if indicators_audit["state"] != "pass":
        return {"state": "failed", "stage": "gold_indicators_audit", "receipt": indicators_audit["receipt"]}

    report = {
        "schema": "alpha_edge_daily_promotion_receipt_v1",
        "state": "candidate_pass",
        "production_eligible": False,
        "bronze_replay": replay_ref,
        "inputs": inputs_ref,
        "silver_usd": silver,
        "gold_returns": gold,
        "gold_returns_audit": returns_receipt,
        "gold_indicators": indicators,
        "gold_indicators_audit": indicators_audit["receipt"],
    }
    receipt = put_json(s3, bucket, f"{ROOT}/gold/daily/v1/runs/{run_id}/receipt.json", report)
    return {**report, "receipt": receipt}
