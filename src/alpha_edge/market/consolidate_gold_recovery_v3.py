"""Assemble and audit the complete AEA-98 snapshot from immutable S3 objects."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from alpha_edge.market.audit_gold_release_quality_v3 import population
from alpha_edge.market.build_gold_indicators_v3 import accepted_previous
from alpha_edge.market.gold_indicator_acceptance_v3 import inspect_asset as audit_indicators
from alpha_edge.market.gold_return_acceptance_v3 import inspect_asset as audit_returns
from alpha_edge.market.lakehouse_v3.storage import (
    ROOT,
    check_id,
    digest,
    json_bytes,
    put_immutable,
    verified_bytes,
    verified_frame,
)
from alpha_edge.market.recover_gold_quarantine_v3 import (
    EXECUTION_PLAN,
    QUALITY,
    SCOPE as RECOVERY_SCOPE,
    compare_existing,
)

SCOPE = f"{ROOT}/gold/consolidated_candidates/v1"
RECOVERY_RUNS = (
    ("aea98-recovery-full-20261207", "64112db98f0c10d91d9c2a6ba5820fce56954ddc4221aecd1ae552529da0f829"),
    ("aea98-extreme-full-20261208", "2b3b7a0044fe7c0c48cd22f80a67dfa58a3a5b27e4888628f6d4388732b1c282"),
    ("aea98-extreme-rcat-boundary-20261208", "17de931069e7a134ee091c3268835a274731049a16f915adc8e6036bb243f13c"),
)
TOTAL_RETURN = "gold_usd_eod_total_return"


def run(s3, bucket, run_id, workers=4, execute=False):
    check_id(run_id)
    if not 1 <= workers <= 16:
        raise ValueError("Invalid worker count")

    def read(ref):
        return json.loads(verified_bytes(s3, bucket, ref))

    quality = read(QUALITY)
    original = {name: quality[name] for name in ("silver", "gold", "indicator")}
    indicators = accepted_previous(s3, bucket, original["indicator"], quality["indicator_receipt"])
    silver = population(read(original["silver"])["assets"])
    gold_doc = read(original["gold"])
    gold = population(gold_doc["assets"])
    inventory = population(quality["assets"])
    if (
        gold_doc["silver"] != original["silver"]
        or len(gold) != 2028
        or not set(silver) == set(gold) == set(indicators) == set(inventory)
    ):
        raise ValueError("Baseline lineage or population mismatch")
    baseline = {
        aid: {"silver": silver[aid]["output"], "gold": gold[aid]["output"], "indicator": indicators[aid]["output"]}
        for aid in sorted(gold)
    }
    pending = {
        aid for aid, row in inventory.items()
        if row["finding_counts"].get("HISTORICAL_QUARANTINE", 0)
    }
    selected = {}
    unchanged = set()
    refs = []
    for index, (recovery_run, sha) in enumerate(RECOVERY_RUNS):
        root = f"{RECOVERY_SCOPE}/runs/{recovery_run}"
        ref = {"key": f"{root}/manifest.json", "sha256": sha}
        receipt = read(ref)
        rows = population(receipt["assets"])
        if (
            receipt["run_id"] != recovery_run
            or receipt["schema"] != "alpha_edge_aea98_quarantine_recovery_v1"
            or receipt["quality"] != QUALITY
            or receipt["execution_plan_version"] != EXECUTION_PLAN
            or receipt["production_eligible"] is not False
            or receipt["observation_time_verified"] is not False
            or any(receipt[name] != original[name] for name in original)
            or set(rows) != pending
            or receipt["processed_assets"] != len(rows)
            or (index > 0 and receipt["extreme_review_receipt"] != refs[0])
        ):
            raise ValueError(f"Recovery receipt lineage or population mismatch: {recovery_run}")
        refs.append(ref)
        pending = set()
        for aid, row in rows.items():
            if row["baseline"] != baseline[aid] or set(row["outputs"]) != set(original):
                raise ValueError(f"Asset reference mismatch: {aid}")
            state = row["state"]
            if state == "candidate_pass":
                if aid in selected or aid in unchanged:
                    raise ValueError(f"Duplicate recovery outcome: {aid}")
                for name, output in row["outputs"].items():
                    expected = f"{root}/objects/{digest(aid.encode())}/{name}-{output['sha256']}.parquet"
                    if output["key"] != expected:
                        raise ValueError(f"Unexpected recovery object path: {aid}/{name}")
                selected[aid] = (row, ref)
            elif state in ("unchanged", "held") and row["outputs"] == baseline[aid]:
                (pending if state == "held" else unchanged).add(aid)
            else:
                raise ValueError(f"Unknown or inconsistent recovery outcome: {aid}")
    if pending or len(selected) != 894 or len(unchanged) != 213:
        raise ValueError("Incomplete AEA-98 recovery outcomes")

    def audit(aid):
        row, ref = selected.get(aid, (None, None))
        outputs = row["outputs"] if row is not None else baseline[aid]
        if gold[aid]["source"] != silver[aid]["output"] or gold[aid]["calendar"] != silver[aid]["calendar"]:
            raise ValueError(f"Baseline asset lineage mismatch: {aid}")
        calendar_ref = gold[aid]["calendar"]
        calendar = verified_frame(s3, bucket, calendar_ref)
        usd = verified_frame(s3, bucket, outputs["silver"])
        returns = verified_frame(s3, bucket, outputs["gold"])
        features = verified_frame(s3, bucket, outputs["indicator"])
        if any(not frame.asset_id.eq(aid).all() for frame in (usd, returns, features)):
            raise ValueError(f"Asset identity mismatch: {aid}")
        if len(usd) != gold[aid]["rows"] or len(returns) != len(usd) or len(features) != indicators[aid]["rows"]:
            raise ValueError(f"Unexpected row count: {aid}")
        financial = audit_returns(usd, returns, calendar)
        numerical = audit_indicators(returns, features)
        if financial["failures"] or numerical["failures"]:
            raise ValueError(f"Audit failed for {aid}: {financial['failures']} / {numerical['failures']}")
        added = 0
        if row is not None:
            old = verified_frame(s3, bucket, baseline[aid]["gold"]).reset_index(drop=True)
            current = returns.reset_index(drop=True)
            if not old.session_date.equals(current.session_date) or compare_existing(old, current):
                raise ValueError(f"Accepted returns changed: {aid}")
            original_hold = old.historical_quarantine.eq(True)
            expected = old.candidate_expected_session.eq(True)
            if not current.original_historical_quarantine.eq(original_hold).all():
                raise ValueError(f"Original quarantine evidence changed: {aid}")
            recovered = int((expected & original_hold & ~current.historical_quarantine.eq(True)).sum())
            added = int((old[TOTAL_RETURN].isna() & current[TOTAL_RETURN].notna()).sum())
            if recovered != row["proposed_recovery"] or added != row["additional_usd_total_returns"]:
                raise ValueError(f"Recovery metrics differ from receipt: {aid}")
        return {
            "asset_id": aid,
            "outputs": outputs,
            "calendar": calendar_ref,
            "recovery_receipt": ref,
            "source_rows": len(returns),
            "indicator_rows": len(features),
            "available_usd_total_returns": int(returns[TOTAL_RETURN].notna().sum()),
            "additional_usd_total_returns": added,
            "populated_indicator_rows": int(features.close.notna().sum()),
            "historical_quarantine_rows": int(
                (returns.candidate_expected_session.eq(True) & returns.historical_quarantine.eq(True)).sum()
            ),
        }

    reports = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, report in enumerate(pool.map(audit, baseline), 1):
            reports.append(report)
            if i % 25 == 0 or i == len(baseline):
                print(f"[consolidated Gold audit] {i}/{len(baseline)} assets", flush=True)
    metrics = (
        "source_rows", "indicator_rows", "available_usd_total_returns",
        "additional_usd_total_returns", "populated_indicator_rows", "historical_quarantine_rows",
    )
    totals = {field: sum(row[field] for row in reports) for field in metrics}
    expected_added = sum(row["additional_usd_total_returns"] for row, _ in selected.values())
    if (
        totals["additional_usd_total_returns"] != expected_added
        or totals["available_usd_total_returns"] != 7_558_621 + expected_added
    ):
        raise ValueError("Aggregate recovery discrepancy")
    result = {
        "schema": "alpha_edge_aea98_consolidated_gold_candidate_v1",
        "run_id": run_id,
        "state": "candidate_audit_pass",
        "production_eligible": False,
        "observation_time_verified": False,
        "quality": QUALITY,
        "baseline": original,
        "baseline_indicator_receipt": quality["indicator_receipt"],
        "recovery_receipts": refs,
        "asset_count": len(reports),
        "recovered_assets": len(selected),
        "baseline_assets": len(reports) - len(selected),
        "recovered_prefix_rows": sum(row["proposed_recovery"] for row, _ in selected.values()),
        "totals": totals,
        "assets": reports,
    }
    if execute:
        result["receipt"] = put_immutable(
            s3, bucket, f"{SCOPE}/runs/{run_id}/manifest.json", json_bytes(result),
            content_type="application/json", scope=SCOPE,
        )
    return result


def main():
    import boto3

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default="alpha-edge-algo")
    parser.add_argument("--region", default="eu-west-1")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    result = run(boto3.client("s3", region_name=args.region), args.bucket, args.run_id, args.workers, args.execute)
    print(json.dumps({key: value for key, value in result.items() if key != "assets"}, indent=2))


if __name__ == "__main__":
    main()
