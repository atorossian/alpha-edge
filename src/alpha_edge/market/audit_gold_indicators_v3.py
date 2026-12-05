"""Independently verify persisted Gold indicator candidates against accepted AEA-96 evidence."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import boto3

from alpha_edge.market.build_gold_indicators_v3 import (
    SCOPE,
    _accepted_assets,
    accepted_previous,
    previous_assets,
    same_dependencies,
)
from alpha_edge.market.gold_indicator_acceptance_v3 import inspect_asset
from alpha_edge.market.gold_indicators_v3 import PREFIX
from alpha_edge.market.lakehouse_v3.storage import (
    ROOT,
    check_id,
    json_bytes,
    put_immutable,
    verified_bytes,
    verified_frame,
)

AUDIT_SCOPE = f"{ROOT}/gold/indicator_acceptance_audits/v1"
COUNTS = ("source_rows", "rows", "excluded_non_session_rows", "held_rows", "segments", "accepted_return_count")


def run(s3, bucket, indicator_ref, audit_run, workers=4, execute=False, *, gold_ref=None, acceptance_ref=None):
    check_id(audit_run)
    if not 1 <= workers <= 16:
        raise ValueError("workers must be between 1 and 16")
    doc = json.loads(verified_bytes(s3, bucket, indicator_ref))
    gold_ref = doc["gold"] if gold_ref is None else gold_ref
    acceptance_ref = doc["acceptance"] if acceptance_ref is None else acceptance_ref
    gold = _accepted_assets(s3, bucket, gold_ref, acceptance_ref)
    assets = {a["asset_id"]: a for a in doc["assets"]}
    selected = doc["selected"]
    root = f"{SCOPE}/runs/{check_id(doc['run_id'])}"
    if (
        indicator_ref["key"] != f"{root}/manifest.json"
        or doc.get("schema") != "alpha_edge_gold_indicators_v1"
        or doc.get("gold") != gold_ref
        or doc.get("acceptance") != acceptance_ref
        or doc.get("price_basis") != "causal_eod_total_return_index_100"
        or doc.get("production_eligible") is not False
        or doc.get("observation_time_verified") is not False
        or not assets
        or len(assets) != len(doc["assets"])
        or len(selected) != len(assets)
        or set(selected) != set(assets)
        or not set(selected) <= set(gold)
        or doc.get("asset_count") != len(assets)
        or doc.get("full_universe") is not (set(assets) == set(gold))
        or len({a["output"]["key"] for a in assets.values()}) != len(assets)
    ):
        raise ValueError("Invalid candidate manifest or lineage")
    totals = Counter()
    for asset in assets.values():
        totals.update(asset["indicator_counts"])
    if doc["indicator_counts"] != dict(totals) or any(doc[c] != sum(a[c] for a in assets.values()) for c in COUNTS):
        raise ValueError("Candidate manifest totals do not reconcile")
    previous_ref = doc.get("previous_candidate")
    replay_receipt = doc.get("replay_receipt")
    if replay_receipt and not previous_ref:
        raise ValueError("Replay has no prior candidate")
    previous = (
        accepted_previous(s3, bucket, previous_ref, replay_receipt)
        if replay_receipt
        else previous_assets(s3, bucket, previous_ref, gold_ref, acceptance_ref)
        if previous_ref
        else {}
    )
    if previous_ref and (
        (not replay_receipt and not set(assets) <= set(previous))
        or doc.get("bollinger_method") != "centered_window_v2"
        or any(type(a.get("reused")) is not bool for a in assets.values())
        or doc.get("reused_assets") != sum(a["reused"] for a in assets.values())
        or doc.get("rebuilt_assets") != sorted(aid for aid, a in assets.items() if not a["reused"])
    ):
        raise ValueError("Invalid repair lineage or counts")
    if replay_receipt and (
        doc.get("removed_assets") != sorted(set(previous) - set(gold))
        or any(doc.get(k) != sum(a[k] for a in assets.values()) for k in ("reused_segments", "rebuilt_segments"))
        or any(a["reused_segments"] + a["rebuilt_segments"] != a["segments"] for a in assets.values())
    ):
        raise ValueError("Invalid replay counts")

    def process(aid):
        asset, upstream = assets[aid], gold[aid]
        if (
            asset["source"] != upstream["output"]
            or asset["calendar"] != upstream["calendar"]
            or asset["source_rows"] != upstream["rows"]
            or (asset.get("reused") is True and (aid not in previous or asset["output"] != previous[aid]["output"]))
            or (replay_receipt and asset.get("reused") is True and not same_dependencies(previous[aid], upstream))
            or (asset.get("reused") is not True and not asset["output"]["key"].startswith(root + "/objects/"))
        ):
            raise ValueError(f"Candidate asset lineage mismatch: {aid}")
        source = verified_frame(s3, bucket, upstream["output"])
        output = verified_frame(s3, bucket, asset["output"])
        if len(source) != upstream["rows"] or not source.asset_id.eq(aid).all():
            raise ValueError(f"Gold source identity or row count mismatch: {aid}")
        report = inspect_asset(source, output)
        report.update(source_rows=len(source), excluded_non_session_rows=len(source) - report["rows"])
        if report.get("accepted_return_count") != upstream["return_counts"][PREFIX + "total_log_return"]:
            report["failures"]["accepted_return_count"] = 1
        for field in (*COUNTS, "indicator_counts"):
            if report.get(field) != asset[field]:
                report["failures"][f"manifest_{field}"] = 1
        return {"asset_id": aid, **report}

    reports = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, report in enumerate(pool.map(process, sorted(assets)), 1):
            reports.append(report)
            if i % 25 == 0 or i == len(assets):
                print(f"[indicator-acceptance] {i}/{len(assets)} assets", flush=True)
    failures = Counter()
    failed = [r for r in reports if r["failures"]]
    for report in failed:
        failures.update(report["failures"])
    result = {
        "schema": "alpha_edge_gold_indicator_acceptance_v1",
        "audit_run": audit_run,
        "indicator": indicator_ref,
        "gold": gold_ref,
        "acceptance": acceptance_ref,
        "full_universe": doc["full_universe"],
        "production_eligible": False,
        "observation_time_verified": False,
        "asset_count": len(reports),
        "passed_assets": len(reports) - len(failed),
        "failed_assets": len(failed),
        "rows": sum(r["rows"] for r in reports),
        "failures": dict(failures),
        "failed_asset_details": failed,
        "state": "fail" if failed else "pass",
    }
    if execute:
        result["receipt"] = put_immutable(
            s3,
            bucket,
            f"{AUDIT_SCOPE}/runs/{audit_run}/manifest.json",
            json_bytes({**result, "assets": reports}),
            content_type="application/json",
            scope=AUDIT_SCOPE,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default="alpha-edge-algo")
    parser.add_argument("--region", default="eu-west-1")
    parser.add_argument("--indicator-run", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--audit-run", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--execute", action="store_true", help="Persist immutable audit receipt")
    args = parser.parse_args()
    ref = {"key": f"{SCOPE}/runs/{check_id(args.indicator_run)}/manifest.json", "sha256": args.manifest_sha256}
    result = run(
        boto3.client("s3", region_name=args.region), args.bucket, ref, args.audit_run, args.workers, args.execute
    )
    print(json.dumps({**result, "failed_asset_details": result["failed_asset_details"][:20]}, indent=2))
    if result["state"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
