"""Read back every immutable Gold asset and independently audit financial arithmetic."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import boto3

from alpha_edge.market.gold_return_acceptance_v3 import inspect_asset
from alpha_edge.market.lakehouse_v3.storage import (
    ROOT,
    check_id,
    json_bytes,
    put_immutable,
    verified_bytes,
    verified_frame,
)

GOLD_SCOPE = f"{ROOT}/gold/return_candidates/v1"
AUDIT_SCOPE = f"{ROOT}/gold/return_acceptance_audits/v1"


def run(s3, bucket, gold_ref, audit_run, workers=4, execute=False, only=None):
    check_id(audit_run)
    if not 1 <= workers <= 16:
        raise ValueError("workers must be between 1 and 16")
    gold = json.loads(verified_bytes(s3, bucket, gold_ref))
    silver = json.loads(verified_bytes(s3, bucket, gold["silver"]))
    if (
        gold.get("schema") != "alpha_edge_gold_returns_v1"
        or silver.get("schema") != "alpha_edge_silver_usd_candidate_v1"
        or gold.get("production_eligible") is not False
        or silver.get("production_eligible") is not False
        or gold.get("observation_time_verified") is not False
        or silver.get("observation_time_verified") is not False
    ):
        raise ValueError("Unexpected source contract or production eligibility")
    upstream = {a["asset_id"]: a for a in silver["assets"]}
    output = {a["asset_id"]: a for a in gold["assets"]}
    if (
        len(upstream) != len(silver["assets"])
        or len(output) != len(gold["assets"])
        or set(upstream) != set(silver["selected"])
        or set(output) != set(gold["selected"])
        or set(output) != set(upstream)
        or len({a["output"]["key"] for a in output.values()}) != len(output)
        or not output
        or (only and not set(only) <= set(output))
    ):
        raise ValueError("Gold and Silver populations do not exactly reconcile")

    def process(aid):
        a = output[aid]
        s = upstream[aid]
        if a["source"] != s["output"] or a["calendar"] != s["calendar"] or a["rows"] != s["rows"]:
            raise ValueError(f"Manifest lineage mismatch: {aid}")
        frame = verified_frame(s3, bucket, a["output"])
        source = verified_frame(s3, bucket, s["output"])
        calendar = verified_frame(s3, bucket, s["calendar"])
        if len(frame) != a["rows"] or len(source) != s["rows"] or not frame.asset_id.eq(aid).all():
            raise ValueError(f"Persisted row count or identity mismatch: {aid}")
        report = inspect_asset(source, frame, calendar)
        if report.get("return_counts") != a["return_counts"]:
            report["failures"]["manifest_return_count_mismatch"] = 1
        return {"asset_id": aid, **report}

    selected = sorted(only or output)
    reports = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, report in enumerate(pool.map(process, selected), 1):
            reports.append(report)
            if i % 25 == 0 or i == len(selected):
                print(f"[gold-acceptance] {i}/{len(selected)} assets", flush=True)
    failures = Counter()
    counts = Counter()
    for report in reports:
        failures.update(report["failures"])
        counts.update(report.get("return_counts", {}))
    failed = [r for r in reports if r["failures"]]
    doc = {
        "schema": "alpha_edge_gold_return_acceptance_v1",
        "audit_run": audit_run,
        "gold": gold_ref,
        "silver": gold["silver"],
        "production_eligible": False,
        "observation_time_verified": False,
        "full_universe": not only,
        "asset_count": len(reports),
        "passed_assets": len(reports) - len(failed),
        "failed_assets": len(failed),
        "rows": sum(r["rows"] for r in reports),
        "return_counts": dict(counts),
        "failures": dict(failures),
        "failed_asset_details": failed,
        "manual_gap_boundaries": sum(r.get("manual_gap_boundaries", 0) for r in reports),
        "state": "fail" if failed else "pass",
    }
    if execute:
        doc["receipt"] = put_immutable(
            s3,
            bucket,
            f"{AUDIT_SCOPE}/runs/{audit_run}/manifest.json",
            json_bytes({**doc, "assets": reports}),
            content_type="application/json",
            scope=AUDIT_SCOPE,
        )
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default="alpha-edge-algo")
    parser.add_argument("--region", default="eu-west-1")
    parser.add_argument("--gold-run", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--audit-run", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", action="append")
    parser.add_argument("--execute", action="store_true", help="Write only immutable audit evidence")
    args = parser.parse_args()
    gold_ref = {
        "key": f"{GOLD_SCOPE}/runs/{check_id(args.gold_run)}/manifest.json",
        "sha256": args.manifest_sha256,
    }
    doc = run(
        boto3.client("s3", region_name=args.region),
        args.bucket,
        gold_ref,
        args.audit_run,
        args.workers,
        args.execute,
        args.only,
    )
    print(json.dumps({**doc, "failed_asset_details": doc["failed_asset_details"][:20]}, indent=2))
    if doc["state"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
