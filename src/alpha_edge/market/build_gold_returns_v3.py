"""Build immutable, non-production Gold return candidates from pinned Silver USD."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import boto3

from alpha_edge.market.build_silver_usd_v3 import POLICY
from alpha_edge.market.gold_returns_v3 import SCHEMA, build_returns
from alpha_edge.market.lakehouse_v3.storage import (
    ROOT,
    check_id,
    digest,
    json_bytes,
    parquet_bytes,
    put_immutable,
    verified_bytes,
    verified_frame,
)

SCOPE = f"{ROOT}/gold/return_candidates/v1"


def run(s3, bucket, silver_ref, run_id, only=None, workers=4, execute=False):
    check_id(run_id)
    if not 1 <= workers <= 16:
        raise ValueError("workers must be between 1 and 16")
    silver = json.loads(verified_bytes(s3, bucket, silver_ref))
    if (
        silver.get("schema") != "alpha_edge_silver_usd_candidate_v1"
        or silver.get("policy") != POLICY
        or silver.get("production_eligible") is not False
        or silver.get("observation_time_verified") is not False
    ):
        raise ValueError("Expected the final AEA-95 Silver USD candidate policy")
    assets = silver["assets"]
    ids = {a["asset_id"] for a in assets}
    if not ids or len(ids) != len(assets) or ids != set(silver["selected"]) or (only and not set(only) <= ids):
        raise ValueError("Invalid Silver candidate asset selection")
    selected = [a for a in assets if not only or a["asset_id"] in only]
    root = f"{SCOPE}/runs/{run_id}"
    config = {
        "schema": SCHEMA,
        "run_id": run_id,
        "silver": silver_ref,
        "selected": sorted(a["asset_id"] for a in selected),
        "production_eligible": False,
        "observation_time_verified": False,
    }

    def save(key, payload, content_type):
        return put_immutable(s3, bucket, key, payload, content_type=content_type, scope=SCOPE)

    if execute:
        save(f"{root}/config.json", json_bytes(config), "application/json")

    def process(asset):
        aid = asset["asset_id"]
        source = verified_frame(s3, bucket, asset["output"])
        if len(source) != asset["rows"] or not source.asset_id.eq(aid).all():
            raise ValueError(f"Silver identity or row count mismatch: {aid}")
        result = build_returns(source)
        report = {
            "asset_id": aid,
            "source": asset["output"],
            "calendar": asset["calendar"],
            "rows": len(result),
            "return_counts": {
                col: int(result[col].count())
                for col in result.columns
                if col.startswith("gold_") and col.endswith("_return")
            },
        }
        if execute:
            payload = parquet_bytes(result)
            report["output"] = save(
                f"{root}/objects/{digest(aid.encode())}/{digest(payload)}.parquet",
                payload,
                "application/vnd.apache.parquet",
            )
        return report

    reports = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, report in enumerate(pool.map(process, selected), 1):
            reports.append(report)
            if i % 25 == 0 or i == len(selected):
                print(f"[gold-returns] {i}/{len(selected)} assets", flush=True)
    doc = {**config, "assets": reports}
    if execute:
        doc["manifest"] = save(f"{root}/manifest.json", json_bytes(doc), "application/json")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default="alpha-edge-algo")
    parser.add_argument("--region", default="eu-west-1")
    parser.add_argument("--silver-key", required=True)
    parser.add_argument("--silver-sha256", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--only", action="append")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    doc = run(
        boto3.client("s3", region_name=args.region),
        args.bucket,
        {"key": args.silver_key, "sha256": args.silver_sha256},
        args.run_id,
        args.only,
        args.workers,
        args.execute,
    )
    counts = {}
    for asset in doc["assets"]:
        for column, count in asset["return_counts"].items():
            counts[column] = counts.get(column, 0) + count
    print(
        json.dumps(
            {
                **doc,
                "asset_count": len(doc["assets"]),
                "return_counts": counts,
                "assets": doc["assets"] if len(doc["assets"]) <= 15 else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
