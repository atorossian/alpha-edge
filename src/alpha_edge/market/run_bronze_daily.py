"""Plan and resume a daily Bronze run using S3 configuration and checkpoints."""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta, timezone

import boto3

from alpha_edge.market import ingest_bronze_full_history as provider_job
from alpha_edge.market import ingest_bronze_incremental as yahoo_job
from alpha_edge.market.economic_series_registry_v3 import registry as reference_registry
from alpha_edge.market.eodhd_source_v3 import load_mapping
from alpha_edge.market.ingest_bronze_multisource import SOURCES, _run_sources
from alpha_edge.market.lakehouse_v3.registry_v3 import load_active
from alpha_edge.market.lakehouse_v3.storage import (
    ROOT,
    LakehouseError,
    digest,
    put_json,
    read_json,
    read_object,
    verified_bytes,
)

DAILY_ROOT = f"{ROOT}/bronze/daily/v1"
POLICY_KEY = f"{DAILY_ROOT}/policy.json"
POLICY_SCHEMA = "alpha_edge_bronze_daily_policy_v1"
PLAN_SCHEMA = "alpha_edge_bronze_daily_plan_v1"
CHECKPOINT_SCHEMA = "alpha_edge_bronze_daily_checkpoint_v1"
OVERLAP_DAYS = 10
MAX_WINDOW_DAYS = 60


def _day(value: str) -> date:
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise LakehouseError("Daily Bronze cutoff must use YYYY-MM-DD")
    return parsed


def initialize(
    s3, bucket, *, yahoo_parent, yahoo_fallbacks, reference_version, mapping_version, initial_start, promotion_seed=None
):
    """Validate and store the one-time setup for a bucket's daily runner."""
    for run_id in (yahoo_parent, *yahoo_fallbacks):
        if not provider_job.SAFE_RUN.fullmatch(run_id):
            raise LakehouseError("Invalid Yahoo seed run ID")
        for root, schema in (
            (yahoo_job.INCREMENTAL_ROOT, yahoo_job.SCHEMA_RUN),
            (provider_job.BRONZE_ROOT, "alpha_edge_full_history_run_v1"),
        ):
            stored = read_object(s3, bucket, f"{root}/runs/{run_id}/run.json", optional=True)
            if stored is not None:
                body = json.loads(stored[0])
                if body.get("schema") != schema or body.get("run_id") != run_id or not body["requested_asset_ids"]:
                    raise LakehouseError(f"Incompatible Yahoo seed run: {run_id}")
                break
        else:
            raise LakehouseError(f"Unknown Yahoo seed run: {run_id}")
    reference_registry(s3, bucket, reference_version)
    active, _ = load_active(s3, bucket)
    compatible = load_mapping(s3, bucket, active["assets"], mapping_version, exclusions=[])
    if not compatible:
        raise LakehouseError("No compatible EODHD mappings for the active universe")
    policy = {
        "schema": POLICY_SCHEMA,
        "yahoo_parent_run_id": yahoo_parent,
        "yahoo_fallback_parent_run_ids": list(yahoo_fallbacks),
        "reference_registry_version": reference_version,
        "eodhd_mapping_version": mapping_version,
        "initial_start": {source: _day(initial_start).isoformat() for source in SOURCES if source != "yahoo"},
    }
    if promotion_seed is not None:
        seed = json.loads(verified_bytes(s3, bucket, promotion_seed))
        for name, schema in (
            ("adjustment_audit", "alpha_edge_aea94_consolidated_audit_v1"),
            ("fx_audit", "alpha_edge_fx_reference_audit_v1"),
        ):
            artifact = json.loads(verified_bytes(s3, bucket, seed[name]))
            if artifact.get("schema") != schema:
                raise LakehouseError(f"Incompatible daily promotion seed: {name}")
        policy["promotion_seed"] = promotion_seed
    return put_json(s3, bucket, POLICY_KEY, policy)


def _latest_checkpoint(s3, bucket, source, end, identity):
    prefixes = [f"{DAILY_ROOT}/checkpoints/{source}/"]
    if source == "yahoo":
        prefixes.append(f"{DAILY_ROOT}/partial_checkpoints/{source}/")
    keys = [
        (item["Key"][len(prefix) : -5], item["Key"])
        for prefix in prefixes
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
        for item in page.get("Contents", [])
        if item["Key"].endswith(".json") and item["Key"][len(prefix) : -5] < end
    ]
    for label, key in sorted(keys, reverse=True):
        receipt = read_json(s3, bucket, key)
        cutoff = _day(label).isoformat()
        if (
            receipt.get("schema") != CHECKPOINT_SCHEMA
            or receipt.get("source") != source
            or receipt.get("end_exclusive") != cutoff
            or receipt.get("run_id") != f"bronze-daily-{cutoff}"
        ):
            raise LakehouseError(f"Invalid daily Bronze checkpoint: {key}")
        if receipt.get("identity") == identity:
            return receipt
    return None


def _build_plan(s3, bucket, end):
    policy_raw, _ = read_object(s3, bucket, POLICY_KEY)
    policy = json.loads(policy_raw)
    if policy.get("schema") != POLICY_SCHEMA:
        raise LakehouseError("Unsupported daily Bronze policy")
    registry, pointer = load_active(s3, bucket)
    fingerprint = registry["source_fingerprint"]
    if pointer.get("source_fingerprint") != fingerprint:
        raise LakehouseError("Active universe pointer differs from the registry snapshot")
    calendar = pointer["registry_sha256"]
    plan = {
        "schema": PLAN_SCHEMA,
        "run_id": f"bronze-daily-{end}",
        "end_exclusive": end,
        "policy_sha256": digest(policy_raw),
        "sources": {},
    }
    if "promotion_seed" in policy:
        plan["promotion_seed"] = policy["promotion_seed"]
    for source in SOURCES:
        identity = {}
        if source in {"yahoo", "eodhd"}:
            identity["fingerprint"] = fingerprint
            if source == "yahoo":
                identity["watermark_registry_sha256"] = calendar
            else:
                identity["mapping_version"] = policy["eodhd_mapping_version"]
        else:
            identity["fingerprint"] = policy["reference_registry_version"]
        checkpoint = _latest_checkpoint(s3, bucket, source, end, identity)
        inputs = {}
        if source == "yahoo":
            inputs = {
                "parent_run_id": checkpoint["run_id"] if checkpoint else policy["yahoo_parent_run_id"],
                "fallback_parent_run_ids": [] if checkpoint else policy.get("yahoo_fallback_parent_run_ids", []),
            }
        else:
            start = (
                _day(checkpoint["end_exclusive"]) - timedelta(days=OVERLAP_DAYS)
                if checkpoint
                else _day(policy["initial_start"][source])
            )
            inputs["start"] = start.isoformat()
            if not 0 < (_day(end) - start).days <= MAX_WINDOW_DAYS:
                inputs["blocked"] = "bounded_window_requires_backfill"
        plan["sources"][source] = {"identity": identity, "inputs": inputs}
    return plan


def run(s3, bucket, *, end=None, region=provider_job.DEFAULT_REGION, workers=4, execute=False):
    cutoff = _day(end) if end else datetime.now(timezone.utc).date()
    if cutoff > datetime.now(timezone.utc).date():
        raise LakehouseError("Daily Bronze cutoff exceeds current UTC date")
    end = cutoff.isoformat()
    run_id = f"bronze-daily-{end}"
    plan_key = f"{DAILY_ROOT}/runs/{run_id}/plan.json"
    existing = read_object(s3, bucket, plan_key, optional=True)
    if existing is None:
        plan = _build_plan(s3, bucket, end)
        if execute:
            put_json(s3, bucket, plan_key, plan)
    else:
        plan = json.loads(existing[0])
        if plan.get("schema") != PLAN_SCHEMA or plan.get("run_id") != run_id or plan.get("end_exclusive") != end:
            raise LakehouseError("Stored daily Bronze plan differs from requested cutoff")
    plan_results = plan["sources"]

    def run_source(source, write):
        item = plan_results[source]
        identity, inputs = item["identity"], item["inputs"]
        if inputs.get("blocked"):
            return {"state": "provider_error", "phase": "preflight", "reason": inputs["blocked"]}
        checkpoint_key = f"{DAILY_ROOT}/checkpoints/{source}/{end}.json"
        checkpoint = read_object(s3, bucket, checkpoint_key, optional=True)
        if checkpoint is not None:
            receipt = json.loads(checkpoint[0])
            if receipt.get("plan_sha256") != digest(provider_job._json_bytes(plan)):
                raise LakehouseError("Current checkpoint is pinned to a different daily plan")
            return receipt["report"]
        kwargs = dict(bucket=bucket, end=end, run_id=run_id, workers=workers, execute=write, **identity, **inputs)
        if source == "yahoo":
            kwargs["fallback_parent_run_ids"] = tuple(inputs["fallback_parent_run_ids"])
            recovery_key = f"{DAILY_ROOT}/runs/{run_id}/yahoo_recovery.json"
            recovery = read_object(s3, bucket, recovery_key, optional=True)
            if recovery is not None:
                payload, metadata = recovery
                document = json.loads(payload)
                if (
                    metadata.get("sha256") != digest(payload)
                    or document.get("schema") != "alpha_edge_yahoo_baseline_recovery_v1"
                    or document.get("run_id") != run_id
                    or document.get("source_fingerprint") != identity["fingerprint"]
                    or document.get("plan_sha256") != digest(provider_job._json_bytes(plan))
                ):
                    raise LakehouseError("Yahoo baseline recovery differs from the pinned daily plan")
                kwargs["recovery_parents"] = document["parents"]
            report = yahoo_job.ingest(s3, **kwargs, detect_revisions=True)
        else:
            report = provider_job.ingest(
                s3, **kwargs, region=region, provider=source, allow_unmapped_eodhd=source == "eodhd"
            )
        if not write:
            return report
        # Yahoo resolves each asset through its parent lineage, so a partially
        # successful run can still provide validated baselines for other assets.
        if source == "yahoo":
            verified = yahoo_job.verify(
                s3, bucket, fingerprint=identity["fingerprint"], run_id=run_id, allow_partial_replay=True
            )
            replay = {
                "schema": "alpha_edge_bronze_daily_replay_inputs_v1",
                "run_id": run_id,
                "source_fingerprint": identity["fingerprint"],
                "verification": verified,
            }
            replay_key = f"{DAILY_ROOT}/runs/{run_id}/replay/{digest(provider_job._json_bytes(replay))}.json"
            put_json(s3, bucket, replay_key, replay)
            report["replay_input_key"] = replay_key
            report["replay_assets"] = len(verified["replay_candidates"])
            report["review_required"] = len(verified["review_required"])
            if verified["corrupt"] or not verified["committed"]:
                return {**report, "state": "provider_error", "phase": "verify", "corrupt": verified["corrupt"]}
        elif report["failed"]:
            return report
        else:
            verified = provider_job.verify(
                s3, bucket, fingerprint=identity["fingerprint"], run_id=run_id, provider=source
            )
            if verified["state"] != "pass":
                return {**report, "state": "provider_error", "phase": "verify", "verification": verified}
        # A partial Yahoo receipt can seed tomorrow's per-asset resolution.
        # Keep it separate from the marker that skips same-cutoff execution.
        report = {k: v for k, v in report.items() if k != "successes"}
        if report["failed"]:
            checkpoint_key = f"{DAILY_ROOT}/partial_checkpoints/{source}/{end}.json"
        if read_object(s3, bucket, checkpoint_key, optional=True) is None:
            put_json(
                s3,
                bucket,
                checkpoint_key,
                {
                    "schema": CHECKPOINT_SCHEMA,
                    "source": source,
                    "identity": identity,
                    "run_id": run_id,
                    "end_exclusive": end,
                    "plan_sha256": digest(provider_job._json_bytes(plan)),
                    "report": report,
                },
            )
        return report

    reports = _run_sources(SOURCES, run_source, execute)
    return {
        "run_id": run_id,
        "end_exclusive": end,
        "plan_key": plan_key,
        **({"promotion_seed": plan["promotion_seed"]} if "promotion_seed" in plan else {}),
        "providers": {name: {k: v for k, v in report.items() if k != "planned"} for name, report in reports.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default=provider_job.DEFAULT_BUCKET)
    parser.add_argument("--region", default=provider_job.DEFAULT_REGION)
    parser.add_argument("--end", help="Exclusive date, default is today's UTC date")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--promote", action="store_true", help="Build and audit Silver and Gold candidates")
    parser.add_argument("--promotion-input-key")
    parser.add_argument("--promotion-input-sha256")
    parser.add_argument("--initialize", action="store_true", help="Write the one-time S3 policy")
    parser.add_argument("--yahoo-parent-run-id")
    parser.add_argument("--yahoo-fallback-parent-run-id", action="append", default=[])
    parser.add_argument("--reference-registry-version")
    parser.add_argument("--eodhd-mapping-version")
    parser.add_argument("--initial-start")
    parser.add_argument("--promotion-seed-key")
    parser.add_argument("--promotion-seed-sha256")
    args = parser.parse_args()
    s3 = boto3.client("s3", region_name=args.region)
    setup = (args.yahoo_parent_run_id, args.reference_registry_version, args.eodhd_mapping_version, args.initial_start)
    if args.promote and (not args.execute or args.initialize):
        parser.error("--promote requires a daily --execute run")
    if (args.promotion_input_key or args.promotion_input_sha256) and (
        not args.promote or not args.promotion_input_key or not args.promotion_input_sha256
    ):
        parser.error("Promotion inputs require --promote and both the S3 key and SHA-256")
    if (args.promotion_seed_key or args.promotion_seed_sha256) and (
        not args.initialize or not args.promotion_seed_key or not args.promotion_seed_sha256
    ):
        parser.error("Promotion seed requires --initialize and both its S3 key and SHA-256")
    if args.initialize:
        if not all(setup) or not args.execute or args.end:
            parser.error("Initialization requires --execute and all four seed inputs, without --end")
        result = initialize(
            s3,
            args.bucket,
            yahoo_parent=args.yahoo_parent_run_id,
            yahoo_fallbacks=args.yahoo_fallback_parent_run_id,
            reference_version=args.reference_registry_version,
            mapping_version=args.eodhd_mapping_version,
            initial_start=args.initial_start,
            promotion_seed=(
                {"key": args.promotion_seed_key, "sha256": args.promotion_seed_sha256}
                if args.promotion_seed_key
                else None
            ),
        )
        print(json.dumps(result, indent=2))
        return
    if any(setup) or args.yahoo_fallback_parent_run_id:
        parser.error("Seed inputs are only used with --initialize")
    result = run(
        s3,
        args.bucket,
        end=args.end,
        region=args.region,
        workers=args.workers,
        execute=args.execute,
    )
    if args.promote:
        from alpha_edge.market.promote_daily_v3 import run as promote

        inputs = (
            {"key": args.promotion_input_key, "sha256": args.promotion_input_sha256}
            if args.promotion_input_key
            else None
        )
        result["promotion"] = promote(s3, args.bucket, result, inputs, args.workers)
    print(json.dumps(result, indent=2))
    if args.promote and result["promotion"]["state"] != "candidate_pass":
        raise SystemExit(2)
    if any(row.get("failed") or row["state"] == "provider_error" for row in result["providers"].values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
