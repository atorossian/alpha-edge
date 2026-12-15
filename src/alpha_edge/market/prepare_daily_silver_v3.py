"""Reassemble verified Bronze history and prepare daily Silver session candidates."""

import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from alpha_edge.market import bronze_daily_recovery, ingest_bronze_incremental as bronze
from alpha_edge.market.build_silver_sessions_v3 import prepare_session_candidate
from alpha_edge.market.effective_exchange_calendars import TXSE_POLICY, transfer_history
from alpha_edge.market.lakehouse_v3.registry_v3 import read_registry
from alpha_edge.market.lakehouse_v3.storage import (
    ROOT,
    LakehouseError,
    digest,
    parquet_bytes,
    put_immutable,
    put_json,
    read_object,
    verified_frame,
)
from alpha_edge.market.yahoo_ticker_transitions import for_record

SCOPE = f"{ROOT}/silver/daily/v1"


def assemble_history(s3, bucket, asset, receipt):
    """Use the newest verified observation per session, back to a full seed."""
    frames, lineage, visited = [], [], set()
    transition = for_record(asset)
    while True:
        run_id = receipt["run_id"]
        if run_id in visited:
            raise LakehouseError(f"Circular Bronze lineage for {asset['asset_id']}")
        visited.add(run_id)
        ref = receipt["data"]
        frame = verified_frame(s3, bucket, ref)
        symbol = receipt.get("provider_symbol", asset.get("yahoo_ticker"))
        checked = bronze._check_bars(frame, {**asset, "yahoo_ticker": symbol})
        if checked["duplicate_session_rows"] or checked["rows"] != receipt["validation"]["rows"]:
            raise LakehouseError(f"Invalid Bronze session counts in {run_id} for {asset['asset_id']}")
        if transition is not None:
            labels = frame.session_date.astype(str)
            if symbol == transition.predecessor:
                frame = frame.loc[labels.lt(transition.effective)]
            elif symbol == transition.successor:
                frame = frame.loc[labels.ge(transition.effective)]
        frames.append(frame)
        lineage.append({"run_id": run_id, "data": ref})
        if receipt["schema"] != bronze.SCHEMA_ASSET:
            break
        receipt = bronze._revision_parent(s3, bucket, asset, receipt["baseline_run_id"])
    bars = pd.concat(frames, ignore_index=True)
    return bars.drop_duplicates("session_date").sort_values("session_date").reset_index(drop=True), lineage


def run(s3, bucket, daily, replay_ref, replay, workers):
    plan = json.loads(read_object(s3, bucket, daily["plan_key"])[0])
    identity = plan["sources"]["yahoo"]["identity"]
    fingerprint = replay["source_fingerprint"]
    if (
        identity["fingerprint"] != fingerprint
        or plan["run_id"] != daily["run_id"]
        or plan["end_exclusive"] != daily["end_exclusive"]
    ):
        raise LakehouseError("Daily configuration differs from verified Bronze replay")
    registry_version = identity["watermark_registry_sha256"]
    registry_key = f"{ROOT}/config/registries/registry_{registry_version}.json"
    registry = read_registry(s3, bucket, registry_key, registry_version)
    if registry["source_fingerprint"] != fingerprint:
        raise LakehouseError("Daily Silver registry differs from verified Bronze")
    mappings = {row["asset_id"]: row for row in registry["assets"]}
    assets, _ = bronze.load_universe(s3, bucket, fingerprint)
    if len(assets) != replay["verification"]["expected"]:
        raise LakehouseError("Daily Silver population differs from verified Bronze")
    changed = {row["asset_id"]: row["bronze_data"] for row in replay["verification"]["replay_candidates"]}
    root = f"{SCOPE}/runs/{daily['run_id']}/{replay_ref['sha256']}"

    def prepare(asset):
        aid = asset["asset_id"]
        prefix = f"{root}/assets/{digest(aid.encode())}"
        key = f"{prefix}/manifest.json"
        existing = read_object(s3, bucket, key, optional=True)
        if existing is not None:
            result = json.loads(existing[0])
            if (
                result.get("asset_id") != aid
                or (aid in changed and result.get("bronze_data") != changed[aid])
                or set(result["outputs"]) != {"bars", "calendar", "findings"}
            ):
                raise LakehouseError(f"Incompatible daily Silver checkpoint for {aid}")
            for ref in result["outputs"].values():
                verified_frame(s3, bucket, ref)
            return result
        mapping = mappings[aid]
        if mapping["yahoo_ticker"] != asset["yahoo_ticker"] or not mapping.get("calendar_id"):
            raise LakehouseError(f"Missing compatible session calendar for {aid}")
        receipt = bronze._incremental_commit(s3, bucket, daily["run_id"], asset)
        if receipt is None or (aid in changed and receipt["data"] != changed[aid]):
            raise LakehouseError(f"Missing or incompatible Bronze commit for {aid}")
        cutoff = daily["end_exclusive"]
        date_only_sha = None
        if receipt.get("recovery_evidence"):
            receipt = bronze._incremental_commit(s3, bucket, daily["run_id"], asset, verify_hash=True)
            proof, _ = bronze_daily_recovery.load(s3, bucket, asset, cutoff, receipt["recovery_evidence"])
            cutoff = proof.get("suspended_before_open", cutoff)
            date_only_sha = proof["source"]["sha256"]
        bars, lineage = assemble_history(s3, bucket, asset, receipt)
        if bars.session_date.astype(str).ge(cutoff).any():
            raise LakehouseError(f"Bronze history exceeds the exclusive cutoff for {aid}")
        calendar_id = {"24/7": "CRYPTO_24_7", "FOREX": "YAHOO_FX_WEEKDAYS"}.get(
            mapping["calendar_id"], mapping["calendar_id"]
        )
        history = transfer_history(aid, asset["yahoo_ticker"])
        calendar, findings, _ = prepare_session_candidate(
            bars,
            asset_id=aid,
            symbol=asset["yahoo_ticker"],
            calendar_id=calendar_id,
            end_exclusive=cutoff,
            verified_date_only_sha256=date_only_sha,
            ticker_transition=for_record(asset),
            calendar_history=history,
            txse_policy=TXSE_POLICY,
        )
        outputs = {}
        for name, frame in (("bars", bars), ("calendar", calendar), ("findings", findings)):
            data = parquet_bytes(frame)
            outputs[name] = put_immutable(
                s3,
                bucket,
                f"{prefix}/{name}-{digest(data)}.parquet",
                data,
                content_type="application/vnd.apache.parquet",
                scope=SCOPE,
            )
        result = {"asset_id": aid, "bronze_data": receipt["data"], "lineage": lineage, "outputs": outputs}
        put_json(s3, bucket, key, result)
        return result

    def process(asset):
        try:
            return prepare(asset), None
        except Exception as exc:
            return None, {"asset_id": asset["asset_id"], "error": f"{type(exc).__name__}: {exc}"[:1000]}

    prepared, failures = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (entry, failure) in enumerate(pool.map(process, assets), 1):
            if failure is None:
                prepared.append(entry)
            else:
                failures.append(failure)
            if index % 100 == 0 or index == len(assets):
                print(
                    f"[silver-sessions] {index}/{len(assets)} prepared={len(prepared)} failed={len(failures)}",
                    flush=True,
                )
    if failures:
        return {"state": "failed", "prepared": len(prepared), "failed": len(failures), "failure_details": failures[:10]}
    manifest = put_json(
        s3,
        bucket,
        f"{root}/manifest.json",
        {
            "schema": "alpha_edge_daily_silver_sessions_v1",
            "bronze_replay": replay_ref,
            "end_exclusive": daily["end_exclusive"],
            "registry_version": registry_version,
            "assets": prepared,
        },
    )
    return {"state": "candidate_written", "prepared": len(prepared), "manifest": manifest}
