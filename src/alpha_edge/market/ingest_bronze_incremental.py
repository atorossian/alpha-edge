"""Incremental Yahoo daily Bronze acquisition: read S3 committed state, request dates only.

This module deliberately does not modify the immutable full-history ingestion
contract or production v1/v2 datasets. It follows the existing-state decision
in ingest_market_data.py: read last successful observation per asset, fetch
from that date, and keep an explicit bounded overlap for revisions.

Full historical data is NEVER requested by this module. Assets lacking a
verified S3 parent commit fail closed; use a separate deliberate backfill.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import time
import uuid
from datetime import date, datetime, timedelta, timezone
from importlib.metadata import version
from typing import Any, Callable

import boto3
import pandas as pd

from alpha_edge.market.effective_exchange_calendars import TXSE_POLICY, effective_schedule, transfer_history
from alpha_edge.market.ingest_bronze_full_history import (
    BRONZE_ROOT,
    DEFAULT_BUCKET,
    DEFAULT_REGION,
    SAFE_RUN,
    SHA_RE,
    BronzeIngestError,
    _check_bars,
    _completed,
    _digest,
    _get_optional,
    _json_bytes,
    _print_progress,
    _read,
    load_universe,
)
from alpha_edge.market.ingest_bronze_yahoo_v2 import acquire_yahoo_bars
from alpha_edge.market.lakehouse_v3.registry_v3 import read_registry
from alpha_edge.market.lakehouse_v3.storage import ROOT, LakehouseError, parquet_bytes, put_immutable

INCREMENTAL_ROOT = "market/lake_v3/bronze/incremental"
SCHEMA_RUN = "alpha_edge_bronze_incremental_run_v1"
SCHEMA_ASSET = "alpha_edge_bronze_incremental_asset_v1"


def _put_immutable(s3: Any, bucket: str, key: str, payload: bytes, content_type: str) -> None:
    try:
        put_immutable(s3, bucket, key, payload, content_type=content_type, scope=INCREMENTAL_ROOT)
    except LakehouseError as exc:
        raise BronzeIngestError(str(exc)) from exc


def _asset_prefix(run_id: str, asset_id: str) -> str:
    return f"{INCREMENTAL_ROOT}/runs/{run_id}/assets/{_digest(asset_id.encode('utf-8'))}"


def _incremental_commit(s3: Any, bucket: str, run_id: str, record: dict, *, verify_hash: bool = False) -> dict | None:
    prefix = _asset_prefix(run_id, record["asset_id"])
    blob = _get_optional(s3, bucket, prefix + "/manifest.json")
    if blob is None:
        return None
    manifest = json.loads(blob)
    if (
        manifest.get("schema") != SCHEMA_ASSET
        or manifest.get("asset_id") != record["asset_id"]
        or manifest.get("provider_symbol") != record["yahoo_ticker"]
        or manifest.get("run_id") != run_id
        or manifest.get("status") != "committed"
    ):
        raise BronzeIngestError(f"Incompatible incremental manifest: {prefix}")
    ref = manifest.get("data", {})
    key = ref.get("key", "")
    if not key.startswith(prefix + "/objects/") or not key.endswith(".parquet"):
        raise BronzeIngestError(f"Unsafe incremental S3 data reference: {key}")
    if verify_hash:
        payload = _read(s3, bucket, key)
        if len(payload) != ref.get("bytes") or _digest(payload) != ref.get("sha256"):
            raise BronzeIngestError(f"Incremental data bytes corrupt: {key}")
        bars = pd.read_parquet(io.BytesIO(payload))
        if len(bars) != manifest["validation"]["rows"]:
            raise BronzeIngestError(f"Incremental Parquet row count mismatch: {key}")
        if "watermark" in manifest:
            _check_watermark(bars, manifest["baseline_session"], manifest["watermark"])
    else:
        head = s3.head_object(Bucket=bucket, Key=key)
        if head.get("ContentLength") != ref.get("bytes") or head.get("Metadata", {}).get("sha256") != ref.get("sha256"):
            raise BronzeIngestError(f"Incremental data object metadata mismatch: {key}")
    return manifest


def _find_parent(
    s3: Any,
    bucket: str,
    parent_run_id: str,
    record: dict,
    *,
    fallback_parent_run_ids: tuple[str, ...] = (),
    run_configs: dict[str, dict] | None = None,
    watermark_policy: dict | None = None,
) -> tuple[dict, str]:
    """Resolve the first available committed history in the pinned parent order.

    No silent source-ticker substitutions and no old v1/v2 market lake reads.
    """
    configs = {} if run_configs is None else run_configs
    searched = set()
    pending = [(run_id, ()) for run_id in reversed((parent_run_id, *fallback_parent_run_ids))]
    while pending:
        current, ancestors = pending.pop()
        if not isinstance(current, str) or not SAFE_RUN.fullmatch(current) or current in ancestors:
            raise BronzeIngestError(f"Circular/invalid Bronze parent run lineage: {current}")
        if current in searched:
            continue
        if len(searched) >= 100:
            raise BronzeIngestError(f"Bronze parent lineage exceeds 100 runs: {current}")
        searched.add(current)
        if current not in configs:
            raw = _get_optional(s3, bucket, f"{INCREMENTAL_ROOT}/runs/{current}/run.json")
            schema = SCHEMA_RUN
            if raw is None:
                raw = _get_optional(s3, bucket, f"{BRONZE_ROOT}/runs/{current}/run.json")
                schema = "alpha_edge_full_history_run_v1"
            if raw is None:
                raise BronzeIngestError(f"Missing pinned Bronze parent run: {current}")
            config = json.loads(raw)
            if config.get("schema") != schema or config.get("run_id") != current:
                raise BronzeIngestError(f"Unrecognized Bronze parent run configuration: {current}")
            configs[current] = config
        config = configs[current]
        if config["schema"] == SCHEMA_RUN:
            eligible = watermark_policy is None or config.get("watermark_policy") == watermark_policy
            if eligible and record["asset_id"] in config.get("requested_asset_ids", []):
                receipt = _incremental_commit(s3, bucket, current, record)
                if receipt is not None:
                    _check_watermark_receipt(receipt, watermark_policy)
                    return receipt, current
            parents = (config.get("parent_run_id"), *config.get("fallback_parent_run_ids", []))
            pending.extend((run_id, (*ancestors, current)) for run_id in reversed(parents))
        elif record["asset_id"] in config.get("requested_asset_ids", []):
            receipt = _completed(s3, bucket, run_id=current, record=record, verify_hash=False)
            if receipt is not None:
                return receipt, current
    raise BronzeIngestError(f"No baseline commit for {record['asset_id']} in pinned Bronze parent runs")


def _window(parent_manifest: dict, *, end: str, overlap_days: int, max_staleness_days: int) -> tuple[str, str]:
    session = parent_manifest.get("validation", {}).get("last_session")
    try:
        last = date.fromisoformat(str(session))
        final = date.fromisoformat(end)
    except (TypeError, ValueError) as exc:
        raise BronzeIngestError(f"Invalid parent last_session={session} or end={end}") from exc
    if last >= final:
        raise BronzeIngestError(f"Parent last_session {last} is not before exclusive end {end}")
    if (final - last).days > max_staleness_days:
        raise BronzeIngestError(
            f"Stale baseline {last}: >{max_staleness_days} calendar days before {final}; "
            "review security/source history; refusing unbounded incremental fetch"
        )
    return (last - timedelta(days=overlap_days)).isoformat(), last.isoformat()


def _session_watermark(mapping: dict, baseline: str, end: str) -> dict:
    calendar = mapping["calendar_id"]
    first = date.fromisoformat(baseline) + timedelta(days=1)
    last = date.fromisoformat(end) - timedelta(days=1)
    history = transfer_history(mapping["asset_id"], mapping["yahoo_ticker"])
    if first > last:
        days = pd.DatetimeIndex([])
    elif calendar in {"24/7", "FOREX"}:
        days = pd.date_range(first, last, freq="D" if calendar == "24/7" else "B")
    else:
        history = history or [{"effective_from": None, "calendar_id": calendar}]
        schedule = effective_schedule(history, first, last, TXSE_POLICY)
        if not schedule.empty and schedule["market_close"].gt(pd.Timestamp(end, tz="UTC")).any():
            raise BronzeIngestError(f"{calendar}: requested window extends past the UTC finality cutoff")
        days = schedule.index
    expected = days.strftime("%Y-%m-%d").tolist()
    return {
        "calendar_id": calendar,
        "expected_sessions": expected,
        "last_complete_session": expected[-1] if expected else baseline,
    }


def _check_watermark(bars: pd.DataFrame, baseline: str, watermark: dict) -> None:
    labels = bars["session_date"].astype(str)
    if not labels.eq(baseline).any():
        raise BronzeIngestError("Calendar coverage lacks the baseline session")
    new = bars.loc[labels.gt(baseline)]
    sessions = new["session_date"].astype(str)
    expected = set(watermark["expected_sessions"])
    missing, unexpected = sorted(expected - set(sessions)), sorted(set(sessions) - expected)
    if missing or unexpected or sessions.duplicated().any():
        raise BronzeIngestError(
            f"Calendar coverage incomplete: missing={missing}, unexpected={unexpected}, "
            f"duplicate_rows={int(sessions.duplicated(keep=False).sum())}"
        )
    if labels.max() != watermark["last_complete_session"]:
        raise BronzeIngestError("Calendar watermark differs from the last observed session")
    close = pd.to_numeric(new["close"], errors="coerce")
    if not (close.gt(0) & close.lt(float("inf"))).fillna(False).all():
        raise BronzeIngestError("Calendar coverage includes a new session without a valid close")


def _check_watermark_receipt(manifest: dict, policy: dict | None) -> None:
    if policy is not None:
        watermark = manifest.get("watermark", {})
        if watermark.get("last_complete_session") != manifest["validation"]["last_session"]:
            raise BronzeIngestError("Incremental commit has an invalid or missing calendar watermark")


def _audit(
    s3: Any, bucket: str, run_id: str, status: str, *, record: dict | None = None, details: dict | None = None
) -> None:
    stamp = datetime.now(timezone.utc)
    key = f"{INCREMENTAL_ROOT}/runs/{run_id}/audit/dt={stamp:%Y-%m-%d}/{stamp:%H%M%S}-{uuid.uuid4().hex}.json"
    payload = {
        "schema": "alpha_edge_bronze_incremental_audit_v1",
        "event_type": "build_dataset",
        "source_script": "ingest_bronze_incremental.py",
        "run_id": run_id,
        "timestamp_utc": stamp.isoformat(),
        "status": status,
        "asset_id": record["asset_id"] if record else None,
        "provider_symbol": record["yahoo_ticker"] if record else None,
        "metadata": details or {},
    }
    _put_immutable(s3, bucket, key, _json_bytes(payload), "application/json")


def _acquire(
    s3: Any,
    bucket: str,
    record: dict,
    *,
    run_id: str,
    start: str,
    end: str,
    baseline_session: str,
    baseline_run_id: str,
    retry_count: int,
    retry_delay: float,
    sleep: Callable[[float], None],
    ticker_factory: Callable | None,
    watermark: dict | None,
) -> dict:
    failure = None
    for attempt in range(retry_count + 1):
        try:
            bars, provenance = acquire_yahoo_bars(
                record["asset_id"],
                record["yahoo_ticker"],
                start=start,
                end=end,
                batch_id=run_id,
                currency_hint=record["currency_hint"],
                full_history=False,
                ticker_factory=ticker_factory,
            )
            validation = _check_bars(bars, record)
            sessions = bars["session_date"].astype(str)
            try:
                canonical_dates = all(date.fromisoformat(day).isoformat() == day for day in sessions.unique())
            except ValueError as exc:
                raise BronzeIngestError("Yahoo response contains an invalid session date") from exc
            if not canonical_dates or sessions.lt(start).any() or sessions.ge(end).any():
                raise BronzeIngestError(
                    f"Yahoo response contains sessions outside the requested window [{start}, {end})"
                )
            validation["new_rows_since_baseline"] = int(sessions.gt(baseline_session).sum())
            validation["overlap_rows"] = int(sessions.le(baseline_session).sum())
            if not sessions.eq(baseline_session).any():
                raise BronzeIngestError(
                    f"{record['asset_id']}: Yahoo response lacks last committed "
                    f"session {baseline_session} in required overlap"
                )
            if watermark is not None:
                _check_watermark(bars, baseline_session, watermark)
            payload = parquet_bytes(bars)
            prefix = _asset_prefix(run_id, record["asset_id"])
            sha = _digest(payload)
            data_key = f"{prefix}/objects/{sha}.parquet"
            _put_immutable(s3, bucket, data_key, payload, "application/vnd.apache.parquet")
            manifest = {
                "schema": SCHEMA_ASSET,
                "run_id": run_id,
                "asset_id": record["asset_id"],
                "broker_ticker": record["ticker"],
                "provider_symbol": record["yahoo_ticker"],
                "status": "committed",
                "mode": "incremental",
                "start_inclusive": start,
                "end_exclusive": end,
                "baseline_session": baseline_session,
                "baseline_run_id": baseline_run_id,
                "overlap_is_raw_revision_evidence": True,
                "source_values_preserved": True,
                "data": {"key": data_key, "bytes": len(payload), "sha256": sha},
                "validation": validation,
                "provenance": provenance,
            }
            if watermark is not None:
                manifest["watermark"] = watermark
            _put_immutable(s3, bucket, prefix + "/manifest.json", _json_bytes(manifest), "application/json")
            _incremental_commit(s3, bucket, run_id, record, verify_hash=False)
            return manifest
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            failure = exc
            if attempt < retry_count:
                sleep(retry_delay * (2**attempt))
    raise BronzeIngestError(f"{record['asset_id']} ({record['yahoo_ticker']}): {type(failure).__name__}: {failure}")


def ingest(
    s3: Any,
    bucket: str,
    *,
    fingerprint: str,
    run_id: str,
    parent_run_id: str,
    end: str,
    fallback_parent_run_ids: tuple[str, ...] = (),
    watermark_registry_sha256: str | None = None,
    overlap_days: int = 10,
    max_staleness_days: int = 60,
    only: list[str] | None = None,
    execute: bool = False,
    retry_count: int = 2,
    pause_seconds: float = 0.5,
    progress_every: int = 10,
    ticker_factory: Callable | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Acquire only bounded Yahoo windows; no 'period=max' code path."""
    run_ids = (run_id, parent_run_id, *fallback_parent_run_ids)
    if len(set(run_ids)) != len(run_ids) or not all(SAFE_RUN.fullmatch(value) for value in run_ids):
        raise BronzeIngestError("Invalid or identical run and parent-run IDs")
    final = date.fromisoformat(end)
    if final.isoformat() != end:
        raise BronzeIngestError("Exclusive end must be YYYY-MM-DD")
    if final > datetime.now(timezone.utc).date():
        raise BronzeIngestError("Exclusive end date exceeds today's UTC date")
    if overlap_days < 1 or overlap_days > 30 or max_staleness_days < overlap_days or max_staleness_days > 365:
        raise BronzeIngestError("Invalid bounded lookback/staleness configuration")
    if retry_count < 0 or retry_count > 8 or pause_seconds < 0 or progress_every < 1:
        raise BronzeIngestError("Invalid retries, pacing or progress settings")
    all_assets, source = load_universe(s3, bucket, fingerprint)
    if only:
        wanted = {x.strip() for x in only}
        selection = [
            a for a in all_assets if a["asset_id"] in wanted or a["ticker"] in wanted or a["yahoo_ticker"] in wanted
        ]
        matched = {x for a in selection for x in (a["asset_id"], a["ticker"], a["yahoo_ticker"])}
        if wanted - matched:
            raise BronzeIngestError(f"Unknown or excluded asset selector: {sorted(wanted - matched)}")
        for selector in wanted:
            if sum(selector in (a["ticker"], a["yahoo_ticker"], a["asset_id"]) for a in selection) != 1:
                raise BronzeIngestError(f"Ambiguous selector {selector}; use canonical asset_id")
    else:
        selection = all_assets
    config = {
        "schema": SCHEMA_RUN,
        "run_id": run_id,
        "parent_run_id": parent_run_id,
        "source_fingerprint": fingerprint,
        "source_git_commit": source["source_git_commit"],
        "end_exclusive": end,
        "overlap_days": overlap_days,
        "max_staleness_days": max_staleness_days,
        "requested_asset_ids": [a["asset_id"] for a in selection],
        "provider_parameters": {
            "provider": "yahoo_finance",
            "interval": "1d",
            "mode": "date_range",
            "auto_adjust": False,
            "actions": True,
            "repair": False,
        },
    }
    watermark_policy = None
    mappings = {}
    if watermark_registry_sha256 is not None:
        if not SHA_RE.fullmatch(watermark_registry_sha256):
            raise BronzeIngestError("Calendar watermark registry must be a SHA-256 digest")
        registry_key = f"{ROOT}/config/registries/registry_{watermark_registry_sha256}.json"
        registry = read_registry(s3, bucket, registry_key, watermark_registry_sha256)
        if registry["source_fingerprint"] != fingerprint:
            raise BronzeIngestError("Calendar watermark registry and source snapshot differ")
        mappings = {row["asset_id"]: row for row in registry["assets"]}
        watermark_policy = {
            "registry_sha256": watermark_registry_sha256,
            "session_policy": "yahoo_daily_utc_cutoff_v1",
            "pandas_market_calendars_version": version("pandas-market-calendars"),
            "exchange_calendars_version": version("exchange-calendars"),
        }
        config["watermark_policy"] = watermark_policy
    if fallback_parent_run_ids:
        config["fallback_parent_run_ids"] = list(fallback_parent_run_ids)
    key = f"{INCREMENTAL_ROOT}/runs/{run_id}/run.json"
    prior = _get_optional(s3, bucket, key)
    if prior is not None:
        if json.loads(prior) != config:
            raise BronzeIngestError("Existing incremental run ID has different immutable configuration")
    elif execute:
        _put_immutable(s3, bucket, key, _json_bytes(config), "application/json")
    ok, skipped, failed, planned = [], [], [], []
    run_configs = {}
    started = time.monotonic()
    total = len(selection)
    print(
        f"=== BRONZE INCREMENTAL ===\nrun_id: {run_id}\nparent: {parent_run_id}\n"
        f"selected: {total}\noverlap_days: {overlap_days}\n"
        "provider: Yahoo date-window ONLY; no period=max",
        flush=True,
    )
    if execute:
        _audit(s3, bucket, run_id, "started", details={"selected": total, "parent_run_id": parent_run_id})
    for position, record in enumerate(selection, 1):
        try:
            existing = _incremental_commit(s3, bucket, run_id, record)
            if existing is not None:
                _check_watermark_receipt(existing, watermark_policy)
                skipped.append(record["asset_id"])
                if execute:
                    _audit(s3, bucket, run_id, "already_committed", record=record)
            else:
                base, base_run = _find_parent(
                    s3,
                    bucket,
                    parent_run_id,
                    record,
                    fallback_parent_run_ids=fallback_parent_run_ids,
                    run_configs=run_configs,
                    watermark_policy=watermark_policy,
                )
                start, last_session = _window(
                    base,
                    end=end,
                    overlap_days=overlap_days,
                    max_staleness_days=max_staleness_days,
                )
                watermark = None
                if watermark_policy is not None:
                    mapping = mappings.get(record["asset_id"], {})
                    if (
                        mapping.get("yahoo_ticker") != record["yahoo_ticker"]
                        or mapping.get("source_status") != "configured"
                        or not mapping.get("calendar_id")
                    ):
                        raise BronzeIngestError("No compatible configured calendar for the selected asset")
                    watermark = _session_watermark(mapping, last_session, end)
                if execute:
                    manifest = _acquire(
                        s3,
                        bucket,
                        record,
                        run_id=run_id,
                        start=start,
                        end=end,
                        baseline_session=last_session,
                        baseline_run_id=base_run,
                        retry_count=retry_count,
                        retry_delay=2.0,
                        ticker_factory=ticker_factory,
                        sleep=sleep,
                        watermark=watermark,
                    )
                    ok.append(
                        {
                            "asset_id": record["asset_id"],
                            "start_inclusive": start,
                            "baseline_session": last_session,
                            **manifest["validation"],
                            **({"watermark": watermark} if watermark is not None else {}),
                        }
                    )
                    _audit(
                        s3,
                        bucket,
                        run_id,
                        "success",
                        record=record,
                        details={
                            "start": start,
                            "baseline_session": last_session,
                            "baseline_run_id": base_run,
                            "data_key": manifest["data"]["key"],
                            "rows": manifest["validation"]["rows"],
                            "new_rows": manifest["validation"]["new_rows_since_baseline"],
                        },
                    )
                else:
                    planned.append(
                        {
                            "asset_id": record["asset_id"],
                            "provider_symbol": record["yahoo_ticker"],
                            "baseline_run_id": base_run,
                            "baseline_session": last_session,
                            "start_inclusive": start,
                            **({"watermark": watermark} if watermark is not None else {}),
                        }
                    )
        except (KeyboardInterrupt, SystemExit):
            if execute:
                _audit(s3, bucket, run_id, "interrupted", record=record)
            raise
        except Exception as exc:
            item = {
                "asset_id": record["asset_id"],
                "ticker": record["yahoo_ticker"],
                "error": f"{type(exc).__name__}: {exc}"[:1800],
            }
            failed.append(item)
            print(f"[incremental][failed] {position}/{total}: {item}", flush=True)
            if execute:
                _audit(s3, bucket, run_id, "failed", record=record, details=item)
        _print_progress(
            done=position,
            total=total,
            ok=len(ok) if execute else len(planned),
            resumed=len(skipped),
            failed=len(failed),
            started_monotonic=started,
            progress_every=progress_every,
        )
        if execute and pause_seconds:
            sleep(pause_seconds)
    if not execute:
        return {
            "state": "dry_run",
            "selected": total,
            "writes": 0,
            "parent_run_id": parent_run_id,
            "end_exclusive": end,
            "overlap_days": overlap_days,
            "source_fingerprint": fingerprint,
            "already_committed": len(skipped),
            "failed": len(failed),
            "failure_details": failed,
            "planned": planned,
        }
    result = {
        "schema": "alpha_edge_bronze_incremental_report_v1",
        "run_id": run_id,
        "parent_run_id": parent_run_id,
        "source_fingerprint": fingerprint,
        "selected": total,
        "succeeded": len(ok),
        "already_committed": len(skipped),
        "failed": len(failed),
        "failure_details": failed,
        "successes": ok,
        "state": "complete" if not failed else "completed_with_failures",
    }
    report_key = (
        f"{INCREMENTAL_ROOT}/runs/{run_id}/reports/{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex}.json"
    )
    _put_immutable(s3, bucket, report_key, _json_bytes(result), "application/json")
    _audit(s3, bucket, run_id, result["state"], details={"report": report_key, "failed": len(failed)})
    result["report_s3_uri"] = f"s3://{bucket}/{report_key}"
    print(f"[incremental][complete] {result['state']} report={result['report_s3_uri']}", flush=True)
    return result


def verify(s3: Any, bucket: str, *, fingerprint: str, run_id: str) -> dict:
    config = json.loads(_read(s3, bucket, f"{INCREMENTAL_ROOT}/runs/{run_id}/run.json"))
    if config.get("schema") != SCHEMA_RUN or config.get("source_fingerprint") != fingerprint:
        raise BronzeIngestError("Incompatible incremental run/fingerprint")
    assets, _ = load_universe(s3, bucket, fingerprint)
    indexed = {a["asset_id"]: a for a in assets}
    ids = config["requested_asset_ids"]
    result = {"expected": len(ids), "committed": 0, "missing": 0, "corrupt": 0, "errors": []}
    for aid in ids:
        try:
            if aid not in indexed:
                raise BronzeIngestError(f"Missing current asset identity: {aid}")
            manifest = _incremental_commit(s3, bucket, run_id, indexed[aid], verify_hash=True)
            if manifest is None:
                result["missing"] += 1
            else:
                _check_watermark_receipt(manifest, config.get("watermark_policy"))
                result["committed"] += 1
        except Exception as exc:
            result["corrupt"] += 1
            result["errors"].append({"asset_id": aid, "error": str(exc)[:1000]})
    result.update(
        schema="alpha_edge_bronze_incremental_verification_v1",
        run_id=run_id,
        source_fingerprint=fingerprint,
        state="pass" if result["expected"] == result["committed"] else "incomplete",
    )
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="S3-ledger-based incremental Yahoo Bronze acquisition")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("ingest", "verify"):
        command = sub.add_parser(name)
        command.add_argument("--bucket", default=DEFAULT_BUCKET)
        command.add_argument("--region", default=DEFAULT_REGION)
        command.add_argument("--source-fingerprint", required=True)
        command.add_argument("--run-id", required=True)
        if name == "ingest":
            command.add_argument("--parent-run-id", required=True, help="Previous verified Bronze run ID")
            command.add_argument(
                "--fallback-parent-run-id",
                action="append",
                default=[],
                help="Additional pinned Bronze parent when an earlier run has no asset commit (repeatable)",
            )
            command.add_argument("--end", required=True, help="Exclusive YYYY-MM-DD")
            command.add_argument(
                "--watermark-registry-sha256",
                help="Require complete expected sessions using this immutable universe registry",
            )
            command.add_argument("--overlap-days", type=int, default=10)
            command.add_argument("--max-staleness-days", type=int, default=60)
            command.add_argument("--only", default="", help="Comma-separated included asset selectors")
            command.add_argument("--execute", action="store_true", help="Allow immutable S3 writes")
            command.add_argument("--retries", type=int, default=2)
            command.add_argument("--pause-seconds", type=float, default=0.5)
            command.add_argument("--progress-every", type=int, default=10)
            command.add_argument("--verbose-yahoo", action="store_true")
    args = ap.parse_args()
    s3 = boto3.client("s3", region_name=args.region)
    if args.command == "verify":
        result = verify(s3, args.bucket, fingerprint=args.source_fingerprint, run_id=args.run_id)
    else:
        if not args.verbose_yahoo:
            logging.getLogger("yfinance").setLevel(logging.CRITICAL)
        result = ingest(
            s3,
            args.bucket,
            fingerprint=args.source_fingerprint,
            run_id=args.run_id,
            parent_run_id=args.parent_run_id,
            end=args.end,
            fallback_parent_run_ids=tuple(args.fallback_parent_run_id),
            watermark_registry_sha256=args.watermark_registry_sha256,
            overlap_days=args.overlap_days,
            max_staleness_days=args.max_staleness_days,
            only=[s.strip() for s in args.only.split(",") if s.strip()] or None,
            execute=args.execute,
            retry_count=args.retries,
            pause_seconds=args.pause_seconds,
            progress_every=args.progress_every,
        )
    print(json.dumps({k: v for k, v in result.items() if k != "successes"}, indent=2))
    if result.get("failed") or result.get("state") == "incomplete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
