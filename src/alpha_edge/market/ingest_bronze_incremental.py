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
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from importlib.metadata import version
from typing import Any

import boto3
import pandas as pd

from alpha_edge.market import bronze_daily_recovery
from alpha_edge.market.effective_exchange_calendars import TXSE_POLICY, effective_schedule, transfer_history
from alpha_edge.market.ingest_bronze_full_history import (
    BRONZE_ROOT,
    DEFAULT_BUCKET,
    DEFAULT_REGION,
    REQUIRED_BARS,
    SAFE_RUN,
    SHA_RE,
    BronzeIngestError,
    _bronze_workers,
    _check_bars,
    _completed,
    _digest,
    _get_optional,
    _json_bytes,
    _print_progress,
    _provider_pacer,
    _read,
    load_universe,
)
from alpha_edge.market.ingest_bronze_yahoo_v2 import acquire_yahoo_bars
from alpha_edge.market.lakehouse_v3.registry_v3 import read_registry
from alpha_edge.market.lakehouse_v3.storage import ROOT, LakehouseError, parquet_bytes, put_immutable, verified_frame
from alpha_edge.market.yahoo_ticker_transitions import for_record

INCREMENTAL_ROOT = "market/lake_v3/bronze/incremental"
SCHEMA_RUN = "alpha_edge_bronze_incremental_run_v1"
SCHEMA_ASSET = "alpha_edge_bronze_incremental_asset_v1"
REVISION_FIELDS = sorted(REQUIRED_BARS - {"asset_id", "provider_symbol", "session_date"})


def _put_immutable(s3: Any, bucket: str, key: str, payload: bytes, content_type: str) -> None:
    try:
        put_immutable(s3, bucket, key, payload, content_type=content_type, scope=INCREMENTAL_ROOT)
    except LakehouseError as exc:
        raise BronzeIngestError(str(exc)) from exc


def _asset_prefix(run_id: str, asset_id: str) -> str:
    return f"{INCREMENTAL_ROOT}/runs/{run_id}/assets/{_digest(asset_id.encode('utf-8'))}"


def _incremental_commit(
    s3: Any, bucket: str, run_id: str, record: dict, *, verify_hash: bool = False, verify_revisions: bool = False
) -> dict | None:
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
    transition = for_record(record)
    if manifest.get("ticker_transition") and (
        transition is None
        or manifest["ticker_transition"] != transition_proof(transition)
        or manifest["start_inclusive"] != transition.effective
        or manifest["baseline_session"] != transition_anchor(transition)
    ):
        raise BronzeIngestError("Invalid Yahoo ticker transition receipt")
    if verify_hash:
        payload = _read(s3, bucket, key)
        if len(payload) != ref.get("bytes") or _digest(payload) != ref.get("sha256"):
            raise BronzeIngestError(f"Incremental data bytes corrupt: {key}")
        bars = pd.read_parquet(io.BytesIO(payload))
        if manifest.get("ticker_transition") and bars.session_date.astype(str).lt(transition.effective).any():
            raise BronzeIngestError("Ticker transition data precedes its effective session")
        if len(bars) != manifest["validation"]["rows"]:
            raise BronzeIngestError(f"Incremental Parquet row count mismatch: {key}")
        if "recovery_evidence" in manifest:
            recovery = manifest["recovery_evidence"]
            if recovery["key"] != bronze_daily_recovery.recovery_key(run_id, record):
                raise BronzeIngestError("Recovery receipt points to an unexpected evidence key")
            proof, responses = bronze_daily_recovery.load(s3, bucket, record, manifest["end_exclusive"], recovery)
            recovered = bars.loc[bars.provider.eq("eodhd")]
            original = bars.loc[~bars.provider.eq("eodhd")]
            terminal = proof.get("last_trading_session")
            sessions = manifest["watermark"]["expected_sessions"] if terminal else proof["sessions"]
            if terminal and (
                manifest["watermark"]["last_complete_session"] != terminal
                or original.session_date.astype(str).tolist() != [manifest["baseline_session"]]
            ):
                raise BronzeIngestError("Terminal recovery receipt does not match the verified session")
            rebuilt = bronze_daily_recovery.append_eodhd(original, record, proof, responses, sessions, run_id)
            columns = [
                "session_date",
                "provider",
                "observation_provider_symbol",
                "observation_source_sha256",
                *REVISION_FIELDS,
            ]
            if not recovered.empty:
                try:
                    pd.testing.assert_frame_equal(rebuilt[columns], bars[columns], check_dtype=False, check_exact=True)
                except AssertionError as exc:
                    raise BronzeIngestError("Recovered bars differ from verified EODHD evidence") from exc
            elif len(rebuilt) != len(bars):
                raise BronzeIngestError("Expected recovered bars are absent from the receipt")
        if "watermark" in manifest:
            _check_watermark(
                bars,
                manifest["baseline_session"],
                manifest["watermark"],
                require_baseline=not manifest.get("ticker_transition"),
            )
        if verify_revisions:
            start, end = manifest["start_inclusive"], manifest["baseline_session"]
            parent = _revision_parent(s3, bucket, record, manifest["baseline_run_id"])
            baseline, sources = _overlap_baseline(s3, bucket, record, parent, start, end)
            if manifest.get("revisions") != _revision_evidence(bars, baseline, start, end, sources):
                raise BronzeIngestError("Bronze revision evidence differs from verified parent and provider bars")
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
                receipt = _history_receipt(s3, bucket, record, current, incremental=True)
                if receipt is not None:
                    _check_watermark_receipt(receipt, watermark_policy)
                    return receipt, current
            parents = (config.get("parent_run_id"), *config.get("fallback_parent_run_ids", []))
            pending.extend((run_id, (*ancestors, current)) for run_id in reversed(parents))
        elif record["asset_id"] in config.get("requested_asset_ids", []):
            receipt = _history_receipt(s3, bucket, record, current, incremental=False)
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


def _check_watermark(bars: pd.DataFrame, baseline: str, watermark: dict, *, require_baseline=True) -> None:
    labels = bars["session_date"].astype(str)
    if require_baseline and not labels.eq(baseline).any():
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


def _overlap_rows(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    labels = frame["session_date"].astype(str)
    window = frame.loc[labels.between(start, end), REVISION_FIELDS].copy()
    window.index = labels.loc[window.index]
    if window.index.has_duplicates:
        raise BronzeIngestError("Duplicate session labels prevent a deterministic Bronze overlap comparison")
    return window


def transition_anchor(transition):
    return (date.fromisoformat(transition.effective) - timedelta(days=1)).isoformat()


def transition_proof(transition):
    return {"predecessor": transition.predecessor, "effective": transition.effective}


def _history_receipt(s3, bucket, record, run, *, incremental):
    # Read the stored identity before asking the existing loader to verify the receipt.
    transition = for_record(record)
    if transition is not None:
        prefix = (
            _asset_prefix(run, record["asset_id"])
            if incremental
            else f"{BRONZE_ROOT}/runs/{run}/assets/{_digest(record['asset_id'].encode())}"
        )
        stored = _get_optional(s3, bucket, f"{prefix}/manifest.json")
        if stored is not None and json.loads(stored).get("provider_symbol") == transition.predecessor:
            record = {**record, "yahoo_ticker": transition.predecessor}
    if incremental:
        return _incremental_commit(s3, bucket, run, record)
    return _completed(s3, bucket, run_id=run, record=record, verify_hash=False)


def _revision_parent(s3, bucket: str, record: dict, run: str) -> dict:
    if not SAFE_RUN.fullmatch(run):
        raise BronzeIngestError("Invalid Bronze asset revision parent")
    receipt = _history_receipt(s3, bucket, record, run, incremental=True) or _history_receipt(
        s3, bucket, record, run, incremental=False
    )
    if receipt is None:
        raise BronzeIngestError(f"Missing Bronze asset revision parent: {run}")
    return receipt


def _overlap_baseline(s3, bucket: str, record: dict, receipt: dict, start: str, end: str) -> tuple[pd.DataFrame, list]:
    """Resolve the latest recorded value per session from pinned asset lineage."""
    windows, sources, visited = [], [], set()
    while True:
        run = receipt["run_id"]
        if run in visited or len(visited) >= 100:
            raise BronzeIngestError("Circular or excessive Bronze asset revision lineage")
        visited.add(run)
        ref = receipt["data"]
        frame = verified_frame(s3, bucket, ref)
        symbol = receipt["provider_symbol"]
        _check_bars(frame, {**record, "yahoo_ticker": symbol})
        transition = for_record(record)
        if transition is not None and symbol == transition.predecessor:
            frame = frame.loc[frame.session_date.astype(str).lt(transition.effective)]
        windows.append(_overlap_rows(frame, start, end))
        sources.append({"run_id": run, "data": ref})
        if receipt["schema"] != SCHEMA_ASSET or receipt["baseline_session"] < start:
            break
        receipt = _revision_parent(s3, bucket, record, receipt["baseline_run_id"])
    baseline = pd.concat(windows)
    return baseline.loc[~baseline.index.duplicated(keep="first")], sources


def _revision_evidence(bars: pd.DataFrame, baseline: pd.DataFrame, start: str, end: str, sources: list) -> dict:
    incoming = _overlap_rows(bars, start, end)
    common = baseline.index.intersection(incoming.index).sort_values()
    old, new = baseline.loc[common], incoming.loc[common]
    equal = old.eq(new).fillna(False) | (old.isna() & new.isna())
    revisions = [
        {"session_date": day, "fields": equal.columns[~row].tolist()}
        for day, row in equal.loc[~equal.all(axis=1)].iterrows()
    ]
    recovered = sorted(incoming.index.difference(baseline.index))
    missing = sorted(baseline.index.difference(incoming.index))
    appended = sorted(bars.loc[bars["session_date"].astype(str).gt(end), "session_date"].astype(str).unique())
    affected = recovered + appended + [row["session_date"] for row in revisions]
    return {
        "baseline_sources": sources,
        "revised_sessions": revisions,
        "recovered_sessions": recovered,
        "missing_overlap_sessions": missing,
        "appended_sessions": appended,
        "earliest_affected_session": min(affected, default=None),
        "requires_review": bool(missing),
    }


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
    revision_baseline: tuple[pd.DataFrame, list] | None,
    pace: Callable[[], None] | None,
    ticker_transition=None,
    recovery_ref=None,
    recovery=None,
    terminal_anchor=None,
) -> dict:
    failure = None
    for attempt in range(retry_count + 1):
        try:
            if terminal_anchor is not None:
                bars = terminal_anchor
                provenance = {"provider": "verified_yahoo_baseline_and_eodhd"}
            else:
                if pace is not None:
                    pace()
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
            if recovery is not None:
                proof, responses = recovery
                recovery_sessions = watermark["expected_sessions"] if terminal_anchor is not None else proof["sessions"]
                bars = bronze_daily_recovery.append_eodhd(bars, record, proof, responses, recovery_sessions, run_id)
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
            if ticker_transition is None and not sessions.eq(baseline_session).any():
                raise BronzeIngestError(
                    f"{record['asset_id']}: Yahoo response lacks last committed "
                    f"session {baseline_session} in required overlap"
                )
            if watermark is not None:
                _check_watermark(bars, baseline_session, watermark, require_baseline=ticker_transition is None)
            revisions = None
            if revision_baseline is not None:
                previous, sources = revision_baseline
                revisions = _revision_evidence(bars, previous, start, baseline_session, sources)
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
            if recovery_ref is not None:
                manifest["recovery_evidence"] = recovery_ref
            if ticker_transition is not None:
                manifest["ticker_transition"] = transition_proof(ticker_transition)
            if watermark is not None:
                manifest["watermark"] = watermark
            if revisions is not None:
                manifest["revisions"] = revisions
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
    detect_revisions: bool = False,
    recovery_parents: dict | None = None,
    overlap_days: int = 10,
    max_staleness_days: int = 60,
    only: list[str] | None = None,
    execute: bool = False,
    retry_count: int = 2,
    pause_seconds: float = 0.5,
    workers: int = 1,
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
    if not 1 <= workers <= 16:
        raise BronzeIngestError("workers must be between 1 and 16")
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
    if detect_revisions:
        if watermark_policy is None:
            raise BronzeIngestError("Revision detection requires calendar-aware watermarks")
        config["revision_policy"] = "yahoo_bounded_overlap_v1"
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
    pace = _provider_pacer(pause_seconds, sleep) if workers > 1 else None

    def process(item):
        position, record = item
        try:
            existing = _incremental_commit(s3, bucket, run_id, record)
            if existing is not None:
                _check_watermark_receipt(existing, watermark_policy)
                skipped.append(record["asset_id"])
                if execute:
                    _audit(s3, bucket, run_id, "already_committed", record=record)
            else:
                recovery = (recovery_parents or {}).get(record["asset_id"])
                if recovery is not None:
                    base_run = recovery["run_id"]
                    if base_run == run_id or not SAFE_RUN.fullmatch(base_run):
                        raise BronzeIngestError("Invalid recovery parent run ID")
                    base = _completed(s3, bucket, run_id=base_run, record=record, verify_hash=True)
                    if base is None or base["data"]["sha256"] != recovery["data_sha256"]:
                        raise BronzeIngestError("Recovery baseline differs from its pinned source")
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
                transition = for_record(record)
                crossing = transition is not None and base.get("provider_symbol") == transition.predecessor
                if crossing and watermark_policy is None:
                    raise BronzeIngestError("Ticker transition requires verified calendar coverage")
                parent_window = {"validation": {"last_session": transition_anchor(transition)}} if crossing else base
                start, last_session = _window(
                    parent_window,
                    end=end,
                    overlap_days=overlap_days,
                    max_staleness_days=max_staleness_days,
                )
                if transition is not None:
                    start = max(start, transition.effective)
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
                recovery_ref = recovery = terminal_anchor = None
                recovery_key = bronze_daily_recovery.recovery_key(run_id, record)
                if recovery_key is not None:
                    recovery_bytes = _read(s3, bucket, recovery_key)
                    recovery_ref = {"key": recovery_key, "sha256": _digest(recovery_bytes)}
                    recovery = bronze_daily_recovery.load(s3, bucket, record, end, recovery_ref)
                    proof, responses = recovery
                    terminal = proof.get("last_trading_session")
                    if watermark is None:
                        raise BronzeIngestError("Recovery requires a verified session calendar")
                    if terminal is not None:
                        if not last_session < terminal < end:
                            raise BronzeIngestError("Terminal session falls outside recovery window")
                        watermark = _session_watermark(mapping, last_session, proof["suspended_before_open"])
                        if watermark["last_complete_session"] != terminal:
                            raise BronzeIngestError("Terminal suspension does not match the final calendar session")
                        start = last_session
                        frame = verified_frame(s3, bucket, base["data"])
                        terminal_anchor = frame.loc[frame.session_date.astype(str).eq(last_session)]
                        anchor_prices = [row["close"] for row in responses["eod"] if row["date"] == last_session]
                        if (
                            len(terminal_anchor) != 1
                            or len(anchor_prices) != 1
                            or abs(float(terminal_anchor.close.iloc[0]) - float(anchor_prices[0])) > 0.01
                        ):
                            raise BronzeIngestError("VAL cross-provider overlap close does not reconcile")
                    elif not set(proof["sessions"]) <= set(watermark["expected_sessions"]):
                        raise BronzeIngestError("Gap recovery sessions are outside the verified calendar")
                if execute:
                    revision_baseline = (
                        _overlap_baseline(s3, bucket, record, base, start, last_session) if detect_revisions else None
                    )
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
                        revision_baseline=revision_baseline,
                        pace=pace,
                        ticker_transition=transition if crossing else None,
                        recovery_ref=recovery_ref,
                        recovery=recovery,
                        terminal_anchor=terminal_anchor,
                    )
                    ok.append(
                        {
                            "asset_id": record["asset_id"],
                            "start_inclusive": start,
                            "baseline_session": last_session,
                            **manifest["validation"],
                            **({"watermark": watermark} if watermark is not None else {}),
                            **({"revisions": manifest["revisions"]} if detect_revisions else {}),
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

    for position, _ in enumerate(_bronze_workers(enumerate(selection, 1), process, workers), 1):
        _print_progress(
            done=position,
            total=total,
            ok=len(ok) if execute else len(planned),
            resumed=len(skipped),
            failed=len(failed),
            started_monotonic=started,
            progress_every=progress_every,
        )
        if workers == 1 and execute and pause_seconds:
            sleep(pause_seconds)
    for items in (ok, failed, planned):
        items.sort(key=lambda item: item["asset_id"])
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


def verify(s3: Any, bucket: str, *, fingerprint: str, run_id: str, allow_partial_replay: bool = False) -> dict:
    config = json.loads(_read(s3, bucket, f"{INCREMENTAL_ROOT}/runs/{run_id}/run.json"))
    if config.get("schema") != SCHEMA_RUN or config.get("source_fingerprint") != fingerprint:
        raise BronzeIngestError("Incompatible incremental run/fingerprint")
    assets, _ = load_universe(s3, bucket, fingerprint)
    indexed = {a["asset_id"]: a for a in assets}
    ids = config["requested_asset_ids"]
    result = {"expected": len(ids), "committed": 0, "missing": 0, "corrupt": 0, "errors": []}
    verify_revisions = config.get("revision_policy") == "yahoo_bounded_overlap_v1"
    candidates, review = [], []
    for aid in ids:
        try:
            if aid not in indexed:
                raise BronzeIngestError(f"Missing current asset identity: {aid}")
            manifest = _incremental_commit(
                s3, bucket, run_id, indexed[aid], verify_hash=True, verify_revisions=verify_revisions
            )
            if manifest is None:
                result["missing"] += 1
            else:
                _check_watermark_receipt(manifest, config.get("watermark_policy"))
                if verify_revisions:
                    evidence = manifest["revisions"]
                    if evidence["requires_review"]:
                        review.append(
                            {"asset_id": aid, "missing_overlap_sessions": evidence["missing_overlap_sessions"]}
                        )
                    elif evidence["earliest_affected_session"] is not None:
                        candidates.append(
                            {
                                "asset_id": aid,
                                "earliest_affected_session": evidence["earliest_affected_session"],
                                "revised_fields": sorted(
                                    {field for row in evidence["revised_sessions"] for field in row["fields"]}
                                ),
                                "bronze_data": manifest["data"],
                            }
                        )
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
    if verify_revisions:
        result["replay_candidates"] = candidates if result["state"] == "pass" or allow_partial_replay else []
        result["review_required"] = review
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
            command.add_argument("--detect-revisions", action="store_true", help="Compare overlapping provider bars")
            command.add_argument("--max-staleness-days", type=int, default=60)
            command.add_argument("--only", default="", help="Comma-separated included asset selectors")
            command.add_argument("--execute", action="store_true", help="Allow immutable S3 writes")
            command.add_argument("--retries", type=int, default=2)
            command.add_argument("--workers", type=int, default=1)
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
            detect_revisions=args.detect_revisions,
            overlap_days=args.overlap_days,
            max_staleness_days=args.max_staleness_days,
            only=[s.strip() for s in args.only.split(",") if s.strip()] or None,
            execute=args.execute,
            retry_count=args.retries,
            pause_seconds=args.pause_seconds,
            workers=args.workers,
            progress_every=args.progress_every,
        )
    print(json.dumps({k: v for k, v in result.items() if k != "successes"}, indent=2))
    if result.get("failed") or result.get("state") == "incomplete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
