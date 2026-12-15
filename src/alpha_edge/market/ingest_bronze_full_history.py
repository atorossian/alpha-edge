"""Full-history market data and reference series -> immutable S3 Bronze.

Market inputs: the five versioned universe-configuration CSVs in S3.
Reference inputs: a separate, checksum-pinned economic-series registry.
No historical market data or v1/v2 lake artifacts are read. No local files,
local data caches, FX conversion, adjusted-return calculation, or repair.

Reuses provider acquisition adapters with shared run orchestration.
DO NOT import ingest_market_data.py: it creates a local cache on import and
writes transformed legacy outputs. This job has a separate S3-only contract.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from threading import Lock
from typing import Any, Callable

import boto3
import numpy as np
import pandas as pd
from botocore.exceptions import ClientError

from alpha_edge.market.ecb_source_v3 import acquire_ecb
from alpha_edge.market.economic_series_registry_v3 import (
    NATIONAL_PROVIDERS,
    PROVIDERS,
    publish_registry,
    records,
    registry,
)
from alpha_edge.market.eodhd_source_v3 import acquire_eodhd, load_mapping, verify_bundle
from alpha_edge.market.fred_source_v3 import acquire_fred
from alpha_edge.market.ingest_bronze_yahoo_v2 import acquire_yahoo_bars
from alpha_edge.market.lakehouse_v3.registry_v3 import resolve_source_fingerprint
from alpha_edge.market.lakehouse_v3.storage import LakehouseError, parquet_bytes, put_immutable
from alpha_edge.market.national_fx_source_v3 import BANXICO_PARAMETER, acquire_national, validate_national, windows
from alpha_edge.market.reference_source_v3 import validate_csv

DEFAULT_BUCKET = "alpha-edge-algo"
DEFAULT_REGION = "eu-west-1"
SNAPSHOT_ROOT = "market/lake_v3/config/source_snapshots"
BRONZE_ROOT = "market/lake_v3/bronze/full_history"
EODHD_ROOT = "market/lake_v3/bronze/eodhd_full_history/v1"
REFERENCE_ROOT = "market/lake_v3/bronze/reference_rates/v1"


def _root(provider):
    return {"yahoo": BRONZE_ROOT, "eodhd": EODHD_ROOT, **{p: f"{REFERENCE_ROOT}/{p}" for p in PROVIDERS}}[provider]


def _provider(record):
    return record.get("provider", "yahoo")


def _symbol(record):
    return record["provider_symbol"] if "provider_symbol" in record else record["yahoo_ticker"]


def _asset_schema(provider):
    if provider in PROVIDERS:
        return "alpha_edge_economic_series_receipt_v1"
    return "alpha_edge_eodhd_asset_v1" if provider == "eodhd" else "alpha_edge_full_history_asset_v1"


SOURCE_NAMES = (
    "universe.csv",
    "universe_overrides.csv",
    "asset_excluded.csv",
    "ingest_force_refresh.csv",
    "universe_manual_additions.csv",
)
SAFE_RUN = re.compile(r"^[a-z0-9][a-z0-9_-]{2,79}$")
SHA_RE = re.compile(r"^[a-f0-9]{64}$")
REQUIRED_BARS = {
    "asset_id",
    "provider_symbol",
    "session_date",
    "source_timestamp",
    "source_timezone",
    "currency_original",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "dividends",
    "stock_splits",
}


class BronzeIngestError(RuntimeError):
    """Full-history Bronze contract or S3 publication failure."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read(s3: Any, bucket: str, key: str) -> bytes:
    return s3.get_object(Bucket=bucket, Key=key)["Body"].read()


def _get_optional(s3: Any, bucket: str, key: str) -> bytes | None:
    try:
        return _read(s3, bucket, key)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in {"NoSuchKey", "404", "NotFound"}:
            return None
        raise


def _put_immutable(s3: Any, bucket: str, key: str, payload: bytes, content_type: str) -> None:
    scope = next((root for root in (BRONZE_ROOT, EODHD_ROOT, REFERENCE_ROOT) if key.startswith(root + "/")), None)
    if scope is None:
        raise BronzeIngestError("Unsafe Bronze write scope")
    try:
        put_immutable(
            s3,
            bucket,
            key,
            payload,
            content_type=content_type,
            scope=scope,
        )
    except LakehouseError as exc:
        raise BronzeIngestError(str(exc)) from exc


def _source_records(payload: bytes, filename: str) -> list[dict[str, str]]:
    try:
        text = payload.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise BronzeIngestError(f"{filename}: invalid CSV column headers")
        records = list(reader)
        if any(None in record for record in records):
            raise BronzeIngestError(f"{filename}: malformed CSV rows")
        return records
    except (ValueError, UnicodeDecodeError, csv.Error) as exc:
        raise BronzeIngestError(f"{filename}: invalid UTF-8 CSV") from exc


def load_universe(s3: Any, bucket: str, fingerprint: str) -> tuple[list[dict], dict]:
    """Read and cryptographically verify ONLY the five current S3 configs."""
    if not SHA_RE.fullmatch(fingerprint):
        raise BronzeIngestError("Source snapshot must be a 64-character SHA256 fingerprint")
    source_files = {}
    raw_files = {}
    source_commits = set()
    for filename in SOURCE_NAMES:
        key = f"{SNAPSHOT_ROOT}/{fingerprint}/{filename}"
        result = s3.get_object(Bucket=bucket, Key=key)
        blob = result["Body"].read()
        sha = _digest(blob)
        metadata = result.get("Metadata", {})
        if metadata.get("sha256") != sha:
            raise BronzeIngestError(f"{filename}: source S3 checksum metadata mismatch")
        if metadata.get("source-git-commit"):
            source_commits.add(metadata["source-git-commit"])
        source_files[filename] = {"bytes": len(blob), "sha256": sha}
        raw_files[filename] = _source_records(blob, filename)
    if len(source_commits) != 1:
        raise BronzeIngestError("Snapshot sources do not pin one exact Git commit")
    if _digest(_json_bytes(source_files)) != fingerprint:
        raise BronzeIngestError("Five-file source snapshot fingerprint mismatch")
    source = raw_files["universe.csv"]
    required = {"asset_id", "row_id", "ticker", "yahoo_ticker", "include", "currency"}
    if not source or required - set(source[0]):
        raise BronzeIngestError(f"universe.csv missing {sorted(required - set(source[0]) if source else required)}")
    by_row = {}
    included = []
    excluded = []
    for row in source:
        if row["include"] not in {"0", "1"}:
            raise BronzeIngestError(f"Invalid include value for {row.get('ticker')}")
        asset_id, row_id = row["asset_id"].strip(), row["row_id"].strip()
        if not asset_id or not row_id or row_id in by_row:
            raise BronzeIngestError(f"Duplicate/missing source row identifier: {row_id}")
        by_row[row_id] = row
        if row["include"] == "1":
            included.append(
                {
                    "asset_id": asset_id,
                    "row_id": row_id,
                    "ticker": row["ticker"].strip(),
                    "yahoo_ticker": row["yahoo_ticker"].strip(),
                    "currency_hint": row["currency"].strip() or None,
                }
            )
        else:
            excluded.append(row)
    if len({x["asset_id"] for x in included}) != len(included):
        raise BronzeIngestError("Duplicate included canonical asset_id")
    if len({x["asset_id"] for x in source}) != len(source):
        raise BronzeIngestError("Duplicate canonical asset_id in universe")
    # Supporting configs are validated, NOT used to resurrect excluded assets.
    for filename in ("universe_overrides.csv", "asset_excluded.csv"):
        for row in raw_files[filename]:
            rid = row.get("target_row_id", "")
            if rid and rid not in by_row:
                raise BronzeIngestError(f"{filename}: orphaned target_row_id {rid}")
            if filename == "asset_excluded.csv" and rid and by_row[rid]["include"] == "1":
                raise BronzeIngestError(f"Excluded/included conflict: {rid}")
    ticker_set = {x["ticker"] for x in source}
    for filename in ("universe_manual_additions.csv", "ingest_force_refresh.csv"):
        for row in raw_files[filename]:
            if row.get("ticker") not in ticker_set:
                raise BronzeIngestError(f"{filename}: unknown current universe ticker {row.get('ticker')}")
    # The resolved Yahoo symbol in universe.csv is authoritative; do not
    # infer historical alias dates from conflicting manual-additions rows.
    warnings = []
    for row in raw_files["universe_manual_additions.csv"]:
        candidates = [a for a in included if a["ticker"] == row.get("ticker")]
        if (
            row.get("lock_yahoo_ticker") == "1"
            and len(candidates) == 1
            and candidates[0]["yahoo_ticker"] != row.get("yahoo_ticker")
        ):
            warnings.append(
                {
                    "ticker": row.get("ticker"),
                    "reason": "manual_locked_symbol_disagrees_with_resolved_universe",
                    "resolved_yahoo_ticker": candidates[0]["yahoo_ticker"],
                }
            )
    metadata = {
        "source_fingerprint": fingerprint,
        "source_git_commit": next(iter(source_commits)),
        "source_file_hashes": source_files,
        "universe_total": len(source),
        "included": len(included),
        "excluded": len(excluded),
        "configuration_warnings": warnings,
    }
    return sorted(included, key=lambda x: x["asset_id"]), metadata


def _target_prefix(run_id: str, asset_id: str, provider: str = "yahoo") -> str:
    token = _digest(asset_id.encode("utf-8"))
    entity = "series" if provider in PROVIDERS else "assets"
    return f"{_root(provider)}/runs/{run_id}/{entity}/{token}"


def _check_bars(frame: pd.DataFrame, record: dict) -> dict:
    """Inspect raw bars without repairing, filling or dropping any observation."""
    missing = REQUIRED_BARS - set(frame)
    if missing or frame.empty:
        raise BronzeIngestError(f"{record['yahoo_ticker']}: empty/malformed provider bars: {sorted(missing)}")
    if not frame["asset_id"].eq(record["asset_id"]).all():
        raise BronzeIngestError("Provider bar asset identity mismatch")
    if not frame["provider_symbol"].eq(record["yahoo_ticker"]).all():
        raise BronzeIngestError("Provider bar ticker identity mismatch")
    if frame["session_date"].isna().any():
        raise BronzeIngestError("Provider returned missing session labels")
    # Retain flagged anomalies: Bronze is not a repaired dataset.
    numeric = {
        field: pd.to_numeric(frame[field], errors="coerce")
        for field in ("open", "high", "low", "close", "adj_close", "volume")
    }
    close = numeric["close"]
    sessions = frame["session_date"].astype(str)
    return {
        "rows": int(len(frame)),
        "first_session": sessions.min(),
        "last_session": sessions.max(),
        "duplicate_session_rows": int(sessions.duplicated(keep=False).sum()),
        "invalid_close_rows": int((~np.isfinite(close) | close.le(0)).sum()),
        "missing_adjusted_close_rows": int(numeric["adj_close"].isna().sum()),
        "negative_volume_rows": int(numeric["volume"].lt(0).sum()),
        "unsorted_sessions": bool(not sessions.is_monotonic_increasing),
    }


def _write_run(s3: Any, bucket: str, *, run_id: str, run_config: dict, execute: bool) -> None:
    provider = run_config.get("provider_parameters", {}).get("provider", "yahoo_finance")
    if provider == "yahoo_finance":
        provider = "yahoo"
    key = f"{_root(provider)}/runs/{run_id}/run.json"
    existing = _get_optional(s3, bucket, key)
    if existing is not None:
        current = json.loads(existing)
        if current != run_config:
            raise BronzeIngestError(f"Run ID already belongs to a different selection/configuration: {run_id}")
    elif execute:
        _put_immutable(s3, bucket, key, _json_bytes(run_config), "application/json")


def _completed(s3: Any, bucket: str, *, run_id: str, record: dict, verify_hash: bool) -> dict | None:
    prefix = _target_prefix(run_id, record["asset_id"], _provider(record))
    blob = _get_optional(s3, bucket, prefix + "/manifest.json")
    if blob is None:
        return None
    manifest = json.loads(blob)
    schema = _asset_schema(_provider(record))
    if (
        manifest.get("schema") != schema
        or manifest.get("asset_id") != record["asset_id"]
        or manifest.get("provider_symbol") != _symbol(record)
        or manifest.get("run_id") != run_id
        or manifest.get("status") != "committed"
    ):
        raise BronzeIngestError(f"Existing asset commit is incompatible: {prefix}")
    if _provider(record) in PROVIDERS and (
        manifest.get("registry_version") != record["registry_version"]
        or manifest.get("start_inclusive") != record.get("start_inclusive")
        or manifest.get("end_exclusive") != record["end_exclusive"]
        or manifest.get("series_id") != record["asset_id"]
        or manifest.get("production_eligible") is not False
    ):
        raise BronzeIngestError("Reference receipt does not match pinned run")
    if _provider(record) == "eodhd" and manifest.get("start_inclusive") != record.get("start_inclusive"):
        raise BronzeIngestError("EODHD receipt does not match pinned start date")
    data_ref = manifest.get("data", {})
    data_key = data_ref.get("key", "")
    extension = (
        ".json"
        if _provider(record) in (*NATIONAL_PROVIDERS, "eodhd")
        else ".csv"
        if _provider(record) in PROVIDERS
        else ".parquet"
    )
    if not data_key.startswith(prefix + "/objects/") or not data_key.endswith(extension):
        raise BronzeIngestError(f"Existing asset data key unsafe: {data_key}")
    if not SHA_RE.fullmatch(str(data_ref.get("sha256", ""))):
        raise BronzeIngestError(f"Existing asset data SHA malformed: {prefix}")
    if verify_hash:
        actual = _read(s3, bucket, data_key)
        if _digest(actual) != data_ref["sha256"] or len(actual) != data_ref.get("bytes"):
            raise BronzeIngestError(f"Existing Bronze source object corrupt: {data_key}")
        if _provider(record) in PROVIDERS:
            validator = validate_national if _provider(record) in NATIONAL_PROVIDERS else validate_csv
            validation = validator(actual, record, manifest["end_exclusive"], record.get("start_inclusive"))
            if validation != manifest["validation"]:
                raise BronzeIngestError("Reference series validation mismatch")
            rows = validation["rows"]
        elif _provider(record) == "eodhd":
            rows = verify_bundle(actual, record, manifest["end_exclusive"])["rows"]
        else:
            rows = len(pd.read_parquet(io.BytesIO(actual), engine="pyarrow"))
        if rows != manifest.get("validation", {}).get("rows"):
            raise BronzeIngestError(f"Existing Bronze row count mismatch: {data_key}")
    else:
        head = s3.head_object(Bucket=bucket, Key=data_key)
        if (
            head.get("ContentLength") != data_ref.get("bytes")
            or head.get("Metadata", {}).get("sha256") != data_ref["sha256"]
        ):
            raise BronzeIngestError(f"Existing Bronze Parquet metadata mismatch: {data_key}")
    return manifest


def _acquire_one(
    s3: Any,
    bucket: str,
    *,
    run_id: str,
    record: dict,
    end: str,
    retry_count: int,
    retry_delay: float,
    ticker_factory: Callable | None,
    sleep: Callable[[float], None],
    eodhd_token: str | None = None,
    banxico_token: str | None = None,
    pace: Callable[[], None] | None = None,
) -> dict:
    asset_id, symbol = record["asset_id"], _symbol(record)
    if not symbol:
        raise BronzeIngestError(f"{asset_id}: missing resolved provider ticker")
    failure = None
    for attempt in range(1, retry_count + 2):
        try:
            if pace is not None:
                pace()
            if _provider(record) in NATIONAL_PROVIDERS:
                payload, validation, provenance = acquire_national(
                    record, end, record.get("start_inclusive"), banxico_token
                )
                extension, content_type = ".json", "application/json"
            elif _provider(record) in PROVIDERS:
                acquire = acquire_fred if _provider(record) == "fred" else acquire_ecb
                payload, validation, provenance = acquire(record, end, record.get("start_inclusive"))
                extension, content_type = ".csv", "text/csv"
            elif _provider(record) == "eodhd":
                payload, validation, provenance = acquire_eodhd(record, end, eodhd_token)
                extension, content_type = "json", "application/json"
            else:
                bars, provenance = acquire_yahoo_bars(
                    asset_id,
                    symbol,
                    start=None,
                    end=end,
                    batch_id=run_id,
                    ticker_factory=ticker_factory,
                    currency_hint=record["currency_hint"],
                    full_history=True,
                )
                validation = _check_bars(bars, record)
                payload = parquet_bytes(bars)
                extension, content_type = "parquet", "application/vnd.apache.parquet"
            prefix = _target_prefix(run_id, asset_id, _provider(record))
            sha = _digest(payload)
            data_key = f"{prefix}/objects/{sha}.{extension}"
            _put_immutable(s3, bucket, data_key, payload, content_type)
            schema = _asset_schema(_provider(record))
            manifest = {
                "schema": schema,
                "run_id": run_id,
                "asset_id": asset_id,
                "broker_ticker": record["ticker"],
                "provider_symbol": symbol,
                "status": "committed",
                "period_requested": "max",
                "interval": "1d",
                "end_exclusive": end,
                "source_values_preserved": True,
                "data": {"key": data_key, "sha256": sha, "bytes": len(payload)},
                "validation": validation,
                "provenance": provenance,
            }
            if _provider(record) == "eodhd" and record.get("start_inclusive"):
                manifest.update(start_inclusive=record["start_inclusive"], period_requested="bounded")
            if _provider(record) in PROVIDERS:
                manifest.update(
                    entity_type="economic_series",
                    series_id=asset_id,
                    registry_version=record["registry_version"],
                    start_inclusive=record.get("start_inclusive"),
                    period_requested="bounded" if record.get("start_inclusive") else "max",
                    retrieved_at_utc=_utc_now(),
                    production_eligible=False,
                )
            _put_immutable(
                s3,
                bucket,
                prefix + "/manifest.json",
                _json_bytes(manifest),
                "application/json",
            )
            _completed(s3, bucket, run_id=run_id, record=record, verify_hash=False)
            return {"asset_id": asset_id, "ticker": symbol, "status": "success", **validation}
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            failure = exc
            if attempt <= retry_count:
                sleep(retry_delay * (2 ** (attempt - 1)))
    raise BronzeIngestError(f"{asset_id} ({symbol}): {type(failure).__name__}: {failure}")


def _record_failure(s3: Any, bucket: str, run_id: str, record: dict, error: Exception) -> None:
    key = (
        f"{_target_prefix(run_id, record['asset_id'], _provider(record))}/failures/"
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex}.json"
    )
    report = {
        "schema": "alpha_edge_bronze_failure_v1",
        "run_id": run_id,
        "asset_id": record["asset_id"],
        "provider_symbol": _symbol(record),
        "error_type": type(error).__name__,
        "error": str(error)[:2000],
        "occurred_at_utc": _utc_now(),
    }
    _put_immutable(s3, bucket, key, _json_bytes(report), "application/json")


def _audit_event(
    s3: Any,
    bucket: str,
    *,
    run_id: str,
    status: str,
    fingerprint: str,
    end: str,
    record: dict | None = None,
    output_keys: list[str] | None = None,
    metadata: dict | None = None,
    error: str | None = None,
    provider: str = "yahoo",
) -> str:
    """Immutable S3 audit, mirroring Alpha Edge's existing build_dataset event fields.

    Unlike core.audit.write_audit_event, this stays inside the dedicated
    Bronze prefix and never mutates the legacy engine/v1 audit namespace.
    Per-asset events survive interruptions and are append-only on resume.
    """
    now = datetime.now(timezone.utc)
    audit_id = f"bronze_{now:%Y%m%dT%H%M%S}-{uuid.uuid4().hex}"
    key = f"{_root(provider)}/runs/{run_id}/audit/dt={now:%Y-%m-%d}/{audit_id}.json"
    payload = {
        "schema": "alpha_edge_bronze_audit_v1",
        "audit_id": audit_id,
        "run_id": run_id,
        "event_type": "build_dataset",
        "entity_type": "bronze_full_history",
        "entity_id": record["asset_id"] if record else None,
        "source_script": "ingest_bronze_full_history.py",
        "source_mode": (
            f"{provider}_reference_series"
            if provider in PROVIDERS
            else "eodhd_full_history"
            if provider == "eodhd"
            else "yahoo_finance_full_history"
        ),
        "created_at_utc": now.isoformat(),
        "status": status,
        "input_args": {
            "source_fingerprint": fingerprint,
            "end_exclusive": end,
            "asset_id": record["asset_id"] if record else None,
            "provider_symbol": _symbol(record) if record else None,
        },
        "output_keys": output_keys or [],
        "metadata": metadata or {},
        "error": error,
    }
    _put_immutable(s3, bucket, key, _json_bytes(payload), "application/json")
    return key


def _print_progress(
    *,
    done: int,
    total: int,
    ok: int,
    resumed: int,
    failed: int,
    started_monotonic: float,
    progress_every: int,
    force: bool = False,
) -> None:
    """Unbuffered, observed progress; no speculative ETA."""
    if not force and done != 1 and done % progress_every != 0 and done != total:
        return
    elapsed = max(0.0, time.monotonic() - started_monotonic)
    rate = done / max(elapsed, 1e-6)
    print(
        f"[bronze][progress] done={done}/{total} ({100 * done / total:.1f}%) "
        f"ok={ok} resumed={resumed} failed={failed} "
        f"rate={rate:.2f} assets/s elapsed={elapsed / 60:.1f}m",
        flush=True,
    )


def _bronze_workers(records, process, workers):
    if workers == 1:
        for record in records:
            yield process(record)
        return
    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        for future in as_completed([executor.submit(process, record) for record in records]):
            yield future.result()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def _provider_pacer(delay, sleep):
    lock = Lock()
    next_start = 0.0

    def pace():
        nonlocal next_start
        with lock:
            remaining = next_start - time.monotonic()
            if remaining > 0:
                sleep(remaining)
            next_start = time.monotonic() + delay

    return pace


def ingest(
    s3: Any,
    bucket: str,
    *,
    fingerprint: str | None,
    run_id: str,
    end: str,
    execute: bool = False,
    only: list[str] | None = None,
    retry_count: int = 2,
    retry_delay: float = 2.0,
    ticker_factory: Callable | None = None,
    sleep: Callable[[float], None] = time.sleep,
    pause_seconds: float = 0.5,
    workers: int = 1,
    progress_every: int = 10,
    print_first_failures: int = 20,
    provider: str = "yahoo",
    mapping_version: str | None = None,
    allow_unmapped_eodhd: bool = False,
    region: str = DEFAULT_REGION,
    category: str = "fx",
    start: str | None = None,
) -> dict:
    if not SAFE_RUN.fullmatch(run_id):
        raise BronzeIngestError("run_id must be 3–80 lowercase letters/digits/hyphens/underscores")
    if date.fromisoformat(end) > datetime.now(timezone.utc).date():
        raise BronzeIngestError("Exclusive end date must not exceed current UTC date")
    if retry_count < 0 or retry_count > 8 or retry_delay < 0 or pause_seconds < 0:
        raise BronzeIngestError("Invalid retry or pacing configuration")
    if not 1 <= workers <= 16:
        raise BronzeIngestError("workers must be between 1 and 16")
    if progress_every <= 0 or print_first_failures < 0:
        raise BronzeIngestError("Invalid progress reporting configuration")
    if start is not None and (
        provider not in (*PROVIDERS, "eodhd") or date.fromisoformat(start) >= date.fromisoformat(end)
    ):
        raise BronzeIngestError("Bounded start must precede end and is supported for EODHD and reference series")
    if provider in PROVIDERS:
        if mapping_version is not None:
            raise BronzeIngestError("EODHD mapping version is not applicable to reference series")
        document, fingerprint = registry(s3, bucket, fingerprint)
        all_assets = records(document, provider, category)
        for record in all_assets:
            record.update(registry_version=fingerprint, start_inclusive=start, end_exclusive=end)
            if provider in NATIONAL_PROVIDERS:
                list(windows(record, end, start))
        source = {
            "source_fingerprint": fingerprint,
            "registry_version": fingerprint,
            "source_git_commit": None,
            "universe_total": len(all_assets),
            "included": len(all_assets),
            "entity_type": "economic_series",
        }
    else:
        all_assets, source = load_universe(s3, bucket, fingerprint)
    selected = all_assets
    if only:
        requested = {x.strip() for x in only if x.strip()}
        matches = [
            a for a in all_assets if a["asset_id"] in requested or a["ticker"] in requested or _symbol(a) in requested
        ]
        found = {value for a in matches for value in (a["asset_id"], a["ticker"], _symbol(a))}
        unknown = requested - found
        if unknown:
            raise BronzeIngestError(f"Unknown or excluded asset selector(s): {sorted(unknown)}")
        # Never silently select several listings via an ambiguous bare ticker.
        for requested_name in requested:
            if sum(requested_name in (a["ticker"], _symbol(a), a["asset_id"]) for a in matches) > 1:
                raise BronzeIngestError(f"Ambiguous asset selector {requested_name}; use asset_id")
        selected = sorted(matches, key=lambda a: a["asset_id"])
    root = _root(provider)
    exclusions = [] if provider == "eodhd" and allow_unmapped_eodhd else None
    if provider == "eodhd":
        if exclusions is None:
            selected = load_mapping(s3, bucket, selected, mapping_version)
        else:
            selected = load_mapping(s3, bucket, selected, mapping_version, exclusions=exclusions)
            if not selected:
                raise BronzeIngestError("No compatible EODHD mappings for selected assets")
        if start is not None:
            for record in selected:
                record["start_inclusive"] = start
    config = {
        "schema": "alpha_edge_full_history_run_v1",
        "run_id": run_id,
        "source_fingerprint": fingerprint,
        "source_git_commit": source["source_git_commit"],
        "end_exclusive": end,
        "requested_asset_ids": [a["asset_id"] for a in selected],
        "universe_included_count": source["included"],
        "price_adjustment": "none_by_our_pipeline",
        "provider_parameters": {
            "provider": "yahoo_finance",
            "interval": "1d",
            "period": "max",
            "auto_adjust": False,
            "actions": True,
            "repair": False,
        },
    }
    if provider == "eodhd":
        config["provider_parameters"] = {
            "provider": "eodhd",
            "interval": "1d",
            "period": "max",
            "mapping_version": mapping_version,
        }
    if provider == "eodhd" and start is not None:
        config["start_inclusive"] = start
        config["provider_parameters"]["period"] = "bounded"
    if exclusions is not None:
        config["provider_exclusions"] = exclusions
    if provider in PROVIDERS:
        config.update(
            schema="alpha_edge_economic_series_run_v1",
            entity_type="economic_series",
            registry_version=fingerprint,
            start_inclusive=start,
            production_eligible=False,
            provider_parameters={
                "provider": provider,
                "interval": "1d",
                "period": "bounded" if start else "max",
                "category": category,
            },
        )
        _write_run(s3, bucket, run_id=run_id, run_config=config, execute=False)
        if execute:
            publish_registry(s3, bucket, document, fingerprint)
    _write_run(s3, bucket, run_id=run_id, run_config=config, execute=execute)
    if not execute:
        report = {
            "state": "dry_run",
            "source": source,
            "run_id": run_id,
            "selected": len(selected),
            "writes": 0,
            "end_exclusive": end,
        }
        if exclusions is not None:
            report["provider_exclusions"] = exclusions
        if provider in PROVIDERS:
            report.update(
                start_inclusive=start,
                series=[_symbol(record) for record in selected],
                production_eligible=False,
            )
        return report
    eodhd_token = None
    banxico_token = None
    if provider == "eodhd":
        eodhd_token = boto3.client("ssm", region_name=region).get_parameter(
            Name="/alpha-edge/market-data/eodhd/api-key", WithDecryption=True
        )["Parameter"]["Value"]
        if not eodhd_token:
            raise BronzeIngestError("Empty EODHD credential")
    if provider == "banxico":
        # Only the normal provider credential is read, and never logged or persisted.
        try:
            banxico_token = boto3.client("ssm", region_name=region).get_parameter(
                Name=BANXICO_PARAMETER, WithDecryption=True
            )["Parameter"]["Value"]
        except ClientError:
            raise BronzeIngestError(f"Unable to read Banxico credential from SSM {BANXICO_PARAMETER}") from None
        if not banxico_token:
            raise BronzeIngestError("Empty Banxico credential")
    completed = []
    failures = []
    skipped = []
    started = _utc_now()
    started_monotonic = time.monotonic()
    total = len(selected)
    print(
        f"\\n=== BRONZE FULL HISTORY INGEST ===\\n"
        f"run_id:          {run_id}\\n"
        f"bucket:          {bucket}\\n"
        f"snapshot:        {fingerprint}\\n"
        f"universe_total:  {source['universe_total']}\\n"
        f"included_total:  {source['included']}\\n"
        f"selected:        {total}\\n"
        f"end_exclusive:   {end}\\n"
        f"source:          {provider} 1d (period={'bounded' if start else 'max'})\\n"
        f"audit:           s3://{bucket}/{root}/runs/{run_id}/audit/\\n",
        flush=True,
    )
    _audit_event(
        s3,
        bucket,
        provider=provider,
        run_id=run_id,
        status="started",
        fingerprint=fingerprint,
        end=end,
        metadata={"selected": total, "universe_included_count": source["included"]},
        output_keys=[f"{root}/runs/{run_id}/run.json"],
    )
    pace = _provider_pacer(pause_seconds, sleep) if workers > 1 else None

    def process(item):
        done, record = item
        aid = record["asset_id"]
        symbol = _symbol(record)
        try:
            existing = _completed(s3, bucket, run_id=run_id, record=record, verify_hash=provider in PROVIDERS)
            if existing:
                resumed_record = {"asset_id": aid, "ticker": symbol}
                if provider in PROVIDERS:
                    resumed_record.update(existing["validation"])
                skipped.append(resumed_record)
                _audit_event(
                    s3,
                    bucket,
                    provider=provider,
                    run_id=run_id,
                    status="already_committed",
                    fingerprint=fingerprint,
                    end=end,
                    record=record,
                    output_keys=[
                        existing["data"]["key"],
                        f"{_target_prefix(run_id, aid, provider)}/manifest.json",
                    ],
                    metadata=existing.get("validation", {}),
                )
            else:
                result = _acquire_one(
                    s3,
                    bucket,
                    run_id=run_id,
                    record=record,
                    end=end,
                    retry_count=retry_count,
                    retry_delay=retry_delay,
                    ticker_factory=ticker_factory,
                    sleep=sleep,
                    eodhd_token=eodhd_token,
                    banxico_token=banxico_token,
                    pace=pace,
                )
                completed.append(result)
                manifest = _completed(s3, bucket, run_id=run_id, record=record, verify_hash=False)
                if manifest is None:
                    raise BronzeIngestError(f"Committed manifest missing for {aid}")
                _audit_event(
                    s3,
                    bucket,
                    provider=provider,
                    run_id=run_id,
                    status="success",
                    fingerprint=fingerprint,
                    end=end,
                    record=record,
                    output_keys=[
                        manifest["data"]["key"],
                        f"{_target_prefix(run_id, aid, provider)}/manifest.json",
                    ],
                    metadata=manifest["validation"],
                )
        except (KeyboardInterrupt, SystemExit):
            print(
                f"\\n[bronze][interrupted] done={done - 1}/{total}; rerun identical command to resume.\\n",
                flush=True,
            )
            _audit_event(
                s3,
                bucket,
                provider=provider,
                run_id=run_id,
                status="interrupted",
                fingerprint=fingerprint,
                end=end,
                record=record,
                metadata={"processed_before_interrupt": done - 1},
            )
            raise
        except Exception as exc:
            failure = {
                "asset_id": aid,
                "ticker": symbol,
                "error": f"{type(exc).__name__}: {exc}"[:2000],
            }
            failures.append(failure)
            _record_failure(s3, bucket, run_id, record, exc)
            _audit_event(
                s3,
                bucket,
                provider=provider,
                run_id=run_id,
                status="failed",
                fingerprint=fingerprint,
                end=end,
                record=record,
                error=failure["error"],
                metadata={"selected_index": done, "selected_total": total},
            )
            if len(failures) <= print_first_failures:
                print(
                    f"[bronze][fail][{len(failures)}] "
                    f"{done}/{total} asset_id={aid} provider={symbol} "
                    f"error={failure['error'][:320]}",
                    flush=True,
                )

    for done, _ in enumerate(_bronze_workers(enumerate(selected, 1), process, workers), 1):
        _print_progress(
            done=done,
            total=total,
            ok=len(completed),
            resumed=len(skipped),
            failed=len(failures),
            started_monotonic=started_monotonic,
            progress_every=progress_every,
        )
        if workers == 1 and pause_seconds:
            sleep(pause_seconds)
    completed.sort(key=lambda item: item["asset_id"])
    failures.sort(key=lambda item: item["asset_id"])
    result = {
        "schema": "alpha_edge_full_history_report_v1",
        "run_id": run_id,
        "source_fingerprint": fingerprint,
        "end_exclusive": end,
        "started_at_utc": started,
        "completed_at_utc": _utc_now(),
        "selected": len(selected),
        "succeeded": len(completed),
        "already_committed": len(skipped),
        "failed": len(failures),
        "state": "complete" if not failures else "completed_with_failures",
        "failure_details": failures,
        "successes": completed,
    }
    if exclusions is not None:
        result["provider_exclusions"] = exclusions
    if provider in PROVIDERS:
        result.update(
            entity_type="economic_series",
            registry_version=fingerprint,
            start_inclusive=start,
            production_eligible=False,
            reference_series_coverage=completed + skipped,
        )
    key = f"{root}/runs/{run_id}/reports/{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex}.json"
    _put_immutable(s3, bucket, key, _json_bytes(result), "application/json")
    result["report_s3_uri"] = f"s3://{bucket}/{key}"
    result["audit_final_key"] = _audit_event(
        s3,
        bucket,
        provider=provider,
        run_id=run_id,
        status="complete" if not failures else "completed_with_failures",
        fingerprint=fingerprint,
        end=end,
        output_keys=[key],
        metadata={
            "selected": len(selected),
            "succeeded": len(completed),
            "already_committed": len(skipped),
            "failed": len(failures),
            "elapsed_seconds": round(time.monotonic() - started_monotonic, 2),
        },
    )
    _print_progress(
        done=total,
        total=total,
        ok=len(completed),
        resumed=len(skipped),
        failed=len(failures),
        started_monotonic=started_monotonic,
        progress_every=progress_every,
        force=True,
    )
    print(
        f"[bronze][done] state={result['state']} "
        f"report={result['report_s3_uri']} "
        f"audit=s3://{bucket}/{result['audit_final_key']}",
        flush=True,
    )
    return result


def verify(
    s3: Any,
    bucket: str,
    *,
    fingerprint: str | None,
    run_id: str,
    only: list[str] | None = None,
    provider: str = "yahoo",
) -> dict:
    """Independent full-byte/Parquet check of every selected S3 asset commit."""
    config_key = f"{_root(provider)}/runs/{run_id}/run.json"
    config = json.loads(_read(s3, bucket, config_key))
    if provider in PROVIDERS and fingerprint is None:
        fingerprint = config.get("registry_version")
    if config.get("source_fingerprint") != fingerprint:
        raise BronzeIngestError("Run snapshot fingerprint differs from verification request")
    if provider in PROVIDERS:
        if (
            config.get("schema") != "alpha_edge_economic_series_run_v1"
            or config.get("provider_parameters", {}).get("provider") != provider
            or config.get("registry_version") != fingerprint
            or not fingerprint
        ):
            raise BronzeIngestError("Reference run provider or registry mismatch")
        document, _ = registry(s3, bucket, fingerprint)
        assets = records(document, provider, config["provider_parameters"]["category"])
        for record in assets:
            record.update(
                registry_version=fingerprint,
                start_inclusive=config.get("start_inclusive"),
                end_exclusive=config["end_exclusive"],
            )
    else:
        assets, _ = load_universe(s3, bucket, fingerprint)
    current = {a["asset_id"]: a for a in assets}
    wanted = config.get("requested_asset_ids", [])
    if not isinstance(wanted, list) or len(wanted) != len(set(wanted)) or (provider in PROVIDERS and not wanted):
        raise BronzeIngestError("Invalid run-selected asset IDs")
    if only:
        selected = {s.strip() for s in only}
        if provider in PROVIDERS:
            matches = {i: {i, current[i]["ticker"], _symbol(current[i])} & selected for i in wanted}
            found = set().union(*matches.values())
            if found != selected:
                raise BronzeIngestError("Unknown reference selector in run")
            wanted = [i for i in wanted if matches[i]]
        else:
            wanted = [i for i in wanted if i in selected or current.get(i, {}).get("ticker") in selected]
    if provider == "eodhd":
        mapped = load_mapping(
            s3, bucket, [current[i] for i in wanted], config["provider_parameters"]["mapping_version"]
        )
        if config.get("start_inclusive") is not None:
            for record in mapped:
                record["start_inclusive"] = config["start_inclusive"]
        current = {a["asset_id"]: a for a in mapped}
    stats = {"expected": len(wanted), "committed": 0, "missing": 0, "corrupt": 0}
    errors = []
    for aid in wanted:
        record = current.get(aid)
        if record is None:
            raise BronzeIngestError(f"Run asset is not included in its pinned source: {aid}")
        try:
            manifest = _completed(s3, bucket, run_id=run_id, record=record, verify_hash=True)
            if manifest is None:
                stats["missing"] += 1
            else:
                stats["committed"] += 1
        except Exception as exc:
            stats["corrupt"] += 1
            errors.append({"asset_id": aid, "error": str(exc)[:1000]})
    return {
        "schema": "alpha_edge_full_history_verification_v1",
        "run_id": run_id,
        "source_fingerprint": fingerprint,
        **stats,
        "errors": errors,
        "state": "pass" if stats["expected"] == stats["committed"] else "incomplete",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="S3-only, resumable multi-provider FULL-HISTORY Bronze ingestion")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("ingest", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--bucket", default=DEFAULT_BUCKET)
        p.add_argument("--region", default=DEFAULT_REGION)
        p.add_argument("--source-fingerprint", help="Override the active S3 universe with a pinned snapshot SHA256")
        p.add_argument("--run-id", required=True)
        p.add_argument("--provider", choices=("yahoo", "eodhd", *PROVIDERS), default="yahoo")
        p.add_argument("--registry-version", help="Pinned economic series registry SHA256 (FRED/ECB only)")
        p.add_argument("--only", default="", help="Comma-separated pilot selectors; omit for ALL included assets")
        if name == "ingest":
            p.add_argument("--category", choices=("fx",), default="fx")
            p.add_argument("--start", help="Inclusive EODHD or reference-series date for bounded ingestion")
            p.add_argument("--mapping-version", help="SHA256 of EODHD mapping registry")
            p.add_argument("--end", required=True, help="Exclusive date YYYY-MM-DD, before today's partial candle")
            p.add_argument("--execute", action="store_true", help="Explicit S3 writes; otherwise only dry run")
            p.add_argument("--retries", type=int, default=2)
            p.add_argument("--workers", type=int, default=1)
            p.add_argument("--pause-seconds", type=float, default=0.5)
            p.add_argument("--progress-every", type=int, default=10)
            p.add_argument("--print-first-failures", type=int, default=20)
            p.add_argument("--verbose-yahoo", action="store_true", help="Show raw yfinance diagnostics")
    args = parser.parse_args()
    s3 = boto3.client("s3", region_name=args.region)
    if args.provider in PROVIDERS:
        if args.source_fingerprint:
            parser.error("Reference series use --registry-version, not --source-fingerprint")
        fingerprint = args.registry_version
    else:
        if args.registry_version:
            parser.error("--registry-version is only for reference providers")
        fingerprint = resolve_source_fingerprint(s3, args.bucket, args.source_fingerprint)
    selectors = [x.strip() for x in args.only.split(",") if x.strip()] or None
    if args.command == "ingest":
        if not args.verbose_yahoo:
            # All failed acquisitions are still surfaced in the Bronze failure
            # stream and immutable S3 audit trail; Yahoo may emit several
            # misleading "possibly delisted" messages per one attempt.
            logging.getLogger("yfinance").setLevel(logging.CRITICAL)
        output = ingest(
            s3,
            args.bucket,
            fingerprint=fingerprint,
            run_id=args.run_id,
            end=args.end,
            execute=args.execute,
            only=selectors,
            retry_count=args.retries,
            pause_seconds=args.pause_seconds,
            workers=args.workers,
            progress_every=args.progress_every,
            print_first_failures=args.print_first_failures,
            provider=args.provider,
            mapping_version=args.mapping_version,
            region=args.region,
            category=args.category,
            start=args.start,
        )
    else:
        output = verify(
            s3,
            args.bucket,
            fingerprint=fingerprint,
            run_id=args.run_id,
            only=selectors,
            provider=args.provider,
        )
    # Full results are persisted as S3 run reports. Terminal output stays short.
    display = {k: v for k, v in output.items() if k not in {"successes", "failure_details"}}
    print(json.dumps(display, indent=2, default=str))
    if output.get("failed") or output.get("state") == "incomplete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
