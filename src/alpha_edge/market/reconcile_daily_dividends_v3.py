"""Corroborate appended cash dividends against an approved EODHD replay."""

import json
import math

from alpha_edge.market.eodhd_source_v3 import EodhdSourceError, verify_bundle
from alpha_edge.market.lakehouse_v3.storage import ROOT, LakehouseError, digest, read_json, verified_bytes

SESSION_SHA256 = "b30c68374973d3a2615a097e496eb06c0a8d895bb7bc4a13788ebf43e6a830e7"
AUDIT_SHA256 = "d50ba4de584804a5e269eafbf70fab6bedbfce0866f75a4b9c39c4574be1b36d"
EODHD_RUN = "bronze-aea100-multisource-20261208"
END = "2026-12-08"


def verify_dividend(day, currency, amount, dividends, splits):
    same_date = [row for row in dividends if row["date"] == day]
    if len(same_date) != 1:
        raise LakehouseError(f"EODHD has no unique dividend on {day}")
    reference = same_date[0]
    if reference.get("currency") != currency or not isinstance(reference.get("unadjustedValue"), (float, int)):
        raise LakehouseError(f"EODHD cash currency or unadjusted amount is unavailable or differs on {day}")
    if not math.isclose(reference["unadjustedValue"], amount, rel_tol=0, abs_tol=0.000001):
        raise LakehouseError(f"EODHD cash amount differs on {day}")
    if any(row["date"] == day for row in splits):
        raise LakehouseError(f"EODHD reports a same-day split on {day}")


def reconcile(s3, bucket, asset_id, action_rows):
    """Return checksum-pinned evidence for a complete set of matching cash events."""
    prefix = f"{ROOT}/bronze/eodhd_full_history/v1/runs/{EODHD_RUN}/assets/{digest(asset_id.encode())}"
    manifest = read_json(s3, bucket, f"{prefix}/manifest.json")
    source = manifest["data"]
    if (
        manifest.get("asset_id") != asset_id
        or manifest.get("schema") != "alpha_edge_eodhd_asset_v1"
        or manifest.get("end_exclusive") != END
        or manifest.get("run_id") != EODHD_RUN
        or manifest.get("status") != "committed"
        or not source["key"].startswith(f"{prefix}/objects/")
    ):
        raise LakehouseError("EODHD dividend evidence identity mismatch")
    raw = verified_bytes(s3, bucket, source)
    bundle = json.loads(raw)
    provenance = manifest["provenance"]
    try:
        verify_bundle(
            raw,
            {
                "asset_id": asset_id,
                "provider_symbol": manifest["provider_symbol"],
                "mapping_version": provenance["mapping_version"],
                "api_base": provenance["api_base"],
                "start_inclusive": manifest["start_inclusive"],
            },
            END,
        )
    except EodhdSourceError as exc:
        raise LakehouseError("EODHD dividend evidence failed bundle verification") from exc
    dividends = json.loads(bundle["responses"]["div"]["raw_json"])
    splits = json.loads(bundle["responses"]["splits"]["raw_json"])
    events = []
    for day, row in action_rows.iterrows():
        amount = float(row.dividends)
        if not math.isfinite(amount) or amount <= 0 or day < bundle["start_inclusive"]:
            raise LakehouseError(f"Invalid or uncovered cash dividend on {day}")
        verify_dividend(day, row.currency_original, amount, dividends, splits)
        events.append({"session_date": day, "currency": row.currency_original, "cash": amount})
    return {"source": source, "events": events}
