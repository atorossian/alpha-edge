"""Aggregate pinned Gold quality evidence without changing production state."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

PREFIX = "gold_usd_eod_"
HOLD_FLAGS = (
    "candidate_residual_boundary_review",
    "candidate_residual_cash_review",
    "candidate_return_review_required",
)


def population(records):
    assets = {a["asset_id"]: a for a in records}
    if not assets or len(assets) != len(records) or any(not a for a in assets):
        raise ValueError("Invalid asset population")
    return assets


def summarize_asset(asset_id, gold, indicators, calendar):
    """Report observed session restrictions; do not infer missing prices."""
    gold = gold.reset_index(drop=True)
    indicators = indicators.reset_index(drop=True)
    calendar = calendar.reset_index(drop=True)
    for frame in (gold, indicators, calendar):
        if not frame.asset_id.eq(asset_id).all():
            raise ValueError(f"Wrong asset identity: {asset_id}")
    dates = pd.to_datetime(gold.session_date)
    idates = pd.to_datetime(indicators.date)
    cdates = pd.to_datetime(calendar.session_date)
    if any(d.isna().any() or d.duplicated().any() for d in (dates, idates, cdates)):
        raise ValueError(f"Invalid session identity: {asset_id}")
    expected = gold.candidate_expected_session.eq(True)
    if not dates[expected].reset_index(drop=True).equals(idates):
        raise ValueError(f"Expected sessions differ from indicators: {asset_id}")
    if not gold.production_eligible.eq(False).all() or not indicators.production_eligible.eq(False).all():
        raise ValueError(f"Unexpected production eligibility: {asset_id}")
    findings = []

    def add(mask, date_series, reason, disposition, detail):
        selected = date_series.loc[mask]
        if len(selected):
            findings.append(pd.DataFrame({
                "asset_id": asset_id,
                "session_date": selected.to_numpy(),
                "reason": reason,
                "disposition": disposition,
                "detail": detail,
            }))

    held = indicators.close.isna()
    add(~expected, dates, "UNEXPECTED_SESSION", "documented_hold", "excluded from indicators")
    add(held, idates, "INDICATOR_INPUT_HELD", "documented_hold", "no eligible indicator close")
    add(expected & gold.historical_quarantine.eq(True), dates, "HISTORICAL_QUARANTINE",
        "documented_hold", "inherited source quarantine")
    for flag in HOLD_FLAGS:
        if flag in gold:
            add(expected & gold[flag].eq(True), dates, "CORPORATE_ACTION_UNRESOLVED",
                "documented_hold", flag)
    for flag in ("price_review", "total_review"):
        add(expected & gold[PREFIX + flag].eq(True), dates, "EXTREME_RETURN_REVIEW",
            "blocking", PREFIX + flag)
    fx_status = gold.usd_eod_fx_status
    excluded_fx = fx_status.eq("fx_instrument_excluded")
    add(expected & excluded_fx, dates, "UNSUPPORTED_INSTRUMENT", "documented_hold", "FX instrument")
    invalid_fx = ~fx_status.isin(["usd_identity", "same_date_reference", "prior_reference", "fx_instrument_excluded"])
    for status in sorted(fx_status.loc[expected & invalid_fx].dropna().unique()):
        add(expected & fx_status.eq(status), dates, "FX_UNSUPPORTED_OR_STALE", "documented_hold", str(status))
    add(expected & fx_status.isna(), dates, "FX_UNSUPPORTED_OR_STALE", "documented_hold", "missing status")
    gap = dates.map(pd.Series(calendar.previous_expected_session_missing.to_numpy(), index=cdates)).eq(True)
    prior_manual = gold.loc[expected, "candidate_origin"].eq("manual_observation").shift(fill_value=False)
    unfilled = gap[expected] & ~prior_manual
    add(unfilled, dates[expected], "SESSION_GAP_UNRESOLVED", "documented_hold", "gap boundary, not missing date")
    add(gap[expected] & prior_manual, dates[expected], "MANUAL_GAP_BOUNDARY", "informational",
        "manual predecessor")
    add(expected & gold.historical_quarantine.eq(True) & dates.isin(idates[~held]), dates,
        "HOLD_VIOLATION", "blocking", "quarantined indicator populated")
    ret = gold[PREFIX + "total_log_return"]
    add(expected & dates.isin(dates[expected][unfilled]) & ret.notna(), dates,
        "HOLD_VIOLATION", "blocking", "return bridges unresolved gap")
    columns = ["asset_id", "session_date", "reason", "disposition", "detail"]
    table = pd.concat(findings, ignore_index=True) if findings else pd.DataFrame(columns=columns)
    report = {
        "asset_id": asset_id,
        "source_rows": len(gold),
        "indicator_rows": len(indicators),
        "excluded_non_session_rows": int((~expected).sum()),
        "held_indicator_rows": int(held.sum()),
        "populated_indicator_rows": int((~held).sum()),
        "finding_counts": table.reason.value_counts().to_dict(),
        "disposition_counts": table.disposition.value_counts().to_dict(),
        "affected_sessions": int(table.session_date.nunique()),
        "blocking_sessions": int(table.loc[table.disposition.eq("blocking"), "session_date"].nunique()),
    }
    return report, table


def run(s3, bucket, indicator_ref, receipt_ref, run_id, workers=4, execute=False, only=None):
    """First aggregation pass: accepted Silver USD/Gold lineage and session findings."""
    from alpha_edge.market.build_gold_indicators_v3 import accepted_previous
    from alpha_edge.market.lakehouse_v3.storage import (
        ROOT, check_id, digest, json_bytes, parquet_bytes, put_immutable, verified_bytes, verified_frame,
    )

    check_id(run_id)
    if not 1 <= workers <= 16:
        raise ValueError("workers must be between 1 and 16")

    def read(ref):
        return json.loads(verified_bytes(s3, bucket, ref))

    indicators = accepted_previous(s3, bucket, indicator_ref, receipt_ref)
    manifest = read(indicator_ref)
    gold_doc = read(manifest["gold"])
    silver_doc = read(gold_doc["silver"])
    plan = read(silver_doc["plan"])
    fx = read(silver_doc["fx"])
    if silver_doc.get("schema") != "alpha_edge_silver_usd_candidate_v1" or fx.get("schema") != "alpha_edge_fx_reference_audit_v1":
        raise ValueError("Unexpected upstream evidence schema")
    gold, silver, financial = (population(d["assets"]) for d in (gold_doc, silver_doc, plan))
    if set(indicators) != set(gold) or set(gold) != set(silver) or set(silver) != set(financial):
        raise ValueError("Financial/Silver/Gold asset populations differ")
    if len(silver_doc["selected"]) != len(silver) or set(silver_doc["selected"]) != set(silver):
        raise ValueError("Silver selection mismatch")
    if silver_doc["rates"] != fx["rates"]:
        raise ValueError("FX evidence mismatch")
    for aid, a in gold.items():
        b, c = silver[aid], financial[aid]
        if (a["source"] != b["output"] or b["source"] != c["output"]
                or a["calendar"] != b["calendar"] or b["calendar"] != c["calendar"]
                or a["rows"] != b["rows"] or b["rows"] != c["candidate_rows"]):
            raise ValueError(f"Upstream lineage mismatch: {aid}")
    selected = sorted(only or gold)
    if len(set(selected)) != len(selected) or not set(selected) <= set(gold):
        raise ValueError("Invalid asset selection")
    scope = f"{ROOT}/gold/release_quality_audits/v1"
    root = f"{scope}/runs/{run_id}"
    config = {"indicator": indicator_ref, "indicator_receipt": receipt_ref, "selected": selected}

    def save(key, payload, content_type):
        return put_immutable(s3, bucket, key, payload, content_type=content_type, scope=scope)

    if execute:
        save(f"{root}/config.json", json_bytes(config), "application/json")

    def process(aid):
        g, i = gold[aid], indicators[aid]
        frame = verified_frame(s3, bucket, g["output"])
        ind = verified_frame(s3, bucket, i["output"])
        cal = verified_frame(s3, bucket, g["calendar"])
        report, table = summarize_asset(aid, frame, ind, cal)
        for actual, expected in (("source_rows", g["rows"]), ("indicator_rows", i["rows"]),
                                 ("held_indicator_rows", i["held_rows"]),
                                 ("excluded_non_session_rows", i["excluded_non_session_rows"])):
            if report[actual] != expected:
                raise ValueError(f"Persisted count mismatch: {aid}/{actual}")
        if execute and not table.empty:
            payload = parquet_bytes(table)
            report["findings"] = save(
                f"{root}/findings/{digest(aid.encode())}/{digest(payload)}.parquet",
                payload, "application/vnd.apache.parquet",
            )
        return report

    reports = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, report in enumerate(pool.map(process, selected), 1):
            reports.append(report)
            if index % 25 == 0 or index == len(selected):
                print(f"[release-quality] {index}/{len(selected)} assets", flush=True)
    totals = {}
    for key in ("source_rows", "indicator_rows", "excluded_non_session_rows", "held_indicator_rows",
                "populated_indicator_rows", "affected_sessions", "blocking_sessions"):
        totals[key] = sum(r[key] for r in reports)
    for key in ("finding_counts", "disposition_counts"):
        counts = Counter()
        for r in reports:
            counts.update(r[key])
        totals[key] = dict(counts)
    result = {
        "schema": "alpha_edge_gold_release_quality_v1",
        "run_id": run_id,
        **config,
        "gold": manifest["gold"],
        "gold_receipt": manifest["acceptance"],
        "silver": gold_doc["silver"],
        "financial_plan": silver_doc["plan"],
        "fx": silver_doc["fx"],
        "full_universe": set(selected) == set(gold),
        "asset_count": len(reports),
        "totals": totals,
        "state": "incomplete",
        "production_eligible": False,
        "observation_time_verified": False,
        "global_blockers": [
            "Universe/Bronze/source revision and independent external evidence reconciliation pending",
            "Independent financial/FX approval evidence reconciliation pending",
            "Observation availability/vintage unverified",
            "Independent release approval and integration/rollback evidence pending",
        ],
        "assets": reports,
    }
    if execute:
        result["receipt"] = save(f"{root}/manifest.json", json_bytes(result), "application/json")
    return result


def main():
    import boto3

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default="alpha-edge-algo")
    parser.add_argument("--region", default="eu-west-1")
    parser.add_argument("--indicator-run", default="aea97-indicators-repaired-20261204")
    parser.add_argument("--indicator-sha256", default="516b8d69b6b32e01e84dda76b7fffc8f6e64daaf9e4f3d4769a639f551308f1f")
    parser.add_argument("--receipt-run", default="aea97-indicators-final-audit-20261205")
    parser.add_argument("--receipt-sha256", default="2fae3138f9477b643357f8f097b635a56c8672c63d0720c8a4e53091f7857ed2")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", action="append")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    from alpha_edge.market.lakehouse_v3.storage import ROOT, check_id

    result = run(
        boto3.client("s3", region_name=args.region), args.bucket,
        {"key": f"{ROOT}/gold/indicator_candidates/v1/runs/{check_id(args.indicator_run)}/manifest.json",
         "sha256": args.indicator_sha256},
        {"key": f"{ROOT}/gold/indicator_acceptance_audits/v1/runs/{check_id(args.receipt_run)}/manifest.json",
         "sha256": args.receipt_sha256},
        args.run_id, args.workers, args.execute, args.only,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "assets"}, indent=2))


if __name__ == "__main__":
    main()

