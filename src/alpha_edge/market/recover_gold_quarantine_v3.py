"""Reconcile and revalidate historical quarantine recovery as a nonproduction overlay."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from alpha_edge.market import (
    consolidated_split_decisions_v3 as residual,
    dividend_duplicate_evidence_v3 as duplicate_evidence,
    dividend_duplicate_registry_v3 as duplicates,
    historical_quarantine_v3 as quarantine,
)
from alpha_edge.market.audit_gold_release_quality_v3 import population
from alpha_edge.market.audit_silver_financial_acceptance_v3 import arithmetic_audit
from alpha_edge.market.build_gold_indicators_v3 import accepted_previous
from alpha_edge.market.build_silver_adjusted_v3 import load_bundle
from alpha_edge.market.build_silver_usd_v3 import convert, prepare_rates
from alpha_edge.market.dividend_currency_registry_v3 import apply_currency_corrections
from alpha_edge.market.gold_indicator_acceptance_v3 import inspect_asset as audit_indicators
from alpha_edge.market.gold_indicators_v3 import build_indicators
from alpha_edge.market.gold_return_acceptance_v3 import inspect_asset as audit_returns
from alpha_edge.market.gold_returns_v3 import build_returns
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
from alpha_edge.market.silver_financial_evidence_v3 import extract_source_actions
from alpha_edge.market.split_basis_eligibility_v3 import annotate_candidate, load_approved_basis

SCOPE = f"{ROOT}/gold/quarantine_recovery_candidates/v1"
QUALITY = {
    "key": f"{ROOT}/gold/release_quality_audits/v1/runs/aea98-quality-full-universe-20261206/manifest.json",
    "sha256": "fa1f1abec1b63230e78b40570d0e7fa34fa3f926b0386c9d7a8675befcfce759",
}
EXECUTION_PLAN = "9e111f4b6be9a2d81c19001ad1dfe6ca24542f0f976dd5f9abb781ba556043a5"


def propose(source, findings):
    """Preserve old decisions; remove only independently reconciled prefix holds."""
    candidate = source.copy(deep=True)
    original = candidate.historical_quarantine.eq(True)
    expected = candidate.candidate_expected_session.eq(True)
    remaining = candidate.candidate_split_basis_remaining_prefix_quarantine.eq(True)
    days = pd.to_datetime(candidate.session_date)
    blocked = pd.to_datetime(findings.loc[findings.scope.eq("session"), "effective_date"])
    raw = pd.to_numeric(candidate.close, errors="coerce")
    release = original & expected & ~remaining & np.isfinite(raw) & raw.gt(0) & ~days.isin(blocked)
    candidate["original_historical_quarantine"] = original
    candidate["historical_quarantine"] = original & ~release
    economic = (
        candidate.candidate_split_basis_economic_review_required.eq(True)
        | candidate.candidate_split_basis_large_return_review.eq(True)
    )
    hold = release & economic
    candidate["candidate_return_review_required"] = candidate.candidate_return_review_required.eq(True) | hold
    return candidate, release, hold


def extreme_endpoints(source, release, dates):
    """Keep both observations behind each flagged return out of the candidate."""
    expected = source.index[source.candidate_expected_session.eq(True)]
    sessions = pd.Index(pd.to_datetime(source.loc[expected, "session_date"]))
    positions = sessions.get_indexer(pd.to_datetime(sorted(dates)))
    if (positions <= 0).any():
        raise ValueError("Flagged return has no identifiable predecessor")
    endpoints = expected[sorted(set(positions) | set(positions - 1))]
    already_quarantined = source.historical_quarantine.eq(True)
    protected = endpoints[~(release | already_quarantined).loc[endpoints].to_numpy()]
    if len(protected):
        days = source.loc[protected, "session_date"].astype(str).tolist()
        raise ValueError(f"Flagged return touches an observation outside original quarantine: {days}")
    return endpoints


def compare_existing(old, new):
    """Never accept a candidate that loses or changes an already accepted return."""
    differences = {}
    for col in old:
        if not (col.startswith("gold_") and col.endswith("_return")):
            continue
        known = old[col].notna()
        count = int((~np.isclose(old.loc[known, col], new.loc[known, col], rtol=1e-7, atol=1e-9)).sum())
        if count:
            differences[col] = count
    return differences


def reconcile(raw, source, bundle, approvals, aid, sha):
    symbol = str(raw.provider_symbol.iloc[0])
    actions, _ = extract_source_actions(raw)
    normalized, _ = apply_currency_corrections(
        actions, bundle["currency"], asset_id=aid, provider_symbol=symbol, bronze_sha256=sha
    )
    dup, _ = duplicate_evidence.assess(raw, normalized)
    dup = duplicates.mark_legitimate_pairs(
        dup, normalized, bundle["duplicates"], asset_id=aid, provider_symbol=symbol, bronze_sha256=sha
    )
    _, findings, summary = quarantine.assess(
        raw, normalized, asset_id=aid, provider_symbol=symbol, bronze_sha256=sha,
        registry=bundle["quarantine"], duplicate_findings=dup,
    )
    boundary = summary["quarantine_through"]
    original = pd.to_datetime(source.session_date).le(pd.Timestamp(boundary)) if boundary else pd.Series(False, index=source.index)
    if not original.equals(source.historical_quarantine.eq(True)):
        raise ValueError("Original quarantine did not reconcile")
    # Use the same source-hash and ratio validation as AEA-94, not just date matching.
    replay = source.set_index("session_date", drop=False).copy()
    annotate_candidate(
        replay, raw.set_index("session_date", drop=False), findings, approvals,
        asset_id=aid, symbol=symbol, sha=sha,
    )
    for column in (
        "candidate_split_basis_approved",
        "candidate_split_basis_approval_version",
        "candidate_split_basis_economic_review_required",
        "candidate_split_basis_large_return_review",
        "candidate_split_basis_remaining_prefix_quarantine",
    ):
        if not replay[column].reset_index(drop=True).equals(source[column].reset_index(drop=True)):
            raise ValueError(f"Replayed evidence differs: {column}")
    remaining = findings.loc[
        findings.scope.eq("prefix")
        & ~(findings.reason.eq("split_price_basis_unverified") & findings.effective_date.isin(approvals))
    ]
    return findings, {
        "original_boundary": boundary,
        "remaining_boundary": remaining.effective_date.max() if not remaining.empty else None,
        "remaining_reasons": remaining.reason.value_counts().to_dict(),
    }


def run(s3, bucket, run_id, workers=4, execute=False, only=None, extreme_receipt=None):
    check_id(run_id)
    if not 1 <= workers <= 16:
        raise ValueError("Invalid worker count")

    def read(ref):
        return json.loads(verified_bytes(s3, bucket, ref))

    quality = read(QUALITY)
    if quality.get("full_universe") is not True or quality.get("schema") != "alpha_edge_gold_release_quality_v1":
        raise ValueError("Expected pinned full quality inventory")
    indicators = accepted_previous(s3, bucket, quality["indicator"], quality["indicator_receipt"])
    gold_doc = read(quality["gold"])
    silver_doc = read(gold_doc["silver"])
    plan = read(silver_doc["plan"])
    fx = read(silver_doc["fx"])
    if (
        quality["silver"] != gold_doc["silver"]
        or quality["financial_plan"] != silver_doc["plan"]
        or quality["fx"] != silver_doc["fx"]
        or silver_doc["rates"] != fx["rates"]
    ):
        raise ValueError("Quality lineage mismatch")
    gold, silver, financial, inventory = (
        population(d["assets"]) for d in (gold_doc, silver_doc, plan, quality)
    )
    if not set(gold) == set(silver) == set(financial) == set(indicators) == set(inventory):
        raise ValueError("Population mismatch")
    affected = {
        aid for aid, report in inventory.items()
        if report["finding_counts"].get("HISTORICAL_QUARANTINE", 0)
    }
    if sum(inventory[a]["finding_counts"].get("HISTORICAL_QUARANTINE", 0) for a in affected) != quality["totals"]["finding_counts"]["HISTORICAL_QUARANTINE"]:
        raise ValueError("Quarantine inventory totals mismatch")
    review = {}
    if extreme_receipt is not None:
        previous = read(extreme_receipt)
        if (
            previous.get("schema") != "alpha_edge_aea98_quarantine_recovery_v1"
            or previous.get("full_affected_population") is not True
            or previous.get("quality") != QUALITY
            or previous.get("execution_plan_version") != EXECUTION_PLAN
            or any(previous.get(k) != quality[k] for k in ("silver", "gold", "indicator"))
        ):
            raise ValueError("Recovery receipt does not match the baseline")
        previous_assets = population(previous["assets"])
        if set(previous_assets) != affected:
            raise ValueError("Recovery receipt population mismatch")
        review = {
            aid: {day for days in row["new_extreme_reviews"].values() for day in days}
            for aid, row in previous_assets.items()
            if row["state"] == "held" and row.get("new_extreme_reviews")
            and not any(row.get(field) for field in (
                "diagnostic_error", "local_financial_failure_sessions",
                "return_failures", "indicator_failures", "changed_existing_returns",
            ))
        }

    eligible = set(review) if extreme_receipt is not None else affected
    selected = sorted(only or eligible)
    if len(set(selected)) != len(selected) or not selected or not set(selected) <= eligible:
        raise ValueError("Expected affected asset selectors")
    execution = residual.load_execution_plan(s3, bucket, EXECUTION_PLAN)
    bundle = load_bundle(s3, bucket, execution["bundle_version"])
    approvals = load_approved_basis(
        s3, bucket, execution["split_basis_approvals"], execution["deterministic_basis_approvals"],
        execution["expected_split_approvals"],
    )
    rates = prepare_rates(verified_frame(s3, bucket, fx["rates"]))
    root = f"{SCOPE}/runs/{run_id}"
    config = {
        "schema": "alpha_edge_aea98_quarantine_recovery_v1",
        "run_id": run_id, "quality": QUALITY, "execution_plan_version": EXECUTION_PLAN,
        "selected": selected, "production_eligible": False, "observation_time_verified": False,
        "full_affected_population": set(selected) == affected,
        "gold": quality["gold"], "silver": quality["silver"], "indicator": quality["indicator"],
    }

    if extreme_receipt is not None:
        config["extreme_review_receipt"] = extreme_receipt

    def save(key, payload, content_type):
        return put_immutable(s3, bucket, key, payload, content_type=content_type, scope=SCOPE)

    if execute:
        save(f"{root}/config.json", json_bytes(config), "application/json")

    def process(aid):
        entry, g, s = financial[aid], gold[aid], silver[aid]
        baseline = {"silver": s["output"], "gold": g["output"], "indicator": indicators[aid]["output"]}
        report = {"asset_id": aid, "baseline": baseline, "outputs": baseline, "state": "held"}
        try:
            if g["source"] != s["output"] or s["source"] != entry["output"] or g["calendar"] != entry["calendar"]:
                raise ValueError("Upstream lineage mismatch")
            source = verified_frame(s3, bucket, entry["output"]).reset_index(drop=True)
            old = verified_frame(s3, bucket, g["output"]).reset_index(drop=True)
            cal = verified_frame(s3, bucket, entry["calendar"])
            calendar_findings = verified_frame(s3, bucket, entry["findings"])
            if not source.asset_id.eq(aid).all() or len(source) != g["rows"]:
                raise ValueError("Source asset mismatch")
            pd.testing.assert_frame_equal(source, old[source.columns], check_exact=True)
            session = read(entry["session_manifest"])
            raw_ref = {"key": session["source_data_key"], "sha256": session["source_data_sha256"]}
            raw = verified_frame(s3, bucket, raw_ref)
            findings, reconciliation = reconcile(raw, source, bundle, approvals.get(aid, {}), aid, raw_ref["sha256"])
            candidate, release, hold = propose(source, findings)
            report.update(reconciliation)
            report["ticker"] = str(source.provider_symbol.iloc[-1])
            report["quarantined_rows"] = int((source.candidate_expected_session.eq(True) & source.historical_quarantine.eq(True)).sum())
            if report["quarantined_rows"] != inventory[aid]["finding_counts"]["HISTORICAL_QUARANTINE"]:
                raise ValueError("Quarantine row inventory mismatch")
            if aid in review:
                endpoints = extreme_endpoints(source, release, review[aid])
                candidate.loc[endpoints, "historical_quarantine"] = True
                release.loc[endpoints] = False
                report["flagged_return_sessions"] = len(review[aid])
                report["retained_endpoint_sessions"] = len(endpoints)
            report["proposed_recovery"] = int(release.sum())
            report["economic_review_holds"] = int(hold.sum())
            if not release.any():
                report["state"] = "unchanged"
                return report
            _, _, _, local = arithmetic_audit(source, cal, calendar_findings)
            usd = convert(candidate, cal, rates, asset_id=aid)
            recovered = build_returns(usd)
            ind = build_indicators(recovered)
            returns = audit_returns(usd, recovered, cal)
            indicator = audit_indicators(recovered, ind)
            changed = compare_existing(old, recovered)
            extreme = {}
            for col in recovered:
                if col.startswith("gold_") and col.endswith("_review") and col in old:
                    mask = recovered[col].eq(True) & ~old[col].eq(True)
                    if mask.any():
                        extreme[col] = recovered.loc[mask, "session_date"].astype(str).tolist()
            total = "gold_usd_eod_total_return"
            report.update(
                additional_usd_total_returns=int((old[total].isna() & recovered[total].notna()).sum()),
                populated_indicator_rows=int(ind.close.notna().sum()),
                local_financial_failure_sessions=[str(x) for x in local["failure_sessions"]],
                return_failures=returns["failures"], indicator_failures=indicator["failures"],
                changed_existing_returns=changed, new_extreme_reviews=extreme,
            )
            if local["failure_sessions"] or returns["failures"] or indicator["failures"] or changed or extreme:
                return report
            if execute:
                output = {}
                for name, frame in (("silver", usd), ("gold", recovered), ("indicator", ind)):
                    payload = parquet_bytes(frame)
                    output[name] = save(
                        f"{root}/objects/{digest(aid.encode())}/{name}-{digest(payload)}.parquet",
                        payload, "application/vnd.apache.parquet",
                    )
                report["outputs"] = output
            report["state"] = "candidate_pass"
            return report
        except (ValueError, AssertionError) as exc:
            report["diagnostic_error"] = str(exc)
            return report

    reports = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, report in enumerate(pool.map(process, selected), 1):
            reports.append(report)
            if i % 25 == 0 or i == len(selected):
                print(f"[quarantine recovery] {i}/{len(selected)} assets", flush=True)
    passed = [r for r in reports if r["state"] == "candidate_pass"]
    held = [r for r in reports if r["state"] == "held"]
    summary = {
        **config,
        "universe_assets": len(gold), "affected_assets": len(affected),
        "processed_assets": len(reports), "candidate_pass_assets": len(passed),
        "unchanged_assets": sum(r["state"] == "unchanged" for r in reports),
        "held_assets": len(held),
        "recovered_prefix_rows": sum(r["proposed_recovery"] for r in passed),
        "additional_usd_total_returns": sum(r["additional_usd_total_returns"] for r in passed),
        "held_proposed_rows": sum(r.get("proposed_recovery", 0) for r in held),
        "state": "review_required" if held else "candidate_audit_pass",
        "assets": reports,
    }
    if execute:
        summary["receipt"] = save(f"{root}/manifest.json", json_bytes(summary), "application/json")
    return summary


def main():
    import boto3

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default="alpha-edge-algo")
    parser.add_argument("--region", default="eu-west-1")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", action="append")
    parser.add_argument("--extreme-review-run")
    parser.add_argument("--extreme-review-sha256")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if bool(args.extreme_review_run) != bool(args.extreme_review_sha256):
        parser.error("Provide both extreme-review run and SHA-256")
    ref = None
    if args.extreme_review_run:
        ref = {
            "key": f"{SCOPE}/runs/{check_id(args.extreme_review_run)}/manifest.json",
            "sha256": args.extreme_review_sha256,
        }
    result = run(boto3.client("s3", region_name=args.region), args.bucket, args.run_id,
                 args.workers, args.execute, args.only, ref)
    print(json.dumps({
        **{k: v for k, v in result.items() if k not in ("assets", "selected")},
        "held_examples": [r for r in result["assets"] if r["state"] == "held"][:10],
        "retained_endpoint_sessions": sum(r.get("retained_endpoint_sessions", 0) for r in result["assets"]),
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
