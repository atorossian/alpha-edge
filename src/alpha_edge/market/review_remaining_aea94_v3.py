"""Review all pinned outstanding AEA-94 events in one resumable S3-only run.

The output is an evidence/patch registry, not a production price publication.
Missing evidence is explicit; provider agreement alone is not issuer acceptance.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from alpha_edge.market.build_priority_reconstruction_v3 import indexed

ROOT = "market/lake_v3/silver/financial_acceptance_reviews/v1/runs"
QUEUE = "aea94-final-241-execution-queue-20261129"
OHLC = ("open", "high", "low", "close")


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def near(a, b, tolerance=.005):
    a, b = number(a), number(b)
    return a is not None and b is not None and math.isclose(a, b, rel_tol=tolerance, abs_tol=1e-8)


def anchor(raw, provider, dates):
    days = dates.intersection(raw.index).intersection(provider.index)
    a, b = raw.loc[days], provider.loc[days]
    good = a.close.gt(0) & b.close.gt(0) & a.volume.gt(0) & b.volume.gt(0)
    a, b = a.loc[good], b.loc[good]
    if len(a) < 3:
        return None
    scales = a.close / b.close
    if not np.isfinite(scales).all():
        return None
    mid = float(scales.median())
    error = float((scales / mid - 1).abs().max())
    if error > .005:
        return None
    fields = {}
    for col in OHLC:
        if a[col].gt(0).all() and b[col].gt(0).all():
            fields[col] = number((a[col] / b[col] / mid - 1).abs().max())
    full = len(fields) == 4 and all(v is not None and v <= .005 for v in fields.values())
    return {"scale": mid, "sessions": len(a), "first": str(a.index[0]), "last": str(a.index[-1]),
            "close_error": error, "full_ohlc": full}


def ratio_of(row):
    try:
        a, b = row["split"].split("/")
        ratio = float(a) / float(b)
        return ratio if math.isfinite(ratio) and ratio > 0 else None
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def review_event(raw, frame, provider, responses, event):
    day = event["date"]
    out = {k: event[k] for k in ("asset_id", "symbol", "date", "status", "baseline_outcome")}
    out["original_status"] = out.pop("status")
    out["status"] = "retain_review"
    issuer = event.get("issuer_review") or {}
    out["issuer_disposition"] = issuer.get("disposition")
    trade = frame.index[frame.candidate_expected_session.eq(True)]
    if day not in trade or day not in raw.index:
        return {**out, "reason": "event_session_unavailable"}
    pos = trade.get_loc(day)
    if pos == 0:
        return {**out, "reason": "missing_predecessor"}
    prev = trade[pos - 1]
    if prev not in raw.index:
        return {**out, "reason": "missing_source_predecessor"}
    if provider.empty or day not in provider.index or prev not in provider.index:
        return {**out, "reason": "independent_boundary_coverage_unavailable"}
    p, c = (number(frame.at[d, "candidate_close"]) for d in (prev, day))
    rp, rc = (number(raw.at[d, "close"]) for d in (prev, day))
    ep, ec = (number(provider.at[d, "close"]) for d in (prev, day))
    share = number(frame.at[day, "candidate_share_multiplier"])
    cash = number(frame.at[day, "candidate_cash"])
    spin = number(frame.at[day, "candidate_spin_actual"])
    spin_ref = number(frame.at[day, "candidate_spin_reference"])
    total = number(frame.at[day, "candidate_total_return"])
    source_ratio = number(raw.at[day, "stock_splits"])
    if any(v is None or v <= 0 for v in (p, c, rp, rc, ep, ec, share)):
        return {**out, "reason": "invalid_price_basis"}
    split_rows = responses.get("splits", [])
    div_rows = responses.get("div", [])
    exact = [r for r in split_rows if r["date"] == day]
    ratio = ratio_of(exact[0]) if len(exact) == 1 else None
    actions = set(raw.index[raw.stock_splits.fillna(0).ne(0)]) | {r["date"] for r in split_rows}
    before, after = trade[:pos], trade[pos:]
    earlier = [d for d in actions if d < day]
    later = [d for d in actions if d > day]
    if earlier:
        before = before[before >= max(earlier)]
    if later:
        after = after[after < min(later)]
    pre = post = None
    for size in (5, 10, 20, 40):
        pre = anchor(raw, provider, before[-size:]) or pre
        post = anchor(raw, provider, after[:size]) or post
    lo = (pd.Timestamp(day) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    hi = (pd.Timestamp(day) + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    nearby = [r for r in div_rows if lo <= r["date"] <= hi]
    out.update(pre=pre, post=post, provider_ratio=ratio, source_ratio=source_ratio,
               candidate_cash=cash, candidate_total_return=total, source_currency=str(raw.at[day, "currency_original"]),
               candidate_price_return=c*share/p-1, nearby_distributions=nearby,
               candidate_price_scale_pre=p/rp, candidate_price_scale_post=c/rc)
    if ratio is None:
        return {**out, "reason": "independent_share_ratio_or_date_required"}
    provider_return = ec*ratio/ep-1
    out["provider_price_return"] = provider_return
    out["price_difference_bps"] = abs(c*share/p-1-provider_return)*10000
    if issuer.get("disposition") == "segment_reconstruction_and_legal_ratio_review":
        prior = (event.get("anchor_review") or {}).get("anchor_diagnostic") or {}
        estimate = number(prior.get("implied_price_multiplier"))
        exact = 1/1300
        if (estimate is not None and near(estimate, exact) and near(ratio, 1.3)
                and near(source_ratio, 1.3) and near(share, 1) and near(p/rp, 1)
                and near(c/rc, 1) and abs(c/(p*exact)-1-provider_return) <= .005):
            # The prior verified anchors only identify the adjacent segment;
            # never rewrite the entire prefix across another corporate action.
            out.update(status="segment_reconstruction_evidence_candidate", proposed_price_multiplier=exact,
                       legal_share_ratio=.0013, provider_quote_ratio=ratio,
                       proposed_boundary_return=c/(p*exact)-1,
                       segment_start=max(earlier) if earlier else str(before[0]),
                       segment_end_exclusive=day,
                       reason="full_segment_cash_and_ohlc_validation_required")
            return out
    # These are exact issuer entitlements, not fitted amounts. Price scale,
    # original source amount and currency must independently agree.
    terms = {("CMIG4.SA", "2020-08-03"): ("BRL", .24974833850, 1.04113103206),
             ("KCR.HE", "2026-03-27"): ("EUR", 2.25, 3.0)}
    term = terms.get((event["symbol"], day))
    if term and issuer.get("source_url") and pre and post:
        currency, gross, legal = term
        # EODHD's original amount may itself be on the wrong basis (KCR).
        # Require unit share basis on original prices, no candidate overlay or spin.
        if (out["source_currency"] == currency and near(ratio, legal) and near(source_ratio, legal)
                and near(post["scale"]/pre["scale"], legal) and near(p/rp, 1) and near(c/rc, 1)
                and near(share, 1) and spin == 0 and spin_ref == 0 and cash is not None
                and out["price_difference_bps"] <= 50):
            proposed = gross*pre["scale"]
            if 0 <= proposed < p:
                out.update(status="issuer_cash_patch_candidate", proposed_cash=proposed,
                           issuer_gross_old_share=gross, issuer_share_ratio=legal,
                           proposed_return=(c+proposed)/p-1)
                return out
    # Complex issuer events must retain their explicit route rather than being
    # accidentally accepted by a numerical match.
    if issuer and issuer.get("disposition") not in {"cash_preservation_validation_candidate"}:
        return {**out, "reason": issuer["disposition"]}
    if not pre or not post:
        return {**out, "reason": "strict_independent_anchor_unavailable"}
    if not near(post["scale"]/pre["scale"], ratio) or not near(source_ratio, ratio):
        return {**out, "reason": "share_or_quote_basis_disagreement"}
    if out["price_difference_bps"] > 20:
        return {**out, "reason": "boundary_return_disagreement"}
    if cash is None or spin != 0 or spin_ref != 0 or total is None:
        return {**out, "reason": "economic_or_return_unavailable"}
    if not near(total, (c*share+cash)/p-1, 1e-7):
        return {**out, "reason": "candidate_arithmetic_conflict"}
    if cash or nearby:
        dated = [r for r in nearby if r["date"] == day]
        amounts = [number(r.get("unadjustedValue")) for r in dated]
        if (len(dated) != len(nearby) or not dated or any(v is None for v in amounts)
                or any(r.get("currency") != out["source_currency"] for r in dated)):
            return {**out, "reason": "distribution_date_currency_or_amount_review"}
        expected = sum(amounts)*pre["scale"]*p/rp
        out["provider_cash_on_candidate_basis"] = expected
        if not near(cash, expected) or cash < 0 or cash >= p:
            return {**out, "reason": "cash_entitlement_basis_conflict"}
        return {**out, "status": "cash_basis_corroborated_candidate", "reason": "economic_acceptance_still_required"}
    if not pre["full_ohlc"] or not post["full_ohlc"]:
        return {**out, "status": "close_basis_corroborated_candidate", "reason": "retain_ohlc_quarantine"}
    return {**out, "status": "price_return_corroborated_candidate", "reason": "candidate_only"}


def run(s3, bucket, version, run_id, workers, execute):
    from alpha_edge.market.lakehouse_v3.storage import (
        check_id, digest, json_bytes, put_immutable, read_object, verified_bytes, verified_frame,
    )

    check_id(run_id)
    root = f"{ROOT}/{run_id}"

    def read(ref):
        return json.loads(verified_bytes(s3, bucket, ref))

    def save(key, doc):
        return put_immutable(s3, bucket, key, json_bytes(doc), content_type="application/json", scope=ROOT)

    plan = read({"key": f"{ROOT}/{QUEUE}/objects/{version}.json", "sha256": version})
    groups = defaultdict(list)
    for event in plan["entries"]:
        groups[event["asset_id"]].append(event)
    if len(plan["entries"]) != 241 or len({(x["asset_id"], x["date"]) for x in plan["entries"]}) != 241:
        raise ValueError("Unexpected event population")

    def process(item):
        aid, events = item
        token = digest(aid.encode())
        cp = f"{root}/checkpoints/{token}.json"
        existing = read_object(s3, bucket, cp, optional=True) if execute else None
        if existing:
            blob, metadata = existing
            saved = json.loads(blob)
            if digest(blob) != metadata.get("sha256") or saved["queue_version"] != version or saved["asset_id"] != aid:
                raise ValueError("Checkpoint pin mismatch")
            return saved, True
        first = events[0]
        for x in events:
            if any(x[k] != first[k] for k in ("session_manifest", "base_output", "eodhd")):
                raise ValueError(f"Inconsistent source pins: {aid}")
        m = read(first["session_manifest"])
        if any(x.get("bronze_sha256") not in (None, m["source_data_sha256"]) for x in events):
            raise ValueError(f"Bronze pin mismatch: {aid}")
        raw = indexed(verified_frame(s3, bucket, {"key": m["source_data_key"], "sha256": m["source_data_sha256"]}))
        if not raw.asset_id.eq(aid).all():
            raise ValueError(f"Source identity mismatch: {aid}")
        frame = indexed(verified_frame(s3, bucket, first["base_output"]))
        if "asset_id" in frame and not frame.asset_id.eq(aid).all():
            raise ValueError(f"Candidate identity mismatch: {aid}")
        if first["eodhd"]:
            src = read(first["eodhd"])
            responses = {k: json.loads(v["raw_json"]) for k, v in src["responses"].items()}
            provider = pd.DataFrame(responses["eod"])
            if not provider.empty:
                provider = provider.set_index("date").sort_index()
                if not provider.index.is_unique:
                    raise ValueError(f"Duplicate provider session: {aid}")
        else:
            responses, provider = {}, pd.DataFrame()
        reports = [review_event(raw, frame, provider, responses, event) for event in events]
        result = {"asset_id": aid, "queue_version": version, "base_output": first["base_output"],
                  "bronze_sha256": m["source_data_sha256"], "eodhd": first["eodhd"], "events": reports}
        if execute:
            save(cp, result)
        return result, False

    results = []
    resumed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (result, reused) in enumerate(pool.map(process, sorted(groups.items())), 1):
            results.extend(result["events"])
            resumed += int(reused)
            if i % 10 == 0 or i == len(groups):
                print(f"[AEA94 remaining] {i}/{len(groups)}; resumed={resumed}", flush=True)
    if len(results) != 241 or len({(x["asset_id"], x["date"]) for x in results}) != 241:
        raise ValueError("Incomplete report")
    doc = {"schema": "alpha_edge_remaining_aea94_review_v1", "queue_version": version,
           "events": results, "statistics": dict(Counter(x["status"] for x in results)),
           "reasons": dict(Counter(x.get("reason", "issuer_patch") for x in results)),
           "production_eligible": False, "quarantine_released": False, "financial_validation_complete": False}
    ref = save(f"{root}/manifest.json", doc) if execute else None
    return {"assets": len(groups), "events": len(results), "statistics": doc["statistics"], "reasons": doc["reasons"], "output": ref}


def main():
    import boto3

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bucket", default="alpha-edge-algo")
    p.add_argument("--region", default="eu-west-1")
    p.add_argument("--queue-version", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    print(json.dumps(run(boto3.client("s3", region_name=a.region), a.bucket, a.queue_version,
                         a.run_id, a.workers, a.execute), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
