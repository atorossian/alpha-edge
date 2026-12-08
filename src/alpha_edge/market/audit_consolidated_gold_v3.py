"""Read back the pinned AEA-98 candidate and independently reconcile its evidence."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from alpha_edge.market.consolidate_gold_recovery_v3 import run as reconstruct
from alpha_edge.market.gold_indicator_acceptance_v3 import inspect_asset
from alpha_edge.market.lakehouse_v3.storage import (
    ROOT, check_id, json_bytes, put_immutable, verified_bytes, verified_frame,
)

CANDIDATE = {
    "key": f"{ROOT}/gold/consolidated_candidates/v1/runs/aea98-gold-consolidated-20261208/manifest.json",
    "sha256": "3ee40c762fe92f16030f8fbfc16e1d82fd9d7531d4f7a324ff652e8f25f8586f",
}
SCOPE = f"{ROOT}/gold/consolidated_acceptance_audits/v1"
EXPECTED = {
    "source_rows": 12879358, "indicator_rows": 12866174,
    "available_usd_total_returns": 11429595,
    "additional_usd_total_returns": 3870974,
    "populated_indicator_rows": 11437640,
    "historical_quarantine_rows": 1379511,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_rows(rows):
    result = {row["asset_id"]: row for row in rows}
    require(len(result) == len(rows), "Duplicate asset references")
    return result


def sequence(frame, column):
    dates = pd.to_datetime(frame[column])
    require(dates.notna().all() and dates.is_unique and dates.is_monotonic_increasing,
            f"Invalid session sequence: {column}")
    return dates.reset_index(drop=True)


def check_segments(frame, column):
    # A segment identifier must not recur after a different segment or a hold.
    values = frame[column]
    starts = values.notna() & (values.shift().isna() | values.ne(values.shift()))
    require(values.loc[starts].is_unique, f"Noncontiguous segment: {column}")


def run(s3, bucket, run_id, workers=4, execute=False):
    check_id(run_id)
    require(1 <= workers <= 16, "Invalid worker count")

    def read(ref):
        return json.loads(verified_bytes(s3, bucket, ref))

    saved = read(CANDIDATE)
    require(saved["run_id"] == "aea98-gold-consolidated-20261208", "Wrong candidate")
    require(saved["state"] == "candidate_audit_pass", "Candidate not accepted")
    require(saved["production_eligible"] is False and saved["observation_time_verified"] is False,
            "Release restrictions changed")
    require(saved["totals"] == EXPECTED, "Unexpected totals")
    require((saved["asset_count"], saved["recovered_assets"], saved["baseline_assets"],
             saved["recovered_prefix_rows"]) == (2028, 894, 1134, 3885810), "Population mismatch")
    # Replay existing financial and numerical acceptance checks without writing.
    replay = reconstruct(s3, bucket, saved["run_id"], workers, execute=False)
    require(saved == replay, "Persisted candidate differs from reconstructed evidence")
    assets = unique_rows(saved["assets"])
    old_gold = unique_rows(read(saved["baseline"]["gold"])["assets"])
    old_features = unique_rows(read(saved["baseline"]["indicator"])["assets"])
    require(len(assets) == 2028 and set(assets) == set(old_gold) == set(old_features),
            "Baseline population mismatch")

    def audit(aid):
        row = assets[aid]
        gold = verified_frame(s3, bucket, row["outputs"]["gold"]).reset_index(drop=True)
        features = verified_frame(s3, bucket, row["outputs"]["indicator"]).reset_index(drop=True)
        dates = sequence(gold, "session_date")
        expected = gold.candidate_expected_session.eq(True)
        require(sequence(features, "date").equals(dates.loc[expected].reset_index(drop=True)),
                f"Indicator session mismatch: {aid}")
        held = gold.historical_quarantine.eq(True)
        for col in gold:
            if col.startswith("gold_") and col.endswith("_return"):
                require(gold.loc[held, col].isna().all(), f"Quarantined return: {aid}/{col}")
        held_features = held.loc[expected].reset_index(drop=True)
        require(features.loc[held_features, ["open", "high", "low", "close",
                "ret_log_1d", "indicator_segment_start"]].isna().all().all(),
                f"Quarantined indicator: {aid}")
        check_segments(features, "indicator_segment_start")
        require(int((held & expected).sum()) == row["historical_quarantine_rows"],
                f"Quarantine count mismatch: {aid}")
        require(gold.production_eligible.eq(False).all() and
                features.production_eligible.eq(False).all() and
                features.observation_time_verified.eq(False).all() and
                features.available_at_utc.isna().all(), f"Release flags: {aid}")
        changed = 0
        if row["recovery_receipt"] is not None:
            old = verified_frame(s3, bucket, old_gold[aid]["output"]).reset_index(drop=True)
            prior = verified_frame(s3, bucket, old_features[aid]["output"]).reset_index(drop=True)
            require(sequence(old, "session_date").equals(dates), f"Gold dates changed: {aid}")
            require(sequence(prior, "date").equals(sequence(features, "date")),
                    f"Indicator dates changed: {aid}")
            require(not inspect_asset(old, prior)["failures"], f"Baseline indicator audit: {aid}")
            require(not inspect_asset(gold, features)["failures"], f"Recovered indicator audit: {aid}")
            original = old.historical_quarantine.eq(True)
            require(not (held & ~original).any(), f"New historical quarantine: {aid}")
            for col in old:
                if col.startswith("gold_") and col.endswith("_return"):
                    known = old[col].notna()
                    import numpy as np
                    require(np.isclose(old.loc[known, col], gold.loc[known, col],
                                       rtol=1e-7, atol=1e-9).all(), f"Accepted return changed: {aid}/{col}")
            # Record changed indicator rows, including legitimate segment re-anchoring.
            common = prior.columns.intersection(features.columns)
            same = prior[common].eq(features[common]) | (prior[common].isna() & features[common].isna())
            changed = int((~same.fillna(False).all(axis=1)).sum())
        return {"asset_id": aid, "state": "pass", "historical_quarantine_rows": int((held & expected).sum()),
                "changed_indicator_rows": changed, "outputs": row["outputs"], "calendar": row["calendar"]}

    reports = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, report in enumerate(pool.map(audit, sorted(assets)), 1):
            reports.append(report)
            if i % 25 == 0 or i == len(assets):
                print(f"[independent Gold acceptance] {i}/{len(assets)} assets", flush=True)
    require(sum(r["historical_quarantine_rows"] for r in reports) == 1379511, "Quarantine total")
    result = {"schema": "alpha_edge_aea98_consolidated_acceptance_v1", "run_id": run_id,
              "state": "acceptance_pass", "candidate": CANDIDATE, "asset_count": len(reports),
              "production_eligible": False, "observation_time_verified": False,
              "totals": EXPECTED, "assets": reports}
    if execute:
        result["receipt"] = put_immutable(s3, bucket, f"{SCOPE}/runs/{run_id}/manifest.json",
                                         json_bytes(result), content_type="application/json", scope=SCOPE)
    return result


def main():
    import boto3
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default="alpha-edge-algo")
    parser.add_argument("--region", default="eu-west-1")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    result = run(boto3.client("s3", region_name=args.region), args.bucket,
                 args.run_id, args.workers, args.execute)
    print(json.dumps({k: v for k, v in result.items() if k != "assets"}, indent=2))


if __name__ == "__main__":
    main()
