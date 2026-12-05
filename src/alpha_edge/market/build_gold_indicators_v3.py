"""Build immutable Gold indicator candidates from the accepted AEA-96 snapshot."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import boto3
import pandas as pd

from alpha_edge.market.audit_gold_returns_v3 import AUDIT_SCOPE, GOLD_SCOPE
from alpha_edge.market.gold_indicator_acceptance_v3 import inspect_asset
from alpha_edge.market.gold_indicators_v3 import INDICATOR_COLUMNS, PREFIX, SCHEMA, build_indicators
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

SCOPE = f"{ROOT}/gold/indicator_candidates/v1"
INDICATOR_AUDIT_SCOPE = f"{ROOT}/gold/indicator_acceptance_audits/v1"
ACCEPTED_GOLD = {
    "key": f"{GOLD_SCOPE}/runs/aea96-gold-full-universe-20261203/manifest.json",
    "sha256": "e49dcc752fe738ebf3d7a8970bcf8204c177f670cc94265757ac7f23b4d71851",
}
ACCEPTED_AUDIT = {
    "key": f"{AUDIT_SCOPE}/runs/aea96-gold-acceptance-20261204/manifest.json",
    "sha256": "13fe4f92ff5b736a90155efdde25cb1c34d04b193d79aafd569fd5005d02147d",
}


def _population(records):
    result = {a["asset_id"]: a for a in records}
    if not result or len(result) != len(records) or any(not isinstance(a, str) or not a for a in result):
        raise ValueError("Invalid asset population")
    return result


def _accepted_assets(s3, bucket, gold_ref, audit_ref):
    gold = json.loads(verified_bytes(s3, bucket, gold_ref))
    audit = json.loads(verified_bytes(s3, bucket, audit_ref))
    if (
        gold.get("schema") != "alpha_edge_gold_returns_v1"
        or audit.get("schema") != "alpha_edge_gold_return_acceptance_v1"
        or audit.get("gold") != gold_ref
        or audit.get("silver") != gold.get("silver")
        or audit.get("state") != "pass"
        or audit.get("full_universe") is not True
        or audit.get("failed_assets") != 0
        or audit.get("failures") != {}
        or audit.get("failed_asset_details") != []
        or any(d.get("production_eligible") is not False for d in (gold, audit))
        or any(d.get("observation_time_verified") is not False for d in (gold, audit))
    ):
        raise ValueError("Expected the full passing AEA-96 acceptance receipt for this Gold manifest")
    assets = _population(gold["assets"])
    reports = _population(audit["assets"])
    if (
        set(assets) != set(gold["selected"])
        or len(gold["selected"]) != len(assets)
        or set(assets) != set(reports)
        or audit.get("asset_count") != len(assets)
        or audit.get("passed_assets") != len(assets)
        or len({a["output"]["key"] for a in assets.values()}) != len(assets)
    ):
        raise ValueError("Accepted Gold asset populations do not reconcile")
    counts = Counter()
    for aid, asset in assets.items():
        report = reports[aid]
        if (
            report.get("failures") != {}
            or report.get("rows") != asset["rows"]
            or report.get("return_counts") != asset["return_counts"]
            or not asset["output"]["key"].startswith(gold_ref["key"].removesuffix("manifest.json") + "objects/")
        ):
            raise ValueError(f"Accepted Gold asset evidence mismatch: {aid}")
        counts.update(asset["return_counts"])
    if audit.get("rows") != sum(a["rows"] for a in assets.values()) or audit.get("return_counts") != dict(counts):
        raise ValueError("Accepted Gold receipt totals do not reconcile")
    return assets


def previous_assets(s3, bucket, ref, gold_ref, audit_ref):
    doc = json.loads(verified_bytes(s3, bucket, ref))
    root = f"{SCOPE}/runs/{check_id(doc['run_id'])}"
    assets = _population(doc["assets"])
    if (
        ref["key"] != f"{root}/manifest.json"
        or doc.get("schema") != SCHEMA
        or doc.get("gold") != gold_ref
        or doc.get("acceptance") != audit_ref
        or doc.get("production_eligible") is not False
        or doc.get("observation_time_verified") is not False
        or doc.get("price_basis") != "causal_eod_total_return_index_100"
        or set(doc["selected"]) != set(assets)
        or len(doc["selected"]) != len(assets)
        or any(not a["output"]["key"].startswith(root + "/objects/") for a in assets.values())
    ):
        raise ValueError("Invalid previous candidate lineage")
    return assets


def accepted_previous(s3, bucket, ref, receipt_ref):
    """Trust only a pinned, independently accepted full-universe indicator baseline."""
    doc = json.loads(verified_bytes(s3, bucket, ref))
    receipt = json.loads(verified_bytes(s3, bucket, receipt_ref))
    assets = _population(doc["assets"])
    reports = _population(receipt["assets"])
    if (
        ref["key"] != f"{SCOPE}/runs/{check_id(doc['run_id'])}/manifest.json"
        or receipt_ref["key"] != f"{INDICATOR_AUDIT_SCOPE}/runs/{check_id(receipt['audit_run'])}/manifest.json"
        or doc.get("schema") != SCHEMA
        or doc.get("price_basis") != "causal_eod_total_return_index_100"
        or receipt.get("schema") != "alpha_edge_gold_indicator_acceptance_v1"
        or any(receipt.get("indicator", {}).get(k) != ref[k] for k in ("key", "sha256"))
        or receipt.get("gold") != doc.get("gold")
        or receipt.get("acceptance") != doc.get("acceptance")
        or receipt.get("state") != "pass"
        or receipt.get("failures") != {}
        or receipt.get("failed_assets") != 0
        or receipt.get("failed_asset_details") != []
        or any(
            d.get("full_universe") is not True
            or d.get("production_eligible") is not False
            or d.get("observation_time_verified") is not False
            for d in (doc, receipt)
        )
        or set(assets) != set(reports)
        or set(assets) != set(doc["selected"])
        or len(doc["selected"]) != len(assets)
        or any(d.get("asset_count") != len(assets) for d in (doc, receipt))
        or receipt.get("passed_assets") != len(assets)
        or receipt.get("rows") != doc.get("rows")
    ):
        raise ValueError("Expected an accepted full-universe indicator baseline")
    gold = _accepted_assets(s3, bucket, doc["gold"], doc["acceptance"])
    fields = (
        "source_rows",
        "rows",
        "excluded_non_session_rows",
        "held_rows",
        "segments",
        "accepted_return_count",
        "indicator_counts",
    )
    if set(gold) != set(assets):
        raise ValueError("Prior Gold and indicator populations differ")
    for aid, asset in assets.items():
        report = reports[aid]
        if (
            report.get("failures") != {}
            or any(report.get(k) != asset.get(k) for k in fields)
            or asset["source"] != gold[aid]["output"]
            or asset["calendar"] != gold[aid]["calendar"]
            or not asset["output"]["key"].startswith(SCOPE + "/runs/")
        ):
            raise ValueError(f"Invalid accepted baseline asset: {aid}")
    return assets


def same_dependencies(old, new):
    return (
        old["source"]["sha256"] == new["output"]["sha256"]
        and old["calendar"] == new["calendar"]
        and old["source_rows"] == new["rows"]
        and old["accepted_return_count"] == new["return_counts"][PREFIX + "total_log_return"]
    )


def run(
    s3,
    bucket,
    run_id,
    only=None,
    workers=4,
    execute=False,
    *,
    gold_ref=None,
    audit_ref=None,
    previous_ref=None,
    replay_receipt=None,
):
    """Default to the approved snapshot; explicit references support pinned replays/tests."""
    check_id(run_id)
    if not 1 <= workers <= 16:
        raise ValueError("workers must be between 1 and 16")
    gold_ref = ACCEPTED_GOLD.copy() if gold_ref is None else gold_ref
    audit_ref = ACCEPTED_AUDIT.copy() if audit_ref is None else audit_ref
    assets = _accepted_assets(s3, bucket, gold_ref, audit_ref)
    if only and (len(only) != len(set(only)) or not set(only) <= set(assets)):
        raise ValueError("Invalid indicator asset selection")
    selected = sorted(only or assets)
    if replay_receipt and not previous_ref:
        raise ValueError("Replay receipt requires previous candidate")
    previous = (
        accepted_previous(s3, bucket, previous_ref, replay_receipt)
        if replay_receipt
        else previous_assets(s3, bucket, previous_ref, gold_ref, audit_ref)
        if previous_ref
        else {}
    )
    if previous_ref and not replay_receipt and not set(selected) <= set(previous):
        raise ValueError("Previous candidate does not cover selected assets")
    root = f"{SCOPE}/runs/{run_id}"
    config = {
        "schema": SCHEMA,
        "run_id": run_id,
        "gold": gold_ref,
        "acceptance": audit_ref,
        "selected": selected,
        "full_universe": len(selected) == len(assets),
        "price_basis": "causal_eod_total_return_index_100",
        "production_eligible": False,
        "observation_time_verified": False,
    }
    if previous_ref:
        config["previous_candidate"] = previous_ref
        config["bollinger_method"] = "centered_window_v2"
    if replay_receipt:
        config["replay_receipt"] = replay_receipt

    def save(key, payload, content_type):
        return put_immutable(s3, bucket, key, payload, content_type=content_type, scope=SCOPE)

    if execute:
        save(f"{root}/config.json", json_bytes(config), "application/json")

    def process(aid):
        asset = assets[aid]
        old = previous.get(aid)
        if replay_receipt and old and same_dependencies(old, asset):
            # The pinned independent receipt certifies the old output; only
            # the accepted source reference changes if the bytes are identical.
            verified_bytes(s3, bucket, old["output"])
            return {
                **old,
                "source": asset["output"],
                "calendar": asset["calendar"],
                "reused": True,
                "reused_segments": old["segments"],
                "rebuilt_segments": 0,
            }
        source = verified_frame(s3, bucket, asset["output"])
        if len(source) != asset["rows"] or not source.asset_id.eq(aid).all():
            raise ValueError(f"Gold identity or row count mismatch: {aid}")
        if previous_ref and not replay_receipt:
            old = previous[aid]
            if (
                old["source"] != asset["output"]
                or old["calendar"] != asset["calendar"]
                or old["source_rows"] != len(source)
            ):
                raise ValueError(f"Previous candidate asset lineage mismatch: {aid}")
            old_frame = verified_frame(s3, bucket, old["output"])
            checked = inspect_asset(source, old_frame)
            checked.update(source_rows=len(source), excluded_non_session_rows=len(source) - checked["rows"])
            fields = (
                "source_rows",
                "rows",
                "excluded_non_session_rows",
                "held_rows",
                "segments",
                "accepted_return_count",
                "indicator_counts",
            )
            if not checked["failures"] and all(checked.get(k) == old.get(k) for k in fields):
                return {**old, "reused": True}
        stats = {}
        if replay_receipt:
            prior_source = verified_frame(s3, bucket, old["source"]) if old else None
            prior_output = verified_frame(s3, bucket, old["output"]) if old else None
            result = build_indicators(source, prior_source=prior_source, prior_output=prior_output, replay_stats=stats)
        else:
            result = build_indicators(source)
        expected = source.loc[source.candidate_expected_session.eq(True)].reset_index(drop=True)
        if len(result) != len(expected) or not result.asset_id.eq(aid).all():
            raise ValueError(f"Indicator identity or expected-session count mismatch: {aid}")
        # Check preservation, not financial arithmetic: AEA-96 already audited it.
        pd.testing.assert_series_equal(result.date, pd.to_datetime(expected.session_date), check_names=False)
        pd.testing.assert_series_equal(
            result.gold_total_log_return_1d, expected[PREFIX + "total_log_return"], check_names=False, check_exact=True
        )
        accepted_count = int(result.gold_total_log_return_1d.count())
        if accepted_count != asset["return_counts"][PREFIX + "total_log_return"]:
            raise ValueError(f"Accepted Gold return coverage mismatch: {aid}")
        report = {
            "asset_id": aid,
            "source": asset["output"],
            "calendar": asset["calendar"],
            "source_rows": len(source),
            "rows": len(result),
            "excluded_non_session_rows": len(source) - len(result),
            "held_rows": int(result.close.isna().sum()),
            "segments": int(result.indicator_segment_start.nunique()),
            "accepted_return_count": accepted_count,
            "indicator_counts": {c: int(result[c].count()) for c in INDICATOR_COLUMNS},
        }
        if previous_ref:
            checked = inspect_asset(source, result)
            if checked["failures"] or checked.get("indicator_counts") != report["indicator_counts"]:
                raise ValueError(f"Corrected indicator verification failed: {aid}: {checked['failures']}")
            report["reused"] = False
        if replay_receipt:
            report.update(stats)
        if execute:
            payload = parquet_bytes(result)
            report["output"] = save(
                f"{root}/objects/{digest(aid.encode())}/{digest(payload)}.parquet",
                payload,
                "application/vnd.apache.parquet",
            )
        return report

    reports = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, report in enumerate(pool.map(process, selected), 1):
            reports.append(report)
            if i % 25 == 0 or i == len(selected):
                print(f"[gold-indicators] {i}/{len(selected)} assets", flush=True)
    totals = Counter()
    for report in reports:
        totals.update(report["indicator_counts"])
    doc = {
        **config,
        "asset_count": len(reports),
        **{
            c: sum(r[c] for r in reports)
            for c in (
                "source_rows",
                "rows",
                "excluded_non_session_rows",
                "held_rows",
                "segments",
                "accepted_return_count",
            )
        },
        "indicator_counts": dict(totals),
        "assets": reports,
    }
    if previous_ref:
        doc["reused_assets"] = sum(r["reused"] for r in reports)
        doc["rebuilt_assets"] = [r["asset_id"] for r in reports if not r["reused"]]
    if replay_receipt:
        doc["removed_assets"] = sorted(set(previous) - set(assets))
        doc["reused_segments"] = sum(r["reused_segments"] for r in reports)
        doc["rebuilt_segments"] = sum(r["rebuilt_segments"] for r in reports)
    if execute:
        doc["manifest"] = save(f"{root}/manifest.json", json_bytes(doc), "application/json")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default="alpha-edge-algo")
    parser.add_argument("--region", default="eu-west-1")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--only", action="append", help="Canonical asset ID; repeat for a pilot")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--execute", action="store_true", help="Write immutable candidate, otherwise read-only")
    parser.add_argument("--previous-run", help="Reuse verified objects from a previous candidate")
    parser.add_argument("--previous-sha256")
    parser.add_argument("--previous-audit-run", help="Accepted indicator baseline receipt; enables snapshot replay")
    parser.add_argument("--previous-audit-sha256")
    parser.add_argument("--gold-run", help="New independently accepted Gold return snapshot")
    parser.add_argument("--gold-sha256")
    parser.add_argument("--gold-audit-run")
    parser.add_argument("--gold-audit-sha256")
    args = parser.parse_args()
    if bool(args.previous_run) != bool(args.previous_sha256):
        parser.error("--previous-run and --previous-sha256 must be supplied together")
    previous_ref = (
        {"key": f"{SCOPE}/runs/{check_id(args.previous_run)}/manifest.json", "sha256": args.previous_sha256}
        if args.previous_run
        else None
    )
    if bool(args.previous_audit_run) != bool(args.previous_audit_sha256):
        parser.error("Previous audit run and checksum must be supplied together")
    replay_receipt = (
        {
            "key": f"{INDICATOR_AUDIT_SCOPE}/runs/{check_id(args.previous_audit_run)}/manifest.json",
            "sha256": args.previous_audit_sha256,
        }
        if args.previous_audit_run
        else None
    )
    gold_args = (args.gold_run, args.gold_sha256, args.gold_audit_run, args.gold_audit_sha256)
    if any(gold_args) and not all(gold_args):
        parser.error("Supply all four new Gold run and acceptance arguments")
    gold_ref = (
        {"key": f"{GOLD_SCOPE}/runs/{check_id(args.gold_run)}/manifest.json", "sha256": args.gold_sha256}
        if args.gold_run
        else None
    )
    audit_ref = (
        {"key": f"{AUDIT_SCOPE}/runs/{check_id(args.gold_audit_run)}/manifest.json", "sha256": args.gold_audit_sha256}
        if args.gold_audit_run
        else None
    )
    doc = run(
        boto3.client("s3", region_name=args.region),
        args.bucket,
        args.run_id,
        args.only,
        args.workers,
        args.execute,
        previous_ref=previous_ref,
        replay_receipt=replay_receipt,
        gold_ref=gold_ref,
        audit_ref=audit_ref,
    )
    print(json.dumps({**doc, "assets": doc["assets"] if len(doc["assets"]) <= 15 else None}, indent=2))


if __name__ == "__main__":
    main()
