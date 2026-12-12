"""Extend accepted FX history with verified daily official observations."""

import json

import pandas as pd

from alpha_edge.market import audit_fx_reference_sources_v3 as sources
from alpha_edge.market.build_silver_usd_v3 import POLICY, prepare_rates
from alpha_edge.market.lakehouse_v3.storage import (
    ROOT,
    LakehouseError,
    digest,
    json_bytes,
    parquet_bytes,
    put_immutable,
    put_json,
    read_json,
    verified_bytes,
    verified_frame,
)

SCOPE = f"{ROOT}/silver/daily/v1"
BRONZE_DAILY = f"{ROOT}/bronze/daily/v1"
OFFICIAL = tuple(sorted(set(POLICY["providers"].values())))


def extend(prior, delta, *, currency):
    """Retain prior values where the provider supplies no fresh observation."""
    prior, delta = prior.dropna(), delta.dropna()
    if delta.empty:
        raise LakehouseError(f"No valid official FX observations for {currency}")
    if not prior.index.intersection(delta.index).size:
        raise LakehouseError(f"Official FX delta has no overlap with verified history for {currency}")
    return delta.combine_first(prior).sort_index()


def _run_ids(s3, bucket, provider, end, seed_floor, identity):
    prefix = f"{BRONZE_DAILY}/checkpoints/{provider}/"
    keys = sorted(
        row["Key"]
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
        for row in page.get("Contents", [])
        if row["Key"].endswith(".json") and seed_floor < row["Key"][len(prefix) : -5] <= end
    )
    for key in keys:
        cutoff = key[len(prefix) : -5]
        run_id = f"bronze-daily-{cutoff}"
        checkpoint = read_json(s3, bucket, key)
        if (
            checkpoint.get("schema") != "alpha_edge_bronze_daily_checkpoint_v1"
            or checkpoint.get("source") != provider
            or checkpoint.get("run_id") != run_id
            or checkpoint.get("end_exclusive") != cutoff
            or checkpoint["report"].get("state") != "complete"
            or checkpoint["report"].get("failed")
        ):
            raise LakehouseError(f"Invalid verified FX checkpoint for {provider} at {cutoff}")
        if checkpoint.get("identity") == identity:
            yield run_id, cutoff


def build(s3, bucket, daily, seed_ref):
    seed = json.loads(verified_bytes(s3, bucket, seed_ref))
    if seed.get("schema") != "alpha_edge_fx_reference_audit_v1" or seed.get("production_eligible") is not False:
        raise LakehouseError("Expected a pinned historical FX comparison manifest")
    table = verified_frame(s3, bucket, seed["rates"])
    history = prepare_rates(table)
    end = daily["end_exclusive"]
    cutoff = pd.Timestamp(end)
    plan = read_json(s3, bucket, daily["plan_key"])
    if plan.get("run_id") != daily["run_id"] or plan.get("end_exclusive") != end:
        raise LakehouseError("Daily FX plan does not match cutoff")
    rates = {currency: frame.set_index("date").rate for currency, frame in history.items()}
    if any(values.index.max() >= cutoff for values in rates.values()):
        raise LakehouseError("FX seed contains observations at or after the daily cutoff")

    evidence = {}
    for provider in OFFICIAL:
        currencies = [currency for currency, primary in POLICY["providers"].items() if primary == provider]
        floor = min(rates[currency].index.max().date().isoformat() for currency in currencies)
        identity = plan["sources"][provider]["identity"]
        seen = None
        for run_id, run_end in _run_ids(s3, bucket, provider, end, floor, identity):
            run = sources.read_run(s3, bucket, provider, run_id)
            if run["end_exclusive"] != run_end or run["registry_version"] != identity["fingerprint"]:
                raise LakehouseError(f"Official FX run differs from verified {provider} checkpoint")
            entries = sources.read_official(s3, bucket, provider, run_id)
            for currency in currencies:
                if provider == "ecb":
                    usd, _, usd_ref, _ = entries["USD"]
                    if currency == "EUR":
                        delta, refs = usd, [usd_ref]
                    else:
                        local, _, local_ref, _ = entries[currency]
                        delta, refs = sources.cross_ecb(usd, local), [usd_ref, local_ref]
                else:
                    raw, record, ref, _ = entries[currency]
                    if (record["numerator"], record["denominator"]) != (currency, "USD"):
                        raise LakehouseError(f"Invalid national FX quote direction for {currency}")
                    delta, refs = sources.normalized(raw, currency, "inverse"), [ref]
                delta = delta.dropna()
                if (delta.index >= pd.Timestamp(run_end)).any():
                    raise LakehouseError(f"Future official FX observations for {currency}")
                # Historical seed can already include the entire earlier window.
                if run_end == end or delta.index.max() > rates[currency].index.max():
                    rates[currency] = extend(rates[currency], delta, currency=currency)
                if run_end == end:
                    if (cutoff - delta.index.max()).days > POLICY["max_age_calendar_days"]:
                        raise LakehouseError(f"Stale official FX window for {currency}")
                evidence.setdefault(currency, []).append({"run_id": run_id, "inputs": refs})
            seen = run_end
        if seen != end:
            raise LakehouseError(f"No verified {provider} FX checkpoint for {end}")

    rows = pd.concat(
        [
            values.rename(POLICY["providers"][currency]).rename_axis("date").reset_index().assign(currency=currency)
            for currency, values in rates.items()
        ],
        ignore_index=True,
    )
    prepare_rates(rows)
    payload = parquet_bytes(rows)
    root = f"{SCOPE}/fx/{daily['run_id']}"
    receipt = put_immutable(
        s3,
        bucket,
        f"{root}/rates-{digest(payload)}.parquet",
        payload,
        content_type="application/vnd.apache.parquet",
        scope=SCOPE,
    )
    report = {
        "schema": "alpha_edge_fx_reference_audit_v1",
        "policy": "daily_verified_official_fx_v1",
        "run_id": daily["run_id"],
        "end_exclusive": end,
        "production_eligible": False,
        "observation_time_verified": False,
        "seed": seed_ref,
        "rates": receipt,
        "currencies": {
            currency: {"source_evidence": {POLICY["providers"][currency]: {"runs": runs}}}
            for currency, runs in evidence.items()
        },
    }
    return put_json(s3, bucket, f"{root}/audit-{digest(json_bytes(report))}.json", report)
