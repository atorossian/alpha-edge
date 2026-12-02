"""Compare immutable date-labelled FX sources; no source selection or time certification."""

from __future__ import annotations

import argparse
import csv
import io
import json
from itertools import combinations

import boto3
import numpy as np
import pandas as pd

from alpha_edge.market.economic_series_registry_v3 import NATIONAL_PROVIDERS, records, registry
from alpha_edge.market.eodhd_source_v3 import load_mapping, verify_bundle
from alpha_edge.market.ingest_bronze_full_history import (
    DEFAULT_BUCKET,
    DEFAULT_REGION,
    _completed,
    _root,
    load_universe,
)
from alpha_edge.market.lakehouse_v3.storage import (
    ROOT,
    check_id,
    digest,
    json_bytes,
    parquet_bytes,
    put_immutable,
    read_json,
    verified_bytes,
    verified_frame,
)
from alpha_edge.market.reference_source_v3 import validate_csv
from alpha_edge.market.national_fx_source_v3 import observations, validate_national
from alpha_edge.market.standardize_bronze_v2 import normalize_bronze_fx_quotes

SCOPE = f"{ROOT}/silver/fx_reference_audits/v1"
PROVIDERS = ("fred", "ecb", "yahoo", "eodhd")
PAIRS = {
    "EUR": ("EURUSD=X", "EURUSD.FOREX", "direct"),
    "AUD": ("AUDUSD=X", "AUDUSD.FOREX", "direct"),
    "JPY": ("JPY=X", "USDJPY.FOREX", "inverse"),
    "BRL": ("BRL=X", "USDBRL.FOREX", "inverse"),
    "CNY": ("CNY=X", "USDCNY.FOREX", "inverse"),
    "MXN": ("MXN=X", "USDMXN.FOREX", "inverse"),
}


def raw_series(dates, values):
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce"),
            "value": pd.to_numeric(values, errors="coerce"),
        }
    )
    if frame.date.isna().any():
        raise ValueError("Invalid source date label")
    duplicate = frame.date.duplicated(keep=False)
    valid = np.isfinite(frame.value) & frame.value.gt(0)
    series = frame.loc[~duplicate].set_index("date").value.where(valid.loc[~duplicate].to_numpy())
    return series.sort_index(), {
        "source_rows": len(frame),
        "duplicate_rows": int(duplicate.sum()),
        "invalid_or_missing_rows": int((~valid).sum()),
    }


def normalized(raw, currency, direction):
    """Reuse v2 quote arithmetic, retaining large-move evidence for diagnostics."""
    if raw.empty or not raw.notna().any():
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="date"))
    symbol = currency + "-diagnostic"
    quotes = pd.DataFrame(
        {"provider_symbol": symbol, "session_date": raw.index.strftime("%Y-%m-%d"), "quote_close": raw.to_numpy()}
    )
    _, evidence = normalize_bronze_fx_quotes(quotes, pairs={currency: (symbol, direction)})
    values = evidence.fx_to_usd.where(evidence.fx_validation_status.isin(["accepted", "large_fx_move"]))
    return pd.Series(values.to_numpy(), index=pd.DatetimeIndex(evidence.fx_date, name="date")).sort_index()


def cross_ecb(usd, local):
    """USD per local unit from simultaneous ECB EUR-based observations only."""
    joined = pd.concat([usd.rename("usd"), local.rename("local")], axis=1)
    return joined.usd / joined.local


def return_disagreement(left, right):
    """Compare returns only where both series share the same consecutive observations."""
    a, b = left.dropna().sort_index(), right.dropna().sort_index()
    shared = a.index.intersection(b.index)
    if len(shared) < 2:
        return {"observations": 0}
    previous_a = pd.Series(a.index, index=a.index).shift().reindex(shared)
    previous_b = pd.Series(b.index, index=b.index).shift().reindex(shared)
    gap = pd.Series(shared, index=shared) - previous_a
    valid = previous_a.eq(previous_b) & gap.dt.days.between(1, 4)
    difference = (a.pct_change(fill_method=None) - b.pct_change(fill_method=None)).reindex(shared)
    delta = difference.loc[valid].dropna() * 10_000
    if delta.empty:
        return {"observations": 0}
    absolute = delta.abs()
    return {
        "observations": len(delta),
        "median_abs_bps": float(absolute.median()),
        "p95_abs_bps": float(absolute.quantile(0.95)),
        "max_abs_bps": float(absolute.max()),
        "max_date": str(absolute.idxmax().date()),
    }


def pair_metrics(left, right):
    a, b = left.dropna(), right.dropna()
    if a.empty or b.empty:
        return {"shared": 0, "status": "unavailable"}
    start, end = max(a.index.min(), b.index.min()), min(a.index.max(), b.index.max())
    if start > end:
        return {"shared": 0, "status": "no_overlap"}
    a, b = a.loc[start:end], b.loc[start:end]
    shared = a.index.intersection(b.index)
    result = {
        "shared": len(shared),
        "left_only": len(a.index.difference(b.index)),
        "right_only": len(b.index.difference(a.index)),
        "overlap_start": str(start.date()),
        "overlap_end": str(end.date()),
        "status": "compared" if len(shared) else "no_shared_dates",
    }
    if len(shared):
        signed = (a.loc[shared] / b.loc[shared] - 1) * 100
        absolute = signed.abs()
        result.update(
            median_abs_pct=float(absolute.median()),
            p95_abs_pct=float(absolute.quantile(0.95)),
            max_abs_pct=float(absolute.max()),
            median_signed_pct=float(signed.median()),
            above_1pct=int(absolute.gt(1).sum()),
            above_2pct=int(absolute.gt(2).sum()),
            max_date=str(absolute.idxmax().date()),
            fx_return_disagreement=return_disagreement(left, right),
        )
    return result


def coverage(values):
    observed = values.dropna()
    return {
        "valid_dates": len(observed),
        "first": str(observed.index.min().date()) if len(observed) else None,
        "last": str(observed.index.max().date()) if len(observed) else None,
    }


def read_run(s3, bucket, provider, run_id):
    check_id(run_id)
    config = read_json(s3, bucket, f"{_root(provider)}/runs/{run_id}/run.json")
    expected = "yahoo_finance" if provider == "yahoo" else provider
    if config.get("run_id") != run_id or config.get("provider_parameters", {}).get("provider") != expected:
        raise ValueError(f"Run identity mismatch: {run_id}")
    ids = config["requested_asset_ids"]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Invalid run selection")
    return config


def read_receipt(s3, bucket, run, record):
    receipt = _completed(s3, bucket, run_id=run["run_id"], record=record, verify_hash=False)
    if receipt is None:
        raise ValueError(f"Missing committed source: {run['run_id']} {record['asset_id']}")
    if receipt["end_exclusive"] != run["end_exclusive"]:
        raise ValueError("Receipt end date mismatch")
    return receipt


def lineage(run, record, receipt):
    return {
        "run_id": run["run_id"],
        "source_fingerprint": run["source_fingerprint"],
        "entity_id": record["asset_id"],
        "symbol": receipt["provider_symbol"],
        "data": receipt["data"],
    }


def read_official(s3, bucket, provider, run_id):
    run = read_run(s3, bucket, provider, run_id)
    version = run["registry_version"]
    if run["source_fingerprint"] != version or run["provider_parameters"]["category"] != "fx":
        raise ValueError("Official FX registry mismatch")
    document, _ = registry(s3, bucket, version)
    selected = {r["asset_id"]: r for r in records(document, provider, "fx")}
    result = {}
    for aid in run["requested_asset_ids"]:
        record = {
            **selected[aid],
            "registry_version": version,
            "start_inclusive": run.get("start_inclusive"),
            "end_exclusive": run["end_exclusive"],
        }
        receipt = read_receipt(s3, bucket, run, record)
        payload = verified_bytes(s3, bucket, receipt["data"])
        validator = validate_national if provider in NATIONAL_PROVIDERS else validate_csv
        stats = validator(payload, record, run["end_exclusive"], run.get("start_inclusive"))
        if stats != receipt["validation"]:
            raise ValueError("Official validation mismatch")
        if provider in NATIONAL_PROVIDERS:
            rows = observations(payload, record, run["end_exclusive"], run.get("start_inclusive"))
            raw, _ = raw_series([r[0] for r in rows], [r[1] for r in rows])
        else:
            csv_rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))
            date_col = (
                "TIME_PERIOD"
                if provider == "ecb"
                else ("observation_date" if "observation_date" in csv_rows[0] else "DATE")
            )
            value_col = "OBS_VALUE" if provider == "ecb" else record["series"]
            raw, _ = raw_series([r[date_col] for r in csv_rows], [r[value_col] for r in csv_rows])
        currency = record["currency"]
        if currency in result:
            raise ValueError("Ambiguous official currency series")
        result[currency] = (raw, record, lineage(run, record, receipt), stats)
    return result


def market_selection(s3, bucket, provider, run_id):
    run = read_run(s3, bucket, provider, run_id)
    universe, _ = load_universe(s3, bucket, run["source_fingerprint"])
    selected = [r for r in universe if r["asset_id"] in run["requested_asset_ids"]]
    if len(selected) != len(run["requested_asset_ids"]):
        raise ValueError("Market universe/run mismatch")
    return run, selected


def read_market(s3, bucket, provider, selection, currency):
    run, selected = selection
    yahoo, eodhd, direction = PAIRS[currency]
    # Three-letter Yahoo aliases and their full, explicitly equivalent pairs.
    aliases = {yahoo}
    if direction == "inverse":
        aliases.add("USD" + yahoo)
    matches = [r for r in selected if r["yahoo_ticker"] in aliases]
    if not matches:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="date")), {
            "status": "not_in_pinned_run",
            "run_id": run["run_id"],
            "expected_symbols": sorted(aliases),
        }
    if len(matches) != 1:
        raise ValueError(f"Ambiguous market FX source for {currency}")
    record = matches[0]
    if provider == "eodhd":
        record = load_mapping(s3, bucket, [record], run["provider_parameters"]["mapping_version"])[0]
        allowed = {eodhd}
        if direction == "inverse":
            allowed.add(currency + ".FOREX")
        if record["provider_symbol"] not in allowed:
            raise ValueError(f"Unexpected EODHD quotation for {currency}")
    receipt = read_receipt(s3, bucket, run, record)
    if provider == "yahoo":
        frame = verified_frame(s3, bucket, receipt["data"])
        if (
            not frame.asset_id.eq(record["asset_id"]).all()
            or not frame.provider_symbol.eq(record["yahoo_ticker"]).all()
        ):
            raise ValueError("Yahoo row identity mismatch")
        date_col = "session_date"
    else:
        blob = verified_bytes(s3, bucket, receipt["data"])
        if verify_bundle(blob, record, run["end_exclusive"]) != receipt["validation"]:
            raise ValueError("EODHD validation mismatch")
        frame = pd.DataFrame(json.loads(json.loads(blob)["responses"]["eod"]["raw_json"]))
        date_col = "date"
    if len(frame) != receipt["validation"]["rows"]:
        raise ValueError("Market row count mismatch")
    raw, stats = raw_series(frame[date_col], frame.close)
    if len(raw) and raw.index.max().date().isoformat() >= run["end_exclusive"]:
        raise ValueError("Market observation beyond pinned run")
    return normalized(raw, currency, direction), {"status": "available", **lineage(run, record, receipt), **stats}


def audit(
    s3,
    bucket,
    *,
    fred_run,
    ecb_run,
    yahoo_run,
    aud_yahoo_run,
    eodhd_run,
    run_id,
    execute=False,
    bcb_run=None,
    banxico_run=None,
    mxn_yahoo_run=None,
    mxn_eodhd_run=None,
):
    check_id(run_id)
    fred = read_official(s3, bucket, "fred", fred_run)
    ecb = read_official(s3, bucket, "ecb", ecb_run)
    national = {}
    for provider, currency, source_run in (("bcb", "BRL", bcb_run), ("banxico", "MXN", banxico_run)):
        if source_run:
            data = read_official(s3, bucket, provider, source_run)
            if set(data) != {currency}:
                raise ValueError("National FX run coverage mismatch")
            national[currency] = (provider, data[currency])
    if set(fred) != set(PAIRS) or set(ecb) != ((set(PAIRS) - {"EUR"}) | {"USD"}):
        raise ValueError("Official FX run coverage does not match audit cohort")
    y = market_selection(s3, bucket, "yahoo", yahoo_run)
    aud = market_selection(s3, bucket, "yahoo", aud_yahoo_run)
    e = market_selection(s3, bucket, "eodhd", eodhd_run)
    mxn_y = market_selection(s3, bucket, "yahoo", mxn_yahoo_run) if mxn_yahoo_run else y
    mxn_e = market_selection(s3, bucket, "eodhd", mxn_eodhd_run) if mxn_eodhd_run else e
    report = {
        "schema": "alpha_edge_fx_reference_audit_v1",
        "run_id": run_id,
        "production_eligible": False,
        "observation_time_verified": False,
        "policy": "same_date_diagnostic_not_point_in_time",
        "currencies": {},
    }
    tables = []
    for i, currency in enumerate(PAIRS, 1):
        print(f"[fx-audit] {i}/{len(PAIRS)} {currency}", flush=True)
        fr, fr_record, fr_ref, fr_stats = fred[currency]
        usd, _, usd_ref, usd_stats = ecb["USD"]
        if currency == "EUR":
            ec, ec_refs = usd, [usd_ref]
            ec_stats = [usd_stats]
        else:
            local, _, local_ref, local_stats = ecb[currency]
            ec, ec_refs = cross_ecb(usd, local), [usd_ref, local_ref]
            ec_stats = [usd_stats, local_stats]
        direction = "direct" if fr_record["numerator"] == "USD" else "inverse"
        yahoo_selection = aud if currency == "AUD" else mxn_y if currency == "MXN" else y
        eodhd_selection = mxn_e if currency == "MXN" else e
        y_rate, y_ref = read_market(s3, bucket, "yahoo", yahoo_selection, currency)
        e_rate, e_ref = read_market(s3, bucket, "eodhd", eodhd_selection, currency)
        if y_ref.get("entity_id") and e_ref.get("entity_id") and y_ref["entity_id"] != e_ref["entity_id"]:
            raise ValueError(f"Canonical market FX identity mismatch for {currency}")
        rates = {"fred": normalized(fr, currency, direction), "ecb": ec, "yahoo": y_rate, "eodhd": e_rate}
        source_evidence = {
            "fred": {**fr_ref, **fr_stats},
            "ecb": {"inputs": ec_refs, "statistics": ec_stats},
            "yahoo": y_ref,
            "eodhd": e_ref,
        }
        if currency in national:
            provider, (raw, record, ref, stats) = national[currency]
            if record["numerator"] != currency or record["denominator"] != "USD":
                raise ValueError("National FX quote direction mismatch")
            rates[provider] = normalized(raw, currency, "inverse")
            source_evidence[provider] = {**ref, **stats}
        table = pd.concat(rates, axis=1).sort_index()
        available = [p for p in rates if rates[p].notna().any()]
        common = table.dropna(subset=available)
        pairs = {}
        for left, right in combinations(rates, 2):
            pairs[f"{left}_vs_{right}"] = pair_metrics(rates[left], rates[right])
            if left in available and right in available and len(common):
                pairs[f"{left}_vs_{right}"]["common_sample"] = pair_metrics(common[left], common[right])
        report["currencies"][currency] = {
            "coverage": {p: coverage(values) for p, values in rates.items()},
            "common_observations": len(common),
            "common_providers": available,
            "source_evidence": source_evidence,
            "pairs": pairs,
        }
        tables.append(table.rename_axis("date").reset_index().assign(currency=currency))
    if execute:
        payload = parquet_bytes(pd.concat(tables, ignore_index=True))
        key = f"{SCOPE}/runs/{run_id}/objects/rates-{digest(payload)}.parquet"
        report["rates"] = put_immutable(
            s3, bucket, key, payload, content_type="application/vnd.apache.parquet", scope=SCOPE
        )
        key = f"{SCOPE}/runs/{run_id}/manifest.json"
        report["manifest"] = put_immutable(
            s3, bucket, key, json_bytes(report), content_type="application/json", scope=SCOPE
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--region", default=DEFAULT_REGION)
    for name in ("fred", "ecb", "yahoo", "aud-yahoo", "eodhd"):
        parser.add_argument(f"--{name}-run", required=True)
    parser.add_argument("--bcb-run")
    parser.add_argument("--banxico-run")
    parser.add_argument("--mxn-yahoo-run")
    parser.add_argument("--mxn-eodhd-run")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    s3 = boto3.client("s3", region_name=args.region)
    params = vars(args).copy()
    params.pop("region")
    report = audit(s3, **params)
    coverage_rows, comparison_rows = [], []
    for currency, result in report["currencies"].items():
        coverage_rows.append(
            {
                "currency": currency,
                **{p: values["valid_dates"] for p, values in result["coverage"].items()},
                "common_dates": result["common_observations"],
            }
        )
        for pair, metrics in result["pairs"].items():
            comparison_rows.append(
                {
                    "currency": currency,
                    "pair": pair,
                    "shared": metrics["shared"],
                    "median_pct": metrics.get("median_abs_pct"),
                    "p95_pct": metrics.get("p95_abs_pct"),
                    "max_pct": metrics.get("max_abs_pct"),
                    "max_date": metrics.get("max_date"),
                    "above_1pct": metrics.get("above_1pct"),
                    "same_sample_p95_pct": metrics.get("common_sample", {}).get("p95_abs_pct"),
                    "fx_return_p95_bps": metrics.get("fx_return_disagreement", {}).get("p95_abs_bps"),
                    "fx_return_max_bps": metrics.get("fx_return_disagreement", {}).get("max_abs_bps"),
                }
            )
    print("\n=== FX COVERAGE ===")
    print(pd.DataFrame(coverage_rows).to_string(index=False))
    print("\n=== MATCHED-DATE COMPARISONS (USD PER LOCAL UNIT) ===")
    print(pd.DataFrame(comparison_rows).round(6).to_string(index=False))
    print("\n" + json.dumps({k: v for k, v in report.items() if k != "currencies"}, indent=2))


if __name__ == "__main__":
    main()
