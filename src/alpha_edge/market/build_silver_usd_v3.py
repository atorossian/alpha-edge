"""Build non-production USD valuation candidates from pinned AEA94 and official FX evidence."""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor

import boto3
import numpy as np
import pandas as pd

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

SCOPE = f"{ROOT}/silver/usd_candidates/v1"
POLICY_V1 = {
    "version": "official-reference-usd-v1",
    "providers": {"EUR": "ecb", "AUD": "ecb", "JPY": "ecb", "CNY": "ecb", "BRL": "bcb", "MXN": "banxico"},
    "usd": "identity",
    "max_age_calendar_days": 4,
    "assumed_available_at": "observation_date_plus_one_day_06_utc",
    "common_cutoff": "session_date_plus_one_day_06_utc",
    "market_close_cutoff": "pinned_scheduled_market_close_utc",
    "missing_reference": "bounded_previous_observation_same_provider_only",
    "timing_verified": False,
    "historical_vintage_verified": False,
}
POLICY = {
    **POLICY_V1,
    "version": "official-reference-usd-v2",
    "market_close_cutoff": "pinned_scheduled_market_close_utc_or_crypto_daily_utc_boundary",
    "crypto_boundary": "expected_CRYPTO_24_7_Yahoo_USD_1d_bar_UTC_midnight_label_plus_one_day",
}
PRICE_COLS = (
    "candidate_open",
    "candidate_high",
    "candidate_low",
    "candidate_close",
)
RETURN_COLS = ("candidate_total_return", "candidate_price_return", "candidate_reference_return")
FX_SYMBOL = re.compile(
    r"(?:[A-Z]{3}(?:[A-Z]{3})?=X|(?:USD-(?:EUR|AUD|JPY|CNY|BRL|MXN)|(?:EUR|AUD|JPY|CNY|BRL|MXN)-USD))$"
)


def dates(values):
    parsed = pd.to_datetime(values, errors="raise")
    if parsed.isna().any() or parsed.dt.tz is not None or not parsed.eq(parsed.dt.normalize()).all():
        raise ValueError("Expected unique unzoned session date labels")
    return parsed


def prepare_rates(frame):
    """Only the explicitly selected official provider can supply a currency."""
    frame = frame.copy()
    frame["date"] = dates(frame["date"])
    if frame.duplicated(["currency", "date"]).any():
        raise ValueError("Duplicate official FX date")
    out = {}
    for currency, provider in POLICY["providers"].items():
        selected = frame.loc[frame.currency.eq(currency), ["date", provider]].copy()
        selected = selected.dropna(subset=[provider]).sort_values("date")
        selected["rate"] = pd.to_numeric(selected[provider], errors="raise")
        if selected.empty or not (np.isfinite(selected.rate) & selected.rate.gt(0)).all():
            raise ValueError(f"Invalid or missing primary reference series: {currency}")
        selected["available"] = selected.date.dt.tz_localize("UTC") + pd.Timedelta(days=1, hours=6)
        out[currency] = selected[["date", "available", "rate"]]
    return out


def align_rates(session_dates, cutoff, currency, rates):
    """As-of join on the explicit assumed availability, never on a future date."""
    result = pd.DataFrame(index=session_dates.index)
    result["rate"] = np.nan
    result["observation_date"] = pd.NaT
    result["assumed_available_at"] = pd.Series(pd.NaT, index=result.index, dtype="datetime64[ns, UTC]")
    result["age_days"] = np.nan
    result["status"] = "missing_cutoff"
    valid = cutoff.notna()
    if currency == "USD":
        result.loc[valid, "rate"] = 1.0
        result.loc[valid, "status"] = "usd_identity"
        return result
    if currency not in rates:
        result.loc[valid, "status"] = "unsupported_currency"
        return result
    left = pd.DataFrame({"cutoff": cutoff[valid], "session": session_dates[valid], "row": session_dates[valid].index})
    matched = pd.merge_asof(
        left.sort_values("cutoff"), rates[currency], left_on="cutoff", right_on="available"
    ).set_index("row")
    age = (matched.session - matched.date).dt.days
    accepted = age.between(0, POLICY["max_age_calendar_days"])
    result.loc[matched.index, "observation_date"] = matched.date
    result.loc[matched.index, "assumed_available_at"] = matched.available
    result.loc[matched.index, "age_days"] = age
    result.loc[matched.index, "status"] = np.select(
        [matched.date.isna(), age.lt(0), ~accepted, age.eq(0)],
        ["before_reference_coverage", "future_observation_blocked", "stale_reference", "same_date_reference"],
        default="prior_reference",
    )
    result.loc[matched.index, "rate"] = matched.rate.where(accepted)
    return result


def crypto_daily_close(out, calendar, day, cal_day, close, *, asset_id):
    """Derive a valuation boundary, not a verified bar publication timestamp.

    The pinned calendar must identify a 24/7 cryptocurrency and both source
    artifacts must preserve an explicitly offset-aware UTC-midnight daily label.
    An unexpected label retains the missing cutoff instead of guessing.
    """
    if not asset_id.startswith("CRYPTO:"):
        return close
    cal_col = "effective_calendar_id" if "effective_calendar_id" in calendar else "calendar_id"
    required = {"source_timestamp", "provider", "interval", "currency_original"}
    if cal_col not in calendar or not required <= set(calendar) or not required <= set(out):
        raise ValueError(f"Missing crypto session evidence: {asset_id}")
    pinned = calendar.set_index(cal_day).reindex(day).reset_index(drop=True)
    midnight = day.dt.tz_localize("UTC")

    def utc_label(frame):
        raw = frame.source_timestamp.astype("string")
        explicit_utc = raw.str.endswith(("+00:00", "Z"), na=False)
        parsed = pd.to_datetime(raw.where(explicit_utc), utc=True, errors="coerce", format="mixed")
        return explicit_utc & parsed.eq(midnight)

    supported = (
        pinned[cal_col].eq("CRYPTO_24_7")
        & out.candidate_expected_session.eq(True)
        & out.candidate_origin.eq("bronze")
        & out.provider.eq("yahoo_finance")
        & pinned.provider.eq("yahoo_finance")
        & out.interval.eq("1d")
        & pinned.interval.eq("1d")
        & out.currency_original.eq("USD")
        & pinned.currency_original.eq("USD")
        & utc_label(out)
        & utc_label(pinned)
    )
    return close.mask(close.isna() & supported.fillna(False), midnight + pd.Timedelta(days=1))


def convert(frame, calendar, rates, *, asset_id):
    """Append valuation fields; the original local candidate is never edited."""
    if "session_date" not in frame.columns:
        frame = frame.reset_index()
    out = frame.copy().reset_index(drop=True)
    if out.empty or not out.asset_id.eq(asset_id).all() or not out.production_eligible.eq(False).all():
        raise ValueError(f"Unexpected source identity/eligibility: {asset_id}")
    if not calendar.asset_id.eq(asset_id).all():
        raise ValueError(f"Wrong calendar identity: {asset_id}")
    day = dates(out.session_date)
    if day.duplicated().any() or not day.is_monotonic_increasing:
        raise ValueError("Candidate dates must be unique and sorted")
    cal_day = dates(calendar.session_date)
    if cal_day.duplicated().any():
        raise ValueError("Duplicate calendar date")
    scheduled = pd.to_datetime(calendar.scheduled_market_close_utc, utc=True, errors="raise")
    close = day.map(pd.Series(scheduled.array, index=cal_day))
    close = crypto_daily_close(out, calendar, day, cal_day, close, asset_id=asset_id)
    common = day.dt.tz_localize("UTC") + pd.Timedelta(days=1, hours=6)
    # Never label currency pairs themselves as translated securities.
    fx_asset = out.provider_symbol.map(lambda s: bool(FX_SYMBOL.fullmatch(str(s))))
    units = out.currency_original.map(lambda c: {"GBp": "GBP", "GBX": "GBP"}.get(c, c))
    multiplier = out.currency_original.map(lambda c: 0.01 if c in {"GBp", "GBX"} else 1.0)
    multiplier = multiplier.where(units.isin(["USD", *rates]))
    expected = out.candidate_expected_session.eq(True)
    calendar_eligible = day.map(pd.Series(calendar.ohlc_eligible.array, index=cal_day)).eq(True)
    manual = out.candidate_origin.eq("manual_observation")
    eligible = expected & (calendar_eligible | manual) & out.historical_quarantine.eq(False) & ~fx_asset
    # Candidate prices must be internally consistent, including original AEA94 holds.
    prices = out[list(PRICE_COLS[:4])].apply(pd.to_numeric, errors="coerce")
    eligible &= np.isfinite(prices).all(axis=1) & prices.gt(0).all(axis=1)
    eligible &= prices.candidate_high.ge(prices[["candidate_open", "candidate_close"]].max(axis=1))
    eligible &= prices.candidate_low.le(prices[["candidate_open", "candidate_close"]].min(axis=1))
    out["usd_currency"] = units
    out["usd_quote_unit_multiplier"] = multiplier
    out["usd_fx_provider"] = units.map({**POLICY["providers"], "USD": "identity"})
    out["usd_observation_time_verified"] = False
    for mode, cutoff in (("eod", common), ("close", close)):
        prefix = f"usd_{mode}_"
        out[prefix + "valuation_at"] = cutoff
        parts = []
        for currency in units.dropna().unique():
            mask = units.eq(currency)
            parts.append(align_rates(day[mask], cutoff[mask], currency, rates))
        # Null currency is explicitly unsupported rather than being USD by default.
        if units.isna().any():
            mask = units.isna()
            parts.append(align_rates(day[mask], cutoff[mask], "", rates))
        aligned = pd.concat(parts).reindex(out.index)
        aligned.loc[fx_asset, "status"] = "fx_instrument_excluded"
        aligned.loc[fx_asset, "rate"] = np.nan
        for column in aligned:
            out[prefix + "fx_" + column] = aligned[column]
        factor = (aligned.rate * multiplier).where(eligible)
        for column in PRICE_COLS:
            value = pd.to_numeric(out[column], errors="coerce")
            out[prefix + column.removeprefix("candidate_")] = (value * factor).where(np.isfinite(value) & value.gt(0))
        trade = out.index[expected]
        trade_factor = factor.loc[trade]
        # No holiday bridging of security returns, no currency/quote-unit change.
        same_unit = out.currency_original.loc[trade].eq(out.currency_original.loc[trade].shift())
        ratio = (trade_factor / trade_factor.shift()).where(same_unit)
        held = pd.Series(False, index=out.index)
        for flag in (
            "candidate_residual_boundary_review",
            "candidate_residual_cash_review",
            "candidate_return_review_required",
        ):
            if flag in out:
                held |= out[flag].eq(True)
        for column in RETURN_COLS:
            local = pd.to_numeric(out.loc[trade, column], errors="coerce")
            value = (1 + local) * ratio - 1
            out[prefix + column.removeprefix("candidate_")] = value.where(
                np.isfinite(local) & local.gt(-1) & np.isfinite(value) & value.gt(-1) & ~held.loc[trade]
            )
        # A missing USD return terminates the adjusted-price chain, even if the
        # underlying local chain is uninterrupted. Anchor each segment in USD.
        returns = out.loc[trade, prefix + "total_return"]
        usd_close = out.loc[trade, prefix + "close"]
        segments = returns.isna().cumsum()
        out[prefix + "segment_id"] = pd.Series(pd.NA, index=out.index, dtype="string")
        out[prefix + "segment_adjusted_close"] = np.nan
        out[prefix + "adjusted_close"] = np.nan
        for _, group in usd_close.dropna().groupby(segments):
            ix = group.index
            chain = (1 + returns.loc[ix].iloc[1:]).cumprod()
            values = np.r_[1.0, chain.to_numpy()]
            values = values / values[-1] * group.iloc[-1]
            if not (np.isfinite(values) & (values > 0)).all():
                raise ValueError(f"Invalid USD adjusted chain: {asset_id}")
            out.loc[ix, prefix + "segment_id"] = str(day.iloc[ix[-1]].date())
            out.loc[ix, prefix + "segment_adjusted_close"] = values
            if ix[-1] == trade[-1]:
                out.loc[ix, prefix + "adjusted_close"] = values
    return out


def run(s3, bucket, plan_ref, fx_ref, run_id, only, workers, execute, reuse_ref=None):
    check_id(run_id)
    if not 1 <= workers <= 16:
        raise ValueError("workers must be between 1 and 16")
    plan = json.loads(verified_bytes(s3, bucket, plan_ref))
    audit = json.loads(verified_bytes(s3, bucket, fx_ref))
    if audit.get("schema") != "alpha_edge_fx_reference_audit_v1" or audit.get("production_eligible") is not False:
        raise ValueError("Expected non-production FX comparison manifest")
    for currency, provider in POLICY["providers"].items():
        if not audit["currencies"][currency]["source_evidence"].get(provider):
            raise ValueError(f"Missing source evidence: {currency}/{provider}")
    rates = prepare_rates(verified_frame(s3, bucket, audit["rates"]))
    assets = plan["assets"]
    ids = {a["asset_id"] for a in assets}
    if len(ids) != len(assets) or (only and not set(only) <= ids):
        raise ValueError("Duplicate or unknown asset in conversion selection")
    selected = [a for a in assets if not only or a["asset_id"] in only]
    root = f"{SCOPE}/runs/{run_id}"
    config = {"plan": plan_ref, "fx": fx_ref, "policy": POLICY, "selected": sorted(a["asset_id"] for a in selected)}
    reused = {}
    entries = {}
    if reuse_ref:
        if only:
            raise ValueError("Full-universe reuse cannot be combined with --only")
        base = json.loads(verified_bytes(s3, bucket, reuse_ref))
        if (
            base.get("schema") != "alpha_edge_silver_usd_candidate_v1"
            or base.get("policy") != POLICY_V1
            or base.get("plan") != plan_ref
            or base.get("fx") != fx_ref
            or base.get("rates") != audit["rates"]
            or base.get("production_eligible") is not False
            or base.get("observation_time_verified") is not False
            or set(base.get("selected", [])) != ids
        ):
            raise ValueError("Reuse requires the exact pinned full-universe v1 candidate")
        entries = {a["asset_id"]: a for a in base["assets"]}
        if set(entries) != ids or len(entries) != len(base["assets"]):
            raise ValueError("Reuse population mismatch")
        for a in selected:
            aid = a["asset_id"]
            prior = entries[aid]
            ref = prior["output"]
            if (
                prior["source"] != a["output"]
                or prior["calendar"] != a["calendar"]
                or prior["rows"] != a["candidate_rows"]
                or not re.fullmatch(r"[0-9a-f]{64}", ref["sha256"])
                or ref["key"]
                != f"{SCOPE}/runs/{check_id(base['run_id'])}/objects/{digest(aid.encode())}/{ref['sha256']}.parquet"
            ):
                raise ValueError(f"Reuse input/output identity mismatch: {aid}")
            if not aid.startswith("CRYPTO:"):
                reused[aid] = prior
        config["reuse_unchanged_from"] = reuse_ref

    def save(key, payload, content_type):
        return put_immutable(s3, bucket, key, payload, content_type=content_type, scope=SCOPE)

    if execute:
        save(f"{root}/config.json", json_bytes(config), "application/json")

    def process(a):
        aid = a["asset_id"]
        if aid in reused:
            return reused[aid]
        frame = verified_frame(s3, bucket, a["output"])
        if len(frame) != a["candidate_rows"]:
            raise ValueError(f"Candidate row count mismatch: {aid}")
        result = convert(frame, verified_frame(s3, bucket, a["calendar"]), rates, asset_id=aid)
        summary = {
            "asset_id": aid,
            "source": a["output"],
            "calendar": a["calendar"],
            "rows": len(result),
            "currencies": sorted(result.usd_currency.dropna().unique().tolist()),
        }
        for mode in ("eod", "close"):
            prefix = f"usd_{mode}_"
            summary[mode] = {
                "total_returns": int(result[prefix + "total_return"].notna().sum()),
                "prices": int(result[prefix + "close"].notna().sum()),
                "fx_status": result[prefix + "fx_status"].value_counts().to_dict(),
            }
        if aid in entries and summary["eod"] != entries[aid]["eod"]:
            raise ValueError(f"Crypto change unexpectedly changed common EOD coverage: {aid}")
        if execute:
            payload = parquet_bytes(result)
            summary["output"] = save(
                f"{root}/objects/{digest(aid.encode())}/{digest(payload)}.parquet",
                payload,
                "application/vnd.apache.parquet",
            )
        return summary

    reports = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, report in enumerate(pool.map(process, selected), 1):
            reports.append(report)
            if i % 25 == 0 or i == len(selected):
                print(f"[silver-usd] {i}/{len(selected)} assets", flush=True)
    doc = {
        "schema": "alpha_edge_silver_usd_candidate_v1",
        "run_id": run_id,
        **config,
        "rates": audit["rates"],
        "production_eligible": False,
        "observation_time_verified": False,
        "reused_asset_count": len(reused),
        "rebuilt_asset_count": len(selected) - len(reused),
        "assets": reports,
    }
    if execute:
        doc["manifest"] = save(f"{root}/manifest.json", json_bytes(doc), "application/json")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default="alpha-edge-algo")
    parser.add_argument("--region", default="eu-west-1")
    parser.add_argument("--plan-key", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--fx-key", required=True)
    parser.add_argument("--fx-sha256", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--only", action="append")
    parser.add_argument("--reuse-unchanged-key")
    parser.add_argument("--reuse-unchanged-sha256")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if bool(args.reuse_unchanged_key) != bool(args.reuse_unchanged_sha256):
        parser.error("Both reuse manifest key and SHA-256 are required")
    reuse_ref = (
        {"key": args.reuse_unchanged_key, "sha256": args.reuse_unchanged_sha256} if args.reuse_unchanged_key else None
    )
    doc = run(
        boto3.client("s3", region_name=args.region),
        args.bucket,
        {"key": args.plan_key, "sha256": args.plan_sha256},
        {"key": args.fx_key, "sha256": args.fx_sha256},
        args.run_id,
        args.only,
        args.workers,
        args.execute,
        reuse_ref,
    )
    print(
        json.dumps(
            {
                **{k: v for k, v in doc.items() if k != "assets"},
                "asset_count": len(doc["assets"]),
                "eod_total_returns": sum(a["eod"]["total_returns"] for a in doc["assets"]),
                "close_total_returns": sum(a["close"]["total_returns"] for a in doc["assets"]),
                "assets": doc["assets"] if len(doc["assets"]) <= 15 else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
