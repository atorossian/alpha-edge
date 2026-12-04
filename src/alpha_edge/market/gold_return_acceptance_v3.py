"""Independent, read-only financial checks for the persisted Gold contract."""

from __future__ import annotations

import numpy as np
import pandas as pd


def inspect_asset(source: pd.DataFrame, gold: pd.DataFrame, calendar: pd.DataFrame) -> dict:
    """Check persisted evidence using direct endpoint arithmetic, not the builder."""
    source = source.reset_index(drop=True)
    gold = gold.reset_index(drop=True)
    failures = {}

    def record(name, mask):
        count = int(mask.sum())
        if count:
            failures[name] = count

    def equal(name, actual, expected):
        record(name, ~np.isclose(actual, expected, rtol=1e-7, atol=1e-9, equal_nan=True))

    try:
        pd.testing.assert_frame_equal(gold[source.columns], source, check_exact=True)
    except (AssertionError, KeyError):
        return {"rows": len(gold), "failures": {"silver_evidence_changed": 1}}
    days = pd.to_datetime(source.session_date)
    if days.isna().any() or days.duplicated().any() or not days.is_monotonic_increasing:
        return {"rows": len(gold), "failures": {"invalid_session_sequence": 1}}
    expected = source.candidate_expected_session.eq(True)
    cal = calendar.copy()
    cal.index = pd.to_datetime(cal.session_date)
    if not cal.index.is_unique or not cal.asset_id.eq(source.asset_id.iloc[0]).all():
        return {"rows": len(gold), "failures": {"invalid_calendar_identity": 1}}
    manual = source.candidate_origin.eq("manual_observation")
    pinned_expected = days.map(cal.is_expected_session).eq(True) | manual
    record("calendar_expected_session_mismatch", expected.ne(pinned_expected))
    trade = source.loc[expected]
    published = gold.loc[expected]
    record("production_eligibility", ~gold.production_eligible.eq(False))
    price = trade.candidate_close
    prev = price.shift()
    # An independently pinned calendar flags absent immediately preceding sessions.
    # A separately evidenced manual predecessor may repair that absence; report it
    # separately rather than treating an unverified calendar gap as accepted.
    gap = days.loc[expected].map(cal.previous_expected_session_missing).eq(True)
    prior_manual = manual.loc[expected].shift(fill_value=False)
    unfilled_gap = gap & ~prior_manual
    ohlc = trade[["candidate_open", "candidate_high", "candidate_low", "candidate_close"]]
    valid = np.isfinite(ohlc).all(axis=1) & ohlc.gt(0).all(axis=1) & trade.historical_quarantine.eq(False)
    valid &= ohlc.candidate_high.ge(ohlc[["candidate_open", "candidate_close"]].max(axis=1))
    valid &= ohlc.candidate_low.le(ohlc[["candidate_open", "candidate_close"]].min(axis=1))
    hold = pd.Series(False, index=trade.index)
    for flag in (
        "candidate_residual_boundary_review",
        "candidate_residual_cash_review",
        "candidate_return_review_required",
    ):
        if flag in trade:
            hold |= trade[flag].eq(True)
    pair = valid & valid.shift(fill_value=False) & ~hold & ~unfilled_gap
    pair &= trade.currency_original.notna() & trade.currency_original.eq(trade.currency_original.shift())
    # Independently express returns as terminal wealth divided by initial wealth.
    wealth = {
        "price": price,
        "total": price * trade.candidate_share_multiplier + trade.candidate_cash + trade.candidate_spin_actual,
    }
    counts = {}
    for mode in ("local", "usd_eod", "usd_close"):
        prefix = f"gold_{mode}_"
        if mode == "local":
            factor = pd.Series(1.0, index=trade.index)
            upstream = "candidate_"
        else:
            upstream = mode + "_"
            factor = trade[upstream + "fx_rate"] * trade.usd_quote_unit_multiplier
        fx_ok = np.isfinite(factor) & factor.gt(0)
        for kind, terminal in wealth.items():
            key = prefix + kind + "_return"
            log_key = prefix + kind + "_log_return"
            observed = published[key]
            actual = terminal * factor / (prev * factor.shift()) - 1
            allowed = pair & fx_ok & fx_ok.shift(fill_value=False)
            if kind == "total":
                allowed &= trade.candidate_share_multiplier.gt(0)
            allowed &= trade[upstream + kind + "_return"].notna()
            allowed &= trade["candidate_" + kind + "_return"].notna()
            allowed &= np.isfinite(actual) & actual.gt(-1)
            record(key + "_availability", observed.notna().ne(allowed))
            equal(key + "_arithmetic", observed, actual.where(allowed))
            equal(log_key + "_arithmetic", published[log_key], np.log1p(observed))
            record(key + "_non_session", gold.loc[~expected, key].notna())
            record(log_key + "_non_session", gold.loc[~expected, log_key].notna())
            counts[key] = int(gold[key].count())
            counts[log_key] = int(gold[log_key].count())
            if mode != "local":
                # USD upstream values already include all FX and action holds.
                equal(key + "_silver_fidelity", observed, trade[upstream + kind + "_return"])
                record(key + "_review_flag", published[prefix + kind + "_review"].ne(observed.abs().gt(0.5)))
        if mode == "local":
            continue
        # Compare adjusted OHLC to the Silver quote and adjusted close, and
        # independently check adjacent prices in each adjusted segment.
        quote = trade[upstream + "close"]
        if upstream + "fx_assumed_available_at" in trade:
            available_at = pd.to_datetime(trade[upstream + "fx_assumed_available_at"], utc=True)
            valuation_at = pd.to_datetime(trade[upstream + "valuation_at"], utc=True)
            record(prefix + "future_fx", fx_ok & available_at.notna() & available_at.gt(valuation_at))
        for col in ("open", "high", "low", "close"):
            value = trade[upstream + col]
            equal(prefix + "fx_translation_" + col, value, (trade["candidate_" + col] * factor).where(value.notna()))
        for variant in ("split_consistent", "segment_adjusted", "adjusted"):
            for col in ("open", "high", "low", "close"):
                name = prefix + variant + "_" + col
                expected_price = trade[upstream + col]
                if variant != "split_consistent":
                    expected_price = expected_price / quote * trade[upstream + variant + "_close"]
                equal(name, published[name], expected_price.where(valid & fx_ok))
                record(name + "_non_session", gold.loc[~expected, name].notna())
        segment = published[prefix + "segment_id"]
        segment_close = published[prefix + "segment_adjusted_close"]
        adjacent = segment.notna() & segment.eq(segment.shift()) & segment_close.notna() & segment_close.shift().notna()
        equal(
            prefix + "segment_chain",
            (segment_close / segment_close.shift() - 1).where(adjacent),
            published[prefix + "total_return"].where(adjacent),
        )
        record(prefix + "return_without_segment", published[prefix + "total_return"].notna() & ~adjacent)
    return {
        "rows": len(gold),
        "return_counts": counts,
        "failures": failures,
        "manual_gap_boundaries": int((gap & prior_manual).sum()),
    }
