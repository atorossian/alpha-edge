"""Deterministic Gold return candidate arithmetic from pinned Silver USD evidence."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_edge.market.data_lake_v2 import QualityPolicy, calculate_returns

SCHEMA = "alpha_edge_gold_returns_v1"
OHLC = ("open", "high", "low", "close")
HOLDS = (
    "candidate_residual_boundary_review",
    "candidate_residual_cash_review",
    "candidate_return_review_required",
)


def _checked_return(reference, supplied, eligible):
    """An upstream null is a restriction, never a request to reconstruct it."""
    supplied = pd.to_numeric(supplied, errors="raise")
    known = supplied.notna()
    if (known & (~np.isfinite(supplied) | supplied.le(-1))).any():
        raise ValueError("Invalid upstream return domain")
    compare = known & eligible
    if (compare & ~np.isclose(reference, supplied, rtol=1e-7, atol=1e-9)).any():
        raise ValueError("Silver return arithmetic mismatch")
    return reference.where(compare & np.isfinite(reference) & reference.gt(-1))


def build_returns(frame: pd.DataFrame, *, policy: QualityPolicy = QualityPolicy()) -> pd.DataFrame:
    """Append Gold fields; preserve source evidence and all upstream restrictions.

    The expected-session sequence is supplied by Silver, including its missing
    session restrictions. Never use calendar-day adjacency for exchange assets.
    The input is one asset from an immutable Silver USD candidate.
    """
    out = frame.copy().reset_index(drop=True)
    day = pd.to_datetime(out.session_date, errors="raise")
    if day.isna().any() or day.dt.tz is not None or not day.eq(day.dt.normalize()).all():
        raise ValueError("Expected unzoned session date labels")
    if out.empty or out.asset_id.nunique(dropna=False) != 1 or out.asset_id.isna().any():
        raise ValueError("Expected exactly one asset")
    if day.duplicated().any() or not day.is_monotonic_increasing:
        raise ValueError("Expected unique ordered session dates")
    if not out.production_eligible.eq(False).all():
        raise ValueError("Expected candidate-only Silver input")
    expected = out.candidate_expected_session.eq(True)
    trade = out.loc[expected].copy()
    held = pd.Series(False, index=trade.index)
    for flag in HOLDS:
        if flag in trade:
            held |= trade[flag].eq(True)
    valid = trade.historical_quarantine.eq(False)
    prices = trade[[f"candidate_{c}" for c in OHLC]].apply(pd.to_numeric, errors="raise")
    valid &= np.isfinite(prices).all(axis=1) & prices.gt(0).all(axis=1)
    valid &= prices.candidate_high.ge(prices[["candidate_open", "candidate_close"]].max(axis=1))
    valid &= prices.candidate_low.le(prices[["candidate_open", "candidate_close"]].min(axis=1))
    same_unit = trade.currency_original.notna() & trade.currency_original.eq(trade.currency_original.shift())
    pair = valid & valid.shift(fill_value=False) & ~held & same_unit
    # Reuse the v2 price-ratio calculation, then impose the stricter Silver
    # expected-session, action and source masks (v2 alone cannot see gaps).
    base = trade[["asset_id", "session_date"]].assign(
        close_adjusted_usd=prices.candidate_close,
        quality_status=np.where(valid, "accepted", "quarantined"),
    )
    price = calculate_returns(base, policy=policy).ret_simple_close_adjusted_usd.set_axis(trade.index)
    close = prices.candidate_close
    cash = trade.candidate_cash
    shares = trade.candidate_share_multiplier
    spin = trade.candidate_spin_actual
    total = (close * shares + cash + spin) / close.shift() - 1
    local = {
        "price": _checked_return(price, trade.candidate_price_return, pair),
        "total": _checked_return(total, trade.candidate_total_return, pair & shares.gt(0)),
    }
    for kind, values in local.items():
        out[f"gold_local_{kind}_return"] = values
        out[f"gold_local_{kind}_log_return"] = np.log1p(values)

    for mode in ("eod", "close"):
        prefix = f"usd_{mode}_"
        gold = f"gold_usd_{mode}_"
        factor = trade[prefix + "fx_rate"] * trade.usd_quote_unit_multiplier
        valid_fx = np.isfinite(factor) & factor.gt(0)
        ratio = factor / factor.shift()
        eligible = pair & valid_fx & valid_fx.shift(fill_value=False)
        for kind, values in local.items():
            reference = (1 + values) * ratio - 1
            returns = _checked_return(reference, trade[prefix + kind + "_return"], eligible & values.notna())
            out[gold + kind + "_return"] = returns
            out[gold + kind + "_log_return"] = np.log1p(returns)
            out[gold + kind + "_review"] = returns.abs().gt(policy.max_abs_simple_return).reindex(
                out.index, fill_value=False
            )
        # USD OHLC was translated by Silver on the corrected quotation basis.
        # Do not multiply by share distributions or FX a second time.
        usd_close = trade[prefix + "close"].where(valid & valid_fx)
        segment_close = trade[prefix + "segment_adjusted_close"].where(usd_close.notna())
        segment = trade[prefix + "segment_id"]
        ret = out.loc[trade.index, gold + "total_return"]
        same_segment = segment.notna() & segment.eq(segment.shift())
        observed_pair = same_segment & segment_close.notna() & segment_close.shift().notna()
        agrees = np.isclose(segment_close / segment_close.shift() - 1, ret, rtol=1e-7, atol=1e-9)
        if (observed_pair & (ret.isna() | ~agrees)).any():
            raise ValueError("Silver adjusted segment disagrees with Gold total return")
        out[gold + "segment_id"] = segment.where(segment_close.notna())
        for col in OHLC:
            value = trade[prefix + col].where(usd_close.notna())
            out[gold + "split_consistent_" + col] = value
            out[gold + "segment_adjusted_" + col] = value * segment_close / usd_close
            out[gold + "adjusted_" + col] = value * trade[prefix + "adjusted_close"] / usd_close
    return out
