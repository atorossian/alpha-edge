"""Pure, causal Gold indicator methodology on accepted AEA-96 returns."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from alpha_edge.market.indicator_calculations import compute_market_indicators_for_asset

SCHEMA = "alpha_edge_gold_indicators_v1"
PREFIX = "gold_usd_eod_"
OHLC = ("open", "high", "low", "close")
INDICATOR_COLUMNS = (
    *OHLC,
    "volume",
    "ret_log_1d",
    "ret_log_5d",
    "ret_log_20d",
    "ret_log_60d",
    "true_range",
    "atr_14",
    "atr_20",
    "atr_pct_14",
    "atr_pct_20",
    "daily_vol_20",
    "daily_vol_60",
    "annualized_vol_20",
    "annualized_vol_60",
    "sma_20",
    "sma_50",
    "sma_200",
    "dist_sma_20",
    "dist_sma_50",
    "dist_sma_200",
    "rolling_high_20",
    "rolling_high_60",
    "rolling_high_252",
    "rolling_low_20",
    "rolling_low_60",
    "rolling_low_252",
    "drawdown_20",
    "drawdown_60",
    "drawdown_252",
    "rsi_14",
    "bb_mid_20",
    "bb_upper_20",
    "bb_lower_20",
    "bb_width_20",
    "bb_pct_b_20",
    "macd",
    "macd_signal",
    "macd_hist",
    "n_obs_asset",
)


def _stable_bollinger(close):
    """Center each independent 20-session window before variance and %B."""
    c = np.asarray(close, dtype=float)
    out = {
        name: np.full(len(c), np.nan)
        for name in ("bb_mid_20", "bb_upper_20", "bb_lower_20", "bb_width_20", "bb_pct_b_20")
    }
    if len(c) < 20:
        return out
    windows = sliding_window_view(c, 20)
    delta = windows - windows[:, -1:]
    mean = delta.mean(axis=1)
    sd = np.sqrt(np.sum((delta - mean[:, None]) ** 2, axis=1) / 19)
    mid = c[19:] + mean
    out["bb_mid_20"][19:] = mid
    out["bb_upper_20"][19:] = mid + 2 * sd
    out["bb_lower_20"][19:] = mid - 2 * sd
    out["bb_width_20"][19:] = 4 * sd / mid
    out["bb_pct_b_20"][19:] = 0.5 - np.divide(mean, 4 * sd, out=np.full(len(sd), np.nan), where=sd > 0)
    return out


def build_indicators(frame: pd.DataFrame, *, prior_source=None, prior_output=None, replay_stats=None) -> pd.DataFrame:
    """Consume one asset with its already validated Gold EOD total log returns.

    Prices are forward-chained index points (100 at each valid segment start).
    OHLC ratios come exclusively from the same day's Gold OHLC. No retrospective
    anchor, synthetic prices, or new single-session return calculation is used.
    """
    f = frame.reset_index(drop=True)
    day = pd.to_datetime(f.session_date, errors="raise")
    if f.empty or f.asset_id.isna().any() or f.asset_id.nunique() != 1:
        raise ValueError("Expected exactly one Gold asset")
    if day.isna().any() or day.dt.tz is not None or not day.eq(day.dt.normalize()).all():
        raise ValueError("Expected unzoned session dates")
    if day.duplicated().any() or not day.is_monotonic_increasing:
        raise ValueError("Expected unique ordered session dates")
    if not f.production_eligible.eq(False).all():
        raise ValueError("Expected candidate-only Gold input")
    expected = f.candidate_expected_session.eq(True)
    f = f.loc[expected].reset_index(drop=True)
    day = day.loc[expected].reset_index(drop=True)
    asset = frame.asset_id.iloc[0]
    annualization = 365 if str(asset).startswith("CRYPTO:") else 252
    ret = f[PREFIX + "total_log_return"]
    segment = f[PREFIX + "segment_id"]
    px = f[[PREFIX + "segment_adjusted_" + c for c in OHLC]].copy()
    px.columns = list(OHLC)
    good = np.isfinite(px).all(axis=1) & px.gt(0).all(axis=1) & segment.notna()
    good &= px.high.ge(px[["open", "close"]].max(axis=1)) & px.low.le(px[["open", "close"]].min(axis=1))
    good &= f.historical_quarantine.eq(False)
    # A null Gold return also detects gaps absent from the physical source rows.
    start = ~good.shift(fill_value=False) | ret.isna() | ~segment.eq(segment.shift()).fillna(False)
    group = start.cumsum()
    base = pd.DataFrame({"date": day, "asset_id": asset})
    base["gold_total_log_return_1d"] = ret
    base["annualization_days"] = annualization
    base["valuation_at_utc"] = f.usd_eod_valuation_at
    base["available_at_utc"] = pd.Series(pd.NaT, index=base.index, dtype="datetime64[ns, UTC]")
    base["observation_time_verified"] = False
    base["production_eligible"] = False
    base["indicator_segment_start"] = pd.NaT
    # A complete segment is the smallest safely reusable unit: recursive
    # indicators and the normalized price index depend on its anchor.
    old_segments = {}
    old_inputs = None
    dependencies = [
        "asset_id",
        "provider_symbol",
        "historical_quarantine",
        PREFIX + "total_log_return",
        PREFIX + "segment_id",
        *[PREFIX + "segment_adjusted_" + c for c in OHLC],
    ]
    if (prior_source is None) != (prior_output is None):
        raise ValueError("Replay requires both prior source and output")
    if prior_source is not None:
        old_inputs = prior_source.loc[prior_source.candidate_expected_session.eq(True)].copy()
        old_inputs.index = pd.to_datetime(old_inputs.session_date)
        if not old_inputs.index.is_unique or not old_inputs.asset_id.eq(asset).all():
            raise ValueError("Invalid prior source identity or dates")
        for anchor, rows in prior_output.groupby("indicator_segment_start", sort=False):
            old_segments[anchor] = rows
    if replay_stats is not None:
        replay_stats.update(reused_segments=0, rebuilt_segments=0)
    pieces = []
    for _, indices in group[good].groupby(group[good]).groups.items():
        dates = pd.DatetimeIndex(day.loc[indices])
        anchor = dates[0]
        old = old_segments.get(anchor)
        if old is not None and pd.DatetimeIndex(old.date).equals(dates):
            current = f.loc[indices, dependencies].reset_index(drop=True)
            previous = old_inputs.reindex(dates)[dependencies].reset_index(drop=True)
            if current.equals(previous):
                base.loc[indices, "indicator_segment_start"] = anchor
                pieces.append(old[["asset_id", "date", *INDICATOR_COLUMNS]].copy())
                if replay_stats is not None:
                    replay_stats["reused_segments"] += 1
                continue
        if replay_stats is not None:
            replay_stats["rebuilt_segments"] += 1
        r = ret.loc[indices].copy()
        r.iloc[0] = np.nan
        chain = 100.0 * np.exp(r.fillna(0).cumsum())
        if not (np.isfinite(chain) & chain.gt(0)).all():
            raise ValueError("Indicator index is outside the numerical domain")
        bars = px.loc[indices].div(px.close.loc[indices], axis=0).mul(chain, axis=0)
        if not (np.isfinite(bars).all(axis=1) & bars.gt(0).all(axis=1)).all():
            raise ValueError("Indicator OHLC is outside the numerical domain")
        bars["date"] = day.loc[indices]
        bars["asset_id"] = asset
        bars["ticker"] = f.provider_symbol.loc[indices]
        returns = bars[["date", "asset_id"]].assign(ret_log_close_adjusted_usd=r)
        result = compute_market_indicators_for_asset(bars, returns, annualization_days=annualization)
        # Avoid accumulating rolling-variance rounding error across large price
        # moves; exactly flat windows have zero width and undefined %B.
        for name, values in _stable_bollinger(chain).items():
            result[name] = values
        # Aggregate the accepted log returns directly instead of deriving new
        # returns from the rebased price path.
        for n in (5, 20, 60):
            result[f"ret_log_{n}d"] = r.rolling(n, min_periods=n).sum().to_numpy()
        # Legacy RSI leaves zero-loss windows undefined; use explicit limits.
        gains = chain.diff().clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        losses = (-chain.diff().clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        result.loc[(losses.eq(0) & gains.gt(0)).to_numpy(), "rsi_14"] = 100.0
        result.loc[(losses.eq(0) & gains.eq(0)).to_numpy(), "rsi_14"] = 50.0
        result = result.drop(columns=["updated_at_utc", "ticker"])
        base.loc[indices, "indicator_segment_start"] = day.loc[indices].iloc[0]
        pieces.append(result)
    if pieces:
        base = base.merge(pd.concat(pieces, ignore_index=True), on=["asset_id", "date"], how="left", validate="1:1")
    # Keep the identical indicator schema even for an entirely held asset.
    for col in INDICATOR_COLUMNS:
        if col not in base:
            base[col] = np.nan
        base[col] = base[col].astype("float64")
    return base[[c for c in base if c not in INDICATOR_COLUMNS] + list(INDICATOR_COLUMNS)]
