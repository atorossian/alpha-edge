"""Independent numerical reference for the Gold indicator contract (no builder imports)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def _rolling(values, n, function):
    result = np.full(len(values), np.nan)
    if len(values) >= n:
        result[n - 1 :] = function(sliding_window_view(values, n), axis=1)
    return result


def _ewm(values, alpha, warmup):
    result = np.full(len(values), np.nan)
    state = None
    count = 0
    for i, value in enumerate(values):
        if np.isnan(value):
            continue
        state = value if state is None else (1 - alpha) * state + alpha * value
        count += 1
        if count >= warmup:
            result[i] = state
    return result


def _segment_reference(bars, returns, annualization):
    c, h, low = bars[:, 3], bars[:, 1], bars[:, 2]
    out = dict(zip(("open", "high", "low", "close"), bars.T))
    out["volume"] = np.full(len(c), np.nan)
    out["ret_log_1d"] = returns
    out["n_obs_asset"] = np.arange(1, len(c) + 1)
    for n in (5, 20, 60):
        out[f"ret_log_{n}d"] = _rolling(returns, n, np.sum)
    prev = np.r_[c[0], c[:-1]]
    tr = np.maximum.reduce((h - low, abs(h - prev), abs(low - prev)))
    tr[0] = h[0] - low[0]
    out["true_range"] = tr
    for n in (14, 20):
        atr = _rolling(tr, n, np.mean)
        out[f"atr_{n}"] = atr
        out[f"atr_pct_{n}"] = atr / c
    for n in (20, 60):
        vol = _rolling(returns, n, lambda x, axis: np.std(x, axis=axis, ddof=1))
        out[f"daily_vol_{n}"] = vol
        out[f"annualized_vol_{n}"] = vol * np.sqrt(annualization)
    for n in (20, 50, 200):
        sma = _rolling(c, n, np.mean)
        out[f"sma_{n}"] = sma
        out[f"dist_sma_{n}"] = c / sma - 1
    for n in (20, 60, 252):
        high = _rolling(c, n, np.max)
        out[f"rolling_high_{n}"] = high
        out[f"rolling_low_{n}"] = _rolling(c, n, np.min)
        out[f"drawdown_{n}"] = c / high - 1
    delta = np.r_[np.nan, np.diff(c)]
    gain = _ewm(np.maximum(delta, 0), 1 / 14, 14)
    loss = _ewm(np.maximum(-delta, 0), 1 / 14, 14)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = 100 - 100 / (1 + gain / loss)
        rsi[(gain == 0) & (loss == 0)] = 50
        out["rsi_14"] = rsi
        for name in ("bb_mid_20", "bb_upper_20", "bb_lower_20", "bb_width_20", "bb_pct_b_20"):
            out[name] = np.full(len(c), np.nan)
        if len(c) >= 20:
            windows = sliding_window_view(c, 20)
            # Independent reference: translate by the first value, not the last.
            shifted = windows - windows[:, :1]
            avg = shifted.mean(axis=1)
            sd = shifted.std(axis=1, ddof=1)
            flat = np.ptp(windows, axis=1) == 0
            sd[flat] = 0.0
            mid = windows[:, 0] + avg
            out["bb_mid_20"][19:] = mid
            out["bb_upper_20"][19:] = mid + 2 * sd
            out["bb_lower_20"][19:] = mid - 2 * sd
            out["bb_width_20"][19:] = 4 * sd / mid
            out["bb_pct_b_20"][19:] = 0.5 + np.divide(
                shifted[:, -1] - avg, 4 * sd, out=np.full(len(sd), np.nan), where=sd > 0
            )
    macd = _ewm(c, 2 / 13, 12) - _ewm(c, 2 / 27, 26)
    signal = _ewm(macd, 2 / 10, 9)
    out.update(macd=macd, macd_signal=signal, macd_hist=macd - signal)
    return out


def inspect_asset(source, output):
    """Reconstruct valid segments and all indicator values from pinned Gold evidence."""
    source = source.loc[source.candidate_expected_session.eq(True)].reset_index(drop=True)
    output = output.reset_index(drop=True)
    failures = {}
    n = len(source)
    if len(output) != n:
        return {"failures": {"expected_session_count": 1}, "rows": len(output)}

    def check(name, actual, expected, *, exact=False):
        a, b = np.asarray(actual), np.asarray(expected)
        if exact:
            same = (a == b) | (pd.isna(a) & pd.isna(b))
        else:
            same = np.isclose(a.astype(float), b.astype(float), rtol=1e-7, atol=1e-8, equal_nan=True)
        count = int((~same).sum())
        if count:
            failures[name] = count

    aid = source.asset_id
    day = pd.to_datetime(source.session_date)
    check("asset_id", output.asset_id, aid, exact=True)
    check("session_date", output.date, day, exact=True)
    check(
        "valuation_at",
        pd.to_datetime(output.valuation_at_utc, utc=True),
        pd.to_datetime(source.usd_eod_valuation_at, utc=True),
        exact=True,
    )
    check("production_eligible", output.production_eligible.eq(False), np.ones(n, dtype=bool), exact=True)
    check("observation_time_verified", output.observation_time_verified.eq(False), np.ones(n, dtype=bool), exact=True)
    check("availability_unknown", output.available_at_utc.isna(), np.ones(n, dtype=bool), exact=True)
    annualization = 365 if n and str(aid.iloc[0]).startswith("CRYPTO:") else 252
    check("annualization", output.annualization_days, np.full(n, annualization), exact=True)
    prefix = "gold_usd_eod_"
    ret = source[prefix + "total_log_return"].to_numpy(dtype=float)
    check("accepted_return_fidelity", output.gold_total_log_return_1d, ret, exact=True)
    px = source[[prefix + "segment_adjusted_" + c for c in ("open", "high", "low", "close")]].to_numpy(dtype=float)
    segment = source[prefix + "segment_id"].to_numpy()
    good = np.isfinite(px).all(axis=1) & (px > 0).all(axis=1) & pd.notna(segment)
    good &= (px[:, 1] >= np.maximum(px[:, 0], px[:, 3])) & (px[:, 2] <= np.minimum(px[:, 0], px[:, 3]))
    good &= source.historical_quarantine.eq(False).to_numpy()
    # Define the full expected schema even when no valid segment exists.
    names = _segment_reference(np.ones((1, 4)), np.array([np.nan]), annualization)
    expected = {name: np.full(n, np.nan) for name in names}
    starts = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
    i = 0
    while i < n:
        if not good[i]:
            i += 1
            continue
        j = i + 1
        while j < n and good[j] and pd.notna(ret[j]) and segment[j] == segment[j - 1]:
            j += 1
        r = ret[i:j].copy()
        r[0] = np.nan
        close = 100 * np.exp(np.r_[0.0, np.cumsum(r[1:])])
        bars = px[i:j] / px[i:j, 3, None] * close[:, None]
        for name, values in _segment_reference(bars, r, annualization).items():
            expected[name][i:j] = values
        starts[i:j] = day.iloc[i].to_datetime64()
        i = j
    check("segment_start", pd.to_datetime(output.indicator_segment_start), starts, exact=True)
    for name, values in expected.items():
        check(name, output[name], values)
    return {
        "rows": n,
        "held_rows": int((~good).sum()),
        "segments": int(pd.Series(starts).nunique()),
        "accepted_return_count": int(pd.notna(ret).sum()),
        "indicator_counts": {name: int(pd.notna(v).sum()) for name, v in expected.items()},
        "failures": failures,
    }
