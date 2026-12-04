import unittest

import numpy as np
import pandas as pd

from alpha_edge.market.gold_indicators_v3 import PREFIX, build_indicators


def sample(n=270, asset="EQHtest"):
    days = pd.date_range("2020-01-01", periods=n, freq="B")
    f = pd.DataFrame({"session_date": days, "asset_id": asset, "provider_symbol": "TEST"})
    f["production_eligible"] = False
    f["candidate_expected_session"] = True
    f["historical_quarantine"] = False
    f["usd_eod_valuation_at"] = days.tz_localize("UTC") + pd.Timedelta(days=1, hours=6)
    f[PREFIX + "segment_id"] = "segment"
    f[PREFIX + "total_log_return"] = 0.001
    f.loc[0, PREFIX + "total_log_return"] = np.nan
    for col, ratio in (("open", 1), ("high", 1.02), ("low", 0.98), ("close", 1)):
        f[PREFIX + "segment_adjusted_" + col] = ratio * 80 * np.exp(np.arange(n) * 0.001)
    return f


class GoldIndicatorsTests(unittest.TestCase):
    def test_reference_values_and_warmup(self):
        f = sample()
        result = build_indicators(f)
        price = 100 * np.exp(np.arange(len(f)) * 0.001)
        self.assertAlmostEqual(result.close.iloc[-1], price[-1])
        self.assertAlmostEqual(result.sma_200.iloc[-1], price[-200:].mean())
        self.assertAlmostEqual(result.ret_log_60d.iloc[-1], 0.06)
        self.assertAlmostEqual(result.atr_pct_14.iloc[-1], (price[-14:] * 0.04).mean() / price[-1])
        self.assertAlmostEqual(result.rsi_14.iloc[-1], 100)
        self.assertTrue(result.sma_200.iloc[:199].isna().all())
        self.assertTrue(result.ret_log_60d.iloc[:60].isna().all())
        self.assertTrue(result.available_at_utc.isna().all())
        pd.testing.assert_series_equal(
            result.gold_total_log_return_1d, f[PREFIX + "total_log_return"], check_names=False
        )

    def test_future_anchor_does_not_change_history(self):
        f = sample()
        prior = build_indicators(f.iloc[:80])
        for col in ("open", "high", "low", "close"):
            f[PREFIX + "segment_adjusted_" + col] *= 12
        f[PREFIX + "segment_id"] = "later-anchor"
        pd.testing.assert_frame_equal(prior, build_indicators(f).iloc[:80], check_exact=False)

    def test_gap_and_quarantine_restart(self):
        f = sample()
        f.loc[80, PREFIX + "total_log_return"] = np.nan
        f.loc[150, "historical_quarantine"] = True
        result = build_indicators(f)
        self.assertEqual(result.close.iloc[80], 100)
        self.assertTrue(result.ret_log_5d.iloc[80:85].isna().all())
        self.assertTrue(result.sma_20.iloc[80:99].isna().all())
        self.assertTrue(pd.isna(result.close.iloc[150]))
        self.assertEqual(result.close.iloc[151], 100)
        self.assertTrue(pd.isna(result.ret_log_1d.iloc[151]))

    def test_crypto_annualization(self):
        f = sample(asset="CRYPTO:BTC-USD")
        f.loc[1:, PREFIX + "total_log_return"] = np.tile([0.01, -0.02, 0.03], 90)[: len(f) - 1]
        r = build_indicators(f)
        expected = f[PREFIX + "total_log_return"].iloc[-20:].std() * np.sqrt(365)
        self.assertAlmostEqual(r.annualized_vol_20.iloc[-1], expected)

    def test_missing_ohlc_not_fabricated(self):
        f = sample()
        f.loc[90, PREFIX + "segment_adjusted_high"] = np.nan
        r = build_indicators(f)
        self.assertTrue(pd.isna(r.high.iloc[90]))
        self.assertTrue(pd.isna(r.true_range.iloc[90]))
        self.assertTrue(pd.isna(r.atr_14.iloc[91]))

    def test_all_held_retains_schema(self):
        f = sample()
        valid = build_indicators(f)
        f["historical_quarantine"] = True
        held = build_indicators(f)
        self.assertEqual(list(valid.columns), list(held.columns))
        self.assertEqual(len(f), len(held))
        self.assertTrue(held.close.isna().all())
        self.assertTrue(held.macd.isna().all())

    def test_independent_recursive_macd_reference(self):
        f = sample()
        result = build_indicators(f)
        price = 100 * np.exp(np.arange(len(f)) * 0.001)

        def ema(values, n):
            state = values[0]
            out = []
            for value in values:
                state += (value - state) * 2 / (n + 1)
                out.append(state)
            return np.array(out)

        macd = ema(price, 12) - ema(price, 26)
        signal = ema(macd[25:], 9)
        self.assertAlmostEqual(result.macd.iloc[-1], macd[-1])
        self.assertAlmostEqual(result.macd_signal.iloc[-1], signal[-1])
        self.assertTrue(result.macd.iloc[:25].isna().all())
        self.assertTrue(result.macd_signal.iloc[:33].isna().all())
