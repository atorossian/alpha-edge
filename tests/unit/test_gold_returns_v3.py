import unittest

import numpy as np
import pandas as pd

from alpha_edge.market.gold_returns_v3 import build_returns


def sample(*, closing=110.0, cash=0.0, shares=1.0, fx=1.0, gap=False):
    # Independent two-session arithmetic, including a split-normalized price
    # basis and a separately evidenced distribution of additional shares.
    frame = pd.DataFrame(
        {
            "asset_id": ["test", "test"],
            "session_date": ["2024-01-05", "2024-01-08"],
            "production_eligible": False,
            "currency_original": "EUR",
            "candidate_expected_session": True,
            "historical_quarantine": False,
            "candidate_cash": [0.0, cash],
            "candidate_share_multiplier": [1.0, shares],
            "candidate_spin_actual": 0.0,
            "usd_quote_unit_multiplier": 1.0,
            "close": [200.0, closing],
        }
    )
    price = closing / 100 - 1
    total = (closing * shares + cash) / 100 - 1
    frame["candidate_price_return"] = [np.nan, np.nan if gap else price]
    frame["candidate_total_return"] = [np.nan, np.nan if gap else total]
    for col in ("open", "high", "low", "close"):
        frame[f"candidate_{col}"] = [100.0, closing]
    for mode in ("eod", "close"):
        prefix = f"usd_{mode}_"
        frame[prefix + "fx_rate"] = [1.0, fx]
        for col in ("open", "high", "low", "close"):
            frame[prefix + col] = [100.0, closing * fx]
        frame[prefix + "price_return"] = [np.nan, np.nan if gap else (1 + price) * fx - 1]
        frame[prefix + "total_return"] = [np.nan, np.nan if gap else (1 + total) * fx - 1]
        frame[prefix + "segment_id"] = ["2024-01-05" if gap else "2024-01-08", "2024-01-08"]
        anchor = 100.0 if gap else closing / (1 + total)
        frame[prefix + "segment_adjusted_close"] = [anchor, closing * fx]
        frame[prefix + "adjusted_close"] = [np.nan if gap else anchor, closing * fx]
    return frame


class GoldReturnsTests(unittest.TestCase):
    def test_independent_golden_cases(self):
        for inputs, expected_price, expected_total in (
            ({"closing": 95, "cash": 5}, -0.05, 0.0),
            ({"closing": 100}, 0.0, 0.0),  # already split-normalized; raw close was 200
            ({"closing": 100, "fx": 1.2}, 0.2, 0.2),
            ({"closing": 50, "shares": 2, "cash": 5, "fx": 1.2}, -0.4, 0.26),
        ):
            with self.subTest(inputs=inputs):
                original = sample(**inputs)
                result = build_returns(original)
                pd.testing.assert_frame_equal(result[original.columns], original)
                self.assertAlmostEqual(result.gold_usd_eod_price_return.iloc[1], expected_price)
                self.assertAlmostEqual(result.gold_usd_eod_total_return.iloc[1], expected_total)
                self.assertAlmostEqual(result.gold_usd_eod_total_log_return.iloc[1], np.log1p(expected_total))
                self.assertTrue(pd.isna(result.gold_usd_eod_total_return.iloc[0]))
                self.assertAlmostEqual(result.gold_usd_eod_adjusted_open.iloc[1], result.usd_eod_close.iloc[1])

    def test_gap_is_not_reconstructed(self):
        result = build_returns(sample(gap=True))
        self.assertTrue(result.gold_usd_eod_total_return.isna().all())
        self.assertTrue(result.gold_usd_eod_price_return.isna().all())
        self.assertTrue(pd.isna(result.gold_usd_eod_adjusted_close.iloc[0]))

    def test_invalid_domain_and_arithmetic_fail_closed(self):
        for bad in (-1.01, np.inf, 0.9):
            frame = sample()
            frame.loc[1, "usd_eod_total_return"] = bad
            with self.assertRaises(ValueError):
                build_returns(frame)

    def test_extreme_move_is_reviewed_not_clipped(self):
        result = build_returns(sample(closing=200))
        self.assertAlmostEqual(result.gold_usd_close_total_return.iloc[1], 1.0)
        self.assertTrue(result.gold_usd_close_total_review.iloc[1])

    def test_quarantine_and_invalid_fx(self):
        frame = sample(gap=True)
        frame.loc[0, "historical_quarantine"] = True
        frame.loc[1, "usd_eod_fx_rate"] = np.nan
        result = build_returns(frame)
        self.assertTrue(result.gold_usd_eod_split_consistent_close.isna().all())
        self.assertTrue(result.gold_usd_eod_total_return.isna().all())
        self.assertTrue(result.gold_local_total_return.isna().all())
