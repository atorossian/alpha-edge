import unittest

import numpy as np
import pandas as pd

from alpha_edge.market.finalize_aea94_exceptions_v3 import exact_factors, hold, ohlc_agrees
from alpha_edge.market.resolve_remaining_aea94_v3 import RETURNS


class TestFinalExceptions(unittest.TestCase):
    def test_rounded_and_missing_share_ratio(self):
        dates = pd.Index(['2024-08-08', '2024-08-09', '2025-02-11', '2025-02-12'])
        raw = pd.DataFrame({'stock_splits': [0., 1.005, 0., 0.]}, index=dates)
        terms = [{'date': dates[1], 'issuer_share_ratio': 1.0056},
                 {'date': dates[2], 'issuer_share_ratio': 1.0073}]
        f = exact_factors(raw, terms)
        self.assertAlmostEqual(f.iloc[0], 1.005/1.0056/1.0073)
        self.assertAlmostEqual(f.iloc[1], 1/1.0073)
        self.assertEqual(f.iloc[2], 1.)

    def test_full_field_comparison_rejects_missing_session_or_field_conflict(self):
        dates = pd.Index(['2024-01-01', '2024-01-02', '2024-01-03'])
        raw = pd.DataFrame({c: [10., 11., 12.] for c in ('open', 'high', 'low', 'close')}, index=dates)
        raw['volume'] = 100
        e = raw.copy()
        factor = pd.Series(1., index=dates)
        self.assertTrue(ohlc_agrees(raw, e, dates, factor))
        self.assertFalse(ohlc_agrees(raw, e.iloc[:2], dates, factor))
        e.at[dates[-1], 'high'] = 20.
        self.assertFalse(ohlc_agrees(raw, e, dates, factor))

    def test_hold_only_expected_boundary(self):
        dates = pd.Index(['2024-01-01', '2024-01-02'])
        f = pd.DataFrame({c: [0.1, 0.2] for c in RETURNS}, index=dates)
        f['candidate_expected_session'] = [False, True]
        self.assertFalse(hold(f, dates[0]))
        self.assertTrue(hold(f, dates[1]))
        self.assertTrue(np.isfinite(f.loc[dates[0], list(RETURNS)].astype(float)).all())
        self.assertTrue(f.loc[dates[1], list(RETURNS)].isna().all())


if __name__ == '__main__':
    unittest.main()
