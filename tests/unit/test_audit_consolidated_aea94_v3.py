import unittest

import numpy as np
import pandas as pd

from alpha_edge.market.audit_consolidated_aea94_v3 import SOURCE_COLS, overlay_checks
from alpha_edge.market.resolve_remaining_aea94_v3 import RETURNS


class TestConsolidatedAudit(unittest.TestCase):
    def setUp(self):
        self.days = pd.Index(["2020-01-02", "2020-01-03"])
        self.base = pd.DataFrame({c: [1.0, 2.0] for c in SOURCE_COLS}, index=self.days)
        self.base["historical_quarantine"] = [True, False]
        self.base["production_eligible"] = False
        self.base["candidate_expected_session"] = True
        self.base["candidate_residual_boundary_review"] = False
        self.base["candidate_segment_id"] = self.days[-1]
        self.base["candidate_segment_adjusted_close"] = [1.0, 2.0]
        for col in RETURNS:
            self.base[col] = [np.nan, 1.0]

    def test_unchanged_pass(self):
        self.assertEqual(overlay_checks(self.base, self.base.copy(), []), {})

    def test_hold_requires_missing_returns(self):
        events = [{"date": self.days[-1], "status": "coverage_hold_materialized"}]
        self.assertIn("boundary_hold", overlay_checks(self.base, self.base.copy(), events))
        final = self.base.copy()
        final.loc[self.days[-1], list(RETURNS)] = np.nan
        final.at[self.days[-1], "candidate_residual_boundary_review"] = True
        final["candidate_segment_id"] = self.days
        self.assertEqual(overlay_checks(self.base, final, events), {})

    def test_source_and_quarantine_changes_detected(self):
        final = self.base.copy()
        final.at[self.days[0], "close"] = 3.0
        final.at[self.days[0], "historical_quarantine"] = False
        failures = overlay_checks(self.base, final, [])
        self.assertIn("source_close", failures)
        self.assertIn("quarantine_released", failures)

    def test_segment_chain_detected(self):
        final = self.base.copy()
        final.at[self.days[-1], "candidate_segment_adjusted_close"] = 3.0
        self.assertIn("segment_chain", overlay_checks(self.base, final, []))


if __name__ == "__main__":
    unittest.main()
