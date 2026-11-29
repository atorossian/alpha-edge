import unittest

import numpy as np
import pandas as pd

from alpha_edge.market.resolve_remaining_aea94_v3 import RETURNS, process_event, rebuild


class TestResolveRemaining(unittest.TestCase):
    def setUp(self):
        self.days = pd.Index(["2026-03-26", "2026-03-27", "2026-03-30"])
        self.raw = pd.DataFrame(index=self.days)
        self.raw["close"] = [50.0, 48.0, 49.0]
        self.raw["currency_original"] = "EUR"
        self.raw["stock_splits"] = [0.0, 3.0, 0.0]
        self.eod = self.raw.copy()
        self.eod["close"] = [150.0, 48.0, 49.0]
        self.f = pd.DataFrame(index=self.days)
        self.f["candidate_expected_session"] = True
        for col in ("open", "high", "low", "close"):
            self.f["candidate_" + col] = self.raw.close
        self.f["candidate_cash"] = [0.0, 2.25, 0.0]
        self.f["candidate_share_multiplier"] = 1.0
        self.f["candidate_spin_actual"] = self.f["candidate_spin_reference"] = 0.0
        self.f["candidate_price_return"] = [np.nan, -0.04, 49 / 48 - 1]
        self.f["candidate_total_return"] = [np.nan, 0.005, 49 / 48 - 1]
        self.f["candidate_reference_return"] = self.f.candidate_total_return
        self.f["candidate_adjustment_factor"] = [np.nan, 0.955, 1.0]
        self.f["candidate_segment_id"] = self.days[-1]
        self.f["candidate_segment_adjusted_close"] = [49 / ((1 + 49 / 48 - 1) * 1.005), 48, 49]
        self.f["candidate_adjusted_close"] = self.f.candidate_segment_adjusted_close
        self.f["candidate_provisional"] = False
        self.f["correction_sources"] = ""
        self.event = {
            "date": self.days[1],
            "route": "cash_patch",
            "latest_diagnostic": {"candidate_cash": 2.25, "pre": {"scale": 1 / 3}, "post": {"scale": 1}},
            "issuer_terms": {"gross_cash_old_share": 2.25, "ratio": 3, "currency": "EUR"},
        }

    def test_issuer_cash_patch(self):
        report, changed = process_event(self.f, self.raw, self.eod, {}, self.event)
        self.assertTrue(changed)
        self.assertEqual(report["status"], "issuer_cash_patch_candidate_written")
        self.assertAlmostEqual(self.f.at[self.days[1], "candidate_cash"], 0.75)
        rebuilt = rebuild(self.f)
        self.assertAlmostEqual(rebuilt.at[self.days[1], "candidate_total_return"], 48.75 / 50 - 1)

    def test_coverage_hold_breaks_chain(self):
        self.event["route"] = "document_coverage_exception"
        report, changed = process_event(self.f, self.raw, self.eod, {}, self.event)
        self.assertTrue(changed)
        self.assertEqual(report["status"], "coverage_hold_materialized")
        rebuilt = rebuild(self.f)
        self.assertTrue(rebuilt.loc[self.days[1], list(RETURNS)].isna().all())
        self.assertTrue(pd.isna(rebuilt.at[self.days[0], "candidate_adjusted_close"]))
        self.assertEqual(rebuilt.at[self.days[0], "candidate_segment_id"], self.days[0])
        self.assertEqual(rebuilt.at[self.days[1], "candidate_segment_id"], self.days[-1])

    def test_conflicting_overlay_not_overwritten(self):
        self.f.at[self.days[1], "candidate_cash"] = 0.1
        report, changed = process_event(self.f, self.raw, self.eod, {}, self.event)
        self.assertFalse(changed)
        self.assertEqual(report["reason"], "latest_overlay_cash_conflict")


if __name__ == "__main__":
    unittest.main()
