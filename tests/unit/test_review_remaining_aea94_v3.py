import unittest

import pandas as pd

from alpha_edge.market.review_remaining_aea94_v3 import anchor, review_event


class TestRemainingReview(unittest.TestCase):
    def setUp(self):
        self.days = pd.Index(pd.date_range("2020-01-01", periods=10).strftime("%Y-%m-%d"))
        self.day = self.days[5]
        self.raw = pd.DataFrame({c: [50.0] * 10 for c in ("open", "high", "low", "close")}, index=self.days)
        self.raw["volume"] = 100
        self.raw["stock_splits"] = 0.0
        self.raw.at[self.day, "stock_splits"] = 2.0
        self.raw["currency_original"] = "USD"
        self.eod = self.raw.copy()
        self.eod.loc[self.days[:5], ["open", "high", "low", "close"]] *= 2
        self.frame = self.raw.rename(columns={c: "candidate_" + c for c in ("open", "high", "low", "close")}).copy()
        self.frame["candidate_expected_session"] = True
        for c, value in {
            "candidate_share_multiplier": 1.0,
            "candidate_cash": 0.0,
            "candidate_spin_actual": 0.0,
            "candidate_spin_reference": 0.0,
            "candidate_total_return": 0.0,
        }.items():
            self.frame[c] = value
        self.responses = {"splits": [{"date": self.day, "split": "2/1"}], "div": []}
        self.event = {
            "asset_id": "test",
            "symbol": "TEST",
            "date": self.day,
            "status": "other_outstanding_review",
            "baseline_outcome": "reconstruction_required",
        }

    def review(self):
        return review_event(self.raw, self.frame, self.eod, self.responses, self.event)

    def test_price_preservation(self):
        self.assertEqual(self.review()["status"], "price_return_corroborated_candidate")

    def test_close_only_does_not_release_ohlc(self):
        self.eod.loc[self.days[:5], "open"] *= 1.1
        self.assertEqual(self.review()["status"], "close_basis_corroborated_candidate")

    def test_distinct_distribution_date_not_accepted(self):
        self.responses["div"] = [{"date": self.days[4], "currency": "USD", "unadjustedValue": 1}]
        self.assertEqual(self.review()["reason"], "distribution_date_currency_or_amount_review")

    def test_issuer_complex_event_not_accepted_by_numeric_match(self):
        self.event["issuer_review"] = {"disposition": "spin_off_reclassification_required"}
        self.assertEqual(self.review()["reason"], "spin_off_reclassification_required")

    def test_invalid_prices_hold(self):
        self.eod.at[self.day, "close"] = 0
        self.assertEqual(self.review()["reason"], "invalid_price_basis")

    def test_zero_volume_does_not_create_anchor(self):
        self.raw["volume"] = 0
        self.assertIsNone(anchor(self.raw, self.eod, self.days[:5]))

    def test_issuer_old_share_cash_is_normalized(self):
        dates = pd.Index(pd.date_range("2026-03-22", periods=10).strftime("%Y-%m-%d"))
        self.raw.index = self.eod.index = self.frame.index = dates
        self.day = dates[5]
        self.raw["currency_original"] = "EUR"
        self.raw.at[self.day, "stock_splits"] = 3.0
        self.eod.loc[dates[:5], ["open", "high", "low", "close"]] = 150.0
        self.frame.at[self.day, "candidate_cash"] = 2.25
        self.responses["splits"] = [{"date": self.day, "split": "3/1"}]
        self.event.update(
            symbol="KCR.HE",
            date=self.day,
            issuer_review={"disposition": "issuer_cash_correction_candidate", "source_url": "issuer"},
        )
        result = self.review()
        self.assertEqual(result["status"], "issuer_cash_patch_candidate")
        self.assertAlmostEqual(result["proposed_cash"], 0.75)


if __name__ == "__main__":
    unittest.main()
