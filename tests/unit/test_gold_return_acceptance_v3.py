import unittest

import pandas as pd

from alpha_edge.market.gold_return_acceptance_v3 import inspect_asset
from alpha_edge.market.gold_returns_v3 import build_returns
from test_gold_returns_v3 import sample


def fixture(**kwargs):
    source = sample(**kwargs)
    source["candidate_origin"] = "bronze"
    calendar = source[["asset_id", "session_date"]].assign(
        is_expected_session=True,
        previous_expected_session_missing=False,
    )
    return source, build_returns(source), calendar


class GoldAcceptanceTests(unittest.TestCase):
    def test_independent_arithmetic(self):
        for kwargs in (
            {},
            {"closing": 95, "cash": 5},
            {"closing": 50, "shares": 2, "cash": 5, "fx": 1.2},
            {"gap": True},
        ):
            with self.subTest(kwargs=kwargs):
                source, gold, calendar = fixture(**kwargs)
                self.assertEqual(inspect_asset(source, gold, calendar)["failures"], {})

    def test_tampered_source(self):
        source, gold, calendar = fixture()
        gold.loc[0, "close"] += 1
        self.assertIn("silver_evidence_changed", inspect_asset(source, gold, calendar)["failures"])

    def test_wrong_return_and_adjusted_ohlc(self):
        source, gold, calendar = fixture()
        gold.loc[1, "gold_usd_eod_total_return"] += 0.1
        gold.loc[1, "gold_usd_close_adjusted_high"] += 1
        failures = inspect_asset(source, gold, calendar)["failures"]
        self.assertIn("gold_usd_eod_total_return_arithmetic", failures)
        self.assertIn("gold_usd_close_adjusted_high", failures)

    def test_calendar_gap_detected_independently(self):
        source, gold, calendar = fixture()
        calendar.loc[1, "previous_expected_session_missing"] = True
        self.assertIn("gold_local_total_return_availability", inspect_asset(source, gold, calendar)["failures"])

    def test_silent_loss_of_return_detected(self):
        source, gold, calendar = fixture()
        gold.loc[1, "gold_usd_eod_total_return"] = pd.NA
        self.assertIn("gold_usd_eod_total_return_availability", inspect_asset(source, gold, calendar)["failures"])
