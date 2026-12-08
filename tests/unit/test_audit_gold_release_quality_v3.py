"""Quality aggregation preserves distinct session and finding counts."""

import pandas as pd
import pytest

from alpha_edge.market.audit_gold_release_quality_v3 import population, summarize_asset


def frames():
    dates = pd.date_range("2026-01-01", periods=4)
    gold = pd.DataFrame({
        "asset_id": "a",
        "session_date": dates,
        "candidate_expected_session": [True, False, True, True],
        "production_eligible": False,
        "historical_quarantine": [False, False, True, False],
        "candidate_origin": "bronze",
        "usd_eod_fx_status": ["usd_identity", "usd_identity", "stale_reference", "usd_identity"],
        "gold_usd_eod_price_review": False,
        "gold_usd_eod_total_review": [False, False, False, True],
        "gold_usd_eod_total_log_return": [None, None, None, 0.6],
    })
    indicators = pd.DataFrame({
        "asset_id": "a",
        "date": dates[[0, 2, 3]],
        "production_eligible": False,
        "close": [100.0, None, 100.0],
    })
    calendar = pd.DataFrame({
        "asset_id": "a",
        "session_date": dates,
        "previous_expected_session_missing": [False, False, False, True],
    })
    return gold, indicators, calendar


def test_reconcile_and_report_overlapping_findings():
    report, table = summarize_asset("a", *frames())
    assert report["source_rows"] == 4
    assert report["indicator_rows"] == 3
    assert report["excluded_non_session_rows"] == 1
    assert report["held_indicator_rows"] == 1
    assert report["affected_sessions"] == 3
    assert report["blocking_sessions"] == 1
    assert report["finding_counts"]["HOLD_VIOLATION"] == 1
    assert len(table) > report["affected_sessions"]


def test_missing_indicator_session_rejected():
    gold, indicator, calendar = frames()
    with pytest.raises(ValueError, match="Expected sessions"):
        summarize_asset("a", gold, indicator.iloc[:-1], calendar)


def test_duplicate_population_rejected():
    with pytest.raises(ValueError, match="population"):
        population([{"asset_id": "a"}, {"asset_id": "a"}])
