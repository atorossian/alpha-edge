"""Recovery must preserve unresolved restrictions and previously accepted returns."""

import pandas as pd

from alpha_edge.market.recover_gold_quarantine_v3 import compare_existing, propose


def test_recovery_retains_remaining_prefix_and_economic_review():
    source = pd.DataFrame({
        "session_date": ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"],
        "historical_quarantine": [True, True, True, True, False],
        "candidate_expected_session": [True, True, True, True, True],
        "candidate_split_basis_remaining_prefix_quarantine": [True, False, False, False, False],
        "close": [10.0, 10.0, 10.0, 10.0, 10.0],
        "candidate_split_basis_economic_review_required": [False, True, False, False, False],
        "candidate_split_basis_large_return_review": False,
        "candidate_return_review_required": [False, False, False, False, True],
    })
    findings = pd.DataFrame({
        "scope": ["session"],
        "effective_date": ["2020-01-03"],
    })
    candidate, release, hold = propose(source, findings)
    assert release.tolist() == [False, True, False, True, False]
    assert hold.tolist() == [False, True, False, False, False]
    assert candidate.historical_quarantine.tolist() == [True, False, True, False, False]
    assert candidate.candidate_return_review_required.tolist() == [False, True, False, False, True]
    assert candidate.original_historical_quarantine.equals(source.historical_quarantine)
    assert source.historical_quarantine.tolist() == [True, True, True, True, False]


def test_compare_existing_detects_removed_or_changed_returns():
    col = "gold_usd_eod_total_return"
    old = pd.DataFrame({col: [None, 0.1, 0.2]})
    assert compare_existing(old, pd.DataFrame({col: [0.3, 0.1, 0.2]})) == {}
    assert compare_existing(old, pd.DataFrame({col: [0.3, None, 0.25]})) == {col: 2}
