import pandas as pd
import pytest

from alpha_edge.market import prepare_daily_adjusted_v3 as adjusted, prepare_daily_fx_v3 as fx
from alpha_edge.market.lakehouse_v3.storage import LakehouseError


def test_fx_preserves_prior_values_for_missing_observations_and_applies_revisions():
    dates = pd.date_range("2026-12-01", periods=4)
    previous = pd.Series([1.0, 1.1, 1.2], index=dates[:3])
    delta = pd.Series([1.15, float("nan"), 1.3], index=dates[1:])
    assert fx.extend(previous, delta, currency="EUR").tolist() == [1, 1.15, 1.2, 1.3]
    with pytest.raises(LakehouseError, match="no overlap"):
        fx.extend(previous, delta.iloc[-1:], currency="EUR")


@pytest.fixture
def append_case():
    bars = pd.DataFrame(
        {
            **{name: [1.0, 1.1, 1.2] for name in adjusted.OHLC},
            "volume": [1.0] * 3,
            "currency_original": ["USD"] * 3,
            "asset_id": ["one"] * 3,
            "provider_symbol": ["ONE"] * 3,
            "dividends": [0.0] * 3,
            "stock_splits": [0.0] * 3,
            "source_timestamp": [""] * 3,
            "source_timezone": ["UTC"] * 3,
            "adj_close": [1.0, 1.1, 1.2],
            "session_date": ["2026-12-01", "2026-12-02", "2026-12-03"],
        }
    )
    prior = (
        bars.iloc[:2]
        .copy()
        .assign(
            candidate_origin="bronze",
            historical_quarantine=False,
            candidate_provisional=False,
            correction_sources=["", "approved_cash"],
            candidate_cash=[0, 0.02],
            candidate_share_multiplier=1,
            candidate_spin_reference=0,
            candidate_spin_actual=0,
            candidate_expected_session=True,
            candidate_residual_boundary_review=False,
            candidate_residual_cash_review=False,
            candidate_price_return=[float("nan"), 0.1],
            candidate_total_return=[float("nan"), 0.12],
            candidate_reference_return=[float("nan"), 0.12],
            candidate_adjustment_factor=[float("nan"), 0.98],
            candidate_volume=1,
        )
    )
    for name in adjusted.OHLC:
        prior[f"candidate_{name}"] = prior[name]
    cal = bars[["session_date"]].assign(is_expected_session=True, ohlc_eligible=True, calendar_exception_review=False)
    return prior, cal.iloc[:2].copy(), bars, cal, pd.DataFrame(columns=["issue", "session_date"])


def test_append_retains_approved_cash_and_historical_returns(append_case):
    out, _ = adjusted.append_unchanged(*append_case)
    assert out.candidate_cash.tolist() == [0, 0.02, 0]
    assert out.candidate_total_return.iloc[1] == 0.12
    assert out.candidate_total_return.iloc[2] == pytest.approx(1.2 / 1.1 - 1)
    assert out.correction_sources.tolist() == ["", "approved_cash", ""]


@pytest.mark.parametrize(
    ("index", "field", "message"),
    [(1, "close", "Historical Bronze evidence changed"), (2, "dividends", "New corporate action")],
)
def test_append_holds_changed_evidence(append_case, index, field, message):
    append_case[2].loc[index, field] = 2
    with pytest.raises(LakehouseError, match=message):
        adjusted.append_unchanged(*append_case)


def test_raiz_quote_basis_transition_breaks_only_boundary_return(append_case):
    prior, prior_cal, bars, cal, findings = append_case
    sessions = ["2026-11-02", "2026-11-03", "2026-11-04"]
    for frame in (prior, prior_cal, bars, cal):
        frame["session_date"] = sessions[: len(frame)]
    for frame in (prior, bars):
        frame["asset_id"] = "EQH4c059c131886d86a"
        frame["currency_original"] = "BRL"
        frame["provider_symbol"] = "RAIZ4.SA"
    bars.loc[1:, "provider_symbol"] = "RAIZ55.SA"
    out, _ = adjusted.append_unchanged(prior, prior_cal, bars, cal, findings)
    assert out.provider_symbol.tolist() == ["RAIZ4.SA", "RAIZ55.SA", "RAIZ55.SA"]
    assert out.candidate_residual_boundary_review.tolist() == [False, True, False]
    assert pd.isna(out.candidate_total_return.iloc[1])
    assert out.candidate_total_return.iloc[2] == pytest.approx(1.2 / 1.1 - 1)


def test_append_retains_audited_adjusted_close_and_volume(append_case):
    bars = append_case[2]
    bars.loc[1, ["adj_close", "volume"]] = [0.75, 1200]
    bars.loc[2, "volume"] = 900
    changes = {}
    out, _ = adjusted.append_unchanged(*append_case, retained_history_changes=changes)
    assert changes == {"adj_close": ["2026-12-02"], "volume": ["2026-12-02"]}
    assert out.adj_close.tolist() == [1, 1.1, 1.2]
    assert out.candidate_volume.tolist() == [1, 1, 900]
    assert out.candidate_total_return.iloc[1] == 0.12
    assert bars.loc[1, "volume"] == 1200


def test_volume_revision_does_not_override_action_review(append_case):
    bars = append_case[2]
    bars.loc[1, "volume"] = 1200
    bars.loc[2, "dividends"] = 0.5
    with pytest.raises(LakehouseError, match="New corporate action"):
        adjusted.append_unchanged(*append_case)


def test_reconciled_dividend_updates_appended_total_return(append_case):
    from alpha_edge.market.reconcile_daily_dividends_v3 import verify_dividend

    append_case[2].loc[2, "dividends"] = 0.05

    def reconcile(rows):
        day = "2026-12-03"
        verify_dividend(
            day,
            rows.loc[day, "currency_original"],
            rows.loc[day, "dividends"],
            [{"date": day, "currency": "USD", "unadjustedValue": 0.05}],
            [],
        )

    out, _ = adjusted.append_unchanged(*append_case, reconcile_cash=reconcile)
    assert out.candidate_cash.tolist() == [0, 0.02, 0.05]
    assert out.candidate_total_return.iloc[1] == 0.12
    assert out.candidate_total_return.iloc[2] == pytest.approx((1.2 + 0.05) / 1.1 - 1)


@pytest.mark.parametrize(
    ("currency", "reference_date", "reference_amount", "splits"),
    [
        ("EUR", "2026-12-03", 0.05, []),
        ("USD", "2026-12-02", 0.05, []),
        ("USD", "2026-12-03", 0.051, []),
        ("USD", "2026-12-03", 0.05, [{"date": "2026-12-03"}]),
    ],
)
def test_dividend_with_conflicting_evidence_remains_held(currency, reference_date, reference_amount, splits):
    from alpha_edge.market.reconcile_daily_dividends_v3 import verify_dividend

    with pytest.raises(LakehouseError):
        verify_dividend(
            "2026-12-03",
            "USD",
            0.05,
            [{"date": reference_date, "currency": currency, "unadjustedValue": reference_amount}],
            splits,
        )


def test_reconcile_accepts_pinned_milan_endpoint(monkeypatch):
    import json

    from alpha_edge.market import reconcile_daily_dividends_v3 as dividends

    aid = "test-milan"
    day = "2026-11-23"
    source = {
        "key": (
            f"{dividends.ROOT}/bronze/eodhd_full_history/v1/runs/{dividends.EODHD_RUN}"
            f"/assets/{dividends.digest(aid.encode())}/objects/dividends.json"
        )
    }
    api_base = "https://cboe.eodhd.com/api"
    records = {
        "eod": [{"date": day, "open": 5, "high": 6, "low": 4, "close": 5, "adjusted_close": 5, "volume": 8}],
        "div": [{"date": day, "currency": "EUR", "value": 0.1, "unadjustedValue": 0.1}],
        "splits": [],
    }
    responses = {}
    for endpoint, rows in records.items():
        raw = json.dumps(rows)
        responses[endpoint] = {"raw_json": raw, "sha256": dividends.digest(raw.encode())}
    manifest = {
        "asset_id": aid,
        "provider_symbol": "TEST.MI",
        "status": "committed",
        "run_id": dividends.EODHD_RUN,
        "schema": "alpha_edge_eodhd_asset_v1",
        "start_inclusive": day,
        "end_exclusive": dividends.END,
        "data": source,
        "provenance": {"api_base": api_base, "mapping_version": "test-version"},
    }
    bundle = {
        "schema": "alpha_edge_eodhd_raw_bundle_v1",
        "asset_id": aid,
        "provider_symbol": "TEST.MI",
        "start_inclusive": day,
        "end_exclusive": dividends.END,
        "api_base": api_base,
        "mapping_version": "test-version",
        "responses": responses,
    }
    monkeypatch.setattr(dividends, "read_json", lambda *_: manifest)
    monkeypatch.setattr(dividends, "verified_bytes", lambda *_: json.dumps(bundle).encode())
    actions = pd.DataFrame({"dividends": [0.1], "currency_original": ["EUR"]}, index=[day])
    assert dividends.reconcile(None, "bucket", aid, actions)["events"][0]["cash"] == 0.1
    manifest["provenance"]["api_base"] = "https://eodhd.com/api"
    with pytest.raises(LakehouseError, match="failed bundle verification"):
        dividends.reconcile(None, "bucket", aid, actions)


def test_reviewed_rounding_requires_exact_event_and_uses_finer_amount():
    from alpha_edge.market import reconcile_daily_dividends_v3 as dividends

    assert len(dividends.ROUNDING_APPROVALS) == 13
    for (aid, day, currency), (yahoo, eodhd) in dividends.ROUNDING_APPROVALS.items():
        rows = [{"date": day, "currency": currency, "unadjustedValue": float(eodhd)}]
        finer = max((yahoo, eodhd), key=lambda amount: len(amount.split(".")[1]))
        assert dividends.verify_dividend(day, currency, float(yahoo), rows, [], asset_id=aid) == float(finer)

    day = "2026-11-24"
    rows = [{"date": day, "currency": "USD", "unadjustedValue": 0.4925}]
    with pytest.raises(LakehouseError, match="cash amount differs"):
        dividends.verify_dividend(day, "USD", 0.493, rows, [], asset_id="unreviewed")


def test_append_uses_reconciled_cash_without_altering_source_dividend(append_case):
    append_case[2].loc[2, "dividends"] = 0.493
    out, _ = adjusted.append_unchanged(*append_case, reconcile_cash=lambda rows: {rows.index[0]: 0.4925})
    assert out.dividends.iloc[-1] == 0.493
    assert out.candidate_cash.iloc[-1] == 0.4925
    assert out.candidate_total_return.iloc[-1] == pytest.approx((1.2 + 0.4925) / 1.1 - 1)


def test_sndk_normalizes_the_audited_price_basis_once(append_case):
    prior, prior_cal, bars, cal, findings = append_case
    days = ["2026-11-18", "2026-11-19", "2026-11-20"]
    for frame in (prior, prior_cal, bars, cal):
        frame["session_date"] = days[: len(frame)]
    bars.loc[1, list(adjusted.OHLC)] /= 8
    bars.loc[1, "volume"] *= 8
    bars.loc[2, list(adjusted.OHLC)] /= 8
    bars.loc[2, "stock_splits"] = 8
    out, _ = adjusted.append_unchanged(*append_case, reviewed_asset=adjusted.SNDK)
    assert out.candidate_close.tolist() == pytest.approx([1 / 8, 1.1 / 8, 1.2 / 8])
    assert out.candidate_total_return.iloc[-1] == pytest.approx(1.2 / 1.1 - 1)
    assert out.stock_splits.iloc[-1] == 8
    assert out.candidate_share_multiplier.iloc[-1] == 1
    bars.loc[1, "volume"] = 7
    changes = {}
    out, _ = adjusted.append_unchanged(*append_case, reviewed_asset=adjusted.SNDK, retained_history_changes=changes)
    assert out.candidate_volume.tolist() == [8, 8, 1]
    assert bars.loc[1, "volume"] == 7
    assert changes["volume"] == ["2026-11-19"]
    bars.loc[1, "close"] *= 1.01
    with pytest.raises(LakehouseError, match="overlap prices"):
        adjusted.append_unchanged(*append_case, reviewed_asset=adjusted.SNDK)


def test_taesa_issuer_amount_is_pinned():
    aid = "EQH6f20baf2d873895c"
    rows = pd.DataFrame({"currency_original": ["BRL"], "dividends": [1.056108]}, index=["2026-11-17"])
    assert adjusted.dividends.reconcile_issuer(aid, rows)["events"][0]["cash"] == 1.05610815696
    rows.iloc[0, 1] = 1.05
    with pytest.raises(LakehouseError, match="cash evidence"):
        adjusted.dividends.reconcile_issuer(aid, rows)


def test_ageas_requires_the_exchange_effective_date():
    aid = "EQH3afde6da8a38972a"
    rows = pd.DataFrame({"currency_original": ["EUR"], "dividends": [1.50]}, index=["2026-12-02"])
    assert adjusted.dividends.reconcile_issuer(aid, rows)["events"][0]["cash"] == 1.50
    rows.index = ["2026-12-03"]
    with pytest.raises(LakehouseError, match="issuer ex-date"):
        adjusted.dividends.reconcile_issuer(aid, rows)


def test_initialize_usdmxn_preserves_quote_basis_and_does_not_bridge_missing_sessions(append_case):
    _, _, bars, calendar, _ = append_case
    bars = bars.assign(
        asset_id=adjusted.USDMXN, provider_symbol="USDMXN=X", currency_original="MXN", provider="yahoo_finance"
    )
    findings = pd.DataFrame({"session_date": ["2026-12-02"], "issue": ["missing_expected_session"]})
    frame, _ = adjusted.initialize_usdmxn(bars, calendar, findings.iloc[:0])
    assert frame.candidate_close.tolist() == bars.close.tolist()
    assert frame.candidate_total_return.iloc[1] == pytest.approx(0.1)
    assert not frame.production_eligible.any()

    with pytest.raises(LakehouseError, match="no eligible consecutive quote returns"):
        adjusted.initialize_usdmxn(bars.iloc[[0, 2]], calendar, findings)
    with pytest.raises(LakehouseError, match="corporate-action"):
        adjusted.initialize_usdmxn(bars.assign(dividends=1.0), calendar, findings)


def test_sbsp3_keeps_the_audited_dividend_for_the_exact_revision(append_case):
    prior, prior_cal, bars, cal, _ = append_case
    day = adjusted.SBSP3_DIVIDEND_SESSION
    for frame in (prior, prior_cal, bars, cal):
        frame.loc[0, "session_date"] = day
    prior.loc[0, "dividends"] = 0.749866
    bars.loc[0, "dividends"] = 0.749856
    changes = {}
    out, _ = adjusted.append_unchanged(
        *append_case, reviewed_asset=adjusted.SBSP3, retained_history_changes=changes
    )
    assert out.loc[0, "dividends"] == 0.749866
    assert changes == {"dividends": [day]}
    bars.loc[0, "dividends"] = 0.74
    with pytest.raises(LakehouseError, match="Historical Bronze evidence changed"):
        adjusted.append_unchanged(*append_case, reviewed_asset=adjusted.SBSP3)


def test_embj_restarts_returns_after_the_quarantined_split(append_case):
    prior, prior_cal, bars, cal, _ = append_case
    for frame in (prior, prior_cal, bars, cal):
        frame.loc[:1, "session_date"] = ["2026-11-13", adjusted.EMBJ_INCOMPLETE_SESSION]
    prior.loc[1, "historical_quarantine"] = True
    for frame in (prior, bars):
        frame.loc[1, "close"] = float("nan")
        frame.loc[1, "stock_splits"] = 4.0
    out, _ = adjusted.append_unchanged(*append_case, reviewed_asset=adjusted.EMBJ)
    assert out.loc[1, "historical_quarantine"]
    assert out.loc[2, "candidate_residual_boundary_review"]
    assert pd.isna(out.loc[2, "candidate_total_return"])
    with pytest.raises(LakehouseError, match="quarantined tail"):
        adjusted.append_unchanged(*append_case)


def test_pinfra_uses_declared_usd_cash_and_published_mxn_rate():
    rows = pd.DataFrame({"currency_original": ["MXN"], "dividends": [2.6483943]}, index=["2026-11-17"])
    event = adjusted.dividends.reconcile_issuer(adjusted.dividends.PINFRA, rows)["events"][0]
    assert event["cash"] == pytest.approx(0.13345369825 * 18.5525)
    assert event["conversion"]["declared_currency"] == "USD"
    rows.loc["2026-11-17", "dividends"] = 2.50
    with pytest.raises(LakehouseError, match="reviewed issuer cash evidence"):
        adjusted.dividends.reconcile_issuer(adjusted.dividends.PINFRA, rows)


def test_gmexico_stock_dividend_is_applied_once(append_case):
    prior, prior_cal, bars, cal, _ = append_case
    days = ["2026-11-18", "2026-11-19", "2026-11-20"]
    for frame in (prior, prior_cal, bars, cal):
        frame["session_date"] = days[: len(frame)]
    ratio = 195 / 194
    bars.loc[1:, list(adjusted.OHLC)] /= ratio
    bars.loc[2, "stock_splits"] = ratio
    out, _ = adjusted.append_unchanged(*append_case, reviewed_asset=adjusted.GMEXICO)
    assert out.candidate_close.tolist() == pytest.approx([1 / ratio, 1.1 / ratio, 1.2 / ratio])
    assert out.candidate_total_return.iloc[-1] == pytest.approx(1.2 / 1.1 - 1)
    assert out.candidate_share_multiplier.iloc[-1] == 1
