"""Carry forward audited corporate-action decisions for unchanged Bronze history."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from alpha_edge.market import reconcile_daily_dividends_v3 as dividends
from alpha_edge.market.build_silver_adjusted_v3 import OHLC, calculate_candidate_returns
from alpha_edge.market.ingest_bronze_incremental import REVISION_FIELDS
from alpha_edge.market.lakehouse_v3.storage import (
    LakehouseError,
    digest,
    json_bytes,
    parquet_bytes,
    put_immutable,
    put_json,
    read_object,
    verified_bytes,
    verified_frame,
)
from alpha_edge.market.prepare_daily_silver_v3 import SCOPE
from alpha_edge.market.yahoo_ticker_transitions import for_record

RETAINED_HISTORY_FIELDS = ("adj_close", "volume")
SNDK = "EQH154134d17c0b8987"
SNDK_SPLIT_DATE = "2026-11-20"
SNDK_SPLIT_FACTOR = 8
GMEXICO = "EQH81614261476da589"
CASK = "EQH04fee7d605d3a75a"
SHARE_BASIS = {
    SNDK: (
        SNDK_SPLIT_DATE,
        SNDK_SPLIT_FACTOR,
        "https://www.sec.gov/Archives/edgar/data/2023554/000162828026075127/sndk-20261119.htm",
    ),
    GMEXICO: ("2026-11-20", 195 / 194, "https://www.bmv.com.mx/docs-pub/derechos/derechos_1601364_1.pdf"),
}
EMBJ = "EQH33cf880a869687fe"
EMBJ_INCOMPLETE_SESSION = "2026-11-16"
SBSP3 = "EQH311320639586344c"
SBSP3_DIVIDEND_SESSION = "2026-11-11"
USDMXN = "EQHfe3deccbdb24afee"


def _candidate_rows(bars, calendar, cash, observed_dividends):
    for column in (*OHLC, "volume"):
        bars[f"candidate_{column}"] = pd.to_numeric(bars[column], errors="raise")
    return bars.assign(
        candidate_cash=cash,
        candidate_share_multiplier=1.0,
        candidate_spin_reference=0.0,
        candidate_spin_actual=0.0,
        candidate_provisional=False,
        candidate_volume_estimated=False,
        candidate_session_calendar_provisional=False,
        candidate_expected_session=calendar.is_expected_session.eq(True),
        candidate_origin="bronze",
        correction_sources=pd.Series("", index=bars.index).mask(observed_dividends.ne(0), "reconciled_cash_dividend"),
        candidate_residual_boundary_review=False,
        candidate_residual_cash_review=False,
        historical_quarantine=False,
        production_eligible=False,
    )


def initialize_usdmxn(bars, calendar, findings):
    """Build the first adjusted quote candidate from the pinned Yahoo replay."""
    bars = bars.set_index("session_date").sort_index()
    calendar = calendar.set_index("session_date").sort_index()
    if (
        bars.empty
        or not bars.index.is_unique
        or not calendar.index.is_unique
        or not bars.index.isin(calendar.index).all()
        or not bars.asset_id.eq(USDMXN).fillna(False).all()
        or not bars.provider_symbol.eq("USDMXN=X").fillna(False).all()
        or not bars.currency_original.eq("MXN").fillna(False).all()
        or not bars.provider.eq("yahoo_finance").fillna(False).all()
    ):
        raise LakehouseError("USD/MXN baseline identity or calendar coverage could not be verified")
    actions = bars[["dividends", "stock_splits"]].apply(pd.to_numeric, errors="coerce")
    if not actions.eq(0).fillna(False).all().all():
        raise LakehouseError("USD/MXN baseline contains unexpected or missing corporate-action fields")
    session_rows = calendar.loc[bars.index]
    frame = _candidate_rows(bars, session_rows, actions.dividends, actions.dividends)
    expected = frame.candidate_expected_session
    eligible = session_rows.ohlc_eligible.eq(True) & ~session_rows.calendar_exception_review.eq(True)
    calculate_candidate_returns(frame, calendar, findings, expected, eligible, residual_decisions=True)
    if not frame.candidate_total_return.notna().any():
        raise LakehouseError("USD/MXN baseline has no eligible consecutive quote returns")
    return frame.reset_index(), calendar.reset_index()


def append_unchanged(
    prior,
    prior_calendar,
    bars,
    calendar,
    findings,
    *,
    retained_history_changes=None,
    reconcile_cash=None,
    reviewed_asset=None,
):
    """Carry forward accepted rows; stop if older evidence or the action basis changed."""
    prior = prior.set_index("session_date").sort_index()
    bars = bars.set_index("session_date").sort_index()
    calendar = calendar.set_index("session_date").sort_index()
    prior_calendar = prior_calendar.set_index("session_date").sort_index()
    transition = for_record({"asset_id": bars.asset_id.iloc[-1], "yahoo_ticker": bars.provider_symbol.iloc[-1]})
    if transition is not None and transition.hold_return:
        prior = prior.loc[prior.index < transition.effective]
        if prior.empty:
            raise LakehouseError("Missing audited history before the quote-basis transition")
    if reviewed_asset == "EQH3ed12a76f622ff34":
        day = dividends.ISSUER_DIVIDENDS[reviewed_asset][0]
        if prior.index.max() == day and day in bars.index:
            unchanged = [field for field in REVISION_FIELDS if field not in ("adj_close", "dividends", "volume")]
            try:
                pd.testing.assert_frame_equal(
                    prior.loc[[day], unchanged], bars.loc[[day], unchanged], check_dtype=False, check_exact=True
                )
            except AssertionError as exc:
                raise LakehouseError("HZN ex-date has changes beyond the reviewed dividend") from exc
            if prior.loc[day, "dividends"] != 0 or prior.loc[day, "candidate_cash"] != 0:
                raise LakehouseError("HZN audited ex-date already contains cash")
            prior = prior.loc[prior.index < day]
    boundary = prior.index.max()
    raw_prior = prior.loc[prior.candidate_origin.ne("manual_observation")]
    prefix = bars.loc[bars.index <= boundary].copy()
    fields = [*REVISION_FIELDS, "provider_symbol", "asset_id"]
    comparison = raw_prior[fields].copy()
    if transition is not None and not transition.hold_return:
        # The prior snapshot may have attributed the same bars to the retired ticker.
        relabeled = (comparison.index >= transition.effective) & comparison.provider_symbol.eq(transition.predecessor)
        comparison.loc[relabeled, "provider_symbol"] = transition.successor
    share_basis = SHARE_BASIS.get(reviewed_asset)
    if share_basis:
        split_date, split_factor, _ = share_basis
        symbol = bars.provider_symbol.iloc[-1]
        if boundary >= split_date or prefix.empty or not comparison.index.equals(prefix.index):
            raise LakehouseError(f"{symbol} overlap does not span the reviewed pre-split history")
        price_fields = list(OHLC)
        revised = comparison[price_fields].ne(prefix[price_fields]).any(axis=1)
        if not revised.iloc[-1] or (~revised & revised.cummax()).any():
            raise LakehouseError(f"{symbol} revised share basis is not a continuous overlap through the anchor")
        expected_prices = comparison.loc[revised, price_fields] / split_factor
        if not np.allclose(expected_prices, prefix.loc[revised, price_fields], rtol=2e-7, atol=1e-8):
            raise LakehouseError(f"{symbol} overlap prices do not reconcile to the confirmed split factor")
        # Price-basis evidence establishes the split. Historical volume comes from the
        # audited baseline and is rescaled below; vendor volume revisions are retained in Bronze.
        comparison.loc[revised, price_fields] = prefix.loc[revised, price_fields]

    if reviewed_asset == CASK and comparison.index.equals(prefix.index):
        # The pinned replay backfilled Yahoo metadata and revised historical bars.
        # Keep the audited adjustment and its inputs, including the unchanged anchor close.
        reviewed_days = prefix.index[(prefix.index >= "2026-11-02") & (prefix.index <= "2026-11-13")]
        if boundary == "2026-11-13" and comparison.at[boundary, "close"] == prefix.at[boundary, "close"]:
            for field in (*OHLC, "source_timestamp", "source_timezone"):
                old, new = comparison.loc[reviewed_days, field], prefix.loc[reviewed_days, field]
                changed = ~(old.eq(new).fillna(False) | (old.isna() & new.isna()))
                if changed.any():
                    prefix.loc[reviewed_days, field] = old
                    if retained_history_changes is not None:
                        retained_history_changes[field] = changed.index[changed].tolist()

    if reviewed_asset == EMBJ and EMBJ_INCOMPLETE_SESSION in prefix.index:
        day = EMBJ_INCOMPLETE_SESSION
        incomplete_fields = ["open", "high", "low"]
        if prefix.loc[day, incomplete_fields].isna().all() and prefix.loc[day, "volume"] == 0:
            kept = comparison.loc[day, incomplete_fields]
            if kept.notna().all() and (kept > 0).all() and comparison.loc[day, "volume"] > 0:
                prefix.loc[day, incomplete_fields] = kept
                if retained_history_changes is not None:
                    retained_history_changes.update({field: [day] for field in incomplete_fields})

    if reviewed_asset == SBSP3:
        day = SBSP3_DIVIDEND_SESSION
        # The pinned replay revised one previously audited cash observation.
        if day in comparison.index and day in prefix.index:
            if comparison.at[day, "dividends"] == 0.749866 and prefix.at[day, "dividends"] == 0.749856:
                prefix.at[day, "dividends"] = comparison.at[day, "dividends"]
                if retained_history_changes is not None:
                    retained_history_changes["dividends"] = [day]

    try:
        strict_fields = [field for field in fields if field not in RETAINED_HISTORY_FIELDS]
        pd.testing.assert_frame_equal(
            comparison[strict_fields], prefix[strict_fields], check_dtype=False, check_exact=True
        )
    except AssertionError as exc:
        raise LakehouseError("Historical Bronze evidence changed and requires an updated adjustment approval") from exc

    if retained_history_changes is not None:
        for field in RETAINED_HISTORY_FIELDS:
            old, new = comparison[field], prefix[field]
            unchanged = old.eq(new).fillna(False) | (old.isna() & new.isna())
            if not unchanged.all():
                retained_history_changes[field] = unchanged.index[~unchanged].tolist()

    suffix = bars.loc[bars.index > boundary].copy()
    existing_calendar = prior_calendar.loc[prior_calendar.index <= boundary]
    if suffix.empty:
        return prior.reset_index(), existing_calendar.reset_index()
    actions = suffix[["dividends", "stock_splits"]].apply(pd.to_numeric, errors="raise")
    if share_basis:
        if split_date not in actions.index or actions.loc[split_date, "stock_splits"] != split_factor:
            raise LakehouseError(f"{symbol} split row does not match the confirmed effective session and ratio")
        actions.loc[split_date, "stock_splits"] = 0
        price_fields = [f"candidate_{field}" for field in OHLC]
        price_fields += ["candidate_cash", "candidate_spin_actual", "candidate_spin_reference"]
        prior[price_fields] = prior[price_fields] / split_factor
        prior["candidate_volume"] = prior.candidate_volume * split_factor
    if (
        actions.isna().any().any()
        or actions.stock_splits.ne(0).any()
        or (reconcile_cash is None and actions.dividends.ne(0).any())
    ):
        raise LakehouseError("New corporate action requires review")
    if not suffix.currency_original.eq(raw_prior.currency_original.iloc[-1]).all():
        raise LakehouseError("New quote currency requires review")
    new_calendar = calendar.loc[suffix.index]
    if new_calendar.calendar_exception_review.eq(True).any():
        raise LakehouseError("New calendar exception requires review")
    restart_after_quarantine = (
        prior.historical_quarantine.iloc[-1]
        and reviewed_asset == EMBJ
        and boundary == EMBJ_INCOMPLETE_SESSION
        and prefix.at[boundary, "stock_splits"] == 4.0
        and pd.isna(prefix.at[boundary, "close"])
    )
    if prior.historical_quarantine.iloc[-1] and not restart_after_quarantine:
        raise LakehouseError("Cannot automatically extend a quarantined tail")

    cash = actions.dividends.astype(float)
    cash_dates = cash.index[cash.ne(0)]
    if not cash_dates.empty:
        if not new_calendar.loc[cash_dates, "is_expected_session"].eq(True).all():
            raise LakehouseError("New dividend falls outside the approved session calendar")
        evidence = reconcile_cash(suffix.loc[cash_dates].assign(dividends=cash.loc[cash_dates]))
        if evidence is not None:
            cash.loc[cash_dates] = [evidence[day] for day in cash_dates]

    suffix = _candidate_rows(suffix, new_calendar, cash, actions.dividends)
    if transition is not None and transition.hold_return:
        boundary_rows = suffix.index[(suffix.index >= transition.effective) & suffix.candidate_expected_session]
        if not boundary_rows.empty:
            suffix.loc[boundary_rows[0], "candidate_residual_boundary_review"] = True
    if restart_after_quarantine:
        expected_suffix = suffix.index[suffix.candidate_expected_session]
        if expected_suffix.empty:
            raise LakehouseError("EMBJ has no expected session after the quarantined split")
        suffix.loc[expected_suffix[0], "candidate_residual_boundary_review"] = True
        suffix.loc[expected_suffix[0], "correction_sources"] = "restart_after_quarantined_split"
    frame = pd.concat([prior, suffix], sort=False)
    frame["session_date"] = frame.index
    cal = pd.concat([existing_calendar, new_calendar])
    expected = frame.candidate_expected_session.eq(True)
    eligible = (
        cal.ohlc_eligible.reindex(frame.index).eq(True)
        | frame.candidate_origin.eq("manual_observation")
        | frame.correction_sources.str.contains("spin_off_quote_basis", regex=False)
    )
    calculate_candidate_returns(
        frame, cal, findings, expected, eligible, residual_decisions=True, preserve_returns_through=boundary
    )
    new = frame.index > boundary
    frame.loc[new, "candidate_return_review_required"] = expected & frame.candidate_total_return.isna()
    frame.loc[new, "candidate_unavailable_factor"] = expected & frame.candidate_adjustment_factor.isna()
    frame.loc[new, "candidate_large_return_review"] = frame.candidate_total_return.abs().gt(0.30)
    frame.loc[new, "candidate_adjusted_volume"] = frame.candidate_volume
    return frame.reset_index(drop=True), cal.reset_index()


def build(s3, bucket, sessions_ref, audit_ref, workers):
    audit = json.loads(verified_bytes(s3, bucket, audit_ref))
    if (
        audit.get("schema") != "alpha_edge_aea94_consolidated_audit_v1"
        or audit.get("audit_pass") is not True
        or audit.get("failures") != []
    ):
        raise LakehouseError("Expected a passing consolidated adjustment audit")
    prior = json.loads(verified_bytes(s3, bucket, audit["plan"]))
    sessions = json.loads(verified_bytes(s3, bucket, sessions_ref))
    prior_assets = {asset["asset_id"]: asset for asset in prior["assets"]}
    reconcile_dividends = (
        sessions_ref["sha256"] == dividends.SESSION_SHA256 and audit_ref["sha256"] == dividends.AUDIT_SHA256
    )
    root = f"{SCOPE}/adjusted/{digest(json_bytes([sessions_ref, audit_ref]))}"

    def save(key, frame):
        payload = parquet_bytes(frame)
        return put_immutable(
            s3,
            bucket,
            f"{key}-{digest(payload)}.parquet",
            payload,
            content_type="application/vnd.apache.parquet",
            scope=SCOPE,
        )

    def process(asset):
        aid = asset["asset_id"]
        key = f"{root}/assets/{digest(aid.encode())}"
        checkpoint = read_object(s3, bucket, f"{key}/manifest.json", optional=True)
        if checkpoint is not None:
            row = json.loads(checkpoint[0])
            for name in ("output", "calendar"):
                verified_bytes(s3, bucket, row[name])
            return row, None
        initialize_baseline = reconcile_dividends and aid == USDMXN and aid not in prior_assets
        if aid not in prior_assets and not initialize_baseline:
            return None, {"asset_id": aid, "reason": "Missing audited adjusted history"}
        base, current = prior_assets.get(aid), asset["outputs"]
        retained_history_changes = {}
        dividend_evidence = {}

        def reconcile_cash(rows):
            if aid in dividends.ISSUER_DIVIDENDS:
                dividend_evidence.update(dividends.reconcile_issuer(aid, rows))
            else:
                dividend_evidence.update(dividends.reconcile(s3, bucket, aid, rows))
            return {event["session_date"]: event["cash"] for event in dividend_evidence["events"]}

        try:
            session_frames = [verified_frame(s3, bucket, current[name]) for name in ("bars", "calendar", "findings")]
            if initialize_baseline:
                frame, cal = initialize_usdmxn(*session_frames)
            else:
                frame, cal = append_unchanged(
                    verified_frame(s3, bucket, base["output"]),
                    verified_frame(s3, bucket, base["calendar"]),
                    *session_frames,
                    retained_history_changes=retained_history_changes,
                    reconcile_cash=reconcile_cash if reconcile_dividends else None,
                    reviewed_asset=aid if reconcile_dividends else None,
                )
        except LakehouseError as exc:
            return None, {"asset_id": aid, "reason": str(exc)}
        result = {
            "asset_id": aid,
            "bronze_data": asset["bronze_data"],
            "output": save(f"{key}/adjusted", frame),
            "calendar": save(f"{key}/calendar", cal),
            "candidate_rows": len(frame),
        }
        if initialize_baseline:
            result["initialized_fx_baseline"] = {"quote": "MXN per USD", "session_inputs": current}
        if retained_history_changes:
            result["retained_audited_history"] = {
                "baseline": base["output"],
                "revised_bars": current["bars"],
                "fields": retained_history_changes,
            }
        if reconcile_dividends and aid in SHARE_BASIS:
            split_date, split_factor, issuer_filing = SHARE_BASIS[aid]
            result["reconciled_share_basis"] = {
                "effective_session": split_date,
                "ratio": split_factor,
                "historical_volume": "audited_volume_rescaled_to_post_split_basis",
                "issuer_filing": issuer_filing,
                "baseline": base["output"],
                "current": current["bars"],
            }
        if dividend_evidence:
            result["reconciled_cash_dividends"] = dividend_evidence
        put_json(s3, bucket, f"{key}/manifest.json", result)
        return result, None

    adjusted, reviews = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (row, review) in enumerate(pool.map(process, sessions["assets"]), 1):
            if review:
                reviews.append(review)
            else:
                adjusted.append(row)
            if index % 100 == 0:
                print(
                    f"[silver-adjusted] {index}/{len(sessions['assets'])} prepared={len(adjusted)} held={len(reviews)}",
                    flush=True,
                )
    if reviews:
        evidence = {"sessions": sessions_ref, "approval": audit_ref, "reviews": reviews}
        ref = put_json(s3, bucket, f"{root}/review-{digest(json_bytes(evidence))}.json", evidence)
        return {
            "state": "review_required",
            "prepared": len(adjusted),
            "held": len(reviews),
            "reconciled_dividend_assets": sum("reconciled_cash_dividends" in row for row in adjusted),
            "retained_audited_history_assets": sum("retained_audited_history" in row for row in adjusted),
            "receipt": ref,
            "first_reviews": reviews[:10],
        }
    report = {
        "schema": "alpha_edge_daily_adjusted_plan_v1",
        "bronze_replay": sessions["bronze_replay"],
        "sessions": sessions_ref,
        "approval": audit_ref,
        "assets": adjusted,
    }
    return {"state": "candidate_written", "manifest": put_json(s3, bucket, f"{root}/manifest.json", report)}
