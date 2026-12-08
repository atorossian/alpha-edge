"""No real Yahoo/AWS. Prove incremental Bronze reads S3 state and NEVER asks period=max."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from threading import Barrier

import boto3
import pandas as pd
import pytest
from moto import mock_aws

from alpha_edge.market import ingest_bronze_full_history as full
from alpha_edge.market import ingest_bronze_incremental as inc
from alpha_edge.market.ingest_bronze_full_history import BronzeIngestError


@pytest.fixture(autouse=True)
def frozen_utc_clock(monkeypatch):
    """Future end-exclusive test dates must not depend on CI's actual date."""

    class TestClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 11, 30, tzinfo=timezone.utc).astimezone(tz or timezone.utc)

    monkeypatch.setattr(inc, "datetime", TestClock)


BUCKET = "alpha-edge-algo"
FINGERPRINT = "a" * 64
BASE_RUN = "bronze-base-20261117"
DAILY_RUN = "bronze-day-20261118"


def _raw_csv(records):
    import csv

    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue().encode("utf-8")


@pytest.fixture
def s3():
    with mock_aws():
        s3 = boto3.client("s3", region_name="eu-west-1")
        s3.create_bucket(Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": "eu-west-1"})
        yield s3


@pytest.fixture
def prepared(s3):
    rows = [
        {
            "asset_id": "EQH-SPY",
            "row_id": "id-spy",
            "ticker": "SPY",
            "yahoo_ticker": "SPY",
            "currency": "USD",
            "include": "1",
        },
        {
            "asset_id": "EQH-HZN",
            "row_id": "id-hzn",
            "ticker": "BKH",
            "yahoo_ticker": "HZN",
            "currency": "USD",
            "include": "1",
        },
        {
            "asset_id": "EQH-OLD",
            "row_id": "id-old",
            "ticker": "OLD",
            "yahoo_ticker": "OLD",
            "currency": "USD",
            "include": "0",
        },
    ]
    sources = {
        "universe.csv": _raw_csv(rows),
        "universe_overrides.csv": _raw_csv(
            [{"target_row_id": "id-hzn", "ticker": "BKH", "yahoo_ticker": "HZN", "lock_yahoo_ticker": "1"}]
        ),
        "asset_excluded.csv": _raw_csv([{"target_row_id": "id-old", "ticker": "OLD", "reason": "excluded"}]),
        "ingest_force_refresh.csv": _raw_csv([{"ticker": "SPY"}]),
        "universe_manual_additions.csv": _raw_csv([{"ticker": "SPY"}]),
    }
    metadata = {k: {"bytes": len(v), "sha256": full._digest(v)} for k, v in sources.items()}
    fingerprint = full._digest(full._json_bytes(metadata))
    for filename, blob in sources.items():
        s3.put_object(
            Bucket=BUCKET,
            Key=f"{full.SNAPSHOT_ROOT}/{fingerprint}/{filename}",
            Body=blob,
            Metadata={"sha256": full._digest(blob), "source-git-commit": "a" * 40},
        )
    return s3, fingerprint, rows


def _bars(asset_id, symbol, batch_id, dates):
    timestamps = pd.to_datetime(dates, utc=True)
    return pd.DataFrame(
        {
            "asset_id": [asset_id] * len(dates),
            "provider_symbol": [symbol] * len(dates),
            "session_date": list(dates),
            "source_timestamp": timestamps.astype(str),
            "source_timezone": ["UTC"] * len(dates),
            "currency_original": ["USD"] * len(dates),
            "open": [101.0] * len(dates),
            "high": [102.0] * len(dates),
            "low": [99.0] * len(dates),
            "close": [101.0] * len(dates),
            "adj_close": [100.0] * len(dates),
            "volume": [1.0] * len(dates),
            "dividends": [0.0] * len(dates),
            "stock_splits": [0.0] * len(dates),
            "ingestion_batch_id": [batch_id] * len(dates),
        }
    )


def _baseline(s3, fingerprint, monkeypatch, *, assets=("SPY", "BKH"), run_id=BASE_RUN):
    def fake_history(asset_id, symbol, *, full_history, end, start, batch_id, **_):
        assert full_history is True
        assert start is None
        return _bars(asset_id, symbol, batch_id, ["2026-11-12", "2026-11-13", "2026-11-16"]), {}

    monkeypatch.setattr(full, "acquire_yahoo_bars", fake_history)
    result = full.ingest(
        s3,
        BUCKET,
        fingerprint=fingerprint,
        run_id=run_id,
        end="2026-11-17",
        execute=True,
        only=list(assets),
        retry_count=0,
        pause_seconds=0,
    )
    assert result["failed"] == 0


def test_incremental_acquires_only_missing_dates_plus_overlap(prepared, monkeypatch, capsys):
    s3, fingerprint, rows = prepared
    _baseline(s3, fingerprint, monkeypatch)
    calls = []

    def fetch(asset_id, symbol, *, start, end, full_history, batch_id, **_kwargs):
        calls.append((asset_id, symbol, start, end, full_history))
        assert full_history is False
        assert start is not None
        assert start == "2026-11-11"
        assert end == "2026-11-18"
        return _bars(asset_id, symbol, batch_id, ["2026-11-12", "2026-11-13", "2026-11-16", "2026-11-17"]), {
            "start": start,
            "full_history_requested": False,
        }

    monkeypatch.setattr(inc, "acquire_yahoo_bars", fetch)
    result = inc.ingest(
        s3,
        BUCKET,
        fingerprint=fingerprint,
        run_id=DAILY_RUN,
        parent_run_id=BASE_RUN,
        end="2026-11-18",
        overlap_days=5,
        max_staleness_days=60,
        execute=True,
        only=["SPY", "BKH"],
        retry_count=0,
        pause_seconds=0,
        progress_every=1,
    )
    assert result["succeeded"] == 2
    assert result["failed"] == 0
    assert len(calls) == 2
    assert all(call[4] is False for call in calls)
    assert inc.verify(s3, BUCKET, fingerprint=fingerprint, run_id=DAILY_RUN)["state"] == "pass"
    assert "date-window ONLY" in capsys.readouterr().out
    sample = next(a for a in rows if a["ticker"] == "SPY")
    manifest = inc._incremental_commit(
        s3,
        BUCKET,
        DAILY_RUN,
        {
            "asset_id": sample["asset_id"],
            "yahoo_ticker": "SPY",
        },
        verify_hash=True,
    )
    assert manifest["start_inclusive"] == "2026-11-11"
    assert manifest["baseline_run_id"] == BASE_RUN
    assert manifest["validation"]["new_rows_since_baseline"] == 1
    assert manifest["validation"]["overlap_rows"] == 3


def test_resume_skips_committed_assets_without_yahoo_call(prepared, monkeypatch):
    s3, fingerprint, _ = prepared
    _baseline(s3, fingerprint, monkeypatch, assets=("SPY",))
    calls = []

    def fetch(asset_id, symbol, *, batch_id, **_kwargs):
        calls.append(symbol)
        return _bars(asset_id, symbol, batch_id, ["2026-11-16", "2026-11-17"]), {}

    monkeypatch.setattr(inc, "acquire_yahoo_bars", fetch)
    kwargs = dict(
        fingerprint=fingerprint,
        run_id=DAILY_RUN,
        parent_run_id=BASE_RUN,
        end="2026-11-18",
        only=["SPY"],
        execute=True,
        retry_count=0,
        pause_seconds=0,
    )
    first = inc.ingest(s3, BUCKET, **kwargs)
    second = inc.ingest(s3, BUCKET, **kwargs)
    assert first["succeeded"] == 1
    assert second["succeeded"] == 0
    assert second["already_committed"] == 1
    assert calls == ["SPY"]


def test_missing_parent_history_fails_without_falling_back_to_full_history(prepared, monkeypatch):
    s3, fingerprint, _ = prepared
    _baseline(s3, fingerprint, monkeypatch, assets=("SPY",))
    calls = []
    monkeypatch.setattr(inc, "acquire_yahoo_bars", lambda *a, **k: calls.append(a))
    result = inc.ingest(
        s3,
        BUCKET,
        fingerprint=fingerprint,
        run_id=DAILY_RUN,
        parent_run_id=BASE_RUN,
        end="2026-11-18",
        only=["BKH"],
        execute=True,
        pause_seconds=0,
        retry_count=0,
    )
    assert result["failed"] == 1
    assert "No baseline" in result["failure_details"][0]["error"]
    assert calls == []


def test_next_day_finds_last_committed_delta_in_parent_lineage(prepared, monkeypatch):
    s3, fingerprint, _ = prepared
    _baseline(s3, fingerprint, monkeypatch, assets=("SPY",))

    def fetch(asset_id, symbol, *, batch_id, start, end, **_kwargs):
        assert start is not None
        if batch_id == DAILY_RUN:
            assert start == "2026-11-06"
            dates = ["2026-11-13", "2026-11-16", "2026-11-17"]
        else:
            assert start == "2026-11-07"
            dates = ["2026-11-16", "2026-11-17", "2026-11-18"]
        return _bars(asset_id, symbol, batch_id, dates), {}

    monkeypatch.setattr(inc, "acquire_yahoo_bars", fetch)
    first = inc.ingest(
        s3,
        BUCKET,
        fingerprint=fingerprint,
        run_id=DAILY_RUN,
        parent_run_id=BASE_RUN,
        end="2026-11-18",
        only=["SPY"],
        overlap_days=10,
        execute=True,
        retry_count=0,
        pause_seconds=0,
    )
    assert first["failed"] == 0
    second = inc.ingest(
        s3,
        BUCKET,
        fingerprint=fingerprint,
        run_id="bronze-day-20261119",
        parent_run_id=DAILY_RUN,
        end="2026-11-19",
        only=["SPY"],
        overlap_days=10,
        execute=True,
        retry_count=0,
        pause_seconds=0,
    )
    assert second["failed"] == 0


def test_stale_baseline_refuses_unbounded_query(prepared, monkeypatch):
    s3, fingerprint, _ = prepared
    _baseline(s3, fingerprint, monkeypatch, assets=("SPY",))
    called = []
    monkeypatch.setattr(inc, "acquire_yahoo_bars", lambda *a, **k: called.append(a))
    result = inc.ingest(
        s3,
        BUCKET,
        fingerprint=fingerprint,
        run_id="bronze-stale-run",
        parent_run_id=BASE_RUN,
        end="2026-11-30",
        only=["SPY"],
        max_staleness_days=10,
        overlap_days=5,
        execute=True,
        retry_count=0,
        pause_seconds=0,
    )
    assert result["failed"] == 1
    assert "Stale baseline" in result["failure_details"][0]["error"]
    assert called == []


def test_no_historical_period_parameter_on_any_incremental_request(prepared, monkeypatch):
    s3, fingerprint, _ = prepared
    _baseline(s3, fingerprint, monkeypatch, assets=("SPY",))

    def spy(*args, **kwargs):
        assert kwargs.get("full_history") is False
        assert kwargs.get("start") is not None
        assert "period" not in kwargs
        return _bars(args[0], args[1], kwargs["batch_id"], ["2026-11-16", "2026-11-17"]), {}

    monkeypatch.setattr(inc, "acquire_yahoo_bars", spy)
    result = inc.ingest(
        s3,
        BUCKET,
        fingerprint=fingerprint,
        run_id=DAILY_RUN,
        parent_run_id=BASE_RUN,
        end="2026-11-18",
        only=["SPY"],
        execute=True,
        retry_count=0,
        pause_seconds=0,
    )
    assert result["succeeded"] == 1


def test_incremental_run_config_is_immutable(prepared, monkeypatch):
    s3, fingerprint, _ = prepared
    _baseline(s3, fingerprint, monkeypatch, assets=("SPY",))
    kwargs = dict(
        fingerprint=fingerprint,
        run_id=DAILY_RUN,
        parent_run_id=BASE_RUN,
        end="2026-11-18",
        only=["SPY"],
        execute=True,
        retry_count=0,
        pause_seconds=0,
    )
    monkeypatch.setattr(
        inc,
        "acquire_yahoo_bars",
        lambda asset_id, symbol, *, batch_id, **_: (
            _bars(asset_id, symbol, batch_id, ["2026-11-16", "2026-11-17"]),
            {},
        ),
    )
    assert inc.ingest(s3, BUCKET, **kwargs)["failed"] == 0
    with pytest.raises(BronzeIngestError, match="different immutable configuration"):
        inc.ingest(s3, BUCKET, **{**kwargs, "overlap_days": 4})


def test_older_parent_full_history_symbol_collision_fails_closed(prepared, monkeypatch):
    s3, fingerprint, _ = prepared
    _baseline(s3, fingerprint, monkeypatch, assets=("BKH",))
    wrong = {"asset_id": "EQH-HZN", "yahoo_ticker": "OLD_SYMBOL"}
    with pytest.raises(BronzeIngestError, match="Incompatible|incompatible"):
        inc._find_parent(s3, BUCKET, BASE_RUN, wrong)


def test_bounded_request_respects_end_exclusive():
    prior = {"validation": {"last_session": "2026-11-16"}}
    start, baseline = inc._window(prior, end="2026-11-18", overlap_days=7, max_staleness_days=60)
    assert start == "2026-11-09"
    assert baseline == "2026-11-16"
    with pytest.raises(BronzeIngestError, match="not before"):
        inc._window(prior, end="2026-11-16", overlap_days=7, max_staleness_days=60)


def test_split_baseline_dry_run_and_partial_retry(prepared, monkeypatch):
    s3, fingerprint, _ = prepared
    fallback = "bronze-hzn-baseline-20261117"
    _baseline(s3, fingerprint, monkeypatch, assets=("SPY",))
    _baseline(s3, fingerprint, monkeypatch, assets=("BKH",), run_id=fallback)
    calls = []

    def fetch(asset_id, symbol, *, batch_id, **_):
        days = ["2026-11-16", "2026-11-17"]
        if symbol == "HZN" and symbol not in calls:
            days.append("2026-11-18")  # End is exclusive.
        calls.append(symbol)
        return _bars(asset_id, symbol, batch_id, days), {}

    monkeypatch.setattr(inc, "acquire_yahoo_bars", fetch)
    kwargs = dict(
        fingerprint=fingerprint,
        run_id=DAILY_RUN,
        parent_run_id=BASE_RUN,
        fallback_parent_run_ids=(fallback,),
        end="2026-11-18",
        retry_count=0,
        pause_seconds=0,
    )
    run_prefix = f"{inc.INCREMENTAL_ROOT}/runs/{DAILY_RUN}/"
    plan = inc.ingest(s3, BUCKET, **kwargs)
    assert plan["failed"] == 0
    assert {row["provider_symbol"]: row["baseline_run_id"] for row in plan["planned"]} == {
        "SPY": BASE_RUN,
        "HZN": fallback,
    }
    assert calls == []
    assert s3.list_objects_v2(Bucket=BUCKET, Prefix=run_prefix)["KeyCount"] == 0

    first = inc.ingest(s3, BUCKET, **kwargs, execute=True)
    assert (first["succeeded"], first["failed"]) == (1, 1)
    assert "outside the requested window" in first["failure_details"][0]["error"]
    assert inc.verify(s3, BUCKET, fingerprint=fingerprint, run_id=DAILY_RUN)["missing"] == 1

    next_day = inc.ingest(
        s3,
        BUCKET,
        fingerprint=fingerprint,
        run_id="bronze-day-20261119",
        parent_run_id=DAILY_RUN,
        end="2026-11-19",
    )
    assert {row["provider_symbol"]: row["baseline_run_id"] for row in next_day["planned"]} == {
        "SPY": DAILY_RUN,
        "HZN": fallback,
    }

    resumed = inc.ingest(s3, BUCKET, **kwargs, execute=True)
    assert (resumed["succeeded"], resumed["already_committed"], resumed["failed"]) == (1, 1, 0)
    assert sorted(calls[:2]) == ["HZN", "SPY"]
    assert calls[2:] == ["HZN"]
    assert inc.verify(s3, BUCKET, fingerprint=fingerprint, run_id=DAILY_RUN)["state"] == "pass"


def test_fallback_does_not_hide_corrupt_primary_commit(prepared, monkeypatch):
    s3, fingerprint, _ = prepared
    fallback = "bronze-spy-baseline-20261117"
    _baseline(s3, fingerprint, monkeypatch, assets=("SPY",))
    _baseline(s3, fingerprint, monkeypatch, assets=("SPY",), run_id=fallback)
    prefix = full._target_prefix(BASE_RUN, "EQH-SPY")
    s3.put_object(Bucket=BUCKET, Key=prefix + "/manifest.json", Body=b"{}")
    plan = inc.ingest(
        s3,
        BUCKET,
        fingerprint=fingerprint,
        run_id=DAILY_RUN,
        parent_run_id=BASE_RUN,
        fallback_parent_run_ids=(fallback,),
        end="2026-11-18",
        only=["SPY"],
    )
    assert plan["planned"] == []
    assert plan["failed"] == 1
    assert "incompatible" in plan["failure_details"][0]["error"]


@pytest.mark.parametrize(
    ("calendar", "expected"),
    [
        ("NYSE", ["2026-11-25", "2026-11-27"]),
        ("XETR", ["2026-11-25", "2026-11-26", "2026-11-27"]),
        ("FOREX", ["2026-11-25", "2026-11-26", "2026-11-27"]),
        ("24/7", ["2026-11-25", "2026-11-26", "2026-11-27", "2026-11-28", "2026-11-29"]),
    ],
)
def test_calendar_watermark_uses_expected_sessions(calendar, expected):
    mapping = {"calendar_id": calendar, "asset_id": "sample", "yahoo_ticker": "sample"}
    watermark = inc._session_watermark(mapping, "2026-11-24", "2026-11-30")
    assert watermark["expected_sessions"] == expected
    assert watermark["last_complete_session"] == expected[-1]


def test_calendar_watermark_blocks_gaps_and_falls_back_past_unchecked_parent(prepared, monkeypatch):
    s3, fingerprint, _ = prepared
    _baseline(s3, fingerprint, monkeypatch, assets=("SPY",))
    mapping = {"calendar_id": "NYSE", "asset_id": "EQH-SPY", "yahoo_ticker": "SPY", "source_status": "configured"}
    monkeypatch.setattr(inc, "read_registry", lambda *_: {"source_fingerprint": fingerprint, "assets": [mapping]})
    days = ["2026-11-16", "2026-11-18"]

    def fetch(asset_id, symbol, *, batch_id, **_):
        return _bars(asset_id, symbol, batch_id, days), {}

    monkeypatch.setattr(inc, "acquire_yahoo_bars", fetch)
    kwargs = dict(
        fingerprint=fingerprint,
        run_id="bronze-unchecked-20261119",
        parent_run_id=BASE_RUN,
        end="2026-11-19",
        only=["SPY"],
        retry_count=0,
        pause_seconds=0,
        execute=True,
    )
    assert inc.ingest(s3, BUCKET, **kwargs)["succeeded"] == 1
    kwargs.update(
        run_id="bronze-watermark-20261119",
        parent_run_id=kwargs["run_id"],
        watermark_registry_sha256="b" * 64,
    )
    planned = inc.ingest(s3, BUCKET, **{**kwargs, "execute": False})["planned"][0]
    assert planned["baseline_run_id"] == BASE_RUN
    assert planned["watermark"]["expected_sessions"] == ["2026-11-17", "2026-11-18"]

    failed = inc.ingest(s3, BUCKET, **kwargs)
    assert failed["failed"] == 1
    assert "missing=['2026-11-17']" in failed["failure_details"][0]["error"]
    prefix = inc._asset_prefix(kwargs["run_id"], mapping["asset_id"])
    assert s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix)["KeyCount"] == 0

    days.insert(1, "2026-11-17")
    recovered = inc.ingest(s3, BUCKET, **kwargs)
    assert recovered["successes"][0]["watermark"]["last_complete_session"] == "2026-11-18"
    assert inc.verify(s3, BUCKET, fingerprint=fingerprint, run_id=kwargs["run_id"])["state"] == "pass"
    next_kwargs = {**kwargs, "parent_run_id": kwargs["run_id"], "run_id": "bronze-watermark-20261120"}
    next_plan = inc.ingest(s3, BUCKET, **{**next_kwargs, "end": "2026-11-20", "execute": False})["planned"][0]
    assert next_plan["baseline_session"] == "2026-11-18"
    assert next_plan["watermark"]["expected_sessions"] == ["2026-11-19"]


def test_revision_evidence_uses_latest_lineage_and_verifies_replay_candidates(prepared, monkeypatch):
    s3, fingerprint, _ = prepared
    _baseline(s3, fingerprint, monkeypatch, assets=("SPY",))
    mapping = {"calendar_id": "NYSE", "asset_id": "EQH-SPY", "yahoo_ticker": "SPY", "source_status": "configured"}
    monkeypatch.setattr(inc, "read_registry", lambda *_: {"source_fingerprint": fingerprint, "assets": [mapping]})
    first_run = "bronze-revision-20261118"

    def fetch(asset_id, symbol, *, batch_id, **_):
        days = ["2026-11-12", "2026-11-13", "2026-11-16", "2026-11-17"]
        if batch_id != first_run:
            days += ["2026-11-18"]
        bars = _bars(asset_id, symbol, batch_id, days)
        bars.loc[bars["session_date"].eq("2026-11-13"), "dividends"] = 1.0
        if batch_id != first_run:
            bars.loc[bars["session_date"].eq("2026-11-16"), "stock_splits"] = 2.0
        return bars, {}

    monkeypatch.setattr(inc, "acquire_yahoo_bars", fetch)
    kwargs = dict(
        fingerprint=fingerprint,
        run_id=first_run,
        parent_run_id=BASE_RUN,
        end="2026-11-18",
        only=["SPY"],
        detect_revisions=True,
        watermark_registry_sha256="b" * 64,
        retry_count=0,
        pause_seconds=0,
        execute=True,
    )
    one = inc.ingest(s3, BUCKET, **kwargs)["successes"][0]["revisions"]
    assert one["revised_sessions"] == [{"session_date": "2026-11-13", "fields": ["dividends"]}]
    assert one["appended_sessions"] == ["2026-11-17"]
    second_run = "bronze-revision-20261119"
    kwargs.update(run_id=second_run, parent_run_id=first_run, end="2026-11-19")
    two = inc.ingest(s3, BUCKET, **kwargs)["successes"][0]["revisions"]
    assert two["revised_sessions"] == [{"session_date": "2026-11-16", "fields": ["stock_splits"]}]
    assert [source["run_id"] for source in two["baseline_sources"]] == [first_run, BASE_RUN]
    verified = inc.verify(s3, BUCKET, fingerprint=fingerprint, run_id=second_run)
    (candidate,) = verified["replay_candidates"]
    assert candidate["earliest_affected_session"] == "2026-11-16"
    assert candidate["revised_fields"] == ["stock_splits"]
    assert verified["review_required"] == []


def test_revision_evidence_holds_omissions_and_records_recovered_sessions():
    older_days = ["2026-11-12", "2026-11-16"]
    newer_days = ["2026-11-13", "2026-11-16", "2026-11-17"]
    old = _bars("EQH-SPY", "SPY", BASE_RUN, older_days)
    new = _bars("EQH-SPY", "SPY", DAILY_RUN, newer_days)
    old["adj_close"] = new["adj_close"] = float("nan")
    baseline = inc._overlap_rows(old, "2026-11-12", "2026-11-16")
    evidence = inc._revision_evidence(new, baseline, "2026-11-12", "2026-11-16", [])
    assert evidence["recovered_sessions"] == ["2026-11-13"]
    assert evidence["missing_overlap_sessions"] == ["2026-11-12"]
    assert evidence["revised_sessions"] == []
    assert evidence["requires_review"]


def test_parallel_workers_commit_both_assets_and_resume_serially(prepared, monkeypatch):
    s3, fingerprint, _ = prepared
    _baseline(s3, fingerprint, monkeypatch)
    barrier = Barrier(2, timeout=5)

    def fetch(asset_id, symbol, *, batch_id, **_):
        barrier.wait()
        return _bars(asset_id, symbol, batch_id, ["2026-11-16", "2026-11-17"]), {}

    monkeypatch.setattr(inc, "acquire_yahoo_bars", fetch)
    options = dict(
        fingerprint=fingerprint,
        run_id=DAILY_RUN,
        parent_run_id=BASE_RUN,
        end="2026-11-18",
        execute=True,
        retry_count=0,
        pause_seconds=0,
    )
    assert inc.ingest(s3, BUCKET, **options, workers=2)["succeeded"] == 2
    assert inc.ingest(s3, BUCKET, **options, workers=1)["already_committed"] == 2
    assert inc.verify(s3, BUCKET, fingerprint=fingerprint, run_id=DAILY_RUN)["state"] == "pass"


def test_ticker_transition_uses_pinned_predecessor_and_keeps_raw_successor(s3, monkeypatch):
    aid = "EQH04fee7d605d3a75a"
    record = {"asset_id": aid, "ticker": "CASK", "yahoo_ticker": "CASK", "currency_hint": "USD"}
    old = {**record, "ticker": "MGPI", "yahoo_ticker": "MGPI"}
    monkeypatch.setattr(full, "datetime", inc.datetime)
    monkeypatch.setattr(
        full, "load_universe", lambda *_: ([old], {"source_git_commit": "a", "included": 1, "universe_total": 1})
    )
    monkeypatch.setattr(
        full,
        "acquire_yahoo_bars",
        lambda asset_id, symbol, batch_id, **_: (_bars(asset_id, symbol, batch_id, ["2026-10-30"]), {}),
    )
    full.ingest(s3, BUCKET, fingerprint=FINGERPRINT, run_id=BASE_RUN, end="2026-11-17", execute=True)
    monkeypatch.setattr(inc, "load_universe", lambda *_: ([record], {"source_git_commit": "b"}))
    monkeypatch.setattr(
        inc,
        "read_registry",
        lambda *_: {
            "source_fingerprint": FINGERPRINT,
            "assets": [{**record, "calendar_id": "NYSE", "source_status": "configured"}],
        },
    )

    def acquire(asset_id, symbol, *, start, batch_id, **_):
        assert (start, symbol) == ("2026-11-02", "CASK")
        return _bars(asset_id, symbol, batch_id, ["2026-11-02", "2026-11-03"]), {}

    monkeypatch.setattr(inc, "acquire_yahoo_bars", acquire)
    report = inc.ingest(
        s3,
        BUCKET,
        fingerprint=FINGERPRINT,
        run_id=DAILY_RUN,
        parent_run_id=BASE_RUN,
        end="2026-11-04",
        watermark_registry_sha256="b" * 64,
        detect_revisions=True,
        execute=True,
    )
    assert report["failed"] == 0
    verified = inc.verify(s3, BUCKET, fingerprint=FINGERPRINT, run_id=DAILY_RUN)
    assert verified["state"] == "pass"
    from alpha_edge.market.prepare_daily_silver_v3 import assemble_history

    receipt = inc._incremental_commit(s3, BUCKET, DAILY_RUN, record)
    bars, _ = assemble_history(s3, BUCKET, record, receipt)
    assert bars.provider_symbol.tolist() == ["MGPI", "CASK", "CASK"]
