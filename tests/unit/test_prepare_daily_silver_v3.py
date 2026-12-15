import pandas as pd
import pytest

from alpha_edge.market import prepare_daily_silver_v3 as silver
from alpha_edge.market.lakehouse_v3.storage import LakehouseError


@pytest.fixture
def history(monkeypatch):
    objects = {
        "seed": pd.DataFrame({"session_date": ["2026-12-01", "2026-12-02"], "close": [10, 11]}),
        "delta": pd.DataFrame({"session_date": ["2026-12-02", "2026-12-03"], "close": [12, 13]}),
    }
    seed = {"run_id": "seed", "schema": "full", "data": {"key": "seed"}, "validation": {"rows": 2}}
    delta = {
        "run_id": "delta",
        "schema": silver.bronze.SCHEMA_ASSET,
        "baseline_run_id": "seed",
        "data": {"key": "delta"},
        "validation": {"rows": 2},
    }
    monkeypatch.setattr(silver, "verified_frame", lambda _, b, ref: objects[ref["key"]])
    monkeypatch.setattr(silver.bronze, "_revision_parent", lambda *args: seed)
    monkeypatch.setattr(
        silver.bronze,
        "_check_bars",
        lambda frame, _: {"rows": len(frame), "duplicate_session_rows": frame.session_date.duplicated().sum()},
    )
    return delta, seed, objects


def test_newest_overlap_wins_and_prior_history_is_kept(history):
    delta, _, _ = history
    frame, lineage = silver.assemble_history(None, "bucket", {"asset_id": "one"}, delta)
    assert frame.close.tolist() == [10, 12, 13]
    assert [entry["run_id"] for entry in lineage] == ["delta", "seed"]


def test_duplicates_inside_one_bronze_object_fail(history):
    delta, _, objects = history
    objects["delta"]["session_date"] = "2026-12-02"
    with pytest.raises(LakehouseError, match="Invalid Bronze session counts"):
        silver.assemble_history(None, "bucket", {"asset_id": "one"}, delta)


def test_circular_history_fails(history):
    delta, seed, _ = history
    seed.update(schema=silver.bronze.SCHEMA_ASSET, baseline_run_id="seed")
    with pytest.raises(LakehouseError, match="Circular Bronze lineage"):
        silver.assemble_history(None, "bucket", {"asset_id": "one"}, delta)


def test_daily_session_retry_reuses_completed_asset(monkeypatch, history):
    import json
    from unittest.mock import Mock

    delta, _, _ = history
    bronze = {"run_id": "delta", "end_exclusive": "2026-12-04", "plan_key": "plan"}
    objects = {
        "plan": {
            **bronze,
            "sources": {"yahoo": {"identity": {"fingerprint": "snapshot", "watermark_registry_sha256": "registry"}}},
        }
    }

    def read(_, bucket, key, optional=False):
        return (json.dumps(objects[key]).encode(), {}) if key in objects else None

    def save(_, bucket, key, data):
        objects[key] = data
        return {"key": key}

    asset = {"asset_id": "one", "yahoo_ticker": "TEST"}
    registry = Mock(return_value={"source_fingerprint": "snapshot", "assets": [{**asset, "calendar_id": "24/7"}]})
    monkeypatch.setattr(silver, "read_registry", registry)
    monkeypatch.setattr(silver, "read_object", read)
    monkeypatch.setattr(silver, "put_json", save)
    monkeypatch.setattr(silver, "parquet_bytes", lambda frame: b"parquet")
    monkeypatch.setattr(silver, "put_immutable", lambda *args, **kwargs: {"key": "seed"})
    monkeypatch.setattr(silver.bronze, "load_universe", lambda *args: ([asset], {}))
    monkeypatch.setattr(silver.bronze, "_incremental_commit", lambda *args: delta)
    sessions = Mock(side_effect=lambda frame, **kwargs: (frame, frame, {}))
    monkeypatch.setattr(silver, "prepare_session_candidate", sessions)
    replay = {"source_fingerprint": "snapshot", "verification": {"expected": 1, "replay_candidates": []}}
    args = (None, "bucket", bronze, {"sha256": "replay"}, replay, 1)
    first = silver.run(*args)
    assert first["state"] == "candidate_written"
    assert silver.run(*args) == first
    sessions.assert_called_once()
    assert sessions.call_args.kwargs["calendar_id"] == "CRYPTO_24_7"
    assert registry.call_args.args[2].endswith("/registries/registry_registry.json")
