import pandas as pd
import pytest

from alpha_edge.market.bronze_daily_recovery import append_eodhd, recovery_key
from alpha_edge.market.lakehouse_v3.storage import LakehouseError

RECORD = {"asset_id": "EQH04fee7d605d3a75a", "yahoo_ticker": "CASK"}
PROOF = {"provider_symbol": "CASK.US", "source": {"sha256": "a" * 64}}
QUOTE = {
    "date": "2026-11-09",
    "open": 17.82,
    "high": 18.795,
    "low": 17.63,
    "close": 18.55,
    "adjusted_close": 18.4191,
    "volume": 250391,
}


def test_recovery_is_scoped_to_the_pinned_replay():
    assert recovery_key("bronze-daily-2026-12-08", RECORD).endswith("/cask-eodhd.json")
    assert recovery_key("bronze-daily-2026-12-09", RECORD) is None


def test_recovery_preserves_yahoo_rows_and_eodhd_attribution():
    bars = pd.DataFrame([{"session_date": "2026-11-10", "provider": "yahoo_finance", "close": 18.29}])
    result = append_eodhd(
        bars,
        RECORD,
        PROOF,
        {"eod": [QUOTE], "div": [], "splits": []},
        ["2026-11-09", "2026-11-10"],
        "test-run",
    )
    assert result.provider.tolist() == ["eodhd", "yahoo_finance"]
    assert result.close.tolist() == [18.55, 18.29]
    assert result.iloc[0].observation_source_sha256 == PROOF["source"]["sha256"]
    assert result.iloc[0].observation_provider_symbol == "CASK.US"
    assert pd.isna(result.iloc[0].source_timestamp)


def test_recovery_rejects_unhandled_actions():
    with pytest.raises(LakehouseError, match="unsupported corporate action"):
        append_eodhd(
            pd.DataFrame({"session_date": []}),
            RECORD,
            PROOF,
            {"eod": [QUOTE], "div": [{"date": QUOTE["date"]}], "splits": []},
            [QUOTE["date"]],
            "test-run",
        )
