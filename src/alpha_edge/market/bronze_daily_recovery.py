"""Source-attributed recovery for the December 8, 2026 Bronze replay."""

import json

import pandas as pd

from alpha_edge.market.eodhd_source_v3 import verify_bundle
from alpha_edge.market.lakehouse_v3.storage import ROOT, LakehouseError, verified_bytes

RUN_ID = "bronze-daily-2026-12-08"
RECOVERIES = {
    "EQH04fee7d605d3a75a": ("CASK", "cask-eodhd", "alpha_edge_eodhd_gap_evidence_v1"),
    "EQH14b7ec1382bf3499": ("VAL", "val-terminal", "alpha_edge_terminal_session_evidence_v1"),
}


def recovery_key(run_id, record):
    config = RECOVERIES.get(record["asset_id"])
    if run_id == RUN_ID and config and config[0] == record["yahoo_ticker"]:
        return f"{ROOT}/bronze/daily/v1/runs/{run_id}/recovery_evidence/{config[1]}.json"
    return None


def load(s3, bucket, record, end, ref):
    proof = json.loads(verified_bytes(s3, bucket, ref))
    symbol, _, schema = RECOVERIES[record["asset_id"]]
    if (
        proof.get("schema") != schema
        or proof.get("asset_id") != record["asset_id"]
        or proof.get("provider_symbol") != f"{symbol}.US"
        or record["currency_hint"] != "USD"
    ):
        raise LakehouseError("Recovery evidence identity mismatch")
    if symbol == "CASK" and proof.get("sessions") != ["2026-11-09", "2026-11-10", "2026-11-11"]:
        raise LakehouseError("CASK recovery sessions differ from the approved gap")
    if symbol == "VAL" and (proof.get("last_trading_session"), proof.get("suspended_before_open")) != (
        "2026-11-30",
        "2026-12-01",
    ):
        raise LakehouseError("VAL recovery dates differ from the approved terminal session")
    raw = verified_bytes(s3, bucket, proof["source"])
    bundle = json.loads(raw)
    stats = verify_bundle(
        raw,
        {
            "asset_id": record["asset_id"],
            "provider_symbol": proof["provider_symbol"],
            "mapping_version": bundle["mapping_version"],
            "start_inclusive": bundle["start_inclusive"],
        },
        end,
    )
    if any(row["duplicate_date_rows"] for row in stats["endpoints"].values()):
        raise LakehouseError("Duplicate sessions in recovery evidence")
    return proof, {name: json.loads(item["raw_json"]) for name, item in bundle["responses"].items()}


def append_eodhd(bars, record, proof, responses, sessions, batch_id):
    existing = set(bars.session_date.astype(str))
    gap = set(sessions) - existing
    prices = {row["date"]: row for row in responses["eod"]}
    if not gap <= prices.keys():
        raise LakehouseError("Missing recovery sessions in verified EODHD prices")
    if any(row["date"] in gap for name in ("div", "splits") for row in responses[name]):
        raise LakehouseError("Recovery sessions include an unsupported corporate action")
    if not gap:
        return bars
    rows = []
    for day in sorted(gap):
        quote = prices[day]
        rows.append(
            {
                **{name: quote[name] for name in ("open", "high", "low", "close", "volume")},
                "adj_close": quote["adjusted_close"],
                "asset_id": record["asset_id"],
                "provider_symbol": record["yahoo_ticker"],
                "observation_provider_symbol": proof["provider_symbol"],
                "provider": "eodhd",
                "observation_source_sha256": proof["source"]["sha256"],
                "currency_original": "USD",
                "session_date": day,
                "source_timestamp": None,
                "source_timezone": None,
                "interval": "1d",
                "ingestion_batch_id": batch_id,
                "dividends": 0.0,
                "stock_splits": 0.0,
            }
        )
    return pd.concat([bars, pd.DataFrame(rows)], ignore_index=True).sort_values("session_date").reset_index(drop=True)
