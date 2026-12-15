"""Corroborate appended cash dividends against an approved EODHD replay."""

import json
import math
from decimal import ROUND_HALF_UP, Decimal

from alpha_edge.market.eodhd_source_v3 import EodhdSourceError, verify_bundle
from alpha_edge.market.lakehouse_v3.storage import ROOT, LakehouseError, digest, read_json, verified_bytes

SESSION_SHA256 = "b30c68374973d3a2615a097e496eb06c0a8d895bb7bc4a13788ebf43e6a830e7"
AUDIT_SHA256 = "d50ba4de584804a5e269eafbf70fab6bedbfce0866f75a4b9c39c4574be1b36d"
EODHD_RUN = "bronze-aea100-multisource-20261208"
END = "2026-12-08"

# Reviewed Yahoo and EODHD amounts for the pinned December 8 replay.
ROUNDING_APPROVALS = {
    ("EQH06aba4e7ed121677", "2026-11-24", "USD"): ("0.493", "0.4925"),  # AVA
    ("EQH0e222a5bc7088118", "2026-11-18", "USD"): ("0.563", "0.5625"),  # APO
    ("EQH1c873eb04d6e6f56", "2026-12-07", "USD"): ("0.236", "0.2356"),  # BF-B
    ("EQH1f58f5a42738c24b", "2026-11-23", "BRL"): ("0.291919", "0.29192"),  # ALOS3.SA
    ("EQH2442dee0e741c0c6", "2026-11-27", "USD"): ("0.623", "0.6232"),  # NEE
    ("EQH34b8fa21d92458c8", "2026-12-04", "USD"): ("0.463", "0.4625"),  # TPR
    ("EQH3acc03589e233e81", "2026-11-24", "EUR"): ("0.080248", "0.08025"),  # MAP.MC
    ("EQH532bb6a1be4d639d", "2026-12-01", "BRL"): ("0.024243", "0.02424"),  # ITSA4.SA
    ("EQH53ec9ff500ed007e", "2026-11-26", "BRL"): ("0.188959", "0.18896"),  # ISAE4.SA
    ("EQH5c97d832742945c9", "2026-11-20", "USD"): ("0.546", "0.54628"),  # DIA
    ("EQH6a78142444d99ec1", "2026-11-27", "USD"): ("0.088", "0.0875"),  # HUN
    ("EQH9eb037608d27954d", "2026-11-20", "USD"): ("1.59", "1.58962"),  # CCEP
    ("EQHac5e54129adc6cf9", "2026-12-04", "USD"): ("0.668", "0.6675"),  # D
}


# Issuer notices confirm these specific dates and gross cash amounts.
PINFRA = "EQH17a6f8f4d5415880"
PINFRA_DECLARED_USD = Decimal("0.13345369825")
PINFRA_MXN_PER_USD = Decimal("18.5525")
PINFRA_FX_NOTICE = "https://sidof.segob.gob.mx/notas/getNewsletter/17-11-2026/Matutina/330845#page=110"

ISSUER_DIVIDENDS = {
    PINFRA: (
        "2026-11-17",
        "MXN",
        2.6483943,
        float(PINFRA_DECLARED_USD * PINFRA_MXN_PER_USD),
        "https://www.bmv.com.mx/docs-pub/derechos/derechos_1602304_1.pdf",
    ),
    # Euronext dividend notice BRX_20261127_00476_EUR; Ageas coupon 21.
    "EQH3afde6da8a38972a": (
        "2026-12-02",
        "EUR",
        1.50,
        1.50,
        "https://live.euronext.com/en/product/equities/BE0974264930-XBRU",
    ),
    # The issuer schedules show the last cum-rights date; use the next B3 session.
    "EQH54cf1170ade20279": (
        "2026-12-01",
        "BRL",
        0.018182,
        0.018182,
        "https://filemanager-cdn.mziq.com/published/42787847-4cf6-4461-94a5-40ed237dca33/"
        "517a3c1f-6a69-432c-9ee1-da5087d2d33b_aviso_aos_acionistas.pdf",
    ),
    "EQH92a0bb21dc19e7af": (
        "2026-12-02",
        "BRL",
        0.018975,
        0.018974809,
        "https://www.bradescori.com.br/informacoes-ao-mercado/remuneracao-aos-acionistas/",
    ),
    "EQH086d1e7448a63c24": (
        "2026-12-04",
        "BRL",
        0.320507,
        0.32050693833,
        "https://investidor10.com.br/acoes/link_comunicado/FLRY3/53787/",
    ),
    "EQH926091baee872a6c": (
        "2026-12-04",
        "BRL",
        0.23,
        0.23,
        "https://investidor10.com.br/acoes/link_comunicado/EQTL3/53775/",
    ),
    "EQH1d48ae7ee84ffcf9": (
        "2026-11-24",
        "BRL",
        1.0,
        1.0,
        "https://investidor10.com.br/acoes/link_comunicado/UGPA3/52468/",
    ),
    "EQH6f20baf2d873895c": (
        "2026-11-17",
        "BRL",
        1.056108,
        1.05610815696,
        "https://ri.taesa.com.br/wp-content/uploads/2018/11/2026.11.11-Aviso-Acionistas-Pagamento-de-dividendos.pdf",
    ),
    "EQH3ed12a76f622ff34": (
        "2026-11-17",
        "USD",
        0.703,
        0.703,
        "https://ir.brighthorizonenergy.com/stock-information/dividends-stock-splits",
    ),
}


def reconcile_issuer(asset_id, action_rows):
    day, currency, yahoo_cash, cash, url = ISSUER_DIVIDENDS[asset_id]
    if action_rows.index.tolist() != [day]:
        raise LakehouseError("Appended action does not match the reviewed issuer ex-date")
    row = action_rows.loc[day]
    if row.currency_original != currency or float(row.dividends) != yahoo_cash:
        raise LakehouseError("Appended action does not match the reviewed issuer cash evidence")
    event = {"session_date": day, "currency": currency, "cash": cash, "yahoo_cash": yahoo_cash}
    if asset_id == PINFRA:
        event["conversion"] = {
            "declared_currency": "USD",
            "declared_cash": str(PINFRA_DECLARED_USD),
            "mxn_per_usd": str(PINFRA_MXN_PER_USD),
            "published_session": day,
            "publication": PINFRA_FX_NOTICE,
        }
    return {"issuer_notice": url, "events": [event]}


def verify_dividend(day, currency, amount, dividends, splits, *, asset_id=None):
    same_date = [row for row in dividends if row["date"] == day]
    if len(same_date) != 1:
        raise LakehouseError(f"EODHD has no unique dividend on {day}")
    reference = same_date[0]
    if reference.get("currency") != currency or not isinstance(reference.get("unadjustedValue"), (float, int)):
        raise LakehouseError(f"EODHD cash currency or unadjusted amount is unavailable or differs on {day}")
    if any(row["date"] == day for row in splits):
        raise LakehouseError(f"EODHD reports a same-day split on {day}")
    yahoo = Decimal(str(amount))
    eodhd = Decimal(str(reference["unadjustedValue"]))
    approved = ROUNDING_APPROVALS.get((asset_id, day, currency))
    if approved and (yahoo, eodhd) == tuple(map(Decimal, approved)):
        coarser, finer = sorted((yahoo, eodhd), key=lambda value: value.as_tuple().exponent, reverse=True)
        quantum = Decimal(1).scaleb(coarser.as_tuple().exponent)
        if finer.quantize(quantum, rounding=ROUND_HALF_UP) == coarser:
            return float(finer)
    if not math.isclose(reference["unadjustedValue"], amount, rel_tol=0, abs_tol=0.000001):
        raise LakehouseError(f"EODHD cash amount differs on {day}")
    return amount


def reconcile(s3, bucket, asset_id, action_rows):
    """Return checksum-pinned evidence for a complete set of matching cash events."""
    prefix = f"{ROOT}/bronze/eodhd_full_history/v1/runs/{EODHD_RUN}/assets/{digest(asset_id.encode())}"
    manifest = read_json(s3, bucket, f"{prefix}/manifest.json")
    source = manifest["data"]
    if (
        manifest.get("asset_id") != asset_id
        or manifest.get("schema") != "alpha_edge_eodhd_asset_v1"
        or manifest.get("end_exclusive") != END
        or manifest.get("run_id") != EODHD_RUN
        or manifest.get("status") != "committed"
        or not source["key"].startswith(f"{prefix}/objects/")
    ):
        raise LakehouseError("EODHD dividend evidence identity mismatch")
    raw = verified_bytes(s3, bucket, source)
    bundle = json.loads(raw)
    provenance = manifest["provenance"]
    try:
        verify_bundle(
            raw,
            {
                "asset_id": asset_id,
                "provider_symbol": manifest["provider_symbol"],
                "mapping_version": provenance["mapping_version"],
                "api_base": provenance["api_base"],
                "start_inclusive": manifest["start_inclusive"],
            },
            END,
        )
    except EodhdSourceError as exc:
        raise LakehouseError("EODHD dividend evidence failed bundle verification") from exc
    dividends = json.loads(bundle["responses"]["div"]["raw_json"])
    splits = json.loads(bundle["responses"]["splits"]["raw_json"])
    events = []
    for day, row in action_rows.iterrows():
        amount = float(row.dividends)
        if not math.isfinite(amount) or amount <= 0 or day < bundle["start_inclusive"]:
            raise LakehouseError(f"Invalid or uncovered cash dividend on {day}")
        cash = verify_dividend(day, row.currency_original, amount, dividends, splits, asset_id=asset_id)
        reference = next(item for item in dividends if item["date"] == day)
        events.append(
            {
                "session_date": day,
                "currency": row.currency_original,
                "cash": cash,
                "yahoo_cash": amount,
                "eodhd_unadjusted_cash": reference["unadjustedValue"],
            }
        )
    return {"source": source, "events": events}
