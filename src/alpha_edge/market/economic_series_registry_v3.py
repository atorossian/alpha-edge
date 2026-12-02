"""Versioned economic series catalog, independent of the tradable universe."""

from __future__ import annotations

import json
import re

from alpha_edge.market.lakehouse_v3.storage import ROOT, digest, json_bytes, put_immutable, verified_bytes

REGISTRY_ROOT = f"{ROOT}/config/economic_series_registries/v1"
PROVIDERS = ("fred", "ecb", "bcb", "banxico")
NATIONAL_PROVIDERS = ("bcb", "banxico")
NATIONAL_FX = {
    "bcb": ("1", "BRL", "1994-07-01", "bcb_sgs_ptax_offer_json"),
    "banxico": ("SF43718", "MXN", "1993-01-01", "banxico_sie_fix_determination_json"),
}
SCHEMA = "alpha_edge_economic_series_registry_v1"
FRED_FX = {
    "EUR": ("DEXUSEU", "USD", "EUR"),
    "AUD": ("DEXUSAL", "USD", "AUD"),
    "JPY": ("DEXJPUS", "JPY", "USD"),
    "BRL": ("DEXBZUS", "BRL", "USD"),
    "CNY": ("DEXCHUS", "CNY", "USD"),
    "MXN": ("DEXMXUS", "MXN", "USD"),
}


def default_registry():
    entries = []
    for currency, (symbol, numerator, denominator) in FRED_FX.items():
        entries.append(
            {
                "provider": "fred",
                "series": symbol,
                "category": "fx",
                "frequency": "D",
                "currency": currency,
                "numerator": numerator,
                "denominator": denominator,
                "source_interface": "fred_graph_csv_latest_vintage",
            }
        )
    for currency in ("USD", "AUD", "JPY", "BRL", "CNY", "MXN"):
        entries.append(
            {
                "provider": "ecb",
                "series": f"D.{currency}.EUR.SP00.A",
                "category": "fx",
                "frequency": "D",
                "currency": currency,
                "numerator": currency,
                "denominator": "EUR",
                "source_interface": "ecb_sdmx_csv_latest_vintage",
            }
        )
    for provider, (series, currency, first_date, interface) in NATIONAL_FX.items():
        entries.append(
            {
                "provider": provider,
                "series": series,
                "category": "fx",
                "frequency": "D",
                "currency": currency,
                "numerator": currency,
                "denominator": "USD",
                "first_date": first_date,
                "source_interface": interface,
            }
        )
    return {"schema": SCHEMA, "entries": entries}


def records(document, provider, category):
    if document.get("schema") != SCHEMA or provider not in PROVIDERS:
        raise ValueError("Invalid economic-series registry/provider")
    found = []
    seen = set()
    for entry in document["entries"]:
        series = entry["series"]
        source = entry["provider"]
        identity = (source, series)
        if source not in PROVIDERS or identity in seen or not re.fullmatch(r"[A-Z0-9.]+", series):
            raise ValueError("Invalid or duplicate economic series")
        seen.add(identity)
        if source != provider or entry["category"] != category:
            continue
        # This initial catalog admits daily reference FX only. Macro series
        # require additional frequency, release and vintage contracts.
        if category != "fx" or entry["frequency"] != "D":
            raise ValueError("Unsupported economic series category/frequency")
        if source == "fred":
            expected = FRED_FX.get(entry["currency"])
            if expected != (series, entry["numerator"], entry["denominator"]):
                raise ValueError("Invalid FRED FX identity")
        elif source in NATIONAL_PROVIDERS:
            expected = NATIONAL_FX[source]
            actual = (series, entry["currency"], entry["first_date"], entry["source_interface"])
            if actual != expected or entry["numerator"] != entry["currency"] or entry["denominator"] != "USD":
                raise ValueError("Invalid national FX identity")
        elif (
            not re.fullmatch(r"[A-Z]{3}", entry["currency"])
            or series != f"D.{entry['currency']}.EUR.SP00.A"
            or entry["numerator"] != entry["currency"]
            or entry["denominator"] != "EUR"
        ):
            raise ValueError("Invalid ECB FX identity")
        # asset_id is the legacy name of the shared orchestrator's work-unit
        # identifier. ECON identities never enter the asset universe.
        found.append(
            {
                **entry,
                "asset_id": f"ECON:{source.upper()}:{series}",
                "ticker": entry["currency"],
                "provider_symbol": series,
            }
        )
    if not found:
        raise ValueError("No matching economic series")
    return sorted(found, key=lambda record: record["asset_id"])


def registry(s3, bucket, version=None):
    if version is None:
        document = default_registry()
        return document, digest(json_bytes(document))
    if not re.fullmatch(r"[0-9a-f]{64}", version):
        raise ValueError("Invalid economic registry version")
    key = f"{REGISTRY_ROOT}/{version}/registry.json"
    return json.loads(verified_bytes(s3, bucket, {"key": key, "sha256": version})), version


def publish_registry(s3, bucket, document, version):
    payload = json_bytes(document)
    if digest(payload) != version:
        raise ValueError("Economic registry checksum mismatch")
    return put_immutable(
        s3,
        bucket,
        f"{REGISTRY_ROOT}/{version}/registry.json",
        payload,
        content_type="application/json",
        scope=REGISTRY_ROOT,
    )
