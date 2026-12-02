"""ECB daily reference exchange-rate SDMX CSV acquisition."""

from datetime import date, timedelta

from alpha_edge.market.reference_source_v3 import fetch_csv, validate_csv

BASE = "https://data-api.ecb.europa.eu/service/data/EXR"


def acquire_ecb(record, end, start=None):
    url = f"{BASE}/{record['provider_symbol']}"
    params = {"format": "csvdata", "endPeriod": (date.fromisoformat(end) - timedelta(days=1)).isoformat()}
    if start:
        params["startPeriod"] = start
    payload = fetch_csv(url, params)
    validation = validate_csv(payload, record, end, start)
    return (
        payload,
        validation,
        {
            "provider": "ecb",
            "source_url": url,
            "request_parameters": params,
            "series": record["provider_symbol"],
            "source_interface": record["source_interface"],
            "numerator": record["numerator"],
            "denominator": record["denominator"],
            "vintage_history": False,
            "observation_time_verified": False,
            "production_eligible": False,
        },
    )
