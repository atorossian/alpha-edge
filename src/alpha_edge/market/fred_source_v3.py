"""FRED latest-vintage public CSV acquisition (not ALFRED release evidence)."""

from datetime import date, timedelta

from alpha_edge.market.reference_source_v3 import fetch_csv, validate_csv

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def acquire_fred(record, end, start=None):
    params = {
        "id": record["provider_symbol"],
        "cosd": start or "1776-07-04",
        "coed": (date.fromisoformat(end) - timedelta(days=1)).isoformat(),
    }
    payload = fetch_csv(URL, params)
    validation = validate_csv(payload, record, end, start)
    return (
        payload,
        validation,
        {
            "provider": "fred",
            "source_url": URL,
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
