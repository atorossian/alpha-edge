"""Shared raw reference-series validation and sanitized HTTP transport."""

from __future__ import annotations

import csv
import io
import math
from datetime import date

import requests


def fetch_csv(url, params):
    try:
        response = requests.get(url, params=params, timeout=120, allow_redirects=False)
        if response.status_code != 200:
            raise ValueError(f"Reference source HTTP {response.status_code}")
        return response.content
    except requests.RequestException:
        raise ValueError("Reference source request failed") from None


def validate_csv(payload, record, end, start=None):
    provider = record["provider"]
    series = record["provider_symbol"]
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")))
    headers = reader.fieldnames or []
    if len(headers) != len(set(headers)):
        raise ValueError("Duplicate CSV columns")
    if provider == "fred":
        date_col = "observation_date" if "observation_date" in headers else "DATE"
        value_col = series
        identity = {}
    elif provider == "ecb":
        date_col, value_col = "TIME_PERIOD", "OBS_VALUE"
        identity = dict(
            zip(("FREQ", "CURRENCY", "CURRENCY_DENOM", "EXR_TYPE", "EXR_SUFFIX"), series.split("."), strict=True)
        )
    else:
        raise ValueError("Unknown reference provider")
    if not {date_col, value_col, *identity} <= set(headers):
        raise ValueError("Unexpected reference CSV schema")
    seen = set()
    valid = []
    missing = 0
    invalid = 0
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("Malformed reference CSV row")
        if any(row[key] != value for key, value in identity.items()):
            raise ValueError("Unexpected ECB series identity")
        day = date.fromisoformat(row[date_col]).isoformat()
        if day in seen or day >= end or (start and day < start):
            raise ValueError("Duplicate or out-of-window reference date")
        seen.add(day)
        raw = row[value_col].strip()
        if raw in {"", "."}:
            missing += 1
            continue
        number = float(raw)
        if not math.isfinite(number) or number <= 0:
            invalid += 1
        else:
            valid.append(day)
    if not valid:
        raise ValueError("No valid reference observations")
    return {
        "rows": len(seen),
        "valid_rows": len(valid),
        "missing_rows": missing,
        "invalid_rows": invalid,
        "first_session": min(seen),
        "last_session": max(seen),
        "first_valid_date": min(valid),
        "last_valid_date": max(valid),
    }
