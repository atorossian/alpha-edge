"""Official national FX rates, retaining each original bounded JSON response."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta, timezone

import requests

from alpha_edge.market.economic_series_registry_v3 import NATIONAL_FX
from alpha_edge.market.lakehouse_v3.storage import digest, json_bytes

BCB_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.1/dados"
BANXICO_BASE = "https://www.banxico.org.mx/SieAPIRest/service/v1/series/SF43718/datos"
BANXICO_PARAMETER = "/alpha-edge/market-data/banxico/api-key"
SCHEMA = "alpha_edge_national_fx_raw_bundle_v1"


def windows(record, end, start=None):
    floor = date.fromisoformat(record["first_date"])
    current = date.fromisoformat(start) if start else floor
    finish = date.fromisoformat(end)
    if current < floor or current >= finish:
        raise ValueError("Date window is outside the modern currency history")
    while current < finish:
        stop = min(current + timedelta(days=365 * 5), finish)
        yield current.isoformat(), stop.isoformat()
        current = stop


def request_spec(provider, start, end):
    first, last = date.fromisoformat(start), date.fromisoformat(end) - timedelta(days=1)
    if provider == "bcb":
        return BCB_URL, {
            "formato": "json",
            "dataInicial": first.strftime("%d/%m/%Y"),
            "dataFinal": last.strftime("%d/%m/%Y"),
        }
    if provider == "banxico":
        return f"{BANXICO_BASE}/{first.isoformat()}/{last.isoformat()}", {}
    raise ValueError("Unknown national FX provider")


def parse_response(provider, raw, series):
    body = json.loads(raw)
    if provider == "bcb":
        rows = body
        day_field, value_field = "data", "valor"
    else:
        entries = body["bmx"]["series"]
        if len(entries) != 1 or entries[0]["idSerie"] != series:
            raise ValueError("Banxico response series identity mismatch")
        rows = entries[0]["datos"]
        day_field, value_field = "fecha", "dato"
    if not isinstance(rows, list):
        raise ValueError("Invalid national FX response schema")
    for row in rows:
        day = datetime.strptime(row[day_field], "%d/%m/%Y").date().isoformat()
        raw_value = str(row[value_field]).strip()
        if raw_value in {"", "N/E", "N/D", ".", "None"}:
            value = None
        else:
            value = float(raw_value.replace(",", "") if provider == "banxico" else raw_value)
        yield day, value


def observations(payload, record, end, start=None):
    document = json.loads(payload)
    provider = record["provider"]
    if (
        document.get("schema") != SCHEMA
        or document.get("provider") != provider
        or document.get("series") != record["provider_symbol"]
        or document.get("end_exclusive") != end
        or document.get("start_inclusive") != start
    ):
        raise ValueError("National FX bundle identity mismatch")
    expected = list(windows(record, end, start))
    chunks = document["chunks"]
    if len(chunks) != len(expected):
        raise ValueError("Missing national FX response window")
    seen = set()
    result = []
    for chunk, (first, stop) in zip(chunks, expected, strict=True):
        url, params = request_spec(provider, first, stop)
        if (
            chunk.get("start") != first
            or chunk.get("end_exclusive") != stop
            or chunk.get("url") != url
            or chunk.get("parameters") != params
        ):
            raise ValueError("National FX response window mismatch")
        raw = chunk["raw_json"].encode("utf-8")
        if digest(raw) != chunk["sha256"]:
            raise ValueError("National FX response checksum mismatch")
        for day, value in parse_response(provider, raw, record["provider_symbol"]):
            if day in seen or not first <= day < stop:
                raise ValueError("Duplicate or out-of-window national FX observation")
            seen.add(day)
            result.append((day, value))
    return result


def validate_national(payload, record, end, start=None):
    rows = observations(payload, record, end, start)
    valid = [day for day, value in rows if value is not None and math.isfinite(value) and value > 0]
    missing = sum(value is None for _, value in rows)
    if not valid:
        raise ValueError("No valid national FX observations")
    return {
        "rows": len(rows),
        "valid_rows": len(valid),
        "missing_rows": missing,
        "invalid_rows": len(rows) - missing - len(valid),
        "first_session": min(day for day, _ in rows),
        "last_session": max(day for day, _ in rows),
        "first_valid_date": min(valid),
        "last_valid_date": max(valid),
    }


def acquire_national(record, end, start=None, token=None):
    provider = record["provider"]
    if record["provider_symbol"] != NATIONAL_FX[provider][0]:
        raise ValueError("Unsupported national FX series")
    if provider == "banxico" and not token:
        raise ValueError("Missing Banxico credential")
    headers = {"Accept": "application/json"}
    if provider == "banxico":
        headers["Bmx-Token"] = token
    chunks = []
    for first, stop in windows(record, end, start):
        url, params = request_spec(provider, first, stop)
        print(f"[{provider}] {record['provider_symbol']} {first} through {stop} (exclusive)", flush=True)
        try:
            response = requests.get(url, params=params, headers=headers, timeout=120, allow_redirects=False)
            if response.status_code != 200:
                raise ValueError(f"{provider}: HTTP {response.status_code}")
            raw = response.content
            if provider == "banxico" and token.encode("utf-8") in raw:
                raise ValueError("Banxico response unexpectedly contains credential")
            text = raw.decode("utf-8")
        except (requests.RequestException, UnicodeDecodeError):
            raise ValueError(f"{provider}: request or decoding failed") from None
        chunks.append(
            {
                "start": first,
                "end_exclusive": stop,
                "url": url,
                "parameters": params,
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "raw_json": text,
                "sha256": digest(raw),
            }
        )
    payload = json_bytes(
        {
            "schema": SCHEMA,
            "provider": provider,
            "series": record["provider_symbol"],
            "start_inclusive": start,
            "end_exclusive": end,
            "chunks": chunks,
        }
    )
    try:
        stats = validate_national(payload, record, end, start)
    except Exception:
        raise ValueError(f"{provider}: invalid response bundle") from None
    return (
        payload,
        stats,
        {
            "provider": provider,
            "series": record["provider_symbol"],
            "source_interface": record["source_interface"],
            "numerator": record["numerator"],
            "denominator": record["denominator"],
            "first_supported_date": record["first_date"],
            "vintage_history": False,
            "observation_time_verified": False,
            "production_eligible": False,
        },
    )
