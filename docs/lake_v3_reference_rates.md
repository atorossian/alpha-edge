# Official reference FX sources (AEA-95)

FRED and ECB use the existing full-history Bronze orchestration (selection,
immutable configuration, retries, resume, progress, per-series receipts,
audit events, reports and independent verification). No local data files or
changes to Yahoo/EODHD inputs. The economic-series registry is separate from
the tradable asset universe. Its canonical JSON SHA-256 is pinned in each run
and written to `market/lake_v3/config/economic_series_registries/v1/`.

The initial catalog covers EUR, AUD, JPY, BRL, CNY and MXN against USD from
FRED; ECB supplies USD, AUD, JPY, BRL, CNY and MXN against EUR. USD identity
and ECB EUR identity are derived in Silver, not invented as source data.
Quote direction is explicit. Raw response CSV bytes are retained unchanged
under `market/lake_v3/bronze/reference_rates/v1/{provider}/runs/{run_id}/`.

Run from the AEA-95 feature branch:

```bash
poetry run python -m alpha_edge.market.ingest_bronze_full_history ingest \
  --provider fred --category fx --run-id official-fx-fred-20261130 \
  --end 2026-11-30
poetry run python -m alpha_edge.market.ingest_bronze_full_history ingest \
  --provider ecb --category fx --run-id official-fx-ecb-20261130 \
  --end 2026-11-30
```

Add `--execute` to each after reviewing the read-only plan. Repeat identical
commands to resume committed series. `--only JPY,EUR` selects currencies
available for the selected provider (EUR is not an ECB series).
Verification automatically resolves the archived registry version from the
run configuration:

```bash
poetry run python -m alpha_edge.market.ingest_bronze_full_history verify \
  --provider fred --run-id official-fx-fred-20261130
poetry run python -m alpha_edge.market.ingest_bronze_full_history verify \
  --provider ecb --run-id official-fx-ecb-20261130
```

For additional bounded windows, use a new run ID, `--start` (inclusive) and
`--end` (exclusive). A complete automatic per-series watermark and revision
replay policy is a later orchestration step; never schedule full-history
requests daily. A provider returning no valid observations fails visibly.

FRED public graph CSV and ECB SDMX CSV require no credentials for this pilot.
They are latest-vintage evidence, not point-in-time backtest data. ALFRED
release/vintage ingestion through an SSM-backed API integration is a separate
extension for macroeconomic regime modeling. No historical publication instant
is inferred from the date field. No source is yet approved for valuation.

Provider references:
- https://fred.stlouisfed.org/docs/api/fred/series_observations.html
- https://data.ecb.europa.eu/help/api/data
- https://www.federalreserve.gov/Releases/H10/hist/
- https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html

## Four-provider comparative audit

```bash
poetry run python -m alpha_edge.market.audit_fx_reference_sources_v3 \
  --fred-run official-fx-fred-20261130 \
  --ecb-run official-fx-ecb-20261130 \
  --yahoo-run bronze-recovery-20261117 \
  --aud-yahoo-run bronze-aea93-cross-market-20261118 \
  --eodhd-run eodhd-full-universe-20261124 \
  --run-id aea95-fx-four-provider-20261130
```

The AUD override is required because the earlier Yahoo run identified a different
instrument. Currency pair direction is explicit; MXN is reported unavailable from
market sources if not included in the pinned runs. The audit uses matching date
labels and USD-per-local-unit rates, compares each provider pair over its common
coverage and also on the intersection of available providers. No interpolation
or price substitutions. Differences do not prove errors or synchronized
observation timestamps. Add `--execute` to write immutable rates and a JSON
manifest under `silver/fx_reference_audits/v1`. No valuation source is selected.
