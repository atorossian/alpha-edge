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

## National central-bank rates

BCB SGS series 1 is the official daily USD offer rate (BRL per USD);
Banxico SIE SF43718 is the FIX determination-date rate (MXN per USD).
Only modern currency units are requested (BRL from 1994-07-01; MXN from
1993-01-01). Earlier redenominations require an explicit historical policy.
Requests are bounded to five-year windows and exact raw JSON responses are
retained inside a checksummed immutable bundle. Use the shared CLI:

```bash
poetry run python -m alpha_edge.market.ingest_bronze_full_history ingest \
  --provider bcb --category fx --run-id official-fx-bcb-20261130 --end 2026-11-30
poetry run python -m alpha_edge.market.ingest_bronze_full_history ingest \
  --provider banxico --category fx --run-id official-fx-banxico-20261130 --end 2026-11-30
```

BCB requires no token. Banxico requires a registered SIE token stored as
SSM SecureString `/alpha-edge/market-data/banxico/api-key` in eu-west-1;
the token is read only by the executing job and sent as an HTTP header.
Add `--execute` to ingest, then use the same CLI `verify` with provider
and run ID. Historical registry versions remain readable.

The comparative audit accepts optional `--bcb-run` and `--banxico-run`;
use a new audit run ID. It reports absolute FX-return disagreement in bps
on dates with the same immediately preceding valid observation in both
series (maximum four calendar days). A level difference alone does not
establish a difference in returns. No market-close timing or historical
publication instants have been verified.

Source documentation:
- https://dadosabertos.bcb.gov.br/dataset/1-taxa-de-cambio---livre---dolar-americano-venda---diario
- https://www.banxico.org.mx/SieAPIRest/swagger/index.html
- https://www.banxico.org.mx/SieAPIRest/service/v1/token

## USD/MXN market-source backfill

USD-MXN is registered as canonical asset `EQHfe3deccbdb24afee`, with locked
Yahoo `USDMXN=X` and the EODHD mapping `USDMXN.FOREX`. Publish a new
five-file source snapshot and a mapping registry containing this entry.
Ingest only USD-MXN for each market provider, without replacing or activating
the existing universe or rebuilding other histories. Use the new snapshot
fingerprint explicitly for these two runs.

The comparative audit accepts `--mxn-yahoo-run` and `--mxn-eodhd-run`
to read these asset-specific receipts without repinning any other currency.
Use a new immutable audit run ID. Both quotes express MXN per USD and are
inverted exactly once for the USD-per-MXN comparison.
