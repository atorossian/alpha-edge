# AEA-95: official-reference USD valuation candidates

This Silver stage consumes the checksum-pinned AEA-94 adjusted candidate plan and
the checksum-pinned FX comparison manifest (including its normalized rates
artifact and provider evidence). It appends USD fields without replacing local
prices, applying corporate actions again, changing Bronze, or publishing Gold.

## Reference policy v1

| Currency | Selected source |
| --- | --- |
| USD | Identity (1 USD/USD) |
| EUR, AUD, JPY, CNY | ECB (USD/EUR divided by local units/EUR, or USD/EUR directly) |
| BRL | Banco Central do Brasil PTAX |
| MXN | Banco de México FIX |

FRED, Yahoo and EODHD remain independent comparison evidence (not automatic
substitutes). Rates are USD per major local unit. The same provider is used
throughout each currency history. Unsupported units/currencies and dates before
primary coverage are held; no implicit USD assumption or FRED backfill. GBp/GBX
are explicitly recognized as GBP minor units, but GBP has no approved rate in
this policy, so conversion remains unavailable. Currency pairs themselves are
excluded from security translation.

## Two valuation views

* `usd_eod_*`: session D valued at D+1 06:00 UTC, using official observations
  dated no later than D. This is a common retrospective valuation convention,
  not an executable signal at the local market close.
* `usd_close_*`: as of the pinned Silver scheduled exchange close. Missing
  scheduled timestamps are held, including sources without verified schedules.

For both, policy assumes official observation D is available at D+1 06:00 UTC.
This deliberately conservative modeling assumption is **not** evidence of actual
historical publication time or vintage; both verification flags remain false.
Do not use these candidates for certified point-in-time backtests. Prior
observations may be used for up to four calendar days, with explicit observation
date, assumed availability, age, status and source. No forward observations or
automatic source switching. A carried observation is not a verified holiday.

The USD total return is `(1 + local_total_return) * (FX_t / FX_previous) - 1`.
This translates the already reconstructed local total return, including local
cash distributions under an endpoint valuation convention (not actual cash FX
execution). Missing or quarantined endpoints, missing local returns and
unresolved return holds cannot create valid USD returns. USD adjusted chains
restart after each missing return. USD OHLC fields use one valuation reference
for all prices; they are translated reference values, not intraday USD extrema.

## Execution and audit

Run `python -m alpha_edge.market.build_silver_usd_v3 --help`. Supply exact S3
keys and SHA-256 digests for the acceptance plan and FX comparison manifest,
optionally repeat `--only` for canonical asset IDs, and use `--execute` only
after inspecting dry-run counts. The candidate writes immutable, content-addressed
objects under `market/lake_v3/silver/usd_candidates/v1/runs/<run-id>/`, with a
pinned run config and final manifest. All data transfer and Parquet encoding are
in memory. A failed run cannot publish a final manifest; rerun the same config
to retry. No active pointer is updated. The manifest contains per-asset coverage,
FX status counts, source checksums, and both timing verification flags.
