# AEA-95: official-reference USD valuation candidates

This Silver stage consumes the checksum-pinned AEA-94 adjusted candidate plan and
the checksum-pinned FX comparison manifest (including its normalized rates
artifact and provider evidence). It appends USD fields without replacing local
prices, applying corporate actions again, changing Bronze, or publishing Gold.

## Reference policy v2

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

EUR coverage starts on 1999-01-04. The full-universe readback identified
5,939 eligible returns before reference coverage and 14 at the first available
endpoint with no preceding reference. Retain all 5,953 restrictions; no
synthetic pre-euro cross-rate or provider substitution is approved.

## Two valuation views

* `usd_eod_*`: session D valued at D+1 06:00 UTC, using official observations
  dated no later than D. This is a common retrospective valuation convention,
  not an executable signal at the local market close.
* `usd_close_*`: as of the pinned Silver scheduled exchange close. Missing
  scheduled timestamps are held except for the explicit 24/7 cryptocurrency
  valuation boundary below.

For canonical `CRYPTO:` assets on the pinned `CRYPTO_24_7` calendar, a Yahoo
USD `1d` bar from Bronze with an explicitly UTC-midnight source label in both
the local and calendar artifacts is valued at the next UTC midnight (D+1
00:00 UTC). An unexpected label remains held; a regular exchange's missing
schedule is never inferred. This is a daily valuation convention, not a
verified source publication timestamp. The original source/calendar data and
the common EOD view are unchanged.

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

The v2 migration can reuse the complete, previously audited v1 manifest via
`--reuse-unchanged-key` and `--reuse-unchanged-sha256`. It verifies the exact
plan, FX manifest, policy, selected assets, source and calendar refs, row counts
and immutable output identities. It rebuilds only `CRYPTO:` assets, rejects
unexpected changes to their EOD coverage, and carries the unchanged references
into a new full-universe manifest. The prior run is not overwritten. Readback
must still verify the new outputs and their recovered returns before acceptance.
