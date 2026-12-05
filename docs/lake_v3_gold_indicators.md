# Gold indicator methodology (AEA-97, candidate v1)

## Accepted input

Consume the accepted AEA-96 Gold candidate `aea96-gold-full-universe-20261203`,
manifest SHA-256 `e49dcc752fe738ebf3d7a8970bcf8204c177f670cc94265757ac7f23b4d71851`.
The independent AEA-96 audit `aea96-gold-acceptance-20261204`, receipt SHA-256
`13fe4f92ff5b736a90155efdde25cb1c34d04b193d79aafd569fd5005d02147d`, accepted 2,028 assets and 12,879,358 rows, with
documented manual gap boundaries. Do not recalculate daily returns or reopen
financial acceptance. The S3 builder pins the exact accepted Gold
manifest and receipt and verifies the referenced bytes and asset coverage.

Use the common EOD USD total log return, preserving the original field as
`gold_total_log_return_1d`. This is a historical valuation candidate, not an
intraday execution return or a certified point-in-time input. Availability is
explicitly unknown until AEA-112; retain the inherited valuation cutoff
separately. No production eligibility or consumer cutover is implied.

## Canonical causal basis

Within each eligible, continuous segment, start the index at 100 and multiply
by `exp(accepted_log_return)` for each successive expected session. Scale
the corresponding Gold segment-adjusted OHLC by the ratio of index close to
same-row adjusted close. These OHLC values are **index points**, not USD quotes;
ratios are invariant to a future retrospective anchor change. Do not use the
latest continuous segment alone or construct missing open/high/low from close.

Exclude unexpected sessions from the indicator table. Retain every expected
physical row, including held rows, with null indicators where no eligible
OHLC exists. Null daily returns or changed upstream segment identity restart
the indicator window; no bridge across missing sessions, quarantines or holds.
The first index observation is an anchor, not a zero return. A valid accepted
return that cannot be used within a continuous indicator window remains in
the original Gold-return column, but is null in the window's `ret_log_1d`.

## Indicators

Reuse the existing market indicator engine, with strict upstream OHLC and
explicit segment resets. The windows are expected-session counts, not calendar
days. All rolling windows require a full valid lookback.

| Indicator | Definition |
| --- | --- |
| SMA / distance | 20, 50, 200 observations; close / SMA - 1 |
| Momentum | Sum of 5, 20, 60 accepted daily total log returns |
| Volatility | Sample standard deviation (ddof=1) of 20/60 daily log returns; annualized by sqrt(252), or sqrt(365) for crypto |
| RSI | 14-session exponentially smoothed gains/losses (alpha=1/14, adjust=False); 100 for zero losses and positive gains; 50 for flat windows |
| MACD | EMA(12) minus EMA(26), EMA(9) signal, histogram; adjust=False, full warm-up |
| Bollinger | 20-session SMA +/- two sample standard deviations; width / SMA and percent B |
| True range / ATR | Max(high-low, abs(high-prev close), abs(low-prev close)); first segment bar high-low; simple ATR(14/20), ATR / close |
| High / low / drawdown | 20, 60, 252 rolling close extrema; close / rolling maximum - 1 |

Absolute moving averages, Bollinger levels, MACD, ATR and extrema are index
points; ratio indicators are dimensionless. Recursive state restarts only
at segment boundaries. Computation timestamps are not emitted by the pure
transform, ensuring deterministic output.

## S3 candidate builder (step 2)

The default CLI pins the two approved AEA-96 references above, checks the
passing full-universe receipt, reconciles asset identities, row counts and
reported return counts, then reads checksum-verified Gold objects. It never
reruns the financial return audit. Every expected physical session is retained,
including held rows. The manifest reconciles source rows, excluded unexpected
sessions, indicator rows, held rows, segment counts and populated indicators.

Run a read-only pilot:

```bash
poetry run python -m alpha_edge.market.build_gold_indicators_v3 \
  --bucket alpha-edge-algo --run-id aea97-indicators-pilot-20261204 \
  --only EQH1ef5845b5bfba875 --only CRYPTO:BTC-USD --workers 2
```

Add `--execute` to persist the identical candidate configuration. Omit both
`--only` arguments and choose a new run ID for a full-universe run. Outputs
are immutable content-addressed Parquet in
`market/lake_v3/gold/indicator_candidates/v1/runs/<run-id>/objects/`;
the final manifest is written only after all selected assets succeed. Failed
runs can leave immutable candidate objects but cannot publish a manifest.
Retry the same configuration to reuse identical objects; changing the
selection under the same run ID fails. All data I/O is S3-only and in memory,
with bounded worker concurrency. No production pointers are touched.

## Independent numerical readback (step 3)

The audit reads the exact candidate manifest and both pinned AEA-96 references,
verifies all referenced output and source bytes, then independently reconstructs
the continuous segments, causal OHLC, all rolling windows and recursive
indicators using NumPy window reductions and explicit EMA recurrences. It does
not invoke the indicator builder or recalculate the upstream financial returns.
Null masks and identity, dates, eligibility and accepted returns must match;
numeric comparisons use relative tolerance 1e-7 and absolute tolerance 1e-8.
Per-asset and aggregate manifest counts must reconcile.

```bash
poetry run python -m alpha_edge.market.audit_gold_indicators_v3 \
  --bucket alpha-edge-algo \
  --indicator-run aea97-indicators-pilot-20261204 \
  --manifest-sha256 7252507f1cf26b7e6bde5346ac1c0c853007d0d96f4bcdc74e57c2bb7079bed4 \
  --audit-run aea97-indicators-pilot-audit-20261204 --workers 2
```

Add `--execute` to record the immutable receipt at
`market/lake_v3/gold/indicator_acceptance_audits/v1/runs/<audit-run>/manifest.json`.
A subset receipt is not full-universe acceptance; neither kind of receipt
changes production eligibility. A failing audit exits nonzero.

## Bollinger numerical correction and immutable reuse

The initial full-universe audit reported 3,241 %B discrepancies across 14
assets. The read-only diagnostic reproduced 3,236 exactly flat windows
where the candidate correctly returned null, and five non-flat HKD windows
with rolling floating-point variance error. The centered-window formulation
uses sample variance (ddof=1), computes %B without subtracting nearly
identical band levels, and explicitly treats a constant window as zero width
with undefined %B. The independent audit centers on a different window
endpoint; numerical acceptance tolerances are unchanged.

Repair the existing candidate using a new run ID:

```bash
poetry run python -m alpha_edge.market.build_gold_indicators_v3 \
  --bucket alpha-edge-algo --run-id aea97-indicators-repaired-20261204 \
  --previous-run aea97-indicators-full-universe-20261204 \
  --previous-sha256 c9cc248fc8c8891e38e2ecbdc95a7123f3dca5dd8d6df7d6b7ec5c1c99f10a09 \
  --workers 4 --execute
```

The repair checks every prior object against the corrected independent
reference and reuses those passing all values and coverage counts. Only
failing assets are rebuilt and checked before writing. The new manifest
pins the original candidate and records reused/rebuilt assets; the readback
audit verifies the parent reference for every reused object. No old object,
upstream return, or prior receipt is overwritten. Audit the new manifest
independently before acceptance.

## Accepted historical baseline (2026-12-05)

The repaired full-universe candidate `aea97-indicators-repaired-20261204`,
SHA-256 `516b8d69b6b32e01e84dda76b7fffc8f6e64daaf9e4f3d4769a639f551308f1f`,
reuses 2,027 assets and rebuilds HKD only. Independent numerical readback
`aea97-indicators-final-audit-20261205`, SHA-256
`2fae3138f9477b643357f8f097b635a56c8672c63d0720c8a4e53091f7857ed2`,
passes 2,028/2,028 assets and 12,866,174 rows with zero failures. This is
candidate acceptance, not production release.

## Dependency-aware snapshot replay (step 5)

Replay requires a checksum-pinned previous indicator manifest and passing
full-universe indicator receipt, together with a separately accepted Gold
return manifest and its passing full-universe receipt. Identical source
checksums, calendar references, row and return counts permit whole-object
reuse, even if the new Gold object has a different key. Changed assets are
read from S3; each current continuous segment is matched to the previous
segment by its anchor, exact ordered dates and all indicator input columns.
Only identical segments reuse their indicator values. The new row metadata
always comes from the new source. Changed or extended segments recompute
from the anchor rather than a fixed trailing lookback because cumulative
returns, EMA/MACD and RSI are recursive. Gap repairs can merge or split
segments. New assets build from scratch; removed assets are recorded and
omitted. Unchanged segments are never carried across an altered boundary.

The conservative recalculation unit is the complete affected segment, not
an approximate rolling-window cutoff or a truncated recursive state. The
new asset object is immutable; all rebuilt assets pass independent numerical
verification before publication. A separate readback audit verifies the
replay lineage and all persisted values. Successive accepted replay manifests
can themselves become the next baseline. AEA-100 owns daily orchestration
and upstream snapshot generation, not this dependency policy.

Read-only no-change replay pilot against the accepted baseline:

```bash
poetry run python -m alpha_edge.market.build_gold_indicators_v3 \
  --bucket alpha-edge-algo --run-id aea97-replay-pilot-20261205 \
  --previous-run aea97-indicators-repaired-20261204 \
  --previous-sha256 516b8d69b6b32e01e84dda76b7fffc8f6e64daaf9e4f3d4769a639f551308f1f \
  --previous-audit-run aea97-indicators-final-audit-20261205 \
  --previous-audit-sha256 2fae3138f9477b643357f8f097b635a56c8672c63d0720c8a4e53091f7857ed2 \
  --only EQH1ef5845b5bfba875 --only CRYPTO:BTC-USD --workers 2
```

For new accepted Gold inputs, supply `--gold-run`, `--gold-sha256`,
`--gold-audit-run`, `--gold-audit-sha256` together; omit `--only` for the
full population and use a new run ID. `--execute` writes only candidate
objects and the final manifest. The audit resolves Gold and acceptance
references from the checksum-pinned new indicator manifest. No changes to
Bronze, Silver, accepted AEA-96 objects or production consumers.
