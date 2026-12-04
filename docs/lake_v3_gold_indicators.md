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

## Next delivery gates

The pure transform and reference tests are step 1; the S3-only builder and
exact acceptance receipt verification are step 2. Independent real-data audit,
invalidation and replay tests remain separate steps. When a historical accepted return changes,
the causal index changes from that observation to the segment end; recompute
the affected segment, including EMA/MACD and RSI recursive state. A changed
segment boundary may affect both adjacent segments. No changes to Bronze,
Silver, accepted AEA-96 objects or production consumers.
