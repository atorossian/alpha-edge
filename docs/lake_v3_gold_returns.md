# Gold return contract (AEA-96, candidate v1)

The pure transformation `gold_returns_v3.build_returns` consumes one asset
from an immutable AEA-95 Silver USD candidate. Source columns are retained
unchanged, including original provider OHLC. Original OHLC is source evidence,
not certified execution prices; a provider may already normalize historical
prices for splits. No retrospective adjustment is a tradable quote.

| Gold field | Semantics |
| --- | --- |
| `gold_local_price_return` | Ratio of corrected local quotation closes minus one |
| `gold_local_total_return` | `(close * share_multiplier + cash + actual_spin_distribution) / previous_close - 1` |
| `gold_usd_{eod,close}_{price,total}_return` | `(1 + local_return) * (FX_t / FX_previous) - 1`, including the quote-unit multiplier |
| `gold_*_log_return` | `log1p` of the corresponding simple return |
| `gold_usd_{eod,close}_split_consistent_{open,high,low,close}` | Silver's corrected quotation OHLC translated at its pinned valuation rate |
| `gold_usd_{eod,close}_segment_adjusted_{open,high,low,close}` | Total-return-consistent OHLC within a disconnected, identified segment |
| `gold_usd_{eod,close}_adjusted_{open,high,low,close}` | Latest continuous total-return segment only |

The price return excludes distributions; the total return includes actual
evidenced cash, shares and distributed securities. Reference-value returns must
not replace total returns. Already-applied splits are not applied again.
Adjusted OHLC uses the same close coefficient for every component and is not
an intraday USD price observation. EOD and close valuation timing semantics
are inherited from AEA-95; neither historical publication timing nor vintage
has been certified.

The v2 price-ratio calculation is reused, with explicit expected-session,
quarantine, quote-unit, action-hold and positive FX endpoint restrictions.
Upstream nulls remain null, including missing expected sessions absent from
the physical rows. The arithmetic of available Silver returns is independently
checked; an inconsistent or out-of-domain input fails closed. Under the
positive-price Silver contract, returns at or below -100% are invalid.
Extreme valid returns beyond the v2 review threshold are flagged, not clipped.

Run the S3-only builder using the exact accepted AEA-95 manifest key and
checksum:

```bash
poetry run python -m alpha_edge.market.build_gold_returns_v3 \
  --silver-key "$SILVER_MANIFEST_KEY" \
  --silver-sha256 "$SILVER_MANIFEST_SHA256" \
  --run-id aea96-gold-pilot --workers 4
```

Repeat `--only` to select canonical asset IDs. The default is read-only.
`--execute` writes immutable, content-addressed Parquet and a final manifest
under `market/lake_v3/gold/return_candidates/v1`; the same run configuration
can be retried. All data I/O is in memory. Candidate manifests deliberately
remain non-production, with observation timing unverified. Real-data
independent verification and release approval remain separate gates. No
active pointer or production consumer is changed.
