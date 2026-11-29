# Silver adjusted-price candidate

The integrated candidate reads the consolidated session index and a separate
checksum-pinned financial integration registry. The latter references earlier
currency, duplicate, quarantine, cash/factor, reconstructed event, missing
session, share-basis, combined cash/stock and spin-off registries. Correction
amounts, source hashes and evidence stay in S3, not in the code repository.

Run the builder with explicit versions, an immutable run ID and canonical asset
selectors (or `--all`). Example, with the environment-specific versions supplied
by the operator:

```bash
poetry run python -m alpha_edge.market.build_silver_adjusted_v3 \
  --consolidated-index-version "$CONSOLIDATED_VERSION" \
  --bundle-version "$FINANCIAL_BUNDLE_VERSION" \
  --run-id adjusted-candidate-review \
  --all --workers 4
```

Without `--execute`, this performs read-only reconstruction and prints summary
statistics. Adding `--execute` publishes immutable per-asset Parquet objects and
a completion manifest only if all selected source discrepancy identities are
accounted for. All output is candidate-only. Neither Bronze, legacy nor Gold
is changed, and no quarantine is released.

Raw columns stay unchanged. `candidate_*` fields contain reconstructed local
currency OHLC, cash, volume, price/total/reference returns and factors.
Provider-reported splits are not applied again. A separately evidenced missing
share factor changes the historical price and volume basis reciprocally.
Ordinary dividends and noncash spin-off reference adjustments do not alter
volume. Estimated volumes and retrospective/provisional evidence are flagged.
FX translation to USD is outside this build.

The actual total-return chain breaks at missing sessions, invalid observations,
or an unvalued distributed security. The reference-value return is separate and
must not be substituted for actual shareholder return. The latest continuous
chain is `candidate_adjusted_close`; disconnected earlier segments are exposed
as `candidate_segment_adjusted_close` with `candidate_segment_id` and must not
be concatenated as a continuous series. Open/high/low use the same corresponding
price coefficient as close. Existing source-based quarantine is retained for
subsequent independent adjudication.

## Approved split price-basis impact

The optional `--split-basis-approvals` and `--deterministic-basis-approvals` arguments load immutable approved price-basis registries, validate their counts, unique identities and source hashes, and attach the exact matched decisions to the Silver candidate. The separate counterfactual return eligibility view removes only the split-price-basis blocker from the historical prefix; other reasons, unavailable returns and invalid sessions are retained. Existing historical quarantine and production eligibility are unchanged. All economic review requirements and large-return dates remain flagged; the view is a potential availability measure, not a production release. The manifest reports the before/after and incremental return observations. Close-only and AI investigation registries are intentionally not consumed by this build.

## Consolidated residual dispositions

`--residual-version`, `--expected-residual-count` and `--eodhd-run-id` enable
the approved residual decision inventory in the same builder. The pinned
registry must target the exact consolidated index and existing financial
integration bundle. The original manual approval objects are checksum
verified and their event identities matched. All selected decisions must be
represented, including intentionally held cases. The earlier close-only
research registry is not an approval and cannot be passed directly.

The candidate reuses explicitly executable asset price reconstruction plans,
rejects overlapping price or cash repairs, and retains independent volume,
cash and boundary checks. The approved treasury-share delivery duplicate is
handled only on its source-pinned dates and amount. Research-only actions
whose price reconstruction specification is incomplete remain held. The
close-only daily factor-chain audit is repeated against the pinned provider
and calendar objects; its local price returns are separate diagnostic fields,
not a replacement for total returns or proof of full OHLC quality. Full-price
basis checks additionally distinguish already-normalized prices from an
independent share-scale change. No decision clears historical quarantine.

The builder validates unchanged source observations, exact decision coverage,
positive finite segmented adjusted prices and return-chain consistency. The
manifest distinguishes applied repairs, reverified price bases and remaining
financial blockers. These checks are candidate invariants rather than final
financial acceptance. Execute only after reviewing a dry run; the same inputs
and a new immutable run ID publish to S3 with read-after-write verification.

The `--execution-plan-version` option replaces all individual registry/version
arguments. It reads a checksum-pinned S3 plan containing the approved counts
and exact input versions (3,014 existing price-basis approvals and 596 residual
decisions in the November 27, 2026 plan). For the full-universe dry run:

```bash
poetry run python -m alpha_edge.market.build_silver_adjusted_v3 \
  --bucket alpha-edge-algo --region eu-west-1 \
  --execution-plan-version 9e111f4b6be9a2d81c19001ad1dfe6ca24542f0f976dd5f9abb781ba556043a5 \
  --run-id aea94-consolidated-financial-20261127 --all --workers 4
```

The plan is candidate-only; it is not a financial acceptance manifest. Add
`--execute` only after the dry run is reviewed. No provider download is needed.

### Recovery after an interrupted publication

Repeat the same `--execute` command with the same run ID and pinned inputs.
The run input document and per-asset checkpoints are immutable, and a changed
input fingerprint is rejected. Every resumed asset's output is read back and
checksum-verified. Assets written by the older builder without a checkpoint
are reconstructed once and the existing immutable bytes are reused only if
they match exactly; no previously published price object is overwritten.
Progress reports `resumed` and `existing_verified` separately. Transient S3
response-stream failures retry the entire read from byte zero (five attempts);
checksum mismatches, missing required data and permissions remain hard failures.
The final manifest still appears only after all assets have been accounted for.

### Financial acceptance audit

The completed immutable candidate can be reviewed without rebuilding prices.
The audit reads the exact manifest, its pinned plan, Bronze and session-calendar
inputs, and the published candidate Parquet objects. It checks source identity,
event populations, return/factor arithmetic, availability on the pinned
calendar, gaps, segmented adjusted-price continuity and economic review flags.
It separates full-price-basis passes from close-only passes, reconstruction
arithmetic passes, further reconstruction/review, and documented quarantines.
These are audit outcomes, not authorization to release quarantine. Even a
price-basis pass does not prove legal/economic treatment of a corporate action.

```bash
poetry run python -m alpha_edge.market.audit_silver_financial_acceptance_v3 \
  --bucket alpha-edge-algo --region eu-west-1 \
  --candidate-run aea94-consolidated-financial-20261127 \
  --manifest-sha256 daea386040b50670a480b7cd803ab2311cd9e94e2d98316ac6b1dd40bd90738b \
  --audit-run aea94-financial-acceptance-20261128 --workers 4 --execute
```

`--execute` writes only immutable audit evidence under `silver/financial_acceptance_audits/v1`:
per-asset checkpoints, the event outcome table, and the final summary. Repeat
the identical command to resume. Neither Bronze, Silver candidate prices nor
Gold are changed. Without `--execute`, the audit is read-only and no checkpoints
are retained.

## Remaining AEA-94 bulk review

The final outstanding population is pinned to 241 events in 166 assets. Run the
resumable review from the configured AWS environment:

```bash
poetry run python -m alpha_edge.market.review_remaining_aea94_v3 \
  --queue-version 23f2692ba04731f2bea0b85b58bcbf0ab6ec9159b91174a2ed4a28597e3bcbaf \
  --run-id aea94-final-241-review-20261129 --workers 4 --execute
```

The review reads verified Bronze, the pinned adjusted candidate, and independently
pinned EODHD observations. It emits per-event diagnostics and proposed patches,
not a replacement price dataset. Economic and close-only exceptions retain their
review restrictions. Checkpoints and the final manifest are immutable S3 objects.
Apply only verified patches to a consolidated candidate, then rerun the financial
acceptance audit before requesting a merge.

The next executable disposition pass covers the remaining 226 event cases:

```bash
poetry run python -m alpha_edge.market.resolve_remaining_aea94_v3 \
  --queue-version 080b46c1f63b3dc0a8597abb1b5e6464d0d3ca25fed2958e3e9ae43ffdb89ac9 \
  --run-id aea94-final-disposition226-20261129 --workers 4 --execute
```

The plan uses the latest verified cash overlays. It may publish issuer-supported
cash changes and explicit event-boundary coverage holds. Unavailable returns
stay unavailable, and unresolved economic or share-chain cases remain open.
No production pointer or eligibility flag is activated.

The remaining 149-event exception pass attempts the issuer-exact SCCO chain,
the separately bounded GGBR4.SA price segment, and additional corroboration.
Unresolved boundaries are explicitly held; missing rows remain missing.

```bash
poetry run python -m alpha_edge.market.finalize_aea94_exceptions_v3 \
  --queue-version c14f050501aee9f4325488fde39a080afd91377de2210d6dfbca6f9323edce2d \
  --run-id aea94-final-exceptions149-20261129 --workers 4 --execute
```

The output is a nonproduction candidate manifest. A documented hold is not
financial acceptance, and the final consolidated audit must verify every hold,
the overlay precedence, and continued quarantine before any merge.

Audit the checksum-pinned final index (all 2,028 assets and 3,610 events):

```bash
poetry run python -m alpha_edge.market.audit_consolidated_aea94_v3 \
  --plan-version 6d04a858a7072ec7212b269a0c0ea0860186a3ae904cde1c04bcbb37b58e0c0d \
  --run-id aea94-consolidated-final-audit-20261129 --workers 4 --execute
```

This verifies the final selected output for each asset against the original
candidate, pinned source and calendar, arithmetic, and boundary restrictions.
It writes audit evidence only. A passing audit does not activate production.
