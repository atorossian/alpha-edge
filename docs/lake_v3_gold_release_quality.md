# Gold release-quality contract (AEA-98, v1)

## Purpose and baseline

Separate historical candidate acceptance from certification and activation.
AEA-98 consumes the existing immutable candidates and audit evidence; it does
not rebuild Bronze, Silver, returns or indicators. All market data and generated
evidence remain in S3, under `market/lake_v3`, with in-memory processing.

Initial historical baseline (not a release approval):

| Artifact | Run | SHA-256 |
| --- | --- | --- |
| Gold returns | aea96-gold-full-universe-20261203 | e49dcc752fe738ebf3d7a8970bcf8204c177f670cc94265757ac7f23b4d71851 |
| Return receipt | aea96-gold-acceptance-20261204 | 13fe4f92ff5b736a90155efdde25cb1c34d04b193d79aafd569fd5005d02147d |
| Indicators | aea97-indicators-repaired-20261204 | 516b8d69b6b32e01e84dda76b7fffc8f6e64daaf9e4f3d4769a639f551308f1f |
| Indicator receipt | aea97-indicators-final-audit-20261205 | 2fae3138f9477b643357f8f097b635a56c8672c63d0720c8a4e53091f7857ed2 |

The documented return population is 2,028 assets and 12,879,358 physical
rows; the indicator population is 2,028 assets and 12,866,174 expected
physical rows. The difference of 13,184 must reconcile as excluded
non-session rows, not silently lost sessions. Counts are baseline expectations
to verify in S3, not constants for future snapshots.

## Required evidence

Each manifest and observation object is read via the existing verified S3
storage API; references carry the exact key and SHA-256. A valid hash proves
byte identity, not economic correctness or reviewer authority.

| Stage | Minimum evidence |
| --- | --- |
| Universe/Bronze (AEA-90/91/92) | Pinned universe, identity/calendar registry and source manifest, fidelity/revision evidence, explicit missing/excluded assets |
| Sessions (AEA-93) | Expected session calendar per asset, mapping decisions, physical row reconciliation, missing/unexpected sessions and documented gaps |
| Corporate actions (AEA-94) | Pinned financial index, event decisions, source evidence and independent consolidated audit; distinguish applied repairs from unresolved restrictions |
| USD (AEA-95) | Exact USD candidate and FX reference lineage, quote units, timing/staleness policy, independent acceptance; no FX-series translation as security |
| Returns (AEA-96) | Full-population passing independent receipt, exact Gold and Silver references, return counts, gap boundaries and held rows |
| Indicators (AEA-97) | Full-population passing numerical receipt, same Gold reference and return receipt, coverage, excluded non-sessions, held rows, segment and replay lineage |
| Release | Quality aggregation evidence, independent authorized review of the exact evidence and eligible population, named use case, integration/rollback evidence |

Reuse `audit_consolidated_aea94_v3`, `audit_gold_returns_v3`,
`audit_gold_indicators_v3` and earlier stage-specific evidence rather than
recomputing financial transformations inside the release gate. Verify their
actual schemas and matching populations; a passing subset is insufficient.
Cross-provider checks must record provider, date, observation basis, currency,
tolerance and outcome; a provider disagreement is investigation evidence,
not automatic replacement of a source price.

## Rejection vocabulary

Stable reason codes are proposed below. Each finding includes stage, scope
(global/asset/session/event), canonical asset ID when applicable, session or
event identity, evidence references, disposition, affected use case and
review requirement. Multiple findings can affect a single row; count distinct
affected identities separately from finding counts.

| Code | Reject or hold condition |
| --- | --- |
| EVIDENCE_MISSING | Required manifest, object, external verification or audit unavailable |
| EVIDENCE_HASH_MISMATCH | Referenced bytes do not match checksum |
| LINEAGE_MISMATCH | Wrong candidate, source, calendar, registry, receipt or replay dependency |
| POPULATION_MISMATCH | Duplicate, omitted, unexpected or unexplained asset/row identity |
| TICKER_IDENTITY_UNVERIFIED | Instrument/venue/currency mapping unresolved |
| SESSION_GAP_UNRESOLVED | Expected session absent without documented disposition, or a return bridges a gap |
| UNEXPECTED_SESSION | Physical observation outside expected session rule |
| SOURCE_REVISION_UNRESOLVED | Unadjudicated revision or independent provider discrepancy |
| INVALID_PRICE_OR_RETURN | Invalid price/return, tampered value, arithmetic failure or invalid OHLC |
| EXTREME_RETURN_REVIEW | Extreme economically possible return requiring review; never clip |
| CORPORATE_ACTION_UNRESOLVED | Unsupported share basis, distribution, currency or event treatment |
| FX_UNSUPPORTED_OR_STALE | Missing/unsupported FX, wrong quote multiplier, unacceptable age or cutoff violation |
| OBSERVATION_TIME_UNVERIFIED | Actual historical availability/vintage unverified for a point-in-time use case |
| INDICATOR_DEPENDENCY_INVALID | Incorrect segment, lookback, null mask or replay lineage |
| HOLD_VIOLATION | Previously quarantined/restricted observations become eligible without explicit evidence |
| UNSUPPORTED_INSTRUMENT | Instrument outside supported valuation methodology |
| REVIEW_INVALID | Missing, unauthorized, stale or mismatched release approval |
| RELEASE_CONTROLS_MISSING | Missing integration verification or rollback readiness |

Dispositions: `blocking` (cannot certify affected scope), `documented_hold`
(explicitly excluded from eligible scope, with evidence and retained nulls),
and `informational` (no restriction, with justification). No finding can be
silently discarded. A documented hold is not a repaired observation.
Unresolved global integrity/population problems always block the whole release.
Asset/session holds may only coexist with certification of a separately
defined eligible population if verified exclusions are enforced downstream.
Expected warm-up nulls, justified unexpected-session exclusions and valid
segment anchors are normal methodology outcomes, not unexplained data loss.

## Quality report and release states

Produce immutable, schema-versioned S3 evidence under a dedicated quality
audit namespace (implementation to follow): input references, code/policy
version, asset-level summaries, queryable finding identities by asset/session,
population totals, eligible/held/excluded identities, distinct reason counts,
and reconciliation equations for each stage. The report must distinguish
missing expected observations from physical rows and retain both counts.
Process a complete pinned population with bounded concurrency, progress and
read-after-write verification. Interrupted runs must not create final acceptance.

The gate evaluates a named intended use (historical valuation versus
point-in-time research/execution) and exact release scope. AEA-95/96/97
explicitly retain `observation_time_verified=false`; AEA-112 owns verification
of availability/vintage. AEA-98 must not manufacture that evidence or change
existing flags. Historical numerical acceptance is not permission to serve
production consumers.

States: candidate -> audited (only complete passing evidence) -> independently
approved (separate trusted reviewer action for exact manifest and scope) ->
activated (authorized release workflow only). Failures or missing evidence
stop progression. No processing job can create its own trusted approval;
a reviewer string or Boolean written by that job is insufficient.
Approval must be independently authenticated and checked against the exact
candidate, quality report, scope and policy. Changes invalidate approval.
Publisher permissions and review trust must be verified before activation,
not assumed from a passing unit test. Preserve the previous active target
and verify rollback readiness. AEA-98 quality audit itself never mutates
a current view/pointer or production consumer.

## Implementation and verification checkpoints

1. Contract (this document): agree evidence, reason codes, dispositions and
   release states.
2. Integrate read-only evidence loaders and population reconciliation; add
   immutable S3 quality reports and per-asset/session findings.
3. Exercise an independent full-population audit against the pinned baseline;
   report actual blocker counts and unresolved external-source issues.
4. Implement independent review validation and fail-closed gate; test missing
   and mismatched evidence, manipulated hashes/prices/approval, omitted
   identities, gaps, held rows, stale FX and changed replay dependencies.
5. Review real evidence, CI and release readiness. No activation without
   separate authorization and satisfied integration/rollback prerequisites.

This is the versioned proposed contract, not implementation, live S3 audit,
review sign-off or production release.

## First implementation pilot (2026-12-06)

The initial aggregator reuses the AEA-97 accepted-baseline validator, reconciles
the financial plan, Silver USD, Gold returns and indicators, and reads verified
Gold, indicator and calendar objects per selected asset. It reports distinct
affected sessions separately from overlapping reason counts. Session gap
findings identify the observed boundary, not the absent session date.

```bash
poetry run python -m alpha_edge.market.audit_gold_release_quality_v3 \
  --run-id aea98-quality-pilot-20261206 \
  --only EQH1ef5845b5bfba875 --only CRYPTO:BTC-USD --workers 2
```

Defaults pin the accepted historical indicator manifest and audit receipt.
Omit both selectors and choose a new run ID for a full population scan.
Add `--execute` to persist immutable per-asset finding tables and a final
report under `gold/release_quality_audits/v1/runs/<run-id>`.
No release pointer is changed. The receipt is explicitly incomplete: Bronze
universe and source reconciliation, corporate-action/FX independent evidence,
and release approval remain pending. A passing numerical receipt is not a
release approval. Do not treat populated indicator rows as certified rows.

## Historical quarantine recovery (2026-12-07)

The full quality inventory found 5,265,321 expected observations with inherited
quarantine in 1,107 assets. The counterfactual split-basis assessment identifies
3,886,635 outside the remaining prefix. The four-asset in-memory pilot recovered
46,283 prefix rows and 46,260 USD total returns without changing accepted
returns, with 23 economic-review event holds retained.

The reusable recovery job pins the original quality inventory and AEA-94
execution plan, replays the original Bronze quarantine rules and validates the
split-basis approvals by source hash and ratio. It preserves the original
quarantine field separately, retains unresolved prefix and session restrictions,
and keeps approved price-basis events on economic return review. It reruns the
Silver USD, Gold returns and indicators transforms and their existing independent
arithmetic checks. Any changed accepted return or newly flagged extreme return
keeps the original asset outputs. Source and receipt mismatches cannot authorize
recovery. No production eligibility is implied.

```bash
poetry run python -m alpha_edge.market.recover_gold_quarantine_v3 \
  --run-id aea98-recovery-pilot-20261207 --workers 2 \
  --only EQHd91b975a08f2ee12 --only EQHab548f2daa660b7f \
  --only EQHb0a0ad1197dd3bda --only EQHa4b3df1596e44a2e
```

Omit selectors for all affected assets. Add `--execute` to persist only passing
three-layer review objects and a final overlay manifest under
`gold/quarantine_recovery_candidates/v1/runs/<run-id>`. Failed and unchanged
assets retain the pinned baseline references; unaffected assets remain in the
original universe manifest. Without execute the job is read-only. Repeating an
identical execute run uses immutable content-addressed objects; no production
pointer or prior snapshot changes. This is a review overlay, not a canonical
Silver/Gold publication; integration and independent release review follow.

## Daily snapshot publication

The daily build writes one candidate receipt pinning Silver USD, Gold returns,
Gold indicators and both full-universe audits. The v3 publisher uses a single
conditional S3 pointer update to expose all three manifests together. Readers
should resolve the pointer once per job with `load_active_release` and use the
returned immutable references for the job's lifetime. Existing consumers require
explicit integration with this reader.

The publisher currently supports historical valuation within the reviewed asset
population. It preserves the unverified observation-time status. Point-in-time
backtest eligibility, including historical universe membership and excluded
assets, requires its own evidence.

Before live activation, configure the SSM parameter
`/alpha-edge/market-data/v3-release-review-key-arn` with the ARN of an asymmetric
RSA KMS signing key. Grant signing only to independent review principals. Give
the publisher verification and restricted pointer-write access. Keep the daily
builder and reviewer unable to write the production pointer, and restrict writes
to the key parameter to deployment administrators.

Use `poetry run python -m alpha_edge.market.publish_daily_v3` with these actions:

- `inspect --key RECEIPT_KEY --sha256 RECEIPT_SHA` verifies the candidate read-only.
- `approve --profile REVIEWER --key RECEIPT_KEY --sha256 RECEIPT_SHA --execute`
  signs that exact candidate for historical valuation and returns an approval reference.
- `activate --profile PUBLISHER --key APPROVAL_KEY --sha256 APPROVAL_SHA --expected-active none`
  previews first activation. Use the current active approval SHA on subsequent
  days. Add `--execute` to update the pointer and verify readback.
- `current` shows the active approval and its verified dataset references.
- `rollback --profile PUBLISHER --expected-active ACTIVE_APPROVAL_SHA` previews
  the previous release. Add `--execute` to restore it.

Incremental Bronze resolves provider checkpoints per run. Each daily candidate
still follows Silver USD, Gold returns, Gold indicators, and both audits. The
publisher is a metadata operation and does not ingest or rebuild data. A failed
build or audit leaves readers on the current active snapshot. Downstream
incremental computation is a separate optimization. A revision can affect
returns across a boundary and indicators across rolling windows, so any reuse
must verify the input dependencies and recompute affected segments.
