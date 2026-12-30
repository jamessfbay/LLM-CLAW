# Rust acquisition engine

The standalone `llm-claw` executable handles task input, candidate selection,
HTTP and file reads, parsing, excerpt matching, publication, verification and
KG export without a Python interpreter. It is the default Cargo target.
`llm-claw-rs` is still the separate parser sidecar for the Python engine.
Neither executable may authorize an action or write the KG store.

## Local run

Use an explicit executable path to avoid a name collision with pip.
From the checkout, with a current stable Rust toolchain (tested with 1.98):

```sh
cargo build --release --locked
cargo test --release --locked
export LLM_CLAW_SOURCE_FILE_ROOTS="$PWD/tests/fixtures"
cargo run --release --locked --example native_bench
target/release/llm-claw providers list
```

For an online task save the following as `task.json`:

```json
{
  "entity": {"name": "Example Domain"},
  "data_needed": ["documentation examples"],
  "seed_sources": [
    {"provider": "crawler", "title": "Example Domain", "url": "https://example.org/"}
  ]
}
```

```sh
export LLM_CLAW_SOURCE_ALLOWED_HOSTS=example.org
target/release/llm-claw task create task.json
target/release/llm-claw run task.json --workspace . -o pack.json
target/release/llm-claw export-kg pack.json --workspace . -o import.json
```

Use the same CLAW workspace for acquisition and export. The engine checks
the stored source record, raw bytes, parsed text and Unicode quote range
before marking an exact excerpt accepted. Modified or unbound evidence
requires review. Trust the operator of the workspace, not a submitted pack.
Keep raw sources, packs and operation receipts together. Use `merge` only
for packs from the same entity. Unresolved needs survive a merge.

Export matches each whole evidence record against the workspace copy, including
confidence, IDs and observation time. A changed record requires review. Duplicate
IDs, removed evidence and omitted original gaps are rejected. For stream exports,
one pending item makes the batch `insufficient`, even when other excerpts are
valid. The terminal payload reports accepted `evidence_count`,
`pending_review_count` and `missing_data_count`. Replay checks the raw sources
again without another network request. A changed artifact is an error, not a
successful replay. RPC returns HTTP 409 for `artifact_changed`.

The matcher requires all significant terms on one line. A verbatim match
does not establish truth or a calibrated probability. Read `missing_data`
and `source_fetch_diagnostics`, not just the exit code. Specialized Python
enrichment and domain heuristics are not interchangeable with this matcher.

## Deployment controls

- Export settings in the service environment. The binary does not load .env.
  Restrict local file roots to approved source directories and specify allowed
  hosts for network access. Do not expose a workspace containing credentials.
  For seedless discovery enable only required providers in
  `LLM_CLAW_PROVIDER_ALLOWLIST` and task policy. Discovery can contact provider
  endpoints; returned links still need acquisition permission.
- NOX: set `CLAW_NATIVE=1` and `CLAW_WORKSPACE` to the checkout; remove a stale
  `CLAW_CLI` override. Missing binaries fail closed. Unset the flag to return
  to the existing Python deployment. CLI runtime v1 uses `--event-stream`,
  `--runtime-context` and optionally `--idempotency-key`.
- For a persistent observer service set a secret `NOX_ENGINE_RPC_TOKEN`
  (at least 32 bytes) and run `target/release/llm-claw rpc --port 7401`.
  Loopback routes: GET /healthz and POST /v3.5/invoke. Run separate trusted
  workspaces per tenant. See [integration tests](../tests/test_rust_service.py).
- Browser rendering is optional. Start an isolated resident Obscura CDP
  service on loopback, set `CLAW_ENABLE_BROWSER_FETCH=1`, `CLAW_OBSCURA_PORT`
  and `OBSCURA_CDP_TOKEN`. Rendering is bounded to two slots per process.
  Chromium requires explicit `CLAW_CHROMIUM_FALLBACK=1`,
  `CLAW_CHROMIUM_PORT` and `CLAW_CHROMIUM_WS_PATH`. Do not attach a personal
  browser profile. Verify network isolation at deployment.

## Offline learning

`target/release/llm-claw learn --workspace . -o candidate.json` rechecks
native packs, deduplicates source hashes, holds out entities and compares
the first source before and after ordering by smoothed excerpt hit rate.
Only HTTPS hosts with 12 or more training observations can be ranked.
At least 12 validation rows, some gain and zero observed losses are required
for review. This is not a production authorization or an accuracy measure.
After independent review, install the unchanged candidate as
`.llm_claw/approved_order.json` and set `CLAW_APPROVED_ORDER_SHA256` to its
file digest. A changed pin fails closed. Unset it to use original order.
No new hosts or capabilities can be added by the order.

The learner keeps the complete original source sequence or skips the entire
comparison. It excludes merged, previously reordered, non-HTTPS and unverifiable
panels. Panels cannot share input hashes. At most one validation panel counts
per entity. See `excluded` and `blockers` for insufficient or unusable data.

### Read-only diagnostics for earlier observer packs

```sh
target/release/llm-claw learn --historical --workspace . --suggest-offsets -o tmp/quote-review.json
```

This mode reports `claw-historical-replay/1`, always on hold and never
installable. It accepts legacy relative paths only by looking up the exact
digest and extension inside the configured raw source directory. For legacy
observer-output/2.0 panels with multiple sources, the audit compares exact
excerpts against both the stored text and freshly parsed bytes at their
original Unicode scalar offsets. Counts are occurrences, not deduplicated
spans. Ambiguous source IDs and unreadable raw inputs are excluded before
quote comparison. Unbound summaries are never labels. A moved or missing
exact excerpt excludes the entire panel from ranking.

The optional review list contains hashes of the request ID, evidence ID,
raw bytes and quote, plus original and proposed half-open offsets for unique
matches. Repeated or missing matches have no proposed offset. Verify context
independently before issuing new evidence. The report does not change packs,
authorize a claim, update KG or train the native ordering policy.

## Observation vs. strict verification

The default `CLAW_VERIFICATION=extract` is an observer. An exact archived quote
can be auto-accepted for extraction; this does **not** establish its truth or
authorize an action. Inferred Python claims remain pending without attestation.
No local matching operation is labeled as a Claude call. Treat older provider
labels without receipts as unverified. SearchAPI and Perplexity discovery
return candidate URLs, never verified claims. Set SEARCH_API_KEY or
PERPLEXITY_API_KEY and opt into search_api or perplexity on both allowlists.
Native discovery also requires LLM_CLAW_SOURCE_ALLOWED_HOSTS and no seeds.

For a strict deployment configure the trusted process environment on both
acquisition and export (including offline export). Example hostnames only:

```sh
export CLAW_VERIFICATION=strict
export LLM_CLAW_PROVIDER_ALLOWLIST=crawler,claude
export LLM_CLAW_SOURCE_ALLOWED_HOSTS=city.example,registry.example
export CLAW_OFFICIAL_HOSTS=city.example
export CLAW_PUBLISHER_GROUPS='{"city.example":"city","registry.example":"registry"}'
export CLAW_VERIFIER_MODEL='<approved model ID>'
export CLAW_VERIFIER_BUDGET=4
```

Inject ANTHROPIC_API_KEY via the secret store, not task JSON. Only grant
`claude` in task.provider_policy.allowed_providers with explicit permission
to send subject, claim and two excerpts (up to 400 surrounding characters
per side) to Anthropic. The operator sets the call budget (0–16 per pack).
Python strict mode uses the release binary, or an absolute CLAW_TRUTH_BIN;
use CLAW_RUNTIME=rust to reproduce Rust parsing. The CLI does not read .env
in Rust. NOX should run a matching release; crawler-only tasks stay blocked.

Strict verification requires matching claim strings, two distinct operator-
mapped publishers over direct HTTPS, different document bytes and text,
reproducible local quotes, a supported verdict with invocation ID and hashes,
and no unmet requirement. Group mirrors together. Publisher mapping cannot
detect all syndication. The model is a veto, not an independent truth oracle.
Review evidence[].verification for diagnostics. A failed strict export has no
documents, evidence or claims. Do not reuse receipts across policy changes.
The archive and operator configuration are trusted local state; hashes detect
drift, not malicious replacement of the entire workspace.

Simulation requires an explicit Python Settings(simulation=True) test engine
and is isolated under .simulation. Public tasks cannot enable it. Simulated
packs cannot be exported to KG or used to train ordering. The local historical
replay on 2026-12-30 scanned 508 packs, excluded two simulated inputs and
retained eight training panels and one validation panel: hold, not evidence
of improved accuracy.

## Outcome calibration (offline)

`llm-claw learn --outcomes reviews.json --pin <trusted-file-sha256>` takes a
JSON array of independent review labels in strict mode. Each entry has
outcome_id, reviewer_id (opaque), reviewed_at (RFC3339 UTC), request_id,
pack_sha256 (exact archived bytes), evidence_id and accepted (boolean).
Obtain the digest separately from the reviewer. The command does not authenticate
reviewers or schedule itself. Keep labels outside agent-writable roots.

Only original, unordered strict packs passing current export checks qualify.
Reject duplicates by outcome and subject/host, and documents shared across
subjects. Keep the subject identifier stable across runs. A deterministic
subject hash reserves a holdout. Compare Laplace-smoothed host acceptance
rates with the training-wide rate via held-out Brier score (lower is better).
Require at least two hosts with 20 training examples each, at least 20
validation subjects, 10 validation examples per ranked host, a gain overall
and no per-host regression. Hold returns no order. A passing claw-outcomes/1
report requires separate operator approval and the approved_order.json pin
described above. Only existing seed order can change. This estimates reviewer
acceptance conditional on strict eligibility, not correctness of all claims.
It never rewrites confidence, expands permissions or deploys automatically.

## Measurements and default-switch gate

The benchmark example times 50 in-process executions after five warmups
using the local staff report, one fresh store per sample. It includes
source and pack writes, not store setup, process startup, network or KG.
It is not a competitor or end-to-end crawl comparison.

Separate parser replay (trial 06, `scripts/native_trial.py`):
manifest `9dc64dcfdc556ef0aae1b3dd1062132d29ac207555d082d4d7d0967f778ae724`.
508 historical packs, 1,457 HTML documents, 11 PDFs, 9,099 reference spans.
This evaluates the parser, not discovery, task reasoning or live websites.

| Metric | Python | Rust |
| --- | ---: | ---: |
| Matched quote spans | 8,002 | 7,951 |
| Parse P50 (ms) | 4.8685 | 2.186 |
| Parse P95 (ms) | 24.740 | 12.058 |
| Complete held-out HTML documents | 183/219 | 183/219 |

**Hold production cutover.** No HTML quote losses; 51 PDF quote losses
remain. There is no PDF or JSON holdout and no held-out quality gain.
Expand the frozen set and check provider and downstream parity before
changing defaults. The replay is not a large-scale PERFIT-Bench result.
