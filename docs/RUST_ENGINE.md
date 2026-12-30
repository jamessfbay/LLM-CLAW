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
