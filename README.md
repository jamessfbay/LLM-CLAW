# LLM-CLAW

**Standalone Rust engine:** [CLI, RPC, browser setup and validation](docs/RUST_ENGINE.md).
Build with `cargo build --release --locked`. The Rust executable
`target/release/llm-claw` does not launch Python. Existing Python installations
and NOX defaults remain unchanged pending PDF and JSON validation.
The [optional parser worker](docs/NATIVE.md) is a separate compatibility path.

When used with NOX, LLM-CLAW is an observer only. `observer-output/2.0` binds
decision-grade quotations to immutable raw-source hashes and exact text spans;
confidence and provider agreement do not grant authority.

LLM-CLAW is a Source Linked Data Acquisition Agent for evidence-backed agent systems. It discovers candidate sources, fetches raw HTML/PDF/government API records, extracts evidence, and exports auditable Evidence Packs for LLM-KG.

```text
data need
  -> query planning
  -> provider routing
  -> candidate source discovery
  -> raw source fetch
  -> content and evidence extraction
  -> normalization and confidence scoring
  -> Evidence Pack
```

The core governance rule is strict: LLM providers can create candidates, analysis notes, or verification notes, but final facts must be tied to raw fetched sources.

## Python installation

```bash
python3 -m pip install -e ".[dev]"
```

## Python CLI

```bash
llm-claw providers list
llm-claw task create examples/project_research.json
llm-claw run examples/project_research.json --output tmp/evidence_pack.json
llm-claw export-kg tmp/evidence_pack.json --workspace ../LLM-KG --output tmp/llm_kg_import.json
```

Evidence Packs are always persisted under `.llm_claw/evidence_packs/`. When `export-kg` receives `--workspace`, the canonical import artifact is persisted under `.llm_claw/kg_exports/` and the JSON output includes `artifact_path`.

For government sites that return CDN block pages, source acquisition retries Python HTTP, curl, a dependency-free Node fetch fallback, and optionally Playwright when `CLAW_ENABLE_BROWSER_FETCH=1`. Every attempt remains visible in `source_fetch_diagnostics`.

### FinQA evidence probe (development only)

Use Python 3.11+ and a local FinQA JSON array. Supply the trusted lowercase
SHA256 of the exact file bytes. No network or package installation is needed.

```bash
printf '%s\n' '{"indices":[2,0,2]}' | python3 -I tools/dev_probe_source.py "$DATASET_PATH" "$SHA256"
```

The single JSON response contains `dataset` (the verified pin), `requests`
(`question` from `qa.question`, `pre_text`, `post_text`, `table` only), and aligned
`references` (`index`, `sha256`). Zero-based indices retain order and duplicates.
Each reference hashes the compact, sorted-key, ASCII-escaped JSON request.
Errors exit nonzero with a diagnostic on stderr and no response on stdout.

### NOX Runtime Protocol

`run` and `export-kg` support the optional NOX v1 harness protocol:

```bash
llm-claw run task.json --workspace . --event-stream --runtime-context runtime-command.json
llm-claw export-kg pack.json --workspace . --event-stream --runtime-context runtime-command.json
```

The commands emit NDJSON progress, artifact and terminal events. Operation receipts under `.llm_claw/operations/` make retries idempotent; reusing a key with a different input hash is rejected. Without `--event-stream`, CLI behavior is unchanged.

### Persistent NOX Runtime v3.5 RPC

For production integration, run one authenticated loopback service instead of
starting a Python process for every decision:

```bash
NOX_ENGINE_RPC_TOKEN='<random-secret-at-least-32-characters>' \
  llm-claw-rpc --host 127.0.0.1 --port 7401 --workspace /srv/nox/engines/claw
```

The service accepts only `observer/outcome`, cannot receive an authorization
permit or model credential, and persists idempotency receipts. The v1 event
stream remains a migration fallback.

## Environment

- `LLM_CLAW_WORKSPACE`: workspace path; defaults to current directory.
- `LLM_CLAW_PROVIDER_ALLOWLIST`: comma-separated provider names.
- For planned public original-document checks, `aisa_exa` can use the existing `AISA_API_KEY` to find candidate URLs. It uses one marked query in place of the OpenAI corroboration lane when both are planned and Exa is enabled and available to the router. Exa highlights do not count as source evidence; the crawler still fetches and extracts the original page.
- `LLM_CLAW_REQUIRE_RAW_SOURCE_FETCH`: defaults to `true`.
- `LLM_CLAW_CACHE_DIR`: defaults to `.llm_claw/cache`.
- `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `PERPLEXITY_API_KEY`, `OPENAI_API_KEY`, `SEARCH_API_KEY`: enable optional providers.
- `github`, `hacker_news`, and `stack_exchange` discover public pain authors for candidate-buyer research. `GITHUB_TOKEN` raises GitHub API limits; the providers preserve only public handles, profiles, source URLs, and timestamps, and every source still requires raw fetch and evidence extraction.
- `AISA_API_KEY`: enables selected AIsa-backed sources and enrichments when each task also allows the provider. `aisa_reddit` and `aisa_twitter` find public pain authors; `aisa_apollo_people` finds named economic buyers with public LinkedIn profile URLs; `aisa_tavily` discovers or fetches public pages; `aisa_scholar` is reserved for deep research; `aisa_jina_rerank` only reorders candidates; `aisa_similarweb` adds a traffic estimate for an explicit competitor domain. X and Apollo results retain their provider, original URL, request trace and retrieval time, but do not prove purchase intent.
- `LLM_CLAW_AISA_*` bounds queries, fallback extracts, Reddit comment fetches, rerank candidates, and Similarweb domains. Apollo searches are followed by at most `LLM_CLAW_AISA_APOLLO_PEOPLE_MAX_ENRICHMENTS` public-profile matches per query. Personal email, phone, and waterfall enrichment remain disabled. See `.env.example` for defaults.

Copy `.env.example` to `.env` for local use. Do not commit `.env`; it is ignored because it contains API keys.

## Python API

```python
from llm_claw import run_task, export_for_llm_kg

pack = run_task("examples/project_research.json")
kg_payload = export_for_llm_kg(pack)
```
