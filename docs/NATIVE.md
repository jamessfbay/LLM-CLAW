# Native acquisition and quote replay

Status: opt-in. The worker is not a replacement for the public CLI or a new authority.
It has no knowledge-store credentials. It returns bytes, extracted text or offsets, not a
judgement about the truth of a claim.

## P1–P4: run the worker

From the repository root, using an edition-2024 toolchain (tested with Rust 1.98):

```sh
cargo build --release --locked
export CLAW_RUST_BIN="$PWD/target/release/llm-claw-rs"
export CLAW_RUNTIME=shadow
.venv/bin/llm-claw run examples/project_research.json --workspace "$PWD/tmp/native-demo"
```

Use the same variables in the trusted CLAW workspace environment for the NOX CLI
adapter or restart the existing authenticated RPC service with them. Do not allow a
request to choose the executable, workspace, mode or CDP endpoint. The example needs
configured search access; without it no results are fabricated. Use new request IDs
after verification policy changes. Old receipts without integrity bindings are refused.

| CLAW_RUNTIME | File parsing | Quote binding |
| --- | --- | --- |
| python (default) | Existing Python parsers | Python |
| shadow | Return Python; compare Rust on the same bytes, log mismatches | Python; compare Rust |
| hybrid | Rust HTML/HTM, Python PDF and JSON | Rust, check returned spans in Python |
| rust | Rust HTML, PDF and JSON | Rust, check returned spans in Python |

Reset to python and restart long-running callers to roll back. No stored evidence is
migrated. html5ever tokenizes in source order. PDF extraction is experimental:
page boundaries and whitespace can differ from pypdf. Image-only PDFs do not get
synthetic OCR text. Rust requires UTF-8 for HTML/JSON. A failed parse is not evidence.
Source metadata records the parser and, when used, the browser engine.

The internal worker takes newline-delimited JSON on stdin (`once` or `serve`).
There is no listener. Maximum four worker processes per Python process, 25-second
call watchdog, 64 MiB request line, 32 MiB document cap, up to eight ordered
operations per batch with four Rayon threads. Each process keeps up to 16 small
parsed texts by format and SHA-256. The cache never authorizes a fetch.
Example request: `{"op":"bind","text":"City approved","quotes":["approved","absent"]}`.
Response: `{"ok":true,"result":[[5,13],null]}`. Other operations are
`health`, `parse` (format, data as base64, sha256) and `fetch`
(url, allowed_hosts, user_agent, limit). This is a trusted local IPC interface;
do not expose it directly to network clients.

Set `CLAW_RUST_HTTP=1` **and** `LLM_CLAW_SOURCE_ALLOWED_HOSTS=example.org`
with hybrid/rust to opt into the direct transport. It rejects redirects, non-2xx
responses and non-public targets, checks DNS answers, pins the addresses and
disables proxy inheritance. Configure a network egress boundary independently,
especially for browser rendering. The browser uses its own network stack.
Python still controls provider routing, decoding, raw persistence, diagnostics,
claim extraction, evidence packs, KG export, receipts, CLI and RPC v3.5.
There is no change to NOX approvals, KG writes, KEE learning or Runner authority.

### Optional Obscura

Install the browser extra with `.venv/bin/python -m pip install -e '.[browser]'`.
Use the standard [Obscura release](https://github.com/h4ckf0r0day/obscura/releases/tag/v0.3.0)
on a dedicated host or sandbox. Run a persistent loopback service with a random
`OBSCURA_CDP_TOKEN` provided to the service and CLAW by the operator.

```sh
obscura serve --host 127.0.0.1 --port 9222 --workers 2
```

Set `CLAW_ENABLE_BROWSER_FETCH=1`, `CLAW_BROWSER_ENGINE=obscura` and
`CLAW_OBSCURA_PORT=9222` for CLAW. Optional fallback for short/empty HTML:
two browser slots, fresh contexts, HTTP(S) GET/HEAD route checks and final URL
checks. Browser interception is not a network sandbox. Never enable private network
access. Chromium remains a separate operator choice, not an automatic retry on denial.
No automatic downloads occur during acquisition.

## P5–P7: reproducible shadow trial

With PERFIT-Bench and PERFITRSI checked out as siblings:

```sh
PYTHONPATH=src:../PERFIT-Bench:../PERFITRSI/src .venv/bin/python scripts/native_trial.py --output tmp/trial-new
cargo test --release --locked
.venv/bin/python -m pytest -q
CLAW_RUNTIME=rust .venv/bin/python -m pytest -q
CLAW_TEST_HTTP=1 CLAW_TEST_OBSCURA=/absolute/path/to/obscura .venv/bin/python -m pytest -q tests/test_native.py -k live
```

Use a fresh output directory. Live tests contact example.org; the CDP test starts
and stops a private temporary service. The offline trial needs raw files and packs
under `.llm_claw` (override with `--root`). Keep those bytes for replay. It stores
a hashed manifest, policy history, frozen SQLite suite, receipt-backed reviews
and report locally. Compare manifest hashes before comparing runs. No source text
or token is included in a policy. Costs are measured, so proposed rules may vary.

The trial deduplicates exact spans per content hash, rechecks file hashes and groups
by hostname before splitting. Unbound records are excluded, not relabelled. The
learner sees format, size bucket and table presence. It uses full-span preservation
and parse time in training, checks proposals against validation and cannot deploy.
A separate PERFIT-Bench review checks whether all historical spans on each held-out
document still match at their original Unicode offsets. Missing format coverage,
lost quotes, input integrity errors and native errors block rollout. A passing
report would still require independent approval and fresh unseen data.

### Local paired run (not an end-to-end benchmark)

Manifest: `9dc64dcfdc556ef0aae1b3dd1062132d29ac207555d082d4d7d0967f778ae724`.
508 packs, 1,468 labelled documents, 9,099 distinct historical spans.
1,060 training / 189 validation / 219 held out. All held-out documents were HTML.

| Path | P50 ms | P95 ms | Reproduced spans | Held-out complete documents |
| --- | ---: | ---: | ---: | ---: |
| Python | 4.969 | 26.150 | 8,002 | 183/219 |
| Rust | 2.234 | 12.890 | 7,939 | 183/219 |
| Hybrid (derived per-file selection) | 2.234 | 13.116 | 8,002 | 183/219 |

Single local pass, resident IPC included, file read/network/model/graph work excluded.
This measures historical offset compatibility, not factual accuracy. One HTML file
differed in text but no previously reproduced HTML span was lost. Rust lost 63
PDF spans. No labelled JSON and no held-out PDF. The Python parser itself could
not reproduce 1,097 old spans. Repeated evaluation on this roster is regression
testing, not an independent final trial. Release **hold**: no evidence gain,
PDF regression and insufficient format coverage.
