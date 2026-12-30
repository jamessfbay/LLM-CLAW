# SWE transfer input (development only)

Run `python3 -I tools/transfer_input.py` with Python 3.11+ and one JSON object on stdin:

```json
{"issues":[{"id":"i1","group":"g1","question":"Check src/parser.rs","language":"rust","repo":"org/project"}],"files":{"rust":["src/lib.rs"],"ts":[]}}
```

All fields are required. Issue values are nonempty strings; language is `rust` or
`ts`. Both path arrays may be empty. Extra fields (including labels), duplicate
keys and malformed inputs fail with nonzero status and no output on stdout.
`NODE_ENV=production` and `NOX_DEPLOY_LEARNING=1` disable the command.

Stdout is one JSON object with `cases` in issue order and `input_hash`, the
lowercase SHA-256 of the entire input serialized with Python `json.dumps` using
`sort_keys=True, separators=(',', ':'), ensure_ascii=True`.

Each case contains `id`, `request` and `baseline`. The request preserves the
question verbatim and has `prefix: []`, `limit: 5` and `passages` of `{id,text}`.
Each basename identifies one passage with its language's paths and split keywords,
in first-seen order. Issue-only names are appended for that case alone. The
baseline is the first five sorted distinct explicit `.rs` or `.ts`/`.tsx` names.
Paths and issue text are data only. The adapter never opens supplied paths,
executes issue text, or produces scores or learning rows.
