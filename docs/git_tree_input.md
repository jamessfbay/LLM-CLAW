# Pinned Git paths (development only)

Run `python3 -I tools/git_tree_input.py TREE_JSON_PATH` with Python 3.11+.
The parent supplies a regular local file containing the raw response from
`GET https://api.github.com/repos/{repo}/git/trees/{base}?recursive=1` and
one JSON object on stdin (illustrative pins):

```json
{"repo":"org/name","base":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","language":"ts","sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}
```

Stdout is one JSON object:

```json
{"files":["src/index.ts","tests/index.ts"],"tree":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","base":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}
```

The parent establishes repository and commit provenance. The CLI checks the
lowercase SHA-256 of the exact file bytes, including whitespace. The response
`sha` identifies the tree, not the requested 40-hex commit. Response URLs are
not used for attribution because GitHub may canonicalize repository names.

Paths are sorted, repository-relative and case-sensitive: `rust` selects
`.rs`; `ts` selects `.ts` and `.tsx`, including tests and declarations.
Only regular blobs (100644 and 100755) qualify. Symlinks, submodules and
directories are excluded. Unsafe or duplicate paths, non-directory ancestors,
invalid object IDs or modes, and missing or non-false `truncated` fail closed.

Errors exit nonzero with diagnostics on stderr and empty stdout.
`NODE_ENV=production` or `NOX_DEPLOY_LEARNING=1` disables the CLI.
It never fetches data, opens listed paths or executes repository code.
