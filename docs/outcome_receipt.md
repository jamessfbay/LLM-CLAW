# Offline outcome receipts

`tools/outcome_receipt.py:verify(raw, pin)` returns a freshly decoded body
or raises `ValueError`. Pass UTF-8 JSON bytes (at most 4 MiB) containing only
`body` and `receipt`. Both the receipt and an independently trusted pin must
equal the lowercase SHA-256 hex digest of the complete body encoded with
`json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()`.

Required fields: a nonempty, unpadded string `case`, a 64-hex `source`,
positive integer epoch seconds `observed_at <= settled_at`, and literal
`production_authorized: false`. Extra JSON fields are bound too. Duplicate,
blank or invalid Unicode keys and nonfinite numbers are rejected.

The pin binds content, not publisher identity or the truth of the timestamps.
Keep the original bytes and external pin. Pass the returned dictionary unchanged
to split validation; reverify from bytes after any untrusted handoff.
