"""Verify an offline PERFIT-Bench receipt against an externally supplied pin."""
import hashlib
import json
import math
import re


def _unique(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate field")
        value[key] = item
    return value


def _finite(number):
    value = float(number)
    if not math.isfinite(value):
        raise ValueError("nonfinite value")
    return value


def verify(raw, expected):
    """Check aggregate bytes, not publisher identity. Never trust the embedded pin alone."""
    if (type(raw) is not bytes or len(raw) > 4 * 1024 * 1024
            or not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected)):
        raise ValueError("invalid receipt or pin")
    try:
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                         parse_float=_finite, parse_constant=_finite)
        if (not isinstance(doc, dict) or set(doc) != {"body", "receipt"}
                or doc["receipt"] != expected or not isinstance(doc["body"], dict)
                or doc["body"].get("production_authorized") is not False):
            raise ValueError
        data = json.dumps(doc["body"], sort_keys=True, separators=(",", ":"), allow_nan=False)
        if hashlib.sha256(data.encode()).hexdigest() != expected:
            raise ValueError
        return doc["body"]
    except (ValueError, RecursionError, OverflowError):
        raise ValueError("unverified offline receipt") from None
