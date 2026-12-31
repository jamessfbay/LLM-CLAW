"""Verify pinned offline outcomes without granting production authority."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re


# Callers can load this file directly under python -I, outside the repository.
_spec = spec_from_file_location(
    "decision_receipt", Path(__file__).resolve().with_name("decision_receipt.py")
)
_receipt = module_from_spec(_spec)
_spec.loader.exec_module(_receipt)


def _check_keys(value):
    if type(value) is dict:
        for key, item in value.items():
            if not key.strip() or re.search(r"[\ud800-\udfff]", key):
                raise ValueError("invalid outcome field name")
            _check_keys(item)
    elif type(value) is list:
        for item in value:
            _check_keys(item)


def verify(raw: bytes, pin: str) -> dict:
    """Return the complete verified body or raise ValueError. Supply a trusted pin."""
    body = _receipt.verify(raw, pin)
    try:
        _check_keys(body)
    except RecursionError:
        raise ValueError("outcome nesting too deep") from None
    case = body.get("case")
    source = body.get("source")
    observed = body.get("observed_at")
    settled = body.get("settled_at")
    if type(case) is not str or not case or case != case.strip() or re.search(r"[\ud800-\udfff]", case):
        raise ValueError("invalid outcome case")
    if type(source) is not str or not re.fullmatch(r"[0-9a-fA-F]{64}", source):
        raise ValueError("invalid outcome source")
    if type(observed) is not int or type(settled) is not int or not 0 < observed <= settled:
        raise ValueError("invalid outcome chronology")
    return body
