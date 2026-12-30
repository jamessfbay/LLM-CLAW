"""Bind Python transport receipts to actual input, verification policy and files."""
import hashlib
import json
import os
from pathlib import Path
import re

from llm_claw.exporters.kg import check_bytes
from llm_claw.models import EvidencePack


def fingerprint(payload, permissions=None) -> str:
    keys = ("CLAW_VERIFICATION", "CLAW_VERIFIER_MODEL", "CLAW_VERIFIER_BUDGET",
            "CLAW_PUBLISHER_GROUPS", "CLAW_OFFICIAL_HOSTS", "LLM_CLAW_PROVIDER_ALLOWLIST",
            "LLM_CLAW_SOURCE_ALLOWED_HOSTS")
    bound = ["claw-truth/v1", [os.getenv(k) for k in keys], payload, permissions]
    return hashlib.sha256(json.dumps(bound, sort_keys=True).encode()).hexdigest()


def snapshot(workspace: Path, request_id: str, signature: str, *, export=False, replay=False) -> dict:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", request_id):
        raise ValueError("invalid_request_id")
    root = workspace.resolve() / ".llm_claw"
    files = ["evidence_packs", "kg_exports"] if export else ["evidence_packs"]
    result = {"signature": signature}
    for kind in files:
        path = root / kind / f"{request_id}.json"
        if path.resolve() != path or not path.is_file():
            raise ValueError("artifact_missing")
        data = path.read_bytes()
        result[kind] = hashlib.sha256(data).hexdigest()
        if replay and kind == "evidence_packs":
            pack = EvidencePack.model_validate_json(data)
            if pack.simulated or pack.request_id != request_id or not all(
                check_bytes(s, workspace) for s in pack.raw_sources
            ):
                raise ValueError("artifact_changed")
    return result
