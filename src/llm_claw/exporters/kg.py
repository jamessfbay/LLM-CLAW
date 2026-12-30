from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from llm_claw.models import EvidencePack


def strict_mode() -> bool:
    mode = os.getenv("CLAW_VERIFICATION", "extract")
    if mode not in {"strict", "extract"}:
        raise ValueError("invalid_verification_mode")
    return mode == "strict"


def native_check(operation: str, pack: EvidencePack, workspace: Path) -> dict:
    if operation not in {"attest", "check-export"} or pack.simulated:
        raise ValueError("invalid_verification_input")
    binary = Path(os.getenv("CLAW_TRUTH_BIN", Path(__file__).resolve().parents[3] / "target/release/llm-claw"))
    if not binary.is_absolute() or not binary.is_file():
        raise ValueError("native_truth_engine_required")
    keys = ("CLAW_VERIFICATION", "CLAW_VERIFIER_MODEL", "CLAW_VERIFIER_BUDGET",
            "CLAW_PUBLISHER_GROUPS", "LLM_CLAW_PROVIDER_ALLOWLIST", "ANTHROPIC_API_KEY",
            "CLAW_OFFICIAL_HOSTS", "LLM_CLAW_SOURCE_ALLOWED_HOSTS")
    result = subprocess.run([binary, operation, "--workspace", workspace.resolve()],
                            env={k:os.environ[k] for k in keys if k in os.environ},
                            input=pack.model_dump_json(), capture_output=True, text=True, timeout=210)
    if result.returncode:
        raise ValueError("native_verification_failed")
    return json.loads(result.stdout)


def original(pack: EvidencePack, workspace: Path) -> EvidencePack | None:
    if pack.simulated:
        raise ValueError("simulated_input")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", pack.request_id):
        raise ValueError("invalid_request_id")
    root = workspace.resolve() / ".llm_claw"
    path = root / "evidence_packs" / f"{pack.request_id}.json"
    if not path.is_file() or path.resolve() != path:
        return None
    saved = EvidencePack.model_validate_json(path.read_bytes())
    if saved.simulated or saved.entity != pack.entity or saved.request_id != pack.request_id:
        raise ValueError("invalid_source_pack")
    if saved.missing_data != pack.missing_data or len(saved.evidence) != len(pack.evidence):
        raise ValueError("incomplete_pack")
    return saved


def check_bytes(source, workspace: Path) -> bool:
    from llm_claw.pipeline.source_fetcher import _extract_file_text
    if not source.raw_path or not re.fullmatch(r"[0-9a-f]{64}", source.content_hash):
        return False
    path = Path(source.raw_path).absolute()
    root = workspace.resolve() / ".llm_claw" / "raw_sources"
    if path.parent != root or path.stem != source.content_hash or path.resolve() != path or not path.is_file():
        return False
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest() == source.content_hash and _extract_file_text(path, data) == source.text


def export_for_llm_kg(pack: EvidencePack, workspace: Path | None = None) -> dict:
    workspace = workspace or Path.cwd()
    saved = original(pack, workspace)
    if strict_mode() or (saved and saved.structured_data.get("execution_mode") == "strict"):
        return native_check("check-export", pack, workspace)
    for ids in ([s.id for s in pack.raw_sources], [e.id for e in pack.evidence], [e.claim_id for e in pack.evidence]):
        if len(ids) != len(set(ids)) or not all(ids):
            raise ValueError("ambiguous_record")
    documents = []
    evidence_records = []
    claims = []
    raw_sources = {}
    originals = {item.id:item for item in saved.evidence} if saved else {}
    if saved and set(originals) != {e.id for e in pack.evidence}:
        raise ValueError("incomplete_evidence")

    for source in pack.raw_sources:
        if not saved or source not in saved.raw_sources or not check_bytes(source, workspace):
            continue
        raw_sources[source.id] = source
        documents.append(
            {
                "id": source.id,
                "title": source.source_title,
                "source_path": source.raw_path or source.source_url,
                "source_type": _kg_source_type(source.source_type),
                "content": source.text,
                "hash": source.content_hash,
                "metadata": {
                    "source_url": source.source_url,
                    "publisher": source.publisher,
                    "retrieved_at": source.retrieved_at.isoformat(),
                    "llm_claw_source_type": source.source_type,
                },
            }
        )

    for item in pack.evidence:
        evidence_id = item.id
        source = raw_sources.get(item.source_id or "")
        decision_grade = bool(
            item.decision_grade
            and originals.get(item.id) == item
            and item.claim == item.evidence_text
            and source
            and item.source_url == source.source_url
            and item.quote_end - item.quote_start == len(item.evidence_text)
            and item.evidence_text.strip()
            and source.content_hash == item.raw_content_hash
            and source.text[item.quote_start:item.quote_end] == item.evidence_text
        )
        evidence_records.append(
            {
                "id": evidence_id,
                "source_id": item.source_id,
                "quote": item.evidence_text,
                "page_number": item.page_number,
                "url": item.source_url,
                "source_mode": "native_text",
                "confidence": item.confidence,
                "review_state": "auto_accepted" if decision_grade else "pending_review",
                "source_content_hash": item.raw_content_hash,
                "quote_start": item.quote_start,
                "quote_end": item.quote_end,
                "observed_at": item.observed_at.isoformat() if item.observed_at else None,
                "extractor_version": item.extractor_version,
                "governance_notes": (
                    "Exact quote bound to an immutable LLM-CLAW raw source."
                    if decision_grade
                    else "Quote is not position-bound to an immutable raw source and requires review."
                ),
            }
        )
        claims.append(
            {
                "id": item.claim_id,
                "text": item.claim,
                "source_ids": [item.source_id] if item.source_id else [],
                "evidence_ids": [evidence_id] if evidence_id else [],
                "confidence": item.confidence,
                "status": "active" if decision_grade else "uncertain",
                "review_state": "auto_accepted" if decision_grade else "pending_review",
                "observed_at": item.observed_at.isoformat() if item.observed_at else None,
                "governance_notes": "LLM provider summaries were not used as final facts.",
            }
        )

    return {
        "format": "llm-kg-import",
        "contract_version": "evidence-import/2.0",
        "request_id": pack.request_id,
        "documents": documents,
        "evidence": evidence_records,
        "claims": claims,
        "missing_data": pack.missing_data,
        "recommended_next_actions": pack.recommended_next_actions,
    }


def _kg_source_type(source_type: str) -> str:
    if "pdf" in source_type:
        return "pdf"
    if source_type in {"official_html", "webpage", "local_html", "government_api"}:
        return "md"
    return "txt"
