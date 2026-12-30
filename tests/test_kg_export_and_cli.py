import json
import os
from pathlib import Path

import pytest

from llm_claw.api import export_for_llm_kg, run_task
from llm_claw.cli import main


@pytest.fixture
def task_path(tmp_path: Path) -> Path:
    raw = tmp_path / "report.html"
    raw.write_bytes(Path("tests/fixtures/staff_report.html").read_bytes())
    task = json.loads(Path("examples/project_research.json").read_text())
    task["provider_policy"]["allowed_providers"] = ["crawler"]
    task["seed_sources"] = [{"provider":"crawler","title":"Staff report","url":raw.as_uri()}]
    path = tmp_path / "task.json"
    path.write_text(json.dumps(task))
    return path


def test_kg_export_maps_pack_to_documents_evidence_and_claims(task_path: Path, tmp_path: Path) -> None:
    pack = run_task(task_path, workspace=tmp_path)
    payload = export_for_llm_kg(pack, workspace=tmp_path)

    assert payload["format"] == "llm-kg-import"
    assert payload["contract_version"] == "evidence-import/2.0"
    assert payload["documents"]
    assert payload["evidence"]
    assert payload["claims"]
    assert payload["claims"][0]["evidence_ids"]
    assert pack.evidence[0].claim != pack.evidence[0].evidence_text
    assert payload["claims"][0]["review_state"] == "pending_review"
    assert payload["evidence"][0]["source_content_hash"]
    assert payload["evidence"][0]["quote_end"] > payload["evidence"][0]["quote_start"]


def test_kg_export_downgrades_tampered_quote_binding(task_path: Path, tmp_path: Path) -> None:
    pack = run_task(task_path, workspace=tmp_path)
    pack.evidence[0].quote_start = 1
    pack.evidence[0].quote_end = len(pack.evidence[0].evidence_text)

    payload = export_for_llm_kg(pack, workspace=tmp_path)

    assert payload["evidence"][0]["review_state"] == "pending_review"
    assert payload["claims"][0]["status"] == "uncertain"


def test_cli_run_writes_valid_evidence_pack(task_path: Path, tmp_path: Path) -> None:
    output = tmp_path / "pack.json"

    main(["run", str(task_path), "--workspace", str(tmp_path), "--output", str(output)])

    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["request_id"]
    assert data["evidence"]
    assert (tmp_path / ".llm_claw" / "evidence_packs" / f"{data['request_id']}.json").exists()


def test_cli_export_kg_writes_payload(task_path: Path, tmp_path: Path) -> None:
    pack = run_task(task_path, workspace=tmp_path)
    pack_path = tmp_path / "pack.json"
    kg_path = tmp_path / "kg.json"
    pack_path.write_text(pack.model_dump_json(indent=2), encoding="utf-8")

    main(["export-kg", str(pack_path), "--output", str(kg_path)])

    data = json.loads(kg_path.read_text(encoding="utf-8"))
    assert data["format"] == "llm-kg-import"


def test_cli_export_kg_persists_canonical_artifact(task_path: Path, tmp_path: Path, capsys) -> None:
    pack = run_task(task_path, workspace=tmp_path)
    pack_path = tmp_path / ".llm_claw" / "evidence_packs" / f"{pack.request_id}.json"

    main(["export-kg", str(pack_path), "--workspace", str(tmp_path)])

    data = json.loads(capsys.readouterr().out)
    artifact_path = Path(data["artifact_path"])
    assert artifact_path == tmp_path / ".llm_claw" / "kg_exports" / f"{pack.request_id}.json"
    assert artifact_path.exists()


@pytest.mark.skipif(not os.getenv("CLAW_NATIVE_TEST"), reason="requires Rust verification binary")
def test_strict_bridge_with_real_local_bytes(task_path, tmp_path, monkeypatch):
    monkeypatch.setenv("CLAW_VERIFICATION", "strict")
    monkeypatch.setenv("CLAW_RUNTIME", "rust")
    monkeypatch.setenv("CLAW_TRUTH_BIN", str(Path(os.environ["CLAW_NATIVE_TEST"]).resolve()))
    monkeypatch.setenv("LLM_CLAW_PROVIDER_ALLOWLIST", "crawler,claude")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    task = json.loads(task_path.read_text())
    task["provider_policy"]["allowed_providers"].append("claude")
    pack = run_task(task, workspace=tmp_path)
    assert pack.evidence and pack.evidence[0].verification["verdict"] == "unverified_source"
    assert not pack.structured_data["production_eligible"]
    payload = export_for_llm_kg(pack, workspace=tmp_path)
    assert payload["missing_data"] and not any(payload[k] for k in ("claims","documents","evidence"))
    monkeypatch.setenv("CLAW_VERIFICATION", "extract")
    assert not export_for_llm_kg(pack, workspace=tmp_path)["claims"]
