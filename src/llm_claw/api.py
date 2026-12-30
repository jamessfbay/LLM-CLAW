from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llm_claw.config import Settings
from llm_claw.exporters.kg import export_for_llm_kg as _export_for_llm_kg, strict_mode, native_check
from llm_claw.models import AcquisitionTask, EvidencePack, JsonLike
from llm_claw.pipeline import DataAcquisitionEngine


def create_task(payload: JsonLike, workspace: Path | None = None) -> AcquisitionTask:
    task = _load_task(payload)
    settings = Settings.from_env(workspace)
    task_dir = settings.workspace / ".llm_claw" / "tasks"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / f"{task.id}.json").write_text(task.model_dump_json(indent=2), encoding="utf-8")
    return task


def run_task(task_id_or_payload: JsonLike, workspace: Path | None = None, *, network: bool = True) -> EvidencePack:
    settings = Settings.from_env(workspace)
    task = _load_task_or_id(task_id_or_payload, settings.workspace)
    strict = strict_mode()
    if not network:
        if any(not seed.url.startswith("file://") for seed in task.seed_sources):
            raise ValueError("network_disabled")
        settings.provider_allowlist = ["crawler"]
        settings.network_access = False
    pack = DataAcquisitionEngine(settings).run(task)
    if pack.simulated:
        raise ValueError("simulated_input")
    if strict:
        if network and "claude" in task.provider_policy.allowed_providers:
            pack = EvidencePack.model_validate(native_check("attest", pack, settings.workspace))
        else:
            pack.structured_data["execution_mode"] = "strict"
            pack.missing_data.append("Semantic verification not permitted.")
    out_dir = settings.workspace / ".llm_claw" / "evidence_packs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{pack.request_id}.json").write_text(pack.model_dump_json(indent=2), encoding="utf-8")
    return pack


def export_for_llm_kg(
    evidence_pack: EvidencePack | dict[str, Any] | str | Path,
    workspace: Path | None = None,
) -> dict[str, Any]:
    pack = _load_pack(evidence_pack)
    settings = Settings.from_env(workspace)
    payload = _export_for_llm_kg(pack, settings.workspace)
    if workspace is not None:
        out_dir = settings.workspace / ".llm_claw" / "kg_exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = out_dir / f"{pack.request_id}.json"
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        payload["artifact_path"] = str(output_path)
    return payload


def _load_task_or_id(value: JsonLike, workspace: Path) -> AcquisitionTask:
    if isinstance(value, str) and not value.strip().startswith("{"):
        candidate = workspace / ".llm_claw" / "tasks" / f"{value}.json"
        if candidate.exists():
            return _load_task(candidate)
    return _load_task(value)


def _load_task(value: JsonLike) -> AcquisitionTask:
    if isinstance(value, AcquisitionTask):
        return value
    if isinstance(value, dict):
        return AcquisitionTask.model_validate(value)
    path = Path(value)
    data = json.loads(path.read_text(encoding="utf-8"))
    return AcquisitionTask.model_validate(data)


def _load_pack(value: EvidencePack | dict[str, Any] | str | Path) -> EvidencePack:
    if isinstance(value, EvidencePack):
        return value
    if isinstance(value, dict):
        return EvidencePack.model_validate(value)
    path = Path(value)
    data = json.loads(path.read_text(encoding="utf-8"))
    return EvidencePack.model_validate(data)
