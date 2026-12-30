"""Cross-language contract checks. Python is the test driver, not a runtime dependency."""
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import urlopen, Request

import pytest

from llm_claw.models import EvidencePack
from llm_claw.rpc import EngineRpcResponse, PROTOCOL_SCHEMA_HASH


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])


def wait_ready(port):
    for _ in range(60):
        try:
            with socket.create_connection(("127.0.0.1", int(port)), timeout=.15):
                return
        except OSError:
            time.sleep(.1)
    pytest.fail("server did not listen")


@pytest.mark.skipif(not os.getenv("CLAW_NATIVE_TEST"), reason="requires native service")
def test_rpc_kg(tmp_path):
    token = secrets.token_hex(32)
    port = free_port()
    binary = Path(os.environ["CLAW_NATIVE_TEST"]).resolve()
    fixture = Path("tests/fixtures/staff_report.html").resolve()
    env = {"NOX_ENGINE_RPC_TOKEN": token, "PATH": "", "LLM_CLAW_SOURCE_FILE_ROOTS": str(fixture.parent)}
    cmd = [binary, "--workspace", tmp_path]
    proc = subprocess.Popen([*cmd, "rpc", "--port", port], env=env)
    try:
        wait_ready(port)
        base = f"http://127.0.0.1:{port}"
        with pytest.raises(HTTPError) as err:
            urlopen(base + "/healthz", timeout=3)
        assert err.value.code == 401
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        assert not json.load(urlopen(Request(base + "/healthz", headers=headers), timeout=3))["action_authority"]
        task = {"entity": {"name": "Example Housing Project"}, "data_needed": ["planning status"],
                "seed_sources": [{"title": "Planning report", "provider": "crawler", "url": fixture.as_uri()}]}
        command = {"protocol_version": "3.5", "command_id": "test", "run_id": "local", "adapter_id": "claw",
                   "capability": "observer", "operation": "outcome", "input": task, "input_hash": "a" * 64,
                   "idempotency_key": "test", "fencing": {}, "lease_token": 7, "deadline": int(time.time()*1000)+30000}
        body = {"protocol_version": "3.5", "protocol_schema_hash": PROTOCOL_SCHEMA_HASH,
                "engine": "llm-claw", "command": command}
        req = Request(base + "/v3.5/invoke", data=json.dumps(body).encode(), headers=headers)
        for replayed in (False, True):
            reply = EngineRpcResponse.model_validate(json.load(urlopen(req, timeout=5)))
            assert reply.replayed is replayed
            pack = EvidencePack.model_validate(reply.reply.output)
            assert pack.evidence[0].decision_grade
        kg = json.loads(subprocess.check_output([*cmd, "export-kg", reply.reply.output["artifact_path"]], env=env))
        assert kg["claims"][0]["review_state"] == "auto_accepted"
        if os.getenv("CLAW_TEST_KG"):
            args = [os.environ["CLAW_TEST_KG"], "--workspace", tmp_path / "kg", "--json"]
            result = json.loads(subprocess.check_output([*args, "ingest", kg["artifact_path"]], timeout=30))
            assert result["ingest_status"] == "ingested"
            assert kg["claims"][0]["id"] in subprocess.check_output(
                [*args, "query", "planning status"], timeout=30, text=True)
        Path(reply.reply.output["raw_sources"][0]["raw_path"]).write_bytes(b"modified")
        with pytest.raises(HTTPError) as changed:
            urlopen(req, timeout=5)
        assert changed.value.code == 409
        assert json.load(changed.value)["error"]["code"] == "artifact_changed"
    finally:
        proc.terminate()
        proc.wait(timeout=5)


@pytest.mark.skipif(not os.getenv("CLAW_CDP_TEST"), reason="requires release test binary and Obscura")
def test_cdp(tmp_path):
    port = free_port()
    env = {"OBSCURA_CDP_TOKEN": secrets.token_hex(32), "HOME": str(tmp_path), "PATH": "", "CLAW_OBSCURA_PORT": port}
    proc = subprocess.Popen([Path(os.environ["CLAW_TEST_OBSCURA"]).resolve(), "serve", "--port", port, "--quiet"],
                            env=env, cwd=tmp_path)
    try:
        wait_ready(port)
        subprocess.run([os.environ["CLAW_CDP_TEST"], "--ignored", "browser::live_cdp", "--nocapture"],
                       env=env, check=True, timeout=60)
    finally:
        proc.terminate()
        proc.wait(timeout=5)
