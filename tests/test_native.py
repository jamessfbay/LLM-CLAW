import hashlib
import os
import secrets
import socket
import subprocess
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from llm_claw import native
from llm_claw.config import Settings
from llm_claw.models import CandidateSource
from llm_claw.pipeline import source_fetcher as fetcher


def test_invalid_runtime(monkeypatch):
    monkeypatch.setenv("CLAW_RUNTIME", "other")
    with pytest.raises(native.NativeError):
        native.mode()


def test_shadow_does_not_change_output(monkeypatch, caplog):
    monkeypatch.setenv("CLAW_RUNTIME", "shadow")
    monkeypatch.setattr(native, "parse", lambda *_: "different")
    assert native.extract(Path("a.html"), b"a", lambda *_: "original") == "original"
    assert "parse_mismatch" in caplog.text


def test_hybrid_dispatch(monkeypatch):
    monkeypatch.setenv("CLAW_RUNTIME", "hybrid")
    monkeypatch.setattr(native, "parse", lambda *_: "rust")
    for suffix, expected in (("pdf", "legacy"), ("json", "legacy"), ("html", "rust")):
        assert native.extract(Path(f"test.{suffix}"), b"data", lambda *_: "legacy") == expected


def test_wrong_quote_cannot_pass(monkeypatch):
    monkeypatch.setenv("CLAW_RUNTIME", "rust")
    monkeypatch.setattr(native.pool, "call", lambda **_: [[0, 2]])
    with pytest.raises(native.NativeError, match="invalid_quote_span"):
        native.quote_offsets("anything", ["hi"])


def test_no_replay_for_denied_http(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAW_RUNTIME", "rust")
    monkeypatch.setenv("CLAW_RUST_HTTP", "1")
    monkeypatch.setenv("CLAW_ENABLE_BROWSER_FETCH", "1")
    monkeypatch.setattr(fetcher, "_public_url_error", lambda *_: None)
    monkeypatch.setattr(native, "fetch", lambda url, *_: (b"", "", "", 403, url))
    for name in ["_browser_fetch", "_curl_fetch", "_node_fetch"]:
        monkeypatch.setattr(fetcher, name, lambda *_: pytest.fail("must not retry denial"))
    source = CandidateSource(provider="crawler", title="test", url="https://example.org/")
    sources, diag = fetcher.SourceFetcher(Settings(workspace=tmp_path)).fetch_with_diagnostics([source])
    assert not sources and diag[0].http_status == 403


def test_obscura_local_only(monkeypatch):
    monkeypatch.setenv("CLAW_BROWSER_ENGINE", "obscura")
    monkeypatch.setenv("OBSCURA_CDP_TOKEN", "example")
    monkeypatch.setenv("CLAW_OBSCURA_PORT", "9222")
    engine = Mock()
    fetcher._connect_browser(engine)
    engine.connect_over_cdp.assert_called_once_with(
        "ws://127.0.0.1:9222", headers={"Authorization": "Bearer example"}, timeout=5000)
    monkeypatch.setenv("CLAW_OBSCURA_PORT", "1234@external.example")
    with pytest.raises(native.NativeError):
        fetcher._connect_browser(engine)


@pytest.mark.skipif(not os.getenv("CLAW_RUST_BIN"), reason="build the native worker first")
def test_worker_fetch_and_bind(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAW_RUNTIME", "rust")
    path = tmp_path / "example.html"
    path.write_text("<title>公告</title><p>Filing 6-K: evidence acquired and retained for review.</p>")
    source = CandidateSource(provider="crawler", title="local", url=path.as_uri())
    settings = Settings(workspace=tmp_path, source_file_roots=[tmp_path])
    sources, diag = fetcher.SourceFetcher(settings).fetch_with_diagnostics([source])
    assert diag[0].status == "fetched"
    raw = sources[0]
    assert raw.content_hash == hashlib.sha256(path.read_bytes()).hexdigest()
    assert native.quote_offsets(raw.text, ["6-K", "absent"]) == [raw.text.index("6-K"), -1]
    with pytest.raises(native.NativeError, match="private_network"):
        native.fetch("http://127.0.0.1/", ["127.0.0.1"], "test", 128)


@pytest.mark.skipif(not os.getenv("CLAW_TEST_HTTP"), reason="opt-in live HTTP test")
def test_rust_http_live(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAW_RUNTIME", "rust")
    monkeypatch.setenv("CLAW_RUST_HTTP", "1")
    settings = Settings(workspace=tmp_path, source_allowed_hosts=["example.org"])
    source = CandidateSource(provider="crawler", title="example", url="https://example.org/")
    sources, diag = fetcher.SourceFetcher(settings).fetch_with_diagnostics([source])
    assert sources and "Example Domain" in sources[0].text, diag
    assert diag[0].fetch_mode == "rust_http" and diag[0].http_status == 200


@pytest.mark.skipif(not os.getenv("CLAW_TEST_OBSCURA"), reason="opt-in live CDP test")
def test_obscura_live(tmp_path, monkeypatch):
    binary = Path(os.environ["CLAW_TEST_OBSCURA"]).resolve()
    token = secrets.token_urlsafe()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = str(listener.getsockname()[1])
    monkeypatch.setenv("CLAW_BROWSER_ENGINE", "obscura")
    monkeypatch.setenv("CLAW_OBSCURA_PORT", port)
    monkeypatch.setenv("OBSCURA_CDP_TOKEN", token)
    proc = subprocess.Popen([str(binary), "serve", "--port", port, "--quiet"], cwd=tmp_path,
                            env={"HOME": str(tmp_path), "OBSCURA_CDP_TOKEN": token})
    try:
        for _ in range(50):
            try:
                with socket.create_connection(("127.0.0.1", int(port)), timeout=0.1):
                    break
            except OSError:
                time.sleep(.1)
        for _ in range(2):
            body, _, url = fetcher._browser_fetch("https://example.org/", "CLAW integration test", ["example.org"])
            assert b"Example Domain" in body and url.startswith("https://example.org")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
