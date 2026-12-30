"""Opt-in Rust compute workers. No file paths, credentials or provider tokens on the wire."""
from __future__ import annotations

import atexit
import base64
import hashlib
import json
import logging
import os
import shutil
import subprocess
from contextlib import suppress
from pathlib import Path
from queue import Empty, LifoQueue
from threading import Timer

_LOG = logging.getLogger(__name__)


class NativeError(RuntimeError):
    pass


def mode() -> str:
    value = os.getenv("CLAW_RUNTIME", "python")
    if value not in {"python", "shadow", "hybrid", "rust"}:
        raise NativeError("invalid_claw_runtime")
    return value


def use_http() -> bool:
    return mode() in {"rust", "hybrid"} and os.getenv("CLAW_RUST_HTTP") == "1"


class Pool:
    def __init__(self, size: int = 4):
        self.free = LifoQueue(maxsize=size)
        for _ in range(size):
            self.free.put(None)

    @staticmethod
    def _stop(proc):
        if proc is not None:
            with suppress(ProcessLookupError):
                proc.kill()
            proc.wait()
            proc.stdin.close()
            proc.stdout.close()

    def close(self):
        with suppress(Empty):
            while True:
                self._stop(self.free.get_nowait())

    def call(self, **request):
        try:
            worker = self.free.get(timeout=25)
        except Empty as exc:
            raise NativeError("worker_busy") from exc
        try:
            if worker is None:
                binary = os.getenv("CLAW_RUST_BIN") or shutil.which("llm-claw-rs")
                if not binary:
                    raise NativeError("rust_binary_missing")
                worker = subprocess.Popen([str(Path(binary).resolve()), "serve"], env={},
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            timer = Timer(25, worker.kill)
            timer.daemon = True
            timer.start()
            try:
                worker.stdin.write(json.dumps(request, ensure_ascii=False).encode() + b"\n")
                worker.stdin.flush()
                line = worker.stdout.readline(256 * 1024 * 1024)
                if not line.endswith(b"\n"):
                    raise ValueError("incomplete response")
                result = json.loads(line)
                if not isinstance(result, dict) or type(result.get("ok")) is not bool:
                    raise ValueError("invalid response")
            finally:
                timer.cancel()
                timer.join()
        except (ValueError, OSError) as exc:
            self._stop(worker)
            worker = None
            raise NativeError("rust_worker_failed") from exc
        finally:
            self.free.put(worker)
        if not result["ok"]:
            raise NativeError(result["error"])
        return result["result"]


pool = Pool()
atexit.register(pool.close)


def parse(path: Path, data: bytes) -> str:
    fmt = {".json": "json", ".geojson": "json", ".pdf": "pdf"}.get(path.suffix.lower(), "html")
    digest = hashlib.sha256(data).hexdigest()
    reply = pool.call(op="parse", format=fmt, sha256=digest, data=base64.b64encode(data).decode())
    if reply["sha256"] != digest:
        raise NativeError("parse_hash_mismatch")
    return reply["text"]


def fetch(url: str, hosts: list[str], user_agent: str, limit: int):
    if not hosts:
        raise NativeError("rust_http_requires_allowed_hosts")
    reply = pool.call(op="fetch", url=url, allowed_hosts=hosts, user_agent=user_agent, limit=limit)
    data = base64.b64decode(reply["data"], validate=True)
    if hashlib.sha256(data).hexdigest() != reply["sha256"]:
        raise NativeError("transport_hash_mismatch")
    return data, reply["content_type"], reply["encoding"], reply["status"], reply["url"]


def parser_name(path: Path) -> str:
    runtime = mode()
    if runtime == "rust" or (runtime == "hybrid" and path.suffix.lower() in {".html", ".htm"}):
        return "rust"
    return "python"


def extract(path, data, legacy_parser):
    if parser_name(path) == "rust":
        return parse(path, data)
    baseline = legacy_parser(path, data)
    if mode() == "shadow":
        try:
            if parse(path, data) != baseline:
                _LOG.warning("claw.shadow.parse_mismatch sha256=%s", hashlib.sha256(data).hexdigest())
        except NativeError as exc:
            _LOG.warning("claw.shadow.parse_failed %s", exc)
    return baseline


def quote_offsets(text: str, quotes: list[str]) -> list[int]:
    runtime = mode()
    if runtime != "python":
        try:
            spans = pool.call(op="bind", text=text, quotes=quotes)
            if not isinstance(spans, list) or len(spans) != len(quotes):
                raise NativeError("invalid_quote_count")
            offsets = []
            for span, quote in zip(spans, quotes, strict=True):
                if span is None:
                    offsets.append(-1)
                elif (isinstance(span, list) and len(span) == 2 and all(type(x) is int for x in span)
                      and 0 <= span[0] < span[1] <= len(text) and text[span[0]:span[1]] == quote):
                    offsets.append(span[0])
                else:
                    raise NativeError("invalid_quote_span")
            if runtime in {"rust", "hybrid"}:
                return offsets
            if offsets != [text.find(q) for q in quotes]:
                _LOG.warning("claw.shadow.quote_mismatch")
        except NativeError as exc:
            if runtime in {"rust", "hybrid"}:
                raise
            _LOG.warning("claw.shadow.bind_failed %s", exc)
    return [text.find(q) for q in quotes]
