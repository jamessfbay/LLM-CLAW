from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest


CLI = Path(__file__).resolve().parents[1] / "tools" / "transfer_input.py"


def run(packet, **env):
    return subprocess.run(
        [sys.executable, "-I", CLI],
        input=packet if isinstance(packet, str) else json.dumps(packet, ensure_ascii=False, indent=2),
        text=True, capture_output=True, timeout=10,
        env={**os.environ, "NODE_ENV": "development", "NOX_DEPLOY_LEARNING": "0", **env},
    )


def issue(key, language, question):
    return {"id": key, "language": language, "question": question,
            "repo": "private-repo", "group": "opaque/group"}


@pytest.fixture
def packet():
    return {
        "issues": [
            issue(" z /1 ", "ts", "  Caf\u00e9\nsrc/HTTPClient.tsx util.ts other.rs  "),
            issue("a", "rust", "\t\n "),
            issue("b", "ts", "No filenames"),
        ],
        "files": {
            "rust": ["src/read_config.rs"],
            "ts": ["ui/HTTPClient.tsx", "a/helpers.ts", "api/HTTPClient.tsx", "a/helpers.ts"],
        },
    }


def test_order_hash_grouping_and_isolation(packet):
    result = run(packet)
    assert result.returncode == 0, result.stderr
    obj = json.loads(result.stdout)
    canonical = json.dumps(packet, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    assert set(obj) == {"cases", "input_hash"}
    assert obj["input_hash"] == sha256(canonical.encode("ascii")).hexdigest()
    assert "private-repo" not in result.stdout and "opaque/group" not in result.stdout
    assert [case["id"] for case in obj["cases"]] == [" z /1 ", "a", "b"]
    for case, source in zip(obj["cases"], packet["issues"], strict=True):
        assert set(case) == {"id", "request", "baseline"}
        passages = case["request"]["passages"]
        assert case["request"] == {
            "question": source["question"], "passages": passages, "prefix": [], "limit": 5,
        }
        assert all(set(p) == {"id", "text"} for p in passages)
    first, second, third = obj["cases"]
    assert first["baseline"] == ["HTTPClient.tsx", "util.ts"]
    pool = first["request"]["passages"]
    assert [p["id"] for p in pool] == ["HTTPClient.tsx", "helpers.ts", "util.ts"]
    assert all(term in pool[0]["text"] for term in ("ui/HTTPClient.tsx", "api/HTTPClient.tsx", "HTTP Client"))
    assert third["request"]["passages"] == pool[:2]
    assert second["baseline"] == third["baseline"] == []
    rust, = second["request"]["passages"]
    assert rust["id"] == "read_config.rs" and "read config" in rust["text"]


@pytest.mark.parametrize(("lang", "ext"), [("rust", "rs"), ("ts", "tsx?")])
def test_perfit_baseline_and_uncapped_explicit_names(lang, ext):
    question = " \n" * 50000 + " ".join(
        f"src/{stem}.{suffix}" for stem in ["z", "x", "a", "c", "a", "b", "d", "e-f", ".foo.test"]
        for suffix in ["rs", "ts", "tsx", "RS", "tsxx"]
    )
    expected = sorted(set(re.findall(rf"\b[\w.-]+\.(?:{ext})\b", question)))
    result = run({"issues": [issue("key", lang, question)], "files": {"ts": [], "rust": []}})
    assert result.returncode == 0, result.stderr
    case, = json.loads(result.stdout)["cases"]
    assert case["baseline"] == expected[:5]
    assert case["request"]["question"] == question
    assert sorted(p["id"] for p in case["request"]["passages"]) == expected


@pytest.mark.parametrize(("target", "key", "value"), [
    ("root", "labels", []), ("files", "extra", []), ("files", "ts", ["src/"]),
    ("files", "rust", [{"label": "secret"}]), ("files", "ts", "a.ts"),
    ("issue", "patch", "secret"), ("issue", "language", "js"), ("issue", "group", ""),
    ("issue", "id", False), ("issue", "question", ["secret"]), ("issue", "repo", None),
])
def test_rejects_bad_packet_without_partial_output(packet, target, key, value):
    obj = {"root": packet, "files": packet["files"], "issue": packet["issues"][-1]}[target]
    obj[key] = value
    result = run(packet)
    assert result.returncode != 0 and not result.stdout
    assert result.stderr and "secret" not in result.stderr


@pytest.mark.parametrize("raw", ['{"issues":[],"issues":[],"files":{"ts":[],"rust":[]}}', "{}{}", "[]"])
def test_requires_one_unambiguous_object(raw):
    result = run(raw)
    assert result.returncode != 0 and not result.stdout


@pytest.mark.parametrize("env", [{"NODE_ENV": "production"}, {"NOX_DEPLOY_LEARNING": "1"}])
def test_development_only(packet, env):
    result = run(packet, **env)
    assert result.returncode != 0 and not result.stdout
