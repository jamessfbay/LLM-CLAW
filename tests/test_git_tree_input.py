from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


CLI = Path(__file__).resolve().parents[1] / "tools" / "git_tree_input.py"
BASE = "a" * 40
TREE = "b" * 40


def entry(path, mode="100644", kind="blob"):
    return {"path": path, "mode": mode, "type": kind, "sha": "c" * 40}


def snapshot(tmp_path, entries, **fields):
    data = {
        "sha": TREE, "truncated": False, "tree": entries,
        "url": f"https://api.github.com/repos/new/name/git/trees/{TREE}", **fields,
    }
    raw = json.dumps(data, ensure_ascii=False, indent=2).encode() + b"\r\n"
    path = tmp_path / "tree.json"
    path.write_bytes(raw)
    return path, {"repo": "org/name", "base": BASE, "language": "ts",
                  "sha256": sha256(raw).hexdigest()}


def run(path, packet, **env):
    return subprocess.run(
        [sys.executable, "-I", CLI, path],
        input=packet if isinstance(packet, str) else json.dumps(packet),
        text=True, capture_output=True, timeout=10,
        env={**os.environ, "NODE_ENV": "development", "NOX_DEPLOY_LEARNING": "0", **env},
    )


def rejected(*args, **kwargs):
    result = run(*args, **kwargs)
    assert result.returncode != 0 and not result.stdout and result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(("language", "expected"), [
    ("ts", ["a/index.ts", "tests/caf\u00e9.test.tsx", "types.d.ts", "z/index.ts"]),
    ("rust", ["src/lib.rs", "tests/check.rs"]),
])
def test_full_paths_from_unordered_tree(tmp_path, language, expected):
    path, packet = snapshot(tmp_path, [
        entry("z/index.ts"), entry("tests/check.rs"), entry("a/index.ts", "100755"),
        entry("tests/caf\u00e9.test.tsx"), entry("types.d.ts"), entry("src/lib.rs"),
        entry("a", "040000", "tree"), entry("link.ts", "120000"),
        entry("dir.ts", "040000", "tree"), entry("vendor.rs", "160000", "commit"),
        entry("file.ts.map"), entry("skip.TS"), entry("README.md"),
    ])
    result = run(path, {**packet, "language": language})
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "files": expected, "tree": TREE, "base": BASE, "sha256": packet["sha256"],
    }


def test_pin_covers_raw_bytes(tmp_path):
    path, packet = snapshot(tmp_path, [])
    assert json.loads(run(path, packet).stdout)["files"] == []
    path.write_bytes(path.read_bytes().rstrip())
    rejected(path, packet)


@pytest.mark.parametrize("bad", [
    "", "/root", "C:/data", "a\\b", "a/../b", "./a", "a//b", "a/", "a\0b",
    "line\nbreak", "a\tb", "a\x7fb", "a\u0085b", "a\u2028b", None,
])
def test_checks_even_unselected_paths(tmp_path, bad):
    rejected(*snapshot(tmp_path, [entry("good.ts"), entry(bad)]))


@pytest.mark.parametrize("entries", [
    [entry("same.rs"), entry("same.rs")],
    [entry("link/sub/file.ts"), entry("link", "120000")],
    [entry("file"), entry("file/x.ts")],
    [entry("bad.ts", "040000")], [entry("bad.ts", "100600")],
    [{**entry("bad.ts"), "sha": "bad"}], [None], {}, None,
])
def test_invalid_entries(tmp_path, entries):
    rejected(*snapshot(tmp_path, entries))


@pytest.mark.parametrize("fields", [
    {"truncated": True}, {"truncated": 0}, {"truncated": None}, {"sha": "A" * 40},
])
def test_incomplete_or_invalid_response(tmp_path, fields):
    rejected(*snapshot(tmp_path, [], **fields))


@pytest.mark.parametrize("raw", [
    b'{"tree":[],"sha":"' + TREE.encode() + b'"}',
    b'{"tree":[],"sha":"' + TREE.encode() + b'","truncated":true,"truncated":false}',
    b'{}{}', b'[]', b'{"x":NaN}',
])
def test_invalid_raw_response(tmp_path, raw):
    path, packet = snapshot(tmp_path, [])
    path.write_bytes(raw)
    rejected(path, {**packet, "sha256": sha256(raw).hexdigest()})


@pytest.mark.parametrize("changes", [
    {"repo": "../name"}, {"repo": "org/name/extra"}, {"base": "A" * 40},
    {"base": BASE[:-1]}, {"language": "js"}, {"language": []}, {"sha256": "abc"},
    {"extra": True},
])
def test_invalid_packet(tmp_path, changes):
    path, packet = snapshot(tmp_path, [])
    rejected(path, {**packet, **changes})


def test_ambiguous_input_and_development_guards(tmp_path):
    path, packet = snapshot(tmp_path, [])
    rejected(path, '{"repo":"other/name",' + json.dumps(packet)[1:])
    rejected(path, json.dumps(packet) + "{}")
    rejected(path, packet, NODE_ENV="production")
    rejected(path, packet, NOX_DEPLOY_LEARNING="1")
    link = tmp_path / "link"
    link.symlink_to(path)
    rejected(link, packet)
