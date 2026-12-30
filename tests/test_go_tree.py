from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


CLI = Path(__file__).resolve().parents[1] / "tools" / "go_tree.py"
BASE = "a" * 40
TREE = "b" * 40


def entry(path, mode="100644", kind="blob"):
    return {"path": path, "mode": mode, "type": kind, "sha": "c" * 40}


class GoTreeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(dir=CLI.parents[1])
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "tree.json"

    def snapshot(self, entries, **fields):
        tree = {
            "sha": TREE, "truncated": False, "tree": entries,
            "url": f"https://api.github.com/repos/org/renamed/git/trees/{TREE}",
            **fields,
        }
        raw = json.dumps(tree, indent=2).encode() + b"\r\n"
        self.path.write_bytes(raw)
        return {"repo": "org/original", "language": "go", "base": BASE,
                "sha256": sha256(raw).hexdigest()}

    def invoke(self, packet, **env):
        return subprocess.run(
            [sys.executable, "-I", "-B", CLI, self.path],
            input=packet if isinstance(packet, str) else json.dumps(packet),
            text=True, capture_output=True, timeout=10,
            env={**os.environ, "NODE_ENV": "development", "NOX_DEPLOY_LEARNING": "0", **env},
        )

    def rejected(self, packet, **env):
        result = self.invoke(packet, **env)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertTrue(result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_selects_sorted_regular_go_paths_after_repo_rename(self):
        packet = self.snapshot([
            entry("z/main.go"), entry("a/main_test.go"), entry("a/main.go", "100755"),
            entry("a", "040000", "tree"), entry("link.go", "120000"),
            entry("dir.go", "040000", "tree"), entry("lib.go", "160000", "commit"),
            entry("skip.GO"), entry("x.go.bak"), entry("x.rs"), entry("x.ts"),
        ])
        result = self.invoke(packet)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {
            "base": BASE, "tree": TREE, "sha256": packet["sha256"],
            "files": ["a/main.go", "a/main_test.go", "z/main.go"],
        })

    def test_empty_selection_and_raw_byte_pin(self):
        packet = self.snapshot([entry("go.mod")])
        self.assertEqual(json.loads(self.invoke(packet).stdout)["files"], [])
        self.path.write_bytes(self.path.read_bytes().rstrip())
        self.rejected(packet)

    def test_rejects_invalid_packets_and_non_go_languages(self):
        packet = self.snapshot([])
        for changes in ({"language": "rust"}, {"language": "ts"}, {"language": "Go"},
                        {"base": "bad"}, {"repo": "../repo"}, {"extra": True}):
            with self.subTest(changes=changes):
                self.rejected({**packet, **changes})
        self.rejected('{"language":"go",' + json.dumps(packet)[1:])

    def test_rejects_incomplete_or_unsafe_trees_before_filtering(self):
        self.rejected(self.snapshot([], truncated=True))
        for entries in ([entry("x.go"), entry("x.go")], [entry("ok.go"), entry("../x.rs")],
                        [entry("link/x.go"), entry("link", "120000")], [entry("x.go", "040000")]):
            with self.subTest(entries=entries):
                self.rejected(self.snapshot(entries))

    def test_development_guards(self):
        packet = self.snapshot([])
        self.rejected(packet, NODE_ENV="production")
        self.rejected(packet, NOX_DEPLOY_LEARNING="1")
