"""Offline tests for verified evidence reads."""

import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.repair_evidence import read_verified


class ReadVerifiedTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        # macOS temporary paths can include a system-level symlink.
        self.folder = Path(self.temp.name).resolve()

    def write(self, name, data):
        (self.folder / name).write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def test_exact_bytes_empty_stderr_and_ignored_files(self):
        contents = {"cases.ndjson": b'{"a":1}\r\n', "run.log": b"\xff\x00\n",
                    "run.stderr": b""}
        expected = {name: self.write(name, data) for name, data in contents.items()}
        (self.folder / "ignored.log").symlink_to(self.folder / "missing")
        self.assertEqual(read_verified(self.folder, expected), contents)

    def test_empty_manifest(self):
        self.assertEqual(read_verified(self.folder, {}), {})

    def test_invalid_names(self):
        for name in ("../run.log", "/run.log", "dir/run.log", "dir\\run.log",
                     "run.txt", "run.LOG", "run.log\x00", "", ".", "..", 1):
            with self.subTest(name=name), self.assertRaises(ValueError):
                read_verified(self.folder, {name: "0" * 64})

    def test_invalid_digests(self):
        for digest in ("A" * 64, "g" * 64, "0" * 63, "0" * 64 + "\n", None):
            with self.subTest(digest=digest), self.assertRaises(ValueError):
                read_verified(self.folder, {"run.log": digest})

    def test_missing_and_mismatched_files(self):
        with self.assertRaises(ValueError):
            read_verified(self.folder, {"missing.log": "0" * 64})
        digest = self.write("run.log", b"before")
        self.write("run.log", b"after")
        with self.assertRaises(ValueError):
            read_verified(self.folder, {"run.log": digest})

    def test_symlink_file(self):
        digest = self.write("real.log", b"evidence")
        (self.folder / "link.log").symlink_to(self.folder / "real.log")
        with self.assertRaises(ValueError):
            read_verified(self.folder, {"link.log": digest})

    def test_symlink_folder_and_ancestor(self):
        real = self.folder / "real"
        (real / "child").mkdir(parents=True)
        link = self.folder / "link"
        link.symlink_to(real, target_is_directory=True)
        for folder in (link, link / "child"):
            with self.subTest(folder=folder), self.assertRaises(ValueError):
                read_verified(folder, {})

    def test_nonregular_files(self):
        (self.folder / "directory.log").mkdir()
        os.mkfifo(self.folder / "pipe.stderr")
        for name in ("directory.log", "pipe.stderr"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                read_verified(self.folder, {name: "0" * 64})

    def test_missing_folder(self):
        with self.assertRaises(ValueError):
            read_verified(self.folder / "missing", {})

    def test_cumulative_limit_and_exact_boundary(self):
        expected = {"a.log": self.write("a.log", b"123"),
                    "b.log": self.write("b.log", b"45"),
                    "empty.stderr": self.write("empty.stderr", b"")}
        with patch("tools.repair_evidence._MAX_BYTES", 5):
            self.assertEqual(sum(map(len, read_verified(self.folder, expected).values())), 5)
        with patch("tools.repair_evidence._MAX_BYTES", 4):
            with self.assertRaises(ValueError):
                read_verified(self.folder, expected)

    def test_real_limit_with_sparse_file(self):
        with (self.folder / "large.log").open("wb") as stream:
            stream.truncate(128 * 1024 * 1024 + 1)
        with self.assertRaises(ValueError):
            read_verified(self.folder, {"large.log": "0" * 64})


if __name__ == "__main__":
    unittest.main()
