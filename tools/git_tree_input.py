"""Extract full source paths from a pinned, local GitHub recursive tree."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys


REPO = re.compile(r"[A-Za-z0-9-]+/(?!\.{1,2}$)[A-Za-z0-9_.-]+")
OBJECT_ID = re.compile(r"[0-9a-f]{40}")
EXTENSIONS = {"rust": (".rs",), "ts": (".ts", ".tsx")}
MODES = {"100644": "blob", "100755": "blob", "120000": "blob",
         "040000": "tree", "160000": "commit"}
UNSAFE = re.compile(r"^[A-Za-z]:|[\\\x00-\x1f\x7f-\x9f\ud800-\udfff\u2028\u2029]")


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def invalid_constant(_):
    raise ValueError("invalid JSON number")


def decode(data):
    return json.loads(data, object_pairs_hook=unique_object, parse_constant=invalid_constant)


def source_paths(entries, extensions):
    modes = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("expected a tree entry")
        path, mode = entry.get("path"), entry.get("mode")
        if (not isinstance(path, str) or UNSAFE.search(path)
                or any(part in ("", ".", "..") for part in path.split("/"))):
            raise ValueError("unsafe Git path")
        if path in modes:
            raise ValueError("duplicate Git path")
        if not isinstance(mode, str) or mode not in MODES or entry.get("type") != MODES[mode]:
            raise ValueError("invalid Git mode or object type")
        if not isinstance(entry.get("sha"), str) or not OBJECT_ID.fullmatch(entry["sha"]):
            raise ValueError("invalid entry object ID")
        modes[path] = mode

    # A symlink or other non-directory may follow its purported children.
    for path in modes:
        for slash in re.finditer("/", path):
            if modes.get(path[:slash.start()], "040000") != "040000":
                raise ValueError("non-directory Git path ancestor")
    return sorted(path for path, mode in modes.items()
                  if mode in ("100644", "100755") and path.endswith(extensions))


def extract(path, packet):
    if (not isinstance(packet, dict) or packet.keys() != {"repo", "base", "language", "sha256"}
            or not all(isinstance(value, str) for value in packet.values())):
        raise ValueError("expected repo, base, language and sha256 strings")
    if not REPO.fullmatch(packet["repo"]) or not OBJECT_ID.fullmatch(packet["base"]):
        raise ValueError("invalid repository or base commit")
    if packet["language"] not in EXTENSIONS or not re.fullmatch("[0-9a-f]{64}", packet["sha256"]):
        raise ValueError("invalid language or SHA-256 pin")
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a regular local tree snapshot")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != packet["sha256"]:
        raise ValueError("tree snapshot fingerprint changed")
    tree = decode(raw)
    if (not isinstance(tree, dict) or tree.get("truncated") is not False
            or not isinstance(tree.get("tree"), list)
            or not isinstance(tree.get("sha"), str) or not OBJECT_ID.fullmatch(tree["sha"])):
        raise ValueError("expected a complete GitHub tree response")
    return {
        "files": source_paths(tree["tree"], EXTENSIONS[packet["language"]]),
        "tree": tree["sha"], "base": packet["base"], "sha256": packet["sha256"],
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 -I tools/git_tree_input.py TREE_JSON_PATH")
    if os.getenv("NODE_ENV") == "production" or os.getenv("NOX_DEPLOY_LEARNING") == "1":
        raise SystemExit("development only")
    try:
        result = extract(Path(sys.argv[1]), decode(sys.stdin.buffer.read()))
    except (ValueError, OSError, RecursionError) as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
