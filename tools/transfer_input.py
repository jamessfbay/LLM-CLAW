"""Build label-free Rust and TypeScript retrieval cases for local development."""

from hashlib import sha256
import json
import os
import re
import sys


FILENAMES = {
    "rust": re.compile(r"\b[\w.-]+\.rs\b"),
    "ts": re.compile(r"\b[\w.-]+\.tsx?\b"),
}
CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def fields(obj, expected):
    if not isinstance(obj, dict) or obj.keys() != expected:
        raise ValueError("invalid input fields")


def explicit_names(question, language):
    # Anchor PERFIT's greedy match once per token to avoid quadratic retries
    # on long dotted identifiers without a matching extension.
    pattern = FILENAMES[language]
    names = {}
    for token in re.finditer(r"[\w.-]+", question):
        match = pattern.match(token.group().lstrip(".-"))
        if match:
            names[match.group()] = None
    return names


def passage(name, paths):
    raw = "\n".join(paths)
    words = re.findall(r"[^\W_]+", CAMEL_BOUNDARY.sub(" ", raw))
    return {"id": name, "text": raw + "\n" + " ".join(dict.fromkeys(words))}


def vocabulary(paths):
    if not isinstance(paths, list):
        raise ValueError("expected a path array")
    grouped = {}
    for path in paths:
        if not isinstance(path, str):
            raise ValueError("expected a string path")
        name = path.replace("\\", "/").rsplit("/", 1)[-1]
        if not name.strip() or name in {".", ".."} or "\0" in path:
            raise ValueError("invalid file path")
        grouped.setdefault(name, {})[path] = None
    return {name: passage(name, group) for name, group in grouped.items()}


def transfer(packet):
    fields(packet, {"issues", "files"})
    fields(packet["files"], {"rust", "ts"})
    if not isinstance(packet["issues"], list):
        raise ValueError("expected an issue array")
    pools = {lang: vocabulary(paths) for lang, paths in packet["files"].items()}
    cases = []
    for issue in packet["issues"]:
        fields(issue, {"id", "group", "question", "language", "repo"})
        if not all(isinstance(value, str) and value for value in issue.values()):
            raise ValueError("expected nonempty issue strings")
        language = issue["language"]
        if language not in pools:
            raise ValueError("unsupported issue language")
        question = issue["question"]
        names = explicit_names(question, language)
        pool = pools[language]
        passages = list(pool.values())
        passages.extend(passage(name, [name]) for name in names if name not in pool)
        cases.append({
            "id": issue["id"],
            "request": {"question": question, "passages": passages, "prefix": [], "limit": 5},
            "baseline": sorted(names)[:5],
        })
    canonical = json.dumps(packet, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return {"cases": cases, "input_hash": sha256(canonical.encode("ascii")).hexdigest()}


def main():
    if len(sys.argv) != 1:
        raise SystemExit("usage: python3 -I tools/transfer_input.py")
    if os.getenv("NODE_ENV") == "production" or os.getenv("NOX_DEPLOY_LEARNING") == "1":
        raise SystemExit("development only")
    try:
        packet = json.load(sys.stdin.buffer, object_pairs_hook=unique_object)
        result = transfer(packet)
    except (ValueError, OSError, RecursionError) as exc:
        raise SystemExit(str(exc)) from None
    json.dump(result, sys.stdout, separators=(",", ":"))
    print()


if __name__ == "__main__":
    main()
