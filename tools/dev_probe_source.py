"""Project a pinned local FinQA snapshot into label-free NOX development requests."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys


def strings(value):
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def project(row):
    if not isinstance(row, dict) or not isinstance(row.get("qa"), dict):
        raise ValueError("invalid FinQA row")
    question = row["qa"].get("question")
    pre, post, table = row.get("pre_text"), row.get("post_text"), row.get("table")
    if not isinstance(question, str) or not strings(pre) or not strings(post):
        raise ValueError("invalid FinQA question or text")
    if not isinstance(table, list) or not all(strings(cells) for cells in table):
        raise ValueError("invalid FinQA table")
    return {"question": question, "pre_text": pre, "post_text": post, "table": table}


def probe(path, pin, packet):
    if not isinstance(packet, dict) or set(packet) != {"indices"} or not isinstance(packet["indices"], list):
        raise ValueError("expected an object containing only an indices array")
    if not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("expected a lowercase SHA256 pin")
    if not path.is_file():
        raise ValueError("expected a local snapshot file")
    data = path.read_bytes()
    if sha256(data).hexdigest() != pin:
        raise ValueError("dataset fingerprint changed")
    corpus = json.loads(data)
    if not isinstance(corpus, list) or not corpus:
        raise ValueError("expected a nonempty FinQA array")

    requests, references = [], []
    for index in packet["indices"]:
        if type(index) is not int or not 0 <= index < len(corpus):
            raise ValueError("expected a zero-based integer index within the snapshot")
        request = project(corpus[index])
        canonical = json.dumps(request, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
        requests.append(request)
        references.append({"index": index, "sha256": sha256(canonical.encode("ascii")).hexdigest()})
    return {"dataset": pin, "requests": requests, "references": references}


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 -I tools/dev_probe_source.py DATASET_PATH SHA256")
    if os.getenv("NODE_ENV") == "production" or os.getenv("NOX_DEPLOY_LEARNING") == "1":
        raise SystemExit("development only")
    try:
        result = probe(Path(sys.argv[1]), sys.argv[2], json.load(sys.stdin.buffer))
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
