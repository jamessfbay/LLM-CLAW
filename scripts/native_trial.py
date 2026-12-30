"""Frozen quote replay, paired parsing costs and shadow-only heuristic induction."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from llm_claw import native
from llm_claw.pipeline.source_fetcher import _python_file_text


def digest(value):
    return hashlib.sha256(value).hexdigest()


def roster(root):
    labels = defaultdict(set)
    hosts = defaultdict(set)
    stats = Counter()
    for pack in sorted((root / "evidence_packs").glob("*.json")):
        stats["packs"] += 1
        for e in json.loads(pack.read_bytes()).get("evidence", []):
            if e.get("quote_match") != "exact":
                stats["unlabelled"] += 1
                continue
            key = e.get("raw_content_hash")
            start, end, quote = e.get("quote_start"), e.get("quote_end"), e.get("evidence_text")
            if not (key and quote and type(start) is int and type(end) is int and 0 <= start < end
                    and end-start == len(quote)):
                stats["invalid_label"] += 1
                continue
            host = urlsplit(e.get("source_url", "")).hostname or "local"
            hosts[key].add(host.lower().removeprefix("www."))
            labels[key].add((start, end, quote))
    records = []
    paths = defaultdict(list)
    for path in (root / "raw_sources").iterdir():
        if path.is_file() and not path.is_symlink() and path.suffix in {".pdf", ".html", ".json"}:
            paths[path.stem].append(path)
    for key in sorted(labels):
        if len(paths[key]) != 1 or len(hosts[key]) != 1:
            stats["ambiguous_or_missing_source"] += 1
            continue
        path = paths[key][0]
        if digest(path.read_bytes()) != key:
            stats["invalid_hash"] += 1
            continue
        block = digest(next(iter(hosts[key])).encode())
        bucket = int(block[:8], 16) % 5
        split = ["test", "validation", "train", "train", "train"][bucket]
        records.append((path, block, split, sorted(labels[key])))
    if not records:
        raise ValueError("No source-linked quote labels")
    return records, stats


def measure(path, labels):
    data = path.read_bytes()
    if digest(data) != path.stem:
        raise ValueError("Frozen input changed")
    features = dict(format=path.suffix[1:], size="large" if len(data) >= 65536 else "small",
                    tables="yes" if b"<table" in data.lower() else "no")
    costs, found, errors = {}, {}, {}
    order = [("python", _python_file_text), ("rust", native.parse)]
    if int(path.stem[:2], 16) % 2:
        order.reverse()
    text_hash = {}
    for name, fn in order:
        start = time.perf_counter_ns()
        try:
            text = fn(path, data)
        except native.NativeError as exc:
            text = ""
            errors[name] = str(exc)
        costs[name] = max(1, (time.perf_counter_ns()-start)//1000)
        text_hash[name] = digest(text.encode())
        found[name] = [str(i) for i, (a, b, q) in enumerate(labels) if text[a:b] == q]
    return features, costs, found, errors, text_hash["python"] == text_hash["rust"]


def run(root, output):
    from perfit_bench import suite
    from perfit_rsi.learning import learn, route

    binary = Path(os.environ["CLAW_RUST_BIN"])
    native.pool.call(op="health")
    records, stats = roster(root)
    output.mkdir(parents=True, exist_ok=False)
    manifest = [dict(id=p.name, block=b, split=s, labels=[(a, z, digest(q.encode())) for a, z, q in labels])
                for p, b, s, labels in records]
    frozen = json.dumps(manifest, sort_keys=True).encode()
    (output / "manifest.json").write_bytes(frozen)
    cohorts = defaultdict(list)
    counts = Counter()
    failures = Counter()
    formats = defaultdict(Counter)
    costs = defaultdict(list)
    cases, control, candidate, routed, hybrid = [], [], [], [], []
    actions = ["python", "rust"]
    for phase in ("train", "validation", "test"):
        if phase == "test":
            trial = learn("claw-parser-v1", cohorts["train"], cohorts["validation"],
                          actions=actions, baseline="python", support=12, rounds=5)
            (output / "shadow.json").write_text(json.dumps(trial, indent=2))
        for path, block, split, labels in records:
            if split != phase:
                continue
            features, timings, found, errors, exact = measure(path, labels)
            counts["identical_text"] += exact
            failures.update(errors.values())
            stats_fmt = formats[path.suffix]
            stats_fmt["files"] += 1
            stats_fmt["identical"] += exact
            stats_fmt["lost_quotes"] += len(set(found["python"]) - set(found["rust"]))
            stats_fmt["gained_quotes"] += len(set(found["rust"]) - set(found["python"]))
            stats_fmt[phase] += 1
            choice = "rust" if path.suffix == ".html" else "python"
            costs["hybrid"].append(timings[choice])
            counts["hybrid_quotes"] += len(found[choice])
            scores = {}
            for name in actions:
                costs[name].append(timings[name])
                counts[name+"_quotes"] += len(found[name])
                # Prefer lower latency only with all original citations preserved.
                scores[name] = (1_000_000 - min(timings[name], 999_999)
                                if len(found[name]) == len(labels) and not errors.get(name) else 0)
            counts["labels"] += len(labels)
            row = dict(id=path.stem, block=block, features=features, scores=scores, costs=timings)
            cohorts[phase].append(row)
            if phase == "test":
                ids = [str(i) for i in range(len(labels))]
                cases.append(dict(id=path.stem, available=ids, required=ids, initial=[], groups=[path.suffix]))
                control.append(dict(id=path.stem, ranked=found["python"]))
                candidate.append(dict(id=path.stem, ranked=found["rust"]))
                hybrid.append(dict(id=path.stem, ranked=found[choice]))
                choice = route(trial["policy"], features, actions)
                routed.append(dict(id=path.stem, ranked=found[choice]))
    db = output / "trial.sqlite"
    pin = suite.freeze(db, cases, control, trials=3, max_extra=max(len(x["required"]) for x in cases))
    reviews = {}
    for name, predictions in (("rust", candidate), ("shadow", routed), ("hybrid", hybrid)):
        receipt = suite.submit(db, pin, predictions)
        audit = suite.audit(db, pin, receipt["trial"])
        if receipt != audit["receipt"]:
            raise ValueError("Audit mismatch")
        (output / f"{name}-review.json").write_text(json.dumps(audit, indent=2))
        reviews[name] = dict(status=receipt["status"], blockers=audit["review"]["blockers"],
                             **audit["review"]["evidence"]["overall"])
    blockers = list(reviews["rust"]["blockers"])
    if failures:
        blockers.append("native_errors")
    for fmt in (".html", ".pdf", ".json"):
        if not formats[fmt]["test"]:
            blockers.append("missing_holdout:" + fmt)
        if formats[fmt]["lost_quotes"]:
            blockers.append("lost_quotes:" + fmt)
    if stats["invalid_label"] or stats["invalid_hash"] or stats["ambiguous_or_missing_source"]:
        blockers.append("incomplete_roster")
    report = dict(production_authorized=False, manifest=digest(frozen), binary=digest(binary.read_bytes()),
                  release="hold" if blockers else "needs_independent_review", blockers=blockers,
                  formats=formats, errors=failures,
                  suite=pin, source_counts=stats, matched=counts, split={k: len(v) for k,v in cohorts.items()},
                  latency_us={k: dict(p50=statistics.median(v), p95=sorted(v)[int(len(v)*.95)], total=sum(v))
                              for k,v in costs.items()}, reviews=reviews, rules=trial["policy"]["rules"])
    (output / "report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path(".llm_claw"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(run(args.root, args.output), indent=2))
