"""Bind measured attempts to a verified replay, optionally pinning exact local times."""
from hashlib import sha256
import json


def verify(report, raw, unique, expected_digest=None):
    digest = sha256(raw).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("journal pin")
    events = iter(raw.splitlines())
    totals = {}

    def consume(stage, timing=None, **fields):
        event = json.loads(next(events, b"{}"),object_pairs_hook=unique)
        if timing:
            cost = event.pop(timing,None)
            if type(cost) is not int or cost<=0:
                raise ValueError("unmeasured attempt")
        if event != dict(stage=stage,panel=panel,month=m,**fields):
            raise ValueError("attempt mismatch")
        return cost if timing else 0

    for panel in ("raw","distinct"):
        records = report[panel]["records"]
        if [r["month"] for r in records] != list(range(24192,24210)):
            raise ValueError("missing month")
        totals[panel] = {}
        for r in records:
            m = r["month"]
            consume("started",plan=r["plan"])
            order = ["old","dense"] if m%2==0 else ["dense","old"]
            row = dict(old=0,dense=0,property=0)
            for mode in order+order[::-1]+["property"]:
                incoming, outgoing = (r["input"],r["predictions"]) if mode=="property" else r["paired"]
                consume("input",mode=mode,digest=incoming)
                row[mode] += consume("output","cpu_us",mode=mode,digest=outgoing)
            row["reviewer"] = consume("finished","reviewer_us",head=r["head"])
            phase = "evaluation" if m>=24200 else "warmup"
            block = totals[panel].setdefault(phase,dict.fromkeys(row,0))
            for k,v in row.items():
                block[k] += v
    if next(events,None) is not None:
        raise ValueError("unreported attempt")
    return dict(sha256=digest,cpu_us=totals)
