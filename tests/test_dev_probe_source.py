from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


CLI = Path(__file__).resolve().parents[1] / "tools" / "dev_probe_source.py"


@pytest.fixture
def rows():
    return [
        {
            "qa": {"question": "  Revenue (\u20ac)? ", "answer": "secret", "gold_inds": {"table_1": "secret"}},
            "id": "private",
            "pre_text": ["First\nline"],
            "post_text": [],
            "table": [["Year", "Revenue"], ["2024", "10"]],
        },
        {
            "qa": {"question": "Cost?", "program": "secret"},
            "question": "wrong field",
            "pre_text": [],
            "post_text": ["Cost was 2."],
            "table": [["Cost"], ["2"]],
        },
    ]


def run_probe(tmp_path, rows, stdin='{"indices":[0]}', pin=None, **env):
    path = tmp_path / "snapshot.json"
    data = json.dumps(rows, ensure_ascii=False, indent=2).encode()
    path.write_bytes(data)
    if pin is None:
        pin = sha256(data).hexdigest()
    return subprocess.run(
        [sys.executable, "-I", CLI, path, pin],
        input=stdin, text=True, capture_output=True,
        env={**os.environ, "NODE_ENV": "development", "NOX_DEPLOY_LEARNING": "0", **env},
    )


def test_exact_ordered_requests_and_canonical_references(tmp_path, rows):
    result = run_probe(tmp_path, rows, '{"indices":[1,0,1]}')
    assert result.returncode == 0, result.stderr
    first = {"question": "  Revenue (\u20ac)? ", "pre_text": ["First\nline"], "post_text": [],
             "table": [["Year", "Revenue"], ["2024", "10"]]}
    second = {"question": "Cost?", "pre_text": [], "post_text": ["Cost was 2."], "table": [["Cost"], ["2"]]}
    a = rb'{"post_text":[],"pre_text":["First\nline"],"question":"  Revenue (\u20ac)? ","table":[["Year","Revenue"],["2024","10"]]}'
    b = rb'{"post_text":["Cost was 2."],"pre_text":[],"question":"Cost?","table":[["Cost"],["2"]]}'
    assert json.loads(result.stdout) == {
        "dataset": sha256((tmp_path / "snapshot.json").read_bytes()).hexdigest(),
        "requests": [second, first, second],
        "references": [
            {"index": i, "sha256": sha256(raw).hexdigest()} for i, raw in [(1, b), (0, a), (1, b)]
        ],
    }


def assert_rejected(result):
    assert result.returncode != 0
    assert result.stdout == ""
    assert result.stderr and "secret" not in result.stderr


@pytest.mark.parametrize("pin", ["", "not-a-pin", "0" * 64])
def test_rejects_bad_pin(tmp_path, rows, pin):
    assert_rejected(run_probe(tmp_path, rows, pin=pin))


@pytest.mark.parametrize("stdin", [
    "{}", "[]", '{"indices":0}', '{"indices":[0],"answer":1}', '{"indices":[0]}{}',
    '{"indices":[0,-1]}', '{"indices":[2]}', '{"indices":[true]}', '{"indices":[0.0]}',
])
def test_rejects_invalid_input_without_partial_output(tmp_path, rows, stdin):
    assert_rejected(run_probe(tmp_path, rows, stdin))


@pytest.mark.parametrize("corpus", [[], {}, [{}]])
def test_rejects_invalid_snapshot(tmp_path, corpus):
    assert_rejected(run_probe(tmp_path, corpus))


@pytest.mark.parametrize("field,value", [
    ("qa", {"question": {"answer": "secret"}}),
    ("pre_text", [{"label": "secret"}]),
    ("post_text", "secret"),
    ("table", [[{"answer": "secret"}]]),
])
def test_rejects_non_text_evidence(tmp_path, rows, field, value):
    rows[1][field] = value
    assert_rejected(run_probe(tmp_path, rows, '{"indices":[0,1]}'))


def test_development_only(tmp_path, rows):
    assert_rejected(run_probe(tmp_path, rows, NODE_ENV="production"))
    assert_rejected(run_probe(tmp_path, rows, NOX_DEPLOY_LEARNING="1"))
