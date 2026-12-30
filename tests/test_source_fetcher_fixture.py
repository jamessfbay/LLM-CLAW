import gzip
import hashlib
import io
from pathlib import Path
from threading import Lock
import time
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from llm_claw.config import Settings
from llm_claw.models import CandidateSource, RawSource
from llm_claw.pipeline.source_fetcher import (SourceFetcher, _html_to_text, _sec_filing_document_candidates,
                                             linked_document_candidates, linked_publisher_artifacts)
from llm_claw.pipeline.extractors import _sentences
from llm_claw.pipeline import source_fetcher


def test_identical_sources_share_parser_not_provenance(tmp_path, monkeypatch):
    fixture = Path(__file__).parent / "fixtures" / "staff_report.html"
    body = fixture.read_bytes()
    files = [tmp_path / f"mirror{i}.html" for i in range(6)]
    for path in files:
        path.write_bytes(body)
    items = [CandidateSource(provider="crawler", title=p.name, url=p.as_uri(),
                             publisher="City", is_official=True) for p in files]
    fetcher = SourceFetcher(Settings(workspace=tmp_path, source_file_roots=[tmp_path]))
    original = source_fetcher._extract_file_text
    calls = []
    def counted(path, data):
        calls.append(path)
        return original(path, data)
    monkeypatch.setattr(source_fetcher, "_extract_file_text", counted)
    sources, logs = fetcher.fetch_with_diagnostics(items)
    assert [s.source_url for s in sources] == [i.url for i in items]
    assert [d.candidate_id for d in logs] == [i.id for i in items]
    assert len(calls) == 1
    raw = Path(sources[0].raw_path)
    raw.write_bytes(b"!" * len(body))
    fetcher.fetch(items[:1])
    assert raw.read_bytes() == body
    files[0].write_bytes(body + b" changed")
    updated = fetcher.fetch(items[:1])[0]
    assert updated.content_hash != sources[0].content_hash
    assert len(calls) == 2


def test_source_fetcher_reads_local_html_fixture(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "staff_report.html"
    candidate = CandidateSource(
        provider="crawler",
        title="Planning Commission Staff Report",
        url=fixture.resolve().as_uri(),
        publisher="City of San Jose",
        is_official=True,
    )

    sources = SourceFetcher(Settings(workspace=tmp_path, source_file_roots=[fixture.parent])).fetch([candidate])

    assert len(sources) == 1
    assert sources[0].id == f"src_{sources[0].content_hash[:12]}"
    assert sources[0].source_type == "local_html"
    assert "planning status is under review" in sources[0].text
    assert sources[0].raw_path


def test_source_fetcher_records_diagnostics_for_local_html(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "staff_report.html"
    candidate = CandidateSource(
        provider="crawler",
        title="Planning Commission Staff Report",
        url=fixture.resolve().as_uri(),
        publisher="City of San Jose",
        is_official=True,
    )

    sources, diagnostics = SourceFetcher(Settings(workspace=tmp_path, source_file_roots=[fixture.parent])).fetch_with_diagnostics([candidate])

    assert len(sources) == 1
    assert len(diagnostics) == 1
    assert diagnostics[0].status == "fetched"
    assert diagnostics[0].candidate_id == candidate.id
    assert diagnostics[0].raw_path
    assert diagnostics[0].text_length > 0


@pytest.mark.parametrize("encoding", ["gzip", ""])
def test_http_source_extracts_gzip_html_before_hashing(tmp_path: Path, monkeypatch, encoding: str) -> None:
    html = b"<html><p>Select this product as the virtual microphone in the receiving app to hear the corrected voice.</p></html>"
    url = "https://example.test/manual"
    response = io.BytesIO(gzip.compress(html))
    response.headers = {"content-type": "text/html", "content-encoding": encoding}
    response.status = 200
    response.geturl = lambda: url
    monkeypatch.setattr(source_fetcher, "_public_url_error", lambda *_args: None)
    monkeypatch.setattr(source_fetcher, "_open_url", lambda *_args, **_kwargs: response)

    sources, diagnostics = SourceFetcher(Settings(workspace=tmp_path)).fetch_with_diagnostics([
        CandidateSource(provider="crawler", title="Product manual", url=url),
    ])

    assert diagnostics[0].status == "fetched"
    assert diagnostics[0].fetch_mode == "http"
    assert "virtual microphone in the receiving app" in sources[0].text
    assert sources[0].content_hash == hashlib.sha256(html).hexdigest()
    assert Path(sources[0].raw_path).read_bytes() == html


def test_fetch_follows_only_one_exact_https_slash_canonicalization(tmp_path: Path, monkeypatch) -> None:
    url = "https://example.test/how-to"
    received = []
    response = io.BytesIO(b"<p>The application connects directly to the published virtual device without another driver.</p>")
    response.headers = {"content-type": "text/html"}
    response.status = 200
    response.geturl = lambda: f"{url}/"

    def open_url(request, timeout):
        received.append(request.full_url)
        if request.full_url == url:
            raise HTTPError(url, 301, "Moved", {"location": "/how-to/"}, None)
        assert request.get_header("Accept-encoding") == "gzip, identity"
        return response

    monkeypatch.setattr(source_fetcher, "_public_url_error", lambda *_args: None)
    monkeypatch.setattr(source_fetcher, "_open_url", open_url)
    sources, diagnostics = SourceFetcher(Settings(workspace=tmp_path)).fetch_with_diagnostics([
        CandidateSource(provider="crawler", title="Product manual", url=url),
    ])

    assert received == [url, f"{url}/"]
    assert sources[0].source_url == diagnostics[0].final_url == f"{url}/"
    assert "published virtual device" in sources[0].text


def test_html_response_at_indexed_pdf_path_is_only_public_context(tmp_path: Path, monkeypatch) -> None:
    url = "https://publisher.example/policy.pdf"
    response = io.BytesIO(b"<html><p>The publisher offers a detailed manual with a description of the approval process.</p></html>")
    response.headers = {"content-type": "text/html"}
    response.status = 200
    response.geturl = lambda: url
    monkeypatch.setattr(source_fetcher, "_public_url_error", lambda *_args: None)
    monkeypatch.setattr(source_fetcher, "_open_url", lambda *_args, **_kwargs: response)

    sources = SourceFetcher(Settings(workspace=tmp_path)).fetch([CandidateSource(
        provider="crawler", title="Published policy", url=url, is_official=True,
        metadata={"indexed_publisher_document": True, "linked_from_url": "https://publisher.example/index"},
    )])

    assert len(sources) == 1
    assert sources[0].source_type == "webpage"  # Not trusted solely on a caller's is_official flag.
    assert "indexed_publisher_document" not in sources[0].metadata


@pytest.mark.parametrize("code,location,retries", [
    (301, "https://other.example/how-to/", 1),
    (301, "//localhost/how-to/", 1),
    (301, "https://user@example.test/how-to/", 1),
    (308, "http://example.test/how-to/", 1),
    (301, "/unrelated/", 1),
    (301, "/how-to/?new=1", 1),
    (307, "/how-to/", 1),
    (308, "/how-to/", 2),
])
def test_document_fetch_rejects_noncanonical_redirects_and_second_hops(monkeypatch, code, location, retries) -> None:
    attempts = []
    url = "https://example.test/how-to"

    def open_url(request, timeout):
        attempts.append(request.full_url)
        target = location if len(attempts) == 1 else "/how-to"
        raise HTTPError(request.full_url, code, "Redirect", {"location": target}, None)

    monkeypatch.setattr(source_fetcher, "_open_url", open_url)
    with pytest.raises(HTTPError):
        source_fetcher._open_public_document(Request(url), timeout=1)
    assert len(attempts) == retries


@pytest.mark.parametrize(("body", "encoding", "reason"), [
    (gzip.compress(b"x" * 10000), "gzip", "source_too_large"),
    (b"\x1f\x8b\x00", "gzip", "invalid_content_encoding"),
    (b"encoded document", "br", "unsupported_content_encoding"),
])
def test_http_source_drops_unreadable_or_oversized_encoded_body(tmp_path: Path, monkeypatch, body: bytes,
                                                                encoding: str, reason: str) -> None:
    url = "https://example.test/manual"
    response = io.BytesIO(body)
    response.headers = {"content-type": "text/html", "content-encoding": encoding}
    response.status = 200
    response.geturl = lambda: url
    monkeypatch.setattr(source_fetcher, "_public_url_error", lambda *_args: None)
    monkeypatch.setattr(source_fetcher, "_open_url", lambda *_args, **_kwargs: response)

    sources, diagnostics = SourceFetcher(Settings(workspace=tmp_path, source_max_bytes=512)).fetch_with_diagnostics([
        CandidateSource(provider="crawler", title="Product manual", url=url),
    ])

    assert sources == []
    assert diagnostics[0].status == "dropped"
    assert diagnostics[0].drop_reason == reason
    assert not diagnostics[0].raw_path


def test_source_fetcher_fetches_candidates_concurrently_and_preserves_order(tmp_path: Path, monkeypatch) -> None:
    fetcher = SourceFetcher(Settings(workspace=tmp_path, provider_max_workers=4, simulation=True))
    candidates = [CandidateSource(provider="crawler", title=f"Source {index}", url=f"mock://source-{index}") for index in range(4)]
    active = 0
    peak = 0
    lock = Lock()
    original = fetcher._fetch_one

    def delayed(candidate, allowed_providers):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.03)
        try:
            return original(candidate, allowed_providers)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(fetcher, "_fetch_one", delayed)

    sources, diagnostics = fetcher.fetch_with_diagnostics(candidates)

    assert peak > 1
    assert [item.candidate_id for item in diagnostics] == [item.id for item in candidates]
    assert [item.candidate_id for item in sources] == [item.id for item in candidates]


def test_source_fetcher_records_drop_reason_for_empty_source(tmp_path: Path) -> None:
    empty = tmp_path / "empty.html"
    empty.write_text("<html><body><script>window.app = true</script></body></html>", encoding="utf-8")
    candidate = CandidateSource(
        provider="crawler",
        title="Empty app shell",
        url=empty.resolve().as_uri(),
    )

    sources, diagnostics = SourceFetcher(Settings(workspace=tmp_path, source_file_roots=[tmp_path])).fetch_with_diagnostics([candidate])

    assert sources == []
    assert len(diagnostics) == 1
    assert diagnostics[0].status == "dropped"
    assert diagnostics[0].drop_reason == "empty_text"
    assert diagnostics[0].raw_path


def test_maintenance_page_is_not_a_live_source_or_retried(tmp_path: Path, monkeypatch) -> None:
    url = "https://studio.example/rates/"
    response = io.BytesIO(b"<h1>Site is undergoing maintenance</h1>"
                          b"<p>Maintenance mode is on. Site will be available soon.</p>")
    response.headers = {"content-type": "text/html"}
    response.status = 200
    response.geturl = lambda: url
    monkeypatch.setattr(source_fetcher, "_public_url_error", lambda *_args: None)
    monkeypatch.setattr(source_fetcher, "_open_url", lambda *_args, **_kwargs: response)
    monkeypatch.setattr(source_fetcher, "_curl_fetch", lambda *_args: pytest.fail("maintenance is not a retryable body"))
    monkeypatch.setattr(source_fetcher, "_node_fetch", lambda *_args: pytest.fail("maintenance is not a retryable body"))
    fetcher = SourceFetcher(Settings(workspace=tmp_path))
    monkeypatch.setattr(fetcher, "_aisa_fallback", lambda *_args: pytest.fail("maintenance is not an evidence fallback"))
    sources, diagnostics = fetcher.fetch_with_diagnostics([CandidateSource(provider="crawler", title="Studio Rates", url=url)])
    assert not sources and diagnostics[0].drop_reason == "maintenance_page"


def test_html_text_keeps_inline_field_labels_with_values() -> None:
    text = _html_to_text(
        "<span>CIK: <a href='/company'>0001965143</a></span>"
        "<p>Type: <strong>6-K</strong></p>"
    )

    assert "CIK: 0001965143" in text
    assert "Type: 6-K" in text


def test_sentence_windows_keep_block_field_labels_with_values() -> None:
    sentences = _sentences("SEC\nAccession\nNo.\n0001213900-26-082918\nFiling Date\n2026-07-29")

    assert any("Accession No. 0001213900-26-082918" in item for item in sentences)


def test_html_comparison_table_keeps_feature_names_and_plan_cells_together() -> None:
    text = _html_to_text(
        "<table><tr><th>Capability</th><th>Free</th><th>Pro</th></tr>"
        "<tr><td><span>Editable</span> score</td><td>Yes</td><td>Yes</td></tr>"
        "<tr><td>MIDI export*</td><td>No</td><td>Yes</td></tr></table>"
        "<p>* Not available on mobile.</p>"
    )
    assert "Capability | Free | Pro" in text.splitlines()
    assert "Editable score | Yes | Yes" in text.splitlines()
    assert "MIDI export* | No | Yes" in text.splitlines()
    assert "* Not available on mobile." in text.splitlines()


def test_follow_one_explicit_public_artifact_referral_without_accepting_the_guide_as_proof(tmp_path):
    raw = tmp_path / "guide.html"
    raw.write_text("""
        <a href="https://reports.example/rates?preview=1">North Court Reporting</a>
        <a href="https://127.0.0.1/rates">Local Court Reporting</a>
        <a href="https://billing.example/rates">Generic pricing</a>
        <a href="https://reports.example/rates">North Court Reporting</a>
        <a href="https://duplicate.example/blog/rates">Court Reporting rates</a>
    """, encoding="utf-8")
    source = RawSource(source_url="https://guide.example/court-reporter-rate-sheet",
                       source_title="Court reporting deposition rate sheets", source_type="webpage",
                       text="Compare sample appearance fees and expedited transcript per page rate sheets.", content_hash="example",
                       raw_path=str(raw))
    query = "deposition rate sheet appearance fee per page expedited transcript"
    result = linked_publisher_artifacts([source], set(), 1, [query])
    assert len(result) == 1 and result[0].url == "https://reports.example/rates"
    assert result[0].metadata["linked_from_url"] == source.source_url
    assert not linked_publisher_artifacts([source], set(), 0, [query])
    assert not linked_publisher_artifacts([source], {result[0].url}, 1, [query])
    assert not linked_publisher_artifacts([source], set(), 1, ["generic appointment scheduling"])


def test_linked_document_candidates_are_bounded_and_stay_with_the_parent_publisher(tmp_path) -> None:
    fixture = tmp_path / "page.html"
    fixture.write_text(
        '<a href="/pricing/comparison">Plan comparison chart</a>'
        '<a href="/files/reference-help.pdf#start">here</a>'
        '<a href="/files/reference-help.pdf">PDF user manual</a>'
        '<a href="/download/setup.exe">Quick start guide</a>'
        '<a href="/checkout/manual">Documentation</a>'
        '<a href="/docs?q=token">Manual</a>'
        '<a href="https://different.example/docs">Technical manual</a>'
        '<a href="/blog/about">About the company</a>'
        '<a href="/irrelevant">Skip to content</a>', encoding="utf-8",
    )
    source = RawSource(source_url="https://www.maker.example/product", source_title="Product",
                       source_type="webpage", content_hash="fixture", raw_path=str(fixture), text="Product page")
    assert linked_document_candidates([source], set(), 0) == []
    manual, plans = linked_document_candidates([source], set(), 2)
    assert manual.url == "https://www.maker.example/files/reference-help.pdf"
    assert plans.url == "https://www.maker.example/pricing/comparison"
    assert manual.metadata["linked_from_url"] == source.source_url
    assert linked_document_candidates([source], {manual.url, plans.url}, 2) == []
    fetched_snippets = source.model_copy(update={"metadata": {"fetch_mode": "aisa_tavily_extract"}})
    assert linked_document_candidates([fetched_snippets], set(), 2) == []


def test_named_document_slot_requires_the_linked_article_to_match_the_operation(tmp_path) -> None:
    fixture = tmp_path / "product.html"
    fixture.write_text(
        '<a href="https://docs.maker.example/">Documentation</a>'
        '<a href="https://help.maker.example/en/collections/appointment-routing">Appointment routing collection</a>'
        '<a href="https://help.maker.example/en/articles/billing-invoices">Billing invoice guide</a>'
        '<a href="https://help.maker.example/en/articles/appointment-routing">Appointment routing</a>'
        '<a href="https://community.maker.example/en/articles/appointment-routing">Community appointment routing guide</a>'
        '<a href="https://help.maker.example.lookalike.example/en/articles/appointment-routing">Appointment routing</a>',
        encoding="utf-8",
    )
    source = RawSource(source_url="https://www.maker.example/product", source_title="Product for appointment routing",
                       source_type="webpage", content_hash="fixture", raw_path=str(fixture), text="Product page")
    documents = linked_document_candidates([source], set(), 2, subject_terms=[{"appointment", "routing"}])
    assert [item.url for item in documents] == ["https://help.maker.example/en/articles/appointment-routing"]
    assert documents[0].metadata["linked_from_url"] == source.source_url


def test_linked_document_can_use_publisher_vocabulary_for_the_same_query(tmp_path):
    fixture = tmp_path / "overview.html"
    fixture.write_text(
        '<a href="/docs/exhibit/translations/">Manage multilingual exhibition text</a>'
        '<a href="/docs/exhibit/lighting/">Exhibition lighting</a>'
        '<a href="https://docs.maker.example.lookalike.example/exhibit/translations/">Multilingual exhibition text manual</a>',
        encoding="utf-8",
    )
    source = RawSource(source_url="https://maker.example/overview", source_title="Guide product overview",
                       source_type="webpage", content_hash="fixture", raw_path=str(fixture), text="Guide product overview.")
    docs = linked_document_candidates([source], set(), 2, subject_terms=[{"translation", "exhibit", "label"}])
    assert [candidate.url for candidate in docs] == ["https://maker.example/docs/exhibit/translations/"]


@pytest.mark.parametrize("heading, filename, expected", [
    ("Guidance for music transcriptions with vocal indicators", "Vocal%20Guidance%20Final.pdf", True),
    ("Guidance for music transcriptions with vocal indicators", "Vocal Guidance Final.pdf", True),
    ("Field instructions for curb access during unloading", "Unloading-Field-Instructions.pdf", True),
    ("Guidance for music transcriptions with vocal indicators", "Warehouse%20Guidance.pdf", False),
    ("Guidance for music transcriptions with vocal indicators", "Vocal%20Guidance%20Change-Log.pdf", False),
    ("Travel and reimbursement", "Vocal%20Guidance.pdf", False),
])
def test_indexed_publisher_pdf_requires_same_host_topic_in_heading_and_filename(tmp_path, heading, filename, expected):
    fixture = tmp_path / "index.html"
    fixture.write_text(
        f'<h2>{heading}</h2><a href="https://elsewhere.example/{filename}">PDF</a>'
        f'<a href="/standards/{filename}">PDF</a><a href="/standards/{filename}?account=private">PDF</a>',
        encoding="utf-8",
    )
    source = RawSource(source_url="https://authority.example/index", source_title="Published rules",
                       source_type="webpage", content_hash="fixture", raw_path=str(fixture), text="Public original index.")
    terms = [{"vocal", "transcription", "indicator"}, {"access", "unloading", "curb"}]
    documents = linked_document_candidates([source], set(), 2, subject_terms=terms)
    if expected:
        assert len(documents) == 1
        assert documents[0].url == f"https://authority.example/standards/{filename.replace(' ', '%20')}"
        assert documents[0].title == heading
        assert documents[0].metadata["indexed_publisher_document"] is True
    else:
        assert not documents


def test_browser_fallback_retries_a_blocked_http_response(tmp_path: Path, monkeypatch) -> None:
    candidate = CandidateSource(
        provider="crawler",
        title="Official planning projects",
        url="https://example.test/planning",
        is_official=True,
    )
    monkeypatch.setenv("CLAW_ENABLE_BROWSER_FETCH", "1")
    monkeypatch.setattr(source_fetcher, "_open_url", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("blocked")))
    monkeypatch.setattr(source_fetcher, "_curl_fetch", lambda _url, _user_agent: (b"<html>Access denied</html>", "text/html"))
    monkeypatch.setattr(source_fetcher, "_node_fetch", lambda _url, _user_agent: None)
    monkeypatch.setattr(
        source_fetcher,
        "_browser_fetch",
        lambda _url, _user_agent, _allowed_hosts: (
            b"<html><body><h1>Planning projects</h1><p>Permit and entitlement review information is available.</p></body></html>",
            "text/html",
            candidate.url,
        ),
    )

    sources, diagnostics = SourceFetcher(Settings(workspace=tmp_path, source_allowed_hosts=["example.test"])).fetch_with_diagnostics([candidate])

    assert len(sources) == 1
    assert diagnostics[0].status == "fetched"
    assert diagnostics[0].fetch_mode == "browser"
    assert "entitlement review" in sources[0].text


def test_node_fallback_recovers_when_http_and_curl_are_blocked(tmp_path: Path, monkeypatch) -> None:
    candidate = CandidateSource(
        provider="crawler",
        title="Official planning projects",
        url="https://example.test/planning",
        is_official=True,
    )
    monkeypatch.setattr(source_fetcher, "_open_url", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("blocked")))
    monkeypatch.setattr(source_fetcher, "_curl_fetch", lambda _url, _user_agent: (b"<html>Access denied</html>", "text/html"))
    monkeypatch.setattr(
        source_fetcher,
        "_node_fetch",
        lambda _url, _user_agent: (
            b"<html><body><h1>Planning projects</h1><p>Permit and entitlement review information is available.</p></body></html>",
            "text/html",
        ),
    )

    sources, diagnostics = SourceFetcher(Settings(workspace=tmp_path, source_allowed_hosts=["example.test"])).fetch_with_diagnostics([candidate])

    assert len(sources) == 1
    assert diagnostics[0].fetch_mode == "node"
    assert diagnostics[0].status == "fetched"


def test_source_fetcher_blocks_private_network_targets(tmp_path: Path) -> None:
    candidate = CandidateSource(provider="crawler", title="metadata", url="http://169.254.169.254/latest/meta-data")

    sources, diagnostics = SourceFetcher(Settings(workspace=tmp_path)).fetch_with_diagnostics([candidate])

    assert sources == []
    assert diagnostics[0].drop_reason == "private_network_not_allowed"


def test_sec_filing_index_expands_only_primary_documents_and_exhibits(tmp_path: Path) -> None:
    index = tmp_path / "filing-index.html"
    index.write_text(
        """
        <a href="/ixviewer/doc/action?doc=/Archives/edgar/data/1378140/filing/form8-k.htm">8-K</a>
        <a href="ex99-1.htm">EX-99.1</a>
        <a href="filing.xml">XBRL</a>
        <a href="https://example.test/untrusted.htm">Untrusted</a>
        """,
        encoding="utf-8",
    )
    source = RawSource(
        source_url="https://www.sec.gov/Archives/edgar/data/1378140/filing/filing-index.htm",
        source_title="SEC filing index",
        source_type="official_html",
        content_hash="hash",
        raw_path=str(index),
        text="SEC filing index",
    )

    candidates = _sec_filing_document_candidates(source)

    assert [item.url for item in candidates] == [
        "https://www.sec.gov/Archives/edgar/data/1378140/filing/form8-k.htm",
        "https://www.sec.gov/Archives/edgar/data/1378140/filing/ex99-1.htm",
    ]
    assert all(item.provider == "crawler" and item.is_official for item in candidates)
