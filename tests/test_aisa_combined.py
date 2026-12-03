from pathlib import Path

from llm_claw.config import Settings
from llm_claw.models import AcquisitionTask, CandidateSource, PlannedQuery
from llm_claw.pipeline import source_fetcher
from llm_claw.pipeline.source_fetcher import SourceFetcher
from llm_claw.providers.aisa_enrichment import AIsaReranker, AIsaSimilarweb, _valid_domain
from llm_claw.providers.aisa_exa import AIsaExaProvider
from llm_claw.providers.aisa_scholar import AIsaScholarProvider
from llm_claw.providers.aisa_tavily import AIsaTavilyProvider
from llm_claw.providers.router import ProviderRouter
from llm_claw.pipeline.engine import _provider_queries
from llm_claw.publisher_artifacts import publisher_artifact_kind, publisher_artifact_passage


def _task(task_type: str = "commercial_discovery_research") -> AcquisitionTask:
    return AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": task_type,
        "entity": {"name": "Education AI", "metadata": {"topic": "Education AI"}},
        "data_needed": ["teacher workflow pain"],
        "provider_policy": {"allowed_providers": ["aisa_tavily", "aisa_scholar", "aisa_jina_rerank", "aisa_similarweb", "crawler"]},
    })


def test_tavily_discovers_only_public_https_candidates(tmp_path: Path) -> None:
    provider = AIsaTavilyProvider(Settings(workspace=tmp_path, aisa_api_key="test"))
    provider.client.post = lambda path, payload: {"results": [  # type: ignore[method-assign]
        {"url": "https://school.example/report", "title": "Teacher workflow", "content": "Teachers spend hours reviewing drafts."},
        {"url": "http://private.example/report", "title": "Insecure"},
    ]}

    candidates, trace = provider.discover(_task(), PlannedQuery(text="teacher workflow pain", data_need="pain"))

    assert [item.url for item in candidates] == ["https://school.example/report"]
    assert trace.candidate_count == 1
    assert candidates[0].source_type == "candidate"


def test_exa_is_opt_in_one_document_query_and_returns_candidates_not_evidence(tmp_path: Path) -> None:
    first, second = "original contract requirements", "publisher booking terms and constraints"
    allow = ["aisa_exa", "openai_web_search", "crawler"]
    task = AcquisitionTask.model_validate({"domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Studio rental"}, "data_needed": [first, second],
        "source_policy": {"max_sources": 8, "primary_document_queries": [first, second]},
        "provider_policy": {"allowed_providers": allow, "source_plan": [{"provider": "aisa_exa", "label": "Web", "purpose": "Find a contract", "query_limit": 4}]}})
    off = Settings(workspace=tmp_path, aisa_api_key="test", provider_allowlist=["openai_web_search", "crawler"])
    settings = off.model_copy(update={"provider_allowlist": allow})
    assert "aisa_exa" not in ProviderRouter(off).select_providers(task)
    assert "aisa_exa" not in ProviderRouter(settings).select_providers(_task())
    assert "aisa_exa" in ProviderRouter(settings).select_providers(task)
    queries = [PlannedQuery(text=value, data_need=value) for value in [first, second, "unrelated"]]
    assert _provider_queries("aisa_exa", queries, task, settings) == [queries[1]]
    provider = AIsaExaProvider(settings)
    sent = []

    def search(path, payload):
        sent.append((path, payload))
        return {"results": [
            {"url": "https://studio.example/terms#booking", "title": "Studio Terms", "highlights": ["Publisher text hint."], "text": "not raw evidence"},
            {"url": "https://studio.example/terms", "title": "Duplicate"},
            {"url": "https://studio.example:1234/terms", "title": "Bad port"},
            {"url": "https://example.com@studio.example/terms", "title": "Bad userinfo"},
            {"url": "http://studio.example/terms", "title": "Insecure"},
        ]}

    provider.client.post = search  # type: ignore[method-assign]
    result, trace = provider.discover(task, queries[1])
    assert sent[0][0] == "/apis/v1/exa/search" and sent[0][1]["numResults"] == 8
    assert trace.candidate_count == 1 and result[0].source_type == "candidate"
    assert not result[0].is_official and result[0].url == "https://studio.example/terms"
    assert result[0].snippet == "Publisher text hint." and not result[0].metadata


def test_hourly_scope_is_not_overtime_and_does_not_displace_the_original_rule() -> None:
    query = "Original rental agreement for hourly photography studio offering hourly reservations and requiring a renter to provide a certificate of insurance"
    kind = publisher_artifact_kind(query)
    assert kind == "facility_insurance_intake"
    scope = "The studio can only be rented in one (1) hour increments."
    clause = "Renters must submit a certificate of insurance before the booking."
    assert publisher_artifact_passage(kind, scope, query=query) == "facility_hourly_scope"
    assert not publisher_artifact_passage(kind, "Property left beyond the rental is charged at the prevailing hourly rate.", query=query)
    assert not publisher_artifact_passage(kind, "HOURLY RENTAL RATES FOR EVENTS", query=query)
    assert publisher_artifact_passage(kind, "HOURLY RENTAL RATES FOR PHOTO/VIDEO PRODUCTIONS", query=query) == "facility_hourly_scope"
    assert publisher_artifact_passage(kind, f"{scope} {clause}", query=query) == "facility_insurance_intake_clause"


def test_tavily_keeps_older_original_docs_available_for_any_freshness(tmp_path: Path) -> None:
    provider = AIsaTavilyProvider(Settings(workspace=tmp_path, aisa_api_key="test"))
    seen = []
    def search(path, payload):
        seen.append(payload)
        return {"results": []}

    provider.client.post = search  # type: ignore[method-assign]
    for freshness in ("any", "recent", "latest"):
        provider.discover(_task().model_copy(update={"freshness": freshness}), PlannedQuery(text="official product manual", data_need="manual"))
    assert [payload.get("time_range") for payload in seen] == [None, "month", "week"]


def test_tavily_checks_publisher_scope_even_if_proxy_returns_other_domains(tmp_path: Path) -> None:
    provider = AIsaTavilyProvider(Settings(workspace=tmp_path, aisa_api_key="test"))
    sent = []

    def search(path, payload):
        sent.append(payload)
        return {"results": [
            {"url": "https://www.vendor.example/user-guide", "title": "Vendor User Guide"},
            {"url": "https://help.vendor.example/en/articles/setup", "title": "Vendor Help Article"},
            {"url": "https://vendor.example.other.example/user-guide", "title": "Unrelated Lookalike"},
            {"url": "https://community.vendor.example/user-guide", "title": "Community Post"},
            {"url": "https://other.example/user-guide", "title": "Other User Guide"},
        ]}

    provider.client.post = search  # type: ignore[method-assign]
    query = PlannedQuery(text="user manual", data_need="documentation", freshness="any", include_domains=["vendor.example"])
    candidates, _trace = provider.discover(_task(), query)
    assert sent[0]["include_domains"] == ["vendor.example"]
    assert "time_range" not in sent[0]
    assert [item.url for item in candidates] == ["https://www.vendor.example/user-guide", "https://help.vendor.example/en/articles/setup"]


def test_scholar_is_research_only_and_papers_still_require_fetch(tmp_path: Path) -> None:
    settings = Settings(workspace=tmp_path, aisa_api_key="test", provider_allowlist=["aisa_scholar", "crawler"])
    assert ProviderRouter(settings).select_providers(_task()) == ["crawler"]
    assert ProviderRouter(settings).select_providers(_task("commercial_deep_research")) == ["aisa_scholar", "crawler"]
    provider = AIsaScholarProvider(settings)
    seen: list[dict] = []
    def search(path: str, payload=None, params=None):
        seen.append({"path": path, "payload": payload, "params": params})
        return {"results": [{"title": "Teaching study", "link": "https://journal.example/study", "snippet": "A controlled study"}]}
    provider.client.post = search  # type: ignore[method-assign]
    candidates, _ = provider.discover(_task("commercial_deep_research"), PlannedQuery(text="AI teaching outcomes", data_need="academic"))
    assert seen[0]["payload"] is None
    assert seen[0]["params"]["query"] == "AI teaching outcomes"
    assert candidates[0].url == "https://journal.example/study"


def test_jina_rerank_changes_order_but_never_creates_candidates(tmp_path: Path) -> None:
    reranker = AIsaReranker(Settings(workspace=tmp_path, aisa_api_key="test"))
    reranker.client.post = lambda path, payload: {"results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}]}  # type: ignore[method-assign]
    candidates = [CandidateSource(provider="aisa_tavily", title=title, url=f"https://example.com/{index}") for index, title in enumerate(["Weak", "Strong"])]
    ranked, trace = reranker.rank("teacher pain", candidates)
    assert [item.title for item in ranked] == ["Strong", "Weak"]
    assert trace.status == "ok"
    reranker.client.post = lambda path, payload: {"results": [{"index": 99}]}  # type: ignore[method-assign]
    ranked, trace = reranker.rank("teacher pain", candidates)
    assert ranked == candidates
    assert trace.status == "error"


def test_extract_and_reddit_comment_fallbacks_are_bounded(tmp_path: Path, monkeypatch) -> None:
    settings = Settings(
        workspace=tmp_path, aisa_api_key="test", provider_allowlist=["aisa_tavily", "aisa_reddit"],
        aisa_extract_max_fallbacks=1, aisa_reddit_comments_max_fallbacks=1,
    )
    fetcher = SourceFetcher(settings)
    monkeypatch.setattr(source_fetcher, "_public_url_error", lambda *_args: None)
    monkeypatch.setattr(source_fetcher, "_open_url", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("blocked")))
    monkeypatch.setattr(source_fetcher, "_curl_fetch", lambda *_args: None)
    monkeypatch.setenv("CLAW_ENABLE_BROWSER_FETCH", "0")
    fetcher.aisa.post = lambda path, payload: {"results": [{"url": "https://example.com/article", "raw_content": "Teachers report a lengthy manual review workflow every day."}]}  # type: ignore[method-assign]
    def comments(path, params):
        assert params == {"url": "https://www.reddit.com/r/Teachers/comments/123/topic/"}
        return {"post": {"url": params["url"], "title": "AI classroom concerns", "selftext": "Teachers question whether this saves time."}, "comments": [{"body": "The review process still takes hours."}]}
    fetcher.aisa.get = comments  # type: ignore[method-assign]
    sources, diagnostics = fetcher.fetch_with_diagnostics([
        CandidateSource(provider="aisa_tavily", title="Article", url="https://example.com/article"),
        CandidateSource(
            provider="aisa_reddit",
            title="Discussion",
            url="https://www.reddit.com/r/Teachers/comments/123/topic/",
            metadata={"platform": "reddit", "public_handle": "u/teacher_ops"},
        ),
    ], allowed_providers={"aisa_tavily", "aisa_reddit"})
    assert [item.metadata["fetch_mode"] for item in sources] == ["aisa_tavily_extract", "aisa_reddit_comments"]
    assert [item.status for item in diagnostics] == ["fetched", "fetched"]
    assert fetcher.aisa_extract_attempts == 1
    assert fetcher.aisa_reddit_comment_attempts == 1
    assert "Teachers question" in sources[1].text
    assert sources[1].metadata["platform"] == "reddit"
    assert sources[1].metadata["public_handle"] == "u/teacher_ops"


def test_fetch_fallback_respects_task_provider_policy(tmp_path: Path, monkeypatch) -> None:
    settings = Settings(workspace=tmp_path, aisa_api_key="test", provider_allowlist=["aisa_tavily"])
    fetcher = SourceFetcher(settings)
    monkeypatch.setattr(source_fetcher, "_open_url", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("blocked")))
    monkeypatch.setattr(source_fetcher, "_curl_fetch", lambda *_args: None)
    monkeypatch.setattr(source_fetcher, "_node_fetch", lambda *_args: None)
    monkeypatch.setenv("CLAW_ENABLE_BROWSER_FETCH", "0")
    fetcher.aisa.post = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("AIsa must not be called"))  # type: ignore[method-assign]
    _sources, diagnostics = fetcher.fetch_with_diagnostics(
        [CandidateSource(provider="crawler", title="Public article", url="https://example.com/article")],
        allowed_providers={"crawler"},
    )
    assert diagnostics[0].status == "failed"
    assert fetcher.aisa_extract_attempts == 0


def test_http_200_reddit_challenge_uses_authorized_post_content_not_challenge_copy(tmp_path: Path, monkeypatch) -> None:
    settings = Settings(workspace=tmp_path, aisa_api_key="test", provider_allowlist=["aisa_reddit", "aisa_tavily"])
    fetcher = SourceFetcher(settings)
    post_url = "https://www.reddit.com/r/osc/comments/a1b2/monitoring/"
    body = (
        "<html><body><h1>We're committed to safety and security.</h1>"
        "<p>Complete the challenge below and let us know you’re a real person.</p></body></html>"
    ).encode()

    class Response:
        status = 200
        headers = {"content-type": "text/html"}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, limit):
            return body[:limit]

        def geturl(self):
            return post_url

    monkeypatch.setattr(source_fetcher, "_public_url_error", lambda *_args: None)
    monkeypatch.setattr(source_fetcher, "_open_url", lambda *_args, **_kwargs: Response())
    def unexpected(*_args, **_kwargs):
        raise AssertionError("A challenge is not a transient fetch failure")
    monkeypatch.setattr(source_fetcher, "_curl_fetch", unexpected)
    monkeypatch.setattr(source_fetcher, "_node_fetch", unexpected)
    monkeypatch.setattr(source_fetcher, "_browser_fetch", unexpected)
    fetcher.aisa.post = unexpected  # type: ignore[method-assign]
    fetcher.aisa.get = lambda path, params: {  # type: ignore[method-assign]
        "post": {"permalink": "/r/osc/comments/a1b2/", "url": "https://other.example/external-link",
                 "title": "Streaming setup", "selftext": "I can hear the delayed output on my microphone monitor."},
        "comments": [],
    }
    candidates = [CandidateSource(provider="aisa_reddit", title="Discussion", url=post_url)]
    sources, diagnostics = fetcher.fetch_with_diagnostics(candidates, allowed_providers={"aisa_reddit", "aisa_tavily"})
    assert diagnostics[0].fetch_mode == "aisa_reddit_comments"
    assert "I can hear the delayed output" in sources[0].text
    assert "challenge below" not in sources[0].text

    sources, diagnostics = fetcher.fetch_with_diagnostics(candidates, allowed_providers={"crawler"})
    assert sources == []
    assert diagnostics[0].drop_reason == "interstitial_response"


def test_similarweb_requires_explicit_public_domain_and_compacts_metrics(tmp_path: Path) -> None:
    provider = AIsaSimilarweb(Settings(workspace=tmp_path, aisa_api_key="test"))
    requests: list[dict] = []
    def get(path, params):
        requests.append(params)
        return {"data": [{"date": "2026-08-01", "visits": 1234, "bounce_rate": 0.3, "private_contact": "ignored"}]}
    provider.client.get = get  # type: ignore[method-assign]
    snapshots, traces = provider.traffic(["localhost", "example.com"], limit=2)
    assert _valid_domain("https://user:pass@example.com/") is None
    assert snapshots[0]["domain"] == "example.com"
    assert snapshots[0]["metrics"] == {"date": "2026-08-01", "visits": 1234, "bounce_rate": 0.3}
    assert requests[0]["start_date"] == requests[0]["end_date"] == snapshots[0]["period"]
    assert requests[0]["metrics"] == "visits,pages_per_visit,average_visit_duration,bounce_rate"
    assert len(traces) == 1


def test_reddit_snapshot_includes_bounded_replies_without_quoted_or_cross_thread_text(tmp_path: Path) -> None:
    settings = Settings(workspace=tmp_path, aisa_api_key="test", provider_allowlist=["aisa_reddit"])
    fetcher = SourceFetcher(settings)
    post_url = "https://www.reddit.com/r/osc/comments/abc123/monitoring/"
    direct = "I configured the corrected monitor output. The microphone signal reached it. It wasn't working until I changed the routing."
    nested = {"kind": "Listing", "data": {"children": [{"kind": "t1", "data": {
        "id": "reply", "permalink": "/r/osc/comments/abc123/monitoring/reply/",
        "body": f"> I paid for the tool, copied from somebody else.\n\n{direct}",
        "replies": {"data": {"children": [{"data": {"id": "late", "body": "A deeper reply still belongs to this thread."}}]}},
    }}]}}
    comments = [
        *[{"id": f"parent{i}", "body": "Some public background about the audio monitor setup."} for i in range(10)],
        {"id": "parent10", "body": "Question about routing to the corrected monitor output.", "replies": nested},
        {"id": "bot", "author": "AutoModerator", "body": "This is a moderation message."},
        {"id": "wrong", "permalink": "/r/osc/comments/other123/unrelated/", "body": "A different thread's evidence."},
        {"id": "duplicate", "body": "An unrelated duplicate with a different ID."},
        {"id": "parent10", "body": "Do not repeat this identified comment."},
    ]
    fetcher.aisa.get = lambda *_args: {"post": {"id": "abc123", "title": "Monitor setup"}, "comments": comments}  # type: ignore[method-assign]
    response = fetcher._aisa_reddit_thread(CandidateSource(provider="crawler", title="Monitor setup", url=post_url), {"aisa_reddit"})
    assert response is not None and response[2] == "aisa_reddit_comments"
    text = source_fetcher._html_to_text(response[0].decode())
    assert f"\n\n{direct}\n\n" in text
    assert "A deeper reply still belongs to this thread." in text
    assert all(excluded not in text for excluded in ("copied from", "moderation message", "different thread", "Do not repeat"))
    assert fetcher.aisa_reddit_comment_attempts == 1
