from pathlib import Path

import pytest

from llm_claw.cache import build_cache_key
from llm_claw.config import Settings
from llm_claw.models import AcquisitionTask, CandidateSource, PlannedQuery, ProviderTrace, RawSource, SourceFetchDiagnostic
from llm_claw.pipeline import engine as engine_module
from llm_claw.pipeline.engine import DataAcquisitionEngine, _prioritize_discussions, _prioritize_primary_documents, _provider_queries, _search_publisher_documents, _select_planned_sources
from llm_claw.providers.router import ProviderRouter
from llm_claw.planning import QueryPlanner


def test_bounded_document_selection_prefers_the_relevant_rule_to_keyword_coverage():
    query = "event venue vendor guidelines load-in approved contracted rental time setup policies"
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Event rental booking", "metadata": {"topic": "event venue rental booking"}},
        "data_needed": [query],
        "source_policy": {"max_sources": 8, "primary_document_queries": [query]},
        "provider_policy": {"allowed_providers": ["aisa_tavily"], "source_plan": [
            {"provider": "aisa_tavily", "label": "Web", "purpose": "Find original pages", "query_limit": 1},
        ]},
    })
    planned = PlannedQuery(text=query, data_need=query)
    common = {"query_id": planned.id, "provider": "aisa_tavily"}
    keyword_rich = CandidateSource(
        **common, title="Event venue vendor guidelines and rental policies",
        url="https://location-one.example/venue-vendor-guidelines",
        snippet="Read our contracted rental time and setup policies. The event venue vendor guidelines explain approved load-in. Vendors must park in designated parking areas.",
    )
    constraint = CandidateSource(
        **common, title="Vendor Guidelines",
        url="https://other-venue.example/vendor-guidelines",
        snippet="All vendors must finish setup during the contracted time. A copy is available from the event venue.",
    )
    assert _prioritize_primary_documents([keyword_rich, constraint], [planned], task) == [constraint]


def test_hourly_cancellation_prioritizes_service_rate_and_cutoff_hints_for_raw_fetch():
    query = 'voiceover recording studio rates cancellation fee studio time cancelled "studio hour"'
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Hourly voiceover studio", "metadata": {"topic": "Hourly voiceover recording studio"}},
        "data_needed": [query], "source_policy": {"max_sources": 8, "primary_document_queries": [query]},
        "provider_policy": {"allowed_providers": ["aisa_exa"], "source_plan": [
            {"provider": "aisa_exa", "label": "Web", "purpose": "Find original pages", "query_limit": 1},
        ]},
    })
    planned = QueryPlanner().plan(task, [query])[0]
    common = {"query_id": planned.id, "provider": "aisa_exa"}
    exact_title = CandidateSource(
        **common, title="Voiceover Recording Studio Rates and Cancellation Fee", url="https://one.example/rates",
        snippet="Full studio time charges apply to sessions cancelled with less than 24 hours notice.",
    )
    wrong_service = CandidateSource(
        **common, title="Music Recording Studio Rates and Cancellation Fee", url="https://music.example/rates",
        snippet="Music recording studio time is $95/hr. Cancellations within 24 hours carry a late fee.",
    )
    actual_scope = CandidateSource(
        **common, title="Rates and Policies", url="https://other.example/rates",
        snippet="Hourly studio charges are in effect during client-directed voicing. Studio recording sessions canceled or postponed less than 24",
    )
    assert _prioritize_primary_documents([exact_title, wrong_service, actual_scope], [planned], task) == [actual_scope]
    assert not engine_module._has_claimed_publisher_rule(
        "facility_hourly_cancellation", [actual_scope.snippet], query, actual_scope.title,
    )


def test_issuer_scope_only_applies_to_recognized_primary_document_requests():
    audio = "ACX audiobook audio analysis tool FAQ site:acx.com"
    freight = "freight carrier cargo claims delivery receipt visible damage instructions site:tforcefreight.com"
    unknown = "ACX audiobook audio analysis tool FAQ site:acx.com.other.example"
    topical_only = "audiobook marketing site:acx.com"
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Public documentation"},
        "data_needed": [audio, freight, unknown, topical_only],
        "source_policy": {"primary_document_queries": [audio, freight, unknown, topical_only]},
    })
    planned = QueryPlanner().plan(task, task.data_needed)
    assert [query.include_domains for query in planned] == [["acx.com"], ["tforcefreight.com"], [], []]


def _task() -> AcquisitionTask:
    return AcquisitionTask.model_validate(
        {
            "entity": {"project_name": "Example Housing Project", "city": "San Jose"},
            "data_needed": ["planning status", "staff report", "CEQA status"],
            "provider_policy": {"allowed_providers": ["mock", "search_api", "crawler", "claude"]},
        }
    )


def test_provider_router_selects_search_mock_claude_and_crawler(tmp_path: Path) -> None:
    settings = Settings(workspace=tmp_path, provider_allowlist=["mock", "search_api", "crawler", "claude"])
    providers = ProviderRouter(settings).select_providers(_task())

    assert providers == ["search_api", "mock", "claude", "crawler"]


def test_provider_router_selects_gemini_when_allowed(tmp_path: Path) -> None:
    task = AcquisitionTask.model_validate(
        {
            "entity": {"project_name": "Example Housing Project", "city": "San Jose"},
            "data_needed": ["planning status"],
            "provider_policy": {"allowed_providers": ["gemini", "crawler"]},
        }
    )
    settings = Settings(workspace=tmp_path, provider_allowlist=["gemini", "crawler"])

    assert ProviderRouter(settings).select_providers(task) == ["gemini", "crawler"]


def test_provider_router_selects_aisa_reddit_only_when_budget_allows(tmp_path: Path) -> None:
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery",
        "entity": {"name": "AI for Education"},
        "data_needed": ["site:reddit.com AI for Education pain"],
        "provider_policy": {"allowed_providers": ["aisa_reddit", "crawler"]},
    })
    settings = Settings(workspace=tmp_path, provider_allowlist=["aisa_reddit", "crawler"])

    assert ProviderRouter(settings).select_providers(task) == ["aisa_reddit", "crawler"]
    settings.aisa_reddit_max_queries = 0
    assert ProviderRouter(settings).select_providers(task) == ["crawler"]


def test_commercial_discovery_routes_x_and_honors_source_lane_limits(tmp_path: Path) -> None:
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery",
        "task_type": "commercial_discovery_research",
        "entity": {"name": "AI founder"},
        "data_needed": [
            "site:x.com AI founder pain",
            "site:x.com AI founder alternative",
            "site:x.com AI founder pricing",
            "AI founder procurement pricing",
        ],
        "provider_policy": {
            "allowed_providers": ["aisa_twitter", "openai_web_search", "crawler"],
            "source_plan": [
                {"provider": "aisa_twitter", "label": "X", "purpose": "pain", "query_limit": 2, "required": True},
                {"provider": "openai_web_search", "label": "Web", "purpose": "fallback", "query_limit": 1},
            ],
        },
    })
    settings = Settings(
        workspace=tmp_path,
        provider_allowlist=["aisa_twitter", "openai_web_search", "crawler"],
        aisa_twitter_max_queries=4,
    )
    queries = QueryPlanner().plan(task, task.data_needed)

    assert ProviderRouter(settings).select_providers(task) == ["openai_web_search", "aisa_twitter", "crawler"]
    assert len(_provider_queries("aisa_twitter", queries, task, settings)) == 2
    web_queries = _provider_queries("openai_web_search", queries, task, settings)
    assert len(web_queries) == 1
    assert "site:" not in web_queries[0].text


def test_source_budget_keeps_provider_and_query_coverage_after_ranking() -> None:
    seed = CandidateSource(provider="crawler", title="Supplied record", url="https://evidence.example/source")
    reddit = [CandidateSource(provider="aisa_reddit", query_id="r1", title="Forum post",
                              url=f"https://www.reddit.com/r/topic/comments/{index}/") for index in range(7)]
    web = [CandidateSource(provider="aisa_tavily", query_id=query, title="Open-web document", url=f"https://web-{idx}.example/source")
           for idx, query in enumerate(["w1", "w1", "w2", "w3"])]
    candidates = [seed, *reddit, *web]
    assert _select_planned_sources(candidates, [seed], 5) == [seed, reddit[0], web[0], reddit[1], web[2]]
    assert _select_planned_sources(candidates, [seed], 12) == [
        seed, reddit[0], web[0], reddit[1], web[2], reddit[2], web[3], reddit[3], web[1], *reddit[4:],
    ]


def test_exact_document_query_keeps_a_matching_manual_even_late_in_provider_results(tmp_path) -> None:
    direct = "sync inventory webhook how to use"
    manual = "inventory sync webhook payload setup guide"
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Inventory sync", "metadata": {"topic": "inventory sync"}},
        "data_needed": [direct, "inventory sync operator discussion", manual],
        "source_policy": {"max_sources": 8, "linked_document_budget": 2, "primary_document_queries": [direct, manual]},
        "provider_policy": {"source_plan": [
            {"provider": "aisa_tavily", "label": "Web", "purpose": "Original docs", "query_limit": 1},
            {"provider": "openai_web_search", "label": "Web", "purpose": "Corroboration", "query_limit": 1},
        ]},
    })
    queries = QueryPlanner().plan(task, task.data_needed)
    first, second = queries[0], queries[-1]
    assert (first.freshness, queries[1].freshness, second.freshness) == ("any", task.freshness, "any")
    settings = Settings(workspace=tmp_path)
    assert [item.data_need for item in _provider_queries("aisa_tavily", queries, task, settings)] == [direct]
    assert [item.data_need for item in _provider_queries("openai_web_search", queries, task, settings)] == [manual]
    blog = CandidateSource(provider="aisa_tavily", query_id=first.id, title="Inventory sync options",
                           url="https://comparison.example/blog/sync", snippet="Inventory sync providers vary by price.")
    document = CandidateSource(provider="aisa_tavily", query_id=first.id, title="Inventory sync webhook",
                               url="https://maker.example/docs/inventory-webhook", snippet="Enable inventory sync and select a webhook payload.")
    duplicate = document.model_copy(update={"query_id": queries[1].id, "id": "other-query"})
    second_doc = CandidateSource(provider="openai_web_search", query_id=second.id, title="Inventory sync webhook",
                                 url="https://other.example/support/webhook", snippet="Configure inventory sync webhook payload delivery.")
    first_extra = CandidateSource(provider="aisa_tavily", query_id=first.id, title="Inventory sync webhook how to use",
                                  url="https://another.example/docs/inventory-webhook", snippet="Configure sync inventory webhook how to use and deliver payloads.")
    ranked = [duplicate, blog, document, first_extra, second_doc]
    chosen = _prioritize_primary_documents(ranked, queries, task)
    assert chosen[-1].id == second_doc.id and chosen[0].id in {document.id, first_extra.id}
    budgeted = _select_planned_sources([*chosen, blog], [], 3, primary_documents=chosen)
    assert budgeted[:2] == chosen
    assert len(budgeted) == 3


def test_procedures_manual_can_fill_the_publisher_rule_slot_without_a_policy_path() -> None:
    how = "grant reimbursement approved budget software documentation"
    rule = "grant reimbursement approved budget before approving payment official procedures"
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "grant reimbursement", "metadata": {"topic": "grant reimbursement"}},
        "data_needed": [how, rule], "source_policy": {"max_sources": 8, "primary_document_queries": [how, rule]},
        "provider_policy": {"source_plan": [{"provider": "aisa_tavily", "label": "Web", "purpose": "Original documents"}]},
    })
    q_tool, q_rule = QueryPlanner().plan(task, task.data_needed)
    original = CandidateSource(provider="aisa_tavily", query_id=q_rule.id,
                               title="Grant Reimbursement Procedures Manual",
                               url="https://issuer.example/finance/grants",
                               snippet="Reviewers must match each grant reimbursement to the approved budget before approving payment.")
    template = original.model_copy(update={"id": "template", "title": "Grant reimbursement procedures manual template",
                                           "url": "https://issuer.example/finance/sample-template"})
    tool = CandidateSource(provider="aisa_tavily", query_id=q_tool.id, title="Grant Reimbursement Budget Control",
                           url="https://vendor.example/docs/grants",
                           snippet="Set up the approved budget for grant reimbursement and enable a reviewer.")
    assert _prioritize_primary_documents([template, tool, original], [q_tool, q_rule], task) == [tool, original]


def test_document_slots_do_not_reward_keyword_dense_blog_posts_and_templates() -> None:
    how = "school photography roster match student photos software help center documentation"
    rule = "school photography roster submission requirements agreement"
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "school photography", "metadata": {"topic": "school photography"}},
        "data_needed": [how, rule], "source_policy": {"max_sources": 8, "primary_document_queries": [how, rule]},
        "provider_policy": {"source_plan": [{"provider": "openai_web_search", "label": "Web", "purpose": "Original documents"}]},
    })
    one, two = QueryPlanner().plan(task, task.data_needed)

    def page(query, title, url, snippet, verified=False):
        return CandidateSource(provider="openai_web_search", query_id=query.id, title=title, url=url, snippet=snippet,
                               metadata={"web_search_url_verified": verified})

    article = page(one, "School photography roster match student photos", "https://tips.example/post/roster-match",
                   "School photography roster match student photos software help center documentation.", True)
    template = page(two, "School photography roster submission requirements template", "https://vendor.example/requirements-template",
                   rule, True)
    manual = page(one, "Assigning student photos", "https://help.camera.example/en/support/photo-assignment",
                  "Use a school photography roster to match the photo to the student.")
    agreement = page(two, "School Photography Agreement", "https://schoolphoto.example/school-photography-agreement",
                     "Roster submission requirements for staff.")
    assert _prioritize_primary_documents([article, template, manual, agreement], [one, two], task) == [manual, agreement]
    assert _prioritize_primary_documents([article, template], [one, two], task) == []
    assert _select_planned_sources([article, template], [], 8) == [article, template]


def test_discussion_budget_preserves_topical_threads_without_displacing_all_docs() -> None:
    official_query = "supplier replenishment feature documentation"
    operator_query = 'supplier replenishment purchase orders operator discussion: "I tried" OR "had to"'
    reddit_query = "site:reddit.com supplier replenishment orders"
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "entity": {"name": "Supplier replenishment"},
        "data_needed": [official_query, operator_query, reddit_query],
        "source_policy": {"max_sources": 8, "discussion_fetch_budget": 2, "discussion_queries": [operator_query, reddit_query]},
        "provider_policy": {"source_plan": [{"provider": "openai_web_search", "label": "Web", "purpose": "Sources"}]},
    })
    official, operator, native = QueryPlanner().plan(task, task.data_needed)
    seed = CandidateSource(provider="crawler", title="User supplied", url="https://record.example/seed")
    docs = [CandidateSource(provider="openai_web_search", query_id=official.id, title="Supplier replenishment",
                            url=f"https://manual.example/document/{index}") for index in range(9)]
    generic = CandidateSource(provider="openai_web_search", query_id=operator.id, title="New color printer",
                              url="https://forums.example.org/threads/reviews/1")
    wrong_query = CandidateSource(provider="openai_web_search", query_id=official.id, title="Supplier replenishment",
                                  url="https://forums.example.org/threads/supplier-replenishment")
    first = CandidateSource(provider="aisa_reddit", query_id=native.id, title="Supplier replenishment purchase orders",
                            url="https://www.reddit.com/r/shopkeeping/comments/1/",
                            snippet="We tried tracking supplier orders manually and the restocking got delayed.")
    same_board = CandidateSource(provider="openai_web_search", query_id=operator.id, title="Supplier replenishment orders",
                                 url="https://old.reddit.com/r/shopkeeping/comments/2/")
    second = CandidateSource(provider="openai_web_search", query_id=operator.id, title="Supplier replenishment errors",
                             url="https://community.example.org/discussions/replenishment/123")
    ranked = [seed, *docs, generic, wrong_query, first, same_board, second]
    assert _prioritize_discussions(ranked, [official, operator, native], task) == [first, second]
    assert _prioritize_discussions([first, same_board], [official, operator, native], task) == [first]
    before = _select_planned_sources(ranked, [seed], 8)
    assert len(before) == 8 and second not in before[:6]  # two slots may go to linked manuals
    after = _select_planned_sources(ranked, [seed], 8, [first, second])
    assert after[:3] == [seed, first, second]
    assert len(set(item.id for item in after)) == 8 and docs[0] in after
    task.source_policy.max_sources = 3
    assert not _prioritize_discussions(ranked, [official, operator, native], task)


@pytest.mark.parametrize("exa_enabled", [False, True])
def test_document_search_replaces_the_independent_index_without_adding_a_request(tmp_path, monkeypatch, exa_enabled):
    needs = ["studio rental insurance requirements", "studio rental agreement original certificate of insurance terms"]
    planned = ["aisa_tavily", "aisa_exa", "openai_web_search", "crawler"]
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Studio rental"}, "data_needed": needs,
        "source_policy": {"max_sources": 8, "primary_document_queries": needs},
        "provider_policy": {"allowed_providers": planned, "source_plan": [
            {"provider": name, "purpose": "Original public documents", "label": name, "query_limit": 0 if name == "crawler" else 1}
            for name in planned]},
    })
    calls = []

    class Provider:
        def __init__(self, name):
            self.name = name

        def discover(self, _task, query):
            calls.append((self.name, query.data_need))
            return [], ProviderTrace(provider=self.name)

    monkeypatch.setattr(engine_module, "build_provider", lambda name, _settings: Provider(name))
    allowed = planned if exa_enabled else [item for item in planned if item != "aisa_exa"]
    engine = DataAcquisitionEngine(Settings(workspace=tmp_path, provider_allowlist=allowed, aisa_api_key="test"))
    engine.run(task)
    assert sorted(name for name, _ in calls) == sorted(["aisa_tavily", "aisa_exa" if exa_enabled else "openai_web_search"])
    if exa_enabled:
        assert ("aisa_exa", needs[1]) in calls


def test_failed_threads_get_one_replacement_inside_the_fetch_limit(tmp_path, monkeypatch) -> None:
    discussion = "supplier replenishment order delays operator discussion: I tried"
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Supplier replenishment", "metadata": {"topic": "supplier replenishment"}},
        "data_needed": [discussion, "supplier replenishment product documentation"],
        "source_policy": {"max_sources": 8, "discussion_fetch_budget": 2, "discussion_queries": [discussion], "linked_document_budget": 2},
        "provider_policy": {"allowed_providers": ["openai_web_search", "crawler"], "source_plan": [
            {"provider": "openai_web_search", "label": "Web", "purpose": "Sources", "query_limit": 2},
        ]},
    })
    threads = [f"https://forum-{index}.example/threads/supplier-replenishment" for index in range(6)]
    docs = [f"https://docs-{index}.example/replenishment" for index in range(8)]

    class Provider:
        def discover(self, _task, query):
            urls = threads if query.text == discussion else docs
            return [CandidateSource(provider="openai_web_search", query_id=query.id, url=url, title="Supplier replenishment orders")
                    for url in urls], ProviderTrace(provider="openai_web_search")

    monkeypatch.setattr(engine_module, "build_provider", lambda *_: Provider())
    engine = DataAcquisitionEngine(Settings(workspace=tmp_path, provider_allowlist=["openai_web_search", "crawler"], openai_api_key="test"))
    calls = []

    def fetch(candidates, **_kwargs):
        calls.append([candidate.url for candidate in candidates])
        sources, diagnostics = [], []
        for candidate in candidates:
            fetched = candidate.url not in threads or len(calls) > 1
            diagnostics.append(SourceFetchDiagnostic(candidate_id=candidate.id, url=candidate.url,
                                                       status="fetched" if fetched else "failed"))
            if fetched:
                sources.append(RawSource(candidate_id=candidate.id, source_url=candidate.url, source_title=candidate.title,
                                         source_type="webpage", content_hash=candidate.id,
                                         text="We tried issuing supplier replenishment orders manually but had to redo the invoices."))
        return sources, diagnostics

    monkeypatch.setattr(engine.fetcher, "fetch_with_diagnostics", fetch)
    pack = engine.run(task)
    assert calls[0][:2] == threads[:2]
    assert len(calls) == 2 and calls[1][0] in threads[2:] and calls[1][0] not in calls[0]
    assert sum(map(len, calls)) == len(pack.source_fetch_diagnostics) == 8
    assert pack.structured_data["discussion_selection"] == {"prioritized": 2, "replacement": 1, "attempted": 3,
                                                           "fetched": 1, "with_excerpts": 1}


def test_optional_linked_document_budget_prioritizes_pdf_search_on_web_provider(tmp_path) -> None:
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Mobile notation"},
        "data_needed": ["mobile notation features", "live notation user manual filetype:pdf", "site:reddit.com mobile notation"],
        "source_policy": {"linked_document_budget": 2},
        "provider_policy": {"source_plan": [{"provider": "openai_web_search", "label": "Web", "purpose": "evidence", "query_limit": 1}]},
    })
    settings = Settings(workspace=tmp_path)
    queries = QueryPlanner().plan(task, task.data_needed)
    assert _provider_queries("openai_web_search", queries, task, settings) == [queries[1]]
    assert _provider_queries("aisa_tavily", queries, task, settings) == queries[:2]


def test_marked_document_queries_precede_the_unmarked_pdf_fallback(tmp_path) -> None:
    data = ["roster CSV match photos help center", "roster photo missing assignment manual tagging help", "portrait filetype:pdf"]
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "school photography"}, "data_needed": data,
        "source_policy": {"linked_document_budget": 2, "primary_document_queries": data[:2]},
        "provider_policy": {"source_plan": [{"provider": "openai_web_search", "label": "Web", "purpose": "Original documents", "query_limit": 2}]},
    })
    planned = QueryPlanner().plan(task, data)
    assert _provider_queries("openai_web_search", planned, task, Settings(workspace=tmp_path)) == [planned[1], planned[0]]


def test_independently_marked_jobs_keep_the_lead_and_distinct_originals_under_the_same_cap(tmp_path) -> None:
    needs = ["booked copier visits route scheduling help", "missing toner returns support", "maintenance invoices meters reconciliation manual"]
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Copier visits, toner returns and maintenance invoices",
                   "metadata": {"topic": "Copier visits, toner returns and maintenance invoices"}},
        "data_needed": needs, "source_policy": {"max_sources": 25, "linked_document_budget": 2,
                                               "primary_document_queries": needs},
        "provider_policy": {"source_plan": [
            {"provider": "openai_web_search", "label": "Web", "purpose": "Original documents", "query_limit": 2},
            {"provider": "aisa_tavily", "label": "Web", "purpose": "Original documents", "query_limit": 3},
        ]},
    })
    planned = QueryPlanner().plan(task, needs)
    settings = Settings(workspace=tmp_path, aisa_tavily_max_queries=4)
    assert _provider_queries("openai_web_search", planned, task, settings) == planned[:2]
    assert _provider_queries("aisa_tavily", planned, task, settings) == planned

    descriptions = [
        ("https://maker.example/docs/copier-route-visits", "Booked copier visits route scheduling",
         "Configure booked copier service visits and schedule routes."),
        ("https://maker.example/docs/missing-toner-returns", "Missing toner returns",
         "Choose missing toner returns to check the restock."),
        ("https://second.example/docs/maintenance-invoices", "Maintenance invoices meters reconciliation",
         "Reconcile maintenance invoices against copier meters."),
    ]
    originals = [CandidateSource(provider="aisa_tavily", query_id=query.id, url=url, title=title, snippet=snippet)
                 for query, (url, title, snippet) in zip(planned, descriptions)]
    same_page = originals[0].model_copy(update={"id": "same-original", "query_id": planned[1].id,
                                               "title": "Missing toner returns", "snippet": "Check missing toner returns."})
    ranked = _prioritize_primary_documents([*originals, same_page], planned, task)
    assert {item.id for item in ranked} == {item.id for item in originals}
    assert len(_select_planned_sources(ranked, [], 25, primary_documents=ranked)) == 3


def test_marked_public_authority_query_keeps_both_publisher_scope_and_raw_fetch_selection(tmp_path):
    need = "accessible parking spaces separate each parking facility official accessibility standard site:ada.gov"
    community = "site:reddit.com accessible parking spaces operator experience"
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Parking facility accessibility", "metadata": {"topic": "Parking facility accessibility"}},
        "data_needed": [need, community],
        "source_policy": {"max_sources": 8, "primary_document_queries": [need]},
        "provider_policy": {"source_plan": [{"provider": "aisa_tavily", "label": "Web", "purpose": "Official original", "query_limit": 1}]},
    })
    planned = QueryPlanner().plan(task, [need, community])
    assert planned[0].include_domains == ["ada.gov"] and not planned[1].include_domains
    assert _provider_queries("aisa_tavily", planned, task, Settings(workspace=tmp_path)) == planned[:1]
    common = {"provider": "aisa_tavily", "query_id": planned[0].id, "title": "Accessible Parking Spaces",
              "snippet": "Accessible spaces are calculated separately for each parking facility."}
    official = CandidateSource(url="https://www.ada.gov/topics/parking/", **common)
    mirror = CandidateSource(url="https://parking-advice.example/accessible-parking", **common)
    assert _prioritize_primary_documents([mirror, official], planned, task) == [official]


def test_primary_document_budget_prefers_actual_help_articles_over_homepage_advice():
    need = "field service booked appointments route sequencing software help center"
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Field service appointments", "metadata": {"topic": "Field service appointments"}},
        "data_needed": [need], "source_policy": {"max_sources": 25, "primary_document_queries": [need]},
        "provider_policy": {"source_plan": [{"provider": "aisa_tavily", "label": "Web", "purpose": "Original docs", "query_limit": 1}]},
    })
    queries = QueryPlanner().plan(task, [need])
    common = {"provider": "aisa_tavily", "query_id": queries[0].id,
              "snippet": "Schedule booked field service appointments; select appointments to sequence routes."}
    official = CandidateSource(url="https://help.maker.example/s/articleView?id=service.fs_appointments.htm&language=en_US&type=5",
                               title="Sequence field service appointments", **common)
    editorial = CandidateSource(url="https://staffing.example/how-to-improve-field-service-scheduling",
                                 title="Field Service Appointment Route Sequencing and Scheduling Guide", **common)
    unrelated_query = official.model_copy(update={"url": "https://help.maker.example/s/articleView?id=service.fs_appointments.htm&action=other"})
    non_standard_port = official.model_copy(update={"url": "https://help.maker.example:8080/s/articleView?id=service.fs_appointments.htm"})
    assert _prioritize_primary_documents([editorial, unrelated_query, non_standard_port, official], queries, task) == [official]
    assert _prioritize_primary_documents([editorial, unrelated_query, non_standard_port], queries, task) == []


def test_public_permit_document_slot_rejects_consultant_copy_and_publisher_lookalikes():
    need = "commercial sign permit application checklist illumination municipal permit office"
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Commercial sign permitting", "metadata": {"topic": "Commercial sign permitting"}},
        "data_needed": [need], "source_policy": {"max_sources": 8, "primary_document_queries": [need]},
        "provider_policy": {"source_plan": [{"provider": "aisa_tavily", "label": "Web", "purpose": "Original permit forms", "query_limit": 1}]},
    })
    queries = QueryPlanner().plan(task, [need])
    common = {"provider": "aisa_tavily", "query_id": queries[0].id, "title": "Commercial Sign Permit Application Checklist",
              "snippet": "Submit the building sign permit application with sign dimensions and illumination details."}
    issuer = CandidateSource(url="https://examplecity.gov/building/sign-permit/", **common)
    consultant = CandidateSource(url="https://consultant.example/sign-permit/", **common)
    lookalike = CandidateSource(url="https://examplecity.gov.second.example/sign-permit/", **common)
    assert _prioritize_primary_documents([consultant, lookalike, issuer], queries, task) == [issuer]


def test_primary_document_budget_prefers_issuer_procedures_over_generic_website_terms():
    needs = ["parts availability local stock distributor inventory", "rejected warranty claims status manufacturer help",
             "supplier return credits policy original invoice core return"]
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Appliance parts warranty and supplier returns", "metadata": {"topic": "Appliance parts warranty and supplier returns"}},
        "data_needed": needs, "source_policy": {"max_sources": 25, "primary_document_queries": needs},
        "provider_policy": {"source_plan": [{"provider": "aisa_tavily", "label": "Web", "purpose": "Original docs", "query_limit": 3}]},
    })
    queries = QueryPlanner().plan(task, needs)
    rows = [
        (0, "https://catalog.example/inventory", "Appliance parts local stock and availability",
         "Enter your part number or ZIP code to check local inventory."),
        (1, "https://intercom.help/issuer/en/articles/1234567-claims-status", "Rejected warranty claims status",
         "A rejected warranty claim is handled by the manufacturer."),
        (2, "https://maker.example/core-return-process", "Supplier credit process for appliance core returns",
         "Return the exact core from the original invoice before the supplier credit is issued."),
        (2, "https://other.example/legal/terms-of-use", "Appliance parts supplier return credit policy",
         "Supplier return credits policy, original invoice requirements, and core returns."),
        (2, "https://other.example/the-best-distributor-return-policies", "Best supplier return credit policy",
         "Supplier return credits policy, original invoice requirements, and core returns."),
        (1, "https://help.other.example/warranty-information", "Appliance warranty claims manufacturer help",
         "Look up warranty terms and how to schedule a repair."),
        (0, "https://help.other.example/appliance-parts-ordering", "Parts availability distributor help",
         "Use a part number or model to add the part to your order."),
    ]
    candidates = [CandidateSource(provider="aisa_tavily", query_id=queries[i].id, url=url, title=title, snippet=snippet)
                  for i, url, title, snippet in rows]
    assert _prioritize_primary_documents(candidates, queries, task) == candidates[:3]


def test_primary_authority_query_prefers_regulators_original_over_implementation_summary():
    need = "elevator inspection approved agency report filing requirements official authority"
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Elevator inspection", "metadata": {"topic": "Elevator inspection"}},
        "data_needed": [need], "source_policy": {"max_sources": 25, "primary_document_queries": [need]},
        "provider_policy": {"source_plan": [{"provider": "aisa_tavily", "label": "Web", "purpose": "Original docs", "query_limit": 1}]},
    })
    queries = QueryPlanner().plan(task, [need])
    common = {"provider": "aisa_tavily", "query_id": queries[0].id,
              "snippet": "The approved agency must submit an elevator inspection report to the building department."}
    source = CandidateSource(url="https://city.gov/buildings/elevators.page", title="Elevator inspection filings", **common)
    commercial = CandidateSource(url="https://maker.example/help/elevator-inspection-filing-requirements",
                                 title="Elevator inspection approved agency report filing requirements", **common)
    impostor = source.model_copy(update={"url": "https://city.gov.vendor.example/buildings/elevators.page"})
    assert _prioritize_primary_documents([commercial, impostor, source], queries, task) == [source]
    assert _prioritize_primary_documents([impostor], queries, task) == []


def test_primary_feature_query_and_marked_operator_query_keep_independent_slots(tmp_path) -> None:
    operator = 'replenishment delays operator discussion: "I tried" OR "not working"'
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Supplier quote comparison and replenishment"},
        "data_needed": ["supplier quote CSV export official features", operator,
                        "supplier quote comparison manual filetype:pdf", "site:reddit.com replenishment delays"],
        "source_policy": {"linked_document_budget": 2, "discussion_fetch_budget": 2, "discussion_queries": [operator]},
        "provider_policy": {"source_plan": [
            {"provider": "aisa_tavily", "label": "Web", "purpose": "General public sources", "query_limit": 2},
            {"provider": "openai_web_search", "label": "Corroboration", "purpose": "Independent sources", "query_limit": 2},
        ]},
    })
    settings = Settings(workspace=tmp_path)
    queries = QueryPlanner().plan(task, task.data_needed)
    assert _provider_queries("aisa_tavily", queries, task, settings) == queries[:2]
    assert _provider_queries("openai_web_search", queries, task, settings) == [queries[2], queries[1]]


def test_linked_documents_fit_the_global_budget_and_do_not_recurse(tmp_path, monkeypatch) -> None:
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Vocal notation"},
        "data_needed": ["vocal notation user manual"],
        "source_policy": {"max_sources": 3, "linked_document_budget": 2},
        "provider_policy": {"allowed_providers": ["crawler"]},
        "seed_sources": [
            {"provider": "crawler", "title": "Vocal notation", "url": "https://maker.example/product"},
            {"provider": "crawler", "title": "Vocal notation alternatives", "url": "https://other.example/product"},
        ],
    })
    engine = DataAcquisitionEngine(Settings(workspace=tmp_path, provider_allowlist=["crawler"]))
    calls = []

    def fetch(candidates, *, allowed_providers, follow_sec_filings):
        assert allowed_providers == {"crawler"}
        assert not follow_sec_filings
        calls.append([candidate.url for candidate in candidates])
        sources, diagnostics = [], []
        for candidate in candidates:
            page = tmp_path / (candidate.id + ".html")
            page.write_text('<a href="/manual">User manual</a>' if candidate.url.endswith("/product") else
                            '<a href="/manual/more">Technical manuals</a>', encoding="utf-8")
            sources.append(RawSource(source_url=candidate.url, source_title=candidate.title, source_type="webpage",
                                     text="Vocal notation captures songs and records editable vocal notation.",
                                     raw_path=str(page), content_hash=candidate.id, metadata=candidate.metadata))
            diagnostics.append(SourceFetchDiagnostic(url=candidate.url, status="fetched"))
        return sources, diagnostics

    monkeypatch.setattr(engine.fetcher, "fetch_with_diagnostics", fetch)
    pack = engine.run(task)
    assert calls == [["https://maker.example/product", "https://other.example/product"], ["https://maker.example/manual"]]
    assert [item.url for item in pack.candidate_sources] == calls[0] + calls[1]
    assert len(pack.source_fetch_diagnostics) == task.source_policy.max_sources
    assert pack.raw_sources[-1].metadata["linked_from_url"] == "https://maker.example/product"


def test_municipal_authority_search_prefers_an_exact_clause_to_a_permit_index():
    query = "residential deck permit requirements municipal permit office"
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Residential deck permit", "metadata": {"topic": "residential deck permit"}},
        "data_needed": [query], "source_policy": {"max_sources": 8, "primary_document_queries": [query]},
        "provider_policy": {"allowed_providers": ["aisa_tavily"], "source_plan": [
            {"provider": "aisa_tavily", "label": "Web", "purpose": "Issuer originals", "query_limit": 1},
        ]},
    })
    planned = PlannedQuery(text=query, data_need=query)
    common = {"query_id": planned.id, "provider": "aisa_tavily"}
    index = CandidateSource(**common, url="https://city.gov/permits/residential-deck-permit",
                            title="Municipal Permit Office: Residential Deck Permit Requirements",
                            snippet="Review our residential deck permit requirements and application instructions.",
                            metadata={"web_search_url_verified": True})
    handout = CandidateSource(**common, url="https://city.gov/guides/deck-permit.pdf", title="Deck Permit Instructions",
                              snippet="A building permit is required for residential decks when attached to a dwelling.")
    assert _prioritize_primary_documents([index, handout], [planned], task) == [handout]
    assert _prioritize_primary_documents([
        handout.model_copy(update={"url": "https://city.gov/news/deck-permit.pdf"}),
        handout.model_copy(update={"url": "https://builder.example/guides/deck-permit.pdf"}),
        index,
    ], [planned], task) == [index]


@pytest.mark.parametrize("first_outcome", ["failed", "index_only", "confirmed"])
def test_missing_publisher_rule_uses_one_same_query_alternative_in_reserved_budget(tmp_path, monkeypatch, first_outcome):
    query = "residential deck permit requirements municipal permit office"
    first = "https://first-city.gov/building/deck-permit/"
    backup = "https://second-city.gov/building/deck-permit/"
    filler = [f"https://local-contractor{i}.example/deck-permit" for i in range(1, 7)]
    title = "Residential Deck Permit Requirements"
    clause = "A building permit is required for residential decks when the deck is attached to a dwelling."
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Residential deck permit", "metadata": {"topic": "Residential deck permit"}},
        "data_needed": [query], "source_policy": {"max_sources": 8, "linked_document_budget": 2, "primary_document_queries": [query]},
        "provider_policy": {"allowed_providers": ["openai_web_search", "crawler"], "source_plan": [
            {"provider": "openai_web_search", "label": "Web", "purpose": "Original permits", "query_limit": 1},
            {"provider": "crawler", "label": "Raw", "purpose": "Original permits", "query_limit": 0},
        ]},
    })

    class Provider:
        def discover(self, task, planned):
            return [CandidateSource(provider="openai_web_search", query_id=planned.id, url=url, title=title, snippet=clause,
                                    metadata={"web_search_url_verified": url == first}) for url in [first, *filler, backup]], ProviderTrace(provider="openai_web_search")

    monkeypatch.setattr(engine_module, "build_provider", lambda *_: Provider())
    engine = DataAcquisitionEngine(Settings(workspace=tmp_path, provider_allowlist=["openai_web_search", "crawler"], openai_api_key="test"))
    calls = []

    def fetch(candidates, **_kwargs):
        calls.append([item.url for item in candidates])
        first_text = ("Apply for your residential deck permit and contact the permit office for current requirements."
                      if first_outcome == "index_only" else clause)
        sources = [RawSource(candidate_id=item.id, source_url=item.url, source_title=item.title, source_type="webpage",
                             content_hash=item.id, text=first_text if item.url == first else clause)
                   for item in candidates if first_outcome != "failed" or item.url != first]
        diagnostics = [SourceFetchDiagnostic(candidate_id=item.id, url=item.url,
                                             status="failed" if first_outcome == "failed" and item.url == first else "fetched")
                       for item in candidates]
        return sources, diagnostics

    monkeypatch.setattr(engine.fetcher, "fetch_with_diagnostics", fetch)
    pack = engine.run(task)
    assert calls[0][0] == first and backup not in calls[0]
    assert sum(map(len, calls)) == len(pack.source_fetch_diagnostics) == 8
    replacement = first_outcome != "confirmed"
    if replacement:
        assert calls[1][0] == backup
    assert pack.structured_data["primary_document_selection"]["replacement"] == int(replacement)
    assert pack.structured_data["primary_document_provenance"].get("replacement_urls", []) == ([backup] if replacement else [])
    assert any(item.source_url == (backup if replacement else first) and item.evidence_text == clause for item in pack.evidence)


def test_publisher_manual_lookup_derives_scope_from_acquired_pages(tmp_path, monkeypatch) -> None:
    topic = "Vocal notation user manual filetype:pdf"
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Vocal notation"}, "data_needed": [topic], "freshness": "recent",
        "source_policy": {"primary_document_queries": ["vocal notation software help documentation"]},
    })
    seen = []

    class Provider:
        def discover(self, task, query):
            seen.append(query)
            matches = [
                ("https://maker.example/docs/not-vocal", "Known vocal notation user manual"),
                ("https://maker.example/cart/manual", "User manual"),
                ("https://other.example/claimed.pdf", "User manual"),
                ("https://maker.example/downloads/notation-help.pdf", "Download file for notation"),
                ("https://maker.example/docs/overview", "User guide"),
                ("https://maker.example/best/vocal-notation", "Top 10 vocal notation tools"),
                ("https://help.maker.example/en/articles/edit-vocal-notation", "Edit vocal notation"),
            ]
            return [CandidateSource(url=url, title=title, provider="aisa_tavily") for url, title in matches], ProviderTrace(provider="aisa_tavily")

    monkeypatch.setattr(engine_module, "build_provider", lambda *_: Provider())
    sources = [RawSource(source_url=url, source_title="Vocal notation", source_type="webpage",
                         text="Vocal notation edit workflow.", content_hash="fixture")
               for url in ("https://maker.example/product", "https://www.reddit.com/r/notation", "https://apps.apple.com/example",
                           "https://compare.example/best/vocal-notation")]
    docs, trace = _search_publisher_documents(
        task, Settings(workspace=tmp_path), sources, {"https://maker.example/docs/not-vocal"}, [], 1,
    )
    assert len(seen) == 1 and seen[0].include_domains == ["maker.example"]
    assert seen[0].text == "vocal notation help center instructions" and seen[0].freshness == "any"
    assert [item.url for item in docs] == ["https://help.maker.example/en/articles/edit-vocal-notation"]
    assert docs[0].metadata["documentation_parent_url"] == "https://maker.example/product"
    assert "Retained 1 candidate" in trace.message


@pytest.mark.parametrize("first_outcome", ["index_only", "confirmed", "blocked_recovery"])
def test_missing_operator_clause_can_recover_an_original_on_an_unseen_domain(tmp_path, monkeypatch, first_outcome):
    need = 'shared commercial kitchen "proof of insurance" "before kitchen use" member requirements'
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Shared Commercial Kitchen", "metadata": {"topic": "Shared Commercial Kitchen"}},
        "data_needed": [need], "source_policy": {"max_sources": 8, "linked_document_budget": 2,
                                               "primary_document_queries": [need], "search_publisher_documents": True},
        "provider_policy": {"allowed_providers": ["aisa_tavily", "crawler"], "source_plan": [
            {"provider": "aisa_tavily", "label": "Web", "purpose": "Original terms", "query_limit": 1},
            {"provider": "crawler", "label": "Raw", "purpose": "Original terms", "query_limit": 0},
        ]},
    })
    first = "https://first.example/kitchen-membership"
    original = "https://second.example/getting-started"
    blocked = "https://blocked.example/kitchen-requirements"
    article = "https://third.example/blog/kitchen-requirements"
    clause = "Members must provide proof of insurance before kitchen use."
    other_pages = [f"https://vendor{i}.example/shared-commercial-kitchen" for i in range(1, 8)]
    queries, calls = [], []
    already_retrieved = first_outcome == "confirmed"
    block_primary = first_outcome == "blocked_recovery"

    class Provider:
        def discover(self, _task, planned):
            queries.append(planned)
            def result(url, title, snippet):
                return CandidateSource(provider="aisa_tavily", query_id=planned.id, url=url, title=title, snippet=snippet)
            if len(queries) == 1:
                return [result(first, "Shared Commercial Kitchen Membership", clause),
                        *(result(url, "Shared Commercial Kitchen", "Kitchen scheduling and stations.") for url in other_pages)], ProviderTrace(provider="aisa_tavily")
            assert planned.data_need == need and planned.freshness == "any" and not planned.include_domains
            assert "membership application" in planned.text and "before booking" in planned.text and "help center" not in planned.text
            return [result(article, "Shared Commercial Kitchen requirements", clause),
                    result(first, "Shared Commercial Kitchen Membership", clause),
                    *([result(blocked, "Shared Commercial Kitchen Member Requirements", clause).model_copy(
                        update={"metadata": {"web_search_url_verified": True}})] if block_primary else []),
                    result(original, "Getting Started", f"Welcome to our facility. {clause}")], ProviderTrace(provider="aisa_tavily")

    def fetch(candidates, **_kwargs):
        calls.append([item.url for item in candidates])
        passages = {first: clause if already_retrieved else "Our shared commercial kitchen membership includes access to food production stations.",
                    original: f"Our commercial kitchen supports local food businesses. {clause}"}
        sources = [RawSource(candidate_id=item.id, source_url=item.url, source_title=item.title, source_type="webpage",
                             content_hash=item.id, text=passages.get(item.url, "Our shared commercial kitchen rents preparation stations."))
                   for item in candidates if item.url != blocked]
        diagnostics = [SourceFetchDiagnostic(candidate_id=item.id, url=item.url,
                    status="dropped" if item.url == blocked else "fetched",
                    drop_reason="interstitial_response" if item.url == blocked else None) for item in candidates]
        return sources, diagnostics

    monkeypatch.setattr(engine_module, "build_provider", lambda *_: Provider())
    engine = DataAcquisitionEngine(Settings(workspace=tmp_path, provider_allowlist=["aisa_tavily", "crawler"], aisa_api_key="test"))
    monkeypatch.setattr(engine.fetcher, "fetch_with_diagnostics", fetch)
    pack = engine.run(task)
    assert len(queries) == (1 if already_retrieved else 2)
    assert sum(map(len, calls)) == len(pack.source_fetch_diagnostics) == 8
    assert article not in sum(calls, [])
    expected = first if already_retrieved else original
    assert any(item.source_url == expected and item.evidence_text == clause for item in pack.evidence)
    assert pack.structured_data["primary_document_provenance"]["original_rule_lookup_urls"] == (
        [] if already_retrieved else [blocked, original] if block_primary else [original]
    )
    attempts = {entry["requested_url"]: entry for entry in pack.structured_data["original_document_attempts"]}
    assert attempts[expected]["state"] == "decision_clause_retained"
    if not already_retrieved:
        assert attempts[first]["state"] == "no_matching_clause"
    if block_primary:
        assert attempts[blocked]["state"] == "fetch_unavailable"
        assert attempts[blocked]["drop_reason"] == "interstitial_response"
        assert attempts[blocked]["source_url"] is None


def test_cache_key_contains_stable_task_provider_dimensions() -> None:
    task = _task()

    first = build_cache_key(task, "Example query", "mock", "latest")
    second = build_cache_key(task, "Example query", "mock", "latest")
    different_provider = build_cache_key(task, "Example query", "search_api", "latest")

    assert first == second
    assert first.startswith("generic:mock:")
    assert first != different_provider


def test_cache_key_changes_when_provider_model_changes(monkeypatch) -> None:
    task = _task()
    task.provider_policy.allowed_providers = ["openai_web_search"]

    monkeypatch.setenv("LLM_CLAW_OPENAI_MODEL", "gpt-5.4-mini")
    first = build_cache_key(task, "Example query", "openai_web_search", "latest")
    monkeypatch.setenv("LLM_CLAW_OPENAI_MODEL", "gpt-5.6-sol")
    second = build_cache_key(task, "Example query", "openai_web_search", "latest")

    assert first != second


def test_commercial_discovery_preserves_targeted_queries_without_real_estate_terms() -> None:
    task = AcquisitionTask.model_validate(
        {
            "domain": "commercial_discovery",
            "task_type": "market_signal_research",
            "entity": {"name": "discovery run"},
            "data_needed": ["site:reddit.com AI cooling pain", "site:github.com AI cooling issue"],
            "provider_policy": {"allowed_providers": ["openai_web_search", "gemini", "crawler"]},
        }
    )

    queries = QueryPlanner().plan(task, task.data_needed)

    assert [query.text for query in queries] == task.data_needed
    assert all("CEQA" not in query.text and "planning commission" not in query.text for query in queries)


def test_candidate_buyer_planner_creates_identity_aware_platform_queries() -> None:
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery",
        "task_type": "candidate_buyer_discovery",
        "entity": {"name": "candidate search", "metadata": {"topic": "Coding agent governance"}},
        "data_needed": ["recent public pain statements"],
        "provider_policy": {
            "allowed_providers": ["aisa_reddit", "github", "hacker_news", "stack_exchange", "crawler"],
        },
    })

    queries = QueryPlanner().plan(task, task.data_needed)

    assert any("site:reddit.com" in query.text for query in queries)
    assert any("site:github.com/issues" in query.text for query in queries)
    assert any("site:news.ycombinator.com" in query.text for query in queries)
    assert any("site:stackoverflow.com" in query.text for query in queries)
    settings = Settings(
        workspace=Path("."),
        provider_allowlist=["aisa_reddit", "github", "hacker_news", "stack_exchange", "crawler"],
    )
    assert ProviderRouter(settings).select_providers(task) == [
        "aisa_reddit", "github", "hacker_news", "stack_exchange", "crawler",
    ]
