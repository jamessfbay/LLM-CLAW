from __future__ import annotations

import re
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import parse_qsl, unquote, urldefrag, urlparse

from llm_claw import native
from llm_claw.config import Settings
from llm_claw.models import (
    AcquisitionTask,
    CandidateSource,
    EvidenceItem,
    EvidencePack,
    PlannedQuery,
    ProviderName,
    ProviderTrace,
    RawSource,
    SourceFetchDiagnostic,
)
from llm_claw.pipeline.extractors import ContentExtractor, EvidenceExtractor
from llm_claw.pipeline.normalizer import ConfidenceScorer, DataNormalizer
from llm_claw.pipeline.source_filter import SourceRelevanceFilter
from llm_claw.pipeline.source_fetcher import (SourceFetcher, documentation_priority, is_comparison_list,
                                             linked_document_candidates, linked_publisher_artifacts)
from llm_claw.planning import DataNeedPlanner, QueryPlanner
from llm_claw.providers.factory import build_provider
from llm_claw.providers.gemini import GeminiProvider
from llm_claw.providers.aisa_enrichment import AIsaReranker, AIsaSimilarweb
from llm_claw.providers.router import ProviderRouter
from llm_claw.providers.circuit_breaker import ProviderCircuitBreaker
from llm_claw.publisher_artifacts import (
    hourly_cancellation_passages, is_publisher_artifact, publisher_artifact_kind, publisher_artifact_passage,
    transcript_delivery_price_passages,
)
from llm_claw.url_scope import DOCUMENT_HOST, document_topic_word, publisher_document_host


class DataAcquisitionEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.data_need_planner = DataNeedPlanner()
        self.query_planner = QueryPlanner()
        self.router = ProviderRouter(settings)
        self.fetcher = SourceFetcher(settings)
        self.source_filter = SourceRelevanceFilter()
        self.content_extractor = ContentExtractor()
        self.evidence_extractor = EvidenceExtractor()
        self.normalizer = DataNormalizer()
        self.scorer = ConfidenceScorer()
        self.youtube_analyzer = GeminiProvider(settings)
        self.aisa_reranker = AIsaReranker(settings)
        self.aisa_similarweb = AIsaSimilarweb(settings)
        self.circuits = ProviderCircuitBreaker(
            settings.workspace,
            settings.provider_failure_threshold,
            settings.provider_circuit_cooldown_seconds,
        )

    def run(self, task: AcquisitionTask) -> EvidencePack:
        if any(s.provider == "mock" or s.url.lower().startswith("mock:") or s.metadata.get("mock") for s in task.seed_sources):
            raise ValueError("mock_seed_forbidden")
        data_needs = self.data_need_planner.plan(task)
        queries = self.query_planner.plan(task, data_needs)
        requested_providers = self.router.select_providers(task)
        selected = [provider for provider in requested_providers if not self.circuits.is_open(provider)]
        scholar_query = PlannedQuery(
            text=f"{task.entity.metadata.get('topic') or task.question or task.entity.display_name} empirical evidence limitations",
            data_need="academic evidence",
            freshness=task.freshness,
        )

        reopen = _reopen_document_candidates(task) if "crawler" in selected else []
        seeds = [*task.seed_sources, *reopen]
        candidates: list[CandidateSource] = seeds[:]
        traces: list[ProviderTrace] = [
            ProviderTrace(provider=provider, status="disabled", message="Provider circuit is open after repeated failures.")
            for provider in requested_providers if provider not in selected
        ]
        planned_providers = {lane.provider for lane in task.provider_policy.source_plan}
        traces.extend(
            ProviderTrace(
                provider=provider,
                status="disabled",
                message="Planned provider is not enabled by the runtime allowlist or provider configuration.",
            )
            for provider in planned_providers
            if provider not in requested_providers
        )
        discover_jobs = []
        for provider_name in selected:
            if provider_name in {"crawler", "claude"}:
                continue
            if provider_name == "openai_web_search" and "aisa_exa" in selected:
                # A planned alternate index replaces the corroboration slot.
                # If disabled or its circuit is open, the original lane remains.
                continue
            provider_queries = [scholar_query] if provider_name == "aisa_scholar" else _provider_queries(
                provider_name, queries, task, self.settings,
            )
            for query in provider_queries:
                discover_jobs.append((provider_name, query))
        if discover_jobs:
            discovered: dict[tuple[ProviderName, str], list[CandidateSource]] = {}
            with ThreadPoolExecutor(max_workers=max(1, self.settings.provider_max_workers)) as executor:
                futures = {
                    executor.submit(_timed_discover, build_provider(provider_name, self.settings), task, query): (
                        provider_name,
                        query,
                    )
                    for provider_name, query in discover_jobs
                }
                for future in as_completed(futures):
                    provider_name, query = futures[future]
                    try:
                        found, trace = future.result()
                        if task.provider_policy.source_plan:
                            discovered[provider_name, query.id] = found
                        else:
                            candidates.extend(found)
                        traces.append(trace)
                        if trace.status == "error":
                            self.circuits.record_failure(provider_name)
                        else:
                            self.circuits.record_success(provider_name)
                    except Exception as exc:
                        self.circuits.record_failure(provider_name)
                        traces.append(
                            ProviderTrace(
                                provider=provider_name,
                                status="error",
                                query=query.text,
                                message=f"Provider discovery failed: {type(exc).__name__}",
                            )
                        )

            for provider_name, query in discover_jobs:
                candidates.extend(discovered.get((provider_name, query.id), ()))
        # Keep per-query provenance until the original-document lane has had a
        # chance to select. The same URL may appear first in a less relevant lane.
        document_queries = task.source_policy.primary_document_queries
        primary_documents = _prioritize_primary_documents(candidates, queries, task) if document_queries else []
        candidates = _dedupe_candidates([*seeds, *primary_documents, *candidates] if primary_documents else candidates)
        reopen_ids = {item.id for item in reopen}
        candidates = [item for item in candidates if item.id in reopen_ids or self.source_filter.is_relevant_candidate(task, item)]
        if (
            len(candidates) > task.source_policy.max_sources
            and self.settings.aisa_api_key
            and self.settings.aisa_rerank_max_candidates > 0
            and "aisa_jina_rerank" in task.provider_policy.allowed_providers
            and self.settings.provider_enabled("aisa_jina_rerank")
        ):
            ranked, trace = self.aisa_reranker.rank(
                str(task.entity.metadata.get("topic") or task.question or task.entity.display_name),
                candidates[: self.settings.aisa_rerank_max_candidates],
            )
            candidates = ranked + candidates[self.settings.aisa_rerank_max_candidates :]
            traces.append(trace)
        ranked_candidates = candidates
        discussion_candidates = _prioritize_discussions(ranked_candidates, queries, task)
        discussion_replacement: list[CandidateSource] = []
        document_replacement: list[CandidateSource] = []
        candidates = (
            _select_planned_sources(candidates, seeds, task.source_policy.max_sources, discussion_candidates,
                                    primary_documents)
            if task.provider_policy.source_plan else candidates[: task.source_policy.max_sources]
        )
        youtube_candidates = [candidate for candidate in candidates if _is_youtube_candidate(candidate)]
        raw_sources: list[RawSource] = []
        fetch_diagnostics: list[SourceFetchDiagnostic] = []
        if task.source_policy.require_raw_source_fetch or self.settings.require_raw_source_fetch:
            fetch_candidates = [candidate for candidate in candidates if not _is_youtube_candidate(candidate)]
            fetch_start = time.perf_counter()
            if hasattr(self.fetcher, "fetch_with_diagnostics"):
                providers = set(task.provider_policy.allowed_providers)
                if task.source_policy.linked_document_budget and "crawler" in providers and "crawler" in selected:
                    reserve = min(task.source_policy.linked_document_budget, task.source_policy.max_sources // 3)
                    initial_limit = max(0, task.source_policy.max_sources - reserve - len(youtube_candidates))
                    seed_ids = {candidate.id for candidate in seeds}
                    initial_limit = max(initial_limit, sum(candidate.id in seed_ids for candidate in fetch_candidates))
                    initial, remaining = fetch_candidates[:initial_limit], fetch_candidates[initial_limit:]
                    raw_sources, fetch_diagnostics = self.fetcher.fetch_with_diagnostics(
                        initial, allowed_providers=providers, follow_sec_filings=False,
                    )
                    remaining_slots = task.source_policy.max_sources - len(initial) - len(youtube_candidates)
                    known = {item.url.rstrip("/").casefold() for item in initial}
                    initial_discussion_ids = {item.id for item in discussion_candidates} & {item.id for item in initial}
                    if remaining_slots > 0 and initial_discussion_ids:
                        fetched_ids = {source.candidate_id for source in raw_sources}
                        if not _prioritize_discussions([item for item in initial if item.id in fetched_ids], queries, task):
                            discussion_replacement = _prioritize_discussions(
                                [item for item in ranked_candidates if item.url.rstrip("/").casefold() not in known], queries, task,
                            )[:1]
                    replacement_urls = {item.url.rstrip("/").casefold() for item in discussion_replacement}
                    known.update(replacement_urls)
                    document_slots = min(remaining_slots - len(discussion_replacement), reserve)
                    artifact_links = linked_publisher_artifacts(raw_sources, known, min(1, document_slots), document_queries)
                    linked = [*artifact_links, *linked_document_candidates(
                        raw_sources, known | {item.url.rstrip("/").casefold() for item in artifact_links}, document_slots - len(artifact_links),
                        subject_terms=[_document_subject_terms(query) for query in document_queries],
                    )]
                    confirmed_link = next((item for item in linked[len(artifact_links):]
                                           if item.metadata.get("indexed_publisher_document")), None)
                    protected = [*artifact_links, *([confirmed_link] if confirmed_link else [])]
                    if document_slots > len(protected):
                        document_replacement = _replacement_primary_document(
                            task, queries, ranked_candidates, primary_documents, initial, raw_sources,
                            known | {item.url.rstrip("/").casefold() for item in linked},
                        )
                    protected.extend(document_replacement)
                    linked = [*protected, *(item for item in linked if item not in protected)][:document_slots]
                    if task.source_policy.search_publisher_documents and "aisa_tavily" in selected and document_slots > 0:
                        eligible_sources = self.source_filter.filter_sources(task, raw_sources)
                        pending_rule = _missing_publisher_rule(task, eligible_sources)
                        # Preserve explicit document links and valid replacements.
                        # A generic index must not displace a second publisher for
                        # a missing rule when there are two slots left.
                        retained_links = protected if pending_rule else linked[:max(len(protected), document_slots - 1)]
                        publisher_docs, trace = _search_publisher_documents(
                            task, self.settings, eligible_sources,
                            known, retained_links, int(document_slots > len(retained_links)),
                            pending_rule=pending_rule, rule_slots=document_slots - len(retained_links),
                        )
                        if trace:
                            traces.append(trace)
                        if publisher_docs:
                            supplied = {_candidate_key(item) for item in [*retained_links, *publisher_docs]}
                            linked = [*retained_links, *publisher_docs, *(item for item in linked
                                      if _candidate_key(item) not in supplied)][:document_slots]
                    linked_urls = {item.url.rstrip("/").casefold() for item in linked}
                    backfill = [item for item in remaining if item.url.rstrip("/").casefold() not in linked_urls | replacement_urls]
                    final = [*discussion_replacement, *linked, *backfill][:remaining_slots]
                    candidates = [*initial, *final, *youtube_candidates]
                    if final:
                        more, more_diagnostics = self.fetcher.fetch_with_diagnostics(
                            final, allowed_providers=providers, follow_sec_filings=False,
                        )
                        raw_sources.extend(more)
                        fetch_diagnostics.extend(more_diagnostics)
                else:
                    raw_sources, fetch_diagnostics = self.fetcher.fetch_with_diagnostics(fetch_candidates, allowed_providers=providers)
            else:
                raw_sources = self.fetcher.fetch(fetch_candidates)
            traces.append(
                ProviderTrace(
                    provider="crawler",
                    candidate_count=len(raw_sources),
                    message=f"Fetched {len(raw_sources)} raw sources; {len(fetch_diagnostics)} fetch attempt(s) recorded.",
                    duration_ms=_duration_ms(fetch_start),
                )
            )
        if (self.settings.network_access and "gemini" in self.settings.provider_allowlist
                and "gemini" in task.provider_policy.allowed_providers):
            youtube_sources, youtube_candidate_traces = self._fetch_youtube_candidates_with_gemini(task, youtube_candidates)
            raw_sources.extend(youtube_sources)
            traces.extend(youtube_candidate_traces)
            raw_sources, youtube_traces = self._analyze_youtube_sources(task, raw_sources)
            traces.extend(youtube_traces)
        elif youtube_candidates:
            traces.append(ProviderTrace(provider="gemini", status="disabled", message="Video analysis not permitted."))

        artifact_queries = {item.id: publisher_artifact_kind(item.data_need) for item in queries
                            if item.data_need in document_queries and publisher_artifact_kind(item.data_need)}
        # Preserve all of a selected original's few contiguous passages when a
        # downstream consumer compacts evidence by source. Late link fetches
        # must not be last in every compaction round.
        artifact_ids = {item.id for item in candidates if item.metadata.get("publisher_artifact_referral") or item.metadata.get("original_rule_lookup")
                        or (item.query_id in artifact_queries and is_publisher_artifact(
                            artifact_queries[item.query_id], item.url, item.title, item.snippet))}
        if artifact_ids:
            raw_sources.sort(key=lambda source: source.candidate_id not in artifact_ids)
        extracted_sources = self.content_extractor.extract_text(task, raw_sources)
        claims = self.evidence_extractor.extract_claims(task, extracted_sources)
        source_by_id = {source.id: source for source in extracted_sources}
        offsets = {}
        if native.mode() != "python":
            by_source = defaultdict(list)
            for item in claims:
                if item.source_id in source_by_id:
                    by_source[item.source_id].append(item)
            for source_id, items in by_source.items():
                positions = native.quote_offsets(source_by_id[source_id].text, [c.evidence_text for c in items])
                offsets.update((id(c), pos) for c, pos in zip(items, positions, strict=True))
        evidence: list[EvidenceItem] = []
        for claim in claims:
            source = source_by_id.get(claim.source_id)
            if not source:
                continue
            quote_start = offsets[id(claim)] if offsets else source.text.find(claim.evidence_text)
            quote_end = quote_start + len(claim.evidence_text) if quote_start >= 0 else None
            evidence.append(
                EvidenceItem(
                    claim=claim.text,
                    source_title=source.source_title,
                    source_url=source.source_url,
                    publisher=source.publisher,
                    source_type=source.source_type,
                    evidence_text=claim.evidence_text,
                    retrieved_at=source.retrieved_at,
                    confidence=self.scorer.score(claim.confidence, source.source_type, False),
                    verified_by=_source_providers(source),
                    source_id=source.id,
                    claim_id=claim.id,
                    raw_content_hash=source.content_hash,
                    quote_start=quote_start if quote_start >= 0 else None,
                    quote_end=quote_end,
                    quote_match="exact" if quote_start >= 0 else "unbound",
                    observed_at=source.retrieved_at,
                )
            )

        structured = self.normalizer.normalize(task, claims)
        structured.update(execution_mode="simulation" if self.settings.simulation else "observation",
                          verification_method="exact_quote", confidence_calibrated=False, production_eligible=False)
        if reopen:
            preferred = [item for item in raw_sources if item.candidate_id in reopen_ids]
            structured["reopened_document_selection"] = {
                "requested": len(reopen_ids),
                "attempted": sum(item.candidate_id in reopen_ids for item in fetch_diagnostics),
                "fetched": len(preferred),
                "with_excerpts": len({item.source_id for item in evidence} & {item.id for item in preferred}),
            }
        if task.source_policy.discussion_fetch_budget:
            preferred_ids = {item.id for item in [*discussion_candidates, *discussion_replacement]}
            discussion_raw = [source for source in raw_sources if source.candidate_id in preferred_ids]
            structured["discussion_selection"] = {
                "prioritized": len(discussion_candidates),
                "replacement": len(discussion_replacement),
                "attempted": sum(item.candidate_id in preferred_ids for item in fetch_diagnostics),
                "fetched": len(discussion_raw),
                "with_excerpts": len({item.source_id for item in evidence} & {source.id for source in discussion_raw}),
            }
        if document_queries:
            initial_document_ids = {item.id for item in primary_documents}
            looked_up = [item for item in candidates if item.metadata.get("original_rule_lookup")]
            preferred_ids = initial_document_ids | {item.id for item in [*document_replacement, *looked_up]}
            preferred_sources = [item for item in raw_sources if item.candidate_id in preferred_ids]
            structured["primary_document_selection"] = {
                "prioritized": len(initial_document_ids),
                "replacement": len(document_replacement),
                "attempted": sum(item.candidate_id in preferred_ids for item in fetch_diagnostics),
                "fetched": len(preferred_sources),
                "with_excerpts": len({item.source_id for item in evidence} & {item.id for item in preferred_sources}),
            }
            # The provider returning a link, budgeting the link and getting
            # an exact quote are three different checks. Keep the bounded
            # public URL trace to diagnose selection without model prose.
            verified_documents = [item for item in _dedupe_candidates(
                [item for items in discovered.values() for item in items if item.metadata.get("web_search_url_verified")],
            ) if item.url.startswith("https://")] if discover_jobs else []
            structured["primary_document_provenance"] = {
                "tool_urls": [item.url for item in verified_documents[:10]],
                "prioritized_urls": [item.url for item in primary_documents],
                "replacement_urls": [item.url for item in document_replacement],
                "original_rule_lookup_urls": [item.url for item in looked_up],
            }
            structured["original_document_attempts"] = _original_document_attempts(
                [*primary_documents, *document_replacement, *looked_up], queries, document_queries,
                raw_sources, evidence, fetch_diagnostics,
            )
        if (
            task.task_type == "commercial_deep_research"
            and self.settings.aisa_api_key
            and self.settings.aisa_similarweb_max_domains > 0
            and "aisa_similarweb" in task.provider_policy.allowed_providers
            and self.settings.provider_enabled("aisa_similarweb")
        ):
            domains = task.entity.metadata.get("competitor_domains")
            if isinstance(domains, list):
                snapshots, market_traces = self.aisa_similarweb.traffic(
                    [domain for domain in domains if isinstance(domain, str)],
                    self.settings.aisa_similarweb_max_domains,
                )
                if snapshots:
                    structured["market_metrics"] = snapshots
                traces.extend(market_traces)
        missing = _missing_data(task, evidence, raw_sources, fetch_diagnostics)
        return EvidencePack(
            request_id=task.id,
            entity=task.entity.model_dump(mode="json"),
            summary=_summary(task, evidence, missing),
            structured_data=structured,
            evidence=evidence,
            missing_data=missing,
            recommended_next_actions=_next_actions(task, missing),
            provider_trace=traces,
            candidate_sources=candidates,
            raw_sources=raw_sources,
            source_fetch_diagnostics=fetch_diagnostics,
            verification_notes=[],
        )

    def _fetch_youtube_candidates_with_gemini(
        self, task: AcquisitionTask, candidates: list[CandidateSource]
    ) -> tuple[list[RawSource], list[ProviderTrace]]:
        sources: list[RawSource] = []
        traces: list[ProviderTrace] = []
        for candidate in candidates:
            start = time.perf_counter()
            analyzed, trace = self.youtube_analyzer.analyze_youtube_candidate(task, candidate)
            trace.duration_ms = _duration_ms(start)
            traces.append(trace)
            if analyzed and _has_useful_youtube_analysis(analyzed.text):
                sources.append(analyzed)
        return sources, traces

    def _analyze_youtube_sources(
        self, task: AcquisitionTask, sources: list[RawSource]
    ) -> tuple[list[RawSource], list[ProviderTrace]]:
        analyzed_sources: list[RawSource] = []
        traces: list[ProviderTrace] = []
        for source in sources:
            if source.source_type != "youtube":
                analyzed_sources.append(source)
                continue
            if source.metadata.get("analysis_provider") == "gemini":
                analyzed_sources.append(source)
                continue
            start = time.perf_counter()
            analyzed, trace = self.youtube_analyzer.analyze_youtube_source(task, source)
            trace.duration_ms = _duration_ms(start)
            traces.append(trace)
            if analyzed and _has_useful_youtube_analysis(analyzed.text):
                analyzed_sources.append(analyzed)
        return analyzed_sources, traces


def _timed_discover(provider, task: AcquisitionTask, query) -> tuple[list[CandidateSource], ProviderTrace]:
    start = time.perf_counter()
    found, trace = provider.discover(task, query)
    trace.duration_ms = _duration_ms(start)
    return found, trace


def _provider_queries(
    provider: ProviderName,
    queries: list[PlannedQuery],
    task: AcquisitionTask,
    settings: Settings,
) -> list[PlannedQuery]:
    text = lambda query: query.text.lower()
    if provider == "aisa_reddit":
        limit = _source_lane_limit(task, provider, settings.aisa_reddit_max_queries)
        return [query for query in queries if "site:reddit.com" in text(query)][:limit]
    if provider == "aisa_twitter":
        limit = _source_lane_limit(task, provider, settings.aisa_twitter_max_queries)
        return [query for query in queries if "site:x.com" in text(query)][:limit]
    if provider == "aisa_apollo_people":
        return [
            query for query in queries if "site:linkedin.com/in" in text(query)
        ][: settings.aisa_apollo_people_max_queries]
    if provider == "github":
        limit = _source_lane_limit(task, provider, settings.github_max_queries)
        return [query for query in queries if "site:github.com" in text(query)][:limit]
    if provider == "hacker_news":
        limit = _source_lane_limit(task, provider, settings.hacker_news_max_queries)
        return [query for query in queries if "site:news.ycombinator.com" in text(query)][:limit]
    if provider == "stack_exchange":
        return [query for query in queries if "site:stackoverflow.com" in text(query) or "site:stackexchange.com" in text(query)][: settings.stack_exchange_max_queries]
    if provider == "aisa_tavily":
        generic = [query for query in queries if not text(query).startswith("site:")]
        fallback = queries if not generic else generic
        limit = _source_lane_limit(task, provider, settings.aisa_tavily_max_queries)
        return fallback[:limit]
    if provider == "aisa_exa":
        primary = task.source_policy.primary_document_queries
        marked = [query for query in queries if query.data_need in primary and not text(query).startswith("site:")]
        marked.sort(key=lambda query: primary.index(query.data_need), reverse=True)
        return marked[:_source_lane_limit(task, provider, 1)]
    if task.task_type in {"candidate_buyer_discovery", "commercial_discovery_research"} and provider in {
        "openai_web_search", "gemini", "search_api",
    }:
        limit = _source_lane_limit(task, provider, 2)
        generic = [query for query in queries if not text(query).startswith("site:")]
        if task.source_policy.linked_document_budget:
            marked = set(task.source_policy.discussion_queries)
            requested = task.source_policy.primary_document_queries
            # Two probes can be complementary wordings for one feature.
            # With three or more independently marked jobs, keep the lead
            # job in the corroboration budget even when the provider caps at two.
            primary = requested if len(requested) > 2 else list(reversed(requested))
            generic.sort(key=lambda query: (
                next((index for index, target in enumerate(primary) if target in (query.text, query.data_need)), len(primary)),
                "filetype:pdf" not in text(query),
                query.text not in marked and query.data_need not in marked,
            ))
        return generic[:limit]
    return queries


def _source_lane_limit(task: AcquisitionTask, provider: ProviderName, configured_limit: int) -> int:
    lane = next((item for item in task.provider_policy.source_plan if item.provider == provider), None)
    return min(configured_limit, lane.query_limit) if lane is not None else configured_limit


def _duration_ms(start: float) -> int:
    return max(0, round((time.perf_counter() - start) * 1000))


_NON_PUBLISHER_HOSTS = {
    "amazon.com", "apps.apple.com", "facebook.com", "github.com", "linkedin.com", "medium.com",
    "play.google.com", "reddit.com", "tiktok.com", "x.com", "youtube.com",
}


def _publisher_hosts(sources: list[RawSource], existing: list[CandidateSource], topic: str) -> dict[str, str]:
    used = {(urlparse(item.url).hostname or "").removeprefix("www.") for item in existing}
    topic_terms = _document_subject_terms(topic)
    ranked = []
    for source in sources:
        parsed = urlparse(source.source_url)
        host = (parsed.hostname or "").removeprefix("www.")
        if (parsed.scheme != "https" or "." not in host or not re.fullmatch(r"[a-z0-9.-]+", host)
                or any(publisher_document_host(item, host) for item in used) or DOCUMENT_HOST.match(host)
                or any(host == bad or host.endswith(f".{bad}") for bad in _NON_PUBLISHER_HOSTS)
                or source.source_type not in {"webpage", "official_html"} or source.metadata.get("mock")
                or is_comparison_list(source.source_url, source.source_title)
                or re.search(r"/(?:blogs?|comparison|directories|news|case-studies)(?:/|$)", parsed.path, re.I)):
            continue
        title_terms = _document_subject_terms(f"{source.source_title} {parsed.path}")
        if len(topic_terms & title_terms) >= min(2, len(topic_terms)) and topic_terms:
            ranked.append((len(topic_terms & title_terms), host, source.source_url))
    result = {}
    for _score, host, url in sorted(ranked, key=lambda item: -item[0]):
        result.setdefault(host, url)
        if len(result) == 2:
            break
    return result


def _document_subject_terms(value: str) -> set[str]:
    generic = {"best", "software", "help", "official", "filetype", "documentation", "document", "features", "comparison",
               "product", "user", "manual", "guide", "center", "plan", "plans"}
    return {document_topic_word(word) for word in re.findall(r"\b[a-z]{4,}\b", value.casefold()) if word not in generic}


def _concrete_publisher_document(url: str) -> bool:
    parsed = urlparse(url)
    parts = parsed.path.strip("/").split("/")
    # Prefer a specific help article. A resource index or overview can be
    # relevant to the subject without documenting the requested operation.
    return bool((DOCUMENT_HOST.match(parsed.hostname or "") or re.search(
        r"/(?:docs?|documentation|help|support|kb|manuals?)/", parsed.path, re.I,
    )) and len(parts) >= 2 and parts[-1].casefold() not in {
        "help", "overview", "index", "getting-started", "articles", "resources",
    })


def _search_publisher_documents(
    task: AcquisitionTask, settings: Settings, sources: list[RawSource], known: set[str],
    linked: list[CandidateSource], slots: int, *, pending_rule: str | None = None, rule_slots: int = 1,
) -> tuple[list[CandidateSource], ProviderTrace | None]:
    marked = task.source_policy.primary_document_queries
    if slots <= 0:
        return [], None
    # A rule search should not turn into a product help search, or restrict
    # itself to domains that have already failed to provide the rule.
    if pending_rule is None:
        pending_rule = _missing_publisher_rule(task, sources)
    if pending_rule:
        return _search_original_rule(task, settings, known, linked, pending_rule, min(2, rule_slots))
    general = [query for query in marked if publisher_artifact_kind(query) not in _RULE_BEARING_ARTIFACTS]
    if marked and not general:
        return [], None
    manual_query = next((query for query in general if re.search(r"\b(?:help|documentation|manual|guide)\b", query, re.I)), "") or next(
        (query for query in task.data_needed if "filetype:pdf" in query), "",
    ) or next(iter(general), "")
    if not manual_query:
        return [], None
    parent_urls = _publisher_hosts(sources, linked, manual_query)
    if not parent_urls:
        return [], None
    query_text = re.sub(r"(?:^|\s)(?:site:|filetype:|-)[^\s]+", " ", manual_query).strip()
    query_text = re.sub(r"\b(?:software|documentation|product|official|guide|user manual|help(?: center)?|features?|comparison)\b", " ", query_text, flags=re.I)
    tokens = query_text.split()
    if len(tokens) > 8:
        # The publisher vocabulary may differ from the proposed solution.
        # Keep the lead workflow words and trim downstream assumptions.
        filler = {"small", "local", "independent", "workflow", "user", "limitations", "review", "requirements"}
        tokens = [term for term in tokens if term.casefold() not in filler][:8]
    query_text = " ".join(tokens) + " help center instructions"
    query = PlannedQuery(text=query_text[:140], data_need=manual_query, freshness="any", include_domains=list(parent_urls))
    try:
        results, trace = _timed_discover(build_provider("aisa_tavily", settings), task, query)
    except Exception as exc:
        return [], ProviderTrace(
            provider="aisa_tavily", status="error", query=query.text,
            message=f"Publisher documentation search failed: {type(exc).__name__}.",
        )
    candidates = []
    seen = {urldefrag(url).url.rstrip("/").casefold() for url in known | {item.url for item in linked}}
    terms = _document_subject_terms(query_text)
    def relevance(item: CandidateSource) -> int:
        return len(terms & _document_subject_terms(f"{item.title} {urlparse(item.url).path} {item.snippet}"))

    def quality(item: CandidateSource) -> tuple[bool, bool, int, int]:
        specific = _concrete_publisher_document(item.url)
        return specific, bool(DOCUMENT_HOST.match(urlparse(item.url).hostname or "")), relevance(item), documentation_priority(item.url, item.title)

    for item in sorted(results, key=quality, reverse=True):
        path = urlparse(item.url).path
        if not documentation_priority(item.url, item.title) or re.search(r"\b(?:comparison|blogs?)\b", path, re.I):
            continue
        url = urldefrag(item.url).url
        key = url.rstrip("/").casefold()
        host = (urlparse(url).hostname or "").removeprefix("www.")
        publisher = next((parent for parent in parent_urls if publisher_document_host(host, parent)), None)
        if key in seen or not publisher or relevance(item) < min(2, len(terms)):
            continue
        seen.add(key)
        candidates.append(item.model_copy(update={"url": url,
                                                  "metadata": {**item.metadata, "documentation_parent_url": parent_urls[publisher]}}))
        if len(candidates) == slots:
            break
    trace.message = f"Publisher documentation search on {', '.join(parent_urls)}. Retained {len(candidates)} candidate(s). {trace.message or ''}".strip()
    return candidates, trace


def _missing_publisher_rule(task: AcquisitionTask, sources: list[RawSource]) -> str:
    rules = {need: kind for need in task.source_policy.primary_document_queries
             if (kind := publisher_artifact_kind(need)) in _RULE_BEARING_ARTIFACTS}
    excerpts: dict[str, list[str]] = {}
    for need, kind in rules.items():
        for source in sources:
            if source.metadata.get("mock") or not is_publisher_artifact(kind, source.source_url, source.source_title, source.text[:3600]):
                continue
            if source.id not in excerpts:
                excerpts[source.id] = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]
            if _has_claimed_publisher_rule(kind, excerpts[source.id], need, source.source_title):
                break
        else:
            return need
    return ""


def _search_original_rule(
    task: AcquisitionTask, settings: Settings, known: set[str], linked: list[CandidateSource], need: str, slots: int,
) -> tuple[list[CandidateSource], ProviderTrace]:
    # One disjoint wording on the same typed need; no supplied domain, new
    # fetch allocation, or use of a search snippet as extracted evidence.
    text = " ".join(need.split())
    variant = {
        "kitchen_use_intake": "shared commercial kitchen membership application proof of insurance before booking requirements -template -blog",
    }.get(publisher_artifact_kind(need), f"{text[:180]} official policy -template -blog")
    if publisher_artifact_kind(need) == "facility_hourly_cancellation":
        specialty = re.split(r"\bhourly studio rates cancellation policy\b|\b(?:studio )?rates cancellation fees?\b",
                             text, maxsplit=1, flags=re.I)[0].strip()
        variant = f'{specialty} "cancellation" "studio hour" rates -template -blog'
    elif publisher_artifact_kind(need) == "delivery_count_remedy":
        topic_prefix = re.split(r"\bpickup\b|\bdelivery\b", text, maxsplit=1, flags=re.I)[0].strip()
        variant = f'{topic_prefix} "pickup" "shortages" "we will" service terms -template -blog'
    query = PlannedQuery(text=variant, data_need=need, freshness="any")
    try:
        results, trace = _timed_discover(build_provider("aisa_tavily", settings), task, query)
    except Exception as exc:
        return [], ProviderTrace(provider="aisa_tavily", status="error", query=query.text,
                                 message=f"Original rule lookup failed: {type(exc).__name__}.")
    seen = {urldefrag(url).url.rstrip("/").casefold() for url in known | {item.url for item in linked}}
    shortlist = [item for item in results if urldefrag(item.url).url.rstrip("/").casefold() not in seen]
    chosen = _prioritize_primary_documents(shortlist, [query], task, max_selections=slots)
    chosen = [item.model_copy(update={"metadata": {**item.metadata, "original_rule_lookup": True,
                                                   "original_rule_need": need}}) for item in chosen]
    trace.message = f"Original rule lookup. Retained {len(chosen)} candidate(s). {trace.message or ''}".strip()
    return chosen, trace


def _dedupe_candidates(candidates: list[CandidateSource]) -> list[CandidateSource]:
    seen: set[str] = set()
    result: list[CandidateSource] = []
    for candidate in candidates:
        key = _candidate_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        result.append(candidate)
    return result


def _reopen_document_candidates(task: AcquisitionTask) -> list[CandidateSource]:
    """Re-fetch known originals as part of the same public-source cap, never as trusted content."""
    limit = task.source_policy.max_sources // 4
    candidates = []
    for url in task.source_policy.reopen_document_urls[: min(2, limit)]:
        try:
            parts = urlparse(url)
            host = (parts.hostname or "").casefold()
            valid = (parts.scheme == "https" and "." in host and parts.port in {None, 443}
                     and not (parts.username or parts.password or parts.query or parts.fragment)
                     and bool(parts.path.strip("/")) and not re.search(r"[\x00-\x20\x7f\\]", url)
                     and len(url) <= 1_600)
        except ValueError:
            valid = False
        if valid:
            candidates.append(CandidateSource(provider="crawler", url=url, title=url, is_official=False,
                                              confidence=0.6, analysis_note="Reopen a previously acquired public document.",
                                              metadata={"reopen_document": True}))
    return candidates


def _select_planned_sources(
    ranked: list[CandidateSource], seeds: list[CandidateSource], limit: int,
    discussion_candidates: list[CandidateSource] | None = None,
    primary_documents: list[CandidateSource] | None = None,
) -> list[CandidateSource]:
    """Spend the raw-fetch budget across providers and queries, not response order."""
    seed_ids = {candidate.id for candidate in seeds}
    selected = [candidate for candidate in ranked if candidate.id in seed_ids][:limit]
    if primary_documents:
        eligible_ids = {item.id for item in ranked} - seed_ids
        selected.extend([item for item in primary_documents if item.id in eligible_ids][:max(0, limit - len(selected))])
    if discussion_candidates:
        used_ids = {item.id for item in selected}
        selected.extend([item for item in discussion_candidates if item.id not in used_ids][:max(0, limit - len(selected))])
    used = {item.id for item in selected}
    by_provider: dict[ProviderName, dict[str | None, deque[CandidateSource]]] = {}
    for candidate in ranked:
        if candidate.id not in used:
            by_provider.setdefault(candidate.provider, {}).setdefault(candidate.query_id, deque()).append(candidate)
    providers = deque(deque(queries.values()) for queries in by_provider.values())
    while providers and len(selected) < limit:
        queries = providers.popleft()
        query = queries.popleft()
        selected.append(query.popleft())
        if query:
            queries.append(query)
        if queries:
            providers.append(queries)
    return selected


_RULE_BEARING_ARTIFACTS = {
    "venue_access_terms", "shipment_claim_terms", "buyer_change_approval_terms", "municipal_permit_requirements",
    "repair_diagnostic_terms",
    "measured_range_flags", "rental_deposit_disposition",
    "service_prep_pricing", "garment_preservation_pricing", "production_proof_approval", "class_makeup_eligibility",
    "installation_site_release",
    "auction_pickup_payment", "kitchen_use_intake",
    "facility_access_conditions", "facility_reservation_conditions", "facility_use_window", "facility_cancellation_terms",
    "facility_insurance_intake", "facility_assisted_session", "facility_hourly_cancellation",
    "transcript_delivery_pricing",
    "fabrication_quote_intake",
    "equipment_service_materials",
    "group_seat_release_terms",
    "delivery_count_remedy",
}


def _has_decision_passage(kind: str, text: str, query: str) -> bool:
    if kind == "equipment_service_materials":
        return bool(publisher_artifact_passage(kind, text, query=query))
    if kind == "facility_assisted_session":
        return publisher_artifact_passage(kind, text, query=query) == "facility_assisted_session_clause"
    if kind == "facility_hourly_cancellation":
        return publisher_artifact_passage(kind, text, query=query) == "facility_hourly_cancellation_clause"
    if kind == "transcript_delivery_pricing":
        return publisher_artifact_passage(kind, text, query=query) == "transcript_rush_tier"
    if kind in {"installation_site_release", "auction_pickup_payment", "kitchen_use_intake", "production_proof_approval"}:
        return bool(publisher_artifact_passage(kind, text, query=query))
    return any(
        publisher_artifact_passage(kind, piece, query=query) not in {"", "shipment_contract_parties", "facility_hourly_scope"}
        for piece in re.split(r"(?<=[.!?])\s+|\n\s*\n|\s*\.\.\.\s*|…", text)
    )


def _has_claimed_publisher_rule(kind: str, excerpts: list[str], query: str, title: str) -> bool:
    if kind == "transcript_delivery_pricing":
        records = [transcript_delivery_price_passages(excerpt) for excerpt in excerpts]
        return any(standard for standard, _ in records) and any(rush for _, rush in records)
    if kind != "facility_hourly_cancellation":
        return any(_has_decision_passage(kind, excerpt, query) for excerpt in excerpts)
    # A notice window alone does not answer whether it governs an hourly
    # specialty booking. Keep the existing fallback slot available.
    rules, prices = hourly_cancellation_passages("\n\n".join(excerpts))
    if not rules or not prices:
        return False
    return _matches_hourly_specialty(query, " ".join([title, *excerpts]))


def _matches_hourly_specialty(query: str, context: str) -> bool:
    specialty = re.search(r"\b(?:voice[- ]?over|podcasts?|photography|rehearsal|dance|film)\b", query, re.I)
    if not specialty:
        return True
    subject = re.sub(r"[- ]", "", specialty[0].casefold()).removesuffix("s")
    context = re.sub(r"\bvoice[- ]over\b", "voiceover", context, flags=re.I)
    return bool(re.search(rf"\b{re.escape(subject)}s?\b", context, re.I) or (
        subject == "voiceover" and re.search(r"\bclient[- ]directed voicing\b", context, re.I)
    ))


def _hourly_cancellation_retrieval_tier(query: str, title: str, snippet: str) -> int:
    """Rank a cheap search hint; never treat it as the original policy."""
    if not _matches_hourly_specialty(query, f"{title} {snippet}"):
        return 0
    excerpt = " ".join(snippet.split())
    billing = bool(re.search(r"\b(?:hourly studio (?:charges|rates)|studio hourly (?:charge|rate)|"
                            r"(?:studio|room) (?:rates?|time)[^.]{0,65}\bper hour)\b|\bstudio \(per hour\)|"
                            r"[$£€]\s*[\d,.]+\s*/\s*(?:hr|hour)\b", excerpt, re.I))
    cutoff = bool(re.search(r"\b(?:cancel\w*|reschedul\w*|postpon\w*)\b[^.!?]{0,135}"
                            r"\b(?:notice|(?:less than|under|within|prior to|at least)\s+\d+|\d+\s*(?:hours?|hrs?|days?))\b",
                            excerpt, re.I))
    return 2 if billing and cutoff else 1


def _original_document_attempts(
    candidates: list[CandidateSource], queries: list[PlannedQuery], requested: list[str],
    raw_sources: list[RawSource], evidence: list[EvidenceItem], diagnostics: list[SourceFetchDiagnostic],
) -> list[dict]:
    needs = {item.id: item.data_need for item in queries if item.data_need in requested}
    fetched = {item.candidate_id: item for item in raw_sources}
    diagnostics_by_candidate = {item.candidate_id: item for item in diagnostics}
    excerpts: dict[str, list[str]] = {}
    for item in evidence:
        excerpts.setdefault(item.source_id, []).append(item.evidence_text)
    rows = []
    for candidate in {item.id: item for item in candidates}.values():
        need = candidate.metadata.get("original_rule_need") or needs.get(candidate.query_id, "")
        kind = publisher_artifact_kind(need) if isinstance(need, str) else ""
        if kind not in _RULE_BEARING_ARTIFACTS:
            continue
        source, diagnostic = fetched.get(candidate.id), diagnostics_by_candidate.get(candidate.id)
        retained = excerpts.get(source.id, []) if source else []
        if not source:
            state = "fetch_unavailable" if diagnostic else "not_attempted"
        elif not is_publisher_artifact(kind, source.source_url, source.source_title, source.text[:3600]):
            state = "publisher_document_not_confirmed"
        elif not retained:
            state = "no_retained_excerpt"
        elif _has_claimed_publisher_rule(kind, retained, need, source.source_title):
            state = "decision_clause_retained"
        else:
            state = "no_matching_clause"
        rows.append({
            "requested_url": candidate.url,
            "source_url": source.source_url if source else None,
            "artifact_type": kind,
            "state": state,
            "fetch_status": diagnostic.status if diagnostic else None,
            "drop_reason": diagnostic.drop_reason if diagnostic else None,
            "retained_excerpts": len(retained),
            "supplemental_lookup": bool(candidate.metadata.get("original_rule_lookup")),
        })
    return rows[:12]


def _prioritize_primary_documents(
    candidates: list[CandidateSource], queries: list[PlannedQuery], task: AcquisitionTask, *, max_selections: int | None = None,
) -> list[CandidateSource]:
    """Reserve at most a quarter of the budget for tightly matching public manuals or product pages."""
    requested = task.source_policy.primary_document_queries
    limit = min(len(requested) if max_selections is None else max_selections, task.source_policy.max_sources // 4)
    if not limit or not task.provider_policy.source_plan:
        return []
    scoped = {query.id: next(target for target in requested if target in (query.text, query.data_need))
              for query in queries if query.text in requested or query.data_need in requested}
    ranking = []
    stop = {"audio", "guide", "official", "time", "with", "user", "setup", "using", "configure", "settings",
            "software", "help", "center", "documentation", "manual", "features", "limitations", "exceptions"}

    def words(value: str) -> set[str]:
        return {word.removesuffix("s") if len(word) > 4 and not word.endswith("ss") else word
                for word in re.findall(r"[^\W_]{3,}", value.casefold()) if word not in stop}

    for item in candidates:
        if item.query_id not in scoped or item.provider not in {"aisa_tavily", "aisa_exa", "openai_web_search", "gemini", "search_api"}:
            continue
        if not SourceRelevanceFilter().is_relevant_candidate(task, item):
            continue
        try:
            parsed = urlparse(item.url)
            host = (parsed.hostname or "").removeprefix("www.")
            port = parsed.port
        except ValueError:
            continue
        path = unquote(parsed.path).casefold()
        if (parsed.scheme != "https" or not host or parsed.username or parsed.password or port not in {None, 443} or _is_youtube_candidate(item)
                or any(host == bare or host.endswith(f".{bare}") for bare in _NON_PUBLISHER_HOSTS)
                or is_comparison_list(item.url, item.title)
                or re.search(r"/(?:forums?|threads?|community|comments|discussion|blogs?|posts?|news|opinion|directories)(?:/|$)", path)
                or re.search(r"\b(?:sample|templates?)\b", f"{item.title} {path}", re.I)):
            continue
        subject = words(re.sub(r"(?:^|\s)(?:site:|filetype:)\S+", "", scoped[item.query_id]))
        title_hits = subject & words(f"{item.title} {parsed.path}")
        combined_hits = subject & words(f"{item.title} {parsed.path} {item.snippet}")
        explicit_setup = bool(re.search(r"\b(?:select|set up|pick|configure|install|choose|enable)\b", item.snippet, re.I))
        query = scoped[item.query_id]
        candidate_subject = f"{item.title} {path} {item.snippet}"
        artifact_kind = publisher_artifact_kind(query)
        artifact = bool(artifact_kind and is_publisher_artifact(artifact_kind, item.url, item.title, item.snippet))
        if artifact_kind and not artifact:
            # A buyer's guide can still be read in the ordinary web lane. It
            # must not take the original rate sheet or product feature slot.
            continue
        # Original FAQ/intake/terms pages can have a generic title; their
        # matching clause is a better retrieval signal than title keywords.
        # The actual page must still be fetched and independently extracted.
        promising_rule = artifact and artifact_kind in _RULE_BEARING_ARTIFACTS and _has_decision_passage(artifact_kind, item.snippet, query)
        if len(combined_hits) < min(3, len(subject)) or (not title_hits and not promising_rule):
            continue
        requested_returns = bool(re.search(r"\breturn\w*\b", query, re.I) and re.search(r"\b(?:credit\w*|refund\w*|rma)\b", query, re.I))
        requested_stock = bool(re.search(r"\b(?:stock|inventory)\b", query, re.I) and re.search(r"\b(?:parts?|components?|parts catalog)\b", query, re.I))
        requested_claim_exception = bool(re.search(r"\b(?:reject\w*|denied)\b", query, re.I) and re.search(r"\bclaims?\b", query, re.I))
        if requested_claim_exception and not (re.search(r"\bclaims?\b", candidate_subject, re.I) and re.search(
            r"\b(?:reject\w*|denied|denial|status definition\w*|claim list)\b", candidate_subject, re.I,
        )):
            continue
        if requested_stock and not re.search(r"\b(?:in stock|out of stock|inventory|stock availability|stock status|backorders?)\b", candidate_subject, re.I):
            continue
        if (re.search(r"(?:^|/)(?:terms-of-(?:use|service)|privacy-policy|legal-notice)(?:[./-]|$)", path)
                and not re.search(r"\b(?:terms of (?:use|service)|privacy policy|legal notice)\b", query, re.I)):
            continue
        if re.search(r"(?:^|/)(?:the-)?(?:best|top)[-/]", path) and not re.search(r"/(?:docs?|help|support|manuals?)/", path):
            continue
        doc_surface = bool(DOCUMENT_HOST.match(host) or re.search(r"/(?:help|support|docs?|manuals?|knowledge)/[^/]+", path))
        # Help systems can identify the article with a bounded query rather
        # than the path. Do not generalize this to arbitrary query strings.
        specific_article = doc_surface and _is_structured_help_article(path, parsed.query)
        hosted_article = bool(host == "intercom.help" and re.match(r"^/[a-z0-9-]+/[a-z-]+/articles/\d+(?:[-/]|$)", path))
        if not doc_surface and re.search(r"(?:^|/)how-to-(?:improve|boost|streamline|grow|reduce|increase|choose)(?:[-/]|$)", path):
            # Advice may be useful context, but not documentation of an
            # implemented feature in a named product.
            continue
        docs = (5 if specific_article else 3 if hosted_article else documentation_priority(item.url, item.title)
                or int(bool(re.search(r"/(?:help|support)/[^/]+/?$", path))))
        requested_rule = bool(re.search(
            r"\b(?:terms|polic(?:y|ies)|agreement|requirements|official procedures)\b", query, re.I,
        ))
        operator_rule = bool(re.search(r"\b(?:terms|polic(?:y|ies)|agreement|conditions|rates|requirements)\b", path))
        if requested_rule and not operator_rule:
            # The instrument is not always titled "policy"; issuers often
            # publish it as their procedures manual or under their service.
            operator_rule = bool(
                re.search(r"\b(?:procedures? manual|management manual|advertising rate card|billing policy|terms and conditions)\b",
                          candidate_subject.replace("-", " "), re.I)
                and re.search(r"\b(?:must|required|before|only|if|unless|eligible)\b", candidate_subject, re.I)
            )
        if (requested_rule and not operator_rule and re.search(r"\bofficial procedures\b", query, re.I)
                and re.search(r"\.(?:gov|gov\.[a-z]{2}|gc\.ca)\Z", host)):
            operator_rule = bool(
                re.search(r"\b(?:procedures?|manual|handbook|process|eligibility|instructions|requirements|approval)\b",
                          f"{item.title} {path}", re.I)
                and re.search(r"\b(?:must|required|before|only|if|unless|eligible)\b", candidate_subject, re.I)
            )
        returns_process = requested_returns and bool(re.search(r"(?:^|/)[^/]*(?:core-return|return-process|returns?-polic|parts?-returns?)[^/]*(?:/|$)", path))
        authority_document = bool(
            re.search(r"\b(?:official authority|authority guidance|regulator guidance)\b", query, re.I)
            and re.search(r"\.(?:gov|gov\.[a-z]{2}|gc\.ca)\Z", host)
            and title_hits - {"official", "authority", "guidance", "requirement", "agency", "filing"}
            and re.search(r"\b(?:must|required|requirements?|file|submit|license|certificate|inspection)\b", candidate_subject, re.I)
        )
        operator_rule = operator_rule or returns_process or authority_document
        documented_stock = requested_stock and bool(re.search(r"(?:^|/)(?:inventory|stock-check|local-stock|parts-availability)(?:[./-]|$)", path))
        documented_product = documented_stock or bool(re.search(r"/(?:products?|features?|integrations?|solutions?)/", path))
        # Match the kind of original this lane asked for before comparing
        # lexical scores. A glossary, unrelated blog or homepage may still
        # enter the ordinary ranked pool; it never fills these reserved slots.
        if not (docs or operator_rule or documented_product or artifact):
            continue
        if (re.search(r"/(?:services|diensten)/", path)
                and re.search(r"\b(?:custom software|software development|build your own|software laten maken)\b",
                              f"{item.title} {item.snippet}", re.I)):
            continue
        # Only a bounded routing signal: original extraction must independently
        # confirm the clause. Splitting prevents a parking rule in one sentence
        # from qualifying a generic mention of setup in another.
        original = (6 if promising_rule else 5 if artifact else 4 if authority_document else 3 if requested_rule and operator_rule or not requested_rule and docs
                    else 2 if docs or operator_rule else 1)
        if artifact_kind == "facility_hourly_cancellation":
            original += 2 * _hourly_cancellation_retrieval_tier(query, item.title, item.snippet)
        verified = bool(item.metadata.get("web_search_url_verified"))
        ranking.append((original, verified, len(combined_hits) * 4 + len(title_hits) + docs + (3 if explicit_setup else 0), host, item,
                        scoped[item.query_id]))
    chosen = []
    seen = set()
    selected_urls = set()
    unfilled = []
    ordered = sorted(ranking, key=lambda entry: entry[:3], reverse=True)
    # Independent requested document queries should each have a chance to
    # contribute a publisher. Two high-scoring pages for the first query
    # must not crowd out the differently scoped second query.
    for requested_query in requested:
        if len(chosen) >= limit:
            break
        match = next(((host, entry) for _, _, _, host, entry, query in ordered
                      if query == requested_query and host not in seen), None)
        if match:
            host, item = match
            chosen.append(item)
            seen.add(host)
            selected_urls.add(_candidate_key(item))
        else:
            unfilled.append(requested_query)
    if len(requested) > 2:
        # Two separate documented workflows can live in one publisher's
        # help center. Keep distinct pages when no independent page fills
        # that job's slot. They still share one publisher in downstream use.
        for requested_query in unfilled:
            if len(chosen) >= limit:
                break
            item = next((entry for _, _, _, _, entry, query in ordered
                         if query == requested_query and _candidate_key(entry) not in selected_urls), None)
            if item:
                chosen.append(item)
                selected_urls.add(_candidate_key(item))
                seen.add((urlparse(item.url).hostname or "").removeprefix("www."))
    for _original, _verified, _score, host, item, _query in ordered:
        if len(chosen) >= limit:
            break
        if host in seen or _candidate_key(item) in selected_urls:
            continue
        chosen.append(item)
        seen.add(host)
    return chosen


def _replacement_primary_document(
    task: AcquisitionTask, queries: list[PlannedQuery], ranked: list[CandidateSource], preferred: list[CandidateSource],
    attempted: list[CandidateSource], raw: list[RawSource], excluded_urls: set[str],
) -> list[CandidateSource]:
    typed = {query.id: (kind, query.data_need) for query in queries if query.data_need in task.source_policy.primary_document_queries
             and (kind := publisher_artifact_kind(query.data_need))}
    attempted_ids = {item.id for item in attempted}
    relevant = {item.candidate_id: item for item in raw if SourceRelevanceFilter().is_relevant_source(task, item)}

    def usable_original(item: CandidateSource) -> bool:
        if not (target := typed.get(item.query_id)) or not (source := relevant.get(item.id)):
            return False
        kind, need = target
        if not is_publisher_artifact(kind, source.source_url, source.source_title, source.text[:3600]):
            return False
        if kind not in _RULE_BEARING_ARTIFACTS:
            return True
        # Successfully fetching an issuer landing page is not the same as
        # retrieving the rule. Use only the same excerpts downstream receives.
        return _has_claimed_publisher_rule(kind, [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])],
                                           need, source.source_title)

    answered = {item.query_id for item in attempted if usable_original(item)}
    missed = {item.query_id for item in preferred if item.id in attempted_ids and item.query_id in typed
              and item.query_id not in answered}
    if not missed:
        return []
    # Do not restart the search or spend beyond the already reserved slot.
    # A related article obtained for an unrelated query cannot fill it.
    fetched_but_empty = {item.query_id for item in preferred if item.id in relevant and item.query_id in missed}
    alternatives = [item for item in ranked if item.query_id in missed and item.id not in attempted_ids
                    and item.url.rstrip("/").casefold() not in excluded_urls
                    and (item.query_id not in fetched_but_empty
                         or typed[item.query_id][0] not in _RULE_BEARING_ARTIFACTS
                         or _has_decision_passage(typed[item.query_id][0], item.snippet, typed[item.query_id][1]))]
    return _prioritize_primary_documents(alternatives, queries, task)[:1]


def _is_structured_help_article(path: str, query_string: str) -> bool:
    if not re.fullmatch(r"/s/articleview/?", path):
        return False
    try:
        params = parse_qsl(query_string, keep_blank_values=True, strict_parsing=True, max_num_fields=3)
    except ValueError:
        return False
    fields = dict(params)
    return (len(fields) == len(params) and fields.keys() <= {"id", "language", "type"}
            and bool(re.fullmatch(r"[A-Za-z0-9_.-]{5,100}\.htm", fields.get("id", "")))
            and bool(re.fullmatch(r"[A-Za-z_-]{0,12}", fields.get("language", "")))
            and bool(re.fullmatch(r"[0-9]{0,2}", fields.get("type", ""))))


def _prioritize_discussions(
    candidates: list[CandidateSource], queries: list[PlannedQuery], task: AcquisitionTask,
) -> list[CandidateSource]:
    policy = task.source_policy
    limit = min(policy.discussion_fetch_budget, policy.max_sources // 4)
    if not limit or not policy.discussion_queries or not task.provider_policy.source_plan:
        return []
    requested = set(policy.discussion_queries)
    scoped = {query.id: re.sub(r"^site:\S+\s+", "", query.text.split("operator discussion:", 1)[0])
              for query in queries if query.text in requested or query.data_need in requested}
    common = {"discussion", "example", "from", "live", "local", "monitoring", "operator", "problem", "real", "setup", "time", "with", "workflow"}

    def words(value: str) -> set[str]:
        return {word for word in re.findall(r"[^\W\d_]{4,}", value.casefold()) if word not in common}

    eligible = []
    for candidate in candidates:
        if not candidate.query_id or candidate.query_id not in scoped:
            continue
        try:
            parsed = urlparse(candidate.url)
            host = (parsed.hostname or "").removeprefix("www.").removeprefix("old.")
        except ValueError:
            continue
        if parsed.scheme not in {"http", "https"} or not host or not (
            re.search(r"/(?:threads?|discussions?|forums?|community|comments)/[^/]+", parsed.path, re.I)
            or host.startswith(("forums.", "discussions.", "community.")) and re.search(r"/(?:t|thread|topics?)/[^/]+", parsed.path, re.I)
            or host == "github.com" and re.fullmatch(r"/[^/]+/[^/]+/issues/\d+/?", parsed.path, re.I)
        ):
            continue
        subject = words(scoped[candidate.query_id])
        headline = words(f"{parsed.path} {candidate.title}")
        excerpt = words(candidate.snippet)
        if len(subject & (headline | excerpt)) < 2:
            continue
        # Raw fetching and excerpt checks are still mandatory. These search metadata
        # signals decide only which public threads get a slot in the fixed budget.
        reports_action = bool(re.search(r"\b(?:i|we)\s+(?:have |had |could |just )?(?:tried|used|use|spent|had|installed|switched|couldn't)\b",
                                        candidate.snippet, re.I))
        reports_result = bool(re.search(r"\b(?:gave up|not working|wasn't working|failed|missing|manual(?:ly)?|"
                                        r"had to|couldn't|worked|fixed|delay(?:ed)?|switched)\b", candidate.snippet, re.I))
        board = re.match(r"/r/([^/]+)/comments/", parsed.path.lower()) if host == "reddit.com" else None
        surface = f"{host}/{board[1]}" if board else host
        eligible.append((len(subject & headline) * 3 + len(subject & excerpt) + int(reports_action) * 3,
                         host, surface, candidate, reports_action and reports_result))
    picked, seen_hosts, seen_surfaces, seen_providers = [], set(), set(), set()
    while len(picked) < limit:
        remaining = [item for item in eligible if item[2] not in seen_surfaces]
        if not remaining:
            break
        _, host, surface, candidate, _ = max(remaining, key=lambda item: (
            item[4], item[1] not in seen_hosts, item[3].provider not in seen_providers, item[0],
        ))
        picked.append(candidate)
        seen_hosts.add(host)
        seen_surfaces.add(surface)
        seen_providers.add(candidate.provider)
    return picked


def _candidate_key(candidate: CandidateSource) -> str:
    match = re.search(r"ceqanet\.(?:lci|opr)\.ca\.gov/(?:project/)?(\d{10})(?:/\d+)?", candidate.url.lower())
    if match:
        return f"ceqanet:{match.group(1)}"
    return candidate.url.rstrip("/").lower()


def _is_youtube_candidate(candidate: CandidateSource) -> bool:
    host = urlparse(candidate.url).netloc.lower()
    return candidate.source_type == "youtube" or host in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}


def _has_useful_youtube_analysis(text: str) -> bool:
    normalized = " ".join(text.lower().split())
    if "youtube.com/watch?v=" in normalized:
        return True
    if "no project-relevant youtube content found" in normalized:
        return False
    if "no requested youtube content found" in normalized:
        return False
    if normalized in {"no concrete youtube video url found.", "no concrete youtube video url found"}:
        return False
    return True


def _source_providers(source: RawSource) -> list[ProviderName]:
    if source.metadata.get("mock"):
        return ["mock"]
    providers: list[ProviderName] = []
    source_provider = source.metadata.get("source_provider")
    if source_provider in {"aisa_twitter", "aisa_apollo_people"}:
        providers.append(source_provider)
    if source.raw_path:
        providers.append("crawler")
    if source.metadata.get("source_fetcher") == "gemini" or source.metadata.get("analysis_provider") == "gemini":
        providers.append("gemini")
    if not providers:
        providers.append("crawler")
    return list(dict.fromkeys(providers))


def _missing_data(
    task: AcquisitionTask,
    evidence: list[EvidenceItem],
    raw_sources: list[RawSource] | None = None,
    diagnostics: list[SourceFetchDiagnostic] | None = None,
) -> list[str]:
    missing: list[str] = []
    evidence_text = " ".join(item.claim.lower() for item in evidence)
    for need in task.data_needed:
        if not _need_is_covered(need, evidence_text):
            missing.append(f"No verified raw-source evidence found for {need}.")
    if not evidence:
        if raw_sources or any(item.raw_path for item in diagnostics or []):
            missing.append("Raw source was fetched but no usable source-linked evidence was extracted.")
        else:
            missing.append("No raw source could be fetched; inspect source fetch diagnostics.")
    return missing


def _need_is_covered(need: str, evidence_text: str) -> bool:
    lower_need = need.lower()
    if "cve" in lower_need and re.search(r"\bCVE-\d{4}-\d{4,}\b", evidence_text, re.I):
        return True
    if "date" in lower_need and (
        re.search(
            r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},\s+\d{4}\b",
            evidence_text,
            re.I,
        )
        or re.search(r"\b\d{4}-\d{2}-\d{2}\b", evidence_text)
    ):
        return True
    evidence_tokens = set(re.findall(r"[a-z0-9]+", evidence_text.lower()))
    terms = [term for term in re.findall(r"[a-z0-9]+", lower_need) if len(term) >= 3]
    return bool(terms) and any(_term_is_covered(term, evidence_tokens) for term in terms)


def _term_is_covered(term: str, tokens: set[str]) -> bool:
    if term in tokens:
        return True
    stem = term[:7] if len(term) >= 7 else term
    return len(stem) >= 5 and any(token.startswith(stem) for token in tokens)


def _next_actions(task: AcquisitionTask, missing: list[str]) -> list[str]:
    if not missing:
        return ["Review Evidence Pack before upserting to LLM-KG."]
    return [
        f"Acquire an additional authoritative source for {need}."
        for need in task.data_needed
    ]


def _summary(task: AcquisitionTask, evidence: list[EvidenceItem], missing: list[str]) -> str:
    entity = task.entity.display_name
    if evidence:
        return f"{entity} has {len(evidence)} source-linked evidence item(s); {len(missing)} data gap(s) remain."
    return f"{entity} has no verified raw-source evidence yet."
