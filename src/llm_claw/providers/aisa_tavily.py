from __future__ import annotations

import re
from urllib.parse import urlparse

from llm_claw.config import Settings
from llm_claw.models import AcquisitionTask, CandidateSource, PlannedQuery, ProviderTrace
from llm_claw.providers.aisa_client import AIsaClient
from llm_claw.publisher_artifacts import publisher_artifact_kind
from llm_claw.url_scope import publisher_document_host


class AIsaTavilyProvider:
    name = "aisa_tavily"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = AIsaClient(settings)

    def discover(self, task: AcquisitionTask, query: PlannedQuery) -> tuple[list[CandidateSource], ProviderTrace]:
        if not self.settings.aisa_api_key:
            return [], ProviderTrace(provider=self.name, status="disabled", query=query.text, message="AISA_API_KEY is not configured")
        try:
            artifact_probe = query.data_need in task.source_policy.primary_document_queries and publisher_artifact_kind(query.data_need)
            issuer_probe = (query.data_need in task.source_policy.primary_document_queries and bool(re.search(
                r"\b(?:official procedures|terms and conditions)\b", query.data_need, re.I,
            )))
            request = {
                "query": query.text,
                "search_depth": "advanced" if artifact_probe else "basic",
                # Increase the shortlist for the marked issuer query only.
                # The engine does not increase its original-page fetch budget.
                "max_results": min(task.source_policy.max_sources, 8 if query.include_domains or issuer_probe or artifact_probe else 5),
                "topic": "general",
                "include_answer": False,
                "include_raw_content": False,
            }
            freshness = query.freshness if (query.include_domains or query.data_need in task.source_policy.primary_document_queries) else task.freshness
            if freshness != "any":
                request["time_range"] = "month" if freshness == "recent" else "week"
            if query.include_domains:
                request["include_domains"] = query.include_domains
            response = self.client.post("/apis/v1/tavily/search", request)
            rows = response.get("results")
            if not isinstance(rows, list):
                raise ValueError("Tavily response has no results list")
        except Exception as exc:
            return [], ProviderTrace(provider=self.name, status="error", query=query.text, message=f"Tavily search failed: {type(exc).__name__}")
        candidates: list[CandidateSource] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            url = str(row.get("url") or "").strip()
            parsed = urlparse(url)
            if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
                continue
            if query.include_domains and not any(publisher_document_host(parsed.hostname, host) for host in query.include_domains):
                continue
            candidates.append(CandidateSource(
                query_id=query.id, provider=self.name, title=str(row.get("title") or url)[:300], url=url,
                snippet=str(row.get("content") or "")[:500], publisher=parsed.hostname,
                confidence=0.7, is_official=False,
                analysis_note="Discovered via AIsa Tavily; original URL must be fetched before evidence use.",
            ))
        return candidates, ProviderTrace(provider=self.name, query=query.text, candidate_count=len(candidates), message=f"Tavily returned {len(candidates)} candidate(s)")
