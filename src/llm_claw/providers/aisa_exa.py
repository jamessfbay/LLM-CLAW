from __future__ import annotations

from urllib.parse import urldefrag, urlparse

from llm_claw.config import Settings
from llm_claw.models import AcquisitionTask, CandidateSource, PlannedQuery, ProviderTrace
from llm_claw.providers.aisa_client import AIsaClient
from llm_claw.url_scope import publisher_document_host


class AIsaExaProvider:
    """Discover URLs through Exa; only the crawler can yield source text."""

    name = "aisa_exa"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = AIsaClient(settings)

    def discover(self, task: AcquisitionTask, query: PlannedQuery) -> tuple[list[CandidateSource], ProviderTrace]:
        if not self.settings.aisa_api_key:
            return [], ProviderTrace(provider=self.name, status="disabled", query=query.text, message="AISA_API_KEY is not configured")
        cap = min(task.source_policy.max_sources, 8)
        try:
            response = self.client.post("/apis/v1/exa/search", {
                "query": query.text,
                "numResults": cap,
                "contents": {"highlights": True},
                **({"includeDomains": query.include_domains} if query.include_domains else {}),
            })
            rows = response.get("results")
            if not isinstance(rows, list):
                raise ValueError("Exa response has no results list")
        except Exception as exc:
            return [], ProviderTrace(provider=self.name, status="error", query=query.text, message=f"Exa search failed: {type(exc).__name__}")
        candidates: list[CandidateSource] = []
        seen: set[str] = set()
        for row in rows[:cap]:
            if not isinstance(row, dict) or not isinstance(row.get("url"), str):
                continue
            try:
                url = urldefrag(row["url"].strip()).url
                parsed = urlparse(url)
                host = parsed.hostname
                if parsed.scheme != "https" or not host or parsed.username or parsed.password or parsed.port not in {None, 443}:
                    continue
            except ValueError:
                continue
            if query.include_domains and not any(publisher_document_host(host, domain) for domain in query.include_domains):
                continue
            key = url.rstrip("/")
            if key in seen:
                continue
            seen.add(key)
            highlights = row.get("highlights")
            snippet = " ".join(item for item in highlights[:2] if isinstance(item, str)) if isinstance(highlights, list) else ""
            candidates.append(CandidateSource(
                query_id=query.id, provider=self.name, title=str(row.get("title") or url)[:300], url=url,
                snippet=snippet[:500], publisher=host, confidence=0.7, is_official=False,
                analysis_note="Discovered via AIsa Exa. Search highlights are routing hints, not evidence.",
            ))
        return candidates, ProviderTrace(provider=self.name, query=query.text, candidate_count=len(candidates),
                                         message=f"Exa returned {len(candidates)} public candidate URL(s).")
