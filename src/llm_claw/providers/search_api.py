from __future__ import annotations

import hashlib
import json
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, ProxyHandler, build_opener

from llm_claw.config import Settings
from llm_claw.models import AcquisitionTask, CandidateSource, PlannedQuery, ProviderTrace


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class SearchAPIProvider:
    name = "search_api"

    def __init__(self, settings: Settings) -> None:
        self.key = settings.search_api_key

    def available(self) -> bool:
        return bool(self.key)

    def _request(self, query: str) -> Request:
        return Request("https://www.searchapi.io/api/v1/search?" + urlencode({"engine":"google","q":query}),
                       headers={"Authorization": f"Bearer {self.key}"})

    def discover(self, task: AcquisitionTask, query: PlannedQuery) -> tuple[list[CandidateSource], ProviderTrace]:
        if not self.available():
            return [], ProviderTrace(
                provider=self.name,
                status="disabled",
                query=query.text,
                message="Search credential missing.",
            )
        try:
            request = self._request(query.text)
            with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=15) as response:
                raw = response.read(4_000_001)
                if len(raw) > 4_000_000:
                    raise ValueError("oversized response")
                rows = json.loads(raw)["results" if self.name == "perplexity" else "organic_results"]
            if not isinstance(rows, list):
                raise ValueError("invalid results")
            found = {}
            for row in rows:
                link = row.get("url" if self.name == "perplexity" else "link")
                if not isinstance(link, str):
                    continue
                u = urlsplit(link)
                if u.scheme == "https" and u.hostname and u.username is None and u.password is None:
                    found[link] = CandidateSource(provider=self.name, query_id=query.id, url=link,
                                                  title=str(row.get("title") or link)[:300])
                if len(found) == 10:
                    break
            return list(found.values()), ProviderTrace(
                provider=self.name, query=query.text, candidate_count=len(found),
                receipt={"request_sha256": hashlib.sha256(request.data or request.full_url.encode()).hexdigest(),
                         "response_sha256": hashlib.sha256(raw).hexdigest()},
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return [], ProviderTrace(provider=self.name, status="error", query=query.text, message="Search request failed or invalid response.")


class PerplexitySearchProvider(SearchAPIProvider):
    name = "perplexity"

    def __init__(self, settings: Settings) -> None:
        self.key = settings.perplexity_api_key

    def _request(self, query: str) -> Request:
        return Request("https://api.perplexity.ai/search",
                       data=json.dumps({"query": query, "max_results": 10}).encode(),
                       headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
