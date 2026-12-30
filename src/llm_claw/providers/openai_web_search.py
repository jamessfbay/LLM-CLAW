from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from llm_claw.config import Settings
from llm_claw.models import AcquisitionTask, CandidateSource, PlannedQuery, ProviderTrace


class OpenAIWebSearchProvider:
    name = "openai_web_search"
    prompt_version = "source-discovery/2"
    document_prompt_version = "source-original-document/1"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def available(self) -> bool:
        return bool(self.settings.openai_api_key)

    def discover(self, task: AcquisitionTask, query: PlannedQuery) -> tuple[list[CandidateSource], ProviderTrace]:
        if not self.settings.openai_api_key:
            return [], ProviderTrace(
                provider=self.name,
                status="disabled",
                query=query.text,
                message="OPENAI_API_KEY is not configured; provider skipped.",
            )

        primary_document = _is_primary_document_query(task, query)
        prompt = _build_prompt(task, query)
        try:
            payload = self._responses_request(prompt, require_search=True) if primary_document else self._responses_request(prompt)
        except Exception as exc:
            return [], ProviderTrace(
                provider=self.name,
                status="error",
                query=query.text,
                message=f"OpenAI web search failed: {type(exc).__name__}: {exc}",
            )

        candidates = _parse_candidates(payload, task, query)
        return candidates, ProviderTrace(
            provider=self.name,
            status="ok",
            query=query.text,
            candidate_count=len(candidates),
            message=f"OpenAI web search returned {len(candidates)} candidate source(s).",
            model=self.settings.openai_model,
            prompt_version=(self.document_prompt_version if primary_document else
                            "source-discussion/1" if query.text in task.source_policy.discussion_queries else self.prompt_version),
            usage=_usage(payload.get("usage")),
            receipt=ProviderTrace.model_receipt(payload),
        )

    def _responses_request(self, prompt: str, *, require_search: bool = False) -> dict[str, Any]:
        body = {
            "model": self.settings.openai_model,
            "tools": [{"type": "web_search"}],
            "tool_choice": "auto",
            "input": prompt,
            "max_output_tokens": 2048,
        }
        if require_search:
            body.update(tool_choice="required", include=["web_search_call.action.sources"])
        request = Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.settings.openai_api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urlopen(request, timeout=45) as response:
            return json.loads(response.read().decode("utf-8"))


def _is_primary_document_query(task: AcquisitionTask, query: PlannedQuery) -> bool:
    return query.text in task.source_policy.primary_document_queries or query.data_need in task.source_policy.primary_document_queries


def _build_prompt(task: AcquisitionTask, query: PlannedQuery) -> str:
    entity = task.entity.display_name
    address = task.entity.address or ""
    city = task.entity.city or ""
    needs = ", ".join(task.data_needed)
    topic = task.entity.metadata.get("topic")
    topic_guidance = (
        f"Topical scope: {topic}. Every returned page must contain direct evidence about this scope. "
        "Reject generic AI, software, hiring, or market pages that only match secondary query words.\n"
        if isinstance(topic, str) and topic.strip()
        else ""
    )
    if query.text in task.source_policy.discussion_queries:
        return (
            "Search the public web for original operator discussions for the current query only. "
            "Prefer specific reports that say what someone actually tried or used and what happened. "
            "A workaround or a case where the existing tool worked is useful; general advice, vendor manuals, "
            "product comparisons and commentary about what others might do are not requested for this query. "
            "Use the original thread or issue URL. Include a short passage that shows why the discussion matches "
            "only if you can see it. Otherwise leave the snippet empty. Do not invent a source or a quote. "
            "These are candidate links; another process will fetch the original content. "
            'Return only JSON: [{"title":"...", "url":"https://...", "snippet":"...", "publisher":"...", "is_official":false}].\n'
            f"Current query: {query.text}\n"
        )
    if _is_primary_document_query(task, query):
        return (
            "Use web search for this single documentation query. Identify products or institutions that actually serve this use case. "
            "Open their own documentation and find the exact original page that explains the requested action, its inputs, "
            "its output, a limit, or an operating rule. Search a discovered publisher's help center or product manual when the initial result is a homepage. "
            "For an operating policy use the operator's own terms or instructions. For software look for an article showing how an existing product does the job, "
            "including what it does not do. Avoid blogs, roundups, directories, root help pages and unsupported URLs. "
            "An adjacent product can be a fallback only if the same workflow is expressly documented; describe the narrower scope honestly. "
            "Return the exact URLs seen in the search tool with the visible title and a short exact passage when available. "
            "If nothing useful is found, return an empty JSON array. These are candidate pages, not evidence of adoption or demand. "
            'JSON shape: [{"title":"...", "url":"https://...", "snippet":"...", "publisher":"...", "is_official":true}].\n'
            f"Market scope: {topic or entity}\nCurrent query: {query.text}\n"
        )
    source_guidance = (
        "Search the public web for direct evidence. Preserve community discussions, technical issues, public job postings, "
        "company pages, independent reporting, official documents, and counter-evidence. Never invent a URL or contact detail."
        if task.domain != "real_estate"
        else "Prefer city/government pages, CEQA records, official PDFs, planning agendas, staff reports, and permit records."
    )
    return (
        "Find authoritative source URLs for a source-linked data acquisition agent.\n"
        "Return only official or high-quality candidate source pages, not a final answer.\n"
        f"{source_guidance}\n"
        f"{topic_guidance}"
        "Return JSON only with this shape: "
        '[{"title":"...", "url":"https://...", "snippet":"...", "publisher":"...", "is_official":true}].\n'
        f"Entity: {entity}\n"
        f"Address: {address}\n"
        f"City: {city}\n"
        f"Data needed: {needs}\n"
        f"Current query: {query.text}\n"
    )


def _parse_candidates(payload: dict[str, Any], task: AcquisitionTask, query: PlannedQuery) -> list[CandidateSource]:
    text = _extract_output_text(payload)
    rows = _parse_json_rows(text)
    primary = _is_primary_document_query(task, query)
    urls_from_sources = _web_search_receipts(payload) if primary else _extract_urls(payload)
    reported = {key for url in urls_from_sources if (key := _receipt_key(url))} if primary else set()

    candidates: list[CandidateSource] = []
    for row in rows:
        url = str(row.get("url") or "").strip()
        if not url.startswith(("http://", "https://")) or (primary and _receipt_key(url) not in reported):
            continue
        candidates.append(
            CandidateSource(
                query_id=query.id,
                provider="openai_web_search",
                title=str(row.get("title") or url),
                url=url,
                snippet=str(row.get("snippet") or ""),
                publisher=str(row.get("publisher") or "") or None,
                source_type="candidate",
                confidence=0.78 if row.get("is_official", True) else 0.55,
                is_official=bool(row.get("is_official", True)),
                metadata={"web_search_url_verified": True} if primary else {},
                analysis_note="Discovered by OpenAI web search; must be fetched by crawler before becoming evidence.",
            )
        )

    known = {candidate.url for candidate in candidates}
    for url in urls_from_sources if not primary else []:
        if url not in known and _looks_relevant(url, task):
            candidates.append(
                CandidateSource(
                    query_id=query.id,
                    provider="openai_web_search",
                    title=url,
                    url=url,
                    snippet="URL returned in OpenAI web search sources.",
                    source_type="candidate",
                    confidence=0.62,
                    is_official=_looks_official(url),
                    analysis_note="Discovered in OpenAI web search sources; must be fetched by crawler before becoming evidence.",
                )
            )
            known.add(url)
    return candidates[:5]


def _receipt_key(url: str) -> str:
    # Path case and parameters can distinguish pages; fragments cannot.
    try:
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
                or parsed.port not in {None, 443} or len(url) > 2048):
            return ""
    except ValueError:
        return ""
    return parsed._replace(path=parsed.path.rstrip("/"), fragment="").geturl()


def _web_search_receipts(payload: dict[str, Any]) -> list[str]:
    receipts: list[str] = []
    for item in payload.get("output", []):
        if not isinstance(item, dict):
            continue
        if item.get("type") == "web_search_call" and item.get("status") == "completed":
            action = item.get("action")
            if isinstance(action, dict):
                receipts.extend(_extract_urls(action.get("sources", [])))
        elif item.get("type") == "message":
            for content in item.get("content", []):
                if not isinstance(content, dict):
                    continue
                receipts.extend(_extract_urls([note for note in content.get("annotations", []) if isinstance(note, dict)
                                                and note.get("type") == "url_citation"]))
    return list(dict.fromkeys(receipts))


def _extract_output_text(payload: dict[str, Any]) -> str:
    if isinstance(payload.get("output_text"), str):
        return payload["output_text"]
    chunks: list[str] = []
    for item in payload.get("output", []):
        for content in item.get("content", []) if isinstance(item, dict) else []:
            text = content.get("text") if isinstance(content, dict) else None
            if isinstance(text, str):
                chunks.append(text)
    return "\n".join(chunks)


def _parse_json_rows(text: str) -> list[dict[str, Any]]:
    if not text:
        return []
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.MULTILINE).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\[[\s\S]*\]", cleaned)
        if not match:
            return []
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []
    return [item for item in parsed if isinstance(item, dict)] if isinstance(parsed, list) else []


def _extract_urls(value: Any) -> list[str]:
    urls: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "url" and isinstance(item, str) and item.startswith(("http://", "https://")):
                urls.append(item)
            else:
                urls.extend(_extract_urls(item))
    elif isinstance(value, list):
        for item in value:
            urls.extend(_extract_urls(item))
    return list(dict.fromkeys(urls))


def _looks_official(url: str) -> bool:
    return any(domain in url.lower() for domain in [".gov", "paloalto.gov", "ceqanet"])


def _looks_relevant(url: str, task: AcquisitionTask) -> bool:
    lower = url.lower()
    terms = [task.entity.city or "", task.entity.address or "", task.entity.display_name]
    tokens = [token.lower().replace(" ", "-") for token in terms if token]
    return _looks_official(url) or any(token and token.split(",")[0] in lower for token in tokens)


def _usage(value: Any) -> dict[str, int] | None:
    if not isinstance(value, dict):
        return None
    result = {
        "input_tokens": int(value.get("input_tokens") or 0),
        "output_tokens": int(value.get("output_tokens") or 0),
        "total_tokens": int(value.get("total_tokens") or 0),
    }
    return result if any(result.values()) else None
