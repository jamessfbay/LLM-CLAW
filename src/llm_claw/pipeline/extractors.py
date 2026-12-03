from __future__ import annotations

from datetime import datetime, timezone
import json
import re
from urllib.parse import urlsplit

from llm_claw.models import AcquisitionTask, ExtractedClaim, RawSource
from llm_claw.pipeline.source_filter import SourceRelevanceFilter
from llm_claw.publisher_artifacts import (
    assisted_rate_table_passages, equipment_service_document_scope, equipment_service_material_passage,
    hourly_cancellation_passages, installation_release_passage, is_publisher_artifact,
    publisher_artifact_kind, publisher_artifact_passage, transcript_delivery_price_passages, translated_text_review_passage,
)


class ContentExtractor:
    def __init__(self) -> None:
        self.relevance_filter = SourceRelevanceFilter()

    def extract_text(self, task: AcquisitionTask, sources: list[RawSource]) -> list[RawSource]:
        non_empty = [source for source in sources if source.text.strip()]
        return [source for source in non_empty if self.relevance_filter.is_relevant_source(task, source)
                or _reopened_passage(task, source)]


class EvidenceExtractor:
    def extract_claims(self, task: AcquisitionTask, sources: list[RawSource]) -> list[ExtractedClaim]:
        claims: list[ExtractedClaim] = []
        for source in sources:
            structured_claims = _structured_api_claims(task, source)
            if structured_claims:
                claims.extend(structured_claims)
                continue
            if task.task_type == "commercial_discovery_research" and not source.metadata.get("mock"):
                claims.extend(_commercial_source_claims(task, source))
                continue
            sentences = _sentences(source.text)
            if source.metadata.get("mock"):
                excluded_mock_text = {
                    _normalized_sentence(source.source_title),
                    _normalized_sentence(str(source.metadata.get("candidate_snippet", ""))),
                }
                sentences = [sentence for sentence in sentences if _normalized_sentence(sentence) not in excluded_mock_text]
            used_evidence: set[str] = set()
            for need in task.data_needed:
                evidence = _find_sentence(sentences, need, excluded=used_evidence)
                if not evidence:
                    evidence = _find_sentence(sentences, need)
                if not evidence:
                    continue
                used_evidence.add(_normalized_sentence(evidence))
                claims.append(
                    ExtractedClaim(
                        text=_claim_text(task, need, evidence),
                        subject=task.entity.display_name,
                        predicate=_predicate_for_need(need),
                        object=_object_for_need(need, evidence),
                        source_id=source.id,
                        evidence_text=evidence,
                        confidence=0.62,
                    )
                )
            claims.extend(_official_planning_page_claims(task, source, sentences))
            if source.source_type == "youtube":
                claims.extend(_youtube_city_development_claims(task, source, sentences))
        return claims


def _reopened_passage(task: AcquisitionTask, source: RawSource) -> str:
    if source.metadata.get("reopen_document") is not True or source.source_url not in task.source_policy.reopen_document_urls:
        return ""
    words = task.source_policy.reopen_document_quotes.get(source.source_url, "").split()
    if len(words) < 5:
        return ""
    pattern = r"(?<!\w)" + r"\s+".join(map(re.escape, words)) + r"(?!\w)"
    match = re.search(pattern, source.text[:120_000], re.I)
    return match.group() if match else ""


_SEARCH_HELPER_WORDS = {
    "across", "adoption", "already", "among", "alternative", "alternatives", "best", "buyer", "buyers",
    "case", "commercial", "community", "current", "evidence", "experience", "filetype", "firsthand", "for",
    "hiring", "independent", "limitation", "limitations", "market", "more", "operator", "operators", "official",
    "product", "public", "recent", "research", "results", "search", "site", "study", "that", "the", "their",
    "comparison", "feature", "features", "plan", "plans",
    "they", "this", "tool", "user", "users", "validate", "works", "workflow", "workaround", "with",
}
_COMMERCIAL_FIRSTHAND = re.compile(
    r"\b(?:i|we)\b.{0,75}\b(?:tried|used|use|tested|switched|spent|stopped|paid|configured|had to|have to|run|ran|kept)\b|"
    r"\b(?:i|we)(?: have|['’]ve) been (?:trying|using|running|monitoring|testing)\b|"
    r"(?:我们|我).{0,24}(?:试过|不得不|花了|手工|配置|付费)", re.I,
)
_DOCUMENTED_INTERFACES = (
    re.compile(r"\bvirtual (?:mic(?:rophone)?|audio device)\b", re.I),
    re.compile(r"\b(?:webhooks?|api endpoints?|callback urls?)\b", re.I),
    re.compile(r"\b(?:midi|musicxml|csv|xlsx)\b", re.I),
)
_SETUP_ACTION = re.compile(r"\b(?:choose|configure|connect|enable|import|pick|select|set|upload)\b", re.I)
_SETUP_RESULT = re.compile(
    r"\b(?:applies|creates?|delivers?|exports?|hears?|imports?|processes|returns?|routes?|sends?|triggers?|"
    r"works? (?:in|with|when))\b", re.I,
)
_DOCUMENTED_ACTION = re.compile(
    r"\b(?:automatically (?:sends?|generates?|records?|updates?|assigns?|applies|matches?|links?|tags?|flags?)|calculates?|"
    r"exports?|imports?|logs?|queues?|generates?|routes?|sends?|scheduled to|go(?:es)? out|"
    r"(?:is|are) (?:sent|created|recorded|queued|generated)|push(?:es)? to)\b", re.I,
)
_DOCUMENT_QUERY_WORDS = {"center", "documentation", "guide", "help", "manual", "software", "supports"}
_DOCUMENT_PAGE_PATH = re.compile(r"/(?:help|support|docs?|manuals?|guides?)/(?:.+/)?[^/]+/?$", re.I)
_DOCUMENT_STEP = re.compile(
    r"\b(?:click|choose|select|tick|check|open|save|mark|enter|scan|grant)\b[^.!?]{0,120}"
    r"\b(?:appears?|updates?|creates?|activates?|assigns?|generates?|grant(?:ed|s)?|credited|"
    r"will be owed|only appears?|only (?:works|applies)|can only)\b"
    r"|\b(?:is|are|will be)\s+(?:owed|credited|blocked|granted)\b", re.I,
)
_EXCEPTION_QUERY = re.compile(r"\b(?:missing|unmatched|duplicate|incorrect|exception|exceptions|mismatch|mismatched)\b", re.I)
_EXCEPTION_ACTION = re.compile(r"\b(?:flag\w*|mark\w* as incomplete|correct the assignment|reassign\w*|"
                              r"excluded from|not (?:appear in|be (?:included|exported))|cannot be exported)\b", re.I)
_MARKDOWN_IMAGE = r"!\[[^\]\n]*\]\([^\n()]*\)"
_SUPPLY_TIMING_QUERY = re.compile(r"\b(?:parts?|supplier|materials?)\b[^.\n]{0,36}\b(?:eta|arriv\w+|delivery date|lead time)\b", re.I)
_SUPPLY_TIMING_RECORD = re.compile(
    r"\b(?:eta|expected arrival date|delivery date|supplier arrival estimate)\b[^.\n]{0,65}\b(?:job card|work order|appointment|repair ticket)\b"
    r"|\b(?:job card|work order|appointment|repair ticket)\b[^.\n]{0,65}\b(?:eta|expected arrival date|delivery date|supplier arrival estimate)\b"
    r"|\b(?:book|schedule)\b[^.\n]{0,70}\b(?:part|parts) (?:arrives?|has arrived|have arrived)\b"
    r"|\b(?:when|after|once) (?:the )?(?:part|parts) arrives?\b[^.\n]{0,40}\b(?:book|schedule)\b", re.I,
)
_POLICY_QUERY = re.compile(r"\b(?:policy|policies|official procedures|terms and conditions|published (?:operating|ordering) rule|trade terms|wholesale (?:terms|ordering))\b", re.I)
_SITE_SCOPE_POLICY_QUERY = re.compile(r"\bservice terms site access scope changes\b", re.I)
_SITE_SCOPE_EXCEPTION = re.compile(
    r"\b(?:inaccessible|cannot (?:reasonably or safely )?be accessed|concealed conditions|unforeseen site conditions|"
    r"limited (?:site |safe )?access|scope changes? on[ -]site|access is restricted)\b", re.I,
)
_SITE_SCOPE_DISPOSITION = re.compile(
    r"\b(?:additional (?:charges?|costs?|work)|extra (?:charges?|work)|separate (?:estimate|quote)|"
    r"change orders?|return[ -]trip charge|requires? (?:customer )?approval)\b", re.I,
)
_DECISION_CONDITION = re.compile(r"\b(?:if|when|unless|until|depending on|based on|only (?:if|for)|subject to|minimum|limit\w*|"
                                 r"(?:before|prior to) (?:proceeding|scheduling|placing|order\w*|approv\w*|pay\w*)|"
                                 r"must (?:review|compare|match|verify)|once)\b", re.I)
_DECISION_ACTION = re.compile(r"\b(?:declin\w+|den(?:y|ied)|accept\w*|authori[sz]\w+|approv\w+|offer\w*|"
                              r"charg\w+|buy[ -]?list|incur\w*|bill\w*|order\w*|schedul\w*|refund\w*|"
                              r"reimburs\w*|provid\w* (?:an? |store )?credit|credits? (?:for [a-z -]{1,42} )?"
                              r"(?:is allowed|are allowed|allowable|issued)|make[ -]?good)\b", re.I)
_DECISION_STAKE = re.compile(r"\b(?:inventory|stock|condition|quantit\w*|credit|refund\w*|reimburs\w*|cash|price|cost|fees?|freight|labor|labour|"
                             r"parts?|estimate|approval|authorization|authorisation|payment)\b", re.I)
_ILLUSTRATIVE_RULE = re.compile(r"\b(?:for example|hypothetical|industry standard|typical example|sample policy|template)\b", re.I)
_ILLUSTRATIVE_SOURCE = re.compile(
    r"\bthis (?:guide|case study|walkthrough|article|scenario|example|demo)\b[^.!?]{0,70}"
    r"\b(?:uses?|follows?|features?|depicts?|models?|is based on)\b[^.!?]{0,50}"
    r"\b(?:fictional|hypothetical|synthetic|simulated|made[- ]up)\b"
    r"|\ball (?:names|figures|parameters|numbers|results)(?:[, ]+(?:and )?(?:names|figures|parameters|numbers|results))*"
    r"\s+are (?:illustrative|fictional|hypothetical|synthetic|simulated)\b",
    re.I,
)
_STATUS_NOTICE = re.compile(
    r"\b(?:notification e-?mail|e-?mail notifications?)\b[^.!?]{0,85}\b(?:is|are) sent\b[^.!?]{0,80}"
    r"\bexcept\s+for\s+(?:the following\s+)?(?:status(?:es)?|states?)\s*:\s*"
    r"(?P<states>(?:(?!\n[ \t]*\n)[^.!?]){8,210})", re.I,
)
_STATUS_APPLICABILITY = re.compile(
    r"^[ \t]*(?:[•*\-][ \t]*)?(?P<status>[A-Za-z][\w /]{2,65}?)\s*[-–—]\s*"
    r"\(\s*(?:not (?:currently )?(?:used|available|supported) in|only (?:used|available|supported) in)\s+[^.()]{2,70}\)",
    re.I | re.M,
)


def _decision_clause(excerpt: str) -> bool:
    # Preserve a source's condition and action together. Whether the publisher
    # is an operator and the rule is applicable is the consumer's decision.
    return any(_DECISION_CONDITION.search(part) and _DECISION_ACTION.search(part) and _DECISION_STAKE.search(part)
               and not _ILLUSTRATIVE_RULE.search(part)
               for part in re.split(r"(?<=[.!?])\s+|\n", excerpt))


def _commercial_terms(text: str) -> set[str]:
    # A provider hint is not a subject term. Keep CJK text searchable as well.
    clean = re.sub(r"(?:site|filetype):\S+", " ", text.lower())
    tokens = set(re.findall(r"[a-z0-9]{3,}", clean)) - _SEARCH_HELPER_WORDS
    for run in re.findall(r"[\u3400-\u9fff]{2,}", clean):
        tokens.update(run[index:index + 2] for index in range(len(run) - 1))
    return tokens


def _document_subject(text: str) -> set[str]:
    return _commercial_terms(re.sub(r"\bmake[- ]up\b", "makeup", text, flags=re.I)) - _DOCUMENT_QUERY_WORDS


def _scoped_document_terms(source: RawSource, task_subject: str) -> set[str]:
    try:
        path = urlsplit(source.source_url).path.rstrip("/")
    except ValueError:
        return set()
    if not _DOCUMENT_PAGE_PATH.search(path):
        return set()
    specific = _document_subject(path.rsplit("/", 1)[-1].replace("-", " "))
    search = _document_subject(task_subject)
    return {term for term in specific if _term_matches(term, search)} if len(specific) >= 2 else set()


def _paired_status_excerpts(text: str, source_url: str, need_text: str) -> list[str]:
    """Keep a notification exception and the referenced status's applicability together."""
    path = urlsplit(source_url).path
    if (not re.search(r"\b(?:status\w*|notif\w*|reject\w*|denied)\b", need_text, re.I)
            or re.search(r"/(?:blogs?|news|forums?|templates?|posts?|comments?)(?:[./_-]|$)", path, re.I)):
        return []
    # Match against a whitespace view while returning only verbatim spans;
    # PDFs commonly break status names across wrapped lines.
    limits = list(_STATUS_APPLICABILITY.finditer(text))
    for rule in _STATUS_NOTICE.finditer(text):
        states = " ".join(rule["states"].split())
        for limit in limits:
            label = " ".join(limit["status"].split())
            if re.search(rf"(?:^|,\s*|\band\s+){re.escape(label)}(?=\s*[,;]|\s+and\b|\s*$)", states, re.I):
                return [rule[0].strip(), limit[0].strip()]
    return []


def _wrapped_rental_page_clauses(text: str) -> list[str]:
    """Preserve a complete clause when layout splits it into separate words."""
    clauses = []
    for match in re.finditer(
        r"(?:^|(?<=[.!?\n·•]))[ \t]*[^.!?\r\n·•\[\]]{0,65}?\bdeposits?\b[^.!?·•\[\]]{5,320}[.!?]", text, re.I,
    ):
        original = match.group()
        if "\n" not in original:
            continue
        clause = " ".join(original.split())
        if publisher_artifact_passage("rental_deposit_disposition", clause):
            clauses.append(clause)
            if len(clauses) == 2:
                return clauses
    # A page separator added by the PDF reader is not part of the document.
    for marker in re.finditer(r"(?m)^\[Page \d+\]\s*", text):
        left = text[max(0, marker.start() - 350):marker.start()].rstrip()
        right = text[marker.end():marker.end() + 180]
        lead = re.search(r"[^.!?\n]{12,280}\b(?:to|and|or|of|for|the|a|an)$", left, re.I)
        tail = re.match(r"[a-z][^.!?\r\n]{2,120}[.!?]", right)
        if not lead or not tail:
            continue
        clause = f"{lead.group().lstrip(' •·')} {tail.group()}"
        if publisher_artifact_passage("rental_deposit_disposition", clause):
            clauses.append(clause)
            if len(clauses) == 2:
                break
    return clauses


def _commercial_source_claims(task: AcquisitionTask, source: RawSource) -> list[ExtractedClaim]:
    """Keep distinct, contiguous source passages, including actual use and failed workarounds."""
    if _ILLUSTRATIVE_SOURCE.search(source.text[:120_000]):
        # Don't send modeled business metrics as facts while omitting the
        # publisher's disclaimer. Keep only the disclaimer as context.
        disclosure = next((item.strip() for item in re.split(r"(?<=[.!?])\s+|\n\s*\n", source.text[:120_000])
                           if 15 <= len(item.strip()) <= 480 and _ILLUSTRATIVE_SOURCE.search(item)), "")
        return [ExtractedClaim(text=disclosure, source_id=source.id, evidence_text=disclosure, confidence=0.45)] if disclosure else []
    needs = [(need, _commercial_terms(need)) for need in task.data_needed]
    needs = [(need, terms) for need, terms in needs if terms]
    if not needs:
        return []
    topic_label = str(task.entity.metadata.get("topic") or task.entity.display_name)
    topic = _commercial_terms(topic_label)
    topic_subject = _commercial_terms(topic_label.split(" / ", 1)[0]) - {"repair", "repairs", "shop", "shops", "scheduling"}
    primary_terms = [
        specific for need in task.source_policy.primary_document_queries
        if (specific := _commercial_terms(need) - topic_subject - _DOCUMENT_QUERY_WORDS)
    ]
    exception_terms = [
        specific for need in task.source_policy.primary_document_queries if _EXCEPTION_QUERY.search(need)
        if (specific := _commercial_terms(need) - topic_subject - _DOCUMENT_QUERY_WORDS)
    ]
    if "bicycle" in topic_subject:
        topic_subject.update({"bike", "bikes"})
    if "bicycle" in topic:
        topic.update({"bike", "bikes"})
    need_text = " ".join(task.data_needed)
    page_subject = _scoped_document_terms(source, f"{topic_label} {need_text}")
    seeks_rule = bool(_POLICY_QUERY.search(need_text))
    site_scope_query = next((need for need in task.source_policy.primary_document_queries if _SITE_SCOPE_POLICY_QUERY.search(need)), "")
    site_scope_surface = bool(site_scope_query and re.search(
        r"/[^?]*(?:terms|conditions|service[-_/]policy|faq)", urlsplit(source.source_url).path, re.I,
    ))
    requested_interfaces = [pattern for pattern in _DOCUMENTED_INTERFACES if pattern.search(need_text)]
    seeks_supply_timing = bool(_SUPPLY_TIMING_QUERY.search(need_text))
    requested_output_formats = {
        fmt for _, terms in needs if "export" in terms or "download" in terms
        for fmt in terms & {"csv", "json", "midi", "musicxml", "pdf", "xlsx", "xml"}
    }
    text = source.text[:120_000]
    artifacts = [(kind, need) for need in task.source_policy.primary_document_queries
                 if (kind := publisher_artifact_kind(need)) and is_publisher_artifact(
                     kind, source.source_url, source.source_title, text[:3600])]
    artifact_kinds = {kind for kind, _ in artifacts}
    queries = task.source_policy.primary_document_queries
    if queries and all(publisher_artifact_kind(query) == "transcript_delivery_pricing" for query in queries):
        if "transcript_delivery_pricing" not in artifact_kinds:
            return []
        standard, rush = transcript_delivery_price_passages(text)
        need = queries[0]
        return [ExtractedClaim(
            text=_claim_text(task, need, passage), subject=source.source_title, predicate=_predicate_for_need(need),
            object=_object_for_need(need, passage), source_id=source.id, evidence_text=passage, confidence=0.62,
        ) for passage in [*rush[:2], *standard[:2]]]
    if queries and all(publisher_artifact_kind(query) == "facility_hourly_cancellation" for query in queries):
        if "facility_hourly_cancellation" not in artifact_kinds:
            return []
        # Generic sentence extraction drops table/heading scope. In this
        # purpose-built check a clipped package rule would be misleading.
        rules, prices = hourly_cancellation_passages(text)
        rule = sorted(rules, key=lambda item: (-len(topic_subject & _commercial_terms(item)), -len(item)))[:2]
        price = sorted(prices, key=lambda item: (-len(topic_subject & _commercial_terms(item)), len(item)))[:2]
        need = queries[0]
        return [ExtractedClaim(
            text=_claim_text(task, need, passage), subject=source.source_title, predicate=_predicate_for_need(need),
            object=_object_for_need(need, passage), source_id=source.id, evidence_text=passage, confidence=0.62,
        ) for passage in [*rule, *price]]
    municipal_preflight = any(kind == "municipal_permit_requirements" and
                              "when required exemptions" in query.casefold() for kind, query in artifacts)
    ranges = []
    start = 0
    for boundary in re.finditer(rf"(?<=[.!?。！？])\s+|\n+|{_MARKDOWN_IMAGE}|\Z", text):
        end = boundary.start()
        if text[start:end].strip():
            ranges.append((start, end))
        start = boundary.end()
    ranked = []
    documented = []
    procedures = []
    scope_rules = []
    artifact_passages = {}
    seen = set()
    for index, (start, end) in enumerate(ranges):
        columns = text[start:end].count("|")
        header = bool(columns and re.match(r"\s*\|?\s*(?:features?|capabilities|capability|plans?|free|basic)\s*\|",
                                          text[start:end], re.I))
        if index == 0 and columns == 1 and not header and end - start < 100 and not re.match(r"\s*\|", text[start:end]):
            # An HTML title of the form "Feature page | Publisher" is not a comparison row or a setup claim.
            continue
        if columns:
            # Do not separate a feature name from the corresponding plan values.
            # Adjacent rows are useful together but are still a single source.
            last = index
            for next_start, next_end in ranges[index + 1:index + 6]:
                if text[next_start:next_end].count("|") != columns or next_end - start > 900:
                    break
                if not re.fullmatch(r"[ \t\r\n]*", text[end:next_start]):
                    break
                end = next_end
                last += 1
            for note_start, note_end in ranges[last + 1:last + 3]:
                if note_end - start > 900 or not re.match(r"\s*(?:\*+\s|†\s|notes?:\s)", text[note_start:note_end], re.I):
                    break
                end = note_end
        ends = [end]
        if not columns:
            previous_end = end
            # One contract clause can wrap over several lines in a PDF.
            extra = 5 if set(artifact_kinds) & {"purchase_quality_requirements", "shipment_claim_terms", "buyer_change_approval_terms",
                                                "municipal_permit_requirements", "operator_project_case",
                                                "rental_deposit_disposition"} else 2
            for next_start, next_end in ranges[index + 1:index + 1 + extra]:
                # A blank line separates comments/sections. Never combine an
                # action from one participant with another participant's result.
                if (next_end - start > 900 or re.search(r"\n\s*\n", text[previous_end:next_start])
                        or re.search(_MARKDOWN_IMAGE, text[previous_end:next_start])):
                    break
                ends.append(next_end)
                previous_end = next_end
        for span_index, stop in enumerate(ends):
            excerpt = text[start:stop].strip()
            compact = _normalized_sentence(excerpt)
            artifact_passage = next((label for kind, query in artifacts
                                     if (label := publisher_artifact_passage(kind, excerpt, query=query))
                                     and not _ILLUSTRATIVE_RULE.search(excerpt)), "")
            if (municipal_preflight and not artifact_passage and
                    publisher_artifact_passage("municipal_permit_requirements", excerpt) == "municipal_permit_applicability"):
                continue
            if not columns and span_index > 2 and artifact_passage not in {
                "purchase_lot_traceability", "shipment_claim_arrival_notice", "shipment_claim_baseline", "buyer_written_change_approval",
                "municipal_completeness_gate", "municipal_correction_notice",
                "municipal_permit_applicability",
                "operator_recorded_case", "rental_deposit_rule",
            }:
                continue
            short_pricing = artifact_passage in {"pricing_scope", "facility_hourly_scope", "service_preparation_charge",
                                                 "garment_preservation_included", "garment_preservation_extra"}
            if not (16 if short_pricing else 32) <= len(excerpt) <= 900 or compact in seen or _is_boilerplate_sentence(excerpt):
                continue
            if re.fullmatch(r"[^.!?\n]{1,32}\s+\(https?://[^\s()]+\)", excerpt):
                # A bare navigation link is not a claim about the product.
                continue
            if re.fullmatch(r"\(?https?://[^\s]+\)?", excerpt):
                continue
            if re.fullmatch(r"[^.?!\n]{2,90}\s*[—–|]\s*[^.?!\n]{0,50}\b(?:help cent(?:er|re)|knowledge base)\b",
                            excerpt, re.I):
                continue
            if re.search(r"\b(?:privacy policy|cookie preferences|subscribe to our newsletter|skip to (?:main )?content)\b", compact):
                continue
            seen.add(compact)
            words = _commercial_terms(excerpt)
            hits = [(sum(_term_matches(term, words) for term in terms), need) for need, terms in needs]
            hits_count, need = max(hits, key=lambda item: item[0])
            topic_hits = sum(_term_matches(term, words) for term in topic)
            passage_terms = _document_subject(excerpt) if len(page_subject) >= 2 else set()
            procedure_hits = sum(_term_matches(term, passage_terms) for term in page_subject)
            procedure = (procedure_hits >= 2 and "?" not in excerpt and _DOCUMENT_STEP.search(excerpt)
                         and not _ILLUSTRATIVE_RULE.search(excerpt))
            site_scope_rule = (site_scope_surface and _SITE_SCOPE_EXCEPTION.search(excerpt)
                               and _SITE_SCOPE_DISPOSITION.search(excerpt)
                               and re.search(r"\b(?:if|when|where|which|may result|will result|due to)\b", excerpt, re.I)
                               and not _ILLUSTRATIVE_RULE.search(excerpt))
            if not procedure and not site_scope_rule and not artifact_passage and hits_count < 2 and (not hits_count or not topic_hits):
                continue
            firsthand = _COMMERCIAL_FIRSTHAND.search(compact)
            friction = bool(re.search(
                r"\b(?:miss(?:es|ed|ing)?|wrong|failed|fails|slow|error|manual(?:ly)?|hours?|copy|redo|workaround|"
                r"could not|couldn't|doesn't support|does not support|not working|wasn't working|stuck|gave up|had to)\b|"
                r"(?:缺失|不准|报错|耗时|失败|手工)", compact,
            ))
            constructive = bool(columns or re.search(r"\b(?:supports?|exports?|imports?|works (?:well|for)|was able to|switched to)\b", compact))
            documented_limit = bool(re.search(
                r"\b(?:not available on|available only|requires? (?:a|an|the)|not supported|known limitations|"
                r"desktop only|mobile only|maximum of|not included)\b|仅支持|不支持|仅限", compact,
            )) and (topic_hits >= 1 or hits_count >= 3)
            export_row = bool(columns and any(
                _documents_format_export(row.lstrip(" |").split("|", 1)[0], requested_output_formats)
                for row in excerpt.splitlines() if "|" in row
            ))
            # Reserve a slot for a setup instruction that includes a result.
            # A heading or marketing copy usually mentions more query terms
            # than the original instructions. This is retrieval, not verification
            # that the named interface and all related capabilities are equivalent.
            setup_result = bool(requested_interfaces and _SETUP_ACTION.search(compact) and _SETUP_RESULT.search(compact)
                                and any(pattern.search(compact) for pattern in requested_interfaces))
            setup_result = setup_result or bool(seeks_supply_timing and _SUPPLY_TIMING_RECORD.search(compact))
            supply_context = bool(seeks_supply_timing and topic_hits >= 1 and re.search(
                r"\b(?:wait(?:s|ing)? (?:on|for)|held for|flag\w*[^.!?\n]{0,42}) (?:replacements? |replacement )?parts\b",
                compact,
            ))
            decision_rule = seeks_rule and _decision_clause(excerpt)
            rank = (min(6, hits_count) * 3 + min(4, topic_hits) * 2 + (5 if firsthand else 0) + (4 if friction else 0)
                    + (3 if constructive else 0) + (3 if header else 0) + (3 if documented_limit else 0) + (4 if export_row else 0))
            if supply_context and topic_subject & words:
                rank += 8
            candidate = (rank, bool(firsthand and friction), export_row, constructive, documented_limit,
                         firsthand.start() if firsthand else 0, setup_result, supply_context, decision_rule, need, excerpt)
            ranked.append(candidate)
            if procedure and not firsthand and not re.search(r"\b(?:coming soon|we plan to|would allow)\b", compact):
                procedures.append((procedure_hits, candidate))
            if site_scope_rule:
                scope_rules.append(candidate)
            if artifact_passage:
                artifact_passages.setdefault(artifact_passage, []).append(candidate)
            if primary_terms and not firsthand and "?" not in excerpt and not _ILLUSTRATIVE_RULE.search(excerpt):
                capability_hits = max(sum(_term_matches(term, words) for term in target) for target in primary_terms)
                exception_hits = max((sum(_term_matches(term, words) for term in target) for target in exception_terms), default=0)
                explicit_exception = bool(exception_hits >= 2 and _EXCEPTION_QUERY.search(compact) and _EXCEPTION_ACTION.search(compact))
                if capability_hits >= 2 and (explicit_exception or _DOCUMENTED_ACTION.search(excerpt)) and not re.search(
                    r"\b(?:coming soon|in the future|we plan to|you could|would allow)\b", excerpt, re.I,
                ):
                    documented.append((explicit_exception, capability_hits, candidate))
    ranked.sort(key=lambda item: (-item[0], len(item[-1])))
    chosen = []
    # Procurement manuals may bury the relevant trade hundreds of pages in.
    # Search only for the scoped clause; do not broaden the ordinary excerpts.
    install_query = next((query for kind, query in artifacts if kind == "installation_site_release"), "")
    if install_query and (passage := installation_release_passage(source.text, query=install_query)):
        chosen.append((0, False, False, False, False, 0, False, False, False, install_query, passage))
    material_query = next((query for kind, query in artifacts if kind == "equipment_service_materials"), "")
    if material_query and (passage := equipment_service_material_passage(source.text)):
        chosen.append((0, False, False, False, False, 0, False, False, False, material_query, passage))
        if scope := equipment_service_document_scope(source.text):
            chosen.append((0, False, False, False, False, 0, False, False, False, material_query, scope))
    translation_query = next((query for query in task.source_policy.primary_document_queries
                              if re.search(r"\b(?:translat\w*|locali[sz]\w*)\b", query, re.I)
                              and re.search(r"\b(?:texts?|labels?|exhibits?)\b", query, re.I)), "")
    if (translation_query and re.search(r"/(?:docs?|help|support|kb)/", urlsplit(source.source_url).path, re.I)
            and (passage := translated_text_review_passage(source.text))):
        chosen.append((0, False, False, False, False, 0, False, False, False, translation_query, passage))
    assisted_query = next((query for kind, query in artifacts if kind == "facility_assisted_session"), "")
    if assisted_query:
        # Rank specialty terms on the actual staffed row, not on neighboring offers.
        rate_rows = assisted_rate_table_passages(source.text)
        for passage, _ in sorted(rate_rows, key=lambda item: (-len(topic_subject & _commercial_terms(item[1])), len(item[0])))[:2]:
            chosen.append((0, False, False, False, False, 0, False, False, False, assisted_query, passage))
    # The caller's old citation is only a locator. Reserve an excerpt slot
    # only if this newly fetched original contains the exact passage.
    if excerpt := _reopened_passage(task, source):
        overlap = _commercial_terms(excerpt)
        need = max(needs, key=lambda item: sum(_term_matches(term, overlap) for term in item[1]))[0]
        chosen.append((0, False, False, False, False, 0, False, False, False, need, excerpt))
    for excerpt in _paired_status_excerpts(text, source.source_url, need_text):
        words = _commercial_terms(excerpt)
        need = max(needs, key=lambda item: sum(_term_matches(term, words) for term in item[1]))[0]
        if all(excerpt not in item[-1] and item[-1] not in excerpt for item in chosen):
            chosen.append((0, False, False, False, False, 0, False, False, False, need, excerpt))
    if scope_rules:
        best_rule = max(scope_rules, key=lambda item: (item[0], -len(item[-1])))
        if all(best_rule[-1] not in other[-1] and other[-1] not in best_rule[-1] for other in chosen):
            chosen.append(best_rule)
    if (source.source_type in {"pdf", "official_pdf"} and
            "rental_deposit_disposition" in artifact_kinds and len(chosen) < 3):
        for clause in _wrapped_rental_page_clauses(text):
            if all(clause not in item[-1] and item[-1] not in clause for item in chosen):
                need = max(needs, key=lambda item: len(_commercial_terms(clause) & set(item[1])))[0]
                chosen.append((0, False, False, False, False, 0, False, False, False, need, clause))
            if len(chosen) >= 3:
                break
    # A municipal table can list dozens of unrelated projects. Retain the
    # exact matching condition cell rather than a joined markdown table row.
    if "|" in text and "municipal_permit_requirements" in artifact_kinds:
        for cell in text.split("|"):
            excerpt = cell.strip()
            if (not 32 <= len(excerpt) <= 360 or _ILLUSTRATIVE_RULE.search(excerpt)
                    or re.search(r"\n\s*\n|(?:^|\n)\s*#", excerpt)):
                continue
            if not any(kind == "municipal_permit_requirements" and
                       publisher_artifact_passage(kind, excerpt, query=query) == "municipal_permit_applicability"
                       for kind, query in artifacts):
                continue
            need = max(needs, key=lambda item: len(_commercial_terms(excerpt) & set(item[1])))[0]
            if all(excerpt not in item[-1] and item[-1] not in excerpt for item in chosen):
                chosen.append((0, False, False, False, False, 0, False, False, False, need, excerpt))
            if len(chosen) >= 2:
                break
    artifact_order = ("pricing_scope", "turnaround_rate", "price_components", "appearance", "page_rate",
                      "plan_measurement", "measurement_limit", "bid_constraint", "authority_scope", "event_closure_fees",
                      "calibration_exception", "accreditation_heading", "calibration_capability",
                      "venue_vendor_access_condition", "venue_access_condition", "publisher_audio_check_scope", "carrier_damage_notation",
                      "purchase_lot_traceability", "shipment_claim_arrival_notice", "shipment_claim_baseline", "shipment_contract_parties",
                      "buyer_written_change_approval", "municipal_completeness_gate", "municipal_correction_notice",
                      "municipal_permit_applicability", "operator_recorded_case", "repair_diagnostic_credit",
                      "repair_diagnostic_decline", "documented_range_flag", "rental_deposit_rule",
                      "service_preparation_charge", "service_preparation_included", "service_scope_price_review", "service_pricing_scope_context",
                      "garment_preservation_included", "garment_preservation_extra", "production_proof_release_sequence",
                      "class_makeup_eligibility_rule", "installation_site_release_clause", "auction_pickup_payment_rule",
                      "kitchen_use_intake_rule", "facility_access_clause", "facility_cancellation_clause", "facility_turnover_clause",
                      "facility_insurance_intake_clause", "facility_assisted_session_clause", "facility_hourly_scope",
                      "fabrication_quote_revision_rule", "group_seat_release_clause", "delivery_shortage_response")
    for label in artifact_order:
        if not (passages := artifact_passages.get(label)):
            continue
        # A short fee row can be more useful than a paragraph that repeats
        # the request. Preserve rows and their units on the original page.
        item = min(passages, key=lambda entry: (len(entry[-1]), -entry[0]))
        if len(chosen) < 3 and all(item[-1] not in other[-1] and other[-1] not in item[-1] for other in chosen):
            chosen.append(item)
    # Prefer the reported action itself over an introductory product sentence
    # that merely repeats more search keywords in the same paragraph.
    direct = sorted((item for item in ranked if item[1]), key=lambda item: (item[5] > 25, -item[0], len(item[-1])))
    if direct and all(direct[0][-1] not in other[-1] and other[-1] not in direct[0][-1] for other in chosen):
        chosen.append(direct[0])
    # A marked documentation query reserves one excerpt for the named
    # workflow result, instead of letting overall market words or unrelated
    # product claims win every slot on a broad FAQ.
    for _, _, item in sorted(documented, key=lambda match: (-match[0], -match[1], -match[2][0], len(match[2][-1]))):
        if all(item[-1] not in other[-1] and other[-1] not in item[-1] for other in chosen):
            chosen.append(item)
            break
    for _, item in sorted(procedures, key=lambda match: (-match[0], len(match[1][-1]), -match[1][0])):
        if all(item[-1] not in other[-1] and other[-1] not in item[-1] for other in chosen):
            chosen.append(item)
            break
    for predicate in (lambda item: item[8], lambda item: item[2], lambda item: item[4], lambda item: item[6], lambda item: item[7], lambda item: item[3],
                      lambda _item: True, lambda _item: True):
        if len(chosen) >= 4:
            break
        for item in ranked:
            if predicate(item) and all(item[-1] not in other[-1] and other[-1] not in item[-1] for other in chosen):
                chosen.append(item)
                break
        if len(chosen) == 4:
            break
    return [ExtractedClaim(
        text=_claim_text(task, need, excerpt), subject=task.entity.display_name, predicate=_predicate_for_need(need),
        object=_object_for_need(need, excerpt), source_id=source.id, evidence_text=excerpt, confidence=0.62,
    ) for _, _, _, _, _, _, _, _, _, need, excerpt in chosen[:4]]


def _documents_format_export(label: str, formats: set[str]) -> bool:
    if not formats:
        return False
    words = _commercial_terms(label)
    return bool(words & formats and re.search(r"\b(?:export\w*|download\w*)\b", label, re.I))


def _structured_api_claims(task: AcquisitionTask, source: RawSource) -> list[ExtractedClaim]:
    if source.source_type != "government_api" and "json" not in str(source.metadata.get("content_type", "")).lower():
        return []
    try:
        payload = json.loads(source.text)
    except (TypeError, ValueError):
        return []
    if not isinstance(payload, dict) or payload.get("type") != "FeatureCollection":
        return []

    features = payload.get("features")
    if not isinstance(features, list):
        return []
    changed_ids = {
        str(value)
        for value in task.entity.metadata.get("changed_record_ids", [])
        if value
    }
    removed_ids = {
        str(value)
        for value in task.entity.metadata.get("removed_record_ids", [])
        if value
    }
    source_updated_at = _epoch_millis_to_iso(
        payload.get("metadata", {}).get("generated")
        if isinstance(payload.get("metadata"), dict)
        else None
    )
    removal_claims = [
        ExtractedClaim(
            text=(
                f"USGS event ID {event_id} is not present in the current feed generated at "
                f"{source_updated_at}; this may indicate that it aged out of the feed window "
                f"or was removed. Official source citation: {source.source_url}"
            ),
            subject=event_id,
            predicate="absent_from_current_feed",
            object=source_updated_at,
            source_id=source.id,
            evidence_text=(
                f"The current USGS feed generated at {source_updated_at} does not contain "
                f"event ID {event_id}. Official source citation: {source.source_url}"
            ),
            confidence=0.82,
            status="uncertain",
        )
        for event_id in sorted(removed_ids)
    ]
    if removed_ids and not changed_ids:
        return removal_claims
    selected = [
        feature
        for feature in features
        if isinstance(feature, dict) and (not changed_ids or str(feature.get("id")) in changed_ids)
    ]
    if not selected:
        return []

    claims: list[ExtractedClaim] = removal_claims
    for feature in selected:
        properties = feature.get("properties")
        geometry = feature.get("geometry")
        if not isinstance(properties, dict) or properties.get("type") != "earthquake":
            continue
        coordinates = geometry.get("coordinates") if isinstance(geometry, dict) else None
        if not isinstance(coordinates, list) or len(coordinates) < 3:
            coordinates = [None, None, None]
        event_id = str(feature.get("id") or properties.get("code") or "unknown")
        event_url = str(properties.get("url") or source.source_url)
        magnitude = properties.get("mag")
        place = str(properties.get("place") or "unknown location")
        status = str(properties.get("status") or "unknown")
        alert = properties.get("alert")
        tsunami = int(properties.get("tsunami") or 0)
        event_time = _epoch_millis_to_iso(properties.get("time"))
        updated_time = _epoch_millis_to_iso(properties.get("updated"))
        evidence_text = (
            f"USGS event ID {event_id}; magnitude {magnitude}; event time {event_time}; "
            f"updated time {updated_time}; place {place}; coordinates "
            f"{coordinates[0]}, {coordinates[1]}; depth {coordinates[2]} km; "
            f"review status {status}; alert {alert or 'none'}; tsunami indicator {tsunami}. "
            f"Official source citation: {event_url}"
        )
        claims.append(
            ExtractedClaim(
                text=evidence_text,
                subject=event_id,
                predicate="reported_earthquake_event",
                object=place,
                source_id=source.id,
                evidence_text=evidence_text,
                confidence=0.96,
            )
        )
    return claims


def _epoch_millis_to_iso(value: object) -> str:
    try:
        return datetime.fromtimestamp(float(value) / 1000, tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OSError):
        return "unknown"


def _sentences(text: str) -> list[str]:
    parts: list[str] = []
    lines = [
        cleaned
        for line in text.splitlines()
        if (cleaned := re.sub(r"\s+", " ", line).strip())
    ]
    for cleaned in lines:
        parts.extend(re.split(r"(?<=[.!?。])\s+", cleaned))
    # Government detail pages often render a field label and its value in
    # adjacent block elements. Preserve short windows so "Accession No." can be
    # extracted together with the identifier that follows it.
    for start in range(len(lines)):
        for width in range(2, 5):
            window = " ".join(lines[start:start + width])
            if len(window) >= 20:
                parts.append(window)
    return [part.strip() for part in parts if len(part.strip()) >= 20]


def _find_sentence(sentences: list[str], need: str, excluded: set[str] | None = None) -> str | None:
    excluded = excluded or set()
    terms = [term for term in re.split(r"[\s/_-]+", need.lower()) if len(term) >= 3]
    usable = [
        sentence
        for sentence in sentences
        if _normalized_sentence(sentence) not in excluded and not _is_boilerplate_sentence(sentence)
    ]
    lower_need = need.lower()
    if "cve" in lower_need and ("identifier" in lower_need or "id" in lower_need):
        return next((sentence for sentence in usable if re.search(r"\bCVE-\d{4}-\d{4,}\b", sentence, re.I)), None)
    if "date" in lower_need:
        labeled = next(
            (
                sentence
                for sentence in usable
                if re.search(r"\b(date issued|release date|recall date|effective date)\b", sentence, re.I)
            ),
            None,
        )
        if labeled:
            return labeled
        dated = next((sentence for sentence in usable if _contains_absolute_date(sentence)), None)
        if dated:
            return dated
    if _is_city_development_need(need):
        return _find_city_development_sentence(usable)
    if "status" in need.lower():
        for sentence in usable:
            lower = sentence.lower()
            if (
                "under review" in lower
                or "approved" in lower
                or "pending" in lower
                or "notice of preparation" in lower
                or "draft eir" in lower
            ):
                return sentence
    ranked = sorted(
        ((_sentence_match_score(sentence, terms, lower_need), sentence) for sentence in usable),
        key=lambda item: item[0],
        reverse=True,
    )
    return ranked[0][1] if ranked and ranked[0][0] > 0 else None


def _sentence_match_score(sentence: str, terms: list[str], need: str) -> int:
    tokens = set(re.findall(r"[a-z0-9]+", sentence.lower()))
    matched = sum(1 for term in terms if _term_matches(term, tokens))
    phrase_bonus = 3 if need in sentence.lower() else 0
    substantive_bonus = 1 if 30 <= len(sentence) <= 600 else 0
    return matched * 4 + phrase_bonus + substantive_bonus


def _term_matches(term: str, tokens: set[str]) -> bool:
    if term in tokens:
        return True
    stem = term[:7] if len(term) >= 7 else term
    return len(stem) >= 5 and any(token.startswith(stem) for token in tokens)


def _is_boilerplate_sentence(sentence: str) -> bool:
    lower = sentence.lower()
    return any(
        marker in lower
        for marker in [
            "skip to main content",
            "an official website of",
            "official websites use .gov",
            "here's how you know",
            "here’s how you know",
            "subscribe to email updates",
        ]
    )


def _contains_absolute_date(sentence: str) -> bool:
    month = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    return bool(
        re.search(rf"\b{month}\s+\d{{1,2}},\s+\d{{4}}\b", sentence, re.I)
        or re.search(r"\b\d{4}-\d{2}-\d{2}\b", sentence)
    )


def _normalized_sentence(sentence: str) -> str:
    return re.sub(r"\s+", " ", sentence).strip().lower()


def _find_city_development_sentence(sentences: list[str]) -> str | None:
    for sentence in sentences:
        lower = sentence.lower()
        if _is_negative_availability_sentence(lower):
            continue
        if any(keyword in lower for keyword in _SUBSTANTIVE_CITY_DEVELOPMENT_KEYWORDS):
            return sentence
    return None


def _youtube_city_development_claims(
    task: AcquisitionTask, source: RawSource, sentences: list[str]
) -> list[ExtractedClaim]:
    claims: list[ExtractedClaim] = []
    seen: set[str] = set()
    for sentence in sentences:
        lower = sentence.lower()
        if _is_negative_availability_sentence(lower):
            continue
        if not any(keyword in lower for keyword in _SUBSTANTIVE_CITY_DEVELOPMENT_KEYWORDS):
            continue
        normalized = re.sub(r"\s+", " ", sentence).strip().lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        claims.append(
            ExtractedClaim(
                text=f"{task.entity.city or 'The city'} has city construction or planning information mentioned in a YouTube source.",
                subject=task.entity.city or task.entity.display_name,
                predicate="has_city_development_topic",
                object="city construction and planning",
                source_id=source.id,
                evidence_text=sentence,
                confidence=0.6,
            )
        )
        if len(claims) >= 8:
            break
    return claims


def _official_planning_page_claims(
    task: AcquisitionTask, source: RawSource, sentences: list[str]
) -> list[ExtractedClaim]:
    if source.source_type not in {"official_html", "webpage", "local_html", "government_api"}:
        return []
    if not (source.publisher or source.metadata.get("content_type") or source.source_url):
        return []
    if not _has_planning_or_permit_need(task):
        return []
    for sentence in sentences:
        lower = sentence.lower()
        if _is_negative_availability_sentence(lower):
            continue
        if any(keyword in lower for keyword in _OFFICIAL_PLANNING_PAGE_KEYWORDS):
            return [
                ExtractedClaim(
                    text=f"{task.entity.display_name} has official planning or permit information available in the fetched source.",
                    subject=task.entity.display_name,
                    predicate="has_source_linked_data",
                    object="official planning or permit information",
                    source_id=source.id,
                    evidence_text=sentence,
                    confidence=0.48,
                    status="uncertain",
                )
            ]
    return []


def _is_negative_availability_sentence(lower_sentence: str) -> bool:
    negative_markers = [
        "no detailed",
        "no direct reference",
        "no direct references",
        "no visible information",
        "not visible",
        "not available",
        "no meeting transcript",
        "no transcript",
        "no specific transcript",
        "no specific transcripts",
        "no specific agenda",
        "were available in the provided text",
        "no specific mention",
        "no specific mentions",
        "could not be found",
        "cannot be found",
        "not found",
    ]
    return any(marker in lower_sentence for marker in negative_markers)


def _is_city_development_need(need: str) -> bool:
    lower = need.lower()
    matches = [keyword for keyword in _SUBSTANTIVE_CITY_DEVELOPMENT_KEYWORDS if keyword in lower]
    return len(matches) >= 2


def _has_planning_or_permit_need(task: AcquisitionTask) -> bool:
    text = " ".join([task.question or "", task.acquisition_instruction or "", *task.data_needed]).lower()
    return any(keyword in text for keyword in _OFFICIAL_PLANNING_PAGE_KEYWORDS)


def _claim_text(task: AcquisitionTask, need: str, evidence: str) -> str:
    entity = task.entity.display_name
    if "status" in need.lower():
        return f"{entity} has a planning status mentioned in the fetched source."
    if "ceqa" in need.lower():
        return f"{entity} has a CEQA-related record mentioned in the fetched source."
    if "comment" in need.lower():
        return f"{entity} has public comment information mentioned in the fetched source."
    if "staff report" in need.lower():
        return f"{entity} is mentioned in a staff report or planning record."
    return evidence


def _predicate_for_need(need: str) -> str:
    lower = need.lower()
    if "status" in lower:
        return "has_status"
    if "ceqa" in lower:
        return "has_ceqa_status"
    if "comment" in lower:
        return "has_public_comment_record"
    if "staff report" in lower:
        return "mentioned_in"
    return "has_source_linked_data"


def _object_for_need(need: str, evidence: str) -> str:
    lower = evidence.lower()
    if "under review" in lower:
        return "under review"
    if "ceqa" in need.lower():
        return "CEQA record"
    if "staff report" in need.lower():
        return "staff report"
    return need


_CITY_DEVELOPMENT_KEYWORDS = {
    "construction",
    "development",
    "housing",
    "zoning",
    "land use",
    "planning",
    "permit",
    "permitting",
    "infrastructure",
    "public works",
    "transportation",
    "transit",
    "ceqa",
    "builder's remedy",
    "builders remedy",
    "affordable housing",
    "density",
    "height",
    "agenda",
    "project",
}


_SUBSTANTIVE_CITY_DEVELOPMENT_KEYWORDS = _CITY_DEVELOPMENT_KEYWORDS - {"city", "project", "agenda"}

_OFFICIAL_PLANNING_PAGE_KEYWORDS = {
    "permit",
    "permits",
    "permitting",
    "planning",
    "entitlement",
    "entitlements",
    "development",
    "staff report",
    "agenda",
    "zoning",
    "public hearing",
    "appeal",
}
