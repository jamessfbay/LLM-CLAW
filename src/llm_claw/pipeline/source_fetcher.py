from __future__ import annotations

import gzip
import hashlib
import io
import ipaddress
from html.parser import HTMLParser
from html import escape
import os
import re
import socket
import subprocess
import zlib
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import BoundedSemaphore, Lock
from urllib.parse import parse_qs, quote, unquote, urljoin, urlparse, urlunparse
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from llm_claw import native
from llm_claw.config import Settings
from llm_claw.models import CandidateSource, ProviderName, RawSource, SourceFetchDiagnostic
from llm_claw.providers.aisa_client import AIsaClient
from llm_claw.publisher_artifacts import is_artifact_editorial, is_publisher_artifact, publisher_artifact_kind, publisher_artifact_passage
from llm_claw.url_scope import DOCUMENT_HOST, document_topic_word, publisher_document_host


class SourceFetcher:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.raw_dir = settings.workspace / ".llm_claw" / "raw_sources"
        self.aisa = AIsaClient(settings)
        self.aisa_extract_attempts = 0
        self.aisa_reddit_comment_attempts = 0
        self._fallback_lock = Lock()
        self._parse_locks = [Lock() for _ in range(16)]
        self._texts: OrderedDict[Path, str] = OrderedDict()
        self._text_lock = Lock()

    def _store_and_extract(self, path: Path, data: bytes) -> str:
        # Paths are keyed by the exact bytes and parser suffix, never by URL.
        # Keep authorization, fetching and diagnostics outside the cache.
        with self._parse_locks[hash(path) % len(self._parse_locks)]:
            if (path.is_symlink() or not path.is_file() or path.stat().st_size != len(data)
                    or path.read_bytes() != data):
                with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                    tmp = Path(temp.name)
                    try:
                        temp.write(data)
                        temp.close()
                        tmp.replace(path)
                    finally:
                        tmp.unlink(missing_ok=True)
            with self._text_lock:
                if path in self._texts:
                    self._texts.move_to_end(path)
                    return self._texts[path]
            text = _extract_file_text(path, data)
            if text and len(text) <= 256_000:
                with self._text_lock:
                    self._texts[path] = text
                    if len(self._texts) > 16:
                        self._texts.popitem(last=False)
            return text

    def fetch(self, candidates: list[CandidateSource]) -> list[RawSource]:
        sources, _diagnostics = self.fetch_with_diagnostics(candidates)
        return sources

    def fetch_with_diagnostics(
        self, candidates: list[CandidateSource], *, allowed_providers: set[ProviderName] | None = None,
        follow_sec_filings: bool = True,
    ) -> tuple[list[RawSource], list[SourceFetchDiagnostic]]:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        sources: list[RawSource] = []
        diagnostics: list[SourceFetchDiagnostic] = []
        pending = list(candidates)
        queued_urls = {candidate.url.rstrip("/").lower() for candidate in pending}
        while pending:
            batch = pending
            pending = []
            with ThreadPoolExecutor(max_workers=min(max(1, self.settings.provider_max_workers), len(batch))) as executor:
                results = list(executor.map(lambda candidate: self._fetch_one(candidate, allowed_providers or set()), batch))
            for candidate, (source, diagnostic) in zip(batch, results, strict=True):
                diagnostics.append(diagnostic)
                if source:
                    sources.append(source)
                    for linked in _sec_filing_document_candidates(source) if follow_sec_filings else []:
                        key = linked.url.rstrip("/").lower()
                        if key in queued_urls or len(queued_urls) >= 200:
                            continue
                        queued_urls.add(key)
                        pending.append(linked)
        return sources, diagnostics

    def _fetch_one(self, candidate: CandidateSource, allowed_providers: set[ProviderName]) -> tuple[RawSource | None, SourceFetchDiagnostic]:
        try:
            source, diagnostic = self._acquire(candidate, allowed_providers)
            if source and source.raw_path and diagnostic.fetch_mode != "mock":
                source.metadata["parser_runtime"] = native.parser_name(Path(source.raw_path))
                if diagnostic.fetch_mode == "browser":
                    source.metadata["browser_engine"] = os.getenv("CLAW_BROWSER_ENGINE", "chromium")
            return source, diagnostic
        except native.NativeError as exc:
            mode = "browser" if "obscura" in str(exc) or "browser" in str(exc) else "rust"
            return None, _diagnostic(candidate, status="failed", fetch_mode=mode, drop_reason=str(exc))

    def _acquire(self, candidate: CandidateSource, allowed_providers: set[ProviderName]) -> tuple[RawSource | None, SourceFetchDiagnostic]:
        if candidate.url.startswith("mock://") != self.settings.simulation or (candidate.provider == "mock" and not self.settings.simulation):
            return None, _diagnostic(candidate, status="dropped", drop_reason="simulation_boundary")
        if candidate.url.startswith("mock://"):
            source = self._mock_source(candidate)
            return source, _diagnostic(candidate, status="fetched", fetch_mode="mock", raw_path=source.raw_path, text_length=len(source.text), bytes=len(source.text.encode("utf-8")))
        if candidate.url.startswith("file://"):
            return self._file_source(candidate)
        if candidate.url.startswith("http://") or candidate.url.startswith("https://"):
            if not self.settings.network_access:
                return None, _diagnostic(candidate, status="dropped", drop_reason="network_disabled")
            return self._http_source(candidate, allowed_providers)
        return None, _diagnostic(candidate, status="failed", drop_reason="unsupported_url_scheme")

    def _mock_source(self, candidate: CandidateSource) -> RawSource:
        body = (
            f"{candidate.title}\n\n"
            f"{candidate.snippet}\n"
            f"The project is referenced in an official planning record. "
            f"Planning status appears under review. CEQA status requires source verification."
        )
        digest = _hash(body.encode("utf-8"))
        path = self.raw_dir / f"{digest}.html"
        path.write_text(f"<html><title>{candidate.title}</title><body>{body}</body></html>", encoding="utf-8")
        return RawSource(
            id=f"src_{digest[:12]}",
            candidate_id=candidate.id,
            source_url=candidate.url,
            source_title=candidate.title,
            publisher=candidate.publisher,
            source_type="webpage",
            content_hash=digest,
            raw_path=str(path),
            text=body,
            metadata={**candidate.metadata, "mock": True, "candidate_snippet": candidate.snippet},
        )

    def _file_source(self, candidate: CandidateSource) -> tuple[RawSource | None, SourceFetchDiagnostic]:
        parsed = urlparse(candidate.url)
        path = Path(parsed.path).resolve()
        if not any(path.is_relative_to(root.resolve()) for root in self.settings.source_file_roots):
            return None, _diagnostic(candidate, status="failed", fetch_mode="file", drop_reason="file_path_not_allowed")
        if not path.exists():
            return None, _diagnostic(candidate, status="failed", fetch_mode="file", drop_reason="file_not_found")
        if path.stat().st_size > self.settings.source_max_bytes:
            return None, _diagnostic(candidate, status="dropped", fetch_mode="file", drop_reason="source_too_large", bytes=path.stat().st_size)
        data = path.read_bytes()
        digest = _hash(data)
        copy_path = self.raw_dir / f"{digest}{path.suffix.lower()}"
        text = self._store_and_extract(copy_path, data)
        drop_reason = _drop_reason(text, raw_data=data)
        if drop_reason:
            return None, _diagnostic(
                candidate,
                status="dropped",
                fetch_mode="file",
                bytes=len(data),
                text_length=len(text),
                raw_path=str(copy_path),
                drop_reason=drop_reason,
            )
        source_type = "local_pdf" if path.suffix.lower() == ".pdf" else "local_html"
        source = RawSource(
            id=f"src_{digest[:12]}",
            candidate_id=candidate.id,
            source_url=candidate.url,
            source_title=candidate.title,
            publisher=candidate.publisher,
            source_type=source_type,
            content_hash=digest,
            raw_path=str(copy_path),
            text=text,
            metadata={**candidate.metadata, "file_path": str(path)},
        )
        return source, _diagnostic(candidate, status="fetched", fetch_mode="file", bytes=len(data), text_length=len(text), raw_path=str(copy_path))

    def _http_source(self, candidate: CandidateSource, allowed_providers: set[ProviderName]) -> tuple[RawSource | None, SourceFetchDiagnostic]:
        policy_error = _public_url_error(candidate.url, self.settings.source_allowed_hosts)
        if policy_error:
            return None, _diagnostic(candidate, status="failed", fetch_mode="http", drop_reason=policy_error)
        if candidate.provider in {"aisa_twitter", "aisa_apollo_people"}:
            snapshot = self._aisa_api_snapshot(candidate, allowed_providers)
            if snapshot:
                return snapshot
        user_agent = self.settings.source_user_agent
        request = Request(candidate.url, headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, identity"})
        fetch_mode = "http"
        content_encoding = ""
        http_status: int | None = None
        final_url: str | None = None
        error: str | None = None
        allow_browser = os.getenv("CLAW_ENABLE_BROWSER_FETCH") == "1" and not candidate.metadata.get("documentation_parent_url") and not candidate.metadata.get("linked_from_url")
        try:
            if native.use_http():
                fetch_mode = "rust_http"
                data, content_type, content_encoding, http_status, final_url = native.fetch(
                    candidate.url, self.settings.source_allowed_hosts, user_agent, self.settings.source_max_bytes)
                if not 200 <= http_status < 300:
                    return None, _diagnostic(candidate, status="dropped", fetch_mode=fetch_mode,
                                             http_status=http_status, final_url=final_url,
                                             drop_reason="http_status_not_allowed", bytes=len(data))
            else:
                with _open_public_document(request, timeout=15) as response:
                    data = response.read(self.settings.source_max_bytes + 1)
                    content_type = response.headers.get("content-type", "")
                    content_encoding = response.headers.get("content-encoding", "")
                    http_status = getattr(response, "status", None)
                    final_url = response.geturl()
        except Exception as exc:
            if fetch_mode == "rust_http" or isinstance(exc, native.NativeError):
                reason = str(exc) if isinstance(exc, native.NativeError) else "rust_fetch_failed"
                return None, _diagnostic(candidate, status="failed", fetch_mode=fetch_mode, drop_reason=reason)
            if isinstance(exc, HTTPError) and exc.code in {401, 403, 429}:
                return None, _diagnostic(candidate, status="dropped", fetch_mode=fetch_mode,
                                         http_status=exc.code, drop_reason="http_status_not_allowed")
            error = str(exc)
            fetched = _curl_fetch(candidate.url, user_agent)
            if not fetched:
                if allow_browser:
                    browser = _browser_fetch(candidate.url, user_agent, self.settings.source_allowed_hosts)
                    if browser:
                        data, content_type, final_url = browser
                        fetch_mode = "browser"
                    else:
                        fallback = self._aisa_fallback(candidate, allowed_providers)
                        if not fallback:
                            return None, _diagnostic(candidate, status="failed", fetch_mode="http", drop_reason="fetch_failed", error=error)
                        data, content_type, fetch_mode = fallback
                else:
                    fallback = self._aisa_fallback(candidate, allowed_providers)
                    if not fallback:
                        return None, _diagnostic(candidate, status="failed", fetch_mode="http", drop_reason="fetch_failed", error=error)
                    data, content_type, fetch_mode = fallback
            else:
                data, content_type = fetched
                fetch_mode = "curl"
        if len(data) > self.settings.source_max_bytes:
            return None, _diagnostic(candidate, status="dropped", fetch_mode=fetch_mode, drop_reason="source_too_large", bytes=len(data))
        if final_url and (redirect_error := _public_url_error(final_url, self.settings.source_allowed_hosts)):
            return None, _diagnostic(candidate, status="dropped", fetch_mode=fetch_mode, final_url=final_url, drop_reason=f"redirect_{redirect_error}")
        data, encoding_error = _decode_response_body(data, content_encoding, self.settings.source_max_bytes)
        if encoding_error:
            return None, _diagnostic(candidate, status="dropped", fetch_mode=fetch_mode, final_url=final_url,
                                     http_status=http_status, content_type=content_type, drop_reason=encoding_error)
        digest, suffix, path, text = self._persist_response(candidate, data, content_type)
        drop_reason = _drop_reason(text, raw_data=data, http_status=http_status)
        no_replay = {"interstitial_response", "maintenance_page"}
        if native.use_http() or os.getenv("CLAW_BROWSER_ENGINE") == "obscura":
            no_replay.update({"blocked_response", "rate_limited", "http_404"})
        if drop_reason and drop_reason not in no_replay and fetch_mode == "http":
            curl_retry = _curl_fetch(candidate.url, user_agent)
            if curl_retry:
                data, content_type = curl_retry
                fetch_mode = "curl"
                digest, suffix, path, text = self._persist_response(candidate, data, content_type)
                drop_reason = _drop_reason(text, raw_data=data, http_status=http_status)
        if drop_reason and drop_reason not in no_replay and fetch_mode not in {"node", "rust_http"}:
            node_retry = _node_fetch(candidate.url, user_agent)
            if node_retry:
                data, content_type = node_retry
                fetch_mode = "node"
                digest, suffix, path, text = self._persist_response(candidate, data, content_type)
                drop_reason = _drop_reason(text, raw_data=data, http_status=http_status)
        if drop_reason and drop_reason not in no_replay and fetch_mode != "browser" and allow_browser:
            browser = _browser_fetch(candidate.url, user_agent, self.settings.source_allowed_hosts)
            if browser:
                data, content_type, final_url = browser
                fetch_mode = "browser"
                if len(data) > self.settings.source_max_bytes:
                    return None, _diagnostic(candidate, status="dropped", fetch_mode=fetch_mode, drop_reason="source_too_large", bytes=len(data))
                digest, suffix, path, text = self._persist_response(candidate, data, content_type)
                drop_reason = _drop_reason(text, raw_data=data, http_status=http_status)
        if drop_reason and (drop_reason not in no_replay or drop_reason == "interstitial_response") and fetch_mode not in {"aisa_tavily_extract", "aisa_reddit_comments"}:
            # A browser challenge is not the document. Use the authorized public
            # post API if configured; don't retry the challenge through another client.
            fallback = (self._aisa_reddit_thread(candidate, allowed_providers) if drop_reason == "interstitial_response"
                        else self._aisa_fallback(candidate, allowed_providers))
            if fallback:
                data, content_type, fetch_mode = fallback
                http_status = None
                final_url = candidate.url
                digest, suffix, path, text = self._persist_response(candidate, data, content_type)
                drop_reason = _drop_reason(text, raw_data=data)
        if drop_reason:
            return None, _diagnostic(
                candidate,
                status="dropped",
                fetch_mode=fetch_mode,
                http_status=http_status,
                final_url=final_url,
                content_type=content_type,
                bytes=len(data),
                text_length=len(text),
                raw_path=str(path),
                drop_reason=drop_reason,
                error=error,
            )
        is_pdf = suffix == ".pdf" and data.lstrip().startswith(b"%PDF-")
        metadata = dict(candidate.metadata)
        if not is_pdf:
            metadata.pop("indexed_publisher_document", None)
        resolved = urlparse(final_url or candidate.url)
        official = resolved.scheme == "https" and resolved.hostname in {
            v.strip().lower() for v in os.getenv("CLAW_OFFICIAL_HOSTS", "").split(",")
        }
        source_type = (
            "youtube"
            if _is_youtube_url(candidate.url)
            else "government_api"
            if official and (suffix == ".json" or candidate.source_type == "government_api")
            else "official_pdf"
            if is_pdf and official
            else "pdf"
            if is_pdf
            else "official_html"
            if official
            else "webpage"
        )
        source = RawSource(
            id=f"src_{digest[:12]}",
            candidate_id=candidate.id,
            source_url=final_url or candidate.url,
            source_title=candidate.title,
            publisher=candidate.publisher,
            source_type=source_type,
            content_hash=digest,
            raw_path=str(path),
            text=text,
            metadata={**metadata, "content_type": content_type, "fetch_mode": fetch_mode, "final_url": final_url},
        )
        return source, _diagnostic(
            candidate,
            status="fetched",
            fetch_mode=fetch_mode,
            http_status=http_status,
            final_url=final_url,
            content_type=content_type,
            bytes=len(data),
            text_length=len(text),
            raw_path=str(path),
            error=error,
        )

    def _aisa_api_snapshot(
        self, candidate: CandidateSource, allowed_providers: set[ProviderName]
    ) -> tuple[RawSource, SourceFetchDiagnostic] | None:
        fallback = self._aisa_fallback(candidate, allowed_providers)
        if not fallback:
            return None
        data, content_type, fetch_mode = fallback
        digest, _suffix, path, text = self._persist_response(candidate, data, content_type)
        source = RawSource(
            id=f"src_{digest[:12]}",
            candidate_id=candidate.id,
            source_url=candidate.url,
            source_title=candidate.title,
            publisher=candidate.publisher,
            source_type="webpage",
            content_hash=digest,
            raw_path=str(path),
            text=text,
            metadata={
                **candidate.metadata,
                "content_type": content_type,
                "fetch_mode": fetch_mode,
                "final_url": candidate.url,
            },
        )
        return source, _diagnostic(
            candidate,
            status="fetched",
            fetch_mode=fetch_mode,
            final_url=candidate.url,
            content_type=content_type,
            bytes=len(data),
            text_length=len(text),
            raw_path=str(path),
        )

    def _aisa_fallback(self, candidate: CandidateSource, allowed_providers: set[ProviderName]) -> tuple[bytes, str, str] | None:
        if not self.settings.aisa_api_key:
            return None
        if (
            candidate.provider in {"aisa_twitter", "aisa_apollo_people"}
            and candidate.provider in allowed_providers
            and self.settings.provider_enabled(candidate.provider)
        ):
            pieces = [candidate.title, candidate.snippet]
            for key in ("person_name", "public_handle", "target_role", "organization_name", "published_at"):
                value = str(candidate.metadata.get(key) or "").strip()
                if value:
                    pieces.append(f"{key.replace('_', ' ').title()}: {value}")
            pieces.append(f"Original public source: {candidate.url}")
            html = "<html><body>" + "".join(f"<p>{escape(piece)}</p>" for piece in pieces if piece) + "</body></html>"
            return html.encode("utf-8")[: self.settings.source_max_bytes], "text/html", f"{candidate.provider}_api"
        reddit_thread = self._aisa_reddit_thread(candidate, allowed_providers)
        if reddit_thread:
            return reddit_thread
        if "aisa_tavily" in allowed_providers and self.settings.provider_enabled("aisa_tavily") and self._reserve_fallback("extract"):
            try:
                payload = self.aisa.post("/apis/v1/tavily/extract", {"urls": [candidate.url], "extract_depth": "basic"})
                results = payload.get("results")
                if isinstance(results, list):
                    for result in results:
                        if not isinstance(result, dict) or result.get("url", "").rstrip("/") != candidate.url.rstrip("/"):
                            continue
                        content = str(result.get("raw_content") or "").strip()
                        if len(content) >= 40:
                            return content[: self.settings.source_max_bytes].encode("utf-8"), "text/plain", "aisa_tavily_extract"
            except Exception:
                pass
        return None

    def _aisa_reddit_thread(self, candidate: CandidateSource, allowed_providers: set[ProviderName]) -> tuple[bytes, str, str] | None:
        thread = _reddit_thread_id(candidate.url)
        if not (
            thread and self.settings.aisa_api_key and "aisa_reddit" in allowed_providers
            and self.settings.provider_enabled("aisa_reddit") and self._reserve_fallback("reddit")
        ):
            return None
        try:
            payload = self.aisa.get("/apis/v1/reddit/post/comments", {"url": candidate.url})
            post = payload.get("post") if isinstance(payload.get("post"), dict) else {}
            permalink = str(post.get("permalink") or post.get("url") or "")
            post_id = str(post.get("id") or post.get("name") or "").lower().removeprefix("t3_")
            linked_id = _reddit_thread_id(urljoin("https://www.reddit.com", permalink)) if permalink else None
            if (linked_id or post_id) != thread or (post_id and post_id != thread):
                return None
            paragraphs = _reddit_own_paragraphs(post.get("selftext"))
            paragraphs.extend(_reddit_discussion_paragraphs(payload.get("comments"), thread))
            if len(" ".join(paragraphs)) < 40:
                return None
            title = str(post.get("title") or "").strip()
            html = "<html><body>" + "".join(f"<p>{escape(piece)}</p>" for piece in [title, *paragraphs] if piece) + "</body></html>"
            return html.encode("utf-8")[: self.settings.source_max_bytes], "text/html", "aisa_reddit_comments"
        except Exception:
            return None

    def _reserve_fallback(self, fallback_type: str) -> bool:
        with self._fallback_lock:
            if fallback_type == "extract":
                if self.aisa_extract_attempts >= self.settings.aisa_extract_max_fallbacks:
                    return False
                self.aisa_extract_attempts += 1
                return True
            if self.aisa_reddit_comment_attempts >= self.settings.aisa_reddit_comments_max_fallbacks:
                return False
            self.aisa_reddit_comment_attempts += 1
            return True

    def _persist_response(
        self,
        candidate: CandidateSource,
        data: bytes,
        content_type: str,
    ) -> tuple[str, str, Path, str]:
        digest = _hash(data)
        suffix = (
            ".pdf"
            if "pdf" in content_type or candidate.url.lower().endswith(".pdf")
            else ".json"
            if "json" in content_type or candidate.url.lower().endswith((".json", ".geojson"))
            else ".html"
        )
        path = self.raw_dir / f"{digest}{suffix}"
        return digest, suffix, path, self._store_and_extract(path, data)


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _decode_response_body(data: bytes, encoding: str, limit: int) -> tuple[bytes, str | None]:
    encoding = encoding.strip().lower()
    if encoding not in {"", "identity", "gzip", "x-gzip"}:
        return b"", "unsupported_content_encoding"
    if encoding in {"gzip", "x-gzip"} or data.startswith(b"\x1f\x8b"):
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as body:
                data = body.read(limit + 1)
        except (EOFError, OSError, zlib.error):
            return b"", "invalid_content_encoding"
    if len(data) > limit:
        return b"", "source_too_large"
    return data, None


def _public_url_error(url: str, allowed_hosts: list[str]) -> str | None:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme not in {"http", "https"} or not host or parsed.username or parsed.password:
        return "invalid_remote_url"
    try:
        port = parsed.port
    except ValueError:
        return "invalid_remote_url"
    if port not in {None, 80, 443}:
        return "port_not_allowed"
    if allowed_hosts and host not in allowed_hosts:
        return "host_not_allowed"
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        return "private_network_not_allowed"
    try:
        addresses = {item[4][0] for item in socket.getaddrinfo(host, port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)}
    except OSError:
        return None if host in allowed_hosts else "unresolved_host"
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if not ip.is_global:
            return "private_network_not_allowed"
    return None


def _extract_file_text(path: Path, data: bytes) -> str:
    return native.extract(path, data, _python_file_text)


def _python_file_text(path: Path, data: bytes) -> str:
    if path.suffix.lower() == ".pdf":
        if data.lstrip().lower().startswith((b"<html", b"<!doctype html")):
            return _html_to_text(data.decode("utf-8", errors="ignore"))
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(data))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n\n".join(f"[Page {index + 1}]\n{text}" for index, text in enumerate(pages))
        except Exception:
            return ""
    if path.suffix.lower() in {".json", ".geojson"}:
        return data.decode("utf-8", errors="ignore")
    text = data.decode("utf-8", errors="ignore")
    return _html_to_text(text)


def _html_to_text(text: str) -> str:
    parser = _ReadableHTMLParser()
    try:
        parser.feed(text)
        readable = parser.text()
        if readable:
            return readable
    except Exception:
        pass
    text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _sec_filing_document_candidates(source: RawSource) -> list[CandidateSource]:
    parsed_index = urlparse(source.source_url)
    if (
        parsed_index.hostname not in {"sec.gov", "www.sec.gov"}
        or not parsed_index.path.lower().endswith(("-index.htm", "-index.html"))
        or "/archives/edgar/data/" not in parsed_index.path.lower()
        or not source.raw_path
    ):
        return []
    try:
        html = Path(source.raw_path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    parser = _LinkHTMLParser()
    try:
        parser.feed(html)
    except Exception:
        return []
    filing_dir = parsed_index.path.rsplit("/", 1)[0] + "/"
    result: list[CandidateSource] = []
    seen: set[str] = set()
    for href, label in parser.links:
        url = urljoin(source.source_url, href)
        parsed = urlparse(url)
        if parsed.path.startswith("/ixviewer/"):
            document = parse_qs(parsed.query).get("doc", [""])[0]
            if document:
                url = urljoin("https://www.sec.gov", document)
                parsed = urlparse(url)
        path = parsed.path.lower()
        if (
            parsed.hostname not in {"sec.gov", "www.sec.gov"}
            or not path.startswith(filing_dir.lower())
            or path == parsed_index.path.lower()
            or path.endswith(("-index.htm", "-index.html"))
            or not path.endswith((".htm", ".html", ".txt", ".pdf"))
        ):
            continue
        key = url.rstrip("/").lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(
            CandidateSource(
                provider="crawler",
                title=label or Path(parsed.path).name,
                url=url,
                publisher="U.S. Securities and Exchange Commission",
                source_type="official_pdf" if path.endswith(".pdf") else "official_html",
                confidence=0.95,
                is_official=True,
            )
        )
        if len(result) >= 25:
            break
    return result


_DOC_LABEL = re.compile(r"\b(?:documentation|(?:user |product |technical |quick.start )?(?:manual|guide)|"
                        r"system requirements|feature comparison|plans comparison|comparison chart|specifications)\b", re.I)
_DOC_PATH = re.compile(r"(?:^|[/_.-])(?:docs|documentation|manuals?|requirements|specifications|"
                       r"quick[-_]?start|user[-_]?guide|(?:plans?[-_])?comparison(?:[-_]?chart)?|faq)(?:[/_.-]|$)", re.I)
_NON_DOCUMENT = re.compile(r"(?:^|[/_.-])(?:account|auth|cart|checkout|installer|login|logout|privacy|signup|support-ticket|terms|trial)(?:[/_.-]|$)", re.I)
_DOCUMENT_ENTRY = re.compile(r"/(?:articles?|guides?|manuals?|topics?|en|knowledge[\w-]*)(?:/|$)", re.I)
_COMPARISON_LIST = re.compile(r"(?:^|/)(?:best(?:/|-)|top[-_]\d+[-_])|\b(?:\d+\s+best|top\s+\d+)\b", re.I)
_PDF_INDEX_LABEL = re.compile(r"(?:download\s+)?(?:pdf|download|full text|view document|read more|here)(?:\s+pdf)?", re.I)
_PDF_INDEX_FILENAME = re.compile(r"\b(?:code|guidance|guidelines?|handbook|manual|policy|requirements?|specifications?|standard|instructions)\b", re.I)
_PDF_INDEX_NON_CURRENT = re.compile(r"\b(?:change\s*log|draft|errata|archive|superseded|sample|template|addendum)\b", re.I)


def _linked_topic_words(value: str) -> set[str]:
    return {document_topic_word(word) for word in re.findall(r"\b[a-z]{4,}\b", value.casefold())}


def is_comparison_list(url: str, title: str) -> bool:
    return bool(_COMPARISON_LIST.search(urlparse(url).path) or _COMPARISON_LIST.search(title))


def documentation_priority(url: str, title: str) -> int:
    """Recognize actual documentation targets, not installer links or interactive pages."""
    try:
        target = urlparse(url)
        if target.scheme != "https" or not target.hostname or target.username or target.password or target.port not in {None, 443}:
            return 0
    except ValueError:
        return 0
    if (target.query or target.path.rstrip("/") in {"", "/help", "/help/en", "/en", "/portal/en"}
            or re.search(r"/(?:collections|categories|sections)/", target.path, re.I)
            or _NON_DOCUMENT.search(target.path) or is_comparison_list(url, title)):
        return 0
    extension = Path(target.path).suffix.lower()
    if extension not in {"", ".pdf", ".html", ".htm", ".asp", ".aspx"}:
        return 0
    has_title = bool(_DOC_LABEL.search(title))
    has_path = bool(_DOC_PATH.search(target.path) or (
        extension == ".pdf" and re.search(r"(?:guide|help|manual)\.pdf$", target.path, re.I)
    ))
    help_entry = bool(DOCUMENT_HOST.match(target.hostname) and len(target.path.strip("/").split("/")) >= 2
                      and _DOCUMENT_ENTRY.search(target.path))
    if not has_title and not has_path and not help_entry:
        return 0
    return (4 if extension == ".pdf" else 0) + (3 if has_title else 0) + (2 if has_path else 0) + (4 if help_entry else 0)


def linked_document_candidates(
    sources: list[RawSource], exclude: set[str], limit: int, *, subject_terms: list[set[str]] | None = None,
) -> list[CandidateSource]:
    """Follow one hop from retrieved pages to explicitly labeled same-publisher documentation."""
    if limit <= 0:
        return []
    options: list[tuple[int, str, CandidateSource]] = []
    available = set(exclude)
    for source in sources:
        if not source.raw_path or Path(source.raw_path).suffix.lower() not in {".htm", ".html"}:
            continue
        if source.metadata.get("mock") or source.metadata.get("fetch_mode") in {"aisa_tavily_extract", "aisa_reddit_comments"}:
            continue
        base_url = str(source.metadata.get("final_url") or source.source_url)
        base = urlparse(base_url)
        host = (base.hostname or "").removeprefix("www.")
        if (base.scheme != "https" or not host or is_comparison_list(base_url, source.source_title)
                or subject_terms and host in {"github.com", "reddit.com", "linkedin.com"}):
            continue
        parser = _LinkHTMLParser()
        try:
            parser.feed(Path(source.raw_path).read_text(encoding="utf-8", errors="ignore"))
        except (OSError, ValueError):
            continue
        for href, label, heading in parser.contextual_links[:500]:
            try:
                target = urlparse(urljoin(base_url, href))
                same_host = publisher_document_host(target.hostname or "", host)
                if target.scheme != "https" or not same_host or target.username or target.password or target.port not in {None, 443}:
                    continue
            except ValueError:
                continue
            # Publisher CMS links can contain literal spaces. Store/fetch the
            # canonical URL without encoding already escaped path bytes again.
            url = urlunparse(target._replace(path=quote(target.path, safe="/%:@!$&'()*+,;=-._~"), fragment=""))
            rank = documentation_priority(url, label)
            link_title = label
            indexed_document = False
            path_words = re.sub(r"[^\w]+|_", " ", unquote(target.path))
            target_terms = _linked_topic_words(f"{path_words} {label}")
            if (subject_terms and heading and _PDF_INDEX_LABEL.fullmatch(label) and not target.query
                    and target.path.casefold().endswith(".pdf") and not _NON_DOCUMENT.search(target.path)
                    and _PDF_INDEX_FILENAME.search(path_words)
                    and not _PDF_INDEX_NON_CURRENT.search(f"{path_words} {heading}")):
                # Index links often say only “PDF”. Use the section title only
                # if the actual file independently matches a topic word. An
                # unrelated download below a topical heading cannot qualify.
                heading_terms = _linked_topic_words(heading)
                file_terms = _linked_topic_words(re.sub(r"[^\w]+|_", " ", unquote(Path(target.path).stem)))
                file_terms -= _linked_topic_words("code guidance guidelines handbook manual policy requirements specification standard instructions final full download revised")
                if any(len(terms & heading_terms) >= 2 and terms & file_terms for terms in subject_terms):
                    rank = max(rank, 9)
                    target_terms |= heading_terms
                    link_title = heading
                    indexed_document = True
            # A link discovered on a topical product page is not necessarily
            # about that product. Named document probes must match the target.
            if not rank or subject_terms and not any(len(terms & target_terms) >= min(2, len(terms)) for terms in subject_terms if terms):
                continue
            key = url.rstrip("/").casefold()
            if key in available:
                continue
            available.add(key)
            options.append((rank, host, CandidateSource(
                provider="crawler", url=url, title=(link_title or Path(target.path).name)[:300],
                publisher=source.publisher or host, source_type="candidate",
                metadata={"linked_from_url": source.source_url,
                          **({"indexed_publisher_document": True} if indexed_document else {})},
            )))
    ranked = sorted(options, key=lambda item: -item[0])
    chosen = []
    hosts: set[str] = set()
    for _rank, host, candidate in ranked:
        if host not in hosts:
            hosts.add(host)
            chosen.append(candidate)
    selected_ids = {item.id for item in chosen}
    return (chosen + [item for _rank, _host, item in ranked if item.id not in selected_ids])[:limit]


def linked_publisher_artifacts(
    sources: list[RawSource], exclude: set[str], limit: int, marked_queries: list[str],
) -> list[CandidateSource]:
    """Resolve one explicit citation hop for marked searches. Never use the parent's quote."""
    kinds = {kind for query in marked_queries if (kind := publisher_artifact_kind(query)) in {"service_pricing", "plan_takeoff"}}
    if not kinds or limit <= 0:
        return []
    ranked = []
    for source in sources:
        if not source.raw_path or Path(source.raw_path).suffix.casefold() not in {".htm", ".html"} or source.metadata.get("mock"):
            continue
        base_url = str(source.metadata.get("final_url") or source.source_url)
        base = urlparse(base_url)
        if base.scheme != "https" or not base.hostname or base.hostname.endswith(("reddit.com", "github.com", "youtube.com")):
            continue
        context = f"{source.source_title} {source.text[:12_000]}"
        for kind in kinds:
            if kind == "service_pricing" and not (re.search(r"\b(?:court report\w*|depositions?)\b", context, re.I)
                    and re.search(r"\b(?:rate sheets?|appearance fees?|per page|expedited)\b", context, re.I)):
                continue
            if kind == "plan_takeoff" and not (re.search(r"\b(?:takeoff|striping|blueprint)\b", context, re.I)
                    and publisher_artifact_passage(kind, context) == "plan_measurement"):
                continue
            parser = _LinkHTMLParser()
            try:
                parser.feed(Path(source.raw_path).read_text(encoding="utf-8", errors="ignore"))
            except (OSError, ValueError):
                continue
            for href, label in parser.links[:600]:
                try:
                    target = urlparse(urljoin(base_url, href))
                    host = (target.hostname or "").removeprefix("www.")
                    if (target.scheme != "https" or not host or "." not in host or target.username or target.password
                            or target.port not in {None, 443} or target.query or host.endswith(".local")
                            or not re.fullmatch(r"[a-z0-9.-]+", host) or re.fullmatch(r"[\d.]+", host)):
                        continue
                except ValueError:
                    continue
                url = urlunparse(target._replace(fragment=""))
                if url.rstrip("/").casefold() in exclude or is_artifact_editorial(url):
                    continue
                same_publisher = publisher_document_host(host, base.hostname)
                explicit = is_publisher_artifact(kind, url, label, target.path.replace("-", " "))
                if kind == "service_pricing" and not same_publisher and re.search(r"[/_-](?:rate-sheet|rates|pricing|rates-fees)(?:[./_-]|$)", target.path, re.I):
                    # An attributed link such as "Double D Reporting" may
                    # name the provider instead of repeating the page title.
                    explicit = explicit or bool(re.search(r"\breport\w*\b", label, re.I))
                self_product_home = (kind == "plan_takeoff" and same_publisher and not target.path.strip("/")
                                     and re.sub(r"[^a-z0-9]", "", label.casefold()) == host.split(".")[0].replace("-", ""))
                if explicit or self_product_home:
                    ranked.append((2 if explicit else 1, host, url, label, source.source_url))
    results, seen = [], set()
    for _rank, host, url, label, parent in sorted(ranked, key=lambda item: -item[0]):
        if host in seen:
            continue
        seen.add(host)
        results.append(CandidateSource(provider="crawler", url=url, title=(label or url)[:300], publisher=host,
                                       source_type="candidate", metadata={"linked_from_url": parent, "publisher_artifact_referral": True}))
        if len(results) >= limit:
            break
    return results


class _LinkHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self.contextual_links: list[tuple[str, str, str]] = []
        self._href: str | None = None
        self._label: list[str] = []
        self._heading_tag: str | None = None
        self._heading_text: list[str] = []
        self._heading = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._heading_tag = tag
            self._heading_text = []
        if tag == "a":
            self._href = dict(attrs).get("href")
            self._label = []

    def handle_data(self, data: str) -> None:
        if self._heading_tag:
            self._heading_text.append(data)
        if self._href:
            self._label.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == self._heading_tag:
            self._heading = " ".join("".join(self._heading_text).split())[:300]
            self._heading_tag = None
        if tag == "a" and self._href:
            label = " ".join("".join(self._label).split())
            self.links.append((self._href, label))
            self.contextual_links.append((self._href, label, self._heading))
            self._href = None
            self._label = []


class _ReadableHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self._chunks: list[str] = []
        self._link_href: str | None = None
        self._table_row: int | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript", "svg"}:
            self._skip += 1
            return
        if self._skip:
            return
        if tag == "a":
            self._link_href = dict(attrs).get("href")
        if tag == "tr":
            self._table_row = 0
            self._chunks.append("\n")
        elif self._table_row is not None:
            if tag in {"th", "td"}:
                if self._table_row:
                    self._chunks.append("|")
                self._table_row += 1
        elif tag in {"title", "h1", "h2", "h3", "p", "li", "button", "label", "option", "div", "section"}:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg"} and self._skip:
            self._skip -= 1
            return
        if self._skip:
            return
        if tag == "a":
            self._link_href = None
        if tag == "tr":
            self._table_row = None
            self._chunks.append("\n")
        elif self._table_row is None and tag in {"title", "h1", "h2", "h3", "p", "li", "button", "label", "option", "div", "section"}:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        value = re.sub(r"\s+", " ", data).strip()
        if not value:
            return
        if self._link_href and self._link_href.startswith(("http://", "https://")):
            value = f"{value} ({self._link_href})"
        self._chunks.append(value)

    def text(self) -> str:
        # Inline nodes such as "CIK <a>000123</a>" must remain on one line so
        # downstream extractors can keep field labels attached to their values.
        text = " ".join(self._chunks)
        text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        return re.sub(r"\n{3,}", "\n\n", text).strip()


def _curl_fetch(url: str, user_agent: str) -> tuple[bytes, str] | None:
    try:
        result = subprocess.run(
            ["curl", "--compressed", "--max-redirs", "0", "--write-out", "\n%{http_code}", "-sS", "-A", user_agent, url],
            check=False,
            capture_output=True,
            timeout=20,
        )
    except Exception:
        return None
    if result.returncode != 0 or not result.stdout:
        return None
    body, _, status = result.stdout.rpartition(b"\n")
    if not body or not re.fullmatch(rb"2\d{2}", status):
        return None
    content_type = (
        "application/pdf"
        if url.lower().endswith(".pdf")
        else "application/json"
        if url.lower().endswith((".json", ".geojson"))
        else "text/html"
    )
    return body, content_type


_BROWSER_SLOTS = BoundedSemaphore(2)


def _connect_browser(chromium):
    engine = os.getenv("CLAW_BROWSER_ENGINE", "chromium")
    if engine == "chromium":
        return chromium.launch(headless=True)
    if engine != "obscura":
        raise native.NativeError("unsupported_browser_engine")
    token = os.getenv("OBSCURA_CDP_TOKEN")
    port = os.getenv("CLAW_OBSCURA_PORT", "9222")
    if not token or not re.fullmatch(r"[0-9]{1,5}", port) or not 1 <= int(port) <= 65535:
        raise native.NativeError("invalid_obscura_config")
    # Connect directly to loopback, without HTTP discovery or a caller-provided endpoint.
    return chromium.connect_over_cdp(f"ws://127.0.0.1:{port}",
                                     headers={"Authorization": f"Bearer {token}"}, timeout=5000)


def _browser_fetch(url: str, user_agent: str, allowed_hosts: list[str]) -> tuple[bytes, str, str | None] | None:
    if _public_url_error(url, allowed_hosts):
        return None
    try:
        from playwright.sync_api import sync_playwright

        with _BROWSER_SLOTS, sync_playwright() as playwright:
            browser = _connect_browser(playwright.chromium)
            try:
                context = browser.new_context(user_agent=user_agent, service_workers="block", accept_downloads=False)
                try:
                    context.route("**/*", lambda route: route.abort()
                                  if route.request.method not in {"GET", "HEAD"}
                                  or _public_url_error(route.request.url, allowed_hosts)
                                  else route.continue_())
                    page = context.new_page()
                    response = page.goto(url, wait_until="networkidle", timeout=30000)
                    if not response or not response.ok or _public_url_error(page.url, allowed_hosts):
                        return None
                    return page.content().encode("utf-8"), "text/html", page.url
                finally:
                    context.close()
            finally:
                browser.close()
    except native.NativeError:
        raise
    except Exception:
        if os.getenv("CLAW_BROWSER_ENGINE") == "obscura":
            raise native.NativeError("obscura_unavailable") from None
        return None


def _node_fetch(url: str, user_agent: str) -> tuple[bytes, str] | None:
    script = (
        "const r=await fetch(process.argv[1],{redirect:'error',headers:{'user-agent':process.argv[2]}});"
        "if(!r.ok)process.exit(2);"
        "const b=Buffer.from(await r.arrayBuffer());process.stdout.write(b);"
    )
    try:
        result = subprocess.run(
            ["node", "--input-type=module", "-e", script, url, user_agent],
            check=False,
            capture_output=True,
            timeout=30,
        )
    except Exception:
        return None
    if result.returncode != 0 or not result.stdout:
        return None
    content_type = (
        "application/pdf"
        if url.lower().endswith(".pdf")
        else "application/json"
        if url.lower().endswith((".json", ".geojson"))
        else "text/html"
    )
    return result.stdout, content_type


def _is_youtube_url(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    return host in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        return None


def _open_url(request: Request, timeout: int):
    return build_opener(_RejectRedirects()).open(request, timeout=timeout)


def _canonical_slash_target(url: str, location: str) -> str | None:
    # Public search engines often strip the trailing slash. A retry may change
    # exactly that character, but cannot change the origin or the resource.
    if not location or any(ord(char) <= 32 or char == "\\" for char in location):
        return None
    try:
        before = urlparse(url)
        destination = urljoin(url, location)
        after = urlparse(destination)
    except ValueError:
        return None
    if before.scheme != "https" or (before.scheme, before.netloc, before.params, before.query, before.fragment) != (
        after.scheme, after.netloc, after.params, after.query, after.fragment,
    ):
        return None
    shorter = min((before.path, after.path), key=len)
    longer = max((before.path, after.path), key=len)
    if not shorter.startswith("/") or shorter.endswith("/") or longer != f"{shorter}/":
        return None
    return destination


def _open_public_document(request: Request, timeout: int):
    try:
        return _open_url(request, timeout)
    except HTTPError as exc:
        location = exc.headers.get("location", "") if exc.headers is not None else ""
        target = _canonical_slash_target(request.full_url, location) if exc.code in {301, 308} else None
        if not target:
            raise
        exc.close()
    # _open_url still rejects redirects, including on the single retry.
    return _open_url(Request(target, headers=dict(request.header_items())), timeout)


def _is_blocked_response(text: str) -> bool:
    lower = text.lower()
    blocked_markers = [
        "access denied",
        "you don't have permission to access",
        "request blocked",
        "automated access to our sites must comply",
        "request rate threshold exceeded",
        "your request originates from an undeclared automated tool",
    ]
    return any(marker in lower for marker in blocked_markers)


def _reddit_thread_id(url: str) -> str | None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"reddit.com", "www.reddit.com", "old.reddit.com"}:
        return None
    match = re.match(r"^/r/[a-z0-9_]+/comments/([a-z0-9]+)(?:/|$)", parsed.path.lower())
    return match.group(1) if match else None


def _reddit_own_paragraphs(body: object) -> list[str]:
    if not isinstance(body, str) or body.strip() in {"[removed]", "[deleted]"}:
        return []
    # Quoted Markdown can be somebody else's account. Keep uninterrupted
    # portions of the author's own text, separated by a paragraph boundary.
    return [part.strip() for part in re.split(r"(?m)^\s*>[^\n]*(?:\n|$)|\n\s*\n", body[:4000]) if part.strip()]


def _reddit_children(value: object) -> list:
    if isinstance(value, list):
        return value[:32]
    if isinstance(value, dict):
        listing = value.get("data") if isinstance(value.get("data"), dict) else value
        children = listing.get("children")
        if isinstance(children, list):
            return children[:32]
    return []


def _reddit_discussion_paragraphs(nodes: object, thread_id: str) -> list[str]:
    # Walk the reply listings supplied by the provider. This never selects a
    # per-comment URL to fetch or spends any additional source budget.
    pending = deque((item, 0) for item in _reddit_children(nodes)[:18])
    seen: set[str] = set()
    paragraphs: list[str] = []
    count = 0
    for _ in range(128):
        if not pending or count >= 32:
            break
        item, depth = pending.popleft()
        if not isinstance(item, dict):
            continue
        comment = item.get("data") if isinstance(item.get("data"), dict) else item
        permalink = comment.get("permalink")
        if isinstance(permalink, str) and permalink and _reddit_thread_id(urljoin("https://www.reddit.com", permalink)) != thread_id:
            continue
        ident = str(comment.get("id") or comment.get("name") or "").lower().removeprefix("t1_")
        if ident and ident in seen:
            continue
        if ident:
            seen.add(ident)
        if depth < 3:
            pending.extend((child, depth + 1) for child in _reddit_children(comment.get("replies")))
        author = str(comment.get("author") or "").casefold()
        if author in {"automoderator", "[deleted]"} or comment.get("stickied") is True or comment.get("collapsed") is True:
            continue
        own = _reddit_own_paragraphs(comment.get("body"))
        if own:
            count += 1
            paragraphs.extend(own)
    return paragraphs


def _drop_reason(text: str, *, raw_data: bytes | None = None, http_status: int | None = None) -> str | None:
    lower = text.lower()
    raw_lower = (raw_data or b"").lower()
    if http_status == 404 or b'data-headerstatus="404"' in raw_lower or b"data-headerstatus='404'" in raw_lower:
        return "http_404"
    if (
        "request rate threshold exceeded" in lower
        or "automated access to our sites must comply" in lower
        or "your request originates from an undeclared automated tool" in lower
    ):
        return "rate_limited"
    if not text.strip():
        return "empty_text"
    normalized = " ".join(lower.replace("’", "'").split())
    if len(normalized) <= 600 and (re.search(r"\b(?:site|website) (?:is |is currently )?(?:undergoing maintenance|under maintenance)\b",
                                            normalized)
                                   or ("maintenance mode is on" in normalized and "site will be available soon" in normalized)):
        return "maintenance_page"
    if ("complete the challenge below" in normalized and "let us know you're a real person" in normalized) or (
        "checking your browser before accessing" in normalized and "enable javascript and cookies" in normalized
    ):
        return "interstitial_response"
    if _is_blocked_response(text):
        return "blocked_response"
    if len(text.strip()) < 40:
        return "insufficient_text"
    return None


def _diagnostic(
    candidate: CandidateSource,
    *,
    status: str,
    fetch_mode: str = "http",
    http_status: int | None = None,
    final_url: str | None = None,
    content_type: str | None = None,
    bytes: int = 0,
    text_length: int = 0,
    raw_path: str | None = None,
    drop_reason: str | None = None,
    error: str | None = None,
) -> SourceFetchDiagnostic:
    return SourceFetchDiagnostic(
        candidate_id=candidate.id,
        url=candidate.url,
        title=candidate.title,
        status=status,  # type: ignore[arg-type]
        fetch_mode=fetch_mode,
        http_status=http_status,
        final_url=final_url,
        content_type=content_type,
        bytes=bytes,
        text_length=text_length,
        raw_path=raw_path,
        drop_reason=drop_reason,
        error=error,
    )
