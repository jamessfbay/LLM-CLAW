import json
from pathlib import Path

from llm_claw.config import Settings
from llm_claw.models import AcquisitionTask, PlannedQuery
from llm_claw.providers.openai_web_search import OpenAIWebSearchProvider, _build_prompt
from llm_claw.providers.router import ProviderRouter


def test_openai_provider_disables_without_key(tmp_path: Path) -> None:
    settings = Settings(workspace=tmp_path, openai_api_key=None)
    provider = OpenAIWebSearchProvider(settings)

    assert provider.available() is False
    assert "openai_web_search" in ProviderRouter(settings).select_providers(
        AcquisitionTask.model_validate(
            {
                "entity": {"project_name": "Example"},
                "data_needed": ["current status"],
                "provider_policy": {"allowed_providers": ["openai_web_search", "crawler"]},
            }
        )
    )


def test_openai_provider_records_bounded_model_usage(tmp_path: Path) -> None:
    settings = Settings(workspace=tmp_path, openai_api_key="test-key", openai_model="gpt-test")
    provider = OpenAIWebSearchProvider(settings)
    provider._responses_request = lambda prompt: {  # type: ignore[method-assign]
        "output_text": "[]",
        "usage": {"input_tokens": 90, "output_tokens": 10, "total_tokens": 100},
    }
    task = AcquisitionTask.model_validate(
        {"entity": {"name": "Example"}, "data_needed": ["current status"]}
    )

    _, trace = provider.discover(
        task,
        PlannedQuery(text="Example status", data_need="current status"),
    )

    assert trace.model == "gpt-test"
    assert trace.prompt_version == "source-discovery/2"
    assert trace.usage == {"input_tokens": 90, "output_tokens": 10, "total_tokens": 100}


def test_explicit_discussion_query_asks_for_recorded_actions_not_documentation() -> None:
    operator = 'inventory reorder operator discussion: "I tried" OR "had to"'
    docs = "vocal notation product feature manual filetype:pdf"
    task = AcquisitionTask.model_validate({
        "entity": {"name": "Two different workflows"}, "data_needed": [operator, docs],
        "source_policy": {"discussion_queries": [operator]},
    })
    prompt = _build_prompt(task, PlannedQuery(text=operator, data_need=operator))
    assert operator in prompt and docs not in prompt
    assert "actually tried or used and what happened" in prompt and "original thread" in prompt
    assert "official or high-quality candidate source pages" in _build_prompt(task, PlannedQuery(text=docs, data_need=docs))


def test_primary_document_search_only_accepts_urls_returned_by_the_search_tool(tmp_path: Path, monkeypatch) -> None:
    from llm_claw.providers import openai_web_search

    provider = OpenAIWebSearchProvider(Settings(workspace=tmp_path, openai_api_key="test"))
    docs = "dispatch route capacity candidate appointment reschedule product guide"
    other = 'dispatch operator discussion: "I tried"'
    task = AcquisitionTask.model_validate({
        "entity": {"name": "Dispatch", "metadata": {"topic": "Small field service firms"}},
        "data_needed": [other, docs],
        "source_policy": {"primary_document_queries": [docs]},
    })
    primary = "https://help.maker.example/en/articles/dispatch-limits"
    cited = "https://docs.maker.example/routes"
    fabricated = "https://docs.maker.example/secret-capability"
    payload = {"output": [
        {"type": "web_search_call", "status": "completed", "action": {"sources": [{"type": "url", "url": primary}]}},
        {"type": "web_search_call", "status": "failed", "action": {"sources": [{"url": fabricated}]}},
        {"type": "message", "content": [{"type": "output_text", "text": json.dumps([
            {"url": fabricated}, {"url": primary + "#close"}, {"url": cited}, {"url": cited + "?other=1"},
        ]), "annotations": [{"type": "url_citation", "url": cited}, {"type": "irrelevant", "url": fabricated}]}]},
    ]}
    requests = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps(payload).encode("utf-8")

    def urlopen(request, **_):
        requests.append(json.loads(request.data))
        return Response()

    monkeypatch.setattr(openai_web_search, "urlopen", urlopen)
    candidates, trace = provider.discover(task, PlannedQuery(text=docs, data_need=docs))
    assert trace.prompt_version == "source-original-document/1"
    assert requests[0]["include"] == ["web_search_call.action.sources"]
    assert requests[0]["tool_choice"] == "required"
    assert other not in requests[0]["input"] and "the exact original page" in requests[0]["input"]
    assert [item.url for item in candidates] == [primary + "#close", cited]
    assert all(item.metadata["web_search_url_verified"] for item in candidates)
