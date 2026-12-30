import io
import json
from types import SimpleNamespace

import pytest

from llm_claw.config import Settings
from llm_claw.models import AcquisitionTask, PlannedQuery
from llm_claw.providers import search_api


@pytest.mark.parametrize("provider,field,urlfield,method", [
    (search_api.SearchAPIProvider, "organic_results", "link", "GET"),
    (search_api.PerplexitySearchProvider, "results", "url", "POST"),
])
def test_provider_returns_only_safe_candidate_links(tmp_path, monkeypatch, provider, field, urlfield, method):
    task = AcquisitionTask.model_validate({"entity":{"project_name":"City"}, "data_needed":["planning"]})
    query = PlannedQuery(text="City planning", data_need="planning")
    settings = Settings(workspace=tmp_path, search_api_key="secret", perplexity_api_key="secret")
    body = {field: [{urlfield: link, "snippet":"not evidence"} for link in
                    ["http://untrusted.test", "https://credential@other.test", "https://example.test"]]}
    def respond(request, timeout):
        assert request.get_method() == method
        assert request.get_header("Authorization") == "Bearer secret"
        assert "secret" not in request.full_url
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(search_api, "build_opener", lambda *_args: SimpleNamespace(open=respond))
    candidates, trace = provider(settings).discover(task, query)
    assert [c.url for c in candidates] == ["https://example.test"]
    assert not candidates[0].snippet
    assert len(trace.receipt["response_sha256"]) == 64
    assert "secret" not in trace.model_dump_json()
    body.clear()
    candidates, trace = provider(settings).discover(task, query)
    assert not candidates and trace.status == "error"
