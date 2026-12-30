from __future__ import annotations

import os

from llm_claw.config import Settings
from llm_claw.models import ProviderName
from llm_claw.providers.llm_disabled import DisabledLLMProvider
from llm_claw.providers.gemini import GeminiProvider
from llm_claw.providers.mock import MockProvider
from llm_claw.providers.openai_web_search import OpenAIWebSearchProvider
from llm_claw.providers.search_api import PerplexitySearchProvider, SearchAPIProvider
from llm_claw.providers.aisa_reddit import AIsaRedditProvider
from llm_claw.providers.aisa_twitter import AIsaTwitterProvider
from llm_claw.providers.aisa_apollo_people import AIsaApolloPeopleProvider
from llm_claw.providers.aisa_tavily import AIsaTavilyProvider
from llm_claw.providers.aisa_exa import AIsaExaProvider
from llm_claw.providers.aisa_scholar import AIsaScholarProvider
from llm_claw.providers.github import GitHubProvider
from llm_claw.providers.hacker_news import HackerNewsProvider
from llm_claw.providers.stack_exchange import StackExchangeProvider


def build_provider(name: ProviderName, settings: Settings):
    if name == "mock":
        if not settings.simulation:
            raise ValueError("simulation_disabled")
        return MockProvider()
    if name == "search_api":
        return SearchAPIProvider(settings)
    if name == "aisa_reddit":
        return AIsaRedditProvider(settings)
    if name == "aisa_twitter":
        return AIsaTwitterProvider(settings)
    if name == "aisa_apollo_people":
        return AIsaApolloPeopleProvider(settings)
    if name == "aisa_tavily":
        return AIsaTavilyProvider(settings)
    if name == "aisa_exa":
        return AIsaExaProvider(settings)
    if name == "aisa_scholar":
        return AIsaScholarProvider(settings)
    if name == "github":
        return GitHubProvider(settings)
    if name == "hacker_news":
        return HackerNewsProvider(settings)
    if name == "stack_exchange":
        return StackExchangeProvider(settings)
    if name == "gemini":
        return GeminiProvider(settings)
    if name == "claude":
        return DisabledLLMProvider(name, settings, "Claude is a strict-mode verifier, not a discovery source")
    if name == "perplexity":
        return PerplexitySearchProvider(settings)
    if name == "openai_web_search":
        return OpenAIWebSearchProvider(settings)
    if name == "government_api":
        return DisabledLLMProvider(name, settings, "government API configuration")
    if name == "crawler":
        return DisabledLLMProvider(name, settings, "crawler is invoked after source discovery")
    raise ValueError(f"Unknown provider: {name}")


def list_provider_statuses(settings: Settings) -> list[dict[str, str | bool]]:
    providers: list[ProviderName] = [
        "mock",
        "search_api",
        "aisa_reddit",
        "aisa_twitter",
        "aisa_apollo_people",
        "aisa_tavily",
        "aisa_exa",
        "aisa_scholar",
        "aisa_jina_rerank",
        "aisa_similarweb",
        "github",
        "hacker_news",
        "stack_exchange",
        "crawler",
        "claude",
        "gemini",
        "perplexity",
        "openai_web_search",
        "government_api",
    ]
    statuses = []
    for provider in providers:
        enabled = provider in settings.provider_allowlist
        configured = {
            "mock": settings.simulation,
            "search_api": bool(settings.search_api_key),
            "aisa_reddit": bool(settings.aisa_api_key),
            "aisa_twitter": bool(settings.aisa_api_key),
            "aisa_apollo_people": bool(settings.aisa_api_key),
            "aisa_tavily": bool(settings.aisa_api_key),
            "aisa_exa": bool(settings.aisa_api_key),
            "aisa_scholar": bool(settings.aisa_api_key),
            "aisa_jina_rerank": bool(settings.aisa_api_key),
            "aisa_similarweb": bool(settings.aisa_api_key),
            "github": True,
            "hacker_news": True,
            "stack_exchange": True,
            "crawler": True,
            "claude": bool(settings.anthropic_api_key and os.getenv("CLAW_VERIFIER_MODEL", "").strip()),
            "gemini": bool(settings.gemini_api_key),
            "perplexity": bool(settings.perplexity_api_key),
            "openai_web_search": bool(settings.openai_api_key),
            "government_api": False,
        }[provider]
        statuses.append({"provider": provider, "enabled": enabled, "configured": configured})
    return statuses
