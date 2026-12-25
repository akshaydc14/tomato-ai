from collections.abc import Mapping

import httpx

from app.config import Settings
from app.providers.base import ProviderAdapter
from app.providers.openai_compat import OpenAICompatProvider

GROQ_PROVIDER = "groq"
GEMINI_PROVIDER = "gemini"

MODEL_REGISTRY = {
    "openai/gpt-oss-120b": GROQ_PROVIDER,
    "gemini-3.5-flash-lite": GEMINI_PROVIDER,
}

EVAL_PROVIDERS = [GROQ_PROVIDER, GEMINI_PROVIDER]


def create_provider_registry(
    client: httpx.AsyncClient,
    settings: Settings,
    provider_override: ProviderAdapter | None = None,
) -> dict[str, ProviderAdapter]:
    providers = {
        GROQ_PROVIDER: OpenAICompatProvider(
            client, settings.gateway_base_url, settings.gateway_api_key
        ),
        GEMINI_PROVIDER: OpenAICompatProvider(
            client,
            settings.gemini_base_url,
            settings.gemini_api_key,
            normalize_gemini_stream=True,
        ),
    }
    if provider_override is not None:
        if settings.gateway_provider_name not in providers:
            raise ValueError(f"Unknown default provider: {settings.gateway_provider_name}")
        providers[settings.gateway_provider_name] = provider_override
    return providers


def select_provider_route(
    requested_model: str | None,
    settings: Settings,
    providers: Mapping[str, ProviderAdapter],
) -> tuple[str, str, ProviderAdapter]:
    normalized_model = (requested_model or "").strip()
    if not normalized_model or normalized_model.lower() == "auto":
        selected_model = settings.gateway_default_model
        provider_name = settings.gateway_provider_name
    else:
        model_registry = {
            **MODEL_REGISTRY,
            settings.gemini_default_model: GEMINI_PROVIDER,
        }
        provider_name = model_registry.get(normalized_model, "")
        if provider_name:
            selected_model = normalized_model
        else:
            selected_model = settings.gateway_default_model
            provider_name = settings.gateway_provider_name

    try:
        return selected_model, provider_name, providers[provider_name]
    except KeyError as exc:
        raise ValueError(f"Unknown default provider: {provider_name}") from exc


def eval_provider_response() -> dict[str, list[str]]:
    return {"providers": EVAL_PROVIDERS}
