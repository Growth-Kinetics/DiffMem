# CAPABILITY: Named presets for OpenAI-compatible LLM providers.
# INPUTS: LLM_PROVIDER env var (default: openrouter).
# OUTPUTS: base_url and API key for the writer, consolidator and retrieval agents.
# CONSTRAINTS: Unset LLM_PROVIDER keeps the original OpenRouter behaviour.

import os
from typing import Dict, Optional

DEFAULT_PROVIDER = "openrouter"

PROVIDERS: Dict[str, Dict[str, str]] = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
    },
    "cerebras": {
        "base_url": "https://api.cerebras.ai/v1",
        "api_key_env": "CEREBRAS_API_KEY",
    },
    "aimlapi": {
        "base_url": "https://api.aimlapi.com/v1",
        "api_key_env": "AIMLAPI_API_KEY",
    },
}


def provider_name() -> str:
    """Active provider for writer/consolidator/retrieval, from LLM_PROVIDER."""
    name = (os.getenv("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    if name not in PROVIDERS:
        raise ValueError(
            f"Unknown LLM_PROVIDER '{name}'. Supported: {', '.join(PROVIDERS)}"
        )
    return name


def provider_config(name: Optional[str] = None) -> Dict[str, str]:
    """Preset (base_url, api_key_env) for `name`, or for the active provider."""
    return PROVIDERS[name or provider_name()]


def provider_base_url() -> str:
    return provider_config()["base_url"]


def provider_api_key_env() -> str:
    return provider_config()["api_key_env"]


def provider_api_key() -> Optional[str]:
    return os.getenv(provider_api_key_env())
