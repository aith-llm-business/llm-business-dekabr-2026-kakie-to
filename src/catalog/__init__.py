"""Публичный интерфейс модуля подбора вычислительной части ПК."""

from .extract import (
    ExtractionError,
    MODEL_AMBIGUITY_CODES,
    MODEL_WARNING_CODES,
    PROFILE_FIELDS,
    parse_query,
    parse_response_text,
    validate_profile,
)
from .llm_client import (
    ChatClient,
    ConfigError,
    EXPECTED_BASE_URL,
    EXPECTED_CHAT_MODEL,
    EXPECTED_CHAT_URL,
    LLMResponse,
    LLMTransportError,
    chat_completions_url,
    client_from_env,
    load_client_from_env,
)
from .prompt import PROMPT_VERSION, SYSTEM_PROMPT
from .retrieve import (
    CatalogDataError,
    IGPU_GAMING_WARNING,
    MAX_RESULTS,
    RESERVE_RUB,
    build_context,
    load_catalog,
    retrieve,
    validate_catalog,
)

__all__ = [
    "CatalogDataError",
    "ChatClient",
    "ConfigError",
    "EXPECTED_BASE_URL",
    "EXPECTED_CHAT_MODEL",
    "EXPECTED_CHAT_URL",
    "ExtractionError",
    "IGPU_GAMING_WARNING",
    "LLMResponse",
    "LLMTransportError",
    "MAX_RESULTS",
    "MODEL_AMBIGUITY_CODES",
    "MODEL_WARNING_CODES",
    "PROFILE_FIELDS",
    "PROMPT_VERSION",
    "RESERVE_RUB",
    "SYSTEM_PROMPT",
    "build_context",
    "chat_completions_url",
    "client_from_env",
    "load_catalog",
    "load_client_from_env",
    "parse_query",
    "parse_response_text",
    "retrieve",
    "validate_catalog",
    "validate_profile",
]
