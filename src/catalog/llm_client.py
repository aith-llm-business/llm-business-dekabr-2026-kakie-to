"""Клиент OpenAI Chat Completions для шлюза Disputa/OpenRouter (только stdlib)."""

from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

EXPECTED_BASE_URL = "https://disputa.ru/api/llm/v1"
EXPECTED_CHAT_MODEL = "gpt-6-luna"
EXPECTED_CHAT_URL = EXPECTED_BASE_URL + "/chat/completions"
DEFAULT_TIMEOUT_SECONDS = 60.0


class ConfigError(Exception):
    """Ошибка конфигурации приложения до сетевого вызова."""


class LLMTransportError(Exception):
    """Безопасная ошибка связи, авторизации или формата ответа шлюза."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class LLMResponse:
    content: str
    model_requested: str
    model_returned: str | None = None
    usage: dict[str, Any] | None = field(default=None)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


def chat_completions_url(base_url: str) -> str:
    base = (base_url or "").strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def _safe_usage(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    safe: dict[str, Any] = {}
    for key, item in value.items():
        if isinstance(key, str) and isinstance(item, (int, float)) and not isinstance(item, bool):
            safe[key] = item
    return safe or None


def _default_transport(url: str, headers: dict[str, str], body: bytes, timeout: float):
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    opener = urllib.request.build_opener(_NoRedirectHandler(), urllib.request.HTTPSHandler())
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status, {}, response.read()
    except urllib.error.HTTPError as exc:
        try:
            exc.close()
        except Exception:
            pass
        return exc.code, {}, b""
    except (socket.timeout, TimeoutError):
        raise LLMTransportError("timeout", "Таймаут запроса к LLM-шлюзу.")
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (socket.timeout, TimeoutError)):
            raise LLMTransportError("timeout", "Таймаут запроса к LLM-шлюзу.")
        raise LLMTransportError("connection_error", "Не удалось подключиться к LLM-шлюзу.")
    except OSError:
        raise LLMTransportError("connection_error", "Не удалось подключиться к LLM-шлюзу.")


class ChatClient:
    """Один запрос Chat Completions без повторов и редиректов."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        transport: Callable[[str, dict[str, str], bytes, float], tuple[int, dict[str, str], bytes]] | None = None,
    ):
        self._api_key = api_key
        self._url = chat_completions_url(base_url)
        self._model = model
        self._timeout = timeout
        self._transport = transport or _default_transport

    def complete(self, system_prompt: str, user_text: str) -> LLMResponse:
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        try:
            status, _resp_headers, resp_body = self._transport(self._url, headers, body, self._timeout)
        except LLMTransportError:
            raise
        except (socket.timeout, TimeoutError):
            raise LLMTransportError("timeout", "Таймаут запроса к LLM-шлюзу.")
        except Exception:
            raise LLMTransportError("connection_error", "Ошибка соединения с LLM-шлюзом.")

        if status == 401:
            raise LLMTransportError("auth_error", "Ошибка авторизации LLM-шлюза (HTTP 401). Проверьте OPENROUTER_API_KEY.")
        if status == 429:
            raise LLMTransportError("rate_limited", "Превышен лимит запросов LLM-шлюза (HTTP 429). Повторите позже.")
        if 300 <= status < 400:
            raise LLMTransportError("redirect_blocked", f"LLM-шлюз вернул редирект (HTTP {status}); редиректы запрещены.")
        if status in (400, 404):
            raise LLMTransportError("request_rejected", f"LLM-шлюз отклонил запрос или модель недоступна (HTTP {status}).")
        if status >= 500:
            raise LLMTransportError("provider_error", f"Ошибка провайдера LLM (HTTP {status}).")
        if status != 200:
            raise LLMTransportError("provider_error", f"Неожиданный статус LLM-шлюза (HTTP {status}).")

        try:
            data = json.loads(resp_body.decode("utf-8"))
        except Exception:
            raise LLMTransportError("invalid_gateway_json", "LLM-шлюз вернул невалидный JSON.")
        if not isinstance(data, dict):
            raise LLMTransportError("invalid_gateway_json", "LLM-шлюз вернул JSON неожиданного формата.")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMTransportError("invalid_gateway_json", "В ответе LLM-шлюза нет choices.")
        first = choices[0]
        if not isinstance(first, dict):
            raise LLMTransportError("invalid_gateway_json", "В ответе LLM-шлюза некорректный choice.")
        message = first.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise LLMTransportError("invalid_gateway_json", "В ответе LLM-шлюза нет текстового content.")
        returned_model = data.get("model") if isinstance(data.get("model"), str) else None
        return LLMResponse(
            content=message["content"],
            model_requested=self._model,
            model_returned=returned_model,
            usage=_safe_usage(data.get("usage")),
        )


def client_from_env(env: Mapping[str, str]) -> ChatClient:
    api_key = (env.get("OPENROUTER_API_KEY") or "").strip()
    base_url = (env.get("OPENROUTER_API_URL") or "").strip().rstrip("/")
    model = (env.get("CHAT_MODEL") or "").strip()

    if not api_key:
        raise ConfigError("Не задан OPENROUTER_API_KEY. Укажите ключ в локальном .env или переменных среды.")
    if not base_url:
        raise ConfigError(f"Не задан OPENROUTER_API_URL. Ожидается {EXPECTED_BASE_URL}.")
    if base_url != EXPECTED_BASE_URL:
        raise ConfigError(f"OPENROUTER_API_URL не совпадает с ожидаемым {EXPECTED_BASE_URL}.")
    if not model:
        raise ConfigError(f"Не задан CHAT_MODEL. Ожидается {EXPECTED_CHAT_MODEL}.")
    if model != EXPECTED_CHAT_MODEL:
        raise ConfigError(f"CHAT_MODEL должен быть {EXPECTED_CHAT_MODEL}.")
    return ChatClient(api_key=api_key, base_url=base_url, model=model)


def load_client_from_env() -> ChatClient:
    """Загружает .env и создаёт клиент. Вызывается только для --smoke/--live."""
    from dotenv import load_dotenv

    load_dotenv(override=False)
    return client_from_env(os.environ)
