"""Клиент OpenAI Chat Completions для шлюза Disputa/OpenRouter (только stdlib).

Политика повторов зафиксирована в коде и документации:
- максимум 3 HTTP-попытки на один логический LLM-вызов (2 повтора);
- повторяются только timeout, ошибка соединения, HTTP 408/429 и 5xx;
- 401/403/400/404, редиректы и невалидный JSON не повторяются;
- задержка перед повтором: 0.5 с, затем 1.0 с (экспоненциально с потолком);
- редиректы запрещены, ключ передаётся только в Authorization и не логируется.
"""

from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from src.telemetry.usage import attempt_is_potentially_billable, safe_usage

EXPECTED_BASE_URL = "https://disputa.ru/api/llm/v1"
EXPECTED_CHAT_MODEL = "gpt-6-luna"
EXPECTED_CHAT_URL = EXPECTED_BASE_URL + "/chat/completions"
ALLOWED_CHAT_MODELS = (
    "amazon/nova-micro-v1",
    "gpt-6-luna",
    "deepseek/deepseek-v4.1-flash",
    "openai/gpt-oss-20b",
    "claude-sonnet-5-5",
)
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_RETRY_BACKOFF_SECONDS: tuple[float, ...] = (0.5, 1.0)
RETRYABLE_CODES = frozenset({"timeout", "connection_error", "rate_limited", "provider_error"})


class ConfigError(Exception):
    """Ошибка конфигурации приложения до сетевого вызова."""


class LLMTransportError(Exception):
    """Безопасная ошибка связи, авторизации или формата ответа шлюза."""

    def __init__(
        self,
        code: str,
        message: str,
        attempts: list[dict[str, Any]] | None = None,
        *,
        pre_send: bool = False,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.attempts = list(attempts or [])
        self.pre_send = pre_send


@dataclass
class LLMResponse:
    content: str
    model_requested: str
    model_returned: str | None = None
    usage: dict[str, Any] | None = field(default=None)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    provider: str | None = None
    model_version: str | None = None


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


def chat_completions_url(base_url: str) -> str:
    base = (base_url or "").strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def _safe_usage(value: Any) -> dict[str, Any] | None:
    """Совместимая обёртка над allowlist-извлечением usage."""
    return safe_usage(value)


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


def _safe_optional_string(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _parse_gateway_dict(body: bytes | None) -> dict[str, Any] | None:
    if not isinstance(body, (bytes, bytearray)) or not body:
        return None
    try:
        data = json.loads(body.decode("utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _retry_delay(backoff: float | tuple[float, ...] | list[float], retry_index: int) -> float:
    if isinstance(backoff, (tuple, list)):
        if not backoff:
            return 0.0
        return max(0.0, float(backoff[min(retry_index, len(backoff) - 1)]))
    return max(0.0, float(backoff) * (2**retry_index))


def _is_retryable(code: str, status: int | None) -> bool:
    # 401/403/400/404/редиректы и невалидный JSON не повторяются, даже если
    # внутренний код ошибки совпадает с сетевым.
    if status is not None:
        if 300 <= status < 400:
            return False
        if 400 <= status < 500 and status not in (408, 429):
            return False
    if code == "invalid_gateway_json":
        return False
    if code in RETRYABLE_CODES:
        return True
    if status in (408, 429) or (status is not None and status >= 500):
        return True
    return False


class ChatClient:
    """Один выбор модели на клиент; повторы только по явной безопасной политике."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        transport: Callable[[str, dict[str, str], bytes, float], tuple[int, dict[str, str], bytes]] | None = None,
        *,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        retry_backoff_seconds: float | tuple[float, ...] | list[float] = DEFAULT_RETRY_BACKOFF_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
        timer: Callable[[], float] = time.perf_counter,
    ):
        if model not in ALLOWED_CHAT_MODELS:
            raise ConfigError(
                "CHAT_MODEL не входит в разрешённый список моделей: " + ", ".join(ALLOWED_CHAT_MODELS) + "."
            )
        if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or max_attempts < 1:
            raise ConfigError("max_attempts должно быть целым числом не меньше 1.")
        self._api_key = api_key
        self._url = chat_completions_url(base_url)
        self._model = model
        self._timeout = timeout
        self._transport = transport or _default_transport
        self._max_attempts = max_attempts
        self._retry_backoff_seconds = retry_backoff_seconds
        self._sleep = sleep
        self._timer = timer

    @property
    def model(self) -> str:
        return self._model

    @property
    def max_attempts(self) -> int:
        return self._max_attempts

    def _attempt_record(
        self,
        *,
        index: int,
        started: float,
        status: str,
        http_status: int | None,
        error_code: str | None,
        data: dict[str, Any] | None,
        request_params: dict[str, Any],
        retry_delay_ms: float | None = None,
    ) -> dict[str, Any]:
        usage = safe_usage(data.get("usage")) if isinstance(data, dict) else None
        record: dict[str, Any] = {
            "attempt_index": index,
            "status": status,
            "http_status": http_status,
            "error_code": error_code,
            "duration_ms": round(max(0.0, self._timer() - started) * 1000, 3),
            "usage": usage,
            "model_requested": self._model,
            "model_returned": _safe_optional_string(data.get("model")) if isinstance(data, dict) else None,
            "provider": _safe_optional_string(data.get("provider")) if isinstance(data, dict) else None,
            "model_version": _safe_optional_string(data.get("model_version")) if isinstance(data, dict) else None,
            "request_params": dict(request_params),
            "potentially_billable": attempt_is_potentially_billable(http_status, error_code),
        }
        if retry_delay_ms is not None:
            record["retry_delay_ms"] = retry_delay_ms
        return record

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
        request_params = {
            "model": self._model,
            "message_count": len(payload["messages"]),
            "roles": ["system", "user"],
        }
        attempts: list[dict[str, Any]] = []
        last_code = "provider_error"
        last_message = "Ошибка обращения к LLM-шлюзу."

        for attempt_index in range(1, self._max_attempts + 1):
            started = self._timer()
            http_status: int | None = None
            data: dict[str, Any] | None = None
            code: str | None = None
            message: str | None = None

            try:
                http_status, _resp_headers, resp_body = self._transport(
                    self._url, headers, body, self._timeout
                )
                if isinstance(http_status, bool) or not isinstance(http_status, int):
                    code = "provider_error"
                    message = "LLM-шлюз вернул некорректный HTTP-статус."
                    http_status = None
                else:
                    data = _parse_gateway_dict(resp_body)
                    if http_status in (401, 403):
                        code = "auth_error"
                        message = (
                            f"Ошибка авторизации LLM-шлюза (HTTP {http_status}). "
                            "Проверьте OPENROUTER_API_KEY и доступ к модели."
                        )
                    elif http_status == 429:
                        code = "rate_limited"
                        message = "Превышен лимит запросов LLM-шлюза (HTTP 429). Повторите позже."
                    elif 300 <= http_status < 400:
                        code = "redirect_blocked"
                        message = f"LLM-шлюз вернул редирект (HTTP {http_status}); редиректы запрещены."
                    elif http_status in (400, 404):
                        code = "request_rejected"
                        message = f"LLM-шлюз отклонил запрос или модель недоступна (HTTP {http_status})."
                    elif http_status == 408:
                        code = "timeout"
                        message = "LLM-шлюз сообщил о таймауте запроса (HTTP 408)."
                    elif http_status >= 500:
                        code = "provider_error"
                        message = f"Ошибка провайдера LLM (HTTP {http_status})."
                    elif http_status != 200:
                        code = "provider_error"
                        message = f"Неожиданный статус LLM-шлюза (HTTP {http_status})."
                    else:
                        if data is None:
                            code = "invalid_gateway_json"
                            message = "LLM-шлюз вернул невалидный JSON."
                        else:
                            choices = data.get("choices")
                            if not isinstance(choices, list) or not choices:
                                code = "invalid_gateway_json"
                                message = "В ответе LLM-шлюза нет choices."
                            elif not isinstance(choices[0], dict):
                                code = "invalid_gateway_json"
                                message = "В ответе LLM-шлюза некорректный choice."
                            else:
                                msg = choices[0].get("message")
                                if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
                                    code = "invalid_gateway_json"
                                    message = "В ответе LLM-шлюза нет текстового content."
            except LLMTransportError as exc:
                if getattr(exc, "pre_send", False) or exc.code == "http_attempt_limit_reached":
                    # Лимит HTTP-попыток срабатывает до отправки запроса:
                    # такая попытка не является HTTP-попыткой и не тарифицируется.
                    raise LLMTransportError(exc.code, exc.message, attempts=attempts) from exc
                code = exc.code
                message = exc.message
                data = None
            except (socket.timeout, TimeoutError):
                code = "timeout"
                message = "Таймаут запроса к LLM-шлюзу."
                data = None
            except Exception:
                code = "connection_error"
                message = "Ошибка соединения с LLM-шлюзом."
                data = None

            if code is None and data is not None:
                usage = safe_usage(data.get("usage"))
                attempt = self._attempt_record(
                    index=attempt_index,
                    started=started,
                    status="ok",
                    http_status=http_status,
                    error_code=None,
                    data=data,
                    request_params=request_params,
                )
                attempts.append(attempt)
                message_data = data["choices"][0]["message"]
                return LLMResponse(
                    content=message_data["content"],
                    model_requested=self._model,
                    model_returned=attempt["model_returned"],
                    usage=usage,
                    attempts=attempts,
                    provider=attempt["provider"],
                    model_version=attempt["model_version"],
                )

            last_code = code or "provider_error"
            last_message = message or "Ошибка обращения к LLM-шлюзу."
            retryable = _is_retryable(last_code, http_status)
            delay = _retry_delay(self._retry_backoff_seconds, attempt_index - 1) if (retryable and attempt_index < self._max_attempts) else None
            attempt = self._attempt_record(
                index=attempt_index,
                started=started,
                status="error",
                http_status=http_status,
                error_code=last_code,
                data=data,
                request_params=request_params,
                retry_delay_ms=round(delay * 1000, 3) if delay is not None else None,
            )
            attempts.append(attempt)
            if delay is not None:
                self._sleep(delay)
                continue
            raise LLMTransportError(last_code, last_message, attempts=attempts)

        raise LLMTransportError(last_code, last_message, attempts=attempts)  # pragma: no cover


def client_from_env(env: Mapping[str, str], *, model: str | None = None) -> ChatClient:
    api_key = (env.get("OPENROUTER_API_KEY") or "").strip()
    base_url = (env.get("OPENROUTER_API_URL") or "").strip().rstrip("/")
    selected_model = (model if model is not None else (env.get("CHAT_MODEL") or "")).strip()

    if not api_key:
        raise ConfigError("Не задан OPENROUTER_API_KEY. Укажите ключ в локальном .env или переменных среды.")
    if not base_url:
        raise ConfigError(f"Не задан OPENROUTER_API_URL. Ожидается {EXPECTED_BASE_URL}.")
    if base_url != EXPECTED_BASE_URL:
        raise ConfigError(f"OPENROUTER_API_URL не совпадает с ожидаемым {EXPECTED_BASE_URL}.")
    if not selected_model:
        raise ConfigError(f"Не задан CHAT_MODEL. Ожидается одна из разрешённых моделей: {', '.join(ALLOWED_CHAT_MODELS)}.")
    if selected_model not in ALLOWED_CHAT_MODELS:
        raise ConfigError(
            "CHAT_MODEL не входит в разрешённый список моделей: " + ", ".join(ALLOWED_CHAT_MODELS) + "."
        )
    return ChatClient(api_key=api_key, base_url=base_url, model=selected_model)


def load_client_from_env() -> ChatClient:
    """Загружает .env и создаёт клиент. Вызывается только для реальных вызовов."""
    from dotenv import load_dotenv

    load_dotenv(override=False)
    return client_from_env(os.environ)
