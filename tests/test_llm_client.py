import json

import pytest

from src.catalog.llm_client import (
    ALLOWED_CHAT_MODELS,
    ChatClient,
    ConfigError,
    EXPECTED_BASE_URL,
    EXPECTED_CHAT_MODEL,
    EXPECTED_CHAT_URL,
    LLMTransportError,
    _NoRedirectHandler,
    chat_completions_url,
    client_from_env,
)
from src.telemetry.usage import canonical_usage


def make_client(transport, *, model=EXPECTED_CHAT_MODEL, **kwargs):
    # Политика задержек остаётся реальной (0.5/1.0), но sleep подменён:
    # тесты не ждут по-настоящему.
    kwargs.setdefault("sleep", lambda _delay: None)
    return ChatClient(
        api_key=kwargs.pop("api_key", "test-client-key"),
        base_url=kwargs.pop("base_url", EXPECTED_BASE_URL),
        model=model,
        transport=transport,
        **kwargs,
    )


def gateway_body(content="{}", *, model="gateway-returned-model", usage=None, extra=None):
    payload = {
        "model": model,
        "choices": [{"message": {"role": "assistant", "content": content}}],
    }
    if usage is not None:
        payload["usage"] = usage
    if extra:
        payload.update(extra)
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def test_endpoint_payload_headers_and_model_fields():
    calls = []
    raw = gateway_body(
        '{"ok": true}',
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        extra={"provider": "TestProvider", "model_version": "2026-01"},
    )

    def transport(url, headers, body, timeout):
        calls.append((url, headers, body, timeout))
        return 200, {"X-Secret-Header": "must-not-leak"}, raw

    client = make_client(transport, timeout=12.5)
    response = client.complete("system prompt", "текст клиента")

    assert len(calls) == 1
    url, headers, body, timeout = calls[0]
    assert url == "https://disputa.ru/api/llm/v1/chat/completions"
    assert url == EXPECTED_CHAT_URL
    assert url.count("/chat/completions") == 1
    assert headers["Authorization"] == "Bearer test-client-key"
    assert headers["Content-Type"] == "application/json"
    assert timeout == 12.5
    payload = json.loads(body.decode("utf-8"))
    assert payload["model"] == "gpt-6-luna"
    assert payload["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "текст клиента"},
    ]
    assert "tools" not in payload
    assert "response_format" not in payload
    assert response.content == '{"ok": true}'
    assert response.model_requested == "gpt-6-luna"
    assert response.model_returned == "gateway-returned-model"
    assert response.provider == "TestProvider"
    assert response.model_version == "2026-01"
    assert response.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    assert len(response.attempts) == 1
    attempt = response.attempts[0]
    assert attempt["attempt_index"] == 1
    assert attempt["status"] == "ok"
    assert attempt["http_status"] == 200
    assert attempt["error_code"] is None
    assert attempt["model_requested"] == "gpt-6-luna"
    assert attempt["model_returned"] == "gateway-returned-model"
    assert attempt["provider"] == "TestProvider"
    assert attempt["model_version"] == "2026-01"
    assert attempt["request_params"] == {
        "model": "gpt-6-luna",
        "message_count": 2,
        "roles": ["system", "user"],
    }
    assert attempt["potentially_billable"] is True
    # Переданные заголовки и ключ не попадают в модель ответа.
    serialized = json.dumps(attempt, ensure_ascii=False)
    assert "X-Secret-Header" not in serialized
    assert "test-client-key" not in serialized
    assert "Authorization" not in serialized


def test_all_five_allowed_models_are_used_through_fake_transport():
    expected_models = (
        "amazon/nova-micro-v1",
        "gpt-6-luna",
        "deepseek/deepseek-v4.1-flash",
        "openai/gpt-oss-20b",
        "claude-sonnet-5-5",
    )
    assert ALLOWED_CHAT_MODELS == expected_models
    assert EXPECTED_CHAT_MODEL == "gpt-6-luna"

    for model in expected_models:
        seen = []

        def transport(url, headers, body, timeout, seen=seen):
            seen.append(json.loads(body.decode("utf-8"))["model"])
            return 200, {}, gateway_body(model=f"returned::{seen[-1]}")

        client = make_client(transport, model=model)
        assert client.model == model
        response = client.complete("s", "u")
        assert seen == [model]
        assert response.model_requested == model
        assert response.model_returned == f"returned::{model}"
        assert response.attempts[0]["model_requested"] == model
        assert response.attempts[0]["request_params"]["model"] == model

    called = []

    def forbidden_transport(*args, **kwargs):
        called.append(True)
        return 200, {}, gateway_body()

    with pytest.raises(ConfigError):
        make_client(forbidden_transport, model="unknown/model")
    assert called == []


def test_unknown_provider_and_version_are_null_not_invented():
    def transport(url, headers, body, timeout):
        return 200, {}, gateway_body(extra={"provider": "", "model_version": "   "})

    response = make_client(transport).complete("s", "u")
    assert response.provider is None
    assert response.model_version is None
    assert response.attempts[0]["provider"] is None
    assert response.attempts[0]["model_version"] is None


def test_chat_completions_url_added_once():
    assert chat_completions_url("https://disputa.ru/api/llm/v1") == EXPECTED_CHAT_URL
    assert chat_completions_url("https://disputa.ru/api/llm/v1/") == EXPECTED_CHAT_URL
    assert chat_completions_url(EXPECTED_CHAT_URL) == EXPECTED_CHAT_URL


def test_no_redirects_handler_blocks_redirect():
    handler = _NoRedirectHandler()
    assert handler.redirect_request(None, None, 302, "Found", {}, "https://example.invalid") is None


@pytest.mark.parametrize(
    ("status", "code", "billable", "retryable"),
    [
        (401, "auth_error", False, False),
        (403, "auth_error", False, False),
        (400, "request_rejected", False, False),
        (404, "request_rejected", False, False),
        (302, "redirect_blocked", False, False),
    ],
)
def test_non_retryable_http_errors_are_safe_and_attempted_once(status, code, billable, retryable):
    attempts_seen = []
    sleeps = []

    def transport(url, headers, data, timeout):
        attempts_seen.append(1)
        return status, {"Set-Cookie": "secret-cookie"}, b""

    client = make_client(transport, sleep=sleeps.append)
    with pytest.raises(LLMTransportError) as excinfo:
        client.complete("s", "u")
    assert excinfo.value.code == code
    assert len(attempts_seen) == 1
    assert sleeps == []
    assert len(excinfo.value.attempts) == 1
    attempt = excinfo.value.attempts[0]
    assert attempt["status"] == "error"
    assert attempt["http_status"] == status
    assert attempt["error_code"] == code
    assert attempt["potentially_billable"] is billable
    assert "retry_delay_ms" not in attempt
    assert "secret-cookie" not in json.dumps(attempt, ensure_ascii=False)
    assert "test-client-key" not in excinfo.value.message


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (429, "rate_limited"),
        (408, "timeout"),
        (500, "provider_error"),
        (503, "provider_error"),
    ],
)
def test_retryable_http_errors_make_three_attempts_with_backoff(status, code):
    attempts_seen = []
    sleeps = []

    def transport(url, headers, data, timeout):
        attempts_seen.append(1)
        return status, {}, b""

    client = make_client(transport, sleep=sleeps.append)
    with pytest.raises(LLMTransportError) as excinfo:
        client.complete("s", "u")
    assert excinfo.value.code == code
    assert len(attempts_seen) == 3
    assert sleeps == [0.5, 1.0]
    attempts = excinfo.value.attempts
    assert [item["attempt_index"] for item in attempts] == [1, 2, 3]
    assert [item["http_status"] for item in attempts] == [status, status, status]
    assert [item["error_code"] for item in attempts] == [code, code, code]
    assert [item["retry_delay_ms"] for item in attempts[:2]] == [500.0, 1000.0]
    assert "retry_delay_ms" not in attempts[2]
    assert all(item["potentially_billable"] is True for item in attempts)
    assert all(item["model_requested"] == EXPECTED_CHAT_MODEL for item in attempts)


def test_timeout_and_connection_errors_are_wrapped_and_retried():
    sleeps = []

    def timeout_transport(url, headers, data, timeout):
        raise TimeoutError("secret? no")

    def conn_transport(url, headers, data, timeout):
        raise OSError("raw network failure")

    for transport, expected_code, billable in (
        (timeout_transport, "timeout", True),
        (conn_transport, "connection_error", False),
    ):
        seen = []

        def counted(*args, _transport=transport, _seen=seen, **kwargs):
            _seen.append(1)
            return _transport(*args, **kwargs)

        sleeps.clear()
        client = make_client(counted, sleep=sleeps.append)
        with pytest.raises(LLMTransportError) as excinfo:
            client.complete("s", "u")
        assert excinfo.value.code == expected_code
        assert "test-client-key" not in excinfo.value.message
        assert "raw network failure" not in excinfo.value.message
        assert "secret? no" not in excinfo.value.message
        assert len(seen) == 3
        assert sleeps == [0.5, 1.0]
        assert len(excinfo.value.attempts) == 3
        assert all(item["http_status"] is None for item in excinfo.value.attempts)
        assert all(item["potentially_billable"] is billable for item in excinfo.value.attempts)


def test_max_attempts_one_disables_retries_and_exponential_backoff_works():
    sleeps = []
    seen = []

    def transport(url, headers, data, timeout):
        seen.append(1)
        return 500, {}, b""

    client = make_client(transport, max_attempts=1, sleep=sleeps.append)
    with pytest.raises(LLMTransportError) as excinfo:
        client.complete("s", "u")
    assert len(seen) == 1
    assert sleeps == []
    assert len(excinfo.value.attempts) == 1

    seen.clear()
    sleeps.clear()
    client = make_client(transport, retry_backoff_seconds=0.25, sleep=sleeps.append)
    with pytest.raises(LLMTransportError):
        client.complete("s", "u")
    assert len(seen) == 3
    assert sleeps == [0.25, 0.5]


def test_invalid_gateway_json_and_missing_content_are_not_retried():
    responses = [
        b"not json",
        b'{"choices": []}',
        b'{"choices": [{"message": {}}]}',
        b"[]",
    ]
    for raw in responses:
        seen = []
        sleeps = []

        def transport(url, headers, data, timeout, raw=raw, seen=seen):
            seen.append(1)
            return 200, {}, raw

        client = make_client(transport, sleep=sleeps.append)
        with pytest.raises(LLMTransportError) as excinfo:
            client.complete("s", "u")
        assert excinfo.value.code == "invalid_gateway_json"
        assert len(seen) == 1
        assert sleeps == []
        assert len(excinfo.value.attempts) == 1
        assert excinfo.value.attempts[0]["http_status"] == 200
        assert excinfo.value.attempts[0]["error_code"] == "invalid_gateway_json"
        assert "test-client-key" not in excinfo.value.message


def test_retry_then_success_keeps_all_attempts_and_failed_attempt_usage():
    responses = [
        (
            500,
            {},
            gateway_body(
                "",
                usage={
                    "prompt_tokens": 11,
                    "completion_tokens": 2,
                    "total_tokens": 13,
                    "api_key": "must-not-be-saved",
                    "raw_response": "must-not-be-saved",
                },
            ),
        ),
        (
            200,
            {},
            gateway_body('{"ok": true}', usage={"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}),
        ),
    ]
    seen = []
    sleeps = []

    def transport(url, headers, data, timeout):
        seen.append(1)
        return responses[len(seen) - 1]

    client = make_client(transport, sleep=sleeps.append)
    response = client.complete("s", "u")
    assert len(seen) == 2
    assert sleeps == [0.5]
    assert response.content == '{"ok": true}'
    assert len(response.attempts) == 2
    first, second = response.attempts
    assert first["status"] == "error"
    assert first["http_status"] == 500
    assert first["error_code"] == "provider_error"
    assert first["potentially_billable"] is True
    assert first["retry_delay_ms"] == 500.0
    assert first["usage"] == {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13}
    assert "must-not-be-saved" not in json.dumps(response.attempts, ensure_ascii=False)
    assert second["status"] == "ok"
    assert second["attempt_index"] == 2
    assert second["usage"] == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}


def test_nested_usage_allowlist_drops_unknown_fields_and_does_not_double_count():
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 40,
        "total_tokens": 140,
        "prompt_tokens_details": {
            "cached_tokens": 60,
            "cache_creation_tokens": 5,
            "audio_tokens": 999,
            "secret": "must-not-leak",
        },
        "completion_tokens_details": {"reasoning_tokens": 20, "accepted_prediction_tokens": 7},
        "cost": 0.0042,
        "cost_details": {"upstream_inference_cost": 0.0042, "upstream_inference_prompt_cost": 0.002},
        "api_key": "must-not-leak",
        "headers": {"Authorization": "Bearer must-not-leak"},
    }

    def transport(url, headers, body, timeout):
        return 200, {}, gateway_body(usage=usage)

    response = make_client(transport).complete("s", "u")
    assert response.usage == {
        "prompt_tokens": 100,
        "completion_tokens": 40,
        "total_tokens": 140,
        "prompt_tokens_details": {"cached_tokens": 60, "cache_creation_tokens": 5},
        "completion_tokens_details": {"reasoning_tokens": 20},
        "cost": 0.0042,
        "cost_details": {"upstream_inference_cost": 0.0042, "upstream_inference_prompt_cost": 0.002},
    }
    serialized = json.dumps(response.attempts, ensure_ascii=False)
    assert "must-not-leak" not in serialized
    assert "audio_tokens" not in serialized
    assert "accepted_prediction_tokens" not in serialized

    canonical = canonical_usage(response.usage)
    assert canonical["cached_tokens"] == 60
    assert canonical["cache_creation_tokens"] == 5
    assert canonical["reasoning_tokens"] == 20
    assert canonical["prompt_tokens"] == 100
    assert canonical["completion_tokens"] == 40


def test_pre_send_attempt_limit_error_is_not_recorded_as_http_attempt():
    calls = []
    sleeps = []

    def transport(url, headers, body, timeout):
        calls.append(1)
        raise LLMTransportError(
            "http_attempt_limit_reached",
            "Достигнут лимит HTTP-попыток benchmark; запрос не отправлялся.",
            pre_send=True,
        )

    client = make_client(transport, sleep=sleeps.append)
    with pytest.raises(LLMTransportError) as excinfo:
        client.complete("s", "u")
    assert excinfo.value.code == "http_attempt_limit_reached"
    assert excinfo.value.attempts == []
    assert len(calls) == 1
    assert sleeps == []


def test_client_from_env_validation_allows_any_allowlisted_model():
    valid = {
        "OPENROUTER_API_KEY": "dummy",
        "OPENROUTER_API_URL": "https://disputa.ru/api/llm/v1",
        "CHAT_MODEL": "gpt-6-luna",
        "EMBEDDING_MODEL": "text-embedding-3-small",
    }
    client = client_from_env(valid)
    assert client._url == EXPECTED_CHAT_URL
    assert client.model == "gpt-6-luna"

    for model in ALLOWED_CHAT_MODELS:
        assert client_from_env(valid, model=model).model == model

    for broken, fragment in [
        ({**valid, "OPENROUTER_API_KEY": ""}, "OPENROUTER_API_KEY"),
        ({**valid, "OPENROUTER_API_URL": "https://other.example/v1"}, "OPENROUTER_API_URL"),
        ({**valid, "CHAT_MODEL": "another-model"}, "CHAT_MODEL"),
        ({**valid, "CHAT_MODEL": ""}, "CHAT_MODEL"),
        ({**valid, "OPENROUTER_API_URL": ""}, "OPENROUTER_API_URL"),
    ]:
        with pytest.raises(ConfigError) as excinfo:
            client_from_env(broken)
        assert fragment in str(excinfo.value)
        assert "dummy" not in str(excinfo.value)

    with pytest.raises(ConfigError):
        client_from_env(valid, model="another-model")
