import json

import pytest

from src.catalog.llm_client import (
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


def test_endpoint_payload_headers_and_model_fields():
    calls = []
    raw = json.dumps(
        {
            "model": "gateway-returned-model",
            "choices": [{"message": {"role": "assistant", "content": '{"ok": true}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
    ).encode("utf-8")

    def transport(url, headers, body, timeout):
        calls.append((url, headers, body, timeout))
        return 200, {}, raw

    client = ChatClient(
        api_key="dummy-test-key",
        base_url=EXPECTED_BASE_URL + "/",
        model=EXPECTED_CHAT_MODEL,
        timeout=12.5,
        transport=transport,
    )
    response = client.complete("system prompt", "текст клиента")

    assert len(calls) == 1
    url, headers, body, timeout = calls[0]
    assert url == "https://disputa.ru/api/llm/v1/chat/completions"
    assert url == EXPECTED_CHAT_URL
    assert url.count("/chat/completions") == 1
    assert headers["Authorization"] == "Bearer dummy-test-key"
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
    assert response.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def test_chat_completions_url_added_once():
    assert chat_completions_url("https://disputa.ru/api/llm/v1") == EXPECTED_CHAT_URL
    assert chat_completions_url("https://disputa.ru/api/llm/v1/") == EXPECTED_CHAT_URL
    assert chat_completions_url(EXPECTED_CHAT_URL) == EXPECTED_CHAT_URL


def test_no_redirects_handler_blocks_redirect():
    handler = _NoRedirectHandler()
    assert handler.redirect_request(None, None, 302, "Found", {}, "https://example.invalid") is None


@pytest.mark.parametrize(
    ("status", "body", "code"),
    [
        (401, b"", "auth_error"),
        (429, b"", "rate_limited"),
        (302, b"", "redirect_blocked"),
        (404, b"", "request_rejected"),
        (500, b"", "provider_error"),
    ],
)
def test_http_status_errors_are_safe(status, body, code):
    def transport(url, headers, data, timeout):
        return status, {}, body

    client = ChatClient("super-secret-key", EXPECTED_BASE_URL, EXPECTED_CHAT_MODEL, transport=transport)
    with pytest.raises(LLMTransportError) as excinfo:
        client.complete("s", "u")
    assert excinfo.value.code == code
    assert "super-secret-key" not in excinfo.value.message


def test_timeout_and_connection_errors_are_wrapped():
    def timeout_transport(url, headers, data, timeout):
        raise TimeoutError("secret? no")

    def conn_transport(url, headers, data, timeout):
        raise OSError("raw network failure")

    for transport, expected_code in ((timeout_transport, "timeout"), (conn_transport, "connection_error")):
        client = ChatClient("dummy-key-value", EXPECTED_BASE_URL, EXPECTED_CHAT_MODEL, transport=transport)
        with pytest.raises(LLMTransportError) as excinfo:
            client.complete("s", "u")
        assert excinfo.value.code == expected_code
        assert "dummy-key-value" not in excinfo.value.message
        assert "raw network failure" not in excinfo.value.message


def test_invalid_gateway_json_and_missing_content():
    responses = [
        b"not json",
        b'{"choices": []}',
        b'{"choices": [{"message": {}}]}',
        b"[]",
    ]
    for raw in responses:
        def transport(url, headers, data, timeout, raw=raw):
            return 200, {}, raw

        client = ChatClient("dummy-key-value", EXPECTED_BASE_URL, EXPECTED_CHAT_MODEL, transport=transport)
        with pytest.raises(LLMTransportError) as excinfo:
            client.complete("s", "u")
        assert excinfo.value.code == "invalid_gateway_json"
        assert "dummy-key-value" not in excinfo.value.message


def test_client_from_env_validation():
    valid = {
        "OPENROUTER_API_KEY": "dummy",
        "OPENROUTER_API_URL": "https://disputa.ru/api/llm/v1",
        "CHAT_MODEL": "gpt-6-luna",
        "EMBEDDING_MODEL": "text-embedding-3-small",
    }
    client = client_from_env(valid)
    assert client._url == EXPECTED_CHAT_URL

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
