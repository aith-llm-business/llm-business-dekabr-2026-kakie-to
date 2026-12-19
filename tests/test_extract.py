import json

import pytest

from src.catalog.extract import (
    ExtractionError,
    MODEL_AMBIGUITY_CODES,
    MODEL_WARNING_CODES,
    PROFILE_FIELDS,
    parse_query,
    parse_response_text,
)
from src.catalog.llm_client import LLMResponse
from src.catalog.prompt import SYSTEM_PROMPT


def base_profile():
    return {
        "scenario": None,
        "graphics_mode": None,
        "budget_system_rub": None,
        "budget_bundle_rub": None,
        "cpu_brand_required": None,
        "cpu_brand_preferred": None,
        "gpu_brand_required": None,
        "gpu_brand_preferred": None,
        "min_vram_gb": None,
        "ambiguities": [],
        "warnings": [],
    }


def test_parse_valid_json_and_markdown_fence():
    profile = base_profile()
    profile.update({"scenario": "gaming", "budget_system_rub": 120000, "cpu_brand_preferred": "AMD"})
    raw = json.dumps(profile, ensure_ascii=False)
    assert parse_response_text(raw) == profile
    assert parse_response_text("```json\n" + raw + "\n```") == profile
    assert parse_response_text("```\n" + raw + "\n```") == profile


def test_parse_sorts_and_deduplicates_codes():
    profile = base_profile()
    profile["warnings"] = ["resolution_not_checked", "silence_not_checked", "resolution_not_checked"]
    profile["ambiguities"] = ["conflicting_budget", "ambiguous_brand", "ambiguous_brand"]
    parsed = parse_response_text(json.dumps(profile))
    assert parsed["warnings"] == ["resolution_not_checked", "silence_not_checked"]
    assert parsed["ambiguities"] == ["ambiguous_brand", "conflicting_budget"]
    assert set(parsed.keys()) == set(PROFILE_FIELDS)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: p.pop("scenario"),
        lambda p: p.update({"extra": 1}),
        lambda p: p.update({"scenario": "workstation"}),
        lambda p: p.update({"graphics_mode": "auto"}),
        lambda p: p.update({"budget_system_rub": True}),
        lambda p: p.update({"budget_system_rub": -1}),
        lambda p: p.update({"budget_system_rub": 100_000_001}),
        lambda p: p.update({"min_vram_gb": 0}),
        lambda p: p.update({"min_vram_gb": 257}),
        lambda p: p.update({"cpu_brand_required": "NVIDIA"}),
        lambda p: p.update({"gpu_brand_required": "Intel"}),
        lambda p: p.update({"cpu_brand_required": "AMD", "cpu_brand_preferred": "AMD"}),
        lambda p: p.update({"gpu_brand_required": "NVIDIA", "gpu_brand_preferred": "AMD"}),
        lambda p: p.update({"ambiguities": ["unknown_code"]}),
        lambda p: p.update({"warnings": ["unknown_code"]}),
        lambda p: p.update({"ambiguities": "ambiguous_brand"}),
        lambda p: p.update({"warnings": [1]}),
    ],
)
def test_validation_rejects_bad_profiles(mutator):
    profile = base_profile()
    mutator(profile)
    with pytest.raises(ExtractionError):
        parse_response_text(json.dumps(profile))


def test_invalid_json_and_limits_are_extraction_error():
    for raw in ["", "not json", "```json\n{}\n", "[]", "true", "x" * 20001]:
        with pytest.raises(ExtractionError):
            parse_response_text(raw)


def test_all_declared_codes_fit_schema():
    profile = base_profile()
    profile["ambiguities"] = list(MODEL_AMBIGUITY_CODES)
    profile["warnings"] = list(MODEL_WARNING_CODES)
    parsed = parse_response_text(json.dumps(profile))
    assert set(parsed["ambiguities"]) == set(MODEL_AMBIGUITY_CODES)
    assert set(parsed["warnings"]) == set(MODEL_WARNING_CODES)


class FakeClient:
    def __init__(self, content):
        self.content = content
        self.calls = []

    def complete(self, system_prompt, user_text):
        self.calls.append((system_prompt, user_text))
        return LLMResponse(
            content=self.content,
            model_requested="gpt-6-luna",
            model_returned="gateway-model",
            usage={"total_tokens": 5},
        )


def test_parse_query_uses_injected_client_and_sends_separate_text():
    profile = base_profile()
    profile.update({"scenario": "office", "budget_system_rub": 50000})
    client = FakeClient(json.dumps(profile, ensure_ascii=False))
    result = parse_query("Офисный ПК до 50 000 рублей", client)
    assert result == profile
    assert len(client.calls) == 1
    system_prompt, user_text = client.calls[0]
    assert system_prompt == SYSTEM_PROMPT
    assert "ambiguities" in system_prompt and "warnings" in system_prompt
    assert "null" in system_prompt
    assert user_text == "Офисный ПК до 50 000 рублей"


def test_parse_query_does_not_fallback_to_mock_on_bad_response():
    client = FakeClient("not json at all")
    with pytest.raises(ExtractionError):
        parse_query("Игровой ПК до 120 000", client)
    assert len(client.calls) == 1
    with pytest.raises(TypeError):
        parse_query("текст", None)
