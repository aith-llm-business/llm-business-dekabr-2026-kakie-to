import copy
import json
from pathlib import Path

import pytest

from src.catalog import load_catalog
from src.catalog.llm_client import (
    EXPECTED_BASE_URL,
    EXPECTED_CHAT_MODEL,
    EXPECTED_CHAT_URL,
    ChatClient,
    LLMResponse,
    LLMTransportError,
)
from src.pipeline import cli
from src.pipeline.config import RESERVE_RUB
from src.pipeline.offer import OfferError, build_offer
from src.pipeline.profile import ExtractionError, PROFILE_FIELDS, parse_response_text, validate_profile
from src.pipeline.prompts import (
    PROFILE_PROMPT_VERSION,
    PROFILE_SYSTEM_PROMPT,
    RECOMMENDATION_PROMPT_VERSION,
    RECOMMENDATION_SYSTEM_PROMPT,
)
from src.pipeline.recommendation import (
    RecommendationError,
    parse_recommendation_text,
    validate_recommendation_against_result,
)
from src.pipeline.retrieval import retrieve
from src.pipeline.runner import PipelineTrace, build_recommendation_context, run_pipeline
from src.pipeline.scenarios import load_scenarios_v2

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


@pytest.fixture(scope="module")
def scenarios(catalog):
    return {item["id"]: item for item in load_scenarios_v2(ROOT, catalog)}


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, system_prompt, user_text):
        index = len(self.calls)
        self.calls.append({"system": system_prompt, "user": user_text})
        if index >= len(self.responses):
            raise AssertionError("Неожиданный лишний LLM-вызов")
        item = self.responses[index]
        if isinstance(item, Exception):
            raise item
        return item


class RecordingTracer:
    def __init__(self):
        self.calls = []
        self.events = []

    def add_call(self, call):
        self.calls.append(call)

    def add_event(self, event):
        self.events.append(event)


def llm_response(content, usage=None):
    return LLMResponse(
        content=content,
        model_requested="gpt-6-luna",
        model_returned="gateway-gpt-6-luna",
        usage=usage if usage is not None else {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )


def recommendation(
    *,
    outcome="recommendation",
    selected="v1",
    summary="Подходящий вариант найден по фактам программы.",
    limitations=None,
    warnings=None,
    question=None,
    explanation=None,
):
    if limitations is None:
        limitations = []
    if warnings is None:
        warnings = []
    return json.dumps(
        {
            "outcome": outcome,
            "selected_variant_id": selected,
            "summary": summary,
            "limitations": limitations,
            "warnings": warnings,
            "clarifying_question": question,
            "no_match_explanation": explanation,
        },
        ensure_ascii=False,
    )


def run_with(scenario, rec_content, catalog, **kwargs):
    client = FakeClient([llm_response(json.dumps(scenario["expected_profile"], ensure_ascii=False)), llm_response(rec_content)])
    return client, run_pipeline(scenario["text"], client, catalog, **kwargs)


def assert_offer_matches_catalog(offer, catalog):
    by_id = {item["id"]: item for item in catalog}
    for row in offer["components"]:
        card = by_id[row["id"]]
        assert card["category"] == row["component"]
        assert row["name"] == card["name"]
        assert row["price_rub"] == card["price_rub"]
    totals = offer["totals"]
    assert totals["total_rub"] == sum(row["cost_rub"] for row in offer["components"])


def test_full_pipeline_with_injected_client_builds_all_facts_programmatically(catalog, scenarios):
    scenario = scenarios["t1"]
    profile_json = json.dumps(scenario["expected_profile"], ensure_ascii=False)
    rec_json = recommendation(
        summary="Выбран вариант v1: процессор, видеокарта и материнская плата укладываются в лимит.",
        limitations=["Проверка совместимости выполнена по известным правилам каталога."],
        warnings=["Разрешение монитора не проверялось."],
    )
    client = FakeClient([llm_response(profile_json), llm_response(rec_json)])
    tracer = RecordingTracer()
    ticks = iter(range(100, 200))
    result = run_pipeline(scenario["text"], client, catalog, tracer=tracer, timer=lambda: float(next(ticks)))

    assert result["schema_version"] == "checkpoint-3.2"
    assert result["pipeline_status"] == "ok"
    assert result["status"] == "ok"
    assert result["profile"] == scenario["expected_profile"]
    assert result["retrieval"]["status"] == "ok"
    assert result["selected_variant_id"] == "v1"
    assert result["recommendation"]["outcome"] == "recommendation"
    assert result["recommendation"]["selected_variant_id"] == "v1"
    assert result["selected_variant"]["variant_id"] == "v1"
    assert_offer_matches_catalog(result["selected_variant"], catalog)
    totals = result["selected_variant"]["totals"]
    assert totals["scope"] == "system"
    assert totals["budget_rub"] == 120000
    assert totals["reserve_rub"] == RESERVE_RUB == 15000
    assert totals["reserve_config_rub"] == 15000
    assert totals["limit_rub"] == 105000
    assert totals["cpu_gpu_total_rub"] == 63000
    assert totals["motherboard_cost_rub"] == 11000
    assert totals["total_rub"] == 74000
    assert totals["remaining_rub"] == 31000
    assert totals["within_budget"] is True
    assert result["selected_variant"]["compatibility"]["status"] == "compatible"

    # Ровно два LLM-вызова через переданный клиент, без сети.
    assert len(client.calls) == 2
    assert client.calls[0]["system"] == PROFILE_SYSTEM_PROMPT
    assert client.calls[0]["user"] == scenario["text"]
    assert client.calls[1]["system"] == RECOMMENDATION_SYSTEM_PROMPT
    assert len(result["llm"]["calls"]) == 2
    assert [call["step"] for call in result["llm"]["calls"]] == ["profile_extraction", "recommendation"]
    assert [call["prompt_version"] for call in result["llm"]["calls"]] == [
        PROFILE_PROMPT_VERSION,
        RECOMMENDATION_PROMPT_VERSION,
    ]
    assert result["llm"]["calls"][0]["prompt_sha256"] != result["llm"]["calls"][1]["prompt_sha256"]
    assert all(len(call["prompt_sha256"]) == 64 for call in result["llm"]["calls"])
    assert all(call["status"] == "ok" for call in result["llm"]["calls"])
    assert all(call["duration_ms"] > 0 for call in result["llm"]["calls"])
    assert result["llm"]["total_usage"] == {
        "prompt_tokens": 20,
        "completion_tokens": 10,
        "total_tokens": 30,
    }
    assert result["llm"]["duration_ms"] > 0

    event_types = [event["type"] for event in result["trace"]]
    assert event_types.count("llm_call") == 2
    assert "profile_validated" in event_types
    assert "retrieval" in event_types
    assert "recommendation_validated" in event_types
    assert "pipeline_finished" in event_types
    assert tracer.calls == result["llm"]["calls"]
    # Внешний трассировщик получает LLM-вызовы через add_call, а остальные события — через add_event.
    assert tracer.events == [event for event in result["trace"] if event["type"] != "llm_call"]
    assert result["errors"] == []


def test_recommendation_context_has_only_program_facts_and_no_expected_scenarios(catalog, scenarios):
    scenario = scenarios["t1"]
    retrieval = retrieve(scenario["expected_profile"], catalog)
    context = build_recommendation_context(retrieval)
    serialized = json.dumps(context, ensure_ascii=False, sort_keys=True)

    assert set(context.keys()) == {
        "profile",
        "selection_scope",
        "status",
        "reasons",
        "warnings",
        "budget",
        "compatibility_status",
        "full_system_checked",
        "resolved",
        "incompatibility",
        "variants",
    }
    assert "expected" not in serialized.lower()
    assert "scenarios" not in serialized.lower()
    assert "justification" not in serialized.lower()
    assert scenario["expected_outcome"]["selected"]["cpu_id"] in serialized
    for variant in context["variants"]:
        assert variant["variant_id"] in {"v1", "v2", "v3"}
        assert variant["cpu"]["id"] in {item["id"] for item in catalog}
        assert "checks_issues" not in variant
        assert isinstance(variant["compatibility_checks"], list)
    assert len(context["variants"]) == len(retrieval["items"])


def test_no_match_pipeline_returns_no_selected_variant_and_programmatic_criteria_inputs(catalog, scenarios):
    scenario = scenarios["a1"]  # over_budget
    rec = recommendation(
        outcome="no_match",
        selected=None,
        summary="Подходящей сборки в бюджете нет.",
        explanation="Минимальная совместимая сборка превышает доступный лимит после резерва.",
    )
    client, result = run_with(scenario, rec, catalog)
    assert len(client.calls) == 2
    assert result["pipeline_status"] == "ok"
    assert result["status"] == "no_match"
    assert result["retrieval"]["reasons"] == ["over_budget"]
    assert result["selected_variant"] is None
    assert result["selected_variant_id"] is None
    assert result["variants"] == []
    assert result["recommendation"]["outcome"] == "no_match"
    assert result["recommendation"]["no_match_explanation"]
    assert result["recommendation"]["clarifying_question"] is None


def test_clarification_pipeline_and_resolved_ids_allowed_in_explanation(catalog, scenarios):
    a2 = scenarios["a2"]
    rec_a2 = recommendation(
        outcome="clarification",
        selected=None,
        summary="Нужно уточнить бренд: неясно, к какому компоненту он относится.",
        question="Уточните, пожалуйста, бренд какого компонента вы имеете в виду?",
    )
    _client, result = run_with(a2, rec_a2, catalog)
    assert result["pipeline_status"] == "ok"
    assert result["status"] == "needs_clarification"
    assert result["selected_variant"] is None
    assert result["recommendation"]["clarifying_question"]

    # В no_match с конкретными моделями resolved-id можно упоминать, выдуманный — нельзя.
    n10 = scenarios["n10"]
    rec_known = recommendation(
        outcome="no_match",
        selected=None,
        summary="Процессор и плата несовместимы.",
        explanation="Процессор cpu_amd_ryzen_5_5600 не подходит к плате mb_msi_pro_b650m_p по сокету и памяти.",
    )
    _client, result = run_with(n10, rec_known, catalog)
    assert result["pipeline_status"] == "ok"
    assert result["status"] == "no_match"

    rec_fake = recommendation(
        outcome="no_match",
        selected=None,
        summary="Процессор не подходит.",
        explanation="Подходящей платы mb_fake_9999 нет в каталоге.",
    )
    _client, result = run_with(n10, rec_fake, catalog)
    assert result["pipeline_status"] == "recommendation_error"
    assert result["errors"][0]["step"] == "recommendation"


@pytest.mark.parametrize(
    "bad_recommendation",
    [
        "not json",
        json.dumps({"outcome": "recommendation"}),
        json.dumps(
            {
                "outcome": "recommendation",
                "selected_variant_id": "v1",
                "summary": "ok",
                "limitations": [],
                "warnings": [],
                "clarifying_question": None,
                "no_match_explanation": None,
                "extra": 1,
            },
            ensure_ascii=False,
        ),
        recommendation(selected="v9"),
        recommendation(summary="Рекомендуем процессор cpu_fake_9999."),
        recommendation(outcome="clarification", selected=None, question="Уточните запрос."),
    ],
)
def test_invalid_recommendation_is_rejected_programmatically(catalog, scenarios, bad_recommendation):
    scenario = scenarios["t1"]
    client, result = run_with(scenario, bad_recommendation, catalog)
    assert len(client.calls) == 2
    assert result["pipeline_status"] == "recommendation_error"
    assert result["status"] == "error"
    assert result["selected_variant"] is None
    assert result["selected_variant_id"] is None
    assert result["errors"][0]["step"] == "recommendation"
    assert result["errors"][0]["type"] == "recommendation_validation"
    # Факты программного поиска сохранены для диагностики, но рекомендация не принята.
    assert result["profile"] is not None
    assert result["retrieval"]["status"] == "ok"


def test_requires_check_and_partial_check_must_be_reflected_in_recommendation(catalog, scenarios):
    t3 = scenarios["t3"]  # CPU+GPU без платы: частичная проверка
    without_partial = recommendation(summary="Лучший вариант в бюджете связки.")
    _client, result = run_with(t3, without_partial, catalog)
    assert result["pipeline_status"] == "recommendation_error"
    with_partial = recommendation(
        summary="Лучший вариант в бюджете связки.",
        limitations=["Проверка совместимости частичная: материнская плата не входит в подбор."],
    )
    _client, result = run_with(t3, with_partial, catalog)
    assert result["pipeline_status"] == "ok"
    assert result["retrieval"]["full_system_checked"] is False
    assert "partial_compatibility_check" in result["retrieval"]["warnings"]

    n9 = scenarios["n9"]  # конкретная плата B650 + Ryzen 5 8600G: требуется проверка BIOS
    without_bios = recommendation(summary="Сборка совместима с платой ASUS PRIME B650-PLUS.")
    _client, result = run_with(n9, without_bios, catalog)
    assert result["pipeline_status"] == "recommendation_error"
    with_bios = recommendation(
        summary="Сборка подобрана, но требуется дополнительная проверка совместимости.",
        limitations=["Для Ryzen 5 8600G на ASUS PRIME B650-PLUS требуется проверка/обновление BIOS."],
    )
    _client, result = run_with(n9, with_bios, catalog)
    assert result["pipeline_status"] == "ok"
    assert result["selected_variant"]["compatibility"]["status"] == "requires_check"
    assert "bios_version_required" in result["retrieval"]["warnings"]


def test_transport_profile_catalog_and_argument_errors(catalog, scenarios):
    scenario = scenarios["t1"]
    profile = llm_response(json.dumps(scenario["expected_profile"], ensure_ascii=False))
    rec = llm_response(recommendation())

    client = FakeClient([LLMTransportError("connection_error", "тестовая сетевая ошибка")])
    result = run_pipeline("запрос", client, catalog)
    assert result["pipeline_status"] == "llm_transport_error"
    assert result["errors"][0]["code"] == "connection_error"
    assert len(result["llm"]["calls"]) == 1
    assert result["llm"]["calls"][0]["status"] == "error"
    assert result["llm"]["calls"][0]["error_type"] == "transport"

    client = FakeClient([profile, LLMTransportError("rate_limit", "429")])
    result = run_pipeline("запрос", client, catalog)
    assert result["pipeline_status"] == "llm_transport_error"
    assert len(result["llm"]["calls"]) == 2
    assert result["llm"]["calls"][1]["status"] == "error"
    assert result["profile"] is not None and result["retrieval"]["status"] == "ok"

    client = FakeClient([llm_response("not json")])
    result = run_pipeline("запрос", client, catalog)
    assert result["pipeline_status"] == "profile_extraction_error"
    assert len(client.calls) == 1
    assert result["profile"] is None

    client = FakeClient([profile, rec])
    result = run_pipeline("запрос", client, [])
    # Пустой каталог передан как аргумент: ошибка каталога после первого вызова, второй вызов не делается.
    assert result["pipeline_status"] == "catalog_error"
    assert len(client.calls) == 1

    with pytest.raises(ValueError):
        run_pipeline("   ", FakeClient([profile]), catalog)
    with pytest.raises(TypeError):
        run_pipeline("запрос", object(), catalog)


def test_offer_is_recomputed_from_catalog_and_rejects_tampering(catalog, scenarios):
    scenario = scenarios["t1"]
    profile = scenario["expected_profile"]
    retrieval = retrieve(profile, catalog)
    variant = copy.deepcopy(retrieval["items"][0])
    offer = build_offer(variant, profile, catalog)
    assert offer["totals"]["total_rub"] == 74000
    assert [row["component"] for row in offer["components"]] == ["cpu", "gpu", "motherboard"]

    tampered = copy.deepcopy(variant)
    tampered["total_rub"] += 1
    with pytest.raises(OfferError):
        build_offer(tampered, profile, catalog)

    tampered_cpu = copy.deepcopy(variant)
    tampered_cpu["cpu"]["price_rub"] = 1
    tampered_cpu["total_rub"] = 1 + tampered_cpu["gpu"]["price_rub"] + tampered_cpu["motherboard"]["price_rub"]
    with pytest.raises(OfferError):
        build_offer(tampered_cpu, profile, catalog)

    missing = copy.deepcopy(variant)
    missing["cpu"]["id"] = "cpu_missing"
    with pytest.raises(OfferError):
        build_offer(missing, profile, catalog)


def test_offer_existing_motherboard_has_zero_cost_and_absent_board_is_not_added(catalog, scenarios):
    n8 = scenarios["n8"]
    retrieval_n8 = retrieve(n8["expected_profile"], catalog)
    offer_n8 = build_offer(retrieval_n8["items"][0], n8["expected_profile"], catalog)
    mb_row = next(row for row in offer_n8["components"] if row["component"] == "motherboard")
    assert mb_row["id"] == "mb_msi_b450_tomahawk_max"
    assert mb_row["cost_rub"] == 0
    assert "имеющаяся" in mb_row["note"]
    assert offer_n8["totals"]["motherboard_cost_rub"] == 0
    assert offer_n8["totals"]["total_rub"] == 53000

    t3 = scenarios["t3"]
    retrieval_t3 = retrieve(t3["expected_profile"], catalog)
    offer_t3 = build_offer(retrieval_t3["items"][0], t3["expected_profile"], catalog)
    assert [row["component"] for row in offer_t3["components"]] == ["cpu", "gpu"]
    assert offer_t3["totals"]["motherboard_cost_rub"] == 0
    assert offer_t3["totals"]["reserve_rub"] == 0
    assert offer_t3["totals"]["limit_rub"] == 50000
    assert offer_t3["totals"]["total_rub"] == 33000


def test_recommendation_parser_fence_and_validation_helpers(catalog, scenarios):
    scenario = scenarios["t1"]
    context = retrieve(scenario["expected_profile"], catalog)
    raw = recommendation(summary="Кратко.")
    parsed = parse_recommendation_text("```json\n" + raw + "\n```")
    assert parsed["outcome"] == "recommendation"
    assert validate_recommendation_against_result(parsed, context) == parsed

    for bad in ("", "[]", "```json\n[]\n```", '{"outcome": "recommendation"}'):
        with pytest.raises(RecommendationError):
            parse_recommendation_text(bad)

    wrong = parse_recommendation_text(recommendation(selected="v1"))
    wrong = dict(wrong)
    wrong["selected_variant_id"] = "v2"
    # v2 также рассчитан, но выбранный id должен быть разрешён; проверим отсутствующий id.
    wrong["selected_variant_id"] = "v9"
    with pytest.raises(RecommendationError):
        validate_recommendation_against_result(wrong, context)


def test_cli_formatting_and_main_with_injected_client(catalog, scenarios, monkeypatch, capsys):
    scenario = scenarios["t1"]
    rec = recommendation(
        summary="Вариант укладывается в бюджет.",
        limitations=["Проверка совместимости выполнена по известным правилам."],
    )
    client = FakeClient([llm_response(json.dumps(scenario["expected_profile"], ensure_ascii=False)), llm_response(rec)])
    result = run_pipeline(scenario["text"], client, catalog)
    text = cli.format_cli_result(result)
    assert "Подходящие варианты найдены" in text
    assert "| Компонент | Модель | Цена | Примечание |" in text
    assert "AMD Ryzen 5 7500F" in text
    assert "74 000 ₽" in text
    assert "120 000 ₽" in text
    assert "15 000 ₽" in text
    assert "105 000 ₽" in text
    assert "31 000 ₽" in text
    assert "Совместимость (в рамках известных правил): compatible" in text
    assert "Полная проверка системного блока: да" in text
    assert "Usage:" in text

    a1 = scenarios["a1"]
    no_match_rec = recommendation(
        outcome="no_match",
        selected=None,
        summary="В бюджете нет подходящей сборки.",
        explanation="Минимальная сборка превышает доступный лимит.",
    )
    no_match_client = FakeClient(
        [llm_response(json.dumps(a1["expected_profile"], ensure_ascii=False)), llm_response(no_match_rec)]
    )
    no_match_result = run_pipeline(a1["text"], no_match_client, catalog)
    no_match_text = cli.format_cli_result(no_match_result)
    assert "Почему нет варианта" in no_match_text
    assert "Выбранный вариант:" not in no_match_text

    error_result = dict(result)
    error_result["pipeline_status"] = "recommendation_error"
    error_result["errors"] = [{"step": "recommendation", "message": "Тестовая ошибка"}]
    error_text = cli.format_cli_result(error_result)
    assert "Ошибка пайплайна: recommendation_error" in error_text
    assert "Тестовая ошибка" in error_text

    # main() берёт существующий клиент через подменяемую функцию, без сети и .env.
    fake_main_client = FakeClient(
        [llm_response(json.dumps(scenario["expected_profile"], ensure_ascii=False)), llm_response(rec)]
    )
    import src.catalog.llm_client as llm_client_module

    monkeypatch.setattr(llm_client_module, "load_client_from_env", lambda: fake_main_client)
    assert cli.main(["Игровой", "ПК", "до", "120000"]) == 0
    out = capsys.readouterr().out
    assert "Выбранный вариант: v1" in out

    fake_json_client = FakeClient(
        [llm_response(json.dumps(scenario["expected_profile"], ensure_ascii=False)), llm_response(rec)]
    )
    monkeypatch.setattr(llm_client_module, "load_client_from_env", lambda: fake_json_client)
    assert cli.main(["--json", "Игровой ПК"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["pipeline_status"] == "ok"
    assert payload["selected_variant_id"] == "v1"


def test_pipeline_trace_contains_no_raw_prompts_or_secrets(catalog, scenarios):
    scenario = scenarios["t1"]
    client, result = run_with(scenario, recommendation(), catalog)
    serialized = json.dumps(result["llm"], ensure_ascii=False)
    assert PROFILE_SYSTEM_PROMPT not in serialized
    assert RECOMMENDATION_SYSTEM_PROMPT not in serialized
    assert "Authorization" not in serialized
    assert "OPENROUTER" not in serialized
    for call in result["llm"]["calls"]:
        assert "user_text" not in call
        assert "system_prompt" not in call
        assert "content" not in call


def test_full_pipeline_with_real_gateway_client_and_fake_http_transport(catalog, scenarios):
    """Пайплайн использует существующий ChatClient, подменяя только HTTP-транспорт."""
    scenario = scenarios["t1"]
    requests = []
    replies = [
        json.dumps(scenario["expected_profile"], ensure_ascii=False),
        recommendation(
            summary="Вариант v1 укладывается в бюджет и проверен по правилам каталога.",
            limitations=["Проверка совместимости выполнена по известным правилам каталога."],
        ),
    ]

    def fake_transport(url, headers, body, timeout):
        payload = json.loads(body.decode("utf-8"))
        requests.append({"url": url, "headers": dict(headers), "payload": payload, "timeout": timeout})
        content = replies[len(requests) - 1]
        response = {
            "model": "gateway-gpt-6-luna",
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }
        return 200, {}, json.dumps(response, ensure_ascii=False).encode("utf-8")

    client = ChatClient(
        api_key="test-secret-key-not-real",
        base_url=EXPECTED_BASE_URL,
        model=EXPECTED_CHAT_MODEL,
        transport=fake_transport,
    )
    result = run_pipeline(scenario["text"], client, catalog)

    assert result["pipeline_status"] == "ok"
    assert result["selected_variant_id"] == "v1"
    assert len(requests) == 2
    assert all(request["url"] == EXPECTED_CHAT_URL for request in requests)
    assert all(request["payload"]["model"] == EXPECTED_CHAT_MODEL for request in requests)
    assert requests[0]["payload"]["messages"][0]["content"] == PROFILE_SYSTEM_PROMPT
    assert requests[0]["payload"]["messages"][1]["content"] == scenario["text"]
    assert requests[1]["payload"]["messages"][0]["content"] == RECOMMENDATION_SYSTEM_PROMPT
    second_context = json.loads(requests[1]["payload"]["messages"][1]["content"])
    assert second_context["status"] == "ok"
    assert second_context["variants"][0]["variant_id"] == "v1"
    assert all(request["headers"]["Authorization"] == "Bearer test-secret-key-not-real" for request in requests)
    # Ключ и заголовки остаются только в HTTP-транспорте и не попадают в результат/трассировку.
    serialized_result = json.dumps({k: result[k] for k in ("llm", "trace", "errors")}, ensure_ascii=False)
    assert "test-secret-key-not-real" not in serialized_result
    assert "Authorization" not in serialized_result
    assert result["llm"]["total_usage"] == {
        "prompt_tokens": 200,
        "completion_tokens": 40,
        "total_tokens": 240,
    }
    assert [call["model_returned"] for call in result["llm"]["calls"]] == [
        "gateway-gpt-6-luna",
        "gateway-gpt-6-luna",
    ]


def test_profile_v2_schema_is_strict_and_rejects_conflicts(scenarios):
    assert len(PROFILE_FIELDS) == 19
    valid = copy.deepcopy(scenarios["t1"]["expected_profile"])
    assert validate_profile(valid) == valid

    fenced = "```json\n" + json.dumps(valid, ensure_ascii=False) + "\n```"
    assert parse_response_text(fenced) == valid

    extra = copy.deepcopy(valid)
    extra["existing_gpu"] = None
    with pytest.raises(ExtractionError):
        validate_profile(extra)

    missing = copy.deepcopy(valid)
    missing.pop("existing_motherboard")
    with pytest.raises(ExtractionError):
        validate_profile(missing)

    bool_budget = copy.deepcopy(valid)
    bool_budget["budget_system_rub"] = True
    with pytest.raises(ExtractionError):
        validate_profile(bool_budget)

    negative_budget = copy.deepcopy(valid)
    negative_budget["budget_system_rub"] = -1
    with pytest.raises(ExtractionError):
        validate_profile(negative_budget)

    bad_enum = copy.deepcopy(valid)
    bad_enum["existing_memory_type"] = "DDR3"
    with pytest.raises(ExtractionError):
        validate_profile(bad_enum)

    bad_socket = copy.deepcopy(valid)
    bad_socket["socket_required"] = "AM3"
    with pytest.raises(ExtractionError):
        validate_profile(bad_socket)

    conflict_brand = copy.deepcopy(valid)
    conflict_brand["cpu_brand_required"] = "Intel"
    conflict_brand["cpu_brand_preferred"] = "Intel"
    with pytest.raises(ExtractionError):
        validate_profile(conflict_brand)

    bad_code = copy.deepcopy(valid)
    bad_code["warnings"] = ["invented_warning"]
    with pytest.raises(ExtractionError):
        validate_profile(bad_code)

    bad_bool = copy.deepcopy(valid)
    bad_bool["need_new_motherboard"] = "false"
    with pytest.raises(ExtractionError):
        validate_profile(bad_bool)

    for bad_text in ("", "not json", "```json\nnot json\n```", "[]", "null"):
        with pytest.raises(ExtractionError):
            parse_response_text(bad_text)
