import copy
import json
from pathlib import Path

import pytest

from src.catalog import load_catalog
from src.catalog.llm_client import LLMResponse
from src.pipeline.criteria import (
    CRITERIA_NAMES,
    CRITERIA_VALUES,
    FAIL,
    NOT_APPLICABLE,
    PASS,
    compute_criteria,
    evaluate_scenario,
)
from src.pipeline.retrieval import retrieve
from src.pipeline.runner import run_pipeline
from src.pipeline.scenarios import ScenarioDataError, load_scenarios_v2, validate_scenarios_v2

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


@pytest.fixture(scope="module")
def raw_scenarios():
    return json.loads((ROOT / "data" / "scenarios_v2.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def scenarios(catalog):
    return load_scenarios_v2(ROOT, catalog)


@pytest.fixture(scope="module")
def scenario_map(scenarios):
    return {item["id"]: item for item in scenarios}


class ScenarioClient:
    """Офлайн-клиент: первый вызов возвращает эталонный профиль, второй — валидную рекомендацию."""

    def __init__(self, scenario, mutate_profile=None, mutate_recommendation=None):
        self.scenario = scenario
        self.mutate_profile = mutate_profile
        self.mutate_recommendation = mutate_recommendation
        self.calls = []

    def complete(self, system_prompt, user_text):
        self.calls.append((system_prompt, user_text))
        if len(self.calls) == 1:
            profile = copy.deepcopy(self.scenario["expected_profile"])
            if self.mutate_profile:
                self.mutate_profile(profile)
            content = json.dumps(profile, ensure_ascii=False)
        else:
            context = json.loads(user_text)
            status = context["status"]
            if status == "ok":
                selected = context["variants"][0]
                limitations = []
                if selected["compatibility_status"] == "requires_check":
                    if "bios" in " ".join(selected.get("pending_issues") or []).lower():
                        limitations.append(
                            "Требуется проверка/обновление BIOS: совместимость требует дополнительной проверки."
                        )
                    else:
                        limitations.append("Совместимость требует дополнительной проверки.")
                if not context["full_system_checked"]:
                    limitations.append(
                        "Проверка совместимости частичная: материнская плата не входит в подбор."
                    )
                rec = {
                    "outcome": "recommendation",
                    "selected_variant_id": selected["variant_id"],
                    "summary": "Программа подобрала подходящий вариант в рамках бюджета.",
                    "limitations": limitations,
                    "warnings": [],
                    "clarifying_question": None,
                    "no_match_explanation": None,
                }
            elif status == "needs_clarification":
                rec = {
                    "outcome": "clarification",
                    "selected_variant_id": None,
                    "summary": "Для подбора нужно уточнить запрос.",
                    "limitations": [],
                    "warnings": [],
                    "clarifying_question": "Уточните, пожалуйста, недостающие требования к сборке.",
                    "no_match_explanation": None,
                }
            else:
                rec = {
                    "outcome": "no_match",
                    "selected_variant_id": None,
                    "summary": "Подходящего варианта в каталоге нет.",
                    "limitations": [],
                    "warnings": [],
                    "clarifying_question": None,
                    "no_match_explanation": "Подходящих вариантов нет в рамках заданных ограничений и бюджета.",
                }
            if self.mutate_recommendation:
                self.mutate_recommendation(rec)
            content = json.dumps(rec, ensure_ascii=False)
        return LLMResponse(
            content=content,
            model_requested="gpt-6-luna",
            model_returned="offline-fake",
            usage={"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
        )


def run_scenario(scenario, catalog, **kwargs):
    client = ScenarioClient(scenario, **kwargs)
    return run_pipeline(scenario["text"], client, catalog), client


def test_dataset_v2_has_30_scenarios_and_preserves_20_old_queries(scenarios):
    old = json.loads((ROOT / "data" / "scenarios.json").read_text(encoding="utf-8"))
    old_in_v2 = [item for item in scenarios if item["source"] == "checkpoint-2"]
    new_in_v2 = [item for item in scenarios if item["source"] == "checkpoint-3"]

    assert len(scenarios) == 30
    assert len({item["id"] for item in scenarios}) == 30
    assert len({item["text"] for item in scenarios}) == 30
    assert len(old_in_v2) == 20
    assert len(new_in_v2) == 10
    assert [item["id"] for item in old_in_v2] == [item["id"] for item in old]
    assert [item["text"] for item in old_in_v2] == [item["text"] for item in old]
    assert [item["id"] for item in new_in_v2] == [f"n{index}" for index in range(1, 11)]
    assert {item["group"] for item in new_in_v2} == {"typical", "complex", "boundary", "ambiguous"}
    for item in new_in_v2:
        assert item["text"].strip()
        assert item["justification"].strip()


def test_new_ten_scenarios_cover_required_situations(scenarios):
    by_id = {item["id"]: item for item in scenarios}
    n = {f"n{index}": by_id[f"n{index}"] for index in range(1, 11)}

    # AM5.
    assert n["n1"]["expected_profile"]["socket_required"] == "AM5"
    assert n["n1"]["expected_outcome"]["status"] == "ok"

    # Intel + имеющаяся DDR4.
    assert n["n2"]["expected_profile"]["cpu_brand_required"] == "Intel"
    assert n["n2"]["expected_profile"]["existing_memory_type"] == "DDR4"
    assert n["n2"]["expected_outcome"]["status"] == "ok"
    assert n["n2"]["expected_outcome"]["selected"]["motherboard_id"] == "mb_msi_pro_h610m_e_ddr4"

    # Конфликт AM4 / Intel.
    assert n["n3"]["expected_profile"]["socket_required"] == "AM4"
    assert n["n3"]["expected_profile"]["cpu_brand_required"] == "Intel"
    assert n["n3"]["expected_outcome"]["status"] == "no_match"
    assert "incompatible_requirements" in n["n3"]["expected_outcome"]["reasons"]

    # Конфликт AM5 CPU + DDR4.
    assert n["n4"]["expected_profile"]["cpu_model"] == "Ryzen 5 7500F"
    assert n["n4"]["expected_profile"]["existing_memory_type"] == "DDR4"
    assert n["n4"]["expected_outcome"]["status"] == "no_match"
    assert "memory_incompatible" in n["n4"]["expected_outcome"]["reasons"]

    # Имеющаяся DDR5.
    assert n["n5"]["expected_profile"]["existing_memory_type"] == "DDR5"
    assert n["n5"]["expected_profile"]["cpu_brand_required"] == "Intel"
    assert n["n5"]["expected_outcome"]["selected"]["motherboard_id"] == "mb_asus_prime_b760_plus"

    # Бюджет на три компонента без резерва.
    assert n["n6"]["expected_profile"]["budget_scope"] == "cpu_gpu_mb"
    assert n["n6"]["expected_profile"]["budget_components_rub"] == 85000
    assert n["n6"]["expected_profile"]["need_new_motherboard"] is True
    assert n["n6"]["expected_outcome"]["selected"]["motherboard_id"] is not None

    # Неизвестная имеющаяся плата.
    assert n["n7"]["expected_profile"]["existing_motherboard"] == "Gigabyte Z590 UD AC"
    assert n["n7"]["expected_outcome"]["status"] == "needs_clarification"
    assert "unknown_existing_motherboard" in n["n7"]["expected_outcome"]["reasons"]

    # Повторное использование конкретной платы и проверка BIOS.
    assert n["n8"]["expected_profile"]["existing_motherboard"] == "MSI B450 TOMAHAWK MAX"
    assert n["n8"]["expected_profile"]["need_new_motherboard"] is False
    assert n["n8"]["expected_outcome"]["selected"]["motherboard_id"] == "mb_msi_b450_tomahawk_max"
    assert n["n8"]["expected_outcome"]["selected"]["compatibility_status"] == "requires_check"
    assert n["n9"]["expected_profile"]["motherboard_model"] == "ASUS PRIME B650-PLUS"
    assert n["n9"]["expected_outcome"]["selected"]["compatibility_status"] == "requires_check"

    # Несовместимые конкретные CPU + motherboard.
    assert n["n10"]["expected_profile"]["cpu_model"] == "Ryzen 5 5600"
    assert n["n10"]["expected_profile"]["motherboard_model"] == "MSI PRO B650M-P"
    assert n["n10"]["expected_outcome"]["status"] == "no_match"
    assert "socket_mismatch" in n["n10"]["expected_outcome"]["reasons"]
    assert "memory_incompatible" in n["n10"]["expected_outcome"]["reasons"]


def test_expected_profiles_outcomes_and_criteria_are_consistent(scenarios, catalog):
    for scenario in scenarios:
        assert set(scenario["expected_criteria"].keys()) == set(CRITERIA_NAMES)
        for value in scenario["expected_criteria"].values():
            assert value in CRITERIA_VALUES
        result = retrieve(scenario["expected_profile"], catalog, max_results=3)
        expected = scenario["expected_outcome"]
        assert result["status"] == expected["status"], scenario["id"]
        assert sorted(result["reasons"]) == sorted(expected["reasons"]), scenario["id"]
        if expected["status"] == "ok":
            assert result["items"], scenario["id"]
            top = result["items"][0]
            selected = expected["selected"]
            assert selected == {
                "variant_id": top["variant_id"],
                "mode": top["mode"],
                "cpu_id": top["cpu"]["id"],
                "gpu_id": top["gpu"]["id"] if top["gpu"] is not None else None,
                "motherboard_id": top["motherboard"]["id"] if top["motherboard"] is not None else None,
                "compatibility_status": top["compatibility"]["status"],
            }, scenario["id"]
            assert scenario["expected_criteria"] == {
                "task_solved": PASS,
                "budget_valid": PASS,
                "compatibility_valid": PASS,
                "catalog_valid": PASS,
                "response_valid": PASS,
                "critical_requirements_valid": PASS,
            }
        else:
            assert expected["selected"] is None
            assert result["items"] == []
            assert scenario["expected_criteria"] == {
                "task_solved": PASS,
                "budget_valid": NOT_APPLICABLE,
                "compatibility_valid": NOT_APPLICABLE,
                "catalog_valid": NOT_APPLICABLE,
                "response_valid": PASS,
                "critical_requirements_valid": PASS,
            }


def test_full_pipeline_and_automated_criteria_pass_for_all_30_scenarios(scenarios, catalog):
    for scenario in scenarios:
        result, client = run_scenario(scenario, catalog)
        assert result["pipeline_status"] == "ok", scenario["id"]
        assert len(client.calls) == 2
        evaluation = evaluate_scenario(scenario, result, catalog)
        assert evaluation["criteria"] == scenario["expected_criteria"], scenario["id"]
        assert evaluation["mismatches"] == [], scenario["id"]
        assert evaluation["passed"] is True, scenario["id"]
        assert result["recommendation"]["outcome"] == {
            "ok": "recommendation",
            "needs_clarification": "clarification",
            "no_match": "no_match",
        }[scenario["expected_outcome"]["status"]]


def test_criteria_detect_wrong_selection_budget_catalog_compatibility_and_response(scenario_map, catalog):
    t1 = scenario_map["t1"]
    result, _client = run_scenario(t1, catalog)
    scenario_expected = copy.deepcopy(t1["expected_criteria"])

    broken_selection = copy.deepcopy(result)
    broken_selection["selected_variant_id"] = "v2"
    criteria = compute_criteria(t1, broken_selection, catalog)
    assert criteria["task_solved"] == FAIL
    assert criteria["response_valid"] == FAIL
    assert criteria["budget_valid"] == PASS
    assert evaluate_scenario(t1, broken_selection, catalog)["passed"] is False

    broken_budget = copy.deepcopy(result)
    broken_budget["selected_variant"]["components"][0]["cost_rub"] += 100
    criteria = compute_criteria(t1, broken_budget, catalog)
    assert criteria["budget_valid"] == FAIL
    assert criteria["compatibility_valid"] == PASS
    assert criteria["catalog_valid"] == PASS
    assert criteria["task_solved"] == FAIL

    broken_catalog = copy.deepcopy(result)
    broken_catalog["selected_variant"]["components"][0]["name"] = "Выдуманное имя"
    criteria = compute_criteria(t1, broken_catalog, catalog)
    assert criteria["catalog_valid"] == FAIL
    assert criteria["response_valid"] == PASS
    assert criteria["task_solved"] == FAIL

    broken_compat = copy.deepcopy(result)
    broken_compat["selected_variant"]["compatibility"]["status"] = "requires_check"
    criteria = compute_criteria(t1, broken_compat, catalog)
    assert criteria["compatibility_valid"] == FAIL
    assert criteria["task_solved"] == FAIL

    t3 = scenario_map["t3"]
    partial_result, _client = run_scenario(t3, catalog)
    assert evaluate_scenario(t3, partial_result, catalog)["passed"] is True
    broken_partial = copy.deepcopy(partial_result)
    broken_partial["recommendation"]["limitations"] = []
    criteria = compute_criteria(t3, broken_partial, catalog)
    assert criteria["response_valid"] == FAIL
    assert criteria["task_solved"] == FAIL

    # Проверка, что evaluate_scenario сравнивает автокритерии с эталоном, а не только считает их.
    wrong_expected = copy.deepcopy(t1)
    wrong_expected["expected_criteria"] = scenario_expected
    wrong_expected["expected_criteria"]["budget_valid"] = FAIL
    evaluation = evaluate_scenario(t1, result, catalog)
    assert evaluation["passed"] is True
    evaluation = evaluate_scenario(wrong_expected, result, catalog)
    assert evaluation["passed"] is False
    assert evaluation["mismatches"] == [
        {"criterion": "budget_valid", "expected": FAIL, "actual": PASS}
    ]

    invalid_expected = copy.deepcopy(t1)
    invalid_expected["expected_criteria"]["catalog_valid"] = "maybe"
    evaluation = evaluate_scenario(invalid_expected, result, catalog)
    assert evaluation["passed"] is False
    assert evaluation["mismatches"][0]["error"] == "invalid_expected"


def test_not_applicable_and_fail_for_non_ok_and_error_results(scenario_map, catalog):
    a1 = scenario_map["a1"]
    no_match_result, _client = run_scenario(a1, catalog)
    criteria = compute_criteria(a1, no_match_result, catalog)
    assert criteria == {
        "task_solved": PASS,
        "budget_valid": NOT_APPLICABLE,
        "compatibility_valid": NOT_APPLICABLE,
        "catalog_valid": NOT_APPLICABLE,
        "response_valid": PASS,
        "critical_requirements_valid": PASS,
    }

    wrong_outcome = copy.deepcopy(no_match_result)
    wrong_outcome["recommendation"]["outcome"] = "recommendation"
    criteria = compute_criteria(a1, wrong_outcome, catalog)
    assert criteria["task_solved"] == FAIL
    assert criteria["response_valid"] == FAIL
    assert criteria["budget_valid"] == NOT_APPLICABLE

    no_explanation = copy.deepcopy(no_match_result)
    no_explanation["recommendation"]["no_match_explanation"] = None
    criteria = compute_criteria(a1, no_explanation, catalog)
    assert criteria["task_solved"] == FAIL

    # Ошибка извлечения профиля: задача не решена, а проверки результата неприменимы.
    t1 = scenario_map["t1"]
    client = ScenarioClient(t1, mutate_profile=lambda profile: profile.clear())
    failed = run_pipeline(t1["text"], client, catalog)
    assert failed["pipeline_status"] == "profile_extraction_error"
    criteria = compute_criteria(t1, failed, catalog)
    assert criteria == {
        "task_solved": FAIL,
        "budget_valid": NOT_APPLICABLE,
        "compatibility_valid": NOT_APPLICABLE,
        "catalog_valid": NOT_APPLICABLE,
        "response_valid": NOT_APPLICABLE,
        "critical_requirements_valid": FAIL,
    }

    # Ошибка рекомендации: профиль и поиск есть, но ответ невалиден.
    t3 = scenario_map["t3"]
    bad_rec_client = ScenarioClient(t3, mutate_recommendation=lambda rec: rec.__setitem__("selected_variant_id", "v99"))
    failed_rec = run_pipeline(t3["text"], bad_rec_client, catalog)
    assert failed_rec["pipeline_status"] == "recommendation_error"
    criteria = compute_criteria(t3, failed_rec, catalog)
    assert criteria["response_valid"] == FAIL
    assert criteria["task_solved"] == FAIL
    assert criteria["budget_valid"] == NOT_APPLICABLE
    assert criteria["compatibility_valid"] == NOT_APPLICABLE
    assert criteria["catalog_valid"] == NOT_APPLICABLE


@pytest.mark.parametrize(
    "mutate",
    [
        lambda data: data.pop(),
        lambda data: data[1].__setitem__("id", data[0]["id"]),
        lambda data: data[0].__setitem__("extra", 1),
        lambda data: data[0]["expected_outcome"]["selected"].__setitem__("cpu_id", "cpu_missing"),
        lambda data: data[0]["expected_outcome"].__setitem__("reasons", ["over_budget"]),
        lambda data: data[0]["expected_criteria"].__setitem__("budget_valid", "maybe"),
        lambda data: data[4].__setitem__("expected_status", "ok"),
        lambda data: data[19]["expected_criteria"].__setitem__("budget_valid", PASS),
        lambda data: data[0]["expected_profile"].__setitem__("warnings", ["silence_not_checked", "fps_not_estimated"]),
        lambda data: data[1].__setitem__("source", "unknown"),
        lambda data: data[1].__setitem__("group", "unknown"),
    ],
)
def test_validate_scenarios_v2_rejects_broken_datasets(raw_scenarios, catalog, mutate):
    data = copy.deepcopy(raw_scenarios)
    mutate(data)
    with pytest.raises(ScenarioDataError):
        validate_scenarios_v2(data, catalog)


def test_validate_scenarios_v2_accepts_repository_dataset(raw_scenarios, catalog):
    validated = validate_scenarios_v2(raw_scenarios, catalog)
    assert len(validated) == 30
    assert all(set(item.keys()) == {
        "id",
        "group",
        "source",
        "text",
        "expected_profile",
        "expected_outcome",
        "expected_criteria",
        "hard_requirements",
        "justification",
    } for item in validated)
