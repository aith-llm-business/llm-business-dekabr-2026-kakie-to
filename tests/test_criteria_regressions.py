"""Регрессионные тесты критериев checkpoint-3.2 (офлайн)."""

import copy
import json
from pathlib import Path

import pytest

from src.catalog import load_catalog
from src.catalog.llm_client import LLMResponse
from src.pipeline.criteria import (
    FAIL,
    NOT_APPLICABLE,
    PASS,
    compute_criteria,
    compute_criteria_with_diagnostics,
    evaluate_scenario,
    is_solved,
)
from src.pipeline.runner import run_pipeline
from src.pipeline.scenarios import load_scenarios_v2

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


@pytest.fixture(scope="module")
def scenario_map(catalog):
    return {item["id"]: item for item in load_scenarios_v2(ROOT, catalog)}


class OfflineClient:
    """Офлайн-клиент с подменяемыми профилем и рекомендацией."""

    model = "gpt-6-luna"

    def __init__(self, scenario, mutate_profile=None, mutate_recommendation=None):
        self.scenario = scenario
        self.mutate_profile = mutate_profile
        self.mutate_recommendation = mutate_recommendation
        self.calls = 0

    def complete(self, system_prompt, user_text):
        self.calls += 1
        if self.calls == 1:
            profile = copy.deepcopy(self.scenario["expected_profile"])
            if self.mutate_profile:
                self.mutate_profile(profile)
            content = json.dumps(profile, ensure_ascii=False)
        else:
            context = json.loads(user_text)
            if context["status"] == "ok":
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
                    "summary": "Подобран вариант в рамках бюджета.",
                    "limitations": limitations,
                    "warnings": [],
                    "clarifying_question": None,
                    "no_match_explanation": None,
                }
            elif context["status"] == "needs_clarification":
                rec = {
                    "outcome": "clarification",
                    "selected_variant_id": None,
                    "summary": "Нужно уточнить запрос.",
                    "limitations": [],
                    "warnings": [],
                    "clarifying_question": "Уточните недостающие требования.",
                    "no_match_explanation": None,
                }
            else:
                rec = {
                    "outcome": "no_match",
                    "selected_variant_id": None,
                    "summary": "Подходящего варианта нет.",
                    "limitations": [],
                    "warnings": [],
                    "clarifying_question": None,
                    "no_match_explanation": "Вариантов нет в рамках заданных ограничений.",
                }
            if self.mutate_recommendation:
                self.mutate_recommendation(rec)
            content = json.dumps(rec, ensure_ascii=False)
        return LLMResponse(
            content=content,
            model_requested="gpt-6-luna",
            model_returned="offline-fake",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )


def run_scenario(scenario, catalog, *, mutate_profile=None, mutate_recommendation=None):
    client = OfflineClient(
        scenario,
        mutate_profile=mutate_profile,
        mutate_recommendation=mutate_recommendation,
    )
    return run_pipeline(scenario["text"], client, catalog)


@pytest.mark.parametrize("variant_id", ["v2", "v3"])
def test_any_valid_calculated_variant_is_accepted_not_only_v1(scenario_map, catalog, variant_id):
    scenario = scenario_map["t1"]
    result = run_scenario(
        scenario,
        catalog,
        mutate_recommendation=lambda rec: rec.__setitem__("selected_variant_id", variant_id),
    )
    assert result["status"] == "ok"
    assert result["selected_variant_id"] == variant_id
    assert result["selected_variant"]["variant_id"] == variant_id

    evaluation = evaluate_scenario(scenario, result, catalog)
    assert evaluation["criteria"] == scenario["expected_criteria"]
    assert evaluation["passed"] is True
    assert evaluation["mismatches"] == []


def test_over_budget_with_wrongly_extracted_increased_budget_fails_reference_budget(
    scenario_map, catalog
):
    scenario = scenario_map["t1"]
    assert scenario["hard_requirements"]["budget_system_rub"] == 120000
    result = run_scenario(
        scenario,
        catalog,
        mutate_profile=lambda profile: profile.__setitem__("budget_system_rub", 200000),
    )
    assert result["status"] == "ok"
    assert result["profile"]["budget_system_rub"] == 200000
    selected_total = result["selected_variant"]["totals"]["total_rub"]
    # Решение укладывается в ошибочно извлечённый бюджет, но превышает исходный
    # жёсткий лимит сценария (120000 - 15000 = 105000).
    assert selected_total > scenario["hard_requirements"]["budget_system_rub"] - 15000

    criteria = compute_criteria(scenario, result, catalog)
    assert criteria["budget_valid"] == FAIL
    assert criteria["critical_requirements_valid"] == FAIL
    assert criteria["catalog_valid"] == PASS
    assert criteria["response_valid"] == PASS
    assert criteria["task_solved"] == FAIL
    assert evaluate_scenario(scenario, result, catalog)["passed"] is False


def test_wrong_extraction_of_critical_constraint_and_ignored_brand_fail(scenario_map, catalog):
    scenario = scenario_map["t4"]
    assert scenario["hard_requirements"]["gpu_brand_required"] == "NVIDIA"

    # Модель «забыла» обязательный бренд GPU: выбрана AMD-карта.
    ignored_gpu_brand = run_scenario(
        scenario,
        catalog,
        mutate_profile=lambda profile: profile.__setitem__("gpu_brand_required", None),
    )
    assert ignored_gpu_brand["selected_variant"] is not None
    gpu_row = next(
        row for row in ignored_gpu_brand["selected_variant"]["components"] if row["component"] == "gpu"
    )
    assert gpu_row["vendor"] != "NVIDIA"
    criteria = compute_criteria(scenario, ignored_gpu_brand, catalog)
    assert criteria["critical_requirements_valid"] == FAIL
    assert criteria["compatibility_valid"] == FAIL
    assert criteria["task_solved"] == FAIL

    # Игнорирование обязательного бренда CPU тоже фиксируется как ошибка
    # извлечения, но подобранный процессор всё равно удовлетворил жёсткому
    # требованию сценария — конечный результат корректен.
    ignored_cpu_brand = run_scenario(
        scenario,
        catalog,
        mutate_profile=lambda profile: profile.__setitem__("cpu_brand_required", None),
    )
    cpu_row = next(
        row
        for row in ignored_cpu_brand["selected_variant"]["components"]
        if row["component"] == "cpu"
    )
    assert cpu_row["vendor"] == scenario["hard_requirements"]["cpu_brand_required"]
    criteria = compute_criteria(scenario, ignored_cpu_brand, catalog)
    assert criteria["critical_requirements_valid"] == FAIL
    assert criteria["compatibility_valid"] == PASS
    assert criteria["task_solved"] == PASS
    assert is_solved(criteria) is True

    # Неверно извлечённый режим графики: для t1 исходно требуется дискретная карта.
    t1 = scenario_map["t1"]
    wrong_mode = run_scenario(
        t1,
        catalog,
        mutate_profile=lambda profile: profile.__setitem__("graphics_mode", "igpu"),
    )
    assert wrong_mode["status"] == "ok"
    assert wrong_mode["selected_variant"]["mode"] == "igpu"
    criteria = compute_criteria(t1, wrong_mode, catalog)
    assert criteria["critical_requirements_valid"] == FAIL
    assert criteria["compatibility_valid"] == FAIL
    assert criteria["task_solved"] == FAIL


def test_existing_motherboard_must_be_reused_zero_cost_and_correct_model(scenario_map, catalog):
    scenario = scenario_map["n8"]
    assert scenario["hard_requirements"]["existing_motherboard"] == "MSI B450 TOMAHAWK MAX"
    result = run_scenario(scenario, catalog)
    assert evaluate_scenario(scenario, result, catalog)["passed"] is True

    # Подставили другую существующую плату: и критическое требование, и
    # совместимость с эталонной платой нарушены.
    wrong_existing = run_scenario(
        scenario,
        catalog,
        mutate_profile=lambda profile: profile.__setitem__(
            "existing_motherboard", "Gigabyte B550M DS3H"
        ),
    )
    assert wrong_existing["status"] == "ok"
    assert wrong_existing["selected_variant_id"] is not None
    wrong_board_row = next(
        row
        for row in wrong_existing["selected_variant"]["components"]
        if row["component"] == "motherboard"
    )
    assert wrong_board_row["id"] == "mb_gigabyte_b550m_ds3h"
    assert wrong_board_row["cost_rub"] == 0
    criteria = compute_criteria(scenario, wrong_existing, catalog)
    assert criteria["critical_requirements_valid"] == FAIL
    assert criteria["compatibility_valid"] == FAIL
    assert criteria["budget_valid"] == FAIL
    assert criteria["task_solved"] == FAIL

    # Плата должна иметь стоимость 0 ₽: подмена источника/стоимости ловится бюджетом.
    tampered = copy.deepcopy(result)
    motherboard_row = next(
        row for row in tampered["selected_variant"]["components"] if row["component"] == "motherboard"
    )
    motherboard_row["cost_rub"] = motherboard_row["price_rub"]
    tampered["selected_variant"]["totals"]["motherboard_cost_rub"] = motherboard_row["price_rub"]
    tampered["selected_variant"]["totals"]["total_rub"] += motherboard_row["price_rub"]
    criteria = compute_criteria(scenario, tampered, catalog)
    assert criteria["budget_valid"] == FAIL
    assert criteria["task_solved"] == FAIL


def test_correct_clarification_and_no_match_pass_with_not_applicable(scenario_map, catalog):
    for scenario_id in ("a2", "a3", "a4"):
        scenario = scenario_map[scenario_id]
        result = run_scenario(scenario, catalog)
        assert result["status"] == "needs_clarification"
        assert result["selected_variant"] is None
        assert result["recommendation"]["outcome"] == "clarification"
        criteria = compute_criteria(scenario, result, catalog)
        assert criteria == {
            "task_solved": PASS,
            "budget_valid": NOT_APPLICABLE,
            "compatibility_valid": NOT_APPLICABLE,
            "catalog_valid": NOT_APPLICABLE,
            "response_valid": PASS,
            "critical_requirements_valid": PASS,
        }
        assert evaluate_scenario(scenario, result, catalog)["passed"] is True

    for scenario_id in ("a1", "a5"):
        scenario = scenario_map[scenario_id]
        result = run_scenario(scenario, catalog)
        assert result["status"] == "no_match"
        assert result["selected_variant"] is None
        assert result["recommendation"]["outcome"] == "no_match"
        criteria = compute_criteria(scenario, result, catalog)
        assert criteria["task_solved"] == PASS
        assert criteria["response_valid"] == PASS
        assert criteria["critical_requirements_valid"] == PASS
        assert criteria["budget_valid"] == NOT_APPLICABLE
        assert criteria["compatibility_valid"] == NOT_APPLICABLE
        assert criteria["catalog_valid"] == NOT_APPLICABLE
        assert evaluate_scenario(scenario, result, catalog)["passed"] is True


@pytest.mark.parametrize(
    ("scenario_id", "field", "value", "diag_code"),
    [
        ("c5", "min_vram_gb", None, "hard_requirement_mismatch"),
        ("n1", "cpu_model", None, "hard_requirement_mismatch"),
        ("n3", "socket_required", None, "hard_requirement_mismatch"),
        ("n5", "existing_memory_type", None, "compatibility_incompatible"),
        ("n6", "budget_components_rub", 150000, "budget_exceeded"),
        ("t3", "budget_bundle_rub", 100000, "budget_exceeded"),
    ],
)
def test_hard_requirement_violation_in_final_result_forces_task_failed(
    scenario_map, catalog, scenario_id, field, value, diag_code
):
    scenario = scenario_map[scenario_id]
    result = run_scenario(
        scenario,
        catalog,
        mutate_profile=lambda profile: profile.__setitem__(field, value),
    )
    criteria, diagnostics = compute_criteria_with_diagnostics(scenario, result, catalog)
    assert criteria["critical_requirements_valid"] == FAIL
    if diag_code == "budget_exceeded":
        assert criteria["budget_valid"] == FAIL
        failed_list = diagnostics["budget_valid"]
    else:
        assert criteria["compatibility_valid"] == FAIL
        failed_list = diagnostics["compatibility_valid"]
    assert criteria["task_solved"] == FAIL
    assert is_solved(criteria) is False
    assert any(item.get("code") == diag_code and item.get("field") is not None for item in failed_list)
    for item in failed_list:
        assert set(item) <= {"code", "field", "requirement"}
        assert all(isinstance(entry, str) for entry in item.values())
    assert any(
        item.get("code") == "mandatory_criterion_failed"
        for item in diagnostics["task_solved"]
    )


def test_specific_motherboard_model_from_hard_requirements_is_checked_in_final_result(
    scenario_map, catalog
):
    scenario = scenario_map["n9"]
    assert scenario["hard_requirements"]["motherboard_model"] == "ASUS PRIME B650-PLUS"
    result = run_scenario(
        scenario,
        catalog,
        mutate_profile=lambda profile: profile.__setitem__("motherboard_model", None),
    )
    tampered = copy.deepcopy(result)
    # Убираем первичное отсутствие BIOS-предупреждения, чтобы проверить именно
    # несовпадение конкретной модели платы с независимым hard_requirements.
    tampered["retrieval"]["warnings"] = list(scenario["hard_requirements"]["required_warnings"])
    criteria, diagnostics = compute_criteria_with_diagnostics(scenario, tampered, catalog)
    assert criteria["critical_requirements_valid"] == FAIL
    assert criteria["compatibility_valid"] == FAIL
    assert criteria["task_solved"] == FAIL
    assert {
        "code": "hard_requirement_mismatch",
        "field": "motherboard_model",
    } in diagnostics["compatibility_valid"]


@pytest.mark.parametrize(
    ("scenario_id", "warnings", "expected"),
    [
        ("n9", [], FAIL),
        ("n9", ["resolution_not_checked"], FAIL),
        ("n9", ["bios_version_unknown"], FAIL),
        ("n9", ["bios_version_required"], PASS),
        ("n8", [], FAIL),
        ("n8", ["bios_version_required"], FAIL),
        ("n8", ["bios_version_unknown"], PASS),
    ],
)
def test_bios_warnings_must_match_facts_exactly(
    scenario_map, catalog, scenario_id, warnings, expected
):
    scenario = scenario_map[scenario_id]
    result = run_scenario(scenario, catalog)
    tampered = copy.deepcopy(result)
    tampered["retrieval"]["warnings"] = list(warnings)
    criteria = compute_criteria(scenario, tampered, catalog)
    assert criteria["compatibility_valid"] == expected
    # Обязательные предупреждения входят в жёсткие требования конечного
    # результата: их нарушение делает задачу нерешённой.
    assert criteria["task_solved"] == (PASS if expected == PASS else FAIL)
