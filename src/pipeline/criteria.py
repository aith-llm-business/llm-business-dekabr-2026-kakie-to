"""Машинно проверяемые критерии успеха для сценариев checkpoint-3.2.

Критерии разделяют:
- корректность извлечения критических требований (не всего профиля побайтово);
- соблюдение исходных жёстких требований бюджета и совместимости решением;
- успешность бизнес-задачи (тип исхода и допустимость выбранного варианта);
- корректность фактов каталога и структурированного ответа.

Предпочтения и необязательные детали профиля не считаются критическими.
При нескольких допустимых вариантах принимается любой валидный вариант.
"""

from __future__ import annotations

from typing import Any

from src.pricing import compute_budget_plan

from .offer import build_variant_summary
from .profile import validate_profile
from .recommendation import RecommendationError, validate_recommendation_against_result
from .resolver import resolve_cpu_model, resolve_motherboard_model

CRITERIA_NAMES = (
    "task_solved",
    "budget_valid",
    "compatibility_valid",
    "catalog_valid",
    "response_valid",
    "critical_requirements_valid",
)
PASS = "pass"
FAIL = "fail"
NOT_APPLICABLE = "not_applicable"
CRITERIA_VALUES = (PASS, FAIL, NOT_APPLICABLE)
CRITICAL_PROFILE_FIELDS = (
    "scenario",
    "graphics_mode",
    "budget_scope",
    "budget_system_rub",
    "budget_bundle_rub",
    "budget_components_rub",
    "cpu_brand_required",
    "gpu_brand_required",
    "min_vram_gb",
    "socket_required",
    "cpu_model",
    "motherboard_model",
    "existing_motherboard",
    "existing_memory_type",
    "need_new_motherboard",
)
OUTCOME_BY_STATUS = {
    "ok": "recommendation",
    "needs_clarification": "clarification",
    "no_match": "no_match",
}


def _catalog_by_id(catalog: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {item["id"]: item for item in catalog}


def _fallback_hard_requirements(scenario: dict[str, Any]) -> dict[str, Any]:
    """Совместимый доступ к разметке для старых тестовых фикстур."""
    profile = scenario.get("expected_profile") or {}
    outcome = scenario.get("expected_outcome") or {}
    selected = outcome.get("selected")
    hard = {field: profile.get(field) for field in CRITICAL_PROFILE_FIELDS}
    hard["ambiguities"] = sorted(profile.get("ambiguities") or [])
    hard["status"] = outcome.get("status")
    hard["outcome"] = OUTCOME_BY_STATUS.get(outcome.get("status"))
    hard["reasons"] = sorted(outcome.get("reasons") or [])
    hard["mode"] = selected.get("mode") if isinstance(selected, dict) else None
    hard["required_warnings"] = []
    return hard


def _hard_requirements(scenario: dict[str, Any]) -> dict[str, Any]:
    hard = scenario.get("hard_requirements")
    if isinstance(hard, dict):
        return hard
    return _fallback_hard_requirements(scenario)


def _reference_profile(hard: dict[str, Any]) -> dict[str, Any]:
    data: dict[str, Any] = {
        "scenario": hard.get("scenario"),
        "graphics_mode": hard.get("graphics_mode"),
        "budget_scope": hard.get("budget_scope"),
        "budget_system_rub": hard.get("budget_system_rub"),
        "budget_bundle_rub": hard.get("budget_bundle_rub"),
        "budget_components_rub": hard.get("budget_components_rub"),
        "cpu_brand_required": hard.get("cpu_brand_required"),
        "cpu_brand_preferred": None,
        "gpu_brand_required": hard.get("gpu_brand_required"),
        "gpu_brand_preferred": None,
        "min_vram_gb": hard.get("min_vram_gb"),
        "socket_required": hard.get("socket_required"),
        "cpu_model": hard.get("cpu_model"),
        "motherboard_model": hard.get("motherboard_model"),
        "existing_motherboard": hard.get("existing_motherboard"),
        "existing_memory_type": hard.get("existing_memory_type"),
        "need_new_motherboard": hard.get("need_new_motherboard"),
        "ambiguities": sorted(hard.get("ambiguities") or []),
        "warnings": [],
    }
    return validate_profile(data)


def _raw_selected(result: dict[str, Any]) -> dict[str, Any] | None:
    selected_id = result.get("selected_variant_id")
    retrieval = result.get("retrieval") or {}
    if not isinstance(selected_id, str):
        return None
    return next(
        (
            item
            for item in retrieval.get("items") or []
            if isinstance(item, dict) and item.get("variant_id") == selected_id
        ),
        None,
    )


def _selected_facts(
    result: dict[str, Any],
    catalog: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Извлекает фактические id и карточки выбранного варианта из каталога."""
    selected = result.get("selected_variant")
    if not isinstance(selected, dict):
        return None
    raw = _raw_selected(result)
    if raw is None:
        return None
    rows = {row.get("component"): row for row in selected.get("components") or [] if isinstance(row, dict)}
    by_id = _catalog_by_id(catalog)
    cpu_row = rows.get("cpu")
    if not isinstance(cpu_row, dict):
        return None
    cpu = by_id.get(cpu_row.get("id"))
    if not cpu or cpu.get("category") != "cpu":
        return None
    gpu = None
    gpu_row = rows.get("gpu")
    if isinstance(gpu_row, dict):
        gpu = by_id.get(gpu_row.get("id"))
        if not gpu or gpu.get("category") != "gpu":
            return None
    motherboard = None
    motherboard_row = rows.get("motherboard")
    if isinstance(motherboard_row, dict):
        motherboard = by_id.get(motherboard_row.get("id"))
        if not motherboard or motherboard.get("category") != "motherboard":
            return None
    return {
        "selected": selected,
        "raw": raw,
        "rows": rows,
        "cpu": cpu,
        "gpu": gpu,
        "motherboard": motherboard,
        "cpu_row": cpu_row,
        "gpu_row": gpu_row,
        "motherboard_row": motherboard_row,
        "mode": selected.get("mode"),
        "motherboard_source": raw.get("motherboard_source"),
    }


def _resolved_reference_models(
    hard: dict[str, Any],
    profile: dict[str, Any],
    catalog: list[dict[str, Any]],
) -> dict[str, Any]:
    resolved: dict[str, Any] = {
        "cpu_id": None,
        "motherboard_id": None,
        "existing_motherboard_id": None,
    }
    if profile.get("cpu_model") is not None:
        cpu_res = resolve_cpu_model(profile["cpu_model"], catalog)
        if cpu_res["status"] == "resolved":
            resolved["cpu_id"] = cpu_res["item"]["id"]
    if profile.get("motherboard_model") is not None:
        mb_res = resolve_motherboard_model(profile["motherboard_model"], catalog)
        if mb_res["status"] == "resolved":
            resolved["motherboard_id"] = mb_res["item"]["id"]
    if profile.get("existing_motherboard") is not None:
        mb_res = resolve_motherboard_model(profile["existing_motherboard"], catalog)
        if mb_res["status"] == "resolved":
            resolved["existing_motherboard_id"] = mb_res["item"]["id"]
    return resolved


def _expected_board_present(hard: dict[str, Any], profile: dict[str, Any]) -> bool:
    if profile.get("existing_motherboard") is not None or profile.get("motherboard_model") is not None:
        return True
    if profile.get("need_new_motherboard") is True:
        return True
    if profile.get("need_new_motherboard") is False:
        return False
    return hard.get("budget_scope") in ("system", "cpu_gpu_mb")


def _check_critical_requirements(scenario: dict[str, Any], result: dict[str, Any]) -> str:
    hard = _hard_requirements(scenario)
    profile = result.get("profile")
    if not isinstance(profile, dict):
        return FAIL
    try:
        checked = validate_profile(profile)
    except Exception:
        return FAIL
    for field in CRITICAL_PROFILE_FIELDS:
        if checked.get(field) != hard.get(field):
            return FAIL
    if sorted(checked.get("ambiguities") or []) != sorted(hard.get("ambiguities") or []):
        return FAIL
    return PASS


def _check_task_solved(scenario: dict[str, Any], result: dict[str, Any]) -> str:
    if result.get("pipeline_status") != "ok":
        return FAIL
    hard = _hard_requirements(scenario)
    expected_status = hard.get("status")
    expected_outcome = hard.get("outcome") or OUTCOME_BY_STATUS.get(expected_status)
    retrieval = result.get("retrieval") or {}
    if result.get("status") != expected_status:
        return FAIL
    if sorted(retrieval.get("reasons") or []) != sorted(hard.get("reasons") or []):
        return FAIL
    rec = result.get("recommendation") or {}
    if not isinstance(rec, dict) or rec.get("outcome") != expected_outcome:
        return FAIL

    if expected_status == "ok":
        selected_id = result.get("selected_variant_id")
        selected = result.get("selected_variant")
        raw = _raw_selected(result)
        if not isinstance(selected, dict) or raw is None or not isinstance(selected_id, str):
            return FAIL
        # Допустим любой рассчитанный вариант, а не только конкретный variant_id.
        if selected_id != raw.get("variant_id") or rec.get("selected_variant_id") != selected_id:
            return FAIL
        if hard.get("mode") is not None and selected.get("mode") != hard.get("mode"):
            return FAIL
        if selected.get("compatibility", {}).get("status") not in ("compatible", "requires_check"):
            return FAIL
        return PASS

    if result.get("selected_variant") is not None or result.get("selected_variant_id") is not None:
        return FAIL
    if retrieval.get("items"):
        return FAIL
    if expected_status == "needs_clarification" and not rec.get("clarifying_question"):
        return FAIL
    if expected_status == "no_match" and not rec.get("no_match_explanation"):
        return FAIL
    return PASS


def _check_budget(scenario: dict[str, Any], result: dict[str, Any], catalog: list[dict[str, Any]]) -> str:
    if result.get("pipeline_status") != "ok" or result.get("status") != "ok":
        return NOT_APPLICABLE
    hard = _hard_requirements(scenario)
    facts = _selected_facts(result, catalog)
    if facts is None:
        return FAIL
    profile = _reference_profile(hard)
    plan = compute_budget_plan(profile)
    limit = plan["limit_rub"]
    if limit is None:
        return FAIL

    cpu = facts["cpu"]
    gpu = facts["gpu"]
    motherboard = facts["motherboard"]
    mode = facts["mode"]

    cpu_row = facts["cpu_row"]
    if cpu_row.get("cost_rub") != cpu.get("price_rub"):
        return FAIL
    cpu_gpu_total = cpu["price_rub"]
    if mode == "discrete":
        gpu_row = facts["gpu_row"]
        if gpu is None or not isinstance(gpu_row, dict) or gpu_row.get("cost_rub") != gpu.get("price_rub"):
            return FAIL
        cpu_gpu_total += gpu["price_rub"]
    elif mode == "igpu":
        if facts["gpu_row"] is not None or gpu is not None:
            return FAIL
    else:
        return FAIL

    models = _resolved_reference_models(hard, profile, catalog)
    expected_board = _expected_board_present(hard, profile)
    mb_row = facts["motherboard_row"]
    mb_source = facts["motherboard_source"]
    if expected_board != (motherboard is not None):
        return FAIL
    motherboard_cost = 0
    if motherboard is not None:
        if not isinstance(mb_row, dict):
            return FAIL
        if models["existing_motherboard_id"] is not None:
            if motherboard["id"] != models["existing_motherboard_id"] or mb_source != "existing":
                return FAIL
            if mb_row.get("cost_rub") != 0:
                return FAIL
            motherboard_cost = 0
        else:
            if mb_source not in ("selected_new", "specific_new"):
                return FAIL
            if mb_row.get("cost_rub") != motherboard["price_rub"]:
                return FAIL
            motherboard_cost = motherboard["price_rub"]
    elif mb_row is not None:
        return FAIL

    total = cpu_gpu_total + motherboard_cost
    bundle_limit = plan["bundle_limit_rub"]
    if total > limit or (bundle_limit is not None and cpu_gpu_total > bundle_limit):
        return FAIL

    expected_totals = {
        "scope": plan["scope"],
        "cpu_gpu_total_rub": cpu_gpu_total,
        "motherboard_cost_rub": motherboard_cost,
        "total_rub": total,
        "budget_rub": plan["budget_rub"],
        "reserve_rub": plan["reserve_rub"],
        "reserve_config_rub": plan["reserve_config_rub"],
        "limit_rub": limit,
        "remaining_rub": limit - total,
        "within_budget": True,
    }
    totals = facts["selected"].get("totals")
    if not isinstance(totals, dict):
        return FAIL
    for key, expected_value in expected_totals.items():
        if totals.get(key) != expected_value:
            return FAIL
    raw = facts["raw"]
    if raw.get("total_rub") != total or raw.get("cpu_gpu_total_rub") != cpu_gpu_total:
        return FAIL
    if raw.get("motherboard_cost_rub") != motherboard_cost:
        return FAIL
    return PASS


def _check_required_warnings(hard: dict[str, Any], result: dict[str, Any]) -> bool:
    retrieval = result.get("retrieval") or {}
    warnings = set(retrieval.get("warnings") or [])
    return set(hard.get("required_warnings") or []).issubset(warnings)


def _check_compatibility(scenario: dict[str, Any], result: dict[str, Any], catalog: list[dict[str, Any]]) -> str:
    if result.get("pipeline_status") != "ok" or result.get("status") != "ok":
        return NOT_APPLICABLE
    hard = _hard_requirements(scenario)
    if not _check_required_warnings(hard, result):
        return FAIL
    facts = _selected_facts(result, catalog)
    if facts is None:
        return FAIL
    profile = _reference_profile(hard)
    cpu = facts["cpu"]
    gpu = facts["gpu"]
    motherboard = facts["motherboard"]
    mode = facts["mode"]
    raw = facts["raw"]
    models = _resolved_reference_models(hard, profile, catalog)

    if hard.get("mode") is not None and mode != hard.get("mode"):
        return FAIL
    if hard.get("cpu_brand_required") is not None and cpu.get("vendor") != hard["cpu_brand_required"]:
        return FAIL
    if models["cpu_id"] is not None and cpu.get("id") != models["cpu_id"]:
        return FAIL
    if hard.get("socket_required") is not None and cpu.get("socket") != hard["socket_required"]:
        return FAIL
    if hard.get("gpu_brand_required") is not None:
        if mode != "discrete" or gpu is None or gpu.get("vendor") != hard["gpu_brand_required"]:
            return FAIL
    if hard.get("min_vram_gb") is not None:
        if mode != "discrete" or gpu is None or gpu.get("memory_gb", 0) < hard["min_vram_gb"]:
            return FAIL

    expected_board = _expected_board_present(hard, profile)
    if expected_board != (motherboard is not None):
        return FAIL
    if motherboard is not None:
        if models["existing_motherboard_id"] is not None:
            if motherboard["id"] != models["existing_motherboard_id"]:
                return FAIL
            if facts["motherboard_source"] != "existing":
                return FAIL
        elif models["motherboard_id"] is not None:
            if motherboard["id"] != models["motherboard_id"]:
                return FAIL
            if facts["motherboard_source"] != "specific_new":
                return FAIL
        elif facts["motherboard_source"] not in ("selected_new", "specific_new"):
            return FAIL

    try:
        from src.compatibility import check_candidate  # локальный импорт без циклов
    except Exception:  # pragma: no cover
        return FAIL
    report = check_candidate(
        profile,
        cpu,
        gpu,
        motherboard,
        mode=mode,
        existing_motherboard=models["existing_motherboard_id"] is not None,
    )
    if report["status"] == "incompatible":
        return FAIL
    compat = raw.get("compatibility")
    if not isinstance(compat, dict):
        return FAIL
    if compat.get("status") != report["status"]:
        return FAIL
    if sorted(compat.get("issues") or []) != sorted(report.get("issues") or []):
        return FAIL
    if sorted(compat.get("pending_issues") or []) != sorted(report.get("pending_issues") or []):
        return FAIL
    # Предупреждения о BIOS/частичной проверке должны соответствовать фактам.
    if not set(report.get("warnings") or []).issubset(set((result.get("retrieval") or {}).get("warnings") or [])):
        return FAIL
    actual_warnings = set((result.get("retrieval") or {}).get("warnings") or [])
    report_warnings = set(report.get("warnings") or [])
    if {w for w in actual_warnings if w.startswith("bios_")} != {
        w for w in report_warnings if w.startswith("bios_")
    }:
        # Неверное предупреждение о BIOS (лишнее или отсутствующее) не проходит.
        return FAIL
    if report["status"] == "requires_check":
        if compat.get("status") != "requires_check":
            return FAIL
    return PASS


def _check_catalog(scenario: dict[str, Any], result: dict[str, Any], catalog: list[dict[str, Any]]) -> str:
    if result.get("pipeline_status") != "ok" or result.get("status") != "ok":
        return NOT_APPLICABLE
    retrieval = result.get("retrieval") or {}
    items = retrieval.get("items") or []
    if not items:
        return FAIL
    by_id = _catalog_by_id(catalog)
    seen_ids: set[str] = set()
    for item in items:
        variant_id = item.get("variant_id")
        if not isinstance(variant_id, str) or variant_id in seen_ids:
            return FAIL
        seen_ids.add(variant_id)
        cpu = item.get("cpu")
        if not isinstance(cpu, dict) or by_id.get(cpu.get("id")) != cpu:
            return FAIL
        gpu = item.get("gpu")
        if gpu is not None and (not isinstance(gpu, dict) or by_id.get(gpu.get("id")) != gpu):
            return FAIL
        motherboard = item.get("motherboard")
        if motherboard is not None and (
            not isinstance(motherboard, dict) or by_id.get(motherboard.get("id")) != motherboard
        ):
            return FAIL
        expected_total = cpu.get("price_rub", 0)
        if gpu is not None:
            expected_total += gpu.get("price_rub", 0)
        if motherboard is not None and item.get("motherboard_source") != "existing":
            expected_total += motherboard.get("price_rub", 0)
        if item.get("total_rub") != expected_total:
            return FAIL
        try:
            summary = build_variant_summary(item, catalog)
        except Exception:
            return FAIL
        if summary["variant_id"] != variant_id:
            return FAIL

    selected = result.get("selected_variant")
    raw = _raw_selected(result)
    if not isinstance(selected, dict) or raw is None:
        return FAIL
    if selected.get("variant_id") != raw.get("variant_id"):
        return FAIL
    if result.get("selected_variant_id") != raw.get("variant_id"):
        return FAIL
    for row in selected.get("components") or []:
        if not isinstance(row, dict):
            return FAIL
        card = by_id.get(row.get("id"))
        if not card or card.get("category") != row.get("component"):
            return FAIL
        if card.get("name") != row.get("name") or card.get("price_rub") != row.get("price_rub"):
            return FAIL
    return PASS


def _check_response(scenario: dict[str, Any], result: dict[str, Any]) -> str:
    pipeline_status = result.get("pipeline_status")
    if pipeline_status in ("profile_extraction_error", "llm_transport_error", "catalog_error"):
        return NOT_APPLICABLE
    if pipeline_status != "ok":
        return FAIL
    rec = result.get("recommendation")
    retrieval = result.get("retrieval")
    if not isinstance(rec, dict) or not isinstance(retrieval, dict):
        return FAIL
    try:
        validate_recommendation_against_result(rec, retrieval)
    except RecommendationError:
        return FAIL
    if rec.get("outcome") != OUTCOME_BY_STATUS.get(result.get("status")):
        return FAIL
    if result.get("status") == "ok":
        if not isinstance(result.get("selected_variant"), dict) or not isinstance(result.get("selected_variant_id"), str):
            return FAIL
        if rec.get("selected_variant_id") != result.get("selected_variant_id"):
            return FAIL
    return PASS


def compute_criteria(
    scenario: dict[str, Any],
    result: dict[str, Any],
    catalog: list[dict[str, Any]],
) -> dict[str, str]:
    return {
        "task_solved": _check_task_solved(scenario, result),
        "budget_valid": _check_budget(scenario, result, catalog),
        "compatibility_valid": _check_compatibility(scenario, result, catalog),
        "catalog_valid": _check_catalog(scenario, result, catalog),
        "response_valid": _check_response(scenario, result),
        "critical_requirements_valid": _check_critical_requirements(scenario, result),
    }


def evaluate_scenario(
    scenario: dict[str, Any],
    result: dict[str, Any],
    catalog: list[dict[str, Any]],
) -> dict[str, Any]:
    criteria = compute_criteria(scenario, result, catalog)
    expected = scenario["expected_criteria"]
    mismatches = []
    for name in CRITERIA_NAMES:
        if expected.get(name) not in CRITERIA_VALUES:
            mismatches.append(
                {"criterion": name, "expected": expected.get(name), "actual": criteria[name], "error": "invalid_expected"}
            )
        elif criteria[name] != expected[name]:
            mismatches.append({"criterion": name, "expected": expected[name], "actual": criteria[name]})
    return {
        "id": scenario["id"],
        "criteria": criteria,
        "expected_criteria": expected,
        "mismatches": mismatches,
        "passed": not mismatches,
    }
