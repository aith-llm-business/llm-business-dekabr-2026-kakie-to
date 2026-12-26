"""Машинно проверяемые критерии успеха для сценариев checkpoint-3.2.

Критерии разделяют:
- корректность извлечения критических требований (не всего профиля побайтово);
- соблюдение исходных жёстких требований бюджета и совместимости решением;
- успешность бизнес-задачи (ожидаемый бизнес-исход и все применимые
  обязательные ограничения конечного результата);
- корректность фактов каталога и структурированного ответа.

`task_solved` считается решённой только при совпадении ожидаемого бизнес-исхода
и отсутствии нарушений обязательных критериев конечного результата
(`budget_valid`, `compatibility_valid`, `catalog_valid`, `response_valid`).
Диагностическая точность извлечения профиля (`critical_requirements_valid`)
хранится отдельно и сама по себе не превращает корректный конечный результат
в провал задачи.

Предпочтения и необязательные детали профиля не считаются критическими.
При нескольких допустимых вариантах принимается любой валидный вариант.
"""

from __future__ import annotations

from typing import Any, Mapping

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
MANDATORY_RESULT_CRITERIA = (
    "budget_valid",
    "compatibility_valid",
    "catalog_valid",
    "response_valid",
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
_ISSUE_FIELDS = {
    "socket_mismatch": "socket_required",
    "memory_incompatible": "existing_memory_type",
    "cpu_not_supported_by_motherboard": "motherboard_model",
    "no_igpu": "graphics_mode",
    "cpu_model_brand_mismatch": "cpu_brand_required",
}


def _diag(
    code: str,
    field: str | None = None,
    requirement: str | None = None,
) -> dict[str, Any]:
    """Безопасная запись диагностики: только внутренний код и имя поля/требования."""
    item: dict[str, Any] = {"code": code}
    if field is not None:
        item["field"] = field
    if requirement is not None:
        item["requirement"] = requirement
    return item


def is_solved(criteria: Any) -> bool:
    """Единое определение solved для журнала, CLI, статистики и Langfuse.

    `task_solved` уже учитывает обязательные критерии конечного результата;
    дополнительная проверка не даёт считать решённым противоречивый набор
    критериев из старых/повреждённых журналов.
    """
    if not isinstance(criteria, Mapping):
        return False
    if criteria.get("task_solved") != PASS:
        return False
    return all(criteria.get(name) != FAIL for name in MANDATORY_RESULT_CRITERIA)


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


def _check_critical_requirements(scenario: dict[str, Any], result: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    hard = _hard_requirements(scenario)
    profile = result.get("profile")
    if not isinstance(profile, dict):
        return FAIL, [_diag("profile_missing", "profile")]
    try:
        checked = validate_profile(profile)
    except Exception:
        return FAIL, [_diag("profile_invalid", "profile")]
    diagnostics: list[dict[str, Any]] = []
    for field in CRITICAL_PROFILE_FIELDS:
        if checked.get(field) != hard.get(field):
            diagnostics.append(_diag("profile_field_mismatch", field))
    if sorted(checked.get("ambiguities") or []) != sorted(hard.get("ambiguities") or []):
        diagnostics.append(_diag("profile_field_mismatch", "ambiguities"))
    if diagnostics:
        return FAIL, diagnostics
    return PASS, []


def _check_task_solved(
    scenario: dict[str, Any],
    result: dict[str, Any],
    criteria: Mapping[str, str],
) -> tuple[str, list[dict[str, Any]]]:
    diagnostics: list[dict[str, Any]] = []
    if result.get("pipeline_status") != "ok":
        return FAIL, [_diag("pipeline_status_not_ok", "pipeline_status")]
    hard = _hard_requirements(scenario)
    expected_status = hard.get("status")
    expected_outcome = hard.get("outcome") or OUTCOME_BY_STATUS.get(expected_status)
    retrieval = result.get("retrieval") or {}
    if result.get("status") != expected_status:
        diagnostics.append(_diag("status_mismatch", "status"))
    if sorted(retrieval.get("reasons") or []) != sorted(hard.get("reasons") or []):
        diagnostics.append(_diag("reasons_mismatch", "retrieval.reasons"))
    raw_rec = result.get("recommendation")
    rec = raw_rec if isinstance(raw_rec, dict) else {}
    if not isinstance(raw_rec, dict) or rec.get("outcome") != expected_outcome:
        diagnostics.append(_diag("outcome_mismatch", "recommendation.outcome"))

    if expected_status == "ok":
        selected_id = result.get("selected_variant_id")
        selected = result.get("selected_variant")
        raw = _raw_selected(result)
        if not isinstance(selected, dict) or raw is None or not isinstance(selected_id, str):
            diagnostics.append(_diag("selected_variant_missing", "selected_variant"))
        else:
            # Допустим любой рассчитанный вариант, а не только конкретный variant_id.
            if selected_id != raw.get("variant_id") or rec.get("selected_variant_id") != selected_id:
                diagnostics.append(_diag("variant_reference_mismatch", "selected_variant_id"))
            if hard.get("mode") is not None and selected.get("mode") != hard.get("mode"):
                diagnostics.append(_diag("mode_mismatch", "mode"))
            compat = selected.get("compatibility")
            compat_status = compat.get("status") if isinstance(compat, dict) else None
            if compat_status not in ("compatible", "requires_check"):
                diagnostics.append(_diag("selected_compatibility_invalid", "compatibility.status"))
        for name in MANDATORY_RESULT_CRITERIA:
            if criteria.get(name) != PASS:
                diagnostics.append(_diag("mandatory_criterion_failed", name))
    else:
        if result.get("selected_variant") is not None or result.get("selected_variant_id") is not None:
            diagnostics.append(_diag("unexpected_selected_variant", "selected_variant"))
        if retrieval.get("items"):
            diagnostics.append(_diag("unexpected_retrieval_items", "retrieval.items"))
        if expected_status == "needs_clarification" and not rec.get("clarifying_question"):
            diagnostics.append(_diag("clarifying_question_missing", "recommendation.clarifying_question"))
        if expected_status == "no_match" and not rec.get("no_match_explanation"):
            diagnostics.append(_diag("no_match_explanation_missing", "recommendation.no_match_explanation"))
        if criteria.get("response_valid") != PASS:
            diagnostics.append(_diag("mandatory_criterion_failed", "response_valid"))
        for name in ("budget_valid", "compatibility_valid", "catalog_valid"):
            if criteria.get(name) != NOT_APPLICABLE:
                diagnostics.append(_diag("mandatory_criterion_failed", name))

    if diagnostics:
        return FAIL, diagnostics
    return PASS, []


def _check_budget(
    scenario: dict[str, Any],
    result: dict[str, Any],
    catalog: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    if result.get("pipeline_status") != "ok" or result.get("status") != "ok":
        return NOT_APPLICABLE, []
    hard = _hard_requirements(scenario)
    facts = _selected_facts(result, catalog)
    if facts is None:
        return FAIL, [_diag("selected_variant_unavailable", "selected_variant")]
    profile = _reference_profile(hard)
    plan = compute_budget_plan(profile)
    limit = plan["limit_rub"]
    if limit is None:
        return FAIL, [_diag("budget_limit_missing", "budget_scope")]

    cpu = facts["cpu"]
    gpu = facts["gpu"]
    motherboard = facts["motherboard"]
    mode = facts["mode"]

    cpu_row = facts["cpu_row"]
    if cpu_row.get("cost_rub") != cpu.get("price_rub"):
        return FAIL, [_diag("catalog_price_mismatch", "cpu.cost_rub")]
    cpu_gpu_total = cpu["price_rub"]
    if mode == "discrete":
        gpu_row = facts["gpu_row"]
        if gpu is None or not isinstance(gpu_row, dict):
            return FAIL, [_diag("selected_gpu_missing", "gpu")]
        if gpu_row.get("cost_rub") != gpu.get("price_rub"):
            return FAIL, [_diag("catalog_price_mismatch", "gpu.cost_rub")]
        cpu_gpu_total += gpu["price_rub"]
    elif mode == "igpu":
        if facts["gpu_row"] is not None or gpu is not None:
            return FAIL, [_diag("unexpected_gpu_in_igpu_mode", "gpu")]
    else:
        return FAIL, [_diag("graphics_mode_invalid", "mode")]

    models = _resolved_reference_models(hard, profile, catalog)
    expected_board = _expected_board_present(hard, profile)
    mb_row = facts["motherboard_row"]
    mb_source = facts["motherboard_source"]
    if expected_board != (motherboard is not None):
        return FAIL, [_diag("motherboard_presence_mismatch", "motherboard")]
    motherboard_cost = 0
    if motherboard is not None:
        if not isinstance(mb_row, dict):
            return FAIL, [_diag("motherboard_cost_missing", "motherboard")]
        if models["existing_motherboard_id"] is not None:
            if motherboard["id"] != models["existing_motherboard_id"]:
                return FAIL, [_diag("existing_motherboard_mismatch", "existing_motherboard")]
            if mb_source != "existing":
                return FAIL, [_diag("motherboard_source_mismatch", "motherboard_source")]
            if mb_row.get("cost_rub") != 0:
                return FAIL, [_diag("existing_motherboard_cost_mismatch", "motherboard.cost_rub")]
            motherboard_cost = 0
        else:
            if mb_source not in ("selected_new", "specific_new"):
                return FAIL, [_diag("motherboard_source_mismatch", "motherboard_source")]
            if mb_row.get("cost_rub") != motherboard["price_rub"]:
                return FAIL, [_diag("catalog_price_mismatch", "motherboard.cost_rub")]
            motherboard_cost = motherboard["price_rub"]
    elif mb_row is not None:
        return FAIL, [_diag("unexpected_motherboard_row", "motherboard")]

    total = cpu_gpu_total + motherboard_cost
    bundle_limit = plan["bundle_limit_rub"]
    if total > limit:
        return FAIL, [_diag("budget_exceeded", "total_rub")]
    if bundle_limit is not None and cpu_gpu_total > bundle_limit:
        return FAIL, [_diag("budget_bundle_exceeded", "bundle_limit_rub")]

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
        return FAIL, [_diag("totals_missing", "totals")]
    diagnostics: list[dict[str, Any]] = []
    for key, expected_value in expected_totals.items():
        if totals.get(key) != expected_value:
            diagnostics.append(_diag("totals_mismatch", f"totals.{key}"))
    raw = facts["raw"]
    if raw.get("total_rub") != total:
        diagnostics.append(_diag("raw_total_mismatch", "raw.total_rub"))
    if raw.get("cpu_gpu_total_rub") != cpu_gpu_total:
        diagnostics.append(_diag("raw_total_mismatch", "raw.cpu_gpu_total_rub"))
    if raw.get("motherboard_cost_rub") != motherboard_cost:
        diagnostics.append(_diag("raw_total_mismatch", "raw.motherboard_cost_rub"))
    if diagnostics:
        return FAIL, diagnostics
    return PASS, []


def _required_warning_diagnostics(hard: dict[str, Any], result: dict[str, Any]) -> list[dict[str, Any]]:
    retrieval = result.get("retrieval") or {}
    warnings = set(retrieval.get("warnings") or [])
    missing = sorted(set(hard.get("required_warnings") or []) - warnings)
    return [
        _diag("required_warning_missing", "required_warnings", requirement=warning)
        for warning in missing
    ]


def _check_compatibility(
    scenario: dict[str, Any],
    result: dict[str, Any],
    catalog: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    if result.get("pipeline_status") != "ok" or result.get("status") != "ok":
        return NOT_APPLICABLE, []
    hard = _hard_requirements(scenario)
    missing_warnings = _required_warning_diagnostics(hard, result)
    if missing_warnings:
        return FAIL, missing_warnings
    facts = _selected_facts(result, catalog)
    if facts is None:
        return FAIL, [_diag("selected_variant_unavailable", "selected_variant")]
    profile = _reference_profile(hard)
    cpu = facts["cpu"]
    gpu = facts["gpu"]
    motherboard = facts["motherboard"]
    mode = facts["mode"]
    raw = facts["raw"]
    models = _resolved_reference_models(hard, profile, catalog)

    if hard.get("mode") is not None and mode != hard.get("mode"):
        return FAIL, [_diag("hard_requirement_mismatch", "mode")]
    if hard.get("cpu_brand_required") is not None and cpu.get("vendor") != hard["cpu_brand_required"]:
        return FAIL, [_diag("hard_requirement_mismatch", "cpu_brand_required")]
    if models["cpu_id"] is not None and cpu.get("id") != models["cpu_id"]:
        return FAIL, [_diag("hard_requirement_mismatch", "cpu_model")]
    if hard.get("socket_required") is not None and cpu.get("socket") != hard["socket_required"]:
        return FAIL, [_diag("hard_requirement_mismatch", "socket_required")]
    if hard.get("gpu_brand_required") is not None:
        if mode != "discrete" or gpu is None or gpu.get("vendor") != hard["gpu_brand_required"]:
            return FAIL, [_diag("hard_requirement_mismatch", "gpu_brand_required")]
    if hard.get("min_vram_gb") is not None:
        if mode != "discrete" or gpu is None or gpu.get("memory_gb", 0) < hard["min_vram_gb"]:
            return FAIL, [_diag("hard_requirement_mismatch", "min_vram_gb")]

    expected_board = _expected_board_present(hard, profile)
    if expected_board != (motherboard is not None):
        return FAIL, [_diag("hard_requirement_mismatch", "motherboard")]
    if motherboard is not None:
        if models["existing_motherboard_id"] is not None:
            if motherboard["id"] != models["existing_motherboard_id"]:
                return FAIL, [_diag("hard_requirement_mismatch", "existing_motherboard")]
            if facts["motherboard_source"] != "existing":
                return FAIL, [_diag("hard_requirement_mismatch", "motherboard_source")]
        elif models["motherboard_id"] is not None:
            if motherboard["id"] != models["motherboard_id"]:
                return FAIL, [_diag("hard_requirement_mismatch", "motherboard_model")]
            if facts["motherboard_source"] != "specific_new":
                return FAIL, [_diag("hard_requirement_mismatch", "motherboard_source")]
        elif facts["motherboard_source"] not in ("selected_new", "specific_new"):
            return FAIL, [_diag("hard_requirement_mismatch", "motherboard_source")]

    try:
        from src.compatibility import check_candidate  # локальный импорт без циклов
    except Exception:  # pragma: no cover
        return FAIL, [_diag("compatibility_checker_unavailable", "compatibility")]
    report = check_candidate(
        profile,
        cpu,
        gpu,
        motherboard,
        mode=mode,
        existing_motherboard=models["existing_motherboard_id"] is not None,
    )
    if report["status"] == "incompatible":
        issues = sorted(report.get("issues") or [])
        if issues:
            return FAIL, [
                _diag(
                    "compatibility_incompatible",
                    _ISSUE_FIELDS.get(issue),
                    requirement=issue,
                )
                for issue in issues
            ]
        return FAIL, [_diag("compatibility_incompatible", "compatibility")]
    compat = raw.get("compatibility")
    if not isinstance(compat, dict):
        return FAIL, [_diag("compatibility_report_missing", "compatibility")]
    diagnostics: list[dict[str, Any]] = []
    if compat.get("status") != report["status"]:
        diagnostics.append(_diag("compatibility_status_mismatch", "compatibility.status"))
    if sorted(compat.get("issues") or []) != sorted(report.get("issues") or []):
        diagnostics.append(_diag("compatibility_issues_mismatch", "compatibility.issues"))
    if sorted(compat.get("pending_issues") or []) != sorted(report.get("pending_issues") or []):
        diagnostics.append(_diag("compatibility_pending_issues_mismatch", "compatibility.pending_issues"))

    actual_warnings = set((result.get("retrieval") or {}).get("warnings") or [])
    report_warnings = set(report.get("warnings") or [])
    # Предупреждения о BIOS/частичной проверке должны соответствовать фактам.
    for warning in sorted(report_warnings - actual_warnings):
        diagnostics.append(_diag("compatibility_warning_missing", "warnings", requirement=warning))
    actual_bios = {w for w in actual_warnings if w.startswith("bios_")}
    report_bios = {w for w in report_warnings if w.startswith("bios_")}
    if actual_bios != report_bios:
        # Неверное предупреждение о BIOS (лишнее или отсутствующее) не проходит.
        for warning in sorted(report_bios - actual_bios):
            diagnostics.append(_diag("bios_warning_missing", "warnings", requirement=warning))
        for warning in sorted(actual_bios - report_bios):
            diagnostics.append(_diag("bios_warning_unexpected", "warnings", requirement=warning))
    if report["status"] == "requires_check" and compat.get("status") != "requires_check":
        diagnostics.append(_diag("compatibility_status_mismatch", "compatibility.status"))
    if diagnostics:
        return FAIL, diagnostics
    return PASS, []


def _check_catalog(
    scenario: dict[str, Any],
    result: dict[str, Any],
    catalog: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    if result.get("pipeline_status") != "ok" or result.get("status") != "ok":
        return NOT_APPLICABLE, []
    retrieval = result.get("retrieval") or {}
    items = retrieval.get("items") or []
    if not items:
        return FAIL, [_diag("retrieval_items_missing", "retrieval.items")]
    by_id = _catalog_by_id(catalog)
    seen_ids: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            return FAIL, [_diag("retrieval_item_invalid", "retrieval.items")]
        variant_id = item.get("variant_id")
        if not isinstance(variant_id, str):
            return FAIL, [_diag("variant_id_invalid", "variant_id")]
        if variant_id in seen_ids:
            return FAIL, [_diag("variant_id_duplicate", "variant_id")]
        seen_ids.add(variant_id)
        cpu = item.get("cpu")
        if not isinstance(cpu, dict) or by_id.get(cpu.get("id")) != cpu:
            return FAIL, [_diag("catalog_card_mismatch", "cpu")]
        gpu = item.get("gpu")
        if gpu is not None and (not isinstance(gpu, dict) or by_id.get(gpu.get("id")) != gpu):
            return FAIL, [_diag("catalog_card_mismatch", "gpu")]
        motherboard = item.get("motherboard")
        if motherboard is not None and (
            not isinstance(motherboard, dict) or by_id.get(motherboard.get("id")) != motherboard
        ):
            return FAIL, [_diag("catalog_card_mismatch", "motherboard")]
        expected_total = cpu.get("price_rub", 0)
        if gpu is not None:
            expected_total += gpu.get("price_rub", 0)
        if motherboard is not None and item.get("motherboard_source") != "existing":
            expected_total += motherboard.get("price_rub", 0)
        if item.get("total_rub") != expected_total:
            return FAIL, [_diag("variant_total_mismatch", "total_rub")]
        try:
            summary = build_variant_summary(item, catalog)
        except Exception:
            return FAIL, [_diag("variant_summary_invalid", "variant_id")]
        if summary["variant_id"] != variant_id:
            return FAIL, [_diag("variant_summary_invalid", "variant_id")]

    selected = result.get("selected_variant")
    raw = _raw_selected(result)
    if not isinstance(selected, dict) or raw is None:
        return FAIL, [_diag("selected_variant_missing", "selected_variant")]
    if selected.get("variant_id") != raw.get("variant_id"):
        return FAIL, [_diag("variant_id_mismatch", "selected_variant.variant_id")]
    if result.get("selected_variant_id") != raw.get("variant_id"):
        return FAIL, [_diag("variant_id_mismatch", "selected_variant_id")]
    for row in selected.get("components") or []:
        if not isinstance(row, dict):
            return FAIL, [_diag("catalog_card_mismatch", "components")]
        card = by_id.get(row.get("id"))
        if not card or card.get("category") != row.get("component"):
            return FAIL, [_diag("catalog_card_mismatch", "components.id")]
        if card.get("name") != row.get("name"):
            return FAIL, [_diag("catalog_card_mismatch", "components.name")]
        if card.get("price_rub") != row.get("price_rub"):
            return FAIL, [_diag("catalog_card_mismatch", "components.price_rub")]
    return PASS, []


def _check_response(
    scenario: dict[str, Any],
    result: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    pipeline_status = result.get("pipeline_status")
    if pipeline_status in ("profile_extraction_error", "llm_transport_error", "catalog_error"):
        return NOT_APPLICABLE, []
    if pipeline_status != "ok":
        return FAIL, [_diag("pipeline_status_not_ok", "pipeline_status")]
    rec = result.get("recommendation")
    retrieval = result.get("retrieval")
    if not isinstance(rec, dict):
        return FAIL, [_diag("recommendation_missing", "recommendation")]
    if not isinstance(retrieval, dict):
        return FAIL, [_diag("retrieval_missing", "retrieval")]
    try:
        validate_recommendation_against_result(rec, retrieval)
    except RecommendationError:
        return FAIL, [_diag("recommendation_invalid", "recommendation")]
    if rec.get("outcome") != OUTCOME_BY_STATUS.get(result.get("status")):
        return FAIL, [_diag("outcome_mismatch", "recommendation.outcome")]
    if result.get("status") == "ok":
        if not isinstance(result.get("selected_variant"), dict) or not isinstance(
            result.get("selected_variant_id"), str
        ):
            return FAIL, [_diag("selected_variant_missing", "selected_variant")]
        if rec.get("selected_variant_id") != result.get("selected_variant_id"):
            return FAIL, [_diag("recommendation_variant_mismatch", "recommendation.selected_variant_id")]
    return PASS, []


def compute_criteria_with_diagnostics(
    scenario: dict[str, Any],
    result: dict[str, Any],
    catalog: list[dict[str, Any]],
) -> tuple[dict[str, str], dict[str, list[dict[str, Any]]]]:
    criteria: dict[str, str] = {}
    diagnostics: dict[str, list[dict[str, Any]]] = {}

    budget, budget_diags = _check_budget(scenario, result, catalog)
    criteria["budget_valid"] = budget
    diagnostics["budget_valid"] = budget_diags

    compatibility, compatibility_diags = _check_compatibility(scenario, result, catalog)
    criteria["compatibility_valid"] = compatibility
    diagnostics["compatibility_valid"] = compatibility_diags

    catalog_value, catalog_diags = _check_catalog(scenario, result, catalog)
    criteria["catalog_valid"] = catalog_value
    diagnostics["catalog_valid"] = catalog_diags

    response, response_diags = _check_response(scenario, result)
    criteria["response_valid"] = response
    diagnostics["response_valid"] = response_diags

    critical, critical_diags = _check_critical_requirements(scenario, result)
    criteria["critical_requirements_valid"] = critical
    diagnostics["critical_requirements_valid"] = critical_diags

    task_solved, task_diags = _check_task_solved(scenario, result, criteria)
    criteria["task_solved"] = task_solved
    diagnostics["task_solved"] = task_diags

    ordered_criteria = {name: criteria[name] for name in CRITERIA_NAMES}
    ordered_diagnostics = {name: diagnostics[name] for name in CRITERIA_NAMES}
    return ordered_criteria, ordered_diagnostics


def compute_criteria(
    scenario: dict[str, Any],
    result: dict[str, Any],
    catalog: list[dict[str, Any]],
) -> dict[str, str]:
    criteria, _diagnostics = compute_criteria_with_diagnostics(scenario, result, catalog)
    return criteria


def evaluate_scenario(
    scenario: dict[str, Any],
    result: dict[str, Any],
    catalog: list[dict[str, Any]],
) -> dict[str, Any]:
    criteria, diagnostics = compute_criteria_with_diagnostics(scenario, result, catalog)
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
        "criteria_diagnostics": diagnostics,
        "expected_criteria": expected,
        "mismatches": mismatches,
        "passed": not mismatches,
    }
