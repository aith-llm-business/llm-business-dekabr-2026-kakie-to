"""Машинно проверяемые критерии успеха для сценариев checkpoint-3.1."""

from __future__ import annotations

from typing import Any

from src.pricing import compute_budget_plan

from .offer import build_variant_summary
from .recommendation import RecommendationError, validate_recommendation_against_result
from .resolver import resolve_motherboard_model

CRITERIA_NAMES = ("task_solved", "budget_valid", "compatibility_valid", "catalog_valid", "response_valid")
PASS = "pass"
FAIL = "fail"
NOT_APPLICABLE = "not_applicable"
CRITERIA_VALUES = (PASS, FAIL, NOT_APPLICABLE)


def _catalog_by_id(catalog: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {item["id"]: item for item in catalog}


def _actual_selection(result: dict[str, Any]) -> dict[str, Any] | None:
    selected = result.get("selected_variant")
    if not isinstance(selected, dict):
        return None
    retrieval = result.get("retrieval") or {}
    variant_id = result.get("selected_variant_id")
    raw = next(
        (item for item in retrieval.get("items") or [] if item.get("variant_id") == variant_id),
        None,
    )
    if raw is None:
        return None
    return {
        "variant_id": variant_id,
        "mode": selected.get("mode"),
        "cpu_id": (raw.get("cpu") or {}).get("id"),
        "gpu_id": (raw.get("gpu") or {}).get("id") if raw.get("gpu") is not None else None,
        "motherboard_id": (raw.get("motherboard") or {}).get("id") if raw.get("motherboard") is not None else None,
        "compatibility_status": (raw.get("compatibility") or {}).get("status"),
    }


def _check_task_solved(scenario: dict[str, Any], result: dict[str, Any]) -> str:
    if result.get("pipeline_status") != "ok":
        return FAIL
    expected = scenario["expected_outcome"]
    retrieval = result.get("retrieval") or {}
    if result.get("status") != expected["status"]:
        return FAIL
    if sorted(retrieval.get("reasons") or []) != sorted(expected.get("reasons") or []):
        return FAIL
    rec = result.get("recommendation") or {}
    expected_outcomes = {
        "ok": "recommendation",
        "needs_clarification": "clarification",
        "no_match": "no_match",
    }
    if rec.get("outcome") != expected_outcomes[expected["status"]]:
        return FAIL
    selected_variant = result.get("selected_variant")
    expected_selection = expected.get("selected")
    actual_selection = _actual_selection(result)
    if expected_selection is None:
        if actual_selection is not None or selected_variant is not None or result.get("selected_variant_id") is not None:
            return FAIL
        if expected["status"] == "needs_clarification" and not rec.get("clarifying_question"):
            return FAIL
        if expected["status"] == "no_match" and not rec.get("no_match_explanation"):
            return FAIL
        return PASS
    if actual_selection is None or not isinstance(selected_variant, dict):
        return FAIL
    for key in ("variant_id", "mode", "cpu_id", "gpu_id", "motherboard_id", "compatibility_status"):
        if key in expected_selection and expected_selection[key] != actual_selection.get(key):
            return FAIL
    if result.get("selected_variant_id") != expected_selection.get("variant_id"):
        return FAIL
    return PASS


def _check_budget(scenario: dict[str, Any], result: dict[str, Any], catalog: list[dict[str, Any]]) -> str:
    selected = result.get("selected_variant")
    if result.get("pipeline_status") != "ok" or not isinstance(selected, dict):
        return NOT_APPLICABLE
    profile = result.get("profile") or {}
    by_id = _catalog_by_id(catalog)
    rows = {row.get("component"): row for row in selected.get("components") or []}
    cpu_row = rows.get("cpu")
    if not cpu_row or cpu_row.get("id") not in by_id:
        return FAIL
    cpu = by_id[cpu_row["id"]]
    if cpu.get("category") != "cpu" or cpu_row.get("cost_rub") != cpu.get("price_rub"):
        return FAIL
    cpu_gpu_total = cpu["price_rub"]
    if selected.get("mode") == "discrete":
        gpu_row = rows.get("gpu")
        if not gpu_row or gpu_row.get("id") not in by_id:
            return FAIL
        gpu = by_id[gpu_row["id"]]
        if gpu.get("category") != "gpu" or gpu_row.get("cost_rub") != gpu.get("price_rub"):
            return FAIL
        cpu_gpu_total += gpu["price_rub"]
    elif selected.get("mode") == "igpu":
        if "gpu" in rows:
            return FAIL
    else:
        return FAIL

    motherboard_cost = 0
    mb_row = rows.get("motherboard")
    if mb_row is not None:
        mb_id = mb_row.get("id")
        if mb_id not in by_id:
            return FAIL
        mb = by_id[mb_id]
        if mb.get("category") != "motherboard":
            return FAIL
        resolved_existing = None
        if profile.get("existing_motherboard"):
            resolved_existing = resolve_motherboard_model(profile["existing_motherboard"], catalog)
        is_existing = bool(
            resolved_existing
            and resolved_existing["status"] == "resolved"
            and resolved_existing["item"]["id"] == mb_id
        )
        if is_existing:
            if mb_row.get("cost_rub") != 0:
                return FAIL
            motherboard_cost = 0
        else:
            if mb_row.get("cost_rub") != mb["price_rub"]:
                return FAIL
            motherboard_cost = mb["price_rub"]

    total = cpu_gpu_total + motherboard_cost
    plan = compute_budget_plan(profile)
    limit = plan["limit_rub"]
    bundle_limit = plan["bundle_limit_rub"]
    if limit is None:
        return FAIL
    within = total <= limit and (bundle_limit is None or cpu_gpu_total <= bundle_limit)
    if not within:
        return FAIL

    totals = selected.get("totals") or {}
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
    for key, expected_value in expected_totals.items():
        if totals.get(key) != expected_value:
            return FAIL
    return PASS


def _check_compatibility(scenario: dict[str, Any], result: dict[str, Any], catalog: list[dict[str, Any]]) -> str:
    selected = result.get("selected_variant")
    if result.get("pipeline_status") != "ok" or not isinstance(selected, dict):
        return NOT_APPLICABLE
    profile = result.get("profile") or {}
    by_id = _catalog_by_id(catalog)
    rows = {row.get("component"): row for row in selected.get("components") or []}
    cpu = by_id.get((rows.get("cpu") or {}).get("id"))
    if not cpu or cpu.get("category") != "cpu":
        return FAIL
    if profile.get("socket_required") is not None and cpu.get("socket") != profile["socket_required"]:
        return FAIL
    if profile.get("cpu_brand_required") is not None and cpu.get("vendor") != profile["cpu_brand_required"]:
        return FAIL
    gpu = by_id.get((rows.get("gpu") or {}).get("id")) if rows.get("gpu") else None
    motherboard = by_id.get((rows.get("motherboard") or {}).get("id")) if rows.get("motherboard") else None
    mode = selected.get("mode")
    if mode == "igpu":
        if gpu is not None or not cpu.get("graphics"):
            return FAIL
    elif mode == "discrete":
        if gpu is None or gpu.get("category") != "gpu":
            return FAIL
    else:
        return FAIL

    hard_issue = False
    requires_check = False
    if motherboard is not None:
        if motherboard.get("category") != "motherboard" or cpu["socket"] != motherboard["socket"]:
            hard_issue = True
        support = next((e for e in motherboard.get("cpu_support", []) if e.get("cpu_id") == cpu["id"]), None)
        if support is None:
            requires_check = True
        elif support.get("status") == "unsupported":
            hard_issue = True
        elif support.get("status") == "bios_update_required" or support.get("min_bios_version"):
            requires_check = True
        existing_memory = profile.get("existing_memory_type")
        if existing_memory is not None:
            if existing_memory not in cpu.get("memory_types", []) or motherboard.get("memory_type") != existing_memory:
                hard_issue = True
        if motherboard.get("memory_type") not in cpu.get("memory_types", []):
            hard_issue = True
    else:
        existing_memory = profile.get("existing_memory_type")
        if existing_memory is not None and existing_memory not in cpu.get("memory_types", []):
            hard_issue = True
        if mode == "igpu" and not cpu.get("graphics"):
            hard_issue = True

    computed_status = "incompatible" if hard_issue else ("requires_check" if requires_check else "compatible")
    compat = selected.get("compatibility")
    if not isinstance(compat, dict):
        return FAIL
    if compat.get("status") != computed_status:
        return FAIL
    if computed_status == "incompatible":
        return FAIL
    checks = compat.get("checks")
    if not isinstance(checks, list):
        return FAIL
    if any(check.get("status") == "incompatible" for check in checks):
        return FAIL
    if computed_status == "requires_check" and not any(
        check.get("status") in ("requires_check", "insufficient_data") for check in checks
    ):
        return FAIL
    retrieval = result.get("retrieval") or {}
    if bool(retrieval.get("full_system_checked")) != (motherboard is not None):
        return FAIL
    if motherboard is None and "partial_compatibility_check" not in (retrieval.get("warnings") or []):
        return FAIL
    return PASS


def _check_catalog(scenario: dict[str, Any], result: dict[str, Any], catalog: list[dict[str, Any]]) -> str:
    retrieval = result.get("retrieval") or {}
    items = retrieval.get("items") or []
    if result.get("pipeline_status") != "ok" or not items:
        return NOT_APPLICABLE
    by_id = _catalog_by_id(catalog)
    seen_ids: set[str] = set()
    for item in items:
        variant_id = item.get("variant_id")
        if variant_id in seen_ids:
            return FAIL
        seen_ids.add(variant_id)
        cpu = item.get("cpu")
        if not isinstance(cpu, dict) or by_id.get(cpu.get("id")) != cpu:
            return FAIL
        gpu = item.get("gpu")
        if gpu is not None and (not isinstance(gpu, dict) or by_id.get(gpu.get("id")) != gpu):
            return FAIL
        motherboard = item.get("motherboard")
        if motherboard is not None and (not isinstance(motherboard, dict) or by_id.get(motherboard.get("id")) != motherboard):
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
    if isinstance(selected, dict):
        for row in selected.get("components") or []:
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
    if rec.get("outcome") != {"ok": "recommendation", "needs_clarification": "clarification", "no_match": "no_match"}.get(
        result.get("status")
    ):
        return FAIL
    if result.get("status") == "ok":
        if not isinstance(result.get("selected_variant"), dict):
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
            mismatches.append({"criterion": name, "expected": expected.get(name), "actual": criteria[name], "error": "invalid_expected"})
        elif criteria[name] != expected[name]:
            mismatches.append({"criterion": name, "expected": expected[name], "actual": criteria[name]})
    return {
        "id": scenario["id"],
        "criteria": criteria,
        "expected_criteria": expected,
        "mismatches": mismatches,
        "passed": not mismatches,
    }
