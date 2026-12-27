"""Детерминированный расчёт лимитов и стоимости с учебным резервом 15 000 ₽."""

from __future__ import annotations

from typing import Any

from src.pipeline.config import RESERVE_RUB


def derive_budget_scope(profile: dict[str, Any]) -> str | None:
    explicit = profile.get("budget_scope")
    if explicit is not None:
        return explicit
    if profile.get("budget_system_rub") is not None:
        return "system"
    if profile.get("budget_components_rub") is not None:
        return "cpu_gpu_mb"
    if profile.get("budget_bundle_rub") is not None:
        return "cpu_gpu"
    return None


def resolve_scope(profile: dict[str, Any], *, existing_motherboard: bool) -> str:
    """Возвращает фактический охват подбора для отображения и проверок."""
    if existing_motherboard:
        return "existing_motherboard"
    scope = derive_budget_scope(profile)
    if scope == "system":
        return "system"
    if scope == "cpu_gpu_mb":
        return "cpu_gpu_mb"
    if scope == "cpu_gpu":
        return "cpu_gpu"
    if scope is None:
        return "unknown"
    return scope


def compute_budget_plan(profile: dict[str, Any]) -> dict[str, Any]:
    scope = derive_budget_scope(profile)
    system_budget = profile.get("budget_system_rub")
    bundle_budget = profile.get("budget_bundle_rub")
    components_budget = profile.get("budget_components_rub")

    reserve_applied = RESERVE_RUB if scope == "system" else 0
    system_limit = system_budget - reserve_applied if system_budget is not None else None
    components_limit = components_budget
    bundle_limit = bundle_budget

    total_limits = [value for value in (system_limit, components_limit) if value is not None]
    if total_limits:
        total_limit = min(total_limits)
    elif bundle_limit is not None:
        total_limit = bundle_limit
    else:
        total_limit = None

    if scope == "system":
        primary_budget = system_budget
    elif scope == "cpu_gpu_mb":
        primary_budget = components_budget
    elif scope == "cpu_gpu":
        primary_budget = bundle_budget
    else:
        primary_budget = next(
            (value for value in (system_budget, components_budget, bundle_budget) if value is not None),
            None,
        )

    return {
        "scope": scope,
        "budget_rub": primary_budget,
        "reserve_rub": reserve_applied,
        "reserve_config_rub": RESERVE_RUB,
        "limit_rub": total_limit,
        "system_limit_rub": system_limit,
        "bundle_limit_rub": bundle_limit,
        "components_limit_rub": components_limit,
    }


def evaluate_candidate_budget(
    plan: dict[str, Any],
    *,
    cpu_price_rub: int,
    gpu_price_rub: int,
    motherboard_price_rub: int,
    existing_motherboard: bool = False,
    motherboard_included: bool = True,
) -> dict[str, Any]:
    motherboard_cost = 0 if (existing_motherboard or not motherboard_included) else motherboard_price_rub
    cpu_gpu_total = cpu_price_rub + gpu_price_rub
    total = cpu_gpu_total + motherboard_cost
    total_limit = plan["limit_rub"]
    bundle_limit = plan["bundle_limit_rub"]

    total_ok = total_limit is not None and total <= total_limit
    bundle_ok = bundle_limit is None or cpu_gpu_total <= bundle_limit
    ok = bool(total_ok and bundle_ok)

    return {
        "scope": plan["scope"],
        "budget_rub": plan["budget_rub"],
        "reserve_rub": plan["reserve_rub"],
        "reserve_config_rub": plan["reserve_config_rub"],
        "limit_rub": total_limit,
        "bundle_limit_rub": bundle_limit,
        "cpu_gpu_total_rub": cpu_gpu_total,
        "motherboard_cost_rub": motherboard_cost,
        "total_rub": total,
        "remaining_rub": (total_limit - total) if total_limit is not None else None,
        "within_budget": ok,
        "total_limit_ok": total_ok,
        "bundle_limit_ok": bundle_ok,
    }
