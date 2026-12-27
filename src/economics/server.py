"""Расчёт нагрузки, мощности, постоянных/переменных расходов и пересечений API/сервер."""

from __future__ import annotations

from decimal import Decimal, ROUND_FLOOR
from typing import Any, Mapping

from src.telemetry.usage import canonical_usage

from .config import EconomicsError, decimal_value


def compute_compute_time(
    input_tokens: int,
    output_tokens: int,
    calls: int,
    *,
    input_speed_tokens_per_sec: Any,
    output_speed_tokens_per_sec: Any,
    overhead_seconds_per_call: Any,
    solved: int,
) -> Decimal | None:
    """T = (sum_input/input_speed + sum_output/output_speed + calls*overhead) / solved."""
    if solved < 0:
        raise EconomicsError("Число решённых задач не может быть отрицательным.")
    if solved == 0:
        return None
    input_speed = decimal_value(input_speed_tokens_per_sec, "input_tokens_per_sec")
    output_speed = decimal_value(output_speed_tokens_per_sec, "output_tokens_per_sec")
    overhead = decimal_value(overhead_seconds_per_call, "overhead_seconds_per_call")
    if input_speed <= 0 or output_speed <= 0:
        raise EconomicsError("Скорости обработки токенов должны быть положительными.")
    total = (
        Decimal(input_tokens) / input_speed
        + Decimal(output_tokens) / output_speed
        + Decimal(calls) * overhead
    )
    return total / Decimal(solved)


def compute_capacity(
    compute_time_seconds: Decimal | None,
    *,
    hours_per_day: Any,
    days_per_month: Any,
    availability: Any,
    peak_factor: Any,
) -> int | None:
    """floor(hours*days*3600*availability / peak_factor / T)."""
    if compute_time_seconds is None:
        return None
    if compute_time_seconds <= 0:
        raise EconomicsError("Вычислительное время T должно быть положительным.")
    hours = decimal_value(hours_per_day, "hours_per_day")
    days = decimal_value(days_per_month, "days_per_month")
    availability_value = decimal_value(availability, "availability")
    peak = decimal_value(peak_factor, "peak_factor")
    if availability_value <= 0 or peak <= 0:
        raise EconomicsError("availability и peak_factor должны быть положительными.")
    raw = (
        hours
        * days
        * Decimal(3600)
        * availability_value
        / peak
        / compute_time_seconds
    )
    return int(raw.to_integral_value(rounding=ROUND_FLOOR))


def compute_fixed_server_cost(
    *,
    purchase_price_usd: Any,
    lifetime_months: Any,
    hosting_monthly_usd: Any,
    maintenance_monthly_usd: Any,
    idle_power_kw: Any,
    hours_per_day: Any,
    days_per_month: Any,
    electricity_usd_per_kwh: Any,
    external_services_monthly_usd: Any = "0",
) -> dict[str, Decimal]:
    lifetime = decimal_value(lifetime_months, "lifetime_months")
    if lifetime <= 0:
        raise EconomicsError("Срок эксплуатации должен быть положительным.")
    purchase = decimal_value(purchase_price_usd, "purchase_price_usd")
    hosting = decimal_value(hosting_monthly_usd, "hosting_monthly_usd")
    maintenance = decimal_value(maintenance_monthly_usd, "maintenance_monthly_usd")
    idle_kw = decimal_value(idle_power_kw, "idle_power_kw")
    hours = decimal_value(hours_per_day, "hours_per_day")
    days = decimal_value(days_per_month, "days_per_month")
    electricity = decimal_value(electricity_usd_per_kwh, "electricity_usd_per_kwh")
    external = decimal_value(external_services_monthly_usd, "external_services_monthly_usd")
    purchase_depreciation = purchase / lifetime
    idle_electricity = idle_kw * hours * days * electricity
    fixed = purchase_depreciation + hosting + maintenance + idle_electricity + external
    return {
        "purchase_depreciation": purchase_depreciation,
        "hosting": hosting,
        "maintenance": maintenance,
        "idle_electricity": idle_electricity,
        "external_services": external,
        "fixed_server": fixed,
    }


def compute_variable_server_cost(
    compute_time_seconds: Decimal | None,
    *,
    incremental_power_kw: Any,
    electricity_usd_per_kwh: Any,
) -> Decimal | None:
    if compute_time_seconds is None:
        return None
    incremental_kw = decimal_value(incremental_power_kw, "incremental_power_kw")
    electricity = decimal_value(electricity_usd_per_kwh, "electricity_usd_per_kwh")
    return compute_time_seconds / Decimal(3600) * incremental_kw * electricity


def server_cost(tasks: Any, fixed_server: Decimal, variable_server: Decimal | None) -> Decimal | None:
    if variable_server is None:
        return None
    n = decimal_value(tasks, "tasks")
    return fixed_server + variable_server * n


def compute_intersection(
    api_cost_per_task: Any,
    *,
    fixed_server: Decimal,
    variable_server: Decimal | None,
    capacity: int | None,
) -> dict[str, Any]:
    """Точка безубыточности API и собственного сервера.

    fixed + variable*N = api_per_task*N  =>  N = fixed / (api_per_task - variable).
    """
    if api_cost_per_task is None or variable_server is None:
        return {"tasks": None, "status": "undefined"}
    api = decimal_value(api_cost_per_task, "api_cost_per_task")
    denominator = api - variable_server
    if denominator <= 0:
        return {"tasks": None, "status": "no_finite_intersection"}
    tasks = fixed_server / denominator
    if capacity is not None and tasks <= Decimal(capacity):
        status = "achievable"
    else:
        status = "theoretical_beyond_capacity"
    return {"tasks": tasks, "status": status}


def compute_api_economics(
    model_costs: Mapping[str, Any],
    business: Mapping[str, Any],
    tariffs: Mapping[str, Any],
) -> dict[str, Any]:
    tasks = int(business["successful_tasks_per_month"])
    if tasks <= 0:
        raise EconomicsError("Число успешно решённых задач в месяц должно быть положительным.")
    fixed_monthly = (
        decimal_value(business.get("api_fixed_monthly_usd", "0"), "api_fixed_monthly_usd")
        + decimal_value(business.get("local_search_monthly_usd", "0"), "local_search_monthly_usd")
        + decimal_value(business.get("external_tools_monthly_usd", "0"), "external_tools_monthly_usd")
        + decimal_value(business.get("monitoring_monthly_usd", "0"), "monitoring_monthly_usd")
    )
    models_out: dict[str, Any] = {}
    tariff_models = tariffs.get("models", {})
    ordered_models = list(tariff_models) if isinstance(tariff_models, Mapping) else list(model_costs["models"])
    for model in ordered_models:
        item = model_costs["models"].get(model)
        if not isinstance(item, Mapping):
            continue
        per_solved_raw = item.get("cost_per_solved_usd")
        if per_solved_raw is None:
            models_out[model] = {
                "cost_per_solved_usd": None,
                "monthly_variable_usd": None,
                "monthly_fixed_usd": fixed_monthly,
                "monthly_total_usd": None,
                "full_cost_per_solved_usd": None,
                "reason": item.get("cost_per_solved_reason") or "undefined",
            }
            continue
        per_solved = Decimal(str(per_solved_raw))
        monthly_variable = per_solved * Decimal(tasks)
        monthly_total = monthly_variable + fixed_monthly
        models_out[model] = {
            "cost_per_solved_usd": per_solved,
            "monthly_variable_usd": monthly_variable,
            "monthly_fixed_usd": fixed_monthly,
            "monthly_total_usd": monthly_total,
            "full_cost_per_solved_usd": monthly_total / Decimal(tasks),
            "reason": None,
        }
    return {
        "tasks_per_month": tasks,
        "fixed_monthly_usd": fixed_monthly,
        "models": models_out,
    }


def compute_server_economics(
    config: Mapping[str, Any],
    runs: list[Mapping[str, Any]],
    calls: list[Mapping[str, Any]],
    model_costs: Mapping[str, Any],
) -> dict[str, Any]:
    server_cfg = config["server"]
    model = server_cfg["model"]
    if model not in model_costs["models"]:
        raise EconomicsError(f"В результатах стоимости нет серверной модели {model}.")
    model_item = model_costs["models"][model]
    solved = int(model_item["solved"])

    server_calls = [call for call in calls if call.get("model") == model]
    measured_calls: list[Mapping[str, Any]] = []
    total_input = 0
    total_output = 0
    max_prompt = 0
    max_completion = 0
    max_total = 0
    for call in server_calls:
        canonical = canonical_usage(call.get("usage"))
        prompt = canonical.get("prompt_tokens")
        completion = canonical.get("completion_tokens")
        if (
            isinstance(prompt, int)
            and not isinstance(prompt, bool)
            and prompt >= 0
            and isinstance(completion, int)
            and not isinstance(completion, bool)
            and completion >= 0
        ):
            measured_calls.append(call)
            total_input += prompt
            total_output += completion
            total_tokens = prompt + completion
            max_prompt = max(max_prompt, prompt)
            max_completion = max(max_completion, completion)
            max_total = max(max_total, total_tokens)
    measured_call_count = len(measured_calls)
    ignored_calls = len(server_calls) - measured_call_count

    perf = server_cfg["performance"]["conservative"]
    compute_time = compute_compute_time(
        total_input,
        total_output,
        measured_call_count,
        input_speed_tokens_per_sec=perf["input_tokens_per_sec"],
        output_speed_tokens_per_sec=perf["output_tokens_per_sec"],
        overhead_seconds_per_call=perf["overhead_seconds_per_call"],
        solved=solved,
    )
    capacity = compute_capacity(
        compute_time,
        hours_per_day=perf["hours_per_day"],
        days_per_month=perf["days_per_month"],
        availability=perf["availability"],
        peak_factor=perf["peak_factor"],
    )

    cost_cfg = server_cfg["costs"]
    fixed_parts = compute_fixed_server_cost(
        purchase_price_usd=server_cfg["purchase_price_usd"],
        lifetime_months=server_cfg["lifetime_months"],
        hosting_monthly_usd=cost_cfg["hosting_monthly_usd"],
        maintenance_monthly_usd=cost_cfg["maintenance_monthly_usd"],
        idle_power_kw=cost_cfg["idle_power_kw"],
        hours_per_day=cost_cfg["hours_per_day"],
        days_per_month=cost_cfg["days_per_month"],
        electricity_usd_per_kwh=cost_cfg["electricity_usd_per_kwh"],
        external_services_monthly_usd=cost_cfg.get("external_services_monthly_usd", "0"),
    )
    variable = compute_variable_server_cost(
        compute_time,
        incremental_power_kw=cost_cfg["incremental_power_kw"],
        electricity_usd_per_kwh=cost_cfg["electricity_usd_per_kwh"],
    )

    tasks_per_month = int(config["business"]["successful_tasks_per_month"])
    cost_at_business = server_cost(tasks_per_month, fixed_parts["fixed_server"], variable)
    cost_at_capacity = (
        server_cost(capacity, fixed_parts["fixed_server"], variable) if capacity is not None else None
    )

    intersections: dict[str, Any] = {}
    for api_model, item in model_costs["models"].items():
        api_per_solved = item.get("cost_per_solved_usd")
        intersections[api_model] = compute_intersection(
            api_per_solved,
            fixed_server=fixed_parts["fixed_server"],
            variable_server=variable,
            capacity=capacity,
        )

    return {
        "model": model,
        "solved_tasks_in_experiment": solved,
        "calls_with_usage": measured_call_count,
        "calls_without_usage_ignored": ignored_calls,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "max_prompt_tokens": max_prompt,
        "max_completion_tokens": max_completion,
        "max_total_tokens": max_total,
        "context_tokens": perf["context_tokens"],
        "context_ok": max_total <= int(perf["context_tokens"]),
        "compute_time_seconds": compute_time,
        "capacity_tasks_per_month": capacity,
        "fixed": fixed_parts,
        "variable_cost_per_task": variable,
        "cost_at_business_tasks": cost_at_business,
        "cost_at_capacity": cost_at_capacity,
        "cost_per_solved_at_business": (
            cost_at_business / Decimal(tasks_per_month) if cost_at_business is not None else None
        ),
        "cost_per_solved_at_capacity": (
            cost_at_capacity / Decimal(capacity)
            if cost_at_capacity is not None and capacity
            else None
        ),
        "intersections": intersections,
    }
