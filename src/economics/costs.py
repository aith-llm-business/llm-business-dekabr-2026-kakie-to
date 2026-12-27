"""Расчёт стоимости попыток, запусков и моделей в USD через Decimal."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Mapping

from src.pipeline.criteria import is_solved
from src.telemetry.usage import (
    TOKEN_KEYS,
    canonical_usage,
    decimal_to_string,
    gateway_cost,
)

from .config import EconomicsError, decimal_value


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _token_or_zero(canonical: Mapping[str, Any], key: str) -> int:
    value = canonical.get(key)
    if value is None:
        return 0
    if not _is_nonneg_int(value):
        raise EconomicsError(f"Поле {key} должно быть неотрицательным целым.")
    return value


def calculate_call_cost(
    call: Mapping[str, Any],
    *,
    model: str,
    tariffs: Mapping[str, Any],
) -> dict[str, Any]:
    """Рассчитывает стоимость одной HTTP-попытки по приоритету источников.

    Приоритет: фактический usage.cost шлюза -> публичный тариф при достаточных
    данных -> явный unknown. Поля usage.cost и upstream_inference_cost не
    складываются; reasoning_tokens не добавляются к completion_tokens; кэш не
    учитывается дважды.
    """
    models = tariffs.get("models")
    if not isinstance(models, Mapping) or model not in models:
        raise EconomicsError(f"Для модели {model} нет конфигурации тарификации.")
    rates = models[model]
    mode = rates.get("billing_mode")
    usage = call.get("usage")
    canonical = canonical_usage(usage)
    potentially_billable = call.get("potentially_billable")

    base: dict[str, Any] = {
        "ordinary_input_tokens": None,
        "cost_usd": None,
        "cost_basis": "unknown",
        "cost_source": "unknown",
        "cost_complete": False,
        "assumption_note": None,
    }

    # Неоплаченная попытка без ответа: базовое допущение, а не подтверждённый факт.
    if not usage and potentially_billable is False:
        base.update(
            {
                "cost_usd": "0",
                "cost_basis": "non_billable_assumption",
                "cost_source": "assumption",
                "cost_complete": True,
                "assumption_note": (
                    "Попытка без ответа с potentially_billable=false; базовое допущение — "
                    "дополнительных расходов не создала. Фактическое списание не подтверждено."
                ),
            }
        )
        return base

    # Приоритет источников: фактическая стоимость usage.cost шлюза, затем тариф.
    amount = gateway_cost(usage)
    if amount is None:
        call_cost = call.get("cost")
        if isinstance(call_cost, Mapping) and call_cost.get("source") == "gateway":
            raw_amount = call_cost.get("amount")
            if raw_amount is not None:
                amount = decimal_value(raw_amount, "cost.amount")
    if amount is not None:
        base.update(
            {
                "cost_usd": decimal_to_string(amount),
                "cost_basis": "gateway_actual",
                "cost_source": "gateway",
                "cost_complete": True,
            }
        )
        return base

    if mode == "gateway_actual":
        return base

    if not canonical or "prompt_tokens" not in canonical or "completion_tokens" not in canonical:
        return base
    prompt = canonical.get("prompt_tokens")
    completion = canonical.get("completion_tokens")
    if not _is_nonneg_int(prompt) or not _is_nonneg_int(completion):
        return base
    unit = tariffs.get("unit_tokens")
    if not isinstance(unit, int) or isinstance(unit, bool) or unit <= 0:
        raise EconomicsError("unit_tokens должен быть положительным целым.")

    if mode == "openai_standard_short_context_30m_cache":
        cached = _token_or_zero(canonical, "cached_tokens")
        cache_creation = _token_or_zero(canonical, "cache_creation_tokens")
        ordinary = prompt - cached - cache_creation
        if ordinary < 0:
            raise EconomicsError(
                "Отрицательный ordinary_input: prompt_tokens меньше суммы cached_tokens "
                "и cache_creation_tokens."
            )
        ordinary_rate = decimal_value(rates.get("prompt_tokens"), f"{model}.prompt_tokens")
        completion_rate = decimal_value(rates.get("completion_tokens"), f"{model}.completion_tokens")
        cached_rate = decimal_value(rates.get("cached_tokens"), f"{model}.cached_tokens")
        cache_creation_rate = decimal_value(
            rates.get("cache_creation_tokens_30m"), f"{model}.cache_creation_tokens_30m"
        )
        amount = (
            Decimal(ordinary) * ordinary_rate
            + Decimal(cached) * cached_rate
            + Decimal(cache_creation) * cache_creation_rate
            + Decimal(completion) * completion_rate
        ) / Decimal(unit)
        base.update(
            {
                "ordinary_input_tokens": ordinary,
                "cost_usd": decimal_to_string(amount),
                "cost_basis": "tariff_openai_standard_30m_cache",
                "cost_source": "tariff",
                "cost_complete": True,
                "assumption_note": (
                    "OpenAI Standard short context; cache creation оценён по ставке 30m TTL "
                    "(0.125 USD/1M). TTL шлюза не подтверждён."
                ),
            }
        )
        return base

    if mode == "anthropic_base_no_cache_discount":
        input_rate = decimal_value(rates.get("prompt_tokens"), f"{model}.prompt_tokens")
        output_rate = decimal_value(rates.get("completion_tokens"), f"{model}.completion_tokens")
        amount = (Decimal(prompt) * input_rate + Decimal(completion) * output_rate) / Decimal(unit)
        base.update(
            {
                "cost_usd": decimal_to_string(amount),
                "cost_basis": "tariff_anthropic_base_no_cache_discount",
                "cost_source": "tariff",
                "cost_complete": True,
                "assumption_note": (
                    "Базовый тариф Anthropic без скидок за кэш: отдельная детализация кэша "
                    "в журнале отсутствует."
                ),
            }
        )
        return base

    raise EconomicsError(f"Неизвестный режим тарификации модели {model}: {mode!r}.")


def compute_costs(
    runs: list[Mapping[str, Any]],
    calls: list[Mapping[str, Any]],
    tariffs: Mapping[str, Any],
) -> dict[str, Any]:
    """Считает производную стоимость каждого вызова, запуска и модели."""
    call_details: list[dict[str, Any]] = []
    calls_by_run: dict[str, list[dict[str, Any]]] = {}
    for call in calls:
        run_id = call.get("run_id")
        model = call.get("model") or call.get("model_requested")
        if not isinstance(model, str) or not model:
            raise EconomicsError("В записи вызова отсутствует модель.")
        if not isinstance(run_id, str) or not run_id:
            raise EconomicsError("В записи вызова отсутствует run_id.")
        cost = calculate_call_cost(call, model=model, tariffs=tariffs)
        canonical = canonical_usage(call.get("usage"))
        detail = {
            "record_type": "call",
            "run_id": run_id,
            "model": model,
            "scenario_id": call.get("scenario_id"),
            "repetition": call.get("repetition"),
            "step": call.get("step"),
            "call_index": call.get("call_index"),
            "attempt_index": call.get("attempt_index"),
            "call_status": call.get("call_status"),
            "error_code": call.get("error_code"),
            "http_status": call.get("http_status"),
            "provider": call.get("provider"),
            "model_requested": call.get("model_requested"),
            "model_returned": call.get("model_returned"),
            "model_version": call.get("model_version"),
            "potentially_billable": call.get("potentially_billable"),
            "prompt_tokens": canonical.get("prompt_tokens"),
            "completion_tokens": canonical.get("completion_tokens"),
            "total_tokens": canonical.get("total_tokens"),
            "cached_tokens": canonical.get("cached_tokens"),
            "cache_creation_tokens": canonical.get("cache_creation_tokens"),
            "reasoning_tokens": canonical.get("reasoning_tokens"),
            **cost,
        }
        call_details.append(detail)
        calls_by_run.setdefault(run_id, []).append(detail)

    def _amount(detail: Mapping[str, Any]) -> Decimal | None:
        value = detail.get("cost_usd")
        return None if value is None else Decimal(str(value))

    run_details: list[dict[str, Any]] = []
    for run in runs:
        run_id = run.get("run_id")
        model = run.get("model")
        if not isinstance(run_id, str) or not run_id:
            raise EconomicsError("В записи запуска отсутствует run_id.")
        if not isinstance(model, str) or not model:
            raise EconomicsError("В записи запуска отсутствует модель.")
        related_calls = calls_by_run.get(run_id, [])
        known = Decimal("0")
        unknown_calls = 0
        assumption_notes: set[str] = set()
        bases: set[str] = set()
        for item in related_calls:
            bases.add(str(item.get("cost_basis")))
            amount = _amount(item)
            if amount is None:
                unknown_calls += 1
            else:
                known += amount
            if item.get("assumption_note"):
                assumption_notes.add(str(item["assumption_note"]))
        complete = len(related_calls) > 0 and unknown_calls == 0
        solved = run.get("solved") if isinstance(run.get("solved"), bool) else is_solved(run.get("criteria"))
        tokens = run.get("tokens") if isinstance(run.get("tokens"), Mapping) else {}
        run_details.append(
            {
                "record_type": "run",
                "run_id": run_id,
                "model": model,
                "scenario_id": run.get("scenario_id"),
                "repetition": run.get("repetition"),
                "pipeline_status": run.get("pipeline_status"),
                "solved": bool(solved),
                "duration_ms": run.get("duration_ms"),
                "http_attempts": run.get("http_attempts"),
                "logical_llm_calls": run.get("logical_llm_calls"),
                "call_records": len(related_calls),
                "prompt_tokens": tokens.get("prompt_tokens"),
                "completion_tokens": tokens.get("completion_tokens"),
                "total_tokens": tokens.get("total_tokens"),
                "cached_tokens": tokens.get("cached_tokens"),
                "cache_creation_tokens": tokens.get("cache_creation_tokens"),
                "reasoning_tokens": tokens.get("reasoning_tokens"),
                "cost_usd": decimal_to_string(known) if complete else None,
                "known_cost_usd": decimal_to_string(known) if related_calls else None,
                "cost_complete": complete,
                "unknown_calls": unknown_calls,
                "cost_bases": sorted(bases),
                "assumptions": sorted(assumption_notes),
            }
        )

    models_out: dict[str, Any] = {}
    for model in sorted({str(run.get("model")) for run in runs}):
        model_runs = [item for item in run_details if item["model"] == model]
        model_calls = [item for item in call_details if item["model"] == model]
        runs_count = len(model_runs)
        solved = sum(1 for item in model_runs if item["solved"])
        known_total = Decimal("0")
        unknown_calls = 0
        assumption_calls = 0
        bases_count: dict[str, int] = {}
        for item in model_calls:
            basis = str(item.get("cost_basis"))
            bases_count[basis] = bases_count.get(basis, 0) + 1
            if item.get("cost_basis") == "non_billable_assumption":
                assumption_calls += 1
            amount = _amount(item)
            if amount is None:
                unknown_calls += 1
            else:
                known_total += amount
        complete = unknown_calls == 0 and len(model_calls) > 0
        cost_per_solved: Decimal | None = None
        cost_per_solved_reason: str | None = None
        if not complete:
            cost_per_solved_reason = "incomplete_cost_data"
        elif solved == 0:
            cost_per_solved_reason = "no_solved_tasks"
        else:
            cost_per_solved = known_total / Decimal(solved)
        errors_by_type: dict[str, int] = {}
        for item in model_runs:
            status = item.get("pipeline_status")
            if status != "ok":
                key = status if isinstance(status, str) and status else "unknown_error"
                errors_by_type[key] = errors_by_type.get(key, 0) + 1
        models_out[model] = {
            "runs": runs_count,
            "solved": solved,
            "solved_share": (Decimal(solved) / Decimal(runs_count)) if runs_count else None,
            "errors_by_type": errors_by_type,
            "calls": len(model_calls),
            "cost_usd": decimal_to_string(known_total) if complete else None,
            "known_cost_usd": decimal_to_string(known_total),
            "cost_complete": complete,
            "unknown_calls": unknown_calls,
            "assumption_calls": assumption_calls,
            "cost_bases": bases_count,
            "cost_per_solved_usd": decimal_to_string(cost_per_solved) if cost_per_solved is not None else None,
            "cost_per_solved_reason": cost_per_solved_reason,
            "cost_per_run_usd": decimal_to_string(known_total / Decimal(runs_count)) if complete and runs_count else None,
        }

    return {
        "currency": tariffs.get("currency", "USD"),
        "calls": call_details,
        "runs": run_details,
        "models": models_out,
    }
