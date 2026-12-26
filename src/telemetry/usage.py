"""Безопасное извлечение usage и расчёт стоимости (Decimal, allowlist).

Модуль не зависит от сети и Langfuse. Стоимость различает:
- ``gateway`` — числовая стоимость, которую вернул шлюз в usage;
- ``tariff`` — расчёт по явно заданной конфигурации тарифов;
- ``unknown`` — данных для стоимости нет (не подменяется нулём).
"""

from __future__ import annotations

import json
import math
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Mapping

SAFE_TOP_LEVEL_KEYS = frozenset(
    {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cached_tokens",
        "cache_creation_tokens",
        "reasoning_tokens",
        "cost",
    }
)
SAFE_NESTED_KEYS: dict[str, frozenset[str]] = {
    "prompt_tokens_details": frozenset({"cached_tokens", "cache_creation_tokens"}),
    "completion_tokens_details": frozenset({"reasoning_tokens"}),
    "cost_details": frozenset(
        {
            "upstream_inference_cost",
            "upstream_inference_prompt_cost",
            "upstream_inference_completions_cost",
            "total_cost",
        }
    ),
}
TOKEN_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cached_tokens",
    "cache_creation_tokens",
    "reasoning_tokens",
)
DEFAULT_CURRENCY = "USD"
DEFAULT_UNIT_TOKENS = 1_000_000


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, float) and not math.isfinite(value):
        return False
    return value >= 0


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def safe_usage(value: Any) -> dict[str, Any] | None:
    """Оставляет только разрешённые числовые поля usage.

    Произвольные ключи, строки, вложенные структуры неизвестного вида и
    потенциально чувствительные данные отбрасываются. Отсутствующие поля не
    добавляются и не превращаются в ноль.
    """
    if not isinstance(value, Mapping):
        return None
    safe: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            continue
        if key in SAFE_TOP_LEVEL_KEYS:
            if _is_number(item):
                safe[key] = item
        elif key in SAFE_NESTED_KEYS and isinstance(item, Mapping):
            nested: dict[str, Any] = {}
            for nested_key, nested_item in item.items():
                if not isinstance(nested_key, str):
                    continue
                if nested_key in SAFE_NESTED_KEYS[key] and _is_number(nested_item):
                    nested[nested_key] = nested_item
            if nested:
                safe[key] = nested
    return safe or None


def canonical_usage(usage: Any) -> dict[str, Any]:
    """Приводит usage к плоским каноническим полям без двойного счёта.

    ``cached_tokens``/``cache_creation_tokens``/``reasoning_tokens`` берутся
    из top-level, если там есть, иначе из вложенной детализации. Значения не
    складываются между top-level и nested (это одни и те же токены).
    """
    safe = safe_usage(usage)
    if not safe:
        return {}
    result: dict[str, Any] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cost"):
        if key in safe:
            result[key] = safe[key]
    prompt_details = safe.get("prompt_tokens_details") or {}
    completion_details = safe.get("completion_tokens_details") or {}
    cached = safe.get("cached_tokens", prompt_details.get("cached_tokens"))
    cache_creation = safe.get("cache_creation_tokens", prompt_details.get("cache_creation_tokens"))
    reasoning = safe.get("reasoning_tokens", completion_details.get("reasoning_tokens"))
    if cached is not None:
        result["cached_tokens"] = cached
    if cache_creation is not None:
        result["cache_creation_tokens"] = cache_creation
    if reasoning is not None:
        result["reasoning_tokens"] = reasoning
    return result


def usage_is_complete(usage: Any) -> bool:
    """Достаточно ли usage для учёта токенов (total или prompt+completion)."""
    canonical = canonical_usage(usage)
    if not canonical:
        return False
    if "total_tokens" in canonical:
        return True
    return "prompt_tokens" in canonical and "completion_tokens" in canonical


def attempt_is_potentially_billable(status_code: int | None, error_code: str | None = None) -> bool:
    """Может ли HTTP-попытка привести к списанию средств провайдером."""
    if error_code in {"connection_error", "http_attempt_limit_reached"}:
        return False
    if status_code is None:
        # Таймаут/обрыв после отправки запроса: провайдер мог получить запрос.
        return True
    if status_code in (401, 403):
        return False
    if 300 <= status_code < 400:
        return False
    if status_code in (400, 404, 422):
        return False
    if status_code == 429 or status_code == 408:
        return True
    if 400 <= status_code < 500:
        return False
    return True


def aggregate_attempt_usage(attempts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Агрегирует usage по попыткам, не подменяя отсутствие нулём.

    Возвращает ``usage`` (только реально встреченные поля) и признаки
    неполноты. Если хотя бы в одной потенциально оплаченной попытке нет
    пригодного usage, ``complete`` = False.
    """
    attempts_list = list(attempts)
    totals: dict[str, Any] = {}
    seen: set[str] = set()
    missing_attempts = 0
    billable_attempts = 0
    for attempt in attempts_list:
        usage = attempt.get("usage")
        if "_canonical_usage" in attempt:
            canonical = dict(attempt["_canonical_usage"])
        else:
            canonical = canonical_usage(usage)
        present_tokens = [key for key in TOKEN_KEYS if key in canonical]
        for key, value in canonical.items():
            if key == "cost":
                continue
            if _is_int(value) or (isinstance(value, int) and not isinstance(value, bool)):
                totals[key] = totals.get(key, 0) + value
                seen.add(key)
        if attempt.get("potentially_billable"):
            billable_attempts += 1
            if not present_tokens or not usage_is_complete(canonical):
                missing_attempts += 1
    return {
        "usage": totals or None,
        "complete": missing_attempts == 0,
        "missing_attempts": missing_attempts,
        "billable_attempts": billable_attempts,
        "attempts": len(attempts_list),
    }


def _decimal(value: Any) -> Decimal | None:
    if not _is_number(value) and not isinstance(value, str):
        return None
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    if not result.is_finite() or result < 0:
        return None
    return result


def decimal_to_string(value: Decimal) -> str:
    """Стабильная десятичная строка без экспоненты и лишних нулей."""
    if value == 0:
        return "0"
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def gateway_cost(usage: Any) -> Decimal | None:
    """Числовая стоимость от шлюза (usage.cost или cost_details)."""
    safe = safe_usage(usage)
    if not safe:
        return None
    if "cost" in safe:
        cost = _decimal(safe["cost"])
        if cost is not None:
            return cost
    details = safe.get("cost_details") or {}
    for key in ("upstream_inference_cost", "total_cost"):
        if key in details:
            cost = _decimal(details[key])
            if cost is not None:
                return cost
    return None


def load_tariffs(path: str | Path | None = None) -> dict[str, Any]:
    """Загружает конфигурацию тарифов; отсутствие файла — пустые тарифы."""
    if path is None:
        return {"currency": DEFAULT_CURRENCY, "unit_tokens": DEFAULT_UNIT_TOKENS, "models": {}}
    file_path = Path(path)
    try:
        raw = file_path.read_text(encoding="utf-8")
    except OSError:
        raise ValueError("Не удалось прочитать конфигурацию тарифов.")
    try:
        data = json.loads(raw)
    except Exception:
        raise ValueError("Конфигурация тарифов содержит невалидный JSON.")
    if not isinstance(data, dict):
        raise ValueError("Конфигурация тарифов должна быть JSON-объектом.")
    models = data.get("models")
    if models is not None and not isinstance(models, dict):
        raise ValueError("Поле models в тарифах должно быть объектом.")
    unit = data.get("unit_tokens", DEFAULT_UNIT_TOKENS)
    if not _is_int(unit) or unit <= 0:
        raise ValueError("Поле unit_tokens в тарифах должно быть положительным целым.")
    currency = data.get("currency", DEFAULT_CURRENCY)
    if not isinstance(currency, str) or not currency.strip():
        raise ValueError("Поле currency в тарифах должно быть непустой строкой.")
    return {
        "currency": currency.strip(),
        "unit_tokens": unit,
        "models": models or {},
    }


def calculate_tariff_cost(usage: Any, model: str, tariffs: Mapping[str, Any] | None) -> Decimal | None:
    """Расчёт стоимости по тарифу; неполные/неизвестные тарифы -> None."""
    if not isinstance(tariffs, Mapping):
        return None
    models = tariffs.get("models")
    if not isinstance(models, Mapping):
        return None
    rates = models.get(model)
    if not isinstance(rates, Mapping):
        return None
    canonical = canonical_usage(usage)
    if "prompt_tokens" not in canonical or "completion_tokens" not in canonical:
        return None
    prompt_rate = _decimal(rates.get("prompt_tokens"))
    completion_rate = _decimal(rates.get("completion_tokens"))
    if prompt_rate is None or completion_rate is None:
        return None
    cached_rate = _decimal(rates.get("cached_tokens")) if rates.get("cached_tokens") is not None else None
    cached = canonical.get("cached_tokens", 0)
    if not isinstance(cached, int) or cached < 0:
        cached = 0
    prompt = canonical["prompt_tokens"]
    completion = canonical["completion_tokens"]
    if cached > prompt:
        return None
    unit = tariffs.get("unit_tokens", DEFAULT_UNIT_TOKENS)
    if not isinstance(unit, int) or unit <= 0:
        return None
    if cached_rate is None:
        input_cost = Decimal(prompt) * prompt_rate
    else:
        input_cost = Decimal(prompt - cached) * prompt_rate + Decimal(cached) * cached_rate
    output_cost = Decimal(completion) * completion_rate
    return (input_cost + output_cost) / Decimal(unit)


def compute_attempt_cost(
    usage: Any,
    *,
    model: str,
    tariffs: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Стоимость одной попытки с явным источником."""
    currency = DEFAULT_CURRENCY
    if isinstance(tariffs, Mapping) and isinstance(tariffs.get("currency"), str):
        currency = tariffs["currency"]
    gateway = gateway_cost(usage)
    if gateway is not None:
        return {
            "source": "gateway",
            "amount": decimal_to_string(gateway),
            "currency": currency,
            "complete": True,
        }
    tariff = calculate_tariff_cost(usage, model, tariffs)
    if tariff is not None:
        return {
            "source": "tariff",
            "amount": decimal_to_string(tariff),
            "currency": currency,
            "complete": True,
        }
    return {
        "source": "unknown",
        "amount": None,
        "currency": currency,
        "complete": False,
    }


def aggregate_attempt_costs(
    attempts: Iterable[Mapping[str, Any]],
    *,
    tariffs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Агрегирует стоимость по попыткам через Decimal.

    Учитывает все потенциально оплаченные попытки, включая неудачные.
    Если хотя бы у одной такой попытки стоимость неизвестна, итог помечается
    неполным, а неизвестное не превращается в ноль.
    """
    currency = DEFAULT_CURRENCY
    if isinstance(tariffs, Mapping) and isinstance(tariffs.get("currency"), str):
        currency = tariffs["currency"]
    attempts_list = list(attempts)
    known = Decimal("0")
    known_count = 0
    missing_count = 0
    sources: set[str] = set()
    for attempt in attempts_list:
        cost = attempt.get("cost")
        if not isinstance(cost, Mapping):
            usage = attempt.get("usage")
            cost = compute_attempt_cost(usage, model=str(attempt.get("model_requested") or ""), tariffs=tariffs)
        amount = _decimal(cost.get("amount")) if cost.get("amount") is not None else None
        source = cost.get("source")
        if amount is not None and source in ("gateway", "tariff"):
            known += amount
            known_count += 1
            sources.add(source)
            if isinstance(cost.get("currency"), str):
                currency = cost["currency"]
        elif attempt.get("potentially_billable"):
            missing_count += 1
        elif amount is None and source != "unknown":
            missing_count += 1
    billable = sum(1 for attempt in attempts_list if attempt.get("potentially_billable"))
    complete = missing_count == 0
    if complete and len(sources) == 1:
        source = next(iter(sources))
    elif complete and len(sources) > 1:
        source = "mixed"
    elif not sources and missing_count == 0:
        source = "unknown"
    else:
        source = "unknown" if not sources else "mixed"
    return {
        "currency": currency,
        "amount": decimal_to_string(known) if complete and (known_count > 0 or billable == 0) else None,
        "known_amount": decimal_to_string(known) if known_count > 0 else None,
        "source": source,
        "complete": complete,
        "known_attempts": known_count,
        "missing_attempts": missing_count,
        "billable_attempts": billable,
    }


def recalculate_costs_from_records(
    run_records: Iterable[Mapping[str, Any]],
    call_records: Iterable[Mapping[str, Any]],
    tariffs: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Офлайн-пересчёт стоимости по локальным журналам и конфигурации тарифов.

    Журналы не изменяются. Возвращает разрез по запускам и моделям с явным
    различением gateway/tariff/unknown и флагом полноты.
    """
    calls_by_run: dict[str, list[Mapping[str, Any]]] = {}
    for call in call_records:
        run_id = call.get("run_id")
        if isinstance(run_id, str):
            calls_by_run.setdefault(run_id, []).append(call)
    result_runs: list[dict[str, Any]] = []
    per_model: dict[str, dict[str, Any]] = {}
    for run in run_records:
        run_id = run.get("run_id")
        model = run.get("model") if isinstance(run.get("model"), str) else None
        attempts = []
        for call in calls_by_run.get(run_id, []) if isinstance(run_id, str) else []:
            usage = call.get("usage")
            cost = compute_attempt_cost(usage, model=model or str(call.get("model_requested") or ""), tariffs=tariffs)
            attempts.append({"potentially_billable": call.get("potentially_billable"), "usage": usage, "cost": cost})
        summary = aggregate_attempt_costs(attempts, tariffs=tariffs)
        result_runs.append(
            {
                "run_id": run_id,
                "model": model,
                "scenario_id": run.get("scenario_id"),
                "repetition": run.get("repetition"),
                "cost": summary,
            }
        )
        bucket = per_model.setdefault(
            model or "unknown",
            {
                "currency": summary["currency"],
                "known_amount": Decimal("0"),
                "has_known": False,
                "runs": 0,
                "complete_runs": 0,
                "incomplete_runs": 0,
                "missing_attempts": 0,
                "sources": set(),
            },
        )
        bucket["runs"] += 1
        if summary["complete"]:
            bucket["complete_runs"] += 1
        else:
            bucket["incomplete_runs"] += 1
        # Известная часть стоимости учитывается и у неполных/неудачных запусков.
        known_part = summary.get("known_amount")
        if known_part is None and summary.get("complete"):
            known_part = summary.get("amount")
        if known_part is not None:
            bucket["known_amount"] += Decimal(known_part)
            bucket["has_known"] = True
        bucket["missing_attempts"] += summary["missing_attempts"]
        if summary["source"] == "gateway":
            bucket["sources"].add("gateway")
        elif summary["source"] == "tariff":
            bucket["sources"].add("tariff")
    models_out: dict[str, Any] = {}
    for model, bucket in per_model.items():
        complete = bucket["incomplete_runs"] == 0
        source = (
            "gateway"
            if bucket["sources"] == {"gateway"}
            else "tariff"
            if bucket["sources"] == {"tariff"}
            else "mixed"
            if len(bucket["sources"]) > 1
            else "unknown"
        )
        models_out[model] = {
            "currency": bucket["currency"],
            "amount": decimal_to_string(bucket["known_amount"]) if complete else None,
            "known_amount": decimal_to_string(bucket["known_amount"]) if bucket["has_known"] else None,
            "source": source if complete else ("mixed" if bucket["sources"] else "unknown"),
            "complete": complete,
            "runs": bucket["runs"],
            "complete_runs": bucket["complete_runs"],
            "incomplete_runs": bucket["incomplete_runs"],
            "missing_attempts": bucket["missing_attempts"],
        }
    return {"runs": result_runs, "models": models_out}
