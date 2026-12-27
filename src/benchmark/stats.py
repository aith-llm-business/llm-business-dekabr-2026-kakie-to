"""Офлайн-статистика benchmark по локальным журналам (без сети и API)."""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.pipeline.criteria import is_solved
from src.telemetry.usage import recalculate_costs_from_records

from .journal import JournalError, _read_jsonl
from .plan import SCHEMA_VERSION

QUANTILES = (("p50", 0.50), ("p90", 0.90), ("p95", 0.95))


class StatsError(Exception):
    """Ошибка чтения локальных журналов для статистики."""


def quantile_linear(values: Iterable[float], q: float) -> float | None:
    """Квантиль линейной интерполяцией, как numpy.quantile(method="linear")."""
    data = sorted(float(item) for item in values)
    if not data:
        return None
    if not 0.0 <= q <= 1.0:
        raise ValueError("q должен быть в диапазоне [0, 1].")
    if len(data) == 1:
        return data[0]
    position = (len(data) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(data) - 1)
    fraction = position - lower
    if lower == upper or fraction == 0:
        return data[lower]
    return data[lower] + (data[upper] - data[lower]) * fraction


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _complete_run_tokens(
    run: Mapping[str, Any], tokens: Mapping[str, Any]
) -> tuple[int | None, int | None, int | None]:
    """Возвращает токены запуска для квантилей только при полноте измерения.

    Если ``usage_complete`` явно False, суммы по известным попыткам являются
    частичными и не должны попадать в квантили как полноценное измерение.
    """
    if run.get("usage_complete") is False:
        return None, None, None
    prompt = tokens.get("prompt_tokens")
    completion = tokens.get("completion_tokens")
    prompt_value = prompt if _is_nonneg_int(prompt) else None
    completion_value = completion if _is_nonneg_int(completion) else None
    return prompt_value, completion_value, _run_total_tokens(tokens)


def _metric_summary(values: list[float], runs: int) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "count": len(values),
        "missing": runs - len(values),
    }
    for name, q in QUANTILES:
        summary[name] = quantile_linear(values, q)
    return summary


def _run_total_tokens(tokens: Mapping[str, Any]) -> int | None:
    """total_tokens запуска считается до квантилей.

    Если есть и prompt, и completion (суммы по попыткам), итог — их сумма:
    так не теряются токены попыток, где total_tokens не пришёл. Готовое
    total_tokens используется, когда пары prompt/completion нет.
    """
    prompt = tokens.get("prompt_tokens")
    completion = tokens.get("completion_tokens")
    if _is_nonneg_int(prompt) and _is_nonneg_int(completion):
        return prompt + completion
    total = tokens.get("total_tokens")
    if _is_nonneg_int(total):
        return total
    return None


def _decimal_or_none(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return result if result.is_finite() and result >= 0 else None


def compute_statistics(
    runs: list[dict[str, Any]],
    calls: list[dict[str, Any]] | None = None,
    *,
    tariffs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Считает метрики по запускам; все запуски с измерением включаются."""
    by_model: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        model = run.get("model")
        if not isinstance(model, str) or not model:
            model = "unknown"
        by_model.setdefault(model, []).append(run)

    models_out: dict[str, Any] = {}
    total_runs = len(runs)
    total_solved = 0
    for model in sorted(by_model):
        model_runs = by_model[model]
        count = len(model_runs)
        solved = sum(1 for run in model_runs if is_solved(run.get("criteria")))
        total_solved += solved

        errors_by_type: dict[str, int] = {}
        durations: list[float] = []
        prompt_tokens: list[float] = []
        completion_tokens: list[float] = []
        total_tokens: list[float] = []
        cost_runs = 0
        cost_complete_runs = 0
        cost_incomplete_runs = 0
        cost_known_total = Decimal("0")
        cost_known_any = False
        cost_sources: set[str] = set()
        cost_currencies: set[str] = set()
        usage_complete_runs = 0
        usage_incomplete_runs = 0
        for run in model_runs:
            pipeline_status = run.get("pipeline_status")
            if pipeline_status != "ok":
                key = pipeline_status if isinstance(pipeline_status, str) and pipeline_status else "unknown_error"
                errors_by_type[key] = errors_by_type.get(key, 0) + 1
            duration = run.get("duration_ms")
            if _is_number(duration) and duration >= 0:
                durations.append(float(duration))
            tokens = run.get("tokens")
            if isinstance(tokens, Mapping):
                prompt, completion, total = _complete_run_tokens(run, tokens)
                if prompt is not None:
                    prompt_tokens.append(float(prompt))
                if completion is not None:
                    completion_tokens.append(float(completion))
                if total is not None:
                    total_tokens.append(float(total))
            if isinstance(run.get("usage_complete"), bool):
                if run["usage_complete"]:
                    usage_complete_runs += 1
                else:
                    usage_incomplete_runs += 1
            cost = run.get("cost")
            if isinstance(cost, Mapping):
                cost_runs += 1
                if cost.get("complete") is True:
                    cost_complete_runs += 1
                else:
                    cost_incomplete_runs += 1
                # Известная часть стоимости учитывается по всем запускам,
                # включая неудачные и неполные: они не исключаются из расходов.
                known = _decimal_or_none(
                    cost.get("known_amount") if cost.get("known_amount") is not None else cost.get("amount")
                )
                if known is not None:
                    cost_known_total += known
                    cost_known_any = True
                if isinstance(cost.get("source"), str):
                    cost_sources.add(cost["source"])
                if isinstance(cost.get("currency"), str):
                    cost_currencies.add(cost["currency"])

        cost_all_complete = cost_runs == count and cost_incomplete_runs == 0 and cost_runs > 0
        models_out[model] = {
            "runs": count,
            "solved": solved,
            "solved_share": (solved / count) if count else None,
            "errors_total": count - sum(
                1 for run in model_runs if run.get("pipeline_status") == "ok"
            ),
            "errors_by_type": errors_by_type,
            "duration_ms": _metric_summary(durations, count),
            "prompt_tokens": _metric_summary(prompt_tokens, count),
            "completion_tokens": _metric_summary(completion_tokens, count),
            "total_tokens": _metric_summary(total_tokens, count),
            "usage_complete_runs": usage_complete_runs,
            "usage_incomplete_runs": usage_incomplete_runs,
            "cost": {
                "currency": next(iter(sorted(cost_currencies))) if len(cost_currencies) == 1 else None,
                "runs": cost_runs,
                "missing": count - cost_runs,
                "complete_runs": cost_complete_runs,
                "incomplete_runs": cost_incomplete_runs,
                "complete": cost_all_complete,
                "amount": str(cost_known_total) if cost_all_complete and cost_known_any else None,
                "known_amount": str(cost_known_total) if cost_known_any else None,
                "sources": sorted(cost_sources),
            },
        }

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "totals": {
            "runs": total_runs,
            "solved": total_solved,
            "solved_share": (total_solved / total_runs) if total_runs else None,
        },
        "models": models_out,
    }
    if calls is not None and tariffs is not None:
        result["cost_recalculated"] = recalculate_costs_from_records(runs, calls, tariffs)
    return result


def load_statistics(
    experiment_dir: str | Path,
    *,
    experiment_id: str | None = None,
    base_dir: str | Path | None = None,
    tariffs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if experiment_dir is not None:
        directory = Path(experiment_dir)
    elif base_dir is not None and experiment_id:
        directory = Path(base_dir) / experiment_id
    else:
        raise StatsError("Укажите директорию эксперимента или experiment_id.")
    if not directory.exists():
        raise StatsError("Директория эксперимента не найдена.")
    runs_path = directory / "runs.jsonl"
    calls_path = directory / "calls.jsonl"
    if not runs_path.exists():
        raise StatsError("В директории эксперимента нет runs.jsonl.")
    try:
        runs = _read_jsonl(runs_path)
        calls = _read_jsonl(calls_path)
    except JournalError as exc:
        raise StatsError(str(exc))
    return compute_statistics(runs, calls, tariffs=tariffs)


def _fmt_number(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _fmt_share(value: Any) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def format_statistics(stats: Mapping[str, Any]) -> str:
    totals = stats.get("totals") or {}
    lines = [
        "Офлайн-статистика по локальным журналам (без сети и API)",
        f"Всего запусков: {totals.get('runs', 0)}; решено: {totals.get('solved', 0)} "
        f"({_fmt_share(totals.get('solved_share'))})",
    ]
    models = stats.get("models") or {}
    if not models:
        lines.append("Запусков в журнале нет.")
        return "\n".join(lines)
    for model in sorted(models):
        item = models[model]
        lines.append("")
        lines.append(f"Модель: {model}")
        lines.append(
            f"  Запусков: {item['runs']}; решено: {item['solved']} "
            f"({_fmt_share(item['solved_share'])}); ошибок: {item['errors_total']}"
        )
        errors = item.get("errors_by_type") or {}
        if errors:
            lines.append(
                "  Ошибки по типам: "
                + ", ".join(f"{name}={errors[name]}" for name in sorted(errors))
            )
        else:
            lines.append("  Ошибки по типам: нет")
        for metric, title in (
            ("duration_ms", "Время, мс"),
            ("prompt_tokens", "Входные токены"),
            ("completion_tokens", "Выходные токены"),
            ("total_tokens", "Суммарные токены"),
        ):
            summary = item.get(metric) or {}
            lines.append(
                f"  {title}: count={summary.get('count', 0)}, missing={summary.get('missing', 0)}, "
                f"p50={_fmt_number(summary.get('p50'))}, "
                f"p90={_fmt_number(summary.get('p90'))}, "
                f"p95={_fmt_number(summary.get('p95'))}"
            )
        cost = item.get("cost") or {}
        lines.append(
            "  Стоимость: "
            f"runs={cost.get('runs', 0)}, missing={cost.get('missing', 0)}, "
            f"complete={cost.get('complete_runs', 0)}, incomplete={cost.get('incomplete_runs', 0)}, "
            f"amount={cost.get('amount') or '—'} {cost.get('currency') or ''}, "
            f"known_amount={cost.get('known_amount') or '—'} {cost.get('currency') or ''}, "
            f"sources={','.join(cost.get('sources') or []) or '—'}"
        )
        lines.append(
            f"  Полнота usage: complete={item.get('usage_complete_runs', 0)}, "
            f"incomplete={item.get('usage_incomplete_runs', 0)}"
        )
    return "\n".join(lines)


def statistics_to_json(stats: Mapping[str, Any]) -> str:
    return json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True)
