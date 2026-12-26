"""Исполнение benchmark checkpoint-3.2 с локальными журналами и Langfuse.

Реальные сетевые вызовы здесь не выполняются автоматически: вызывающий код
передаёт фабрику клиентов (в CLI — реальный Disputa-клиент, в тестах — fake).
"""

from __future__ import annotations

import json
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Mapping

from src.catalog import LLMTransportError, load_catalog
from src.catalog.llm_client import ALLOWED_CHAT_MODELS
from src.pipeline.config import PIPELINE_VERSION, PROFILE_VERSION
from src.pipeline.criteria import (
    CRITERIA_NAMES,
    FAIL,
    NOT_APPLICABLE,
    evaluate_scenario,
    is_solved,
)
from src.pipeline.runner import run_pipeline
from src.pipeline.scenarios import load_scenarios_v2
from src.telemetry.usage import (
    aggregate_attempt_costs,
    aggregate_attempt_usage,
    load_tariffs,
)

from .config import ROOT, make_client_factory, validate_config
from .journal import (
    PROMPT_VERSION_LABEL,
    ExperimentJournal,
    JournalError,
    compute_hashes,
    open_experiment_journal,
)
from .plan import SCHEMA_VERSION, utc_now_iso

PROMPT_VERSIONS = PROMPT_VERSION_LABEL
DEFAULT_MAX_ATTEMPTS = 3


class BenchmarkError(Exception):
    """Безопасная ошибка запуска benchmark без секретов и сырых исключений."""


class AttemptLimiter:
    """Общий счётчик HTTP-попыток на эксперимент с жёстким лимитом."""

    def __init__(self, max_attempts: int | None = None, *, initial_used: int = 0) -> None:
        if max_attempts is not None:
            if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
                raise BenchmarkError("Лимит HTTP-попыток должен быть целым числом не меньше 1.")
        if isinstance(initial_used, bool) or not isinstance(initial_used, int) or initial_used < 0:
            raise BenchmarkError("Начальное число попыток должно быть неотрицательным целым.")
        self.max_attempts = max_attempts
        self.used = initial_used

    @property
    def exhausted(self) -> bool:
        return self.max_attempts is not None and self.used >= self.max_attempts

    def try_acquire(self) -> bool:
        if self.max_attempts is not None and self.used >= self.max_attempts:
            return False
        self.used += 1
        return True

    def wrap(self, transport: Callable[..., Any]) -> Callable[..., Any]:
        """Оборачивает HTTP-транспорт: лимит проверяется до отправки запроса."""

        def wrapped(url: str, headers: dict[str, str], body: bytes, timeout: float):
            if not self.try_acquire():
                raise LLMTransportError(
                    "http_attempt_limit_reached",
                    "Достигнут лимит HTTP-попыток benchmark; запрос не отправлялся.",
                    pre_send=True,
                )
            return transport(url, headers, body, timeout)

        return wrapped


class _RunTracer:
    """Собирает LLM-вызовы запуска и пересылает хуки в Langfuse-трассировщик."""

    def __init__(self, langfuse_tracer: Any | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self._langfuse = langfuse_tracer

    def _forward(self, method: str, *args: Any, **kwargs: Any) -> None:
        if self._langfuse is None:
            return
        callback = getattr(self._langfuse, method, None)
        if not callable(callback):
            return
        try:
            callback(*args, **kwargs)
        except Exception:
            # Наблюдаемость не должна ломать запуск и журнал.
            pass

    def add_call(self, call: Mapping[str, Any]) -> None:
        if isinstance(call, Mapping):
            self.calls.append(dict(call))
        self._forward("add_call", call)

    def add_event(self, event: Mapping[str, Any]) -> None:
        if isinstance(event, Mapping):
            self.events.append(dict(event))
        self._forward("add_event", event)

    def stage_started(self, name: str, metadata: Any = None) -> None:
        self._forward("stage_started", name, metadata=metadata)

    def stage_finished(
        self,
        name: str,
        *,
        metadata: Any = None,
        output: Any = None,
        level: Any = None,
        status_message: Any = None,
    ) -> None:
        self._forward(
            "stage_finished",
            name,
            metadata=metadata,
            output=output,
            level=level,
            status_message=status_message,
        )

    def generation_started(self, meta: Any) -> None:
        self._forward("generation_started", meta)

    def generation_finished(self, call: Any) -> None:
        self._forward("generation_finished", call)


class _CostBudget:
    """Отслеживает достоверную суммарную стоимость для денежного лимита."""

    def __init__(self, limit: Decimal | None, currency: str, existing_runs: list[dict[str, Any]]) -> None:
        self.limit = limit
        self.currency = currency
        self.complete = True
        self.known = Decimal("0")
        self.known_any = False
        self.currencies: set[str] = set()
        for run in existing_runs:
            self.observe(run.get("cost") if isinstance(run, Mapping) else None)

    def observe(self, cost: Any) -> None:
        if not isinstance(cost, Mapping):
            self.complete = False
            return
        if cost.get("complete") is not True:
            self.complete = False
        amount = _decimal_or_none(
            cost.get("known_amount") if cost.get("known_amount") is not None else cost.get("amount")
        )
        if amount is not None:
            self.known += amount
            self.known_any = True
        currency = cost.get("currency")
        if isinstance(currency, str) and currency:
            self.currencies.add(currency)

    def reliable(self) -> bool:
        if not self.complete:
            return False
        if self.currencies - {self.currency}:
            return False
        return True

    def reached(self) -> bool:
        return self.limit is not None and self.reliable() and self.known >= self.limit

    def summary(self) -> dict[str, Any]:
        return {
            "currency": self.currency,
            "limit": str(self.limit) if self.limit is not None else None,
            "reliable": self.reliable(),
            "complete": self.complete,
            "known_amount": str(self.known) if self.known_any else None,
            "currencies": sorted(self.currencies),
        }


def _decimal_or_none(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return result if result.is_finite() and result >= 0 else None


def _safe_error_list(errors: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    if not isinstance(errors, list):
        return result
    for error in errors:
        if not isinstance(error, Mapping):
            continue
        result.append(
            {
                "step": error.get("step") if isinstance(error.get("step"), str) else None,
                "type": error.get("type") if isinstance(error.get("type"), str) else None,
                "code": error.get("code") if isinstance(error.get("code"), str) else None,
            }
        )
    return result


def _call_records(
    calls: list[dict[str, Any]],
    *,
    experiment_id: str,
    run_id: str,
    scenario_id: str,
    model: str,
    repetition: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Возвращает записи calls.jsonl (по одной на HTTP-попытку) и сырые попытки."""
    records: list[dict[str, Any]] = []
    raw_attempts: list[dict[str, Any]] = []
    for call in calls:
        if not isinstance(call, Mapping):
            continue
        for attempt in call.get("attempts") or []:
            if not isinstance(attempt, Mapping):
                continue
            raw_attempts.append(dict(attempt))
            records.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "record_type": "call_attempt",
                    "experiment_id": experiment_id,
                    "run_id": run_id,
                    "scenario_id": scenario_id,
                    "model": model,
                    "repetition": repetition,
                    "call_index": call.get("call_index"),
                    "step": call.get("step"),
                    "prompt_version": call.get("prompt_version"),
                    "prompt_sha256": call.get("prompt_sha256"),
                    "attempt_index": attempt.get("attempt_index"),
                    "status": attempt.get("status"),
                    "http_status": attempt.get("http_status"),
                    "error_code": attempt.get("error_code"),
                    "duration_ms": attempt.get("duration_ms"),
                    "retry_delay_ms": attempt.get("retry_delay_ms"),
                    "call_duration_ms": call.get("duration_ms"),
                    "call_status": call.get("status"),
                    "call_error_code": call.get("error_code"),
                    "attempt_count": call.get("attempt_count"),
                    "model_requested": attempt.get("model_requested"),
                    "model_returned": attempt.get("model_returned"),
                    "provider": attempt.get("provider"),
                    "model_version": attempt.get("model_version"),
                    "request_params": attempt.get("request_params"),
                    "usage": attempt.get("usage"),
                    "potentially_billable": attempt.get("potentially_billable"),
                    "cost": attempt.get("cost"),
                }
            )
    return records, raw_attempts


def _safe_evaluate(
    scenario: dict[str, Any],
    result: dict[str, Any],
    catalog: list[dict[str, Any]],
) -> dict[str, Any]:
    try:
        return evaluate_scenario(scenario, result, catalog)
    except Exception:
        criteria = {
            "task_solved": FAIL,
            "budget_valid": NOT_APPLICABLE,
            "compatibility_valid": NOT_APPLICABLE,
            "catalog_valid": NOT_APPLICABLE,
            "response_valid": FAIL,
            "critical_requirements_valid": FAIL,
        }
        return {
            "id": scenario.get("id"),
            "criteria": criteria,
            "criteria_diagnostics": {
                name: [{"code": "evaluation_error"}]
                for name in CRITERIA_NAMES
            },
            "expected_criteria": scenario.get("expected_criteria") or {},
            "mismatches": [
                {
                    "criterion": name,
                    "expected": (scenario.get("expected_criteria") or {}).get(name),
                    "actual": criteria[name],
                }
                for name in CRITERIA_NAMES
            ],
            "passed": False,
        }


def _error_result(error: Exception, duration_ms: float) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "pipeline_status": "unexpected_error",
        "status": "error",
        "profile": None,
        "retrieval": None,
        "recommendation": None,
        "selected_variant_id": None,
        "selected_variant": None,
        "variants": [],
        "errors": [
            {
                "step": "pipeline",
                "type": type(error).__name__,
                "code": type(error).__name__,
            }
        ],
        "duration_ms": duration_ms,
    }


def _notify(progress: Callable[[str], None] | None, text: str) -> None:
    if progress is None:
        return
    try:
        progress(text)
    except Exception:
        pass


def run_benchmark(
    plan: Mapping[str, Any],
    *,
    base_dir: str | Path,
    client_factory: Callable[[str, AttemptLimiter], Any],
    root: str | Path | None = None,
    scenarios: list[dict[str, Any]] | None = None,
    catalog: list[dict[str, Any]] | None = None,
    tariffs: Mapping[str, Any] | None = None,
    langfuse_adapter: Any | None = None,
    resume: bool = False,
    max_http_attempts: int | None = None,
    max_cost: Any | None = None,
    cost_currency: str = "USD",
    progress: Callable[[str], None] | None = None,
    timer: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Выполняет план последовательно, пишет журналы и возвращает безопасную сводку."""
    root_path = Path(root) if root is not None else ROOT
    experiment_id = plan.get("experiment_id")
    if not isinstance(experiment_id, str) or not experiment_id:
        raise BenchmarkError("В плане отсутствует experiment_id.")
    if plan.get("schema_version") != SCHEMA_VERSION:
        raise BenchmarkError("Неподдерживаемая версия плана.")
    items = plan.get("items")
    if not isinstance(items, list) or not items:
        raise BenchmarkError("План не содержит запусков.")
    if client_factory is None:
        raise BenchmarkError("Не задана фабрика LLM-клиентов.")
    if max_http_attempts is not None and (
        isinstance(max_http_attempts, bool)
        or not isinstance(max_http_attempts, int)
        or max_http_attempts < 1
    ):
        raise BenchmarkError("Лимит HTTP-попыток должен быть целым числом не меньше 1.")

    if scenarios is None or catalog is None:
        try:
            loaded_catalog = catalog if catalog is not None else load_catalog(root_path / "data" / "catalog.json")
            loaded_scenarios = (
                scenarios if scenarios is not None else load_scenarios_v2(root_path, loaded_catalog)
            )
        except Exception:
            raise BenchmarkError("Не удалось загрузить или проверить каталог/сценарии.")
        catalog = loaded_catalog
        scenarios = loaded_scenarios
    scenarios_by_id = {item["id"]: item for item in scenarios}
    for item in items:
        if item.get("scenario_id") not in scenarios_by_id:
            raise BenchmarkError("План ссылается на неизвестный сценарий.")
        if item.get("model") not in ALLOWED_CHAT_MODELS:
            raise BenchmarkError("План содержит модель вне разрешённого списка.")

    tariffs_path = root_path / "data" / "tariffs.json"
    if tariffs is None:
        try:
            tariffs = load_tariffs(tariffs_path) if tariffs_path.exists() else None
        except ValueError:
            raise BenchmarkError("Конфигурация тарифов data/tariffs.json невалидна.")

    max_limit: Decimal | None = None
    if max_cost is not None:
        max_limit = _decimal_or_none(max_cost)
        if max_limit is None:
            raise BenchmarkError("--max-cost должен быть неотрицательным числом.")
    currency = (cost_currency or "").strip().upper()
    if not currency:
        raise BenchmarkError("Валюта денежного лимита должна быть непустой строкой.")

    config = {
        **dict(plan.get("config") or {}),
        "models": list(plan.get("models") or []),
        "scenario_ids": list(plan.get("scenario_ids") or []),
        "repetitions": plan.get("repetitions"),
        "seed": plan.get("seed"),
        "max_http_attempts": max_http_attempts,
        "max_cost": str(max_limit) if max_limit is not None else None,
        "cost_currency": currency,
        "pipeline_version": PIPELINE_VERSION,
    }
    hashes = compute_hashes(root_path, tariffs_path=tariffs_path)
    try:
        journal, manifest = open_experiment_journal(
            base_dir,
            experiment_id=experiment_id,
            config=config,
            hashes=hashes,
            resume=resume,
        )
    except JournalError as exc:
        raise BenchmarkError(str(exc))

    try:
        existing_runs = journal.read_runs()
        existing_calls = journal.read_calls()
        existing_run_ids = journal.existing_run_ids()
    except JournalError as exc:
        raise BenchmarkError(str(exc))
    attempts_used = len(existing_calls)
    limiter = AttemptLimiter(max_http_attempts, initial_used=attempts_used)
    cost_budget = _CostBudget(max_limit, currency, existing_runs)
    warnings: list[str] = []
    executed = 0
    skipped = 0
    stop_reason = "completed"
    budget_warning_emitted = False
    clients: dict[str, Any] = {}

    def get_client(model: str) -> Any:
        if model not in clients:
            clients[model] = client_factory(model, limiter)
        return clients[model]

    def check_budget_before_run() -> bool:
        """Возвращает True, если нужно остановиться по достоверному бюджету."""
        nonlocal budget_warning_emitted
        if max_limit is None:
            return False
        if not cost_budget.reliable():
            if not budget_warning_emitted:
                budget_warning_emitted = True
                warnings.append(
                    "Денежный лимит не гарантируется: стоимость части попыток неизвестна "
                    "(нет usage/тарифа или валюта не совпадает). Остановка по бюджету отключена."
                )
                _notify(progress, f"ВНИМАНИЕ: {warnings[-1]}")
            return False
        return cost_budget.reached()

    try:
        for item in items:
            run_id = item["run_id"]
            if run_id in existing_run_ids:
                skipped += 1
                continue
            if max_http_attempts is not None and attempts_used >= max_http_attempts:
                stop_reason = "http_attempt_limit"
                break
            if check_budget_before_run():
                stop_reason = "budget_limit"
                break

            model = item["model"]
            scenario_id = item["scenario_id"]
            repetition = item["repetition"]
            scenario = scenarios_by_id[scenario_id]
            try:
                client = get_client(model)
            except Exception as exc:
                raise BenchmarkError(
                    f"Не удалось создать клиент для модели {model}: {type(exc).__name__}"
                )

            meta = {
                "experiment_id": experiment_id,
                "run_id": run_id,
                "scenario_id": scenario_id,
                "scenario_group": scenario.get("group"),
                "model": model,
                "repetition": repetition,
                "prompt_version": PROMPT_VERSIONS,
                "pipeline_version": PIPELINE_VERSION,
            }
            langfuse_tracer = None
            if langfuse_adapter is not None:
                try:
                    langfuse_tracer = langfuse_adapter.start_trace(meta)
                except Exception:
                    langfuse_tracer = None
            tracer = _RunTracer(langfuse_tracer)
            started_at = utc_now_iso()
            started_clock = timer()
            try:
                result = run_pipeline(
                    scenario["text"],
                    client,
                    catalog,
                    tracer=tracer,
                    timer=timer,
                    tariffs=tariffs,
                )
                duration_ms = result.get("duration_ms")
                if not isinstance(duration_ms, (int, float)) or isinstance(duration_ms, bool):
                    duration_ms = (timer() - started_clock) * 1000
            except Exception as exc:
                duration_ms = (timer() - started_clock) * 1000
                result = _error_result(exc, round(max(0.0, duration_ms), 3))
                # Необработанные сообщения исключений и трейсбеки не журналируются.
            duration_ms = round(max(0.0, float(duration_ms)), 3)
            finished_at = utc_now_iso()

            calls = [call for call in tracer.calls if isinstance(call, Mapping)]
            call_records, raw_attempts = _call_records(
                calls,
                experiment_id=experiment_id,
                run_id=run_id,
                scenario_id=scenario_id,
                model=model,
                repetition=repetition,
            )
            usage_agg = aggregate_attempt_usage(raw_attempts)
            cost_agg = aggregate_attempt_costs(raw_attempts, tariffs=tariffs)
            evaluation = _safe_evaluate(scenario, result, catalog)
            criteria = evaluation["criteria"]
            recommendation = result.get("recommendation")

            if langfuse_tracer is not None:
                try:
                    langfuse_tracer.finish(result, criteria)
                except Exception:
                    pass

            errors_safe = _safe_error_list(result.get("errors"))
            first_error = errors_safe[0] if errors_safe else {}
            run_record: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "record_type": "run",
                "experiment_id": experiment_id,
                "run_id": run_id,
                "sequence": item.get("sequence"),
                "scenario_id": scenario_id,
                "scenario_group": scenario.get("group"),
                "model": model,
                "repetition": repetition,
                "started_at": started_at,
                "finished_at": finished_at,
                "pipeline_version": PIPELINE_VERSION,
                "profile_version": PROFILE_VERSION,
                "prompt_version": PROMPT_VERSIONS,
                "prompt_versions": dict(manifest.get("hashes", {}).get("prompt_versions") or {}),
                "pipeline_status": result.get("pipeline_status"),
                "status": result.get("status"),
                "outcome": recommendation.get("outcome")
                if isinstance(recommendation, Mapping)
                else None,
                "selected_variant_id": result.get("selected_variant_id"),
                "criteria": criteria,
                "criteria_diagnostics": evaluation.get("criteria_diagnostics") or {},
                "expected_criteria": scenario.get("expected_criteria"),
                "mismatches": evaluation.get("mismatches") or [],
                "passed": bool(evaluation.get("passed")),
                "solved": is_solved(criteria),
                "duration_ms": duration_ms,
                "llm_duration_ms": (result.get("llm") or {}).get("duration_ms")
                if isinstance(result.get("llm"), Mapping)
                else None,
                "logical_llm_calls": len(calls),
                "http_attempts": len(raw_attempts),
                "usage_complete": bool(usage_agg["complete"]),
                "missing_usage_attempts": int(usage_agg["missing_attempts"]),
                "billable_attempts": int(usage_agg["billable_attempts"]),
                "tokens": usage_agg["usage"],
                "cost": cost_agg,
                "errors": errors_safe,
                "error_code": first_error.get("code") or first_error.get("type"),
            }

            journal.append_calls(call_records)
            journal.append_run(run_record)
            existing_runs.append(run_record)
            existing_run_ids.add(run_id)
            executed += 1
            attempts_used += len(call_records)
            if limiter.used < attempts_used:
                limiter.used = attempts_used
            cost_budget.observe(cost_agg)

            _notify(
                progress,
                f"[{executed}] {model} | {scenario_id} | r{repetition} | "
                f"{run_record['pipeline_status']} | solved={run_record['solved']} | {duration_ms} мс",
            )

            if run_record["pipeline_status"] == "llm_transport_error" and run_record["error_code"] == "http_attempt_limit_reached":
                stop_reason = "http_attempt_limit"
                break
            if max_limit is not None:
                if not cost_budget.reliable():
                    check_budget_before_run()
                elif cost_budget.reached():
                    stop_reason = "budget_limit"
                    break
        else:
            # Если все запуски уже были выполнены ранее, это не ошибка, а полный resume.
            if executed == 0 and skipped:
                stop_reason = "completed"
    finally:
        if langfuse_adapter is not None:
            try:
                langfuse_adapter.flush()
            except Exception:
                pass

    adapter_warnings = []
    if langfuse_adapter is not None:
        try:
            adapter_warnings = list(getattr(langfuse_adapter, "warnings", []) or [])
        except Exception:
            adapter_warnings = []
    for warning in adapter_warnings:
        if warning not in warnings:
            warnings.append(str(warning))

    recorded_solved = sum(
        1
        for run in existing_runs
        if isinstance(run, Mapping) and is_solved(run.get("criteria"))
    )
    recorded_runs = len(existing_run_ids)
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "experiment_dir": str(journal.experiment_dir),
        "preset": plan.get("preset"),
        "planned_runs": len(items),
        "executed_runs": executed,
        "skipped_runs": skipped,
        "recorded_runs": recorded_runs,
        "solved_runs": recorded_solved,
        "solved_share": (recorded_solved / recorded_runs) if recorded_runs else None,
        "attempts_used": attempts_used,
        "max_http_attempts": max_http_attempts,
        "stop_reason": stop_reason,
        "cost": cost_budget.summary(),
        "warnings": warnings,
        "langfuse": {
            "enabled": bool(getattr(langfuse_adapter, "enabled", False)),
            "reason": getattr(langfuse_adapter, "reason", None),
        },
        "manifest": {
            "config_fingerprint": manifest.get("config_fingerprint"),
            "hashes": manifest.get("hashes"),
        },
    }


def run_benchmark_from_env(
    plan: Mapping[str, Any],
    *,
    env: Mapping[str, str],
    base_dir: str | Path,
    root: str | Path | None = None,
    resume: bool = False,
    max_http_attempts: int | None = None,
    max_cost: Any | None = None,
    cost_currency: str = "USD",
    langfuse_adapter: Any | None = None,
    progress: Callable[[str], None] | None = None,
    timer: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Удобная обёртка для CLI: реальная фабрика клиентов и проверка конфигурации."""
    root_path = Path(root) if root is not None else ROOT
    report = validate_config(env, root=root_path)
    if not report["ok"]:
        raise BenchmarkError("Конфигурация не прошла проверку: " + "; ".join(report["errors"]))
    if langfuse_adapter is None:
        from src.telemetry.langfuse_adapter import create_adapter

        langfuse_adapter = create_adapter(env)
    return run_benchmark(
        plan,
        base_dir=base_dir,
        root=root_path,
        client_factory=make_client_factory(env),
        langfuse_adapter=langfuse_adapter,
        resume=resume,
        max_http_attempts=max_http_attempts,
        max_cost=max_cost,
        cost_currency=cost_currency,
        progress=progress,
        timer=timer,
    )
