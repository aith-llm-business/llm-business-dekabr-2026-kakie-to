"""Единый вход полного пайплайна checkpoint-3.2.

Шаги: запрос -> 1-й LLM-вызов (профиль) -> валидация -> поиск по каталогу ->
проверка совместимости -> расчёт стоимости -> контекст -> 2-й LLM-вызов
(рекомендация) -> программная валидация -> таблица и итоги.

Единица измерения времени — полный запуск: от начала обработки текста до
результата или терминальной ошибки. В длительность входят ожидание API,
повторы и задержки между HTTP-попытками; выгрузка телеметрии и запись
локальных журналов выполняются снаружи и в длительность не входят.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Callable, Mapping

from src.catalog import CatalogDataError, LLMTransportError, load_catalog
from src.telemetry.usage import (
    aggregate_attempt_costs,
    aggregate_attempt_usage,
    attempt_is_potentially_billable,
    canonical_usage,
    compute_attempt_cost,
    safe_usage,
)

from .config import PIPELINE_VERSION, PROFILE_VERSION
from .offer import OfferError, build_offer, build_variant_summary
from .profile import ExtractionError, parse_response_text
from .prompts import (
    PROFILE_PROMPT_VERSION,
    PROFILE_SYSTEM_PROMPT,
    RECOMMENDATION_PROMPT_VERSION,
    RECOMMENDATION_SYSTEM_PROMPT,
)
from .recommendation import (
    RecommendationError,
    parse_recommendation_text,
    validate_recommendation_against_result,
)
from .retrieval import retrieve

SCHEMA_VERSION = PIPELINE_VERSION
# Обратная совместимость импорта из предыдущих тестов/модулей.
assert SCHEMA_VERSION == "checkpoint-3.2"

_SAFE_PARAM_KEYS = frozenset({"model", "message_count", "roles", "max_tokens", "temperature", "top_p", "stream"})
_ERROR_STATUS_BY_CODE = {
    "auth_error": 401,
    "rate_limited": 429,
    "redirect_blocked": 302,
    "request_rejected": 400,
    "provider_error": 500,
    "invalid_gateway_json": 200,
    "timeout": None,
    "connection_error": None,
}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _notify_external(external: Any, method: str, *args: Any, **kwargs: Any) -> None:
    if external is None:
        return
    callback = getattr(external, method, None)
    if not callable(callback):
        return
    try:
        callback(*args, **kwargs)
    except Exception:
        # Наблюдаемость не должна ломать пайплайн и локальный журнал.
        pass


class _ObservedStage:
    """Контекст фазы пайплайна для внешнего наблюдателя (например, Langfuse)."""

    def __init__(self, external: Any, name: str, metadata: dict[str, Any] | None = None) -> None:
        self.external = external
        self.name = name
        self.metadata = dict(metadata or {})
        self.output: Any = None
        self.level: str | None = None
        self.status_message: str | None = None
        self._active = False

    def __enter__(self) -> "_ObservedStage":
        self._active = True
        _notify_external(self.external, "stage_started", self.name, metadata=self.metadata or None)
        return self

    def update(self, *, metadata: dict[str, Any] | None = None, output: Any = None) -> None:
        if metadata:
            self.metadata.update(metadata)
        if output is not None:
            self.output = output

    def fail(self, status_message: str) -> None:
        self.level = "ERROR"
        self.status_message = status_message

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None and self.level is None:
            self.level = "ERROR"
            self.status_message = exc_type.__name__
        if self._active:
            _notify_external(
                self.external,
                "stage_finished",
                self.name,
                metadata=self.metadata or None,
                output=self.output,
                level=self.level,
                status_message=self.status_message,
            )
            self._active = False
        return False


def build_recommendation_context(retrieval: dict[str, Any]) -> dict[str, Any]:
    """Формирует вход второго вызова только из фактов программы.

    Эталонные сценарии и ожидаемые ответы сюда не передаются.
    """
    variants: list[dict[str, Any]] = []
    for item in retrieval.get("items") or []:
        cpu = item.get("cpu") or {}
        gpu = item.get("gpu")
        motherboard = item.get("motherboard")
        compat = item.get("compatibility") or {}
        variants.append(
            {
                "variant_id": item.get("variant_id"),
                "mode": item.get("mode"),
                "cpu": {"id": cpu.get("id"), "name": cpu.get("name"), "price_rub": cpu.get("price_rub")},
                "gpu": (
                    {"id": gpu.get("id"), "name": gpu.get("name"), "price_rub": gpu.get("price_rub")}
                    if isinstance(gpu, dict)
                    else None
                ),
                "motherboard": (
                    {
                        "id": motherboard.get("id"),
                        "name": motherboard.get("name"),
                        "price_rub": motherboard.get("price_rub"),
                        "source": item.get("motherboard_source"),
                    }
                    if isinstance(motherboard, dict)
                    else None
                ),
                "graphics_chip": item.get("graphics_chip"),
                "cpu_gpu_total_rub": item.get("cpu_gpu_total_rub"),
                "motherboard_cost_rub": item.get("motherboard_cost_rub"),
                "total_rub": item.get("total_rub"),
                "remaining_rub": item.get("remaining_rub"),
                "compatibility_status": compat.get("status"),
                "compatibility_checks": [
                    {
                        "code": check.get("code"),
                        "status": check.get("status"),
                        "issue": check.get("issue"),
                        "message": check.get("message"),
                    }
                    for check in (compat.get("checks") or [])
                ],
                "issues": compat.get("issues") or [],
                "pending_issues": compat.get("pending_issues") or [],
            }
        )
    return {
        "profile": retrieval.get("profile"),
        "selection_scope": retrieval.get("selection_scope"),
        "status": retrieval.get("status"),
        "reasons": retrieval.get("reasons") or [],
        "warnings": retrieval.get("warnings") or [],
        "budget": {
            "scope": (retrieval.get("budget") or {}).get("scope"),
            "budget_rub": (retrieval.get("budget") or {}).get("budget_rub"),
            "reserve_rub": (retrieval.get("budget") or {}).get("reserve_rub"),
            "reserve_config_rub": (retrieval.get("budget") or {}).get("reserve_config_rub"),
            "limit_rub": retrieval.get("limit_rub"),
            "remaining_rub": (retrieval.get("budget") or {}).get("remaining_rub"),
        },
        "compatibility_status": retrieval.get("compatibility_status"),
        "full_system_checked": retrieval.get("full_system_checked"),
        "resolved": retrieval.get("resolved") or {},
        "incompatibility": retrieval.get("incompatibility") or [],
        "variants": variants,
    }


class PipelineTrace:
    """Минимальный сборщик событий без привязки к внешнему сервису.

    События содержат шаг, версии промптов, хеши, usage, модели и длительности,
    но не содержат ключей, заголовков, URL и полного текста запросов.
    """

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.calls: list[dict[str, Any]] = []

    def add_event(self, event: dict[str, Any]) -> None:
        self.events.append(event)

    def add_call(self, call: dict[str, Any]) -> None:
        self.calls.append(call)
        self.events.append({"type": "llm_call", **call})


def _add_event(internal: PipelineTrace, external: Any, event: dict[str, Any]) -> None:
    internal.add_event(event)
    if external is not None and external is not internal and hasattr(external, "add_event"):
        _notify_external(external, "add_event", event)


def _add_call(internal: PipelineTrace, external: Any, call: dict[str, Any]) -> None:
    internal.add_call(call)
    if external is not None and external is not internal and hasattr(external, "add_call"):
        _notify_external(external, "add_call", call)


def _sum_usage(calls: list[dict[str, Any]]) -> dict[str, Any] | None:
    totals: dict[str, Any] = {}
    for call in calls:
        usage = canonical_usage(call.get("usage"))
        for key, value in usage.items():
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                totals[key] = totals.get(key, 0) + value
    return totals or None


def _safe_request_params(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    result: dict[str, Any] = {}
    for key in _SAFE_PARAM_KEYS:
        if key not in value:
            continue
        item = value[key]
        if key == "roles" and isinstance(item, (list, tuple)):
            if all(isinstance(role, str) for role in item):
                result[key] = list(item)
        elif isinstance(item, str) and len(item) <= 200:
            result[key] = item
        elif isinstance(item, bool):
            result[key] = item
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            result[key] = item
    return result or None


def _model_requested_of(client: Any, response: Any = None) -> str | None:
    for candidate in (
        getattr(response, "model_requested", None),
        getattr(client, "model", None),
        getattr(client, "_model", None),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def _normalize_attempts(
    raw_attempts: list[Any] | None,
    *,
    call_record: dict[str, Any],
    client: Any,
    response: Any,
    tariffs: Mapping[str, Any] | None,
    call_started: float,
    call_duration_ms: float,
    timer: Callable[[], float],
    error: LLMTransportError | None = None,
) -> list[dict[str, Any]]:
    """Приводит HTTP-попытки к безопасной структуре и считает стоимость."""
    model_fallback = _model_requested_of(client, response)
    items: list[dict[str, Any]] = []
    raw_list = list(raw_attempts or [])
    if not raw_list:
        if error is not None and error.code == "http_attempt_limit_reached":
            return items
        if error is not None:
            mapped_status = _ERROR_STATUS_BY_CODE.get(error.code)
            raw_list = [
                {
                    "attempt_index": 1,
                    "status": "error",
                    "http_status": mapped_status,
                    "error_code": error.code,
                    "duration_ms": call_duration_ms,
                    "usage": None,
                    "model_requested": model_fallback,
                    "model_returned": None,
                    "request_params": None,
                }
            ]
        elif response is not None:
            raw_list = [
                {
                    "attempt_index": 1,
                    "status": "ok",
                    "http_status": 200,
                    "error_code": None,
                    "duration_ms": call_duration_ms,
                    "usage": getattr(response, "usage", None),
                    "model_requested": model_fallback,
                    "model_returned": getattr(response, "model_returned", None),
                    "provider": getattr(response, "provider", None),
                    "model_version": getattr(response, "model_version", None),
                    "request_params": {"model": model_fallback},
                }
            ]
    for index, raw in enumerate(raw_list, start=1):
        if not isinstance(raw, Mapping):
            raw = {}
        usage = safe_usage(raw.get("usage"))
        http_status = raw.get("http_status")
        if isinstance(http_status, bool) or not isinstance(http_status, int):
            http_status = None
        error_code = raw.get("error_code") if isinstance(raw.get("error_code"), str) else None
        status = raw.get("status") if raw.get("status") in ("ok", "error") else ("error" if error_code else "ok")
        attempt_index = raw.get("attempt_index")
        if not isinstance(attempt_index, int) or isinstance(attempt_index, bool) or attempt_index < 1:
            attempt_index = index
        duration_ms = raw.get("duration_ms")
        if isinstance(duration_ms, bool) or not isinstance(duration_ms, (int, float)):
            duration_ms = call_duration_ms
        raw_delay = raw.get("retry_delay_ms")
        if isinstance(raw_delay, bool) or not isinstance(raw_delay, (int, float)):
            raw_delay = None
        model_requested = raw.get("model_requested")
        if not isinstance(model_requested, str) or not model_requested.strip():
            model_requested = model_fallback
        model_returned = raw.get("model_returned")
        if not isinstance(model_returned, str) or not model_returned.strip():
            model_returned = None
        provider = raw.get("provider")
        if not isinstance(provider, str) or not provider.strip():
            provider = None
        model_version = raw.get("model_version")
        if not isinstance(model_version, str) or not model_version.strip():
            model_version = None
        billable = raw.get("potentially_billable")
        if not isinstance(billable, bool):
            billable = attempt_is_potentially_billable(http_status, error_code)
        cost = compute_attempt_cost(usage, model=model_requested or "", tariffs=tariffs)
        record: dict[str, Any] = {
            "attempt_index": attempt_index,
            "status": status,
            "http_status": http_status,
            "error_code": error_code,
            "duration_ms": round(float(duration_ms), 3),
            "retry_delay_ms": round(float(raw_delay), 3) if raw_delay is not None else None,
            "model_requested": model_requested,
            "model_returned": model_returned,
            "provider": provider,
            "model_version": model_version,
            "request_params": _safe_request_params(raw.get("request_params")),
            "usage": usage,
            "potentially_billable": billable,
            "cost": cost,
            "step": call_record.get("step"),
            "call_index": call_record.get("call_index"),
        }
        items.append(record)
    return items


def _llm_call(
    client: Any,
    internal: PipelineTrace,
    external: Any,
    timer: Callable[[], float],
    *,
    call_index: int,
    step: str,
    system_prompt: str,
    prompt_version: str,
    user_text: str,
    tariffs: Mapping[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    prompt_sha256 = _sha256(system_prompt)
    started = timer()
    model_hint = _model_requested_of(client)
    _notify_external(
        external,
        "generation_started",
        {
            "call_index": call_index,
            "step": step,
            "prompt_version": prompt_version,
            "prompt_sha256": prompt_sha256,
            "model_requested": model_hint,
        },
    )
    record: dict[str, Any] = {
        "call_index": call_index,
        "step": step,
        "prompt_version": prompt_version,
        "prompt_sha256": prompt_sha256,
        "model_requested": model_hint,
        "model_returned": None,
        "provider": None,
        "model_version": None,
        "request_params": None,
        "usage": None,
        "duration_ms": None,
        "status": "ok",
        "attempt_count": 0,
        "attempts": [],
    }
    try:
        try:
            response = client.complete(system_prompt, user_text)
        except LLMTransportError as exc:
            duration_ms = round(max(0.0, timer() - started) * 1000, 3)
            record.update(
                {
                    "duration_ms": duration_ms,
                    "status": "error",
                    "error_type": "transport",
                    "error_code": exc.code,
                }
            )
            attempts = _normalize_attempts(
                getattr(exc, "attempts", None),
                call_record=record,
                client=client,
                response=None,
                tariffs=tariffs,
                call_started=started,
                call_duration_ms=duration_ms,
                timer=timer,
                error=exc,
            )
            record["attempts"] = attempts
            record["attempt_count"] = len(attempts)
            record["model_requested"] = record["model_requested"] or (
                attempts[0].get("model_requested") if attempts else None
            )
            record["request_params"] = attempts[0].get("request_params") if attempts else None
            record["attempt_usage"] = aggregate_attempt_usage(attempts)
            _add_call(internal, external, record)
            _notify_external(external, "generation_finished", record)
            raise
        except BaseException as exc:
            # Неожиданная ошибка клиента: закрываем generation и не подменяем её.
            duration_ms = round(max(0.0, timer() - started) * 1000, 3)
            record.update(
                {
                    "duration_ms": duration_ms,
                    "status": "error",
                    "error_type": "unexpected",
                    "error_code": type(exc).__name__,
                }
            )
            _notify_external(external, "generation_finished", record)
            raise
        duration_ms = round(max(0.0, timer() - started) * 1000, 3)
        usage = safe_usage(getattr(response, "usage", None))
        model_returned = getattr(response, "model_returned", None)
        if not isinstance(model_returned, str) or not model_returned.strip():
            model_returned = None
        provider = getattr(response, "provider", None)
        if not isinstance(provider, str) or not provider.strip():
            provider = None
        model_version = getattr(response, "model_version", None)
        if not isinstance(model_version, str) or not model_version.strip():
            model_version = None
        requested = _model_requested_of(client, response)
        record.update(
            {
                "model_requested": requested,
                "model_returned": model_returned,
                "provider": provider,
                "model_version": model_version,
                "usage": usage,
                "duration_ms": duration_ms,
            }
        )
        attempts = _normalize_attempts(
            list(getattr(response, "attempts", []) or []),
            call_record=record,
            client=client,
            response=response,
            tariffs=tariffs,
            call_started=started,
            call_duration_ms=duration_ms,
            timer=timer,
        )
        record["attempts"] = attempts
        record["attempt_count"] = len(attempts)
        record["request_params"] = attempts[0].get("request_params") if attempts else None
        record["attempt_usage"] = aggregate_attempt_usage(attempts)
        _add_call(internal, external, record)
        _notify_external(external, "generation_finished", record)
        return response, record
    except LLMTransportError:
        raise


def _collect_attempts(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    attempts: list[dict[str, Any]] = []
    for call in calls:
        for attempt in call.get("attempts") or []:
            if isinstance(attempt, dict):
                attempts.append(attempt)
    return attempts


def _llm_summary(
    calls: list[dict[str, Any]],
    duration_ms: float,
    tariffs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    attempts = _collect_attempts(calls)
    attempt_usage = aggregate_attempt_usage(attempts)
    return {
        "calls": calls,
        "total_usage": _sum_usage(calls),
        "attempt_usage": attempt_usage["usage"],
        "usage_complete": attempt_usage["complete"],
        "missing_usage_attempts": attempt_usage["missing_attempts"],
        "billable_attempts": attempt_usage["billable_attempts"],
        "attempt_count": attempt_usage["attempts"],
        "cost": aggregate_attempt_costs(attempts, tariffs=tariffs),
        "duration_ms": round(duration_ms, 3),
    }


def _error_result(
    pipeline_status: str,
    error: dict[str, Any],
    *,
    calls: list[dict[str, Any]],
    events: list[dict[str, Any]],
    total_duration_ms: float,
    profile: dict[str, Any] | None = None,
    retrieval: dict[str, Any] | None = None,
    tariffs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    duration_ms = round(total_duration_ms, 3)
    return {
        "schema_version": SCHEMA_VERSION,
        "pipeline_version": SCHEMA_VERSION,
        "pipeline_status": pipeline_status,
        "status": "error",
        "profile": profile,
        "retrieval": retrieval,
        "recommendation": None,
        "selected_variant_id": None,
        "selected_variant": None,
        "variants": [],
        "errors": [error],
        "duration_ms": duration_ms,
        "llm": _llm_summary(calls, duration_ms, tariffs=tariffs),
        "trace": events,
    }


def run_pipeline(
    text: str,
    client: Any,
    catalog: list[dict[str, Any]] | None = None,
    *,
    tracer: Any | None = None,
    timer: Callable[[], float] = time.perf_counter,
    tariffs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Полный пайплайн с подменяемым клиентом, таймером и наблюдаемостью."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Текст запроса должен быть непустой строкой.")
    if client is None or not hasattr(client, "complete"):
        raise TypeError("Нужен клиент с методом complete(system_prompt, user_text).")

    external = tracer
    trace = PipelineTrace()
    started_all = timer()

    def fail(pipeline_status: str, error: dict[str, Any], *, profile=None, retrieval=None) -> dict[str, Any]:
        return _error_result(
            pipeline_status,
            error,
            calls=list(trace.calls),
            events=list(trace.events),
            total_duration_ms=(timer() - started_all) * 1000,
            profile=profile,
            retrieval=retrieval,
            tariffs=tariffs,
        )

    # 1. Первый LLM-вызов: извлечение профиля.
    with _ObservedStage(external, "extract_requirements") as stage:
        try:
            response, _call = _llm_call(
                client,
                trace,
                external,
                timer,
                call_index=1,
                step="profile_extraction",
                system_prompt=PROFILE_SYSTEM_PROMPT,
                prompt_version=PROFILE_PROMPT_VERSION,
                user_text=text,
                tariffs=tariffs,
            )
        except LLMTransportError as exc:
            stage.fail("llm_transport_error")
            return fail(
                "llm_transport_error",
                {"step": "profile_extraction", "type": "transport", "code": exc.code, "message": exc.message},
            )

        try:
            profile = parse_response_text(response.content)
        except ExtractionError as exc:
            stage.fail("profile_extraction_error")
            return fail(
                "profile_extraction_error",
                {"step": "profile_extraction", "type": "profile_validation", "message": str(exc)},
            )
        stage.update(output={"profile_version": PROFILE_VERSION})
        _add_event(trace, external, {"type": "profile_validated", "profile_version": PROFILE_VERSION})

    # 2-4. Поиск, совместимость, стоимость, контекст.
    started_retrieval = timer()
    try:
        items_catalog = catalog if catalog is not None else load_catalog()
        retrieval = retrieve(profile, items_catalog, stage_observer=external)
    except CatalogDataError as exc:
        return fail(
            "catalog_error",
            {"step": "retrieval", "type": "catalog", "message": str(exc)},
            profile=profile,
        )
    _add_event(
        trace,
        external,
        {
            "type": "retrieval",
            "status": retrieval.get("status"),
            "reasons": retrieval.get("reasons"),
            "variant_count": len(retrieval.get("items") or []),
            "duration_ms": round((timer() - started_retrieval) * 1000, 3),
        },
    )

    # 5. Второй LLM-вызов: рекомендация по фактам программы.
    context_json = json.dumps(build_recommendation_context(retrieval), ensure_ascii=False, sort_keys=True)
    with _ObservedStage(external, "generate_recommendation") as stage:
        try:
            rec_response, _call2 = _llm_call(
                client,
                trace,
                external,
                timer,
                call_index=2,
                step="recommendation",
                system_prompt=RECOMMENDATION_SYSTEM_PROMPT,
                prompt_version=RECOMMENDATION_PROMPT_VERSION,
                user_text=context_json,
                tariffs=tariffs,
            )
        except LLMTransportError as exc:
            stage.fail("llm_transport_error")
            return fail(
                "llm_transport_error",
                {"step": "recommendation", "type": "transport", "code": exc.code, "message": exc.message},
                profile=profile,
                retrieval=retrieval,
            )
        stage.update(output={"prompt_version": RECOMMENDATION_PROMPT_VERSION})

    selected_variant = None
    variants: list[dict[str, Any]] = []
    with _ObservedStage(external, "validate_result") as stage:
        try:
            recommendation = parse_recommendation_text(rec_response.content)
            validate_recommendation_against_result(recommendation, retrieval)
        except RecommendationError as exc:
            stage.fail("recommendation_error")
            return fail(
                "recommendation_error",
                {"step": "recommendation", "type": "recommendation_validation", "message": str(exc)},
                profile=profile,
                retrieval=retrieval,
            )

        try:
            for item in retrieval.get("items") or []:
                variants.append(build_variant_summary(item, items_catalog))
            if recommendation["outcome"] == "recommendation":
                selected_id = recommendation["selected_variant_id"]
                raw_selected = next(
                    item for item in retrieval.get("items") or [] if item.get("variant_id") == selected_id
                )
                selected_variant = build_offer(raw_selected, profile, items_catalog)
        except OfferError as exc:
            stage.fail("offer_error")
            return fail(
                "offer_error",
                {"step": "offer", "type": "offer", "message": str(exc)},
                profile=profile,
                retrieval=retrieval,
            )
        stage.update(
            output={
                "outcome": recommendation["outcome"],
                "selected_variant_id": recommendation.get("selected_variant_id"),
                "variant_count": len(variants),
            }
        )

    _add_event(trace, external, {"type": "recommendation_validated", "outcome": recommendation["outcome"]})
    total_duration = round((timer() - started_all) * 1000, 3)
    _add_event(
        trace,
        external,
        {"type": "pipeline_finished", "status": retrieval["status"], "duration_ms": total_duration},
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "pipeline_version": SCHEMA_VERSION,
        "pipeline_status": "ok",
        "status": retrieval["status"],
        "profile": profile,
        "retrieval": retrieval,
        "recommendation": recommendation,
        "selected_variant_id": recommendation["selected_variant_id"],
        "selected_variant": selected_variant,
        "variants": variants,
        "errors": [],
        "duration_ms": total_duration,
        "llm": _llm_summary(list(trace.calls), total_duration, tariffs=tariffs),
        "trace": list(trace.events),
    }
