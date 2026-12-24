"""Единый вход полного пайплайна checkpoint-3.1.

Шаги: запрос -> 1-й LLM-вызов (профиль) -> валидация -> поиск по каталогу ->
проверка совместимости -> расчёт стоимости -> контекст -> 2-й LLM-вызов
(рекомендация) -> программная валидация -> таблица и итоги.

Точки расширения для будущего этапа 3.2: подмена модели через client,
инъекция timer, сбор llm_calls/usage/trace через tracer. Никаких сетевых
вызовов, Langfuse или benchmark внутри этого модуля нет.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Callable

from src.catalog import CatalogDataError, LLMTransportError, load_catalog

from .config import PROFILE_VERSION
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

SCHEMA_VERSION = "checkpoint-3.1"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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

    В этапе 3.2 объект можно заменить/обернуть адаптером Langfuse: события
    содержат шаг, версии промптов, хеши, usage, модели и длительности,
    но не содержат ключей, заголовков и полного текста запросов.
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
        external.add_event(event)


def _add_call(internal: PipelineTrace, external: Any, call: dict[str, Any]) -> None:
    internal.add_call(call)
    if external is not None and external is not internal and hasattr(external, "add_call"):
        external.add_call(call)


def _sum_usage(calls: list[dict[str, Any]]) -> dict[str, Any] | None:
    totals: dict[str, Any] = {}
    for call in calls:
        usage = call.get("usage")
        if not isinstance(usage, dict):
            continue
        for key, value in usage.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                totals[key] = totals.get(key, 0) + value
    return totals or None


def _llm_call(
    client: Any,
    internal: PipelineTrace,
    external: Any,
    timer: Callable[[], float],
    *,
    step: str,
    system_prompt: str,
    prompt_version: str,
    user_text: str,
) -> tuple[Any, dict[str, Any]]:
    started = timer()
    record: dict[str, Any] = {
        "step": step,
        "prompt_version": prompt_version,
        "prompt_sha256": _sha256(system_prompt),
        "model_requested": None,
        "model_returned": None,
        "usage": None,
        "duration_ms": None,
        "status": "ok",
    }
    try:
        response = client.complete(system_prompt, user_text)
    except LLMTransportError as exc:
        record.update(
            {
                "duration_ms": round((timer() - started) * 1000, 3),
                "status": "error",
                "error_type": "transport",
                "error_code": exc.code,
            }
        )
        _add_call(internal, external, record)
        raise
    record.update(
        {
            "model_requested": getattr(response, "model_requested", None),
            "model_returned": getattr(response, "model_returned", None),
            "usage": getattr(response, "usage", None),
            "duration_ms": round((timer() - started) * 1000, 3),
        }
    )
    _add_call(internal, external, record)
    return response, record


def _error_result(
    pipeline_status: str,
    error: dict[str, Any],
    *,
    calls: list[dict[str, Any]],
    events: list[dict[str, Any]],
    total_duration_ms: float,
    profile: dict[str, Any] | None = None,
    retrieval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "pipeline_status": pipeline_status,
        "status": "error",
        "profile": profile,
        "retrieval": retrieval,
        "recommendation": None,
        "selected_variant_id": None,
        "selected_variant": None,
        "variants": [],
        "errors": [error],
        "llm": {
            "calls": calls,
            "total_usage": _sum_usage(calls),
            "duration_ms": round(total_duration_ms, 3),
        },
        "trace": events,
    }


def run_pipeline(
    text: str,
    client: Any,
    catalog: list[dict[str, Any]] | None = None,
    *,
    tracer: Any | None = None,
    timer: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Полный пайплайн с подменяемым клиентом и наблюдаемостью для 3.2."""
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
        )

    # 1. Первый LLM-вызов: извлечение профиля.
    try:
        response, _call = _llm_call(
            client,
            trace,
            external,
            timer,
            step="profile_extraction",
            system_prompt=PROFILE_SYSTEM_PROMPT,
            prompt_version=PROFILE_PROMPT_VERSION,
            user_text=text,
        )
    except LLMTransportError as exc:
        return fail(
            "llm_transport_error",
            {"step": "profile_extraction", "type": "transport", "code": exc.code, "message": exc.message},
        )

    try:
        profile = parse_response_text(response.content)
    except ExtractionError as exc:
        return fail(
            "profile_extraction_error",
            {"step": "profile_extraction", "type": "profile_validation", "message": str(exc)},
        )
    _add_event(trace, external, {"type": "profile_validated", "profile_version": PROFILE_VERSION})

    # 2-4. Поиск, совместимость, стоимость, контекст.
    started_retrieval = timer()
    try:
        items_catalog = catalog if catalog is not None else load_catalog()
        retrieval = retrieve(profile, items_catalog)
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
    try:
        rec_response, _call2 = _llm_call(
            client,
            trace,
            external,
            timer,
            step="recommendation",
            system_prompt=RECOMMENDATION_SYSTEM_PROMPT,
            prompt_version=RECOMMENDATION_PROMPT_VERSION,
            user_text=context_json,
        )
    except LLMTransportError as exc:
        return fail(
            "llm_transport_error",
            {"step": "recommendation", "type": "transport", "code": exc.code, "message": exc.message},
            profile=profile,
            retrieval=retrieval,
        )

    try:
        recommendation = parse_recommendation_text(rec_response.content)
        validate_recommendation_against_result(recommendation, retrieval)
    except RecommendationError as exc:
        return fail(
            "recommendation_error",
            {"step": "recommendation", "type": "recommendation_validation", "message": str(exc)},
            profile=profile,
            retrieval=retrieval,
        )

    selected_variant = None
    variants: list[dict[str, Any]] = []
    try:
        for item in retrieval.get("items") or []:
            variants.append(build_variant_summary(item, items_catalog))
        if recommendation["outcome"] == "recommendation":
            selected_id = recommendation["selected_variant_id"]
            raw_selected = next(item for item in retrieval.get("items") or [] if item.get("variant_id") == selected_id)
            selected_variant = build_offer(raw_selected, profile, items_catalog)
    except OfferError as exc:
        return fail(
            "offer_error",
            {"step": "offer", "type": "offer", "message": str(exc)},
            profile=profile,
            retrieval=retrieval,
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
        "pipeline_status": "ok",
        "status": retrieval["status"],
        "profile": profile,
        "retrieval": retrieval,
        "recommendation": recommendation,
        "selected_variant_id": recommendation["selected_variant_id"],
        "selected_variant": selected_variant,
        "variants": variants,
        "errors": [],
        "llm": {
            "calls": list(trace.calls),
            "total_usage": _sum_usage(list(trace.calls)),
            "duration_ms": total_duration,
        },
        "trace": list(trace.events),
    }
