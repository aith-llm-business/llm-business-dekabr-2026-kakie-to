"""Структурированный профиль v2: разбор и строгая валидация ответа LLM."""

from __future__ import annotations

import json
import re
from typing import Any

from .config import MAX_BUDGET_RUB, MAX_MODEL_NAME_CHARS

PROFILE_FIELDS = (
    "scenario",
    "graphics_mode",
    "budget_scope",
    "budget_system_rub",
    "budget_bundle_rub",
    "budget_components_rub",
    "cpu_brand_required",
    "cpu_brand_preferred",
    "gpu_brand_required",
    "gpu_brand_preferred",
    "min_vram_gb",
    "socket_required",
    "cpu_model",
    "motherboard_model",
    "existing_motherboard",
    "existing_memory_type",
    "need_new_motherboard",
    "ambiguities",
    "warnings",
)

SCENARIOS = ("office", "gaming")
GRAPHICS_MODES = ("igpu", "discrete")
BUDGET_SCOPES = ("system", "cpu_gpu", "cpu_gpu_mb")
CPU_BRANDS = ("AMD", "Intel")
GPU_BRANDS = ("AMD", "NVIDIA")
SOCKETS = ("AM4", "AM5", "LGA1700")
MEMORY_TYPES = ("DDR4", "DDR5")

MODEL_AMBIGUITY_CODES = (
    "ambiguous_brand",
    "conflicting_budget",
    "conflicting_graphics_mode",
    "conflicting_brand",
    "ambiguous_graphics_mode",
    "conflicting_motherboard",
    "conflicting_memory_type",
)
MODEL_WARNING_CODES = (
    "silence_not_checked",
    "rgb_not_checked",
    "fps_not_estimated",
    "resolution_not_checked",
    "upgrade_not_checked",
    "other_requirements_not_checked",
)

MAX_RESPONSE_CHARS = 20000
MAX_VRAM_GB = 256


class ExtractionError(Exception):
    """Ответ модели не прошёл разбор или валидацию профиля v2."""


_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_enum(value: Any, allowed: tuple[str, ...], field: str):
    if value is None:
        return None
    if not isinstance(value, str) or value not in allowed:
        raise ExtractionError(f"Поле {field}: недопустимое значение.")
    return value


def _validate_code_list(value: Any, allowed: tuple[str, ...], field: str) -> list[str]:
    if not isinstance(value, list):
        raise ExtractionError(f"Поле {field}: ожидается массив.")
    if len(value) > 16:
        raise ExtractionError(f"Поле {field}: превышен лимит элементов.")
    result: set[str] = set()
    for item in value:
        if not isinstance(item, str) or item not in allowed:
            raise ExtractionError(f"Поле {field}: недопустимый код.")
        result.add(item)
    return sorted(result)


def _validate_model_name(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ExtractionError(f"Поле {field}: ожидается строка или null.")
    cleaned = value.strip()
    if not cleaned:
        raise ExtractionError(f"Поле {field}: пустая строка недопустима.")
    if len(cleaned) > MAX_MODEL_NAME_CHARS:
        raise ExtractionError(f"Поле {field}: превышена допустимая длина.")
    if any(ch in cleaned for ch in "\r\n\t"):
        raise ExtractionError(f"Поле {field}: управляющие символы недопустимы.")
    return cleaned


def validate_profile(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ExtractionError("Профиль должен быть JSON-объектом.")
    keys = set(data.keys())
    expected = set(PROFILE_FIELDS)
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        detail = []
        if missing:
            detail.append("нет ключей: " + ", ".join(missing))
        if extra:
            detail.append("лишние ключи: " + ", ".join(extra))
        raise ExtractionError("Набор ключей профиля не соответствует схеме (" + "; ".join(detail) + ").")

    scenario = _validate_enum(data["scenario"], SCENARIOS, "scenario")
    graphics_mode = _validate_enum(data["graphics_mode"], GRAPHICS_MODES, "graphics_mode")
    budget_scope = _validate_enum(data["budget_scope"], BUDGET_SCOPES, "budget_scope")

    budgets: dict[str, int | None] = {}
    for field in ("budget_system_rub", "budget_bundle_rub", "budget_components_rub"):
        value = data[field]
        if value is not None:
            if not _is_int(value) or value < 0 or value > MAX_BUDGET_RUB:
                raise ExtractionError(f"Поле {field}: ожидается целое число 0..{MAX_BUDGET_RUB} или null.")
        budgets[field] = value

    cpu_required = _validate_enum(data["cpu_brand_required"], CPU_BRANDS, "cpu_brand_required")
    cpu_preferred = _validate_enum(data["cpu_brand_preferred"], CPU_BRANDS, "cpu_brand_preferred")
    gpu_required = _validate_enum(data["gpu_brand_required"], GPU_BRANDS, "gpu_brand_required")
    gpu_preferred = _validate_enum(data["gpu_brand_preferred"], GPU_BRANDS, "gpu_brand_preferred")
    if cpu_required is not None and cpu_preferred is not None:
        raise ExtractionError("Профиль противоречив: одновременно заданы обязательный и желательный бренд CPU.")
    if gpu_required is not None and gpu_preferred is not None:
        raise ExtractionError("Профиль противоречив: одновременно заданы обязательный и желательный бренд GPU.")

    min_vram = data["min_vram_gb"]
    if min_vram is not None:
        if not _is_int(min_vram) or min_vram < 1 or min_vram > MAX_VRAM_GB:
            raise ExtractionError(f"Поле min_vram_gb: ожидается целое число 1..{MAX_VRAM_GB} или null.")

    socket_required = _validate_enum(data["socket_required"], SOCKETS, "socket_required")
    cpu_model = _validate_model_name(data["cpu_model"], "cpu_model")
    motherboard_model = _validate_model_name(data["motherboard_model"], "motherboard_model")
    existing_motherboard = _validate_model_name(data["existing_motherboard"], "existing_motherboard")
    existing_memory_type = _validate_enum(data["existing_memory_type"], MEMORY_TYPES, "existing_memory_type")

    need_new_motherboard = data["need_new_motherboard"]
    if need_new_motherboard is not None and not isinstance(need_new_motherboard, bool):
        raise ExtractionError("Поле need_new_motherboard: ожидается true/false или null.")

    ambiguities = _validate_code_list(data["ambiguities"], MODEL_AMBIGUITY_CODES, "ambiguities")
    warnings = _validate_code_list(data["warnings"], MODEL_WARNING_CODES, "warnings")

    return {
        "scenario": scenario,
        "graphics_mode": graphics_mode,
        "budget_scope": budget_scope,
        "budget_system_rub": budgets["budget_system_rub"],
        "budget_bundle_rub": budgets["budget_bundle_rub"],
        "budget_components_rub": budgets["budget_components_rub"],
        "cpu_brand_required": cpu_required,
        "cpu_brand_preferred": cpu_preferred,
        "gpu_brand_required": gpu_required,
        "gpu_brand_preferred": gpu_preferred,
        "min_vram_gb": min_vram,
        "socket_required": socket_required,
        "cpu_model": cpu_model,
        "motherboard_model": motherboard_model,
        "existing_motherboard": existing_motherboard,
        "existing_memory_type": existing_memory_type,
        "need_new_motherboard": need_new_motherboard,
        "ambiguities": ambiguities,
        "warnings": warnings,
    }


def parse_response_text(response_text: str) -> dict[str, Any]:
    if not isinstance(response_text, str):
        raise ExtractionError("Ответ модели не является строкой.")
    if len(response_text) > MAX_RESPONSE_CHARS:
        raise ExtractionError("Ответ модели превышает допустимую длину.")
    text = response_text.strip()
    if not text:
        raise ExtractionError("Пустой ответ модели.")
    if text.startswith("```"):
        match = _FENCE_RE.match(text)
        if not match:
            raise ExtractionError("Некорректная Markdown-обёртка ответа модели.")
        text = match.group(1).strip()
    try:
        data = json.loads(text)
    except Exception:
        raise ExtractionError("Ответ модели не является валидным JSON.")
    return validate_profile(data)


def extract_profile(text: str, client: Any) -> dict[str, Any]:
    """Извлекает профиль v2 через переданный клиент (без fallback на моки)."""
    from .prompts import PROFILE_SYSTEM_PROMPT

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Текст запроса должен быть непустой строкой.")
    if client is None or not hasattr(client, "complete"):
        raise TypeError("Нужен клиент с методом complete(system_prompt, user_text).")
    response = client.complete(PROFILE_SYSTEM_PROMPT, text)
    return parse_response_text(response.content)
