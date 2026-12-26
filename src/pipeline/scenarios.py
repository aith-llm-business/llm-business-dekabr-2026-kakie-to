"""Загрузка и строгая валидация сценариев checkpoint-3.1 (30 кейсов)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .criteria import CRITERIA_NAMES, CRITERIA_VALUES, NOT_APPLICABLE, PASS
from .profile import ExtractionError, validate_profile

SCENARIOS_V2_REL = Path("data/scenarios_v2.json")
GROUPS = ("typical", "complex", "boundary", "ambiguous")
SOURCES = ("checkpoint-2", "checkpoint-3")
STATUSES = ("ok", "no_match", "needs_clarification")
SCENARIO_KEYS = (
    "id",
    "group",
    "source",
    "text",
    "expected_profile",
    "expected_outcome",
    "expected_criteria",
    "hard_requirements",
    "justification",
)
OUTCOME_KEYS = ("status", "reasons", "selected")
SELECTED_KEYS = ("variant_id", "mode", "cpu_id", "gpu_id", "motherboard_id", "compatibility_status")
HARD_REQUIREMENT_KEYS = (
    "scenario",
    "graphics_mode",
    "budget_scope",
    "budget_system_rub",
    "budget_bundle_rub",
    "budget_components_rub",
    "cpu_brand_required",
    "gpu_brand_required",
    "min_vram_gb",
    "socket_required",
    "cpu_model",
    "motherboard_model",
    "existing_motherboard",
    "existing_memory_type",
    "need_new_motherboard",
    "ambiguities",
    "status",
    "outcome",
    "reasons",
    "mode",
    "required_warnings",
)


class ScenarioDataError(Exception):
    """Ошибка структуры или содержания набора сценариев."""


def validate_scenarios_v2(scenarios: Any, catalog: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(scenarios, list) or not scenarios:
        raise ScenarioDataError("Набор сценариев должен быть непустым массивом.")
    if len(scenarios) != 30:
        raise ScenarioDataError("Набор сценариев checkpoint-3.1 должен содержать ровно 30 кейсов.")
    catalog_by_id = {item["id"]: item for item in catalog}
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    for index, item in enumerate(scenarios):
        if not isinstance(item, dict) or set(item.keys()) != set(SCENARIO_KEYS):
            raise ScenarioDataError(f"Сценарий #{index + 1}: набор полей не соответствует схеме.")
        sid = item["id"]
        if not isinstance(sid, str) or not sid or sid in seen_ids:
            raise ScenarioDataError(f"Сценарий #{index + 1}: пустой или повторяющийся id.")
        seen_ids.add(sid)
        if item["group"] not in GROUPS:
            raise ScenarioDataError(f"Сценарий {sid}: неизвестная группа.")
        if item["source"] not in SOURCES:
            raise ScenarioDataError(f"Сценарий {sid}: неизвестный источник.")
        text = item["text"]
        if not isinstance(text, str) or not text.strip():
            raise ScenarioDataError(f"Сценарий {sid}: пустой текст.")
        if text in seen_texts:
            raise ScenarioDataError(f"Сценарий {sid}: повторяющийся текст запроса.")
        seen_texts.add(text)
        profile = item["expected_profile"]
        try:
            validated = validate_profile(profile)
        except ExtractionError as exc:
            raise ScenarioDataError(f"Сценарий {sid}: невалидный expected_profile: {exc}")
        if validated != profile:
            raise ScenarioDataError(f"Сценарий {sid}: expected_profile должен быть канонизирован (сортировка кодов).")

        outcome = item["expected_outcome"]
        if not isinstance(outcome, dict) or set(outcome.keys()) != set(OUTCOME_KEYS):
            raise ScenarioDataError(f"Сценарий {sid}: некорректная структура expected_outcome.")
        status = outcome["status"]
        if status not in STATUSES:
            raise ScenarioDataError(f"Сценарий {sid}: недопустимый expected status.")
        reasons = outcome["reasons"]
        if not isinstance(reasons, list) or not all(isinstance(code, str) and code for code in reasons):
            raise ScenarioDataError(f"Сценарий {sid}: expected reasons должны быть массивом строк.")
        if len(set(reasons)) != len(reasons):
            raise ScenarioDataError(f"Сценарий {sid}: повторяющиеся коды причин.")
        selected = outcome["selected"]
        if status == "ok":
            if not reasons:
                # Причины для ok допустимы только как пустой список; для единообразия — пусто.
                pass
            else:
                raise ScenarioDataError(f"Сценарий {sid}: для ok список причин должен быть пустым.")
            if not isinstance(selected, dict) or set(selected.keys()) != set(SELECTED_KEYS):
                raise ScenarioDataError(f"Сценарий {sid}: для ok нужен корректный selected.")
            cpu = catalog_by_id.get(selected["cpu_id"])
            if not cpu or cpu.get("category") != "cpu":
                raise ScenarioDataError(f"Сценарий {sid}: неизвестный CPU в selected.")
            if selected["gpu_id"] is not None:
                gpu = catalog_by_id.get(selected["gpu_id"])
                if not gpu or gpu.get("category") != "gpu":
                    raise ScenarioDataError(f"Сценарий {sid}: неизвестный GPU в selected.")
            if selected["motherboard_id"] is not None:
                board = catalog_by_id.get(selected["motherboard_id"])
                if not board or board.get("category") != "motherboard":
                    raise ScenarioDataError(f"Сценарий {sid}: неизвестная плата в selected.")
            if selected["mode"] not in ("igpu", "discrete"):
                raise ScenarioDataError(f"Сценарий {sid}: недопустимый mode в selected.")
            if selected["mode"] == "igpu" and selected["gpu_id"] is not None:
                raise ScenarioDataError(f"Сценарий {sid}: в режиме igpu не должно быть GPU.")
            if selected["mode"] == "discrete" and selected["gpu_id"] is None:
                raise ScenarioDataError(f"Сценарий {sid}: в режиме discrete нужен GPU.")
            if selected["compatibility_status"] not in ("compatible", "requires_check"):
                raise ScenarioDataError(f"Сценарий {sid}: недопустимый статус совместимости в selected.")
        else:
            if selected is not None:
                raise ScenarioDataError(f"Сценарий {sid}: для не-ok selected должен быть null.")
            if not reasons:
                raise ScenarioDataError(f"Сценарий {sid}: для не-ok нужны причины.")

        hard = item["hard_requirements"]
        if not isinstance(hard, dict) or set(hard.keys()) != set(HARD_REQUIREMENT_KEYS):
            raise ScenarioDataError(f"Сценарий {sid}: некорректная структура hard_requirements.")
        if hard["status"] != status or hard["outcome"] != {"ok": "recommendation", "needs_clarification": "clarification", "no_match": "no_match"}[status]:
            raise ScenarioDataError(f"Сценарий {sid}: hard_requirements не согласованы с expected_outcome.")
        if sorted(hard["reasons"]) != sorted(reasons):
            raise ScenarioDataError(f"Сценарий {sid}: причины в hard_requirements не согласованы с expected_outcome.")
        if not isinstance(hard["ambiguities"], list) or not isinstance(hard["required_warnings"], list):
            raise ScenarioDataError(f"Сценарий {sid}: ambiguities/required_warnings должны быть массивами.")
        for field in (
            "scenario",
            "graphics_mode",
            "budget_scope",
            "budget_system_rub",
            "budget_bundle_rub",
            "budget_components_rub",
            "cpu_brand_required",
            "gpu_brand_required",
            "min_vram_gb",
            "socket_required",
            "cpu_model",
            "motherboard_model",
            "existing_motherboard",
            "existing_memory_type",
            "need_new_motherboard",
        ):
            if hard[field] != item["expected_profile"].get(field):
                raise ScenarioDataError(
                    f"Сценарий {sid}: hard_requirements.{field} не согласованы с expected_profile."
                )
        if status == "ok":
            if hard["mode"] not in ("igpu", "discrete"):
                raise ScenarioDataError(f"Сценарий {sid}: для ok в hard_requirements нужен mode.")
        elif hard["mode"] is not None:
            raise ScenarioDataError(f"Сценарий {sid}: для не-ok mode в hard_requirements должен быть null.")

        criteria = item["expected_criteria"]
        if not isinstance(criteria, dict) or set(criteria.keys()) != set(CRITERIA_NAMES):
            raise ScenarioDataError(f"Сценарий {sid}: некорректный набор expected_criteria.")
        for name, value in criteria.items():
            if value not in CRITERIA_VALUES:
                raise ScenarioDataError(f"Сценарий {sid}: недопустимое значение критерия {name}.")
        if (
            criteria["task_solved"] != PASS
            or criteria["response_valid"] != PASS
            or criteria["critical_requirements_valid"] != PASS
        ):
            raise ScenarioDataError(
                f"Сценарий {sid}: базовый сценарий должен быть успешным "
                "(task_solved/response_valid/critical_requirements_valid=pass)."
            )
        if status == "ok":
            if any(criteria[name] != PASS for name in CRITERIA_NAMES):
                raise ScenarioDataError(f"Сценарий {sid}: для ok все критерии должны быть pass.")
        else:
            for name in ("budget_valid", "compatibility_valid", "catalog_valid"):
                if criteria[name] != NOT_APPLICABLE:
                    raise ScenarioDataError(
                        f"Сценарий {sid}: для не-ok критерий {name} должен быть not_applicable."
                    )
        if not isinstance(item["justification"], str) or not item["justification"].strip():
            raise ScenarioDataError(f"Сценарий {sid}: отсутствует обоснование.")
    return scenarios


def load_scenarios_v2(root: Path, catalog: list[dict[str, Any]]) -> list[dict[str, Any]]:
    path = root / SCENARIOS_V2_REL
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        raise ScenarioDataError("Не удалось прочитать data/scenarios_v2.json.")
    try:
        data = json.loads(raw)
    except Exception:
        raise ScenarioDataError("data/scenarios_v2.json содержит невалидный JSON.")
    return validate_scenarios_v2(data, catalog)
