"""План эксперимента checkpoint-3.2: smoke, полный benchmark и dry-run.

Единица эксперимента — полный запуск пайплайна (два логических LLM-вызова
одной модели). План детерминирован для фиксированного seed: порядок моделей
внутри каждого сценария перемешивается воспроизводимо.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from typing import Any, Iterable

from src.catalog.llm_client import ALLOWED_CHAT_MODELS

SCHEMA_VERSION = "checkpoint-3.2"
SMOKE_SCENARIO_IDS = ("t1", "n10")
DEFAULT_SEED = 42
DEFAULT_REPETITIONS = {"smoke": 1, "full": 3}
PRESETS = ("smoke", "full")
MAX_REPETITIONS = 100
RETRY_POLICY = {
    "max_attempts_per_llm_call": 3,
    "backoff_seconds": [0.5, 1.0],
    "timeout_seconds": 60.0,
    "retryable": ["timeout", "connection_error", "HTTP 408", "HTTP 429", "HTTP 5xx"],
    "not_retried": ["HTTP 401/403/400/404", "redirects", "invalid JSON"],
}


class PlanError(Exception):
    """Некорректные параметры плана эксперимента."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_experiment_id(preset: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{preset}-{stamp}"


def _normalize_models(models: Iterable[str] | None) -> list[str]:
    if models is None:
        selected = list(ALLOWED_CHAT_MODELS)
    else:
        selected = []
        for item in models:
            name = item.strip() if isinstance(item, str) else ""
            if not name:
                continue
            if name not in selected:
                selected.append(name)
    if not selected:
        raise PlanError("Нужно выбрать хотя бы одну модель.")
    unknown = [name for name in selected if name not in ALLOWED_CHAT_MODELS]
    if unknown:
        raise PlanError(
            "Модели вне разрешённого списка: "
            + ", ".join(unknown)
            + ". Разрешены: "
            + ", ".join(ALLOWED_CHAT_MODELS)
            + "."
        )
    # Сохраняем порядок allowlist для предсказуемости; перемешивание — в плане.
    return [name for name in ALLOWED_CHAT_MODELS if name in selected]


def _normalize_scenarios(
    scenarios: list[dict[str, Any]],
    scenario_ids: Iterable[str] | None,
    preset: str,
) -> list[str]:
    available = [str(item["id"]) for item in scenarios]
    if scenario_ids is None:
        if preset == "smoke":
            chosen = list(SMOKE_SCENARIO_IDS)
        else:
            chosen = list(available)
    else:
        chosen = []
        for item in scenario_ids:
            sid = item.strip() if isinstance(item, str) else ""
            if not sid:
                continue
            if sid not in chosen:
                chosen.append(sid)
    if not chosen:
        raise PlanError("Нужно выбрать хотя бы один сценарий.")
    unknown = [sid for sid in chosen if sid not in available]
    if unknown:
        raise PlanError("Неизвестные сценарии: " + ", ".join(unknown) + ".")
    return chosen


def normalize_repetitions(preset: str, repetitions: int | None) -> int:
    value = DEFAULT_REPETITIONS[preset] if repetitions is None else repetitions
    if isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > MAX_REPETITIONS:
        raise PlanError(f"Число повторений должно быть целым числом от 1 до {MAX_REPETITIONS}.")
    return value


def build_plan(
    scenarios: list[dict[str, Any]],
    *,
    preset: str = "full",
    models: Iterable[str] | None = None,
    scenario_ids: Iterable[str] | None = None,
    repetitions: int | None = None,
    seed: int = DEFAULT_SEED,
    experiment_id: str | None = None,
) -> dict[str, Any]:
    """Строит детерминированный план без обращения к сети и без секретов."""
    if preset not in PRESETS:
        raise PlanError("Пресет должен быть smoke или full.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise PlanError("seed должен быть целым числом.")
    selected_models = _normalize_models(models)
    selected_scenarios = _normalize_scenarios(scenarios, scenario_ids, preset)
    reps = normalize_repetitions(preset, repetitions)
    experiment = experiment_id.strip() if isinstance(experiment_id, str) else ""
    if experiment_id is not None and not experiment:
        raise PlanError("experiment_id не должен быть пустым.")
    if not experiment:
        experiment = default_experiment_id(preset)

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    sequence = 0
    for repetition in range(1, reps + 1):
        for scenario_id in selected_scenarios:
            order = list(selected_models)
            rng.shuffle(order)
            for model in order:
                sequence += 1
                items.append(
                    {
                        "sequence": sequence,
                        "run_id": f"{experiment}:{model}:{scenario_id}:r{repetition}",
                        "model": model,
                        "scenario_id": scenario_id,
                        "repetition": repetition,
                    }
                )
    config = {
        "preset": preset,
        "models": selected_models,
        "scenario_ids": selected_scenarios,
        "repetitions": reps,
        "seed": seed,
        "retry_policy": RETRY_POLICY,
    }
    plan = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": experiment,
        "preset": preset,
        "models": selected_models,
        "scenario_ids": selected_scenarios,
        "repetitions": reps,
        "seed": seed,
        "runs_count": len(items),
        "logical_llm_calls_max": len(items) * 2,
        "http_attempts_max_without_retries": len(items) * 2,
        "items": items,
        "config": config,
        "config_fingerprint": config_fingerprint(config),
    }
    return plan


def config_fingerprint(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def format_plan(plan: dict[str, Any]) -> str:
    lines = [
        f"Эксперимент: {plan['experiment_id']}",
        f"Пресет: {plan['preset']}",
        f"Модели ({len(plan['models'])}): {', '.join(plan['models'])}",
        f"Сценарии ({len(plan['scenario_ids'])}): {', '.join(plan['scenario_ids'])}",
        f"Повторений: {plan['repetitions']}",
        f"Seed: {plan['seed']}",
        f"Запусков: {plan['runs_count']}",
        f"Логических LLM-вызовов (максимум): {plan['logical_llm_calls_max']}",
        f"HTTP-попыток без повторов (максимум): {plan['http_attempts_max_without_retries']}",
        "Порядок запусков (первые 20):",
    ]
    for item in plan["items"][:20]:
        lines.append(
            f"  {item['sequence']:>3}. {item['model']} | {item['scenario_id']} | повтор {item['repetition']}"
        )
    if len(plan["items"]) > 20:
        lines.append(f"  ... ещё {len(plan['items']) - 20}")
    return "\n".join(lines)
