"""Строгая валидация структурированной рекомендации второго LLM-вызова."""

from __future__ import annotations

import json
import re
from typing import Any

from .prompts import RECOMMENDATION_SYSTEM_PROMPT

RECOMMENDATION_FIELDS = (
    "outcome",
    "selected_variant_id",
    "summary",
    "limitations",
    "warnings",
    "clarifying_question",
    "no_match_explanation",
)
RECOMMENDATION_OUTCOMES = ("recommendation", "clarification", "no_match")
STATUS_TO_OUTCOME = {
    "ok": "recommendation",
    "needs_clarification": "clarification",
    "no_match": "no_match",
}
MAX_RECOMMENDATION_CHARS = 20000
MAX_SUMMARY_CHARS = 4000
MAX_LIST_ITEMS = 10
MAX_LIST_ITEM_CHARS = 500
_ID_PATTERN = re.compile(r"\b(?:cpu|gpu|mb)_[a-z0-9_]+\b")


class RecommendationError(Exception):
    """Ответ модели на втором шаге не прошёл разбор или проверку."""


def _nonempty_string(value: Any, field: str, max_len: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RecommendationError(f"Поле {field}: ожидается непустая строка.")
    cleaned = value.strip()
    if len(cleaned) > max_len:
        raise RecommendationError(f"Поле {field}: превышена допустимая длина.")
    return cleaned


def _optional_string(value: Any, field: str, max_len: int) -> str | None:
    if value is None:
        return None
    return _nonempty_string(value, field, max_len)


def _string_list(value: Any, field: str) -> list[str]:
    if not isinstance(value, list):
        raise RecommendationError(f"Поле {field}: ожидается массив строк.")
    if len(value) > MAX_LIST_ITEMS:
        raise RecommendationError(f"Поле {field}: превышен лимит элементов.")
    return [_nonempty_string(item, f"{field}[{index}]", MAX_LIST_ITEM_CHARS) for index, item in enumerate(value)]


def _strip_json_fence(text: str) -> str:
    text = text.strip()
    if not text.startswith("```"):
        return text
    match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", text, re.DOTALL | re.IGNORECASE)
    if not match:
        raise RecommendationError("Некорректная Markdown-обёртка ответа рекомендации.")
    return match.group(1).strip()


def parse_recommendation_text(response_text: str) -> dict[str, Any]:
    if not isinstance(response_text, str):
        raise RecommendationError("Ответ рекомендации не является строкой.")
    if len(response_text) > MAX_RECOMMENDATION_CHARS:
        raise RecommendationError("Ответ рекомендации превышает допустимую длину.")
    text = _strip_json_fence(response_text)
    if not text:
        raise RecommendationError("Пустой ответ рекомендации.")
    try:
        data = json.loads(text)
    except Exception:
        raise RecommendationError("Ответ рекомендации не является валидным JSON.")
    if not isinstance(data, dict):
        raise RecommendationError("Рекомендация должна быть JSON-объектом.")
    keys = set(data.keys())
    expected = set(RECOMMENDATION_FIELDS)
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        detail = []
        if missing:
            detail.append("нет ключей: " + ", ".join(missing))
        if extra:
            detail.append("лишние ключи: " + ", ".join(extra))
        raise RecommendationError("Набор ключей рекомендации не соответствует схеме (" + "; ".join(detail) + ").")

    outcome = data["outcome"]
    if not isinstance(outcome, str) or outcome not in RECOMMENDATION_OUTCOMES:
        raise RecommendationError("Поле outcome: недопустимое значение.")
    selected = data["selected_variant_id"]
    if selected is not None and (not isinstance(selected, str) or not selected.strip()):
        raise RecommendationError("Поле selected_variant_id: ожидается строка или null.")
    if isinstance(selected, str):
        selected = selected.strip()
    summary = _nonempty_string(data["summary"], "summary", MAX_SUMMARY_CHARS)
    limitations = _string_list(data["limitations"], "limitations")
    warnings = _string_list(data["warnings"], "warnings")
    clarifying = _optional_string(data["clarifying_question"], "clarifying_question", MAX_SUMMARY_CHARS)
    no_match_explanation = _optional_string(data["no_match_explanation"], "no_match_explanation", MAX_SUMMARY_CHARS)

    if outcome == "recommendation":
        if selected is None:
            raise RecommendationError("При outcome recommendation нужен selected_variant_id.")
        if clarifying is not None or no_match_explanation is not None:
            raise RecommendationError(
                "При outcome recommendation поля clarifying_question и no_match_explanation должны быть null."
            )
    elif outcome == "clarification":
        if selected is not None:
            raise RecommendationError("При outcome clarification selected_variant_id должен быть null.")
        if clarifying is None:
            raise RecommendationError("При outcome clarification нужен clarifying_question.")
        if no_match_explanation is not None:
            raise RecommendationError("При outcome clarification no_match_explanation должен быть null.")
    else:
        if selected is not None:
            raise RecommendationError("При outcome no_match selected_variant_id должен быть null.")
        if no_match_explanation is None:
            raise RecommendationError("При outcome no_match нужен no_match_explanation.")
        if clarifying is not None:
            raise RecommendationError("При outcome no_match clarifying_question должен быть null.")

    return {
        "outcome": outcome,
        "selected_variant_id": selected,
        "summary": summary,
        "limitations": limitations,
        "warnings": warnings,
        "clarifying_question": clarifying,
        "no_match_explanation": no_match_explanation,
    }


def _variant_component_ids(variant: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for field in ("cpu", "gpu", "motherboard"):
        card = variant.get(field)
        if isinstance(card, dict) and isinstance(card.get("id"), str):
            ids.add(card["id"])
    return ids


def _check_unknown_ids(texts: list[str], allowed_ids: set[str], field: str) -> None:
    for text in texts:
        for token in _ID_PATTERN.findall(text):
            if token not in allowed_ids:
                raise RecommendationError(
                    f"Поле {field}: упомянут идентификатор комплектующего вне рассчитанных вариантов ({token})."
                )


def validate_recommendation_against_result(rec: dict[str, Any], retrieval: dict[str, Any]) -> dict[str, Any]:
    """Проверяет, что рекомендация не противоречит программному результату поиска."""
    expected_outcome = STATUS_TO_OUTCOME.get(retrieval.get("status"))
    if expected_outcome is None:
        raise RecommendationError("Недопустимый статус результата поиска для рекомендации.")
    if rec["outcome"] != expected_outcome:
        raise RecommendationError(
            f"outcome={rec['outcome']} не соответствует статусу поиска {retrieval.get('status')}."
        )

    items = retrieval.get("items") or []
    variant_ids = {item.get("variant_id") for item in items if isinstance(item, dict)}
    all_component_ids: set[str] = set()
    for item in items:
        if isinstance(item, dict):
            all_component_ids.update(_variant_component_ids(item))

    if rec["outcome"] == "recommendation":
        if not items:
            raise RecommendationError("Статус ok без вариантов: рекомендация невозможна.")
        selected_id = rec["selected_variant_id"]
        if selected_id not in variant_ids:
            raise RecommendationError(
                f"selected_variant_id={selected_id!r} отсутствует среди рассчитанных вариантов."
            )
        selected = next(item for item in items if item.get("variant_id") == selected_id)
        allowed_ids = _variant_component_ids(selected) | variant_ids
        text_fields = [rec["summary"], *rec["limitations"], *rec["warnings"]]
        _check_unknown_ids(text_fields, allowed_ids, "recommendation")
        compat = selected.get("compatibility") or {}
        combined = " ".join(text_fields).lower()
        if compat.get("status") == "requires_check":
            pending = " ".join(compat.get("pending_issues") or []).lower()
            if "bios" in pending and "bios" not in combined:
                raise RecommendationError(
                    "В рекомендации не отражено требование проверки/обновления BIOS для выбранного варианта."
                )
            if not any(word in combined for word in ("провер", "требует", "дополн", "уточн")):
                raise RecommendationError(
                    "В рекомендации не отражено, что совместимость требует дополнительной проверки."
                )
        if not retrieval.get("full_system_checked"):
            if not any(
                word in combined
                for word in (
                    "частичн",
                    "только процессор",
                    "только связк",
                    "без материнской",
                    "материнская плата не",
                    "плата не входит",
                    "не проверял",
                    "не входит в подбор",
                )
            ):
                raise RecommendationError(
                    "В рекомендации не отражено, что проверка совместимости частичная (без материнской платы)."
                )
    else:
        allowed_ids = set(all_component_ids)
        for value in (retrieval.get("resolved") or {}).values():
            if isinstance(value, str) and (value.startswith("cpu_") or value.startswith("gpu_") or value.startswith("mb_")):
                allowed_ids.add(value)
        text_fields = [
            rec["summary"],
            *( [rec["clarifying_question"]] if rec["clarifying_question"] else [] ),
            *( [rec["no_match_explanation"]] if rec["no_match_explanation"] else [] ),
            *rec["limitations"],
            *rec["warnings"],
        ]
        _check_unknown_ids(text_fields, allowed_ids, "recommendation")
    return rec


def request_recommendation(client: Any, retrieval: dict[str, Any]) -> str:
    """Выполняет второй LLM-вызов через переданный клиент."""
    from .runner import build_recommendation_context  # локальный импорт без циклов

    if client is None or not hasattr(client, "complete"):
        raise TypeError("Нужен клиент с методом complete(system_prompt, user_text).")
    context = build_recommendation_context(retrieval)
    response = client.complete(RECOMMENDATION_SYSTEM_PROMPT, json.dumps(context, ensure_ascii=False, sort_keys=True))
    return response.content
