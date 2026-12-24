"""CLI-представление результата полного пайплайна checkpoint-3.1."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .runner import run_pipeline

OUTCOME_TITLES = {
    "ok": "Подходящие варианты найдены",
    "needs_clarification": "Требуется уточнение",
    "no_match": "Подходящего варианта нет",
}


def _money(value: Any) -> str:
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}".replace(",", " ") + " ₽"
    return "—"


def format_cli_result(result: dict[str, Any]) -> str:
    lines: list[str] = []
    if result.get("pipeline_status") != "ok":
        lines.append(f"Ошибка пайплайна: {result.get('pipeline_status')}")
        for error in result.get("errors") or []:
            lines.append(f"- шаг {error.get('step')}: {error.get('message')}")
        lines.append("")
        lines.append("LLM-вызовы: " + str(len((result.get("llm") or {}).get("calls") or [])))
        return "\n".join(lines)

    status = result["status"]
    lines.append(OUTCOME_TITLES.get(status, status))
    lines.append(f"Статус подбора: {status}")
    rec = result.get("recommendation") or {}
    lines.append("")
    lines.append("Рекомендация:")
    lines.append(rec.get("summary", ""))
    if rec.get("clarifying_question"):
        lines.append(f"Уточняющий вопрос: {rec['clarifying_question']}")
    if rec.get("no_match_explanation"):
        lines.append(f"Почему нет варианта: {rec['no_match_explanation']}")
    if rec.get("limitations"):
        lines.append("Ограничения:")
        for item in rec["limitations"]:
            lines.append(f"- {item}")
    if rec.get("warnings"):
        lines.append("Предупреждения:")
        for item in rec["warnings"]:
            lines.append(f"- {item}")

    selected = result.get("selected_variant")
    if isinstance(selected, dict):
        lines.append("")
        lines.append(f"Выбранный вариант: {selected.get('variant_id')}")
        lines.append("")
        lines.append("| Компонент | Модель | Цена | Примечание |")
        lines.append("|---|---|---|---|")
        for row in selected.get("components") or []:
            lines.append(
                f"| {row['label']} | {row['name']} | {_money(row['price_rub'])} | {row['note']} |"
            )
        totals = selected.get("totals") or {}
        lines.append("")
        lines.append(f"Стоимость комплектующих: {_money(totals.get('total_rub'))}")
        lines.append(f"Бюджет: {_money(totals.get('budget_rub'))}")
        lines.append(f"Учебный резерв: {_money(totals.get('reserve_rub'))}")
        lines.append(f"Доступный лимит: {_money(totals.get('limit_rub'))}")
        lines.append(f"Остаток бюджета: {_money(totals.get('remaining_rub'))}")
        compat = selected.get("compatibility") or {}
        lines.append(f"Совместимость (в рамках известных правил): {compat.get('status')}")
        lines.append(
            "Полная проверка системного блока: " + ("да" if (result.get("retrieval") or {}).get("full_system_checked") else "нет")
        )
    elif status == "ok" and result.get("variants"):
        lines.append("")
        lines.append("Рассчитанные варианты:")
        for variant in result["variants"]:
            lines.append(
                f"- {variant['variant_id']}: CPU {variant['cpu_id']}, GPU {variant['gpu_id']}, "
                f"плата {variant['motherboard_id']}, итого {_money(variant['total_rub'])}"
            )
    usage = (result.get("llm") or {}).get("total_usage")
    if usage:
        lines.append("")
        lines.append("Usage: " + json.dumps(usage, ensure_ascii=False, sort_keys=True))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Полный пайплайн подбора ПК checkpoint-3.1.")
    parser.add_argument("request", nargs="+", help="Текст запроса клиента.")
    parser.add_argument("--json", action="store_true", help="Вывести полный JSON результата.")
    args = parser.parse_args(argv)
    text = " ".join(args.request).strip()
    try:
        from src.catalog.llm_client import ConfigError, LLMTransportError, load_client_from_env
    except Exception:  # pragma: no cover - защита от поломки импорта
        print("Не удалось загрузить LLM-клиент.", file=sys.stderr)
        return 2
    try:
        client = load_client_from_env()
    except ConfigError as exc:
        print(f"Ошибка конфигурации: {exc}", file=sys.stderr)
        return 2
    result = run_pipeline(text, client)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    elif result.get("pipeline_status") == "ok":
        print(format_cli_result(result))
    else:
        print(format_cli_result(result), file=sys.stderr)
    return 0 if result.get("pipeline_status") == "ok" else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
