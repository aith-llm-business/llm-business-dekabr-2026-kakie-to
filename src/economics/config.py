"""Загрузка версионированных конфигураций экономики и тарифов."""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]


class EconomicsError(Exception):
    """Ошибка конфигурации или расчёта экономики без секретов."""


def load_json(path: str | Path) -> Any:
    file_path = Path(path)
    try:
        raw = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EconomicsError(f"Не удалось прочитать файл {file_path.name}.") from exc
    try:
        return json.loads(raw)
    except Exception as exc:
        raise EconomicsError(f"Файл {file_path.name} содержит невалидный JSON.") from exc


def decimal_value(value: Any, field: str = "value", *, allow_negative: bool = False) -> Decimal:
    """Преобразует значение в конечный Decimal, не подменяя отсутствие нулём."""
    if value is None or isinstance(value, bool):
        raise EconomicsError(f"Поле {field} должно быть числом.")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise EconomicsError(f"Поле {field} должно быть числом.") from exc
    if not result.is_finite():
        raise EconomicsError(f"Поле {field} должно быть конечным числом.")
    if not allow_negative and result < 0:
        raise EconomicsError(f"Поле {field} не может быть отрицательным.")
    return result


def load_economics_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else ROOT / "data" / "economics_config_v1.json"
    data = load_json(config_path)
    if not isinstance(data, dict):
        raise EconomicsError("Конфигурация экономики должна быть JSON-объектом.")
    for required in ("experiment", "pricing", "business", "server", "tariffs_file"):
        if required not in data:
            raise EconomicsError(f"В конфигурации экономики отсутствует раздел {required}.")
    return data


def load_economics_tariffs(path: str | Path | None = None) -> dict[str, Any]:
    tariff_path = Path(path) if path is not None else ROOT / "data" / "tariffs_economics_v1.json"
    data = load_json(tariff_path)
    if not isinstance(data, dict):
        raise EconomicsError("Конфигурация тарифов должна быть JSON-объектом.")
    if data.get("currency") != "USD":
        raise EconomicsError("Экономический расчёт поддерживает валюту USD.")
    unit = data.get("unit_tokens")
    if not isinstance(unit, int) or isinstance(unit, bool) or unit <= 0:
        raise EconomicsError("Поле unit_tokens в тарифах должно быть положительным целым.")
    models = data.get("models")
    if not isinstance(models, Mapping) or not models:
        raise EconomicsError("В тарифах отсутствует раздел models.")
    allowed_modes = {
        "gateway_actual",
        "openai_standard_short_context_30m_cache",
        "anthropic_base_no_cache_discount",
    }
    for model, rates in models.items():
        if not isinstance(rates, Mapping):
            raise EconomicsError(f"Тариф модели {model} должен быть объектом.")
        mode = rates.get("billing_mode")
        if mode not in allowed_modes:
            raise EconomicsError(f"Неизвестный режим тарификации модели {model}: {mode!r}.")
    return data
