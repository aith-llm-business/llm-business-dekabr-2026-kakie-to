"""Файловый поиск по тестовому каталогу по проверенному профилю запроса."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .extract import validate_profile

RESERVE_RUB = 25000
MAX_RESULTS = 3
DEFAULT_CATALOG_PATH = Path(__file__).resolve().parents[2] / "data" / "catalog.json"
IGPU_GAMING_WARNING = "igpu_gaming_not_estimated"

CPU_FIELDS = (
    "id",
    "category",
    "name",
    "vendor",
    "price_rub",
    "core_count",
    "graphics",
    "cpu_class",
    "socket",
    "family",
    "memory_types",
)
GPU_FIELDS = ("id", "category", "name", "vendor", "board_partner", "price_rub", "chipset", "memory_gb", "gpu_class")
MOTHERBOARD_FIELDS = (
    "id",
    "category",
    "name",
    "vendor",
    "price_rub",
    "socket",
    "chipset",
    "memory_type",
    "form_factor",
    "cpu_support",
)
SOCKETS = ("AM4", "AM5", "LGA1700")
MEMORY_TYPES = ("DDR4", "DDR5")
FORM_FACTORS = ("ATX", "Micro-ATX", "Mini-ITX")
CPU_SUPPORT_STATUSES = ("supported", "bios_update_required", "unsupported")
CPU_SUPPORT_FIELDS = ("cpu_id", "status", "min_bios_version", "note")


class CatalogDataError(Exception):
    """Техническая ошибка чтения или структуры каталога."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_cpu_support(item_id: str, cpu_support: Any, socket: str, cpu_by_id: dict[str, dict[str, Any]]) -> None:
    if not isinstance(cpu_support, list) or not cpu_support:
        raise CatalogDataError(f"Каталог: пустой или некорректный cpu_support у {item_id}.")
    seen_cpu: set[str] = set()
    for entry in cpu_support:
        if not isinstance(entry, dict) or set(entry.keys()) != set(CPU_SUPPORT_FIELDS):
            raise CatalogDataError(f"Каталог: некорректная запись cpu_support у {item_id}.")
        cpu_id = entry["cpu_id"]
        if not isinstance(cpu_id, str) or cpu_id not in cpu_by_id:
            raise CatalogDataError(f"Каталог: cpu_support у {item_id} ссылается на неизвестный CPU.")
        if cpu_id in seen_cpu:
            raise CatalogDataError(f"Каталог: повторяющийся CPU в cpu_support у {item_id}.")
        seen_cpu.add(cpu_id)
        if cpu_by_id[cpu_id]["socket"] != socket:
            raise CatalogDataError(f"Каталог: cpu_support у {item_id} содержит CPU с другим сокетом.")
        if entry["status"] not in CPU_SUPPORT_STATUSES:
            raise CatalogDataError(f"Каталог: некорректный статус поддержки CPU у {item_id}.")
        bios = entry["min_bios_version"]
        if bios is not None and (not isinstance(bios, str) or not bios.strip()):
            raise CatalogDataError(f"Каталог: некорректная версия BIOS в cpu_support у {item_id}.")
        if not isinstance(entry["note"], str) or not entry["note"].strip():
            raise CatalogDataError(f"Каталог: отсутствует примечание cpu_support у {item_id}.")


def validate_catalog(items: Any) -> list[dict[str, Any]]:
    if not isinstance(items, list) or not items:
        raise CatalogDataError("Каталог должен быть непустым JSON-массивом.")
    seen: set[str] = set()
    cpu_by_id: dict[str, dict[str, Any]] = {}
    motherboards: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise CatalogDataError(f"Каталог: элемент {index} не является объектом.")
        item_id = item.get("id")
        if not isinstance(item_id, str) or not item_id or item_id in seen:
            raise CatalogDataError(f"Каталог: некорректный или повторяющийся id у элемента {index}.")
        seen.add(item_id)
        if not isinstance(item.get("name"), str) or not item["name"].strip():
            raise CatalogDataError(f"Каталог: отсутствует название у {item_id}.")
        if not _is_int(item.get("price_rub")) or item["price_rub"] <= 0:
            raise CatalogDataError(f"Каталог: некорректная учебная цена у {item_id}.")
        category = item.get("category")
        if category == "cpu":
            if set(item.keys()) != set(CPU_FIELDS):
                raise CatalogDataError(f"Каталог: набор полей CPU не соответствует схеме у {item_id}.")
            if item["vendor"] not in ("AMD", "Intel"):
                raise CatalogDataError(f"Каталог: некорректный производитель CPU у {item_id}.")
            if not _is_int(item["core_count"]) or item["core_count"] <= 0:
                raise CatalogDataError(f"Каталог: некорректное число ядер у {item_id}.")
            graphics = item["graphics"]
            if graphics is not None and (not isinstance(graphics, str) or not graphics.strip()):
                raise CatalogDataError(f"Каталог: некорректное поле graphics у {item_id}.")
            if not _is_int(item["cpu_class"]) or item["cpu_class"] not in (1, 2, 3):
                raise CatalogDataError(f"Каталог: некорректный класс CPU у {item_id}.")
            if item["socket"] not in SOCKETS:
                raise CatalogDataError(f"Каталог: некорректный сокет CPU у {item_id}.")
            if not isinstance(item["family"], str) or not item["family"].strip():
                raise CatalogDataError(f"Каталог: некорректное семейство CPU у {item_id}.")
            memory_types = item["memory_types"]
            if (
                not isinstance(memory_types, list)
                or not memory_types
                or len(set(memory_types)) != len(memory_types)
                or any(mem not in MEMORY_TYPES for mem in memory_types)
            ):
                raise CatalogDataError(f"Каталог: некорректные типы памяти CPU у {item_id}.")
            expected_memory = {
                "AM4": {"DDR4"},
                "AM5": {"DDR5"},
                "LGA1700": {"DDR4", "DDR5"},
            }[item["socket"]]
            if set(memory_types) != expected_memory:
                raise CatalogDataError(f"Каталог: типы памяти CPU не соответствуют сокету у {item_id}.")
            cpu_by_id[item_id] = item
        elif category == "gpu":
            if set(item.keys()) != set(GPU_FIELDS):
                raise CatalogDataError(f"Каталог: набор полей GPU не соответствует схеме у {item_id}.")
            if item["vendor"] not in ("AMD", "NVIDIA"):
                raise CatalogDataError(f"Каталог: некорректный производитель чипа GPU у {item_id}.")
            if not isinstance(item["board_partner"], str) or not item["board_partner"].strip():
                raise CatalogDataError(f"Каталог: не указан сборщик платы GPU у {item_id}.")
            if not isinstance(item["chipset"], str) or not item["chipset"].strip():
                raise CatalogDataError(f"Каталог: не указан чипсет GPU у {item_id}.")
            if not _is_int(item["memory_gb"]) or item["memory_gb"] <= 0:
                raise CatalogDataError(f"Каталог: некорректный объём памяти GPU у {item_id}.")
            if not _is_int(item["gpu_class"]) or item["gpu_class"] not in (1, 2, 3):
                raise CatalogDataError(f"Каталог: некорректный класс GPU у {item_id}.")
        elif category == "motherboard":
            if set(item.keys()) != set(MOTHERBOARD_FIELDS):
                raise CatalogDataError(f"Каталог: набор полей motherboard не соответствует схеме у {item_id}.")
            if not isinstance(item["vendor"], str) or not item["vendor"].strip():
                raise CatalogDataError(f"Каталог: не указан производитель платы у {item_id}.")
            if item["socket"] not in SOCKETS:
                raise CatalogDataError(f"Каталог: некорректный сокет платы у {item_id}.")
            if not isinstance(item["chipset"], str) or not item["chipset"].strip():
                raise CatalogDataError(f"Каталог: не указан чипсет платы у {item_id}.")
            if item["memory_type"] not in MEMORY_TYPES:
                raise CatalogDataError(f"Каталог: некорректный тип памяти платы у {item_id}.")
            if item["socket"] == "AM4" and item["memory_type"] != "DDR4":
                raise CatalogDataError(f"Каталог: плата AM4 должна поддерживать DDR4 у {item_id}.")
            if item["socket"] == "AM5" and item["memory_type"] != "DDR5":
                raise CatalogDataError(f"Каталог: плата AM5 должна поддерживать DDR5 у {item_id}.")
            if item["form_factor"] not in FORM_FACTORS:
                raise CatalogDataError(f"Каталог: некорректный форм-фактор платы у {item_id}.")
            motherboards.append(item)
        else:
            raise CatalogDataError(f"Каталог: неизвестная категория у {item_id}.")
    for board in motherboards:
        _validate_cpu_support(board["id"], board["cpu_support"], board["socket"], cpu_by_id)
    return items


def load_catalog(path: str | Path | None = None) -> list[dict[str, Any]]:
    catalog_path = Path(path) if path is not None else DEFAULT_CATALOG_PATH
    try:
        raw = catalog_path.read_text(encoding="utf-8")
    except OSError:
        raise CatalogDataError("Не удалось прочитать файл каталога data/catalog.json.")
    try:
        data = json.loads(raw)
    except Exception:
        raise CatalogDataError("Файл каталога data/catalog.json содержит невалидный JSON.")
    return validate_catalog(data)


def _result(
    status: str,
    profile: dict[str, Any],
    limit_rub: int | None,
    reasons: list[str],
    warnings: list[str],
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "status": status,
        "profile": profile,
        "limit_rub": limit_rub,
        "reserve_rub": RESERVE_RUB,
        "reasons": reasons,
        "warnings": warnings,
        "items": items,
    }


def _card(item: dict[str, Any]) -> dict[str, Any]:
    return dict(item)


def retrieve(profile: dict[str, Any], catalog: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Возвращает до 3 вариантов вычислительной части ПК.

    Резерв, фильтры, сортировка и все вычисления выполняются здесь, не LLM.
    """
    checked = validate_profile(profile)
    items_catalog = validate_catalog(catalog) if catalog is not None else load_catalog()
    cpus = [item for item in items_catalog if item["category"] == "cpu"]
    gpus = [item for item in items_catalog if item["category"] == "gpu"]

    scenario = checked["scenario"]
    explicit_mode = checked["graphics_mode"]
    if explicit_mode is not None:
        mode: str | None = explicit_mode
    elif scenario == "office":
        mode = "igpu"
    elif scenario == "gaming":
        mode = "discrete"
    else:
        mode = None

    reasons: set[str] = set(checked["ambiguities"])
    warnings: set[str] = set(checked["warnings"])

    if checked["budget_system_rub"] is None and checked["budget_bundle_rub"] is None:
        if "conflicting_budget" not in reasons:
            reasons.add("missing_budget")
    if scenario is None and mode is None:
        if not ({"conflicting_graphics_mode", "ambiguous_graphics_mode"} & reasons):
            reasons.add("missing_scenario_and_mode")
    if checked["min_vram_gb"] is not None and mode == "igpu":
        reasons.add("min_vram_without_discrete")
    if mode == "igpu" and (
        checked["gpu_brand_required"] is not None or checked["gpu_brand_preferred"] is not None
    ):
        reasons.add("gpu_brand_without_discrete")

    limits: list[int] = []
    if checked["budget_system_rub"] is not None:
        limits.append(checked["budget_system_rub"] - RESERVE_RUB)
    if checked["budget_bundle_rub"] is not None:
        limits.append(checked["budget_bundle_rub"])
    limit_rub = min(limits) if limits else None

    if scenario == "gaming" and mode == "igpu":
        warnings.add(IGPU_GAMING_WARNING)

    warnings_sorted = sorted(warnings)
    if reasons:
        return _result("needs_clarification", checked, limit_rub, sorted(reasons), warnings_sorted, [])
    if limit_rub is None:
        # Защитная ветка: причина отсутствующего бюджета уже должна была сработать выше.
        return _result("needs_clarification", checked, None, ["missing_budget"], warnings_sorted, [])
    if limit_rub <= 0:
        return _result("no_match", checked, limit_rub, ["budget_exhausted"], warnings_sorted, [])

    cpu_req = checked["cpu_brand_required"]
    gpu_req = checked["gpu_brand_required"]
    cpu_pref = checked["cpu_brand_preferred"]
    gpu_pref = checked["gpu_brand_preferred"]
    min_vram = checked["min_vram_gb"]

    candidates: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    seen_pairs: set[tuple[str, str | None]] = set()

    if mode == "igpu":
        for cpu in cpus:
            if cpu_req is not None and cpu["vendor"] != cpu_req:
                continue
            graphics = cpu["graphics"]
            if graphics is None or not str(graphics).strip():
                continue
            price = cpu["price_rub"]
            if price > limit_rub:
                continue
            soft = int(cpu_pref is not None and cpu["vendor"] == cpu_pref)
            key = (-soft, price, cpu["id"], "")
            pair_key = (cpu["id"], None)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            candidates.append((key, {"mode": "igpu", "cpu": _card(cpu), "gpu": None, "graphics_chip": graphics, "total_rub": price}))
    else:
        gaming_discrete = scenario == "gaming"
        for cpu in cpus:
            if cpu_req is not None and cpu["vendor"] != cpu_req:
                continue
            for gpu in gpus:
                if gpu_req is not None and gpu["vendor"] != gpu_req:
                    continue
                if min_vram is not None and gpu["memory_gb"] < min_vram:
                    continue
                price = cpu["price_rub"] + gpu["price_rub"]
                if price > limit_rub:
                    continue
                soft = int(cpu_pref is not None and cpu["vendor"] == cpu_pref)
                soft += int(gpu_pref is not None and gpu["vendor"] == gpu_pref)
                if gaming_discrete:
                    key = (
                        -soft,
                        -min(cpu["cpu_class"], gpu["gpu_class"]),
                        -gpu["gpu_class"],
                        price,
                        cpu["id"],
                        gpu["id"],
                    )
                else:
                    key = (-soft, price, cpu["id"], gpu["id"])
                pair_key = (cpu["id"], gpu["id"])
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                candidates.append(
                    (
                        key,
                        {
                            "mode": "discrete",
                            "cpu": _card(cpu),
                            "gpu": _card(gpu),
                            "graphics_chip": gpu["chipset"],
                            "total_rub": price,
                        },
                    )
                )

    if not candidates:
        return _result("no_match", checked, limit_rub, ["no_candidates"], warnings_sorted, [])

    candidates.sort(key=lambda pair: pair[0])
    selected = [item for _key, item in candidates[:MAX_RESULTS]]
    return _result("ok", checked, limit_rub, [], warnings_sorted, selected)


def build_context(text: str, client: Any, catalog: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Единый механизм: извлечь профиль через LLM и получить факты поиска для будущего ответа."""
    from .extract import parse_query

    profile = parse_query(text, client)
    return retrieve(profile, catalog=catalog)
