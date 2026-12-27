"""Программное формирование таблицы компонентов, цен и итогов."""

from __future__ import annotations

from typing import Any

from src.pricing import compute_budget_plan

COMPONENT_LABELS = {
    "cpu": "Процессор",
    "gpu": "Видеокарта",
    "motherboard": "Материнская плата",
}


class OfferError(Exception):
    """Не удалось собрать предложение из карточек каталога."""


def _card(catalog_by_id: dict[str, dict[str, Any]], item_id: Any, category: str) -> dict[str, Any]:
    if not isinstance(item_id, str) or item_id not in catalog_by_id:
        raise OfferError(f"Комплектующее {item_id!r} отсутствует в каталоге.")
    card = catalog_by_id[item_id]
    if card.get("category") != category:
        raise OfferError(f"Комплектующее {item_id} не относится к категории {category}.")
    return card


def build_variant_summary(variant: dict[str, Any], catalog: list[dict[str, Any]]) -> dict[str, Any]:
    catalog_by_id = {item["id"]: item for item in catalog}
    cpu = _card(catalog_by_id, (variant.get("cpu") or {}).get("id"), "cpu")
    gpu_id = (variant.get("gpu") or {}).get("id") if variant.get("gpu") is not None else None
    gpu = _card(catalog_by_id, gpu_id, "gpu") if gpu_id is not None else None
    mb_id = (variant.get("motherboard") or {}).get("id") if variant.get("motherboard") is not None else None
    motherboard = _card(catalog_by_id, mb_id, "motherboard") if mb_id is not None else None
    return {
        "variant_id": variant.get("variant_id"),
        "mode": variant.get("mode"),
        "cpu_id": cpu["id"],
        "gpu_id": gpu["id"] if gpu else None,
        "motherboard_id": motherboard["id"] if motherboard else None,
        "motherboard_source": variant.get("motherboard_source"),
        "total_rub": variant.get("total_rub"),
        "compatibility_status": (variant.get("compatibility") or {}).get("status"),
    }


def build_offer(
    variant: dict[str, Any],
    profile: dict[str, Any],
    catalog: list[dict[str, Any]],
) -> dict[str, Any]:
    """Строит таблицу и итоги только из проверенного каталога, а не из текста LLM."""
    catalog_by_id = {item["id"]: item for item in catalog}
    cpu = _card(catalog_by_id, (variant.get("cpu") or {}).get("id"), "cpu")
    gpu_card = variant.get("gpu")
    gpu_id = gpu_card.get("id") if isinstance(gpu_card, dict) else None
    gpu = _card(catalog_by_id, gpu_id, "gpu") if gpu_id is not None else None
    mb_card = variant.get("motherboard")
    mb_id = mb_card.get("id") if isinstance(mb_card, dict) else None
    motherboard = _card(catalog_by_id, mb_id, "motherboard") if mb_id is not None else None
    source = variant.get("motherboard_source")

    rows: list[dict[str, Any]] = [
        {
            "component": "cpu",
            "label": COMPONENT_LABELS["cpu"],
            "id": cpu["id"],
            "name": cpu["name"],
            "vendor": cpu["vendor"],
            "price_rub": cpu["price_rub"],
            "cost_rub": cpu["price_rub"],
            "note": "новая покупка",
        }
    ]

    mode = variant.get("mode")
    if mode == "discrete":
        if gpu is None:
            raise OfferError("Для дискретного режима отсутствует видеокарта.")
        rows.append(
            {
                "component": "gpu",
                "label": COMPONENT_LABELS["gpu"],
                "id": gpu["id"],
                "name": gpu["name"],
                "vendor": gpu["board_partner"],
                "price_rub": gpu["price_rub"],
                "cost_rub": gpu["price_rub"],
                "note": "новая покупка",
            }
        )
    elif mode == "igpu":
        if gpu is not None:
            raise OfferError("В режиме встроенной графики дискретная видеокарта не добавляется.")
    else:
        raise OfferError("Неизвестный режим варианта.")

    motherboard_cost = 0
    if motherboard is not None:
        if source == "existing":
            motherboard_cost = 0
            note = "имеющаяся плата, в стоимость не входит"
        elif source in ("selected_new", "specific_new"):
            motherboard_cost = motherboard["price_rub"]
            note = "новая покупка"
        else:
            raise OfferError("Некорректный источник материнской платы в варианте.")
        rows.append(
            {
                "component": "motherboard",
                "label": COMPONENT_LABELS["motherboard"],
                "id": motherboard["id"],
                "name": motherboard["name"],
                "vendor": motherboard["vendor"],
                "price_rub": motherboard["price_rub"],
                "cost_rub": motherboard_cost,
                "note": note,
            }
        )

    plan = compute_budget_plan(profile)
    cpu_gpu_total = cpu["price_rub"] + (gpu["price_rub"] if gpu is not None else 0)
    components_total = cpu_gpu_total + motherboard_cost
    limit_rub = plan["limit_rub"]
    remaining = limit_rub - components_total if limit_rub is not None else None
    within_budget = bool(remaining is not None and remaining >= 0)
    if plan["bundle_limit_rub"] is not None and cpu_gpu_total > plan["bundle_limit_rub"]:
        within_budget = False

    total_table_cost = sum(row["cost_rub"] for row in rows)
    if total_table_cost != components_total:
        raise OfferError("Итог таблицы не совпадает с расчётом стоимости.")
    if variant.get("total_rub") != components_total or variant.get("cpu_gpu_total_rub") != cpu_gpu_total:
        raise OfferError("Стоимость варианта не совпадает с пересчитанной стоимостью по каталогу.")
    if variant.get("motherboard_cost_rub") != motherboard_cost:
        raise OfferError("Стоимость материнской платы не совпадает с пересчитанной по каталогу.")

    return {
        "variant_id": variant.get("variant_id"),
        "mode": mode,
        "graphics_chip": cpu["graphics"] if mode == "igpu" else (gpu["chipset"] if gpu else None),
        "components": rows,
        "compatibility": variant.get("compatibility"),
        "totals": {
            "scope": plan["scope"],
            "cpu_gpu_total_rub": cpu_gpu_total,
            "motherboard_cost_rub": motherboard_cost,
            "total_rub": components_total,
            "budget_rub": plan["budget_rub"],
            "reserve_rub": plan["reserve_rub"],
            "reserve_config_rub": plan["reserve_config_rub"],
            "limit_rub": limit_rub,
            "remaining_rub": remaining,
            "within_budget": within_budget,
        },
    }
