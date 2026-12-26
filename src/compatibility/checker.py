"""Детерминированная проверка совместимости CPU, материнской платы и памяти."""

from __future__ import annotations

from typing import Any

CHECK_OK = "ok"
CHECK_INCOMPATIBLE = "incompatible"
CHECK_REQUIRES_CHECK = "requires_check"
CHECK_NOT_APPLICABLE = "not_applicable"
CHECK_INSUFFICIENT_DATA = "insufficient_data"
CHECK_STATUSES = (CHECK_OK, CHECK_INCOMPATIBLE, CHECK_REQUIRES_CHECK, CHECK_NOT_APPLICABLE, CHECK_INSUFFICIENT_DATA)
COMPATIBILITY_STATUSES = ("compatible", "incompatible", "requires_check", "insufficient_data")


def _check(code: str, status: str, message: str, issue: str | None = None) -> dict[str, Any]:
    return {"code": code, "status": status, "issue": issue, "message": message}


def _cpu_support_entry(motherboard: dict[str, Any], cpu_id: str) -> dict[str, Any] | None:
    for entry in motherboard.get("cpu_support", []):
        if entry["cpu_id"] == cpu_id:
            return entry
    return None


def _overall_status(checks: list[dict[str, Any]]) -> str:
    statuses = {item["status"] for item in checks}
    if CHECK_INCOMPATIBLE in statuses:
        return "incompatible"
    if CHECK_REQUIRES_CHECK in statuses or CHECK_INSUFFICIENT_DATA in statuses:
        return "requires_check"
    return "compatible"


def check_candidate(
    profile: dict[str, Any],
    cpu: dict[str, Any],
    gpu: dict[str, Any] | None,
    motherboard: dict[str, Any] | None,
    *,
    mode: str | None,
    existing_motherboard: bool = False,
) -> dict[str, Any]:
    """Проверяет выбранную комбинацию. Отсутствие данных не считается подтверждением."""
    checks: list[dict[str, Any]] = []
    warnings: set[str] = set()

    # 1. Требование сокета пользователя к процессору.
    socket_required = profile.get("socket_required")
    if socket_required is not None:
        if cpu["socket"] == socket_required:
            checks.append(_check("socket_requirement", CHECK_OK, f"Сокет процессора {cpu['socket']} совпадает с требуемым."))
        else:
            checks.append(
                _check(
                    "socket_requirement",
                    CHECK_INCOMPATIBLE,
                    f"Процессор {cpu['name']} использует сокет {cpu['socket']}, а требуется {socket_required}.",
                    "socket_mismatch",
                )
            )
    else:
        checks.append(_check("socket_requirement", CHECK_NOT_APPLICABLE, "Требование к сокету не задано."))

    cpu_brand_required = profile.get("cpu_brand_required")
    if cpu_brand_required is not None:
        if cpu["vendor"] == cpu_brand_required:
            checks.append(_check("cpu_brand_requirement", CHECK_OK, f"Бренд процессора соответствует требованию {cpu_brand_required}."))
        else:
            checks.append(
                _check(
                    "cpu_brand_requirement",
                    CHECK_INCOMPATIBLE,
                    f"Процессор {cpu['name']} произведён {cpu['vendor']}, а требуется {cpu_brand_required}.",
                    "cpu_model_brand_mismatch",
                )
            )
    else:
        checks.append(_check("cpu_brand_requirement", CHECK_NOT_APPLICABLE, "Жёсткое требование к бренду CPU не задано."))

    # 2. Сокет процессора и материнской платы.
    if motherboard is None:
        checks.append(
            _check(
                "socket",
                CHECK_NOT_APPLICABLE,
                "Материнская плата не входит в подбор: совпадение сокетов с платой не проверялось.",
            )
        )
        warnings.add("partial_compatibility_check")
    elif cpu["socket"] == motherboard["socket"]:
        checks.append(
            _check(
                "socket",
                CHECK_OK,
                f"Сокет процессора {cpu['socket']} совпадает с сокетом платы {motherboard['socket']}.",
            )
        )
    else:
        checks.append(
            _check(
                "socket",
                CHECK_INCOMPATIBLE,
                f"Несовпадение сокетов: процессор {cpu['socket']}, плата {motherboard['socket']}.",
                "socket_mismatch",
            )
        )

    # 3. Поддержка процессора платой и требования BIOS.
    if motherboard is None:
        checks.append(_check("cpu_support", CHECK_NOT_APPLICABLE, "Плата не выбрана: поддержка CPU платой не проверялась."))
        checks.append(_check("bios", CHECK_NOT_APPLICABLE, "Плата не выбрана: требования BIOS не проверялись."))
    else:
        entry = _cpu_support_entry(motherboard, cpu["id"])
        if entry is None:
            checks.append(
                _check(
                    "cpu_support",
                    CHECK_REQUIRES_CHECK,
                    f"В известных данных каталога нет подтверждения поддержки {cpu['name']} платой {motherboard['name']}.",
                    "cpu_support_unknown",
                )
            )
            checks.append(_check("bios", CHECK_NOT_APPLICABLE, "Нет данных о поддержке CPU для проверки требований BIOS."))
            warnings.add("cpu_support_unknown")
        elif entry["status"] == "unsupported":
            checks.append(
                _check(
                    "cpu_support",
                    CHECK_INCOMPATIBLE,
                    f"Процессор {cpu['name']} не поддерживается платой {motherboard['name']} по данным каталога.",
                    "cpu_not_supported_by_motherboard",
                )
            )
            checks.append(_check("bios", CHECK_NOT_APPLICABLE, "Процессор не поддерживается платой."))
        elif entry["status"] == "bios_update_required":
            checks.append(
                _check(
                    "cpu_support",
                    CHECK_OK,
                    f"Процессор {cpu['name']} есть в списке поддержки платы {motherboard['name']} при условии подходящей версии BIOS.",
                )
            )
            min_version = entry.get("min_bios_version")
            if min_version:
                message = (
                    f"По известным данным для поддержки нужна версия BIOS не ниже {min_version}; "
                    f"установленная версия BIOS не проверялась. Обновление не требуется, если установленная версия уже не ниже {min_version}. "
                    f"{entry['note']}"
                )
                issue = "bios_version_required"
            else:
                message = (
                    "Поддержка заявлена для BIOS с обновлением, но минимальная подтверждённая версия не указана; "
                    "установленная версия BIOS не проверялась — возможно, требуется обновление BIOS, но безусловным оно не является. "
                    f"{entry['note']}"
                )
                issue = "bios_version_unknown"
            checks.append(_check("bios", CHECK_REQUIRES_CHECK, message, issue))
            warnings.add(issue)
        else:  # supported
            checks.append(
                _check(
                    "cpu_support",
                    CHECK_OK,
                    f"Процессор {cpu['name']} указан как поддерживаемый платой {motherboard['name']} в рамках известных правил.",
                )
            )
            min_version = entry.get("min_bios_version")
            if min_version:
                checks.append(
                    _check(
                        "bios",
                        CHECK_REQUIRES_CHECK,
                        f"Требуется BIOS не ниже {min_version}; текущая версия BIOS не проверялась.",
                        "bios_version_required",
                    )
                )
                warnings.add("bios_version_required")
            else:
                checks.append(
                    _check(
                        "bios",
                        CHECK_OK,
                        "Отдельных требований к версии BIOS в известных данных нет; версия BIOS не проверялась.",
                    )
                )

    # 4. Тип оперативной памяти.
    existing_memory = profile.get("existing_memory_type")
    if existing_memory is not None:
        if existing_memory not in cpu["memory_types"]:
            checks.append(
                _check(
                    "memory",
                    CHECK_INCOMPATIBLE,
                    f"Процессор {cpu['name']} не поддерживает имеющуюся память {existing_memory} "
                    f"(поддерживает: {', '.join(cpu['memory_types'])}).",
                    "memory_incompatible",
                )
            )
        elif motherboard is not None and motherboard["memory_type"] != existing_memory:
            checks.append(
                _check(
                    "memory",
                    CHECK_INCOMPATIBLE,
                    f"Плата {motherboard['name']} рассчитана на {motherboard['memory_type']}, "
                    f"а имеющаяся память — {existing_memory}.",
                    "memory_incompatible",
                )
            )
        elif motherboard is not None and motherboard["memory_type"] not in cpu["memory_types"]:
            checks.append(
                _check(
                    "memory",
                    CHECK_INCOMPATIBLE,
                    f"Процессор {cpu['name']} не поддерживает тип памяти платы {motherboard['memory_type']}.",
                    "memory_incompatible",
                )
            )
        else:
            suffix = (
                " Проверка выполнена для CPU и платы."
                if motherboard is not None
                else " Плата не входит в подбор: проверено только соответствие CPU."
            )
            checks.append(_check("memory", CHECK_OK, f"Тип имеющейся памяти {existing_memory} совместим с процессором.{suffix}"))
    elif motherboard is not None:
        if motherboard["memory_type"] in cpu["memory_types"]:
            checks.append(
                _check(
                    "memory",
                    CHECK_OK,
                    f"Тип памяти платы {motherboard['memory_type']} поддерживается процессором {cpu['name']}.",
                )
            )
        else:
            checks.append(
                _check(
                    "memory",
                    CHECK_INCOMPATIBLE,
                    f"Процессор {cpu['name']} не поддерживает тип памяти платы {motherboard['memory_type']}.",
                    "memory_incompatible",
                )
            )
    else:
        checks.append(_check("memory", CHECK_NOT_APPLICABLE, "Тип памяти не задан и плата не выбрана."))

    # 5. Встроенная графика.
    if mode == "igpu":
        graphics = cpu.get("graphics")
        if graphics:
            checks.append(_check("igpu", CHECK_OK, f"У процессора подтверждена встроенная графика: {graphics}."))
        else:
            checks.append(
                _check(
                    "igpu",
                    CHECK_INCOMPATIBLE,
                    f"У процессора {cpu['name']} нет подтверждённой встроенной графики.",
                    "no_igpu",
                )
            )
    else:
        checks.append(_check("igpu", CHECK_NOT_APPLICABLE, "Режим без обязательной встроенной графики."))

    status = _overall_status(checks)
    issues = sorted({item["issue"] for item in checks if item.get("issue") and item["status"] == CHECK_INCOMPATIBLE})
    pending_issues = sorted({item["issue"] for item in checks if item.get("issue") and item["status"] == CHECK_REQUIRES_CHECK})
    result = {
        "status": status,
        "scope": "existing_motherboard" if existing_motherboard else ("with_motherboard" if motherboard is not None else "cpu_gpu_only"),
        "full_system_checked": motherboard is not None,
        "checks": checks,
        "issues": issues,
        "pending_issues": pending_issues,
        "warnings": sorted(warnings),
    }
    if gpu is None and mode == "igpu":
        result["gpu_note"] = "Дискретная видеокарта не выбиралась: режим встроенной графики."
    return result


def check_explicit_consistency(
    profile: dict[str, Any],
    catalog: list[dict[str, Any]],
    *,
    cpu_item: dict[str, Any] | None,
    motherboard_item: dict[str, Any] | None,
    mode: str | None,
) -> dict[str, Any]:
    """Проверяет явные требования профиля до перебора вариантов.

    Возвращает только обнаруженные несовместимости и противоречия.
    """
    cpus = [item for item in catalog if item["category"] == "cpu"]
    checks: list[dict[str, Any]] = []

    socket_required = profile.get("socket_required")
    cpu_brand_required = profile.get("cpu_brand_required")
    existing_memory = profile.get("existing_memory_type")

    if socket_required and cpu_brand_required:
        if not any(cpu["socket"] == socket_required and cpu["vendor"] == cpu_brand_required for cpu in cpus):
            checks.append(
                _check(
                    "requirements",
                    CHECK_INCOMPATIBLE,
                    f"Нет процессоров одновременно с сокетом {socket_required} и брендом {cpu_brand_required}.",
                    "incompatible_requirements",
                )
            )
    if socket_required and existing_memory:
        if not any(cpu["socket"] == socket_required and existing_memory in cpu["memory_types"] for cpu in cpus):
            checks.append(
                _check(
                    "memory",
                    CHECK_INCOMPATIBLE,
                    f"Нет процессоров с сокетом {socket_required}, поддерживающих память {existing_memory}.",
                    "memory_incompatible",
                )
            )

    if cpu_item is not None:
        if cpu_brand_required and cpu_item["vendor"] != cpu_brand_required:
            checks.append(
                _check(
                    "cpu_brand_requirement",
                    CHECK_INCOMPATIBLE,
                    f"Процессор {cpu_item['name']} не соответствует требуемому бренду {cpu_brand_required}.",
                    "cpu_model_brand_mismatch",
                )
            )
        if socket_required and cpu_item["socket"] != socket_required:
            checks.append(
                _check(
                    "socket_requirement",
                    CHECK_INCOMPATIBLE,
                    f"Процессор {cpu_item['name']} использует сокет {cpu_item['socket']}, а требуется {socket_required}.",
                    "socket_mismatch",
                )
            )
        if existing_memory and existing_memory not in cpu_item["memory_types"]:
            checks.append(
                _check(
                    "memory",
                    CHECK_INCOMPATIBLE,
                    f"Процессор {cpu_item['name']} не поддерживает имеющуюся память {existing_memory}.",
                    "memory_incompatible",
                )
            )
        if mode == "igpu" and not cpu_item.get("graphics"):
            checks.append(
                _check(
                    "igpu",
                    CHECK_INCOMPATIBLE,
                    f"У процессора {cpu_item['name']} нет подтверждённой встроенной графики.",
                    "no_igpu",
                )
            )

    if motherboard_item is not None:
        if socket_required and motherboard_item["socket"] != socket_required:
            checks.append(
                _check(
                    "socket",
                    CHECK_INCOMPATIBLE,
                    f"Плата {motherboard_item['name']} имеет сокет {motherboard_item['socket']}, "
                    f"а требуется {socket_required}.",
                    "socket_mismatch",
                )
            )
        if existing_memory and motherboard_item["memory_type"] != existing_memory:
            checks.append(
                _check(
                    "memory",
                    CHECK_INCOMPATIBLE,
                    f"Плата {motherboard_item['name']} рассчитана на {motherboard_item['memory_type']}, "
                    f"а имеющаяся память — {existing_memory}.",
                    "memory_incompatible",
                )
            )
        if cpu_item is not None:
            report = check_candidate(
                profile,
                cpu_item,
                None,
                motherboard_item,
                mode=mode,
                existing_motherboard=profile.get("existing_motherboard") is not None,
            )
            for item in report["checks"]:
                if item["status"] == CHECK_INCOMPATIBLE:
                    if item["issue"] in {"cpu_model_brand_mismatch"}:
                        continue
                    duplicate = any(
                        other.get("issue") == item["issue"] and other["status"] == CHECK_INCOMPATIBLE for other in checks
                    )
                    if not duplicate:
                        checks.append(item)
                elif item["issue"] in {
                    "cpu_support_unknown",
                    "bios_version_unknown",
                    "bios_version_required",
                }:
                    # Ожидаемые требования дополнительной проверки не являются жёсткой несовместимостью.
                    pass

    incompatible = [item for item in checks if item["status"] == CHECK_INCOMPATIBLE]
    return {
        "status": "incompatible" if incompatible else None,
        "checks": incompatible,
        "reasons": sorted({item["issue"] for item in incompatible if item.get("issue")}),
    }
