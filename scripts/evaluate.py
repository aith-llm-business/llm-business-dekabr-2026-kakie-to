"""CLI замера: --smoke, --live, --replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

from src.catalog import (
    CatalogDataError,
    ConfigError,
    ExtractionError,
    LLMResponse,
    LLMTransportError,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    parse_response_text,
    retrieve,
    validate_catalog,
)
from src.catalog.llm_client import EXPECTED_CHAT_MODEL, load_client_from_env

SCENARIOS_REL = Path("data/scenarios.json")
CATALOG_REL = Path("data/catalog.json")
RESPONSES_REL = Path("data/llm_responses.json")
REPORT_REL = Path("docs/results.md")

GROUPS_ORDER = ("typical", "complex", "boundary", "ambiguous")
GROUP_LABELS = {
    "typical": "типичный",
    "complex": "сложный",
    "boundary": "граничный",
    "ambiguous": "неоднозначный/невыполнимый",
}
STATUSES = ("ok", "no_match", "needs_clarification")
CASE_KEYS = (
    "id",
    "input_sha256",
    "response_text",
    "model_requested",
    "model_returned",
    "prompt_version",
    "prompt_sha256",
    "usage",
)


class EvalError(Exception):
    """Ошибка данных или состояния замера."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_hash() -> str:
    return sha256_text(SYSTEM_PROMPT)


def scenario_set_hash(scenarios: list[dict[str, Any]]) -> str:
    canonical = json.dumps(
        [{"id": item["id"], "text": item["text"]} for item in scenarios],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256_text(canonical)


def _read_json(path: Path, label: str):
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        raise EvalError(f"Не удалось прочитать {label}.")
    try:
        return json.loads(raw)
    except Exception:
        raise EvalError(f"Файл {label} содержит невалидный JSON.")


def load_dataset(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    scenarios = _read_json(root / SCENARIOS_REL, "data/scenarios.json")
    try:
        catalog = validate_catalog(_read_json(root / CATALOG_REL, "data/catalog.json"))
    except CatalogDataError as exc:
        raise EvalError(f"Ошибка каталога: {exc}")
    validate_scenarios(scenarios, catalog)
    return scenarios, catalog


def validate_scenarios(scenarios: Any, catalog: list[dict[str, Any]]) -> None:
    if not isinstance(scenarios, list) or not scenarios:
        raise EvalError("data/scenarios.json должен содержать непустой массив сценариев.")
    if len(scenarios) > 20:
        raise EvalError("Набор сценариев превышает лимит 20 кейсов.")
    catalog_by_id = {item["id"]: item for item in catalog}
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    required = {
        "id",
        "group",
        "text",
        "expected_profile",
        "expected_status",
        "expected_reasons",
        "expected_pairs",
        "justification",
    }
    for index, item in enumerate(scenarios):
        if not isinstance(item, dict) or set(item.keys()) != required:
            raise EvalError(f"Сценарий #{index + 1}: набор полей не соответствует схеме.")
        sid = item["id"]
        if not isinstance(sid, str) or not sid or sid in seen_ids:
            raise EvalError(f"Сценарий #{index + 1}: пустой или повторяющийся id.")
        seen_ids.add(sid)
        if item["group"] not in GROUPS_ORDER:
            raise EvalError(f"Сценарий {sid}: неизвестная группа.")
        text = item["text"]
        if not isinstance(text, str) or not text.strip():
            raise EvalError(f"Сценарий {sid}: пустой текст.")
        if text in seen_texts:
            raise EvalError(f"Сценарий {sid}: повторяющийся текст запроса.")
        seen_texts.add(text)
        if not isinstance(item["expected_profile"], dict) or not item["expected_profile"]:
            raise EvalError(f"Сценарий {sid}: expected_profile должен быть непустым объектом.")
        status = item["expected_status"]
        if status not in STATUSES:
            raise EvalError(f"Сценарий {sid}: недопустимый expected_status.")
        reasons = item["expected_reasons"]
        if not isinstance(reasons, list) or not all(isinstance(code, str) and code for code in reasons):
            raise EvalError(f"Сценарий {sid}: expected_reasons должен быть массивом строк.")
        if len(set(reasons)) != len(reasons):
            raise EvalError(f"Сценарий {sid}: повторяющиеся коды причин.")
        pairs = item["expected_pairs"]
        if not isinstance(pairs, list) or len(pairs) > 3:
            raise EvalError(f"Сценарий {sid}: expected_pairs должен быть массивом до 3 пар.")
        if status == "ok" and not pairs:
            raise EvalError(f"Сценарий {sid}: для статуса ok нужна хотя бы одна пара.")
        if status != "ok" and pairs:
            raise EvalError(f"Сценарий {sid}: для пустого статуса пары должны быть пустыми.")
        if status == "no_match" and not reasons:
            raise EvalError(f"Сценарий {sid}: для no_match нужен код причины.")
        if status == "needs_clarification" and not reasons:
            raise EvalError(f"Сценарий {sid}: для needs_clarification нужен код причины.")
        seen_pairs: set[tuple[str, str | None]] = set()
        for pair in pairs:
            if not isinstance(pair, list) or len(pair) != 2:
                raise EvalError(f"Сценарий {sid}: пара должна быть [cpu_id, gpu_id|null].")
            cpu_id, gpu_id = pair
            if not isinstance(cpu_id, str) or cpu_id not in catalog_by_id:
                raise EvalError(f"Сценарий {sid}: неизвестный CPU {cpu_id!r}.")
            if catalog_by_id[cpu_id]["category"] != "cpu":
                raise EvalError(f"Сценарий {sid}: {cpu_id} не является CPU.")
            if gpu_id is not None:
                if not isinstance(gpu_id, str) or gpu_id not in catalog_by_id:
                    raise EvalError(f"Сценарий {sid}: неизвестный GPU {gpu_id!r}.")
                if catalog_by_id[gpu_id]["category"] != "gpu":
                    raise EvalError(f"Сценарий {sid}: {gpu_id} не является GPU.")
            key = (cpu_id, gpu_id)
            if key in seen_pairs:
                raise EvalError(f"Сценарий {sid}: дубликат пары в эталоне.")
            seen_pairs.add(key)
        if not isinstance(item["justification"], str) or not item["justification"].strip():
            raise EvalError(f"Сценарий {sid}: отсутствует обоснование.")


def new_store(scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "meta": {
            "model_requested": EXPECTED_CHAT_MODEL,
            "prompt_version": PROMPT_VERSION,
            "prompt_sha256": prompt_hash(),
            "scenarios_sha256": scenario_set_hash(scenarios),
            "complete": False,
        },
        "cases": {},
    }


def validate_store(data: Any, scenarios: list[dict[str, Any]], label: str = "data/llm_responses.json") -> dict[str, Any]:
    if not isinstance(data, dict) or not isinstance(data.get("meta"), dict) or not isinstance(data.get("cases"), dict):
        raise EvalError(f"{label}: некорректная структура файла ответов.")
    meta = data["meta"]
    if meta.get("model_requested") != EXPECTED_CHAT_MODEL:
        raise EvalError(f"{label}: сохранённые ответы относятся к другой модели; смешивание запрещено.")
    if meta.get("prompt_version") != PROMPT_VERSION or meta.get("prompt_sha256") != prompt_hash():
        raise EvalError(f"{label}: сохранённые ответы относятся к другой версии промпта; смешивание запрещено.")
    if meta.get("scenarios_sha256") != scenario_set_hash(scenarios):
        raise EvalError(f"{label}: сохранённые ответы относятся к другому набору сценариев; смешивание запрещено.")
    scenario_by_id = {item["id"]: item for item in scenarios}
    for sid, entry in data["cases"].items():
        if sid not in scenario_by_id:
            raise EvalError(f"{label}: найден ответ для неизвестного сценария {sid}.")
        if not isinstance(entry, dict) or set(entry.keys()) != set(CASE_KEYS):
            raise EvalError(f"{label}: некорректная структура записи {sid}.")
        expected_hash = sha256_text(scenario_by_id[sid]["text"])
        if entry["id"] != sid or entry["input_sha256"] != expected_hash:
            raise EvalError(f"{label}: хеш входа не совпадает с текущим сценарием {sid}.")
        if not isinstance(entry["response_text"], str):
            raise EvalError(f"{label}: response_text у {sid} должен быть строкой.")
        if entry["model_requested"] != EXPECTED_CHAT_MODEL:
            raise EvalError(f"{label}: запись {sid} сделана другой моделью.")
        if entry["model_returned"] is not None and not isinstance(entry["model_returned"], str):
            raise EvalError(f"{label}: некорректное имя возвращённой модели у {sid}.")
        if entry["prompt_version"] != PROMPT_VERSION or entry["prompt_sha256"] != prompt_hash():
            raise EvalError(f"{label}: запись {sid} сделана с другой версией/хешем промпта.")
        if entry["usage"] is not None and not isinstance(entry["usage"], dict):
            raise EvalError(f"{label}: некорректный usage у {sid}.")
    return data


def build_case_entry(scenario: dict[str, Any], response: LLMResponse) -> dict[str, Any]:
    return {
        "id": scenario["id"],
        "input_sha256": sha256_text(scenario["text"]),
        "response_text": response.content,
        "model_requested": response.model_requested,
        "model_returned": response.model_returned,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": prompt_hash(),
        "usage": response.usage,
    }


def atomic_save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp_path.replace(path)


def verify_result(result: Any, catalog: list[dict[str, Any]]) -> list[str]:
    issues: list[str] = []
    if not isinstance(result, dict):
        return ["результат поиска не является объектом"]
    status = result.get("status")
    if status not in STATUSES:
        issues.append("недопустимый статус результата")
    items = result.get("items")
    if not isinstance(items, list):
        return issues + ["items не является массивом"]
    if status != "ok":
        if items:
            issues.append("items должны быть пустыми для не-ok статуса")
        return issues
    if not items or len(items) > 3:
        issues.append("для ok нужно от 1 до 3 вариантов")
    catalog_by_id = {item["id"]: item for item in catalog}
    seen_pairs: set[tuple[str, str | None]] = set()
    for item in items:
        if not isinstance(item, dict):
            issues.append("вариант не является объектом")
            continue
        cpu = item.get("cpu")
        gpu = item.get("gpu")
        mode = item.get("mode")
        if not isinstance(cpu, dict) or cpu.get("id") not in catalog_by_id:
            issues.append("CPU отсутствует в каталоге")
            continue
        source_cpu = catalog_by_id[cpu["id"]]
        if source_cpu.get("category") != "cpu" or cpu != source_cpu:
            issues.append(f"карточка CPU {cpu.get('id')} не совпадает с каталогом")
        if mode == "igpu":
            if gpu is not None:
                issues.append(f"в режиме igpu указана видеокарта у {cpu['id']}")
            if not source_cpu.get("graphics"):
                issues.append(f"CPU {cpu['id']} не имеет подтверждённой встроенной графики")
            if item.get("graphics_chip") != source_cpu.get("graphics"):
                issues.append(f"неверный графический чип у {cpu['id']}")
            expected_total = source_cpu["price_rub"]
            pair_key = (cpu["id"], None)
        elif mode == "discrete":
            if not isinstance(gpu, dict) or gpu.get("id") not in catalog_by_id:
                issues.append(f"GPU отсутствует в каталоге у {cpu['id']}")
                continue
            source_gpu = catalog_by_id[gpu["id"]]
            if source_gpu.get("category") != "gpu" or gpu != source_gpu:
                issues.append(f"карточка GPU {gpu.get('id')} не совпадает с каталогом")
            if item.get("graphics_chip") != source_gpu.get("chipset"):
                issues.append(f"неверный графический чип у {gpu['id']}")
            expected_total = source_cpu["price_rub"] + source_gpu["price_rub"]
            if not isinstance(gpu.get("memory_gb"), int):
                issues.append(f"некорректный объём памяти у {gpu.get('id')}")
            pair_key = (cpu["id"], gpu["id"])
        else:
            issues.append("неизвестный режим варианта")
            continue
        if item.get("total_rub") != expected_total:
            issues.append(f"неверная сумма у пары {pair_key}")
        if pair_key in seen_pairs:
            issues.append(f"дубликат пары {pair_key}")
        seen_pairs.add(pair_key)
    return issues


def profile_diffs(expected_profile: dict[str, Any], profile: dict[str, Any]) -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []
    for field, expected in expected_profile.items():
        actual = profile.get(field)
        if isinstance(expected, list) and isinstance(actual, list):
            same = sorted(expected) == sorted(actual)
        else:
            same = expected == actual
        if not same:
            diffs.append({"field": field, "expected": expected, "actual": actual})
    return diffs


def is_case_success(
    scenario: dict[str, Any],
    actual_status: str,
    actual_reasons: list[str],
    actual_pairs: list[list[str | None]],
    verification_issues: list[str],
) -> bool:
    if verification_issues:
        return False
    if actual_status != scenario["expected_status"]:
        return False
    if sorted(actual_reasons) != sorted(scenario["expected_reasons"]):
        return False
    if actual_pairs != scenario["expected_pairs"]:
        return False
    return True


def evaluate_case(
    scenario: dict[str, Any],
    entry: dict[str, Any] | None,
    catalog: list[dict[str, Any]],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": scenario["id"],
        "group": scenario["group"],
        "text": scenario["text"],
        "expected_status": scenario["expected_status"],
        "expected_reasons": scenario["expected_reasons"],
        "expected_pairs": scenario["expected_pairs"],
        "actual_status": "missing",
        "actual_reasons": [],
        "actual_pairs": [],
        "profile": None,
        "profile_diffs": [],
        "extraction_error": None,
        "execution_error": None,
        "verification_issues": [],
        "passed": False,
        "error_type": "extraction_error",
    }
    if entry is None:
        row["extraction_error"] = "сохранённый ответ модели отсутствует"
        return row
    try:
        profile = parse_response_text(entry["response_text"])
    except ExtractionError as exc:
        row["actual_status"] = "extraction_error"
        row["extraction_error"] = str(exc)
        return row
    row["profile"] = profile
    try:
        result = retrieve(profile, catalog)
    except Exception:
        row["actual_status"] = "execution_error"
        row["execution_error"] = "техническая ошибка выполнения поиска"
        row["error_type"] = "execution_error"
        return row
    verification_issues = verify_result(result, catalog)
    actual_status = result["status"]
    actual_reasons = list(result["reasons"])
    actual_pairs = [
        [item["cpu"]["id"], item["gpu"]["id"] if item["gpu"] is not None else None]
        for item in result["items"]
    ]
    diffs = profile_diffs(scenario["expected_profile"], profile)
    passed = is_case_success(scenario, actual_status, actual_reasons, actual_pairs, verification_issues)
    row.update(
        {
            "actual_status": actual_status,
            "actual_reasons": actual_reasons,
            "actual_pairs": actual_pairs,
            "profile_diffs": diffs,
            "verification_issues": verification_issues,
            "passed": passed,
        }
    )
    if passed:
        row["error_type"] = "pass"
    elif verification_issues:
        row["error_type"] = "execution_error"
    elif diffs:
        row["error_type"] = "profile_mismatch"
    else:
        row["error_type"] = "retrieval_mismatch"
    return row


def _md(text: Any) -> str:
    return str(text).replace("\\", "\\\\").replace("|", "\\|").replace("\r", " ").replace("\n", "<br>")


def _pct(passed: int, total: int) -> str:
    if total == 0:
        return "0/0 (0.0%)"
    return f"{passed}/{total} ({passed / total * 100:.1f}%)"


def _fmt_profile_diffs(diffs: list[dict[str, Any]]) -> str:
    if not diffs:
        return "—"
    parts = []
    for diff in diffs:
        parts.append(
            f"{diff['field']}: ожидалось {json.dumps(diff['expected'], ensure_ascii=False)}, "
            f"получено {json.dumps(diff['actual'], ensure_ascii=False)}"
        )
    return "; ".join(parts)


def render_report(
    scenarios: list[dict[str, Any]],
    catalog: list[dict[str, Any]],
    data: dict[str, Any],
    mode: str,
) -> str:
    rows = [evaluate_case(s, data["cases"].get(s["id"]), catalog) for s in scenarios]
    complete = bool(data["meta"].get("complete")) and all(s["id"] in data["cases"] for s in scenarios)
    models_returned = sorted(
        {entry.get("model_returned") for entry in data["cases"].values() if entry.get("model_returned")}
    )
    model_returned_text = ", ".join(models_returned) if models_returned else "не указана"
    mode_text = (
        "live (вызовы модели; продолжение сохранённого прогона без повторной оплаты успехов)"
        if mode == "live"
        else "replay (повторная оценка сохранённых ответов без ключа и сети)"
    )
    lines: list[str] = []
    lines.append("# Результаты замера")
    lines.append("")
    if not complete:
        lines.append(
            f"> **Прогон НЕ ЗАВЕРШЁН:** сохранено {len(data['cases'])} из {len(scenarios)} ответов. "
            "Таблица и итоги ниже не являются полным результатом; отсутствующие ответы учтены как провал."
        )
        lines.append("")
    lines.append("## Параметры прогона")
    lines.append("")
    lines.append(f"- Режим: {mode_text}")
    lines.append("- Источник ответов модели: `data/llm_responses.json`")
    lines.append("- Набор сценариев: `data/scenarios.json`")
    lines.append("- Каталог: `data/catalog.json`")
    lines.append(f"- Модель запрошенная: `{EXPECTED_CHAT_MODEL}`")
    lines.append(f"- Модель, возвращённая шлюзом: {model_returned_text}")
    lines.append(f"- Версия промпта: `{PROMPT_VERSION}`")
    lines.append(f"- SHA256 промпта: `{prompt_hash()}`")
    lines.append(f"- SHA256 набора сценариев: `{scenario_set_hash(scenarios)}`")
    lines.append(f"- Сохранено ответов: {len(data['cases'])}/{len(scenarios)}")
    lines.append(f"- Полнота прогона: {'завершён' if complete else 'неполный'}")
    lines.append("")
    lines.append(
        "Основная метрика: доля точных совпадений статуса, кодов причин и полного упорядоченного списка пар "
        "(включая `null` и длину) с проверкой карточек каталога и сумм. Ошибки, отсутствующие ответы и "
        "дубликаты входят в знаменатель."
    )
    lines.append("")
    lines.append("## Таблица по сценариям")
    lines.append("")
    lines.append(
        "| ID | Группа | Запрос | Ожидаемо | Фактически | PASS/FAIL | Расхождения профиля | Ошибки |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in rows:
        expected_text = (
            f"status={row['expected_status']}; reasons={json.dumps(row['expected_reasons'], ensure_ascii=False)}; "
            f"pairs={json.dumps(row['expected_pairs'], ensure_ascii=False)}"
        )
        if row["extraction_error"]:
            actual_text = f"extraction_error: {row['extraction_error']}"
        elif row["execution_error"]:
            actual_text = f"execution_error: {row['execution_error']}"
        else:
            actual_text = (
                f"status={row['actual_status']}; reasons={json.dumps(row['actual_reasons'], ensure_ascii=False)}; "
                f"pairs={json.dumps(row['actual_pairs'], ensure_ascii=False)}"
            )
        errors = []
        if row["extraction_error"]:
            errors.append(f"extraction_error: {row['extraction_error']}")
        if row["execution_error"]:
            errors.append(f"execution_error: {row['execution_error']}")
        if row["verification_issues"]:
            errors.append("проверка результата: " + "; ".join(row["verification_issues"]))
        errors_text = "; ".join(errors) if errors else "—"
        lines.append(
            "| "
            + " | ".join(
                [
                    _md(row["id"]),
                    _md(GROUP_LABELS.get(row["group"], row["group"])),
                    _md(row["text"]),
                    _md(expected_text),
                    _md(actual_text),
                    "PASS" if row["passed"] else "FAIL",
                    _md(_fmt_profile_diffs(row["profile_diffs"])),
                    _md(errors_text),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Итоги по группам и в целом")
    lines.append("")
    lines.append("| Группа | PASS/всего | % |")
    lines.append("|---|---|---|")
    groups_present = [group for group in GROUPS_ORDER if any(s["group"] == group for s in scenarios)]
    for group in groups_present:
        group_rows = [row for row in rows if row["group"] == group]
        passed = sum(1 for row in group_rows if row["passed"])
        total = len(group_rows)
        lines.append(
            f"| {_md(GROUP_LABELS.get(group, group))} | {passed}/{total} | {passed / total * 100:.1f}% |"
        )
    passed_all = sum(1 for row in rows if row["passed"])
    lines.append(f"| **Всего** | **{passed_all}/{len(rows)}** | **{passed_all / len(rows) * 100:.1f}%** |")
    lines.append("")
    lines.append(f"Итоговая метрика: {_pct(passed_all, len(rows))}.")
    if not complete:
        lines.append("")
        lines.append("Прогон неполный: итоговая метрика не считается завершённой оценкой качества.")
    lines.append("")
    lines.append("## Ошибки извлечения и поиска")
    lines.append("")
    extraction_ids = [row["id"] for row in rows if row["extraction_error"]]
    profile_diff_ids = [row["id"] for row in rows if row["profile_diffs"]]
    profile_diff_failed_ids = [row["id"] for row in rows if row["profile_diffs"] and not row["passed"]]
    profile_diff_passed_ids = [row["id"] for row in rows if row["profile_diffs"] and row["passed"]]
    search_ids = [
        row["id"] for row in rows if not row["passed"] and not row["extraction_error"] and not row["profile_diffs"]
    ]
    execution_ids = [row["id"] for row in rows if row["execution_error"] or row["verification_issues"]]
    lines.append(
        "- Ошибки извлечения (невалидный ответ модели или отсутствующий ответ): "
        + (", ".join(f"`{sid}`" for sid in extraction_ids) if extraction_ids else "нет")
        + "."
    )
    lines.append(
        "- Расхождения ключевых полей профиля (диагностика): "
        + (", ".join(f"`{sid}`" for sid in profile_diff_ids) if profile_diff_ids else "нет")
        + "."
    )
    lines.append(
        "- Случаи, где профиль совпал с ожидаемым по ключевым полям, но статус/причины/пары не совпали "
        "(ошибка поиска или правил): "
        + (", ".join(f"`{sid}`" for sid in search_ids) if search_ids else "нет")
        + "."
    )
    lines.append(
        "- Ошибки выполнения/проверки карточек и сумм: "
        + (", ".join(f"`{sid}`" for sid in execution_ids) if execution_ids else "нет")
        + "."
    )
    if profile_diff_ids:
        lines.append("")
        lines.append("Детали расхождений профиля:")
        for row in rows:
            if row["profile_diffs"]:
                lines.append(f"- `{row['id']}`: {_fmt_profile_diffs(row['profile_diffs'])}.")
    lines.append("")
    lines.append("## Выводы по фактическим расхождениям")
    lines.append("")
    if not complete:
        lines.append(
            f"- Прогон неполный: сохранено {len(data['cases'])} из {len(scenarios)} ответов, "
            "поэтому итог не является полным; отсутствующие ответы засчитаны как FAIL."
        )
    if passed_all == len(rows) and not extraction_ids and not profile_diff_ids and not execution_ids:
        lines.append(
            f"- Все {len(rows)} сценариев совпали по статусу, кодам причин и упорядоченному списку пар; "
            "расхождений ключевых полей профиля и ошибок проверки нет."
        )
    else:
        lines.append(f"- Совпало {_pct(passed_all, len(rows))} сценариев.")
        lines.append(f"- Технических ошибок извлечения/отсутствующих ответов: {len(extraction_ids)}.")
        lines.append(
            f"- Сценариев с расхождениями профиля: {len(profile_diff_ids)} "
            f"(из них с несовпавшей выдачей: {len(profile_diff_failed_ids)}, "
            f"с совпавшей выдачей при расхождении профиля: {len(profile_diff_passed_ids)})."
        )
        lines.append(
            f"- Сценариев с совпавшим профилем, но несовпавшим результатом поиска/правил: {len(search_ids)}."
        )
        lines.append(f"- Сценариев с ошибками выполнения/проверки результата: {len(execution_ids)}.")
        if profile_diff_passed_ids:
            lines.append(
                "- В случаях " + ", ".join(f"`{sid}`" for sid in profile_diff_passed_ids)
                + " выдача совпала при расхождении профиля; совпадение может быть случайным, поэтому "
                "расхождения профиля сохранены в таблице."
            )
        lines.append(
            "- Причины расхождений описаны только по наблюдаемым данным (профиль, статус, причины, пары); "
            "без дополнительных доказательств они не приписываются модели или поиску."
        )
    lines.append("")
    return "\n".join(lines)


def write_report(root: Path, scenarios: list[dict[str, Any]], catalog: list[dict[str, Any]], data: dict[str, Any], mode: str) -> Path:
    report_path = root / REPORT_REL
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(scenarios, catalog, data, mode), encoding="utf-8")
    return report_path


def _make_client(client_factory: Callable[[], Any] | None):
    if client_factory is not None:
        return client_factory()
    return load_client_from_env()


def run_smoke(root: Path, client_factory: Callable[[], Any] | None = None, reset: bool = False) -> int:
    try:
        scenarios, catalog = load_dataset(root)
    except EvalError as exc:
        print(f"Ошибка данных: {exc}", file=sys.stderr)
        return 2
    path = root / RESPONSES_REL
    if reset and path.exists():
        path.unlink()
    first = scenarios[0]
    reused = False
    try:
        if path.exists():
            data = validate_store(_read_json(path, "data/llm_responses.json"), scenarios)
            entry = data["cases"].get(first["id"])
            if entry is not None:
                reused = True
        else:
            data = new_store(scenarios)
            entry = None
    except EvalError as exc:
        print(f"Ошибка состояния замера: {exc}", file=sys.stderr)
        return 2

    if entry is None:
        try:
            client = _make_client(client_factory)
        except ConfigError as exc:
            print(f"Ошибка конфигурации: {exc}", file=sys.stderr)
            return 2
        try:
            response = client.complete(SYSTEM_PROMPT, first["text"])
        except LLMTransportError as exc:
            print(f"Ошибка LLM ({exc.code}): {exc.message}", file=sys.stderr)
            return 1
        entry = build_case_entry(first, response)
        data["cases"][first["id"]] = entry
        data["meta"]["complete"] = bool(scenarios) and all(s["id"] in data["cases"] for s in scenarios)
        try:
            atomic_save_json(path, data)
        except OSError:
            print("Не удалось сохранить data/llm_responses.json.", file=sys.stderr)
            return 2
    else:
        # Повторный запуск не делает новый вызов и не перезаписывает результат.
        pass

    row = evaluate_case(first, entry, catalog)
    print(f"Smoke: сценарий {first['id']}" + (" (использован сохранённый результат)" if reused else " (новый вызов)"))
    if row["profile"] is not None:
        print("Профиль: " + json.dumps(row["profile"], ensure_ascii=False, sort_keys=True))
    if row["extraction_error"]:
        print(f"Извлечение: extraction_error — {row['extraction_error']}")
    else:
        print(
            f"Поиск: status={row['actual_status']}, reasons="
            + json.dumps(row["actual_reasons"], ensure_ascii=False)
            + ", pairs="
            + json.dumps(row["actual_pairs"], ensure_ascii=False)
        )
        print("Найденные пары: " + json.dumps(row["actual_pairs"], ensure_ascii=False))
    print(
        f"Сравнение с эталоном: {'PASS' if row['passed'] else 'FAIL'}; "
        f"расхождения профиля: {_fmt_profile_diffs(row['profile_diffs'])}"
    )
    if entry.get("usage"):
        print("Usage: " + json.dumps(entry["usage"], ensure_ascii=False, sort_keys=True))
    if row["extraction_error"]:
        print("Smoke технически не пройден: невалидный ответ модели.", file=sys.stderr)
        return 1
    if row["execution_error"] or row["verification_issues"]:
        print("Smoke технически не пройден: ошибка выполнения поиска/проверки.", file=sys.stderr)
        return 1
    return 0


def run_live(root: Path, client_factory: Callable[[], Any] | None = None, reset: bool = False) -> int:
    try:
        scenarios, catalog = load_dataset(root)
    except EvalError as exc:
        print(f"Ошибка данных: {exc}", file=sys.stderr)
        return 2
    path = root / RESPONSES_REL
    if reset and path.exists():
        path.unlink()
    if not path.exists():
        print("Сначала выполните --smoke: сохранённый первый результат отсутствует.", file=sys.stderr)
        return 2
    try:
        data = validate_store(_read_json(path, "data/llm_responses.json"), scenarios)
    except EvalError as exc:
        print(f"Ошибка состояния замера: {exc}", file=sys.stderr)
        return 2
    if data["meta"].get("complete"):
        print("Прогон уже завершён; перезапись без явного запроса запрещена (используйте --reset).", file=sys.stderr)
        return 2
    first = scenarios[0]
    first_entry = data["cases"].get(first["id"])
    if first_entry is None:
        print("Сначала выполните --smoke: первый сценарий ещё не сохранён.", file=sys.stderr)
        return 2
    try:
        parse_response_text(first_entry["response_text"])
    except ExtractionError as exc:
        print(f"Сохранённый --smoke технически не пройден: {exc}", file=sys.stderr)
        return 1

    client = None
    for scenario in scenarios[1:]:
        sid = scenario["id"]
        if sid in data["cases"]:
            continue
        if client is None:
            try:
                client = _make_client(client_factory)
            except ConfigError as exc:
                print(f"Ошибка конфигурации: {exc}", file=sys.stderr)
                return 2
        try:
            response = client.complete(SYSTEM_PROMPT, scenario["text"])
        except LLMTransportError as exc:
            data["meta"]["complete"] = False
            try:
                atomic_save_json(path, data)
                write_report(root, scenarios, catalog, data, "live")
            except OSError:
                pass
            print(
                f"Прогон остановлен на сценарии {sid}: ошибка LLM ({exc.code}): {exc.message}. "
                "Замер отмечен незавершённым; успешные ответы сохранены для возобновления.",
                file=sys.stderr,
            )
            return 1
        data["cases"][sid] = build_case_entry(scenario, response)
        data["meta"]["complete"] = False
        try:
            atomic_save_json(path, data)
        except OSError:
            print(f"Не удалось сохранить результат сценария {sid}.", file=sys.stderr)
            return 2

    data["meta"]["complete"] = all(s["id"] in data["cases"] for s in scenarios)
    try:
        atomic_save_json(path, data)
        report_path = write_report(root, scenarios, catalog, data, "live")
    except OSError:
        print("Не удалось сохранить итоги замера.", file=sys.stderr)
        return 2
    rows = [evaluate_case(s, data["cases"].get(s["id"]), catalog) for s in scenarios]
    passed = sum(1 for row in rows if row["passed"])
    print(f"Live завершён: {_pct(passed, len(rows))}; отчёт: docs/results.md")
    return 0


def run_replay(root: Path) -> int:
    try:
        scenarios, catalog = load_dataset(root)
    except EvalError as exc:
        print(f"Ошибка данных: {exc}", file=sys.stderr)
        return 2
    path = root / RESPONSES_REL
    if not path.exists():
        print("Файл data/llm_responses.json отсутствует: запустите --smoke и --live для получения ответов.", file=sys.stderr)
        return 2
    try:
        data = validate_store(_read_json(path, "data/llm_responses.json"), scenarios)
        report_path = write_report(root, scenarios, catalog, data, "replay")
    except EvalError as exc:
        print(f"Ошибка состояния замера: {exc}", file=sys.stderr)
        return 2
    except OSError:
        print("Не удалось записать docs/results.md.", file=sys.stderr)
        return 2
    rows = [evaluate_case(s, data["cases"].get(s["id"]), catalog) for s in scenarios]
    passed = sum(1 for row in rows if row["passed"])
    complete = bool(data["meta"].get("complete")) and all(s["id"] in data["cases"] for s in scenarios)
    print(
        f"Replay: {_pct(passed, len(rows))}"
        + ("" if complete else " (прогон НЕПОЛНЫЙ)")
        + f"; отчёт: {report_path.relative_to(root).as_posix()}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Офлайн/живой замер извлечения профиля и поиска по каталогу.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true", help="Один реальный вызов на первом типичном сценарии.")
    group.add_argument("--live", action="store_true", help="Последовательный live-прогон до 20 сценариев с возобновлением.")
    group.add_argument("--replay", action="store_true", help="Повторная оценка сохранённых ответов без сети и ключа.")
    parser.add_argument("--reset", action="store_true", help="Явно сбросить сохранённый прогон (только с --smoke/--live).")
    args = parser.parse_args(argv)
    root = Path.cwd()
    if args.replay:
        if args.reset:
            print("--reset не применяется к --replay.", file=sys.stderr)
            return 2
        return run_replay(root)
    if args.smoke:
        return run_smoke(root, reset=args.reset)
    return run_live(root, reset=args.reset)


if __name__ == "__main__":
    raise SystemExit(main())
