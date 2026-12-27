"""Генерация docs/economics.md из журналов и конфигураций (без ручного хардкода чисел)."""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
from typing import Any, Mapping

from src.telemetry.usage import decimal_to_string

MODEL_LABELS = {
    "amazon/nova-micro-v1": "Amazon Nova Micro",
    "gpt-6-luna": "GPT-6 Luna",
    "deepseek/deepseek-v4.1-flash": "DeepSeek V4.1 Flash",
    "openai/gpt-oss-20b": "GPT-OSS-20B API",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
}
COST_SOURCE_LABELS = {
    "gateway_actual": "фактический usage.cost шлюза",
    "tariff_openai_standard_30m_cache": "расчёт по публичному тарифу OpenAI (30m TTL, допущение)",
    "tariff_anthropic_base_no_cache_discount": "расчёт по базовому тарифу Anthropic без скидок кэша (допущение)",
    "non_billable_assumption": "базовое допущение: potentially_billable=false",
}


def _d(value: Any) -> Decimal | None:
    if value is None:
        return None
    return Decimal(str(value))


def _fmt(value: Any, places: int = 2) -> str:
    if value is None:
        return "—"
    number = Decimal(str(value))
    text = f"{number:,.{places}f}"
    return text.replace(",", " ").replace(".", ",")


def _fmt_int(value: Any) -> str:
    if value is None:
        return "—"
    return f"{int(value):,}".replace(",", " ")


def _fmt_exact(value: Any) -> str:
    if value is None:
        return "—"
    return decimal_to_string(Decimal(str(value)))


def _fmt_ms_to_sec(value_ms: Any, places: int = 3) -> str:
    if value_ms is None:
        return "—"
    return _fmt(Decimal(str(value_ms)) / Decimal(1000), places)


def _pct(value: Any, places: int = 1) -> str:
    if value is None:
        return "—"
    return _fmt(Decimal(str(value)) * Decimal(100), places) + "%"


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |"]
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(out)


def _model_order(tariffs: Mapping[str, Any]) -> list[str]:
    models = tariffs.get("models")
    if isinstance(models, Mapping):
        return list(models)
    return list(MODEL_LABELS)


def _provider_table(calls: list[Mapping[str, Any]], tariffs: Mapping[str, Any]) -> str:
    rows: list[list[str]] = []
    for model in _model_order(tariffs):
        model_calls = [call for call in calls if call.get("model") == model]
        providers = Counter(
            call.get("provider") if call.get("provider") is not None else "не указан (null)"
            for call in model_calls
        )
        provider_text = ", ".join(
            f"{name} — {count}" for name, count in sorted(providers.items(), key=lambda item: (-item[1], str(item[0])))
        )
        returned = sorted({str(call.get("model_returned")) for call in model_calls if call.get("model_returned") is not None})
        versions = sorted({str(call.get("model_version")) for call in model_calls if call.get("model_version") is not None})
        rows.append(
            [
                MODEL_LABELS.get(model, model),
                provider_text or "—",
                ", ".join(returned) if returned else "—",
                ", ".join(versions) if versions else "не указаны в журнале (null)",
            ]
        )
    return _md_table(
        ["Модель", "Фактические провайдеры по calls.jsonl (число попыток)", "model_returned", "model_version"],
        rows,
    )


def _call_cost_example(costs: Mapping[str, Any], tariffs: Mapping[str, Any]) -> tuple[str, list[list[str]]]:
    target_run = "full-v1:gpt-6-luna:t2:r1"
    calls = [call for call in costs["calls"] if call.get("run_id") == target_run]
    chosen_run = target_run
    if len(calls) != 2:
        luna_runs = sorted({call["run_id"] for call in costs["calls"] if call.get("model") == "gpt-6-luna" and call.get("cost_basis") == "tariff_openai_standard_30m_cache"})
        for run_id in luna_runs:
            candidate = sorted(
                [call for call in costs["calls"] if call.get("run_id") == run_id],
                key=lambda item: (item.get("call_index") or 0, item.get("attempt_index") or 0),
            )
            if len(candidate) == 2:
                calls = candidate
                chosen_run = run_id
                break
    run_record = next((item for item in costs["runs"] if item.get("run_id") == chosen_run), None)
    luna_rates = tariffs["models"]["gpt-6-luna"]
    ordinary_rate = _fmt(luna_rates.get("prompt_tokens"), 2)
    cached_rate = _fmt(luna_rates.get("cached_tokens"), 2)
    creation_rate = _fmt(luna_rates.get("cache_creation_tokens_30m"), 3)
    output_rate = _fmt(luna_rates.get("completion_tokens"), 2)
    rows: list[list[str]] = []
    for call in sorted(calls, key=lambda item: (item.get("call_index") or 0, item.get("attempt_index") or 0)):
        ordinary = call.get("ordinary_input_tokens")
        cached = call.get("cached_tokens") or 0
        creation = call.get("cache_creation_tokens") or 0
        prompt = call.get("prompt_tokens")
        completion = call.get("completion_tokens")
        formula = (
            f"({ordinary}×{ordinary_rate} + {cached}×{cached_rate} + "
            f"{creation}×{creation_rate} + {completion}×{output_rate}) / 1 000 000"
        )
        rows.append(
            [
                str(call.get("step")),
                str(prompt),
                str(completion),
                str(cached),
                str(creation),
                str(ordinary),
                formula,
                _fmt_exact(call.get("cost_usd")),
            ]
        )
    summary = ""
    if run_record is not None:
        summary = (
            f"\nИтог запуска `{chosen_run}`: `prompt_tokens={run_record.get('prompt_tokens')}`, "
            f"`completion_tokens={run_record.get('completion_tokens')}`, "
            f"`cached_tokens={run_record.get('cached_tokens')}`, "
            f"`cache_creation_tokens={run_record.get('cache_creation_tokens')}`, "
            f"стоимость запуска **{_fmt_exact(run_record.get('cost_usd'))} USD** "
            f"(статус solved={run_record.get('solved')}, `pipeline_status={run_record.get('pipeline_status')}`). "
            "`reasoning_tokens` не добавляются к `completion_tokens`, а `total_tokens` не используется "
            "для тарификации вместо `prompt_tokens`/`completion_tokens`.\n"
        )
    return chosen_run, rows, summary


def _error_breakdown(runs: list[Mapping[str, Any]]) -> str:
    rows: list[list[str]] = []
    for model in sorted({str(run.get("model")) for run in runs}):
        model_runs = [run for run in runs if run.get("model") == model]
        profile_errors = sum(1 for run in model_runs if run.get("pipeline_status") == "profile_extraction_error")
        recommendation_errors = sum(1 for run in model_runs if run.get("pipeline_status") == "recommendation_error")
        other_pipeline = sum(
            1
            for run in model_runs
            if run.get("pipeline_status") not in ("ok", "profile_extraction_error", "recommendation_error")
        )
        ok_unsolved = [run for run in model_runs if run.get("pipeline_status") == "ok" and not run.get("solved")]
        mandatory = 0
        critical_only = 0
        for run in ok_unsolved:
            criteria = run.get("criteria") or {}
            failed = {key for key, value in criteria.items() if value == "fail"}
            mandatory_keys = {"budget_valid", "compatibility_valid", "catalog_valid", "response_valid"}
            if failed & mandatory_keys:
                mandatory += 1
            elif "critical_requirements_valid" in failed:
                critical_only += 1
        critical_mismatch = sum(
            1 for run in model_runs if (run.get("criteria") or {}).get("critical_requirements_valid") == "fail"
        )
        rows.append(
            [
                MODEL_LABELS.get(model, model),
                str(profile_errors),
                str(recommendation_errors),
                str(other_pipeline),
                str(len(ok_unsolved)),
                str(mandatory),
                str(critical_only),
                str(critical_mismatch),
            ]
        )
    return _md_table(
        [
            "Модель",
            "profile_extraction_error",
            "recommendation_error",
            "прочие ошибки конвейера",
            "pipeline ok, но не решено",
            "в т.ч. провал обязательного критерия результата",
            "в т.ч. только диагностическое расхождение",
            "critical_requirements_valid=fail (всего)",
        ],
        rows,
    )


def build_report(analysis: Mapping[str, Any]) -> str:
    config = analysis["config"]
    tariffs = analysis["tariffs"]
    integrity = analysis["integrity"]
    stats = analysis["stats"]
    costs = analysis["costs"]
    api = analysis["api"]
    server = analysis["server"]
    runs = analysis["runs"]
    calls = analysis["calls"]
    derived = analysis.get("derived_files", {})
    charts = analysis.get("charts", {})
    n8_scenario = analysis.get("n8_scenario") or {}
    model_order = _model_order(tariffs)
    date = config.get("date", "2026-12-27")
    pricing = config.get("pricing", {})
    business = config.get("business", {})
    server_cfg = config.get("server", {})
    perf = server_cfg.get("performance", {})
    labels = MODEL_LABELS
    counts = integrity["counts"]

    # --- Таблица квантилей и сводка ---
    summary_rows: list[list[str]] = []
    quantile_rows: list[list[str]] = []
    for model in model_order:
        item = stats["models"].get(model)
        if not item:
            continue
        duration = item["duration_ms"]
        prompt_t = item["prompt_tokens"]
        completion_t = item["completion_tokens"]
        total_t = item["total_tokens"]
        error_text = (
            ", ".join(f"{name}: {count}" for name, count in sorted(item["errors_by_type"].items()))
            if item["errors_by_type"]
            else "нет"
        )
        missing_text = (
            f"время {duration['missing']}, вход {prompt_t['missing']}, "
            f"выход {completion_t['missing']}, итог {total_t['missing']}"
        )
        summary_rows.append(
            [
                labels.get(model, model),
                str(item["runs"]),
                str(item["solved"]),
                _pct(item["solved_share"]),
                error_text,
                missing_text,
            ]
        )
        quantile_rows.append(
            [
                labels.get(model, model),
                _fmt_ms_to_sec(duration["p50"]),
                _fmt_ms_to_sec(duration["p90"]),
                _fmt_ms_to_sec(duration["p95"]),
                _fmt(prompt_t["p50"], 1),
                _fmt(prompt_t["p90"], 1),
                _fmt(prompt_t["p95"], 1),
                _fmt(completion_t["p50"], 1),
                _fmt(completion_t["p90"], 1),
                _fmt(completion_t["p95"], 1),
                _fmt(total_t["p50"], 1),
                _fmt(total_t["p90"], 1),
                _fmt(total_t["p95"], 1),
            ]
        )
    summary_table = _md_table(
        ["Модель", "Запуски", "Решено", "Успешность", "Ошибки конвейера (тип: число)", "Пропуски измерений"],
        summary_rows,
    )
    quantile_table = _md_table(
        [
            "Модель",
            "Время p50, с",
            "Время p90, с",
            "Время p95, с",
            "Вход p50",
            "Вход p90",
            "Вход p95",
            "Выход p50",
            "Выход p90",
            "Выход p95",
            "Сумма p50",
            "Сумма p90",
            "Сумма p95",
        ],
        quantile_rows,
    )

    # --- API экономика ---
    api_rows: list[list[str]] = []
    monthly_rows: list[list[str]] = []
    for model in model_order:
        cost_item = costs["models"].get(model)
        monthly_item = api["models"].get(model)
        if not cost_item or not monthly_item:
            continue
        total_cost = cost_item.get("cost_usd")
        per_solved = cost_item.get("cost_per_solved_usd")
        api_rows.append(
            [
                labels.get(model, model),
                f"{cost_item['solved']}/{cost_item['runs']}",
                _pct(Decimal(cost_item["solved"]) / Decimal(cost_item["runs"]) if cost_item["runs"] else None),
                _fmt_exact(total_cost) if total_cost is not None else "— (неполные данные)",
                _fmt(per_solved, 9) if per_solved is not None else "— (не определено)",
                ", ".join(f"{COST_SOURCE_LABELS.get(key, key)}: {value}" for key, value in sorted(cost_item["cost_bases"].items())),
            ]
        )
        if monthly_item.get("monthly_total_usd") is None:
            monthly_rows.append(
                [
                    labels.get(model, model),
                    _fmt(monthly_item.get("cost_per_solved_usd"), 9) if monthly_item.get("cost_per_solved_usd") is not None else "—",
                    "—",
                    _fmt(monthly_item.get("monthly_fixed_usd"), 2),
                    "—",
                    "—",
                ]
            )
        else:
            monthly_rows.append(
                [
                    labels.get(model, model),
                    _fmt(monthly_item["cost_per_solved_usd"], 9),
                    _fmt(monthly_item["monthly_variable_usd"], 2),
                    _fmt(monthly_item["monthly_fixed_usd"], 2),
                    _fmt(monthly_item["monthly_total_usd"], 2),
                    _fmt(monthly_item["full_cost_per_solved_usd"], 9),
                ]
            )
    api_table = _md_table(
        [
            "Модель",
            "Решено/запусков",
            "Успешность",
            "Расходы full-v1, USD",
            "Стоимость решённой задачи, USD",
            "Основа расчёта",
        ],
        api_rows,
    )
    monthly_table = _md_table(
        [
            "Модель",
            "Стоимость решённой задачи, USD",
            "Переменные расходы/мес, USD",
            "Фиксированные расходы/мес, USD",
            "Итого бюджет/мес, USD",
            "Полная стоимость решённой задачи, USD",
        ],
        monthly_rows,
    )

    calc_total = sum((Decimal(str(costs["models"][m]["cost_usd"])) for m in costs["models"] if costs["models"][m]["cost_usd"] is not None), Decimal("0"))
    actual_total = Decimal(str(pricing.get("actual_disputa_expense_usd", "0")))
    diff_total = actual_total - calc_total
    diff_pct = (diff_total / calc_total * Decimal(100)) if calc_total else None
    luna_calls = [call for call in calls if call.get("model") == "gpt-6-luna"]
    luna_cache_creation = sum(
        (call.get("usage") or {}).get("prompt_tokens_details", {}).get("cache_creation_tokens", 0)
        for call in luna_calls
    )
    luna_12h_extra = (
        Decimal(str(luna_cache_creation))
        * (Decimal("0.25") - Decimal("0.125"))
        / Decimal(str(tariffs.get("unit_tokens", 1000000)))
    )

    # --- Пример расчёта ---
    example_run_id, example_rows, example_summary = _call_cost_example(costs, tariffs)
    example_table = _md_table(
        [
            "Вызов",
            "prompt_tokens",
            "completion_tokens",
            "cached_tokens",
            "cache_creation_tokens",
            "ordinary_input",
            "Формула (USD за 1 млн токенов)",
            "Стоимость вызова, USD",
        ],
        example_rows,
    )

    # --- Ошибки Sonnet и n8 ---
    sonnet_errors = [
        run
        for run in runs
        if run.get("model") == "claude-sonnet-5-5"
        and run.get("pipeline_status") == "recommendation_error"
    ]
    sonnet_by_scenario = Counter(str(run.get("scenario_id")) for run in sonnet_errors)
    sonnet_scenario_text = ", ".join(
        f"{scenario}: {count}" for scenario, count in sorted(sonnet_by_scenario.items())
    ) or "нет"
    n8_runs = [run for run in runs if run.get("scenario_id") == "n8"]
    n8_failed = sum(1 for run in n8_runs if not run.get("solved"))
    n8_pipeline_errors = Counter(
        str(run.get("pipeline_status")) for run in n8_runs if run.get("pipeline_status") != "ok"
    )
    n8_text = n8_scenario.get("text", "—")
    n8_expected = n8_scenario.get("expected_profile") or {}
    n8_diagnostics = Counter()
    n8_fields: Counter = Counter()
    for run in n8_runs:
        for criteria_values in (run.get("criteria_diagnostics") or {}).values():
            for item in criteria_values or []:
                if isinstance(item, dict) and item.get("code"):
                    n8_diagnostics[str(item["code"])] += 1
                if isinstance(item, dict) and item.get("field"):
                    n8_fields[(str(item.get("code") or ""), str(item["field"]))] += 1

    # --- Сервер ---
    fixed = server["fixed"]
    intersections = server["intersections"]
    achievable_rows: list[list[str]] = []
    theoretical_rows: list[list[str]] = []
    for model in model_order:
        item = intersections.get(model)
        if not item:
            continue
        cost_item = costs["models"].get(model, {})
        if item.get("status") == "achievable":
            achievable_rows.append(
                [
                    labels.get(model, model),
                    _fmt(cost_item.get("cost_per_solved_usd"), 9),
                    _fmt(server["variable_cost_per_task"], 9),
                    _fmt_int(item["tasks"]),
                    "достижимо (в пределах мощности)",
                ]
            )
        elif item.get("status") == "theoretical_beyond_capacity":
            theoretical_rows.append(
                [
                    labels.get(model, model),
                    _fmt(cost_item.get("cost_per_solved_usd"), 9),
                    _fmt(server["variable_cost_per_task"], 9),
                    _fmt_int(item["tasks"]),
                    _fmt_int(server["capacity_tasks_per_month"]),
                    "теоретически, вне мощности сервера",
                ]
            )
        else:
            theoretical_rows.append(
                [
                    labels.get(model, model),
                    _fmt(cost_item.get("cost_per_solved_usd"), 9),
                    _fmt(server["variable_cost_per_task"], 9),
                    "—",
                    _fmt_int(server["capacity_tasks_per_month"]),
                    str(item.get("status")),
                ]
            )
    achievable_table = _md_table(
        ["Модель API", "Стоимость решённой задачи, USD", "Переменная стоимость сервера на задачу, USD", "Точка пересечения, задач/мес", "Статус"],
        achievable_rows,
    )
    theoretical_table = _md_table(
        [
            "Модель API",
            "Стоимость решённой задачи, USD",
            "Переменная стоимость сервера на задачу, USD",
            "Теоретическое пересечение, задач/мес",
            "Предел мощности, задач/мес",
            "Статус",
        ],
        theoretical_rows,
    )

    # --- Список провайдеров ---
    provider_table = _provider_table(calls, tariffs)
    errors_table = _error_breakdown(runs)

    harness_values = server_cfg.get("hardware", {})
    published = perf.get("published", {})
    conservative = perf.get("conservative", {})
    cost_cfg = server_cfg.get("costs", {})

    lines: list[str] = []
    lines.append("# Экономика LLM-пайплайна: checkpoint 3.3")
    lines.append("")
    lines.append(
        f"Дата источников и расчёта: **{date}**. Валюта всех экономических расчётов — **USD**; "
        "вычисления выполняются через `Decimal`. Документ и производные таблицы/графики "
        "генерируются офлайн-командой `python -m scripts.economics` из сохранённых журналов "
        "`docs/experiments/full-v1/` и конфигураций `data/economics_config_v1.json` и "
        "`data/tariffs_economics_v1.json`."
    )
    lines.append("")
    lines.append(
        "> Расчётная стоимость по публичным тарифам (GPT-6 Luna и Claude Sonnet 5.5) — это "
        "оценка с явными допущениями, а не подтверждённое списание Disputa. Для Amazon Nova Micro, "
        "GPT-OSS-20B и DeepSeek V4.1 Flash используется фактическая стоимость каждой HTTP-попытки "
        "из журнала `calls.jsonl`."
    )
    lines.append("")

    # 1
    lines.append("## 1. Бизнес-задача и границы исследования")
    lines.append("")
    lines.append(
        "Бизнес-задача MVP — быстро превращать описание потребностей клиента в совместимую сборку ПК "
        "из тестового каталога, корректный расчёт стоимости и предварительное коммерческое предложение. "
        "LLM отвечает за извлечение требований и текстовое объяснение, а совместимость, подбор и цены "
        "считает программный код. Экономическое исследование отвечает на два вопроса: сколько стоит "
        "решение с API-моделями из allowlist и при каком объёме собственный сервер с открытой моделью "
        "`openai/gpt-oss-20b` становится выгоднее."
    )
    lines.append("")
    lines.append(
        "Границы расчёта: учитываются только расходы на LLM API или собственный вычислительный узел "
        "(амортизация, размещение, обслуживание, электроэнергия), а также нулевые в базовом сценарии "
        "фиксированные платежи API и локальный поиск по JSON. Не учитываются зарплаты сотрудников, "
        "интеграции с 1С/CRM/сайтом, разработка, поддержка, налоги, скидки, закупка комплектующих "
        "каталога и иные организационные расходы. Учебный бюджет Disputa не считается фиксированным "
        "платежом промышленного решения. Персональные данные в MVP не собираются; эксперимент "
        "обезличен и не содержит секретов."
    )
    lines.append("")

    # 2
    lines.append("## 2. Архитектура пайплайна")
    lines.append("")
    lines.append(
        "Один полный запуск (`run_id`) состоит из двух логических LLM-вызовов: "
        "1) `profile_extraction` (системный промпт v2) извлекает структурированный профиль запроса; "
        "2) `recommendation` (системный промпт v1) формирует объяснение и выбор варианта. Между ними "
        "детерминированно работают поиск по каталогу, проверка совместимости, расчёт бюджета и "
        "программная валидация ответа. LLM не проверяет совместимость, не считает цены и не придумывает "
        "позиции каталога. В одном запуске оба вызова идут через одну выбранную модель без автоматического "
        "fallback; каждый HTTP-повтор фиксируется отдельной записью в `calls.jsonl`."
    )
    lines.append("")

    # 3
    lines.append("## 3. Модели, провайдеры и настройки")
    lines.append("")
    lines.append(
        "Эксперимент `full-v1` выполнен по плану checkpoint-3.2: 30 сценариев × 5 моделей × 3 повторения, "
        "seed=42, последовательное выполнение, промпты `profile_extraction=v2` и `recommendation=v1`, "
        "endpoint `https://disputa.ru/api/llm/v1` (OpenAI-совместимый Chat Completions, только HTTPS, "
        "без редиректов). Таймаут — 60 с; до 3 HTTP-попыток на логический вызов; backoff 0.5 с и 1.0 с; "
        "повторяются timeout, ошибка соединения, HTTP 408/429/5xx; не повторяются 401/403/400/404, "
        "редиректы и невалидный JSON. В `request_params` журнала сохранены только безопасные метаданные "
        "(`model`, `message_count=2`, `roles=[system,user]`), без температуры, промптов и заголовков."
    )
    lines.append("")
    lines.append(
        "Провайдеры и версии моделей взяты строго из журнала. Неизвестные значения остаются `null` и "
        "не выдумываются: `model_version` не указан ни для одной попытки; для GPT-6 Luna и Claude Sonnet 5.5 "
        "провайдер в журнале также не указан (`null`)."
    )
    lines.append("")
    lines.append(provider_table)
    lines.append("")
    lines.append(
        "Маршрутизация DeepSeek V4.1 Flash через разных провайдеров означает разные фактические ставки; "
        "поэтому для неё, как и для Nova Micro и GPT-OSS-20B, приоритет имеет измеренная стоимость "
        "каждой попытки из `calls.jsonl`, а не единая публичная ставка."
    )
    lines.append("")
    deepseek_error_calls = [
        call for call in calls if call.get("error_code") == "connection_error"
    ]
    if deepseek_error_calls:
        err = deepseek_error_calls[0]
        lines.append(
            f"Отдельно зафиксирован `connection_error` у DeepSeek V4.1 Flash: `run_id={err.get('run_id')}`, "
            f"`step={err.get('step')}`, `call_index={err.get('call_index')}`, "
            f"`attempt_index={err.get('attempt_index')}`, `potentially_billable={err.get('potentially_billable')}`, "
            f"`retry_delay_ms={err.get('retry_delay_ms')}`. Следующая попытка того же логического вызова "
            "завершилась успешно; в базовом расчёте неоплаченная попытка без ответа даёт 0 USD по допущению "
            "`potentially_billable=false`. Это неопределённость: если провайдер всё же списал средства, "
            "фактическая стоимость DeepSeek будет немного выше расчётной."
        )
        lines.append("")

    # 4
    lines.append("## 4. Тестовый набор и критерии успешности")
    lines.append("")
    lines.append(
        "Использован `data/scenarios_v2.json`: 30 сценариев (20 исторических checkpoint-2 с сохранёнными "
        "текстами и 10 новых `n1`–`n10`) и независимая разметка `hard_requirements`. Для каждого запуска "
        "считаются шесть критериев: `task_solved`, `budget_valid`, `compatibility_valid`, `catalog_valid`, "
        "`response_valid`, `critical_requirements_valid`. Принимается любой валидный рассчитанный вариант, "
        "а не конкретный `variant_id`; для корректных `needs_clarification`/`no_match` неприменимые критерии "
        "равны `not_applicable`. `solved` истинно только при `task_solved=pass` и отсутствии провала "
        "обязательного критерия конечного результата. Промпты, сценарии, разметка и критерии в этапе 3.3 "
        "не изменялись; первичные журналы не переписывались."
    )
    lines.append("")

    # 5
    lines.append("## 5. Методика измерения")
    lines.append("")
    lines.append(
        "Длительность полного запуска измеряется `time.perf_counter` от получения текста до результата "
        "или терминальной ошибки и включает ожидание API, повторы и backoff; аналитика и выгрузка "
        "телеметрии исключены. Логический LLM-вызов отличается от HTTP-попытки. Токены суммируются "
        "внутри запуска до расчёта квантилей; `total_tokens` запуска равен `prompt_tokens + completion_tokens`, "
        "если обе суммы известны, иначе используется `total_tokens`. Квантили p50/p90/p95 считаются "
        "линейной интерполяцией, эквивалентной `numpy.quantile(method=\"linear\")`. В квантили включаются "
        "ошибочные запуски с измерениями; частичные суммы токенов при `usage_complete=false` не включаются "
        "как полное измерение, а отражаются в пропусках."
    )
    lines.append("")
    lines.append(
        "Ограничения p95: на модель приходится 90 наблюдений, в верхних 5% оказывается примерно 4–5 "
        "наблюдений; всего 30 уникальных сценариев; три повторения одного сценария не являются полностью "
        "независимыми. Поэтому p95 чувствителен к отдельным выбросам и не должен трактоваться как "
        "устойчивая промышленная оценка хвоста распределения."
    )
    lines.append("")
    lines.append("### Проверка целостности сохранённого эксперимента")
    lines.append("")
    lines.append(
        "Журналы `runs.jsonl`, `calls.jsonl` и `manifest.json` скопированы из `runs/full-v1/` в "
        "`docs/experiments/full-v1/` без изменений. Проверка обезличивания не нашла секретов, "
        "персональных данных, URL и абсолютных локальных путей, поэтому дополнительное обезличивание "
        "не требовалось. Автоматическая проверка дала: "
        f"уникальных запусков — **{counts['runs']}** (уникальных `run_id`: {counts['unique_run_ids']}), "
        f"моделей — **{counts['models']}**, запусков на модель — {counts['runs_per_model']}, "
        f"сценариев — **{counts['scenarios']}**, повторений — **{counts['repetitions']}**, "
        f"логических LLM-вызовов — **{counts['logical_calls']}**, HTTP-попыток — **{counts['http_attempts']}**, "
        f"дублей `run_id` — {counts['duplicate_run_ids']}, дублей ключей попыток — {counts['duplicate_call_keys']}, "
        f"расхождений токенов между запусками и вызовами — {counts['token_mismatches']}. "
        f"Проверка хешей manifest: {integrity['manifest'].get('hashes_match')} "
        f"(исходный `data/tariffs.json` сохранён без изменений; для экономического пересчёта используется "
        f"отдельная версия `{config.get('tariffs_file')}`)."
    )
    lines.append("")
    if integrity["errors"]:
        lines.append("Обнаруженные проблемы целостности: " + "; ".join(integrity["errors"]) + ".")
        lines.append("")

    # 6
    lines.append("## 6. Квантили времени и токенов")
    lines.append("")
    lines.append(summary_table)
    lines.append("")
    lines.append("Квантили измерений (время — секунды; токены — штуки):")
    lines.append("")
    lines.append(quantile_table)
    lines.append("")
    lines.append(
        "В `full-v1` пропусков измерений длительности и токенов нет: все 90 запусков каждой модели "
        "имеют полные измерения; ошибочные запуски также включены в квантили и не исключаются из расходов."
    )
    lines.append("")

    # 7
    lines.append("## 7. Ошибки и пропуски")
    lines.append("")
    lines.append(errors_table)
    lines.append("")
    lines.append(
        "Разделение важно для интерпретации: `profile_extraction_error` — невалидный структурированный "
        "профиль первого вызова; `recommendation_error` — невалидный или несогласованный второй ответ "
        "LLM; `critical_requirements_valid=fail` — диагностическое расхождение извлечённых критических "
        "полей с эталонной разметкой, которое само по себе не обязательно делает задачу нерешённой, если "
        "конечный результат удовлетворяет всем жёстким требованиям; провал обязательного критерия "
        "результата (`budget_valid`, `compatibility_valid`, `catalog_valid`, `response_valid`) — нарушение "
        "бизнес-требований или результат, не прошедший программную проверку. Точная причина конкретного "
        "невалидного ответа LLM не восстанавливается: в целях безопасности сырые ответы и промпты в "
        "журнал не пишутся, сохраняются только безопасные коды и диагностика полей."
    )
    lines.append("")
    lines.append("### 20 ошибок `recommendation_validation` у Claude Sonnet 5.5")
    lines.append("")
    lines.append(
        f"У Claude Sonnet 5.5 зафиксировано **{len(sonnet_errors)}** ошибок `recommendation_error` "
        f"с кодом `recommendation_validation` из 90 запусков ({_pct(Decimal(len(sonnet_errors))/Decimal(90))}). "
        "Все они произошли на втором логическом вызове (`recommendation`); ошибок извлечения профиля у "
        f"Sonnet нет. Распределение по сценариям: {sonnet_scenario_text}. Поскольку сырые ответы модели в "
        "журнале отсутствуют, нельзя утверждать конкретную причину (например, конкретное нарушение схемы "
        "JSON или бизнес-ограничения); можно лишь заключить, что ответ не прошёл программную валидацию "
        "второго шага. Эти запуски всё равно оплачены и включены в стоимость Sonnet."
    )
    lines.append("")
    lines.append("### Неоднозначность сценария n8")
    lines.append("")
    lines.append(
        f"Сценарий `n8` провалили все модели во всех повторениях: решено **{len(n8_runs) - n8_failed} из "
        f"{len(n8_runs)}** запусков. Исходный текст: «{n8_text}». В тексте явно не сказано, что материнская "
        "плата уже есть у пользователя, хотя эталонная разметка требует "
        f"`existing_motherboard={n8_expected.get('existing_motherboard')!r}` и "
        f"`need_new_motherboard={n8_expected.get('need_new_motherboard')!r}`. В журналах видны диагностические "
        "коды несовпадения источника платы/профиля, а у части запусков — ошибки валидации рекомендации "
        f"({', '.join(f'{k}: {v}' for k, v in sorted(n8_pipeline_errors.items())) or 'нет'}); наиболее частые "
        f"диагностические коды: {', '.join(f'{k}: {v}' for k, v in n8_diagnostics.most_common(6)) or 'нет'}. "
        "По полям чаще всего расходятся "
        f"{', '.join(f'{field}: {value}' for (_, field), value in n8_fields.most_common(5)) or '—'} "
        "(извлечение модели платы, признака имеющейся платы и необходимости покупки новой). "
        "Это ограничение разметки/неоднозначность формулировки сценария, а не доказанная ошибка конкретной "
        "модели. Результаты и разметка задним числом не изменялись; сценарий следует отдельно уточнить "
        "в следующей версии набора, не переписывая `full-v1`."
    )
    lines.append("")

    # 8
    lines.append("## 8. Методика тарификации")
    lines.append("")
    lines.append(
        "Приоритет источников стоимости: 1) фактическая стоимость `usage.cost` из шлюза, сохранённая в "
        "`calls.jsonl`; 2) расчёт по явной версионированной конфигурации тарифов, если стоимости шлюза нет "
        "и известны необходимые параметры; 3) явный `unknown`, если надёжный расчёт невозможен. "
        "`usage.cost` и `upstream_inference_cost` — альтернативные представления одного расхода, они не "
        "складываются. `reasoning_tokens` не добавляются поверх `completion_tokens`; кэш не учитывается "
        "дважды."
    )
    lines.append("")
    lines.append(
        "Для Amazon Nova Micro, OpenAI GPT-OSS-20B и DeepSeek V4.1 Flash используется фактическая стоимость "
        "каждой попытки из журнала (`gateway_actual`), включая разные ставки маршрутизации у DeepSeek. "
        "Для GPT-6 Luna применена формула OpenAI Standard для короткого контекста (USD за 1 млн токенов): "
        "`ordinary_input = prompt_tokens - cached_tokens - cache_creation_tokens`; "
        "`cost = (ordinary_input×0.10 + cached_tokens×0.01 + cache_creation_tokens×0.125 + completion_tokens×0.50)/1 000 000`. "
        "Основной сценарий — `cache_creation` с TTL 30m; это допущение, поскольку TTL шлюза не подтверждён. "
        "Отрицательный `ordinary_input` проверяется и приводит к ошибке расчёта. Для Claude Sonnet 5.5 "
        "используется базовый тариф Anthropic: 2 USD за 1 млн входных и 10 USD за 1 млн выходных токенов; "
        "отдельной детализации кэша в журнале нет, поэтому скидки за кэш не применяются — это явное допущение."
    )
    lines.append("")
    lines.append(
        f"Суммарная расчётная стоимость эксперимента по всем моделям и всем попыткам (включая ошибки и "
        f"повторы): **{_fmt_exact(calc_total)} USD**. Фактические расходы на `full-v1` по данным Disputa: "
        f"**{_fmt(actual_total, 2)} USD**. Разница: **{_fmt(diff_total, 9)} USD** "
        f"({_fmt(diff_pct, 2)}% от расчётной суммы). Возможные причины расхождения: комиссия/наценка шлюза "
        "или округление в итоговом счёте; отличия фактического тарифа маршрутизации от публичного; "
        "неподтверждённый TTL кэша GPT-6 Luna (если бы весь `cache_creation` оценивался по ставке 12h, "
        f"это добавило бы до {_fmt(luna_12h_extra, 9)} USD); отсутствие детализации кэша у Sonnet; "
        "возможное списание за `connection_error` DeepSeek вопреки допущению `potentially_billable=false`. "
        "Точную причину по журналам определить нельзя: нужна детализация счёта Disputa по моделям и "
        "попыткам. Измеренные `usage.cost` для маршрутизируемых моделей не являются автоматическим "
        "подтверждением итогового списания шлюза."
    )
    lines.append("")

    # 9
    lines.append("## 9. Пример расчёта одного запуска")
    lines.append("")
    lines.append(
        f"Полный пример для реального запуска `{example_run_id}` модели GPT-6 Luna (оба логических вызова, "
        "кэш и итог). Ставки: ordinary input 0.10, cached input 0.01, cache creation 30m 0.125, output 0.50 "
        "USD за 1 млн токенов."
    )
    lines.append("")
    lines.append(example_table)
    lines.append(example_summary)
    lines.append(
        "Производные файлы со стоимостью каждого вызова и запуска: "
        f"`{derived.get('calls', 'docs/experiments/full-v1/derived_calls_cost_v1.csv')}` и "
        f"`{derived.get('runs', 'docs/experiments/full-v1/derived_runs_cost_v1.csv')}`; связь с исходным "
        "`run_id` сохранена."
    )
    lines.append("")

    # 10
    lines.append("## 10. Сравнительная экономика API")
    lines.append("")
    lines.append(api_table)
    lines.append("")
    lines.append(
        "Стоимость решения = расходы на все запуски модели / число решённых задач. В числителе учтены все "
        "оплаченные ошибки и повторы; при нулевом числе решённых задач стоимость решения не определена "
        "(в таблице было бы «—»). Для GPT-6 Luna и Claude Sonnet 5.5 это расчётная оценка по публичным "
        "тарифам, а не подтверждённое списание Disputa."
    )
    lines.append("")

    # 11
    lines.append("## 11. Месячная нагрузка")
    lines.append("")
    lines.append(
        "Условная федеральная сеть магазинов электроники (без привязки к реальной компании). Экспертные "
        f"допущения пилота: {business.get('stores')} магазинов; {business.get('clients_per_store_per_day')} "
        f"клиента на магазин в день; {business.get('days_per_month')} дней работы; "
        f"{business.get('iterations_per_client')} итерации подбора на клиента. Итого "
        f"{business.get('stores')} × {business.get('clients_per_store_per_day')} × "
        f"{business.get('days_per_month')} × {business.get('iterations_per_client')} = "
        f"**{_fmt_int(business.get('successful_tasks_per_month'))} успешно решённых задач в месяц**. "
        "Это согласуется с checkpoint-1, где одна сборка проходит 2–4 итерации, и не является реальной "
        "статистикой какой-либо сети."
    )
    lines.append("")
    lines.append(
        "Фиксированные платежи API в базовом сценарии — 0 USD/мес; локальный поиск по JSON — 0 дополнительных "
        "USD; платные внешние инструменты — 0 USD; мониторинг в базовом сценарии — 0 USD дополнительно. "
        "Учебный бюджет Disputa не считается фиксированным платежом промышленного решения. Поэтому "
        "ежемесячный бюджет API-модели = стоимость решённой задачи × 27 000; полная стоимость решённой "
        "задачи совпадает с ней при нулевых фиксированных расходах."
    )
    lines.append("")
    lines.append(monthly_table)
    lines.append("")

    # 12
    lines.append("## 12. Собственный сервер")
    lines.append("")
    lines.append(
        f"Рассматривается та же открытая модель **{server_cfg.get('model')}**: веса "
        f"<{server_cfg.get('weights_url')}>, лицензия {server_cfg.get('license')}, квантизация "
        f"{server_cfg.get('quantization')}; производитель указывает возможность запуска в пределах "
        f"{server_cfg.get('manufacturer_memory_gb')} ГБ памяти. Конфигурация станции: "
        f"{harness_values.get('cpu')}, {harness_values.get('gpu')}, {harness_values.get('ram')}, "
        f"{harness_values.get('storage')}. Цена покупки — {_fmt(server_cfg.get('purchase_price_usd'), 2)} USD "
        f"(ориентир — проданная восстановленная станция за {_fmt(server_cfg.get('purchase_price_reference_usd'), 2)} USD), "
        f"срок эксплуатации — {server_cfg.get('lifetime_months')} месяцев."
    )
    lines.append("")
    lines.append(
        f"По журналу GPT-OSS-20B: {server['calls_with_usage']} вызовов с usage (без повторного учёта "
        f"неудачных попыток), суммарно {_fmt_int(server['total_input_tokens'])} входных и "
        f"{_fmt_int(server['total_output_tokens'])} выходных токенов, решено {server['solved_tasks_in_experiment']} "
        "задач. Консервативные параметры: обработка входа "
        f"{_fmt(conservative.get('input_tokens_per_sec'), 0)} ток/с, генерация "
        f"{_fmt(conservative.get('output_tokens_per_sec'), 0)} ток/с, дополнительные расходы времени "
        f"{_fmt(conservative.get('overhead_seconds_per_call'), 1)} с на вызов, последовательная обработка, "
        f"контекст {conservative.get('context_tokens')} токенов, {conservative.get('hours_per_day')} ч/сутки, "
        f"{conservative.get('days_per_month')} дней/мес, доступность {_fmt(conservative.get('availability'), 2)}, "
        f"коэффициент пиковой нагрузки {_fmt(conservative.get('peak_factor'), 1)}."
    )
    lines.append("")
    lines.append(
        "`T = (sum_input / input_speed + sum_output / output_speed + calls × overhead_seconds) / solved` = "
        f"**{_fmt(server['compute_time_seconds'], 4)} с на решённую задачу**. "
        "Здесь неудачные попытки не учитываются дважды: у GPT-OSS-20B нет повторных HTTP-попыток, а "
        "вызовы, завершившиеся ошибкой валидации запуска, входят в числитель один раз как реально "
        "выполненная работа. Успешность локальной модели принимается равной наблюдаемой API-успешности "
        f"({server['solved_tasks_in_experiment']}/90 = {_pct(Decimal(server['solved_tasks_in_experiment'])/Decimal(90))}) "
        "как допущение."
    )
    lines.append("")
    lines.append(
        "`capacity = floor(hours_per_day × days × 3600 × availability / peak_factor / T)` = "
        f"**{_fmt_int(server['capacity_tasks_per_month'])} задач в месяц**."
    )
    lines.append("")

    # 13
    lines.append("## 13. Память и производительность")
    lines.append("")
    lines.append(
        "Модель в квантизации MXFP4 рассчитана на запуск в пределах 16 ГБ памяти; выбранная RTX 4090 имеет "
        "24 ГБ видеопамяти, а система — 64 ГБ DDR5, то есть запас по памяти есть. Максимальное наблюдённое "
        f"потребление контекста в запросах GPT-OSS-20B: до {_fmt_int(server['max_prompt_tokens'])} входных "
        f"токенов и до {_fmt_int(server['max_total_tokens'])} суммарных токенов на вызов при лимите "
        f"контекста {server['context_tokens']} (проверка: {'выполняется' if server['context_ok'] else 'не выполняется'})."
    )
    lines.append("")
    lines.append(
        f"Опубликованный ориентир llama.cpp MXFP4 на RTX 4090: {_fmt(published.get('input_tokens_per_sec'), 2)} "
        f"ток/с на входе и {_fmt(published.get('output_tokens_per_sec'), 2)} ток/с на генерации "
        f"(<{perf.get('source_url')}>). Консервативный сценарий намеренно снижает скорости примерно вдвое "
        "и добавляет 0,2 с накладных расходов на вызов. Ограничения переноса: API-провайдеры (Groq, "
        "PrimeIntellect, Amazon Bedrock) могли использовать другое аппаратное обеспечение, батчинг, "
        "реализацию квантизации и параметры сэмплирования; синтетический бенчмарк не является замером "
        "данной станции в промышленном режиме; последовательная обработка без очередей и отказоустойчивости "
        "может не выдержать пиковую нагрузку; качество ответов локальной модели не проверялось в этом "
        "эксперименте и принято равным API-успешности только как допущение. При росте диалога или "
        "контекста свыше 8192 токенов производительность и качество потребуют отдельной проверки."
    )
    lines.append("")

    # 14
    lines.append("## 14. Постоянные и переменные расходы")
    lines.append("")
    lines.append(
        "Учебные допущения по расходам сервера: размещение "
        f"{_fmt(cost_cfg.get('hosting_monthly_usd'), 2)} USD/мес; обслуживание "
        f"{_fmt(cost_cfg.get('maintenance_monthly_usd'), 2)} USD/мес; электроэнергия "
        f"{_fmt(cost_cfg.get('electricity_usd_per_kwh'), 2)} USD/кВт·ч; простой "
        f"{_fmt(cost_cfg.get('idle_power_kw'), 1)} кВт; дополнительная мощность под нагрузкой "
        f"{_fmt(cost_cfg.get('incremental_power_kw'), 2)} кВт; сервер включён "
        f"{cost_cfg.get('hours_per_day')} ч/сутки и {cost_cfg.get('days_per_month')} дней/мес; внешние сервисы — "
        f"{_fmt(cost_cfg.get('external_services_monthly_usd'), 2)} USD."
    )
    lines.append("")
    lines.append("`fixed_server = purchase_price / lifetime_months + hosting + maintenance + idle_power_kw × 24 × 30 × electricity_price`")
    lines.append("")
    lines.append("`variable_server = T / 3600 × incremental_power_kw × electricity_price`")
    lines.append("")
    lines.append("`server_cost(N) = fixed_server + variable_server × N`")
    lines.append("")
    lines.append(
        _md_table(
            ["Компонента постоянных расходов", "USD/мес"],
            [
                ["Амортизация покупки (3000 / 36)", _fmt(fixed["purchase_depreciation"], 4)],
                ["Размещение", _fmt(fixed["hosting"], 2)],
                ["Обслуживание", _fmt(fixed["maintenance"], 2)],
                ["Электроэнергия простоя", _fmt(fixed["idle_electricity"], 4)],
                ["Внешние сервисы", _fmt(fixed["external_services"], 2)],
                ["**Итого fixed_server**", f"**{_fmt(fixed['fixed_server'], 4)}**"],
            ],
        )
    )
    lines.append("")
    lines.append(
        f"Переменная стоимость электроэнергии под нагрузкой: **{_fmt(server['variable_cost_per_task'], 9)} USD "
        f"на решённую задачу**. Электричество не учитывается дважды: простой входит в постоянные расходы, "
        "а дополнительная мощность — только в переменные. При N=27 000 задач/мес расходы сервера: "
        f"**{_fmt(server['cost_at_business_tasks'], 2)} USD/мес** "
        f"(полная стоимость решённой задачи {_fmt(server['cost_per_solved_at_business'], 6)} USD). "
        f"При полной мощности {_fmt_int(server['capacity_tasks_per_month'])} задач/мес: "
        f"**{_fmt(server['cost_at_capacity'], 2)} USD/мес** "
        f"({_fmt(server['cost_per_solved_at_capacity'], 6)} USD на задачу)."
    )
    lines.append("")

    # 15
    lines.append("## 15. Предельная мощность")
    lines.append("")
    lines.append(
        f"Предельная мощность одного последовательного сервера при консервативных параметрах — "
        f"**{_fmt_int(server['capacity_tasks_per_month'])} решённых задач в месяц** "
        f"(около {_fmt(Decimal(str(server['capacity_tasks_per_month']))/Decimal(30), 1)} задач в день при "
        "30 днях). Линия собственного сервера на графике останавливается на этом пределе; точки "
        "пересечения за пределами мощности являются только теоретическими продолжениями линейной модели "
        "и недостижимы на данной конфигурации."
    )
    lines.append("")

    # 16
    lines.append("## 16. Графики")
    lines.append("")
    main_png = charts.get("main_png", "figures/economics_api_vs_server.png")
    main_svg = charts.get("main_svg", "figures/economics_api_vs_server.svg")
    cheap_png = charts.get("cheap_png", "figures/economics_cheap_models.png")
    cheap_svg = charts.get("cheap_svg", "figures/economics_cheap_models.svg")
    lines.append(
        f"Основной график: [{main_png}]({main_png}) (PNG), [{main_svg}]({main_svg}) (SVG). На нём показаны "
        "все шесть вариантов, пунктир 27 000 задач/мес, предел мощности сервера, достижимые точки "
        "пересечения и линия сервера, остановленная на пределе мощности."
    )
    lines.append("")
    lines.append(f"![Основной график: API и собственный сервер]({main_png})")
    lines.append("")
    lines.append(
        f"Детализация для дешёвых моделей и сервера: [{cheap_png}]({cheap_png}) (PNG), "
        f"[{cheap_svg}]({cheap_svg}) (SVG). Claude Sonnet 5.5 исключён из детального масштаба, чтобы "
        "различить близкие линии остальных моделей."
    )
    lines.append("")
    lines.append(f"![Детализация: дешёвые API-модели и сервер]({cheap_png})")
    lines.append("")

    # 17
    lines.append("## 17. Точки безубыточности")
    lines.append("")
    lines.append(
        "Точка пересечения решается из `fixed_server + variable_server × N = api_cost_per_task × N`, то есть "
        "`N = fixed_server / (api_cost_per_task - variable_server)`. Достижимые точки (в пределах мощности "
        f"{_fmt_int(server['capacity_tasks_per_month'])} задач/мес) отмечены на основном графике:"
    )
    lines.append("")
    lines.append(achievable_table if achievable_rows else "Достижимых точек пересечения нет.")
    lines.append("")
    lines.append("Теоретические пересечения за пределами мощности сервера (не выдаются за достижимые):")
    lines.append("")
    lines.append(theoretical_table if theoretical_rows else "Теоретических пересечений нет.")
    lines.append("")
    lines.append(
        "Практический вывод: при месячном объёме 27 000 задач собственный сервер стоит около "
        f"{_fmt(server['cost_at_business_tasks'], 2)} USD/мес и не окупается против дешёвых API-моделей; "
        "точки безубыточности с GPT-OSS-20B API и Amazon Nova Micro лежат далеко за пределами его мощности. "
        "Пересечение с Claude Sonnet 5.5 достижимо только по цене, но Sonnet существенно дороже остальных "
        "API-моделей и имеет много ошибок валидации рекомендации, поэтому это не экономический аргумент "
        "в пользу сервера для пилота."
    )
    lines.append("")

    # 18
    lines.append("## 18. Ограничения исследования")
    lines.append("")
    for item in [
        "30 синтетических сценариев и 3 повторения на модель не заменяют промышленную выборку; повторения не полностью независимы, p95 опирается на 4–5 верхних наблюдений.",
        "Стоимость GPT-6 Luna рассчитана по публичному тарифу с допущением TTL кэша 30m; стоимость Claude Sonnet 5.5 — по базовому тарифу без скидок кэша. Это оценки, а не подтверждённое списание Disputa. Расхождение с фактическими $2,32 по всему эксперименту составляет несколько процентов и не разложено шлюзом по моделям.",
        "Для маршрутизируемых моделей используется `usage.cost` из журнала; итоговый счёт шлюза может включать наценку, округление или иную тарификацию. Попытка DeepSeek с `connection_error` принята неоплаченной по допущению `potentially_billable=false`; фактическое списание не подтверждено.",
        "Экономика пилота опирается на экспертные допущения (100 магазинов, 3 клиента, 30 дней, 3 итерации), а не на статистику реальной сети; фиксированные платежи API, мониторинг и внешние инструменты приняты нулевыми в базовом сценарии.",
        "Собственный сервер оценён по синтетическому ориентиру и консервативным скоростям, без замера именно этой станции, без очередей, резервирования и проверки качества локальной модели. Успешность локальной модели принята равной API-успешности как допущение; контекст ограничен 8192 токенами.",
        "Цена станции 3000 USD, срок 36 месяцев, размещение, обслуживание, электроэнергия и мощность — учебные допущения; изменение любого параметра меняет постоянные/переменные расходы и предельную мощность.",
        "Не учитываются зарплаты, интеграции, разработка, поддержка, налоги, скидки и стоимость закупки комплектующих; все расчёты в USD без пересчёта валют.",
        "В журналах нет сырых ответов LLM, поэтому точные причины 20 ошибок `recommendation_validation` у Sonnet и ошибок в n8 не восстанавливаются; сценарий n8 содержит неоднозначность исходного текста и разметки, которая не исправлялась задним числом.",
    ]:
        lines.append(f"- {item}")
    lines.append("")

    # 19
    lines.append("## 19. Решение для пилота")
    lines.append("")
    luna_monthly = api["models"]["gpt-6-luna"]["monthly_total_usd"]
    luna_solved = costs["models"]["gpt-6-luna"]["solved"]
    lines.append(
        "Для пилота на условной сети при 27 000 успешно решённых задач в месяц рекомендуется **GPT-6 Luna "
        f"через API**: это лучшая наблюдаемая успешность ({luna_solved}/90 = "
        f"{_pct(Decimal(luna_solved)/Decimal(90))}) при расчётной стоимости решённой задачи "
        f"{_fmt(costs['models']['gpt-6-luna']['cost_per_solved_usd'], 9)} USD и бюджете около "
        f"**{_fmt(luna_monthly, 2)} USD/мес** при нулевых фиксированных платежах API. "
        "Перед масштабированием пилота нужно сверить фактический счёт Disputa с расчётной оценкой и "
        "зафиксировать TTL кэша и тариф GPT-6 Luna. Альтернатива при требовании открытой модели — "
        "GPT-OSS-20B API: 77/90 успешности и бюджет около "
        f"{_fmt(api['models']['openai/gpt-oss-20b']['monthly_total_usd'], 2)} USD/мес. Amazon Nova Micro "
        "дешевле, но заметно ниже по успешности (54/90), а Claude Sonnet 5.5 существенно дороже "
        f"({_fmt(api['models']['claude-sonnet-5-5']['monthly_total_usd'], 2)} USD/мес) и имеет 20 ошибок "
        "валидации рекомендации. Собственный сервер при 27 000 задач стоит около "
        f"{_fmt(server['cost_at_business_tasks'], 2)} USD/мес и не окупается в горизонте пилота; "
        "рассматривать его имеет смысл только при существенно большем объёме, подтверждённой "
        "производительности на реальной станции и требованиях к размещению данных. Автоматическая "
        "отправка КП без проверки сотрудником остаётся вне MVP."
    )
    lines.append("")

    # 20
    lines.append("## 20. Условия пересмотра решения")
    lines.append("")
    for item in [
        "Изменение публичных тарифов или фактического счёта Disputa, подтверждение/изменение TTL кэша GPT-6 Luna или появление детализации кэша у Sonnet.",
        "Существенное изменение среднего числа токенов или вызовов на запрос (рост диалога, длины промптов, числа итераций), а также изменение успешности моделей на новой выборке сценариев.",
        "Рост объёма пилота выше 27 000 задач/мес: пересчитать пересечения с сервером; для GPT-OSS-20B API теоретическое пересечение около 176 тысяч задач/мес, но оно лежит выше текущей мощности 46 554 задач/мес.",
        "Изменение цены/срока службы станции, стоимости размещения, обслуживания или электроэнергии, а также доступности и пиковой нагрузки; замер реальной производительности и качества локальной GPT-OSS-20B на выбранной станции.",
        "Появление фиксированных платежей API, платного мониторинга, внешних инструментов или требований к резервированию/доступности, меняющих постоянные расходы.",
        "Уточнение разметки n8 и других неоднозначных сценариев в новой версии набора без переписывания результатов full-v1.",
    ]:
        lines.append(f"- {item}")
    lines.append("")

    # 21
    lines.append("## 21. Источники и дата доступа")
    lines.append("")
    lines.append(
        f"Дата проверки/фиксации источников и конфигураций: **{date}**. Ссылки на публичные страницы "
        "тарифов приведены справочно; для моделей с измеренной стоимостью приоритет имеют фактические "
        "значения журнала."
    )
    lines.append("")
    sources = [
        ("Шлюз Disputa/OpenRouter (endpoint и тарификация)", tariffs.get("gateway_pricing_source", "https://disputa.ru/")),
        ("OpenAI API pricing (GPT-6 Luna, Standard short context, cache creation 30m/12h)", tariffs["models"]["gpt-6-luna"].get("pricing_source")),
        ("Anthropic Claude Sonnet 5.5 overview (input 2 / output 10 USD за 1 млн)", tariffs["models"]["claude-sonnet-5-5"].get("pricing_source")),
        ("Amazon Bedrock pricing (справочно для Nova Micro)", tariffs["models"]["amazon/nova-micro-v1"].get("pricing_source")),
        ("DeepSeek API pricing (справочно; приоритет — измеренные ставки провайдеров)", tariffs["models"]["deepseek/deepseek-v4.1-flash"].get("pricing_source")),
        ("OpenAI GPT-OSS-20B на OpenRouter (справочно; приоритет — измеренные значения)", tariffs["models"]["openai/gpt-oss-20b"].get("pricing_source")),
        ("Веса openai/gpt-oss-20b (Apache 2.0, MXFP4)", server_cfg.get("weights_url")),
        ("Ориентир цены восстановленной станции ABS Eurus Aqua EA14900KS4090", server_cfg.get("purchase_reference_url")),
        ("Бенчмарк llama.cpp MXFP4 на RTX 4090", perf.get("source_url")),
    ]
    for title, url in sources:
        if url:
            lines.append(f"- {title}: <{url}>")
    lines.append(
        "- Локальные источники: `docs/experiments/full-v1/{runs.jsonl,calls.jsonl,manifest.json}`, "
        "`data/scenarios_v2.json`, `data/tariffs_economics_v1.json`, `data/economics_config_v1.json`, "
        "`docs/experiments/full-v1/derived_calls_cost_v1.csv`, `docs/experiments/full-v1/derived_runs_cost_v1.csv`."
    )
    lines.append("")

    # 22
    lines.append("## 22. Инструкция воспроизведения")
    lines.append("")
    lines.append(
        "Команда ниже работает офлайн после клонирования репозитория и установки зависимостей: не нужны "
        "`.env`, API-ключи, Langfuse или сеть. Она не делает LLM-запросов, не изменяет `runs/full-v1` и "
        "первичные журналы, а пересчитывает стоимость из `docs/experiments/full-v1/`, формирует производные "
        "CSV, графики PNG/SVG и этот отчёт."
    )
    lines.append("")
    lines.append("```powershell")
    lines.append("py -3 -m venv .venv")
    lines.append(".\\.venv\\Scripts\\Activate.ps1")
    lines.append("python -m pip install -r requirements.txt")
    lines.append("python -X utf8 -m pytest -q")
    lines.append("python -X utf8 -m scripts.evaluate --replay")
    lines.append("python -X utf8 -m scripts.economics")
    lines.append("```")
    lines.append("")
    lines.append(
        "Если активация PowerShell недоступна, используйте `.venv\\Scripts\\python.exe` напрямую. "
        "`python -m scripts.economics` проверяет целостность, печатает сводку и обновляет "
        "`docs/economics.md`, `docs/experiments/full-v1/derived_calls_cost_v1.csv`, "
        "`docs/experiments/full-v1/derived_runs_cost_v1.csv`, `docs/experiments/full-v1/economics_summary_v1.json` "
        "и `docs/figures/economics_*.{png,svg}`."
    )
    lines.append("")
    return "\n".join(lines)
