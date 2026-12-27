"""Офлайн-тесты экономики checkpoint-3.3: тарифы, сервер, пересечения, целостность."""

from __future__ import annotations

import shutil
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from scripts.economics import run as run_economics
from src.benchmark.stats import compute_statistics
from src.economics import (
    EconomicsError,
    compute_api_economics,
    compute_costs,
    compute_server_economics,
    load_economics_config,
    load_economics_tariffs,
    verify_integrity,
)
from src.economics.server import (
    compute_capacity,
    compute_compute_time,
    compute_fixed_server_cost,
    compute_intersection,
    compute_variable_server_cost,
    server_cost,
)

ROOT = Path(__file__).resolve().parents[1]


def _call(usage: dict[str, Any] | None, **extra: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "run_id": "r1",
        "model": "gpt-6-luna",
        "scenario_id": "t1",
        "repetition": 1,
        "step": "profile_extraction",
        "call_index": 1,
        "attempt_index": 1,
        "potentially_billable": True,
        "usage": usage,
    }
    data.update(extra)
    return data


def _luna_usage(prompt: int, completion: int, cached: int = 0, creation: int = 0, reasoning: int = 0) -> dict[str, Any]:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "completion_tokens_details": {"reasoning_tokens": reasoning},
        "prompt_tokens_details": {"cached_tokens": cached, "cache_creation_tokens": creation},
    }


def test_luna_cache_tariff_formula_and_reasoning_not_added():
    tariffs = load_economics_tariffs()
    usage = _luna_usage(prompt=1000, completion=200, cached=300, creation=100, reasoning=50)
    result = compute_costs(
        [{"run_id": "r1", "model": "gpt-6-luna", "scenario_id": "t1", "repetition": 1,
          "pipeline_status": "ok", "solved": True, "tokens": usage}],
        [_call(usage, model="gpt-6-luna")],
        tariffs,
    )
    call = result["calls"][0]
    # ordinary = 1000 - 300 - 100 = 600
    # (600*0.10 + 300*0.01 + 100*0.125 + 200*0.50) / 1e6 = 0.0001755
    assert call["ordinary_input_tokens"] == 600
    assert Decimal(call["cost_usd"]) == Decimal("0.0001755")
    assert call["cost_basis"] == "tariff_openai_standard_30m_cache"
    assert call["cost_source"] == "tariff"
    assert result["runs"][0]["cost_complete"] is True
    assert Decimal(result["runs"][0]["cost_usd"]) == Decimal("0.0001755")
    assert call["reasoning_tokens"] == 50


def test_luna_negative_ordinary_input_rejected():
    tariffs = load_economics_tariffs()
    usage = _luna_usage(prompt=100, completion=10, cached=80, creation=30)
    with pytest.raises(EconomicsError):
        compute_costs(
            [{"run_id": "r1", "model": "gpt-6-luna", "scenario_id": "t1", "repetition": 1,
              "pipeline_status": "ok", "tokens": usage}],
            [_call(usage, model="gpt-6-luna")],
            tariffs,
        )


def test_sonnet_base_tariff_without_cache_discount():
    tariffs = load_economics_tariffs()
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 100,
        "total_tokens": 1100,
        "prompt_tokens_details": {"cached_tokens": 500, "cache_creation_tokens": 200},
    }
    result = compute_costs(
        [{"run_id": "r1", "model": "claude-sonnet-5-5", "scenario_id": "t1", "repetition": 1,
          "pipeline_status": "ok", "solved": True, "tokens": usage}],
        [_call(usage, model="claude-sonnet-5-5")],
        tariffs,
    )
    call = result["calls"][0]
    assert call["cost_basis"] == "tariff_anthropic_base_no_cache_discount"
    # (1000*2 + 100*10) / 1e6 = 0.003
    assert Decimal(call["cost_usd"]) == Decimal("0.003")


def test_gateway_cost_has_priority_and_does_not_add_upstream_or_reasoning():
    tariffs = load_economics_tariffs()
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 100,
        "total_tokens": 1100,
        "completion_tokens_details": {"reasoning_tokens": 40},
        "prompt_tokens_details": {"cached_tokens": 0, "cache_creation_tokens": 0},
        "cost": 0.123456,
        "cost_details": {
            "upstream_inference_cost": 9.99,
            "upstream_inference_prompt_cost": 1.11,
            "upstream_inference_completions_cost": 2.22,
        },
    }
    result = compute_costs(
        [{"run_id": "r1", "model": "gpt-6-luna", "scenario_id": "t1", "repetition": 1,
          "pipeline_status": "ok", "solved": True, "tokens": usage}],
        [_call(usage, model="gpt-6-luna")],
        tariffs,
    )
    call = result["calls"][0]
    assert call["cost_basis"] == "gateway_actual"
    assert call["cost_source"] == "gateway"
    assert Decimal(call["cost_usd"]) == Decimal("0.123456")


def test_non_billable_assumption_and_unknown_cost():
    tariffs = load_economics_tariffs()
    runs = [
        {"run_id": "r1", "model": "deepseek/deepseek-v4.1-flash", "scenario_id": "a1", "repetition": 1,
         "pipeline_status": "ok", "solved": True, "tokens": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}},
        {"run_id": "r2", "model": "deepseek/deepseek-v4.1-flash", "scenario_id": "a1", "repetition": 2,
         "pipeline_status": "ok", "solved": False, "tokens": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}},
    ]
    calls = [
        # Успешный повтор с фактической стоимостью шлюза.
        _call({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.01},
              run_id="r1", model="deepseek/deepseek-v4.1-flash", call_index=1, attempt_index=2),
        # Неудачная попытка без ответа: potentially_billable=false — допущение нулевой стоимости.
        _call(None, run_id="r1", model="deepseek/deepseek-v4.1-flash", call_index=1, attempt_index=1,
              call_status="error", error_code="connection_error", potentially_billable=False),
        # Неизвестная оплаченная попытка без usage -> unknown, стоимость запуска не определена.
        _call(None, run_id="r2", model="deepseek/deepseek-v4.1-flash", call_index=1, attempt_index=1,
              call_status="error", error_code="timeout", potentially_billable=True),
    ]
    result = compute_costs(runs, calls, tariffs)
    by_id = {item["run_id"]: item for item in result["runs"]}
    assert by_id["r1"]["cost_complete"] is True
    assert Decimal(by_id["r1"]["cost_usd"]) == Decimal("0.01")
    assert Decimal(by_id["r2"]["known_cost_usd"]) == Decimal("0")
    assert by_id["r2"]["cost_complete"] is False
    assert by_id["r2"]["cost_usd"] is None
    model = result["models"]["deepseek/deepseek-v4.1-flash"]
    assert model["cost_complete"] is False
    assert model["cost_usd"] is None
    assert model["known_cost_usd"] == "0.01"
    assert model["cost_per_solved_usd"] is None
    assert model["cost_per_solved_reason"] == "incomplete_cost_data"
    assert model["unknown_calls"] == 1
    assert model["assumption_calls"] == 1
    assumption_call = next(
        item for item in result["calls"] if item["error_code"] == "connection_error"
    )
    assert assumption_call["cost_basis"] == "non_billable_assumption"
    assert Decimal(assumption_call["cost_usd"]) == Decimal("0")


def test_cost_per_solved_counts_failed_runs_and_zero_solved_is_undefined():
    tariffs = {
        "version": "test",
        "currency": "USD",
        "unit_tokens": 1000000,
        "models": {
            "m": {"billing_mode": "anthropic_base_no_cache_discount", "prompt_tokens": "1", "completion_tokens": "1"},
        },
    }
    runs = [
        {"run_id": "ok1", "model": "m", "scenario_id": "t1", "repetition": 1, "pipeline_status": "ok", "solved": True,
         "tokens": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}},
        {"run_id": "err1", "model": "m", "scenario_id": "t2", "repetition": 1,
         "pipeline_status": "recommendation_error", "solved": False,
         "tokens": {"prompt_tokens": 200, "completion_tokens": 100, "total_tokens": 300}},
    ]
    calls = [
        _call({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}, run_id="ok1", model="m"),
        _call({"prompt_tokens": 200, "completion_tokens": 100, "total_tokens": 300}, run_id="err1", model="m"),
    ]
    costs = compute_costs(runs, calls, tariffs)
    model = costs["models"]["m"]
    # (150 + 300) / 1e6 = 0.00045 на все запуски, включая ошибочный; решена 1 задача.
    assert Decimal(model["cost_usd"]) == Decimal("0.00045")
    assert Decimal(model["cost_per_solved_usd"]) == Decimal("0.00045")
    assert model["errors_by_type"] == {"recommendation_error": 1}

    # Ноль решённых задач: стоимость решения не определена, но расходы известны.
    zero_costs = compute_costs(
        [{**runs[1], "run_id": "err2"}],
        [calls[1] | {"run_id": "err2"}],
        tariffs,
    )
    zero_model = zero_costs["models"]["m"]
    assert zero_model["solved"] == 0
    assert zero_model["cost_complete"] is True
    assert Decimal(zero_model["cost_usd"]) == Decimal("0.0003")
    assert zero_model["cost_per_solved_usd"] is None
    assert zero_model["cost_per_solved_reason"] == "no_solved_tasks"

    api = compute_api_economics(zero_costs, {"successful_tasks_per_month": 27000}, tariffs)
    assert api["models"]["m"]["monthly_total_usd"] is None
    assert api["models"]["m"]["reason"] == "no_solved_tasks"


def test_server_compute_time_capacity_and_zero_solved():
    compute_time = compute_compute_time(
        4000, 120, 2,
        input_speed_tokens_per_sec="4000",
        output_speed_tokens_per_sec="120",
        overhead_seconds_per_call="0.2",
        solved=1,
    )
    assert compute_time == Decimal("2.4")
    capacity = compute_capacity(compute_time, hours_per_day=12, days_per_month=30, availability="0.9", peak_factor="2")
    assert capacity == 243000
    assert compute_compute_time(10, 10, 1, input_speed_tokens_per_sec=1,
                                output_speed_tokens_per_sec=1, overhead_seconds_per_call=0, solved=0) is None
    assert compute_capacity(None, hours_per_day=12, days_per_month=30, availability=1, peak_factor=1) is None
    with pytest.raises(EconomicsError):
        compute_compute_time(10, 10, 1, input_speed_tokens_per_sec=0,
                             output_speed_tokens_per_sec=1, overhead_seconds_per_call=0, solved=1)


def test_server_fixed_variable_cost_no_double_electricity_and_intersections():
    config = load_economics_config()
    perf = config["server"]["performance"]["conservative"]
    costs_cfg = config["server"]["costs"]
    fixed = compute_fixed_server_cost(
        purchase_price_usd=3000,
        lifetime_months=36,
        hosting_monthly_usd=30,
        maintenance_monthly_usd=40,
        idle_power_kw="0.1",
        hours_per_day=24,
        days_per_month=30,
        electricity_usd_per_kwh="0.10",
    )
    assert fixed["purchase_depreciation"] == pytest.approx(Decimal("83.33333333333333333333333333"))
    assert fixed["idle_electricity"] == Decimal("7.2")
    assert fixed["fixed_server"].quantize(Decimal("0.0001")) == Decimal("160.5333")

    compute_time = compute_compute_time(
        362876, 100570, 179,
        input_speed_tokens_per_sec=perf["input_tokens_per_sec"],
        output_speed_tokens_per_sec=perf["output_tokens_per_sec"],
        overhead_seconds_per_call=perf["overhead_seconds_per_call"],
        solved=77,
    )
    assert compute_time is not None
    assert compute_time.quantize(Decimal("0.0001")) == Decimal("12.5273")
    capacity = compute_capacity(
        compute_time,
        hours_per_day=perf["hours_per_day"],
        days_per_month=perf["days_per_month"],
        availability=perf["availability"],
        peak_factor=perf["peak_factor"],
    )
    assert capacity == 46554
    variable = compute_variable_server_cost(
        compute_time,
        incremental_power_kw=costs_cfg["incremental_power_kw"],
        electricity_usd_per_kwh=costs_cfg["electricity_usd_per_kwh"],
    )
    assert variable is not None
    assert variable == pytest.approx(Decimal("0.0001565912881867"), rel=Decimal("1e-7"))
    total_27000 = server_cost(27000, fixed["fixed_server"], variable)
    assert total_27000 is not None
    assert total_27000.quantize(Decimal("0.01")) == Decimal("164.76")

    # API дороже переменной стоимости сервера и пересечение достижимо.
    achievable = compute_intersection(
        Decimal("0.0315721875"),
        fixed_server=fixed["fixed_server"],
        variable_server=variable,
        capacity=capacity,
    )
    assert achievable["status"] == "achievable"
    assert achievable["tasks"].quantize(Decimal("0.01")) == Decimal("5109.99")
    # API дешевле переменной сервера -> конечного пересечения нет.
    never = compute_intersection(
        Decimal("0.0001"),
        fixed_server=fixed["fixed_server"],
        variable_server=variable,
        capacity=capacity,
    )
    assert never["status"] == "no_finite_intersection"
    assert never["tasks"] is None
    # Пересечение выше мощности — теоретическое.
    theoretical = compute_intersection(
        Decimal("0.0010666187012987"),
        fixed_server=fixed["fixed_server"],
        variable_server=variable,
        capacity=capacity,
    )
    assert theoretical["status"] == "theoretical_beyond_capacity"
    assert theoretical["tasks"].quantize(Decimal("0.01")) == Decimal("176404.94")
    undefined = compute_intersection(None, fixed_server=fixed["fixed_server"], variable_server=variable, capacity=capacity)
    assert undefined["status"] == "undefined"


def test_statistics_excludes_incomplete_token_sums_from_quantiles():
    runs = [
        {"run_id": "a", "model": "m", "pipeline_status": "ok", "criteria": {"task_solved": "pass"},
         "duration_ms": 10.0, "usage_complete": True,
         "tokens": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}},
        {"run_id": "b", "model": "m", "pipeline_status": "ok", "criteria": {"task_solved": "fail"},
         "duration_ms": 20.0, "usage_complete": False,
         "tokens": {"prompt_tokens": 1000, "completion_tokens": 1000, "total_tokens": 2000}},
        {"run_id": "c", "model": "m", "pipeline_status": "error", "criteria": {"task_solved": "fail"},
         "duration_ms": 30.0, "usage_complete": True,
         "tokens": {"prompt_tokens": 5, "completion_tokens": None, "total_tokens": 7}},
    ]
    stats = compute_statistics(runs)["models"]["m"]
    assert stats["total_tokens"]["count"] == 2
    assert stats["total_tokens"]["missing"] == 1
    assert stats["total_tokens"]["p50"] == 11.0  # (7 + 15) / 2, без частичного 2000
    assert stats["prompt_tokens"]["count"] == 2
    assert stats["completion_tokens"]["count"] == 1
    assert stats["completion_tokens"]["p95"] == 5.0


def test_copied_experiment_integrity_and_offline_cli(tmp_path: Path):
    experiment_src = ROOT / "docs" / "experiments" / "full-v1"
    experiment_dir = tmp_path / "experiment"
    experiment_dir.mkdir()
    for name in ("runs.jsonl", "calls.jsonl", "manifest.json"):
        shutil.copyfile(experiment_src / name, experiment_dir / name)

    config = load_economics_config()
    integrity = verify_integrity(experiment_dir, config["experiment"]["expected"], root=ROOT)
    assert integrity["ok"] is True
    assert integrity["counts"]["runs"] == 450
    assert integrity["counts"]["logical_calls"] == 894
    assert integrity["counts"]["http_attempts"] == 895
    assert integrity["manifest"]["hashes_match"] is True
    assert integrity["privacy"]["ok"] is True

    output_dir = tmp_path / "docs"
    result = run_economics(experiment_dir, output_dir, ROOT)
    assert result["integrity"]["ok"] is True
    models = result["costs"]["models"]
    assert Decimal(models["amazon/nova-micro-v1"]["cost_usd"]) == Decimal("0.019351885")
    assert Decimal(models["gpt-6-luna"]["cost_usd"]) == Decimal("0.043337765")
    assert Decimal(models["openai/gpt-oss-20b"]["cost_usd"]) == Decimal("0.08212964")
    assert Decimal(models["deepseek/deepseek-v4.1-flash"]["cost_usd"]) == Decimal("0.106371579")
    assert Decimal(models["claude-sonnet-5-5"]["cost_usd"]) == Decimal("2.02062")
    assert models["gpt-6-luna"]["assumption_calls"] == 0
    assert models["deepseek/deepseek-v4.1-flash"]["assumption_calls"] == 1
    assert result["server"]["capacity_tasks_per_month"] == 46554
    assert result["server"]["cost_at_business_tasks"].quantize(Decimal("0.01")) == Decimal("164.76")
    assert result["server"]["intersections"]["claude-sonnet-5-5"]["status"] == "achievable"
    assert result["server"]["intersections"]["gpt-6-luna"]["status"] == "theoretical_beyond_capacity"

    for name in ("derived_calls_cost_v1.csv", "derived_runs_cost_v1.csv", "economics_summary_v1.json"):
        assert (experiment_dir / name).exists()
    csv_text = (experiment_dir / "derived_runs_cost_v1.csv").read_text(encoding="utf-8")
    assert "run_id" in csv_text.splitlines()[0]
    assert "full-v1:gpt-6-luna:t1:r1" in csv_text
    assert (output_dir / "economics.md").exists()
    assert (output_dir / "figures" / "economics_api_vs_server.png").stat().st_size > 1000
    assert (output_dir / "figures" / "economics_api_vs_server.svg").stat().st_size > 1000
    assert (output_dir / "figures" / "economics_cheap_models.png").stat().st_size > 1000
    report = (output_dir / "economics.md").read_text(encoding="utf-8")
    assert "2.271810869" in report
    assert "n8" in report
    assert "recommendation_validation" in report


def test_compute_server_economics_uses_actual_tariffs_config():
    # Проверяем, что серверный расчёт читает все параметры из конфигурации,
    # а не из зашитых констант: изменение конфигурации меняет результат.
    config = load_economics_config()
    runs = [
        {"run_id": "r1", "model": "openai/gpt-oss-20b", "scenario_id": "t1", "repetition": 1,
         "pipeline_status": "ok", "solved": True, "tokens": {"prompt_tokens": 100, "completion_tokens": 50}},
    ]
    calls = [_call({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}, model="openai/gpt-oss-20b")]
    model_costs = {"models": {"openai/gpt-oss-20b": {"solved": 1}}}
    base = compute_server_economics(config, runs, calls, model_costs)
    modified = {
        **config,
        "server": {
            **config["server"],
            "purchase_price_usd": "6000",
            "costs": {**config["server"]["costs"], "electricity_usd_per_kwh": "0.20"},
        },
    }
    changed = compute_server_economics(modified, runs, calls, model_costs)
    assert changed["fixed"]["fixed_server"] > base["fixed"]["fixed_server"]
    assert changed["variable_cost_per_task"] > base["variable_cost_per_task"]
    assert changed["capacity_tasks_per_month"] == base["capacity_tasks_per_month"]
