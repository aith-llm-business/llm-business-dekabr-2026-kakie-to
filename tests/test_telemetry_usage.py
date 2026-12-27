import json
from decimal import Decimal
from pathlib import Path

import pytest

from src.telemetry.usage import (
    aggregate_attempt_costs,
    aggregate_attempt_usage,
    attempt_is_potentially_billable,
    calculate_tariff_cost,
    canonical_usage,
    compute_attempt_cost,
    decimal_to_string,
    gateway_cost,
    load_tariffs,
    recalculate_costs_from_records,
    safe_usage,
    usage_is_complete,
)

ROOT = Path(__file__).resolve().parents[1]


def test_safe_usage_allowlist_drops_strings_unknown_and_unsafe_fields():
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 40,
        "total_tokens": 140,
        "whatever": 5,
        "api_key": "secret-key",
        "headers": {"Authorization": "Bearer secret-key"},
        "prompt_tokens_details": {
            "cached_tokens": 60,
            "cache_creation_tokens": 5,
            "unknown_nested": 1,
            "text": "secret",
        },
        "completion_tokens_details": {"reasoning_tokens": 20, "not_allowed": 3},
        "cost_details": {
            "upstream_inference_cost": 0.0042,
            "total_cost": 0.0042,
            "debug": "secret",
        },
        "cost": 0.0042,
        "negative": -1,
    }
    safe = safe_usage(usage)
    assert safe == {
        "prompt_tokens": 100,
        "completion_tokens": 40,
        "total_tokens": 140,
        "cost": 0.0042,
        "prompt_tokens_details": {"cached_tokens": 60, "cache_creation_tokens": 5},
        "completion_tokens_details": {"reasoning_tokens": 20},
        "cost_details": {"upstream_inference_cost": 0.0042, "total_cost": 0.0042},
    }
    assert "secret" not in json.dumps(safe)
    assert safe_usage(None) is None
    assert safe_usage([]) is None
    assert safe_usage({}) is None
    assert safe_usage({"prompt_tokens": True}) is None
    assert safe_usage({"prompt_tokens": -1}) is None
    assert safe_usage({"prompt_tokens": float("nan")}) is None
    assert safe_usage({"prompt_tokens": float("inf")}) is None
    assert safe_usage({"prompt_tokens": "100"}) is None
    assert safe_usage({"prompt_tokens_details": {}}) is None


def test_missing_usage_fields_are_not_turned_into_zero():
    safe = safe_usage({"prompt_tokens": 12})
    assert safe == {"prompt_tokens": 12}
    assert "completion_tokens" not in safe
    assert "total_tokens" not in safe
    assert canonical_usage({"prompt_tokens": 12}) == {"prompt_tokens": 12}
    assert usage_is_complete({"prompt_tokens": 12}) is False
    assert usage_is_complete({"total_tokens": 12}) is True
    assert usage_is_complete({"prompt_tokens": 12, "completion_tokens": 3}) is True
    assert usage_is_complete({}) is False
    assert canonical_usage(None) == {}


def test_canonical_usage_does_not_double_count_cached_and_reasoning_tokens():
    nested_only = {
        "prompt_tokens": 100,
        "completion_tokens": 40,
        "total_tokens": 140,
        "prompt_tokens_details": {"cached_tokens": 60, "cache_creation_tokens": 5},
        "completion_tokens_details": {"reasoning_tokens": 20},
    }
    canonical = canonical_usage(nested_only)
    assert canonical == {
        "prompt_tokens": 100,
        "completion_tokens": 40,
        "total_tokens": 140,
        "cached_tokens": 60,
        "cache_creation_tokens": 5,
        "reasoning_tokens": 20,
    }
    both_levels = {
        "prompt_tokens": 100,
        "completion_tokens": 40,
        "total_tokens": 140,
        "cached_tokens": 70,
        "reasoning_tokens": 25,
        "prompt_tokens_details": {"cached_tokens": 60},
        "completion_tokens_details": {"reasoning_tokens": 20},
    }
    canonical = canonical_usage(both_levels)
    # Top-level и nested — одни и те же токены; берётся одно значение, не сумма.
    assert canonical["cached_tokens"] == 70
    assert canonical["reasoning_tokens"] == 25
    assert "cache_creation_tokens" not in canonical


@pytest.mark.parametrize(
    ("status", "error_code", "expected"),
    [
        (200, None, True),
        (429, "rate_limited", True),
        (408, "timeout", True),
        (500, "provider_error", True),
        (503, "provider_error", True),
        (None, "timeout", True),
        (None, "connection_error", False),
        (None, "http_attempt_limit_reached", False),
        (401, "auth_error", False),
        (403, "auth_error", False),
        (302, "redirect_blocked", False),
        (400, "request_rejected", False),
        (404, "request_rejected", False),
        (422, "request_rejected", False),
    ],
)
def test_attempt_is_potentially_billable(status, error_code, expected):
    assert attempt_is_potentially_billable(status, error_code) is expected


def test_aggregate_attempt_usage_sums_attempts_without_double_counting_cache_or_reasoning():
    attempts = [
        {
            "potentially_billable": True,
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "total_tokens": 140,
                "prompt_tokens_details": {"cached_tokens": 60},
                "completion_tokens_details": {"reasoning_tokens": 20},
            },
        },
        {
            "potentially_billable": True,
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 10,
                "total_tokens": 30,
                "cached_tokens": 10,
                "reasoning_tokens": 4,
            },
        },
    ]
    summary = aggregate_attempt_usage(attempts)
    assert summary["complete"] is True
    assert summary["missing_attempts"] == 0
    assert summary["billable_attempts"] == 2
    assert summary["attempts"] == 2
    assert summary["usage"] == {
        "prompt_tokens": 120,
        "completion_tokens": 50,
        "total_tokens": 170,
        "cached_tokens": 70,
        "reasoning_tokens": 24,
    }


def test_aggregate_attempt_usage_marks_incomplete_when_billable_attempt_has_no_usage():
    attempts = [
        {"potentially_billable": True, "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}},
        {"potentially_billable": True, "usage": None},
        {"potentially_billable": False, "usage": None},
        {"potentially_billable": True, "usage": {"cached_tokens": 5}},
    ]
    summary = aggregate_attempt_usage(attempts)
    assert summary["complete"] is False
    assert summary["missing_attempts"] == 2
    assert summary["billable_attempts"] == 3
    assert summary["attempts"] == 4
    assert summary["usage"] == {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12, "cached_tokens": 5}

    empty = aggregate_attempt_usage([])
    assert empty == {"usage": None, "complete": True, "missing_attempts": 0, "billable_attempts": 0, "attempts": 0}

    non_billable_only = aggregate_attempt_usage([{"potentially_billable": False, "usage": None}])
    assert non_billable_only["complete"] is True
    assert non_billable_only["usage"] is None


def test_gateway_cost_and_decimal_helpers():
    assert gateway_cost({"cost": 0.0042}) == Decimal("0.0042")
    assert gateway_cost({"cost": 0}) == Decimal("0")
    assert gateway_cost({"cost_details": {"upstream_inference_cost": 0.003}}) == Decimal("0.003")
    assert gateway_cost({"cost_details": {"total_cost": 0.007}}) == Decimal("0.007")
    assert gateway_cost({"cost": -1}) is None
    assert gateway_cost({"cost": "0.0042"}) is None
    assert gateway_cost({"cost_details": {"unknown": 1}}) is None
    assert gateway_cost(None) is None

    assert decimal_to_string(Decimal("0.000125")) == "0.000125"
    assert decimal_to_string(Decimal("1.5000")) == "1.5"
    assert decimal_to_string(Decimal("0")) == "0"
    assert decimal_to_string(Decimal("0.0000001")) == "0.0000001"


def test_load_tariffs_repository_and_validation(tmp_path):
    tariffs = load_tariffs(ROOT / "data" / "tariffs.json")
    assert tariffs["currency"] == "USD"
    assert tariffs["unit_tokens"] == 1_000_000
    assert set(tariffs["models"]) == {
        "amazon/nova-micro-v1",
        "gpt-6-luna",
        "deepseek/deepseek-v4.1-flash",
        "openai/gpt-oss-20b",
        "claude-sonnet-5-5",
    }
    # Ставки не выдуманы: в репозитории они null.
    for rates in tariffs["models"].values():
        assert rates["prompt_tokens"] is None
        assert rates["completion_tokens"] is None

    missing = load_tariffs(None)
    assert missing["models"] == {}

    for name, content in [
        ("bad.json", "{not json"),
        ("list.json", "[]"),
        ("models.json", '{"models": []}'),
        ("unit.json", '{"unit_tokens": 0}'),
        ("currency.json", '{"currency": ""}'),
    ]:
        path = tmp_path / name
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            load_tariffs(path)
    with pytest.raises(ValueError):
        load_tariffs(tmp_path / "absent.json")


TARIFFS = {
    "currency": "USD",
    "unit_tokens": 1_000_000,
    "models": {
        "gpt-6-luna": {"prompt_tokens": 2.0, "completion_tokens": 8.0, "cached_tokens": 0.5},
        "claude-sonnet-5-5": {"prompt_tokens": 3.0, "completion_tokens": None},
        "no-rates": {"prompt_tokens": None, "completion_tokens": None},
    },
}


def test_tariff_cost_decimal_and_missing_rates():
    usage = {"prompt_tokens": 1000, "completion_tokens": 500, "cached_tokens": 400}
    # 600*2.0 + 400*0.5 + 500*8.0 = 1200 + 200 + 4000 = 5400 / 1e6
    cost = calculate_tariff_cost(usage, "gpt-6-luna", TARIFFS)
    assert cost == Decimal("0.0054")
    assert decimal_to_string(cost) == "0.0054"

    # Без ставки cached все prompt-токены считаются по обычной ставке.
    no_cached = calculate_tariff_cost(usage, "gpt-6-luna", {**TARIFFS, "models": {"gpt-6-luna": {"prompt_tokens": 2.0, "completion_tokens": 8.0}}})
    assert decimal_to_string(no_cached) == "0.006"

    assert calculate_tariff_cost({"prompt_tokens": 100}, "gpt-6-luna", TARIFFS) is None
    assert calculate_tariff_cost(usage, "claude-sonnet-5-5", TARIFFS) is None
    assert calculate_tariff_cost(usage, "no-rates", TARIFFS) is None
    assert calculate_tariff_cost(usage, "unknown-model", TARIFFS) is None
    assert calculate_tariff_cost({**usage, "cached_tokens": 2000}, "gpt-6-luna", TARIFFS) is None
    assert calculate_tariff_cost(usage, "gpt-6-luna", None) is None
    assert calculate_tariff_cost(usage, "gpt-6-luna", {"models": "broken"}) is None


def test_compute_attempt_cost_prefers_gateway_and_does_not_invent_tariff():
    usage = {"prompt_tokens": 1000, "completion_tokens": 500, "cost": 0.42}
    gateway = compute_attempt_cost(usage, model="gpt-6-luna", tariffs=TARIFFS)
    assert gateway == {"source": "gateway", "amount": "0.42", "currency": "USD", "complete": True}

    usage_no_gateway = {"prompt_tokens": 1000, "completion_tokens": 500}
    tariff = compute_attempt_cost(usage_no_gateway, model="gpt-6-luna", tariffs=TARIFFS)
    assert tariff == {"source": "tariff", "amount": "0.006", "currency": "USD", "complete": True}

    unknown = compute_attempt_cost(usage_no_gateway, model="no-rates", tariffs=TARIFFS)
    assert unknown == {"source": "unknown", "amount": None, "currency": "USD", "complete": False}

    no_usage = compute_attempt_cost(None, model="gpt-6-luna", tariffs=TARIFFS)
    assert no_usage["source"] == "unknown"
    assert no_usage["amount"] is None
    assert no_usage["complete"] is False


def test_aggregate_attempt_costs_counts_failed_billable_attempts_and_flags_incomplete():
    attempts = [
        {
            "model_requested": "gpt-6-luna",
            "potentially_billable": True,
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
        },
        {
            "model_requested": "gpt-6-luna",
            "potentially_billable": True,
            "usage": {"prompt_tokens": 200, "completion_tokens": 100, "cost": 0.01},
        },
    ]
    summary = aggregate_attempt_costs(attempts, tariffs=TARIFFS)
    assert summary["complete"] is True
    assert summary["source"] == "mixed"
    assert summary["known_attempts"] == 2
    assert summary["missing_attempts"] == 0
    assert summary["billable_attempts"] == 2
    assert summary["known_amount"] == "0.016"
    assert summary["amount"] == "0.016"
    assert summary["currency"] == "USD"

    incomplete = aggregate_attempt_costs(
        [
            {"model_requested": "gpt-6-luna", "potentially_billable": True, "usage": {"prompt_tokens": 1000, "completion_tokens": 500}},
            {"model_requested": "gpt-6-luna", "potentially_billable": True, "usage": None},
        ],
        tariffs=TARIFFS,
    )
    assert incomplete["complete"] is False
    assert incomplete["amount"] is None
    assert incomplete["known_amount"] == "0.006"
    assert incomplete["missing_attempts"] == 1
    assert incomplete["source"] == "mixed"

    # 401 не тарифицируется: отсутствие usage не делает итог неполным.
    non_billable = aggregate_attempt_costs(
        [{"model_requested": "gpt-6-luna", "potentially_billable": False, "usage": None}],
        tariffs=TARIFFS,
    )
    assert non_billable["complete"] is True
    assert non_billable["billable_attempts"] == 0
    assert non_billable["amount"] == "0"
    assert non_billable["known_amount"] is None
    assert non_billable["source"] == "unknown"


def test_recalculate_costs_from_records_offline_and_includes_failed_attempts():
    runs = [
        {"run_id": "r1", "model": "gpt-6-luna", "scenario_id": "t1", "repetition": 1},
        {"run_id": "r2", "model": "gpt-6-luna", "scenario_id": "t1", "repetition": 2},
    ]
    calls = [
        {
            "run_id": "r1",
            "model_requested": "gpt-6-luna",
            "potentially_billable": True,
            "usage": None,
            "cost": {"source": "gateway", "amount": "999", "complete": True},
        },
        {
            "run_id": "r1",
            "model_requested": "gpt-6-luna",
            "potentially_billable": True,
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
        },
        {
            "run_id": "r2",
            "model_requested": "gpt-6-luna",
            "potentially_billable": True,
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
        },
    ]
    recalculated = recalculate_costs_from_records(runs, calls, TARIFFS)
    by_run = {item["run_id"]: item for item in recalculated["runs"]}
    # r1: первая попытка без usage не тарифицируется по стоимости из записи,
    # а пересчитывается из usage -> unknown; итог неполный, но известная часть сохранена.
    assert by_run["r1"]["cost"]["complete"] is False
    assert by_run["r1"]["cost"]["known_amount"] == "0.006"
    assert by_run["r1"]["cost"]["missing_attempts"] == 1
    assert by_run["r2"]["cost"]["complete"] is True
    assert by_run["r2"]["cost"]["amount"] == "0.006"

    model = recalculated["models"]["gpt-6-luna"]
    assert model["complete"] is False
    assert model["amount"] is None
    assert model["known_amount"] == "0.012"
    assert model["runs"] == 2
    assert model["complete_runs"] == 1
    assert model["incomplete_runs"] == 1
    # Известная часть рассчитана по тарифу, но есть неизвестная попытка,
    # поэтому источник агрегата — mixed, а не подмена неизвестного нулём.
    assert model["source"] == "mixed"
