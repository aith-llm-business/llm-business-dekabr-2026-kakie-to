"""Офлайн-пересчёт экономики full-v1: стоимость, бюджет, сервер, графики, отчёт.

Команда не читает .env, не обращается к сети и не вызывает LLM API. Все данные
берутся из сохранённых журналов docs/experiments/full-v1 и версионированных
конфигураций data/economics_config_v1.json и data/tariffs_economics_v1.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmark.stats import compute_statistics  # noqa: E402
from src.economics import (  # noqa: E402
    EconomicsError,
    compute_api_economics,
    compute_costs,
    compute_server_economics,
    load_economics_config,
    load_economics_tariffs,
    load_experiment,
    verify_integrity,
)
from src.economics.charts import create_charts  # noqa: E402
from src.economics.config import load_json  # noqa: E402
from src.economics.report import build_report  # noqa: E402

CALL_COLUMNS = [
    "record_type",
    "run_id",
    "model",
    "scenario_id",
    "repetition",
    "step",
    "call_index",
    "attempt_index",
    "call_status",
    "error_code",
    "http_status",
    "provider",
    "model_requested",
    "model_returned",
    "model_version",
    "potentially_billable",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cached_tokens",
    "cache_creation_tokens",
    "reasoning_tokens",
    "ordinary_input_tokens",
    "cost_usd",
    "cost_basis",
    "cost_source",
    "cost_complete",
    "assumption_note",
]
RUN_COLUMNS = [
    "record_type",
    "run_id",
    "model",
    "scenario_id",
    "repetition",
    "pipeline_status",
    "solved",
    "duration_ms",
    "http_attempts",
    "logical_llm_calls",
    "call_records",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cached_tokens",
    "cache_creation_tokens",
    "reasoning_tokens",
    "cost_usd",
    "known_cost_usd",
    "cost_complete",
    "unknown_calls",
]


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _json_default(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"Неподдерживаемый тип: {type(value).__name__}")


def _clean_for_json(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _clean_for_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_for_json(item) for item in value]
    return value


def _write_csv(path: Path, records: list[Mapping[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            row: dict[str, Any] = {}
            for column in columns:
                value = record.get(column)
                if isinstance(value, bool):
                    row[column] = "true" if value else "false"
                elif value is None:
                    row[column] = ""
                else:
                    row[column] = value
            writer.writerow(row)


def _scenario_by_id(root: Path, scenario_id: str) -> dict[str, Any]:
    data = load_json(root / "data" / "scenarios_v2.json")
    if isinstance(data, dict):
        items = data.get("scenarios", [])
    elif isinstance(data, list):
        items = data
    else:
        items = []
    for item in items:
        if isinstance(item, Mapping) and item.get("id") == scenario_id:
            return dict(item)
    return {}


def run(experiment_dir: Path, output_dir: Path, root: Path) -> dict[str, Any]:
    config = load_economics_config(root / "data" / "economics_config_v1.json")
    tariffs = load_economics_tariffs(root / config.get("tariffs_file", "data/tariffs_economics_v1.json"))
    runs, calls, _manifest = load_experiment(experiment_dir)
    expected = config["experiment"].get("expected", {})
    integrity = verify_integrity(experiment_dir, expected, root=root)
    if not integrity["ok"]:
        raise EconomicsError("Проверка целостности не пройдена: " + "; ".join(integrity["errors"]))

    stats = compute_statistics(runs, calls, tariffs=None)
    costs = compute_costs(runs, calls, tariffs)
    api = compute_api_economics(costs, config["business"], tariffs)
    server = compute_server_economics(config, runs, calls, costs)

    derived_dir = experiment_dir
    derived_calls = derived_dir / "derived_calls_cost_v1.csv"
    derived_runs = derived_dir / "derived_runs_cost_v1.csv"
    derived_summary = derived_dir / "economics_summary_v1.json"
    _write_csv(derived_calls, costs["calls"], CALL_COLUMNS)
    _write_csv(derived_runs, costs["runs"], RUN_COLUMNS)

    figures_dir = output_dir / "figures"
    charts_raw = create_charts(
        api_economics=api,
        server=server,
        business_tasks=int(config["business"]["successful_tasks_per_month"]),
        output_dir=figures_dir,
    )

    def _rel_figure(path: str) -> str:
        try:
            return Path(path).resolve().relative_to(output_dir.resolve()).as_posix()
        except ValueError:
            return Path(path).as_posix()

    charts = {
        "main_png": _rel_figure(charts_raw["main"][0]),
        "main_svg": _rel_figure(charts_raw["main"][1]),
        "cheap_png": _rel_figure(charts_raw["cheap_models"][0]),
        "cheap_svg": _rel_figure(charts_raw["cheap_models"][1]),
        "achievable_intersections": charts_raw.get("achievable_intersections", []),
    }

    derived_files = {
        "calls": _relative(derived_calls, root),
        "runs": _relative(derived_runs, root),
        "summary": _relative(derived_summary, root),
    }
    integrity_summary = dict(integrity)
    integrity_summary["experiment_dir"] = _relative(experiment_dir, root)
    summary_payload = {
        "experiment_id": config["experiment"]["experiment_id"],
        "config_version": config["version"],
        "tariffs_version": tariffs["version"],
        "date": config["date"],
        "integrity": integrity_summary,
        "statistics": stats,
        "costs": {"models": costs["models"]},
        "api_economics": api,
        "server_economics": server,
        "derived_files": derived_files,
        "figures": charts,
    }
    derived_summary.write_text(
        json.dumps(_clean_for_json(summary_payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    analysis = {
        "config": config,
        "tariffs": tariffs,
        "integrity": integrity,
        "stats": stats,
        "costs": costs,
        "api": api,
        "server": server,
        "runs": runs,
        "calls": calls,
        "derived_files": derived_files,
        "charts": charts,
        "n8_scenario": _scenario_by_id(root, "n8"),
    }
    report_text = build_report(analysis)
    report_path = output_dir / "economics.md"
    report_path.write_text(report_text, encoding="utf-8")

    return {
        "integrity": integrity,
        "costs": costs,
        "api": api,
        "server": server,
        "charts": charts,
        "derived_files": derived_files,
        "report": _relative(report_path, root),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Офлайн-расчёт экономики LLM-пайплайна по сохранённым журналам full-v1."
    )
    parser.add_argument(
        "--experiment-dir",
        default=str(ROOT / "docs" / "experiments" / "full-v1"),
        help="Директория с runs.jsonl, calls.jsonl и manifest.json.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "docs"),
        help="Куда записать docs/economics.md и figures/*.",
    )
    args = parser.parse_args(argv)
    try:
        result = run(Path(args.experiment_dir), Path(args.output_dir), ROOT)
    except EconomicsError as exc:
        print(f"Ошибка экономического расчёта: {exc}", file=sys.stderr)
        return 2
    integrity = result["integrity"]
    print("Целостность журналов: OK")
    print(f"  запусков: {integrity['counts']['runs']}, моделей: {integrity['counts']['models']}, "
          f"логических вызовов: {integrity['counts']['logical_calls']}, "
          f"HTTP-попыток: {integrity['counts']['http_attempts']}")
    print("Стоимость эксперимента full-v1 по моделям, USD:")
    for model, item in result["costs"]["models"].items():
        print(
            f"  {model}: solved={item['solved']}/{item['runs']}, "
            f"cost={item['cost_usd']}, per_solved={item['cost_per_solved_usd']}"
        )
    server = result["server"]
    print(
        "Сервер GPT-OSS-20B: "
        f"T={server['compute_time_seconds']} c/задача, "
        f"capacity={server['capacity_tasks_per_month']} задач/мес, "
        f"fixed={server['fixed']['fixed_server']} USD/мес, "
        f"cost@27000={server['cost_at_business_tasks']} USD/мес"
    )
    print("Пересечения API и сервера:")
    for model, item in server["intersections"].items():
        print(f"  {model}: {item['tasks']} задач/мес ({item['status']})")
    print(f"Отчёт: {result['report']}")
    print(f"Производные таблицы: {result['derived_files']['calls']}, {result['derived_files']['runs']}")
    print(f"Графики: {result['charts']['main_png']}, {result['charts']['cheap_png']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
