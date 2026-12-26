"""CLI benchmark checkpoint-3.2: config-check, dry-run, smoke, full, stats."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from src.catalog import load_catalog
from src.pipeline.scenarios import load_scenarios_v2
from src.telemetry.langfuse_adapter import create_adapter
from src.telemetry.usage import load_tariffs

from .config import ROOT, load_environment, validate_config
from .journal import JournalError
from .plan import PlanError, build_plan, format_plan
from .runner import BenchmarkError, run_benchmark_from_env
from .stats import StatsError, format_statistics, load_statistics, statistics_to_json


def _parse_list(value: str | None) -> list[str] | None:
    if value is None:
        return None
    text = value.strip()
    if not text or text.lower() == "all":
        return None
    return [item.strip() for item in text.split(",") if item.strip()]


def _add_plan_arguments(parser: argparse.ArgumentParser, *, include_preset: bool) -> None:
    if include_preset:
        parser.add_argument(
            "--preset",
            choices=("smoke", "full"),
            default="full",
            help="Пресет плана (dry-run): smoke = t1+n10, full = все 30 сценариев.",
        )
    parser.add_argument("--models", default=None, help="Список моделей через запятую (по умолчанию все 5).")
    parser.add_argument("--scenarios", default=None, help="Список id сценариев через запятую (по умолчанию пресет).")
    parser.add_argument("--repetitions", type=int, default=None, help="Число повторений (smoke=1, full=3).")
    parser.add_argument("--seed", type=int, default=42, help="Seed воспроизводимого перемешивания порядка моделей.")
    parser.add_argument("--experiment-id", default=None, help="Идентификатор эксперимента (латиница, цифры, . _ -).")


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    _add_plan_arguments(parser, include_preset=False)
    parser.add_argument("--output-dir", default=str(ROOT / "runs"), help="Базовая директория локальных экспериментов.")
    parser.add_argument("--resume", action="store_true", help="Продолжить существующий эксперимент без дублей.")
    parser.add_argument("--max-http-attempts", type=int, default=None, help="Общий лимит HTTP-попыток на эксперимент.")
    parser.add_argument("--max-cost", default=None, help="Ориентир денежного лимита (остановка только при достоверных данных).")
    parser.add_argument("--cost-currency", default="USD", help="Валюта денежного лимита (по умолчанию USD).")
    parser.add_argument("--env-file", default=None, help="Путь к .env (по умолчанию корневой .env, если существует).")


def _load_validated_data(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    catalog = load_catalog(root / "data" / "catalog.json")
    scenarios = load_scenarios_v2(root, catalog)
    return catalog, scenarios


def _fmt_share(value: Any) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def _summary_for_output(summary: dict[str, Any]) -> dict[str, Any]:
    return summary


def _cmd_config_check(args: argparse.Namespace) -> int:
    env = load_environment(env_file=args.env_file)
    report = validate_config(env, root=ROOT)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print("Проверка конфигурации (без сети): " + ("OK" if report["ok"] else "ОШИБКА"))
        for error in report["errors"]:
            print(f"  Ошибка: {error}")
        for warning in report["warnings"]:
            print(f"  Предупреждение: {warning}")
        checks = report["checks"]
        print(f"  LLM: {'ok' if checks['llm']['ok'] else 'ошибка'}; модели: {', '.join(checks['llm']['allowed_models'])}")
        print(
            "  Langfuse: "
            + ("включён" if checks["langfuse"]["enabled"] else f"выключен ({checks['langfuse']['reason']})")
        )
        print(f"  Каталог: {'ok' if checks['catalog']['ok'] else 'ошибка'} ({checks['catalog'].get('items', 0)} позиций)")
        print(
            f"  Сценарии: {'ok' if checks['scenarios']['ok'] else 'ошибка'} "
            f"({checks['scenarios'].get('count', 0)} сценариев)"
        )
        print(f"  Тарифы: {'ok' if checks['tariffs']['ok'] else 'ошибка'}")
    return 0 if report["ok"] else 2


def _cmd_dry_run(args: argparse.Namespace) -> int:
    try:
        _catalog, scenarios = _load_validated_data(ROOT)
        plan = build_plan(
            scenarios,
            preset=args.preset,
            models=_parse_list(args.models),
            scenario_ids=_parse_list(args.scenarios),
            repetitions=args.repetitions,
            seed=args.seed,
            experiment_id=args.experiment_id,
        )
    except Exception as exc:
        print(f"Ошибка плана: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(format_plan(plan))
    return 0


def _cmd_run(args: argparse.Namespace, preset: str) -> int:
    try:
        env = load_environment(env_file=args.env_file)
        report = validate_config(env, root=ROOT)
        if not report["ok"]:
            print("Конфигурация не прошла проверку:", file=sys.stderr)
            for error in report["errors"]:
                print(f"- {error}", file=sys.stderr)
            return 2
        _catalog, scenarios = _load_validated_data(ROOT)
        plan = build_plan(
            scenarios,
            preset=preset,
            models=_parse_list(args.models),
            scenario_ids=_parse_list(args.scenarios),
            repetitions=args.repetitions,
            seed=args.seed,
            experiment_id=args.experiment_id,
        )
        adapter = create_adapter(env)
        try:
            summary = run_benchmark_from_env(
                plan,
                env=env,
                base_dir=args.output_dir,
                root=ROOT,
                resume=args.resume,
                max_http_attempts=args.max_http_attempts,
                max_cost=args.max_cost,
                cost_currency=args.cost_currency,
                langfuse_adapter=adapter,
                progress=lambda line: print(line, file=sys.stderr),
            )
        finally:
            try:
                adapter.shutdown()
            except Exception:
                pass
    except (BenchmarkError, PlanError, JournalError) as exc:
        print(f"Ошибка benchmark: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        # Без вывода сырых исключений и секретов.
        print(f"Ошибка benchmark: {type(exc).__name__}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(_summary_for_output(summary), ensure_ascii=False, indent=2, sort_keys=True))
    else:
        _print_summary(summary)
    return 0


def _print_summary(summary: dict[str, Any]) -> None:
    print(f"Эксперимент: {summary['experiment_id']}")
    print(f"Директория: {summary['experiment_dir']}")
    print(
        f"Запуски: запланировано {summary['planned_runs']}, выполнено {summary['executed_runs']}, "
        f"пропущено (resume) {summary['skipped_runs']}, всего в журнале {summary['recorded_runs']}"
    )
    print(
        f"Решено: {summary.get('solved_runs', 0)} из {summary.get('recorded_runs', 0)} "
        f"({_fmt_share(summary.get('solved_share'))})"
    )
    print(f"HTTP-попыток использовано: {summary['attempts_used']} (лимит: {summary['max_http_attempts']})")
    print(f"Причина остановки: {summary['stop_reason']}")
    cost = summary.get("cost") or {}
    print(
        f"Стоимость: reliable={cost.get('reliable')}, known_amount={cost.get('known_amount')} "
        f"{cost.get('currency')}, limit={cost.get('limit')}"
    )
    print(
        "Langfuse: "
        + ("включён" if (summary.get("langfuse") or {}).get("enabled") else f"выключен ({(summary.get('langfuse') or {}).get('reason')})")
    )
    for warning in summary.get("warnings") or []:
        print(f"Предупреждение: {warning}")


def _cmd_stats(args: argparse.Namespace) -> int:
    try:
        if args.experiment_dir:
            experiment_dir = Path(args.experiment_dir)
        elif args.experiment_id:
            experiment_dir = Path(args.output_dir) / args.experiment_id
        else:
            print("Укажите --experiment-id или --experiment-dir.", file=sys.stderr)
            return 2
        tariffs = None
        tariff_path = Path(args.tariffs)
        if tariff_path.exists():
            tariffs = load_tariffs(tariff_path)
        stats = load_statistics(experiment_dir, tariffs=tariffs)
    except (StatsError, ValueError) as exc:
        print(f"Ошибка статистики: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(statistics_to_json(stats))
    else:
        print(format_statistics(stats))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.benchmark",
        description="Benchmark и офлайн-статистика LLM-пайплайна checkpoint-3.2.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("config-check", help="Проверить конфигурацию без сети.")
    p_check.add_argument("--env-file", default=None, help="Путь к .env (по умолчанию корневой .env, если существует).")
    p_check.add_argument("--json", action="store_true", help="Вывести отчёт в JSON.")
    p_check.set_defaults(handler=_cmd_config_check)

    p_dry = sub.add_parser("dry-run", help="Показать план эксперимента без сети.")
    _add_plan_arguments(p_dry, include_preset=True)
    p_dry.add_argument("--json", action="store_true", help="Вывести план в JSON.")
    p_dry.set_defaults(handler=_cmd_dry_run, json=False)

    p_smoke = sub.add_parser("smoke", help="Smoke: t1 и n10, все 5 моделей, 1 повторение (реальные вызовы).")
    _add_run_arguments(p_smoke)
    p_smoke.add_argument("--json", action="store_true", help="Вывести сводку в JSON.")
    p_smoke.set_defaults(handler=lambda args: _cmd_run(args, "smoke"))

    p_full = sub.add_parser("full", help="Полный benchmark: 30 сценариев × 5 моделей × 3 повторения (реальные вызовы).")
    _add_run_arguments(p_full)
    p_full.add_argument("--json", action="store_true", help="Вывести сводку в JSON.")
    p_full.set_defaults(handler=lambda args: _cmd_run(args, "full"))

    p_stats = sub.add_parser("stats", help="Офлайн-статистика по локальным журналам без сети.")
    p_stats.add_argument("--experiment-id", default=None, help="Идентификатор эксперимента.")
    p_stats.add_argument("--experiment-dir", default=None, help="Прямой путь к директории эксперимента.")
    p_stats.add_argument("--output-dir", default=str(ROOT / "runs"), help="Базовая директория экспериментов.")
    p_stats.add_argument("--tariffs", default=str(ROOT / "data" / "tariffs.json"), help="Файл тарифов для пересчёта.")
    p_stats.add_argument("--json", action="store_true", help="Вывести статистику в JSON.")
    p_stats.set_defaults(handler=_cmd_stats)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
