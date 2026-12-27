"""Проверка целостности сохранённого эксперимента full-v1."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from src.benchmark.journal import _read_jsonl, compute_hashes
from src.telemetry.usage import TOKEN_KEYS, canonical_usage

from .config import EconomicsError, ROOT

PRIVACY_PATTERNS: dict[str, re.Pattern[str]] = {
    "windows_absolute_path": re.compile(r"(?<![A-Za-z])[A-Za-z]:\\"),
    "unix_home_path": re.compile(r"/(?:Users|home)/"),
    "authorization_header": re.compile(r"\bBearer\s+\S+", re.IGNORECASE),
    "api_key_like": re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "url": re.compile(r"https?://", re.IGNORECASE),
}


def load_experiment(experiment_dir: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    directory = Path(experiment_dir)
    runs_path = directory / "runs.jsonl"
    calls_path = directory / "calls.jsonl"
    manifest_path = directory / "manifest.json"
    for path in (runs_path, calls_path, manifest_path):
        if not path.exists():
            raise EconomicsError(f"В директории эксперимента отсутствует {path.name}.")
    try:
        runs = _read_jsonl(runs_path)
        calls = _read_jsonl(calls_path)
    except Exception as exc:
        raise EconomicsError(f"Не удалось прочитать журналы эксперимента: {exc}") from exc
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise EconomicsError("manifest.json повреждён или не читается.") from exc
    if not isinstance(manifest, dict):
        raise EconomicsError("manifest.json должен быть JSON-объектом.")
    return runs, calls, manifest


def _aggregate_call_tokens(calls: list[Mapping[str, Any]]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for call in calls:
        canonical = canonical_usage(call.get("usage"))
        for key in TOKEN_KEYS:
            value = canonical.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                totals[key] = totals.get(key, 0) + value
    return totals


def _privacy_scan(directory: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for name in ("runs.jsonl", "calls.jsonl", "manifest.json"):
        path = directory / name
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            findings.append({"file": name, "pattern": "read_error"})
            continue
        for pattern_name, pattern in PRIVACY_PATTERNS.items():
            match = pattern.search(text)
            if match:
                findings.append(
                    {
                        "file": name,
                        "pattern": pattern_name,
                        "sample": match.group(0)[:80],
                    }
                )
    return findings


def verify_integrity(
    experiment_dir: str | Path,
    expected: Mapping[str, Any] | None = None,
    *,
    root: str | Path | None = ROOT,
    check_manifest_hashes: bool = True,
) -> dict[str, Any]:
    """Автоматически проверяет структуру, уникальность и согласованность журналов."""
    directory = Path(experiment_dir)
    runs, calls, manifest = load_experiment(directory)
    errors: list[str] = []

    run_ids = [run.get("run_id") for run in runs]
    call_keys = [(call.get("run_id"), call.get("call_index"), call.get("attempt_index")) for call in calls]
    unique_run_ids = {run_id for run_id in run_ids if isinstance(run_id, str) and run_id}
    duplicate_run_ids = len(run_ids) - len(unique_run_ids)
    duplicate_call_keys = len(call_keys) - len(set(call_keys))
    if duplicate_run_ids:
        errors.append(f"Обнаружены дубли run_id: {duplicate_run_ids}.")
    if duplicate_call_keys:
        errors.append(f"Обнаружены дубли ключей (run_id, call_index, attempt_index): {duplicate_call_keys}.")

    models = sorted({str(run.get("model")) for run in runs if run.get("model")})
    runs_per_model = {
        model: sum(1 for run in runs if run.get("model") == model)
        for model in models
    }
    scenario_ids = sorted({str(run.get("scenario_id")) for run in runs if run.get("scenario_id")})
    logical_calls = {(call.get("run_id"), call.get("call_index")) for call in calls}
    http_attempts = len(calls)

    # Повторения: для каждой пары модель×сценарий ровно N повторений 1..N.
    repetitions_seen: dict[tuple[str, str], list[Any]] = {}
    for run in runs:
        key = (str(run.get("model")), str(run.get("scenario_id")))
        repetitions_seen.setdefault(key, []).append(run.get("repetition"))
    rep_count = None
    if expected and isinstance(expected.get("repetitions"), int):
        rep_count = expected["repetitions"]
    elif repetitions_seen:
        counts = {len(values) for values in repetitions_seen.values()}
        rep_count = next(iter(counts)) if len(counts) == 1 else None
    repetition_errors = 0
    if rep_count:
        expected_reps = list(range(1, rep_count + 1))
        for key, reps in repetitions_seen.items():
            if sorted(reps) != expected_reps:
                repetition_errors += 1
                errors.append(f"Нарушены повторения для {key}: {reps}.")
    if len(repetitions_seen) != len(models) * len(scenario_ids):
        errors.append("Не все пары модель×сценарий представлены в журнале.")

    # Соответствие run_id между журналами и наличие вызовов у каждого запуска.
    calls_run_ids = {call.get("run_id") for call in calls if isinstance(call.get("run_id"), str)}
    missing_runs_in_calls = sorted(unique_run_ids - calls_run_ids)
    unknown_runs_in_calls = sorted(calls_run_ids - unique_run_ids)
    if missing_runs_in_calls:
        errors.append(f"У запусков нет LLM-вызовов: {len(missing_runs_in_calls)}.")
    if unknown_runs_in_calls:
        errors.append(f"В calls.jsonl есть неизвестные run_id: {len(unknown_runs_in_calls)}.")

    # Токены запусков должны равняться сумме usage по попыткам этого run_id.
    calls_by_run: dict[str, list[Mapping[str, Any]]] = {}
    for call in calls:
        run_id = call.get("run_id")
        if isinstance(run_id, str):
            calls_by_run.setdefault(run_id, []).append(call)
    token_mismatches: list[str] = []
    for run in runs:
        run_id = run.get("run_id")
        tokens = run.get("tokens")
        if not isinstance(run_id, str) or not isinstance(tokens, Mapping):
            continue
        summed = _aggregate_call_tokens(calls_by_run.get(run_id, []))
        for key in TOKEN_KEYS:
            if key in tokens:
                expected_value = summed.get(key, 0)
                value = tokens.get(key)
                if not isinstance(value, int) or isinstance(value, bool) or value != expected_value:
                    token_mismatches.append(f"{run_id}:{key}={value!r}, сумма по calls={expected_value}")
    if token_mismatches:
        errors.append(f"Расхождение токенов запусков и вызовов: {len(token_mismatches)}.")

    # Проверка ожидаемых контрольных значений (только для валидации, не для статистики).
    if expected is not None:
        checks = [
            ("runs", len(runs)),
            ("unique_run_ids", len(unique_run_ids)),
            ("models", len(models)),
            ("scenarios", len(scenario_ids)),
            ("logical_calls", len(logical_calls)),
            ("http_attempts", http_attempts),
        ]
        for key, actual in checks:
            if key in expected and int(expected[key]) != actual:
                errors.append(f"Ожидалось {key}={expected[key]}, получено {actual}.")
        if "runs_per_model" in expected:
            for model in models:
                if runs_per_model.get(model) != int(expected["runs_per_model"]):
                    errors.append(
                        f"Ожидалось запусков модели {model}={expected['runs_per_model']}, "
                        f"получено {runs_per_model.get(model, 0)}."
                    )

    # Манифест и хеши исходных данных/промптов/тарифов.
    manifest_info: dict[str, Any] = {
        "experiment_id": manifest.get("experiment_id"),
        "schema_version": manifest.get("schema_version"),
        "config_fingerprint": manifest.get("config_fingerprint"),
        "hashes_checked": False,
        "hashes_match": None,
    }
    if check_manifest_hashes and root is not None:
        root_path = Path(root)
        saved_hashes = manifest.get("hashes")
        if isinstance(saved_hashes, Mapping):
            current_hashes = compute_hashes(root_path)
            manifest_info["hashes_checked"] = True
            manifest_info["hashes_match"] = saved_hashes == current_hashes
            if saved_hashes != current_hashes:
                errors.append("Хеши manifest.json не совпадают с текущими данными/промптами/тарифами.")
        else:
            errors.append("В manifest.json отсутствует раздел hashes.")

    privacy_findings = _privacy_scan(directory)
    if privacy_findings:
        errors.append(f"Проверка обезличивания нашла совпадения: {len(privacy_findings)}.")

    return {
        "ok": not errors,
        "errors": errors,
        "experiment_dir": str(directory),
        "counts": {
            "runs": len(runs),
            "unique_run_ids": len(unique_run_ids),
            "models": len(models),
            "model_ids": models,
            "runs_per_model": runs_per_model,
            "scenarios": len(scenario_ids),
            "scenario_ids": scenario_ids,
            "repetitions": rep_count,
            "logical_calls": len(logical_calls),
            "http_attempts": http_attempts,
            "duplicate_run_ids": duplicate_run_ids,
            "duplicate_call_keys": duplicate_call_keys,
            "repetition_errors": repetition_errors,
            "token_mismatches": len(token_mismatches),
        },
        "manifest": manifest_info,
        "privacy": {
            "ok": not privacy_findings,
            "findings": privacy_findings,
            "checked_files": ["runs.jsonl", "calls.jsonl", "manifest.json"],
        },
    }
