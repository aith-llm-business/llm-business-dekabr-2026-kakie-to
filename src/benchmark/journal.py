"""Локальные JSONL-журналы и manifest эксперимента checkpoint-3.2.

Структура: ``<base_dir>/<experiment_id>/``:
- ``runs.jsonl`` — одна запись на полный запуск;
- ``calls.jsonl`` — одна запись на HTTP-попытку;
- ``manifest.json`` — конфигурация, fingerprint и SHA-256 данных/промптов.

Записи только дописываются, прошлые эксперименты не перезаписываются.
Секреты, заголовки, URL, ключи и необработанные исключения не пишутся.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.pipeline.prompts import (
    PROFILE_PROMPT_VERSION,
    PROFILE_SYSTEM_PROMPT,
    RECOMMENDATION_PROMPT_VERSION,
    RECOMMENDATION_SYSTEM_PROMPT,
)

from .plan import SCHEMA_VERSION, config_fingerprint, utc_now_iso

EXPERIMENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
PROMPT_VERSIONS = {
    "profile_extraction": PROFILE_PROMPT_VERSION,
    "recommendation": RECOMMENDATION_PROMPT_VERSION,
}
PROMPT_VERSION_LABEL = f"profile={PROFILE_PROMPT_VERSION};recommendation={RECOMMENDATION_PROMPT_VERSION}"


class JournalError(Exception):
    """Ошибка журнала/эксперимента без секретов и сырых исключений."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str | None:
    try:
        return sha256_bytes(path.read_bytes())
    except OSError:
        return None


def validate_experiment_id(experiment_id: str) -> str:
    if not isinstance(experiment_id, str) or not EXPERIMENT_ID_RE.match(experiment_id):
        raise JournalError(
            "experiment_id должен состоять из латинских букв, цифр, точки, дефиса или подчёркивания "
            "и не содержать путей."
        )
    return experiment_id


def compute_hashes(root: Path, tariffs_path: Path | None = None) -> dict[str, Any]:
    """SHA-256 каталога, сценариев, промптов и (если есть) тарифов."""
    root = Path(root)
    tariffs = tariffs_path if tariffs_path is not None else root / "data" / "tariffs.json"
    profile_sha = sha256_text(PROFILE_SYSTEM_PROMPT)
    recommendation_sha = sha256_text(RECOMMENDATION_SYSTEM_PROMPT)
    return {
        "catalog_sha256": sha256_file(root / "data" / "catalog.json"),
        "scenarios_sha256": sha256_file(root / "data" / "scenarios_v2.json"),
        "tariffs_sha256": sha256_file(tariffs),
        "prompts_sha256": {
            "profile_extraction": profile_sha,
            "recommendation": recommendation_sha,
            "combined": sha256_text(profile_sha + ":" + recommendation_sha),
        },
        "prompt_versions": dict(PROMPT_VERSIONS),
    }


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        raise JournalError("Не удалось прочитать локальный журнал.")
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except Exception:
            raise JournalError(f"Повреждённая строка JSONL в {path.name} (строка {number}).")
        if not isinstance(item, dict):
            raise JournalError(f"Строка JSONL в {path.name} должна быть объектом (строка {number}).")
        records.append(item)
    return records


def _append_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> int:
    count = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for record in records:
            if not isinstance(record, Mapping):
                raise JournalError("Запись журнала должна быть объектом.")
            line = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            handle.write(line + "\n")
            count += 1
        handle.flush()
        try:
            os.fsync(handle.fileno())
        except OSError:
            pass
    return count


class ExperimentJournal:
    """Доступ к директории одного эксперимента."""

    def __init__(self, base_dir: Path, experiment_id: str) -> None:
        self.base_dir = Path(base_dir)
        self.experiment_id = validate_experiment_id(experiment_id)
        self.experiment_dir = self.base_dir / self.experiment_id
        self.runs_path = self.experiment_dir / "runs.jsonl"
        self.calls_path = self.experiment_dir / "calls.jsonl"
        self.manifest_path = self.experiment_dir / "manifest.json"
        self._existing_run_ids: set[str] | None = None
        self._existing_call_keys: set[tuple[Any, ...]] | None = None

    @property
    def exists(self) -> bool:
        return self.experiment_dir.exists()

    def open_or_create(
        self,
        *,
        config: Mapping[str, Any],
        hashes: Mapping[str, Any],
        resume: bool = False,
    ) -> dict[str, Any]:
        """Создаёт новый эксперимент или безопасно возобновляет существующий."""
        fingerprint = config_fingerprint(dict(config))
        if self.experiment_dir.exists():
            if not self.manifest_path.exists():
                raise JournalError(
                    "Директория эксперимента уже существует без manifest.json; выберите другой experiment_id."
                )
            if not resume:
                raise JournalError(
                    "Эксперимент уже существует. Укажите новый experiment_id или флаг --resume."
                )
            try:
                manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except Exception:
                raise JournalError("manifest.json повреждён или не читается.")
            if not isinstance(manifest, dict):
                raise JournalError("manifest.json должен быть объектом.")
            saved_fp = manifest.get("config_fingerprint")
            if saved_fp != fingerprint:
                raise JournalError(
                    "Конфигурация возобновляемого эксперимента отличается от manifest.json; "
                    "возобновление невозможно."
                )
            if manifest.get("hashes") != dict(hashes):
                raise JournalError(
                    "Хеши каталога/сценариев/промптов/тарифов отличаются от manifest.json; "
                    "возобновление невозможно."
                )
            return manifest
        self.experiment_dir.mkdir(parents=True, exist_ok=False)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": self.experiment_id,
            "created_at": utc_now_iso(),
            "config": dict(config),
            "config_fingerprint": fingerprint,
            "hashes": dict(hashes),
            "files": {"runs": "runs.jsonl", "calls": "calls.jsonl"},
        }
        _atomic_write_json(self.manifest_path, manifest)
        return manifest

    def read_runs(self) -> list[dict[str, Any]]:
        return _read_jsonl(self.runs_path)

    def read_calls(self) -> list[dict[str, Any]]:
        return _read_jsonl(self.calls_path)

    def read_manifest(self) -> dict[str, Any] | None:
        if not self.manifest_path.exists():
            return None
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            raise JournalError("manifest.json повреждён или не читается.")
        return data if isinstance(data, dict) else None

    def existing_run_ids(self) -> set[str]:
        if self._existing_run_ids is None:
            ids: set[str] = set()
            for record in self.read_runs():
                run_id = record.get("run_id")
                if isinstance(run_id, str) and run_id:
                    ids.add(run_id)
            self._existing_run_ids = ids
        return self._existing_run_ids

    def existing_call_keys(self) -> set[tuple[Any, ...]]:
        if self._existing_call_keys is None:
            keys: set[tuple[Any, ...]] = set()
            for record in self.read_calls():
                keys.add(
                    (
                        record.get("run_id"),
                        record.get("call_index"),
                        record.get("attempt_index"),
                    )
                )
            self._existing_call_keys = keys
        return self._existing_call_keys

    def append_calls(self, records: Iterable[Mapping[str, Any]]) -> int:
        new_records: list[Mapping[str, Any]] = []
        keys = self.existing_call_keys()
        for record in records:
            key = (record.get("run_id"), record.get("call_index"), record.get("attempt_index"))
            if key in keys:
                continue
            keys.add(key)
            new_records.append(record)
        written = _append_jsonl(self.calls_path, new_records) if new_records else 0
        return written

    def append_run(self, record: Mapping[str, Any]) -> int:
        run_id = record.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise JournalError("Запись запуска должна содержать run_id.")
        ids = self.existing_run_ids()
        if run_id in ids:
            return 0
        written = _append_jsonl(self.runs_path, [record])
        ids.add(run_id)
        return written


def open_experiment_journal(
    base_dir: str | Path,
    *,
    experiment_id: str,
    config: Mapping[str, Any],
    hashes: Mapping[str, Any],
    resume: bool = False,
) -> tuple[ExperimentJournal, dict[str, Any]]:
    journal = ExperimentJournal(Path(base_dir), experiment_id)
    manifest = journal.open_or_create(config=config, hashes=hashes, resume=resume)
    return journal, manifest


def manifest_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
