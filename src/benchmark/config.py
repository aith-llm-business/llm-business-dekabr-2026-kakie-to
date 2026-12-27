"""Конфигурация benchmark без сети: окружение, проверки, безопасные сводки."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Mapping

from src.catalog.llm_client import (
    ALLOWED_CHAT_MODELS,
    ConfigError,
    EXPECTED_BASE_URL,
    ChatClient,
    _default_transport,
    client_from_env,
)
from src.catalog import load_catalog
from src.pipeline.scenarios import load_scenarios_v2
from src.telemetry.langfuse_adapter import parse_langfuse_config
from src.telemetry.usage import load_tariffs

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TARIFFS_PATH = ROOT / "data" / "tariffs.json"


def load_environment(
    env: Mapping[str, str] | None = None,
    *,
    env_file: str | Path | None = None,
) -> dict[str, str]:
    """Читает окружение процесса и (необязательно) .env без изменения os.environ.

    Значения из окружения процесса имеют приоритет над файлом. Возвращаемый
    словарь не печатается целиком: вызывающий код показывает только флаги.
    """
    if env is not None:
        return {str(key): "" if value is None else str(value) for key, value in env.items()}
    values: dict[str, str] = {}
    path = Path(env_file) if env_file is not None else ROOT / ".env"
    if path.exists():
        try:
            from dotenv import dotenv_values

            parsed = dotenv_values(path)
            for key, value in parsed.items():
                if value is not None:
                    values[str(key)] = str(value)
        except Exception:
            # Ошибка чтения .env не должна печатать содержимое или секреты.
            pass
    for key, value in os.environ.items():
        values[str(key)] = str(value)
    return values


def validate_config(env: Mapping[str, str], root: Path | None = None) -> dict[str, Any]:
    """Проверяет конфигурацию приложения, каталог, сценарии и тарифы без сети."""
    base = Path(root) if root is not None else ROOT
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {}

    api_key = (env.get("OPENROUTER_API_KEY") or "").strip()
    base_url = (env.get("OPENROUTER_API_URL") or "").strip().rstrip("/")
    chat_model = (env.get("CHAT_MODEL") or "").strip()
    llm_errors: list[str] = []
    if not api_key:
        llm_errors.append("OPENROUTER_API_KEY не задан.")
    else:
        checks["openrouter_api_key"] = "set"
    if base_url != EXPECTED_BASE_URL:
        llm_errors.append(f"OPENROUTER_API_URL должен совпадать с {EXPECTED_BASE_URL}.")
    if not chat_model:
        llm_errors.append("CHAT_MODEL не задан.")
    elif chat_model not in ALLOWED_CHAT_MODELS:
        llm_errors.append("CHAT_MODEL не входит в разрешённый список моделей.")
    checks["llm"] = {
        "ok": not llm_errors,
        "errors": llm_errors,
        "base_url_matches": base_url == EXPECTED_BASE_URL,
        "chat_model_allowed": chat_model in ALLOWED_CHAT_MODELS,
        "chat_model": chat_model if chat_model in ALLOWED_CHAT_MODELS else None,
        "allowed_models": list(ALLOWED_CHAT_MODELS),
    }
    errors.extend(llm_errors)

    lf = parse_langfuse_config(env)
    lf_errors: list[str] = []
    raw_enabled = (env.get("LANGFUSE_ENABLED") or "").strip().lower() in {"1", "true", "yes", "on", "да"}
    if raw_enabled and not lf.get("enabled"):
        if lf.get("reason") == "missing_credentials":
            lf_errors.append("LANGFUSE_ENABLED=true, но LANGFUSE_PUBLIC_KEY/SECRET_KEY не заданы полностью.")
    checks["langfuse"] = {
        "enabled": bool(lf.get("enabled")),
        "reason": lf.get("reason"),
        "base_url_set": bool(lf.get("base_url")),
        "errors": lf_errors,
    }
    errors.extend(lf_errors)
    if not raw_enabled:
        warnings.append("Langfuse выключен (LANGFUSE_ENABLED не true): трассировка не отправляется.")

    catalog: list[dict[str, Any]] | None = None
    try:
        catalog = load_catalog(base / "data" / "catalog.json")
        checks["catalog"] = {"ok": True, "items": len(catalog)}
    except Exception:
        checks["catalog"] = {"ok": False}
        errors.append("Каталог не прошёл проверку data/catalog.json.")

    scenarios = None
    if catalog is not None:
        try:
            scenarios = load_scenarios_v2(base, catalog)
            checks["scenarios"] = {"ok": True, "count": len(scenarios)}
        except Exception:
            checks["scenarios"] = {"ok": False}
            errors.append("Сценарии не прошли проверку data/scenarios_v2.json.")
    else:
        checks["scenarios"] = {"ok": False, "count": 0}

    tariffs_path = base / "data" / "tariffs.json"
    try:
        tariffs = load_tariffs(tariffs_path) if tariffs_path.exists() else None
        if tariffs is None:
            checks["tariffs"] = {"ok": True, "configured_models": []}
            warnings.append("data/tariffs.json отсутствует: расчётная стоимость по тарифам недоступна.")
        else:
            configured = []
            models = tariffs.get("models") or {}
            for model, rates in models.items():
                if isinstance(rates, Mapping) and any(
                    isinstance(rates.get(key), (int, float)) and not isinstance(rates.get(key), bool)
                    for key in ("prompt_tokens", "completion_tokens", "cached_tokens")
                ):
                    configured.append(model)
            checks["tariffs"] = {
                "ok": True,
                "currency": tariffs.get("currency"),
                "unit_tokens": tariffs.get("unit_tokens"),
                "configured_models": configured,
            }
            if not configured:
                warnings.append(
                    "В data/tariffs.json нет заполненных ставок: стоимость по тарифам неизвестна "
                    "и не подменяется нулём."
                )
    except Exception:
        checks["tariffs"] = {"ok": False}
        errors.append("Конфигурация тарифов data/tariffs.json невалидна.")

    checks["env_summary"] = {
        "langfuse_enabled": bool(lf.get("enabled")),
        "tariffs_currency": (checks.get("tariffs") or {}).get("currency"),
    }
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
    }


def make_client_factory(env: Mapping[str, str]) -> Callable[[str, Any], Any]:
    """Фабрика реальных клиентов Disputa; транспорт оборачивается лимитером попыток."""

    api_key = (env.get("OPENROUTER_API_KEY") or "").strip()
    base_url = (env.get("OPENROUTER_API_URL") or "").strip().rstrip("/")

    def factory(model: str, limiter: Any = None) -> ChatClient:
        # Та же проверка endpoint/allowlist/ключа, что и у существующего клиента.
        client_from_env(env, model=model)
        transport = _default_transport
        if limiter is not None:
            transport = limiter.wrap(transport)
        return ChatClient(
            api_key=api_key,
            base_url=base_url,
            model=model,
            transport=transport,
        )

    return factory
