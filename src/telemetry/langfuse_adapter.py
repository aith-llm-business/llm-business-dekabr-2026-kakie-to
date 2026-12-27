"""Опциональная интеграция Langfuse SDK (5.3.0) без влияния на пайплайн.

Интеграция выключена по умолчанию. Включается только явным
``LANGFUSE_ENABLED=true`` и полными ключами. При отключении, отсутствии SDK
или недоступности сервиса пайплайн и локальные JSONL-журналы работают как
обычно: ошибки наблюдаемости подавляются и не попадают в секреты/логи.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Mapping

PIPELINE_VERSION = "checkpoint-3.2"
TRACE_NAME = "pc_builder_request"
SCORE_NAMES = (
    "task_solved",
    "budget_valid",
    "compatibility_valid",
    "catalog_valid",
    "response_valid",
    "critical_requirements_valid",
)
ALLOWED_USAGE_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cached_tokens",
    "cache_creation_tokens",
    "reasoning_tokens",
)
_TRUTHY = {"1", "true", "yes", "on", "да"}
_FALSY = {"", "0", "false", "no", "off", "нет"}


def parse_bool_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY
    return False


def parse_langfuse_config(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Безопасно разбирает LANGFUSE_* без возврата секретов наружу."""
    source = env if env is not None else os.environ
    raw_enabled = source.get("LANGFUSE_ENABLED", "")
    enabled = parse_bool_flag(raw_enabled)
    public_key = (source.get("LANGFUSE_PUBLIC_KEY") or "").strip()
    secret_key = (source.get("LANGFUSE_SECRET_KEY") or "").strip()
    base_url = (source.get("LANGFUSE_BASE_URL") or "").strip()
    reason: str | None = None
    if not enabled:
        reason = "disabled"
    elif not public_key or not secret_key:
        reason = "missing_credentials"
    return {
        "enabled": enabled and reason is None,
        "reason": reason,
        "public_key": public_key,
        "secret_key": secret_key,
        "base_url": base_url,
    }


class LangfuseAdapter:
    """Обёртка над клиентом Langfuse; умеет безопасно деградировать до no-op."""

    def __init__(
        self,
        *,
        client: Any | None = None,
        propagate_attributes: Callable[..., Any] | None = None,
        enabled: bool = False,
        reason: str | None = None,
        version: str = PIPELINE_VERSION,
    ) -> None:
        self._client = client if enabled else None
        self._propagate_attributes = propagate_attributes
        self._reason = reason or (None if self._client is not None else "disabled")
        self._version = version
        self.warnings: list[str] = []

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @property
    def reason(self) -> str | None:
        return self._reason

    def _warn(self, code: str) -> None:
        if code not in self.warnings:
            self.warnings.append(code)

    def start_trace(self, meta: Mapping[str, Any]) -> "LangfuseRunTracer | None":
        if self._client is None:
            return None
        try:
            tracer = LangfuseRunTracer(
                client=self._client,
                propagate_attributes=self._propagate_attributes,
                meta=meta,
                version=self._version,
            )
            if not tracer.start():
                self._warn("langfuse_trace_start_error")
                return None
            return tracer
        except Exception:
            self._warn("langfuse_trace_start_error")
            return None

    def flush(self) -> bool:
        if self._client is None:
            return True
        try:
            flush = getattr(self._client, "flush", None)
            if callable(flush):
                flush()
            return True
        except Exception:
            self._warn("langfuse_flush_error")
            return False

    def shutdown(self) -> bool:
        if self._client is None:
            return True
        try:
            shutdown = getattr(self._client, "shutdown", None)
            if callable(shutdown):
                shutdown()
            return True
        except Exception:
            self._warn("langfuse_shutdown_error")
            return False


def _safe_metadata(value: Any) -> Any:
    """Оставляет только безопасные примитивы для metadata Langfuse."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:500]
    if isinstance(value, (list, tuple)):
        return [_safe_metadata(item) for item in value[:50]]
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(key, str) and len(result) < 50:
                result[key] = _safe_metadata(item)
        return result
    return str(value)[:200]


def _observation_trace_id(obs: Any) -> str | None:
    """Возвращает 32-символьный trace id наблюдения без публичного API SDK."""
    direct = getattr(obs, "trace_id", None)
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    span = getattr(obs, "_otel_span", None)
    if span is not None:
        try:
            context = span.get_span_context()
            trace_id = int(context.trace_id)
            if trace_id > 0:
                return f"{trace_id:032x}"
        except Exception:
            pass
    return None


def _usage_details(call: Mapping[str, Any]) -> dict[str, int] | None:
    usage = call.get("usage")
    if not isinstance(usage, Mapping):
        aggregate = call.get("attempt_usage")
        if isinstance(aggregate, Mapping):
            usage = aggregate.get("usage")
    if not isinstance(usage, Mapping):
        return None
    details: dict[str, int] = {}
    for key in ALLOWED_USAGE_KEYS:
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            details[key] = value
    return details or None


class LangfuseRunTracer:
    """Один trace ``pc_builder_request`` на полный запуск пайплайна."""

    def __init__(
        self,
        *,
        client: Any,
        propagate_attributes: Callable[..., Any] | None,
        meta: Mapping[str, Any],
        version: str = PIPELINE_VERSION,
    ) -> None:
        self._client = client
        self._propagate_attributes = propagate_attributes
        self._meta = dict(meta)
        self._version = version
        self._stack: list[dict[str, Any]] = []
        self._root: dict[str, Any] | None = None
        self._propagate_cm: Any = None
        self._active = False
        self.trace_id: str | None = None
        self._failed = False

    @property
    def active(self) -> bool:
        return self._active

    def _trace_metadata(self) -> dict[str, Any]:
        meta = self._meta
        return _safe_metadata(
            {
                "experiment_id": meta.get("experiment_id"),
                "run_id": meta.get("run_id"),
                "scenario_id": meta.get("scenario_id"),
                "model": meta.get("model"),
                "repetition": meta.get("repetition"),
                "prompt_version": meta.get("prompt_version"),
                "pipeline_version": meta.get("pipeline_version", self._version),
            }
        )

    def _trace_tags(self) -> list[str]:
        meta = self._meta
        tags: list[str] = ["checkpoint-3"]
        model = meta.get("model")
        if isinstance(model, str) and model:
            tags.append(model)
        group = meta.get("scenario_group") or meta.get("group")
        if isinstance(group, str) and group:
            tags.append(group)
        return tags

    def start(self) -> bool:
        if self._active:
            return True
        try:
            metadata = self._trace_metadata()
            tags = self._trace_tags()
            if callable(self._propagate_attributes):
                self._propagate_cm = self._propagate_attributes(
                    trace_name=TRACE_NAME,
                    tags=tags,
                    metadata=metadata,
                    version=self._meta.get("pipeline_version", self._version),
                )
                if self._propagate_cm is not None:
                    self._propagate_cm.__enter__()
            root_cm = self._client.start_as_current_observation(
                name=TRACE_NAME,
                as_type="span",
                metadata=metadata,
                version=self._meta.get("pipeline_version", self._version),
            )
            root_obs = root_cm.__enter__()
            self._root = {"cm": root_cm, "obs": root_obs}
            trace_id = _observation_trace_id(root_obs)
            self.trace_id = trace_id
            self._active = True
            return True
        except Exception:
            self._cleanup_after_failure()
            return False

    def _cleanup_after_failure(self) -> None:
        if self._root is not None:
            try:
                self._root["cm"].__exit__(None, None, None)
            except Exception:
                pass
            self._root = None
        if self._propagate_cm is not None:
            try:
                self._propagate_cm.__exit__(None, None, None)
            except Exception:
                pass
            self._propagate_cm = None
        self._stack.clear()
        self._active = False

    def _open(self, name: str, *, as_type: str = "span", metadata: Any = None, model: Any = None, model_parameters: Any = None) -> Any | None:
        if not self._active:
            return None
        try:
            kwargs: dict[str, Any] = {
                "name": name,
                "as_type": as_type,
                "metadata": _safe_metadata(metadata) if metadata else None,
                "version": self._meta.get("pipeline_version", self._version),
            }
            if model is not None:
                kwargs["model"] = model
            if model_parameters:
                safe_params = _safe_metadata(model_parameters)
                if isinstance(safe_params, dict):
                    kwargs["model_parameters"] = safe_params
            cm = self._client.start_as_current_observation(**kwargs)
            obs = cm.__enter__()
            self._stack.append({"name": name, "cm": cm, "obs": obs, "type": as_type})
            return obs
        except Exception:
            self._failed = True
            return None

    def _close(self, name: str, *, metadata: Any = None, output: Any = None, level: Any = None, status_message: Any = None) -> None:
        if not self._stack:
            return
        index = None
        for position in range(len(self._stack) - 1, -1, -1):
            if self._stack[position]["name"] == name:
                index = position
                break
        if index is None:
            return
        entry = self._stack.pop(index)
        try:
            update_kwargs: dict[str, Any] = {}
            if metadata:
                update_kwargs["metadata"] = _safe_metadata(metadata)
            if output is not None:
                update_kwargs["output"] = _safe_metadata(output)
            if level is not None:
                update_kwargs["level"] = level
            if status_message is not None:
                update_kwargs["status_message"] = str(status_message)[:200]
            if update_kwargs:
                entry["obs"].update(**update_kwargs)
        except Exception:
            self._failed = True
        if index == len(self._stack):
            try:
                entry["cm"].__exit__(None, None, None)
            except Exception:
                self._failed = True

    # --- хуки пайплайна ---

    def stage_started(self, name: str, metadata: Mapping[str, Any] | None = None) -> None:
        self._open(name, as_type="span", metadata=metadata)

    def stage_finished(
        self,
        name: str,
        *,
        metadata: Mapping[str, Any] | None = None,
        output: Any = None,
        level: str | None = None,
        status_message: str | None = None,
    ) -> None:
        self._close(name, metadata=metadata, output=output, level=level, status_message=status_message)

    def generation_started(self, meta: Mapping[str, Any]) -> None:
        step = meta.get("step") or "llm"
        metadata = {
            "step": meta.get("step"),
            "call_index": meta.get("call_index"),
            "prompt_version": meta.get("prompt_version"),
            "prompt_sha256": meta.get("prompt_sha256"),
            "model_requested": meta.get("model_requested"),
        }
        self._open(
            f"llm_{step}",
            as_type="generation",
            metadata=metadata,
            model=meta.get("model_requested"),
        )

    def generation_finished(self, call: Mapping[str, Any]) -> None:
        if not isinstance(call, Mapping):
            return
        step = call.get("step") or "llm"
        name = f"llm_{step}"
        if not any(entry["name"] == name and entry["type"] == "generation" for entry in self._stack):
            return
        status = call.get("status")
        level = "ERROR" if status == "error" else None
        error_code = call.get("error_code")
        status_message = None
        if status == "error":
            status_message = str(error_code or call.get("error_type") or "error")
        metadata = {
            "step": call.get("step"),
            "call_index": call.get("call_index"),
            "prompt_version": call.get("prompt_version"),
            "prompt_sha256": call.get("prompt_sha256"),
            "status": status,
            "duration_ms": call.get("duration_ms"),
            "error_code": error_code,
            "error_type": call.get("error_type"),
            "model_requested": call.get("model_requested"),
            "model_returned": call.get("model_returned"),
            "provider": call.get("provider"),
            "model_version": call.get("model_version"),
            "attempt_count": call.get("attempt_count"),
            "request_params": call.get("request_params"),
            "attempts": [
                {
                    "attempt_index": attempt.get("attempt_index"),
                    "status": attempt.get("status"),
                    "http_status": attempt.get("http_status"),
                    "error_code": attempt.get("error_code"),
                    "duration_ms": attempt.get("duration_ms"),
                    "retry_delay_ms": attempt.get("retry_delay_ms"),
                }
                for attempt in (call.get("attempts") or [])
                if isinstance(attempt, Mapping)
            ],
        }
        usage_details = _usage_details(call)
        model = call.get("model_returned") or call.get("model_requested")
        output = {
            "status": status,
            "model": model,
            "attempt_count": call.get("attempt_count"),
        }
        # _close обновляет observation; usage_details и model передаются отдельно.
        if not self._stack:
            return
        index = None
        for position in range(len(self._stack) - 1, -1, -1):
            entry = self._stack[position]
            if entry["name"] == name and entry["type"] == "generation":
                index = position
                break
        if index is None:
            return
        entry = self._stack.pop(index)
        try:
            kwargs: dict[str, Any] = {
                "metadata": _safe_metadata(metadata),
                "output": _safe_metadata(output),
            }
            if model is not None:
                kwargs["model"] = model
            if isinstance(call.get("request_params"), Mapping):
                kwargs["model_parameters"] = _safe_metadata(call["request_params"])
            if usage_details:
                kwargs["usage_details"] = usage_details
            if level is not None:
                kwargs["level"] = level
            if status_message is not None:
                kwargs["status_message"] = status_message[:200]
            entry["obs"].update(**kwargs)
        except Exception:
            self._failed = True
        if index == len(self._stack):
            try:
                entry["cm"].__exit__(None, None, None)
            except Exception:
                self._failed = True

    def add_call(self, call: Mapping[str, Any]) -> None:
        # Generation уже обновлена через generation_started/generation_finished;
        # add_call намеренно не создаёт дублирующую observation.
        return None

    def add_event(self, event: Mapping[str, Any]) -> None:
        return None

    def _add_scores(self, criteria: Mapping[str, Any] | None) -> None:
        if not criteria or not self.trace_id:
            return
        create_score = getattr(self._client, "create_score", None)
        if not callable(create_score):
            return
        for name in SCORE_NAMES:
            value = criteria.get(name)
            if value not in ("pass", "fail"):
                # not_applicable и неизвестные значения не отправляются.
                continue
            try:
                create_score(
                    trace_id=self.trace_id,
                    name=name,
                    value=1.0 if value == "pass" else 0.0,
                    data_type="NUMERIC",
                )
            except Exception:
                self._failed = True

    def finish(self, result: Mapping[str, Any] | None, criteria: Mapping[str, Any] | None = None) -> None:
        if not self._active:
            return
        try:
            if isinstance(result, Mapping):
                # Локальный импорт, чтобы не создавать цикл telemetry -> catalog -> pipeline.
                from src.pipeline.criteria import is_solved

                self._add_scores(criteria)
                root_output = {
                    "pipeline_status": result.get("pipeline_status"),
                    "status": result.get("status"),
                    "selected_variant_id": result.get("selected_variant_id"),
                    "outcome": (result.get("recommendation") or {}).get("outcome")
                    if isinstance(result.get("recommendation"), Mapping)
                    else None,
                    "duration_ms": result.get("duration_ms"),
                    "criteria": _safe_metadata(dict(criteria)) if criteria else None,
                    "solved": is_solved(criteria),
                    "errors": [
                        {
                            "step": error.get("step"),
                            "type": error.get("type"),
                            "code": error.get("code"),
                        }
                        for error in (result.get("errors") or [])
                        if isinstance(error, Mapping)
                    ],
                }
                level = "ERROR" if result.get("pipeline_status") != "ok" else None
                status_message = result.get("pipeline_status") if level else None
            else:
                root_output = None
                level = "ERROR"
                status_message = "run_error"
            if self._root is not None:
                try:
                    kwargs: dict[str, Any] = {}
                    if root_output is not None:
                        kwargs["output"] = _safe_metadata(root_output)
                    if level is not None:
                        kwargs["level"] = level
                    if status_message is not None:
                        kwargs["status_message"] = str(status_message)[:200]
                    if kwargs:
                        self._root["obs"].update(**kwargs)
                except Exception:
                    self._failed = True
                try:
                    self._root["cm"].__exit__(None, None, None)
                except Exception:
                    self._failed = True
                self._root = None
        finally:
            while self._stack:
                entry = self._stack.pop()
                try:
                    entry["cm"].__exit__(None, None, None)
                except Exception:
                    pass
            if self._propagate_cm is not None:
                try:
                    self._propagate_cm.__exit__(None, None, None)
                except Exception:
                    pass
                self._propagate_cm = None
            self._active = False


def create_adapter(
    env: Mapping[str, str] | None = None,
    *,
    client_factory: Callable[..., Any] | None = None,
    propagate_attributes: Callable[..., Any] | None = None,
) -> LangfuseAdapter:
    """Создаёт адаптер из окружения; по умолчанию выключен и не грузит SDK."""
    config = parse_langfuse_config(env)
    if not config["enabled"]:
        return LangfuseAdapter(enabled=False, reason=config["reason"])
    try:
        if client_factory is not None:
            client = client_factory(
                public_key=config["public_key"],
                secret_key=config["secret_key"],
                base_url=config["base_url"] or None,
            )
        else:
            from langfuse import Langfuse, propagate_attributes as sdk_propagate  # type: ignore

            kwargs: dict[str, Any] = {
                "public_key": config["public_key"],
                "secret_key": config["secret_key"],
            }
            if config["base_url"]:
                kwargs["base_url"] = config["base_url"]
            client = Langfuse(**kwargs)
            if propagate_attributes is None:
                propagate_attributes = sdk_propagate
    except Exception:
        return LangfuseAdapter(enabled=False, reason="import_or_client_error")
    if client is None:
        return LangfuseAdapter(enabled=False, reason="import_or_client_error")
    return LangfuseAdapter(
        client=client,
        propagate_attributes=propagate_attributes,
        enabled=True,
    )
