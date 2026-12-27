"""Офлайн-тесты интеграции Langfuse SDK через mock-клиент."""

import copy
import json
from pathlib import Path

import pytest

from src.benchmark.journal import PROMPT_VERSION_LABEL
from src.catalog import load_catalog
from src.catalog.llm_client import LLMResponse
from src.pipeline.config import PIPELINE_VERSION
from src.pipeline.criteria import evaluate_scenario
from src.pipeline.runner import run_pipeline
from src.pipeline.scenarios import load_scenarios_v2
from src.telemetry.langfuse_adapter import (
    SCORE_NAMES,
    TRACE_NAME,
    create_adapter,
    parse_bool_flag,
    parse_langfuse_config,
)

ROOT = Path(__file__).resolve().parents[1]
TRACE_ID = "a" * 32

META = {
    "experiment_id": "exp-langfuse-test",
    "run_id": "exp-langfuse-test:gpt-6-luna:t1:r1",
    "scenario_id": "t1",
    "scenario_group": "typical",
    "model": "gpt-6-luna",
    "repetition": 1,
    "prompt_version": PROMPT_VERSION_LABEL,
    "pipeline_version": PIPELINE_VERSION,
}


class FakeObservation:
    def __init__(self, client, kwargs):
        self.client = client
        self.init_kwargs = dict(kwargs)
        self.name = kwargs.get("name")
        self.as_type = kwargs.get("as_type")
        self.trace_id = TRACE_ID
        self.updates = []
        self.closed = False
        self.exit_args = None

    def update(self, **kwargs):
        self.updates.append(dict(kwargs))
        self.client.update_calls.append((self.name, dict(kwargs)))
        if self.client.fail_update:
            raise RuntimeError("update failed")


class FakeContextManager:
    def __init__(self, client, observation):
        self.client = client
        self.observation = observation

    def __enter__(self):
        self.client.entered.append(self.observation.name)
        return self.observation

    def __exit__(self, exc_type, exc, tb):
        self.client.exited.append(self.observation.name)
        self.observation.exit_args = (exc_type, exc, tb)
        self.observation.closed = True
        return False


class FakeLangfuseClient:
    def __init__(self):
        self.observations = []
        self.entered = []
        self.exited = []
        self.update_calls = []
        self.scores = []
        self.propagations = []
        self.propagate_entered = 0
        self.propagate_exited = 0
        self.flushed = 0
        self.shutdowns = 0
        self.fail_start = False
        self.fail_flush = False
        self.fail_shutdown = False
        self.fail_score = False
        self.fail_update = False

    def start_as_current_observation(self, **kwargs):
        if self.fail_start:
            raise RuntimeError("Langfuse unavailable")
        observation = FakeObservation(self, kwargs)
        self.observations.append(observation)
        return FakeContextManager(self, observation)

    def create_score(self, **kwargs):
        if self.fail_score:
            raise RuntimeError("score failed")
        self.scores.append(dict(kwargs))

    def flush(self):
        self.flushed += 1
        if self.fail_flush:
            raise RuntimeError("flush failed")

    def shutdown(self):
        self.shutdowns += 1
        if self.fail_shutdown:
            raise RuntimeError("shutdown failed")

    def propagate_attributes(self, **kwargs):
        self.propagations.append(dict(kwargs))
        client = self

        class PropagateCM:
            def __enter__(self):
                client.propagate_entered += 1
                return None

            def __exit__(self, exc_type, exc, tb):
                client.propagate_exited += 1
                return False

        return PropagateCM()


class FakeScenarioClient:
    """Возвращает эталонный профиль и валидную рекомендацию для сценария."""

    model = "gpt-6-luna"

    def __init__(self, scenario):
        self.scenario = scenario
        self.calls = 0

    def complete(self, system_prompt, user_text):
        self.calls += 1
        if self.calls == 1:
            content = json.dumps(self.scenario["expected_profile"], ensure_ascii=False)
        else:
            context = json.loads(user_text)
            if context["status"] == "ok":
                selected = context["variants"][0]
                rec = {
                    "outcome": "recommendation",
                    "selected_variant_id": selected["variant_id"],
                    "summary": "Подобран вариант в рамках бюджета.",
                    "limitations": [],
                    "warnings": [],
                    "clarifying_question": None,
                    "no_match_explanation": None,
                }
            elif context["status"] == "needs_clarification":
                rec = {
                    "outcome": "clarification",
                    "selected_variant_id": None,
                    "summary": "Нужно уточнить запрос.",
                    "limitations": [],
                    "warnings": [],
                    "clarifying_question": "Уточните недостающие требования.",
                    "no_match_explanation": None,
                }
            else:
                rec = {
                    "outcome": "no_match",
                    "selected_variant_id": None,
                    "summary": "Подходящего варианта нет.",
                    "limitations": [],
                    "warnings": [],
                    "clarifying_question": None,
                    "no_match_explanation": "Вариантов нет в рамках ограничений.",
                }
            content = json.dumps(rec, ensure_ascii=False)
        return LLMResponse(
            content=content,
            model_requested="gpt-6-luna",
            model_returned="offline-fake",
            usage={"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
        )


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


@pytest.fixture(scope="module")
def scenarios(catalog):
    return {item["id"]: item for item in load_scenarios_v2(ROOT, catalog)}


def make_adapter(client, *, env=None, **kwargs):
    env = env or {
        "LANGFUSE_ENABLED": "true",
        "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
        "LANGFUSE_SECRET_KEY": "sk-lf-test-secret",
    }
    return create_adapter(
        env,
        client_factory=lambda **_: client,
        propagate_attributes=client.propagate_attributes,
        **kwargs,
    )


def merged_updates(observation):
    merged = {}
    for update in observation.updates:
        merged.update(update)
    return merged


def test_langfuse_trace_phases_generations_metadata_tags_and_scores(catalog, scenarios):
    client = FakeLangfuseClient()
    adapter = make_adapter(client)
    assert adapter.enabled is True
    assert adapter.reason is None

    scenario = scenarios["t1"]
    scenario_client = FakeScenarioClient(scenario)
    tracer = adapter.start_trace(META)
    assert tracer is not None
    assert tracer.active is True
    assert tracer.trace_id == TRACE_ID

    result = run_pipeline(scenario["text"], scenario_client, catalog, tracer=tracer)
    evaluation = evaluate_scenario(scenario, result, catalog)
    assert evaluation["passed"] is True
    tracer.finish(result, evaluation["criteria"])
    assert adapter.flush() is True
    assert adapter.shutdown() is True

    # Один trace pc_builder_request и metadata/tags без секретов и промптов.
    root = client.observations[0]
    assert root.name == TRACE_NAME == "pc_builder_request"
    assert root.as_type == "span"
    assert root.closed is True
    root_update = merged_updates(root)
    assert root_update["output"]["solved"] is True
    assert root.init_kwargs["metadata"] == {
        "experiment_id": META["experiment_id"],
        "run_id": META["run_id"],
        "scenario_id": "t1",
        "model": "gpt-6-luna",
        "repetition": 1,
        "prompt_version": PROMPT_VERSION_LABEL,
        "pipeline_version": PIPELINE_VERSION,
    }
    assert root.init_kwargs["version"] == PIPELINE_VERSION
    assert len(client.propagations) == 1
    propagation = client.propagations[0]
    assert propagation["trace_name"] == TRACE_NAME
    assert propagation["tags"] == ["checkpoint-3", "gpt-6-luna", "typical"]
    assert propagation["metadata"] == root.init_kwargs["metadata"]
    assert client.propagate_entered == 1
    assert client.propagate_exited == 1

    # Наблюдения фаз и два generation-наблюдения LLM-вызовов.
    names = [obs.name for obs in client.observations]
    for phase in (
        "extract_requirements",
        "retrieve_components",
        "check_compatibility",
        "calculate_budget",
        "generate_recommendation",
        "validate_result",
    ):
        assert names.count(phase) == 1, phase
    generations = [obs for obs in client.observations if obs.as_type == "generation"]
    assert [obs.name for obs in generations] == ["llm_profile_extraction", "llm_recommendation"]
    for generation in generations:
        assert generation.closed is True
        assert generation.init_kwargs["model"] == "gpt-6-luna"
        assert generation.init_kwargs["as_type"] == "generation"
        update = merged_updates(generation)
        assert update["model"] == "offline-fake"
        assert update["usage_details"] == {
            "prompt_tokens": 12,
            "completion_tokens": 6,
            "total_tokens": 18,
        }
        assert update["metadata"]["status"] == "ok"
        assert update["metadata"]["model_requested"] == "gpt-6-luna"
        assert update["metadata"]["model_returned"] == "offline-fake"
        assert update["metadata"]["model_version"] is None
        assert update["metadata"]["provider"] is None
        assert update["metadata"]["duration_ms"] >= 0
        assert update["model_parameters"] is None or "model" in update["model_parameters"]
        assert "level" not in update or update["level"] != "ERROR"
    # Все наблюдения закрыты.
    assert all(obs.closed for obs in client.observations)

    # Автоматические scores: pass=1.0, fail=0.0, только числовые.
    assert len(client.scores) == len(SCORE_NAMES) == 6
    assert {score["name"] for score in client.scores} == set(SCORE_NAMES)
    for score in client.scores:
        assert score["trace_id"] == TRACE_ID
        assert score["value"] == 1.0
        assert score["data_type"] == "NUMERIC"
    # flush/shutdown выполнены, дублирующих generation от add_call нет.
    assert client.flushed == 1
    assert client.shutdowns == 1

    serialized = json.dumps(
        {
            "observations": [
                {"kwargs": obs.init_kwargs, "updates": obs.updates}
                for obs in client.observations
            ],
            "scores": client.scores,
            "propagations": client.propagations,
        },
        ensure_ascii=False,
    )
    assert "sk-lf-test-secret" not in serialized
    assert "pk-lf-test" not in serialized
    assert scenario["text"] not in serialized
    assert "Ты — эксперт по подбору" not in serialized


def test_langfuse_scores_skip_not_applicable_and_use_zero_for_fail():
    client = FakeLangfuseClient()
    adapter = make_adapter(client)
    tracer = adapter.start_trace(META)
    criteria = {
        "task_solved": "pass",
        "budget_valid": "fail",
        "compatibility_valid": "not_applicable",
        "catalog_valid": "pass",
        "response_valid": None,
        "critical_requirements_valid": "fail",
    }
    result = {
        "pipeline_status": "ok",
        "status": "ok",
        "recommendation": {"outcome": "recommendation"},
        "duration_ms": 12.5,
        "errors": [],
    }
    tracer.finish(result, criteria)
    scores = {score["name"]: score for score in client.scores}
    assert set(scores) == {
        "task_solved",
        "budget_valid",
        "catalog_valid",
        "critical_requirements_valid",
    }
    assert scores["task_solved"]["value"] == 1.0
    assert scores["catalog_valid"]["value"] == 1.0
    assert scores["budget_valid"]["value"] == 0.0
    assert scores["critical_requirements_valid"]["value"] == 0.0
    assert "compatibility_valid" not in scores
    assert "response_valid" not in scores
    for score in client.scores:
        assert score["trace_id"] == TRACE_ID
        assert score["data_type"] == "NUMERIC"
    root = client.observations[0]
    assert root.closed is True
    update = merged_updates(root)
    assert update["output"]["criteria"] == criteria
    # Противоречивый набор (task_solved=pass при budget_valid=fail) не
    # считается решённым: solved использует единое определение is_solved.
    assert update["output"]["solved"] is False


def test_langfuse_generation_error_status_and_safe_error_code(catalog, scenarios):
    client = FakeLangfuseClient()
    adapter = make_adapter(client)
    scenario = scenarios["t1"]

    class FailingSecondCallClient:
        model = "gpt-6-luna"

        def __init__(self):
            self.calls = 0

        def complete(self, system_prompt, user_text):
            from src.catalog.llm_client import LLMTransportError

            self.calls += 1
            if self.calls == 2:
                error = LLMTransportError("auth_error", "HTTP 401. Проверьте OPENROUTER_API_KEY.")
                error.attempts = [
                    {
                        "attempt_index": 1,
                        "status": "error",
                        "http_status": 401,
                        "error_code": "auth_error",
                        "duration_ms": 5.0,
                        "usage": None,
                        "model_requested": "gpt-6-luna",
                        "model_returned": None,
                        "provider": None,
                        "model_version": None,
                        "request_params": {"model": "gpt-6-luna"},
                        "potentially_billable": False,
                    }
                ]
                raise error
            return LLMResponse(
                content=json.dumps(scenario["expected_profile"], ensure_ascii=False),
                model_requested="gpt-6-luna",
                model_returned="offline-fake",
                usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            )

    tracer = adapter.start_trace(META)
    result = run_pipeline(scenario["text"], FailingSecondCallClient(), catalog, tracer=tracer)
    assert result["pipeline_status"] == "llm_transport_error"
    from src.pipeline.criteria import compute_criteria

    criteria = compute_criteria(scenario, result, catalog)
    tracer.finish(result, criteria)
    generations = [obs for obs in client.observations if obs.as_type == "generation"]
    failed = next(obs for obs in generations if obs.name == "llm_recommendation")
    update = merged_updates(failed)
    assert update["metadata"]["status"] == "error"
    assert update["metadata"]["error_code"] == "auth_error"
    assert update["level"] == "ERROR"
    assert update["status_message"] == "auth_error"
    assert "usage_details" not in update
    root_update = merged_updates(client.observations[0])
    assert root_update["level"] == "ERROR"
    assert root_update["status_message"] == "llm_transport_error"
    # Секрет из сообщения ошибки не попадает в наблюдаемость.
    assert "OPENROUTER_API_KEY" not in json.dumps(root_update, ensure_ascii=False)


def test_langfuse_disabled_missing_credentials_and_import_error_are_safe():
    assert parse_bool_flag("true") is True
    assert parse_bool_flag("1") is True
    assert parse_bool_flag("false") is False
    assert parse_bool_flag("") is False

    disabled = create_adapter({"LANGFUSE_ENABLED": "false"})
    assert disabled.enabled is False
    assert disabled.reason == "disabled"
    assert disabled.start_trace(META) is None
    assert disabled.flush() is True
    assert disabled.shutdown() is True
    assert disabled.warnings == []

    missing = create_adapter(
        {
            "LANGFUSE_ENABLED": "true",
            "LANGFUSE_PUBLIC_KEY": "pk-only",
            "LANGFUSE_SECRET_KEY": "",
        }
    )
    assert missing.enabled is False
    assert missing.reason == "missing_credentials"
    assert missing.start_trace(META) is None
    assert "pk-only" not in repr(missing.warnings)
    assert "pk-only" not in str(missing.reason)

    config = parse_langfuse_config(
        {
            "LANGFUSE_ENABLED": "yes",
            "LANGFUSE_PUBLIC_KEY": " pk ",
            "LANGFUSE_SECRET_KEY": " sk ",
            "LANGFUSE_BASE_URL": "https://langfuse.example.invalid",
        }
    )
    assert config["enabled"] is True
    assert config["reason"] is None
    assert config["base_url"] == "https://langfuse.example.invalid"

    def broken_factory(**_kwargs):
        raise RuntimeError("cannot initialize secret-token")

    broken = create_adapter(
        {
            "LANGFUSE_ENABLED": "true",
            "LANGFUSE_PUBLIC_KEY": "pk",
            "LANGFUSE_SECRET_KEY": "secret-token",
        },
        client_factory=broken_factory,
    )
    assert broken.enabled is False
    assert broken.reason == "import_or_client_error"
    assert broken.warnings == []
    assert broken.start_trace(META) is None
    assert "secret-token" not in repr(broken.reason)


def test_langfuse_unavailable_client_degrades_to_noop_without_breaking_pipeline(catalog, scenarios):
    client = FakeLangfuseClient()
    client.fail_start = True
    client.fail_flush = True
    client.fail_shutdown = True
    adapter = make_adapter(client)
    assert adapter.enabled is True

    scenario = scenarios["t1"]
    tracer = adapter.start_trace(META)
    assert tracer is None
    assert "langfuse_trace_start_error" in adapter.warnings

    # Пайплайн без трассировщика продолжает работать.
    result = run_pipeline(scenario["text"], FakeScenarioClient(scenario), catalog, tracer=tracer)
    assert result["pipeline_status"] == "ok"
    assert adapter.flush() is False
    assert adapter.shutdown() is False
    assert "langfuse_flush_error" in adapter.warnings
    assert "langfuse_shutdown_error" in adapter.warnings
    assert all("sk-lf" not in warning for warning in adapter.warnings)


def test_langfuse_score_failure_does_not_raise_and_closes_trace():
    client = FakeLangfuseClient()
    client.fail_score = True
    adapter = make_adapter(client)
    tracer = adapter.start_trace(META)
    criteria = {name: "pass" for name in SCORE_NAMES}
    tracer.finish({"pipeline_status": "ok", "status": "ok"}, criteria)
    assert len(client.scores) == 0
    assert all(observation.closed for observation in client.observations)
    assert tracer.active is False


def test_langfuse_real_sdk_offline_spans_and_scores(catalog, scenarios):
    """Проверка ветки с настоящим SDK langfuse==5.3.0 без выхода в сеть.

    Спаны перехватываются in-memory экспортером OpenTelemetry, а HTTP-запросы
    SDK (отправка scores) — httpx.MockTransport; base_url указывает на
    локальный недоступный адрес и наружу не используется.
    """
    langfuse = pytest.importorskip("langfuse")
    pytest.importorskip("opentelemetry.sdk.trace.export.in_memory_span_exporter")
    httpx = pytest.importorskip("httpx")
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    requests = []

    def handler(request):
        body = request.content.decode("utf-8") if request.content else ""
        requests.append((request.method, str(request.url), body))
        return httpx.Response(200, json={"id": "offline-mock"})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    real_client = langfuse.Langfuse(
        public_key="pk-lf-offline-test",
        secret_key="sk-lf-offline-secret",
        base_url="http://127.0.0.1:9",
        span_exporter=exporter,
        httpx_client=http_client,
        tracing_enabled=True,
    )
    adapter = create_adapter(
        {
            "LANGFUSE_ENABLED": "true",
            "LANGFUSE_PUBLIC_KEY": "pk-lf-offline-test",
            "LANGFUSE_SECRET_KEY": "sk-lf-offline-secret",
        },
        client_factory=lambda **_: real_client,
        propagate_attributes=langfuse.propagate_attributes,
    )
    assert adapter.enabled is True

    scenario = scenarios["t1"]
    tracer = adapter.start_trace(META)
    assert tracer is not None and tracer.active is True
    assert isinstance(tracer.trace_id, str) and len(tracer.trace_id) == 32
    result = run_pipeline(scenario["text"], FakeScenarioClient(scenario), catalog, tracer=tracer)
    evaluation = evaluate_scenario(scenario, result, catalog)
    assert evaluation["passed"] is True
    tracer.finish(result, evaluation["criteria"])
    assert adapter.flush() is True
    assert adapter.shutdown() is True
    assert adapter.warnings == []
    http_client.close()

    spans = exporter.get_finished_spans()
    assert len(spans) == 9
    assert {s.name for s in spans} == {
        TRACE_NAME,
        "extract_requirements",
        "retrieve_components",
        "check_compatibility",
        "calculate_budget",
        "generate_recommendation",
        "validate_result",
        "llm_profile_extraction",
        "llm_recommendation",
    }
    trace_ids = {format(s.context.trace_id, "032x") for s in spans}
    assert trace_ids == {tracer.trace_id}
    def decoded(attrs, key):
        # SDK кодирует часть metadata/usage в OTel-атрибутах как JSON-строку.
        value = attrs[key]
        if isinstance(value, str):
            try:
                return json.loads(value)
            except ValueError:
                return value
        return value

    roots = [s for s in spans if s.name == TRACE_NAME]
    assert len(roots) == 1
    root_attrs = dict(roots[0].attributes or {})
    assert root_attrs["langfuse.trace.name"] == TRACE_NAME
    assert root_attrs["langfuse.trace.tags"] == ("checkpoint-3", "gpt-6-luna", "typical")
    assert decoded(root_attrs, "langfuse.trace.metadata.experiment_id") == META["experiment_id"]
    assert decoded(root_attrs, "langfuse.trace.metadata.run_id") == META["run_id"]
    assert decoded(root_attrs, "langfuse.trace.metadata.scenario_id") == "t1"
    assert decoded(root_attrs, "langfuse.trace.metadata.model") == "gpt-6-luna"
    assert decoded(root_attrs, "langfuse.trace.metadata.repetition") == 1
    assert decoded(root_attrs, "langfuse.trace.metadata.pipeline_version") == PIPELINE_VERSION
    assert decoded(root_attrs, "langfuse.trace.metadata.prompt_version") == PROMPT_VERSION_LABEL

    generations = [
        s
        for s in spans
        if dict(s.attributes or {}).get("langfuse.observation.type") == "generation"
    ]
    assert sorted(s.name for s in generations) == ["llm_profile_extraction", "llm_recommendation"]
    for generation in generations:
        attrs = dict(generation.attributes or {})
        assert decoded(attrs, "langfuse.observation.model.name") == "offline-fake"
        assert decoded(attrs, "langfuse.observation.usage_details") == {
            "prompt_tokens": 12,
            "completion_tokens": 6,
            "total_tokens": 18,
        }

    # Настоящий SDK отправляет scores HTTP-запросом; он перехвачен MockTransport.
    score_requests = [item for item in requests if item[0] == "POST" and item[1].endswith("/api/public/scores")]
    assert len(score_requests) == 1
    payload = json.loads(score_requests[0][2])
    assert len(payload) == 6
    assert {item["name"] for item in payload} == set(SCORE_NAMES)
    for item in payload:
        assert item["traceId"] == tracer.trace_id
        assert item["value"] == 1.0
        assert item["dataType"] == "NUMERIC"
    assert "sk-lf-offline-secret" not in json.dumps(payload)
    assert "sk-lf-offline-secret" not in str(root_attrs)


def test_langfuse_adapter_passes_configuration_to_client_factory():
    seen = {}

    def factory(**kwargs):
        seen.update(kwargs)
        return FakeLangfuseClient()

    env = {
        "LANGFUSE_ENABLED": "TRUE",
        "LANGFUSE_PUBLIC_KEY": " public-test ",
        "LANGFUSE_SECRET_KEY": " secret-test ",
        "LANGFUSE_BASE_URL": "https://cloud.langfuse.invalid",
    }
    adapter = create_adapter(env, client_factory=factory)
    assert adapter.enabled is True
    assert adapter.reason is None
    assert seen == {
        "public_key": "public-test",
        "secret_key": "secret-test",
        "base_url": "https://cloud.langfuse.invalid",
    }
    assert "secret-test" not in repr(adapter.warnings)
