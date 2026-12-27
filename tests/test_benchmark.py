"""Офлайн-тесты benchmark checkpoint-3.2: план, журналы, runner, статистика, CLI."""

import json
import os
from pathlib import Path

import pytest

from src.benchmark import (
    AttemptLimiter,
    BenchmarkError,
    ExperimentJournal,
    JournalError,
    PlanError,
    ROOT,
    build_plan,
    compute_hashes,
    compute_statistics,
    format_statistics,
    load_statistics,
    open_experiment_journal,
    quantile_linear,
    run_benchmark,
)
from src.benchmark.cli import main as cli_main
from src.benchmark.journal import validate_experiment_id
from src.benchmark.plan import config_fingerprint
from src.benchmark.stats import StatsError, statistics_to_json
from src.catalog import LLMTransportError, load_catalog
from src.catalog.llm_client import (
    ALLOWED_CHAT_MODELS,
    EXPECTED_BASE_URL,
    ChatClient,
)
from src.pipeline.criteria import evaluate_scenario
from src.pipeline.scenarios import load_scenarios_v2

SECRET_API_KEY = "test-secret-key-must-not-leak"


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


@pytest.fixture(scope="module")
def scenarios(catalog):
    return load_scenarios_v2(ROOT, catalog)


@pytest.fixture(scope="module")
def scenarios_by_id(scenarios):
    return {item["id"]: item for item in scenarios}


def _recommendation_for(context):
    if context["status"] == "ok":
        selected = context["variants"][0]
        limitations = []
        if selected["compatibility_status"] == "requires_check":
            if "bios" in " ".join(selected.get("pending_issues") or []).lower():
                limitations.append(
                    "Требуется проверка/обновление BIOS: совместимость требует дополнительной проверки."
                )
            else:
                limitations.append("Совместимость требует дополнительной проверки.")
        if not context["full_system_checked"]:
            limitations.append(
                "Проверка совместимости частичная: материнская плата не входит в подбор."
            )
        return {
            "outcome": "recommendation",
            "selected_variant_id": selected["variant_id"],
            "summary": "Подобран вариант в рамках бюджета.",
            "limitations": limitations,
            "warnings": [],
            "clarifying_question": None,
            "no_match_explanation": None,
        }
    if context["status"] == "needs_clarification":
        return {
            "outcome": "clarification",
            "selected_variant_id": None,
            "summary": "Нужно уточнить запрос.",
            "limitations": [],
            "warnings": [],
            "clarifying_question": "Уточните недостающие требования.",
            "no_match_explanation": None,
        }
    return {
        "outcome": "no_match",
        "selected_variant_id": None,
        "summary": "Подходящего варианта нет.",
        "limitations": [],
        "warnings": [],
        "clarifying_question": None,
        "no_match_explanation": "Вариантов нет в рамках заданных ограничений.",
    }


class FakeGateway:
    """Fake HTTP-транспорт Disputa: отвечает JSON Chat Completions без сети."""

    def __init__(
        self,
        scenarios_list,
        *,
        cost=0.01,
        drop_usage_second=False,
        fail_second_status=None,
    ):
        self.by_text = {item["text"]: item for item in scenarios_list}
        self.pending = None
        self.requests = []
        self.cost = cost
        self.drop_usage_second = drop_usage_second
        self.fail_second_status = fail_second_status
        self.call_count = 0

    def usage_for(self):
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        if self.cost is not None:
            # Шлюз возвращает числовую стоимость, не строку.
            usage["cost"] = float(self.cost)
        return usage

    def __call__(self, url, headers, body, timeout):
        payload = json.loads(body.decode("utf-8"))
        user = payload["messages"][1]["content"]
        self.requests.append(payload)
        self.call_count += 1
        if user in self.by_text:
            scenario = self.by_text[user]
            self.pending = scenario
            content = json.dumps(scenario["expected_profile"], ensure_ascii=False)
            usage = self.usage_for()
            status = 200
        else:
            context = json.loads(user)
            content = json.dumps(_recommendation_for(context), ensure_ascii=False)
            status = self.fail_second_status or 200
            usage = None if self.drop_usage_second else self.usage_for()
        if status != 200:
            raw = json.dumps({"error": {"message": "upstream failure"}}).encode("utf-8")
            return status, {}, raw
        response = {
            "model": f"returned::{payload['model']}",
            "choices": [{"message": {"role": "assistant", "content": content}}],
        }
        if usage is not None:
            response["usage"] = usage
        return 200, {}, json.dumps(response, ensure_ascii=False).encode("utf-8")


def make_factory(gateway, models_seen=None):
    models_seen = models_seen if models_seen is not None else []

    def factory(model, limiter):
        models_seen.append(model)
        transport = limiter.wrap(gateway) if limiter is not None else gateway
        return ChatClient(
            api_key=SECRET_API_KEY,
            base_url=EXPECTED_BASE_URL,
            model=model,
            transport=transport,
            sleep=lambda _delay: None,
        )

    return factory


def read_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# --- План эксперимента -------------------------------------------------------


def test_smoke_plan_has_10_runs_20_calls_and_all_five_models(scenarios):
    plan = build_plan(scenarios, preset="smoke", experiment_id="plan-smoke")
    assert plan["schema_version"] == "checkpoint-3.2"
    assert plan["preset"] == "smoke"
    assert plan["models"] == list(ALLOWED_CHAT_MODELS)
    assert plan["scenario_ids"] == ["t1", "n10"]
    assert plan["repetitions"] == 1
    assert plan["runs_count"] == 10
    assert plan["logical_llm_calls_max"] == 20
    assert plan["http_attempts_max_without_retries"] == 20
    assert len(plan["items"]) == 10
    assert len({item["run_id"] for item in plan["items"]}) == 10
    for scenario_id in ("t1", "n10"):
        block = [item for item in plan["items"] if item["scenario_id"] == scenario_id]
        assert sorted(item["model"] for item in block) == sorted(ALLOWED_CHAT_MODELS)
        assert all(item["repetition"] == 1 for item in block)
    assert plan["config"]["retry_policy"]["max_attempts_per_llm_call"] == 3
    assert plan["config"]["retry_policy"]["backoff_seconds"] == [0.5, 1.0]
    assert len(plan["config_fingerprint"]) == 64


def test_full_plan_has_450_runs(scenarios):
    plan = build_plan(scenarios, preset="full", experiment_id="plan-full")
    assert plan["models"] == list(ALLOWED_CHAT_MODELS)
    assert len(plan["scenario_ids"]) == 30
    assert plan["repetitions"] == 3
    assert plan["runs_count"] == 450
    assert plan["logical_llm_calls_max"] == 900
    assert len({item["run_id"] for item in plan["items"]}) == 450
    for repetition in (1, 2, 3):
        subset = [item for item in plan["items"] if item["repetition"] == repetition]
        assert len(subset) == 150
        for scenario_id in plan["scenario_ids"]:
            models = [item["model"] for item in subset if item["scenario_id"] == scenario_id]
            assert sorted(models) == sorted(ALLOWED_CHAT_MODELS)


def test_plan_shuffling_is_seeded_and_deterministic(scenarios):
    first = build_plan(scenarios, preset="smoke", seed=42, experiment_id="same")
    second = build_plan(scenarios, preset="smoke", seed=42, experiment_id="same")
    assert first["items"] == second["items"]
    assert first["config_fingerprint"] == second["config_fingerprint"]
    orders = set()
    for seed in range(10):
        plan = build_plan(scenarios, preset="smoke", seed=seed, experiment_id="same")
        for scenario_id in ("t1", "n10"):
            block = tuple(
                item["model"] for item in plan["items"] if item["scenario_id"] == scenario_id
            )
            # Внутри одного сценария все 5 моделей идут в перемешанном порядке.
            assert sorted(block) == sorted(ALLOWED_CHAT_MODELS)
            orders.add(block)
    assert len(orders) > 1


def test_plan_custom_selection_and_validation(scenarios):
    plan = build_plan(
        scenarios,
        preset="full",
        models=["claude-sonnet-5-5", "gpt-6-luna"],
        scenario_ids=["t1", "n10"],
        repetitions=2,
        experiment_id="custom",
    )
    assert plan["models"] == ["gpt-6-luna", "claude-sonnet-5-5"]
    assert plan["scenario_ids"] == ["t1", "n10"]
    assert plan["repetitions"] == 2
    assert plan["runs_count"] == 8
    assert plan["logical_llm_calls_max"] == 16

    with pytest.raises(PlanError):
        build_plan(scenarios, models=["unknown/model"])
    with pytest.raises(PlanError):
        build_plan(scenarios, models=[])
    with pytest.raises(PlanError):
        build_plan(scenarios, scenario_ids=["no_such_scenario"])
    with pytest.raises(PlanError):
        build_plan(scenarios, repetitions=0)
    with pytest.raises(PlanError):
        build_plan(scenarios, repetitions=True)
    with pytest.raises(PlanError):
        build_plan(scenarios, preset="other")
    with pytest.raises(PlanError):
        build_plan(scenarios, experiment_id="   ")


# --- Журналы и manifest ------------------------------------------------------


def test_journal_manifest_hashes_and_no_overwrite(tmp_path):
    hashes = compute_hashes(ROOT)
    assert len(hashes["catalog_sha256"]) == 64
    assert len(hashes["scenarios_sha256"]) == 64
    assert len(hashes["tariffs_sha256"]) == 64
    assert set(hashes["prompts_sha256"]) == {"profile_extraction", "recommendation", "combined"}
    assert hashes["prompt_versions"]["profile_extraction"]

    base = tmp_path / "runs"
    config = {"preset": "smoke", "models": ["gpt-6-luna"], "seed": 42}
    journal, manifest = open_experiment_journal(
        base,
        experiment_id="exp-one",
        config=config,
        hashes=hashes,
    )
    assert journal.experiment_dir == base / "exp-one"
    assert journal.manifest_path.exists()
    saved = json.loads(journal.manifest_path.read_text(encoding="utf-8"))
    assert saved["experiment_id"] == "exp-one"
    assert saved["schema_version"] == "checkpoint-3.2"
    assert saved["config"] == config
    assert saved["config_fingerprint"] == manifest["config_fingerprint"]
    assert saved["hashes"] == hashes
    assert saved["files"] == {"runs": "runs.jsonl", "calls": "calls.jsonl"}

    # Повторное открытие без resume запрещено.
    with pytest.raises(JournalError):
        open_experiment_journal(base, experiment_id="exp-one", config=config, hashes=hashes)
    # Resume с тем же конфигом и хешами разрешён.
    resumed, manifest2 = open_experiment_journal(
        base, experiment_id="exp-one", config=config, hashes=hashes, resume=True
    )
    assert manifest2 == saved
    assert resumed.experiment_dir == journal.experiment_dir

    # Изменённая конфигурация или хеши не возобновляются.
    with pytest.raises(JournalError):
        open_experiment_journal(
            base,
            experiment_id="exp-one",
            config={**config, "seed": 43},
            hashes=hashes,
            resume=True,
        )
    other_hashes = {**hashes, "catalog_sha256": "0" * 64}
    with pytest.raises(JournalError):
        open_experiment_journal(
            base, experiment_id="exp-one", config=config, hashes=other_hashes, resume=True
        )

    # Директория без manifest не переиспользуется.
    (base / "broken").mkdir()
    with pytest.raises(JournalError):
        ExperimentJournal(base, "broken").open_or_create(config=config, hashes=hashes)
    # Прошлый эксперимент не перезаписывается новым.
    assert journal.manifest_path.read_text(encoding="utf-8") == json.dumps(
        saved, ensure_ascii=False, indent=2, sort_keys=True
    ) + "\n"


def test_journal_appends_immediately_and_deduplicates(tmp_path):
    journal = ExperimentJournal(tmp_path, "exp-dedupe")
    journal.open_or_create(config={"seed": 1}, hashes={"x": "y"})
    run = {"run_id": "r1", "model": "m", "duration_ms": 10.0}
    assert journal.append_run(run) == 1
    assert journal.append_run(run) == 0
    assert len(read_jsonl(journal.runs_path)) == 1
    assert journal.read_runs()[0]["run_id"] == "r1"

    call1 = {"run_id": "r1", "call_index": 1, "attempt_index": 1, "status": "ok"}
    call2 = {"run_id": "r1", "call_index": 2, "attempt_index": 1, "status": "ok"}
    call_retry = {"run_id": "r1", "call_index": 1, "attempt_index": 2, "status": "error"}
    assert journal.append_calls([call1, call1, call2]) == 2
    # Запись видна сразу после вызова (flush/fsync, без буферизации до выхода).
    assert len(read_jsonl(journal.calls_path)) == 2
    assert journal.append_calls([call1, call_retry]) == 1
    records = read_jsonl(journal.calls_path)
    assert len(records) == 3
    assert {(r["call_index"], r["attempt_index"]) for r in records} == {(1, 1), (2, 1), (1, 2)}

    with pytest.raises(JournalError):
        journal.append_run({"no_run_id": True})


def test_validate_experiment_id_rejects_paths(tmp_path):
    assert validate_experiment_id("exp-1_test.v2") == "exp-1_test.v2"
    for bad in ("", ".hidden", "../escape", "a/b", "a\\b", "bad id", "x" * 101, None):
        with pytest.raises(JournalError):
            validate_experiment_id(bad)


# --- Runner: журналы, resume, лимиты, таймер, ошибки, Langfuse ---------------


def test_run_benchmark_smoke_writes_runs_calls_and_manifest(
    tmp_path, catalog, scenarios, scenarios_by_id
):
    gateway = FakeGateway(scenarios)
    models_seen = []
    plan = build_plan(scenarios, preset="smoke", seed=11, experiment_id="smoke-test")
    summary = run_benchmark(
        plan,
        base_dir=tmp_path / "runs",
        client_factory=make_factory(gateway, models_seen),
        root=ROOT,
        scenarios=scenarios,
        catalog=catalog,
    )
    assert sorted(models_seen) == sorted(ALLOWED_CHAT_MODELS)
    assert summary["planned_runs"] == 10
    assert summary["executed_runs"] == 10
    assert summary["skipped_runs"] == 0
    assert summary["recorded_runs"] == 10
    assert summary["solved_runs"] == 10
    assert summary["solved_share"] == 1.0
    assert summary["attempts_used"] == 20
    assert summary["stop_reason"] == "completed"
    assert summary["cost"]["reliable"] is True
    assert summary["cost"]["known_amount"] == "0.20"
    assert len(gateway.requests) == 20

    exp_dir = Path(summary["experiment_dir"])
    runs = read_jsonl(exp_dir / "runs.jsonl")
    calls = read_jsonl(exp_dir / "calls.jsonl")
    assert len(runs) == 10
    assert len(calls) == 20
    assert len({run["run_id"] for run in runs}) == 10

    for run in runs:
        scenario = scenarios_by_id[run["scenario_id"]]
        assert run["schema_version"] == "checkpoint-3.2"
        assert run["record_type"] == "run"
        assert run["experiment_id"] == "smoke-test"
        assert run["scenario_group"] == scenario["group"]
        assert run["model"] in ALLOWED_CHAT_MODELS
        assert run["repetition"] == 1
        assert run["pipeline_status"] == "ok"
        assert run["status"] == scenario["expected_outcome"]["status"]
        assert run["passed"] is True
        assert run["criteria"] == scenario["expected_criteria"]
        assert run["solved"] is True
        assert set(run["criteria_diagnostics"]) >= {
            "task_solved",
            "budget_valid",
            "compatibility_valid",
            "catalog_valid",
            "response_valid",
            "critical_requirements_valid",
        }
        assert all(values == [] for values in run["criteria_diagnostics"].values())
        assert isinstance(run["duration_ms"], (int, float))
        assert run["logical_llm_calls"] == 2
        assert run["http_attempts"] == 2
        assert run["usage_complete"] is True
        assert run["missing_usage_attempts"] == 0
        assert run["billable_attempts"] == 2
        assert run["tokens"]["prompt_tokens"] == 20
        assert run["tokens"]["completion_tokens"] == 10
        assert run["tokens"]["total_tokens"] == 30
        assert run["cost"]["complete"] is True
        assert run["cost"]["amount"] == "0.02"
        assert run["cost"]["known_amount"] == "0.02"
        assert run["cost"]["source"] == "gateway"
        assert run["cost"]["currency"] == "USD"
        assert run["errors"] == []
        assert run["error_code"] is None

    for call in calls:
        assert call["record_type"] == "call_attempt"
        assert call["experiment_id"] == "smoke-test"
        assert call["attempt_index"] == 1
        assert call["status"] == "ok"
        assert call["http_status"] == 200
        assert call["error_code"] is None
        assert call["model_requested"] == call["model"]
        assert call["model_returned"] == f"returned::{call['model']}"
        assert call["provider"] is None
        assert call["model_version"] is None
        assert call["request_params"]["model"] == call["model"]
        assert call["potentially_billable"] is True
        assert call["usage"]["prompt_tokens"] == 10
        assert call["usage"]["completion_tokens"] == 5
        assert call["usage"]["total_tokens"] == 15
        assert call["usage"]["cost"] == 0.01
        assert call["cost"]["source"] == "gateway"
        assert call["cost"]["amount"] == "0.01"
        assert isinstance(call["duration_ms"], (int, float))
        assert isinstance(call["call_duration_ms"], (int, float))
        assert call["attempt_count"] == 1
        assert call["retry_delay_ms"] is None
    assert {(c["run_id"], c["call_index"]) for c in calls} == {
        (r["run_id"], i) for r in runs for i in (1, 2)
    }

    # manifest: конфигурация, fingerprint и хеши; секретов и промптов нет.
    manifest = json.loads((exp_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["experiment_id"] == "smoke-test"
    assert manifest["config"]["preset"] == "smoke"
    assert manifest["config"]["repetitions"] == 1
    assert manifest["config"]["seed"] == 11
    assert manifest["config"]["models"] == list(ALLOWED_CHAT_MODELS)
    assert manifest["config"]["scenario_ids"] == ["t1", "n10"]
    assert manifest["config"]["max_http_attempts"] is None
    assert manifest["config"]["max_cost"] is None
    assert manifest["config"]["cost_currency"] == "USD"
    assert manifest["config"]["pipeline_version"] == "checkpoint-3.2"
    assert manifest["config"]["retry_policy"] == plan["config"]["retry_policy"]
    # Fingerprint считается по полной конфигурации runner (включая лимиты).
    assert manifest["config_fingerprint"] == config_fingerprint(manifest["config"])
    assert len(manifest["config_fingerprint"]) == 64
    assert manifest["hashes"]["catalog_sha256"]
    assert manifest["hashes"]["scenarios_sha256"]
    assert manifest["hashes"]["prompts_sha256"]["combined"]
    combined_text = (
        (exp_dir / "runs.jsonl").read_text(encoding="utf-8")
        + (exp_dir / "calls.jsonl").read_text(encoding="utf-8")
        + (exp_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert SECRET_API_KEY not in combined_text
    assert "Authorization" not in combined_text
    assert "Bearer" not in combined_text
    for scenario in scenarios:
        assert scenario["text"] not in combined_text
    # summary тоже не содержит секретов.
    assert SECRET_API_KEY not in json.dumps(summary, ensure_ascii=False)


def test_run_benchmark_deduplicates_and_resumes_without_new_records(
    tmp_path, catalog, scenarios
):
    gateway = FakeGateway(scenarios)
    plan = build_plan(
        scenarios,
        models=["gpt-6-luna"],
        scenario_ids=["t1"],
        repetitions=1,
        experiment_id="resume-test",
    )
    base = tmp_path / "runs"
    kwargs = dict(
        base_dir=base,
        client_factory=make_factory(gateway),
        root=ROOT,
        scenarios=scenarios,
        catalog=catalog,
    )
    first = run_benchmark(plan, **kwargs)
    assert first["executed_runs"] == 1
    assert first["attempts_used"] == 2
    exp_dir = Path(first["experiment_dir"])
    first_runs_text = (exp_dir / "runs.jsonl").read_text(encoding="utf-8")
    first_calls_text = (exp_dir / "calls.jsonl").read_text(encoding="utf-8")

    # Без --resume повторный запуск в тот же experiment_id запрещён.
    with pytest.raises(BenchmarkError):
        run_benchmark(plan, **kwargs)
    assert len(gateway.requests) == 2

    # С --resume выполненный запуск пропускается, дублей нет.
    resumed = run_benchmark(plan, resume=True, **kwargs)
    assert resumed["executed_runs"] == 0
    assert resumed["skipped_runs"] == 1
    assert resumed["recorded_runs"] == 1
    assert resumed["attempts_used"] == 2
    assert resumed["stop_reason"] == "completed"
    assert len(gateway.requests) == 2
    assert (exp_dir / "runs.jsonl").read_text(encoding="utf-8") == first_runs_text
    assert (exp_dir / "calls.jsonl").read_text(encoding="utf-8") == first_calls_text

    # Изменение лимита меняет fingerprint и требует нового experiment_id.
    with pytest.raises(BenchmarkError):
        run_benchmark(plan, resume=True, max_http_attempts=5, **kwargs)

    # Новый experiment_id создаёт отдельную директорию, старую не трогает.
    second_plan = build_plan(
        scenarios,
        models=["gpt-6-luna"],
        scenario_ids=["t1"],
        repetitions=1,
        experiment_id="resume-test-2",
    )
    second = run_benchmark(second_plan, **kwargs)
    assert second["executed_runs"] == 1
    assert Path(second["experiment_dir"]) != exp_dir
    assert (exp_dir / "runs.jsonl").read_text(encoding="utf-8") == first_runs_text


def test_attempt_limiter_wraps_transport_before_send():
    calls = []

    def transport(url, headers, body, timeout):
        calls.append(url)
        return 200, {}, b"{}"

    limiter = AttemptLimiter(2)
    wrapped = limiter.wrap(transport)
    wrapped("u", {}, b"", 1.0)
    wrapped("u", {}, b"", 1.0)
    with pytest.raises(LLMTransportError) as excinfo:
        wrapped("u", {}, b"", 1.0)
    assert excinfo.value.code == "http_attempt_limit_reached"
    assert excinfo.value.pre_send is True
    assert excinfo.value.attempts == []
    assert len(calls) == 2
    assert limiter.used == 2
    with pytest.raises(BenchmarkError):
        AttemptLimiter(0)


def test_run_benchmark_stops_at_http_attempt_limit_without_extra_attempt(
    tmp_path, catalog, scenarios
):
    gateway = FakeGateway(scenarios)
    plan = build_plan(
        scenarios,
        preset="smoke",
        models=["gpt-6-luna"],
        experiment_id="attempt-limit",
    )
    summary = run_benchmark(
        plan,
        base_dir=tmp_path / "runs",
        client_factory=make_factory(gateway),
        root=ROOT,
        scenarios=scenarios,
        catalog=catalog,
        max_http_attempts=1,
    )
    assert summary["stop_reason"] == "http_attempt_limit"
    assert summary["planned_runs"] == 2
    assert summary["executed_runs"] == 1
    assert summary["attempts_used"] == 1
    assert len(gateway.requests) == 1
    exp_dir = Path(summary["experiment_dir"])
    runs = read_jsonl(exp_dir / "runs.jsonl")
    calls = read_jsonl(exp_dir / "calls.jsonl")
    assert len(runs) == 1
    assert len(calls) == 1
    run = runs[0]
    assert run["scenario_id"] == "t1"
    assert run["pipeline_status"] == "llm_transport_error"
    assert run["status"] == "error"
    assert run["error_code"] == "http_attempt_limit_reached"
    assert run["logical_llm_calls"] == 2
    assert run["http_attempts"] == 1
    assert run["errors"] == [
        {
            "step": "recommendation",
            "type": "transport",
            "code": "http_attempt_limit_reached",
        }
    ]
    # В сообщении об ошибке может быть текст, но в журнал он не попадает.
    assert "message" not in json.dumps(runs, ensure_ascii=False)
    assert "запрос не отправлялся" not in (exp_dir / "runs.jsonl").read_text(encoding="utf-8")


def test_run_benchmark_budget_limit_only_with_reliable_cost(tmp_path, catalog, scenarios):
    gateway = FakeGateway(scenarios, cost=0.01)
    plan = build_plan(
        scenarios,
        preset="smoke",
        models=["gpt-6-luna"],
        experiment_id="budget-stop",
    )
    reliable = run_benchmark(
        plan,
        base_dir=tmp_path / "runs",
        client_factory=make_factory(gateway),
        root=ROOT,
        scenarios=scenarios,
        catalog=catalog,
        max_cost="0.01",
    )
    assert reliable["stop_reason"] == "budget_limit"
    assert reliable["executed_runs"] == 1
    assert reliable["attempts_used"] == 2
    assert reliable["cost"]["reliable"] is True
    assert reliable["cost"]["known_amount"] == "0.02"
    assert reliable["cost"]["limit"] == "0.01"
    assert reliable["warnings"] == []
    assert len(read_jsonl(Path(reliable["experiment_dir"]) / "runs.jsonl")) == 1

    # Неизвестная стоимость: лимит не применён, есть явное предупреждение.
    unknown_gateway = FakeGateway(scenarios, cost=None)
    unknown_plan = build_plan(
        scenarios,
        preset="smoke",
        models=["gpt-6-luna"],
        experiment_id="budget-unknown",
    )
    progress = []
    unknown = run_benchmark(
        unknown_plan,
        base_dir=tmp_path / "runs",
        client_factory=make_factory(unknown_gateway),
        root=ROOT,
        scenarios=scenarios,
        catalog=catalog,
        tariffs={"currency": "USD", "unit_tokens": 1000000, "models": {}},
        max_cost="0.000001",
        progress=progress.append,
    )
    assert unknown["stop_reason"] == "completed"
    assert unknown["executed_runs"] == 2
    assert unknown["cost"]["reliable"] is False
    assert any("Денежный лимит не гарантируется" in warning for warning in unknown["warnings"])
    assert any("Денежный лимит не гарантируется" in line for line in progress)
    runs = read_jsonl(Path(unknown["experiment_dir"]) / "runs.jsonl")
    assert len(runs) == 2
    for run in runs:
        assert run["cost"]["complete"] is False
        assert run["cost"]["amount"] is None
        assert run["cost"]["source"] == "unknown"


def test_run_benchmark_marks_incomplete_usage_and_partial_cost(tmp_path, catalog, scenarios):
    gateway = FakeGateway(scenarios, cost=0.01, drop_usage_second=True)
    plan = build_plan(
        scenarios,
        models=["gpt-6-luna"],
        scenario_ids=["t1"],
        repetitions=1,
        experiment_id="missing-usage",
    )
    summary = run_benchmark(
        plan,
        base_dir=tmp_path / "runs",
        client_factory=make_factory(gateway),
        root=ROOT,
        scenarios=scenarios,
        catalog=catalog,
    )
    exp_dir = Path(summary["experiment_dir"])
    run = read_jsonl(exp_dir / "runs.jsonl")[0]
    assert run["usage_complete"] is False
    assert run["missing_usage_attempts"] == 1
    assert run["billable_attempts"] == 2
    assert run["tokens"] == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    assert run["cost"]["complete"] is False
    assert run["cost"]["amount"] is None
    assert run["cost"]["known_amount"] == "0.01"
    assert run["cost"]["source"] == "mixed"
    calls = read_jsonl(exp_dir / "calls.jsonl")
    assert len(calls) == 2
    assert calls[0]["usage"] is not None
    assert calls[1]["usage"] is None
    assert calls[1]["potentially_billable"] is True
    assert calls[1]["cost"]["source"] == "unknown"
    assert calls[1]["cost"]["complete"] is False
    assert summary["cost"]["reliable"] is False
    assert summary["cost"]["known_amount"] == "0.01"


def test_run_benchmark_uses_injected_timer(tmp_path, catalog, scenarios):
    gateway = FakeGateway(scenarios)

    class FakeTimer:
        def __init__(self):
            self.value = 0.0

        def __call__(self):
            self.value += 0.25
            return self.value

    plan = build_plan(
        scenarios,
        models=["gpt-6-luna"],
        scenario_ids=["t1"],
        repetitions=1,
        experiment_id="timer-test",
    )
    summary = run_benchmark(
        plan,
        base_dir=tmp_path / "runs",
        client_factory=make_factory(gateway),
        root=ROOT,
        scenarios=scenarios,
        catalog=catalog,
        timer=FakeTimer(),
    )
    run = read_jsonl(Path(summary["experiment_dir"]) / "runs.jsonl")[0]
    # Реального ожидания нет, но таймер инъецирован в пайплайн и runner:
    # 0.25 c на каждое обращение => сотни миллисекунд.
    assert run["duration_ms"] >= 500
    assert run["llm_duration_ms"] >= 500
    assert run["duration_ms"] < 5000
    calls = read_jsonl(Path(summary["experiment_dir"]) / "calls.jsonl")
    # Длительность логического вызова меряется таймером пайплайна;
    # длительность HTTP-попытки — таймером ChatClient (в тесте он реальный).
    assert all(call["call_duration_ms"] >= 250 for call in calls)
    assert all(call["duration_ms"] >= 0 for call in calls)


def test_run_benchmark_records_transport_error_safely(tmp_path, catalog, scenarios):
    gateway = FakeGateway(scenarios, fail_second_status=401)
    plan = build_plan(
        scenarios,
        models=["gpt-6-luna"],
        scenario_ids=["t1"],
        repetitions=1,
        experiment_id="auth-error",
    )
    summary = run_benchmark(
        plan,
        base_dir=tmp_path / "runs",
        client_factory=make_factory(gateway),
        root=ROOT,
        scenarios=scenarios,
        catalog=catalog,
    )
    exp_dir = Path(summary["experiment_dir"])
    run = read_jsonl(exp_dir / "runs.jsonl")[0]
    assert run["pipeline_status"] == "llm_transport_error"
    assert run["error_code"] == "auth_error"
    assert run["logical_llm_calls"] == 2
    assert run["http_attempts"] == 2
    assert run["errors"] == [
        {"step": "recommendation", "type": "transport", "code": "auth_error"}
    ]
    assert run["missing_usage_attempts"] == 0
    assert run["cost"]["complete"] is True
    assert run["cost"]["source"] == "gateway"
    assert run["cost"]["known_amount"] == "0.01"
    calls = read_jsonl(exp_dir / "calls.jsonl")
    assert [call["http_status"] for call in calls] == [200, 401]
    assert calls[1]["status"] == "error"
    assert calls[1]["error_code"] == "auth_error"
    assert calls[1]["attempt_count"] == 1
    assert calls[1]["retry_delay_ms"] is None
    assert calls[1]["potentially_billable"] is False
    text = (exp_dir / "runs.jsonl").read_text(encoding="utf-8") + (
        exp_dir / "calls.jsonl"
    ).read_text(encoding="utf-8")
    assert "OPENROUTER_API_KEY" not in text
    assert SECRET_API_KEY not in text


def test_run_benchmark_unexpected_exception_is_safe(tmp_path, catalog, scenarios):
    class ExplodingClient:
        model = "gpt-6-luna"

        def complete(self, system_prompt, user_text):
            raise RuntimeError("super-secret-token in exception text")

    plan = build_plan(
        scenarios,
        models=["gpt-6-luna"],
        scenario_ids=["t1"],
        repetitions=1,
        experiment_id="exploding",
    )
    summary = run_benchmark(
        plan,
        base_dir=tmp_path / "runs",
        client_factory=lambda model, limiter: ExplodingClient(),
        root=ROOT,
        scenarios=scenarios,
        catalog=catalog,
    )
    exp_dir = Path(summary["experiment_dir"])
    run = read_jsonl(exp_dir / "runs.jsonl")[0]
    assert run["pipeline_status"] == "unexpected_error"
    assert run["status"] == "error"
    assert run["error_code"] == "RuntimeError"
    assert run["errors"] == [
        {"step": "pipeline", "type": "RuntimeError", "code": "RuntimeError"}
    ]
    text = (exp_dir / "runs.jsonl").read_text(encoding="utf-8")
    assert "super-secret-token" not in text
    assert "Traceback" not in text
    assert "RuntimeError:" not in text

    def broken_factory(model, limiter):
        raise ValueError("factory-secret-token")

    failing_plan = build_plan(
        scenarios,
        models=["gpt-6-luna"],
        scenario_ids=["t1"],
        repetitions=1,
        experiment_id="factory-error",
    )
    with pytest.raises(BenchmarkError) as excinfo:
        run_benchmark(
            failing_plan,
            base_dir=tmp_path / "runs",
            client_factory=broken_factory,
            root=ROOT,
            scenarios=scenarios,
            catalog=catalog,
        )
    assert "factory-secret-token" not in str(excinfo.value)
    assert "ValueError" in str(excinfo.value)


def test_run_benchmark_journal_has_safe_criteria_diagnostics_and_unified_solved(
    tmp_path, catalog, scenarios
):
    class WrongBudgetGateway(FakeGateway):
        def __call__(self, url, headers, body, timeout):
            status, response_headers, raw = super().__call__(url, headers, body, timeout)
            if status != 200:
                return status, response_headers, raw
            payload = json.loads(raw.decode("utf-8"))
            content = json.loads(payload["choices"][0]["message"]["content"])
            if "scenario" in content and "outcome" not in content:
                # Ошибочно завышенный бюджет в профиле: итоговый вариант
                # превышает исходный жёсткий лимит сценария hard_requirements.
                content["budget_system_rub"] = 200000
                payload["choices"][0]["message"]["content"] = json.dumps(
                    content, ensure_ascii=False
                )
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            return status, response_headers, raw

    gateway = WrongBudgetGateway(scenarios)
    plan = build_plan(
        scenarios,
        models=["gpt-6-luna"],
        scenario_ids=["t1"],
        repetitions=1,
        experiment_id="diagnostics-run",
    )
    summary = run_benchmark(
        plan,
        base_dir=tmp_path / "runs",
        client_factory=make_factory(gateway),
        root=ROOT,
        scenarios=scenarios,
        catalog=catalog,
    )
    assert summary["recorded_runs"] == 1
    assert summary["solved_runs"] == 0
    assert summary["solved_share"] == 0.0

    exp_dir = Path(summary["experiment_dir"])
    run = read_jsonl(exp_dir / "runs.jsonl")[0]
    assert run["criteria"]["budget_valid"] == "fail"
    assert run["criteria"]["task_solved"] == "fail"
    assert run["solved"] is False
    assert run["passed"] is False
    assert {"code": "budget_exceeded", "field": "total_rub"} in run["criteria_diagnostics"][
        "budget_valid"
    ]
    assert {
        "code": "mandatory_criterion_failed",
        "field": "budget_valid",
    } in run["criteria_diagnostics"]["task_solved"]
    for items in run["criteria_diagnostics"].values():
        for item in items:
            assert set(item) <= {"code", "field", "requirement"}
            assert all(isinstance(value, str) for value in item.values())

    journal_text = (exp_dir / "runs.jsonl").read_text(encoding="utf-8")
    assert SECRET_API_KEY not in journal_text
    assert scenarios[0]["text"] not in journal_text
    assert "message" not in journal_text

    stats = compute_statistics([run])
    assert stats["totals"] == {"runs": 1, "solved": 0, "solved_share": 0.0}


def test_run_benchmark_calls_langfuse_tracer_and_flushes(tmp_path, catalog, scenarios):
    gateway = FakeGateway(scenarios)

    class FakeTracer:
        def __init__(self):
            self.finished = []

        def finish(self, result, criteria):
            self.finished.append((result.get("pipeline_status"), dict(criteria)))

    class FakeAdapter:
        enabled = True
        reason = None
        warnings = ["langfuse_top_level_warning"]

        def __init__(self):
            self.metas = []
            self.tracers = []
            self.flushes = 0

        def start_trace(self, meta):
            self.metas.append(dict(meta))
            tracer = FakeTracer()
            self.tracers.append(tracer)
            return tracer

        def flush(self):
            self.flushes += 1

    adapter = FakeAdapter()
    plan = build_plan(
        scenarios,
        models=["gpt-6-luna", "claude-sonnet-5-5"],
        scenario_ids=["t1"],
        repetitions=1,
        experiment_id="langfuse-runner",
    )
    summary = run_benchmark(
        plan,
        base_dir=tmp_path / "runs",
        client_factory=make_factory(gateway),
        root=ROOT,
        scenarios=scenarios,
        catalog=catalog,
        langfuse_adapter=adapter,
    )
    assert summary["executed_runs"] == 2
    assert len(adapter.metas) == 2
    assert len(adapter.tracers) == 2
    assert adapter.flushes == 1
    assert "langfuse_top_level_warning" in summary["warnings"]
    first_meta = adapter.metas[0]
    assert set(first_meta) == {
        "experiment_id",
        "run_id",
        "scenario_id",
        "scenario_group",
        "model",
        "repetition",
        "prompt_version",
        "pipeline_version",
    }
    assert first_meta["experiment_id"] == "langfuse-runner"
    assert first_meta["scenario_id"] == "t1"
    assert first_meta["scenario_group"] == "typical"
    assert first_meta["repetition"] == 1
    assert first_meta["pipeline_version"] == "checkpoint-3.2"
    assert first_meta["prompt_version"]
    for tracer in adapter.tracers:
        assert len(tracer.finished) == 1
        status, criteria = tracer.finished[0]
        assert status == "ok"
        assert set(criteria) >= {"task_solved", "budget_valid", "critical_requirements_valid"}


# --- Офлайн-статистика -------------------------------------------------------


def test_quantile_linear_matches_linear_interpolation():
    data = [50, 10, 40, 20, 30, 0]
    original = list(data)
    assert quantile_linear(data, 0.0) == 0
    assert quantile_linear(data, 0.5) == 25
    assert quantile_linear(data, 0.9) == 45
    assert quantile_linear(data, 0.95) == 47.5
    assert quantile_linear(data, 1.0) == 50
    assert quantile_linear([1, 2, 3, 4], 0.5) == 2.5
    assert quantile_linear([1, 2, 3, 4], 0.9) == pytest.approx(3.7)
    assert quantile_linear([1, 2, 3, 4], 0.95) == pytest.approx(3.85)
    assert quantile_linear([], 0.5) is None
    assert quantile_linear([7], 0.9) == 7
    assert data == original
    with pytest.raises(ValueError):
        quantile_linear([1, 2], 1.5)


def test_compute_statistics_includes_failed_runs_and_handles_missing():
    runs = [
        {
            "run_id": "a1",
            "model": "m1",
            "pipeline_status": "ok",
            "criteria": {"task_solved": "pass"},
            "duration_ms": 100.0,
            "usage_complete": True,
            "tokens": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 999},
            "cost": {
                "currency": "USD",
                "complete": True,
                "amount": "0.1",
                "known_amount": "0.1",
                "source": "gateway",
            },
        },
        {
            "run_id": "a2",
            "model": "m1",
            "pipeline_status": "ok",
            "criteria": {"task_solved": "fail"},
            "duration_ms": 200.0,
            "usage_complete": False,
            "tokens": {"prompt_tokens": 20, "completion_tokens": 10},
            "cost": {
                "currency": "USD",
                "complete": False,
                "amount": None,
                "known_amount": "0.05",
                "source": "mixed",
            },
        },
        {
            "run_id": "a3",
            "model": "m1",
            "pipeline_status": "llm_transport_error",
            "criteria": {"task_solved": "fail"},
            "duration_ms": 300.0,
            "usage_complete": False,
            "tokens": None,
            "cost": {
                "currency": "USD",
                "complete": False,
                "amount": None,
                "known_amount": "0.02",
                "source": "mixed",
            },
        },
        {
            "run_id": "a4",
            "model": "m1",
            "pipeline_status": "ok",
            "criteria": {"task_solved": "pass"},
            "usage_complete": True,
            "tokens": {"prompt_tokens": 5, "completion_tokens": None, "total_tokens": 7},
        },
        {
            "run_id": "b1",
            "model": "m2",
            "pipeline_status": "ok",
            "criteria": {"task_solved": "pass"},
            "duration_ms": 50.0,
            "usage_complete": True,
            "tokens": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "cost": {
                "currency": "USD",
                "complete": True,
                "amount": "0.01",
                "known_amount": "0.01",
                "source": "tariff",
            },
        },
    ]
    stats = compute_statistics(runs)
    assert stats["schema_version"] == "checkpoint-3.2"
    assert stats["totals"] == {"runs": 5, "solved": 3, "solved_share": 0.6}

    m1 = stats["models"]["m1"]
    assert m1["runs"] == 4
    assert m1["solved"] == 2
    assert m1["solved_share"] == 0.5
    assert m1["errors_total"] == 1
    assert m1["errors_by_type"] == {"llm_transport_error": 1}
    assert m1["duration_ms"]["count"] == 3
    assert m1["duration_ms"]["missing"] == 1
    assert m1["duration_ms"]["p50"] == 200.0
    assert m1["duration_ms"]["p90"] == pytest.approx(280.0)
    assert m1["duration_ms"]["p95"] == pytest.approx(290.0)
    # total_tokens считается как prompt+completion до квантилей; total_tokens
    # из ответа не подменяет сумму, а при отсутствии completion берётся total.
    # Неполные измерения (usage_complete=False) не попадают в квантили как полные.
    assert m1["total_tokens"]["count"] == 2
    assert m1["total_tokens"]["missing"] == 2
    assert m1["total_tokens"]["p50"] == 11.0
    assert m1["total_tokens"]["p90"] == pytest.approx(14.2)
    assert m1["total_tokens"]["p95"] == pytest.approx(14.6)
    assert m1["prompt_tokens"]["count"] == 2
    assert m1["prompt_tokens"]["missing"] == 2
    assert m1["prompt_tokens"]["p50"] == 7.5
    assert m1["prompt_tokens"]["p90"] == pytest.approx(9.5)
    assert m1["completion_tokens"]["count"] == 1
    assert m1["completion_tokens"]["missing"] == 3
    assert m1["completion_tokens"]["p50"] == 5.0
    assert m1["completion_tokens"]["p90"] == 5.0
    assert m1["completion_tokens"]["p95"] == 5.0
    assert m1["usage_complete_runs"] == 2
    assert m1["usage_incomplete_runs"] == 2
    # Неудачные и неполные запуски не исключаются из расходов.
    assert m1["cost"]["runs"] == 3
    assert m1["cost"]["missing"] == 1
    assert m1["cost"]["complete_runs"] == 1
    assert m1["cost"]["incomplete_runs"] == 2
    assert m1["cost"]["complete"] is False
    assert m1["cost"]["amount"] is None
    assert m1["cost"]["known_amount"] == "0.17"
    assert m1["cost"]["sources"] == ["gateway", "mixed"]
    assert m1["cost"]["currency"] == "USD"

    m2 = stats["models"]["m2"]
    assert m2["runs"] == 1
    assert m2["cost"]["complete"] is True
    assert m2["cost"]["amount"] == "0.01"
    assert m2["cost"]["known_amount"] == "0.01"
    assert m2["cost"]["source"] if "source" in m2["cost"] else True
    assert m2["duration_ms"]["p50"] == 50.0

    text = format_statistics(stats)
    assert "Всего запусков: 5; решено: 3 (60.0%)" in text
    assert "Модель: m1" in text
    assert "count=3, missing=1" in text
    assert "llm_transport_error=1" in text
    assert "amount=—" in text
    assert "known_amount=0.17" in text
    parsed = json.loads(statistics_to_json(stats))
    assert parsed["totals"]["runs"] == 5


def test_compute_statistics_without_models_and_empty():
    stats = compute_statistics([])
    assert stats["totals"] == {"runs": 0, "solved": 0, "solved_share": None}
    assert stats["models"] == {}
    assert "Запусков в журнале нет." in format_statistics(stats)


def test_cost_recalculation_from_calls_and_tariffs():
    tariffs = {
        "currency": "USD",
        "unit_tokens": 1000,
        "models": {
            "m1": {"prompt_tokens": 1, "completion_tokens": 2, "cached_tokens": None}
        },
    }
    runs = [
        {"run_id": "r1", "model": "m1", "scenario_id": "t1", "repetition": 1},
        {"run_id": "r2", "model": "m1", "scenario_id": "t2", "repetition": 1},
    ]
    calls = [
        {
            "run_id": "r1",
            "call_index": 1,
            "attempt_index": 1,
            "potentially_billable": True,
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            "model_requested": "m1",
        },
        {
            "run_id": "r2",
            "call_index": 1,
            "attempt_index": 1,
            "potentially_billable": True,
            "usage": None,
            "model_requested": "m1",
        },
    ]
    stats = compute_statistics(runs, calls, tariffs=tariffs)
    recalculated = stats["cost_recalculated"]
    assert len(recalculated["runs"]) == 2
    r1 = recalculated["runs"][0]["cost"]
    assert r1["complete"] is True
    assert r1["source"] == "tariff"
    assert r1["amount"] == "0.2"
    m1 = recalculated["models"]["m1"]
    assert m1["complete"] is False
    assert m1["amount"] is None
    assert m1["known_amount"] == "0.2"
    assert m1["source"] == "mixed"
    assert m1["runs"] == 2
    assert m1["complete_runs"] == 1
    assert m1["incomplete_runs"] == 1
    assert m1["missing_attempts"] == 1

    # Без переданных calls пересчёт не добавляется.
    assert "cost_recalculated" not in compute_statistics(runs)


def test_load_statistics_from_disk_and_errors(tmp_path):
    exp = tmp_path / "exp"
    exp.mkdir()
    (exp / "runs.jsonl").write_text(
        json.dumps(
            {
                "run_id": "r1",
                "model": "gpt-6-luna",
                "pipeline_status": "ok",
                "criteria": {"task_solved": "pass"},
                "duration_ms": 12.0,
                "usage_complete": True,
                "tokens": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
                "cost": {
                    "currency": "USD",
                    "complete": True,
                    "amount": "0.001",
                    "known_amount": "0.001",
                    "source": "gateway",
                },
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    stats = load_statistics(exp)
    assert stats["totals"]["runs"] == 1
    assert stats["models"]["gpt-6-luna"]["solved"] == 1
    assert load_statistics(None, base_dir=tmp_path, experiment_id="exp")["totals"]["runs"] == 1

    with pytest.raises(StatsError):
        load_statistics(tmp_path / "missing")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(StatsError):
        load_statistics(empty)
    with pytest.raises(StatsError):
        load_statistics(None)
    (exp / "runs.jsonl").write_text("{broken json\n", encoding="utf-8")
    with pytest.raises(StatsError):
        load_statistics(exp)


# --- Конфигурация и CLI ------------------------------------------------------


VALID_ENV = {
    "OPENROUTER_API_KEY": "cli-secret-key",
    "OPENROUTER_API_URL": "https://disputa.ru/api/llm/v1",
    "CHAT_MODEL": "deepseek/deepseek-v4.1-flash",
    "LANGFUSE_ENABLED": "false",
}

ENV_KEYS = (
    "OPENROUTER_API_KEY",
    "OPENROUTER_API_URL",
    "CHAT_MODEL",
    "LANGFUSE_ENABLED",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_BASE_URL",
)


@pytest.fixture
def clean_env(monkeypatch):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def write_env_file(tmp_path, values):
    path = tmp_path / ".env.test"
    path.write_text(
        "".join(f"{key}={value}\n" for key, value in values.items()), encoding="utf-8"
    )
    return path


def test_validate_config_and_load_environment(clean_env, tmp_path, monkeypatch):
    from src.benchmark import load_environment, validate_config

    report = validate_config(VALID_ENV)
    assert report["ok"] is True
    assert report["errors"] == []
    assert report["checks"]["llm"]["ok"] is True
    assert report["checks"]["llm"]["chat_model"] == "deepseek/deepseek-v4.1-flash"
    assert report["checks"]["llm"]["allowed_models"] == list(ALLOWED_CHAT_MODELS)
    assert report["checks"]["langfuse"]["enabled"] is False
    assert report["checks"]["catalog"]["items"] == 56
    assert report["checks"]["scenarios"]["count"] == 30
    assert report["checks"]["tariffs"]["ok"] is True
    assert report["checks"]["tariffs"]["configured_models"] == []
    assert any("нет заполненных ставок" in w for w in report["warnings"])
    assert any("Langfuse выключен" in w for w in report["warnings"])
    assert "cli-secret-key" not in json.dumps(report, ensure_ascii=False)

    bad = validate_config(
        {
            "OPENROUTER_API_KEY": "",
            "OPENROUTER_API_URL": "https://evil.example/v1",
            "CHAT_MODEL": "not-allowed",
            "LANGFUSE_ENABLED": "true",
            "LANGFUSE_PUBLIC_KEY": "pk-only",
            "LANGFUSE_SECRET_KEY": "",
        }
    )
    assert bad["ok"] is False
    joined = " ".join(bad["errors"])
    assert "OPENROUTER_API_KEY" in joined
    assert "OPENROUTER_API_URL" in joined
    assert "CHAT_MODEL" in joined
    assert "LANGFUSE" in joined
    assert "pk-only" not in json.dumps(bad, ensure_ascii=False)

    # load_environment читает файл, не меняя os.environ.
    monkeypatch.setenv("BENCH_UNIQUE_VAR", "from-process")
    env_file = tmp_path / ".env.load"
    env_file.write_text("BENCH_UNIQUE_VAR=from-file\nOTHER_VAR=other\n", encoding="utf-8")
    loaded = load_environment(env_file=env_file)
    assert loaded["BENCH_UNIQUE_VAR"] == "from-process"
    assert loaded["OTHER_VAR"] == "other"
    assert os.environ["BENCH_UNIQUE_VAR"] == "from-process"
    explicit = load_environment({"A": "1"}, env_file=env_file)
    assert explicit == {"A": "1"}


def test_cli_config_check_json_and_text(clean_env, tmp_path, capsys):
    env_file = write_env_file(tmp_path, VALID_ENV)
    assert cli_main(["config-check", "--env-file", str(env_file), "--json"]) == 0
    output = capsys.readouterr()
    report = json.loads(output.out)
    assert report["ok"] is True
    assert report["checks"]["llm"]["chat_model_allowed"] is True
    assert "cli-secret-key" not in output.out
    assert "cli-secret-key" not in output.err

    assert cli_main(["config-check", "--env-file", str(env_file)]) == 0
    output = capsys.readouterr()
    assert "Проверка конфигурации (без сети): OK" in output.out
    assert "deepseek/deepseek-v4.1-flash" in output.out
    assert "Langfuse: выключен" in output.out
    assert "cli-secret-key" not in output.out

    empty = write_env_file(tmp_path, {})
    assert cli_main(["config-check", "--env-file", str(empty), "--json"]) == 2
    output = capsys.readouterr()
    bad = json.loads(output.out)
    assert bad["ok"] is False
    assert bad["errors"]


def test_cli_dry_run_without_network(capsys):
    assert (
        cli_main(
            [
                "dry-run",
                "--preset",
                "smoke",
                "--experiment-id",
                "cli-dry",
                "--seed",
                "42",
                "--json",
            ]
        )
        == 0
    )
    output = capsys.readouterr()
    plan = json.loads(output.out)
    assert plan["experiment_id"] == "cli-dry"
    assert plan["preset"] == "smoke"
    assert plan["models"] == list(ALLOWED_CHAT_MODELS)
    assert plan["scenario_ids"] == ["t1", "n10"]
    assert plan["repetitions"] == 1
    assert plan["runs_count"] == 10
    assert plan["logical_llm_calls_max"] == 20
    assert len(plan["items"]) == 10

    assert (
        cli_main(
            [
                "dry-run",
                "--models",
                "gpt-6-luna,claude-sonnet-5-5",
                "--scenarios",
                "t1,n10",
                "--repetitions",
                "2",
                "--experiment-id",
                "cli-custom",
                "--json",
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["models"] == ["gpt-6-luna", "claude-sonnet-5-5"]
    assert plan["repetitions"] == 2
    assert plan["runs_count"] == 8
    assert plan["logical_llm_calls_max"] == 16

    assert cli_main(["dry-run", "--preset", "smoke", "--experiment-id", "cli-text"]) == 0
    text = capsys.readouterr().out
    assert "Запусков: 10" in text
    assert "Логических LLM-вызовов (максимум): 20" in text

    assert (
        cli_main(
            [
                "dry-run",
                "--preset",
                "smoke",
                "--models",
                "gpt-6-luna,unknown/model",
                "--experiment-id",
                "cli-bad",
            ]
        )
        == 2
    )
    output = capsys.readouterr()
    assert "Ошибка плана" in output.err
    assert "unknown/model" in output.err


def test_cli_smoke_fails_before_network_without_config(clean_env, tmp_path, capsys):
    empty = write_env_file(tmp_path, {})
    out_dir = tmp_path / "runs"
    code = cli_main(
        ["smoke", "--env-file", str(empty), "--output-dir", str(out_dir)]
    )
    assert code == 2
    output = capsys.readouterr()
    assert "Конфигурация не прошла проверку" in output.err
    assert "cli-secret-key" not in output.err
    assert not out_dir.exists()


def test_cli_stats_from_experiment_directory(
    tmp_path, catalog, scenarios, capsys, monkeypatch
):
    gateway = FakeGateway(scenarios)
    plan = build_plan(
        scenarios,
        models=["gpt-6-luna"],
        scenario_ids=["t1"],
        repetitions=1,
        experiment_id="cli-stats-exp",
    )
    summary = run_benchmark(
        plan,
        base_dir=tmp_path / "runs",
        client_factory=make_factory(gateway),
        root=ROOT,
        scenarios=scenarios,
        catalog=catalog,
    )
    exp_dir = summary["experiment_dir"]

    assert cli_main(["stats", "--experiment-dir", exp_dir, "--json"]) == 0
    output = capsys.readouterr()
    stats = json.loads(output.out)
    assert stats["totals"] == {"runs": 1, "solved": 1, "solved_share": 1.0}
    model = stats["models"]["gpt-6-luna"]
    assert model["runs"] == 1
    assert model["errors_total"] == 0
    assert model["duration_ms"]["count"] == 1
    assert model["total_tokens"]["p50"] == 30.0
    assert model["cost"]["amount"] == "0.02"
    assert model["cost"]["known_amount"] == "0.02"
    assert "cost_recalculated" in stats
    assert stats["cost_recalculated"]["models"]["gpt-6-luna"]["complete"] is True

    assert cli_main(["stats", "--experiment-dir", exp_dir]) == 0
    text = capsys.readouterr().out
    assert "Всего запусков: 1; решено: 1 (100.0%)" in text
    assert "Модель: gpt-6-luna" in text
    assert "total_tokens" not in text
    assert "Суммарные токены: count=1, missing=0" in text

    assert (
        cli_main(
            [
                "stats",
                "--experiment-id",
                "cli-stats-exp",
                "--output-dir",
                str(tmp_path / "runs"),
            ]
        )
        == 0
    )
    assert "Модель: gpt-6-luna" in capsys.readouterr().out

    assert cli_main(["stats", "--experiment-id", "missing", "--output-dir", str(tmp_path / "runs")]) == 2
    assert "Ошибка статистики" in capsys.readouterr().err
    assert cli_main(["stats"]) == 2
    assert "Укажите --experiment-id" in capsys.readouterr().err


def test_run_benchmark_from_env_rejects_invalid_config_before_network(clean_env, tmp_path, scenarios):
    from src.benchmark import run_benchmark_from_env

    plan = build_plan(
        scenarios,
        models=["gpt-6-luna"],
        scenario_ids=["t1"],
        repetitions=1,
        experiment_id="from-env-bad",
    )
    with pytest.raises(BenchmarkError):
        run_benchmark_from_env(
            plan,
            env={"CHAT_MODEL": "gpt-6-luna"},
            base_dir=tmp_path / "runs",
        )
    assert not (tmp_path / "runs" / "from-env-bad").exists()
