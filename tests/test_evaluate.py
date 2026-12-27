import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import evaluate as ev
from src.catalog import ConfigError, EXPECTED_CHAT_MODEL, LLMResponse, LLMTransportError, MODEL_AMBIGUITY_CODES, PROFILE_FIELDS, retrieve

ROOT = Path(__file__).resolve().parents[1]


def setup_root(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    docs_dir = tmp_path / "docs"
    data_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "data" / "catalog.json", data_dir / "catalog.json")
    shutil.copy(ROOT / "data" / "scenarios.json", data_dir / "scenarios.json")
    return tmp_path


def repo_scenarios():
    return json.loads((ROOT / "data" / "scenarios.json").read_text(encoding="utf-8"))


def valid_profile_for(scenario):
    profile = {field: None for field in PROFILE_FIELDS}
    profile["ambiguities"] = []
    profile["warnings"] = []
    for field, value in scenario["expected_profile"].items():
        profile[field] = value
    profile["ambiguities"] = sorted(
        reason for reason in scenario["expected_reasons"] if reason in MODEL_AMBIGUITY_CODES
    )
    profile["warnings"] = sorted(profile.get("warnings") or [])
    return profile


def valid_response_for(scenario, mutate=None):
    profile = valid_profile_for(scenario)
    if mutate:
        mutate(profile)
    return json.dumps(profile, ensure_ascii=False)


class FakeClient:
    def __init__(self, responses, default_response=None, fail_on_call=None):
        self.responses = list(responses) if isinstance(responses, list) else None
        self.default_response = default_response
        self.map = responses if isinstance(responses, dict) else {}
        self.fail_on_call = fail_on_call
        self.calls = []
        self._response_index = 0

    def complete(self, system_prompt, user_text):
        self.calls.append(user_text)
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise LLMTransportError("connection_error", "тестовая сетевая ошибка")
        if self.responses is not None:
            content = self.responses[self._response_index % len(self.responses)]
            self._response_index += 1
        elif user_text in self.map:
            content = self.map[user_text]
        else:
            content = self.default_response
        if content is None:
            raise AssertionError(f"Нет подготовленного ответа для: {user_text}")
        return LLMResponse(
            content=content,
            model_requested=EXPECTED_CHAT_MODEL,
            model_returned="gateway-gpt-6-luna",
            usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        )


def write_store(root: Path, scenarios, override_responses=None, complete=True, include_ids=None):
    data = ev.new_store(scenarios)
    override_responses = override_responses or {}
    for scenario in scenarios:
        if include_ids is not None and scenario["id"] not in include_ids:
            continue
        content = override_responses.get(scenario["id"], valid_response_for(scenario))
        entry = ev.build_case_entry(
            scenario,
            LLMResponse(
                content=content,
                model_requested=EXPECTED_CHAT_MODEL,
                model_returned="gateway-gpt-6-luna",
                usage={"total_tokens": 30},
            ),
        )
        data["cases"][scenario["id"]] = entry
    data["meta"]["complete"] = complete
    ev.atomic_save_json(root / "data" / "llm_responses.json", data)
    return data


def test_smoke_caches_first_result_without_new_call(tmp_path, capsys):
    root = setup_root(tmp_path)
    scenarios = repo_scenarios()
    client = FakeClient({}, default_response=valid_response_for(scenarios[0]))
    assert ev.run_smoke(root, client_factory=lambda: client) == 0
    assert len(client.calls) == 1
    stored = json.loads((root / "data" / "llm_responses.json").read_text(encoding="utf-8"))
    assert list(stored["cases"].keys()) == ["t1"]
    assert stored["cases"]["t1"]["response_text"] == valid_response_for(scenarios[0])
    out = capsys.readouterr().out
    assert "Профиль:" in out
    assert "Найденные пары:" in out
    assert "PASS" in out
    assert "Usage:" in out
    before = (root / "data" / "llm_responses.json").read_bytes()

    def forbidden_factory():
        raise AssertionError("повторный smoke не должен вызывать клиент")

    assert ev.run_smoke(root, client_factory=forbidden_factory) == 0
    assert (root / "data" / "llm_responses.json").read_bytes() == before
    out2 = capsys.readouterr().out
    assert "использован сохранённый результат" in out2


def test_smoke_invalid_json_is_saved_failure_without_auto_retry(tmp_path, capsys):
    root = setup_root(tmp_path)
    client = FakeClient({}, default_response="not json")
    assert ev.run_smoke(root, client_factory=lambda: client) == 1
    assert len(client.calls) == 1
    stored = json.loads((root / "data" / "llm_responses.json").read_text(encoding="utf-8"))
    assert stored["cases"]["t1"]["response_text"] == "not json"
    capsys.readouterr()

    def forbidden_factory():
        raise AssertionError("повторный smoke не должен делать новый вызов")

    assert ev.run_smoke(root, client_factory=forbidden_factory) == 1
    out = capsys.readouterr().out
    assert "extraction_error" in out


def test_smoke_transport_and_config_errors(tmp_path):
    root = setup_root(tmp_path)

    class FailingClient:
        def complete(self, system_prompt, user_text):
            raise LLMTransportError("auth_error", "Ошибка авторизации LLM-шлюза (HTTP 401).")

    assert ev.run_smoke(root, client_factory=lambda: FailingClient()) == 1
    assert not (root / "data" / "llm_responses.json").exists()

    def config_error_factory():
        raise ConfigError("CHAT_MODEL должен быть gpt-6-luna.")

    assert ev.run_smoke(root, client_factory=config_error_factory) == 2
    assert not (root / "data" / "llm_responses.json").exists()


def test_smoke_bad_config_does_not_reach_network(tmp_path):
    from src.catalog.llm_client import client_from_env

    with pytest.raises(ConfigError):
        client_from_env(
            {
                "OPENROUTER_API_KEY": "dummy",
                "OPENROUTER_API_URL": "https://wrong.example/v1",
                "CHAT_MODEL": "gpt-6-luna",
            }
        )


def test_live_requires_smoke_and_uses_saved_first_result(tmp_path, capsys):
    root = setup_root(tmp_path)
    scenarios = repo_scenarios()
    assert ev.run_live(root, client_factory=lambda: None) == 2

    smoke_client = FakeClient({}, default_response=valid_response_for(scenarios[0]))
    assert ev.run_smoke(root, client_factory=lambda: smoke_client) == 0
    capsys.readouterr()
    live_responses = {s["text"]: valid_response_for(s) for s in scenarios[1:]}
    live_client = FakeClient(live_responses)
    assert ev.run_live(root, client_factory=lambda: live_client) == 0
    assert len(live_client.calls) == 19
    assert smoke_client.calls == [scenarios[0]["text"]]
    stored = json.loads((root / "data" / "llm_responses.json").read_text(encoding="utf-8"))
    assert len(stored["cases"]) == 20
    assert stored["meta"]["complete"] is True
    report = (root / "docs" / "results.md").read_text(encoding="utf-8")
    assert "20/20 (100.0%)" in report
    assert "| типичный | 5/5 | 100.0% |" in report
    assert str(tmp_path) not in report
    assert "20:00" not in report

    before = (root / "data" / "llm_responses.json").read_bytes()
    report_before = report
    calls_before = len(live_client.calls)
    assert ev.run_live(root, client_factory=lambda: (_ for _ in ()).throw(AssertionError("не должен вызываться"))) == 2
    assert len(live_client.calls) == calls_before
    assert (root / "data" / "llm_responses.json").read_bytes() == before
    assert (root / "docs" / "results.md").read_text(encoding="utf-8") == report_before


def test_live_stops_on_network_error_and_resumes_without_repaying(tmp_path, capsys):
    root = setup_root(tmp_path)
    scenarios = repo_scenarios()
    smoke_client = FakeClient({}, default_response=valid_response_for(scenarios[0]))
    assert ev.run_smoke(root, client_factory=lambda: smoke_client) == 0
    partial_map = {s["text"]: valid_response_for(s) for s in scenarios[1:]}
    failing_client = FakeClient(partial_map, fail_on_call=4)
    assert ev.run_live(root, client_factory=lambda: failing_client) == 1
    stored = json.loads((root / "data" / "llm_responses.json").read_text(encoding="utf-8"))
    assert len(stored["cases"]) == 4
    assert stored["meta"]["complete"] is False
    report_partial = (root / "docs" / "results.md").read_text(encoding="utf-8")
    assert "НЕ ЗАВЕРШЁН" in report_partial
    assert "неполный" in report_partial.lower()
    saved_ids = sorted(stored["cases"].keys())
    assert saved_ids == ["t1", "t2", "t3", "t4"]
    preserved = {sid: stored["cases"][sid]["response_text"] for sid in saved_ids}

    resume_map = {s["text"]: valid_response_for(s) for s in scenarios if s["id"] not in stored["cases"]}
    resume_client = FakeClient(resume_map)
    assert ev.run_live(root, client_factory=lambda: resume_client) == 0
    assert len(resume_client.calls) == 20 - 4
    stored_final = json.loads((root / "data" / "llm_responses.json").read_text(encoding="utf-8"))
    assert len(stored_final["cases"]) == 20
    assert stored_final["meta"]["complete"] is True
    for sid, response_text in preserved.items():
        assert stored_final["cases"][sid]["response_text"] == response_text
    assert "20/20 (100.0%)" in (root / "docs" / "results.md").read_text(encoding="utf-8")


def test_live_records_invalid_model_json_as_failure_and_continues(tmp_path, capsys):
    root = setup_root(tmp_path)
    scenarios = repo_scenarios()
    smoke_client = FakeClient({}, default_response=valid_response_for(scenarios[0]))
    assert ev.run_smoke(root, client_factory=lambda: smoke_client) == 0
    broken_scenario = next(s for s in scenarios if s["id"] == "c2")
    live_map = {s["text"]: valid_response_for(s) for s in scenarios[1:]}
    live_map[broken_scenario["text"]] = '{"scenario": "gaming"}'
    live_client = FakeClient(live_map)
    assert ev.run_live(root, client_factory=lambda: live_client) == 0
    stored = json.loads((root / "data" / "llm_responses.json").read_text(encoding="utf-8"))
    assert stored["cases"]["c2"]["response_text"] == '{"scenario": "gaming"}'
    assert stored["meta"]["complete"] is True
    report = (root / "docs" / "results.md").read_text(encoding="utf-8")
    assert "19/20 (95.0%)" in report
    assert "`c2`" in report
    assert "extraction_error" in report
    assert "FAIL" in report


def test_live_reset_is_explicit_and_requires_smoke_again(tmp_path):
    root = setup_root(tmp_path)
    scenarios = repo_scenarios()
    smoke_client = FakeClient({}, default_response=valid_response_for(scenarios[0]))
    assert ev.run_smoke(root, client_factory=lambda: smoke_client) == 0
    live_client = FakeClient({s["text"]: valid_response_for(s) for s in scenarios[1:]})
    assert ev.run_live(root, client_factory=lambda: live_client) == 0
    # Без --reset завершённый прогон не перезаписывается.
    assert ev.run_live(root) == 2
    # Явный сброс удаляет сохранённый прогон и требует снова пройти --smoke.
    assert ev.run_live(root, reset=True) == 2
    assert not (root / "data" / "llm_responses.json").exists()


def test_replay_offline_no_key_no_network_and_no_store_mutation(tmp_path, monkeypatch, capsys):
    root = setup_root(tmp_path)
    scenarios = repo_scenarios()
    write_store(root, scenarios)
    stored_before = (root / "data" / "llm_responses.json").read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("replay не должен обращаться к клиенту/сети/окружению")

    monkeypatch.setattr(ev, "load_client_from_env", forbidden)
    monkeypatch.setattr("src.catalog.llm_client._default_transport", forbidden)
    assert ev.run_replay(root) == 0
    assert (root / "data" / "llm_responses.json").read_bytes() == stored_before
    report = (root / "docs" / "results.md").read_text(encoding="utf-8")
    assert "replay (повторная оценка сохранённых ответов без ключа и сети)" in report
    assert "20/20 (100.0%)" in report
    assert "Прогон НЕ ЗАВЕРШЁН" not in report
    assert str(tmp_path) not in report


def test_cli_main_smoke_and_live_offline_with_injected_transport(tmp_path, monkeypatch):
    root = setup_root(tmp_path)
    scenarios = repo_scenarios()
    monkeypatch.chdir(root)
    fake = FakeClient({s["text"]: valid_response_for(s) for s in scenarios})
    monkeypatch.setattr(ev, "load_client_from_env", lambda: fake)
    assert ev.main(["--smoke"]) == 0
    assert len(fake.calls) == 1
    assert ev.main(["--live"]) == 0
    assert len(fake.calls) == 20
    assert (root / "docs" / "results.md").exists()
    assert "20/20 (100.0%)" in (root / "docs" / "results.md").read_text(encoding="utf-8")


def test_replay_cli_subprocess_offline_in_temp_root(tmp_path):
    root = setup_root(tmp_path)
    write_store(root, repo_scenarios())
    env = os.environ.copy()
    for key in ("OPENROUTER_API_KEY", "OPENROUTER_API_URL", "CHAT_MODEL", "EMBEDDING_MODEL"):
        env.pop(key, None)
    env.pop("PYTHONIOENCODING", None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [sys.executable, "-m", "scripts.evaluate", "--replay"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "Replay:" in result.stdout
    assert (root / "docs" / "results.md").exists()


def test_replay_missing_file_and_incomplete_not_claimed_full(tmp_path, capsys):
    root = setup_root(tmp_path)
    assert ev.run_replay(root) == 2
    scenarios = repo_scenarios()
    write_store(root, scenarios, complete=False, include_ids={"t1", "t2", "t3", "t4", "t5"})
    assert ev.run_replay(root) == 0
    report = (root / "docs" / "results.md").read_text(encoding="utf-8")
    assert "НЕ ЗАВЕРШЁН" in report
    assert "неполный" in report.lower()
    assert "5/20 (25.0%)" in report
    assert "Полнота прогона: неполный" in report


def test_replay_rejects_mixed_dataset_model_and_prompt_hashes(tmp_path):
    root = setup_root(tmp_path)
    scenarios = repo_scenarios()
    data = write_store(root, scenarios)
    path = root / "data" / "llm_responses.json"

    for mutate in (
        lambda d: d["meta"].__setitem__("model_requested", "other-model"),
        lambda d: d["meta"].__setitem__("prompt_sha256", "0" * 64),
        lambda d: d["meta"].__setitem__("scenarios_sha256", "1" * 64),
        lambda d: d["cases"]["t1"].__setitem__("input_sha256", "2" * 64),
        lambda d: d["cases"]["t1"].__setitem__("prompt_sha256", "3" * 64),
    ):
        bad = copy.deepcopy(data)
        mutate(bad)
        path.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
        assert ev.run_replay(root) == 2


def test_metric_exact_match_rules():
    scenario = {
        "expected_status": "ok",
        "expected_reasons": [],
        "expected_pairs": [["cpu_a", "gpu_a"], ["cpu_b", "gpu_b"]],
    }
    assert ev.is_case_success(scenario, "ok", [], scenario["expected_pairs"], [])
    assert not ev.is_case_success(scenario, "ok", [], [["cpu_a", "gpu_x"], ["cpu_b", "gpu_b"]], [])
    assert not ev.is_case_success(scenario, "ok", [], [["cpu_b", "gpu_b"], ["cpu_a", "gpu_a"]], [])
    assert not ev.is_case_success(
        scenario, "ok", [], [["cpu_a", "gpu_a"], ["cpu_b", "gpu_b"], ["cpu_c", "gpu_c"]], []
    )
    assert not ev.is_case_success(scenario, "ok", [], [["cpu_a", "gpu_a"]], [])
    empty_expected = {
        "expected_status": "no_match",
        "expected_reasons": ["no_candidates"],
        "expected_pairs": [],
    }
    assert ev.is_case_success(empty_expected, "no_match", ["no_candidates"], [], [])
    # Неверный статус при пустом списке — провал.
    assert not ev.is_case_success(empty_expected, "needs_clarification", ["no_candidates"], [], [])
    assert not ev.is_case_success(scenario, "ok", [], [], [])


def test_verify_result_detects_wrong_price_card_duplicate_and_empty_ok():
    catalog = ev.load_dataset(ROOT)[1]
    profile = {
        "scenario": "office",
        "graphics_mode": None,
        "budget_system_rub": 50000,
        "budget_bundle_rub": None,
        "cpu_brand_required": None,
        "cpu_brand_preferred": None,
        "gpu_brand_required": None,
        "gpu_brand_preferred": None,
        "min_vram_gb": None,
        "ambiguities": [],
        "warnings": [],
    }
    result = retrieve(profile, catalog)
    assert ev.verify_result(result, catalog) == []
    wrong_price = copy.deepcopy(result)
    wrong_price["items"][0]["total_rub"] += 1
    issues = ev.verify_result(wrong_price, catalog)
    assert issues and "сумма" in issues[0]
    scenario = {
        "expected_status": "ok",
        "expected_reasons": [],
        "expected_pairs": [[item["cpu"]["id"], None] for item in result["items"]],
    }
    assert not ev.is_case_success(
        scenario,
        result["status"],
        result["reasons"],
        [[item["cpu"]["id"], None] for item in result["items"]],
        issues,
    )
    wrong_card = copy.deepcopy(result)
    wrong_card["items"][0]["cpu"]["name"] = "Подменённое имя"
    assert ev.verify_result(wrong_card, catalog)
    duplicated = copy.deepcopy(result)
    duplicated["items"] = [result["items"][0], copy.deepcopy(result["items"][0])]
    duplicate_issues = ev.verify_result(duplicated, catalog)
    assert any("дубликат" in issue for issue in duplicate_issues)
    empty_ok = copy.deepcopy(result)
    empty_ok["items"] = []
    assert ev.verify_result(empty_ok, catalog)


def test_profile_diffs_are_preserved_when_output_coincides(tmp_path):
    root = setup_root(tmp_path)
    scenarios = repo_scenarios()
    t1 = scenarios[0]
    mutated = valid_response_for(t1, mutate=lambda p: p.__setitem__("warnings", []))
    write_store(root, scenarios, override_responses={"t1": mutated})
    data = json.loads((root / "data" / "llm_responses.json").read_text(encoding="utf-8"))
    catalog = ev.load_dataset(root)[1]
    row = ev.evaluate_case(t1, data["cases"]["t1"], catalog)
    assert row["passed"] is True
    assert any(diff["field"] == "warnings" for diff in row["profile_diffs"])
    report_text = ev.render_report(scenarios, catalog, data, "replay")
    assert "warnings: ожидалось" in report_text
    assert "| t1 |" in report_text
    assert "PASS" in report_text


def test_error_separation_extraction_and_retrieval_mismatch(tmp_path, monkeypatch):
    root = setup_root(tmp_path)
    scenarios = repo_scenarios()
    t1, t2, t3 = scenarios[0], scenarios[1], scenarios[2]
    responses = {
        t2["id"]: "not json",
        t1["id"]: valid_response_for(t1, mutate=lambda p: p.__setitem__("warnings", [])),
    }
    data = write_store(root, scenarios, override_responses=responses)
    catalog = ev.load_dataset(root)[1]
    report = ev.render_report(scenarios, catalog, data, "replay")
    assert "Ошибки извлечения (невалидный ответ модели или отсутствующий ответ): `t2`" in report
    assert "Расхождения ключевых полей профиля (диагностика): `t1`" in report
    assert "но статус/причины/пары не совпали" in report

    # Имитируем ошибку поиска при совпавшем профиле: подменяем результат на валидный, но чужой.
    original_retrieve = ev.retrieve

    def wrong_retrieve(profile, catalog_arg):
        result = original_retrieve(profile, catalog_arg)
        if profile["scenario"] == "gaming" and profile.get("budget_bundle_rub") == 50000:
            other_profile = copy.deepcopy(profile)
            other_profile["scenario"] = "office"
            other_profile["graphics_mode"] = "igpu"
            return original_retrieve(other_profile, catalog_arg)
        return result

    monkeypatch.setattr(ev, "retrieve", wrong_retrieve)
    row = ev.evaluate_case(t3, data["cases"][t3["id"]], catalog)
    assert row["passed"] is False
    assert row["profile_diffs"] == []
    assert row["error_type"] == "retrieval_mismatch"


def test_replay_report_contains_table_groups_and_no_absolute_path(tmp_path):
    root = setup_root(tmp_path)
    scenarios = repo_scenarios()
    write_store(root, scenarios)
    assert ev.run_replay(root) == 0
    report = (root / "docs" / "results.md").read_text(encoding="utf-8")
    assert "| ID | Группа | Запрос | Ожидаемо | Фактически | PASS/FAIL | Расхождения профиля | Ошибки |" in report
    for scenario in scenarios:
        assert f"| {scenario['id']} |" in report
    for label in ("типичный", "сложный", "граничный", "неоднозначный/невыполнимый"):
        assert f"| {label} | 5/5 | 100.0% |" in report
    assert "**Всего** | **20/20** | **100.0%**" in report
    assert str(tmp_path) not in report
    assert "C:\\" not in report and "/Users/" not in report
