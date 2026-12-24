import json
from pathlib import Path

from src.catalog import MODEL_AMBIGUITY_CODES, PROFILE_FIELDS, load_catalog, retrieve
from scripts.evaluate import load_dataset, validate_scenarios

ROOT = Path(__file__).resolve().parents[1]


def load_scenarios():
    return json.loads((ROOT / "data" / "scenarios.json").read_text(encoding="utf-8"))


def full_profile_from_expected(scenario):
    profile = {field: None for field in PROFILE_FIELDS}
    profile["ambiguities"] = []
    profile["warnings"] = []
    for field, value in scenario["expected_profile"].items():
        profile[field] = value
    profile["ambiguities"] = sorted(
        reason for reason in scenario["expected_reasons"] if reason in MODEL_AMBIGUITY_CODES
    )
    return profile


def test_scenarios_repository_are_complete_unique_and_balanced():
    scenarios = load_scenarios()
    catalog = load_catalog(ROOT / "data" / "catalog.json")
    validate_scenarios(scenarios, catalog)
    assert len(scenarios) == 20
    assert len({item["id"] for item in scenarios}) == 20
    assert len({item["text"] for item in scenarios}) == 20
    groups = [item["group"] for item in scenarios]
    for group in ("typical", "complex", "boundary", "ambiguous"):
        assert groups.count(group) == 5
    ambiguous = [item for item in scenarios if item["group"] == "ambiguous"]
    assert sum(1 for item in ambiguous if item["expected_status"] == "no_match") >= 2
    assert sum(1 for item in ambiguous if item["expected_status"] == "needs_clarification") >= 2


def test_scenarios_cover_required_contract_features():
    scenarios = load_scenarios()
    by_id = {item["id"]: item for item in scenarios}
    all_pairs = [pair for item in scenarios for pair in item["expected_pairs"]]
    assert any(pair[1] is None for pair in all_pairs)
    assert any(
        by_id["c1"]["expected_profile"]["scenario"] == "gaming"
        and by_id["c1"]["expected_profile"]["graphics_mode"] == "igpu"
        and "igpu_gaming_not_estimated"
        not in by_id["c1"]["expected_profile"].get("warnings", [])
        for _ in [0]
    )
    assert any(item["expected_profile"].get("budget_bundle_rub") and item["expected_profile"].get("budget_system_rub") is None for item in scenarios)
    assert any(item["expected_profile"].get("budget_system_rub") for item in scenarios)
    assert any(item["expected_profile"].get("cpu_brand_required") for item in scenarios)
    assert any(item["expected_profile"].get("cpu_brand_preferred") for item in scenarios)
    assert any(item["expected_profile"].get("gpu_brand_required") for item in scenarios)
    assert any(item["expected_profile"].get("gpu_brand_preferred") for item in scenarios)
    assert any(
        item["expected_profile"].get("cpu_brand_required") == "AMD"
        and item["expected_profile"].get("gpu_brand_required") == "NVIDIA"
        for item in scenarios
    )
    assert any(item["expected_profile"].get("min_vram_gb") for item in scenarios)
    assert any(len(item["expected_pairs"]) == 1 and item["expected_pairs"][0][1] is None for item in scenarios)
    assert by_id["b1"]["expected_profile"]["budget_bundle_rub"] == 63000
    assert by_id["b2"]["expected_profile"]["budget_bundle_rub"] == 62999
    assert any("120к" in item["text"] for item in scenarios)
    assert any("тыс." in item["text"] for item in scenarios)
    assert any("120 000 рублей" in item["text"] for item in scenarios)
    assert any("на процессор и видеокарту" in item["text"] for item in scenarios)


def test_independent_expected_outputs_match_contract_on_retriever():
    # Эталоны были составлены вручную до реализации; тест фиксирует их согласованность с контрактом.
    scenarios = load_scenarios()
    catalog = load_catalog(ROOT / "data" / "catalog.json")
    for scenario in scenarios:
        profile = full_profile_from_expected(scenario)
        result = retrieve(profile, catalog)
        actual_pairs = [
            [item["cpu"]["id"], item["gpu"]["id"] if item["gpu"] is not None else None]
            for item in result["items"]
        ]
        assert result["status"] == scenario["expected_status"], scenario["id"]
        assert sorted(result["reasons"]) == sorted(scenario["expected_reasons"]), scenario["id"]
        assert actual_pairs == scenario["expected_pairs"], scenario["id"]
        for item in result["items"]:
            if item["mode"] == "igpu":
                assert item["gpu"] is None
                assert item["total_rub"] == item["cpu"]["price_rub"]
            else:
                assert item["total_rub"] == item["cpu"]["price_rub"] + item["gpu"]["price_rub"]


def test_dataset_loader_from_repository_root():
    scenarios, catalog = load_dataset(ROOT)
    assert len(scenarios) == 20
    assert len(catalog) == 56
    assert sum(1 for item in catalog if item["category"] == "motherboard") == 20
