import copy
import json

import pytest

from src.catalog import (
    CatalogDataError,
    ExtractionError,
    IGPU_GAMING_WARNING,
    MAX_RESULTS,
    RESERVE_RUB,
    build_context,
    load_catalog,
    retrieve,
    validate_profile,
)
from src.catalog.llm_client import LLMResponse


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


def profile(**kwargs):
    base = {
        "scenario": None,
        "graphics_mode": None,
        "budget_system_rub": None,
        "budget_bundle_rub": None,
        "cpu_brand_required": None,
        "cpu_brand_preferred": None,
        "gpu_brand_required": None,
        "gpu_brand_preferred": None,
        "min_vram_gb": None,
        "ambiguities": [],
        "warnings": [],
    }
    base.update(kwargs)
    return base


def pairs(result):
    return [[item["cpu"]["id"], item["gpu"]["id"] if item["gpu"] is not None else None] for item in result["items"]]


def test_catalog_structure_and_source_fields(catalog):
    cpus = [item for item in catalog if item["category"] == "cpu"]
    gpus = [item for item in catalog if item["category"] == "gpu"]
    motherboards = [item for item in catalog if item["category"] == "motherboard"]
    assert len(catalog) == 56
    assert len(cpus) == 18 and len(gpus) == 18 and len(motherboards) == 20
    assert len({item["id"] for item in catalog}) == 56
    assert any(cpu["graphics"] for cpu in cpus)
    assert any(cpu["graphics"] is None for cpu in cpus)
    assert {gpu["vendor"] for gpu in gpus} == {"AMD", "NVIDIA"}
    assert {cpu["vendor"] for cpu in cpus} == {"AMD", "Intel"}
    for gpu in gpus:
        assert gpu["board_partner"]
        assert isinstance(gpu["memory_gb"], int) and gpu["memory_gb"] > 0
        assert gpu["gpu_class"] in (1, 2, 3)
        assert gpu["price_rub"] > 0
    for cpu in cpus:
        assert isinstance(cpu["core_count"], int) and cpu["core_count"] > 0
        assert cpu["cpu_class"] in (1, 2, 3)
        assert cpu["graphics"] is None or isinstance(cpu["graphics"], str)


def test_office_default_igpu_and_reserve(catalog):
    result = retrieve(profile(scenario="office", budget_system_rub=50000), catalog)
    assert result["status"] == "ok"
    assert result["limit_rub"] == 25000
    assert result["reserve_rub"] == RESERVE_RUB == 25000
    assert result["reasons"] == []
    assert result["warnings"] == []
    assert pairs(result) == [
        ["cpu_amd_ryzen_5_5600g", None],
        ["cpu_intel_core_i3_12100", None],
        ["cpu_amd_ryzen_5_7600", None],
    ]
    for item in result["items"]:
        assert item["mode"] == "igpu"
        assert item["gpu"] is None
        assert item["cpu"]["graphics"]
        assert item["graphics_chip"] == item["cpu"]["graphics"]
        assert item["total_rub"] == item["cpu"]["price_rub"] <= result["limit_rub"]


def test_igpu_never_returns_unknown_graphics(catalog):
    result = retrieve(profile(scenario="office", budget_system_rub=500000), catalog)
    assert result["status"] == "ok"
    all_cpu_graphics = {item["id"]: item["graphics"] for item in catalog if item["category"] == "cpu"}
    for item in result["items"]:
        assert all_cpu_graphics[item["cpu"]["id"]]


def test_bundle_budget_used_fully_without_reserve_and_boundary_equal(catalog):
    result = retrieve(profile(scenario="gaming", budget_bundle_rub=63000), catalog)
    assert result["status"] == "ok"
    assert result["limit_rub"] == 63000
    assert result["reserve_rub"] == 25000
    assert pairs(result) == [
        ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_6750_xt"],
        ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_7600_xt"],
        ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_9060_xt"],
    ]
    for item in result["items"]:
        assert item["total_rub"] == 63000 == item["cpu"]["price_rub"] + item["gpu"]["price_rub"]
        assert item["total_rub"] <= result["limit_rub"]


def test_one_ruble_below_boundary_excludes_equal_pair(catalog):
    result = retrieve(profile(scenario="gaming", budget_bundle_rub=62999), catalog)
    assert result["status"] == "ok"
    assert result["limit_rub"] == 62999
    assert pairs(result) == [
        ["cpu_amd_ryzen_3_4100", "gpu_amd_rx_6750_xt"],
        ["cpu_amd_ryzen_3_4100", "gpu_amd_rx_7600_xt"],
        ["cpu_amd_ryzen_3_4100", "gpu_amd_rx_9060_xt"],
    ]
    for item in result["items"]:
        assert item["total_rub"] <= 62999
        assert not (item["cpu"]["cpu_class"] == 2 and item["gpu"]["gpu_class"] == 2)


def test_both_budgets_stricter_limit_is_used(catalog):
    result = retrieve(
        profile(scenario="gaming", budget_system_rub=70000, budget_bundle_rub=55000, cpu_brand_required="Intel"),
        catalog,
    )
    assert result["status"] == "ok"
    assert result["limit_rub"] == 45000
    assert pairs(result) == [
        ["cpu_intel_core_i3_12100", "gpu_amd_rx_6500_xt"],
        ["cpu_intel_core_i3_12100", "gpu_amd_rx_6600"],
        ["cpu_intel_core_i3_12100", "gpu_amd_rx_7600"],
    ]
    for item in result["items"]:
        assert item["total_rub"] <= 45000


def test_budget_exhausted_and_no_candidates(catalog):
    exhausted = retrieve(profile(scenario="office", budget_system_rub=25000), catalog)
    assert exhausted["status"] == "no_match"
    assert exhausted["reasons"] == ["budget_exhausted"]
    assert exhausted["items"] == []
    assert exhausted["limit_rub"] == 0
    negative = retrieve(profile(scenario="gaming", budget_system_rub=20000), catalog)
    assert negative["status"] == "no_match"
    assert negative["reasons"] == ["budget_exhausted"]
    assert negative["items"] == []
    no_candidates = retrieve(profile(scenario="gaming", budget_system_rub=30000), catalog)
    assert no_candidates["status"] == "no_match"
    assert no_candidates["reasons"] == ["no_candidates"]
    assert no_candidates["items"] == []
    assert no_candidates["limit_rub"] == 5000


def test_gaming_discrete_and_vram_equality(catalog):
    result = retrieve(profile(scenario="gaming", budget_system_rub=100000, min_vram_gb=12), catalog)
    assert result["status"] == "ok"
    assert pairs(result) == [
        ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_6750_xt"],
        ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_7600_xt"],
        ["cpu_amd_ryzen_5_7500f", "gpu_amd_rx_9060_xt"],
    ]
    for item in result["items"]:
        assert item["gpu"]["memory_gb"] >= 12
        assert item["total_rub"] == item["cpu"]["price_rub"] + item["gpu"]["price_rub"] <= 75000
    assert any(item["cpu"]["graphics"] for item in result["items"]) is False  # 7500F без iGPU


def test_vram_filter_does_not_apply_to_cpu_graphics_and_cpu_with_igpu_allowed(catalog):
    result = retrieve(
        profile(scenario="gaming", budget_system_rub=200000, gpu_brand_required="NVIDIA", min_vram_gb=16, cpu_brand_required="AMD"),
        catalog,
    )
    assert result["status"] == "ok"
    for item in result["items"]:
        assert item["cpu"]["vendor"] == "AMD"
        assert item["gpu"]["vendor"] == "NVIDIA"
        assert item["gpu"]["memory_gb"] >= 16
    # Ryzen 7 7700 имеет iGPU, но в дискретном режиме это не запрещено.
    ids = {pair[0] for pair in pairs(result)}
    assert any(catalog_item["graphics"] for catalog_item in catalog if catalog_item["id"] in ids)


def test_amd_cpu_with_nvidia_gpu_is_allowed_without_false_brand_restrictions(catalog):
    result = retrieve(
        profile(scenario="gaming", budget_system_rub=130000, cpu_brand_required="AMD", gpu_brand_required="NVIDIA", min_vram_gb=12),
        catalog,
    )
    assert result["status"] == "ok"
    assert pairs(result) == [
        ["cpu_amd_ryzen_5_7500f", "gpu_nvidia_rtx_4070_super"],
        ["cpu_amd_ryzen_5_7500f", "gpu_nvidia_rtx_5070"],
        ["cpu_amd_ryzen_5_7500f", "gpu_nvidia_rtx_5080"],
    ]


def test_soft_preferences_count_before_classes_price_and_ids(catalog):
    preferred = retrieve(
        profile(scenario="gaming", budget_bundle_rub=63000, cpu_brand_preferred="Intel"),
        catalog,
    )
    assert preferred["status"] == "ok"
    assert all(item["cpu"]["vendor"] == "Intel" for item in preferred["items"])
    assert pairs(preferred) == [
        ["cpu_intel_core_i5_12400", "gpu_amd_rx_6750_xt"],
        ["cpu_intel_core_i5_12400", "gpu_amd_rx_7600_xt"],
        ["cpu_intel_core_i5_12400", "gpu_amd_rx_9060_xt"],
    ]
    gpu_pref = retrieve(
        profile(scenario="gaming", budget_system_rub=100000, cpu_brand_required="Intel", gpu_brand_preferred="AMD"),
        catalog,
    )
    assert gpu_pref["status"] == "ok"
    assert all(item["gpu"]["vendor"] == "AMD" for item in gpu_pref["items"])
    assert pairs(gpu_pref) == [
        ["cpu_intel_core_i5_12400", "gpu_amd_rx_6750_xt"],
        ["cpu_intel_core_i5_12400", "gpu_amd_rx_7600_xt"],
        ["cpu_intel_core_i5_12400", "gpu_amd_rx_9060_xt"],
    ]


def test_gaming_class_key_beats_price(catalog):
    result = retrieve(
        profile(
            scenario="gaming",
            budget_system_rub=140000,
            cpu_brand_preferred="AMD",
            gpu_brand_required="NVIDIA",
            min_vram_gb=16,
        ),
        catalog,
    )
    assert result["status"] == "ok"
    assert pairs(result) == [
        ["cpu_amd_ryzen_7_7700", "gpu_nvidia_rtx_5080"],
        ["cpu_amd_ryzen_7_7800x3d", "gpu_nvidia_rtx_5080"],
        ["cpu_amd_ryzen_9_7900x", "gpu_nvidia_rtx_5080"],
    ]
    assert all(item["total_rub"] == 112000 for item in result["items"])


def test_office_and_igpu_skip_game_keys(catalog):
    office = retrieve(profile(scenario="office", graphics_mode="igpu", budget_system_rub=100000), catalog)
    gaming_igpu = retrieve(profile(scenario="gaming", graphics_mode="igpu", budget_system_rub=100000), catalog)
    assert pairs(office) == pairs(gaming_igpu)
    assert office["warnings"] == []
    assert gaming_igpu["warnings"] == [IGPU_GAMING_WARNING]
    assert all(item["mode"] == "igpu" and item["gpu"] is None for item in gaming_igpu["items"])


def test_explicit_graphics_mode_overrides_scenario_defaults(catalog):
    gaming_igpu = retrieve(profile(scenario="gaming", graphics_mode="igpu", budget_system_rub=100000), catalog)
    assert gaming_igpu["status"] == "ok"
    assert all(item["gpu"] is None for item in gaming_igpu["items"])
    assert IGPU_GAMING_WARNING in gaming_igpu["warnings"]
    office_discrete = retrieve(profile(scenario="office", graphics_mode="discrete", budget_bundle_rub=50000), catalog)
    assert office_discrete["status"] == "ok"
    assert all(item["mode"] == "discrete" and item["gpu"] is not None for item in office_discrete["items"])
    # Для office+discrete игровые ключи пропущены: цена и id раньше классов.
    assert pairs(office_discrete) == [
        ["cpu_amd_ryzen_3_4100", "gpu_amd_rx_6500_xt"],
        ["cpu_amd_ryzen_3_4100", "gpu_amd_rx_6600"],
        ["cpu_amd_ryzen_3_4100", "gpu_amd_rx_7600"],
    ]


def test_no_duplicates_and_max_three(catalog):
    result = retrieve(profile(scenario="gaming", budget_system_rub=500000), catalog)
    assert result["status"] == "ok"
    assert len(result["items"]) == MAX_RESULTS == 3
    assert len(pairs(result)) == len({tuple(pair) for pair in pairs(result)})


@pytest.mark.parametrize(
    ("prof", "reason"),
    [
        (profile(scenario="gaming"), "missing_budget"),
        (profile(budget_system_rub=100000), "missing_scenario_and_mode"),
        (profile(budget_system_rub=100000, ambiguities=["conflicting_graphics_mode"]), "conflicting_graphics_mode"),
        (profile(scenario="gaming", budget_system_rub=100000, ambiguities=["ambiguous_brand"]), "ambiguous_brand"),
        (profile(scenario="gaming", budget_system_rub=100000, ambiguities=["conflicting_budget"]), "conflicting_budget"),
        (
            profile(scenario="office", graphics_mode="igpu", budget_system_rub=50000, min_vram_gb=12),
            "min_vram_without_discrete",
        ),
        (
            profile(scenario="office", graphics_mode="igpu", budget_system_rub=50000, gpu_brand_required="NVIDIA"),
            "gpu_brand_without_discrete",
        ),
    ],
)
def test_needs_clarification_codes_and_empty_items(catalog, prof, reason):
    result = retrieve(prof, catalog)
    assert result["status"] == "needs_clarification"
    assert reason in result["reasons"]
    assert result["items"] == []
    assert result["reserve_rub"] == RESERVE_RUB


def test_warnings_pass_through(catalog):
    result = retrieve(
        profile(
            scenario="office",
            budget_system_rub=50000,
            warnings=["silence_not_checked", "rgb_not_checked", "fps_not_estimated", "resolution_not_checked"],
        ),
        catalog,
    )
    assert result["status"] == "ok"
    assert result["warnings"] == [
        "fps_not_estimated",
        "resolution_not_checked",
        "rgb_not_checked",
        "silence_not_checked",
    ]


def test_retrieve_requires_validated_profile_and_reports_catalog_error(tmp_path, catalog):
    invalid = profile(scenario="gaming", budget_system_rub=100000)
    invalid["extra"] = 1
    with pytest.raises(ExtractionError):
        retrieve(invalid, catalog)
    with pytest.raises(CatalogDataError):
        load_catalog(tmp_path / "missing.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(CatalogDataError):
        load_catalog(broken)
    with pytest.raises(CatalogDataError):
        retrieve(profile(scenario="office", budget_system_rub=50000), [{"id": "x"}])
    mutated = copy.deepcopy(catalog)
    mutated[0]["price_rub"] = "8000"
    with pytest.raises(CatalogDataError):
        retrieve(profile(scenario="office", budget_system_rub=50000), mutated)


class FakeClient:
    def __init__(self, content):
        self.content = content
        self.calls = 0

    def complete(self, system_prompt, user_text):
        self.calls += 1
        return LLMResponse(content=self.content, model_requested="gpt-6-luna", model_returned=None)


def test_build_context_single_mechanism(catalog):
    response_profile = profile(scenario="office", budget_system_rub=50000)
    client = FakeClient(json.dumps(response_profile))
    result = build_context("Офисный ПК до 50 000", client, catalog)
    assert client.calls == 1
    assert result["status"] == "ok"
    assert pairs(result)[0] == ["cpu_amd_ryzen_5_5600g", None]
    assert validate_profile(response_profile) == response_profile
