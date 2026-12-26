import copy

import pytest

from src.catalog import load_catalog
from src.compatibility import (
    CHECK_INCOMPATIBLE,
    CHECK_NOT_APPLICABLE,
    CHECK_OK,
    CHECK_REQUIRES_CHECK,
    check_candidate,
    check_explicit_consistency,
)
from src.pipeline.config import RESERVE_RUB
from src.pipeline.profile import PROFILE_FIELDS, validate_profile
from src.pipeline.retrieval import PARTIAL_CHECK_WARNING, retrieve
from src.pricing import compute_budget_plan, derive_budget_scope, evaluate_candidate_budget, resolve_scope


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


def make_profile(**kwargs):
    data = {field: None for field in PROFILE_FIELDS}
    data["ambiguities"] = []
    data["warnings"] = []
    data.update(kwargs)
    return validate_profile(data)


def cards(catalog):
    return {item["id"]: item for item in catalog}


def profile_for_checker(**kwargs):
    data = make_profile(**kwargs)
    return data


def check(catalog, cpu_id, board_id=None, gpu_id=None, *, mode="discrete", existing=False, **profile_kw):
    items = cards(catalog)
    return check_candidate(
        profile_for_checker(**profile_kw),
        items[cpu_id],
        items[gpu_id] if gpu_id else None,
        items[board_id] if board_id else None,
        mode=mode,
        existing_motherboard=existing,
    )


def test_checker_supported_cpu_and_socket_match(catalog):
    report = check(
        catalog,
        "cpu_amd_ryzen_5_7500f",
        "mb_asrock_b650m_hdv_m2",
        "gpu_amd_rx_6750_xt",
    )
    assert report["status"] == "compatible"
    assert report["full_system_checked"] is True
    assert report["issues"] == []
    assert report["pending_issues"] == []
    by_code = {item["code"]: item for item in report["checks"]}
    assert by_code["socket"]["status"] == CHECK_OK
    assert by_code["cpu_support"]["status"] == CHECK_OK
    assert by_code["bios"]["status"] == CHECK_OK
    assert by_code["memory"]["status"] == CHECK_OK


def test_socket_match_alone_is_not_full_compatibility(catalog):
    report = check(
        catalog,
        "cpu_amd_ryzen_5_5600",  # AM4, DDR4
        "mb_msi_pro_b650m_p",  # AM5, DDR5
        "gpu_amd_rx_6750_xt",
    )
    assert report["status"] == "incompatible"
    assert "socket_mismatch" in report["issues"]
    assert "memory_incompatible" in report["issues"]
    by_code = {item["code"]: item for item in report["checks"]}
    assert by_code["socket"]["status"] == CHECK_INCOMPATIBLE
    assert by_code["memory"]["status"] == CHECK_INCOMPATIBLE


def test_same_socket_but_cpu_support_unknown_is_requires_check(catalog):
    items = cards(catalog)
    cpu = items["cpu_amd_ryzen_5_7500f"]
    board = copy.deepcopy(items["mb_asrock_b650m_hdv_m2"])
    board["cpu_support"] = [entry for entry in board["cpu_support"] if entry["cpu_id"] != cpu["id"]]
    report = check_candidate(
        profile_for_checker(scenario="gaming", budget_scope="system", budget_system_rub=100000),
        cpu,
        items["gpu_amd_rx_6750_xt"],
        board,
        mode="discrete",
    )
    assert report["status"] == "requires_check"
    assert "cpu_support_unknown" in report["pending_issues"]
    assert "cpu_support_unknown" in report["warnings"]
    assert report["issues"] == []
    by_code = {item["code"]: item for item in report["checks"]}
    assert by_code["cpu_support"]["status"] == CHECK_REQUIRES_CHECK
    assert by_code["bios"]["status"] == CHECK_NOT_APPLICABLE


def test_same_socket_but_cpu_unsupported_is_incompatible(catalog):
    items = cards(catalog)
    cpu = items["cpu_amd_ryzen_5_7500f"]
    board = copy.deepcopy(items["mb_asrock_b650m_hdv_m2"])
    for entry in board["cpu_support"]:
        if entry["cpu_id"] == cpu["id"]:
            entry["status"] = "unsupported"
    report = check_candidate(
        profile_for_checker(scenario="gaming", budget_scope="system", budget_system_rub=100000),
        cpu,
        items["gpu_amd_rx_6750_xt"],
        board,
        mode="discrete",
    )
    assert report["status"] == "incompatible"
    assert "cpu_not_supported_by_motherboard" in report["issues"]


def test_bios_update_required_returns_requires_check_with_warning(catalog):
    report = check(
        catalog,
        "cpu_amd_ryzen_5_8600g",
        "mb_asrock_b650m_hdv_m2",
        "gpu_amd_rx_6750_xt",
    )
    assert report["status"] == "requires_check"
    assert "bios_version_unknown" in report["pending_issues"]
    assert "bios_version_unknown" in report["warnings"]
    by_code = {item["code"]: item for item in report["checks"]}
    assert by_code["cpu_support"]["status"] == CHECK_OK
    assert by_code["bios"]["status"] == CHECK_REQUIRES_CHECK

    existing_report = check(
        catalog,
        "cpu_amd_ryzen_5_5600",
        "mb_msi_b450_tomahawk_max",
        "gpu_amd_rx_6750_xt",
        existing=True,
    )
    assert existing_report["status"] == "requires_check"
    assert existing_report["scope"] == "existing_motherboard"
    assert "bios_version_unknown" in existing_report["pending_issues"]
    assert "bios_version_unknown" in existing_report["warnings"]


def test_confirmed_min_bios_version_is_checked_and_reported(catalog):
    items = cards(catalog)
    cpu = items["cpu_amd_ryzen_5_7500f"]
    board = copy.deepcopy(items["mb_asrock_b650m_hdv_m2"])
    for entry in board["cpu_support"]:
        if entry["cpu_id"] == cpu["id"]:
            entry["status"] = "supported"
            entry["min_bios_version"] = "1.20"
    report = check_candidate(
        profile_for_checker(scenario="gaming", budget_scope="system", budget_system_rub=100000),
        cpu,
        items["gpu_amd_rx_6750_xt"],
        board,
        mode="discrete",
    )
    assert report["status"] == "requires_check"
    assert "bios_version_required" in report["pending_issues"]
    bios_check = next(item for item in report["checks"] if item["code"] == "bios")
    assert bios_check["status"] == CHECK_REQUIRES_CHECK
    assert "1.20" in bios_check["message"]


def test_memory_ddr4_ddr5_checks(catalog):
    # AM4 CPU + B550 DDR4 + имеющаяся DDR4 — совместимо.
    report = check(
        catalog,
        "cpu_amd_ryzen_5_5600",
        "mb_gigabyte_b550m_ds3h",
        "gpu_amd_rx_6750_xt",
        existing_memory_type="DDR4",
    )
    assert report["status"] == "compatible"

    # AMD AM4 не поддерживает DDR5.
    report = check(
        catalog,
        "cpu_amd_ryzen_5_5600",
        "mb_gigabyte_b550m_ds3h",
        "gpu_amd_rx_6750_xt",
        existing_memory_type="DDR5",
    )
    assert report["status"] == "incompatible"
    assert "memory_incompatible" in report["issues"]

    # Intel 12400 поддерживает оба типа, но конкретная плата H610M-E только DDR4.
    report = check(
        catalog,
        "cpu_intel_core_i5_12400",
        "mb_msi_pro_h610m_e_ddr4",
        "gpu_amd_rx_6750_xt",
        existing_memory_type="DDR5",
    )
    assert report["status"] == "incompatible"
    assert "memory_incompatible" in report["issues"]

    report = check(
        catalog,
        "cpu_intel_core_i5_12400",
        "mb_asus_prime_b760_plus",
        "gpu_amd_rx_6750_xt",
        existing_memory_type="DDR5",
    )
    assert report["status"] == "compatible"

    # Без имеющейся памяти тип платы всё равно должен поддерживаться процессором.
    report = check(
        catalog,
        "cpu_amd_ryzen_5_7500f",
        "mb_gigabyte_b550m_ds3h",
        "gpu_amd_rx_6750_xt",
    )
    assert report["status"] == "incompatible"
    assert "socket_mismatch" in report["issues"] and "memory_incompatible" in report["issues"]


def test_igpu_mode_requires_confirmed_integrated_graphics(catalog):
    no_igpu = check(
        catalog,
        "cpu_intel_core_i5_12400f",
        "mb_msi_pro_h610m_e_ddr4",
        mode="igpu",
    )
    assert no_igpu["status"] == "incompatible"
    assert "no_igpu" in no_igpu["issues"]

    with_igpu = check(
        catalog,
        "cpu_amd_ryzen_5_5600g",
        "mb_gigabyte_b550m_ds3h",
        mode="igpu",
    )
    assert with_igpu["status"] == "compatible"
    assert with_igpu["gpu_note"]


def test_cpu_gpu_without_motherboard_is_only_partial_check(catalog):
    report = check(
        catalog,
        "cpu_amd_ryzen_5_7500f",
        None,
        "gpu_amd_rx_6750_xt",
        mode="discrete",
    )
    assert report["status"] == "compatible"
    assert report["full_system_checked"] is False
    assert report["scope"] == "cpu_gpu_only"
    assert "partial_compatibility_check" in report["warnings"]
    by_code = {item["code"]: item for item in report["checks"]}
    assert by_code["socket"]["status"] == CHECK_NOT_APPLICABLE
    assert by_code["cpu_support"]["status"] == CHECK_NOT_APPLICABLE
    assert by_code["bios"]["status"] == CHECK_NOT_APPLICABLE


def test_explicit_consistency_detects_conflicts(catalog):
    items = cards(catalog)

    def check_consistency(profile, cpu_id=None, board_id=None, mode="discrete"):
        return check_explicit_consistency(
            profile,
            catalog,
            cpu_item=items[cpu_id] if cpu_id else None,
            motherboard_item=items[board_id] if board_id else None,
            mode=mode,
        )

    conflict = check_consistency(
        make_profile(scenario="gaming", budget_scope="system", budget_system_rub=100000, socket_required="AM4", cpu_brand_required="Intel")
    )
    assert conflict["status"] == "incompatible"
    assert conflict["reasons"] == ["incompatible_requirements"]

    socket_memory = check_consistency(
        make_profile(
            scenario="gaming",
            budget_scope="system",
            budget_system_rub=100000,
            socket_required="AM5",
            existing_memory_type="DDR4",
        )
    )
    assert socket_memory["status"] == "incompatible"
    assert socket_memory["reasons"] == ["memory_incompatible"]

    cpu_memory = check_consistency(
        make_profile(
            scenario="gaming",
            budget_scope="system",
            budget_system_rub=100000,
            cpu_model="Ryzen 5 7500F",
            existing_memory_type="DDR4",
        ),
        cpu_id="cpu_amd_ryzen_5_7500f",
    )
    assert cpu_memory["reasons"] == ["memory_incompatible"]

    cpu_board = check_consistency(
        make_profile(
            scenario="gaming",
            budget_scope="system",
            budget_system_rub=100000,
            cpu_model="Ryzen 5 5600",
            motherboard_model="MSI PRO B650M-P",
        ),
        cpu_id="cpu_amd_ryzen_5_5600",
        board_id="mb_msi_pro_b650m_p",
    )
    assert cpu_board["status"] == "incompatible"
    assert set(cpu_board["reasons"]) == {"memory_incompatible", "socket_mismatch"}

    brand_mismatch = check_consistency(
        make_profile(
            scenario="gaming",
            budget_scope="system",
            budget_system_rub=100000,
            cpu_model="Ryzen 5 5600",
            cpu_brand_required="Intel",
        ),
        cpu_id="cpu_amd_ryzen_5_5600",
    )
    assert "cpu_model_brand_mismatch" in brand_mismatch["reasons"]

    no_igpu = check_consistency(
        make_profile(
            scenario="office",
            graphics_mode="igpu",
            budget_scope="system",
            budget_system_rub=50000,
            cpu_model="Core i5-12400F",
        ),
        cpu_id="cpu_intel_core_i5_12400f",
        mode="igpu",
    )
    assert no_igpu["reasons"] == ["no_igpu"]

    consistent = check_consistency(
        make_profile(
            scenario="gaming",
            budget_scope="system",
            budget_system_rub=120000,
            socket_required="AM5",
            cpu_model="Ryzen 5 7500F",
            motherboard_model="ASRock B650M-HDV/M.2",
            existing_memory_type="DDR5",
        ),
        cpu_id="cpu_amd_ryzen_5_7500f",
        board_id="mb_asrock_b650m_hdv_m2",
    )
    assert consistent["status"] is None
    assert consistent["reasons"] == []


def test_budget_plan_reserve_and_scopes():
    assert RESERVE_RUB == 15000
    system = compute_budget_plan(make_profile(budget_scope="system", budget_system_rub=100000))
    assert system["scope"] == "system"
    assert system["reserve_rub"] == 15000
    assert system["reserve_config_rub"] == 15000
    assert system["limit_rub"] == 85000
    assert system["budget_rub"] == 100000

    bundle = compute_budget_plan(make_profile(budget_scope="cpu_gpu", budget_bundle_rub=63000))
    assert bundle["scope"] == "cpu_gpu"
    assert bundle["reserve_rub"] == 0
    assert bundle["limit_rub"] == 63000

    components = compute_budget_plan(make_profile(budget_scope="cpu_gpu_mb", budget_components_rub=85000))
    assert components["scope"] == "cpu_gpu_mb"
    assert components["reserve_rub"] == 0
    assert components["limit_rub"] == 85000

    combined = compute_budget_plan(
        make_profile(budget_scope="system", budget_system_rub=70000, budget_bundle_rub=55000)
    )
    assert combined["limit_rub"] == 55000
    assert combined["bundle_limit_rub"] == 55000
    assert combined["reserve_rub"] == 15000

    assert derive_budget_scope(make_profile(budget_system_rub=50000)) == "system"
    assert derive_budget_scope(make_profile(budget_components_rub=50000)) == "cpu_gpu_mb"
    assert derive_budget_scope(make_profile(budget_bundle_rub=50000)) == "cpu_gpu"
    assert derive_budget_scope(make_profile()) is None
    assert resolve_scope(make_profile(budget_scope="system", budget_system_rub=50000), existing_motherboard=True) == "existing_motherboard"
    assert resolve_scope(make_profile(budget_scope="system", budget_system_rub=50000), existing_motherboard=False) == "system"


def test_candidate_budget_boundaries_existing_and_scope():
    system_plan = compute_budget_plan(make_profile(budget_scope="system", budget_system_rub=85000))
    assert system_plan["limit_rub"] == 70000

    exact = evaluate_candidate_budget(
        system_plan,
        cpu_price_rub=18000,
        gpu_price_rub=45000,
        motherboard_price_rub=7000,
    )
    assert exact["total_rub"] == 70000 == exact["limit_rub"]
    assert exact["remaining_rub"] == 0
    assert exact["within_budget"] is True

    over = evaluate_candidate_budget(
        system_plan,
        cpu_price_rub=18001,
        gpu_price_rub=45000,
        motherboard_price_rub=7000,
    )
    assert over["total_rub"] == 70001
    assert over["remaining_rub"] == -1
    assert over["within_budget"] is False

    existing = evaluate_candidate_budget(
        system_plan,
        cpu_price_rub=18000,
        gpu_price_rub=45000,
        motherboard_price_rub=7000,
        existing_motherboard=True,
    )
    assert existing["motherboard_cost_rub"] == 0
    assert existing["total_rub"] == 63000
    assert existing["remaining_rub"] == 7000
    assert existing["within_budget"] is True

    no_board = evaluate_candidate_budget(
        compute_budget_plan(make_profile(budget_scope="cpu_gpu", budget_bundle_rub=63000)),
        cpu_price_rub=18000,
        gpu_price_rub=45000,
        motherboard_price_rub=7000,
        motherboard_included=False,
    )
    assert no_board["motherboard_cost_rub"] == 0
    assert no_board["total_rub"] == 63000
    assert no_board["within_budget"] is True

    bundle_restriction = evaluate_candidate_budget(
        compute_budget_plan(
            make_profile(budget_scope="system", budget_system_rub=140000, budget_bundle_rub=50000)
        ),
        cpu_price_rub=18000,
        gpu_price_rub=45000,
        motherboard_price_rub=11000,
    )
    assert bundle_restriction["total_rub"] == 74000 <= bundle_restriction["limit_rub"]
    assert bundle_restriction["bundle_limit_ok"] is False
    assert bundle_restriction["within_budget"] is False


def test_retrieve_system_reserve_three_components_and_partial_check(catalog):
    office = retrieve(make_profile(scenario="office", budget_scope="system", budget_system_rub=50000), catalog)
    assert office["status"] == "ok"
    assert office["limit_rub"] == 35000
    assert office["reserve_rub"] == 15000
    assert office["selection_scope"] == "system"
    assert office["full_system_checked"] is True
    top = office["items"][0]
    assert top["cpu"]["id"] == "cpu_intel_core_i3_12100"
    assert top["gpu"] is None
    assert top["motherboard"]["id"] == "mb_msi_pro_h610m_e_ddr4"
    assert top["total_rub"] == 15000 == top["cpu"]["price_rub"] + top["motherboard"]["price_rub"]
    assert top["compatibility"]["status"] == "compatible"
    assert PARTIAL_CHECK_WARNING not in office["warnings"]

    t1 = retrieve(
        make_profile(
            scenario="gaming",
            budget_scope="system",
            budget_system_rub=120000,
            cpu_brand_preferred="AMD",
        ),
        catalog,
    )
    assert t1["status"] == "ok"
    assert t1["limit_rub"] == 105000
    assert t1["reserve_rub"] == 15000
    top = t1["items"][0]
    assert top["cpu"]["id"] == "cpu_amd_ryzen_5_7500f"
    assert top["gpu"]["id"] == "gpu_amd_rx_6750_xt"
    assert top["motherboard"]["id"] == "mb_asrock_b650m_hdv_m2"
    assert top["motherboard_source"] == "selected_new"
    assert top["total_rub"] == 74000
    assert top["cpu_gpu_total_rub"] == 63000
    assert top["motherboard_cost_rub"] == 11000
    assert top["remaining_rub"] == 31000
    assert top["compatibility"]["status"] == "compatible"
    assert PARTIAL_CHECK_WARNING not in t1["warnings"]


def test_retrieve_bundle_and_three_component_budgets_boundaries(catalog):
    bundle_exact = retrieve(
        make_profile(scenario="gaming", budget_scope="cpu_gpu", budget_bundle_rub=63000),
        catalog,
    )
    assert bundle_exact["status"] == "ok"
    assert bundle_exact["reserve_rub"] == 0
    assert bundle_exact["limit_rub"] == 63000
    assert bundle_exact["selection_scope"] == "cpu_gpu"
    assert bundle_exact["full_system_checked"] is False
    assert PARTIAL_CHECK_WARNING in bundle_exact["warnings"]
    top = bundle_exact["items"][0]
    assert top["cpu"]["id"] == "cpu_amd_ryzen_5_7500f"
    assert top["gpu"]["id"] == "gpu_amd_rx_6750_xt"
    assert top["motherboard"] is None
    assert top["motherboard_source"] is None
    assert top["total_rub"] == 63000 == top["cpu_gpu_total_rub"]
    assert all(item["total_rub"] <= 63000 and item["motherboard"] is None for item in bundle_exact["items"])

    bundle_below = retrieve(
        make_profile(scenario="gaming", budget_scope="cpu_gpu", budget_bundle_rub=62999),
        catalog,
    )
    assert bundle_below["status"] == "ok"
    assert bundle_below["limit_rub"] == 62999
    assert bundle_below["reserve_rub"] == 0
    assert bundle_below["items"][0]["cpu"]["id"] == "cpu_amd_ryzen_3_4100"
    assert bundle_below["items"][0]["total_rub"] == 53000 <= 62999

    components = retrieve(
        make_profile(
            scenario="gaming",
            budget_scope="cpu_gpu_mb",
            budget_components_rub=85000,
            need_new_motherboard=True,
        ),
        catalog,
    )
    assert components["status"] == "ok"
    assert components["reserve_rub"] == 0
    assert components["limit_rub"] == 85000
    assert components["selection_scope"] == "cpu_gpu_mb"
    assert components["full_system_checked"] is True
    top = components["items"][0]
    assert top["cpu"]["id"] == "cpu_intel_core_i5_12400"
    assert top["gpu"]["id"] == "gpu_amd_rx_6750_xt"
    assert top["motherboard"]["id"] == "mb_msi_pro_h610m_e_ddr4"
    assert top["total_rub"] == 70000
    assert top["remaining_rub"] == 15000

    components_exact = retrieve(
        make_profile(
            scenario="gaming",
            budget_scope="cpu_gpu_mb",
            budget_components_rub=70000,
            need_new_motherboard=True,
        ),
        catalog,
    )
    assert components_exact["status"] == "ok"
    assert components_exact["items"][0]["total_rub"] == 70000

    components_below = retrieve(
        make_profile(
            scenario="gaming",
            budget_scope="cpu_gpu_mb",
            budget_components_rub=69999,
            need_new_motherboard=True,
        ),
        catalog,
    )
    assert components_below["status"] == "ok"
    assert all(item["total_rub"] <= 69999 for item in components_below["items"])
    assert components_below["items"][0]["total_rub"] < 70000


def test_retrieve_reuses_existing_motherboard_and_zeroes_its_cost(catalog):
    profile = make_profile(
        scenario="gaming",
        budget_scope="system",
        budget_system_rub=100000,
        existing_motherboard="MSI B450 TOMAHAWK MAX",
        need_new_motherboard=False,
        cpu_model="Ryzen 5 5600",
    )
    result = retrieve(profile, catalog)
    assert result["status"] == "ok"
    assert result["selection_scope"] == "existing_motherboard"
    assert result["full_system_checked"] is True
    assert result["limit_rub"] == 85000
    assert result["reserve_rub"] == 15000
    assert result["resolved"]["existing_motherboard"] == "mb_msi_b450_tomahawk_max"
    top = result["items"][0]
    assert top["cpu"]["id"] == "cpu_amd_ryzen_5_5600"
    assert top["gpu"]["id"] == "gpu_amd_rx_6750_xt"
    assert top["motherboard"]["id"] == "mb_msi_b450_tomahawk_max"
    assert top["motherboard_source"] == "existing"
    assert top["motherboard_cost_rub"] == 0
    assert top["total_rub"] == 53000 == 8000 + 45000
    assert top["compatibility"]["status"] == "requires_check"
    assert "bios_version_unknown" in top["compatibility"]["pending_issues"]
    assert "bios_version_unknown" in result["warnings"]


def test_retrieve_unknown_existing_board_is_insufficient_data(catalog):
    profile = make_profile(
        scenario="gaming",
        budget_scope="system",
        budget_system_rub=100000,
        existing_motherboard="Gigabyte Z590 UD AC",
        need_new_motherboard=False,
    )
    result = retrieve(profile, catalog)
    assert result["status"] == "needs_clarification"
    assert result["reasons"] == ["unknown_existing_motherboard"]
    assert result["compatibility_status"] == "insufficient_data"
    assert result["items"] == []
    assert result["resolved"]["existing_motherboard"] is None


def test_retrieve_contradictions_and_specific_components(catalog):
    am5_ddr4 = retrieve(
        make_profile(
            scenario="gaming",
            budget_scope="system",
            budget_system_rub=100000,
            cpu_model="Ryzen 5 7500F",
            existing_memory_type="DDR4",
        ),
        catalog,
    )
    assert am5_ddr4["status"] == "no_match"
    assert am5_ddr4["reasons"] == ["memory_incompatible"]
    assert am5_ddr4["compatibility_status"] == "incompatible"
    assert am5_ddr4["items"] == []

    intel_am4 = retrieve(
        make_profile(
            scenario="gaming",
            budget_scope="system",
            budget_system_rub=100000,
            cpu_brand_required="Intel",
            socket_required="AM4",
        ),
        catalog,
    )
    assert intel_am4["status"] == "no_match"
    assert intel_am4["reasons"] == ["incompatible_requirements"]
    assert intel_am4["compatibility_status"] == "incompatible"

    specific_conflict = retrieve(
        make_profile(
            scenario="gaming",
            budget_scope="system",
            budget_system_rub=120000,
            cpu_model="Ryzen 5 5600",
            motherboard_model="MSI PRO B650M-P",
            need_new_motherboard=True,
        ),
        catalog,
    )
    assert specific_conflict["status"] == "no_match"
    assert sorted(specific_conflict["reasons"]) == ["memory_incompatible", "socket_mismatch"]
    assert specific_conflict["compatibility_status"] == "incompatible"
    assert specific_conflict["full_system_checked"] is True

    specific_bios = retrieve(
        make_profile(
            scenario="gaming",
            budget_scope="system",
            budget_system_rub=100000,
            cpu_model="Ryzen 5 8600G",
            motherboard_model="ASUS PRIME B650-PLUS",
            need_new_motherboard=True,
        ),
        catalog,
    )
    assert specific_bios["status"] == "ok"
    assert specific_bios["full_system_checked"] is True
    top = specific_bios["items"][0]
    assert top["motherboard"]["id"] == "mb_asus_prime_b650_plus"
    assert top["motherboard_source"] == "specific_new"
    assert top["total_rub"] == 18000 + 15500 + 45000
    assert top["compatibility"]["status"] == "requires_check"
    assert "bios_version_required" in specific_bios["warnings"]
    bios_checks = [c for c in top["compatibility"]["checks"] if c["code"] == "bios"]
    assert len(bios_checks) == 1
    assert "1807" in bios_checks[0]["message"]
    assert "не проверялась" in bios_checks[0]["message"]

    unknown_cpu = retrieve(
        make_profile(
            scenario="gaming",
            budget_scope="system",
            budget_system_rub=100000,
            cpu_model="Ryzen 9 9999X",
        ),
        catalog,
    )
    assert unknown_cpu["status"] == "needs_clarification"
    assert unknown_cpu["reasons"] == ["unknown_cpu_model"]
    assert unknown_cpu["compatibility_status"] == "insufficient_data"


def test_retrieve_intel_with_existing_ddr5_requires_ddr5_board(catalog):
    result = retrieve(
        make_profile(
            scenario="gaming",
            budget_scope="system",
            budget_system_rub=120000,
            cpu_brand_required="Intel",
            existing_memory_type="DDR5",
        ),
        catalog,
    )
    assert result["status"] == "ok"
    top = result["items"][0]
    assert top["motherboard"]["memory_type"] == "DDR5"
    assert top["motherboard"]["id"] == "mb_asus_prime_b760_plus"
    assert top["compatibility"]["status"] == "compatible"
    assert top["total_rub"] == 18000 + 45000 + 16000


def test_over_budget_and_exhausted_budget_v2(catalog):
    over = retrieve(
        make_profile(scenario="gaming", budget_scope="system", budget_system_rub=30000),
        catalog,
    )
    assert over["status"] == "no_match"
    assert over["reasons"] == ["over_budget"]
    assert over["limit_rub"] == 15000
    assert over["items"] == []

    exhausted = retrieve(
        make_profile(scenario="office", budget_scope="system", budget_system_rub=15000),
        catalog,
    )
    assert exhausted["status"] == "no_match"
    assert exhausted["reasons"] == ["budget_exhausted"]
    assert exhausted["limit_rub"] == 0


def test_existing_motherboard_conflicts_are_clarified(catalog):
    profile = make_profile(
        scenario="gaming",
        budget_scope="system",
        budget_system_rub=100000,
        existing_motherboard="MSI B450 TOMAHAWK MAX",
        motherboard_model="MSI PRO B650M-P",
    )
    result = retrieve(profile, catalog)
    assert result["status"] == "needs_clarification"
    assert "conflicting_motherboard" in result["reasons"]

    missing = make_profile(
        scenario="gaming",
        budget_scope="system",
        budget_system_rub=100000,
        need_new_motherboard=False,
    )
    result = retrieve(missing, catalog)
    assert result["status"] == "needs_clarification"
    assert "missing_existing_motherboard" in result["reasons"]
