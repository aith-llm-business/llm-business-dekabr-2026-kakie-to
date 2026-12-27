import copy

import pytest

from src.catalog import CatalogDataError, CPU_SUPPORT_STATUSES, load_catalog, validate_catalog


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


def by_id(catalog):
    return {item["id"]: item for item in catalog}


def test_catalog_v2_counts_fields_and_sockets(catalog):
    cpus = [item for item in catalog if item["category"] == "cpu"]
    gpus = [item for item in catalog if item["category"] == "gpu"]
    boards = [item for item in catalog if item["category"] == "motherboard"]

    assert len(catalog) == 56
    assert len(cpus) == 18
    assert len(gpus) == 18
    assert len(boards) == 20
    assert len({item["id"] for item in catalog}) == 56

    assert {cpu["socket"] for cpu in cpus} == {"AM4", "AM5", "LGA1700"}
    assert sum(1 for cpu in cpus if cpu["socket"] == "AM4") == 5
    assert sum(1 for cpu in cpus if cpu["socket"] == "AM5") == 6
    assert sum(1 for cpu in cpus if cpu["socket"] == "LGA1700") == 7
    for cpu in cpus:
        assert isinstance(cpu["family"], str) and cpu["family"].strip()
        assert cpu["memory_types"] in (["DDR4"], ["DDR5"], ["DDR4", "DDR5"])
        if cpu["socket"] == "AM4":
            assert cpu["memory_types"] == ["DDR4"]
        elif cpu["socket"] == "AM5":
            assert cpu["memory_types"] == ["DDR5"]
        else:
            assert cpu["memory_types"] == ["DDR4", "DDR5"]

    assert {board["socket"] for board in boards} == {"AM4", "AM5", "LGA1700"}
    assert sum(1 for board in boards if board["socket"] == "AM4") == 6
    assert sum(1 for board in boards if board["socket"] == "AM5") == 7
    assert sum(1 for board in boards if board["socket"] == "LGA1700") == 7
    vendors = {board["vendor"] for board in boards}
    assert {"ASRock", "ASUS", "Gigabyte", "MSI"}.issubset(vendors)
    assert len({board["price_rub"] for board in boards}) >= 10
    assert all(board["form_factor"] in ("ATX", "Micro-ATX", "Mini-ITX") for board in boards)
    assert all(board["memory_type"] in ("DDR4", "DDR5") for board in boards)

    cpu_by_id = {cpu["id"]: cpu for cpu in cpus}
    statuses = set()
    confirmed_bios_versions = []
    for board in boards:
        support = board["cpu_support"]
        assert isinstance(support, list) and support
        support_ids = {entry["cpu_id"] for entry in support}
        assert len(support_ids) == len(support)
        same_socket = {cpu["id"] for cpu in cpus if cpu["socket"] == board["socket"]}
        assert support_ids.issubset(same_socket)
        for entry in support:
            assert entry["cpu_id"] in cpu_by_id
            assert entry["status"] in CPU_SUPPORT_STATUSES
            if entry["min_bios_version"] is not None:
                # Подтверждённая версия BIOS допустима только как явно
                # документированное исключение, а не массово придуманная.
                confirmed_bios_versions.append((board["id"], entry["cpu_id"], entry["min_bios_version"]))
            assert entry["min_bios_version"] is None or (
                isinstance(entry["min_bios_version"], str) and entry["min_bios_version"].strip()
            )
            assert isinstance(entry["note"], str) and entry["note"].strip()
            statuses.add(entry["status"])
    assert statuses == {"supported", "bios_update_required"}
    assert confirmed_bios_versions == [
        ("mb_asus_prime_b650_plus", "cpu_amd_ryzen_5_8600g", "1807")
    ]

    # В каталоге должны быть платы под DDR4 и DDR5 и платы с разными чипсетами.
    assert {board["memory_type"] for board in boards} == {"DDR4", "DDR5"}
    assert {"B450", "B550", "X570", "B650", "B650E", "X670E", "H610", "B760", "Z790"}.issubset(
        {board["chipset"] for board in boards}
    )


def _board_with_change(catalog, board_id, mutate):
    data = copy.deepcopy(catalog)
    board = by_id(data)[board_id]
    mutate(board)
    return data


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b.__setitem__("price_rub", 0),
        lambda b: b.__setitem__("socket", "AM3"),
        lambda b: b.__setitem__("memory_type", "DDR3"),
        lambda b: b.__setitem__("form_factor", "E-ATX"),
        lambda b: b.__setitem__("cpu_support", []),
        lambda b: b.__setitem__("extra", "x"),
        lambda b: b["cpu_support"][0].__setitem__("status", "unknown"),
        lambda b: b["cpu_support"][0].__setitem__("min_bios_version", ""),
        lambda b: b["cpu_support"][0].__setitem__("note", ""),
        lambda b: b["cpu_support"][0].__setitem__("cpu_id", "cpu_missing"),
    ],
)
def test_validate_catalog_rejects_invalid_motherboard(catalog, mutate):
    data = _board_with_change(catalog, "mb_asrock_b650m_hdv_m2", mutate)
    with pytest.raises(CatalogDataError):
        validate_catalog(data)


def test_validate_catalog_rejects_cross_socket_or_duplicate_cpu_support(catalog):
    def wrong_cpu(board):
        board["cpu_support"][0]["cpu_id"] = "cpu_amd_ryzen_5_5600"  # AM4 на AM5-плате

    with pytest.raises(CatalogDataError):
        validate_catalog(_board_with_change(catalog, "mb_asrock_b650m_hdv_m2", wrong_cpu))

    def duplicate(board):
        board["cpu_support"].append(dict(board["cpu_support"][0]))

    with pytest.raises(CatalogDataError):
        validate_catalog(_board_with_change(catalog, "mb_asrock_b650m_hdv_m2", duplicate))


def test_validate_catalog_rejects_invalid_cpu_v2_fields(catalog):
    data = copy.deepcopy(catalog)
    cpu = by_id(data)["cpu_amd_ryzen_5_7500f"]
    cpu["memory_types"] = ["DDR4"]  # AM5 не может работать с DDR4
    with pytest.raises(CatalogDataError):
        validate_catalog(data)
    cpu["memory_types"] = []
    with pytest.raises(CatalogDataError):
        validate_catalog(data)
    cpu["memory_types"] = ["DDR5"]
    cpu["socket"] = "AM4"
    # Сокет CPU разошёлся с cpu_support плат AM5.
    with pytest.raises(CatalogDataError):
        validate_catalog(data)

    data = copy.deepcopy(catalog)
    board = by_id(data)["mb_asrock_b650m_hdv_m2"]
    board["memory_type"] = "DDR4"  # AM5-плата не может быть DDR4
    with pytest.raises(CatalogDataError):
        validate_catalog(data)
