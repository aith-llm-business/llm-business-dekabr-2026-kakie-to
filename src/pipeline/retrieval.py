"""Поиск вариантов v2: CPU/GPU/материнская плата, совместимость и бюджет."""

from __future__ import annotations

from typing import Any

from src.catalog import CatalogDataError, load_catalog, validate_catalog
from src.compatibility import CHECK_INCOMPATIBLE, CHECK_OK, check_candidate, check_explicit_consistency
from src.pricing import compute_budget_plan, derive_budget_scope, evaluate_candidate_budget, resolve_scope

from .config import MAX_RESULTS
from .profile import validate_profile
from .resolver import resolve_cpu_model, resolve_motherboard_model

IGPU_GAMING_WARNING = "igpu_gaming_not_estimated"
PARTIAL_CHECK_WARNING = "partial_compatibility_check"
AMBIGUOUS_OR_UNKNOWN = {
    "unknown_existing_motherboard",
    "unknown_cpu_model",
    "unknown_motherboard_model",
    "ambiguous_cpu_model",
    "ambiguous_motherboard_model",
    "conflicting_motherboard",
    "conflicting_memory_type",
}


def _base_result(
    status: str,
    profile: dict[str, Any],
    plan: dict[str, Any],
    selection_scope: str,
    reasons: list[str],
    warnings: list[str],
    items: list[dict[str, Any]],
    compatibility_status: str | None,
    *,
    full_system_checked: bool,
    resolved: dict[str, Any],
    incompatibility: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    top = items[0] if items else None
    budget = dict(plan)
    budget["total_rub"] = top["total_rub"] if top else None
    budget["remaining_rub"] = top["remaining_rub"] if top else None
    budget["cpu_gpu_total_rub"] = top["cpu_gpu_total_rub"] if top else None
    budget["motherboard_cost_rub"] = top["motherboard_cost_rub"] if top else None
    return {
        "schema_version": "v2",
        "status": status,
        "profile": profile,
        "selection_scope": selection_scope,
        "budget": budget,
        "limit_rub": plan["limit_rub"],
        "reserve_rub": plan["reserve_rub"],
        "reasons": reasons,
        "warnings": warnings,
        "compatibility_status": compatibility_status,
        "full_system_checked": full_system_checked,
        "resolved": resolved,
        "incompatibility": incompatibility or [],
        "items": items,
    }


def _budget_check(budget_info: dict[str, Any]) -> dict[str, Any]:
    limit_text = f"{budget_info['limit_rub']} ₽" if budget_info["limit_rub"] is not None else "не задан"
    return {
        "code": "budget",
        "status": CHECK_OK,
        "issue": None,
        "message": (
            f"Стоимость покупки {budget_info['total_rub']} ₽ укладывается в лимит {limit_text}; "
            f"остаток {budget_info['remaining_rub']} ₽."
        ),
    }


class _RetrievalStages:
    """Необязательный наблюдатель фаз поиска; ошибки наблюдателя не ломают подбор."""

    def __init__(self, observer):
        self._observer = observer
        self._active = None

    def _call(self, method: str, *args, **kwargs) -> None:
        if self._observer is None:
            return
        callback = getattr(self._observer, method, None)
        if callable(callback):
            try:
                callback(*args, **kwargs)
            except Exception:
                pass

    def start(self, name: str) -> None:
        self.finish()
        self._active = name
        self._call("stage_started", name)

    def finish(self, *, output=None, level=None, status_message=None) -> None:
        name = self._active
        self._active = None
        if name is not None:
            self._call(
                "stage_finished",
                name,
                output=output,
                level=level,
                status_message=status_message,
            )

    def fail(self, error_type: str) -> None:
        self.finish(level="ERROR", status_message=error_type)


def _done(stages: _RetrievalStages, result: dict[str, Any]) -> dict[str, Any]:
    stages.finish(
        output={
            "status": result.get("status"),
            "reasons": list(result.get("reasons") or []),
            "warnings": list(result.get("warnings") or []),
            "variants": len(result.get("items") or []),
        }
    )
    return result


def retrieve(
    profile: dict[str, Any],
    catalog: list[dict[str, Any]] | None = None,
    *,
    max_results: int = MAX_RESULTS,
    stage_observer: Any | None = None,
) -> dict[str, Any]:
    """Детерминированный подбор v2 с проверкой совместимости и бюджета."""
    stages = _RetrievalStages(stage_observer)
    try:
        stages.start("retrieve_components")
        checked = validate_profile(profile)
        items_catalog = validate_catalog(catalog) if catalog is not None else load_catalog()
        cpus = [item for item in items_catalog if item["category"] == "cpu"]
        gpus = [item for item in items_catalog if item["category"] == "gpu"]
        boards = [item for item in items_catalog if item["category"] == "motherboard"]

        reasons: set[str] = set(checked["ambiguities"])
        warnings: set[str] = set(checked["warnings"])
        resolved: dict[str, Any] = {
            "cpu_model": None,
            "motherboard_model": None,
            "existing_motherboard": None,
        }

        scenario = checked["scenario"]
        explicit_mode = checked["graphics_mode"]
        if explicit_mode is not None:
            mode = explicit_mode
        elif scenario == "office":
            mode = "igpu"
        elif scenario == "gaming":
            mode = "discrete"
        else:
            mode = None

        if checked["budget_system_rub"] is None and checked["budget_bundle_rub"] is None and checked["budget_components_rub"] is None:
            if "conflicting_budget" not in reasons:
                reasons.add("missing_budget")
        if scenario is None and mode is None:
            if not ({"conflicting_graphics_mode", "ambiguous_graphics_mode"} & reasons):
                reasons.add("missing_scenario_and_mode")
        if checked["min_vram_gb"] is not None and mode == "igpu":
            reasons.add("min_vram_without_discrete")
        if mode == "igpu" and (
            checked["gpu_brand_required"] is not None or checked["gpu_brand_preferred"] is not None
        ):
            reasons.add("gpu_brand_without_discrete")
        if scenario == "gaming" and mode == "igpu":
            warnings.add(IGPU_GAMING_WARNING)

        existing_mb_name = checked["existing_motherboard"]
        requested_mb_name = checked["motherboard_model"]
        need_new_mb = checked["need_new_motherboard"]

        if existing_mb_name is not None and need_new_mb is True:
            reasons.add("conflicting_motherboard")
        if existing_mb_name is not None and requested_mb_name is not None:
            reasons.add("conflicting_motherboard")
        if requested_mb_name is not None and need_new_mb is False:
            reasons.add("conflicting_motherboard")
        if need_new_mb is False and existing_mb_name is None and requested_mb_name is None:
            reasons.add("missing_existing_motherboard")

        has_system = checked["budget_system_rub"] is not None
        has_bundle = checked["budget_bundle_rub"] is not None
        has_components = checked["budget_components_rub"] is not None
        any_budget = has_system or has_bundle or has_components
        explicit_scope = checked["budget_scope"]
        if explicit_scope is not None and any_budget:
            if explicit_scope == "system" and not has_system:
                reasons.add("budget_scope_mismatch")
            if explicit_scope == "cpu_gpu" and not has_bundle:
                reasons.add("budget_scope_mismatch")
            if explicit_scope == "cpu_gpu_mb" and not has_components:
                reasons.add("budget_scope_mismatch")
        effective_scope = derive_budget_scope(checked)

        if effective_scope == "cpu_gpu" and (need_new_mb is True or requested_mb_name is not None):
            reasons.add("conflicting_selection_scope")

        if checked["cpu_model"] is not None:
            cpu_res = resolve_cpu_model(checked["cpu_model"], items_catalog)
            if cpu_res["status"] == "resolved":
                resolved["cpu_model"] = cpu_res["item"]["id"]
            elif cpu_res["status"] == "ambiguous":
                reasons.add("ambiguous_cpu_model")
            else:
                reasons.add("unknown_cpu_model")
        if requested_mb_name is not None:
            mb_res = resolve_motherboard_model(requested_mb_name, items_catalog)
            if mb_res["status"] == "resolved":
                resolved["motherboard_model"] = mb_res["item"]["id"]
            elif mb_res["status"] == "ambiguous":
                reasons.add("ambiguous_motherboard_model")
            else:
                reasons.add("unknown_motherboard_model")
        if existing_mb_name is not None:
            existing_res = resolve_motherboard_model(existing_mb_name, items_catalog)
            if existing_res["status"] == "resolved":
                resolved["existing_motherboard"] = existing_res["item"]["id"]
            elif existing_res["status"] == "ambiguous":
                reasons.add("ambiguous_motherboard_model")
            else:
                reasons.add("unknown_existing_motherboard")

        plan = compute_budget_plan(checked)
        cpu_item = next((item for item in cpus if item["id"] == resolved["cpu_model"]), None)
        requested_mb_item = next(
            (item for item in boards if item["id"] == resolved["motherboard_model"]), None
        )
        existing_mb_item = next(
            (item for item in boards if item["id"] == resolved["existing_motherboard"]), None
        )

        if reasons:
            compatibility_status = (
                "insufficient_data" if reasons & AMBIGUOUS_OR_UNKNOWN else None
            )
            return _done(
                stages,
                _base_result(
                    "needs_clarification",
                    checked,
                    plan,
                    resolve_scope(checked, existing_motherboard=existing_mb_item is not None),
                    sorted(reasons),
                    sorted(warnings),
                    [],
                    compatibility_status,
                    full_system_checked=existing_mb_item is not None,
                    resolved=resolved,
                ),
            )

        if plan["limit_rub"] is not None and plan["limit_rub"] <= 0:
            return _done(
                stages,
                _base_result(
                    "no_match",
                    checked,
                    plan,
                    resolve_scope(checked, existing_motherboard=existing_mb_item is not None),
                    ["budget_exhausted"],
                    sorted(warnings),
                    [],
                    None,
                    full_system_checked=existing_mb_item is not None,
                    resolved=resolved,
                    incompatibility=[
                        {
                            "code": "budget",
                            "status": CHECK_INCOMPATIBLE,
                            "issue": "budget_exhausted",
                            "message": "После применения учебного резерва лимит бюджета не положителен.",
                        }
                    ],
                ),
            )

        fixed_board_for_check = existing_mb_item or requested_mb_item
        consistency = check_explicit_consistency(
            checked,
            items_catalog,
            cpu_item=cpu_item,
            motherboard_item=fixed_board_for_check,
            mode=mode,
        )
        if consistency["status"] == "incompatible":
            return _done(
                stages,
                _base_result(
                    "no_match",
                    checked,
                    plan,
                    resolve_scope(checked, existing_motherboard=existing_mb_item is not None),
                    consistency["reasons"],
                    sorted(warnings),
                    [],
                    "incompatible",
                    full_system_checked=fixed_board_for_check is not None,
                    resolved=resolved,
                    incompatibility=consistency["checks"],
                ),
            )

        if existing_mb_item is not None:
            board_mode = "existing"
        elif requested_mb_item is not None:
            board_mode = "specific_new"
        elif need_new_mb is True or (need_new_mb is None and effective_scope in ("system", "cpu_gpu_mb")):
            board_mode = "select_new"
        else:
            board_mode = "none"

        if board_mode == "existing":
            board_candidates: list[dict[str, Any] | None] = [existing_mb_item]
        elif board_mode == "specific_new":
            board_candidates = [requested_mb_item]
        elif board_mode == "select_new":
            board_candidates = list(boards)
        else:
            board_candidates = [None]

        cpu_candidates: list[dict[str, Any]] = []
        for cpu in cpus:
            if cpu_item is not None and cpu["id"] != cpu_item["id"]:
                continue
            if checked["cpu_brand_required"] is not None and cpu["vendor"] != checked["cpu_brand_required"]:
                continue
            if checked["socket_required"] is not None and cpu["socket"] != checked["socket_required"]:
                continue
            if checked["existing_memory_type"] is not None and checked["existing_memory_type"] not in cpu["memory_types"]:
                continue
            if mode == "igpu" and not cpu.get("graphics"):
                continue
            cpu_candidates.append(cpu)

        if mode == "igpu":
            gpu_candidates: list[dict[str, Any] | None] = [None]
        else:
            gpu_candidates = []
            for gpu in gpus:
                if checked["gpu_brand_required"] is not None and gpu["vendor"] != checked["gpu_brand_required"]:
                    continue
                if checked["min_vram_gb"] is not None and gpu["memory_gb"] < checked["min_vram_gb"]:
                    continue
                gpu_candidates.append(gpu)

        selection_scope = resolve_scope(checked, existing_motherboard=(board_mode == "existing"))
        full_system_checked = board_mode != "none"

        if not cpu_candidates or not gpu_candidates:
            return _done(
                stages,
                _base_result(
                    "no_match",
                    checked,
                    plan,
                    selection_scope,
                    ["no_candidates"],
                    sorted(warnings),
                    [],
                    None,
                    full_system_checked=full_system_checked,
                    resolved=resolved,
                ),
            )

        stages.finish(
            output={
                "cpu_candidates": len(cpu_candidates),
                "gpu_candidates": len(gpu_candidates),
                "board_candidates": len(board_candidates),
                "full_system_checked": full_system_checked,
            }
        )
        stages.start("check_compatibility")

        compatible_candidates: list[tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, dict[str, Any]]] = []
        incompatible_issues: set[str] = set()
        incompatibility_checks: list[dict[str, Any]] = []
        checked_combinations = 0
        for cpu in cpu_candidates:
            for gpu in gpu_candidates:
                gpu_card = gpu if mode == "discrete" else None
                for board in board_candidates:
                    checked_combinations += 1
                    report = check_candidate(
                        checked,
                        cpu,
                        gpu_card,
                        board,
                        mode=mode,
                        existing_motherboard=(board_mode == "existing"),
                    )
                    if report["status"] == "incompatible":
                        incompatible_issues.update(report["issues"])
                        incompatibility_checks.extend(
                            check for check in report["checks"] if check["status"] == CHECK_INCOMPATIBLE
                        )
                        continue
                    compatible_candidates.append((cpu, gpu_card, board, report))

        stages.finish(
            output={
                "combinations_checked": checked_combinations,
                "compatible_candidates": len(compatible_candidates),
                "incompatible_issues": sorted(incompatible_issues),
            }
        )
        stages.start("calculate_budget")

        compatible_before_budget: list[tuple[str, dict[str, Any]]] = []
        candidates: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        for cpu, gpu_card, board, report in compatible_candidates:
            budget_info = evaluate_candidate_budget(
                plan,
                cpu_price_rub=cpu["price_rub"],
                gpu_price_rub=gpu_card["price_rub"] if gpu_card is not None else 0,
                motherboard_price_rub=board["price_rub"] if board is not None else 0,
                existing_motherboard=(board_mode == "existing"),
                motherboard_included=board is not None,
            )
            compatible_before_budget.append((report["status"], budget_info))
            if not budget_info["within_budget"]:
                continue

            report_with_budget = dict(report)
            report_with_budget["checks"] = list(report["checks"]) + [_budget_check(budget_info)]
            if board is None:
                source = None
            elif board_mode == "existing":
                source = "existing"
            elif board_mode == "specific_new":
                source = "specific_new"
            else:
                source = "selected_new"

            soft = int(checked["cpu_brand_preferred"] is not None and cpu["vendor"] == checked["cpu_brand_preferred"])
            if mode == "discrete" and gpu_card is not None:
                soft += int(
                    checked["gpu_brand_preferred"] is not None
                    and gpu_card["vendor"] == checked["gpu_brand_preferred"]
                )
            pending = 0 if report["status"] == "compatible" else 1
            game_keys: tuple[Any, ...] = ()
            if scenario == "gaming" and mode == "discrete" and gpu_card is not None:
                game_keys = (
                    -min(cpu["cpu_class"], gpu_card["gpu_class"]),
                    -gpu_card["gpu_class"],
                )
            key = (
                -soft,
                pending,
                *game_keys,
                budget_info["total_rub"],
                cpu["id"],
                gpu_card["id"] if gpu_card is not None else "",
                board["id"] if board is not None else "",
            )
            item = {
                "variant_id": None,
                "mode": "igpu" if mode == "igpu" else "discrete",
                "cpu": dict(cpu),
                "gpu": dict(gpu_card) if gpu_card is not None else None,
                "motherboard": dict(board) if board is not None else None,
                "motherboard_source": source,
                "graphics_chip": cpu["graphics"] if mode == "igpu" else gpu_card["chipset"],
                "cpu_gpu_total_rub": budget_info["cpu_gpu_total_rub"],
                "motherboard_cost_rub": budget_info["motherboard_cost_rub"],
                "total_rub": budget_info["total_rub"],
                "remaining_rub": budget_info["remaining_rub"],
                "budget": budget_info,
                "compatibility": report_with_budget,
            }
            candidates.append((key, item))

        if not candidates:
            if compatible_before_budget:
                statuses = {status for status, _info in compatible_before_budget}
                compatibility_status = "compatible" if "compatible" in statuses else "requires_check"
                return _done(
                    stages,
                    _base_result(
                        "no_match",
                        checked,
                        plan,
                        selection_scope,
                        ["over_budget"],
                        sorted(warnings),
                        [],
                        compatibility_status,
                        full_system_checked=full_system_checked,
                        resolved=resolved,
                        incompatibility=[
                            {
                                "code": "budget",
                                "status": CHECK_INCOMPATIBLE,
                                "issue": "over_budget",
                                "message": "Подходящие по совместимости варианты превышают доступный лимит бюджета.",
                            }
                        ],
                    ),
                )
            fixed_selection = cpu_item is not None or board_mode in ("existing", "specific_new")
            if fixed_selection and incompatible_issues:
                return _done(
                    stages,
                    _base_result(
                        "no_match",
                        checked,
                        plan,
                        selection_scope,
                        sorted(incompatible_issues),
                        sorted(warnings),
                        [],
                        "incompatible",
                        full_system_checked=full_system_checked,
                        resolved=resolved,
                        incompatibility=incompatibility_checks,
                    ),
                )
            return _done(
                stages,
                _base_result(
                    "no_match",
                    checked,
                    plan,
                    selection_scope,
                    ["no_candidates"],
                    sorted(warnings),
                    [],
                    None,
                    full_system_checked=full_system_checked,
                    resolved=resolved,
                    incompatibility=incompatibility_checks,
                ),
            )

        candidates.sort(key=lambda pair: pair[0])
        selected = []
        for index, (_key, item) in enumerate(candidates[:max_results], start=1):
            item["variant_id"] = f"v{index}"
            selected.append(item)

        for item in selected:
            warnings.update(item["compatibility"]["warnings"])
        if not full_system_checked:
            warnings.add(PARTIAL_CHECK_WARNING)

        top_status = selected[0]["compatibility"]["status"]
        result = _base_result(
            "ok",
            checked,
            plan,
            selection_scope,
            [],
            sorted(warnings),
            selected,
            top_status,
            full_system_checked=full_system_checked,
            resolved=resolved,
        )
        stages.finish(
            output={
                "within_budget_candidates": len(candidates),
                "variants": len(selected),
                "top_total_rub": selected[0]["total_rub"] if selected else None,
            }
        )
        return result
    except BaseException as exc:
        stages.fail(type(exc).__name__)
        raise
