"""Детерминированное сопоставление названий CPU и материнских плат с каталогом."""

from __future__ import annotations

import re
from typing import Any

_GENERIC_PREFIXES = {
    "процессор",
    "cpu",
    "материнская",
    "плата",
    "материнка",
    "mb",
    "motherboard",
}


def normalize_text(value: str) -> str:
    text = value.lower().replace("ё", "е")
    text = re.sub(r"[^0-9a-zа-я]+", " ", text)
    return " ".join(text.split())


def _strip_generic_prefixes(tokens: list[str]) -> list[str]:
    result = list(tokens)
    while result and result[0] in _GENERIC_PREFIXES:
        result.pop(0)
    return result


def _aliases_for_item(item: dict[str, Any], prefix: str) -> set[str]:
    aliases: set[str] = set()
    name_norm = normalize_text(item["name"])
    aliases.add(name_norm)
    tokens = name_norm.split()
    vendor_norm = normalize_text(item["vendor"])
    if tokens and tokens[0] == vendor_norm:
        aliases.add(" ".join(tokens[1:]))
    if item["category"] == "cpu":
        if tokens and tokens[0] == "intel" and len(tokens) > 1 and tokens[1] == "core":
            aliases.add(" ".join(tokens[2:]))
        if tokens and tokens[0] == "amd":
            aliases.add(" ".join(tokens[1:]))
            if len(tokens) > 2 and tokens[1] == "ryzen":
                aliases.add(" ".join(tokens[1:]))
    alias_id = normalize_text(item["id"])
    if alias_id.startswith(prefix):
        alias_id = alias_id[len(prefix):].strip()
    aliases.add(alias_id)
    return {alias for alias in aliases if alias}


def _resolve(model_name: str, items: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    query = normalize_text(model_name)
    query_tokens = _strip_generic_prefixes(query.split())
    key = " ".join(query_tokens)
    if not key:
        return {"status": "unknown", "item": None, "candidates": []}
    matches: list[dict[str, Any]] = []
    for item in items:
        if key in _aliases_for_item(item, prefix):
            matches.append(item)
    if len(matches) == 1:
        return {"status": "resolved", "item": matches[0], "candidates": [matches[0]["id"]]}
    if len(matches) > 1:
        return {"status": "ambiguous", "item": None, "candidates": sorted(m["id"] for m in matches)}
    return {"status": "unknown", "item": None, "candidates": []}


def resolve_cpu_model(model_name: str, catalog: list[dict[str, Any]]) -> dict[str, Any]:
    cpus = [item for item in catalog if item["category"] == "cpu"]
    return _resolve(model_name, cpus, "cpu")


def resolve_motherboard_model(model_name: str, catalog: list[dict[str, Any]]) -> dict[str, Any]:
    boards = [item for item in catalog if item["category"] == "motherboard"]
    return _resolve(model_name, boards, "mb")
