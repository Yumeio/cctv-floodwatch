"""Source manifests, duplicate exclusions, and pHash groups."""

from __future__ import annotations

import json
from typing import Any

from floodwatch.config.paths import get_paths
from floodwatch.core.io import read_jsonl


def load_manifest(dataset_id: str) -> list[dict[str, Any]]:
    return read_jsonl(get_paths().manifests / f"{dataset_id}.jsonl")


def load_duplicates() -> dict[str, Any]:
    path = get_paths().data / "duplicates.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_exclusions(dataset_id: str) -> dict[str, Any]:
    return load_duplicates().get("exclusions", {}).get(dataset_id, {})


def load_phash_groups() -> dict[str, int]:
    path = get_paths().data / "phash_groups.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
