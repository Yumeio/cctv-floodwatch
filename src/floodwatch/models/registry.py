"""Fail-fast model registry with SHA-256 verification and clean canonical aliases."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from floodwatch.config.paths import get_paths
from floodwatch.core.io import sha256_file

# Canonical names -> legacy manifest keys (bidirectional lookup supported).
MODEL_ALIASES: dict[str, tuple[str, ...]] = {
    "detector": ("det_a",),
    "det_a": ("detector",),
    "aux_detector": ("coco",),
    "coco": ("aux_detector",),
    "water": ("water_seg",),
    "water_seg": ("water",),
    "odu_water": ("odu_water_trt_fp16",),
    "odu_water_trt_fp16": ("odu_water",),
}


class ModelNotFoundError(FileNotFoundError):
    """Raised when the manifest or one or more required checkpoints are missing."""


@dataclass(frozen=True)
class ModelSpec:
    name: str
    file: str
    kind: str
    onnx: str | None = None
    engine: str | None = None


def load_specs(manifest: Path) -> tuple[ModelSpec, ...]:
    if not manifest.is_file():
        raise ModelNotFoundError(f"model manifest not found: {manifest}")
    entries = json.loads(manifest.read_text(encoding="utf-8"))["models"]
    return tuple(
        ModelSpec(name, m["file"], m["kind"], m.get("onnx"), m.get("engine"))
        for name, m in entries.items()
    )


class ModelRegistry:
    def __init__(
        self,
        root: str | Path | None = None,
        specs: Iterable[ModelSpec] | None = None,
        manifest: str | Path | None = None,
    ):
        self.root = Path(root) if root is not None else get_paths().models
        self._manifest = Path(manifest) if manifest is not None else None
        self._specs: dict[str, ModelSpec] | None = (
            None if specs is None else {s.name: s for s in specs}
        )
        self._hashes: dict[str, str] = {}

    @property
    def specs(self) -> dict[str, ModelSpec]:
        if self._specs is None:
            manifest_path = self._manifest if self._manifest is not None else (self.root / "manifest.json")
            self._specs = {s.name: s for s in load_specs(manifest_path)}
        return self._specs

    def resolve_key(self, name: str) -> str:
        if name in self.specs:
            return name
        for alias in MODEL_ALIASES.get(name, ()):
            if alias in self.specs:
                return alias
        raise KeyError(f"unknown model {name!r}; known: {sorted(self.specs)}")

    def spec(self, name: str) -> ModelSpec:
        return self.specs[self.resolve_key(name)]

    def has_spec(self, name: str) -> bool:
        if name in self.specs:
            return True
        return any(alias in self.specs for alias in MODEL_ALIASES.get(name, ()))

    def path(self, name: str) -> Path:
        return self.root / self.spec(name).file

    def onnx_path(self, name: str) -> Path | None:
        spec = self.spec(name)
        if spec.onnx:
            cand = self.root / spec.onnx
            return cand if cand.is_file() else None
        cand = self.path(name).with_suffix(".onnx")
        return cand if cand.is_file() else None

    def engine_path(self, name: str) -> Path | None:
        spec = self.spec(name)
        if spec.engine:
            cand = self.root / spec.engine
            return cand if cand.is_file() else None
        stem = self.path(name).with_suffix("")
        for cand in (Path(f"{stem}_fp16.engine"), stem.with_suffix(".engine")):
            if cand.is_file():
                return cand
        return None

    def exists(self, name: str) -> bool:
        try:
            return self.path(name).is_file()
        except KeyError:
            return False

    def require(self, names: Iterable[str]) -> dict[str, Path]:
        names = list(names)
        missing: list[str] = []
        resolved: dict[str, Path] = {}
        for name in names:
            if not self.has_spec(name):
                missing.append(f"  - {name}: not declared in manifest")
                continue
            path = self.path(name)
            if not path.is_file():
                missing.append(f"  - {name}: {path}")
                continue
            resolved[name] = path
        if missing:
            raise ModelNotFoundError("required checkpoint(s) not found:\n" + "\n".join(missing))
        return resolved

    def sha256(self, name: str) -> str:
        key = self.resolve_key(name)
        if key not in self._hashes:
            path = self.require([name])[name]
            self._hashes[key] = sha256_file(path)
        return self._hashes[key]

    def info(self, names: Iterable[str]) -> dict[str, dict[str, str]]:
        return {
            name: {"path": str(self.path(name)), "sha256": self.sha256(name)}
            for name in names
        }

    def load_yolo(self, name: str):
        path = self.require([name])[name]
        from ultralytics import YOLO

        return YOLO(str(path))
