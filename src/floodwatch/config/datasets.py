"""Typed registry metadata for the seven source datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from floodwatch.config.paths import get_paths


@dataclass(frozen=True)
class DatasetSpec:
    id: str
    name: str
    rel_path: str
    kind: str
    license: str
    license_note: str
    source: str
    splits: tuple[str, ...]
    expected: dict[str, Any] = field(default_factory=dict)

    @property
    def path(self) -> Path:
        return get_paths().raw / self.rel_path


DATASET_SPECS: dict[str, DatasetSpec] = {
    "flooddet": DatasetSpec(
        id="flooddet",
        name="FloodDET",
        rel_path="FloodDET",
        kind="coco_detection",
        license="CC BY 4.0",
        license_note="Dataset page CC BY 4.0; re-annotation of older imagery, keep attribution + DOI.",
        source="Mendeley Data, DOI 10.17632/px48m7vwvf.2",
        splits=("train", "val", "test"),
        expected={
            "images": 10262,
            "train": 7477,
            "val": 1535,
            "test": 1250,
            "annotations": 40873,
            "categories": 45,
        },
    ),
    "alleyfloodnet": DatasetSpec(
        id="alleyfloodnet",
        name="AlleyFloodNet",
        rel_path="AlleyFloodNet",
        kind="binary_classification",
        license="None declared on Kaggle",
        license_note="Internal R&D only, no redistribution.",
        source="Kaggle seonyseony/alleyfloodnet; Electronics 2025, 14(10):2082",
        splits=("train", "test"),
        expected={"images": 1110, "train": 848, "test": 262, "val": 0},
    ),
    "sturm": DatasetSpec(
        id="sturm",
        name="STURM-FloodDepth",
        rel_path="STURM-FloodDepth",
        kind="ordinal_car_crops",
        license="CC BY 4.0",
        license_note="Zenodo record declares CC BY 4.0; upstream GitHub 404, R&D only.",
        source="Zenodo 14833532",
        splits=("train", "val", "test"),
        expected={"images": 3367, "train": 2692, "val": 335, "test": 340, "files_on_disk": 3779},
    ),
    "urbanflood": DatasetSpec(
        id="urbanflood",
        name="Urban Flood Image Dataset",
        rel_path="UrbanFloodImageDataset",
        kind="binary_segmentation",
        license="CC BY 4.0 (article CC BY-NC 4.0)",
        license_note="Repackaged third-party imagery. R&D only.",
        source="HydroShare 24866122",
        splits=("deepflood", "sazara", "webcoos"),
        expected={"pairs": 1328, "deepflood": 1040, "sazara": 253, "webcoos": 35},
    ),
    "odu_cctv": DatasetSpec(
        id="odu_cctv",
        name="ODU Urban Flood CCTV Depth 2026",
        rel_path="ODU_FloodDepth_2026",
        kind="cctv_sequence_depth",
        license="CC BY 4.0",
        license_note="HydroShare CC BY 4.0; anonymise faces/plates before redistribution.",
        source="HydroShare 9017a306f36945b18e64b5fffa41919e; Zamanizadeh et al. 2025",
        splits=("calib", "test"),
        expected={
            "frames": 239,
            "rows": 239,
            "width": 512,
            "height": 384,
            "sensor1_cm": [5.79, 20.58],
            "interval_s": 5.0,
        },
    ),
    "floodx": DatasetSpec(
        id="floodx",
        name="floodX Urban Flash Flood Experiments",
        rel_path="floodX",
        kind="cctv_experiment_video_depth",
        license="CC0 (videos); metadata as published",
        license_note="Controlled flash-flood experiments. Frame 0 often undecodable; sequential reads work.",
        source="Zenodo 830451/830511/830513/830506; Moy de Vitry et al. 2017",
        splits=("all",),
        expected={
            "clips": 5,
            "avi": 60,
            "resolution": [1280, 720],
            "fps": 26,
            "total_duration_h": 9.12,
        },
    ),
    "vfloodnet": DatasetSpec(
        id="vfloodnet",
        name="V-FloodNet WaterDataset",
        rel_path="V-FloodNet/WaterDataset",
        kind="video_water_segmentation",
        license="Research use only; all rights reserved",
        license_note="YouTube-derived water videos; internal R&D only, no redistribution.",
        source="GitHub xmlyqing00/V-FloodNet",
        splits=("train", "test"),
        expected={"train_images": 2261, "train_annotations": 2261, "test_video_scenes": 7},
    ),
}


def dataset_dict() -> dict[str, dict[str, Any]]:
    """Dictionary view compatible with registry and audit callers."""
    return {
        key: {
            "name": spec.name,
            "path": spec.path,
            "kind": spec.kind,
            "license": spec.license,
            "license_note": spec.license_note,
            "source": spec.source,
            "expected": dict(spec.expected),
            "splits": list(spec.splits),
        }
        for key, spec in DATASET_SPECS.items()
    }
