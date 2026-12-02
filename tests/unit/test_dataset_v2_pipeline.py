"""Unit tests for v2.1 dataset engineering: zero-leakage water builder, 13-class detector, RGBM 5D submergence, and D1-D6 gates."""

from __future__ import annotations

import csv
import json
import random
import tarfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from floodwatch.data.builders import detector as det_builder
from floodwatch.data.builders import submergence as sub_builder
from floodwatch.data.builders import water as water_builder
from floodwatch.data.quality_gates import (
    check_detector,
    check_submergence,
    check_water_seg,
    package_datasets_tar,
)
from floodwatch.data.waterline_aug import apply_waterline_occlusion
from floodwatch.datasets.submergence import SubmergenceDataset
from floodwatch.models.submergence import SubmergenceNet
from floodwatch.models.water_seg import water_presence_loss


def _save_rgb(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (64, 48)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def _save_mask(path: Path, val: int = 255, size: tuple[int, int] = (64, 48)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0]), dtype=np.uint8)
    if val:
        arr[size[1] // 2 :, :] = val
    Image.fromarray(arr, mode="L").save(path)


def test_water_builder_zero_leakage_vfloodnet_and_flooddet_hard_neg(tmp_path, monkeypatch):
    raw = tmp_path / "data" / "raw"
    monkeypatch.setenv("FLOODWATCH_DATA", str(tmp_path / "data"))

    # 1. UrbanFlood (Deepflood train/val + Sazara test)
    for i in range(6):
        _save_rgb(raw / "UrbanFloodImageDataset/Deepflood/image" / f"image_{i}.jpg", (10 * i, 40, 80))
        _save_mask(raw / "UrbanFloodImageDataset/Deepflood/mask" / f"mask_{i}.png", 255)
    for i in range(2):
        _save_rgb(raw / "UrbanFloodImageDataset/Sazara/image" / f"image_{i}.jpg", (20, 50 + 10 * i, 90))
        _save_mask(raw / "UrbanFloodImageDataset/Sazara/mask" / f"mask_{i}.png", 255)

    # 2. AlleyFloodNet (strictly isolate flood_test_ from train/val!)
    for i in range(4):
        _save_rgb(raw / "AlleyFloodNet/flood_train_/flooded" / f"af_tr_{i}.jpg", (15, 25 + i * 5, 35))
        _save_rgb(raw / "AlleyFloodNet/flood_train_/non_flooded" / f"an_tr_{i}.jpg", (100 + i * 5, 90, 80))
    for i in range(2):
        _save_rgb(raw / "AlleyFloodNet/flood_test_/flooded" / f"af_te_{i}.jpg", (5, 10 + i * 5, 15))
        _save_rgb(raw / "AlleyFloodNet/flood_test_/non_flooded" / f"an_te_{i}.jpg", (200 + i * 5, 190, 180))

    # 3. FloodDET with real Annotations/train.json path (Bug #2 regression test!)
    fd = raw / "FloodDET"
    _save_rgb(fd / "train/dry0.jpg", (120, 120, 120))
    _save_rgb(fd / "train/wet2.jpg", (30, 50, 70))
    (fd / "Annotations").mkdir(parents=True, exist_ok=True)
    coco_tr = {
        "images": [
            {"id": 1, "file_name": "dry0.jpg", "width": 64, "height": 48},
            {"id": 2, "file_name": "wet2.jpg", "width": 64, "height": 48},
        ],
        "categories": [
            {"id": 1, "name": "car_level_0"},
            {"id": 2, "name": "car_level_3"},
            {"id": 3, "name": "flood"},
        ],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]},
            {"id": 11, "image_id": 2, "category_id": 2, "bbox": [10, 10, 20, 20]},
            {"id": 12, "image_id": 2, "category_id": 3, "bbox": [0, 24, 64, 24]},
        ],
    }
    (fd / "Annotations/train.json").write_text(json.dumps(coco_tr), encoding="utf-8")

    # 4. V-FloodNet (flooding_pixabay -> has_presence=1; ADE20K_water -> has_presence=0)
    vf = raw / "V-FloodNet/WaterDataset/train_images"
    for i in range(4):
        _save_rgb(vf / "JPEGImages/flooding_pixabay" / f"fp_{i}.jpg", (40, 60 + i * 5, 90))
        _save_mask(vf / "Annotations/flooding_pixabay" / f"fp_{i}.png", 1)
    for i in range(3):
        _save_rgb(vf / "JPEGImages/ADE20K_water" / f"ade_{i}.jpg", (70, 80 + i * 5, 110))
        _save_mask(vf / "Annotations/ADE20K_water" / f"ade_{i}.png", 1)

    out_dir = tmp_path / "data" / "processed" / "water_seg"
    summary = water_builder.build(out_dir)
    assert summary["total"] > 0

    with open(out_dir / "manifest.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    # Assert zero AlleyFloodNet flood_test_ leakage into train/val!
    for r in rows:
        if r["split"] in ("train", "val"):
            assert "flood_test_" not in r["source_image"].replace("\\", "/")

    # Assert FloodDET L00 hard negative & flooded positive were actually collected.
    sources_train = {r["source"] for r in rows if r["split"] == "train"}
    assert "hard_negative" in sources_train
    assert "flooddet_flooded" in sources_train

    # Assert V-FloodNet has_presence split is respected.
    ade_rows = [r for r in rows if r["source"] == "vfloodnet_ADE20K_water"]
    pix_rows = [r for r in rows if r["source"] == "vfloodnet_flooding_pixabay"]
    assert ade_rows and all(int(r["has_presence"]) == 0 for r in ade_rows)
    assert all(r["split"] != "test" for r in ade_rows)
    assert pix_rows and all(int(r["has_presence"]) == 1 for r in pix_rows)

    # Gate D1 + D2 must pass cleanly on the freshly built dataset.
    gate = check_water_seg(out_dir, pos_ratio_bounds=(0.2, 0.9), min_hard_neg_share=0.1)
    assert gate["D1_zero_leakage"]["pass"] is True
    assert gate["D2_decode_and_masks"]["pass"] is True


def test_water_presence_loss_respects_has_presence_mask():
    wl = torch.zeros((2, 1, 8, 8), requires_grad=True)
    pl = torch.tensor([10.0, -10.0], requires_grad=True)
    mt = torch.zeros((2, 1, 8, 8))
    pt = torch.tensor([0.0, 0.0])  # sample 0 would incur huge presence loss if active
    loss_masked, parts = water_presence_loss(
        wl, pl, mt, pt, has_mask=torch.tensor([True, True]), has_presence=torch.tensor([False, True])
    )
    assert parts["presence_loss"] < 1e-3
    assert float(loss_masked.detach()) >= 0.0


def test_waterline_occlusion_and_detector_13class_external_merge(tmp_path, monkeypatch):
    # Waterline occlusion keeps partially visible upper box and drops fully submerged box.
    im = Image.new("RGB", (100, 100), (140, 150, 160))
    boxes = [
        (0, 0.5, 0.4, 0.2, 0.5),   # spans y=[0.15, 0.65] -> mostly above 0.60
        (1, 0.5, 0.85, 0.2, 0.2),  # spans y=[0.75, 0.95] -> completely below 0.60
    ]
    aug_im, aug_boxes = apply_waterline_occlusion(im, boxes, water_top_ratio=0.60, rng=random.Random(42))
    assert aug_im.size == (100, 100)
    assert len(aug_boxes) == 1 and aug_boxes[0][0] == 0

    # External YOLO merge with class aliases + 13-class schema.
    raw = tmp_path / "data" / "raw" / "FloodDET"
    monkeypatch.setenv("FLOODWATCH_DATA", str(tmp_path / "data"))
    for idx, sp in enumerate(("train", "val", "test")):
        _save_rgb(raw / sp / f"{sp}_0.jpg", (50 + idx * 30, 60, 70))
        (raw / "Annotations").mkdir(parents=True, exist_ok=True)
        coco = {
            "images": [{"id": 1, "file_name": f"{sp}_0.jpg", "width": 64, "height": 48}],
            "categories": [{"id": 1, "name": "person_level_2"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 5, 20, 35]}],
        }
        (raw / "Annotations" / f"{sp}.json").write_text(json.dumps(coco), encoding="utf-8")

    ext = tmp_path / "ext_visdrone"
    ext.mkdir(parents=True, exist_ok=True)
    (ext / "dataset.yaml").write_text("names:\n  0: motorbike\n  1: van\n  2: cone\n", encoding="utf-8")
    for idx, sp in enumerate(("train", "val", "test")):
        _save_rgb(ext / "images" / sp / f"v_{sp}.jpg", (90 + idx * 30, 100, 110), size=(80, 80))
        (ext / "labels" / sp).mkdir(parents=True, exist_ok=True)
        (ext / "labels" / sp / f"v_{sp}.txt").write_text("0 0.5 0.35 0.2 0.3\n1 0.3 0.35 0.25 0.3\n2 0.7 0.35 0.1 0.2\n", encoding="utf-8")

    out = tmp_path / "data" / "processed" / "detector_v21"
    res = det_builder.build(
        out,
        extended_13class=True,
        pseudo_label_missing=False,
        extra_yolo_dirs=(ext,),
        waterline_aug_prob=1.0,
    )
    assert len(res["classes"]) == 13
    assert "traffic_cone" in res["static_classes"]
    assert res["external"]["ext_visdrone"]["train"]["waterline_augmented"] == 1
    assert res["external"]["ext_visdrone"]["train"]["per_class"]["motorcycle"] >= 1
    assert res["external"]["ext_visdrone"]["train"]["per_class"]["van_pickup"] >= 1
    assert res["external"]["ext_visdrone"]["train"]["per_class"]["traffic_cone"] >= 1

    det_gate = check_detector(out, min_train_instances=1, min_eval_instances=1)
    assert det_gate["D1_zero_leakage"]["pass"] is True


def test_submergence_5d_geom_and_gates_and_tar_packager(tmp_path):
    crop_p = tmp_path / "crop.jpg"
    mask_p = tmp_path / "mask.png"
    _save_rgb(crop_p, (80, 90, 100), size=(64, 64))
    _save_mask(mask_p, 255, size=(64, 64))

    rows = [
        {
            "source": "flooddet",
            "split": "train",
            "crop_path": str(crop_p),
            "mask_path": str(mask_p),
            "group": "person",
            "f_lo": "0.55",
            "f_hi": "0.65",
            "weight": "1.0",
            "image_id": "img_tr_1",
            "aspect_ratio": "0.5",
            "rel_height": "0.4",
            "water_contact": "0.8",
            "bottom_y_norm": "0.9",
            "box_water_ratio": "0.45",
        }
    ]
    ds5 = SubmergenceDataset(rows, train=False, channels="rgbm", size=64, geom_dim=5)
    x, g, _lo, _hi, _w, _s, _i, geom = ds5[0]
    assert x.shape == (4, 64, 64)
    assert geom.shape == (5,)
    assert abs(float(geom[3]) - 0.9) < 1e-5 and abs(float(geom[4]) - 0.45) < 1e-5

    class _Stub(torch.nn.Module):
        def forward(self, inp):
            return inp.mean(dim=(-2, -1)).repeat(1, 32)[:, :128]

    net5 = SubmergenceNet(
        backbone=(_Stub(), torch.nn.Identity(), torch.nn.Identity()),
        feat_dim=128,
        in_channels=4,
        use_geom=True,
        geom_dim=5,
    )
    out = net5(x.unsqueeze(0), torch.tensor([g]), geom=geom.unsqueeze(0))
    assert out.shape == (1, 19)

    # Verify submergence gate + D6 tar packager.
    proc = tmp_path / "processed"
    sub_dir = proc / "submergence"
    sub_dir.mkdir(parents=True)
    with open(sub_dir / "manifest.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sub_builder.COLUMNS)
        w.writeheader()
        w.writerow({col: rows[0].get(col, "") for col in sub_builder.COLUMNS})
    sg = check_submergence(sub_dir, min_mask_coverage=0.95)
    assert sg["pass"] is True and sg["by_fband"]["B4"] == 1

    pkg_dir = tmp_path / "colab_packages"
    pkg = package_datasets_tar(pkg_dir, datasets=("submergence",), processed_root=proc)
    assert "submergence" in pkg["archives"]
    tar_p = pkg_dir / "submergence_v2.tar"
    assert tar_p.is_file() and (pkg_dir / "sha256sums.txt").is_file()
    with tarfile.open(tar_p, "r") as tf:
        assert "submergence/manifest.csv" in tf.getnames()
