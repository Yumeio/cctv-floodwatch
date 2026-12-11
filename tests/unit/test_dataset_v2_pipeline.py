"""Unit tests for v1 dataset engineering: zero-leakage water builder, 13-class detector, RGBM 5D submergence, and D1-D6 gates."""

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


def _save_textured_rgb(path: Path, seed: int, size: tuple[int, int] = (96, 96), flip_lr: bool = False) -> None:
    """Create a deterministic low/mid-frequency textured pattern stable across PNG/JPEG pHash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    freq_x = 0.08 + (seed % 7) * 0.03
    freq_y = 0.09 + ((seed // 3) % 5) * 0.03
    r = ((np.sin(xx * freq_x + seed) * 0.5 + 0.5) * 200 + (xx * 40) // max(w, 1)).clip(0, 255).astype(np.uint8)
    g = ((np.cos(yy * freq_y + seed * 0.7) * 0.5 + 0.5) * 200 + (yy * 40) // max(h, 1)).clip(0, 255).astype(np.uint8)
    b = ((np.sin((xx * 0.7 + yy * 1.1) * 0.07 + seed * 1.3) * 0.5 + 0.5) * 220).clip(0, 255).astype(np.uint8)
    arr = np.stack([r, g, b], axis=-1)
    if flip_lr:
        arr = arr[:, ::-1, :]
    Image.fromarray(arr, mode="RGB").save(path)


def test_submergence_dataset_sync_hflip_and_nearest_zero_pad(tmp_path, monkeypatch):
    from floodwatch.datasets.submergence import square_pad

    data_root = tmp_path / "data"
    monkeypatch.setenv("FLOODWATCH_DATA", str(data_root))

    # Wide asymmetric image: left half saturated red, right half saturated blue.
    crop_p = data_root / "processed" / "submergence" / "crops" / "train" / "asym.png"
    mask_p = data_root / "processed" / "submergence" / "masks" / "train" / "asym.png"
    crop_p.parent.mkdir(parents=True, exist_ok=True)
    mask_p.parent.mkdir(parents=True, exist_ok=True)

    rgb = np.zeros((24, 48, 3), dtype=np.uint8)
    rgb[:, :24] = (240, 20, 20)
    rgb[:, 24:] = (20, 20, 240)
    Image.fromarray(rgb, mode="RGB").save(crop_p)

    # Corner (0, 0) is intentionally foreground (255) so corner-fill would corrupt padding.
    m = np.zeros((24, 48), dtype=np.uint8)
    m[:, :24] = 255
    m_im = Image.fromarray(m, mode="L")
    m_im.save(mask_p)

    sq_m = square_pad(m_im, 32, resample=Image.Resampling.NEAREST, fill=0)
    sq_arr = np.asarray(sq_m)
    assert set(np.unique(sq_arr).tolist()).issubset({0, 255})
    assert sq_arr[:8].sum() == 0 and sq_arr[24:].sum() == 0

    rows = [
        {
            "source": "flooddet",
            "split": "train",
            "crop_path": "data/processed/submergence/crops/train/asym.png",
            "mask_path": "data/processed/submergence/masks/train/asym.png",
            "group": "car",
            "f_lo": "0.2",
            "f_hi": "0.4",
            "weight": "1.0",
            "aspect_ratio": "2.0",
            "rel_height": "0.2",
            "water_contact": "0.8",
            "bottom_y_norm": "0.9",
            "box_water_ratio": "0.5",
        }
    ]
    ds = SubmergenceDataset(rows, train=True, channels="rgbm", size=64, mask_dropout=0.0, geom_dim=5)
    saw_left = 0
    saw_right = 0
    for trial in range(32):
        random.seed(1000 + trial)
        x, *_ = ds[0]
        assert tuple(x.shape) == (4, 64, 64)
        mask_ch = x[3]
        uniq = set(mask_ch.unique().tolist())
        assert uniq.issubset({0.0, 1.0})
        # Letterbox top/bottom bands (0..15 and 48..63) must remain strictly zero.
        assert float(mask_ch[:15].sum()) == 0.0 and float(mask_ch[49:].sum()) == 0.0
        # Inside center band, compare red channel mean left vs right against mask left vs right.
        red_left = float(x[0, 20:44, 4:28].mean())
        red_right = float(x[0, 20:44, 36:60].mean())
        mask_left = float(mask_ch[20:44, 4:28].mean())
        mask_right = float(mask_ch[20:44, 36:60].mean())
        if mask_left > 0.5:
            saw_left += 1
            assert mask_right < 0.05 and red_left > red_right
        else:
            saw_right += 1
            assert mask_right > 0.5 and red_right > red_left
    assert saw_left > 0 and saw_right > 0


def test_audit_cluster_phashes_exact_and_run_dedupe_exclusions(tmp_path, monkeypatch):
    from floodwatch.data.audit import build_registry, cluster_phashes, compute_phash, run_dedupe

    def _bruteforce_clusters(hashes: list[int], thr: int) -> list[list[int]]:
        n = len(hashes)
        parent = list(range(n))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for i in range(n):
            for j in range(i + 1, n):
                if (hashes[i] ^ hashes[j]).bit_count() <= thr:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[max(ri, rj)] = min(ri, rj)
        buckets: dict[int, list[int]] = {}
        for i in range(n):
            buckets.setdefault(find(i), []).append(i)
        return sorted((sorted(v) for v in buckets.values() if len(v) > 1), key=lambda c: c[0])

    rng = np.random.default_rng(42)
    base_hashes = [int(v) for v in rng.integers(0, 2**63 - 1, size=24, dtype=np.int64)]
    base_hashes.extend(
        [
            base_hashes[0] ^ 0b1011001,
            base_hashes[5] ^ ((1 << 5) | (1 << 19) | (1 << 33) | (1 << 58)),
            base_hashes[9] ^ ((1 << 1) | (1 << 2) | (1 << 12) | (1 << 20) | (1 << 40) | (1 << 50)),
        ]
    )
    for thr in (0, 2, 4, 6, 7):
        assert cluster_phashes(base_hashes, threshold=thr) == _bruteforce_clusters(base_hashes, thr)

    # Solid-color image must yield None so degenerate fixtures never cluster together.
    assert compute_phash(Image.new("RGB", (64, 64), (123, 123, 123))) is None

    data_root = tmp_path / "data"
    raw = data_root / "raw"
    monkeypatch.setenv("FLOODWATCH_DATA", str(data_root))

    _save_textured_rgb(raw / "AlleyFloodNet/flood_test_/flooded/af_te.png", seed=7)
    _save_textured_rgb(raw / "AlleyFloodNet/flood_train_/flooded/af_tr_dup.png", seed=7)
    _save_rgb(raw / "AlleyFloodNet/flood_train_/non_flooded/flat.png", (42, 42, 42))
    _save_textured_rgb(raw / "UrbanFloodImageDataset/Deepflood/image/img_0.png", seed=19)
    # Mask path under UrbanFlood should be excluded from run_dedupe pHash clustering.
    _save_textured_rgb(raw / "UrbanFloodImageDataset/Deepflood/mask/img_0.png", seed=19)

    st_root = raw / "STURM-FloodDepth"
    _save_textured_rgb(st_root / "flooded_cars/upscaled_images/Level2/st_te.png", seed=23)
    _save_textured_rgb(st_root / "flooded_cars/upscaled_images/Level2/st_tr_dup.png", seed=23)
    (st_root / "test.txt").write_text("Level2/st_te.png\n", encoding="utf-8")
    (st_root / "train.txt").write_text("Level2/st_tr_dup.png\n", encoding="utf-8")

    build_registry(do_hash=False)
    dup = run_dedupe(threshold=6)
    assert dup["schema_version"] == "1.1"
    assert dup["degenerate_images"] >= 1
    assert "data/raw/AlleyFloodNet/flood_train_/flooded/af_tr_dup.png" in dup["exclusions"]["alleyfloodnet"]["train"]
    assert "data/raw/STURM-FloodDepth/flooded_cars/upscaled_images/Level2/st_tr_dup.png" in dup["exclusions"]["sturm"]["train"]
    phash_groups = json.loads((data_root / "phash_groups.json").read_text(encoding="utf-8"))
    assert "data/raw/UrbanFloodImageDataset/Deepflood/mask/img_0.png" not in phash_groups


def test_cross_source_phash_isolation_gates_and_synth_water(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    raw = data_root / "raw"
    monkeypatch.setenv("FLOODWATCH_DATA", str(data_root))

    # Textured fixtures (non-degenerate pHash)
    for i in range(4):
        _save_textured_rgb(raw / "UrbanFloodImageDataset/Deepflood/image" / f"df_{i}.png", seed=100 + i)
        _save_mask(raw / "UrbanFloodImageDataset/Deepflood/mask" / f"df_{i}.png", 255)
    for i in range(2):
        _save_textured_rgb(raw / "UrbanFloodImageDataset/Sazara/image" / f"sz_{i}.png", seed=200 + i)
        _save_mask(raw / "UrbanFloodImageDataset/Sazara/mask" / f"sz_{i}.png", 255)

    # Alley test hard-negative shares exact same scene with FloodDET train no-flooding (PNG vs JPG -> different SHA-256, same pHash!).
    _save_textured_rgb(raw / "AlleyFloodNet/flood_test_/non_flooded/an_te.png", seed=301)
    _save_textured_rgb(raw / "AlleyFloodNet/flood_train_/non_flooded/an_tr_0.png", seed=302)
    _save_textured_rgb(raw / "AlleyFloodNet/flood_train_/non_flooded/an_tr_1.png", seed=303)

    _save_textured_rgb(raw / "FloodDET/train/fd_leak_dup.jpg", seed=301)
    _save_textured_rgb(raw / "FloodDET/train/fd_clean_neg.jpg", seed=304)
    (raw / "FloodDET/Annotations").mkdir(parents=True, exist_ok=True)
    (raw / "FloodDET/Annotations/train.json").write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "fd_leak_dup.jpg", "width": 96, "height": 96},
                    {"id": 2, "file_name": "fd_clean_neg.jpg", "width": 96, "height": 96},
                ],
                "categories": [
                    {"id": 1, "name": "car_level_0"},
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 40, 40]},
                    {"id": 2, "image_id": 2, "category_id": 1, "bbox": [10, 10, 40, 40]},
                ],
            }
        ),
        encoding="utf-8",
    )

    # Synth/v1 scene with channel-0 ID == 1 water mask (channels 1 & 2 non-zero non-water!).
    synth_dir = data_root / "synth" / "v1"
    (synth_dir / "rgb").mkdir(parents=True)
    (synth_dir / "mask").mkdir(parents=True)
    (synth_dir / "labels").mkdir(parents=True)
    _save_textured_rgb(synth_dir / "rgb" / "00000.png", seed=401, size=(64, 48))
    s_mask = np.zeros((48, 64, 3), dtype=np.uint8)
    s_mask[:, :, 1] = 2  # vehicle/building class on other channels must NOT be read as water
    s_mask[24:, :, 0] = 1  # lower half water class (ID=1 on channel 0)
    Image.fromarray(s_mask, mode="RGB").save(synth_dir / "mask" / "00000.png")
    (synth_dir / "labels" / "00000.json").write_text(
        json.dumps(
            {
                "id": "00000",
                "split": "train",
                "image": "rgb/00000.png",
                "mask": "mask/00000.png",
                "water": {"present": True},
                "objects": [],
            }
        ),
        encoding="utf-8",
    )

    out = data_root / "processed" / "water_seg"
    water_builder.build(
        out,
        include_alley_flooded=False,
        include_vfloodnet=False,
        include_flooddet_positives=False,
        include_synth=True,
        synth_dir=synth_dir,
    )

    with open(out / "manifest.csv", encoding="utf-8", newline="") as fh:
        wrows = list(csv.DictReader(fh))
    tr_src_imgs = {Path(r["source_image"]).name for r in wrows if r["split"] == "train"}
    assert "fd_leak_dup.jpg" not in tr_src_imgs
    assert "fd_clean_neg.jpg" in tr_src_imgs

    synth_rows = [r for r in wrows if r["source"] == "synth_water"]
    assert len(synth_rows) == 1
    with Image.open(data_root.parent / synth_rows[0]["mask"]) as sm:
        sm_arr = np.asarray(sm)
    assert set(np.unique(sm_arr).tolist()) == {0, 1}
    assert sm_arr[:24].sum() == 0 and sm_arr[24:].sum() > 0

    g = check_water_seg(out, pos_ratio_bounds=(0.1, 0.9), min_hard_neg_share=0.05, check_phash=True)
    assert g["stats_in_sync"] is True
    assert g["D1_zero_leakage"]["pass"] is True
    assert g["D3_water_balance"]["train_street_rows"] == len([r for r in wrows if r["split"] == "train"])

    # Now mutate one train row image on disk to leak val image's pHash and verify gate D1 catches it.
    val_row = next(r for r in wrows if r["split"] == "val")
    tr_row = next(r for r in wrows if r["split"] == "train")
    _save_textured_rgb(data_root.parent / tr_row["image"], seed=999)
    _save_textured_rgb(data_root.parent / val_row["image"], seed=999)
    g_bad = check_water_seg(out, pos_ratio_bounds=(0.1, 0.9), min_hard_neg_share=0.05, check_phash=True)
    assert g_bad["D1_zero_leakage"]["train_val_phash_overlap"] > 0
    assert g_bad["D1_zero_leakage"]["pass"] is False


def test_detector_phash_synth_and_pseudo_label_preserve(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    raw = data_root / "raw"
    monkeypatch.setenv("FLOODWATCH_DATA", str(data_root))

    fd = raw / "FloodDET"
    (fd / "Annotations").mkdir(parents=True, exist_ok=True)
    split_specs = {
        "test": [("te.jpg", 501)],
        "val": [("va.jpg", 502)],
        "train": [("tr_dup.jpg", 501), ("tr_ok.jpg", 503)],
    }
    for sp, items in split_specs.items():
        imgs_meta = []
        anns_meta = []
        for idx, (fname, seed) in enumerate(items, start=1):
            _save_textured_rgb(fd / sp / fname, seed=seed, size=(120, 120))
            imgs_meta.append({"id": idx, "file_name": fname, "width": 120, "height": 120})
            anns_meta.append({"id": idx, "image_id": idx, "category_id": 1, "bbox": [10, 10, 50, 50]})
        (fd / "Annotations" / f"{sp}.json").write_text(
            json.dumps(
                {
                    "images": imgs_meta,
                    "categories": [{"id": 1, "name": "car_level_2"}],
                    "annotations": anns_meta,
                }
            ),
            encoding="utf-8",
        )

    # Group test/te.jpg and train/tr_dup.jpg together via phash_groups.json
    data_root.mkdir(parents=True, exist_ok=True)
    (data_root / "phash_groups.json").write_text(
        json.dumps(
            {
                "data/raw/FloodDET/test/te.jpg": 7,
                "data/raw/FloodDET/train/tr_dup.jpg": 7,
            }
        ),
        encoding="utf-8",
    )

    synth_dir = data_root / "synth" / "v1"
    (synth_dir / "rgb").mkdir(parents=True)
    (synth_dir / "labels").mkdir(parents=True)
    _save_textured_rgb(synth_dir / "rgb" / "s0.png", seed=601, size=(120, 120))
    (synth_dir / "labels" / "s0.json").write_text(
        json.dumps(
            {
                "id": "s0",
                "split": "train",
                "image": "rgb/s0.png",
                "resolution": [120, 120],
                "water": {"present": True},
                "objects": [{"cls": "car", "visible_bbox_px": [20, 30, 80, 90], "visible_pixels": 500}],
            }
        ),
        encoding="utf-8",
    )

    det_dir = data_root / "processed" / "detector"
    det_builder.build(
        det_dir,
        pseudo_label_missing=False,
        waterline_aug_prob=0.0,
        include_synth=True,
        synth_dir=synth_dir,
    )
    assert not (det_dir / "images" / "train" / "tr_dup.jpg").exists()
    assert (det_dir / "images" / "train" / "tr_ok.jpg").is_file()
    assert (det_dir / "images" / "train" / "synth_s0.png").is_file()

    gd = check_detector(det_dir, min_train_instances=1, min_eval_instances=1, check_phash=True)
    assert gd["stats_in_sync"] is True
    assert gd["D1_zero_leakage"]["pass"] is True

    # Add an ext_* image whose ground-truth label already uses a COCO pseudo-label class ID (truck = cid 6).
    truck_cid = det_builder.V2_NAMES.index("truck")
    ext_img = det_dir / "images" / "train" / "ext_truck_0.png"
    ext_lbl = det_dir / "labels" / "train" / "ext_truck_0.txt"
    _save_textured_rgb(ext_img, seed=701, size=(120, 120))
    ext_lbl.write_text(f"{truck_cid} 0.250000 0.250000 0.200000 0.200000\n", encoding="utf-8")

    monkeypatch.setattr(det_builder, "_resolve_coco_model", lambda w: object())
    monkeypatch.setattr(det_builder, "_resolve_open_vocab_model", lambda w, p: None)
    monkeypatch.setattr(
        det_builder,
        "_pseudo_label_batch",
        lambda model, batch_items, extra_map, conf=0.45, **kw: [
            [f"{truck_cid} 0.750000 0.750000 0.150000 0.150000"] for _ in batch_items
        ],
    )
    det_builder.add_coco_pseudo_labels(det_dir, splits=("train",), names=list(det_builder.V2_NAMES))
    ext_lines = ext_lbl.read_text(encoding="utf-8").splitlines()
    assert f"{truck_cid} 0.250000 0.250000 0.200000 0.200000" in ext_lines
    assert len(ext_lines) == 2


def test_submergence_sturm_geom_empty_teacher_flag_and_synth(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    raw = data_root / "raw"
    monkeypatch.setenv("FLOODWATCH_DATA", str(data_root))

    st_root = raw / "STURM-FloodDepth"
    _save_textured_rgb(st_root / "flooded_cars/upscaled_images/Level2/wide_car.jpg", seed=801, size=(100, 50))
    _save_textured_rgb(st_root / "flooded_cars/upscaled_images/Level2/tall_car.jpg", seed=802, size=(40, 80))
    _save_textured_rgb(st_root / "flooded_cars/upscaled_images/Level2/dup_car.jpg", seed=801, size=(100, 50))
    (st_root / "test.txt").write_text("Level2/wide_car.jpg\n", encoding="utf-8")
    (st_root / "val.txt").write_text("Level2/tall_car.jpg\n", encoding="utf-8")
    (st_root / "train.txt").write_text("Level2/dup_car.jpg\n", encoding="utf-8")
    data_root.mkdir(parents=True, exist_ok=True)
    (data_root / "phash_groups.json").write_text(
        json.dumps(
            {
                "data/raw/STURM-FloodDepth/flooded_cars/upscaled_images/Level2/wide_car.jpg": 3,
                "data/raw/STURM-FloodDepth/flooded_cars/upscaled_images/Level2/dup_car.jpg": 3,
            }
        ),
        encoding="utf-8",
    )

    synth_dir = data_root / "synth" / "v1"
    (synth_dir / "rgb").mkdir(parents=True)
    (synth_dir / "mask").mkdir(parents=True)
    (synth_dir / "labels").mkdir(parents=True)
    _save_textured_rgb(synth_dir / "rgb" / "00001.png", seed=850, size=(128, 96))
    sm_arr = np.zeros((96, 128, 3), dtype=np.uint8)
    sm_arr[48:, :, 0] = 1
    Image.fromarray(sm_arr, mode="RGB").save(synth_dir / "mask" / "00001.png")
    (synth_dir / "labels" / "00001.json").write_text(
        json.dumps(
            {
                "id": "00001",
                "split": "train",
                "image": "rgb/00001.png",
                "mask": "mask/00001.png",
                "water": {"present": True},
                "objects": [
                    {
                        "index": 0,
                        "cls": "car",
                        "visible_bbox_px": [20, 20, 100, 80],
                        "visible_pixels": 3000,
                        "submerged_fraction": 0.52,
                        "level": 3,
                        "depth_cm": 42.5,
                        "dims_m": [4.5, 1.8, 1.5],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Teacher predicts water on wide_car (100x50), empty water on tall_car (40x80).
    def _fake_teacher(im: Image.Image) -> dict[str, np.ndarray]:
        m = np.zeros((im.height, im.width), dtype=np.uint8)
        if im.width > im.height:
            m[im.height // 2 :, :] = 1
        return {"water_mask": m}

    monkeypatch.setattr(sub_builder, "_load_water_teacher", lambda *a, **kw: _fake_teacher)
    sub_dir = data_root / "processed" / "submergence"
    dummy_teacher = tmp_path / "dummy_teacher.pt"
    dummy_teacher.write_bytes(b"pt")
    sub_builder.build(
        sub_dir,
        sources=("sturm", "synth"),
        water_teacher_path=dummy_teacher,
        synth_dir=synth_dir,
    )

    with open(sub_dir / "manifest.csv", encoding="utf-8", newline="") as fh:
        srows = list(csv.DictReader(fh))
    st_rows = [r for r in srows if r["source"] == "sturm"]
    assert len(st_rows) == 2  # train/dup_car blocked by test/wide_car pHash
    aspects = {Path(r["crop_path"]).name: float(r["aspect_ratio"]) for r in st_rows}
    assert abs(aspects["wide_car.jpg"] - 2.0) < 1e-3
    assert abs(aspects["tall_car.jpg"] - 0.5) < 1e-3
    for r in st_rows:
        with Image.open(data_root.parent / r["crop_path"]) as cim, Image.open(data_root.parent / r["mask_path"]) as mim:
            assert cim.size == mim.size

    sy_rows = [r for r in srows if r["source"] == "synth"]
    assert len(sy_rows) == 1 and sy_rows[0]["scheme"] == "synthetic_exact"
    assert abs(float(sy_rows[0]["f_exact"]) - 0.52) < 1e-4
    assert sy_rows[0]["depth_cm"] == "42.5"

    gs = check_submergence(sub_dir, min_mask_coverage=0.95, check_phash=True)
    assert gs["pass"] is True
    assert gs["D5_submergence_rgbm_and_b4"]["sturm_empty_teacher_masks"] == 1
    assert gs["D5_submergence_rgbm_and_b4"]["sturm_distinct_geom_tuples"] == 2

    sub_filtered = data_root / "processed" / "submergence_filtered"
    sub_builder.build(
        sub_filtered,
        sources=("sturm",),
        water_teacher_path=dummy_teacher,
        drop_empty_sturm_masks=True,
    )
    with open(sub_filtered / "manifest.csv", encoding="utf-8", newline="") as fh:
        frows = list(csv.DictReader(fh))
    assert len(frows) == 1 and Path(frows[0]["crop_path"]).name == "wide_car.jpg"
