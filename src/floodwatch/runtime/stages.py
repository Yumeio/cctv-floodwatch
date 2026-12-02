"""Model stages for ``FloodAnalyzer``: unified scene runner, detector merger, and v1/v2 submergence head."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from floodwatch.calibration import scene as scene_cal_mod
from floodwatch.calibration import static_ref
from floodwatch.config.paths import Paths, get_paths, resolve_asset
from floodwatch.core.io import sha256_file
from floodwatch.domain.tables import GROUPS
from floodwatch.models.registry import ModelNotFoundError, ModelRegistry
from floodwatch.models.submergence import SubmergenceNet
from floodwatch.models.trt_segmenter import TrtOnnxSegmenter
from floodwatch.models.ultralytics import class_index
from floodwatch.runtime.evidence import dedupe_detections, suppress_contained_vehicles


def resolve_device(name: str | None):
    import torch

    if name:
        return torch.device(name if name not in ("0", "1") else f"cuda:{name}")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class YoloWaterSegmenter:
    """Wraps FloodWatch's general YOLO semantic segmenter (``water.pt``) as a ``Segmenter``."""

    def __init__(self, registry: ModelRegistry, device: Any, model_key: str = "water"):
        self.device = device
        self.model = registry.load_yolo(model_key)
        self.backend = "yolo_sem"

    def predict(self, image: Image.Image) -> dict[str, Any]:
        res = self.model.predict(image, imgsz=640, device=self.device, verbose=False)[0]
        sm = getattr(res, "semantic_mask", None)
        if sm is None:
            return {"mask": None, "fraction": None, "backend": self.backend}
        arr = sm.data.cpu().numpy() if hasattr(sm.data, "cpu") else np.asarray(sm.data)
        arr = arr.argmax(0) if arr.ndim == 3 else arr
        mask = (arr == 1).astype(np.uint8)
        return {"mask": mask, "fraction": float(mask.mean()), "backend": self.backend}


class MultiTaskWaterPresenceStage:
    """Runs v2 SegFormer-B2 multi-task checkpoint (``water_logits`` + ``presence_logit``)."""

    def __init__(self, ckpt: Path, device: Any, input_size: tuple[int, int] = (512, 512)):
        import torch
        from torchvision import transforms

        from floodwatch.models.water_seg import WaterPresenceNet

        ck = torch.load(ckpt, map_location=device, weights_only=False)
        cfg = ck.get("config", {})
        self.net = WaterPresenceNet(
            pretrained_id=cfg.get("pretrained_id", "nvidia/mit-b2"),
            pretrained=False,
            segformer_config=cfg.get("segformer_config"),
        ).to(device).eval()
        self.net.load_state_dict(ck["model"], strict=True)
        self.device = device
        self.torch = torch
        self.input_size = tuple(cfg.get("input_size", input_size))
        self.tf = transforms.Compose(
            [
                transforms.Resize((self.input_size[1], self.input_size[0])),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        self.water_model = cfg.get("model_name", "segformer_b2_multitask")

    def __call__(self, image: Image.Image) -> dict[str, Any]:
        import cv2

        rgb = image.convert("RGB")
        x = self.tf(rgb).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            water_logits, pres_logit = self.net(x)
            prob = self.torch.sigmoid(water_logits[0, 0]).cpu().numpy()
            presence = float(self.torch.sigmoid(pres_logit[0]).item())
        small = (prob >= 0.5).astype(np.uint8)
        mask = cv2.resize(small, (rgb.width, rgb.height), interpolation=cv2.INTER_NEAREST)
        return {
            "presence": presence,
            "water_fraction": float(mask.mean()),
            "water_mask": mask,
            "water_backend": "pytorch_segformer",
            "water_model": self.water_model,
        }


class SceneRunner:
    """Unified scene stage pairing ``presence.pt`` with any ``Segmenter`` (YOLO or TRT/ONNX)."""

    def __init__(
        self,
        registry: ModelRegistry,
        device: Any,
        segmenter: Any,
        *,
        presence_key: str = "presence",
        water_model: str = "water.pt",
    ):
        self.device = device
        self.presence = registry.load_yolo(presence_key)
        self._flooded_idx = class_index(self.presence.names, "flooded")
        self.segmenter = segmenter
        self.water_model = water_model

    def __call__(self, image: Image.Image) -> dict[str, Any]:
        r = self.presence.predict(image, imgsz=384, device=self.device, verbose=False)[0]
        probs = r.probs.data.cpu().numpy()
        presence = float(probs[self._flooded_idx]) if self._flooded_idx is not None else float(probs.max())
        water = self.segmenter.predict(image)
        return {
            "presence": presence,
            "water_fraction": water.get("fraction"),
            "water_mask": water.get("mask"),
            "water_backend": water.get("backend"),
            "water_model": self.water_model,
        }


class ObjectDetector:
    """Primary object detector plus optional auxiliary detector with clean NMS & containment filter."""

    def __init__(self, registry: ModelRegistry, device: Any, cfg: dict[str, Any]):
        self.device = device
        self.dcfg = cfg["detector"]
        self.ecfg = cfg.get("evidence") or {}
        self.primary = registry.load_yolo("detector")
        self.primary_classes = list(
            self.dcfg.get("detector_classes") or self.dcfg.get("det_a_classes") or []
        )
        # If primary detector already covers all 6 classes (v2 unified detector), skip aux_detector.
        names = set(
            self.primary.names.values()
            if isinstance(self.primary.names, dict)
            else list(self.primary.names)
        )
        aux_classes = list(self.dcfg.get("aux_classes") or self.dcfg.get("coco_classes") or [])
        covered_aux = [c for c in aux_classes if c in names]
        missing_aux = [c for c in aux_classes if c not in names]
        self.primary_classes = list(dict.fromkeys(self.primary_classes + covered_aux))
        use_aux = bool(self.dcfg.get("use_aux_detector", True)) and bool(missing_aux)
        self.aux = registry.load_yolo("aux_detector") if use_aux else None
        self.aux_classes = missing_aux if self.aux is not None else []
        self.all_classes = list(dict.fromkeys(self.primary_classes + self.aux_classes))

    def __call__(self, image: Image.Image) -> list[dict[str, Any]]:
        conf = float(self.dcfg["conf"])
        imgsz = int(self.dcfg.get("imgsz", 640))
        primary_keep = self.primary_classes if self.aux is not None else self.all_classes
        dets = self._predict_boxes_imgsz(self.primary, image, self.device, conf, imgsz, primary_keep, "detector")
        if self.aux is not None:
            dets.extend(self._predict_boxes_imgsz(self.aux, image, self.device, conf, imgsz, self.aux_classes, "aux_detector"))
        dets = dedupe_detections(dets, iou_thr=float(self.ecfg.get("dedupe_iou", 0.55)))
        dets = suppress_contained_vehicles(
            dets,
            containment_ratio=float(self.ecfg.get("vehicle_containment_ratio", 0.70)),
            cross_class_iou=float(self.ecfg.get("vehicle_cross_class_iou", 0.60)),
        )
        return dets

    @staticmethod
    def _predict_boxes_imgsz(
        model: Any,
        image: Image.Image,
        device: Any,
        conf: float,
        imgsz: int,
        keep: Sequence[str],
        source: str,
    ) -> list[dict[str, Any]]:
        if not keep:
            return []
        res = model.predict(image, imgsz=imgsz, device=device, verbose=False, conf=conf)[0]
        out: list[dict[str, Any]] = []
        keep_set = set(keep)
        for cls_id, score, box in zip(
            res.boxes.cls.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            res.boxes.xyxy.cpu().numpy(),
        ):
            name = res.names[int(cls_id)]
            if name in keep_set:
                out.append({"cls": name, "conf": float(score), "box": [float(v) for v in box], "source": source})
        return out


class HeadRunner:
    """Runs v1 (RGB) or v2 (RGBM + geometry, ConvNeXt/YOLO) ``SubmergenceNet`` checkpoints."""

    def __init__(self, ckpt: Path, device: Any, batch: int = 32):
        import torch
        from torchvision import transforms

        from floodwatch.datasets.submergence import eval_tf

        ckpt = Path(ckpt)
        if not ckpt.is_file():
            raise ModelNotFoundError(f"submergence head not found: {ckpt}")
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        cfg = ck.get("config", {})
        in_channels = int(cfg.get("in_channels", 3))
        if in_channels not in (3, 4):
            raise ModelNotFoundError(f"{ckpt}: unsupported in_channels={in_channels}")
        use_geom = bool(cfg.get("use_geom", False))
        geom_dim = int(cfg.get("geom_dim", 3))
        backbone_name = str(cfg.get("backbone_name", "yolo_cls"))
        self.net = SubmergenceNet(
            in_channels=in_channels,
            use_geom=use_geom,
            geom_dim=geom_dim,
            backbone_name=backbone_name,
            pretrained_backbone=False,
        ).to(device).eval()
        self.net.load_state_dict(ck["model"], strict=True)
        self.device = device
        self.batch = batch
        self.torch = torch
        self.ckpt = ckpt
        self.config = cfg
        self.in_channels = in_channels
        self.use_geom = use_geom
        self.geom_dim = geom_dim
        use_center_crop = (backbone_name == "yolo_cls") and not bool(cfg.get("eval_resize", False))
        self.tf = eval_tf(size=224, center_crop=use_center_crop)
        self.mask_tf = transforms.Resize((224, 224), interpolation=Image.Resampling.NEAREST)

    def _prepare_tensor(self, crop: Image.Image, mask_crop: np.ndarray | None) -> Any:
        rgb_t = self.tf(crop.convert("RGB"))
        if self.in_channels == 3:
            return rgb_t
        if mask_crop is None:
            m_t = self.torch.zeros((1, rgb_t.shape[1], rgb_t.shape[2]), dtype=rgb_t.dtype)
        else:
            m_img = ImageOps.fit(
                Image.fromarray((np.asarray(mask_crop) > 0).astype(np.uint8) * 255),
                (rgb_t.shape[2], rgb_t.shape[1]),
                method=Image.Resampling.NEAREST,
            )
            m_arr = (np.asarray(m_img, dtype=np.float32) / 255.0)[None, ...]
            m_t = self.torch.from_numpy(m_arr)
        return self.torch.cat([rgb_t, m_t], dim=0)

    def __call__(
        self,
        crops: Sequence[Image.Image],
        groups: Sequence[str],
        *,
        water_crops: Sequence[np.ndarray | None] | None = None,
        geom_features: Sequence[Sequence[float]] | None = None,
    ) -> np.ndarray:
        if not crops:
            return np.zeros((0, self.net.num_bins), dtype=np.float32)
        torch = self.torch
        w_crops = water_crops if water_crops is not None else [None] * len(crops)
        out: list[np.ndarray] = []
        for i in range(0, len(crops), self.batch):
            x = torch.stack([self._prepare_tensor(c, m) for c, m in zip(crops[i : i + self.batch], w_crops[i : i + self.batch])]).to(
                self.device
            )
            g = torch.tensor([GROUPS.index(v) for v in groups[i : i + self.batch]], device=self.device)
            geom = None
            if self.use_geom and geom_features is not None:
                batch_geom = [list(gf[: self.geom_dim]) + [0.0] * max(0, self.geom_dim - len(gf)) for gf in geom_features[i : i + self.batch]]
                geom = torch.tensor(batch_geom, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                logits = self.net(x, g, geom=geom)
                out.append(torch.softmax(logits.float(), 1).cpu().numpy())
        return np.concatenate(out, 0)


@dataclass
class LoadedStages:
    scene: Any
    detector: Any
    head: Any
    versions: dict[str, Any]
    scene_calibration: dict[str, Any] | None = None
    references: dict[str, Any] | None = None
    threshold_map: dict[str, Any] | None = None
    prefer_scene: bool = False


def _file_info(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": sha256_file(path)}


def _resolve_optional_file(value: str | Path | None, registry: ModelRegistry, manifest_key: str, paths: Paths) -> Path | None:
    if value:
        resolved = resolve_asset(value, paths)
        return resolved if resolved.is_file() else None
    if registry.exists(manifest_key):
        return registry.path(manifest_key)
    return None


class _PresenceWithSegmenterStage:
    """Pair a presence-producing stage (e.g. v2 SegFormer) with a site-specific segmenter (e.g. ODU)."""

    def __init__(self, presence_stage: Any, segmenter: Any, *, water_model: str):
        self.presence_stage = presence_stage
        self.segmenter = segmenter
        self.water_model = water_model

    def __call__(self, image: Image.Image) -> dict[str, Any]:
        sc = self.presence_stage(image)
        water = self.segmenter.predict(image)
        return {
            "presence": sc.get("presence"),
            "water_fraction": water.get("fraction"),
            "water_mask": water.get("mask"),
            "water_backend": water.get("backend"),
            "water_model": self.water_model,
        }


def _load_water_presence_stage(reg: ModelRegistry, dev: Any, *, use_trt: bool, use_onnx: bool) -> tuple[Any, dict[str, Any]]:
    from floodwatch.runtime.onnx_stages import OnnxWaterPresenceStage

    wp_sess, wp_eng = (_resolve_trt_session(reg, "water_presence", dev) if use_trt else (None, None))
    wp_onnx = reg.onnx_path("water_presence") if use_onnx else None
    if wp_sess is not None and wp_eng is not None:
        stage: Any = OnnxWaterPresenceStage(wp_eng, dev, session=wp_sess, backend_label="tensorrt_fp16")
        return stage, {**_file_info(wp_eng), "backend": stage.water_backend}
    if wp_onnx is not None:
        stage = OnnxWaterPresenceStage(wp_onnx, dev)
        return stage, {**_file_info(wp_onnx), "backend": stage.water_backend}
    ckpt = reg.require(["water_presence"])["water_presence"]
    stage = MultiTaskWaterPresenceStage(ckpt, dev)
    return stage, {**_file_info(ckpt), "backend": f"pytorch:{dev.type}"}


def _resolve_trt_session(reg: ModelRegistry, name: str, dev: Any):
    from floodwatch.models.trt_segmenter import is_cpu_device
    from floodwatch.runtime.trt_stages import TrtEngineSession, build_trt_engine

    if is_cpu_device(dev):
        raise ValueError("TensorRT runtime requires a CUDA device")
    eng = reg.engine_path(name)
    onnx_p = reg.onnx_path(name)
    if eng is None:
        if onnx_p is None:
            return None, None
        eng = onnx_p.with_name(f"{onnx_p.stem}_fp16.engine")
        build_trt_engine(onnx_p, eng, fp16=True, device=dev)
    return TrtEngineSession(eng, dev, onnx_path=onnx_p), eng


def build_registry(
    models_dir: str | Path | None = None,
    *,
    hybrid: bool = False,
    paths: Paths | None = None,
) -> ModelRegistry:
    """Resolve default, external, or hybrid (v1 scene/detector + v2 submergence) ModelRegistry."""
    p = paths or get_paths()
    root = Path(models_dir).resolve() if models_dir is not None else p.models
    if hybrid:
        manifest = root / "manifest_hybrid.json"
        if not manifest.is_file() and (p.models / "manifest_hybrid.json").is_file():
            root = p.models
            manifest = p.models / "manifest_hybrid.json"
        return ModelRegistry(root=root, manifest=manifest)
    return ModelRegistry(root=root)


def resolve_scene_backend(
    registry: ModelRegistry,
    scene_config: dict[str, Any] | None = None,
) -> str:
    """Resolve scene backend from ``scene_config``, auto-selecting v2 ``segformer_multitask`` when present."""
    explicit = (scene_config or {}).get("backend") or (scene_config or {}).get("segmenter")
    if explicit:
        return str(explicit)
    if registry.exists("water_presence") or (
        registry.has_spec("water_presence") and not (registry.exists("presence") and registry.exists("water"))
    ):
        return "segformer_multitask"
    return "yolo"


def load_stages(
    *,
    head: str | Path | None = None,
    device: str | None = None,
    cfg: dict[str, Any],
    registry: ModelRegistry | None = None,
    scene_config: dict[str, Any] | None = None,
    paths: Paths | None = None,
    runtime_backend: str = "pytorch",
    hybrid: bool = False,
) -> LoadedStages:
    """Unified stage loader supporting YOLO v1, multi-task SegFormer v2, Hybrid, ONNX, TRT FP16, and external ODU."""
    if runtime_backend not in ("pytorch", "onnx", "trt"):
        raise ValueError(f"runtime_backend must be 'pytorch', 'onnx', or 'trt', got {runtime_backend!r}")
    p = paths or get_paths()
    reg = registry or build_registry(hybrid=hybrid, paths=p)
    dev = resolve_device(device)
    use_onnx = runtime_backend == "onnx"
    use_trt = runtime_backend == "trt"

    if use_onnx or use_trt:
        from floodwatch.runtime.onnx_stages import (
            OnnxObjectDetector,
            OnnxSubmergenceHead,
        )

    sub_sess, sub_eng = (_resolve_trt_session(reg, "submergence", dev) if (use_trt and head is None and reg.has_spec("submergence")) else (None, None))
    sub_onnx = reg.onnx_path("submergence") if (use_onnx and head is None and reg.has_spec("submergence")) else None
    if sub_sess is not None and sub_eng is not None:
        runner: Any = OnnxSubmergenceHead(sub_eng, dev, session=sub_sess, backend_label="tensorrt_fp16")
        sub_info = {
            "path": str(sub_eng),
            "sha256": sha256_file(sub_eng),
            "channels": "rgbm" if runner.in_channels == 4 else "rgb",
            "backbone": "tensorrt",
            "backend": runner.backend,
        }
    elif sub_onnx is not None:
        runner = OnnxSubmergenceHead(sub_onnx, dev)
        sub_info = {
            "path": str(sub_onnx),
            "sha256": sha256_file(sub_onnx),
            "channels": "rgbm" if runner.in_channels == 4 else "rgb",
            "backbone": "onnx",
            "backend": runner.backend,
        }
    else:
        head_path = resolve_asset(head, p) if head is not None else reg.require(["submergence"])["submergence"]
        runner = HeadRunner(head_path, dev)
        sub_info = {
            "path": str(runner.ckpt),
            "sha256": sha256_file(runner.ckpt),
            "train_sources": runner.config.get("train"),
            "channels": "rgbm" if runner.in_channels == 4 else "rgb",
            "backbone": runner.config.get("backbone_name", "yolo_cls"),
            "backend": f"pytorch:{dev.type}",
        }

    reg.require(["detector"])
    det_sess, det_eng = (_resolve_trt_session(reg, "detector", dev) if use_trt else (None, None))
    det_onnx = reg.onnx_path("detector") if use_onnx else None
    if det_sess is not None and det_eng is not None:
        detector: Any = OnnxObjectDetector(det_eng, dev, cfg, session=det_sess, backend_label="tensorrt_fp16")
        det_info = {
            "path": str(det_eng),
            "sha256": sha256_file(det_eng),
            "backend": detector.backend,
        }
    elif det_onnx is not None:
        detector = OnnxObjectDetector(det_onnx, dev, cfg)
        det_info = {
            "path": str(det_onnx),
            "sha256": sha256_file(det_onnx),
            "backend": detector.backend,
        }
    else:
        detector = ObjectDetector(reg, dev, cfg)
        det_info = {**reg.info(["detector"])["detector"], "backend": f"pytorch:{dev.type}"}

    backend_kind = resolve_scene_backend(reg, scene_config)
    versions: dict[str, Any] = {
        "runtime_backend": runtime_backend,
        "detector": det_info,
        "submergence_head": sub_info,
        "fusion_config_version": cfg.get("version"),
    }
    if detector.aux is not None:
        versions["aux_detector"] = reg.info(["aux_detector"])["aux_detector"]

    if backend_kind in ("trt_onnx", "odu_trt"):
        engine_path = _resolve_optional_file(scene_config.get("engine") if scene_config else None, reg, "odu_water", p)
        onnx_path = _resolve_optional_file(scene_config.get("onnx") if scene_config else None, reg, "odu_water_onnx", p)
        if engine_path is None and onnx_path is None:
            raise ModelNotFoundError(
                "scene config selects 'trt_onnx' but neither engine nor onnx path exists"
            )
        segmenter = TrtOnnxSegmenter(engine_path, onnx_path=onnx_path, device=dev)
        water_model = (scene_config or {}).get("water_model", "odu_deeplabv3plus_rebuilt_trt_fp16")
        if reg.exists("presence"):
            scene: Any = SceneRunner(reg, dev, segmenter, water_model=water_model)
            versions.update(reg.info(["presence"]))
        elif reg.exists("water_presence") or reg.has_spec("water_presence"):
            wp_stage, wp_info = _load_water_presence_stage(reg, dev, use_trt=use_trt, use_onnx=use_onnx)
            scene = _PresenceWithSegmenterStage(wp_stage, segmenter, water_model=water_model)
            versions["water_presence"] = wp_info
        else:
            reg.require(["presence"])
        engine_info = _file_info(engine_path) if engine_path is not None else None
        onnx_info = _file_info(onnx_path) if onnx_path is not None else None
        be = getattr(segmenter, "backend", None) or ""
        primary_art = (onnx_info or engine_info) if be.startswith("onnxruntime") else (engine_info or onnx_info)
        versions["scene_segmenter"] = {
            "path": primary_art["path"] if primary_art else None,
            "sha256": primary_art["sha256"] if primary_art else None,
            "engine": engine_info,
            "onnx": onnx_info,
            "backend": be or None,
            "model_origin": (scene_config or {}).get("model_origin", "external_third_party"),
            "license": (scene_config or {}).get("license"),
            "water_model": water_model,
        }
    elif backend_kind == "segformer_multitask":
        scene, wp_info = _load_water_presence_stage(reg, dev, use_trt=use_trt, use_onnx=use_onnx)
        versions["water_presence"] = wp_info
    else:
        reg.require(["presence", "water"])
        segmenter = YoloWaterSegmenter(reg, dev, model_key="water")
        scene = SceneRunner(reg, dev, segmenter, water_model="water.pt")
        versions.update(reg.info(["presence", "water"]))

    scene_calibration = references = threshold_map = None
    if scene_config:
        cal_val = scene_config.get("calibration")
        if cal_val:
            cal_path = resolve_asset(cal_val, p)
            scene_calibration = scene_cal_mod.load(cal_path)
            versions["scene_calibration"] = _file_info(cal_path)
        ref_val = scene_config.get("references")
        if ref_val:
            ref_path = resolve_asset(ref_val, p)
            references = static_ref.load_references(ref_path)
            versions["scene_references"] = _file_info(ref_path)
            map_val = references.get("threshold_map")
            if map_val:
                map_path = resolve_asset(map_val, p)
                threshold_map = static_ref.load_threshold_map(map_path)
                versions["threshold_map"] = _file_info(map_path)

    return LoadedStages(
        scene=scene,
        detector=detector,
        head=runner,
        versions=versions,
        scene_calibration=scene_calibration,
        references=references,
        threshold_map=threshold_map,
        prefer_scene=bool(scene_config and scene_config.get("prefer_scene", False)),
    )


def load_models(
    head: str | Path | None,
    device: str | None,
    cfg: dict[str, Any],
    registry: ModelRegistry | None = None,
    scene_config: dict[str, Any] | None = None,
) -> LoadedStages:
    return load_stages(head=head, device=device, cfg=cfg, registry=registry, scene_config=scene_config)
