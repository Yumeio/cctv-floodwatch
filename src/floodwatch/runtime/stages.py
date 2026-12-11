"""Model stages for FloodWatch v1: multi-task water+presence, unified detector, and submergence head."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from floodwatch.calibration import drift as drift_mod
from floodwatch.calibration import scene as scene_cal_mod
from floodwatch.calibration import static_ref
from floodwatch.config.paths import Paths, get_paths, resolve_asset
from floodwatch.core.device import is_cpu_device
from floodwatch.core.io import sha256_file
from floodwatch.domain.tables import ObjectTables
from floodwatch.models.registry import ModelNotFoundError, ModelRegistry
from floodwatch.models.submergence import SubmergenceNet
from floodwatch.runtime.evidence import dedupe_detections, suppress_contained_vehicles


def resolve_device(name: str | None):
    import torch

    if name:
        return torch.device(name if name not in ("0", "1") else f"cuda:{name}")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MultiTaskWaterPresenceStage:
    """Runs v1 SegFormer multi-task checkpoint (``water_logits`` + ``presence_logit``)."""

    def __init__(
        self,
        ckpt: Path,
        device: Any,
        input_size: tuple[int, int] = (512, 512),
        *,
        water_threshold: float = 0.5,
    ):
        import torch
        from torchvision import transforms

        from floodwatch.models.water_seg import WaterPresenceNet

        ck = torch.load(ckpt, map_location=device, weights_only=False)
        cfg = ck.get("config", {})
        self.net = WaterPresenceNet(
            pretrained_id=cfg.get("pretrained_id", "nvidia/mit-b2"),
            pretrained=False,
            segformer_config=cfg.get("segformer_config"),
            detach_seg_for_presence=bool(cfg.get("detach_seg_for_presence", False)),
        ).to(device).eval()
        self.net.load_state_dict(ck["model"], strict=True)
        self.device = device
        self.torch = torch
        self.input_size = tuple(cfg.get("input_size", input_size))
        self.water_threshold = float(water_threshold)
        self.tf = transforms.Compose(
            [
                transforms.Resize((self.input_size[1], self.input_size[0])),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        self.water_model = cfg.get("model_name", "segformer_multitask")

    def __call__(self, image: Image.Image) -> dict[str, Any]:
        import cv2

        rgb = image.convert("RGB")
        x = self.tf(rgb).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            water_logits, pres_logit = self.net(x)
            prob = self.torch.sigmoid(water_logits[0, 0]).cpu().numpy()
            presence = float(self.torch.sigmoid(pres_logit[0]).item())
        small = (prob >= self.water_threshold).astype(np.uint8)
        mask = cv2.resize(small, (rgb.width, rgb.height), interpolation=cv2.INTER_NEAREST)
        return {
            "presence": presence,
            "water_fraction": float(mask.mean()),
            "water_mask": mask,
            "water_backend": "pytorch_segformer",
            "water_model": self.water_model,
        }


class ObjectDetector:
    """Unified v1 YOLO reference-object detector with NMS & vehicle-containment filtering."""

    def __init__(self, registry: ModelRegistry, device: Any, cfg: dict[str, Any]):
        self.device = device
        self.dcfg = cfg["detector"]
        self.ecfg = cfg.get("evidence") or {}
        self.primary = registry.load_yolo("detector")
        names_list = (
            list(self.primary.names.values())
            if isinstance(self.primary.names, dict)
            else list(self.primary.names)
        )
        known = set(names_list)
        configured = list(self.dcfg.get("detector_classes") or [])
        if configured and known:
            self.all_classes = [c for c in dict.fromkeys(configured) if c in known]
        elif configured:
            self.all_classes = list(dict.fromkeys(configured))
        else:
            self.all_classes = list(dict.fromkeys(names_list))

    def __call__(self, image: Image.Image) -> list[dict[str, Any]]:
        conf = float(self.dcfg["conf"])
        imgsz = int(self.dcfg.get("imgsz", 640))
        dets = self._predict_boxes_imgsz(self.primary, image, self.device, conf, imgsz, self.all_classes, "detector")
        dets = dedupe_detections(dets, iou_thr=float(self.ecfg.get("dedupe_iou", 0.55)))
        return suppress_contained_vehicles(
            dets,
            containment_ratio=float(self.ecfg.get("vehicle_containment_ratio", 0.70)),
            cross_class_iou=float(self.ecfg.get("vehicle_cross_class_iou", 0.60)),
        )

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
    """Runs v1 ``SubmergenceNet`` checkpoints (RGB/RGBM + optional geometry) with dynamic group validation."""

    def __init__(
        self,
        ckpt: Path,
        device: Any,
        batch: int = 32,
        *,
        tables: ObjectTables | None = None,
    ):
        import torch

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
        backbone_name = str(cfg.get("backbone_name", "convnext_atto"))

        tbl = tables or ObjectTables.from_json()
        ckpt_groups = tuple(cfg["groups"]) if cfg.get("groups") else tbl.groups
        ckpt_num_groups = int(cfg.get("num_groups", len(ckpt_groups)))
        if ckpt_num_groups != len(ckpt_groups):
            raise ValueError(
                f"{ckpt}: checkpoint num_groups={ckpt_num_groups} disagrees with groups={ckpt_groups}"
            )
        if tables is not None and ckpt_groups != tbl.groups:
            raise ValueError(
                f"{ckpt}: checkpoint groups {ckpt_groups} do not match object_tables.json groups {tbl.groups}"
            )

        self.net = SubmergenceNet(
            num_bins_=int(cfg["num_bins"]) if cfg.get("num_bins") else tbl.num_bins,
            num_groups=ckpt_num_groups,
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
        self.groups: tuple[str, ...] = ckpt_groups
        self.group_to_idx: dict[str, int] = {g: i for i, g in enumerate(self.groups)}
        self.tf = eval_tf(size=224, center_crop=False)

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
            x = torch.stack(
                [self._prepare_tensor(c, m) for c, m in zip(crops[i : i + self.batch], w_crops[i : i + self.batch])]
            ).to(self.device)
            g = torch.tensor([self.group_to_idx[v] for v in groups[i : i + self.batch]], device=self.device)
            geom = None
            if self.use_geom and geom_features is not None:
                batch_geom = [
                    list(gf[: self.geom_dim]) + [0.0] * max(0, self.geom_dim - len(gf))
                    for gf in geom_features[i : i + self.batch]
                ]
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
    use_hybrid: bool = False
    fallback_on_scene_ood: bool = True
    drift_guard: Any | None = None


def _file_info(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": sha256_file(path)}


def _resolve_trt_session(reg: ModelRegistry, name: str, dev: Any):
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


def build_registry(
    models_dir: str | Path | None = None,
    *,
    paths: Paths | None = None,
) -> ModelRegistry:
    """Resolve the active v1 ``ModelRegistry`` (preferring ``models/v21_edge`` then ``models/models_v2_edge``)."""
    p = paths or get_paths()
    if models_dir is not None:
        return ModelRegistry(root=Path(models_dir).resolve())
    root = p.models
    if not (root / "water_presence.pt").is_file():
        for sub in ("v21_edge", "models_v2_edge"):
            cand = root / sub
            if (cand / "manifest.json").is_file():
                return ModelRegistry(root=cand)
    return ModelRegistry(root=root)


def _load_scene_segmenter(
    scene_config: dict[str, Any],
    resolve_fn: Any,
    base_scene: Any,
    dev: Any,
    *,
    use_trt: bool,
) -> tuple[Any, dict[str, Any] | None]:
    """Load an optional site-specific segmenter declared in ``scene_config`` (checkpoint / ONNX / TRT)."""
    ckpt_val = scene_config.get("checkpoint")
    eng_val = scene_config.get("engine")
    onnx_val = scene_config.get("onnx")
    if not (ckpt_val or eng_val or onnx_val):
        return base_scene, None

    water_thr = float(scene_config.get("water_threshold", 0.5))
    input_fmt = str(scene_config.get("input_format", "auto"))
    out_logits = scene_config.get("output_is_logits")

    from floodwatch.runtime.onnx_stages import CompositeSceneStage, OnnxSceneSegmenterStage

    eng_p = resolve_fn(eng_val) if eng_val else None
    onnx_p = resolve_fn(onnx_val) if onnx_val else None
    ckpt_p = resolve_fn(ckpt_val) if ckpt_val else None

    site_stage: Any = None
    info: dict[str, Any] = {}

    # 1. Try TensorRT FP16 when requested on CUDA; auto-rebuild on stale TRT engine mismatch if ONNX exists.
    if use_trt and not is_cpu_device(dev) and ((eng_p and eng_p.is_file()) or (onnx_p and onnx_p.is_file())):
        from floodwatch.runtime.trt_stages import TrtEngineSession, build_trt_engine

        target_eng = eng_p if eng_p is not None else onnx_p.with_name(f"{onnx_p.stem}_fp16.engine")
        sess = None
        if target_eng.is_file():
            try:
                sess = TrtEngineSession(target_eng, dev, onnx_path=onnx_p)
            except Exception:
                sess = None
        if sess is None and onnx_p is not None and onnx_p.is_file():
            try:
                build_trt_engine(onnx_p, target_eng, fp16=True, device=dev)
                sess = TrtEngineSession(target_eng, dev, onnx_path=onnx_p)
            except Exception:
                sess = None
        if sess is not None:
            site_stage = OnnxSceneSegmenterStage(
                target_eng,
                dev,
                session=sess,
                backend_label="tensorrt_fp16",
                input_format=input_fmt,
                water_threshold=water_thr,
                output_is_logits=out_logits,
            )
            info = {
                **_file_info(target_eng),
                "backend": "tensorrt_fp16",
                "input_format": site_stage.input_format,
                "water_threshold": water_thr,
            }
            if onnx_p is not None and onnx_p.is_file():
                info["onnx"] = _file_info(onnx_p)

    # 2. Fallback to ONNX Runtime (CUDA or CPU) when ONNX exists
    if site_stage is None and onnx_p is not None and onnx_p.is_file():
        site_stage = OnnxSceneSegmenterStage(
            onnx_p,
            dev,
            input_format=input_fmt,
            water_threshold=water_thr,
            output_is_logits=out_logits,
        )
        info = {
            **_file_info(onnx_p),
            "backend": site_stage.water_backend,
            "input_format": site_stage.input_format,
            "water_threshold": water_thr,
        }

    # 3. Fallback to PyTorch multi-task checkpoint (e.g., Few-Shot adapted WaterPresenceNet)
    if site_stage is None and ckpt_p is not None and ckpt_p.is_file():
        site_stage = MultiTaskWaterPresenceStage(ckpt_p, dev, water_threshold=water_thr)
        info = {
            **_file_info(ckpt_p),
            "backend": f"pytorch:{dev.type}",
            "water_threshold": water_thr,
        }

    if site_stage is None:
        return base_scene, None

    for meta_key in ("model_origin", "license", "scope"):
        if scene_config.get(meta_key):
            info[meta_key] = scene_config[meta_key]
    return CompositeSceneStage(base_scene, site_stage), info


def load_stages(
    *,
    head: str | Path | None = None,
    device: str | None = None,
    cfg: dict[str, Any],
    registry: ModelRegistry | None = None,
    scene_config: dict[str, Any] | None = None,
    paths: Paths | None = None,
    runtime_backend: str = "pytorch",
    tables: ObjectTables | None = None,
) -> LoadedStages:
    """Load the canonical 3-stage FloodWatch v1 pipeline (``water_presence``, ``detector``, ``submergence``)."""
    if runtime_backend not in ("pytorch", "onnx", "trt"):
        raise ValueError(f"runtime_backend must be 'pytorch', 'onnx', or 'trt', got {runtime_backend!r}")
    p = paths or get_paths()
    reg = registry or build_registry(paths=p)
    dev = resolve_device(device)
    use_onnx = runtime_backend == "onnx"
    use_trt = runtime_backend == "trt"

    if use_onnx or use_trt:
        from floodwatch.runtime.onnx_stages import OnnxObjectDetector, OnnxSubmergenceHead

    # Stage 1: Water + Presence (v1 multi-task SegFormer)
    scene, wp_info = _load_water_presence_stage(reg, dev, use_trt=use_trt, use_onnx=use_onnx)

    # Stage 2: Unified reference-object detector
    reg.require(["detector"])
    det_sess, det_eng = (_resolve_trt_session(reg, "detector", dev) if use_trt else (None, None))
    det_onnx = reg.onnx_path("detector") if use_onnx else None
    if det_sess is not None and det_eng is not None:
        detector: Any = OnnxObjectDetector(det_eng, dev, cfg, session=det_sess, backend_label="tensorrt_fp16")
        det_info = {**_file_info(det_eng), "backend": detector.backend}
    elif det_onnx is not None:
        detector = OnnxObjectDetector(det_onnx, dev, cfg)
        det_info = {**_file_info(det_onnx), "backend": detector.backend}
    else:
        detector = ObjectDetector(reg, dev, cfg)
        det_info = {**reg.info(["detector"])["detector"], "backend": f"pytorch:{dev.type}"}

    # Stage 3: SubmergenceNet
    sub_sess, sub_eng = (
        _resolve_trt_session(reg, "submergence", dev)
        if (use_trt and head is None and reg.has_spec("submergence"))
        else (None, None)
    )
    sub_onnx = reg.onnx_path("submergence") if (use_onnx and head is None and reg.has_spec("submergence")) else None
    if sub_sess is not None and sub_eng is not None:
        runner: Any = OnnxSubmergenceHead(
            sub_eng, dev, session=sub_sess, backend_label="tensorrt_fp16", tables=tables
        )
        sub_info = {
            "path": str(sub_eng),
            "sha256": sha256_file(sub_eng),
            "channels": "rgbm" if runner.in_channels == 4 else "rgb",
            "backbone": "tensorrt",
            "backend": runner.backend,
        }
    elif sub_onnx is not None:
        runner = OnnxSubmergenceHead(sub_onnx, dev, tables=tables)
        sub_info = {
            "path": str(sub_onnx),
            "sha256": sha256_file(sub_onnx),
            "channels": "rgbm" if runner.in_channels == 4 else "rgb",
            "backbone": "onnx",
            "backend": runner.backend,
        }
    else:
        head_path = resolve_asset(head, p) if head is not None else reg.require(["submergence"])["submergence"]
        runner = HeadRunner(head_path, dev, tables=tables)
        sub_info = {
            "path": str(runner.ckpt),
            "sha256": sha256_file(runner.ckpt),
            "train_sources": runner.config.get("train"),
            "channels": "rgbm" if runner.in_channels == 4 else "rgb",
            "backbone": runner.config.get("backbone_name", "convnext_atto"),
            "backend": f"pytorch:{dev.type}",
        }

    versions: dict[str, Any] = {
        "runtime_backend": runtime_backend,
        "water_presence": wp_info,
        "detector": det_info,
        "submergence_head": sub_info,
        "fusion_config_version": cfg.get("version"),
    }

    scene_calibration = references = threshold_map = drift_guard = None
    use_hybrid = False
    fallback_on_scene_ood = True
    if scene_config:
        sc_base = Path(scene_config["_base_dir"]) if scene_config.get("_base_dir") else None

        def _resolve_scene_path(val: str | Path) -> Path:
            cand = resolve_asset(val, p)
            if cand.exists() or sc_base is None:
                return cand
            rel = sc_base / Path(val)
            return rel if rel.exists() else cand

        cal_val = scene_config.get("calibration")
        if cal_val:
            cal_path = _resolve_scene_path(cal_val)
            scene_calibration = scene_cal_mod.load(cal_path)
            versions["scene_calibration"] = _file_info(cal_path)
        ref_val = scene_config.get("references")
        if ref_val:
            ref_path = _resolve_scene_path(ref_val)
            references = static_ref.load_references(ref_path)
            versions["scene_references"] = _file_info(ref_path)
            map_val = references.get("threshold_map")
            if map_val:
                map_path = _resolve_scene_path(map_val)
                threshold_map = static_ref.load_threshold_map(map_path)
                versions["threshold_map"] = _file_info(map_path)
        use_hybrid = bool(scene_config.get("use_hybrid", False))
        fallback_on_scene_ood = bool(scene_config.get("fallback_on_scene_ood", True))
        ref_img_val = scene_config.get("reference_frame")
        drift_cfg = drift_mod.DriftConfig.from_dict(scene_config.get("drift_guard"))
        if ref_img_val and drift_cfg.enabled:
            ref_img_path = _resolve_scene_path(ref_img_val)
            drift_guard = drift_mod.CameraDriftGuard(ref_img_path, drift_cfg, reference_path=str(ref_img_path))
            versions["drift_reference_frame"] = _file_info(ref_img_path)

        scene, site_seg_info = _load_scene_segmenter(
            scene_config,
            _resolve_scene_path,
            scene,
            dev,
            use_trt=use_trt,
        )
        if site_seg_info is not None:
            versions["scene_segmenter"] = site_seg_info

    return LoadedStages(
        scene=scene,
        detector=detector,
        head=runner,
        versions=versions,
        scene_calibration=scene_calibration,
        references=references,
        threshold_map=threshold_map,
        prefer_scene=bool(scene_config and scene_config.get("prefer_scene", False)),
        use_hybrid=use_hybrid,
        fallback_on_scene_ood=fallback_on_scene_ood,
        drift_guard=drift_guard,
    )


def load_models(
    head: str | Path | None,
    device: str | None,
    cfg: dict[str, Any],
    registry: ModelRegistry | None = None,
    scene_config: dict[str, Any] | None = None,
) -> LoadedStages:
    return load_stages(head=head, device=device, cfg=cfg, registry=registry, scene_config=scene_config)
