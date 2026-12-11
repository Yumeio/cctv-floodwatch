"""ONNX Runtime / TensorRT stage runners for FloodWatch v1 (water_presence, detector, submergence)."""

from __future__ import annotations

import ast
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from floodwatch.core.device import device_index, is_cpu_device
from floodwatch.domain.tables import ObjectTables
from floodwatch.models.registry import ModelNotFoundError
from floodwatch.runtime.evidence import dedupe_detections, suppress_contained_vehicles

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _ort_session(onnx_path: str | Path, device: Any) -> tuple[Any, str]:
    """Create an ONNX Runtime session preferring CUDA when a non-CPU device is selected."""
    import onnxruntime as ort

    path = Path(onnx_path)
    if not path.is_file():
        raise ModelNotFoundError(f"ONNX checkpoint not found: {path}")

    cpu_only = is_cpu_device(device)
    providers: list[Any] = []
    if not cpu_only:
        try:
            # Importing torch registers CUDA/cuDNN runtime DLLs from site-packages/torch/lib on Windows.
            import torch  # noqa: F401
        except Exception:
            pass
        if "CUDAExecutionProvider" in ort.get_available_providers():
            dev_id = device_index(device)
            providers.append("CUDAExecutionProvider" if dev_id == 0 else ("CUDAExecutionProvider", {"device_id": dev_id}))
    providers.append("CPUExecutionProvider")

    try:
        sess = ort.InferenceSession(str(path), providers=providers)
    except Exception:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    used = sess.get_providers()
    backend = "onnxruntime-cuda" if "CUDAExecutionProvider" in used else "onnxruntime-cpu"
    return sess, backend


def _normalize_rgb(arr_uint8: np.ndarray) -> np.ndarray:
    x = arr_uint8.astype(np.float32) / 255.0
    x = x.transpose(2, 0, 1)
    return (x - _MEAN) / _STD


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - logits.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(exp.sum(axis=axis, keepdims=True), 1e-12)


class OnnxWaterPresenceStage:
    """Runs exported ``water_presence.onnx`` or TensorRT ``.engine`` via shared pre/post-processing."""

    def __init__(
        self,
        onnx_path: str | Path,
        device: Any = "cpu",
        input_size: tuple[int, int] = (384, 384),
        *,
        session: Any = None,
        backend_label: str | None = None,
        water_threshold: float = 0.5,
    ):
        self.onnx_path = Path(onnx_path)
        if session is not None:
            self.sess = session
            self.water_backend = backend_label or session.get_providers()[0].lower()
        else:
            self.sess, self.water_backend = _ort_session(self.onnx_path, device)
        in_meta = self.sess.get_inputs()[0]
        self.input_name = in_meta.name
        shape = list(in_meta.shape or [])
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            self.input_size = (int(shape[3]), int(shape[2]))
        else:
            self.input_size = (int(input_size[0]), int(input_size[1]))
        self.water_threshold = float(water_threshold)
        self.water_model = self.onnx_path.stem

    def __call__(self, image: Image.Image) -> dict[str, Any]:
        import cv2

        rgb = image.convert("RGB")
        resized = rgb.resize(self.input_size, Image.Resampling.BILINEAR)
        x = _normalize_rgb(np.asarray(resized, dtype=np.uint8))[None, ...]
        water_logits, pres_logit = self.sess.run(None, {self.input_name: np.ascontiguousarray(x, dtype=np.float32)})
        prob = _sigmoid(np.asarray(water_logits[0, 0], dtype=np.float32))
        presence = float(_sigmoid(np.asarray(pres_logit[0], dtype=np.float32)).item())
        small = (prob >= self.water_threshold).astype(np.uint8)
        mask = cv2.resize(small, (rgb.width, rgb.height), interpolation=cv2.INTER_NEAREST)
        return {
            "presence": presence,
            "water_fraction": float(mask.mean()),
            "water_mask": mask,
            "water_backend": self.water_backend,
            "water_model": self.water_model,
        }


class OnnxSceneSegmenterStage:
    """Camera-agnostic site-specific water segmenter runner (ONNX Runtime or TensorRT FP16).

    Supports both:
    - Single-output Keras/DeepLabV3+ style NHWC BGR ``[1, H, W, 3]`` (scaled ``/ 255.0``) models
      (e.g. ODU paper ``model.h5`` exports).
    - Single- or two-output PyTorch/SegFormer style NCHW RGB ``[1, 3, H, W]`` (ImageNet normalized)
      models (e.g. Few-Shot adapted ``WaterPresenceNet`` exports).
    """

    def __init__(
        self,
        model_path: str | Path,
        device: Any = "cpu",
        *,
        session: Any = None,
        backend_label: str | None = None,
        input_format: str = "auto",
        water_threshold: float = 0.5,
        output_is_logits: bool | None = None,
    ):
        self.model_path = Path(model_path)
        if session is not None:
            self.sess = session
            self.water_backend = backend_label or session.get_providers()[0].lower()
        else:
            self.sess, self.water_backend = _ort_session(self.model_path, device)
        in_meta = self.sess.get_inputs()[0]
        self.input_name = in_meta.name
        shape = list(in_meta.shape or [])
        self.n_outputs = len(self.sess.get_outputs())

        if input_format == "auto":
            if len(shape) == 4 and shape[3] == 3 and shape[1] != 3:
                input_format = "nhwc_bgr_01"
            else:
                input_format = "nchw_rgb_imagenet"
        self.input_format = str(input_format)

        if self.input_format.startswith("nhwc"):
            h = int(shape[1]) if len(shape) == 4 and isinstance(shape[1], int) else 384
            w = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 512
        else:
            h = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 384
            w = int(shape[3]) if len(shape) == 4 and isinstance(shape[3], int) else 384
        self.input_size = (w, h)
        self.water_threshold = float(water_threshold)
        self.output_is_logits = output_is_logits
        self.water_model = self.model_path.stem

    def _preprocess(self, rgb: Image.Image) -> np.ndarray:
        import cv2

        w, h = self.input_size
        if self.input_format == "nhwc_bgr_01":
            bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            resized = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)
            return np.ascontiguousarray((resized.astype(np.float32) / 255.0)[None, ...])
        if self.input_format == "nhwc_rgb_01":
            arr = np.asarray(rgb.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            return np.ascontiguousarray(arr[None, ...])
        if self.input_format == "nchw_rgb_01":
            arr = np.asarray(rgb.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            return np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...])
        # Default: nchw_rgb_imagenet
        resized_im = rgb.resize((w, h), Image.Resampling.BILINEAR)
        return np.ascontiguousarray(_normalize_rgb(np.asarray(resized_im, dtype=np.uint8))[None, ...])

    def __call__(self, image: Image.Image) -> dict[str, Any]:
        import cv2

        rgb = image.convert("RGB")
        x = self._preprocess(rgb)
        outs = self.sess.run(None, {self.input_name: x})
        raw_mask = np.asarray(outs[0], dtype=np.float32)
        presence: float | None = None
        if len(outs) >= 2:
            raw_p = np.asarray(outs[1], dtype=np.float32).reshape(-1)[0]
            use_logits = True if self.output_is_logits is None else bool(self.output_is_logits)
            presence = float(_sigmoid(np.array(raw_p)).item()) if use_logits else float(np.clip(raw_p, 0.0, 1.0))

        # Reduce raw_mask to 2D [H, W]
        if raw_mask.ndim == 4:
            if raw_mask.shape[1] == 1:
                plane = raw_mask[0, 0]
            elif raw_mask.shape[-1] == 1:
                plane = raw_mask[0, ..., 0]
            elif raw_mask.shape[1] <= 4:
                plane = raw_mask[0, 1] if raw_mask.shape[1] == 2 else raw_mask[0].argmax(0).astype(np.float32)
            else:
                plane = raw_mask[0, ..., 0]
        elif raw_mask.ndim == 3:
            plane = raw_mask[0]
        else:
            plane = raw_mask

        if self.output_is_logits is None:
            # Heuristic: probabilities stay strictly within [-1e-4, 1+1e-4]; logits span negative/large values.
            is_logits = (len(outs) >= 2) or (float(plane.min()) < -1e-3 or float(plane.max()) > 1.0 + 1e-3)
        else:
            is_logits = bool(self.output_is_logits)
        prob = _sigmoid(plane) if is_logits else np.clip(plane, 0.0, 1.0)
        small = (prob >= self.water_threshold).astype(np.uint8)
        mask = cv2.resize(small, (rgb.width, rgb.height), interpolation=cv2.INTER_NEAREST)
        return {
            "presence": presence,
            "water_fraction": float(mask.mean()),
            "water_mask": mask,
            "water_backend": self.water_backend,
            "water_model": self.water_model,
        }


class CompositeSceneStage:
    """Combines a site-specific water segmenter with base ``water_presence`` when presence is absent."""

    def __init__(self, base_stage: Any, site_segmenter: Any):
        self.base_stage = base_stage
        self.site_segmenter = site_segmenter
        self.water_model = getattr(site_segmenter, "water_model", "site_segmenter")
        self.water_backend = getattr(site_segmenter, "water_backend", "site")

    def __call__(self, image: Image.Image) -> dict[str, Any]:
        site_out = self.site_segmenter(image)
        if site_out.get("presence") is not None:
            return site_out
        base_out = self.base_stage(image)
        return {
            **site_out,
            "presence": base_out.get("presence"),
            "base_water_fraction": base_out.get("water_fraction"),
        }


class OnnxObjectDetector:
    """Runs exported ``detector.onnx`` or TensorRT ``.engine`` via shared letterbox & NMS."""

    def __init__(
        self,
        onnx_path: str | Path,
        device: Any,
        cfg: dict[str, Any],
        *,
        session: Any = None,
        backend_label: str | None = None,
    ):
        self.onnx_path = Path(onnx_path)
        if session is not None:
            self.sess = session
            self.backend = backend_label or session.get_providers()[0].lower()
        else:
            self.sess, self.backend = _ort_session(self.onnx_path, device)
        self.dcfg = cfg["detector"]
        self.ecfg = cfg.get("evidence") or {}
        in_meta = self.sess.get_inputs()[0]
        self.input_name = in_meta.name
        shape = list(in_meta.shape or [])
        self.img_h = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 512
        self.img_w = int(shape[3]) if len(shape) == 4 and isinstance(shape[3], int) else 512

        meta = self.sess.get_modelmeta().custom_metadata_map or {}
        raw_names = ast.literal_eval(meta["names"]) if "names" in meta else {}
        self.names: dict[int, str] = {int(k): str(v) for k, v in raw_names.items()}
        configured = list(self.dcfg.get("detector_classes") or [])
        known = set(self.names.values())
        if configured and known:
            self.all_classes = [c for c in dict.fromkeys(configured) if c in known]
        elif configured:
            self.all_classes = list(dict.fromkeys(configured))
        else:
            self.all_classes = [self.names[k] for k in sorted(self.names)]

    def __call__(self, image: Image.Image) -> list[dict[str, Any]]:
        import cv2

        conf_thr = float(self.dcfg.get("conf", 0.25))
        iou_thr = float(self.dcfg.get("nms_iou", 0.45))
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        h0, w0 = rgb.shape[:2]
        r = min(self.img_w / max(w0, 1), self.img_h / max(h0, 1))
        nw, nh = int(round(w0 * r)), int(round(h0 * r))
        dw, dh = (self.img_w - nw) / 2.0, (self.img_h - nh) / 2.0
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        inp = np.ascontiguousarray((padded.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...])

        raw = self.sess.run(None, {self.input_name: inp})[0]
        pred = raw[0].T
        boxes_cxcywh = pred[:, :4]
        scores_all = pred[:, 4:]
        cls_ids = scores_all.argmax(axis=1)
        confs = scores_all[np.arange(len(cls_ids)), cls_ids]
        keep = confs >= conf_thr
        if not np.any(keep):
            return []

        boxes_cxcywh, confs, cls_ids = boxes_cxcywh[keep], confs[keep], cls_ids[keep]
        x1 = np.clip((boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2.0 - left) / r, 0.0, float(w0))
        y1 = np.clip((boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2.0 - top) / r, 0.0, float(h0))
        x2 = np.clip((boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2.0 - left) / r, 0.0, float(w0))
        y2 = np.clip((boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2.0 - top) / r, 0.0, float(h0))
        xyxy = np.stack([x1, y1, x2, y2], axis=1)

        keep_set = set(self.all_classes)
        dets: list[dict[str, Any]] = []
        for cid in np.unique(cls_ids):
            name = self.names.get(int(cid), str(int(cid)))
            if keep_set and name not in keep_set:
                continue
            m = cls_ids == cid
            b_cls, c_cls = xyxy[m], confs[m]
            xywh_nms = np.column_stack(
                [b_cls[:, 0], b_cls[:, 1], b_cls[:, 2] - b_cls[:, 0], b_cls[:, 3] - b_cls[:, 1]]
            ).tolist()
            idxs = cv2.dnn.NMSBoxes(xywh_nms, c_cls.tolist(), conf_thr, iou_thr)
            for idx in np.asarray(idxs).reshape(-1):
                dets.append(
                    {
                        "cls": name,
                        "conf": float(c_cls[idx]),
                        "box": [float(v) for v in b_cls[idx]],
                        "source": "detector_onnx",
                    }
                )
        dets = dedupe_detections(dets, iou_thr=float(self.ecfg.get("dedupe_iou", 0.55)))
        return suppress_contained_vehicles(
            dets,
            containment_ratio=float(self.ecfg.get("vehicle_containment_ratio", 0.70)),
            cross_class_iou=float(self.ecfg.get("vehicle_cross_class_iou", 0.60)),
        )


def _parse_meta_groups(meta: dict[str, str]) -> tuple[str, ...] | None:
    raw = meta.get("groups")
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list) and parsed:
            return tuple(str(v) for v in parsed)
    except Exception:
        pass
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, (list, tuple)) and parsed:
            return tuple(str(v) for v in parsed)
    except Exception:
        pass
    return None


class OnnxSubmergenceHead:
    """Runs exported ``submergence.onnx`` or TensorRT ``.engine`` (RGB/RGBM + optional geometry)."""

    def __init__(
        self,
        onnx_path: str | Path,
        device: Any = "cpu",
        size: int = 224,
        *,
        session: Any = None,
        backend_label: str | None = None,
        tables: ObjectTables | None = None,
        groups: Sequence[str] | None = None,
    ):
        self.onnx_path = Path(onnx_path)
        if session is not None:
            self.sess = session
            self.backend = backend_label or session.get_providers()[0].lower()
        else:
            self.sess, self.backend = _ort_session(self.onnx_path, device)
        inputs = {inp.name: inp for inp in self.sess.get_inputs()}
        self.input_names = [inp.name for inp in self.sess.get_inputs()]
        crop_shape = list(inputs[self.input_names[0]].shape or [])
        self.in_channels = int(crop_shape[1]) if len(crop_shape) == 4 and isinstance(crop_shape[1], int) else 3
        self.size = int(crop_shape[2]) if len(crop_shape) == 4 and isinstance(crop_shape[2], int) else int(size)
        self.use_geom = "geom" in inputs
        if self.use_geom:
            gshape = list(inputs["geom"].shape or [])
            self.geom_dim = int(gshape[-1]) if gshape and isinstance(gshape[-1], int) else 3
        else:
            self.geom_dim = 0
        out_shape = list(self.sess.get_outputs()[0].shape or [])
        self.num_bins = int(out_shape[-1]) if out_shape and isinstance(out_shape[-1], int) else 19
        self.max_batch = 16 if any(isinstance(d, str) or int(d) < 0 for d in crop_shape[:1]) else int(crop_shape[0])

        meta = self.sess.get_modelmeta().custom_metadata_map or {}
        meta_groups = _parse_meta_groups(meta)
        tbl = tables or ObjectTables.from_json()
        resolved_groups = tuple(groups) if groups is not None else (meta_groups or tbl.groups)
        if tables is not None and meta_groups is not None and meta_groups != tbl.groups:
            raise ValueError(
                f"{self.onnx_path}: model groups {meta_groups} do not match object_tables.json groups {tbl.groups}"
            )
        self.groups: tuple[str, ...] = resolved_groups
        self.group_to_idx: dict[str, int] = {g: i for i, g in enumerate(self.groups)}

    def _prepare_crop(self, crop: Image.Image, mask_crop: np.ndarray | None) -> np.ndarray:
        resized = crop.convert("RGB").resize((self.size, self.size), Image.Resampling.BICUBIC)
        rgb = _normalize_rgb(np.asarray(resized, dtype=np.uint8))
        if self.in_channels == 3:
            return rgb
        if mask_crop is None:
            m = np.zeros((1, self.size, self.size), dtype=np.float32)
        else:
            m_img = ImageOps.fit(
                Image.fromarray((np.asarray(mask_crop) > 0).astype(np.uint8) * 255),
                (self.size, self.size),
                method=Image.Resampling.NEAREST,
            )
            m = (np.asarray(m_img, dtype=np.float32) / 255.0)[None, ...]
        return np.concatenate([rgb, m], axis=0)

    def __call__(
        self,
        crops: Sequence[Image.Image],
        groups: Sequence[str],
        *,
        water_crops: Sequence[np.ndarray | None] | None = None,
        geom_features: Sequence[Sequence[float]] | None = None,
    ) -> np.ndarray:
        if not crops:
            return np.zeros((0, self.num_bins), dtype=np.float32)
        w_crops = water_crops if water_crops is not None else [None] * len(crops)
        x = np.ascontiguousarray(
            np.stack([self._prepare_crop(c, m) for c, m in zip(crops, w_crops)], axis=0),
            dtype=np.float32,
        )
        g = np.ascontiguousarray([self.group_to_idx[v] for v in groups], dtype=np.int64)
        feed: dict[str, np.ndarray] = {self.input_names[0]: x, self.input_names[1]: g}
        if self.use_geom:
            if geom_features is None:
                geom = np.zeros((len(crops), self.geom_dim), dtype=np.float32)
            else:
                padded = [list(gf[: self.geom_dim]) + [0.0] * max(0, self.geom_dim - len(gf)) for gf in geom_features]
                geom = np.ascontiguousarray(padded, dtype=np.float32)
            feed["geom"] = geom
        if len(crops) <= self.max_batch:
            logits = self.sess.run(None, feed)[0]
            return _softmax(np.asarray(logits, dtype=np.float32), axis=1)
        chunks = []
        for i in range(0, len(crops), self.max_batch):
            sub_feed = {k: v[i : i + self.max_batch] for k, v in feed.items()}
            chunks.append(np.asarray(self.sess.run(None, sub_feed)[0], dtype=np.float32))
        return _softmax(np.concatenate(chunks, axis=0), axis=1)
