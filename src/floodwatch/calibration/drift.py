"""Camera drift & tamper guard for fixed CCTV calibrations.

Compares live frames against a reference frame captured at calibration time using
ORB keypoints + RANSAC partial-affine estimation focused on the upper static zone
(buildings, poles, signs, walls) so road-level flood water and moving traffic do
not trigger false drift alarms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class DriftConfig:
    """Thresholds controlling fixed-camera drift / rotation / zoom detection."""

    enabled: bool = True
    work_width: int = 320
    top_fraction: float = 0.65
    max_shift_frac: float = 0.04
    max_rotation_deg: float = 2.5
    max_scale_delta: float = 0.08
    min_inliers: int = 10
    min_inlier_ratio: float = 0.15
    min_keypoints_for_mismatch: int = 25
    min_brightness_for_mismatch: float = 28.0
    min_laplacian_for_mismatch: float = 18.0
    check_every_n: int = 1

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> DriftConfig:
        if not raw:
            return cls()
        return cls(
            enabled=bool(raw.get("enabled", True)),
            work_width=max(64, int(raw.get("work_width", 320))),
            top_fraction=float(np.clip(float(raw.get("top_fraction", 0.65)), 0.25, 1.0)),
            max_shift_frac=max(0.002, float(raw.get("max_shift_frac", 0.04))),
            max_rotation_deg=max(0.2, float(raw.get("max_rotation_deg", 2.5))),
            max_scale_delta=max(0.01, float(raw.get("max_scale_delta", 0.08))),
            min_inliers=max(4, int(raw.get("min_inliers", 10))),
            min_inlier_ratio=float(np.clip(float(raw.get("min_inlier_ratio", 0.15)), 0.02, 0.95)),
            min_keypoints_for_mismatch=max(8, int(raw.get("min_keypoints_for_mismatch", 25))),
            min_brightness_for_mismatch=float(raw.get("min_brightness_for_mismatch", 28.0)),
            min_laplacian_for_mismatch=float(raw.get("min_laplacian_for_mismatch", 18.0)),
            check_every_n=max(1, int(raw.get("check_every_n", 1))),
        )


def _to_gray(source: Any) -> np.ndarray:
    if isinstance(source, (str, Path)):
        with Image.open(source) as im:
            return np.asarray(im.convert("L"), dtype=np.uint8)
    if isinstance(source, Image.Image):
        return np.asarray(source.convert("L"), dtype=np.uint8)
    arr = np.asarray(source)
    if arr.ndim == 2:
        return arr.astype(np.uint8)
    if arr.ndim == 3:
        # Standard luma approximation (handles RGB or BGR closely enough for ORB edges)
        return np.clip(
            0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2],
            0.0,
            255.0,
        ).astype(np.uint8)
    raise ValueError(f"unsupported image shape for drift guard: {arr.shape}")


def _resize_gray(gray: np.ndarray, work_width: int) -> np.ndarray:
    import cv2

    h, w = gray.shape[:2]
    if w <= work_width:
        return gray
    new_h = max(32, int(round(h * (work_width / float(w)))))
    return cv2.resize(gray, (work_width, new_h), interpolation=cv2.INTER_AREA)


def _static_mask(shape: tuple[int, int], top_fraction: float) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    cut = max(16, min(h, int(round(h * top_fraction))))
    mask[:cut, :] = 255
    return mask


class CameraDriftGuard:
    """Detects fixed-camera rotation, pan/tilt shift, zoom, or relocation against a reference frame."""

    def __init__(
        self,
        reference: Image.Image | np.ndarray | str | Path,
        cfg: DriftConfig | None = None,
        *,
        reference_path: str | None = None,
    ):
        import cv2

        self.cfg = cfg or DriftConfig()
        self.reference_path = reference_path or (str(reference) if isinstance(reference, (str, Path)) else None)
        ref_gray = _resize_gray(_to_gray(reference), self.cfg.work_width)
        self._ref_gray = ref_gray
        self._ref_h, self._ref_w = ref_gray.shape[:2]
        self._ref_diag = math.hypot(self._ref_w, self._ref_h)
        self._orb = cv2.ORB_create(nfeatures=600, fastThreshold=12)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        mask = _static_mask((self._ref_h, self._ref_w), self.cfg.top_fraction)
        kp, des = self._orb.detectAndCompute(ref_gray, mask)
        if not kp or len(kp) < self.cfg.min_keypoints_for_mismatch:
            # Fallback to full frame when the upper region is mostly flat sky/wall.
            self._use_full_frame = True
            kp, des = self._orb.detectAndCompute(ref_gray, None)
        else:
            self._use_full_frame = False
        self._ref_kp = kp or ()
        self._ref_des = des
        self._frame_counter = 0
        self._last_result: dict[str, Any] | None = None

    @property
    def reference_keypoints(self) -> int:
        return len(self._ref_kp)

    def reset(self) -> None:
        self._frame_counter = 0
        self._last_result = None

    def assess(self, image: Image.Image | np.ndarray, *, force: bool = False) -> dict[str, Any]:
        """Compare ``image`` to the calibration reference frame and report drift telemetry."""
        if not self.cfg.enabled:
            return {
                "drifted": False,
                "status": "disabled",
                "reason": None,
                "shift_frac": 0.0,
                "rotation_deg": 0.0,
                "scale_delta": 0.0,
                "n_matches": 0,
                "n_inliers": 0,
                "inlier_ratio": 1.0,
            }

        self._frame_counter += 1
        if (
            not force
            and self._last_result is not None
            and self.cfg.check_every_n > 1
            and ((self._frame_counter - 1) % self.cfg.check_every_n != 0)
        ):
            return dict(self._last_result)

        import cv2

        cur_raw = _to_gray(image)
        cur_gray = cv2.resize(cur_raw, (self._ref_w, self._ref_h), interpolation=cv2.INTER_AREA)

        if self._ref_des is None or len(self._ref_kp) < self.cfg.min_inliers:
            out = {
                "drifted": False,
                "status": "inconclusive_ref_low_texture",
                "reason": None,
                "shift_frac": 0.0,
                "rotation_deg": 0.0,
                "scale_delta": 0.0,
                "n_matches": 0,
                "n_inliers": 0,
                "inlier_ratio": 0.0,
            }
            self._last_result = out
            return dict(out)

        mask = None if self._use_full_frame else _static_mask((self._ref_h, self._ref_w), self.cfg.top_fraction)
        cur_kp, cur_des = self._orb.detectAndCompute(cur_gray, mask)
        if not self._use_full_frame and (not cur_kp or len(cur_kp) < self.cfg.min_keypoints_for_mismatch):
            cur_kp_full, cur_des_full = self._orb.detectAndCompute(cur_gray, None)
            if cur_kp_full and len(cur_kp_full) > len(cur_kp or ()):
                cur_kp, cur_des = cur_kp_full, cur_des_full

        cur_mean = float(cur_gray.mean())
        cur_lap = float(cv2.Laplacian(cur_gray, cv2.CV_64F).var())
        n_cur_kp = len(cur_kp) if cur_kp else 0

        if cur_des is None or n_cur_kp < self.cfg.min_inliers:
            low_vis = (
                cur_mean < self.cfg.min_brightness_for_mismatch
                or cur_lap < self.cfg.min_laplacian_for_mismatch
            )
            out = {
                "drifted": not low_vis and n_cur_kp == 0 and len(self._ref_kp) >= self.cfg.min_keypoints_for_mismatch,
                "status": "inconclusive_low_visibility" if low_vis else "low_keypoints",
                "reason": None if low_vis else "scene_mismatch",
                "shift_frac": 1.0 if not low_vis else 0.0,
                "rotation_deg": 0.0,
                "scale_delta": 0.0,
                "n_matches": 0,
                "n_inliers": 0,
                "inlier_ratio": 0.0,
            }
            self._last_result = out
            return dict(out)

        matches = sorted(self._matcher.match(self._ref_des, cur_des), key=lambda m: m.distance)
        good = [m for m in matches if m.distance <= 55][:200]
        n_matches = len(good)

        if n_matches < self.cfg.min_inliers:
            low_vis = (
                cur_mean < self.cfg.min_brightness_for_mismatch
                or cur_lap < self.cfg.min_laplacian_for_mismatch
                or n_cur_kp < self.cfg.min_keypoints_for_mismatch
            )
            drifted = not low_vis
            out = {
                "drifted": drifted,
                "status": "drifted" if drifted else "inconclusive_low_visibility",
                "reason": "scene_mismatch" if drifted else None,
                "shift_frac": 1.0 if drifted else 0.0,
                "rotation_deg": 0.0,
                "scale_delta": 0.0,
                "n_matches": n_matches,
                "n_inliers": 0,
                "inlier_ratio": 0.0,
            }
            self._last_result = out
            return dict(out)

        pts_ref = np.float32([self._ref_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts_cur = np.float32([cur_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        mat, inliers = cv2.estimateAffinePartial2D(
            pts_ref,
            pts_cur,
            method=cv2.RANSAC,
            ransacReprojThreshold=4.0,
            maxIters=1000,
            confidence=0.99,
        )
        if mat is None or inliers is None:
            low_vis = (
                cur_mean < self.cfg.min_brightness_for_mismatch
                or cur_lap < self.cfg.min_laplacian_for_mismatch
            )
            drifted = not low_vis and n_cur_kp >= self.cfg.min_keypoints_for_mismatch
            out = {
                "drifted": drifted,
                "status": "drifted" if drifted else "inconclusive_transform",
                "reason": "scene_mismatch" if drifted else None,
                "shift_frac": 1.0 if drifted else 0.0,
                "rotation_deg": 0.0,
                "scale_delta": 0.0,
                "n_matches": n_matches,
                "n_inliers": 0,
                "inlier_ratio": 0.0,
            }
            self._last_result = out
            return dict(out)

        inlier_mask = inliers.ravel().astype(bool)
        n_inliers = int(inlier_mask.sum())
        inlier_ratio = float(n_inliers) / float(max(n_matches, 1))

        # Decompose similarity matrix M = [[s*cos(t), -s*sin(t), tx], [s*sin(t), s*cos(t), ty]]
        a, b = float(mat[0, 0]), float(mat[0, 1])
        scale = math.hypot(a, b)
        scale_delta = abs(scale - 1.0)
        rotation_deg = abs(math.degrees(math.atan2(float(mat[1, 0]), a)))

        # Measure displacement at image center (handles pure rotation around non-origin cleanly)
        cx, cy = 0.5 * self._ref_w, 0.5 * self._ref_h
        tx_c = (a * cx + b * cy + float(mat[0, 2])) - cx
        ty_c = (float(mat[1, 0]) * cx + float(mat[1, 1]) * cy + float(mat[1, 2])) - cy
        shift_px = math.hypot(tx_c, ty_c)
        shift_frac = shift_px / max(self._ref_diag, 1.0)

        reason: str | None = None
        low_vis = (
            cur_mean < self.cfg.min_brightness_for_mismatch
            or cur_lap < self.cfg.min_laplacian_for_mismatch
        )
        if n_inliers < self.cfg.min_inliers or inlier_ratio < self.cfg.min_inlier_ratio:
            if not low_vis and n_cur_kp >= self.cfg.min_keypoints_for_mismatch:
                reason = "scene_mismatch"
        elif rotation_deg > self.cfg.max_rotation_deg:
            reason = "camera_rotated"
        elif scale_delta > self.cfg.max_scale_delta:
            reason = "camera_zoomed"
        elif shift_frac > self.cfg.max_shift_frac:
            reason = "camera_shifted"

        out = {
            "drifted": reason is not None,
            "status": "drifted" if reason is not None else "aligned",
            "reason": reason,
            "shift_frac": round(shift_frac, 4),
            "rotation_deg": round(rotation_deg, 2),
            "scale_delta": round(scale_delta, 4),
            "n_matches": n_matches,
            "n_inliers": n_inliers,
            "inlier_ratio": round(inlier_ratio, 4),
        }
        self._last_result = out
        return dict(out)
