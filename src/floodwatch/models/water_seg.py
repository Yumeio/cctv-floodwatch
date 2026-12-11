"""Multi-task SegFormer water segmentation + scene presence architecture (v1 model).

Sharing one global-attention backbone prevents presence/water contradictions
(such as high presence on bone-dry roads or missed night floods when water is
clearly segmented) and halves inference pass count relative to two separate models.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from floodwatch.models.export import export_single_file_onnx

DEFAULT_SEGFORMER_ID = "nvidia/mit-b2"


class _SegFormerBackboneAdapter(nn.Module):
    """Wraps HuggingFace ``SegformerForSemanticSegmentation`` to expose ``(logits_hw, pooled_feat)``."""

    def __init__(
        self,
        pretrained_id: str = DEFAULT_SEGFORMER_ID,
        pretrained: bool = True,
        segformer_config: dict | None = None,
    ):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                pretrained_id,
                num_labels=1,
                ignore_mismatched_sizes=True,
                output_hidden_states=True,
            )
        else:
            if segformer_config is not None:
                cfg = SegformerConfig(**segformer_config)
            elif "/" in pretrained_id:
                cfg = SegformerConfig.from_pretrained(pretrained_id)
            else:
                cfg = SegformerConfig()
            cfg.num_labels = 1
            cfg.output_hidden_states = True
            self.model = SegformerForSemanticSegmentation(cfg)
        hidden_sizes = list(getattr(self.model.config, "hidden_sizes", [64, 128, 320, 512]))
        self.embed_dim = int(hidden_sizes[-1])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model(pixel_values=x, output_hidden_states=True)
        seg_logits = F.interpolate(out.logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        last_feat = out.hidden_states[-1]
        if last_feat.ndim == 4:
            pooled = last_feat.mean(dim=(-2, -1))
        else:
            pooled = last_feat.mean(dim=1)
        return seg_logits, pooled


class WaterPresenceNet(nn.Module):
    """Multi-task water mask + scene presence model.

    Returns ``(water_logits [B, 1, H, W], presence_logit [B])``.
    Accepts an injectable ``encoder`` returning ``(water_logits, pooled_feat)`` so
    unit tests run without HuggingFace weights or network access.
    """

    def __init__(
        self,
        pretrained_id: str = DEFAULT_SEGFORMER_ID,
        *,
        pretrained: bool = True,
        dropout: float = 0.2,
        encoder: nn.Module | None = None,
        embed_dim: int | None = None,
        segformer_config: dict | None = None,
        detach_seg_for_presence: bool = False,
    ):
        super().__init__()
        self.pretrained_id = pretrained_id
        self.detach_seg_for_presence = bool(detach_seg_for_presence)
        if encoder is None:
            encoder = _SegFormerBackboneAdapter(
                pretrained_id,
                pretrained=pretrained,
                segformer_config=segformer_config,
            )
            embed_dim = encoder.embed_dim
        self.encoder = encoder
        dim = int(embed_dim if embed_dim is not None else getattr(encoder, "embed_dim", 512))
        self.presence_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim + 2, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        water_logits, pooled = self.encoder(x)
        if water_logits.shape[-2:] != x.shape[-2:]:
            water_logits = F.interpolate(water_logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        probs = torch.sigmoid(water_logits.detach() if self.detach_seg_for_presence else water_logits)
        water_mean = probs.mean(dim=(-3, -2, -1), keepdim=False).unsqueeze(-1)
        water_max = probs.amax(dim=(-3, -2, -1), keepdim=False).unsqueeze(-1)
        feat = torch.cat([pooled, water_mean, water_max], dim=-1)
        presence_logit = self.presence_head(feat).squeeze(-1)
        return water_logits, presence_logit


def buffer_iou_np(y_true: np.ndarray, y_pred: np.ndarray, buffer_px: int = 5) -> float:
    """Boundary-focused IoU within ``buffer_px`` around Canny mask edges (ODU paper metric, vectorized)."""
    import cv2

    gt = (np.asarray(y_true) > 0.5).astype(np.uint8)
    pr = (np.asarray(y_pred) > 0.5).astype(np.uint8)
    k = max(1, int(buffer_px)) * 2 + 1
    kernel = np.ones((k, k), dtype=np.uint8)

    gt_edges = cv2.Canny(gt * 255, 50, 150)
    pr_edges = cv2.Canny(pr * 255, 50, 150)
    gt_buf = (cv2.dilate(gt_edges, kernel, iterations=1) > 0) & (gt > 0)
    pr_buf = (cv2.dilate(pr_edges, kernel, iterations=1) > 0) & (pr > 0)

    inter = float(np.logical_and(gt_buf, pr_buf).sum())
    union = float(np.logical_or(gt_buf, pr_buf).sum())
    if union <= 0.0:
        return 1.0 if (gt.sum() == 0 and pr.sum() == 0) else 0.0
    return float((inter + 1e-12) / (union + 1e-12))


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(-2, -1))
    denom = probs.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
    loss = 1.0 - (2.0 * inter + eps) / (denom + eps)
    return loss.mean()


def boundary_weight_map(target: torch.Tensor, kernel_size: int = 5, edge_weight: float = 2.0) -> torch.Tensor:
    """Upweight pixels near the waterline / mask boundary so thin waterlines stay sharp."""
    pad = kernel_size // 2
    dilated = F.max_pool2d(target, kernel_size=kernel_size, stride=1, padding=pad)
    eroded = -F.max_pool2d(-target, kernel_size=kernel_size, stride=1, padding=pad)
    boundary = (dilated - eroded).clamp(0.0, 1.0)
    return 1.0 + edge_weight * boundary


def water_presence_loss(
    water_logits: torch.Tensor,
    presence_logit: torch.Tensor,
    mask_target: torch.Tensor,
    presence_target: torch.Tensor,
    *,
    has_mask: torch.Tensor | None = None,
    has_presence: torch.Tensor | None = None,
    bce_weight: float = 1.0,
    dice_weight: float = 1.0,
    presence_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined segmentation (boundary-weighted BCE + Dice) and masked presence BCE loss."""
    mask_t = mask_target.float()
    if mask_t.ndim == 3:
        mask_t = mask_t.unsqueeze(1)
    if has_mask is None:
        has_mask_b = torch.ones(water_logits.shape[0], dtype=torch.bool, device=water_logits.device)
    else:
        has_mask_b = has_mask.bool()
    if has_presence is None:
        has_pres_b = torch.ones(presence_logit.shape[0], dtype=torch.bool, device=presence_logit.device)
    else:
        has_pres_b = has_presence.bool()

    seg_loss = torch.zeros((), device=water_logits.device, dtype=water_logits.dtype)
    if has_mask_b.any():
        wl = water_logits[has_mask_b]
        mt = mask_t[has_mask_b]
        bw = boundary_weight_map(mt)
        bce = (F.binary_cross_entropy_with_logits(wl, mt, reduction="none") * bw).mean()
        dsc = dice_loss(wl, mt)
        seg_loss = bce_weight * bce + dice_weight * dsc

    pres_loss = torch.zeros((), device=presence_logit.device, dtype=presence_logit.dtype)
    if has_pres_b.any():
        pres_loss = F.binary_cross_entropy_with_logits(
            presence_logit[has_pres_b], presence_target[has_pres_b].float()
        )
    total = seg_loss + presence_weight * pres_loss
    return total, {
        "loss": float(total.detach().item()),
        "seg_loss": float(seg_loss.detach().item()),
        "presence_loss": float(pres_loss.detach().item()),
    }


def export_water_presence_onnx(
    model: WaterPresenceNet,
    out_path: str | Path,
    *,
    input_size: tuple[int, int] = (512, 512),
    opset: int = 17,
    static_batch: bool = False,
) -> Path:
    dummy = torch.zeros((1, 3, int(input_size[1]), int(input_size[0])), dtype=torch.float32)
    dyn = (
        None
        if static_batch
        else {"images": {0: "batch"}, "water_logits": {0: "batch"}, "presence_logit": {0: "batch"}}
    )
    return export_single_file_onnx(
        model,
        dummy,
        out_path,
        input_names=["images"],
        output_names=["water_logits", "presence_logit"],
        dynamic_axes=dyn,
        opset=opset,
    )


def is_segformer_checkpoint(weights: str | Path) -> bool:
    """Return True when ``weights`` is a saved ``WaterPresenceNet`` SegFormer checkpoint."""
    ck = torch.load(Path(weights), map_location="cpu", weights_only=False)
    return (
        isinstance(ck, dict)
        and "model" in ck
        and isinstance(ck.get("config"), dict)
        and "segformer_config" in ck["config"]
    )


def infer_water_presence(
    model: WaterPresenceNet,
    batch_tensor: torch.Tensor,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Convenience inference helper returning ``(masks[B,H,W], presence_probs[B])``."""
    with torch.no_grad():
        wl, pl = model(batch_tensor)
        masks = (torch.sigmoid(wl[:, 0]) >= threshold).cpu().numpy().astype("uint8")
        pres = torch.sigmoid(pl).cpu().numpy().astype("float32")
    return masks, pres
