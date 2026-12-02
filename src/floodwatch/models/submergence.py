"""Submergence head (v2): timm vision backbone -> distribution over submerged fraction f in [0, 1].

Supports 3-channel RGB or 4-channel RGB+water-mask (``RGBM``) inputs, dynamic
group counts loaded from ``configs/object_tables.json``, optional 3D/5D box
geometry conditioning, and deterministic analytical depth quantiles.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from floodwatch.domain.tables import ObjectTables, f_bin_edges
from floodwatch.models.depth_cdf import DEFAULT_GRID_SIZE, analytical_cm_quantiles
from floodwatch.models.export import export_single_file_onnx


def timm_backbone(model_name: str = "convnext_atto", in_channels: int = 4, pretrained: bool = True):
    """Return ``(features, conv, pool, feat_dim)`` from a ``timm`` vision backbone."""
    import timm

    net = timm.create_model(model_name, pretrained=pretrained, in_chans=in_channels, num_classes=0)
    feat_dim = int(getattr(net, "num_features", 768))
    return net, nn.Identity(), nn.Identity(), feat_dim


class SubmergenceNet(nn.Module):
    """Backbone -> pooled feature + object-group embedding (+ optional geometry) -> bin logits."""

    def __init__(
        self,
        num_bins_: int | None = None,
        num_groups: int | None = None,
        in_channels: int = 4,
        group_dim: int = 16,
        dropout: float = 0.2,
        backbone=None,
        feat_dim: int = 1280,
        use_geom: bool = False,
        geom_dim: int = 3,
        geom_hidden: int = 16,
        backbone_name: str = "convnext_atto",
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        tbl = ObjectTables.from_json() if (num_bins_ is None or num_groups is None) else None
        self.num_bins = int(num_bins_ if num_bins_ is not None else tbl.num_bins)
        self.num_groups = int(num_groups if num_groups is not None else tbl.num_groups)
        self.in_channels = int(in_channels)
        self.use_geom = bool(use_geom)
        self.geom_dim = int(geom_dim)
        self.backbone_name = str(backbone_name)
        if backbone is None:
            if self.backbone_name == "yolo_cls":
                raise ValueError("Legacy v1 backbone 'yolo_cls' has been removed; use a v2 timm backbone (e.g. 'convnext_atto').")
            f_mod, c_mod, p_mod, feat_dim = timm_backbone(
                self.backbone_name, self.in_channels, pretrained=pretrained_backbone
            )
            backbone = (f_mod, c_mod, p_mod)
        self.features, self.conv, self.pool = backbone
        self.group_emb = nn.Embedding(self.num_groups, group_dim)
        self.drop = nn.Dropout(dropout)
        total_dim = feat_dim + group_dim
        if self.use_geom:
            self.geom_mlp = nn.Sequential(
                nn.Linear(geom_dim, geom_hidden),
                nn.SiLU(),
            )
            total_dim += geom_hidden
        else:
            self.geom_mlp = None
        self.head = nn.Linear(total_dim, self.num_bins)

    def forward(
        self,
        x: torch.Tensor,
        group: torch.Tensor,
        geom: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.pool(self.conv(self.features(x))).flatten(1)
        parts = [h, self.group_emb(group)]
        if self.geom_mlp is not None:
            if geom is None:
                geom = torch.zeros((x.shape[0], self.geom_dim), device=x.device, dtype=h.dtype)
            parts.append(self.geom_mlp(geom.to(device=x.device, dtype=h.dtype)))
        return self.head(self.drop(torch.cat(parts, 1)))


def interval_overlap_weights(
    f_lo: torch.Tensor,
    f_hi: torch.Tensor,
    edges: torch.Tensor,
    min_width: float = 0.02,
) -> torch.Tensor:
    """Overlap of bin ``k`` with label interval ``[f_lo, f_hi]``, normalised by ``min(bin_w, label_w)``."""
    f_lo, f_hi = f_lo.float(), f_hi.float()
    narrow = (f_hi - f_lo) < min_width
    mid = 0.5 * (f_lo + f_hi)
    f_lo = torch.where(narrow, (mid - 0.5 * min_width).clamp(0.0, 1.0), f_lo)
    f_hi = torch.where(narrow, (mid + 0.5 * min_width).clamp(0.0, 1.0), f_hi)
    lo, hi = edges[:-1], edges[1:]
    ov = (torch.minimum(f_hi[:, None], hi[None]) - torch.maximum(f_lo[:, None], lo[None])).clamp(min=0.0)
    denom = torch.minimum((hi - lo)[None], (f_hi - f_lo)[:, None]).clamp_min(1e-9)
    return (ov / denom).clamp(max=1.0)


def interval_nll(
    logits: torch.Tensor,
    f_lo: torch.Tensor,
    f_hi: torch.Tensor,
    edges: torch.Tensor,
    weight: torch.Tensor | None = None,
    ordinal_weight: float = 0.0,
    undercall_weight: float = 0.0,
    min_width: float = 0.02,
    reduction: str = "mean",
) -> torch.Tensor:
    """Interval-censored NLL + optional ordinal L1 + optional asymmetric under-call penalty."""
    edges = edges.to(logits.device, logits.dtype)
    w = interval_overlap_weights(f_lo.to(logits.device), f_hi.to(logits.device), edges, min_width).to(logits.dtype)
    logp = F.log_softmax(logits, dim=-1)
    ll = torch.logsumexp(logp + torch.log(w.clamp_min(1e-12)), dim=-1)
    loss = -ll
    if ordinal_weight > 0.0 or undercall_weight > 0.0:
        mids = 0.5 * (edges[:-1] + edges[1:])
        ef = (logp.exp() * mids).sum(-1)
        lo, hi = f_lo.to(logits.device, logits.dtype), f_hi.to(logits.device, logits.dtype)
        under = F.relu(lo - ef)
        over = F.relu(ef - hi)
        if ordinal_weight > 0.0:
            loss = loss + ordinal_weight * (under + over)
        if undercall_weight > 0.0:
            loss = loss + undercall_weight * under
    if weight is not None:
        loss = loss * weight.to(loss.device, loss.dtype)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    if weight is not None:
        return loss.sum() / weight.sum().clamp_min(1e-8).to(loss.device, loss.dtype)
    return loss.mean()


def _as2d(probs) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    return p[None] if p.ndim == 1 else p


def expected_fraction(probs, edges=None) -> np.ndarray:
    edges = f_bin_edges() if edges is None else np.asarray(edges, dtype=np.float64)
    mids = 0.5 * (edges[:-1] + edges[1:])
    return _as2d(probs) @ mids


def fraction_quantiles(probs, qs=(0.1, 0.5, 0.9), edges=None) -> np.ndarray:
    edges = f_bin_edges() if edges is None else np.asarray(edges, dtype=np.float64)
    p = _as2d(probs)
    p = p / np.maximum(p.sum(1, keepdims=True), 1e-12)
    cdf = np.concatenate([np.zeros((len(p), 1)), np.cumsum(p, 1)], 1)
    out = np.empty((len(p), len(qs)), dtype=np.float64)
    for i in range(len(p)):
        out[i] = np.interp(qs, cdf[i], edges)
    return out


def cm_quantiles(
    probs,
    h_mean: float,
    h_sd: float,
    qs=(0.1, 0.5, 0.9),
    edges=None,
    *,
    grid_size: int = DEFAULT_GRID_SIZE,
    z_max: float | None = None,
) -> np.ndarray:
    """Deterministic analytical depth quantiles for ``cm = f * H``, ``H ~ TruncNormal(h_mean, h_sd, +-3 sd)``."""
    return analytical_cm_quantiles(
        probs,
        h_mean,
        h_sd,
        qs=qs,
        edges=edges,
        z_max=z_max,
        grid_size=grid_size,
    )


def export_submergence_onnx(
    model: SubmergenceNet,
    out_path: str | Path,
    *,
    size: int = 224,
    opset: int = 17,
) -> Path:
    """Export ``SubmergenceNet`` (RGB/RGBM + optional geometry) to ONNX for TensorRT deployment."""
    m = model.eval().cpu()
    x = torch.zeros((1, m.in_channels, int(size), int(size)), dtype=torch.float32)
    g = torch.zeros((1,), dtype=torch.long)
    if m.use_geom:
        geom = torch.zeros((1, m.geom_dim), dtype=torch.float32)
        inputs: tuple[torch.Tensor, ...] = (x, g, geom)
        input_names = ["crops", "groups", "geom"]
        dyn = {"crops": {0: "batch"}, "groups": {0: "batch"}, "geom": {0: "batch"}, "logits": {0: "batch"}}
    else:
        inputs = (x, g)
        input_names = ["crops", "groups"]
        dyn = {"crops": {0: "batch"}, "groups": {0: "batch"}, "logits": {0: "batch"}}
    return export_single_file_onnx(
        m,
        inputs,
        out_path,
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dyn,
        opset=opset,
    )
