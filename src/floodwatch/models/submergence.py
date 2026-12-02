"""Submergence head: object crop -> distribution over submerged fraction f in [0, 1].

Preserves 100% ``state_dict`` compatibility with shipped v1 checkpoints
(``backbone_name="yolo_cls"``, ``in_channels=3``, ``use_geom=False``) while also
supporting v2 ConvNeXt backbones (``timm``), 4-channel RGB+water-mask inputs
(``in_channels=4``), and box-geometry conditioning (``use_geom=True``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from floodwatch.config.models import pretrained_cls_weights
from floodwatch.domain.tables import GROUPS, f_bin_edges, num_bins


def yolo_cls_backbone(in_channels: int = 3):
    """Return ``(features, conv, pool)`` from the YOLO26n-cls backbone."""
    from ultralytics import YOLO

    seq = YOLO(str(pretrained_cls_weights())).model.model
    features, conv, pool = seq[:10], seq[10].conv, seq[10].pool
    if in_channels != 3:
        _widen_first_conv(features, in_channels)
    return features, conv, pool


def timm_backbone(model_name: str = "convnext_tiny", in_channels: int = 4, pretrained: bool = True):
    """Return ``(features, conv, pool, feat_dim)`` from a ``timm`` ConvNeXt/vision backbone."""
    import timm

    net = timm.create_model(model_name, pretrained=pretrained, in_chans=in_channels, num_classes=0)
    feat_dim = int(getattr(net, "num_features", 768))
    return net, nn.Identity(), nn.Identity(), feat_dim


def _widen_first_conv(module: nn.Module, in_channels: int) -> None:
    """Adjust the first Conv2d to accept ``in_channels`` (e.g. RGB + water mask)."""
    for name, child in module.named_modules():
        if isinstance(child, nn.Conv2d):
            w = child.weight.data
            new = nn.Conv2d(
                in_channels,
                child.out_channels,
                child.kernel_size,
                child.stride,
                child.padding,
                bias=child.bias is not None,
            )
            if in_channels < 3:
                new.weight.data[:] = w.mean(1, keepdim=True)
            else:
                new.weight.data[:, :3] = w
                if in_channels > 3:
                    new.weight.data[:, 3:] = w.mean(1, keepdim=True)
            if child.bias is not None:
                new.bias.data = child.bias.data.clone()
            parent = module
            parts = name.split(".")
            for p in parts[:-1]:
                parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
            last = parts[-1]
            if last.isdigit():
                parent[int(last)] = new
            else:
                setattr(parent, last, new)
            return
    raise ValueError("no Conv2d found in backbone")


class SubmergenceNet(nn.Module):
    """Backbone -> pooled feature + object-group embedding (+ optional geometry) -> bin logits."""

    def __init__(
        self,
        num_bins_: int | None = None,
        num_groups: int = len(GROUPS),
        in_channels: int = 3,
        group_dim: int = 16,
        dropout: float = 0.2,
        backbone=None,
        feat_dim: int = 1280,
        use_geom: bool = False,
        geom_dim: int = 3,
        geom_hidden: int = 16,
        backbone_name: str = "yolo_cls",
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        self.num_bins = num_bins_ or num_bins()
        self.in_channels = int(in_channels)
        self.use_geom = bool(use_geom)
        self.geom_dim = int(geom_dim)
        self.backbone_name = str(backbone_name)
        if backbone is None:
            if self.backbone_name == "yolo_cls":
                backbone = yolo_cls_backbone(self.in_channels)
            else:
                f_mod, c_mod, p_mod, feat_dim = timm_backbone(
                    self.backbone_name, self.in_channels, pretrained=pretrained_backbone
                )
                backbone = (f_mod, c_mod, p_mod)
        self.features, self.conv, self.pool = backbone
        self.group_emb = nn.Embedding(num_groups, group_dim)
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
    n: int = 4096,
    seed: int = 0,
) -> np.ndarray:
    """Sample depth ``cm = f * H`` with ``H ~ TruncNormal(h_mean, h_sd, +-3 sd)``."""
    edges = f_bin_edges() if edges is None else np.asarray(edges, dtype=np.float64)
    p = _as2d(probs)
    p = p / np.maximum(p.sum(1, keepdims=True), 1e-12)
    rng = np.random.default_rng(seed)
    out = np.empty((len(p), len(qs)), dtype=np.float64)
    for i in range(len(p)):
        k = rng.choice(len(p[i]), size=n, p=p[i])
        f = rng.uniform(edges[k], edges[k + 1])
        h = np.clip(rng.normal(h_mean, h_sd, size=n), h_mean - 3 * h_sd, h_mean + 3 * h_sd)
        out[i] = np.quantile(f * h, qs)
    return out


def export_submergence_onnx(
    model: SubmergenceNet,
    out_path: str | Path,
    *,
    size: int = 224,
    opset: int = 17,
) -> Path:
    """Export ``SubmergenceNet`` (RGB/RGBM + optional geometry) to ONNX for TensorRT deployment."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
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
    torch.onnx.export(
        m,
        inputs,
        str(target),
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dyn,
        opset_version=opset,
    )
    return target
