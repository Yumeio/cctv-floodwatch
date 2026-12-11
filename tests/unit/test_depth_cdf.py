"""Unit & Monte-Carlo parity tests for deterministic analytical depth CDF (Phase 3)."""

from __future__ import annotations

import numpy as np
import pytest

from floodwatch.domain.tables import ObjectTables
from floodwatch.models.depth_cdf import (
    DEFAULT_GRID_SIZE,
    analytical_cm_cdf,
    analytical_cm_quantiles,
    analytical_mixture_quantiles,
    build_cdf_basis,
)
from floodwatch.models.submergence import cm_quantiles
from floodwatch.runtime.fusion import GRID, fuse, load_config, mixture_quantiles


def _mc_reference(
    probs: np.ndarray,
    h_mean: float,
    h_sd: float,
    qs: tuple[float, ...],
    edges: np.ndarray,
    n: int = 200_000,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = np.asarray(probs, dtype=np.float64)
    p = p / p.sum()
    k = rng.choice(len(p), size=n, p=p)
    f = rng.uniform(edges[k], edges[k + 1])
    h_lo, h_hi = max(1e-6, h_mean - 3.0 * h_sd), h_mean + 3.0 * h_sd
    h = np.clip(rng.normal(h_mean, h_sd, size=n), h_lo, h_hi)
    return np.quantile(f * h, qs)


@pytest.mark.parametrize(
    ("group", "probs_kind"),
    [
        ("person", "mid"),
        ("person", "shallow"),
        ("car", "bimodal"),
        ("twowheel", "uniform"),
        ("large", "deep"),
    ],
)
def test_analytical_cm_quantiles_matches_large_monte_carlo(group: str, probs_kind: str):
    tbl = ObjectTables.from_json()
    edges = tbl.edges
    k = tbl.num_bins
    h_mean, h_sd = tbl.height_prior(group)

    if probs_kind == "mid":
        mids = 0.5 * (edges[:-1] + edges[1:])
        logits = -((mids - 0.35) ** 2) / 0.01
        p = np.exp(logits - logits.max())
    elif probs_kind == "shallow":
        p = np.zeros(k, dtype=np.float64)
        p[0], p[1], p[2] = 0.5, 0.35, 0.15
    elif probs_kind == "bimodal":
        p = np.zeros(k, dtype=np.float64)
        p[3], p[4], p[11], p[12] = 0.20, 0.20, 0.30, 0.30
    elif probs_kind == "uniform":
        p = np.ones(k, dtype=np.float64)
    else:  # deep
        p = np.zeros(k, dtype=np.float64)
        p[-3], p[-2], p[-1] = 0.2, 0.4, 0.4
    p /= p.sum()

    qs = (0.10, 0.50, 0.90)
    ana = cm_quantiles(p, h_mean, h_sd, qs=qs, edges=edges)[0]
    mc = _mc_reference(p, h_mean, h_sd, qs=qs, edges=edges, n=250_000)

    # Exact determinism across repeated invocations.
    ana2 = cm_quantiles(p, h_mean, h_sd, qs=qs, edges=edges)[0]
    assert np.array_equal(ana, ana2)
    assert ana[0] <= ana[1] <= ana[2]

    # Tight parity against high-sample Monte Carlo (even for large vehicles > 250 cm).
    tol_cm = 1.8 if group == "large" else 1.0
    assert np.allclose(ana, mc, atol=tol_cm), f"{group}/{probs_kind}: ana={ana} vs mc={mc}"


def test_analytical_cdf_edge_cases_and_basis_properties():
    tbl = ObjectTables.from_json()
    basis, z_grid = build_cdf_basis(168.0, 9.0, tbl.edges)
    assert basis.shape == (tbl.num_bins, DEFAULT_GRID_SIZE)
    assert z_grid.shape == (DEFAULT_GRID_SIZE,)
    assert float(z_grid[0]) == 0.0 and float(z_grid[-1]) == 250.0
    assert np.all(basis[:, 0] == 0.0)
    assert np.allclose(basis[:, -1], 1.0)
    assert np.all(np.diff(basis, axis=1) >= -1e-12)

    # Zero-SD height prior (point mass H = 100 cm) -> exact linear CDF on uniform bin [0.25, 0.50].
    p = np.zeros(tbl.num_bins, dtype=np.float64)
    # Edges 7..11 span [0.25, 0.50] across 4 equal bins of width 0.0625.
    p[7:11] = 0.25
    q = analytical_cm_quantiles(p, 100.0, 0.0, qs=(0.1, 0.5, 0.9), edges=tbl.edges)[0]
    assert abs(q[0] - 27.5) < 0.6
    assert abs(q[1] - 37.5) < 0.6
    assert abs(q[2] - 47.5) < 0.6

    # Large vehicle prior extends grid beyond 250 cm so deep vehicles are never clipped.
    _, z_large = build_cdf_basis(300.0, 45.0, tbl.edges)
    assert float(z_large[-1]) >= 435.0
    cdf_l, _ = analytical_cm_cdf(np.eye(tbl.num_bins)[-1], 300.0, 45.0, tbl.edges)
    assert float(cdf_l[0, -1]) == 1.0


def test_analytical_mixture_fusion_and_grid_256():
    assert GRID == 256
    tbl = ObjectTables.from_json()
    cfg = load_config()
    levels = tuple(cfg["quantile_levels"])

    p1 = np.zeros(tbl.num_bins, dtype=np.float64)
    p1[5] = 1.0  # f in [0.125, 0.1875] on person (168 cm) -> ~26 cm
    p2 = np.zeros(tbl.num_bins, dtype=np.float64)
    p2[8] = 1.0  # f in [0.3125, 0.375] on car (150 cm) -> ~52 cm

    q1 = cm_quantiles(p1, 168.0, 9.0, levels, tbl.edges)[0]
    q2 = cm_quantiles(p2, 150.0, 15.0, levels, tbl.edges)[0]

    ev_ana = [
        {"group": "person", "cls": "person", "box": [100, 100, 160, 260], "conf": 0.9, "q_cm": q1.tolist(), "probs": p1, "h_prior": (168.0, 9.0)},
        {"group": "car", "cls": "car", "box": [220, 120, 360, 260], "conf": 0.9, "q_cm": q2.tolist(), "probs": p2, "h_prior": (150.0, 15.0)},
    ]
    ev_q_only = [{k: v for k, v in e.items() if k not in ("probs", "h_prior")} for e in ev_ana]

    f_ana = fuse(ev_ana, (360, 480), cfg, tables=tbl)
    f_q = fuse(ev_q_only, (360, 480), cfg, tables=tbl)
    assert f_ana is not None and f_q is not None
    assert abs(f_ana["estimate_cm"] - f_q["estimate_cm"]) < 2.0
    assert f_ana["interval_cm"][0] <= f_ana["estimate_cm"] <= f_ana["interval_cm"][1]

    # Direct analytical_mixture_quantiles parity against 250k Monte Carlo mixture & q_cm mixture.
    direct = analytical_mixture_quantiles([p1, p2], [(168.0, 9.0), (150.0, 15.0)], [0.5, 0.5], (0.1, 0.5, 0.9), tbl.edges)
    rng = np.random.default_rng(7)
    n_half = 125_000
    f1 = rng.uniform(tbl.edges[5], tbl.edges[6], size=n_half)
    h1 = np.clip(rng.normal(168.0, 9.0, size=n_half), 168.0 - 27.0, 168.0 + 27.0)
    f2 = rng.uniform(tbl.edges[8], tbl.edges[9], size=n_half)
    h2 = np.clip(rng.normal(150.0, 15.0, size=n_half), 150.0 - 45.0, 150.0 + 45.0)
    mc_mix = np.quantile(np.concatenate([f1 * h1, f2 * h2]), (0.1, 0.5, 0.9))
    assert np.allclose(direct, mc_mix, atol=0.8)

    mq = mixture_quantiles(np.vstack([q1, q2]), np.array([0.5, 0.5]), levels, (0.1, 0.5, 0.9))
    assert np.allclose(direct, mq, atol=2.0)
