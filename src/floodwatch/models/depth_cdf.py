"""Deterministic analytical CDF for depth ``Z = f * H`` (golden reference for C++ SIMD / CUDA K6).

Replaces stochastic Monte Carlo sampling (``n=4096``) with an exact, cached
basis matrix ``M[k, j] = P(U_k * H <= z_j)`` computed via Gauss-Legendre
quadrature on the smooth active sub-interval of each piecewise-uniform bin
``U_k ~ Uniform(e_k, e_{k+1})`` and truncated normal height prior
``H ~ TruncNormal(mu, sigma; [max(1e-6, mu - 3*sigma), mu + 3*sigma])``.

At inference time, computing the full 256-point depth CDF for any batch of
objects is a single matrix-vector multiply ``cdf = probs @ basis``, making it
100% deterministic, ~100x faster than Monte Carlo, and directly portable to
C++20 SIMD / CUDA kernels.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache

import numpy as np

DEFAULT_GRID_SIZE: int = 256
DEFAULT_MAX_CM: float = 250.0
DEFAULT_QUAD_POINTS: int = 8

# Precomputed Gauss-Legendre nodes & weights on [-1, 1].
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(DEFAULT_QUAD_POINTS)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_ERF_UFUNC = np.frompyfunc(math.erf, 1, 1)


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    """Standard normal CDF Phi(x) in float64 using exact ``math.erf``."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return np.empty_like(arr)
    erf_vals = np.asarray(_ERF_UFUNC(arr * _INV_SQRT2), dtype=np.float64)
    return 0.5 * (1.0 + erf_vals)


def _trunc_normal_cdf(x: np.ndarray, h_mean: float, h_sd: float, h_lo: float, h_hi: float) -> np.ndarray:
    """CDF of ``TruncNormal(h_mean, h_sd; [h_lo, h_hi])`` evaluated on ``x``."""
    if h_sd <= 0.0:
        return (x >= h_mean).astype(np.float64)
    phi_lo = 0.5 * (1.0 + math.erf(((h_lo - h_mean) / h_sd) * _INV_SQRT2))
    phi_hi = 0.5 * (1.0 + math.erf(((h_hi - h_mean) / h_sd) * _INV_SQRT2))
    denom = max(phi_hi - phi_lo, 1e-12)
    z = (x - h_mean) / h_sd
    val = (_normal_cdf(z) - phi_lo) / denom
    out = np.clip(val, 0.0, 1.0)
    out = np.where(x <= h_lo, 0.0, out)
    out = np.where(x >= h_hi, 1.0, out)
    return out


def height_bounds(h_mean: float, h_sd: float, n_sd: float = 3.0) -> tuple[float, float]:
    """Return ``(h_lo, h_hi)`` support bounds for ``TruncNormal(h_mean, h_sd)``."""
    mean = max(float(h_mean), 1e-6)
    sd = max(float(h_sd), 0.0)
    h_lo = max(1e-6, mean - n_sd * sd)
    h_hi = max(h_lo, mean + n_sd * sd)
    return h_lo, h_hi


def resolve_grid_max_cm(h_mean: float, h_sd: float, max_cm: float | None = None) -> float:
    """Choose upper depth grid bound >= ``DEFAULT_MAX_CM`` and >= ``h_mean + 3 * h_sd``."""
    _, h_hi = height_bounds(h_mean, h_sd)
    if max_cm is not None:
        return max(float(max_cm), h_hi)
    return max(DEFAULT_MAX_CM, float(h_hi))


@lru_cache(maxsize=256)
def _cached_cdf_basis(
    h_mean: float,
    h_sd: float,
    edges_tuple: tuple[float, ...],
    z_max: float,
    grid_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    edges = np.asarray(edges_tuple, dtype=np.float64)
    a = edges[:-1, None]  # (K, 1)
    b = edges[1:, None]  # (K, 1)
    width = np.maximum(b - a, 1e-12)
    z_grid = np.linspace(0.0, float(z_max), int(grid_size), dtype=np.float64)
    z = z_grid[None, :]  # (1, G)

    h_lo, h_hi = height_bounds(h_mean, h_sd)

    # Analytical decomposition of P(U_k * H <= z) = (1/(b-a)) * integral_a^b F_H(z / f) df:
    # - On [a, min(b, z / h_hi)]: z / f >= h_hi => F_H(z / f) == 1 identically.
    # - On [max(a, z / h_lo), b]: z / f <= h_lo => F_H(z / f) == 0 identically.
    # - Only on [f_l, f_r] = [max(a, z / h_hi), min(b, z / h_lo)] is F_H strictly in (0, 1).
    f1 = z / h_hi
    f2 = z / h_lo

    flat_one = np.clip(np.minimum(b, f1) - a, 0.0, None)
    f_l = np.maximum(a, f1)
    f_r = np.minimum(b, f2)
    span = f_r - f_l
    active = (span > 1e-12) & (z > 0.0)

    active_integral = np.zeros((len(edges) - 1, len(z_grid)), dtype=np.float64)
    if np.any(active):
        if h_sd <= 0.0:
            # Point mass H = h_mean: f1 == f2 == z / h_mean, so span == 0 and flat_one is exact.
            pass
        else:
            fl_act = f_l[active][:, None]
            fr_act = f_r[active][:, None]
            z_act = np.broadcast_to(z, active.shape)[active][:, None]
            mid = 0.5 * (fl_act + fr_act)
            half = 0.5 * (fr_act - fl_act)
            f_nodes = np.maximum(mid + half * _GL_NODES[None, :], 1e-12)
            fh_vals = _trunc_normal_cdf(z_act / f_nodes, h_mean, h_sd, h_lo, h_hi)
            active_integral[active] = (half[:, 0] * (fh_vals @ _GL_WEIGHTS))

    basis = np.clip((flat_one + active_integral) / width, 0.0, 1.0)
    basis[:, 0] = 0.0
    basis = np.maximum.accumulate(basis, axis=1)
    basis.setflags(write=False)
    z_grid.setflags(write=False)
    return basis, z_grid


def build_cdf_basis(
    h_mean: float,
    h_sd: float,
    edges: Sequence[float] | np.ndarray,
    *,
    z_max: float | None = None,
    grid_size: int = DEFAULT_GRID_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached ``(basis[K, G], z_grid[G])`` where ``basis[k, j] = P(U_k * H <= z_grid[j])``."""
    edges_arr = np.asarray(edges, dtype=np.float64)
    edges_tuple = tuple(edges_arr.tolist())
    resolved_max = resolve_grid_max_cm(h_mean, h_sd, z_max)
    return _cached_cdf_basis(float(h_mean), float(h_sd), edges_tuple, float(resolved_max), int(grid_size))


def invert_cdf_quantiles(cdf: np.ndarray, z_grid: np.ndarray, qs: Sequence[float]) -> np.ndarray:
    """Invert 1D or 2D monotone CDF array(s) at quantile levels ``qs`` via plateau-safe midpoint interpolation."""
    q_arr = np.asarray(qs, dtype=np.float64)
    q_lo = np.maximum(q_arr - 1e-9, 0.0)
    q_hi = np.minimum(q_arr + 1e-9, 1.0)
    c = np.asarray(cdf, dtype=np.float64)
    if c.ndim == 1:
        return 0.5 * (np.interp(q_lo, c, z_grid) + np.interp(q_hi, c, z_grid))
    out = np.empty((c.shape[0], len(q_arr)), dtype=np.float64)
    for i in range(c.shape[0]):
        ci = c[i]
        out[i] = 0.5 * (np.interp(q_lo, ci, z_grid) + np.interp(q_hi, ci, z_grid))
    return out


def analytical_cm_cdf(
    probs: np.ndarray | Sequence[float],
    h_mean: float,
    h_sd: float,
    edges: Sequence[float] | np.ndarray,
    *,
    z_max: float | None = None,
    grid_size: int = DEFAULT_GRID_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact depth CDF ``P(f * H <= z)`` on a fixed ``grid_size`` cm grid."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim == 1:
        p = p[None, :]
    p = np.maximum(p, 0.0)
    p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    basis, z_grid = build_cdf_basis(h_mean, h_sd, edges, z_max=z_max, grid_size=grid_size)
    # Basis rows are already monotone in [0, 1] and p >= 0 sums to 1, so p @ basis is monotone in [0, 1].
    cdf = p @ basis
    return cdf, z_grid


def analytical_cm_quantiles(
    probs: np.ndarray | Sequence[float],
    h_mean: float,
    h_sd: float,
    qs: Sequence[float] = (0.1, 0.5, 0.9),
    edges: Sequence[float] | np.ndarray | None = None,
    *,
    z_max: float | None = None,
    grid_size: int = DEFAULT_GRID_SIZE,
) -> np.ndarray:
    """Deterministic analytical quantiles of ``cm = f * H`` on a fixed ``grid_size`` cm grid."""
    if edges is None:
        from floodwatch.domain.tables import f_bin_edges

        edges = f_bin_edges()
    cdf, z_grid = analytical_cm_cdf(probs, h_mean, h_sd, edges, z_max=z_max, grid_size=grid_size)
    return invert_cdf_quantiles(cdf, z_grid, qs)


def analytical_mixture_quantiles(
    probs_list: Sequence[np.ndarray | Sequence[float]],
    height_priors: Sequence[tuple[float, float]],
    weights: Sequence[float] | np.ndarray,
    at: Sequence[float],
    edges: Sequence[float] | np.ndarray,
    *,
    grid_size: int = DEFAULT_GRID_SIZE,
) -> np.ndarray:
    """Exact weighted-mixture quantiles across multiple objects on one shared ``grid_size`` cm grid."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-12)
    z_max = max(resolve_grid_max_cm(mu, sd) for mu, sd in height_priors)
    cdf_mix = np.zeros(int(grid_size), dtype=np.float64)
    z_grid: np.ndarray | None = None
    for wi, probs, (mu, sd) in zip(w, probs_list, height_priors):
        cdf_i, z_grid = analytical_cm_cdf(probs, mu, sd, edges, z_max=z_max, grid_size=grid_size)
        cdf_mix += float(wi) * cdf_i[0]
    assert z_grid is not None
    cdf_mix = np.maximum.accumulate(np.clip(cdf_mix, 0.0, 1.0))
    return invert_cdf_quantiles(cdf_mix, z_grid, at)
