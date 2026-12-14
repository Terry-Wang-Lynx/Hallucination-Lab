"""Self-contained T4c r3 pre-registered FP32 finite-difference verification protocol.

Implements the frozen T4c r3 statistical and numerical protocol without any JAX or
AlphaFold 3 runtime dependency so that both CPU analytic unit tests and real-AF3
GPU integration tests execute the exact same calibration, freeze, holdout, and
negative-control logic.

Key protocol properties:
- Pure-forward calibration on fixed ``(theta0, model_rng_key, params, atoms, msa_sampling)``
  across the pre-registered step grid ``(0.1, 0.03, 0.01, 0.003, 0.001)``, with
  12 orthonormal calibration directions and 12 strictly orthogonal holdout directions.
- FP32 endpoints are retained in host FP64 to compute ``h_eff``, actual perturbation
  direction ``q = (theta+ - theta-) / (2 * h_eff)``, midpoint ``m = (theta+ + theta-) / 2``,
  direction error, midpoint offset, Gram matrix, and spectral norm (does NOT claim to
  eliminate midpoint offset).
- Empirical noise scale ``s_f`` is the max of the scaled RMS differences from the two
  small-h pairs ``(0.01, 0.003)`` and ``(0.003, 0.001)`` (does NOT claim independent
  samples, exact variance, or degrees of freedom).
- Empirical curvature coefficient ``C`` is the max over directions of
  ``(|D(0.1) - D(0.03)| + n(0.1) + n(0.03)) / (0.1^2 - 0.03^2)`` (never subtracts noise
  or clamps to zero).
- Absolute residual budget ``E(h) = 3.0 * (n(h) + C * h^2)`` with ceiling ``0.005``.
- Forward scale estimate ``S(h) = max(||D||_2 - sqrt(K) * E(h), 0) / spectral_norm(Q)``
  (empirical scale estimate under the error model, NOT an unconditional Bessel lower bound).
- Holdout verifies adjacent-h compatibility with the frozen ``E`` model, ``S_holdout > 0``
  and ``E(h*) / S_holdout <= 0.005``, and ``|AD_dot_q - FD| <= E(h*)`` on ALL holdout
  directions (low-signal directions are NOT exempted; per-direction SNR is diagnostic only).
- Residual and scale criteria do NOT normalize by ``||grad_ad||_2``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

# ---------------------------------------------------------------------------
# Frozen T4c r3 protocol constants
# ---------------------------------------------------------------------------

T4C_R3_PROTOCOL_VERSION = "T4c_r3"
T4C_R3_H_GRID: tuple[float, ...] = (0.1, 0.03, 0.01, 0.003, 0.001)
T4C_R3_SMALL_H_PAIRS: tuple[tuple[float, float], ...] = ((0.01, 0.003), (0.003, 0.001))
T4C_R3_LARGE_H_PAIR: tuple[float, float] = (0.1, 0.03)
T4C_R3_SAFETY_FACTOR: float = 3.0
T4C_R3_CEILING: float = 5e-3
T4C_R3_NUM_CAL_DIRS: int = 12
T4C_R3_NUM_HOLDOUT_DIRS: int = 12
T4C_R3_DIRECT_WEIGHT: float = 0.05

# Pre-registered NEW untouched r3 seeds (disjoint from archived r1 {101, 202, 303, 20261212},
# r2 {5001, 6001, 7001}, and diagnostic seeds {9001, 12345, 20261213}).
T4C_R3_SEED_THETA: int = 8001
T4C_R3_SEED_MODEL_KEY: int = 8101
T4C_R3_SEED_CAL: int = 8201
T4C_R3_SEED_HOLDOUT: int = 8301
T4C_R3_SEED_DUP_CAL: int = 8401
T4C_R3_SEED_DUP_HOLDOUT: int = 8501


# ---------------------------------------------------------------------------
# Orthonormal direction generation & FP32 perturbation geometry
# ---------------------------------------------------------------------------

def generate_orthonormal_directions(
    seed: int,
    count: int,
    shape: tuple[int, ...],
    exclude: np.ndarray | None = None,
) -> np.ndarray:
    """Generate ``count`` orthonormal unit vectors in ``float32`` using 2-pass MGS in FP64."""
    dim = int(np.prod(shape))
    excl_count = 0 if exclude is None else int(exclude.shape[0])
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")
    if excl_count + count > dim:
        raise ValueError(
            f"Cannot fit {excl_count} excluded + {count} new orthonormal directions in dim={dim}"
        )

    rng = np.random.default_rng(seed)
    basis: list[np.ndarray] = []
    if exclude is not None:
        for row in exclude:
            r = row.reshape(-1).astype(np.float64)
            # Re-orthogonalize excluded basis in FP64 for numerical cleanliness
            for _ in range(2):
                for b in basis:
                    r = r - float(np.dot(r, b)) * b
            rn = float(np.linalg.norm(r))
            if rn <= 1e-8:
                raise ValueError("Excluded basis contains near-zero or linearly dependent vector")
            basis.append(r / rn)

    out_f64: list[np.ndarray] = []
    while len(out_f64) < count:
        v = rng.standard_normal(dim).astype(np.float64)
        for _ in range(2):
            for b in basis:
                v = v - float(np.dot(v, b)) * b
            for o in out_f64:
                v = v - float(np.dot(v, o)) * o
        norm = float(np.linalg.norm(v))
        if norm > 1e-8:
            out_f64.append(v / norm)

    return np.stack([v.astype(np.float32) for v in out_f64], axis=0).reshape((count, *shape))


def orthogonality_diagnostics(v_cal: np.ndarray, v_holdout: np.ndarray) -> dict[str, float]:
    """Compute host-FP64 orthonormality and cross-orthogonality diagnostics."""
    vc = v_cal.reshape(v_cal.shape[0], -1).astype(np.float64)
    vh = v_holdout.reshape(v_holdout.shape[0], -1).astype(np.float64)
    g_c = vc @ vc.T
    g_h = vh @ vh.T
    cross = vh @ vc.T
    return {
        "cal_gram_max_abs_err_vs_eye": float(np.max(np.abs(g_c - np.eye(vc.shape[0])))),
        "holdout_gram_max_abs_err_vs_eye": float(np.max(np.abs(g_h - np.eye(vh.shape[0])))),
        "cross_max_abs_dot": float(np.max(np.abs(cross))),
    }


@dataclasses.dataclass(frozen=True)
class FP32PerturbationBatch:
    """Host-FP64 geometry of FP32 central-difference perturbations for K directions at step h."""

    h_nominal: float
    count: int
    shape: tuple[int, ...]
    th_plus_f32: np.ndarray
    th_minus_f32: np.ndarray
    th_plus_f64: np.ndarray
    th_minus_f64: np.ndarray
    h_eff: np.ndarray
    q_f64: np.ndarray
    m_f64: np.ndarray
    q_norms: np.ndarray
    dir_err_l2: np.ndarray
    midpoint_offset_l2: np.ndarray
    midpoint_offset_linf: np.ndarray
    gram_matrix: np.ndarray
    gram_max_abs_offdiag: float
    gram_max_abs_err_vs_eye: float
    spectral_norm: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "h_nominal": float(self.h_nominal),
            "count": int(self.count),
            "shape": list(self.shape),
            "h_eff": [float(x) for x in self.h_eff],
            "rel_h_eff_err": [float((x - self.h_nominal) / self.h_nominal) for x in self.h_eff],
            "max_abs_rel_h_eff_err": float(
                np.max(np.abs((self.h_eff - self.h_nominal) / self.h_nominal))
            ),
            "q_norms": [float(x) for x in self.q_norms],
            "dir_err_l2": [float(x) for x in self.dir_err_l2],
            "max_dir_err_l2": float(np.max(self.dir_err_l2)),
            "midpoint_offset_l2": [float(x) for x in self.midpoint_offset_l2],
            "max_midpoint_offset_l2": float(np.max(self.midpoint_offset_l2)),
            "midpoint_offset_linf": [float(x) for x in self.midpoint_offset_linf],
            "max_midpoint_offset_linf": float(np.max(self.midpoint_offset_linf)),
            "gram_matrix": [[float(c) for c in row] for row in self.gram_matrix],
            "gram_max_abs_offdiag": float(self.gram_max_abs_offdiag),
            "gram_max_abs_err_vs_eye": float(self.gram_max_abs_err_vs_eye),
            "spectral_norm": float(self.spectral_norm),
            "center_offset_eliminated": False,
        }


def build_fp32_perturbation_batch(
    theta0_f32: np.ndarray,
    v_dirs_f32: np.ndarray,
    h: float,
) -> FP32PerturbationBatch:
    """Form FP32 endpoints ``theta0 +/- h * v`` and record exact host-FP64 ``h_eff``, ``q``, ``m``."""
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError(f"Step size h must be finite and positive, got {h!r}")
    th0_f32 = np.asarray(theta0_f32, dtype=np.float32)
    vs_f32 = np.asarray(v_dirs_f32, dtype=np.float32)
    if vs_f32.ndim != th0_f32.ndim + 1 or vs_f32.shape[1:] != th0_f32.shape:
        raise ValueError(
            f"v_dirs_f32 shape {vs_f32.shape} incompatible with theta0 shape {th0_f32.shape}"
        )

    k = int(vs_f32.shape[0])
    shape = tuple(int(s) for s in th0_f32.shape)
    th0_64 = th0_f32.astype(np.float64)
    h_f32 = np.float32(h)

    th_p_f32 = (th0_f32[None, ...] + h_f32 * vs_f32).astype(np.float32)
    th_m_f32 = (th0_f32[None, ...] - h_f32 * vs_f32).astype(np.float32)
    th_p_f64 = th_p_f32.astype(np.float64)
    th_m_f64 = th_m_f32.astype(np.float64)

    vs_64 = vs_f32.astype(np.float64)
    diff_64 = th_p_f64 - th_m_f64
    flat_diff = diff_64.reshape(k, -1)
    flat_v = vs_64.reshape(k, -1)

    h_eff = 0.5 * np.sum(flat_diff * flat_v, axis=1)
    if not bool(np.all(np.isfinite(h_eff))) or not bool(np.all(h_eff > 0.0)):
        raise ValueError(f"Degenerate FP32 perturbation h_eff={h_eff.tolist()} at h={h}")

    q_flat = flat_diff / (2.0 * h_eff[:, None])
    q_f64 = q_flat.reshape((k, *shape))
    m_f64 = 0.5 * (th_p_f64 + th_m_f64)

    q_norms = np.linalg.norm(q_flat, axis=1)
    dir_err_l2 = np.linalg.norm(q_flat - flat_v, axis=1)
    mid_diff = (m_f64 - th0_64[None, ...]).reshape(k, -1)
    midpoint_offset_l2 = np.linalg.norm(mid_diff, axis=1)
    midpoint_offset_linf = np.max(np.abs(mid_diff), axis=1)

    gram = q_flat @ q_flat.T
    eye = np.eye(k, dtype=np.float64)
    offdiag_mask = ~np.eye(k, dtype=bool)
    gram_max_abs_offdiag = float(np.max(np.abs(gram[offdiag_mask]))) if k > 1 else 0.0
    gram_max_abs_err_vs_eye = float(np.max(np.abs(gram - eye)))
    spectral_norm = float(np.linalg.norm(q_flat, ord=2))
    if not math.isfinite(spectral_norm) or spectral_norm <= 0.0:
        raise ValueError(f"Invalid spectral norm {spectral_norm!r} for Q at h={h}")

    return FP32PerturbationBatch(
        h_nominal=float(h),
        count=k,
        shape=shape,
        th_plus_f32=th_p_f32,
        th_minus_f32=th_m_f32,
        th_plus_f64=th_p_f64,
        th_minus_f64=th_m_f64,
        h_eff=h_eff,
        q_f64=q_f64,
        m_f64=m_f64,
        q_norms=q_norms,
        dir_err_l2=dir_err_l2,
        midpoint_offset_l2=midpoint_offset_l2,
        midpoint_offset_linf=midpoint_offset_linf,
        gram_matrix=gram,
        gram_max_abs_offdiag=gram_max_abs_offdiag,
        gram_max_abs_err_vs_eye=gram_max_abs_err_vs_eye,
        spectral_norm=spectral_norm,
    )


def central_fd_from_evaluations(
    f_plus_f64: np.ndarray,
    f_minus_f64: np.ndarray,
    geom: FP32PerturbationBatch,
) -> np.ndarray:
    """Compute host-FP64 central finite differences ``(f+ - f-) / (2 * h_eff)``."""
    fp = np.asarray(f_plus_f64, dtype=np.float64)
    fm = np.asarray(f_minus_f64, dtype=np.float64)
    if fp.shape != (geom.count,) or fm.shape != (geom.count,):
        raise ValueError(
            f"Expected shape ({geom.count},), got f_plus={fp.shape}, f_minus={fm.shape}"
        )
    return (fp - fm) / (2.0 * geom.h_eff)


def compute_endpoints_fp64_digest(endpoints_fp64: Mapping[str, np.ndarray]) -> str:
    """Deterministic SHA-256 digest of host-FP64 endpoint arrays."""
    hasher = hashlib.sha256()
    for key in sorted(endpoints_fp64):
        arr = np.ascontiguousarray(np.asarray(endpoints_fp64[key], dtype=np.float64))
        hasher.update(key.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(arr.shape).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(arr.dtype).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(arr.view(np.uint8).tobytes())
    return hasher.hexdigest()


def save_endpoints_fp64_npz(
    path: Path, endpoints_fp64: Mapping[str, np.ndarray]
) -> dict[str, str]:
    """Save host-FP64 endpoint arrays to an ``.npz`` archive and return array + file SHA-256."""
    arrays = {
        key: np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
        for key, arr in sorted(endpoints_fp64.items())
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return {
        "file_path": str(path),
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "arrays_fp64_sha256": compute_endpoints_fp64_digest(arrays),
    }


# ---------------------------------------------------------------------------
# Pure-forward r3 Calibration & Freeze
# ---------------------------------------------------------------------------

def select_holdout_adjacent_h(
    h_star: float, h_grid: tuple[float, ...] = T4C_R3_H_GRID
) -> float:
    """Pre-registered adjacent holdout step: next smaller grid step, or next larger if smallest."""
    if len(h_grid) < 2:
        raise ValueError(f"h_grid must have >= 2 entries, got {h_grid}")
    for i in range(len(h_grid) - 1):
        if not (h_grid[i] > h_grid[i + 1] > 0.0):
            raise ValueError(f"h_grid must be strictly descending and positive, got {h_grid}")
    if h_star not in h_grid:
        raise ValueError(f"h_star={h_star!r} not in h_grid={h_grid!r}")
    idx = h_grid.index(h_star)
    return h_grid[idx + 1] if idx < len(h_grid) - 1 else h_grid[idx - 1]


def compute_empirical_scale(
    fd_vals: np.ndarray, abs_budget_e: float, spectral_norm_q: float
) -> float:
    """Empirical forward scale ``S = max(||D||_2 - sqrt(K) * E, 0) / spectral_norm(Q)``.

    This is a scale estimate under the empirical error model, NOT an unconditional
    Bessel lower bound.
    """
    d = np.asarray(fd_vals, dtype=np.float64)
    k = int(d.shape[0])
    if k <= 0 or spectral_norm_q <= 0.0 or not math.isfinite(spectral_norm_q):
        raise ValueError(f"Invalid k={k} or spectral_norm_q={spectral_norm_q!r}")
    return max(float(np.linalg.norm(d)) - math.sqrt(float(k)) * float(abs_budget_e), 0.0) / float(
        spectral_norm_q
    )


@dataclasses.dataclass(frozen=True)
class CalibrationR3Result:
    """Frozen pure-forward T4c r3 calibration record for one (mode, projection)."""

    h_grid: tuple[float, ...]
    num_cal_dirs: int
    safety_factor: float
    ceiling: float
    small_h_pair_estimates: dict[str, dict[str, float]]
    empirical_s_f: float
    large_h_pair: tuple[float, float]
    large_h_per_dir_curvature: list[float]
    empirical_curvature_c: float
    n_by_h: dict[float, float]
    E_by_h: dict[float, float]
    adjacent_compatibility: dict[str, dict[str, Any]]
    all_adjacent_compatible: bool
    h_stats: dict[str, dict[str, Any]]
    calibration_valid: bool
    failure_reasons: tuple[str, ...]
    frozen_h_star: float | None
    frozen_h_adj: float | None
    frozen_n_star: float | None
    frozen_E_star: float | None
    frozen_E_adj: float | None
    frozen_S_cal_star: float | None
    frozen_rel_budget_star: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "h_grid": list(self.h_grid),
            "num_cal_dirs": int(self.num_cal_dirs),
            "safety_factor": float(self.safety_factor),
            "ceiling": float(self.ceiling),
            "small_h_pair_estimates": self.small_h_pair_estimates,
            "empirical_s_f": float(self.empirical_s_f),
            "empirical_s_f_note": (
                "Empirical noise scale from max of small-h pair RMS scalings; "
                "does NOT claim independent samples, exact variance, or degrees of freedom."
            ),
            "large_h_pair": list(self.large_h_pair),
            "large_h_per_dir_curvature": list(self.large_h_per_dir_curvature),
            "empirical_curvature_c": float(self.empirical_curvature_c),
            "empirical_curvature_note": (
                "Max over directions of (|D(0.1) - D(0.03)| + n(0.1) + n(0.03)) / (0.1^2 - 0.03^2); "
                "noise is added conservatively, never subtracted or clamped to zero."
            ),
            "n_by_h": {str(h): float(v) for h, v in self.n_by_h.items()},
            "E_by_h": {str(h): float(v) for h, v in self.E_by_h.items()},
            "adjacent_compatibility": self.adjacent_compatibility,
            "all_adjacent_compatible": bool(self.all_adjacent_compatible),
            "h_stats": self.h_stats,
            "scale_note": (
                "S_cal(h) = max(||D_cal(h)||_2 - sqrt(K)*E(h), 0) / spectral_norm(Q_cal(h)) "
                "is an empirical scale estimate under the error model, NOT an unconditional Bessel lower bound."
            ),
            "calibration_valid": bool(self.calibration_valid),
            "failure_reasons": list(self.failure_reasons),
            "frozen_h_star": None if self.frozen_h_star is None else float(self.frozen_h_star),
            "frozen_h_adj": None if self.frozen_h_adj is None else float(self.frozen_h_adj),
            "frozen_n_star": None if self.frozen_n_star is None else float(self.frozen_n_star),
            "frozen_E_star": None if self.frozen_E_star is None else float(self.frozen_E_star),
            "frozen_E_adj": None if self.frozen_E_adj is None else float(self.frozen_E_adj),
            "frozen_S_cal_star": (
                None if self.frozen_S_cal_star is None else float(self.frozen_S_cal_star)
            ),
            "frozen_rel_budget_star": (
                None if self.frozen_rel_budget_star is None else float(self.frozen_rel_budget_star)
            ),
        }


def calibrate_r3_from_fd_grid(
    fd_by_h: Mapping[float, np.ndarray],
    geom_by_h: Mapping[float, FP32PerturbationBatch],
    *,
    h_grid: tuple[float, ...] = T4C_R3_H_GRID,
    small_h_pairs: tuple[tuple[float, float], ...] = T4C_R3_SMALL_H_PAIRS,
    large_h_pair: tuple[float, float] = T4C_R3_LARGE_H_PAIR,
    safety_factor: float = T4C_R3_SAFETY_FACTOR,
    ceiling: float = T4C_R3_CEILING,
) -> CalibrationR3Result:
    """Execute pure-forward T4c r3 calibration and freeze ``(h*, E*, S_cal*)``."""
    if len(h_grid) < 2:
        raise ValueError(f"h_grid must have >= 2 steps, got {h_grid}")
    for i in range(len(h_grid) - 1):
        if not (h_grid[i] > h_grid[i + 1] > 0.0):
            raise ValueError(f"h_grid must be strictly descending and positive, got {h_grid}")

    fd_clean: dict[float, np.ndarray] = {}
    num_dirs: int | None = None
    for h in h_grid:
        if h not in fd_by_h or h not in geom_by_h:
            raise KeyError(f"Missing step h={h!r} in fd_by_h or geom_by_h")
        arr = np.asarray(fd_by_h[h], dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != geom_by_h[h].count:
            raise ValueError(
                f"FD shape mismatch at h={h}: got {arr.shape}, expected ({geom_by_h[h].count},)"
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite calibration FD values at h={h}: {arr.tolist()}")
        if num_dirs is None:
            num_dirs = int(arr.shape[0])
        elif int(arr.shape[0]) != num_dirs:
            raise ValueError(f"Inconsistent direction count at h={h}: {arr.shape[0]} != {num_dirs}")
        fd_clean[h] = arr
    assert num_dirs is not None

    # 1. Empirical noise scale s_f from max of small-h pair RMS scalings
    small_pair_records: dict[str, dict[str, float]] = {}
    s_f_candidates: list[float] = []
    for h1, h2 in small_h_pairs:
        if h1 not in fd_clean or h2 not in fd_clean:
            raise KeyError(f"Small-h pair {(h1, h2)} not in h_grid={h_grid}")
        diff = fd_clean[h1] - fd_clean[h2]
        rms_diff = float(np.sqrt(np.mean(diff * diff)))
        denom = math.sqrt(0.5 * (1.0 / (h1 * h1) + 1.0 / (h2 * h2)))
        s_f_est = rms_diff / denom
        small_pair_records[f"{h1}_vs_{h2}"] = {
            "h_hi": float(h1),
            "h_lo": float(h2),
            "rms_diff": rms_diff,
            "max_abs_diff": float(np.max(np.abs(diff))),
            "step_scale_denom": denom,
            "s_f_est": s_f_est,
        }
        s_f_candidates.append(s_f_est)
    s_f = float(max(s_f_candidates))

    n_by_h: dict[float, float] = {h: float(s_f / (math.sqrt(2.0) * h)) for h in h_grid}

    # 2. Empirical curvature coefficient C from large-h pair (conservative: add both endpoint noises)
    h_big, h_mid = large_h_pair
    if h_big not in fd_clean or h_mid not in fd_clean or h_big <= h_mid:
        raise ValueError(f"Invalid large_h_pair={large_h_pair} for h_grid={h_grid}")
    denom_h2 = h_big * h_big - h_mid * h_mid
    per_dir_c = (np.abs(fd_clean[h_big] - fd_clean[h_mid]) + n_by_h[h_big] + n_by_h[h_mid]) / denom_h2
    curvature_c = float(np.max(per_dir_c))

    # 3. Absolute residual budget E(h) = safety_factor * (n(h) + C * h^2)
    E_by_h: dict[float, float] = {
        h: float(safety_factor * (n_by_h[h] + curvature_c * h * h)) for h in h_grid
    }

    # 4. Adjacent calibration step-compatibility check: every pair & every direction <= E(h_a) + E(h_b)
    adj_compat: dict[str, dict[str, Any]] = {}
    for idx in range(len(h_grid) - 1):
        ha, hb = h_grid[idx], h_grid[idx + 1]
        diffs = np.abs(fd_clean[ha] - fd_clean[hb])
        max_diff = float(np.max(diffs))
        sum_e = float(E_by_h[ha] + E_by_h[hb])
        compatible = bool(max_diff <= sum_e)
        adj_compat[f"{ha}_vs_{hb}"] = {
            "h_hi": float(ha),
            "h_lo": float(hb),
            "max_abs_diff": max_diff,
            "per_dir_abs_diff": [float(x) for x in diffs],
            "bound_E_sum": sum_e,
            "ratio_max_diff_to_bound": (
                float(max_diff / sum_e) if sum_e > 0.0 else (0.0 if max_diff == 0.0 else float("inf"))
            ),
            "compatible": compatible,
        }
    all_adjacent_compatible = all(rec["compatible"] for rec in adj_compat.values())

    # 5. Forward scale S_cal(h) and optimal feasible h selection (ties broken by h_grid order)
    h_stats: dict[str, dict[str, Any]] = {}
    best_h: float | None = None
    best_rel_budget = float("inf")
    s_cal_by_h: dict[float, float] = {}
    rel_by_h: dict[float, float] = {}

    for h in h_grid:
        raw_norm = float(np.linalg.norm(fd_clean[h]))
        spec_norm = geom_by_h[h].spectral_norm
        s_cal = compute_empirical_scale(fd_clean[h], E_by_h[h], spec_norm)
        rel_budget = float(E_by_h[h] / s_cal) if s_cal > 0.0 else float("inf")
        feasible = bool(s_cal > 0.0 and rel_budget <= ceiling)
        s_cal_by_h[h] = s_cal
        rel_by_h[h] = rel_budget
        h_stats[str(h)] = {
            "raw_fd_vals": [float(x) for x in fd_clean[h]],
            "raw_fd_l2_norm": raw_norm,
            "n_h": float(n_by_h[h]),
            "curvature_term_C_h2": float(curvature_c * h * h),
            "E_h": float(E_by_h[h]),
            "spectral_norm_Q": float(spec_norm),
            "S_cal": float(s_cal),
            "E_over_S_cal": rel_budget if math.isfinite(rel_budget) else None,
            "feasible": feasible,
            "geometry": geom_by_h[h].to_summary_dict(),
        }
        if all_adjacent_compatible and feasible and rel_budget < best_rel_budget:
            best_rel_budget = rel_budget
            best_h = h

    failure_reasons: list[str] = []
    if not all_adjacent_compatible:
        bad_pairs = [k for k, v in adj_compat.items() if not v["compatible"]]
        failure_reasons.append(f"calibration_adjacent_step_incompatible:{bad_pairs}")
    if best_h is None:
        failure_reasons.append("no_feasible_h_within_ceiling")

    cal_valid = bool(all_adjacent_compatible and best_h is not None)
    if cal_valid:
        assert best_h is not None
        h_adj = select_holdout_adjacent_h(best_h, h_grid)
        return CalibrationR3Result(
            h_grid=h_grid,
            num_cal_dirs=num_dirs,
            safety_factor=float(safety_factor),
            ceiling=float(ceiling),
            small_h_pair_estimates=small_pair_records,
            empirical_s_f=s_f,
            large_h_pair=large_h_pair,
            large_h_per_dir_curvature=[float(x) for x in per_dir_c],
            empirical_curvature_c=curvature_c,
            n_by_h=n_by_h,
            E_by_h=E_by_h,
            adjacent_compatibility=adj_compat,
            all_adjacent_compatible=all_adjacent_compatible,
            h_stats=h_stats,
            calibration_valid=True,
            failure_reasons=(),
            frozen_h_star=float(best_h),
            frozen_h_adj=float(h_adj),
            frozen_n_star=float(n_by_h[best_h]),
            frozen_E_star=float(E_by_h[best_h]),
            frozen_E_adj=float(E_by_h[h_adj]),
            frozen_S_cal_star=float(s_cal_by_h[best_h]),
            frozen_rel_budget_star=float(rel_by_h[best_h]),
        )

    return CalibrationR3Result(
        h_grid=h_grid,
        num_cal_dirs=num_dirs,
        safety_factor=float(safety_factor),
        ceiling=float(ceiling),
        small_h_pair_estimates=small_pair_records,
        empirical_s_f=s_f,
        large_h_pair=large_h_pair,
        large_h_per_dir_curvature=[float(x) for x in per_dir_c],
        empirical_curvature_c=curvature_c,
        n_by_h=n_by_h,
        E_by_h=E_by_h,
        adjacent_compatibility=adj_compat,
        all_adjacent_compatible=all_adjacent_compatible,
        h_stats=h_stats,
        calibration_valid=False,
        failure_reasons=tuple(failure_reasons),
        frozen_h_star=None,
        frozen_h_adj=None,
        frozen_n_star=None,
        frozen_E_star=None,
        frozen_E_adj=None,
        frozen_S_cal_star=None,
        frozen_rel_budget_star=None,
    )


# ---------------------------------------------------------------------------
# Independent Holdout Evaluation & Negative Controls
# ---------------------------------------------------------------------------

def evaluate_r3_holdout(
    cal: CalibrationR3Result,
    fd_star: np.ndarray,
    fd_adj: np.ndarray,
    geom_star: FP32PerturbationBatch,
    geom_adj: FP32PerturbationBatch,
    grad_ad: np.ndarray,
) -> dict[str, Any]:
    """Evaluate AD gradient against frozen r3 calibration on independent holdout directions."""
    if not cal.calibration_valid:
        return {
            "passed": False,
            "failure_reasons": ["calibration_not_valid"] + list(cal.failure_reasons),
        }
    assert cal.frozen_h_star is not None
    assert cal.frozen_h_adj is not None
    assert cal.frozen_E_star is not None
    assert cal.frozen_E_adj is not None
    assert cal.frozen_n_star is not None

    fd_s = np.asarray(fd_star, dtype=np.float64)
    fd_a = np.asarray(fd_adj, dtype=np.float64)
    k_ho = geom_star.count
    if fd_s.shape != (k_ho,) or fd_a.shape != (k_ho,) or geom_adj.count != k_ho:
        raise ValueError(
            f"Holdout shape mismatch: fd_star={fd_s.shape}, fd_adj={fd_a.shape}, "
            f"geom_star={k_ho}, geom_adj={geom_adj.count}"
        )
    if not bool(np.all(np.isfinite(fd_s))) or not bool(np.all(np.isfinite(fd_a))):
        raise ValueError("Non-finite holdout FD values encountered")

    g64 = np.asarray(grad_ad, dtype=np.float64)
    if g64.shape != geom_star.shape:
        raise ValueError(f"grad_ad shape {g64.shape} != perturbation shape {geom_star.shape}")
    grad_finite = bool(np.all(np.isfinite(g64)))

    # 1. Holdout adjacent-h step compatibility against FROZEN E(h*) + E(h_adj)
    step_diffs = np.abs(fd_s - fd_a)
    max_step_diff = float(np.max(step_diffs))
    step_bound = float(cal.frozen_E_star + cal.frozen_E_adj)
    step_compatible = bool(max_step_diff <= step_bound)

    # 2. Holdout forward resolving-power scale S_holdout (never widens frozen_E_star!)
    s_holdout = compute_empirical_scale(fd_s, cal.frozen_E_star, geom_star.spectral_norm)
    ho_rel_budget = float(cal.frozen_E_star / s_holdout) if s_holdout > 0.0 else float("inf")
    holdout_scale_valid = bool(s_holdout > 0.0 and ho_rel_budget <= cal.ceiling)

    # 3. Per-direction residual verification on ALL K_ho directions using actual q in host FP64
    dir_records: list[dict[str, Any]] = []
    for idx in range(k_ho):
        ad_dot_q = float(np.sum(g64 * geom_star.q_f64[idx])) if grad_finite else float("nan")
        fd_val = float(fd_s[idx])
        abs_res = abs(ad_dot_q - fd_val) if grad_finite else float("inf")
        passed_dir = bool(grad_finite and math.isfinite(abs_res) and abs_res <= cal.frozen_E_star)
        diag_snr = abs(fd_val) / (cal.frozen_n_star + 1e-18)
        dir_records.append(
            {
                "dir_idx": idx,
                "h_eff": float(geom_star.h_eff[idx]),
                "ad_dot_q_host_fp64": ad_dot_q if math.isfinite(ad_dot_q) else None,
                "fd_val_host_fp64": fd_val,
                "fd_adj_val_host_fp64": float(fd_a[idx]),
                "step_abs_diff": float(step_diffs[idx]),
                "abs_residual": abs_res if math.isfinite(abs_res) else None,
                "frozen_E_star": float(cal.frozen_E_star),
                "diagnostic_snr": float(diag_snr),
                "verdict": "PASS" if passed_dir else "FAIL",
            }
        )

    pass_count = sum(1 for r in dir_records if r["verdict"] == "PASS")
    fail_count = k_ho - pass_count
    max_abs_res = (
        max(float(r["abs_residual"]) for r in dir_records if r["abs_residual"] is not None)
        if grad_finite
        else float("inf")
    )
    min_diag_snr = min(float(r["diagnostic_snr"]) for r in dir_records)

    failure_reasons: list[str] = []
    if not step_compatible:
        failure_reasons.append(
            f"holdout_adjacent_step_incompatible:max_diff={max_step_diff:.4e}>bound={step_bound:.4e}"
        )
    if not holdout_scale_valid:
        failure_reasons.append(
            f"holdout_scale_insufficient:S_holdout={s_holdout:.4e},E/S={ho_rel_budget:.4e}"
        )
    if not grad_finite:
        failure_reasons.append("grad_ad_non_finite")
    if fail_count > 0:
        failure_reasons.append(
            f"holdout_residual_exceeded:fail_count={fail_count},max_abs_residual={max_abs_res:.4e}>E={cal.frozen_E_star:.4e}"
        )

    passed = bool(step_compatible and holdout_scale_valid and grad_finite and fail_count == 0)
    return {
        "frozen_h_star": float(cal.frozen_h_star),
        "frozen_h_adj": float(cal.frozen_h_adj),
        "frozen_E_star": float(cal.frozen_E_star),
        "frozen_E_adj": float(cal.frozen_E_adj),
        "frozen_S_cal_star": float(cal.frozen_S_cal_star) if cal.frozen_S_cal_star is not None else None,
        "frozen_rel_budget_cal": (
            float(cal.frozen_rel_budget_star) if cal.frozen_rel_budget_star is not None else None
        ),
        "holdout_adjacent_step_check": {
            "h_star": float(cal.frozen_h_star),
            "h_adj": float(cal.frozen_h_adj),
            "max_abs_diff": max_step_diff,
            "bound_E_sum": step_bound,
            "ratio_max_diff_to_bound": (
                float(max_step_diff / step_bound)
                if step_bound > 0.0
                else (0.0 if max_step_diff == 0.0 else float("inf"))
            ),
            "compatible": step_compatible,
        },
        "holdout_raw_fd_l2_norm": float(np.linalg.norm(fd_s)),
        "holdout_spectral_norm_Q": float(geom_star.spectral_norm),
        "S_holdout": float(s_holdout),
        "E_over_S_holdout": ho_rel_budget if math.isfinite(ho_rel_budget) else None,
        "holdout_scale_valid": holdout_scale_valid,
        "grad_l2_norm_diagnostic": float(np.linalg.norm(g64)) if grad_finite else None,
        "max_abs_residual": max_abs_res if math.isfinite(max_abs_res) else None,
        "min_diagnostic_snr": min_diag_snr,
        "pass_count": pass_count,
        "fail_count": fail_count,
        "num_directions": k_ho,
        "directions": dir_records,
        "geometry_h_star": geom_star.to_summary_dict(),
        "geometry_h_adj": geom_adj.to_summary_dict(),
        "error_scale_note": (
            "Acceptance gates use frozen pure-forward absolute budget E(h*) and forward scale "
            "S_holdout; error scale does NOT depend on ||grad_ad||_2 (distinct from legacy r2)."
        ),
        "passed": passed,
        "failure_reasons": failure_reasons,
    }


def evaluate_r3_negative_control(
    name: str,
    cal: CalibrationR3Result,
    fd_star: np.ndarray,
    geom_star: FP32PerturbationBatch,
    grad_buggy: np.ndarray,
) -> dict[str, Any]:
    """Verify that a known-buggy gradient is REJECTED on independent holdout using frozen E(h*)."""
    if not cal.calibration_valid or cal.frozen_E_star is None:
        return {
            "name": name,
            "rejected": False,
            "failure_reason": "calibration_not_valid",
        }
    fd_s = np.asarray(fd_star, dtype=np.float64)
    g64 = np.asarray(grad_buggy, dtype=np.float64)
    k_ho = geom_star.count
    if fd_s.shape != (k_ho,) or g64.shape != geom_star.shape:
        raise ValueError(
            f"Negative control {name!r} shape mismatch: fd={fd_s.shape}, grad={g64.shape}"
        )

    grad_finite = bool(np.all(np.isfinite(g64)))
    if not grad_finite:
        return {
            "name": name,
            "frozen_E_star": float(cal.frozen_E_star),
            "max_abs_residual": None,
            "fail_count": k_ho,
            "num_directions": k_ho,
            "rejected": True,
            "note": "non_finite_buggy_grad_rejected",
        }

    abs_residuals: list[float] = []
    ad_dots: list[float] = []
    for idx in range(k_ho):
        ad_dot_q = float(np.sum(g64 * geom_star.q_f64[idx]))
        ad_dots.append(ad_dot_q)
        abs_residuals.append(abs(ad_dot_q - float(fd_s[idx])))

    max_res = max(abs_residuals)
    fail_count = sum(1 for r in abs_residuals if r > cal.frozen_E_star)
    rejected = bool(fail_count > 0)
    margin = (
        float(max_res / cal.frozen_E_star)
        if cal.frozen_E_star > 0.0
        else (float("inf") if max_res > 0.0 else 0.0)
    )
    return {
        "name": name,
        "frozen_E_star": float(cal.frozen_E_star),
        "max_abs_residual": float(max_res),
        "margin_over_E_star": margin if math.isfinite(margin) else None,
        "fail_count": fail_count,
        "num_directions": k_ho,
        "ad_dots_q_host_fp64": ad_dots,
        "per_dir_abs_residuals": abs_residuals,
        "rejected": rejected,
    }
