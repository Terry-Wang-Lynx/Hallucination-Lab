"""CPU-only analytic verification of the frozen T4c r3 FD protocol.

Validates every formula, tie-breaker, FP32 endpoint geometry invariant, stop condition,
and all 6 mandatory negative controls on AF3-independent analytic functions before any
formal AF3 GPU holdout is unblinded.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

try:
    from tests import t4c_r3_protocol as r3
except ImportError:
    import importlib.util as _ilu
    import sys as _sys

    _r3_path = Path(__file__).resolve().parents[1] / "t4c_r3_protocol.py"
    _spec = _ilu.spec_from_file_location("_t4c_r3_protocol", _r3_path)
    assert _spec is not None and _spec.loader is not None
    r3 = _ilu.module_from_spec(_spec)
    _sys.modules[_spec.name] = r3
    _spec.loader.exec_module(r3)


# ---------------------------------------------------------------------------
# AF3-independent smooth nonlinear analytic surrogate (with softmax + profile
# + direct term + duplicate-binding branch + FP32 output rounding)
# ---------------------------------------------------------------------------

def _softmax_f64(theta: np.ndarray) -> np.ndarray:
    shifted = theta - np.max(theta, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _softmax_vjp_f64(p: np.ndarray, gp: np.ndarray) -> np.ndarray:
    dot = np.sum(gp * p, axis=-1, keepdims=True)
    return p * (gp - dot)


class _AnalyticSurrogate:
    """Smooth nonlinear surrogate mimicking AF3 sequence + profile + direct branches."""

    def __init__(self, shape: tuple[int, int] = (6, 20), seed: int = 4242) -> None:
        rng = np.random.default_rng(seed)
        self.shape = shape
        # Weights for main sequence branch and separate profile branch (distinct from main)
        self.w_seq = rng.standard_normal(shape).astype(np.float64) * 3.5
        self.w_quad = rng.standard_normal(shape).astype(np.float64) * 0.8
        self.w_prof = rng.standard_normal(shape).astype(np.float64) * 2.2
        self.homolog_base = rng.uniform(0.0, 0.5, size=shape).astype(np.float64)
        self.depth = 3.0

    def eval_fp32_rounded(
        self,
        theta_f32: np.ndarray,
        *,
        direct_weight: float = 0.0,
        duplicate_bind_first: bool = False,
        round_to_f32: bool = True,
    ) -> float:
        th = np.asarray(theta_f32, dtype=np.float64)
        p = _softmax_f64(th)
        seq_b = p[[0, 0, 2, 3, 4, 5], :] if duplicate_bind_first else p
        prof = (seq_b + self.homolog_base) / self.depth

        # Smooth nonlinear scalar (bounded curvature, nonzero 1st & 3rd derivatives)
        seq_term = float(np.sum(np.sin(self.w_seq * seq_b) + 0.15 * (self.w_quad * seq_b) ** 2))
        prof_term = float(np.sum(np.tanh(self.w_prof * prof)))
        val = seq_term + prof_term
        if round_to_f32:
            # Emulate FP32 model output (offset ~12.0 gives realistic ~1e-6 ULP rounding)
            val = float(np.float32(val + 12.0)) - 12.0
        if direct_weight != 0.0:
            val += float(direct_weight) * float(np.sum(th * th))
        return float(val)

    def grad_exact(
        self,
        theta_f32: np.ndarray,
        *,
        profile_grad: bool = True,
        direct_weight: float = 0.0,
        duplicate_bind_first: bool = False,
        duplicate_overwrite_bug: bool = False,
    ) -> np.ndarray:
        th = np.asarray(theta_f32, dtype=np.float64)
        p = _softmax_f64(th)
        seq_b = p[[0, 0, 2, 3, 4, 5], :] if duplicate_bind_first else p
        prof = (seq_b + self.homolog_base) / self.depth

        g_seq_b = np.cos(self.w_seq * seq_b) * self.w_seq + 0.30 * (self.w_quad ** 2) * seq_b
        if profile_grad:
            sech2 = 1.0 - np.tanh(self.w_prof * prof) ** 2
            g_seq_b = g_seq_b + (sech2 * self.w_prof) / self.depth

        if duplicate_bind_first:
            g_p = np.zeros_like(p)
            if duplicate_overwrite_bug:
                # Bug: overwrite slot 0 with token 1's gradient instead of scatter-add
                g_p[0] = g_seq_b[1]
                g_p[1] = 0.0
                g_p[2:] = g_seq_b[2:]
            else:
                g_p[0] = g_seq_b[0] + g_seq_b[1]
                g_p[1] = 0.0
                g_p[2:] = g_seq_b[2:]
        else:
            g_p = g_seq_b

        g_th = _softmax_vjp_f64(p, g_p)
        if direct_weight != 0.0:
            g_th = g_th + (2.0 * float(direct_weight)) * th
        return g_th


def _eval_batch_fd(
    surrogate: _AnalyticSurrogate,
    geom: r3.FP32PerturbationBatch,
    *,
    direct_weight: float = 0.0,
    duplicate_bind_first: bool = False,
) -> np.ndarray:
    fp = np.array(
        [
            surrogate.eval_fp32_rounded(
                geom.th_plus_f32[i],
                direct_weight=direct_weight,
                duplicate_bind_first=duplicate_bind_first,
            )
            for i in range(geom.count)
        ],
        dtype=np.float64,
    )
    fm = np.array(
        [
            surrogate.eval_fp32_rounded(
                geom.th_minus_f32[i],
                direct_weight=direct_weight,
                duplicate_bind_first=duplicate_bind_first,
            )
            for i in range(geom.count)
        ],
        dtype=np.float64,
    )
    return r3.central_fd_from_evaluations(fp, fm, geom)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_r3_geometry_orthonormality_and_fp32_endpoint_bookkeeping(tmp_path: Path) -> None:
    shape = (6, 20)
    theta0 = (np.random.default_rng(r3.T4C_R3_SEED_THETA).standard_normal(shape) * 0.5).astype(
        np.float32
    )
    v_cal = r3.generate_orthonormal_directions(r3.T4C_R3_SEED_CAL, r3.T4C_R3_NUM_CAL_DIRS, shape)
    v_ho = r3.generate_orthonormal_directions(
        r3.T4C_R3_SEED_HOLDOUT, r3.T4C_R3_NUM_HOLDOUT_DIRS, shape, exclude=v_cal
    )
    v_dup_cal = r3.generate_orthonormal_directions(
        r3.T4C_R3_SEED_DUP_CAL, r3.T4C_R3_NUM_CAL_DIRS, shape
    )
    v_dup_ho = r3.generate_orthonormal_directions(
        r3.T4C_R3_SEED_DUP_HOLDOUT, r3.T4C_R3_NUM_HOLDOUT_DIRS, shape, exclude=v_dup_cal
    )

    for vc, vh in ((v_cal, v_ho), (v_dup_cal, v_dup_ho)):
        diag = r3.orthogonality_diagnostics(vc, vh)
        assert diag["cal_gram_max_abs_err_vs_eye"] < 1e-6
        assert diag["holdout_gram_max_abs_err_vs_eye"] < 1e-6
        assert diag["cross_max_abs_dot"] < 1e-6

    geom = r3.build_fp32_perturbation_batch(theta0, v_cal, 0.03)
    assert geom.th_plus_f64.dtype == np.float64
    assert geom.th_minus_f64.dtype == np.float64
    # Exact projection identity: <q_i, v_i> == 1.0 in host FP64
    for i in range(geom.count):
        dot_qv = float(np.sum(geom.q_f64[i] * v_cal[i].astype(np.float64)))
        assert abs(dot_qv - 1.0) <= 1e-12
        expected_m = 0.5 * (geom.th_plus_f64[i] + geom.th_minus_f64[i])
        assert np.allclose(geom.m_f64[i], expected_m, atol=0.0, rtol=0.0)
    assert geom.spectral_norm == pytest.approx(
        float(np.linalg.norm(geom.q_f64.reshape(geom.count, -1), ord=2)), rel=0.0, abs=1e-15
    )
    summary = geom.to_summary_dict()
    assert summary["center_offset_eliminated"] is False
    assert len(summary["gram_matrix"]) == 12

    npz_info = r3.save_endpoints_fp64_npz(
        tmp_path / "endpoints_r3.npz",
        {"cal_h003_plus": geom.th_plus_f64, "cal_h003_minus": geom.th_minus_f64},
    )
    assert Path(npz_info["file_path"]).is_file()
    assert len(npz_info["file_sha256"]) == 64
    assert len(npz_info["arrays_fp64_sha256"]) == 64


def test_r3_formula_exact_values_and_tie_breaking() -> None:
    # Verify exact holdout adjacent-h rule across all 5 grid positions
    assert r3.select_holdout_adjacent_h(0.1) == 0.03
    assert r3.select_holdout_adjacent_h(0.03) == 0.01
    assert r3.select_holdout_adjacent_h(0.01) == 0.003
    assert r3.select_holdout_adjacent_h(0.003) == 0.001
    assert r3.select_holdout_adjacent_h(0.001) == 0.003

    # Synthetic exact check of s_f, C (adds noise, never subtracts!), E(h), and S_cal(h)
    shape = (6, 20)
    theta0 = np.zeros(shape, dtype=np.float32)
    v_cal = r3.generate_orthonormal_directions(8801, 12, shape)
    geom_by_h = {h: r3.build_fp32_perturbation_batch(theta0, v_cal, h) for h in r3.T4C_R3_H_GRID}

    g_base = np.linspace(0.5, 1.5, 12, dtype=np.float64)
    # Deliberately construct small noise difference at 0.01/0.003 and 0.003/0.001 + smooth curvature
    fd_by_h = {
        0.1: g_base + 2.0e-4,
        0.03: g_base + 1.8e-5,
        0.01: g_base + 1.0e-5,
        0.003: g_base - 2.0e-5,
        0.001: g_base + 5.0e-5,
    }
    cal = r3.calibrate_r3_from_fd_grid(fd_by_h, geom_by_h)
    assert cal.calibration_valid

    # Independent hand calculation
    rms_a = float(np.sqrt(np.mean((fd_by_h[0.01] - fd_by_h[0.003]) ** 2)))
    sf_a = rms_a / math.sqrt(0.5 * (1.0 / 0.01**2 + 1.0 / 0.003**2))
    rms_b = float(np.sqrt(np.mean((fd_by_h[0.003] - fd_by_h[0.001]) ** 2)))
    sf_b = rms_b / math.sqrt(0.5 * (1.0 / 0.003**2 + 1.0 / 0.001**2))
    expected_sf = max(sf_a, sf_b)
    assert cal.empirical_s_f == pytest.approx(expected_sf, rel=1e-12, abs=0.0)

    n01 = expected_sf / (math.sqrt(2.0) * 0.1)
    n003 = expected_sf / (math.sqrt(2.0) * 0.03)
    expected_c = float(np.max(np.abs(fd_by_h[0.1] - fd_by_h[0.03]) + n01 + n003)) / (
        0.1**2 - 0.03**2
    )
    assert cal.empirical_curvature_c == pytest.approx(expected_c, rel=1e-12, abs=0.0)
    # Even if D(0.1) == D(0.03), C must stay strictly positive = (n(0.1)+n(0.03))/(0.1^2-0.03^2)
    fd_flat_big = {**fd_by_h, 0.1: fd_by_h[0.03].copy()}
    cal_flat = r3.calibrate_r3_from_fd_grid(fd_flat_big, geom_by_h)
    assert cal_flat.empirical_curvature_c == pytest.approx(
        (n01 + n003) / (0.1**2 - 0.03**2), rel=1e-12, abs=0.0
    )
    assert cal_flat.empirical_curvature_c > 0.0

    for h in r3.T4C_R3_H_GRID:
        expected_e = 3.0 * (expected_sf / (math.sqrt(2.0) * h) + expected_c * h * h)
        assert cal.E_by_h[h] == pytest.approx(expected_e, rel=1e-12, abs=0.0)
        expected_s = (
            max(float(np.linalg.norm(fd_by_h[h])) - math.sqrt(12.0) * expected_e, 0.0)
            / geom_by_h[h].spectral_norm
        )
        assert cal.h_stats[str(h)]["S_cal"] == pytest.approx(expected_s, rel=1e-12, abs=0.0)

    # Tie-breaking: zero-noise constant FD across all h => E(h)=0, E/S=0 for every h => pick h_grid[0]=0.1
    fd_exact_linear = {h: g_base.copy() for h in r3.T4C_R3_H_GRID}
    cal_tie = r3.calibrate_r3_from_fd_grid(fd_exact_linear, geom_by_h)
    assert cal_tie.calibration_valid
    assert cal_tie.frozen_h_star == r3.T4C_R3_H_GRID[0]
    assert cal_tie.frozen_h_adj == r3.T4C_R3_H_GRID[1]


def test_r3_analytic_surrogate_normal_pass_near_orth_and_all_6_negative_controls() -> None:
    surrogate = _AnalyticSurrogate(shape=(6, 20), seed=4242)
    theta0 = (np.random.default_rng(r3.T4C_R3_SEED_THETA).standard_normal((6, 20)) * 0.5).astype(
        np.float32
    )
    v_cal = r3.generate_orthonormal_directions(
        r3.T4C_R3_SEED_CAL, r3.T4C_R3_NUM_CAL_DIRS, (6, 20)
    )

    # Build a 12-dir holdout orthogonal to v_cal where dir[0] is deliberately constructed
    # almost EXACTLY orthogonal to grad_true (diagnostic SNR ~ 0 << 10) to verify:
    # (a) normal AD still PASSES without false INCONCLUSIVE;
    # (b) injecting an error ONLY along dir[0] still FAILS (no low-SNR exemption!).
    g_main = surrogate.grad_exact(theta0, profile_grad=True, direct_weight=0.0)
    v_ho_raw = r3.generate_orthonormal_directions(
        r3.T4C_R3_SEED_HOLDOUT, r3.T4C_R3_NUM_HOLDOUT_DIRS, (6, 20), exclude=v_cal
    )
    # Orthogonalize dir[0] against BOTH span(v_cal) AND g_main (project g_main perp to v_cal first)
    g_perp = g_main.reshape(-1).astype(np.float64).copy()
    for _ in range(2):
        for row in v_cal:
            r = row.reshape(-1).astype(np.float64)
            g_perp -= float(np.dot(g_perp, r)) * r
    g_perp /= np.linalg.norm(g_perp)
    v0 = v_ho_raw[0].reshape(-1).astype(np.float64)
    for _ in range(2):
        for row in v_cal:
            r = row.reshape(-1).astype(np.float64)
            v0 -= float(np.dot(v0, r)) * r
        v0 -= float(np.dot(v0, g_perp)) * g_perp
    v0 /= np.linalg.norm(v0)
    ho_list = [v0]
    for idx in range(1, 12):
        vi = v_ho_raw[idx].reshape(-1).astype(np.float64)
        for _ in range(2):
            for row in v_cal:
                r = row.reshape(-1).astype(np.float64)
                vi -= float(np.dot(vi, r)) * r
            for prev in ho_list:
                vi -= float(np.dot(vi, prev)) * prev
        ho_list.append(vi / np.linalg.norm(vi))
    v_ho = np.stack([x.astype(np.float32) for x in ho_list], axis=0).reshape((12, 6, 20))
    assert r3.orthogonality_diagnostics(v_cal, v_ho)["cross_max_abs_dot"] < 1e-6

    # --- Main pure-model & complete_sum calibrations (pure forward, ZERO AD!) ---
    cal_geoms = {h: r3.build_fp32_perturbation_batch(theta0, v_cal, h) for h in r3.T4C_R3_H_GRID}
    cal_fd_main = {h: _eval_batch_fd(surrogate, cal_geoms[h], direct_weight=0.0) for h in r3.T4C_R3_H_GRID}
    cal_fd_comp = {
        h: _eval_batch_fd(surrogate, cal_geoms[h], direct_weight=r3.T4C_R3_DIRECT_WEIGHT)
        for h in r3.T4C_R3_H_GRID
    }

    cal_main = r3.calibrate_r3_from_fd_grid(cal_fd_main, cal_geoms)
    cal_comp = r3.calibrate_r3_from_fd_grid(cal_fd_comp, cal_geoms)
    assert cal_main.calibration_valid and cal_main.frozen_h_star is not None and cal_main.frozen_h_adj is not None
    assert cal_comp.calibration_valid and cal_comp.frozen_h_star is not None and cal_comp.frozen_h_adj is not None

    # --- Independent Holdout (main + complete_sum) ---
    ho_geom_main_s = r3.build_fp32_perturbation_batch(theta0, v_ho, cal_main.frozen_h_star)
    ho_geom_main_a = r3.build_fp32_perturbation_batch(theta0, v_ho, cal_main.frozen_h_adj)
    fd_ho_main_s = _eval_batch_fd(surrogate, ho_geom_main_s, direct_weight=0.0)
    fd_ho_main_a = _eval_batch_fd(surrogate, ho_geom_main_a, direct_weight=0.0)

    res_main = r3.evaluate_r3_holdout(
        cal_main, fd_ho_main_s, fd_ho_main_a, ho_geom_main_s, ho_geom_main_a, g_main
    )
    assert res_main["passed"], res_main["failure_reasons"]
    assert res_main["pass_count"] == 12 and res_main["fail_count"] == 0
    # Confirm dir[0] genuinely had near-zero diagnostic SNR (< 5) yet passed cleanly!
    assert res_main["directions"][0]["diagnostic_snr"] < 5.0
    assert res_main["directions"][0]["verdict"] == "PASS"

    # Low-SNR direction MUST NOT be exempted from residual checks: corrupting ONLY dir[0] must FAIL!
    assert cal_main.frozen_E_star is not None
    g_corrupt_dir0 = g_main + (3.0 * cal_main.frozen_E_star) * ho_geom_main_s.q_f64[0]
    res_corrupt_dir0 = r3.evaluate_r3_holdout(
        cal_main, fd_ho_main_s, fd_ho_main_a, ho_geom_main_s, ho_geom_main_a, g_corrupt_dir0
    )
    assert not res_corrupt_dir0["passed"]
    assert res_corrupt_dir0["directions"][0]["verdict"] == "FAIL"
    assert res_corrupt_dir0["fail_count"] == 1

    ho_geom_comp_s = r3.build_fp32_perturbation_batch(theta0, v_ho, cal_comp.frozen_h_star)
    ho_geom_comp_a = r3.build_fp32_perturbation_batch(theta0, v_ho, cal_comp.frozen_h_adj)
    fd_ho_comp_s = _eval_batch_fd(surrogate, ho_geom_comp_s, direct_weight=r3.T4C_R3_DIRECT_WEIGHT)
    fd_ho_comp_a = _eval_batch_fd(surrogate, ho_geom_comp_a, direct_weight=r3.T4C_R3_DIRECT_WEIGHT)
    g_comp = surrogate.grad_exact(theta0, profile_grad=True, direct_weight=r3.T4C_R3_DIRECT_WEIGHT)
    res_comp = r3.evaluate_r3_holdout(
        cal_comp, fd_ho_comp_s, fd_ho_comp_a, ho_geom_comp_s, ho_geom_comp_a, g_comp
    )
    assert res_comp["passed"], res_comp["failure_reasons"]

    # --- Negative Controls 1-5 on Independent Holdout ---
    g_no_prof = surrogate.grad_exact(theta0, profile_grad=False, direct_weight=0.0)
    nc_prof = r3.evaluate_r3_negative_control("dropped_profile_grad", cal_main, fd_ho_main_s, ho_geom_main_s, g_no_prof)
    assert nc_prof["rejected"], nc_prof

    g_no_dir = surrogate.grad_exact(theta0, profile_grad=True, direct_weight=0.0)
    nc_dir = r3.evaluate_r3_negative_control("dropped_direct_var", cal_comp, fd_ho_comp_s, ho_geom_comp_s, g_no_dir)
    assert nc_dir["rejected"], nc_dir

    for nc_name, g_bug in (
        ("zero_grad", np.zeros_like(g_main)),
        ("negated_grad", -g_main),
        ("double_grad", 2.0 * g_main),
    ):
        nc = r3.evaluate_r3_negative_control(nc_name, cal_main, fd_ho_main_s, ho_geom_main_s, g_bug)
        assert nc["rejected"], nc
        assert nc["margin_over_E_star"] > 10.0

    # --- Negative Control 6: Matched-Forward Independent Calibration & Holdout for Duplicate Binding ---
    v_dup_cal = r3.generate_orthonormal_directions(
        r3.T4C_R3_SEED_DUP_CAL, r3.T4C_R3_NUM_CAL_DIRS, (6, 20)
    )
    v_dup_ho = r3.generate_orthonormal_directions(
        r3.T4C_R3_SEED_DUP_HOLDOUT, r3.T4C_R3_NUM_HOLDOUT_DIRS, (6, 20), exclude=v_dup_cal
    )
    dup_cal_geoms = {
        h: r3.build_fp32_perturbation_batch(theta0, v_dup_cal, h) for h in r3.T4C_R3_H_GRID
    }
    dup_cal_fd = {
        h: _eval_batch_fd(surrogate, dup_cal_geoms[h], duplicate_bind_first=True)
        for h in r3.T4C_R3_H_GRID
    }
    cal_dup = r3.calibrate_r3_from_fd_grid(dup_cal_fd, dup_cal_geoms)
    assert cal_dup.calibration_valid and cal_dup.frozen_h_star is not None and cal_dup.frozen_h_adj is not None

    dup_ho_s = r3.build_fp32_perturbation_batch(theta0, v_dup_ho, cal_dup.frozen_h_star)
    dup_ho_a = r3.build_fp32_perturbation_batch(theta0, v_dup_ho, cal_dup.frozen_h_adj)
    fd_dup_ho_s = _eval_batch_fd(surrogate, dup_ho_s, duplicate_bind_first=True)
    fd_dup_ho_a = _eval_batch_fd(surrogate, dup_ho_a, duplicate_bind_first=True)

    # Matched-forward correct duplicate-binding gradient PASSES
    g_dup_ok = surrogate.grad_exact(theta0, duplicate_bind_first=True, duplicate_overwrite_bug=False)
    res_dup_ok = r3.evaluate_r3_holdout(cal_dup, fd_dup_ho_s, fd_dup_ho_a, dup_ho_s, dup_ho_a, g_dup_ok)
    assert res_dup_ok["passed"], res_dup_ok["failure_reasons"]

    # Overwrite bug on matched-forward holdout is REJECTED
    g_dup_bug = surrogate.grad_exact(theta0, duplicate_bind_first=True, duplicate_overwrite_bug=True)
    nc_dup = r3.evaluate_r3_negative_control(
        "duplicate_binding_overwrite", cal_dup, fd_dup_ho_s, dup_ho_s, g_dup_bug
    )
    assert nc_dup["rejected"], nc_dup


def test_r3_stop_conditions_must_block_pass() -> None:
    shape = (6, 20)
    theta0 = (np.random.default_rng(8810).standard_normal(shape) * 0.5).astype(np.float32)
    v_cal = r3.generate_orthonormal_directions(8811, 12, shape)
    v_ho = r3.generate_orthonormal_directions(8812, 12, shape, exclude=v_cal)
    cal_geoms = {h: r3.build_fp32_perturbation_batch(theta0, v_cal, h) for h in r3.T4C_R3_H_GRID}

    # 1. Calibration adjacent-step incompatibility (outlier jump at h=0.01)
    g_vec = np.ones(12, dtype=np.float64) * 2.0
    fd_incompat = {
        0.1: g_vec.copy(),
        0.03: g_vec.copy(),
        0.01: g_vec.copy(),
        0.003: g_vec.copy(),
        0.001: g_vec.copy(),
    }
    # Put a large spike ONLY on direction 0 at h=0.01 (so small-h RMS is diluted by sqrt(12)
    # while max_abs_diff on (0.03, 0.01) exceeds E(0.03) + E(0.01)!)
    fd_incompat[0.01][0] += 0.05
    cal_bad_step = r3.calibrate_r3_from_fd_grid(fd_incompat, cal_geoms)
    assert not cal_bad_step.all_adjacent_compatible
    assert not cal_bad_step.calibration_valid
    assert cal_bad_step.frozen_h_star is None
    assert any("calibration_adjacent_step_incompatible" in r for r in cal_bad_step.failure_reasons)

    # 2. No feasible h within 0.005 ceiling (huge noise relative to signal)
    rng = np.random.default_rng(8813)
    fd_noisy = {
        h: np.ones(12, dtype=np.float64) * 0.05 + rng.standard_normal(12) * (0.002 / h)
        for h in r3.T4C_R3_H_GRID
    }
    cal_no_h = r3.calibrate_r3_from_fd_grid(fd_noisy, cal_geoms)
    assert not cal_no_h.calibration_valid
    assert cal_no_h.frozen_h_star is None
    assert "no_feasible_h_within_ceiling" in cal_no_h.failure_reasons

    # Build a valid baseline calibration for holdout stop-condition tests
    surrogate = _AnalyticSurrogate(shape=shape, seed=4242)
    fd_ok = {h: _eval_batch_fd(surrogate, cal_geoms[h]) for h in r3.T4C_R3_H_GRID}
    cal_ok = r3.calibrate_r3_from_fd_grid(fd_ok, cal_geoms)
    assert cal_ok.calibration_valid and cal_ok.frozen_h_star is not None and cal_ok.frozen_h_adj is not None
    assert cal_ok.frozen_E_star is not None and cal_ok.frozen_E_adj is not None

    ho_s = r3.build_fp32_perturbation_batch(theta0, v_ho, cal_ok.frozen_h_star)
    ho_a = r3.build_fp32_perturbation_batch(theta0, v_ho, cal_ok.frozen_h_adj)
    fd_ho_s = _eval_batch_fd(surrogate, ho_s)
    fd_ho_a = _eval_batch_fd(surrogate, ho_a)
    g_true = surrogate.grad_exact(theta0)

    # 3. Holdout adjacent-h incompatibility must fail (and NOT enlarge E*!)
    fd_ho_a_bad = fd_ho_a.copy()
    fd_ho_a_bad[0] += 2.0 * (cal_ok.frozen_E_star + cal_ok.frozen_E_adj)
    res_step_bad = r3.evaluate_r3_holdout(cal_ok, fd_ho_s, fd_ho_a_bad, ho_s, ho_a, g_true)
    assert not res_step_bad["passed"]
    assert not res_step_bad["holdout_adjacent_step_check"]["compatible"]
    assert res_step_bad["frozen_E_star"] == cal_ok.frozen_E_star

    # 4. Insufficient holdout signal (S_holdout == 0 or E*/S_holdout > 0.005) must fail
    fd_weak = np.zeros_like(fd_ho_s)
    res_weak = r3.evaluate_r3_holdout(cal_ok, fd_weak, fd_weak, ho_s, ho_a, np.zeros_like(g_true))
    assert not res_weak["passed"]
    assert not res_weak["holdout_scale_valid"]
    assert res_weak["S_holdout"] == 0.0

    # 5. Non-finite AD gradient must fail
    g_nan = g_true.copy()
    g_nan[0, 0] = np.nan
    res_nan = r3.evaluate_r3_holdout(cal_ok, fd_ho_s, fd_ho_a, ho_s, ho_a, g_nan)
    assert not res_nan["passed"]
    assert "grad_ad_non_finite" in res_nan["failure_reasons"]


def test_r3_unmodified_blind_holdout_non_enlargement_and_no_eager_jax() -> None:
    import ast

    # Pure-NumPy protocol module must never import jax or alphafold3 (safe under multi-file pytest)
    tree = ast.parse(Path(r3.__file__).read_text(encoding="utf-8"), filename=str(r3.__file__))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                assert root_pkg not in {"jax", "alphafold3", "tokamax", "haiku"}
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_pkg = node.module.split(".")[0]
            assert root_pkg not in {"jax", "alphafold3", "tokamax", "haiku"}

    surrogate = _AnalyticSurrogate(shape=(6, 20), seed=4242)
    theta0 = (np.random.default_rng(r3.T4C_R3_SEED_THETA).standard_normal((6, 20)) * 0.5).astype(
        np.float32
    )
    v_cal = r3.generate_orthonormal_directions(
        r3.T4C_R3_SEED_CAL, r3.T4C_R3_NUM_CAL_DIRS, (6, 20)
    )
    v_ho = r3.generate_orthonormal_directions(
        r3.T4C_R3_SEED_HOLDOUT, r3.T4C_R3_NUM_HOLDOUT_DIRS, (6, 20), exclude=v_cal
    )
    cal_geoms = {h: r3.build_fp32_perturbation_batch(theta0, v_cal, h) for h in r3.T4C_R3_H_GRID}
    cal_fd = {h: _eval_batch_fd(surrogate, cal_geoms[h]) for h in r3.T4C_R3_H_GRID}
    cal = r3.calibrate_r3_from_fd_grid(cal_fd, cal_geoms)
    assert cal.calibration_valid and cal.frozen_h_star is not None and cal.frozen_h_adj is not None
    assert cal.frozen_E_star is not None

    ho_s = r3.build_fp32_perturbation_batch(theta0, v_ho, cal.frozen_h_star)
    ho_a = r3.build_fp32_perturbation_batch(theta0, v_ho, cal.frozen_h_adj)
    fd_ho_s = _eval_batch_fd(surrogate, ho_s)
    fd_ho_a = _eval_batch_fd(surrogate, ho_a)
    g_true = surrogate.grad_exact(theta0)

    res = r3.evaluate_r3_holdout(cal, fd_ho_s, fd_ho_a, ho_s, ho_a, g_true)
    assert res["passed"], res["failure_reasons"]
    assert res["frozen_E_star"] == cal.frozen_E_star

    # When holdout signal is scaled down so E*/S_holdout > 0.005 (while still > 0),
    # holdout_scale_valid MUST be False and frozen_E_star MUST remain unchanged!
    # Pick target S_holdout = E* / 0.01 (rel_budget = 0.01 > 0.005 ceiling)
    target_norm = (
        (cal.frozen_E_star / 0.01) * ho_s.spectral_norm + math.sqrt(12.0) * cal.frozen_E_star
    )
    scale_factor = target_norm / float(np.linalg.norm(fd_ho_s))
    fd_scaled = fd_ho_s * scale_factor
    res_marginal = r3.evaluate_r3_holdout(
        cal, fd_scaled, fd_scaled, ho_s, ho_a, g_true * scale_factor
    )
    assert res_marginal["S_holdout"] > 0.0
    assert res_marginal["E_over_S_holdout"] > cal.ceiling
    assert not res_marginal["holdout_scale_valid"]
    assert not res_marginal["passed"]
    assert res_marginal["frozen_E_star"] == cal.frozen_E_star
