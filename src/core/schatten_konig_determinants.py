#!/usr/bin/env python3
"""
schatten_konig_determinants.py
==============================
Higher-Order Schatten-Konig Regularized Determinants det_p(I +/- H_{omega,a})
for p > 1/omega and omega -> 0+ Parity-Reflection Anomaly Cancellation.

Complements `Lean: HilbertPolya.SchattenKonigDeterminant` with high-precision
numerical verification of:
1. Exact continuous odd cyclic traces T_1(omega, a), T_3(omega, a), T_5(omega, a)
   computed via the exact inverse odd-circulant cyclic-sum Jacobian |det d(t)/d(u)| = 1/2
   and analytic u_{2k+1} -> K_omega^{<1>} boundary collapse, cross-checked against
   3D u-polytope QMC and high-M discrete Galerkin traces Tr(H_{gal}^{2k+1}).
2. Singular-value decay s_j(H_{omega,a}) ~ j^{-omega} across omega in (0.60, 0.40, 0.28, 0.22),
   demonstrating exact Schatten class boundaries omega = 1/2, 1/3, 1/5
   (sum s_j^p < inf iff p > 1/omega) and divergence of discrete sum |lambda_j|^3 for
   omega <= 1/3 while continuous T_3(omega, a) stays finite for all omega > 0.
3. Regularized Konig scale factor
      m_omega^{(p)}(a) = (det_p(I + H)/det_p(I - H)) * exp(2 * sum_{k < p//2} T_{2k+1}/(2k+1))
   for p = 2 (omega = 0.60), p = 4 (omega = 0.40, 0.28), p = 6 (omega = 0.22),
   converging cleanly to the trace-free resolvent identity m_omega(a) = 1 / tilde_A_a(0),
   alongside exact even-counterterm cancellation det_{2m} == det_{2m+1} and order-p step
   invariance m^{(p)} vs m^{(p+2)}.
4. Fixed-a omega -> 0+ anomaly cancellation across balanced parity subspaces (Tr(R_L^{2k+1}) = 0):
   individual +/- log(1/omega) divergences and +/- 1 odd Konig counterterms cancel
   pairwise between parity partners, matching the finite trace-free parity-Schur limit.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Sequence, Tuple

import mpmath as mp
import numpy as np
from scipy import special
from scipy.interpolate import PchipInterpolator
from scipy.stats import qmc

from canonical_hamiltonian import jordan_c_omega, suzuki_g_omega_log
from omega_zero_limit import (
    K1_omega_log_mp,
    build_ibp_hankel_galerkin,
    compute_continuum_m_omega_stieltjes,
)
from post_grh_infinite_horizon import (
    _eval_Ba_deriv0_and_m_streaming,
    _eval_orthonormal_legendre_matrix,
    build_suzuki_hankel_streaming,
    smooth_cusp_grade_power,
)


# ============================================================================
# Part 1: Cusp-Adapted K_omega^{<1>} Interpolator & Continuous Odd Traces
# ============================================================================

def _build_k1_interpolator(
    a: float,
    omega: float,
    dps: int = 40,
    n_tab_per_seg: int = 220,
) -> Tuple[Callable[[np.ndarray], np.ndarray], List[float], float]:
    """
    Build a high-accuracy piecewise PCHIP evaluator for K_omega^{<1>}(s) on [0, 2*ln(a)],
    graded in eta = ((s - lo) / (hi - lo))^{min(omega, 1)} across every cusp s = ln(n)
    so fractional cusp slopes s^{omega} are resolved without loss of accuracy.
    """
    L = math.log(a)
    max_n = int(math.floor(a * a))
    cuts: List[float] = [0.0]
    for n in range(2, max_n + 1):
        ln_n = math.log(n)
        if ln_n < 2.0 * L - 1e-13:
            cuts.append(ln_n)
    cuts.append(2.0 * L)

    pw = omega if omega < 1.0 else 1.0
    pchip_segs: List[Tuple[float, float, float, PchipInterpolator]] = []

    with mp.workdps(dps):
        w_mp = mp.mpf(str(omega))
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            ds = hi - lo
            etas = np.linspace(0.0, 1.0, n_tab_per_seg)
            s_tab = lo + ds * (etas ** (1.0 / pw))
            k1_tab = np.array(
                [float(K1_omega_log_mp(mp.mpf(float(sv)), w_mp)) for sv in s_tab],
                dtype=float,
            )
            pchip_segs.append((lo, hi, ds, PchipInterpolator(etas, k1_tab)))
        k1_end = float(K1_omega_log_mp(mp.mpf(2.0 * L), w_mp))

    def eval_k1(s_arr: np.ndarray) -> np.ndarray:
        s_a = np.asarray(s_arr, dtype=float)
        out = np.zeros_like(s_a, dtype=float)
        for lo, hi, ds, interp in pchip_segs:
            mask = (s_a > lo) & (s_a <= hi + 1e-14)
            if np.any(mask):
                eta_q = np.clip((s_a[mask] - lo) / ds, 0.0, 1.0) ** pw
                out[mask] = interp(eta_q)
        return out

    return eval_k1, cuts, k1_end


def _eval_kappa_omega_vec(
    u_arr: np.ndarray,
    omega: float,
    max_n: int,
    c_vals: Sequence[float],
    ln_table: Sequence[float],
    exact_cusp_n: int | None = None,
    exact_delta: np.ndarray | None = None,
) -> np.ndarray:
    """
    Evaluate kappa_omega(s) = e^{s/2} * h_omega(e^s) cleanly in log-coordinates,
    passing exact `delta` at a cusp threshold ln(n) to prevent float64 underflow.
    """
    acc = np.zeros_like(u_arr, dtype=float)
    for n in range(1, max_n + 1):
        if exact_cusp_n is not None and exact_delta is not None and n == exact_cusp_n:
            sig = exact_delta
        else:
            sig = u_arr - ln_table[n - 1]
        mask = sig > 0.0
        if np.any(mask):
            acc[mask] += c_vals[n - 1] * suzuki_g_omega_log(sig[mask], omega)
    return np.exp(-0.5 * u_arr) * acc


def _compute_T3_u2d_kink_split(
    a: float,
    omega: float,
    eval_k1: Callable[[np.ndarray], np.ndarray],
    cuts: Sequence[float],
    n_gl: int = 18,
) -> float:
    """
    Compute the exact 3-cycle continuous trace
        T_3(omega, a) = int_{[-L,L]^3} kappa(t1+t2) kappa(t2+t3) kappa(t3+t1) dt1 dt2 dt3
    via the exact odd-circulant change of variables
        u1 = t1+t2, u2 = t2+t3, u3 = t3+t1,  |det d(t)/d(u)| = 1/2.
    For (u1, u2) in [0, 2L]^2, u3 spans [max(0, u1+u2-2L), 2L-|u1-u2|], so the u3
    integral collapses analytically to K_1(2L - |u1-u2|) - K_1(max(0, u1+u2-2L)),
    and symmetry u2 <= u1 (factor 2 * 1/2 = 1) with full kink/cusp splitting yields
    machine-grade accuracy across all omega > 0.
    """
    L = math.log(a)
    max_n = int(math.floor(a * a))
    c_vals = [jordan_c_omega(n, omega) for n in range(1, max_n + 1)]
    ln_table = [math.log(n) for n in range(1, max_n + 1)]
    ln_cuts = [lv for lv in ln_table if lv < 2.0 * L - 1e-13]

    gp = max(6, int(math.ceil(5.0 / omega))) if omega < 1.0 else 6
    gx, gw = special.roots_legendre(n_gl)
    vx = 0.5 * (1.0 + gx)
    vw = 0.5 * gw

    def find_cusp(x: float) -> int | None:
        for idx_n, lv in enumerate(ln_table, start=1):
            if abs(x - lv) < 1e-12:
                return idx_n
        return None

    u1_breaks = set(cuts) | {L}
    for c in ln_cuts:
        if 0.0 < 2.0 * L - c < 2.0 * L:
            u1_breaks.add(2.0 * L - c)
        for c2 in ln_cuts:
            for pt in (
                0.5 * (2.0 * L - c + c2),
                0.5 * (2.0 * L + c - c2),
                2.0 * L + c - c2,
            ):
                if 0.0 < pt < 2.0 * L:
                    u1_breaks.add(pt)
    u1_sorted = sorted(u1_breaks)
    u1_clean = [u1_sorted[0]]
    for c in u1_sorted[1:]:
        if c - u1_clean[-1] > 1e-12:
            u1_clean.append(c)
    if u1_clean[-1] < 2.0 * L - 1e-12:
        u1_clean.append(2.0 * L)
    else:
        u1_clean[-1] = 2.0 * L

    total = 0.0
    for lo1, hi1 in zip(u1_clean[:-1], u1_clean[1:]):
        mid1 = 0.5 * (lo1 + hi1)
        d1_l = (mid1 - lo1) * (vx ** gp)
        u1_l = lo1 + d1_l
        w1_l = (mid1 - lo1) * gp * (vx ** (gp - 1)) * vw * _eval_kappa_omega_vec(
            u1_l, omega, max_n, c_vals, ln_table, find_cusp(lo1), d1_l
        )
        d1_r = (hi1 - mid1) * (vx ** gp)
        u1_r = hi1 - d1_r
        w1_r = (hi1 - mid1) * gp * (vx ** (gp - 1)) * vw * _eval_kappa_omega_vec(
            u1_r, omega, max_n, c_vals, ln_table
        )
        for u1, w1 in zip(np.concatenate([u1_l, u1_r]), np.concatenate([w1_l, w1_r])):
            kinks = [0.0, u1] + [c for c in cuts if 0.0 < c < u1]
            if 0.0 < 2.0 * L - u1 < u1:
                kinks.append(2.0 * L - u1)
            for c in ln_cuts:
                for pt in (u1 - (2.0 * L - c), 2.0 * L + c - u1):
                    if 0.0 < pt < u1:
                        kinks.append(pt)
            kinks_sorted = sorted(kinks)
            uk = [kinks_sorted[0]]
            for k in kinks_sorted[1:]:
                if k - uk[-1] > 1e-12:
                    uk.append(k)
            if uk[-1] < u1 - 1e-12:
                uk.append(u1)
            else:
                uk[-1] = u1

            inner = 0.0
            for lo2, hi2 in zip(uk[:-1], uk[1:]):
                mid2 = 0.5 * (lo2 + hi2)
                d2_l = (mid2 - lo2) * (vx ** gp)
                u2_l = lo2 + d2_l
                w2_l = (mid2 - lo2) * gp * (vx ** (gp - 1)) * vw * _eval_kappa_omega_vec(
                    u2_l, omega, max_n, c_vals, ln_table, find_cusp(lo2), d2_l
                )
                d2_r = (hi2 - mid2) * (vx ** gp)
                u2_r = hi2 - d2_r
                w2_r = (hi2 - mid2) * gp * (vx ** (gp - 1)) * vw * _eval_kappa_omega_vec(
                    u2_r, omega, max_n, c_vals, ln_table
                )
                u2_seg = np.concatenate([u2_l, u2_r])
                wk2_seg = np.concatenate([w2_l, w2_r])
                b3 = 2.0 * L - (u1 - u2_seg)
                a3 = np.maximum(0.0, u1 + u2_seg - 2.0 * L)
                inner += float(np.dot(wk2_seg, eval_k1(b3) - eval_k1(a3)))
            total += float(w1) * inner
    return total


def _map_sobol_u_coords(
    v_col: np.ndarray,
    cuts: Sequence[float],
    omega: float,
    max_n: int,
    c_vals: Sequence[float],
    ln_table: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Map uniform Sobol points v in (0, 1) across cusp segments [lo, hi] via
    importance weights proportional to (hi - lo)^{min(omega, 1)} and exact
    power coordinate delta = ds * x^{1 / min(omega, 1)}, absorbing s^{omega - 1}.
    """
    pw = min(omega, 1.0)
    ds_list = [hi - lo for lo, hi in zip(cuts[:-1], cuts[1:])]
    weights = np.array([ds ** pw for ds in ds_list], dtype=float)
    probs = weights / np.sum(weights)
    cdf = np.concatenate([[0.0], np.cumsum(probs)])

    seg_idx = np.minimum(np.searchsorted(cdf[1:], v_col, side="right"), len(ds_list) - 1)
    x_loc = np.clip((v_col - cdf[seg_idx]) / probs[seg_idx], 1e-15, 1.0)
    u = np.empty_like(v_col, dtype=float)
    w = np.empty_like(v_col, dtype=float)
    kap = np.zeros_like(v_col, dtype=float)

    for si, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        m_s = seg_idx == si
        if not np.any(m_s):
            continue
        ds = hi - lo
        xs = x_loc[m_s]
        delta = ds * (xs ** (1.0 / pw))
        u_s = lo + delta
        w_s = (1.0 / probs[si]) * (ds / pw) * (xs ** (1.0 / pw - 1.0))
        kap_s = _eval_kappa_omega_vec(
            u_s, omega, max_n, c_vals, ln_table, exact_cusp_n=si + 1, exact_delta=delta
        )
        u[m_s] = u_s
        w[m_s] = w_s
        kap[m_s] = kap_s
    return u, w * kap


def _compute_T3_u3d_qmc(
    a: float,
    omega: float,
    cuts: Sequence[float],
    m_pow: int = 16,
) -> Tuple[float, float]:
    """
    Independent 3D verification of T_3(omega, a) directly in (u1, u2, u3) in [0, 2L]^3
    using the exact inverse cyclic-sum constraint max(|t1|, |t2|, |t3|) <= L
    where t1 = (u1 - u2 + u3)/2, t2 = (u1 + u2 - u3)/2, t3 = (-u1 + u2 + u3)/2
    and Jacobian |det d(t)/d(u)| = 1/2.
    """
    L = math.log(a)
    max_n = int(math.floor(a * a))
    c_vals = [jordan_c_omega(n, omega) for n in range(1, max_n + 1)]
    ln_table = [math.log(n) for n in range(1, max_n + 1)]

    V = qmc.Sobol(d=3, scramble=True, seed=103).random_base2(m=m_pow)
    u1, wk1 = _map_sobol_u_coords(V[:, 0], cuts, omega, max_n, c_vals, ln_table)
    u2, wk2 = _map_sobol_u_coords(V[:, 1], cuts, omega, max_n, c_vals, ln_table)
    u3, wk3 = _map_sobol_u_coords(V[:, 2], cuts, omega, max_n, c_vals, ln_table)

    t1 = 0.5 * (u1 - u2 + u3)
    t2 = 0.5 * (u1 + u2 - u3)
    t3 = 0.5 * (-u1 + u2 + u3)
    mask = (np.abs(t1) <= L) & (np.abs(t2) <= L) & (np.abs(t3) <= L)

    vals = np.zeros_like(u1)
    vals[mask] = 0.5 * wk1[mask] * wk2[mask] * wk3[mask]
    return float(np.mean(vals)), float(np.std(vals) / math.sqrt(len(vals)))


def _compute_T5_u4d_qmc(
    a: float,
    omega: float,
    eval_k1: Callable[[np.ndarray], np.ndarray],
    cuts: Sequence[float],
    m_pow: int = 17,
) -> Tuple[float, float]:
    """
    Compute the 5-cycle continuous trace T_5(omega, a) via the exact 5x5 odd-circulant
    inverse cyclic-sum map u_i = t_i + t_{(i+1) mod 5} (|det d(t)/d(u)| = 1/2) with
    analytic u_5 integration over [a_5, b_5] yielding K_1(b_5) - K_1(a_5).
    """
    L = math.log(a)
    max_n = int(math.floor(a * a))
    c_vals = [jordan_c_omega(n, omega) for n in range(1, max_n + 1)]
    ln_table = [math.log(n) for n in range(1, max_n + 1)]

    V = qmc.Sobol(d=4, scramble=True, seed=42).random_base2(m=m_pow)
    u1, wk1 = _map_sobol_u_coords(V[:, 0], cuts, omega, max_n, c_vals, ln_table)
    u2, wk2 = _map_sobol_u_coords(V[:, 1], cuts, omega, max_n, c_vals, ln_table)
    u3, wk3 = _map_sobol_u_coords(V[:, 2], cuts, omega, max_n, c_vals, ln_table)
    u4, wk4 = _map_sobol_u_coords(V[:, 3], cuts, omega, max_n, c_vals, ln_table)

    S1 = u1 - u2 + u3 - u4
    S2 = u1 + u2 - u3 + u4
    S3 = -u1 + u2 + u3 - u4
    S4 = u1 - u2 + u3 + u4
    S5 = -u1 + u2 - u3 + u4

    a5 = np.maximum.reduce(
        [np.zeros_like(S1), -2.0 * L - S1, S2 - 2.0 * L, -2.0 * L - S3, S4 - 2.0 * L, -2.0 * L - S5]
    )
    b5 = np.minimum.reduce(
        [np.full_like(S1, 2.0 * L), 2.0 * L - S1, S2 + 2.0 * L, 2.0 * L - S3, S4 + 2.0 * L, 2.0 * L - S5]
    )
    valid = b5 > a5
    vals = np.zeros_like(u1)
    vals[valid] = (
        0.5
        * wk1[valid]
        * wk2[valid]
        * wk3[valid]
        * wk4[valid]
        * (eval_k1(b5[valid]) - eval_k1(a5[valid]))
    )
    return float(np.mean(vals)), float(np.std(vals) / math.sqrt(len(vals)))


def compute_continuous_odd_traces(
    a: float,
    omega: float,
    dps: int = 40,
    max_order: int = 5,
    n_gl_t3: int = 18,
    m_pow_t5: int = 17,
    cross_check_u3d: bool = True,
) -> Dict[str, Any]:
    """
    Compute exact continuous odd cyclic traces for H_{omega,a} on L^2(-L, L) (L = ln a):
      - T_1(omega, a) = 0.5 * K_omega^{<1>}(2L)   (exact 1D in mpmath);
      - T_3(omega, a) via exact 2D kink-split cyclic-sum Jacobian |det d(t)/d(u)| = 1/2
        with analytic u_3 -> K_1 collapse, cross-checked against 3D u-polytope QMC;
      - T_5(omega, a) (when max_order >= 5) via exact 5x5 cyclic-sum Jacobian and
        analytic u_5 -> K_1 collapse.

    All T_{2k+1}(omega, a) remain strictly finite for ALL omega > 0 even when the
    operator H_{omega,a} leaves Schatten class S_{2k+1} (omega <= 1 / (2k + 1)).
    """
    if omega <= 0.0:
        raise ValueError("omega must be strictly positive.")
    if a <= 1.0:
        return {
            "a": float(a),
            "omega": float(omega),
            "L": 0.0,
            "max_n_cusps": 0,
            "T1": 0.0,
            "T3": 0.0,
            "T3_u3d_qmc": 0.0,
            "T3_u3d_se": 0.0,
            "T3_cross_diff": 0.0,
            "T5": 0.0,
            "T5_se": 0.0,
        }

    L = math.log(a)
    max_n = int(math.floor(a * a))
    eval_k1, cuts, k1_end = _build_k1_interpolator(a=a, omega=omega, dps=dps)
    t1 = 0.5 * k1_end
    t3 = _compute_T3_u2d_kink_split(a=a, omega=omega, eval_k1=eval_k1, cuts=cuts, n_gl=n_gl_t3)

    t3_qmc = 0.0
    t3_qmc_se = 0.0
    if cross_check_u3d:
        t3_qmc, t3_qmc_se = _compute_T3_u3d_qmc(a=a, omega=omega, cuts=cuts, m_pow=16)

    t5 = 0.0
    t5_se = 0.0
    if max_order >= 5:
        t5, t5_se = _compute_T5_u4d_qmc(
            a=a, omega=omega, eval_k1=eval_k1, cuts=cuts, m_pow=m_pow_t5
        )

    return {
        "a": float(a),
        "omega": float(omega),
        "L": float(L),
        "max_n_cusps": max_n,
        "T1": float(t1),
        "T3": float(t3),
        "T3_u3d_qmc": float(t3_qmc),
        "T3_u3d_se": float(t3_qmc_se),
        "T3_cross_diff": float(abs(t3 - t3_qmc)) if cross_check_u3d else 0.0,
        "T5": float(t5),
        "T5_se": float(t5_se),
    }


def compare_discrete_vs_continuous_traces(
    a: float = 1.25,
    omegas: Sequence[float] = (0.60, 0.40, 0.28, 0.22),
    n_basis_list: Sequence[int] = (40, 80, 120, 160),
    dps: int = 40,
) -> Dict[str, Any]:
    """
    Compare discrete Legendre-Galerkin traces Tr(H_{gal}^{2k+1}) and Schatten norms
    sum |lambda_j|^{2k+1} across increasing M against continuous traces T_{2k+1}(omega, a):
      - Discrete Tr(H^1) converges slowly (only O(M^{-omega}) / O(M^{-2*omega}) boundary lag)
        while sum |lambda_j| diverges for all omega <= 1.
      - Discrete Tr(H^3) converges at rate ~ M^{-3*omega}, while the Schatten-3 sum
        sum |lambda_j|^3 converges cleanly for omega > 1/3 and DIVERGES (~ M^{1 - 3*omega})
        for omega <= 1/3, whereas continuous T_3(omega, a) stays finite for all omega > 0.
      - Discrete Tr(H^5) and sum |lambda_j|^5 converge cleanly for all omega > 1/5 (incl. 0.22).
    """
    by_omega: Dict[str, Any] = {}
    m_arr = np.asarray([int(m) for m in n_basis_list], dtype=float)

    for om in omegas:
        cont = compute_continuous_odd_traces(a=a, omega=om, dps=dps, max_order=5, cross_check_u3d=False)
        rows: List[Dict[str, float]] = []
        for M in n_basis_list:
            H_gal, _, _ = build_suzuki_hankel_streaming(
                a=a, omega=om, n_basis=int(M), quad_s=max(240, 3 * int(M))
            )
            eigs = np.linalg.eigvalsh(H_gal)
            abs_eigs = np.abs(eigs)
            tr1 = float(np.sum(eigs))
            tr3 = float(np.sum(eigs ** 3))
            tr5 = float(np.sum(eigs ** 5))
            s1 = float(np.sum(abs_eigs))
            s3 = float(np.sum(abs_eigs ** 3))
            s5 = float(np.sum(abs_eigs ** 5))
            rows.append(
                {
                    "M": float(M),
                    "tr1_gal": tr1,
                    "tr1_err": abs(cont["T1"] - tr1),
                    "tr3_gal": tr3,
                    "tr3_err": abs(cont["T3"] - tr3),
                    "tr5_gal": tr5,
                    "tr5_err": abs(cont["T5"] - tr5),
                    "abs_sum_1": s1,
                    "abs_sum_3": s3,
                    "abs_sum_5": s5,
                }
            )

        slope_tr1_err = -float(
            np.polyfit(np.log(m_arr), np.log([max(r["tr1_err"], 1e-16) for r in rows]), 1)[0]
        )
        slope_tr3_err = -float(
            np.polyfit(np.log(m_arr), np.log([max(r["tr3_err"], 1e-16) for r in rows]), 1)[0]
        )
        abs_s3_growth = rows[-1]["abs_sum_3"] - rows[0]["abs_sum_3"]
        abs_s3_ratio = rows[-1]["abs_sum_3"] / max(rows[0]["abs_sum_3"], 1e-16)

        by_omega[f"{om:.2f}"] = {
            "omega": float(om),
            "T1_cont": cont["T1"],
            "T3_cont": cont["T3"],
            "T5_cont": cont["T5"],
            "in_S3": bool(om > 1.0 / 3.0),
            "in_S5": bool(om > 1.0 / 5.0),
            "tr1_err_decay_exponent": slope_tr1_err,
            "tr3_err_decay_exponent": slope_tr3_err,
            "abs_sum_3_growth": float(abs_s3_growth),
            "abs_sum_3_ratio_last_first": float(abs_s3_ratio),
            "rows": rows,
        }

    return {
        "a": float(a),
        "n_basis_list": [int(m) for m in n_basis_list],
        "by_omega": by_omega,
    }


# ============================================================================
# Part 2: Empirical Singular-Value Decay & Schatten Class Boundaries
# ============================================================================

def verify_schatten_class_boundaries(
    a: float = 1.25,
    omegas: Sequence[float] = (0.60, 0.40, 0.28, 0.22),
    n_basis: int = 160,
    m_growth: Sequence[int] = (40, 80, 120, 160),
    p_check: Sequence[int] = (2, 3, 4, 5, 6),
) -> Dict[str, Any]:
    """
    Verify empirical singular-value decay s_j(H_{omega,a}) ~ C * j^{-omega} across
    omega in (0.60, 0.40, 0.28, 0.22), together with partial Schatten sums
    S_p(M) = sum_{j=1}^M s_j^p across Schatten class boundaries omega = 1/2, 1/3, 1/5
    (sum s_j^p < inf iff p > 1/omega).
    """
    by_omega: Dict[str, Any] = {}
    j_lo, j_hi = 10, min(100, (n_basis * 5) // 8)
    idx_win = np.arange(j_lo, j_hi + 1, dtype=float)

    for om in omegas:
        H_high, _, L = build_suzuki_hankel_streaming(
            a=a, omega=om, n_basis=n_basis, quad_s=max(320, 3 * n_basis)
        )
        s_high = np.sort(np.abs(np.linalg.eigvalsh(H_high)))[::-1]
        fit_poly = np.polyfit(np.log(idx_win), np.log(s_high[j_lo - 1 : j_hi]), 1)
        decay_exponent = -float(fit_poly[0])
        prefactor = math.exp(float(fit_poly[1]))

        growth_by_p: Dict[int, List[float]] = {int(p): [] for p in p_check}
        for M in m_growth:
            H_m, _, _ = build_suzuki_hankel_streaming(
                a=a, omega=om, n_basis=int(M), quad_s=max(240, 3 * int(M))
            )
            s_m = np.abs(np.linalg.eigvalsh(H_m))
            for p in p_check:
                growth_by_p[int(p)].append(float(np.sum(s_m ** int(p))))

        schatten_membership: Dict[int, Dict[str, Any]] = {}
        for p in p_check:
            vals = growth_by_p[int(p)]
            rel_tail_inc = (vals[-1] - vals[-2]) / max(vals[-1], 1e-16)
            expected_finite = bool(int(p) * om > 1.0)
            schatten_membership[int(p)] = {
                "p": int(p),
                "p_times_omega": float(int(p) * om),
                "expected_in_Sp": expected_finite,
                "partial_sums": vals,
                "last_step_rel_increment": float(rel_tail_inc),
            }

        by_omega[f"{om:.2f}"] = {
            "omega": float(om),
            "critical_p": float(1.0 / om),
            "L": float(L),
            "op_norm": float(s_high[0]),
            "empirical_decay_exponent": decay_exponent,
            "exponent_abs_err": abs(decay_exponent - om),
            "prefactor": prefactor,
            "top_10_singular_values": s_high[:10].tolist(),
            "schatten_membership": schatten_membership,
        }

    return {
        "a": float(a),
        "n_basis": int(n_basis),
        "m_growth": [int(m) for m in m_growth],
        "fit_window": [j_lo, j_hi],
        "by_omega": by_omega,
    }


# ============================================================================
# Part 3: Konig p-Regularized Determinant Ratios & Order-p Invariance
# ============================================================================

def weierstrass_odd_log_remainder(eigs: np.ndarray, m_order: int) -> float:
    """
    Evaluate sum_j [log((1 + lam_j)/(1 - lam_j)) - 2 * sum_{k=0}^{m-1} lam_j^{2k+1}/(2k+1)]
    using log1p for cancellation-free evaluation.
    """
    acc = np.log1p(eigs) - np.log1p(-eigs)
    for k in range(m_order):
        pw = 2 * k + 1
        acc = acc - 2.0 * (eigs ** pw) / float(pw)
    return float(np.sum(acc))


def _explicit_konig_log_det_ratio(eigs: np.ndarray, p: int) -> float:
    """
    Direct evaluation of sum_j [log det_p(1 + lam_j) - log det_p(1 - lam_j)]
    including all counterterms n = 1 .. p-1 (both odd and even) to verify exact
    algebraic cancellation of even counterterms between det_{2m} and det_{2m+1}.
    """
    ct_plus = np.zeros_like(eigs, dtype=float)
    ct_minus = np.zeros_like(eigs, dtype=float)
    for n in range(1, p):
        ct_plus += ((-1.0) ** n) * (eigs ** n) / float(n)
        ct_minus += (eigs ** n) / float(n)
    return float(np.sum((np.log1p(eigs) + ct_plus) - (np.log1p(-eigs) + ct_minus)))


def compute_konig_regularized_m(
    a: float,
    omega: float,
    p: int,
    n_basis: int = 160,
    continuous_traces: Dict[str, Any] | None = None,
    dps: int = 40,
) -> Dict[str, Any]:
    """
    Compute Konig's p-regularized scale factor m_omega^{(p)}(a) for any p >= 2:
      m_omega^{(p)}(a) = (det_p(I + H) / det_p(I - H)) * exp(2 * sum_{k < p//2} T_{2k+1}/(2k+1))
    using exact continuous odd cyclic traces T_1, T_3, T_5.
    Also verifies exact equality between det_{2m}(I+H)/det_{2m}(I-H) and
    det_{2m+1}(I+H)/det_{2m+1}(I-H) (even-counterterm cancellation).
    """
    if p < 2 or p > 7:
        raise ValueError(f"Supported regularization orders are 2 <= p <= 7 (got {p}).")
    if a <= 1.0:
        return {
            "a": float(a),
            "omega": float(omega),
            "p": int(p),
            "m_order": int(p // 2),
            "m_omega_p": 1.0,
            "log_m_omega_p": 0.0,
            "log_det_p_ratio": 0.0,
            "even_counterterm_max_diff": 0.0,
            "discrete_trace_det1_collapse_diff": 0.0,
        }

    m_order = p // 2
    if continuous_traces is None:
        max_ord = max(1, 2 * m_order - 1)
        continuous_traces = compute_continuous_odd_traces(
            a=a, omega=omega, dps=dps, max_order=max_ord, cross_check_u3d=False
        )

    H_gal, _, _ = build_suzuki_hankel_streaming(
        a=a, omega=omega, n_basis=n_basis, quad_s=max(320, 3 * n_basis)
    )
    eigs = np.linalg.eigvalsh(H_gal)
    op_norm = float(np.max(np.abs(eigs)))
    if op_norm >= 1.0:
        raise RuntimeError(f"Contraction violated at a={a}, omega={omega}: ||H||={op_norm}")

    log_det_weierstrass = weierstrass_odd_log_remainder(eigs, m_order)
    log_det_even = _explicit_konig_log_det_ratio(eigs, 2 * m_order)
    log_det_odd = _explicit_konig_log_det_ratio(eigs, 2 * m_order + 1)
    even_cancel_diff = max(
        abs(log_det_even - log_det_weierstrass),
        abs(log_det_odd - log_det_weierstrass),
    )

    trace_map = {
        0: float(continuous_traces["T1"]),
        1: float(continuous_traces.get("T3", 0.0)),
        2: float(continuous_traces.get("T5", 0.0)),
    }
    log_counterterm_cont = 0.0
    log_counterterm_disc = 0.0
    for k in range(m_order):
        pw = 2 * k + 1
        log_counterterm_cont += 2.0 * trace_map[k] / float(pw)
        log_counterterm_disc += 2.0 * float(np.sum(eigs ** pw)) / float(pw)

    log_m_reg = log_det_weierstrass + log_counterterm_cont
    m_reg = math.exp(log_m_reg)
    log_det1 = float(np.sum(np.log1p(eigs) - np.log1p(-eigs)))
    disc_collapse_diff = abs((log_det_weierstrass + log_counterterm_disc) - log_det1)

    return {
        "a": float(a),
        "omega": float(omega),
        "p": int(p),
        "m_order": int(m_order),
        "n_basis": int(n_basis),
        "op_norm": op_norm,
        "log_det_p_ratio": float(log_det_weierstrass),
        "log_counterterm_cont": float(log_counterterm_cont),
        "log_m_omega_p": float(log_m_reg),
        "m_omega_p": float(m_reg),
        "even_counterterm_max_diff": float(even_cancel_diff),
        "discrete_trace_det1_collapse_diff": float(disc_collapse_diff),
        "traces": continuous_traces,
    }


def _eval_m_trace_free_chunked(
    a: float,
    omega: float,
    n_basis: int = 320,
    quad_s: int = 704,
    chunk: int = 40,
) -> float:
    """
    Memory-bounded chunked streaming Galerkin evaluator for the trace-free resolvent
    identity m_omega(a) = 1 / tilde_A_a(0), keeping peak RSS < 250 MiB even at
    high n_basis >= 240 when a >= sqrt(2).
    """
    if n_basis <= 160:
        return float(
            _eval_Ba_deriv0_and_m_streaming(
                a=a, omega=omega, n_basis=n_basis, quad_s=quad_s, dps=35
            )["m_omega"]
        )
    if a <= 1.0:
        return 1.0

    L = math.log(a)
    max_n = int(math.floor(a * a))
    cuts: List[Tuple[float, int | None]] = [(0.0, 1)]
    for n in range(2, max_n + 1):
        ln_n = math.log(n)
        if ln_n < 2.0 * L - 1e-14:
            cuts.append((ln_n, n))
    cuts.append((2.0 * L, None))

    gp = smooth_cusp_grade_power(omega)
    gl_x, gl_w = special.roots_legendre(quad_s)
    u_01 = 0.5 * (1.0 + gl_x)
    w_01 = 0.5 * gl_w
    gl_t, gl_wt = special.roots_legendre(n_basis + 2)
    c_vals = [jordan_c_omega(n, omega) for n in range(1, max_n + 1)]
    ln_table = [math.log(n) for n in range(1, max_n + 1)]
    norms = np.array([math.sqrt((2 * j + 1) / (2.0 * L)) for j in range(n_basis)], dtype=float)

    H_gal = np.zeros((n_basis, n_basis), dtype=float)
    b_gal = np.zeros(n_basis, dtype=float)
    a_mhalf = a ** (-0.5)

    for (left, n_left), (right, _) in zip(cuts[:-1], cuts[1:]):
        ds = right - left
        if ds <= 0.0 or n_left is None:
            continue
        delta = ds * (u_01 ** gp)
        s_seg = left + delta
        w_seg = ds * gp * (u_01 ** (gp - 1)) * w_01
        kap_seg = _eval_kappa_omega_vec(
            s_seg, omega, n_left, c_vals, ln_table, exact_cusp_n=n_left, exact_delta=delta
        )
        E_rhs = _eval_orthonormal_legendre_matrix(
            np.clip((s_seg - L) / L, -1.0, 1.0), n_basis, norms
        )
        b_gal += E_rhs @ (a_mhalf * w_seg * kap_seg)

        for i0 in range(0, len(s_seg), chunk):
            sc = s_seg[i0 : i0 + chunk]
            wc = w_seg[i0 : i0 + chunk] * kap_seg[i0 : i0 + chunk]
            half_len = 0.5 * (2.0 * L - sc)[:, None]
            t1 = 0.5 * sc[:, None] + half_len * gl_t[None, :]
            t2 = sc[:, None] - t1
            E1 = _eval_orthonormal_legendre_matrix(
                np.clip(t1 / L, -1.0, 1.0).ravel(), n_basis, norms
            )
            E2 = _eval_orthonormal_legendre_matrix(
                np.clip(t2 / L, -1.0, 1.0).ravel(), n_basis, norms
            )
            w_sq = (wc[:, None] * (half_len * gl_wt[None, :])).ravel()
            E2 *= w_sq[None, :]
            H_gal += E1 @ E2.T

    H_gal = 0.5 * (H_gal + H_gal.T)
    phi_p = np.linalg.solve(np.eye(n_basis, dtype=float) + H_gal, b_gal)
    gl_u, gl_wu = special.roots_legendre(max(96, n_basis + 48))
    E_q = _eval_orthonormal_legendre_matrix(np.clip(gl_u, -1.0, 1.0), n_basis, norms)
    int_p = float(np.dot(L * gl_wu, phi_p @ E_q))
    a_tilde_0 = 1.0 - math.sqrt(a) * int_p
    if a_tilde_0 <= 0.0:
        raise ValueError(f"Non-positive tilde_A_a(0) at a={a}, omega={omega}: {a_tilde_0}")
    return float(1.0 / a_tilde_0)


def verify_konig_regularized_scale_factor(
    a_list: Sequence[float] = (1.15, 1.25, 1.45),
    omega_p_pairs: Sequence[Tuple[float, int]] = ((0.60, 2), (0.40, 4), (0.28, 4), (0.22, 6)),
    n_basis: int = 160,
    dps: int = 40,
) -> Dict[str, Any]:
    """
    Verify Konig-regularized m_omega^{(p)}(a) against the trace-free resolvent identity
    m_omega(a) = 1 / tilde_A_a(0) (using continuum Stieltjes for a < sqrt(2) and
    high-M streaming resolvent for a >= sqrt(2)) and verify order-p step invariance
    m^{(p)} vs m^{(p+2)} (p=2 vs 4 for omega=0.60; p=4 vs 6 for omega=0.40, 0.28, 0.22).
    """
    rows: List[Dict[str, Any]] = []
    max_rel_err = 0.0
    max_step_invariance_rel_err = 0.0
    max_even_cancel_diff = 0.0
    max_disc_collapse_diff = 0.0

    for a in a_list:
        for om, p_req in omega_p_pairs:
            traces = compute_continuous_odd_traces(
                a=a, omega=om, dps=dps, max_order=5, cross_check_u3d=(abs(a - 1.25) < 1e-9)
            )
            res_2 = compute_konig_regularized_m(
                a=a, omega=om, p=2, n_basis=n_basis, continuous_traces=traces, dps=dps
            )
            res_4 = compute_konig_regularized_m(
                a=a, omega=om, p=4, n_basis=n_basis, continuous_traces=traces, dps=dps
            )
            res_6 = compute_konig_regularized_m(
                a=a, omega=om, p=6, n_basis=n_basis, continuous_traces=traces, dps=dps
            )
            by_p = {2: res_2, 4: res_4, 6: res_6}
            sel = by_p[int(p_req)]

            if a < math.sqrt(2.0):
                m_ref = compute_continuum_m_omega_stieltjes(a=a, omega=om, M_eta=300, M_mid=100, dps=dps)
                ref_source = "continuum_stieltjes"
            else:
                n_ref = 320
                m_ref = _eval_m_trace_free_chunked(
                    a=a, omega=om, n_basis=n_ref, quad_s=max(360, 2 * n_ref + 64)
                )
                ref_source = f"trace_free_galerkin_M{n_ref}"

            rel_err = abs(sel["m_omega_p"] - m_ref) / m_ref
            # Step invariance: compare p=2 vs p=4 for omega=0.60, and p=4 vs p=6 for omega<0.5
            if p_req <= 2:
                step_rel = abs(res_2["m_omega_p"] - res_4["m_omega_p"]) / res_4["m_omega_p"]
            else:
                step_rel = abs(res_4["m_omega_p"] - res_6["m_omega_p"]) / res_6["m_omega_p"]

            even_diff = max(
                res_2["even_counterterm_max_diff"],
                res_4["even_counterterm_max_diff"],
                res_6["even_counterterm_max_diff"],
            )
            disc_diff = max(
                res_2["discrete_trace_det1_collapse_diff"],
                res_4["discrete_trace_det1_collapse_diff"],
                res_6["discrete_trace_det1_collapse_diff"],
            )

            max_rel_err = max(max_rel_err, rel_err)
            max_step_invariance_rel_err = max(max_step_invariance_rel_err, step_rel)
            max_even_cancel_diff = max(max_even_cancel_diff, even_diff)
            max_disc_collapse_diff = max(max_disc_collapse_diff, disc_diff)

            rows.append(
                {
                    "a": float(a),
                    "omega": float(om),
                    "p_required": int(p_req),
                    "m_p2": float(res_2["m_omega_p"]),
                    "m_p4": float(res_4["m_omega_p"]),
                    "m_p6": float(res_6["m_omega_p"]),
                    "m_selected": float(sel["m_omega_p"]),
                    "m_trace_free_ref": float(m_ref),
                    "ref_source": ref_source,
                    "rel_err_vs_trace_free": float(rel_err),
                    "step_invariance_rel_err": float(step_rel),
                    "T1": float(traces["T1"]),
                    "T3": float(traces["T3"]),
                    "T3_cross_diff": float(traces["T3_cross_diff"]),
                    "T5": float(traces["T5"]),
                    "even_counterterm_max_diff": float(even_diff),
                    "discrete_collapse_diff": float(disc_diff),
                }
            )

    return {
        "a_list": [float(a) for a in a_list],
        "omega_p_pairs": [(float(w), int(p)) for w, p in omega_p_pairs],
        "n_basis": int(n_basis),
        "max_rel_err_vs_trace_free": float(max_rel_err),
        "max_step_invariance_rel_err": float(max_step_invariance_rel_err),
        "max_even_counterterm_diff": float(max_even_cancel_diff),
        "max_discrete_collapse_diff": float(max_disc_collapse_diff),
        "rows": rows,
    }


# ============================================================================
# Part 4: omega -> 0+ Parity-Reflection Anomaly Cancellation
# ============================================================================

def verify_omega_zero_anomaly_cancellation(
    a: float = 1.25,
    omegas: Sequence[float] = (0.20, 0.10, 0.05, 0.02, 0.01),
    n_basis: int = 32,
    dps: int = 45,
) -> Dict[str, Any]:
    """
    Numerically verify the fixed-a omega -> 0+ parity-reflection anomaly cancellation
    mechanism formalized in `HilbertPolya.SchattenKonigDeterminant`:
      1. Balanced parity reflection R_L = diag((-1)^j) satisfies Tr(R_L^{2k+1}) = 0 identically.
      2. Discrete odd traces Tr(H_{omega,a}^{2k+1}) = O(omega) -> 0 as omega -> 0+ (k=0, 1, 2).
      3. Individual positive-branch sum_{lam>0} log((1+lam)/(1-lam)) diverges as +(M/2)*log(1/omega)
         and negative-branch diverges as -(M/2)*log(1/omega), while the paired Weierstrass
         log-ratio cancels +/- log(1/omega) and odd Konig counterterms identically, converging
         to a finite O(1) limit on the fixed-M parity-balanced subspace!
    """
    if n_basis % 2 != 0 or n_basis < 4:
        raise ValueError("n_basis must be an even integer >= 4 for parity balance.")

    R_L = np.diag([(-1.0) ** j for j in range(n_basis)])
    rl_odd_traces = {
        2 * k + 1: float(np.trace(np.linalg.matrix_power(R_L, 2 * k + 1)))
        for k in (0, 1, 2)
    }

    rows: List[Dict[str, float]] = []
    for om in sorted([float(w) for w in omegas], reverse=True):
        ibp = build_ibp_hankel_galerkin(a=a, omega=om, n_basis=n_basis, dps=dps)
        eigs = np.asarray(ibp["eigs"], dtype=float)
        pos = eigs[eigs > 0.0]
        neg = eigs[eigs < 0.0]
        log_pos = float(np.sum(np.log1p(pos) - np.log1p(-pos)))
        log_neg = float(np.sum(np.log1p(neg) - np.log1p(-neg)))
        log_pair_det1 = log_pos + log_neg
        weier_p4 = weierstrass_odd_log_remainder(eigs, m_order=2)
        weier_p6 = weierstrass_odd_log_remainder(eigs, m_order=3)
        tr1 = float(np.sum(eigs))
        tr3 = float(np.sum(eigs ** 3))
        tr5 = float(np.sum(eigs ** 5))
        rows.append(
            {
                "omega": om,
                "n_pos": float(len(pos)),
                "n_neg": float(len(neg)),
                "log_pos_branch": log_pos,
                "log_neg_branch": log_neg,
                "paired_log_det1": log_pair_det1,
                "paired_weierstrass_p4": weier_p4,
                "paired_weierstrass_p6": weier_p6,
                "tr1_gal": tr1,
                "tr3_gal": tr3,
                "tr5_gal": tr5,
                "tr1_over_omega": tr1 / om,
                "tr3_over_omega": tr3 / om,
                "tr5_over_omega": tr5 / om,
            }
        )

    return {
        "a": float(a),
        "n_basis": int(n_basis),
        "R_L_odd_traces": rl_odd_traces,
        "rows": rows,
        "max_rl_odd_trace": float(max(abs(v) for v in rl_odd_traces.values())),
        "final_tr1_abs": abs(rows[-1]["tr1_gal"]),
        "final_tr3_abs": abs(rows[-1]["tr3_gal"]),
        "final_tr5_abs": abs(rows[-1]["tr5_gal"]),
        "pos_branch_growth": rows[-1]["log_pos_branch"] - rows[0]["log_pos_branch"],
        "neg_branch_drop": rows[-1]["log_neg_branch"] - rows[0]["log_neg_branch"],
        "paired_p6_spread": float(
            max(r["paired_weierstrass_p6"] for r in rows)
            - min(r["paired_weierstrass_p6"] for r in rows)
        ),
    }


if __name__ == "__main__":
    print("=== Problem 4: Schatten-Konig Regularized Determinants & Anomaly Cancellation ===")
    bnd = verify_schatten_class_boundaries()
    for key, info in bnd["by_omega"].items():
        print(
            f"omega={key}: s_j ~ j^(-{info['empirical_decay_exponent']:.4f}) "
            f"(target {info['omega']:.2f}), crit_p={info['critical_p']:.2f}"
        )

    reg = verify_konig_regularized_scale_factor()
    print(
        f"Max rel err vs trace-free 1/A_tilde(0): {reg['max_rel_err_vs_trace_free']:.3e}, "
        f"max step inv err: {reg['max_step_invariance_rel_err']:.3e}, "
        f"even cancel diff: {reg['max_even_counterterm_diff']:.3e}"
    )
    for row in reg["rows"]:
        print(
            f"  a={row['a']:.2f}, w={row['omega']:.2f}, p={row['p_required']}: "
            f"m_p={row['m_selected']:.6f}, m_ref={row['m_trace_free_ref']:.6f}, "
            f"rel_err={row['rel_err_vs_trace_free']:.2e}, step_err={row['step_invariance_rel_err']:.2e}"
        )

    anom = verify_omega_zero_anomaly_cancellation()
    print(
        f"R_L odd traces max={anom['max_rl_odd_trace']:.1e}, "
        f"omega=0.01 |Tr(H)|={anom['final_tr1_abs']:.3e}, |Tr(H^3)|={anom['final_tr3_abs']:.3e}, "
        f"pos_branch={anom['rows'][-1]['log_pos_branch']:.2f}, "
        f"neg_branch={anom['rows'][-1]['log_neg_branch']:.2f}, "
        f"paired_p6={anom['rows'][-1]['paired_weierstrass_p6']:.4f}"
    )
