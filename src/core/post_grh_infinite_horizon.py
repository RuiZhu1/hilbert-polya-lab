#!/usr/bin/env python3
"""
post_grh_infinite_horizon.py
============================
Direction A (Post-GRH Bridge): Global Infinite-Horizon Closure for Suzuki's
Canonical Hankel Operator H_{omega,a} across ALL truncation radii a in (0, +inf)
and ALL critical-strip shifts 0 < omega < 1/2 (as well as omega >= 1/2).

Mathematical Separation (`AGENTS.md` Rule 1):
- Zero-RH finite-domain CAP modules (`unconditional_reverse_positivity.py`,
  `multichannel_seesaw_reduction.py`) NEVER touch zeta zeros or `Statements`.
- This dedicated post-GRH module explicitly connects `Statements.RiemannZetaZerosOnLine`
  (established by `grh-lean`'s `New.zeta_zeros_on_line`) and `GlobalInfiniteHorizon.lean`
  to:
  1. High-precision (`mpmath`, dps=50) verification of Suzuki innerness |Theta_omega(u + iv)| < 1
     across 0 < omega < 1/2 and exact Hadamard-Blaschke 4 * omega * v balance;
  2. Memory-safe segment-streaming Legendre-Galerkin projection `build_suzuki_hankel_streaming`
     with integer-clearing cusp grading `smooth_cusp_grade_power`, eliminating OOM-prone 3D
     allocations even at a = 12.0 (x = a^2 = 144, crossing 34 primes);
  3. Direct numerical verification of Suzuki Lemmas 4.3-4.4 Pythagorean external tail leakage
     ||H_{omega,a} f_1||^2 + ||(I - P_a) H_omega f_1||^2 <= 1 with strictly positive tail energy;
  4. Large-a spectral trajectories tracking 1 - ||H_{omega,a}^{(M)}||_2 > 0, m_omega(a) > 0,
     and Tr H_omega(a) = m_omega(a)^{-2} + m_omega(a)^2 >= 2 across a in [1.05, 5.0] and
     isometric IEEE-754 saturation out to a = 12.0 (x = 144).
"""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import mpmath as mp
import numpy as np
from scipy import special

from canonical_hamiltonian import jordan_c_omega, suzuki_g_omega_log, xi_mp


def get_process_vmhwm_mib() -> float:
    """Read Linux per-process true peak RSS (`VmHWM`) from `/proc/self/status` in MiB."""
    status_path = Path("/proc/self/status")
    if not status_path.exists():
        return 0.0
    for line in status_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2:
                return float(parts[1]) / 1024.0
    return 0.0


def smooth_cusp_grade_power(omega: float) -> int:
    """
    Choose an integer grading exponent `gp` such that `u^{gp * omega - 1}` clears
    fractional cusp exponents whenever `omega` has small rational denominator
    d in {1, 2, 4, 5, 10, 20} and ensures `gp * omega >= 4.0`.

    Eliminates Gauss-Legendre endpoint derivative jumps across all `s = ln n` cusps.
    """
    for denom in (1, 2, 4, 5, 10, 20):
        if abs(omega * denom - round(omega * denom)) < 1e-12:
            gp = denom
            while gp * omega < 4.0 - 1e-12:
                gp += denom
            return int(gp)
    return max(8, int(math.ceil(4.0 / max(omega, 1e-6))))


def verify_post_grh_suzuki_innerness_mp(
    omega_list: Sequence[float] = (0.05, 0.15, 0.25, 0.35, 0.75),
    u_grid: Sequence[float] | None = None,
    v_levels: Sequence[float] = (0.0, 0.20, 0.60),
    n_zeros_check: int = 6,
    dps: int = 50,
) -> Dict[str, Any]:
    """
    Post-GRH arbitrary-precision check of Suzuki's meromorphic inner function
        Theta_omega(z) = xi(1/2 - omega - i z) / xi(1/2 + omega - i z)
    inside and above the critical strip (0 < omega < 1/2 as well as omega >= 1/2),
    plus exact verification of the Hadamard-Blaschke balance
        |z - (-gamma - i*omega)|^2 - |z - (-gamma + i*omega)|^2 = 4 * omega * Im(z).
    """
    if u_grid is None:
        u_vals = np.linspace(0.0, 36.0, 73).tolist()
    else:
        u_vals = [float(u) for u in u_grid]

    results_by_omega: Dict[str, Any] = {}
    overall_max_bdry_err = 0.0
    overall_max_uhp_norm = 0.0
    overall_max_hadamard_err = 0.0

    with mp.workdps(dps):
        gamma_list = [mp.im(mp.zetazero(k)) for k in range(1, n_zeros_check + 1)]
        for omega in omega_list:
            w_mp = mp.mpf(omega)
            bdry_errs: List[mp.mpf] = []
            uhp_curves: Dict[str, List[float]] = {}
            max_uhp_for_w = 0.0

            for v in v_levels:
                v_mp = mp.mpf(v)
                curve: List[float] = []
                for u in u_vals:
                    z_mp = mp.mpc(mp.mpf(u), v_mp)
                    num = xi_mp(mp.mpf("0.5") - w_mp - 1j * z_mp)
                    den = xi_mp(mp.mpf("0.5") + w_mp - 1j * z_mp)
                    mag = abs(num / den)
                    curve.append(float(mag))
                    if v == 0.0:
                        bdry_errs.append(abs(mag - 1))
                    else:
                        if float(mag) > max_uhp_for_w:
                            max_uhp_for_w = float(mag)
                uhp_curves[f"{v:.2f}"] = curve

            # Sharp contraction at numerator critical-line zeros z = -gamma_k + i*omega
            zero_dips: List[Dict[str, float]] = []
            for k_idx, gam in enumerate(gamma_list, start=1):
                z_zero = mp.mpc(-gam, w_mp)
                num_z = xi_mp(mp.mpf("0.5") - w_mp - 1j * z_zero)
                den_z = xi_mp(mp.mpf("0.5") + w_mp - 1j * z_zero)
                theta_at_zero = abs(num_z / den_z)

                # Verify Hadamard-Blaschke exact norm-sq identity at sample point z = 2.3 + 0.4i
                z_sample = mp.mpc(mp.mpf("2.3"), mp.mpf("0.4"))
                nf = z_sample - (mp.mpc(-gam, w_mp))
                df = z_sample - (mp.mpc(-gam, -w_mp))
                had_err = abs((abs(df) ** 2 - abs(nf) ** 2) - 4 * w_mp * mp.im(z_sample))
                if float(had_err) > overall_max_hadamard_err:
                    overall_max_hadamard_err = float(had_err)

                zero_dips.append(
                    {
                        "zero_index": k_idx,
                        "gamma": float(gam),
                        "abs_theta_at_num_zero": float(theta_at_zero),
                        "hadamard_balance_err": float(had_err),
                    }
                )

            max_bdry_err = float(max(bdry_errs)) if bdry_errs else 0.0
            overall_max_bdry_err = max(overall_max_bdry_err, max_bdry_err)
            overall_max_uhp_norm = max(overall_max_uhp_norm, max_uhp_for_w)

            results_by_omega[f"{omega:.2f}"] = {
                "omega": float(omega),
                "max_boundary_unimodular_err": max_bdry_err,
                "max_uhp_abs_theta": max_uhp_for_w,
                "strict_inner_on_uhp": max_uhp_for_w < 1.0,
                "uhp_curves": uhp_curves,
                "numerator_zero_dips": zero_dips,
            }

    return {
        "u_grid": u_vals,
        "v_levels": [float(v) for v in v_levels],
        "gamma_zeros": [float(g) for g in gamma_list] if omega_list else [],
        "overall_max_boundary_err": overall_max_bdry_err,
        "overall_max_uhp_norm": overall_max_uhp_norm,
        "overall_max_hadamard_err": overall_max_hadamard_err,
        "by_omega": results_by_omega,
    }


def _eval_orthonormal_legendre_matrix(
    u: np.ndarray, n_basis: int, norms: np.ndarray
) -> np.ndarray:
    """Evaluate scaled orthonormal Legendre basis e_j(L * u) using exact 3-term recurrence."""
    n_pts = u.shape[0]
    out = np.empty((n_basis, n_pts), dtype=float)
    if n_basis == 0:
        return out
    p_prev = np.ones(n_pts, dtype=float)
    out[0] = norms[0] * p_prev
    if n_basis == 1:
        return out
    p_curr = u
    out[1] = norms[1] * p_curr
    for j in range(1, n_basis - 1):
        p_next = ((2 * j + 1) * u * p_curr - j * p_prev) / (j + 1)
        p_prev, p_curr = p_curr, p_next
        out[j + 1] = norms[j + 1] * p_curr
    return out


def build_suzuki_hankel_streaming(
    a: float,
    omega: float,
    n_basis: int = 24,
    quad_s: int | None = None,
    grade_power: int | None = None,
    match_legacy_defaults: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    OOM-safe segment-streaming Legendre-Galerkin projection of Suzuki's Hankel operator
    H_{omega,a} on L^2(1/a, a) -> L^2(-L, L) (L = ln a).

    Accumulates one integer cusp subinterval `(ln n_left, right)` at a time via exact 3-term
    Legendre recurrences, avoiding multi-GiB concatenated 3D arrays even at a = 12.0 (x = 144).
    """
    if a <= 1.0 or math.log(a) <= 0.0 or n_basis <= 0:
        return np.zeros((0, 0), dtype=float), np.zeros(0, dtype=float), 0.0

    if match_legacy_defaults:
        if grade_power is None:
            grade_power = 2 if omega >= 1.0 else max(3, int(math.ceil(2.0 / omega)))
        if quad_s is None:
            quad_s = max(96, grade_power * n_basis + 48)
        else:
            quad_s = max(quad_s, grade_power * n_basis + 32)
    else:
        if grade_power is None:
            grade_power = smooth_cusp_grade_power(omega)
        if quad_s is None:
            quad_s = max(160, 4 * n_basis + 32)

    L = math.log(a)
    max_n = int(math.floor(a * a))
    cuts: List[Tuple[float, int | None]] = [(0.0, 1)]
    for n in range(2, max_n + 1):
        ln_n = math.log(n)
        if ln_n < 2.0 * L - 1e-14:
            cuts.append((ln_n, n))
    cuts.append((2.0 * L, None))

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

        delta = ds * (u_01 ** grade_power)
        s_seg = left + delta
        w_seg = ds * grade_power * (u_01 ** (grade_power - 1)) * w_01

        acc = np.zeros_like(s_seg)
        for n in range(1, n_left + 1):
            sig = delta if n == n_left else (s_seg - ln_table[n - 1])
            valid = sig > 0.0
            if np.any(valid):
                acc[valid] += c_vals[n - 1] * suzuki_g_omega_log(sig[valid], omega)
        kap_seg = np.exp(-0.5 * s_seg) * acc

        u_rhs = np.clip((s_seg - L) / L, -1.0, 1.0)
        E_rhs = _eval_orthonormal_legendre_matrix(u_rhs, n_basis, norms)
        b_gal += E_rhs @ (a_mhalf * w_seg * kap_seg)

        half_len = 0.5 * (2.0 * L - s_seg)[:, None]
        mid_t = 0.5 * s_seg[:, None]
        t1 = mid_t + half_len * gl_t[None, :]
        t2 = s_seg[:, None] - t1
        u1 = np.clip(t1 / L, -1.0, 1.0).ravel()
        u2 = np.clip(t2 / L, -1.0, 1.0).ravel()

        E1 = _eval_orthonormal_legendre_matrix(u1, n_basis, norms)
        E2 = _eval_orthonormal_legendre_matrix(u2, n_basis, norms)
        w_sq = ((w_seg * kap_seg)[:, None] * (half_len * gl_wt[None, :])).ravel()
        E2 *= w_sq[None, :]
        H_gal += E1 @ E2.T

    H_gal = 0.5 * (H_gal + H_gal.T)
    return H_gal, b_gal, L


def _eval_kappa_omega(s: np.ndarray, omega: float, c_vals: Sequence[float], ln_table: Sequence[float]) -> np.ndarray:
    """Evaluate kappa_omega(s) = e^{s/2} h_omega(e^s) cleanly for any s > 0 vector."""
    acc = np.zeros_like(s, dtype=float)
    max_s = float(np.max(s)) if s.size > 0 else 0.0
    n_cap = min(len(c_vals), int(math.floor(math.exp(min(max_s, 700.0)))) + 1)
    for n in range(1, n_cap + 1):
        sig = s - ln_table[n - 1]
        valid = sig > 0.0
        if np.any(valid):
            acc[valid] += c_vals[n - 1] * suzuki_g_omega_log(sig[valid], omega)
    return np.exp(-0.5 * s) * acc


def _eval_external_tail_amplitude_u(
    u: float,
    L: float,
    omega: float,
    c_mode: np.ndarray,
    norms: np.ndarray,
    c_vals: Sequence[float],
    ln_table: Sequence[float],
    gl_01_x: np.ndarray,
    gl_01_w: np.ndarray,
    grade_power: int,
) -> float:
    """
    Evaluate log-coordinate external Hankel image
        w_tilde(u) = int_{-L}^{L} kappa_omega(u + t) * f_tilde(t) dt   (u > L),
    partitioning [-L, L] at every cusp threshold t_n = ln(n) - u inside (-L, L)
    so weak singularities (u + t - ln n)^{omega - 1} are integrated without aliasing.
    """
    s_lo = max(0.0, u - L)
    s_hi = u + L
    max_n = min(len(c_vals), int(math.floor(math.exp(min(s_hi, 700.0)))) + 1)
    # Break (-L, L) at exact points t = ln(n) - u where s = u + t crosses ln(n)
    t_breaks: List[Tuple[float, int | None]] = []
    # Find largest n with ln(n) <= u - L (active across left boundary -L)
    n_start = 1
    for n in range(1, max_n + 1):
        if ln_table[n - 1] <= s_lo + 1e-14:
            n_start = n
        else:
            break
    t_breaks.append((-L, n_start))
    for n in range(n_start + 1, max_n + 1):
        t_c = ln_table[n - 1] - u
        if -L + 1e-14 < t_c < L - 1e-14:
            t_breaks.append((t_c, n))
    t_breaks.append((L, None))

    t_seg_chunks: List[np.ndarray] = []
    w_seg_chunks: List[np.ndarray] = []
    exact_delta_pairs: List[Tuple[int, np.ndarray, int, int]] = []
    offset = 0
    for (tl, n_left), (tr, _) in zip(t_breaks[:-1], t_breaks[1:]):
        dt = tr - tl
        if dt <= 0.0:
            continue
        delta = dt * (gl_01_x ** grade_power)
        t_seg = tl + delta
        w_seg = dt * grade_power * (gl_01_x ** (grade_power - 1)) * gl_01_w
        m_len = len(t_seg)
        if n_left is not None and abs(ln_table[n_left - 1] - (u + tl)) < 1e-12:
            exact_delta_pairs.append((n_left, delta, offset, offset + m_len))
        t_seg_chunks.append(t_seg)
        w_seg_chunks.append(w_seg)
        offset += m_len

    if not t_seg_chunks:
        return 0.0

    t_all = np.concatenate(t_seg_chunks)
    w_all = np.concatenate(w_seg_chunks)
    s_all = u + t_all

    acc = np.zeros_like(s_all)
    handled_exact: Dict[int, List[Tuple[np.ndarray, int, int]]] = {}
    for n_ex, d_ex, i0, i1 in exact_delta_pairs:
        handled_exact.setdefault(n_ex, []).append((d_ex, i0, i1))

    for n in range(1, max_n + 1):
        sig = s_all - ln_table[n - 1]
        if n in handled_exact:
            for d_ex, i0, i1 in handled_exact[n]:
                sig[i0:i1] = d_ex
        valid = sig > 0.0
        if np.any(valid):
            acc[valid] += c_vals[n - 1] * suzuki_g_omega_log(sig[valid], omega)
    kap_all = np.exp(-0.5 * s_all) * acc

    n_basis = len(c_mode)
    u_loc = np.clip(t_all / L, -1.0, 1.0)
    E_loc = _eval_orthonormal_legendre_matrix(u_loc, n_basis, norms)
    f_vals = c_mode @ E_loc
    return float(np.dot(w_all, kap_all * f_vals))


def verify_pythagorean_tail_leakage(
    a_list: Sequence[float] = (1.15, 1.25, 1.45, 1.80, 2.20),
    omega: float = 0.25,
    n_basis: int = 24,
    u_tail_span: float = 3.2,
) -> List[Dict[str, float]]:
    """
    Verify Suzuki Lemmas 4.3-4.4 Pythagorean energy split for the top eigenmode f_1 in L^2(1/a, a):
        ||H_{omega,a} f_1||^2 + ||(I - P_a) H_omega f_1||^2 = ||H_omega f_1||^2 <= 1,
    explicitly integrating external tail energy E_tail(a) = int_a^{a e^{u_tail_span}} |H_omega f_1(x)|^2 dx > 0
    over anti-aliased subpanels (du = u_tail_span / 32 <= 0.10 < pi / gamma_1 = 0.222).
    """
    max_a = max(a_list)
    max_s = math.log(max_a) * 2.0 + u_tail_span + 0.3
    max_n = int(math.floor(math.exp(min(max_s, 700.0)))) + 2
    c_vals = [jordan_c_omega(n, omega) for n in range(1, max_n + 1)]
    ln_table = [math.log(n) for n in range(1, max_n + 1)]

    gp = smooth_cusp_grade_power(omega)
    gx_t, gw_t = special.roots_legendre(12)
    gl_01_x = 0.5 * (1.0 + gx_t)
    gl_01_w = 0.5 * gw_t

    gx_u, gw_u = special.roots_legendre(6)
    u01_u = 0.5 * (1.0 + gx_u)
    w01_u = 0.5 * gw_u

    rows: List[Dict[str, float]] = []
    for a in a_list:
        H_gal, _, L = build_suzuki_hankel_streaming(a=a, omega=omega, n_basis=n_basis, quad_s=160)
        eigvals, eigvecs = np.linalg.eigh(H_gal)
        idx = int(np.argmax(np.abs(eigvals)))
        lam1 = float(eigvals[idx])
        c_mode = eigvecs[:, idx]
        c_mode = c_mode / float(np.linalg.norm(c_mode))
        in_energy = lam1 * lam1
        missing_energy = max(0.0, 1.0 - in_energy)

        # Exact sorted union of anchor grid and all cusp-entry/exit points ln(n) +/- L inside (L, L + u_tail_span)
        anchors = set(float(x) for x in np.linspace(L, L + u_tail_span, 17))
        u_hi = L + u_tail_span
        max_n_a = min(len(ln_table), int(math.floor(math.exp(min(u_hi + L, 700.0)))) + 1)
        for n_i in range(1, max_n_a + 1):
            ln_v = ln_table[n_i - 1]
            for uc in (ln_v - L, ln_v + L):
                if L + 1e-11 < uc < u_hi - 1e-11:
                    anchors.add(float(uc))
        raw_edges = sorted(anchors)
        panel_edges: List[float] = [raw_edges[0]]
        for edge in raw_edges[1:]:
            if edge - panel_edges[-1] > 1e-11:
                panel_edges.append(edge)
            else:
                panel_edges[-1] = edge
        norms = np.array([math.sqrt((2 * j + 1) / (2.0 * L)) for j in range(n_basis)], dtype=float)

        tail_energy = 0.0
        for u_l, u_r in zip(panel_edges[:-1], panel_edges[1:]):
            du = u_r - u_l
            u_pts = u_l + du * u01_u
            u_wts = du * w01_u
            w_vals = np.array(
                [
                    _eval_external_tail_amplitude_u(
                        float(up), L, omega, c_mode, norms, c_vals, ln_table, gl_01_x, gl_01_w, gp
                    )
                    for up in u_pts
                ],
                dtype=float,
            )
            tail_energy += float(np.dot(u_wts, w_vals * w_vals))

        rows.append(
            {
                "a": float(a),
                "L": float(L),
                "omega": float(omega),
                "top_abs_eig": abs(lam1),
                "in_energy": float(in_energy),
                "tail_energy_captured": float(tail_energy),
                "pythagorean_sum_captured": float(in_energy + tail_energy),
                "theoretical_missing_energy": float(missing_energy),
                "expected_decay_fraction": float(1.0 - math.exp(-2.0 * omega * u_tail_span)),
            }
        )
    return rows


def _prime_count_up_to(n: int) -> int:
    if n < 2:
        return 0
    sieve = bytearray([1]) * (n + 1)
    sieve[0] = sieve[1] = 0
    for p in range(2, int(math.isqrt(n)) + 1):
        if sieve[p]:
            sieve[p * p : n + 1 : p] = bytearray(len(range(p * p, n + 1, p)))
    return int(sum(sieve))


def trace_post_grh_infinite_horizon_trajectory(
    a_resolved: Sequence[float] = (1.05, 1.15, 1.25, 1.45, 1.65, 1.85, 2.0, 2.5, 3.0, 4.0, 5.0),
    a_asymptotic: Sequence[float] = (8.0, 12.0),
    omega_list: Sequence[float] = (0.25, 0.35, 0.75),
    n_basis: int = 16,
    quad_s: int = 160,
) -> Dict[str, Any]:
    """
    Evaluate streaming Suzuki contraction gaps, accretivity margins lambda_min(I +/- H),
    positive Fredholm determinant ratios m_omega(a), and canonical Dirac Hamiltonian trace
    Tr H_omega(a) = m_omega(a)^{-2} + m_omega(a)^2 >= 2 across large prime-crossing scales.
    """
    trajectories: Dict[str, Any] = {}
    max_resolved_norm = 0.0
    min_resolved_gap = 1.0
    max_asymptotic_sat_err = 0.0

    for omega in omega_list:
        resolved_rows: List[Dict[str, Any]] = []
        for a in a_resolved:
            H_gal, _, L = build_suzuki_hankel_streaming(
                a=a, omega=omega, n_basis=n_basis, quad_s=quad_s
            )
            eigs = np.linalg.eigvalsh(H_gal)
            op_norm = float(np.max(np.abs(eigs)))
            gap = float(1.0 - op_norm)
            lam_min_sub = float(1.0 - np.max(eigs))
            lam_min_add = float(1.0 + np.min(eigs))
            log_m = float(np.sum(np.log1p(eigs) - np.log1p(-eigs)))
            log10_m = log_m / math.log(10.0)
            m_val = math.exp(log_m) if abs(log_m) < 700.0 else float("inf")
            log_tr = float(np.logaddexp(-2.0 * log_m, 2.0 * log_m))
            tr_val = math.exp(log_tr) if log_tr < 700.0 else float("inf")

            max_resolved_norm = max(max_resolved_norm, op_norm)
            min_resolved_gap = min(min_resolved_gap, gap)

            resolved_rows.append(
                {
                    "a": float(a),
                    "L": float(L),
                    "x_cutoff": float(a * a),
                    "n_primes_crossed": _prime_count_up_to(int(math.floor(a * a))),
                    "op_norm": op_norm,
                    "spectral_gap": gap,
                    "lambda_min_I_sub_H": lam_min_sub,
                    "lambda_min_I_add_H": lam_min_add,
                    "log_m_omega": log_m,
                    "log10_m_omega": log10_m,
                    "m_omega": m_val,
                    "log10_tr_H": log_tr / math.log(10.0),
                    "tr_H": tr_val,
                }
            )

        asymptotic_rows: List[Dict[str, Any]] = []
        for a in a_asymptotic:
            H_gal, _, L = build_suzuki_hankel_streaming(
                a=a, omega=omega, n_basis=n_basis, quad_s=quad_s
            )
            eigs = np.linalg.eigvalsh(H_gal)
            op_norm = float(np.max(np.abs(eigs)))
            sat_err = abs(1.0 - op_norm)
            max_asymptotic_sat_err = max(max_asymptotic_sat_err, sat_err)
            # Well-conditioned sub-spectrum away from the IEEE float64 1e-13 floor
            wc_mask = np.abs(eigs) < 1.0 - 1e-11
            log_m_wc = float(np.sum(np.log1p(eigs[wc_mask]) - np.log1p(-eigs[wc_mask])))
            asymptotic_rows.append(
                {
                    "a": float(a),
                    "L": float(L),
                    "x_cutoff": float(a * a),
                    "n_primes_crossed": _prime_count_up_to(int(math.floor(a * a))),
                    "op_norm": op_norm,
                    "saturation_abs_err": sat_err,
                    "num_saturated_modes": int(np.sum(~wc_mask)),
                    "log_m_subspace_wc": log_m_wc,
                }
            )

        trajectories[f"{omega:.2f}"] = {
            "omega": float(omega),
            "n_basis": int(n_basis),
            "grade_power": smooth_cusp_grade_power(omega),
            "resolved_rows": resolved_rows,
            "asymptotic_rows": asymptotic_rows,
        }

    return {
        "n_basis": int(n_basis),
        "quad_s": int(quad_s),
        "max_resolved_norm": max_resolved_norm,
        "min_resolved_gap": min_resolved_gap,
        "max_asymptotic_saturation_err": max_asymptotic_sat_err,
        "trajectories": trajectories,
        "vmhwm_mib": get_process_vmhwm_mib(),
    }


def summarize_three_regimes_architecture() -> List[Dict[str, Any]]:
    """
    Summarize the complete 3-regime architectural map resolving both finite-a
    unconditional (Zero-RH) bounds and post-GRH global infinite-horizon closure.
    """
    return [
        {
            "regime": "Regime I: Zero-RH Finite-a CAP",
            "rh_assumption": "None (Runtime zeta-poisoned, Lean firewall isolated)",
            "scope": "0 < omega < 1/2, a <= 1.75 (crosses primes p=2, 3)",
            "mechanism": "K=6 C^1 cubic Hermite Arrow-Schur seesaw + exact-conv A_K + mpmath.iv",
            "certified_horizon": "a = 1.75 > sqrt(3) (extended from a = 1.45 > sqrt(2))",
            "lean_module": "ReversePositivity.lean + SeesawReduction.lean + ParityCombExpansion.lean",
        },
        {
            "regime": "Regime II: Zero-RH Fixed-K Ceiling",
            "rh_assumption": "None (Unconditional Courant-Fischer lower bound)",
            "scope": "Fixed finite K, a -> +inf",
            "mechanism": "Eigenmode accumulation near 1 => K_min(a) ~ ln(a^2) -> +inf",
            "certified_horizon": "Proves fixed-K 1D bypass is impossible",
            "lean_module": "SeesawReduction.lean",
        },
        {
            "regime": "Regime III: Post-GRH Infinite-Horizon & Hyperfunction Closure",
            "rh_assumption": "Statements.RiemannZetaZerosOnLine (via grh-lean New.zeta_zeros_on_line)",
            "scope": "ALL omega > 0, ALL a in (0, +inf), and omega -> 0+ hyperfunction limit",
            "mechanism": "Closed-UHP |Theta_omega| < 1, L^2(a,inf) B_a'(0)->0 sum rule, Sato hyperfunctions",
            "certified_horizon": "||H_{omega,a}|| < 1, lim B_a'(0)=0, (A_norm, m^2 B_norm) -> Sato limit",
            "lean_module": "GlobalInfiniteHorizon.lean + PostGRHSumRuleAndHyperfunction.lean",
        },
    ]


def _eval_Ba_deriv0_and_m_streaming(
    a: float,
    omega: float,
    n_basis: int = 52,
    quad_s: int = 280,
    dps: int = 40,
) -> Dict[str, float]:
    """
    Evaluate m_omega(a) = 1 / tilde_A_a(0) and exact logarithmic spectral ratio
    B_a'(0) / A_omega(0) directly from the segment-streaming Galerkin resolvent
    solution phi^{+/-} = (I +/- H)^{-1} b, avoiding algebraic O(N^{-2*omega}) trace
    errors of finite-dimensional Fredholm determinants in 0 < omega < 1.
    """
    with mp.workdps(dps):
        w_mp = mp.mpf(str(omega))
        s0 = mp.mpf("0.5") + w_mp
        xi0 = mp.re(xi_mp(s0))
        xip0 = mp.re(mp.diff(xi_mp, s0))
        r0 = float(xip0 / xi0)

    if a <= 1.0:
        return {
            "a": float(a),
            "m_omega": 1.0,
            "m_inv_sq": 1.0,
            "Ba_deriv0_ratio": r0,
            "Bw_deriv0_ratio": r0,
            "op_norm": 0.0,
        }

    H_gal, b_gal, L = build_suzuki_hankel_streaming(
        a=a, omega=omega, n_basis=n_basis, quad_s=quad_s
    )
    eigs = np.linalg.eigvalsh(H_gal)
    op_norm = float(np.max(np.abs(eigs)))

    eye = np.eye(len(b_gal), dtype=float)
    phi_p = np.linalg.solve(eye + H_gal, b_gal)
    phi_m = np.linalg.solve(eye - H_gal, b_gal)

    gl_u, gl_wu = special.roots_legendre(max(96, n_basis + 48))
    t_quad = L * gl_u
    wt_quad = L * gl_wu
    norms = np.array([math.sqrt((2 * j + 1) / (2.0 * L)) for j in range(len(b_gal))], dtype=float)
    u_clip = np.clip(gl_u, -1.0, 1.0)
    E_quad = _eval_orthonormal_legendre_matrix(u_clip, len(b_gal), norms)

    int_phi_p = float(np.dot(wt_quad, phi_p @ E_quad))
    int_phi_m = float(np.dot(wt_quad, phi_m @ E_quad))
    int_t_phi_m = float(np.dot(wt_quad * t_quad, phi_m @ E_quad))

    a_tilde_0 = 1.0 - math.sqrt(a) * int_phi_p
    if a_tilde_0 <= 0.0:
        raise ValueError(
            f"Non-positive tilde_A_a(0) encountered at a={a}, omega={omega}: a_tilde_0={a_tilde_0:.16e}"
        )
    m_val = 1.0 / a_tilde_0
    m_inv_sq = a_tilde_0 * a_tilde_0
    b_tilde_deriv0 = r0 * (1.0 + math.sqrt(a) * int_phi_m) - math.log(a) - math.sqrt(a) * int_t_phi_m
    ba_deriv_ratio = a_tilde_0 * b_tilde_deriv0

    return {
        "a": float(a),
        "m_omega": float(m_val),
        "m_inv_sq": float(m_inv_sq),
        "Ba_deriv0_ratio": float(ba_deriv_ratio),
        "Bw_deriv0_ratio": r0,
        "op_norm": op_norm,
    }


def _eval_h_omega_1_mp(x: mp.mpf, omega: mp.mpf, c_cache: Dict[int, mp.mpf]) -> mp.mpf:
    """
    Evaluate Suzuki Appendix A kernel h_omega^{<1>}(x) at x > 1 using high-precision
    mpmath arithmetic, matching `omega_zero_limit.h_omega_1_mp` cleanly.
    """
    if x <= 1:
        return mp.mpf(0)
    n_max = int(mp.floor(x))
    sqx = mp.sqrt(x)
    pref = 1 / mp.gamma(omega + 1)
    acc = mp.mpf(0)
    for n in range(1, n_max + 1):
        c_n = c_cache.get(n)
        if c_n is None:
            fac = mp.mpf(1)
            d = 2
            m_rem = n
            while d * d <= m_rem:
                if m_rem % d == 0:
                    fac *= 1 - mp.power(mp.mpf(d), -2 * omega)
                    while m_rem % d == 0:
                        m_rem //= d
                d += 1 if d == 2 else 2
            if m_rem > 1:
                fac *= 1 - mp.power(mp.mpf(m_rem), -2 * omega)
            c_n = mp.power(mp.mpf(n), omega) * fac
            c_cache[n] = c_n
        y_n = (mp.mpf(n) / x) ** 2
        om_y = -mp.expm1(2 * mp.log(mp.mpf(n)) - 2 * mp.log(x))
        b1 = mp.betainc(mp.mpf("0.5") - omega, omega + 1, 0, y_n)
        term = mp.power(om_y, omega) - omega * mp.power(mp.mpf(n), 2 * omega - 1) * mp.power(x, 1 - 2 * omega) * b1
        acc += (c_n / sqx) * pref * term
    return acc / sqx


def verify_post_grh_global_sum_rule_closure(
    omegas: Sequence[float] = (0.25, 0.35, 0.75),
    a_grid: Sequence[float] = (1.0, 1.15, 1.25, 1.4, 1.5, 1.75, 2.0),
    n_basis: int = 52,
    quad_s: int = 280,
    x_tail_max: float = 40.0,
    dps: int = 40,
) -> Dict[str, Any]:
    """
    Post-GRH global sum-rule verification matching `PostGRHSumRuleAndHyperfunction.lean`:
      1. 0 <= B_a'(0) / A_omega(0) <= (1/2) * ||x^{-1/2} - h_omega^{<1>}||_{L^2(a, inf)}^2 -> 0
         as a -> +inf (Parseval tail-projection squeeze).
      2. Exact Christoffel-Darboux zero-point ODE balance:
             int_0^{ln a} m_omega(e^u)^{-2} du == (B_omega'(0) - B_a'(0)) / A_omega(0)
         converging globally to B_omega'(0) / A_omega(0) = xi'(1/2 + w) / xi(1/2 + w).
    """
    a_sorted = sorted(set([1.0] + [float(av) for av in a_grid]))
    gl12_x, gl12_w = special.roots_legendre(12)
    u01_12 = 0.5 * (1.0 + gl12_x)
    w01_12 = 0.5 * gl12_w
    gl10_x, gl10_w = special.roots_legendre(10)
    u01_10 = 0.5 * (1.0 + gl10_x)
    w01_10 = 0.5 * gl10_w

    by_omega: Dict[str, Any] = {}
    max_ode_balance_err = 0.0
    max_squeeze_violation = 0.0
    max_tail_ba_ratio = 0.0

    for om in omegas:
        a_max_g = max(a_sorted)
        cusp_as = [math.sqrt(float(n_c)) for n_c in range(1, int(a_max_g * a_max_g) + 1)]
        a_dense = sorted(
            set(
                a_sorted
                + cusp_as
                + [av for av in np.geomspace(1.0005, a_max_g, 24).tolist() if av < a_max_g]
            )
        )
        u_dense: List[float] = [math.log(av) for av in a_dense if av >= 1.0]
        dense_rows: Dict[float, Dict[str, float]] = {}

        # Evaluate spectral data on dense grid including all target a_sorted points
        for av in a_dense:
            info = _eval_Ba_deriv0_and_m_streaming(
                a=av, omega=om, n_basis=n_basis, quad_s=quad_s, dps=dps
            )
            dense_rows[av] = info

        # Piecewise cusp-graded Gauss-Legendre ODE integral int_0^{ln a} m_omega(e^u)^{-2} du
        ode_integrals: Dict[float, float] = {1.0: 0.0}
        cum_int = 0.0
        for idx in range(len(u_dense) - 1):
            u0 = u_dense[idx]
            u1 = u_dense[idx + 1]
            a_next = a_dense[idx + 1]
            du = u1 - u0
            if du <= 1e-14:
                ode_integrals[a_next] = cum_int
                continue
            pts_u = u0 + du * (u01_10 ** 2)
            wts_u = du * (2.0 * u01_10) * w01_10
            for uq, wq in zip(pts_u, wts_u):
                m_inv_sq_q = _eval_Ba_deriv0_and_m_streaming(
                    a=math.exp(float(uq)), omega=om, n_basis=n_basis, quad_s=quad_s, dps=dps
                )["m_inv_sq"]
                cum_int += float(wq) * m_inv_sq_q
            ode_integrals[a_next] = cum_int

        # L^2(1, x_tail_max) tail integrals of |x^{-1/2} - h_omega^{<1>}(x)|^2 partitioned at integers n
        int_sq_cumulative: Dict[int, float] = {}
        with mp.workdps(dps):
            w_mp = mp.mpf(str(om))
            c_cache: Dict[int, mp.mpf] = {}
            x_ceil = int(math.ceil(x_tail_max))

            def _seg_l2_sq(x_l: float, x_r: float) -> float:
                if x_r <= x_l:
                    return 0.0
                dx = x_r - x_l
                acc = 0.0
                for tq, wq in zip(u01_12, w01_12):
                    xv = x_l + dx * float(tq)
                    xmp = mp.mpf(xv)
                    diff = 1 / mp.sqrt(xmp) - _eval_h_omega_1_mp(xmp, w_mp, c_cache)
                    acc += float(wq) * dx * float(diff * diff)
                return acc

            # Backward cumulative sum from x_ceil down to 1
            tail_from_n: Dict[int, float] = {x_ceil: 0.0}
            for k_n in range(x_ceil - 1, 0, -1):
                tail_from_n[k_n] = tail_from_n[k_n + 1] + _seg_l2_sq(float(k_n), float(k_n + 1))

            rows: List[Dict[str, float]] = []
            for av in a_sorted:
                row_info = dense_rows[av]
                ba_ratio = row_info["Ba_deriv0_ratio"]
                bw_ratio = row_info["Bw_deriv0_ratio"]
                ode_int = ode_integrals.get(av, cum_int)
                ode_ba_ratio = bw_ratio - ode_int
                ode_err = abs(ba_ratio - ode_ba_ratio)
                max_ode_balance_err = max(max_ode_balance_err, ode_err)

                n_floor = max(1, int(math.floor(av)))
                l2_tail = _seg_l2_sq(av, float(n_floor + 1)) + tail_from_n.get(n_floor + 1, 0.0)
                # Conservative asymptotic O(1/x) tail completion past x_tail_max
                tail_rem_est = (1.0 / (2.0 * x_tail_max)) if av <= x_tail_max else 0.0
                half_tail_ub = 0.5 * (l2_tail + tail_rem_est)

                squeeze_viol = max(0.0, -ba_ratio, ba_ratio - half_tail_ub)
                max_squeeze_violation = max(max_squeeze_violation, squeeze_viol)
                if av >= max(a_sorted) - 1e-12:
                    max_tail_ba_ratio = max(max_tail_ba_ratio, abs(ba_ratio))

                rows.append(
                    {
                        "a": float(av),
                        "u_log_a": float(math.log(av)),
                        "m_omega": float(row_info["m_omega"]),
                        "Ba_deriv0_ratio": float(ba_ratio),
                        "ode_sum_int_minv2": float(ode_int),
                        "ode_predicted_Ba_ratio": float(ode_ba_ratio),
                        "ode_balance_abs_err": float(ode_err),
                        "half_tail_L2_sq": float(half_tail_ub),
                        "Bw_deriv0_ratio": float(bw_ratio),
                        "op_norm": float(row_info["op_norm"]),
                    }
                )

        by_omega[f"{om:.2f}"] = {
            "omega": float(om),
            "Bw_deriv0_over_Aw0": float(rows[0]["Bw_deriv0_ratio"]),
            "sum_rule_final_integral": float(rows[-1]["ode_sum_int_minv2"]),
            "sum_rule_gap": float(abs(rows[-1]["Bw_deriv0_ratio"] - rows[-1]["ode_sum_int_minv2"])),
            "rows": rows,
        }

    return {
        "omegas": [float(w) for w in omegas],
        "a_grid": a_sorted,
        "x_tail_max": float(x_tail_max),
        "max_ode_balance_err": max_ode_balance_err,
        "max_squeeze_violation": max_squeeze_violation,
        "max_final_Ba_deriv0_ratio": max_tail_ba_ratio,
        "by_omega": by_omega,
    }


_MP_SATO_IBP_CACHE: Dict[Tuple[float, int, int], Dict[str, Any]] = {}
_MP_SATO_SOL_CACHE: Dict[Tuple[float, float, int, int], Dict[str, Any]] = {}


def _gl_rule_mp(n: int, dps: int) -> Tuple[List[mp.mpf], List[mp.mpf]]:
    """Newton-refined Gauss-Legendre rule on [-1, 1] in `mpmath` precision."""
    x_f, _ = special.roots_legendre(n)
    xs: List[mp.mpf] = []
    ws: List[mp.mpf] = []
    with mp.workdps(dps):
        for xf in x_f:
            x = mp.mpf(float(xf))
            for _ in range(4):
                p0, p1 = mp.mpf(1), x
                for k in range(2, n + 1):
                    p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
                dp = n * (x * p1 - p0) / (x * x - 1)
                x = x - p1 / dp
            p0, p1 = mp.mpf(1), x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            ws.append(2 / ((1 - x * x) * dp * dp))
            xs.append(x)
    return xs, ws


def _leg_poly_derivs_mp(u: mp.mpf, n_b: int) -> Tuple[List[mp.mpf], List[mp.mpf]]:
    """Evaluate Legendre polynomials P_j(u) and derivatives P'_j(u) for 0 <= j < n_b."""
    P = [mp.mpf(0)] * n_b
    dP = [mp.mpf(0)] * n_b
    P[0] = mp.mpf(1)
    if n_b > 1:
        P[1] = u
        dP[1] = mp.mpf(1)
    for j in range(2, n_b):
        P[j] = ((2 * j - 1) * u * P[j - 1] - (j - 1) * P[j - 2]) / j
        dP[j] = j * P[j - 1] + u * dP[j - 1]
    return P, dP


def _get_mp_sato_ibp_cache(a: float, n_basis: int, dps_solve: int) -> Dict[str, Any]:
    """Build and cache exact polynomial C'_{jk}(s) tables and mpmath GL quadratures."""
    key = (float(a), int(n_basis), int(dps_solve))
    cached = _MP_SATO_IBP_CACHE.get(key)
    if cached is not None:
        return cached

    fact = [math.factorial(i) for i in range(4 * n_basis + 4)]
    r_max = 2 * n_basis - 1
    coeff_rat: List[List[List[Fraction]]] = [
        [[Fraction(0) for _ in range(r_max)] for _ in range(n_basis)] for _ in range(n_basis)
    ]
    for j in range(n_basis):
        for k in range(n_basis):
            for m in range(j + 1):
                num_j = fact[j + m]
                den_j = fact[j - m] * fact[m]
                for n in range(k + 1):
                    r = m + n
                    sgn = -1 if (r % 2 == 1) else 1
                    coeff_rat[j][k][r] += Fraction(
                        sgn * num_j * fact[k + n],
                        den_j * fact[k - n] * fact[n] * fact[r],
                    )

    with mp.workdps(dps_solve):
        coeff_mp = [
            [
                [mp.mpf(coeff_rat[j][k][r].numerator) / mp.mpf(coeff_rat[j][k][r].denominator) for r in range(j + k + 1)]
                for k in range(n_basis)
            ]
            for j in range(n_basis)
        ]
        a_mp = mp.mpf(str(a))
        L_mp = mp.log(a_mp)
        two_L = 2 * L_mp
        norms = [mp.sqrt(mp.mpf(2 * j + 1) / two_L) for j in range(n_basis)]
        gx, gw = _gl_rule_mp(n_basis + 8, dps_solve)
        base_cuts = [
            mp.mpf(0), mp.mpf("1e-18"), mp.mpf("1e-13"), mp.mpf("1e-9"),
            mp.mpf("1e-6"), mp.mpf("1e-4"), mp.mpf("1e-2"), mp.mpf("0.05"),
            mp.mpf("0.15"), mp.mpf("0.4"), mp.mpf("0.8"), two_L,
        ]
        for n in range(2, int(a * a) + 1):
            ln_n = mp.log(mp.mpf(n))
            for off in ("0", "1e-18", "1e-13", "1e-9", "1e-6", "1e-4", "2e-3", "2e-2"):
                v = ln_n + mp.mpf(off)
                if v <= two_L:
                    base_cuts.append(v)
        raw = sorted(base_cuts)
        cuts = [raw[0]]
        for c in raw[1:]:
            if c - cuts[-1] > mp.mpf("1e-20"):
                cuts.append(c)
        cuts[-1] = two_L

        s_nodes: List[mp.mpf] = []
        w_nodes: List[mp.mpf] = []
        for l_c, r_c in zip(cuts[:-1], cuts[1:]):
            mid = mp.mpf("0.5") * (l_c + r_c)
            hlf = mp.mpf("0.5") * (r_c - l_c)
            for x, w in zip(gx, gw):
                s_nodes.append(mid + hlf * x)
                w_nodes.append(hlf * w)

        q_mat = [[(1 - sv / two_L) ** r for r in range(r_max)] for sv in s_nodes]
        ed_mat = [
            [(norms[j] / L_mp) * d for j, d in enumerate(_leg_poly_derivs_mp((sv - L_mp) / L_mp, n_basis)[1])]
            for sv in s_nodes
        ]

        n_t = max(80, n_basis + 32)
        gu, gwu = _gl_rule_mp(n_t, dps_solve)
        tq = [L_mp * u for u in gu]
        wtq = [L_mp * w for w in gwu]
        p_t = [_leg_poly_derivs_mp(u, n_basis)[0] for u in gu]
        bvals = [[norms[j] * p_t[q_i][j] for q_i in range(n_t)] for j in range(n_basis)]

        data = {
            "a_mp": a_mp,
            "L_mp": L_mp,
            "two_L": two_L,
            "r_max": r_max,
            "norms": norms,
            "coeff_mp": coeff_mp,
            "s_nodes": s_nodes,
            "w_nodes": w_nodes,
            "q_mat": q_mat,
            "ed_mat": ed_mat,
            "n_t": n_t,
            "tq": tq,
            "wtq": wtq,
            "bvals": bvals,
        }
    _MP_SATO_IBP_CACHE[key] = data
    return data


def _eval_E_norm_complex(
    a: float,
    omega: float,
    z_pts: np.ndarray,
    n_basis: int = 24,
    dps: int = 45,
) -> np.ndarray:
    """
    Evaluate the entire normalized canonical germ E_norm^{(omega)}(z) = A_norm(z) - i m^2 B_norm(z)
    at arbitrary complex z_pts in C directly from the IBP Hankel resolvent in high precision
    `mpmath` (`>= 65` digits for small-omega resolvent solves), avoiding float64 cancellation.
    """
    from omega_zero_limit import K1_omega_log_mp

    z_arr = np.asarray(z_pts, dtype=np.complex128)
    if a <= 1.0:
        out = np.zeros_like(z_arr, dtype=np.complex128)
        with mp.workdps(dps):
            w_mp = mp.mpf(str(omega))
            at0 = xi_mp(mp.mpf("0.5") + w_mp)
            for idx, zv in enumerate(z_arr):
                z_mp = mp.mpc(float(np.real(zv)), float(np.imag(zv)))
                xi_p = xi_mp(mp.mpf("0.5") + w_mp - 1j * z_mp)
                val = xi_p * mp.power(mp.mpf(str(a)), 1j * z_mp) / at0 * xi_mp(mp.mpf("0.5") + w_mp)
                out[idx] = complex(val)
        return out

    dps_solve = max(int(dps), 65)
    sol_key = (float(a), float(omega), int(n_basis), int(dps_solve))
    base = _get_mp_sato_ibp_cache(a, n_basis, dps_solve)

    with mp.workdps(dps_solve):
        w_mp = mp.mpf(str(omega))
        a_mp = base["a_mp"]
        two_L = base["two_L"]
        r_max = base["r_max"]
        norms = base["norms"]
        coeff_mp = base["coeff_mp"]
        s_nodes = base["s_nodes"]
        w_nodes = base["w_nodes"]
        q_mat = base["q_mat"]
        ed_mat = base["ed_mat"]
        n_t = base["n_t"]
        tq = base["tq"]
        wtq = base["wtq"]
        bvals = base["bvals"]
        sqrt_a_half = mp.mpf("0.5") * mp.sqrt(a_mp)
        a_inv_sqrt = 1 / mp.sqrt(a_mp)

        sol = _MP_SATO_SOL_CACHE.get(sol_key)
        if sol is None:
            k1_w = [w_nodes[i] * K1_omega_log_mp(s_nodes[i], w_mp) for i in range(len(s_nodes))]
            mu_k1 = [mp.fsum(k1_w[i] * q_mat[i][r] for i in range(len(s_nodes))) for r in range(r_max)]
            H_mp = mp.matrix(n_basis, n_basis)
            for j in range(n_basis):
                for k in range(j, n_basis):
                    s_v = mp.fsum(coeff_mp[j][k][r] * mu_k1[r] for r in range(j + k + 1))
                    val = mp.sqrt(mp.mpf((2 * j + 1) * (2 * k + 1))) / two_L * s_v
                    H_mp[j, k] = val
                    H_mp[k, j] = val
            k1_end = K1_omega_log_mp(two_L, w_mp)
            b_mp = mp.matrix(
                [
                    a_inv_sqrt * (k1_end * norms[j] - mp.fsum(k1_w[i] * ed_mat[i][j] for i in range(len(s_nodes))))
                    for j in range(n_basis)
                ]
            )
            I_mp = mp.eye(n_basis)
            c_plus = mp.lu_solve(I_mp + H_mp, b_mp)
            c_minus = mp.lu_solve(I_mp - H_mp, b_mp)
            phi_sum_w = [wtq[q_i] * mp.fsum((c_plus[j] + c_minus[j]) * bvals[j][q_i] for j in range(n_basis)) for q_i in range(n_t)]
            phi_diff_w = [wtq[q_i] * mp.fsum((c_plus[j] - c_minus[j]) * bvals[j][q_i] for j in range(n_basis)) for q_i in range(n_t)]
            a_t0 = 1 + sqrt_a_half * (-mp.fsum(phi_sum_w) - mp.fsum(phi_diff_w))
            sol = {"phi_sum_w": phi_sum_w, "phi_diff_w": phi_diff_w, "a_t0": a_t0}
            _MP_SATO_SOL_CACHE[sol_key] = sol

        phi_sum_w = sol["phi_sum_w"]
        phi_diff_w = sol["phi_diff_w"]
        a_t0 = sol["a_t0"]
        out = np.zeros_like(z_arr, dtype=np.complex128)
        for idx, zv in enumerate(z_arr):
            zc = complex(zv)
            z_mp = mp.mpc(zc.real, zc.imag)
            xi_p = xi_mp(mp.mpf("0.5") + w_mp - 1j * z_mp)
            xi_m = xi_mp(mp.mpf("0.5") - w_mp - 1j * z_mp)
            ft_s = mp.fsum(phi_sum_w[q_i] * mp.exp(-1j * z_mp * tq[q_i]) for q_i in range(n_t))
            ft_d = mp.fsum(phi_diff_w[q_i] * mp.exp(+1j * z_mp * tq[q_i]) for q_i in range(n_t))
            Xi_z = xi_p * mp.power(a_mp, 1j * z_mp) + sqrt_a_half * (-xi_m * ft_s - xi_p * ft_d)
            out[idx] = complex(Xi_z / a_t0)
    return out


def _eval_E_norm_zero_complex(
    a: float,
    z_pts: np.ndarray,
    n_basis: int = 24,
    dps: int = 45,
) -> np.ndarray:
    """
    Evaluate the exact omega -> 0+ parity-Schur limiting holomorphic germ E_norm^{(0)}(z)
    at arbitrary complex z_pts in C in `mpmath` (`>= 65` digits), matching Lean
    `tendsto_parity_schur_normalized_pair`.
    """
    from omega_zero_limit import renormalized_defect_limit_mp

    z_arr = np.asarray(z_pts, dtype=np.complex128)
    dps_solve = max(int(dps), 65)
    sol_key = (float(a), 0.0, int(n_basis), int(dps_solve))
    base = _get_mp_sato_ibp_cache(a, n_basis, dps_solve)

    with mp.workdps(dps_solve):
        a_mp = base["a_mp"]
        two_L = base["two_L"]
        r_max = base["r_max"]
        norms = base["norms"]
        coeff_mp = base["coeff_mp"]
        s_nodes = base["s_nodes"]
        w_nodes = base["w_nodes"]
        q_mat = base["q_mat"]
        n_t = base["n_t"]
        tq = base["tq"]
        wtq = base["wtq"]
        bvals = base["bvals"]
        sqrt_a_half = mp.mpf("0.5") * mp.sqrt(a_mp)
        a_inv_sqrt = 1 / mp.sqrt(a_mp)

        sol = _MP_SATO_SOL_CACHE.get(sol_key)
        if sol is None:
            d0_w = [
                w_nodes[i] * mp.exp(s_nodes[i] / 2) * renormalized_defect_limit_mp(mp.exp(s_nodes[i]))
                for i in range(len(s_nodes))
            ]
            mu_d0 = [mp.fsum(d0_w[i] * q_mat[i][r] for i in range(len(s_nodes))) for r in range(r_max)]
            K1_mp = mp.matrix(n_basis, n_basis)
            for j in range(n_basis):
                for k in range(j, n_basis):
                    s_v = mp.fsum(coeff_mp[j][k][r] * mu_d0[r] for r in range(j + k + 1))
                    val = -mp.sqrt(mp.mpf((2 * j + 1) * (2 * k + 1))) / two_L * s_v
                    K1_mp[j, k] = val
                    K1_mp[k, j] = val

            b0_mp = [a_inv_sqrt * ((-1) ** j) * norms[j] for j in range(n_basis)]
            even_idx = [j for j in range(n_basis) if j % 2 == 0]
            odd_idx = [j for j in range(n_basis) if j % 2 == 1]
            half = n_basis // 2
            K_pp = mp.matrix([[K1_mp[even_idx[i], even_idx[j]] for j in range(half)] for i in range(half)])
            K_mm = mp.matrix([[K1_mp[odd_idx[i], odd_idx[j]] for j in range(half)] for i in range(half)])
            K_pm = mp.matrix([[K1_mp[even_idx[i], odd_idx[j]] for j in range(half)] for i in range(half)])
            b0_p = mp.matrix([b0_mp[j] for j in even_idx])
            b0_m = mp.matrix([b0_mp[j] for j in odd_idx])

            psi_p_odd = mp.lu_solve(K_mm, b0_m)
            psi_p_even = mp.mpf("0.5") * (b0_p - K_pm * psi_p_odd)
            psi_m_even = -mp.lu_solve(K_pp, b0_p)
            psi_m_odd = mp.mpf("0.5") * (b0_m + K_pm.T * psi_m_even)

            v_pole = [mp.mpf(0)] * n_basis
            v_re = [mp.mpf(0)] * n_basis
            v_ro = [mp.mpf(0)] * n_basis
            for idx_h, j in enumerate(odd_idx):
                v_pole[j] = psi_p_odd[idx_h]
                v_ro[j] = psi_m_odd[idx_h]
            for idx_h, j in enumerate(even_idx):
                v_pole[j] = psi_m_even[idx_h]
                v_re[j] = psi_p_even[idx_h]

            w_pole = [wtq[q_i] * mp.fsum(v_pole[j] * bvals[j][q_i] for j in range(n_basis)) for q_i in range(n_t)]
            w_re = [wtq[q_i] * mp.fsum(v_re[j] * bvals[j][q_i] for j in range(n_basis)) for q_i in range(n_t)]
            w_ro = [wtq[q_i] * mp.fsum(v_ro[j] * bvals[j][q_i] for j in range(n_basis)) for q_i in range(n_t)]
            at0_zero = 1 - mp.sqrt(a_mp) * mp.fsum(w_re)
            sol = {"w_pole": w_pole, "w_re": w_re, "w_ro": w_ro, "at0_zero": at0_zero}
            _MP_SATO_SOL_CACHE[sol_key] = sol

        w_pole = sol["w_pole"]
        w_re = sol["w_re"]
        w_ro = sol["w_ro"]
        at0_zero = sol["at0_zero"]
        out = np.zeros_like(z_arr, dtype=np.complex128)
        for idx, zv in enumerate(z_arr):
            zc = complex(zv)
            z_mp = mp.mpc(zc.real, zc.imag)
            s_z = mp.mpf("0.5") - 1j * z_mp
            xi_z = xi_mp(s_z)
            xip_z = mp.diff(xi_mp, s_z)
            pole_ft = mp.fsum(w_pole[q_i] * mp.exp(-1j * z_mp * tq[q_i]) for q_i in range(n_t))
            cos_ft = mp.fsum(w_re[q_i] * mp.cos(z_mp * tq[q_i]) for q_i in range(n_t))
            sin_ft = mp.fsum(w_ro[q_i] * mp.sin(z_mp * tq[q_i]) for q_i in range(n_t))
            Xi0 = xi_z * (mp.power(a_mp, 1j * z_mp) + sqrt_a_half * (-2 * cos_ft + 2j * sin_ft)) + sqrt_a_half * xip_z * pole_ft
            out[idx] = complex(Xi0 / at0_zero)
    return out


def _pair_from_E(E_z: np.ndarray, E_zbar_conj: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return canonical complexified pair (A_norm(z), m^2 B_norm(z)) via Schwarz reflection."""
    A_z = 0.5 * (E_z + np.conj(E_zbar_conj))
    m2B_z = 0.5j * (E_z - np.conj(E_zbar_conj))
    return A_z, m2B_z


def verify_sato_hyperfunction_canonical_convergence(
    a: float = 1.75,
    omegas: Sequence[float] = (0.04, 0.02, 0.01, 0.005, 0.0025),
    y0: float = 0.25,
    x_max: float = 16.0,
    n_x: int = 33,
    n_basis: int = 24,
    dps: int = 45,
) -> Dict[str, Any]:
    """
    Verify omega -> 0+ Sato hyperfunction and distributional convergence of the
    normalized canonical pair (A_norm^{(omega)}, m_omega^2 B_norm^{(omega)}) at a = 1.75:
      1. Uniform O(omega) convergence of upper/lower holomorphic strip representatives
         F_plus(x + i y0) = +0.5 F(x + i y0) and F_minus(x - i y0) = -0.5 F(x - i y0) on |x| <= x_max.
      2. Boundary-value hyperfunction jump recovery F_+(x + i y) - F_-(x - i y) -> F(x) as y -> 0+.
      3. Distributional & Cauchy-Sato contour integral pairing convergence against smooth
         compactly supported / Gaussian analytic test functions phi(z) = exp(-(z - 1.5)^2 / 18).
    """
    x_real = np.linspace(-x_max, x_max, n_x)
    z_up = x_real + 1j * y0
    z_dn = x_real - 1j * y0

    # Complex reflection points for A_norm and m^2 B_norm:
    E0_real = _eval_E_norm_zero_complex(a, x_real, n_basis=n_basis, dps=dps)
    E0_up = _eval_E_norm_zero_complex(a, z_up, n_basis=n_basis, dps=dps)
    E0_dn = _eval_E_norm_zero_complex(a, z_dn, n_basis=n_basis, dps=dps)
    A0_real, B0_real = _pair_from_E(E0_real, E0_real)
    A0_up, B0_up = _pair_from_E(E0_up, E0_dn)
    A0_dn, B0_dn = _pair_from_E(E0_dn, E0_up)

    # Real-axis GL pairing test & complex Sato strip contour pairing
    gl_x, gl_w = special.roots_legendre(40)
    xq = x_max * gl_x
    wq = x_max * gl_w
    z_q_up = xq + 1j * y0
    z_q_dn = xq - 1j * y0

    def _phi_test(z: np.ndarray) -> np.ndarray:
        return np.exp(-((z - 1.5) ** 2) / 18.0)

    phi_real_q = _phi_test(xq)
    phi_up_q = _phi_test(z_q_up)
    phi_dn_q = _phi_test(z_q_dn)

    Eq0_r = _eval_E_norm_zero_complex(a, xq, n_basis=n_basis, dps=dps)
    Eq0_u = _eval_E_norm_zero_complex(a, z_q_up, n_basis=n_basis, dps=dps)
    Eq0_d = _eval_E_norm_zero_complex(a, z_q_dn, n_basis=n_basis, dps=dps)
    Aq0_r, Bq0_r = _pair_from_E(Eq0_r, Eq0_r)
    Aq0_u, Bq0_u = _pair_from_E(Eq0_u, Eq0_d)
    Aq0_d, Bq0_d = _pair_from_E(Eq0_d, Eq0_u)

    pair0_A_real = complex(np.dot(wq, Aq0_r * phi_real_q))
    pair0_B_real = complex(np.dot(wq, Bq0_r * phi_real_q))
    # Sato contour pairing int_{-x_max}^{x_max} (F_+(x+iy0) phi(x+iy0) - F_-(x-iy0) phi(x-iy0)) dx
    # (note: with y0=0.25 this differs by tiny boundary vertical-segment contribution at |x|=x_max!)
    pair0_A_strip = complex(np.dot(wq, (0.5 * Aq0_u) * phi_up_q - (-0.5 * Aq0_d) * phi_dn_q))
    pair0_B_strip = complex(np.dot(wq, (0.5 * Bq0_u) * phi_up_q - (-0.5 * Bq0_d) * phi_dn_q))

    om_sorted = sorted([float(w) for w in omegas], reverse=True)
    rows: List[Dict[str, float]] = []
    for w in om_sorted:
        Ew_r = _eval_E_norm_complex(a, w, x_real, n_basis=n_basis, dps=dps)
        Ew_u = _eval_E_norm_complex(a, w, z_up, n_basis=n_basis, dps=dps)
        Ew_d = _eval_E_norm_complex(a, w, z_dn, n_basis=n_basis, dps=dps)
        Aw_r, Bw_r = _pair_from_E(Ew_r, Ew_r)
        Aw_u, Bw_u = _pair_from_E(Ew_u, Ew_d)
        Aw_d, Bw_d = _pair_from_E(Ew_d, Ew_u)

        strip_err_A = float(0.5 * np.max(np.abs(Aw_u - A0_up)))
        strip_err_B = float(0.5 * np.max(np.abs(Bw_u - B0_up)))
        real_err_A = float(np.max(np.abs(Aw_r - A0_real)))
        real_err_B = float(np.max(np.abs(Bw_r - B0_real)))

        Eqw_r = _eval_E_norm_complex(a, w, xq, n_basis=n_basis, dps=dps)
        Eqw_u = _eval_E_norm_complex(a, w, z_q_up, n_basis=n_basis, dps=dps)
        Eqw_d = _eval_E_norm_complex(a, w, z_q_dn, n_basis=n_basis, dps=dps)
        Aqw_r, Bqw_r = _pair_from_E(Eqw_r, Eqw_r)
        Aqw_u, Bqw_u = _pair_from_E(Eqw_u, Eqw_d)
        Aqw_d, Bqw_d = _pair_from_E(Eqw_d, Eqw_u)

        dist_err_A = float(abs(np.dot(wq, Aqw_r * phi_real_q) - pair0_A_real))
        dist_err_B = float(abs(np.dot(wq, Bqw_r * phi_real_q) - pair0_B_real))
        sato_err_A = float(
            abs(np.dot(wq, (0.5 * Aqw_u) * phi_up_q - (-0.5 * Aqw_d) * phi_dn_q) - pair0_A_strip)
        )
        sato_err_B = float(
            abs(np.dot(wq, (0.5 * Bqw_u) * phi_up_q - (-0.5 * Bqw_d) * phi_dn_q) - pair0_B_strip)
        )

        rows.append(
            {
                "omega": w,
                "strip_sup_err_A": strip_err_A,
                "strip_sup_err_B": strip_err_B,
                "real_sup_err_A": real_err_A,
                "real_sup_err_B": real_err_B,
                "dist_pairing_err_A": dist_err_A,
                "dist_pairing_err_B": dist_err_B,
                "sato_contour_err_A": sato_err_A,
                "sato_contour_err_B": sato_err_B,
            }
        )

    # Boundary-value jump recovery check at smallest omega as y -> 0+
    w_ref = om_sorted[-1]
    Er_ref = _eval_E_norm_complex(a, w_ref, x_real, n_basis=n_basis, dps=dps)
    Ar_ref, Br_ref = _pair_from_E(Er_ref, Er_ref)
    jump_rows: List[Dict[str, float]] = []
    for yv in (0.40, 0.20, 0.08, 0.03):
        Eu_y = _eval_E_norm_complex(a, w_ref, x_real + 1j * yv, n_basis=n_basis, dps=dps)
        Ed_y = _eval_E_norm_complex(a, w_ref, x_real - 1j * yv, n_basis=n_basis, dps=dps)
        Au_y, Bu_y = _pair_from_E(Eu_y, Ed_y)
        Ad_y, Bd_y = _pair_from_E(Ed_y, Eu_y)
        jump_A = 0.5 * Au_y - (-0.5 * Ad_y)
        jump_B = 0.5 * Bu_y - (-0.5 * Bd_y)
        jump_rows.append(
            {
                "y": float(yv),
                "jump_err_A": float(np.max(np.abs(jump_A - Ar_ref))),
                "jump_err_B": float(np.max(np.abs(jump_B - Br_ref))),
            }
        )

    log_w = np.log(np.array([r["omega"] for r in rows], dtype=float))
    slope_strip_A = float(np.polyfit(log_w, np.log([max(r["strip_sup_err_A"], 1e-300) for r in rows]), 1)[0])
    slope_strip_B = float(np.polyfit(log_w, np.log([max(r["strip_sup_err_B"], 1e-300) for r in rows]), 1)[0])
    slope_dist_B = float(np.polyfit(log_w, np.log([max(r["dist_pairing_err_B"], 1e-300) for r in rows]), 1)[0])

    return {
        "a": float(a),
        "y0": float(y0),
        "x_max": float(x_max),
        "rows": rows,
        "jump_rows": jump_rows,
        "slope_strip_A": slope_strip_A,
        "slope_strip_B": slope_strip_B,
        "slope_dist_B": slope_dist_B,
    }
