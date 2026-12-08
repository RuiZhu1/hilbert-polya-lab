#!/usr/bin/env python3
"""
coupled_double_limit.py
=======================
Problem 5 (Post-GRH Non-Commuting Double Limit & Coupled Diagonal Closure to B(E_Lag)):

Bridges `CoupledDoubleLimitClosure.lean` with high-precision numerical verification of:
1. Uncoupled `L^2(R)` commutation failure (`verify_uncoupled_plancherel_blowup`):
      lim_{omega -> 0+} lim_{a -> +inf} I_omega(a) / (4 * omega^2) = +inf
   because critical-line zeros `gamma_k` produce Lorentzian spikes of width `omega`,
   giving `I_omega(inf) / (4 * omega^2) ~ (1 / (2 * omega)) * (xi''(1/2) / xi(1/2))`
   with exact `omega^{-1}` divergence (log-log slope ~ -1.0).
2. Coupled off-axis Mellin-Cayley / Sato strip closure (`verify_coupled_sato_strip_closure`):
   On strips `z = u +/- i * y0` (`y0 in {0.25, 0.50}`), evaluating the finite-horizon
   truncated Mellin transfer function
      Theta_{omega, a}(z) = 1 - (-i z) * int_1^a (x^{-1/2} - h_omega^{<1>}(x)) x^{-1/2 + i z} dx
   (partitioned at every exact integer cusp) and Cayley-Sato representative
      C_{omega, a}^+(z) = (1 / omega) * (1 - Theta_{omega, a}(z)) / (1 + Theta_{omega, a}(z)),
      C_{omega, a}^-(z_bar) = -conj(C_{omega, a}^+(z)),
   along logarithmic coupling `omega(a) = c / ln(a)` yields `||D_omega||_{L^2} * a^{-y0} -> 0`
   and monotonic convergence to `-i * B_Lag(z) / A_Lag(z) = xi'(1/2 - i z) / xi(1/2 - i z)`.
3. Coupled sum-rule convergence (`verify_coupled_sum_rule_to_lagarias`):
   Evaluates `(1 / omega(a)) * int_0^{ln a} m_{omega(a)}(e^u)^{-2} du` along coupled `omega(a)`
   schedules (combining the exact continuum Stieltjes solver in the `a < sqrt(2)` boundary layer
   with the trace-free streaming identity `m_omega(a) = 1 / A_tilde_a(0)` from
   `post_grh_infinite_horizon.py`) and demonstrates convergence to
      B_Lag'(0) / A_Lag(0) = xi''(1/2) / xi(1/2) ~ 0.04620998623.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import mpmath as mp
import numpy as np
from scipy import interpolate, special

_CORE_DIR = str(Path(__file__).resolve().parent)
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

from asymptotic_cancellation_explorer import compute_plancherel_energy_mp  # noqa: E402
from canonical_hamiltonian import lagarias_AB_mp, xi_mp  # noqa: E402
from omega_zero_limit import K1_omega_log_mp, suzuki_h_omega_1_mp  # noqa: E402
from post_grh_infinite_horizon import (  # noqa: E402
    _eval_Ba_deriv0_and_m_streaming,
    get_process_vmhwm_mib,
)


# ============================================================================
# Part 1: Uncoupled L^2(R) Plancherel 1/omega Divergence Verification
# ============================================================================

def verify_uncoupled_plancherel_blowup(
    omegas: Sequence[float] = (0.35, 0.20, 0.12, 0.06, 0.03),
    u_max: float = 180.0,
    n_pts: int = 2400,
    spike_delta: float = 0.5,
    dps: int = 22,
) -> Dict[str, Any]:
    """
    Verify why uncoupled commutation `lim_{omega->0+} lim_{a->+inf} I_omega(a)/(4*omega^2)`
    diverges as `c / omega`:
      I_omega(inf) / (4*omega^2) ~ (1 / (2*omega)) * (xi''(1/2) / xi(1/2)),
    while confirming the local Lorentzian spike around `gamma_1 ~ 14.1347` satisfies the exact
    arctangent lower bound `(2 / (pi * omega * (gamma_1 + delta)^2)) * arctan(delta / omega)`.
    """
    om_sorted = sorted([float(w) for w in omegas], reverse=True)
    if any(w <= 0.0 for w in om_sorted):
        raise ValueError("All omega values must be strictly positive.")

    with mp.workdps(max(dps, 30)):
        xi0 = mp.re(xi_mp(mp.mpf("0.5")))
        xi2 = mp.re(mp.diff(xi_mp, mp.mpf("0.5"), 2))
        xi_second_ratio = float(xi2 / xi0)
        A0, _, d2A0 = lagarias_AB_mp(mp.mpf("0"), need_second_deriv=True)
        lagarias_ratio = float(mp.re(-d2A0 / A0))
        gamma_1 = float(mp.im(mp.zetazero(1)))

    # Precompute Gauss-Legendre grid for local Lorentzian spike integral around gamma_1
    gx_s, gw_s = special.roots_legendre(48)
    u_spike = gamma_1 + spike_delta * gx_s
    w_spike = spike_delta * gw_s

    rows: List[Dict[str, float]] = []
    for w in om_sorted:
        pl = compute_plancherel_energy_mp(omega=w, u_max=u_max, n_pts=n_pts, dps=dps)
        i_pl = float(pl["plancherel_total_est"])
        renorm = i_pl / (4.0 * w * w)
        pred = xi_second_ratio / (2.0 * w)

        with mp.workdps(dps):
            w_mp = mp.mpf(str(w))
            s_p = mp.mpf("0.5") + w_mp
            s_m = mp.mpf("0.5") - w_mp
            spike_vals = np.empty_like(u_spike, dtype=float)
            for idx, uv in enumerate(u_spike):
                u_mp = mp.mpf(float(uv))
                th = xi_mp(s_m - 1j * u_mp) / xi_mp(s_p - 1j * u_mp)
                spike_vals[idx] = float(abs(1 - th) ** 2) / (float(uv) ** 2)
        local_spike_renorm = float(np.dot(w_spike, spike_vals)) / (math.pi * 4.0 * w * w)
        arctan_lb = (2.0 * math.atan(spike_delta / w)) / (
            math.pi * w * ((gamma_1 + spike_delta) ** 2)
        )

        rows.append(
            {
                "omega": w,
                "I_omega_plancherel": i_pl,
                "renorm_I_over_4w2": renorm,
                "residue_prediction": pred,
                "pred_ratio": renorm / pred,
                "omega_times_renorm": w * renorm,
                "local_spike_gamma1_renorm": local_spike_renorm,
                "arctan_lower_bound": arctan_lb,
                "exceeds_arctan_bound": bool(local_spike_renorm >= arctan_lb),
            }
        )

    log_w = np.log(np.array([r["omega"] for r in rows], dtype=float))
    log_ren = np.log(np.array([r["renorm_I_over_4w2"] for r in rows], dtype=float))
    empirical_slope = float(np.polyfit(log_w, log_ren, 1)[0])

    ren_vals = [r["renorm_I_over_4w2"] for r in rows]
    is_strictly_increasing = all(curr > prev for prev, curr in zip(ren_vals[:-1], ren_vals[1:]))

    return {
        "xi_second_deriv_over_xi_half": xi_second_ratio,
        "lagarias_B_deriv0_over_A0": lagarias_ratio,
        "gamma_1": gamma_1,
        "spike_delta": float(spike_delta),
        "rows": rows,
        "empirical_inv_omega_slope": empirical_slope,
        "is_strictly_diverging": is_strictly_increasing,
        "vmhwm_mib": get_process_vmhwm_mib(),
    }


# ============================================================================
# Part 2: Coupled Off-Axis Mellin-Cayley / Sato Strip Closure
# ============================================================================

def _cusp_broken_defect_quadrature(
    a: float,
    omega: float,
    grade: int = 5,
    quad_n: int = 16,
    dps: int = 25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build cusp-graded Gauss-Legendre quadrature nodes on `[1, a]` partitioned strictly at
    every integer `k` (`1 <= k < a`), returning `(x_nodes, weights, diff_vals)` where
    `diff_vals = x^{-1/2} - h_omega^{<1>}(x)` evaluated in `mpmath` at precision `dps`.
    """
    if a <= 1.0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float), np.zeros(0, dtype=float)

    gx, gw = special.roots_legendre(quad_n)
    u01 = 0.5 * (1.0 + gx)
    w01 = 0.5 * gw

    max_k = int(math.floor(a))
    edges: List[float] = [float(k) for k in range(1, max_k + 1)]
    if a - edges[-1] > 1e-14:
        edges.append(float(a))

    x_list: List[float] = []
    w_list: List[float] = []
    d_list: List[float] = []
    with mp.workdps(dps):
        w_mp = mp.mpf(str(omega))
        for xl, xr in zip(edges[:-1], edges[1:]):
            dx = xr - xl
            if dx <= 0.0:
                continue
            xq = xl + dx * (u01 ** grade)
            wq = dx * grade * (u01 ** (grade - 1)) * w01
            for xv, wv in zip(xq, wq):
                xmp = mp.mpf(float(xv))
                diff = float(1 / mp.sqrt(xmp) - suzuki_h_omega_1_mp(xmp, w_mp))
                x_list.append(float(xv))
                w_list.append(float(wv))
                d_list.append(diff)

    return (
        np.asarray(x_list, dtype=float),
        np.asarray(w_list, dtype=float),
        np.asarray(d_list, dtype=float),
    )


def verify_coupled_sato_strip_closure(
    a_horizons: Sequence[float] = (1.8, 3.0, 5.0, 8.0, 14.0, 24.0),
    y0_levels: Sequence[float] = (0.25, 0.50),
    c_schedule: float = 0.30,
    alpha_schedule: float = 1.0,
    u_grid: Sequence[float] | None = None,
    grade: int = 5,
    quad_n: int = 16,
    dps: int = 25,
) -> Dict[str, Any]:
    """
    Verify off-axis Sato strip closure along coupled schedule `omega(a) = c / (ln a)^alpha`:
      Theta_{omega, a}(z) = 1 - (-i z) int_1^a (x^{-1/2} - h_omega^{<1>}(x)) x^{-1/2 + i z} dx
    and Cayley-Sato representative
      C_{omega, a}^+(z) = (1 / omega) * (1 - Theta_{omega, a}(z)) / (1 + Theta_{omega, a}(z))
    converging to `-i * B_Lag(z) / A_Lag(z) = xi'(1/2 - i z) / xi(1/2 - i z)` on both
    `z = u + i y0` and (by exact Schwarz symmetry) `z = u - i y0`.
    """
    a_sorted = sorted([float(a) for a in a_horizons])
    if any(a <= 1.0 for a in a_sorted):
        raise ValueError("All horizon radii a must exceed 1.0.")
    if c_schedule <= 0.0 or alpha_schedule <= 0.0:
        raise ValueError("Schedule parameters c_schedule and alpha_schedule must be positive.")

    if u_grid is None:
        u_arr = np.linspace(-16.0, 16.0, 33)
    else:
        u_arr = np.asarray(list(u_grid), dtype=float)

    exact_by_y0: Dict[float, Dict[str, np.ndarray]] = {}
    with mp.workdps(max(dps, 32)):
        for y0 in y0_levels:
            y0_f = float(y0)
            z_up = u_arr + 1j * y0_f
            z_dn = u_arr - 1j * y0_f
            ex_up = np.empty(len(z_up), dtype=np.complex128)
            ex_dn = np.empty(len(z_dn), dtype=np.complex128)
            for idx, (zu, zd) in enumerate(zip(z_up, z_dn)):
                Au, Bu = lagarias_AB_mp(mp.mpc(float(zu.real), float(zu.imag)))
                Ad, Bd = lagarias_AB_mp(mp.mpc(float(zd.real), float(zd.imag)))
                ex_up[idx] = complex(-1j * Bu / Au)
                ex_dn[idx] = complex(-1j * Bd / Ad)
            exact_by_y0[y0_f] = {"z_up": z_up, "z_dn": z_dn, "ex_up": ex_up, "ex_dn": ex_dn}

    by_y0: Dict[str, Any] = {f"{float(y0):.2f}": [] for y0 in y0_levels}
    cayley_bridge_checks: List[Dict[str, float]] = []

    # Probe exact off-axis infinite-a O(omega^2) Cayley error at z = 2.0 + 0.50i
    z_probe = 2.0 + 0.50j
    with mp.workdps(40):
        A_p, B_p = lagarias_AB_mp(mp.mpc(z_probe.real, z_probe.imag))
        ex_probe = complex(-1j * B_p / A_p)

    for a_val in a_sorted:
        ln_a = math.log(a_val)
        omega = c_schedule * (ln_a ** (-alpha_schedule))
        x_np, w_np, d_np = _cusp_broken_defect_quadrature(
            a=a_val, omega=omega, grade=grade, quad_n=quad_n, dps=dps
        )
        ln_x = np.log(x_np)
        d_sq_in = float(np.dot(w_np, (d_np / (2.0 * omega)) ** 2))

        with mp.workdps(36):
            w_mp = mp.mpf(str(omega))
            s_p = mp.mpf("0.5") - 1j * mp.mpc(z_probe.real, z_probe.imag)
            th_p = complex(xi_mp(s_p - w_mp) / xi_mp(s_p + w_mp))
            cay_inf_p = (1.0 - th_p) / (omega * (1.0 + th_p))
        cay_o2_err = abs(cay_inf_p - ex_probe)
        cayley_bridge_checks.append(
            {
                "a": a_val,
                "omega": omega,
                "cayley_inf_o2_err": float(cay_o2_err),
                "err_over_omega_sq": float(cay_o2_err / (omega * omega)),
            }
        )

        for y0 in y0_levels:
            y0_f = float(y0)
            y_key = f"{y0_f:.2f}"
            z_up = exact_by_y0[y0_f]["z_up"]
            ex_up = exact_by_y0[y0_f]["ex_up"]
            ex_dn = exact_by_y0[y0_f]["ex_dn"]

            th_up = np.empty(len(z_up), dtype=np.complex128)
            for idx, zv in enumerate(z_up):
                ker = np.exp((-0.5 + 1j * zv) * ln_x)
                integral = np.dot(w_np, d_np * ker)
                th_up[idx] = 1.0 - (-1j * zv) * integral

            cay_up = (1.0 - th_up) / (omega * (1.0 + th_up))
            cay_dn = -np.conj(cay_up)
            # Sato defining pair F_+(u + i y0) = +0.5 C^+, F_-(u - i y0) = -0.5 C^-
            jump_trunc = 0.5 * cay_up - (-0.5 * cay_dn)
            jump_exact = 0.5 * ex_up - (-0.5 * ex_dn)

            err_up = np.abs(cay_up - ex_up)
            err_dn = np.abs(cay_dn - ex_dn)
            err_jump = np.abs(jump_trunc - jump_exact)

            # Explicit infinite-a comparison at u = 0 + i y0 for tail Cauchy-Schwarz audit
            z_mid = 1j * y0_f
            idx_mid = int(np.argmin(np.abs(u_arr)))
            with mp.workdps(32):
                w_mp = mp.mpf(str(omega))
                s_mid = mp.mpf("0.5") - 1j * mp.mpc(float(z_up[idx_mid].real), y0_f)
                th_inf_mid = complex(xi_mp(s_mid - w_mp) / xi_mp(s_mid + w_mp))
            tail_theta_over_w = abs(th_inf_mid - th_up[idx_mid]) / omega

            by_y0[y_key].append(
                {
                    "a": a_val,
                    "omega": omega,
                    "D_L2_sq_in_1_a": d_sq_in,
                    "schedule_envelope": float((omega ** (-0.5)) * (a_val ** (-y0_f))),
                    "max_upper_err": float(np.max(err_up)),
                    "max_lower_err": float(np.max(err_dn)),
                    "rms_upper_err": float(np.sqrt(np.mean(err_up ** 2))),
                    "max_sato_jump_err": float(np.max(err_jump)),
                    "mid_tail_theta_diff_over_omega": float(tail_theta_over_w),
                }
            )

    summary_by_y0: Dict[str, Any] = {}
    all_monotone = True
    for y_key, rows in by_y0.items():
        max_errs = [r["max_upper_err"] for r in rows]
        rms_errs = [r["rms_upper_err"] for r in rows]
        mono_max = all(curr < prev for prev, curr in zip(max_errs[:-1], max_errs[1:]))
        mono_rms = all(curr < prev for prev, curr in zip(rms_errs[:-1], rms_errs[1:]))
        all_monotone = all_monotone and mono_max and mono_rms
        summary_by_y0[y_key] = {
            "rows": rows,
            "is_monotone_max": mono_max,
            "is_monotone_rms": mono_rms,
            "initial_max_err": max_errs[0],
            "final_max_err": max_errs[-1],
            "reduction_factor": max_errs[0] / max(max_errs[-1], 1e-15),
        }

    return {
        "a_horizons": a_sorted,
        "y0_levels": [float(y) for y in y0_levels],
        "c_schedule": float(c_schedule),
        "alpha_schedule": float(alpha_schedule),
        "u_grid": u_arr.tolist(),
        "by_y0": summary_by_y0,
        "cayley_o2_bridge": cayley_bridge_checks,
        "all_monotone": all_monotone,
        "vmhwm_mib": get_process_vmhwm_mib(),
    }


# ============================================================================
# Part 3: Coupled Sum-Rule Convergence to B_Lag'(0) / A_Lag(0) = xi''(1/2)/xi(1/2)
# ============================================================================

def _make_k1_log_evaluator(
    omega: float, L_max: float, dps: int = 34
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Precompute Suzuki's antiderivative kernel `K_omega^{<1>}(e^y)` once for a fixed `omega`
    across `y <= ln(2 * L_max)`, enabling fast PCHIP evaluation across all `a < sqrt(2)`.
    """
    y_min = max(math.log(1e-7) + math.log(1e-7) / max(omega, 0.005), -180.0)
    y_hi = math.log(2.0 * L_max)
    if y_min < -25.0 < y_hi:
        y_tab = np.unique(
            np.concatenate([np.linspace(y_min, -25.0, 96), np.linspace(-25.0, y_hi, 192)])
        )
    else:
        y_tab = np.linspace(y_min, y_hi, 240)

    with mp.workdps(dps):
        w_mp = mp.mpf(str(omega))
        k1_tab = np.array(
            [float(K1_omega_log_mp(mp.exp(mp.mpf(float(yv))), w_mp)) for yv in y_tab],
            dtype=float,
        )
        c0_asymp = float(mp.power(2 * mp.pi, w_mp) / mp.gamma(w_mp + 1))

    pchip = interpolate.PchipInterpolator(y_tab, k1_tab)

    def eval_k1_log(y_arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(y_arr, dtype=float)
        below = y_arr < y_min
        if np.any(~below):
            out[~below] = pchip(y_arr[~below])
        if np.any(below):
            out[below] = c0_asymp * np.exp(omega * y_arr[below])
        return out

    return eval_k1_log


def _solve_continuum_m_stieltjes_cached(
    a: float,
    omega: float,
    eval_k1_log: Callable[[np.ndarray], np.ndarray],
    M_eta: int = 48,
    M_mid: int = 18,
) -> float:
    """
    Vectorized power-coordinate `eta = (delta/L)^omega` Stieltjes solver for `m_omega(a)`
    on `1 < a < sqrt(2)` using a precomputed `K_omega^{<1>}` interpolator, eliminating the
    `O(M^{-2*omega})` fixed-Legendre boundary-layer bias as `omega -> 0+`.
    """
    if a <= 1.0:
        return 1.0
    if a >= math.sqrt(2.0):
        raise ValueError("Continuum Stieltjes solver requires a < sqrt(2).")

    L = math.log(a)
    raw_etas = sorted(
        list(np.linspace(0.0, 1.0, M_eta + 1))
        + [float(((L - t_u) / L) ** omega) for t_u in np.linspace(0.0, L, M_mid + 1)]
    )
    etaR_list: List[float] = [0.0]
    for ev in raw_etas:
        if 1e-12 < ev < 1.0 - 1e-12 and ev - etaR_list[-1] >= 1e-12:
            etaR_list.append(float(ev))
    etaR_list.append(1.0)
    M_half = len(etaR_list) - 1
    N = 2 * M_half

    gx, gw = special.roots_legendre(8)
    u_01 = 0.5 * (1.0 + gx)
    w_01 = 0.5 * gw
    eta_arr = np.asarray(etaR_list, dtype=float)

    t_nodes = np.empty(N + 1, dtype=float)
    d_L = np.where(eta_arr > 0.0, L * np.power(eta_arr, 1.0 / omega), 0.0)
    t_nodes[: M_half + 1] = -L + d_L
    t_nodes[M_half:] = L - d_L[::-1]

    s_rhs = L + t_nodes[1:]
    rhs = eval_k1_log(np.log(np.maximum(s_rhs, 1e-300))) / math.sqrt(a)

    t_quad = np.empty((N, len(u_01)), dtype=float)
    for j in range(1, N + 1):
        if j <= M_half:
            eq = eta_arr[j - 1] + (eta_arr[j] - eta_arr[j - 1]) * u_01
            t_quad[j - 1] = -L + L * np.power(eq, 1.0 / omega)
        else:
            eq = eta_arr[N - j] + (eta_arr[N - j + 1] - eta_arr[N - j]) * u_01
            t_quad[j - 1] = L - L * np.power(eq, 1.0 / omega)

    s_mat = t_nodes[1:, None, None] + t_quad[None, :, :]
    pos_mask = s_mat > 0.0
    avg_k1 = np.zeros((N, N), dtype=float)
    if np.any(pos_mask):
        vals = np.zeros_like(s_mat)
        vals[pos_mask] = eval_k1_log(np.log(np.maximum(s_mat[pos_mask], 1e-300)))
        avg_k1 = np.einsum("ijq,q->ij", vals, w_01)

    A_mat = np.eye(N, dtype=float) + avg_k1
    A_mat[:, :-1] -= avg_k1[:, 1:]
    F_sol = np.linalg.solve(A_mat, rhs)
    a_t0 = 1.0 - math.sqrt(a) * float(F_sol[-1])
    return float(1.0 / a_t0)


def verify_coupled_sum_rule_to_lagarias(
    a_horizons: Sequence[float] = (1.15, 1.30, 1.50, 1.75, 2.00),
    c_schedule: float = 0.08,
    alpha_schedule: float = 1.0,
    n_basis: int = 56,
    quad_s: int = 220,
    dps: int = 34,
) -> Dict[str, Any]:
    """
    Evaluate `(1 / omega(a)) * int_0^{ln a} m_{omega(a)}(e^u)^{-2} du` along the coupled
    logarithmic schedule `omega(a) = c / (ln a)^alpha`, using:
      - the continuum Stieltjes solver on `(1, min(a, 1.40))` (resolving the `a -> 1+`
        boundary layer without `O(M^{-2*omega})` bias), and
      - the exact trace-free streaming Galerkin identity `m_omega(a) = 1 / A_tilde_a(0)`
        via `_eval_Ba_deriv0_and_m_streaming` on `[1.40, a]`,
    demonstrating convergence to `B_Lag'(0) / A_Lag(0) = xi''(1/2) / xi(1/2) ~ 0.046209986`.
    """
    a_sorted = sorted([float(a) for a in a_horizons])
    if any(a <= 1.0 for a in a_sorted):
        raise ValueError("All horizon radii a must exceed 1.0.")
    if c_schedule <= 0.0 or alpha_schedule <= 0.0:
        raise ValueError("Schedule parameters c_schedule and alpha_schedule must be positive.")

    with mp.workdps(max(dps, 36)):
        xi0 = mp.re(xi_mp(mp.mpf("0.5")))
        xi2 = mp.re(mp.diff(xi_mp, mp.mpf("0.5"), 2))
        lagarias_target = float(xi2 / xi0)

    gl8_x, gl8_w = special.roots_legendre(8)
    u01 = 0.5 * (1.0 + gl8_x)
    w01 = 0.5 * gl8_w

    rows: List[Dict[str, float]] = []
    max_ode_err = 0.0
    for a_target in a_sorted:
        omega = c_schedule * (math.log(a_target) ** (-alpha_schedule))
        a_split = min(a_target, 1.40)
        u_split = math.log(a_split)
        u_target = math.log(a_target)

        eval_k1 = _make_k1_log_evaluator(omega=omega, L_max=u_split, dps=dps)
        u_edges = [0.0] + list(np.geomspace(1e-7, u_split, 8))
        u_edges[-1] = u_split

        cum_int = 0.0
        for ul, ur in zip(u_edges[:-1], u_edges[1:]):
            du = ur - ul
            if du <= 1e-14:
                continue
            if ul == 0.0:
                pts = du * (u01 ** 3)
                wts = du * 3.0 * (u01 ** 2) * w01
            else:
                pts = ul + du * u01
                wts = du * w01
            for uq, wq in zip(pts, wts):
                m_q = _solve_continuum_m_stieltjes_cached(
                    a=math.exp(float(uq)), omega=omega, eval_k1_log=eval_k1
                )
                cum_int += float(wq) / (m_q * m_q)

        if a_target > a_split + 1e-12:
            cusp_as = [
                math.sqrt(float(n))
                for n in range(1, int(a_target * a_target) + 1)
                if a_split < math.sqrt(float(n)) < a_target
            ]
            u_tail = [u_split] + [math.log(av) for av in cusp_as] + [u_target]
            for ul, ur in zip(u_tail[:-1], u_tail[1:]):
                du = ur - ul
                if du <= 1e-14:
                    continue
                for uq, wq in zip(ul + du * u01, du * w01):
                    info = _eval_Ba_deriv0_and_m_streaming(
                        a=math.exp(float(uq)),
                        omega=omega,
                        n_basis=n_basis,
                        quad_s=quad_s,
                        dps=dps,
                    )
                    cum_int += float(wq) * info["m_inv_sq"]

        end_info = _eval_Ba_deriv0_and_m_streaming(
            a=a_target, omega=omega, n_basis=n_basis, quad_s=quad_s, dps=dps
        )
        scaled_int = cum_int / omega
        bw_over_w = end_info["Bw_deriv0_ratio"] / omega
        ba_over_w = end_info["Ba_deriv0_ratio"] / omega
        ode_err = abs(scaled_int - (bw_over_w - ba_over_w))
        max_ode_err = max(max_ode_err, ode_err)

        rows.append(
            {
                "a": a_target,
                "omega": omega,
                "m_omega_end": float(end_info["m_omega"]),
                "sum_rule_integral": float(cum_int),
                "scaled_sum_rule": float(scaled_int),
                "lagarias_target": lagarias_target,
                "abs_err_to_lagarias": float(abs(scaled_int - lagarias_target)),
                "Bw_deriv0_over_Aw0_w": float(bw_over_w),
                "Ba_deriv0_over_Aw0_w": float(ba_over_w),
                "ode_balance_err": float(ode_err),
                "op_norm": float(end_info["op_norm"]),
            }
        )

    errs = [r["abs_err_to_lagarias"] for r in rows]
    is_monotone_err = all(curr < prev for prev, curr in zip(errs[:-1], errs[1:]))

    return {
        "a_horizons": a_sorted,
        "c_schedule": float(c_schedule),
        "alpha_schedule": float(alpha_schedule),
        "lagarias_target": lagarias_target,
        "rows": rows,
        "max_ode_balance_err": max_ode_err,
        "initial_err_to_lagarias": errs[0],
        "final_err_to_lagarias": errs[-1],
        "is_monotone_convergence": is_monotone_err,
        "vmhwm_mib": get_process_vmhwm_mib(),
    }


if __name__ == "__main__":
    import time

    t0 = time.time()
    print("=== Problem 5: Non-Commuting Double Limit & Coupled Diagonal Closure ===")

    res1 = verify_uncoupled_plancherel_blowup()
    print(
        f"\n[1] Uncoupled L^2(R) Plancherel blowup (xi''(1/2)/xi(1/2) = "
        f"{res1['xi_second_deriv_over_xi_half']:.9f}, slope = {res1['empirical_inv_omega_slope']:.4f}):"
    )
    for r in res1["rows"]:
        print(
            f"  omega={r['omega']:.2f}: I/(4w^2)={r['renorm_I_over_4w2']:.6f}, "
            f"pred={r['residue_prediction']:.6f}, ratio={r['pred_ratio']:.4f}, "
            f"spike_g1={r['local_spike_gamma1_renorm']:.5f} >= arctan_lb({r['arctan_lower_bound']:.5f})"
        )

    res2 = verify_coupled_sato_strip_closure()
    print("\n[2] Coupled off-axis Sato strip closure (omega(a) = 0.30 / ln(a)):")
    for y_key, block in res2["by_y0"].items():
        print(
            f"  y0 = +/-{y_key}: monotone_max={block['is_monotone_max']}, "
            f"monotone_rms={block['is_monotone_rms']}, "
            f"max_err {block['initial_max_err']:.4f} -> {block['final_max_err']:.4f}"
        )
        for r in block["rows"]:
            print(
                f"    a={r['a']:5.1f} w={r['omega']:.4f}: max_up={r['max_upper_err']:.5e}, "
                f"max_dn={r['max_lower_err']:.5e}, rms={r['rms_upper_err']:.5e}, "
                f"jump={r['max_sato_jump_err']:.5e}"
            )

    res3 = verify_coupled_sum_rule_to_lagarias()
    print(
        f"\n[3] Coupled sum rule closure (target xi''(1/2)/xi(1/2) = "
        f"{res3['lagarias_target']:.9f}, max_ode_err={res3['max_ode_balance_err']:.3e}):"
    )
    for r in res3["rows"]:
        print(
            f"  a={r['a']:.2f} w={r['omega']:.4f}: (1/w)int={r['scaled_sum_rule']:.9f}, "
            f"err={r['abs_err_to_lagarias']:.3e}, Ba'/w={r['Ba_deriv0_over_Aw0_w']:.3e}"
        )

    print(f"\nElapsed: {time.time() - t0:.2f}s, Peak VmHWM: {get_process_vmhwm_mib():.1f} MiB")
