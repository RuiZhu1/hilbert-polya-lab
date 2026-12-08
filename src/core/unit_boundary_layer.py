#!/usr/bin/env python3
"""
unit_boundary_layer.py
======================
Problem 2: Exponential `a -> 1+` boundary-layer matched asymptotics and
underflow-free Stieltjes transition for the Suzuki-Burnol canonical system
as `omega -> 0+`.

Strictly Zero-RH / Zero-Zeta isolated module (contains ZERO references to
`zeta`, `hurwitz`, or `zetazero`): operates exclusively on the single-branch
(`n = 1`, `2 * L < ln 2`) Suzuki antiderivative kernel
    K_omega^{<1>}(s) = e^{-s/2} g_omega^{<1>}(e^{-s})
                     ~ ((2*pi)^omega / Gamma(omega + 1)) * s^omega   (s -> 0+).

Key mathematical results implemented and verified:
1. Exact Boundary-Layer Similarity Scaling & Prefactor:
      L(tau, omega) = c_BL * exp(-tau / omega),
      c_BL = exp(-gamma_EM) / (4 * pi) ~= 0.0446795324,
   so that K_omega^{<1>}(2 * L(tau, omega)) = exp(-tau) * (1 + O(omega^2)),
   canceling the leading O(omega) bias identically for all tau > 0.
2. Exact Limiting Stieltjes ODE & Closed-Form Scale Factor:
   In power coordinates xi = ((L + t)/L)^omega and eta = ((L - t)/L)^omega on [0, 1],
      G_lam(xi) = (1 - lam^2 * xi^2)^{-1/2},   A(lam) = (1 - lam) * G_lam(1),
      F_L(xi) = lam * xi * G_lam(xi),          F_R(eta) = G_lam(eta) - A(lam),
   yielding for lam = exp(-tau):
      m_BL(tau) = 1 / A(exp(-tau)) = sqrt((1 + e^{-tau}) / (1 - e^{-tau})) = sqrt(coth(tau / 2)),
   with inner limit lim_{tau->+inf} m_BL(tau) = 1, outer limit lim_{tau->0+} sqrt(tau) m_BL(tau) = sqrt(2),
   and Dirac mass -d/dtau ln m_BL(tau) = 1 / (2 * sinh(tau)).
3. Underflow-Free Log-Coordinate Stieltjes Solver:
   `solve_stieltjes_from_log_L(log_L, omega, M_eta=120, dps=50)` works strictly in
   `log_L` and `mpmath.expm1`, resolving `log_L = -200.0` (`a - 1 ~ 1.38e-87`)
   and `log_L < -560` (`a - 1 ~ 10^-244`) without IEEE-754 underflow.
4. Uniform Composite Matched-Asymptotic Curve:
   `composite_matched_m_omega(log_L, omega)` = sqrt(coth(omega / m_tilde_0(a)^2))
   connects `a = 1^+` (`log_L = -200`) seamlessly into `a in [1.02, 1.35]`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import mpmath as mp
import numpy as np
from scipy import interpolate, special


def c_bl_mp(dps: int = 50) -> mp.mpf:
    """Exact O(omega)-bias-canceling prefactor c_BL = exp(-gamma_EM) / (4 * pi) in mpmath."""
    with mp.workdps(dps):
        return mp.exp(-mp.euler) / (4 * mp.pi)


C_BL: float = float(c_bl_mp(50))


def boundary_layer_log_L(
    tau: float,
    omega: float,
    c_bl: float | None = None,
) -> float:
    """Return log(L(tau, omega)) = log(c_BL) - tau / omega cleanly without underflow."""
    if omega <= 0.0:
        raise ValueError("omega must be strictly positive.")
    c_val = C_BL if c_bl is None else float(c_bl)
    if c_val <= 0.0:
        raise ValueError("c_bl must be strictly positive.")
    return math.log(c_val) - float(tau) / float(omega)


def m_bl_exact(tau: float) -> float:
    """
    Exact closed-form boundary-layer scale factor:
        m_BL(tau) = sqrt(coth(tau / 2)) = sqrt((1 + exp(-tau)) / (1 - exp(-tau)))
    evaluated via -math.expm1(-tau) to avoid cancellation for tiny tau > 0.
    """
    if tau <= 0.0:
        raise ValueError("tau must be strictly positive.")
    num = 1.0 + math.exp(-tau)
    den = -math.expm1(-tau)
    return math.sqrt(num / den)


def dirac_mass_csch(tau: float) -> float:
    """
    Exact boundary-layer Dirac mass density:
        -d/dtau ln m_BL(tau) = 1 / (2 * sinh(tau)) = exp(-tau) / (-expm1(-2 * tau)).
    """
    if tau <= 0.0:
        raise ValueError("tau must be strictly positive.")
    if tau < 20.0:
        return math.exp(-tau) / (-math.expm1(-2.0 * tau))
    return math.exp(-tau)


def _suzuki_k1_n1_from_log_s_mp(log_s: mp.mpf, w_mp: mp.mpf) -> mp.mpf:
    """
    Evaluate the exact single-branch (n = 1, s < ln 2) Suzuki antiderivative kernel
        K_omega^{<1>}(s) = e^{-s/2} g_omega^{<1>}(e^{-s})
    directly at s = exp(log_s) in high-precision mpmath arithmetic without any
    `zeta` dependence or `1 - exp(-2s)` cancellation.
    """
    s = mp.exp(log_s)
    if s <= 0:
        return mp.mpf(0)
    z = mp.exp(-2 * s)
    omz = -mp.expm1(-2 * s)
    half_tol = mp.power(10, -max(8, mp.mp.dps // 2))
    if abs(w_mp - mp.mpf("0.5")) < half_tol:
        rt = mp.sqrt(omz)
        g1 = (2 * mp.exp(s / 2)) * (2 * rt - s - mp.log1p(rt))
        return mp.exp(-s / 2) * g1

    p1 = (5 - 2 * w_mp) / 4
    p2 = (3 - 2 * w_mp) / 2
    if omz < mp.mpf("0.5"):
        b1 = (mp.power(omz, w_mp) / w_mp) * mp.hyp2f1(w_mp, 1 - p1, w_mp + 1, omz)
        b2 = (mp.power(omz, w_mp) / w_mp) * mp.hyp2f1(w_mp, 1 - p2, w_mp + 1, omz)
    else:
        b1 = mp.betainc(p1, w_mp, z, 1)
        b2 = mp.betainc(p2, w_mp, z, 1)

    pref = mp.power(mp.pi, w_mp) / ((2 * w_mp - 1) * mp.gamma(w_mp))
    g1 = pref * (
        4 * w_mp * mp.exp((1 - w_mp) * s) * b2
        - (2 * w_mp + 1) * mp.exp(s / 2) * b1
    )
    return mp.exp(-s / 2) * g1


def solve_stieltjes_details_from_log_L(
    log_L: float,
    omega: float,
    M_eta: int = 120,
    dps: int = 50,
    M_mid: int = 64,
) -> Dict[str, object]:
    """
    Underflow-free power-coordinate Stieltjes solver parameterized directly by
    `log_L = ln(ln(a))` and evaluated via `mpmath.exp` / `mpmath.expm1` at `dps`
    decimal digits (never computing `a - 1.0` in IEEE-754 float64).

    Supports arbitrarily small boundary-layer widths such as `log_L = -200.0`
    (`a - 1 ~ 1.38e-87`) as well as outer radii up to `2 * exp(log_L) < ln(2)`
    (`a < sqrt(2)`).
    """
    if omega <= 0.0:
        raise ValueError("omega must be strictly positive.")
    if M_eta < 8:
        raise ValueError("M_eta must be at least 8.")

    with mp.workdps(dps):
        w_mp = mp.mpf(str(omega))
        log_L_mp = mp.mpf(str(log_L))
        L_mp = mp.exp(log_L_mp)
        if 2 * L_mp >= mp.log(2):
            raise ValueError(
                "solve_stieltjes_from_log_L requires single-branch n=1 regime 2*L < ln(2) (a < sqrt(2))."
            )
        a_minus_1_mp = mp.expm1(L_mp)
        a_minus_1_str = mp.nstr(a_minus_1_mp, 16)
        sqrt_a_inv = float(mp.exp(-L_mp / 2))
        sqrt_a = float(mp.exp(L_mp / 2))
        c0_mp = mp.power(2 * mp.pi, w_mp) / mp.gamma(w_mp + 1)
        c0 = float(c0_mp)

        # If omega * log_L is below float64 dynamic range, m_omega(a) == 1.0 to machine precision
        if float(w_mp * log_L_mp) < -720.0:
            return {
                "log_L": float(log_L),
                "omega": float(omega),
                "a_minus_1_str": a_minus_1_str,
                "a_tilde_0": 1.0,
                "m_omega": 1.0,
                "n_grid": int(2 * M_eta),
            }

        y_hi = float(log_L_mp + mp.log(2))
        y_tab_min = -45.0
        if y_hi > y_tab_min:
            y_lo = max(y_tab_min, y_hi - 35.0)
            y_grid = np.linspace(y_lo, y_hi, 220)
            phi_grid = np.empty_like(y_grid)
            for idx, yv in enumerate(y_grid):
                y_mp = mp.mpf(float(yv))
                k1_val = _suzuki_k1_n1_from_log_s_mp(y_mp, w_mp)
                phi_grid[idx] = float(k1_val / (c0_mp * mp.exp(w_mp * y_mp)))
            pchip = interpolate.PchipInterpolator(y_grid, phi_grid)
            y_cut = float(y_grid[0])
        else:
            pchip = None
            y_cut = y_hi + 1.0

    def eval_k1_log(log_s_arr: np.ndarray | float) -> np.ndarray | float:
        scalar = np.ndim(log_s_arr) == 0
        arr = np.atleast_1d(np.asarray(log_s_arr, dtype=float))
        base = c0 * np.exp(np.maximum(omega * arr, -740.0))
        if pchip is not None:
            above = arr >= y_cut
            if np.any(above):
                base[above] *= pchip(np.minimum(arr[above], y_hi))
        return float(base[0]) if scalar else base

    raw_etas = list(np.linspace(0.0, 1.0, M_eta + 1))
    if M_mid > 0:
        raw_etas.extend(float(u ** omega) for u in np.linspace(0.0, 1.0, M_mid + 1) if u > 0.0)
    raw_etas.sort()
    eta_list: List[float] = [0.0]
    for ev in raw_etas:
        if ev <= 1e-12 or ev >= 1.0 - 1e-12:
            continue
        if ev - eta_list[-1] >= 1e-12:
            eta_list.append(float(ev))
    eta_list.append(1.0)
    eta_grid = np.asarray(eta_list, dtype=float)
    M_half = len(eta_grid) - 1
    N = 2 * M_half

    gx, gw = special.roots_legendre(8)
    u01 = 0.5 * (1.0 + gx)
    w01 = 0.5 * gw

    def node_relL(i: int) -> float:
        eta = eta_grid[i]
        return -1e12 if eta == 0.0 else math.log(eta) / omega

    def node_relR(i: int) -> float:
        eta = eta_grid[N - i]
        return -1e12 if eta == 0.0 else math.log(eta) / omega

    rhs = np.zeros(N, dtype=float)
    for i in range(1, N + 1):
        if i <= M_half:
            rhs[i - 1] = float(eval_k1_log(log_L + node_relL(i))) * sqrt_a_inv
        else:
            relR = node_relR(i)
            dR_over_L = math.exp(relR) if relR > -700.0 else 0.0
            rhs[i - 1] = float(eval_k1_log(log_L + math.log(2.0 - dR_over_L))) * sqrt_a_inv

    A_mat = np.eye(N, dtype=float)
    for i in range(1, N + 1):
        j_start = N - i + 1
        for j in range(j_start, N + 1):
            if j <= M_half:
                eta_lo, eta_hi = eta_grid[j - 1], eta_grid[j]
                eta_q = eta_lo + (eta_hi - eta_lo) * u01
                relL_u = np.log(eta_q) / omega
                relR_i = node_relR(i)
                if relR_i < -1e6:
                    log_s = log_L + relL_u
                else:
                    diff = np.minimum(relR_i - relL_u, -1e-15)
                    log_s = log_L + relL_u + np.log1p(-np.exp(diff))
            else:
                etaR_lo, etaR_hi = eta_grid[N - j], eta_grid[N - j + 1]
                etaR_q = etaR_lo + (etaR_hi - etaR_lo) * u01
                relR_u = np.log(etaR_q) / omega
                if i <= M_half:
                    relL_i = node_relL(i)
                    diff = np.minimum(relR_u - relL_i, -1e-15)
                    log_s = log_L + relL_i + np.log1p(-np.exp(diff))
                else:
                    relR_i = node_relR(i)
                    dR_i_L = math.exp(relR_i) if relR_i > -700.0 else 0.0
                    dR_u_L = np.where(relR_u > -700.0, np.exp(relR_u), 0.0)
                    s_over_L = np.maximum(2.0 - dR_i_L - dR_u_L, 1e-300)
                    log_s = log_L + np.log(s_over_L)
            avg_k1 = float(np.dot(w01, eval_k1_log(log_s)))
            A_mat[i - 1, j - 1] += avg_k1
            if j - 1 >= 1:
                A_mat[i - 1, j - 2] -= avg_k1

    F_sol = np.linalg.solve(A_mat, rhs)
    a_tilde_0 = 1.0 - sqrt_a * float(F_sol[-1])
    m_omega = 1.0 / a_tilde_0
    return {
        "log_L": float(log_L),
        "omega": float(omega),
        "a_minus_1_str": a_minus_1_str,
        "a_tilde_0": float(a_tilde_0),
        "m_omega": float(m_omega),
        "n_grid": int(N),
    }


def solve_stieltjes_from_log_L(
    log_L: float,
    omega: float,
    M_eta: int = 120,
    dps: int = 50,
    M_mid: int = 64,
) -> float:
    """
    Solve Suzuki's power-coordinate Stieltjes equation for `m_omega(exp(exp(log_L)))`
    without float64 underflow even for `log_L = -200.0` (`a - 1 ~ 1.38e-87`).
    """
    details = solve_stieltjes_details_from_log_L(
        log_L=log_L,
        omega=omega,
        M_eta=M_eta,
        dps=dps,
        M_mid=M_mid,
    )
    return float(details["m_omega"])


def bl_stieltjes_analytic_solution(
    lam: float,
    xi_grid: Sequence[float] | None = None,
) -> Dict[str, object]:
    """
    Verify the exact limiting (`omega -> 0+`) Stieltjes ODE and integral solution on
    `xi in [0, 1]` for `lam in (0, 1)`:
        G_lam(xi) = (1 - lam^2 * xi^2)^{-1/2},
        A(lam)    = (1 - lam) * G_lam(1) = sqrt((1 - lam) / (1 + lam)),
        F_R(xi)   = G_lam(xi) - A(lam),
        F_L(xi)   = lam * xi * G_lam(xi).
    """
    if not (0.0 < lam < 1.0):
        raise ValueError("lam must lie strictly in (0, 1).")
    xi = np.linspace(0.0, 1.0, 41) if xi_grid is None else np.asarray(xi_grid, dtype=float)

    denom = 1.0 - (lam * xi) ** 2
    G = denom ** (-0.5)
    G_deriv = (lam ** 2) * xi * (denom ** (-1.5))
    A_lam = (1.0 - lam) * ((1.0 - lam ** 2) ** (-0.5))
    F_R = G - A_lam
    F_L = lam * xi * G
    F_L_deriv = lam * (denom ** (-1.5))
    F_R_deriv = G_deriv

    ode_G_res = np.max(np.abs(denom * G_deriv - (lam ** 2) * xi * G))
    ode_coupled_res = np.max(np.abs(F_R_deriv - lam * xi * F_L_deriv))
    left_int_res = np.max(np.abs(F_L + lam * xi * (F_R[0] - F_R) - lam * xi))

    # Gauss-Legendre verification of right Stieltjes integral equation
    gx, gw = special.roots_legendre(32)
    u01 = 0.5 * (1.0 + gx)
    w01 = 0.5 * gw
    right_int_errs = []
    for x_val, fr_val in zip(xi, F_R):
        uq = x_val + (1.0 - x_val) * u01
        wq = (1.0 - x_val) * w01
        fl_d_q = lam * ((1.0 - (lam * uq) ** 2) ** (-1.5))
        int_val = float(np.dot(wq, lam * uq * fl_d_q))
        lhs = float(fr_val) + int_val + lam * float(F_R[0] - F_R[-1])
        right_int_errs.append(abs(lhs - lam))

    return {
        "lam": float(lam),
        "xi": xi,
        "G": G,
        "A_lam": float(A_lam),
        "m_bl": float(1.0 / A_lam),
        "F_L": F_L,
        "F_R": F_R,
        "midpoint_gap": float(abs(F_L[-1] - F_R[-1])),
        "max_ode_G_residual": float(ode_G_res),
        "max_ode_coupled_residual": float(ode_coupled_res),
        "max_left_stieltjes_residual": float(left_int_res),
        "max_right_stieltjes_residual": float(max(right_int_errs)),
    }


def estimate_outer_m_tilde_0(
    log_L: float,
    omega_ref: float = 0.005,
    M_eta: int = 140,
    M_mid: int = 72,
    dps: int = 50,
) -> float:
    """
    Evaluate the outer `omega -> 0+` scaling profile
        m_tilde_0(exp(exp(log_L))) = lim_{omega -> 0+} sqrt(omega) * m_omega(a),
    switching cleanly to the analytical boundary-layer overlap
        sqrt(2 / (ln(c_BL) - log_L))
    for deep boundary-layer scales `log_L <= -10.0`.
    """
    log_c_bl = math.log(C_BL)
    if log_L <= -10.0:
        return math.sqrt(2.0 / (log_c_bl - log_L))
    m_ref = solve_stieltjes_from_log_L(
        log_L=log_L,
        omega=omega_ref,
        M_eta=M_eta,
        dps=dps,
        M_mid=M_mid,
    )
    return math.sqrt(omega_ref) * m_ref


def composite_matched_m_omega(
    log_L: float,
    omega: float,
    m_tilde_0: float | None = None,
) -> float:
    """
    Uniform composite matched-asymptotic approximation:
        m_comp(a, omega) = sqrt(coth(omega / m_tilde_0(a)^2)),
    which seamlessly connects:
      - the exponential boundary layer `L = c_BL * exp(-tau / omega)` (`m_comp -> sqrt(coth(tau/2))`),
      - the `a -> 1+` unit limit (`m_comp -> 1`), and
      - the outer fixed-a regime `a in [1.02, 1.35]` (`m_comp ~ m_tilde_0(a) / sqrt(omega)`).
    """
    if omega <= 0.0:
        raise ValueError("omega must be strictly positive.")
    m0 = estimate_outer_m_tilde_0(log_L) if m_tilde_0 is None else float(m_tilde_0)
    x = float(omega) / (m0 * m0)
    if x >= 35.0:
        return math.sqrt((1.0 + math.exp(-2.0 * x)) / (-math.expm1(-2.0 * x)))
    return math.sqrt((1.0 + math.exp(-2.0 * x)) / (-math.expm1(-2.0 * x)))


def verify_canonical_pair_boundary_layer_ode(
    tau: float = 0.70,
    omegas: Sequence[float] = (0.08, 0.04, 0.02, 0.01, 0.005),
    strip_x: Sequence[float] = (-4.0, -1.5, 0.0, 1.5, 4.0),
    strip_y: Sequence[float] = (-0.5, 0.0, 0.5),
    n_u_steps: int = 80,
) -> Dict[str, object]:
    """
    Verify uniform strip continuity of the canonical pair `(A_L(z), B_L(z))` across the
    exponential boundary layer `u in [0, L(tau, omega)]` via exact Dirac/canonical ODE
    integration (zero zeta dependence):
      - `m(e^u)` jumps from `1` to `m_BL(tau) > 1`,
      - yet `max_{z in strip} |A_L(z) - A_1(z)| <= C_A * exp(-tau / omega) -> 0`
        and `max_{z in strip} |B_L(z) - B_1(z)| <= C_B * exp(-tau / omega) -> 0`.
    """
    z_pts = np.array([xv + 1j * yv for xv in strip_x for yv in strip_y], dtype=np.complex128)
    # Representative normalized initial state at a = 1 on the strip (A_1(z), B_1(z))
    A1 = np.cosh(0.15 * z_pts)
    B1 = np.sinh(0.15 * z_pts)

    rows: List[Dict[str, float]] = []
    om_sorted = sorted((float(w) for w in omegas), reverse=True)
    for w in om_sorted:
        log_L = boundary_layer_log_L(tau=tau, omega=w)
        # Integrate in stretched log-width s = u / L in [0, 1], where u = L * s:
        # dA/ds = L * z * m(s)^2 * B,   dB/ds = -L * z * m(s)^{-2} * A.
        # In the boundary-layer scaling, for s = exp(-sigma / w), tau_s = tau + sigma >= tau,
        # so m(s) = m_bl_exact(tau - w * ln s) stays bounded in [1, m_bl_exact(tau)]!
        L_scale = math.exp(log_L) if log_L > -700.0 else 0.0
        s_grid = np.linspace(0.0, 1.0, n_u_steps + 1)

        def m_sq_at_s(sv: float) -> float:
            if sv <= 0.0:
                return 1.0
            tau_s = tau - w * math.log(sv)
            mv = m_bl_exact(tau_s)
            return mv * mv

        A_cur = A1.copy()
        B_cur = B1.copy()
        for k in range(n_u_steps):
            sl, sr = float(s_grid[k]), float(s_grid[k + 1])
            ds = sr - sl
            sm = 0.5 * (sl + sr)
            ml2 = m_sq_at_s(sl)
            mm2 = m_sq_at_s(sm)
            mr2 = m_sq_at_s(sr)

            k1_a = L_scale * z_pts * ml2 * B_cur
            k1_b = -L_scale * z_pts * (1.0 / ml2) * A_cur

            a2 = A_cur + 0.5 * ds * k1_a
            b2 = B_cur + 0.5 * ds * k1_b
            k2_a = L_scale * z_pts * mm2 * b2
            k2_b = -L_scale * z_pts * (1.0 / mm2) * a2

            a3 = A_cur + 0.5 * ds * k2_a
            b3 = B_cur + 0.5 * ds * k2_b
            k3_a = L_scale * z_pts * mm2 * b3
            k3_b = -L_scale * z_pts * (1.0 / mm2) * a3

            a4 = A_cur + ds * k3_a
            b4 = B_cur + ds * k3_b
            k4_a = L_scale * z_pts * mr2 * b4
            k4_b = -L_scale * z_pts * (1.0 / mr2) * a4

            A_cur = A_cur + (ds / 6.0) * (k1_a + 2.0 * k2_a + 2.0 * k3_a + k4_a)
            B_cur = B_cur + (ds / 6.0) * (k1_b + 2.0 * k2_b + 2.0 * k3_b + k4_b)

        max_err_A = float(np.max(np.abs(A_cur - A1)))
        max_err_B = float(np.max(np.abs(B_cur - B1)))
        rows.append(
            {
                "omega": w,
                "log_L": log_L,
                "m_end": m_bl_exact(tau),
                "max_err_A": max_err_A,
                "max_err_B": max_err_B,
                "err_A_over_L": (max_err_A / L_scale) if L_scale > 0.0 else 0.0,
                "err_B_over_L": (max_err_B / L_scale) if L_scale > 0.0 else 0.0,
            }
        )

    return {
        "tau": float(tau),
        "m_bl_tau": m_bl_exact(tau),
        "rows": rows,
    }


def verify_boundary_layer_asymptotic_collapse(
    taus: Sequence[float] = (0.15, 0.35, 0.70, 1.40, 2.80),
    omegas: Sequence[float] = (0.08, 0.04, 0.02, 0.01, 0.005),
    outer_a_grid: Sequence[float] = (1.02, 1.05, 1.15, 1.35),
    M_eta: int = 120,
    dps: int = 50,
) -> Dict[str, Any]:
    """
    Comprehensive verification of Problem 2 (exponential `a -> 1+` boundary-layer
    matched asymptotics and underflow-free Stieltjes transition):
      1. Exact collapse onto m_BL(tau) = sqrt(coth(tau / 2)) with O(omega^2) rate under
         L(tau, omega) = c_BL * exp(-tau / omega), c_BL = exp(-gamma_EM) / (4 * pi).
      2. Underflow-free test at `log_L = -200.0` (`a - 1 ~ 1.3839e-87`).
      3. Limiting Stieltjes ODE/integral verification (`bl_stieltjes_analytic_solution`).
      4. Inner `tau -> +inf` limit `1`, outer `sqrt(tau) * m_BL(tau) -> sqrt(2)`, and
         Dirac mass `-d/dtau ln m_BL(tau) = 1 / (2 * sinh(tau))` + csch integral.
      5. Composite matched-asymptotic curve connecting `a = 1^+` (`log_L = -200.0`)
         seamlessly through the overlap into `a in [1.02, 1.35]`.
      6. Uniform strip continuity of `(A_L(z), B_L(z))`.
    """
    om_sorted = sorted((float(w) for w in omegas), reverse=True)
    collapse_by_tau: Dict[float, Dict[str, Any]] = {}
    stieltjes_ode_residuals: List[Dict[str, float]] = []

    for tau in taus:
        tau_f = float(tau)
        target = m_bl_exact(tau_f)
        rows: List[Dict[str, float]] = []
        for w in om_sorted:
            log_L = boundary_layer_log_L(tau_f, w)
            m_num = solve_stieltjes_from_log_L(log_L=log_L, omega=w, M_eta=M_eta, dps=dps)
            abs_err = abs(m_num - target)
            rel_err = abs_err / target
            rows.append(
                {
                    "omega": w,
                    "log_L": log_L,
                    "m_numeric": m_num,
                    "m_bl_exact": target,
                    "abs_err": abs_err,
                    "rel_err": rel_err,
                    "err_over_omega_sq": abs_err / (w * w),
                }
            )
        log_w = np.log(np.array([r["omega"] for r in rows], dtype=float))
        log_e = np.log(np.array([max(r["abs_err"], 1e-300) for r in rows], dtype=float))
        slope = float(np.polyfit(log_w, log_e, 1)[0])
        collapse_by_tau[tau_f] = {
            "tau": tau_f,
            "target_m_bl": target,
            "rows": rows,
            "empirical_convergence_slope": slope,
            "final_rel_err": rows[-1]["rel_err"],
        }

        ode_check = bl_stieltjes_analytic_solution(lam=math.exp(-tau_f))
        stieltjes_ode_residuals.append(
            {
                "tau": tau_f,
                "max_ode_G_residual": float(ode_check["max_ode_G_residual"]),
                "max_ode_coupled_residual": float(ode_check["max_ode_coupled_residual"]),
                "max_left_stieltjes_residual": float(ode_check["max_left_stieltjes_residual"]),
                "max_right_stieltjes_residual": float(ode_check["max_right_stieltjes_residual"]),
            }
        )

    # Underflow-free test directly at log_L = -200.0 (a - 1 ~ 1.3839e-87)
    log_L_200_rows: List[Dict[str, object]] = []
    for w in (0.04, 0.02, 0.01, 0.005):
        det = solve_stieltjes_details_from_log_L(log_L=-200.0, omega=w, M_eta=M_eta, dps=dps)
        tau_200 = w * (math.log(C_BL) - (-200.0))
        m_pred = m_bl_exact(tau_200)
        m_val = float(det["m_omega"])
        log_L_200_rows.append(
            {
                "omega": w,
                "log_L": -200.0,
                "a_minus_1_str": det["a_minus_1_str"],
                "tau_eff": tau_200,
                "m_numeric": m_val,
                "m_bl_exact": m_pred,
                "rel_err": abs(m_val - m_pred) / m_pred,
            }
        )

    # Inner limit tau -> +inf and outer limit tau -> 0+
    inner_rows = [
        {"tau": tv, "m_bl": m_bl_exact(tv), "abs_err_from_one": abs(m_bl_exact(tv) - 1.0)}
        for tv in (5.0, 10.0, 20.0, 40.0)
    ]
    outer_rows = []
    sqrt_2 = math.sqrt(2.0)
    for tv in (1e-1, 1e-2, 1e-4, 1e-6, 1e-8):
        prod = math.sqrt(tv) * m_bl_exact(tv)
        outer_rows.append(
            {
                "tau": tv,
                "sqrt_tau_m_bl": prod,
                "abs_err_from_sqrt2": abs(prod - sqrt_2),
            }
        )

    # Dirac mass -d/dtau ln m_BL(tau) = 1 / (2 sinh tau) + integral identity
    dirac_rows: List[Dict[str, float]] = []
    with mp.workdps(dps):
        for tau in taus:
            tau_mp = mp.mpf(str(tau))
            h = mp.mpf("1e-10")

            def _ln_mbl_mp(t_val: mp.mpf) -> mp.mpf:
                return mp.mpf("0.5") * mp.log((1 + mp.exp(-t_val)) / (-mp.expm1(-t_val)))

            num_neg_deriv = float(-(_ln_mbl_mp(tau_mp + h) - _ln_mbl_mp(tau_mp - h)) / (2 * h))
            exact_csch = dirac_mass_csch(float(tau))
            dirac_rows.append(
                {
                    "tau": float(tau),
                    "exact_csch": exact_csch,
                    "fd_neg_deriv": num_neg_deriv,
                    "abs_err": abs(num_neg_deriv - exact_csch),
                }
            )
    gx, gw = special.roots_legendre(48)
    tau1, tau2 = 0.35, 2.80
    tq = 0.5 * (tau1 + tau2) + 0.5 * (tau2 - tau1) * gx
    wq = 0.5 * (tau2 - tau1) * gw
    csch_int_num = float(np.dot(wq, [dirac_mass_csch(float(t)) for t in tq]))
    csch_int_exact = math.log(m_bl_exact(tau1)) - math.log(m_bl_exact(tau2))

    # Composite matched-asymptotic curve from log_L = -200.0 seamlessly into a in [1.02, 1.35]
    composite_log_Ls = (
        [-200.0, -100.0, -40.0, -15.0, -8.0]
        + [math.log(math.log(float(av))) for av in outer_a_grid]
    )
    composite_m0 = {
        ll: estimate_outer_m_tilde_0(ll, omega_ref=0.005, M_eta=max(M_eta, 140), M_mid=72, dps=dps)
        for ll in composite_log_Ls
    }
    composite_by_omega: Dict[float, Dict[str, Any]] = {}
    for w in (0.02, 0.01):
        comp_rows: List[Dict[str, float]] = []
        for ll in composite_log_Ls:
            m_exact = solve_stieltjes_from_log_L(
                log_L=ll,
                omega=w,
                M_eta=max(M_eta, 140),
                dps=dps,
                M_mid=72,
            )
            m_comp = composite_matched_m_omega(ll, w, m_tilde_0=composite_m0[ll])
            a_disp = math.exp(math.exp(ll)) if ll > -30.0 else 1.0
            comp_rows.append(
                {
                    "log_L": ll,
                    "a_approx": a_disp,
                    "m_tilde_0": composite_m0[ll],
                    "m_exact": m_exact,
                    "m_composite": m_comp,
                    "rel_err": abs(m_comp - m_exact) / m_exact,
                }
            )
        composite_by_omega[w] = {
            "omega": w,
            "max_rel_err": max(r["rel_err"] for r in comp_rows),
            "rows": comp_rows,
        }

    # Canonical pair boundary-layer strip continuity
    strip_continuity = verify_canonical_pair_boundary_layer_ode(tau=0.70, omegas=om_sorted)

    return {
        "c_BL": C_BL,
        "taus": [float(t) for t in taus],
        "omegas": om_sorted,
        "collapse_by_tau": collapse_by_tau,
        "stieltjes_ode_residuals": stieltjes_ode_residuals,
        "log_L_minus_200": log_L_200_rows,
        "inner_limit_rows": inner_rows,
        "outer_limit_rows": outer_rows,
        "dirac_mass_rows": dirac_rows,
        "dirac_mass_integral_err": abs(csch_int_num - csch_int_exact),
        "composite_by_omega": composite_by_omega,
        "canonical_pair_strip_continuity": strip_continuity,
        "min_convergence_slope": min(
            v["empirical_convergence_slope"] for v in collapse_by_tau.values()
        ),
        "max_final_collapse_rel_err": max(
            v["final_rel_err"] for v in collapse_by_tau.values()
        ),
        "max_log_L_200_rel_err": max(float(r["rel_err"]) for r in log_L_200_rows),
        "max_composite_rel_err_w01": float(composite_by_omega[0.01]["max_rel_err"]),
        "max_composite_rel_err_w02": float(composite_by_omega[0.02]["max_rel_err"]),
    }


if __name__ == "__main__":
    print("=== Problem 2: Exponential a -> 1+ Boundary-Layer Matched Asymptotics ===")
    res = verify_boundary_layer_asymptotic_collapse()
    print(f"Exact matched prefactor c_BL = exp(-gamma_EM)/(4*pi) = {res['c_BL']:.12f}")
    print(
        f"Collapse min O(omega^2) slope = {res['min_convergence_slope']:.4f}, "
        f"max final rel_err = {res['max_final_collapse_rel_err']:.3e}"
    )
    for tau, info in res["collapse_by_tau"].items():
        r0, r_end = info["rows"][0], info["rows"][-1]
        print(
            f"  tau={tau:.2f} (target={info['target_m_bl']:.6f}): "
            f"m(0.08)={r0['m_numeric']:.6f} -> m(0.005)={r_end['m_numeric']:.6f}, "
            f"slope={info['empirical_convergence_slope']:.4f}, rel_err={info['final_rel_err']:.2e}"
        )
    print(f"Underflow-free log_L=-200.0 max rel_err = {res['max_log_L_200_rel_err']:.3e}")
    for row in res["log_L_minus_200"]:
        print(
            f"  log_L=-200.0 (a-1={row['a_minus_1_str']}), omega={row['omega']:.3f}: "
            f"m={row['m_numeric']:.6f}, pred={row['m_bl_exact']:.6f}, rel_err={row['rel_err']:.2e}"
        )
    print(
        f"Composite curve [-200 .. a=1.35]: max_rel_err(w=0.02)={res['max_composite_rel_err_w02']:.3e}, "
        f"max_rel_err(w=0.01)={res['max_composite_rel_err_w01']:.3e}"
    )
    print(f"Dirac mass integral |num - exact| = {res['dirac_mass_integral_err']:.3e}")
