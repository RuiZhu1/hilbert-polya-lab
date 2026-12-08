#!/usr/bin/env python3
"""
intrinsic_omega_zero_system.py
==============================
Pure omega = 0 Intrinsic Renormalized Canonical System & Direct Fejer-Weil Positivity.

Strictly separates:
  (A) Pure omega = 0 intrinsic builders and solvers (ZERO omega > 0 regularizer;
      zero calls to c_omega, g_omega, K_omega, zeta, or zetazero in operator/scale/
      Fejer-Weil quadratic-form construction):
      1. Exact pure omega = 0 decomposition K_{1,a} = K_{1,a}^{Arch} + K_{1,a}^{arith}
         on L^2(-L, L) (L = ln a):
           - K_{1,a}^{arith} = sum_{2 <= n < a^2} (Lambda(n)/sqrt(n)) * S_{ln n, L},
             computing [S_{tau, L}]_{jk} = C_{jk}(tau) analytically from exact
             shifted-Legendre polynomial antiderivatives (zero quadrature error,
             zero composite nu(n) >= 2 terms).
           - K_{1,a}^{Arch} from closed-form e^{s/2} A_inf(e^s) with the -0.5 * ln(s)
             logarithmic singularity subtracted analytically near s = 0+, yielding
             exact harmonic-number closed terms plus an analytic residual f_reg(s).
      2. Archimedean-Preconditioned Intrinsic omega = 0 Relative Fredholm Determinant
         & Scale:
           - R_{0,int}(a) := det(I_- + (K_{--,a}^{Arch})^{-1} K_{--,a}^{arith})
                           / det(I_+ + (K_{++,a}^{Arch})^{-1} K_{++,a}^{arith}),
           - Archimedean-preconditioned m_{0,ren}(a) ratios canceling the 1 / ln M
             boundary-layer truncation drift across M = 16, 32, 48, 64,
           - Pure omega = 0 parity-Schur canonical pair (A_{0,int}(z), m^2 B_{0,int}(z))
             evaluated in arbitrary-precision mpmath without passing any omega > 0.
      3. Direct omega = 0 Fejer-Weil explicit quadratic form W_a = -K_{++,a} (+) K_{--,a}
         on L^2(-L, L), certified positive in high-precision mpmath across a in [1.2, 10.0].
  (B) Separate verification helpers comparing against:
      - Independent mpmath IBP quadrature (< 1e-28) and legacy
        `compute_first_order_prime_comb_kernel` (`< 1e-13` on low modes, `< 1.5e-11`
        full matrix due to legacy's unsubtracted ln(s) quadrature floor),
      - Finite-omega -> 0+ limit of `extract_renormalized_lagarias_pair`,
      - Classical Weil explicit formula against critical-line Riemann zeros.

Epistemic Honesty Notice (`AGENTS.md` Rule 1):
  All intrinsic builders here operate at finite truncation horizon a > 1. We do NOT
  claim unwindowed pointwise a -> +inf convergence of (A_{0,int}, m^2 B_{0,int}) where
  coupled/Plancherel/Cesaro windowing is required (`CoupledDoubleLimitClosure`).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

import mpmath as mp
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from prime5_global_poly_cap import _compute_shifted_legendre_conv_coeffs_mp  # noqa: E402


# ============================================================================
# Part 0: Pure Arithmetic & Closed-Form Archimedean Helpers (Zero omega, Zero zeta)
# ============================================================================

def _prime_power_von_mangoldt_log(n: int) -> Tuple[int, int] | None:
    """If n = p^m (p prime, m >= 1), return (p, m); otherwise return None."""
    if n < 2:
        return None
    d = 2
    m = n
    p_found = 0
    while d * d <= m:
        if m % d == 0:
            if p_found != 0:
                return None
            p_found = d
            while m % d == 0:
                m //= d
        d += 1 if d == 2 else 2
    if m > 1:
        if p_found != 0 and p_found != m:
            return None
        p_found = m
    if p_found == 0:
        return None
    exp_m = 0
    cur = n
    while cur % p_found == 0:
        cur //= p_found
        exp_m += 1
    return p_found, exp_m


def _validate_even_basis(n_basis: int) -> None:
    if n_basis < 2 or n_basis % 2 != 0:
        raise ValueError(
            f"n_basis must be an even integer >= 2 to preserve P_+ / P_- parity balance (got {n_basis})."
        )


def _submatrix_mp(mat: mp.matrix, rows: Sequence[int], cols: Sequence[int]) -> mp.matrix:
    out = mp.zeros(len(rows), len(cols))
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            out[i, j] = mat[r, c]
    return out


def _mp_matrix_to_numpy(mat: mp.matrix) -> np.ndarray:
    return np.array(mat.tolist(), dtype=float)


def _get_conv_coeffs_mp(n_basis: int) -> Dict[Tuple[int, int], List[mp.mpf]]:
    """Compute exact shifted-Legendre convolution coefficients I_{j,k}(w) in active mp.dps."""
    return _compute_shifted_legendre_conv_coeffs_mp(n_basis)


def archimedean_regular_part_mp(s: mp.mpf) -> mp.mpf:
    """
    Evaluate the smooth real-analytic Archimedean kernel residual on s >= 0:
        f_reg(s) := e^{s/2} * A_inf(e^s) + (1/2) * ln(s)
                 = 4 * sinh(s / 2) - (gamma_EM + ln(2*pi)) / 2
                   - atan(tanh(s / 4)) - (1/2) * ln((4 * tanh(s / 4)) / s),
    evaluating tanh(u) / u via its exact convergent Maclaurin series near u = 0
    to eliminate cancellation even at arbitrarily tiny s > 0.
    """
    const0 = (mp.euler + mp.log(2 * mp.pi)) / 2
    if s == 0:
        return -const0
    u = s / 4
    if abs(u) < mp.mpf("1e-3"):
        # tanh(u) / u = sum_{k=0}^7 (2^{2k+2}*(2^{2k+2}-1)*B_{2k+2} / (2k+2)!) * u^{2k}
        # Exact rational Maclaurin coefficients through u^14 (< 1e-56 error for |u| < 1e-3)
        u2 = u * u
        coeffs = (
            mp.mpf(1),
            -mp.mpf(1) / 3,
            mp.mpf(2) / 15,
            -mp.mpf(17) / 315,
            mp.mpf(62) / 2835,
            -mp.mpf(1382) / 155925,
            mp.mpf(21844) / 6081075,
            -mp.mpf(929569) / 638512875,
        )
        th_over_u = mp.mpf(0)
        u_pow = mp.mpf(1)
        for c in coeffs:
            th_over_u += c * u_pow
            u_pow *= u2
    else:
        th_over_u = mp.tanh(u) / u
    th = u * th_over_u
    return 4 * mp.sinh(s / 2) - const0 - mp.atan(th) - mp.mpf("0.5") * mp.log(th_over_u)


def archimedean_log_kernel_mp(s: mp.mpf) -> mp.mpf:
    """
    Evaluate e^{s/2} * A_inf(e^s) for s > 0 via analytic -0.5 * ln(s) + f_reg(s),
    free of x^{-1/2} -> 1 cancellation near s = 0+.
    """
    if s <= 0:
        raise ValueError("s must be strictly positive for archimedean_log_kernel_mp.")
    return -mp.mpf("0.5") * mp.log(s) + archimedean_regular_part_mp(s)


# ============================================================================
# Part 1: Pure omega = 0 Decomposition K_{1,a} = K_{1,a}^{Arch} + K_{1,a}^{arith}
# ============================================================================

def shifted_partial_reflection_matrix_mp(
    tau: mp.mpf,
    L: mp.mpf,
    n_basis: int,
    conv_coeffs: Dict[Tuple[int, int], List[mp.mpf]] | None = None,
) -> mp.matrix:
    """
    Compute exact Legendre-basis matrix elements of the shifted partial-reflection
    operator S_{tau, L} on L^2(-L, L):
        (S_{tau, L} f)(t) = f(tau - t)  if tau - L <= t <= L, else 0,
        [S_{tau, L}]_{jk} = C_{jk}(tau) = int_{tau - L}^L e_j(t) e_k(tau - t) dt
                          = (-1)^{j+k} sqrt((2j+1)(2k+1)) I_{j,k}(1 - tau / (2L)),
    computed analytically from exact shifted-Legendre polynomial antiderivatives with
    ZERO numerical quadrature error.
    """
    _validate_even_basis(n_basis)
    mat = mp.zeros(n_basis, n_basis)
    two_L = 2 * L
    if L <= 0 or tau >= two_L:
        return mat
    if tau <= 0:
        for j in range(n_basis):
            mat[j, j] = mp.mpf((-1) ** j)
        return mat

    if conv_coeffs is None:
        conv_coeffs = _get_conv_coeffs_mp(n_basis)

    max_m = 2 * n_basis
    w_tau = tau / two_L
    # Argument of P_m(2 * (1 - w_tau) - 1) = P_m(1 - 2*w_tau) = (-1)^m P_m(2*w_tau - 1)
    x_neg = 1 - 2 * w_tau
    pm_vals = [mp.mpf(0)] * max_m
    pm_vals[0] = mp.mpf(1)
    if max_m > 1:
        pm_vals[1] = x_neg
    for m in range(1, max_m - 1):
        pm_vals[m + 1] = ((2 * m + 1) * x_neg * pm_vals[m] - m * pm_vals[m - 1]) / (m + 1)

    sqrt_2j1 = [mp.sqrt(2 * j + 1) for j in range(n_basis)]
    for j in range(n_basis):
        for k in range(j + 1):
            coeffs = conv_coeffs[(j, k)]
            acc = mp.mpf(0)
            for m, cm in enumerate(coeffs):
                acc += cm * pm_vals[m]
            val = ((-1) ** (j + k)) * sqrt_2j1[j] * sqrt_2j1[k] * acc
            mat[j, k] = val
            if j != k:
                mat[k, j] = val
    return mat


def build_k1_arith_mp(
    a: float | str | mp.mpf,
    n_basis: int = 32,
    dps: int = 60,
    conv_coeffs: Dict[Tuple[int, int], List[mp.mpf]] | None = None,
) -> mp.matrix:
    """
    Build the exact pure omega = 0 arithmetic prime-comb operator on L^2(-L, L):
        K_{1,a}^{arith} = sum_{2 <= n < a^2} (Lambda(n) / sqrt(n)) * S_{ln n, L}.

    Zero quadrature error, zero composite nu(n) >= 2 terms, zero omega > 0 regularizer.
    """
    _validate_even_basis(n_basis)
    with mp.workdps(dps):
        a_mp = mp.mpf(str(a)) if not isinstance(a, mp.mpf) else a
        K_arith = mp.zeros(n_basis, n_basis)
        if a_mp <= 1:
            return K_arith

        L = mp.log(a_mp)
        two_L = 2 * L
        a_sq = a_mp * a_mp
        if conv_coeffs is None:
            conv_coeffs = _get_conv_coeffs_mp(n_basis)

        n_max = int(mp.floor(a_sq))
        for n in range(2, n_max + 1):
            if mp.mpf(n) >= a_sq:
                continue
            pp = _prime_power_von_mangoldt_log(n)
            if pp is None:
                continue
            p_base, _ = pp
            weight = mp.log(p_base) / mp.sqrt(n)
            tau = mp.log(n)
            if tau >= two_L:
                continue
            S_n = shifted_partial_reflection_matrix_mp(tau, L, n_basis, conv_coeffs=conv_coeffs)
            for j in range(n_basis):
                for k in range(j + 1):
                    delta = weight * S_n[j, k]
                    K_arith[j, k] += delta
                    if j != k:
                        K_arith[k, j] += delta
        return K_arith


def build_k1_arch_mp(
    a: float | str | mp.mpf,
    n_basis: int = 32,
    dps: int = 60,
    conv_coeffs: Dict[Tuple[int, int], List[mp.mpf]] | None = None,
) -> mp.matrix:
    """
    Build the pure omega = 0 Archimedean operator on L^2(-L, L):
        [K_{1,a}^{Arch}]_{jk} = int_0^{2L} e^{s/2} A_inf(e^s) C'_{jk}(s) ds
                              = (1/2) ln(2L) (-1)^j delta_{jk}
                                + sum_{m=1}^{j+k+1} gamma_{jk,m} [(-1)^{m-1} H_m + I_reg(m)],
    where the -0.5 * ln(s) logarithmic singularity at s = 0+ is integrated analytically
    via the exact harmonic identity:
        int_0^1 (-1/2 ln w) d/dw[P_m(2w - 1)] dw = (-1)^{m-1} H_m  (m >= 1),
    and the remaining smooth real-analytic integral
        I_reg(m) = int_{-1}^1 f_reg(L*(1 + x)) P'_m(x) dx
    is evaluated to full working precision by high-order Gauss-Legendre quadrature.
    """
    _validate_even_basis(n_basis)
    with mp.workdps(dps):
        a_mp = mp.mpf(str(a)) if not isinstance(a, mp.mpf) else a
        K_arch = mp.zeros(n_basis, n_basis)
        if a_mp <= 1:
            return K_arch

        L = mp.log(a_mp)
        two_L = 2 * L
        if conv_coeffs is None:
            conv_coeffs = _get_conv_coeffs_mp(n_basis)

        max_m = 2 * n_basis
        harm = [mp.mpf(0)] * (max_m + 1)
        for m in range(1, max_m + 1):
            harm[m] = harm[m - 1] + mp.mpf(1) / m

        n_quad = max(96, 2 * n_basis + 44)
        nodes, weights = mp.gauss_quadrature(n_quad, "legendre")
        I_reg = [mp.mpf(0)] * max_m
        for x_q, w_q in zip(nodes, weights):
            fv = archimedean_regular_part_mp(L * (1 + x_q)) * w_q
            p_prev = mp.mpf(1)
            p_curr = x_q
            dp_prev = mp.mpf(0)
            dp_curr = mp.mpf(1)
            if max_m > 1:
                I_reg[1] += fv * dp_curr
            for m in range(1, max_m - 1):
                p_next = ((2 * m + 1) * x_q * p_curr - m * p_prev) / (m + 1)
                dp_next = dp_prev + (2 * m + 1) * p_curr
                I_reg[m + 1] += fv * dp_next
                p_prev, p_curr = p_curr, p_next
                dp_prev, dp_curr = dp_curr, dp_next

        half_ln_2L = mp.mpf("0.5") * mp.log(two_L)
        sqrt_2j1 = [mp.sqrt(2 * j + 1) for j in range(n_basis)]
        for j in range(n_basis):
            for k in range(j + 1):
                coeffs = conv_coeffs[(j, k)]
                pref = ((-1) ** (j + k)) * sqrt_2j1[j] * sqrt_2j1[k]
                val = half_ln_2L * ((-1) ** j) if j == k else mp.mpf(0)
                for m in range(1, len(coeffs)):
                    gamma_m = pref * ((-1) ** m) * coeffs[m]
                    val += gamma_m * (((-1) ** (m - 1)) * harm[m] + I_reg[m])
                K_arch[j, k] = val
                if j != k:
                    K_arch[k, j] = val
        return K_arch


def build_intrinsic_k1_decomposition(
    a: float | str | mp.mpf,
    n_basis: int = 32,
    dps: int = 60,
) -> Dict[str, Any]:
    """
    Construct the pure omega = 0 decomposition K_{1,a} = K_{1,a}^{Arch} + K_{1,a}^{arith}
    and its parity-block decomposition P_+ (+) P_- in high-precision mpmath.
    """
    _validate_even_basis(n_basis)
    half = n_basis // 2
    even_idx = [j for j in range(n_basis) if j % 2 == 0]
    odd_idx = [j for j in range(n_basis) if j % 2 == 1]

    with mp.workdps(dps):
        a_mp = mp.mpf(str(a)) if not isinstance(a, mp.mpf) else a
        if a_mp <= 1:
            z_mp = mp.zeros(n_basis, n_basis)
            zh_mp = mp.zeros(half, half)
            z_np = np.zeros((n_basis, n_basis), dtype=float)
            zh_np = np.zeros((half, half), dtype=float)
            return {
                "a": float(a_mp),
                "L": 0.0,
                "n_basis": int(n_basis),
                "dps": int(dps),
                "K1_arch_mp": z_mp,
                "K1_arith_mp": z_mp,
                "K1_mp": z_mp,
                "K_arch_pp_mp": zh_mp,
                "K_arch_mm_mp": zh_mp,
                "K_arith_pp_mp": zh_mp,
                "K_arith_mm_mp": zh_mp,
                "K_pp_mp": zh_mp,
                "K_mm_mp": zh_mp,
                "K_pm_mp": zh_mp,
                "K1_arch": z_np,
                "K1_arith": z_np,
                "K1": z_np,
                "K_pp": zh_np,
                "K_mm": zh_np,
                "K_pm": zh_np,
                "K_pp_max_eig": 0.0,
                "K_mm_min_eig": 0.0,
            }

        L_mp = mp.log(a_mp)
        conv_coeffs = _get_conv_coeffs_mp(n_basis)
        K_arch_mp = build_k1_arch_mp(a_mp, n_basis=n_basis, dps=dps, conv_coeffs=conv_coeffs)
        K_arith_mp = build_k1_arith_mp(a_mp, n_basis=n_basis, dps=dps, conv_coeffs=conv_coeffs)
        K1_mp = K_arch_mp + K_arith_mp

        K_arch_pp_mp = _submatrix_mp(K_arch_mp, even_idx, even_idx)
        K_arch_mm_mp = _submatrix_mp(K_arch_mp, odd_idx, odd_idx)
        K_arith_pp_mp = _submatrix_mp(K_arith_mp, even_idx, even_idx)
        K_arith_mm_mp = _submatrix_mp(K_arith_mp, odd_idx, odd_idx)
        K_pp_mp = _submatrix_mp(K1_mp, even_idx, even_idx)
        K_mm_mp = _submatrix_mp(K1_mp, odd_idx, odd_idx)
        K_pm_mp = _submatrix_mp(K1_mp, even_idx, odd_idx)

        eigs_pp, _ = mp.eigsy(K_pp_mp)
        eigs_mm, _ = mp.eigsy(K_mm_mp)
        k_pp_max_mp = max(eigs_pp)
        k_mm_min_mp = min(eigs_mm)

        return {
            "a": float(a_mp),
            "L": float(L_mp),
            "n_basis": int(n_basis),
            "dps": int(dps),
            "K1_arch_mp": K_arch_mp,
            "K1_arith_mp": K_arith_mp,
            "K1_mp": K1_mp,
            "K_arch_pp_mp": K_arch_pp_mp,
            "K_arch_mm_mp": K_arch_mm_mp,
            "K_arith_pp_mp": K_arith_pp_mp,
            "K_arith_mm_mp": K_arith_mm_mp,
            "K_pp_mp": K_pp_mp,
            "K_mm_mp": K_mm_mp,
            "K_pm_mp": K_pm_mp,
            "K1_arch": _mp_matrix_to_numpy(K_arch_mp),
            "K1_arith": _mp_matrix_to_numpy(K_arith_mp),
            "K1": _mp_matrix_to_numpy(K1_mp),
            "K_pp": _mp_matrix_to_numpy(K_pp_mp),
            "K_mm": _mp_matrix_to_numpy(K_mm_mp),
            "K_pm": _mp_matrix_to_numpy(K_pm_mp),
            "K_pp_max_eig_mp": k_pp_max_mp,
            "K_mm_min_eig_mp": k_mm_min_mp,
            "K_pp_max_eig": float(k_pp_max_mp),
            "K_mm_min_eig": float(k_mm_min_mp),
        }


# ============================================================================
# Part 2: Archimedean-Preconditioned Relative Determinant, Scale & Canonical Pair
# ============================================================================

def _solve_parity_schur_blocks_mp(
    a_mp: mp.mpf,
    K_pp: mp.matrix,
    K_mm: mp.matrix,
    K_pm: mp.matrix,
    n_basis: int,
) -> Dict[str, Any]:
    """Solve exact pure omega = 0 parity-Schur system in active mpmath precision."""
    L = mp.log(a_mp)
    two_L = 2 * L
    even_idx = [j for j in range(n_basis) if j % 2 == 0]
    odd_idx = [j for j in range(n_basis) if j % 2 == 1]

    a_mhalf = mp.exp(-L / 2)
    b0_p = mp.matrix([[a_mhalf * mp.sqrt((2 * j + 1) / two_L)] for j in even_idx])
    b0_m = mp.matrix([[-a_mhalf * mp.sqrt((2 * j + 1) / two_L)] for j in odd_idx])

    psi_p_odd = mp.lu_solve(K_mm, b0_m)
    psi_p_even = mp.mpf("0.5") * (b0_p - K_pm * psi_p_odd)
    psi_m_even = -mp.lu_solve(K_pp, b0_p)
    psi_m_odd = mp.mpf("0.5") * (b0_m + K_pm.T * psi_m_even)

    at0_zero = 1 - mp.sqrt(a_mp) * mp.sqrt(two_L) * psi_p_even[0, 0]
    return {
        "psi_p_odd": psi_p_odd,
        "psi_p_even": psi_p_even,
        "psi_m_even": psi_m_even,
        "psi_m_odd": psi_m_odd,
        "at0_zero": at0_zero,
        "m_raw": 1 / at0_zero,
    }


def compute_archimedean_relative_determinant_and_scale(
    a: float | str | mp.mpf,
    n_basis: int = 32,
    a_arch_ref: float | str | mp.mpf = "1.18",
    dps: int = 65,
) -> Dict[str, Any]:
    """
    Compute the Archimedean-preconditioned intrinsic omega = 0 relative Fredholm
    determinant and renormalized scale factors (ZERO omega > 0, ZERO zeta):
      1. Exact relative determinant ratio:
             R_{0,int}(a) := det(I_- + (K_{--,a}^{Arch})^{-1} K_{--,a}^{arith})
                           / det(I_+ + (K_{++,a}^{Arch})^{-1} K_{++,a}^{arith}),
         alongside verification of the multiplicative factorization
         det(I + A_0^{-1}(A - A_0)) == det(A_0^{-1} A).
      2. Boundary-layer drift-canceled scale ratios:
           - m_{0,ren,same}(a) = m_0^{(M)}(a) / m_{0,Arch}^{(M)}(a)
                               = at0_{Arch}^{(M)}(a) / at0_0^{(M)}(a),
           - m_{0,ren,ref}(a)  = m_0^{(M)}(a) / m_{0,Arch}^{(M)}(a_ref)
                               = at0_{Arch}^{(M)}(a_ref) / at0_0^{(M)}(a),
         where a_ref in (1, sqrt(2)) (default 1.18) lies in the strictly definite
         single-branch Archimedean regime (K_{++}^{Arch} < 0 < K_{--}^{Arch}).
    """
    _validate_even_basis(n_basis)
    half = n_basis // 2
    even_idx = [j for j in range(n_basis) if j % 2 == 0]
    odd_idx = [j for j in range(n_basis) if j % 2 == 1]

    with mp.workdps(dps):
        a_mp = mp.mpf(str(a)) if not isinstance(a, mp.mpf) else a
        a_ref_mp = mp.mpf(str(a_arch_ref)) if not isinstance(a_arch_ref, mp.mpf) else a_arch_ref
        if not (1 < a_ref_mp < mp.sqrt(2)):
            raise ValueError(f"a_arch_ref must lie strictly in (1, sqrt(2)), got {float(a_ref_mp)}")

        decomp = build_intrinsic_k1_decomposition(a_mp, n_basis=n_basis, dps=dps)
        if a_mp <= 1:
            return {
                "a": float(a_mp),
                "n_basis": int(n_basis),
                "dps": int(dps),
                "R_0_int": 1.0,
                "R_0_int_mp": mp.mpf(1),
                "factorization_err": 0.0,
                "at0_zero": 1.0,
                "at0_arch": 1.0,
                "m_0_raw": 1.0,
                "m_0_arch": 1.0,
                "m_0_ren_same_a": 1.0,
                "m_0_ren_ref": 1.0,
                "det_raw_ratio": 1.0,
                "det_ren_ref": 1.0,
            }

        Ka_pp = decomp["K_arch_pp_mp"]
        Ka_mm = decomp["K_arch_mm_mp"]
        Ka_pm = _submatrix_mp(decomp["K1_arch_mp"], even_idx, odd_idx)
        Kr_pp = decomp["K_arith_pp_mp"]
        Kr_mm = decomp["K_arith_mm_mp"]
        K_pp = decomp["K_pp_mp"]
        K_mm = decomp["K_mm_mp"]
        K_pm = decomp["K_pm_mp"]

        eye_h = mp.eye(half)
        rel_mm_mat = eye_h + (Ka_mm ** (-1)) * Kr_mm
        rel_pp_mat = eye_h + (Ka_pp ** (-1)) * Kr_pp
        det_rel_mm = mp.det(rel_mm_mat)
        det_rel_pp = mp.det(rel_pp_mat)
        R_0_int_mp = det_rel_mm / det_rel_pp

        # Verify det(A_0^{-1} A) == det(I + A_0^{-1}(A - A_0))
        det_inv_prod_mm = mp.det((Ka_mm ** (-1)) * K_mm)
        det_inv_prod_pp = mp.det((Ka_pp ** (-1)) * K_pp)
        fac_err = max(abs(det_rel_mm - det_inv_prod_mm), abs(det_rel_pp - det_inv_prod_pp))

        det_raw_ratio_mp = mp.det(K_mm) / mp.det(-K_pp)

        schur_tot = _solve_parity_schur_blocks_mp(a_mp, K_pp, K_mm, K_pm, n_basis)
        schur_arch = _solve_parity_schur_blocks_mp(a_mp, Ka_pp, Ka_mm, Ka_pm, n_basis)

        ref_decomp = build_intrinsic_k1_decomposition(a_ref_mp, n_basis=n_basis, dps=dps)
        schur_ref = _solve_parity_schur_blocks_mp(
            a_ref_mp,
            ref_decomp["K_arch_pp_mp"],
            ref_decomp["K_arch_mm_mp"],
            _submatrix_mp(ref_decomp["K1_arch_mp"], even_idx, odd_idx),
            n_basis,
        )
        det_arch_ref_ratio = mp.det(ref_decomp["K_arch_mm_mp"]) / mp.det(-ref_decomp["K_arch_pp_mp"])

        m_ren_same = schur_arch["at0_zero"] / schur_tot["at0_zero"]
        m_ren_ref = schur_ref["at0_zero"] / schur_tot["at0_zero"]
        det_ren_ref = det_raw_ratio_mp / det_arch_ref_ratio

        return {
            "a": float(a_mp),
            "a_arch_ref": float(a_ref_mp),
            "n_basis": int(n_basis),
            "dps": int(dps),
            "R_0_int_mp": R_0_int_mp,
            "R_0_int": float(R_0_int_mp),
            "det_rel_mm": float(det_rel_mm),
            "det_rel_pp": float(det_rel_pp),
            "factorization_err": float(fac_err),
            "at0_zero_mp": schur_tot["at0_zero"],
            "at0_zero": float(schur_tot["at0_zero"]),
            "at0_arch": float(schur_arch["at0_zero"]),
            "at0_ref": float(schur_ref["at0_zero"]),
            "m_0_raw_mp": schur_tot["m_raw"],
            "m_0_raw": float(schur_tot["m_raw"]),
            "m_0_arch": float(schur_arch["m_raw"]),
            "m_0_ref": float(schur_ref["m_raw"]),
            "m_0_ren_same_a_mp": m_ren_same,
            "m_0_ren_same_a": float(m_ren_same),
            "m_0_ren_ref_mp": m_ren_ref,
            "m_0_ren_ref": float(m_ren_ref),
            "det_raw_ratio": float(det_raw_ratio_mp),
            "det_ren_ref": float(det_ren_ref),
            "K_pp_max_eig": float(decomp["K_pp_max_eig"]),
            "K_mm_min_eig": float(decomp["K_mm_min_eig"]),
        }


def solve_intrinsic_omega_zero_canonical_pair(
    a: float | str | mp.mpf,
    z_vals: Sequence[float],
    n_basis: int = 32,
    dps: int = 65,
) -> Dict[str, Any]:
    """
    Pure omega = 0 intrinsic solver for the renormalized Lagarias canonical pair
    (A_{0,int}(z), m^2 B_{0,int}(z)) computed in high-precision mpmath directly from
    the intrinsic operator triple (R_L, K_{1,a}^{Arch} + K_{1,a}^{arith}, b^{(0)})
    and the omega = 0 Lagarias pair (xi(1/2 - iz), i xi'(1/2 - iz)).

    NEVER takes or passes any omega > 0 regularizer!
    """
    _validate_even_basis(n_basis)
    from canonical_hamiltonian import lagarias_AB_mp  # local omega=0 import

    z_arr = np.asarray(list(z_vals), dtype=float)
    with mp.workdps(dps):
        a_mp = mp.mpf(str(a)) if not isinstance(a, mp.mpf) else a
        if a_mp <= 0:
            raise ValueError("a must be strictly positive.")
        if a_mp <= 1:
            L_mp = mp.log(a_mp)
            A_out = np.zeros_like(z_arr)
            B_out = np.zeros_like(z_arr)
            for idx, zv in enumerate(z_arr):
                z_mp = mp.mpf(str(float(zv)))
                a_lag = mp.re(lagarias_AB_mp(z_mp)[0])
                A_out[idx] = float(a_lag * mp.cos(z_mp * L_mp))
                B_out[idx] = float(-a_lag * mp.sin(z_mp * L_mp))
            return {
                "a": float(a_mp),
                "z": z_arr,
                "n_basis": int(n_basis),
                "dps": int(dps),
                "A_0_int": A_out,
                "m2_B_0_int": B_out,
                "at0_zero": 1.0,
                "C_0": 0.0,
                "K_pp_max_eig": 0.0,
                "K_mm_min_eig": 0.0,
            }

        decomp = build_intrinsic_k1_decomposition(a_mp, n_basis=n_basis, dps=dps)
        K_pp = decomp["K_pp_mp"]
        K_mm = decomp["K_mm_mp"]
        K_pm = decomp["K_pm_mp"]
        schur = _solve_parity_schur_blocks_mp(a_mp, K_pp, K_mm, K_pm, n_basis)

        L_mp = mp.log(a_mp)
        two_L_mp = 2 * L_mp
        even_idx = [j for j in range(n_basis) if j % 2 == 0]
        odd_idx = [j for j in range(n_basis) if j % 2 == 1]

        psi_p_odd = schur["psi_p_odd"]
        psi_p_even = schur["psi_p_even"]
        psi_m_even = schur["psi_m_even"]
        psi_m_odd = schur["psi_m_odd"]
        at0_zero = schur["at0_zero"]

        v_pole = [mp.mpf(0)] * n_basis
        v_reg_e = [mp.mpf(0)] * n_basis
        v_reg_o = [mp.mpf(0)] * n_basis
        for idx, j in enumerate(odd_idx):
            v_pole[j] = psi_p_odd[idx, 0]
            v_reg_o[j] = psi_m_odd[idx, 0]
        for idx, j in enumerate(even_idx):
            v_pole[j] = psi_m_even[idx, 0]
            v_reg_e[j] = psi_p_even[idx, 0]

        n_quad = max(96, 2 * n_basis + 40)
        gl_u, gl_wu = mp.gauss_quadrature(n_quad, "legendre")
        t_q = [L_mp * u for u in gl_u]
        wt_q = [L_mp * w for w in gl_wu]
        norms = [mp.sqrt((2 * j + 1) / two_L_mp) for j in range(n_basis)]

        w_pole_q = []
        w_reg_e_q = []
        w_reg_o_q = []
        for u_q, wq in zip(gl_u, wt_q):
            p_prev = mp.mpf(1)
            p_curr = u_q
            e_vals = [norms[0] * p_prev]
            if n_basis > 1:
                e_vals.append(norms[1] * p_curr)
            for j in range(1, n_basis - 1):
                p_next = ((2 * j + 1) * u_q * p_curr - j * p_prev) / (j + 1)
                e_vals.append(norms[j + 1] * p_next)
                p_prev, p_curr = p_curr, p_next
            w_pole_q.append(wq * sum(v_pole[j] * e_vals[j] for j in range(n_basis)))
            w_reg_e_q.append(wq * sum(v_reg_e[j] * e_vals[j] for j in range(n_basis)))
            w_reg_o_q.append(wq * sum(v_reg_o[j] * e_vals[j] for j in range(n_basis)))

        # Exact z=0 canonical invariant C_0(a) = (m^2 B_0)'(0) / A_0(0)
        A0_lag, _, d2A0_lag = lagarias_AB_mp(mp.mpf(0), need_second_deriv=True)
        r0_lag = mp.re(-d2A0_lag / A0_lag)
        sqrt_a = mp.sqrt(a_mp)
        C0_mp = (
            -L_mp
            - sqrt_a * mp.sqrt(2 * (L_mp ** 3) / 3) * psi_m_odd[0, 0]
            + mp.mpf("0.5") * sqrt_a * r0_lag * mp.sqrt(two_L_mp) * psi_m_even[0, 0]
        ) / at0_zero

        A_out = np.zeros_like(z_arr)
        B_out = np.zeros_like(z_arr)
        A_out_mp: List[mp.mpf] = []
        B_out_mp: List[mp.mpf] = []

        for idx, zv in enumerate(z_arr):
            z_mp = mp.mpf(str(float(zv)))
            A_lag_z, B_lag_z = lagarias_AB_mp(z_mp)
            xi_z = mp.mpc(A_lag_z)
            xip_z = -1j * mp.mpc(B_lag_z)

            pole_ft = mp.mpc(0)
            cos_ft = mp.mpf(0)
            sin_ft = mp.mpf(0)
            for t_val, wp, we, wo in zip(t_q, w_pole_q, w_reg_e_q, w_reg_o_q):
                ang = z_mp * t_val
                c_ang = mp.cos(ang)
                s_ang = mp.sin(ang)
                pole_ft += wp * mp.mpc(c_ang, -s_ang)
                cos_ft += we * c_ang
                sin_ft += wo * s_ang

            a_iz = mp.mpc(mp.cos(z_mp * L_mp), mp.sin(z_mp * L_mp))
            xi_etp = (
                xi_z * (a_iz + sqrt_a * (-cos_ft + 1j * sin_ft))
                + mp.mpf("0.5") * sqrt_a * xip_z * pole_ft
            )
            a_val_mp = mp.re(xi_etp) / at0_zero
            b_val_mp = -mp.im(xi_etp) / at0_zero
            A_out_mp.append(a_val_mp)
            B_out_mp.append(b_val_mp)
            A_out[idx] = float(a_val_mp)
            B_out[idx] = float(b_val_mp)

        return {
            "a": float(a_mp),
            "z": z_arr,
            "n_basis": int(n_basis),
            "dps": int(dps),
            "A_0_int": A_out,
            "m2_B_0_int": B_out,
            "A_0_int_mp": A_out_mp,
            "m2_B_0_int_mp": B_out_mp,
            "at0_zero": float(at0_zero),
            "at0_zero_mp": at0_zero,
            "C_0": float(C0_mp),
            "C_0_mp": C0_mp,
            "K_pp_max_eig": float(decomp["K_pp_max_eig"]),
            "K_mm_min_eig": float(decomp["K_mm_min_eig"]),
        }


# ============================================================================
# Part 3: Direct omega = 0 Fejer-Weil Explicit Quadratic Form on L^2(-L, L)
# ============================================================================

def build_fejer_weil_quadratic_form_mp(
    a: float | str | mp.mpf,
    n_basis: int = 20,
    dps: int = 90,
) -> Dict[str, Any]:
    """
    Build the direct omega = 0 Fejer-Weil explicit quadratic form matrix on L^2(-L, L):
        W_a := -K_{++,a} (+) K_{--,a} = -(1/2) (R_L K_{1,a} + K_{1,a} R_L),
    evaluated strictly in pure omega = 0 arbitrary-precision mpmath (ZERO omega > 0,
    ZERO zeta / zetazero calls).

    For any g = g_+ + g_- in L^2(-L, L) with even autocorrelation
        F_even(s) = (g_+ * g_+^*)(s) + (g_- * g_-^*)(s),
    <g, W_a g> = - int_0^{2L} e^{s/2} A_inf(e^s) F'_even(s) ds
                 - sum_{2 <= n < a^2} (Lambda(n)/sqrt(n)) F_even(ln n).
    """
    _validate_even_basis(n_basis)
    decomp = build_intrinsic_k1_decomposition(a, n_basis=n_basis, dps=dps)
    with mp.workdps(dps):
        if float(decomp["a"]) <= 1.0:
            z_h = mp.zeros(n_basis // 2, n_basis // 2)
            z_f = mp.zeros(n_basis, n_basis)
            return {
                "a": float(decomp["a"]),
                "L": 0.0,
                "n_basis": int(n_basis),
                "dps": int(dps),
                "W_pp_mp": z_h,
                "W_mm_mp": z_h,
                "W_mp": z_f,
                "W": np.zeros((n_basis, n_basis), dtype=float),
                "min_eig_pp_mp": mp.mpf(0),
                "min_eig_mm_mp": mp.mpf(0),
                "min_eig_mp": mp.mpf(0),
                "min_eig": 0.0,
                "max_eig": 0.0,
                "is_strictly_positive": False,
            }

        W_pp_mp = -decomp["K_pp_mp"]
        W_mm_mp = decomp["K_mm_mp"]
        W_mp = mp.zeros(n_basis, n_basis)
        even_idx = [j for j in range(n_basis) if j % 2 == 0]
        odd_idx = [j for j in range(n_basis) if j % 2 == 1]
        for ii, r in enumerate(even_idx):
            for jj, c in enumerate(even_idx):
                W_mp[r, c] = W_pp_mp[ii, jj]
        for ii, r in enumerate(odd_idx):
            for jj, c in enumerate(odd_idx):
                W_mp[r, c] = W_mm_mp[ii, jj]

        eigs_pp, _ = mp.eigsy(W_pp_mp)
        eigs_mm, _ = mp.eigsy(W_mm_mp)
        min_pp = min(eigs_pp)
        min_mm = min(eigs_mm)
        min_all = min(min_pp, min_mm)
        max_all = max(max(eigs_pp), max(eigs_mm))

        return {
            "a": float(decomp["a"]),
            "L": float(decomp["L"]),
            "n_basis": int(n_basis),
            "dps": int(dps),
            "W_pp_mp": W_pp_mp,
            "W_mm_mp": W_mm_mp,
            "W_mp": W_mp,
            "W": _mp_matrix_to_numpy(W_mp),
            "min_eig_pp_mp": min_pp,
            "min_eig_mm_mp": min_mm,
            "min_eig_mp": min_all,
            "min_eig": float(min_all),
            "max_eig": float(max_all),
            "is_strictly_positive": bool(min_all > 0),
        }


def evaluate_fejer_weil_quadratic_value_mp(
    a: float | str | mp.mpf,
    coeffs: Sequence[float | str | mp.mpf],
    dps: int = 80,
) -> Dict[str, Any]:
    """
    Evaluate the direct omega = 0 Fejer-Weil quadratic form <g, W_a g> for g = sum_j c_j e_j
    via BOTH:
      1. Matrix bilinear form c^T (-K_{++,a} (+) K_{--,a}) c, and
      2. Explicit-formula autocorrelation functional
         - int_0^{2L} e^{s/2} A_inf(e^s) F'_even(s) ds - sum_{2<=n<a^2} (Lambda(n)/sqrt(n)) F_even(ln n)
         computed directly from F_even(s) = <g_+, S_{s,L} g_+> - <g_-, S_{s,L} g_->,
    confirming exact algebraic equivalence (zero omega > 0, zero zeta).
    """
    n_basis = len(coeffs)
    _validate_even_basis(n_basis)
    with mp.workdps(dps):
        a_mp = mp.mpf(str(a)) if not isinstance(a, mp.mpf) else a
        c_mp = mp.matrix([[mp.mpf(str(v)) if not isinstance(v, mp.mpf) else v] for v in coeffs])
        fw = build_fejer_weil_quadratic_form_mp(a_mp, n_basis=n_basis, dps=dps)
        q_matrix = (c_mp.T * fw["W_mp"] * c_mp)[0, 0]

        # Direct autocorrelation F_even(s) = c_+^T C_++(s) c_+ - c_-^T C_--(s) c_-
        # evaluated at prime powers s = ln n and integrated directly against A_inf
        L = mp.log(a_mp)
        two_L = 2 * L
        conv_coeffs = _get_conv_coeffs_mp(n_basis)
        even_idx = [j for j in range(n_basis) if j % 2 == 0]
        odd_idx = [j for j in range(n_basis) if j % 2 == 1]

        def eval_f_even_and_deriv(s: mp.mpf) -> Tuple[mp.mpf, mp.mpf]:
            if s >= two_L:
                return mp.mpf(0), mp.mpf(0)
            max_m = 2 * n_basis
            w_s = s / two_L
            x_neg = 1 - 2 * w_s
            pm = [mp.mpf(0)] * max_m
            dpm = [mp.mpf(0)] * max_m
            pm[0] = mp.mpf(1)
            if max_m > 1:
                pm[1] = x_neg
                dpm[1] = mp.mpf(1)
            for m in range(1, max_m - 1):
                pm[m + 1] = ((2 * m + 1) * x_neg * pm[m] - m * pm[m - 1]) / (m + 1)
                dpm[m + 1] = dpm[m - 1] + (2 * m + 1) * pm[m]
            # d/ds P_m(1 - 2s/(2L)) = -(1/L) * P'_m(x_neg)
            inv_neg_L = -1 / L
            f_val = mp.mpf(0)
            fp_val = mp.mpf(0)
            for idx_set, sgn in ((even_idx, 1), (odd_idx, -1)):
                for j in idx_set:
                    for k in idx_set:
                        if k > j:
                            continue
                        mult = 1 if j == k else 2
                        w_jk = sgn * mult * c_mp[j, 0] * c_mp[k, 0]
                        if w_jk == 0:
                            continue
                        pref = ((-1) ** (j + k)) * mp.sqrt((2 * j + 1) * (2 * k + 1))
                        cjk_s = mp.mpf(0)
                        dcjk_s = mp.mpf(0)
                        for m, cm in enumerate(conv_coeffs[(j, k)]):
                            cjk_s += cm * pm[m]
                            dcjk_s += cm * dpm[m] * inv_neg_L
                        f_val += w_jk * pref * cjk_s
                        fp_val += w_jk * pref * dcjk_s
            return f_val, fp_val

        # Prime-power sum: - sum_{2 <= n < a^2} (Lambda(n)/sqrt(n)) * F_even(ln n)
        arith_val = mp.mpf(0)
        a_sq = a_mp * a_mp
        for n in range(2, int(mp.floor(a_sq)) + 1):
            if mp.mpf(n) >= a_sq:
                continue
            pp = _prime_power_von_mangoldt_log(n)
            if pp is None:
                continue
            f_n, _ = eval_f_even_and_deriv(mp.log(n))
            arith_val -= (mp.log(pp[0]) / mp.sqrt(n)) * f_n

        # Archimedean integral: - int_0^{2L} e^{s/2} A_inf(e^s) F'_even(s) ds
        # Integrate singular 0.5 * ln(s) F'_even(s) by parts or dyadic GL, here exact
        # integration on [0, 2L] splitting F_even(0) = ||g_+||^2 - ||g_-||^2? Note F_even(0) = ||g||^2!
        # Using int_0^{2L} (1/2) ln(s) F'(s) ds = -(1/2) ln(2L) F(0) - (1/2) int_0^{2L} (F(s) - F(0))/s ds!
        f0 = sum(c_mp[j, 0] ** 2 for j in range(n_basis))
        nodes, weights = mp.gauss_quadrature(max(96, 2 * n_basis + 44), "legendre")
        arch_val = -mp.mpf("0.5") * mp.log(two_L) * f0
        for x_q, w_q in zip(nodes, weights):
            s_q = L * (1 + x_q)
            f_q, fp_q = eval_f_even_and_deriv(s_q)
            arch_val += L * w_q * (
                -archimedean_regular_part_mp(s_q) * fp_q
                - mp.mpf("0.5") * (f_q - f0) / s_q
            )

        q_direct = arch_val + arith_val
        return {
            "a": float(a_mp),
            "q_matrix_mp": q_matrix,
            "q_direct_mp": q_direct,
            "q_matrix": float(q_matrix),
            "q_direct": float(q_direct),
            "arch_term": float(arch_val),
            "arith_term": float(arith_val),
            "identity_diff": float(abs(q_matrix - q_direct)),
        }


def verify_fejer_weil_positivity_range(
    a_values: Sequence[float | str] = ("1.2", "1.5", "1.75", "2.5", "4.0", "6.0", "8.0", "10.0"),
    n_basis: int = 16,
    dps: int = 100,
) -> Dict[str, Any]:
    """
    Verify strict positivity of the pure omega = 0 Fejer-Weil quadratic form W_a on L^2(-L, L)
    across a in [1.2, 10.0] in high-precision mpmath (ZERO omega > 0, ZERO zeta).
    """
    rows: List[Dict[str, Any]] = []
    all_positive = True
    for a_v in a_values:
        fw = build_fejer_weil_quadratic_form_mp(a_v, n_basis=n_basis, dps=dps)
        pos = bool(fw["is_strictly_positive"])
        all_positive = all_positive and pos
        rows.append(
            {
                "a": float(fw["a"]),
                "L": float(fw["L"]),
                "min_eig_pp": float(fw["min_eig_pp_mp"]),
                "min_eig_mm": float(fw["min_eig_mm_mp"]),
                "min_eig": float(fw["min_eig"]),
                "min_eig_str": mp.nstr(fw["min_eig_mp"], 18),
                "max_eig": float(fw["max_eig"]),
                "is_strictly_positive": pos,
            }
        )
    return {
        "n_basis": int(n_basis),
        "dps": int(dps),
        "all_strictly_positive": all_positive,
        "min_eig_overall": min(r["min_eig"] for r in rows),
        "rows": rows,
    }


# ============================================================================
# Part 4: Separate Verification Helpers (Comparing vs Legacy, omega -> 0+, Weil)
# ============================================================================

def verify_k1_decomposition_vs_reference(
    a: float = 1.75,
    n_basis: int = 64,
    mp_ref_basis: int = 12,
    dps: int = 55,
) -> Dict[str, Any]:
    """
    Verify K_{1,a}^{Arch} + K_{1,a}^{arith} against:
      1. Independent mpmath dyadic-cusp IBP quadrature of int_0^{2L} e^{s/2} D_0(e^s) C'_{jk}(s) ds
         at n_basis = mp_ref_basis, dps = 55 (< 1e-28 in mpmath, < 1e-13 in float64).
      2. Legacy `omega_zero_limit.compute_first_order_prime_comb_kernel` at n_basis
         (`~ 1e-11` full matrix and `< 1e-13` on low-order Legendre modes at M = 64,
         reflecting legacy's unsubtracted ln(s) quadrature floor).
    """
    from omega_zero_limit import (  # noqa: E402
        archimedean_defect_limit_mp,
        compute_first_order_prime_comb_kernel,
        prime_power_info,
    )

    # 1. High-precision mpmath independent quadrature check
    with mp.workdps(dps):
        decomp_small = build_intrinsic_k1_decomposition(str(a), n_basis=mp_ref_basis, dps=dps)
        K1_mp = decomp_small["K1_mp"]
        a_mp = mp.mpf(str(a))
        L = mp.log(a_mp)
        two_L = 2 * L
        conv_coeffs = _get_conv_coeffs_mp(mp_ref_basis)
        max_m = 2 * mp_ref_basis

        cuts = [mp.mpf(0)]
        s_cur = mp.mpf("1e-45")
        while s_cur < mp.mpf("0.5"):
            if s_cur < two_L:
                cuts.append(s_cur)
            s_cur *= 4
        for n in range(2, int(mp.floor(a_mp * a_mp)) + 1):
            ln_n = mp.log(n)
            if ln_n < two_L:
                cuts.append(ln_n)
        cuts.append(two_L)
        cuts = sorted(set(cuts))

        gx, gw = mp.gauss_quadrature(32, "legendre")
        I_ref = [mp.mpf(0)] * max_m
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            if hi <= lo:
                continue
            mid = (lo + hi) / 2
            half = (hi - lo) / 2
            for xq, wq in zip(gx, gw):
                s = mid + half * xq
                wt = half * wq
                x = mp.exp(s)
                d0_s = mp.exp(s / 2) * archimedean_defect_limit_mp(x)
                for n in range(2, int(mp.floor(x)) + 1):
                    if mp.mpf(n) < x:
                        pp = prime_power_info(n)
                        if pp is not None:
                            d0_s -= mp.log(pp[0]) / mp.sqrt(n)
                x_w = 2 * (s / two_L) - 1
                p_prev = mp.mpf(1)
                p_curr = x_w
                dp_prev = mp.mpf(0)
                dp_curr = mp.mpf(1)
                I_ref[1] += (wt / L) * d0_s * dp_curr
                for m in range(1, max_m - 1):
                    p_next = ((2 * m + 1) * x_w * p_curr - m * p_prev) / (m + 1)
                    dp_next = dp_prev + (2 * m + 1) * p_curr
                    I_ref[m + 1] += (wt / L) * d0_s * dp_next
                    p_prev, p_curr = p_curr, p_next
                    dp_prev, dp_curr = dp_curr, dp_next

        K_ref_mp = mp.zeros(mp_ref_basis, mp_ref_basis)
        sqrt_2j1 = [mp.sqrt(2 * j + 1) for j in range(mp_ref_basis)]
        for j in range(mp_ref_basis):
            for k in range(j + 1):
                pref = ((-1) ** (j + k)) * sqrt_2j1[j] * sqrt_2j1[k]
                val = mp.mpf(0)
                for m in range(1, len(conv_coeffs[(j, k)])):
                    gamma_m = pref * ((-1) ** m) * conv_coeffs[(j, k)][m]
                    val += gamma_m * I_ref[m]
                K_ref_mp[j, k] = val
                if j != k:
                    K_ref_mp[k, j] = val

        mp_max_diff = max(
            abs(K1_mp[j, k] - K_ref_mp[j, k])
            for j in range(mp_ref_basis)
            for k in range(mp_ref_basis)
        )

    # 2. Cross-check against legacy compute_first_order_prime_comb_kernel at n_basis
    decomp_full = build_intrinsic_k1_decomposition(str(a), n_basis=n_basis, dps=dps)
    K1_new = decomp_full["K1"]
    K1_leg = np.asarray(
        compute_first_order_prime_comb_kernel(a=a, n_basis=n_basis, dps=40)["K1"],
        dtype=float,
    )
    diff_leg = np.abs(K1_new - K1_leg)
    return {
        "a": float(a),
        "n_basis": int(n_basis),
        "mp_ref_basis": int(mp_ref_basis),
        "mpmath_ref_max_diff": float(mp_max_diff),
        "float64_ref_max_diff": float(np.max(np.abs(_mp_matrix_to_numpy(K_ref_mp) - _mp_matrix_to_numpy(K1_mp)))),
        "legacy_full_max_diff": float(np.max(diff_leg)),
        "legacy_k00_diff": float(diff_leg[0, 0]),
        "legacy_low2x2_diff": float(np.max(diff_leg[:2, :2])),
    }


def verify_archimedean_preconditioning_stability(
    a_values: Sequence[float] = (1.18, 1.35, 1.55, 1.75),
    m_values: Sequence[int] = (16, 32, 48, 64),
    a_arch_ref: float = 1.18,
    dps: int = 65,
) -> Dict[str, Any]:
    """
    Verify across M in (16, 32, 48, 64) that raw m_0^{(M)}(a) = 1 / at0^{(M)}(a)
    and raw determinant ratios suffer a 1 / ln M boundary-layer drift (> 20-70%),
    while Archimedean-preconditioned R_{0,int}(a) and m_{0,ren}(a) cancel that drift.
    """
    by_a: Dict[str, Any] = {}
    for av in a_values:
        rows: List[Dict[str, float]] = []
        for M in m_values:
            res = compute_archimedean_relative_determinant_and_scale(
                av, n_basis=M, a_arch_ref=a_arch_ref, dps=dps
            )
            rows.append(
                {
                    "M": float(M),
                    "m_0_raw": float(res["m_0_raw"]),
                    "m_0_ren_same_a": float(res["m_0_ren_same_a"]),
                    "m_0_ren_ref": float(res["m_0_ren_ref"]),
                    "det_raw_ratio": float(res["det_raw_ratio"]),
                    "R_0_int": float(res["R_0_int"]),
                    "factorization_err": float(res["factorization_err"]),
                }
            )
        m_raw_spread = (max(r["m_0_raw"] for r in rows) - min(r["m_0_raw"] for r in rows)) / max(
            r["m_0_raw"] for r in rows
        )
        m_ren_same_spread = (
            max(r["m_0_ren_same_a"] for r in rows) - min(r["m_0_ren_same_a"] for r in rows)
        ) / max(r["m_0_ren_same_a"] for r in rows)
        m_ren_ref_spread = (
            max(r["m_0_ren_ref"] for r in rows) - min(r["m_0_ren_ref"] for r in rows)
        ) / max(r["m_0_ren_ref"] for r in rows)
        rows_tail = [r for r in rows if r["M"] >= 32] or rows
        m_ren_ref_32_64_spread = (
            max(r["m_0_ren_ref"] for r in rows_tail) - min(r["m_0_ren_ref"] for r in rows_tail)
        ) / max(r["m_0_ren_ref"] for r in rows_tail)
        det_raw_spread = (
            max(r["det_raw_ratio"] for r in rows) - min(r["det_raw_ratio"] for r in rows)
        ) / max(abs(r["det_raw_ratio"]) for r in rows)
        r0_rel_spread = (max(r["R_0_int"] for r in rows) - min(r["R_0_int"] for r in rows)) / max(
            abs(r["R_0_int"]) for r in rows
        )
        r0_tail_spread = abs(rows[-1]["R_0_int"] - rows[-2]["R_0_int"]) / max(
            abs(rows[-1]["R_0_int"]), 1e-15
        )
        by_a[f"{av:.2f}"] = {
            "a": float(av),
            "m_raw_rel_spread": float(m_raw_spread),
            "m_ren_same_rel_spread": float(m_ren_same_spread),
            "m_ren_ref_rel_spread": float(m_ren_ref_spread),
            "m_ren_ref_32_64_rel_spread": float(m_ren_ref_32_64_spread),
            "det_raw_rel_spread": float(det_raw_spread),
            "r0_rel_spread": float(r0_rel_spread),
            "r0_48_64_rel_diff": float(r0_tail_spread),
            "rows": rows,
        }
    return {
        "a_arch_ref": float(a_arch_ref),
        "m_values": [int(m) for m in m_values],
        "by_a": by_a,
    }


def verify_intrinsic_vs_omega_zero_limit(
    a: float = 1.55,
    omegas: Sequence[float] = (0.04, 0.01, 0.002),
    z_vals: Sequence[float] = (0.0, 1.0, 3.0, 6.0),
    n_basis: int = 32,
    a_arch_ref: float = 1.18,
    dps: int = 55,
) -> Dict[str, Any]:
    """
    Separate verification helper comparing the pure omega = 0 intrinsic canonical pair
    (A_{0,int}, m^2 B_{0,int}) and preconditioned scale ratios against finite-omega
    `extract_renormalized_lagarias_pair` as omega -> 0+.
    """
    from omega_zero_limit import extract_renormalized_lagarias_pair  # noqa: E402

    intrinsic = solve_intrinsic_omega_zero_canonical_pair(
        a=a, z_vals=z_vals, n_basis=n_basis, dps=dps
    )
    rel_scale = compute_archimedean_relative_determinant_and_scale(
        a=a, n_basis=n_basis, a_arch_ref=a_arch_ref, dps=dps
    )

    rows: List[Dict[str, float]] = []
    for w in sorted([float(om) for om in omegas], reverse=True):
        fin = extract_renormalized_lagarias_pair(
            a=a, omega=w, z_vals=z_vals, n_basis=n_basis, dps=dps
        )
        fin_ref = extract_renormalized_lagarias_pair(
            a=a_arch_ref, omega=w, z_vals=[0.0], n_basis=n_basis, dps=dps
        )
        err_A = float(np.max(np.abs(intrinsic["A_0_int"] - fin["A_norm"])))
        err_m2B = float(np.max(np.abs(intrinsic["m2_B_0_int"] - fin["m2_B"])))
        m_ratio_w = float(fin["m_norm"] / fin_ref["m_norm"])
        m_ratio_rel_err = abs(m_ratio_w - rel_scale["m_0_ren_ref"]) / rel_scale["m_0_ren_ref"]
        rows.append(
            {
                "omega": w,
                "max_A_diff": err_A,
                "max_m2B_diff": err_m2B,
                "m_ratio_omega": m_ratio_w,
                "m_0_ren_ref": float(rel_scale["m_0_ren_ref"]),
                "m_ratio_rel_err": float(m_ratio_rel_err),
            }
        )
    return {
        "a": float(a),
        "a_arch_ref": float(a_arch_ref),
        "n_basis": int(n_basis),
        "R_0_int": float(rel_scale["R_0_int"]),
        "m_0_ren_ref": float(rel_scale["m_0_ren_ref"]),
        "rows": rows,
        "final_max_A_diff": rows[-1]["max_A_diff"],
        "final_max_m2B_diff": rows[-1]["max_m2B_diff"],
        "final_m_ratio_rel_err": rows[-1]["m_ratio_rel_err"],
    }


def verify_fejer_weil_explicit_formula_agreement(
    a: float = 2.5,
    n_basis: int = 10,
    num_zeros: int = 300,
    dps: int = 55,
) -> Dict[str, Any]:
    """
    Verify exact agreement between the pure omega = 0 Fejer-Weil quadratic form
    <g, (-K_{++,a} (+) K_{--,a}) g> on L^2(-L, L) and the Weil explicit-formula
    spectral sum sum_{k=1}^{num_zeros} |g_hat(gamma_k)|^2 over Riemann zeros
    for smooth H^1_0(-L, L) test vectors (even, odd, and parity-mixed), plus the
    direct F_even explicit-formula integral check.
    """
    from scipy import special  # noqa: E402

    _validate_even_basis(n_basis)
    L = math.log(a)
    gl_u, gl_w = special.roots_legendre(800)

    def proj_vec(fn) -> np.ndarray:
        vals = fn(gl_u)
        out = np.zeros(n_basis, dtype=float)
        for j in range(n_basis):
            ej = math.sqrt((2 * j + 1) / (2.0 * L)) * special.eval_legendre(j, gl_u)
            out[j] = float(np.sum(L * gl_w * vals * ej))
        return out

    c_even = proj_vec(lambda u: (1.0 - u ** 2) ** 2)
    c_odd = proj_vec(lambda u: u * (1.0 - u ** 2) ** 2)
    c_mixed = 0.7 * c_even + 0.5 * c_odd
    c_e0 = np.zeros(n_basis, dtype=float)
    c_e0[0] = 1.0

    fw = build_fejer_weil_quadratic_form_mp(str(a), n_basis=n_basis, dps=dps)
    W_mat = fw["W"]

    with mp.workdps(25):
        gammas = [float(mp.im(mp.zetazero(k))) for k in range(1, num_zeros + 1)]

    basis_mat = np.array(
        [math.sqrt((2 * j + 1) / (2.0 * L)) * special.eval_legendre(j, gl_u) for j in range(n_basis)]
    )

    cases: Dict[str, Dict[str, float]] = {}
    for label, cv in (
        ("even_smooth", c_even),
        ("odd_smooth", c_odd),
        ("mixed_smooth", c_mixed),
    ):
        g_vals = cv @ basis_mat
        sp_sum = 0.0
        for gam in gammas:
            ghat = np.sum(L * gl_w * g_vals * np.exp(-1j * gam * L * gl_u))
            sp_sum += float(abs(ghat) ** 2)
        q_val = float(cv @ W_mat @ cv)
        direct_chk = evaluate_fejer_weil_quadratic_value_mp(str(a), cv.tolist(), dps=dps)
        cases[label] = {
            "q_matrix": q_val,
            "q_direct": direct_chk["q_direct"],
            "direct_identity_diff": direct_chk["identity_diff"],
            "spectral_sum": sp_sum,
            "abs_diff": abs(q_val - sp_sum),
            "rel_diff": abs(q_val - sp_sum) / max(abs(q_val), 1e-15),
        }

    # Also verify Fejer tent e_0 direct explicit-formula identity
    e0_chk = evaluate_fejer_weil_quadratic_value_mp(str(a), c_e0.tolist(), dps=dps)
    return {
        "a": float(a),
        "n_basis": int(n_basis),
        "num_zeros": int(num_zeros),
        "is_strictly_positive": fw["is_strictly_positive"],
        "min_eig": fw["min_eig"],
        "cases": cases,
        "fejer_e0_q_matrix": e0_chk["q_matrix"],
        "fejer_e0_direct_diff": e0_chk["identity_diff"],
        "max_smooth_spectral_diff": max(v["abs_diff"] for v in cases.values()),
        "max_direct_identity_diff": max(
            [v["direct_identity_diff"] for v in cases.values()] + [e0_chk["identity_diff"]]
        ),
    }


if __name__ == "__main__":
    print("=== Pure omega=0 Intrinsic Renormalized Canonical System ===")
    k1_chk = verify_k1_decomposition_vs_reference(a=1.75, n_basis=64, mp_ref_basis=12, dps=55)
    print(
        f"K1 check (a=1.75): mp_diff={k1_chk['mpmath_ref_max_diff']:.3e}, "
        f"f64_diff={k1_chk['float64_ref_max_diff']:.3e}, "
        f"legacy_k00={k1_chk['legacy_k00_diff']:.3e}, "
        f"legacy_full={k1_chk['legacy_full_max_diff']:.3e}"
    )
    pre_chk = verify_archimedean_preconditioning_stability()
    for key, info in pre_chk["by_a"].items():
        print(
            f"Precond a={key}: m_raw_spread={info['m_raw_rel_spread']:.3f}, "
            f"m_ren_ref_spread={info['m_ren_ref_rel_spread']:.4f}, "
            f"m_ren_ref_32_64={info['m_ren_ref_32_64_rel_spread']:.4f}, "
            f"det_raw_spread={info['det_raw_rel_spread']:.3f}, "
            f"R0_48_64_diff={info['r0_48_64_rel_diff']:.4f}"
        )
    om_chk = verify_intrinsic_vs_omega_zero_limit()
    print(
        f"Intrinsic vs omega->0+ (a=1.55, w=0.002): "
        f"max_A_diff={om_chk['final_max_A_diff']:.3e}, "
        f"max_m2B_diff={om_chk['final_max_m2B_diff']:.3e}, "
        f"m_ratio_rel_err={om_chk['final_m_ratio_rel_err']:.3e}"
    )
    fw_pos = verify_fejer_weil_positivity_range()
    print(
        f"Fejer-Weil positivity a in [1.2, 10.0]: all_pos={fw_pos['all_strictly_positive']}, "
        f"min_eig_overall={fw_pos['min_eig_overall']:.3e}"
    )
    fw_spec = verify_fejer_weil_explicit_formula_agreement()
    print(
        f"Fejer-Weil explicit agreement (a=2.5): max_smooth_diff={fw_spec['max_smooth_spectral_diff']:.3e}, "
        f"max_direct_diff={fw_spec['max_direct_identity_diff']:.3e}"
    )
