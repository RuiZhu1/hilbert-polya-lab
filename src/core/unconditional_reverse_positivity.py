#!/usr/bin/env python3
"""
unconditional_reverse_positivity.py
===================================
Battle 1 (Logic Reversed — Zero RH Assumptions):
Unconditional `mpmath.iv` certified contraction bounds for the Suzuki–Burnol
truncated Hankel operator H_{omega,a} inside the critical strip 0 < omega < 1/2,
together with quantitative positive-head vs negative-tail cancellation diagnostics.

STRICT FIREWALL:
- Uses ZERO assumptions on Riemann zeta zeros and NEVER imports zeta / xi / zetazero.
- Encloses every integral (Schur cusp envelope, block-Hankel Galerkin matrix entries
  of H_smooth^{(eps)}, and smooth Hilbert-Schmidt squared norm ||H_smooth^{(eps)}||_HS^2)
  rigorously using directed-rounding interval arithmetic (`mpmath.iv`) with 2nd-order
  interval Taylor Jets (`Jet2`), eliminating uncertified quadrature discretization error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Sequence, Tuple

import mpmath as mp
import numpy as np

from canonical_hamiltonian import (
    evaluate_suzuki_canonical_point,
    jordan_c_omega,
    prime_factors_unique,
    suzuki_g_omega_log,
    suzuki_h_omega,
)
from omega_zero_limit import c_omega_mp, suzuki_g_omega_1_log_mp, suzuki_h_omega_1_mp


# ============================================================================
# Part 1: Exact 1st/2nd-Order Interval Taylor Arithmetic (Jet1, Jet2) over mp.iv
# ============================================================================

def _iv_from_frac(f: Fraction) -> mp.iv.mpf:
    return mp.iv.mpf(f.numerator) / mp.iv.mpf(f.denominator)


def _iv_min(x: mp.iv.mpf, y: mp.iv.mpf) -> mp.iv.mpf:
    return mp.iv.mpf([min(mp.mpf(x.a), mp.mpf(y.a)), min(mp.mpf(x.b), mp.mpf(y.b))])


def _iv_max(x: mp.iv.mpf, y: mp.iv.mpf) -> mp.iv.mpf:
    return mp.iv.mpf([max(mp.mpf(x.a), mp.mpf(y.a)), max(mp.mpf(x.b), mp.mpf(y.b))])


def _iv_clamp_nonneg(x: mp.iv.mpf) -> mp.iv.mpf:
    return mp.iv.mpf([max(mp.mpf(0), mp.mpf(x.a)), max(mp.mpf(0), mp.mpf(x.b))])


def _iv_clamp_sym(x: mp.iv.mpf, bound: mp.mpf | mp.iv.mpf) -> mp.iv.mpf:
    """Intersect interval x with rigorous symmetric mathematical envelope [-bound, +bound]."""
    b_mp = abs(mp.mpf(bound.b)) if isinstance(bound, mp.iv.mpf) else abs(mp.mpf(bound))
    lo = max(-b_mp, mp.mpf(x.a))
    hi = min(b_mp, mp.mpf(x.b))
    if lo > hi:
        return mp.iv.mpf([-b_mp, b_mp])
    return mp.iv.mpf([lo, hi])


def _iv_expm1(x: mp.iv.mpf) -> mp.iv.mpf:
    """Rigorous mp.iv enclosure of exp(x) - 1, cancellation-free near x = 0."""
    x = mp.iv.mpf(x)
    hi_abs = max(abs(x.a), abs(x.b))
    if float(hi_abs.b) < 0.1:
        n_terms = 22
        acc = mp.iv.mpf(0)
        xp = x
        fact = mp.iv.mpf(1)
        for k in range(1, n_terms + 1):
            fact *= k
            acc += xp / fact
            xp *= x
        fact *= n_terms + 1
        rem = (hi_abs ** (n_terms + 1)) / fact / (1 - hi_abs / (n_terms + 2))
        return acc + mp.iv.mpf([-rem.b, rem.b])
    return mp.iv.exp(x) - 1


def _iv_expm1_jet1(x0: mp.iv.mpf, x1: mp.iv.mpf) -> Tuple[mp.iv.mpf, mp.iv.mpf]:
    """Return (exp(x)-1, exp(x)*x') as mp.iv intervals."""
    ex = mp.iv.exp(x0)
    val = _iv_expm1(x0)
    return val, ex * x1


def _iv_expm1_jet2(
    x0: mp.iv.mpf, x1: mp.iv.mpf, x2: mp.iv.mpf
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """Return (exp(x)-1, (exp(x))', (exp(x))''/2) as mp.iv intervals."""
    ex = mp.iv.exp(x0)
    val = _iv_expm1(x0)
    d1 = ex * x1
    d2 = ex * (x2 + mp.iv.mpf("0.5") * x1 * x1)
    return val, d1, d2


def _jet2_add(
    u: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf],
    v: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf],
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    return u[0] + v[0], u[1] + v[1], u[2] + v[2]


def _jet2_sub(
    u: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf],
    v: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf],
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    return u[0] - v[0], u[1] - v[1], u[2] - v[2]


def _jet2_mul(
    u: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf],
    v: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf],
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    return (
        u[0] * v[0],
        u[0] * v[1] + u[1] * v[0],
        u[0] * v[2] + u[1] * v[1] + u[2] * v[0],
    )


def _jet2_scale(
    c: mp.iv.mpf, u: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    return c * u[0], c * u[1], c * u[2]


def _jet2_exp(
    u: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    e0 = mp.iv.exp(u[0])
    return e0, e0 * u[1], e0 * (u[2] + mp.iv.mpf("0.5") * u[1] * u[1])


def _jet2_power(
    u: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf], alpha: mp.iv.mpf
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """Compute u(s)^alpha as a 2nd-order Taylor Jet (requires u[0].a > 0)."""
    am1 = alpha - 1
    am2 = alpha - 2
    p0 = mp.iv.power(u[0], alpha)
    pm1 = mp.iv.power(u[0], am1)
    pm2 = mp.iv.power(u[0], am2)
    d1 = alpha * pm1 * u[1]
    d2 = alpha * pm1 * u[2] + mp.iv.mpf("0.5") * alpha * am1 * pm2 * (u[1] * u[1])
    return p0, d1, d2


def _jet1_mul(
    u: Tuple[mp.iv.mpf, mp.iv.mpf], v: Tuple[mp.iv.mpf, mp.iv.mpf]
) -> Tuple[mp.iv.mpf, mp.iv.mpf]:
    return u[0] * v[0], u[0] * v[1] + u[1] * v[0]


def _jet1_exp(u: Tuple[mp.iv.mpf, mp.iv.mpf]) -> Tuple[mp.iv.mpf, mp.iv.mpf]:
    e0 = mp.iv.exp(u[0])
    return e0, e0 * u[1]


def _jet1_power(
    u: Tuple[mp.iv.mpf, mp.iv.mpf], alpha: mp.iv.mpf
) -> Tuple[mp.iv.mpf, mp.iv.mpf]:
    p0 = mp.iv.power(u[0], alpha)
    p1 = alpha * mp.iv.power(u[0], alpha - 1) * u[1]
    return p0, p1


# ============================================================================
# Part 2: Exact mp.iv Enclosure of Suzuki Arithmetic Kernel & Derivatives
# ============================================================================

@dataclass
class IvKernelParams:
    omega_iv: mp.iv.mpf
    pref_iv: mp.iv.mpf
    B_pw_iv: mp.iv.mpf
    c_norm_iv: List[mp.iv.mpf]  # c_omega(n) / sqrt(n) for n = 1..max_n
    ln_n_iv: List[mp.iv.mpf]    # ln(n) for n = 1..max_n


def _c_omega_iv(n: int, omega_iv: mp.iv.mpf) -> mp.iv.mpf:
    """Rigorous mp.iv enclosure of Jordan totient c_omega(n) with zero zeta calls."""
    if n < 1:
        return mp.iv.mpf(0)
    if n == 1:
        return mp.iv.mpf(1)
    val = mp.iv.power(mp.iv.mpf(n), omega_iv)
    for p in prime_factors_unique(n):
        val *= -_iv_expm1(-2 * omega_iv * mp.iv.log(mp.iv.mpf(p)))
    return val


def make_iv_kernel_params(omega_str: str, max_n: int) -> IvKernelParams:
    w_iv = mp.iv.mpf(omega_str)
    pref_iv = 2 * (mp.iv.pi ** w_iv) / mp.iv.gamma(w_iv)
    p_iv = mp.iv.mpf("1.5") - w_iv
    B_pw_iv = mp.iv.gamma(p_iv) * mp.iv.gamma(w_iv) / mp.iv.gamma(mp.iv.mpf("1.5"))
    c_norm_iv = [_c_omega_iv(n, w_iv) / mp.iv.sqrt(mp.iv.mpf(n)) for n in range(1, max_n + 1)]
    ln_n_iv = [mp.iv.log(mp.iv.mpf(n)) for n in range(1, max_n + 1)]
    return IvKernelParams(
        omega_iv=w_iv,
        pref_iv=pref_iv,
        B_pw_iv=B_pw_iv,
        c_norm_iv=c_norm_iv,
        ln_n_iv=ln_n_iv,
    )


def _beta_tail_iv(
    z_iv: mp.iv.mpf, w_iv: mp.iv.mpf, params: IvKernelParams, tol: float = 1e-16
) -> mp.iv.mpf:
    """
    Rigorous mp.iv enclosure of beta(z; 3/2 - omega, omega) for 0 < z = 1 - w < 1,
    0 < omega < 1/2, using adaptive convergent series with explicit tail remainder.
    """
    omega_iv = params.omega_iv
    p_iv = mp.iv.mpf("1.5") - omega_iv
    if float(w_iv.b) <= 0.55:
        alpha = p_iv - 1  # in (0, 1/2)
        total_sub = mp.iv.mpf(0)
        ck = alpha
        w_pow = mp.iv.power(w_iv, omega_iv) * w_iv
        w_hi = mp.iv.mpf(w_iv.b)
        max_k = 100
        for k in range(1, max_k + 1):
            total_sub += ck * w_pow / (k + omega_iv)
            ck = ck * (k - alpha) / (k + 1)
            w_pow *= w_iv
            if k >= 10:
                rem_hi = (
                    ck.b
                    * mp.iv.power(w_hi, k + 1 + mp.iv.mpf(omega_iv.a))
                    / ((k + 1 + mp.iv.mpf(omega_iv.a)) * (1 - w_hi))
                )
                if float(rem_hi.b) <= tol:
                    return (
                        mp.iv.power(w_iv, omega_iv) / omega_iv
                        - total_sub
                        - mp.iv.mpf([0, rem_hi.b])
                    )
        rem_hi = (
            ck.b
            * mp.iv.power(w_hi, max_k + 1 + mp.iv.mpf(omega_iv.a))
            / ((max_k + 1 + mp.iv.mpf(omega_iv.a)) * (1 - w_hi))
        )
        return (
            mp.iv.power(w_iv, omega_iv) / omega_iv
            - total_sub
            - mp.iv.mpf([0, rem_hi.b])
        )

    # z < 0.55 branch: B(p, omega) - int_0^z t^{p-1} (1-t)^{omega-1} dt
    sub_int = mp.iv.mpf(0)
    dk = mp.iv.mpf(1)
    z_pow = mp.iv.power(z_iv, p_iv)
    z_hi = mp.iv.mpf(z_iv.b)
    max_k = 100
    for k in range(max_k + 1):
        sub_int += dk * z_pow / (k + p_iv)
        dk = dk * (k + 1 - omega_iv) / (k + 1)
        z_pow *= z_iv
        if k >= 10:
            rem_hi = (
                dk.b
                * mp.iv.power(z_hi, k + 1 + mp.iv.mpf(p_iv.a))
                / ((k + 1 + mp.iv.mpf(p_iv.a)) * (1 - z_hi))
            )
            if float(rem_hi.b) <= tol:
                return params.B_pw_iv - (sub_int + mp.iv.mpf([0, rem_hi.b]))
    rem_hi = (
        dk.b
        * mp.iv.power(z_hi, max_k + 1 + mp.iv.mpf(p_iv.a))
        / ((max_k + 1 + mp.iv.mpf(p_iv.a)) * (1 - z_hi))
    )
    return params.B_pw_iv - (sub_int + mp.iv.mpf([0, rem_hi.b]))


def g_tilde_jet2(
    sig_iv: mp.iv.mpf, params: IvKernelParams, need_derivs: bool = True
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """
    Rigorous 2nd-order Taylor Jet (val, d1, d2 = d''/2) of
        g_tilde_omega(sig) = exp(-sig/2) * g_omega(exp(-sig))
    for sig_iv strictly > 0.
    Uses exact FTC derivative d/dsig beta(e^{-2*sig}; 3/2 - w, w) = 2 * e^{-(3-2w)sig} * (1-e^{-2sig})^{w-1}.
    """
    w_iv = params.omega_iv
    two_sig = (2 * sig_iv, mp.iv.mpf(2), mp.iv.mpf(0))
    neg_two_sig = (-2 * sig_iv, mp.iv.mpf(-2), mp.iv.mpf(0))
    omz_0, omz_1, omz_2 = _iv_expm1_jet2(*neg_two_sig)
    w_jet = (-omz_0, -omz_1, -omz_2)
    z_iv = mp.iv.exp(-2 * sig_iv)

    b0 = _beta_tail_iv(z_iv, w_jet[0], params)
    if not need_derivs:
        t1_0 = mp.iv.exp(-(mp.iv.mpf("2.5") - w_iv) * sig_iv) * mp.iv.power(w_jet[0], w_iv - 1)
        t2_0 = w_iv * mp.iv.exp((mp.iv.mpf("0.5") - w_iv) * sig_iv) * b0
        return params.pref_iv * (t1_0 - t2_0), mp.iv.mpf(0), mp.iv.mpf(0)

    # First derivative of beta via Jet1:
    db_exp = _jet1_exp((-(3 - 2 * w_iv) * sig_iv, -(3 - 2 * w_iv)))
    db_pow = _jet1_power((w_jet[0], w_jet[1]), w_iv - 1)
    db_j1 = _jet1_mul(db_exp, db_pow)
    beta_jet = (b0, 2 * db_j1[0], db_j1[1])  # d2 = (2 * db_j1[1]) / 2 = db_j1[1]

    exp1_jet = _jet2_exp((-(mp.iv.mpf("2.5") - w_iv) * sig_iv, -(mp.iv.mpf("2.5") - w_iv), mp.iv.mpf(0)))
    pow1_jet = _jet2_power(w_jet, w_iv - 1)
    term1_jet = _jet2_mul(exp1_jet, pow1_jet)

    exp2_jet = _jet2_exp(((mp.iv.mpf("0.5") - w_iv) * sig_iv, mp.iv.mpf("0.5") - w_iv, mp.iv.mpf(0)))
    term2_jet = _jet2_scale(w_iv, _jet2_mul(exp2_jet, beta_jet))

    return _jet2_scale(params.pref_iv, _jet2_sub(term1_jet, term2_jet))


# ============================================================================
# Part 3: Exact Rational Polynomial Convolution K_{alpha, beta}(tau)
# ============================================================================

def _poly_mul(a: List[Fraction], b: List[Fraction]) -> List[Fraction]:
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i + j] += ai * bj
    return out


def _legendre_shifted_poly(deg: int) -> List[Fraction]:
    """Return polynomial coefficients of P_deg(2*u - 1) on [0, 1]."""
    if deg == 0:
        return [Fraction(1)]
    if deg == 1:
        return [Fraction(-1), Fraction(2)]
    p_prev = [Fraction(1)]
    p_curr = [Fraction(-1), Fraction(2)]
    two_u_m1 = [Fraction(-1), Fraction(2)]
    for k in range(1, deg):
        # (k+1) P_{k+1}(x) = (2k+1) x P_k(x) - k P_{k-1}(x)
        term1 = [Fraction(2 * k + 1) * c for c in _poly_mul(two_u_m1, p_curr)]
        term2 = [Fraction(k) * c for c in p_prev] + [Fraction(0)] * (len(term1) - len(p_prev))
        p_next = [(t1 - t2) / (k + 1) for t1, t2 in zip(term1, term2)]
        p_prev, p_curr = p_curr, p_next
    return p_curr


def _build_exact_kernel_conv_polys(
    p_deg: int,
) -> Dict[Tuple[int, int], Tuple[List[mp.iv.mpf], List[mp.iv.mpf]]]:
    """
    For 0 <= alpha <= beta <= p_deg, compute exact polynomial representations of:
        Phi_{alpha,beta}(tau) = sqrt((2*alpha+1)*(2*beta+1))
            * int_{max(0, tau-1)}^{min(1, tau)} P_alpha(2*xi - 1) P_beta(2*(tau - xi) - 1) dxi
    on tau in [0, 1] (in powers of tau) and on tau in [1, 2] (in powers of tau_bar = 2 - tau,
    using Phi(2 - tau_bar) = (-1)^{alpha+beta} Phi(tau_bar)).
    """
    polys = [_legendre_shifted_poly(deg) for deg in range(p_deg + 1)]
    conv_table: Dict[Tuple[int, int], Tuple[List[mp.iv.mpf], List[mp.iv.mpf]]] = {}

    for alpha in range(p_deg + 1):
        pa = polys[alpha]
        for beta in range(alpha, p_deg + 1):
            pb = polys[beta]
            # Expand P_beta(2*(tau - xi) - 1) = sum_r b_r (tau - xi)^r
            # Collect coefficient of tau^m in int_0^tau P_alpha(2*xi-1) * P_beta(2*(tau-xi)-1) dxi:
            max_deg = alpha + beta + 1
            coeffs_frac = [Fraction(0)] * (max_deg + 1)
            for i, ai in enumerate(pa):
                for j, bj in enumerate(pb):
                    # int_0^tau xi^i * (tau - xi)^j dxi = tau^{i+j+1} * B(i+1, j+1)
                    # where B(i+1, j+1) = i! j! / (i+j+1)!
                    beta_ij = Fraction(
                        math.factorial(i) * math.factorial(j),
                        math.factorial(i + j + 1),
                    )
                    coeffs_frac[i + j + 1] += ai * bj * beta_ij

            scale = mp.iv.sqrt(mp.iv.mpf((2 * alpha + 1) * (2 * beta + 1)))
            sign = 1 if (alpha + beta) % 2 == 0 else -1
            c_left = [scale * _iv_from_frac(c) for c in coeffs_frac]
            c_right = [sign * c for c in c_left]
            conv_table[(alpha, beta)] = (c_left, c_right)
    return conv_table


def _gl4_nodes_weights_iv() -> Tuple[List[mp.iv.mpf], List[mp.iv.mpf]]:
    """Exact closed-form 4-point Gauss-Legendre nodes and weights on [-1, 1] in mp.iv."""
    r30 = mp.iv.sqrt(mp.iv.mpf(30))
    r65 = mp.iv.sqrt(mp.iv.mpf(6) / mp.iv.mpf(5))
    x_inner = mp.iv.sqrt((3 - 2 * r65) / 7)
    x_outer = mp.iv.sqrt((3 + 2 * r65) / 7)
    w_inner = (18 + r30) / 36
    w_outer = (18 - r30) / 36
    return [-x_outer, -x_inner, x_inner, x_outer], [w_outer, w_inner, w_inner, w_outer]


def _gl5_nodes_weights_iv() -> Tuple[List[mp.iv.mpf], List[mp.iv.mpf]]:
    """Exact closed-form 5-point Gauss-Legendre nodes and weights on [-1, 1] in mp.iv (exact deg <= 9)."""
    r70 = mp.iv.sqrt(mp.iv.mpf(70))
    r10_7 = 2 * mp.iv.sqrt(mp.iv.mpf(10) / mp.iv.mpf(7))
    x_inner = mp.iv.sqrt(5 - r10_7) / 3
    x_outer = mp.iv.sqrt(5 + r10_7) / 3
    w_0 = mp.iv.mpf(128) / mp.iv.mpf(225)
    w_inner = (322 + 13 * r70) / 900
    w_outer = (322 - 13 * r70) / 900
    return [-x_outer, -x_inner, mp.iv.mpf(0), x_inner, x_outer], [w_outer, w_inner, w_0, w_inner, w_outer]


def _eval_poly_iv(coeffs: List[mp.iv.mpf], tau_iv: mp.iv.mpf) -> mp.iv.mpf:
    """Evaluate sum_k c_k tau^k cleanly in mp.iv via Horner's rule."""
    val = mp.iv.mpf(0)
    for c in reversed(coeffs):
        val = val * tau_iv + c
    return val


def _eval_poly_jet2_tau(
    coeffs: List[mp.iv.mpf], tau_iv: mp.iv.mpf, dtau_ds: mp.iv.mpf
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """Evaluate sum_k c_k tau^k as a Jet2 with respect to s where dtau/ds = dtau_ds."""
    val = mp.iv.mpf(0)
    d1_tau = mp.iv.mpf(0)
    d2_tau = mp.iv.mpf(0)
    # Horner for P(tau), P'(tau), P''(tau)/2
    for c in reversed(coeffs):
        d2_tau = d2_tau * tau_iv + d1_tau
        d1_tau = d1_tau * tau_iv + val
        val = val * tau_iv + c
    # Chain rule: d/ds = dtau_ds * d/dtau, (1/2) d^2/ds^2 = dtau_ds^2 * (1/2) d^2/dtau^2
    return val, dtau_ds * d1_tau, (dtau_ds * dtau_ds) * d2_tau


# ============================================================================
# Part 4: Certified 3-Term Split in mp.iv (Zero Uncertified Quadrature Error)
# ============================================================================

@dataclass
class ContractionCertificateIV:
    a: float
    omega: float
    eps: float
    n_cells: int
    poly_deg: int
    matrix_dim: int
    schur_cusp_iv: Tuple[float, float]
    galerkin_op_norm_iv: Tuple[float, float]
    hs_smooth_sq_iv: Tuple[float, float]
    galerkin_frob_sq_iv: Tuple[float, float]
    hs_tail_iv: Tuple[float, float]
    op_norm_upper_iv: float
    margin_below_one_iv: float
    is_certified_lt_one: bool
    empirical_galerkin_norm: float
    empirical_consistent: bool


def _partition_breakpoints_iv(
    interior_bps: Sequence[mp.iv.mpf],
    lo_iv: mp.iv.mpf,
    hi_iv: mp.iv.mpf,
) -> List[Tuple[str, mp.iv.mpf, mp.iv.mpf]]:
    """
    Partition an interval [lo_iv, hi_iv] rigorously in mp.mpf arithmetic into:
      - ("boundary", z_lo, z_hi): outer domain boundary uncertainty intervals (from lo_iv/hi_iv
        with nonzero width, possibly merged with adjacent interior breakpoints), where active
        integration length lies in [0, 1] * (z_hi - z_lo);
      - ("corner", z_lo, z_hi): tiny interior non-C^2 interval hulls enclosing merged interior
        breakpoints (width ~ 10^-34, integrated conservatively without Taylor Jet2 remainder);
      - ("smooth", p0, p1): open C^infinity subintervals strictly between breakpoint/boundary hulls
        (guaranteed in mp.mpf not to straddle any breakpoint or outer boundary uncertainty).
    """
    lo_a, lo_b = mp.mpf(lo_iv.a), mp.mpf(lo_iv.b)
    hi_a, hi_b = mp.mpf(hi_iv.a), mp.mpf(hi_iv.b)
    if lo_a >= hi_b:
        return []

    active: List[Tuple[mp.iv.mpf, bool]] = []
    if lo_a < lo_b:
        active.append((mp.iv.mpf([lo_a, min(hi_b, lo_b)]), True))
    if hi_a < hi_b:
        active.append((mp.iv.mpf([max(lo_a, hi_a), hi_b]), True))
    for bp in interior_bps:
        if mp.mpf(bp.b) >= lo_a and mp.mpf(bp.a) <= hi_b:
            clipped = mp.iv.mpf([max(lo_a, mp.mpf(bp.a)), min(hi_b, mp.mpf(bp.b))])
            active.append((clipped, False))

    if not active:
        return [("smooth", mp.iv.mpf(lo_a), mp.iv.mpf(hi_b))]

    active.sort(key=lambda item: mp.mpf(item[0].a))
    merged: List[Tuple[mp.iv.mpf, bool]] = [active[0]]
    for bp, is_bnd in active[1:]:
        prev_iv, prev_bnd = merged[-1]
        if mp.mpf(bp.a) <= mp.mpf(prev_iv.b):
            merged[-1] = (
                mp.iv.mpf(
                    [
                        min(mp.mpf(prev_iv.a), mp.mpf(bp.a)),
                        max(mp.mpf(prev_iv.b), mp.mpf(bp.b)),
                    ]
                ),
                prev_bnd or is_bnd,
            )
        else:
            merged.append((bp, is_bnd))

    segments: List[Tuple[str, mp.iv.mpf, mp.iv.mpf]] = []
    cur = lo_a
    for z, is_bnd in merged:
        za = mp.mpf(z.a)
        zb = mp.mpf(z.b)
        if cur < za:
            segments.append(("smooth", mp.iv.mpf(cur), mp.iv.mpf(za)))
        if za < zb:
            kind = "boundary" if is_bnd else "corner"
            segments.append((kind, mp.iv.mpf(za), mp.iv.mpf(zb)))
        cur = max(cur, zb)
    if cur < hi_b:
        segments.append(("smooth", mp.iv.mpf(cur), mp.iv.mpf(hi_b)))
    return segments


def _eval_taylor2_ramp_monotone_iv(
    sig_iv: mp.iv.mpf,
    eps_iv: mp.iv.mpf,
    f_jet2_eps: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf],
    need_derivs: bool,
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """
    Evaluate C^2 Taylor ramp T_2(sig) = f0 + f1*(sig - eps) + f2*(sig - eps)^2
    (remember Jet2 stores f2 = f''(eps)/2) on sig in [0, eps].
    Since f'(eps) < 0 and f''(eps) > 0, T_2'(d) = f1 + 2*f2*d <= 0 on d in [-eps, 0],
    making T_2 strictly monotone decreasing on [-eps, 0] for dependency-free enclosure.
    """
    f0, f1, f2 = f_jet2_eps
    d_iv = sig_iv - eps_iv
    d_a = mp.iv.mpf(d_iv.a)
    d_b = mp.iv.mpf(d_iv.b)
    # Check monotonicity T_2'(d) <= 0 on [d_a, d_b] (requires f2 >= 0 so d_b attains max of T_2')
    if mp.mpf(f2.a) >= 0 and mp.mpf((f1 + 2 * f2 * d_b).b) <= 0:
        v_lo = f0 + f1 * d_b + f2 * (d_b * d_b)
        v_hi = f0 + f1 * d_a + f2 * (d_a * d_a)
        val = mp.iv.mpf([min(mp.mpf(v_lo.a), mp.mpf(v_hi.a)), max(mp.mpf(v_lo.b), mp.mpf(v_hi.b))])
    else:
        val = f0 + f1 * d_iv + f2 * (d_iv * d_iv)
    if not need_derivs:
        z0 = mp.iv.mpf(0)
        return val, z0, z0
    d1_lo = f1 + 2 * f2 * d_a
    d1_hi = f1 + 2 * f2 * d_b
    d1 = mp.iv.mpf([min(mp.mpf(d1_lo.a), mp.mpf(d1_hi.a)), max(mp.mpf(d1_lo.b), mp.mpf(d1_hi.b))])
    return val, d1, f2


def _enclose_kappa_smooth_branch_jet2(
    n: int,
    s_iv: mp.iv.mpf,
    eps_iv: mp.iv.mpf,
    f_at_eps_iv: mp.iv.mpf,
    params: IvKernelParams,
    need_derivs: bool = True,
    f_jet2_eps: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf] | None = None,
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """
    Rigorous Jet2 enclosure of smoothed n-th branch:
      - If sig in (0, eps): quadratic ramp (2u - u^2)*f_n(eps) when f_jet2_eps is None,
        or C^2 Taylor ramp T_2(sig) when f_jet2_eps = (f0, f1, f2) is supplied.
      - If sig >= eps: exact f_n(sig) = (c_omega(n)/sqrt(n)) * g_tilde_omega(sig).
    """
    ln_n = params.ln_n_iv[n - 1]
    bp_eps = ln_n + eps_iv
    c_n = params.c_norm_iv[n - 1]
    s_a, s_b = mp.mpf(s_iv.a), mp.mpf(s_iv.b)
    z0 = mp.iv.mpf(0)

    if s_b <= mp.mpf(ln_n.a):
        return z0, z0, z0
    if s_a >= mp.mpf(ln_n.b) and s_b <= mp.mpf(bp_eps.a):
        sig_iv = _iv_clamp_nonneg(s_iv - ln_n)
        if f_jet2_eps is not None:
            return _eval_taylor2_ramp_monotone_iv(sig_iv, eps_iv, f_jet2_eps, need_derivs)
        u_iv = _iv_min(sig_iv / eps_iv, mp.iv.mpf(1))
        val = (2 * u_iv - u_iv * u_iv) * f_at_eps_iv
        if not need_derivs:
            return val, z0, z0
        d1 = (2 - 2 * u_iv) / eps_iv * f_at_eps_iv
        d2 = (-1 / (eps_iv * eps_iv)) * f_at_eps_iv
        return val, d1, d2
    if s_a >= mp.mpf(bp_eps.b):
        sig_iv = s_iv - ln_n
        gt_jet = g_tilde_jet2(sig_iv, params, need_derivs=need_derivs)
        return _jet2_scale(c_n, gt_jet)

    if need_derivs:
        raise RuntimeError(
            f"Jet2 requested across non-C^2 breakpoint at n={n}: s_iv=[{s_a}, {s_b}], ln_n=[{ln_n.a}, {ln_n.b}], bp_eps=[{bp_eps.a}, {bp_eps.b}]"
        )

    # Value-only enclosure across breakpoint zone (e.g. width ~ 10^-34)
    sig_iv = s_iv - ln_n
    sig_a = mp.mpf(sig_iv.a)
    sig_b = mp.mpf(sig_iv.b)
    eps_a = mp.mpf(eps_iv.a)
    eps_b = mp.mpf(eps_iv.b)
    val_lo: mp.mpf | None = None
    val_hi: mp.mpf | None = None

    def _absorb(iv_part: mp.iv.mpf) -> None:
        nonlocal val_lo, val_hi
        pa, pb = mp.mpf(iv_part.a), mp.mpf(iv_part.b)
        val_lo = pa if val_lo is None else min(val_lo, pa)
        val_hi = pb if val_hi is None else max(val_hi, pb)

    if sig_a <= 0:
        _absorb(z0)
    if sig_b > 0 and sig_a < eps_b:
        r_lo = max(mp.mpf(0), sig_a)
        r_hi = min(sig_b, eps_b)
        if r_lo <= r_hi:
            if f_jet2_eps is not None:
                _absorb(_eval_taylor2_ramp_monotone_iv(mp.iv.mpf([r_lo, r_hi]), eps_iv, f_jet2_eps, False)[0])
            else:
                u_sub = mp.iv.mpf([r_lo, r_hi]) / eps_iv
                _absorb((2 * u_sub - u_sub * u_sub) * f_at_eps_iv)
    if sig_b >= eps_a:
        t_lo = max(sig_a, eps_a)
        t_hi = sig_b
        if t_lo <= t_hi:
            gt0 = g_tilde_jet2(mp.iv.mpf([t_lo, t_hi]), params, need_derivs=False)[0]
            _absorb(c_n * gt0)

    assert val_lo is not None and val_hi is not None
    return mp.iv.mpf([val_lo, val_hi]), z0, z0


def _enclose_kappa_smooth_jet2(
    s_iv: mp.iv.mpf,
    max_n: int,
    eps_iv: mp.iv.mpf,
    f_at_eps_list: List[mp.iv.mpf],
    params: IvKernelParams,
    need_derivs: bool = True,
    f_jet2_eps_list: List[Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]] | None = None,
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    z0 = mp.iv.mpf(0)
    acc = (z0, z0, z0)
    s_b = mp.mpf(s_iv.b)
    for n in range(1, max_n + 1):
        if s_b <= mp.mpf(params.ln_n_iv[n - 1].a):
            break
        br = _enclose_kappa_smooth_branch_jet2(
            n,
            s_iv,
            eps_iv,
            f_at_eps_list[n - 1],
            params,
            need_derivs=need_derivs,
            f_jet2_eps=(f_jet2_eps_list[n - 1] if f_jet2_eps_list is not None else None),
        )
        acc = _jet2_add(acc, br)
    return acc


def _enclose_cusp_schur_iv(
    L_iv: mp.iv.mpf,
    eps_iv: mp.iv.mpf,
    max_n: int,
    f_at_eps_list: List[mp.iv.mpf],
    params: IvKernelParams,
    f_jet2_eps_list: List[Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]] | None = None,
) -> mp.iv.mpf:
    """
    Rigorous mp.iv upper/lower enclosure of
        sum_{n=1}^{max_n} int_{ln n}^{min(2L, ln n + eps)} |kappa_{cusp,n}(s)| ds
    where kappa_{cusp,n}(ln n + sig) = f_n(sig) - r_n(sig) on 0 < sig < eps.
    """
    w_iv = params.omega_iv
    delta_iv = _iv_min(mp.iv.mpf("1e-18"), eps_iv)
    total_schur = mp.iv.mpf(0)
    two_L = 2 * L_iv

    c_delta_fac = (
        params.pref_iv
        * (
            mp.iv.exp(2 * (1 - w_iv) * delta_iv)
            * mp.iv.power(mp.iv.mpf(2), w_iv - 1)
            * mp.iv.power(delta_iv, w_iv)
            / w_iv
            + mp.iv.exp((mp.iv.mpf("0.5") - w_iv) * delta_iv)
            * mp.iv.power(mp.iv.mpf(2), w_iv)
            * mp.iv.power(delta_iv, w_iv + 1)
            / (w_iv + 1)
        )
    )

    for n in range(1, max_n + 1):
        ln_n = params.ln_n_iv[n - 1]
        if mp.mpf(ln_n.a) >= mp.mpf(two_L.b):
            continue
        c_n = params.c_norm_iv[n - 1]
        sig_hi = _iv_min(two_L - ln_n, eps_iv)
        if mp.mpf(sig_hi.b) <= 0:
            continue

        # Analytic head on (0, min(delta, sig_hi))
        d_cap = _iv_clamp_nonneg(_iv_min(delta_iv, sig_hi))
        if f_jet2_eps_list is not None:
            r_head_iv = _eval_taylor2_ramp_monotone_iv(
                mp.iv.mpf([0, mp.mpf(d_cap.b)]), eps_iv, f_jet2_eps_list[n - 1], False
            )[0]
            ramp_cap = max(abs(mp.mpf(r_head_iv.a)), abs(mp.mpf(r_head_iv.b)))
        else:
            u_cap = d_cap / eps_iv
            ramp_cap = abs((2 * u_cap - u_cap * u_cap) * f_at_eps_list[n - 1])
        head_ub = c_n * c_delta_fac + d_cap * ramp_cap
        branch_int = mp.iv.mpf([0, head_ub.b])

        delta_split = mp.mpf(delta_iv.b)
        if mp.mpf(sig_hi.b) > delta_split:
            def _cusp_jet2(x_iv: mp.iv.mpf, need_d: bool) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
                gt_j = _jet2_scale(c_n, g_tilde_jet2(x_iv, params, need_derivs=need_d))
                if f_jet2_eps_list is not None:
                    rj = _eval_taylor2_ramp_monotone_iv(x_iv, eps_iv, f_jet2_eps_list[n - 1], need_d)
                    return gt_j[0] - rj[0], gt_j[1] - rj[1], gt_j[2] - rj[2]
                u_j = x_iv / eps_iv
                r0 = (2 * u_j - u_j * u_j) * f_at_eps_list[n - 1]
                if not need_d:
                    return gt_j[0] - r0, mp.iv.mpf(0), mp.iv.mpf(0)
                r1 = ((2 - 2 * u_j) / eps_iv) * f_at_eps_list[n - 1]
                r2 = (-1 / (eps_iv * eps_iv)) * f_at_eps_list[n - 1]
                return gt_j[0] - r0, gt_j[1] - r1, gt_j[2] - r2

            sig_lo_a = mp.mpf(sig_hi.a)
            if sig_lo_a <= delta_split:
                # sig_hi straddles delta_split: remainder [delta_split, sig_hi] has length in [0, sig_hi.b - delta_split]
                hull_iv = mp.iv.mpf([delta_split, mp.mpf(sig_hi.b)])
                ds_ub = mp.mpf(sig_hi.b) - delta_split
                f_h = _cusp_jet2(hull_iv, False)[0]
                abs_max = max(abs(mp.mpf(f_h.a)), abs(mp.mpf(f_h.b)))
                branch_int += mp.iv.mpf([0, (mp.iv.mpf(ds_ub) * abs_max).b])
            else:
                ratio = mp.mpf("1.015")
                grid_pts: List[mp.iv.mpf] = [mp.iv.mpf(delta_split)]
                cur = delta_split
                while True:
                    nxt = cur * ratio
                    nxt_iv = mp.iv.mpf(nxt)
                    if mp.mpf(nxt_iv.b) >= sig_lo_a:
                        break
                    if mp.mpf(nxt_iv.a) <= mp.mpf(grid_pts[-1].b):
                        break
                    grid_pts.append(nxt_iv)
                    cur = nxt
                grid_pts.append(sig_hi)

                for s0_iv, s1_iv in zip(grid_pts[:-1], grid_pts[1:]):
                    ds_iv = _iv_clamp_nonneg(s1_iv - s0_iv)
                    if mp.mpf(ds_iv.b) <= 0:
                        continue
                    mid_iv = mp.iv.mpf("0.5") * (s0_iv + s1_iv)
                    hull_iv = mp.iv.mpf([min(mp.mpf(s0_iv.a), mp.mpf(s1_iv.a)), max(mp.mpf(s0_iv.b), mp.mpf(s1_iv.b))])

                    f_hull = _cusp_jet2(hull_iv, True)
                    if mp.mpf(f_hull[0].a) >= 0:
                        f_mid = _cusp_jet2(mid_iv, False)[0]
                        panel_iv = ds_iv * f_mid + (ds_iv ** 3 / 12) * f_hull[2]
                        branch_int += _iv_clamp_nonneg(panel_iv)
                    elif mp.mpf(f_hull[0].b) <= 0:
                        f_mid = _cusp_jet2(mid_iv, False)[0]
                        panel_iv = -(ds_iv * f_mid + (ds_iv ** 3 / 12) * f_hull[2])
                        branch_int += _iv_clamp_nonneg(panel_iv)
                    else:
                        abs_max = max(abs(mp.mpf(f_hull[0].a)), abs(mp.mpf(f_hull[0].b)))
                        branch_int += mp.iv.mpf([0, (ds_iv * abs_max).b])

        total_schur += branch_int
    return total_schur


def _enclose_hs_smooth_sq_iv(
    L_iv: mp.iv.mpf,
    eps_iv: mp.iv.mpf,
    max_n: int,
    f_at_eps_list: List[mp.iv.mpf],
    params: IvKernelParams,
) -> mp.iv.mpf:
    """
    Rigorous mp.iv enclosure of
        ||H_smooth^{(eps)}||_HS^2 = int_0^{2L} (2L - s) * kappa_smooth(s)^2 ds
    strictly partitioned at all breakpoints ln(n) and ln(n) + eps in mp.mpf arithmetic.
    """
    two_L = 2 * L_iv
    interior_bps: List[mp.iv.mpf] = []
    for n in range(1, max_n + 1):
        ln_n = params.ln_n_iv[n - 1]
        interior_bps.append(ln_n)
        interior_bps.append(ln_n + eps_iv)

    segments = _partition_breakpoints_iv(interior_bps, mp.iv.mpf(0), two_L)
    total_hs = mp.iv.mpf(0)

    for seg_kind, b0, b1 in segments:
        span_iv = b1 - b0
        if mp.mpf(span_iv.b) <= 0:
            continue
        if seg_kind in ("corner", "boundary"):
            hull = mp.iv.mpf([b0.a, b1.b])
            k_hull0 = _enclose_kappa_smooth_jet2(hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=False)[0]
            w_hull0 = _iv_clamp_nonneg(two_L - hull)
            span_eff = span_iv * mp.iv.mpf([0, 1]) if seg_kind == "boundary" else span_iv
            total_hs += _iv_clamp_nonneg(span_eff * w_hull0 * (k_hull0 * k_hull0))
            continue

        span_f = float(span_iv.b)
        min_sig_hs: mp.mpf | None = None
        for n in range(1, max_n + 1):
            ln_n = params.ln_n_iv[n - 1]
            bp_eps = ln_n + eps_iv
            if mp.mpf(b0.a) >= mp.mpf(bp_eps.a):
                dist_n = mp.mpf(b0.a) - mp.mpf(ln_n.b)
                if dist_n < mp.mpf("0.06"):
                    min_sig_hs = dist_n if min_sig_hs is None else min(min_sig_hs, dist_n)

        sub_pts: List[mp.iv.mpf] = [b0]
        if (
            min_sig_hs is not None
            and min_sig_hs > 0
            and min_sig_hs < mp.mpf("1e-5")
            and span_f > 2.0 * float(min_sig_hs)
        ):
            cur_sig = min_sig_hs
            ratio = mp.mpf("1.35")
            cap_off = min(mp.mpf(span_iv.a), mp.mpf("1e-3"))
            while True:
                cur_sig = cur_sig * ratio
                off = cur_sig - min_sig_hs
                if off >= cap_off:
                    break
                pt_mid = mp.mpf((b0 + off).mid)
                if mp.mpf(b0.b) < pt_mid < mp.mpf(b1.a) and pt_mid > mp.mpf(sub_pts[-1].b):
                    sub_pts.append(mp.iv.mpf(pt_mid))

        rem_start = sub_pts[-1]
        rem_span_iv = _iv_clamp_nonneg(b1 - rem_start)
        rem_span_f = float(rem_span_iv.b)
        n_sub = max(90, min(260, int(math.ceil(rem_span_f / 0.0012))))
        for j in range(1, n_sub):
            t_frac = mp.iv.mpf(j) / n_sub
            pt_mid = mp.mpf((rem_start + rem_span_iv * (t_frac * t_frac * t_frac)).mid)
            if mp.mpf(b0.b) < pt_mid < mp.mpf(b1.a) and pt_mid > mp.mpf(sub_pts[-1].b):
                sub_pts.append(mp.iv.mpf(pt_mid))
        sub_pts.append(b1)

        for p0, p1 in zip(sub_pts[:-1], sub_pts[1:]):
            ds = _iv_clamp_nonneg(p1 - p0)
            if mp.mpf(ds.b) <= 0:
                continue
            mid = mp.iv.mpf("0.5") * (p0 + p1)
            hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])

            k_hull = _enclose_kappa_smooth_jet2(hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=True)
            k_mid = _enclose_kappa_smooth_jet2(mid, max_n, eps_iv, f_at_eps_list, params, need_derivs=False)

            w_hull = (_iv_clamp_nonneg(two_L - hull), mp.iv.mpf(-1), mp.iv.mpf(0))
            k2_hull = _jet2_mul(k_hull, k_hull)
            integrand_hull = _jet2_mul(w_hull, k2_hull)

            f_mid = _iv_clamp_nonneg(two_L - mid) * (k_mid[0] * k_mid[0])
            panel = ds * f_mid + (ds ** 3 / 12) * integrand_hull[2]
            total_hs += _iv_clamp_nonneg(panel)
    return total_hs


def _build_hankel_row_strip(
    blocks_mid: np.ndarray, n_cells: int, d: int, j_start: int, j_end: int
) -> np.ndarray:
    """Reconstruct exact (j_end - j_start)*d x n_cells*d row strip of H_mid from compact blocks_mid."""
    out = np.zeros(((j_end - j_start) * d, n_cells * d), dtype=float)
    for j_loc, j in enumerate(range(j_start, j_end)):
        r_slice = slice(j_loc * d, (j_loc + 1) * d)
        for k in range(n_cells):
            out[r_slice, k * d : (k + 1) * d] = blocks_mid[j + k]
    return out


def _verify_symm_op_norm_rump_iv(
    H_mid: np.ndarray | None,
    Delta: np.ndarray | None = None,
    delta_inf_override: float | None = None,
    destroy_H_mid: bool = False,
    blocks_mid: np.ndarray | None = None,
    n_cells_hankel: int | None = None,
    d_hankel: int | None = None,
) -> mp.iv.mpf:
    """
    Rigorous upper bound on max_j |lambda_j(H)| for ALL symmetric H in H_mid + [-Delta, Delta],
    using float64 approximate diagonalization Q, d = eigh(H_mid) combined with Higham/Rump's
    deterministic IEEE-754 floating-point matrix rounding error theorem evaluated in mp.iv.
    Accounts explicitly for all O(M * 2^-53) BLAS GEMM and vector-sum rounding terms.
    When `destroy_H_mid=True`, streams strip-chunked Rump bounds (and when `blocks_mid` is
    supplied, frees `H_mid` immediately via `overwrite_a=True` + row-strip Hankel replay).
    """
    if blocks_mid is not None:
        if n_cells_hankel is None or d_hankel is None:
            raise ValueError("Must supply n_cells_hankel and d_hankel with blocks_mid.")
        M = n_cells_hankel * d_hankel
    else:
        assert H_mid is not None
        M = H_mid.shape[0]
    if M == 0:
        return mp.iv.mpf(0)

    if delta_inf_override is not None:
        delta_inf_raw = float(delta_inf_override)
    elif Delta is not None:
        delta_inf_raw = float(np.max(np.sum(Delta, axis=1)))
    else:
        raise ValueError("Must supply either Delta matrix or delta_inf_override.")

    import gc
    from scipy.linalg import eigh as sp_eigh
    gc.collect()
    use_hankel_replay = blocks_mid is not None and destroy_H_mid and M > 512
    if use_hankel_replay:
        assert n_cells_hankel is not None and d_hankel is not None and blocks_mid is not None
        H_work = np.zeros((M, M), dtype=float, order="F")
        for j in range(n_cells_hankel):
            for k in range(n_cells_hankel):
                H_work[j * d_hankel : (j + 1) * d_hankel, k * d_hankel : (k + 1) * d_hankel] = blocks_mid[j + k]
        _, Q = sp_eigh(H_work, driver="evr", overwrite_a=True, check_finite=False)
        del H_work
        gc.collect()
    else:
        assert H_mid is not None
        _, Q = sp_eigh(H_mid, driver="evr", check_finite=False)

    # IEEE-754 binary64 unit roundoff u = 2^-53
    u_ieee = mp.iv.mpf(2) ** (-53)
    gam_f = 2.0 * (M + 4) * (2.0 ** (-53))
    gam_sum_f = 2.0 * (M + 6) * (2.0 ** (-53))
    gam_sum_iv = 1 + mp.iv.mpf(2 * (M + 16)) * u_ieee
    sub_floor = (M + 2) * (2.0 ** (-1074))
    strip = 512 if M > 512 else M
    k_blk = 1024 if M > 1024 else M
    n_k_chunks = (M + k_blk - 1) // k_blk
    k_acc_eps = (1.0 + 4.0 * n_k_chunks * (2.0 ** (-53)))

    if destroy_H_mid and M > 512:
        # Streaming strip-chunked Rump-Weyl bound requiring ONLY Q (and optionally H_mid) in RAM.
        max_err_Q = 0.0
        for c0 in range(0, M, strip):
            c1 = min(M, c0 + strip)
            Q_c = Q[:, c0:c1]
            R_Q_st = Q_c.T @ Q
            for idx_i in range(c0, c1):
                R_Q_st[idx_i - c0, idx_i] -= 1.0
            Q_abs_c = np.abs(Q_c)
            abs_QQ_st = np.zeros((c1 - c0, M), dtype=float)
            for k0 in range(0, M, k_blk):
                k1 = min(M, k0 + k_blk)
                abs_QQ_st += Q_abs_c[k0:k1].T @ np.abs(Q[k0:k1])
            abs_QQ_st = abs_QQ_st * (k_acc_eps * (1.0 + 2.0 * gam_f)) + sub_floor
            err_Q_st = (np.abs(R_Q_st) * (1.0 + 4.0 * (2.0 ** (-53))) + gam_f * abs_QQ_st + sub_floor) * (1.0 + 16.0 * (2.0 ** (-53)))
            max_err_Q = max(max_err_Q, float(np.max(np.sum(err_Q_st, axis=1))))
            del R_Q_st, Q_abs_c, abs_QQ_st, err_Q_st
        err_Q_inf = mp.iv.mpf(max_err_Q) * gam_sum_iv * (1 + mp.iv.mpf(gam_sum_f))
        if mp.mpf(err_Q_inf.b) >= mp.mpf("0.5"):
            raise RuntimeError(f"Approximate eigenvectors failed orthogonality check: ||Q^T Q - I||_inf={float(err_Q_inf.b)}")

        max_diag = 0.0
        row_off = np.zeros(M, dtype=float)
        for c0 in range(0, M, strip):
            c1 = min(M, c0 + strip)
            Q_c = Q[:, c0:c1]
            Q_abs_c = np.abs(Q_c)
            if use_hankel_replay:
                assert blocks_mid is not None and n_cells_hankel is not None and d_hankel is not None
                Z_c = np.zeros((M, c1 - c0), dtype=float)
                abs_Z_err_c = np.zeros((M, c1 - c0), dtype=float)
                j_step = max(1, 512 // d_hankel)
                for j0 in range(0, n_cells_hankel, j_step):
                    j1 = min(n_cells_hankel, j0 + j_step)
                    r0, r1 = j0 * d_hankel, j1 * d_hankel
                    H_st = _build_hankel_row_strip(blocks_mid, n_cells_hankel, d_hankel, j0, j1)
                    Z_c[r0:r1] = H_st @ Q_c
                    HQ_st = (np.abs(H_st) @ Q_abs_c) * (1.0 + 2.0 * gam_f) + sub_floor
                    abs_Z_err_c[r0:r1] = (gam_f * HQ_st + sub_floor) * (1.0 + 8.0 * (2.0 ** (-53)))
                    del H_st, HQ_st
            else:
                assert H_mid is not None
                Z_c = H_mid @ Q_c
                abs_Z_err_c = np.zeros((M, c1 - c0), dtype=float)
                for r0 in range(0, M, k_blk):
                    r1 = min(M, r0 + k_blk)
                    HQ_st = (np.abs(H_mid[r0:r1]) @ Q_abs_c) * (1.0 + 2.0 * gam_f) + sub_floor
                    abs_Z_err_c[r0:r1] = (gam_f * HQ_st + sub_floor) * (1.0 + 8.0 * (2.0 ** (-53)))
                    del HQ_st
            T_c = Q.T @ Z_c
            Z_abs_c = np.abs(Z_c)
            QZ_c = np.zeros((M, c1 - c0), dtype=float)
            QabsZ_err_c = np.zeros((M, c1 - c0), dtype=float)
            for k0 in range(0, M, k_blk):
                k1 = min(M, k0 + k_blk)
                Q_abs_k_T = np.abs(Q[k0:k1]).T
                QZ_c += Q_abs_k_T @ Z_abs_c[k0:k1]
                QabsZ_err_c += Q_abs_k_T @ abs_Z_err_c[k0:k1]
                del Q_abs_k_T
            QZ_c = QZ_c * (k_acc_eps * (1.0 + 2.0 * gam_f)) + sub_floor
            QabsZ_err_c = QabsZ_err_c * (k_acc_eps * (1.0 + 2.0 * gam_f)) + sub_floor
            abs_T_err_c = (
                gam_f * QZ_c
                + (1.0 + gam_f) * QabsZ_err_c
                + sub_floor
            ) * (1.0 + 16.0 * (2.0 ** (-53)))
            for idx_j in range(c0, c1):
                d_val = abs(float(T_c[idx_j, idx_j - c0]))
                if d_val > max_diag:
                    max_diag = d_val
                T_c[idx_j, idx_j - c0] = 0.0
            row_err_c = (np.abs(T_c) + abs_T_err_c) * (1.0 + 4.0 * (2.0 ** (-53)))
            row_off += np.sum(row_err_c, axis=1)
            del Z_c, Q_abs_c, abs_Z_err_c, T_c, Z_abs_c, QZ_c, QabsZ_err_c, abs_T_err_c, row_err_c
        n_strips = (M + strip - 1) // strip
        max_off = float(np.max(row_off)) * (1.0 + 2.0 * n_strips * (2.0 ** (-53)))
        del Q, row_off
        gc.collect()
    else:
        Q_abs = np.abs(Q)

        # 1. Strip-chunked ||Q^T Q - I||_inf
        max_err_Q = 0.0
        for c0 in range(0, M, strip):
            c1 = min(M, c0 + strip)
            R_Q_st = Q[:, c0:c1].T @ Q
            for idx_i in range(c0, c1):
                R_Q_st[idx_i - c0, idx_i] -= 1.0
            abs_QQ_st = (Q_abs[:, c0:c1].T @ Q_abs) * (1.0 + 2.0 * gam_f) + sub_floor
            err_Q_st = (np.abs(R_Q_st) * (1.0 + 4.0 * (2.0 ** (-53))) + gam_f * abs_QQ_st + sub_floor) * (1.0 + 16.0 * (2.0 ** (-53)))
            max_err_Q = max(max_err_Q, float(np.max(np.sum(err_Q_st, axis=1))))
            del R_Q_st, abs_QQ_st, err_Q_st
        err_Q_inf = mp.iv.mpf(max_err_Q) * gam_sum_iv * (1 + mp.iv.mpf(gam_sum_f))
        if mp.mpf(err_Q_inf.b) >= mp.mpf("0.5"):
            raise RuntimeError(f"Approximate eigenvectors failed orthogonality check: ||Q^T Q - I||_inf={float(err_Q_inf.b)}")

        # 2. Compute Z = H_mid @ Q, and abs_Z_err
        Z = H_mid @ Q
        abs_Z_err = H_mid if destroy_H_mid else np.empty((M, M), dtype=float)
        for r0 in range(0, M, strip):
            r1 = min(M, r0 + strip)
            HQ_st = (np.abs(H_mid[r0:r1]) @ Q_abs) * (1.0 + 2.0 * gam_f) + sub_floor
            abs_Z_err[r0:r1] = (gam_f * HQ_st + sub_floor) * (1.0 + 8.0 * (2.0 ** (-53)))
            del HQ_st

        max_diag = 0.0
        max_off = 0.0
        for c0 in range(0, M, strip):
            c1 = min(M, c0 + strip)
            T_st = Q[:, c0:c1].T @ Z
            QZ_st = np.zeros((c1 - c0, M), dtype=float)
            for k0 in range(0, M, k_blk):
                k1 = min(M, k0 + k_blk)
                QZ_st += Q_abs[k0:k1, c0:c1].T @ np.abs(Z[k0:k1])
            QZ_st = QZ_st * (k_acc_eps * (1.0 + 2.0 * gam_f)) + sub_floor
            QabsZ_err_st = (Q_abs[:, c0:c1].T @ abs_Z_err) * (1.0 + 2.0 * gam_f) + sub_floor
            abs_T_err_st = (
                gam_f * QZ_st
                + (1.0 + gam_f) * QabsZ_err_st
                + sub_floor
            ) * (1.0 + 16.0 * (2.0 ** (-53)))
            for idx_i in range(c0, c1):
                d_val = abs(float(T_st[idx_i - c0, idx_i]))
                if d_val > max_diag:
                    max_diag = d_val
                T_st[idx_i - c0, idx_i] = 0.0
            row_err_st = (np.abs(T_st) + abs_T_err_st) * (1.0 + 4.0 * (2.0 ** (-53)))
            max_off = max(max_off, float(np.max(np.sum(row_err_st, axis=1))))
            del T_st, QZ_st, QabsZ_err_st, abs_T_err_st, row_err_st
        del Z, abs_Z_err, Q, Q_abs
        gc.collect()

    max_diag_iv = mp.iv.mpf(max_diag)
    off_norm_iv = mp.iv.mpf(max_off) * gam_sum_iv
    delta_inf_iv = mp.iv.mpf(delta_inf_raw) * gam_sum_iv

    # Exact Rump-Weyl spectral norm bound:
    # ||H||_2 <= (||D||_inf + ||E_D||_inf) / (1 - ||E_Q||_inf) + ||Delta||_inf
    return (max_diag_iv + off_norm_iv) / (1 - err_Q_inf) + delta_inf_iv


def verify_symm_op_norm_cholesky_iv(H_iv: List[List[mp.iv.mpf]], mu_iv: mp.iv.mpf) -> bool:
    """
    Independent pure-mpmath.iv Cholesky verification that mu*I - H > 0 and mu*I + H > 0
    (hence ||H||_2 < mu) with ZERO float64 BLAS reliance. Intended for moderate dimensions.
    """
    M = len(H_iv)
    for sign in (1, -1):
        L_chol = [[mp.iv.mpf(0)] * M for _ in range(M)]
        for j in range(M):
            s = mu_iv - sign * H_iv[j][j]
            for k in range(j):
                s -= L_chol[j][k] * L_chol[j][k]
            if mp.mpf(s.a) <= 0:
                return False
            L_chol[j][j] = mp.iv.sqrt(s)
            inv_d = 1 / L_chol[j][j]
            for i in range(j + 1, M):
                s2 = -sign * H_iv[i][j]
                for k in range(j):
                    s2 -= L_chol[i][k] * L_chol[j][k]
                L_chol[i][j] = s2 * inv_d
    return True


def _build_smooth_span_subpoints_iv(
    b0: mp.iv.mpf,
    b1: mp.iv.mpf,
    span: mp.iv.mpf,
    max_n: int,
    eps_iv: mp.iv.mpf,
    params: IvKernelParams,
) -> List[mp.iv.mpf]:
    """
    Build graded subpanel breakpoints across a smooth segment [b0, b1] between kernel
    breakpoints, handling both near-cusp geometric grading and ramp/far subdivisions.
    Shared by both uniform and non-uniform Galerkin interval assemblers.
    """
    min_sig_nonramp: mp.mpf | None = None
    for n in range(1, max_n + 1):
        ln_n = params.ln_n_iv[n - 1]
        bp_eps = ln_n + eps_iv
        if mp.mpf(b0.a) >= mp.mpf(bp_eps.a):
            dist_n = mp.mpf(b0.a) - mp.mpf(ln_n.b)
            if mp.mpf(0) < dist_n < mp.mpf("0.06"):
                min_sig_nonramp = dist_n if min_sig_nonramp is None else min(min_sig_nonramp, dist_n)
    is_ramp = any(
        mp.mpf(b0.a) >= mp.mpf(params.ln_n_iv[n - 1].b)
        and mp.mpf(b1.b) <= mp.mpf((params.ln_n_iv[n - 1] + eps_iv).a)
        for n in range(1, max_n + 1)
    )
    span_f = float(span.b)
    sub_pts = [b0]
    if min_sig_nonramp is not None:
        sig0_f = float(min_sig_nonramp)
        if span_f <= 2.0 * sig0_f:
            n_sub = max(10, min(48, int(math.ceil(2.0 * span_f / max(sig0_f, 1e-12)))))
            for sub_idx in range(1, n_sub):
                t_frac = mp.iv.mpf(sub_idx) / n_sub
                pt_mid = mp.mpf((b0 + span * t_frac).mid)
                if mp.mpf(b0.b) < pt_mid < mp.mpf(b1.a) and pt_mid > mp.mpf(sub_pts[-1].b):
                    sub_pts.append(mp.iv.mpf(pt_mid))
        else:
            # Geometric cusp grading from sig0 across [b0, min(b1, b0 + 0.12)]
            ratio = mp.mpf("1.35") if min_sig_nonramp < mp.mpf("1e-3") else mp.mpf("1.25")
            cur_sig = min_sig_nonramp
            cap_off = min(mp.mpf(span.a), mp.mpf("0.12"))
            while True:
                cur_sig = cur_sig * ratio
                off = cur_sig - min_sig_nonramp
                if off >= cap_off:
                    break
                pt_mid = mp.mpf((b0 + off).mid)
                if mp.mpf(b0.b) < pt_mid < mp.mpf(b1.a) and pt_mid > mp.mpf(sub_pts[-1].b):
                    sub_pts.append(mp.iv.mpf(pt_mid))
            rem_start = sub_pts[-1]
            rem_span = _iv_clamp_nonneg(b1 - rem_start)
            rem_f = float(rem_span.b)
            if rem_f > 0.0:
                n_rem = max(4, min(32, int(math.ceil(rem_f / 0.02))))
                for sub_idx in range(1, n_rem):
                    t_frac = mp.iv.mpf(sub_idx) / n_rem
                    pt_mid = mp.mpf((rem_start + rem_span * t_frac).mid)
                    if mp.mpf(b0.b) < pt_mid < mp.mpf(b1.a) and pt_mid > mp.mpf(sub_pts[-1].b):
                        sub_pts.append(mp.iv.mpf(pt_mid))
    elif is_ramp:
        eps_f = max(float(eps_iv.a), 1e-12)
        n_sub = max(10, min(32, int(math.ceil(10.0 * span_f / eps_f))))
        for sub_idx in range(1, n_sub):
            t_frac = mp.iv.mpf(sub_idx) / n_sub
            pt_mid = mp.mpf((b0 + span * t_frac).mid)
            if mp.mpf(b0.b) < pt_mid < mp.mpf(b1.a) and pt_mid > mp.mpf(sub_pts[-1].b):
                sub_pts.append(mp.iv.mpf(pt_mid))
    elif span_f > 0.05:
        n_sub = max(2, min(32, int(math.ceil(span_f / 0.02))))
        for sub_idx in range(1, n_sub):
            t_frac = mp.iv.mpf(sub_idx) / n_sub
            pt_mid = mp.mpf((b0 + span * t_frac).mid)
            if mp.mpf(b0.b) < pt_mid < mp.mpf(b1.a) and pt_mid > mp.mpf(sub_pts[-1].b):
                sub_pts.append(mp.iv.mpf(pt_mid))
    sub_pts.append(b1)
    return sub_pts


def _assemble_galerkin_blocks_iv(
    a: float,
    omega: float,
    eps: float,
    n_cells: int,
    poly_deg: int,
    dps: int,
) -> Tuple[
    mp.iv.mpf,
    mp.iv.mpf,
    List[List[List[mp.iv.mpf]]],
    np.ndarray,
    np.ndarray,
]:
    """Assemble rigorous mp.iv cusp Schur norm, smooth HS^2, and Hankel Galerkin blocks."""
    a_iv = mp.iv.mpf(str(a))
    L_iv = mp.iv.log(a_iv)
    two_L_iv = 2 * L_iv
    eps_iv = mp.iv.mpf(str(eps))
    if mp.mpf(eps_iv.b) >= mp.mpf(two_L_iv.a):
        raise ValueError(f"eps={eps} must be strictly smaller than 2*ln(a)={float(two_L_iv.a):.6f}")

    max_n = max(1, int(mp.floor(mp.mpf(a_iv.b) ** 2)) + 2)
    params = make_iv_kernel_params(str(omega), max_n)
    f_at_eps_list = [
        params.c_norm_iv[n - 1] * g_tilde_jet2(eps_iv, params, need_derivs=False)[0]
        for n in range(1, max_n + 1)
    ]

    # 1. Cusp Schur norm enclosure
    schur_iv = _enclose_cusp_schur_iv(L_iv, eps_iv, max_n, f_at_eps_list, params)

    # 2. Smooth HS norm squared enclosure
    hs_sq_iv = _enclose_hs_smooth_sq_iv(L_iv, eps_iv, max_n, f_at_eps_list, params)

    # 3. Piecewise polynomial Galerkin matrix [Q_M H_smooth Q_M]_iv via block-Hankel symmetry
    conv_polys = _build_exact_kernel_conv_polys(poly_deg)
    gl4_x, gl4_w = _gl4_nodes_weights_iv()
    h_iv = two_L_iv / n_cells
    inv_h_iv = mp.iv.mpf(n_cells) / two_L_iv
    d = poly_deg + 1

    kernel_bps: List[mp.iv.mpf] = []
    for n in range(1, max_n + 1):
        ln_n = params.ln_n_iv[n - 1]
        kernel_bps.append(ln_n)
        kernel_bps.append(ln_n + eps_iv)

    blocks_iv: List[List[List[mp.iv.mpf]]] = []
    blocks_mid = np.zeros((2 * n_cells - 1, d, d), dtype=float)
    blocks_rad = np.zeros((2 * n_cells - 1, d, d), dtype=float)

    for m in range(2 * n_cells - 1):
        s0_iv = -two_L_iv + m * h_iv
        s_mid_iv = s0_iv + h_iv
        s_hi_iv = s0_iv + 2 * h_iv
        blk = [[mp.iv.mpf(0)] * d for _ in range(d)]

        if mp.mpf(s_hi_iv.b) > 0:
            lo_active = _iv_max(mp.iv.mpf(0), s0_iv)
            hi_active = _iv_min(two_L_iv, s_hi_iv)
            if mp.mpf(hi_active.b) > mp.mpf(lo_active.a):
                interior_bps = [s_mid_iv] + kernel_bps
                segments = _partition_breakpoints_iv(interior_bps, lo_active, hi_active)

                for seg_kind, b0, b1 in segments:
                    span = _iv_clamp_nonneg(b1 - b0)
                    if mp.mpf(span.b) <= 0:
                        continue

                    if seg_kind in ("corner", "boundary"):
                        hull = mp.iv.mpf([b0.a, b1.b])
                        k_hull0 = _enclose_kappa_smooth_jet2(
                            hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=False
                        )[0]
                        tau_hull = (hull - s0_iv) * inv_h_iv
                        # Corner/boundary width ~ 1e-34: enclose Phi on [min_tau, max_tau] across left/right if straddling 1
                        tau_lo, tau_hi = mp.mpf(tau_hull.a), mp.mpf(tau_hull.b)
                        span_eff = span * mp.iv.mpf([0, 1]) if seg_kind == "boundary" else span
                        for alpha in range(d):
                            for beta in range(alpha, d):
                                c_left, c_right = conv_polys[(alpha, beta)]
                                phi_lo_part: mp.mpf | None = None
                                phi_hi_part: mp.mpf | None = None
                                if tau_lo <= 1 and tau_hi >= 0:
                                    l_lo = max(mp.mpf(0), tau_lo)
                                    l_hi = min(mp.mpf(1), tau_hi)
                                    if l_lo <= l_hi:
                                        sub_l = mp.iv.mpf([l_lo, l_hi])
                                        p_l = _eval_poly_iv(c_left, sub_l)
                                        phi_lo_part = mp.mpf(p_l.a)
                                        phi_hi_part = mp.mpf(p_l.b)
                                if tau_hi >= 1 and tau_lo <= 2:
                                    r_lo = max(mp.mpf(1), tau_lo)
                                    r_hi = min(mp.mpf(2), tau_hi)
                                    if r_lo <= r_hi:
                                        sub_r = 2 - mp.iv.mpf([r_lo, r_hi])
                                        p_r = _eval_poly_iv(c_right, sub_r)
                                        phi_lo_part = mp.mpf(p_r.a) if phi_lo_part is None else min(phi_lo_part, mp.mpf(p_r.a))
                                        phi_hi_part = mp.mpf(p_r.b) if phi_hi_part is None else max(phi_hi_part, mp.mpf(p_r.b))
                                if phi_lo_part is not None and phi_hi_part is not None:
                                    panel_val = span_eff * k_hull0 * mp.iv.mpf([phi_lo_part, phi_hi_part])
                                    blk[alpha][beta] += panel_val
                                    if alpha != beta:
                                        blk[beta][alpha] += panel_val
                        continue

                    # Smooth span: strictly on one side of s_mid_iv and strictly between kernel breakpoints
                    if mp.mpf(b1.b) <= mp.mpf(s_mid_iv.a):
                        is_right = False
                    elif mp.mpf(b0.a) >= mp.mpf(s_mid_iv.b):
                        is_right = True
                    else:
                        raise RuntimeError(
                            f"Smooth span [{b0.a}, {b1.b}] straddles s_mid_iv [{s_mid_iv.a}, {s_mid_iv.b}]!"
                        )

                    # Check proximity of left endpoint b0 to non-ramp singularities ln(n)
                    # (strictly past ln(n) + eps, where g_tilde''(sig) ~ sig^{omega - 3}).
                    sub_pts = _build_smooth_span_subpoints_iv(b0, b1, span, max_n, eps_iv, params)
                    for p0, p1 in zip(sub_pts[:-1], sub_pts[1:]):
                        ds = _iv_clamp_nonneg(p1 - p0)
                        if mp.mpf(ds.b) <= 0:
                            continue
                        half_ds = mp.iv.mpf("0.5") * ds
                        mid = mp.iv.mpf("0.5") * (p0 + p1)
                        hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])

                        k_hull = _enclose_kappa_smooth_jet2(
                            hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=True
                        )
                        k_mid = _enclose_kappa_smooth_jet2(
                            mid, max_n, eps_iv, f_at_eps_list, params, need_derivs=True
                        )

                        tau_hull = (hull - s0_iv) * inv_h_iv
                        tau_arg_hull = (2 - tau_hull) if is_right else tau_hull

                        s_q_list = [mid + half_ds * xq for xq in gl4_x]
                        k_lin_q = [k_mid[0] + k_mid[1] * (sq - mid) for sq in s_q_list]
                        tau_arg_q = [
                            (2 - (sq - s0_iv) * inv_h_iv) if is_right else ((sq - s0_iv) * inv_h_iv)
                            for sq in s_q_list
                        ]
                        rem_scale = (ds ** 3 / 12) * k_hull[2]

                        for alpha in range(d):
                            for beta in range(alpha, d):
                                c_left, c_right = conv_polys[(alpha, beta)]
                                coeffs = c_right if is_right else c_left
                                gl_sum = mp.iv.mpf(0)
                                for q_idx in range(4):
                                    phi_q = _eval_poly_iv(coeffs, tau_arg_q[q_idx])
                                    gl_sum += gl4_w[q_idx] * k_lin_q[q_idx] * phi_q
                                phi_hull_val = _eval_poly_iv(coeffs, tau_arg_hull)
                                panel_val = half_ds * gl_sum + rem_scale * phi_hull_val
                                blk[alpha][beta] += panel_val
                                if alpha != beta:
                                    blk[beta][alpha] += panel_val

        for alpha in range(d):
            for beta in range(d):
                iv_val = blk[alpha][beta]
                mid_mp = mp.mpf("0.5") * (mp.mpf(iv_val.a) + mp.mpf(iv_val.b))
                mid_f = float(mid_mp)
                rad_mp = max(
                    abs(mp.mpf(iv_val.a) - mp.mpf(mid_f)),
                    abs(mp.mpf(iv_val.b) - mp.mpf(mid_f)),
                )
                blocks_mid[m, alpha, beta] = mid_f
                blocks_rad[m, alpha, beta] = float(rad_mp) * (1.0 + 1e-12) + 1e-16
        blocks_iv.append(blk)

    return schur_iv, hs_sq_iv, blocks_iv, blocks_mid, blocks_rad


# ============================================================================
# Part 3B: Non-Uniform Cell Mesh & Exact Variable-Width Convolution Engine
# ============================================================================

def _build_nonuniform_conv_polys(
    r_frac: Fraction,
    p_deg: int,
) -> Dict[Tuple[int, int], Tuple[List[mp.iv.mpf], List[mp.iv.mpf], List[mp.iv.mpf]]]:
    """
    For two cells with widths h1 <= h2 and exact rational ratio r = h1 / h2 in (0, 1],
    compute exact shifted-Legendre convolution polynomials of
        C_{(alpha, beta)}(s) = int_{t1 in I1, s - t1 in I2} e_{alpha}^{(h1)}(t1) e_{beta}^{(h2)}(s - t1) dt1
    across the 3 exact piecewise-polynomial subintervals of [s00, s11]:
      1. c_left  on [s00, s_min]   in tau      = (s - s00) / h1 in [0, 1]     (deg <= alpha + beta + 1)
      2. c_mid   on [s_min, s_max] in w        = (s - s_min) / h2 in [0, 1-r] (deg <= beta)
      3. c_right on [s_max, s11]   in tau_bar  = (s11 - s) / h1 in [0, 1]     (deg <= alpha + beta + 1)
    """
    if r_frac <= 0 or r_frac > 1:
        raise ValueError(f"r_frac must lie in (0, 1], got {r_frac}")
    polys = [_legendre_shifted_poly(deg) for deg in range(p_deg + 1)]
    r_sqrt = mp.iv.sqrt(_iv_from_frac(r_frac))
    table: Dict[Tuple[int, int], Tuple[List[mp.iv.mpf], List[mp.iv.mpf], List[mp.iv.mpf]]] = {}

    for alpha in range(p_deg + 1):
        pa = polys[alpha]
        for beta in range(p_deg + 1):
            pb = polys[beta]
            # 1. Left subinterval: int_0^tau P_alpha(2 u1 - 1) P_beta(2 r (tau - u1) - 1) du1
            # Note P_beta(2 x - 1) = sum_j b_j x^j, so with x = r*(tau - u1) we get b_j * r^j * (tau - u1)^j.
            max_deg = alpha + beta + 1
            left_frac = [Fraction(0)] * (max_deg + 1)
            for i, ai in enumerate(pa):
                for j, bj in enumerate(pb):
                    beta_ij = Fraction(
                        math.factorial(i) * math.factorial(j),
                        math.factorial(i + j + 1),
                    )
                    left_frac[i + j + 1] += ai * bj * (r_frac ** j) * beta_ij

            # 2. Middle subinterval (when r < 1): w = (s - s_min)/h2 in [0, 1 - r], u1 in [0, 1]
            # Argument x = w + r*(1 - u1) => sum_j b_j sum_{m=0}^j binom(j, m) w^m r^{j-m} (1 - u1)^{j-m}
            mid_frac = [Fraction(0)] * (beta + 1)
            for j, bj in enumerate(pb):
                for m in range(j + 1):
                    binom_jm = Fraction(math.comb(j, m))
                    r_pow = r_frac ** (j - m)
                    inner_u1 = Fraction(0)
                    for i, ai in enumerate(pa):
                        beta_iu = Fraction(
                            math.factorial(i) * math.factorial(j - m),
                            math.factorial(i + j - m + 1),
                        )
                        inner_u1 += ai * beta_iu
                    mid_frac[m] += bj * binom_jm * r_pow * inner_u1

            scale = r_sqrt * mp.iv.sqrt(mp.iv.mpf((2 * alpha + 1) * (2 * beta + 1)))
            sign = 1 if (alpha + beta) % 2 == 0 else -1
            c_left = [scale * _iv_from_frac(c) for c in left_frac]
            c_mid = [scale * _iv_from_frac(c) for c in mid_frac]
            c_right = [sign * c for c in c_left]
            table[(alpha, beta)] = (c_left, c_mid, c_right)
    return table


def make_cusp_adapted_rational_q_nodes(
    a: float,
    eps: float,
    n_interior_base: int = 36,
    q_denom: int = 65536,
) -> List[Fraction]:
    """
    Construct exact rational cell fractions q_0 = 0 < q_1 < ... < q_{nc} = 1 on [-L, L]
    (mapping t_j = (2 * q_j - 1) * L) with non-uniform fine clustering near the
    endpoint boundaries t = +/-L and center t = 0, expressed as exact multiples of 1/q_denom.
    """
    L_est = math.log(a)
    if L_est <= 0.0:
        raise ValueError("a must exceed 1.0")
    eps_frac = min(0.15, max(1e-5, eps / (2.0 * L_est)))

    raw_pts: List[float] = [0.0, 1.0]
    # Fine clustering near endpoints (0, 1) and center (0.5)
    for center in (0.0, 0.5, 1.0):
        step = max(eps_frac * 0.25, 1.0 / q_denom)
        for k in range(1, 7):
            off = step * (1.8 ** (k - 1))
            if off < 0.22:
                if center + off < 1.0:
                    raw_pts.append(center + off)
                if center - off > 0.0:
                    raw_pts.append(center - off)
    for k in range(1, n_interior_base):
        raw_pts.append(k / float(n_interior_base))

    ticks = sorted({0, q_denom} | {
        max(1, min(q_denom - 1, int(round(pt * q_denom))))
        for pt in raw_pts
    })
    return [Fraction(tk, q_denom) for tk in ticks]


def assemble_nonuniform_galerkin_iv(
    a: float,
    omega: float,
    eps: float,
    q_nodes: Sequence[Fraction],
    poly_deg: int = 2,
    dps: int = 35,
) -> Tuple[mp.iv.mpf, mp.iv.mpf, List[List[mp.iv.mpf]], np.ndarray, np.ndarray]:
    """
    Assemble rigorous `mp.iv` cusp Schur bound, smooth HS^2 norm, and full M x M Galerkin
    matrix for an arbitrary non-uniform rational cell partition `q_nodes` (0 = q_0 < ... < q_nc = 1
    mapped onto [-L, L] via t_j = (2 * q_j - 1) * L).
    """
    if poly_deg not in (0, 1, 2):
        raise ValueError("poly_deg must be 0, 1, or 2 (4-point GL exact up to deg 7).")
    if len(q_nodes) < 2 or q_nodes[0] != 0 or q_nodes[-1] != 1:
        raise ValueError("q_nodes must start at 0 and end at 1.")
    for q0, q1 in zip(q_nodes[:-1], q_nodes[1:]):
        if q1 <= q0:
            raise ValueError("q_nodes must be strictly increasing.")

    with mp.workdps(dps):
        mp.iv.dps = dps
        a_iv = mp.iv.mpf(str(a))
        L_iv = mp.iv.log(a_iv)
        two_L_iv = 2 * L_iv
        eps_iv = mp.iv.mpf(str(eps))
        if mp.mpf(eps_iv.b) >= mp.mpf(two_L_iv.a):
            raise ValueError(f"eps={eps} must be strictly smaller than 2*ln(a)={float(two_L_iv.a):.6f}")

        max_n = max(1, int(mp.floor(mp.mpf(a_iv.b) ** 2)) + 2)
        params = make_iv_kernel_params(str(omega), max_n)
        f_at_eps_list = [
            params.c_norm_iv[n - 1] * g_tilde_jet2(eps_iv, params, need_derivs=False)[0]
            for n in range(1, max_n + 1)
        ]

        schur_iv = _enclose_cusp_schur_iv(L_iv, eps_iv, max_n, f_at_eps_list, params)
        hs_sq_iv = _enclose_hs_smooth_sq_iv(L_iv, eps_iv, max_n, f_at_eps_list, params)

        nc = len(q_nodes) - 1
        d = poly_deg + 1
        M = nc * d
        dq_list = [q_nodes[j + 1] - q_nodes[j] for j in range(nc)]
        t_iv = [(2 * _iv_from_frac(q) - 1) * L_iv for q in q_nodes]
        h_iv_list = [2 * _iv_from_frac(dq) * L_iv for dq in dq_list]
        inv_h_list = [1 / hv for hv in h_iv_list]

        gl4_x, gl4_w = _gl4_nodes_weights_iv()
        kernel_bps: List[mp.iv.mpf] = []
        for n in range(1, max_n + 1):
            ln_n = params.ln_n_iv[n - 1]
            kernel_bps.append(ln_n)
            kernel_bps.append(ln_n + eps_iv)

        conv_cache: Dict[Fraction, Dict[Tuple[int, int], Tuple[List[mp.iv.mpf], List[mp.iv.mpf], List[mp.iv.mpf]]]] = {}
        H_iv = [[mp.iv.mpf(0)] * M for _ in range(M)]
        H_mid = np.zeros((M, M), dtype=float)
        H_rad = np.zeros((M, M), dtype=float)

        for j in range(nc):
            for k in range(j, nc):
                s00_iv = t_iv[j] + t_iv[k]
                s11_iv = t_iv[j + 1] + t_iv[k + 1]
                if mp.mpf(s11_iv.b) <= 0:
                    continue

                swap_jk = dq_list[k] < dq_list[j]
                if swap_jk:
                    dq1, dq2 = dq_list[k], dq_list[j]
                    h1_iv, h2_iv = h_iv_list[k], h_iv_list[j]
                    inv_h1_iv, inv_h2_iv = inv_h_list[k], inv_h_list[j]
                else:
                    dq1, dq2 = dq_list[j], dq_list[k]
                    h1_iv, h2_iv = h_iv_list[j], h_iv_list[k]
                    inv_h1_iv, inv_h2_iv = inv_h_list[j], inv_h_list[k]

                r_frac = dq1 / dq2
                if r_frac not in conv_cache:
                    conv_cache[r_frac] = _build_nonuniform_conv_polys(r_frac, poly_deg)
                conv_polys = conv_cache[r_frac]

                s_min_iv = s00_iv + h1_iv
                s_max_iv = s00_iv + h2_iv
                lo_active = _iv_max(mp.iv.mpf(0), s00_iv)
                hi_active = _iv_min(two_L_iv, s11_iv)
                blk = [[mp.iv.mpf(0)] * d for _ in range(d)]

                if mp.mpf(hi_active.b) > mp.mpf(lo_active.a):
                    interior_bps = list(kernel_bps)
                    if r_frac == 1:
                        interior_bps.append(s_min_iv)
                    else:
                        interior_bps.append(s_min_iv)
                        interior_bps.append(s_max_iv)
                    segments = _partition_breakpoints_iv(interior_bps, lo_active, hi_active)

                    for seg_kind, b0, b1 in segments:
                        span = _iv_clamp_nonneg(b1 - b0)
                        if mp.mpf(span.b) <= 0:
                            continue

                        if seg_kind in ("corner", "boundary"):
                            hull = mp.iv.mpf([b0.a, b1.b])
                            k_hull0 = _enclose_kappa_smooth_jet2(
                                hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=False
                            )[0]
                            span_eff = span * mp.iv.mpf([0, 1]) if seg_kind == "boundary" else span
                            h_lo, h_hi = mp.mpf(hull.a), mp.mpf(hull.b)
                            for a1 in range(d):
                                for a2 in range(d):
                                    ca, cb = (a2, a1) if swap_jk else (a1, a2)
                                    c_left, c_mid, c_right = conv_polys[(ca, cb)]
                                    p_lo: mp.mpf | None = None
                                    p_hi: mp.mpf | None = None

                                    def _absorb_poly(coeffs: List[mp.iv.mpf], arg_iv: mp.iv.mpf) -> None:
                                        nonlocal p_lo, p_hi
                                        pv = _eval_poly_iv(coeffs, arg_iv)
                                        pa_f, pb_f = mp.mpf(pv.a), mp.mpf(pv.b)
                                        p_lo = pa_f if p_lo is None else min(p_lo, pa_f)
                                        p_hi = pb_f if p_hi is None else max(p_hi, pb_f)

                                    if h_lo <= mp.mpf(s_min_iv.b):
                                        tau_l = (_iv_max(s00_iv, _iv_min(s_min_iv, hull)) - s00_iv) * inv_h1_iv
                                        _absorb_poly(c_left, mp.iv.mpf([max(mp.mpf(0), mp.mpf(tau_l.a)), min(mp.mpf(1), mp.mpf(tau_l.b))]))
                                    if r_frac < 1 and h_hi >= mp.mpf(s_min_iv.a) and h_lo <= mp.mpf(s_max_iv.b):
                                        w_m = (_iv_max(s_min_iv, _iv_min(s_max_iv, hull)) - s_min_iv) * inv_h2_iv
                                        _absorb_poly(c_mid, mp.iv.mpf([max(mp.mpf(0), mp.mpf(w_m.a)), min(mp.mpf(1), mp.mpf(w_m.b))]))
                                    if h_hi >= mp.mpf(s_max_iv.a):
                                        tbar_r = (s11_iv - _iv_max(s_max_iv, _iv_min(s11_iv, hull))) * inv_h1_iv
                                        _absorb_poly(c_right, mp.iv.mpf([max(mp.mpf(0), mp.mpf(tbar_r.a)), min(mp.mpf(1), mp.mpf(tbar_r.b))]))

                                    if p_lo is not None and p_hi is not None:
                                        blk[a1][a2] += span_eff * k_hull0 * mp.iv.mpf([p_lo, p_hi])
                            continue

                        # Smooth span strictly inside one of [s00, s_min], [s_min, s_max], [s_max, s11]
                        if mp.mpf(b1.b) <= mp.mpf(s_min_iv.a):
                            zone = "left"
                        elif r_frac < 1 and mp.mpf(b0.a) >= mp.mpf(s_min_iv.b) and mp.mpf(b1.b) <= mp.mpf(s_max_iv.a):
                            zone = "mid"
                        elif mp.mpf(b0.a) >= mp.mpf(s_max_iv.b):
                            zone = "right"
                        else:
                            raise RuntimeError(
                                f"Smooth segment [{b0.a}, {b1.b}] straddles s_min=[{s_min_iv.a}, {s_min_iv.b}] or s_max=[{s_max_iv.a}, {s_max_iv.b}]"
                            )

                        sub_pts = _build_smooth_span_subpoints_iv(b0, b1, span, max_n, eps_iv, params)

                        for p0, p1 in zip(sub_pts[:-1], sub_pts[1:]):
                            ds = _iv_clamp_nonneg(p1 - p0)
                            if mp.mpf(ds.b) <= 0:
                                continue
                            half_ds = mp.iv.mpf("0.5") * ds
                            mid = mp.iv.mpf("0.5") * (p0 + p1)
                            hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                            k_hull = _enclose_kappa_smooth_jet2(hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=True)
                            k_mid = _enclose_kappa_smooth_jet2(mid, max_n, eps_iv, f_at_eps_list, params, need_derivs=True)

                            s_q_list = [mid + half_ds * xq for xq in gl4_x]
                            k_lin_q = [k_mid[0] + k_mid[1] * (sq - mid) for sq in s_q_list]
                            rem_scale = (ds ** 3 / 12) * k_hull[2]

                            if zone == "left":
                                arg_hull = (hull - s00_iv) * inv_h1_iv
                                arg_q = [(sq - s00_iv) * inv_h1_iv for sq in s_q_list]
                            elif zone == "mid":
                                arg_hull = (hull - s_min_iv) * inv_h2_iv
                                arg_q = [(sq - s_min_iv) * inv_h2_iv for sq in s_q_list]
                            else:
                                arg_hull = (s11_iv - hull) * inv_h1_iv
                                arg_q = [(s11_iv - sq) * inv_h1_iv for sq in s_q_list]

                            for a1 in range(d):
                                for a2 in range(d):
                                    ca, cb = (a2, a1) if swap_jk else (a1, a2)
                                    c_left, c_mid, c_right = conv_polys[(ca, cb)]
                                    coeffs = c_left if zone == "left" else (c_mid if zone == "mid" else c_right)
                                    gl_sum = mp.iv.mpf(0)
                                    for q_idx in range(4):
                                        gl_sum += gl4_w[q_idx] * k_lin_q[q_idx] * _eval_poly_iv(coeffs, arg_q[q_idx])
                                    phi_hull_val = _eval_poly_iv(coeffs, arg_hull)
                                    blk[a1][a2] += half_ds * gl_sum + rem_scale * phi_hull_val

                for a1 in range(d):
                    for a2 in range(d):
                        iv_val = blk[a1][a2]
                        mid_mp = mp.mpf("0.5") * (mp.mpf(iv_val.a) + mp.mpf(iv_val.b))
                        mid_f = float(mid_mp)
                        rad_mp = max(
                            abs(mp.mpf(iv_val.a) - mp.mpf(mid_f)),
                            abs(mp.mpf(iv_val.b) - mp.mpf(mid_f)),
                        )
                        rad_f = float(rad_mp) * (1.0 + 1e-12) + 1e-16
                        r_idx, c_idx = j * d + a1, k * d + a2
                        H_iv[r_idx][c_idx] = iv_val
                        H_mid[r_idx, c_idx] = mid_f
                        H_rad[r_idx, c_idx] = rad_f
                        if j != k:
                            r_t, c_t = k * d + a2, j * d + a1
                            H_iv[r_t][c_t] = iv_val
                            H_mid[r_t, c_t] = mid_f
                            H_rad[r_t, c_t] = rad_f

        return schur_iv, hs_sq_iv, H_iv, H_mid, H_rad


def build_nonuniform_galerkin_matrix_iv(
    a: float,
    omega: float,
    eps: float = 0.01,
    q_nodes: Sequence[Fraction] | None = None,
    poly_deg: int = 2,
    dps: int = 35,
) -> List[List[mp.iv.mpf]]:
    """Build the full M x M interval Galerkin matrix for a non-uniform rational mesh q_nodes."""
    if q_nodes is None:
        q_nodes = make_cusp_adapted_rational_q_nodes(a, eps)
    _, _, H_iv, _, _ = assemble_nonuniform_galerkin_iv(a, omega, eps, q_nodes, poly_deg=poly_deg, dps=dps)
    return H_iv


def certify_suzuki_contraction_nonuniform_iv(
    a: float,
    omega: float,
    eps: float = 0.01,
    q_nodes: Sequence[Fraction] | None = None,
    poly_deg: int = 2,
    dps: int = 35,
) -> ContractionCertificateIV:
    """Certify ||H_{omega,a}|| via the 3-term HS split on a non-uniform rational cell mesh."""
    if a <= 1.0:
        raise ValueError("a must be strictly greater than 1.0.")
    if not (0.0 < omega < 0.5):
        raise ValueError("Critical-strip certification requires 0 < omega < 0.5.")
    if q_nodes is None:
        q_nodes = make_cusp_adapted_rational_q_nodes(a, eps)

    nc = len(q_nodes) - 1
    d = poly_deg + 1
    M = nc * d
    with mp.workdps(dps):
        mp.iv.dps = dps
        schur_iv, hs_sq_iv, H_iv, H_mid, H_rad = assemble_nonuniform_galerkin_iv(
            a, omega, eps, q_nodes, poly_deg=poly_deg, dps=dps
        )
        H_mid = 0.5 * (H_mid + H_mid.T)
        H_rad = 0.5 * (H_rad + H_rad.T)

        frob_lb_iv = mp.iv.mpf(0)
        frob_ub_iv = mp.iv.mpf(0)
        for r_idx in range(M):
            for c_idx in range(M):
                v = H_iv[r_idx][c_idx]
                va, vb = mp.mpf(v.a), mp.mpf(v.b)
                mig = mp.iv.mpf(0) if (va <= 0 <= vb) else mp.iv.mpf(min(abs(va), abs(vb)))
                mag = mp.iv.mpf(max(abs(va), abs(vb)))
                frob_lb_iv += mig * mig
                frob_ub_iv += mag * mag

        gal_norm_ub_iv = _verify_symm_op_norm_rump_iv(H_mid, H_rad)
        tail_sq_iv = hs_sq_iv - frob_lb_iv
        tail_sq_ub = max(mp.mpf(0), mp.mpf(tail_sq_iv.b))
        tail_ub_iv = mp.iv.sqrt(mp.iv.mpf([0, tail_sq_ub]))

        total_ub_iv = schur_iv + gal_norm_ub_iv + tail_ub_iv
        ub_val = math.nextafter(float(total_ub_iv.b), math.inf)
        margin = math.nextafter(float((mp.iv.mpf("1.0") - total_ub_iv).a), -math.inf)
        certified = bool(mp.mpf(total_ub_iv.b) < mp.mpf("1.0") and ub_val < 1.0)

    emp_pt = evaluate_suzuki_canonical_point(a=a, omega=omega, n_panels=32)
    emp_norm = float(emp_pt.op_norm)
    emp_ok = emp_norm <= ub_val * (1.0 + 1e-12)

    return ContractionCertificateIV(
        a=a,
        omega=omega,
        eps=eps,
        n_cells=nc,
        poly_deg=poly_deg,
        matrix_dim=M,
        schur_cusp_iv=(
            math.nextafter(float(schur_iv.a), -math.inf),
            math.nextafter(float(schur_iv.b), math.inf),
        ),
        galerkin_op_norm_iv=(0.0, math.nextafter(float(gal_norm_ub_iv.b), math.inf)),
        hs_smooth_sq_iv=(
            math.nextafter(float(hs_sq_iv.a), -math.inf),
            math.nextafter(float(hs_sq_iv.b), math.inf),
        ),
        galerkin_frob_sq_iv=(
            math.nextafter(float(frob_lb_iv.a), -math.inf),
            math.nextafter(float(frob_ub_iv.b), math.inf),
        ),
        hs_tail_iv=(0.0, math.nextafter(float(tail_ub_iv.b), math.inf)),
        op_norm_upper_iv=ub_val,
        margin_below_one_iv=margin,
        is_certified_lt_one=certified,
        empirical_galerkin_norm=emp_norm,
        empirical_consistent=emp_ok,
    )


def build_galerkin_matrix_iv(
    a: float,
    omega: float,
    eps: float = 0.01,
    n_cells: int = 24,
    poly_deg: int = 2,
    dps: int = 35,
) -> List[List[mp.iv.mpf]]:
    """Build the full M x M interval Galerkin matrix [Q_M H_smooth Q_M]_iv for pure-mp.iv Cholesky checks."""
    if poly_deg not in (0, 1, 2):
        raise ValueError("poly_deg must be 0, 1, or 2 (4-point GL exact up to deg 7).")
    with mp.workdps(dps):
        mp.iv.dps = dps
        _, _, blocks_iv, _, _ = _assemble_galerkin_blocks_iv(a, omega, eps, n_cells, poly_deg, dps)
        d = poly_deg + 1
        M = n_cells * d
        H_iv = [[mp.iv.mpf(0)] * M for _ in range(M)]
        for j in range(n_cells):
            for k in range(n_cells):
                blk = blocks_iv[j + k]
                for alpha in range(d):
                    for beta in range(d):
                        H_iv[j * d + alpha][k * d + beta] = blk[alpha][beta]
        return H_iv


def certify_suzuki_contraction_iv(
    a: float,
    omega: float,
    eps: float = 0.01,
    n_cells: int = 120,
    poly_deg: int = 2,
    dps: int = 35,
) -> ContractionCertificateIV:
    """
    Compute an unconditional (zero-RH) `mpmath.iv` certified upper bound for
    ||H_{omega,a}||_{L^2(0,a)} using the exact 3-term split:
        ||H_{omega,a}|| <= ||H_cusp^{(eps)}||_Schur
                         + ||Q_M H_smooth^{(eps)} Q_M||_2
                         + sqrt(||H_smooth^{(eps)}||_HS^2 - ||Q_M H_smooth^{(eps)} Q_M||_F^2).
    """
    if a <= 1.0:
        raise ValueError("a must be strictly greater than 1.0.")
    if not (0.0 < omega < 0.5):
        raise ValueError("Critical-strip certification requires 0 < omega < 0.5.")
    if poly_deg not in (0, 1, 2):
        raise ValueError("poly_deg must be 0, 1, or 2 (4-point GL exact up to deg 7).")

    with mp.workdps(dps):
        mp.iv.dps = dps
        d = poly_deg + 1
        M = n_cells * d
        schur_iv, hs_sq_iv, blocks_iv, blocks_mid, blocks_rad = _assemble_galerkin_blocks_iv(
            a, omega, eps, n_cells, poly_deg, dps
        )

        H_mid = np.zeros((M, M), dtype=float)
        Delta = np.zeros((M, M), dtype=float)
        frob_lb_iv = mp.iv.mpf(0)
        frob_ub_iv = mp.iv.mpf(0)

        for j in range(n_cells):
            for k in range(n_cells):
                m = j + k
                H_mid[j * d : (j + 1) * d, k * d : (k + 1) * d] = blocks_mid[m]
                Delta[j * d : (j + 1) * d, k * d : (k + 1) * d] = blocks_rad[m]

        H_mid = 0.5 * (H_mid + H_mid.T)
        Delta = 0.5 * (Delta + Delta.T)

        for m in range(2 * n_cells - 1):
            mult = min(m + 1, 2 * n_cells - 1 - m)
            blk = blocks_iv[m]
            blk_sq_lb = mp.iv.mpf(0)
            blk_sq_ub = mp.iv.mpf(0)
            for alpha in range(d):
                for beta in range(d):
                    v = blk[alpha][beta]
                    va, vb = mp.mpf(v.a), mp.mpf(v.b)
                    if va <= 0 <= vb:
                        mig = mp.iv.mpf(0)
                    else:
                        mig = mp.iv.mpf(min(abs(va), abs(vb)))
                    mag = mp.iv.mpf(max(abs(va), abs(vb)))
                    blk_sq_lb += mig * mig
                    blk_sq_ub += mag * mag
            frob_lb_iv += mult * blk_sq_lb
            frob_ub_iv += mult * blk_sq_ub

        gal_norm_ub_iv = _verify_symm_op_norm_rump_iv(H_mid, Delta)
        tail_sq_iv = hs_sq_iv - frob_lb_iv
        tail_sq_ub = max(mp.mpf(0), mp.mpf(tail_sq_iv.b))
        tail_ub_iv = mp.iv.sqrt(mp.iv.mpf([0, tail_sq_ub]))

        total_ub_iv = schur_iv + gal_norm_ub_iv + tail_ub_iv
        ub_val = math.nextafter(float(total_ub_iv.b), math.inf)
        margin = math.nextafter(float((mp.iv.mpf("1.0") - total_ub_iv).a), -math.inf)
        certified = bool(mp.mpf(total_ub_iv.b) < mp.mpf("1.0") and ub_val < 1.0)

    emp_pt = evaluate_suzuki_canonical_point(a=a, omega=omega, n_panels=32)
    emp_norm = float(emp_pt.op_norm)
    emp_ok = emp_norm <= ub_val * (1.0 + 1e-12)

    return ContractionCertificateIV(
        a=a,
        omega=omega,
        eps=eps,
        n_cells=n_cells,
        poly_deg=poly_deg,
        matrix_dim=M,
        schur_cusp_iv=(
            math.nextafter(float(schur_iv.a), -math.inf),
            math.nextafter(float(schur_iv.b), math.inf),
        ),
        galerkin_op_norm_iv=(0.0, math.nextafter(float(gal_norm_ub_iv.b), math.inf)),
        hs_smooth_sq_iv=(
            math.nextafter(float(hs_sq_iv.a), -math.inf),
            math.nextafter(float(hs_sq_iv.b), math.inf),
        ),
        galerkin_frob_sq_iv=(
            math.nextafter(float(frob_lb_iv.a), -math.inf),
            math.nextafter(float(frob_ub_iv.b), math.inf),
        ),
        hs_tail_iv=(0.0, math.nextafter(float(tail_ub_iv.b), math.inf)),
        op_norm_upper_iv=ub_val,
        margin_below_one_iv=margin,
        is_certified_lt_one=certified,
        empirical_galerkin_norm=emp_norm,
        empirical_consistent=emp_ok,
    )


# ============================================================================
# Part 4B: 2x2 Block-Schur + Per-Cell Row-Sum CAP (Breakthrough for a >= 1.35)
# ============================================================================

@dataclass
class BlockSchurCertificateIV:
    a: float
    omega: float
    eps: float
    n_cells: int
    poly_deg: int
    matrix_dim: int
    schur_cusp_iv: Tuple[float, float]
    galerkin_op_norm_iv: Tuple[float, float]
    b_row_upper_iv: float
    d_row_upper_iv: float
    smooth_2x2_op_norm_upper_iv: float
    discretization_overhead_iv: float
    op_norm_upper_iv: float
    margin_below_one_iv: float
    is_certified_lt_one: bool
    empirical_galerkin_norm: float
    empirical_consistent: bool


def _shift_leg_moments_on_subpanel(
    alpha: int, u_a: mp.iv.mpf, u_b: mp.iv.mpf, u_mid: mp.iv.mpf
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """
    Return exact interval enclosures of:
      I0 = int_{u_a}^{u_b} P_hat_alpha(u) du,
      I1 = int_{u_a}^{u_b} (u - u_mid) P_hat_alpha(u) du,
      Iabs = int_{u_a}^{u_b} |P_hat_alpha(u)| du (rigorous upper bound)
    where P_hat_alpha(u) = sqrt(2*alpha+1) * P_alpha(2*u - 1) on [0, 1].
    """
    du = _iv_clamp_nonneg(u_b - u_a)
    if alpha == 0:
        # P_hat_0(u) = 1
        i1 = du * (mp.iv.mpf("0.5") * (u_a + u_b) - u_mid)
        return du, i1, du
    if alpha == 1:
        # P_hat_1(u) = sqrt(3) * (2*u - 1)
        s3 = mp.iv.sqrt(mp.iv.mpf(3))
        i0 = s3 * (u_b * u_b - u_b - (u_a * u_a - u_a))
        # int_{u_a}^{u_b} (u - u_mid)(2u - 1) du = (2/3)*(u^3) - (1/2 + u_mid)*u^2 + u_mid*u
        def _prim1(u: mp.iv.mpf) -> mp.iv.mpf:
            return (mp.iv.mpf(2) / 3) * (u ** 3) - (mp.iv.mpf("0.5") + u_mid) * (u * u) + u_mid * u
        i1 = s3 * (_prim1(u_b) - _prim1(u_a))
        # |P_hat_1(u)| <= sqrt(3)
        return i0, i1, s3 * du
    if alpha == 2:
        # alpha == 2: P_hat_2(u) = sqrt(5) * (6*u^2 - 6*u + 1)
        s5 = mp.iv.sqrt(mp.iv.mpf(5))
        def _prim2_0(u: mp.iv.mpf) -> mp.iv.mpf:
            return 2 * (u ** 3) - 3 * (u * u) + u
        def _prim2_1(u: mp.iv.mpf) -> mp.iv.mpf:
            return (
                mp.iv.mpf("1.5") * (u ** 4)
                - (2 + 2 * u_mid) * (u ** 3)
                + (mp.iv.mpf("0.5") + 3 * u_mid) * (u * u)
                - u_mid * u
            )
        i0 = s5 * (_prim2_0(u_b) - _prim2_0(u_a))
        i1 = s5 * (_prim2_1(u_b) - _prim2_1(u_a))
        return i0, i1, s5 * du
    if alpha == 3:
        # alpha == 3: P_hat_3(u) = sqrt(7) * (20*u^3 - 30*u^2 + 12*u - 1)
        s7 = mp.iv.sqrt(mp.iv.mpf(7))
        def _prim3_0(u: mp.iv.mpf) -> mp.iv.mpf:
            return 5 * (u ** 4) - 10 * (u ** 3) + 6 * (u * u) - u
        def _prim3_1(u: mp.iv.mpf) -> mp.iv.mpf:
            return (
                4 * (u ** 5)
                - (mp.iv.mpf("7.5") + 5 * u_mid) * (u ** 4)
                + (4 + 10 * u_mid) * (u ** 3)
                - (mp.iv.mpf("0.5") + 6 * u_mid) * (u * u)
                + u_mid * u
            )
        i0 = s7 * (_prim3_0(u_b) - _prim3_0(u_a))
        i1 = s7 * (_prim3_1(u_b) - _prim3_1(u_a))
        return i0, i1, s7 * du
    raise ValueError(f"Unsupported Legendre degree alpha={alpha} (must be in 0..3).")


def _enclose_single_block_hs_sq_iv(
    s0_iv: mp.iv.mpf,
    sm_iv: mp.iv.mpf,
    s1_iv: mp.iv.mpf,
    two_L_iv: mp.iv.mpf,
    kernel_bps: Sequence[mp.iv.mpf],
    max_n: int,
    eps_iv: mp.iv.mpf,
    f_at_eps_list: List[mp.iv.mpf],
    params: IvKernelParams,
    f_jet2_eps_list: List[Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]] | None = None,
) -> mp.iv.mpf:
    """
    Rigorous mp.iv enclosure of ||(H_s)_{jk}||_HS^2 = int_{max(0, s0)}^{min(2L, s1)} w_cell(s) * kappa_s(s)^2 ds
    for uniform cell pair width h = s1 - sm = sm - s0, where w_cell(s) = s - s0 on [s0, sm] and s1 - s on [sm, s1].
    """
    lo_active = _iv_max(mp.iv.mpf(0), s0_iv)
    hi_active = _iv_min(two_L_iv, s1_iv)
    if mp.mpf(hi_active.b) <= mp.mpf(lo_active.a):
        return mp.iv.mpf(0)

    interior_bps = [sm_iv] + list(kernel_bps)
    segments = _partition_breakpoints_iv(interior_bps, lo_active, hi_active)
    total = mp.iv.mpf(0)

    for seg_kind, b0, b1 in segments:
        span = _iv_clamp_nonneg(b1 - b0)
        if mp.mpf(span.b) <= 0:
            continue
        if seg_kind in ("corner", "boundary"):
            hull = mp.iv.mpf([b0.a, b1.b])
            k_hull0 = _enclose_kappa_smooth_jet2(
                hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=False, f_jet2_eps_list=f_jet2_eps_list
            )[0]
            w_hull = _iv_clamp_nonneg(_iv_min(hull - s0_iv, s1_iv - hull))
            span_eff = span * mp.iv.mpf([0, 1]) if seg_kind == "boundary" else span
            total += _iv_clamp_nonneg(span_eff * w_hull * (k_hull0 * k_hull0))
            continue

        # Strictly on one side of sm_iv and between kernel breakpoints
        is_right = mp.mpf(b0.a) >= mp.mpf(sm_iv.b)
        min_sig: mp.mpf | None = None
        for n in range(1, max_n + 1):
            ln_n = params.ln_n_iv[n - 1]
            bp_eps = ln_n + eps_iv
            if mp.mpf(b0.a) >= mp.mpf(bp_eps.a):
                dist_n = mp.mpf(b0.a) - mp.mpf(ln_n.b)
                if mp.mpf(0) < dist_n < mp.mpf("0.06"):
                    min_sig = dist_n if min_sig is None else min(min_sig, dist_n)
        is_ramp = any(
            mp.mpf(b0.a) >= mp.mpf(params.ln_n_iv[n - 1].b)
            and mp.mpf(b1.b) <= mp.mpf((params.ln_n_iv[n - 1] + eps_iv).a)
            for n in range(1, max_n + 1)
        )
        span_f = float(span.b)
        sub_pts = [b0]
        if min_sig is not None:
            sig0_f = float(min_sig)
            n_sub = max(8, min(64, int(math.ceil(12.0 * span_f / max(sig0_f, 1e-12)))))
            for idx in range(1, n_sub):
                pt_mid = mp.mpf((b0 + span * (mp.iv.mpf(idx) / n_sub)).mid)
                if mp.mpf(b0.b) < pt_mid < mp.mpf(b1.a) and pt_mid > mp.mpf(sub_pts[-1].b):
                    sub_pts.append(mp.iv.mpf(pt_mid))
        elif is_ramp:
            eps_f = max(float(eps_iv.a), 1e-12)
            n_sub = max(6, min(28, int(math.ceil(8.0 * span_f / eps_f))))
            for idx in range(1, n_sub):
                pt_mid = mp.mpf((b0 + span * (mp.iv.mpf(idx) / n_sub)).mid)
                if mp.mpf(b0.b) < pt_mid < mp.mpf(b1.a) and pt_mid > mp.mpf(sub_pts[-1].b):
                    sub_pts.append(mp.iv.mpf(pt_mid))
        elif span_f > 0.05:
            n_sub = max(2, min(16, int(math.ceil(span_f / 0.02))))
            for idx in range(1, n_sub):
                pt_mid = mp.mpf((b0 + span * (mp.iv.mpf(idx) / n_sub)).mid)
                if mp.mpf(b0.b) < pt_mid < mp.mpf(b1.a) and pt_mid > mp.mpf(sub_pts[-1].b):
                    sub_pts.append(mp.iv.mpf(pt_mid))
        sub_pts.append(b1)

        for p0, p1 in zip(sub_pts[:-1], sub_pts[1:]):
            ds = _iv_clamp_nonneg(p1 - p0)
            if mp.mpf(ds.b) <= 0:
                continue
            mid = mp.iv.mpf("0.5") * (p0 + p1)
            hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
            k_hull = _enclose_kappa_smooth_jet2(
                hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=True, f_jet2_eps_list=f_jet2_eps_list
            )
            k_mid = _enclose_kappa_smooth_jet2(
                mid, max_n, eps_iv, f_at_eps_list, params, need_derivs=False, f_jet2_eps_list=f_jet2_eps_list
            )[0]
            w_mid = _iv_clamp_nonneg((s1_iv - mid) if is_right else (mid - s0_iv))
            w_hull = (_iv_clamp_nonneg((s1_iv - hull) if is_right else (hull - s0_iv)), mp.iv.mpf(-1 if is_right else 1), mp.iv.mpf(0))
            k2_hull = _jet2_mul(k_hull, k_hull)
            integrand_hull = _jet2_mul(w_hull, k2_hull)
            panel = ds * w_mid * (k_mid * k_mid) + (ds ** 3 / 12) * integrand_hull[2]
            total += _iv_clamp_nonneg(panel)
    return total


def _eval_shift_leg_poly_iv(alpha: int, u_iv: mp.iv.mpf) -> mp.iv.mpf:
    """Evaluate orthonormal P_hat_alpha(u) = sqrt(2*alpha+1)*P_alpha(2*u - 1) on [0, 1]."""
    if alpha == 0:
        return mp.iv.mpf(1)
    if alpha == 1:
        val = mp.iv.sqrt(mp.iv.mpf(3)) * (2 * u_iv - 1)
    elif alpha == 2:
        val = mp.iv.sqrt(mp.iv.mpf(5)) * (6 * (u_iv * u_iv) - 6 * u_iv + 1)
    else:
        val = mp.iv.sqrt(mp.iv.mpf(7)) * (((20 * u_iv - 30) * u_iv + 12) * u_iv - 1)
    if mp.mpf(u_iv.a) >= 0 and mp.mpf(u_iv.b) <= 1:
        val = _iv_clamp_sym(val, mp.iv.sqrt(mp.iv.mpf(2 * alpha + 1)))
    return val


def _enclose_left_proj_hs_sq_block_iv(
    s0_iv: mp.iv.mpf,
    s1_iv: mp.iv.mpf,
    h_iv: mp.iv.mpf,
    two_L_iv: mp.iv.mpf,
    d: int,
    kernel_bps: Sequence[mp.iv.mpf],
    max_n: int,
    eps_iv: mp.iv.mpf,
    f_at_eps_list: List[mp.iv.mpf],
    params: IvKernelParams,
    f_jet2_eps_list: List[Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]] | None = None,
) -> mp.iv.mpf:
    """
    Rigorous mp.iv enclosure of ||P_j (H_s)_{jk}||_HS^2 for uniform cell width h = (s1 - s0)/2:
        ||P_j (H_s)_{jk}||_HS^2 = h * sum_{alpha=0}^{d-1} int_0^1 F_alpha(u2)^2 du2,
    where F_alpha(u2) = sqrt(h) * int_0^1 kappa_s(s0 + h*u1 + h*u2) * P_hat_alpha(u1) du1.
    Uses:
      - Exact 2-eval Jet2 closed form when strictly smooth and comfortably away from cusp/bps;
      - Compact smooth 2D subbox Taylor grid when near cusp without straddling any bp;
      - High-resolution 1D breakpoint-split F_alpha(u2) + exact Leibniz variation bound
        ONLY on the few blocks actually straddling breakpoints/boundaries.
    """
    if mp.mpf(s1_iv.b) <= 0 or mp.mpf(s0_iv.a) >= mp.mpf(two_L_iv.b):
        return mp.iv.mpf(0)

    def _box_straddles_bp(sa_iv: mp.iv.mpf, sb_iv: mp.iv.mpf) -> bool:
        if mp.mpf(sa_iv.a) < 0 < mp.mpf(sb_iv.b):
            return True
        if mp.mpf(sa_iv.a) < mp.mpf(two_L_iv.b) and mp.mpf(sb_iv.b) > mp.mpf(two_L_iv.a):
            return True
        for bp in kernel_bps:
            if mp.mpf(sa_iv.a) < mp.mpf(bp.b) and mp.mpf(sb_iv.b) > mp.mpf(bp.a):
                return True
        return False

    all_bps = [mp.iv.mpf(0), two_L_iv] + list(kernel_bps)
    straddles_block = _box_straddles_bp(s0_iv, s1_iv)
    min_dist_bp: mp.mpf | None = None
    for bp in all_bps:
        d0 = min(abs(mp.mpf(s0_iv.a) - mp.mpf(bp.b)), abs(mp.mpf(s1_iv.b) - mp.mpf(bp.a)))
        if mp.mpf(s0_iv.a) <= mp.mpf(bp.b) and mp.mpf(s1_iv.b) >= mp.mpf(bp.a):
            d0 = mp.mpf(0)
        min_dist_bp = d0 if min_dist_bp is None else min(min_dist_bp, d0)

    sqrt_h = mp.iv.sqrt(h_iv)
    h2 = h_iv * h_iv
    h3 = h2 * h_iv

    # Fast exact 2-eval Jet2 branch on strictly smooth far blocks:
    if (not straddles_block) and (min_dist_bp is not None) and (min_dist_bp > max(mp.mpf("0.12"), 20 * mp.mpf(h_iv.b))):
        s_mid = s0_iv + h_iv
        k_mid = _enclose_kappa_smooth_jet2(
            s_mid, max_n, eps_iv, f_at_eps_list, params, need_derivs=True, f_jet2_eps_list=f_jet2_eps_list
        )
        k_hull = _enclose_kappa_smooth_jet2(
            mp.iv.mpf([s0_iv.a, s1_iv.b]), max_n, eps_iv, f_at_eps_list, params, need_derivs=True, f_jet2_eps_list=f_jet2_eps_list
        )
        r2_iv = mp.iv.mpf(max(abs(mp.mpf(k_hull[2].a)), abs(mp.mpf(k_hull[2].b))))
        k0, k1 = k_mid[0], k_mid[1]
        total = mp.iv.mpf(0)

        e0 = (mp.iv.mpf(1) / 3) * sqrt_h * h2 * r2_iv
        k0_abs = mp.iv.mpf(max(abs(mp.mpf(k0.a)), abs(mp.mpf(k0.b))))
        k1_abs = mp.iv.mpf(max(abs(mp.mpf(k1.a)), abs(mp.mpf(k1.b))))
        a0_max = sqrt_h * (k0_abs + mp.iv.mpf("0.5") * k1_abs * h_iv)
        err0 = 2 * a0_max * e0 + e0 * e0
        int_f0_sq = h_iv * (k0 * k0 + (h2 * k1 * k1) / 12) + mp.iv.mpf([-err0.b, err0.b])
        total += _iv_clamp_nonneg(int_f0_sq)

        if d >= 2:
            e1 = (3 * mp.iv.sqrt(mp.iv.mpf(3)) / 16) * sqrt_h * h2 * r2_iv
            a1_max = sqrt_h * h_iv * k1_abs / (2 * mp.iv.sqrt(mp.iv.mpf(3)))
            err1 = 2 * a1_max * e1 + e1 * e1
            int_f1_sq = (h3 * k1 * k1) / 12 + mp.iv.mpf([-err1.b, err1.b])
            total += _iv_clamp_nonneg(int_f1_sq)

        if d >= 3:
            e2 = (mp.iv.sqrt(mp.iv.mpf(5)) / 3) * sqrt_h * h2 * r2_iv
            total += mp.iv.mpf([0, (e2 * e2).b])

        if d >= 4:
            e3 = (sqrt_h * h2 * r2_iv) / mp.iv.sqrt(mp.iv.mpf(5))
            total += mp.iv.mpf([0, (e3 * e3).b])

        return h_iv * total

    # Near-breakpoint or cusp blocks: use exact C^1 (F_alpha, F'_alpha) + TV(kappa_s') quadratic quadrature
    # whenever ramp_mode == 'quad' (globally continuous kappa_s) and s1 <= 2L (no 2L jump inside block).
    gl4_x, gl4_w = _gl4_nodes_weights_iv()
    inv_sqrt_h = 1 / sqrt_h
    inv_h = 1 / h_iv
    p_hat_inf = [mp.iv.sqrt(mp.iv.mpf(2 * alpha + 1)) for alpha in range(d)]

    def _kappa_abs_hull(seg_lo: mp.iv.mpf, seg_hi: mp.iv.mpf) -> mp.iv.mpf:
        if mp.mpf(seg_hi.b) <= 0 or mp.mpf(seg_lo.a) >= mp.mpf(two_L_iv.b):
            return mp.iv.mpf(0)
        act_lo = _iv_max(mp.iv.mpf(0), seg_lo)
        act_hi = _iv_min(two_L_iv, seg_hi)
        if mp.mpf(act_hi.b) <= mp.mpf(act_lo.a):
            return mp.iv.mpf(0)
        hull = mp.iv.mpf([mp.mpf(act_lo.a), mp.mpf(act_hi.b)])
        k0 = _enclose_kappa_smooth_jet2(
            hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=False, f_jet2_eps_list=f_jet2_eps_list
        )[0]
        return mp.iv.mpf(max(abs(mp.mpf(k0.a)), abs(mp.mpf(k0.b))))

    use_c1_quad = (f_jet2_eps_list is None) and (mp.mpf(s1_iv.b) <= mp.mpf(two_L_iv.a))
    if use_c1_quad:
        def _enclose_tv_deriv_on_interval(tv_lo: mp.iv.mpf, tv_hi: mp.iv.mpf) -> mp.iv.mpf:
            """Rigorous upper bound on TV_{[tv_lo, tv_hi]}(kappa_s') for quad-ramp kappa_s on (-inf, 2L)."""
            tv_d = mp.iv.mpf(0)
            if mp.mpf(tv_hi.b) <= 0:
                return tv_d
            act_lo = _iv_max(mp.iv.mpf(0), tv_lo)
            act_hi = _iv_min(two_L_iv, tv_hi)
            # Slope jump at ln(n) and ln(n)+eps inside [tv_lo, tv_hi]
            for n in range(1, max_n + 1):
                ln_n = params.ln_n_iv[n - 1]
                bp_e = ln_n + eps_iv
                if mp.mpf(tv_lo.a) <= mp.mpf(ln_n.b) and mp.mpf(tv_hi.b) >= mp.mpf(ln_n.a):
                    # Jump at ln(n)+ = 2*f_n(eps)/eps
                    tv_d += 2 * abs(f_at_eps_list[n - 1]) / eps_iv
                if mp.mpf(tv_lo.a) <= mp.mpf(bp_e.b) and mp.mpf(tv_hi.b) >= mp.mpf(bp_e.a):
                    # Left slope = 0, right slope = c_n * g_tilde'(eps)
                    r_slope = params.c_norm_iv[n - 1] * g_tilde_jet2(eps_iv, params, need_derivs=True)[1]
                    tv_d += abs(r_slope)
            if mp.mpf(act_hi.b) <= mp.mpf(act_lo.a):
                return tv_d
            segs = _partition_breakpoints_iv(kernel_bps, act_lo, act_hi)
            for s_kind, b0, b1 in segs:
                span = _iv_clamp_nonneg(b1 - b0)
                if mp.mpf(span.b) <= 0:
                    continue
                if s_kind in ("corner", "boundary"):
                    # Any slope jump at ln(n) or ln(n)+eps is already bounded above;
                    # also bound smooth |k''(s)| variation across any continuous subpieces inside [b0, b1].
                    hull_cb = mp.iv.mpf([b0.a, b1.b])
                    eps_a, eps_b = mp.mpf(eps_iv.a), mp.mpf(eps_iv.b)
                    k2_abs_sum = mp.iv.mpf(0)
                    for n in range(1, max_n + 1):
                        ln_n = params.ln_n_iv[n - 1]
                        if mp.mpf(hull_cb.b) <= mp.mpf(ln_n.a):
                            break
                        sig_cb = hull_cb - ln_n
                        sig_a, sig_b = mp.mpf(sig_cb.a), mp.mpf(sig_cb.b)
                        br_k2_max = mp.mpf(0)
                        if sig_b > 0 and sig_a < eps_b:
                            # On quad ramp: k''_n(s) = -2 * f_n(eps) / eps^2
                            r_k2 = abs(2 * f_at_eps_list[n - 1] / (eps_iv * eps_iv))
                            br_k2_max = max(br_k2_max, mp.mpf(r_k2.b))
                        if sig_b >= eps_a:
                            t_lo = max(sig_a, eps_a)
                            t_hi = sig_b
                            if t_lo <= t_hi:
                                t_k2 = 2 * abs(
                                    params.c_norm_iv[n - 1]
                                    * g_tilde_jet2(mp.iv.mpf([t_lo, t_hi]), params, need_derivs=True)[2]
                                )
                                br_k2_max = max(br_k2_max, mp.mpf(t_k2.b))
                        k2_abs_sum += mp.iv.mpf(br_k2_max)
                    tv_d += span * k2_abs_sum
                    continue
                span_f = float(span.b)
                is_ramp = any(
                    mp.mpf(b0.a) >= mp.mpf(params.ln_n_iv[n - 1].b)
                    and mp.mpf(b1.b) <= mp.mpf((params.ln_n_iv[n - 1] + eps_iv).a)
                    for n in range(1, max_n + 1)
                )
                min_sig = None
                for n in range(1, max_n + 1):
                    ln_n = params.ln_n_iv[n - 1]
                    if mp.mpf(b0.a) >= mp.mpf((ln_n + eps_iv).a):
                        dn = mp.mpf(b0.a) - mp.mpf(ln_n.b)
                        if mp.mpf(0) < dn < mp.mpf("0.04"):
                            min_sig = dn if min_sig is None else min(min_sig, dn)
                n_sub = 8 if (is_ramp or min_sig is not None) else max(1, min(4, int(math.ceil(span_f / 0.04))))
                pts = [b0]
                for i in range(1, n_sub):
                    pt_m = mp.mpf((b0 + span * (mp.iv.mpf(i) / n_sub)).mid)
                    if mp.mpf(b0.b) < pt_m < mp.mpf(b1.a) and pt_m > mp.mpf(pts[-1].b):
                        pts.append(mp.iv.mpf(pt_m))
                pts.append(b1)
                for p0, p1 in zip(pts[:-1], pts[1:]):
                    ds = _iv_clamp_nonneg(p1 - p0)
                    if mp.mpf(ds.b) <= 0:
                        continue
                    hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                    k2_h = _enclose_kappa_smooth_jet2(hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=True)[2]
                    # Jet2[2] = k'' / 2, so int |k''(s)| ds <= ds * 2 * max |Jet2[2]|
                    tv_d += ds * 2 * mp.iv.mpf(max(abs(mp.mpf(k2_h.a)), abs(mp.mpf(k2_h.b))))
            return tv_d

        def _eval_F_and_Fp_1d(u2_pt: mp.iv.mpf) -> Tuple[List[mp.iv.mpf], List[mp.iv.mpf]]:
            sa = s0_iv + h_iv * u2_pt
            sb = sa + h_iv
            lo_act = _iv_max(mp.iv.mpf(0), sa)
            hi_act = _iv_min(two_L_iv, sb)
            F_vec = [mp.iv.mpf(0)] * d
            Fp_vec = [mp.iv.mpf(0)] * d
            if mp.mpf(hi_act.b) <= mp.mpf(lo_act.a):
                return F_vec, Fp_vec
            segments = _partition_breakpoints_iv(kernel_bps, lo_act, hi_act)
            for seg_kind, b0, b1 in segments:
                span = _iv_clamp_nonneg(b1 - b0)
                if mp.mpf(span.b) <= 0:
                    continue
                if seg_kind in ("corner", "boundary"):
                    hull = mp.iv.mpf([b0.a, b1.b])
                    kj = _enclose_kappa_smooth_jet2(hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=False)
                    k_h0 = kj[0]
                    span_eff = span * mp.iv.mpf([0, 1]) if seg_kind == "boundary" else span
                    u1_h = (hull - sa) * inv_h
                    u1_h = mp.iv.mpf([max(mp.mpf(0), mp.mpf(u1_h.a)), min(mp.mpf(1), mp.mpf(u1_h.b))])
                    # Rigorous piece-by-piece enclosure of kappa'(s) on hull with zero monotonicity assumption
                    eps_a, eps_b = mp.mpf(eps_iv.a), mp.mpf(eps_iv.b)
                    kp_box = mp.iv.mpf(0)
                    for n in range(1, max_n + 1):
                        ln_n = params.ln_n_iv[n - 1]
                        if mp.mpf(hull.b) <= mp.mpf(ln_n.a):
                            break
                        sig_iv = hull - ln_n
                        sig_a, sig_b = mp.mpf(sig_iv.a), mp.mpf(sig_iv.b)
                        br_lo: mp.mpf | None = None
                        br_hi: mp.mpf | None = None
                        if sig_a <= 0:
                            br_lo, br_hi = mp.mpf(0), mp.mpf(0)
                        if sig_b > 0 and sig_a < eps_b:
                            r_lo = max(mp.mpf(0), sig_a)
                            r_hi = min(sig_b, eps_b)
                            if r_lo <= r_hi:
                                u_r = mp.iv.mpf([r_lo, r_hi]) / eps_iv
                                kp_r = ((2 - 2 * u_r) / eps_iv) * f_at_eps_list[n - 1]
                                br_lo = mp.mpf(kp_r.a) if br_lo is None else min(br_lo, mp.mpf(kp_r.a))
                                br_hi = mp.mpf(kp_r.b) if br_hi is None else max(br_hi, mp.mpf(kp_r.b))
                        if sig_b >= eps_a:
                            t_lo = max(sig_a, eps_a)
                            t_hi = sig_b
                            if t_lo <= t_hi:
                                kp_t = params.c_norm_iv[n - 1] * g_tilde_jet2(
                                    mp.iv.mpf([t_lo, t_hi]), params, need_derivs=True
                                )[1]
                                br_lo = mp.mpf(kp_t.a) if br_lo is None else min(br_lo, mp.mpf(kp_t.a))
                                br_hi = mp.mpf(kp_t.b) if br_hi is None else max(br_hi, mp.mpf(kp_t.b))
                        if br_lo is not None and br_hi is not None:
                            kp_box += mp.iv.mpf([br_lo, br_hi])
                    for alpha in range(d):
                        p_h = _eval_shift_leg_poly_iv(alpha, u1_h)
                        F_vec[alpha] += inv_sqrt_h * span_eff * k_h0 * p_h
                        Fp_vec[alpha] += sqrt_h * span_eff * kp_box * p_h
                    continue

                span_f = float(span.b)
                is_ramp = any(
                    mp.mpf(b0.a) >= mp.mpf(params.ln_n_iv[n - 1].b)
                    and mp.mpf(b1.b) <= mp.mpf((params.ln_n_iv[n - 1] + eps_iv).a)
                    for n in range(1, max_n + 1)
                )
                min_sig = None
                for n in range(1, max_n + 1):
                    ln_n = params.ln_n_iv[n - 1]
                    if mp.mpf(b0.a) >= mp.mpf((ln_n + eps_iv).a):
                        dn = mp.mpf(b0.a) - mp.mpf(ln_n.b)
                        if mp.mpf(0) < dn < mp.mpf("0.04"):
                            min_sig = dn if min_sig is None else min(min_sig, dn)
                sub_pts = [b0]
                if min_sig is not None:
                    n_sub = max(6, min(32, int(math.ceil(8.0 * span_f / max(float(min_sig), 1e-12)))))
                elif is_ramp:
                    n_sub = max(6, min(20, int(math.ceil(8.0 * span_f / max(float(eps_iv.a), 1e-12)))))
                else:
                    n_sub = max(2, min(8, int(math.ceil(span_f / 0.02))))
                for sub_i in range(1, n_sub):
                    pt_m = mp.mpf((b0 + span * (mp.iv.mpf(sub_i) / n_sub)).mid)
                    if mp.mpf(b0.b) < pt_m < mp.mpf(b1.a) and pt_m > mp.mpf(sub_pts[-1].b):
                        sub_pts.append(mp.iv.mpf(pt_m))
                sub_pts.append(b1)

                for p0, p1 in zip(sub_pts[:-1], sub_pts[1:]):
                    ds = _iv_clamp_nonneg(p1 - p0)
                    if mp.mpf(ds.b) <= 0:
                        continue
                    half_ds = mp.iv.mpf("0.5") * ds
                    mid = mp.iv.mpf("0.5") * (p0 + p1)
                    hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                    k_hull = _enclose_kappa_smooth_jet2(hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=True)
                    k_mid = _enclose_kappa_smooth_jet2(mid, max_n, eps_iv, f_at_eps_list, params, need_derivs=True)
                    s_q = [mid + half_ds * xq for xq in gl4_x]
                    k_lin = [k_mid[0] + k_mid[1] * (sq - mid) for sq in s_q]
                    # For F'_alpha: k'(s) = k_mid[1] + 2*k_mid[2]*(s - mid) + rem_deriv (since Jet2[2]=k''/2)
                    kp_lin = [k_mid[1] + 2 * k_mid[2] * (sq - mid) for sq in s_q]
                    kp_rad = 2 * mp.iv.mpf(max(abs(mp.mpf((k_hull[2] - k_mid[2]).a)), abs(mp.mpf((k_hull[2] - k_mid[2]).b)))) * half_ds
                    u_q = [(sq - sa) * inv_h for sq in s_q]
                    u_h = (hull - sa) * inv_h
                    u_h = mp.iv.mpf([max(mp.mpf(0), mp.mpf(u_h.a)), min(mp.mpf(1), mp.mpf(u_h.b))])
                    rem_s = (ds ** 3 / 12) * k_hull[2]
                    for alpha in range(d):
                        gl_s = mp.iv.mpf(0)
                        gl_sp = mp.iv.mpf(0)
                        for q_i in range(4):
                            pq = _eval_shift_leg_poly_iv(alpha, u_q[q_i])
                            gl_s += gl4_w[q_i] * k_lin[q_i] * pq
                            gl_sp += gl4_w[q_i] * kp_lin[q_i] * pq
                        p_uh = _eval_shift_leg_poly_iv(alpha, u_h)
                        F_vec[alpha] += inv_sqrt_h * (half_ds * gl_s + rem_s * p_uh)
                        Fp_vec[alpha] += sqrt_h * (half_ds * gl_sp + ds * mp.iv.mpf([-kp_rad.b, kp_rad.b]) * p_uh)
            return F_vec, Fp_vec

        if straddles_block:
            n_u2_quad = 160
        elif min_dist_bp is not None and min_dist_bp < mp.mpf("0.012"):
            n_u2_quad = 10
        elif min_dist_bp is not None and min_dist_bp < mp.mpf("0.05"):
            n_u2_quad = 4
        else:
            n_u2_quad = 2

        total_u2 = mp.iv.mpf(0)
        h_32 = h_iv * sqrt_h
        for j2 in range(n_u2_quad):
            u2_a = mp.iv.mpf(j2) / n_u2_quad
            u2_b = mp.iv.mpf(j2 + 1) / n_u2_quad
            u2_mid = mp.iv.mpf("0.5") * (u2_a + u2_b)
            du2 = u2_b - u2_a
            du2_2 = du2 * du2
            F_mid, Fp_mid = _eval_F_and_Fp_1d(u2_mid)
            tv_d = _enclose_tv_deriv_on_interval(s0_iv + h_iv * u2_a, s0_iv + h_iv * (1 + u2_b))
            for alpha in range(d):
                K_alpha = h_32 * p_hat_inf[alpha] * tv_d
                E2 = (K_alpha * du2_2) / 8
                Fm = F_mid[alpha]
                Fpm = Fp_mid[alpha]
                Fm_abs = mp.iv.mpf(max(abs(mp.mpf(Fm.a)), abs(mp.mpf(Fm.b))))
                Fpm_abs = mp.iv.mpf(max(abs(mp.mpf(Fpm.a)), abs(mp.mpf(Fpm.b))))
                err_u2 = du2 * (
                    (mp.iv.mpf(2) / 3) * Fm_abs * E2
                    + mp.iv.mpf("0.25") * Fpm_abs * du2 * E2
                    + (E2 * E2) / 5
                )
                panel_sq = du2 * (Fm * Fm + (Fpm * Fpm * du2_2) / 12) + mp.iv.mpf([-err_u2.b, err_u2.b])
                total_u2 += _iv_clamp_nonneg(panel_sq)
        return h_iv * total_u2

    # Smooth near-bp fallback (only for s1 > 2L or non-continuous ramp): compact 2D subbox Taylor grid
    if not straddles_block:
        n_sub_2d = 8 if (min_dist_bp is not None and min_dist_bp < mp.mpf("0.012")) else 4
        total_u2 = mp.iv.mpf(0)
        for j2 in range(n_sub_2d):
            u2_a = mp.iv.mpf(j2) / n_sub_2d
            u2_b = mp.iv.mpf(j2 + 1) / n_sub_2d
            u2_mid = mp.iv.mpf("0.5") * (u2_a + u2_b)
            du2 = u2_b - u2_a
            du2_half_iv = mp.iv.mpf(
                max(
                    abs(mp.mpf((u2_b - u2_mid).a)),
                    abs(mp.mpf((u2_b - u2_mid).b)),
                    abs(mp.mpf((u2_a - u2_mid).a)),
                    abs(mp.mpf((u2_a - u2_mid).b)),
                )
            )
            c0_list = [mp.iv.mpf(0)] * d
            c1_list = [mp.iv.mpf(0)] * d
            rem_list = [mp.iv.mpf(0)] * d
            for j1 in range(n_sub_2d):
                u1_a = mp.iv.mpf(j1) / n_sub_2d
                u1_b = mp.iv.mpf(j1 + 1) / n_sub_2d
                u1_m = mp.iv.mpf("0.5") * (u1_a + u1_b)
                du1_half_iv = mp.iv.mpf(
                    max(
                        abs(mp.mpf((u1_b - u1_m).a)),
                        abs(mp.mpf((u1_b - u1_m).b)),
                        abs(mp.mpf((u1_a - u1_m).a)),
                        abs(mp.mpf((u1_a - u1_m).b)),
                    )
                )
                s_lo = s0_iv + h_iv * (u1_a + u2_a)
                s_hi = s0_iv + h_iv * (u1_b + u2_b)
                s_hull = mp.iv.mpf([mp.mpf(s_lo.a), mp.mpf(s_hi.b)])
                s_center = s0_iv + h_iv * (u1_m + u2_mid)
                k_cen = _enclose_kappa_smooth_jet2(
                    s_center, max_n, eps_iv, f_at_eps_list, params, need_derivs=True, f_jet2_eps_list=f_jet2_eps_list
                )
                k_hul = _enclose_kappa_smooth_jet2(
                    s_hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=True, f_jet2_eps_list=f_jet2_eps_list
                )
                r2_abs = mp.iv.mpf(max(abs(mp.mpf(k_hul[2].a)), abs(mp.mpf(k_hul[2].b))))
                disp_iv = du1_half_iv + du2_half_iv
                max_disp_sq = disp_iv * disp_iv
                rem_k_rad = h2 * r2_abs * max_disp_sq
                moments = [_shift_leg_moments_on_subpanel(alpha, u1_a, u1_b, u1_m) for alpha in range(d)]
                for alpha in range(d):
                    i0, i1, iabs = moments[alpha]
                    c0_list[alpha] += k_cen[0] * i0 + h_iv * k_cen[1] * i1
                    c1_list[alpha] += h_iv * k_cen[1] * i0
                    rem_list[alpha] += rem_k_rad * iabs
            for alpha in range(d):
                c0 = sqrt_h * c0_list[alpha]
                c1 = sqrt_h * c1_list[alpha]
                rem_iv = sqrt_h * rem_list[alpha]
                c0_abs = mp.iv.mpf(max(abs(mp.mpf(c0.a)), abs(mp.mpf(c0.b))))
                c1_abs = mp.iv.mpf(max(abs(mp.mpf(c1.a)), abs(mp.mpf(c1.b))))
                f_max = c0_abs + mp.iv.mpf("0.5") * c1_abs * du2
                err_panel = du2 * (2 * f_max * rem_iv + rem_iv * rem_iv)
                panel_sq = du2 * (c0 * c0 + (c1 * c1 * du2 * du2) / 12) + mp.iv.mpf([-err_panel.b, err_panel.b])
                total_u2 += _iv_clamp_nonneg(panel_sq)
        return h_iv * total_u2

    # Breakpoint / boundary straddling blocks (~2-6 out of 2*nc-1):
    # Exact 1D breakpoint-partitioned F_alpha(u2) at panel midpoints + BV shift TV bound (O(du2), zero 1/h!).
    gl4_x, gl4_w = _gl4_nodes_weights_iv()
    inv_sqrt_h = 1 / sqrt_h
    inv_h = 1 / h_iv
    p_hat_inf = [mp.iv.sqrt(mp.iv.mpf(2 * alpha + 1)) for alpha in range(d)]

    def _kappa_abs_hull(seg_lo: mp.iv.mpf, seg_hi: mp.iv.mpf) -> mp.iv.mpf:
        if mp.mpf(seg_hi.b) <= 0 or mp.mpf(seg_lo.a) >= mp.mpf(two_L_iv.b):
            return mp.iv.mpf(0)
        act_lo = _iv_max(mp.iv.mpf(0), seg_lo)
        act_hi = _iv_min(two_L_iv, seg_hi)
        if mp.mpf(act_hi.b) <= mp.mpf(act_lo.a):
            return mp.iv.mpf(0)
        hull = mp.iv.mpf([mp.mpf(act_lo.a), mp.mpf(act_hi.b)])
        k0 = _enclose_kappa_smooth_jet2(
            hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=False, f_jet2_eps_list=f_jet2_eps_list
        )[0]
        return mp.iv.mpf(max(abs(mp.mpf(k0.a)), abs(mp.mpf(k0.b))))

    def _enclose_tv_on_interval(tv_lo: mp.iv.mpf, tv_hi: mp.iv.mpf) -> mp.iv.mpf:
        """Rigorous upper bound on total variation TV_{[tv_lo, tv_hi]}(kappa_s * 1_{(0, 2L)})."""
        tv = mp.iv.mpf(0)
        if mp.mpf(tv_hi.b) <= 0 or mp.mpf(tv_lo.a) >= mp.mpf(two_L_iv.b):
            return tv
        # Boundary jumps at 0 (only when discontinuous ramp is used) and 2L
        if f_jet2_eps_list is not None and mp.mpf(tv_lo.a) <= 0 < mp.mpf(tv_hi.b):
            tv += _kappa_abs_hull(mp.iv.mpf(0), _iv_min(tv_hi, eps_iv * mp.iv.mpf("0.25")))
        if mp.mpf(tv_lo.a) < mp.mpf(two_L_iv.b) and mp.mpf(two_L_iv.a) <= mp.mpf(tv_hi.b):
            tv += _kappa_abs_hull(_iv_max(two_L_iv - h_iv * mp.iv.mpf("0.1"), tv_lo), two_L_iv)
        act_lo = _iv_max(mp.iv.mpf(0), tv_lo)
        act_hi = _iv_min(two_L_iv, tv_hi)
        if mp.mpf(act_hi.b) <= mp.mpf(act_lo.a):
            return tv
        segs = _partition_breakpoints_iv(kernel_bps, act_lo, act_hi)
        for s_kind, b0, b1 in segs:
            span = _iv_clamp_nonneg(b1 - b0)
            if mp.mpf(span.b) <= 0:
                continue
            if s_kind in ("corner", "boundary"):
                tv += 2 * _kappa_abs_hull(b0, b1)
                continue
            span_f = float(span.b)
            is_ramp = any(
                mp.mpf(b0.a) >= mp.mpf(params.ln_n_iv[n - 1].b)
                and mp.mpf(b1.b) <= mp.mpf((params.ln_n_iv[n - 1] + eps_iv).a)
                for n in range(1, max_n + 1)
            )
            min_sig = None
            for n in range(1, max_n + 1):
                ln_n = params.ln_n_iv[n - 1]
                if mp.mpf(b0.a) >= mp.mpf((ln_n + eps_iv).a):
                    dn = mp.mpf(b0.a) - mp.mpf(ln_n.b)
                    if mp.mpf(0) < dn < mp.mpf("0.04"):
                        min_sig = dn if min_sig is None else min(min_sig, dn)
            n_sub = 8 if (is_ramp or min_sig is not None) else max(1, min(4, int(math.ceil(span_f / 0.05))))
            pts = [b0]
            for i in range(1, n_sub):
                pt_m = mp.mpf((b0 + span * (mp.iv.mpf(i) / n_sub)).mid)
                if mp.mpf(b0.b) < pt_m < mp.mpf(b1.a) and pt_m > mp.mpf(pts[-1].b):
                    pts.append(mp.iv.mpf(pt_m))
            pts.append(b1)
            for p0, p1 in zip(pts[:-1], pts[1:]):
                ds = _iv_clamp_nonneg(p1 - p0)
                if mp.mpf(ds.b) <= 0:
                    continue
                hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                k1_h = _enclose_kappa_smooth_jet2(
                    hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=True, f_jet2_eps_list=f_jet2_eps_list
                )[1]
                tv += ds * mp.iv.mpf(max(abs(mp.mpf(k1_h.a)), abs(mp.mpf(k1_h.b))))
        return tv

    def _eval_F_1d(u2_pt: mp.iv.mpf) -> List[mp.iv.mpf]:
        sa = s0_iv + h_iv * u2_pt
        sb = sa + h_iv
        lo_act = _iv_max(mp.iv.mpf(0), sa)
        hi_act = _iv_min(two_L_iv, sb)
        F_vec = [mp.iv.mpf(0)] * d
        if mp.mpf(hi_act.b) <= mp.mpf(lo_act.a):
            return F_vec
        segments = _partition_breakpoints_iv(kernel_bps, lo_act, hi_act)
        for seg_kind, b0, b1 in segments:
            span = _iv_clamp_nonneg(b1 - b0)
            if mp.mpf(span.b) <= 0:
                continue
            if seg_kind in ("corner", "boundary"):
                hull = mp.iv.mpf([b0.a, b1.b])
                k_h0 = _enclose_kappa_smooth_jet2(
                    hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=False, f_jet2_eps_list=f_jet2_eps_list
                )[0]
                span_eff = span * mp.iv.mpf([0, 1]) if seg_kind == "boundary" else span
                u1_h = (hull - sa) * inv_h
                u1_h = mp.iv.mpf([max(mp.mpf(0), mp.mpf(u1_h.a)), min(mp.mpf(1), mp.mpf(u1_h.b))])
                for alpha in range(d):
                    F_vec[alpha] += inv_sqrt_h * span_eff * k_h0 * _eval_shift_leg_poly_iv(alpha, u1_h)
                continue

            span_f = float(span.b)
            is_ramp = any(
                mp.mpf(b0.a) >= mp.mpf(params.ln_n_iv[n - 1].b)
                and mp.mpf(b1.b) <= mp.mpf((params.ln_n_iv[n - 1] + eps_iv).a)
                for n in range(1, max_n + 1)
            )
            min_sig = None
            for n in range(1, max_n + 1):
                ln_n = params.ln_n_iv[n - 1]
                if mp.mpf(b0.a) >= mp.mpf((ln_n + eps_iv).a):
                    dn = mp.mpf(b0.a) - mp.mpf(ln_n.b)
                    if mp.mpf(0) < dn < mp.mpf("0.04"):
                        min_sig = dn if min_sig is None else min(min_sig, dn)
            sub_pts = [b0]
            if min_sig is not None:
                n_sub = max(4, min(24, int(math.ceil(6.0 * span_f / max(float(min_sig), 1e-12)))))
            elif is_ramp:
                n_sub = max(4, min(16, int(math.ceil(6.0 * span_f / max(float(eps_iv.a), 1e-12)))))
            else:
                n_sub = max(1, min(8, int(math.ceil(span_f / 0.02))))
            for sub_i in range(1, n_sub):
                pt_m = mp.mpf((b0 + span * (mp.iv.mpf(sub_i) / n_sub)).mid)
                if mp.mpf(b0.b) < pt_m < mp.mpf(b1.a) and pt_m > mp.mpf(sub_pts[-1].b):
                    sub_pts.append(mp.iv.mpf(pt_m))
            sub_pts.append(b1)

            for p0, p1 in zip(sub_pts[:-1], sub_pts[1:]):
                ds = _iv_clamp_nonneg(p1 - p0)
                if mp.mpf(ds.b) <= 0:
                    continue
                half_ds = mp.iv.mpf("0.5") * ds
                mid = mp.iv.mpf("0.5") * (p0 + p1)
                hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                k_hull = _enclose_kappa_smooth_jet2(
                    hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=True, f_jet2_eps_list=f_jet2_eps_list
                )
                k_mid = _enclose_kappa_smooth_jet2(
                    mid, max_n, eps_iv, f_at_eps_list, params, need_derivs=True, f_jet2_eps_list=f_jet2_eps_list
                )
                s_q = [mid + half_ds * xq for xq in gl4_x]
                k_lin = [k_mid[0] + k_mid[1] * (sq - mid) for sq in s_q]
                u_q = [(sq - sa) * inv_h for sq in s_q]
                u_h = (hull - sa) * inv_h
                u_h = mp.iv.mpf([max(mp.mpf(0), mp.mpf(u_h.a)), min(mp.mpf(1), mp.mpf(u_h.b))])
                rem_s = (ds ** 3 / 12) * k_hull[2]
                for alpha in range(d):
                    gl_s = mp.iv.mpf(0)
                    for q_i in range(4):
                        gl_s += gl4_w[q_i] * k_lin[q_i] * _eval_shift_leg_poly_iv(alpha, u_q[q_i])
                    F_vec[alpha] += inv_sqrt_h * (half_ds * gl_s + rem_s * _eval_shift_leg_poly_iv(alpha, u_h))
        return F_vec

    # Precompute block TV once for speed, or per-panel TV for ultra sharpness!
    n_u2_1d = 224
    total_u2 = mp.iv.mpf(0)
    for j2 in range(n_u2_1d):
        u2_a = mp.iv.mpf(j2) / n_u2_1d
        u2_b = mp.iv.mpf(j2 + 1) / n_u2_1d
        u2_mid = mp.iv.mpf("0.5") * (u2_a + u2_b)
        du2 = u2_b - u2_a
        F_mid = _eval_F_1d(u2_mid)
        tv_panel = _enclose_tv_on_interval(s0_iv + h_iv * u2_a, s0_iv + h_iv * (1 + u2_b))
        for alpha in range(d):
            # Exact BV shift Lipschitz: |F_alpha(u2) - F_alpha(u2_mid)| <= sqrt(h)*sqrt(2*alpha+1)*|u2 - u2_mid|*TV
            M_alpha = sqrt_h * p_hat_inf[alpha] * tv_panel
            E_alpha = mp.iv.mpf("0.5") * du2 * M_alpha
            Fm = F_mid[alpha]
            Fm_abs = mp.iv.mpf(max(abs(mp.mpf(Fm.a)), abs(mp.mpf(Fm.b))))
            err_u2 = du2 * (Fm_abs * E_alpha + (E_alpha * E_alpha) / 3)
            panel_sq = du2 * (Fm * Fm) + mp.iv.mpf([-err_u2.b, err_u2.b])
            total_u2 += _iv_clamp_nonneg(panel_sq)

    return h_iv * total_u2


def _assemble_galerkin_blocks_fast_iv(
    a: float,
    omega: float,
    eps: float,
    n_cells: int,
    poly_deg: int,
    dps: int,
    ramp_mode: str = "quad",
) -> Tuple[
    mp.iv.mpf,
    List[mp.iv.mpf],
    List[mp.iv.mpf],
    List[mp.iv.mpf],
    np.ndarray,
    np.ndarray,
]:
    """
    Fast uniform-grid interval assembly returning:
      (schur_iv, hs_m_sq_list, hq_m_sq_list, blk_frob_sq_list, H_mid_blocks, H_rad_blocks)
    with optional C^2 Taylor cusp-extension ramp (`ramp_mode='taylor2'`).
    """
    if ramp_mode not in ("quad", "taylor2"):
        raise ValueError(f"Unknown ramp_mode={ramp_mode!r}")

    a_iv = mp.iv.mpf(str(a))
    L_iv = mp.iv.log(a_iv)
    two_L_iv = 2 * L_iv
    eps_iv = mp.iv.mpf(str(eps))
    if mp.mpf(eps_iv.b) >= mp.mpf(two_L_iv.a):
        raise ValueError(f"eps={eps} must be strictly smaller than 2*ln(a)={float(two_L_iv.a):.6f}")

    max_n = max(1, int(mp.floor(mp.mpf(a_iv.b) ** 2)) + 2)
    params = make_iv_kernel_params(str(omega), max_n)
    f_jet2_eps_list = (
        [_jet2_scale(params.c_norm_iv[n - 1], g_tilde_jet2(eps_iv, params, need_derivs=True)) for n in range(1, max_n + 1)]
        if ramp_mode == "taylor2"
        else None
    )
    f_at_eps_list = (
        [fj[0] for fj in f_jet2_eps_list]
        if f_jet2_eps_list is not None
        else [params.c_norm_iv[n - 1] * g_tilde_jet2(eps_iv, params, need_derivs=False)[0] for n in range(1, max_n + 1)]
    )

    schur_iv = _enclose_cusp_schur_iv(L_iv, eps_iv, max_n, f_at_eps_list, params, f_jet2_eps_list=f_jet2_eps_list)
    conv_polys = _build_exact_kernel_conv_polys(poly_deg)
    gl_q_x, gl_q_w = _gl5_nodes_weights_iv() if poly_deg >= 3 else _gl4_nodes_weights_iv()
    h_iv = two_L_iv / n_cells
    inv_h_iv = mp.iv.mpf(n_cells) / two_L_iv
    d = poly_deg + 1

    kernel_bps: List[mp.iv.mpf] = []
    for n in range(1, max_n + 1):
        ln_n = params.ln_n_iv[n - 1]
        kernel_bps.append(ln_n)
        kernel_bps.append(ln_n + eps_iv)

    hs_m_sq_list: List[mp.iv.mpf] = []
    hq_m_sq_list: List[mp.iv.mpf] = []
    blk_frob_sq_list: List[mp.iv.mpf] = []
    blocks_mid = np.zeros((2 * n_cells - 1, d, d), dtype=float)
    blocks_rad = np.zeros((2 * n_cells - 1, d, d), dtype=float)

    for m in range(2 * n_cells - 1):
        s0_iv = -two_L_iv + m * h_iv
        s_mid_iv = s0_iv + h_iv
        s_hi_iv = s0_iv + 2 * h_iv
        blk = [[mp.iv.mpf(0)] * d for _ in range(d)]

        if mp.mpf(s_hi_iv.b) <= 0:
            hs_m_sq_list.append(mp.iv.mpf(0))
            hq_m_sq_list.append(mp.iv.mpf(0))
            blk_frob_sq_list.append(mp.iv.mpf(0))
            continue

        hs_m_sq_list.append(
            _enclose_single_block_hs_sq_iv(
                s0_iv, s_mid_iv, s_hi_iv, two_L_iv, kernel_bps, max_n, eps_iv, f_at_eps_list, params, f_jet2_eps_list=f_jet2_eps_list
            )
        )
        hq_m_sq_list.append(
            _enclose_left_proj_hs_sq_block_iv(
                s0_iv, s_hi_iv, h_iv, two_L_iv, d, kernel_bps, max_n, eps_iv, f_at_eps_list, params, f_jet2_eps_list=f_jet2_eps_list
            )
        )

        lo_active = _iv_max(mp.iv.mpf(0), s0_iv)
        hi_active = _iv_min(two_L_iv, s_hi_iv)
        if mp.mpf(hi_active.b) > mp.mpf(lo_active.a):
            interior_bps = [s_mid_iv] + kernel_bps
            segments = _partition_breakpoints_iv(interior_bps, lo_active, hi_active)

            for seg_kind, b0, b1 in segments:
                span = _iv_clamp_nonneg(b1 - b0)
                if mp.mpf(span.b) <= 0:
                    continue
                if seg_kind in ("corner", "boundary"):
                    hull = mp.iv.mpf([b0.a, b1.b])
                    k_hull0 = _enclose_kappa_smooth_jet2(
                        hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=False, f_jet2_eps_list=f_jet2_eps_list
                    )[0]
                    tau_hull = (hull - s0_iv) * inv_h_iv
                    tau_lo, tau_hi = mp.mpf(tau_hull.a), mp.mpf(tau_hull.b)
                    span_eff = span * mp.iv.mpf([0, 1]) if seg_kind == "boundary" else span
                    for alpha in range(d):
                        for beta in range(alpha, d):
                            c_left, c_right = conv_polys[(alpha, beta)]
                            phi_lo_part: mp.mpf | None = None
                            phi_hi_part: mp.mpf | None = None
                            if tau_lo <= 1 and tau_hi >= 0:
                                l_lo, l_hi = max(mp.mpf(0), tau_lo), min(mp.mpf(1), tau_hi)
                                if l_lo <= l_hi:
                                    p_l = _iv_clamp_sym(_eval_poly_iv(c_left, mp.iv.mpf([l_lo, l_hi])), mp.mpf(1))
                                    phi_lo_part, phi_hi_part = mp.mpf(p_l.a), mp.mpf(p_l.b)
                            if tau_hi >= 1 and tau_lo <= 2:
                                r_lo, r_hi = max(mp.mpf(1), tau_lo), min(mp.mpf(2), tau_hi)
                                if r_lo <= r_hi:
                                    p_r = _iv_clamp_sym(_eval_poly_iv(c_right, 2 - mp.iv.mpf([r_lo, r_hi])), mp.mpf(1))
                                    phi_lo_part = mp.mpf(p_r.a) if phi_lo_part is None else min(phi_lo_part, mp.mpf(p_r.a))
                                    phi_hi_part = mp.mpf(p_r.b) if phi_hi_part is None else max(phi_hi_part, mp.mpf(p_r.b))
                            if phi_lo_part is not None and phi_hi_part is not None:
                                panel_val = span_eff * k_hull0 * mp.iv.mpf([phi_lo_part, phi_hi_part])
                                blk[alpha][beta] += panel_val
                                if alpha != beta:
                                    blk[beta][alpha] += panel_val
                    continue

                is_right = mp.mpf(b0.a) >= mp.mpf(s_mid_iv.b)
                min_sig_nonramp: mp.mpf | None = None
                for n in range(1, max_n + 1):
                    ln_n = params.ln_n_iv[n - 1]
                    bp_eps = ln_n + eps_iv
                    if mp.mpf(b0.a) >= mp.mpf(bp_eps.a):
                        dist_n = mp.mpf(b0.a) - mp.mpf(ln_n.b)
                        if mp.mpf(0) < dist_n < mp.mpf("0.06"):
                            min_sig_nonramp = dist_n if min_sig_nonramp is None else min(min_sig_nonramp, dist_n)
                is_ramp = any(
                    mp.mpf(b0.a) >= mp.mpf(params.ln_n_iv[n - 1].b)
                    and mp.mpf(b1.b) <= mp.mpf((params.ln_n_iv[n - 1] + eps_iv).a)
                    for n in range(1, max_n + 1)
                )
                is_pure_quad = (
                    (f_jet2_eps_list is None)
                    and is_ramp
                    and (mp.mpf(b1.b) <= mp.mpf(params.ln_n_iv[1].a) if max_n >= 2 else True)
                )
                span_f = float(span.b)
                sub_pts = [b0]
                if min_sig_nonramp is not None:
                    sig0_f = float(min_sig_nonramp)
                    tiny_sig = min_sig_nonramp < mp.mpf("0.002")
                    if span_f <= (2.5 if tiny_sig else 2.0) * sig0_f:
                        mult_sub = 40.0 if tiny_sig else 16.0
                        cap_sub = 128 if tiny_sig else 64
                        min_sub = 24 if tiny_sig else (12 if span_f <= 0.25 * sig0_f else 16)
                        n_sub = max(min_sub, min(cap_sub, int(math.ceil(mult_sub * span_f / max(sig0_f, 1e-12)))))
                        for sub_idx in range(1, n_sub):
                            pt_mid = mp.mpf((b0 + span * (mp.iv.mpf(sub_idx) / n_sub)).mid)
                            if mp.mpf(b0.b) < pt_mid < mp.mpf(b1.a) and pt_mid > mp.mpf(sub_pts[-1].b):
                                sub_pts.append(mp.iv.mpf(pt_mid))
                    else:
                        if tiny_sig:
                            ratio = mp.mpf("1.06")
                        elif min_sig_nonramp < mp.mpf("0.01"):
                            ratio = mp.mpf("1.12")
                        else:
                            ratio = mp.mpf("1.18")
                        cur_sig = min_sig_nonramp
                        cap_off = min(mp.mpf(span.a), mp.mpf("0.12"))
                        while True:
                            cur_sig = cur_sig * ratio
                            off = cur_sig - min_sig_nonramp
                            if off >= cap_off:
                                break
                            pt_mid = mp.mpf((b0 + off).mid)
                            if mp.mpf(b0.b) < pt_mid < mp.mpf(b1.a) and pt_mid > mp.mpf(sub_pts[-1].b):
                                sub_pts.append(mp.iv.mpf(pt_mid))
                        rem_start = sub_pts[-1]
                        rem_span = _iv_clamp_nonneg(b1 - rem_start)
                        rem_f = float(rem_span.b)
                        if rem_f > 0.0:
                            n_rem = max(4, min(24, int(math.ceil(rem_f / 0.02))))
                            for sub_idx in range(1, n_rem):
                                pt_mid = mp.mpf((rem_start + rem_span * (mp.iv.mpf(sub_idx) / n_rem)).mid)
                                if mp.mpf(b0.b) < pt_mid < mp.mpf(b1.a) and pt_mid > mp.mpf(sub_pts[-1].b):
                                    sub_pts.append(mp.iv.mpf(pt_mid))
                elif is_pure_quad:
                    for sub_idx in range(1, 4):
                        pt_mid = mp.mpf((b0 + span * (mp.iv.mpf(sub_idx) / 4)).mid)
                        if mp.mpf(b0.b) < pt_mid < mp.mpf(b1.a) and pt_mid > mp.mpf(sub_pts[-1].b):
                            sub_pts.append(mp.iv.mpf(pt_mid))
                elif is_ramp:
                    eps_f = max(float(eps_iv.a), 1e-12)
                    n_sub = max(6, min(28, int(math.ceil(8.0 * span_f / eps_f))))
                    for sub_idx in range(1, n_sub):
                        pt_mid = mp.mpf((b0 + span * (mp.iv.mpf(sub_idx) / n_sub)).mid)
                        if mp.mpf(b0.b) < pt_mid < mp.mpf(b1.a) and pt_mid > mp.mpf(sub_pts[-1].b):
                            sub_pts.append(mp.iv.mpf(pt_mid))
                elif span_f > 0.05:
                    n_sub = max(2, min(16, int(math.ceil(span_f / 0.02))))
                    for sub_idx in range(1, n_sub):
                        pt_mid = mp.mpf((b0 + span * (mp.iv.mpf(sub_idx) / n_sub)).mid)
                        if mp.mpf(b0.b) < pt_mid < mp.mpf(b1.a) and pt_mid > mp.mpf(sub_pts[-1].b):
                            sub_pts.append(mp.iv.mpf(pt_mid))
                sub_pts.append(b1)

                for p0, p1 in zip(sub_pts[:-1], sub_pts[1:]):
                    ds = _iv_clamp_nonneg(p1 - p0)
                    if mp.mpf(ds.b) <= 0:
                        continue
                    half_ds = mp.iv.mpf("0.5") * ds
                    mid = mp.iv.mpf("0.5") * (p0 + p1)
                    hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                    k_hull = _enclose_kappa_smooth_jet2(
                        hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=True, f_jet2_eps_list=f_jet2_eps_list
                    )
                    k_mid = _enclose_kappa_smooth_jet2(
                        mid, max_n, eps_iv, f_at_eps_list, params, need_derivs=True, f_jet2_eps_list=f_jet2_eps_list
                    )
                    tau_hull = (hull - s0_iv) * inv_h_iv
                    tau_arg_hull = (2 - tau_hull) if is_right else tau_hull
                    s_q_list = [mid + half_ds * xq for xq in gl_q_x]
                    if is_pure_quad:
                        # On n=1 quad ramp, kappa_s is an exact degree-2 polynomial and gl_q is exact up to deg 7 (deg<=2) / deg 9 (deg=3).
                        k_lin_q = [k_mid[0] + k_mid[1] * (sq - mid) + k_mid[2] * (sq - mid) * (sq - mid) for sq in s_q_list]
                        rem_scale = mp.iv.mpf(0)
                    else:
                        k_lin_q = [k_mid[0] + k_mid[1] * (sq - mid) for sq in s_q_list]
                        rem_scale = (ds ** 3 / 12) * k_hull[2]
                    tau_arg_q = [
                        (2 - (sq - s0_iv) * inv_h_iv) if is_right else ((sq - s0_iv) * inv_h_iv)
                        for sq in s_q_list
                    ]
                    n_gl_q = len(gl_q_x)
                    for alpha in range(d):
                        for beta in range(alpha, d):
                            c_left, c_right = conv_polys[(alpha, beta)]
                            coeffs = c_right if is_right else c_left
                            gl_sum = mp.iv.mpf(0)
                            for q_idx in range(n_gl_q):
                                gl_sum += gl_q_w[q_idx] * k_lin_q[q_idx] * _eval_poly_iv(coeffs, tau_arg_q[q_idx])
                            phi_hull = _iv_clamp_sym(_eval_poly_iv(coeffs, tau_arg_hull), mp.mpf(1))
                            panel_val = half_ds * gl_sum + rem_scale * phi_hull
                            blk[alpha][beta] += panel_val
                            if alpha != beta:
                                blk[beta][alpha] += panel_val

        blk_sq_lb = mp.iv.mpf(0)
        blk_sq_ub = mp.iv.mpf(0)
        for alpha in range(d):
            for beta in range(d):
                iv_val = blk[alpha][beta]
                va, vb = mp.mpf(iv_val.a), mp.mpf(iv_val.b)
                mig = mp.iv.mpf(0) if (va <= 0 <= vb) else mp.iv.mpf(min(abs(va), abs(vb)))
                mag = mp.iv.mpf(max(abs(va), abs(vb)))
                blk_sq_lb += mig * mig
                blk_sq_ub += mag * mag
                mid_f = float(mp.mpf("0.5") * (va + vb))
                rad_mp = max(abs(va - mp.mpf(mid_f)), abs(vb - mp.mpf(mid_f)))
                blocks_mid[m, alpha, beta] = mid_f
                blocks_rad[m, alpha, beta] = float(rad_mp) * (1.0 + 1e-12) + 1e-16
        blk_frob_sq_list.append(mp.iv.mpf([blk_sq_lb.a, blk_sq_ub.b]))

    return schur_iv, hs_m_sq_list, hq_m_sq_list, blk_frob_sq_list, blocks_mid, blocks_rad


def certify_suzuki_contraction_block_schur_iv(
    a: float,
    omega: float,
    eps: float = 0.00045,
    n_cells: int = 500,
    poly_deg: int = 2,
    dps: int = 35,
    ramp_mode: str = "quad",
) -> BlockSchurCertificateIV:
    """
    Unconditional (zero-RH) `mpmath.iv` contraction proof using the exact 2x2 self-adjoint
    Schur block norm bound over orthogonal complement V_M (+) V_M^perp combined with
    per-cell block-Schur row sums:
        ||H_s||_2 <= lambda_max( [[||A||_2, B_row], [B_row, D_row]] ),
        ||H_{omega,a}||_2 <= ||H_cusp^{(eps)}||_Schur + ||H_s||_2.
    Converts linear O(sqrt(n_c) * eta) global HS tail into quadratic O(eta^2 / ||A||_2).
    """
    if a <= 1.0:
        raise ValueError("a must be strictly greater than 1.0.")
    if not (0.0 < omega < 0.5):
        raise ValueError("Critical-strip certification requires 0 < omega < 0.5.")
    if poly_deg not in (0, 1, 2, 3):
        raise ValueError("poly_deg must be 0, 1, 2, or 3.")

    with mp.workdps(dps):
        mp.iv.dps = dps
        d = poly_deg + 1
        M = n_cells * d
        schur_iv, hs_m_sq, hq_m_sq, blk_frob_sq, blocks_mid, blocks_rad = _assemble_galerkin_blocks_fast_iv(
            a, omega, eps, n_cells, poly_deg, dps, ramp_mode=ramp_mode
        )

        # Exact orthogonal block decomposition per cell pair (j, k) on uniform cells of equal width h:
        #   ||P_j (H_s)_{jk}||_HS == ||(H_s)_{jk} P_k||_HS  (by kernel symmetry K(s) = K(t1+t2)).
        # Therefore:
        #   ||P_j (H_s)_{jk} (I - P_k)||_HS^2 = ||P_j (H_s)_{jk}||_HS^2 - ||P_j (H_s)_{jk} P_k||_F^2,
        #   ||(I - P_j)(H_s)_{jk}(I - P_k)||_HS^2 = ||(H_s)_{jk}||_HS^2 - 2||P_j (H_s)_{jk}||_HS^2 + ||P_j (H_s)_{jk} P_k||_F^2
        #                                         <= min(HS^2 - HQ^2, HS^2 - 2*HQ^2 + ||P_j H_s P_k||_F^2).
        b_err_m: List[mp.iv.mpf] = []
        d_err_m: List[mp.iv.mpf] = []
        for m in range(2 * n_cells - 1):
            b_sq_ub = max(mp.mpf(0), mp.mpf((hq_m_sq[m] - blk_frob_sq[m]).b))
            b_err_m.append(mp.iv.sqrt(mp.iv.mpf([0, b_sq_ub])))
            d_sq_cand1 = mp.mpf((hs_m_sq[m] - hq_m_sq[m]).b)
            d_sq_cand2 = mp.mpf((hs_m_sq[m] - 2 * hq_m_sq[m] + blk_frob_sq[m]).b)
            d_sq_ub = max(mp.mpf(0), min(d_sq_cand1, d_sq_cand2))
            d_err_m.append(mp.iv.sqrt(mp.iv.mpf([0, d_sq_ub])))

        b_row_iv = mp.iv.mpf(0)
        d_row_iv = mp.iv.mpf(0)
        for j in range(n_cells):
            rb = mp.iv.mpf(0)
            rd = mp.iv.mpf(0)
            for k in range(n_cells):
                rb += b_err_m[j + k]
                rd += d_err_m[j + k]
            if mp.mpf(rb.b) > mp.mpf(b_row_iv.b):
                b_row_iv = mp.iv.mpf([0, mp.mpf(rb.b)])
            if mp.mpf(rd.b) > mp.mpf(d_row_iv.b):
                d_row_iv = mp.iv.mpf([0, mp.mpf(rd.b)])

        # Compute row_sum max of blocks_rad directly in O(nc^2) with 0 MiB extra matrix RAM
        blocks_rad = np.maximum(blocks_rad, np.swapaxes(blocks_rad, 1, 2))
        row_rad = np.zeros(M, dtype=float)
        for j in range(n_cells):
            for k in range(n_cells):
                blk_r = blocks_rad[j + k]
                row_rad[j * d : (j + 1) * d] += np.sum(blk_r, axis=1)
        delta_inf_raw = float(np.max(row_rad))
        del b_err_m, d_err_m, hs_m_sq, hq_m_sq, blk_frob_sq, blocks_rad, row_rad

        blocks_mid = 0.5 * (blocks_mid + np.swapaxes(blocks_mid, 1, 2))
        if M > 512:
            gal_norm_ub_iv = _verify_symm_op_norm_rump_iv(
                None,
                delta_inf_override=delta_inf_raw,
                destroy_H_mid=True,
                blocks_mid=blocks_mid,
                n_cells_hankel=n_cells,
                d_hankel=d,
            )
            del blocks_mid
        else:
            H_mid = np.zeros((M, M), dtype=float)
            for j in range(n_cells):
                for k in range(n_cells):
                    m = j + k
                    H_mid[j * d : (j + 1) * d, k * d : (k + 1) * d] = blocks_mid[m]
            del blocks_mid
            gal_norm_ub_iv = _verify_symm_op_norm_rump_iv(
                H_mid, delta_inf_override=delta_inf_raw, destroy_H_mid=True
            )
            del H_mid

        a_ub = mp.iv.mpf(mp.mpf(gal_norm_ub_iv.b))
        b_ub = mp.iv.mpf(mp.mpf(b_row_iv.b))
        d_ub = mp.iv.mpf(mp.mpf(d_row_iv.b))
        disc = mp.iv.sqrt((a_ub - d_ub) * (a_ub - d_ub) + 4 * b_ub * b_ub)
        smooth_2x2_iv = mp.iv.mpf("0.5") * (a_ub + d_ub + disc)
        overhead_iv = smooth_2x2_iv - a_ub
        total_ub_iv = schur_iv + smooth_2x2_iv

        ub_val = math.nextafter(float(total_ub_iv.b), math.inf)
        margin = math.nextafter(float((mp.iv.mpf("1.0") - total_ub_iv).a), -math.inf)
        certified = bool(mp.mpf(total_ub_iv.b) < mp.mpf("1.0") and ub_val < 1.0)

    emp_pt = evaluate_suzuki_canonical_point(a=a, omega=omega, n_panels=36)
    emp_norm = float(emp_pt.op_norm)
    emp_ok = emp_norm <= ub_val * (1.0 + 1e-12)

    return BlockSchurCertificateIV(
        a=a,
        omega=omega,
        eps=eps,
        n_cells=n_cells,
        poly_deg=poly_deg,
        matrix_dim=M,
        schur_cusp_iv=(
            math.nextafter(float(schur_iv.a), -math.inf),
            math.nextafter(float(schur_iv.b), math.inf),
        ),
        galerkin_op_norm_iv=(0.0, math.nextafter(float(gal_norm_ub_iv.b), math.inf)),
        b_row_upper_iv=math.nextafter(float(b_ub.b), math.inf),
        d_row_upper_iv=math.nextafter(float(d_ub.b), math.inf),
        smooth_2x2_op_norm_upper_iv=math.nextafter(float(smooth_2x2_iv.b), math.inf),
        discretization_overhead_iv=math.nextafter(float(overhead_iv.b), math.inf),
        op_norm_upper_iv=ub_val,
        margin_below_one_iv=margin,
        is_certified_lt_one=certified,
        empirical_galerkin_norm=emp_norm,
        empirical_consistent=emp_ok,
    )


def run_critical_strip_certificates(dps: int = 35) -> Dict[str, object]:
    """
    Run unconditional `mp.iv` certifications across omega in {0.35, 0.25}:
      - Phase 3 uniform 3-term split certificates for a in {1.05, 1.15, 1.25};
      - Phase 3 uniform-grid frontier obstruction points a in {1.35, 1.45, 1.55};
      - Phase 4 2x2 Block-Schur + Per-Cell Row-Sum CAP breakthrough certifying a = 1.35
        for BOTH omega = 0.35 and omega = 0.25!
    """
    certified_configs = [
        # (omega, a, eps, n_cells)
        (0.35, 1.05, 0.005, 48),
        (0.35, 1.15, 0.010, 96),
        (0.35, 1.25, 0.012, 230),
        (0.25, 1.05, 0.005, 48),
        (0.25, 1.15, 0.010, 110),
        (0.25, 1.25, 0.010, 320),
    ]
    frontier_configs = [
        (0.35, 1.35, 0.010, 120),
        (0.35, 1.45, 0.010, 120),
        (0.35, 1.55, 0.010, 120),
        (0.25, 1.35, 0.010, 120),
        (0.25, 1.45, 0.010, 120),
        (0.25, 1.55, 0.010, 120),
    ]
    phase4_block_schur_configs = [
        # (omega, a, eps, n_cells, poly_deg)
        (0.35, 1.35, 0.00038, 550, 2),
        (0.25, 1.35, 0.00013, 1440, 3),
    ]

    certified_records = [
        certify_suzuki_contraction_iv(a=a, omega=w, eps=eps, n_cells=nc, poly_deg=2, dps=dps)
        for (w, a, eps, nc) in certified_configs
    ]
    frontier_records = [
        certify_suzuki_contraction_iv(a=a, omega=w, eps=eps, n_cells=nc, poly_deg=2, dps=dps)
        for (w, a, eps, nc) in frontier_configs
    ]
    phase4_records = [
        certify_suzuki_contraction_block_schur_iv(a=a, omega=w, eps=eps, n_cells=nc, poly_deg=pdeg, dps=dps, ramp_mode="quad")
        for (w, a, eps, nc, pdeg) in phase4_block_schur_configs
    ]
    return {
        "certified": certified_records,
        "frontier": frontier_records,
        "phase4_a135_certified": phase4_records,
    }


# ============================================================================
# Part 5: Positive-Head vs Negative-Tail Cancellation Ratio C_omega(x)
# ============================================================================

def suzuki_h_omega_abs(x: float, omega: float) -> float:
    """
    Naive triangle-inequality envelope without sign cancellation:
        h_omega^{abs}(x) := (1/x) * sum_{1 <= n <= floor(x)} c_omega(n) * |g_omega(n / x)|.
    """
    if x <= 1.0:
        return 0.0
    s_x = math.log(x)
    n_max = int(math.floor(x))
    acc = 0.0
    for n in range(1, n_max + 1):
        sig = s_x - math.log(n)
        if sig > 0.0:
            acc += jordan_c_omega(n, omega) * abs(float(suzuki_g_omega_log(sig, omega)))
    return acc / x


def suzuki_h_omega_1_abs_mp(x: mp.mpf, omega: mp.mpf) -> mp.mpf:
    """Naive absolute-value envelope for Appendix A smoothed kernel h_omega^{<1>}(x)."""
    if x <= 1:
        return mp.mpf(0)
    s_x = mp.log(x)
    n_max = int(mp.floor(x))
    acc = mp.mpf(0)
    for n in range(1, n_max + 1):
        sig = s_x - mp.log(n)
        if sig > 0:
            acc += c_omega_mp(n, omega) * abs(suzuki_g_omega_1_log_mp(sig, omega))
    return acc / x


def measure_cancellation_ratio_profile(
    x_grid: Sequence[float] = (4.5, 10.5, 25.5, 60.5, 150.5, 400.5, 1000.5, 2400.5),
    omegas: Sequence[float] = (0.25, 0.35, 0.75, 1.20),
    dps: int = 35,
) -> Dict[str, object]:
    """
    Measure both:
      1. Pointwise cancellation ratio C_omega(x) = |h_omega(x)| / h_omega^{abs}(x) ~ O(x^{-omega}),
         since h_omega^{abs}(x) grows as O(x^omega) while pointwise |h_omega(x)| = O(1).
      2. Smoothed Appendix A cancellation ratio
            C_omega^{<1>}(x) = |h_omega^{<1>}(x)| / h_omega^{<1>,abs}(x) ~ O(x^{-omega - 1/2}),
         since h_omega^{<1>}(x) ~ x^{-1/2} while h_omega^{<1>,abs}(x) ~ x^omega.
    """
    x_arr = np.asarray(x_grid, dtype=float)
    out: Dict[str, object] = {"x": x_arr.tolist(), "by_omega": {}}
    with mp.workdps(dps):
        for w in omegas:
            w_mp = mp.mpf(str(w))
            h_exact = np.array([abs(float(suzuki_h_omega(xv, w))) for xv in x_arr])
            h_abs = np.array([suzuki_h_omega_abs(xv, w) for xv in x_arr])
            c_point = h_exact / np.maximum(h_abs, 1e-300)

            h1_exact = np.array([abs(float(suzuki_h_omega_1_mp(mp.mpf(str(xv)), w_mp))) for xv in x_arr])
            h1_abs = np.array([float(suzuki_h_omega_1_abs_mp(mp.mpf(str(xv)), w_mp)) for xv in x_arr])
            c_smooth = h1_exact / np.maximum(h1_abs, 1e-300)

            # Fit log-log slopes over x >= 25.5
            mask_fit = x_arr >= 25.0
            slope_pt = float(np.polyfit(np.log(x_arr[mask_fit]), np.log(c_point[mask_fit]), 1)[0])
            slope_sm = float(np.polyfit(np.log(x_arr[mask_fit]), np.log(c_smooth[mask_fit]), 1)[0])
            slope_h1_abs = float(np.polyfit(np.log(x_arr[mask_fit]), np.log(h1_abs[mask_fit]), 1)[0])

            out["by_omega"][str(w)] = {
                "h_exact_abs": h_exact.tolist(),
                "h_abs_env": h_abs.tolist(),
                "C_pointwise": c_point.tolist(),
                "h1_exact_abs": h1_exact.tolist(),
                "h1_abs_env": h1_abs.tolist(),
                "C_smoothed": c_smooth.tolist(),
                "empirical_slope_C_pointwise": slope_pt,
                "empirical_slope_C_smoothed": slope_sm,
                "theoretical_slope_C_smoothed": -(w + 0.5),
                "empirical_slope_h1_abs": slope_h1_abs,
            }
    return out


if __name__ == "__main__":
    import time

    t0 = time.time()
    print("=== Battle 1: Unconditional mpmath.iv Contraction Certificates (Zero RH) ===")
    res = run_critical_strip_certificates(dps=35)
    print("\n--- Certified Contractive Regime (op_norm_upper_iv < 1.0) ---")
    for cert in res["certified"]:
        print(
            f"w={cert.omega:.2f}, a={cert.a:.2f} (M={cert.matrix_dim:3d}): "
            f"Schur<={cert.schur_cusp_iv[1]:.5f}, ||H_M||_2<={cert.galerkin_op_norm_iv[1]:.5f}, "
            f"Tail<={cert.hs_tail_iv[1]:.5f} => UB={cert.op_norm_upper_iv:.6f} "
            f"(margin={cert.margin_below_one_iv:.5f}, emp={cert.empirical_galerkin_norm:.6f}, "
            f"ok={cert.is_certified_lt_one and cert.empirical_consistent})"
        )
    print("\n--- Larger-a Frontier Probe (Showing Where 3-Term Split Encounters Obstruction) ---")
    for cert in res["frontier"]:
        print(
            f"w={cert.omega:.2f}, a={cert.a:.2f} (M={cert.matrix_dim:3d}): "
            f"Schur<={cert.schur_cusp_iv[1]:.5f}, ||H_M||_2<={cert.galerkin_op_norm_iv[1]:.5f}, "
            f"Tail<={cert.hs_tail_iv[1]:.5f} => UB={cert.op_norm_upper_iv:.6f} "
            f"(emp={cert.empirical_galerkin_norm:.6f})"
        )
    print("\n--- Phase 4 Breakthrough: 2x2 Block-Schur + Per-Cell Row-Sum CAP at a = 1.35 ---")
    for cert in res["phase4_a135_certified"]:
        print(
            f"w={cert.omega:.2f}, a={cert.a:.2f} (deg={cert.poly_deg}, M={cert.matrix_dim:4d}, eps={cert.eps:g}): "
            f"Schur<={cert.schur_cusp_iv[1]:.6f}, ||A||_2<={cert.galerkin_op_norm_iv[1]:.6f}, "
            f"B_row<={cert.b_row_upper_iv:.6f}, D_row<={cert.d_row_upper_iv:.6f}, "
            f"Ovhd={cert.discretization_overhead_iv:.6f} => UB={cert.op_norm_upper_iv:.6f} "
            f"(margin={cert.margin_below_one_iv:.6f}, ok={cert.is_certified_lt_one and cert.empirical_consistent})"
        )
    canc = measure_cancellation_ratio_profile()
    print("\n--- Positive-Head vs Negative-Tail Cancellation Ratio ---")
    for w_str, d in canc["by_omega"].items():
        print(
            f"w={w_str}: C_smooth slope={d['empirical_slope_C_smoothed']:.3f} "
            f"(theory {d['theoretical_slope_C_smoothed']:.3f}), "
            f"C_smooth@2400.5={d['C_smoothed'][-1]:.3e}, C_pt@2400.5={d['C_pointwise'][-1]:.3e}"
        )
    print(f"\nElapsed: {time.time() - t0:.2f}s")
