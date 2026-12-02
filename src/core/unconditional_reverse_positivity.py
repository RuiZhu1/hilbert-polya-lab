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


def _enclose_kappa_smooth_branch_jet2(
    n: int,
    s_iv: mp.iv.mpf,
    eps_iv: mp.iv.mpf,
    f_at_eps_iv: mp.iv.mpf,
    params: IvKernelParams,
    need_derivs: bool = True,
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """
    Rigorous Jet2 enclosure of smoothed n-th branch:
      - If sig in (0, eps): quadratic concave ramp (2u - u^2) * f_n(eps), u = sig/eps.
      - If sig >= eps: exact f_n(sig) = (c_omega(n)/sqrt(n)) * g_tilde_omega(sig).
    Compares s_iv directly against the partition breakpoints ln(n) and ln(n) + eps
    to avoid (A + B) - A interval wrapping near endpoints.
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
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    z0 = mp.iv.mpf(0)
    acc = (z0, z0, z0)
    s_b = mp.mpf(s_iv.b)
    for n in range(1, max_n + 1):
        if s_b <= mp.mpf(params.ln_n_iv[n - 1].a):
            break
        br = _enclose_kappa_smooth_branch_jet2(
            n, s_iv, eps_iv, f_at_eps_list[n - 1], params, need_derivs=need_derivs
        )
        acc = _jet2_add(acc, br)
    return acc


def _enclose_cusp_schur_iv(
    L_iv: mp.iv.mpf,
    eps_iv: mp.iv.mpf,
    max_n: int,
    f_at_eps_list: List[mp.iv.mpf],
    params: IvKernelParams,
) -> mp.iv.mpf:
    """
    Rigorous mp.iv upper/lower enclosure of
        sum_{n=1}^{max_n} int_{ln n}^{min(2L, ln n + eps)} |kappa_{cusp,n}(s)| ds
    where kappa_{cusp,n}(ln n + sig) = f_n(sig) - (2u - u^2) f_n(eps) on 0 < sig < eps.

    Uses exact analytic bound on (0, delta) with delta = 1e-18 and geometric Jet2
    midpoint enclosure on [delta, sig_hi].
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
        u_cap = d_cap / eps_iv
        ramp_cap = abs((2 * u_cap - u_cap * u_cap) * f_at_eps_list[n - 1])
        head_ub = c_n * c_delta_fac + d_cap * ramp_cap
        branch_int = mp.iv.mpf([0, head_ub.b])

        delta_split = mp.mpf(delta_iv.b)
        if mp.mpf(sig_hi.b) > delta_split:
            def _cusp_jet2(x_iv: mp.iv.mpf, need_d: bool) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
                gt_j = _jet2_scale(c_n, g_tilde_jet2(x_iv, params, need_derivs=need_d))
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


def _verify_symm_op_norm_rump_iv(
    H_mid: np.ndarray, Delta: np.ndarray
) -> mp.iv.mpf:
    """
    Rigorous upper bound on max_j |lambda_j(H)| for ALL symmetric H in H_mid + [-Delta, Delta],
    using float64 approximate diagonalization Q, d = eigh(H_mid) combined with Higham/Rump's
    deterministic IEEE-754 floating-point matrix rounding error theorem evaluated in mp.iv.
    Accounts explicitly for all O(M * 2^-53) BLAS GEMM and vector-sum rounding terms.
    """
    M = H_mid.shape[0]
    if M == 0:
        return mp.iv.mpf(0)

    _, Q = np.linalg.eigh(H_mid)
    Q_abs = np.abs(Q)
    H_abs = np.abs(H_mid)

    # IEEE-754 binary64 unit roundoff u = 2^-53
    u_ieee = mp.iv.mpf(2) ** (-53)
    gam_f = 2.0 * (M + 4) * (2.0 ** (-53))
    gam_sum_f = 2.0 * (M + 6) * (2.0 ** (-53))
    gam_sum_iv = 1 + mp.iv.mpf(2 * (M + 6)) * u_ieee
    sub_floor = (M + 2) * (2.0 ** (-1074))

    # 1. Bound ||Q^T Q - I||_inf (enclosing float64 rounding in BOTH Q.T @ Q and Q_abs.T @ Q_abs)
    R_Q = Q.T @ Q - np.eye(M)
    abs_QQ_fl = Q_abs.T @ Q_abs
    abs_QQ_ub = abs_QQ_fl * (1.0 + 2.0 * gam_f) + sub_floor
    err_Q = (np.abs(R_Q) * (1.0 + 4.0 * (2.0 ** (-53))) + gam_f * abs_QQ_ub + sub_floor) * (1.0 + 16.0 * (2.0 ** (-53)))
    err_Q_inf = mp.iv.mpf(float(np.max(np.sum(err_Q, axis=1)))) * gam_sum_iv * (1 + mp.iv.mpf(gam_sum_f))
    if mp.mpf(err_Q_inf.b) >= mp.mpf("0.5"):
        raise RuntimeError(f"Approximate eigenvectors failed orthogonality check: ||Q^T Q - I||_inf={float(err_Q_inf.b)}")

    # 2. Bound Q^T H_mid Q = D + E_D
    Z = H_mid @ Q
    HQ_abs_ub = (H_abs @ Q_abs) * (1.0 + 2.0 * gam_f) + sub_floor
    abs_Z_err = (gam_f * HQ_abs_ub + sub_floor) * (1.0 + 8.0 * (2.0 ** (-53)))
    T_fl = Q.T @ Z
    QZ_abs_ub = (Q_abs.T @ np.abs(Z)) * (1.0 + 2.0 * gam_f) + sub_floor
    QabsZ_err_ub = (Q_abs.T @ abs_Z_err) * (1.0 + 2.0 * gam_f) + sub_floor
    abs_T_err = (
        gam_f * QZ_abs_ub
        + (1.0 + gam_f) * QabsZ_err_ub
        + sub_floor
    ) * (1.0 + 16.0 * (2.0 ** (-53)))
    diag_T = np.diag(T_fl)
    E_off = T_fl - np.diag(diag_T)
    row_err_T = (np.abs(E_off) + abs_T_err) * (1.0 + 4.0 * (2.0 ** (-53)))

    max_diag_iv = mp.iv.mpf(float(np.max(np.abs(diag_T))))
    off_norm_iv = mp.iv.mpf(float(np.max(np.sum(row_err_T, axis=1)))) * gam_sum_iv
    delta_inf_iv = mp.iv.mpf(float(np.max(np.sum(Delta, axis=1)))) * gam_sum_iv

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
                    min_sig_nonramp: mp.mpf | None = None
                    for n in range(1, max_n + 1):
                        ln_n = params.ln_n_iv[n - 1]
                        bp_eps = ln_n + eps_iv
                        if mp.mpf(b0.a) >= mp.mpf(bp_eps.a):
                            dist_n = mp.mpf(b0.a) - mp.mpf(ln_n.b)
                            if mp.mpf(0) < dist_n < mp.mpf("0.06"):
                                min_sig_nonramp = (
                                    dist_n if min_sig_nonramp is None else min(min_sig_nonramp, dist_n)
                                )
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
                            # handles arbitrarily small eps and wide cells (e.g. n_cells=1 or a>=2).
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


def run_critical_strip_certificates(dps: int = 35) -> Dict[str, object]:
    """
    Run unconditional `mp.iv` 3-term split certifications across omega in {0.35, 0.25}
    for both the rigorously certifiable critical-strip range a in {1.05, 1.15, 1.25}
    and the frontier obstruction points a in {1.35, 1.45, 1.55}.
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

    certified_records = [
        certify_suzuki_contraction_iv(a=a, omega=w, eps=eps, n_cells=nc, poly_deg=2, dps=dps)
        for (w, a, eps, nc) in certified_configs
    ]
    frontier_records = [
        certify_suzuki_contraction_iv(a=a, omega=w, eps=eps, n_cells=nc, poly_deg=2, dps=dps)
        for (w, a, eps, nc) in frontier_configs
    ]
    return {
        "certified": certified_records,
        "frontier": frontier_records,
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
    canc = measure_cancellation_ratio_profile()
    print("\n--- Positive-Head vs Negative-Tail Cancellation Ratio ---")
    for w_str, d in canc["by_omega"].items():
        print(
            f"w={w_str}: C_smooth slope={d['empirical_slope_C_smoothed']:.3f} "
            f"(theory {d['theoretical_slope_C_smoothed']:.3f}), "
            f"C_smooth@2400.5={d['C_smoothed'][-1]:.3e}, C_pt@2400.5={d['C_pointwise'][-1]:.3e}"
        )
    print(f"\nElapsed: {time.time() - t0:.2f}s")
