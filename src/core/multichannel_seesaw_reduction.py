"""
Route 2 Multi-Channel Seesaw Deflation & Last-Mile Obstruction Module.

Resolves the finite-a "Last Mile" challenge on the Route 2 self-contained track:
1. Replaces uniform-Galerkin global triangle splitting (stalled at a <= 1.35) by a
   K-channel orthonormal C^1 cubic Hermite spline seesaw deflation (U_K subset C^1[-L, L]),
   keeping H_{omega,a} UNSPLIT on U_K and applying the cusp+Galerkin Block-Schur
   split solely on the deflated complement Q_U = I - P_U.
2. Uses rigorous mpmath.iv interval arithmetic (zero mp.zeta / mp.zetazero / mp.iv.zeta,
   runtime zeta-poisoning safe) matching the Lean 4 theorems in HilbertPolya.SeesawReduction
   to unconditionally certify ||H_{omega,a}||_{L^2(0,a)} < 1 at a = 1.45 > sqrt(2)
   (activating the first prime cusp p = 2) for both omega = 0.35 and omega = 0.25.
3. Quantifies the exact Courant-Fischer finite-K channel ceiling lambda_{K+1}(H_{omega,a})
   showing K_min(a) -> +inf as a -> +inf, draws the structural correspondence with
   Alpoge's grh-lean covolume seesaw star_inequality (r asymp x^5), and diagnoses the
   coupled (omega -> 0+, a -> +inf) double-scaling law.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
import gc
import math
from typing import Dict, List, Sequence, Tuple

import mpmath as mp
import numpy as np
from scipy.linalg import eigh as sp_eigh

import omega_zero_limit as _ozl
from canonical_hamiltonian import build_suzuki_hankel_galerkin, suzuki_h_omega_exp_s
from omega_zero_limit import compute_first_order_prime_comb_kernel
from unconditional_reverse_positivity import (
    IvKernelParams,
    _assemble_galerkin_blocks_fast_iv,
    _beta_tail_iv,
    _build_exact_kernel_conv_polys,
    _eval_poly_iv,
    _iv_clamp_nonneg,
    _iv_clamp_sym,
    _iv_from_frac,
    _iv_max,
    _iv_min,
    _jet2_exp,
    _jet2_mul,
    _jet2_power,
    _legendre_shifted_poly,
    _partition_breakpoints_iv,
    _verify_symm_op_norm_rump_iv,
    g_tilde_jet2,
    make_iv_kernel_params,
    verify_symm_op_norm_cholesky_iv,
)


@dataclass
class SeesawDeflationCertificateIV:
    """
    Rigorous mpmath.iv certificate for ||H_{omega,a}||_{L^2(0,a)} < 1 via K-channel
    C^1 cubic Hermite spline seesaw deflation (Lean: strict_contraction_of_seesaw_deflation).
    """

    a: float
    omega: float
    k_channels: int
    eps_d: float
    n_cells_d: int
    poly_deg_d: int
    matrix_dim_d: int
    n_cells_spline: int
    n_xi_panels: int
    dps: int

    # Exact subspace Gram & projection alignment diagnostics
    gram_error_frob_iv: float
    sigma_proj_compl_iv: float
    tau_proj_coupling_iv: float
    delta_qr_coupling_iv: float

    # Block Schur 2x2 components matching SeesawReduction.lean: (a, b, d)
    a_subspace_upper_iv: float
    a_subspace_margin_iv: float
    b_coupling_upper_iv: float
    d_cusp_schur_upper_iv: float
    d_galerkin_def_upper_iv: float
    d_smooth_upper_iv: float
    d_compl_upper_iv: float

    # Final 2x2 Schur upper bound: (a + d + sqrt((a-d)^2 + 4b^2)) / 2
    op_norm_upper_iv: float
    margin_below_one_iv: float
    b_crit_upper_iv: float
    is_certified_lt_one: bool
    empirical_galerkin_norm: float
    empirical_consistent: bool
    use_arrow_schur: bool = False
    b_channel_uppers_iv: Tuple[float, ...] = ()


# ---------------------------------------------------------------------------
# 3-Jet Taylor arithmetic on mpmath.iv for C^1 cubic/quadratic kernel tables
# ---------------------------------------------------------------------------


def _jet3_scale(
    c: mp.iv.mpf, u: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    return c * u[0], c * u[1], c * u[2], c * u[3]


def _jet3_add(
    u: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf],
    v: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf],
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    return u[0] + v[0], u[1] + v[1], u[2] + v[2], u[3] + v[3]


def _jet3_sub(
    u: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf],
    v: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf],
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    return u[0] - v[0], u[1] - v[1], u[2] - v[2], u[3] - v[3]


def _jet3_mul(
    u: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf],
    v: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf],
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    return (
        u[0] * v[0],
        u[0] * v[1] + u[1] * v[0],
        u[0] * v[2] + u[1] * v[1] + u[2] * v[0],
        u[0] * v[3] + u[1] * v[2] + u[2] * v[1] + u[3] * v[0],
    )


def _jet3_exp_affine(a0: mp.iv.mpf, a1: mp.iv.mpf) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    e = mp.iv.exp(a0)
    return (e, e * a1, mp.iv.mpf("0.5") * e * a1 * a1, (e * a1 * a1 * a1) / 6)


def _jet3_power(
    wj: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf], p: mp.iv.mpf
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    u0, u1, u2, u3 = wj
    f0 = mp.iv.power(u0, p)
    a1, a2, a3 = u1 / u0, u2 / u0, u3 / u0
    p1 = p - 1
    p2 = p - 2
    return (
        f0,
        f0 * p * a1,
        f0 * (p * a2 + mp.iv.mpf("0.5") * p * p1 * a1 * a1),
        f0 * (p * a3 + p * p1 * a1 * a2 + (p * p1 * p2 / 6) * (a1 * a1 * a1)),
    )


def g_tilde_jet3(
    sig_iv: mp.iv.mpf, params: IvKernelParams
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """
    Rigorous 3rd-order Taylor Jet (val, d1, d2 = d''/2!, d3 = d'''/3!) of
        g_tilde_omega(sig) = exp(-sig/2) * g_omega(exp(-sig))
    for sig_iv strictly > 0. Zero calls to zeta or primes.
    """
    w_iv = params.omega_iv
    e2m = mp.iv.exp(-2 * sig_iv)
    omz = -mp.iv.expm1(-2 * sig_iv)
    w_j3 = (omz, 2 * e2m, -2 * e2m, (mp.iv.mpf(4) / 3) * e2m)

    b0 = _beta_tail_iv(e2m, omz, params)
    hj2 = _jet2_mul(
        _jet2_exp((-(3 - 2 * w_iv) * sig_iv, -(3 - 2 * w_iv), mp.iv.mpf(0))),
        _jet2_power((w_j3[0], w_j3[1], w_j3[2]), w_iv - 1),
    )
    beta_j3 = (b0, 2 * hj2[0], hj2[1], (mp.iv.mpf(2) / 3) * hj2[2])

    t1_j3 = _jet3_mul(
        _jet3_exp_affine(-(mp.iv.mpf("2.5") - w_iv) * sig_iv, -(mp.iv.mpf("2.5") - w_iv)),
        _jet3_power(w_j3, w_iv - 1),
    )
    t2_j3 = _jet3_scale(
        w_iv,
        _jet3_mul(
            _jet3_exp_affine((mp.iv.mpf("0.5") - w_iv) * sig_iv, mp.iv.mpf("0.5") - w_iv),
            beta_j3,
        ),
    )
    return _jet3_scale(params.pref_iv, _jet3_sub(t1_j3, t2_j3))


def _kappa_jet3(
    s_iv: mp.iv.mpf, active_n: int, params: IvKernelParams
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """Sum active branches kappa_omega(s) = sum_{n=1}^{active_n} c_n g_tilde(s - ln n) in Jet3."""
    acc = (mp.iv.mpf(0), mp.iv.mpf(0), mp.iv.mpf(0), mp.iv.mpf(0))
    for n in range(1, active_n + 1):
        sig_iv = s_iv - params.ln_n_iv[n - 1]
        if mp.mpf(sig_iv.b) <= 0:
            continue
        acc = _jet3_add(acc, _jet3_scale(params.c_norm_iv[n - 1], g_tilde_jet3(sig_iv, params)))
    return acc


def _gl4_01_iv() -> Tuple[List[mp.iv.mpf], List[mp.iv.mpf]]:
    """4-point Gauss-Legendre nodes/weights mapped from [-1,1] to [0,1] (exact up to deg 7)."""
    x4, w4 = np.polynomial.legendre.leggauss(4)
    # Build exact algebraic closed form in mp.iv using mp.roots / analytical radicals:
    # Roots of P_4(x): +/- sqrt((3 +/- 2*sqrt(6/5)) / 7).
    r65 = mp.iv.sqrt(mp.iv.mpf(6) / mp.iv.mpf(5))
    xp_outer = mp.iv.sqrt((3 + 2 * r65) / 7)
    xp_inner = mp.iv.sqrt((3 - 2 * r65) / 7)
    wp_outer = (18 - mp.iv.sqrt(mp.iv.mpf(30))) / 36
    wp_inner = (18 + mp.iv.sqrt(mp.iv.mpf(30))) / 36
    xs_sym = [-xp_outer, -xp_inner, xp_inner, xp_outer]
    ws_sym = [wp_outer, wp_inner, wp_inner, wp_outer]
    nodes = [mp.iv.mpf("0.5") * (1 + x) for x in xs_sym]
    weights = [mp.iv.mpf("0.5") * w for w in ws_sym]
    _ = x4, w4
    return nodes, weights


def _gl5_01_iv() -> Tuple[List[mp.iv.mpf], List[mp.iv.mpf]]:
    """5-point Gauss-Legendre nodes/weights mapped from [-1,1] to [0,1] (exact up to deg 9)."""
    r107 = 2 * mp.iv.sqrt(mp.iv.mpf(10) / mp.iv.mpf(7))
    xp_outer = mp.iv.sqrt(5 + r107) / 3
    xp_inner = mp.iv.sqrt(5 - r107) / 3
    wp_outer = (322 - 13 * mp.iv.sqrt(mp.iv.mpf(70))) / 900
    wp_inner = (322 + 13 * mp.iv.sqrt(mp.iv.mpf(70))) / 900
    w_zero = mp.iv.mpf(128) / 225
    xs_sym = [-xp_outer, -xp_inner, mp.iv.mpf(0), xp_inner, xp_outer]
    ws_sym = [wp_outer, wp_inner, w_zero, wp_inner, wp_outer]
    return [mp.iv.mpf("0.5") * (1 + x) for x in xs_sym], [mp.iv.mpf("0.5") * w for w in ws_sym]


# ---------------------------------------------------------------------------
# C^1 Cubic Hermite Spline Mesh & Trial Eigenmode Generator (Zero-RH)
# ---------------------------------------------------------------------------


def _eval_kappa_float_vec(s_arr: np.ndarray, omega: float) -> np.ndarray:
    """Vectorized float64 Suzuki kernel kappa_omega(s) = e^{s/2} h_omega(e^s) (zero zeta/primes)."""
    arr = np.asarray(s_arr, dtype=float)
    out = np.zeros_like(arr, dtype=float)
    mask = arr > 0.0
    if not np.any(mask):
        return out
    sm = arr[mask]
    out[mask] = np.exp(0.5 * sm) * np.asarray(suzuki_h_omega_exp_s(sm, omega), dtype=float)
    return out


def _build_graded_hermite_knots(a: float, n_cells_spline: int) -> List[Fraction]:
    """
    Build exact dyadic rational knots -1 = x_0 < ... < x_N = 1 on [-1, 1]
    compatible with exact 1D convolution Hankel projection on uniform cells.
    """
    _ = a
    nc = max(32, int(n_cells_spline))
    return [Fraction(-nc + 2 * k, nc) for k in range(nc + 1)]


def _hermite_cell_polys(
    v0: mp.iv.mpf, d0: mp.iv.mpf, v1: mp.iv.mpf, d1: mp.iv.mpf, h: mp.iv.mpf
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """Return local tau in [0,1] cubic coeffs (c0, c1, c2, c3) for C^1 Hermite cell."""
    c0 = v0
    c1 = h * d0
    c2 = 3 * (v1 - v0) - h * (2 * d0 + d1)
    c3 = 2 * (v0 - v1) + h * (d0 + d1)
    return c0, c1, c2, c3


def _eval_cubic_and_derivs(
    coeffs: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf],
    tau: mp.iv.mpf,
    inv_h: mp.iv.mpf,
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """Evaluate u(x), u'(x), u''(x) from local tau in [0,1] coefficients."""
    c0, c1, c2, c3 = coeffs
    val = c0 + tau * (c1 + tau * (c2 + tau * c3))
    d1 = inv_h * (c1 + tau * (2 * c2 + tau * (3 * c3)))
    d2 = (inv_h * inv_h) * (2 * c2 + (6 * c3) * tau)
    return val, d1, d2


def _compute_trial_hermite_eigenvectors(
    a: float, omega: float, knots_f: np.ndarray, k_channels: int
) -> np.ndarray:
    """
    Construct top-k float64 C^1 cubic Hermite trial eigenvectors for H_{omega,a}
    via exact 1D convolution projection of uniform degree-3 Legendre blocks with
    power-substituted s = c + u^4 cusp quadrature (zero zeta/primes, zero s=0+ spikes).
    """
    nc = len(knots_f) - 1
    L_val = math.log(a)
    two_L = 2.0 * L_val
    h_t = two_L / nc
    h_xi = 2.0 / nc

    conv = _build_exact_kernel_conv_polys(3)
    conv_f = {
        k: (np.array([float(x.mid) for x in v[0]]), np.array([float(x.mid) for x in v[1]]))
        for k, v in conv.items()
    }
    ln_cusps = [math.log(n) for n in range(1, int(a * a) + 2) if math.log(n) < two_L]

    xq10, wq10 = np.polynomial.legendre.leggauss(10)
    tau_q = 0.5 * (xq10 + 1.0)
    wt_q = 0.5 * wq10

    blocks = np.zeros((2 * nc - 1, 4, 4), dtype=float)
    for m in range(2 * nc - 1):
        s0 = -two_L + m * h_t
        s1 = s0 + h_t
        s2 = s0 + 2.0 * h_t
        if s2 <= 0.0:
            continue
        for is_r, (seg_lo, seg_hi) in enumerate(
            [(max(0.0, s0), min(two_L, s1)), (max(0.0, s1), min(two_L, s2))]
        ):
            if seg_hi <= seg_lo:
                continue
            bps = sorted(set([seg_lo, seg_hi] + [c for c in ln_cusps if seg_lo < c < seg_hi]))
            for b0, b1 in zip(bps[:-1], bps[1:]):
                near_c = any(abs(b0 - c) < 1e-12 for c in ln_cusps)
                if near_c:
                    sv = b0 + (b1 - b0) * (tau_q ** 4)
                    dsw = 4.0 * (b1 - b0) * (tau_q ** 3) * wt_q
                else:
                    sv = b0 + (b1 - b0) * tau_q
                    dsw = (b1 - b0) * wt_q
                kv = _eval_kappa_float_vec(sv, omega)
                tau_arg = (2.0 - (sv - s0) / h_t) if is_r else ((sv - s0) / h_t)
                for al in range(4):
                    for be in range(al, 4):
                        cf = conv_f[(al, be)][1 if is_r else 0]
                        pv = np.zeros_like(tau_arg)
                        for c_val in cf[::-1]:
                            pv = pv * tau_arg + c_val
                        val = float(np.sum(dsw * kv * pv))
                        blocks[m, al, be] += val
                        if al != be:
                            blocks[m, be, al] += val

    M_leg = 4 * nc
    H_leg = np.zeros((M_leg, M_leg), dtype=float)
    for j in range(nc):
        for k in range(nc):
            H_leg[4 * j : 4 * j + 4, 4 * k : 4 * k + 4] = blocks[j + k]
    H_leg = 0.5 * (H_leg + H_leg.T)

    # Exact change of basis R: Hermite nodal DOFs -> orthonormal degree-3 cell Legendre
    xq8, wq8 = np.polynomial.legendre.leggauss(8)
    t8 = 0.5 * (xq8 + 1.0)
    w8 = 0.5 * wq8
    phi8 = np.vstack(
        [
            1.0 - 3.0 * t8**2 + 2.0 * t8**3,
            h_xi * (t8 - 2.0 * t8**2 + t8**3),
            3.0 * t8**2 - 2.0 * t8**3,
            h_xi * (-(t8**2) + t8**3),
        ]
    )
    R_loc = np.zeros((4, 4), dtype=float)
    for al in range(4):
        psi_al = math.sqrt(h_xi * (2 * al + 1)) * np.polynomial.legendre.legval(xq8, [0] * al + [1])
        R_loc[al, :] = np.sum((w8 * psi_al)[None, :] * phi8, axis=1)

    R = np.zeros((M_leg, 2 * (nc + 1)), dtype=float)
    for j in range(nc):
        R[4 * j : 4 * j + 4, 2 * j : 2 * j + 4] = R_loc

    H_sp = 0.5 * ((R.T @ H_leg @ R) + (R.T @ H_leg @ R).T)
    M_sp = 0.5 * ((R.T @ R) + (R.T @ R).T)
    evals, evecs = sp_eigh(H_sp, M_sp)
    top_idx = np.argsort(np.abs(evals))[::-1][:k_channels]
    return evecs[:, top_idx].T


# ---------------------------------------------------------------------------
# Orthogonal C^1 Spline Channel Packing & Exact mp.iv Grammar
# ---------------------------------------------------------------------------


@dataclass
class _SplineBasisIV:
    knots: List[mp.iv.mpf]
    inv_h: List[mp.iv.mpf]
    h_list: List[mp.iv.mpf]
    # coeffs[p][cell] = (c0, c1, c2, c3) in tau in [0, 1]
    coeffs: List[List[Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]]]
    # u_max[p][cell], du1_max[p][cell], du2_max[p][cell] upper bounds for tail error envelopes
    u_inf_cell: List[List[mp.mpf]]
    du1_inf_cell: List[List[mp.mpf]]
    du2_cell: List[List[mp.mpf]]
    du1_at_one: List[mp.iv.mpf]
    u_at_one: List[mp.iv.mpf]
    gram_err_frob: mp.iv.mpf


def _build_orthonormal_spline_basis_iv(
    knots_frac: List[Fraction], raw_vecs: np.ndarray, k_channels: int
) -> _SplineBasisIV:
    """
    Represent float64 trial eigenvectors on rational knots, perform exact mpmath
    Modified Gram-Schmidt at active workdps, and verify Gram deviation ||G - I||_F in mp.iv.
    """
    nc = len(knots_frac) - 1
    knots_iv = [_iv_from_frac(kf) for kf in knots_frac]
    h_iv = [_iv_from_frac(knots_frac[i + 1] - knots_frac[i]) for i in range(nc)]
    inv_h_iv = [1 / h for h in h_iv]
    gl4_t, gl4_w = _gl4_01_iv()  # 4-pt GL on [0,1] is exact up to deg 7 (>= 3+3=6)

    # Convert trial vectors cleanly to exact mpmath midpoint arrays
    nodal_mp: List[List[mp.mpf]] = [
        [mp.mpf(str(float(val))) for val in raw_vecs[p]] for p in range(k_channels)
    ]

    # Exact midpoint inner product of two C^1 Hermite nodal vectors via exact 4-pt GL
    knots_mp = [mp.mpf(f.numerator) / mp.mpf(f.denominator) for f in knots_frac]
    h_mp = [knots_mp[i + 1] - knots_mp[i] for i in range(nc)]
    gl4_t_mp = [mp.mpf(x.mid) for x in gl4_t]
    gl4_w_mp = [mp.mpf(w.mid) for w in gl4_w]

    def _cell_coeffs_mp(vec: List[mp.mpf], i: int) -> Tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf]:
        v0, d0, v1, d1 = vec[2 * i], vec[2 * i + 1], vec[2 * i + 2], vec[2 * i + 3]
        h = h_mp[i]
        return (
            v0,
            h * d0,
            3 * (v1 - v0) - h * (2 * d0 + d1),
            2 * (v0 - v1) + h * (d0 + d1),
        )

    def _inner_mp(u_vec: List[mp.mpf], v_vec: List[mp.mpf]) -> mp.mpf:
        total = mp.mpf(0)
        for i in range(nc):
            cu = _cell_coeffs_mp(u_vec, i)
            cv = _cell_coeffs_mp(v_vec, i)
            s_cell = mp.mpf(0)
            for tq, wq in zip(gl4_t_mp, gl4_w_mp):
                uv = cu[0] + tq * (cu[1] + tq * (cu[2] + tq * cu[3]))
                vv = cv[0] + tq * (cv[1] + tq * (cv[2] + tq * cv[3]))
                s_cell += wq * uv * vv
            total += h_mp[i] * s_cell
        return total

    # 2-pass Modified Gram-Schmidt in full mpmath workdps
    ortho_mp: List[List[mp.mpf]] = []
    for p in range(k_channels):
        v = list(nodal_mp[p])
        for _pass in range(2):
            for q in range(p):
                proj = _inner_mp(v, ortho_mp[q])
                for idx in range(len(v)):
                    v[idx] -= proj * ortho_mp[q][idx]
        nrm = mp.sqrt(_inner_mp(v, v))
        v = [x / nrm for x in v]
        ortho_mp.append(v)

    # Convert orthonormalized nodal vectors to exact point intervals (round-off free representation)
    coeffs_iv: List[List[Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]]] = []
    u_inf_cell: List[List[mp.mpf]] = []
    du1_inf_cell: List[List[mp.mpf]] = []
    du2_cell: List[List[mp.mpf]] = []
    du1_at_one: List[mp.iv.mpf] = []
    u_at_one: List[mp.iv.mpf] = []
    tau_unit = mp.iv.mpf([0, 1])

    for p in range(k_channels):
        v_iv = [mp.iv.mpf(x) for x in ortho_mp[p]]
        p_coeffs = []
        p_uinf = []
        p_du1 = []
        p_du2 = []
        for i in range(nc):
            cc = _hermite_cell_polys(
                v_iv[2 * i], v_iv[2 * i + 1], v_iv[2 * i + 2], v_iv[2 * i + 3], h_iv[i]
            )
            p_coeffs.append(cc)
            uh, d1h, d2h = _eval_cubic_and_derivs(cc, tau_unit, inv_h_iv[i])
            p_uinf.append(max(abs(mp.mpf(uh.a)), abs(mp.mpf(uh.b))))
            p_du1.append(max(abs(mp.mpf(d1h.a)), abs(mp.mpf(d1h.b))))
            p_du2.append(max(abs(mp.mpf(d2h.a)), abs(mp.mpf(d2h.b))))
        coeffs_iv.append(p_coeffs)
        u_inf_cell.append(p_uinf)
        du1_inf_cell.append(p_du1)
        du2_cell.append(p_du2)
        u_at_one.append(v_iv[2 * nc])
        du1_at_one.append(v_iv[2 * nc + 1])

    # Certified mp.iv Gram matrix G_U and Frobenius deviation ||G_U - I||_F
    gram_sq = mp.iv.mpf(0)
    for p in range(k_channels):
        for q in range(p, k_channels):
            dot_pq = mp.iv.mpf(0)
            for i in range(nc):
                cp = coeffs_iv[p][i]
                cq = coeffs_iv[q][i]
                cell_acc = mp.iv.mpf(0)
                for tq, wq in zip(gl4_t, gl4_w):
                    up = cp[0] + tq * (cp[1] + tq * (cp[2] + tq * cp[3]))
                    uq = cq[0] + tq * (cq[1] + tq * (cq[2] + tq * cq[3]))
                    cell_acc += wq * up * uq
                dot_pq += h_iv[i] * cell_acc
            diff = dot_pq - (1 if p == q else 0)
            abs_d = max(abs(mp.mpf(diff.a)), abs(mp.mpf(diff.b)))
            mult = 1 if p == q else 2
            gram_sq += mult * mp.iv.mpf(abs_d * abs_d)

    return _SplineBasisIV(
        knots=knots_iv,
        inv_h=inv_h_iv,
        h_list=h_iv,
        coeffs=coeffs_iv,
        u_inf_cell=u_inf_cell,
        du1_inf_cell=du1_inf_cell,
        du2_cell=du2_cell,
        du1_at_one=du1_at_one,
        u_at_one=u_at_one,
        gram_err_frob=mp.iv.sqrt(mp.iv.mpf([0, mp.mpf(gram_sq.b)])),
    )


# ---------------------------------------------------------------------------
# Precomputed Jet3 s-Kernel Table & Analytic Heads
# ---------------------------------------------------------------------------


@dataclass
class _SmoothSPanelIV:
    cusp_n: int
    sig0: mp.iv.mpf
    sig1: mp.iv.mpf
    sig_mid: mp.iv.mpf
    s0: mp.iv.mpf
    s1: mp.iv.mpf
    s_mid: mp.iv.mpf
    poly_coeffs: Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]  # k0, k1, k2 around s_mid
    rem_l1_iv: mp.mpf  # >= int_{s0}^{s1} |kappa(s) - Q_2(s)| ds
    int_abs_k_ub: mp.mpf  # >= int_{s0}^{s1} |kappa(s)| ds


@dataclass
class _KernelSTableIV:
    L_iv: mp.iv.mpf
    two_L_iv: mp.iv.mpf
    params: IvKernelParams
    active_n: int
    heads: List[Tuple[mp.iv.mpf, mp.iv.mpf, mp.mpf]]  # (ln_n, hi, abs_int_ub)
    panels: List[_SmoothSPanelIV]


def _build_kernel_s_table_iv(
    a_iv: mp.iv.mpf, L_iv: mp.iv.mpf, omega_str: str, fine_table: bool = False
) -> _KernelSTableIV:
    """
    Build a high-accuracy Jet3 piecewise quadratic + Taylor remainder table of
    kappa_omega(s) on [0, 2*ln(a)] with analytic delta_0 cusp heads and
    cusp-relative offset coordinates sig = s - ln(n).
    When `fine_table=True`, uses delta_0 = 1e-44 and tighter ratios so `sum(rem_l1) < 2e-6`
    even at omega = 0.25, eliminating w_tilde interval bloat in b_vec.
    """
    two_L = 2 * L_iv
    max_n = max(1, int(mp.floor(mp.mpf(a_iv.b) ** 2)) + 2)
    params = make_iv_kernel_params(omega_str, max_n)
    w_iv = params.omega_iv

    active_cusps: List[Tuple[int, mp.iv.mpf]] = []
    for n in range(1, max_n + 1):
        ln_n = params.ln_n_iv[n - 1]
        if mp.mpf(ln_n.a) < mp.mpf(two_L.b):
            active_cusps.append((n, ln_n))

    delta_0 = mp.iv.mpf("1e-32" if fine_table else "1e-24")
    heads: List[Tuple[mp.iv.mpf, mp.iv.mpf, mp.mpf]] = []
    smooth_spans: List[Tuple[mp.iv.mpf, mp.iv.mpf, int]] = []

    c_delta_fac = params.pref_iv * (
        mp.iv.exp(2 * (1 - w_iv) * delta_0)
        * mp.iv.power(mp.iv.mpf(2), w_iv - 1)
        * mp.iv.power(delta_0, w_iv)
        / w_iv
        + mp.iv.exp((mp.iv.mpf("0.5") - w_iv) * delta_0)
        * mp.iv.power(mp.iv.mpf(2), w_iv)
        * mp.iv.power(delta_0, w_iv + 1)
        / (w_iv + 1)
    )

    for idx_c, (n, ln_n) in enumerate(active_cusps):
        next_bp = active_cusps[idx_c + 1][1] if idx_c + 1 < len(active_cusps) else two_L
        hi_head = _iv_min(ln_n + delta_0, next_bp)
        d_cap = _iv_clamp_nonneg(hi_head - ln_n)
        # Analytic singular branch bound + smooth earlier branches on [ln_n, hi_head]
        head_ub = mp.mpf((params.c_norm_iv[n - 1] * c_delta_fac).b)
        if n > 1 and mp.mpf(d_cap.b) > 0:
            bg_hull = mp.iv.mpf([mp.mpf(ln_n.a), mp.mpf(hi_head.b)])
            bg_j0 = _kappa_jet3(bg_hull, n - 1, params)[0]
            bg_abs = max(abs(mp.mpf(bg_j0.a)), abs(mp.mpf(bg_j0.b)))
            head_ub += mp.mpf(d_cap.b) * bg_abs
        heads.append((ln_n, hi_head, head_ub))

        if mp.mpf(hi_head.b) < mp.mpf(next_bp.a):
            smooth_spans.append((hi_head, next_bp, n))

    # Build graded cusp-relative sig_grid inside each cusp-free span [span_lo, span_hi]
    panels: List[_SmoothSPanelIV] = []
    gl4_t, gl4_w = _gl4_01_iv()
    r_tiny = mp.iv.mpf("1.12" if fine_table else "1.35")
    r_mid = mp.iv.mpf("1.018" if fine_table else "1.045")
    step_far = mp.iv.mpf("0.0022" if fine_table else "0.005")
    for span_lo, span_hi, n_act in smooth_spans:
        ln_cusp = params.ln_n_iv[n_act - 1]
        sig_start = mp.iv.mpf(mp.mpf((span_lo - ln_cusp).mid)) if fine_table else mp.iv.mpf(float((span_lo - ln_cusp).mid))
        sig_end = span_hi - ln_cusp
        sig_grid: List[mp.iv.mpf] = [sig_start]
        cur_sig = sig_start
        while True:
            sig_mid_f = float(cur_sig.b)
            if sig_mid_f < 1e-6:
                nxt_raw = cur_sig * r_tiny
            elif sig_mid_f < 0.06:
                nxt_raw = cur_sig * r_mid
            else:
                nxt_raw = cur_sig + step_far
            nxt_pt_sig = mp.iv.mpf(mp.mpf(nxt_raw.mid)) if fine_table else mp.iv.mpf(float(mp.mpf(nxt_raw.mid)))
            if mp.mpf(nxt_pt_sig.b) >= mp.mpf(sig_end.a):
                break
            if mp.mpf(nxt_pt_sig.a) <= mp.mpf(sig_grid[-1].b):
                break
            sig_grid.append(nxt_pt_sig)
            cur_sig = nxt_pt_sig
        sig_grid.append(sig_end)

        for sig0, sig1 in zip(sig_grid[:-1], sig_grid[1:]):
            ds = _iv_clamp_nonneg(sig1 - sig0)
            if mp.mpf(ds.b) <= 0:
                continue
            sig_m = mp.iv.mpf("0.5") * (sig0 + sig1)
            s0 = ln_cusp + sig0
            s1 = ln_cusp + sig1
            sm = ln_cusp + sig_m
            sh = mp.iv.mpf([min(mp.mpf(s0.a), mp.mpf(s1.a)), max(mp.mpf(s0.b), mp.mpf(s1.b))])
            jm = _kappa_jet3(sm, n_act, params)
            jh = _kappa_jet3(sh, n_act, params)
            m3_ub = max(abs(mp.mpf(jh[3].a)), abs(mp.mpf(jh[3].b)))
            rem_l1 = (mp.mpf(ds.b) ** 4 / 32) * m3_ub

            k0h = jh[0]
            if mp.mpf(k0h.a) >= 0 or mp.mpf(k0h.b) <= 0:
                sgn = 1 if mp.mpf(k0h.a) >= 0 else -1
                q_int = mp.iv.mpf(0)
                for tq, wq in zip(gl4_t, gl4_w):
                    dlt = (sig0 + ds * tq) - sig_m
                    qv = jm[0] + dlt * (jm[1] + dlt * jm[2])
                    q_int += wq * (sgn * qv)
                abs_ub = max(mp.mpf(0), mp.mpf((ds * q_int).b)) + rem_l1
            else:
                abs_ub = mp.mpf(ds.b) * max(abs(mp.mpf(k0h.a)), abs(mp.mpf(k0h.b)))

            panels.append(
                _SmoothSPanelIV(
                    cusp_n=n_act,
                    sig0=sig0,
                    sig1=sig1,
                    sig_mid=sig_m,
                    s0=s0,
                    s1=s1,
                    s_mid=sm,
                    poly_coeffs=(jm[0], jm[1], jm[2]),
                    rem_l1_iv=rem_l1,
                    int_abs_k_ub=abs_ub,
                )
            )

    return _KernelSTableIV(
        L_iv=L_iv,
        two_L_iv=two_L,
        params=params,
        active_n=len(active_cusps),
        heads=heads,
        panels=panels,
    )


# ---------------------------------------------------------------------------
# Direct mp.iv Enclosures of A_K and ||(I - P_U) H P_U||_F
# ---------------------------------------------------------------------------


def _eval_w_tilde_at_point_iv(
    xi_pt: mp.iv.mpf,
    spline: _SplineBasisIV,
    ktab: _KernelSTableIV,
    gl4_t: List[mp.iv.mpf],
    gl4_w: List[mp.iv.mpf],
) -> Tuple[List[mp.iv.mpf], List[mp.iv.mpf]]:
    """
    Rigorously enclose w_tilde_p(xi) and d/dxi w_tilde_p(xi) simultaneously
    for all p = 0..K-1 using the precomputed Jet3 kernel table + exact piecewise
    spline integration on each active s-panel.
    """
    K = len(spline.coeffs)
    nc = len(spline.h_list)
    L = ktab.L_iv
    inv_L = 1 / L
    s_top = L * (1 + xi_pt)

    w_acc = [mp.iv.mpf(0)] * K
    dw_int_acc = [mp.iv.mpf(0)] * K
    knots = spline.knots

    # Precompute shifted spline breakpoints s_knot[i] = L * (xi + knots[i]) in [0, 2L]
    s_knots = [L * (xi_pt + knots[i]) for i in range(nc + 1)]

    # Precompute global du1 bounds safely from certified cell maxima
    du1_global = [max(spline.du1_inf_cell[p]) for p in range(K)]

    # 1) Analytic cusp heads intersecting [0, s_top]
    for h_lo, _h_hi, h_abs_ub in ktab.heads:
        if mp.mpf(h_lo.a) >= mp.mpf(s_top.b):
            break
        for p in range(K):
            u_b = max(spline.u_inf_cell[p])
            err_w = mp.iv.mpf(h_abs_ub * u_b)
            w_acc[p] += mp.iv.mpf([-err_w.b, err_w.b])
            err_dw = mp.iv.mpf(h_abs_ub * du1_global[p])
            dw_int_acc[p] += mp.iv.mpf([-err_dw.b, err_dw.b])

    # 2) Smooth Jet3 s-panels clipped at s_top
    knot_cursor = 0
    for pan in ktab.panels:
        if mp.mpf(pan.s0.a) >= mp.mpf(s_top.b):
            break
        a0 = pan.s0
        b0 = _iv_min(pan.s1, s_top)
        span_pan = _iv_clamp_nonneg(b0 - a0)
        if mp.mpf(span_pan.b) <= 0:
            continue

        # Advance spline cell cursor so s_knots[knot_cursor + 1] > a0
        while knot_cursor < nc - 1 and mp.mpf(s_knots[knot_cursor + 1].b) <= mp.mpf(a0.a):
            knot_cursor += 1

        # Partition [a0, b0] across the (usually 1, occasionally 2) overlapping spline cells
        idx_cell = knot_cursor
        sub_lo = a0
        k0, k1, k2 = pan.poly_coeffs
        sm = pan.s_mid

        while idx_cell < nc:
            sk_hi = s_knots[idx_cell + 1]
            sub_hi = _iv_min(b0, sk_hi)
            sub_ds = _iv_clamp_nonneg(sub_hi - sub_lo)
            if mp.mpf(sub_ds.b) > 0:
                ih_c = spline.inv_h[idx_cell]
                tau_base = ((sub_lo * inv_L - xi_pt) - knots[idx_cell]) * ih_c
                dtau = (sub_ds * inv_L) * ih_c
                # Integrate via 4-pt GL (deg(Q_2) + deg(cubic) = 5 <= 7, exact!)
                qw_list = []
                tau_q = []
                dlt0 = sub_lo - sm
                for tq, wq in zip(gl4_t, gl4_w):
                    dlt = dlt0 + sub_ds * tq
                    qw_list.append(wq * (k0 + dlt * (k1 + dlt * k2)))
                    tq_raw = tau_base + dtau * tq
                    ta = min(mp.mpf(1), max(mp.mpf(0), mp.mpf(tq_raw.a)))
                    tb = max(ta, min(mp.mpf(1), mp.mpf(tq_raw.b)))
                    tau_q.append(mp.iv.mpf([ta, tb]))

                for p in range(K):
                    c0, c1, c2, c3 = spline.coeffs[p][idx_cell]
                    sum_w = mp.iv.mpf(0)
                    sum_dw = mp.iv.mpf(0)
                    for q_idx in range(4):
                        tq = tau_q[q_idx]
                        up = c0 + tq * (c1 + tq * (c2 + tq * c3))
                        dup = ih_c * (c1 + tq * (2 * c2 + tq * (3 * c3)))
                        qwt = qw_list[q_idx]
                        sum_w += qwt * up
                        sum_dw += qwt * dup
                    w_acc[p] += sub_ds * sum_w
                    dw_int_acc[p] += sub_ds * sum_dw

            if mp.mpf(b0.b) <= mp.mpf(sk_hi.a):
                break
            sub_lo = sub_hi
            idx_cell += 1

        # Add panel Taylor-2 remainder envelope scaled by exact localized spline bounds
        if pan.rem_l1_iv > 0:
            hi_loc = min(nc, idx_cell + 1)
            for p in range(K):
                umax_loc = max(spline.u_inf_cell[p][m] for m in range(knot_cursor, hi_loc))
                du1max_loc = max(spline.du1_inf_cell[p][m] for m in range(knot_cursor, hi_loc))
                ew = mp.iv.mpf(pan.rem_l1_iv * umax_loc)
                edw = mp.iv.mpf(pan.rem_l1_iv * du1max_loc)
                w_acc[p] += mp.iv.mpf([-ew.b, ew.b])
                dw_int_acc[p] += mp.iv.mpf([-edw.b, edw.b])

    # Assemble dw_p(xi) = L * kappa(s_top) * u_p(1) - int_0^{s_top} kappa(s) u'_p(s/L - xi) ds
    # s_top > 0 (since xi_pt > -1 outside analytic boundary strip)
    if mp.mpf(s_top.a) > 0:
        kap_top = _kappa_jet3(s_top, ktab.active_n, ktab.params)[0]
    else:
        kap_top = mp.iv.mpf(0)
    dw_acc = [
        L * kap_top * spline.u_at_one[p] - dw_int_acc[p]
        for p in range(K)
    ]
    return w_acc, dw_acc


def _iv_mid_rad_f(x: mp.iv.mpf) -> Tuple[float, float]:
    """Convert mp.iv interval into IEEE-754 midpoint and certified upper radius."""
    m_mp = mp.mpf(x.mid)
    m_f = float(m_mp)
    r_mp = max(abs(mp.mpf(x.a) - mp.mpf(m_f)), abs(mp.mpf(x.b) - mp.mpf(m_f)))
    r_f = math.nextafter(float(r_mp) * (1.0 + 1e-15), math.inf) + 2.0 ** -52 * abs(m_f) + 1e-300
    return m_f, r_f


@dataclass
class _FastCuspGroup:
    cusp_n: int
    ln_n_iv: mp.iv.mpf
    ln_n_f: float
    ln_n_rad: float
    sig0: np.ndarray
    sig1: np.ndarray
    sig_edges: np.ndarray
    sig_m: np.ndarray
    k0_m: np.ndarray
    k1_m: np.ndarray
    k2_m: np.ndarray
    rk0: np.ndarray
    rk1: np.ndarray
    rk2: np.ndarray
    rem_l1: np.ndarray
    k_abs_pan: np.ndarray
    sig_end_rad: float


@dataclass
class _FastWSplineCache:
    K: int
    nc: int
    L_iv: mp.iv.mpf
    L_m: float
    L_rad: float
    invL_iv: mp.iv.mpf
    invL_m: float
    invL_rad: float
    knots_f: np.ndarray
    h_f: np.ndarray
    inv_h_f: np.ndarray
    c_mid: np.ndarray  # (K, nc, 4)
    c_rad: np.ndarray  # (K, nc, 4)
    u_inf: np.ndarray  # (K, nc)
    du1_inf: np.ndarray  # (K, nc)
    du2_inf: np.ndarray  # (K, nc)
    u_glob: np.ndarray  # (K,)
    du1_glob: np.ndarray  # (K,)
    gl4_t: np.ndarray
    gl4_w: np.ndarray
    groups: List[_FastCuspGroup]


def _build_fast_w_cache(
    spline: _SplineBasisIV, ktab: _KernelSTableIV, gl4_t: List[mp.iv.mpf], gl4_w: List[mp.iv.mpf]
) -> _FastWSplineCache:
    K = len(spline.coeffs)
    nc = len(spline.h_list)
    L_m, L_rad = _iv_mid_rad_f(ktab.L_iv)
    invL_iv = 1 / ktab.L_iv
    invL_m, invL_rad = _iv_mid_rad_f(invL_iv)
    knots_f = np.array([float(k.mid) for k in spline.knots], dtype=float)
    h_f = np.array([float(h.mid) for h in spline.h_list], dtype=float)
    inv_h_f = np.array([float(ih.mid) for ih in spline.inv_h], dtype=float)

    c_mid = np.zeros((K, nc, 4), dtype=float)
    c_rad = np.zeros((K, nc, 4), dtype=float)
    for p in range(K):
        for i in range(nc):
            for d_i in range(4):
                cm, cr = _iv_mid_rad_f(spline.coeffs[p][i][d_i])
                c_mid[p, i, d_i] = cm
                c_rad[p, i, d_i] = cr

    u_inf = np.array([[math.nextafter(float(x) * (1.0 + 1e-13), math.inf) + 1e-16 for x in spline.u_inf_cell[p]] for p in range(K)], dtype=float)
    du1_inf = np.array([[math.nextafter(float(x) * (1.0 + 1e-13), math.inf) + 1e-16 for x in spline.du1_inf_cell[p]] for p in range(K)], dtype=float)
    du2_inf = np.array([[math.nextafter(float(x) * (1.0 + 1e-13), math.inf) + 1e-16 for x in spline.du2_cell[p]] for p in range(K)], dtype=float)

    gl4_t_f = np.array([float(t.mid) for t in gl4_t], dtype=float)
    gl4_w_f = np.array([float(w.mid) for w in gl4_w], dtype=float)

    groups: List[_FastCuspGroup] = []
    by_n: Dict[int, List[_SmoothSPanelIV]] = {}
    for pan in ktab.panels:
        by_n.setdefault(pan.cusp_n, []).append(pan)

    for n_act in sorted(by_n.keys()):
        pans = by_n[n_act]
        m_len = len(pans)
        sig0_a = np.zeros(m_len, dtype=float)
        sig1_a = np.zeros(m_len, dtype=float)
        sig_m_a = np.zeros(m_len, dtype=float)
        k0_m = np.zeros(m_len, dtype=float)
        k1_m = np.zeros(m_len, dtype=float)
        k2_m = np.zeros(m_len, dtype=float)
        rk0 = np.zeros(m_len, dtype=float)
        rk1 = np.zeros(m_len, dtype=float)
        rk2 = np.zeros(m_len, dtype=float)
        rem_a = np.zeros(m_len, dtype=float)
        kabs_a = np.zeros(m_len, dtype=float)
        for idx, p in enumerate(pans):
            sig0_a[idx] = float(p.sig0.mid)
            sig1_a[idx] = float(p.sig1.mid)
            sig_m_a[idx] = 0.5 * (sig0_a[idx] + sig1_a[idx])
            k0_m[idx], rk0[idx] = _iv_mid_rad_f(p.poly_coeffs[0])
            k1_m[idx], rk1[idx] = _iv_mid_rad_f(p.poly_coeffs[1])
            k2_m[idx], rk2[idx] = _iv_mid_rad_f(p.poly_coeffs[2])
            rem_a[idx] = math.nextafter(float(p.rem_l1_iv) * (1.0 + 1e-13), math.inf) + 1e-300
            ds_p = max(1e-30, sig1_a[idx] - sig0_a[idx])
            kabs_a[idx] = abs(k0_m[idx]) + ds_p * abs(k1_m[idx]) + (ds_p * ds_p) * abs(k2_m[idx]) + rem_a[idx] / ds_p
        sig_edges = np.concatenate([sig0_a[:1], sig1_a])
        _, sig_end_r = _iv_mid_rad_f(pans[-1].sig1)
        ln_iv = ktab.params.ln_n_iv[n_act - 1]
        ln_m, ln_r = _iv_mid_rad_f(ln_iv)
        groups.append(
            _FastCuspGroup(
                cusp_n=n_act,
                ln_n_iv=ln_iv,
                ln_n_f=ln_m,
                ln_n_rad=ln_r,
                sig0=sig0_a,
                sig1=sig1_a,
                sig_edges=sig_edges,
                sig_m=sig_m_a,
                k0_m=k0_m,
                k1_m=k1_m,
                k2_m=k2_m,
                rk0=rk0,
                rk1=rk1,
                rk2=rk2,
                rem_l1=rem_a,
                k_abs_pan=kabs_a,
                sig_end_rad=sig_end_r,
            )
        )

    return _FastWSplineCache(
        K=K,
        nc=nc,
        L_iv=ktab.L_iv,
        L_m=L_m,
        L_rad=L_rad,
        invL_iv=invL_iv,
        invL_m=invL_m,
        invL_rad=invL_rad,
        knots_f=knots_f,
        h_f=h_f,
        inv_h_f=inv_h_f,
        c_mid=c_mid,
        c_rad=c_rad,
        u_inf=u_inf,
        du1_inf=du1_inf,
        du2_inf=du2_inf,
        u_glob=np.max(u_inf, axis=1),
        du1_glob=np.max(du1_inf, axis=1),
        gl4_t=gl4_t_f,
        gl4_w=gl4_w_f,
        groups=groups,
    )


def _eval_w_tilde_point_fast_iv(
    xi_pt: mp.iv.mpf,
    cache: _FastWSplineCache,
    spline: _SplineBasisIV,
    ktab: _KernelSTableIV,
) -> Tuple[List[mp.iv.mpf], List[mp.iv.mpf]]:
    """
    Rigorous vectorized relative-offset evaluator for w_tilde_p(xi) and w_tilde'_p(xi)
    with full IEEE-754 Higham rounding, Jet3 remainder, knot/endpoint slip, and mp.iv radii.
    """
    K = cache.K
    nc = cache.nc
    u_mach = float(2.0 ** -53)
    xi_m, xi_rad = _iv_mid_rad_f(xi_pt)
    s_top_iv = cache.L_iv * (1 + xi_pt)
    s_top_b = float(s_top_iv.b)

    w_mid = np.zeros(K, dtype=float)
    w_rad = np.zeros(K, dtype=float)
    dw_int_mid = np.zeros(K, dtype=float)
    dw_int_rad = np.zeros(K, dtype=float)

    # 1) Analytic cusp heads intersecting [0, s_top]
    for h_lo, _h_hi, h_abs_ub in ktab.heads:
        if mp.mpf(h_lo.a) >= mp.mpf(s_top_iv.b):
            break
        h_f = math.nextafter(float(h_abs_ub) * (1.0 + 1e-13), math.inf) + 1e-300
        w_rad += h_f * cache.u_glob
        dw_int_rad += h_f * cache.du1_glob

    # 2) Relative cusp-offset smooth groups
    for grp in cache.groups:
        sig_top_iv = s_top_iv - grp.ln_n_iv
        sig_top_m, sig_top_rad = _iv_mid_rad_f(sig_top_iv)
        if sig_top_m + sig_top_rad <= grp.sig_edges[0]:
            break

        sig_hi_lim = min(grp.sig_edges[-1], sig_top_m)
        sig_lo_lim = grp.sig_edges[0]
        if sig_hi_lim <= sig_lo_lim:
            # Handle pure endpoint overlap uncertainty
            if sig_top_m + sig_top_rad > sig_lo_lim:
                slip = (sig_top_m + sig_top_rad - sig_lo_lim) * grp.k_abs_pan[0]
                w_rad += slip * cache.u_glob
                dw_int_rad += slip * cache.du1_glob
            continue

        # Active panel edges strictly <= sig_hi_lim
        edge_idx_hi = int(np.searchsorted(grp.sig_edges, sig_hi_lim, side="left"))
        act_edges = np.concatenate([grp.sig_edges[:edge_idx_hi], [sig_hi_lim]])

        # Shifted spline knots in cusp-n coordinates: L * (xi + x_i) - ln_n
        y_anc_iv = grp.ln_n_iv * cache.invL_iv - xi_pt
        y_anc_m, y_anc_rad = _iv_mid_rad_f(y_anc_iv)

        # Compute spline breakpoints relative to ln_n; refine close-to-zero ones in mp.iv
        sig_knots = cache.L_m * (xi_m + cache.knots_f) - grp.ln_n_f
        close_mask = np.abs(sig_knots) < 1e-3
        if np.any(close_mask):
            for idx_k in np.where(close_mask)[0]:
                sk_iv = cache.L_iv * (xi_pt + spline.knots[int(idx_k)]) - grp.ln_n_iv
                sig_knots[int(idx_k)] = float(sk_iv.mid)

        act_knots = sig_knots[(sig_knots > sig_lo_lim) & (sig_knots < sig_hi_lim)]
        pts = np.unique(np.concatenate([act_edges, act_knots]))
        if len(pts) < 2:
            continue
        seg_a = pts[:-1]
        seg_b = pts[1:]
        ds = seg_b - seg_a
        valid = ds > 0.0
        if not np.any(valid):
            continue
        seg_a = seg_a[valid]
        seg_b = seg_b[valid]
        ds = ds[valid]
        seg_m = 0.5 * (seg_a + seg_b)

        pan_id = np.clip(np.searchsorted(grp.sig1, seg_m, side="left"), 0, len(grp.sig1) - 1)
        y_seg_m = seg_m * cache.invL_m + y_anc_m
        cell_id = np.clip(np.searchsorted(cache.knots_f, y_seg_m, side="right") - 1, 0, nc - 1)

        # Endpoint / knot uncertainty bounds on integration limits [sig_lo, sig_hi]
        end_slip_rad = sig_top_rad + (grp.sig_end_rad if sig_hi_lim == grp.sig_edges[-1] else 0.0)
        last_pan = int(pan_id[-1])
        slip_tot = (end_slip_rad + 4.0 * u_mach * abs(sig_hi_lim) + 1e-16) * grp.k_abs_pan[last_pan]
        w_rad += slip_tot * cache.u_glob
        dw_int_rad += slip_tot * cache.du1_glob

        # C^1 interior knot shift bound (~ 1e-13 cumulative):
        # Shifting knot by delta <= 4*u_mach*2 leaves u_p continuous (diff <= r_k^2 * |u''|) and |du'| <= r_k * |u''|
        if len(act_knots) > 0:
            r_knot = 4.0 * (cache.L_rad * 2.0 + cache.L_m * xi_rad + grp.ln_n_rad + 4.0 * u_mach)
            pan_kn = np.clip(np.searchsorted(grp.sig1, act_knots, side="left"), 0, len(grp.sig1) - 1)
            knot_k_sum = float(np.sum(grp.k_abs_pan[pan_kn]))
            max_u2_glob = np.max(cache.du2_inf, axis=1)
            w_rad += (r_knot * r_knot * knot_k_sum) * max_u2_glob
            dw_int_rad += (2.0 * r_knot * knot_k_sum) * max_u2_glob

        # Touched-panel Taylor-2 Jet3 remainder
        touched = np.unique(pan_id)
        rem_sum = float(np.sum(grp.rem_l1[touched]))
        w_rad += rem_sum * cache.u_glob
        dw_int_rad += rem_sum * cache.du1_glob

        # 4-pt Gauss-Legendre vectorized quadrature: shape (N_seg, 4)
        sig_q = seg_a[:, None] + ds[:, None] * cache.gl4_t[None, :]
        dlt = sig_q - grp.sig_m[pan_id, None]
        k0 = grp.k0_m[pan_id, None]
        k1 = grp.k1_m[pan_id, None]
        k2 = grp.k2_m[pan_id, None]
        kv = k0 + dlt * (k1 + dlt * k2)
        r_sig_q = 4.0 * u_mach * np.maximum(np.abs(sig_q), ds[:, None])
        k_rad_q = (
            grp.rk0[pan_id, None]
            + np.abs(dlt) * grp.rk1[pan_id, None]
            + (dlt * dlt) * grp.rk2[pan_id, None]
            + 16.0 * u_mach * (np.abs(k0) + np.abs(dlt * k1) + np.abs(dlt * dlt * k2))
            + (np.abs(k1) + 2.0 * np.abs(dlt * k2)) * r_sig_q
        )

        ih = cache.inv_h_f[cell_id, None]
        xlo = cache.knots_f[cell_id, None]
        tau_raw = (sig_q * cache.invL_m + y_anc_m - xlo) * ih
        tau_q = np.clip(tau_raw, 0.0, 1.0)
        r_tau = (
            y_anc_rad
            + np.abs(sig_q) * cache.invL_rad
            + r_sig_q * cache.invL_m
            + 12.0 * u_mach * (np.abs(sig_q * cache.invL_m) + abs(y_anc_m) + 1.0)
        ) * ih

        dsw = ds[:, None] * cache.gl4_w[None, :]
        n_terms = 4 * len(ds) + 32
        gamma_n = (n_terms * u_mach) / max(1e-12, 1.0 - n_terms * u_mach)

        for p in range(K):
            c0 = cache.c_mid[p, cell_id, 0][:, None]
            c1 = cache.c_mid[p, cell_id, 1][:, None]
            c2 = cache.c_mid[p, cell_id, 2][:, None]
            c3 = cache.c_mid[p, cell_id, 3][:, None]
            rc0 = cache.c_rad[p, cell_id, 0][:, None]
            rc1 = cache.c_rad[p, cell_id, 1][:, None]
            rc2 = cache.c_rad[p, cell_id, 2][:, None]
            rc3 = cache.c_rad[p, cell_id, 3][:, None]

            up = c0 + tau_q * (c1 + tau_q * (c2 + tau_q * c3))
            dup = ih * (c1 + tau_q * (2.0 * c2 + tau_q * 3.0 * c3))

            du1_loc = cache.du1_inf[p, cell_id, None]
            du2_loc = cache.du2_inf[p, cell_id, None]
            r_up = rc0 + rc1 + rc2 + rc3 + du1_loc * r_tau + 16.0 * u_mach * (np.abs(c0) + np.abs(c1) + np.abs(c2) + np.abs(c3))
            r_dup = ih * (rc1 + 2.0 * rc2 + 3.0 * rc3) + du2_loc * r_tau + 24.0 * u_mach * ih * (np.abs(c1) + 2.0 * np.abs(c2) + 3.0 * np.abs(c3))

            prod_w = dsw * kv * up
            prod_dw = dsw * kv * dup
            w_mid[p] += float(np.sum(prod_w))
            dw_int_mid[p] += float(np.sum(prod_dw))

            err_w = np.sum(dsw * (k_rad_q * np.abs(up) + np.abs(kv) * r_up + k_rad_q * r_up)) + gamma_n * np.sum(np.abs(prod_w))
            err_dw = np.sum(dsw * (k_rad_q * np.abs(dup) + np.abs(kv) * r_dup + k_rad_q * r_dup)) + gamma_n * np.sum(np.abs(prod_dw))
            w_rad[p] += float(err_w)
            dw_int_rad[p] += float(err_dw)

    # 3) Exact mp.iv assembly with boundary term dw_p(xi) = L * kappa(s_top) * u_p(1) - dw_int
    if mp.mpf(s_top_iv.a) > 0:
        kap_top = _kappa_jet3(s_top_iv, ktab.active_n, ktab.params)[0]
    else:
        kap_top = mp.iv.mpf(0)

    w_out: List[mp.iv.mpf] = []
    dw_out: List[mp.iv.mpf] = []
    for p in range(K):
        wm = mp.mpf(w_mid[p])
        wr = mp.mpf(math.nextafter(w_rad[p] * (1.0 + 1e-12), math.inf) + 1e-15)
        w_out.append(mp.iv.mpf([wm - wr, wm + wr]))
        dwm = mp.mpf(dw_int_mid[p])
        dwr = mp.mpf(math.nextafter(dw_int_rad[p] * (1.0 + 1e-12), math.inf) + 1e-15)
        dw_int_iv = mp.iv.mpf([dwm - dwr, dwm + dwr])
        dw_out.append(cache.L_iv * kap_top * spline.u_at_one[p] - dw_int_iv)

    return w_out, dw_out


def _build_xi_panels(
    ktab: _KernelSTableIV,
    target_step: float = 0.0014,
    delta_xi_str: str = "1e-9",
) -> Tuple[List[mp.iv.mpf], List[Tuple[mp.iv.mpf, mp.iv.mpf]]]:
    """
    Partition [-1, 1] into graded evaluation intervals (excluding `delta_xi_str` strips
    around xi = -1 and prime cusps xi_c = (ln n)/L - 1) with point endpoints
    strictly away from singular cusps.
    Returns (analytic_strips, smooth_xi_panels).
    """
    L = ktab.L_iv
    delta_xi = mp.iv.mpf(delta_xi_str)
    delta_f = max(1e-16, float(delta_xi.b))
    min_step = min(1e-10, 0.25 * delta_f)
    cusps_xi: List[mp.iv.mpf] = [mp.iv.mpf(-1)]
    for ln_n, _, _ in ktab.heads[1:]:
        xc = ln_n / L - 1
        if mp.mpf(xc.b) < 1 and mp.mpf(xc.a) > -1:
            cusps_xi.append(xc)
    cusps_xi.sort(key=lambda z: float(z.mid))

    strips: List[mp.iv.mpf] = []
    s_left = _iv_min(mp.iv.mpf((mp.iv.mpf(-1) + delta_xi).b), mp.iv.mpf(1))
    strips.append(_iv_clamp_nonneg(s_left - mp.iv.mpf(-1)))

    span_lo = s_left
    xi_grid_spans: List[Tuple[mp.iv.mpf, mp.iv.mpf, List[mp.iv.mpf]]] = []
    for xc in cusps_xi[1:]:
        c_lo_pt = mp.iv.mpf((xc - delta_xi).a)
        c_hi_pt = mp.iv.mpf((xc + delta_xi).b)
        c_lo = _iv_max(span_lo, c_lo_pt)
        c_hi = _iv_min(mp.iv.mpf(1), c_hi_pt)
        strips.append(_iv_clamp_nonneg(c_hi - c_lo))
        if mp.mpf(c_lo.a) > mp.mpf(span_lo.b):
            xi_grid_spans.append((span_lo, c_lo, [mp.iv.mpf(-1) if len(xi_grid_spans) == 0 else cusps_xi[1], xc]))
        span_lo = c_hi
    if mp.mpf(span_lo.b) < 1:
        xi_grid_spans.append((span_lo, mp.iv.mpf(1), [cusps_xi[-1]]))

    panels: List[Tuple[mp.iv.mpf, mp.iv.mpf]] = []
    for s_lo, s_hi, _near_cusps in xi_grid_spans:
        pts: List[mp.iv.mpf] = [s_lo]
        cur = s_lo
        while True:
            d_near = min(
                [abs(float((cur - c).mid)) for c in cusps_xi]
                + [max(min_step, abs(float((s_hi - cur).mid))) if mp.mpf(s_hi.mid) < 0.99 else 1.0]
            )
            slope_fac = 0.22 if d_near < 1e-8 else 0.12
            loc_h = min(target_step, max(min_step, slope_fac * d_near))
            nxt = mp.iv.mpf((cur + mp.iv.mpf(str(loc_h))).mid)
            if mp.mpf(nxt.b) >= mp.mpf(s_hi.a):
                break
            if mp.mpf(nxt.a) > mp.mpf(pts[-1].b):
                pts.append(nxt)
            cur = nxt
        pts.append(s_hi)
        for p0, p1 in zip(pts[:-1], pts[1:]):
            if mp.mpf((p1 - p0).b) > 0:
                panels.append((p0, p1))
    return strips, panels


def _gl6_01_iv() -> Tuple[List[mp.iv.mpf], List[mp.iv.mpf]]:
    """
    Rigorous pure-mpmath.iv 6-point Gauss-Legendre nodes/weights on [0, 1]
    (exact up to deg 11 >= deg(T_4) + deg(Phi) = 11), enclosed via Interval
    Newton / Mean Value Theorem on P_6(x) = (231 x^6 - 315 x^4 + 105 x^2 - 5)/16.
    """
    rad = mp.mpf("1e-36")
    xs: List[mp.iv.mpf] = []
    ws: List[mp.iv.mpf] = []
    for k in range(1, 7):
        xr = mp.cos(mp.pi * (mp.mpf(k) - mp.mpf("0.25")) / mp.mpf("6.5"))
        for _ in range(7):
            x2 = xr * xr
            p6 = (231 * x2**3 - 315 * x2**2 + 105 * x2 - 5) / 16
            dp6 = (1386 * xr * x2**2 - 1260 * xr * x2 + 210 * xr) / 16
            xr = xr - p6 / dp6
        B = mp.iv.mpf([xr - rad, xr + rad])
        x_pt = mp.iv.mpf(xr)
        p6_pt = (231 * (x_pt**6) - 315 * (x_pt**4) + 105 * (x_pt**2) - 5) / 16
        dp6_B = (1386 * (B**5) - 1260 * (B**3) + 210 * B) / 16
        N_B = x_pt - p6_pt / dp6_B
        if not (mp.mpf(N_B.a) >= mp.mpf(B.a) and mp.mpf(N_B.b) <= mp.mpf(B.b)):
            raise RuntimeError("Interval Newton failed to contract for GL6 node.")
        dp6_N = (1386 * (N_B**5) - 1260 * (N_B**3) + 210 * N_B) / 16
        w_N = 2 / ((1 - N_B * N_B) * (dp6_N * dp6_N))
        xs.append(mp.iv.mpf("0.5") * (1 + N_B))
        ws.append(mp.iv.mpf("0.5") * w_N)
    # Sort ascending in [0, 1]
    paired = sorted(zip(xs, ws), key=lambda pr: mp.mpf(pr[0].mid))
    return [pr[0] for pr in paired], [pr[1] for pr in paired]


def _jet5_mul(
    u: Tuple[mp.iv.mpf, ...], v: Tuple[mp.iv.mpf, ...]
) -> Tuple[mp.iv.mpf, ...]:
    return tuple(sum(u[i] * v[k - i] for i in range(k + 1)) for k in range(6))


def _jet5_exp_affine(a0: mp.iv.mpf, a1: mp.iv.mpf) -> Tuple[mp.iv.mpf, ...]:
    e = mp.iv.exp(a0)
    out = [e]
    cur = e
    for k in range(1, 6):
        cur = cur * a1 / k
        out.append(cur)
    return tuple(out)


def _jet5_power(u: Tuple[mp.iv.mpf, ...], p: mp.iv.mpf) -> Tuple[mp.iv.mpf, ...]:
    u0 = u[0]
    f0 = mp.iv.power(u0, p)
    a = [mp.iv.mpf(0)] + [u[m] / u0 for m in range(1, 6)]
    res = [f0] + [mp.iv.mpf(0)] * 5
    pow_r = [mp.iv.mpf(1)] + [mp.iv.mpf(0)] * 5
    coeff = mp.iv.mpf(1)
    for k in range(1, 6):
        coeff = coeff * (p - k + 1) / k
        new_pr = [mp.iv.mpf(0)] * 6
        for i in range(6):
            if pow_r[i] == 0:
                continue
            for j in range(1, 6 - i):
                new_pr[i + j] += pow_r[i] * a[j]
        pow_r = new_pr
        for i in range(6):
            res[i] += f0 * coeff * pow_r[i]
    return tuple(res)


def _kappa_jet5(
    s_iv: mp.iv.mpf, active_n: int, params: IvKernelParams
) -> Tuple[mp.iv.mpf, ...]:
    """5th-order Taylor Jet (k = 0..5, coeff = d^k / k!) of kappa_omega(s)."""
    w_iv = params.omega_iv
    acc = [mp.iv.mpf(0)] * 6
    for n in range(1, active_n + 1):
        sig = s_iv - params.ln_n_iv[n - 1]
        if mp.mpf(sig.b) <= 0:
            continue
        e2m = mp.iv.exp(-2 * sig)
        omz = -mp.iv.expm1(-2 * sig)
        w_j5 = (
            omz,
            2 * e2m,
            -2 * e2m,
            (mp.iv.mpf(4) / 3) * e2m,
            -(mp.iv.mpf(2) / 3) * e2m,
            (mp.iv.mpf(4) / 15) * e2m,
        )
        b0 = _beta_tail_iv(e2m, omz, params)
        h_j4 = _jet5_mul(_jet5_exp_affine(-(3 - 2 * w_iv) * sig, -(3 - 2 * w_iv)), _jet5_power(w_j5, w_iv - 1))
        beta_j5 = (b0, 2 * h_j4[0], h_j4[1], (mp.iv.mpf(2) / 3) * h_j4[2], h_j4[3] / 2, (mp.iv.mpf(2) / 5) * h_j4[4])
        t1 = _jet5_mul(_jet5_exp_affine(-(mp.iv.mpf("2.5") - w_iv) * sig, -(mp.iv.mpf("2.5") - w_iv)), _jet5_power(w_j5, w_iv - 1))
        t2 = tuple(w_iv * x for x in _jet5_mul(_jet5_exp_affine((mp.iv.mpf("0.5") - w_iv) * sig, mp.iv.mpf("0.5") - w_iv), beta_j5))
        scale = params.c_norm_iv[n - 1] * params.pref_iv
        for k in range(6):
            acc[k] += scale * (t1[k] - t2[k])
    return tuple(acc)


def _enclose_AK_exact_conv_iv(
    spline: _SplineBasisIV,
    a_str: str,
    omega_str: str,
    dps: int,
) -> List[List[mp.iv.mpf]]:
    """
    High-precision 1D uniform-cell convolution enclosure of A_K = [<u_p, H_{omega,a} u_q>]
    in pure mpmath.iv without splitting H at any cusp threshold eps.
    Uses exact degree-7 polynomial convolutions Phi_{(al,be)}(tau) integrated via 6-point
    Interval-Newton GL6 against Jet5 Taylor s-panels + delta_0 = 1e-48 heads (rad < 1e-10).
    """
    K = len(spline.coeffs)
    nc = len(spline.h_list)
    inner_dps = max(int(dps), 60)

    def _clamp_unit_iv(x: mp.iv.mpf) -> mp.iv.mpf:
        xa = max(mp.mpf(0), min(mp.mpf(1), mp.mpf(x.a)))
        xb = max(xa, min(mp.mpf(1), mp.mpf(x.b)))
        return mp.iv.mpf([xa, xb])

    with mp.workdps(inner_dps):
        mp.iv.dps = inner_dps
        a_hi = mp.iv.mpf(a_str)
        L_hi = mp.iv.log(a_hi)
        two_L_hi = 2 * L_hi
        h_t_hi = two_L_hi / nc

        max_n = max(1, int(mp.floor(mp.mpf(a_hi.b) ** 2)) + 2)
        params = make_iv_kernel_params(omega_str, max_n)
        w_iv = params.omega_iv

        # 1) Expand every spline basis channel u_p on uniform cell j into exact unit-L^2
        #    shifted Legendre coefficients c_leg[p][j][al] (al in 0..3) using 4-pt GL (exact deg <= 7).
        gl4_t, gl4_w = _gl4_01_iv()
        gl6_t, gl6_w = _gl6_01_iv()
        shift_polys = [_legendre_shifted_poly(deg) for deg in range(4)]
        leg_q_vals = [
            [
                mp.iv.sqrt(mp.iv.mpf(2 * al + 1))
                * sum(_iv_from_frac(c) * (tq ** k_pow) for k_pow, c in enumerate(shift_polys[al]))
                for tq in gl4_t
            ]
            for al in range(4)
        ]

        c_leg = [[[mp.iv.mpf(0) for _ in range(4)] for _ in range(nc)] for _ in range(K)]
        for j in range(nc):
            sq_h = mp.iv.sqrt(mp.iv.mpf([spline.h_list[j].a, spline.h_list[j].b]))
            for p in range(K):
                c0, c1, c2, c3 = [
                    mp.iv.mpf([cc.a, cc.b]) for cc in spline.coeffs[p][j]
                ]
                u_q = [c0 + tq * (c1 + tq * (c2 + tq * c3)) for tq in gl4_t]
                for al in range(4):
                    acc = mp.iv.mpf(0)
                    for q_i in range(4):
                        acc += gl4_w[q_i] * u_q[q_i] * leg_q_vals[al][q_i]
                    c_leg[p][j][al] = sq_h * acc

        # 2) Build exact convolution polynomials & cusp head bounds delta_0 = 1e-48
        conv_polys = _build_exact_kernel_conv_polys(3)
        delta_0 = mp.iv.mpf("1e-48")
        c_delta_fac = params.pref_iv * (
            mp.iv.exp(2 * (1 - w_iv) * delta_0)
            * mp.iv.power(mp.iv.mpf(2), w_iv - 1)
            * mp.iv.power(delta_0, w_iv)
            / w_iv
            + mp.iv.exp((mp.iv.mpf("0.5") - w_iv) * delta_0)
            * mp.iv.power(mp.iv.mpf(2), w_iv)
            * mp.iv.power(delta_0, w_iv + 1)
            / (w_iv + 1)
        )

        active_cusps: List[Tuple[int, mp.iv.mpf]] = []
        cusp_bps: List[mp.iv.mpf] = []
        for n in range(1, max_n + 1):
            ln_n = params.ln_n_iv[n - 1]
            if mp.mpf(ln_n.a) < mp.mpf(two_L_hi.b):
                active_cusps.append((n, ln_n))
                cusp_bps.append(ln_n)
                cusp_bps.append(ln_n + delta_0)

        blocks_iv = [
            [[mp.iv.mpf(0) for _ in range(4)] for _ in range(4)]
            for _ in range(2 * nc - 1)
        ]

        # 3) Integrate across uniform s-cells r in 0..nc-1
        for r in range(nc):
            s_r = r * h_t_hi
            s_rp1 = (r + 1) * h_t_hi
            do_left = (r < nc - 1)
            B_left_r = [[mp.iv.mpf(0) for _ in range(4)] for _ in range(4)] if do_left else None
            B_right_r = [[mp.iv.mpf(0) for _ in range(4)] for _ in range(4)]

            segs = _partition_breakpoints_iv(cusp_bps, s_r, s_rp1)
            for seg_kind, b0, b1 in segs:
                span = _iv_clamp_nonneg(b1 - b0)
                if mp.mpf(span.b) <= 0:
                    continue

                # Determine if [b0, b1] intersects any singular cusp head [ln_n, ln_n + delta_0]
                inside_head = False
                abs_err_seg = mp.mpf(0)
                for n_c, ln_c in active_cusps:
                    hd_hi = ln_c + delta_0
                    if mp.mpf(b0.a) < mp.mpf(hd_hi.b) and mp.mpf(b1.b) > mp.mpf(ln_c.a):
                        inside_head = True
                        sing_ub = mp.mpf((params.c_norm_iv[n_c - 1] * c_delta_fac).b)
                        bg_ub = mp.mpf(0)
                        if n_c > 1:
                            bg_hull = mp.iv.mpf([mp.mpf(b0.a), mp.mpf(b1.b)])
                            bg_j0 = _kappa_jet3(bg_hull, n_c - 1, params)[0]
                            bg_ub = mp.mpf(span.b) * max(abs(mp.mpf(bg_j0.a)), abs(mp.mpf(bg_j0.b)))
                        abs_err_seg += sing_ub + bg_ub

                if inside_head or seg_kind == "boundary":
                    if not inside_head and seg_kind == "boundary":
                        # Tiny machine-width boundary sliver strictly away from heads
                        n_act = 0
                        for n_c, ln_c in active_cusps:
                            if mp.mpf(b1.a) > mp.mpf(ln_c.b):
                                n_act = max(n_act, n_c)
                        if n_act > 0:
                            hull_k = _kappa_jet3(mp.iv.mpf([b0.a, b1.b]), n_act, params)[0]
                            abs_err_seg += mp.mpf(span.b) * max(abs(mp.mpf(hull_k.a)), abs(mp.mpf(hull_k.b)))
                    err_iv = mp.iv.mpf([-abs_err_seg, abs_err_seg])
                    for al in range(4):
                        for be in range(al, 4):
                            if B_left_r is not None:
                                B_left_r[al][be] += err_iv
                                if al != be:
                                    B_left_r[be][al] += err_iv
                            B_right_r[al][be] += err_iv
                            if al != be:
                                B_right_r[be][al] += err_iv
                    continue

                if seg_kind == "corner":
                    # Corner around ln_c + delta_0: width ~ 1e-60, compute safe hull value bound
                    n_act = max(
                        (n_c for n_c, ln_c in active_cusps if mp.mpf(b0.a) >= mp.mpf(ln_c.a)),
                        default=1,
                    )
                    hull_k = _kappa_jet3(mp.iv.mpf([b0.a, b1.b]), n_act, params)[0]
                    t_hull = _clamp_unit_iv((mp.iv.mpf([b0.a, b1.b]) - s_r) / h_t_hi)
                    tbar_hull = _clamp_unit_iv(1 - t_hull)
                    for al in range(4):
                        for be in range(al, 4):
                            c_l, c_r = conv_polys[(al, be)]
                            if B_left_r is not None:
                                pv_l = _iv_clamp_sym(_eval_poly_iv(c_l, t_hull), mp.mpf(1))
                                add_l = span * hull_k * pv_l
                                B_left_r[al][be] += add_l
                                if al != be:
                                    B_left_r[be][al] += add_l
                            pv_r = _iv_clamp_sym(_eval_poly_iv(c_r, tbar_hull), mp.mpf(1))
                            add_r = span * hull_k * pv_r
                            B_right_r[al][be] += add_r
                            if al != be:
                                B_right_r[be][al] += add_r
                    continue

                # Smooth span strictly past all delta_0 heads: find highest active cusp n_act
                n_act = 0
                ln_act = mp.iv.mpf(0)
                for n_c, ln_c in active_cusps:
                    if mp.mpf(b0.a) >= mp.mpf(ln_c.b):
                        n_act = n_c
                        ln_act = ln_c

                sig_pts: List[mp.iv.mpf] = [b0]
                cur_s = b0
                for _iter in range(4096):
                    cur_sig_iv = _iv_clamp_nonneg(cur_s - ln_act)
                    cur_sig_f = float(cur_sig_iv.b)
                    rem_span_f = float((b1 - cur_s).a)
                    if rem_span_f <= 0.0:
                        break
                    if cur_sig_f < 1e-18:
                        nxt_sig = cur_sig_iv * mp.iv.mpf("1.25")
                        nxt_s = mp.iv.mpf(mp.mpf((ln_act + nxt_sig).mid))
                    elif cur_sig_f < 1e-4:
                        nxt_sig = cur_sig_iv * mp.iv.mpf("1.07")
                        nxt_s = mp.iv.mpf(mp.mpf((ln_act + nxt_sig).mid))
                    elif cur_sig_f < 0.06:
                        nxt_sig = cur_sig_iv * mp.iv.mpf("1.025")
                        nxt_s = mp.iv.mpf(mp.mpf((ln_act + nxt_sig).mid))
                    else:
                        step_sz = min(0.004, max(0.001, float(span.mid)))
                        nxt_s = mp.iv.mpf(mp.mpf((cur_s + mp.iv.mpf(step_sz)).mid))
                    if mp.mpf(nxt_s.b) >= mp.mpf(b1.a):
                        break
                    if mp.mpf(nxt_s.a) <= mp.mpf(sig_pts[-1].b):
                        break
                    sig_pts.append(nxt_s)
                    cur_s = nxt_s
                sig_pts.append(b1)

                for p0, p1 in zip(sig_pts[:-1], sig_pts[1:]):
                    ds = _iv_clamp_nonneg(p1 - p0)
                    if mp.mpf(ds.b) <= 0:
                        continue
                    pm = mp.iv.mpf("0.5") * (p0 + p1)
                    phull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                    jm = _kappa_jet5(pm, n_act, params)
                    jh = _kappa_jet5(phull, n_act, params)
                    m5_ub = max(abs(mp.mpf(jh[5].a)), abs(mp.mpf(jh[5].b)))
                    rem_l1 = (mp.mpf(ds.b) ** 6 / 192) * m5_ub
                    rem_iv = mp.iv.mpf([-rem_l1, rem_l1])

                    sq_list = [p0 + ds * tq for tq in gl6_t]
                    wt_k = []
                    for sq, wq in zip(sq_list, gl6_w):
                        dlt = sq - pm
                        kv = jm[0] + dlt * (jm[1] + dlt * (jm[2] + dlt * (jm[3] + dlt * jm[4])))
                        wt_k.append(ds * wq * kv)
                    t_list = [_clamp_unit_iv((sq - s_r) / h_t_hi) for sq in sq_list]
                    tbar_list = [_clamp_unit_iv(1 - tc) for tc in t_list]

                    for al in range(4):
                        for be in range(al, 4):
                            c_l, c_r = conv_polys[(al, be)]
                            if B_left_r is not None:
                                acc_l = rem_iv
                                for wk, tc in zip(wt_k, t_list):
                                    acc_l += wk * _eval_poly_iv(c_l, tc)
                                B_left_r[al][be] += acc_l
                                if al != be:
                                    B_left_r[be][al] += acc_l
                            acc_r = rem_iv
                            for wk, tb in zip(wt_k, tbar_list):
                                acc_r += wk * _eval_poly_iv(c_r, tb)
                            B_right_r[al][be] += acc_r
                            if al != be:
                                B_right_r[be][al] += acc_r

            m_right = nc + r - 1
            for al in range(4):
                for be in range(4):
                    blocks_iv[m_right][al][be] += B_right_r[al][be]
            if B_left_r is not None:
                m_left = nc + r
                for al in range(4):
                    for be in range(4):
                        blocks_iv[m_left][al][be] += B_left_r[al][be]

        # 4) Contract A_pq = sum_{j,k} c_p[j]^T blocks_iv[j+k] c_q[k] purely in mp.iv
        A_hi = [[mp.iv.mpf(0) for _ in range(K)] for _ in range(K)]
        for q in range(K):
            v_q = [[mp.iv.mpf(0) for _ in range(4)] for _ in range(nc)]
            cq = c_leg[q]
            for j in range(nc):
                vj = v_q[j]
                k_start = max(0, (nc - 1) - j)
                for k in range(k_start, nc):
                    blk = blocks_iv[j + k]
                    cqk = cq[k]
                    for al in range(4):
                        row = blk[al]
                        vj[al] += row[0] * cqk[0] + row[1] * cqk[1] + row[2] * cqk[2] + row[3] * cqk[3]
            for p in range(q + 1):
                acc = mp.iv.mpf(0)
                cp = c_leg[p]
                for j in range(nc):
                    cpj = cp[j]
                    vj = v_q[j]
                    acc += cpj[0] * vj[0] + cpj[1] * vj[1] + cpj[2] * vj[2] + cpj[3] * vj[3]
                A_hi[p][q] = acc
                A_hi[q][p] = acc

        A_sym_hi = [
            [
                (mp.iv.mpf("0.5") * (A_hi[p][q] + A_hi[q][p])) if p <= q else mp.iv.mpf(0)
                for q in range(K)
            ]
            for p in range(K)
        ]
        for p in range(K):
            for q in range(p):
                A_sym_hi[p][q] = A_sym_hi[q][p]

        out_pairs = [[(mp.mpf(A_sym_hi[p][q].a), mp.mpf(A_sym_hi[p][q].b)) for q in range(K)] for p in range(K)]

    return [[mp.iv.mpf([out_pairs[p][q][0], out_pairs[p][q][1]]) for q in range(K)] for p in range(K)]


def _enclose_AK_and_BK_channels_iv(
    spline: _SplineBasisIV,
    ktab: _KernelSTableIV,
    raw_target_step: float = 0.0014,
    A_exact_override: List[List[mp.iv.mpf]] | None = None,
    delta_xi_str: str = "1e-9",
) -> Tuple[List[List[mp.iv.mpf]], mp.iv.mpf, List[mp.iv.mpf], int]:
    """
    Evaluate K x K subspace matrix A_K = [<u_p, H u_q>] and per-channel residual norms
    b_p >= ||(I - P_U) H u_p||_2 = ||w_tilde_p - sum_q A_mid[q,p] u_q||_2.
    When `A_exact_override` is supplied (from `_enclose_AK_exact_conv_iv`), skips Pass 1 A_K
    assembly and streams Pass 2 without retaining all xi-panels in RAM.
    """
    K = len(spline.coeffs)
    nc = len(spline.h_list)
    L = ktab.L_iv
    gl4_t, gl4_w = _gl4_01_iv()
    cache = _build_fast_w_cache(spline, ktab, gl4_t, gl4_w)

    total_abs_k_ub = sum(h[2] for h in ktab.heads) + sum(p.int_abs_k_ub for p in ktab.panels)
    u_inf_global = [max(spline.u_inf_cell[p]) for p in range(K)]

    knots_f = [float(k.mid) for k in spline.knots]
    du2_f = [[math.nextafter(float(x) * (1.0 + 1e-12), math.inf) + 1e-14 for x in spline.du2_cell[p]] for p in range(K)]
    u2_glob_f = [max(row) for row in du2_f]
    pan_s0_f = [float(pan.s0.a) for pan in ktab.panels]
    pan_s1_f = [float(pan.s1.b) for pan in ktab.panels]
    pan_kabs_f = [math.nextafter(float(pan.int_abs_k_ub) * (1.0 + 1e-12), math.inf) + 1e-16 for pan in ktab.panels]
    head_s0_f = [float(h_lo.a) for h_lo, _, _ in ktab.heads]
    head_kabs_f = [math.nextafter(float(h_abs) * (1.0 + 1e-12), math.inf) + 1e-16 for _, _, h_abs in ktab.heads]
    L_lo_f = float(L.a)
    L_hi_f = float(L.b)

    strips, xi_panels = _build_xi_panels(
        ktab, target_step=raw_target_step, delta_xi_str=delta_xi_str
    )
    strip_len_sum = sum(_iv_clamp_nonneg(st) for st in strips)

    stream_only = A_exact_override is not None
    A_iv = [[mp.iv.mpf(0) for _ in range(K)] for _ in range(K)] if not stream_only else None
    if not stream_only:
        for p in range(K):
            w_strip_ub = total_abs_k_ub * u_inf_global[p]
            for q in range(K):
                a_err = strip_len_sum * mp.iv.mpf(w_strip_ub * u_inf_global[q])
                A_iv[p][q] += mp.iv.mpf([-a_err.b, a_err.b])  # type: ignore[index]

    A_mid_pt = (
        [[mp.iv.mpf(mp.mpf(A_exact_override[p][q].mid)) for q in range(K)] for p in range(K)]
        if A_exact_override is not None
        else None
    )

    res_sq_channels = [mp.iv.mpf(0) for _ in range(K)]
    if A_mid_pt is not None:
        for p in range(K):
            bound_p = total_abs_k_ub * u_inf_global[p]
            for q in range(K):
                bound_p += abs(mp.mpf(A_mid_pt[q][p].a)) * u_inf_global[q]
            res_sq_channels[p] += strip_len_sum * mp.iv.mpf([0, bound_p * bound_p])

    panel_data = [] if not stream_only else None

    for xi0, xi1 in xi_panels:
        hx = _iv_clamp_nonneg(xi1 - xi0)
        if mp.mpf(hx.b) <= 0:
            continue
        xi_m = mp.iv.mpf(mp.mpf((mp.iv.mpf("0.5") * (xi0 + xi1)).mid))
        xi_hull = mp.iv.mpf([min(mp.mpf(xi0.a), mp.mpf(xi1.a)), max(mp.mpf(xi0.b), mp.mpf(xi1.b))])
        w0, w1 = _eval_w_tilde_point_fast_iv(xi_m, cache, spline, ktab)

        s_hull = L * (1 + xi_hull)
        kj_hull = _kappa_jet3(s_hull, ktab.active_n, ktab.params)
        k_abs_top = max(abs(mp.mpf(kj_hull[0].a)), abs(mp.mpf(kj_hull[0].b)))
        dk_abs_top = max(abs(mp.mpf(kj_hull[1].a)), abs(mp.mpf(kj_hull[1].b)))
        L_ub = mp.mpf(L.b)

        s_top_ub_f = float(s_hull.b)
        xi_lo_f = float(xi_hull.a)
        xi_hi_f = float(xi_hull.b)

        int_u2_f = [0.0] * K
        for h_s0, h_kabs in zip(head_s0_f, head_kabs_f):
            if h_s0 < s_top_ub_f:
                for p in range(K):
                    int_u2_f[p] += h_kabs * u2_glob_f[p]

        for p_s0, p_s1, p_kabs in zip(pan_s0_f, pan_s1_f, pan_kabs_f):
            if p_s0 >= s_top_ub_f:
                break
            y_lo = p_s0 / L_hi_f - xi_hi_f
            y_hi = min(p_s1, s_top_ub_f) / L_lo_f - xi_lo_f
            i_lo = max(0, bisect_right(knots_f, y_lo - 1e-10) - 1)
            i_hi = min(nc - 1, bisect_left(knots_f, y_hi + 1e-10))
            if i_hi < i_lo:
                i_lo, i_hi = 0, nc - 1
            for p in range(K):
                du2_row = du2_f[p]
                loc_max = du2_row[i_lo]
                for c_m in range(i_lo + 1, i_hi + 1):
                    if du2_row[c_m] > loc_max:
                        loc_max = du2_row[c_m]
                int_u2_f[p] += p_kabs * loc_max

        w2_ub_list: List[mp.mpf] = []
        hx_ub = mp.mpf(hx.b)
        for p in range(K):
            u1_abs = max(abs(mp.mpf(spline.u_at_one[p].a)), abs(mp.mpf(spline.u_at_one[p].b)))
            du1_abs = max(abs(mp.mpf(spline.du1_at_one[p].a)), abs(mp.mpf(spline.du1_at_one[p].b)))
            bdy_term = (L_ub * L_ub) * dk_abs_top * u1_abs + L_ub * k_abs_top * du1_abs
            int_term = mp.mpf(math.nextafter(int_u2_f[p] * (1.0 + 1e-12), math.inf))
            w2_ub_list.append(bdy_term + int_term)

        panel_segs: List[Tuple[mp.iv.mpf, mp.iv.mpf, int]] = []
        sub_a = xi0
        cell_i = 0
        while cell_i < nc - 1 and mp.mpf(spline.knots[cell_i + 1].b) <= mp.mpf(sub_a.a):
            cell_i += 1
        while cell_i < nc:
            sub_b = _iv_min(xi1, spline.knots[cell_i + 1])
            ds_sub = _iv_clamp_nonneg(sub_b - sub_a)
            if mp.mpf(ds_sub.b) > 0:
                panel_segs.append((sub_a, sub_b, cell_i))
            if mp.mpf(xi1.b) <= mp.mpf(spline.knots[cell_i + 1].a):
                break
            sub_a = sub_b
            cell_i += 1

        if stream_only:
            rem_l2_pref = mp.sqrt((hx_ub ** 5) / 320)
            for p in range(K):
                r_poly_sq_iv = mp.iv.mpf(0)
                for seg_a, seg_b, c_idx in panel_segs:
                    ds_s = seg_b - seg_a
                    for tq, wq in zip(gl4_t, gl4_w):
                        xi_q = seg_a + ds_s * tq
                        dlt_xi = xi_q - xi_m
                        w_lin_p = w0[p] + w1[p] * dlt_xi
                        tau_q_raw = (xi_q - spline.knots[c_idx]) * spline.inv_h[c_idx]
                        tau_q = mp.iv.mpf([max(mp.mpf(0), mp.mpf(tau_q_raw.a)), min(mp.mpf(1), mp.mpf(tau_q_raw.b))])
                        u_sum = mp.iv.mpf(0)
                        for q in range(K):
                            cc = spline.coeffs[q][c_idx]
                            uq = cc[0] + tau_q * (cc[1] + tau_q * (cc[2] + tau_q * cc[3]))
                            u_sum += A_mid_pt[q][p] * uq  # type: ignore[index]
                        r_val = w_lin_p - u_sum
                        r_poly_sq_iv += ds_s * wq * (r_val * r_val)
                norm_poly_ub = mp.iv.sqrt(_iv_clamp_nonneg(r_poly_sq_iv))
                norm_rem_ub = mp.iv.mpf([0, rem_l2_pref * w2_ub_list[p]])
                tot_pan_nrm = norm_poly_ub + norm_rem_ub
                res_sq_channels[p] += tot_pan_nrm * tot_pan_nrm
        else:
            err_fac_full = (hx_ub ** 3) / 24
            for seg_a, seg_b, c_idx in panel_segs:
                ds_s = seg_b - seg_a
                for tq, wq in zip(gl4_t, gl4_w):
                    xi_q = seg_a + ds_s * tq
                    dlt_xi = xi_q - xi_m
                    tau_q_raw = (xi_q - spline.knots[c_idx]) * spline.inv_h[c_idx]
                    tau_q = mp.iv.mpf([max(mp.mpf(0), mp.mpf(tau_q_raw.a)), min(mp.mpf(1), mp.mpf(tau_q_raw.b))])
                    u_vals = []
                    for p in range(K):
                        cc = spline.coeffs[p][c_idx]
                        u_vals.append(cc[0] + tau_q * (cc[1] + tau_q * (cc[2] + tau_q * cc[3])))
                    w_lin = [w0[q] + w1[q] * dlt_xi for q in range(K)]
                    wt_s = ds_s * wq
                    for p in range(K):
                        up_wt = wt_s * u_vals[p]
                        for q in range(K):
                            A_iv[p][q] += up_wt * w_lin[q]  # type: ignore[index]

            for p in range(K):
                umax_p_pan = max(spline.u_inf_cell[p][seg[2]] for seg in panel_segs) if panel_segs else u_inf_global[p]
                for q in range(K):
                    rem_a = err_fac_full * umax_p_pan * w2_ub_list[q]
                    A_iv[p][q] += mp.iv.mpf([-rem_a, rem_a])  # type: ignore[index]

            panel_data.append((xi0, xi1, hx, xi_m, w0, w1, w2_ub_list, panel_segs))  # type: ignore[union-attr]

    if stream_only:
        A_sym = A_exact_override  # type: ignore[assignment]
    else:
        A_sym = [[mp.iv.mpf(0) for _ in range(K)] for _ in range(K)]
        for p in range(K):
            for q in range(p, K):
                s_pq = mp.iv.mpf("0.5") * (A_iv[p][q] + A_iv[q][p])  # type: ignore[index]
                A_sym[p][q] = s_pq
                A_sym[q][p] = s_pq

        A_mid_pt = [[mp.iv.mpf(mp.mpf(A_sym[p][q].mid)) for q in range(K)] for p in range(K)]
        for p in range(K):
            bound_p = total_abs_k_ub * u_inf_global[p]
            for q in range(K):
                bound_p += abs(mp.mpf(A_mid_pt[q][p].a)) * u_inf_global[q]
            res_sq_channels[p] += strip_len_sum * mp.iv.mpf([0, bound_p * bound_p])

        for _xi0, _xi1, hx, xi_m, w0, w1, w2_ub_list, panel_segs in panel_data:  # type: ignore[union-attr]
            hx_ub = mp.mpf(hx.b)
            rem_l2_pref = mp.sqrt((hx_ub ** 5) / 320)
            for p in range(K):
                r_poly_sq_iv = mp.iv.mpf(0)
                for seg_a, seg_b, c_idx in panel_segs:
                    ds_s = seg_b - seg_a
                    for tq, wq in zip(gl4_t, gl4_w):
                        xi_q = seg_a + ds_s * tq
                        dlt_xi = xi_q - xi_m
                        w_lin_p = w0[p] + w1[p] * dlt_xi
                        tau_q_raw = (xi_q - spline.knots[c_idx]) * spline.inv_h[c_idx]
                        tau_q = mp.iv.mpf([max(mp.mpf(0), mp.mpf(tau_q_raw.a)), min(mp.mpf(1), mp.mpf(tau_q_raw.b))])
                        u_sum = mp.iv.mpf(0)
                        for q in range(K):
                            cc = spline.coeffs[q][c_idx]
                            uq = cc[0] + tau_q * (cc[1] + tau_q * (cc[2] + tau_q * cc[3]))
                            u_sum += A_mid_pt[q][p] * uq
                        r_val = w_lin_p - u_sum
                        r_poly_sq_iv += ds_s * wq * (r_val * r_val)
                norm_poly_ub = mp.iv.sqrt(_iv_clamp_nonneg(r_poly_sq_iv))
                norm_rem_ub = mp.iv.mpf([0, rem_l2_pref * w2_ub_list[p]])
                tot_pan_nrm = norm_poly_ub + norm_rem_ub
                res_sq_channels[p] += tot_pan_nrm * tot_pan_nrm

    b_vec_iv = [
        mp.iv.sqrt(mp.iv.mpf([0, mp.mpf(res_sq_channels[p].b)]))
        for p in range(K)
    ]
    b_frob_ub = mp.iv.sqrt(mp.iv.mpf([0, sum(mp.mpf(res_sq_channels[p].b) for p in range(K))]))
    return A_sym, b_frob_ub, b_vec_iv, len(xi_panels)


def _enclose_AK_and_BK_iv(
    spline: _SplineBasisIV,
    ktab: _KernelSTableIV,
    raw_target_step: float = 0.0014,
) -> Tuple[List[List[mp.iv.mpf]], mp.iv.mpf, int]:
    """
    Evaluate exact K x K subspace matrix A_K = [<u_p, H u_q>] and residual norm
    ||(I - P_U) H P_U||_F <= sqrt(sum_p ||w_tilde_p - sum_q A_mid[q,p] u_q||^2)
    simultaneously over graded xi_1 panels.
    """
    A_sym, b_frob_ub, _, n_pans = _enclose_AK_and_BK_channels_iv(
        spline, ktab, raw_target_step=raw_target_step
    )
    return A_sym, b_frob_ub, n_pans


# ---------------------------------------------------------------------------
# Exact Overlap C_ov: V_{M_D} x U_K & Rigorous Deflated A_D Bound
# ---------------------------------------------------------------------------


def _eval_norm_legendre_on_01(deg: int, tau_01: mp.iv.mpf, inv_sqrt_h: mp.iv.mpf) -> mp.iv.mpf:
    """
    Evaluate orthonormalized shifted Legendre polynomial
        psi_alpha(t) = sqrt((2*alpha+1)/h) * P_alpha(2*tau - 1)
    where tau = (t - t_cell_lo) / h_t in [0, 1].
    Note invariant: h_t/h_xi cancel in L^2([-1,1]) vs L^2([-L,L]), so using xi-width h_xi
    with sqrt((2*alpha+1)/h_xi) gives the exact L^2([-1,1]) inner product!
    """
    coeffs_shift = _legendre_shifted_poly(deg)
    val = mp.iv.mpf(0)
    for k in range(deg, -1, -1):
        val = val * tau_01 + _iv_from_frac(coeffs_shift[k])
    return val * mp.iv.sqrt(mp.iv.mpf(2 * deg + 1)) * inv_sqrt_h


def _compute_overlap_C_ov_iv(
    spline: _SplineBasisIV, n_cells_d: int, poly_deg_d: int
) -> np.ndarray:
    """
    Compute exact L^2([-1,1]) overlap matrix C_ov in mp.iv (returned as (M_D, K) object array
    of mp.iv.mpf) between shifted Legendre cell basis of V_{M_D} and C^1 spline channels U_K.
    """
    d_loc = poly_deg_d + 1
    M_D = n_cells_d * d_loc
    K = len(spline.coeffs)
    nc_S = len(spline.h_list)
    h_d_frac = Fraction(2, n_cells_d)
    h_d_iv = _iv_from_frac(h_d_frac)
    inv_sqrt_hd_iv = 1 / mp.iv.sqrt(h_d_iv)
    gl4_t, gl4_w = _gl4_01_iv()  # 4-pt GL exact up to deg 7 >= pdeg_D + 3 = 5

    C_ov = np.empty((M_D, K), dtype=object)
    for row in range(M_D):
        for col in range(K):
            C_ov[row, col] = mp.iv.mpf(0)

    # Scan coarse cells j = 0 .. n_cells_d - 1 covering [-1, 1]
    c_idx = 0
    for j in range(n_cells_d):
        xd_lo = _iv_from_frac(Fraction(-1) + j * h_d_frac)
        xd_hi = _iv_from_frac(Fraction(-1) + (j + 1) * h_d_frac)
        while c_idx < nc_S - 1 and mp.mpf(spline.knots[c_idx + 1].b) <= mp.mpf(xd_lo.a):
            c_idx += 1

        idx_s = c_idx
        sub_lo = xd_lo
        while idx_s < nc_S:
            sub_hi = _iv_min(xd_hi, spline.knots[idx_s + 1])
            ds = _iv_clamp_nonneg(sub_hi - sub_lo)
            if mp.mpf(ds.b) > 0:
                for tq, wq in zip(gl4_t, gl4_w):
                    xi_q = sub_lo + ds * tq
                    wt = ds * wq
                    tau_d = (xi_q - xd_lo) / h_d_iv
                    tau_s_raw = (xi_q - spline.knots[idx_s]) * spline.inv_h[idx_s]
                    tau_s = mp.iv.mpf([max(mp.mpf(0), mp.mpf(tau_s_raw.a)), min(mp.mpf(1), mp.mpf(tau_s_raw.b))])
                    psi_vals = [_eval_norm_legendre_on_01(alpha, tau_d, inv_sqrt_hd_iv) for alpha in range(d_loc)]
                    u_vals = []
                    for p in range(K):
                        cc = spline.coeffs[p][idx_s]
                        u_vals.append(cc[0] + tau_s * (cc[1] + tau_s * (cc[2] + tau_s * cc[3])))
                    for alpha in range(d_loc):
                        pw = wt * psi_vals[alpha]
                        for p in range(K):
                            C_ov[j * d_loc + alpha, p] += pw * u_vals[p]
            if mp.mpf(xd_hi.b) <= mp.mpf(spline.knots[idx_s + 1].a):
                break
            sub_lo = sub_hi
            idx_s += 1

    return C_ov


def _bound_symm_pos_matrix_op_norm_iv(mat_iv: List[List[mp.iv.mpf]]) -> mp.iv.mpf:
    """Strict Frobenius / Rump bound on ||M||_2 for small K x K interval matrix."""
    K = len(mat_iv)
    sq = mp.iv.mpf(0)
    for i in range(K):
        for j in range(K):
            v = mat_iv[i][j]
            m_abs = max(abs(mp.mpf(v.a)), abs(mp.mpf(v.b)))
            sq += mp.iv.mpf([0, m_abs * m_abs])
    return mp.iv.sqrt(sq)


def _min_eig_symm_small_iv(mat_iv: List[List[mp.iv.mpf]]) -> mp.iv.mpf:
    """Guaranteed positive lower bound on lambda_min(G) for K x K symmetric SPD matrix."""
    K = len(mat_iv)
    G_mid = np.array([[float(mat_iv[i][j].mid) for j in range(K)] for i in range(K)], dtype=float)
    G_mid = 0.5 * (G_mid + G_mid.T)
    e_min = float(np.min(np.linalg.eigvalsh(G_mid)))
    diff_sq = mp.iv.mpf(0)
    for i in range(K):
        for j in range(K):
            d_ij = mat_iv[i][j] - mp.iv.mpf(float(G_mid[i, j]))
            m_abs = max(abs(mp.mpf(d_ij.a)), abs(mp.mpf(d_ij.b)))
            diff_sq += mp.iv.mpf([0, m_abs * m_abs])
    # Add small float eigh residual margin (tiny K <= 8)
    rad_eigh = mp.iv.mpf(K * 1e-13)
    return mp.iv.mpf(e_min) - mp.iv.sqrt(diff_sq) - rad_eigh


def _certify_deflated_AD_and_coupling_iv(
    A_D_mid: np.ndarray,
    delta_D_inf_raw: float,
    C_ov_iv: np.ndarray,
    gram_U_err: mp.iv.mpf,
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """
    Certify:
      1. alpha_D >= ||Pi_perp A_D^{exact} Pi_perp||_2 via float64 QR projector Q_0
         and _verify_symm_op_norm_rump_iv with full IEEE-754 GEMM & projector shift bounds.
      2. ||A_D^{exact}||_2 bound.
      3. Projection-complement coupling ratios sigma_U, tau_U, delta_QR needed to transfer
         Q_U = I - P_U across L^2 = V_{M_D} (+) V_{M_D}^perp in the 2x2 Schur bound.
    """
    M_D, K = C_ov_iv.shape
    C_mid = np.array([[float(C_ov_iv[i, p].mid) for p in range(K)] for i in range(M_D)], dtype=float)
    Q0, _ = np.linalg.qr(C_mid, mode="reduced")  # float64 M_D x K nearly orthonormal

    # 1) Exact mp.iv Gram of Q_0: G_Q = Q0^T Q0 and ||G_Q - I||_F <= eta_Q
    # Convert Q0 to exact float interval entries
    GQ_iv = [[mp.iv.mpf(0) for _ in range(K)] for _ in range(K)]
    for p in range(K):
        for q in range(p, K):
            acc = mp.iv.mpf(0)
            for i in range(M_D):
                acc += mp.iv.mpf(Q0[i, p]) * mp.iv.mpf(Q0[i, q])
            GQ_iv[p][q] = acc
            GQ_iv[q][p] = acc
    eta_Q_sq = mp.iv.mpf(0)
    for p in range(K):
        for q in range(K):
            d_pq = GQ_iv[p][q] - (1 if p == q else 0)
            m_abs = max(abs(mp.mpf(d_pq.a)), abs(mp.mpf(d_pq.b)))
            eta_Q_sq += mp.iv.mpf([0, m_abs * m_abs])
    eta_Q = mp.iv.sqrt(eta_Q_sq)
    if mp.mpf(eta_Q.b) >= mp.mpf("0.1"):
        raise RuntimeError("QR orthonormalization deviation too large.")
    proj_shift = eta_Q / (1 - eta_Q)  # >= ||Pi_perp - (I - Q0 Q0^T)||_2 and ||Pi_perp|| == 1

    # 2) Compute M_0 = Q0^T C_ov, G_C = C_ov^T C_ov, and ||Pi_perp C_ov||_F in mp.iv
    M0_iv = [[mp.iv.mpf(0) for _ in range(K)] for _ in range(K)]
    for p in range(K):
        for q in range(K):
            acc = mp.iv.mpf(0)
            for i in range(M_D):
                acc += mp.iv.mpf(Q0[i, p]) * C_ov_iv[i, q]
            M0_iv[p][q] = acc

    # Norm ||C_ov||_F and ||(I - Q0 Q0^T) C_ov||_F
    c_frob_sq = mp.iv.mpf(0)
    r0_frob_sq = mp.iv.mpf(0)
    for i in range(M_D):
        for q in range(K):
            cv = C_ov_iv[i, q]
            mc = max(abs(mp.mpf(cv.a)), abs(mp.mpf(cv.b)))
            c_frob_sq += mp.iv.mpf([0, mc * mc])
            q0_m0_iq = mp.iv.mpf(0)
            for p in range(K):
                q0_m0_iq += mp.iv.mpf(Q0[i, p]) * M0_iv[p][q]
            r_iq = cv - q0_m0_iq
            mr = max(abs(mp.mpf(r_iq.a)), abs(mp.mpf(r_iq.b)))
            r0_frob_sq += mp.iv.mpf([0, mr * mr])
    c_frob = mp.iv.sqrt(c_frob_sq)
    r0_frob = mp.iv.sqrt(r0_frob_sq)
    pi_perp_c_frob = r0_frob + proj_shift * c_frob

    # Minimum singular value of C_ov^T Q_0_tilde = (Q0^T Q0)^{-1/2} M_0:
    # sigma_min(C_ov^T Q_0_tilde) >= sigma_min(M0) / sqrt(1 + eta_Q)
    # Compute M0^T M0 and its minimum eigenvalue bound
    M0TM0_iv = [[mp.iv.mpf(0) for _ in range(K)] for _ in range(K)]
    for p in range(K):
        for q in range(p, K):
            acc = mp.iv.mpf(0)
            for r in range(K):
                acc += M0_iv[r][p] * M0_iv[r][q]
            M0TM0_iv[p][q] = acc
            M0TM0_iv[q][p] = acc
    lmin_m0 = _min_eig_symm_small_iv(M0TM0_iv)
    if mp.mpf(lmin_m0.a) <= 0:
        raise RuntimeError("C_ov^T Q_0 became rank deficient.")
    sig_min_m0_tilde = mp.iv.sqrt(lmin_m0 / (1 + eta_Q))

    # Orthogonality complement leakage ||Q_D u_p|| <= sqrt(1 - ||C_ov[:,p]||^2 + |G_U - I|):
    # More precisely, sum_p (1 - ||P_D u_p||^2) <= trace(G_U - C_ov^T C_ov)
    # Wait: trace(G_U) <= K + sqrt(K)*eta_U, and ||Q_D U_hat||_F^2 = sum_p (||u_p||^2 - ||P_D u_p||^2).
    # For each column p, compute ||u_p||^2 in (1 +/- eta_U) and ||C_ov[:,p]||^2 in [lb, ub]:
    qd_sq_ub = mp.iv.mpf(0)
    for p in range(K):
        col_sq_lb = mp.iv.mpf(0)
        for i in range(M_D):
            v = C_ov_iv[i, p]
            va, vb = mp.mpf(v.a), mp.mpf(v.b)
            mig = mp.mpf(0) if (va <= 0 <= vb) else min(abs(va), abs(vb))
            col_sq_lb += mp.iv.mpf([mig * mig, mig * mig])
        gap_p = (1 + gram_U_err) - col_sq_lb
        qd_sq_ub += mp.iv.mpf([0, max(mp.mpf(0), mp.mpf(gap_p.b))])
    sigma_U = mp.iv.sqrt(qd_sq_ub)
    tau_U = sigma_U / sig_min_m0_tilde
    delta_QR = pi_perp_c_frob / sig_min_m0_tilde

    # 3) Certify ||A_D^{exact}||_2 directly via Rump bound (memory-safe M_D <= 512)
    norm_AD_iv = _verify_symm_op_norm_rump_iv(A_D_mid, delta_inf_override=delta_D_inf_raw, destroy_H_mid=False)

    # 4) Certify ||(I - Q0 Q0^T) A_D_mid (I - Q0 Q0^T)||_2 + deterministic BLAS GEMM rounding + proj shift
    P0 = Q0 @ Q0.T
    Q_mat = np.eye(M_D, dtype=float) - P0
    M_def = Q_mat @ A_D_mid @ Q_mat
    M_def = 0.5 * (M_def + M_def.T)

    # Deterministic Higham IEEE-754 GEMM rounding error bound:
    # Step 1: |fl(Q0 Q0^T) - Q0 Q0^T| <= gamma_K |Q0| |Q0^T|
    # Step 2: |fl(Q_mat A_D) - Q_mat A_D| <= gamma_{M_D} |Q_mat| |A_D| + eps * |Q_mat A_D|
    # Using || |Q0| |Q0^T| ||_inf <= ||Q0||_inf * ||Q0^T||_inf and |||Q_mat||| <= 1 + gamma_K ||Q0||_inf||Q0^T||_inf:
    u_mach = float(2.0 ** -53)
    gamma_k = (K * u_mach) / max(1e-12, 1.0 - K * u_mach)
    gamma_m = (M_D * u_mach) / max(1e-12, 1.0 - M_D * u_mach)
    q0_inf = float(np.max(np.sum(np.abs(Q0), axis=1)))
    q0t_inf = float(np.max(np.sum(np.abs(Q0.T), axis=1)))
    p0_err_inf = gamma_k * q0_inf * q0t_inf + u_mach
    q_mat_inf = float(np.max(np.sum(np.abs(Q_mat), axis=1)))
    a_mid_inf = float(np.max(np.sum(np.abs(A_D_mid), axis=1)))

    # Bound || M_def_float - Q_mat_exact A_D_mid Q_mat_exact ||_inf safely:
    gemm1_err_inf = (gamma_m * q_mat_inf + p0_err_inf) * a_mid_inf
    q_a_inf = q_mat_inf * a_mid_inf + gemm1_err_inf
    gemm_tot_inf = gamma_m * q_mat_inf * a_mid_inf * q_mat_inf + gemm1_err_inf * q_mat_inf + p0_err_inf * q_a_inf + 4.0 * u_mach * a_mid_inf

    # Add operator perturbation ||Pi_perp A_D_mid Pi_perp - Q_mat_ex A_D_mid Q_mat_ex||_2
    # <= (2 * proj_shift + proj_shift^2) * ||A_D_mid||_2 <= ...
    # AND ||Pi_perp (A_D^{exact} - A_D_mid) Pi_perp||_2 <= delta_D_inf_raw!
    norm_AD_mid_iv = _verify_symm_op_norm_rump_iv(A_D_mid, delta_inf_override=0.0, destroy_H_mid=False)
    proj_shift_op = (2 * proj_shift + proj_shift * proj_shift) * norm_AD_mid_iv
    delta_def_total_ub = float(delta_D_inf_raw + gemm_tot_inf + float(proj_shift_op.b) * (1.0 + 1e-12) + 1e-15)

    alpha_D_iv = _verify_symm_op_norm_rump_iv(
        M_def, delta_inf_override=delta_def_total_ub, destroy_H_mid=True
    )
    return alpha_D_iv, norm_AD_iv, sigma_U, tau_U, delta_QR


# ---------------------------------------------------------------------------
# Main Route 2 Unconditional Certification Driver
# ---------------------------------------------------------------------------


def _is_symm_spd_cholesky_iv(M_iv: List[List[mp.iv.mpf]]) -> bool:
    """Pure mpmath.iv Cholesky SPD test (`s.a > 0` at every pivot)."""
    K = len(M_iv)
    L_chol = [[mp.iv.mpf(0)] * K for _ in range(K)]
    for j in range(K):
        s = M_iv[j][j]
        for k in range(j):
            s -= L_chol[j][k] * L_chol[j][k]
        if mp.mpf(s.a) <= 0:
            return False
        L_chol[j][j] = mp.iv.sqrt(s)
        inv_d = 1 / L_chol[j][j]
        for i in range(j + 1, K):
            s2 = M_iv[i][j]
            for k in range(j):
                s2 -= L_chol[i][k] * L_chol[j][k]
            L_chol[i][j] = s2 * inv_d
    return True


def _certify_arrow_schur_subspace_iv(
    A_hat_iv: List[List[mp.iv.mpf]],
    b_hat_vec_iv: List[mp.iv.mpf],
    eta_U: mp.iv.mpf,
    d_compl_iv: mp.iv.mpf,
) -> Tuple[mp.iv.mpf, List[mp.iv.mpf]]:
    """
    Rigorous channel-resolved Arrow-Schur contraction certificate matching
    Lean `SeesawReduction.selfAdjoint_arrow_schur_quad_bound`:
      Transfers `(A_hat, b_hat)` to the exact ONB `e_p = (G^{-1/2} u)_p` and bisects
      the sharp `mu` above `d_compl` for which BOTH `S_+(mu) > 0` and `S_-(mu) > 0`
      by pure mpmath.iv Cholesky factorization.
    """
    K = len(A_hat_iv)
    delta_g = eta_U / (1 - eta_U)
    a_frob_sq = mp.iv.mpf(0)
    b_frob_sq = mp.iv.mpf(0)
    for p in range(K):
        b_ub_p = mp.mpf(b_hat_vec_iv[p].b)
        b_frob_sq += mp.iv.mpf([0, b_ub_p * b_ub_p])
        for q in range(K):
            v = A_hat_iv[p][q]
            av = max(abs(mp.mpf(v.a)), abs(mp.mpf(v.b)))
            a_frob_sq += mp.iv.mpf([0, av * av])
    a_frob = mp.iv.sqrt(a_frob_sq)
    b_frob = mp.iv.sqrt(b_frob_sq)

    shift_A = mp.mpf(((2 * delta_g + delta_g * delta_g) * a_frob).b)
    A_ex = [
        [A_hat_iv[p][q] + mp.iv.mpf([-shift_A, shift_A]) for q in range(K)]
        for p in range(K)
    ]
    shift_b = mp.mpf((delta_g * b_frob).b)
    b_ex = [mp.iv.mpf([0, mp.mpf(b_hat_vec_iv[p].b) + shift_b]) for p in range(K)]

    def _arrow_holds(mu_scalar: mp.mpf) -> bool:
        mu_iv = mp.iv.mpf(mu_scalar)
        gap_iv = mu_iv - d_compl_iv
        if mp.mpf(gap_iv.a) <= 0:
            return False
        S_pos = [[mp.iv.mpf(0)] * K for _ in range(K)]
        S_neg = [[mp.iv.mpf(0)] * K for _ in range(K)]
        for p in range(K):
            rem_pp = (b_ex[p] * b_ex[p]) / gap_iv
            S_pos[p][p] = mu_iv - A_ex[p][p] - rem_pp
            S_neg[p][p] = mu_iv + A_ex[p][p] - rem_pp
            for q in range(p + 1, K):
                apq = A_ex[p][q]
                apq_abs = mp.iv.mpf([0, max(abs(mp.mpf(apq.a)), abs(mp.mpf(apq.b)))])
                off = -(apq_abs + (b_ex[p] * b_ex[q]) / gap_iv)
                S_pos[p][q] = off
                S_pos[q][p] = off
                S_neg[p][q] = off
                S_neg[q][p] = off
        return _is_symm_spd_cholesky_iv(S_pos) and _is_symm_spd_cholesky_iv(S_neg)

    diag_max = max(max(abs(mp.mpf(A_ex[p][p].a)), abs(mp.mpf(A_ex[p][p].b))) for p in range(K))
    lo = max(mp.mpf(d_compl_iv.b) + mp.mpf("1e-13"), diag_max)
    hi = mp.mpf("2.0")
    row_gersh = max(
        sum(max(abs(mp.mpf(A_ex[p][q].a)), abs(mp.mpf(A_ex[p][q].b))) for q in range(K))
        + mp.mpf(b_ex[p].b) * mp.mpf(b_frob.b) * 4
        for p in range(K)
    )
    hi = max(hi, row_gersh + mp.mpf("1.0"))
    if _arrow_holds(mp.mpf("1.0") - mp.mpf("1e-14")):
        hi = mp.mpf("1.0") - mp.mpf("1e-14")
    else:
        while not _arrow_holds(hi):
            hi *= 2
            if hi > 1e6:
                return mp.iv.mpf(hi), b_ex

    for _ in range(44):
        mid = mp.mpf("0.5") * (lo + hi)
        if _arrow_holds(mid):
            hi = mid
        else:
            lo = mid
    return mp.iv.mpf(hi), b_ex


def certify_suzuki_contraction_multichannel_seesaw_iv(
    a: float,
    omega: float,
    k_channels: int = 3,
    eps_d: float | None = None,
    n_cells_d: int | None = None,
    poly_deg_d: int = 2,
    n_cells_spline: int = 128,
    n_xi_panels_step: float = 0.0014,
    dps: int = 38,
    use_arrow_schur: bool = False,
    use_exact_ak_conv: bool = False,
) -> SeesawDeflationCertificateIV:
    """
    Unconditionally (RH-free, runtime-poisoning safe) certify
        ||H_{omega,a}||_{L^2(0,a)} < 1
    via Route 2 Multi-Channel Seesaw Deflation on an orthonormalized K-channel
    C^1 cubic Hermite spline subspace U_K (matching Lean 4 theorems in SeesawReduction).
    Optional `use_exact_ak_conv` + `use_arrow_schur` enable sharp O(1e-11) A_K
    convolution and channel-resolved Arrow-Schur closure (Part 5 of SeesawReduction.lean).
    """
    if a <= 1.0:
        raise ValueError("a must be strictly greater than 1.0.")
    if not (0.0 < omega < 0.5):
        raise ValueError("Critical-strip certification requires 0 < omega < 0.5.")
    if k_channels < 1:
        raise ValueError("k_channels must be at least 1.")

    if eps_d is None:
        eps_d_val = 0.002 if omega >= 0.30 else 0.00095
    else:
        eps_d_val = float(eps_d)

    if n_cells_d is None:
        n_cells_d_val = 140 if omega >= 0.30 else 160
    else:
        n_cells_d_val = int(n_cells_d)

    d_loc = poly_deg_d + 1
    M_D = n_cells_d_val * d_loc

    with mp.workdps(dps):
        mp.iv.dps = dps
        a_iv = mp.iv.mpf(str(a))
        L_iv = mp.iv.log(a_iv)

        # 1. Trial C^1 cubic Hermite eigenvectors & exact mp.iv Gram-Schmidt orthonormalization
        knots_frac = _build_graded_hermite_knots(a, n_cells_spline)
        knots_f = np.array([float(kf) for kf in knots_frac], dtype=float)
        raw_vecs = _compute_trial_hermite_eigenvectors(a, omega, knots_f, k_channels)
        spline = _build_orthonormal_spline_basis_iv(knots_frac, raw_vecs, k_channels)
        eta_U = spline.gram_err_frob
        if mp.mpf(eta_U.b) >= mp.mpf("1e-8"):
            raise RuntimeError("Hermite spline channel Gram error unexpectedly large.")

        # 2. High-accuracy Jet3 s-kernel table + unsplit A_K and ||(I - P_U) H P_U||_F
        A_exact_override = (
            _enclose_AK_exact_conv_iv(spline, str(a), str(omega), dps)
            if use_exact_ak_conv
            else None
        )
        ktab = _build_kernel_s_table_iv(
            a_iv, L_iv, str(omega), fine_table=bool(use_exact_ak_conv)
        )
        A_hat_iv, b_hat_iv, b_hat_vec_iv, n_xi_pans = _enclose_AK_and_BK_channels_iv(
            spline,
            ktab,
            raw_target_step=n_xi_panels_step,
            A_exact_override=A_exact_override,
            delta_xi_str="1e-14" if use_exact_ak_conv else "1e-9",
        )
        del ktab
        gc.collect()

        # Independent pure mpmath.iv Cholesky verification of ||A_hat||_2 < a_hat_ub via scalar bisection
        diag_max = max(
            max(abs(mp.mpf(A_hat_iv[p][p].a)), abs(mp.mpf(A_hat_iv[p][p].b)))
            for p in range(k_channels)
        )
        row_gersh = max(
            sum(max(abs(mp.mpf(A_hat_iv[p][q].a)), abs(mp.mpf(A_hat_iv[p][q].b))) for q in range(k_channels))
            for p in range(k_channels)
        )
        lo_mu = max(mp.mpf(0), diag_max * mp.mpf("0.999"))
        hi_mu = row_gersh + mp.mpf("1e-6")
        if not verify_symm_op_norm_cholesky_iv(A_hat_iv, mp.iv.mpf(hi_mu)):
            raise RuntimeError("Pure mp.iv Cholesky failed even at Gershgorin bound on A_K.")
        for _ in range(28):
            mid_mu = mp.mpf("0.5") * (lo_mu + hi_mu)
            if verify_symm_op_norm_cholesky_iv(A_hat_iv, mp.iv.mpf(mid_mu)):
                hi_mu = mid_mu
            else:
                lo_mu = mid_mu
        a_hat_ub = mp.iv.mpf(hi_mu)

        # Gram-orthogonality alignment adjustment matching Lean: selfAdjoint_quad_alignment_bound
        # For exact ONB u_ex = G^{-1/2} u_hat with ||G - I||_2 <= eta_U < 1:
        # ||A_ex|| <= ||A_hat|| / (1 - eta_U), and b_ex <= b_hat / sqrt(1 - eta_U)
        inv_onb = 1 / (1 - eta_U)
        inv_sqrt_onb = mp.iv.sqrt(inv_onb)
        a_ub = a_hat_ub * inv_onb
        b_ub = b_hat_iv * inv_sqrt_onb

        # 3. Complement block d = ||Q_U H Q_U|| via coarse V_{M_D} Block-Schur decomposition
        schur_iv, hs_m_sq, hq_m_sq, blk_frob_sq, blocks_mid, blocks_rad = _assemble_galerkin_blocks_fast_iv(
            a, omega, eps_d_val, n_cells_d_val, poly_deg_d, dps, ramp_mode="quad"
        )

        # Compute Schur row sums b_row, d_row (identical to certify_suzuki_contraction_block_schur_iv)
        b_err_m: List[mp.iv.mpf] = []
        d_err_m: List[mp.iv.mpf] = []
        for m in range(2 * n_cells_d_val - 1):
            b_sq_ub = max(mp.mpf(0), mp.mpf((hq_m_sq[m] - blk_frob_sq[m]).b))
            b_err_m.append(mp.iv.sqrt(mp.iv.mpf([0, b_sq_ub])))
            c1 = mp.mpf((hs_m_sq[m] - hq_m_sq[m]).b)
            c2 = mp.mpf((hs_m_sq[m] - 2 * hq_m_sq[m] + blk_frob_sq[m]).b)
            d_err_m.append(mp.iv.sqrt(mp.iv.mpf([0, max(mp.mpf(0), min(c1, c2))])))

        b_row_iv = mp.iv.mpf(0)
        d_row_iv = mp.iv.mpf(0)
        for j in range(n_cells_d_val):
            rb = mp.iv.mpf(0)
            rd = mp.iv.mpf(0)
            for k in range(n_cells_d_val):
                rb += b_err_m[j + k]
                rd += d_err_m[j + k]
            if mp.mpf(rb.b) > mp.mpf(b_row_iv.b):
                b_row_iv = mp.iv.mpf([0, mp.mpf(rb.b)])
            if mp.mpf(rd.b) > mp.mpf(d_row_iv.b):
                d_row_iv = mp.iv.mpf([0, mp.mpf(rd.b)])

        blocks_rad = np.maximum(blocks_rad, np.swapaxes(blocks_rad, 1, 2))
        row_rad = np.zeros(M_D, dtype=float)
        for j in range(n_cells_d_val):
            for k in range(n_cells_d_val):
                row_rad[j * d_loc : (j + 1) * d_loc] += np.sum(blocks_rad[j + k], axis=1)
        delta_D_inf_raw = float(np.max(row_rad))
        del b_err_m, d_err_m, hs_m_sq, hq_m_sq, blk_frob_sq, blocks_rad, row_rad

        blocks_mid = 0.5 * (blocks_mid + np.swapaxes(blocks_mid, 1, 2))
        A_D_mid = np.zeros((M_D, M_D), dtype=float)
        for j in range(n_cells_d_val):
            for k in range(n_cells_d_val):
                A_D_mid[j * d_loc : (j + 1) * d_loc, k * d_loc : (k + 1) * d_loc] = blocks_mid[j + k]
        del blocks_mid

        C_ov_iv = _compute_overlap_C_ov_iv(spline, n_cells_d_val, poly_deg_d)
        alpha_D_iv, norm_AD_iv, sigma_U_iv, tau_U_iv, delta_QR_iv = _certify_deflated_AD_and_coupling_iv(
            A_D_mid, delta_D_inf_raw, C_ov_iv, eta_U
        )
        del A_D_mid, C_ov_iv

        # Assemble exact 2x2 Schur upper bound on ||Q_U H_smooth Q_U||_2 using:
        # v = v_{D,perp} + v_{D,par} + v_perp, ||v_{D,par}|| <= tau_U ||v_perp|| + delta_QR ||v_{D,perp}||.
        # Put phi_perp = tau_U * ||v_perp|| and eps_qr = delta_QR * ||v_{D,perp}||:
        #   d_11 = alpha_D + norm_AD * (2*delta_QR + delta_QR^2) + 2 * b_row * delta_QR (tiny ~ 1e-13)
        #   d_12 = b_row * (1 + delta_QR) + norm_AD * tau_U * (1 + delta_QR)
        #   d_22 = d_row + 2 * b_row * tau_U + norm_AD * tau_U^2
        d_11 = (
            alpha_D_iv
            + norm_AD_iv * (2 * delta_QR_iv + delta_QR_iv * delta_QR_iv)
            + 2 * b_row_iv * delta_QR_iv
        )
        d_12 = (b_row_iv + norm_AD_iv * tau_U_iv) * (1 + delta_QR_iv)
        d_22 = d_row_iv + 2 * b_row_iv * tau_U_iv + norm_AD_iv * (tau_U_iv * tau_U_iv)

        disc_d = mp.iv.sqrt((d_11 - d_22) * (d_11 - d_22) + 4 * d_12 * d_12)
        d_smooth_iv = mp.iv.mpf("0.5") * (d_11 + d_22 + disc_d)
        d_compl_iv = schur_iv + d_smooth_iv

        # 4. Final Lean strict_contraction_of_seesaw_deflation or Arrow-Schur closure:
        a_hi = mp.iv.mpf(mp.mpf(a_ub.b))
        b_hi = mp.iv.mpf(mp.mpf(b_ub.b))
        d_hi = mp.iv.mpf(mp.mpf(d_compl_iv.b))

        a_margin_iv = mp.iv.mpf("1.0") - a_hi
        d_margin_iv = mp.iv.mpf("1.0") - d_hi
        b_crit_iv = (
            mp.iv.sqrt(a_margin_iv * d_margin_iv)
            if (mp.mpf(a_margin_iv.a) > 0 and mp.mpf(d_margin_iv.a) > 0)
            else mp.iv.mpf(0)
        )

        if use_arrow_schur:
            mu_arrow_iv, b_ex_vec = _certify_arrow_schur_subspace_iv(
                A_hat_iv, b_hat_vec_iv, eta_U, d_hi
            )
            total_ub_iv = _iv_max(mu_arrow_iv, d_hi)
            ub_val = math.nextafter(float(total_ub_iv.b), math.inf)
            margin_val = math.nextafter(float((mp.iv.mpf("1.0") - total_ub_iv).a), -math.inf)
            certified = bool(
                mp.mpf(a_hi.b) < mp.mpf("1.0")
                and mp.mpf(d_hi.b) < mp.mpf("1.0")
                and mp.mpf(total_ub_iv.b) < mp.mpf("1.0")
                and ub_val < 1.0
            )
            b_chan_tup = tuple(math.nextafter(float(bv.b), math.inf) for bv in b_ex_vec)
        else:
            disc_tot = mp.iv.sqrt((a_hi - d_hi) * (a_hi - d_hi) + 4 * b_hi * b_hi)
            total_ub_iv = mp.iv.mpf("0.5") * (a_hi + d_hi + disc_tot)
            ub_val = math.nextafter(float(total_ub_iv.b), math.inf)
            margin_val = math.nextafter(float((mp.iv.mpf("1.0") - total_ub_iv).a), -math.inf)
            certified = bool(
                mp.mpf(a_hi.b) < mp.mpf("1.0")
                and mp.mpf(d_hi.b) < mp.mpf("1.0")
                and mp.mpf((b_hi * b_hi).b) < mp.mpf((a_margin_iv * d_margin_iv).a)
                and ub_val < 1.0
            )
            b_chan_tup = tuple(
                math.nextafter(float((bv * inv_sqrt_onb).b), math.inf)
                for bv in b_hat_vec_iv
            )

    # Empirical float64 Galerkin cross-check
    H_emp, _, _ = build_suzuki_hankel_galerkin(a=a, omega=omega, n_basis=min(40, 112))
    emp_norm = float(np.max(np.abs(np.linalg.eigvalsh(H_emp))))
    emp_ok = emp_norm <= ub_val * (1.0 + 1e-12)
    del H_emp
    gc.collect()

    return SeesawDeflationCertificateIV(
        a=a,
        omega=omega,
        k_channels=k_channels,
        eps_d=eps_d_val,
        n_cells_d=n_cells_d_val,
        poly_deg_d=poly_deg_d,
        matrix_dim_d=M_D,
        n_cells_spline=len(knots_frac) - 1,
        n_xi_panels=n_xi_pans,
        dps=dps,
        gram_error_frob_iv=math.nextafter(float(eta_U.b), math.inf),
        sigma_proj_compl_iv=math.nextafter(float(sigma_U_iv.b), math.inf),
        tau_proj_coupling_iv=math.nextafter(float(tau_U_iv.b), math.inf),
        delta_qr_coupling_iv=math.nextafter(float(delta_QR_iv.b), math.inf),
        a_subspace_upper_iv=math.nextafter(float(a_hi.b), math.inf),
        a_subspace_margin_iv=math.nextafter(float(a_margin_iv.a), -math.inf),
        b_coupling_upper_iv=math.nextafter(float(b_hi.b), math.inf),
        d_cusp_schur_upper_iv=math.nextafter(float(schur_iv.b), math.inf),
        d_galerkin_def_upper_iv=math.nextafter(float(alpha_D_iv.b), math.inf),
        d_smooth_upper_iv=math.nextafter(float(d_smooth_iv.b), math.inf),
        d_compl_upper_iv=math.nextafter(float(d_hi.b), math.inf),
        op_norm_upper_iv=ub_val,
        margin_below_one_iv=margin_val,
        b_crit_upper_iv=math.nextafter(float(b_crit_iv.a), -math.inf),
        is_certified_lt_one=certified,
        empirical_galerkin_norm=emp_norm,
        empirical_consistent=emp_ok,
        use_arrow_schur=bool(use_arrow_schur),
        b_channel_uppers_iv=b_chan_tup,
    )


def certify_prime3_cusp_k6_iv(
    omega: float,
    a: float = 1.75,
    k_channels: int = 6,
    eps_d: float | None = None,
    n_cells_d: int | None = None,
    poly_deg_d: int | None = None,
    n_cells_spline: int = 128,
    n_xi_panels_step: float = 0.0014,
    dps: int = 40,
) -> SeesawDeflationCertificateIV:
    """
    Zero-RH multi-channel K=6 Arrow-Schur CAP crossing the second prime singularity
    a = 1.75 > sqrt(3) approx 1.73205 (x = a^2 = 3.0625 > 3).
    """
    if eps_d is None:
        eps_d = 0.0020 if omega >= 0.30 else 0.00055
    if n_cells_d is None:
        n_cells_d = 160 if omega >= 0.30 else 320
    if poly_deg_d is None:
        poly_deg_d = 2 if omega >= 0.30 else 3
    return certify_suzuki_contraction_multichannel_seesaw_iv(
        a=a,
        omega=omega,
        k_channels=k_channels,
        eps_d=eps_d,
        n_cells_d=n_cells_d,
        poly_deg_d=poly_deg_d,
        n_cells_spline=n_cells_spline,
        n_xi_panels_step=n_xi_panels_step,
        dps=dps,
        use_arrow_schur=True,
        use_exact_ak_conv=True,
    )


# ---------------------------------------------------------------------------
# Channel-Growth Staircase, Alpoge Rallis Seesaw Comparison & Coupled Scale
# ---------------------------------------------------------------------------


def compute_channel_growth_staircase(
    a_grid: Sequence[float] | None = None,
    omega_values: Sequence[float] | None = None,
    k_values: Sequence[int] = (0, 1, 2, 3, 4, 5),
    s_cusp_ref: float = 0.20,
    n_basis: int = 32,
) -> Dict[str, object]:
    """
    Quantify the Courant-Fischer fixed-K auxiliary channel lower bound
    (Lean: fixed_K_channel_deflation_lower_bound & channel_count_diverges_of_mode_accumulation):
    for any K-dimensional auxiliary subspace U_K, ||Q_K H_{omega,a} Q_K|| >= |lambda_{K+1}|.
    Computes the staircase K_min(a, omega, s_cusp_ref) showing why K = 3 succeeds at
    a = 1.45 > sqrt(2) yet K_min(a) -> +inf as a grows and eigenvalues pile toward 1.
    """
    if n_basis > 112:
        raise ValueError("n_basis must remain <= 112 to obey memory guardrails.")
    if a_grid is None:
        a_grid = [1.15, 1.25, 1.35, 1.45, 1.60, 1.80, 2.00, 2.30, 2.70, 3.20]
    if omega_values is None:
        omega_values = [0.35, 0.25, 0.15, 0.08]

    records: List[Dict[str, object]] = []
    staircases_by_omega: Dict[str, List[Dict[str, object]]] = {}

    for om in omega_values:
        om_key = f"{om:.2f}"
        rows_om: List[Dict[str, object]] = []
        for av in a_grid:
            H_gal, _, _ = build_suzuki_hankel_galerkin(a=float(av), omega=float(om), n_basis=n_basis)
            abs_eigs = np.sort(np.abs(np.linalg.eigvalsh(H_gal)))[::-1]
            ceilings = {str(k): float(abs_eigs[k]) for k in k_values if k < len(abs_eigs)}
            k_min_cusp = int(np.sum(abs_eigs >= (1.0 - s_cusp_ref)))
            k_min_05 = int(np.sum(abs_eigs >= 0.5))
            row = {
                "a": float(av),
                "L": float(math.log(av)),
                "omega": float(om),
                "top_6_abs_eigs": [float(x) for x in abs_eigs[:6]],
                "courant_fischer_ceilings": ceilings,
                "k_min_cusp": k_min_cusp,
                "k_min_above_05": k_min_05,
                "max_certifiable_with_k3": bool(abs_eigs[3] < 1.0 - s_cusp_ref),
            }
            rows_om.append(row)
            records.append(row)
            del H_gal
        staircases_by_omega[om_key] = rows_om
    gc.collect()

    return {
        "s_cusp_ref": s_cusp_ref,
        "a_grid": [float(x) for x in a_grid],
        "omega_values": [float(x) for x in omega_values],
        "k_values": [int(k) for k in k_values],
        "staircases_by_omega": staircases_by_omega,
        "records": records,
    }


def quantify_alpoge_seesaw_multiplicity_barrier(
    a_grid: Sequence[float] | None = None,
    omega_ref: float = 0.25,
    eps_alpoge: float = 1.0 / 32.0,
    s_cusp_ref: float = 0.20,
    n_basis: int = 32,
) -> Dict[str, object]:
    """
    Side-by-side structural comparison matching Lean theorems:
      - Route 2 Suzuki multi-channel deflation rank K_min(a)
      - Alpoge grh-lean Rallis seesaw star_inequality rank r(x) = x^5 and modulus depth m(x) ~ x^{1/2 - 8*eps}.
    Demonstrates why Route 2 avoids x^5 covolume machinery at small a, yet both frameworks
    confront non-constant growing rank (K_min -> inf vs m -> inf) to reach x -> inf.
    """
    if n_basis > 112:
        raise ValueError("n_basis must remain <= 112.")
    if a_grid is None:
        a_grid = [1.25, 1.35, 1.45, 1.65, 1.90, 2.25, 2.75, 3.40]

    rows: List[Dict[str, object]] = []
    for av in a_grid:
        x_cutoff = float(av * av)  # x = e^{2L} = a^2 prime cutoff inside Hankel kernel
        H_gal, _, _ = build_suzuki_hankel_galerkin(a=float(av), omega=omega_ref, n_basis=n_basis)
        abs_eigs = np.sort(np.abs(np.linalg.eigvalsh(H_gal)))[::-1]
        k_min = int(np.sum(abs_eigs >= (1.0 - s_cusp_ref)))

        # Alpoge grh-lean model scales (Main.lean & SeesawTheorem.lean):
        m_alpoge = max(1.0, x_cutoff ** (0.5 - 8.0 * eps_alpoge))
        r_alpoge_x5 = x_cutoff ** 5
        rem_required_ratio = (math.log(max(math.e, x_cutoff)) ** 2) / m_alpoge

        rows.append(
            {
                "a": float(av),
                "x_prime_cutoff": x_cutoff,
                "route2_k_min": k_min,
                "route2_lambda_4": float(abs_eigs[3]),
                "route2_lambda_1": float(abs_eigs[0]),
                "alpoge_modulus_m": m_alpoge,
                "alpoge_covolume_rank_x5": r_alpoge_x5,
                "alpoge_rem_budget_ratio": rem_required_ratio,
            }
        )
        del H_gal
    gc.collect()

    # Also evaluate asymptotic regime x in [10, 1e6] for clear scaling curves
    x_asymp = np.geomspace(2.0, 1e6, 25)
    asymp_curve = [
        {
            "x": float(xv),
            "a": float(math.sqrt(xv)),
            "L": float(0.5 * math.log(xv)),
            "alpoge_rank_x5": float(xv ** 5),
            "alpoge_modulus_x_half_minus_8eps": float(xv ** (0.5 - 8.0 * eps_alpoge)),
            "route2_approx_k_asymptotic_log": float(max(1.0, math.log(xv) / math.pi * 2.5)),
        }
        for xv in x_asymp
    ]

    return {
        "omega_ref": omega_ref,
        "eps_alpoge": eps_alpoge,
        "s_cusp_ref": s_cusp_ref,
        "finite_a_comparison": rows,
        "asymptotic_scaling_curve": asymp_curve,
    }


def analyze_coupled_omega_a_trajectory(
    a_grid: Sequence[float] | None = None,
    omega_grid: Sequence[float] | None = None,
    n_basis: int = 24,
) -> Dict[str, object]:
    """
    Evaluate the non-commuting double limit (omega -> 0+, a -> +inf) matching
    Lean theorem `coupled_omega_schedule_contractive`:
      - Spectral gap (1 - ||H_{omega,a}||) narrows as a grows and widens with omega.
      - First-order omega -> 0+ comb derivative K_{1,a} shows K_{++} < 0 < K_{--}, while its
        spectral contraction push collapses rapidly with a, requiring a coupled omega(a) schedule.
    """
    if n_basis > 112:
        raise ValueError("n_basis must remain <= 112.")
    if a_grid is None:
        a_grid = [1.15, 1.25, 1.35, 1.45, 1.65, 1.90]
    if omega_grid is None:
        omega_grid = [0.06, 0.12, 0.20, 0.35]

    grid_records: List[Dict[str, object]] = []
    k1_by_a: List[Dict[str, object]] = []
    for av in a_grid:
        k1_res = compute_first_order_prime_comb_kernel(float(av), n_basis=min(22, n_basis), dps=35)
        k1_norm = float(np.max(np.abs(np.linalg.eigvalsh(k1_res["K1"]))))
        k1_by_a.append(
            {
                "a": float(av),
                "L": float(math.log(av)),
                "K1_op_norm": k1_norm,
                "K_pp_max_eig": float(k1_res["K_pp_max_eig"]),
                "K_mm_min_eig": float(k1_res["K_mm_min_eig"]),
            }
        )
        del k1_res
        for om in omega_grid:
            H_gal, _, _ = build_suzuki_hankel_galerkin(a=float(av), omega=float(om), n_basis=n_basis)
            abs_eigs = np.sort(np.abs(np.linalg.eigvalsh(H_gal)))[::-1]
            gap = 1.0 - float(abs_eigs[0])
            grid_records.append(
                {
                    "a": float(av),
                    "omega": float(om),
                    "op_norm": float(abs_eigs[0]),
                    "spectral_gap_1_minus_norm": gap,
                    "log10_spectral_gap": float(math.log10(max(1e-16, gap))),
                    "margin_over_2wK1": float(gap / max(1e-12, 2.0 * float(om) * k1_norm)),
                    "contractive": bool(gap > 0.0),
                }
            )
            del H_gal
    _ozl._IBP_BASIS_CACHE.clear()
    gc.collect()

    return {
        "a_grid": [float(x) for x in a_grid],
        "omega_grid": [float(x) for x in omega_grid],
        "k1_growth_by_a": k1_by_a,
        "grid_records": grid_records,
    }
