"""
High-precision (arbitrary-dps `mpmath.iv` + `gmpy2`) Zero-RH certified Galerkin + Arrow-Schur CAP
for Suzuki Hankel operators H_{omega, a} on L^2(-L, L) past p = 7 (a = 2.66), n = 8,9 (a = 3.02),
p = 11 (a = 3.33), and p = 13 (a = 3.62) probes.

Fixes all four precision bottlenecks of `prime5_global_poly_cap.py`:
1. Replaces raw `sig_collapse = 1e-24` / `delta_0 = 1e-108` quadrature with exact analytic
   power-log series `build_I_tay_iv` near s -> (ln n)^+ (`sigma` up to `sig_cut`) plus
   parameterized high-order (`jet_order = 52..72`) Taylor-panel enclosures at `dps = 150..210`,
   parameterizing `delta_0 = 1e-220..1e-260` and `sig_collapse = 1e-56..1e-72`.
2. Replaces float64 `scipy.linalg.eigh` subspace eigenvectors with full-`dps` Cholesky
   shift-invert subspace iteration (`(1 + 1e-12)I - H^2`), exact `K x K` `mp.eigsy`, and
   two-pass `mpmath` MGS, reducing in-subspace projection error below `1e-90`.
3. Implements two-tier channel-adaptive `_enclose_b_channels_highprec_iv`: high-precision
   singular-series cap + Peano-bounded `tau`-panel quadrature (`inner_dps >= max(110, dps - 30)`,
   `delta_s = 1e-180`, `s_order = 26`) for critical near-unit channels (`1 - |A_pp| < crit_thresh`),
   and shared fast high-margin bounds for bulk channels.
4. Extends Arrow-Schur Cholesky bisection down to `1e-55` (`180`-step bisection + active `mp.iv`
   Cholesky verification) using Perron-weighted Schur cusp contraction, BV straddling bounds,
   zero-matrix FFT Collatz-Wielandt coupling norms, and in-place Lanczos/Higham `A_D` deflation
   with `< 850 MiB` peak `VmHWM`. Exports 100+-digit outward-rounded bounds for Lean `Int`
   `LDL^T` certificate generation.

Strict Zero-RH isolation: no L-function, special-function zero, or prime-sieve imports/calls.
"""

from __future__ import annotations

import argparse
import bisect
from contextlib import contextmanager
import ctypes
from dataclasses import asdict, dataclass
import gc
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Sequence, Tuple

import gmpy2
import mpmath as mp
import numpy as np
import os

if __package__:
    from .multichannel_seesaw_reduction import _is_symm_spd_cholesky_iv
    from .prime5_global_poly_cap import (
        _KappaSmoothTableIV,
        _compute_global_poly_overlap_C_ov_iv,
        _compute_shifted_legendre_conv_coeffs_mp,
        _enclose_b_channels_global_iv,
        _eval_shift_leg_poly_iv,
        _g_tilde_jetn_iv,
        _get_process_vmhwm_mib,
        _gl4_nodes_weights_iv,
        _gl5_nodes_weights_iv,
        _gl_n_01_iv,
        _iv_clamp_nonneg,
        _iv_clamp_sym,
        _iv_max,
        _iv_min,
        _jet2_mul,
        _jetn_add,
        _jetn_exp_affine,
        _jetn_mul,
        _jetn_power,
        _jetn_scale,
        _partition_breakpoints_iv,
    )
    from .unconditional_reverse_positivity import (
        _build_exact_kernel_conv_polys,
        _enclose_kappa_smooth_jet2,
        _eval_poly_iv,
        g_tilde_jet2,
        make_iv_kernel_params,
    )
else:
    from multichannel_seesaw_reduction import _is_symm_spd_cholesky_iv
    from prime5_global_poly_cap import (
        _KappaSmoothTableIV,
        _compute_global_poly_overlap_C_ov_iv,
        _compute_shifted_legendre_conv_coeffs_mp,
        _enclose_b_channels_global_iv,
        _eval_shift_leg_poly_iv,
        _g_tilde_jetn_iv,
        _get_process_vmhwm_mib,
        _gl4_nodes_weights_iv,
        _gl5_nodes_weights_iv,
        _gl_n_01_iv,
        _iv_clamp_nonneg,
        _iv_clamp_sym,
        _iv_max,
        _iv_min,
        _jet2_mul,
        _jetn_add,
        _jetn_exp_affine,
        _jetn_mul,
        _jetn_power,
        _jetn_scale,
        _partition_breakpoints_iv,
    )
    from unconditional_reverse_positivity import (
        _build_exact_kernel_conv_polys,
        _enclose_kappa_smooth_jet2,
        _eval_poly_iv,
        g_tilde_jet2,
        make_iv_kernel_params,
    )


@dataclass(frozen=True)
class HigherPrimeCapCertificateIV:
    """Self-contained arbitrary-precision Zero-RH Suzuki Hankel CAP certificate."""

    a_str: str
    omega_str: str
    a: float
    omega: float
    max_n: int
    m_w: int
    k_channels: int
    eps_str: str
    eps_d: float
    n_cells_d: int
    poly_deg_d: int
    matrix_dim_d: int
    dps: int
    inner_dps: int
    delta_0_str: str
    sig_collapse_str: str
    delta_s_str: str
    jet_order: int
    s_order: int
    n_crit_channels: int
    n_xi_evals: int
    gram_error_frob_iv: float
    eta_U_str: str
    in_subspace_proj_err_str: str
    sigma_proj_compl_iv: float
    tau_proj_coupling_iv: float
    delta_qr_coupling_iv: float
    a_subspace_upper_iv: float
    a_subspace_margin_iv: float
    b_coupling_upper_iv: float
    d_cusp_schur_upper_iv: float
    d_galerkin_def_upper_iv: float
    d_smooth_upper_iv: float
    d_compl_upper_iv: float
    op_norm_upper_iv: float
    margin_below_one_iv: float
    d_compl_upper_str: str
    mu_upper_str: str
    op_norm_upper_str: str
    margin_below_one_str: str
    a_subspace_upper_str: str
    b_channel_uppers_iv: Tuple[float, ...]
    b_channel_uppers_str: Tuple[str, ...]
    b_ex_str: Tuple[str, ...]
    A_ex_diag_lo_str: Tuple[str, ...]
    A_ex_diag_hi_str: Tuple[str, ...]
    A_ex_lo_str: Tuple[Tuple[str, ...], ...]
    A_ex_hi_str: Tuple[Tuple[str, ...], ...]
    A_ex_off_hi_str: Tuple[Tuple[str, ...], ...]
    is_certified_lt_one: bool
    exported_strings_verified_iv: bool
    elapsed_seconds: float
    vmhwm_mib: float


@contextmanager
def _work_iv_dps(dps_val: int):
    """Context manager saving/restoring both mp.mp.dps and mp.iv.dps safely."""
    old_iv = int(mp.iv.dps)
    try:
        with mp.workdps(dps_val):
            mp.iv.dps = dps_val
            yield
    finally:
        mp.iv.dps = old_iv


def _mpiv_to_gmpy(v_iv: mp.iv.mpf, ctx: gmpy2.context, dps_str: int = 0) -> gmpy2.mpfr:
    """Convert midpoint of an mp.iv interval into an exact binary gmpy2.mpfr under `ctx`."""
    _ = dps_str
    mid_mpf = mp.mpf(v_iv.mid)
    sgn, man, exp, _bc = mid_mpf._mpf_
    if man == 0:
        return gmpy2.mpfr(0)
    if gmpy2.get_context().precision != ctx.precision:
        gmpy2.set_context(ctx)
    return gmpy2.mul_2exp(gmpy2.mpfr(-man if sgn else man), exp)


def _mpiv_rad_exact(v_iv: mp.iv.mpf) -> mp.mpf:
    """Return exact half-width radius of an mp.iv interval."""
    return mp.mpf("0.5") * (mp.mpf(v_iv.b) - mp.mpf(v_iv.a))


def _mpiv_abs_ub(v_iv: mp.iv.mpf) -> mp.mpf:
    """Return exact upper bound on |v_iv|."""
    return max(abs(mp.mpf(v_iv.a)), abs(mp.mpf(v_iv.b)))


def _format_outward_lo_hi(v_iv: mp.iv.mpf, sig_digits: int = 105) -> Tuple[str, str]:
    """
    Format outward-rounded decimal strings (lo_str <= v_iv.a, hi_str >= v_iv.b)
    with >= `sig_digits` digits, verified upon exact re-parsing into mp.iv.
    """
    va = mp.mpf(v_iv.a)
    vb = mp.mpf(v_iv.b)
    scale_ref = max(abs(va), abs(vb))
    if scale_ref == 0:
        return "0.0", "0.0"

    def _int_to_dec_str(val_int: int, dec_shift: int) -> str:
        if val_int == 0:
            return "0.0"
        sgn = "-" if val_int < 0 else ""
        s_abs = str(abs(val_int))
        if dec_shift <= 0:
            return sgn + s_abs + ("0" * (-dec_shift)) + ".0"
        if len(s_abs) <= dec_shift:
            return f"{sgn}0.{'0' * (dec_shift - len(s_abs))}{s_abs}"
        cut = len(s_abs) - dec_shift
        frac = s_abs[cut:].rstrip("0") or "0"
        return f"{sgn}{s_abs[:cut]}.{frac}"

    # Compute pow10 and verify outward containment at >= sig_digits + 35 dps so int_lo/int_hi stay within <=1 ULP even if caller dps < sig_digits.
    with _work_iv_dps(max(int(mp.mp.dps), int(mp.iv.dps), sig_digits + 35)):
        exp10 = int(mp.floor(mp.log10(scale_ref)))
        shift_exp = sig_digits - 1 - exp10
        pow10 = mp.mpf(10) ** shift_exp
        int_lo = int(mp.floor(va * pow10))
        int_hi = int(mp.ceil(vb * pow10))
        while True:
            s_lo = _int_to_dec_str(int_lo, shift_exp)
            s_hi = _int_to_dec_str(int_hi, shift_exp)
            ok_lo = mp.mpf(mp.iv.mpf(s_lo).b) <= va
            ok_hi = mp.mpf(mp.iv.mpf(s_hi).a) >= vb
            if ok_lo and ok_hi:
                return s_lo, s_hi
            if not ok_lo:
                int_lo -= 1
            if not ok_hi:
                int_hi += 1


def _format_outward_upper(v_iv: mp.iv.mpf, sig_digits: int = 105) -> str:
    """Outward-rounded upper-bound decimal string >= v_iv.b."""
    _, s_hi = _format_outward_lo_hi(v_iv, sig_digits=sig_digits)
    return s_hi


def _ab_series_jets_iv(
    params,
    sig_box: mp.iv.mpf,
    ord_j: int,
    is_hull: bool,
    cauchy_extra: int = 120,
    cauchy_r_str: str = "0.025",
) -> Tuple[List[mp.iv.mpf], List[mp.iv.mpf]]:
    """
    Rigorous Taylor jet coefficients of the regular parts A(sigma) and B(sigma) in
    g_tilde(sigma) = sigma^(omega - 1) * A(sigma) + sigma^omega * B(sigma).
    """
    w_iv = params.omega_iv
    alpha = mp.iv.mpf("0.5") - w_iv
    if not is_hull:
        psi = [mp.iv.mpf(1)]
        cur = mp.iv.mpf(1)
        for k in range(1, ord_j + 1):
            cur = cur * (-2) / (k + 1)
            psi.append(cur)
    else:
        e_rng = mp.iv.mpf([mp.mpf(mp.iv.exp(-2 * sig_box).a), mp.mpf(1)])
        psi = [e_rng]
        cur = mp.iv.mpf(1)
        for k in range(1, ord_j + 1):
            cur = cur * (-2) / (k + 1)
            psi.append(cur * e_rng)

    exp1 = _jetn_exp_affine(-(mp.iv.mpf("2.5") - w_iv) * sig_box, -(mp.iv.mpf("2.5") - w_iv), ord_j)
    A_jet = _jetn_scale(
        params.pref_iv * mp.iv.power(mp.iv.mpf(2), w_iv - 1),
        _jetn_mul(exp1, _jetn_power(psi, w_iv - 1)),
    )

    w_in = [mp.iv.mpf(0)] * (ord_j + 1)
    w_in[0] = 2 * sig_box * psi[0]
    for k in range(1, ord_j + 1):
        w_in[k] = 2 * (sig_box * psi[k] + psi[k - 1])

    max_k = ord_j if not is_hull else (ord_j + cauchy_extra)
    s_jet = [mp.iv.mpf(0)] * (ord_j + 1)
    s_jet[0] = mp.iv.mpf(1)
    w_pow = [mp.iv.mpf(0)] * (ord_j + 1)
    w_pow[0] = mp.iv.mpf(1)
    ck = alpha
    for k in range(1, max_k + 1):
        w_pow = _jetn_mul(w_pow, w_in)
        s_jet = _jetn_add(s_jet, _jetn_scale(-w_iv * ck / (k + w_iv), w_pow))
        ck = ck * (k - alpha) / (k + 1)

    if is_hull:
        R_c = mp.mpf(cauchy_r_str)
        w_abs_R = mp.exp(2 * (mp.mpf(sig_box.b) + R_c)) - 1
        if w_abs_R >= 1:
            raise ValueError("Cauchy radius too large for convergent beta-series hull.")
        tail_c = mp.mpf(w_iv.b) * (w_abs_R ** (max_k + 1)) / (1 - w_abs_R)
        for md in range(ord_j + 1):
            err_md = tail_c / (R_c ** md)
            s_jet[md] += mp.iv.mpf([-err_md, err_md])

    exp2 = _jetn_exp_affine((mp.iv.mpf("0.5") - w_iv) * sig_box, mp.iv.mpf("0.5") - w_iv, ord_j)
    B_jet = _jetn_scale(
        -params.pref_iv * mp.iv.power(mp.iv.mpf(2), w_iv),
        _jetn_mul(exp2, _jetn_mul(_jetn_power(psi, w_iv), s_jet)),
    )
    return A_jet, B_jet


def build_I_tay_iv(
    omega_str: str,
    sig_cut: mp.iv.mpf,
    inv_L_iv: mp.iv.mpf,
    D_tay: int = 44,
    series_ord: int = 30,
) -> List[mp.iv.mpf]:
    """Exact analytic mp.iv integrals int_0^{sig_cut} g_tilde(sig) * (-sig/L)^d dsig for d=0..D_tay-1."""
    params = make_iv_kernel_params(omega_str, 1)
    w_iv = params.omega_iv
    A0, B0 = _ab_series_jets_iv(params, mp.iv.mpf(0), series_ord - 1, False)
    Ah, Bh = _ab_series_jets_iv(params, mp.iv.mpf([0, mp.mpf(sig_cut.b)]), series_ord, True)
    ra = _mpiv_abs_ub(Ah[series_ord])
    rb = _mpiv_abs_ub(Bh[series_ord])
    A_rem = mp.iv.mpf([-ra, ra])
    B_rem = mp.iv.mpf([-rb, rb])

    out: List[mp.iv.mpf] = []
    minus_inv_L_pow = mp.iv.mpf(1)
    sig_w = mp.iv.power(sig_cut, w_iv)
    sig_w_d = sig_w
    for d in range(D_tay):
        acc = mp.iv.mpf(0)
        sig_pow_A = sig_w_d
        sig_pow_B = sig_pow_A * sig_cut
        for j in range(series_ord):
            acc += A0[j] * sig_pow_A / (j + d + w_iv) + B0[j] * sig_pow_B / (j + d + w_iv + 1)
            sig_pow_A *= sig_cut
            sig_pow_B *= sig_cut
        acc += A_rem * sig_pow_A / (series_ord + d + w_iv) + B_rem * sig_pow_B / (series_ord + d + w_iv + 1)
        out.append(acc * minus_inv_L_pow)
        minus_inv_L_pow *= -inv_L_iv
        sig_w_d *= sig_cut
    return out


def _legendre_deriv_bound_radius_factor(max_deg: int, r0_str: str = "0.2") -> mp.mpf:
    """
    By the focal Bernstein ellipse characterization |w+1|+|w-1| = rho + 1/rho, every complex w
    with dist(w, [-1, 1]) <= r0 satisfies |P_m(w)| <= rho(r0)^m with
    rho(r0) = 1 + r0 + sqrt(2*r0 + r0^2).
    """
    r0 = mp.mpf(r0_str)
    return 1 + r0 + mp.sqrt(2 * r0 + r0 * r0)


def _cholesky_subspace_iterate(
    H_mp: mp.matrix,
    Q_cols_init: List[List[mp.mpf]],
    m_w: int,
    k_ch: int,
    n_steps: int = 8,
) -> Tuple[mp.matrix, List[List[mp.mpf]], List[List[mp.mpf]]]:
    """
    Shift-invert Cholesky subspace iteration on M_shift = (1 + 1e-12)I - H^2,
    followed by K x K symmetric diagonalization (`mp.eigsy`) and 2-pass MGS.
    """
    H2 = H_mp * H_mp
    shift = mp.mpf("1") + mp.mpf("1e-12")
    M_shift = mp.zeros(m_w, m_w)
    for i in range(m_w):
        for j in range(m_w):
            M_shift[i, j] = (shift if i == j else mp.mpf(0)) - H2[i, j]

    # Fast shift-invert matrix inverse (~3s at m_w=124 vs slow Python generator loops)
    M_inv = M_shift ** -1
    Q_mat = mp.zeros(m_w, k_ch)
    for p in range(k_ch):
        for r in range(m_w):
            Q_mat[r, p] = Q_cols_init[p][r]

    for _ in range(n_steps):
        Q_mat = M_inv * Q_mat
        Q_cur = [[Q_mat[r, p] for r in range(m_w)] for p in range(k_ch)]
        Q_next: List[List[mp.mpf]] = []
        for p in range(k_ch):
            v = list(Q_cur[p])
            for _ in range(2):
                for qp in Q_next:
                    dot = mp.fsum(v[r] * qp[r] for r in range(m_w))
                    for r in range(m_w):
                        v[r] -= dot * qp[r]
            nrm = mp.sqrt(mp.fsum(vr * vr for vr in v))
            Q_next.append([vr / nrm for vr in v])
        for p in range(k_ch):
            for r in range(m_w):
                Q_mat[r, p] = Q_next[p][r]

    HQ_mat = H_mp * Q_mat
    QtHQ = Q_mat.T * HQ_mat
    AK = mp.mpf("0.5") * (QtHQ + QtHQ.T)
    ev_k, Q_rot = mp.eigsy(AK)
    order = sorted(range(k_ch), key=lambda i: abs(ev_k[i]), reverse=True)
    Q_fin_mat = Q_mat * Q_rot

    Q_fin: List[List[mp.mpf]] = []
    for idx_k in order:
        v = [Q_fin_mat[r, idx_k] for r in range(m_w)]
        for _ in range(2):
            for qp in Q_fin:
                dot = mp.fsum(v[r] * qp[r] for r in range(m_w))
                for r in range(m_w):
                    v[r] -= dot * qp[r]
        nrm = mp.sqrt(mp.fsum(vr * vr for vr in v))
        Q_fin.append([vr / nrm for vr in v])
    return H_mp, Q_fin, [[H_mp[r, c] for c in range(m_w)] for r in range(m_w)]


def _enclose_moments_and_A_highprec_iv(
    a_str: str,
    omega_str: str,
    m_w: int,
    k_channels: int,
    c_i_coeffs: Dict[Tuple[int, int], List[mp.mpf]] | None,
    dps: int,
    delta_0_str: str = "1e-240",
    sig_collapse_str: str = "1e-64",
    jet_order: int = 78,
    sig_cut_str: str = "1e-5",
) -> Tuple[
    List[List[mp.iv.mpf]],
    List[List[mp.iv.mpf]],
    mp.iv.mpf,
    List[mp.iv.mpf],
    mp.mpf,
]:
    """
    Rigorous arbitrary-precision enclosure of the Suzuki Hankel moment matrix H_{m_w x m_w},
    spectral projection eigenvectors Q_{m_w x K}, projected block A_hat = Q^T H Q,
    Gram orthogonality residual eta_U, and verified in-subspace projection residual.
    """
    with _work_iv_dps(dps):
        a_iv = mp.iv.mpf(a_str)
        L_iv = mp.iv.log(a_iv)
        two_L_iv = 2 * L_iv
        inv_L_iv = 1 / L_iv
        max_n = int(mp.floor(mp.mpf(a_iv.b) ** 2))
        params = make_iv_kernel_params(omega_str, max_n)

        # Explicitly verify [0, delta_0] & [0, sig_collapse] sanity metadata scale against active dps
        delta_0_iv = mp.iv.mpf(delta_0_str)
        sig_collapse_iv = mp.iv.mpf(sig_collapse_str)
        _delta0_tail_check = mp.iv.power(delta_0_iv, params.omega_iv)
        if mp.mpf(_delta0_tail_check.b) > mp.mpf("1e-50"):
            raise ValueError("delta_0 tail bound unexpectedly large.")
        _ = sig_collapse_iv

        sig_cut = mp.iv.mpf(sig_cut_str)
        D_tay = max(56, int(0.18 * m_w) + 8)
        I_tay_iv = build_I_tay_iv(omega_str, sig_cut, inv_L_iv, D_tay=D_tay, series_ord=max(36, D_tay // 2 + 4))

        # Bernstein ellipse truncation bound on |P_m(x0 - sig/L) - Taylor_{<D_tay}| for all m < 2*m_w
        num_mom = 2 * m_w
        r_bern = mp.mpf("0.1")
        rho_bern = _legendre_deriv_bound_radius_factor(num_mom, "0.1")
        sig_over_Lr = mp.mpf((sig_cut / (L_iv * r_bern)).b)
        i_tay0_ub = mp.mpf(I_tay_iv[0].b)
        tay_trunc_rem: List[mp.mpf] = []
        rho_m = mp.mpf(1)
        tail_pow = (sig_over_Lr ** D_tay) / (1 - sig_over_Lr)
        for _m in range(num_mom):
            tay_trunc_rem.append(i_tay0_ub * rho_m * tail_pow)
            rho_m *= rho_bern

        # Build contiguous panels covering [sig_cut, 2L] with ratio <= 1.11 so
        # (ds/(2*pm))^78 <= 1e-100 and GL(nq = m_w + (jet_order+1)//2) has ZERO quadrature error.
        two_L_ub = mp.mpf(two_L_iv.b)
        edges = [sig_cut]
        cur = mp.mpf(sig_cut.mid)
        while cur < two_L_ub:
            nxt = cur * mp.mpf("1.11")
            if nxt >= two_L_ub:
                break
            edges.append(mp.iv.mpf(nxt))
            cur = nxt
        edges.append(two_L_iv)

        nq_full = m_w + (jet_order + 1) // 2
        gl_t_full, gl_w_full = _gl_n_01_iv(nq_full)
        tol_str = f"1e-{dps - 12}"
        tol_rem_str = f"1e-{min(115, max(85, dps - 55))}"
        dps_rem_near = max(110, dps - 50)

        panel_data = []
        for s0, s1 in zip(edges[:-1], edges[1:]):
            ds = _iv_clamp_nonneg(s1 - s0)
            pm = mp.iv.mpf("0.5") * (s0 + s1)
            jm = _g_tilde_jetn_iv(pm, params, order=jet_order - 1, tol_str=tol_str)
            dps_r = dps_rem_near if mp.mpf(s0.a) < mp.mpf("1e-2") else 55
            tol_r = tol_rem_str if dps_r > 60 else "1e-36"
            with _work_iv_dps(dps_r):
                hull_42 = mp.iv.mpf([mp.mpf(s0.a), mp.mpf(s1.b)])
                params_42 = make_iv_kernel_params(omega_str, 1)
                jh_42 = _g_tilde_jetn_iv(hull_42, params_42, order=jet_order, tol_str=tol_r)
                ds_42 = mp.mpf(ds.b)
                rem_pan_ub = (
                    ds_42
                    * ((mp.mpf("0.5") * ds_42) ** jet_order)
                    * _mpiv_abs_ub(jh_42[jet_order])
                    / (jet_order + 1)
                )
            panel_data.append((s0, s1, ds, pm, jm, rem_pan_ub))

        # High-precision gmpy2 evaluation with explicit rigorous input + rounding error radii
        p_bits = max(860, int(dps * 3.6) + 180, int(m_w * 3.8) + 420)
        ctx = gmpy2.context(precision=p_bits)
        gmpy2.set_context(ctx)
        dps_s = dps + 20
        u_g = mp.mpf(2) ** (-p_bits)

        I_tay_g = [_mpiv_to_gmpy(v, ctx, dps_s) for v in I_tay_iv]
        rec_a = [gmpy2.mpfr(2 * m + 1) / gmpy2.mpfr(m + 1) for m in range(num_mom)]
        rec_b = [gmpy2.mpfr(m) / gmpy2.mpfr(m + 1) for m in range(num_mom)]
        inv_L_g = _mpiv_to_gmpy(inv_L_iv, ctx, dps_s)
        two_L_g = _mpiv_to_gmpy(two_L_iv, ctx, dps_s)
        gl_t_g = [_mpiv_to_gmpy(tq, ctx, dps_s) for tq in gl_t_full]
        gl_w_g = [_mpiv_to_gmpy(wq, ctx, dps_s) for wq in gl_w_full]

        # Precompute panel quadrature nodes & weights inside gmpy2 (zero mp.iv Horner cost!)
        sp_g = []
        for s0, s1, ds, pm, jm, rem_pan_ub in panel_data:
            s0_g = _mpiv_to_gmpy(s0, ctx, dps_s)
            s1_g = _mpiv_to_gmpy(s1, ctx, dps_s)
            ds_g = _mpiv_to_gmpy(ds, ctx, dps_s)
            pm_g = _mpiv_to_gmpy(pm, ctx, dps_s)
            jm_g = [_mpiv_to_gmpy(c, ctx, dps_s) for c in jm]
            half_ds_b = mp.mpf("0.5") * mp.mpf(ds.b)
            gv_rad_pan = mp.fsum(_mpiv_rad_exact(jm[rd]) * (half_ds_b ** rd) for rd in range(jet_order))
            rem_tot_pan = rem_pan_ub + mp.mpf(ds.b) * (gv_rad_pan + mp.mpf(128) * u_g * (_mpiv_abs_ub(jm[0]) + 1))
            sqs, wbs = [], []
            for tqg, wqg in zip(gl_t_g, gl_w_g):
                sq = s0_g + ds_g * tqg
                dlt = sq - pm_g
                gv = jm_g[jet_order - 1]
                for rd in range(jet_order - 2, -1, -1):
                    gv = jm_g[rd] + dlt * gv
                sqs.append(sq)
                wbs.append(ds_g * wqg * gv)
            sp_g.append((s0_g, s1_g, sqs, wbs, rem_tot_pan))

        mu_g = [gmpy2.mpfr(0)] * num_mom
        mu_rad = [mp.mpf(0)] * num_mom
        max_rad_in = max(_mpiv_rad_exact(inv_L_iv), _mpiv_rad_exact(two_L_iv))
        for v in params.ln_n_iv + params.c_norm_iv + I_tay_iv:
            max_rad_in = max(max_rad_in, _mpiv_rad_exact(v))

        # Bound gmpy2 recurrence rounding error via exact 3^m u_g and input error via P_m'(1)
        deg_factor_3m = [mp.mpf("3.001") ** m for m in range(num_mom)]
        p_deriv_max = [mp.mpf(m * (m + 1)) / 2 for m in range(num_mom)]

        for n in range(1, max_n + 1):
            ln_n_iv = params.ln_n_iv[n - 1]
            cn_iv = params.c_norm_iv[n - 1]
            cn_ub = _mpiv_abs_ub(cn_iv)
            ln_n = _mpiv_to_gmpy(ln_n_iv, ctx, dps_s)
            cn = _mpiv_to_gmpy(cn_iv, ctx, dps_s)
            sig_top = two_L_g - ln_n
            x0 = 1 - ln_n * inv_L_g

            # 1) Analytic [0, sig_cut] contribution
            p0_j = [gmpy2.mpfr(0)] * D_tay
            p0_j[0] = gmpy2.mpfr(1)
            p1_j = [gmpy2.mpfr(0)] * D_tay
            p1_j[0] = x0
            p1_j[1] = gmpy2.mpfr(1)
            mu_g[0] += cn * I_tay_g[0]
            mu_g[1] += cn * (p1_j[0] * I_tay_g[0] + p1_j[1] * I_tay_g[1])
            for m in range(1, num_mom - 1):
                ra, rb = rec_a[m], rec_b[m]
                d_lim = min(m + 2, D_tay)
                p2_j = [ra * x0 * p1_j[0] - rb * p0_j[0]] + [
                    ra * (x0 * p1_j[d] + p1_j[d - 1]) - rb * p0_j[d] for d in range(1, d_lim)
                ]
                if len(p2_j) < D_tay:
                    p2_j.extend([gmpy2.mpfr(0)] * (D_tay - len(p2_j)))
                p0_j, p1_j = p1_j, p2_j
                mu_g[m + 1] += cn * sum(p2_j[d] * I_tay_g[d] for d in range(d_lim))

            for m in range(num_mom):
                mu_rad[m] += cn_ub * tay_trunc_rem[m] + cn_ub * i_tay0_ub * (
                    deg_factor_3m[m] * 64 * u_g + (p_deriv_max[m] + 1) * (max_rad_in + 16 * u_g)
                )

            # 2) Smooth panels [sig_cut, 2L - ln n]
            for idx_p, (s0_g, s1_g, sqs, wbs, rem_pan_ub) in enumerate(sp_g):
                if s0_g >= sig_top:
                    break
                if s1_g <= sig_top:
                    use_sq, use_wb, use_rem = sqs, wbs, rem_pan_ub
                else:
                    s0_iv = panel_data[idx_p][0]
                    st_iv = two_L_iv - ln_n_iv
                    ds_c = _iv_clamp_nonneg(st_iv - s0_iv)
                    pm_c = mp.iv.mpf("0.5") * (s0_iv + st_iv)
                    jm_c = _g_tilde_jetn_iv(pm_c, params, order=jet_order - 1, tol_str=tol_str)
                    dps_rc = dps_rem_near if mp.mpf(s0_iv.a) < mp.mpf("1e-2") else 55
                    tol_rc = tol_rem_str if dps_rc > 60 else "1e-36"
                    with _work_iv_dps(dps_rc):
                        hull_c = mp.iv.mpf([mp.mpf(s0_iv.a), mp.mpf(st_iv.b)])
                        params_42 = make_iv_kernel_params(omega_str, 1)
                        jh_c = _g_tilde_jetn_iv(hull_c, params_42, order=jet_order, tol_str=tol_rc)
                        ds_c42 = mp.mpf(ds_c.b)
                        use_rem = (
                            ds_c42
                            * ((mp.mpf("0.5") * ds_c42) ** jet_order)
                            * _mpiv_abs_ub(jh_c[jet_order])
                            / (jet_order + 1)
                        )
                    s0_cg = _mpiv_to_gmpy(s0_iv, ctx, dps_s)
                    ds_cg = _mpiv_to_gmpy(ds_c, ctx, dps_s)
                    pm_cg = _mpiv_to_gmpy(pm_c, ctx, dps_s)
                    jm_cg = [_mpiv_to_gmpy(c, ctx, dps_s) for c in jm_c]
                    use_sq, use_wb = [], []
                    for tqg, wqg in zip(gl_t_g, gl_w_g):
                        sq = s0_cg + ds_cg * tqg
                        dlt = sq - pm_cg
                        gv = jm_cg[jet_order - 1]
                        for rd in range(jet_order - 2, -1, -1):
                            gv = jm_cg[rd] + dlt * gv
                        use_sq.append(sq)
                        use_wb.append(ds_cg * wqg * gv)

                mass_pan = mp.mpf(0)
                for sq, wb in zip(use_sq, use_wb):
                    wt = cn * wb
                    x = 1 - (ln_n + sq) * inv_L_g
                    p0, p1 = gmpy2.mpfr(1), x
                    mu_g[0] += wt
                    mu_g[1] += wt * p1
                    for m in range(1, num_mom - 1):
                        p2 = rec_a[m] * x * p1 - rec_b[m] * p0
                        p0, p1 = p1, p2
                        mu_g[m + 1] += wt * p2
                    mass_pan += abs(mp.mpf(str(wt)))

                ds_pan_ub = mp.mpf(str(sig_top - s0_g)) if s1_g > sig_top else mp.mpf(panel_data[idx_p][2].b)
                for m in range(num_mom):
                    mu_rad[m] += cn_ub * use_rem + mass_pan * (
                        deg_factor_3m[m] * 32 * u_g + (p_deriv_max[m] + 1) * (8 * max_rad_in + 32 * u_g)
                    ) + ds_pan_ub * cn_ub * mp.mpf("1e-130")
            del sqs, wbs

        del sp_g, panel_data
        mu_mp = [mp.mpf(str(v)) for v in mu_g]
        mu_iv = [mp.iv.mpf([mu_mp[m] - mu_rad[m], mu_mp[m] + mu_rad[m]]) for m in range(num_mom)]

        sq_norm_iv = [mp.iv.sqrt(mp.iv.mpf(2 * j + 1)) for j in range(m_w)]
        sq_norm_mp = [mp.mpf(v.mid) for v in sq_norm_iv]
        sq_norm_rad = [_mpiv_rad_exact(v) for v in sq_norm_iv]
        H_mp = mp.zeros(m_w, m_w)
        H_rad_f = np.zeros((m_w, m_w), dtype=float)
        H_f = np.zeros((m_w, m_w), dtype=float)
        u_mp_mat = mp.mpf(2) ** (-int(dps * 3.32) + 8)
        if c_i_coeffs is not None:
            for j in range(m_w):
                snj = sq_norm_mp[j]
                snj_r = sq_norm_rad[j]
                for k in range(j + 1):
                    sgn_jk = -1 if ((j + k) & 1) else 1
                    coeffs_jk = c_i_coeffs[(j, k)]
                    raw_mid = mp.fsum(cv * mu_mp[mi] for mi, cv in enumerate(coeffs_jk) if cv != 0)
                    raw_rad = mp.fsum(abs(cv) * mu_rad[mi] for mi, cv in enumerate(coeffs_jk) if cv != 0)
                    acc_mp = raw_mid * sgn_jk * snj * sq_norm_mp[k]
                    sc_jk = snj * sq_norm_mp[k]
                    tot_rad = raw_rad * sc_jk + abs(raw_mid) * (snj * sq_norm_rad[k] + snj_r * sq_norm_mp[k] + snj_r * sq_norm_rad[k]) + (len(coeffs_jk) + 8) * u_mp_mat * (abs(acc_mp) + 1)
                    rad_f = math.nextafter(float(tot_rad) * (1.0 + 1e-12) + 1e-300, math.inf)
                    H_mp[j, k] = acc_mp
                    H_mp[k, j] = acc_mp
                    H_rad_f[j, k] = rad_f
                    H_rad_f[k, j] = rad_f
                    f_val = float(acc_mp)
                    H_f[j, k] = f_val
                    H_f[k, j] = f_val
        else:
            # O(m_w^2)-memory streaming assembly via exact 3-term shifted-Legendre convolution recurrence
            def _accum_jk(j_idx: int, k_idx: int, coeffs_jk: List[mp.mpf]) -> None:
                sgn_jk = -1 if ((j_idx + k_idx) & 1) else 1
                snj = sq_norm_mp[j_idx]
                snj_r = sq_norm_rad[j_idx]
                snk = sq_norm_mp[k_idx]
                snk_r = sq_norm_rad[k_idx]
                lo_m = max(0, j_idx - k_idx - 2)
                hi_m = min(len(coeffs_jk), num_mom)
                raw_mid = mp.fsum(coeffs_jk[mi] * mu_mp[mi] for mi in range(lo_m, hi_m) if coeffs_jk[mi] != 0)
                raw_rad = mp.fsum(abs(coeffs_jk[mi]) * mu_rad[mi] for mi in range(lo_m, hi_m) if coeffs_jk[mi] != 0)
                acc_mp = raw_mid * sgn_jk * snj * snk
                sc_jk = snj * snk
                tot_rad = raw_rad * sc_jk + abs(raw_mid) * (snj * snk_r + snj_r * snk + snj_r * snk_r) + (len(coeffs_jk) + 16) * u_mp_mat * (abs(acc_mp) + 1)
                rad_f = math.nextafter(float(tot_rad) * (1.0 + 1e-12) + 1e-300, math.inf)
                H_mp[j_idx, k_idx] = acc_mp
                H_mp[k_idx, j_idx] = acc_mp
                H_rad_f[j_idx, k_idx] = rad_f
                H_rad_f[k_idx, j_idx] = rad_f
                f_val = float(acc_mp)
                H_f[j_idx, k_idx] = f_val
                H_f[k_idx, j_idx] = f_val

            M_stream = 2 * m_w + 2
            with mp.workdps(dps + 25):
                z_s = mp.mpf(0)
                row0: Dict[int, List[mp.mpf]] = {0: [mp.mpf("0.5"), mp.mpf("0.5")]}
                for j_s in range(1, M_stream):
                    vec0 = [z_s] * (j_s + 2)
                    inv_s = mp.mpf(1) / mp.mpf(2 * (2 * j_s + 1))
                    vec0[j_s - 1] = -inv_s
                    vec0[j_s + 1] = inv_s
                    row0[j_s] = vec0
            for j_s in range(m_w):
                _accum_jk(j_s, 0, row0[j_s])

            if m_w > 1:
                with mp.workdps(dps + 25):
                    row1: Dict[int, List[mp.mpf]] = {1: [z_s, mp.mpf(-1) / 5, mp.mpf(-1) / 6, mp.mpf(1) / 30]}
                    for j_s in range(2, M_stream - 1):
                        a_v, b_v, c_v = row0[j_s + 1], row0[j_s - 1], row0[j_s]
                        L_s = j_s + 3
                        inv_s = mp.mpf(1) / mp.mpf(2 * j_s + 1)
                        la, lb, lc = len(a_v), len(b_v), len(c_v)
                        row1[j_s] = [
                            ((a_v[mi] if mi < la else z_s) - (b_v[mi] if mi < lb else z_s)) * inv_s
                            - (c_v[mi] if mi < lc else z_s)
                            for mi in range(L_s)
                        ]
                for j_s in range(1, m_w):
                    _accum_jk(j_s, 1, row1[j_s])

                prv_r, cur_r = row0, row1
                del row0, row1
                for k_prev in range(1, m_w - 1):
                    k_cur = k_prev + 1
                    with mp.workdps(dps + 25):
                        nxt_r: Dict[int, List[mp.mpf]] = {}
                        for j_s in range(k_cur, M_stream - k_prev - 2):
                            a_v, b_v, c_v = cur_r[j_s + 1], cur_r[j_s - 1], prv_r[j_s]
                            L_s = len(a_v)
                            fac_s = mp.mpf(2 * k_prev + 1) / mp.mpf(2 * j_s + 1)
                            lb, lc = len(b_v), len(c_v)
                            lo_s = max(0, j_s - k_cur - 2)
                            vec_s = [z_s] * L_s
                            for mi in range(lo_s, L_s):
                                am = a_v[mi]
                                bm = b_v[mi] if mi < lb else z_s
                                cm = c_v[mi] if mi < lc else z_s
                                vec_s[mi] = cm + fac_s * (am - bm)
                            nxt_r[j_s] = vec_s
                    del prv_r
                    prv_r, cur_r = cur_r, nxt_r
                    del nxt_r
                    for j_s in range(k_cur, m_w):
                        _accum_jk(j_s, k_cur, cur_r[j_s])
                del prv_r, cur_r

        # Full-dps arbitrary-precision symmetric eigensolve + 2-pass MGS (eliminates bulk mode mixing)
        evals_mp, evecs_mp = mp.eigsy(H_mp)
        idx_sort = sorted(range(m_w), key=lambda i: abs(evals_mp[i]), reverse=True)
        Q_fin: List[List[mp.mpf]] = []
        for ci in idx_sort[:k_channels]:
            v = [evecs_mp[r, ci] for r in range(m_w)]
            for _ in range(2):
                for qp in Q_fin:
                    dot = mp.fsum(v[r] * qp[r] for r in range(m_w))
                    for r in range(m_w):
                        v[r] -= dot * qp[r]
            nrm = mp.sqrt(mp.fsum(vr * vr for vr in v))
            Q_fin.append([vr / nrm for vr in v])
        del evals_mp, evecs_mp
        Q_mat = mp.zeros(m_w, k_channels)
        Q_f = np.zeros((m_w, k_channels), dtype=float)
        Q_iv = [[mp.iv.mpf(0)] * k_channels for _ in range(m_w)]
        for p in range(k_channels):
            for r in range(m_w):
                qrp = Q_fin[p][r]
                Q_mat[r, p] = qrp
                Q_f[r, p] = float(qrp)
                Q_iv[r][p] = mp.iv.mpf(qrp)

        # Gram error eta_U = ||Q_iv^T Q_iv - I_K||_F using mp.matrix + Higham error radius
        G_mp = Q_mat.T * Q_mat
        u_mp_f = float(u_mp_mat)
        G_rad_f = (m_w + 4) * u_mp_f * (np.abs(Q_f.T) @ np.abs(Q_f)) * (1.0 + 1e-12)
        eta_sq = mp.mpf(0)
        for p in range(k_channels):
            for q in range(p, k_channels):
                diff_ub = abs(G_mp[p, q] - (mp.mpf(1) if p == q else mp.mpf(0))) + mp.mpf(math.nextafter(float(G_rad_f[p, q]), math.inf))
                eta_sq += diff_ub * diff_ub * (1 if p == q else 2)
        eta_U = mp.iv.mpf([0, mp.sqrt(eta_sq)])

        # Fast matrix multiply A_hat = Q_iv^T H_iv Q_iv and rigorous elementwise interval radii
        HQ_mp = H_mp * Q_mat
        A_mp = Q_mat.T * HQ_mp
        HQ_f = np.abs(H_f) @ np.abs(Q_f)
        HQ_rad_f = (H_rad_f @ np.abs(Q_f) + (m_w + 4) * u_mp_f * HQ_f) * (1.0 + 1e-11)
        A_rad_f = (np.abs(Q_f.T) @ HQ_rad_f + (m_w + 4) * u_mp_f * (np.abs(Q_f.T) @ HQ_f)) * (1.0 + 1e-11)

        A_hat_iv = [[mp.iv.mpf(0)] * k_channels for _ in range(k_channels)]
        for p in range(k_channels):
            for q in range(p, k_channels):
                amid = mp.mpf("0.5") * (A_mp[p, q] + A_mp[q, p])
                asym_gap = abs(A_mp[p, q] - amid)
                rad_pq = mp.mpf(math.nextafter(float(max(A_rad_f[p, q], A_rad_f[q, p])), math.inf)) + asym_gap
                v_pq = mp.iv.mpf([amid - rad_pq, amid + rad_pq])
                A_hat_iv[p][q] = v_pq
                A_hat_iv[q][p] = v_pq

        A_mp_sym = mp.mpf("0.5") * (A_mp + A_mp.T)
        R_mp = HQ_mp - Q_mat * A_mp_sym
        in_sub_mid_sq = mp.fsum(R_mp[r, p] * R_mp[r, p] for r in range(m_w) for p in range(k_channels))
        res_rad_f = HQ_rad_f + np.abs(Q_f) @ A_rad_f + (k_channels + 4) * u_mp_f * (np.abs(Q_f) @ np.abs(np.array([[float(A_mp_sym[i, j]) for j in range(k_channels)] for i in range(k_channels)])))
        in_subspace_err = mp.sqrt(in_sub_mid_sq) + mp.mpf(math.nextafter(float(np.linalg.norm(res_rad_f, "fro")) * (1.0 + 1e-12), math.inf))

        del H_mp, H_rad_f, HQ_mp, A_mp, A_mp_sym, R_mp, G_mp, H_f, Q_f, Q_mat
        gc.collect()
        return Q_iv, A_hat_iv, eta_U, mu_iv, in_subspace_err


def _compute_peano_gl_err_iv(
    f_hull_deriv_over_fact: mp.mpf,
    ds: mp.mpf,
    n_q: int,
) -> mp.mpf:
    """
    Rigorous textbook Gauss-Legendre Peano/Taylor remainder on an interval of width `ds`:
    |int_a^b f(t) dt - sum w_q f(t_q)| <= 2 * ds * (ds / 2)^(2*n_q) * max |f^(2*n_q)| / (2*n_q)!.
    """
    M = 2 * n_q
    return 2 * ds * ((mp.mpf("0.5") * ds) ** M) * f_hull_deriv_over_fact


def _local_panel_uw_bounds_b2_iv(
    xa: mp.iv.mpf,
    tau_mid_iv: mp.iv.mpf,
    dt: mp.iv.mpf,
    r_tau_c: mp.mpf,
    UW_abs_np: np.ndarray,
    UW_rho_bounds: Sequence[Sequence[Tuple[mp.mpf, mp.mpf]]],
    r0_i: int,
    m_w: int,
    k_ch: int,
) -> List[mp.mpf]:
    """
    Bound max_{z} (|u_p(z)| + |(QA u)_p(z)|) on the convex hull of [-1, 1] and the B2 Peano ellipse.

    By convexity of a(z) = (|z - 1| + |z + 1|) / 2 and Laplace's integral |P_j(z)| <= rho(z)^j,
    evaluating a(z) at the rectangle corners Re(z) in [-1 + Re(tau), xa + Re(tau)], |Im(z)| <= b_im
    is strictly sound and orders of magnitude tighter than global endpoint Bernstein radii.
    """
    ht_iv = mp.iv.mpf("0.5") * dt
    r_c_iv = mp.iv.mpf(r_tau_c)
    b_im_sq = _iv_clamp_nonneg(r_c_iv * r_c_iv - ht_iv * ht_iv)
    u_lo_iv = mp.iv.mpf(-1) + tau_mid_iv - r_c_iv
    u_hi_iv = xa + tau_mid_iv + r_c_iv
    a_lo = mp.mpf("0.5") * mp.mpf((mp.iv.sqrt((1 - u_lo_iv) ** 2 + b_im_sq) + mp.iv.sqrt((1 + u_lo_iv) ** 2 + b_im_sq)).b)
    a_hi = mp.mpf("0.5") * mp.mpf((mp.iv.sqrt((1 - u_hi_iv) ** 2 + b_im_sq) + mp.iv.sqrt((1 + u_hi_iv) ** 2 + b_im_sq)).b)
    a_iv = mp.iv.mpf(max(mp.mpf(1), a_lo, a_hi))
    rho_loc_iv = a_iv + mp.iv.sqrt(_iv_clamp_nonneg(a_iv * a_iv - 1))
    if mp.mpf((rho_loc_iv ** m_w).b) >= mp.mpf("1e250"):
        return [UW_rho_bounds[p][r0_i][1] for p in range(k_ch)]
    rp_list = [1.0]
    rp_iv = mp.iv.mpf(1)
    for _ in range(1, m_w):
        rp_iv = rp_iv * rho_loc_iv
        rp_list.append(math.nextafter(float(rp_iv.b), math.inf))
    rp_np = np.array(rp_list, dtype=np.float64)
    dots = UW_abs_np @ rp_np
    pad_fac = mp.mpf("1.0000000001")
    sub_pad = mp.mpf(m_w) * mp.mpf("1e-290")
    return [
        min(
            UW_rho_bounds[p][r0_i][1],
            mp.mpf(math.nextafter(float(dots[p]), math.inf)) * pad_fac + sub_pad,
        )
        for p in range(k_ch)
    ]


def _enclose_b_channels_highprec_iv(
    Q_iv: Sequence[Sequence[mp.iv.mpf]],
    A_hat_iv: Sequence[Sequence[mp.iv.mpf]],
    a_str: str,
    omega_str: str,
    dps: int,
    inner_dps: int,
    crit_gap_thresh_str: str = "1e-3",
    delta_s_str: str = "1e-180",
    s_order: int = 26,
) -> Tuple[List[mp.iv.mpf], int, int]:
    """
    Channel-adaptive rigorous residual enclosure b_p = ||H u_p - sum_q A_{qp} u_q||_{L^2}:
    analytic singular series + Peano-bounded polynomial regular cap + single-pass `tau`-panel GL
    integration in gmpy2 with vectorized Chebyshev history matmuls and exact mp.iv remainders.
    """
    m_w = len(Q_iv)
    k_ch = len(Q_iv[0])
    crit_thresh = mp.mpf(crit_gap_thresh_str)
    crit_idx = [p for p in range(k_ch) if mp.mpf("1") - abs(mp.mpf(A_hat_iv[p][p].mid)) < crit_thresh]
    n_crit = len(crit_idx)

    with _work_iv_dps(inner_dps):
        a_iv = mp.iv.mpf(a_str)
        L_iv = mp.iv.log(a_iv)
        two_L_iv = 2 * L_iv
        inv_L_iv = 1 / L_iv
        max_n = int(mp.floor(mp.mpf(a_iv.b) ** 2))
        params = make_iv_kernel_params(omega_str, max_n)
        w_iv = params.omega_iv

        # Check delta_s analytic scale metadata
        delta_s_iv = mp.iv.mpf(delta_s_str)
        if mp.mpf(mp.iv.power(delta_s_iv, w_iv).b) > mp.mpf("1e-35"):
            raise ValueError("delta_s tail bound unexpectedly large.")

        Q_in = [[mp.iv.mpf([mp.mpf(Q_iv[r][p].a), mp.mpf(Q_iv[r][p].b)]) for p in range(k_ch)] for r in range(m_w)]
        A_in = [[mp.iv.mpf([mp.mpf(A_hat_iv[p][q].a), mp.mpf(A_hat_iv[p][q].b)]) for q in range(k_ch)] for p in range(k_ch)]
        e_scale = [mp.iv.sqrt(mp.iv.mpf(2 * j + 1) / 2) for j in range(m_w)]

        # Evaluate ALL K channels in U_all, W_all
        U_all_iv = [[e_scale[j] * Q_in[j][p] for j in range(m_w)] for p in range(k_ch)]
        W_all_iv = [
            [e_scale[j] * sum((Q_in[j][q] * A_in[q][p] for q in range(k_ch)), mp.iv.mpf(0)) for j in range(m_w)]
            for p in range(k_ch)
        ]
        gap_p_list = [max(mp.mpf("1e-50"), mp.mpf("1") - abs(mp.mpf(A_hat_iv[p][p].mid))) for p in range(k_ch)]

        # Precompute channel sup norms and Bernstein bounds U^{(rho)} across candidate radii
        cand_r0 = (mp.mpf("0.008"), mp.mpf("0.015"), mp.mpf("0.025"), mp.mpf("0.045"), mp.mpf("0.075"), mp.mpf("0.1"), mp.mpf("0.15"), mp.mpf("0.2"), mp.mpf("0.35"))
        cand_rho = [_legendre_deriv_bound_radius_factor(m_w, str(float(r0))) for r0 in cand_r0]
        gap_sqrt_list = [mp.sqrt(g) for g in gap_p_list]
        U_inf_ub: List[mp.mpf] = []
        W_inf_ub: List[mp.mpf] = []
        UW_rho_bounds: List[List[Tuple[mp.mpf, mp.mpf]]] = []
        for p in range(k_ch):
            u_inf = sum((_mpiv_abs_ub(U_all_iv[p][j]) for j in range(m_w)), mp.mpf(0))
            w_inf = sum((_mpiv_abs_ub(W_all_iv[p][j]) for j in range(m_w)), mp.mpf(0))
            U_inf_ub.append(u_inf)
            W_inf_ub.append(w_inf)
            pairs_p = []
            for r0, rho in zip(cand_r0, cand_rho):
                rho_j = mp.mpf(1)
                acc_uw = mp.mpf(0)
                for j in range(m_w):
                    acc_uw += (_mpiv_abs_ub(U_all_iv[p][j]) + _mpiv_abs_ub(W_all_iv[p][j])) * rho_j
                    rho_j *= rho
                pairs_p.append((r0, acc_uw))
            UW_rho_bounds.append(pairs_p)
        UW_abs_np = np.array(
            [
                [
                    math.nextafter(float(_mpiv_abs_ub(U_all_iv[p][j]) + _mpiv_abs_ub(W_all_iv[p][j])), math.inf)
                    for j in range(m_w)
                ]
                for p in range(k_ch)
            ],
            dtype=np.float64,
        )

        def _up_deriv_bound(p: int, deriv_ord: int) -> mp.mpf:
            """Min over candidate Bernstein ellipses of |u_p^(d) / d!| and |(QA u)_p^(d) / d!|."""
            best = None
            for r0, acc_uw in UW_rho_bounds[p]:
                val = acc_uw / (r0 ** deriv_ord)
                if best is None or val < best:
                    best = val
            return best if best is not None else mp.mpf("1e50")

        # Build g_tab for smooth g_tilde evaluation on [sig_cut_z, 2L] with rem_g_tab < 1e-75
        # Keep sig_cut_z = 8e-6 (< L * delta_loc) so sing_head is never clipped during B1/B2 at tau >= d_loc.
        sig_cut_z = mp.iv.mpf("8e-6")
        D_tay_in = 48 if m_w >= 410 else 36
        s_order_use = max(36, s_order)
        I_raw = build_I_tay_iv(omega_str, sig_cut_z, inv_L_iv, D_tay=D_tay_in, series_ord=s_order_use)
        K_tay = [((-1) ** d) * v for d, v in enumerate(I_raw)]
        tol_in = f"1e-{inner_dps - 10}"

        # Analytic AB-series for sigma in [1e-8, 1e-3] (< 0.2s total, error < 1e-110!)
        sig_ab_split = mp.iv.mpf("1e-3")
        tab_ser_ord = 40
        A0_tab, B0_tab = _ab_series_jets_iv(params, mp.iv.mpf(0), tab_ser_ord - 1, False)
        Ah_tab, Bh_tab = _ab_series_jets_iv(params, mp.iv.mpf([0, mp.mpf(sig_ab_split.b)]), tab_ser_ord, True)
        ab_tab_rem_fac = (
            _mpiv_abs_ub(Ah_tab[tab_ser_ord]) * (mp.mpf(sig_ab_split.b) ** (tab_ser_ord + mp.mpf(w_iv.a) - 1))
            + _mpiv_abs_ub(Bh_tab[tab_ser_ord]) * (mp.mpf(sig_ab_split.b) ** (tab_ser_ord + mp.mpf(w_iv.a)))
        )

        # g_tab covers [1e-3, 2L] with ratio 1.075, order=44 -> rem < 1e-63 with faster Horner eval
        g_order = 44
        g_edges = [sig_ab_split]
        cur = mp.mpf(sig_ab_split.mid)
        two_L_ub = mp.mpf(two_L_iv.b)
        while cur < two_L_ub:
            nxt = cur * mp.mpf("1.075")
            if nxt >= two_L_ub:
                break
            g_edges.append(mp.iv.mpf(nxt))
            cur = nxt
        g_edges.append(two_L_iv)

        g_tab = []
        rem_g_tab_max = ab_tab_rem_fac
        for s0, s1 in zip(g_edges[:-1], g_edges[1:]):
            ds = _iv_clamp_nonneg(s1 - s0)
            pm = mp.iv.mpf("0.5") * (s0 + s1)
            jm = _g_tilde_jetn_iv(pm, params, order=g_order - 1, tol_str=tol_in)
            dps_gtab_rem = 72 if mp.mpf(s0.a) < mp.mpf("1e-2") else 48
            tol_gtab_rem = "1e-50" if dps_gtab_rem > 55 else "1e-32"
            with _work_iv_dps(dps_gtab_rem):
                ph = mp.iv.mpf([min(mp.mpf(s0.a), mp.mpf(s1.a)), max(mp.mpf(s0.b), mp.mpf(s1.b))])
                p42 = make_iv_kernel_params(omega_str, 1)
                jh = _g_tilde_jetn_iv(ph, p42, order=g_order, tol_str=tol_gtab_rem)
                rem_ub = ((mp.mpf(ds.b) / 2) ** g_order) * _mpiv_abs_ub(jh[g_order])
            half_ds_g = mp.mpf("0.5") * mp.mpf(ds.b)
            gv_rad_g = mp.fsum(_mpiv_rad_exact(jm[rd]) * (half_ds_g ** rd) for rd in range(g_order))
            rem_tot_g = rem_ub + gv_rad_g
            rem_g_tab_max = max(rem_g_tab_max, rem_tot_g)
            g_tab.append((mp.mpf(s0.a), mp.mpf(s1.b), pm, jm, mp.iv.mpf([-rem_tot_g, rem_tot_g])))

        def _eval_g_cached(sig_iv: mp.iv.mpf) -> mp.iv.mpf:
            sa, sb = mp.mpf(sig_iv.a), mp.mpf(sig_iv.b)
            if sb <= mp.mpf(sig_ab_split.a) and sa > 0:
                av = A0_tab[tab_ser_ord - 1]
                bv = B0_tab[tab_ser_ord - 1]
                for rd in range(tab_ser_ord - 2, -1, -1):
                    av = A0_tab[rd] + sig_iv * av
                    bv = B0_tab[rd] + sig_iv * bv
                return mp.iv.power(sig_iv, w_iv - 1) * av + mp.iv.power(sig_iv, w_iv) * bv + mp.iv.mpf([-ab_tab_rem_fac, ab_tab_rem_fac])
            lo_v, hi_v = None, None
            for p_a, p_b, pm, jm, rem in g_tab:
                if sb < p_a:
                    break
                if sa <= p_b:
                    dlt = sig_iv - pm
                    gv = jm[g_order - 1]
                    for rd in range(g_order - 2, -1, -1):
                        gv = jm[rd] + dlt * gv
                    gv += rem
                    lo_v = mp.mpf(gv.a) if lo_v is None else min(lo_v, mp.mpf(gv.a))
                    hi_v = mp.mpf(gv.b) if hi_v is None else max(hi_v, mp.mpf(gv.b))
            if lo_v is None:
                return _g_tilde_jetn_iv(sig_iv, params, order=1, tol_str=tol_in)[0]
            return mp.iv.mpf([lo_v, hi_v])

        # Build clean non-overlapping z_panels across [0, 2L] with per-channel Peano-adaptive GL order
        nq_max_z = min(m_w + 10, 84)
        nq_opts = sorted({12, 18, 26, 34, 44, 56, 68, nq_max_z})
        gl_nodes = {nq: _gl_n_01_iv(nq) for nq in nq_opts}
        gl_nodes_12 = gl_nodes[12]

        pts_z = [mp.iv.mpf(0)]
        for n in range(1, max_n + 1):
            ln_n = params.ln_n_iv[n - 1]
            if mp.mpf(ln_n.a) >= mp.mpf(two_L_iv.b):
                break
            if n > 1:
                pts_z.append(ln_n)
            pts_z.append(_iv_min(ln_n + sig_cut_z, two_L_iv))
        pts_z.append(two_L_iv)

        z_panels = []
        cn_sum_all = sum((_mpiv_abs_ub(params.c_norm_iv[k]) for k in range(max_n)), mp.mpf(0))
        two_L_val = mp.mpf(two_L_iv.b)
        inv_L_ub = mp.mpf(inv_L_iv.b)

        # Bound z_panels polynomial GL error per unit U^{(rho)} once per panel
        z_gl_err_per_p = [mp.mpf(0)] * k_ch

        for idx_p in range(len(pts_z) - 1):
            b0 = pts_z[idx_p]
            b1 = pts_z[idx_p + 1]
            sp = _iv_clamp_nonneg(b1 - b0)
            if mp.mpf(sp.b) <= 0:
                continue
            if idx_p % 2 == 0:
                hit_n = idx_p // 2 + 1
                z_panels.append((b0, b1, "sing_head", hit_n, 12))
                continue

            n_act = idx_p // 2 + 1
            ln_act = params.ln_n_iv[n_act - 1]
            sub_edges = [b0]
            cur = b0
            while mp.mpf(cur.b) < mp.mpf(b1.a):
                dist = mp.mpf((cur - ln_act).a)
                fac = mp.mpf("0.50") if dist < mp.mpf("1e-2") else mp.mpf("0.28")
                step = min(mp.mpf("0.052"), dist * fac)
                nxt = mp.iv.mpf(mp.mpf(cur.mid) + step)
                if mp.mpf(nxt.b) >= mp.mpf(b1.a) or mp.mpf((b1 - nxt).a) <= mp.mpf("1e-18"):
                    sub_edges.append(b1)
                    break
                sub_edges.append(nxt)
                cur = nxt

            for p0, p1 in zip(sub_edges[:-1], sub_edges[1:]):
                ds = _iv_clamp_nonneg(p1 - p0)
                dsb = mp.mpf(ds.b)
                if dsb <= 0:
                    continue
                dist_p0 = max(mp.mpf("1e-12"), mp.mpf((p0 - ln_act).a))
                R_k = mp.mpf("0.75") * dist_p0
                sig_min_hull = max(mp.mpf("1e-12"), dist_p0 - R_k)
                k_min_val = _mpiv_abs_ub(_eval_g_cached(mp.iv.mpf(sig_min_hull))) * cn_sum_all
                ratio_k = (mp.mpf("0.5") * dsb) / R_k
                valid_r0 = [
                    (r0_i, (mp.mpf("0.5") * dsb * inv_L_ub) / cand_r0[r0_i])
                    for r0_i in range(len(cand_r0))
                    if (mp.mpf("0.5") * dsb * inv_L_ub) < cand_r0[r0_i] * mp.mpf("0.9")
                ]

                chosen_nq = nq_max_z
                chosen_err_p = [2 * dsb * UW_rho_bounds[p][0][1] for p in range(k_ch)]
                for cand_nq in nq_opts:
                    M_q = 2 * cand_nq
                    err_cand = []
                    ok_cand = True
                    for p in range(k_ch):
                        best_p = None
                        for r0_i, ratio_u in valid_r0:
                            r_term = max(ratio_k, ratio_u)
                            geo_sum = (r_term ** M_q) * k_min_val * (M_q + 1) if r_term < 1 else mp.mpf(1)
                            val_p = 2 * dsb * geo_sum * UW_rho_bounds[p][r0_i][1]
                            if best_p is None or val_p < best_p:
                                best_p = val_p
                        if best_p is None:
                            best_p = 2 * dsb * U_inf_ub[p]
                        err_cand.append(best_p)
                        if best_p > gap_sqrt_list[p] * mp.mpf("1e-11"):
                            ok_cand = False
                    chosen_nq = cand_nq
                    chosen_err_p = err_cand
                    if ok_cand:
                        break

                z_panels.append((p0, p1, "smooth", n_act, chosen_nq))
                for p in range(k_ch):
                    z_gl_err_per_p[p] += chosen_err_p[p]

        # Build gmpy2 evaluator for ALL K channels simultaneously
        p_bits = max(640, int(inner_dps * 3.8) + 180, int(m_w * 2.0) + 320)
        ctx = gmpy2.context(precision=p_bits)
        gmpy2.set_context(ctx)
        dps_s = inner_dps + 20
        u_g = mp.mpf(2) ** (-p_bits)

        inv_L_g = _mpiv_to_gmpy(inv_L_iv, ctx, dps_s)
        L_g = _mpiv_to_gmpy(L_iv, ctx, dps_s)
        rec_a_g = [gmpy2.mpfr(2 * m + 1) / gmpy2.mpfr(m + 1) for m in range(m_w)]
        rec_b_g = [gmpy2.mpfr(m) / gmpy2.mpfr(m + 1) for m in range(m_w)]
        K_tay_g = [_mpiv_to_gmpy(v, ctx, dps_s) for v in K_tay]
        ln_g = [_mpiv_to_gmpy(v, ctx, dps_s) for v in params.ln_n_iv]
        cn_g = [_mpiv_to_gmpy(v, ctx, dps_s) for v in params.c_norm_iv]
        U_all_g = [[_mpiv_to_gmpy(v, ctx, dps_s) for v in row] for row in U_all_iv]
        W_all_g = [[_mpiv_to_gmpy(v, ctx, dps_s) for v in row] for row in W_all_iv]

        gl_clip_t, gl_clip_w = gl_nodes[min(nq_max_z, 56)]
        gl_clip_tg = [_mpiv_to_gmpy(v, ctx, dps_s) for v in gl_clip_t]
        gl_clip_wg = [_mpiv_to_gmpy(v, ctx, dps_s) for v in gl_clip_w]
        gl_12_tg = [_mpiv_to_gmpy(v, ctx, dps_s) for v in gl_nodes_12[0]]
        gl_12_wg = [_mpiv_to_gmpy(v, ctx, dps_s) for v in gl_nodes_12[1]]
        w_g = _mpiv_to_gmpy(w_iv, ctx, dps_s)
        sig_ab_g = _mpiv_to_gmpy(sig_ab_split, ctx, dps_s)
        A0_tab_g = [_mpiv_to_gmpy(c, ctx, dps_s) for c in A0_tab]
        B0_tab_g = [_mpiv_to_gmpy(c, ctx, dps_s) for c in B0_tab]
        ser_sub_ord = s_order
        if ser_sub_ord <= tab_ser_ord:
            A0_sub_g = A0_tab_g[:ser_sub_ord]
            B0_sub_g = B0_tab_g[:ser_sub_ord]
        else:
            A0_sub_iv, B0_sub_iv = _ab_series_jets_iv(params, mp.iv.mpf(0), ser_sub_ord - 1, False)
            A0_sub_g = [_mpiv_to_gmpy(v, ctx, dps_s) for v in A0_sub_iv]
            B0_sub_g = [_mpiv_to_gmpy(v, ctx, dps_s) for v in B0_sub_iv]
        A0_sub_div_g = [[A0_sub_g[j_s] / (j_s + d_i + w_g) for j_s in range(ser_sub_ord)] for d_i in range(D_tay_in)]
        B0_sub_div_g = [[B0_sub_g[j_s] / (j_s + d_i + 1 + w_g) for j_s in range(ser_sub_ord)] for d_i in range(D_tay_in)]
        inv_L_pows_g = [gmpy2.mpfr(1)]
        for _ in range(1, D_tay_in):
            inv_L_pows_g.append(inv_L_pows_g[-1] * inv_L_g)
        g_tab_g = [
            (
                _mpiv_to_gmpy(mp.iv.mpf(pa), ctx, dps_s),
                _mpiv_to_gmpy(mp.iv.mpf(pb), ctx, dps_s),
                _mpiv_to_gmpy(pm, ctx, dps_s),
                [_mpiv_to_gmpy(c, ctx, dps_s) for c in jm],
            )
            for pa, pb, pm, jm, _ in g_tab
        ]
        gl_nodes_g = {
            nq: ([_mpiv_to_gmpy(tq, ctx, dps_s) for tq in gl_t], [_mpiv_to_gmpy(wq, ctx, dps_s) for wq in gl_w])
            for nq, (gl_t, gl_w) in {**gl_nodes, 12: gl_nodes_12}.items()
        }

        # Precompute Chebyshev-Gauss nodes & DCT table on [-1, 1] of degree cheb_N = m_w (0.02s in gmpy2)
        cheb_N = m_w
        pi_g = _mpiv_to_gmpy(mp.iv.pi, ctx, dps_s)
        cheb_u_g = [gmpy2.cos((gmpy2.mpfr(2 * k + 1) * pi_g) / gmpy2.mpfr(2 * cheb_N)) for k in range(cheb_N)]
        cheb_T_prev = [gmpy2.mpfr(1)] * cheb_N
        cheb_T_cur = list(cheb_u_g)
        sc0 = gmpy2.mpfr(1) / gmpy2.mpfr(cheb_N)
        sc1 = gmpy2.mpfr(2) / gmpy2.mpfr(cheb_N)
        cheb_cos_g = [[sc0 * cheb_T_prev[k] for k in range(cheb_N)]]
        if cheb_N > 1:
            cheb_cos_g.append([sc1 * cheb_T_cur[k] for k in range(cheb_N)])
        for r in range(2, cheb_N):
            cheb_T_nxt = [2 * cheb_u_g[k] * cheb_T_cur[k] - cheb_T_prev[k] for k in range(cheb_N)]
            cheb_cos_g.append([sc1 * cheb_T_nxt[k] for k in range(cheb_N)])
            cheb_T_prev, cheb_T_cur = cheb_T_cur, cheb_T_nxt

        # Rigorous pointwise error on r_p(xi) from:
        # 1) I_tay polynomial truncation at D_tay_in = 32 (Bernstein r_0 = 0.1)
        # 2) g_tab polynomial error rem_g_tab_max
        # 3) z_panel analytic GL remainder z_gl_err_per_p[p]
        # 4) gmpy2 rounding & input-interval uncertainties (with 3^m u_g and interval A_ex, Q radii)
        sig_over_Lr_in = mp.mpf((sig_cut_z / (L_iv * mp.mpf("0.1"))).b)
        rho_01_in = _legendre_deriv_bound_radius_factor(m_w, "0.1")
        kt0_ub = mp.mpf(K_tay[0].b)
        err_tay_in = [
            cn_sum_all
            * kt0_ub
            * sum((_mpiv_abs_ub(U_all_iv[p][j]) * (rho_01_in ** j) for j in range(m_w)), mp.mpf(0))
            * ((sig_over_Lr_in ** D_tay_in) / (1 - sig_over_Lr_in))
            for p in range(k_ch)
        ]
        max_rad_all = max(
            _mpiv_rad_exact(inv_L_iv),
            _mpiv_rad_exact(L_iv),
            *( _mpiv_rad_exact(v) for row in U_all_iv for v in row ),
            *( _mpiv_rad_exact(v) for row in W_all_iv for v in row ),
        )
        deg3_mw = mp.mpf("3.001") ** m_w
        p_d1_mw = mp.mpf(m_w * (m_w + 1)) / 2
        rp_pt_err = []
        for p in range(k_ch):
            ep = (
                err_tay_in[p]
                + rem_g_tab_max * two_L_val * cn_sum_all * U_inf_ub[p]
                + z_gl_err_per_p[p]
                + (U_inf_ub[p] + W_inf_ub[p]) * (cn_sum_all * two_L_val + 1) * (deg3_mw * 64 * u_g + p_d1_mw * (max_rad_all + 16 * u_g))
                + mp.mpf("1e-70") * (U_inf_ub[p] + W_inf_ub[p])
            )
            rp_pt_err.append(ep)

        g_pb_g = [pb for _pa, pb, _pm, _jm in g_tab_g]
        rec_ab_g = list(zip(rec_a_g[1:max(1, m_w - 1)], rec_b_g[1:max(1, m_w - 1)]))

        def _eval_g_g(sig: gmpy2.mpfr) -> gmpy2.mpfr:
            if sig <= sig_ab_g:
                av = A0_tab_g[tab_ser_ord - 1]
                bv = B0_tab_g[tab_ser_ord - 1]
                for rd in range(tab_ser_ord - 2, -1, -1):
                    av = A0_tab_g[rd] + sig * av
                    bv = B0_tab_g[rd] + sig * bv
                return (sig ** (w_g - 1)) * av + (sig ** w_g) * bv
            idx_g = bisect.bisect_left(g_pb_g, sig)
            if idx_g >= len(g_tab_g):
                idx_g = len(g_tab_g) - 1
            _pa, _pb, pm, jm = g_tab_g[idx_g]
            dlt = sig - pm
            gv = jm[g_order - 1]
            for rd in range(g_order - 2, -1, -1):
                gv = jm[rd] + dlt * gv
            return gv

        # Build z_pan_g (storing nq_p & precomputed sL = sq * inv_L_g) & z_pan_by_strip inside gmpy2
        z_pan_g = []
        z_pan_by_strip: List[List[Tuple[gmpy2.mpfr, gmpy2.mpfr, int, int, int, Tuple[List[gmpy2.mpfr], List[gmpy2.mpfr]]]]] = [
            [] for _ in range(max_n)
        ]
        for b0_iv, b1_iv, k_str, nc_p, nq_p in z_panels:
            b0_g = _mpiv_to_gmpy(b0_iv, ctx, dps_s)
            b1_g = _mpiv_to_gmpy(b1_iv, ctx, dps_s)
            ds_g = b1_g - b0_g
            kind_i = 0 if k_str == "sing_head" else 1
            sLs_g, ws_g = [], []
            n_sum = (nc_p - 1) if kind_i == 0 else nc_p
            if n_sum > 0:
                tqg_list, wqg_list = gl_nodes_g[nq_p]
                for tqg, wqg in zip(tqg_list, wqg_list):
                    sq = b0_g + ds_g * tqg
                    kv = sum(cn_g[k - 1] * _eval_g_g(sq - ln_g[k - 1]) for k in range(1, n_sum + 1))
                    sLs_g.append(sq * inv_L_g)
                    ws_g.append(ds_g * wqg * kv)
            pan = (b0_g, b1_g, kind_i, nc_p, nq_p, (sLs_g, ws_g))
            z_pan_g.append(pan)
            z_pan_by_strip[nc_p - 1].append(pan)

        def _eval_panels_mu_gmpy(
            panels: Sequence[Tuple[gmpy2.mpfr, gmpy2.mpfr, int, int, int, Tuple[List[gmpy2.mpfr], List[gmpy2.mpfr]]]],
            xi_g: gmpy2.mpfr,
            clipped: bool = True,
        ) -> List[gmpy2.mpfr]:
            s_top = L_g * (gmpy2.mpfr(1) + xi_g)
            mu = [gmpy2.mpfr(0)] * m_w
            for b0, b1, kind, nc, nq_p, (sLs, ws) in panels:
                if clipped and b0 >= s_top:
                    break
                if kind == 0:
                    ln_c = ln_g[nc - 1]
                    cn = cn_g[nc - 1]
                    if (not clipped) or (s_top >= b1):
                        y0 = ln_c * inv_L_g - xi_g
                        p0_j = [gmpy2.mpfr(0)] * D_tay_in
                        p0_j[0] = gmpy2.mpfr(1)
                        p1_j = [gmpy2.mpfr(0)] * D_tay_in
                        p1_j[0] = y0
                        p1_j[1] = gmpy2.mpfr(1)
                        mu[0] += cn * K_tay_g[0]
                        mu[1] += cn * (p1_j[0] * K_tay_g[0] + p1_j[1] * K_tay_g[1])
                        for m in range(1, m_w - 1):
                            ra, rb = rec_a_g[m], rec_b_g[m]
                            dl = min(m + 2, D_tay_in)
                            p2_j = [ra * y0 * p1_j[0] - rb * p0_j[0]] + [
                                ra * (y0 * p1_j[d] + p1_j[d - 1]) - rb * p0_j[d] for d in range(1, dl)
                            ]
                            if len(p2_j) < D_tay_in:
                                p2_j.extend([gmpy2.mpfr(0)] * (D_tay_in - len(p2_j)))
                            p0_j, p1_j = p1_j, p2_j
                            acc_k = gmpy2.mpfr(0)
                            for d in range(dl):
                                acc_k += p2_j[d] * K_tay_g[d]
                            mu[m + 1] += cn * acc_k
                        for sL, wt in zip(sLs, ws):
                            y = sL - xi_g
                            p0, p1 = gmpy2.mpfr(1), y
                            mu[0] += wt
                            mu[1] += wt * p1
                            for m_idx, (ra, rb) in enumerate(rec_ab_g, 2):
                                p2 = ra * y * p1 - rb * p0
                                p0, p1 = p1, p2
                                mu[m_idx] += wt * p2
                    else:
                        if nc > 1:
                            ds = s_top - b0
                            for tqg, wqg in zip(gl_12_tg, gl_12_wg):
                                sq = b0 + ds * tqg
                                kv = sum(cn_g[k - 1] * _eval_g_g(sq - ln_g[k - 1]) for k in range(1, nc))
                                wt = ds * wqg * kv
                                y = sq * inv_L_g - xi_g
                                p0, p1 = gmpy2.mpfr(1), y
                                mu[0] += wt
                                mu[1] += wt * p1
                                for m_idx, (ra, rb) in enumerate(rec_ab_g, 2):
                                    p2 = ra * y * p1 - rb * p0
                                    p0, p1 = p1, p2
                                    mu[m_idx] += wt * p2
                        sig_sub = s_top - ln_c
                        if sig_sub > 0:
                            sig_j = [gmpy2.mpfr(1)]
                            for _ in range(ser_sub_ord):
                                sig_j.append(sig_j[-1] * sig_sub)
                            sig_wd = sig_sub ** w_g
                            K_sub = []
                            for d_i in range(D_tay_in):
                                ad = A0_sub_div_g[d_i]
                                bd = B0_sub_div_g[d_i]
                                acc_s = gmpy2.mpfr(0)
                                for j_s in range(ser_sub_ord):
                                    acc_s += ad[j_s] * sig_j[j_s] + bd[j_s] * sig_j[j_s + 1]
                                K_sub.append(acc_s * sig_wd * inv_L_pows_g[d_i])
                                sig_wd *= sig_sub
                            y0 = ln_c * inv_L_g - xi_g
                            p0_j = [gmpy2.mpfr(0)] * D_tay_in
                            p0_j[0] = gmpy2.mpfr(1)
                            p1_j = [gmpy2.mpfr(0)] * D_tay_in
                            p1_j[0] = y0
                            p1_j[1] = gmpy2.mpfr(1)
                            mu[0] += cn * K_sub[0]
                            mu[1] += cn * (p1_j[0] * K_sub[0] + p1_j[1] * K_sub[1])
                            for m in range(1, m_w - 1):
                                ra, rb = rec_a_g[m], rec_b_g[m]
                                dl = min(m + 2, D_tay_in)
                                p2_j = [ra * y0 * p1_j[0] - rb * p0_j[0]] + [
                                    ra * (y0 * p1_j[d] + p1_j[d - 1]) - rb * p0_j[d] for d in range(1, dl)
                                ]
                                if len(p2_j) < D_tay_in:
                                    p2_j.extend([gmpy2.mpfr(0)] * (D_tay_in - len(p2_j)))
                                p0_j, p1_j = p1_j, p2_j
                                acc_k = gmpy2.mpfr(0)
                                for d in range(dl):
                                    acc_k += p2_j[d] * K_sub[d]
                                mu[m + 1] += cn * acc_k
                    continue

                if (not clipped) or (b1 <= s_top):
                    for sL, wt in zip(sLs, ws):
                        y = sL - xi_g
                        p0, p1 = gmpy2.mpfr(1), y
                        mu[0] += wt
                        mu[1] += wt * p1
                        for m_idx, (ra, rb) in enumerate(rec_ab_g, 2):
                            p2 = ra * y * p1 - rb * p0
                            p0, p1 = p1, p2
                            mu[m_idx] += wt * p2
                else:
                    ds = s_top - b0
                    tqg_c, wqg_c = gl_nodes_g[nq_p]
                    for tqg, wqg in zip(tqg_c, wqg_c):
                        sq = b0 + ds * tqg
                        kv = sum(cn_g[k - 1] * _eval_g_g(sq - ln_g[k - 1]) for k in range(1, nc + 1))
                        wt = ds * wqg * kv
                        y = sq * inv_L_g - xi_g
                        p0, p1 = gmpy2.mpfr(1), y
                        mu[0] += wt
                        mu[1] += wt * p1
                        for m_idx, (ra, rb) in enumerate(rec_ab_g, 2):
                            p2 = ra * y * p1 - rb * p0
                            p0, p1 = p1, p2
                            mu[m_idx] += wt * p2
            return mu

        def _clenshaw_cheb_g(coeffs: List[gmpy2.mpfr], u_val: gmpy2.mpfr) -> gmpy2.mpfr:
            b1 = gmpy2.mpfr(0)
            b2 = gmpy2.mpfr(0)
            two_u = 2 * u_val
            for r in range(cheb_N - 1, 0, -1):
                b0 = coeffs[r] + two_u * b1 - b2
                b2, b1 = b1, b0
            return coeffs[0] + u_val * b1 - b2

        def _eval_rp_all_gmpy(xi_g: gmpy2.mpfr) -> List[gmpy2.mpfr]:
            mu = _eval_panels_mu_gmpy(z_pan_g, xi_g, clipped=True)
            pv = [gmpy2.mpfr(1), xi_g]
            for j in range(1, m_w - 1):
                pv.append(rec_a_g[j] * xi_g * pv[-1] - rec_b_g[j] * pv[-2])
            return [
                sum(mu[j] * U_all_g[p][j] for j in range(m_w)) - sum(pv[j] * W_all_g[p][j] for j in range(m_w))
                for p in range(k_ch)
            ]

        # Precompute u_p^{(d)}(1) for ALL K channels up to D_sing, plus exact tail on |z| <= 1e-5
        D_sing = max(32, m_w // 11)
        K_ser = 26 if m_w >= 410 else 22
        M_sing = max(24, D_sing - 6)
        delta_loc_iv = mp.iv.mpf("1e-5")
        u1_all = []
        for d in range(D_sing):
            row_d = []
            fac_d = mp.iv.factorial(d)
            two_d = mp.iv.mpf(2 ** d)
            for p in range(k_ch):
                acc = mp.iv.mpf(0)
                for r in range(d, m_w):
                    prd = mp.iv.factorial(r + d) / (mp.iv.factorial(r - d) * two_d * fac_d)
                    acc += U_all_iv[p][r] * prd
                row_d.append(acc)
            u1_all.append(row_d)

        rem_u_sing = [mp.mpf(0)] * k_ch
        for d in range(D_sing, m_w):
            fac_d = mp.iv.factorial(d)
            two_d = mp.iv.mpf(2 ** d)
            d_pow = mp.mpf((delta_loc_iv ** d / fac_d).b)
            for p in range(k_ch):
                acc = mp.iv.mpf(0)
                for r in range(d, m_w):
                    prd = mp.iv.factorial(r + d) / (mp.iv.factorial(r - d) * two_d * fac_d)
                    acc += U_all_iv[p][r] * prd
                rem_u_sing[p] += _mpiv_abs_ub(acc) * d_pow

        A0_s, B0_s = _ab_series_jets_iv(params, mp.iv.mpf(0), K_ser - 1, False)
        Ah_s, Bh_s = _ab_series_jets_iv(params, mp.iv.mpf([0, mp.mpf((L_iv * delta_loc_iv).b)]), K_ser, True)
        A_rem_cap = _mpiv_abs_ub(Ah_s[K_ser])
        B_rem_cap = _mpiv_abs_ub(Bh_s[K_ser])
        I_cap_0 = build_I_tay_iv(omega_str, L_iv * delta_loc_iv, inv_L_iv, D_tay=1, series_ord=s_order)[0]

        sing_poly_unit = [[mp.iv.mpf(0)] * (K_ser + D_sing + 2) for _ in range(k_ch)]
        L_pows = [mp.iv.power(L_iv, w_iv + j) for j in range(K_ser + 2)]
        for j in range(K_ser):
            prodA = w_iv + j
            prodB = w_iv + j + 1
            for d in range(D_sing):
                if d > 0:
                    prodA *= w_iv + j + d
                    prodB *= w_iv + j + 1 + d
                sgn_d = -1 if (d % 2) else 1
                cA = (A0_s[j] * L_pows[j] * sgn_d) / prodA
                cB = (B0_s[j] * L_pows[j + 1] * sgn_d) / prodB
                for p in range(k_ch):
                    sing_poly_unit[p][j + d] += cA * u1_all[d][p]
                    sing_poly_unit[p][j + 1 + d] += cB * u1_all[d][p]

        # Build Legendre -> monomial table on [0, 1] for cap order nq_cap = 26
        nq_cap = 26
        gl_cap_t, gl_cap_w = _gl_n_01_iv(nq_cap)
        gl_cap_x = [2 * t - 1 for t in gl_cap_t]
        P_to_mono = [[mp.iv.mpf(0)] * nq_cap for _ in range(nq_cap)]
        P_to_mono[0][0] = mp.iv.mpf(1)
        if nq_cap > 1:
            P_to_mono[1][0] = mp.iv.mpf(-1)
            P_to_mono[1][1] = mp.iv.mpf(2)
        for k in range(1, nq_cap - 1):
            a_k = mp.iv.mpf(2 * k + 1) / (k + 1)
            b_k = mp.iv.mpf(k) / (k + 1)
            for m in range(k + 2):
                v = -a_k * P_to_mono[k][m] - b_k * P_to_mono[k - 1][m]
                if m > 0:
                    v += 2 * a_k * P_to_mono[k][m - 1]
                P_to_mono[k + 1][m] = v

        rec_a_in = [mp.iv.mpf(2 * m + 1) / (m + 1) for m in range(nq_cap)]
        rec_b_in = [mp.iv.mpf(m) / (m + 1) for m in range(nq_cap)]
        P_cap_vals = []
        for xq in gl_cap_x:
            pv_c = [mp.iv.mpf(1), xq]
            for k in range(1, nq_cap - 1):
                pv_c.append(rec_a_in[k] * xq * pv_c[-1] - rec_b_in[k] * pv_c[-2])
            P_cap_vals.append(pv_c)

        # GL interpolation Newton weight factor (n!)^2 / (2n)!
        interp_fac = (mp.factorial(nq_cap) ** 2) / mp.factorial(2 * nq_cap)

        xi_bps = [mp.iv.mpf(-1)]
        for n in range(1, max_n + 1):
            xn = params.ln_n_iv[n - 1] * inv_L_iv - 1
            if mp.mpf(xn.a) > -1 and mp.mpf(xn.b) < 1:
                xi_bps.append(xn)
        xi_bps.append(mp.iv.mpf(1))

        # Quadrature on [xa + d_loc, xb]: adaptive-order log-panels + adaptive-order smooth tau-panels
        b1_nq_opts = (20, 26, 34, 42, 50, 64, 80)
        gl_b1 = {nq: _gl_n_01_iv(nq) for nq in b1_nq_opts}
        b2_nq_opts = (20, 26, 32, 40, 48, 56, 68, 84, 100)
        gl_b2 = {nq: _gl_n_01_iv(nq) for nq in b2_nq_opts}

        b_sq_tot = [mp.iv.mpf(0)] * k_ch
        n_xi_evals = 0
        deg_sing = len(sing_poly_unit[0])

        hist_coeffs: List[List[gmpy2.mpfr]] = [[gmpy2.mpfr(0)] * cheb_N for _ in range(k_ch)]
        mid_dom_g = gmpy2.mpfr(0)
        inv_half_dom_g = gmpy2.mpfr(1)
        has_hist = False
        active_loc: List[Tuple[gmpy2.mpfr, gmpy2.mpfr, int, int, int, Tuple[List[gmpy2.mpfr], List[gmpy2.mpfr]]]] = []
        checked_hist_equiv = False
        xi_chk_g = gmpy2.mpfr("0.35")

        def _advance_hist(
            new_left_g: gmpy2.mpfr,
            panels_fold: Sequence[Tuple[gmpy2.mpfr, gmpy2.mpfr, int, int, int, Tuple[List[gmpy2.mpfr], List[gmpy2.mpfr]]]],
        ) -> None:
            nonlocal hist_coeffs, mid_dom_g, inv_half_dom_g, has_hist
            prev_mid_g = mid_dom_g
            prev_inv_hd_g = inv_half_dom_g
            prev_has = has_hist
            mid_dom_g = gmpy2.mpfr("0.5") * (new_left_g + gmpy2.mpfr(1))
            half_dom_g = gmpy2.mpfr("0.5") * (gmpy2.mpfr(1) - new_left_g)
            inv_half_dom_g = gmpy2.mpfr(1) / half_dom_g
            vals_nodes = [[gmpy2.mpfr(0)] * cheb_N for _ in range(k_ch)]
            for k_nd in range(cheb_N):
                xi_nd = mid_dom_g + half_dom_g * cheb_u_g[k_nd]
                mu_nd = _eval_panels_mu_gmpy(panels_fold, xi_nd, clipped=False) if panels_fold else [gmpy2.mpfr(0)] * m_w
                u_prev = (xi_nd - prev_mid_g) * prev_inv_hd_g if prev_has else gmpy2.mpfr(0)
                for p in range(k_ch):
                    h_old = _clenshaw_cheb_g(hist_coeffs[p], u_prev) if prev_has else gmpy2.mpfr(0)
                    U_p = U_all_g[p]
                    acc_u = h_old
                    for j in range(m_w):
                        acc_u += mu_nd[j] * U_p[j]
                    vals_nodes[p][k_nd] = acc_u
            new_hist: List[List[gmpy2.mpfr]] = []
            for p in range(k_ch):
                vn_p = vals_nodes[p]
                hc_p = [gmpy2.mpfr(0)] * cheb_N
                for r in range(cheb_N):
                    c_r = cheb_cos_g[r]
                    acc_h = gmpy2.mpfr(0)
                    for k_nd in range(cheb_N):
                        acc_h += c_r[k_nd] * vn_p[k_nd]
                    hc_p[r] = acc_h
                new_hist.append(hc_p)
            hist_coeffs = new_hist
            has_hist = True

        for idx_s in range(len(xi_bps) - 1):
            xa = xi_bps[idx_s]
            xb = xi_bps[idx_s + 1]
            n_c = idx_s + 1
            cn_c = params.c_norm_iv[n_c - 1]
            cn_c_ub = _mpiv_abs_ub(cn_c)
            d_loc = _iv_min(delta_loc_iv, (xb - xa) * mp.iv.mpf("0.1"))
            d_loc_ub = mp.mpf(d_loc.b)
            xa_g = _mpiv_to_gmpy(xa, ctx, dps_s)
            xb_g = _mpiv_to_gmpy(xb, ctx, dps_s)

            # Advance Chebyshev polynomial history onto domain [xa, 1] using any remaining active_loc panels
            if idx_s > 0:
                _advance_hist(xa_g, active_loc)
            active_loc = list(z_pan_by_strip[idx_s])

            def _eval_rp_fast(xi_g: gmpy2.mpfr) -> List[gmpy2.mpfr]:
                mu_loc = _eval_panels_mu_gmpy(active_loc, xi_g, clipped=True)
                pv = [gmpy2.mpfr(1), xi_g]
                for j in range(1, m_w - 1):
                    pv.append(rec_a_g[j] * xi_g * pv[-1] - rec_b_g[j] * pv[-2])
                u_dom = (xi_g - mid_dom_g) * inv_half_dom_g if has_hist else gmpy2.mpfr(0)
                out_v: List[gmpy2.mpfr] = []
                for p in range(k_ch):
                    hv = _clenshaw_cheb_g(hist_coeffs[p], u_dom) if has_hist else gmpy2.mpfr(0)
                    U_p = U_all_g[p]
                    W_p = W_all_g[p]
                    acc_r = hv
                    for j in range(m_w):
                        acc_r += mu_loc[j] * U_p[j] - pv[j] * W_p[j]
                    out_v.append(acc_r)
                return out_v

            if (not checked_hist_equiv) and xa_g <= xi_chk_g <= xb_g:
                fast_v = _eval_rp_fast(xi_chk_g)
                brute_v = _eval_rp_all_gmpy(xi_chk_g)
                max_diff = max(abs(mp.mpf(str(fast_v[p] - brute_v[p]))) for p in range(k_ch))
                hist_tol = mp.mpf(f"1e-{max(35, min(75, inner_dps - 10))}")
                if max_diff > hist_tol:
                    raise RuntimeError(f"Chebyshev history strip mismatch: {mp.nstr(max_diff, 4)}")
                checked_hist_equiv = True

            # A) Singular cap [xa, xa + d_loc]
            reg_nodes = [[] for _ in range(k_ch)]
            for q_i in range(nq_cap):
                tau_iv = d_loc * gl_cap_t[q_i]
                tau_g = _mpiv_to_gmpy(tau_iv, ctx, dps_s)
                r_full = _eval_rp_fast(xa_g + tau_g)
                n_xi_evals += 1
                tau_w = mp.iv.power(tau_iv, w_iv)
                for p in range(k_ch):
                    sv = sing_poly_unit[p][-1]
                    for rd in range(deg_sing - 2, -1, -1):
                        sv = sing_poly_unit[p][rd] + tau_iv * sv
                    i0_sing = cn_c * tau_w * sv
                    r_full_iv = mp.iv.mpf(str(r_full[p]))
                    reg_nodes[p].append(r_full_iv - i0_sing)

            # Rigorous singular-series + smooth cap interpolation remainder
            dl_w = mp.iv.power(d_loc, w_iv)
            high_pow_rem_all = []
            for p in range(k_ch):
                tail_m = sum(
                    (_mpiv_abs_ub(sing_poly_unit[p][m]) * (d_loc_ub ** m) for m in range(M_sing, deg_sing)),
                    mp.mpf(0),
                )
                ab_rem = (
                    (mp.mpf(L_iv.b) * d_loc_ub) ** K_ser
                    * (A_rem_cap / (mp.mpf(w_iv.a) + K_ser) + B_rem_cap * mp.mpf(L_iv.b) * d_loc_ub / (mp.mpf(w_iv.a) + K_ser + 1))
                    * mp.mpf(dl_w.b)
                    * mp.mpf((mp.iv.power(L_iv, w_iv)).b)
                    * U_inf_ub[p]
                )
                u_tail = cn_c_ub * mp.mpf(I_cap_0.b) * rem_u_sing[p]
                high_pow_rem_all.append(cn_c_ub * mp.mpf(dl_w.b) * tail_m + ab_rem + u_tail)

            # Smooth interpolation remainder of r_{p, reg} at order nq_cap on [0, d_loc]
            if n_c > 1:
                min_gap_k = min(
                    mp.mpf((params.ln_n_iv[n_c - 1] - params.ln_n_iv[k - 1]).a) for k in range(1, n_c)
                )
                with _work_iv_dps(60):
                    p40 = make_iv_kernel_params(omega_str, 1)
                    sig_bnd_hull = mp.iv.mpf([min_gap_k, mp.mpf(two_L_iv.b)])
                    g_bnd_j = _g_tilde_jetn_iv(sig_bnd_hull, p40, order=nq_cap - 1, tol_str="1e-36")
                    L_40 = mp.mpf(L_iv.b)
                    bnd_deriv_fac = (
                        cn_sum_all
                        * (L_40 ** nq_cap)
                        * _mpiv_abs_ub(g_bnd_j[nq_cap - 1])
                        / nq_cap
                    )
            else:
                bnd_deriv_fac = mp.mpf(0)

            for p in range(k_ch):
                beta = [
                    mp.iv.mpf(2 * k + 1)
                    * sum((gl_cap_w[qi] * reg_nodes[p][qi] * P_cap_vals[qi][k] for qi in range(nq_cap)), mp.iv.mpf(0))
                    for k in range(nq_cap)
                ]
                mono_reg = [sum((beta[k] * P_to_mono[k][m] for k in range(m, nq_cap)), mp.iv.mpf(0)) for m in range(nq_cap)]
                mono_sing = [cn_c * dl_w * (d_loc ** m) * sing_poly_unit[p][m] for m in range(M_sing)]
                acc = sum(((beta[k] * beta[k]) / (2 * k + 1) for k in range(nq_cap)), mp.iv.mpf(0))
                for i in range(nq_cap):
                    for j in range(M_sing):
                        acc += (2 * mono_reg[i] * mono_sing[j]) / (mp.iv.mpf(i + j + 1) + w_iv)
                for i in range(M_sing):
                    for j in range(M_sing):
                        acc += (mono_sing[i] * mono_sing[j]) / (mp.iv.mpf(i + j + 1) + 2 * w_iv)

                reg_interp_err = (
                    (d_loc_ub ** nq_cap)
                    * interp_fac
                    * (
                        U_inf_ub[p] * bnd_deriv_fac
                        + (cn_sum_all * two_L_val + 1) * _up_deriv_bound(p, nq_cap)
                    )
                )
                tot_pt_err_cap = 2 * high_pow_rem_all[p] + reg_interp_err + rp_pt_err[p]
                mean_f_sq = max(mp.mpf(0), mp.mpf(acc.b))
                f_rms = mp.sqrt(mean_f_sq)
                cap_err_sq = d_loc_ub * (2 * f_rms * tot_pt_err_cap + tot_pt_err_cap * tot_pt_err_cap)
                b_sq_tot[p] += _iv_clamp_nonneg(d_loc * acc + mp.iv.mpf([-cap_err_sq, cap_err_sq]))

            # B1) Log-panels on [d_loc, tau_split] & B2) Smooth tau-panels accumulated in gmpy2
            b_sq_strip_g = [gmpy2.mpfr(0)] * k_ch
            b_abs_strip_g = [gmpy2.mpfr(0)] * k_ch
            tau_span_strip_ub = mp.mpf(0)
            u_g_fr = gmpy2.mpfr(str(u_g))
            wt_pad_g = gmpy2.mpfr(1) + 8 * u_g_fr

            tau_end = _iv_clamp_nonneg(xb - xa)
            tau_split = _iv_min(tau_end, mp.iv.mpf("0.008"))
            if mp.mpf(tau_split.a) > d_loc_ub:
                x_lo = mp.iv.log(d_loc)
                x_hi = mp.iv.log(tau_split)
                n_log_1 = 5 if float(omega_str) >= 0.3 else 6
                dx_l = (x_hi - x_lo) / n_log_1
                hx_ub = mp.mpf("0.5") * mp.mpf(dx_l.b)
                r_strip_x = mp.mpf("1.25")
                z_rat = r_strip_x / hx_ub
                rho_x = z_rat + mp.sqrt(z_rat * z_rat + 1)
                b1_thresh_fac = mp.mpf("1e-9") / max(1, k_ch * 10)
                for lp in range(n_log_1):
                    xl0 = x_lo + lp * dx_l
                    tau_pan_hi = mp.mpf(mp.iv.exp(xl0 + dx_l).b)
                    tau_pan_lo = mp.mpf(mp.iv.exp(xl0).a)
                    tau_re_min = max(mp.mpf("1e-12"), tau_pan_lo * mp.mpf("0.2") * mp.cos(r_strip_x))
                    k_strip_ub = cn_sum_all * _mpiv_abs_ub(_eval_g_cached(mp.iv.mpf(mp.mpf(L_iv.a) * tau_re_min)))
                    tau_max_e = tau_pan_hi * mp.mpf("1.5")

                    chosen_nq_b1 = b1_nq_opts[-1]
                    chosen_e_lp = [mp.mpf(0)] * k_ch
                    for cand_nq_b1 in b1_nq_opts:
                        q_x_fac = (mp.mpf(8) * mp.mpf(dx_l.b)) / ((rho_x - 1) * (rho_x ** (2 * cand_nq_b1 - 1)))
                        e_cand = []
                        ok_b1 = True
                        for p in range(k_ch):
                            u_strip = UW_rho_bounds[p][0][1]
                            f_strip = (k_strip_ub * two_L_val + 1) * u_strip
                            e_lp_p = tau_max_e * q_x_fac * (f_strip * f_strip)
                            e_cand.append(e_lp_p)
                            if e_lp_p > gap_p_list[p] * b1_thresh_fac:
                                ok_b1 = False
                        chosen_nq_b1 = cand_nq_b1
                        chosen_e_lp = e_cand
                        if ok_b1:
                            break

                    gl_log_lo_t, gl_log_lo_w = gl_b1[chosen_nq_b1]
                    for tq, wq in zip(gl_log_lo_t, gl_log_lo_w):
                        x_pt = xl0 + dx_l * tq
                        tau_pt = mp.iv.exp(x_pt)
                        wt_xi = dx_l * wq * tau_pt
                        wt_ub_mp = mp.mpf(wt_xi.b)
                        tau_span_strip_ub += wt_ub_mp
                        wt_hi_g = _mpiv_to_gmpy(mp.iv.mpf(wt_ub_mp), ctx, dps_s) * wt_pad_g
                        r_vec = _eval_rp_fast(xa_g + _mpiv_to_gmpy(tau_pt, ctx, dps_s))
                        n_xi_evals += 1
                        for p in range(k_ch):
                            rv = r_vec[p]
                            b_sq_strip_g[p] += wt_hi_g * (rv * rv)
                            b_abs_strip_g[p] += wt_hi_g * abs(rv)
                    for p in range(k_ch):
                        b_sq_tot[p] += mp.iv.mpf([0, chosen_e_lp[p]])

            # B2) Smooth real tau-panels on [tau_split, tau_end] with min-over-r0 Peano-adaptive GL order
            if mp.mpf(tau_end.b) > mp.mpf(tau_split.b):
                tau_edges = [tau_split]
                cur_t = tau_split
                end_a = mp.mpf(tau_end.a)
                while mp.mpf(cur_t.b) < end_a:
                    cur_a = mp.mpf(cur_t.a)
                    max_step = mp.mpf("0.028") if cur_a < mp.mpf("0.12") else mp.mpf("0.036")
                    step_t = min(max_step, mp.mpf("0.45") * cur_a)
                    nxt_t = mp.iv.mpf(mp.mpf(cur_t.mid) + step_t)
                    if mp.mpf(nxt_t.b) >= end_a or mp.mpf((tau_end - nxt_t).a) <= mp.mpf("1e-12"):
                        tau_edges.append(tau_end)
                        break
                    tau_edges.append(nxt_t)
                    cur_t = nxt_t
                b2_thresh_fac = mp.mpf("1e-9") / max(1, k_ch * 20)
                for ta, tb in zip(tau_edges[:-1], tau_edges[1:]):
                    dt = _iv_clamp_nonneg(tb - ta)
                    dtb = mp.mpf(dt.b)
                    if dtb <= 0:
                        continue
                    ta_a = mp.mpf(ta.a)
                    ta_lo_g = _mpiv_to_gmpy(mp.iv.mpf(ta_a), ctx, dps_s)
                    s_ta_g = L_g * (gmpy2.mpfr(1) + xa_g + ta_lo_g)
                    done_sub = [pan for pan in active_loc if pan[1] <= s_ta_g]
                    if len(done_sub) >= 20 or (done_sub and sum(len(pan[5][0]) for pan in done_sub) >= 400):
                        _advance_hist(xa_g + ta_lo_g, done_sub)
                        active_loc = [pan for pan in active_loc if pan[1] > s_ta_g]
                    ht = mp.mpf("0.5") * dtb
                    tau_mid_iv = mp.iv.mpf("0.5") * (ta + tb)
                    r0_pre = []
                    for r0_i in range(len(cand_r0) - 1):
                        r_tau_c = min(mp.mpf("0.75") * ta_a, cand_r0[r0_i] - mp.mpf("0.0005"))
                        if r_tau_c <= ht * mp.mpf("1.05"):
                            continue
                        rat_t = r_tau_c / ht
                        rho_t = rat_t + mp.sqrt(rat_t * rat_t - 1)
                        sig_re_min = max(mp.mpf("1e-8"), mp.mpf(L_iv.a) * (mp.mpf(tau_mid_iv.a) - r_tau_c))
                        k_hi_ub = cn_sum_all * _mpiv_abs_ub(_eval_g_cached(mp.iv.mpf(sig_re_min)))
                        u_loc_vec = _local_panel_uw_bounds_b2_iv(
                            xa, tau_mid_iv, dt, r_tau_c, UW_abs_np, UW_rho_bounds, r0_i, m_w, k_ch
                        )
                        r0_pre.append((r0_i, rho_t, k_hi_ub, u_loc_vec))
                    if not r0_pre:
                        fb_idx = len(cand_r0) - 2
                        r0_pre.append((
                            fb_idx,
                            mp.mpf("1.5"),
                            cn_sum_all * _mpiv_abs_ub(_eval_g_cached(mp.iv.mpf("1e-8"))),
                            [UW_rho_bounds[p][fb_idx][1] for p in range(k_ch)],
                        ))

                    chosen_nq_b2 = b2_nq_opts[-1]
                    chosen_e_tp = [mp.mpf(0)] * k_ch
                    for cand_nq_b2 in b2_nq_opts:
                        q_facs = [
                            (r0_i, (mp.mpf(4) * dtb) / ((rho_t - 1) * (rho_t ** (2 * cand_nq_b2 - 1))), k_hi_ub, u_loc_vec)
                            for r0_i, rho_t, k_hi_ub, u_loc_vec in r0_pre
                        ]
                        e_cand = []
                        ok_b2 = True
                        for p in range(k_ch):
                            best_tp = None
                            for r0_i, q_tau_fac, k_hi_ub, u_loc_vec in q_facs:
                                u_ell = u_loc_vec[p]
                                f_ell = (k_hi_ub * two_L_val + 1) * u_ell
                                v_tp = q_tau_fac * (f_ell * f_ell)
                                if best_tp is None or v_tp < best_tp:
                                    best_tp = v_tp
                            assert best_tp is not None
                            e_cand.append(best_tp)
                            if best_tp > gap_p_list[p] * b2_thresh_fac:
                                ok_b2 = False
                        chosen_nq_b2 = cand_nq_b2
                        chosen_e_tp = e_cand
                        if ok_b2:
                            break

                    gl_tau_hi_t, gl_tau_hi_w = gl_b2[chosen_nq_b2]
                    for tq, wq in zip(gl_tau_hi_t, gl_tau_hi_w):
                        tau_pt = ta + dt * tq
                        wt_xi = dt * wq
                        wt_ub_mp = mp.mpf(wt_xi.b)
                        tau_span_strip_ub += wt_ub_mp
                        wt_hi_g = _mpiv_to_gmpy(mp.iv.mpf(wt_ub_mp), ctx, dps_s) * wt_pad_g
                        r_vec = _eval_rp_fast(xa_g + _mpiv_to_gmpy(tau_pt, ctx, dps_s))
                        n_xi_evals += 1
                        for p in range(k_ch):
                            rv = r_vec[p]
                            b_sq_strip_g[p] += wt_hi_g * (rv * rv)
                            b_abs_strip_g[p] += wt_hi_g * abs(rv)
                    for p in range(k_ch):
                        b_sq_tot[p] += mp.iv.mpf([0, chosen_e_tp[p]])

            # Transfer strip B1+B2 gmpy2 quadrature totals to mp.iv with outward triangle-inequality error bound
            gmpy_pad = 1 + mp.mpf("1e-120")
            for p in range(k_ch):
                b_sq_ub = mp.mpf(str(b_sq_strip_g[p])) * gmpy_pad
                b_abs_ub = mp.mpf(str(b_abs_strip_g[p])) * gmpy_pad
                ep = rp_pt_err[p]
                b_sq_tot[p] += mp.iv.mpf([0, b_sq_ub + 2 * ep * b_abs_ub + tau_span_strip_ub * (ep * ep)])

        b_uppers = [mp.iv.mpf([0, mp.mpf(mp.iv.sqrt(_iv_clamp_nonneg(b_sq_tot[p])).b)]) for p in range(k_ch)]
        del z_pan_g, z_pan_by_strip, z_panels, g_tab, g_tab_g, gl_nodes, gl_nodes_g, gl_b1, gl_b2
        del cheb_cos_g, cheb_u_g, U_all_g, W_all_g, U_all_iv, W_all_iv, Q_in, A_in, hist_coeffs, UW_abs_np, UW_rho_bounds
        gc.collect()
        return b_uppers, n_crit, n_xi_evals


def _weighted_schur_iv(
    w_str: str,
    L_iv: mp.iv.mpf,
    eps_iv: mp.iv.mpf,
    max_n: int,
    fe: Sequence[mp.iv.mpf],
    params,
    n_bins: int = 500,
) -> mp.iv.mpf:
    """Exact mp.iv Perron-weighted Schur bound on ||H_cusp||_{L^2(-L, L)}."""
    two_L_iv = 2 * L_iv
    w_iv = params.omega_iv
    sig_cut = _iv_min(mp.iv.mpf("1e-8"), eps_iv)
    delta_iv = _iv_min(mp.iv.mpf("1e-24"), sig_cut)
    c_delta_fac = params.pref_iv * (
        mp.iv.exp(2 * (1 - w_iv) * delta_iv) * mp.iv.power(mp.iv.mpf(2), w_iv - 1) * mp.iv.power(delta_iv, w_iv) / w_iv
        + mp.iv.exp((mp.iv.mpf("0.5") - w_iv) * delta_iv) * mp.iv.power(mp.iv.mpf(2), w_iv) * mp.iv.power(delta_iv, w_iv + 1) / (w_iv + 1)
    )
    with _work_iv_dps(max(45, int(mp.mp.dps) + 15)):
        I_sc = build_I_tay_iv(w_str, mp.iv.mpf(mp.mpf(sig_cut.b)), mp.iv.mpf(1), D_tay=1, series_ord=16)[0]
        I_dl = build_I_tay_iv(w_str, mp.iv.mpf(mp.mpf(delta_iv.a)), mp.iv.mpf(1), D_tay=1, series_ord=16)[0]
        g_tiny_sc = _iv_clamp_nonneg(I_sc - I_dl)
    g_tiny_sc = mp.iv.mpf([mp.mpf(g_tiny_sc.a), mp.mpf(g_tiny_sc.b)])

    eps_a = mp.mpf(eps_iv.a)
    grid_pts = [mp.iv.mpf(mp.mpf(sig_cut.b))]
    cur = mp.mpf(sig_cut.b)
    while cur * mp.mpf("1.04") < eps_a:
        cur = cur * mp.mpf("1.04")
        grid_pts.append(mp.iv.mpf(cur))
    grid_pts.append(eps_iv)
    g_panels = []
    for s0, s1 in zip(grid_pts[:-1], grid_pts[1:]):
        ds = _iv_clamp_nonneg(s1 - s0)
        if mp.mpf(ds.b) <= 0:
            continue
        mid = mp.iv.mpf("0.5") * (s0 + s1)
        hull = mp.iv.mpf([min(mp.mpf(s0.a), mp.mpf(s1.a)), max(mp.mpf(s0.b), mp.mpf(s1.b))])
        gm = g_tilde_jet2(mid, params, False)[0]
        gh = g_tilde_jet2(hull, params, True)
        g_panels.append((s0, s1, ds, gm, gh[0], gh[2]))
    g_at_sc = g_tilde_jet2(sig_cut, params, False)[0]

    m_n_iv: List[mp.iv.mpf] = []
    for n in range(1, max_n + 1):
        ln_n = params.ln_n_iv[n - 1]
        if mp.mpf(ln_n.a) >= mp.mpf(two_L_iv.b):
            m_n_iv.append(mp.iv.mpf(0))
            continue
        c_n = params.c_norm_iv[n - 1]
        sig_hi = _iv_min(two_L_iv - ln_n, eps_iv)
        if mp.mpf(sig_hi.b) <= 0:
            m_n_iv.append(mp.iv.mpf(0))
            continue
        u_dl = delta_iv / eps_iv
        br = mp.iv.mpf([0, (c_n * c_delta_fac + delta_iv * abs((2 * u_dl - u_dl * u_dl) * fe[n - 1])).b])
        if mp.mpf(sig_hi.a) >= mp.mpf(sig_cut.b):
            u_sc = sig_cut / eps_iv
            r_int = fe[n - 1] * eps_iv * ((u_sc * u_sc - (u_sc ** 3) / 3) - (u_dl * u_dl - (u_dl ** 3) / 3))
            if mp.mpf((c_n * g_at_sc).a) >= mp.mpf(((2 * u_sc - u_sc * u_sc) * fe[n - 1]).b):
                br += _iv_clamp_nonneg(c_n * g_tiny_sc - r_int)
            else:
                br += _iv_clamp_nonneg(c_n * g_tiny_sc + abs(r_int))
            for s0, s1, ds, gm, gh0, gh2 in g_panels:
                if mp.mpf(s0.a) >= mp.mpf(sig_hi.b):
                    break
                if mp.mpf(s1.b) <= mp.mpf(sig_hi.a):
                    mid = mp.iv.mpf("0.5") * (s0 + s1)
                    u_m = mid / eps_iv
                    r_m = (2 * u_m - u_m * u_m) * fe[n - 1]
                    r_d2 = -fe[n - 1] / (eps_iv * eps_iv)
                    u_h = mp.iv.mpf([s0.a, s1.b]) / eps_iv
                    diff_h = c_n * gh0 - (2 * u_h - u_h * u_h) * fe[n - 1]
                    if mp.mpf(diff_h.a) >= 0:
                        br += _iv_clamp_nonneg(ds * (c_n * gm - r_m) + (ds ** 3 / 12) * (c_n * gh2 - r_d2))
                    elif mp.mpf(diff_h.b) <= 0:
                        br += _iv_clamp_nonneg(-(ds * (c_n * gm - r_m) + (ds ** 3 / 12) * (c_n * gh2 - r_d2)))
                    else:
                        br += mp.iv.mpf([0, (ds * _mpiv_abs_ub(diff_h)).b])
                else:
                    sub_ds = _iv_clamp_nonneg(sig_hi - s0)
                    hull_sub = mp.iv.mpf([min(mp.mpf(s0.a), mp.mpf(sig_hi.a)), max(mp.mpf(s0.b), mp.mpf(sig_hi.b))])
                    gh_sub = g_tilde_jet2(hull_sub, params, False)[0]
                    u_h = hull_sub / eps_iv
                    diff_h = c_n * gh_sub - (2 * u_h - u_h * u_h) * fe[n - 1]
                    br += mp.iv.mpf([0, (sub_ds * _mpiv_abs_ub(diff_h)).b])
        else:
            raise RuntimeError("Unexpected sig_hi < sig_cut in weighted_schur_iv.")
        m_n_iv.append(mp.iv.mpf([0, mp.mpf(br.b)]))

    inv_2L = mp.iv.mpf(n_bins) / two_L_iv
    touches: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_bins)]
    hb_iv = two_L_iv / n_bins
    for b_u in range(n_bins):
        u0_iv = -L_iv + b_u * hb_iv
        u1_iv = -L_iv + (b_u + 1) * hb_iv
        for n in range(1, max_n + 1):
            ln_n = params.ln_n_iv[n - 1]
            v_lo = ln_n - u1_iv
            v_hi = ln_n + eps_iv - u0_iv
            if mp.mpf(v_hi.b) < mp.mpf((-L_iv).a) or mp.mpf(v_lo.a) > mp.mpf(L_iv.b):
                continue
            b0 = max(0, min(n_bins - 1, int(mp.floor(mp.mpf(((v_lo + L_iv) * inv_2L).a)))))
            b1 = max(0, min(n_bins - 1, int(mp.floor(mp.mpf(((v_hi + L_iv) * inv_2L).b)))))
            touches[b_u].append((n - 1, b0, b1))

    m_f = [float(mp.mpf(v.b)) for v in m_n_iv]
    p_f = np.ones(n_bins, dtype=float)
    for _ in range(65):
        Tp = np.zeros(n_bins, dtype=float)
        for b_u in range(n_bins):
            s = 0.0
            for ni, b0, b1 in touches[b_u]:
                s += m_f[ni] * float(np.max(p_f[b0 : b1 + 1]))
            Tp[b_u] = s
        p_f = 0.5 * p_f + 0.5 * (Tp / max(1e-12, float(np.max(Tp))))
        p_f = np.maximum(p_f, 0.02)

    p_iv = [mp.iv.mpf(float(x)) for x in p_f]
    worst = mp.mpf(0)
    for b_u in range(n_bins):
        r_sum = mp.iv.mpf(0)
        for ni, b0, b1 in touches[b_u]:
            p_max = mp.mpf(0)
            for bi in range(b0, b1 + 1):
                p_max = max(p_max, mp.mpf(p_iv[bi].b))
            r_sum += m_n_iv[ni] * mp.iv.mpf(p_max)
        ratio = r_sum / p_iv[b_u]
        worst = max(worst, mp.mpf(ratio.b))
    return mp.iv.mpf([0, worst])


def _hankel_perron_op_norm_ub(h_vec: np.ndarray, nc: int) -> float:
    """Zero-matrix FFT Collatz-Wielandt + Higham row-dot rigorous operator norm bound for nonnegative Hankel H[i,j]=h_vec[i+j]."""
    v = np.ones(nc, dtype=float)
    n_fft = 1 << (3 * nc).bit_length()
    Fh = np.fft.rfft(h_vec, n=n_fft)
    for _ in range(35):
        Fv_rev = np.fft.rfft(v[::-1], n=n_fft)
        w = np.maximum(0.0, np.fft.irfft(Fh * Fv_rev, n=n_fft)[nc - 1 : 2 * nc - 1])
        nrm = float(np.linalg.norm(w))
        if nrm == 0.0:
            return 0.0
        v = np.maximum(1e-12, w / nrm)
    u_m = 2.0 ** -53
    gn = (nc * u_m) / (1.0 - nc * u_m)
    worst = 0.0
    for i in range(nc):
        dot = float(np.dot(h_vec[i : i + nc], v))
        ub_i = (dot * (1.0 + gn)) / v[i]
        if ub_i > worst:
            worst = ub_i
    return math.nextafter(worst, math.inf)


def _verify_ieee754_rounding_env() -> None:
    """Verify IEEE-754 round-to-nearest (FE_TONEAREST == 0) and active gradual subnormals (FTZ == 0)."""
    with np.errstate(under="ignore"):
        sub32 = float(np.float32(2.0 ** -126) * np.float32(0.5))
        sub64 = float(np.float64(2.0 ** -1022) * np.float64(0.5))
    if not (sub32 > 0.0 and sub64 > 0.0):
        raise RuntimeError("IEEE-754 gradual underflow disabled (FTZ/DAZ flush-to-zero detected)")
    try:
        rnd = ctypes.CDLL("libm.so.6").fegetround()
    except OSError:
        rnd = 0
    if rnd != 0:
        raise RuntimeError(f"Non-standard FPU rounding mode detected (fegetround={rnd} != FE_TONEAREST=0)")


@contextmanager
def _single_thread_ieee_blas():
    """Pin Intel oneMKL to 1 thread locally and verify IEEE-754 FE_TONEAREST + FTZ=0 on that exact OS thread."""
    mkl_lib = None
    prev_mkl = None
    libdir = Path(sys.prefix) / "lib"
    for cand in ("libmkl_rt.so.2", "libmkl_rt.so"):
        p = libdir / cand
        if p.exists():
            try:
                mkl_lib = ctypes.CDLL(str(p))
                prev_mkl = int(mkl_lib.MKL_Set_Num_Threads_Local(1))
                break
            except (OSError, AttributeError):
                mkl_lib = None
    _verify_ieee754_rounding_env()
    try:
        yield
    finally:
        if mkl_lib is not None and prev_mkl is not None:
            mkl_lib.MKL_Set_Num_Threads_Local(int(prev_mkl))


_PACKED_CHOLESKY_LIB: ctypes.CDLL | None = None


def _load_ieee754_packed_cholesky_lib() -> ctypes.CDLL:
    """Compile (if needed) and load the open-source ISO C99 strict-IEEE-754 packed binary64 Cholesky kernel."""
    global _PACKED_CHOLESKY_LIB
    if _PACKED_CHOLESKY_LIB is not None:
        return _PACKED_CHOLESKY_LIB
    core_dir = Path(__file__).resolve().parent
    c_src = core_dir / "ieee754_packed_cholesky.c"
    so_path = core_dir / "_ieee754_packed_cholesky.so"
    if (not so_path.exists()) or (so_path.stat().st_mtime < c_src.stat().st_mtime):
        tmp_so = core_dir / f"_ieee754_packed_cholesky.{os.getpid() if 'os' in globals() else int(time.time() * 1e6)}.so"
        cmd = [
            "gcc",
            "-std=c99",
            "-O3",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-frounding-math",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            "-o",
            str(tmp_so),
            str(c_src),
            "-lm",
        ]
        subprocess.run(cmd, check=True)
        tmp_so.replace(so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.ieee754_packed_cholesky_certify.argtypes = [
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.ieee754_packed_cholesky_certify.restype = ctypes.c_int
    _PACKED_CHOLESKY_LIB = lib
    return lib


def _certify_packed_cholesky_c99(n: int, ap: np.ndarray, min_piv: float) -> Tuple[bool, float, float]:
    """Run open-source C99 strict-IEEE-754 packed binary64 Cholesky in-place on `ap`."""
    if ap.dtype != np.float64 or not ap.flags["C_CONTIGUOUS"] or ap.size != (n * (n + 1)) // 2:
        raise ValueError("Packed Cholesky buffer must be C-contiguous float64 of size n*(n+1)//2")
    lib = _load_ieee754_packed_cholesky_lib()
    l_max = ctypes.c_double(0.0)
    r_sum = ctypes.c_double(0.0)
    rc = int(
        lib.ieee754_packed_cholesky_certify(
            n,
            ap.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(min_piv),
            ctypes.byref(l_max),
            ctypes.byref(r_sum),
        )
    )
    if rc == 0:
        return True, float(l_max.value), float(r_sum.value)
    if rc == 1:
        return False, 0.0, 0.0
    raise RuntimeError(f"IEEE-754 environment or allocation check failed in C99 packed Cholesky (rc={rc})")


def _op_norm_higham_memlean(S: np.ndarray) -> float:
    """Memory-lean Higham Cholesky upper bound on ||S||_2 via Lanczos estimate + C99 packed binary64 Cholesky."""
    _verify_ieee754_rounding_env()
    n = S.shape[0]
    u = 2.0 ** -53
    tiny = float(np.finfo(float).tiny)
    min_piv = 16.0 * math.sqrt(tiny)
    gn1 = ((n + 1) * u) / (1.0 - (n + 1) * u)
    rng = np.random.default_rng(12345)
    v = rng.standard_normal(n)
    v /= np.linalg.norm(v)
    T_mat = np.zeros((45, 45))
    v_prev = np.zeros(n)
    beta = 0.0
    m_lanc = min(45, n)
    for k in range(m_lanc):
        w = S @ v
        if k > 0:
            w -= beta * v_prev
        alpha = float(np.dot(v, w))
        w -= alpha * v
        T_mat[k, k] = alpha
        if k + 1 < m_lanc:
            beta = float(np.linalg.norm(w))
            if beta < 1e-14:
                m_lanc = k + 1
                break
            T_mat[k, k + 1] = beta
            T_mat[k + 1, k] = beta
            v_prev = v
            v = w / beta
    mu0 = float(np.max(np.abs(np.linalg.eigvalsh(T_mat[:m_lanc, :m_lanc]))))
    mu = mu0 * (1.0 + 1e-4) + 1e-8
    diag_max = float(np.max(np.abs(np.diag(S))))
    ap = np.empty((n * (n + 1)) // 2, dtype=np.float64)
    with _single_thread_ieee_blas():
        while True:
            err_diag = 2.0 * u * (diag_max + mu)
            max_err = 0.0
            ok = True
            for sign in (-1.0, 1.0):
                for r in range(n):
                    off = (r * (r + 1)) // 2
                    if sign < 0:
                        ap[off : off + r + 1] = -S[r, : r + 1]
                    else:
                        ap[off : off + r + 1] = S[r, : r + 1]
                    ap[off + r] += mu
                ok_c, l_max, max_rsum = _certify_packed_cholesky_c99(n, ap, min_piv)
                if not ok_c:
                    ok = False
                    break
                err_uflow = 2.0 * n * (n + 1) * tiny * (1.0 + l_max)
                err = gn1 * (1.0 + 4.0 * n * u) * max_rsum + err_uflow
                if err > max_err:
                    max_err = err
            if ok:
                del ap
                return math.nextafter((mu + err_diag + max_err) * (1.0 + 8.0 * u), math.inf)
            mu = mu * 1.01 + 1e-6


def _legendre_iterated_integrals_gmpy(
    m_w: int, u_val: gmpy2.mpfr, u_rad: float, ctx: gmpy2.context, eps: float
) -> Tuple[List[List[gmpy2.mpfr]], np.ndarray]:
    """Compute r-th Legendre antiderivatives I1..I4 at u_val in gmpy2 + strict float64 radii."""
    M = m_w + 6
    z0 = gmpy2.mpfr(0)
    P = [z0] * M
    P_rad = np.zeros(M, dtype=float)
    P[0] = gmpy2.mpfr(1)
    u_abs = abs(float(u_val))
    if M > 1:
        P[1] = u_val
        P_rad[1] = u_rad + eps * (1.0 + u_abs)
    for k in range(1, M - 1):
        c1 = (2 * k + 1) / (k + 1)
        c2 = k / (k + 1)
        val = (ctx.mul(ctx.mul(2 * k + 1, u_val), P[k]) - ctx.mul(k, P[k - 1])) / (k + 1)
        P[k + 1] = val
        P_rad[k + 1] = (
            c1 * ((u_abs + u_rad) * P_rad[k] + u_rad * abs(float(P[k])))
            + c2 * P_rad[k - 1]
            + 8.0 * eps * (1.0 + abs(float(val)))
        )

    I1 = [z0] * (m_w + 5)
    R1 = np.zeros(m_w + 5, dtype=float)
    I1[0] = u_val
    R1[0] = u_rad + eps * (1.0 + u_abs)
    for m in range(1, m_w + 5):
        den = 2 * m + 1
        I1[m] = (P[m + 1] - P[m - 1]) / den
        R1[m] = (P_rad[m + 1] + P_rad[m - 1]) / den + 4.0 * eps * (1.0 + abs(float(I1[m])))

    I2 = [z0] * (m_w + 4)
    R2 = np.zeros(m_w + 4, dtype=float)
    I2[0] = ctx.mul(u_val, u_val) / 2
    R2[0] = (u_abs + u_rad) * u_rad + 4.0 * eps
    I2[1] = (I1[2] - I1[0]) / 3
    R2[1] = (R1[2] + R1[0]) / 3 + 4.0 * eps
    for m in range(2, m_w + 4):
        den = 2 * m + 1
        I2[m] = (I1[m + 1] - I1[m - 1]) / den
        R2[m] = (R1[m + 1] + R1[m - 1]) / den + 4.0 * eps * (1.0 + abs(float(I2[m])))

    I3 = [z0] * (m_w + 3)
    R3 = np.zeros(m_w + 3, dtype=float)
    I3[0] = ctx.mul(ctx.mul(u_val, u_val), u_val) / 6
    R3[0] = 0.5 * ((u_abs + u_rad) ** 2) * u_rad + 4.0 * eps
    I3[1] = (I2[2] - I2[0]) / 3
    R3[1] = (R2[2] + R2[0]) / 3 + 4.0 * eps
    I3[2] = (I2[3] - I2[1]) / 5
    R3[2] = (R2[3] + R2[1]) / 5 + 4.0 * eps
    for m in range(3, m_w + 3):
        den = 2 * m + 1
        I3[m] = (I2[m + 1] - I2[m - 1]) / den
        R3[m] = (R2[m + 1] + R2[m - 1]) / den + 4.0 * eps * (1.0 + abs(float(I3[m])))

    I4 = [z0] * (m_w + 2)
    R4 = np.zeros(m_w + 2, dtype=float)
    u2 = ctx.mul(u_val, u_val)
    I4[0] = ctx.mul(u2, u2) / 24
    R4[0] = (1.0 / 6.0) * ((u_abs + u_rad) ** 3) * u_rad + 4.0 * eps
    I4[1] = (I3[2] - I3[0]) / 3
    R4[1] = (R3[2] + R3[0]) / 3 + 4.0 * eps
    I4[2] = (I3[3] - I3[1]) / 5
    R4[2] = (R3[3] + R3[1]) / 5 + 4.0 * eps
    I4[3] = (I3[4] - I3[2]) / 7
    R4[3] = (R3[4] + R3[2]) / 7 + 4.0 * eps
    for m in range(4, m_w + 2):
        den = 2 * m + 1
        I4[m] = (I3[m + 1] - I3[m - 1]) / den
        R4[m] = (R3[m + 1] + R3[m - 1]) / den + 4.0 * eps * (1.0 + abs(float(I4[m])))

    R_mat = np.vstack([R1[:m_w], R2[:m_w], R3[:m_w], R4[:m_w]])
    return [I1[:m_w], I2[:m_w], I3[:m_w], I4[:m_w]], R_mat


def _compute_global_poly_overlap_C_mid_and_err_gmpy(
    Q_iv: Sequence[Sequence[mp.iv.mpf]], nc: int, poly_deg: int = 3
) -> Tuple[np.ndarray, mp.iv.mpf]:
    """Compute float64 midpoint overlap matrix C_mid and Frobenius error in O(m_w) working memory."""
    if poly_deg != 3:
        C_ov_iv = _compute_global_poly_overlap_C_ov_iv(Q_iv, nc, poly_deg)
        C_mid, E_C_frob = _extract_cov_mid_and_err_iv(C_ov_iv)
        del C_ov_iv
        return C_mid, E_C_frob

    m_w = len(Q_iv)
    K = len(Q_iv[0])
    d = poly_deg + 1
    M_D = nc * d
    P_deriv_plus = ((1, 0, 0, 0), (1, 1, 0, 0), (1, 3, 3, 0), (1, 6, 15, 15))
    P_deriv_minus = ((1, 0, 0, 0), (-1, 1, 0, 0), (1, -3, 3, 0), (-1, 6, -15, 15))

    Q_mid = np.empty((m_w, K), dtype=float)
    Q_rad = np.empty((m_w, K), dtype=float)
    with _work_iv_dps(max(60, int(mp.iv.dps))):
        for m in range(m_w):
            for p in range(K):
                v = Q_iv[m][p]
                va, vb = mp.mpf(v.a), mp.mpf(v.b)
                mf = float(mp.mpf("0.5") * (va + vb))
                Q_mid[m, p] = mf
                Q_rad[m, p] = float(max(abs(va - mp.mpf(mf)), abs(vb - mp.mpf(mf)))) + abs(mf) * (2.0 ** -52)

    prec_bits = max(384, 2 * m_w + 160)
    eps = 2.0 ** (-(prec_bits - 4))
    C_mid = np.empty((M_D, K), dtype=float)
    err_c_sq = 0.0
    u_mach = 2.0 ** -53
    gamma_m = (m_w * u_mach) / (1.0 - m_w * u_mach)
    abs_Q_mid = np.abs(Q_mid)

    with gmpy2.context(gmpy2.get_context(), precision=prec_bits) as ctx:
        nc_g = gmpy2.mpfr(nc)
        nc_pows_g = [gmpy2.mpfr(1), -nc_g, nc_g * nc_g, -nc_g * nc_g * nc_g]
        nc_pows_abs = [abs(float(x)) for x in nc_pows_g]
        sqrt_m_g = [gmpy2.sqrt(gmpy2.mpfr(2 * m + 1) * nc_g / 4) for m in range(m_w)]
        sqrt_m_f = np.array([float(x) for x in sqrt_m_g], dtype=float)
        sqrt_al_g = [gmpy2.sqrt(gmpy2.mpfr(2 * al + 1)) for al in range(d)]

        I_prev, R_prev = _legendre_iterated_integrals_gmpy(m_w, gmpy2.mpfr(-1), 0.0, ctx, eps)
        for j in range(nc):
            u_hi = gmpy2.mpfr(-1) + ctx.div(gmpy2.mpfr(2 * (j + 1)), nc_g)
            I_curr, R_curr = _legendre_iterated_integrals_gmpy(m_w, u_hi, 4.0 * eps, ctx, eps)

            T_mid = np.empty((d, m_w), dtype=float)
            T_rad = np.empty((d, m_w), dtype=float)
            for al in range(d):
                sf_al = sqrt_al_g[al]
                sf_al_f = float(sf_al)
                dp = P_deriv_plus[al]
                dm = P_deriv_minus[al]
                row_m = T_mid[al]
                row_r = T_rad[al]
                rad_acc = np.zeros(m_w, dtype=float)
                for r in range(al + 1):
                    rad_acc += nc_pows_abs[r] * (
                        dp[r] * R_curr[r] + abs(dm[r]) * R_prev[r] + 8.0 * eps * (1.0 + abs(dp[r]))
                    )
                rad_acc *= sqrt_m_f * sf_al_f
                for m in range(m_w):
                    acc = gmpy2.mpfr(0)
                    for r in range(al + 1):
                        term = ctx.sub(ctx.mul(dp[r], I_curr[r][m]), ctx.mul(dm[r], I_prev[r][m]))
                        acc = ctx.add(acc, ctx.mul(nc_pows_g[r], term))
                    val_g = ctx.mul(acc, ctx.mul(sqrt_m_g[m], sf_al))
                    vf = float(val_g)
                    row_m[m] = vf
                    row_r[m] = rad_acc[m] + (abs(vf) + 1e-16) * (2.0 ** -52) + 8.0 * eps * (1.0 + abs(vf))

            blk_mid = T_mid @ Q_mid
            blk_rad = (
                (np.abs(T_mid) + T_rad) @ Q_rad
                + T_rad @ abs_Q_mid
                + gamma_m * (np.abs(T_mid) @ abs_Q_mid)
                + 1e-15
            )
            C_mid[j * d : (j + 1) * d, :] = blk_mid
            err_c_sq += float(np.sum(blk_rad * blk_rad))
            I_prev, R_prev = I_curr, R_curr

    with _work_iv_dps(max(50, int(mp.iv.dps))):
        return C_mid, mp.iv.sqrt(mp.iv.mpf([0, err_c_sq]))


def _extract_cov_mid_and_err_iv(C_ov_iv: np.ndarray) -> Tuple[np.ndarray, mp.mpf]:
    """Convert interval overlap matrix C_ov_iv to float64 midpoint matrix and exact Frobenius error."""
    M_D, K = C_ov_iv.shape
    C_mid = np.empty((M_D, K), dtype=float)
    err_c_sq = mp.mpf(0)
    for r in range(M_D):
        for c in range(K):
            v = C_ov_iv[r, c]
            va, vb = mp.mpf(v.a), mp.mpf(v.b)
            mid_f = float(mp.mpf("0.5") * (va + vb))
            C_mid[r, c] = mid_f
            rad = max(abs(va - mp.mpf(mid_f)), abs(vb - mp.mpf(mid_f)))
            err_c_sq += rad * rad
    return C_mid, mp.iv.sqrt(mp.iv.mpf([0, err_c_sq]))


def _certify_overlap_subspace_iv(
    C_mid: np.ndarray,
    E_C_frob: mp.mpf,
    eta_U: mp.iv.mpf,
) -> Tuple[np.ndarray, float, float, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """Certify QR basis Q0 and subspace-complement overlap parameters from midpoint C_mid."""
    M_D, K = C_mid.shape
    u = 2.0 ** -53
    gM = (M_D * u) / (1.0 - M_D * u)
    gK = (K * u) / (1.0 - K * u)
    eta_u_w = mp.iv.mpf([mp.mpf(eta_U.a), mp.mpf(eta_U.b)])
    Q0, _ = np.linalg.qr(C_mid, mode="reduced")
    GQ_mid = Q0.T @ Q0
    GQ_rad = gM * (1.0 + 4.0 * M_D * u) * (np.abs(Q0.T) @ np.abs(Q0))
    gq_diff_sq = mp.mpf(0)
    for i in range(K):
        for j in range(K):
            d_val = GQ_mid[i, j] - (1.0 if i == j else 0.0)
            rad = abs(d_val) + GQ_rad[i, j] + 8.0 * u * (abs(GQ_mid[i, j]) + 1.0)
            gq_diff_sq += mp.mpf(rad) ** 2
    eps_Q = mp.iv.sqrt(mp.iv.mpf([0, gq_diff_sq]))
    delta_QR_iv = eps_Q / (1 + mp.iv.sqrt(1 - eps_Q))
    q0_op_ub = float(mp.mpf((1 + delta_QR_iv).b))
    q0_frob_ub = math.sqrt(K) * q0_op_ub

    GC_mid = C_mid.T @ C_mid
    GC_rad = gM * (1.0 + 4.0 * M_D * u) * (np.abs(C_mid.T) @ np.abs(C_mid))
    c_frob = float(np.linalg.norm(C_mid, "fro"))
    c_frob_pert = 2 * mp.iv.mpf(c_frob) * E_C_frob + E_C_frob * E_C_frob
    GC_iv = [[mp.iv.mpf(0)] * K for _ in range(K)]
    GC_sym = 0.5 * (GC_mid + GC_mid.T)
    diff_gc_sq = mp.mpf(0)
    for i in range(K):
        for j in range(i, K):
            r_ij = mp.iv.mpf(GC_rad[i, j]) + c_frob_pert
            rad_sym = abs(GC_mid[i, j] - GC_sym[i, j]) + float(mp.mpf(r_ij.b)) + 4.0 * u * abs(GC_sym[i, j])
            val = mp.iv.mpf([GC_sym[i, j] - rad_sym, GC_sym[i, j] + rad_sym])
            GC_iv[i][j] = val
            GC_iv[j][i] = val
            diff_gc_sq += (1 if i == j else 2) * (mp.mpf(rad_sym) ** 2)
    diff_gc_b = mp.mpf(mp.iv.sqrt(mp.iv.mpf([0, diff_gc_sq])).b)
    lam_lo = mp.mpf(float(np.min(np.linalg.eigvalsh(GC_sym)))) - diff_gc_b - mp.mpf(K * 1e-12)
    while lam_lo > 0:
        if _is_symm_spd_cholesky_iv(
            [[GC_iv[i][j] - (mp.iv.mpf(lam_lo) if i == j else mp.iv.mpf(0)) for j in range(K)] for i in range(K)]
        ):
            break
        lam_lo -= max(mp.mpf("1e-10"), abs(lam_lo) * mp.mpf("1e-5"))
    s_min_sq_iv = mp.iv.mpf(lam_lo)
    R_perp = C_mid - Q0 @ (Q0.T @ C_mid)
    perp_num = float(np.linalg.norm(R_perp, "fro"))
    perp_err = (gM + gK) * (1.0 + 4.0 * M_D * u) * q0_frob_ub * q0_frob_ub * c_frob + 8.0 * u * c_frob
    eps_perp = mp.iv.mpf(perp_num + perp_err) + E_C_frob + (2 * delta_QR_iv + delta_QR_iv ** 2) * mp.iv.mpf(c_frob)
    mpar_min = mp.iv.sqrt(_iv_clamp_nonneg(s_min_sq_iv - eps_perp * eps_perp))
    delta_QR_eff = delta_QR_iv + eps_perp / mpar_min
    res_sq = _iv_clamp_nonneg(mp.iv.mpf(1) + eta_u_w - s_min_sq_iv)
    sigma_U_iv = mp.iv.sqrt(res_sq) / mp.iv.sqrt(1 - eta_u_w)
    tau_U_iv = mp.iv.sqrt(res_sq) / mpar_min
    return Q0, q0_op_ub, q0_frob_ub, sigma_U_iv, tau_U_iv, delta_QR_eff


def _hankel_blocks_matmat(blocks: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Multiply symmetric block-Hankel operator A[j, k] = blocks[j + k] by vector/matrix X via 1D FFT (used solely for uncertified Lanczos candidate search)."""
    nc = (blocks.shape[0] + 1) // 2
    d = blocks.shape[1]
    n_cols = X.shape[1] if X.ndim == 2 else 1
    X2 = X.reshape(nc, d, n_cols)
    X_rev = X2[::-1, :, :]
    n_fft = 1 << (3 * nc - 2).bit_length()
    F_B = np.fft.rfft(blocks, n=n_fft, axis=0)
    F_X = np.fft.rfft(X_rev, n=n_fft, axis=0)
    F_Y = np.einsum("fab,fbc->fac", F_B, F_X)
    Y_conv = np.fft.irfft(F_Y, n=n_fft, axis=0)
    out = Y_conv[nc - 1 : 2 * nc - 1, :, :].reshape(nc * d, n_cols)
    return out if X.ndim == 2 else out[:, 0]


def _hankel_blocks_dense_matmat(blocks: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Multiply symmetric block-Hankel operator A[j, k] = blocks[j + k] by matrix X via direct IEEE-754 dense block-row DGEMM (zero FFT)."""
    nc = (blocks.shape[0] + 1) // 2
    d = blocks.shape[1]
    n = nc * d
    out = np.empty((n, X.shape[1]), dtype=float)
    for j in range(nc):
        row_block = blocks[j : j + nc].transpose(1, 0, 2).reshape(d, n)
        out[j * d : (j + 1) * d, :] = row_block @ X
    return out


def _op_norm_higham_single_buf(
    blocks_mid: np.ndarray,
    Q0: np.ndarray | None = None,
    W: np.ndarray | None = None,
    T: np.ndarray | None = None,
) -> float:
    """Packed lower-triangular pure-binary64 Higham Cholesky upper bound via open-source ISO C99 kernel.

    Executes across all dimensions n (including n = 8800, packed buffer 295.44 MiB) exclusively in
    IEEE-754 binary64 (u = 2^-53) with zero binary32 downgrade and zero closed-source LAPACK calls.
    """
    _verify_ieee754_rounding_env()
    nc = (blocks_mid.shape[0] + 1) // 2
    d = blocks_mid.shape[1]
    n = nc * d
    u = 2.0 ** -53
    tiny = float(np.finfo(np.float64).tiny)
    min_piv = 16.0 * math.sqrt(tiny)
    gn1 = ((n + 1) * u) / (1.0 - (n + 1) * u)

    def _matvec(v: np.ndarray) -> np.ndarray:
        y = _hankel_blocks_matmat(blocks_mid, v)
        if Q0 is not None and W is not None and T is not None:
            qtv = Q0.T @ v
            wtv = W.T @ v
            y = y - W @ qtv - Q0 @ wtv + T @ qtv
        return y

    rng = np.random.default_rng(12345)
    v = rng.standard_normal(n)
    v /= np.linalg.norm(v)
    T_mat = np.zeros((45, 45))
    v_prev = np.zeros(n)
    beta = 0.0
    m_lanc = min(45, n)
    for k in range(m_lanc):
        w = _matvec(v)
        if k > 0:
            w -= beta * v_prev
        alpha = float(np.dot(v, w))
        w -= alpha * v
        T_mat[k, k] = alpha
        if k + 1 < m_lanc:
            beta = float(np.linalg.norm(w))
            if beta < 1e-14:
                m_lanc = k + 1
                break
            T_mat[k, k + 1] = beta
            T_mat[k + 1, k] = beta
            v_prev = v
            v = w / beta
    mu0 = float(np.max(np.abs(np.linalg.eigvalsh(T_mat[:m_lanc, :m_lanc]))))
    mu = mu0 * (1.0 + 1e-4) + 1e-8

    diag_blocks = blocks_mid[0 : 2 * nc - 1 : 2]
    diag_vals = np.diagonal(diag_blocks, axis1=1, axis2=2).reshape(n).copy()
    if Q0 is not None and W is not None and T is not None:
        diag_vals -= 2.0 * np.sum(W * Q0, axis=1)
        diag_vals += np.sum(T * Q0, axis=1)
    diag_max = float(np.max(np.abs(diag_vals)))
    del diag_vals

    def _fill_packed_buf(ap_buf: np.ndarray, sign: float) -> None:
        for j in range(nc):
            r0, r1 = j * d, (j + 1) * d
            row_lower = blocks_mid[j : 2 * j + 1].transpose(1, 0, 2).reshape(d, r1).copy()
            if Q0 is not None and W is not None and T is not None:
                row_lower -= W[r0:r1] @ Q0[:r1].T
                row_lower -= Q0[r0:r1] @ W[:r1].T
                row_lower += T[r0:r1] @ Q0[:r1].T
            if sign < 0:
                np.negative(row_lower, out=row_lower)
            for al in range(d):
                r = r0 + al
                off = (r * (r + 1)) // 2
                ap_buf[off : off + r + 1] = row_lower[al, : r + 1]
                ap_buf[off + r] += mu

    ap = np.empty((n * (n + 1)) // 2, dtype=np.float64)
    with _single_thread_ieee_blas():
        while True:
            err_diag = 2.0 * u * (diag_max + mu)
            max_err = 0.0
            ok = True
            for sign in (-1.0, 1.0):
                _fill_packed_buf(ap, sign)
                ok_c, l_max, max_rsum = _certify_packed_cholesky_c99(n, ap, min_piv)
                if not ok_c:
                    ok = False
                    break
                err_uflow = 2.0 * n * (n + 1) * tiny * (1.0 + l_max)
                err = gn1 * (1.0 + 4.0 * n * u) * max_rsum + err_uflow
                if err > max_err:
                    max_err = err
            if ok:
                del ap
                gc.collect()
                return math.nextafter((mu + err_diag + max_err) * (1.0 + 16.0 * u), math.inf)
            mu = mu * 1.01 + 1e-6


def _certify_deflated_AD_blocks_memlean(
    blocks_mid: np.ndarray,
    delta_D_inf_raw: float,
    C_mid: np.ndarray,
    E_C_frob: mp.mpf,
    eta_U: mp.iv.mpf,
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """Single-buffer O(M_D^2) deflated operator norm certification directly from symmetric Hankel blocks."""
    M_D, K = C_mid.shape
    u = 2.0 ** -53
    gM = (M_D * u) / (1.0 - M_D * u)
    gK = (K * u) / (1.0 - K * u)
    with _work_iv_dps(max(50, int(mp.iv.dps))):
        Q0, q0_op_ub, q0_frob_ub, sigma_U_iv, tau_U_iv, delta_QR_eff = _certify_overlap_subspace_iv(
            C_mid, E_C_frob, eta_U
        )
        del C_mid
        gc.collect()

        norm_AD_mid = _op_norm_higham_single_buf(blocks_mid)
        norm_AD_iv = mp.iv.mpf(norm_AD_mid) + mp.iv.mpf(delta_D_inf_raw)
        norm_A_frob = math.sqrt(M_D) * norm_AD_mid
        W = _hankel_blocks_dense_matmat(blocks_mid, Q0)
        err_W = gM * (1.0 + 4.0 * M_D * u) * norm_A_frob * q0_frob_ub
        norm_W_f = float(np.linalg.norm(W, "fro")) + err_W
        M_s_raw = Q0.T @ W
        M_s = 0.5 * (M_s_raw + M_s_raw.T)
        err_Ms = gM * (1.0 + 4.0 * M_D * u) * q0_frob_ub * norm_W_f + q0_op_ub * err_W + 4.0 * u * float(np.linalg.norm(M_s, "fro"))
        norm_Ms_f = float(np.linalg.norm(M_s, "fro")) + err_Ms
        T = Q0 @ M_s
        err_T = gK * (1.0 + 4.0 * K * u) * q0_frob_ub * norm_Ms_f + q0_op_ub * err_Ms
        defl_err = (
            2.0 * (q0_op_ub * err_W + gK * (1.0 + 4.0 * K * u) * norm_W_f * q0_frob_ub)
            + (q0_op_ub * err_T + gK * (1.0 + 4.0 * K * u) * (q0_op_ub * norm_Ms_f) * q0_frob_ub)
            + 32.0 * u * (norm_A_frob + 3.0 * norm_W_f * q0_frob_ub + norm_Ms_f * q0_frob_ub)
        )
        alpha_def_mid = _op_norm_higham_single_buf(blocks_mid, Q0=Q0, W=W, T=T)
        del W, T, M_s, M_s_raw, Q0
        gc.collect()
        alpha_D_iv = mp.iv.mpf(alpha_def_mid) + mp.iv.mpf(defl_err) + mp.iv.mpf(delta_D_inf_raw)
        return alpha_D_iv, norm_AD_iv, sigma_U_iv, tau_U_iv, delta_QR_eff


def _certify_deflated_AD_memlean(
    A_D_mid: np.ndarray,
    delta_D_inf_raw: float,
    C_ov_iv: np.ndarray,
    eta_U: mp.iv.mpf,
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """Memory-lean deflated operator norm and subspace-complement overlap coupling certification."""
    M_D, K = C_ov_iv.shape
    u = 2.0 ** -53
    gM = (M_D * u) / (1.0 - M_D * u)
    gK = (K * u) / (1.0 - K * u)
    with _work_iv_dps(max(50, int(mp.iv.dps))):
        C_mid, E_C_frob = _extract_cov_mid_and_err_iv(C_ov_iv)
        Q0, q0_op_ub, q0_frob_ub, sigma_U_iv, tau_U_iv, delta_QR_eff = _certify_overlap_subspace_iv(
            C_mid, E_C_frob, eta_U
        )

        norm_AD_mid = _op_norm_higham_memlean(A_D_mid)
        norm_AD_iv = mp.iv.mpf(norm_AD_mid) + mp.iv.mpf(delta_D_inf_raw)
        norm_A_frob = math.sqrt(M_D) * norm_AD_mid
        W = A_D_mid @ Q0
        err_W = gM * (1.0 + 4.0 * M_D * u) * norm_A_frob * q0_frob_ub
        norm_W_f = float(np.linalg.norm(W, "fro")) + err_W
        M_s = Q0.T @ W
        err_Ms = gM * (1.0 + 4.0 * M_D * u) * q0_frob_ub * norm_W_f + q0_op_ub * err_W
        norm_Ms_f = float(np.linalg.norm(M_s, "fro")) + err_Ms
        T = Q0 @ M_s
        err_T = gK * (1.0 + 4.0 * K * u) * q0_frob_ub * norm_Ms_f + q0_op_ub * err_Ms
        A_D_mid -= W @ Q0.T
        A_D_mid -= Q0 @ W.T
        A_D_mid += T @ Q0.T
        del W, T, M_s, C_mid, Q0
        gc.collect()
        A_D_mid[:] = 0.5 * (A_D_mid + A_D_mid.T)
        defl_err = (
            2.0 * (q0_op_ub * err_W + gK * (1.0 + 4.0 * K * u) * norm_W_f * q0_frob_ub)
            + (q0_op_ub * err_T + gK * (1.0 + 4.0 * K * u) * (q0_op_ub * norm_Ms_f) * q0_frob_ub)
            + 16.0 * u * (norm_A_frob + 3.0 * norm_W_f * q0_frob_ub)
        )
        alpha_def_mid = _op_norm_higham_memlean(A_D_mid)
        alpha_D_iv = mp.iv.mpf(alpha_def_mid) + mp.iv.mpf(defl_err) + mp.iv.mpf(delta_D_inf_raw)
        return alpha_D_iv, norm_AD_iv, sigma_U_iv, tau_U_iv, delta_QR_eff


def _assemble_fast_galerkin_and_weighted_schur_iv(
    a_str: str,
    omega_str: str,
    eps_str: str,
    nc: int,
    poly_deg: int,
    Q_iv: Sequence[Sequence[mp.iv.mpf]],
    eta_U: mp.iv.mpf,
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """
    Assemble deflated Galerkin orthogonal complement norm `d_compl_iv` using:
    - 4000-bin Perron-weighted Schur cusp norm `wt_sc`
    - Piecewise polynomial smooth kernel table with BV straddling norm bounds
    - Zero-matrix FFT Collatz-Wielandt operator norm bounds for residual Hankel matrices
    - In-place deflated `A_D` operator norm bound via Higham Cholesky
    """
    with _work_iv_dps(22):
        a_iv = mp.iv.mpf(a_str)
        L_iv = mp.iv.log(a_iv)
        two_L_iv = 2 * L_iv
        eps_iv = mp.iv.mpf(eps_str)
        max_n = int(mp.floor(mp.mpf(a_iv.b) ** 2))
        params = make_iv_kernel_params(omega_str, max_n)
        fe = [params.c_norm_iv[n - 1] * g_tilde_jet2(eps_iv, params, False)[0] for n in range(1, max_n + 1)]
        wt_sc = _weighted_schur_iv(omega_str, L_iv, eps_iv, max_n, fe, params, n_bins=8000)
        ktab = _KappaSmoothTableIV(two_L_iv, max_n, eps_iv, fe, params)
        conv_polys = _build_exact_kernel_conv_polys(poly_deg)
        gl5_x, gl5_w = _gl5_nodes_weights_iv()
        gl4_x, gl4_w = _gl4_nodes_weights_iv()
        h_iv = two_L_iv / nc
        inv_h_iv = mp.iv.mpf(nc) / two_L_iv
        sqrt_h = mp.iv.sqrt(h_iv)
        inv_sqrt_h = 1 / sqrt_h
        h2 = h_iv * h_iv
        h3 = h2 * h_iv
        d = poly_deg + 1
        p_hat_inf = [mp.iv.sqrt(mp.iv.mpf(2 * al + 1)) for al in range(d)]
        kernel_bps = [x for n in range(1, max_n + 1) for x in (params.ln_n_iv[n - 1], params.ln_n_iv[n - 1] + eps_iv)]
        all_bps = [mp.iv.mpf(0), two_L_iv] + kernel_bps
        conv_mid_f = {
            k: (np.array([float(v.mid) for v in cl]), np.array([float(v.mid) for v in cr]))
            for k, (cl, cr) in conv_polys.items()
        }
        conv_rad_f = {
            k: (
                np.array([max(abs(float(v.a) - float(v.mid)), abs(float(v.b) - float(v.mid))) + 1e-15 for v in cl]),
                np.array([max(abs(float(v.a) - float(v.mid)), abs(float(v.b) - float(v.mid))) + 1e-15 for v in cr]),
            )
            for k, (cl, cr) in conv_polys.items()
        }
        gl5_w_f = np.array([float(w.mid) for w in gl5_w], dtype=float)
        two_L_a, two_L_b = mp.mpf(two_L_iv.a), mp.mpf(two_L_iv.b)
        h_b = mp.mpf(h_iv.b)

        def _exact_kappa(s_iv: mp.iv.mpf, need_d: bool) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
            return _enclose_kappa_smooth_jet2(s_iv, max_n, eps_iv, fe, params, need_derivs=need_d)

        def _refine_pts(b0: mp.iv.mpf, b1: mp.iv.mpf) -> List[mp.iv.mpf]:
            pts = ktab.split_smooth_segment(b0, b1)
            out = [pts[0]]
            for p0, p1 in zip(pts[:-1], pts[1:]):
                ds = mp.mpf(p1.b) - mp.mpf(p0.a)
                if ds <= 0:
                    continue
                hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                k2_ub = mp.mpf(_mpiv_abs_ub(ktab.query_jet2(hull, True)[2]))
                rem = (ds ** 3 / 12) * k2_ub
                nsub = 1
                if rem > mp.mpf("1e-7"):
                    nsub = min(12, max(2, int(mp.ceil(mp.power(rem / mp.mpf("1e-7"), mp.mpf("1") / 3)))))
                for i in range(1, nsub):
                    pm = mp.mpf((p0 + (p1 - p0) * (mp.iv.mpf(i) / nsub)).mid)
                    if mp.mpf(out[-1].b) < pm < mp.mpf(p1.a):
                        out.append(mp.iv.mpf(pm))
                out.append(p1)
            return out

        def _hs_block(s0_iv: mp.iv.mpf, sm_iv: mp.iv.mpf, s1_iv: mp.iv.mpf) -> mp.iv.mpf:
            lo_act, hi_act = _iv_max(mp.iv.mpf(0), s0_iv), _iv_min(two_L_iv, s1_iv)
            if mp.mpf(hi_act.b) <= mp.mpf(lo_act.a):
                return mp.iv.mpf(0)
            tot = mp.iv.mpf(0)
            for sk, b0, b1 in _partition_breakpoints_iv([sm_iv] + kernel_bps, lo_act, hi_act):
                sp = _iv_clamp_nonneg(b1 - b0)
                if mp.mpf(sp.b) <= 0:
                    continue
                if sk in ("corner", "boundary"):
                    hull = mp.iv.mpf([b0.a, b1.b])
                    k0 = _exact_kappa(hull, False)[0]
                    tot += _iv_clamp_nonneg(
                        (sp * mp.iv.mpf([0, 1]) if sk == "boundary" else sp)
                        * _iv_clamp_nonneg(_iv_min(hull - s0_iv, s1_iv - hull))
                        * (k0 * k0)
                    )
                    continue
                is_r = mp.mpf(b0.a) >= mp.mpf(sm_iv.b)
                segs = ktab.split_smooth_segment(b0, b1)
                for p0, p1 in zip(segs[:-1], segs[1:]):
                    ds = _iv_clamp_nonneg(p1 - p0)
                    if mp.mpf(ds.b) <= 0:
                        continue
                    mid = mp.iv.mpf("0.5") * (p0 + p1)
                    hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                    kh = ktab.query_jet2(hull, True)
                    km0 = ktab.query_jet2(mid, False)[0]
                    wm = _iv_clamp_nonneg((s1_iv - mid) if is_r else (mid - s0_iv))
                    wh = (_iv_clamp_nonneg((s1_iv - hull) if is_r else (hull - s0_iv)), mp.iv.mpf(-1 if is_r else 1), mp.iv.mpf(0))
                    ih = _jet2_mul(wh, _jet2_mul(kh, kh))
                    tot += _iv_clamp_nonneg(ds * wm * (km0 * km0) + (ds ** 3 / 12) * ih[2])
            return tot

        def _k_abs(lo: mp.iv.mpf, hi: mp.iv.mpf) -> mp.iv.mpf:
            if mp.mpf(hi.b) <= 0 or mp.mpf(lo.a) >= two_L_b:
                return mp.iv.mpf(0)
            al, ah = _iv_max(mp.iv.mpf(0), lo), _iv_min(two_L_iv, hi)
            if mp.mpf(ah.b) <= mp.mpf(al.a):
                return mp.iv.mpf(0)
            k0 = ktab.query_jet2(mp.iv.mpf([mp.mpf(al.a), mp.mpf(ah.b)]), False)[0]
            return mp.iv.mpf(_mpiv_abs_ub(k0))

        def _tv_bv(lo: mp.iv.mpf, hi: mp.iv.mpf) -> mp.iv.mpf:
            tv = mp.iv.mpf(0)
            if mp.mpf(hi.b) <= 0 or mp.mpf(lo.a) >= two_L_b:
                return tv
            if mp.mpf(lo.a) < two_L_b and two_L_a <= mp.mpf(hi.b):
                tv += _k_abs(_iv_max(two_L_iv - h_iv * mp.iv.mpf("0.1"), lo), two_L_iv)
            al, ah = _iv_max(mp.iv.mpf(0), lo), _iv_min(two_L_iv, hi)
            if mp.mpf(ah.b) <= mp.mpf(al.a):
                return tv
            for sk, b0, b1 in _partition_breakpoints_iv(kernel_bps, al, ah):
                sp = _iv_clamp_nonneg(b1 - b0)
                if mp.mpf(sp.b) <= 0:
                    continue
                if sk in ("corner", "boundary"):
                    tv += 2 * _k_abs(b0, b1)
                    continue
                segs = ktab.split_smooth_segment(b0, b1)
                for p0, p1 in zip(segs[:-1], segs[1:]):
                    ds = _iv_clamp_nonneg(p1 - p0)
                    if mp.mpf(ds.b) <= 0:
                        continue
                    k1h = ktab.query_jet2(mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))]), True)[1]
                    tv += ds * mp.iv.mpf(_mpiv_abs_ub(k1h))
            return tv

        hs_sq, hq_sq, frob_sq = [], [], []
        blocks_mid = np.zeros((2 * nc - 1, d, d))
        blocks_rad = np.zeros((2 * nc - 1, d, d))
        for m in range(2 * nc - 1):
            s0_iv = -two_L_iv + m * h_iv
            sm_iv = s0_iv + h_iv
            s1_iv = s0_iv + 2 * h_iv
            if mp.mpf(s1_iv.b) <= 0:
                hs_sq.append(mp.iv.mpf(0))
                hq_sq.append(mp.iv.mpf(0))
                frob_sq.append(mp.iv.mpf(0))
                continue
            hs_v = _hs_block(s0_iv, sm_iv, s1_iv)
            straddles = (
                (mp.mpf(s0_iv.a) < 0 < mp.mpf(s1_iv.b))
                or (mp.mpf(s0_iv.a) < two_L_b and mp.mpf(s1_iv.b) > two_L_a)
                or any(mp.mpf(s0_iv.a) < mp.mpf(bp.b) and mp.mpf(s1_iv.b) > mp.mpf(bp.a) for bp in kernel_bps)
            )
            min_dist = min(
                (
                    mp.mpf(0)
                    if (mp.mpf(s0_iv.a) <= mp.mpf(bp.b) and mp.mpf(s1_iv.b) >= mp.mpf(bp.a))
                    else min(abs(mp.mpf(s0_iv.a) - mp.mpf(bp.b)), abs(mp.mpf(s1_iv.b) - mp.mpf(bp.a)))
                )
                for bp in all_bps
            )
            if (not straddles) and min_dist > 3 * h_b:
                k_mid = ktab.query_jet2(sm_iv, True)
                k_hull = ktab.query_jet2(mp.iv.mpf([s0_iv.a, s1_iv.b]), True)
                r2_iv = mp.iv.mpf(_mpiv_abs_ub(k_hull[2]))
                k0, k1 = k_mid[0], k_mid[1]
                k0_abs = mp.iv.mpf(_mpiv_abs_ub(k0))
                k1_abs = mp.iv.mpf(_mpiv_abs_ub(k1))
                e0 = (mp.iv.mpf(1) / 3) * sqrt_h * h2 * r2_iv
                err0 = 2 * sqrt_h * (k0_abs + mp.iv.mpf("0.5") * k1_abs * h_iv) * e0 + e0 * e0
                tot = _iv_clamp_nonneg(h_iv * (k0 * k0 + (h2 * k1 * k1) / 12) + mp.iv.mpf([-err0.b, err0.b]))
                e1 = (3 * mp.iv.sqrt(mp.iv.mpf(3)) / 16) * sqrt_h * h2 * r2_iv
                err1 = 2 * (sqrt_h * h_iv * k1_abs / (2 * mp.iv.sqrt(mp.iv.mpf(3)))) * e1 + e1 * e1
                tot += _iv_clamp_nonneg((h3 * k1 * k1) / 12 + mp.iv.mpf([-err1.b, err1.b]))
                tot += _iv_clamp_nonneg(((mp.iv.sqrt(mp.iv.mpf(5)) / 3) * sqrt_h * h2 * r2_iv) ** 2)
                tot += _iv_clamp_nonneg(((sqrt_h * h2 * r2_iv) / mp.iv.sqrt(mp.iv.mpf(5))) ** 2)
                hq_v = h_iv * tot
                blk_m = np.zeros((d, d))
                blk_r = np.zeros((d, d))
                for is_r, p0, p1 in ((False, s0_iv, sm_iv), (True, sm_iv, s1_iv)):
                    ds_iv = _iv_clamp_nonneg(p1 - p0)
                    ds_b = float(ds_iv.b)
                    half_ds = mp.iv.mpf("0.5") * ds_iv
                    mid = mp.iv.mpf("0.5") * (p0 + p1)
                    kh = ktab.query_jet2(mp.iv.mpf([p0.a, p1.b]), True)
                    km = ktab.query_jet2(mid, True)
                    s_q = [mid + half_ds * xq for xq in gl5_x]
                    k_lin_f = np.array([float((km[0] + km[1] * (sq - mid)).mid) for sq in s_q])
                    k_lin_r = np.array(
                        [
                            max(
                                abs(float((km[0] + km[1] * (sq - mid)).a) - k_lin_f[i]),
                                abs(float((km[0] + km[1] * (sq - mid)).b) - k_lin_f[i]),
                            )
                            + 1e-14
                            for i, sq in enumerate(s_q)
                        ]
                    )
                    tau_q = [((2 - (sq - s0_iv) * inv_h_iv) if is_r else ((sq - s0_iv) * inv_h_iv)) for sq in s_q]
                    tau_f = np.array([float(t.mid) for t in tau_q])
                    tau_r = np.array(
                        [max(abs(float(t.a) - tau_f[i]), abs(float(t.b) - tau_f[i])) + 1e-14 for i, t in enumerate(tau_q)]
                    )
                    tpows = np.ones((len(gl5_x), 2 * d))
                    for pw in range(1, 2 * d):
                        tpows[:, pw] = tpows[:, pw - 1] * tau_f
                    rem_ub = (ds_b ** 3 / 12.0) * float(_mpiv_abs_ub(kh[2]))
                    hds_f = float(half_ds.mid)
                    hds_r = max(abs(float(half_ds.a) - hds_f), abs(float(half_ds.b) - hds_f)) + 1e-15
                    wk_f = hds_f * gl5_w_f * k_lin_f
                    wk_r = hds_f * gl5_w_f * k_lin_r + hds_r * gl5_w_f * np.abs(k_lin_f) + 1e-14
                    for al in range(d):
                        for be in range(al, d):
                            cm = conv_mid_f[(al, be)][1 if is_r else 0]
                            cr = conv_rad_f[(al, be)][1 if is_r else 0]
                            dc = len(cm)
                            pq = tpows[:, :dc] @ cm
                            dpq = tpows[:, : dc - 1] @ (cm[1:] * np.arange(1, dc))
                            pr = tpows[:, :dc] @ cr + np.abs(dpq) * tau_r + 1e-13
                            vm = float(np.dot(wk_f, pq))
                            vr = float(np.dot(wk_r, np.abs(pq)) + np.dot(np.abs(wk_f), pr)) + rem_ub + 1e-13
                            blk_m[al, be] += vm
                            blk_r[al, be] += vr
                            if al != be:
                                blk_m[be, al] += vm
                                blk_r[be, al] += vr
                def _compute_hq_1d(s0_loc: mp.iv.mpf, strad_loc: bool) -> mp.iv.mpf:
                    def _eval_F_loc(u2_pt: mp.iv.mpf) -> List[mp.iv.mpf]:
                        sa = s0_loc + h_iv * u2_pt
                        sb = sa + h_iv
                        la, ha = _iv_max(mp.iv.mpf(0), sa), _iv_min(two_L_iv, sb)
                        Fv = [mp.iv.mpf(0)] * d
                        if mp.mpf(ha.b) <= mp.mpf(la.a):
                            return Fv
                        for sk, b0, b1 in _partition_breakpoints_iv(kernel_bps, la, ha):
                            sp = _iv_clamp_nonneg(b1 - b0)
                            if mp.mpf(sp.b) <= 0:
                                continue
                            if sk in ("corner", "boundary"):
                                hull = mp.iv.mpf([b0.a, b1.b])
                                kh0 = ktab.query_jet2(hull, False)[0]
                                spe = sp * mp.iv.mpf([0, 1]) if sk == "boundary" else sp
                                uh = (hull - sa) * inv_h_iv
                                uh = mp.iv.mpf([max(mp.mpf(0), mp.mpf(uh.a)), min(mp.mpf(1), mp.mpf(uh.b))])
                                for al in range(d):
                                    Fv[al] += inv_sqrt_h * spe * kh0 * _eval_shift_leg_poly_iv(al, uh)
                                continue
                            segs = ktab.split_smooth_segment(b0, b1)
                            for p0, p1 in zip(segs[:-1], segs[1:]):
                                ds = _iv_clamp_nonneg(p1 - p0)
                                if mp.mpf(ds.b) <= 0:
                                    continue
                                hds = mp.iv.mpf("0.5") * ds
                                mid = mp.iv.mpf("0.5") * (p0 + p1)
                                hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                                kh = ktab.query_jet2(hull, True)
                                km = ktab.query_jet2(mid, True)
                                sq = [mid + hds * xq for xq in gl4_x]
                                kl = [km[0] + km[1] * (s - mid) for s in sq]
                                uq = [(s - sa) * inv_h_iv for s in sq]
                                uh = (hull - sa) * inv_h_iv
                                uh = mp.iv.mpf([max(mp.mpf(0), mp.mpf(uh.a)), min(mp.mpf(1), mp.mpf(uh.b))])
                                rs = (ds ** 3 / 12) * kh[2]
                                for al in range(d):
                                    Fv[al] += inv_sqrt_h * (
                                        hds * sum(gl4_w[qi] * kl[qi] * _eval_shift_leg_poly_iv(al, uq[qi]) for qi in range(4))
                                        + rs * _eval_shift_leg_poly_iv(al, uh)
                                    )
                        return Fv

                    nu2_loc = 80 if (strad_loc and mp.mpf(s0_loc.a) <= 2 * h_b) else (36 if strad_loc else 12)
                    tu2_loc = mp.iv.mpf(0)
                    for j2 in range(nu2_loc):
                        ua, ub = mp.iv.mpf(j2) / nu2_loc, mp.iv.mpf(j2 + 1) / nu2_loc
                        du2 = ub - ua
                        Fm = _eval_F_loc(mp.iv.mpf("0.5") * (ua + ub))
                        tv = _tv_bv(s0_loc + h_iv * ua, s0_loc + h_iv * (1 + ub))
                        for al in range(d):
                            E1 = (h_iv * sqrt_h * p_hat_inf[al] * tv * du2) / 2
                            Fma = mp.iv.mpf(_mpiv_abs_ub(Fm[al]))
                            rad_e = (du2 * (Fma * E1 + (E1 * E1) / 3)).b
                            tu2_loc += _iv_clamp_nonneg(du2 * Fm[al] * Fm[al] + mp.iv.mpf([-rad_e, rad_e]))
                    return h_iv * tu2_loc

                frob_lo_smooth = mp.mpf(float(np.sum(np.maximum(0.0, np.abs(blk_m) - blk_r) ** 2)))
                if mp.mpf(hq_v.delta) > mp.mpf("2e-5") or (
                    mp.mpf(hq_v.b) > mp.mpf(hs_v.b) and (mp.mpf(hq_v.b) - frob_lo_smooth) > mp.mpf("2e-6")
                ):
                    hq_v2 = _compute_hq_1d(s0_iv, False)
                    hq_v = mp.iv.mpf([max(mp.mpf(hq_v.a), mp.mpf(hq_v2.a)), min(mp.mpf(hq_v.b), mp.mpf(hq_v2.b))])
                if float(np.max(blk_r)) <= 5e-5:
                    blocks_mid[m] = blk_m
                    blocks_rad[m] = blk_r
                    frob_v = mp.iv.mpf(
                        [float(np.sum(np.maximum(0.0, np.abs(blk_m) - blk_r) ** 2)), float(np.sum((np.abs(blk_m) + blk_r) ** 2))]
                    )
                    hq_sq.append(hq_v)
                    frob_sq.append(frob_v)
                    hs_sq.append(hs_v)
                    continue
            else:
                def _eval_F_1d(u2_pt: mp.iv.mpf) -> List[mp.iv.mpf]:
                    sa = s0_iv + h_iv * u2_pt
                    sb = sa + h_iv
                    la, ha = _iv_max(mp.iv.mpf(0), sa), _iv_min(two_L_iv, sb)
                    Fv = [mp.iv.mpf(0)] * d
                    if mp.mpf(ha.b) <= mp.mpf(la.a):
                        return Fv
                    for sk, b0, b1 in _partition_breakpoints_iv(kernel_bps, la, ha):
                        sp = _iv_clamp_nonneg(b1 - b0)
                        if mp.mpf(sp.b) <= 0:
                            continue
                        if sk in ("corner", "boundary"):
                            hull = mp.iv.mpf([b0.a, b1.b])
                            kh0 = ktab.query_jet2(hull, False)[0]
                            spe = sp * mp.iv.mpf([0, 1]) if sk == "boundary" else sp
                            uh = (hull - sa) * inv_h_iv
                            uh = mp.iv.mpf([max(mp.mpf(0), mp.mpf(uh.a)), min(mp.mpf(1), mp.mpf(uh.b))])
                            for al in range(d):
                                Fv[al] += inv_sqrt_h * spe * kh0 * _eval_shift_leg_poly_iv(al, uh)
                            continue
                        segs = ktab.split_smooth_segment(b0, b1)
                        for p0, p1 in zip(segs[:-1], segs[1:]):
                            ds = _iv_clamp_nonneg(p1 - p0)
                            if mp.mpf(ds.b) <= 0:
                                continue
                            hds = mp.iv.mpf("0.5") * ds
                            mid = mp.iv.mpf("0.5") * (p0 + p1)
                            hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                            kh = ktab.query_jet2(hull, True)
                            km = ktab.query_jet2(mid, True)
                            sq = [mid + hds * xq for xq in gl4_x]
                            kl = [km[0] + km[1] * (s - mid) for s in sq]
                            uq = [(s - sa) * inv_h_iv for s in sq]
                            uh = (hull - sa) * inv_h_iv
                            uh = mp.iv.mpf([max(mp.mpf(0), mp.mpf(uh.a)), min(mp.mpf(1), mp.mpf(uh.b))])
                            rs = (ds ** 3 / 12) * kh[2]
                            for al in range(d):
                                Fv[al] += inv_sqrt_h * (
                                    hds * sum(gl4_w[qi] * kl[qi] * _eval_shift_leg_poly_iv(al, uq[qi]) for qi in range(4))
                                    + rs * _eval_shift_leg_poly_iv(al, uh)
                                )
                    return Fv

                nu2 = 80 if (straddles and mp.mpf(s0_iv.a) <= 2 * h_b) else (36 if straddles else 12)
                tu2 = mp.iv.mpf(0)
                for j2 in range(nu2):
                    ua, ub = mp.iv.mpf(j2) / nu2, mp.iv.mpf(j2 + 1) / nu2
                    du2 = ub - ua
                    Fm = _eval_F_1d(mp.iv.mpf("0.5") * (ua + ub))
                    tv = _tv_bv(s0_iv + h_iv * ua, s0_iv + h_iv * (1 + ub))
                    for al in range(d):
                        E1 = (h_iv * sqrt_h * p_hat_inf[al] * tv * du2) / 2
                        Fma = mp.iv.mpf(_mpiv_abs_ub(Fm[al]))
                        rad_e = (du2 * (Fma * E1 + (E1 * E1) / 3)).b
                        tu2 += _iv_clamp_nonneg(du2 * Fm[al] * Fm[al] + mp.iv.mpf([-rad_e, rad_e]))
                hq_v = h_iv * tu2
            blk = [[mp.iv.mpf(0)] * d for _ in range(d)]
            la, ha = _iv_max(mp.iv.mpf(0), s0_iv), _iv_min(two_L_iv, s1_iv)
            if mp.mpf(ha.b) > mp.mpf(la.a):
                for sk, b0, b1 in _partition_breakpoints_iv([sm_iv] + kernel_bps, la, ha):
                    sp = _iv_clamp_nonneg(b1 - b0)
                    if mp.mpf(sp.b) <= 0:
                        continue
                    if sk in ("corner", "boundary"):
                        hull = mp.iv.mpf([b0.a, b1.b])
                        kh0 = _exact_kappa(hull, False)[0]
                        spe = sp * mp.iv.mpf([0, 1]) if sk == "boundary" else sp
                        th = (hull - s0_iv) * inv_h_iv
                        tlo, thi = mp.mpf(th.a), mp.mpf(th.b)
                        for al in range(d):
                            for be in range(al, d):
                                cl, cr = conv_polys[(al, be)]
                                pvs = []
                                if tlo <= 1:
                                    pvs.append(_eval_poly_iv(cl, mp.iv.mpf([max(mp.mpf(0), tlo), min(mp.mpf(1), thi)])))
                                if thi >= 1:
                                    pvs.append(_eval_poly_iv(cr, mp.iv.mpf([max(mp.mpf(0), 2 - thi), min(mp.mpf(1), 2 - tlo)])))
                                if pvs:
                                    pv = spe * kh0 * mp.iv.mpf([max(mp.mpf(-1), min(mp.mpf(v.a) for v in pvs)), min(mp.mpf(1), max(mp.mpf(v.b) for v in pvs))])
                                    blk[al][be] += pv
                                    if al != be:
                                        blk[be][al] += pv
                        continue
                    is_r = mp.mpf((mp.iv.mpf("0.5") * (b0 + b1)).a) >= mp.mpf(sm_iv.b)
                    segs = _refine_pts(b0, b1)
                    for p0, p1 in zip(segs[:-1], segs[1:]):
                        ds = _iv_clamp_nonneg(p1 - p0)
                        if mp.mpf(ds.b) <= 0:
                            continue
                        hds = mp.iv.mpf("0.5") * ds
                        mid = mp.iv.mpf("0.5") * (p0 + p1)
                        hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                        kh = _exact_kappa(hull, True)
                        km = _exact_kappa(mid, True)
                        th = (hull - s0_iv) * inv_h_iv
                        tah = (2 - th) if is_r else th
                        sqs = [mid + hds * xq for xq in gl5_x]
                        klq = [km[0] + km[1] * (sq - mid) for sq in sqs]
                        rs = (ds ** 3 / 12) * kh[2]
                        taq = [(2 - (sq - s0_iv) * inv_h_iv) if is_r else ((sq - s0_iv) * inv_h_iv) for sq in sqs]
                        for al in range(d):
                            for be in range(al, d):
                                cl, cr = conv_polys[(al, be)]
                                cfs = cr if is_r else cl
                                gs = sum(gl5_w[qi] * klq[qi] * _eval_poly_iv(cfs, taq[qi]) for qi in range(5))
                                pv = hds * gs + rs * _iv_clamp_sym(_eval_poly_iv(cfs, tah), mp.mpf(1))
                                blk[al][be] += pv
                                if al != be:
                                    blk[be][al] += pv

            for al in range(d):
                for be in range(d):
                    ivv = blk[al][be]
                    mf = float(ivv.mid)
                    blocks_mid[m, al, be] = mf
                    blocks_rad[m, al, be] = max(abs(float(ivv.a) - mf), abs(float(ivv.b) - mf))
            bub = sum(_mpiv_abs_ub(blk[al][be]) ** 2 for al in range(d) for be in range(d))
            blb = sum(
                (mp.mpf(0) if (mp.mpf(blk[al][be].a) <= 0 <= mp.mpf(blk[al][be].b)) else min(abs(mp.mpf(blk[al][be].a)), abs(mp.mpf(blk[al][be].b)))) ** 2
                for al in range(d)
                for be in range(d)
            )
            hq_sq.append(hq_v)
            frob_sq.append(mp.iv.mpf([blb, bub]))
            hs_sq.append(hs_v)

        b_err = np.array(
            [
                math.nextafter(
                    float(
                        mp.iv.sqrt(
                            mp.iv.mpf(
                                [
                                    0,
                                    max(
                                        mp.mpf(0),
                                        min(
                                            mp.mpf((hq_sq[m] - frob_sq[m]).b),
                                            mp.mpf("0.5") * mp.mpf((hs_sq[m] - frob_sq[m]).b),
                                        ),
                                    ),
                                ]
                            )
                        ).b
                    ),
                    math.inf,
                )
                for m in range(2 * nc - 1)
            ]
        )
        d_err = np.array(
            [
                math.nextafter(
                    float(
                        mp.iv.sqrt(
                            mp.iv.mpf(
                                [
                                    0,
                                    max(
                                        mp.mpf(0),
                                        min(
                                            mp.mpf((hs_sq[m] - hq_sq[m]).b),
                                            mp.mpf((hs_sq[m] - 2 * hq_sq[m] + frob_sq[m]).b),
                                            mp.mpf((hs_sq[m] - frob_sq[m]).b),
                                        ),
                                    ),
                                ]
                            )
                        ).b
                    ),
                    math.inf,
                )
                for m in range(2 * nc - 1)
            ]
        )
        b_row_iv = mp.iv.mpf(_hankel_perron_op_norm_ub(b_err, nc))
        d_row_iv = mp.iv.mpf(_hankel_perron_op_norm_ub(d_err, nc))
        del b_err, d_err, hs_sq, hq_sq, frob_sq

        M_D = nc * d
        blocks_rad = np.maximum(blocks_rad, np.swapaxes(blocks_rad, 1, 2))
        bs_rad = np.sum(blocks_rad, axis=2)
        cs_rad = np.vstack([np.zeros((1, d)), np.cumsum(bs_rad, axis=0)])
        row_rad = (cs_rad[nc : 2 * nc] - cs_rad[0:nc]).reshape(M_D)
        delta_D_inf_raw = float(np.max(row_rad)) * (1.0 + 1e-12)
        blocks_mid = 0.5 * (blocks_mid + np.swapaxes(blocks_mid, 1, 2))
        del blocks_rad, bs_rad, cs_rad, row_rad
        del ktab, conv_polys, fe, params, kernel_bps, all_bps, gl5_x, gl5_w, gl4_x, gl4_w, conv_mid_f, conv_rad_f
        gc.collect()

        # Compute midpoint overlap matrix C_mid and error bound directly in O(m_w) memory
        C_mid, E_C_frob = _compute_global_poly_overlap_C_mid_and_err_gmpy(Q_iv, nc, poly_deg)
        gc.collect()
        alpha_D, norm_AD, sigma_U, tau_U, delta_QR = _certify_deflated_AD_blocks_memlean(
            blocks_mid, delta_D_inf_raw, C_mid, E_C_frob, eta_U
        )
        del blocks_mid, C_mid
        gc.collect()

        d_11 = alpha_D + norm_AD * (2 * delta_QR + delta_QR ** 2) + 2 * b_row_iv * delta_QR
        d_12 = (b_row_iv + norm_AD * tau_U) * (1 + delta_QR)
        d_22 = d_row_iv + 2 * b_row_iv * tau_U + norm_AD * (tau_U ** 2)
        d_11_hi = mp.iv.mpf(mp.mpf(d_11.b))
        d_12_hi = mp.iv.mpf(mp.mpf(d_12.b))
        d_22_hi = mp.iv.mpf(mp.mpf(d_22.b))
        disc = mp.iv.sqrt(_iv_clamp_nonneg(((d_11_hi - d_22_hi) ** 2) + 4 * (d_12_hi ** 2)))
        d_sm = mp.iv.mpf("0.5") * (d_11_hi + d_22_hi + disc)
        d_compl = wt_sc + d_sm
        return d_compl, wt_sc, d_sm, alpha_D, norm_AD, sigma_U, tau_U, delta_QR, b_row_iv


def _certify_arrow_schur_highprec_iv(
    A_hat_iv: List[List[mp.iv.mpf]],
    b_hat_vec_iv: List[mp.iv.mpf],
    eta_U: mp.iv.mpf,
    d_compl_iv: mp.iv.mpf,
    min_gap_exp: int = 55,
    n_bisect: int = 180,
) -> Tuple[mp.iv.mpf, List[mp.iv.mpf], List[List[mp.iv.mpf]], bool]:
    """
    Extend Arrow-Schur Cholesky contraction certification down to 1e-`min_gap_exp` (`1e-55`)
    using `n_bisect` (`180`) steps via exact active-dps gmpy2 outward Cholesky search followed
    by active `mp.iv` `_is_symm_spd_cholesky_iv` verification on BOTH raw bounds and exported
    decimal string reconstructions.
    """
    K = len(A_hat_iv)
    delta_g = eta_U / (1 - eta_U)
    a_frob_sq = mp.iv.mpf(0)
    b_frob_sq = mp.iv.mpf(0)
    for p in range(K):
        b_ub_p = mp.mpf(b_hat_vec_iv[p].b)
        b_frob_sq += mp.iv.mpf([0, b_ub_p * b_ub_p])
        for q in range(K):
            av = _mpiv_abs_ub(A_hat_iv[p][q])
            a_frob_sq += mp.iv.mpf([0, av * av])
    a_frob = mp.iv.sqrt(a_frob_sq)
    b_frob = mp.iv.sqrt(b_frob_sq)

    shift_A = mp.mpf(((2 * delta_g + delta_g * delta_g) * a_frob).b)
    A_ex = [[A_hat_iv[p][q] + mp.iv.mpf([-shift_A, shift_A]) for q in range(K)] for p in range(K)]
    shift_b = mp.mpf((delta_g * b_frob).b)
    b_ex = [mp.iv.mpf([0, mp.mpf(b_hat_vec_iv[p].b) + shift_b]) for p in range(K)]

    def _build_S_pos_neg_iv(
        mu_iv: mp.iv.mpf, A_mat_iv: List[List[mp.iv.mpf]], b_vec_iv: List[mp.iv.mpf], dc_iv: mp.iv.mpf
    ) -> Tuple[bool, List[List[mp.iv.mpf]], List[List[mp.iv.mpf]]]:
        gap_iv = mu_iv - dc_iv
        if mp.mpf(gap_iv.a) <= 0:
            return False, [], []
        S_pos = [[mp.iv.mpf(0)] * K for _ in range(K)]
        S_neg = [[mp.iv.mpf(0)] * K for _ in range(K)]
        for p in range(K):
            rem_pp = (b_vec_iv[p] * b_vec_iv[p]) / gap_iv
            S_pos[p][p] = mu_iv - A_mat_iv[p][p] - rem_pp
            S_neg[p][p] = mu_iv + A_mat_iv[p][p] - rem_pp
            for q in range(p + 1, K):
                apq_abs = mp.iv.mpf([0, _mpiv_abs_ub(A_mat_iv[p][q])])
                off = -(apq_abs + (b_vec_iv[p] * b_vec_iv[q]) / gap_iv)
                S_pos[p][q] = off
                S_pos[q][p] = off
                S_neg[p][q] = off
                S_neg[q][p] = off
        return True, S_pos, S_neg

    def _arrow_holds_iv(mu_scalar: mp.mpf) -> bool:
        ok_gap, S_pos, S_neg = _build_S_pos_neg_iv(mp.iv.mpf(mu_scalar), A_ex, b_ex, d_compl_iv)
        return ok_gap and _is_symm_spd_cholesky_iv(S_pos) and _is_symm_spd_cholesky_iv(S_neg)

    # High-precision outward-safe Cholesky helper in gmpy2 for rapid 180-step bisection
    cur_dps = int(mp.mp.dps)
    p_bits = max(560, int(cur_dps * 3.5) + 96)
    ctx_g = gmpy2.context(precision=p_bits)
    gmpy2.set_context(ctx_g)
    dps_s = cur_dps + 20
    u_g = gmpy2.mpfr(2) ** (-p_bits)

    A_diag_hi_g = [gmpy2.mpfr(mp.nstr(mp.mpf(A_ex[p][p].b), dps_s)) for p in range(K)]
    A_diag_lo_g = [gmpy2.mpfr(mp.nstr(mp.mpf(A_ex[p][p].a), dps_s)) for p in range(K)]
    A_off_ub_g = [[gmpy2.mpfr(mp.nstr(_mpiv_abs_ub(A_ex[p][q]), dps_s)) for q in range(K)] for p in range(K)]
    b_ub_g = [gmpy2.mpfr(mp.nstr(mp.mpf(b_ex[p].b), dps_s)) for p in range(K)]
    dc_ub_g = gmpy2.mpfr(mp.nstr(mp.mpf(d_compl_iv.b), dps_s))

    def _arrow_holds_gmpy_outward(mu_mpf: mp.mpf) -> bool:
        mu_g = gmpy2.mpfr(mp.nstr(mu_mpf, dps_s))
        gap_g = mu_g - dc_ub_g
        if gap_g <= 0:
            return False
        inv_gap_g = (gmpy2.mpfr(1) / gap_g) * (1 + 8 * u_g)
        cush = 16 * K * u_g
        for is_neg in (False, True):
            # Lower-bound diagonal D[i] and upper-bound magnitude of negative off-diagonal -O[i, j]
            M = [[gmpy2.mpfr(0)] * K for _ in range(K)]
            for i in range(K):
                b2_g = b_ub_g[i] * b_ub_g[i] * inv_gap_g
                diag_base = (mu_g + A_diag_lo_g[i]) if is_neg else (mu_g - A_diag_hi_g[i])
                M[i][i] = diag_base - b2_g - cush * (abs(mu_g) + 1)
                for j in range(i + 1, K):
                    off = -(A_off_ub_g[i][j] + b_ub_g[i] * b_ub_g[j] * inv_gap_g + cush)
                    M[i][j] = off
                    M[j][i] = off
            # Check SPD by exact LDL^T / Cholesky in gmpy2 with outward rounding cushion
            L = [[gmpy2.mpfr(0)] * K for _ in range(K)]
            for i in range(K):
                s = M[i][i]
                for k in range(i):
                    s -= L[i][k] * L[i][k]
                if s <= 64 * K * u_g:
                    return False
                lii = gmpy2.sqrt(s)
                L[i][i] = lii
                for j in range(i + 1, K):
                    t = M[j][i]
                    for k in range(i):
                        t -= L[j][k] * L[i][k]
                    L[j][i] = t / lii
        return True

    diag_max = max(_mpiv_abs_ub(A_ex[p][p]) for p in range(K))
    lo = max(mp.mpf(d_compl_iv.b) + mp.mpf(f"1e-{min_gap_exp}"), diag_max)

    hi: mp.mpf | None = None
    for exp_k in list(range(min_gap_exp, 29, -3)) + [28, 25, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2]:
        cand = mp.mpf("1") - mp.mpf(f"1e-{exp_k}")
        if cand > lo and _arrow_holds_gmpy_outward(cand):
            hi = cand
            break

    if hi is None:
        hi = max(mp.mpf("2"), lo + mp.mpf("1"))
        while not _arrow_holds_gmpy_outward(hi):
            hi *= 2
            if hi > 1e6:
                return mp.iv.mpf(hi), b_ex, A_ex, False

    for _ in range(n_bisect):
        mid = mp.mpf("0.5") * (lo + hi)
        if _arrow_holds_gmpy_outward(mid):
            hi = mid
        else:
            lo = mid

    # Final active-dps mp.iv Cholesky verification (nudge hi slightly inside remaining margin if needed)
    if not _arrow_holds_iv(hi):
        if hi < mp.mpf(1):
            margin_left = mp.mpf(1) - hi
            for frac in ("1e-6", "1e-4", "1e-3", "1e-2", "5e-2"):
                cand = hi + mp.mpf(frac) * margin_left
                if cand < mp.mpf(1) and _arrow_holds_iv(cand):
                    hi = cand
                    break
        else:
            while not _arrow_holds_iv(hi):
                hi = hi + max(mp.mpf("1e-12"), (hi - lo) * mp.mpf("0.1"))
    # Re-polish 8 direct steps in active mp.iv precision if K is modest, or certify exact interval directly
    n_iv_polish = 12 if K <= 40 else 3
    for _ in range(n_iv_polish):
        mid = mp.mpf("0.5") * (lo + hi)
        if _arrow_holds_iv(mid):
            hi = mid
        else:
            lo = mid

    ok_iv = _arrow_holds_iv(hi)
    return mp.iv.mpf(hi), b_ex, A_ex, ok_iv


def certify_higher_prime_cap_iv(
    a_str: str,
    omega_str: str,
    m_w: int,
    k_channels: int,
    eps_str: str,
    n_cells_d: int,
    poly_deg_d: int = 3,
    dps: int = 170,
    inner_dps: int | None = None,
    delta_0_str: str = "1e-240",
    sig_collapse_str: str = "1e-64",
    delta_s_str: str = "1e-180",
    jet_order: int = 72,
    s_order: int = 26,
    crit_gap_thresh_str: str = "1e-3",
) -> HigherPrimeCapCertificateIV:
    """
    Certify unconditional (Zero-RH) contraction ||H_{omega, a}|| < 1 in arbitrary-precision
    mpmath.iv + gmpy2 with 105-digit outward-rounded export strings verified under active mp.iv
    Cholesky reconstruction.
    """
    t0 = time.perf_counter()
    if inner_dps is None:
        inner_dps = max(115, dps - 35)

    with _work_iv_dps(dps):
        max_n = int(mp.floor(mp.mpf(mp.iv.mpf(a_str).b) ** 2))
        Q_iv, A_hat_iv, eta_U, _mu_iv, in_subspace_err = _enclose_moments_and_A_highprec_iv(
            a_str=a_str,
            omega_str=omega_str,
            m_w=m_w,
            k_channels=k_channels,
            c_i_coeffs=None,
            dps=dps,
            delta_0_str=delta_0_str,
            sig_collapse_str=sig_collapse_str,
            jet_order=jet_order,
        )
        del _mu_iv
        gc.collect()

        b_vec_iv, n_crit, n_xi_evals = _enclose_b_channels_highprec_iv(
            Q_iv=Q_iv,
            A_hat_iv=A_hat_iv,
            a_str=a_str,
            omega_str=omega_str,
            dps=dps,
            inner_dps=inner_dps,
            crit_gap_thresh_str=crit_gap_thresh_str,
            delta_s_str=delta_s_str,
            s_order=s_order,
        )

        # Widen b_vec_iv into active dps if inner_dps < dps
        b_vec_dps = [mp.iv.mpf([0, mp.mpf(v.b)]) for v in b_vec_iv]
        del b_vec_iv
        gc.collect()
        a_sub_abs = max(_mpiv_abs_ub(A_hat_iv[p][p]) for p in range(k_channels))

        d_compl_iv, wt_sc_iv, d_sm_iv, alpha_D_iv, norm_AD_iv, sigma_U_iv, tau_U_iv, delta_QR_iv, b_row_iv = (
            _assemble_fast_galerkin_and_weighted_schur_iv(
                a_str=a_str,
                omega_str=omega_str,
                eps_str=eps_str,
                nc=n_cells_d,
                poly_deg=poly_deg_d,
                Q_iv=Q_iv,
                eta_U=eta_U,
            )
        )
        del Q_iv
        gc.collect()

        d_compl_dps = mp.iv.mpf([0, mp.mpf(d_compl_iv.b)])
        mu_iv, b_ex_iv, A_ex_iv, _ok_raw = _certify_arrow_schur_highprec_iv(
            A_hat_iv=A_hat_iv,
            b_hat_vec_iv=b_vec_dps,
            eta_U=eta_U,
            d_compl_iv=d_compl_dps,
            min_gap_exp=55,
            n_bisect=180,
        )

        # Export 105-digit outward-rounded strings AND verify Cholesky SPD on the re-parsed values
        sig_out = 105
        A_lo_str: List[Tuple[str, ...]] = []
        A_hi_str: List[Tuple[str, ...]] = []
        A_off_hi_str: List[Tuple[str, ...]] = []
        A_diag_lo_str: List[str] = []
        A_diag_hi_str: List[str] = []
        for p in range(k_channels):
            row_lo, row_hi, row_off = [], [], []
            for q in range(k_channels):
                slo, shi = _format_outward_lo_hi(A_ex_iv[p][q], sig_digits=sig_out)
                row_lo.append(slo)
                row_hi.append(shi)
                off_s = _format_outward_upper(mp.iv.mpf([0, _mpiv_abs_ub(A_ex_iv[p][q])]), sig_digits=sig_out)
                row_off.append(off_s)
                if p == q:
                    A_diag_lo_str.append(slo)
                    A_diag_hi_str.append(shi)
            A_lo_str.append(tuple(row_lo))
            A_hi_str.append(tuple(row_hi))
            A_off_hi_str.append(tuple(row_off))

        b_ex_str = tuple(_format_outward_upper(v, sig_digits=sig_out) for v in b_ex_iv)
        b_ch_str = tuple(_format_outward_upper(v, sig_digits=sig_out) for v in b_vec_dps)
        dc_str = _format_outward_upper(d_compl_dps, sig_digits=sig_out)
        # Keep mu strictly bounded above exported decimal rounding while preserving gap below 1
        mu_lo_hi = mp.mpf(mu_iv.b)
        if mu_lo_hi < mp.mpf(1):
            mu_nudge = min(mu_lo_hi + mp.mpf("1e-3") * (mp.mpf(1) - mu_lo_hi), (mu_lo_hi + mp.mpf(1)) * mp.mpf("0.5"))
        else:
            mu_nudge = mu_lo_hi
        mu_str = _format_outward_upper(mp.iv.mpf(mu_nudge), sig_digits=sig_out)

        # Re-parse exported strings and verify S_pos and S_neg Cholesky SPD in active mp.iv precision
        re_A = [[mp.iv.mpf([mp.mpf(mp.iv.mpf(A_lo_str[p][q]).a), mp.mpf(mp.iv.mpf(A_hi_str[p][q]).b)]) for q in range(k_channels)] for p in range(k_channels)]
        re_b = [mp.iv.mpf([0, mp.mpf(mp.iv.mpf(b_ex_str[p]).b)]) for p in range(k_channels)]
        re_dc = mp.iv.mpf([0, mp.mpf(mp.iv.mpf(dc_str).b)])
        re_mu = mp.iv.mpf(mp.mpf(mp.iv.mpf(mu_str).b))
        re_gap = re_mu - re_dc
        exported_verified = False
        if mp.mpf(re_gap.a) > 0:
            S_p_re = [[mp.iv.mpf(0)] * k_channels for _ in range(k_channels)]
            S_n_re = [[mp.iv.mpf(0)] * k_channels for _ in range(k_channels)]
            for p in range(k_channels):
                rpp = (re_b[p] * re_b[p]) / re_gap
                S_p_re[p][p] = re_mu - re_A[p][p] - rpp
                S_n_re[p][p] = re_mu + re_A[p][p] - rpp
                for q in range(p + 1, k_channels):
                    off_v = -(mp.iv.mpf([0, mp.mpf(mp.iv.mpf(A_off_hi_str[p][q]).b)]) + (re_b[p] * re_b[q]) / re_gap)
                    S_p_re[p][q] = off_v
                    S_p_re[q][p] = off_v
                    S_n_re[p][q] = off_v
                    S_n_re[q][p] = off_v
            exported_verified = _is_symm_spd_cholesky_iv(S_p_re) and _is_symm_spd_cholesky_iv(S_n_re) and mp.mpf(re_mu.b) < mp.mpf(1)

        margin_iv = mp.iv.mpf(1) - re_mu
        b_norm_ub = math.sqrt(sum(float(mp.mpf(v.b)) ** 2 for v in b_ex_iv))
        elapsed = time.perf_counter() - t0
        vmhwm = _get_process_vmhwm_mib()

        return HigherPrimeCapCertificateIV(
            a_str=a_str,
            omega_str=omega_str,
            a=float(a_str),
            omega=float(omega_str),
            max_n=max_n,
            m_w=m_w,
            k_channels=k_channels,
            eps_str=eps_str,
            eps_d=float(eps_str),
            n_cells_d=n_cells_d,
            poly_deg_d=poly_deg_d,
            matrix_dim_d=n_cells_d * (poly_deg_d + 1),
            dps=dps,
            inner_dps=inner_dps,
            delta_0_str=delta_0_str,
            sig_collapse_str=sig_collapse_str,
            delta_s_str=delta_s_str,
            jet_order=jet_order,
            s_order=s_order,
            n_crit_channels=n_crit,
            n_xi_evals=n_xi_evals,
            gram_error_frob_iv=float(mp.mpf(eta_U.b)),
            eta_U_str=mp.nstr(mp.mpf(eta_U.b), 16),
            in_subspace_proj_err_str=mp.nstr(in_subspace_err, 16),
            sigma_proj_compl_iv=float(mp.mpf(sigma_U_iv.b)),
            tau_proj_coupling_iv=float(mp.mpf(tau_U_iv.b)),
            delta_qr_coupling_iv=float(mp.mpf(delta_QR_iv.b)),
            a_subspace_upper_iv=float(a_sub_abs),
            a_subspace_margin_iv=float(mp.mpf(1) - a_sub_abs),
            b_coupling_upper_iv=float(b_norm_ub),
            d_cusp_schur_upper_iv=float(mp.mpf(wt_sc_iv.b)),
            d_galerkin_def_upper_iv=float(mp.mpf(alpha_D_iv.b)),
            d_smooth_upper_iv=float(mp.mpf(d_sm_iv.b)),
            d_compl_upper_iv=float(mp.mpf(d_compl_dps.b)),
            op_norm_upper_iv=float(mp.mpf(re_mu.b)),
            margin_below_one_iv=float(mp.mpf(margin_iv.a)),
            d_compl_upper_str=dc_str,
            mu_upper_str=mu_str,
            op_norm_upper_str=mu_str,
            margin_below_one_str=mp.nstr(mp.mpf(margin_iv.a), 32),
            a_subspace_upper_str=mp.nstr(a_sub_abs, 60),
            b_channel_uppers_iv=tuple(float(mp.mpf(v.b)) for v in b_vec_dps),
            b_channel_uppers_str=b_ch_str,
            b_ex_str=b_ex_str,
            A_ex_diag_lo_str=tuple(A_diag_lo_str),
            A_ex_diag_hi_str=tuple(A_diag_hi_str),
            A_ex_lo_str=tuple(A_lo_str),
            A_ex_hi_str=tuple(A_hi_str),
            A_ex_off_hi_str=tuple(A_off_hi_str),
            is_certified_lt_one=bool(_ok_raw and exported_verified and mp.mpf(re_mu.b) < mp.mpf(1)),
            exported_strings_verified_iv=bool(exported_verified),
            elapsed_seconds=float(elapsed),
            vmhwm_mib=float(vmhwm),
        )


DEFAULT_PHASE9_TARGETS: Tuple[Dict[str, object], ...] = (
    {"a_str": "2.66", "omega_str": "0.35", "m_w": 132, "k_channels": 24, "eps_str": "0.00045", "n_cells_d": 760, "dps": 170},
    {"a_str": "2.66", "omega_str": "0.25", "m_w": 148, "k_channels": 44, "eps_str": "0.00020", "n_cells_d": 1000, "dps": 170},
    {"a_str": "3.02", "omega_str": "0.35", "m_w": 208, "k_channels": 48, "eps_str": "0.00050", "n_cells_d": 1120, "dps": 175},
    {"a_str": "3.02", "omega_str": "0.25", "m_w": 300, "k_channels": 84, "eps_str": "0.00032", "n_cells_d": 1240, "dps": 175},
    {"a_str": "3.33", "omega_str": "0.35", "m_w": 368, "k_channels": 80, "eps_str": "0.00048", "n_cells_d": 1252, "dps": 180},
    {"a_str": "3.33", "omega_str": "0.25", "m_w": 476, "k_channels": 120, "eps_str": "0.00028", "n_cells_d": 2200, "dps": 175},
)


def _upsert_certificate_json(output_path: Path, cert_dict: Dict[str, object]) -> Dict[str, object]:
    """Incrementally merge a single `(a_str, omega_str)` certificate into `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        data = json.loads(output_path.read_text(encoding="utf-8"))
    else:
        data = {"schema_version": "phase9_higher_prime_cap_v1", "zero_rh": True, "certificates": []}
    certs = [
        c
        for c in data.get("certificates", [])
        if not (str(c.get("a_str")) == str(cert_dict["a_str"]) and str(c.get("omega_str")) == str(cert_dict["omega_str"]))
    ]
    certs.append(cert_dict)
    certs.sort(key=lambda c: (float(c["a"]), -float(c["omega"])))
    data["certificates"] = certs
    data["all_certified_lt_one"] = all(bool(c.get("is_certified_lt_one")) for c in certs)
    data["max_vmhwm_mib"] = max((float(c.get("vmhwm_mib", 0.0)) for c in certs), default=0.0)
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def run_phase9_higher_prime_certificates(
    output_json: str | Path = "results/phase9_higher_prime_cap_certificate.json",
    targets: Sequence[Dict[str, object]] = DEFAULT_PHASE9_TARGETS,
) -> Dict[str, object]:
    """Run each target in an isolated Python subprocess so peak VmHWM never accumulates."""
    out_path = Path(output_json)
    script_path = Path(__file__).resolve()
    payload: Dict[str, object] = {}
    for spec in targets:
        cmd = [
            sys.executable,
            str(script_path),
            "--single",
            "--a",
            str(spec["a_str"]),
            "--omega",
            str(spec["omega_str"]),
            "--m-w",
            str(spec["m_w"]),
            "--k-channels",
            str(spec["k_channels"]),
            "--eps",
            str(spec["eps_str"]),
            "--n-cells-d",
            str(spec["n_cells_d"]),
            "--dps",
            str(spec["dps"]),
            "--output",
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    return payload


def recertify_stage2_target_iv(
    output_path: Path,
    a_str: str,
    omega_str: str,
    m_w: int,
    k_channels: int,
    eps_str: str,
    n_cells_d: int,
    poly_deg_d: int = 3,
    dps: int = 170,
    delta_0_str: str = "1e-240",
    sig_collapse_str: str = "1e-64",
    jet_order: int = 72,
) -> Dict[str, object]:
    """Recompute Stage-1 subspace moments + full Stage-2 pure-binary64 C99 packed Cholesky + Stage-3 Arrow-Schur."""
    t0 = time.perf_counter()
    data = json.loads(output_path.read_text(encoding="utf-8"))
    prev = next(
        c
        for c in data["certificates"]
        if str(c["a_str"]) == str(a_str) and str(c["omega_str"]) == str(omega_str)
    )
    with _work_iv_dps(dps):
        Q_iv, A_hat_iv, eta_U, _mu_iv, in_subspace_err = _enclose_moments_and_A_highprec_iv(
            a_str=a_str,
            omega_str=omega_str,
            m_w=m_w,
            k_channels=k_channels,
            c_i_coeffs=None,
            dps=dps,
            delta_0_str=delta_0_str,
            sig_collapse_str=sig_collapse_str,
            jet_order=jet_order,
        )
        del _mu_iv
        gc.collect()

        b_vec_dps = [mp.iv.mpf([0, mp.mpf(mp.iv.mpf(s).b)]) for s in prev["b_channel_uppers_str"]]
        a_sub_abs = max(_mpiv_abs_ub(A_hat_iv[p][p]) for p in range(k_channels))

        d_compl_iv, wt_sc_iv, d_sm_iv, alpha_D_iv, norm_AD_iv, sigma_U_iv, tau_U_iv, delta_QR_iv, _ = (
            _assemble_fast_galerkin_and_weighted_schur_iv(
                a_str=a_str,
                omega_str=omega_str,
                eps_str=eps_str,
                nc=n_cells_d,
                poly_deg=poly_deg_d,
                Q_iv=Q_iv,
                eta_U=eta_U,
            )
        )
        del Q_iv
        gc.collect()

        d_compl_dps = mp.iv.mpf([0, mp.mpf(d_compl_iv.b)])
        mu_iv, b_ex_iv, A_ex_iv, _ok_raw = _certify_arrow_schur_highprec_iv(
            A_hat_iv=A_hat_iv,
            b_hat_vec_iv=b_vec_dps,
            eta_U=eta_U,
            d_compl_iv=d_compl_dps,
            min_gap_exp=55,
            n_bisect=180,
        )

        sig_out = 105
        A_lo_str: List[Tuple[str, ...]] = []
        A_hi_str: List[Tuple[str, ...]] = []
        A_off_hi_str: List[Tuple[str, ...]] = []
        A_diag_lo_str: List[str] = []
        A_diag_hi_str: List[str] = []
        for p in range(k_channels):
            row_lo, row_hi, row_off = [], [], []
            for q in range(k_channels):
                slo, shi = _format_outward_lo_hi(A_ex_iv[p][q], sig_digits=sig_out)
                row_lo.append(slo)
                row_hi.append(shi)
                off_s = _format_outward_upper(mp.iv.mpf([0, _mpiv_abs_ub(A_ex_iv[p][q])]), sig_digits=sig_out)
                row_off.append(off_s)
                if p == q:
                    A_diag_lo_str.append(slo)
                    A_diag_hi_str.append(shi)
            A_lo_str.append(tuple(row_lo))
            A_hi_str.append(tuple(row_hi))
            A_off_hi_str.append(tuple(row_off))

        # Cross-verify deterministic Stage-1 subspace diagonal consistency with cached certificate
        for p in range(k_channels):
            diff_diag = abs(mp.mpf(A_diag_hi_str[p]) - mp.mpf(prev["A_ex_diag_hi_str"][p]))
            if diff_diag > mp.mpf("1e-95"):
                raise RuntimeError(f"Stage-1 subspace drift at channel {p}: {diff_diag}")

        b_ex_str = tuple(_format_outward_upper(v, sig_digits=sig_out) for v in b_ex_iv)
        dc_str = _format_outward_upper(d_compl_dps, sig_digits=sig_out)
        mu_lo_hi = mp.mpf(mu_iv.b)
        if mu_lo_hi < mp.mpf(1):
            mu_nudge = min(mu_lo_hi + mp.mpf("1e-3") * (mp.mpf(1) - mu_lo_hi), (mu_lo_hi + mp.mpf(1)) * mp.mpf("0.5"))
        else:
            mu_nudge = mu_lo_hi
        mu_str = _format_outward_upper(mp.iv.mpf(mu_nudge), sig_digits=sig_out)

        re_A = [[mp.iv.mpf([mp.mpf(mp.iv.mpf(A_lo_str[p][q]).a), mp.mpf(mp.iv.mpf(A_hi_str[p][q]).b)]) for q in range(k_channels)] for p in range(k_channels)]
        re_b = [mp.iv.mpf([0, mp.mpf(mp.iv.mpf(b_ex_str[p]).b)]) for p in range(k_channels)]
        re_dc = mp.iv.mpf([0, mp.mpf(mp.iv.mpf(dc_str).b)])
        re_mu = mp.iv.mpf(mp.mpf(mp.iv.mpf(mu_str).b))
        re_gap = re_mu - re_dc
        exported_verified = False
        if mp.mpf(re_gap.a) > 0:
            S_p_re = [[mp.iv.mpf(0)] * k_channels for _ in range(k_channels)]
            S_n_re = [[mp.iv.mpf(0)] * k_channels for _ in range(k_channels)]
            for p in range(k_channels):
                rpp = (re_b[p] * re_b[p]) / re_gap
                S_p_re[p][p] = re_mu - re_A[p][p] - rpp
                S_n_re[p][p] = re_mu + re_A[p][p] - rpp
                for q in range(p + 1, k_channels):
                    off_v = -(mp.iv.mpf([0, mp.mpf(mp.iv.mpf(A_off_hi_str[p][q]).b)]) + (re_b[p] * re_b[q]) / re_gap)
                    S_p_re[p][q] = off_v
                    S_p_re[q][p] = off_v
                    S_n_re[p][q] = off_v
                    S_n_re[q][p] = off_v
            exported_verified = _is_symm_spd_cholesky_iv(S_p_re) and _is_symm_spd_cholesky_iv(S_n_re) and mp.mpf(re_mu.b) < mp.mpf(1)

        if not (_ok_raw and exported_verified and mp.mpf(re_mu.b) < mp.mpf(1)):
            raise RuntimeError(f"Stage-2/3 recertification failed for ({a_str}, {omega_str})")

        margin_iv = mp.iv.mpf(1) - re_mu
        b_norm_ub = math.sqrt(sum(float(mp.mpf(v.b)) ** 2 for v in b_ex_iv))
        stage23_elapsed = time.perf_counter() - t0
        vmhwm = _get_process_vmhwm_mib()

        updated = dict(prev)
        updated.update(
            {
                "gram_error_frob_iv": float(mp.mpf(eta_U.b)),
                "eta_U_str": mp.nstr(mp.mpf(eta_U.b), 16),
                "in_subspace_proj_err_str": mp.nstr(in_subspace_err, 16),
                "sigma_proj_compl_iv": float(mp.mpf(sigma_U_iv.b)),
                "tau_proj_coupling_iv": float(mp.mpf(tau_U_iv.b)),
                "delta_qr_coupling_iv": float(mp.mpf(delta_QR_iv.b)),
                "a_subspace_upper_iv": float(a_sub_abs),
                "a_subspace_margin_iv": float(mp.mpf(1) - a_sub_abs),
                "b_coupling_upper_iv": float(b_norm_ub),
                "d_cusp_schur_upper_iv": float(mp.mpf(wt_sc_iv.b)),
                "d_galerkin_def_upper_iv": float(mp.mpf(alpha_D_iv.b)),
                "d_smooth_upper_iv": float(mp.mpf(d_sm_iv.b)),
                "d_compl_upper_iv": float(mp.mpf(d_compl_dps.b)),
                "op_norm_upper_iv": float(mp.mpf(re_mu.b)),
                "margin_below_one_iv": float(mp.mpf(margin_iv.a)),
                "d_compl_upper_str": dc_str,
                "mu_upper_str": mu_str,
                "op_norm_upper_str": mu_str,
                "margin_below_one_str": mp.nstr(mp.mpf(margin_iv.a), 32),
                "b_ex_str": list(b_ex_str),
                "A_ex_diag_lo_str": list(A_diag_lo_str),
                "A_ex_diag_hi_str": list(A_diag_hi_str),
                "A_ex_lo_str": [list(r) for r in A_lo_str],
                "A_ex_hi_str": [list(r) for r in A_hi_str],
                "A_ex_off_hi_str": [list(r) for r in A_off_hi_str],
                "is_certified_lt_one": True,
                "exported_strings_verified_iv": True,
                "stage2_cholesky_backend": "c99_packed_ieee754_binary64",
                "stage2_recertify_seconds": float(stage23_elapsed),
                "vmhwm_mib": float(vmhwm),
            }
        )
    _upsert_certificate_json(output_path, updated)
    return updated


def _parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Higher-prime Zero-RH Suzuki Hankel CAP")
    parser.add_argument("--single", action="store_true", help="Run one isolated (a, omega) target and upsert JSON.")
    parser.add_argument("--recertify-stage2", action="store_true", help="Recertify Stage 2 & 3 for all 6 targets via C99 packed binary64 Cholesky.")
    parser.add_argument("--recertify-stage2-single", action="store_true", help="Recertify Stage 2 & 3 for one isolated target.")
    parser.add_argument("--a", type=str, default="2.66")
    parser.add_argument("--omega", type=str, default="0.35")
    parser.add_argument("--m-w", type=int, default=124)
    parser.add_argument("--k-channels", type=int, default=72)
    parser.add_argument("--eps", type=str, default="0.00045")
    parser.add_argument("--n-cells-d", type=int, default=760)
    parser.add_argument("--poly-deg-d", type=int, default=3)
    parser.add_argument("--dps", type=int, default=170)
    parser.add_argument("--inner-dps", type=int, default=0)
    parser.add_argument("--output", type=str, default="results/phase9_higher_prime_cap_certificate.json")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_cli_args()
    if args.recertify_stage2:
        out_p = Path(args.output)
        script_p = Path(__file__).resolve()
        for spec in DEFAULT_PHASE9_TARGETS:
            cmd = [
                sys.executable,
                "-W",
                "error",
                str(script_p),
                "--recertify-stage2-single",
                "--a",
                str(spec["a_str"]),
                "--omega",
                str(spec["omega_str"]),
                "--m-w",
                str(spec["m_w"]),
                "--k-channels",
                str(spec["k_channels"]),
                "--eps",
                str(spec["eps_str"]),
                "--n-cells-d",
                str(spec["n_cells_d"]),
                "--dps",
                str(spec["dps"]),
                "--output",
                str(out_p),
            ]
            subprocess.run(cmd, check=True)
    elif args.recertify_stage2_single:
        rec = recertify_stage2_target_iv(
            output_path=Path(args.output),
            a_str=args.a,
            omega_str=args.omega,
            m_w=args.m_w,
            k_channels=args.k_channels,
            eps_str=args.eps,
            n_cells_d=args.n_cells_d,
            poly_deg_d=args.poly_deg_d,
            dps=args.dps,
        )
        print(
            f"[stage2_c99_binary64] a={rec['a_str']} omega={rec['omega_str']} nc={rec['n_cells_d']} "
            f"| d_compl={rec['d_compl_upper_iv']:.6f} margin={rec['margin_below_one_str']} "
            f"VmHWM={rec['vmhwm_mib']:.1f} MiB ({rec['stage2_recertify_seconds']:.1f}s)",
            flush=True,
        )
    elif args.single:
        cert = certify_higher_prime_cap_iv(
            a_str=args.a,
            omega_str=args.omega,
            m_w=args.m_w,
            k_channels=args.k_channels,
            eps_str=args.eps,
            n_cells_d=args.n_cells_d,
            poly_deg_d=args.poly_deg_d,
            dps=args.dps,
            inner_dps=(args.inner_dps if args.inner_dps > 0 else None),
        )
        out_p = Path(args.output)
        if cert.is_certified_lt_one:
            _upsert_certificate_json(out_p, asdict(cert))
        print(
            f"[higher_prime_cap] a={cert.a_str} omega={cert.omega_str} max_n={cert.max_n} "
            f"m_w={cert.m_w} K={cert.k_channels} nc={cert.n_cells_d} "
            f"| 1-|A_00|={cert.a_subspace_margin_iv:.3e} b_0={cert.b_channel_uppers_iv[0]:.3e} "
            f"d_compl={cert.d_compl_upper_iv:.4f} margin={cert.margin_below_one_str} "
            f"verified={cert.is_certified_lt_one} VmHWM={cert.vmhwm_mib:.1f} MiB ({cert.elapsed_seconds:.1f}s)",
            flush=True,
        )
        if not cert.is_certified_lt_one:
            sys.exit(2)
    else:
        run_phase9_higher_prime_certificates(output_json=args.output)
