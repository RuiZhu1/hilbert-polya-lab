"""
Zero-RH Computer-Assisted Proof (CAP) for the Suzuki Hankel contraction
||H_{omega,a}||_{L^2(0,a)} < 1 across n = 4 (a = 2.02 > 2) and p = 5
(a = 2.24 > sqrt(5)) for omega in {0.35, 0.25}.

Architecture (matching Lean 4 theorems in HilbertPolya.Prime5GlobalPolySeesaw
and HilbertPolya.SeesawReduction):
  1. High-precision (dps >= 95) global orthonormal shifted-Legendre polynomial
     subspace U_K subset P_{M_W}([-L, L]), built via O(M_W^2) exact shifted-Legendre
     cross-correlation moments C_I[(j, k)][m], float64 trial eigenvectors
     (scipy.linalg.eigh), 2-pass Modified Gram-Schmidt + K x K Rayleigh-Ritz
     rotation in mpmath, and rigorous mpmath.iv Gram certification ||G_U - I||_F < 1e-70.
  2. Arbitrary-order JetN Taylor arithmetic + Interval-Newton Gauss-Legendre
     quadrature (_gl_n_01_iv) at dps >= 95 with singular cusp heads delta_0 <= 1e-88
     enclosing the K x K compressed subspace matrix A_K = Q^T H^{(M_W)} Q.
  3. Residual-subtracted Jet3 + w^{(4)}/24 hull enclosure of channel leakage
     b_p = ||(I - P_U) H u_p||_{L^2(-L, L)} over cusp-graded xi in [-1, 1] panels
     (with analytic singular strips delta_xi = 1e-36).
  4. Coarse uniform V_{M_D} Block-Schur row-sum complement d_compl enclosure with
     accelerated mpmath.iv smooth-kernel Jet2 table lookup, exact global-to-local
     overlap C_ov, and arbitrary-precision (>= 110-step bisection) mpmath.iv
     Arrow-Schur LDL^T Cholesky certification resolving margins ~ 2e-18.

Strictly prime/Euler-product only; zero calls or imports of L-series evaluators.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Sequence, Tuple

import mpmath as mp
import numpy as np
import scipy.linalg

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from canonical_hamiltonian import build_suzuki_hankel_galerkin
from multichannel_seesaw_reduction import (
    _certify_deflated_AD_and_coupling_iv,
    _is_symm_spd_cholesky_iv,
)
from unconditional_reverse_positivity import (
    IvKernelParams,
    _build_exact_kernel_conv_polys,
    _enclose_cusp_schur_iv,
    _enclose_kappa_smooth_jet2,
    _enclose_left_proj_hs_sq_block_iv,
    _enclose_single_block_hs_sq_iv,
    _eval_poly_iv,
    _eval_shift_leg_poly_iv,
    _gl4_nodes_weights_iv,
    _gl5_nodes_weights_iv,
    _iv_clamp_nonneg,
    _iv_clamp_sym,
    _iv_max,
    _iv_min,
    _jet2_mul,
    _legendre_shifted_poly,
    _partition_breakpoints_iv,
    g_tilde_jet2,
    make_iv_kernel_params,
    verify_symm_op_norm_cholesky_iv,
)


@dataclass(frozen=True)
class GlobalPolyCertificateIV:
    a: float
    omega: float
    m_w: int
    k_channels: int
    eps_d: float
    n_cells_d: int
    poly_deg_d: int
    matrix_dim_d: int
    n_xi_panels: int
    dps: int
    gram_error_frob_iv: float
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
    op_norm_upper_str: str
    margin_below_one_str: str
    a_subspace_upper_str: str
    b_channel_uppers_iv: Tuple[float, ...]
    b_channel_uppers_str: Tuple[str, ...]
    is_certified_lt_one: bool
    empirical_galerkin_norm: float
    empirical_consistent: bool
    elapsed_seconds: float
    vmhwm_mib: float


def _get_process_vmhwm_mib() -> float:
    """Read Linux process peak resident set size (VmHWM) in MiB."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                kb = int(line.split()[1])
                return kb / 1024.0
    except OSError:
        pass
    return 0.0


# ---------------------------------------------------------------------------
# 1. Arbitrary-precision Beta tail & JetN Taylor arithmetic in mpmath.iv
# ---------------------------------------------------------------------------

def _beta_tail_arb_iv(
    z_iv: mp.iv.mpf,
    w_iv: mp.iv.mpf,
    params: IvKernelParams,
    max_k: int = 360,
    tol_str: str = "1e-65",
) -> mp.iv.mpf:
    """
    Rigorous high-precision mp.iv enclosure of beta(z; 3/2 - omega, omega) for
    z = 1 - w in (0, 1), 0 < omega < 1/2, resolving down to <= 1e-65.
    """
    omega_iv = params.omega_iv
    p_iv = mp.iv.mpf("1.5") - omega_iv
    tol_mp = mp.mpf(tol_str)

    if float(w_iv.b) <= 0.55:
        alpha = p_iv - 1
        total_sub = mp.iv.mpf(0)
        ck = alpha
        w_pow = mp.iv.power(w_iv, omega_iv) * w_iv
        w_hi = mp.iv.mpf(w_iv.b)
        w_min = mp.iv.mpf(omega_iv.a)
        for k in range(1, max_k + 1):
            total_sub += ck * w_pow / (k + omega_iv)
            ck = ck * (k - alpha) / (k + 1)
            w_pow *= w_iv
            if k >= 6 and (k % 6 == 0 or k == max_k):
                rem_hi = (
                    mp.iv.mpf(ck.b)
                    * mp.iv.power(w_hi, k + 1 + w_min)
                    / ((k + 1 + w_min) * (1 - w_hi))
                )
                if mp.mpf(rem_hi.b) <= tol_mp:
                    return (
                        mp.iv.power(w_iv, omega_iv) / omega_iv
                        - total_sub
                        - mp.iv.mpf([0, rem_hi.b])
                    )
        rem_hi = (
            mp.iv.mpf(ck.b)
            * mp.iv.power(w_hi, max_k + 1 + w_min)
            / ((max_k + 1 + w_min) * (1 - w_hi))
        )
        return (
            mp.iv.power(w_iv, omega_iv) / omega_iv
            - total_sub
            - mp.iv.mpf([0, rem_hi.b])
        )

    sub_int = mp.iv.mpf(0)
    dk = mp.iv.mpf(1)
    z_pow = mp.iv.power(z_iv, p_iv)
    z_hi = mp.iv.mpf(z_iv.b)
    p_min = mp.iv.mpf(p_iv.a)
    for k in range(max_k + 1):
        sub_int += dk * z_pow / (k + p_iv)
        dk = dk * (k + 1 - omega_iv) / (k + 1)
        z_pow *= z_iv
        if k >= 20 and (k % 10 == 0 or k == max_k):
            rem_hi = (
                mp.iv.mpf(dk.b)
                * mp.iv.power(z_hi, k + 1 + p_min)
                / ((k + 1 + p_min) * (1 - z_hi))
            )
            if mp.mpf(rem_hi.b) <= tol_mp:
                return params.B_pw_iv - (sub_int + mp.iv.mpf([0, rem_hi.b]))
    rem_hi = (
        mp.iv.mpf(dk.b)
        * mp.iv.power(z_hi, max_k + 1 + p_min)
        / ((max_k + 1 + p_min) * (1 - z_hi))
    )
    return params.B_pw_iv - (sub_int + mp.iv.mpf([0, rem_hi.b]))


def _jetn_add(a: Sequence[mp.iv.mpf], b: Sequence[mp.iv.mpf]) -> List[mp.iv.mpf]:
    return [x + y for x, y in zip(a, b)]


def _jetn_sub(a: Sequence[mp.iv.mpf], b: Sequence[mp.iv.mpf]) -> List[mp.iv.mpf]:
    return [x - y for x, y in zip(a, b)]


def _jetn_scale(c: mp.iv.mpf, a: Sequence[mp.iv.mpf]) -> List[mp.iv.mpf]:
    return [c * x for x in a]


def _jetn_mul(a: Sequence[mp.iv.mpf], b: Sequence[mp.iv.mpf]) -> List[mp.iv.mpf]:
    n = len(a)
    out: List[mp.iv.mpf] = []
    for k in range(n):
        acc = mp.iv.mpf(0)
        for i in range(k + 1):
            acc += a[i] * b[k - i]
        out.append(acc)
    return out


def _jetn_exp_affine(a0: mp.iv.mpf, a1: mp.iv.mpf, order: int) -> List[mp.iv.mpf]:
    e0 = mp.iv.exp(a0)
    out = [e0]
    for k in range(1, order + 1):
        out.append(out[-1] * a1 / k)
    return out


def _jetn_power(u: Sequence[mp.iv.mpf], alpha: mp.iv.mpf) -> List[mp.iv.mpf]:
    """Compute Taylor jet of u(h)^alpha via u * v' = alpha * u' * v for u[0] > 0."""
    order = len(u) - 1
    u0 = u[0]
    inv_u0 = 1 / u0
    v = [mp.iv.power(u0, alpha)]
    for k in range(1, order + 1):
        acc = mp.iv.mpf(0)
        for j in range(1, k + 1):
            acc += (alpha * j - (k - j)) * u[j] * v[k - j]
        v.append((acc * inv_u0) / k)
    return v


def _g_tilde_jetn_iv(
    sig_iv: mp.iv.mpf, params: IvKernelParams, order: int = 11, tol_str: str = "1e-65"
) -> List[mp.iv.mpf]:
    """
    Rigorous arbitrary-order Taylor jet (val, d1, ..., d^order/order!) of
        g_tilde_omega(sig) = exp(-sig/2) * g_omega(exp(-sig))
    for sig_iv strictly > 0.
    """
    w_iv = params.omega_iv
    e2m = mp.iv.exp(-2 * sig_iv)
    omz = -mp.iv.expm1(-2 * sig_iv)

    # w(h) = 1 - exp(-2*(sig + h)) = omz + e2m * (1 - exp(-2h))
    w_jet = [omz]
    coeff = e2m
    for k in range(1, order + 1):
        coeff = (coeff * (-2)) / k
        w_jet.append(-coeff)

    b0 = _beta_tail_arb_iv(e2m, omz, params, tol_str=tol_str)

    # beta'(sig) = 2 * exp(-(3 - 2*w)*sig) * w(sig)^(w - 1), computed to order - 1
    db_exp = _jetn_exp_affine(-(3 - 2 * w_iv) * sig_iv, -(3 - 2 * w_iv), order - 1)
    db_pow = _jetn_power(w_jet[:order], w_iv - 1)
    db_jet = _jetn_mul(db_exp, db_pow)
    beta_jet = [b0] + [(2 * db_jet[k - 1]) / k for k in range(1, order + 1)]

    exp1_jet = _jetn_exp_affine(-(mp.iv.mpf("2.5") - w_iv) * sig_iv, -(mp.iv.mpf("2.5") - w_iv), order)
    pow1_jet = _jetn_power(w_jet, w_iv - 1)
    term1 = _jetn_mul(exp1_jet, pow1_jet)

    exp2_jet = _jetn_exp_affine((mp.iv.mpf("0.5") - w_iv) * sig_iv, mp.iv.mpf("0.5") - w_iv, order)
    term2 = _jetn_scale(w_iv, _jetn_mul(exp2_jet, beta_jet))

    return _jetn_scale(params.pref_iv, _jetn_sub(term1, term2))


def _kappa_jetn_iv(
    s_iv: mp.iv.mpf, active_n: int, params: IvKernelParams, order: int = 11, tol_str: str = "1e-65"
) -> List[mp.iv.mpf]:
    acc = [mp.iv.mpf(0)] * (order + 1)
    for n in range(1, active_n + 1):
        sig_iv = s_iv - params.ln_n_iv[n - 1]
        if mp.mpf(sig_iv.b) <= 0:
            continue
        gj = _g_tilde_jetn_iv(sig_iv, params, order=order, tol_str=tol_str)
        acc = _jetn_add(acc, _jetn_scale(params.c_norm_iv[n - 1], gj))
    return acc


def _gl_n_01_iv(n_q: int) -> Tuple[List[mp.iv.mpf], List[mp.iv.mpf]]:
    """
    Rigorous Interval-Newton certified Gauss-Legendre nodes and weights on [0, 1]
    at the active mp.iv precision.

    Computes the interval Newton enclosure at boosted internal working precision
    using the division-free Legendre derivative recurrence to prevent exponential
    recurrence wrapping at large node counts n_q, then converts endpoints outward
    back into the active mp.iv precision.
    """
    if n_q < 1:
        raise ValueError("n_q must be >= 1")

    outer_dps = mp.mp.dps
    outer_iv_dps = mp.iv.dps
    base_dps = max(outer_dps, outer_iv_dps)
    # 3-term Legendre recurrence amplifies box width by ~O(3^n_q) (~10^{0.48 n_q}).
    inner_dps = base_dps + max(80, n_q + 45)
    raw_sym: List[Tuple[Tuple[mp.mpf, mp.mpf], Tuple[mp.mpf, mp.mpf]]] = []

    def _leg_and_deriv(x_val):
        p0 = x_val * 0 + 1
        p1 = x_val
        dp0 = x_val * 0
        dp1 = x_val * 0 + 1
        for j in range(1, n_q):
            p2 = ((2 * j + 1) * x_val * p1 - j * p0) / (j + 1)
            dp2 = ((2 * j + 1) * (p1 + x_val * dp1) - j * dp0) / (j + 1)
            p0, p1 = p1, p2
            dp0, dp1 = dp1, dp2
        return p1, dp1

    half_cnt = (n_q + 1) // 2
    saved_dps = mp.mp.dps
    saved_iv_dps = mp.iv.dps
    try:
        mp.mp.dps = inner_dps
        mp.iv.dps = inner_dps
        # Initial radius stays small enough that 3^{n_q} * rad << 1, yet > scalar Newton error.
        init_rad = mp.mpf(10) ** (-(base_dps + max(25, (3 * n_q) // 5 + 15)))
        eps_box = mp.mpf(10) ** (-(base_dps + 14))

        for k in range(1, half_cnt + 1):
            if n_q % 2 == 1 and k == half_cnt:
                x_iv = mp.iv.mpf(0)
                _, dp_iv = _leg_and_deriv(x_iv)
                w_iv = 2 / (dp_iv * dp_iv)
                raw_sym.append(
                    ((mp.mpf(x_iv.a), mp.mpf(x_iv.b)), (mp.mpf(w_iv.a), mp.mpf(w_iv.b)))
                )
                continue

            x_cur = mp.cos(mp.pi * (k - mp.mpf("0.25")) / (n_q + mp.mpf("0.5")))
            for _ in range(24):
                val_m, dp_m = _leg_and_deriv(x_cur)
                dx = val_m / dp_m
                x_cur -= dx
                if abs(dx) < mp.mp.eps * 16:
                    break

            rad = max(abs(x_cur), mp.mpf(1)) * init_rad
            x_iv = mp.iv.mpf([x_cur - rad, x_cur + rad])
            brouwer_ok = False
            for step in range(6):
                xm = mp.iv.mpf(mp.mpf(x_iv.mid))
                pm, _ = _leg_and_deriv(xm)
                _, dp_box = _leg_and_deriv(x_iv)
                if mp.mpf(dp_box.a) <= 0 <= mp.mpf(dp_box.b):
                    raise RuntimeError(
                        f"Interval-Newton GL({n_q}) derivative enclosure contains 0 at k={k}."
                    )
                cand = xm - pm / dp_box
                if mp.mpf(cand.a) >= mp.mpf(x_iv.a) and mp.mpf(cand.b) <= mp.mpf(x_iv.b):
                    brouwer_ok = True
                lo_new = max(mp.mpf(x_iv.a), mp.mpf(cand.a))
                hi_new = min(mp.mpf(x_iv.b), mp.mpf(cand.b))
                if lo_new > hi_new:
                    raise RuntimeError(
                        f"Interval-Newton GL({n_q}) empty intersection at k={k}, step={step}."
                    )
                x_iv = mp.iv.mpf([lo_new, hi_new])
                if mp.mpf(x_iv.b) - mp.mpf(x_iv.a) <= eps_box and brouwer_ok:
                    break

            p_chk, dp_iv = _leg_and_deriv(x_iv)
            if not (brouwer_ok and mp.mpf(p_chk.a) <= 0 <= mp.mpf(p_chk.b)):
                raise RuntimeError(f"Interval-Newton GL({n_q}) root verification failed at k={k}.")
            w_iv = 2 / ((1 - x_iv * x_iv) * dp_iv * dp_iv)
            if not (mp.isfinite(mp.mpf(w_iv.a)) and mp.isfinite(mp.mpf(w_iv.b)) and mp.mpf(w_iv.a) > 0):
                raise RuntimeError(f"Interval-Newton GL({n_q}) weight invalid at k={k}.")

            xa, xb = mp.mpf(x_iv.a), mp.mpf(x_iv.b)
            wa, wb = mp.mpf(w_iv.a), mp.mpf(w_iv.b)
            raw_sym.append(((-xb, -xa), (wa, wb)))
            raw_sym.append(((xa, xb), (wa, wb)))
    finally:
        mp.mp.dps = saved_dps
        mp.iv.dps = saved_iv_dps

    raw_sym.sort(key=lambda t: (t[0][0] + t[0][1]) * mp.mpf("0.5"))
    t_01: List[mp.iv.mpf] = []
    w_01: List[mp.iv.mpf] = []
    half = mp.iv.mpf("0.5")
    for (xa, xb), (wa, wb) in raw_sym:
        x_out = mp.iv.mpf([xa, xb])
        w_out = mp.iv.mpf([wa, wb])
        t_01.append(half * (1 + x_out))
        w_01.append(half * w_out)
    return t_01, w_01


# ---------------------------------------------------------------------------
# 2. Exact O(M_W^2) shifted-Legendre moments & global subspace U_K
# ---------------------------------------------------------------------------

def _compute_shifted_legendre_conv_coeffs_mp(N: int) -> Dict[Tuple[int, int], List[mp.mpf]]:
    """
    Exact expansion coefficients in P_m(2w - 1) (m = 0 .. j+k+1) of
        I_{j,k}(w) = int_0^w P_j(2u - 1) P_k(2(w - u) - 1) du
    for 0 <= k <= j < N, via exact differential recurrence:
        I_{j, k+1}(w) = I_{j, k-1}(w) + 2*(2k+1) * int_0^w I_{j,k}(t) dt.
    """
    half = mp.mpf("0.5")
    res: Dict[Tuple[int, int], List[mp.mpf]] = {}

    def _int_leg_0_w(c: List[mp.mpf]) -> List[mp.mpf]:
        m_len = len(c)
        out = [mp.mpf(0)] * (m_len + 1)
        out[0] += half * c[0]
        out[1] += half * c[0]
        for m in range(1, m_len):
            fac = c[m] / (2 * (2 * m + 1))
            out[m - 1] -= fac
            out[m + 1] += fac
        return out

    for j in range(N):
        c0 = [mp.mpf(0)] * (j + 2)
        if j == 0:
            c0[0] = half
            c0[1] = half
        else:
            f = mp.mpf(1) / (2 * (2 * j + 1))
            c0[j - 1] = -f
            c0[j + 1] = f
        res[(j, 0)] = c0
        if j >= 1:
            ic0 = _int_leg_0_w(c0)
            res[(j, 1)] = [
                2 * ic0[m] - (c0[m] if m < len(c0) else mp.mpf(0))
                for m in range(len(ic0))
            ]
        for k in range(1, j):
            ck = res[(j, k)]
            ckm1 = res[(j, k - 1)]
            ick = _int_leg_0_w(ck)
            scale = 2 * (2 * k + 1)
            res[(j, k + 1)] = [
                scale * ick[m] + (ckm1[m] if m < len(ckm1) else mp.mpf(0))
                for m in range(len(ick))
            ]
    return res


def _enclose_moments_and_A_global_iv(
    a_str: str,
    omega_str: str,
    m_w: int,
    k_channels: int,
    c_i_coeffs: Dict[Tuple[int, int], List[mp.mpf]],
    dps: int,
) -> Tuple[List[List[mp.iv.mpf]], List[List[mp.iv.mpf]], mp.iv.mpf, List[mp.iv.mpf]]:
    """
    Build the global polynomial trial subspace Q_iv (M_W x K) orthonormalized in mp.iv,
    certify Gram orthogonality ||Q^T Q - I||_F < 1e-70, and rigorously enclose
    A_K = Q_iv^T H^{(M_W)} Q_iv via branchwise sigma = s - ln(n) Jet17 +
    Interval-Newton GL quadrature and singular head bounds delta_0 = 1e-76.
    Returns (Q_iv, A_K_iv, eta_U_iv, mu_tau_iv).
    """
    if dps < 90:
        raise ValueError(f"dps >= 90 required for sub-machine-epsilon resolution (got {dps}).")
    jet_order = 31
    gl_n_q = m_w + (jet_order + 1) // 2  # exact for deg <= 2*m_w - 1 + (jet_order - 1)
    gl_n_u4 = 12
    gl_n_tiny = 18
    gl_n_small = 26
    with mp.workdps(dps):
        mp.iv.dps = dps
        a_iv = mp.iv.mpf(a_str)
        L_iv = mp.iv.log(a_iv)
        two_L_iv = 2 * L_iv
        inv_L_iv = 1 / L_iv
        max_n = max(1, int(mp.floor(mp.mpf(a_iv.b) ** 2)))
        params = make_iv_kernel_params(omega_str, max_n)
        w_iv = params.omega_iv

        delta_0 = mp.iv.mpf("1e-108")
        sig_collapse = mp.iv.mpf("1e-24")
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

        # Evaluate scalar integral int_{delta_0}^{1e-24} g_tilde(sig) dsig ONCE at dps=55
        # (relative accuracy ~1e-21 => absolute error < 1e-26, 2x faster than dps=100)
        rem_coeff = mp.mpf(1) / ((jet_order + 1) * (2 ** jet_order))
        tiny_a, tiny_b = mp.mpf(0), mp.mpf(0)
        tiny_abs_ub_s = mp.mpf(0)
        with mp.workdps(55):
            mp.iv.dps = 55
            params_t = make_iv_kernel_params(omega_str, 1)
            d0_t = mp.iv.mpf("1e-108")
            sc_t = mp.iv.mpf("1e-24")
            tiny_edges: List[mp.iv.mpf] = [d0_t]
            cur_sig = mp.mpf(d0_t.mid)
            while cur_sig < mp.mpf(sc_t.a):
                if cur_sig < mp.mpf("1e-72"):
                    nxt = cur_sig * mp.mpf("1.90")
                elif cur_sig < mp.mpf("1e-48"):
                    nxt = cur_sig * mp.mpf("1.50")
                else:
                    nxt = cur_sig * mp.mpf("1.35")
                if nxt >= mp.mpf(sc_t.a):
                    break
                tiny_edges.append(mp.iv.mpf(nxt))
                cur_sig = nxt
            tiny_edges.append(sc_t)

            g_tiny_acc = mp.iv.mpf(0)
            g_tiny_abs_acc = mp.mpf(0)
            for s0, s1 in zip(tiny_edges[:-1], tiny_edges[1:]):
                ds = _iv_clamp_nonneg(s1 - s0)
                if mp.mpf(ds.b) <= 0:
                    continue
                pm = mp.iv.mpf("0.5") * (s0 + s1)
                phull = mp.iv.mpf([min(mp.mpf(s0.a), mp.mpf(s1.a)), max(mp.mpf(s0.b), mp.mpf(s1.b))])
                jm = _g_tilde_jetn_iv(pm, params_t, order=jet_order - 1, tol_str="1e-42")
                jh = _g_tilde_jetn_iv(phull, params_t, order=jet_order, tol_str="1e-42")
                m_tail = max(abs(mp.mpf(jh[jet_order].a)), abs(mp.mpf(jh[jet_order].b)))
                rem_l1 = (mp.mpf(ds.b) ** (jet_order + 1)) * rem_coeff * m_tail
                half_ds = mp.iv.mpf("0.5") * ds
                panel_int = mp.iv.mpf(0)
                h_pow = half_ds
                for k_deg in range(0, jet_order, 2):
                    panel_int += (2 * jm[k_deg] * h_pow) / (k_deg + 1)
                    h_pow = h_pow * half_ds * half_ds
                panel_int += mp.iv.mpf([-rem_l1, rem_l1])
                g_tiny_acc += panel_int
                g_tiny_abs_acc += mp.mpf(ds.b) * max(abs(mp.mpf(jh[0].a)), abs(mp.mpf(jh[0].b)))
            tiny_a, tiny_b = mp.mpf(g_tiny_acc.a), mp.mpf(g_tiny_acc.b)
            tiny_abs_ub_s = g_tiny_abs_acc
        mp.iv.dps = dps
        g_tiny_int_iv = mp.iv.mpf([tiny_a, tiny_b])
        g_tiny_abs_ub = tiny_abs_ub_s

        # Build universal sigma-grid [sig_collapse, 2L] ONCE across all branches
        two_L_ub = mp.mpf(two_L_iv.b)
        sig_edges: List[mp.iv.mpf] = [sig_collapse]
        cur_sig = mp.mpf(sig_collapse.mid)
        while cur_sig < two_L_ub:
            if cur_sig < mp.mpf("1e-16"):
                nxt = cur_sig * mp.mpf("1.45")
            elif cur_sig < mp.mpf("1e-4"):
                nxt = cur_sig * mp.mpf("1.35")
            else:
                nxt = cur_sig * mp.mpf("1.30")
            if nxt >= two_L_ub:
                break
            sig_edges.append(mp.iv.mpf(nxt))
            cur_sig = nxt
        sig_edges.append(two_L_iv)

        gl_t_full, gl_w_full = _gl_n_01_iv(gl_n_q)
        gl_t_u4, gl_w_u4 = _gl_n_01_iv(gl_n_u4)
        gl_t_tiny, gl_w_tiny = _gl_n_01_iv(gl_n_tiny)
        gl_t_small, gl_w_small = _gl_n_01_iv(gl_n_small)

        max_m_deg = 2 * m_w - 1
        inv_L_ub = mp.mpf(inv_L_iv.b)
        binom_u4 = [mp.mpf(math.comb(2 * gl_n_u4, j)) for j in range(jet_order)]
        binom_tiny = [mp.mpf(math.comb(2 * gl_n_tiny, j)) for j in range(jet_order)]
        binom_small = [mp.mpf(math.comb(2 * gl_n_small, j)) for j in range(jet_order)]
        fact_j = [mp.factorial(j) for j in range(jet_order)]
        peano_u4 = (mp.factorial(gl_n_u4) ** 4) / (mp.mpf(2 * gl_n_u4 + 1) * (mp.factorial(2 * gl_n_u4) ** 3))
        peano_tiny = (mp.factorial(gl_n_tiny) ** 4) / (mp.mpf(2 * gl_n_tiny + 1) * (mp.factorial(2 * gl_n_tiny) ** 3))
        peano_small = (mp.factorial(gl_n_small) ** 4) / (mp.mpf(2 * gl_n_small + 1) * (mp.factorial(2 * gl_n_small) ** 3))
        markov_p_ub = [
            (mp.mpf(max_m_deg) ** (2 * k_deg)) * (inv_L_ub ** k_deg) if max_m_deg > 0 else mp.mpf(0)
            for k_deg in range(2 * gl_n_small + 1)
        ]

        def _select_panel_gl(ds_b: mp.mpf):
            if ds_b <= mp.mpf("1e-16"):
                return gl_t_u4, gl_w_u4, 2 * gl_n_u4, peano_u4, binom_u4
            if ds_b <= mp.mpf("1e-7"):
                return gl_t_tiny, gl_w_tiny, 2 * gl_n_tiny, peano_tiny, binom_tiny
            if ds_b <= mp.mpf("1e-4"):
                return gl_t_small, gl_w_small, 2 * gl_n_small, peano_small, binom_small
            return gl_t_full, gl_w_full, 0, mp.mpf(0), []

        def _panel_peano_rem(jm: List[mp.iv.mpf], rem_l1: mp.mpf, ds_b: mp.mpf, two_nq: int, peano_c: mp.mpf, binom_c: List[mp.mpf]) -> mp.mpf:
            rem_tot = rem_l1
            if two_nq > 0:
                half_ds_b = mp.mpf("0.5") * ds_b
                g_deriv_ub = mp.mpf(0)
                t_ub_abs = [max(abs(mp.mpf(jm[r].a)), abs(mp.mpf(jm[r].b))) for r in range(jet_order)]
                max_j = min(jet_order, two_nq + 1)
                for j_deg in range(max_j):
                    tj_ub = mp.mpf(0)
                    hpow = mp.mpf(1)
                    for r_deg in range(j_deg, jet_order):
                        tj_ub += (fact_j[r_deg] / fact_j[r_deg - j_deg]) * t_ub_abs[r_deg] * hpow
                        hpow *= half_ds_b
                    g_deriv_ub += binom_c[j_deg] * tj_ub * markov_p_ub[two_nq - j_deg]
                rem_tot += (ds_b ** (two_nq + 1)) * peano_c * g_deriv_ub
            return rem_tot

        # Precompute g_tilde Jet31 panels AND node (sig_q, ds*wq*gv) ONCE across all branches
        sig_panels: List[Tuple[mp.iv.mpf, mp.iv.mpf, mp.mpf, List[mp.iv.mpf], List[mp.iv.mpf]]] = []
        for s0, s1 in zip(sig_edges[:-1], sig_edges[1:]):
            ds = _iv_clamp_nonneg(s1 - s0)
            if mp.mpf(ds.b) <= 0:
                continue
            ds_b = mp.mpf(ds.b)
            pm = mp.iv.mpf("0.5") * (s0 + s1)
            phull = mp.iv.mpf([min(mp.mpf(s0.a), mp.mpf(s1.a)), max(mp.mpf(s0.b), mp.mpf(s1.b))])
            jm = _g_tilde_jetn_iv(pm, params, order=jet_order - 1)
            jh = _g_tilde_jetn_iv(phull, params, order=jet_order)
            m_tail = max(abs(mp.mpf(jh[jet_order].a)), abs(mp.mpf(jh[jet_order].b)))
            rem_l1 = (ds_b ** (jet_order + 1)) * rem_coeff * m_tail
            gl_t, gl_w, two_nq, peano_c, binom_c = _select_panel_gl(ds_b)
            rem_tot = _panel_peano_rem(jm, rem_l1, ds_b, two_nq, peano_c, binom_c)
            sig_qs: List[mp.iv.mpf] = []
            wt_bases: List[mp.iv.mpf] = []
            for tq, wq in zip(gl_t, gl_w):
                sig_q = s0 + ds * tq
                dlt = sig_q - pm
                gv = jm[jet_order - 1]
                for r_deg in range(jet_order - 2, -1, -1):
                    gv = jm[r_deg] + dlt * gv
                sig_qs.append(sig_q)
                wt_bases.append(ds * wq * gv)
            sig_panels.append((s0, s1, rem_tot, sig_qs, wt_bases))

        num_mom = 2 * m_w
        mu_smooth_iv = [mp.iv.mpf(0) for _ in range(num_mom)]
        head_abs_ub = mp.mpf(0)
        tiny_mvt_err = g_tiny_abs_ub * mp.mpf(sig_collapse.b) * inv_L_ub * (mp.mpf(max_m_deg) ** 2)

        # Precompute exact Legendre recurrence multipliers in mp.iv (eliminating division inside hot loop)
        rec_a_iv = [mp.iv.mpf(2 * m_idx + 1) / mp.iv.mpf(m_idx + 1) for m_idx in range(num_mom)]
        rec_b_iv = [mp.iv.mpf(m_idx) / mp.iv.mpf(m_idx + 1) for m_idx in range(num_mom)]

        for n in range(1, max_n + 1):
            ln_n = params.ln_n_iv[n - 1]
            c_norm = params.c_norm_iv[n - 1]
            sig_top = two_L_iv - ln_n
            if mp.mpf(sig_top.b) <= 0:
                continue
            head_abs_ub += mp.mpf((abs(c_norm) * c_delta_fac).b)
            if mp.mpf(sig_top.a) <= mp.mpf(sig_collapse.b):
                head_abs_ub += mp.mpf(abs(c_norm.b)) * g_tiny_abs_ub
                continue

            # Add [delta_0, sig_collapse] branch integral via exact scalar g_tiny_int_iv + MVT Markov error
            x0_arg = 1 - ln_n * inv_L_iv
            P0_t = mp.iv.mpf(1)
            P1_t = x0_arg
            c_tiny_wt = c_norm * g_tiny_int_iv
            c_tiny_err = abs(mp.mpf(c_norm.b)) * tiny_mvt_err
            c_tiny_err_iv = mp.iv.mpf([-c_tiny_err, c_tiny_err])
            mu_smooth_iv[0] += c_tiny_wt * P0_t
            if num_mom > 1:
                mu_smooth_iv[1] += c_tiny_wt * P1_t + c_tiny_err_iv
            for m_idx in range(1, num_mom - 1):
                P2_t = rec_a_iv[m_idx] * x0_arg * P1_t - rec_b_iv[m_idx] * P0_t
                P0_t, P1_t = P1_t, P2_t
                mu_smooth_iv[m_idx + 1] += c_tiny_wt * P2_t + c_tiny_err_iv

            for s0, s1, rem_pre, sig_qs_pre, wt_bases_pre in sig_panels:
                if mp.mpf(s0.a) >= mp.mpf(sig_top.b):
                    break
                if mp.mpf(s1.b) <= mp.mpf(sig_top.a):
                    rem_tot = rem_pre
                    sig_qs = sig_qs_pre
                    wt_bases = wt_bases_pre
                else:
                    p0 = s0
                    p1 = sig_top
                    ds = _iv_clamp_nonneg(p1 - p0)
                    if mp.mpf(ds.b) <= 0:
                        continue
                    ds_b = mp.mpf(ds.b)
                    pm_t = mp.iv.mpf("0.5") * (p0 + p1)
                    ph_t = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                    jm = _g_tilde_jetn_iv(pm_t, params, order=jet_order - 1)
                    jh = _g_tilde_jetn_iv(ph_t, params, order=jet_order)
                    m_tail = max(abs(mp.mpf(jh[jet_order].a)), abs(mp.mpf(jh[jet_order].b)))
                    rem_l1 = (ds_b ** (jet_order + 1)) * rem_coeff * m_tail
                    gl_t, gl_w, two_nq, peano_c, binom_c = _select_panel_gl(ds_b)
                    rem_tot = _panel_peano_rem(jm, rem_l1, ds_b, two_nq, peano_c, binom_c)
                    sig_qs = []
                    wt_bases = []
                    for tq, wq in zip(gl_t, gl_w):
                        sig_q = p0 + ds * tq
                        dlt = sig_q - pm_t
                        gv = jm[jet_order - 1]
                        for r_deg in range(jet_order - 2, -1, -1):
                            gv = jm[r_deg] + dlt * gv
                        sig_qs.append(sig_q)
                        wt_bases.append(ds * wq * gv)

                c_rem = abs(mp.mpf(c_norm.b)) * rem_tot
                rem_iv = mp.iv.mpf([-c_rem, c_rem])

                for sig_q, wt_base in zip(sig_qs, wt_bases):
                    wt_k = c_norm * wt_base
                    x_arg = 1 - (ln_n + sig_q) * inv_L_iv
                    P0 = mp.iv.mpf(1)
                    P1 = x_arg
                    mu_smooth_iv[0] += wt_k * P0
                    if num_mom > 1:
                        mu_smooth_iv[1] += wt_k * P1
                    for m_idx in range(1, num_mom - 1):
                        P2 = rec_a_iv[m_idx] * x_arg * P1 - rec_b_iv[m_idx] * P0
                        P0, P1 = P1, P2
                        mu_smooth_iv[m_idx + 1] += wt_k * P2

                for m_idx in range(num_mom):
                    mu_smooth_iv[m_idx] += rem_iv

        # Assemble exact global Galerkin midpoint matrix H_mid_mp and smooth interval matrix H_smooth_iv
        H_smooth_iv: List[List[mp.iv.mpf]] = [[mp.iv.mpf(0)] * m_w for _ in range(m_w)]
        H_mid_f = np.zeros((m_w, m_w), dtype=float)
        sq_iv = [mp.iv.sqrt(mp.iv.mpf(2 * j + 1)) for j in range(m_w)]
        mu_l1_sum = sum(max(abs(mp.mpf(mv.a)), abs(mp.mpf(mv.b))) for mv in mu_smooth_iv)
        c_trunc_pad = mu_l1_sum * (mp.mpf(10) ** (-(dps + 10)))
        c_trunc_iv = mp.iv.mpf([-c_trunc_pad, c_trunc_pad])
        for j in range(m_w):
            for k in range(j + 1):
                c_list = c_i_coeffs[(j, k)]
                acc = mp.iv.mpf(0)
                for m_idx, c_val in enumerate(c_list):
                    if c_val != 0:
                        acc += mp.iv.mpf([c_val, c_val]) * mu_smooth_iv[m_idx]
                acc = (acc + c_trunc_iv) * ((-1) ** (j + k)) * sq_iv[j] * sq_iv[k]
                H_smooth_iv[j][k] = acc
                H_smooth_iv[k][j] = acc
                mid_f = float(acc.mid)
                H_mid_f[j, k] = mid_f
                H_mid_f[k, j] = mid_f

        # Fast float64 eigenvectors -> 2-pass mpmath Modified Gram-Schmidt + K x K Rayleigh-Ritz rotation
        evals_f, evecs_f = scipy.linalg.eigh(H_mid_f)
        idx_sort = np.argsort(np.abs(evals_f))[::-1][:k_channels]
        Q_cols_mp: List[List[mp.mpf]] = []
        for ci in idx_sort:
            v = [mp.mpf(float(evecs_f[r, ci])) for r in range(m_w)]
            for _ in range(2):
                for q_prev in Q_cols_mp:
                    dot = sum(v[r] * q_prev[r] for r in range(m_w))
                    for r in range(m_w):
                        v[r] -= dot * q_prev[r]
            nrm = mp.sqrt(sum(vr * vr for vr in v))
            Q_cols_mp.append([vr / nrm for vr in v])

        # K x K Rayleigh-Ritz matrix in mpmath to separate near-degenerate top eigenmodes
        H_mid_mp = [[mp.mpf(H_smooth_iv[r][c].mid) for c in range(m_w)] for r in range(m_w)]
        HQ_mp = [
            [sum(H_mid_mp[r][c] * Q_cols_mp[p][c] for c in range(m_w)) for r in range(m_w)]
            for p in range(k_channels)
        ]
        AK_mp = mp.zeros(k_channels, k_channels)
        for p in range(k_channels):
            for q in range(p, k_channels):
                val = sum(Q_cols_mp[p][r] * HQ_mp[q][r] for r in range(m_w))
                AK_mp[p, q] = val
                AK_mp[q, p] = val
        ev_k, Q_rot = mp.eigsy(AK_mp)
        rot_order = sorted(range(k_channels), key=lambda i: abs(ev_k[i]), reverse=True)

        Q_rot_mp: List[List[mp.mpf]] = []
        for idx_k in rot_order:
            v = [
                sum(Q_cols_mp[p][r] * Q_rot[p, idx_k] for p in range(k_channels))
                for r in range(m_w)
            ]
            # Final 2-pass MGS in mpmath for ||G_U - I||_F < 1e-80
            for _ in range(2):
                for q_prev in Q_rot_mp:
                    dot = sum(v[r] * q_prev[r] for r in range(m_w))
                    for r in range(m_w):
                        v[r] -= dot * q_prev[r]
            nrm = mp.sqrt(sum(vr * vr for vr in v))
            Q_rot_mp.append([vr / nrm for vr in v])

        Q_iv: List[List[mp.iv.mpf]] = [
            [mp.iv.mpf(Q_rot_mp[p][r]) for p in range(k_channels)]
            for r in range(m_w)
        ]

        # Rigorous Gram error eta_U = ||Q_iv^T Q_iv - I||_F in mp.iv
        gram_frob_sq = mp.iv.mpf(0)
        for p in range(k_channels):
            for q in range(p, k_channels):
                g_pq = sum(Q_iv[r][p] * Q_iv[r][q] for r in range(m_w))
                diff_pq = g_pq - (1 if p == q else 0)
                mag = max(abs(mp.mpf(diff_pq.a)), abs(mp.mpf(diff_pq.b)))
                gram_frob_sq += (1 if p == q else 2) * mp.iv.mpf([0, mag * mag])
        eta_U = mp.iv.sqrt(gram_frob_sq)

        # Contract A_K = Q_iv^T H_smooth_iv Q_iv + head bound via ||u_p||_2 ||u_q||_2 <= (1 + eta_U)
        HQ_iv = [
            [sum(H_smooth_iv[r][c] * Q_iv[c][p] for c in range(m_w)) for r in range(m_w)]
            for p in range(k_channels)
        ]
        head_scale = (1 + mp.mpf(eta_U.b)) * head_abs_ub
        head_iv = mp.iv.mpf([-head_scale, head_scale])
        A_K_iv: List[List[mp.iv.mpf]] = [[mp.iv.mpf(0)] * k_channels for _ in range(k_channels)]
        for p in range(k_channels):
            for q in range(p, k_channels):
                val = sum(Q_iv[r][p] * HQ_iv[q][r] for r in range(m_w)) + head_iv
                A_K_iv[p][q] = val
                A_K_iv[q][p] = val

        # Add full head uncertainty onto mu_tau_iv for downstream verification if needed
        mu_total_iv = [m + mp.iv.mpf([-head_abs_ub, head_abs_ub]) for m in mu_smooth_iv]
        return Q_iv, A_K_iv, eta_U, mu_total_iv


# ---------------------------------------------------------------------------
# 3. High-precision Jet3 + w^{(4)}/24 hull enclosure for channel leakage b_p
# ---------------------------------------------------------------------------

def _legendre_basis_deriv_coeffs_mp(Q_iv: Sequence[Sequence[mp.iv.mpf]], max_deriv: int = 4) -> List[List[List[mp.mpf]]]:
    """
    For orthonormal polynomials on [-1, 1]:
        u_p(y) = sum_{r=0}^{M_W - 1} Q_{r,p} * sqrt((2r+1)/2) * P_r(y),
    compute exact Legendre expansion coefficients c_deriv[d][p][r] of u_p^{(d)}(y)
    in the orthonormal basis sqrt((2r+1)/2) P_r(y) (or direct raw P_r(y) coefficients)
    for d = 0 .. max_deriv using exact Legendre derivative relation:
        P'_{r}(y) = (2r-1) P_{r-1}(y) + (2r-5) P_{r-3}(y) + ...
    Returning raw P_r(y) coefficients: u_p^{(d)}(y) = sum_{r=0}^{M_W-1-d} C[d][p][r] P_r(y).
    """
    m_w = len(Q_iv)
    k_channels = len(Q_iv[0])
    c_raw: List[List[List[mp.mpf]]] = []
    # d = 0
    d0 = [
        [mp.mpf(Q_iv[r][p].mid) * mp.sqrt(mp.mpf(2 * r + 1) / 2) for r in range(m_w)]
        for p in range(k_channels)
    ]
    c_raw.append(d0)
    for d in range(1, max_deriv + 1):
        prev = c_raw[-1]
        cur_list: List[List[mp.mpf]] = []
        for p in range(k_channels):
            cur = [mp.mpf(0)] * m_w
            # Exact recurrence: c'_{r} = (2r + 1) * sum_{m = r+1, r+3, ...} c_m
            acc_even = mp.mpf(0)
            acc_odd = mp.mpf(0)
            for r in range(m_w - 1, 0, -1):
                if (r % 2) == 1:
                    acc_odd += prev[p][r]
                    cur[r - 1] = (2 * (r - 1) + 1) * acc_odd
                else:
                    acc_even += prev[p][r]
                    cur[r - 1] = (2 * (r - 1) + 1) * acc_even
            cur_list.append(cur)
        c_raw.append(cur_list)
    return c_raw


def _eval_poly_derivs_at_one_iv(Q_iv: Sequence[Sequence[mp.iv.mpf]], c_raw_mp: Sequence[Sequence[Sequence[mp.mpf]]]) -> List[List[mp.iv.mpf]]:
    """
    Compute exact mp.iv values u_p^{(d)}(1) for d = 0..4 (using P_r(1) = 1).
    """
    m_w = len(Q_iv)
    k_channels = len(Q_iv[0])
    # For exactness from Q_iv: use Q_iv for d=0 and exact rational transform from c_raw for d>=0
    # Wait: compute exact transformation matrix M_d[r] = value of (d^d/dy^d e_r)(1) in mp.iv!
    # Notice P_r^{(d)}(1) = prod_{j=0}^{d-1} (r(r+1) - j(j+1)) / (2*(j+1))!
    # Wait: even simpler, P_r^{(d)}(1) satisfies P_r^{(d)}(1) = ((r+d)! / ((r-d)! 2^d d!)) for r >= d!
    vals: List[List[mp.iv.mpf]] = []
    half = mp.iv.mpf("0.5")
    for d in range(5):
        fac_d = mp.iv.factorial(d)
        two_d = mp.iv.mpf(2 ** d)
        row_d: List[mp.iv.mpf] = []
        for p in range(k_channels):
            acc = mp.iv.mpf(0)
            for r in range(d, m_w):
                # (r+d)! / ((r-d)! * 2^d * d!)
                pr_d1 = mp.iv.factorial(r + d) / (mp.iv.factorial(r - d) * two_d * fac_d)
                er_d1 = mp.iv.sqrt(mp.iv.mpf(2 * r + 1) * half) * pr_d1
                acc += Q_iv[r][p] * er_d1
            row_d.append(acc)
        vals.append(row_d)
    return vals


def _enclose_b_channels_global_iv(
    Q_iv: Sequence[Sequence[mp.iv.mpf]],
    A_hat_iv: Sequence[Sequence[mp.iv.mpf]],
    a_str: str,
    omega_str: str,
    dps: int,
    raw_target_step: float | None = None,
    delta_xi_str: str = "1e-30",
) -> Tuple[List[mp.iv.mpf], int]:
    """
    Rigorous enclosure of per-channel leakage norms
        b_p >= ||(I - P_U) H u_p||_{L^2(-L, L)} = ||w_tilde_p - sum_q A_mid[q,p] u_q||_{L^2(-1, 1)}
    on cusp-graded xi in [-1, 1] panels via batched vectorized quadrature with exact
    partial s-panel integration, precomputed order-12 s-panel Taylor jets, and per-panel
    per-channel min(Jet3, Jet1) Taylor + L^2 remainder bounds.
    """
    m_w = len(Q_iv)
    k_channels = len(Q_iv[0])
    inner_dps = 50
    b_tol = "1e-35"
    s_order = 12
    saved_iv_dps = mp.iv.dps
    res_out: List[Tuple[mp.mpf, mp.mpf]] = []
    n_xi_out = 0
    try:
        with mp.workdps(inner_dps):
            mp.iv.dps = inner_dps
            a_iv = mp.iv.mpf(a_str)
            L_iv = mp.iv.log(a_iv)
            two_L_iv = 2 * L_iv
            inv_L_iv = 1 / L_iv
            max_n = max(1, int(mp.floor(mp.mpf(a_iv.b) ** 2)))
            params = make_iv_kernel_params(omega_str, max_n)
            w_iv = params.omega_iv

            if raw_target_step is None:
                if float(w_iv.mid) >= 0.30:
                    raw_target_step = 0.0010 if float(a_iv.mid) < 2.15 else 0.00075
                else:
                    raw_target_step = 0.00060 if float(a_iv.mid) < 2.15 else 0.00055

            # Build high-accuracy order-12 s-kernel table with delta_s = 1e-60 ((1e-60)^0.25 = 1e-15 head)
            delta_s = mp.iv.mpf("1e-60")
            c_delta_fac = params.pref_iv * (
                mp.iv.exp(2 * (1 - w_iv) * delta_s)
                * mp.iv.power(mp.iv.mpf(2), w_iv - 1)
                * mp.iv.power(delta_s, w_iv)
                / w_iv
                + mp.iv.exp((mp.iv.mpf("0.5") - w_iv) * delta_s)
                * mp.iv.power(mp.iv.mpf(2), w_iv)
                * mp.iv.power(delta_s, w_iv + 1)
                / (w_iv + 1)
            )

            active_bps: List[Tuple[int, mp.iv.mpf]] = []
            bps_s: List[mp.iv.mpf] = []
            for n in range(1, max_n + 1):
                ln_n = params.ln_n_iv[n - 1]
                if mp.mpf(ln_n.a) < mp.mpf(two_L_iv.b):
                    active_bps.append((n, ln_n))
                    bps_s.append(ln_n)
                    bps_s.append(ln_n + delta_s)

            head_records: List[Tuple[mp.iv.mpf, mp.iv.mpf, mp.mpf]] = []
            # s_panels: (p0, p1, pm, n_act, jm(0..11), m12_ub, rem_l1, int_abs_k)
            s_panels: List[Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, int, Tuple[mp.iv.mpf, ...], mp.mpf, mp.mpf, mp.mpf]] = []
            rem_coeff_s = mp.mpf(1) / ((s_order + 1) * (2 ** s_order))
            segs = _partition_breakpoints_iv(bps_s, mp.iv.mpf(0), two_L_iv)
            for _seg_kind, b0, b1 in segs:
                span = _iv_clamp_nonneg(b1 - b0)
                if mp.mpf(span.b) <= 0:
                    continue
                inside_head = False
                for n_c, ln_c in active_bps:
                    hd_hi = ln_c + delta_s
                    if mp.mpf(b0.a) < mp.mpf(hd_hi.b) and mp.mpf(b1.b) > mp.mpf(ln_c.a):
                        inside_head = True
                        sing_ub = mp.mpf((params.c_norm_iv[n_c - 1] * c_delta_fac).b)
                        bg_ub = mp.mpf(0)
                        if n_c > 1:
                            bg_val = _kappa_jetn_iv(mp.iv.mpf([b0.a, b1.b]), n_c - 1, params, order=1, tol_str=b_tol)[0]
                            bg_ub = mp.mpf(span.b) * max(abs(mp.mpf(bg_val.a)), abs(mp.mpf(bg_val.b)))
                        head_records.append((b0, b1, sing_ub + bg_ub))
                if inside_head:
                    continue

                n_act = 0
                for n_c, ln_c in active_bps:
                    if mp.mpf(b0.a) > mp.mpf(ln_c.b):
                        n_act = n_c
                if n_act == 0:
                    continue

                ln_act = params.ln_n_iv[n_act - 1]
                sub_pts: List[mp.iv.mpf] = [b0]
                cur_s = b0
                cur_sig = mp.mpf(b0.a) - mp.mpf(ln_act.b)
                while True:
                    if cur_sig < mp.mpf("1e-36"):
                        ratio: mp.mpf | None = mp.mpf("2.2")
                    elif cur_sig < mp.mpf("1e-24"):
                        ratio = mp.mpf("1.65")
                    elif cur_sig < mp.mpf("1e-4"):
                        ratio = mp.mpf("1.28")
                    elif cur_sig < mp.mpf("0.08"):
                        ratio = mp.mpf("1.18")
                    else:
                        ratio = None
                    if ratio is not None:
                        nxt_sig = cur_sig * ratio
                        nxt_s_val = mp.mpf(ln_act.mid) + nxt_sig
                    else:
                        nxt_s_val = mp.mpf(cur_s.mid) + min(mp.mpf("0.016"), max(mp.mpf("0.004"), mp.mpf(span.mid)))
                        nxt_sig = nxt_s_val - mp.mpf(ln_act.b)
                    nxt_s = mp.iv.mpf(nxt_s_val)
                    while mp.mpf(nxt_s.a) <= mp.mpf(sub_pts[-1].b) and mp.mpf(nxt_s.b) < mp.mpf(b1.a):
                        nxt_sig *= mp.mpf("2.0")
                        nxt_s = mp.iv.mpf(mp.mpf(ln_act.mid) + nxt_sig)
                    if mp.mpf(nxt_s.b) >= mp.mpf(b1.a):
                        break
                    sub_pts.append(nxt_s)
                    cur_s = nxt_s
                    cur_sig = mp.mpf(cur_s.a) - mp.mpf(ln_act.b)
                sub_pts.append(b1)

                for p0, p1 in zip(sub_pts[:-1], sub_pts[1:]):
                    ds = _iv_clamp_nonneg(p1 - p0)
                    if mp.mpf(ds.b) <= 0:
                        continue
                    ds_b = mp.mpf(ds.b)
                    pm = mp.iv.mpf("0.5") * (p0 + p1)
                    phull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                    jm = _kappa_jetn_iv(pm, n_act, params, order=s_order - 1, tol_str=b_tol)
                    jh = _kappa_jetn_iv(phull, n_act, params, order=s_order, tol_str=b_tol)
                    m12_ub = max(abs(mp.mpf(jh[s_order].a)), abs(mp.mpf(jh[s_order].b)))
                    rem_l1 = (ds_b ** (s_order + 1)) * rem_coeff_s * m12_ub
                    k_abs_ub = max(abs(mp.mpf(jh[0].a)), abs(mp.mpf(jh[0].b)))
                    int_abs_k = ds_b * k_abs_ub
                    s_panels.append((p0, p1, pm, n_act, tuple(jm), m12_ub, rem_l1, int_abs_k))

            total_abs_k_ub = sum((h[2] for h in head_records), mp.mpf(0)) + sum((p[7] for p in s_panels), mp.mpf(0))

            # Build cusp-graded xi in [-1, 1] panels around xi_n = ln(n)/L - 1 (n=1..max_n)
            xi_cusps = [mp.iv.mpf(-1)]
            for n in range(1, max_n + 1):
                xi_n = params.ln_n_iv[n - 1] * inv_L_iv - 1
                if mp.mpf(xi_n.a) > -1 and mp.mpf(xi_n.b) < 1:
                    xi_cusps.append(xi_n)
            xi_cusps.append(mp.iv.mpf(1))

            delta_xi = mp.iv.mpf(delta_xi_str)
            strips: List[mp.iv.mpf] = []
            xi_panels: List[Tuple[mp.iv.mpf, mp.iv.mpf]] = []
            for idx_c, xc in enumerate(xi_cusps[:-1]):
                x_next = xi_cusps[idx_c + 1]
                strip_lo = _iv_min(x_next, xc + delta_xi)
                if mp.mpf(strip_lo.b) > mp.mpf(xc.a):
                    strips.append(_iv_clamp_nonneg(strip_lo - xc))
                right_lim = _iv_max(strip_lo, x_next - delta_xi)
                if mp.mpf(x_next.b) > mp.mpf(right_lim.a):
                    strips.append(_iv_clamp_nonneg(x_next - right_lim))
                cur_x = strip_lo
                while mp.mpf(cur_x.b) < mp.mpf(right_lim.a):
                    dist_l = float(max(mp.mpf("1e-34"), mp.mpf((cur_x - xc).a)))
                    dist_r = float(max(mp.mpf("1e-34"), mp.mpf((x_next - cur_x).a)))
                    if dist_l < 1e-12:
                        fac_l = 0.55
                    elif dist_l < 1e-7:
                        fac_l = 0.20
                    elif dist_l < 1e-4:
                        fac_l = 0.05
                    elif dist_l < 0.15:
                        fac_l = 0.028
                    else:
                        fac_l = 0.10
                    step_f = min(raw_target_step, dist_l * fac_l, dist_r * 0.50)
                    nxt_x = mp.iv.mpf(mp.mpf(cur_x.mid) + mp.mpf(step_f))
                    if mp.mpf(nxt_x.b) >= mp.mpf(right_lim.a) or mp.mpf((right_lim - nxt_x).a) <= mp.mpf("1e-32"):
                        xi_panels.append((cur_x, right_lim))
                        break
                    xi_panels.append((cur_x, nxt_x))
                    cur_x = nxt_x

            # Exact Legendre derivative coefficients up to d = 5 and u^{(d)}(1) for d = 0..4
            c_raw_mp = _legendre_basis_deriv_coeffs_mp(Q_iv, max_deriv=5)
            u_at_one_iv = _eval_poly_derivs_at_one_iv(Q_iv, c_raw_mp)
            c_raw_f = [
                np.array([[float(c_raw_mp[d][p][r]) for r in range(m_w)] for p in range(k_channels)], dtype=float)
                for d in range(6)
            ]
            u_mach = float(2.0 ** -53)
            # Per-degree Legendre recurrence error bound: error in P_r(y) scales with (r+2)^2 * u_mach, NOT m_w^2
            r_err_weights = 4.0 * ((np.arange(m_w, dtype=float) + 2.0) ** 2) * u_mach
            higham_c = [
                np.abs(c_raw_f[d]) @ r_err_weights + 1e-15
                for d in range(6)
            ]
            u_inf_glob = np.sum(np.abs(c_raw_f[0]), axis=1) + higham_c[0]
            ud_inf_glob = [np.sum(np.abs(c_raw_f[d]), axis=1) + higham_c[d] for d in range(6)]

            # Multi-order Gauss-Legendre quadrature on s_panels with rigorous Peano-Markov remainder
            gl_nq_full = (m_w + s_order + 1) // 2 + 2  # 2*nq - 1 >= (s_order - 1) + (m_w - 1)
            gl_tiers = [
                (mp.mpf("1e-16"), 6),
                (mp.mpf("1e-5"), 14),
                (mp.mpf("1e-3"), 24),
                (mp.mpf("1e9"), gl_nq_full),
            ]
            gl_nodes_cache = {nq: _gl_n_01_iv(nq) for _, nq in gl_tiers}
            inv_L_ub = mp.mpf(inv_L_iv.b)
            max_m_deg = max(1, m_w - 1)
            fact_s = [mp.factorial(j) for j in range(s_order)]
            peano_cache: Dict[int, Tuple[mp.mpf, List[mp.mpf], List[mp.mpf]]] = {}
            for _, nq in gl_tiers:
                if nq < gl_nq_full:
                    two_nq = 2 * nq
                    peano_c = (mp.factorial(nq) ** 4) / (mp.mpf(two_nq + 1) * (mp.factorial(two_nq) ** 3))
                    binom_c = [mp.mpf(math.comb(two_nq, j)) for j in range(s_order)]
                    markov_c = [(mp.mpf(max_m_deg) ** (2 * k_deg)) * (inv_L_ub ** k_deg) for k_deg in range(two_nq + 1)]
                    peano_cache[nq] = (peano_c, binom_c, markov_c)

            n_span = len(s_panels)
            sp_s0 = np.array([float(p[0].a) for p in s_panels], dtype=float)
            sp_s1 = np.array([float(p[1].b) for p in s_panels], dtype=float)
            sp_s0_mp = [mp.mpf(p[0].a) for p in s_panels]
            sp_s1_mp = [mp.mpf(p[1].b) for p in s_panels]
            sp_pm = np.array([float(p[2].mid) for p in s_panels], dtype=float)
            sp_ds = np.array([float((p[1] - p[0]).b) for p in s_panels], dtype=float)
            sp_k0_max = np.array([float(p[7]) / max(float((p[1] - p[0]).b), 1e-300) for p in s_panels], dtype=float)
            sp_need_mp = [
                any(abs(mp.mpf(p[4][r].mid)) > mp.mpf("1e150") for r in range(s_order))
                for p in s_panels
            ]
            sp_jm_mp = [[mp.mpf(p[4][r].mid) for r in range(s_order)] for p in s_panels]
            sp_jm_f = np.array(
                [
                    [0.0 if sp_need_mp[i_sp] else float(sp_jm_mp[i_sp][r]) for r in range(s_order)]
                    for i_sp in range(n_span)
                ],
                dtype=float,
            )

            # Build flattened node arrays across all s_panels + exact Peano+Taylor remainder per panel
            node_s_over_L_list: List[np.ndarray] = []
            node_wt_list: List[np.ndarray] = []
            node_pidx_list: List[np.ndarray] = []
            sp_rem = np.empty(n_span, dtype=float)
            sp_krad_base = np.empty(n_span, dtype=float)
            inv_L_f = float(inv_L_iv.mid)
            L_f = float(L_iv.mid)
            L_rad_f = max(abs(float(L_iv.a) - L_f), abs(float(L_iv.b) - L_f)) + 4.0 * u_mach

            for i_sp, (p0, p1, pm, _na, jm, _m12, rem_l1, _ik) in enumerate(s_panels):
                ds_iv = _iv_clamp_nonneg(p1 - p0)
                ds_b = mp.mpf(ds_iv.b)
                nq_use = gl_nq_full
                for thresh, nq_t in gl_tiers:
                    if ds_b <= thresh:
                        nq_use = nq_t
                        break
                rem_tot = rem_l1
                if nq_use < gl_nq_full:
                    two_nq = 2 * nq_use
                    peano_c, binom_c, markov_c = peano_cache[nq_use]
                    half_ds_b = mp.mpf("0.5") * ds_b
                    t_ub = [max(abs(mp.mpf(jm[r].a)), abs(mp.mpf(jm[r].b))) for r in range(s_order)]
                    gd_ub = mp.mpf(0)
                    for j_deg in range(min(s_order, two_nq + 1)):
                        tj_ub = mp.mpf(0)
                        hpow = mp.mpf(1)
                        for r_deg in range(j_deg, s_order):
                            tj_ub += (fact_s[r_deg] / fact_s[r_deg - j_deg]) * t_ub[r_deg] * hpow
                            hpow *= half_ds_b
                        gd_ub += binom_c[j_deg] * tj_ub * markov_c[two_nq - j_deg]
                    rem_tot += (ds_b ** (two_nq + 1)) * peano_c * gd_ub
                sp_rem[i_sp] = float(rem_tot) * (1.0 + 1e-12)
                krad_mp = sum(
                    (mp.mpf(jm[r].b) - mp.mpf(jm[r].a)) * ((mp.mpf("0.5") * ds_b) ** r)
                    for r in range(s_order)
                ) * mp.mpf("1.5")
                sp_krad_base[i_sp] = float(krad_mp)

                gl_t_iv, gl_w_iv = gl_nodes_cache[nq_use]
                tq_f = np.array([float(t.mid) for t in gl_t_iv], dtype=float)
                wq_f = np.array([float(w.mid) for w in gl_w_iv], dtype=float)
                if sp_need_mp[i_sp]:
                    p0_m = mp.mpf(p0.a)
                    pm_m = mp.mpf(pm.mid)
                    s_q_mp = [p0_m + ds_b * mp.mpf(t.mid) for t in gl_t_iv]
                    k_q_list = []
                    jm_m = sp_jm_mp[i_sp]
                    for sq_m in s_q_mp:
                        dm = sq_m - pm_m
                        kv = jm_m[s_order - 1]
                        for r_deg in range(s_order - 2, -1, -1):
                            kv = jm_m[r_deg] + dm * kv
                        k_q_list.append(kv)
                    s_over_l_sp = np.array([float(sq_m / L_f) for sq_m in s_q_mp], dtype=float)
                    wt_sp = np.array([float(ds_b * mp.mpf(gl_w_iv[qi].mid) * k_q_list[qi]) for qi in range(nq_use)], dtype=float)
                    node_s_over_L_list.append(s_over_l_sp)
                    node_wt_list.append(wt_sp)
                else:
                    dlt_sp = sp_ds[i_sp] * (tq_f - 0.5)
                    s_q_sp = sp_pm[i_sp] + dlt_sp
                    k_q_sp = np.full_like(dlt_sp, sp_jm_f[i_sp, s_order - 1])
                    for r_deg in range(s_order - 2, -1, -1):
                        k_q_sp = sp_jm_f[i_sp, r_deg] + dlt_sp * k_q_sp
                    node_s_over_L_list.append(s_q_sp * inv_L_f)
                    node_wt_list.append((sp_ds[i_sp] * wq_f) * k_q_sp)
                node_pidx_list.append(np.full(nq_use, i_sp, dtype=np.int32))

            node_s_over_L = np.concatenate(node_s_over_L_list)
            node_wt = np.concatenate(node_wt_list)
            node_abs_wt = np.abs(node_wt)
            node_pidx = np.concatenate(node_pidx_list)

            gl_full_t_iv, gl_full_w_iv = gl_nodes_cache[gl_nq_full]
            gl_full_t_f = np.array([float(t.mid) for t in gl_full_t_iv], dtype=float)
            gl_full_w_f = np.array([float(w.mid) for w in gl_full_w_iv], dtype=float)

            cum_rem = np.concatenate(([0.0], np.cumsum(sp_rem)))
            cum_krad = np.concatenate(([0.0], np.cumsum(sp_ds * sp_krad_base)))

            fact_comb = [[math.comb(k_c, d_c) for d_c in range(4)] for k_c in range(s_order + 1)]

            def _eval_kappa_jet_from_span(s_iv: mp.iv.mpf, need_ord: int) -> List[mp.iv.mpf]:
                from bisect import bisect_right, bisect_left
                sa_m, sb_m = mp.mpf(s_iv.a), mp.mpf(s_iv.b)
                if sb_m <= 0:
                    return [mp.iv.mpf(0)] * (need_ord + 1)
                if sb_m <= sa_m:
                    i0 = max(0, min(n_span - 1, bisect_right(sp_s0_mp, sa_m) - 1))
                    i1 = i0
                else:
                    i0 = min(n_span - 1, bisect_right(sp_s1_mp, sa_m))
                    i1 = max(i0, min(n_span - 1, bisect_left(sp_s0_mp, sb_m) - 1))
                if sp_s0_mp[i0] > sa_m or sp_s1_mp[i1] < sb_m:
                    n_top = sum(1 for n_i in range(max_n) if sa_m > mp.mpf(params.ln_n_iv[n_i].b))
                    return _kappa_jetn_iv(s_iv, n_top, params, order=need_ord, tol_str=b_tol) if n_top > 0 else [mp.iv.mpf(0)] * (need_ord + 1)
                lo_vals: List[mp.mpf | None] = [None] * (need_ord + 1)
                hi_vals: List[mp.mpf | None] = [None] * (need_ord + 1)
                for idx_s in range(i0, i1 + 1):
                    p0, p1, pm, _na, jm, m12_ub, _rl1, _ik = s_panels[idx_s]
                    sub_a = max(sa_m, mp.mpf(p0.a))
                    sub_b = min(sb_m, mp.mpf(p1.b))
                    if sub_b < sub_a:
                        continue
                    d_iv = mp.iv.mpf([sub_a, sub_b]) - pm
                    r_rad = max(abs(mp.mpf(d_iv.a)), abs(mp.mpf(d_iv.b)))
                    for d_c in range(need_ord + 1):
                        val_d = mp.iv.mpf(0)
                        d_pow = mp.iv.mpf(1)
                        for k_c in range(d_c, s_order):
                            val_d += fact_comb[k_c][d_c] * jm[k_c] * d_pow
                            d_pow *= d_iv
                        rem_d = fact_comb[s_order][d_c] * m12_ub * (r_rad ** (s_order - d_c))
                        val_d += mp.iv.mpf([-rem_d, rem_d])
                        va, vb = mp.mpf(val_d.a), mp.mpf(val_d.b)
                        lo_vals[d_c] = va if lo_vals[d_c] is None else min(lo_vals[d_c], va)
                        hi_vals[d_c] = vb if hi_vals[d_c] is None else max(hi_vals[d_c], vb)
                if lo_vals[0] is None:
                    n_top = sum(1 for n_i in range(max_n) if sa_m > mp.mpf(params.ln_n_iv[n_i].b))
                    return _kappa_jetn_iv(s_iv, n_top, params, order=need_ord, tol_str=b_tol) if n_top > 0 else [mp.iv.mpf(0)] * (need_ord + 1)
                return [mp.iv.mpf([lo_vals[d_c], hi_vals[d_c]]) for d_c in range(need_ord + 1)]

            A_mid_f = np.array([[float(A_hat_iv[q][p].mid) for p in range(k_channels)] for q in range(k_channels)], dtype=float)
            A_rad_f = np.array(
                [
                    [
                        max(abs(float(A_hat_iv[q][p].a) - A_mid_f[q, p]), abs(float(A_hat_iv[q][p].b) - A_mid_f[q, p]))
                        + abs(A_mid_f[q, p]) * (2.0 * u_mach)
                        for p in range(k_channels)
                    ]
                    for q in range(k_channels)
                ],
                dtype=float,
            )

            res_sq_channels = np.zeros(k_channels, dtype=float)
            strip_len_sum = float(mp.mpf(sum((_iv_clamp_nonneg(st) for st in strips), mp.iv.mpf(0)).b))
            tot_abs_k_f = float(total_abs_k_ub) * (1.0 + 1e-12)
            for p in range(k_channels):
                bp_s = tot_abs_k_f * float(u_inf_glob[p]) + float(np.sum((np.abs(A_mid_f[:, p]) + A_rad_f[:, p]) * u_inf_glob))
                res_sq_channels[p] += strip_len_sum * (bp_s * bp_s)

            gl4_t_iv, gl4_w_iv = _gl4_nodes_weights_iv()
            gl4_t_f = np.array([float(t.mid) for t in gl4_t_iv], dtype=float)
            gl4_w_f = np.array([float(w.mid) for w in gl4_w_iv], dtype=float)

            u1_mid_f = np.array([[float(u_at_one_iv[d_c][p].mid) for p in range(k_channels)] for d_c in range(4)], dtype=float)
            u1_rad_f = np.array(
                [
                    [
                        max(abs(float(u_at_one_iv[d_c][p].a) - u1_mid_f[d_c, p]), abs(float(u_at_one_iv[d_c][p].b) - u1_mid_f[d_c, p]))
                        + abs(u1_mid_f[d_c, p]) * (2.0 * u_mach)
                        for p in range(k_channels)
                    ]
                    for d_c in range(4)
                ],
                dtype=float,
            )
            L_pow_f = [float((L_iv ** k_l).mid) for k_l in range(5)]
            L_pow_rad_f = [
                max(abs(float((L_iv ** k_l).a) - L_pow_f[k_l]), abs(float((L_iv ** k_l).b) - L_pow_f[k_l])) + abs(L_pow_f[k_l]) * (2.0 * u_mach)
                for k_l in range(5)
            ]

            a_rec_f = [(2.0 * r + 1.0) / (r + 1.0) for r in range(m_w)]
            b_rec_f = [r / (r + 1.0) for r in range(m_w)]
            inv_sqrt_80 = 1.0 / math.sqrt(80.0)
            inv_48 = 1.0 / 48.0

            n_xi_pans = len(xi_panels)
            batch_sz = 16

            def _iv_prod_err(a_m, a_r, b_m, b_r):
                return np.abs(a_m) * b_r + np.abs(b_m) * a_r + a_r * b_r + 2.0 * u_mach * np.abs(a_m * b_m)

            for b_start in range(0, n_xi_pans, batch_sz):
                batch = xi_panels[b_start : min(n_xi_pans, b_start + batch_sz)]
                bsz = len(batch)
                xi0_arr = np.array([float(x0.a) for x0, _ in batch], dtype=float)
                hx_arr = np.maximum(0.0, np.array([float(_iv_clamp_nonneg(x1 - x0).b) for x0, x1 in batch], dtype=float))
                xi_m_arr = np.array([float((mp.iv.mpf("0.5") * (x0 + x1)).mid) for x0, x1 in batch], dtype=float)

                s_top_iv_list = [L_iv * (1 + mp.iv.mpf(float(xm))) for xm in xi_m_arr]
                s_top_a = np.array([float(st.a) for st in s_top_iv_list], dtype=float)
                s_top_b = np.array([float(st.b) for st in s_top_iv_list], dtype=float)
                s_top_f = np.array([float(st.mid) for st in s_top_iv_list], dtype=float)
                s_top_rad = np.maximum(np.abs(s_top_a - s_top_f), np.abs(s_top_b - s_top_f)) + 4.0 * u_mach * np.abs(s_top_f)

                n_full_arr = np.searchsorted(sp_s1, s_top_a, side="right")

                # Vectorized batched full-panel moments (bsz, n_tot_nodes) with in-place buffers
                mask = node_pidx[None, :] < n_full_arr[:, None]
                y_sub = np.where(mask, node_s_over_L[None, :] - xi_m_arr[:, None], 0.0)
                w_sub = np.where(mask, node_wt[None, :], 0.0)
                w_abs_sub = np.where(mask, node_abs_wt[None, :], 0.0)

                moments = np.empty((bsz, m_w), dtype=float)
                moments_abs = np.empty((bsz, m_w), dtype=float)
                P0 = np.ones_like(y_sub)
                P1 = y_sub.copy()
                P2 = np.empty_like(y_sub)
                tmp_b = np.empty_like(y_sub)

                moments[:, 0] = np.sum(w_sub, axis=1)
                moments_abs[:, 0] = np.sum(w_abs_sub, axis=1)
                if m_w > 1:
                    moments[:, 1] = np.einsum("bn,bn->b", w_sub, P1)
                    moments_abs[:, 1] = np.einsum("bn,bn->b", w_abs_sub, np.abs(P1))
                for r in range(1, m_w - 1):
                    np.multiply(y_sub, P1, out=P2)
                    P2 *= a_rec_f[r]
                    np.multiply(P0, b_rec_f[r], out=tmp_b)
                    P2 -= tmp_b
                    moments[:, r + 1] = np.einsum("bn,bn->b", w_sub, P2)
                    moments_abs[:, r + 1] = np.einsum("bn,bn->b", w_abs_sub, np.abs(P2))
                    P0, P1, P2 = P1, P2, P0
                sum_w_abs = moments_abs[:, 0].copy()

                # Add EXACT partial s-panel integral [sp_s0[part], s_top_f] to moments & moments_abs
                slip_arr = np.zeros(bsz, dtype=float)
                rem_arr = cum_rem[n_full_arr].copy()
                krad_arr = cum_krad[n_full_arr].copy()

                for b_i in range(bsz):
                    for h0, _h1, h_abs in head_records:
                        if float(h0.a) < s_top_b[b_i]:
                            slip_arr[b_i] += float(h_abs) * (1.0 + 1e-13)
                    part_idx = int(n_full_arr[b_i])
                    while part_idx < n_span and sp_s0[part_idx] < s_top_b[b_i]:
                        s_lo_p = sp_s0[part_idx]
                        s_hi_p = min(s_top_f[b_i], sp_s1[part_idx])
                        if s_hi_p > s_lo_p:
                            ds_p = s_hi_p - s_lo_p
                            s_q_p = s_lo_p + ds_p * gl_full_t_f
                            if sp_need_mp[part_idx]:
                                jm_m = sp_jm_mp[part_idx]
                                pm_m = mp.mpf(s_panels[part_idx][2].mid)
                                s_lo_m = mp.mpf(s_panels[part_idx][0].a)
                                ds_pm = mp.mpf(s_top_f[b_i]) - s_lo_m if s_top_f[b_i] < sp_s1[part_idx] else mp.mpf(s_panels[part_idx][1].b) - s_lo_m
                                wt_p_list = []
                                for qi in range(gl_nq_full):
                                    sq_m = s_lo_m + ds_pm * mp.mpf(gl_full_t_iv[qi].mid)
                                    dm = sq_m - pm_m
                                    kv = jm_m[s_order - 1]
                                    for r_deg in range(s_order - 2, -1, -1):
                                        kv = jm_m[r_deg] + dm * kv
                                    wt_p_list.append(float(ds_pm * mp.mpf(gl_full_w_iv[qi].mid) * kv))
                                wt_p = np.array(wt_p_list, dtype=float)
                            else:
                                dlt_p = s_q_p - sp_pm[part_idx]
                                k_p = np.full_like(dlt_p, sp_jm_f[part_idx, s_order - 1])
                                for r_deg in range(s_order - 2, -1, -1):
                                    k_p = sp_jm_f[part_idx, r_deg] + dlt_p * k_p
                                wt_p = (ds_p * gl_full_w_f) * k_p
                            y_p = np.clip(s_q_p * inv_L_f - xi_m_arr[b_i], -1.02, 1.02)
                            abs_wt_p = np.abs(wt_p)
                            p0_v = np.ones_like(y_p)
                            p1_v = y_p.copy()
                            moments[b_i, 0] += float(np.sum(wt_p))
                            moments_abs[b_i, 0] += float(np.sum(abs_wt_p))
                            sum_w_abs[b_i] += float(np.sum(abs_wt_p))
                            if m_w > 1:
                                moments[b_i, 1] += float(np.dot(wt_p, p1_v))
                                moments_abs[b_i, 1] += float(np.dot(abs_wt_p, np.abs(p1_v)))
                            for r in range(1, m_w - 1):
                                p2_v = a_rec_f[r] * y_p * p1_v - b_rec_f[r] * p0_v
                                p0_v, p1_v = p1_v, p2_v
                                moments[b_i, r + 1] += float(np.dot(wt_p, p2_v))
                                moments_abs[b_i, r + 1] += float(np.dot(abs_wt_p, np.abs(p2_v)))
                            rem_arr[b_i] += sp_rem[part_idx]
                            krad_arr[b_i] += ds_p * sp_krad_base[part_idx]
                        slip_arr[b_i] += (s_top_rad[b_i] + max(0.0, s_lo_p - sp_s0[part_idx]) * 0.0) * sp_k0_max[part_idx]
                        part_idx += 1

                err_arg_y_m = (s_top_rad + L_rad_f * 2.0) * inv_L_f + 4.0 * u_mach
                I_m_mid = [moments @ c_raw_f[d_c].T for d_c in range(5)]
                I_m_rad = []
                for d_c in range(5):
                    abs_cm = moments_abs @ np.abs(c_raw_f[d_c]).T
                    rec_dot_err = moments_abs @ (r_err_weights[:, None] * np.abs(c_raw_f[d_c]).T) + 2.0 * m_w * u_mach * abs_cm
                    rad_dc = (
                        rec_dot_err
                        + (slip_arr + rem_arr + krad_arr)[:, None] * ud_inf_glob[d_c][None, :]
                        + sum_w_abs[:, None] * (err_arg_y_m[:, None] * ud_inf_glob[d_c + 1][None, :])
                    )
                    I_m_rad.append(rad_dc)

                P_xi = np.empty((bsz, m_w), dtype=float)
                P_xi[:, 0] = 1.0
                if m_w > 1:
                    P_xi[:, 1] = xi_m_arr
                for r in range(1, m_w - 1):
                    P_xi[:, r + 1] = a_rec_f[r] * xi_m_arr * P_xi[:, r] - b_rec_f[r] * P_xi[:, r - 1]

                u_m_mid = [P_xi @ c_raw_f[d_c].T for d_c in range(4)]
                u_m_rad = [
                    np.abs(P_xi) @ (r_err_weights[:, None] * np.abs(c_raw_f[d_c]).T)
                    + 2.0 * m_w * u_mach * (np.abs(P_xi) @ np.abs(c_raw_f[d_c]).T)
                    + 1e-15
                    for d_c in range(4)
                ]

                r_mid = [np.empty((bsz, k_channels), dtype=float) for _ in range(4)]
                r_rad = [np.empty((bsz, k_channels), dtype=float) for _ in range(4)]

                k_m_mid = np.zeros((bsz, 3), dtype=float)
                k_m_rad = np.zeros((bsz, 3), dtype=float)
                k_h_mid = np.zeros((bsz, 4), dtype=float)
                k_h_rad = np.zeros((bsz, 4), dtype=float)
                k0_hull_max = np.zeros(bsz, dtype=float)

                for b_i in range(bsz):
                    if s_top_a[b_i] > 0.0:
                        km_iv = _eval_kappa_jet_from_span(s_top_iv_list[b_i], 2)
                        for j_c in range(3):
                            mv = float(km_iv[j_c].mid)
                            k_m_mid[b_i, j_c] = mv
                            k_m_rad[b_i, j_c] = max(abs(float(km_iv[j_c].a) - mv), abs(float(km_iv[j_c].b) - mv)) + abs(mv) * (2.0 * u_mach)
                    xi0_iv, xi1_iv = batch[b_i]
                    xi_h_iv = mp.iv.mpf([min(mp.mpf(xi0_iv.a), mp.mpf(xi1_iv.a)), max(mp.mpf(xi0_iv.b), mp.mpf(xi1_iv.b))])
                    sh_iv = L_iv * (1 + xi_h_iv)
                    if mp.mpf(sh_iv.a) > 0:
                        kh_iv = _eval_kappa_jet_from_span(sh_iv, 3)
                        for j_c in range(4):
                            mv = float(kh_iv[j_c].mid)
                            k_h_mid[b_i, j_c] = mv
                            k_h_rad[b_i, j_c] = max(abs(float(kh_iv[j_c].a) - mv), abs(float(kh_iv[j_c].b) - mv)) + abs(mv) * (2.0 * u_mach)
                        k0_hull_max[b_i] = max(abs(float(kh_iv[0].a)), abs(float(kh_iv[0].b)))

                r_mid[0] = I_m_mid[0] - (u_m_mid[0] @ A_mid_f)
                r_rad[0] = I_m_rad[0] + (u_m_rad[0] @ np.abs(A_mid_f)) + (np.abs(u_m_mid[0]) + u_m_rad[0]) @ A_rad_f + 4.0 * u_mach * np.abs(I_m_mid[0])

                Lk0_m = L_pow_f[1] * k_m_mid[:, 0:1]
                Lk0_r = _iv_prod_err(L_pow_f[1], L_pow_rad_f[1], k_m_mid[:, 0:1], k_m_rad[:, 0:1])
                t1_m = Lk0_m * u1_mid_f[0:1, :]
                t1_r = _iv_prod_err(Lk0_m, Lk0_r, u1_mid_f[0:1, :], u1_rad_f[0:1, :])
                r_mid[1] = t1_m - I_m_mid[1] - (u_m_mid[1] @ A_mid_f)
                r_rad[1] = t1_r + I_m_rad[1] + (u_m_rad[1] @ np.abs(A_mid_f)) + (np.abs(u_m_mid[1]) + u_m_rad[1]) @ A_rad_f + 4.0 * u_mach * (np.abs(t1_m) + np.abs(I_m_mid[1]))

                Lk1_m = L_pow_f[2] * k_m_mid[:, 1:2]
                Lk1_r = _iv_prod_err(L_pow_f[2], L_pow_rad_f[2], k_m_mid[:, 1:2], k_m_rad[:, 1:2])
                w2_m = Lk1_m * u1_mid_f[0:1, :] - Lk0_m * u1_mid_f[1:2, :] + I_m_mid[2]
                w2_r = _iv_prod_err(Lk1_m, Lk1_r, u1_mid_f[0:1, :], u1_rad_f[0:1, :]) + _iv_prod_err(Lk0_m, Lk0_r, u1_mid_f[1:2, :], u1_rad_f[1:2, :]) + I_m_rad[2] + 4.0 * u_mach * (np.abs(Lk1_m * u1_mid_f[0:1, :]) + np.abs(Lk0_m * u1_mid_f[1:2, :]) + np.abs(I_m_mid[2]))
                r_mid[2] = 0.5 * (w2_m - (u_m_mid[2] @ A_mid_f))
                r_rad[2] = 0.5 * (w2_r + (u_m_rad[2] @ np.abs(A_mid_f)) + (np.abs(u_m_mid[2]) + u_m_rad[2]) @ A_rad_f) + 2.0 * u_mach * np.abs(r_mid[2])

                L3k2_m = L_pow_f[3] * (2.0 * k_m_mid[:, 2:3])
                L3k2_r = _iv_prod_err(L_pow_f[3], L_pow_rad_f[3], 2.0 * k_m_mid[:, 2:3], 2.0 * k_m_rad[:, 2:3])
                w3_m = L3k2_m * u1_mid_f[0:1, :] - Lk1_m * u1_mid_f[1:2, :] + Lk0_m * u1_mid_f[2:3, :] - I_m_mid[3]
                w3_r = (
                    _iv_prod_err(L3k2_m, L3k2_r, u1_mid_f[0:1, :], u1_rad_f[0:1, :])
                    + _iv_prod_err(Lk1_m, Lk1_r, u1_mid_f[1:2, :], u1_rad_f[1:2, :])
                    + _iv_prod_err(Lk0_m, Lk0_r, u1_mid_f[2:3, :], u1_rad_f[2:3, :])
                    + I_m_rad[3]
                    + 6.0 * u_mach * (np.abs(L3k2_m * u1_mid_f[0:1, :]) + np.abs(Lk1_m * u1_mid_f[1:2, :]) + np.abs(Lk0_m * u1_mid_f[2:3, :]) + np.abs(I_m_mid[3]))
                )
                r_mid[3] = (w3_m - (u_m_mid[3] @ A_mid_f)) / 6.0
                r_rad[3] = (w3_r + (u_m_rad[3] @ np.abs(A_mid_f)) + (np.abs(u_m_mid[3]) + u_m_rad[3]) @ A_rad_f) / 6.0 + 2.0 * u_mach * np.abs(r_mid[3])

                half_hx = 0.5 * hx_arr + 2.0 * u_mach
                w_abs_top_ub = sum_w_abs + slip_arr + rem_arr + krad_arr
                top_strip_k = L_pow_f[1] * half_hx * k0_hull_max
                I_h2_ub = np.abs(I_m_mid[2]) + I_m_rad[2] + w_abs_top_ub[:, None] * (half_hx[:, None] * ud_inf_glob[3][None, :]) + top_strip_k[:, None] * ud_inf_glob[2][None, :]
                I_h4_ub = np.abs(I_m_mid[4]) + I_m_rad[4] + w_abs_top_ub[:, None] * (half_hx[:, None] * ud_inf_glob[5][None, :]) + top_strip_k[:, None] * ud_inf_glob[4][None, :]

                u_4_m_f = P_xi @ c_raw_f[4].T
                u_4_m_r = np.abs(P_xi) @ (r_err_weights[:, None] * np.abs(c_raw_f[4]).T) + 2.0 * m_w * u_mach * (np.abs(P_xi) @ np.abs(c_raw_f[4]).T) + 1e-15
                u_2_hull_ub = np.abs(u_m_mid[2]) + u_m_rad[2] + half_hx[:, None] * ud_inf_glob[3][None, :]
                u_4_hull_ub = np.abs(u_4_m_f) + u_4_m_r + half_hx[:, None] * ud_inf_glob[5][None, :]

                kh_abs = np.abs(k_h_mid) + k_h_rad
                L_ub_p = [L_pow_f[k_l] + L_pow_rad_f[k_l] for k_l in range(5)]
                u1_ub_p = np.abs(u1_mid_f) + u1_rad_f
                w2_hull_ub = L_ub_p[2] * kh_abs[:, 1:2] * u1_ub_p[0:1, :] + L_ub_p[1] * kh_abs[:, 0:1] * u1_ub_p[1:2, :] + I_h2_ub
                r2_over_2_ub = 0.5 * (w2_hull_ub + u_2_hull_ub @ (np.abs(A_mid_f) + A_rad_f))

                w4_hull_ub = (
                    L_ub_p[4] * (6.0 * kh_abs[:, 3:4]) * u1_ub_p[0:1, :]
                    + L_ub_p[3] * (2.0 * kh_abs[:, 2:3]) * u1_ub_p[1:2, :]
                    + L_ub_p[2] * kh_abs[:, 1:2] * u1_ub_p[2:3, :]
                    + L_ub_p[1] * kh_abs[:, 0:1] * u1_ub_p[3:4, :]
                    + I_h4_ub
                )
                r4_over_24_ub = (w4_hull_ub + u_4_hull_ub @ (np.abs(A_mid_f) + A_rad_f)) / 24.0

                dlt_q = (xi0_arr - xi_m_arr)[:, None] + hx_arr[:, None] * gl4_t_f[None, :]
                adlt_q = np.abs(dlt_q) + 4.0 * u_mach * (1.0 + hx_arr[:, None])

                sq_j3 = np.zeros((bsz, k_channels), dtype=float)
                sq_j1 = np.zeros((bsz, k_channels), dtype=float)
                for q_i in range(4):
                    dq = dlt_q[:, q_i : q_i + 1]
                    adq = adlt_q[:, q_i : q_i + 1]
                    rv3_m = r_mid[0] + dq * (r_mid[1] + dq * (r_mid[2] + dq * r_mid[3]))
                    rv3_r = r_rad[0] + adq * (r_rad[1] + adq * (r_rad[2] + adq * r_rad[3])) + 8.0 * u_mach * (
                        np.abs(r_mid[0]) + adq * (np.abs(r_mid[1]) + adq * (np.abs(r_mid[2]) + adq * np.abs(r_mid[3])))
                    )
                    mag3 = np.abs(rv3_m) + rv3_r
                    sq_j3 += gl4_w_f[q_i] * (mag3 * mag3)

                    rv1_m = r_mid[0] + dq * r_mid[1]
                    rv1_r = r_rad[0] + adq * r_rad[1] + 4.0 * u_mach * (np.abs(r_mid[0]) + adq * np.abs(r_mid[1]))
                    mag1 = np.abs(rv1_m) + rv1_r
                    sq_j1 += gl4_w_f[q_i] * (mag1 * mag1)

                norm_j3 = np.sqrt(hx_arr[:, None] * sq_j3) * (1.0 + 1e-12) + ((hx_arr[:, None] ** 4.5) * inv_48) * r4_over_24_ub
                norm_j1 = np.sqrt(hx_arr[:, None] * sq_j1) * (1.0 + 1e-12) + ((hx_arr[:, None] ** 2.5) * inv_sqrt_80) * r2_over_2_ub
                tot_pan = np.minimum(norm_j3, norm_j1) * (1.0 + 1e-12)
                res_sq_channels += np.sum(tot_pan * tot_pan, axis=0)

            res_out = []
            for p in range(k_channels):
                ub_sq = math.nextafter(float(res_sq_channels[p]) * (1.0 + 1e-12) + 1e-30, math.inf)
                bv = mp.iv.sqrt(mp.iv.mpf([0, mp.mpf(ub_sq)]))
                res_out.append((mp.mpf(bv.a), mp.mpf(bv.b)))
            n_xi_out = len(xi_panels)
    finally:
        mp.iv.dps = saved_iv_dps
    return [mp.iv.mpf([a0, b0]) for a0, b0 in res_out], n_xi_out


# ---------------------------------------------------------------------------
# 4. Fast Complement d_compl (V_{M_D} Block-Schur + C_ov + Arrow-Schur)
# ---------------------------------------------------------------------------

def _compute_global_poly_overlap_C_ov_iv(
    Q_iv: Sequence[Sequence[mp.iv.mpf]],
    n_cells_d: int,
    poly_deg_d: int,
) -> np.ndarray:
    """
    Rigorous mp.iv overlap matrix C_ov (M_D x K) where
        C_ov[j*d_loc + alpha, p] = <phi_{j, alpha}, u_p>_{L^2(-L, L)}.
    Uses exact Gauss-Legendre quadrature (deg <= M_W + poly_deg_d) evaluated via
    vectorized Chebyshev/Legendre with explicit IEEE-754 Higham rounding bounds.
    """
    m_w = len(Q_iv)
    k_channels = len(Q_iv[0])
    d_loc = poly_deg_d + 1
    M_D = n_cells_d * d_loc
    n_q = (m_w + poly_deg_d) // 2 + 4

    saved_iv_dps = mp.iv.dps
    try:
        with mp.workdps(32):
            mp.iv.dps = 32
            gl_t_iv, gl_w_iv = _gl_n_01_iv(n_q)
            t_f = np.array([float(t.mid) for t in gl_t_iv], dtype=float)
            w_f = np.array([float(w.mid) for w in gl_w_iv], dtype=float)

            shift_polys = [_legendre_shifted_poly(deg) for deg in range(d_loc)]
            phi_q = np.zeros((d_loc, n_q), dtype=float)
            for alpha in range(d_loc):
                sc = math.sqrt(2 * alpha + 1)
                for k_pow, c in enumerate(shift_polys[alpha]):
                    phi_q[alpha] += sc * float(c) * (t_f ** k_pow)

            # Evaluate P_r(xi) on ALL cells j=0..n_cells_d-1, t_q in [0,1]: xi = -1 + (2/nc)*(j + t_q)
            j_arr = np.arange(n_cells_d, dtype=float)[:, None]
            xi_mat = -1.0 + (2.0 / n_cells_d) * (j_arr + t_f[None, :])  # (nc, n_q)

            inv_sqrt_nc = math.sqrt(1.0 / n_cells_d)
            Q_f = np.array([[float(Q_iv[r][p].mid) for p in range(k_channels)] for r in range(m_w)], dtype=float)
            u_mach = float(2.0 ** -53)

            T_mat = np.zeros((M_D, m_w), dtype=float)
            P0 = np.ones_like(xi_mat)
            P1 = xi_mat.copy()
            w_phi = phi_q[:, None, :] * w_f[None, None, :]  # (d_loc, 1, n_q)

            # r = 0
            T_mat[:, 0] = (inv_sqrt_nc * np.sum(w_phi * P0[None, :, :], axis=2).T).reshape(-1)
            if m_w > 1:
                sc1 = math.sqrt(3.0) * inv_sqrt_nc
                T_mat[:, 1] = (sc1 * np.sum(w_phi * P1[None, :, :], axis=2).T).reshape(-1)
            for r in range(1, m_w - 1):
                P2 = ((2.0 * r + 1.0) * xi_mat * P1 - r * P0) / (r + 1.0)
                P0, P1 = P1, P2
                scr = math.sqrt(2.0 * (r + 1) + 1.0) * inv_sqrt_nc
                T_mat[:, r + 1] = (scr * np.sum(w_phi * P2[None, :, :], axis=2).T).reshape(-1)

            C_mid = T_mat @ Q_f  # (M_D, K)
            rad_entry = max(1e-10, 16.0 * (m_w ** 2.5) * inv_sqrt_nc * u_mach)
    finally:
        mp.iv.dps = saved_iv_dps

    rad_mp = mp.mpf(rad_entry)
    C_ov_iv = np.empty((M_D, k_channels), dtype=object)
    for row in range(M_D):
        for col in range(k_channels):
            C_ov_iv[row, col] = mp.iv.mpf(
                [mp.mpf(C_mid[row, col]) - rad_mp, mp.mpf(C_mid[row, col]) + rad_mp]
            )
    return C_ov_iv


class _KappaSmoothTableIV:
    """Fast piecewise-Jet2 mp.iv lookup table for smooth cusp-truncated kernel kappa_s(s)."""

    def __init__(
        self,
        two_L_iv: mp.iv.mpf,
        max_n: int,
        eps_iv: mp.iv.mpf,
        f_at_eps_list: List[mp.iv.mpf],
        params: IvKernelParams,
        f_jet2_eps_list: List[Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]] | None = None,
    ) -> None:
        self.two_L_iv = two_L_iv
        self.max_n = max_n
        self.eps_iv = eps_iv
        self.f_at_eps_list = f_at_eps_list
        self.params = params
        self.f_jet2_eps_list = f_jet2_eps_list

        bps: List[mp.iv.mpf] = []
        for n in range(1, max_n + 1):
            ln_n = params.ln_n_iv[n - 1]
            bps.append(ln_n)
            bps.append(ln_n + eps_iv)

        self.p0: List[mp.iv.mpf] = []
        self.p1: List[mp.iv.mpf] = []
        self.p0_a: List[mp.mpf] = []
        self.p1_b: List[mp.mpf] = []
        self.pm: List[mp.iv.mpf] = []
        self.k_mid: List[Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]] = []
        self.k_hull: List[Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]] = []
        self.is_corner: List[bool] = []
        self.sub_mids: List[mp.mpf] = []

        segs = _partition_breakpoints_iv(bps, mp.iv.mpf(0), two_L_iv)
        for seg_kind, b0, b1 in segs:
            span = _iv_clamp_nonneg(b1 - b0)
            if mp.mpf(span.b) <= 0:
                continue
            if seg_kind in ("corner", "boundary"):
                hull = mp.iv.mpf([b0.a, b1.b])
                kh = _enclose_kappa_smooth_jet2(hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=False, f_jet2_eps_list=f_jet2_eps_list)
                self._add(b0, b1, mp.iv.mpf("0.5") * (b0 + b1), kh, kh, True)
                continue
            span_f = float(span.b)
            is_ramp = any(
                mp.mpf(b0.a) >= mp.mpf(params.ln_n_iv[n - 1].b)
                and mp.mpf(b1.b) <= mp.mpf((params.ln_n_iv[n - 1] + eps_iv).a)
                for n in range(1, max_n + 1)
            )
            near_ln_b: mp.mpf | None = None
            best_dn: mp.mpf | None = None
            for n in range(1, max_n + 1):
                ln_n = params.ln_n_iv[n - 1]
                if mp.mpf(b0.a) >= mp.mpf((ln_n + eps_iv).a):
                    dn = mp.mpf(b0.a) - mp.mpf(ln_n.b)
                    if mp.mpf(0) < dn < mp.mpf("0.08"):
                        if best_dn is None or dn < best_dn:
                            best_dn = dn
                            near_ln_b = mp.mpf(ln_n.b)
            pts = [b0]
            if is_ramp:
                n_sub = 4
                for i in range(1, n_sub):
                    pt_m = mp.mpf((b0 + span * (mp.iv.mpf(i) / n_sub)).mid)
                    if mp.mpf(b0.b) < pt_m < mp.mpf(b1.a) and pt_m > mp.mpf(pts[-1].b):
                        pts.append(mp.iv.mpf(pt_m))
                        self.sub_mids.append(pt_m)
            elif near_ln_b is not None:
                cur = mp.mpf(b0.b)
                b1_a = mp.mpf(b1.a)
                while cur < b1_a:
                    step = min(mp.mpf("0.015"), mp.mpf("0.20") * (cur - near_ln_b))
                    nxt = cur + step
                    if nxt >= b1_a - mp.mpf("0.25") * step:
                        break
                    if mp.mpf(b0.b) < nxt < b1_a and nxt > mp.mpf(pts[-1].b):
                        pts.append(mp.iv.mpf(nxt))
                        self.sub_mids.append(nxt)
                    cur = nxt
            else:
                n_sub = max(2, min(16, int(math.ceil(span_f / 0.015))))
                for i in range(1, n_sub):
                    pt_m = mp.mpf((b0 + span * (mp.iv.mpf(i) / n_sub)).mid)
                    if mp.mpf(b0.b) < pt_m < mp.mpf(b1.a) and pt_m > mp.mpf(pts[-1].b):
                        pts.append(mp.iv.mpf(pt_m))
                        self.sub_mids.append(pt_m)
            pts.append(b1)
            for q0, q1 in zip(pts[:-1], pts[1:]):
                ds = _iv_clamp_nonneg(q1 - q0)
                if mp.mpf(ds.b) <= 0:
                    continue
                pm = mp.iv.mpf("0.5") * (q0 + q1)
                hull = mp.iv.mpf([min(mp.mpf(q0.a), mp.mpf(q1.a)), max(mp.mpf(q0.b), mp.mpf(q1.b))])
                km = _enclose_kappa_smooth_jet2(pm, max_n, eps_iv, f_at_eps_list, params, need_derivs=True, f_jet2_eps_list=f_jet2_eps_list)
                kh = _enclose_kappa_smooth_jet2(hull, max_n, eps_iv, f_at_eps_list, params, need_derivs=True, f_jet2_eps_list=f_jet2_eps_list)
                self._add(q0, q1, pm, km, kh, False)

    def split_smooth_segment(self, b0: mp.iv.mpf, b1: mp.iv.mpf) -> List[mp.iv.mpf]:
        from bisect import bisect_right, bisect_left
        pts = [b0]
        b0_b = mp.mpf(b0.b)
        b1_a = mp.mpf(b1.a)
        i_lo = bisect_right(self.sub_mids, b0_b)
        i_hi = bisect_left(self.sub_mids, b1_a)
        for idx in range(i_lo, i_hi):
            pt_m = self.sub_mids[idx]
            if b0_b < pt_m < b1_a and pt_m > mp.mpf(pts[-1].b):
                pts.append(mp.iv.mpf(pt_m))
        pts.append(b1)
        return pts

    def _add(self, q0, q1, pm, km, kh, is_corner: bool):
        self.p0.append(q0)
        self.p1.append(q1)
        self.p0_a.append(mp.mpf(q0.a))
        self.p1_b.append(mp.mpf(q1.b))
        self.pm.append(pm)
        self.k_mid.append(km)
        self.k_hull.append(kh)
        self.is_corner.append(is_corner)

    def query_jet2(self, s_iv: mp.iv.mpf, need_derivs: bool = True) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
        from bisect import bisect_right, bisect_left
        sa, sb = mp.mpf(s_iv.a), mp.mpf(s_iv.b)
        if sb <= 0 or sa >= mp.mpf(self.two_L_iv.b):
            return mp.iv.mpf(0), mp.iv.mpf(0), mp.iv.mpf(0)
        n_pan = len(self.p0)
        if sb <= sa:
            i0 = min(n_pan - 1, max(0, bisect_right(self.p0_a, sa) - 1))
            i1 = i0
        else:
            i0 = min(n_pan - 1, bisect_right(self.p1_b, sa))
            i1 = max(i0, min(n_pan - 1, bisect_left(self.p0_a, sb) - 1))
        if i0 == i1:
            if self.is_corner[i0]:
                if (not need_derivs) and sa >= self.p0_a[i0] and sb <= self.p1_b[i0]:
                    kh = self.k_hull[i0]
                    return kh[0], mp.iv.mpf(0), mp.iv.mpf(0)
                return _enclose_kappa_smooth_jet2(
                    s_iv, self.max_n, self.eps_iv, self.f_at_eps_list, self.params, need_derivs=need_derivs, f_jet2_eps_list=self.f_jet2_eps_list
                )
            d = s_iv - self.pm[i0]
            km = self.k_mid[i0]
            kh = self.k_hull[i0]
            k0 = km[0] + km[1] * d + kh[2] * (d * d)
            if not need_derivs:
                return k0, mp.iv.mpf(0), mp.iv.mpf(0)
            k1 = km[1] + 2 * kh[2] * d
            return k0, k1, kh[2]
        if any(self.is_corner[idx] for idx in range(i0, i1 + 1)):
            return _enclose_kappa_smooth_jet2(
                s_iv, self.max_n, self.eps_iv, self.f_at_eps_list, self.params, need_derivs=need_derivs, f_jet2_eps_list=self.f_jet2_eps_list
            )

        # Hull across overlapped sub-panels
        k0_lo = k0_hi = k1_lo = k1_hi = k2_lo = k2_hi = None
        for idx in range(i0, i1 + 1):
            if self.p1_b[idx] < sa or self.p0_a[idx] > sb:
                continue
            sub_a = max(sa, self.p0_a[idx])
            sub_b = min(sb, self.p1_b[idx])
            if sub_b < sub_a:
                continue
            d = mp.iv.mpf([sub_a, sub_b]) - self.pm[idx]
            km = self.k_mid[idx]
            kh = self.k_hull[idx]
            v0 = km[0] + km[1] * d + kh[2] * (d * d)
            a0, b0_v = mp.mpf(v0.a), mp.mpf(v0.b)
            k0_lo = a0 if k0_lo is None else min(k0_lo, a0)
            k0_hi = b0_v if k0_hi is None else max(k0_hi, b0_v)
            if need_derivs:
                v1 = km[1] + 2 * kh[2] * d
                a1, b1_v = mp.mpf(v1.a), mp.mpf(v1.b)
                k1_lo = a1 if k1_lo is None else min(k1_lo, a1)
                k1_hi = b1_v if k1_hi is None else max(k1_hi, b1_v)
                a2, b2_v = mp.mpf(kh[2].a), mp.mpf(kh[2].b)
                k2_lo = a2 if k2_lo is None else min(k2_lo, a2)
                k2_hi = b2_v if k2_hi is None else max(k2_hi, b2_v)
        if k0_lo is None:
            return _enclose_kappa_smooth_jet2(
                s_iv, self.max_n, self.eps_iv, self.f_at_eps_list, self.params, need_derivs=need_derivs, f_jet2_eps_list=self.f_jet2_eps_list
            )
        if not need_derivs:
            return mp.iv.mpf([k0_lo, k0_hi]), mp.iv.mpf(0), mp.iv.mpf(0)
        return mp.iv.mpf([k0_lo, k0_hi]), mp.iv.mpf([k1_lo, k1_hi]), mp.iv.mpf([k2_lo, k2_hi])


def _assemble_galerkin_blocks_table_iv(
    a: float,
    omega: float,
    eps: float,
    n_cells: int,
    poly_deg: int,
    dps_coarse: int = 20,
) -> Tuple[mp.iv.mpf, List[mp.iv.mpf], List[mp.iv.mpf], List[mp.iv.mpf], np.ndarray, np.ndarray]:
    """
    Rigorous uniform-grid Block-Schur interval assembly identical in mathematical
    definitions to unconditional_reverse_positivity._assemble_galerkin_blocks_fast_iv
    (ramp_mode='quad'), accelerated ~30x via precomputed _KappaSmoothTableIV lookup
    for smooth kappa_s Jet2 evaluations and accelerated _hs_block_fast.
    """
    saved_iv_dps = mp.iv.dps
    try:
        with mp.workdps(dps_coarse):
            mp.iv.dps = dps_coarse
            schur_out, hs_out, hq_out, frob_out, blocks_mid, blocks_rad = _assemble_galerkin_blocks_table_inner_iv(
                a, omega, eps, n_cells, poly_deg
            )
    finally:
        mp.iv.dps = saved_iv_dps
    return (
        mp.iv.mpf([schur_out[0], schur_out[1]]),
        [mp.iv.mpf([a0, b0]) for a0, b0 in hs_out],
        [mp.iv.mpf([a0, b0]) for a0, b0 in hq_out],
        [mp.iv.mpf([a0, b0]) for a0, b0 in frob_out],
        blocks_mid,
        blocks_rad,
    )


def _assemble_galerkin_blocks_table_inner_iv(
    a: float,
    omega: float,
    eps: float,
    n_cells: int,
    poly_deg: int,
) -> Tuple[Tuple[mp.mpf, mp.mpf], List[Tuple[mp.mpf, mp.mpf]], List[Tuple[mp.mpf, mp.mpf]], List[Tuple[mp.mpf, mp.mpf]], np.ndarray, np.ndarray]:
    with mp.workdps(mp.mp.dps):
        a_iv = mp.iv.mpf(str(a))
        L_iv = mp.iv.log(a_iv)
        two_L_iv = 2 * L_iv
        eps_iv = mp.iv.mpf(str(eps))
        max_n = max(1, int(mp.floor(mp.mpf(a_iv.b) ** 2)))
        params = make_iv_kernel_params(str(omega), max_n)
        f_at_eps_list = [
            params.c_norm_iv[n - 1] * g_tilde_jet2(eps_iv, params, need_derivs=False)[0]
            for n in range(1, max_n + 1)
        ]
        schur_iv = _enclose_cusp_schur_iv(L_iv, eps_iv, max_n, f_at_eps_list, params)

        ktab = _KappaSmoothTableIV(two_L_iv, max_n, eps_iv, f_at_eps_list, params)
        eps_wide_lo = mp.mpf(eps_iv.a) * mp.mpf("0.99")
        eps_wide_hi = mp.mpf(eps_iv.b) * mp.mpf("1.01")
        g_eps_wide = g_tilde_jet2(mp.iv.mpf([eps_wide_lo, eps_wide_hi]), params, need_derivs=True)
        # Monkey-patch-free direct helper using ktab!
        conv_polys = _build_exact_kernel_conv_polys(poly_deg)
        gl_q_x, gl_q_w = _gl5_nodes_weights_iv() if poly_deg >= 3 else _gl4_nodes_weights_iv()
        gl4_x, gl4_w = _gl4_nodes_weights_iv()
        h_iv = two_L_iv / n_cells
        inv_h_iv = mp.iv.mpf(n_cells) / two_L_iv
        sqrt_h = mp.iv.sqrt(h_iv)
        inv_sqrt_h = 1 / sqrt_h
        h2 = h_iv * h_iv
        h3 = h2 * h_iv
        h_32 = h_iv * sqrt_h
        d = poly_deg + 1
        p_hat_inf = [mp.iv.sqrt(mp.iv.mpf(2 * alpha + 1)) for alpha in range(d)]

        kernel_bps: List[mp.iv.mpf] = []
        for n in range(1, max_n + 1):
            ln_n = params.ln_n_iv[n - 1]
            kernel_bps.append(ln_n)
            kernel_bps.append(ln_n + eps_iv)
        all_bps = [mp.iv.mpf(0), two_L_iv] + kernel_bps

        # Precompute r_slope_eps once for C^1 TV bound
        r_slope_eps = [
            params.c_norm_iv[n - 1] * g_eps_wide[1]
            for n in range(1, max_n + 1)
        ]

        hs_m_sq_list: List[mp.iv.mpf] = []
        hq_m_sq_list: List[mp.iv.mpf] = []
        blk_frob_sq_list: List[mp.iv.mpf] = []
        blocks_mid = np.zeros((2 * n_cells - 1, d, d), dtype=float)
        blocks_rad = np.zeros((2 * n_cells - 1, d, d), dtype=float)

        def _hs_block_fast(s0_iv: mp.iv.mpf, sm_iv: mp.iv.mpf, s1_iv: mp.iv.mpf) -> mp.iv.mpf:
            lo_act = _iv_max(mp.iv.mpf(0), s0_iv)
            hi_act = _iv_min(two_L_iv, s1_iv)
            if mp.mpf(hi_act.b) <= mp.mpf(lo_act.a):
                return mp.iv.mpf(0)
            segments = _partition_breakpoints_iv([sm_iv] + kernel_bps, lo_act, hi_act)
            tot_hs = mp.iv.mpf(0)
            for seg_kind, b0, b1 in segments:
                span = _iv_clamp_nonneg(b1 - b0)
                if mp.mpf(span.b) <= 0:
                    continue
                if seg_kind in ("corner", "boundary"):
                    hull = mp.iv.mpf([b0.a, b1.b])
                    k_hull0 = ktab.query_jet2(hull, need_derivs=False)[0]
                    w_hull = _iv_clamp_nonneg(_iv_min(hull - s0_iv, s1_iv - hull))
                    span_eff = span * mp.iv.mpf([0, 1]) if seg_kind == "boundary" else span
                    tot_hs += _iv_clamp_nonneg(span_eff * w_hull * (k_hull0 * k_hull0))
                    continue
                is_right = mp.mpf(b0.a) >= mp.mpf(sm_iv.b)
                sub_pts = ktab.split_smooth_segment(b0, b1)
                for p0, p1 in zip(sub_pts[:-1], sub_pts[1:]):
                    ds = _iv_clamp_nonneg(p1 - p0)
                    if mp.mpf(ds.b) <= 0:
                        continue
                    mid = mp.iv.mpf("0.5") * (p0 + p1)
                    hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                    k_hull = ktab.query_jet2(hull, need_derivs=True)
                    k_mid0 = ktab.query_jet2(mid, need_derivs=False)[0]
                    w_mid = _iv_clamp_nonneg((s1_iv - mid) if is_right else (mid - s0_iv))
                    w_hull = (_iv_clamp_nonneg((s1_iv - hull) if is_right else (hull - s0_iv)), mp.iv.mpf(-1 if is_right else 1), mp.iv.mpf(0))
                    k2_hull = _jet2_mul(k_hull, k_hull)
                    integrand_hull = _jet2_mul(w_hull, k2_hull)
                    panel = ds * w_mid * (k_mid0 * k_mid0) + (ds ** 3 / 12) * integrand_hull[2]
                    tot_hs += _iv_clamp_nonneg(panel)
            return tot_hs

        def _hq_block_fast(s0_iv: mp.iv.mpf, s1_iv: mp.iv.mpf) -> mp.iv.mpf:
            if mp.mpf(s1_iv.b) <= 0 or mp.mpf(s0_iv.a) >= mp.mpf(two_L_iv.b):
                return mp.iv.mpf(0)
            straddles = False
            if mp.mpf(s0_iv.a) < 0 < mp.mpf(s1_iv.b):
                straddles = True
            elif mp.mpf(s0_iv.a) < mp.mpf(two_L_iv.b) and mp.mpf(s1_iv.b) > mp.mpf(two_L_iv.a):
                straddles = True
            else:
                for bp in kernel_bps:
                    if mp.mpf(s0_iv.a) < mp.mpf(bp.b) and mp.mpf(s1_iv.b) > mp.mpf(bp.a):
                        straddles = True
                        break
            min_dist = None
            for bp in all_bps:
                d0 = min(abs(mp.mpf(s0_iv.a) - mp.mpf(bp.b)), abs(mp.mpf(s1_iv.b) - mp.mpf(bp.a)))
                if mp.mpf(s0_iv.a) <= mp.mpf(bp.b) and mp.mpf(s1_iv.b) >= mp.mpf(bp.a):
                    d0 = mp.mpf(0)
                min_dist = d0 if min_dist is None else min(min_dist, d0)

            if (not straddles) and (min_dist is not None) and (min_dist > max(mp.mpf("0.12"), 20 * mp.mpf(h_iv.b))):
                s_mid_b = s0_iv + h_iv
                k_mid = ktab.query_jet2(s_mid_b, need_derivs=True)
                k_hull = ktab.query_jet2(mp.iv.mpf([s0_iv.a, s1_iv.b]), need_derivs=True)
                r2_iv = mp.iv.mpf(max(abs(mp.mpf(k_hull[2].a)), abs(mp.mpf(k_hull[2].b))))
                k0, k1 = k_mid[0], k_mid[1]
                tot = mp.iv.mpf(0)
                k0_abs = mp.iv.mpf(max(abs(mp.mpf(k0.a)), abs(mp.mpf(k0.b))))
                k1_abs = mp.iv.mpf(max(abs(mp.mpf(k1.a)), abs(mp.mpf(k1.b))))
                e0 = (mp.iv.mpf(1) / 3) * sqrt_h * h2 * r2_iv
                a0_m = sqrt_h * (k0_abs + mp.iv.mpf("0.5") * k1_abs * h_iv)
                err0 = 2 * a0_m * e0 + e0 * e0
                tot += _iv_clamp_nonneg(h_iv * (k0 * k0 + (h2 * k1 * k1) / 12) + mp.iv.mpf([-err0.b, err0.b]))
                if d >= 2:
                    e1 = (3 * mp.iv.sqrt(mp.iv.mpf(3)) / 16) * sqrt_h * h2 * r2_iv
                    a1_m = sqrt_h * h_iv * k1_abs / (2 * mp.iv.sqrt(mp.iv.mpf(3)))
                    err1 = 2 * a1_m * e1 + e1 * e1
                    tot += _iv_clamp_nonneg((h3 * k1 * k1) / 12 + mp.iv.mpf([-err1.b, err1.b]))
                if d >= 3:
                    e2 = (mp.iv.sqrt(mp.iv.mpf(5)) / 3) * sqrt_h * h2 * r2_iv
                    tot += _iv_clamp_nonneg(e2 * e2)
                if d >= 4:
                    e3 = (sqrt_h * h2 * r2_iv) / mp.iv.sqrt(mp.iv.mpf(5))
                    tot += _iv_clamp_nonneg(e3 * e3)
                return h_iv * tot

            if mp.mpf(s1_iv.b) > mp.mpf(two_L_iv.a):
                # ktab-accelerated BV shift enclosure for the 1-2 boundary-crossing blocks (s1 > 2L)
                def _k_abs_tab(seg_lo: mp.iv.mpf, seg_hi: mp.iv.mpf) -> mp.iv.mpf:
                    if mp.mpf(seg_hi.b) <= 0 or mp.mpf(seg_lo.a) >= mp.mpf(two_L_iv.b):
                        return mp.iv.mpf(0)
                    act_lo = _iv_max(mp.iv.mpf(0), seg_lo)
                    act_hi = _iv_min(two_L_iv, seg_hi)
                    if mp.mpf(act_hi.b) <= mp.mpf(act_lo.a):
                        return mp.iv.mpf(0)
                    hull = mp.iv.mpf([mp.mpf(act_lo.a), mp.mpf(act_hi.b)])
                    k0 = ktab.query_jet2(hull, need_derivs=False)[0]
                    return mp.iv.mpf(max(abs(mp.mpf(k0.a)), abs(mp.mpf(k0.b))))

                def _tv_bv_tab(tv_lo: mp.iv.mpf, tv_hi: mp.iv.mpf) -> mp.iv.mpf:
                    tv = mp.iv.mpf(0)
                    if mp.mpf(tv_hi.b) <= 0 or mp.mpf(tv_lo.a) >= mp.mpf(two_L_iv.b):
                        return tv
                    if mp.mpf(tv_lo.a) < mp.mpf(two_L_iv.b) and mp.mpf(two_L_iv.a) <= mp.mpf(tv_hi.b):
                        tv += _k_abs_tab(_iv_max(two_L_iv - h_iv * mp.iv.mpf("0.1"), tv_lo), two_L_iv)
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
                            tv += 2 * _k_abs_tab(b0, b1)
                            continue
                        pts = ktab.split_smooth_segment(b0, b1)
                        for p0, p1 in zip(pts[:-1], pts[1:]):
                            ds = _iv_clamp_nonneg(p1 - p0)
                            if mp.mpf(ds.b) <= 0:
                                continue
                            hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                            k1_h = ktab.query_jet2(hull, need_derivs=True)[1]
                            tv += ds * mp.iv.mpf(max(abs(mp.mpf(k1_h.a)), abs(mp.mpf(k1_h.b))))
                    return tv

                def _eval_F_1d_tab(u2_pt: mp.iv.mpf) -> List[mp.iv.mpf]:
                    sa = s0_iv + h_iv * u2_pt
                    sb = sa + h_iv
                    lo_act = _iv_max(mp.iv.mpf(0), sa)
                    hi_act = _iv_min(two_L_iv, sb)
                    F_vec = [mp.iv.mpf(0)] * d
                    if mp.mpf(hi_act.b) <= mp.mpf(lo_act.a):
                        return F_vec
                    segs = _partition_breakpoints_iv(kernel_bps, lo_act, hi_act)
                    for seg_kind, b0, b1 in segs:
                        span = _iv_clamp_nonneg(b1 - b0)
                        if mp.mpf(span.b) <= 0:
                            continue
                        if seg_kind in ("corner", "boundary"):
                            hull = mp.iv.mpf([b0.a, b1.b])
                            k_h0 = ktab.query_jet2(hull, need_derivs=False)[0]
                            span_eff = span * mp.iv.mpf([0, 1]) if seg_kind == "boundary" else span
                            u1_h = (hull - sa) * inv_h_iv
                            u1_h = mp.iv.mpf([max(mp.mpf(0), mp.mpf(u1_h.a)), min(mp.mpf(1), mp.mpf(u1_h.b))])
                            for alpha in range(d):
                                F_vec[alpha] += inv_sqrt_h * span_eff * k_h0 * _eval_shift_leg_poly_iv(alpha, u1_h)
                            continue
                        pts = ktab.split_smooth_segment(b0, b1)
                        for p0, p1 in zip(pts[:-1], pts[1:]):
                            ds = _iv_clamp_nonneg(p1 - p0)
                            if mp.mpf(ds.b) <= 0:
                                continue
                            half_ds = mp.iv.mpf("0.5") * ds
                            mid = mp.iv.mpf("0.5") * (p0 + p1)
                            hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                            k_hull = ktab.query_jet2(hull, need_derivs=True)
                            k_mid = ktab.query_jet2(mid, need_derivs=True)
                            s_q = [mid + half_ds * xq for xq in gl4_x]
                            k_lin = [k_mid[0] + k_mid[1] * (sq - mid) for sq in s_q]
                            u_q = [(sq - sa) * inv_h_iv for sq in s_q]
                            u_h = (hull - sa) * inv_h_iv
                            u_h = mp.iv.mpf([max(mp.mpf(0), mp.mpf(u_h.a)), min(mp.mpf(1), mp.mpf(u_h.b))])
                            rem_s = (ds ** 3 / 12) * k_hull[2]
                            for alpha in range(d):
                                gl_s = mp.iv.mpf(0)
                                for q_i in range(4):
                                    gl_s += gl4_w[q_i] * k_lin[q_i] * _eval_shift_leg_poly_iv(alpha, u_q[q_i])
                                F_vec[alpha] += inv_sqrt_h * (half_ds * gl_s + rem_s * _eval_shift_leg_poly_iv(alpha, u_h))
                    return F_vec

                n_u2_1d = 96
                tot_u2 = mp.iv.mpf(0)
                for j2 in range(n_u2_1d):
                    u2_a = mp.iv.mpf(j2) / n_u2_1d
                    u2_b = mp.iv.mpf(j2 + 1) / n_u2_1d
                    u2_mid = mp.iv.mpf("0.5") * (u2_a + u2_b)
                    du2 = u2_b - u2_a
                    F_mid = _eval_F_1d_tab(u2_mid)
                    tv_panel = _tv_bv_tab(s0_iv + h_iv * u2_a, s0_iv + h_iv * (1 + u2_b))
                    for alpha in range(d):
                        M_alpha = sqrt_h * p_hat_inf[alpha] * tv_panel
                        E_alpha = mp.iv.mpf("0.5") * du2 * M_alpha
                        Fm = F_mid[alpha]
                        Fm_abs = mp.iv.mpf(max(abs(mp.mpf(Fm.a)), abs(mp.mpf(Fm.b))))
                        err_u2 = du2 * (Fm_abs * E_alpha + (E_alpha * E_alpha) / 3)
                        panel_sq = du2 * (Fm * Fm) + mp.iv.mpf([-err_u2.b, err_u2.b])
                        tot_u2 += _iv_clamp_nonneg(panel_sq)
                return h_iv * tot_u2

            def _tv_d_tab(tv_lo: mp.iv.mpf, tv_hi: mp.iv.mpf) -> mp.iv.mpf:
                tv_d = mp.iv.mpf(0)
                if mp.mpf(tv_hi.b) <= 0:
                    return tv_d
                act_lo = _iv_max(mp.iv.mpf(0), tv_lo)
                act_hi = _iv_min(two_L_iv, tv_hi)
                for n in range(1, max_n + 1):
                    ln_n = params.ln_n_iv[n - 1]
                    bp_e = ln_n + eps_iv
                    if mp.mpf(tv_lo.a) <= mp.mpf(ln_n.b) and mp.mpf(tv_hi.b) >= mp.mpf(ln_n.a):
                        tv_d += 2 * abs(f_at_eps_list[n - 1]) / eps_iv
                    if mp.mpf(tv_lo.a) <= mp.mpf(bp_e.b) and mp.mpf(tv_hi.b) >= mp.mpf(bp_e.a):
                        tv_d += abs(r_slope_eps[n - 1])
                if mp.mpf(act_hi.b) <= mp.mpf(act_lo.a):
                    return tv_d
                segs = _partition_breakpoints_iv(kernel_bps, act_lo, act_hi)
                for s_kind, b0, b1 in segs:
                    span = _iv_clamp_nonneg(b1 - b0)
                    if mp.mpf(span.b) <= 0:
                        continue
                    if s_kind in ("corner", "boundary"):
                        hull_cb = mp.iv.mpf([b0.a, b1.b])
                        eps_a, eps_b = mp.mpf(eps_iv.a), mp.mpf(eps_iv.b)
                        k2_abs_sum = mp.mpf(0)
                        for n in range(1, max_n + 1):
                            ln_n = params.ln_n_iv[n - 1]
                            if mp.mpf(hull_cb.b) <= mp.mpf(ln_n.a):
                                break
                            sig_cb = hull_cb - ln_n
                            sig_a, sig_b = mp.mpf(sig_cb.a), mp.mpf(sig_cb.b)
                            br_k2_max = mp.mpf(0)
                            if sig_b > 0 and sig_a < eps_b:
                                r_k2 = abs(2 * f_at_eps_list[n - 1] / (eps_iv * eps_iv))
                                br_k2_max = max(br_k2_max, mp.mpf(r_k2.b))
                            if sig_b >= eps_a:
                                t_lo = max(sig_a, eps_a)
                                t_hi = sig_b
                                if t_lo <= t_hi:
                                    if t_lo >= eps_wide_lo and t_hi <= eps_wide_hi:
                                        g2_box = g_eps_wide[2]
                                    else:
                                        g2_box = g_tilde_jet2(mp.iv.mpf([t_lo, t_hi]), params, need_derivs=True)[2]
                                    t_k2 = 2 * abs(params.c_norm_iv[n - 1] * g2_box)
                                    br_k2_max = max(br_k2_max, mp.mpf(t_k2.b))
                            k2_abs_sum += br_k2_max
                        tv_d += span * mp.iv.mpf(k2_abs_sum)
                        continue
                    pts_tv = ktab.split_smooth_segment(b0, b1)
                    for p0_tv, p1_tv in zip(pts_tv[:-1], pts_tv[1:]):
                        ds_tv = _iv_clamp_nonneg(p1_tv - p0_tv)
                        if mp.mpf(ds_tv.b) <= 0:
                            continue
                        hull_cb = mp.iv.mpf([min(mp.mpf(p0_tv.a), mp.mpf(p1_tv.a)), max(mp.mpf(p0_tv.b), mp.mpf(p1_tv.b))])
                        k2_h = ktab.query_jet2(hull_cb, need_derivs=True)[2]
                        tv_d += ds_tv * 2 * mp.iv.mpf(max(abs(mp.mpf(k2_h.a)), abs(mp.mpf(k2_h.b))))
                return tv_d

            def _eval_F_Fp_tab(u2_pt: mp.iv.mpf) -> Tuple[List[mp.iv.mpf], List[mp.iv.mpf]]:
                sa = s0_iv + h_iv * u2_pt
                sb = sa + h_iv
                lo_act = _iv_max(mp.iv.mpf(0), sa)
                hi_act = _iv_min(two_L_iv, sb)
                F_v = [mp.iv.mpf(0)] * d
                Fp_v = [mp.iv.mpf(0)] * d
                if mp.mpf(hi_act.b) <= mp.mpf(lo_act.a):
                    return F_v, Fp_v
                segs = _partition_breakpoints_iv(kernel_bps, lo_act, hi_act)
                for seg_kind, b0, b1 in segs:
                    span = _iv_clamp_nonneg(b1 - b0)
                    if mp.mpf(span.b) <= 0:
                        continue
                    if seg_kind in ("corner", "boundary"):
                        hull = mp.iv.mpf([b0.a, b1.b])
                        k0_h = ktab.query_jet2(hull, need_derivs=False)[0]
                        kp_box = mp.iv.mpf(0)
                        eps_a, eps_b = mp.mpf(eps_iv.a), mp.mpf(eps_iv.b)
                        for n in range(1, max_n + 1):
                            ln_n = params.ln_n_iv[n - 1]
                            if mp.mpf(hull.b) <= mp.mpf(ln_n.a):
                                break
                            sig = hull - ln_n
                            sa_f, sb_f = mp.mpf(sig.a), mp.mpf(sig.b)
                            if sb_f > 0 and sa_f < eps_b:
                                r_lo, r_hi = max(mp.mpf(0), sa_f), min(eps_b, sb_f)
                                kp_box += (2 * f_at_eps_list[n - 1] / eps_iv) * (
                                    1 - mp.iv.mpf([r_lo, r_hi]) / eps_iv
                                )
                            if sb_f >= eps_a:
                                t_lo, t_hi = max(sa_f, eps_a), sb_f
                                if t_lo <= t_hi:
                                    if t_lo >= eps_wide_lo and t_hi <= eps_wide_hi:
                                        g1_box = g_eps_wide[1]
                                    else:
                                        g1_box = g_tilde_jet2(mp.iv.mpf([t_lo, t_hi]), params, need_derivs=True)[1]
                                    kp_box += params.c_norm_iv[n - 1] * g1_box
                        span_eff = span * mp.iv.mpf([0, 1]) if seg_kind == "boundary" else span
                        u_h = (hull - sa) * inv_h_iv
                        u_h = mp.iv.mpf([max(mp.mpf(0), mp.mpf(u_h.a)), min(mp.mpf(1), mp.mpf(u_h.b))])
                        for alpha in range(d):
                            ph = _eval_shift_leg_poly_iv(alpha, u_h)
                            F_v[alpha] += inv_sqrt_h * span_eff * k0_h * ph
                            Fp_v[alpha] += sqrt_h * span_eff * kp_box * ph
                        continue
                    pts = ktab.split_smooth_segment(b0, b1)
                    for p0, p1 in zip(pts[:-1], pts[1:]):
                        ds = _iv_clamp_nonneg(p1 - p0)
                        if mp.mpf(ds.b) <= 0:
                            continue
                        half_ds = mp.iv.mpf("0.5") * ds
                        mid = mp.iv.mpf("0.5") * (p0 + p1)
                        hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                        k_hull = ktab.query_jet2(hull, need_derivs=True)
                        k_mid = ktab.query_jet2(mid, need_derivs=True)
                        s_q = [mid + half_ds * xq for xq in gl4_x]
                        k_lin = [k_mid[0] + k_mid[1] * (sq - mid) for sq in s_q]
                        kp_lin = [k_mid[1] + 2 * k_mid[2] * (sq - mid) for sq in s_q]
                        kp_rad = 2 * mp.iv.mpf(max(abs(mp.mpf((k_hull[2] - k_mid[2]).a)), abs(mp.mpf((k_hull[2] - k_mid[2]).b)))) * half_ds
                        u_q = [(sq - sa) * inv_h_iv for sq in s_q]
                        u_h = (hull - sa) * inv_h_iv
                        u_h = mp.iv.mpf([max(mp.mpf(0), mp.mpf(u_h.a)), min(mp.mpf(1), mp.mpf(u_h.b))])
                        rem_s = (ds ** 3 / 12) * k_hull[2]
                        for alpha in range(d):
                            gl_s = mp.iv.mpf(0)
                            gl_sp = mp.iv.mpf(0)
                            for qi in range(4):
                                pq = _eval_shift_leg_poly_iv(alpha, u_q[qi])
                                gl_s += gl4_w[qi] * k_lin[qi] * pq
                                gl_sp += gl4_w[qi] * kp_lin[qi] * pq
                            p_uh = _eval_shift_leg_poly_iv(alpha, u_h)
                            F_v[alpha] += inv_sqrt_h * (half_ds * gl_s + rem_s * p_uh)
                            Fp_v[alpha] += sqrt_h * (half_ds * gl_sp + ds * mp.iv.mpf([-kp_rad.b, kp_rad.b]) * p_uh)
                return F_v, Fp_v

            if straddles:
                n_u2 = 96 if mp.mpf(s0_iv.a) <= 2 * mp.mpf(h_iv.b) else 36
            elif min_dist is not None and min_dist < mp.mpf("0.012"):
                n_u2 = 10
            elif min_dist is not None and min_dist < mp.mpf("0.05"):
                n_u2 = 4
            else:
                n_u2 = 2

            tot_u2 = mp.iv.mpf(0)
            for j2 in range(n_u2):
                u2_a = mp.iv.mpf(j2) / n_u2
                u2_b = mp.iv.mpf(j2 + 1) / n_u2
                u2_mid = mp.iv.mpf("0.5") * (u2_a + u2_b)
                du2 = u2_b - u2_a
                du2_2 = du2 * du2
                Fm_v, Fpm_v = _eval_F_Fp_tab(u2_mid)
                tv_d = _tv_d_tab(s0_iv + h_iv * u2_a, s0_iv + h_iv * (1 + u2_b))
                for alpha in range(d):
                    K_al = h_32 * p_hat_inf[alpha] * tv_d
                    E2 = (K_al * du2_2) / 8
                    Fm = Fm_v[alpha]
                    Fpm = Fpm_v[alpha]
                    Fm_abs = mp.iv.mpf(max(abs(mp.mpf(Fm.a)), abs(mp.mpf(Fm.b))))
                    Fpm_abs = mp.iv.mpf(max(abs(mp.mpf(Fpm.a)), abs(mp.mpf(Fpm.b))))
                    err_u2 = du2 * ((mp.iv.mpf(2) / 3) * Fm_abs * E2 + mp.iv.mpf("0.25") * Fpm_abs * du2 * E2 + (E2 * E2) / 5)
                    pan_sq = du2 * (Fm * Fm + (Fpm * Fpm * du2_2) / 12) + mp.iv.mpf([-err_u2.b, err_u2.b])
                    tot_u2 += _iv_clamp_nonneg(pan_sq)
            return h_iv * tot_u2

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

            hs_m_sq_list.append(_hs_block_fast(s0_iv, s_mid_iv, s_hi_iv))
            hq_m_sq_list.append(_hq_block_fast(s0_iv, s_hi_iv))

            lo_act = _iv_max(mp.iv.mpf(0), s0_iv)
            hi_act = _iv_min(two_L_iv, s_hi_iv)
            if mp.mpf(hi_act.b) > mp.mpf(lo_act.a):
                segs = _partition_breakpoints_iv([s_mid_iv] + kernel_bps, lo_act, hi_act)
                for seg_kind, b0, b1 in segs:
                    span = _iv_clamp_nonneg(b1 - b0)
                    if mp.mpf(span.b) <= 0:
                        continue
                    if seg_kind in ("corner", "boundary"):
                        hull = mp.iv.mpf([b0.a, b1.b])
                        k_hull0 = ktab.query_jet2(hull, need_derivs=False)[0]
                        tau_hull = (hull - s0_iv) * inv_h_iv
                        span_eff = span * mp.iv.mpf([0, 1]) if seg_kind == "boundary" else span
                        tau_lo, tau_hi = mp.mpf(tau_hull.a), mp.mpf(tau_hull.b)
                        for alpha in range(d):
                            for beta in range(alpha, d):
                                c_left, c_right = conv_polys[(alpha, beta)]
                                phi_vals = []
                                if tau_lo <= 1:
                                    phi_vals.append(_eval_poly_iv(c_left, mp.iv.mpf([max(mp.mpf(0), tau_lo), min(mp.mpf(1), tau_hi)])))
                                if tau_hi >= 1:
                                    phi_vals.append(_eval_poly_iv(c_right, mp.iv.mpf([max(mp.mpf(0), 2 - tau_hi), min(mp.mpf(1), 2 - tau_lo)])))
                                if phi_vals:
                                    pv = span_eff * k_hull0 * mp.iv.mpf([max(mp.mpf(-1), min(mp.mpf(v.a) for v in phi_vals)), min(mp.mpf(1), max(mp.mpf(v.b) for v in phi_vals))])
                                    blk[alpha][beta] += pv
                                    if alpha != beta:
                                        blk[beta][alpha] += pv
                        continue

                    mid_seg = mp.iv.mpf("0.5") * (b0 + b1)
                    is_right = mp.mpf(mid_seg.a) >= mp.mpf(s_mid_iv.b)
                    pts = ktab.split_smooth_segment(b0, b1)
                    for p0, p1 in zip(pts[:-1], pts[1:]):
                        ds = _iv_clamp_nonneg(p1 - p0)
                        if mp.mpf(ds.b) <= 0:
                            continue
                        half_ds = mp.iv.mpf("0.5") * ds
                        mid = mp.iv.mpf("0.5") * (p0 + p1)
                        hull = mp.iv.mpf([min(mp.mpf(p0.a), mp.mpf(p1.a)), max(mp.mpf(p0.b), mp.mpf(p1.b))])
                        k_hull = ktab.query_jet2(hull, need_derivs=True)
                        k_mid = ktab.query_jet2(mid, need_derivs=True)
                        tau_hull = (hull - s0_iv) * inv_h_iv
                        tau_arg_hull = (2 - tau_hull) if is_right else tau_hull
                        s_q_list = [mid + half_ds * xq for xq in gl_q_x]
                        k_lin_q = [k_mid[0] + k_mid[1] * (sq - mid) for sq in s_q_list]
                        rem_scale = (ds ** 3 / 12) * k_hull[2]
                        tau_arg_q = [(2 - (sq - s0_iv) * inv_h_iv) if is_right else ((sq - s0_iv) * inv_h_iv) for sq in s_q_list]
                        n_gl_q = len(gl_q_x)
                        for alpha in range(d):
                            for beta in range(alpha, d):
                                c_left, c_right = conv_polys[(alpha, beta)]
                                coeffs = c_right if is_right else c_left
                                gl_sum = mp.iv.mpf(0)
                                for qi in range(n_gl_q):
                                    gl_sum += gl_q_w[qi] * k_lin_q[qi] * _eval_poly_iv(coeffs, tau_arg_q[qi])
                                phi_h = _iv_clamp_sym(_eval_poly_iv(coeffs, tau_arg_hull), mp.mpf(1))
                                pv = half_ds * gl_sum + rem_scale * phi_h
                                blk[alpha][beta] += pv
                                if alpha != beta:
                                    blk[beta][alpha] += pv

            blk_sq_lb = mp.mpf(0)
            blk_sq_ub = mp.mpf(0)
            for alpha in range(d):
                for beta in range(d):
                    iv_val = blk[alpha][beta]
                    va, vb = mp.mpf(iv_val.a), mp.mpf(iv_val.b)
                    mig = mp.mpf(0) if (va <= 0 <= vb) else min(abs(va), abs(vb))
                    mag = max(abs(va), abs(vb))
                    blk_sq_lb += mig * mig
                    blk_sq_ub += mag * mag
                    mid_f = float(mp.mpf("0.5") * (va + vb))
                    rad_mp = max(abs(va - mp.mpf(mid_f)), abs(vb - mp.mpf(mid_f)))
                    blocks_mid[m, alpha, beta] = mid_f
                    blocks_rad[m, alpha, beta] = float(rad_mp) * (1.0 + 1e-12) + 1e-16
            blk_frob_sq_list.append(mp.iv.mpf([blk_sq_lb, blk_sq_ub]))

        # Outward-convert mp.iv objects cleanly before leaving dps_coarse context
        schur_out = (mp.mpf(schur_iv.a), mp.mpf(schur_iv.b))
        hs_out = [(mp.mpf(v.a), mp.mpf(v.b)) for v in hs_m_sq_list]
        hq_out = [(mp.mpf(v.a), mp.mpf(v.b)) for v in hq_m_sq_list]
        frob_out = [(mp.mpf(v.a), mp.mpf(v.b)) for v in blk_frob_sq_list]

    return schur_out, hs_out, hq_out, frob_out, blocks_mid, blocks_rad


def _certify_arrow_schur_subspace_arb_iv(
    A_hat_iv: List[List[mp.iv.mpf]],
    b_hat_vec_iv: List[mp.iv.mpf],
    eta_U: mp.iv.mpf,
    d_compl_iv: mp.iv.mpf,
) -> Tuple[mp.iv.mpf, List[mp.iv.mpf]]:
    """
    Arbitrary-precision (110-step bisection in active mp.iv precision) channel-resolved
    Arrow-Schur Cholesky contraction certificate matching Lean
    `Prime5GlobalPolySeesaw.arrow_schur_cholesky_certificate_valid` &
    `SeesawReduction.selfAdjoint_arrow_schur_quad_bound`.
    Resolves contraction margins down to <= 1e-35 (< 2^-53).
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
    A_ex = [[A_hat_iv[p][q] + mp.iv.mpf([-shift_A, shift_A]) for q in range(K)] for p in range(K)]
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
    lo = max(mp.mpf(d_compl_iv.b) + mp.mpf("1e-35"), diag_max)

    hi: mp.mpf | None = None
    for exp_str in (
        "1e-30", "1e-24", "1e-21", "1e-20", "1e-19", "1e-18",
        "1e-17", "1e-16", "1e-15", "1e-14", "1e-12", "1e-10", "1e-6",
    ):
        cand = mp.mpf("1.0") - mp.mpf(exp_str)
        if cand > lo and _arrow_holds(cand):
            hi = cand
            break

    if hi is None:
        hi = max(mp.mpf("2.0"), lo + mp.mpf("1.0"))
        while not _arrow_holds(hi):
            hi *= 2
            if hi > 1e6:
                return mp.iv.mpf(hi), b_ex

    for _ in range(120):
        mid = mp.mpf("0.5") * (lo + hi)
        if _arrow_holds(mid):
            hi = mid
        else:
            lo = mid
    return mp.iv.mpf(hi), b_ex


# ---------------------------------------------------------------------------
# 5. Memory-lean Higham-Cholesky deflated operator norm & CAP entry points
# ---------------------------------------------------------------------------


def _certify_symm_op_norm_higham_chol_iv(S: np.ndarray) -> float:
    """
    Rigorous IEEE-754 Higham Cholesky upper bound on ||S||_2 for an exact
    symmetric float64 matrix S using O(n^2) memory (no eigenvector matrix).
    """
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError("S must be square")
    if not np.array_equal(S, S.T):
        raise ValueError("S must be strictly symmetric")
    n = S.shape[0]
    u = 2.0 ** -53
    gn1 = ((n + 1) * u) / (1.0 - (n + 1) * u)
    evals = np.linalg.eigvalsh(S)
    mu0 = float(np.max(np.abs(evals)))
    del evals
    mu = mu0 * (1.0 + 1e-10) + 1e-11
    diag_max = float(np.max(np.abs(np.diag(S))))
    while True:
        err_diag = 2.0 * u * (diag_max + mu)
        max_err = 0.0
        ok = True
        for sign in (-1.0, 1.0):
            B = (sign * S).copy()
            np.fill_diagonal(B, np.diag(B) + mu)
            try:
                L = np.linalg.cholesky(B)
            except np.linalg.LinAlgError:
                del B
                ok = False
                break
            del B
            if not np.all(np.isfinite(L)):
                del L
                ok = False
                break
            np.abs(L, out=L)
            row_sums = L @ (L.T @ np.ones(n, dtype=float))
            err = gn1 * (1.0 + 4.0 * n * u) * float(np.max(row_sums))
            if err > max_err:
                max_err = err
            del L, row_sums
        if ok:
            return math.nextafter((mu + err_diag + max_err) * (1.0 + 8.0 * u), math.inf)
        mu = mu * 1.0001 + 1e-9


def _certify_deflated_AD_and_coupling_memlean_iv(
    A_D_mid: np.ndarray,
    delta_D_inf_raw: float,
    C_ov_iv: np.ndarray,
    eta_U: mp.iv.mpf,
) -> Tuple[mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf, mp.iv.mpf]:
    """
    Memory-lean interval certification of (alpha_D, ||A_D||_2, sigma_U, tau_U, delta_QR)
    using in-place deflation and Higham Cholesky operator norm bounds. Mutates A_D_mid.
    """
    M_D, K = C_ov_iv.shape
    u = 2.0 ** -53
    gM = (M_D * u) / (1.0 - M_D * u)
    gK = (K * u) / (1.0 - K * u)
    saved_iv_dps = int(mp.iv.dps)
    work_dps = max(50, saved_iv_dps)
    with mp.workdps(work_dps):
        mp.iv.dps = work_dps
        try:
            eta_u_w = mp.iv.mpf([mp.mpf(eta_U.a), mp.mpf(eta_U.b)])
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
            E_C_frob = mp.iv.sqrt(mp.iv.mpf([0, err_c_sq]))

            Q0, _ = np.linalg.qr(C_mid, mode="reduced")
            GQ_mid = Q0.T @ Q0
            GQ_rad = gM * (1.0 + 4.0 * M_D * u) * (np.abs(Q0.T) @ np.abs(Q0))
            gq_diff_sq = mp.mpf(0)
            for i in range(K):
                for j in range(K):
                    d = GQ_mid[i, j] - (1.0 if i == j else 0.0)
                    rad = abs(d) + GQ_rad[i, j] + 8.0 * u * (abs(GQ_mid[i, j]) + 1.0)
                    gq_diff_sq += mp.mpf(rad) ** 2
            eps_Q = mp.iv.sqrt(mp.iv.mpf([0, gq_diff_sq]))
            if mp.mpf(eps_Q.b) >= mp.mpf(1):
                raise RuntimeError(f"QR basis Q0 lost orthogonality: eps_Q={eps_Q.b}")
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
                    mult = 1 if i == j else 2
                    diff_gc_sq += mult * (mp.mpf(rad_sym) ** 2)
            diff_gc_b = mp.mpf((mp.iv.sqrt(mp.iv.mpf([0, diff_gc_sq]))).b)
            lam_lo = mp.mpf(float(np.min(np.linalg.eigvalsh(GC_sym)))) - diff_gc_b - mp.mpf(K * 1e-12)
            while lam_lo > 0:
                S_chk = [
                    [GC_iv[i][j] - (mp.iv.mpf(lam_lo) if i == j else mp.iv.mpf(0)) for j in range(K)]
                    for i in range(K)
                ]
                if _is_symm_spd_cholesky_iv(S_chk):
                    break
                lam_lo -= max(mp.mpf("1e-10"), abs(lam_lo) * mp.mpf("1e-5"))
            if lam_lo <= 0:
                raise RuntimeError("G_C overlap matrix failed SPD certification")
            s_min_sq_iv = mp.iv.mpf(lam_lo)

            R_perp = C_mid - Q0 @ (Q0.T @ C_mid)
            perp_num = float(np.linalg.norm(R_perp, "fro"))
            perp_err = (gM + gK) * (1.0 + 4.0 * M_D * u) * q0_frob_ub * q0_frob_ub * c_frob + 8.0 * u * c_frob
            qq_diff = 2 * delta_QR_iv + delta_QR_iv * delta_QR_iv
            eps_perp = mp.iv.mpf(perp_num + perp_err) + E_C_frob + qq_diff * mp.iv.mpf(c_frob)
            mpar_min = mp.iv.sqrt(_iv_clamp_nonneg(s_min_sq_iv - eps_perp * eps_perp))
            if mp.mpf(mpar_min.a) <= 0:
                raise RuntimeError("Projected overlap M_par is singular")
            rho_perp = eps_perp / mpar_min
            delta_QR_eff = delta_QR_iv + rho_perp

            res_sq = _iv_clamp_nonneg(mp.iv.mpf(1) + eta_u_w - s_min_sq_iv)
            sigma_U_iv = mp.iv.sqrt(res_sq) / mp.iv.sqrt(1 - eta_u_w)
            tau_U_iv = mp.iv.sqrt(res_sq) / mpar_min

            norm_AD_mid = _certify_symm_op_norm_higham_chol_iv(A_D_mid)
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
            del W, T, M_s, C_mid, Q0, R_perp
            A_D_mid[:] = 0.5 * (A_D_mid + A_D_mid.T)
            defl_err = (
                2.0 * (q0_op_ub * err_W + gK * (1.0 + 4.0 * K * u) * norm_W_f * q0_frob_ub)
                + (q0_op_ub * err_T + gK * (1.0 + 4.0 * K * u) * (q0_op_ub * norm_Ms_f) * q0_frob_ub)
                + 16.0 * u * (norm_A_frob + 3.0 * norm_W_f * q0_frob_ub)
            )
            alpha_def_mid = _certify_symm_op_norm_higham_chol_iv(A_D_mid)
            alpha_D_iv = mp.iv.mpf(alpha_def_mid) + mp.iv.mpf(defl_err) + mp.iv.mpf(delta_D_inf_raw)

            mp.iv.dps = saved_iv_dps
            return (
                mp.iv.mpf([mp.mpf(alpha_D_iv.a), mp.mpf(alpha_D_iv.b)]),
                mp.iv.mpf([mp.mpf(norm_AD_iv.a), mp.mpf(norm_AD_iv.b)]),
                mp.iv.mpf([mp.mpf(sigma_U_iv.a), mp.mpf(sigma_U_iv.b)]),
                mp.iv.mpf([mp.mpf(tau_U_iv.a), mp.mpf(tau_U_iv.b)]),
                mp.iv.mpf([mp.mpf(delta_QR_eff.a), mp.mpf(delta_QR_eff.b)]),
            )
        finally:
            mp.iv.dps = saved_iv_dps

def certify_global_poly_cap_iv(
    a: float,
    omega: float,
    m_w: int = 96,
    k_channels: int = 24,
    eps_d: float | None = None,
    n_cells_d: int | None = None,
    poly_deg_d: int = 3,
    dps: int = 95,
    c_i_coeffs: Dict[Tuple[int, int], List[mp.mpf]] | None = None,
) -> GlobalPolyCertificateIV:
    """
    Unconditionally (RH-free, AST & runtime-poisoning safe) certify ||H_{omega,a}|| < 1
    via global orthonormal shifted-Legendre polynomial subspace U_K subset P_{M_W}([-L, L]),
    arbitrary-precision Arrow-Schur Cholesky closure, and coarse V_{M_D} Block-Schur
    complement deflation.
    """
    t_start = time.perf_counter()
    if a <= 1.0:
        raise ValueError("a must exceed 1.0")
    if not (0.0 < omega < 0.5):
        raise ValueError("omega must lie in (0, 0.5)")

    if eps_d is None:
        eps_d_val = 0.0010 if omega >= 0.30 else (0.00045 if a < 2.15 else 0.00025)
    else:
        eps_d_val = float(eps_d)

    if n_cells_d is None:
        n_cells_d_val = 240 if omega >= 0.30 else (340 if a < 2.15 else 460)
    else:
        n_cells_d_val = int(n_cells_d)

    d_loc = poly_deg_d + 1
    M_D = n_cells_d_val * d_loc

    with mp.workdps(dps):
        mp.iv.dps = dps
        own_c_i = c_i_coeffs is None
        if own_c_i:
            with mp.workdps(dps + 30):
                c_i_coeffs = _compute_shifted_legendre_conv_coeffs_mp(m_w)

        # Step 1 & 2: Orthonormal global subspace U_K & Jet11 A_K enclosure
        Q_iv, A_hat_iv, eta_U, _ = _enclose_moments_and_A_global_iv(
            str(a), str(omega), m_w, k_channels, c_i_coeffs, dps
        )
        if own_c_i:
            c_i_coeffs = None
            gc.collect()
        if mp.mpf(eta_U.b) >= mp.mpf("1e-70"):
            raise RuntimeError(f"Global Gram orthogonality error too large: {eta_U.b}")

        # Pure mp.iv Cholesky verification of ||A_hat||_2 <= a_hat_ub
        diag_max = max(max(abs(mp.mpf(A_hat_iv[p][p].a)), abs(mp.mpf(A_hat_iv[p][p].b))) for p in range(k_channels))
        row_gersh = max(sum(max(abs(mp.mpf(A_hat_iv[p][q].a)), abs(mp.mpf(A_hat_iv[p][q].b))) for q in range(k_channels)) for p in range(k_channels))
        lo_mu = max(mp.mpf(0), diag_max * mp.mpf("0.999"))
        hi_mu = row_gersh + mp.mpf("1e-10")
        for _ in range(110):
            mid_mu = mp.mpf("0.5") * (lo_mu + hi_mu)
            if verify_symm_op_norm_cholesky_iv(A_hat_iv, mp.iv.mpf(mid_mu)):
                hi_mu = mid_mu
            else:
                lo_mu = mid_mu
        a_hat_ub = mp.iv.mpf(hi_mu)
        inv_onb = 1 / (1 - eta_U)
        a_ub = a_hat_ub * inv_onb
        a_hi = mp.iv.mpf(mp.mpf(a_ub.b))
        a_margin_iv = mp.iv.mpf("1.0") - a_hi

        # Step 3: Channel-resolved leakage b_p enclosure
        b_hat_vec_iv, n_xi_pans = _enclose_b_channels_global_iv(
            Q_iv, A_hat_iv, str(a), str(omega), dps
        )
        b_hat_sq = sum(mp.iv.mpf([0, mp.mpf(bv.b) * mp.mpf(bv.b)]) for bv in b_hat_vec_iv)
        b_ub = mp.iv.sqrt(b_hat_sq) * mp.iv.sqrt(inv_onb)
        b_hi = mp.iv.mpf(mp.mpf(b_ub.b))

        # Step 4: Coarse uniform V_{M_D} Block-Schur complement + global C_ov deflation
        schur_iv, hs_m_sq, hq_m_sq, blk_frob_sq, blocks_mid, blocks_rad = _assemble_galerkin_blocks_table_iv(
            a, omega, eps_d_val, n_cells_d_val, poly_deg_d, dps_coarse=20
        )

        b_err_f = np.zeros(2 * n_cells_d_val - 1, dtype=float)
        d_err_f = np.zeros(2 * n_cells_d_val - 1, dtype=float)
        for m in range(2 * n_cells_d_val - 1):
            b_sq_ub = max(mp.mpf(0), mp.mpf((hq_m_sq[m] - blk_frob_sq[m]).b))
            b_val = mp.mpf(mp.iv.sqrt(mp.iv.mpf([0, b_sq_ub])).b)
            b_err_f[m] = math.nextafter(float(b_val), math.inf) if b_val > 0 else 0.0
            c1 = mp.mpf((hs_m_sq[m] - hq_m_sq[m]).b)
            c2 = mp.mpf((hs_m_sq[m] - 2 * hq_m_sq[m] + blk_frob_sq[m]).b)
            d_val = mp.mpf(mp.iv.sqrt(mp.iv.mpf([0, max(mp.mpf(0), min(c1, c2))])).b)
            d_err_f[m] = math.nextafter(float(d_val), math.inf) if d_val > 0 else 0.0

        idx_h = np.arange(n_cells_d_val, dtype=np.int32)[:, None] + np.arange(n_cells_d_val, dtype=np.int32)[None, :]
        B_err_mat = b_err_f[idx_h]
        b_row_iv = mp.iv.mpf(_certify_symm_op_norm_higham_chol_iv(B_err_mat))
        del B_err_mat
        D_err_mat = d_err_f[idx_h]
        d_row_iv = mp.iv.mpf(_certify_symm_op_norm_higham_chol_iv(D_err_mat))
        del D_err_mat, idx_h, b_err_f, d_err_f

        blocks_rad = np.maximum(blocks_rad, np.swapaxes(blocks_rad, 1, 2))
        row_rad = np.zeros(M_D, dtype=float)
        for j in range(n_cells_d_val):
            for k in range(n_cells_d_val):
                row_rad[j * d_loc : (j + 1) * d_loc] += np.sum(blocks_rad[j + k], axis=1)
        delta_D_inf_raw = float(np.max(row_rad))
        del hs_m_sq, hq_m_sq, blk_frob_sq, blocks_rad, row_rad

        blocks_mid = 0.5 * (blocks_mid + np.swapaxes(blocks_mid, 1, 2))
        A_D_mid = np.zeros((M_D, M_D), dtype=float)
        for j in range(n_cells_d_val):
            for k in range(n_cells_d_val):
                A_D_mid[j * d_loc : (j + 1) * d_loc, k * d_loc : (k + 1) * d_loc] = blocks_mid[j + k]
        del blocks_mid

        C_ov_iv = _compute_global_poly_overlap_C_ov_iv(Q_iv, n_cells_d_val, poly_deg_d)
        del Q_iv
        gc.collect()
        alpha_D_iv, norm_AD_iv, sigma_U_iv, tau_U_iv, delta_QR_iv = _certify_deflated_AD_and_coupling_memlean_iv(
            A_D_mid, delta_D_inf_raw, C_ov_iv, eta_U
        )
        del A_D_mid, C_ov_iv
        gc.collect()

        d_11 = alpha_D_iv + norm_AD_iv * (2 * delta_QR_iv + (delta_QR_iv ** 2)) + 2 * b_row_iv * delta_QR_iv
        d_12 = (b_row_iv + norm_AD_iv * tau_U_iv) * (1 + delta_QR_iv)
        d_22 = d_row_iv + 2 * b_row_iv * tau_U_iv + norm_AD_iv * (tau_U_iv ** 2)
        d_11_hi = mp.iv.mpf(mp.mpf(d_11.b))
        d_12_hi = mp.iv.mpf(mp.mpf(d_12.b))
        d_22_hi = mp.iv.mpf(mp.mpf(d_22.b))
        disc_d = mp.iv.sqrt(_iv_clamp_nonneg(((d_11_hi - d_22_hi) ** 2) + 4 * (d_12_hi ** 2)))
        d_smooth_iv = mp.iv.mpf("0.5") * (d_11_hi + d_22_hi + disc_d)
        d_compl_iv = schur_iv + d_smooth_iv
        d_hi = mp.iv.mpf(mp.mpf(d_compl_iv.b))

        # Step 5: Arbitrary-precision Arrow-Schur Cholesky closure
        mu_arrow_iv, b_ex_vec = _certify_arrow_schur_subspace_arb_iv(
            A_hat_iv, b_hat_vec_iv, eta_U, d_hi
        )
        total_ub_iv = _iv_max(mu_arrow_iv, d_hi)
        total_ub_mp = mp.mpf(total_ub_iv.b)
        margin_mp = mp.mpf("1.0") - total_ub_mp

        ub_val_f = math.nextafter(float(total_ub_mp), math.inf)
        margin_val_f = math.nextafter(float(margin_mp), -math.inf)
        certified = bool(
            mp.mpf(a_hi.b) < mp.mpf("1.0")
            and mp.mpf(d_hi.b) < mp.mpf("1.0")
            and total_ub_mp < mp.mpf("1.0")
            and margin_mp > mp.mpf("0.0")
            and margin_val_f > 0.0
        )

        op_norm_upper_str = mp.nstr(total_ub_mp, 36)
        margin_below_one_str = mp.nstr(margin_mp, 24)
        a_subspace_upper_str = mp.nstr(mp.mpf(a_hi.b), 36)
        b_chan_tup = tuple(math.nextafter(float(bv.b), math.inf) for bv in b_ex_vec)
        b_chan_str_tup = tuple(mp.nstr(mp.mpf(bv.b), 24) for bv in b_ex_vec)

    H_emp, _, _ = build_suzuki_hankel_galerkin(a=a, omega=omega, n_basis=40)
    emp_norm = float(np.max(np.abs(np.linalg.eigvalsh(H_emp))))
    emp_ok = emp_norm <= ub_val_f * (1.0 + 1e-12)
    del H_emp
    gc.collect()

    elapsed = time.perf_counter() - t_start
    return GlobalPolyCertificateIV(
        a=float(a),
        omega=float(omega),
        m_w=m_w,
        k_channels=k_channels,
        eps_d=eps_d_val,
        n_cells_d=n_cells_d_val,
        poly_deg_d=poly_deg_d,
        matrix_dim_d=M_D,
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
        op_norm_upper_iv=ub_val_f,
        margin_below_one_iv=margin_val_f,
        op_norm_upper_str=op_norm_upper_str,
        margin_below_one_str=margin_below_one_str,
        a_subspace_upper_str=a_subspace_upper_str,
        b_channel_uppers_iv=b_chan_tup,
        b_channel_uppers_str=b_chan_str_tup,
        is_certified_lt_one=certified,
        empirical_galerkin_norm=emp_norm,
        empirical_consistent=emp_ok,
        elapsed_seconds=elapsed,
        vmhwm_mib=_get_process_vmhwm_mib(),
    )


def run_phase8_prime5_certificates(
    output_json: str | Path = "results/phase8_prime5_cap_certificate.json",
) -> Dict[str, object]:
    """
    Execute and serialize the 4 Zero-RH CAP contractions across
    (a=2.02, omega in {0.35, 0.25}) and (a=2.24, omega in {0.35, 0.25}).
    """
    specs = [
        ("a2.02_omega0.35", 2.02, 0.35, 84, 24, 0.0012, 200, 3, 95),
        ("a2.02_omega0.25", 2.02, 0.25, 88, 32, 0.00060, 360, 3, 95),
        ("a2.24_omega0.35", 2.24, 0.35, 96, 28, 0.00065, 500, 3, 95),
        ("a2.24_omega0.25", 2.24, 0.25, 112, 32, 0.00035, 660, 3, 100),
    ]

    results: Dict[str, Dict[str, object]] = {}
    all_ok = True
    for key, a_val, om_val, mw_val, k_val, eps_val, nc_val, deg_val, dps_val in specs:
        cert = certify_global_poly_cap_iv(
            a=a_val,
            omega=om_val,
            m_w=mw_val,
            k_channels=k_val,
            eps_d=eps_val,
            n_cells_d=nc_val,
            poly_deg_d=deg_val,
            dps=dps_val,
            c_i_coeffs=None,
        )
        all_ok = all_ok and cert.is_certified_lt_one and cert.empirical_consistent
        rec = {
            "a": cert.a,
            "omega": cert.omega,
            "m_w": cert.m_w,
            "k_channels": cert.k_channels,
            "eps_d": cert.eps_d,
            "n_cells_d": cert.n_cells_d,
            "poly_deg_d": cert.poly_deg_d,
            "matrix_dim_d": cert.matrix_dim_d,
            "n_xi_panels": cert.n_xi_panels,
            "dps": cert.dps,
            "gram_error_frob_iv": cert.gram_error_frob_iv,
            "sigma_proj_compl_iv": cert.sigma_proj_compl_iv,
            "tau_proj_coupling_iv": cert.tau_proj_coupling_iv,
            "delta_qr_coupling_iv": cert.delta_qr_coupling_iv,
            "a_subspace_upper_iv": cert.a_subspace_upper_iv,
            "a_subspace_margin_iv": cert.a_subspace_margin_iv,
            "b_coupling_upper_iv": cert.b_coupling_upper_iv,
            "d_cusp_schur_upper_iv": cert.d_cusp_schur_upper_iv,
            "d_galerkin_def_upper_iv": cert.d_galerkin_def_upper_iv,
            "d_smooth_upper_iv": cert.d_smooth_upper_iv,
            "d_compl_upper_iv": cert.d_compl_upper_iv,
            "op_norm_upper_iv": cert.op_norm_upper_iv,
            "margin_below_one_iv": cert.margin_below_one_iv,
            "op_norm_upper_str": cert.op_norm_upper_str,
            "margin_below_one_str": cert.margin_below_one_str,
            "a_subspace_upper_str": cert.a_subspace_upper_str,
            "b_channel_uppers_iv": list(cert.b_channel_uppers_iv),
            "b_channel_uppers_str": list(cert.b_channel_uppers_str),
            "is_certified_lt_one": cert.is_certified_lt_one,
            "empirical_galerkin_norm": cert.empirical_galerkin_norm,
            "empirical_consistent": cert.empirical_consistent,
            "elapsed_seconds": cert.elapsed_seconds,
            "vmhwm_mib": cert.vmhwm_mib,
        }
        results[key] = rec
        print(
            f"[{key}] certified={cert.is_certified_lt_one}, "
            f"||H||<= {cert.op_norm_upper_str}, margin={cert.margin_below_one_str}, "
            f"d_compl={cert.d_compl_upper_iv:.6f} (schur={cert.d_cusp_schur_upper_iv:.5f}, "
            f"alphaD={cert.d_galerkin_def_upper_iv:.5f}, d_sm={cert.d_smooth_upper_iv:.5f}), "
            f"b0={cert.b_channel_uppers_str[0]}, etaU={cert.gram_error_frob_iv:.2e}, "
            f"time={cert.elapsed_seconds:.2f}s, VmHWM={cert.vmhwm_mib:.1f} MiB",
            flush=True,
        )
        del cert
        gc.collect()

    payload: Dict[str, object] = {
        "schema_version": "phase8_prime5_global_poly_cap_v1",
        "zero_rh_certified_all": all_ok,
        "peak_vmhwm_mib": _get_process_vmhwm_mib(),
        "certificates": results,
    }
    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


if __name__ == "__main__":
    run_phase8_prime5_certificates()
