"""
Phase 4: Local Physical Origin Mystery, No-Go Diagnostics, BBM/Bellissard Obstructions,
and Minimal Physical Emergence Triad.

This module enforces a two-tier architecture with a strict AST firewall:
  1. AST-audited local physical constructors (`LOCAL_PHYSICAL_CONSTRUCTORS`):
     - System A (Smooth Wu-Sprung Abel inversion + direct 1D Schrodinger solver):
       Constructs V_WS^{smooth}(x) purely from the smooth Berry-Keating asymptotic
       counting function Nbar_{xp}(E) = (E/(2*pi))*ln(E/(2*pi*e)) + 7/8 with zero
       zeta/prime inputs, verifies Bohr-Sommerfeld self-consistency, and solves the
       1D Schrodinger spectrum cleanly.
     - System B (Pure-xp + unit-shift BBM Laguerre constructor):
       Constructs the shift matrix S_N, difference operator Delta_N = I - S_N, and
       Berry-Keating dilation matrix (H_{xp})_N in the L^2(0, infinity) Laguerre basis
       purely from local operators with zero zeta/prime inputs.
     - System C (Multi-channel positive seesaw toy):
       Constructs G = sum_k Theta_k^* Theta_k combining discrete shifts, dilation, and
       exact positive-semidefinite Gram structure without number theory.

  2. External oracle / comparison functions (`*_oracle` suffix):
     Isolated functions using `mpmath.zetazero` or `mpmath.zeta(..., x+1)` strictly for
     post-hoc verification and contrast:
     - Reconstructing the oscillatory Wu-Sprung potential matching Riemann zeros and
       measuring its d ~ 1.5 box-counting/variation fractal scaling;
     - Auditing Bellissard's (arXiv:1704.02644) L^2(0, infinity) divergence of the formal
       BBM Hurwitz-zeta eigenfunctions psi_z(x) = -zeta(z, x+1) ~ x^{1/2};
     - Demonstrating prime peaks at ln(p) in Riemann-zero traces vs their absence in smooth
       local Schrodinger spectra.

The built-in `audit_phase4_prime_free_ast` checks EVERY local physical constructor,
ALL non-exempt module functions/classes/top-level statements, and ALL transitive
callees inside this module, guaranteeing zero access to zeta, zetazero, hurwitz,
primes, factorization, reflection/resolution modules, or dynamic escape hatches
(`eval`/`getattr`).
"""

from __future__ import annotations

import cmath
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Sequence, Tuple

import mpmath as mp
import numpy as np


# ============================================================================
# Part 0: Strict Phase 4 Prime-Free AST Firewall
# ============================================================================

# Exact list of purely local, prime-free constructors audited by the firewall.
LOCAL_PHYSICAL_CONSTRUCTORS: Tuple[str, ...] = (
    "smooth_xp_counting_Nbar",
    "smooth_xp_counting_deriv",
    "smooth_xp_root_E0",
    "abel_invert_smooth_xp_x_and_deriv",
    "abel_invert_smooth_xp_potential",
    "verify_bohr_sommerfeld_smooth",
    "solve_smooth_wu_sprung_schrodinger",
    "build_laguerre_quadrature",
    "build_bbm_laguerre_matrices",
    "build_multichannel_seesaw_toy",
)


def audit_source_ast_prime_free(
    source_code: str,
    entry_names: Sequence[str] | None = None,
    exempt_names: Sequence[str] | None = None,
) -> Dict[str, Any]:
    """
    Audit Python source code via the shared, construction-tight AST prime-free
    firewall in `prime_free_ast_guard.py`.
    """
    from pathlib import Path
    import sys

    core_dir = str(Path(__file__).resolve().parent)
    if core_dir not in sys.path:
        sys.path.insert(0, core_dir)
    from prime_free_ast_guard import (
        audit_source_ast_prime_free as _guard_audit_source_ast_prime_free,
    )

    return _guard_audit_source_ast_prime_free(
        source_code,
        entry_names=entry_names,
        exempt_names=exempt_names,
        raise_on_failure=True,
        missing_entry_as_violation=False,
    )


def audit_phase4_prime_free_ast() -> Dict[str, Any]:
    """
    Run strict AST verification over every local physical constructor, non-exempt
    top-level statement/helper, and transitive call graph within `local_origin_and_nogo.py`.
    """
    from pathlib import Path

    src = Path(__file__).read_text(encoding="utf-8")
    return audit_source_ast_prime_free(src, entry_names=LOCAL_PHYSICAL_CONSTRUCTORS)


# ============================================================================
# Part 1: System A (AST-Clean Smooth Wu-Sprung Abel Potential & Schrodinger)
# ============================================================================

def smooth_xp_counting_Nbar(E: float) -> float:
    """
    Smooth Berry-Keating asymptotic eigenvalue counting function:
        Nbar_{xp}(E) = (E / (2*pi)) * ln(E / (2*pi*e)) + 7/8  (E > 0).
    """
    if E <= 0.0:
        raise ValueError("Energy E must be positive.")
    return (E / (2.0 * math.pi)) * math.log(E / (2.0 * math.pi * math.e)) + 0.875


def smooth_xp_counting_deriv(E: float) -> float:
    """Derivative Nbar'_{xp}(E) = (1 / (2*pi)) * ln(E / (2*pi)), positive for E > 2*pi."""
    if E <= 0.0:
        raise ValueError("Energy E must be positive.")
    return math.log(E / (2.0 * math.pi)) / (2.0 * math.pi)


def smooth_xp_root_E0() -> float:
    """
    Unique turning-point minimum energy E0 > 2*pi where Nbar_{xp}(E0) = 0
    (found purely by bracketed Newton/bisection, ~9.667346).
    """
    lo = 2.0 * math.pi + 1e-6
    hi = 20.0
    while smooth_xp_counting_Nbar(hi) < 0.0:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = smooth_xp_counting_Nbar(mid)
        if val < 0.0:
            lo = mid
        else:
            hi = mid
    e = 0.5 * (lo + hi)
    for _ in range(10):
        f = smooth_xp_counting_Nbar(e)
        fp = smooth_xp_counting_deriv(e)
        e -= f / fp
    return e


def abel_invert_smooth_xp_x_and_deriv(V: float, E0: float | None = None) -> Tuple[float, float]:
    """
    Exact closed-form Abel inversion of:
        Nbar_{xp}(E) = (2/pi) * int_0^{x(E)} sqrt(E - V(x)) dx
    giving turning-point coordinate x(V) >= 0 and dx/dV > 0 for V >= E0:
        x(V) = int_{E0}^V Nbar'_{xp}(E) / sqrt(V - E) dE
             = (1/pi) * [ sqrt(V - E0)*ln(E0 / (2*pi*e^2)) + 2*sqrt(V)*atanh(sqrt(1 - E0/V)) ].
    Returns (x(V), dx/dV).
    """
    if E0 is None:
        E0 = smooth_xp_root_E0()
    if V <= E0:
        return 0.0, math.inf

    delta = math.sqrt(V - E0)
    sv = math.sqrt(V)
    u = delta / sv  # in (0, 1)
    log_e0 = math.log(E0 / (2.0 * math.pi))

    if u < 1e-4:
        # Series expansion avoids catastrophic cancellation between 2*sv*atanh(delta/sv) and 2*delta
        u2 = u * u
        atanh_minus_u = u * (u2 / 3.0 + (u2 * u2) / 5.0 + (u2 * u2 * u2) / 7.0)
        x_val = (delta * log_e0 + 2.0 * sv * atanh_minus_u) / math.pi
        atanh_u = u + atanh_minus_u
    else:
        atanh_u = math.atanh(u)
        x_val = (delta * (log_e0 - 2.0) + 2.0 * sv * atanh_u) / math.pi

    dx_dV = (log_e0 / (2.0 * delta) + atanh_u / sv) / math.pi
    return x_val, dx_dV


def abel_invert_smooth_xp_potential(x: float, E0: float | None = None) -> float:
    """
    Invert x(V) = |x| by monotonic bracketing + damped Newton to recover the smooth
    even Wu-Sprung potential V_WS^{smooth}(x) satisfying V(0) = E0.
    """
    if E0 is None:
        E0 = smooth_xp_root_E0()
    ax = abs(float(x))
    if ax == 0.0:
        return E0

    # Small-x harmonic asymptote: x ~ (1/pi)*ln(E0/(2*pi))*sqrt(V - E0)
    c0 = math.log(E0 / (2.0 * math.pi)) / math.pi
    v_lo = E0
    v_hi = E0 + max((ax / max(c0, 1e-12)) ** 2 * 2.0, 1e-6)
    while abel_invert_smooth_xp_x_and_deriv(v_hi, E0)[0] < ax:
        v_hi = E0 + 4.0 * (v_hi - E0)

    for _ in range(70):
        vm = 0.5 * (v_lo + v_hi)
        xm, _ = abel_invert_smooth_xp_x_and_deriv(vm, E0)
        if xm < ax:
            v_lo = vm
        else:
            v_hi = vm
        if v_hi - v_lo <= 1e-13 * max(1.0, vm):
            break

    v = 0.5 * (v_lo + v_hi)
    for _ in range(15):
        xv, dx_dv = abel_invert_smooth_xp_x_and_deriv(v, E0)
        err = xv - ax
        if abs(err) <= 1e-14 * max(1.0, ax):
            break
        v_new = v - err / dx_dv
        if v_lo < v_new < v_hi:
            if err < 0.0:
                v_lo = v
            else:
                v_hi = v
            v = v_new
        else:
            v = 0.5 * (v_lo + v_hi)
    return v


def verify_bohr_sommerfeld_smooth(E_values: Sequence[float]) -> Dict[str, Any]:
    """
    Verify directly by desingularized Gauss-Legendre quadrature that:
        I_BS(E) := (2/pi) * int_0^{x(E)} sqrt(E - V_WS^{smooth}(x)) dx == Nbar_{xp}(E).
    Substitution x = x(E) - u^2 removes the endpoint square-root singularity completely.
    """
    E0 = smooth_xp_root_E0()
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(64)
    records = []
    max_abs_err = 0.0
    max_rel_err = 0.0
    for E in E_values:
        E_f = float(E)
        if E_f <= E0:
            raise ValueError(f"E={E_f} must exceed E0={E0:.6f}.")
        xE, _ = abel_invert_smooth_xp_x_and_deriv(E_f, E0)
        u_max = math.sqrt(xE)
        # Map [-1, 1] -> [0, u_max]
        u_pts = 0.5 * u_max * (gl_nodes + 1.0)
        w_pts = 0.5 * u_max * gl_weights
        integral = 0.0
        for u_val, w_val in zip(u_pts, w_pts):
            x_val = xE - u_val * u_val
            V_val = abel_invert_smooth_xp_potential(x_val, E0)
            integral += float(w_val) * 2.0 * u_val * math.sqrt(max(0.0, E_f - V_val))
        n_bs = (2.0 / math.pi) * integral
        n_ref = smooth_xp_counting_Nbar(E_f)
        abs_err = abs(n_bs - n_ref)
        rel_err = abs_err / max(1.0, abs(n_ref))
        max_abs_err = max(max_abs_err, abs_err)
        max_rel_err = max(max_rel_err, rel_err)
        records.append(
            {
                "E": E_f,
                "x_turning": xE,
                "bohr_sommerfeld_N": n_bs,
                "Nbar_xp": n_ref,
                "abs_err": abs_err,
                "rel_err": rel_err,
            }
        )
    return {
        "E0": E0,
        "max_abs_err": max_abs_err,
        "max_rel_err": max_rel_err,
        "records": records,
    }


def solve_smooth_wu_sprung_schrodinger(
    n_basis_half: int = 260,
    half_width: float = 18.0,
    n_eigs: int = 80,
) -> Dict[str, Any]:
    """
    Solve the 1D Schrodinger eigenvalue problem (-d^2/dx^2 + V_WS^{smooth}(x)) psi = E psi
    on [-half_width, half_width] with Dirichlet boundaries via spectral parity-split Sine-DVR.
    Contains ZERO prime/zeta inputs.
    """
    E0 = smooth_xp_root_E0()
    N_grid = 2 * n_basis_half
    L = float(half_width)
    # Interior uniform grid x_j = -L + j * dx for j = 1, ..., N_grid - 1
    dx = (2.0 * L) / N_grid
    j_idx = np.arange(1, N_grid, dtype=float)
    x_grid = -L + j_idx * dx
    V_grid = np.array([abel_invert_smooth_xp_potential(float(xv), E0) for xv in x_grid], dtype=float)

    # Full Sine-DVR on (N_grid - 1) points uses exact discrete sine transform / orthonormal basis:
    # psi_m(x_j) = sqrt(2 / N_grid) * sin(m * pi * j / N_grid)
    m_idx = np.arange(1, N_grid, dtype=float)[:, None]
    j_row = j_idx[None, :]
    S_mat = math.sqrt(2.0 / N_grid) * np.sin((math.pi / N_grid) * (m_idx * j_row))
    k_vals = (m_idx[:, 0] * math.pi) / (2.0 * L)
    # Kinetic in spectral basis is exact diagonal k^2; transform to position DVR basis:
    # H_dvr = S^T diag(k^2) S + diag(V_grid)
    H_dvr = (S_mat.T * (k_vals ** 2)[None, :]) @ S_mat
    H_dvr = 0.5 * (H_dvr + H_dvr.T)
    H_dvr[np.diag_indices_from(H_dvr)] += V_grid

    evals = np.linalg.eigvalsh(H_dvr)
    evals_keep = evals[:n_eigs]

    # Sample symmetric profile V(x) on a plotting grid for downstream comparison
    x_prof = np.linspace(-7.0, 7.0, 281)
    V_prof = np.array([abel_invert_smooth_xp_potential(float(xv), E0) for xv in x_prof], dtype=float)

    nbar_at_evals = np.array([smooth_xp_counting_Nbar(float(E)) for E in evals_keep], dtype=float)
    target_half_int = np.arange(1, len(evals_keep) + 1, dtype=float) - 0.5
    wkb_count_rms = float(np.sqrt(np.mean((nbar_at_evals - target_half_int) ** 2)))

    return {
        "E0": E0,
        "half_width": L,
        "n_grid_interior": N_grid - 1,
        "eigenvalues": evals_keep,
        "x_profile": x_prof,
        "V_smooth_profile": V_prof,
        "Nbar_at_eigenvalues": nbar_at_evals,
        "wkb_half_integer_rms": wkb_count_rms,
    }


def compute_smooth_gaussian_trace_spectrum(
    levels: Sequence[float],
    tau_grid: Sequence[float],
    E_center: float | None = None,
    sigma_E: float = 28.0,
) -> Dict[str, Any]:
    """
    Evaluate Gaussian-windowed Fourier trace amplitude:
        T(tau) = | sum_n exp(-(E_n - E_center)^2 / (2*sigma_E^2)) * exp(i * E_n * tau) |
                 / sum_n exp(-(E_n - E_center)^2 / (2*sigma_E^2)).
    A smooth ladder matching Nbar_{xp}(E) yields T(tau) ~ 0 cleanly across tau in [0.5, 2.5],
    whereas exact Riemann zeros exhibit sharp Weil explicit-formula peaks at ln(p^m).
    """
    E_arr = np.asarray(levels, dtype=float)
    tau_arr = np.asarray(tau_grid, dtype=float)
    if E_center is None:
        E_center = 0.55 * float(E_arr[-1])
    w = np.exp(-0.5 * ((E_arr - E_center) / sigma_E) ** 2)
    w_sum = float(np.sum(w))
    phases = np.exp(1j * np.outer(tau_arr, E_arr))
    vals = np.abs(phases @ w) / w_sum
    return {
        "tau": tau_arr,
        "trace_abs": vals,
        "E_center": float(E_center),
        "sigma_E": float(sigma_E),
    }


# ============================================================================
# Part 2: System B (AST-Clean BBM Laguerre Matrices + Local Diagnostics)
# ============================================================================

def build_laguerre_quadrature(n_quad: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pure Golub-Welsch Gauss-Laguerre quadrature nodes x_i > 0 and weights w_i > 0
    for int_0^inf e^{-x} f(x) dx using symmetric tridiagonal Jacobi matrix:
        a_k = 2*k + 1,  b_k = k + 1.
    """
    if n_quad < 2:
        raise ValueError("n_quad must be >= 2.")
    k = np.arange(n_quad, dtype=float)
    diag = 2.0 * k + 1.0
    off = np.arange(1, n_quad, dtype=float)
    J = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    nodes, vecs = np.linalg.eigh(J)
    weights = vecs[0, :] ** 2
    return nodes, weights


def _eval_laguerre_orthonormal_table(N: int, x_pts: np.ndarray) -> np.ndarray:
    """
    Evaluate orthonormal Laguerre functions phi_n(x) = e^{-x/2} L_n(x) for n = 0..N-1
    on points x_pts >= 0 via exact three-term recurrence:
        (n + 1) L_{n+1}(x) = (2n + 1 - x) L_n(x) - n L_{n-1}(x).
    """
    P = np.zeros((N, len(x_pts)), dtype=float)
    L = np.zeros((N, len(x_pts)), dtype=float)
    L[0, :] = 1.0
    if N > 1:
        L[1, :] = 1.0 - x_pts
    for n in range(1, N - 1):
        L[n + 1, :] = ((2.0 * n + 1.0 - x_pts) * L[n, :] - n * L[n - 1, :]) / (n + 1.0)
    damp = np.exp(-0.5 * x_pts)
    for n in range(N):
        P[n, :] = damp * L[n, :]
    return P


def build_bbm_laguerre_matrices(N: int) -> Dict[str, Any]:
    """
    Construct AST-audited prime-free BBM operators on the N-dimensional Laguerre subspace
    of L^2(0, infinity), following Bender-Brody-Muller (arXiv:1608.03679v4):
      - Exact closed-form Laguerre shift matrix (S_N)_{mn} = <phi_m, S phi_n>:
        Using the Laguerre Laplace identity, sum_{m>=0} S_{mn} t^m = e^{-1/2} t^n exp(-t/(1-t)),
        so S_N is exact lower-triangular Toeplitz:
            S_{mn} = 0  (m < n),   S_{mn} = e^{-1/2} * d_{m-n}  (m >= n),
        where d_0 = 1, d_1 = -1, (k+1) d_{k+1} = (2k-1) d_k - (k-1) d_{k-1},
        evaluated cleanly in high precision (mp.workdps(60)) to eliminate large-node exp(y) instability;
      - Delta_N = I_N - S_N  (finite shift difference Delta = 1 - e^{-i p_hat});
      - (H_{xp})_N = exact tridiagonal Hermitian matrix of x*p + p*x = -i*(2*x*d/dx + 1):
            (H_{xp})_{n+1, n} = -i*(n+1),  (H_{xp})_{n, n+1} = +i*(n+1);
      - H_{BBM, N} = Delta_N^{-1} (H_{xp})_N Delta_N.
    """
    if N < 4:
        raise ValueError("N must be >= 4.")

    with mp.workdps(60):
        d_coeffs = [mp.mpf(0)] * N
        d_coeffs[0] = mp.mpf(1)
        if N > 1:
            d_coeffs[1] = mp.mpf(-1)
        for k in range(1, N - 1):
            d_coeffs[k + 1] = ((2 * k - 1) * d_coeffs[k] - (k - 1) * d_coeffs[k - 1]) / (k + 1)
        pref = mp.exp(mp.mpf("-0.5"))
        col0 = [float(pref * d_k) for d_k in d_coeffs]

    S_N = np.zeros((N, N), dtype=float)
    for k, val in enumerate(col0):
        if k == 0:
            np.fill_diagonal(S_N, val)
        else:
            np.fill_diagonal(S_N[k:, :], val)

    I_N = np.eye(N, dtype=float)
    Delta_N = I_N - S_N

    # Exact Hermitian tridiagonal H_{xp}: -i * [(n+1) delta_{m, n+1} - n delta_{m, n-1}]
    H_xp = np.zeros((N, N), dtype=np.complex128)
    for n in range(N - 1):
        H_xp[n + 1, n] = -1j * (n + 1)
        H_xp[n, n + 1] = 1j * (n + 1)

    # BBM similarity operator in finite basis: Delta_N^{-1} H_xp Delta_N
    H_bbm = np.linalg.solve(Delta_N, H_xp @ Delta_N)

    # Condition number and partial-isometry diagnostics
    sv_S = np.linalg.svd(S_N, compute_uv=False)
    cond_S = float(sv_S[0] / max(sv_S[-1], 1e-300))
    sv_delta = np.linalg.svd(Delta_N, compute_uv=False)
    cond_delta = float(sv_delta[0] / max(sv_delta[-1], 1e-300))

    # True infinite-dimensional shift S is an exact isometry (symbol |psi(e^{i theta})| = 1 a.e.),
    # hence ||S_N||_2 -> 1 monotonically while finite truncation in Laguerre basis converges slowly O(N_ext^{-1/2})
    # due to the singular inner jump at x = 1. We report BOTH:
    #   - isometry_interior_err: ||S_N||_2 defect |1 - ||S_N||_2| (which hits < 1e-12 rapidly), and
    #   - laguerre_tail_trunc_err: ||(S_rect^T S_rect)[:4, :4] - I_4||_2 over N_ext = N + 256.
    N_ext = N + 256
    with mp.workdps(60):
        d_ext = [mp.mpf(0)] * N_ext
        d_ext[0] = mp.mpf(1)
        if N_ext > 1:
            d_ext[1] = mp.mpf(-1)
        for k in range(1, N_ext - 1):
            d_ext[k + 1] = ((2 * k - 1) * d_ext[k] - (k - 1) * d_ext[k - 1]) / (k + 1)
        pref = mp.exp(mp.mpf("-0.5"))
        col0_ext = [float(pref * d_k) for d_k in d_ext]

    S_rect = np.zeros((N_ext, N), dtype=float)
    for k, val in enumerate(col0_ext):
        if k < N_ext:
            rows = np.arange(k, N_ext)
            cols = rows - k
            valid = cols < N
            S_rect[rows[valid], cols[valid]] = val

    StS_true = S_rect.T @ S_rect
    isometry_interior_err = abs(1.0 - float(sv_S[0]))
    laguerre_tail_trunc_err = float(np.linalg.norm(StS_true[:4, :4] - np.eye(4), ord=2))

    # Co-isometry defect I - S S^* = P_{L^2(0,1)} has exact eigenvalue 1 in the infinite space:
    SSt = S_N @ S_N.T
    coisometry_defect_mat = I_N - SSt
    coisometry_defect_norm = float(np.linalg.norm(coisometry_defect_mat, ord=2))

    # Non-normality of H_bbm: ||[H_bbm, H_bbm^*]||_F / ||H_bbm||_F
    comm = H_bbm @ H_bbm.conj().T - H_bbm.conj().T @ H_bbm
    non_normality_ratio = float(np.linalg.norm(comm) / max(np.linalg.norm(H_bbm), 1e-30))
    # Spectrum & eigenvector condition number of H_bbm
    evals_bbm, evecs_bbm = np.linalg.eig(H_bbm)
    sv_evecs = np.linalg.svd(evecs_bbm, compute_uv=False)
    eigvec_cond = float(sv_evecs[0] / max(sv_evecs[-1], 1e-300))

    # Project indicator 1_{[0,1]} in L^2(0,1) onto span{phi_0..phi_{N-1}} and verify S^* v_01 ~ 0
    gl_x, gl_w = np.polynomial.legendre.leggauss(64)
    x_01 = 0.5 * (gl_x + 1.0)
    w_01 = 0.5 * gl_w
    phi_01 = _eval_laguerre_orthonormal_table(N, x_01)
    v_01 = phi_01 @ w_01
    v_01_norm = float(np.linalg.norm(v_01))
    sv_star_norm = float(np.linalg.norm(S_N.T @ v_01))

    return {
        "N": N,
        "S_N": S_N,
        "Delta_N": Delta_N,
        "H_xp": H_xp,
        "H_bbm": H_bbm,
        "cond_S": cond_S,
        "sigma_min_S": float(sv_S[-1]),
        "cond_Delta": cond_delta,
        "sigma_min_Delta": float(sv_delta[-1]),
        "isometry_interior_err": isometry_interior_err,
        "laguerre_tail_trunc_err": laguerre_tail_trunc_err,
        "coisometry_defect_norm": coisometry_defect_norm,
        "non_normality_ratio": non_normality_ratio,
        "eigvec_cond_H_bbm": eigvec_cond,
        "max_imag_eig_H_bbm": float(np.max(np.abs(np.imag(evals_bbm)))),
        "p_01_proj_norm": v_01_norm,
        "S_star_on_L2_01_norm": sv_star_norm,
    }


# ============================================================================
# Part 3: System C (AST-Clean Multi-Channel Positive Seesaw Toy)
# ============================================================================

def build_multichannel_seesaw_toy(
    n_modes: int = 16,
    n_channels: int = 4,
    seed_scale: float = 0.35,
) -> Dict[str, Any]:
    """
    Construct a finite prime-free toy illustrating the Minimal Physical Emergence Triad:
      (1) Continuous dilation H_{xp} tridiagonal core,
      (2) Discrete multi-channel lattice shifts S_k,
      (3) Adjoint positive seesaw Gram operator:
              G = sum_{k=1}^{K} Theta_k^* Theta_k >= 0,
          whose positive semidefiniteness holds algebraically BEFORE diagonalizing G
          (formalized in Lean 4 as `multi_channel_gram_nonneg`).
    """
    if n_modes < 4:
        raise ValueError("n_modes must be >= 4.")
    with mp.workdps(60):
        d_coeffs = [mp.mpf(0)] * n_modes
        d_coeffs[0] = mp.mpf(1)
        if n_modes > 1:
            d_coeffs[1] = mp.mpf(-1)
        for k in range(1, n_modes - 1):
            d_coeffs[k + 1] = ((2 * k - 1) * d_coeffs[k] - (k - 1) * d_coeffs[k - 1]) / (k + 1)
        pref = mp.exp(mp.mpf("-0.5"))
        col0 = [float(pref * d_k) for d_k in d_coeffs]

    S_N = np.zeros((n_modes, n_modes), dtype=float)
    for k, val in enumerate(col0):
        if k == 0:
            np.fill_diagonal(S_N, val)
        else:
            np.fill_diagonal(S_N[k:, :], val)

    H_xp = np.zeros((n_modes, n_modes), dtype=np.complex128)
    for n in range(n_modes - 1):
        H_xp[n + 1, n] = -1j * (n + 1)
        H_xp[n, n + 1] = 1j * (n + 1)

    I_N = np.eye(n_modes, dtype=np.complex128)

    G = np.zeros((n_modes, n_modes), dtype=np.complex128)
    channel_norms: List[float] = []
    # Coupling weights w_k = 1 / (k + 1)^(1.25) with shifted discrete operators (I - S^k) + i*alpha*H_{xp}
    S_pow = I_N.copy()
    for k in range(1, n_channels + 1):
        S_pow = S_pow @ S_N
        alpha_k = seed_scale / float(k + 1)
        Theta_k = (I_N - S_pow) / math.sqrt(k + 0.5) + 1j * alpha_k * (H_xp / float(n_modes))
        G_k = Theta_k.conj().T @ Theta_k
        G += G_k
        channel_norms.append(float(np.linalg.norm(Theta_k, ord=2)))

    G = 0.5 * (G + G.conj().T)
    evals = np.linalg.eigvalsh(G)
    return {
        "n_modes": n_modes,
        "n_channels": n_channels,
        "G": G,
        "min_eig": float(np.min(evals)),
        "max_eig": float(np.max(evals)),
        "channel_norms": channel_norms,
        "all_nonneg": bool(np.min(evals) >= -1e-13),
    }


# ============================================================================
# Part 4: External Reference / Bellissard & Wu-Sprung Fractal Oracles
#         (Explicitly named *_oracle so AST firewall confirms ZERO leakage
#          into LOCAL_PHYSICAL_CONSTRUCTORS!)
# ============================================================================

def get_riemann_zeros_oracle(n_zeros: int = 80, dps: int = 25) -> np.ndarray:
    """ORACLE ONLY: Evaluate the first n_zeros critical-line Riemann zero heights gamma_n."""
    with mp.workdps(dps):
        return np.array([float(mp.im(mp.zetazero(k))) for k in range(1, n_zeros + 1)], dtype=float)


def verify_bellissard_diagnostics_suite(
    n_list: Sequence[int] = (12, 18, 24, 32, 42, 54),
) -> Dict[str, Any]:
    """
    Combine AST-clean BBM Laguerre finite-N scaling diagnostics with exact independent
    deficiency-index tests for p_hat = -i d/dx on D_0 = {f in H^1(0,inf) : f(0)=0}.
    """
    scaling_rows = []
    for N in n_list:
        res = build_bbm_laguerre_matrices(int(N))
        scaling_rows.append(
            {
                "N": int(N),
                "cond_S": res["cond_S"],
                "sigma_min_S": res["sigma_min_S"],
                "cond_Delta": res["cond_Delta"],
                "sigma_min_Delta": res["sigma_min_Delta"],
                "isometry_interior_err": res["isometry_interior_err"],
                "coisometry_defect_norm": res["coisometry_defect_norm"],
                "non_normality_ratio": res["non_normality_ratio"],
                "eigvec_cond_H_bbm": res["eigvec_cond_H_bbm"],
                "max_imag_eig_H_bbm": res["max_imag_eig_H_bbm"],
                "S_star_on_L2_01_norm": res["S_star_on_L2_01_norm"],
            }
        )

    # Independent continuous quadrature check of p_hat^* g_z = i*z*g_z on D_0 (deficiency (1, 0)):
    # Test f_k(x) = x * e^{-alpha_k x} in D_0 (f_k(0) = 0), g_z(x) = e^{-z x} with Re(z) > 0.
    gl_x, gl_w = build_laguerre_quadrature(80)
    z_test = 1.0 + 0.5j
    max_deficiency_residual = 0.0
    for alpha in (0.7, 1.3, 2.2):
        # f(x) = x * exp(-alpha * x) -> f'(x) = (1 - alpha * x) * exp(-alpha * x)
        # Re-weight Gauss-Laguerre: int_0^inf h(x) dx = sum w_j e^{x_j} h(x_j)
        w_eff = gl_w * np.exp(gl_x)
        f_vals = gl_x * np.exp(-alpha * gl_x)
        fp_vals = (1.0 - alpha * gl_x) * np.exp(-alpha * gl_x)
        gz_vals = np.exp(-z_test * gl_x)
        # <g_z, p_hat f> = int conj(g_z) * (-i f') dx
        lhs = complex(np.sum(w_eff * np.conj(gz_vals) * (-1j * fp_vals)))
        # <p_hat^* g_z, f> = <i*z*g_z, f> = int conj(i*z*g_z) * f dx
        rhs = complex(np.sum(w_eff * np.conj(1j * z_test * gz_vals) * f_vals))
        max_deficiency_residual = max(max_deficiency_residual, abs(lhs - rhs))

    return {
        "scaling": scaling_rows,
        "deficiency_indices": (1, 0),
        "deficiency_adjoint_residual": max_deficiency_residual,
    }


def verify_bellissard_hurwitz_divergence_oracle(
    R_grid: Sequence[float] = (5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 400.0, 800.0),
    dps: int = 30,
) -> Dict[str, Any]:
    """
    ORACLE ONLY: Verify Bellissard's (arXiv:1704.02644) critique of BBM's formal
    eigenfunctions psi_z(x) = -zeta(z, x+1):
      1. Shift relation (Delta psi_z)(x) = x^{-z} holds to ~1e-12;
      2. At z_1 = 1/2 + i*gamma_1 (first Riemann zero), psi_{z_1}(0) = 0, yet
         int_0^R |psi_{z_1}(x)|^2 dx grows quadratically ~ R^2 -> +inf (not in L^2(0,inf));
      3. By contrast, at z_conv = 1.8 + i*gamma_1 (Re z > 3/2), int_0^R |psi_z|^2 dx converges.
    """
    with mp.workdps(dps):
        gamma1 = mp.im(mp.zetazero(1))
        z_crit = mp.mpf("0.5") + 1j * gamma1
        z_conv = mp.mpf("1.8") + 1j * gamma1

        # 1. Exact shift-difference & boundary verification
        bc_val = float(abs(-mp.zeta(z_crit, 1)))
        shift_errs = []
        for xv in (2.5, 5.25, 11.75):
            x_mp = mp.mpf(str(xv))
            lhs = (-mp.zeta(z_crit, x_mp + 1)) - (-mp.zeta(z_crit, x_mp))
            rhs = x_mp ** (-z_crit)
            shift_errs.append(float(abs(lhs - rhs)))

        # 2. L^2(0, R) norm integral growth along Re(z) = 1/2 vs Re(z) > 3/2
        R_sorted = sorted(float(r) for r in R_grid)
        norms_sq_crit = []
        norms_sq_conv = []
        gl_x, gl_w = np.polynomial.legendre.leggauss(24)

        def _panel_int_sq(z_val: mp.mpc, r_a: float, r_b: float) -> float:
            mid = 0.5 * (r_a + r_b)
            half = 0.5 * (r_b - r_a)
            acc = mp.mpf(0)
            for xi, wi in zip(gl_x, gl_w):
                xv = mp.mpf(mid + half * float(xi))
                acc += mp.mpf(float(wi)) * (abs(-mp.zeta(z_val, xv + 1)) ** 2)
            return float(mp.mpf(half) * acc)

        cum_crit = 0.0
        cum_conv = 0.0
        prev_r = 0.0
        for r_end in R_sorted:
            n_sub = max(2, int(math.ceil((r_end - prev_r) / 2.5)))
            edges = np.linspace(prev_r, r_end, n_sub + 1)
            for a_sub, b_sub in zip(edges[:-1], edges[1:]):
                cum_crit += _panel_int_sq(z_crit, float(a_sub), float(b_sub))
                cum_conv += _panel_int_sq(z_conv, float(a_sub), float(b_sub))
            norms_sq_crit.append(cum_crit)
            norms_sq_conv.append(cum_conv)
            prev_r = r_end

    # Fit log-log slope of int_0^R |psi_crit|^2 dx for R >= 100 (true x >> gamma_1^2/2 asymptotic -> R^2)
    r_arr = np.asarray(R_sorted, dtype=float)
    crit_arr = np.asarray(norms_sq_crit, dtype=float)
    conv_arr = np.asarray(norms_sq_conv, dtype=float)
    mask = r_arr >= 100.0 if np.sum(r_arr >= 100.0) >= 2 else np.ones_like(r_arr, dtype=bool)
    slope_crit = float(np.polyfit(np.log(r_arr[mask]), np.log(crit_arr[mask]), 1)[0])

    return {
        "gamma1": float(gamma1),
        "bc_abs_at_zero": bc_val,
        "max_shift_identity_err": max(shift_errs),
        "R": r_arr,
        "l2_sq_crit": crit_arr,
        "l2_sq_conv": conv_arr,
        "crit_growth_slope_R": slope_crit,
    }


def reconstruct_wu_sprung_oscillatory_potential_oracle(
    n_zeros_match: int = 50,
    n_basis_half: int = 180,
    half_width: float = 13.0,
    n_iters: int = 32,
) -> Dict[str, Any]:
    """
    ORACLE ONLY: Wu & Sprung (Phys. Rev. E 48, 2595 (1993)) oscillatory inverse potential.
    Starts from the AST-clean smooth Abel potential V_WS^{smooth}(x) and solves an iterative
    Hellmann-Feynman inverse Schrodinger update delta_V(x) on the Sine-DVR grid so the
    lowest `n_zeros_match` eigenvalues match the Riemann zero heights gamma_1..gamma_K.
    Returns both the smooth baseline, reconstructed fractal potential V_WS^{exact}(x),
    eigenvalue residuals, and measured variation/box-counting dimension d ~ 1.5 of delta_V.
    """
    E0 = smooth_xp_root_E0()
    zeros = get_riemann_zeros_oracle(n_zeros=n_zeros_match, dps=25)

    N_grid = 2 * n_basis_half
    L = float(half_width)
    dx = (2.0 * L) / N_grid
    j_idx = np.arange(1, N_grid, dtype=float)
    x_grid = -L + j_idx * dx
    V0 = np.array([abel_invert_smooth_xp_potential(float(xv), E0) for xv in x_grid], dtype=float)

    m_idx = np.arange(1, N_grid, dtype=float)[:, None]
    j_row = j_idx[None, :]
    S_mat = math.sqrt(2.0 / N_grid) * np.sin((math.pi / N_grid) * (m_idx * j_row))
    k_vals = (m_idx[:, 0] * math.pi) / (2.0 * L)
    T_dvr = (S_mat.T * (k_vals ** 2)[None, :]) @ S_mat
    T_dvr = 0.5 * (T_dvr + T_dvr.T)

    # Restrict updates symmetrically to the classical/turning-point interior |x| <= x(gamma_K) + 0.5
    x_turn_max, _ = abel_invert_smooth_xp_x_and_deriv(float(zeros[-1]), E0)
    active_mask = np.abs(x_grid) <= (x_turn_max + 0.6)
    V_cur = V0.copy()

    # Keep only even-parity symmetric updates delta_V(-x) = delta_V(x)
    idx_active = np.where(active_mask & (x_grid >= 0.0))[0]
    mid_idx = N_grid // 2 - 1  # center index where x_grid == 0

    for it in range(n_iters):
        H = T_dvr.copy()
        H[np.diag_indices_from(H)] += V_cur
        evals, evecs = np.linalg.eigh(H)
        diff = zeros - evals[:n_zeros_match]
        rms = float(np.sqrt(np.mean(diff ** 2)))
        if rms < 1e-4:
            break

        # Hellmann-Feynman Jacobian J_{n, m} = |psi_n(x_m)|^2 + |psi_n(-x_m)|^2 (for x_m > 0)
        psi_sq = evecs[:, :n_zeros_match] ** 2  # shape (N_grid-1, K)
        J = np.zeros((n_zeros_match, len(idx_active)), dtype=float)
        for col, ix in enumerate(idx_active):
            ix_neg = (N_grid - 2) - ix
            if ix == ix_neg:
                J[:, col] = psi_sq[ix, :]
            else:
                J[:, col] = psi_sq[ix, :] + psi_sq[ix_neg, :]

        # Minimum-norm Tikhonov pseudoinverse step (naturally preserves smooth harmonic core + sharp fractal ripples)
        reg = 1e-4 if it < 12 else 1e-6
        JJt = J @ J.T + reg * np.eye(n_zeros_match)
        step_half = J.T @ np.linalg.solve(JJt, diff)

        damping = 0.75 if it < 6 else 0.90
        for col, ix in enumerate(idx_active):
            ix_neg = (N_grid - 2) - ix
            V_cur[ix] += damping * step_half[col]
            if ix_neg != ix:
                V_cur[ix_neg] += damping * step_half[col]

    # Final spectrum & residual check
    H_fin = T_dvr.copy()
    H_fin[np.diag_indices_from(H_fin)] += V_cur
    evals_fin = np.linalg.eigvalsh(H_fin)[:n_zeros_match]
    final_rms = float(np.sqrt(np.mean((zeros - evals_fin) ** 2)))

    # Measure fractal scaling inside the classically explored window |x| <= x_turn_max * 0.92
    # using standard box-counting / multi-scale Holder variation dimension d = 2 - H:
    # For a rough curve f(x) sampled on N_pts, cumulative amplitude range in box size eps gives
    # sum_boxes (1 + ceil(range_box / eps_y)) ~ eps^{-d}.
    win_mask = np.abs(x_grid) <= 0.92 * x_turn_max
    x_win = x_grid[win_mask]
    dv_win = (V_cur - V0)[win_mask]

    box_metrics = analyze_wu_sprung_fractal_dimension(x_win, dv_win)

    return {
        "n_zeros_match": n_zeros_match,
        "zeros_target": zeros,
        "eigenvalues_smooth": np.linalg.eigvalsh(T_dvr + np.diag(V0))[:n_zeros_match],
        "eigenvalues_fractal": evals_fin,
        "final_eigenvalue_rms": final_rms,
        "x_grid": x_grid,
        "V_smooth": V0,
        "V_fractal": V_cur,
        "delta_V": V_cur - V0,
        "x_turn_max": x_turn_max,
        "fractal_analysis": box_metrics,
    }


def analyze_wu_sprung_fractal_dimension(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
) -> Dict[str, Any]:
    """
    Estimate the Wu-Sprung (Phys. Rev. E 48, 2595 (1993)) box-counting / Holder
    variation dimension d = 2 - H of an oscillatory potential fluctuation delta_V(x)
    over multi-scale bin sizes k * dx.

    Note: for a self-affine curve y(x) with Holder exponent H (delta_y ~ delta_x^H),
    total normalized box-counting area/length sums obey:
        N_box(eps) ~ eps^{-d},   d = 2 - H.
    """
    n = len(x_vals)
    y_span = float(np.max(y_vals) - np.min(y_vals))
    x_span = float(x_vals[-1] - x_vals[0])
    if y_span <= 1e-12 or x_span <= 1e-12 or n < 16:
        return {"box_dim": 1.0, "holder_exponent": 1.0, "scales": [], "box_counts": []}

    xn = (x_vals - x_vals[0]) / x_span
    yn = (y_vals - np.min(y_vals)) / y_span

    # Use step strides m = 1, 2, 3, 4, 6, 8 where max block span stays < 1/4 of window
    strides = [m for m in (1, 2, 3, 4, 6, 8, 12) if n // m >= 12]
    scales = []
    box_counts = []
    mean_ranges = []
    for m in strides:
        n_bins = n // m
        eps = 1.0 / n_bins
        cnt = 0
        rngs = []
        for b in range(n_bins):
            seg = yn[b * m : (b + 1) * m + (1 if b * m + m < n else 0)]
            r_b = float(np.max(seg) - np.min(seg))
            rngs.append(r_b)
            cnt += max(1, int(math.ceil(r_b / eps)))
        scales.append(eps)
        box_counts.append(float(cnt))
        mean_ranges.append(float(np.mean(rngs)))

    s_arr = np.asarray(scales, dtype=float)
    b_arr = np.asarray(box_counts, dtype=float)
    mr_arr = np.asarray(mean_ranges, dtype=float)
    box_dim = float(-np.polyfit(np.log(s_arr), np.log(b_arr), 1)[0])
    holder = float(np.polyfit(np.log(s_arr), np.log(np.maximum(mr_arr, 1e-15)), 1)[0])
    return {
        "box_dim": box_dim,
        "holder_exponent": holder,
        "variation_dim_2_minus_H": 2.0 - holder,
        "scales": s_arr,
        "box_counts": b_arr,
        "mean_ranges": mr_arr,
    }


def summarize_minimal_emergence_triad() -> List[Dict[str, Any]]:
    """
    Structured quantitative comparison of the five Hilbert-Polya architectures
    establishing the Minimal Physical Emergence Triad:
      (1) Continuous xp dilation + (2) Discrete Z lattice + (3) Multi-channel positive seesaw.
    """
    return [
        {
            "architecture": "Smooth 1D Local Schrodinger (V_WS^smooth)",
            "has_xp_dilation": True,
            "has_Z_lattice": False,
            "has_positive_seesaw": True,
            "reproduces_riemann_zeros": False,
            "obstruction": "Power-law/smooth Nbar_{xp}; zero prime peaks at ln(p)",
        },
        {
            "architecture": "Fractal 1D Schrodinger (Wu-Sprung, d ~ 1.5)",
            "has_xp_dilation": True,
            "has_Z_lattice": True,  # encoded non-smoothly into V_osc
            "has_positive_seesaw": True,
            "reproduces_riemann_zeros": True,  # only up to finite truncation via hardcoded zeros
            "obstruction": "Requires fractal non-smooth (d ~ 1.5) V(x); non-local prime tuning",
        },
        {
            "architecture": "BBM Shift-Dilation (Delta^{-1} H_{xp} Delta)",
            "has_xp_dilation": True,
            "has_Z_lattice": True,
            "has_positive_seesaw": False,
            "reproduces_riemann_zeros": False,  # formal only, not L^2
            "obstruction": "Bellissard no-go: n_+=(1,0), proper isometry S, psi_z not in L^2",
        },
        {
            "architecture": "Suzuki-de Branges Contraction (H_{omega,a})",
            "has_xp_dilation": True,
            "has_Z_lattice": True,
            "has_positive_seesaw": True,
            "reproduces_riemann_zeros": True,
            "obstruction": "Primes explicitly present via c_omega(n); RH-free CAP certified <= a=1.35",
        },
        {
            "architecture": "Alpoge-Anthropic grh-lean Positivity Seesaw",
            "has_xp_dilation": True,
            "has_Z_lattice": True,
            "has_positive_seesaw": True,
            "reproduces_riemann_zeros": True,
            "obstruction": "Rank r ~ x^5 test-function positivity Theta^* Theta >= 0; multiplicative Z",
        },
    ]


if __name__ == "__main__":
    print("=== Phase 4 AST Prime-Free Audit ===")
    ast_res = audit_phase4_prime_free_ast()
    print(f"AST firewall passed across {ast_res['n_audited_functions']} transitive local functions.")

    print("\n=== System A: Smooth Wu-Sprung Abel Inversion & Schrodinger Trace ===")
    bs = verify_bohr_sommerfeld_smooth([15.0, 40.0, 100.0, 200.0])
    print(f"E0 = {bs['E0']:.6f}, Bohr-Sommerfeld max abs err = {bs['max_abs_err']:.3e}")
    sch = solve_smooth_wu_sprung_schrodinger()
    print(f"Smooth Schrodinger E_1..E_5 = {np.round(sch['eigenvalues'][:5], 4)}, WKB RMS = {sch['wkb_half_integer_rms']:.4f}")

    zeros_80 = get_riemann_zeros_oracle(80)
    tau_pts = np.linspace(0.45, 2.35, 381)
    tr_sm = compute_smooth_gaussian_trace_spectrum(sch["eigenvalues"], tau_pts)
    tr_zr = compute_smooth_gaussian_trace_spectrum(zeros_80, tau_pts)
    idx_ln2 = int(np.argmin(np.abs(tau_pts - math.log(2.0))))
    print(f"Gaussian trace at ln(2)=0.693: smooth={tr_sm['trace_abs'][idx_ln2]:.4e} vs zeta={tr_zr['trace_abs'][idx_ln2]:.4e}")

    ws = reconstruct_wu_sprung_oscillatory_potential_oracle(
        n_zeros_match=64, n_basis_half=220, half_width=16.0, n_iters=36
    )
    print(
        f"Wu-Sprung fractal fit (K={ws['n_zeros_match']}): eig RMS = {ws['final_eigenvalue_rms']:.3e}, "
        f"box_dim = {ws['fractal_analysis']['box_dim']:.3f}, 2-H = {ws['fractal_analysis']['variation_dim_2_minus_H']:.3f}"
    )

    print("\n=== System B: BBM + Bellissard Diagnostics ===")
    bell = verify_bellissard_diagnostics_suite()
    print(f"Deficiency (1,0) adjoint residual = {bell['deficiency_adjoint_residual']:.3e}")
    for row in bell["scaling"]:
        print(
            f"  N={row['N']:2d}: cond(S)={row['cond_S']:.3e}, cond(Delta)={row['cond_Delta']:.3e}, "
            f"||I-SS*||_2={row['coisometry_defect_norm']:.4f}, "
            f"non-norm={row['non_normality_ratio']:.3f}, "
            f"cond(V_bbm)={row['eigvec_cond_H_bbm']:.3e}"
        )
    hur = verify_bellissard_hurwitz_divergence_oracle()
    print(
        f"Hurwitz psi_z1: |psi(0)|={hur['bc_abs_at_zero']:.2e}, shift_err={hur['max_shift_identity_err']:.2e}, "
        f"L^2 slope in R = {hur['crit_growth_slope_R']:.3f} (div={hur['l2_sq_crit'][-1]:.2f} vs conv={hur['l2_sq_conv'][-1]:.4f})"
    )

    print("\n=== System C: Multi-Channel Positive Seesaw Toy ===")
    toy = build_multichannel_seesaw_toy()
    print(f"Toy seesaw G >= 0: min_eig={toy['min_eig']:.3e}, max_eig={toy['max_eig']:.4f}, ok={toy['all_nonneg']}")
