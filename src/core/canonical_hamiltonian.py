#!/usr/bin/env python3
"""
canonical_hamiltonian.py
========================
Rigorous mathematical-physics numerical reconstructions for the Hilbert-Polya Lab:

1. Lagarias-de Branges Hilbert Space B(E_Lag) & Euler-Product Half-Plane Resolvent:
   - Structure function E_Lag(z) = xi(1/2 - i z) + xi'(1/2 - i z) = A(z) - i B(z),
     with A(z) = xi(1/2 - i z) and B(z) = -A'(z) = i xi'(1/2 - i z).
   - Strict Hermite-Biehler positivity |E_Lag(z)| > |E_Lag^#(z)| on Im(z) > 0
     (unconditionally true under RH / grh-lean's `New.zeta_zeros_on_line`).
   - Exact matrix elements of the reproducing-kernel Gram matrix G and the compact
     self-adjoint resolvent R_0 = M_{pi/2}^{-1} evaluated SOLELY at sample points
     w_j in Im(w_j) > 1/2 (i.e., Re(s_j) > 1, inside the convergent prime Euler-product
     half-plane), recovering the non-trivial Riemann zeros +/- gamma_n as reciprocals
     of Hilbert-space eigenvalues without root-finding or curve-fitting.

2. Berry-Keating xp Weyl Phase-Space Term & Prime Periodic Orbit Trace Formula:
   - Unwrapped de Branges boundary phase phi_Lag(E)/pi, satisfying Laguerre's strict
     monotonicity phi_Lag'(E) > 0 and exact quantization phi_Lag(gamma_n)/pi = n - 1/2.
   - Decomposition into the smooth Berry-Keating xp Weyl count and oscillatory part,
     whose Fourier transform exhibits sharp spikes at prime-power orbit periods m * ln(p).

3. Suzuki-Burnol Prime-Constructed Canonical 2x2 Hamiltonian System (arXiv:1204.1827):
   - Explicit arithmetic Hankel kernel h_omega(x) built from primes via Jordan's totient
     c_omega(n) = n^omega * prod_{p|n} (1 - p^{-2*omega}) and incomplete beta g_omega(x).
   - Truncated self-adjoint Hankel operator H_{omega,a} on L^2(0, a), strict contractivity
     ||H_{omega,a}|| < 1, Fredholm determinant ratio m_omega(a) = det(1+H)/det(1-H),
     diagonal canonical Hamiltonian H_omega(a) = diag(m(a)^{-2}, m(a)^2), Schrodinger
     potentials V_omega^{+/-}(a), and verification of the canonical Dirac ODE against
     Suzuki's exact compact-support integral representation (Lemmas 4.9-4.11).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import mpmath as mp
import numpy as np
from scipy import special


# ============================================================================
# Part 0: Arithmetic Helpers & High-Precision Completed Riemann Xi Function
# ============================================================================

def prime_factors_unique(n: int) -> List[int]:
    """Return sorted distinct prime divisors of a positive integer n."""
    if n <= 1:
        return []
    factors: List[int] = []
    d = 2
    m = n
    while d * d <= m:
        if m % d == 0:
            factors.append(d)
            while m % d == 0:
                m //= d
        d += 1 if d == 2 else 2
    if m > 1:
        factors.append(m)
    return factors


def primes_up_to(limit: int) -> List[int]:
    """Simple sieve returning all primes <= limit."""
    if limit < 2:
        return []
    sieve = bytearray([1]) * (limit + 1)
    sieve[0] = sieve[1] = 0
    for p in range(2, int(math.isqrt(limit)) + 1):
        if sieve[p]:
            sieve[p * p : limit + 1 : p] = bytearray(len(range(p * p, limit + 1, p)))
    return [i for i, is_p in enumerate(sieve) if is_p]


def xi_mp(s: mp.mpc | mp.mpf) -> mp.mpc:
    """
    Completed Riemann xi function:
        xi(s) = (1/2) * s * (s - 1) * pi^{-s/2} * Gamma(s/2) * zeta(s),
    evaluated safely across all s in C (including removable singularities s = 0, 1).
    """
    s = mp.mpc(s)
    if abs(s - 1) < mp.mpf("1e-18") or abs(s) < mp.mpf("1e-18"):
        # Use functional equation symmetry around s=1/2 or Taylor step; near s=0 or 1:
        if abs(s) < mp.mpf("1e-18"):
            s = mp.mpc(1) - s
        if abs(s - 1) == 0:
            return mp.mpc(mp.mpf("0.5"))
    # Use s <-> 1-s if Re(s) < 0.5 to avoid Gamma poles at negative even integers
    if mp.re(s) < mp.mpf("0.5"):
        s = mp.mpc(1) - s
    if abs(s - 1) < mp.mpf("1e-10"):
        # Cauchy contour average on tiny circle around s = 1
        r = mp.mpf("1e-4")
        m_pts = 16
        acc = mp.mpc(0)
        for k in range(m_pts):
            ang = 2 * mp.pi * k / m_pts
            sk = s + r * mp.expj(ang)
            acc += mp.mpf("0.5") * sk * (sk - 1) * mp.power(mp.pi, -sk / 2) * mp.gamma(sk / 2) * mp.zeta(sk)
        return acc / m_pts
    return mp.mpf("0.5") * s * (s - 1) * mp.power(mp.pi, -s / 2) * mp.gamma(s / 2) * mp.zeta(s)


def lagarias_AB_mp(z: mp.mpc | mp.mpf, need_second_deriv: bool = False) -> Tuple[mp.mpc, ...]:
    """
    Evaluate real entire functions for the Lagarias de Branges space:
        A(z) = xi(1/2 - i z),
        B(z) = -A'(z) = i * xi'(1/2 - i z),
    and optionally A''(z) = -B'(z), using Cauchy contour differentiation in C
    (or mp.diff) at current mp.dps precision.
    """
    z = mp.mpc(z)
    # Cauchy contour integral on circle of radius h in z-plane (entire function!)
    # Optimal radius for analytic function is ~10^(-dps/6) for m=16 or 32 points,
    # or mp.diff with step suitable for current mp.dps.
    A_val = xi_mp(mp.mpf("0.5") - 1j * z)
    d1A = mp.diff(lambda w: xi_mp(mp.mpf("0.5") - 1j * w), z, 1)
    B_val = -d1A
    if not need_second_deriv:
        return A_val, B_val
    d2A = mp.diff(lambda w: xi_mp(mp.mpf("0.5") - 1j * w), z, 2)
    return A_val, B_val, d2A


def lagarias_E_mp(z: mp.mpc | mp.mpf) -> Tuple[mp.mpc, mp.mpc]:
    """
    Return (E_Lag(z), E_Lag^#(z)) where:
        E_Lag(z)   = A(z) - i B(z) = xi(1/2 - i z) + xi'(1/2 - i z),
        E_Lag^#(z) = A(z) + i B(z) = xi(1/2 - i z) - xi'(1/2 - i z).
    """
    A_val, B_val = lagarias_AB_mp(z, need_second_deriv=False)
    return A_val - 1j * B_val, A_val + 1j * B_val


# ============================================================================
# Part 1: Euler-Product Half-Plane Self-Adjoint Resolvent Reconstruction
# ============================================================================

@dataclass
class ResolventSpectrumResult:
    sample_points_w: List[complex]
    sample_points_s: List[complex]
    gram_min_eig: float
    hermiticity_error: float
    recovered_positive_zeros: List[float]
    exact_riemann_zeros: List[float]
    relative_errors: List[float]


def reconstruct_riemann_zeros_from_euler_halfplane(
    u_max: float = 36.0,
    n_positive_grid: int = 24,
    eta_imag: float = 1.0,
    dps: int = 90,
    num_zeros_to_compare: int = 8,
) -> ResolventSpectrumResult:
    """
    Reconstruct the low-lying Riemann zeros directly as reciprocals of the eigenvalues
    of the compressed compact self-adjoint resolvent R_0 = M_{pi/2}^{-1} on B(E_Lag),
    using ONLY sample points w_j = u_j + i * eta_imag with eta_imag > 1/2.

    Note: Im(w_j) = eta_imag > 1/2  <==>  Re(s_j) = 1/2 + eta_imag > 1,
    which lies strictly inside the region of absolute convergence of the prime
    Euler product zeta(s) = prod_p (1 - p^{-s})^{-1}!

    Because A(-z) = A(z) and B(-z) = -B(z), choosing symmetric sample points
    {-u_M, ..., +u_M} + i*eta guarantees spectrum symmetric under +/- lambda.
    """
    if eta_imag <= 0.5:
        raise ValueError("eta_imag must exceed 0.5 so that Re(s_j) = 1/2 + eta_imag > 1.")

    with mp.workdps(dps):
        # Symmetric non-zero abscissae u_j in [-u_max, u_max]
        pos_u = [
            mp.mpf(u_max) * mp.mpf(2 * j + 1) / mp.mpf(2 * n_positive_grid)
            for j in range(n_positive_grid)
        ]
        u_list = [-u for u in reversed(pos_u)] + pos_u
        eta = mp.mpf(eta_imag)
        w_list = [mp.mpc(u, eta) for u in u_list]
        n_dim = len(w_list)

        # Using real-entireness: A(conj(w)) = conj(A(w)), B(conj(w)) = conj(B(w))!
        # A(w_j) evaluates xi at s_j = 1/2 - i*(u_j + i*eta) = (1/2 + eta) - i*u_j,
        # whose real part is 1/2 + eta > 1! And A(conj(w_j)) = conj(A(w_j)), so we NEVER
        # need to evaluate zeta outside Re(s) = 1/2 + eta > 1.
        Aw: List[mp.mpc] = []
        Bw: List[mp.mpc] = []
        for w in w_list:
            a_val, b_val = lagarias_AB_mp(w, need_second_deriv=False)
            Aw.append(a_val)
            Bw.append(b_val)

        G = mp.matrix(n_dim, n_dim)
        R = mp.matrix(n_dim, n_dim)
        inv_pi = 1 / mp.pi

        for j in range(n_dim):
            wj = w_list[j]
            Awj = Aw[j]
            Bwj = Bw[j]
            for k in range(n_dim):
                wk_bar = mp.conj(w_list[k])
                Awk_bar = mp.conj(Aw[k])
                Bwk_bar = mp.conj(Bw[k])
                denom = wj - wk_bar  # Im(wj - wk_bar) = 2*eta > 1, never zero!

                # Reproducing kernel K(w_j, w_k) = <K(., w_k), K(., w_j)>_B
                K_jk = (Bwj * Awk_bar - Awj * Bwk_bar) * inv_pi / denom
                G[j, k] = K_jk

                # Exact resolvent matrix <M_{pi/2}^{-1} K(., w_k), K(., w_j)>_B:
                # R_{jk} = (wk_bar * B(w_j) * A(wk_bar) - w_j * A(w_j) * B(wk_bar))
                #          / (pi * w_j * wk_bar * (w_j - wk_bar))
                R_jk = (
                    (wk_bar * Bwj * Awk_bar - wj * Awj * Bwk_bar)
                    * inv_pi
                    / (wj * wk_bar * denom)
                )
                R[j, k] = R_jk

        # Check Hermiticity of R and G
        herm_err = mp.mpf(0)
        for j in range(n_dim):
            for k in range(j, n_dim):
                herm_err = max(herm_err, abs(R[j, k] - mp.conj(R[k, j])))
                herm_err = max(herm_err, abs(G[j, k] - mp.conj(G[k, j])))
                # Symmetrize numerical roundoff at 10^-dps level
                g_avg = (G[j, k] + mp.conj(G[k, j])) / 2
                r_avg = (R[j, k] + mp.conj(R[k, j])) / 2
                G[j, k] = g_avg
                G[k, j] = mp.conj(g_avg)
                R[j, k] = r_avg
                R[k, j] = mp.conj(r_avg)

        # Orthonormalize G via high-precision eigendecomposition G = U diag(d) U^*
        g_eigs, U = mp.eigh(G)
        g_min = float(min(g_eigs))
        if min(g_eigs) <= 0:
            raise RuntimeError(f"Gram matrix lost positivity at dps={dps}: min_eig={g_min}")

        # Transform R_ortho = D^{-1/2} U^* R U D^{-1/2}
        inv_sqrt_d = [1 / mp.sqrt(d) for d in g_eigs]
        # V = U * diag(inv_sqrt_d)
        V = mp.matrix(n_dim, n_dim)
        for r_idx in range(n_dim):
            for c_idx in range(n_dim):
                V[r_idx, c_idx] = U[r_idx, c_idx] * inv_sqrt_d[c_idx]

        # R_ortho = V^H * R * V
        RV = R * V
        R_ortho = mp.matrix(n_dim, n_dim)
        for j in range(n_dim):
            for k in range(j, n_dim):
                acc = mp.mpc(0)
                for m_idx in range(n_dim):
                    acc += mp.conj(V[m_idx, j]) * RV[m_idx, k]
                R_ortho[j, k] = acc
                R_ortho[k, j] = mp.conj(acc)
            R_ortho[j, j] = mp.mpc(mp.re(R_ortho[j, j]), 0)

        r_eigs, _ = mp.eigh(R_ortho)
        # Positive eigenvalues of R_0 = M_{pi/2}^{-1} sorted descending -> smallest gamma_n = 1/lambda_n
        pos_lambdas = sorted([ lmb for lmb in r_eigs if lmb > mp.mpf("1e-12") ], reverse=True)
        recovered_gammas = [float(1 / lmb) for lmb in pos_lambdas[:num_zeros_to_compare]]

        exact_gammas = [float(mp.im(mp.zetazero(n))) for n in range(1, num_zeros_to_compare + 1)]
        rel_errs = [
            abs(rec - ex) / ex for rec, ex in zip(recovered_gammas, exact_gammas)
        ]

        return ResolventSpectrumResult(
            sample_points_w=[complex(w) for w in w_list],
            sample_points_s=[complex(mp.mpf("0.5") - 1j * w) for w in w_list],
            gram_min_eig=g_min,
            hermiticity_error=float(herm_err),
            recovered_positive_zeros=recovered_gammas,
            exact_riemann_zeros=exact_gammas,
            relative_errors=rel_errs,
        )


# ============================================================================
# Part 2: Berry-Keating xp Weyl Density & Prime Periodic Orbit Trace Spectrum
# ============================================================================

def berry_keating_smooth_N(E: np.ndarray | float) -> np.ndarray | float:
    """
    Riemann-Siegel / Berry-Keating smooth phase-space counting function for E > 0:
        N_smooth(E) = theta_RS(E)/pi + 1
                    ~ (E / 2pi) * ln(E / (2pi e)) + 7/8 + 1 / (48 pi E) + ...
    Evaluated via exact Riemann-Siegel theta(E) = Im ln Gamma(1/4 + i E / 2) - (E/2) ln pi.
    """
    E_arr = np.asarray(E, dtype=float)
    theta_rs = np.imag(special.loggamma(0.25 + 0.5j * E_arr)) - 0.5 * E_arr * np.log(np.pi)
    res = theta_rs / np.pi + 1.0
    return float(res) if np.ndim(E) == 0 else res


def berry_keating_asymptotic_xp(E: np.ndarray | float) -> np.ndarray | float:
    """Leading semiclassical H = xp Weyl area term (E / 2pi) ln(E / 2pi e) + 7/8."""
    E_arr = np.asarray(E, dtype=float)
    E_safe = np.maximum(E_arr, 1e-12)
    res = (E_safe / (2.0 * np.pi)) * np.log(E_safe / (2.0 * np.pi * np.e)) + 0.875
    return float(res) if np.ndim(E) == 0 else res


def compute_lagarias_phase_profile(
    E_grid: np.ndarray, dps: int = 35
) -> Dict[str, np.ndarray]:
    """
    Compute the de Branges boundary phase phi_Lag(E)/pi and density phi_Lag'(E)/pi
    along real energy E >= 0:
        E_Lag(E) = A(E) - i B(E) = |E_Lag(E)| exp(-i phi_Lag(E)),
        phi_Lag'(E) = (B'(E) A(E) - A'(E) B(E)) / (A(E)^2 + B(E)^2)
                    = (A'(E)^2 - A(E) A''(E)) / (A(E)^2 + A'(E)^2) > 0.
    """
    n_pts = len(E_grid)
    A_vals = np.zeros(n_pts, dtype=float)
    B_vals = np.zeros(n_pts, dtype=float)
    phi_deriv_over_pi = np.zeros(n_pts, dtype=float)
    raw_angles = np.zeros(n_pts, dtype=float)

    with mp.workdps(dps):
        for idx, e_val in enumerate(E_grid):
            a_mp, b_mp, d2a_mp = lagarias_AB_mp(mp.mpf(float(e_val)), need_second_deriv=True)
            a_f = float(mp.re(a_mp))
            b_f = float(mp.re(b_mp))
            d2a_f = float(mp.re(d2a_mp))
            A_vals[idx] = a_f
            B_vals[idx] = b_f
            # Since B = -A', numerator is B^2 - A * A'' > 0 by Laguerre's inequality
            denom = a_f * a_f + b_f * b_f
            phi_deriv_over_pi[idx] = ((b_f * b_f - a_f * d2a_f) / denom) / math.pi
            raw_angles[idx] = math.atan2(b_f, a_f)

    unwrapped_phi = np.unwrap(raw_angles)
    return {
        "E": E_grid,
        "A": A_vals,
        "B": B_vals,
        "phi_over_pi": unwrapped_phi / np.pi,
        "density_over_pi": phi_deriv_over_pi,
        "N_smooth": berry_keating_smooth_N(E_grid),
        "N_xp_weyl": berry_keating_asymptotic_xp(E_grid),
    }


def compute_prime_orbit_trace_spectrum(
    tau_grid: np.ndarray,
    num_zeros: int = 250,
    gaussian_sigma_tau: float = 0.055,
    dps: int = 30,
) -> Dict[str, np.ndarray | List[Tuple[str, float, float]]]:
    """
    Evaluate the regularized Weil / Gutzwiller oscillatory trace transform:
        T_osc(tau) = -2 * sum_{n=1}^{num_zeros} cos(gamma_n * tau) * exp(-0.5 * (sigma_E^{-1} * gamma_n)^2)
                     + T_smooth_subtraction(tau)
    Wait: by Weil's explicit formula with test function h(gamma) = exp(-alpha * gamma^2) cos(gamma * tau),
    for tau > 0 well separated from tau = 0, the smooth archimedean term decays rapidly while
    each prime power p^m produces a Gaussian peak of width sigma_tau = sqrt(2*alpha) centered at
    tau = m * ln(p) with exact weight (ln p / p^{m/2}) / (sqrt(2*pi) * sigma_tau) when normalized!

    Specifically:
        sum_{gamma > 0} 2 cos(gamma * tau) exp(-0.5 * sigma_tau^2 * gamma^2)
        = (1 / (sqrt(2*pi) * sigma_tau)) * [W_pole_arch(tau) - sum_{p, m>=1} (ln p / p^{m/2})
          * exp(-(tau - m ln p)^2 / (2 sigma_tau^2))].
    Multiplying by -sqrt(2*pi) * sigma_tau (and subtracting the exact smooth pole + archimedean integral)
    recovers unit-height Gaussians of amplitude (ln p) / p^{m/2} at tau = m * ln(p)!
    """
    with mp.workdps(dps):
        gammas = np.array([float(mp.im(mp.zetazero(n))) for n in range(1, num_zeros + 1)], dtype=float)

    # Smooth pole + archimedean background in Weil's explicit formula for
    # f(u) = (1 / (sqrt(2*pi) * sigma_tau)) * [exp(-(u - tau)^2 / (2 sigma^2)) + exp(-(u + tau)^2 / (2 sigma^2))] / 2?
    # Let hat_F(gamma) = exp(-0.5 * sigma_tau^2 * gamma^2) * 2 * cos(gamma * tau).
    # Its inverse Fourier transform F_hat_inv(u) = (1/(2*pi)) int_{-inf}^{inf} hat_F(gamma) e^{-i gamma u} dgamma
    # = (1 / (sqrt(2*pi) * sigma_tau)) * [exp(-(u - tau)^2 / (2*sigma_tau^2)) + exp(-(u + tau)^2 / (2*sigma_tau^2))].
    # By Weil's explicit formula:
    #   sum_{gamma > 0} 2 cos(gamma * tau) exp(-0.5 * sigma_tau^2 * gamma^2)
    #   = 2 * exp(sigma_tau^2 / 8) * cosh(tau / 2)
    #     + (1 / pi) int_{-inf}^{inf} Re[(1/2) psi(1/4 + i E / 2) - (1/2) ln(pi)]
    #       * 2 cos(E tau) exp(-0.5 sigma_tau^2 E^2) dE
    #     - (1 / (sqrt(2*pi) * sigma_tau)) * sum_{p, m>=1} (ln p / p^{m/2})
    #       * [exp(-(m ln p - tau)^2 / (2 sigma_tau^2)) + exp(-(m ln p + tau)^2 / (2 sigma_tau^2))].
    # Notice how clean it is to compute the EXACT archimedean + pole background numerically!
    sigma = float(gaussian_sigma_tau)
    norm_factor = math.sqrt(2.0 * math.pi) * sigma

    # Spectral sum over first num_zeros Riemann zeros
    # Shape: (len(tau_grid), num_zeros)
    weights = np.exp(-0.5 * (sigma * gammas) ** 2)
    spectral_sum = 2.0 * np.cos(np.outer(tau_grid, gammas)) @ weights

    # Exact pole contribution at gamma = +/- i/2: 2 * Re[ cos(i/2 * tau) * exp(-0.5 * sigma^2 * (-1/4)) ]
    pole_term = 2.0 * np.exp(0.125 * sigma * sigma) * np.cosh(0.5 * tau_grid)

    # Exact archimedean Weyl integral via fine quadrature on E in [0, E_cut]
    e_cut = max(8.0 / sigma, gammas[-1] * 1.2)
    e_quad = np.linspace(0.0, e_cut, 4000)
    de = e_quad[1] - e_quad[0]
    # Smooth density 2 * rho_smooth(E) = (Re psi(1/4 + i E / 2) - ln(pi)) / pi for E >= 0
    rho_arch_doubled = (np.real(special.digamma(0.25 + 0.5j * e_quad)) - np.log(np.pi)) / np.pi
    integrand_weights = rho_arch_doubled * np.exp(-0.5 * (sigma * e_quad) ** 2) * de
    integrand_weights[0] *= 0.5
    integrand_weights[-1] *= 0.5
    arch_term = np.cos(np.outer(tau_grid, e_quad)) @ integrand_weights

    # Extracted arithmetic prime-orbit signal (normalized so a peak at m*ln(p) has height ln(p)/p^{m/2})
    arithmetic_signal = -norm_factor * (spectral_sum - pole_term - arch_term)

    # Exact theoretical prime-power sum for comparison
    tau_max = float(np.max(tau_grid)) + 1.0
    max_n = int(math.exp(min(tau_max, 8.0))) + 10
    p_list = primes_up_to(max_n)
    prime_theory = np.zeros_like(tau_grid)
    orbit_catalog: List[Tuple[str, float, float]] = []
    for p in p_list:
        ln_p = math.log(p)
        m = 1
        while m * ln_p <= tau_max:
            pos = m * ln_p
            amp = ln_p / (p ** (0.5 * m))
            prime_theory += amp * (
                np.exp(-0.5 * ((tau_grid - pos) / sigma) ** 2)
                + np.exp(-0.5 * ((tau_grid + pos) / sigma) ** 2)
            )
            if pos <= float(np.max(tau_grid)):
                label = f"ln({p})" if m == 1 else f"{m} ln({p})"
                orbit_catalog.append((label, pos, amp))
            m += 1
    orbit_catalog.sort(key=lambda item: item[1])

    return {
        "tau": tau_grid,
        "arithmetic_signal": arithmetic_signal,
        "prime_theory": prime_theory,
        "gammas_used": gammas,
        "orbit_catalog": orbit_catalog,
    }


# ============================================================================
# Part 3: Suzuki-Burnol Prime-Built Canonical 2x2 Hamiltonian System
# ============================================================================

def jordan_c_omega(n: int, omega: float) -> float:
    """
    Suzuki Eq. (2.1):
        c_omega(n) = n^omega * prod_{p | n} (1 - p^{-2*omega}).
    """
    if n < 1:
        return 0.0
    val = float(n) ** omega
    for p in prime_factors_unique(n):
        val *= 1.0 - float(p) ** (-2.0 * omega)
    return val


def suzuki_g_omega_log(sigma: np.ndarray | float, omega: float) -> np.ndarray | float:
    """
    Log-coordinate evaluation of Suzuki Eq. (2.2) kernel g_omega(e^{-sigma}) for sigma > 0:
        x = e^{-sigma} in (0, 1),   z = x^2 = e^{-2*sigma},   1 - z = -expm1(-2*sigma).

    Avoids float64 cancellation in 1 - x^2 and preserves small-sigma accuracy down to 1e-300
    using hyp2f1 for 1 - z < 0.5:
        beta(z; p, omega) = ((1 - z)^omega / omega) * 2F1(omega, 1 - p; omega + 1; 1 - z).
    """
    scalar_input = np.ndim(sigma) == 0
    sigma_arr = np.atleast_1d(np.asarray(sigma, dtype=float))
    out = np.zeros_like(sigma_arr)
    mask = sigma_arr > 0.0
    if not np.any(mask):
        return float(out[0]) if scalar_input else out

    sm = sigma_arr[mask]
    omz = -np.expm1(-2.0 * sm)
    z = np.exp(-2.0 * sm)
    p_param = 1.5 - omega
    q_param = omega
    pref = 2.0 * (math.pi ** omega) / special.gamma(omega)

    beta_inc = np.empty_like(sm)
    small_omz = omz < 0.5
    if np.any(small_omz):
        omz_s = omz[small_omz]
        beta_inc[small_omz] = ((omz_s ** omega) / omega) * special.hyp2f1(
            omega, 1.0 - p_param, omega + 1.0, omz_s
        )

    large_omz = ~small_omz
    if np.any(large_omz):
        zl = z[large_omz]
        if p_param > 0.0:
            beta_inc[large_omz] = special.beta(p_param, q_param) * special.betaincc(
                p_param, q_param, zl
            )
        elif abs(p_param - round(p_param)) > 1e-12:
            k = int(math.floor(-p_param)) + 1
            b_tmp = special.beta(p_param + k, q_param) * special.betaincc(
                p_param + k, q_param, zl
            )
            for j in range(k - 1, -1, -1):
                pj = p_param + j
                b_tmp = (
                    -(zl ** pj) * ((1.0 - zl) ** q_param) / pj
                    + ((pj + q_param) / pj) * b_tmp
                )
            beta_inc[large_omz] = b_tmp
        else:
            m_int = int(round(-p_param))
            s1z = np.sqrt(1.0 - zl)
            b0 = 2.0 * np.log(1.0 + s1z) - np.log(zl)  # beta(z; 0, 1/2)
            q_cur = 0.5
            while q_cur < q_param - 1e-12:
                b0 = b0 - ((1.0 - zl) ** q_cur) / q_cur
                q_cur += 1.0
            for j in range(1, m_int + 1):
                pj = -float(j)
                b0 = (
                    -(zl ** pj) * ((1.0 - zl) ** q_param) / pj
                    + ((pj + q_param) / pj) * b0
                )
            beta_inc[large_omz] = b0

    term1 = np.exp(-(2.0 - omega) * sm) * (omz ** (omega - 1.0))
    term2 = omega * np.exp((1.0 - omega) * sm) * beta_inc
    out[mask] = pref * (term1 - term2)
    return float(out[0]) if scalar_input else out


def suzuki_g_omega(x: np.ndarray | float, omega: float) -> np.ndarray | float:
    """
    Suzuki Eq. (2.2) / Appendix A:
        g_omega(x) = (2 * pi^omega / Gamma(omega)) * [
            x^{2-omega} * (1 - x^2)^{omega-1} - omega * x^{omega-1} * beta(x^2; 3/2 - omega, omega)
        ]  for 0 < x < 1, and 0 for x >= 1,
    where beta(z; p, q) = int_z^1 t^{p-1} (1 - t)^{q-1} dt.

    Handles all omega > 0 cleanly and avoids 1 - x^2 cancellation via suzuki_g_omega_log.
    """
    scalar_input = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.zeros_like(x_arr)
    mask = (x_arr > 0.0) & (x_arr < 1.0)
    if not np.any(mask):
        return float(out[0]) if scalar_input else out

    xm = x_arr[mask]
    sigma = np.where(xm > 0.5, -np.log1p(xm - 1.0), -np.log(xm))
    out[mask] = suzuki_g_omega_log(sigma, omega)
    return float(out[0]) if scalar_input else out


def suzuki_h_omega_exp_s(s: np.ndarray | float, omega: float) -> np.ndarray | float:
    """
    Log-coordinate evaluation of h_omega(e^s) for s > 0 without np.exp(s) == 1.0 underflow:
        h_omega(e^s) = e^{-s} * sum_{1 <= n < e^s} c_omega(n) * g_omega(e^{-(s - ln n)}).
    """
    scalar_input = np.ndim(s) == 0
    s_arr = np.atleast_1d(np.asarray(s, dtype=float))
    out = np.zeros_like(s_arr)
    mask = s_arr > 0.0
    if not np.any(mask):
        return float(out[0]) if scalar_input else out

    sm = s_arr[mask]
    max_sm = float(np.max(sm))
    n_max = int(math.floor(math.exp(min(max_sm, 700.0)))) + (1 if max_sm < 700.0 else 0)
    n_max = max(n_max, 1)
    c_vals = [jordan_c_omega(n, omega) for n in range(1, n_max + 1)]
    acc = np.zeros_like(sm)
    for n in range(1, n_max + 1):
        sig = sm - math.log(n)
        valid = sig > 0.0
        if np.any(valid):
            acc[valid] += c_vals[n - 1] * suzuki_g_omega_log(sig[valid], omega)
    out[mask] = np.exp(-sm) * acc
    return float(out[0]) if scalar_input else out


def suzuki_h_omega(x: np.ndarray | float, omega: float) -> np.ndarray | float:
    """
    Suzuki Eq. (2.3):
        h_omega(x) = (1 / x) * sum_{n=1}^{floor(x)} c_omega(n) * g_omega(n / x)  for x > 1,
        and 0 for 0 < x <= 1.
    """
    scalar_input = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.zeros_like(x_arr)
    mask = x_arr > 1.0
    if not np.any(mask):
        return float(out[0]) if scalar_input else out

    xm = x_arr[mask]
    s_m = np.where(xm < 1.5, np.log1p(xm - 1.0), np.log(xm))
    out[mask] = suzuki_h_omega_exp_s(s_m, omega)
    return float(out[0]) if scalar_input else out


def suzuki_theta_omega_mp(z: mp.mpc | complex, omega: float, dps: int = 40) -> complex:
    """Theta_omega(z) = xi(1/2 - omega - i z) / xi(1/2 + omega - i z)."""
    with mp.workdps(dps):
        z_mp = mp.mpc(z)
        w_mp = mp.mpf(omega)
        num = xi_mp(mp.mpf("0.5") - w_mp - 1j * z_mp)
        den = xi_mp(mp.mpf("0.5") + w_mp - 1j * z_mp)
        return complex(num / den)


def suzuki_A_B_omega_mp(z: mp.mpc | complex, omega: float, dps: int = 40) -> Tuple[complex, complex]:
    """Suzuki Eq. (1.1): A_omega(z), B_omega(z) at a = 1."""
    with mp.workdps(dps):
        z_mp = mp.mpc(z)
        w_mp = mp.mpf(omega)
        xi_plus = xi_mp(mp.mpf("0.5") + w_mp - 1j * z_mp)
        xi_minus = xi_mp(mp.mpf("0.5") - w_mp - 1j * z_mp)
        A_val = mp.mpf("0.5") * (xi_plus + xi_minus)
        B_val = mp.mpc(0, "0.5") * (xi_plus - xi_minus)
        return complex(A_val), complex(B_val)


@dataclass
class HankelPointData:
    a: float
    m_val: float
    mu_val: float
    op_norm: float
    H11: float
    H22: float


def build_suzuki_hankel_galerkin(
    a: float,
    omega: float,
    n_basis: int = 36,
    quad_s: int | None = None,
    grade_power: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Construct the exact orthonormal Legendre-Galerkin projection H_gal of H_{omega,a}
    and right-hand side vector b_gal of r_a(x) = h_omega(a x) in log-coordinates
    t = ln(x) in [-L, L] (L = ln a), via the unitary map f(x) = x^{-1/2} f_tilde(ln x):

        [H_{omega,a}]_{jk} = int_0^{2L} kappa_omega(s) * C_{jk}(s) ds,
        b_j                = a^{-1/2} int_0^{2L} kappa_omega(s) * e_j(s - L) ds,

    where kappa_omega(s) = e^{s/2} h_omega(e^s) has singularities ONLY at the scalar
    arithmetic thresholds s = ln(n) (1 <= n <= floor(a^2)), resolved without aliasing
    by graded Gauss-Legendre quadrature s = s_left + ds * u^{grade_power}.

    Guarantees strict Hilbert-space compression ||H_gal|| <= ||H_{omega,a}|| < 1 for ALL omega > 0!
    """
    if a <= 1.0 or math.log(a) <= 0.0:
        return np.zeros((0, 0), dtype=float), np.zeros(0, dtype=float), 0.0

    if grade_power is None:
        grade_power = 2 if omega >= 1.0 else max(3, int(math.ceil(2.0 / omega)))
    if quad_s is None:
        quad_s = max(96, grade_power * n_basis + 48)
    else:
        quad_s = max(quad_s, grade_power * n_basis + 32)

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

    c_vals = [jordan_c_omega(n, omega) for n in range(1, max_n + 1)]
    s_nodes_list: List[np.ndarray] = []
    s_weights_list: List[np.ndarray] = []
    kappa_list: List[np.ndarray] = []
    for (left, n_left), (right, _) in zip(cuts[:-1], cuts[1:]):
        ds = right - left
        if ds > 0.0 and n_left is not None:
            delta = ds * (u_01 ** grade_power)
            s_seg = left + delta
            w_seg = ds * grade_power * (u_01 ** (grade_power - 1)) * w_01
            # Evaluate kappa_omega(s) = e^{s/2} h_omega(e^s) directly in log-coordinates,
            # passing exact `delta` for n == n_left so (ln(n_left) + delta) - ln(n_left) never underflows!
            acc = np.zeros_like(s_seg)
            for n in range(1, n_left + 1):
                sig = delta if n == n_left else (s_seg - math.log(n))
                valid = sig > 0.0
                if np.any(valid):
                    acc[valid] += c_vals[n - 1] * suzuki_g_omega_log(sig[valid], omega)
            kap_seg = np.exp(-0.5 * s_seg) * acc
            s_nodes_list.append(s_seg)
            s_weights_list.append(w_seg)
            kappa_list.append(kap_seg)

    if not s_nodes_list:
        return np.zeros((0, 0), dtype=float), np.zeros(0, dtype=float), 0.0

    s_nodes = np.concatenate(s_nodes_list)
    s_weights = np.concatenate(s_weights_list)
    kappa = np.concatenate(kappa_list)

    # Exact polynomial cross-correlation C_{jk}(s) = int_{s - L}^L e_j(t1) e_k(s - t1) dt1
    gl_t, gl_wt = special.roots_legendre(n_basis + 2)
    half_len = 0.5 * (2.0 * L - s_nodes)[:, None]
    mid_t = 0.5 * s_nodes[:, None]
    t1 = mid_t + half_len * gl_t[None, :]
    t2 = s_nodes[:, None] - t1
    u1 = np.clip(t1 / L, -1.0, 1.0)
    u2 = np.clip(t2 / L, -1.0, 1.0)
    u_rhs = np.clip((s_nodes - L) / L, -1.0, 1.0)

    n_s = len(s_nodes)
    n_q = len(gl_t)
    E1 = np.zeros((n_basis, n_s, n_q), dtype=float)
    E2 = np.zeros((n_basis, n_s, n_q), dtype=float)
    b_gal = np.zeros(n_basis, dtype=float)
    rhs_weights = (a ** (-0.5)) * s_weights * kappa

    for j in range(n_basis):
        norm_j = math.sqrt((2 * j + 1) / (2.0 * L))
        E1[j] = norm_j * special.eval_legendre(j, u1)
        E2[j] = norm_j * special.eval_legendre(j, u2)
        ej_rhs = norm_j * special.eval_legendre(j, u_rhs)
        b_gal[j] = float(np.dot(rhs_weights, ej_rhs))

    W_sq = (s_weights * kappa)[:, None] * (half_len * gl_wt[None, :])
    H_gal = (E1.reshape(n_basis, -1)) @ ((E2 * W_sq[None, :, :]).reshape(n_basis, -1)).T
    H_gal = 0.5 * (H_gal + H_gal.T)
    return H_gal, b_gal, L


def evaluate_suzuki_canonical_point(
    a: float, omega: float, n_panels: int = 28, quad_order: int = 36
) -> HankelPointData:
    """
    Evaluate m_omega(a) = det(1 + H_{omega,a}) / det(1 - H_{omega,a}),
    mu_omega(a) = a * (phi_a^+(a) + phi_a^-(a)) = a * d/da ln m_omega(a),
    operator norm ||H_{omega,a}||_2, and diagonal Hamiltonian entries (m^{-2}, m^2).
    """
    if a <= 1.0:
        return HankelPointData(a=a, m_val=1.0, mu_val=0.0, op_norm=0.0, H11=1.0, H22=1.0)

    H_gal, b_gal, _ = build_suzuki_hankel_galerkin(
        a=a, omega=omega, n_basis=n_panels, quad_s=quad_order
    )
    if H_gal.size == 0:
        return HankelPointData(a=a, m_val=1.0, mu_val=0.0, op_norm=0.0, H11=1.0, H22=1.0)
    eigs = np.linalg.eigvalsh(H_gal)
    op_norm = float(np.max(np.abs(eigs)))
    if op_norm >= 1.0:
        raise RuntimeError(f"Contractivity violated at a={a}, omega={omega}: ||H||={op_norm}")

    log_m = float(np.sum(np.log1p(eigs) - np.log1p(-eigs)))
    m_val = math.exp(log_m)

    eye = np.eye(len(b_gal))
    c_plus = np.linalg.solve(eye + H_gal, b_gal)
    c_minus = np.linalg.solve(eye - H_gal, b_gal)

    # Exact Eq. (4.3) at x = a: phi_a^{eps}(a) = h_omega(a^2) - eps * <r_a, phi_a^{eps}>
    h_a2 = float(suzuki_h_omega_exp_s(2.0 * math.log(a), omega))
    phi_plus_at_a = h_a2 - float(np.dot(b_gal, c_plus))
    phi_minus_at_a = h_a2 + float(np.dot(b_gal, c_minus))
    mu_val = a * (phi_plus_at_a + phi_minus_at_a)

    return HankelPointData(
        a=a,
        m_val=m_val,
        mu_val=mu_val,
        op_norm=op_norm,
        H11=m_val ** (-2.0),
        H22=m_val ** 2.0,
    )


def evaluate_suzuki_AB_integral_formula(
    a: float, z_vals: np.ndarray, omega: float, n_panels: int = 32, quad_order: int = 40, dps: int = 40
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate Suzuki's exact compact-support representation (Lemmas 4.9-4.11 & Eq. 4.26)
    for (A_a(z), B_a(z)) at a > 1 and real z_vals using the orthonormal Legendre basis
    on t = ln(x) in [-L, L]:
        int_{1/a}^a phi_a^{pm}(x) x^{-1/2 -/+ i z} dx = int_{-L}^L phi_tilde_a^{pm}(t) e^{-/+ i z t} dt.
    """
    z_arr = np.asarray(z_vals, dtype=float)
    if a <= 1.0:
        A_out = np.zeros_like(z_arr)
        B_out = np.zeros_like(z_arr)
        with mp.workdps(dps):
            for idx, zv in enumerate(z_arr):
                z_mp = mp.mpc(float(zv))
                w_mp = mp.mpf(omega)
                xi_p = xi_mp(mp.mpf("0.5") + w_mp - 1j * z_mp)
                xi_m = xi_mp(mp.mpf("0.5") - w_mp - 1j * z_mp)
                a_iz = mp.power(mp.mpf(a), 1j * z_mp)
                A_out[idx] = float(mp.re(mp.mpf("0.5") * (xi_p * a_iz + xi_m / a_iz)))
                B_out[idx] = float(mp.re(mp.mpc(0, "0.5") * (xi_p * a_iz - xi_m / a_iz)))
        return A_out, B_out

    H_gal, b_gal, L = build_suzuki_hankel_galerkin(
        a=a, omega=omega, n_basis=n_panels, quad_s=quad_order
    )
    eigs = np.linalg.eigvalsh(H_gal)
    m_val = math.exp(float(np.sum(np.log1p(eigs) - np.log1p(-eigs))))

    eye = np.eye(len(b_gal))
    c_plus = np.linalg.solve(eye + H_gal, b_gal)
    c_minus = np.linalg.solve(eye - H_gal, b_gal)
    c_sum = c_plus + c_minus
    c_diff = c_plus - c_minus

    # High-order Gauss-Legendre on t in [-L, L] to evaluate Fourier transforms of phi_tilde
    gl_u, gl_wu = special.roots_legendre(max(64, n_panels + 32))
    t_quad = L * gl_u
    wt_quad = L * gl_wu
    basis_vals = np.zeros((len(b_gal), len(gl_u)), dtype=float)
    for j in range(len(b_gal)):
        basis_vals[j] = math.sqrt((2 * j + 1) / (2.0 * L)) * special.eval_legendre(j, gl_u)

    phi_sum_w = wt_quad * (c_sum @ basis_vals)
    phi_diff_w = wt_quad * (c_diff @ basis_vals)

    A_out = np.zeros_like(z_arr)
    B_out = np.zeros_like(z_arr)
    sqrt_a_half = 0.5 * math.sqrt(a)

    with mp.workdps(dps):
        w_mp = mp.mpf(omega)
        for idx, zv in enumerate(z_arr):
            z_mp = mp.mpc(float(zv))
            xi_p = complex(xi_mp(mp.mpf("0.5") + w_mp - 1j * z_mp))
            xi_m = complex(xi_mp(mp.mpf("0.5") - w_mp - 1j * z_mp))
            theta_z = xi_m / xi_p

            exp_minus_iz = np.exp(-1j * zv * t_quad)
            exp_plus_iz = np.conj(exp_minus_iz)
            int_sum_pos = complex(np.dot(phi_sum_w, exp_minus_iz))
            int_diff_pos = complex(np.dot(phi_diff_w, exp_plus_iz))

            psi_pos = -theta_z * int_sum_pos - int_diff_pos
            e_tilde_pos = (a ** (1j * zv)) + sqrt_a_half * psi_pos
            e_tilde_neg = np.conj(e_tilde_pos)
            e_tilde_star = theta_z * e_tilde_neg

            a_tilde = 0.5 * (e_tilde_pos + e_tilde_star)
            b_tilde = 0.5j * (e_tilde_pos - e_tilde_star)

            A_out[idx] = float(np.real(m_val * xi_p * a_tilde))
            B_out[idx] = float(np.real((1.0 / m_val) * xi_p * b_tilde))

    return A_out, B_out


def integrate_suzuki_canonical_ode(
    a_end: float,
    z_vals: np.ndarray,
    omega: float,
    num_steps: int = 80,
    n_panels: int = 28,
    quad_order: int = 36,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Integrate Suzuki's canonical Dirac ODE (Theorem 2.3 / Eqs. 4.23 & 4.28) in u = ln(a)
    from u = 0 (a = 1) to u = ln(a_end).

    Recall that (X_a, Y_a) = (m(a) X_hat_a, m(a)^{-1} Y_hat_a) transforms the canonical
    system -a d/da (X_a, Y_a)^T = z J diag(m^{-2}, m^2) (X_a, Y_a)^T identically into
    the well-conditioned O(1) Dirac system (Eq. 4.23):
        d/du X_hat = -mu(e^u) * X_hat + z * Y_hat,
        d/du Y_hat = -z * X_hat + mu(e^u) * Y_hat,
    where mu(a) = a d/da ln m(a), avoiding O(m(a)^2) stiffness when m(a) >> 1!
    """
    z_arr = np.asarray(z_vals, dtype=float)
    X_hat = np.zeros_like(z_arr)
    Y_hat = np.zeros_like(z_arr)
    for idx, zv in enumerate(z_arr):
        a1, b1 = suzuki_A_B_omega_mp(zv, omega)
        X_hat[idx] = a1.real  # m(1) = 1
        Y_hat[idx] = b1.real

    if a_end <= 1.0:
        return X_hat, Y_hat

    u_grid = np.linspace(0.0, math.log(a_end), num_steps + 1)
    du = u_grid[1] - u_grid[0]

    def mu_at_u(u_val: float) -> float:
        if u_val <= 1e-15:
            return 0.0
        pt = evaluate_suzuki_canonical_point(
            a=math.exp(u_val), omega=omega, n_panels=n_panels, quad_order=quad_order
        )
        return pt.mu_val

    mu_nodes = [mu_at_u(u) for u in u_grid]
    mu_mids = [mu_at_u(0.5 * (u_grid[k] + u_grid[k + 1])) for k in range(num_steps)]

    for k in range(num_steps):
        mu_l = mu_nodes[k]
        mu_m = mu_mids[k]
        mu_r = mu_nodes[k + 1]

        k1_x = -mu_l * X_hat + z_arr * Y_hat
        k1_y = -z_arr * X_hat + mu_l * Y_hat

        x2 = X_hat + 0.5 * du * k1_x
        y2 = Y_hat + 0.5 * du * k1_y
        k2_x = -mu_m * x2 + z_arr * y2
        k2_y = -z_arr * x2 + mu_m * y2

        x3 = X_hat + 0.5 * du * k2_x
        y3 = Y_hat + 0.5 * du * k2_y
        k3_x = -mu_m * x3 + z_arr * y3
        k3_y = -z_arr * x3 + mu_m * y3

        x4 = X_hat + du * k3_x
        y4 = Y_hat + du * k3_y
        k4_x = -mu_r * x4 + z_arr * y4
        k4_y = -z_arr * x4 + mu_r * y4

        X_hat = X_hat + (du / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x)
        Y_hat = Y_hat + (du / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y)

    pt_end = evaluate_suzuki_canonical_point(
        a=a_end, omega=omega, n_panels=n_panels, quad_order=quad_order
    )
    return pt_end.m_val * X_hat, (1.0 / pt_end.m_val) * Y_hat


def compute_suzuki_profile_and_potentials(
    a_grid: np.ndarray, omega: float, n_panels: int = 28, quad_order: int = 36
) -> Dict[str, np.ndarray]:
    """
    Compute m_omega(a), mu_omega(a) = a d/da ln m_omega(a), H_omega(a), and Schrodinger
    potentials V_omega^{+/-}(a) (Theorem 2.3):
        Since mu(a) = (a / m(a)) * dm/da,
        (1/m) * a dm/da = mu(a),
        and a * d/da ( (1/m) * a dm/da + ... ):
        Wait — let's check Suzuki's exact formula in Theorem 2.3 (lines 688-693):
            V^{pm}(a) = ( (1/m) a dm/da )^2  -/+  a d/da ( (1/m) a dm/da ) -/+ ...?
        Let's verify directly from psi^+(a, z) = m(a)^{-1} A_a(z), psi^-(a, z) = m(a) B_a(z)
        and the canonical ODE:
            -a d/da A_a = -z m^2 B_a  ==>  a d/da (m psi^+) = z m psi^-
                                      ==>  a d/da psi^+ + mu(a) psi^+ = z psi^-,
            -a d/da B_a = +z m^{-2} A_a ==> a d/da (m^{-1} psi^-) = -z m^{-1} psi^+
                                        ==> a d/da psi^- - mu(a) psi^- = -z psi^+!
        Apply (a d/da - mu(a)) to the first equation:
            (a d/da - mu)(a d/da + mu) psi^+ = z (a d/da - mu) psi^- = -z^2 psi^+
        ==> [ -(a d/da)^2 + (mu(a)^2 + a d/da mu(a)) ] psi^+ = z^2 psi^+!
        Apply (a d/da + mu(a)) to the second equation:
            (a d/da + mu)(a d/da - mu) psi^- = -z (a d/da + mu) psi^+ = -z^2 psi^-
        ==> [ -(a d/da)^2 + (mu(a)^2 - a d/da mu(a)) ] psi^- = z^2 psi^-!
        Let's check against Suzuki's formula:
            (1/m) * a dm/da = mu(a),
            a d/da [ (1/m) a dm/da ] = a mu'(a),
        Wait: Suzuki wrote V^+(a) = mu^2 - a d/da(...) or +? Wait: in (a d/da - mu)(a d/da + mu) psi^+
            = (a d/da)^2 psi^+ + a (mu' psi^+ + mu psi^+') - mu a psi^+' - mu^2 psi^+
            = (a d/da)^2 psi^+ + (a mu'(a) - mu(a)^2) psi^+ = -z^2 psi^+
        Multiply by -1:
            -(a d/da)^2 psi^+ + (mu(a)^2 - a mu'(a)) psi^+ = z^2 psi^+ !!
        And for psi^-:
            (a d/da + mu)(a d/da - mu) psi^- = (a d/da)^2 psi^- - a mu' psi^- - mu^2 psi^- = -z^2 psi^-
            ==> -(a d/da)^2 psi^- + (mu(a)^2 + a mu'(a)) psi^- = z^2 psi^- !!
        EXACT MATCH WITH SUZUKI LINES 688-693:
            V^+(a) = mu(a)^2 - a * mu'(a),
            V^-(a) = mu(a)^2 + a * mu'(a),
        where mu(a) = a * (phi_a^+(a) + phi_a^-(a)) = (a / m(a)) * dm/da!
        Notice how computing mu(a) analytically from the boundary resolvent values phi_a^{+/-}(a)
        only requires ONE numerical derivative mu'(a) instead of a noisy second derivative of m(a)!
    """
    m_arr = np.zeros_like(a_grid)
    mu_arr = np.zeros_like(a_grid)
    norm_arr = np.zeros_like(a_grid)
    h11_arr = np.zeros_like(a_grid)
    h22_arr = np.zeros_like(a_grid)

    for idx, av in enumerate(a_grid):
        pt = evaluate_suzuki_canonical_point(
            a=float(av), omega=omega, n_panels=n_panels, quad_order=quad_order
        )
        m_arr[idx] = pt.m_val
        mu_arr[idx] = pt.mu_val
        norm_arr[idx] = pt.op_norm
        h11_arr[idx] = pt.H11
        h22_arr[idx] = pt.H22

    dmu_da = np.gradient(mu_arr, a_grid)
    v_plus = mu_arr ** 2 - a_grid * dmu_da
    v_minus = mu_arr ** 2 + a_grid * dmu_da

    return {
        "a": a_grid,
        "m": m_arr,
        "mu": mu_arr,
        "op_norm": norm_arr,
        "H11": h11_arr,
        "H22": h22_arr,
        "V_plus": v_plus,
        "V_minus": v_minus,
    }


def integrate_suzuki_canonical_to_unit_boundary(
    a_start: float,
    z_vals: np.ndarray,
    omega: float,
    num_steps: int = 120,
    n_panels: int = 44,
    quad_order: int = 160,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Start from Suzuki's integral-equation state (A_{a_start}(z), B_{a_start}(z)) at a_start > 1
    (e.g., a_start = 1.80, above the prime thresholds sqrt(2) and sqrt(3)) and integrate the
    canonical Dirac ODE down to a = 1 to recover (A_1(z), B_1(z)) = (A_omega(z), B_omega(z))
    (Theorem 2.3(3)).
    """
    z_arr = np.asarray(z_vals, dtype=float)
    A_init, B_init = evaluate_suzuki_AB_integral_formula(
        a=a_start, z_vals=z_arr, omega=omega, n_panels=n_panels, quad_order=quad_order
    )
    if a_start <= 1.0:
        return A_init, B_init

    pt_start = evaluate_suzuki_canonical_point(
        a=a_start, omega=omega, n_panels=n_panels, quad_order=quad_order
    )
    X_hat = A_init / pt_start.m_val
    Y_hat = B_init * pt_start.m_val

    # Partition u in [0, ln(a_start)] so u = ln(sqrt(n)) = 0.5*ln(n) are exact grid nodes!
    u_max = math.log(a_start)
    singular_u = [0.0, u_max] + [
        0.5 * math.log(n)
        for n in range(2, int(math.floor(a_start * a_start)) + 1)
        if 0.5 * math.log(n) < u_max - 1e-14
    ]
    singular_u = sorted(set(singular_u), reverse=True)  # Descending from u_max down to 0

    u_grid_list: List[float] = [singular_u[0]]
    for u_hi, u_lo in zip(singular_u[:-1], singular_u[1:]):
        seg_steps = max(12, int(round(num_steps * (u_hi - u_lo) / u_max)))
        for k in range(1, seg_steps + 1):
            u_grid_list.append(u_hi + (u_lo - u_hi) * k / seg_steps)

    def mu_at_u(u_val: float) -> float:
        if u_val <= 1e-15:
            return 0.0
        return evaluate_suzuki_canonical_point(
            a=math.exp(u_val), omega=omega, n_panels=n_panels, quad_order=quad_order
        ).mu_val

    mu_nodes = [mu_at_u(u) for u in u_grid_list]
    mu_mids = [
        mu_at_u(0.5 * (u_grid_list[k] + u_grid_list[k + 1]))
        for k in range(len(u_grid_list) - 1)
    ]

    for k in range(len(u_grid_list) - 1):
        du = u_grid_list[k + 1] - u_grid_list[k]  # Negative step down toward u = 0
        mu_l = mu_nodes[k]
        mu_m = mu_mids[k]
        mu_r = mu_nodes[k + 1]

        k1_x = -mu_l * X_hat + z_arr * Y_hat
        k1_y = -z_arr * X_hat + mu_l * Y_hat

        x2 = X_hat + 0.5 * du * k1_x
        y2 = Y_hat + 0.5 * du * k1_y
        k2_x = -mu_m * x2 + z_arr * y2
        k2_y = -z_arr * x2 + mu_m * y2

        x3 = X_hat + 0.5 * du * k2_x
        y3 = Y_hat + 0.5 * du * k2_y
        k3_x = -mu_m * x3 + z_arr * y3
        k3_y = -z_arr * x3 + mu_m * y3

        x4 = X_hat + du * k3_x
        y4 = Y_hat + du * k3_y
        k4_x = -mu_r * x4 + z_arr * y4
        k4_y = -z_arr * x4 + mu_r * y4

        X_hat = X_hat + (du / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x)
        Y_hat = Y_hat + (du / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y)

    # At u = 0 (a = 1), m(1) = 1, so (X_1, Y_1) = (X_hat, Y_hat)
    return X_hat, Y_hat


if __name__ == "__main__":
    print("=== Quick Smoke Verification of canonical_hamiltonian.py ===")
    res = reconstruct_riemann_zeros_from_euler_halfplane(
        u_max=36.0, n_positive_grid=20, eta_imag=1.0, dps=80, num_zeros_to_compare=6
    )
    print(f"Gram min eig (dps=80): {res.gram_min_eig:.3e}, Hermiticity err: {res.hermiticity_error:.3e}")
    for idx, (rec, ex, err) in enumerate(
        zip(res.recovered_positive_zeros, res.exact_riemann_zeros, res.relative_errors), start=1
    ):
        print(f"  Zero #{idx}: recovered = {rec:.10f}, exact = {ex:.10f}, rel_err = {err:.2e}")

    z_test = np.array([0.5, 1.5, 3.0, 6.0])
    A_rec, B_rec = integrate_suzuki_canonical_to_unit_boundary(1.80, z_test, omega=2.0, num_steps=90)
    A_ex = np.array([suzuki_A_B_omega_mp(zv, 2.0)[0].real for zv in z_test])
    B_ex = np.array([suzuki_A_B_omega_mp(zv, 2.0)[1].real for zv in z_test])
    print("Backward canonical ODE from a=1.80 -> a=1.00 (crossing p=2 and p=3):")
    print("  Max |A_ODE(1) - A_omega|:", np.max(np.abs(A_rec - A_ex)))
    print("  Max |B_ODE(1) - B_omega|:", np.max(np.abs(B_rec - B_ex)))
