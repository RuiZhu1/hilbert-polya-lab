#!/usr/bin/env python3
"""
asymptotic_cancellation_explorer.py
===================================
Battle 3 (a -> +inf Open-Frontier Explorer):

Probes the genuinely open analytical bottleneck of the Suzuki-Burnol canonical system:
1. Suzuki Theorem A.1(2) L^2(1, A) Energy Evolution vs Exact Plancherel Limit:
      I_omega(A) := int_1^A |x^{-1/2} - h_omega^{<1>}(x)|^2 dx
   compared against the infinite-interval Plancherel identity
      I_omega(inf) = (1/pi) * int_0^inf |1 - Theta_omega(u)|^2 / u^2 du
   across omega > 1/2 (1.20, 0.75), critical-strip 0 < omega < 1/2 (0.35, 0.25),
   and the singular omega -> 0+ regime (0.08, 0.03), demonstrating why the
   renormalized energy I_omega(inf) / (4*omega^2) diverges as omega -> 0+.
2. Alpoge-Inspired Two-Scale Difference Operators Delta H_{omega; a, a_1}:
   Studies both:
     - Support-restricted difference: Delta H^{restr} = H_{omega,a} - alpha * P_{a_1} H_{omega,a_1} P_{a_1}
     - Unitary-dilation rescaled difference: Delta H^{resc} = H_{omega,a} - alpha * U_lam H_{omega,a_1} U_lam^*
       (where lam = ln(a) / ln(a_1) > 1 maps L^2(-L_1, L_1) unitarily onto L^2(-L, L)).
   Quantifies optimal cancellation alpha^* and residual norm ||Delta H||_2 / ||H_{omega,a}||_2,
   explicitly bounding what is verified on finite domains vs why newly activated integer
   thresholds n > a_1^2 prevent uniform operator-norm closure as a -> +inf.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import mpmath as mp
import numpy as np
from scipy import optimize, special

from canonical_hamiltonian import (
    build_suzuki_hankel_galerkin,
    jordan_c_omega,
    suzuki_g_omega_log,
    xi_mp,
)
from omega_zero_limit import build_ibp_hankel_galerkin, suzuki_h_omega_1_mp


# ============================================================================
# Part 1: Suzuki Theorem A.1(2) L^2(1, A) Energy vs Plancherel Integral
# ============================================================================

def compute_plancherel_energy_mp(
    omega: float, u_max: float = 180.0, n_pts: int = 2400, dps: int = 22
) -> Dict[str, float]:
    """
    Compute the Plancherel boundary integral
        I_omega^{Planch}(u_max) = (1/pi) * int_0^{u_max} |1 - Theta_omega(u)|^2 / u^2 du
    together with the asymptotic oscillatory tail estimate on [u_max, inf).

    Note: For omega >= 1/2, I_omega(inf) = I_omega^{Planch}(inf) holds unconditionally;
    for 0 < omega < 1/2, equality with I_omega(inf) requires Theta_omega to have no poles
    in Im(z) >= 0 (zero-freeness in Re(s) >= 1/2 + omega / RH).

    To avoid quadrature aliasing of Lorentzian spikes of width ~ omega near zeta zeros,
    step size on [2, min(100, u_max)] is automatically bounded by min(0.06, 0.4 * omega).
    """
    if omega <= 0.0:
        raise ValueError("omega must be strictly positive.")
    u_mid = min(100.0, u_max)
    du_target = min(0.06, 0.4 * omega, (u_max - 2.0) / max(n_pts, 100))
    n_lo = max(240, int(math.ceil(2.0 / min(0.01, 0.25 * omega))))
    n_mid = max(n_pts // 2, int(math.ceil((u_mid - 2.0) / du_target)) + 1)
    u_lo = np.linspace(1e-5, 2.0, n_lo)
    u_m = np.linspace(2.0, u_mid, n_mid)
    if u_max > u_mid:
        du_far = min(0.12, 0.7 * omega)
        n_far = max(400, int(math.ceil((u_max - u_mid) / du_far)) + 1)
        u_hi = np.concatenate([u_m, np.linspace(u_mid, u_max, n_far)[1:]])
    else:
        u_hi = u_m

    with mp.workdps(dps):
        w_mp = mp.mpf(str(omega))
        s_plus_half = mp.mpf("0.5") + w_mp
        s_minus_half = mp.mpf("0.5") - w_mp

        def _eval_integrand(u_arr: np.ndarray) -> np.ndarray:
            out = np.empty_like(u_arr, dtype=float)
            for idx, uv in enumerate(u_arr):
                u_mp = mp.mpf(float(uv))
                th = xi_mp(s_minus_half - 1j * u_mp) / xi_mp(s_plus_half - 1j * u_mp)
                diff_sq = float(abs(1 - th) ** 2)
                out[idx] = diff_sq / (float(uv) * float(uv))
            return out

        y_lo = _eval_integrand(u_lo)
        y_hi = _eval_integrand(u_hi)

    # Measure empirical mean of |1 - Theta_omega(u)|^2 on [u_max/2, u_max]
    tail_mask = u_hi >= 0.5 * u_max
    mean_num = float(np.mean(y_hi[tail_mask] * (u_hi[tail_mask] ** 2)))
    val_lo = float(np.trapezoid(y_lo, u_lo) / math.pi)
    val_hi = float(np.trapezoid(y_hi, u_hi) / math.pi)
    trunc_val = val_lo + val_hi
    tail_est = mean_num / (math.pi * u_max)
    return {
        "omega": omega,
        "u_max": u_max,
        "plancherel_truncated": trunc_val,
        "plancherel_tail_est": tail_est,
        "plancherel_total_est": trunc_val + tail_est,
    }


def compute_suzuki_l2_energy_profile(
    omega: float,
    a_checkpoints: Sequence[int] = (2, 4, 8, 16, 32, 64, 100),
    dps: int = 24,
) -> Dict[str, object]:
    """
    Compute cumulative L^2(1, A) defect energy
        I_omega(A) = int_1^A |x^{-1/2} - h_omega^{<1>}(x)|^2 dx
    by piecewise Gauss-Legendre quadrature strictly partitioned at every integer n,
    and compare against the Plancherel limit I_omega(inf).
    """
    max_A = int(max(a_checkpoints))
    if max_A < 2:
        raise ValueError("a_checkpoints must contain integers >= 2.")
    chk_set = set(int(a) for a in a_checkpoints)

    gx8, gw8 = special.roots_legendre(8)
    gx5, gw5 = special.roots_legendre(5)
    energies: Dict[int, float] = {}
    acc = 0.0

    with mp.workdps(dps):
        w_mp = mp.mpf(str(omega))
        for n in range(1, max_A):
            gx, gw = (gx8, gw8) if n < 12 else (gx5, gw5)
            mid = n + 0.5
            x_pts = mid + 0.5 * gx
            w_pts = 0.5 * gw
            for xv, wv in zip(x_pts, w_pts):
                h1 = float(suzuki_h_omega_1_mp(mp.mpf(float(xv)), w_mp))
                diff = (float(xv) ** (-0.5)) - h1
                acc += float(wv) * (diff * diff)
            if (n + 1) in chk_set:
                energies[n + 1] = acc

    pl = compute_plancherel_energy_mp(omega=omega, u_max=180.0, n_pts=2000, dps=dps)
    a_sorted = sorted(chk_set)
    i_vals = [energies[a_v] for a_v in a_sorted]
    pl_tot = pl["plancherel_total_est"]
    rel_gaps = [abs(pl_tot - iv) / max(pl_tot, 1e-12) for iv in i_vals]

    return {
        "omega": omega,
        "A_values": a_sorted,
        "I_omega_A": i_vals,
        "renorm_I_over_4w2": [iv / (4.0 * omega * omega) for iv in i_vals],
        "plancherel_truncated": pl["plancherel_truncated"],
        "plancherel_total_est": pl_tot,
        "renorm_plancherel_over_4w2": pl_tot / (4.0 * omega * omega),
        "rel_gaps_to_plancherel": rel_gaps,
    }


def probe_omega_zero_l2_divergence(
    omegas: Sequence[float] = (0.75, 0.35, 0.25, 0.12, 0.06, 0.03),
    A_ref: int = 40,
    dps: int = 26,
) -> List[Dict[str, float]]:
    """
    Demonstrate why I_omega(inf) -> 0 as omega -> 0+ while the renormalized defect
    energy I_omega(inf) / (4*omega^2) = int |D_omega(x)|^2 dx diverges due to
    critical-line poles of xi'(1/2 - i u) / xi(1/2 - i u) / u not in L^2(R).
    """
    records: List[Dict[str, float]] = []
    for w in omegas:
        prof = compute_suzuki_l2_energy_profile(w, a_checkpoints=(10, A_ref), dps=dps)
        pl_tot = float(prof["plancherel_total_est"])
        i_ref = float(prof["I_omega_A"][-1])
        records.append({
            "omega": w,
            "I_omega_Aref": i_ref,
            "I_omega_plancherel": pl_tot,
            "renorm_Aref": i_ref / (4.0 * w * w),
            "renorm_plancherel": pl_tot / (4.0 * w * w),
            "I_over_omega": pl_tot / w,
        })
    return records


# ============================================================================
# Part 2: Two-Scale Rescaled Hankel Difference Operators Delta H_{omega; a, a_1}
# ============================================================================

def _build_rescaled_hankel_matrix(
    a_large: float,
    a_small: float,
    omega: float,
    n_basis: int = 32,
) -> np.ndarray:
    """
    Construct the Galerkin matrix in L^2(-L, L) (L = ln(a_large)) of the unitarily
    rescaled small-domain Hankel operator U_lam H_{omega, a_small} U_lam^*, where
    lam = L / L_1 > 1 (L_1 = ln(a_small)):
        [(U_lam H_{omega,a1} U_lam^*) f_tilde](u)
            = int_{-L}^L (1/lam) * kappa_omega((u + v) / lam) f_tilde(v) dv.
    """
    if a_small <= 1.0 or a_large <= a_small:
        return np.zeros((n_basis, n_basis), dtype=float)
    # Because U_lam maps the orthonormal Legendre basis of L^2(-L_1, L_1) unitarily
    # onto the exact orthonormal Legendre basis of L^2(-L, L), the matrix representation
    # of U_lam H_{omega,a_small} U_lam^* in the [-L, L] Legendre basis is IDENTICAL to
    # the matrix representation of H_{omega,a_small} in the [-L_1, L_1] Legendre basis!
    H_small, _, _ = build_suzuki_hankel_galerkin(a=a_small, omega=omega, n_basis=n_basis)
    return 0.5 * (H_small + H_small.T)


def _build_restricted_hankel_matrix_on_large_basis(
    a_large: float,
    a_small: float,
    omega: float,
    n_basis: int = 32,
) -> np.ndarray:
    """
    Construct the Galerkin matrix in L^2(-L, L) (L = ln(a_large)) of the support-restricted
    operator P_{a_1} H_{omega,a_1} P_{a_1} (extending by 0 outside [-L_1, L_1]).
    """
    L = math.log(a_large)
    L1 = math.log(a_small)
    H_small, _, _ = build_suzuki_hankel_galerkin(a=a_small, omega=omega, n_basis=n_basis)
    # Overlap matrix M_{jk} = int_{-L_1}^{L_1} e_j^{(L)}(t) e_k^{(L_1)}(t) dt
    gl_u, gl_wu = special.roots_legendre(max(64, 2 * n_basis + 10))
    t_pts = L1 * gl_u
    w_pts = L1 * gl_wu
    E_L = np.array(
        [math.sqrt((2 * j + 1) / (2.0 * L)) * special.eval_legendre(j, t_pts / L) for j in range(n_basis)]
    )
    E_L1 = np.array(
        [math.sqrt((2 * k + 1) / (2.0 * L1)) * special.eval_legendre(k, gl_u) for k in range(n_basis)]
    )
    Overlap = (E_L * w_pts[None, :]) @ E_L1.T
    H_restr = Overlap @ H_small @ Overlap.T
    return 0.5 * (H_restr + H_restr.T)


@dataclass
class TwoScaleDiffResult:
    a_large: float
    a_small: float
    omega: float
    norm_H_large: float
    norm_H_small: float
    optimal_alpha_resc: float
    norm_diff_resc: float
    suppression_ratio_resc: float
    optimal_alpha_restr: float
    norm_diff_restr: float
    suppression_ratio_restr: float
    new_integers_activated: List[int]


def analyze_two_scale_difference_operator(
    a_large: float,
    a_small: float,
    omega: float,
    n_basis: int = 32,
) -> TwoScaleDiffResult:
    """
    Compute optimal scaling alpha^* minimizing ||Delta H_{omega; a, a_1}||_2 for BOTH:
      1. Unitary dilation rescaling: H_{omega,a} - alpha * (U_lam H_{omega,a1} U_lam^*)
      2. Isometric support restriction: H_{omega,a} - alpha * (P_{a1} H_{omega,a1} P_{a1})
    """
    H_a, _, _ = build_suzuki_hankel_galerkin(a=a_large, omega=omega, n_basis=n_basis)
    H_a = 0.5 * (H_a + H_a.T)
    H_resc = _build_rescaled_hankel_matrix(a_large, a_small, omega, n_basis=n_basis)
    H_restr = _build_restricted_hankel_matrix_on_large_basis(a_large, a_small, omega, n_basis=n_basis)

    norm_a = float(np.max(np.abs(np.linalg.eigvalsh(H_a))))
    norm_a1 = float(np.max(np.abs(np.linalg.eigvalsh(H_resc))))

    def _opt_alpha(B: np.ndarray) -> Tuple[float, float]:
        def _obj(al: float) -> float:
            return float(np.max(np.abs(np.linalg.eigvalsh(H_a - al * B))))

        res_wide = optimize.minimize_scalar(
            _obj,
            bounds=(0.0, 2.0),
            method="bounded",
            options={"xatol": 1e-12},
        )
        res_near = optimize.minimize_scalar(
            _obj,
            bounds=(0.0, 1e-3),
            method="bounded",
            options={"xatol": 1e-14},
        )
        candidates: List[Tuple[float, float]] = [
            (0.0, _obj(0.0)),
            (2.0, _obj(2.0)),
            (float(res_wide.x), float(res_wide.fun)),
            (float(res_near.x), float(res_near.fun)),
        ]
        for a_val in (1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
            candidates.append((a_val, _obj(a_val)))
        return min(candidates, key=lambda pair: pair[1])

    al_resc, norm_diff_resc = _opt_alpha(H_resc)
    al_restr, norm_diff_restr = _opt_alpha(H_restr)

    n_lo = int(math.floor(a_small * a_small)) + 1
    n_hi = int(math.floor(a_large * a_large))
    new_ints = list(range(n_lo, n_hi + 1))

    return TwoScaleDiffResult(
        a_large=a_large,
        a_small=a_small,
        omega=omega,
        norm_H_large=norm_a,
        norm_H_small=norm_a1,
        optimal_alpha_resc=al_resc,
        norm_diff_resc=norm_diff_resc,
        suppression_ratio_resc=norm_diff_resc / max(norm_a, 1e-12),
        optimal_alpha_restr=al_restr,
        norm_diff_restr=norm_diff_restr,
        suppression_ratio_restr=norm_diff_restr / max(norm_a, 1e-12),
        new_integers_activated=new_ints,
    )


def run_two_scale_sweep(
    omega: float = 0.35,
    a_small: float = 1.25,
    a_large_values: Sequence[float] = (1.35, 1.50, 1.75, 2.05, 2.30),
    n_basis: int = 32,
) -> List[TwoScaleDiffResult]:
    """Sweep a_large across integer thresholds sqrt(2), sqrt(3), 2, sqrt(5)."""
    return [
        analyze_two_scale_difference_operator(a_l, a_small, omega, n_basis=n_basis)
        for a_l in a_large_values
    ]


if __name__ == "__main__":
    import time

    t0 = time.time()
    print("=== Battle 3: a -> +inf Open-Frontier Explorer ===")
    for w in (1.20, 0.75, 0.35, 0.25):
        p = compute_suzuki_l2_energy_profile(w, a_checkpoints=(2, 5, 15, 40, 80), dps=24)
        print(
            f"w={w:.2f}: I_w(40)={p['I_omega_A'][-2]:.6f}, I_w(80)={p['I_omega_A'][-1]:.6f}, "
            f"Planch_est={p['plancherel_total_est']:.6f}, rel_gap@80={p['rel_gaps_to_plancherel'][-1]:.3e}"
        )

    div = probe_omega_zero_l2_divergence()
    print("\n--- omega -> 0+ Divergence of Renormalized Energy I_w / (4 w^2) ---")
    for r in div:
        print(
            f"w={r['omega']:.2f}: I_Planch={r['I_omega_plancherel']:.5f}, "
            f"I_Planch/(4w^2)={r['renorm_plancherel']:.3f}, I_A40/(4w^2)={r['renorm_Aref']:.3f}"
        )

    print("\n--- Two-Scale Difference Operator Delta H_{w; a, a1} (w=0.35, a1=1.25) ---")
    for r in run_two_scale_sweep(omega=0.35, a_small=1.25):
        print(
            f"a={r.a_large:.2f} (new ints={r.new_integers_activated}): "
            f"||H_a||={r.norm_H_large:.6f}, "
            f"||Delta_resc||={r.norm_diff_resc:.5f} (alpha*={r.optimal_alpha_resc:.3f}, ratio={r.suppression_ratio_resc:.3f}), "
            f"||Delta_restr||={r.norm_diff_restr:.5f} (ratio={r.suppression_ratio_restr:.3f})"
        )
    print(f"Elapsed: {time.time() - t0:.2f}s")
