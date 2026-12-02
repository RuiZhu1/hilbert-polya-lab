#!/usr/bin/env python3
"""
test_phase2_frontier.py
=======================
Comprehensive Phase 2 mathematical-physics verification suite for the Hilbert-Polya Lab:
- Hard Problem A: omega -> 0+ singular limit, von Mangoldt prime comb emergence,
  Suzuki Appendix A smoothed kernels, archimedean Mellin inverse A_inf(x), Cayley bridge,
  Legendre parity reflection limit H_{omega,a} -> R_L, first-order prime-comb operator K_1,
  Carleman scaling m_{omega,Carl}(a) ~ m_tilde_0(a)*omega^{-1/2}, and renormalized Lagarias ODE.
- Hard Problem B: Complex primitive Dirichlet L(s, chi) of both parities (chi_5 odd, chi_7 even),
  functional equation & reality, Hermite-Biehler strict positivity, Euler half-plane
  chiral resolvent spectrum (recovering asymmetric +/- zeros to < 1e-10 relative error),
  and chiral Aharonov-Bohm magnetic-flux Weil periodic-orbit trace transform.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy import integrate

LAB_ROOT = Path(__file__).resolve().parents[2]
for _sub in ("core", "supplement", "scripts"):
    _p = str(LAB_ROOT / "src" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dirichlet_gue_operator import (
    chiral_E_mp,
    completed_Lambda_mp,
    compute_chiral_weil_trace_spectrum,
    diagnose_omitted_b0_pollution,
    make_chi5_odd,
    make_chi7_even,
    reconstruct_chiral_zeros_from_euler_halfplane,
    verify_functional_equation_and_reality,
)
from omega_zero_limit import (
    archimedean_defect_limit_mp,
    build_ibp_hankel_galerkin,
    compute_continuum_m_omega_stieltjes,
    compute_first_order_prime_comb_kernel,
    evaluate_cayley_bridge,
    extract_parity_schur_lagarias_limit,
    extract_renormalized_lagarias_pair,
    renormalized_defect_limit_mp,
    renormalized_defect_omega_mp,
    scaled_c_omega_float,
    suzuki_g_omega_1_mp,
    verify_renormalized_lagarias_ode,
    verify_von_mangoldt_scaling_law,
    von_mangoldt,
)


class TestPhase2Frontier(unittest.TestCase):
    def test_01_von_mangoldt_scaling_and_multi_prime_annihilation(self) -> None:
        """
        Verify lim_{omega->0+} c_omega(n)/(2*omega) = Lambda(n) for all n >= 2:
          - Prime powers n = p^m: linear O(omega) rate (ln p) + (m-1)*(ln p)^2 * omega + O(omega^2),
            and O(omega^2) for primes (m=1).
          - Multi-prime composites n = 6, 10, 12, 14, 15, 30: exact O(omega^{nu(n)-1}) decay to 0.
        """
        n_test = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 25, 27, 30]
        omegas = [1e-2, 1e-3, 1e-4]
        res = verify_von_mangoldt_scaling_law(n_test, omegas)

        for n in n_test:
            info = res[n]
            err_1e2, err_1e3, err_1e4 = info["abs_errors"]
            pred_1e4 = info["expected_leading_errors"][-1]
            self.assertLess(err_1e4, 1e-3)
            self.assertAlmostEqual(err_1e4 / pred_1e4, 1.0, delta=0.02, msg=f"Asymptotic mismatch at n={n}")

            order = info["expected_decay_order"]
            ratio_34 = err_1e3 / err_1e4
            self.assertAlmostEqual(
                ratio_34,
                10.0 ** order,
                delta=0.2 * (10.0 ** order),
                msg=f"Decay order mismatch at n={n}, expected 10^{order}",
            )

        # Explicitly verify n=1 diverges as 1/(2*omega) rather than Lambda(1)=0
        self.assertAlmostEqual(scaled_c_omega_float(1, 1e-4), 5000.0, places=9)

    def test_02_suzuki_appendix_a_defect_and_archimedean_mellin(self) -> None:
        """
        Verify Suzuki Eq. (A.1) closed form for g_omega^{<1>}(x), exact Mellin inverse
        of A_inf(x) matching (gamma'(s)/gamma(s))/(s - 1/2), and pointwise convergence
        D_omega(x) -> D_0(x) on (1, inf) \\ N with von Mangoldt jumps at prime powers only.
        """
        with mp.workdps(45):
            # 1. Verify closed-form g_omega^{<1>}(x) at omega = 0.25, 0.5, 1.0 against Eq. (A.1)
            # At omega=1.0, exact formula is 4*pi*(2 - x - x^{-1/2})
            x0 = mp.mpf("0.42")
            g1_ex = 4 * mp.pi * (2 - x0 - 1 / mp.sqrt(x0))
            self.assertLess(float(abs(suzuki_g_omega_1_mp(x0, mp.mpf("1.0")) - g1_ex)), 1e-40)
            g_half_ex = (2 / mp.sqrt(x0)) * (2 * mp.sqrt(1 - x0 * x0) + mp.log(x0) - mp.log(1 + mp.sqrt(1 - x0 * x0)))
            self.assertLess(float(abs(suzuki_g_omega_1_mp(x0, mp.mpf("0.5")) - g_half_ex)), 1e-40)

            # 2. Verify Mellin transform of A_inf(x) equals (gamma'(s)/gamma(s))/(s - 1/2) at s=2.3, 3.1
            def gamma_fac(s: mp.mpc) -> mp.mpc:
                return mp.mpf("0.5") * s * (s - 1) * mp.power(mp.pi, -s / 2) * mp.gamma(s / 2)

            c_sub = float(mp.euler / 2 + mp.log(8 * mp.pi) / 2 + mp.pi / 4)
            for s_re in (2.4, 3.3):
                s_mp = mp.mpf(s_re)
                rhs = float(mp.re(mp.diff(gamma_fac, s_mp, 1) / gamma_fac(s_mp) / (s_mp - mp.mpf("0.5"))))
                x_cut = 800.0
                lhs, _ = integrate.quad(
                    lambda xv: float(archimedean_defect_limit_mp(mp.mpf(xv))) * (xv ** (-s_re)),
                    1.0,
                    x_cut,
                    epsabs=1e-10,
                    epsrel=1e-10,
                    limit=200,
                )
                # Analytic tail of A_inf(x) = 2 - c_sub * x^{-1/2} + (2/5)*x^{-3} + O(x^{-5})
                # on [x_cut, inf) (both -2/x and x^{-2} cancel identically!):
                tail_approx = (
                    2.0 * (x_cut ** (1.0 - s_re)) / (s_re - 1.0)
                    - c_sub * (x_cut ** (0.5 - s_re)) / (s_re - 0.5)
                )
                self.assertAlmostEqual(lhs + tail_approx, rhs, delta=1e-9)

            # 3. Pointwise convergence D_omega(x) -> D_0(x) at O(omega) rate
            for xv in (1.5, 2.5, 3.5, 6.5):
                x_mp = mp.mpf(str(xv))
                d0 = renormalized_defect_limit_mp(x_mp)
                err_1 = float(abs(renormalized_defect_omega_mp(x_mp, mp.mpf("1e-2")) - d0))
                err_2 = float(abs(renormalized_defect_omega_mp(x_mp, mp.mpf("1e-3")) - d0))
                self.assertLess(err_2, 5e-4)
                self.assertAlmostEqual(err_1 / err_2, 10.0, delta=0.3)

            # 4. Jump size across integers: Lambda(n)/n in D_0(x) (and Lambda(n)/sqrt(n) in sqrt(x)*D_0(x))
            #    at prime powers n=2,3,4,5, and ZERO jump at n=6!
            eps = mp.mpf("1e-6")
            for n in (2, 3, 4, 5, 6):
                jump = float(
                    renormalized_defect_limit_mp(mp.mpf(n) - eps)
                    - renormalized_defect_limit_mp(mp.mpf(n) + eps)
                )
                expected_jump = von_mangoldt(n) / float(n)
                self.assertAlmostEqual(jump, expected_jump, delta=1e-4)

    def test_03_cayley_transform_bridge_and_expansion_order(self) -> None:
        """
        Verify exact Cayley-transform bridge:
          - (1 - Theta_omega)/(2*omega) -> xi'/xi at O(omega),
          - (1/omega)*(1 - Theta_omega)/(1 + Theta_omega) -> xi'/xi at O(omega^2),
          - (1 - Theta_Lag)/(1 + Theta_Lag) == -i*B_Lag/A_Lag == xi'/xi to < 1e-50.
        """
        pts = evaluate_cayley_bridge(z=2.1 + 0.4j, omegas=[0.08, 0.02, 0.005], dps=65)
        self.assertLess(pts[0].lagarias_cayley_err, 1e-50)
        self.assertLess(pts[0].lagarias_ratio_err, 1e-50)

        # Raw ratio scales by factor ~4 when omega drops by factor 4 (O(omega))
        self.assertAlmostEqual(pts[0].raw_ratio_err / pts[1].raw_ratio_err, 4.0, delta=0.1)
        self.assertAlmostEqual(pts[1].raw_ratio_err / pts[2].raw_ratio_err, 4.0, delta=0.05)

        # Cayley-symmetrized ratio scales by factor ~16 when omega drops by factor 4 (O(omega^2))
        self.assertAlmostEqual(pts[0].cayley_ratio_err / pts[1].cayley_ratio_err, 16.0, delta=0.5)
        self.assertAlmostEqual(pts[1].cayley_ratio_err / pts[2].cayley_ratio_err, 16.0, delta=0.1)

    def test_04_parity_reflection_limit_k1_and_renormalized_lagarias_ode(self) -> None:
        """
        Verify:
          1. ||H_{omega,a}|| < 1 strictly down to omega = 0.005 via zero-cancellation IBP;
          2. [H_{omega,a}]_{jk} -> (-1)^k delta_{jk} = [R_L]_{jk} and (H - R_L)/(2*omega) -> K_1;
          3. Parity block definiteness K_{++} < 0, K_{--} > 0;
          4. Renormalized Lagarias canonical ODE consistency at a = 1.18.
        """
        a = 1.55
        n_b = 12
        k1_data = compute_first_order_prime_comb_kernel(a=a, n_basis=n_b, dps=36)
        self.assertLess(k1_data["K_pp_max_eig"], 0.0)
        self.assertGreater(k1_data["K_mm_min_eig"], 0.0)

        ibp_02 = build_ibp_hankel_galerkin(a=a, omega=0.02, n_basis=n_b, dps=36)
        ibp_005 = build_ibp_hankel_galerkin(a=a, omega=0.005, n_basis=n_b, dps=36)
        self.assertLess(ibp_02["op_norm"], 1.0)
        self.assertLess(ibp_005["op_norm"], 1.0)

        err_r_02 = float(np.max(np.abs(ibp_02["H"] - ibp_02["R_L"])))
        err_r_005 = float(np.max(np.abs(ibp_005["H"] - ibp_005["R_L"])))
        self.assertLess(err_r_005, 0.02)
        self.assertAlmostEqual(err_r_02 / err_r_005, 4.0, delta=0.2)

        k1_02 = (ibp_02["H"] - ibp_02["R_L"]) / (2.0 * 0.02)
        k1_005 = (ibp_005["H"] - ibp_005["R_L"]) / (2.0 * 0.005)
        err_k1_02 = float(np.max(np.abs(k1_02 - k1_data["K1"])))
        err_k1_005 = float(np.max(np.abs(k1_005 - k1_data["K1"])))
        self.assertLess(err_k1_005, 5e-3)
        self.assertAlmostEqual(err_k1_02 / err_k1_005, 4.0, delta=0.2)

        # Carleman Dirac spinor ODE vs direct parity-Schur extraction at omega = 0.50 (a: 1.03 -> 1.18)
        ode_res = verify_renormalized_lagarias_ode(
            a_start=1.03, a_end=1.18, omega_ref=0.50, z_vals=(0.0, 1.0, 3.0, 6.0), n_basis=32, num_a_steps=28
        )
        max_rel_A = float(np.max(np.abs(ode_res["A_ode"] - ode_res["A_direct"]) / np.abs(ode_res["A_direct"])))
        self.assertLess(max_rel_A, 1.5e-3)
        max_err_m2B = float(np.max(np.abs(ode_res["m2_B_ode"] - ode_res["m2_B_direct"])))
        self.assertLess(max_err_m2B, 1.2e-3)

        # Verify invariance of (A_norm, m_norm^2 B_norm) across decreasing omega -> 0+
        p_025 = extract_renormalized_lagarias_pair(a=1.18, omega=0.25, z_vals=[0.0, 1.0], n_basis=28, dps=36)
        p_012 = extract_renormalized_lagarias_pair(a=1.18, omega=0.12, z_vals=[0.0, 1.0], n_basis=28, dps=36)
        self.assertLess(abs(p_025["m2_B"][1] - p_012["m2_B"][1]), 5e-4)

        # Verify pure omega = 0+ parity Schur-complement extraction directly from (R_L, K_1, b_0)
        z_test = [0.0, 1.0, 3.0, 6.0]
        schur0 = extract_parity_schur_lagarias_limit(a=1.18, z_vals=z_test, n_basis=28, dps=36)
        p_001 = extract_renormalized_lagarias_pair(a=1.18, omega=0.01, z_vals=z_test, n_basis=28, dps=36)
        self.assertLess(float(np.max(np.abs(schur0["A_schur0"] - p_001["A_norm"]))), 5e-5)
        self.assertLess(float(np.max(np.abs(schur0["m2_B_schur0"] - p_001["m2_B"]))), 5e-5)

        # Verify continuum power-coordinate Stieltjes scaling sqrt(omega)*m_omega(a) plateaus cleanly
        for a_chk, lo_b, hi_b in ((1.05, 1.84, 1.90), (1.20, 7.45, 7.70)):
            for w_chk in (0.25, 0.06, 0.015):
                swm = math.sqrt(w_chk) * compute_continuum_m_omega_stieltjes(
                    a=a_chk, omega=w_chk, M_eta=80, M_mid=32, dps=40
                )
                self.assertGreater(swm, lo_b)
                self.assertLess(swm, hi_b)

    def test_05_chiral_dirichlet_functional_eq_reality_and_hermite_biehler(self) -> None:
        """
        Verify for both chi_5 (odd) and chi_7 (even):
          - |tau(chi)| = sqrt(q), |eps(chi)| = 1;
          - Functional equation Lambda(s, chi) == eps(chi) * Lambda(1 - s, conj(chi)) to < 1e-45;
          - Realness of A_chi(x), B_chi(x) on R with B_chi(0) != 0;
          - Strict Hermite-Biehler positivity |E_chi(z)| > |E_chi^#(z)| on Im z > 0
            and unimodularity on Im z = 0.
        """
        for chi in (make_chi5_odd(), make_chi7_even()):
            fe = verify_functional_equation_and_reality(chi, dps=55)
            self.assertLess(fe["tau_norm_err"], 1e-48)
            self.assertLess(fe["eps_unit_err"], 1e-48)
            self.assertLess(fe["max_functional_eq_rel_err"], 1e-45)
            self.assertLess(fe["max_real_axis_imag_rel"], 1e-45)
            self.assertGreater(abs(fe["B0"]), 0.05)

            with mp.workdps(45):
                for z_up in (mp.mpc("0.0", "0.3"), mp.mpc("4.2", "0.1"), mp.mpc("-6.1", "0.5")):
                    e_p, e_s = chiral_E_mp(z_up, chi)
                    self.assertGreater(float(abs(e_p)), float(abs(e_s)) * (1.0 + 1e-7))
                for x_r in (-5.5, 0.0, 4.132904):
                    e_p, e_s = chiral_E_mp(mp.mpf(x_r), chi)
                    self.assertLess(float(abs(abs(e_p) - abs(e_s)) / abs(e_p)), 1e-35)

    def test_06_chiral_gue_resolvent_and_aharonov_bohm_trace(self) -> None:
        """
        Verify for BOTH parities chi_5 (odd) and chi_7 (even):
          - Euler half-plane sampling ONLY at Re(s) = 1.5 > 1 builds strictly positive G > 0
            and exact Hermitian general chiral resolvent R_0(chi) (with B_chi(0) != 0 rank-1 term);
          - Recovers BOTH positive and asymmetric negative critical-line zeros to < 1e-10 rel error;
          - Chiral Weil / Gutzwiller trace matches conj(chi(p^m)) * ln(p)/p^{m/2} peaks
            (including nonzero imaginary chiral flux and exact vanishing at p = q).
        """
        tau_grid = np.linspace(0.45, 2.20, 450)
        for chi in (make_chi5_odd(), make_chi7_even()):
            res = reconstruct_chiral_zeros_from_euler_halfplane(
                chi,
                u_max=26.0,
                n_positive_grid=18,
                eta_imag=1.0,
                dps=100,
                num_pos_compare=5,
                num_neg_compare=5,
            )
            for s_pt in res.sample_points_s:
                self.assertAlmostEqual(s_pt.real, 1.5, places=12)
            self.assertGreater(res.gram_min_eig, 0.0)
            self.assertLess(res.hermiticity_error, 1e-80)

            # Verify broken time-reversal asymmetry |gamma_1^+| != |gamma_1^-|
            self.assertGreater(abs(res.recovered_pos_zeros[0] - abs(res.recovered_neg_zeros[0])), 1.5)

            for err_p in res.rel_errors_pos:
                self.assertGreater(err_p, 0.0)
                self.assertLess(err_p, 1e-18)
            for err_n in res.rel_errors_neg:
                self.assertGreater(err_n, 0.0)
                self.assertLess(err_n, 1e-18)

            # Verify omitting the B_chi(0) rank-1 correction preserves Hermiticity YET injects rank-1 pollution
            poll = diagnose_omitted_b0_pollution(chi, u_max=22.0, n_positive_grid=12, eta_imag=1.0, dps=70)
            self.assertLess(poll["uncorrected_hermiticity_error"], 1e-60)
            self.assertLess(poll["corrected_max_abs_eig"], 1.0)
            self.assertGreater(poll["uncorrected_max_abs_eig"], 1e10)

            # Chiral Weil periodic-orbit trace check (sigma=0.032 cleanly separates p=q from neighbors)
            tr = compute_chiral_weil_trace_spectrum(
                chi, tau_grid=tau_grid, height_bound=175.0, gaussian_sigma_tau=0.032, dps=28
            )
            sig = np.asarray(tr["arithmetic_signal"])
            theo = np.asarray(tr["prime_theory"])
            self.assertLess(float(np.sqrt(np.mean(np.abs(sig - theo) ** 2))), 2e-3)

            # Vanishing peak at conductor p = q (tau = ln(q))!
            idx_q = int(np.argmin(np.abs(tau_grid - math.log(chi.modulus))))
            self.assertLess(abs(sig[idx_q]), 5e-4)
            self.assertLess(abs(sig[idx_q] - theo[idx_q]), 5e-4)

            # Nonzero imaginary chiral signal at p = 2 (tau = ln 2)
            idx_2 = int(np.argmin(np.abs(tau_grid - math.log(2))))
            expected_2 = complex(np.conj(complex(chi(2)))) * math.log(2) / math.sqrt(2)
            self.assertAlmostEqual(float(sig[idx_2].real), expected_2.real, delta=1e-2)
            self.assertAlmostEqual(float(sig[idx_2].imag), expected_2.imag, delta=1e-2)

    def test_07_boundary_and_error_guards(self) -> None:
        """
        Verify boundary conditions (a <= 1.0, omega near 1/2, removable Gamma poles at s=0,-1),
        even-basis parity validation, and Stieltjes consistency at larger omega.
        """
        # 1. a = 1.0 boundary safety across all Phase 2 solvers
        k1_unit = compute_first_order_prime_comb_kernel(a=1.0, n_basis=12)
        self.assertEqual(k1_unit["L"], 0.0)
        self.assertEqual(float(np.max(np.abs(k1_unit["K1"]))), 0.0)

        p_unit = extract_renormalized_lagarias_pair(a=1.0, omega=0.1, z_vals=[0.0, 1.5], n_basis=12, dps=36)
        self.assertEqual(p_unit["m_norm"], 1.0)
        self.assertAlmostEqual(float(p_unit["A_norm"][0]), 0.497, delta=5e-3)

        s_unit = extract_parity_schur_lagarias_limit(a=1.0, z_vals=[0.0, 2.0], n_basis=12, dps=36)
        self.assertEqual(s_unit["at0_zero"], 1.0)
        self.assertAlmostEqual(float(s_unit["m2_B_schur0"][1]), 0.0, places=14)

        ode_unit = verify_renormalized_lagarias_ode(
            a_start=1.0, a_end=1.10, omega_ref=0.50, z_vals=(0.0, 1.0), n_basis=16, num_a_steps=16
        )
        self.assertTrue(np.all(np.isfinite(ode_unit["A_ode"])))

        # 2. Odd / invalid n_basis rejected cleanly rather than corrupting m_carl
        with self.assertRaises(ValueError):
            build_ibp_hankel_galerkin(a=1.20, omega=0.06, n_basis=81)
        with self.assertRaises(ValueError):
            build_ibp_hankel_galerkin(a=1.05, omega=0.1, n_basis=0)

        # 3. Smoothness near omega = 0.5 at high dps
        with mp.workdps(40):
            g_exact = suzuki_g_omega_1_mp(mp.mpf("0.5"), mp.mpf("0.5"))
            g_near = suzuki_g_omega_1_mp(mp.mpf("0.5"), mp.mpf("0.5") + mp.mpf("1e-24"))
            self.assertLess(float(abs(g_near - g_exact)), 1e-20)

        # 4. Stieltjes solver: domain guards (0 < a < sqrt(2)), omega > 0, and 1 < a < sqrt(2) consistency
        for bad_a in (0.0, -0.25, math.sqrt(2.0), 1.55):
            with self.assertRaises(ValueError):
                compute_continuum_m_omega_stieltjes(a=bad_a, omega=0.25)
        with self.assertRaises(ValueError):
            compute_continuum_m_omega_stieltjes(a=1.0, omega=0.0)
        with self.assertRaises(ValueError):
            compute_continuum_m_omega_stieltjes(a=1.20, omega=-0.1)

        self.assertEqual(compute_continuum_m_omega_stieltjes(a=1.0, omega=0.25), 1.0)
        self.assertEqual(compute_continuum_m_omega_stieltjes(a=0.75, omega=0.25), 1.0)

        m_w1 = compute_continuum_m_omega_stieltjes(a=1.05, omega=1.0, M_eta=50, M_mid=24, dps=36)
        m_ibp1 = float(build_ibp_hankel_galerkin(a=1.05, omega=1.0, n_basis=32, dps=36)["m_carl"])
        self.assertAlmostEqual(m_w1, m_ibp1, delta=5e-4)

        m_135_st = compute_continuum_m_omega_stieltjes(a=1.35, omega=1.0, M_eta=70, M_mid=28, dps=38)
        m_135_ibp = float(build_ibp_hankel_galerkin(a=1.35, omega=1.0, n_basis=32, dps=36)["m_carl"])
        self.assertLess(abs(m_135_st - m_135_ibp) / m_135_ibp, 5e-3)
        m_135_small = compute_continuum_m_omega_stieltjes(a=1.35, omega=0.25, M_eta=70, M_mid=28, dps=38)
        self.assertTrue(math.isfinite(m_135_small) and m_135_small > 1.0)
        # Exercise 1e-12 etaR_list deduplication when M_eta == M_mid at omega=1.0 (exact grid collisions)
        m_dedup = compute_continuum_m_omega_stieltjes(a=1.20, omega=1.0, M_eta=36, M_mid=36, dps=36)
        self.assertTrue(math.isfinite(m_dedup) and m_dedup > 1.0)

        # 5. Removable Gamma poles in completed_Lambda_mp & empty tau_grid
        chi5 = make_chi5_odd()
        chi7 = make_chi7_even()
        with mp.workdps(40):
            lam7_0 = completed_Lambda_mp(mp.mpf("0.0"), chi7)
            lam5_m1 = completed_Lambda_mp(mp.mpf("-1.0"), chi5)
            self.assertTrue(mp.isfinite(abs(lam7_0)) and abs(lam7_0) > 0)
            self.assertTrue(mp.isfinite(abs(lam5_m1)) and abs(lam5_m1) > 0)
        empty_tr = compute_chiral_weil_trace_spectrum(chi5, np.array([]), height_bound=20.0, dps=25)
        self.assertEqual(len(empty_tr["arithmetic_signal"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
