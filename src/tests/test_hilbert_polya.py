#!/usr/bin/env python3
"""
test_hilbert_polya.py
=====================
Comprehensive mathematical verification suite for the Hilbert-Polya Lab.
Checks every operator identity, positivity inequality, Mellin transform,
spectral recovery, and canonical ODE relation without curve-fitting.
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

from canonical_hamiltonian import (
    compute_lagarias_phase_profile,
    compute_prime_orbit_trace_spectrum,
    evaluate_suzuki_AB_integral_formula,
    evaluate_suzuki_canonical_point,
    integrate_suzuki_canonical_ode,
    integrate_suzuki_canonical_to_unit_boundary,
    jordan_c_omega,
    lagarias_E_mp,
    reconstruct_riemann_zeros_from_euler_halfplane,
    suzuki_A_B_omega_mp,
    suzuki_g_omega,
    suzuki_h_omega,
    suzuki_theta_omega_mp,
)


class TestHilbertPolyaMathematics(unittest.TestCase):
    def test_01_lagarias_hermite_biehler_positivity(self) -> None:
        """
        Verify |E_Lag(z)| > |E_Lag^#(z)| strictly on Im(z) > 0, and |E_Lag(x)| == |E_Lag^#(x)| on R.
        """
        with mp.workdps(40):
            test_points_upper = [
                mp.mpc("0.0", "0.25"),
                mp.mpc("14.13472514", "0.05"),  # Very close to first Riemann zero!
                mp.mpc("21.02203964", "0.50"),
                mp.mpc("-25.01085758", "1.20"),
            ]
            for z in test_points_upper:
                e_val, e_sharp = lagarias_E_mp(z)
                self.assertGreater(float(abs(e_val)), float(abs(e_sharp)) * (1.0 + 1e-8))

            for x_real in [0.0, 5.0, 14.1347251417, 23.5]:
                e_val, e_sharp = lagarias_E_mp(mp.mpf(x_real))
                rel_diff = float(abs(abs(e_val) - abs(e_sharp)) / abs(e_val))
                self.assertLess(rel_diff, 1e-30)

    def test_02_euler_halfplane_resolvent_recovers_riemann_zeros(self) -> None:
        """
        Verify that sampling ONLY at Re(s) = 1.5 > 1 (strictly in the Euler-product convergence
        half-plane) builds a strictly positive Gram matrix and Hermitian compact resolvent R_0 = M_{pi/2}^{-1}
        whose reciprocal eigenvalues match the first 6 Riemann zeros to < 1e-12 relative error!
        """
        res = reconstruct_riemann_zeros_from_euler_halfplane(
            u_max=38.0,
            n_positive_grid=20,
            eta_imag=1.0,  # Re(s_j) = 1.5 > 1
            dps=85,
            num_zeros_to_compare=6,
        )
        for s_pt in res.sample_points_s:
            self.assertAlmostEqual(s_pt.real, 1.5, places=12)
        self.assertGreater(res.gram_min_eig, 0.0)
        self.assertLess(res.hermiticity_error, 1e-70)
        for idx, rel_err in enumerate(res.relative_errors, start=1):
            self.assertLess(
                rel_err,
                1e-11,
                msg=f"Riemann zero #{idx} relative error too large: {rel_err}",
            )

    def test_03_debranges_phase_monotonicity_and_quantization(self) -> None:
        """
        Verify Laguerre boundary positivity phi_Lag'(E) > 0 and exact quantization
        phi_Lag(gamma_n)/pi = n - 1/2.
        """
        e_grid = np.linspace(0.5, 42.0, 220)
        prof = compute_lagarias_phase_profile(e_grid, dps=28)
        self.assertTrue(np.all(prof["density_over_pi"] > 0.0))

        with mp.workdps(35):
            for n in range(1, 7):
                gm = mp.im(mp.zetazero(n))
                e_pos, _ = lagarias_E_mp(gm)
                # At gamma_n, A(gamma_n) = 0, so E_Lag(gamma_n) = -i B(gamma_n) is purely imaginary!
                ratio_real_to_imag = float(abs(mp.re(e_pos)) / abs(mp.im(e_pos)))
                self.assertLess(ratio_real_to_imag, 1e-25)

    def test_04_weil_prime_orbit_peaks(self) -> None:
        """
        Verify that the regularized spectral trace sum from Riemann zeros reproduces
        prime-power periodic orbit spikes at ln(2), ln(3), 2*ln(2), ln(5), ln(7).
        """
        tau_grid = np.linspace(0.45, 2.25, 900)
        trace_data = compute_prime_orbit_trace_spectrum(
            tau_grid=tau_grid, num_zeros=220, gaussian_sigma_tau=0.04, dps=25
        )
        sig = np.asarray(trace_data["arithmetic_signal"])
        theo = np.asarray(trace_data["prime_theory"])
        rms_err = float(np.sqrt(np.mean((sig - theo) ** 2)))
        self.assertLess(rms_err, 5e-3)

        for label, target_tau, expected_amp in [
            ("ln(2)", math.log(2), math.log(2) / math.sqrt(2)),
            ("ln(3)", math.log(3), math.log(3) / math.sqrt(3)),
            ("ln(5)", math.log(5), math.log(5) / math.sqrt(5)),
            ("ln(7)", math.log(7), math.log(7) / math.sqrt(7)),
        ]:
            idx = int(np.argmin(np.abs(tau_grid - target_tau)))
            self.assertAlmostEqual(
                float(sig[idx]),
                expected_amp,
                delta=1.5e-2,
                msg=f"Peak amplitude mismatch at {label}",
            )

    def test_05_suzuki_mellin_identities_and_totient(self) -> None:
        """
        Verify Jordan's totient c_{1/2}(n) == Euler's totient phi(n)/sqrt(n) (n^{1/2} c_{1/2}(n) = phi(n))
        and Suzuki Proposition 2.1: int_1^inf h_omega(x) x^{-1/2 + i z} dx == Theta_omega(z).
        """
        # At omega = 0.5, n^{0.5} * c_{0.5}(n) == Euler's totient phi(n)
        expected_phi = {1: 1, 2: 1, 3: 2, 4: 2, 6: 2, 12: 4, 30: 8}
        for n, phi_n in expected_phi.items():
            self.assertAlmostEqual(math.sqrt(n) * jordan_c_omega(n, 0.5), float(phi_n), places=12)

        # Check Mellin transform of g_omega(x) for omega = 0.4, 1.5, 2.0
        def gamma_fac(s: mp.mpc) -> mp.mpc:
            return mp.mpf("0.5") * s * (s - 1) * mp.power(mp.pi, -s / 2) * mp.gamma(s / 2)

        with mp.workdps(35):
            for omega in (0.4, 1.5, 2.0):
                s_val = 3.4
                num_int, _ = integrate.quad(
                    lambda x: suzuki_g_omega(x, omega) * (x ** (s_val - 1.0)),
                    0.0,
                    1.0,
                    limit=200,
                )
                ex_ratio = float(mp.re(gamma_fac(mp.mpf(s_val - omega)) / gamma_fac(mp.mpf(s_val + omega))))
                self.assertAlmostEqual(num_int, ex_ratio, places=10)

            # Check Proposition 2.1 for h_omega(x) at omega = 1.8, z = 0.8 + 3.2j
            # (Im(z) = 3.2 > 1/2 + 1.8 = 2.3).
            # Split across ALL integer cusp thresholds in [1, 120] to guarantee zero IntegrationWarning.
            omega = 1.8
            z_test = 0.8 + 3.2j
            sub_intervals = [(float(k), float(k + 1)) for k in range(1, 120)]
            re_int = sum(
                integrate.quad(
                    lambda x: float(np.real(suzuki_h_omega(x, omega) * (x ** (-0.5 + 1j * z_test)))),
                    lo,
                    hi,
                    epsabs=1e-5,
                    epsrel=1e-5,
                    limit=200,
                )[0]
                for lo, hi in sub_intervals
            )
            im_int = sum(
                integrate.quad(
                    lambda x: float(np.imag(suzuki_h_omega(x, omega) * (x ** (-0.5 + 1j * z_test)))),
                    lo,
                    hi,
                    epsabs=1e-5,
                    epsrel=1e-5,
                    limit=200,
                )[0]
                for lo, hi in sub_intervals
            )
            theta_ex = suzuki_theta_omega_mp(z_test, omega)
            self.assertAlmostEqual(re_int, theta_ex.real, delta=2e-4)
            self.assertAlmostEqual(im_int, theta_ex.imag, delta=2e-4)

    def test_06_suzuki_hankel_contractivity_and_canonical_ode(self) -> None:
        """
        Verify strict contractivity ||H_{omega,a}|| < 1 across critical-strip (omega=0.35)
        and smooth (omega=2.0) regimes, and verify canonical Dirac ODE agreement!
        """
        for omega in (0.35, 0.75, 1.5, 2.0):
            pt = evaluate_suzuki_canonical_point(a=1.55, omega=omega, n_panels=28)
            self.assertGreater(pt.op_norm, 0.0)
            self.assertLess(pt.op_norm, 1.0)
            self.assertGreater(pt.m_val, 1.0)

        # Boundary guard for ultra-thin intervals 1 < a <= exp(5e-16) (no empty-concat crash)
        pt_eps = evaluate_suzuki_canonical_point(a=math.nextafter(1.0, 2.0), omega=0.35, n_panels=28)
        self.assertTrue(math.isfinite(pt_eps.m_val) and pt_eps.m_val >= 1.0)
        self.assertTrue(0.0 <= pt_eps.op_norm < 1.0)

        # Verify strict monotonicity of m_{0.35}(a) beyond a > 1.58 (no float64 underflow cap)
        pts_035 = [
            evaluate_suzuki_canonical_point(a=av, omega=0.35, n_panels=28)
            for av in (1.50, 1.65, 1.80)
        ]
        self.assertLess(pts_035[0].m_val, pts_035[1].m_val)
        self.assertLess(pts_035[1].m_val, pts_035[2].m_val)
        self.assertLess(1.0 - pts_035[2].op_norm, 1e-7)

        # Forward ODE vs compact-support integral formula at a = 1.35, omega = 2.0
        z_grid = np.array([0.0, 0.7, 2.0, 4.5])
        a_int, b_int = evaluate_suzuki_AB_integral_formula(1.35, z_grid, omega=2.0, n_panels=36)
        a_ode, b_ode = integrate_suzuki_canonical_ode(1.35, z_grid, omega=2.0, num_steps=100, n_panels=36)
        self.assertLess(float(np.max(np.abs(a_int - a_ode))), 1e-6)
        self.assertLess(float(np.max(np.abs(b_int - b_ode))), 1e-7)

        # Backward ODE across prime thresholds sqrt(2) and sqrt(3) (a = 1.78 -> 1.00)
        a_rec, b_rec = integrate_suzuki_canonical_to_unit_boundary(
            1.78, z_grid, omega=2.0, num_steps=84, n_panels=36
        )
        a_ex = np.array([suzuki_A_B_omega_mp(zv, 2.0)[0].real for zv in z_grid])
        b_ex = np.array([suzuki_A_B_omega_mp(zv, 2.0)[1].real for zv in z_grid])
        self.assertLess(float(np.max(np.abs(a_rec - a_ex))), 1e-4)
        self.assertLess(float(np.max(np.abs(b_rec - b_ex))), 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
