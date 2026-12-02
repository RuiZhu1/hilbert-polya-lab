#!/usr/bin/env python3
"""
test_phase3_uncharted.py
========================
Comprehensive Phase 3 verification suite for the Hilbert-Polya Lab:
- Lean 4 ReversePositivity firewall scan (zero RH imports / zero sorry / zero axiom).
- Battle 1: Unconditional mpmath.iv 3-term split contraction certificates (< 1.0)
  for omega in {0.35, 0.25}, independent pure-mp.iv Cholesky check, quadrature
  enclosure verification against mp.quad, larger-a obstruction probe, and
  positive-head vs negative-tail cancellation ratio C_omega(x).
- Battle 2: Strict Python AST prime-free firewall audit (positive & negative injection tests),
  System I S^1 quantum ring resolvent & prime-power periodic-orbit trace emergence,
  System II Vasyunin gcd-cotangent NBB projection (weights -> +/- mu(k),
  d_N^2 * ln N vs Baez-Duarte constant & Suzuki 1/4-shift gap),
  and System III Conrey-Li counterexamples eq. (3.2) & eq. (3.4).
- Battle 3: Suzuki Theorem A.1(2) L^2(1, A) energy convergence to Plancherel,
  omega -> 0+ renormalized L^2 divergence, and two-scale difference operator probe.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import mpmath as mp
import numpy as np

LAB_ROOT = Path(__file__).resolve().parents[2]
for _sub in ("core", "supplement", "scripts"):
    _p = str(LAB_ROOT / "src" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from asymptotic_cancellation_explorer import (
    analyze_two_scale_difference_operator,
    compute_suzuki_l2_energy_profile,
    probe_omega_zero_l2_divergence,
)
from prime_free_emergence import (
    audit_prime_free_ast,
    build_ring_resolvent_spectrum,
    compute_ring_orbit_trace_pure_integer,
    diagnose_nbb_vs_mobius_and_suzuki_gap,
    extract_ring_critical_zeros_pure_integer,
    solve_nbb_vasyunin_projection,
    vasyunin_gram_entry_pure_integer,
    verify_conrey_li_obstruction,
)
from unconditional_reverse_positivity import (
    _assemble_galerkin_blocks_iv,
    _enclose_cusp_schur_iv,
    _enclose_hs_smooth_sq_iv,
    _partition_breakpoints_iv,
    build_galerkin_matrix_iv,
    certify_suzuki_contraction_iv,
    g_tilde_jet2,
    make_iv_kernel_params,
    measure_cancellation_ratio_profile,
    verify_symm_op_norm_cholesky_iv,
)


class TestPhase3Uncharted(unittest.TestCase):
    def test_01_lean_reverse_positivity_firewall_and_zero_sorry(self) -> None:
        """
        Verify ReversePositivity.lean obeys strict import firewall (no Statements,
        no RiemannZetaZerosOnLine / DirichletLZerosOnLine, zero sorry/axiom/opaque),
        and AxiomCheck.lean registers all ReversePositivity theorems.
        """
        rev_path = LAB_ROOT / "lean" / "HilbertPolya" / "ReversePositivity.lean"
        ax_path = LAB_ROOT / "lean" / "HilbertPolya" / "AxiomCheck.lean"
        self.assertTrue(rev_path.exists())
        rev_src = rev_path.read_text(encoding="utf-8")
        ax_src = ax_path.read_text(encoding="utf-8")

        forbidden = (
            "HilbertPolya.Statements",
            "RiemannZetaZerosOnLine",
            "DirichletLZerosOnLine",
            "PrimitiveDirichletLZerosOnLine",
            "sorry",
            "axiom ",
            "opaque ",
            "native_decide",
            "admit",
        )
        for token in forbidden:
            self.assertNotIn(token, rev_src, msg=f"Forbidden token '{token}' found in ReversePositivity.lean")

        expected_theorems = (
            "nbb_approx_lower_bound",
            "nbb_zeta_zero_lower_bound",
            "zero_free_right_of_half_of_dense_approx",
            "critical_line_zeros_of_dense_approx_and_symm",
            "upper_half_zero_free_of_strict_hermiteBiehler",
            "real_part_zeros_only_of_strict_hermiteBiehler",
            "critical_line_zeros_of_strict_hermiteBiehler",
            "cayley_re_pos_iff_norm_lt_one",
            "suzuki_inner_zero_free_right",
            "suzuki_inner_family_critical_line",
            "norm_le_of_tendsto_truncation",
            "strict_contraction_of_three_term_split",
            "one_sub_and_one_add_accretive_of_strict_contraction",
            "one_sub_and_one_add_injective_of_strict_contraction",
            "cayley_operator_accretive_of_strict_contraction",
        )
        for thm in expected_theorems:
            self.assertIn(f"theorem {thm}", rev_src)
            self.assertIn(f"HilbertPolya.ReversePositivity.{thm}", ax_src)

    def test_02_battle1_unconditional_mp_iv_contraction_and_enclosure(self) -> None:
        """
        Verify:
          1. mp.iv interval enclosures contain high-precision mp.quad reference values;
          2. Independent pure-mp.iv Cholesky matches Rump-Weyl spectral bound on test matrix;
          3. All 6 certified critical-strip pairs (omega in {0.35, 0.25}, a in {1.05, 1.15, 1.25})
             strictly satisfy empirical_norm <= op_norm_upper_iv < 1.0 with zero RH assumptions;
          4. Larger-a frontier point (a=1.45, omega=0.35) shows empirical < 1 while 3-term UB > 1;
          5. Positive-head vs negative-tail cancellation C_omega^{<1>}(x) decays as x^{-(omega+1/2)}.
        """
        # 1. Cross-check pure mp.iv Cholesky on synthetic 36x36 matrix AND actual M=144 Suzuki Galerkin matrix
        with mp.workdps(35):
            mp.iv.dps = 35
            m_dim = 36
            H_test = [
                [mp.iv.mpf(0.15 / (abs(i - j) + 1)) * ((-1) ** (i + j)) for j in range(m_dim)]
                for i in range(m_dim)
            ]
            # True operator norm is ~0.8493005: Cholesky must certify mu=0.90 and reject mu=0.80
            self.assertTrue(verify_symm_op_norm_cholesky_iv(H_test, mp.iv.mpf("0.90")))
            self.assertFalse(verify_symm_op_norm_cholesky_iv(H_test, mp.iv.mpf("0.80")))

            # Actual Suzuki Galerkin matrix at (omega=0.35, a=1.05, n_cells=48 -> M=144)
            H_real_144 = build_galerkin_matrix_iv(a=1.05, omega=0.35, eps=0.005, n_cells=48, poly_deg=2, dps=35)
            c_144 = certify_suzuki_contraction_iv(a=1.05, omega=0.35, eps=0.005, n_cells=48, poly_deg=2, dps=35)
            gal_ub_144 = c_144.galerkin_op_norm_iv[1]
            self.assertTrue(verify_symm_op_norm_cholesky_iv(H_real_144, mp.iv.mpf(str(gal_ub_144 + 1e-12))))
            self.assertFalse(verify_symm_op_norm_cholesky_iv(H_real_144, mp.iv.mpf(str(gal_ub_144 - 0.01))))

            # Reject unsupported poly_deg > 2 cleanly
            with self.assertRaises(ValueError):
                certify_suzuki_contraction_iv(a=1.05, omega=0.35, eps=0.005, n_cells=12, poly_deg=3, dps=30)

            # Verify Schur cusp & smooth HS enclosures strictly bracket mp.quad at (a=1.05, w=0.35, eps=0.01)
            L_iv = mp.iv.log(mp.iv.mpf("1.05"))
            eps_iv = mp.iv.mpf("0.01")
            params = make_iv_kernel_params("0.35", 1)
            f_eps_iv = params.c_norm_iv[0] * g_tilde_jet2(eps_iv, params, need_derivs=False)[0]
            f_eps = [f_eps_iv]
            schur_iv = _enclose_cusp_schur_iv(L_iv, eps_iv, 1, f_eps, params)
            hs_iv = _enclose_hs_smooth_sq_iv(L_iv, eps_iv, 1, f_eps, params)

            L_m = mp.log(mp.mpf("1.05"))
            eps_m = mp.mpf("0.01")
            f_eps_m = mp.mpf("0.5") * (mp.mpf(f_eps_iv.a) + mp.mpf(f_eps_iv.b))

            def _f_mid(t: mp.mpf) -> mp.mpf:
                val = params.c_norm_iv[0] * g_tilde_jet2(mp.iv.mpf(t), params, need_derivs=False)[0]
                return mp.mpf("0.5") * (mp.mpf(val.a) + mp.mpf(val.b))

            q_cusp = mp.quad(
                lambda t: abs(_f_mid(t) - (2 * (t / eps_m) - (t / eps_m) ** 2) * f_eps_m),
                [mp.mpf("1e-18"), mp.mpf("1e-10"), mp.mpf("1e-5"), mp.mpf("1e-3"), eps_m],
            )
            q_hs = mp.quad(
                lambda t: (2 * L_m - t)
                * (
                    ((2 * (t / eps_m) - (t / eps_m) ** 2) * f_eps_m if t < eps_m else _f_mid(t))
                    ** 2
                ),
                [mp.mpf(0), eps_m, 2 * L_m],
            )
            self.assertLessEqual(mp.mpf(schur_iv.a), q_cusp)
            self.assertGreaterEqual(mp.mpf(schur_iv.b), q_cusp)
            self.assertLess(float(schur_iv.b - schur_iv.a), 1e-3)
            self.assertLessEqual(mp.mpf(hs_iv.a), q_hs)
            self.assertGreaterEqual(mp.mpf(hs_iv.b), q_hs)
            self.assertLess(float(hs_iv.b - hs_iv.a), 1e-4)

        # 2. Certified critical-strip pairs (strictly < 1.0!) with runtime zero-zeta guard
        certified_pairs = [
            (0.35, 1.05, 0.005, 48),
            (0.35, 1.15, 0.010, 96),
            (0.35, 1.25, 0.012, 230),
            (0.25, 1.05, 0.005, 48),
            (0.25, 1.15, 0.010, 110),
            (0.25, 1.25, 0.010, 320),
        ]
        orig_zeta, orig_zetazero = mp.zeta, mp.zetazero

        def _forbid_zeta(*_args, **_kwargs):
            raise AssertionError("zeta/zetazero must NEVER be called during Battle 1 certification!")

        mp.zeta = _forbid_zeta
        mp.zetazero = _forbid_zeta
        try:
            for w, a, eps, nc in certified_pairs:
                cert = certify_suzuki_contraction_iv(a=a, omega=w, eps=eps, n_cells=nc, poly_deg=2, dps=35)
                self.assertTrue(cert.is_certified_lt_one, msg=f"Failed <1 at w={w}, a={a}: UB={cert.op_norm_upper_iv}")
                self.assertLess(cert.op_norm_upper_iv, 1.0)
                self.assertGreater(cert.margin_below_one_iv, 0.0)
                self.assertTrue(cert.empirical_consistent)
                self.assertLessEqual(cert.empirical_galerkin_norm, cert.op_norm_upper_iv)

                with mp.workdps(35):
                    mp.iv.dps = 35
                    _, _, _, blocks_mid, _ = _assemble_galerkin_blocks_iv(a, w, eps, nc, 2, 35)
                d = 3
                m_dim_c = nc * d
                h_mid = np.zeros((m_dim_c, m_dim_c), dtype=float)
                for j in range(nc):
                    for k in range(nc):
                        h_mid[j * d : (j + 1) * d, k * d : (k + 1) * d] = blocks_mid[j + k]
                h_mid = 0.5 * (h_mid + h_mid.T)
                frob_mid_sq = float(np.sum(h_mid * h_mid))
                self.assertLessEqual(cert.galerkin_frob_sq_iv[0], frob_mid_sq)
                self.assertLessEqual(frob_mid_sq, cert.galerkin_frob_sq_iv[1])
                self.assertLess(cert.galerkin_frob_sq_iv[0], cert.galerkin_frob_sq_iv[1])
        finally:
            mp.zeta = orig_zeta
            mp.zetazero = orig_zetazero

        # 3. Frontier obstruction check (a = 1.45 > sqrt(2), omega = 0.35)
        front = certify_suzuki_contraction_iv(a=1.45, omega=0.35, eps=0.010, n_cells=90, poly_deg=2, dps=32)
        self.assertLess(front.empirical_galerkin_norm, 1.0)
        self.assertGreater(front.op_norm_upper_iv, 1.0)

        # 3b. Interval hygiene & boundary edge cases:
        #   - _partition_breakpoints_iv separates uncertain outer boundaries ("boundary")
        #     from interior kernel breakpoints ("corner"), including overlapping boundaries
        #   - _enclose_cusp_schur_iv safely handles sig_hi straddling delta = 1e-18
        #   - certify_suzuki_contraction_iv safely handles a = sqrt(2) and eps < h
        with mp.workdps(35):
            mp.iv.dps = 35
            segs = _partition_breakpoints_iv(
                interior_bps=[mp.iv.mpf(["0.50", "0.51"])],
                lo_iv=mp.iv.mpf(["0.00", "0.02"]),
                hi_iv=mp.iv.mpf(["0.98", "1.00"]),
            )
            self.assertEqual([s[0] for s in segs], ["boundary", "smooth", "corner", "smooth", "boundary"])

            overlap_segs = _partition_breakpoints_iv(
                interior_bps=[mp.iv.mpf(["0.40", "0.45"])],
                lo_iv=mp.iv.mpf(["0.00", "0.60"]),
                hi_iv=mp.iv.mpf(["0.50", "1.00"]),
            )
            self.assertEqual(len(overlap_segs), 1)
            self.assertEqual(overlap_segs[0][0], "boundary")

            params_edge = make_iv_kernel_params("0.35", 1)
            eps_edge = mp.iv.mpf("0.01")
            f_edge = [params_edge.c_norm_iv[0] * g_tilde_jet2(eps_edge, params_edge, need_derivs=False)[0]]
            # Choose a so 2*ln(a) straddles delta = 1e-18
            L_edge = mp.iv.mpf(["0.4e-18", "0.8e-18"])
            sch_edge = _enclose_cusp_schur_iv(L_edge, eps_edge, 1, f_edge, params_edge)
            self.assertEqual(mp.mpf(sch_edge.a), mp.mpf(0))
            self.assertGreater(mp.mpf(sch_edge.b), mp.mpf(0))

        cert_sqrt2 = certify_suzuki_contraction_iv(a=math.sqrt(2.0), omega=0.35, eps=0.01, n_cells=32, poly_deg=2, dps=32)
        self.assertTrue(math.isfinite(cert_sqrt2.op_norm_upper_iv))
        self.assertTrue(cert_sqrt2.empirical_consistent)

        cert_small_eps = certify_suzuki_contraction_iv(a=1.05, omega=0.35, eps=0.001, n_cells=16, poly_deg=2, dps=35)
        self.assertTrue(math.isfinite(cert_small_eps.op_norm_upper_iv))
        self.assertLess(cert_small_eps.galerkin_op_norm_iv[1], 0.60)
        self.assertLess(cert_small_eps.op_norm_upper_iv, 1.10)
        self.assertTrue(cert_small_eps.empirical_consistent)

        # eps < h / 10 (a=1.15, n_cells=48 -> h ~ 0.0058, eps=2e-4) and ultra-tiny eps=1e-9:
        # geometric cusp grading prevents Jet2 blowup in both Galerkin and HS bounds
        cert_tiny_eps = certify_suzuki_contraction_iv(a=1.15, omega=0.35, eps=2e-4, n_cells=48, poly_deg=2, dps=35)
        self.assertLess(cert_tiny_eps.galerkin_op_norm_iv[1], 0.90)
        self.assertTrue(cert_tiny_eps.empirical_consistent)

        cert_nano_eps = certify_suzuki_contraction_iv(a=1.15, omega=0.35, eps=1e-9, n_cells=48, poly_deg=2, dps=35)
        self.assertLess(cert_nano_eps.galerkin_op_norm_iv[1], 0.96)
        self.assertLess(cert_nano_eps.hs_tail_iv[1], 40.0)
        self.assertTrue(cert_nano_eps.empirical_consistent)

        # Wide cells (span > 0.06) starting right at ln(n) + eps (e.g. n_cells=1 or a=2.0, n_cells=20):
        # left-endpoint near-cusp geometric grading must prevent Jet2 blowup
        cert_wide_1 = certify_suzuki_contraction_iv(a=1.05, omega=0.35, eps=1e-4, n_cells=1, poly_deg=2, dps=35)
        self.assertLess(cert_wide_1.galerkin_op_norm_iv[1], 0.75)
        self.assertTrue(cert_wide_1.empirical_consistent)

        cert_wide_a2 = certify_suzuki_contraction_iv(a=2.0, omega=0.35, eps=0.01, n_cells=20, poly_deg=2, dps=35)
        self.assertLess(cert_wide_a2.galerkin_op_norm_iv[1], 1.2)
        self.assertTrue(cert_wide_a2.empirical_consistent)

        # 4. Cancellation ratio scaling C_omega^{<1>}(x) ~ x^{-(omega + 1/2)}
        canc = measure_cancellation_ratio_profile(
            x_grid=(10.5, 40.5, 160.5, 640.5, 1800.5),
            omegas=(0.25, 0.35, 0.75),
            dps=30,
        )
        for w_str, d in canc["by_omega"].items():
            self.assertAlmostEqual(
                d["empirical_slope_C_smoothed"],
                d["theoretical_slope_C_smoothed"],
                delta=0.08,
                msg=f"Cancellation slope mismatch at omega={w_str}",
            )
            self.assertLess(d["C_smoothed"][-1], d["C_smoothed"][0])

    def test_03_battle2_ast_firewall_and_system_i_ring_emergence(self) -> None:
        """
        Verify:
          1. AST static firewall passes with zero violations on prime_free_emergence.py;
          2. Negative AST checks catch injected zeta, mobius, and hardcoded prime lists;
          3. System I S^1 ring resolvent @ Re(s)=1.5 recovers top 6 zeros to < 1e-9 rel error;
          4. System I critical-line spectrum produces sharp prime-power peaks at ln(2), ln(3),
             2*ln(2), ln(5), ln(7) while suppressing composite ln(6).
        """
        ast_ok = audit_prime_free_ast()
        self.assertTrue(ast_ok["passed"], msg=f"AST audit violations: {ast_ok['violations']}")
        self.assertGreaterEqual(len(ast_ok["audited_functions"]), 10)

        # Negative AST injection tests (including module-level prime globals, dynamic getattr, canonical_hamiltonian import, aliased substring imports)
        for bad_code in (
            "def f(x):\n    return mp.zeta(x)\n",
            "def f():\n    p = (2, 3, 5, 7, 11)\n    return p\n",
            "def f(n):\n    return mobius(n)\n",
            "HIDDEN_P = [2, 3, 5, 7]\ndef f():\n    return sum(HIDDEN_P)\n",
            "def f(obj):\n    return getattr(obj, 'z')\n",
            "from canonical_hamiltonian import xi_mp\ndef f(x):\n    return xi_mp(x)\n",
            "from some_mod import custom_zeta as safe\ndef f(x):\n    return safe(x)\n",
            "from my_zeta_helpers import helper as safe\ndef f(x):\n    return safe(x)\n",
        ):
            bad_res = audit_prime_free_ast(source_code=bad_code, builder_names=("f",))
            self.assertFalse(bad_res["passed"], msg=f"AST audit failed to catch: {bad_code}")

        # System I: S^1 ring resolvent @ Re(s) = 1.5
        ring_res = build_ring_resolvent_spectrum(u_max=36.0, n_positive_grid=20, eta_imag=1.0, dps=85, num_zeros=6)
        self.assertGreater(ring_res.gram_min_eig, 0.0)
        self.assertLess(ring_res.hermiticity_error, 1e-70)
        self.assertAlmostEqual(ring_res.xi_half, 0.497120778188, places=9)
        with mp.workdps(30):
            exact_6 = [float(mp.im(mp.zetazero(k))) for k in range(1, 7)]
        for rec, ex in zip(ring_res.recovered_zeros, exact_6):
            self.assertLess(abs(rec - ex) / ex, 1e-9)

        # System I: Pure-integer critical-line periodic-orbit trace emergence (ALL zeros < 150 to < 1e-11)
        ring_zeros = extract_ring_critical_zeros_pure_integer(e_max=150.0, dps=95)
        with mp.workdps(30):
            exact_below_150 = [float(mp.im(mp.zetazero(k))) for k in range(1, 60) if float(mp.im(mp.zetazero(k))) < 150.0]
        self.assertEqual(len(ring_zeros), len(exact_below_150))
        for rz_val, ex_val in zip(ring_zeros, exact_below_150):
            self.assertLess(abs(rz_val - ex_val) / ex_val, 1e-11)
        tau_grid = np.linspace(0.45, 2.25, 720)
        tr = compute_ring_orbit_trace_pure_integer(tau_grid, ring_zeros, gaussian_sigma_tau=0.05)
        sig = tr["orbit_signal"]
        for pos, expected_amp in (
            (math.log(2), math.log(2) / math.sqrt(2)),
            (math.log(3), math.log(3) / math.sqrt(3)),
            (2 * math.log(2), math.log(2) / 2.0),
            (math.log(5), math.log(5) / math.sqrt(5)),
            (math.log(7), math.log(7) / math.sqrt(7)),
        ):
            val = float(sig[int(np.argmin(np.abs(tau_grid - pos)))])
            self.assertAlmostEqual(val, expected_amp, delta=0.05)
        # Composite n=6 must remain suppressed near 0
        val_6 = float(sig[int(np.argmin(np.abs(tau_grid - math.log(6))))])
        self.assertLess(abs(val_6), 0.12)

    def test_04_battle2_system_ii_vasyunin_and_system_iii_conrey_li(self) -> None:
        """
        Verify:
          1. Vasyunin gcd-cotangent inner product matches direct series/integral at (2,4) & (3,5);
          2. NBB projection weights spontaneously match Mobius signs on low squarefree k,
             suppress squareful integers, and track 2 + gamma_EM - ln(4*pi) with exact
             1.8568e-5 critical-line shift gap from Suzuki's sum rule;
          3. Conrey-Li eq. (3.2) fails at the 34th zero (-5.389100507182945e-69 < 0) while
             zeros 1..33 remain positive, and eq. (3.4) fails at w=-282 (-0.000131957... < 0).
        """
        # Vasyunin exact inner product spot check against direct period-sum integral at (2,4) & (3,5)
        with mp.workdps(45):
            cache = {}
            v24 = vasyunin_gram_entry_pure_integer(2, 4, cache)
            dir_24 = (
                mp.quad(lambda w: 2 * w * w / (w * w), [mp.mpf("0.25"), mp.mpf("0.5")])
                + mp.quad(lambda w: w * (2 * w - 1) / (w * w), [mp.mpf("0.5"), mp.mpf("1.0")])
                + mp.quad(lambda w: w * 2 * w * mp.psi(1, 1 + w), [mp.mpf(0), mp.mpf("0.5")])
                + mp.quad(lambda w: w * (2 * w - 1) * mp.psi(1, 1 + w), [mp.mpf("0.5"), mp.mpf(1)])
            ) / 4
            self.assertLess(float(abs(v24 - dir_24)), 1e-35)

            v35 = vasyunin_gram_entry_pure_integer(3, 5, cache)
            # Direct int_0^1 {1/(3x)}{1/(5x)} dx via t = 15*(m + w), w in [0, 1]
            u_bps = sorted(set(
                [mp.mpf(1) / 15]
                + [mp.mpf(k) / 5 for k in range(6)]
                + [mp.mpf(k) / 3 for k in range(4)]
            ))
            dir_35_tail = sum(
                mp.quad(
                    lambda w, lo=u_bps[i]: ((5 * w) - mp.floor(5 * lo + mp.mpf("1e-12")))
                    * ((3 * w) - mp.floor(3 * lo + mp.mpf("1e-12")))
                    * mp.psi(1, 1 + w),
                    [u_bps[i], u_bps[i + 1]],
                )
                for i in range(len(u_bps) - 1)
            )
            m0_bps = [p for p in u_bps if p >= mp.mpf(1) / 15]
            dir_35_m0 = sum(
                mp.quad(
                    lambda w, lo=m0_bps[i]: ((5 * w) - mp.floor(5 * lo + mp.mpf("1e-12")))
                    * ((3 * w) - mp.floor(3 * lo + mp.mpf("1e-12")))
                    / (w * w),
                    [m0_bps[i], m0_bps[i + 1]],
                )
                for i in range(len(m0_bps) - 1)
            )
            dir_35 = (dir_35_m0 + dir_35_tail) / 15
            self.assertLess(float(abs(v35 - dir_35)), 1e-35)

        # System II: Vasyunin NBB projection (and confirm pure-integer builder carries no BD zeta metadata)
        proj_pure = solve_nbb_vasyunin_projection(10, dps=45)
        self.assertFalse(hasattr(proj_pure, "baez_duarte_asymptotic"))
        diag = diagnose_nbb_vs_mobius_and_suzuki_gap(n_values=(10, 30, 60), dps=55)
        recs = diag["nbb_records"]
        self.assertLess(recs[-1]["d_sq"], recs[0]["d_sq"])
        self.assertEqual(recs[-1]["low_sqfree_sign_matches"], recs[-1]["low_sqfree_total"])
        self.assertLess(recs[-1]["low_nonsqfree_rms"], 0.12)
        self.assertAlmostEqual(diag["baez_duarte_const"], 0.0461914179322, places=10)
        self.assertAlmostEqual(diag["suzuki_sum_rule"], 0.0462099862308, places=10)
        self.assertAlmostEqual(diag["critical_shift_gap"], 1.85682986e-5, places=10)

        # System III: Conrey-Li counterexamples
        cl = verify_conrey_li_obstruction(dps=110)
        self.assertTrue(cl["zeros_1_to_33_all_nonneg"])
        self.assertTrue(cl["zero_34_is_negative"])
        self.assertAlmostEqual(cl["rho34_imag"], 111.02953554316967, places=10)
        rel_err_32 = abs(cl["eq32_at_34th_zero"] - (-5.389100507182945e-69)) / 5.389100507182945e-69
        self.assertLess(rel_err_32, 1e-12)
        self.assertTrue(cl["eq34_is_negative"])
        self.assertAlmostEqual(cl["eq34_at_w_minus_282"], -0.000131957293, places=8)

    def test_05_battle3_asymptotic_cancellation_and_two_scale_explorer(self) -> None:
        """
        Verify:
          1. Suzuki Theorem A.1(2) energy I_omega(A) converges toward Plancherel integral;
          2. Renormalized energy I_omega / (4*omega^2) diverges as omega -> 0+;
          3. Two-scale difference operator suppresses shared core while leaving new integer
             activations n > a_1^2 unresolved.
        """
        for w, tol in ((1.20, 0.02), (0.75, 0.04)):
            prof = compute_suzuki_l2_energy_profile(w, a_checkpoints=(5, 20, 60), dps=24)
            i_vals = prof["I_omega_A"]
            self.assertLess(i_vals[0], i_vals[1])
            self.assertLess(i_vals[1], i_vals[2])
            self.assertLess(prof["rel_gaps_to_plancherel"][-1], tol)

        div = probe_omega_zero_l2_divergence(omegas=(0.75, 0.25, 0.06), A_ref=25, dps=22)
        self.assertLess(div[0]["renorm_plancherel"], div[1]["renorm_plancherel"])
        self.assertLess(div[1]["renorm_plancherel"], div[2]["renorm_plancherel"])
        # Resolved Plancherel limit satisfies I_omega / omega -> 2 * xi''(1/2)/xi(1/2) ~ 0.0924 as omega -> 0+
        self.assertAlmostEqual(div[2]["I_over_omega"], 0.09242, delta=0.006)

        ts_same = analyze_two_scale_difference_operator(a_large=1.35, a_small=1.25, omega=0.35, n_basis=28)
        self.assertEqual(ts_same.new_integers_activated, [])
        self.assertLess(ts_same.suppression_ratio_resc, 0.25)

        ts_cross = analyze_two_scale_difference_operator(a_large=2.05, a_small=1.25, omega=0.35, n_basis=28)
        self.assertEqual(ts_cross.new_integers_activated, [2, 3, 4])
        self.assertGreater(ts_cross.suppression_ratio_resc, ts_same.suppression_ratio_resc)

        # Regression check for alpha=0 endpoint / fine-scale candidate inclusion at a_large=2.30
        ts_230 = analyze_two_scale_difference_operator(a_large=2.30, a_small=1.25, omega=0.35, n_basis=32)
        self.assertEqual(ts_230.new_integers_activated, [2, 3, 4, 5])
        self.assertLessEqual(ts_230.norm_diff_restr, ts_230.norm_H_large)
        self.assertLessEqual(ts_230.suppression_ratio_restr, 1.0)
        self.assertLess(ts_230.norm_diff_restr, 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
