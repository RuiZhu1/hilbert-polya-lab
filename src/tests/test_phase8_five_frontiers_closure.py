#!/usr/bin/env python3
"""
Phase 8 Regression & Verification Suite: Closure of the Five Open Frontiers.

Tests all 5 frontier deliverables:
  1. Problem 1 (`prime5_global_poly_cap.py` / `Prime5GlobalPolySeesaw.lean`):
     Zero-RH `mpmath.iv` CAP crossing n = 4 (a = 2.02 > 2) and p = 5
     (a = 2.24 > sqrt(5)) for omega in {0.35, 0.25}, exact decimal string
     margins (sub-float64 ~ 2e-18 at (2.24, 0.25)), AST Zero-Zeta firewall,
     and runtime `mp.zeta`/`mp.zetazero`/`mp.iv.zeta` poisoning immunity.
  2. Problem 2 (`unit_boundary_layer.py` / `UnitBoundaryLayer.lean`):
     Exact prefactor c_BL = exp(-gamma_EM)/(4*pi), O(omega^2) collapse onto
     m_BL(tau) = sqrt(coth(tau / 2)), underflow-free log_L = -200.0 solver,
     Dirac mass csch integral identity, composite curve, and AST Zero-Zeta check.
  3. Problem 3 (`grh_lean_bridge_audit.py` / `GRHLeanBridge.lean` / `AxiomCheck.lean`):
     Upstream `grh-lean` contract parity, 16 bridge theorems, Zero-RH firewall
     across all 7 isolated Lean modules, and 14-module `AxiomCheck.lean` audit
     with zero `sorry`/`axiom`/`opaque`/`native_decide`.
  4. Problem 4 (`schatten_konig_determinants.py` / `SchattenKonigDeterminant.lean`):
     Odd-circulant Jacobian det(C_{2r+1}) == 2 vs even singularity det(C_{2r}) == 0,
     Schatten decay s_j ~ j^{-omega}, König regularized m_omega^{(p)}(a) matching
     trace-free 1/A_tilde(0), and omega -> 0+ balanced parity anomaly cancellation.
  5. Problem 5 (`coupled_double_limit.py` / `CoupledDoubleLimitClosure.lean`):
     Uncoupled 1/omega Plancherel divergence & arctan spike lower bound vs
     coupled omega(a) = c / ln(a) off-axis Sato strip closure and coupled
     sum-rule convergence to B_Lag'(0) / A_Lag(0) = xi''(1/2) / xi(1/2).
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import sys
import unittest

import mpmath as mp
import numpy as np

LAB_ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = LAB_ROOT / "src" / "core"
LEAN_DIR = LAB_ROOT / "lean" / "HilbertPolya"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from coupled_double_limit import (  # noqa: E402
    verify_coupled_sato_strip_closure,
    verify_coupled_sum_rule_to_lagarias,
    verify_uncoupled_plancherel_blowup,
)
from grh_lean_bridge_audit import (  # noqa: E402
    ZERO_RH_FIREWALL_LEAN_FILES,
    run_grh_lean_bridge_audit,
    scan_bypass_keywords,
)
import prime5_global_poly_cap as p8cap  # noqa: E402
from schatten_konig_determinants import (  # noqa: E402
    compute_continuous_odd_traces,
    verify_konig_regularized_scale_factor,
    verify_omega_zero_anomaly_cancellation,
    verify_schatten_class_boundaries,
)
from unit_boundary_layer import (  # noqa: E402
    C_BL,
    bl_stieltjes_analytic_solution,
    boundary_layer_log_L,
    c_bl_mp,
    dirac_mass_csch,
    m_bl_exact,
    solve_stieltjes_from_log_L,
    verify_boundary_layer_asymptotic_collapse,
)


def _ast_forbidden_zeta_hits(py_path: Path) -> list[str]:
    """Return AST identifier/import/call hits referencing zeta, hurwitz, or dirichlet_l."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    bad_substrings = ("zeta", "zetazero", "hurwitz", "riemann_zero", "dirichlet_l")
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                low = alias.name.lower()
                if any(b in low for b in bad_substrings):
                    hits.append(f"import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            for alias in node.names:
                name_low = alias.name.lower()
                if any(b in mod or b in name_low for b in bad_substrings):
                    hits.append(f"from:{node.module}.{alias.name}")
        elif isinstance(node, ast.Name):
            low = node.id.lower()
            if any(b in low for b in bad_substrings):
                hits.append(f"name:{node.id}")
        elif isinstance(node, ast.Attribute):
            low = node.attr.lower()
            if any(b in low for b in bad_substrings):
                hits.append(f"attr:{node.attr}")
    return hits


def _cyclic_sum_matrix(n: int) -> np.ndarray:
    """Construct n x n cyclic sum matrix C_n with C[i, i] = C[i, (i+1)%n] = 1."""
    mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        mat[i, i] = 1.0
        mat[i, (i + 1) % n] = 1.0
    return mat


class TestPhase8FiveFrontiersClosure(unittest.TestCase):
    """Unified regression & mathematical audit across Problems 1-5."""

    def test_01_problem1_prime5_zero_rh_cap_certificates_and_firewall(self) -> None:
        py_path = CORE_DIR / "prime5_global_poly_cap.py"
        self.assertTrue(py_path.exists(), f"Missing {py_path}")
        self.assertEqual(
            _ast_forbidden_zeta_hits(py_path),
            [],
            "Zero-RH AST firewall violation in prime5_global_poly_cap.py",
        )

        # Runtime mp.zeta / mp.zetazero / mp.iv.zeta poisoning test on fast helper
        orig_zeta = getattr(mp, "zeta", None)
        orig_zz = getattr(mp, "zetazero", None)
        orig_iv_zeta = getattr(mp.iv, "zeta", None)

        def _poison(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("Zero-RH violation: L-series evaluator called at runtime")

        mp.zeta = _poison
        mp.zetazero = _poison
        mp.iv.zeta = _poison
        try:
            with mp.workdps(95):
                mp.iv.dps = 95
                c_i = p8cap._compute_shifted_legendre_conv_coeffs_mp(16)
                q_iv, a_iv, eta_iv, _ = p8cap._enclose_moments_and_A_global_iv(
                    "1.15", "0.35", 16, 4, c_i, 95
                )
            self.assertEqual(len(q_iv), 16)
            self.assertEqual(len(a_iv), 4)
            self.assertLess(float(eta_iv.b), 1e-25)
        finally:
            if orig_zeta is not None:
                mp.zeta = orig_zeta
            if orig_zz is not None:
                mp.zetazero = orig_zz
            if orig_iv_zeta is not None:
                mp.iv.zeta = orig_iv_zeta

        cert_path = LAB_ROOT / "results" / "phase8_prime5_cap_certificate.json"
        self.assertTrue(cert_path.exists(), f"Missing {cert_path}")
        payload = json.loads(cert_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema_version"], "phase8_prime5_global_poly_cap_v1")
        self.assertTrue(payload["zero_rh_certified_all"])

        expected_keys = (
            ("a2.02_omega0.35", 2.02, 0.35),
            ("a2.02_omega0.25", 2.02, 0.25),
            ("a2.24_omega0.35", 2.24, 0.35),
            ("a2.24_omega0.25", 2.24, 0.25),
        )
        with mp.workdps(60):
            for key, exp_a, exp_w in expected_keys:
                self.assertIn(key, payload["certificates"])
                rec = payload["certificates"][key]
                self.assertAlmostEqual(float(rec["a"]), exp_a, places=9)
                self.assertAlmostEqual(float(rec["omega"]), exp_w, places=9)
                self.assertTrue(rec["is_certified_lt_one"])
                self.assertTrue(rec["empirical_consistent"])
                self.assertLess(float(rec["d_compl_upper_iv"]), 1.0)
                self.assertLess(float(rec["gram_error_frob_iv"]), 1e-40)
                ub_mp = mp.mpf(str(rec["op_norm_upper_str"]))
                margin_mp = mp.mpf(str(rec["margin_below_one_str"]))
                self.assertLess(ub_mp, mp.mpf("1"))
                self.assertGreater(margin_mp, mp.mpf("0"))
                self.assertLess(abs((mp.mpf("1") - ub_mp) - margin_mp), mp.mpf("1e-35"))

    def test_02_problem2_exponential_boundary_layer_asymptotics(self) -> None:
        bl_path = CORE_DIR / "unit_boundary_layer.py"
        self.assertEqual(
            _ast_forbidden_zeta_hits(bl_path),
            [],
            "Zero-RH AST firewall violation in unit_boundary_layer.py",
        )

        # Exact matched prefactor c_BL = exp(-gamma_EM) / (4*pi)
        with mp.workdps(50):
            expected_cbl = float(mp.exp(-mp.euler) / (4 * mp.pi))
        self.assertAlmostEqual(C_BL, expected_cbl, delta=1e-15)
        self.assertAlmostEqual(float(c_bl_mp(50)), expected_cbl, delta=1e-15)

        # Limiting Stieltjes ODE and integral residuals at lambda = exp(-0.70)
        ode_chk = bl_stieltjes_analytic_solution(lam=math.exp(-0.70))
        self.assertLess(float(ode_chk["max_ode_G_residual"]), 1e-12)
        self.assertLess(float(ode_chk["max_ode_coupled_residual"]), 1e-12)
        self.assertLess(float(ode_chk["max_left_stieltjes_residual"]), 1e-12)
        self.assertLess(float(ode_chk["max_right_stieltjes_residual"]), 1e-12)

        # Underflow-free solve at log_L = -200.0 (a - 1 ~ 1.38e-87)
        w_val = 0.02
        tau_200 = w_val * (math.log(C_BL) - (-200.0))
        m_num = solve_stieltjes_from_log_L(log_L=-200.0, omega=w_val, M_eta=120, dps=50)
        m_ref = m_bl_exact(tau_200)
        self.assertLess(abs(m_num - m_ref) / m_ref, 1e-4)

        # Full asymptotic collapse & Dirac mass integral identity
        res = verify_boundary_layer_asymptotic_collapse(
            taus=(0.15, 0.70, 2.80),
            omegas=(0.08, 0.04, 0.02, 0.01, 0.005),
            outer_a_grid=(1.02, 1.15),
            M_eta=100,
            dps=45,
        )
        self.assertGreater(res["min_convergence_slope"], 1.75)
        self.assertLess(res["max_final_collapse_rel_err"], 1e-3)
        self.assertLess(res["max_log_L_200_rel_err"], 1e-4)
        self.assertLess(res["max_composite_rel_err_w01"], 0.02)
        self.assertLess(res["dirac_mass_integral_err"], 1e-12)
        self.assertAlmostEqual(
            boundary_layer_log_L(tau=0.70, omega=0.01),
            math.log(C_BL) - 70.0,
            delta=1e-12,
        )
        self.assertGreater(dirac_mass_csch(0.70), 0.6)

    def test_03_problem3_grh_lean_bridge_and_axiom_audit(self) -> None:
        report = run_grh_lean_bridge_audit(LAB_ROOT)
        self.assertTrue(report["passed"], f"GRHLeanBridge audit failed: {report}")
        self.assertTrue(report["toolchain_and_manifest"]["passed"])
        self.assertTrue(report["statements_and_comparator"]["shared_props_all_equal"])
        self.assertEqual(report["upstream_grh_compact_modules"]["bypass_violations"], {})
        lb = report["local_grh_lean_bridge"]
        self.assertEqual(lb["bridge_theorem_count"], 16)
        self.assertEqual(lb["missing_expected_theorems"], [])
        self.assertEqual(lb["bridge_bypasses"], {})
        self.assertEqual(lb["firewall_violations"], {})
        self.assertGreaterEqual(len(lb["firewall_modules_checked"]), 7)
        for req_file in (
            "ReversePositivity.lean",
            "LocalNoGo.lean",
            "SeesawReduction.lean",
            "ParityCombExpansion.lean",
            "Prime5GlobalPolySeesaw.lean",
            "UnitBoundaryLayer.lean",
            "SchattenKonigDeterminant.lean",
        ):
            self.assertIn(req_file, ZERO_RH_FIREWALL_LEAN_FILES)
            self.assertIn(req_file, lb["firewall_modules_checked"])

        # Verify all 14 Lean modules have zero bypass keywords and are audited in AxiomCheck.lean
        lean_modules = (
            "Statements",
            "VonMangoldtLimit",
            "HermiteBiehlerPositivity",
            "ReversePositivity",
            "LocalNoGo",
            "SeesawReduction",
            "ParityCombExpansion",
            "GlobalInfiniteHorizon",
            "PostGRHSumRuleAndHyperfunction",
            "Prime5GlobalPolySeesaw",
            "UnitBoundaryLayer",
            "GRHLeanBridge",
            "SchattenKonigDeterminant",
            "CoupledDoubleLimitClosure",
        )
        axiom_text = (LEAN_DIR / "AxiomCheck.lean").read_text(encoding="utf-8")
        for mod in lean_modules:
            self.assertIn(f"import HilbertPolya.{mod}", axiom_text)
            mod_text = (LEAN_DIR / f"{mod}.lean").read_text(encoding="utf-8")
            hits = scan_bypass_keywords(mod_text)
            self.assertEqual(hits, {}, f"Forbidden Lean bypass token in {mod}.lean: {hits}")
        for thm in (
            "HilbertPolya.Prime5GlobalPolySeesaw.arrow_schur_cholesky_certificate_valid",
            "HilbertPolya.UnitBoundaryLayer.boundary_layer_scale_closed_form",
            "HilbertPolya.GRHLeanBridge.alpoge_grh_master_implies_hilbert_polya_suite",
            "HilbertPolya.SchattenKonigDeterminant.parity_reflection_log_p_anomaly_cancels",
            "HilbertPolya.CoupledDoubleLimitClosure.post_grh_coupled_sum_rule_tendsto_lagarias_zero_sum",
        ):
            self.assertIn(f"#print axioms {thm}", axiom_text)

    def test_04_problem4_schatten_konig_determinants_and_anomaly(self) -> None:
        # Exact odd-circulant Jacobian det == 2 vs even singularity det == 0
        for r in (1, 2, 3):
            self.assertAlmostEqual(
                float(np.linalg.det(_cyclic_sum_matrix(2 * r + 1))),
                2.0,
                delta=1e-12,
            )
            self.assertAlmostEqual(
                float(np.linalg.det(_cyclic_sum_matrix(2 * r))),
                0.0,
                delta=1e-12,
            )

        # Singular-value decay exponent matches omega
        bnd = verify_schatten_class_boundaries(
            a=1.25,
            omegas=(0.60, 0.28),
            n_basis=100,
            m_growth=(40, 80, 100),
            p_check=(2, 3, 4),
        )
        self.assertLess(bnd["by_omega"]["0.60"]["exponent_abs_err"], 0.03)
        self.assertLess(bnd["by_omega"]["0.28"]["exponent_abs_err"], 0.03)
        self.assertFalse(bnd["by_omega"]["0.28"]["schatten_membership"][3]["expected_in_Sp"])
        self.assertTrue(bnd["by_omega"]["0.28"]["schatten_membership"][4]["expected_in_Sp"])

        # Finite continuous traces vs 3D polytope QMC cross-check
        tr = compute_continuous_odd_traces(
            a=1.25, omega=0.28, dps=30, max_order=5, n_gl_t3=16, m_pow_t5=15, cross_check_u3d=True
        )
        self.assertTrue(math.isfinite(tr["T1"]) and tr["T1"] > 0.0)
        self.assertTrue(math.isfinite(tr["T3"]) and tr["T3"] > 0.0)
        self.assertTrue(math.isfinite(tr["T5"]))
        self.assertLess(tr["T3_cross_diff"], 2e-3)

        # Regularized Konig scale factor vs trace-free 1/A_tilde(0)
        reg = verify_konig_regularized_scale_factor(
            a_list=(1.25,),
            omega_p_pairs=((0.60, 2), (0.28, 4)),
            n_basis=100,
            dps=30,
        )
        self.assertLess(reg["max_rel_err_vs_trace_free"], 1e-3)
        self.assertLess(reg["max_step_invariance_rel_err"], 1e-3)
        self.assertLess(reg["max_even_counterterm_diff"], 1e-12)

        # Balanced parity anomaly cancellation as omega -> 0+
        anom = verify_omega_zero_anomaly_cancellation(
            a=1.25, omegas=(0.20, 0.10, 0.05, 0.02, 0.01), n_basis=32, dps=30
        )
        self.assertEqual(anom["max_rl_odd_trace"], 0.0)
        self.assertGreater(anom["pos_branch_growth"], 10.0)
        self.assertLess(anom["neg_branch_drop"], -10.0)
        self.assertLess(anom["paired_p6_spread"], 1.25)
        self.assertLess(anom["paired_p6_spread"], 0.05 * anom["pos_branch_growth"])

    def test_05_problem5_noncommuting_double_limit_closure(self) -> None:
        # 1. Uncoupled L^2(R) Plancherel blowup (~ 1/omega)
        unc = verify_uncoupled_plancherel_blowup(
            omegas=(0.35, 0.12, 0.03), u_max=120.0, n_pts=1400, dps=20
        )
        self.assertTrue(unc["is_strictly_diverging"])
        self.assertLess(unc["empirical_inv_omega_slope"], -0.90)
        self.assertGreater(unc["empirical_inv_omega_slope"], -1.08)
        for row in unc["rows"]:
            self.assertTrue(row["exceeds_arctan_bound"])

        # 2. Coupled off-axis Sato strip closure along omega(a) = 0.30 / ln(a)
        sato = verify_coupled_sato_strip_closure()
        self.assertTrue(sato["all_monotone"])
        for y_key in ("0.25", "0.50"):
            blk = sato["by_y0"][y_key]
            self.assertTrue(blk["is_monotone_max"])
            self.assertTrue(blk["is_monotone_rms"])
            self.assertLess(blk["final_max_err"], blk["initial_max_err"])

        # 3. Coupled sum-rule closure toward B_Lag'(0)/A_Lag(0) = xi''(1/2)/xi(1/2)
        srule = verify_coupled_sum_rule_to_lagarias(
            a_horizons=(1.15, 1.40, 1.75),
            c_schedule=0.08,
            alpha_schedule=1.0,
            n_basis=40,
            quad_s=140,
            dps=28,
        )
        self.assertTrue(srule["is_monotone_convergence"])
        self.assertLess(srule["final_err_to_lagarias"], 5e-5)
        self.assertLess(srule["max_ode_balance_err"], 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
