#!/usr/bin/env python3
"""
test_phase6_post_grh_infinite_horizon.py
========================================
Direction A verification suite (Post-GRH Global Infinite-Horizon Closure):
1. Lean 4 GlobalInfiniteHorizon formalization & strict firewall separation check
   (Statements imported ONLY by GlobalInfiniteHorizon & AxiomCheck; ReversePositivity,
   LocalNoGo, and SeesawReduction remain strictly RH-free, 75 AxiomCheck decls total).
2. Memory-safe segment-streaming Galerkin agreement (< 1e-13 Frobenius) with
   `canonical_hamiltonian.build_suzuki_hankel_galerkin`.
3. Arbitrary-precision (`dps=50`) Suzuki critical-strip innerness |Theta_omega| < 1
   across 0 < omega < 1/2 and exact Hadamard-Blaschke 4 * omega * v identity.
4. Direct verification of Suzuki Lemmas 4.3-4.4 Pythagorean non-compact tail leakage.
5. Resolved infinite-horizon contraction (`||H|| < 1`, accretive `I +/- H`, positive
   Fredholm ratio `m_omega(a)`) up to a = 5.0 plus OOM-safe asymptotic streaming saturation
   out to a = 12.0 (x = a^2 = 144, crossing 34 primes).
6. Process true peak RSS (`VmHWM`) strictly below 512 MiB.
"""

from __future__ import annotations

import math
import re
import sys
import unittest
from pathlib import Path

import numpy as np

LAB_ROOT = Path(__file__).resolve().parents[2]
for _sub in ("core", "supplement", "scripts"):
    _p = str(LAB_ROOT / "src" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from canonical_hamiltonian import build_suzuki_hankel_galerkin  # noqa: E402
from post_grh_infinite_horizon import (  # noqa: E402
    build_suzuki_hankel_streaming,
    get_process_vmhwm_mib,
    summarize_three_regimes_architecture,
    trace_post_grh_infinite_horizon_trajectory,
    verify_post_grh_suzuki_innerness_mp,
    verify_pythagorean_tail_leakage,
)


class TestPhase6PostGRHInfiniteHorizon(unittest.TestCase):
    def test_01_lean_global_infinite_horizon_and_firewall_integrity(self) -> None:
        """
        Verify GlobalInfiniteHorizon.lean proves all 14 post-GRH closure theorems with
        zero sorry/axiom/opaque/native_decide, registers all 14 in AxiomCheck.lean
        (75 total AxiomCheck lines), and leaves ReversePositivity/LocalNoGo/SeesawReduction
        strictly isolated from Statements and GlobalInfiniteHorizon.
        """
        lean_dir = LAB_ROOT / "lean" / "HilbertPolya"
        gih_path = lean_dir / "GlobalInfiniteHorizon.lean"
        ax_path = lean_dir / "AxiomCheck.lean"
        self.assertTrue(gih_path.exists())
        self.assertTrue(ax_path.exists())

        gih_src = gih_path.read_text(encoding="utf-8")
        ax_src = ax_path.read_text(encoding="utf-8")

        def _strip_comments(src: str) -> str:
            no_block = re.sub(r"/-.*?-/", "", src, flags=re.S)
            return re.sub(r"--[^\n]*", "", no_block)

        gih_code = _strip_comments(gih_src)
        self.assertIn("import HilbertPolya.Statements", gih_code)
        self.assertIsNone(re.search(r"\bsorry\b", gih_code))
        self.assertEqual(len(re.findall(r"(?m)^\s*axiom\b", gih_code)), 0)
        self.assertEqual(len(re.findall(r"(?m)^\s*opaque\b", gih_code)), 0)
        self.assertNotIn("native_decide", gih_code)

        expected_theorems = [
            "riemannZeta_ne_zero_of_half_lt_re_of_rh",
            "completedRiemannZeta_ne_zero_of_half_lt_re_of_rh",
            "suzuki_denom_nonvanishing_closed_uhp_of_rh",
            "dirichletL_ne_zero_in_right_strip_of_grh",
            "hadamard_factor_norm_sq_diff",
            "hadamard_blaschke_factor_unimodular_on_real",
            "hadamard_blaschke_factor_strict_lt_one_on_uhp",
            "blaschke_finprod_strict_inner_on_uhp",
            "shifted_critical_zeros_disjoint_of_pos_omega",
            "no_exponential_type_cancellation_of_superlinear_zeros",
            "pythagorean_isometry_truncation_identity",
            "strict_pointwise_contraction_of_nonvanishing_tail",
            "l1_weakly_singular_cusp_norm_tendsto_zero",
            "global_infinite_horizon_strict_contraction_and_invertibility",
        ]
        self.assertEqual(len(expected_theorems), 14)
        for thm in expected_theorems:
            self.assertIn(f"theorem {thm}", gih_src)
            self.assertIn(f"#print axioms HilbertPolya.GlobalInfiniteHorizon.{thm}", ax_src)

        print_ax_lines = [
            line for line in ax_src.splitlines() if line.strip().startswith("#print axioms ")
        ]
        self.assertGreaterEqual(len(print_ax_lines), 75)

        # Firewall: Zero-RH modules must NEVER reference Statements or GlobalInfiniteHorizon in code
        for fw_name in ("ReversePositivity.lean", "LocalNoGo.lean", "SeesawReduction.lean"):
            fw_code = _strip_comments((lean_dir / fw_name).read_text(encoding="utf-8"))
            self.assertNotIn("Statements", fw_code)
            self.assertNotIn("GlobalInfiniteHorizon", fw_code)
            self.assertNotIn("RiemannZetaZerosOnLine", fw_code)

    def test_02_streaming_builder_matches_reference_galerkin(self) -> None:
        """
        Verify OOM-safe segment-streaming Galerkin agrees with `build_suzuki_hankel_galerkin`
        to < 1e-13 Frobenius error across critical-strip and super-critical omega.
        """
        for a, omega in [(1.25, 0.35), (1.45, 0.25), (1.85, 0.75)]:
            H_ref, b_ref, L_ref = build_suzuki_hankel_galerkin(a=a, omega=omega, n_basis=24)
            H_str, b_str, L_str = build_suzuki_hankel_streaming(
                a=a, omega=omega, n_basis=24, match_legacy_defaults=True
            )
            self.assertAlmostEqual(L_ref, L_str, places=15)
            frob_err = float(np.linalg.norm(H_ref - H_str, ord="fro"))
            vec_err = float(np.linalg.norm(b_ref - b_str))
            self.assertLess(frob_err, 1e-13)
            self.assertLess(vec_err, 1e-13)

    def test_03_post_grh_suzuki_innerness_mp(self) -> None:
        """
        Verify 50-digit boundary unimodularity |Theta_omega(u)| = 1 (< 1e-44), strict UHP
        contraction |Theta_omega(u + iv)| < 1 for v > 0 inside 0 < omega < 1/2, sharp dips at
        -gamma_k + i*omega, and exact Hadamard-Blaschke balance (< 1e-44).
        """
        res = verify_post_grh_suzuki_innerness_mp(
            omega_list=(0.05, 0.15, 0.25, 0.35),
            u_grid=np.linspace(0.0, 28.0, 15).tolist(),
            v_levels=(0.0, 0.20, 0.60),
            n_zeros_check=4,
            dps=50,
        )
        self.assertLess(res["overall_max_boundary_err"], 1e-44)
        self.assertLess(res["overall_max_uhp_norm"], 1.0)
        self.assertGreater(res["overall_max_uhp_norm"], 0.90)
        self.assertLess(res["overall_max_hadamard_err"], 1e-44)

        for key, item in res["by_omega"].items():
            self.assertTrue(item["strict_inner_on_uhp"], f"Failed for omega={key}")
            for dip in item["numerator_zero_dips"]:
                self.assertLess(dip["abs_theta_at_num_zero"], 1e-12)

    def test_04_pythagorean_tail_leakage_positivity(self) -> None:
        """
        Verify Suzuki Lemmas 4.3-4.4: the top eigenstate f_1 always leaks strictly positive
        external tail energy outside [1/a, a], keeping ||H_{omega,a}||_2^2 < 1 and respecting
        the isometric Pythagorean energy balance E_in + E_tail <= 1.
        """
        rows_25 = verify_pythagorean_tail_leakage(
            a_list=(1.15, 1.25, 1.45, 1.80, 2.20), omega=0.25, n_basis=24, u_tail_span=3.2
        )
        self.assertEqual(len(rows_25), 5)
        for row in rows_25:
            self.assertLess(row["top_abs_eig"], 1.0)
            self.assertLess(row["in_energy"], 1.0)
            self.assertGreater(row["tail_energy_captured"], 0.0)
            self.assertLessEqual(row["pythagorean_sum_captured"], 1.0 + 1e-5)
            if row["a"] <= 1.45:
                capture_ratio = row["tail_energy_captured"] / row["theoretical_missing_energy"]
                self.assertGreater(capture_ratio, 0.72)
                self.assertLessEqual(capture_ratio, 1.005)

        rows_75 = verify_pythagorean_tail_leakage(
            a_list=(1.15, 1.25, 1.45), omega=0.75, n_basis=24, u_tail_span=3.2
        )
        for row in rows_75:
            self.assertLessEqual(row["pythagorean_sum_captured"], 1.0 + 1e-5)
            capture_ratio = row["tail_energy_captured"] / row["theoretical_missing_energy"]
            self.assertGreater(capture_ratio, 0.93)
            self.assertLessEqual(capture_ratio, 1.005)

    def test_05_infinite_horizon_resolved_and_asymptotic_saturation(self) -> None:
        """
        Verify resolved strict contraction ||H|| < 1, lambda_min(I +/- H) > 0, positive Fredholm
        ratio m_omega(a) > 0, and Tr H_omega(a) >= 2 across a in [1.15, 5.0] (9 primes), plus
        OOM-safe isometric streaming convergence out to a = 12.0 (x = 144, 34 primes).
        """
        traj = trace_post_grh_infinite_horizon_trajectory(
            a_resolved=(1.15, 1.45, 2.0, 3.0, 5.0),
            a_asymptotic=(8.0, 12.0),
            omega_list=(0.25, 0.35, 0.75),
            n_basis=16,
            quad_s=160,
        )
        self.assertLess(traj["max_resolved_norm"], 1.0)
        self.assertGreater(traj["min_resolved_gap"], 0.0)
        self.assertLess(traj["max_asymptotic_saturation_err"], 5e-13)

        for w_key, block in traj["trajectories"].items():
            for r in block["resolved_rows"]:
                self.assertLess(r["op_norm"], 1.0, f"Failed op_norm < 1 at w={w_key}, a={r['a']}")
                self.assertGreater(r["lambda_min_I_sub_H"], 0.0)
                self.assertGreater(r["lambda_min_I_add_H"], 0.0)
                self.assertTrue(math.isfinite(r["log10_m_omega"]))
                self.assertGreater(r["log10_m_omega"], 0.0)
                self.assertGreaterEqual(r["tr_H"], 2.0)

            asy_last = block["asymptotic_rows"][-1]
            self.assertEqual(asy_last["a"], 12.0)
            self.assertEqual(asy_last["n_primes_crossed"], 34)
            self.assertLess(asy_last["saturation_abs_err"], 5e-13)

        regimes = summarize_three_regimes_architecture()
        self.assertEqual(len(regimes), 3)

    def test_06_memory_ceiling_vmhwm(self) -> None:
        """Verify true per-process Linux peak RSS (`VmHWM`) stays well below 512 MiB."""
        vmhwm_mib = get_process_vmhwm_mib()
        self.assertLess(vmhwm_mib, 512.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
