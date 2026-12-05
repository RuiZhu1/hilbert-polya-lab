"""
Phase 5 Test Suite (Route 2 Multi-Channel Seesaw Deflation & Last-Mile Obstruction).

Covers:
1. Lean 4 `SeesawReduction.lean` zero-sorry / RH-free import firewall & `AxiomCheck.lean` (61 decls).
2. Orthonormal C^1 cubic Hermite Gram accuracy & independent `mp.quad` containment of w_tilde(xi).
3. Unconditional, runtime zeta-poisoned CAP certifying ||H_{omega,a}|| < 1 at a = 1.45 > sqrt(2)
   (crossing the first prime cusp p = 2) for BOTH omega = 0.35 and omega = 0.25.
4. Courant-Fischer fixed-K ceiling & channel-growth staircase K_min(a) -> +inf.
5. Alpoge grh-lean seesaw multiplicity barrier & coupled (omega -> 0+, a -> +inf) law.
6. Peak per-process VmHWM memory strictly below 512 MiB.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import resource
import subprocess
import sys
import unittest

import mpmath as mp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_CORE = REPO_ROOT / "src" / "core"
if str(SRC_CORE) not in sys.path:
    sys.path.insert(0, str(SRC_CORE))

import multichannel_seesaw_reduction as msr  # noqa: E402
from unconditional_reverse_positivity import g_tilde_jet2, make_iv_kernel_params  # noqa: E402


EXPECTED_SEESAW_THEOREMS = [
    "orthProj_pythagoras",
    "two_by_two_symm_quad_bound",
    "opNorm_bound_of_orthProj_block_schur",
    "strict_contraction_of_seesaw_deflation",
    "proj_compl_image_le_residual",
    "selfAdjoint_quad_alignment_bound",
    "exists_nonzero_orth_to_K_channels",
    "rayleigh_lower_bound_on_pos_eigenmodes",
    "fixed_K_channel_deflation_lower_bound",
    "channel_count_diverges_of_mode_accumulation",
    "covolume_seesaw_star_cancellation",
    "seesaw_chain_length_lower_bound",
    "fixed_rank_seesaw_cannot_reach_rh_exponent",
    "coupled_omega_schedule_contractive",
]

FORBIDDEN_CAP_TOKENS = ("zeta", "zetazero", "xi_mp", "hurwitz", "mobius", "prime_sieve")


def _get_process_peak_mib() -> float:
    """Return true per-process peak RSS (Linux VmHWM in MiB, unaffected by parent ru_maxrss)."""
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class TestPhase5Route2Seesaw(unittest.TestCase):
    """Test suite for Route 2 multi-channel seesaw reduction and last-mile obstructions."""

    _peak_vmhwm_after_cap_mib: float = 0.0

    def test_01_lean_seesaw_firewall_and_axioms(self) -> None:
        seesaw_lean = (REPO_ROOT / "lean" / "HilbertPolya" / "SeesawReduction.lean").read_text(
            encoding="utf-8"
        )
        self.assertIn("set_option autoImplicit false", seesaw_lean)
        for forbidden in (
            "sorry",
            "axiom ",
            "opaque ",
            "RiemannZetaZerosOnLine",
            "DirichletLZerosOnLine",
            "Axioms",
        ):
            self.assertNotIn(forbidden, seesaw_lean)
        for thm in EXPECTED_SEESAW_THEOREMS:
            self.assertIn(f"theorem {thm}", seesaw_lean)

        axiom_check_src = (REPO_ROOT / "lean" / "HilbertPolya" / "AxiomCheck.lean").read_text(
            encoding="utf-8"
        )
        for thm in EXPECTED_SEESAW_THEOREMS:
            self.assertIn(f"HilbertPolya.SeesawReduction.{thm}", axiom_check_src)

        lake_bin = Path("/home/marcelo-group/.elan/bin/lake")
        if lake_bin.exists():
            proc = subprocess.run(
                ["taskset", "-c", "0,1", str(lake_bin), "env", "lean", "HilbertPolya/AxiomCheck.lean"],
                cwd=str(REPO_ROOT / "lean"),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, f"AxiomCheck failed:\n{proc.stdout}\n{proc.stderr}")
            combined = proc.stdout + "\n" + proc.stderr
            self.assertNotIn("sorryAx", combined)
            for thm in EXPECTED_SEESAW_THEOREMS:
                self.assertIn(f"HilbertPolya.SeesawReduction.{thm}", combined)

        # AST audit: CAP functions in multichannel_seesaw_reduction.py never call zeta/primes
        cap_fn_names = {
            "g_tilde_jet3",
            "_kappa_jet3",
            "_eval_kappa_float_vec",
            "_compute_trial_hermite_eigenvectors",
            "_build_orthonormal_spline_basis_iv",
            "_build_kernel_s_table_iv",
            "_eval_w_tilde_at_point_iv",
            "_eval_w_tilde_point_fast_iv",
            "_enclose_AK_and_BK_iv",
            "_certify_deflated_AD_and_coupling_iv",
            "certify_suzuki_contraction_multichannel_seesaw_iv",
        }
        tree = ast.parse((SRC_CORE / "multichannel_seesaw_reduction.py").read_text(encoding="utf-8"))
        audited = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in cap_fn_names:
                audited += 1
                doc_node = (
                    node.body[0]
                    if (
                        node.body
                        and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and isinstance(node.body[0].value.value, str)
                    )
                    else None
                )
                for sub in ast.walk(node):
                    if sub is doc_node or (doc_node is not None and sub is doc_node.value):
                        continue
                    tokens_to_check: list[str] = []
                    if isinstance(sub, ast.Name):
                        tokens_to_check.append(sub.id)
                    elif isinstance(sub, ast.Attribute):
                        tokens_to_check.append(sub.attr)
                    elif isinstance(sub, ast.Import):
                        tokens_to_check.extend(alias.name for alias in sub.names)
                    elif isinstance(sub, ast.ImportFrom):
                        tokens_to_check.extend(alias.name for alias in sub.names)
                        if sub.module:
                            tokens_to_check.append(sub.module)
                    for name_tok in tokens_to_check:
                        low = name_tok.lower()
                        for tok in FORBIDDEN_CAP_TOKENS:
                            self.assertNotIn(tok, low, f"Forbidden token {tok!r} in CAP fn {node.name}: {name_tok}")
        self.assertEqual(audited, len(cap_fn_names))

    def test_02_hermite_spline_gram_and_w_tilde_enclosure(self) -> None:
        a = 1.45
        omega = 0.35
        with mp.workdps(38):
            mp.iv.dps = 38
            a_iv = mp.iv.mpf("1.45")
            L_iv = mp.iv.log(a_iv)
            L_mp = mp.log(mp.mpf("1.45"))
            knots_frac = msr._build_graded_hermite_knots(a, 128)
            knots_f = np.array([float(k) for k in knots_frac], dtype=float)
            raw = msr._compute_trial_hermite_eigenvectors(a, omega, knots_f, 3)
            spline = msr._build_orthonormal_spline_basis_iv(knots_frac, raw, 3)
            self.assertLess(float(spline.gram_err_frob.b), 1e-25)

            ktab = msr._build_kernel_s_table_iv(a_iv, L_iv, str(omega))
            gl4_t, gl4_w = msr._gl4_01_iv()
            cache = msr._build_fast_w_cache(spline, ktab, gl4_t, gl4_w)
            params = make_iv_kernel_params(str(omega), 3)

            def _eval_spline_mp(y_val: mp.mpf, ch: int) -> mp.mpf:
                nc = len(spline.h_list)
                # Locate cell containing y_val
                idx = nc - 1
                for m in range(nc):
                    if y_val <= mp.mpf(spline.knots[m + 1].mid):
                        idx = m
                        break
                tau = (y_val - mp.mpf(spline.knots[idx].mid)) / mp.mpf(spline.h_list[idx].mid)
                cc = spline.coeffs[ch][idx]
                c0, c1, c2, c3 = [mp.mpf(c.mid) for c in cc]
                return c0 + tau * (c1 + tau * (c2 + tau * c3))

            def _eval_kappa_mp(s_val: mp.mpf) -> mp.mpf:
                acc = mp.mpf(0)
                for n in range(1, 3):
                    ln_n = mp.log(mp.mpf(n))
                    if s_val > ln_n:
                        c_n = mp.mpf(params.c_norm_iv[n - 1].mid)
                        g_v = g_tilde_jet2(mp.iv.mpf(s_val - ln_n), params, need_derivs=False)[0]
                        acc += c_n * mp.mpf(g_v.mid)
                return acc

            for xi_str in ("-0.40", "0.25", "0.75"):
                xi_iv = mp.iv.mpf(xi_str)
                xi_mp = mp.mpf(xi_str)
                w_fast, _ = msr._eval_w_tilde_point_fast_iv(xi_iv, cache, spline, ktab)
                w_pure, _ = msr._eval_w_tilde_at_point_iv(xi_iv, spline, ktab, gl4_t, gl4_w)
                s_top = L_mp * (1 + xi_mp)
                ln2 = mp.log(mp.mpf(2))
                q_pts = [mp.mpf("1e-18")]
                if s_top > mp.mpf("0.01"):
                    q_pts.append(mp.mpf("0.01"))
                if s_top > ln2:
                    q_pts.extend([ln2, ln2 + mp.mpf("1e-18")])
                q_pts.append(s_top)
                q_pts = sorted(set(q_pts))

                for p_ch in range(3):
                    ref_val = mp.quad(
                        lambda s_v: _eval_kappa_mp(s_v) * _eval_spline_mp(s_v / L_mp - xi_mp, p_ch),
                        q_pts,
                    )
                    # Assert strict containment inside BOTH fast Higham and pure mp.iv bounds
                    self.assertGreaterEqual(ref_val, mp.mpf(w_fast[p_ch].a))
                    self.assertLessEqual(ref_val, mp.mpf(w_fast[p_ch].b))
                    self.assertGreaterEqual(ref_val, mp.mpf(w_pure[p_ch].a))
                    self.assertLessEqual(ref_val, mp.mpf(w_pure[p_ch].b))
                    self.assertLess(float(w_fast[p_ch].delta), 5e-5)

    def test_03_unconditional_zeta_poisoned_prime2_cusp_cap(self) -> None:
        orig_zeta = mp.zeta
        orig_zetazero = mp.zetazero
        orig_iv_zeta = mp.iv.zeta

        def _poison(*_args, **_kwargs):
            raise RuntimeError("Zeta oracle forbidden during unconditional Route 2 CAP!")

        mp.zeta = _poison
        mp.zetazero = _poison
        mp.iv.zeta = _poison
        try:
            for om in (0.35, 0.25):
                cert = msr.certify_suzuki_contraction_multichannel_seesaw_iv(a=1.45, omega=om)
                self.assertGreater(cert.a, math.sqrt(2.0))
                self.assertEqual(cert.k_channels, 3)
                self.assertLess(cert.gram_error_frob_iv, 1e-25)
                self.assertTrue(
                    cert.is_certified_lt_one,
                    f"Certification failed at w={om}: op_ub={cert.op_norm_upper_iv}",
                )
                self.assertLess(cert.op_norm_upper_iv, 1.0)
                self.assertGreater(cert.margin_below_one_iv, 0.0)
                self.assertLess(cert.a_subspace_upper_iv, 1.0)
                self.assertLess(cert.d_compl_upper_iv, 1.0)
                self.assertLess(cert.b_coupling_upper_iv, cert.b_crit_upper_iv)
                self.assertTrue(cert.empirical_consistent)
        finally:
            mp.zeta = orig_zeta
            mp.zetazero = orig_zetazero
            mp.iv.zeta = orig_iv_zeta

        TestPhase5Route2Seesaw._peak_vmhwm_after_cap_mib = _get_process_peak_mib()

    def test_04_courant_fischer_fixed_k_ceiling_and_staircase(self) -> None:
        res = msr.compute_channel_growth_staircase(
            a_grid=[1.25, 1.45, 1.85, 2.50, 3.20],
            omega_values=[0.35, 0.25],
            k_values=(0, 1, 2, 3, 4),
            s_cusp_ref=0.20,
            n_basis=32,
        )
        rows_w25 = res["staircases_by_omega"]["0.25"]
        k_mins = [r["k_min_cusp"] for r in rows_w25]
        # Mode accumulation monotonic across a
        for idx in range(len(k_mins) - 1):
            self.assertLessEqual(k_mins[idx], k_mins[idx + 1])
        self.assertGreater(k_mins[-1], k_mins[0])

        # K=3 clears a=1.45 at s_cusp_ref=0.20 (|lambda_4| < 0.80), then fails as |lambda_4| -> 1 at larger a
        row_145 = next(r for r in rows_w25 if abs(r["a"] - 1.45) < 1e-9)
        row_320 = next(r for r in rows_w25 if abs(r["a"] - 3.20) < 1e-9)
        self.assertTrue(row_145["max_certifiable_with_k3"])
        self.assertFalse(row_320["max_certifiable_with_k3"])
        self.assertGreater(row_320["courant_fischer_ceilings"]["3"], row_145["courant_fischer_ceilings"]["3"])

    def test_05_alpoge_multiplicity_and_coupled_scaling(self) -> None:
        bar = msr.quantify_alpoge_seesaw_multiplicity_barrier(
            a_grid=[1.25, 1.45, 1.90, 2.75, 3.40],
            omega_ref=0.25,
            s_cusp_ref=0.20,
            n_basis=32,
        )
        fin = bar["finite_a_comparison"]
        self.assertEqual(len(fin), 5)
        self.assertGreater(fin[-1]["alpoge_covolume_rank_x5"], fin[-1]["route2_k_min"])
        self.assertGreater(fin[-1]["route2_k_min"], fin[1]["route2_k_min"])

        traj = msr.analyze_coupled_omega_a_trajectory(
            a_grid=[1.20, 1.45, 1.65, 1.90],
            omega_grid=[0.08, 0.15, 0.35],
            n_basis=24,
        )
        k1_rows = traj["k1_growth_by_a"]
        for row in k1_rows:
            self.assertGreater(row["K1_op_norm"], 0.0)
            self.assertLess(row["K_pp_max_eig"], 0.0)
            self.assertGreater(row["K_mm_min_eig"], 0.0)
        # Verify spectral gap decreases as a increases for fixed omega and widens as omega increases
        w15 = [rec for rec in traj["grid_records"] if abs(rec["omega"] - 0.15) < 1e-9]
        for i in range(len(w15) - 1):
            self.assertGreater(w15[i]["spectral_gap_1_minus_norm"], w15[i + 1]["spectral_gap_1_minus_norm"])
        for rec in traj["grid_records"]:
            self.assertTrue(rec["contractive"])
            self.assertGreater(rec["spectral_gap_1_minus_norm"], 0.0)

    def test_06_peak_rss_under_512_mib(self) -> None:
        peak_mib = max(TestPhase5Route2Seesaw._peak_vmhwm_after_cap_mib, _get_process_peak_mib())
        self.assertLess(
            peak_mib,
            512.0,
            f"Peak per-process VmHWM exceeded 512 MiB guardrail: {peak_mib:.1f} MiB",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
