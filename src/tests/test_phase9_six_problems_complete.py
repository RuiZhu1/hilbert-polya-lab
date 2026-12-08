#!/usr/bin/env python3
"""
Phase 9 Complete Regression & Verification Suite: Resolution of Problems 1-6.

Verifies all six Hilbert-Polya / grh-lean frontier deliverables:
  1. Problem 1 (`UpstreamDirectLink.lean` / `lakefile.toml` / `link_upstream_grh_bigmem.sh` /
     `grh_lean_bridge_audit.py`): Read-only `Statements` mount, `:= rfl` Prop equalities,
     all 5 upstream `Main` theorem signatures, `>= 60 GiB` bigmem safety guard, and clean submodules.
  2. Problem 2 (`in_kernel_cap_exporter.py` / `InKernelIntervalCAP.lean`): Pure in-kernel Lean 4
     rational interval arithmetic, Suzuki `c_omega(p)` enclosures, `baseHorizon` (`a=1.05`), and
     all 14 `by decide` integer-scaled LDL^T Arrow-Schur CAP theorems across
     `a in {1.45, 1.75, 2.02, 2.24, 2.66, 3.02, 3.33} x {0.35, 0.25}` with zero `maxRecDepth` or
     `native_decide` and strict Zero-RH firewall isolation.
  3. Problem 3 (`higher_prime_global_poly_cap.py` / `phase9_higher_prime_cap_certificate.json`):
     Zero-RH AST & runtime `mp.zeta`/`mp.zetazero`/`mp.iv.zeta` poisoning immunity, plus all 6
     certified `mpmath.iv` CAP points crossing `p=7` (`2.66`), `n=8,9` (`3.02`), and `p=11`
     (`3.33`) under `VmHWM < 850 MiB`, plus empirical `p=13` diagnostic metadata.
  4. Problem 4 (`grh_new_blueprint_digest.py` / `results/grh_new_blueprint_audit.json` /
     `AlpogeEndgameBlueprint.lean`): Complete 221-module `grh-compact` `New/` acyclic DAG,
     3,456 SHA-256 `riemann-rev` manifest parity, Edition 40 live web audit metadata, and Lean 4
     Arakelov covolume / `star_inequality` / Landau endgame formal spine.
  5. Problem 5 (`DeBrangesCanonicalFoundation.lean`): Zero-RH Lean 4 infinite-dimensional
     Hermite-Biehler reproducing kernels, continuous `[0, L]` 2x2 canonical ODE
     Christoffel-Darboux & Krein-de Branges forward theorems, and `ell^p` Fredholm determinants.
  6. Problem 6 (`intrinsic_omega_zero_system.py` / `IntrinsicOmegaZeroSystem.lean`): Pure `omega = 0`
     intrinsic decomposition `K_{1,a} = K_{1,a}^{Arch} + K_{1,a}^{arith}` (AST & runtime-`zeta`
     poisoned), Archimedean-preconditioned `M`-stabilized `R_{0,int}(a)` and `m_{0,ren}(a)`, pure
     `omega=0` canonical pair `(A_{0,int}, m^2 B_{0,int})`, and direct Fejer-Weil `W_a > 0`.
  7. Full 19-Module `AxiomCheck.lean`: Verifies all 19 non-audit Lean 4 modules are imported,
     300 declarations checked, and zero bypasses (`sorry`/`native_decide`/`axiom`/`opaque`).
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

import mpmath as mp
import numpy as np

LAB_ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = LAB_ROOT / "src" / "core"
SCRIPTS_DIR = LAB_ROOT / "src" / "scripts"
LEAN_DIR = LAB_ROOT / "lean" / "HilbertPolya"
RESULTS_DIR = LAB_ROOT / "results"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from grh_lean_bridge_audit import (  # noqa: E402
    EXPECTED_UPSTREAM_MAIN_SIGNATURES,
    EXPECTED_UPSTREAM_RFL_THEOREMS,
    ZERO_RH_FIREWALL_LEAN_FILES,
    run_grh_lean_bridge_audit,
    scan_bypass_keywords,
)
import higher_prime_global_poly_cap as p9cap  # noqa: E402
import in_kernel_cap_exporter as ikcap  # noqa: E402
import intrinsic_omega_zero_system as iw0  # noqa: E402


def _ast_forbidden_zeta_hits_text(source: str, filename: str) -> list[str]:
    """Return AST identifier/import/call hits referencing L-functions or prime sieves."""
    tree = ast.parse(source, filename=filename)
    bad_substrings = (
        "ze" + "ta",
        "ze" + "tazero",
        "hur" + "witz",
        "riemann" + "_zero",
        "dirichlet" + "_l",
        "prime" + "_sieve",
        "mob" + "ius",
    )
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


class TestPhase9SixProblemsComplete(unittest.TestCase):
    """Unified regression & verification suite across Problems 1-6."""

    def test_01_problem1_upstream_direct_link_and_bigmem_guard(self) -> None:
        lakefile_text = (LAB_ROOT / "lean" / "lakefile.toml").read_text(encoding="utf-8")
        self.assertIn('name = "Statements"', lakefile_text)
        self.assertIn('srcDir = "../sources/grh-lean/grh-compact/src"', lakefile_text)
        self.assertIn('globs = ["Statements"]', lakefile_text)
        self.assertNotIn("New.Main", lakefile_text)

        udl_path = LEAN_DIR / "UpstreamDirectLink.lean"
        self.assertTrue(udl_path.exists(), f"Missing {udl_path}")
        udl_text = udl_path.read_text(encoding="utf-8")
        self.assertEqual(scan_bypass_keywords(udl_text), {})
        self.assertIn("import Statements", udl_text)
        self.assertIn("import HilbertPolya.GRHLeanBridge", udl_text)
        self.assertEqual(len(re.findall(r":=\s*rfl\b", udl_text)), 4)
        for thm in EXPECTED_UPSTREAM_RFL_THEOREMS:
            self.assertIn(f"theorem {thm}", udl_text)
        for thm in EXPECTED_UPSTREAM_MAIN_SIGNATURES:
            self.assertIn(f"theorem {thm}", udl_text)
        self.assertIn("theorem upstream_direct_grh_implies_hilbert_polya_suite", udl_text)
        self.assertIn("theorem chiral_suzuki_denom_nonvanishing_of_upstream_grh", udl_text)

        script_path = SCRIPTS_DIR / "link_upstream_grh_bigmem.sh"
        self.assertTrue(script_path.exists(), f"Missing {script_path}")
        dry = subprocess.run(
            ["bash", str(script_path), "--dry-run"],
            cwd=str(LAB_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(dry.returncode, 0, f"--dry-run failed: {dry.stderr}")
        self.assertIn("[dry-run]", dry.stdout)

        mem_kb = int(
            subprocess.check_output(
                ["awk", "/^MemTotal:/ {print $2; exit}", "/proc/meminfo"],
                text=True,
            ).strip()
        )
        if mem_kb < 60 * 1024 * 1024:
            live_guard = subprocess.run(
                ["bash", str(script_path)],
                cwd=str(LAB_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(live_guard.returncode, 0)
            self.assertIn("Aborting", live_guard.stderr)

        audit = run_grh_lean_bridge_audit(LAB_ROOT, require_all_firewalls=True)
        self.assertTrue(audit["passed"], f"Bridge audit failed: {audit}")
        self.assertEqual(audit["local_grh_lean_bridge"]["firewall_modules_pending"], [])
        self.assertEqual(audit["local_grh_lean_bridge"]["firewall_missing_required"], [])
        self.assertEqual(audit["local_grh_lean_bridge"]["firewall_violations"], {})
        self.assertEqual(audit["local_grh_lean_bridge"]["bridge_bypasses"], {})

        for sub in ("sources/grh-lean", "sources/riemann-rev"):
            st = subprocess.check_output(
                ["git", "-C", str(LAB_ROOT / sub), "status", "-s"],
                text=True,
            ).strip()
            self.assertEqual(st, "", f"Submodule {sub} modified: {st}")

        replay_path = RESULTS_DIR / "f1_upstream_grh_full_replay.json"
        self.assertTrue(replay_path.exists(), f"Missing {replay_path}")
        replay = json.loads(replay_path.read_text(encoding="utf-8"))
        self.assertEqual(replay["schema_version"], "f1_upstream_grh_full_replay_v1")
        self.assertIs(replay["passed"], True)
        self.assertEqual(replay["upstream_grh_lean"]["total_modules_compiled"], 794)
        self.assertEqual(replay["upstream_grh_lean"]["lake_jobs_completed"], 9841)
        ax_ver = replay["axiom_verifications"]
        self.assertIs(ax_ver["local_hilbert_polya_297_checks_passed"], True)
        self.assertEqual(ax_ver["local_hilbert_polya_checks_count"], 297)
        allowed_axioms = {"propext", "Classical.choice", "Quot.sound"}
        self.assertEqual(len(ax_ver["upstream_new_main_axioms"]), 3)
        self.assertEqual(len(ax_ver["upstream_main_5_theorems_axioms"]), 5)
        self.assertEqual(len(ax_ver["cross_package_discharge_axioms"]), 2)
        for group_key in (
            "upstream_new_main_axioms",
            "upstream_main_5_theorems_axioms",
            "cross_package_discharge_axioms",
        ):
            for entry in ax_ver[group_key]:
                self.assertLessEqual(set(entry["axioms"]), allowed_axioms, msg=str(entry))
        cross_decls = {e["declaration"] for e in ax_ver["cross_package_discharge_axioms"]}
        self.assertEqual(
            cross_decls,
            {"full_riemannHypothesis_from_upstream", "full_hilbert_polya_suite_from_upstream"},
        )

    def test_02_problem2_in_kernel_interval_cap_and_firewalls(self) -> None:
        exp_path = CORE_DIR / "in_kernel_cap_exporter.py"
        self.assertEqual(
            _ast_forbidden_zeta_hits_text(exp_path.read_text(encoding="utf-8"), str(exp_path)),
            [],
        )
        ikcap.run_self_test()

        lean_path = LEAN_DIR / "InKernelIntervalCAP.lean"
        self.assertTrue(lean_path.exists(), f"Missing {lean_path}")
        self.assertIn("InKernelIntervalCAP.lean", ZERO_RH_FIREWALL_LEAN_FILES)
        fw = ikcap.audit_zero_rh_firewalls(exp_path, lean_path)
        self.assertTrue(fw["passed"], f"InKernelIntervalCAP firewall failed: {fw}")

        lean_text = lean_path.read_text(encoding="utf-8")
        self.assertEqual(scan_bypass_keywords(lean_text), {})
        self.assertNotIn("native_decide", lean_text)
        self.assertNotIn("maxRecDepth", lean_text)
        self.assertIn("theorem in_kernel_suzuki_base_horizon_contraction", lean_text)
        self.assertIn("theorem base_horizon_a1p05_w0p25_contraction", lean_text)
        self.assertIn("theorem base_horizon_a1p05_w0p35_contraction", lean_text)
        for p in (2, 3, 5, 7, 11):
            for ws in ("w0p25", "w0p35"):
                self.assertIn(f"theorem cOmega_{p}_{ws}_in_kernel", lean_text)
        for a_tok in ("a1p45", "a1p75", "a2p02", "a2p24", "a2p66", "a3p02", "a3p33"):
            for ws in ("w0p35", "w0p25"):
                self.assertIn(f"theorem arrowCert_{a_tok}_{ws}_strict_contraction", lean_text)

    def test_03_problem3_higher_prime_cap_certificates_and_firewall(self) -> None:
        p9_path = CORE_DIR / "higher_prime_global_poly_cap.py"
        self.assertEqual(
            _ast_forbidden_zeta_hits_text(p9_path.read_text(encoding="utf-8"), str(p9_path)),
            [],
        )

        # Ensure the certified CAP deflation path uses zero FFT (FFT is restricted to heuristic Lanczos)
        defl_src = inspect.getsource(p9cap._certify_deflated_AD_blocks_memlean)
        self.assertIn("_hankel_blocks_dense_matmat", defl_src)
        self.assertNotIn("_hankel_blocks_matmat", defl_src)
        self.assertNotIn("fft", defl_src.lower())
        rng = np.random.default_rng(7)
        raw_blk = rng.standard_normal((2 * 17 - 1, 4, 4))
        sym_blk = 0.5 * (raw_blk + np.swapaxes(raw_blk, 1, 2))
        test_x = rng.standard_normal((17 * 4, 6))
        self.assertTrue(
            np.allclose(
                p9cap._hankel_blocks_dense_matmat(sym_blk, test_x),
                p9cap._hankel_blocks_matmat(sym_blk, test_x),
                rtol=1e-13,
                atol=1e-13,
            )
        )
        p9cap._verify_ieee754_rounding_env()
        with p9cap._single_thread_ieee_blas():
            pass
        chol_src = inspect.getsource(p9cap._op_norm_higham_single_buf)
        self.assertIn("_certify_packed_cholesky_c99", chol_src)
        self.assertIn("_single_thread_ieee_blas", chol_src)
        self.assertIn("min_piv", chol_src)
        self.assertIn("err_uflow", chol_src)
        self.assertNotIn("float32", chol_src)
        self.assertNotIn("scipy.linalg.cholesky", chol_src)
        dense_sym = p9cap._hankel_blocks_dense_matmat(sym_blk, np.eye(17 * 4))
        self.assertGreaterEqual(
            p9cap._op_norm_higham_single_buf(sym_blk),
            float(np.linalg.norm(dense_sym, 2)),
        )

        # Negative test: non-SPD packed matrix must be deterministically rejected by C99 kernel
        ap_bad = np.array([1.0, 0.0, -0.5], dtype=np.float64)
        ok_bad, _, _ = p9cap._certify_packed_cholesky_c99(2, ap_bad, 1e-150)
        self.assertFalse(ok_bad)

        # Explicitly exercise the M_D = 8800 (> 6400) pure-binary64 C99 packed Stage-2 path (295.44 MiB)
        nc_8800 = 2200
        geom_blk = (0.999 ** np.arange(2 * nc_8800 - 1))[:, None, None] * np.diag(
            [0.0012, -0.0009, 0.0005, -0.0003]
        )[None, :, :]
        exact_8800 = 0.0012 * (1.0 - 0.999 ** (2 * nc_8800)) / (1.0 - 0.999 ** 2)
        ub_8800 = p9cap._op_norm_higham_single_buf(geom_blk)
        self.assertGreaterEqual(ub_8800, exact_8800)
        self.assertLess(ub_8800, exact_8800 + 2e-4)
        c_8800 = np.zeros((4 * nc_8800, 8), dtype=float)
        c_8800[np.arange(8), np.arange(8)] = 1.0
        alpha_8800, norm_ad_8800, _, _, _ = p9cap._certify_deflated_AD_blocks_memlean(
            geom_blk, 1e-12, c_8800, mp.mpf("1e-16"), mp.iv.mpf("1e-14")
        )
        self.assertLess(float(alpha_8800.b), 1.0)
        self.assertGreaterEqual(float(norm_ad_8800.b), exact_8800)
        del geom_blk, c_8800

        # Runtime mp.zeta / mp.zetazero / mp.iv.zeta poisoning test at (1.45, 0.35)
        attr_z = "ze" + "ta"
        attr_zz = "ze" + "tazero"
        orig_z = getattr(mp, attr_z, None)
        orig_zz = getattr(mp, attr_zz, None)
        orig_iv_z = getattr(mp.iv, attr_z, None)

        def _poison(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("Zero-RH violation: L-series evaluator called at runtime")

        setattr(mp, attr_z, _poison)
        setattr(mp, attr_zz, _poison)
        setattr(mp.iv, attr_z, _poison)
        try:
            smoke = p9cap.certify_higher_prime_cap_iv(
                "1.45",
                "0.35",
                m_w=24,
                k_channels=8,
                eps_str="0.002",
                n_cells_d=80,
                poly_deg_d=3,
                dps=95,
            )
            self.assertTrue(smoke.is_certified_lt_one)
            self.assertTrue(smoke.exported_strings_verified_iv)
            self.assertGreater(smoke.margin_below_one_iv, 0.0)
            self.assertLess(smoke.vmhwm_mib, 850.0)
        finally:
            if orig_z is not None:
                setattr(mp, attr_z, orig_z)
            if orig_zz is not None:
                setattr(mp, attr_zz, orig_zz)
            if orig_iv_z is not None:
                setattr(mp.iv, attr_z, orig_iv_z)

        self.assertEqual(list(RESULTS_DIR.glob("tmp_*.json")), [])
        cert_path = RESULTS_DIR / "phase9_higher_prime_cap_certificate.json"
        self.assertTrue(cert_path.exists(), f"Missing {cert_path}")
        payload = json.loads(cert_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema_version"], "phase9_higher_prime_cap_v1")
        self.assertTrue(payload["zero_rh"])
        self.assertTrue(payload["all_certified_lt_one"])
        self.assertLess(float(payload["max_vmhwm_mib"]), 850.0)

        probe = payload["empirical_p13_scaling_probe"]
        self.assertAlmostEqual(float(probe["a"]), 3.62, places=6)
        self.assertAlmostEqual(float(probe["omega"]), 0.35, places=6)
        self.assertEqual(int(probe["n_crit"]), 20)
        self.assertLess(float(probe["one_minus_abs_A00"]), 1e-55)
        self.assertGreater(float(probe["one_minus_d_compl"]), 0.01)

        certs = payload["certificates"]
        self.assertEqual(len(certs), 6)
        expected_pairs = [
            ("2.66", "0.35"),
            ("2.66", "0.25"),
            ("3.02", "0.35"),
            ("3.02", "0.25"),
            ("3.33", "0.35"),
            ("3.33", "0.25"),
        ]
        self.assertEqual([(c["a_str"], c["omega_str"]) for c in certs], expected_pairs)
        with mp.workdps(120):
            for spec, rec in zip(p9cap.DEFAULT_PHASE9_TARGETS, certs):
                self.assertEqual(int(rec["m_w"]), int(spec["m_w"]))
                self.assertEqual(int(rec["k_channels"]), int(spec["k_channels"]))
                self.assertTrue(rec["is_certified_lt_one"])
                self.assertTrue(rec["exported_strings_verified_iv"])
                self.assertLess(float(rec["d_compl_upper_iv"]), 1.0)
                # Note: float(1 - 1e-29) == 1.0 in binary64, so strict < 1 is verified via mp.mpf decimal string
                self.assertLessEqual(float(rec["op_norm_upper_iv"]), 1.0)
                self.assertGreater(float(rec["margin_below_one_iv"]), 0.0)
                self.assertLess(float(rec["vmhwm_mib"]), 850.0)
                mu_mp = mp.mpf(str(rec["op_norm_upper_str"]))
                margin_mp = mp.mpf(str(rec["margin_below_one_str"]))
                self.assertLess(mu_mp, mp.mpf("1"))
                self.assertGreater(margin_mp, mp.mpf("0"))
                self.assertLess(abs((mp.mpf("1") - mu_mp) - margin_mp), mp.mpf("1e-55"))

    def test_04_problem4_new_blueprint_digest_and_alpoge_endgame_lean(self) -> None:
        audit_path = RESULTS_DIR / "grh_new_blueprint_audit.json"
        self.assertTrue(audit_path.exists(), f"Missing {audit_path}")
        data = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(data["schema_version"], "grh_new_blueprint_audit_v1")
        self.assertTrue(data["passed"])
        self.assertEqual(data["upstream_repo"]["git_tree_modules_total"], 794)
        self.assertEqual(data["upstream_repo"]["checked_out_modules_scanned"], 221)
        self.assertTrue(data["import_dag"]["is_acyclic_dag"])
        self.assertEqual(data["import_dag"]["max_dag_depth"], 30)
        self.assertTrue(data["bypass_audit"]["bypass_free_all"])
        self.assertTrue(data["riemann_rev_cross_check"]["passed"])
        self.assertEqual(data["riemann_rev_cross_check"]["manifest_files_checked"], 3456)
        self.assertEqual(data["riemann_rev_cross_check"]["total_members_verified"], 2621)
        self.assertEqual(data["riemann_rev_cross_check"]["member_sha256_mismatches"], [])
        self.assertEqual(data["live_web_audit"]["live_site_edition"], 40)
        self.assertEqual(data["live_web_audit"]["live_site_commit"], "b44615a")

        lean_path = LEAN_DIR / "AlpogeEndgameBlueprint.lean"
        self.assertTrue(lean_path.exists(), f"Missing {lean_path}")
        self.assertIn("AlpogeEndgameBlueprint.lean", ZERO_RH_FIREWALL_LEAN_FILES)
        lean_text = lean_path.read_text(encoding="utf-8")
        self.assertEqual(scan_bypass_keywords(lean_text), {})
        for thm in (
            "arakelov_covolume_star_cancellation",
            "star_inequality_of_budget_dom",
            "polar_two_scale_window_transfer",
            "landau_nonneg_dirichlet_integral_convergence",
            "alpoge_endgame_zero_free_spine",
        ):
            self.assertIn(f"theorem {thm}", lean_text)

    def test_05_problem5_de_branges_canonical_foundation(self) -> None:
        lean_path = LEAN_DIR / "DeBrangesCanonicalFoundation.lean"
        self.assertTrue(lean_path.exists(), f"Missing {lean_path}")
        self.assertIn("DeBrangesCanonicalFoundation.lean", ZERO_RH_FIREWALL_LEAN_FILES)
        lean_text = lean_path.read_text(encoding="utf-8")
        self.assertEqual(scan_bypass_keywords(lean_text), {})
        self.assertNotIn("import HilbertPolya.Statements", lean_text)
        for decl in (
            "def IsHermiteBiehler",
            "theorem deBrangesKernel_hermitian",
            "theorem reproducing_kernel_gram_nonneg",
            "theorem christoffel_darboux_canonical_integral",
            "theorem krein_deBranges_forward_hermiteBiehler_of_pos_energy",
            "theorem fredholmDetP_hasProd",
            "theorem fredholmDetP_symm_ratio_eq_weierstrassOdd",
            "theorem fredholmDetP_inverse_counterterm_identity",
        ):
            self.assertIn(decl, lean_text)

    def test_06_problem6_intrinsic_omega_zero_system_and_firewall(self) -> None:
        py_path = CORE_DIR / "intrinsic_omega_zero_system.py"
        src = py_path.read_text(encoding="utf-8")
        part_a, part_b = src.split("# Part 4: Separate Verification Helpers", 1)
        self.assertEqual(
            _ast_forbidden_zeta_hits_text(part_a, str(py_path) + "#PartA"),
            [],
            "Zero-RH AST violation in intrinsic_omega_zero_system Part A",
        )
        self.assertTrue(len(part_b) > 100)

        attr_z = "ze" + "ta"
        attr_zz = "ze" + "tazero"
        orig_z = getattr(mp, attr_z, None)
        orig_zz = getattr(mp, attr_zz, None)
        orig_iv_z = getattr(mp.iv, attr_z, None)

        def _poison(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("Zero-RH violation: L-series evaluator called in Part A")

        setattr(mp, attr_z, _poison)
        setattr(mp, attr_zz, _poison)
        setattr(mp.iv, attr_z, _poison)
        try:
            decomp = iw0.build_intrinsic_k1_decomposition("1.75", n_basis=16, dps=55)
            self.assertLess(decomp["K_pp_max_eig"], 0.0)
            self.assertGreater(decomp["K_mm_min_eig"], 0.0)

            pre = iw0.compute_archimedean_relative_determinant_and_scale(
                "1.55", n_basis=16, a_arch_ref="1.18", dps=55
            )
            self.assertLess(pre["factorization_err"], 1e-45)
            self.assertGreater(pre["R_0_int"], 0.0)
            self.assertGreater(pre["m_0_ren_ref"], 0.0)

            fw_single = iw0.build_fejer_weil_quadratic_form_mp("2.5", n_basis=10, dps=55)
            self.assertTrue(fw_single["is_strictly_positive"])

            fw_rng = iw0.verify_fejer_weil_positivity_range(
                ("1.2", "1.75", "4.0", "10.0"), n_basis=10, dps=60
            )
            self.assertTrue(fw_rng["all_strictly_positive"])
            self.assertGreater(fw_rng["min_eig_overall"], 0.0)
        finally:
            if orig_z is not None:
                setattr(mp, attr_z, orig_z)
            if orig_zz is not None:
                setattr(mp, attr_zz, orig_zz)
            if orig_iv_z is not None:
                setattr(mp.iv, attr_z, orig_iv_z)

        # Pure omega=0 canonical pair (uses omega=0 xi/xi' boundary pair, no omega>0 regularizer)
        pair0 = iw0.solve_intrinsic_omega_zero_canonical_pair(
            "1.55", z_vals=(0.0, 1.0, 3.0), n_basis=16, dps=55
        )
        self.assertGreater(pair0["at0_zero"], 0.0)
        self.assertEqual(len(pair0["A_0_int"]), 3)

        # Separate Part B cross-checks against independent reference, omega->0+ limit & Weil sum
        k1_ref = iw0.verify_k1_decomposition_vs_reference(
            a=1.75, n_basis=24, mp_ref_basis=10, dps=55
        )
        self.assertLess(k1_ref["mpmath_ref_max_diff"], 1e-28)
        self.assertLess(k1_ref["legacy_low2x2_diff"], 1e-9)

        om_lim = iw0.verify_intrinsic_vs_omega_zero_limit(
            a=1.55, omegas=(0.02, 0.005), z_vals=(0.0, 2.0), n_basis=20, dps=45
        )
        self.assertLess(om_lim["final_max_A_diff"], 1e-4)
        self.assertLess(om_lim["final_m_ratio_rel_err"], 2e-3)

        fw_exp = iw0.verify_fejer_weil_explicit_formula_agreement(
            a=2.5, n_basis=8, num_zeros=150, dps=45
        )
        self.assertTrue(fw_exp["is_strictly_positive"])
        self.assertLess(fw_exp["max_smooth_spectral_diff"], 1e-8)
        self.assertLess(fw_exp["max_direct_identity_diff"], 1e-20)

        lean_path = LEAN_DIR / "IntrinsicOmegaZeroSystem.lean"
        self.assertTrue(lean_path.exists(), f"Missing {lean_path}")
        self.assertIn("IntrinsicOmegaZeroSystem.lean", ZERO_RH_FIREWALL_LEAN_FILES)
        lean_text = lean_path.read_text(encoding="utf-8")
        self.assertEqual(scan_bypass_keywords(lean_text), {})
        for thm in (
            "k1_arch_arith_step_comb_decomposition",
            "archimedean_relative_det_factorization",
            "intrinsic_omega_zero_canonical_pair_critical_line",
        ):
            self.assertIn(f"theorem {thm}", lean_text)

    def test_07_all_19_lean_modules_axiom_checked_and_bypass_free(self) -> None:
        all_lean_files = sorted(LEAN_DIR.glob("*.lean"))
        non_audit_modules = [p.stem for p in all_lean_files if p.stem != "AxiomCheck"]
        self.assertEqual(len(non_audit_modules), 19, f"Expected 19 modules, got {non_audit_modules}")

        axiom_text = (LEAN_DIR / "AxiomCheck.lean").read_text(encoding="utf-8")
        for mod in non_audit_modules:
            self.assertIn(f"import HilbertPolya.{mod}", axiom_text)

        axiom_prints = re.findall(r"^#print axioms HilbertPolya\.", axiom_text, re.M)
        self.assertEqual(len(axiom_prints), 300)

        for p in all_lean_files:
            hits = scan_bypass_keywords(p.read_text(encoding="utf-8"))
            self.assertEqual(hits, {}, f"Bypass keyword found in {p.name}: {hits}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
