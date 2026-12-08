"""
Phase 7 Verification Suite: Prime-3 Cusp (a = 1.75 > sqrt(3)) Zero-RH K=6 CAP,
Lean 4 Fixed-a Parity Comb Expansion, and Post-GRH Global Sum Rule & Sato Hyperfunction Closure.
"""

import ast
import gc
from pathlib import Path
import re
import sys
import unittest

import mpmath
from mpmath import mp
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT_DIR / "src" / "core"
SUPP_DIR = ROOT_DIR / "src" / "supplement"
for _p in (str(CORE_DIR), str(SUPP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import multichannel_seesaw_reduction as msr
from omega_zero_limit import verify_parity_comb_second_order_expansion
from post_grh_infinite_horizon import (
    verify_post_grh_global_sum_rule_closure,
    verify_sato_hyperfunction_canonical_convergence,
)


def _strip_lean_comments(text: str) -> str:
    """Strip Lean 4 line (-- ...) and nested block (/- ... -/) comments."""
    no_block = re.sub(r"/\-.*?\-/", "", text, flags=re.DOTALL)
    lines = [re.sub(r"--.*$", "", ln) for ln in no_block.splitlines()]
    return "\n".join(lines)


def _vmhwm_mib() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    return -1.0


class TestPhase7Prime3CombAndHyperfunction(unittest.TestCase):
    def test_01_lean_firewalls_and_axiom_audit(self) -> None:
        lean_dir = ROOT_DIR / "lean" / "HilbertPolya"
        for mod_name in ("ParityCombExpansion.lean", "SeesawReduction.lean"):
            raw = (lean_dir / mod_name).read_text(encoding="utf-8")
            code = _strip_lean_comments(raw)
            for forbidden in (
                "RiemannZetaZerosOnLine",
                "DirichletLZerosOnLine",
                "GlobalInfiniteHorizon",
                "grh-lean",
            ):
                self.assertNotIn(forbidden, code, f"{mod_name} breached Zero-RH firewall: {forbidden}")
            for bad_kw in ("sorry", "native_decide"):
                self.assertNotIn(bad_kw, code, f"{mod_name} contains forbidden {bad_kw}")
            self.assertIsNone(
                re.search(r"\b(axiom|opaque)\b", code),
                f"{mod_name} declares axiom or opaque",
            )

        post_raw = (lean_dir / "PostGRHSumRuleAndHyperfunction.lean").read_text(encoding="utf-8")
        post_code = _strip_lean_comments(post_raw)
        self.assertIn("RiemannZetaZerosOnLine", post_code)
        self.assertNotIn("sorry", post_code)
        self.assertNotIn("native_decide", post_code)
        self.assertIsNone(re.search(r"\b(axiom|opaque)\b", post_code))

        ax_raw = (lean_dir / "AxiomCheck.lean").read_text(encoding="utf-8")
        expected_modules = [
            "HilbertPolya.Statements",
            "HilbertPolya.VonMangoldtLimit",
            "HilbertPolya.HermiteBiehlerPositivity",
            "HilbertPolya.ReversePositivity",
            "HilbertPolya.LocalNoGo",
            "HilbertPolya.SeesawReduction",
            "HilbertPolya.ParityCombExpansion",
            "HilbertPolya.GlobalInfiniteHorizon",
            "HilbertPolya.PostGRHSumRuleAndHyperfunction",
        ]
        for mod in expected_modules:
            self.assertIn(f"import {mod}", ax_raw)
        n_print_axioms = ax_raw.count("#print axioms")
        self.assertGreaterEqual(n_print_axioms, 100)

        # AST check on Zero-RH Python CAP engine
        py_src = (CORE_DIR / "multichannel_seesaw_reduction.py").read_text(encoding="utf-8")
        tree = ast.parse(py_src)
        forbidden_tokens = ("zeta", "hurwitz", "zetazero")
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Name):
                names.append(node.id)
            elif isinstance(node, ast.Attribute):
                names.append(node.attr)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.append(node.name)
            elif isinstance(node, ast.alias):
                names.append(node.name)
            for nm in names:
                low = nm.lower()
                for tok in forbidden_tokens:
                    self.assertNotIn(tok, low, f"Forbidden AST symbol {nm!r} in multichannel_seesaw_reduction.py")

    def test_02_exact_ak_conv_enclosure_tightness(self) -> None:
        dps = 35
        with mp.workdps(dps):
            knots_frac = msr._build_graded_hermite_knots(1.75, 128)
            knots_f = np.array([float(k) for k in knots_frac], dtype=float)
            raw_vecs = msr._compute_trial_hermite_eigenvectors(1.75, 0.25, knots_f, 6)
            spline = msr._build_orthonormal_spline_basis_iv(knots_frac, raw_vecs, 6)
            A_K = msr._enclose_AK_exact_conv_iv(spline, "1.75", "0.25", dps=dps)

            max_rad = 0.0
            for i in range(6):
                for j in range(6):
                    rad = float(mp.mpf(A_K[i][j].b) - mp.mpf(A_K[i][j].a)) / 2.0
                    max_rad = max(max_rad, rad)
            a00_abs_hi = float(max(abs(mp.mpf(A_K[0][0].a)), abs(mp.mpf(A_K[0][0].b))))
            self.assertLess(max_rad, 1e-7)
            self.assertGreater(1.0 - a00_abs_hi, 0.0)

    def test_03_zero_rh_prime3_cusp_k6_cap(self) -> None:
        orig_mpmath_zeta = mpmath.zeta
        orig_mpmath_zetazero = mpmath.zetazero
        orig_mp_zeta = mp.zeta
        orig_mp_zetazero = mp.zetazero
        orig_iv_zeta = mpmath.iv.zeta

        def _poison(*_args, **_kwargs):
            raise RuntimeError("FORBIDDEN_ZETA_CALL")

        try:
            mpmath.zeta = _poison
            mpmath.zetazero = _poison
            mp.zeta = _poison
            mp.zetazero = _poison
            mpmath.iv.zeta = _poison

            for om in (0.35, 0.25):
                cert = msr.certify_prime3_cusp_k6_iv(omega=om, a=1.75)
                self.assertTrue(cert.is_certified_lt_one, f"CAP failed at omega={om}")
                self.assertLess(cert.op_norm_upper_iv, 1.0)
                self.assertLess(cert.d_compl_upper_iv, 1.0)
                self.assertGreater(cert.margin_below_one_iv, 1e-10)
                self.assertLess(_vmhwm_mib(), 512.0)
                gc.collect()
        finally:
            mpmath.zeta = orig_mpmath_zeta
            mpmath.zetazero = orig_mpmath_zetazero
            mp.zeta = orig_mp_zeta
            mp.zetazero = orig_mp_zetazero
            mpmath.iv.zeta = orig_iv_zeta

    def test_04_parity_comb_second_order_expansion(self) -> None:
        res = verify_parity_comb_second_order_expansion(a=1.75, n_basis=24)
        self.assertTrue(res["all_contractive"])
        self.assertLess(res["K_pp_max_eig"], 0.0)
        self.assertGreater(res["K_mm_min_eig"], 0.0)
        self.assertGreaterEqual(res["empirical_o2_slope"], 1.90)

    def test_05_post_grh_global_sum_rule_closure(self) -> None:
        res = verify_post_grh_global_sum_rule_closure()
        self.assertLess(res["max_ode_balance_err"], 1.5e-4)
        self.assertLess(res["max_squeeze_violation"], 1e-11)
        self.assertLess(res["max_final_Ba_deriv0_ratio"], 1e-10)

    def test_06_sato_hyperfunction_canonical_convergence(self) -> None:
        res = verify_sato_hyperfunction_canonical_convergence(a=1.75)
        self.assertGreaterEqual(res["slope_strip_A"], 0.80)
        self.assertGreaterEqual(res["slope_strip_B"], 0.85)
        self.assertGreaterEqual(res["slope_dist_B"], 0.85)

        rows = res["rows"]
        for metric in ("strip_sup_err_A", "strip_sup_err_B", "dist_pairing_err_B", "sato_contour_err_B"):
            vals = [r[metric] for r in rows]
            for prev, curr in zip(vals[:-1], vals[1:]):
                self.assertLess(curr, prev, f"{metric} did not decay monotonically as omega -> 0+: {vals}")

        jumps = res["jump_rows"]
        self.assertLess(jumps[-1]["jump_err_A"], jumps[0]["jump_err_A"])
        self.assertLess(jumps[-1]["jump_err_B"], jumps[0]["jump_err_B"])


if __name__ == "__main__":
    unittest.main()
