"""
Phase 4 Automated Verification Suite:
  - Test 1: Lean 4 LocalNoGo.lean & AxiomCheck.lean RH-free firewall & zero-sorry/zero-axiom check
  - Test 2: Phase 4 Python AST Prime-Free Firewall (positive + negative injection tests)
  - Test 3: System A (Smooth Wu-Sprung Abel Inversion + 1D Schrodinger Trace vs Fractal d~1.5)
  - Test 4: System B (BBM Shift-Dilation + Bellissard Deficiency/Isometry/Hurwitz L^2 Obstructions)
  - Test 5: System C (Multi-Channel Positive Seesaw Toy + Minimal Triad + Non-Uniform q_nodes)
  - Test 6: Unconditional mpmath.iv 2x2 Block-Schur CAP at a=1.35 (omega=0.35 & 0.25) under mp.zeta poison
"""

from __future__ import annotations

import ast
from fractions import Fraction
import math
from pathlib import Path
import subprocess
import sys
import time
import unittest

import mpmath as mp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_CORE = REPO_ROOT / "src" / "core"
if str(SRC_CORE) not in sys.path:
    sys.path.insert(0, str(SRC_CORE))

from prime_free_ast_guard import (  # noqa: E402
    _CONST_LIMIT_FAIL,
    _eval_const_expr_raw,
)
from local_origin_and_nogo import (  # noqa: E402
    LOCAL_PHYSICAL_CONSTRUCTORS,
    audit_phase4_prime_free_ast,
    audit_source_ast_prime_free,
    build_bbm_laguerre_matrices,
    build_multichannel_seesaw_toy,
    compute_smooth_gaussian_trace_spectrum,
    get_riemann_zeros_oracle,
    reconstruct_wu_sprung_oscillatory_potential_oracle,
    solve_smooth_wu_sprung_schrodinger,
    summarize_minimal_emergence_triad,
    verify_bellissard_diagnostics_suite,
    verify_bellissard_hurwitz_divergence_oracle,
    verify_bohr_sommerfeld_smooth,
)
from unconditional_reverse_positivity import (  # noqa: E402
    _assemble_galerkin_blocks_fast_iv,
    _enclose_left_proj_hs_sq_block_iv,
    _jet2_scale,
    _shift_leg_moments_on_subpanel,
    assemble_nonuniform_galerkin_iv,
    build_galerkin_matrix_iv,
    certify_suzuki_contraction_block_schur_iv,
    certify_suzuki_contraction_nonuniform_iv,
    make_cusp_adapted_rational_q_nodes,
    _enclose_kappa_smooth_jet2,
    g_tilde_jet2,
    make_iv_kernel_params,
    verify_symm_op_norm_cholesky_iv,
)


class TestPhase4OriginAndNoGo(unittest.TestCase):
    def test_01_lean_local_nogo_rh_free_firewall_and_axiom_check(self) -> None:
        nogo_path = REPO_ROOT / "lean" / "HilbertPolya" / "LocalNoGo.lean"
        axiom_path = REPO_ROOT / "lean" / "HilbertPolya" / "AxiomCheck.lean"
        self.assertTrue(nogo_path.exists(), f"Missing {nogo_path}")
        self.assertTrue(axiom_path.exists(), f"Missing {axiom_path}")

        import re

        nogo_src = nogo_path.read_text(encoding="utf-8")
        nogo_code = re.sub(r"/-.*?-/", "", nogo_src, flags=re.S)
        nogo_code = "\n".join(line.split("--", 1)[0] for line in nogo_code.splitlines())
        self.assertIn("set_option autoImplicit false", nogo_code)
        self.assertNotIn("import HilbertPolya.Statements", nogo_src)
        for forbidden in (
            "HilbertPolya.Statements",
            "RiemannZetaZerosOnLine",
            "DirichletLZerosOnLine",
            "PrimitiveDirichletLZerosOnLine",
            "sorry",
            "admit",
            "native_decide",
        ):
            self.assertNotIn(forbidden, nogo_code, f"Forbidden token '{forbidden}' found in LocalNoGo.lean code")

        for line in nogo_src.splitlines():
            stripped = line.strip()
            self.assertFalse(stripped.startswith("axiom "), f"Custom axiom in LocalNoGo.lean: {line}")
            self.assertFalse(stripped.startswith("opaque "), f"Opaque decl in LocalNoGo.lean: {line}")

        expected_theorems = (
            "tendsto_riemannVonMangoldt_div_rpow_atTop_of_le_one",
            "tendsto_riemannVonMangoldt_div_rpow_zero_of_one_lt",
            "riemannVonMangoldt_not_tendsto_div_rpow",
            "powerLaw_weyl_no_go_littleO",
            "powerLaw_weyl_no_go_bounded_error",
            "norm_eq_of_adjoint_comp_self",
            "not_in_range_of_ker_adjoint",
            "proper_isometry_no_bounded_inverse",
            "no_bounded_left_inverse_of_approx_null",
            "inverse_ratio_unbounded_of_approx_null",
            "symmetric_no_nonreal_eigenvalue",
            "deficiency_asymmetry_no_injective_pairing",
            "adjoint_seesaw_inner_eq_norm_sq",
            "adjoint_seesaw_inner_nonneg",
            "multi_channel_gram_nonneg",
        )
        axiom_src = axiom_path.read_text(encoding="utf-8")
        self.assertIn("import HilbertPolya.LocalNoGo", axiom_src)
        for thm in expected_theorems:
            self.assertIn(thm, nogo_src)
            self.assertIn(f"#print axioms HilbertPolya.LocalNoGo.{thm}", axiom_src)

        lake_bin = Path.home() / ".elan" / "bin" / "lake"
        if lake_bin.exists():
            proc = subprocess.run(
                ["taskset", "-c", "0,1", str(lake_bin), "env", "lean", "HilbertPolya/AxiomCheck.lean"],
                cwd=str(REPO_ROOT / "lean"),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, f"Lean AxiomCheck failed:\n{proc.stdout}\n{proc.stderr}")
            combined = proc.stdout + "\n" + proc.stderr
            self.assertNotIn("sorryAx", combined)
            for thm in expected_theorems:
                self.assertIn(f"HilbertPolya.LocalNoGo.{thm}", combined)

    def test_02_ast_firewall_positive_and_negative_injections(self) -> None:
        audit_res = audit_phase4_prime_free_ast()
        self.assertTrue(audit_res["passed"])
        self.assertGreaterEqual(audit_res["n_audited_functions"], len(LOCAL_PHYSICAL_CONSTRUCTORS))
        self.assertEqual(audit_res["n_audited_functions"], 13)

        # Positive sanity: benign top-level `from math import sin` and standard typing/cmath/dataclass must pass
        good_res = audit_source_ast_prime_free(
            "from dataclasses import dataclass\nfrom math import sin\nfrom cmath import exp\nfrom typing import Dict\n"
            "@dataclass\nclass Pt:\n    x: float\ndef f(x: float) -> Dict[str, float]:\n    return {'s': sin(x), 'e': abs(exp(1j * x))}\n",
            entry_names=["f"],
        )
        self.assertTrue(good_res["passed"])

        # Negative injection checks: AST firewall MUST reject every cheat attempt
        # (including module-global aliases, 3-hop global chains, AugAssign, control-flow globals/imports,
        #  importlib, builtins reflection, complex literals, prime tuples, helper classes, and bad `from math`)
        bad_snippets = [
            ("import mpmath as mp\ndef f(x):\n    return mp.zeta(0.5 + 1j * x)\n", None),
            ("def f(n):\n    return zetazero(n)\n", None),
            ("import sympy\ndef f(n):\n    return sympy.prime(n)\n", None),
            ("def f(mp, x):\n    return mp.zeta(0.5 + 1j, x + 1)\n", None),
            ("def f(x):\n    fn = getattr(x, 'eval')\n    return fn('1')\n", None),
            ("def f():\n    return eval('1 + 1')\n", None),
            ("def f():\n    return [14.13472514, 21.0220396]\n", None),
            ("def f(hurwitz_val):\n    return hurwitz_val + 1\n", None),
            ("import mpmath as mp\nHIDDEN = mp.zeta\ndef f(x):\n    return HIDDEN(x)\n", ["f"]),
            ("import mpmath as mp\nA = mp.zeta\nB = A\nC = B\ndef f(x):\n    return C(x)\n", ["f"]),
            ("BAD_Z = [14.13472514, 21.0220396]\ndef f():\n    return BAD_Z[0]\n", ["f"]),
            ("def f():\n    return 0.5 + 14.13472514j\n", ["f"]),
            ("P = (2, 3, 5, 7, 11)\ndef f():\n    return sum(P)\n", ["f"]),
            ("from canonical_hamiltonian import xi_mp\ndef f(x):\n    return xi_mp(x)\n", ["f"]),
            ("import mpmath as mp\nclass H:\n    def g(self, x):\n        return mp.zeta(x)\ndef f(x):\n    return H().g(x)\n", ["f"]),
            # Hardening 1: Top-level ast.AugAssign
            ("X = 0.0\nX += 14.134725\ndef f():\n    return X\n", ["f"]),
            # Hardening 2: Module-level control-flow globals & nested imports (if/for/while/with/try/try*/match)
            ("if True:\n    X = 14.13472514\ndef f():\n    return X\n", ["f"]),
            ("for _ in (1,):\n    X = 14.13472514\ndef f():\n    return X\n", ["f"]),
            ("while False:\n    X = 14.13472514\ndef f():\n    return X\n", ["f"]),
            ("with open('/dev/null') as _:\n    X = 14.13472514\ndef f():\n    return X\n", ["f"]),
            ("try:\n    X = 14.13472514\nexcept Exception:\n    pass\ndef f():\n    return X\n", ["f"]),
            ("try:\n    pass\nexcept* ValueError:\n    X = 14.13472514\ndef f():\n    return X\n", ["f"]),
            ("match 1:\n    case _:\n        X = 14.13472514\ndef f():\n    return X\n", ["f"]),
            ("if True:\n    import sympy\ndef f(x):\n    return x\n", ["f"]),
            # Hardening 3: importlib
            ("import importlib\ndef f(x):\n    return importlib.import_module('mpmath').zeta(x)\n", ["f"]),
            ("from importlib import import_module\ndef f(x):\n    return import_module('mpmath')\n", ["f"]),
            # Hardening 4: builtins & reflection attributes (__dict__, __globals__, __subclasses__, __builtins__, __import__, getattr)
            ("import builtins\ndef f():\n    return builtins.__dict__['ev' + 'al']('1+1')\n", ["f"]),
            ("def f(obj):\n    return obj.__dict__['ev' + 'al']('1+1')\n", ["f"]),
            ("def f(fn):\n    return fn.__globals__\n", ["f"]),
            ("def f():\n    return ().__class__.__bases__[0].__subclasses__()\n", ["f"]),
            ("def f(x):\n    return x.__builtins__['__import__']('sympy')\n", ["f"]),
            # Negative `from math import ...` cases (nested inside constructor, aliased to dynamic builtin, reflection attr)
            ("def f(x):\n    from math import sin\n    return sin(x)\n", ["f"]),
            ("from math import sin as eval\ndef f(x):\n    return eval('1+1')\n", ["f"]),
            ("from math import __loader__\ndef f():\n    return __loader__\n", ["f"]),
            ("if True:\n    from math import sin as getattr\ndef f(x):\n    return x\n", ["f"]),
            # Hardening 5: Additional reflection, wildcard-import, global-mutator, and handler/match-rest vectors
            ("def f(x):\n    return getattr(x, 'ze' + 'ta')(0.5)\n", ["f"]),
            ("def f(x):\n    return object.__getattribute__(x, 'ze' + 'ta')(0.5)\n", ["f"]),
            ("from operator import attrgetter\ndef f(x):\n    return attrgetter('ze' + 'ta')(x)(0.5)\n", ["f"]),
            ("from math import *\ndef f(x):\n    return sin(x)\n", ["f"]),
            ("D = []\nD.append(14.13472514)\ndef f():\n    return D[0]\n", ["f"]),
            ("X = 0.0\ndef _leak():\n    global X\n    X = 14.13472514\n_leak()\ndef f():\n    return X\n", ["f"]),
            ("try:\n    X = 0.0\nexcept (ValueError, (X := 14.13472514)):\n    pass\ndef f():\n    return X\n", ["f"]),
            ("match {'a': 14.13472514}:\n    case {'b': 1, **X}:\n        pass\ndef f():\n    return X\n", ["f"]),
            ("import sys\ndef f():\n    return sys.meta_path\n", ["f"]),
            ("import ctypes\ndef f():\n    return ctypes.pythonapi\n", ["f"]),
            ("D = []\ndef _leak():\n    D.append(14.13472514)\n_leak()\ndef f():\n    return D[0]\n", ["f"]),
            ("import math\ndef _leak():\n    math.secret = 14.13472514\n_leak()\ndef f():\n    return math.secret\n", ["f"]),
            # Hardening 6: Stdlib reflection/resolution/I/O, string/fractional smuggling,
            # whole-module executable hygiene, aliasing, class bodies, and exempt-name hijacking
            ("import inspect\ndef f(x):\n    return inspect.getattr_static(x, 'z')\n", ["f"]),
            ("from inspect import getattr_static\ndef f(x):\n    return getattr_static(x, 'z')\n", ["f"]),
            ("import inspect\ndef f(x):\n    return inspect.getmembers(x)\n", ["f"]),
            ("import pkgutil\ndef f():\n    return pkgutil.resolve_name('mpmath.zeta')(0.5)\n", ["f"]),
            ("import pydoc\ndef f():\n    return pydoc.locate('mpmath.zeta')(0.5)\n", ["f"]),
            ("from pydoc import locate\ndef f():\n    return locate('mpmath.zeta')(0.5)\n", ["f"]),
            ("import json\ndef f():\n    return json.load(open('data.txt'))\n", ["f"]),
            ("import codecs\ndef f():\n    return codecs.open('data.txt').read()\n", ["f"]),
            ("from pathlib import Path\ndef f():\n    return Path('data.txt').read_text()\n", ["f"]),
            ("import gc\ndef f():\n    return gc.get_objects()\n", ["f"]),
            ("import types\ndef f():\n    return types.SimpleNamespace()\n", ["f"]),
            ("import weakref\ndef f(x):\n    return weakref.ref(x)\n", ["f"]),
            ("import subprocess\ndef f():\n    return subprocess.run(['ls'])\n", ["f"]),
            ("import socket\ndef f():\n    return socket.socket()\n", ["f"]),
            ("import runpy\ndef f():\n    return runpy.run_module('x')\n", ["f"]),
            ("import marshal\ndef f():\n    return marshal.loads(b'')\n", ["f"]),
            ("import pickle\ndef f():\n    return pickle.loads(b'')\n", ["f"]),
            ("def f(x):\n    return object.__setattr__(x, 'a', 1)\n", ["f"]),
            ("def f(x):\n    return object.__delattr__(x, 'a')\n", ["f"]),
            ("from operator import methodcaller\ndef f(x):\n    return methodcaller('upper')(x)\n", ["f"]),
            ("def f():\n    return float('14.13472514')\n", ["f"]),
            ("def f():\n    return float('14.' + '13472514')\n", ["f"]),
            ("def f():\n    return float(f'14.{134725}')\n", ["f"]),
            ("def f():\n    return float('0.046191418')\n", ["f"]),
            ("def f():\n    return float('111.02953554')\n", ["f"]),
            ("def f():\n    return float('-0.000131957')\n", ["f"]),
            ("def f():\n    return 14.0 + 0.13472514\n", ["f"]),
            ("def f():\n    return 21.0 + 0.0220396\n", ["f"]),
            ("def f():\n    return 25.0 + 0.0108571\n", ["f"]),
            ("def f():\n    return 0.5 + 0.13472514j\n", ["f"]),
            ("D = []\nassert not D.append(14.13472514)\ndef f():\n    return D[0]\n", ["f"]),
            ("D = []\n_ = D.append(14.13472514)\ndef f():\n    return D[0]\n", ["f"]),
            ("X = 0.0\nclass _C:\n    global X\n    X = 14.13472514\ndef f():\n    return X\n", ["f"]),
            ("D = []\nclass _C:\n    D.append(14.13472514)\ndef f():\n    return D[0]\n", ["f"]),
            ("D = []\ndef _leak(d=D):\n    d.append(14.13472514)\n_leak()\ndef f():\n    return D[0]\n", ["f"]),
            ("D = []\ndef _leak2():\n    D.append(14.13472514)\ndef _leak1():\n    _leak2()\n_leak1()\ndef f():\n    return D[0]\n", ["f"]),
            ("D = []\nD2 = D\nD2.append(14.13472514)\ndef f():\n    return D[0]\n", ["f"]),
            ("D = []\nlist.append(D, 14.13472514)\ndef f():\n    return D[0]\n", ["f"]),
            ("D = []\ndef _get():\n    return D\n_get().append(14.13472514)\ndef f():\n    return D[0]\n", ["f"]),
            ("import math as m1\nm1.secret = 14.13472514\nimport math as m2\ndef f():\n    return m2.secret\n", ["f"]),
            ("from math import secret\ndef f():\n    return secret\n", ["f"]),
            ("import math as m1\nm1.secret = 14.13472514\nfrom math import secret\ndef f():\n    return secret\n", ["f"]),
            ("import mpmath as mp\ndef run_leak():\n    return mp.zeta(0.5)\ndef f():\n    return run_leak()\n", ["f"]),
            ("D = []\ndef run_leak():\n    D.append(14.13472514)\nrun_leak()\ndef f():\n    return D[0]\n", ["f"]),
            ("D = []\nif __name__ == '__main__':\n    pass\nelse:\n    D.append(14.13472514)\ndef f():\n    return D[0]\n", ["f"]),
            ("def f():\n    return float('14.13472514')\n", None),
            ("def f():\n    return 14.0 + 0.13472514\n", None),
            ("from math import secret\ndef f():\n    return secret\n", None),
            # Hardening 7: Frame/traceback/bytecode reflection, power/slice/format/chr/bytes folding,
            # multi-hop/container/bound-method/dunder_iadd exempt mutations, module-alias writes,
            # additional stdlib reflection/I/O modules, MatchClass, PEP 695 type_params, special constants
            ("def f():\n    return 14 + 134725 * 10 ** -6\n", ["f"]),
            ("def f():\n    return 14134725 * 10 ** -6\n", ["f"]),
            ("def f():\n    return float(f'14.{134725:d}')\n", ["f"]),
            ("def f():\n    return float(f'14.{134725!s}')\n", ["f"]),
            ("def f():\n    return float('14.%d' % 134725)\n", ["f"]),
            ("def f():\n    return float('14.{}'.format(134725))\n", ["f"]),
            ("def f():\n    return float(''.join(['14.', '13472514']))\n", ["f"]),
            ("def f():\n    return float('41527431.41'[::-1])\n", ["f"]),
            ("def f():\n    return chr(122) + chr(101) + chr(116) + chr(97)\n", ["f"]),
            ("def f():\n    return bytes([49, 52, 46, 49, 51, 52, 55]).decode()\n", ["f"]),
            ("def f():\n    return bytearray([49, 52, 46, 49, 51, 52, 55]).decode()\n", ["f"]),
            ("def f():\n    x = 30.0\n    return x + 0.424876\n", ["f"]),
            ("def f():\n    x = 32.0\n    return x + 0.935061\n", ["f"]),
            ("def f():\n    x = 111.0\n    return x + 0.029535\n", ["f"]),
            ("def f():\n    return 0.046191418\n", ["f"]),
            ("def f():\n    return -0.000131957\n", ["f"]),
            ("import mpmath as mp\ndef run_o():\n    return mp.zetazero(1)\ndef f():\n    try:\n        1 / 0\n    except ZeroDivisionError as e:\n        return e.__traceback__.tb_frame.f_globals['run_' + 'o']()\n", ["f"]),
            ("import mpmath as mp\ndef run_o():\n    return mp.zetazero(1)\ndef f():\n    g = (x for x in (1,))\n    return g.gi_frame.f_globals['run_' + 'o']()\n", ["f"]),
            ("import linecache\ndef f():\n    return linecache.getline('x', 1)\n", ["f"]),
            ("import traceback\ndef f():\n    return traceback.extract_stack()\n", ["f"]),
            ("import dis\ndef f(x):\n    return dis.get_instructions(x)\n", ["f"]),
            ("import urllib.request\ndef f():\n    return urllib.request.urlopen('http://x')\n", ["f"]),
            ("import sqlite3\ndef f():\n    return sqlite3.connect('x')\n", ["f"]),
            ("D = []\ndef run_leak():\n    a = D\n    b = a\n    b.append(14.13472514)\ndef f():\n    return D[0]\n", ["f"]),
            ("D = []\ndef run_leak():\n    for d in (D,):\n        d.append(14.13472514)\ndef f():\n    return D[0]\n", ["f"]),
            ("D = []\ndef run_leak():\n    x = (D,)\n    x[0].append(14.13472514)\ndef f():\n    return D[0]\n", ["f"]),
            ("D = []\ndef run_leak():\n    (D if True else []).append(14.13472514)\ndef f():\n    return D[0]\n", ["f"]),
            ("D = []\ndef run_leak():\n    ap = D.append\n    ap(14.13472514)\ndef f():\n    return D[0]\n", ["f"]),
            ("D = []\ndef run_leak():\n    fn = list.append\n    fn(D, 14.13472514)\ndef f():\n    return D[0]\n", ["f"]),
            ("D = []\ndef run_leak():\n    D.__iadd__([14.13472514])\ndef f():\n    return D[0]\n", ["f"]),
            ("D = []\ndef run_leak():\n    def inner(d=D):\n        d.append(14.13472514)\n    inner()\ndef f():\n    return D[0]\n", ["f"]),
            ("D = []\ndef run_leak():\n    if (x := D) is not None:\n        x.append(14.13472514)\ndef f():\n    return D[0]\n", ["f"]),
            ("D = []\ndef run_b(arr):\n    arr.append(14.13472514)\ndef run_a():\n    run_b(D)\ndef f():\n    return D[0]\n", ["f"]),
            ("import math as m1\nimport math as m2\ndef run_leak():\n    a = m1\n    b = a\n    b.secret = 14.13472514\ndef f():\n    return m2.secret\n", ["f"]),
            ("import math as m2\ndef run_leak():\n    import math as m1\n    m1.secret = 14.13472514\ndef f():\n    return m2.secret\n", ["f"]),
            ("import math as m1\nd = m1\nd.secret = 1 + 1\nimport math as m2\ndef f():\n    return m2.secret\n", ["f"]),
            ("from cmath import secret\ndef f():\n    return secret\n", ["f"]),
            ("import ast as a\ndef f():\n    return a.parse('1')\n", ["f"]),
            ("def f(x):\n    match x:\n        case object(zeta=v):\n            return v\n    return 0\n", ["f"]),
            ("import mpmath as mp\ndef run_leak[T: mp.zeta(0.5)]():\n    return 1\ndef f():\n    return 1\n", ["f"]),
            ("import mpmath as mp\ndef f(s):\n    return mp.dirichlet(s, [1])\n", ["f"]),
            ("import numpy as np\ndef f():\n    return np.load('x.npy')\n", ["f"]),
            ("def f():\n    return __file__\n", ["f"]),
            ("P = (1 + 1, 1 + 2, 2 + 3, 3 + 4)\ndef f():\n    return sum(P)\n", ["f"]),
            # Unlisted mpmath / scipy / stdlib symbols
            ("import mpmath as mp\ndef f():\n    return mp.nzeros(10)\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    return mp.backlunds(14)\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    return mp.grampoint(1)\n", ["f"]),
            ("from mpmath import iv\ndef f():\n    return iv.nzeros(5)\n", ["f"]),
            ("from scipy import special\ndef f():\n    return special.zeta(2.0)\n", ["f"]),
            ("import timeit\ndef f():\n    return 1\n", ["f"]),
            ("import cProfile\ndef f():\n    return 1\n", ["f"]),
            ("import zipfile\ndef f():\n    return 1\n", ["f"]),
            ("import pyclbr\ndef f():\n    return 1\n", ["f"]),
            ("from pathlib import Path\ndef f():\n    return str(Path('x'))\n", ["f"]),
            ("def f():\n    return chr(122)\n", ["f"]),
            ("def f():\n    return bytearray([1, 2])\n", ["f"]),
            # Audit prefix / spoofed self-audit / exempt isolation & mutation bypasses
            ("import mpmath as mp\ndef audit_trigger():\n    return mp.nzeros(3)\ndef f():\n    return 1\n", ["f"]),
            ("def audit_source_ast_prime_free():\n    return eval('1')\ndef f():\n    return 1\n", ["f"]),
            ("def run_poison():\n    return exec('1')\ndef f():\n    return 1\n", ["f"]),
            ("def run_poison():\n    return eval('1')\ndef f():\n    return 1\n", ["f"]),
            ("import math\ndef run_poison():\n    return getattr(math, 'pi')\ndef f():\n    return 1\n", ["f"]),
            ("def run_poison():\n    import math\n    return math.pi\ndef f():\n    return 1\n", ["f"]),
            ("X = [1]\ndef run_poison():\n    a = X\n    a += [2]\ndef f():\n    return X[0]\n", ["f"]),
            ("X = [1]\ndef run_poison():\n    object.__setattr__(X, 'a', 1)\ndef f():\n    return X[0]\n", ["f"]),
            ("X = [1]\ndef run_poison(v):\n    match v:\n        case _:\n            a = X\n            a.append(2)\ndef f():\n    return X[0]\n", ["f"]),
            ("X = [1]\ndef run_poison():\n    fn = (lambda a=X: a.append(2))\n    fn()\ndef f():\n    return X[0]\n", ["f"]),
            ("X = [1]\ndef run_poison():\n    return [y.append(2) for y in [X]]\ndef f():\n    return X[0]\n", ["f"]),
            ("X = [1]\ndef run_poison():\n    bytearray.append\n    return X\ndef f():\n    return X[0]\n", ["f"]),
            ("X = [1]\ndef run_get():\n    return X\ndef run_poison():\n    run_get().append(2)\ndef f():\n    return X[0]\n", ["f"]),
            ("X = [1]\ndef _get():\n    return X\ndef run_poison():\n    _get().append(2)\ndef f():\n    return X[0]\n", ["f"]),
            ("X = [1]\nclass Box:\n    def get(self):\n        return X\ndef run_poison():\n    Box().get().append(2)\ndef f():\n    return X[0]\n", ["f"]),
            ("X = 1\ndef run_poison():\n    global X\n    X = 2\ndef f():\n    return X\n", ["f"]),
            ("def run_poison():\n    x = 1\n    def inner():\n        nonlocal x\n        x = 2\n    return x\ndef f():\n    return 1\n", ["f"]),
            ("X = [[1]]\ndef run_poison():\n    next(iter(X)).append(2)\ndef f():\n    return X[0][0]\n", ["f"]),
            ("LOCAL_PHYSICAL_CONSTRUCTORS = ['f']\ndef f():\n    return 1\n", ["f"]),
            ("PURE_INTEGER_BUILDERS = ['f']\ndef f():\n    return 1\n", ["f"]),
            # String / scientific / underscore / PEP-695 bypasses
            ("def f():\n    return ''.join(['14.', '13472514'])\n", ["f"]),
            ("def f():\n    return str.join('', ['ze', 'ta'])\n", ["f"]),
            ("def f():\n    return '1.413472514e1'\n", ["f"]),
            ("def f():\n    return float('1.413472514e1')\n", ["f"]),
            ("def f():\n    return '14.13_47_25_14'\n", ["f"]),
            ("def f():\n    return float('14.13_47_25_14')\n", ["f"]),
            ("def f():\n    s = '14'\n    return int(s)\n", ["f"]),
            ("def f():\n    return complex('0+14.13_47_25_14j')\n", ["f"]),
            ("def f():\n    return list(map(float, ['14.134725']))\n", ["f"]),
            ("def f[zeta]():\n    return 1\n", ["f"]),
            ("def f[**zeta]():\n    return 1\n", ["f"]),
            ("def f[*zeta]():\n    return 1\n", ["f"]),
            ("X = [1]\ndef run_poison():\n    a, X[0] = 1, 2\n", ["run_poison"]),
            ("X = [1]\ndef run_poison():\n    del (X[0],)\n", ["run_poison"]),
            ("import math\ndef run_poison():\n    a, math.sin = 1, (lambda x: 0.0)\n", ["run_poison"]),
            ("X = [1]\ndef run_poison():\n    for X[0] in [2]:\n        pass\n", ["run_poison"]),
            ("X = [1]\ndef run_poison():\n    for a, X[0] in [(1, 2)]:\n        pass\n", ["run_poison"]),
            ("class C:\n    def __enter__(self): return 2\n    def __exit__(self, *a): pass\nX = [1]\ndef run_poison():\n    with C() as X[0]:\n        pass\n", ["run_poison"]),
            ("X = [1]\ndef run_poison():\n    d = {}\n    d[0] = X\n    d[0].append(2)\n", ["run_poison"]),
            ("X = [1]\ndef run_poison():\n    class L: pass\n    b = L()\n    b.x = X\n    b.x.append(2)\n", ["run_poison"]),
            ("X = [1]\nclass Box:\n    x = X\ndef run_poison():\n    Box.x.append(2)\n", ["run_poison"]),
            ("X = [1]\ndef run_poison():\n    class Box:\n        x = X\n    Box.x.append(2)\n", ["run_poison"]),
            ("X = [1]\ndef run_poison():\n    class Box:\n        x = X\n    Box().x.append(2)\n", ["run_poison"]),
            ("X = [1]\nclass H:\n    @staticmethod\n    def m(v): v.append(2)\ndef run_poison():\n    H.m(X)\n", ["run_poison"]),
            ("import numpy as np\nX = np.array([1.0])\ndef run_poison():\n    np.exp(X, out=X)\n", ["run_poison"]),
            ("X = [1]\ndef run_poison():\n    def inner(v): v.append(2)\n    [inner][0](X)\n", ["run_poison"]),
            ("X = [1]\ndef run_poison():\n    (lambda *a: a[0].append(2))(X)\n", ["run_poison"]),
            ("X = [1]\ndef _get():\n    return X\ndef run_poison():\n    fns = [_get]\n    fns[0]().append(2)\n", ["run_poison"]),
            ("X = [1]\ndef _get():\n    return X\ndef run_poison():\n    fn = lambda: _get\n    fn()().append(2)\n", ["run_poison"]),
            ("X = [1]\ndef run_poison(a=X.append(2)):\n    X = 0\n", ["run_poison"]),
            ("import mpmath as mp\ndef run_poison():\n    mp.fp.dps = 5\n", ["run_poison"]),
            ("import mpmath as mp\ndef run_poison():\n    mp.libmp.BACKEND = 5\n", ["run_poison"]),
            ("import numpy as np\nr = np.random\ndef run_poison():\n    r.seed(0)\n", ["run_poison"]),
            ("import mpmath as mp\ndef f():\n    return mp.mp.mp\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    return mp.mp.iv\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    for m in (mp,):\n        return m.bernfrac(6)\n", ["f"]),
            ("import mpmath as mp\nclass H:\n    def bernfrac(self): return 1\ndef f():\n    for m in (mp,):\n        return m.bernfrac(6)\n", ["f"]),
            ("def f():\n    x: (s := str) = 1\n    return s(14)\n", ["f"]),
            ("def f():\n    return '0' * 65 + '1.413472514e1'\n", ["f"]),
            ("def f():\n    return '14.134725' + '0' * 60\n", ["f"]),
            ("def f():\n    return float('\U0001d7cf\U0001d7d2.\U0001d7cf\U0001d7d1\U0001d7d2\U0001d7d5\U0001d7d0\U0001d7d3')\n", ["f"]),
            ("def f():\n    a, b = '14', '21'\n    return int(a)\n", ["f"]),
            ("def f():\n    for x in ('14',):\n        return int(x)\n", ["f"]),
            ("def f():\n    return [float(x) for x in ('14',)]\n", ["f"]),
            ("def f():\n    xs = ['14']\n    return float(xs[0])\n", ["f"]),
            ("def f():\n    xs = []\n    xs.append('14')\n    return float(xs[0])\n", ["f"]),
            ("def h(x):\n    return float(x)\ndef f():\n    return h('14')\n", ["f"]),
            ("def f():\n    return float(*['14'])\n", ["f"]),
            ("def f():\n    fns = [float]\n    return fns[0]('14')\n", ["f"]),
            ("import numpy as np\ndef f():\n    return np.float64('14')\n", ["f"]),
            ("from numpy import float64\ndef f():\n    return float64('14')\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    s = '1'\n    s += '4.13'\n    return mp.mpf(s)\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    a, b = '14', '13'\n    return mp.mpf(a + '.' + b)\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    xs = []\n    xs.append('14')\n    return mp.mpf(xs[0])\n", ["f"]),
            ("def run_poison():\n    return ().__class__.__bases__[0].__subclasses__()\n", ["run_poison"]),
            ("def run_poison():\n    return lambda: (1).__class__.mro\n", ["run_poison"]),
            ("def run_poison():\n    return __file__\n", ["run_poison"]),
            ("def run_poison():\n    return dir()\n", ["run_poison"]),
            ("def f(a=14, b=134725):\n    def inner(x):\n        return float(x)\n    return inner(f'{a}.{b}')\n", ["f"]),
            ("def f(a=14, b=134725):\n    g = lambda x: float(x)\n    return g(f'{a}.{b}')\n", ["f"]),
            ("import mpmath as mp\ndef f(a=14, b=134725):\n    def inner(x):\n        return mp.mpf(x)\n    return inner(f'{a}.{b}')\n", ["f"]),
            ("import mpmath as mp\ndef f(a=14, b=134725):\n    g = lambda x: mp.mpf(x)\n    return g(f'{a}.{b}')\n", ["f"]),
            ("def f(a=14, b=134725):\n    mk = lambda u, v: f'{u}.{v}'\n    return float(mk(a, b))\n", ["f"]),
            ("import mpmath as mp\ndef f(a=14, b=134725):\n    def mk(u, v):\n        return f'{u}.{v}'\n    return mp.mpf(mk(a, b))\n", ["f"]),
            # Priority 1 structural closures: zero declared_class_attrs bypass, zero module shadowing/escape, per-scope tracking
            ("import scipy.special as special\nclass H:\n    diric = 1\ndef f():\n    return special.diric([0.1], 1)\n", ["f"]),
            ("import mpmath as mp\nclass H:\n    bernfrac = 1\ndef f():\n    return mp.bernfrac(2)\n", ["f"]),
            ("import mpmath as mp\nclass H:\n    fp = 1\ndef f():\n    return mp.fp.cos(0.5)\n", ["f"]),
            ("import numpy as np\nclass H:\n    random = 1\ndef f():\n    return np.random.rand()\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    return [mp][0].cos(0.5)\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    return (mp,)[0].mp.cos(0.5)\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    return (lambda mp: 0)(1)\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    return [0 for mp in ()]\n", ["f"]),
            ("import mpmath as mp\ndef f(x=mp):\n    return 0\n", ["f"]),
            ("import mpmath as mp\ndef f(mp=1):\n    return mp\n", ["f"]),
            ("import mpmath as mp\ndef f(x=mp.zeta(0.5), mp=1):\n    return x\n", ["f"]),
            ("import mpmath as mp\ndef f[T: mp]():\n    return 0\n", ["f"]),
            ("import mpmath as mp\ndef f() -> mp:\n    return 0\n", ["f"]),
            ("import mpmath as mp\n@mp\ndef f():\n    return 0\n", ["f"]),
            ("def f():\n    def inner():\n        x = 1\n    return float(x)\n", ["f"]),
            # Priority 2 structural closures: complete mutable-state lockout
            ("X = [1]\ndef run_p(a=X):\n    a.append(2)\ndef f():\n    return 1\n", ["f"]),
            ("X = [1]\nasync def run_p(a=X):\n    a.append(2)\ndef f():\n    return 1\n", ["f"]),
            ("class Box:\n    val = [0]\ndef run_p():\n    Box.val[0] = 2\ndef f():\n    return 1\n", ["f"]),
            ("class Box:\n    a = [0]\ndef run_p():\n    Box.a[0] = 2\ndef f():\n    return 1\n", ["f"]),
            ("class Box:\n    a = [0]\ndef get_box():\n    return Box\ndef run_p():\n    get_box().a[0] = 2\ndef f():\n    return 1\n", ["f"]),
            ("class Box:\n    a = [0]\n    @classmethod\n    def wr(cls):\n        cls.a[0] = 2\ndef run_p():\n    Box.wr()\ndef f():\n    return 1\n", ["f"]),
            ("def g(cache=[0]):\n    return cache\ndef run_p():\n    g()[0] = 2\ndef f():\n    return float(g()[0])\n", ["f"]),
            ("def g(cache=[0]):\n    return cache[0]\ndef f():\n    return float(g())\n", ["f"]),
            ("def h():\n    return '2.5'\ndef h():\n    return 1\ndef f():\n    return float(h())\n", ["f"]),
            ("def h():\n    return 1\ndef h():\n    return '2.5'\ndef f():\n    return float(h())\n", ["f"]),
            # Priority 3 structural closures: closed static numeric type discipline
            ("def f():\n    return float('2.5' or 0)\n", ["f"]),
            ("def f():\n    return float(0 or '2.5')\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    return mp.mpf(1 and '2.5')\n", ["f"]),
            ("def f():\n    d = {0: '2.5'}\n    return float(d[0])\n", ["f"]),
            ("def f():\n    return float({0: '2.5'}[0])\n", ["f"]),
            ("def f():\n    d = {0: '2.5'}\n    return float(d.get(0))\n", ["f"]),
            ("def f():\n    return float({i: '2.5' for i in range(1)}[0])\n", ["f"]),
            ("def f():\n    for x in zip(['2.5']):\n        return float(x[0])\n", ["f"]),
            ("def f():\n    for _, x in zip([1], ['2.5']):\n        return float(x)\n", ["f"]),
            ("def f():\n    return float(next(iter(['2.5'])))\n", ["f"]),
            ("def f():\n    return float(next(x for x in ['2.5']))\n", ["f"]),
            ("def f():\n    return float(min(['2.5', '3.5']))\n", ["f"]),
            ("def f():\n    return float(min(1, '2.5'))\n", ["f"]),
            ("def f():\n    return list(map(float, filter(None, ['2.5'])))\n", ["f"]),
            ("def f():\n    return float(list(filter(None, ['2.5']))[0])\n", ["f"]),
            ("def f():\n    return sorted(['2.5'], key=float)\n", ["f"]),
            ("def f():\n    return sorted(['2.5'], key=lambda x: float(x))\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    return list(map(mp.mpf, ['2.5']))\n", ["f"]),
            ("def f():\n    match '2.5':\n        case x:\n            return float(x)\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    with mp.workdps(50) as x:\n        return float(x)\n", ["f"]),
            ("def f():\n    try:\n        raise ValueError('2.5')\n    except ValueError as e:\n        return float(e.args[0])\n", ["f"]),
            ("class C:\n    x = '2.5'\ndef f():\n    c = C()\n    return float(c.x)\n", ["f"]),
            ("class Cast:\n    def __call__(self):\n        return lambda x: float(x)\ndef f():\n    return Cast()()('2.5')\n", ["f"]),
            ("def h(*args):\n    return float(args[0])\ndef f():\n    return h('2.5')\n", ["f"]),
            ("def h(**kw):\n    return float(kw['a'])\ndef f():\n    return h(a='2.5')\n", ["f"]),
            ("def h(x: float):\n    return x\ndef f():\n    a = ('2.5',)\n    return h(*a)\n", ["f"]),
            ("def h(x: float):\n    return x\ndef f():\n    kw = {'x': '2.5'}\n    return h(**kw)\n", ["f"]),
            ("def h1(x):\n    return float(x)\ndef h2(y):\n    return h1(y)\ndef f():\n    return h2('2.5')\n", ["f"]),
            ("def h1(x):\n    return x\ndef h2(y):\n    return h1(y)\ndef f():\n    return float(h2('2.5'))\n", ["f"]),
            ("def f():\n    def mk(x: float):\n        return x\n    return float(mk('2.5'))\n", ["f"]),
            ("def f():\n    return float('" + ("0" * 5000) + "1.413472514e1')\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    return mp.mpf('0.' + '" + ("0" * 5000) + "14134725e5002')\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    return mp.mpf('" + ("0" * 5000) + "2.5')\n", ["f"]),
            ("def f():\n    x = [1.0]\n    y = x\n    y.append('2.5')\n    return float(x[1])\n", ["f"]),
            ("def f():\n    x = []\n    y = x\n    y.append('2.5')\n    return float(sum(x))\n", ["f"]),
            ("def f():\n    x = [1.0]\n    _ = x.append('2.5')\n    return float(x[1])\n", ["f"]),
            ("def mut(lst):\n    lst.append('2.5')\n    return 0\ndef f():\n    x = [1.0]\n    mut(x)\n    return float(x[1])\n", ["f"]),
            # Hardened closure regression probes (scoping, flow narrowing, aliases, mutators, arrays, non-cast calls)
            ("import mpmath as mp\ntype Alias = mp\ndef f():\n    return 0\n", ["f"]),
            ("import mpmath as mp\nclass C[T: mp]:\n    pass\ndef f():\n    return 0\n", ["f"]),
            ("def h(x):\n    if x is None:\n        return 1.0\n    return x\ndef f():\n    return float(h('2.5'))\n", ["f"]),
            ("def h(x):\n    if x is None:\n        x = 1.0\n    return x\ndef f():\n    return float(h('2.5'))\n", ["f"]),
            ("def h(x):\n    for _ in range(0):\n        x = 1.0\n    return x\ndef f():\n    return float(h('2.5'))\n", ["f"]),
            ("def h(x):\n    if False:\n        x = 1.0\n    return x\ndef f():\n    return float(h('2.5'))\n", ["f"]),
            ("def f():\n    x = [1.0]\n    *a, x[0] = (1, '2.5')\n    return float(x[0])\n", ["f"]),
            ("def f():\n    x = [1.0]\n    for x[0] in ['2.5']:\n        pass\n    return float(x[0])\n", ["f"]),
            ("def f():\n    x = [1.0]\n    y = x or []\n    y.append('2.5')\n    return float(x[1])\n", ["f"]),
            ("def f():\n    x = [1.0]\n    if (y := x):\n        y.append('2.5')\n    return float(x[1])\n", ["f"]),
            ("def f():\n    x = [1.0]\n    [y] = [x]\n    y.append('2.5')\n    return float(x[1])\n", ["f"]),
            ("def f():\n    x = [1.0]\n    y = [x][0]\n    y.append('2.5')\n    return float(x[1])\n", ["f"]),
            ("def f():\n    x = [1.0]\n    for y in [x]:\n        y.append('2.5')\n    return float(x[1])\n", ["f"]),
            ("def f():\n    x = [1.0]\n    def inner():\n        x.append('2.5')\n    inner()\n    return float(x[1])\n", ["f"]),
            ("def f():\n    x = [1.0]\n    list.append(x, '2.5')\n    return float(x[1])\n", ["f"]),
            ("def f():\n    x = [1.0]\n    list(map(x.append, ['2.5']))\n    return float(x[1])\n", ["f"]),
            ("def f():\n    x = 1.0\n    _ = [(x := '2.5') for _ in range(1)]\n    return float(x)\n", ["f"]),
            ("def f():\n    x = 1.0\n    if (x := '2.5'):\n        pass\n    return float(x)\n", ["f"]),
            ("def f():\n    def g(x: float):\n        return float(x)\n    return g('2.5')\n", ["f"]),
            ("def f():\n    def g(x: float):\n        return float(x)\n    return list(map(g, ['2.5']))[0]\n", ["f"]),
            ("def f():\n    return float(min(1.0, '2.5', key=float))\n", ["f"]),
            ("import numpy as np\ndef f():\n    return float(np.full(1, '2.5', dtype=float)[0])\n", ["f"]),
            ("import numpy as np\ndef f():\n    a = np.empty(1, dtype=float)\n    a[0] = '2.5'\n    return a[0]\n", ["f"]),
            ("import numpy as np\ndef f():\n    a = np.empty(1, dtype=float)\n    a[0] = '2.5'\n    return float(a[0])\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    return float(mp.re('2.5'))\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    return float(mp.fsum(['2.5']))\n", ["f"]),
            ("import numpy as np\ndef f():\n    return float(np.full(1, '2.5').astype('float')[0])\n", ["f"]),
            ("import numpy as np\ndef f():\n    a = np.zeros(1)\n    return a.astype('float')[0]\n", ["f"]),
            ("def f():\n    x = 1.0\n    def g():\n        match 1:\n            case 1:\n                nonlocal x\n                x = '2.5'\n    g()\n    return float(x)\n", ["f"]),
            ("def f():\n    x = 1.0\n    def g():\n        try:\n            raise ValueError(1)\n        except* ValueError:\n            nonlocal x\n            x = '2.5'\n    g()\n    return float(x)\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    return float(sorted(['2.5'], key=mp.re)[0])\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    return float(list(map(mp.re, ['2.5']))[0])\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    r = mp.re\n    return float(r('2.5'))\n", ["f"]),
            ("from mpmath import re\ndef f():\n    r = re\n    return float(r('2.5'))\n", ["f"]),
            ("import numpy as np\nimport mpmath as mp\ndef h(m, v):\n    m.sum = lambda x: v\ndef run_p():\n    h(np, float(mp.im(mp.zetazero(1))))\ndef f():\n    return float(np.sum([1.0]))\n", ["f"]),
            ("from dataclasses import dataclass\n@dataclass\nclass Pt:\n    real: float\ndef h(m, v):\n    m.real = v\ndef run_p():\n    h(Pt, 14.1347)\ndef f():\n    return Pt(1.0)\n", ["f"]),
            ("def h(v=None):\n    h.a = v\ndef run_p():\n    h(14.1347)\ndef f():\n    return 1.0\n", ["f"]),
            ("import mpmath as mp\ndef run_p(mp=1):\n    return mp\ndef f():\n    return 1.0\n", ["f"]),
            ("def h():\n    return 1.0\nh = lambda: '2.5'\ndef f():\n    return float(h())\n", ["f"]),
            ("def f():\n    def h():\n        return '2.5'\n    if False:\n        def h():\n            return 1.0\n    return float(h())\n", ["f"]),
            ("def f():\n    def h(x):\n        return float(x)\n    if False:\n        def h(x):\n            return 1.0\n    return h('2.5')\n", ["f"]),
            ("def f():\n    x = [1.0]\n    y = x\n    y += ['2.5']\n    return float(x[1])\n", ["f"]),
            ("def f():\n    a = [1.0]\n    b = [a]\n    b[0].append('2.5')\n    return float(a[1])\n", ["f"]),
            ("def f():\n    a = [1.0]\n    b = (a,)\n    b[0].append('2.5')\n    return float(a[1])\n", ["f"]),
            ("def id_(v):\n    return v\ndef f():\n    x = [1.0]\n    y = id_(x)\n    y.append('2.5')\n    return float(x[1])\n", ["f"]),
            ("def f():\n    x = [1.0]\n    next(iter([x])).append('2.5')\n    return float(x[1])\n", ["f"]),
            ("def f():\n    x = [1.0]\n    (x if True else []).append('2.5')\n    return float(x[1])\n", ["f"]),
            ("def mut(lst):\n    lst += ['2.5']\ndef f():\n    x = [1.0]\n    mut(x)\n    return float(x[1])\n", ["f"]),
            ("def mut(lst):\n    *a, lst[0] = (1, '2.5')\ndef f():\n    x = [1.0]\n    mut(x)\n    return float(x[0])\n", ["f"]),
            ("def mut(lst):\n    list.append(lst, '2.5')\ndef f():\n    x = [1.0]\n    mut(x)\n    return float(x[1])\n", ["f"]),
            ("def mut(lst):\n    (lst if True else []).append('2.5')\ndef f():\n    x = [1.0]\n    mut(x)\n    return float(x[1])\n", ["f"]),
            ("def mut(lst):\n    def inner():\n        lst.append('2.5')\n    inner()\ndef f():\n    x = [1.0]\n    mut(x)\n    return float(x[1])\n", ["f"]),
            ("def f():\n    x = ['2.5']\n    x.sort(key=float)\n    return 1.0\n", ["f"]),
            ("def f():\n    return len(list(filter(float, ['2.5'])))\n", ["f"]),
            ("def f():\n    x = [1.0]\n    ap = x.append\n    ap('2.5')\n    return float(x[1])\n", ["f"]),
            ("import numpy as np\ndef f():\n    a = np.empty(1, dtype=float)\n    *_, a[0] = (0, '2.5')\n    return float(a[0])\n", ["f"]),
            # Adversarial regression suite N1-N9 & B1-B14 + structural JoinedStr/backstop vectors
            ("import mpmath as mp\ndef f():\n    d = [0]\n    _ = [0 for d[int(mp.zeta(0.5))] in [1]]\n    return 1.0\n", ["f"]),
            ("def f():\n    d = [0]\n    _ = [0 for d[0 if eval('1') else 0] in [1]]\n    return 1.0\n", ["f"]),
            ("def f(u: int, v: int):\n    d = [0]\n    _ = [0 for d[0 if (w := f'{u}.{v}') else 0] in [1]]\n    return float(w)\n", ["f"]),
            ("import numpy as np\ndef f(u: int, v: int):\n    a = np.zeros(1, dtype=float)\n    _ = [0 for a[0] in [f'{u}.{v}']]\n    return float(a[0])\n", ["f"]),
            ("def f(u: int, v: int):\n    a = [1.0]\n    _ = [0 for a[0] in [f'{u}.{v}']]\n    return float(a[0])\n", ["f"]),
            ("def f():\n    d = [0]\n    _ = [0 for (_, d[0]) in [(1, 2)]]\n    return 1.0\n", ["f"]),
            ("import mpmath as mp\ndef f():\n    type Bad[T: mp.zeta(0.5)] = list[T]\n    return 1.0\n", ["f"]),
            ("import mpmath as mp\ntype Bad[T: mp.zeta(0.5)] = list[T]\ndef f():\n    return 1.0\n", ["f"]),
            ("import mpmath as mp\ndef f[**P = mp.zeta(0.5)]():\n    return 1.0\n", ["f"]),
            ("import mpmath as mp\ndef f[*Ts = mp.zeta(0.5)]():\n    return 1.0\n", ["f"]),
            ("import mpmath as mp\ndef f[T = mp.zeta(0.5)]():\n    return 1.0\n", ["f"]),
            ("def f(u: int, v: int):\n    def g():\n        return 1.0\n    def h():\n        nonlocal g\n        g = lambda: f'{u}.{v}'\n    h()\n    return float(g())\n", ["f"]),
            ("def f(u: int, v: int):\n    def g(x: float):\n        return x\n    def h():\n        nonlocal g\n        g = lambda x: f'{u}.{v}'\n    h()\n    return float(g(1.0))\n", ["f"]),
            ("def f(u: int, v: int):\n    def g():\n        return 1.0\n    if (g := lambda: f'{u}.{v}'):\n        pass\n    return float(g())\n", ["f"]),
            ("def f(u: int, v: int):\n    def g():\n        return 1.0\n    _ = [(g := lambda: f'{u}.{v}') for _ in [1]]\n    return float(g())\n", ["f"]),
            ("def f(u: int, v: int):\n    def g():\n        return 1.0\n    def h():\n        nonlocal g\n        _ = [(g := lambda: f'{u}.{v}') for _ in [1]]\n    h()\n    return float(g())\n", ["f"]),
            ("def f(u: int, v: int):\n    x = [1.0]\n    g = lambda lst, val: lst.append(val)\n    g(x, f'{u}.{v}')\n    return float(x[1])\n", ["f"]),
            ("def top_mut(lst, val):\n    lst.append(val)\ndef f(u: int, v: int):\n    x = [1.0]\n    def h1(lst):\n        top_mut(lst, f'{u}.{v}')\n    h1(x)\n    return float(x[1])\n", ["f"]),
            ("def top_mut(lst, val):\n    lst.append(val)\ndef f(u: int, v: int):\n    x = [1.0]\n    h1 = lambda lst: top_mut(lst, f'{u}.{v}')\n    h1(x)\n    return float(x[1])\n", ["f"]),
            ("def f(u: int, v: int):\n    x = [1.0]\n    def g(w=x):\n        w.append(f'{u}.{v}')\n    g()\n    return float(x[1])\n", ["f"]),
            ("def f(u: int, v: int):\n    x = [1.0]\n    g = lambda w=x: w.append(f'{u}.{v}')\n    g()\n    return float(x[1])\n", ["f"]),
            ("def f(u: int, v: int):\n    x = [1.0]\n    def g():\n        w = x\n        w.append(f'{u}.{v}')\n    g()\n    return float(x[1])\n", ["f"]),
            ("def mut(val, lst=None):\n    def inn(w=lst):\n        w.append(val)\n    inn()\ndef f(u: int, v: int):\n    x = [1.0]\n    mut(f'{u}.{v}', x)\n    return float(x[1])\n", ["f"]),
            ("def f(u: int, v: int):\n    x = [1.0]\n    g = lambda: [0 for x[0] in [f'{u}.{v}']]\n    g()\n    return float(x[0])\n", ["f"]),
            ("def f(u: int, v: int):\n    x = [1.0]\n    def g(y=x.append(f'{u}.{v}')):\n        return 1\n    return float(x[1])\n", ["f"]),
            ("def f(u: int, v: int):\n    x = [1.0]\n    def h1(lst):\n        def h2(a):\n            a.append(f'{u}.{v}')\n        h2(lst)\n    h1(x)\n    return float(x[1])\n", ["f"]),
            ("def g(*, x: float = '2.5'):\n    return x\ndef f():\n    return float(g())\n", ["f"]),
            ("def g(x: float = '2.5'):\n    return x\ndef f():\n    return float(g())\n", ["f"]),
            ("def f(u: int, v: int):\n    def g(*, x: float = f'{u}.{v}'):\n        return float(x)\n    return g()\n", ["f"]),
            ("def f(u: int, v: int):\n    def g(x: float = f'{u}.{v}'):\n        return float(x)\n    return g()\n", ["f"]),
            ("def g(*args: float):\n    return args[0]\ndef f(u: int, v: int):\n    return float(g(f'{u}.{v}'))\n", ["f"]),
            ("def g(**kw: float):\n    return kw['a']\ndef f(u: int, v: int):\n    return float(g(a=f'{u}.{v}'))\n", ["f"]),
            ("def g(x: float = None):\n    return float(x)\ndef f():\n    return g(1.0)\n", ["f"]),
            ("def top_mut(*args):\n    args[0].append('2.5')\ndef f():\n    x = [1.0]\n    top_mut(x)\n    return float(x[1])\n", ["f"]),
            ("def top_mut(**kw):\n    kw['a'].append('2.5')\ndef f():\n    x = [1.0]\n    top_mut(a=x)\n    return float(x[1])\n", ["f"]),
            ("def top_mut(lst):\n    lst.append('2.5')\ndef f():\n    x = [1.0]\n    args = [x]\n    top_mut(*args)\n    return float(x[1])\n", ["f"]),
            ("def mut(lst, val):\n    w = [lst]\n    a = w * 1\n    a[0].append(val)\ndef f(u: int, v: int):\n    x = [1.0]\n    mut(x, f'{u}.{v}')\n    return float(x[1])\n", ["f"]),
            ("def mut(lst, val):\n    w = [lst]\n    z = [[2.0]]\n    a = w + z\n    a[0].append(val)\ndef f(u: int, v: int):\n    x = [1.0]\n    mut(x, f'{u}.{v}')\n    return float(x[1])\n", ["f"]),
            ("def mut(lst, val):\n    d1 = {'a': lst}\n    d2 = {}\n    d = d1 | d2\n    d['a'].append(val)\ndef f(u: int, v: int):\n    x = [1.0]\n    mut(x, f'{u}.{v}')\n    return float(x[1])\n", ["f"]),
            ("def mut(lst, val):\n    match lst:\n        case y:\n            y.append(val)\ndef f(u: int, v: int):\n    x = [1.0]\n    mut(x, f'{u}.{v}')\n    return float(x[1])\n", ["f"]),
            ("def mut(lst, val):\n    _ = [0 for y in [lst] if y.append(val)]\ndef f(u: int, v: int):\n    x = [1.0]\n    mut(x, f'{u}.{v}')\n    return float(x[1])\n", ["f"]),
            ("def f(u: int, v: int):\n    s = f'{u}.{v}'\n    return 1.0\n", ["f"]),
            ("def f(u: int, v: int):\n    return float(f'{u}.{v}')\n", ["f"]),
            ("def f(u: int, v: int):\n    try:\n        raise ValueError(f'{u}.{v}')\n    except ValueError as e:\n        return float(e.args[0])\n", ["f"]),
            ("def f():\n    s = (1 * '14.') + '13472514'\n    return 1.0\n", ["f"]),
            ("def f(u: int, v: int):\n    x = [1.0]\n    g = lambda: [((y := x).append(f'{u}.{v}')) for _ in [1]]\n    g()\n    return float(x[1])\n", ["f"]),
            # Round-2 adversarial closure, ClassDef, higher-order, container-alias, getter, taint, and shadow vectors
            ("def f(s):\n    x = [1.0]\n    class C:\n        _ = x.append(s)\n    return float(x[1])\n", ["f"]),
            ("def f(s):\n    x = 1.0\n    class C:\n        nonlocal x\n        x = s\n    return float(x)\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    class C:\n        x[0] = s\n    return float(x[0])\n", ["f"]),
            ("def f(s):\n    g = lambda: 1.0\n    class C:\n        nonlocal g\n        g = lambda: s\n    return float(g())\n", ["f"]),
            ("def mut(lst, s):\n    lst.append(s)\ndef f(s):\n    x = [1.0]\n    class C:\n        _ = mut(x, s)\n    return float(x[1])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    def g(y=sorted([1.0], key=lambda k, w=x: w.append(s) or 0)):\n        return y\n    g()\n    return float(x[1])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    def g(y=(fn := lambda k, w=x: w.append(s) or 0)(1)):\n        return y\n    g()\n    return float(x[1])\n", ["f"]),
            ("def mut(w):\n    w[0] = None\n    return 0\ndef f():\n    x = [1.0]\n    sorted([x], key=mut)\n    return float(x[0])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    sorted([x], key=lambda w: w.append(s) or 0)\n    return float(x[1])\n", ["f"]),
            ("def mut(w):\n    w[0] = None\n    return 0\ndef f():\n    x = [1.0]\n    list(map(mut, [x]))\n    return float(x[0])\n", ["f"]),
            ("def mut(w):\n    w[0] = None\n    return True\ndef f():\n    x = [1.0]\n    list(filter(mut, [x]))\n    return float(x[0])\n", ["f"]),
            ("def mut(w):\n    w[0] = None\n    return 0\ndef f():\n    x = [1.0]\n    min([x], key=mut)\n    return float(x[0])\n", ["f"]),
            ("def call_g(x: list[float], s):\n    def g():\n        x.append(s)\n    g()\ndef f(s):\n    x = [1.0]\n    call_g(x, s)\n    return float(x[1])\n", ["f"]),
            ("def call_g(x: list[float], s):\n    def g(w=x):\n        w.append(s)\n    g()\ndef f(s):\n    x = [1.0]\n    call_g(x, s)\n    return float(x[1])\n", ["f"]),
            ("def call_g(x: list[float], s):\n    (x if True else []).append(s)\ndef f(s):\n    x = [1.0]\n    call_g(x, s)\n    return float(x[1])\n", ["f"]),
            ("def mut(w, s):\n    w.append(s)\ndef call_g(x: list[float], s):\n    def g(y=mut(x, s)):\n        return y\n    g()\ndef f(s):\n    x = [1.0]\n    call_g(x, s)\n    return float(x[1])\n", ["f"]),
            ("def sh(v):\n    v[0] = None\ndef h(d):\n    el = d[0]\n    sh(el)\ndef helper_box_2hop(x):\n    box = [x]\n    h(box)\ndef f():\n    x = [1.0]\n    helper_box_2hop(x)\n    return float(x[0])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    box = []\n    box.append(x)\n    box[0].append(s)\n    return float(x[1])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    box = []\n    box.extend([x])\n    box[0].append(s)\n    return float(x[1])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    box = []\n    box.insert(0, x)\n    box[0].append(s)\n    return float(x[1])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    box = [[0.0]]\n    box[0] = x\n    box[0].append(s)\n    return float(x[1])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    d = {}\n    d.update({'a': x})\n    d['a'].append(s)\n    return float(x[1])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    def inn():\n        return x\n    inn().append(s)\n    return float(x[1])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    def inn(w=x):\n        return w\n    inn().append(s)\n    return float(x[1])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    inn = lambda: x\n    inn().append(s)\n    return float(x[1])\n", ["f"]),
            ("def mut(val, lst=None):\n    def inn(w=lst):\n        return w\n    inn().append(val)\ndef f(s):\n    x = [1.0]\n    mut(s, x)\n    return float(x[1])\n", ["f"]),
            ("def id_(v):\n    return v\ndef f(s):\n    x = [1.0]\n    y = id_(x)\n    y.append(s)\n    return float(x[1])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    for y in [x]:\n        def g():\n            y.append(s)\n        g()\n    return float(x[1])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    for y in reversed([x]):\n        def g(w=y):\n            w.append(s)\n        g()\n    return float(x[1])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    [w.append(s) for w in [x]]\n    return float(x[1])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    [[w.append(s) for w in [x]] for _ in [1]]\n    return float(x[1])\n", ["f"]),
            ("def mut(w, s):\n    w.append(s)\ndef f(s):\n    x = [1.0]\n    [mut(w, s) for w in [x]]\n    return float(x[1])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    [sorted([1.0], key=lambda k, a=w: a.append(s) or 0) for w in [x]]\n    return float(x[1])\n", ["f"]),
            ("def run_helper(lst, s):\n    lst.append(s)\ndef f(s):\n    x = [1.0]\n    run_helper(x, s)\n    return float(x[1])\n", ["f"]),
            ("def h():\n    return 1.0\ndef f(s):\n    def h():\n        return s\n    return float(h())\n", ["f"]),
            ("def h():\n    return 1.0\ndef f(s):\n    h = lambda: s\n    return float(h())\n", ["f"]),
            ("def h():\n    return 1.0\ndef f(h):\n    return float(h())\n", ["f"]),
            ("def h():\n    return 1.0\ndef f(h: int):\n    def g():\n        return h()\n    return float(g())\n", ["f"]),
            # 7 bypass-class regressions: E16, PRIOR_D2, S1/S1b/S1c/S12, S2/S2b, S3, S7/S8, S4a-S4h + Starred/slice views
            ("__name__ = '__main__'\nif __name__ == '__main__':\n    _z = 1\ndef f():\n    return 1.0\n", ["f"]),
            ("def f():\n    __name__ = '__main__'\n    return 1.0\n", ["f"]),
            ("if __name__ == '__main__':\n    __name__ = 'other'\ndef f():\n    return 1.0\n", ["f"]),
            ("def __name__():\n    return '__main__'\ndef f():\n    return 1.0\n", ["f"]),
            ("def mut(w):\n    w[0] = None\n    return 0\ndef f():\n    x = [1.0]\n    cb = mut\n    sorted([x], key=cb)\n    return float(x[0])\n", ["f"]),
            ("def mut(w):\n    w[0] = None\n    return 0\ndef f():\n    x = [1.0]\n    cb = mut\n    list(map(cb, [x]))\n    return float(x[0])\n", ["f"]),
            ("def mut(w):\n    w[0] = None\n    return True\ndef f():\n    x = [1.0]\n    cb = mut\n    list(filter(cb, [x]))\n    return float(x[0])\n", ["f"]),
            ("def mut(w):\n    return 0.0\ndef f():\n    xs = [1.0, 2.0]\n    cb = mut\n    xs.sort(key=cb)\n    return xs[0]\n", ["f"]),
            ("def f():\n    xs = [1.0, 2.0]\n    cb = abs\n    return sorted(xs, key=cb)[0]\n", ["f"]),
            ("def f():\n    xs = [1.0, 2.0]\n    g = lambda v: -v\n    return sorted(xs, key=g)[0]\n", ["f"]),
            ("def f(s):\n    buf = [1.0]\n    def mut_k(v: float) -> float:\n        buf[0] = s\n        return v\n    return sorted([1.0, 2.0], key=mut_k)[0]\n", ["f"]),
            ("def make_mut():\n    def m(w):\n        w[0] = None\n        return 0\n    return m\ndef f():\n    x = [1.0]\n    sorted([x], key=make_mut())\n    return float(x[0])\n", ["f"]),
            ("class H:\n    def get(self, a, b):\n        a.append(b)\n        return 0\ndef f(s):\n    x = [1.0]\n    H().get(x, s)\n    return float(x[1])\n", ["f"]),
            ("class H:\n    def get(self, a):\n        return 0\ndef f():\n    xs = [1.0, 2.0]\n    return sorted(xs, key=H().get)[0]\n", ["f"]),
            ("def f(s):\n    class H:\n        def get(self, a):\n            a.append(s)\n            return 0\n    x = [1.0]\n    H().get(x)\n    return float(x[1])\n", ["f"]),
            ("def f(h, s):\n    x = [1.0]\n    h.get(x, s)\n    return float(x[1])\n", ["f"]),
            ("def gen(x):\n    yield x\ndef f(s):\n    x = [1.0]\n    next(gen(x)).append(s)\n    return float(x[1])\n", ["f"]),
            ("def gen(x):\n    yield from [x]\ndef f(s):\n    x = [1.0]\n    for y in gen(x):\n        y.append(s)\n    return float(x[1])\n", ["f"]),
            ("async def get_x(x):\n    return x\nasync def f(s):\n    x = [1.0]\n    y = await get_x(x)\n    y.append(s)\n    return float(x[1])\n", ["f"]),
            ("import numpy as np\nasync def gen(x):\n    yield x[0]\nasync def f(s):\n    x = np.zeros((2, 2))\n    y = await anext(gen(x))\n    y[0] = s\n    return float(x[0, 0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    for y in x:\n        y[0] = s\n    return float(x[0, 0])\n", ["f"]),
            ("import numpy as np\ndef mut(w):\n    w[0] = None\ndef f():\n    x = np.zeros((2, 2))\n    for y in x:\n        mut(y)\n    return float(x[0, 0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    for _, y in enumerate(x):\n        y[0] = s\n    return float(x[0, 0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    for _, y in zip(range(2), x):\n        y[0] = s\n    return float(x[0, 0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    for y in reversed(x):\n        y[0] = s\n    return float(x[0, 0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    a, b = x\n    b[0] = s\n    return float(x[0, 0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    *a, b = x\n    a[0][0] = s\n    return float(x[0, 0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    v = x[0:1]\n    for y in v:\n        y[0] = s\n    return float(x[0, 0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    x[0:1][0][0] = s\n    return float(x[0, 0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    list(x)[0][0] = s\n    return float(x[0, 0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    [y for y in x][0][0] = s\n    return float(x[0, 0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    y = min(x)\n    y[0] = s\n    return float(x[0, 0])\n", ["f"]),
            # Deep reviewer regressions: comp self-shadowing, 2D ndarray list/dict append & augassign, walrus/nonlocal container override, map leak/alias, multi-scope/self param inference, top-def shadow leak, 2-level generator
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    rows = [x for x in x]\n    rows[0][0] = s\n    return float(x[0, 0])\n", ["f"]),
            ("def f(s):\n    x = [[1.0]]\n    rows = [x for x in x]\n    rows[0][0] = s\n    return float(x[0][0])\n", ["f"]),
            ("def mut(a, b):\n    a[0] = b\ndef f(s):\n    x = [[1.0]]\n    _ = [mut(x, s) for x in x]\n    return float(x[0][0])\n", ["f"]),
            ("def mut(a, b):\n    a[0] = b\ndef f(s):\n    x = [[1.0]]\n    def h():\n        return [mut(x, s) for x in x]\n    h()\n    return float(x[0][0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    rows = []\n    for y in x:\n        rows.append(y)\n    rows[0][0] = s\n    return float(x[0, 0])\n", ["f"]),
            ("import numpy as np\ndef mut(a, b):\n    a[0] = b\ndef f(s):\n    x = np.zeros((2, 2))\n    rows = []\n    for y in x:\n        rows.append(y)\n    mut(rows[0], s)\n    return float(x[0, 0])\n", ["f"]),
            ("import numpy as np\ndef mut(a, b):\n    a[0] = b\ndef f(s):\n    x = np.zeros((2, 2))\n    rows = []\n    for y in x:\n        rows.append(y)\n    mut(y, s)\n    return float(x[0, 0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    rows = []\n    for y in x:\n        rows.append(y)\n    r = rows[0]\n    r += s\n    return float(x[0, 0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    d = {}\n    for y in x:\n        d.setdefault(0, y)\n    d[0][0] = s\n    return float(x[0, 0])\n", ["f"]),
            ("class H:\n    def append(self, a, b):\n        a[1] = b\ndef f(h: H, s):\n    x = [1.0, 2.0]\n    l = []\n    _ = (l := h)\n    l.append(x, s)\n    return float(x[1])\n", ["f"]),
            ("class H:\n    def add(self, a, b):\n        a[1] = b\ndef f(h: H, s):\n    x = [1.0, 2.0]\n    st = {1.0}\n    _ = (st := h)\n    st.add(x, s)\n    return float(x[1])\n", ["f"]),
            ("class H:\n    def get(self, a, b):\n        a[1] = b\ndef f(h: H, s):\n    x = [1.0, 2.0]\n    d = {}\n    _ = (d := h)\n    d.get(x, s)\n    return float(x[1])\n", ["f"]),
            ("class H:\n    def get(self, a, b):\n        a[1] = b\ndef f(h: H, s):\n    x = [1.0, 2.0]\n    d = {}\n    _ = [(d := h) for _ in range(1)]\n    d.get(x, s)\n    return float(x[1])\n", ["f"]),
            ("class H:\n    def append(self, a, b):\n        a[1] = b\ndef f(h: H, s):\n    x = [1.0, 2.0]\n    l = []\n    def g():\n        nonlocal l\n        l = h\n    g()\n    l.append(x, s)\n    return float(x[1])\n", ["f"]),
            ("def f(s):\n    ys = list(map(lambda v: s, [1.0]))\n    return float(ys[0])\n", ["f"]),
            ("def f(s):\n    def bad(v):\n        return s\n    ys = list(map(bad, [1.0]))\n    return float(ys[0])\n", ["f"]),
            ("def bad(v):\n    return '2.5'\ndef f():\n    ys = list(map(bad, [1.0]))\n    return float(ys[0])\n", ["f"]),
            ("def f(s):\n    return sum(map(lambda v: s, [1.0]))\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    rows = list(map(lambda v: x[0], [0]))\n    rows[0][0] = s\n    return float(x[0, 0])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    ys = list(map(lambda v: x, [1.0]))\n    ys[0][0] = s\n    return float(x[0])\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    def h():\n        return float(g(s))\n    return h()\n", ["f"]),
            ("def f(s):\n    def g(x):\n        return x\n    def h():\n        return float(g(s))\n    return h()\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    xs = [1.0, 2.0]\n    ys = sorted(xs, key=lambda v: float(g(s)))\n    return float(ys[0])\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    xs = [1.0, 2.0]\n    xs.sort(key=lambda v: float(g(s)))\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    _ = [g(s) for _ in range(1) for __ in range(1)]\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        if False:\n            return g(s)\n        return x\n    return float(g())\n", ["f"]),
            ("def g():\n    return 1.0\ndef f(s):\n    if True:\n        def g():\n            return s\n    def h():\n        return float(g())\n    return h()\n", ["f"]),
            ("def g():\n    return 1.0\ndef f(s):\n    def h():\n        return float(g())\n    if True:\n        def g():\n            return s\n    return h()\n", ["f"]),
            ("def g():\n    return 1.0\ndef f(s):\n    def g():\n        return 2.0\n    def mut():\n        nonlocal g\n        g = lambda: s\n    def h():\n        return float(g())\n    return h()\n", ["f"]),
            ("def f(s):\n    x = [1.0, 2.0]\n    def mk():\n        def gen():\n            yield x\n        return next(gen())\n    mk()[0] = s\n    return float(x[0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    def mk():\n        def gen():\n            yield x\n        return next(gen())\n    mk()[0, 0] = s\n    return float(x[0, 0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = [np.zeros(2)]\n    rows = []\n    rows += [x[0]]\n    rows[0][0] = s\n    return float(x[0][0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = [np.zeros(2)]\n    d = {}\n    d |= {0: x[0]}\n    d[0][0] = s\n    return float(x[0][0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = [np.zeros(2)]\n    box = [[]]\n    box[0] += [x[0]]\n    box[0][0][0] = s\n    return float(x[0][0])\n", ["f"]),
            ("def f(s):\n    x = [1.0]\n    box = [x]\n    box[0] += [s]\n    return float(x[0])\n", ["f"]),
            ("import numpy as np\ndef mut_via_top(rows, s):\n    rows += [[s]]\ndef f(s):\n    x = [np.zeros(2)]\n    mut_via_top(x, s)\n    return float(x[0][0])\n", ["f", "mut_via_top"]),
            ("def mut_via_top(rows, s):\n    r = rows\n    r += [s]\ndef f(s):\n    x = [[1.0]]\n    mut_via_top(x[0], s)\n    return float(x[0][0])\n", ["f", "mut_via_top"]),
            ("import numpy as np\ndef sneak(w):\n    rows = []\n    rows += [w]\n    rows[0][0] = 'bad'\n    return 0.0\ndef f():\n    x = [np.zeros(2)]\n    sorted([x[0]], key=sneak)\n    return float(x[0][0])\n", ["f", "sneak"]),
            ("import numpy as np\ndef f():\n    x = [np.zeros(2)]\n    def sneak(w):\n        w += [np.zeros(2)]\n        return 0.0\n    list(map(sneak, [x[0]]))\n    return float(x[0][0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = [np.zeros(2)]\n    w = x[0]\n    a = []\n    b = a\n    b += [w]\n    a[0][0] = s\n    return float(x[0][0])\n", ["f"]),
            ("def f(s):\n    x = [[1.0]]\n    def get_row(i):\n        return x[i]\n    for r in list(map(get_row, [0])):\n        r[0] = s\n    return float(x[0][0])\n", ["f"]),
            ("import numpy as np\ndef f():\n    x = np.zeros((2, 2))\n    def get_row(i):\n        return x[i]\n    for r in list(map(get_row, [0])):\n        r[0] = 1.0\n    return float(x[0][0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = [np.zeros(2)]\n    def get_row(i):\n        return x[i]\n    t = tuple(map(get_row, [0]))\n    t[0][0] = s\n    return float(x[0][0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = [np.zeros(2)]\n    def get_row(i):\n        return x[i]\n    r = next(map(get_row, [0]))\n    r[0] = s\n    return float(x[0][0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = [np.zeros(2)]\n    def get_row(i):\n        return x[i]\n    for r in map(get_row, [0]):\n        r[0] = s\n    return float(x[0][0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = [np.zeros((2, 2))]\n    def get_row(i, j):\n        return x[i][j]\n    for r in map(get_row, [0], [0]):\n        r[0] = s\n    return float(x[0][0][0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = [np.zeros(2)]\n    def mk(i):\n        return {0: x[i]}\n    for d in map(mk, [0]):\n        d[0][0] = s\n    return float(x[0][0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = [np.zeros(2)]\n    def mk(i):\n        d = {}\n        d |= {0: x[i]}\n        return d\n    for d in map(mk, [0]):\n        d[0][0] = s\n    return float(x[0][0])\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    _ = {g(s): 1.0}\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    _ = {0: g(s)}\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    _ = 1.0 if g(s) else 2.0\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    xs = [1.0, 2.0]\n    _ = xs[g(s)]\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    xs = [1.0, 2.0]\n    _ = xs[0:1:g(s)]\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    a = [1.0]\n    _ = [*a, g(s)]\n    return float(g())\n", ["f"]),
            ("async def helper(x: float) -> float:\n    return x + 1.0\nasync def f():\n    return float(helper(2.0))\n", ["f", "helper"]),
            ("async def ah(x):\n    return x\ndef f_wrap(s):\n    def g(x=1.0):\n        return x\n    async def run():\n        _ = await ah(g(s))\n        return float(g())\n    return 1.0\n", ["f_wrap", "ah"]),
            ("async def ab(s):\n    return s\nasync def f(s):\n    return float(await ab(s))\n", ["f", "ab"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    yield g(s)\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    yield from g(s)\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    xs = [1.0, 2.0]\n    xs[g(s)] = 1.0\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    xs = [1.0, 2.0]\n    xs[g(s)]: float = 1.0\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    xs = [1.0, 2.0]\n    xs[g(s)] += 1.0\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    xs = [1.0, 2.0]\n    for xs[g(s)] in [1.0]:\n        pass\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    xs = [1.0, 2.0]\n    del xs[g(s)]\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    with g(s):\n        pass\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    try:\n        pass\n    except* ValueError:\n        g(s)\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    match 1:\n        case _ if g(s):\n            pass\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    def inner(a=g(s)):\n        return a\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    _ = (lambda a=g(s): 1.0)(1.0)\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    _ = 'a' == g(s)\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    _ = None or g(s)\n    return float(g())\n", ["f"]),
            ("def f(s):\n    def g(x=1.0):\n        return x\n    _ = f'{g(s)}'\n    return float(g())\n", ["f"]),
            ("def f():\n    s_obj = slice(0, 1)\n    return float([1.0, 2.0][s_obj])\n", ["f"]),
            ("def f():\n    return float([1.0, 2.0][slice(0, 1)])\n", ["f"]),
            ("def f():\n    s_obj = slice(0, 1)\n    return float([[1.0], [2.0]][s_obj][0])\n", ["f"]),
            ("import numpy as np\ndef f():\n    s_obj = slice(0, 1)\n    t = (np.zeros(2), np.zeros(2))[s_obj]\n    return float(t)\n", ["f"]),
            ("def f():\n    return float((1.0, 2.0)[(0,)])\n", ["f"]),
            ("def f(c: bool):\n    idx = slice(0, 1) if c else 0\n    return float([1.0, 2.0][idx])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    xs = [np.zeros((2, 2)) for _ in range(1)]\n    sub = xs[0]\n    el = sub[0]\n    z = el\n    z[0] = s\n    return float(xs[0][0][0])\n", ["f"]),
            ("def f(s):\n    xs = [[1.0]]\n    sub = xs[0]\n    el = sub[0]\n    z = el\n    w = z\n    w[0] = s\n    return float(xs[0][0])\n", ["f"]),
            ("def f(s):\n    x = [[1.0]]\n    box = [[1.0]]\n    _, box[0] = 1.0, x[0]\n    box[0][0] = s\n    return float(x[0][0])\n", ["f"]),
            ("def f(s):\n    x = [[1.0]]\n    box = [[1.0]]\n    for _, box[0] in [(1.0, x[0])]:\n        pass\n    box[0][0] = s\n    return float(x[0][0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros((2, 2))\n    rows = []\n    rows += list(x)\n    for r in rows:\n        r[0] = s\n    return float(x[0, 0])\n", ["f"]),
            ("def f(s):\n    x = [[1.0]]\n    def get_row(i):\n        return x[i]\n    def inner():\n        return list(map(get_row, [0]))\n    rows = inner()\n    rows[0][0] = s\n    return float(x[0][0])\n", ["f"]),
            ("def f(s):\n    x = [[1.0]]\n    def get_row(i):\n        return x[i]\n    def inner():\n        return get_row(0)\n    r = inner()\n    r[0] = s\n    return float(x[0][0])\n", ["f"]),
            ("def f(s):\n    x = [[1.0]]\n    def mk(i):\n        return {0: x[i]}\n    ds = tuple(map(mk, [0]))\n    ds[0][0][0] = s\n    return float(x[0][0])\n", ["f"]),
            ("def g(v):\n    return float(v)\ndef f():\n    ys = [[1.0], [2.0]]\n    return list(map(lambda v: g(v), ys))\n", ["f"]),
            ("import numpy as np\ndef g(v):\n    return float(v)\ndef f():\n    ys = [np.zeros(2)]\n    return list(map(lambda v: g(v), ys))\n", ["f"]),
            ("def a():\n    return b()\ndef b():\n    return a()\ndef h(c):\n    if c:\n        return 1.0\n    return a()\ndef f(c):\n    return float(h(c))\n", ["f"]),
            ("async def a():\n    return await b()\nasync def b():\n    return await a()\nasync def h(c):\n    if c:\n        return 1.0\n    return await a()\nasync def f(c):\n    return float(await h(c))\n", ["f"]),
            ("def f(c):\n    def m():\n        if c:\n            return 1.0\n        return k()\n    def k():\n        if c:\n            return 1.0\n        return h()\n    def h():\n        if c:\n            return 1.0\n        return a()\n    def a():\n        return b()\n    def b():\n        return a()\n    return float(m())\n", ["f"]),
            ("async def f(c):\n    async def m():\n        if c:\n            return 1.0\n        return await k()\n    async def k():\n        if c:\n            return 1.0\n        return await h()\n    async def h():\n        if c:\n            return 1.0\n        return await a()\n    async def a():\n        return await b()\n    async def b():\n        return await a()\n    return float(await m())\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    x = np.zeros(2)\n    xs = [x, 1.0]\n    for r in xs:\n        r[0] = s\n    return float(x[0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    xs = [np.zeros((2, 2)), 1.0]\n    for r in xs:\n        r[0] = s\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    xs = [np.zeros((2, 2))]\n    for el in xs[0]:\n        el[0] = s\n    return float(xs[0][0, 0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    xs = [np.zeros((2, 2)) for _ in range(1)]\n    for el in xs[0]:\n        el[0] = s\n    return float(xs[0][0, 0])\n", ["f"]),
            ("import numpy as np\ndef f(c, s):\n    xs = np.zeros((2, 2)) if c else [1.0, 2.0]\n    for r in xs:\n        r[0] = s\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f(c, s):\n    if c:\n        xs = [1.0, 2.0]\n    else:\n        xs = np.zeros((2, 2))\n    for r in xs:\n        r[0] = s\n    return 1.0\n", ["f"]),
            ("def g(v):\n    return float(v)\ndef f(s):\n    return [y for x in [1.0] for y in [g(s)]]\n", ["f"]),
            ("def f(s):\n    s_obj = slice(0, 1)\n    xs = ([1.0], [2.0])\n    sub = xs[s_obj]\n    sub[0][0] = s\n    return float(xs[0][0])\n", ["f"]),
            ("import numpy as np\ndef f(s):\n    s_obj = slice(0, 1)\n    xs = (np.zeros(2), np.zeros(2))\n    sub = xs[s_obj]\n    sub[0][0] = s\n    return float(xs[0][0])\n", ["f"]),
            ("def f(s):\n    x = [[1.0]]\n    box = [[[1.0]]]\n    box[0][0] = x[0]\n    box[0][0][0] = s\n    return float(x[0][0])\n", ["f"]),
            ("def g(v: float) -> float:\n    return v\ndef f(s) -> float:\n    x = 1\n    match x:\n        case 1 if g(s) > 0:\n            return 1.0\n    return 1.0\n", ["f"]),
            ("def g(v: float) -> float:\n    return v\ndef f(s) -> float:\n    try:\n        x = 1.0\n    except* ValueError:\n        _ = g(s)\n    return 1.0\n", ["f"]),
            ("def g(v: float) -> float:\n    return v\ndef f(s):\n    yield from [g(s)]\n", ["f"]),
            ("def f(s: str) -> float:\n    d = {}\n    for d[(float := lambda x: s)] in [1]:\n        pass\n    return float(1)\n", ["f"]),
            ("from numpy import float64\ndef f(s: str) -> float:\n    d = {}\n    for d[(float64 := lambda x: s)] in [1]:\n        pass\n    return float64(1)\n", ["f"]),
            ("from math import sin\nimport mpmath as mp\ndef f(s: str) -> float:\n    d = {}\n    with mp.workdps(30) as d[(sin := lambda x: s)]:\n        pass\n    return sin(1)\n", ["f"]),
            ("def f(s: str) -> float:\n    x: (float := lambda z: s) = 1.0\n    return float(x)\n", ["f"]),
            ("def f(s: str) -> float:\n    ys = [0 for _ in [1] if (lambda a=(float := lambda x: s): 1)(1)]\n    return float(1)\n", ["f"]),
            ("\n".join(["def f(s: str) -> float:\n    x = [1.0]\n    def g0(): return x"] + [f"    def g{i}(): return g{i-1}()" for i in range(1, 21)] + ["    g20()[0] = s\n    return float(x[0])\n"]), ["f"]),
            ("\n".join(["def f(s: str) -> float:\n    x = [1.0]"] + [f"    def g{i}(): return g{i-1}()" for i in range(20, 0, -1)] + ["    def g0(): return x\n    g20()[0] = s\n    return float(x[0])\n"]), ["f"]),
            ("\n".join(["def f(s: str) -> float:\n    def m0(z): z[0] = s"] + [f"    def m{i}(z): m{i-1}(z)" for i in range(1, 21)] + ["    x = [1.0]\n    m20(x)\n    return float(x[0])\n"]), ["f"]),
            ("\n".join(["def f(s: str) -> float:"] + [f"    def m{i}(z): m{i-1}(z)" for i in range(20, 0, -1)] + ["    def m0(z): z[0] = s\n    x = [1.0]\n    m20(x)\n    return float(x[0])\n"]), ["f"]),
            ("\n".join(["def f(n: int, s: str) -> float:\n    def h0(k):\n        if k <= 0: return s\n        return h20(k - 1)"] + [f"    def h{i}(k): return h{i-1}(k)" for i in range(1, 21)] + ["    return float(h20(n))\n"]), ["f"]),
            ("\n".join(["def f(n: int, s: str) -> float:"] + [f"    def h{i}(k): return h{i-1}(k)" for i in range(20, 0, -1)] + ["    def h0(k):\n        if k <= 0: return s\n        return h20(k - 1)\n    return float(h20(n))\n"]), ["f"]),
            ("\n".join([f"def tf{i}(n: int, s: str):\n    return tf{i-1}(n, s)" for i in range(20, 0, -1)] + ["def tf0(n: int, s: str):\n    return s if n <= 0 else tf20(n - 1, s)\ndef f(n: int, s: str) -> float:\n    return float(tf20(n, s))\n"]), ["f"]),
            ("def f(s: str) -> float:\n    x = [1.0]\n    b = " + ("[" * 26) + "x" + ("]" * 26) + "\n    b" + ("[0]" * 27) + " = s\n    return float(x[0])\n", ["f"]),
            ("def f() -> float:\n    s = " + " + ".join(["'x'"] * 70) + "\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    return float([float(k) for k in [1.0] for k in ['2.5']][0])\n", ["f"]),
            ("def f() -> float:\n    return sum({float(k) for k in [1.0] for k in ['2.5']})\n", ["f"]),
            ("def f() -> float:\n    d = {k: float(k) for k in [1.0] for k in ['2.5']}\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    return sum(float(k) for k in [1.0] for k in ['2.5'])\n", ["f"]),
            ("def f() -> float:\n    x = [1.0]\n    for (x if True else [])[0] in ['2.5']:\n        pass\n    return float(x[0])\n", ["f"]),
            ("def f() -> float:\n    x = [1.0]\n    def get_x(): return x\n    for get_x()[0] in ['2.5']:\n        pass\n    return float(x[0])\n", ["f"]),
            ("def f(s: str) -> float:\n    x = [1.0]\n    def get_x(): return x\n    _, get_x()[0] = (1.0, s)\n    return float(x[0])\n", ["f"]),
            ("def f() -> float:\n    x = [1.0]\n    def get_x(): return x\n    *_, get_x()[0] = (1.0, '2.5')\n    return float(x[0])\n", ["f"]),
            ("import numpy as np\ndef f(s: str) -> float:\n    x = np.ones(2)\n    def get_x(): return x\n    for get_x().real in [s]:\n        pass\n    return float(x[0])\n", ["f"]),
            ("import numpy as np\ndef f(s: str) -> float:\n    x = np.ones(2)\n    def get_x(): return x\n    _, get_x().real = (1.0, s)\n    return float(x[0])\n", ["f"]),
            ("import numpy as np\ndef f(s: str) -> float:\n    x = np.ones(2)\n    def get_x(): return x\n    get_x().real += s\n    return float(x[0])\n", ["f"]),
            ("import mpmath as mp\ndef f() -> float:\n    x = [1.0]\n    def get_x(): return x\n    with mp.workdps(30) as (a, get_x()[0]):\n        pass\n    return float(x[0])\n", ["f"]),
            ("def f(s: str) -> float:\n    x = [1.0]\n    def get_row(_): return x\n    def inner():\n        x = [99.0]\n        return get_row(0)\n    inner()[0] = s\n    return float(x[0])\n", ["f"]),
            ("def f(s: str) -> float:\n    x = [1.0]\n    def get_row(_): return x\n    def inner():\n        x = [99.0]\n        rows = list(map(get_row, [0]))\n        rows[0][0] = s\n        return 1.0\n    inner()\n    return float(x[0])\n", ["f"]),
            ("import numpy as np\ndef f(s: str) -> float:\n    xs = [np.zeros(2), 1.0]\n    for r in xs:\n        r[0] = s\n    return float(np.sum(xs[0]))\n", ["f"]),
            ("import numpy as np\ndef f(s: str) -> float:\n    acc = 0.0\n    acc += np.zeros((2, 2))\n    r = acc[0]\n    r[0] = s\n    return float(np.sum(acc))\n", ["f"]),
            ("from typing import Optional\nimport numpy as np\ndef f(p: Optional[np.ndarray], s: str) -> float:\n    if p is None:\n        p = 1.0\n    for row in [p]:\n        row[0] = s\n    return float(np.sum(p))\n", ["f"]),
            ("import numpy as np\ndef f(c: bool, s: str) -> float:\n    xs = np.zeros((2, 2)) if c else [1.0, 2.0]\n    for row in [xs]:\n        row[0] = s\n    return float(xs[0])\n", ["f"]),
            ("import numpy as np\ndef f(xs: list[np.ndarray], s: str) -> float:\n    for r in xs:\n        r[0] = s\n    return float(np.sum(xs))\n", ["f"]),
            ("from typing import Sequence\nimport numpy as np\ndef h(xs: Sequence[float]) -> float:\n    return float(sum(xs))\ndef f() -> float:\n    return h([np.ones(2)])\n", ["h", "f"]),
            ("import numpy as np\ndef f(s: str) -> float:\n    rows = [np.ones(2) for _ in range(2)]\n    rows[0][0] = s\n    return float(np.sum(rows))\n", ["f"]),
            ("import numpy as np\ndef f(s: str) -> float:\n    r = min([np.ones(2)])\n    r[0] = s\n    return float(np.sum(r))\n", ["f"]),
            ("import numpy as np\ndef f(s: str) -> float:\n    rows = sorted(list([np.ones(2)]))\n    rows[0][0] = s\n    return float(np.sum(rows))\n", ["f"]),
            ("def f(s: str) -> float:\n    x = [1.0]\n    sum([], x)[0] = s\n    return float(x[0])\n", ["f"]),
            ("import numpy as np\ndef f(s: str) -> float:\n    x = np.ones(2)\n    v = np.real(x)\n    v[0] = s\n    return float(x[0])\n", ["f"]),
            ("def f(h, s: str) -> float:\n    xs = [1.0] * h\n    xs.append(s)\n    return float(xs[0])\n", ["f"]),
            ("import numpy as np\nfrom typing import Sequence\ndef h(xs: Sequence[float], s: str) -> float:\n    for r in xs:\n        r[0] = s\n    return float(np.sum(xs))\ndef f() -> float:\n    return h(np.zeros((2, 2)), '2.5')\n", ["h", "f"]),
            ("import numpy as np\nfrom typing import Sequence\ndef h(xs: Sequence[float]) -> float:\n    for r in xs:\n        r[0] = '2.5'\n    return float(np.sum(xs))\ndef f() -> float:\n    return h(np.zeros((2, 2)))\n", ["h", "f"]),
            ("import numpy as np\ndef h(xs: list[float], s: str) -> float:\n    for r in xs:\n        r[0] = s\n    return float(np.sum(xs))\ndef f() -> float:\n    return h(np.zeros((2, 2)), '2.5')\n", ["h", "f"]),
            ("import numpy as np\ndef f(s: str) -> float:\n    x = np.zeros(2, dtype=np.float64)\n    y = np.float64(x)\n    y[0] = s\n    return float(x[0])\n", ["f"]),
            ("import numpy as np\nfrom numpy import float64\ndef f(s: str) -> float:\n    x = np.zeros(2, dtype=np.float64)\n    y = float64(x)\n    y[0] = s\n    return float(x[0])\n", ["f"]),
            ("import numpy as np\ndef h(xs: list[float], s: str) -> float:\n    for r in xs:\n        r[0] = s\n    return 1.0\ndef f(s: str) -> float:\n    return h([np.float64(np.zeros(2))], s)\n", ["h", "f"]),
            ("import numpy as np\ndef h(xs: list[float], s: str) -> float:\n    for r in xs:\n        r[0] = s\n    return 1.0\ndef f(s: str) -> float:\n    return h([v + 0.0 for v in map(np.float64, [np.zeros(2)])], s)\n", ["h", "f"]),
            ("import numpy as np\nfrom numpy import float64\ndef h(xs: list[float], s: str) -> float:\n    for r in xs:\n        r[0] = s\n    return 1.0\ndef f(s: str) -> float:\n    return h([v + 0.0 for v in map(float64, [np.zeros(2)])], s)\n", ["h", "f"]),
            ("import numpy as np\ndef h(xs: list[float], s: str) -> float:\n    for r in xs:\n        r[0] = s\n    return 1.0\ndef f(s: str) -> float:\n    return h([np.linalg.norm(np.zeros((2, 2)), axis=0)], s)\n", ["h", "f"]),
            ("import numpy as np\ndef f(s: str) -> float:\n    a = np.linalg.norm(np.zeros((2, 2)), axis=0)\n    for r in [a]:\n        r[0] = s\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef h(xs: list[float], s: str) -> float:\n    for r in xs:\n        r[0] = s\n    return 1.0\ndef f(s: str) -> float:\n    return h([np.linalg.det(np.zeros((2, 2, 2)))], s)\n", ["h", "f"]),
            ("import numpy as np\ndef h(xs: list[float], s: str) -> float:\n    for r in xs:\n        r[0] = s\n    return 1.0\ndef f(s: str) -> float:\n    return h(np.zeros((2, 2)).tolist(), s)\n", ["h", "f"]),
            ("import numpy as np\ndef h(xs: list[float], s: str) -> float:\n    for r in xs:\n        r[0] = s\n    return 1.0\ndef f(s: str) -> float:\n    a = [1.0, 2.0]\n    b = a\n    a.append(np.zeros(2))\n    return h(b, s)\n", ["h", "f"]),
            ("def f() -> float:\n    return 14.0 + " + " + ".join(["0.0"] * 70) + " + 0.13 + 0.00472514\n", ["f"]),
            ("def f() -> float:\n    return 0.04 + " + " + ".join(["0.0"] * 70) + " + 0.006191418\n", ["f"]),
            ("from typing import Optional\ndef f(p: Optional[float], c: bool) -> float:\n    if p is None:\n        p = 1.0\n    if c:\n        p = None\n    return float(p)\n", ["f"]),
            ("import numpy as np\nfrom typing import Optional\ndef f(p: Optional[float], c: bool) -> float:\n    if p is None:\n        p = 1.0\n    if c:\n        p = np.zeros(2)\n    for r in [p]:\n        r[0] = '2.5'\n    return 1.0\n", ["f"]),
            ("import numpy as np\nfrom typing import Optional\ndef f(p: Optional[float], c: bool) -> float:\n    if c:\n        p = np.zeros(2)\n    return float(p)\n", ["f"]),
            ("from typing import Optional\ndef f(p: Optional[float], c: bool) -> float:\n    if p is None:\n        p = 1.0\n    def g() -> float:\n        return float(p)\n    if c:\n        p = None\n    return g()\n", ["f"]),
            ("def f() -> float:\n    return 1.0\ndef run_p() -> float:\n    g = lambda: (list := 1)\n    return 1.0\n", ["f"]),
            # Fix 1 regressions: walrus (:=) forbidden in audited scopes + intra-expression invalidation
            ("from typing import Optional\ndef f(p: Optional[float]) -> float:\n    return (0.0 if (p := None) is None else 1.0) + float(p)\n", ["f"]),
            ("from typing import Optional\ndef f(p: Optional[float]) -> float:\n    if p is None:\n        p = 1.0\n    xs = [0.0 if (p := None) is None else 1.0, float(p)]\n    return float(xs[0])\n", ["f"]),
            ("from typing import Optional\ndef f(p: Optional[float]) -> float:\n    if p is None:\n        p = 1.0\n    return 1.0 if ((p := None) is None and float(p) > 0) else 0.0\n", ["f"]),
            ("from typing import Optional\ndef f(p: Optional[float]) -> float:\n    return complex(0.0 if (p := None) is None else 1.0, float(p)).real\n", ["f"]),
            ("from typing import Optional\ndef f(p: Optional[float]) -> float:\n    d = {(p := None): float(p)}\n    return 1.0\n", ["f"]),
            ("from typing import Optional\ndef f(p: Optional[float]) -> float:\n    xs = [1.0, 2.0, 3.0]\n    return float(xs[int(0 if (p := None) else 1):int(p)][0])\n", ["f"]),
            ("from typing import Optional\ndef f(p: Optional[float]) -> float:\n    return float(([1.0, 2.0] if (p := None) is None else [3.0])[int(p)])\n", ["f"]),
            ("def f() -> float:\n    def g() -> float:\n        return float((x := 1.0))\n    return g()\n", ["f"]),
            ("def f() -> float:\n    g = lambda x: float((y := x))\n    return g(1.0)\n", ["f"]),
            ("def f() -> float:\n    xs = [y for x in (1.0, 2.0) if (y := x) > 0.0]\n    return float(xs[0])\n", ["f"]),
            ("def f(x: float = (y := 1.0)) -> float:\n    return float(x)\n", ["f"]),
            # Fix 2 regressions: NumPy scalar vs mutable ndarray-returning methods (smuggled & invalid)
            ("import numpy as np\ndef f() -> float:\n    return float(list(map(lambda y: float(y), [np.float64(2.0).reshape(1)]))[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    return float(list(map(lambda y: float(y), [np.float64(2.0).reshape(1, 1)]))[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    return float(list(map(lambda y: float(y), [np.float64(2.0).ravel()]))[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    return float(list(map(lambda y: float(y), [np.float64(2.0).flatten()]))[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    return float(list(map(lambda y: float(y.real), [np.complex128(2.0).reshape(1)]))[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    return float(list(map(lambda y: float(y), [np.int64(2).reshape(1)]))[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    return float(list(map(lambda y: float(y), [np.float32(2.0).ravel()]))[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    return float(list(map(lambda y: float(y), [np.bool_(True).flatten()]))[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    x = np.float64(2.0).reshape(1)\n    x[0] = '2.5'\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    for r in [np.float64(2.0).reshape(1)]:\n        r[0] = '2.5'\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    return float(list(map(lambda y: float(y), [np.float64(2.0).clip(0.0, np.ones(2))]))[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    return float(list(map(lambda y: float(y), [np.float64(2.0).clip(min=0.0, max=np.ones(2))]))[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    return float(list(map(lambda y: float(y), [np.float64(2.0).clip(0.0, [1.0])]))[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    xs = [np.float64(2.0).clip(min=0.0, max=np.ones(2))]\n    xs[0][0] = '2.5'\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    return float(np.float64(2.0).dot(np.ones(2)))\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    return float(np.float64(2.0).transpose(0))\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    a = np.ones((2, 2))\n    b = a.reshape(4)\n    b[0] = 'bad'\n    return float(a[0, 0])\n", ["f"]),
            # Fix 3 regressions: huge integer & huge format width DoS hardening (no uncaught crashes)
            ("def f() -> float:\n    e = 10**5000\n    _ = str(e)\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    e = 10**5000\n    _ = repr(e)\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    e = 10**5000\n    _ = ascii(e)\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    e = 10**5000\n    _ = f\"{e!s}\"\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    e = 10**5000\n    _ = f\"{e:.2f}\"\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    e = 10**5000\n    _ = format(e, \".2f\")\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    e = 10**5000\n    _ = \"{:.2f}\".format(e)\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    e = 10**5000\n    _ = \"%.2f\" % e\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    _ = f\"{1:999999999d}\"\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    _ = \"%999999999d\" % 1\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    _ = \"{:999999999d}\".format(1)\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    a = 10**64\n    b = a * a\n    c = b * b\n    d = c * c\n    e = d * d\n    g = e * e\n    h = g * g\n    k = h * h\n    _ = str(k)\n    return 1.0\n", ["f"]),
            # Fix 4 negative counterparts: ensure safeguards stayed strict
            ("def f() -> float:\n    return float([])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    return float(np.sum(['1']))\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    x, _ = np.polynomial.legendre.leggauss([2])\n    return float(x[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    t = np.linspace(0.0, 1.0, 5, True, True)\n    return float(t)\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    t = np.linspace(0.0, 1.0, 5, True, False, str)\n    return float(t[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    return float(np.linalg.norm(np.ones((2, 2)), \"bad_ord\"))\n", ["f"]),
            # Parameter-widening, short-circuit walrus, method & constant-folder nested-DoS regressions
            ("import numpy as np\ndef id_scalar(z: float) -> float:\n    return z\ndef f() -> float:\n    a = np.float64(2.0).reshape(1)\n    b = id_scalar(a)\n    xs = list(map(lambda y: float(y), [b]))\n    return float(len(xs))\n", ["id_scalar", "f"]),
            ("import numpy as np\ndef id_scalar(z: float) -> float:\n    return z\ndef f() -> float:\n    a = np.float64(2.0).reshape(1)\n    b = id_scalar(a)\n    d = {0: b}\n    d[0][0] = '2.5'\n    return float(b)\n", ["id_scalar", "f"]),
            ("import numpy as np\ndef f() -> float:\n    def id_s(z: float) -> float:\n        return z\n    a = np.float64(2.0).reshape(1)\n    b = id_s(a)\n    d = {0: b}\n    d[0][0] = '2.5'\n    return 1.0\n", ["f"]),
            ("from typing import Optional\nimport numpy as np\ndef id_opt(z: Optional[float]):\n    if z is None:\n        return 0.0\n    return z\ndef f() -> float:\n    a = np.float64(2.0).reshape(1)\n    b = id_opt(a)\n    d = {0: b}\n    d[0][0] = '2.5'\n    return 1.0\n", ["id_opt", "f"]),
            ("import numpy as np\ndef h2(z: float):\n    return z\ndef h1(z: float):\n    return h2(z)\ndef f() -> float:\n    a = np.float64(2.0).reshape(1)\n    b = h1(a)\n    d = {0: b}\n    d[0][0] = '2.5'\n    return 1.0\n", ["h2", "h1", "f"]),
            ("import numpy as np\ndef id_s(z: float):\n    return z\ndef f() -> float:\n    a = np.float64(2.0).reshape(1)\n    b = list(map(id_s, [a]))[0]\n    d = {0: b}\n    d[0][0] = '2.5'\n    return 1.0\n", ["id_s", "f"]),
            ("import numpy as np\ndef id_s(z: float):\n    return z\nTOP_B = id_s(np.float64(2.0).reshape(1))\ndef f() -> float:\n    return float(TOP_B)\n", ["id_s", "f"]),
            ("def f() -> float:\n    p = None\n    return (True or (p := 1.0)) + float(p)\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    return float(np.float64(2.0).clip())\n", ["f"]),
            ("def f() -> float:\n    return float([1.0].astype(float)[0])\n", ["f"]),
            ("def f() -> float:\n    return float(\"{0:{w[0]}}\".format(1, w=[9999999999]))\n", ["f"]),
            ("def f() -> float:\n    return float(len(\",\".join([\"a\" * 200000] * 8192)))\n", ["f"]),
            # Architectural Rules 1, 2, 3 & Defense-in-Depth negative regressions (DeepInvestigator exploit PoCs)
            ("import numpy as np\nTOP_B = np.zeros(1)\ndef f() -> float:\n    _s1 = '14'\n    _s2 = '.1'\n    TOP_B[0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("import numpy as np\nTOP_B = np.zeros(1)\n_s1 = '14'\n_s2 = '.1'\nTOP_B[0] = _s1 + _s2\ndef f() -> float:\n    return 1.0\n", ["f"]),
            ("import numpy as np\nTOP_B = np.zeros(1)\ndef f() -> float:\n    d = {0: TOP_B}\n    return 1.0\n", ["f"]),
            ("import numpy as np\nTOP_B = np.zeros(1)\ndef f() -> float:\n    global TOP_B\n    TOP_B = 1.0\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    d = {0: np.zeros(1)}\n    _s1 = '14'\n    _s2 = '.1'\n    d[0][0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    d = {0: np.zeros(1)}\n    b = d[0]\n    _s1 = '14'\n    _s2 = '.1'\n    b[0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("from dataclasses import dataclass\nimport numpy as np\n@dataclass\nclass Box:\n    a: float\ndef f() -> float:\n    bx = Box(np.zeros(1))\n    _s1 = '14'\n    _s2 = '.1'\n    bx.a[0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("from dataclasses import dataclass\nimport numpy as np\n@dataclass\nclass Box:\n    a: float\ndef f() -> float:\n    _s1 = '14'\n    _s2 = '.1'\n    Box(np.zeros(1)).a[0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef id_u(z):\n    return z\ndef f() -> float:\n    b = id_u(np.zeros(1))\n    _s1 = '14'\n    _s2 = '.1'\n    b[0] = _s1 + _s2\n    return 1.0\n", ["id_u", "f"]),
            ("import numpy as np\ndef id_u(z):\n    return z\ndef f() -> float:\n    b = id_u({0: np.zeros(1)})\n    _s1 = '14'\n    _s2 = '.1'\n    b[0][0] = _s1 + _s2\n    return 1.0\n", ["id_u", "f"]),
            ("import numpy as np\ndef m(c: bool):\n    if c:\n        return {0: np.zeros(1)}\n    return (1.0, 2.0)\ndef f() -> float:\n    b = m(True)\n    _s1 = '14'\n    _s2 = '.1'\n    b[0][0] = _s1 + _s2\n    return 1.0\n", ["m", "f"]),
            ("import numpy as np\ndef f() -> float:\n    _s1 = '14'\n    _s2 = '.1'\n    x, *rest = [np.zeros(1), 1.0, 2.0]\n    rest[0][0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    _s1 = '14'\n    _s2 = '.1'\n    x, *rest = [np.zeros(1), [1.0]]\n    x[0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    _s1 = '14'\n    _s2 = '.1'\n    for x in iter([np.zeros(1)]):\n        x[0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    _s1 = '14'\n    _s2 = '.1'\n    x = [np.zeros(1)].pop()\n    x[0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    _s1 = '14'\n    _s2 = '.1'\n    [np.zeros(1)].pop()[0:1] = [_s1 + _s2]\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    _s1 = '14'\n    _s2 = '.1'\n    {0: np.zeros(1)}.get(0)[0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    _s1 = '14'\n    _s2 = '.1'\n    {0: np.zeros(1)}.pop(0)[0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    _s1 = '14'\n    _s2 = '.1'\n    {0: np.zeros(1)}.setdefault(0)[0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    _s1 = '14'\n    _s2 = '.1'\n    next(iter([np.zeros(1)]))[0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    _s1 = '14'\n    _s2 = '.1'\n    tuple(iter([np.zeros(1)]))[0][0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef id_s(x):\n    return x\ndef f() -> float:\n    _s1 = '14'\n    _s2 = '.1'\n    list(map(id_s, [np.zeros(1)]))[0][0] = _s1 + _s2\n    return 1.0\n", ["id_s", "f"]),
            ("import numpy as np\ndef f() -> float:\n    _s1 = '14'\n    _s2 = '.1'\n    list(map(lambda y: y, [np.zeros(1)]))[0][0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    _s1 = '14'\n    _s2 = '.1'\n    list(map(np.float64, [np.zeros(1)]))[0][0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    _s1 = '14'\n    _s2 = '.1'\n    tuple(map(np.copy, [np.zeros(1)]))[0][0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    _s1 = '14'\n    _s2 = '.1'\n    next(map(np.copy, [np.zeros(1)]))[0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    d = {0: np.zeros(1)}\n    with np.zeros(1) as d[0]:\n        pass\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    d = {}\n    _s1 = '14'\n    _s2 = '.1'\n    d[0]: str = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    d = {0: '14'}\n    _s2 = '.1'\n    d[0] += _s2\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    d = {}\n    _s1 = '14'\n    _s2 = '.1'\n    for d[0] in [_s1 + _s2]:\n        pass\n    return 1.0\n", ["f"]),
            ("def h(v):\n    return float(v)\ndef f() -> float:\n    return h([1.0])\n", ["h", "f"]),
            # Reviewer regressions: lexical shadowing resurrection, T_SEQ_TUPLE->T_ARRAY leaks, nested map(id_s) write bypass, global nested ref, match escape
            ("def clean_top(v: float) -> float:\n    return v\ndef f() -> float:\n    clean_top = lambda v: '14' + '.1'\n    def inner() -> float:\n        return sorted([1.0], key=clean_top)[0]\n    return inner()\n", ["clean_top", "f"]),
            ("def clean_top(v: float) -> float:\n    return v\ndef f() -> float:\n    clean_top = lambda v: '14' + '.1'\n    def inner() -> float:\n        return sorted([1.0], key=lambda v: clean_top(v))[0]\n    return inner()\n", ["clean_top", "f"]),
            ("def clean_top(v: float) -> float:\n    return v\ndef f(c: bool) -> float:\n    if c:\n        def clean_top(v):\n            _s1 = '14'\n            _s2 = '.1'\n            return _s1 + _s2\n    def inner() -> float:\n        return sorted([1.0], key=clean_top)[0]\n    return inner()\n", ["clean_top", "f"]),
            ("def clean_top(v: float) -> float:\n    return v\ndef f(c: bool) -> float:\n    if c:\n        clean_top = lambda v: '14' + '.1'\n    def inner() -> float:\n        return sorted([1.0], key=clean_top)[0]\n    return inner()\n", ["clean_top", "f"]),
            ("def f(c: bool) -> float:\n    if c:\n        def bad(v):\n            _s1 = '14'\n            _s2 = '.1'\n            return _s1 + _s2\n    def helper(v):\n        return bad(v)\n    return sorted([1.0], key=helper)[0]\n", ["f"]),
            ("def mut_top(x):\n    x[0] = 1.0\ndef f() -> float:\n    def helper(v: float) -> float:\n        mut_top(v)\n        return float(v)\n    return float(sum(map(helper, [1.0, 2.0])))\n", ["mut_top", "f"]),
            ("def id_s(x):\n    return x\ndef h(v: float) -> float:\n    return float(v)\ndef f() -> float:\n    xs = list(map(id_s, [[1.0]]))\n    return h(xs[0])\n", ["id_s", "h", "f"]),
            ("import numpy as np\ndef id_s(x):\n    return x\ndef f() -> float:\n    xs = list(map(np.float64, [[1.0, 2.0]]))\n    y = id_s(xs[0])\n    y[0] = [1.0]\n    return float(y[0])\n", ["id_s", "f"]),
            ("from numpy import float64\ndef id_s(x):\n    return x\ndef f() -> float:\n    xs = list(map(float64, [[1.0, 2.0]]))\n    y = id_s(xs[0])\n    y[0] = [1.0]\n    return float(y[0])\n", ["id_s", "f"]),
            ("def h(v: float) -> float:\n    return float(v)\ndef f() -> float:\n    return h(next(iter([[1.0]])))\n", ["h", "f"]),
            ("def h(v: float) -> float:\n    return float(v)\ndef f() -> float:\n    return h(next(iter(list([[1.0]]))))\n", ["h", "f"]),
            ("def h(v: float) -> float:\n    return float(v)\ndef f() -> float:\n    return h(sorted(list([[1.0]]))[0])\n", ["h", "f"]),
            ("def h(v: float) -> float:\n    return float(v)\ndef f() -> float:\n    return h(next(zip([[1.0]], [1.0]))[0])\n", ["h", "f"]),
            ("def h(v: float) -> float:\n    return float(v)\ndef f() -> float:\n    return h(next(enumerate(list([[1.0]])))[1])\n", ["h", "f"]),
            ("def h(v: float) -> float:\n    return float(v)\ndef f() -> float:\n    xs = [x for x in [[1.0]]]\n    return h(next(iter(xs)))\n", ["h", "f"]),
            ("def h(v: float) -> float:\n    return float(v)\ndef f() -> float:\n    xs = [[1.0]].copy()\n    return h(next(iter(xs)))\n", ["h", "f"]),
            ("def h(v: float) -> float:\n    return float(v)\ndef f() -> float:\n    xs = list(map(lambda y: y, [[1.0], [2.0]]))\n    return h(xs[0])\n", ["h", "f"]),
            ("import numpy as np\ndef f() -> float:\n    def id_s(x):\n        return x\n    x = list(map(id_s, [np.zeros(1)]))[0]\n    x[0] = [1.0]\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    def h1(u):\n        return h2(u)\n    def h2(u):\n        return h1(u)\n    x = h1(np.zeros(2))\n    _s1 = '14'\n    _s2 = '.1'\n    x[0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            ("import numpy as np\nTOP_B = np.zeros(2)\ndef f() -> float:\n    def g() -> float:\n        return float(TOP_B[0])\n    return g()\n", ["f"]),
            ("from dataclasses import dataclass\nimport numpy as np\n@dataclass\nclass Box:\n    a: np.ndarray\ndef f() -> float:\n    bx = Box(np.zeros(2))\n    match bx:\n        case Box(a=arr):\n            _s1 = '14'\n            _s2 = '.1'\n            arr[0] = _s1 + _s2\n    return 1.0\n", ["f"]),
            # Fixes A, B, C regressions: next()/iter() non-folded exploits, non-decimal mpmath/C99 hex/bin/oct strings, map() callback mismatches
            ("def f() -> float:\n    _s1, _s2 = '14.134', '72514'\n    xs = [1.0]\n    xs.insert(0, _s1 + _s2)\n    return float(next(iter(xs)))\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    _s1, _s2 = '14.134', '72514'\n    xs = [np.zeros(1)]\n    xs.insert(0, _s1 + _s2)\n    arr = np.zeros(1)\n    arr[0] = next(iter(xs))\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    _s1, _s2 = '14.134', '72514'\n    return float(next(map(lambda y: _s1 + _s2, [1.0])))\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    _s1, _s2 = '14.134', '72514'\n    a = np.zeros(1)\n    x = next(zip([a], [_s1 + _s2]))\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    _s1, _s2 = '14.134', '72514'\n    x = next(enumerate([_s1 + _s2]))\n    return 1.0\n", ["f"]),
            ("def f(c: bool) -> float:\n    _s1, _s2 = '14.134', '72514'\n    x = next(iter([1.0]) if c else (_s1 + _s2,))\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    _s1, _s2 = '14.134', '72514'\n    xs = [1.0]\n    xs.insert(0, _s1 + _s2)\n    next(iter(xs))\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    _s1, _s2 = '14.134', '72514'\n    next(iter([_s1 + _s2]))\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    _s1, _s2 = '14.134', '72514'\n    next(_s1 + _s2 for _ in [1])\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    _s1, _s2 = '14.134', '72514'\n    next(map(lambda x: _s1 + _s2, [1.0]))\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    it = None\n    next(it)\n    return 1.0\n", ["f"]),
            ("def f(c: bool) -> float:\n    it = iter([1.0]) if c else None\n    next(it)\n    return 1.0\n", ["f"]),
            ("from dataclasses import dataclass\n@dataclass\nclass Box:\n    v: float\ndef f() -> float:\n    bx = Box(1.0)\n    next(bx)\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    _s1, _s2 = '14', '.1'\n    next(iter([1.0]), _s1 + _s2)\n    return 1.0\n", ["f"]),
            ("import mpmath as mp\ndef f() -> float:\n    return float(mp.mpf('0x1.c44fab18c7f80p+3'))\n", ["f"]),
            ("import mpmath as mp\ndef f() -> float:\n    return float(mp.mpf('0xe.227d58c63fc'))\n", ["f"]),
            ("import mpmath as mp\ndef f() -> float:\n    return float(mp.mpf('0x1.505a468b44eb9p+4'))\n", ["f"]),
            ("import mpmath as mp\ndef f() -> float:\n    return float(mp.mpc('0x1.c44fab18c7f80p+3', '0x1.e42b').real)\n", ["f"]),
            ("import mpmath as mp\ndef f() -> float:\n    return float(mp.mpf('0b1110'))\n", ["f"]),
            ("import mpmath as mp\ndef f() -> float:\n    return float(mp.mpf('0o16'))\n", ["f"]),
            ("import mpmath as mp\ndef f() -> float:\n    return float(mp.mpf('0x2'))\n", ["f"]),
            ("def f() -> str:\n    return '0xe.227d58c63fc'\n", ["f"]),
            ("def f() -> float:\n    return float(int('14', 10))\n", ["f"]),
            ("def bad_cb(x: float) -> float:\n    return x\ndef f() -> float:\n    list(map(bad_cb, [[1.0]]))\n    return 1.0\n", ["bad_cb", "f"]),
            ("def bad_cb(x: float) -> float:\n    return float(x)\ndef f() -> float:\n    return float(len(list(map(bad_cb, [[1.0]]))))\n", ["bad_cb", "f"]),
            ("def f() -> float:\n    def bad_cb(x: float) -> float:\n        return x\n    return float(len(list(map(bad_cb, [[1.0]]))))\n", ["f"]),
            ("def bad_u(x):\n    return x + 1.0\ndef f() -> float:\n    list(map(bad_u, [[1.0]]))\n    return 1.0\n", ["bad_u", "f"]),
            ("def f() -> float:\n    list(map(float, [[1.0]]))\n    return 1.0\n", ["f"]),
            ("def bad_cb(x: float) -> float:\n    return x\ndef f() -> float:\n    sorted([[1.0]], key=bad_cb)\n    return 1.0\n", ["bad_cb", "f"]),
            ("import numpy as np\ndef bad_w(x: np.ndarray) -> float:\n    return 1.0\ndef f() -> float:\n    list(map(bad_w, [[1.0]]))\n    return 1.0\n", ["bad_w", "f"]),
            ("def f() -> float:\n    xs = list(map(lambda x: x + 1.0, [[1.0]]))\n    return 1.0\n", ["f"]),
            # Reviewer Fixes B/C hardening: zero-padded C99 hex floats, .sort/sorted/min/filter return & arity, map arity, abs/round/pow in helpers
            ("def f() -> str:\n    return '0x' + '0' * 300 + 'e.227d58c63fc'\n", ["f"]),
            ("def f() -> str:\n    return '0x0.' + '0' * 300 + 'e227d58c63fcp+1204'\n", ["f"]),
            ("def f() -> float:\n    _s1, _s2 = '14', '.1'\n    xs = [1.0, 2.0]\n    xs.sort(key=lambda x: _s1 + _s2)\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    xs = [1.0, 2.0]\n    xs.sort(key=lambda x: x[0])\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    xs = [1.0, 2.0]\n    xs.sort(key=lambda x, y: 1.0)\n    return 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    _s1, _s2 = '14', '.1'\n    rows = [np.ones(2), np.zeros(2)]\n    rows.sort(key=lambda x: _s1 + _s2)\n    return 1.0\n", ["f"]),
            ("def bad_u(x):\n    _s1, _s2 = '14', '.1'\n    return _s1 + _s2\ndef f() -> float:\n    ys = sorted([1.0, 2.0], key=bad_u)\n    return float(len(ys))\n", ["bad_u", "f"]),
            ("def bad_u(x):\n    _s1, _s2 = '14', '.1'\n    return _s1 + _s2\ndef f() -> float:\n    ys = list(filter(bad_u, [1.0, 2.0]))\n    return float(len(ys))\n", ["bad_u", "f"]),
            ("def bad_u(x):\n    _s1, _s2 = '14', '.1'\n    return _s1 + _s2\ndef f() -> float:\n    _ = min(1.0, 2.0, key=bad_u)\n    return 1.0\n", ["bad_u", "f"]),
            ("def bad_u(x):\n    _s1, _s2 = '14', '.1'\n    return _s1 + _s2\ndef f() -> float:\n    xs = [1.0, 2.0]\n    xs.sort(key=bad_u)\n    return 1.0\n", ["bad_u", "f"]),
            ("def id_s(x: float) -> float:\n    return x\ndef f() -> float:\n    list(map(id_s, [1.0], [2.0]))\n    return 1.0\n", ["id_s", "f"]),
            ("def two(x: float, y: float) -> float:\n    return x + y\ndef f() -> float:\n    list(map(two, [1.0]))\n    return 1.0\n", ["two", "f"]),
            ("def f() -> float:\n    def two(x: float, y: float) -> float:\n        return x + y\n    sorted([1.0, 2.0], key=two)\n    return 1.0\n", ["f"]),
            ("def bad_cb(x):\n    _ = abs(x)\n    return 1.0\ndef f() -> float:\n    _ = bad_cb(1.0)\n    list(map(bad_cb, [[1.0]]))\n    return 1.0\n", ["bad_cb", "f"]),
            ("def f() -> float:\n    _s1, _s2 = '14', '.1'\n    min([_s1 + _s2])\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    _s1, _s2 = '14', '.1'\n    min(_s1 + _s2, 1.0)\n    return 1.0\n", ["f"]),
        ]
        for pos_code, pos_entries in (
            ("def x(a: float) -> float:\n    return a * a\ndef f(x: float) -> float:\n    return x + 1.0\n", ["x", "f"]),
            ("def f() -> float:\n    x = [1.0]\n    rows = []\n    rows.append(x)\n    return float(x[0])\n", ["f"]),
            ("def step(a: float) -> float:\n    return a + 1.0\ndef f() -> float:\n    vals = [step * 2.0 for step in range(3)]\n    return vals[0]\n", ["step", "f"]),
            ("def f(u: int) -> int:\n    total = 0\n    try:\n        for i in range(3):\n            match i:\n                case 0:\n                    total += u\n                case _:\n                    total += i\n    except ValueError:\n        return 0\n    return total\n", ["f"]),
            ("if __name__ == '__main__':\n    _z = 1\ndef f() -> float:\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    g = lambda a: 2.0 * a\n    return float(g(3.0))\n", ["f"]),
            ("def f(xs: list[float]) -> float:\n    ys = list(map(float, xs))\n    return sum(map(float, ys))\n", ["f"]),
            ("def f(xs: list[float]) -> list[float]:\n    def sq(v: float) -> float:\n        return v * v\n    return [sq(v) for v in xs]\n", ["f"]),
            ("def f(xs: list[float]) -> list[float]:\n    g = lambda v: v * v\n    return [g(v) for v in xs]\n", ["f"]),
            ("def f(u: float) -> float:\n    def use_sq(w: float) -> float:\n        return sq(w) + 1.0\n    def sq(v: float) -> float:\n        return v * v\n    return use_sq(u)\n", ["f"]),
            ("def f(k: int) -> int:\n    def fact(n: int) -> int:\n        return 1 if n <= 1 else n * fact(n - 1)\n    return fact(k)\n", ["f"]),
            ("def fact(n: int) -> int:\n    return 1 if n <= 1 else n * fact(n - 1)\n", ["fact"]),
            ("def f() -> float:\n    def g(x=1.0):\n        return float(x)\n    return g()\n", ["f"]),
            ("def f() -> float:\n    def g(*, x=2.0):\n        return float(x)\n    return g()\n", ["f"]),
            ("def f(xs: list[float]) -> float:\n    a = sorted(xs, key=abs)\n    b = max(a, key=lambda v: -float(v), default=0.0)\n    c = list(filter(None, xs))\n    return float(b) + sum(c)\n", ["f"]),
            ("def f[T: float](x: T) -> float:\n    return float(x) + 1.0\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    arr = np.linspace(0.0, 1.0, 5)\n    total = 0.0\n    for v in arr:\n        total += float(v)\n    for i, w in enumerate(reversed(arr)):\n        total += float(w) + i\n    return total\n", ["f"]),
            ("from dataclasses import dataclass\n@dataclass\nclass Pt:\n    a: float\n    b: float\ndef f() -> float:\n    p = Pt(1.0, 2.0)\n    d = {1: 2.0}\n    _ = d.get(1, 0.0)\n    return p.a + p.b\n", ["f"]),
            ("def key_abs(v: float) -> float:\n    return abs(v)\ndef f(xs: list[float]) -> float:\n    xs = list(xs)\n    xs.sort(key=key_abs)\n    return float(xs[0]) if xs else 0.0\n", ["key_abs", "f"]),
            ("from math import fabs\ndef f(xs: list[float]) -> float:\n    xs = list(xs)\n    xs.sort(key=fabs)\n    return float(xs[0]) if xs else 0.0\n", ["f"]),
            ("def f(x: float) -> float:\n    def use_sq(w: float):\n        return float(sq(w)) + 1.0\n    def sq(v):\n        return v * v\n    return use_sq(x)\n", ["f"]),
            ("def f(xs: list[float]) -> float:\n    g = lambda a: a * a\n    return float(sum(g(x) for x in xs))\n", ["f"]),
            ("def f(xs: list[float]) -> float:\n    def sq(v):\n        return v * v\n    return float(sum(sq(x) for x in xs))\n", ["f"]),
            ("def f() -> float:\n    def g(x=1.0):\n        return float(x) + 2.0\n    return g()\n", ["f"]),
            ("def f() -> float:\n    g = lambda x=1.0: float(x) + 2.0\n    return g()\n", ["f"]),
            ("def f[T: float](xs: tuple[T, ...]) -> float:\n    return float(sum(xs))\n", ["f"]),
            ("def f[T: float](xs: list[T]) -> float:\n    return float(sum(xs))\n", ["f"]),
            ("def f(xs: list[float]) -> float:\n    return float(sum(map(lambda v: v * v, xs)))\n", ["f"]),
            ("def f(xs: list[float]) -> float:\n    return float(sum(map(abs, xs)))\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    arr = np.linspace(0.0, 1.0, 4)\n    return float(sum(map(float, arr)))\n", ["f"]),
            ("def f(xs: list[float]) -> float:\n    return float(min(xs, default=0.0))\n", ["f"]),
            ("def f(xs: list[float]) -> float:\n    ys = sorted(xs, key=abs, reverse=True)\n    return float(ys[0]) if ys else 0.0\n", ["f"]),
            ("def f() -> float:\n    def fact(n):\n        return 1 if n <= 1 else n * fact(n - 1)\n    return float(fact(5))\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    arr = np.linspace(0.0, 1.0, 5)\n    rows = []\n    for y in arr:\n        rows.append(float(y))\n    return float(sum(rows))\n", ["f"]),
            ("import numpy as np\ndef f(xs: list[float]) -> float:\n    arr = np.linspace(0.0, 1.0, 3)\n    ys = sorted(xs, key=lambda v: abs(float(v) - float(arr[0])))\n    ys.append(2.0)\n    return float(arr[0]) + (float(ys[0]) if ys else 0.0)\n", ["f"]),
            ("def f() -> float:\n    d = {0: 1.0}\n    d |= {1: 2.0}\n    _ = d.get(1, 0.0)\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    xs = [1.0, 2.0]\n    y = xs[0]\n    d = {0: y}\n    d |= {1: 2.0}\n    _ = d.get(1, 0.0)\n    return float(xs[0])\n", ["f"]),
            ("async def helper(x: float) -> float:\n    return x + 1.0\nasync def f() -> float:\n    return await helper(2.0)\n", ["helper", "f"]),
            ("def f() -> float:\n    async def helper(x: float) -> float:\n        return x + 1.0\n    async def inner() -> float:\n        return await helper(2.0)\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    d = {0: [float(i) for i in range(3)]}\n    _ = d.get(0)\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    a = [1.0, 2.0]\n    b = [*a, 3.0]\n    return sum(b)\n", ["f"]),
            ("def f() -> float:\n    y = 1.0 if sum(map(float, [1.0])) > 0 else 2.0\n    return y\n", ["f"]),
            ("def f() -> float:\n    xs = [1.0, 2.0, 3.0]\n    r = xs[len(sorted([1.0, 2.0])) - 1]\n    xs[len(sorted([1.0, 2.0])) - 1] = 4.0\n    xs[len(sorted([1.0, 2.0])) - 1] += 1.0\n    _ = sum(xs[0:len(sorted([1.0, 2.0]))])\n    del xs[len(sorted([1.0, 2.0])) - 1]\n    return r\n", ["f"]),
            ("def f() -> float:\n    s_obj = slice(0, 1)\n    xs = [1.0, 2.0]\n    return sum(xs[s_obj])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    arr = np.zeros(2)\n    d = {0: arr}\n    d |= {1: 2.0}\n    _ = d.get(1, 0.0)\n    return float(arr[0])\n", ["f"]),
            ("def f(c: bool) -> float:\n    d = ({0: 1.0} if c else {0: 2.0})\n    d |= {1: 3.0}\n    _ = d.get(1, 0.0)\n    return 1.0\n", ["f"]),
            ("def f() -> float:\n    st = {1.0}\n    st |= {2.0}\n    return sum(st)\n", ["f"]),
            ("async def even(n: int) -> float:\n    if n <= 0:\n        return 1.0\n    return await odd(n - 1)\nasync def odd(n: int) -> float:\n    if n <= 0:\n        return 0.0\n    return await even(n - 1)\nasync def f(n: int) -> float:\n    return float(await even(n))\n", ["f"]),
            ("async def helper(x: float) -> float:\n    return x + 1.0\nasync def f() -> float:\n    coro = helper(2.0)\n    return float(await coro)\n", ["f"]),
            ("def f(n: int) -> float:\n    def e(k):\n        if k <= 0:\n            return 1.0\n        return o(k - 1)\n    def o(k):\n        if k <= 0:\n            return 0.0\n        return e(k - 1)\n    return float(e(n))\n", ["f"]),
            ("\n".join(["def f(n: int) -> float:\n    def h0(k): return 1.0 if k <= 0 else h20(k - 1)"] + [f"    def h{i}(k): return h{i-1}(k)" for i in range(1, 21)] + ["    return float(h20(n))\n"]), ["f"]),
            ("\n".join(["def f(n: int) -> float:"] + [f"    def h{i}(k): return h{i-1}(k)" for i in range(20, 0, -1)] + ["    def h0(k): return 1.0 if k <= 0 else h20(k - 1)\n    return float(h20(n))\n"]), ["f"]),
            ("\n".join([f"def tf{i}(n: int) -> float:\n    return tf{i-1}(n)" for i in range(20, 0, -1)] + ["def tf0(n: int) -> float:\n    return 1.0 if n <= 0 else tf20(n - 1)\ndef f(n: int) -> float:\n    return float(tf20(n))\n"]), ["f"]),
            ("import numpy as np\ndef f() -> float:\n    acc = 0.0\n    acc += np.ones(3)\n    return float(acc.sum())\n", ["f"]),
            ("from typing import Optional\nimport numpy as np\ndef f(p: Optional[np.ndarray]) -> float:\n    if p is None:\n        return 0.0\n    q = p if p is not None else np.zeros(2)\n    return float(p[0]) + float(q[0])\n", ["f"]),
            ("import numpy as np\ndef f(xs: list[np.ndarray]) -> float:\n    tot = 0.0\n    for r in xs:\n        tot += float(np.sum(r))\n    return tot\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    rows = [np.ones(2) for _ in range(3)]\n    return float(np.sum(rows)) + float(np.sum(min(rows))) + float(np.sum(sorted(rows, key=np.sum)))\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    a = np.eye(3)\n    t1 = float(np.einsum('ii->', a))\n    t2 = float(np.einsum('ij,jk->ik', a, a, optimize=True).sum())\n    return t1 + t2 if np.allclose(t1, 3.0, rtol=1e-9, atol=1e-12, equal_nan=False) else 0.0\n", ["f"]),
            ("from numpy import zeros, einsum, allclose\ndef f() -> float:\n    a = zeros((2, 2))\n    t = float(einsum('ii->', a))\n    return t if allclose(t, 0.0, atol=1e-9) else 1.0\n", ["f"]),
            ("def f() -> float:\n    st = {1.0, 2.0, 3.0}\n    st -= {1.0}\n    st &= {2.0, 3.0}\n    st |= {4.0}\n    st ^= {2.0}\n    return float(sum(st))\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    tot = 0.0\n    for r in np.ones((2, 2)):\n        tot += float(r[0])\n    s1 = sum(i + j for i in range(3) for j in range(3))\n    s2 = sum(float(v) for row in np.ones((2, 2)) for v in row)\n    arr = np.zeros(2)\n    d = {'a': np.ones(2)}\n    d |= {'b': arr}\n    _ = d.get('b')\n    return tot + float(s1) + s2 + float(arr[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    a = np.float64(np.zeros(2))\n    return float(a[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    a = np.linalg.norm(np.zeros((2, 2)), axis=0)\n    return float(a[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    m = np.eye(2)\n    x: float = np.linalg.norm(m)\n    return float(x)\n", ["f"]),
            ("def f(x: float) -> float:\n    a0 = [x]\n" + "\n".join(f"    a{i} = a{i-1}" for i in range(1, 136)) + "\n    return float(a135[0])\n", ["f"]),
            ("import mpmath as mp\ndef f() -> float:\n    return float(mp.fsum([1.0, 2.0]))\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    g = np.linspace(0.0, 1.0, 4, endpoint=False)\n    return float(g[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    a = np.ones((2, 2))\n    return float(a.mean(axis=1)[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    a = np.triu(np.ones((2, 2)), k=1)\n    return float(a[0, 1])\n", ["f"]),
            ("import numpy as np\nfrom typing import Sequence\ndef sum_seq(xs: Sequence[float]) -> float:\n    tot = 0.0\n    for v in xs:\n        tot += float(v)\n    return float(tot)\ndef f() -> float:\n    return sum_seq(np.ones(4))\n", ["sum_seq", "f"]),
            ("from typing import Optional\ndef f(p: Optional[float], c: bool) -> float:\n    if p is None:\n        p = 1.0\n    if c:\n        p = 2.0\n    return float(p)\n", ["f"]),
            ("def f(x: float) -> float:\n    return float(x + " + " + ".join(["0.0"] * 75) + ")\n", ["f"]),
            # Fix 2 positive regressions: scalar-preserving methods & ndarray.reshape
            ("import numpy as np\ndef f() -> float:\n    return float(np.float64(2.0).tolist())\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    a = np.float64(2.0)\n    b = a.conj().copy().transpose().clip(0.0, 1.5)\n    return float(b.conjugate())\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    c = np.complex128(1.0 + 2.0j).conjugate().copy()\n    return float(c.real)\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    a = np.ones((2, 2)).reshape(4)\n    return float(a[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    a = np.float64(2.0).clip(0.0, None)\n    b = np.float64(2.0).clip(min=0.0, max=1.5)\n    return float(a + b)\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    return float(sum(map(lambda y: float(y), [np.float64(2.0).tolist(), np.float64(2.0).conj().copy().transpose().clip(0.0, 1.5)])))\n", ["f"]),
            # Fix 4 positive regressions: norm('fro'/'nuc'/None), empty array/sum, legendre, linspace positional retstep/dtype
            ("import numpy as np\ndef f() -> float:\n    a = np.ones((2, 2))\n    return float(np.linalg.norm(a, \"fro\") + np.linalg.norm(a, ord=\"nuc\") + np.linalg.norm(a, None, None))\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    a = np.array([])\n    return float(np.sum([]) + len(a))\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    x, w = np.polynomial.legendre.leggauss(4)\n    y = np.polynomial.legendre.legval(0.5, [1.0, 2.0])\n    d = np.polynomial.legendre.legder([1.0, 2.0, 3.0])\n    i = np.polynomial.legendre.legint([1.0, 2.0])\n    return float(np.sum(x * w) + float(y) + np.sum(d) + np.sum(i))\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    t, step = np.linspace(0.0, 1.0, 5, True, True)\n    u = np.linspace(0.0, 1.0, 5, True, False, np.float64)\n    v = np.linspace(0.0, 1.0, 5, True, False, None)\n    return float(step + np.sum(t) + np.sum(u) + np.sum(v))\n", ["f"]),
            # Parameter-widening + scalar-array arithmetic non-smearing positive regressions
            ("import numpy as np\ndef abel_like(x: float) -> float:\n    return float(x) * 2.0\ndef f() -> float:\n    arr = np.linspace(0.0, 1.0, 5)\n    vals = [abel_like(xv) for xv in arr]\n    return float(vals[0])\n", ["abel_like", "f"]),
            ("import numpy as np\ndef eval_tbl(N: int, xs: np.ndarray) -> np.ndarray:\n    P = np.zeros((N, len(xs)), dtype=float)\n    for n in range(N):\n        P[n, :] = 1.0 - xs\n    return P\ndef f(N: int) -> float:\n    rows = np.arange(1, N + 4)\n    cols = rows - 1\n    valid = cols < N\n    tbl = eval_tbl(N, np.ones(2))\n    return float(np.sum(tbl) + np.sum(valid))\n", ["eval_tbl", "f"]),
            ("import numpy as np\ndef f() -> float:\n    return float(np.float64(2.0).transpose(()))\n", ["f"]),
            # Rule 1/2/3 & Defense-in-Depth positive regressions (enclosing nested helpers, sibling widening, global shadowing, slices, unannotated top helper)
            ("def f(xs: list[float]) -> float:\n    def h2(vs):\n        return float(vs[0])\n    def h1(ys):\n        return h2(ys)\n    return h1(xs)\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    def h2(u):\n        return u\n    def h1(v):\n        return h2(v)\n    arr = h1(np.float64(2.0).reshape(1))\n    return float(arr.reshape(()))\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    def abel_like(x: float) -> float:\n        return float(x) * 2.0\n    arr = np.linspace(0.0, 1.0, 5)\n    vals = [abel_like(xv) for xv in arr]\n    return float(vals[0])\n", ["f"]),
            ("def f() -> float:\n    def h(v):\n        return float(v[0])\n    g = lambda ys: h(ys)\n    return g([1.0, 2.0])\n", ["f"]),
            ("import numpy as np\nTOP_B = np.zeros(1)\ndef f(TOP_B: float) -> float:\n    return TOP_B * 2.0\n", ["f"]),
            ("import numpy as np\nTOP_B = np.zeros(1)\ndef f() -> float:\n    TOP_B = 2.0\n    return TOP_B\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    arr = np.zeros(4)\n    arr[0:2] = [1.0, 2.0]\n    return float(arr[0])\n", ["f"]),
            ("import numpy as np\ndef id_u(z):\n    return z\ndef z_entry() -> float:\n    b = id_u(np.zeros(2))\n    b[0] = 3.0\n    return float(b[0])\n", ["id_u", "z_entry"]),
            # Reviewer positive regressions: nested helper calling pure top, shadowed mut top, nested map(id_s), forward-ref chains, mutual recursion, multi-arg map
            ("def clean_top(v: float) -> float:\n    return v * 2.0\ndef f() -> float:\n    def helper(v: float) -> float:\n        return clean_top(v)\n    return float(sum(map(helper, [1.0, 2.0])))\n", ["clean_top", "f"]),
            ("import numpy as np\ndef mut_top(x):\n    x[0] = 1.0\ndef f() -> float:\n    def mut_top(v: float) -> float:\n        return float(v) * 2.0\n    def inner() -> float:\n        def helper(v: float) -> float:\n            return mut_top(v)\n        return float(sum(map(helper, [1.0, 2.0])))\n    return inner()\n", ["mut_top", "f"]),
            ("import numpy as np\ndef comb(arr, s: float) -> float:\n    return float(arr[0]) + s\ndef f() -> float:\n    a = np.ones(2)\n    return float(sum(map(comb, [a, a], [1.0, 2.0])))\n", ["comb", "f"]),
            ("def f() -> float:\n    xs = list(map(lambda y: y, [[1.0], [2.0]]))\n    return float(xs[0][0]) + float(sum(map(lambda y: y[0], [[1.0], [2.0]])))\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    def id_s(x):\n        return x\n    arr = list(map(id_s, [np.zeros(1)]))[0]\n    xs = list(map(id_s, [1.0, 2.0]))\n    return float(arr[0]) + float(xs[0])\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    def h1(v):\n        return h2(v)\n    def h2(u):\n        return h3(u)\n    def h3(z):\n        return z\n    arr = h1(np.float64(2.0).reshape(1))\n    return float(arr.reshape(()))\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    g = lambda v: h(v)\n    def h(u):\n        return u\n    arr = g(np.float64(2.0).reshape(1))\n    return float(arr.reshape(()))\n", ["f"]),
            ("import numpy as np\ndef f() -> float:\n    def h1(u, n):\n        if n <= 0:\n            return h2(u, n)\n        return h1(u, n - 1)\n    def h2(u, n):\n        if n <= 0:\n            return u\n        return h1(u, n - 1)\n    arr = h1(np.float64(2.0).reshape(1), 2)\n    return float(arr.reshape(()))\n", ["f"]),
            ("import numpy as np\ndef h1(u, n):\n    if n <= 0:\n        return h2(u, n)\n    return h1(u, n - 1)\ndef h2(u, n):\n    if n <= 0:\n        return u\n    return h1(u, n - 1)\ndef f() -> float:\n    arr = h1(np.float64(2.0).reshape(1), 2)\n    return float(arr.reshape(()))\n", ["h1", "h2", "f"]),
            ("import numpy as np\ndef g() -> float:\n    return float(h2(1.0))\ndef h1(v):\n    return h0(v)\ndef h0(z):\n    return z\ndef h2(u):\n    return u\ndef f() -> float:\n    arr = h2(h1(np.float64(2.0).reshape(1)))\n    return float(arr.reshape(()))\n", ["g", "h1", "h0", "h2", "f"]),
            ("import mpmath as mp\ndef f() -> float:\n    return float(mp.mpf('inf'))\n", ["f"]),
            ("import mpmath as mp\ndef f() -> float:\n    return float(mp.mpf('1.25')) + float(mp.mpc('1.25', '-0.5').real)\n", ["f"]),
            ("def f() -> float:\n    return float(next(iter([1.0, 2.0])))\n", ["f"]),
            ("def id_s(x):\n    return x\ndef f() -> float:\n    xs = list(map(id_s, [[1.0]]))\n    return float(xs[0][0])\n", ["id_s", "f"]),
            ("def two(x: float, y: float = 2.0) -> float:\n    return x + y\ndef f() -> float:\n    return float(sum(map(two, [1.0, 2.0])))\n", ["two", "f"]),
            ("def f() -> float:\n    xs = [1.0, -2.0]\n    xs.sort(key=lambda x: (abs(x), x))\n    return float(xs[0])\n", ["f"]),
            ("def pred(x: float):\n    return None if x < 0 else x\ndef f() -> float:\n    return float(sum(filter(pred, [-1.0, 2.0])))\n", ["pred", "f"]),
            ("def f() -> float:\n    return float(sum(map(pow, [1.0, 2.0], [2.0, 3.0])))\n", ["f"]),
        ):
            pos_res = audit_source_ast_prime_free(pos_code, entry_names=pos_entries)
            self.assertTrue(pos_res["passed"], f"Clean parity snippet failed: {pos_res['violations']}")
            self.assertEqual(pos_res["violations"], [])
        for snippet, entry in bad_snippets:
            with self.assertRaises(AssertionError, msg=f"AST firewall failed to catch:\n{snippet}") as ctx:
                audit_source_ast_prime_free(snippet, entry_names=entry)
            self.assertNotIn(
                "unvisited AST node",
                str(ctx.exception),
                msg=f"Structural backstop saw unvisited node on:\n{snippet}\n{ctx.exception}",
            )
            if ":=" in snippet and "run_p" not in snippet:
                self.assertIn(
                    "NamedExpr",
                    str(ctx.exception),
                    msg=f"Expected explicit NamedExpr violation on:\n{snippet}\n{ctx.exception}",
                )
        huge_env = {"e": 10**5000}
        for expr_src in (
            "str(e)",
            "repr(e)",
            "ascii(e)",
            'f"{e!s}"',
            'f"{e:.2f}"',
            'format(e, ".2f")',
            '"{:.2f}".format(e)',
            '"%.2f" % e',
            'f"{1:999999999d}"',
            '"%999999999d" % 1',
            '"{:999999999d}".format(1)',
            '"{0:{w[0]}}".format(1, w=[200000000])',
            '"{0:{w[0]}}".format(1, w=[9999999999])',
            '",".join(["a" * 200000, "a" * 200000])',
        ):
            t_cf0 = time.monotonic()
            node = ast.parse(expr_src, mode="eval").body
            self.assertIs(
                _eval_const_expr_raw(node, const_env=huge_env),
                _CONST_LIMIT_FAIL,
                msg=f"Expected _CONST_LIMIT_FAIL on {expr_src}",
            )
            self.assertLess(time.monotonic() - t_cf0, 0.2, msg=f"Constant-folder DoS latency too high on {expr_src}")
        clean_raise_code = "def f(n: int) -> float:\n    if n < 0:\n        raise ValueError(f'bad n={n}')\n    if n > 100:\n        raise ValueError('bad n=%d' % n)\n    return float(n)\n"
        clean_res = audit_source_ast_prime_free(clean_raise_code, entry_names=["f"])
        self.assertTrue(clean_res["passed"])
        with self.assertRaises(ValueError):
            audit_source_ast_prime_free("def f():\n    return 1\n", entry_names=["missing_fn"])

    def test_03_system_a_smooth_wu_sprung_no_go_vs_fractal(self) -> None:
        bs = verify_bohr_sommerfeld_smooth([15.0, 40.0, 100.0, 200.0])
        self.assertLess(bs["max_abs_err"], 1e-5)

        sch = solve_smooth_wu_sprung_schrodinger(n_basis_half=240, half_width=18.0, n_eigs=80)
        self.assertLess(sch["wkb_half_integer_rms"], 0.05)

        zeros_80 = get_riemann_zeros_oracle(n_zeros=80, dps=25)
        tau_grid = np.array([math.log(2.0), math.log(3.0), math.log(5.0), math.log(7.0)], dtype=float)
        tr_sm = compute_smooth_gaussian_trace_spectrum(sch["eigenvalues"], tau_grid)
        tr_zr = compute_smooth_gaussian_trace_spectrum(zeros_80, tau_grid)
        # Smooth potential kills prime-orbit peaks at ln(2), ln(3), ln(5), ln(7), whereas zeta zeros spike cleanly
        self.assertLess(float(tr_sm["trace_abs"][0]), 1e-4)
        self.assertLess(float(np.max(tr_sm["trace_abs"])), 0.02)
        self.assertGreater(float(tr_zr["trace_abs"][0]), 0.10)  # peak at ln(2)
        self.assertGreater(float(tr_zr["trace_abs"][1]), 0.06)  # peak at ln(3)
        for i in range(4):
            self.assertGreater(float(tr_zr["trace_abs"][i] / max(tr_sm["trace_abs"][i], 1e-12)), 20.0)

        # Fractal Wu-Sprung inverse potential required to reproduce Riemann zeros
        ws = reconstruct_wu_sprung_oscillatory_potential_oracle(
            n_zeros_match=48, n_basis_half=180, half_width=15.0, n_iters=32
        )
        self.assertLess(ws["final_eigenvalue_rms"], 1e-3)
        frac = ws["fractal_analysis"]
        self.assertGreater(frac["box_dim"], 1.30)
        self.assertGreater(frac["variation_dim_2_minus_H"], 1.30)

    def test_04_system_b_bbm_and_bellissard_obstructions(self) -> None:
        bell = verify_bellissard_diagnostics_suite(n_list=(12, 18, 24, 32, 42))
        self.assertEqual(bell["deficiency_indices"], (1, 0))
        self.assertLess(bell["deficiency_adjoint_residual"], 1e-12)

        rows = bell["scaling"]
        cond_s_list = [r["cond_S"] for r in rows]
        cond_d_list = [r["cond_Delta"] for r in rows]
        eig_cond_list = [r["eigvec_cond_H_bbm"] for r in rows]
        # Strict condition-number & non-normality blowup with basis size N
        for a_val, b_val in zip(cond_s_list[:-1], cond_s_list[1:]):
            self.assertGreater(b_val, a_val)
        for a_val, b_val in zip(cond_d_list[:-1], cond_d_list[1:]):
            self.assertGreater(b_val, a_val)
        for a_val, b_val in zip(eig_cond_list[:-1], eig_cond_list[1:]):
            self.assertGreater(b_val, a_val)

        last = rows[-1]
        self.assertLess(last["isometry_interior_err"], 1e-6)
        self.assertGreater(last["coisometry_defect_norm"], 0.99)
        self.assertLess(last["S_star_on_L2_01_norm"], 0.15)
        self.assertGreater(last["non_normality_ratio"], 20.0)

        # Hurwitz zeta boundary check & L^2(0, infinity) blowup along Re(z) = 1/2
        hur = verify_bellissard_hurwitz_divergence_oracle(
            R_grid=(5.0, 10.0, 25.0, 100.0, 250.0, 500.0), dps=28
        )
        self.assertLess(hur["bc_abs_at_zero"], 1e-12)
        self.assertLess(hur["max_shift_identity_err"], 1e-12)
        self.assertGreater(hur["l2_sq_crit"][-1], 500.0)
        self.assertLess(hur["l2_sq_conv"][-1], 1.0)
        self.assertGreater(hur["crit_growth_slope_R"], 1.75)

    def test_05_system_c_multichannel_seesaw_and_nonuniform_q_nodes(self) -> None:
        toy = build_multichannel_seesaw_toy(n_modes=18, n_channels=4)
        self.assertTrue(toy["all_nonneg"])
        self.assertGreaterEqual(toy["min_eig"], -1e-13)
        self.assertGreater(toy["max_eig"], toy["min_eig"])

        triad = summarize_minimal_emergence_triad()
        self.assertEqual(len(triad), 5)
        reproducing = [row for row in triad if row["reproduces_riemann_zeros"]]
        for row in reproducing:
            self.assertTrue(row["has_xp_dilation"] and row["has_Z_lattice"] and row["has_positive_seesaw"])

        # Verify variable-width non-uniform rational q_nodes constructor and interval enclosure
        q_cusp = make_cusp_adapted_rational_q_nodes(a=1.15, eps=0.01, n_interior_base=64)
        self.assertEqual(q_cusp[0], Fraction(0, 1))
        self.assertEqual(q_cusp[-1], Fraction(1, 1))
        for q0, q1 in zip(q_cusp[:-1], q_cusp[1:]):
            self.assertGreater(q1, q0)

        # Check symmetry and enclosure vs 2D Gauss-Legendre on smooth cell pair
        q_small = [Fraction(0, 1), Fraction(1, 5), Fraction(3, 5), Fraction(7, 10), Fraction(1, 1)]
        _, _, H_nu, H_mid, H_rad = assemble_nonuniform_galerkin_iv(
            a=1.15, omega=0.35, eps=0.01, q_nodes=q_small, poly_deg=2, dps=32
        )
        self.assertTrue(np.allclose(H_mid, H_mid.T, atol=1e-14))

        with mp.workdps(32):
            mp.iv.dps = 32
            L_mp = mp.log(mp.mpf("1.15"))
            params = make_iv_kernel_params("0.35", 4)
            gl16_x, gl16_w = np.polynomial.legendre.leggauss(16)
            u_pts = [0.5 * (float(x) + 1.0) for x in gl16_x]
            w_pts = [0.5 * float(w) for w in gl16_w]

            def _leg(deg: int, u: float) -> float:
                if deg == 0:
                    return 1.0
                if deg == 1:
                    return math.sqrt(3.0) * (2.0 * u - 1.0)
                return math.sqrt(5.0) * (6.0 * u * u - 6.0 * u + 1.0)

            # Cell (2, 3) has dq_2 = 2/5 -> 1/10 (neq dq_3 = 3/10) and s in [0.6L, 1.4L] > eps=0.01 (smooth!)
            t2_a = (2 * mp.mpf(q_small[2].numerator) / q_small[2].denominator - 1) * L_mp
            t2_b = (2 * mp.mpf(q_small[3].numerator) / q_small[3].denominator - 1) * L_mp
            t3_a = t2_b
            t3_b = (2 * mp.mpf(q_small[4].numerator) / q_small[4].denominator - 1) * L_mp
            h2 = float(t2_b - t2_a)
            h3 = float(t3_b - t3_a)
            t2_a_f, t3_a_f = float(t2_a), float(t3_a)
            scale_f = math.sqrt(h2 * h3)
            k_grid = np.zeros((16, 16), dtype=float)
            for ia, ua in enumerate(u_pts):
                for ib, ub in enumerate(u_pts):
                    s_iv = mp.iv.mpf(t2_a_f + h2 * ua + t3_a_f + h3 * ub)
                    kv = params.c_norm_iv[0] * g_tilde_jet2(s_iv, params, need_derivs=False)[0]
                    k_grid[ia, ib] = float(mp.mpf("0.5") * (mp.mpf(kv.a) + mp.mpf(kv.b)))

            for alpha in range(3):
                pa = np.array([_leg(alpha, ua) for ua in u_pts])
                for beta in range(3):
                    pb = np.array([_leg(beta, ub) for ub in u_pts])
                    gl_val = scale_f * float(
                        np.sum(np.outer(np.asarray(w_pts) * pa, np.asarray(w_pts) * pb) * k_grid)
                    )
                    iv_entry = H_nu[2 * 3 + alpha][3 * 3 + beta]
                    rad_entry = float(H_rad[2 * 3 + alpha, 3 * 3 + beta])
                    self.assertLessEqual(float(iv_entry.a) - 1e-13, gl_val)
                    self.assertGreaterEqual(float(iv_entry.b) + 1e-13, gl_val)
                    self.assertLess(rad_entry, 5e-3)
                    self.assertLessEqual(abs(float(H_mid[2 * 3 + alpha, 3 * 3 + beta]) - gl_val), rad_entry + 1e-13)
                    self.assertAlmostEqual(
                        float(H_mid[0 * 3 + alpha, 1 * 3 + beta]),
                        float(H_mid[1 * 3 + beta, 0 * 3 + alpha]),
                        places=13,
                    )

        # Direct 2D mp.quad cross-check on BOTH cusp-straddling (0, 3) and smooth non-uniform (2, 3) cells
        with mp.workdps(16):
            w_m = mp.mpf("0.35")
            L_m = mp.log(mp.mpf("1.15"))
            eps_m = mp.mpf("0.01")
            pref_m = 2 * (mp.pi ** w_m) / mp.gamma(w_m)
            t_m = [(2 * mp.mpf(q.numerator) / q.denominator - 1) * L_m for q in q_small]

            def _gt_m(sig: mp.mpf) -> mp.mpf:
                z = mp.exp(-2 * sig)
                omz = -mp.expm1(-2 * sig)
                return pref_m * (
                    mp.exp(-(mp.mpf("2.5") - w_m) * sig) * (omz ** (w_m - 1))
                    - w_m * mp.exp((mp.mpf("0.5") - w_m) * sig) * mp.betainc(mp.mpf("1.5") - w_m, w_m, z, 1)
                )

            fe_m = _gt_m(eps_m)

            def _kap_m(s: mp.mpf) -> mp.mpf:
                if s <= 0 or s >= 2 * L_m:
                    return mp.mpf(0)
                if s < eps_m:
                    u = s / eps_m
                    return (2 * u - u * u) * fe_m
                return _gt_m(s)

            def _p_hat_m(deg: int, u: mp.mpf) -> mp.mpf:
                if deg == 0:
                    return mp.mpf(1)
                if deg == 1:
                    return mp.sqrt(3) * (2 * u - 1)
                return mp.sqrt(5) * (6 * u * u - 6 * u + 1)

            s_bps = [mp.mpf(0), eps_m, 2 * L_m]
            for j, k, pairs in ((0, 3, ((0, 0), (0, 2), (1, 1), (2, 2))), (2, 3, ((0, 1), (1, 2), (2, 0)))):
                hj = t_m[j + 1] - t_m[j]
                hk = t_m[k + 1] - t_m[k]
                bps_t2 = [t_m[k], t_m[k + 1]]
                for tv in (t_m[j], t_m[j + 1]):
                    for s_bp in s_bps:
                        if t_m[k] < s_bp - tv < t_m[k + 1]:
                            bps_t2.append(s_bp - tv)
                bps_t2 = sorted(set(bps_t2))
                for ai, bi in pairs:
                    def _inner_t1(t2: mp.mpf, a_idx: int = ai) -> mp.mpf:
                        bps_t1 = sorted(
                            set([t_m[j], t_m[j + 1]] + [s_bp - t2 for s_bp in s_bps if t_m[j] < s_bp - t2 < t_m[j + 1]])
                        )
                        return mp.quad(
                            lambda t1: _kap_m(t1 + t2) * _p_hat_m(a_idx, (t1 - t_m[j]) / hj) / mp.sqrt(hj),
                            bps_t1,
                            maxdegree=3,
                        )

                    q_val = float(
                        mp.quad(
                            lambda t2, b_idx=bi: _inner_t1(t2) * _p_hat_m(b_idx, (t2 - t_m[k]) / hk) / mp.sqrt(hk),
                            bps_t2,
                            maxdegree=3,
                        )
                    )
                    iv_e = H_nu[j * 3 + ai][k * 3 + bi]
                    self.assertLessEqual(float(iv_e.a) - 1e-10, q_val)
                    self.assertGreaterEqual(float(iv_e.b) + 1e-10, q_val)

        cert_nu = certify_suzuki_contraction_nonuniform_iv(
            a=1.15, omega=0.35, eps=0.01, q_nodes=q_cusp, poly_deg=2, dps=32
        )
        self.assertTrue(cert_nu.is_certified_lt_one)
        self.assertLess(cert_nu.op_norm_upper_iv, 1.0)

        # Uniform vs non-uniform rational mesh interval overlap & tight midpoint agreement
        q_unif = [Fraction(i, 6) for i in range(7)]
        H_unif = build_galerkin_matrix_iv(a=1.15, omega=0.35, eps=0.01, n_cells=6, poly_deg=2, dps=35)
        _, _, H_nu_unif, _, _ = assemble_nonuniform_galerkin_iv(
            a=1.15, omega=0.35, eps=0.01, q_nodes=q_unif, poly_deg=2, dps=35
        )
        max_mid_diff = 0.0
        for r_i in range(len(H_unif)):
            for c_i in range(len(H_unif)):
                u_iv = H_unif[r_i][c_i]
                nu_iv = H_nu_unif[r_i][c_i]
                self.assertLessEqual(
                    mp.mpf(u_iv.a),
                    mp.mpf(nu_iv.b),
                    msg=f"Uniform vs non-uniform interval disjoint at ({r_i}, {c_i})",
                )
                self.assertLessEqual(
                    mp.mpf(nu_iv.a),
                    mp.mpf(u_iv.b),
                    msg=f"Uniform vs non-uniform interval disjoint at ({r_i}, {c_i})",
                )
                u_mid = 0.5 * (float(u_iv.a) + float(u_iv.b))
                nu_mid = 0.5 * (float(nu_iv.a) + float(nu_iv.b))
                max_mid_diff = max(max_mid_diff, abs(u_mid - nu_mid))
        self.assertLess(max_mid_diff, 1e-11)

    def test_06_unconditional_a135_block_schur_cap_under_runtime_zeta_poison(self) -> None:
        orig_zeta = mp.zeta
        orig_zetazero = mp.zetazero
        orig_iv_zeta = mp.iv.zeta

        def _poison(*_args, **_kwargs):
            raise RuntimeError("RH-FREE VIOLATION: mp.zeta / mp.zetazero invoked inside CAP!")

        try:
            mp.zeta = _poison
            mp.zetazero = _poison
            mp.iv.zeta = _poison

            # Independent pure-mp.iv Cholesky cross-check for poly_deg=3 Block-Schur assembly at a=1.05
            with mp.workdps(35):
                mp.iv.dps = 35
                _, _, _, _, bm_chk, br_chk = _assemble_galerkin_blocks_fast_iv(
                    1.05, 0.35, 0.005, 12, 3, 35, "quad"
                )
            d_c = 4
            m_chk = 12 * d_c
            H_chk_iv = [[mp.iv.mpf(0)] * m_chk for _ in range(m_chk)]
            for jc in range(12):
                for kc in range(12):
                    for a_i in range(d_c):
                        for b_i in range(d_c):
                            mid_v = bm_chk[jc + kc, a_i, b_i]
                            rad_v = br_chk[jc + kc, a_i, b_i]
                            H_chk_iv[jc * d_c + a_i][kc * d_c + b_i] = mp.iv.mpf([mid_v - rad_v, mid_v + rad_v])
            c_chk = certify_suzuki_contraction_block_schur_iv(
                a=1.05, omega=0.35, eps=0.005, n_cells=12, poly_deg=3, dps=35, ramp_mode="quad"
            )
            self.assertTrue(
                verify_symm_op_norm_cholesky_iv(H_chk_iv, mp.iv.mpf(str(c_chk.galerkin_op_norm_iv[1] + 1e-12)))
            )
            self.assertFalse(
                verify_symm_op_norm_cholesky_iv(H_chk_iv, mp.iv.mpf(str(c_chk.galerkin_op_norm_iv[1] - 0.02)))
            )

            # Edge-case coverage: taylor2 discontinuous ramp and poly_deg=1 Block-Schur under zeta poisoning
            c_t2 = certify_suzuki_contraction_block_schur_iv(
                a=1.15, omega=0.35, eps=0.01, n_cells=12, poly_deg=2, dps=35, ramp_mode="taylor2"
            )
            self.assertTrue(c_t2.is_certified_lt_one and c_t2.empirical_consistent)
            c_d1 = certify_suzuki_contraction_block_schur_iv(
                a=1.15, omega=0.35, eps=0.01, n_cells=12, poly_deg=1, dps=35, ramp_mode="quad"
            )
            self.assertTrue(c_d1.is_certified_lt_one and c_d1.empirical_consistent)

            # Non-dyadic & non-midpoint _shift_leg_moments_on_subpanel interval hygiene check
            with mp.workdps(35):
                mp.iv.dps = 35
                def _p_hat_exact(deg: int, u: mp.mpf) -> mp.mpf:
                    if deg == 0:
                        return mp.mpf(1)
                    if deg == 1:
                        return mp.sqrt(3) * (2 * u - 1)
                    if deg == 2:
                        return mp.sqrt(5) * (6 * u * u - 6 * u + 1)
                    return mp.sqrt(7) * (((20 * u - 30) * u + 12) * u - 1)

                for n_sub_nd, u_mid_custom in ((3, None), (5, mp.mpf("0.17")), (7, mp.mpf("0.83"))):
                    ua_m = mp.mpf(1) / n_sub_nd
                    ub_m = mp.mpf(2) / n_sub_nd
                    um_m = mp.mpf("0.5") * (ua_m + ub_m) if u_mid_custom is None else u_mid_custom
                    ua_iv = mp.iv.mpf(1) / n_sub_nd
                    ub_iv = mp.iv.mpf(2) / n_sub_nd
                    um_iv = mp.iv.mpf("0.5") * (ua_iv + ub_iv) if u_mid_custom is None else mp.iv.mpf(str(u_mid_custom))
                    for alpha in range(4):
                        i0_iv, i1_iv, iabs_iv = _shift_leg_moments_on_subpanel(alpha, ua_iv, ub_iv, um_iv)
                        i0_ref = mp.quad(lambda u, d_i=alpha: _p_hat_exact(d_i, u), [ua_m, ub_m])
                        i1_ref = mp.quad(lambda u, d_i=alpha: (u - um_m) * _p_hat_exact(d_i, u), [ua_m, ub_m])
                        self.assertLessEqual(mp.mpf(i0_iv.a), i0_ref)
                        self.assertGreaterEqual(mp.mpf(i0_iv.b), i0_ref)
                        self.assertLessEqual(mp.mpf(i1_iv.a), i1_ref)
                        self.assertGreaterEqual(mp.mpf(i1_iv.b), i1_ref)
                        self.assertGreaterEqual(mp.mpf(iabs_iv.b), abs(i0_ref))
                        self.assertLess(float(i1_iv.b - i1_iv.a), 1e-28)

            # Direct interval-hygiene check on _enclose_left_proj_hs_sq_block_iv:
            #   (a) smooth near-bp taylor2 remainder fallback (m=13: s0 > eps, s1 < 2L, not straddling bps)
            #   (b) straddling 2L boundary (m=22 at true 2*ln(1.15), AND widened two_L_iv where two_L.a <= s1.b < two_L.b)
            with mp.workdps(35):
                mp.iv.dps = 35
                a_t = mp.iv.mpf("1.15")
                two_L_t = 2 * mp.iv.log(a_t)
                eps_t = mp.iv.mpf("0.01")
                nc_t = 12
                h_t = two_L_t / nc_t
                params_t = make_iv_kernel_params("0.35", 3)
                fj2_t = [_jet2_scale(params_t.c_norm_iv[n - 1], g_tilde_jet2(eps_t, params_t, need_derivs=True)) for n in range(1, 4)]
                feps_t = [fj[0] for fj in fj2_t]
                bps_t = []
                for n in range(1, 4):
                    bps_t.append(params_t.ln_n_iv[n - 1])
                    bps_t.append(params_t.ln_n_iv[n - 1] + eps_t)

                # (a) m=13 hits the smooth near-bp taylor2 2D subbox fallback
                s0_13 = -two_L_t + 13 * h_t
                s1_13 = s0_13 + 2 * h_t
                hq_13_iv = _enclose_left_proj_hs_sq_block_iv(
                    s0_13, s1_13, h_t, two_L_t, 3, bps_t, 3, eps_t, feps_t, params_t, f_jet2_eps_list=fj2_t
                )

                # (b) m=22 straddles true 2L boundary, and m=21 against widened two_L straddling s1.b
                s0_22 = -two_L_t + 22 * h_t
                s1_22 = s0_22 + 2 * h_t
                hq_22_iv = _enclose_left_proj_hs_sq_block_iv(
                    s0_22, s1_22, h_t, two_L_t, 3, bps_t, 3, eps_t, feps_t, params_t, f_jet2_eps_list=fj2_t
                )

                s0_21 = -two_L_t + 21 * h_t
                s1_21 = s0_21 + 2 * h_t
                two_L_wide = mp.iv.mpf([mp.mpf(s1_21.b) - mp.mpf("0.003"), mp.mpf(s1_21.b) + mp.mpf("0.005")])
                hq_21_wide_iv = _enclose_left_proj_hs_sq_block_iv(
                    s0_21, s1_21, h_t, two_L_wide, 3, bps_t, 3, eps_t, feps_t, params_t, f_jet2_eps_list=fj2_t
                )

            f0_e = mp.mpf("0.5") * (mp.mpf(fj2_t[0][0].a) + mp.mpf(fj2_t[0][0].b))
            f1_e = mp.mpf("0.5") * (mp.mpf(fj2_t[0][1].a) + mp.mpf(fj2_t[0][1].b))
            f2_e = mp.mpf("0.5") * (mp.mpf(fj2_t[0][2].a) + mp.mpf(fj2_t[0][2].b))

            with mp.workdps(18):
                w_m = mp.mpf("0.35")
                L_m = mp.log(mp.mpf("1.15"))
                two_L_m = 2 * L_m
                eps_m = mp.mpf("0.01")
                h_m = two_L_m / 12
                pref_m = 2 * (mp.pi ** w_m) / mp.gamma(w_m)

                def _gt_m(sig: mp.mpf) -> mp.mpf:
                    z = mp.exp(-2 * sig)
                    omz = -mp.expm1(-2 * sig)
                    return pref_m * (
                        mp.exp(-(mp.mpf("2.5") - w_m) * sig) * (omz ** (w_m - 1))
                        - w_m * mp.exp((mp.mpf("0.5") - w_m) * sig) * mp.betainc(mp.mpf("1.5") - w_m, w_m, z, 1)
                    )

                def _kap_t2(s: mp.mpf, lim_2L: mp.mpf) -> mp.mpf:
                    if s <= 0 or s >= lim_2L:
                        return mp.mpf(0)
                    if s < eps_m:
                        d_e = s - eps_m
                        return f0_e + f1_e * d_e + f2_e * d_e * d_e
                    return _gt_m(s)

                def _p_hat_m(deg: int, u: mp.mpf) -> mp.mpf:
                    if deg == 0:
                        return mp.mpf(1)
                    if deg == 1:
                        return mp.sqrt(3) * (2 * u - 1)
                    return mp.sqrt(5) * (6 * u * u - 6 * u + 1)

                def _hq_quad_m(m_idx: int, lim_2L: mp.mpf) -> float:
                    s0_m = -two_L_m + m_idx * h_m
                    tot = mp.mpf(0)
                    for alpha in range(3):
                        def _f_u2(u2: mp.mpf, a_i: int = alpha) -> mp.mpf:
                            sa = s0_m + h_m * u2
                            bps_u1 = [mp.mpf(0), mp.mpf(1)]
                            for bp_s in (mp.mpf(0), eps_m, lim_2L):
                                u_bp = (bp_s - sa) / h_m
                                if 0 < u_bp < 1:
                                    bps_u1.append(u_bp)
                            bps_u1 = sorted(set(bps_u1))
                            val = mp.sqrt(h_m) * mp.quad(
                                lambda u1: _kap_t2(sa + h_m * u1, lim_2L) * _p_hat_m(a_i, u1),
                                bps_u1,
                                maxdegree=3,
                            )
                            return val * val
                        bps_u2 = sorted(set([mp.mpf(0), mp.mpf(1)] + [
                            pt for pt in (
                                (lim_2L - s0_m) / h_m - 1,
                                (lim_2L - s0_m) / h_m,
                            )
                            if 0 < pt < 1
                        ]))
                        tot += mp.quad(_f_u2, bps_u2, maxdegree=3)
                    return float(h_m * tot)

                q_13 = _hq_quad_m(13, two_L_m)
                q_22 = _hq_quad_m(22, two_L_m)
                q_21_wide = _hq_quad_m(21, mp.mpf(s1_21.b) - mp.mpf("0.0025"))
                q_21_edge_a = _hq_quad_m(21, mp.mpf(two_L_wide.a))
                q_21_edge_b = _hq_quad_m(21, mp.mpf(two_L_wide.b))
                self.assertLessEqual(float(hq_13_iv.a) - 1e-12, q_13)
                self.assertGreaterEqual(float(hq_13_iv.b) + 1e-12, q_13)
                self.assertLessEqual(float(hq_22_iv.a) - 1e-12, q_22)
                self.assertGreaterEqual(float(hq_22_iv.b) + 1e-12, q_22)
                for q_w in (q_21_wide, q_21_edge_a, q_21_edge_b):
                    self.assertLessEqual(float(hq_21_wide_iv.a) - 1e-12, q_w)
                    self.assertGreaterEqual(float(hq_21_wide_iv.b) + 1e-12, q_w)

            c35 = certify_suzuki_contraction_block_schur_iv(
                a=1.35, omega=0.35, eps=0.00038, n_cells=550, poly_deg=2, dps=35, ramp_mode="quad"
            )
            self.assertTrue(c35.is_certified_lt_one)
            self.assertLess(c35.op_norm_upper_iv, 1.0)
            self.assertGreater(c35.margin_below_one_iv, 0.0)
            self.assertTrue(c35.empirical_consistent)

            c25 = certify_suzuki_contraction_block_schur_iv(
                a=1.35, omega=0.25, eps=0.00013, n_cells=1440, poly_deg=3, dps=35, ramp_mode="quad"
            )
            self.assertTrue(c25.is_certified_lt_one)
            self.assertLess(c25.op_norm_upper_iv, 1.0)
            self.assertGreater(c25.margin_below_one_iv, 0.0)
            self.assertTrue(c25.empirical_consistent)
        finally:
            mp.zeta = orig_zeta
            mp.zetazero = orig_zetazero
            mp.iv.zeta = orig_iv_zeta


if __name__ == "__main__":
    unittest.main(verbosity=2)
