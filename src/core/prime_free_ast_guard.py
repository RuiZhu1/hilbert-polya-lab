"""
Shared, Construction-Tight Prime-Free AST Firewall (`prime_free_ast_guard.py`)
=============================================================================

Unified static AST verification engine shared by:
  - `src/core/local_origin_and_nogo.py` (`audit_source_ast_prime_free`,
    `audit_phase4_prime_free_ast`), and
  - `src/supplement/prime_free_emergence.py` (`audit_prime_free_ast`).

Enforces three structural security invariants (zero ad-hoc taint heuristics):
  1. Strict per-scope lexical tracking & zero module shadowing / zero bare-module escape:
     - Child scopes (`FunctionDef`, `AsyncFunctionDef`, `ClassDef`, `Lambda`, and
       comprehensions) never leak bound names into enclosing scopes.
     - Function signatures (`defaults`, `kw_defaults`, `decorators`, `annotations`,
       PEP 695 `type_params`) are scanned strictly in enclosing module scope.
     - Imported modules/submodules, `from`-imported symbols, and builtins cannot be
       shadowed; imported modules/submodules are permitted ONLY as direct `.attr`
       chains resolving to strict static allowlists (`declared_class_attrs` deleted).
  2. Complete mutable-state lockout for exempt functions & module helpers/classes:
     - Top-level `ClassDef`s are treated as mutable/forbidden unless verified to be
       strict zero-method pure-data `@dataclass`es with immutable field defaults.
     - Top-level helpers are treated as mutable/forbidden if accessed by exempt
       functions unless proven transitively pure-constant-only (no mutable defaults
       such as `cache=[0]`, no global/nonlocal closures, no class/method writes).
     - Exempt functions unconditionally reject mutable default parameters (including
       their own `defaults`/`kw_defaults`), `exec`/`eval`/`compile`/reflection,
       nested imports, `global`/`nonlocal`, attribute writes, and non-local
       subscript writes (`Box.val[0] = ...`, `get_box().val[0] = ...`, `g()[0] = ...`).
     - Duplicate top-level `def`/`async def`/`class` definitions and conditional
       top-level definitions are rejected unconditionally.
  3. Closed static numeric type discipline (`_expr_type` / `_is_statically_numeric`):
     - Every numeric cast (`float`, `int`, `complex`, `bool`, `np.float64`,
       `np.array`, `mp.mpf`, `mp.mpc`, `map(cast, ...)`, `sorted(..., key=cast)`,
       etc.) and every numeric-parameter helper call MUST take a statically numeric
       expression (or, exclusively for `mp.mpf`/`mp.mpc`, a short verified
       `ast.Constant(str)` literal <= 64 chars).
     - `_try_parse_numeric_string` and constant folding enforce zero `> 4096`
       silent bypasses (significant-digit + exponent parsing and unconditional
       rejection of oversized non-docstring string literals/folds).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import unicodedata


# ============================================================================
# Static Allowlists & Forbidden Signatures
# ============================================================================

FORBIDDEN_IDENT_SUBSTRINGS: Tuple[str, ...] = (
    "zeta",
    "zetazero",
    "hurwitz",
    "siegel",
    "riemann",
    "mangoldt",
    "von_mangoldt",
    "mobius",
    "moebius",
    "prime",
    "totient",
    "sieve",
    "factorint",
    "isprime",
    "nextprime",
    "primerange",
    "primefactors",
    "prime_factors_unique",
    "primes_up_to",
    "primes",
    "eulerphi",
    "chebyshev",
    "oracle",
    "benchmark_summary",
    "dirichlet_chi",
    "weil_explicit",
    "canonical_hamiltonian",
    "dirichlet_gue",
    "dirichlet_gue_operator",
    "omega_zero_limit",
    "prime_free_emergence",
    "prime_free_ast_guard",
    "local_origin_and_nogo",
    "jordan_c_omega",
    "xi_mp",
    "sympy",
    "ntheory",
    "dirichlet",
    "lerchphi",
    "stieltjes",
    "polylog",
    # Stdlib reflection / resolution / dynamic code / I/O modules & calls
    "inspect",
    "pkgutil",
    "pydoc",
    "importlib",
    "builtins",
    "ctypes",
    "runpy",
    "marshal",
    "pickle",
    "weakref",
    "subprocess",
    "socket",
    "json",
    "codecs",
    "pathlib",
    "linecache",
    "traceback",
    "zipimport",
    "compileall",
    "py_compile",
    "urllib",
    "sqlite3",
    "shelve",
    "tomllib",
    "configparser",
    "faulthandler",
    "sysconfig",
    "fileinput",
    "shlex",
    "multiprocessing",
    "threading",
    "asyncio",
    "concurrent",
    # Reflection & attribute mutator substrings
    "getattr",
    "setattr",
    "delattr",
    "getmembers",
    "resolve_name",
    "methodcaller",
    "attrgetter",
    "__import__",
    "__dict__",
    "__globals__",
    "__subclasses__",
    "__reduce__",
    "__reduce_ex__",
    "__builtins__",
    "meta_path",
    "path_hooks",
)

FORBIDDEN_EXACT_LOW: Set[str] = {
    "nzeros",
    "backlunds",
    "grampoint",
    "altzeta",
    "secondzeta",
    "eulernum",
    "eulerpoly",
    "nsum",
    "gc",
    "types",
    "locate",
    "open",
    "eval",
    "exec",
    "compile",
    "globals",
    "locals",
    "vars",
    "dir",
    "path",
    "os",
    "sys",
    "io",
    "shutil",
    "tempfile",
    "operator",
    "functools",
    "fromhex",
    "dis",
    "code",
    "codeop",
    "pdb",
    "bdb",
    "mmap",
    "fcntl",
    "pty",
    "tty",
    "http",
    "ftplib",
    "smtplib",
    "ssl",
    "dbm",
    "csv",
    "glob",
    "base64",
    "binascii",
    "hasattr",
    "breakpoint",
    "input",
    "memoryview",
    "chr",
    "bytes",
    "bytearray",
    "load",
    "memmap",
    "fromregex",
    "timeit",
    "cprofile",
    "profile",
    "trace",
    "doctest",
    "zipfile",
    "tarfile",
    "gzip",
    "bz2",
    "lzma",
    "xml",
    "logging",
    "pyclbr",
    "symtable",
    "tokenize",
    "__class__",
    "__bases__",
    "__mro__",
    "__code__",
    "__closure__",
    "__loader__",
    "__spec__",
    "__doc__",
    "__traceback__",
    "__wrapped__",
    "__self__",
    "__func__",
    "__defaults__",
    "__kwdefaults__",
    "__annotations__",
    "__qualname__",
    "__module__",
    "__name__",
    "__file__",
    "__cached__",
    "__package__",
    "mro",
    "subclasses",
    "tb_frame",
    "tb_next",
    "f_globals",
    "f_locals",
    "f_builtins",
    "f_back",
    "f_code",
    "gi_frame",
    "gi_code",
    "cr_frame",
    "cr_code",
    "ag_frame",
    "ag_code",
    "co_consts",
    "co_names",
    "co_varnames",
    "co_freevars",
    "co_cellvars",
    "co_code",
    "modules",
    "import_module",
    "_getframe",
    "__setitem__",
    "__delitem__",
    "read_text",
    "read_bytes",
    "loadtxt",
    "genfromtxt",
    "fromfile",
}

ALLOWED_TOP_MODULES: Set[str] = {
    "math",
    "cmath",
    "dataclasses",
    "typing",
    "numpy",
    "scipy",
    "scipy.special",
    "mpmath",
}

ALLOWED_MATH_EXPORTS: Set[str] = {
    "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "cbrt", "ceil",
    "comb", "copysign", "cos", "cosh", "degrees", "dist", "e", "erf", "erfc",
    "exp", "exp2", "expm1", "fabs", "factorial", "floor", "fma", "fmod", "frexp",
    "fsum", "gamma", "gcd", "hypot", "inf", "isclose", "isfinite", "isinf",
    "isnan", "isqrt", "lcm", "ldexp", "lgamma", "log", "log10", "log1p", "log2",
    "modf", "nan", "nextafter", "perm", "pi", "pow", "prod", "radians",
    "remainder", "sin", "sinh", "sqrt", "sumprod", "tan", "tanh", "tau", "trunc",
    "ulp",
}

ALLOWED_CMATH_EXPORTS: Set[str] = {
    "acos", "acosh", "asin", "asinh", "atan", "atanh", "cos", "cosh", "e",
    "exp", "inf", "infj", "isclose", "isfinite", "isinf", "isnan", "log",
    "log10", "nan", "nanj", "phase", "pi", "polar", "rect", "sin", "sinh",
    "sqrt", "tan", "tanh", "tau",
}

ALLOWED_DATACLASSES_EXPORTS: Set[str] = {
    "dataclass", "field", "fields", "asdict", "astuple", "is_dataclass",
    "replace", "InitVar", "KW_ONLY",
}

ALLOWED_TYPING_EXPORTS: Set[str] = {
    "Any", "Callable", "Dict", "FrozenSet", "Generic", "Iterable", "Iterator",
    "List", "Literal", "Mapping", "MutableMapping", "NamedTuple", "Never",
    "NoReturn", "Optional", "Protocol", "Self", "Sequence", "Set", "Tuple",
    "Type", "TypeAlias", "TypeVar", "TypedDict", "Union", "Final", "ClassVar",
    "Annotated", "Collection", "ParamSpec", "Concatenate", "TYPE_CHECKING",
    "cast", "overload",
}

ALLOWED_SCIPY_EXPORTS: Set[str] = {"special"}

ALLOWED_SCIPY_SPECIAL_EXPORTS: Set[str] = {
    "roots_legendre", "digamma", "psi", "gamma", "gammaln", "loggamma",
    "rgamma", "erf", "erfc", "betainc", "hyp2f1", "jv", "legendre", "eval_legendre",
}

ALLOWED_NUMPY_EXPORTS: Set[str] = {
    "abs", "all", "allclose", "any", "arange", "argmax", "argmin", "argsort",
    "array", "asarray", "atleast_1d", "atleast_2d", "bool_", "ceil", "clip",
    "complex128", "complex64", "concat", "concatenate", "conj", "copy", "cos",
    "cosh", "diag", "diag_indices_from", "dot", "e", "einsum", "empty", "exp",
    "expm1", "eye", "fabs", "fill_diagonal", "float32", "float64", "floor",
    "full", "geomspace", "hstack", "identity", "imag", "inf", "int32", "int64",
    "isclose", "isfinite", "isinf", "isnan", "kron", "linalg", "linspace",
    "log", "log10", "log1p", "log2", "matmul", "max", "maximum", "mean", "min",
    "minimum", "nan", "ndarray", "ones", "ones_like", "outer", "pi", "polyfit",
    "polynomial", "prod", "real", "reshape", "round", "sign", "sin", "sinh",
    "size", "sort", "sqrt", "squeeze", "stack", "std", "sum", "tan", "tanh",
    "trace", "transpose", "tril", "triu", "var", "vstack", "where", "zeros",
    "zeros_like",
}

ALLOWED_NUMPY_LINALG_EXPORTS: Set[str] = {
    "cholesky", "cond", "det", "eig", "eigh", "eigvals", "eigvalsh", "inv",
    "lstsq", "matrix_rank", "norm", "pinv", "qr", "slogdet", "solve", "svd",
}

ALLOWED_NUMPY_POLYNOMIAL_EXPORTS: Set[str] = {"legendre"}

ALLOWED_NUMPY_LEGENDRE_EXPORTS: Set[str] = {"leggauss", "legval", "legder", "legint"}

ALLOWED_MPMATH_EXPORTS: Set[str] = {
    "mp", "mpf", "mpc", "iv", "matrix", "zeros", "eye",
    "eigsy", "eighe", "eigh", "eig", "lu_solve", "qr", "svd", "quad",
    "exp", "expm1", "log", "log10", "log2", "log1p", "sqrt", "cbrt", "power",
    "sin", "cos", "tan", "cot", "sec", "csc", "asin", "acos", "atan", "atan2", "acot",
    "sinh", "cosh", "tanh", "coth", "asinh", "acosh", "atanh",
    "gamma", "loggamma", "rgamma", "digamma", "psi", "betainc", "hyp2f1",
    "besselj", "legendre",
    "pi", "e", "j", "euler", "inf", "nan", "eps",
    "re", "im", "fabs", "conj", "arg", "floor", "ceil", "nint", "sign",
    "fsum", "fprod", "fdot", "workdps", "extradps", "expj", "expjpi", "cospi", "sinpi",
}

ALLOWED_MPMATH_IV_EXPORTS: Set[str] = {
    "mpf", "mpc", "matrix", "zeros", "eye",
    "eigsy", "eighe", "eigh", "eig", "lu_solve", "qr", "svd", "quad",
    "exp", "expm1", "log", "log10", "log2", "log1p", "sqrt", "power",
    "sin", "cos", "tan", "cot", "sec", "csc", "atan2", "acot", "coth",
    "gamma", "loggamma", "rgamma", "betainc", "hyp2f1", "besselj", "legendre",
    "pi", "e", "j", "euler", "inf", "nan", "eps",
    "re", "im", "fabs", "conj", "arg", "sign",
    "fsum", "fprod", "fdot", "dps",
}

ALLOWED_MPMATH_MP_EXPORTS: Set[str] = (ALLOWED_MPMATH_EXPORTS - {"mp", "iv"}) | {"dps"}

ALLOWED_IMPORT_FROM_EXPORTS: Dict[str, Set[str]] = {
    "__future__": {"annotations"},
    "math": ALLOWED_MATH_EXPORTS,
    "cmath": ALLOWED_CMATH_EXPORTS,
    "dataclasses": ALLOWED_DATACLASSES_EXPORTS,
    "typing": ALLOWED_TYPING_EXPORTS,
    "scipy": ALLOWED_SCIPY_EXPORTS,
    "scipy.special": ALLOWED_SCIPY_SPECIAL_EXPORTS,
    "numpy": ALLOWED_NUMPY_EXPORTS,
    "numpy.linalg": ALLOWED_NUMPY_LINALG_EXPORTS,
    "numpy.polynomial": ALLOWED_NUMPY_POLYNOMIAL_EXPORTS,
    "numpy.polynomial.legendre": ALLOWED_NUMPY_LEGENDRE_EXPORTS,
    "mpmath": ALLOWED_MPMATH_EXPORTS,
}

ALLOWED_MODULE_ATTR_MAP: Dict[str, Set[str]] = {
    "math": ALLOWED_MATH_EXPORTS,
    "cmath": ALLOWED_CMATH_EXPORTS,
    "dataclasses": ALLOWED_DATACLASSES_EXPORTS,
    "typing": ALLOWED_TYPING_EXPORTS,
    "scipy": ALLOWED_SCIPY_EXPORTS,
    "scipy.special": ALLOWED_SCIPY_SPECIAL_EXPORTS,
    "numpy": ALLOWED_NUMPY_EXPORTS,
    "numpy.linalg": ALLOWED_NUMPY_LINALG_EXPORTS,
    "numpy.polynomial": ALLOWED_NUMPY_POLYNOMIAL_EXPORTS,
    "numpy.polynomial.legendre": ALLOWED_NUMPY_LEGENDRE_EXPORTS,
    "mpmath": ALLOWED_MPMATH_EXPORTS,
    "mpmath.iv": ALLOWED_MPMATH_IV_EXPORTS,
    "mpmath.mp": ALLOWED_MPMATH_MP_EXPORTS,
}

ALLOWED_SUBMODULE_PATHS: Dict[Tuple[str, str], str] = {
    ("scipy", "special"): "scipy.special",
    ("numpy", "linalg"): "numpy.linalg",
    ("numpy", "polynomial"): "numpy.polynomial",
    ("numpy.polynomial", "legendre"): "numpy.polynomial.legendre",
    ("mpmath", "iv"): "mpmath.iv",
    ("mpmath", "mp"): "mpmath.mp",
}

ALLOWED_BUILTINS: Set[str] = {
    "abs", "all", "any", "bool", "complex", "dict", "divmod", "enumerate",
    "filter", "float", "frozenset", "int", "iter", "len", "list", "map",
    "max", "min", "next", "pow", "range", "reversed", "round", "set", "slice",
    "sorted", "sum", "tuple", "zip",
    "ArithmeticError", "AssertionError", "Exception", "IndexError", "KeyError",
    "RuntimeError", "TypeError", "ValueError", "ZeroDivisionError",
}

DISALLOWED_BUILTINS: Set[str] = {
    "eval", "exec", "compile", "open", "getattr", "setattr", "delattr",
    "hasattr", "globals", "locals", "vars", "dir", "__import__", "chr", "ord",
    "repr", "ascii", "format", "bytes", "bytearray", "memoryview", "input",
    "breakpoint", "print", "type", "super", "callable", "id", "hash",
    "bin", "hex", "oct", "__build_class__",
}

ALLOWED_NONMODULE_ATTRS: Set[str] = {
    "T", "real", "imag", "conj", "conjugate", "copy", "shape", "ndim", "size",
    "dtype", "tolist", "item", "astype", "reshape", "transpose", "flatten", "ravel",
    "min", "max", "sum", "mean", "std", "var", "prod", "argmin", "argmax",
    "dot", "all", "any", "clip",
    "a", "b", "mid", "delta", "numerator", "denominator", "is_integer",
    "append", "extend", "insert", "pop", "remove", "clear", "sort", "reverse",
    "keys", "values", "items", "get", "update", "setdefault", "add", "discard",
}

EXEMPT_FORBIDDEN_NAMES_LOW: Set[str] = {
    "exec", "eval", "compile", "getattr", "setattr", "delattr", "__import__",
    "globals", "locals", "vars", "hasattr", "open", "input", "breakpoint", "dir",
    "__getattribute__", "__setattr__", "__delattr__", "__builtins__",
    "__globals__", "__dict__", "__subclasses__", "__code__", "__closure__",
    "__class__", "__bases__", "__mro__", "mro", "subclasses", "__build_class__",
    "__loader__", "__spec__", "__annotations__", "__defaults__", "__kwdefaults__",
    "__doc__", "__package__", "__cached__", "__name__",
    "tb_frame", "f_globals", "f_locals", "f_builtins", "f_back", "f_code",
    "gi_frame", "cr_frame", "ag_frame", "co_consts", "co_names", "co_code",
    "import_module", "resolve_name", "locate", "attrgetter",
    "methodcaller", "getattr_static", "getmembers", "ctypes", "sys", "os",
    "inspect", "importlib", "builtins", "pkgutil", "pydoc", "runpy", "marshal",
    "pickle", "weakref", "gc", "types", "timeit", "cprofile", "profile",
    "trace", "doctest", "zipfile", "tarfile", "gzip", "bz2", "lzma", "xml",
    "logging", "pyclbr", "symtable", "tokenize", "linecache", "traceback", "dis",
}

FORBIDDEN_STRING_FRAGMENTS: Tuple[str, ...] = (
    "14.1347",
    "21.0220",
    "25.0108",
    "30.4248",
    "32.9350",
    "37.5861",
    "111.0295",
    "0.13472",
    "0.02203",
    ".134725",
    ".022039",
    ".010857",
    "0.42487",
    "0.93506",
    "0.58617",
    "0.02953",
    "0.04619",
    "0.04620",
    "0.0001319",
    "zeta",
    "hurwitz",
    "sympy",
    "prime",
    "riemann",
    "mangoldt",
    "mobius",
    "moebius",
    "dirichlet",
    "lerchphi",
    "stieltjes",
    "polylog",
    "nzeros",
    "backlunds",
    "grampoint",
    "__import__",
    "__builtins__",
    "__globals__",
    "__subclasses__",
    "__getattribute__",
    "__setattr__",
    "__delattr__",
    "__traceback__",
    "__dict__",
    "__code__",
    "__closure__",
    "tb_frame",
    "f_globals",
    "f_builtins",
    "f_locals",
    "gi_frame",
    "cr_frame",
    "ag_frame",
    "co_consts",
    "co_names",
    "co_code",
    "getattr",
    "setattr",
    "delattr",
    "import_module",
    "resolve_name",
    "methodcaller",
    "attrgetter",
    "getmembers",
    "meta_path",
    "path_hooks",
)

FORBIDDEN_EXACT_STRINGS: Set[str] = {
    "eval", "exec", "compile", "open", "globals", "locals", "vars", "locate",
    "hasattr", "load", "breakpoint", "input", "__file__", "__doc__",
    "__loader__", "__spec__",
}

FORBIDDEN_NUMERIC_PREFIXES: Tuple[float, ...] = (
    14.134725,
    21.022039,
    25.010857,
    30.424876,
    32.935061,
    37.586178,
    111.029535,
)

FORBIDDEN_SPECIAL_CONSTANTS: Tuple[Tuple[float, float], ...] = (
    (0.046191418, 1e-5),
    (0.046209986, 1e-5),
    (0.000131957, 1e-6),
)

FORBIDDEN_FRAC_PARTS: Tuple[float, ...] = (
    0.134725,
    0.022039,
    0.010857,
    0.424876,
    0.935061,
    0.586178,
    0.029535,
)

MUTATING_METHODS: Set[str] = {
    "append", "extend", "insert", "pop", "popitem", "remove", "clear",
    "sort", "reverse", "update", "setdefault", "add", "discard",
    "difference_update", "intersection_update", "symmetric_difference_update",
    "fill", "put", "resize", "setfield", "setflags", "partition",
    "argpartition", "byteswap", "itemset",
    "__setitem__", "__delitem__", "__setattr__", "__delattr__", "__setstate__",
    "__iadd__", "__isub__", "__imul__", "__itruediv__", "__ifloordiv__",
    "__imod__", "__ipow__", "__ilshift__", "__irshift__", "__ior__",
    "__iand__", "__ixor__",
}

CONTAINER_MUTATOR_METHODS: Set[str] = {
    "append", "extend", "insert", "pop", "popitem", "remove", "clear",
    "sort", "reverse", "update", "setdefault", "add", "discard",
}

UNSAFE_MODULE_SUBMODULES: Set[str] = {
    "fp", "libmp", "random", "ctypeslib", "testing", "io", "ma", "fft",
    "sparse", "integrate", "optimize", "stats", "linalg", "polynomial",
    "legendre", "special", "iv", "mp",
}

MUTATING_MODULE_CALLS: Set[str] = {
    "seed", "seterr", "set_printoptions", "setbufsize", "set_dps",
}

SAFE_MODULE_SCALAR_CONSTANTS: Set[str] = {
    "pi", "e", "j", "euler", "inf", "nan", "eps", "tau", "infj", "nanj",
}

BUILTIN_NUMERIC_CASTS: Set[str] = {"float", "int", "complex", "bool"}

NP_NUMERIC_CAST_ATTRS: Set[str] = {
    "float64", "float32", "complex128", "complex64",
    "int64", "int32", "bool_", "array", "asarray", "atleast_1d", "atleast_2d",
}

NP_SCALAR_CAST_ATTRS: Set[str] = {
    "float64", "float32", "complex128", "complex64",
    "int64", "int32", "bool_",
}

MP_NUMERIC_CAST_ATTRS: Set[str] = {"mpf", "mpc", "matrix"}
MP_SCALAR_CAST_ATTRS: Set[str] = {"mpf", "mpc"}

ALLOWED_NUMERIC_BUILTIN_DTYPES: Set[str] = {"float", "int", "complex", "bool"}
ALLOWED_NUMERIC_NP_DTYPES: Set[str] = {
    "float64", "float32", "complex128", "complex64", "int64", "int32", "bool_",
}

PURE_HIGHER_ORDER_BUILTINS: Set[str] = {
    "abs", "all", "any", "bool", "complex", "divmod", "float",
    "frozenset", "int", "len", "list", "max", "min", "pow",
    "round", "set", "sorted", "sum", "tuple",
}

PURE_NUMERIC_SCALAR_NP_FUNCS: Set[str] = {
    "abs", "bool_", "ceil", "complex128", "complex64", "conj", "cos", "cosh",
    "exp", "expm1", "fabs", "float32", "float64", "floor", "imag", "int32",
    "int64", "isfinite", "isinf", "isnan", "log", "log10", "log1p", "log2",
    "real", "round", "sign", "sin", "sinh", "sqrt", "tan", "tanh",
}

PURE_NUMERIC_VALUE_METHODS: Set[str] = {
    "conj", "conjugate", "copy", "reshape", "transpose", "flatten", "ravel",
    "clip", "dot", "tolist", "item", "astype", "min", "max", "sum", "mean",
    "std", "var", "prod", "argmin", "argmax", "all", "any", "is_integer",
}
PURE_LIST_METHODS: Set[str] = {
    "append", "extend", "insert", "pop", "remove", "clear", "sort", "reverse", "copy",
}
PURE_DICT_METHODS: Set[str] = {
    "keys", "values", "items", "get", "pop", "popitem", "clear", "update", "setdefault", "copy",
}
PURE_SET_METHODS: Set[str] = {
    "add", "discard", "remove", "pop", "clear", "update", "copy",
}

_PURE_LIST_ARITIES: Dict[str, Tuple[int, int | None]] = {
    "append": (1, 1),
    "extend": (1, 1),
    "insert": (2, 2),
    "remove": (1, 1),
    "pop": (0, 1),
    "clear": (0, 0),
    "reverse": (0, 0),
    "copy": (0, 0),
}
_PURE_DICT_ARITIES: Dict[str, Tuple[int, int | None]] = {
    "keys": (0, 0),
    "values": (0, 0),
    "items": (0, 0),
    "clear": (0, 0),
    "copy": (0, 0),
    "popitem": (0, 0),
    "get": (1, 2),
    "pop": (1, 2),
    "setdefault": (1, 2),
    "update": (0, 1),
}
_PURE_SET_ARITIES: Dict[str, Tuple[int, int | None]] = {
    "add": (1, 1),
    "discard": (1, 1),
    "remove": (1, 1),
    "pop": (0, 0),
    "clear": (0, 0),
    "copy": (0, 0),
    "update": (0, None),
}

SELF_AUDIT_EXACT_NAMES: Set[str] = {
    "audit_source_ast_prime_free",
    "audit_phase4_prime_free_ast",
    "audit_prime_free_ast",
}

MAX_CLEAN_STRING_LEN = 4096
MAX_FOLD_BUFFER_LEN = 262144
MAX_MP_LITERAL_STR_LEN = 64

_REAL_NUM_RE = re.compile(r"^([+-]?)(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:[eE]([+-]?\d+))?$")
_MP_SPECIAL_LIT_RE = re.compile(r"^[+-]?(?:inf|infinity|nan)$", re.IGNORECASE)
_HEX_FLOAT_RE = re.compile(
    r"^[+-]?0[xX](?:[0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?|\.[0-9a-fA-F]+)(?:[pP][+-]?\d+)?$"
)
_INT_BASE_LIT_RE = re.compile(r"^[+-]?0(?:[xX][0-9a-fA-F]+|[bB][01]+|[oO][0-7]+)$")
_EINSUM_SUBSCRIPTS_RE = re.compile(r"^[A-Za-z.,\->\s]+$")
OUTER_CAP_PREFIX = "@outer:"


def _is_valid_mp_decimal_literal_str(s: str) -> bool:
    if not isinstance(s, str) or len(s) > MAX_MP_LITERAL_STR_LEN or not s.isascii():
        return False
    s_st = s.strip()
    if not s_st:
        return False
    if _MP_SPECIAL_LIT_RE.match(s_st) is not None:
        return True
    return _REAL_NUM_RE.match(s_st) is not None


def _fn_args_arity(fn_args: ast.arguments) -> Tuple[int, int | None, bool]:
    pos_a = list(fn_args.posonlyargs) + list(fn_args.args)
    min_pos = len(pos_a) - len(fn_args.defaults)
    max_pos = None if fn_args.vararg is not None else len(pos_a)
    kw_ok = all(kd is not None for kd in fn_args.kw_defaults)
    return min_pos, max_pos, kw_ok


def _arity_accepts(arity: Tuple[int, int | None, bool] | None, n_pos: int) -> bool:
    if arity is None:
        return True
    min_pos, max_pos, kw_ok = arity
    if not kw_ok or n_pos < min_pos:
        return False
    if max_pos is not None and n_pos > max_pos:
        return False
    return True


# Static type lattice tags
T_SCALAR = "SCALAR_NUM"
T_ARRAY = "NUM_ARRAY"
T_SEQ = "NUM_SEQ"
T_NUM_ITER = "NUM_ITER_OR_ARR"
T_ARRAY_SEQ = "ARRAY_SEQ"
T_SCALAR_TUPLE = "SCALAR_TUPLE"
T_ARRAY_TUPLE = "ARRAY_TUPLE"
T_SEQ_TUPLE = "SEQ_TUPLE"
T_ZIP = "ZIP_NUM_SEQ"
T_ENUM = "ENUM_NUM_SEQ"
T_MAYBE_NONE = "MAYBE_NONE_NUM"
T_MAYBE_NONE_ARRAY = "MAYBE_NONE_ARRAY"
T_EMPTY_SEQ = "EMPTY_SEQ"
T_NONE = "NONE"
T_BOTTOM = "BOTTOM_UNREACHED"
T_SLICE = "SLICE_OBJ"
T_CORO_PREFIX = "CORO:"
T_CORO_BOTTOM = f"{T_CORO_PREFIX}{T_BOTTOM}"

_NUMERIC_VALUE_TYPES: Set[str] = {T_SCALAR, T_ARRAY}
_NUMERIC_SEQ_TYPES: Set[str] = {T_ARRAY, T_SEQ, T_NUM_ITER, T_SCALAR_TUPLE, T_ARRAY_SEQ}
_ARRAY_BEARING_STATIC_TYPES: Set[str] = {T_ARRAY, T_NUM_ITER, T_ARRAY_SEQ, T_ARRAY_TUPLE, T_MAYBE_NONE_ARRAY}
_ANY_STATIC_PARAM_TYPES: Set[str] = {
    T_SCALAR, T_ARRAY, T_SEQ, T_NUM_ITER, T_ARRAY_SEQ, T_SCALAR_TUPLE, T_ARRAY_TUPLE, T_SEQ_TUPLE,
    T_MAYBE_NONE, T_MAYBE_NONE_ARRAY,
}


def _wrap_coro_type(t: str | None) -> str | None:
    if t is None or t.startswith(T_CORO_PREFIX):
        return None
    return f"{T_CORO_PREFIX}{t}"


def _unwrap_coro_type(t: str | None) -> str | None:
    if t is None or not t.startswith(T_CORO_PREFIX):
        return None
    return t[len(T_CORO_PREFIX):]


def _merge_static_types(t1: str | None, t2: str | None) -> str | None:
    if t1 is None or t2 is None:
        return None
    if t1 == T_BOTTOM:
        return t2
    if t2 == T_BOTTOM:
        return t1
    if t1 == t2:
        return t1
    if t1.startswith(T_CORO_PREFIX) or t2.startswith(T_CORO_PREFIX):
        if t1.startswith(T_CORO_PREFIX) and t2.startswith(T_CORO_PREFIX):
            return _wrap_coro_type(_merge_static_types(_unwrap_coro_type(t1), _unwrap_coro_type(t2)))
        return None
    pair = {t1, t2}
    if pair <= {T_SCALAR, T_ARRAY}:
        return T_ARRAY
    if pair <= {T_SEQ, T_EMPTY_SEQ}:
        return T_SEQ
    if pair <= {T_ARRAY_SEQ, T_ARRAY_TUPLE, T_EMPTY_SEQ}:
        return T_ARRAY_SEQ
    if pair <= {T_SEQ_TUPLE, T_EMPTY_SEQ}:
        return T_SEQ_TUPLE
    if pair <= {T_SEQ, T_SCALAR_TUPLE}:
        return T_SEQ
    if T_NUM_ITER in pair and pair <= {T_NUM_ITER, T_ARRAY, T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ}:
        return T_NUM_ITER
    if pair <= {T_ARRAY_SEQ, T_ARRAY_TUPLE, T_ARRAY, T_NUM_ITER, T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ}:
        return T_ARRAY_SEQ
    if pair <= {T_NONE, T_SCALAR, T_MAYBE_NONE}:
        return T_MAYBE_NONE
    if pair <= {T_NONE, T_ARRAY, T_SCALAR, T_MAYBE_NONE, T_MAYBE_NONE_ARRAY} and (
        T_MAYBE_NONE_ARRAY in pair or T_ARRAY in pair
    ):
        return T_MAYBE_NONE_ARRAY
    return None


def _widen_param_type_from_arg(decl_t: str | None, arg_t: str | None) -> str | None:
    if decl_t is None or arg_t is None or arg_t == T_BOTTOM:
        return decl_t
    if decl_t == T_SCALAR:
        if arg_t == T_SCALAR:
            return T_SCALAR
        if arg_t in {T_ARRAY, T_MAYBE_NONE_ARRAY}:
            return T_ARRAY
        return None
    if decl_t == T_ARRAY:
        if arg_t in {T_SCALAR, T_ARRAY}:
            return T_ARRAY
        if arg_t == T_MAYBE_NONE_ARRAY:
            return T_MAYBE_NONE_ARRAY
        return None
    if decl_t == T_MAYBE_NONE:
        if arg_t in {T_SCALAR, T_NONE, T_MAYBE_NONE}:
            return T_MAYBE_NONE
        if arg_t in {T_ARRAY, T_MAYBE_NONE_ARRAY}:
            return T_MAYBE_NONE_ARRAY
        return None
    if decl_t == T_MAYBE_NONE_ARRAY:
        if arg_t in {T_SCALAR, T_ARRAY, T_NONE, T_MAYBE_NONE, T_MAYBE_NONE_ARRAY}:
            return T_MAYBE_NONE_ARRAY
        return None
    if decl_t in {T_SEQ, T_SCALAR_TUPLE}:
        if arg_t in {T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ}:
            return decl_t
        if arg_t in {T_ARRAY, T_NUM_ITER, T_ARRAY_SEQ, T_ARRAY_TUPLE}:
            return T_ARRAY_SEQ
        if arg_t == T_SEQ_TUPLE:
            return T_SEQ_TUPLE
        return None
    if decl_t == T_SEQ_TUPLE:
        if arg_t in {T_SEQ_TUPLE, T_EMPTY_SEQ}:
            return T_SEQ_TUPLE
        if arg_t in {T_ARRAY, T_NUM_ITER, T_ARRAY_SEQ, T_ARRAY_TUPLE}:
            return T_ARRAY_SEQ
        return None
    if decl_t == T_NUM_ITER:
        if arg_t in {T_SEQ, T_SCALAR_TUPLE, T_NUM_ITER, T_EMPTY_SEQ}:
            return T_NUM_ITER
        if arg_t in {T_ARRAY, T_ARRAY_SEQ, T_ARRAY_TUPLE}:
            return T_ARRAY_SEQ
        return None
    if decl_t in {T_ARRAY_SEQ, T_ARRAY_TUPLE}:
        if arg_t in {T_ARRAY, T_NUM_ITER, T_ARRAY_SEQ, T_ARRAY_TUPLE, T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ}:
            if decl_t == T_ARRAY_TUPLE and arg_t in {T_ARRAY_TUPLE, T_EMPTY_SEQ}:
                return T_ARRAY_TUPLE
            return T_ARRAY_SEQ if decl_t == T_ARRAY_SEQ else None
        return None
    return decl_t


def _arg_matches_req(at: str | None, req_t: str | None, allow_bot: bool = True) -> bool:
    if at is None:
        return False
    if at == T_BOTTOM:
        return allow_bot
    if req_t in {T_SCALAR, T_ARRAY}:
        return at in _NUMERIC_VALUE_TYPES
    if req_t == T_MAYBE_NONE:
        return at in (_NUMERIC_VALUE_TYPES | {T_MAYBE_NONE, T_NONE})
    if req_t == T_MAYBE_NONE_ARRAY:
        return at in (_NUMERIC_VALUE_TYPES | {T_MAYBE_NONE, T_MAYBE_NONE_ARRAY, T_NONE})
    if req_t == T_SEQ:
        return at in {T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ}
    if req_t == T_NUM_ITER:
        return at in {T_ARRAY, T_SEQ, T_NUM_ITER, T_SCALAR_TUPLE, T_EMPTY_SEQ}
    if req_t == T_ARRAY_SEQ:
        return at in {T_ARRAY, T_NUM_ITER, T_ARRAY_SEQ, T_ARRAY_TUPLE, T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ}
    if req_t == T_SEQ_TUPLE:
        return at in {T_SEQ_TUPLE, T_EMPTY_SEQ}
    if req_t == T_ARRAY_TUPLE:
        return at in {T_ARRAY_TUPLE, T_EMPTY_SEQ}
    return at in (_NUMERIC_VALUE_TYPES | _NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ})


# ============================================================================
# Generic AST Helpers & Constant / Numeric-String Analyzers
# ============================================================================

def _is_prime_int(n: int) -> bool:
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _is_main_guard(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.If):
        return False
    test = stmt.test
    if not (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and len(test.comparators) == 1
    ):
        return False
    left, right = test.left, test.comparators[0]
    return (
        isinstance(left, ast.Name)
        and left.id == "__name__"
        and isinstance(right, ast.Constant)
        and right.value == "__main__"
    ) or (
        isinstance(right, ast.Name)
        and right.id == "__name__"
        and isinstance(left, ast.Constant)
        and left.value == "__main__"
    )


def _iter_atomic_targets(target: ast.AST | None) -> List[ast.AST]:
    if target is None:
        return []
    out_tgts: List[ast.AST] = []
    t_stack: List[ast.AST] = [target]
    while t_stack:
        cur = t_stack.pop()
        if isinstance(cur, (ast.Tuple, ast.List)):
            t_stack.extend(cur.elts)
        elif isinstance(cur, ast.Starred):
            t_stack.append(cur.value)
        else:
            out_tgts.append(cur)
    return out_tgts


def _root_name_of_expr(expr: ast.AST) -> str | None:
    cur = expr
    while isinstance(cur, (ast.Attribute, ast.Subscript)):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def _target_bound_names(target: ast.AST | None) -> Set[str]:
    if target is None:
        return set()
    bound: Set[str] = set()
    for elt in _iter_atomic_targets(target):
        if isinstance(elt, ast.Name):
            bound.add(elt.id)
    return bound


def _target_root_names(target: ast.AST | None) -> Set[str]:
    roots: Set[str] = set()
    for elt in _iter_atomic_targets(target):
        if isinstance(elt, (ast.Attribute, ast.Subscript)):
            rn = _root_name_of_expr(elt.value)
            if rn is not None:
                roots.add(rn)
    return roots


def _collect_pattern_bound_names(pattern: ast.AST) -> Set[str]:
    p_names: Set[str] = set()
    for sub in ast.walk(pattern):
        if isinstance(sub, ast.MatchAs) and sub.name:
            p_names.add(sub.name)
        elif isinstance(sub, ast.MatchStar) and sub.name:
            p_names.add(sub.name)
        elif isinstance(sub, ast.MatchMapping) and sub.rest:
            p_names.add(sub.rest)
    return p_names


def _collect_own_scope_bound_names(stmts: Sequence[ast.stmt]) -> Set[str]:
    """Collect names bound directly in the given statement list's OWN lexical scope."""
    out: Set[str] = set()

    def _scan_comp_walrus(node: ast.AST) -> None:
        # PEP 572: NamedExpr inside comprehensions binds in the enclosing non-comprehension scope
        c_stack: List[ast.AST] = [node]
        while c_stack:
            c_cur = c_stack.pop()
            if isinstance(c_cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(c_cur, ast.Lambda):
                for d in c_cur.args.defaults:
                    c_stack.append(d)
                for kd in c_cur.args.kw_defaults:
                    if kd is not None:
                        c_stack.append(kd)
                continue
            if isinstance(c_cur, ast.NamedExpr) and isinstance(c_cur.target, ast.Name):
                out.add(c_cur.target.id)
            for c_ch in ast.iter_child_nodes(c_cur):
                c_stack.append(c_ch)

    def _scan_expr(expr: ast.AST | None) -> None:
        if expr is None:
            return
        stack: List[ast.AST] = [expr]
        while stack:
            cur = stack.pop()
            if isinstance(cur, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                # Only generators[0].iter & Lambda defaults evaluate in enclosing scope;
                # PEP 572 walrus (:=) targets inside comprehensions also bind in enclosing scope.
                if isinstance(cur, ast.Lambda):
                    for d in cur.args.defaults:
                        stack.append(d)
                    for kd in cur.args.kw_defaults:
                        if kd is not None:
                            stack.append(kd)
                else:
                    for gi, gen in enumerate(cur.generators):
                        _scan_comp_walrus(gen.target)
                        if gi == 0:
                            stack.append(gen.iter)
                        else:
                            _scan_comp_walrus(gen.iter)
                        for if_e in gen.ifs:
                            _scan_comp_walrus(if_e)
                    if isinstance(cur, ast.DictComp):
                        _scan_comp_walrus(cur.key)
                        _scan_comp_walrus(cur.value)
                    else:
                        _scan_comp_walrus(cur.elt)
                continue
            if isinstance(cur, ast.NamedExpr) and isinstance(cur.target, ast.Name):
                out.add(cur.target.id)
            for ch in ast.iter_child_nodes(cur):
                stack.append(ch)

    stmt_stack: List[ast.stmt] = list(stmts)
    while stmt_stack:
        cur = stmt_stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(cur.name)
            for dec in cur.decorator_list:
                _scan_expr(dec)
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for d in cur.args.defaults:
                    _scan_expr(d)
                for kd in cur.args.kw_defaults:
                    if kd is not None:
                        _scan_expr(kd)
                if cur.returns is not None:
                    _scan_expr(cur.returns)
                for p_arg in _all_function_params(cur.args):
                    if p_arg.annotation is not None:
                        _scan_expr(p_arg.annotation)
            else:
                for b in cur.bases:
                    _scan_expr(b)
                for kw in cur.keywords:
                    _scan_expr(kw.value)
            if "type_params" in type(cur)._fields:
                for tp in cur.type_params:
                    if isinstance(tp, ast.TypeVar) and tp.bound is not None:
                        _scan_expr(tp.bound)
                    if hasattr(tp, "default_value") and tp.default_value is not None:
                        _scan_expr(tp.default_value)
            continue
        if isinstance(cur, ast.Assign):
            for tgt in cur.targets:
                out.update(_target_bound_names(tgt))
                _scan_expr(tgt)
            _scan_expr(cur.value)
        elif isinstance(cur, ast.AnnAssign):
            out.update(_target_bound_names(cur.target))
            _scan_expr(cur.target)
            _scan_expr(cur.annotation)
            _scan_expr(cur.value)
        elif isinstance(cur, ast.AugAssign):
            out.update(_target_bound_names(cur.target))
            _scan_expr(cur.target)
            _scan_expr(cur.value)
        elif isinstance(cur, ast.Delete):
            for tgt in cur.targets:
                out.update(_target_bound_names(tgt))
                _scan_expr(tgt)
        elif isinstance(cur, (ast.For, ast.AsyncFor)):
            out.update(_target_bound_names(cur.target))
            _scan_expr(cur.target)
            _scan_expr(cur.iter)
            stmt_stack.extend(cur.body)
            stmt_stack.extend(cur.orelse)
        elif isinstance(cur, (ast.With, ast.AsyncWith)):
            for item in cur.items:
                _scan_expr(item.context_expr)
                if item.optional_vars is not None:
                    out.update(_target_bound_names(item.optional_vars))
                    _scan_expr(item.optional_vars)
            stmt_stack.extend(cur.body)
        elif isinstance(cur, ast.If):
            _scan_expr(cur.test)
            stmt_stack.extend(cur.body)
            stmt_stack.extend(cur.orelse)
        elif isinstance(cur, ast.While):
            _scan_expr(cur.test)
            stmt_stack.extend(cur.body)
            stmt_stack.extend(cur.orelse)
        elif isinstance(cur, ast.Try):
            stmt_stack.extend(cur.body)
            stmt_stack.extend(cur.orelse)
            stmt_stack.extend(cur.finalbody)
            for h in cur.handlers:
                if h.name:
                    out.add(h.name)
                if h.type is not None:
                    _scan_expr(h.type)
                stmt_stack.extend(h.body)
        elif hasattr(ast, "TryStar") and isinstance(cur, ast.TryStar):
            stmt_stack.extend(cur.body)
            stmt_stack.extend(cur.orelse)
            stmt_stack.extend(cur.finalbody)
            for h in cur.handlers:
                if h.name:
                    out.add(h.name)
                if h.type is not None:
                    _scan_expr(h.type)
                stmt_stack.extend(h.body)
        elif isinstance(cur, ast.Match):
            _scan_expr(cur.subject)
            for case in cur.cases:
                out.update(_collect_pattern_bound_names(case.pattern))
                _scan_expr(case.guard)
                stmt_stack.extend(case.body)
        elif isinstance(cur, ast.Import):
            for alias in cur.names:
                out.add(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(cur, ast.ImportFrom):
            for alias in cur.names:
                if alias.name != "*":
                    out.add(alias.asname or alias.name)
        elif isinstance(cur, ast.TypeAlias):
            if isinstance(cur.name, ast.Name):
                out.add(cur.name.id)
            _scan_expr(cur.value)
        else:
            for ch in ast.iter_child_nodes(cur):
                if isinstance(ch, ast.expr):
                    _scan_expr(ch)
    return out


def _is_immutable_const_expr(expr: ast.AST | None, depth: int = 0) -> bool:
    """True strictly for side-effect-free immutable scalar/tuple constants (fail-closed on depth)."""
    if expr is None or depth > 32:
        return False
    if isinstance(expr, ast.Constant):
        return isinstance(expr.value, (int, float, complex, bool, str, type(None)))
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub, ast.Invert)):
        return isinstance(expr.operand, ast.Constant) and isinstance(expr.operand.value, (int, float, complex)) and not isinstance(expr.operand.value, bool)
    if isinstance(expr, ast.Tuple):
        return all(_is_immutable_const_expr(elt, depth + 1) for elt in expr.elts)
    return False


def _is_strict_pure_data_dataclass(
    cls_node: ast.ClassDef,
    dataclass_names: Set[str],
    top_mod_env: Dict[str, str],
) -> bool:
    """
    True strictly when `cls_node` is a `@dataclass` with ZERO base classes, ZERO keywords,
    ZERO methods, ZERO nested classes, and ZERO mutable/non-constant class attributes.
    """
    if cls_node.bases or cls_node.keywords or not cls_node.decorator_list:
        return False
    for dec in cls_node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        is_dc = (
            (isinstance(target, ast.Name) and target.id in dataclass_names)
            or (
                isinstance(target, ast.Attribute)
                and _resolve_module_attr(target, top_mod_env) == ("dataclasses", "dataclass")
            )
        )
        if not is_dc:
            return False
        if isinstance(dec, ast.Call):
            if dec.args or any(kw.arg is None or not _is_immutable_const_expr(kw.value) for kw in dec.keywords):
                return False
    for idx, stmt in enumerate(cls_node.body):
        if (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.value is not None and not _is_immutable_const_expr(stmt.value):
                return False
            continue
        return False
    return True


_CONST_LIMIT_FAIL = object()
MAX_CONST_STEPS = 200000
_MAX_CONST_FMT_INT_BITS = 14000
_MAX_CONST_ARITH_INT_BITS = 65536
_FORMAT_DIGITS_RE = re.compile(r"\d+")
_PCT_FMT_WIDTH_RE = re.compile(r"%%|%(?:\([^)]*\))?[#0\- +]*(\*|\d+)?(?:\.(\*|\d+))?")
_BRACE_SPEC_RE = re.compile(r"\{\{|\}\}|\{[^{}]*:([^{}]*)\}")


def _has_oversized_int(val: Any, max_bits: int = _MAX_CONST_FMT_INT_BITS) -> bool:
    stk: List[Any] = [val]
    seen_c = 0
    while stk and seen_c < 8192:
        cur_v = stk.pop()
        seen_c += 1
        if isinstance(cur_v, int) and not isinstance(cur_v, bool):
            if cur_v.bit_length() > max_bits:
                return True
        elif isinstance(cur_v, (tuple, list)):
            stk.extend(cur_v)
    return False


def _has_large_format_spec_width(spec: str) -> bool:
    for m in _FORMAT_DIGITS_RE.finditer(spec):
        if len(m.group(0).lstrip("0")) >= 5:
            return True
    return False


def _has_large_percent_width(fmt: str, rv: Any) -> bool:
    has_star_width = False
    for m in _PCT_FMT_WIDTH_RE.finditer(fmt):
        for tok in (m.group(1), m.group(2)):
            if tok == "*":
                has_star_width = True
            elif tok and len(tok.lstrip("0")) >= 5:
                return True
    if has_star_width:
        vals = rv.values() if isinstance(rv, dict) else (rv if isinstance(rv, tuple) else (rv,))
        for v in vals:
            if isinstance(v, int) and not isinstance(v, bool) and abs(v) >= 10000:
                return True
    return False


def _has_large_brace_format_width(fmt: str, arg_vals: Sequence[Any], kw_vals: Dict[str, Any]) -> bool:
    for m in _BRACE_SPEC_RE.finditer(fmt):
        spec = m.group(1)
        if spec and _has_large_format_spec_width(spec):
            return True
    if "{" in fmt and ":" in fmt:
        depth_b = 0
        has_nested_brace = False
        i = 0
        n = len(fmt)
        while i < n:
            ch = fmt[i]
            if ch == "{":
                if i + 1 < n and fmt[i + 1] == "{" and depth_b == 0:
                    i += 2
                    continue
                depth_b += 1
                if depth_b >= 2:
                    has_nested_brace = True
                    break
            elif ch == "}":
                if i + 1 < n and fmt[i + 1] == "}" and depth_b == 0:
                    i += 2
                    continue
                if depth_b > 0:
                    depth_b -= 1
            i += 1
        if has_nested_brace:
            stk_w: List[Any] = list(arg_vals) + list(kw_vals.values())
            seen_w = 0
            while stk_w and seen_w < 8192:
                v = stk_w.pop()
                seen_w += 1
                if isinstance(v, int) and not isinstance(v, bool) and abs(v) >= 10000:
                    return True
                if isinstance(v, str) and _has_large_format_spec_width(v):
                    return True
                if isinstance(v, (list, tuple)):
                    stk_w.extend(v)
                elif isinstance(v, dict):
                    stk_w.extend(v.keys())
                    stk_w.extend(v.values())
    return False


def _eval_const_expr_raw(
    expr: ast.AST,
    depth: int = 0,
    const_env: Dict[str, Any] | None = None,
    memo: Dict[Any, Any] | None = None,
) -> Any:
    del depth
    res_memo: Dict[Any, Any] = memo if memo is not None else {}
    str_depths: Dict[int, int] = res_memo.setdefault("__str_depths__", {})
    if id(expr) in res_memo:
        return res_memo[id(expr)]
    work: List[Tuple[ast.AST, bool]] = [(expr, False)]
    steps = 0
    while work:
        cur, visited = work.pop()
        cid = id(cur)
        if cid in res_memo:
            continue
        if not visited:
            steps += 1
            if steps > MAX_CONST_STEPS:
                return _CONST_LIMIT_FAIL
            if isinstance(cur, ast.Name):
                res_memo[cid] = const_env[cur.id] if (const_env and cur.id in const_env) else None
            elif isinstance(cur, ast.Constant):
                if isinstance(cur.value, (str, bytes, int, float, complex)) and not isinstance(cur.value, bool):
                    res_memo[cid] = cur.value
                else:
                    res_memo[cid] = None
            elif isinstance(cur, (ast.Tuple, ast.List)):
                if not cur.elts:
                    res_memo[cid] = () if isinstance(cur, ast.Tuple) else []
                else:
                    work.append((cur, True))
                    for e in reversed(cur.elts):
                        work.append((e, False))
            elif isinstance(cur, ast.UnaryOp):
                work.append((cur, True))
                work.append((cur.operand, False))
            elif isinstance(cur, ast.BinOp):
                work.append((cur, True))
                work.append((cur.right, False))
                work.append((cur.left, False))
            elif isinstance(cur, ast.Subscript):
                work.append((cur, True))
                sl_node = cur.slice
                if isinstance(sl_node, ast.Slice):
                    if sl_node.step is not None:
                        work.append((sl_node.step, False))
                    if sl_node.upper is not None:
                        work.append((sl_node.upper, False))
                    if sl_node.lower is not None:
                        work.append((sl_node.lower, False))
                else:
                    work.append((sl_node, False))
                work.append((cur.value, False))
            elif isinstance(cur, ast.JoinedStr):
                work.append((cur, True))
                for v in reversed(cur.values):
                    if isinstance(v, ast.FormattedValue):
                        if v.format_spec is not None:
                            work.append((v.format_spec, False))
                        work.append((v.value, False))
            elif isinstance(cur, ast.Call):
                if any(isinstance(a, ast.Starred) for a in cur.args) or any(kw.arg is None for kw in cur.keywords):
                    res_memo[cid] = None
                else:
                    work.append((cur, True))
                    if isinstance(cur.func, ast.Attribute):
                        work.append((cur.func.value, False))
                    for kw in reversed(cur.keywords):
                        work.append((kw.value, False))
                    for a in reversed(cur.args):
                        work.append((a, False))
            else:
                res_memo[cid] = None
            continue

        # Post-order combination: all children have entries in res_memo
        val_out: Any = None
        if isinstance(cur, ast.Tuple):
            items = [res_memo[id(e)] for e in cur.elts]
            if any(it is _CONST_LIMIT_FAIL for it in items):
                return _CONST_LIMIT_FAIL
            val_out = None if any(it is None for it in items) else tuple(items)
        elif isinstance(cur, ast.List):
            items = [res_memo[id(e)] for e in cur.elts]
            if any(it is _CONST_LIMIT_FAIL for it in items):
                return _CONST_LIMIT_FAIL
            val_out = None if any(it is None for it in items) else list(items)
        elif isinstance(cur, ast.UnaryOp):
            val = res_memo[id(cur.operand)]
            if val is _CONST_LIMIT_FAIL:
                return _CONST_LIMIT_FAIL
            if isinstance(val, (int, float, complex)) and not isinstance(val, bool):
                if isinstance(cur.op, ast.UAdd):
                    val_out = +val
                elif isinstance(cur.op, ast.USub):
                    val_out = -val
                elif isinstance(cur.op, ast.Invert) and isinstance(val, int):
                    val_out = ~val
        elif isinstance(cur, ast.BinOp):
            lv = res_memo[id(cur.left)]
            rv = res_memo[id(cur.right)]
            if lv is _CONST_LIMIT_FAIL or rv is _CONST_LIMIT_FAIL:
                return _CONST_LIMIT_FAIL
            if lv is not None and rv is not None:
                if isinstance(lv, str) and isinstance(rv, str) and isinstance(cur.op, ast.Add):
                    out = lv + rv
                    if len(out) > MAX_FOLD_BUFFER_LEN:
                        return _CONST_LIMIT_FAIL
                    val_out = out
                elif isinstance(lv, bytes) and isinstance(rv, bytes) and isinstance(cur.op, ast.Add):
                    out_b = lv + rv
                    if len(out_b) > MAX_FOLD_BUFFER_LEN:
                        return _CONST_LIMIT_FAIL
                    val_out = out_b
                elif isinstance(lv, str) and isinstance(cur.op, ast.Mod):
                    if _has_oversized_int(rv) or _has_large_percent_width(lv, rv):
                        return _CONST_LIMIT_FAIL
                    try:
                        out_fmt = lv % rv
                        if len(out_fmt) > MAX_FOLD_BUFFER_LEN:
                            return _CONST_LIMIT_FAIL
                        val_out = out_fmt
                    except (OverflowError, MemoryError):
                        return _CONST_LIMIT_FAIL
                    except ValueError as _fmt_ve:
                        if "limit" in str(_fmt_ve).lower():
                            return _CONST_LIMIT_FAIL
                        val_out = None
                    except (TypeError, KeyError, IndexError, LookupError):
                        val_out = None
                elif (
                    isinstance(lv, (str, bytes))
                    and isinstance(rv, int)
                    and not isinstance(rv, bool)
                    and isinstance(cur.op, ast.Mult)
                ):
                    if 0 <= rv <= MAX_FOLD_BUFFER_LEN and len(lv) * rv <= MAX_FOLD_BUFFER_LEN:
                        val_out = lv * rv
                    elif rv > 0:
                        return _CONST_LIMIT_FAIL
                elif (
                    isinstance(rv, (str, bytes))
                    and isinstance(lv, int)
                    and not isinstance(lv, bool)
                    and isinstance(cur.op, ast.Mult)
                ):
                    if 0 <= lv <= MAX_FOLD_BUFFER_LEN and len(rv) * lv <= MAX_FOLD_BUFFER_LEN:
                        val_out = lv * rv
                    elif lv > 0:
                        return _CONST_LIMIT_FAIL
                elif (
                    isinstance(lv, (int, float, complex))
                    and isinstance(rv, (int, float, complex))
                    and not isinstance(lv, bool)
                    and not isinstance(rv, bool)
                ):
                    if isinstance(lv, int) and isinstance(rv, int):
                        if isinstance(cur.op, ast.Mult) and lv.bit_length() + rv.bit_length() > _MAX_CONST_ARITH_INT_BITS:
                            return _CONST_LIMIT_FAIL
                        if isinstance(cur.op, ast.LShift) and 0 <= rv <= 128 and lv.bit_length() + rv > _MAX_CONST_ARITH_INT_BITS:
                            return _CONST_LIMIT_FAIL
                    try:
                        if isinstance(cur.op, ast.Add):
                            val_out = lv + rv
                        elif isinstance(cur.op, ast.Sub):
                            val_out = lv - rv
                        elif isinstance(cur.op, ast.Mult):
                            val_out = lv * rv
                        elif isinstance(cur.op, ast.Div) and rv != 0:
                            val_out = lv / rv
                        elif isinstance(cur.op, ast.FloorDiv) and not isinstance(lv, complex) and not isinstance(rv, complex) and rv != 0:
                            val_out = lv // rv
                        elif isinstance(cur.op, ast.Mod) and not isinstance(lv, complex) and not isinstance(rv, complex) and rv != 0:
                            val_out = lv % rv
                        elif isinstance(cur.op, ast.Pow):
                            if not isinstance(rv, complex) and abs(rv) <= 64 and not (isinstance(lv, int) and lv.bit_length() > 32) and abs(lv) <= 1e9:
                                val_out = lv ** rv
                        elif isinstance(lv, int) and isinstance(rv, int):
                            if isinstance(cur.op, ast.LShift) and 0 <= rv <= 128:
                                val_out = lv << rv
                            elif isinstance(cur.op, ast.RShift) and 0 <= rv <= 128:
                                val_out = lv >> rv
                            elif isinstance(cur.op, ast.BitOr):
                                val_out = lv | rv
                            elif isinstance(cur.op, ast.BitXor):
                                val_out = lv ^ rv
                            elif isinstance(cur.op, ast.BitAnd):
                                val_out = lv & rv
                    except (OverflowError, ZeroDivisionError, ValueError):
                        val_out = None
        elif isinstance(cur, ast.Subscript):
            base = res_memo[id(cur.value)]
            if base is _CONST_LIMIT_FAIL:
                return _CONST_LIMIT_FAIL
            if isinstance(base, (str, bytes, tuple, list)):
                sl_node = cur.slice
                if isinstance(sl_node, ast.Slice):
                    lo = res_memo[id(sl_node.lower)] if sl_node.lower is not None else None
                    hi = res_memo[id(sl_node.upper)] if sl_node.upper is not None else None
                    st = res_memo[id(sl_node.step)] if sl_node.step is not None else None
                    if lo is _CONST_LIMIT_FAIL or hi is _CONST_LIMIT_FAIL or st is _CONST_LIMIT_FAIL:
                        return _CONST_LIMIT_FAIL
                    if not (
                        (sl_node.lower is not None and not isinstance(lo, int))
                        or (sl_node.upper is not None and not isinstance(hi, int))
                        or (sl_node.step is not None and not isinstance(st, int))
                    ):
                        try:
                            val_out = base[slice(lo, hi, st)]
                        except (ValueError, IndexError, TypeError, OverflowError):
                            val_out = None
                else:
                    idx = res_memo[id(sl_node)]
                    if idx is _CONST_LIMIT_FAIL:
                        return _CONST_LIMIT_FAIL
                    if isinstance(idx, int) and not isinstance(idx, bool):
                        try:
                            val_out = base[idx]
                        except (IndexError, OverflowError):
                            val_out = None
        elif isinstance(cur, ast.JoinedStr):
            parts: List[str] = []
            ok_j = True
            for v in cur.values:
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    parts.append(v.value)
                elif isinstance(v, ast.FormattedValue):
                    fv = res_memo[id(v.value)]
                    if fv is _CONST_LIMIT_FAIL:
                        return _CONST_LIMIT_FAIL
                    if fv is None or isinstance(fv, bytes):
                        ok_j = False
                        break
                    if _has_oversized_int(fv):
                        return _CONST_LIMIT_FAIL
                    try:
                        if v.conversion == 115:
                            fv_conv: Any = str(fv)
                        elif v.conversion == 114:
                            fv_conv = repr(fv)
                        elif v.conversion == 97:
                            fv_conv = ascii(fv)
                        elif v.conversion == -1:
                            fv_conv = fv
                        else:
                            ok_j = False
                            break
                    except (ValueError, TypeError, OverflowError, LookupError, MemoryError):
                        return _CONST_LIMIT_FAIL
                    spec = ""
                    if v.format_spec is not None:
                        spec_val = res_memo[id(v.format_spec)]
                        if spec_val is _CONST_LIMIT_FAIL:
                            return _CONST_LIMIT_FAIL
                        if isinstance(spec_val, str) and _has_large_format_spec_width(spec_val):
                            return _CONST_LIMIT_FAIL
                        if not isinstance(spec_val, str) or len(spec_val) > 64:
                            ok_j = False
                            break
                        spec = spec_val
                    try:
                        rendered = format(fv_conv, spec)
                    except (OverflowError, MemoryError):
                        return _CONST_LIMIT_FAIL
                    except ValueError as _jf_ve:
                        if "limit" in str(_jf_ve).lower():
                            return _CONST_LIMIT_FAIL
                        ok_j = False
                        break
                    except (TypeError, LookupError):
                        ok_j = False
                        break
                    if len(rendered) > MAX_FOLD_BUFFER_LEN:
                        return _CONST_LIMIT_FAIL
                    parts.append(rendered)
                else:
                    ok_j = False
                    break
            if ok_j:
                out_j = "".join(parts)
                if len(out_j) > MAX_FOLD_BUFFER_LEN:
                    return _CONST_LIMIT_FAIL
                val_out = out_j
        elif isinstance(cur, ast.Call):
            arg_vals = [res_memo[id(a)] for a in cur.args]
            if any(v is _CONST_LIMIT_FAIL for v in arg_vals):
                return _CONST_LIMIT_FAIL
            kw_vals = {
                kw.arg: res_memo[id(kw.value)]
                for kw in cur.keywords
                if kw.arg is not None
            }
            if any(v is _CONST_LIMIT_FAIL for v in kw_vals.values()):
                return _CONST_LIMIT_FAIL
            if not any(v is None for v in arg_vals) and not any(v is None for v in kw_vals.values()):
                if isinstance(cur.func, ast.Name) and not kw_vals:
                    fn_n = cur.func.id
                    if fn_n == "chr" and len(arg_vals) == 1 and isinstance(arg_vals[0], int) and 0 <= arg_vals[0] <= 0x10FFFF:
                        val_out = chr(arg_vals[0])
                    elif fn_n in {"str", "repr", "ascii"} and len(arg_vals) == 1 and not isinstance(arg_vals[0], bytes):
                        if _has_oversized_int(arg_vals[0]):
                            return _CONST_LIMIT_FAIL
                        fn_map = {"str": str, "repr": repr, "ascii": ascii}
                        try:
                            res_s = fn_map[fn_n](arg_vals[0])
                        except (ValueError, TypeError, OverflowError, LookupError, MemoryError):
                            return _CONST_LIMIT_FAIL
                        if len(res_s) > MAX_FOLD_BUFFER_LEN:
                            return _CONST_LIMIT_FAIL
                        val_out = res_s
                    elif fn_n in {"bytes", "bytearray"} and len(arg_vals) == 1 and isinstance(arg_vals[0], (list, tuple)):
                        seq = arg_vals[0]
                        if len(seq) <= 8192 and all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= 255 for x in seq):
                            val_out = bytes(seq)
                    elif fn_n == "format" and len(arg_vals) in (1, 2) and not isinstance(arg_vals[0], bytes):
                        spec = arg_vals[1] if len(arg_vals) == 2 else ""
                        if isinstance(spec, str) and _has_large_format_spec_width(spec):
                            return _CONST_LIMIT_FAIL
                        if isinstance(spec, str) and len(spec) <= 64:
                            if _has_oversized_int(arg_vals[0]):
                                return _CONST_LIMIT_FAIL
                            try:
                                res_f = format(arg_vals[0], spec)
                                if len(res_f) > MAX_FOLD_BUFFER_LEN:
                                    return _CONST_LIMIT_FAIL
                                val_out = res_f
                            except (OverflowError, MemoryError):
                                return _CONST_LIMIT_FAIL
                            except ValueError as _bf_ve:
                                if "limit" in str(_bf_ve).lower():
                                    return _CONST_LIMIT_FAIL
                                val_out = None
                            except (TypeError, LookupError):
                                val_out = None
                elif isinstance(cur.func, ast.Attribute):
                    recv = res_memo[id(cur.func.value)]
                    if recv is _CONST_LIMIT_FAIL:
                        return _CONST_LIMIT_FAIL
                    m_name = cur.func.attr
                    if isinstance(recv, str):
                        if m_name == "join" and not kw_vals and len(arg_vals) == 1 and isinstance(arg_vals[0], (list, tuple)):
                            items = arg_vals[0]
                            if len(items) <= 8192 and all(isinstance(x, str) for x in items):
                                est_join_len = sum(len(x) for x in items) + len(recv) * max(0, len(items) - 1)
                                if est_join_len > MAX_FOLD_BUFFER_LEN:
                                    return _CONST_LIMIT_FAIL
                                res_j = recv.join(items)
                                if len(res_j) > MAX_FOLD_BUFFER_LEN:
                                    return _CONST_LIMIT_FAIL
                                val_out = res_j
                        elif m_name == "format" and len(recv) <= 8192:
                            if (
                                any(_has_oversized_int(av) for av in arg_vals)
                                or any(_has_oversized_int(kv) for kv in kw_vals.values())
                                or _has_large_brace_format_width(recv, arg_vals, kw_vals)
                            ):
                                return _CONST_LIMIT_FAIL
                            try:
                                res_f = recv.format(*arg_vals, **kw_vals)
                                if len(res_f) > MAX_FOLD_BUFFER_LEN:
                                    return _CONST_LIMIT_FAIL
                                val_out = res_f
                            except (OverflowError, MemoryError):
                                return _CONST_LIMIT_FAIL
                            except ValueError as _sf_ve:
                                if "limit" in str(_sf_ve).lower():
                                    return _CONST_LIMIT_FAIL
                                val_out = None
                            except (IndexError, KeyError, TypeError, LookupError):
                                val_out = None
                        elif m_name == "replace" and not kw_vals and len(arg_vals) in (2, 3):
                            if isinstance(arg_vals[0], str) and isinstance(arg_vals[1], str):
                                try:
                                    if len(arg_vals) == 2 or (isinstance(arg_vals[2], int) and not isinstance(arg_vals[2], bool)):
                                        cnt_rep = (len(recv) + 1) if arg_vals[0] == "" else recv.count(arg_vals[0])
                                        if len(arg_vals) == 3 and arg_vals[2] >= 0:
                                            cnt_rep = min(cnt_rep, arg_vals[2])
                                        est_len = len(recv) + cnt_rep * (len(arg_vals[1]) - len(arg_vals[0]))
                                        if est_len > MAX_FOLD_BUFFER_LEN:
                                            return _CONST_LIMIT_FAIL
                                    res_r = recv.replace(*arg_vals)
                                    if len(res_r) > MAX_FOLD_BUFFER_LEN:
                                        return _CONST_LIMIT_FAIL
                                    val_out = res_r
                                except (TypeError, OverflowError, MemoryError):
                                    val_out = None
                        elif m_name in {"strip", "lstrip", "rstrip", "lower", "upper"} and not kw_vals and len(arg_vals) <= 1:
                            if not arg_vals or isinstance(arg_vals[0], str):
                                if m_name == "strip":
                                    val_out = recv.strip(*arg_vals)
                                elif m_name == "lstrip":
                                    val_out = recv.lstrip(*arg_vals)
                                elif m_name == "rstrip":
                                    val_out = recv.rstrip(*arg_vals)
                                elif m_name == "lower":
                                    val_out = recv.lower()
                                else:
                                    val_out = recv.upper()
                    elif isinstance(recv, bytes):
                        if m_name == "decode" and not kw_vals and len(arg_vals) <= 2:
                            try:
                                val_out = recv.decode(*arg_vals)
                            except (UnicodeDecodeError, LookupError, TypeError):
                                val_out = None
                    elif isinstance(recv, int) and not isinstance(recv, bool):
                        if m_name == "to_bytes" and len(arg_vals) <= 2:
                            try:
                                length_arg = arg_vals[0] if arg_vals else kw_vals.get("length")
                                if isinstance(length_arg, int) and 0 <= length_arg <= 8192:
                                    val_out = recv.to_bytes(*arg_vals, **kw_vals)
                            except (OverflowError, TypeError, ValueError):
                                val_out = None
        if val_out is not None and (
            isinstance(val_out, (str, bytes))
            or (
                isinstance(val_out, (tuple, list))
                and any(isinstance(it, (str, bytes)) for it in val_out)
            )
            or any(str_depths.get(id(ch_c), 0) > 0 for ch_c in ast.iter_child_nodes(cur))
        ):
            str_d = 1 + max((str_depths.get(id(ch_c), 0) for ch_c in ast.iter_child_nodes(cur)), default=0)
            if str_d > 64:
                return _CONST_LIMIT_FAIL
            str_depths[cid] = str_d
        res_memo[cid] = val_out
    return res_memo.get(id(expr))


def _eval_const_expr(
    expr: ast.AST,
    depth: int = 0,
    const_env: Dict[str, Any] | None = None,
    memo: Dict[Any, Any] | None = None,
) -> Any:
    res = _eval_const_expr_raw(expr, depth=depth, const_env=const_env, memo=memo)
    return None if res is _CONST_LIMIT_FAIL else res


def _normalize_ascii_digits(s: str) -> str | None:
    """Normalize Unicode decimal digits to ASCII '0'..'9', rejecting non-numeric chars."""
    out_chars: List[str] = []
    for ch in s:
        if ch in "+-_.eEjJ":
            out_chars.append(ch)
        elif "0" <= ch <= "9":
            out_chars.append(ch)
        elif ch.isdigit():
            try:
                d = unicodedata.digit(ch)
            except ValueError:
                return None
            out_chars.append(chr(48 + d))
        else:
            return None
    return "".join(out_chars)


def _parse_real_sig_float(s_norm: str) -> float | None:
    """
    Parse arbitrary-length real decimal string by extracting up to 30 leading
    non-zero significant digits + adjusted exponent (immune to CPython 768-digit
    strtod truncation and zero-padding beyond 4096 chars).
    """
    m = _REAL_NUM_RE.match(s_norm)
    if m is None:
        return None
    sign, int_d, frac_d, frac_only_d, exp_str = m.groups()
    int_digits = int_d or ""
    frac_digits = frac_d if frac_d is not None else (frac_only_d or "")
    combined = int_digits + frac_digits
    if not combined:
        return None
    if exp_str is not None:
        exp_sign = exp_str[0] if exp_str[:1] in "+-" else ""
        exp_digits = exp_str[len(exp_sign):].lstrip("0") or "0"
        if len(exp_digits) > 18:
            return None
        try:
            exp_val = int(exp_sign + exp_digits)
        except ValueError:
            return None
    else:
        exp_val = 0
    exp_val -= len(frac_digits)
    nz = combined.lstrip("0")
    if not nz:
        return 0.0
    sig = nz[:30]
    adj_exp = exp_val + (len(nz) - len(sig))
    try:
        return float(f"{sign}{sig}e{adj_exp}")
    except (OverflowError, ValueError):
        return None


def _try_parse_numeric_string(s: str) -> int | float | complex | None:
    s_clean = s.strip()
    if not s_clean:
        return None
    if len(s_clean) >= 2 and s_clean[0] == "(" and s_clean[-1] == ")":
        s_clean = s_clean[1:-1].strip()
    if not s_clean:
        return None
    s_ascii = _normalize_ascii_digits(s_clean)
    if s_ascii is None:
        if s_clean.isascii():
            s_raw = s_clean.replace("_", "")
            if len(s_raw) <= MAX_CLEAN_STRING_LEN and _HEX_FLOAT_RE.match(s_raw):
                hex_arg = s_raw if ("p" in s_raw or "P" in s_raw) else f"{s_raw}p0"
                try:
                    return float.fromhex(hex_arg)
                except (ValueError, OverflowError):
                    return None
            if len(s_raw) <= MAX_CLEAN_STRING_LEN and _INT_BASE_LIT_RE.match(s_raw):
                try:
                    return int(s_raw, 0)
                except (ValueError, OverflowError):
                    return None
        return None
    s_norm = s_ascii.replace("_", "")
    if not s_norm:
        return None
    if "j" in s_norm.lower():
        if len(s_norm) <= 256:
            try:
                return complex(s_norm)
            except (ValueError, OverflowError):
                return None
        # Split complex a+bj across last top-level +/- not preceded by e/E
        split_idx = -1
        for idx in range(len(s_norm) - 1, 0, -1):
            if s_norm[idx] in "+-" and s_norm[idx - 1] not in "eE":
                split_idx = idx
                break
        if split_idx > 0:
            re_part = _parse_real_sig_float(s_norm[:split_idx])
            im_raw = s_norm[split_idx:-1]
            im_part = 1.0 if im_raw == "+" else (-1.0 if im_raw == "-" else _parse_real_sig_float(im_raw))
            if re_part is not None and im_part is not None:
                return complex(re_part, im_part)
        elif s_norm[-1].lower() == "j":
            im_raw = s_norm[:-1]
            im_part = 1.0 if im_raw in {"", "+"} else (-1.0 if im_raw == "-" else _parse_real_sig_float(im_raw))
            if im_part is not None:
                return complex(0.0, im_part)
        return None
    return _parse_real_sig_float(s_norm)


def _check_literal_prime_sequence(node: ast.AST, const_env: Dict[str, Any] | None = None) -> str | None:
    elts: Sequence[ast.AST] | None = None
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        elts = node.elts
    elif isinstance(node, ast.Dict):
        elts = [k for k in node.keys if k is not None] + list(node.values)
    if elts is not None:
        ints: List[int] = []
        for elt in elts:
            if isinstance(elt, ast.Constant) and not isinstance(elt.value, bool):
                val_c = elt.value
            else:
                val_c = _eval_const_expr(elt, const_env=const_env)
            if isinstance(val_c, int) and not isinstance(val_c, bool):
                ints.append(val_c)
            elif isinstance(val_c, float) and val_c.is_integer():
                ints.append(int(val_c))
            else:
                return None
        if len(ints) >= 3 and all(_is_prime_int(v) for v in ints) and len(set(ints)) >= 3:
            return f"hardcoded prime sequence constant {ints}"
    return None


def _extract_local_call_targets(node: ast.AST) -> Set[str]:
    targets: Set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                targets.add(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                targets.add(sub.func.attr)
        elif isinstance(sub, ast.Name):
            targets.add(sub.id)
    return targets


def _module_chain_parts(expr: ast.AST, mod_env: Dict[str, str]) -> Tuple[str, ...] | None:
    """Resolve `mod(.sub)*` strictly when root is an imported module alias."""
    parts: List[str] = []
    cur = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name) and cur.id in mod_env:
        base_mod = mod_env[cur.id]
        parts.reverse()
        return (base_mod, *parts)
    return None


def _resolve_module_path(expr: ast.AST, mod_env: Dict[str, str]) -> str | None:
    """Return dotted module path ONLY if `expr` resolves to an allowed module/submodule."""
    parts = _module_chain_parts(expr, mod_env)
    if parts is None:
        return None
    cur_path = parts[0]
    if cur_path not in ALLOWED_MODULE_ATTR_MAP:
        return None
    for attr in parts[1:]:
        nxt = ALLOWED_SUBMODULE_PATHS.get((cur_path, attr))
        if nxt is None:
            return None
        cur_path = nxt
    return cur_path


def _resolve_module_attr(node: ast.Attribute, mod_env: Dict[str, str]) -> Tuple[str, str] | None:
    """If `node` is `module_path.attr`, return `(module_path, attr)` (even if unallowlisted)."""
    parts = _module_chain_parts(node.value, mod_env)
    if parts is None:
        return None
    cur_path = parts[0]
    for attr in parts[1:]:
        nxt = ALLOWED_SUBMODULE_PATHS.get((cur_path, attr))
        if nxt is None:
            cur_path = f"{cur_path}.{attr}"
        else:
            cur_path = nxt
    return cur_path, node.attr


def _collect_annotation_node_ids(root: ast.AST) -> Set[int]:
    ann_ids: Set[int] = set()
    for sub in ast.walk(root):
        ann_roots: List[ast.AST] = []
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if sub.returns is not None:
                ann_roots.append(sub.returns)
            for arg_n in (
                list(sub.args.posonlyargs)
                + list(sub.args.args)
                + list(sub.args.kwonlyargs)
            ):
                if arg_n.annotation is not None:
                    ann_roots.append(arg_n.annotation)
            if sub.args.vararg is not None and sub.args.vararg.annotation is not None:
                ann_roots.append(sub.args.vararg.annotation)
            if sub.args.kwarg is not None and sub.args.kwarg.annotation is not None:
                ann_roots.append(sub.args.kwarg.annotation)
        elif isinstance(sub, ast.AnnAssign) and sub.annotation is not None:
            ann_roots.append(sub.annotation)
        elif isinstance(sub, ast.TypeAlias):
            ann_roots.append(sub.value)
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.TypeAlias)) and "type_params" in type(sub)._fields:
            for tp in sub.type_params:
                if isinstance(tp, ast.TypeVar) and tp.bound is not None:
                    ann_roots.append(tp.bound)
                if hasattr(tp, "default_value") and tp.default_value is not None:
                    ann_roots.append(tp.default_value)
        for ar in ann_roots:
            ar_stack: List[ast.AST] = [ar]
            while ar_stack:
                dec = ar_stack.pop()
                if isinstance(dec, (ast.NamedExpr, ast.Call, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    continue
                ann_ids.add(id(dec))
                for ch in ast.iter_child_nodes(dec):
                    ar_stack.append(ch)
    return ann_ids


def _annotation_static_type(
    ann: ast.AST | None,
    mod_env: Dict[str, str],
    from_origin: Dict[str, Tuple[str, str]],
    type_var_env: Dict[str, str] | None = None,
) -> str | None:
    """Resolve static type lattice tag from a type annotation AST node."""
    if ann is None:
        return None
    if isinstance(ann, ast.Constant):
        if ann.value is None:
            return T_NONE
        return None
    if isinstance(ann, ast.Name):
        if ann.id in {"int", "float", "complex", "bool"}:
            return T_SCALAR
        if ann.id == "None":
            return T_NONE
        if type_var_env and ann.id in type_var_env:
            return type_var_env[ann.id]
        if ann.id in from_origin:
            mod, sym = from_origin[ann.id]
            if mod == "numpy" and sym == "ndarray":
                return T_ARRAY
            if mod == "numpy" and sym in ALLOWED_NUMERIC_NP_DTYPES:
                return T_SCALAR
            if mod == "mpmath" and sym in {"mpf", "mpc"}:
                return T_SCALAR
            if mod == "mpmath" and sym == "matrix":
                return T_ARRAY
        return None
    if isinstance(ann, ast.Attribute):
        resolved = _resolve_module_attr(ann, mod_env)
        if resolved is not None:
            mod_p, attr = resolved
            if mod_p == "numpy" and attr == "ndarray":
                return T_ARRAY
            if mod_p == "numpy" and attr in ALLOWED_NUMERIC_NP_DTYPES:
                return T_SCALAR
            if mod_p in {"mpmath", "mpmath.mp", "mpmath.iv"}:
                if attr in {"mpf", "mpc"}:
                    return T_SCALAR
                if attr == "matrix":
                    return T_ARRAY
        return None
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        lt = _annotation_static_type(ann.left, mod_env, from_origin, type_var_env)
        rt = _annotation_static_type(ann.right, mod_env, from_origin, type_var_env)
        if lt is None or rt is None:
            return None
        pair = {lt, rt}
        if pair <= {T_SCALAR}:
            return T_SCALAR
        if pair <= {T_ARRAY}:
            return T_ARRAY
        if pair <= {T_SCALAR, T_ARRAY}:
            return T_ARRAY
        if T_NUM_ITER in pair and pair <= {T_NUM_ITER, T_ARRAY, T_SEQ, T_SCALAR_TUPLE}:
            return T_NUM_ITER
        if pair <= {T_ARRAY, T_SEQ, T_SCALAR_TUPLE} and T_ARRAY in pair:
            return T_NUM_ITER
        if pair <= {T_SCALAR, T_NONE, T_MAYBE_NONE} and (T_NONE in pair or T_MAYBE_NONE in pair):
            return T_MAYBE_NONE
        if pair <= {T_SCALAR, T_ARRAY, T_NONE, T_MAYBE_NONE, T_MAYBE_NONE_ARRAY} and (
            T_NONE in pair or T_MAYBE_NONE in pair or T_MAYBE_NONE_ARRAY in pair
        ):
            return T_MAYBE_NONE_ARRAY
        return None
    if isinstance(ann, ast.Subscript):
        base_kind: str | None = None
        if isinstance(ann.value, ast.Name):
            if ann.value.id in {"list", "set", "frozenset"}:
                base_kind = "seq"
            elif ann.value.id == "tuple":
                base_kind = "tuple"
            elif ann.value.id in from_origin and from_origin[ann.value.id][0] == "typing":
                base_kind = from_origin[ann.value.id][1]
        elif isinstance(ann.value, ast.Attribute):
            res = _resolve_module_attr(ann.value, mod_env)
            if res is not None and res[0] == "typing":
                base_kind = res[1]
        if base_kind is None:
            return None
        if base_kind in {"Sequence", "Iterable", "Collection"}:
            inner = _annotation_static_type(ann.slice, mod_env, from_origin, type_var_env)
            if inner == T_SCALAR:
                return T_NUM_ITER
            if inner == T_ARRAY:
                return T_ARRAY_SEQ
            if inner in {T_SEQ, T_SCALAR_TUPLE}:
                return T_SEQ_TUPLE
            return None
        if base_kind in {"List", "Set", "FrozenSet", "seq"}:
            inner = _annotation_static_type(ann.slice, mod_env, from_origin, type_var_env)
            if inner == T_SCALAR:
                return T_SEQ
            if inner == T_ARRAY:
                return T_ARRAY_SEQ
            if inner in {T_SEQ, T_SCALAR_TUPLE}:
                return T_SEQ_TUPLE
            return None
        if base_kind in {"Tuple", "tuple"}:
            if isinstance(ann.slice, ast.Tuple):
                elts = ann.slice.elts
                if len(elts) == 2 and isinstance(elts[1], ast.Constant) and elts[1].value is Ellipsis:
                    inner = _annotation_static_type(elts[0], mod_env, from_origin, type_var_env)
                    if inner == T_SCALAR:
                        return T_SEQ
                    if inner == T_ARRAY:
                        return T_ARRAY_SEQ
                    if inner in {T_SEQ, T_SCALAR_TUPLE}:
                        return T_SEQ_TUPLE
                    return None
                elt_types = [_annotation_static_type(e, mod_env, from_origin, type_var_env) for e in elts]
                if elt_types and all(t == T_SCALAR for t in elt_types):
                    return T_SCALAR_TUPLE
                if elt_types and all(t == T_ARRAY for t in elt_types):
                    return T_ARRAY_TUPLE
                if elt_types and all(t in _NUMERIC_VALUE_TYPES for t in elt_types):
                    return T_ARRAY_SEQ
                if elt_types and all(t in {T_SEQ, T_SCALAR_TUPLE} for t in elt_types):
                    return T_SEQ_TUPLE
                return None
            inner = _annotation_static_type(ann.slice, mod_env, from_origin, type_var_env)
            return T_SCALAR_TUPLE if inner == T_SCALAR else (T_ARRAY_TUPLE if inner == T_ARRAY else (T_SEQ_TUPLE if inner == T_SEQ else None))
        if base_kind == "Optional":
            inner = _annotation_static_type(ann.slice, mod_env, from_origin, type_var_env)
            if inner in {T_SCALAR, T_MAYBE_NONE}:
                return T_MAYBE_NONE
            if inner in {T_ARRAY, T_MAYBE_NONE_ARRAY}:
                return T_MAYBE_NONE_ARRAY
            return None
        if base_kind == "Union":
            if isinstance(ann.slice, ast.Tuple):
                u_types = {_annotation_static_type(e, mod_env, from_origin, type_var_env) for e in ann.slice.elts}
                if None in u_types:
                    return None
                if u_types <= {T_SCALAR}:
                    return T_SCALAR
                if u_types <= {T_SCALAR, T_ARRAY}:
                    return T_ARRAY
                if u_types <= {T_NUM_ITER, T_ARRAY, T_SEQ, T_SCALAR_TUPLE} and (
                    T_NUM_ITER in u_types or T_ARRAY in u_types
                ):
                    return T_NUM_ITER
                if u_types <= {T_SCALAR, T_NONE, T_MAYBE_NONE} and (T_NONE in u_types or T_MAYBE_NONE in u_types):
                    return T_MAYBE_NONE
                if u_types <= {T_SCALAR, T_ARRAY, T_NONE, T_MAYBE_NONE, T_MAYBE_NONE_ARRAY} and (
                    T_NONE in u_types or T_MAYBE_NONE in u_types or T_MAYBE_NONE_ARRAY in u_types
                ):
                    return T_MAYBE_NONE_ARRAY
            return None
        if base_kind == "Annotated" and isinstance(ann.slice, ast.Tuple) and ann.slice.elts:
            return _annotation_static_type(ann.slice.elts[0], mod_env, from_origin, type_var_env)
    return None


def _resolve_type_var_env(
    type_params: Sequence[ast.AST] | None,
    base_env: Dict[str, str] | None,
    mod_env: Dict[str, str],
    from_origin: Dict[str, Tuple[str, str]],
) -> Dict[str, str]:
    out: Dict[str, str] = dict(base_env or {})
    if not type_params:
        return out
    for tp in type_params:
        if isinstance(tp, ast.TypeVar):
            b_t: str | None = None
            if tp.bound is not None:
                if isinstance(tp.bound, ast.Tuple):
                    elts_t = [_annotation_static_type(e, mod_env, from_origin, out) for e in tp.bound.elts]
                    if elts_t and all(t is not None for t in elts_t):
                        u_set = set(elts_t)
                        if u_set <= {T_SCALAR}:
                            b_t = T_SCALAR
                        elif u_set <= {T_ARRAY}:
                            b_t = T_ARRAY
                        elif u_set <= {T_SCALAR, T_ARRAY}:
                            b_t = T_ARRAY
                        elif u_set <= {T_SCALAR, T_NONE, T_MAYBE_NONE} and (T_NONE in u_set or T_MAYBE_NONE in u_set):
                            b_t = T_MAYBE_NONE
                        elif u_set <= {T_SCALAR, T_ARRAY, T_NONE, T_MAYBE_NONE, T_MAYBE_NONE_ARRAY} and (
                            T_NONE in u_set or T_MAYBE_NONE in u_set or T_MAYBE_NONE_ARRAY in u_set
                        ):
                            b_t = T_MAYBE_NONE_ARRAY
                else:
                    b_t = _annotation_static_type(tp.bound, mod_env, from_origin, out)
            if b_t is not None:
                out[tp.name] = b_t
            else:
                out.pop(tp.name, None)
        elif isinstance(tp, (ast.ParamSpec, ast.TypeVarTuple)):
            out.pop(tp.name, None)
    return out


def _all_function_params(args: ast.arguments) -> List[ast.arg]:
    out = list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)
    if args.vararg is not None:
        out.append(args.vararg)
    if args.kwarg is not None:
        out.append(args.kwarg)
    return out


# ============================================================================
# Priority 2: Exempt Function Isolation & Pure Helper/Class Verification
# ============================================================================

def _expr_references_any(
    expr: ast.AST | None,
    names: Set[str],
    tainted_return_funcs: Set[str] | None = None,
    mod_env: Dict[str, str] | None = None,
    allow_module_attr_read: bool = True,
) -> bool:
    if expr is None or (not names and not tainted_return_funcs):
        return False
    stack: List[ast.AST] = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.Name):
            if cur.id in names or (tainted_return_funcs and cur.id in tainted_return_funcs):
                return True
        elif isinstance(cur, ast.Attribute):
            if allow_module_attr_read and mod_env is not None:
                res = _resolve_module_attr(cur, mod_env)
                if res is not None:
                    mod_p, attr = res
                    if (
                        mod_p in ALLOWED_MODULE_ATTR_MAP
                        and attr in ALLOWED_MODULE_ATTR_MAP[mod_p]
                        and (mod_p, attr) not in ALLOWED_SUBMODULE_PATHS
                        and attr in SAFE_MODULE_SCALAR_CONSTANTS
                    ):
                        continue
            stack.append(cur.value)
        elif isinstance(cur, ast.Subscript):
            stack.append(cur.value)
            stack.append(cur.slice)
        elif isinstance(cur, (ast.Tuple, ast.List, ast.Set)):
            stack.extend(cur.elts)
        elif isinstance(cur, ast.Dict):
            for k in cur.keys:
                if k is not None:
                    stack.append(k)
            stack.extend(cur.values)
        elif isinstance(cur, ast.IfExp):
            stack.append(cur.test)
            stack.append(cur.body)
            stack.append(cur.orelse)
        elif isinstance(cur, ast.BoolOp):
            stack.extend(cur.values)
        elif isinstance(cur, ast.BinOp):
            stack.append(cur.left)
            stack.append(cur.right)
        elif isinstance(cur, ast.UnaryOp):
            stack.append(cur.operand)
        elif isinstance(cur, ast.Compare):
            stack.append(cur.left)
            stack.extend(cur.comparators)
        elif isinstance(cur, ast.NamedExpr):
            stack.append(cur.value)
        elif isinstance(cur, ast.Starred):
            stack.append(cur.value)
        elif isinstance(cur, (ast.Await, ast.Yield, ast.YieldFrom)):
            if cur.value is not None:
                stack.append(cur.value)
        elif isinstance(cur, ast.Lambda):
            stack.append(cur.body)
            stack.extend(cur.args.defaults)
            for kw_d in cur.args.kw_defaults:
                if kw_d is not None:
                    stack.append(kw_d)
        elif isinstance(cur, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            stack.append(cur.elt)
            for gen in cur.generators:
                stack.append(gen.target)
                stack.append(gen.iter)
                stack.extend(gen.ifs)
        elif isinstance(cur, ast.DictComp):
            stack.append(cur.key)
            stack.append(cur.value)
            for gen in cur.generators:
                stack.append(gen.target)
                stack.append(gen.iter)
                stack.extend(gen.ifs)
        elif isinstance(cur, ast.Call):
            if isinstance(cur.func, ast.Name):
                if tainted_return_funcs and cur.func.id in tainted_return_funcs:
                    return True
                if cur.func.id in names:
                    return True
                stack.extend(cur.args)
                for kw in cur.keywords:
                    stack.append(kw.value)
            elif isinstance(cur.func, ast.Attribute):
                if tainted_return_funcs and cur.func.attr in tainted_return_funcs:
                    return True
                if allow_module_attr_read and mod_env is not None:
                    res = _resolve_module_attr(cur.func, mod_env)
                    if res is not None:
                        mod_p, attr = res
                        if (
                            mod_p in ALLOWED_MODULE_ATTR_MAP
                            and attr not in MUTATING_MODULE_CALLS
                            and (mod_p, attr) not in ALLOWED_SUBMODULE_PATHS
                            and not any(
                                part in {"fp", "libmp", "random", "ctypeslib", "testing", "io"}
                                for part in mod_p.split(".")
                            )
                        ):
                            for a in cur.args:
                                stack.append(a)
                            for kw in cur.keywords:
                                stack.append(kw.value)
                            continue
                stack.append(cur.func.value)
                stack.extend(cur.args)
                for kw in cur.keywords:
                    stack.append(kw.value)
            else:
                stack.append(cur.func)
                stack.extend(cur.args)
                for kw in cur.keywords:
                    stack.append(kw.value)
        else:
            stack.extend(ast.iter_child_nodes(cur))
    return False


def _has_non_immutable_default(fn_ast: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> bool:
    for d in fn_ast.args.defaults:
        if not _is_immutable_const_expr(d):
            return True
    for kd in fn_ast.args.kw_defaults:
        if kd is not None and not _is_immutable_const_expr(kd):
            return True
    return False


def _check_exempt_func_isolation(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    non_pure_top_targets: Set[str],
    non_pure_top_funcs: Set[str],
    exempt_func_names: Set[str],
    imported_module_aliases: Set[str],
    top_mod_env: Dict[str, str],
    immutable_builder_names: Set[str],
    is_verified_self_audit: bool,
    ast_and_path_aliases: Set[str],
    pure_data_classes: Set[str],
    exempt_shadow_blacklist: Set[str],
) -> str | None:
    if is_verified_self_audit:
        # Verified self-audit wrapper matches disk AST bit-for-bit; still verify no state/oracle leaks
        for sub in ast.walk(fn_node):
            if isinstance(sub, (ast.Global, ast.Nonlocal)):
                return "self-audit function uses global/nonlocal"
        return None

    ann_ids = _collect_annotation_node_ids(fn_node)
    all_nodes = list(ast.walk(fn_node))
    parent_of: Dict[int, ast.AST] = {}
    for p_nd in all_nodes:
        for ch_nd in ast.iter_child_nodes(p_nd):
            parent_of[id(ch_nd)] = p_nd

    for sub in all_nodes:
        if isinstance(sub, (ast.Global, ast.Nonlocal)):
            return "uses global/nonlocal statement"
        if isinstance(sub, (ast.Import, ast.ImportFrom)):
            return "uses nested import"
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            if _has_non_immutable_default(sub):
                return "uses non-immutable default parameter"
            for p_a in _all_function_params(sub.args):
                if p_a.arg in exempt_shadow_blacklist:
                    return f"shadows protected name '{p_a.arg}' in parameter"
            if not isinstance(sub, ast.Lambda):
                if sub is not fn_node and sub.name in exempt_shadow_blacklist:
                    return f"shadows protected name '{sub.name}' in nested definition"
                for b_nm in _collect_own_scope_bound_names(sub.body):
                    if b_nm in exempt_shadow_blacklist:
                        return f"shadows protected name '{b_nm}'"
            else:
                for b_nm in _collect_own_scope_bound_names([ast.Return(value=sub.body)]):
                    if b_nm in exempt_shadow_blacklist:
                        return f"shadows protected name '{b_nm}' in lambda"
        elif isinstance(sub, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for gen in sub.generators:
                for b_nm in _target_bound_names(gen.target):
                    if b_nm in exempt_shadow_blacklist:
                        return f"shadows protected name '{b_nm}' in comprehension"
        if isinstance(sub, ast.Name):
            low = sub.id.lower()
            if low in EXEMPT_FORBIDDEN_NAMES_LOW:
                return f"references forbidden escape primitive '{sub.id}'"
            if low == "object" and id(sub) not in ann_ids:
                return "references 'object' outside type annotation"
            if sub.id in ast_and_path_aliases or low == "__file__":
                return f"references restricted audit/IO identifier '{sub.id}'"
            if id(sub) not in ann_ids:
                par = parent_of.get(id(sub))
                if sub.id in imported_module_aliases:
                    if not (isinstance(par, ast.Attribute) and par.value is sub and isinstance(par.ctx, ast.Load)):
                        return f"bare module reference '{sub.id}' outside direct attribute access"
                if sub.id in pure_data_classes:
                    if not (isinstance(par, ast.Call) and par.func is sub):
                        return f"bare dataclass reference '{sub.id}' outside instantiation"
        elif isinstance(sub, ast.Attribute):
            low_attr = sub.attr.lower()
            if low_attr in EXEMPT_FORBIDDEN_NAMES_LOW:
                return f"accesses forbidden reflection/mutator attribute '.{sub.attr}'"
            mod_parts = _module_chain_parts(sub.value, top_mod_env)
            if mod_parts is not None and (
                sub.attr in {"fp", "libmp", "random", "ctypeslib", "testing", "io"}
                or any(p in {"fp", "libmp", "random", "ctypeslib", "testing", "io"} for p in mod_parts[1:])
            ):
                return f"accesses unsafe module attribute '.{sub.attr}'"
        elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
            if sub.func.id.lower() in {
                "object", "type", "super", "eval", "exec", "compile", "getattr", "setattr",
                "delattr", "__import__", "globals", "locals", "vars",
                "hasattr", "open", "input", "breakpoint", "dir",
            }:
                return f"calls forbidden primitive '{sub.func.id}'"

    # Signature/header nodes evaluate in module scope (before fn_node locals exist)
    header_roots: List[ast.AST] = (
        list(fn_node.decorator_list)
        + list(fn_node.args.defaults)
        + [d for d in fn_node.args.kw_defaults if d is not None]
        + (list(fn_node.type_params) if "type_params" in type(fn_node)._fields else [])
    )
    if fn_node.returns is not None:
        header_roots.append(fn_node.returns)
    for arg_n in _all_function_params(fn_node.args):
        if arg_n.annotation is not None:
            header_roots.append(arg_n.annotation)

    header_tainted_call_vars: Set[str] = set(non_pure_top_targets - immutable_builder_names)
    for h_root in header_roots:
        for h_sub in ast.walk(h_root):
            if isinstance(h_sub, ast.Attribute) and h_sub.attr in MUTATING_METHODS:
                if _expr_references_any(h_sub.value, non_pure_top_targets, non_pure_top_funcs, top_mod_env, allow_module_attr_read=False):
                    return f"accesses mutating method '.{h_sub.attr}' on module/non-pure state in signature"
            elif isinstance(h_sub, ast.Call):
                for arg_node in list(h_sub.args) + [kw.value for kw in h_sub.keywords]:
                    if _expr_references_any(arg_node, header_tainted_call_vars, non_pure_top_funcs, top_mod_env):
                        return "passes module/non-pure state into call in signature"
            elif isinstance(h_sub, ast.NamedExpr):
                if _expr_references_any(h_sub.value, non_pure_top_targets, non_pure_top_funcs, top_mod_env):
                    return "evaluates module/non-pure state in walrus inside signature"

    # Strict own-scope locals of fn_node (excluding nested defs/classes/lambdas/comprehensions)
    fn_own_locals: Set[str] = {p.arg for p in _all_function_params(fn_node.args)}
    fn_own_locals.update(_collect_own_scope_bound_names(fn_node.body))

    tainted_vars: Set[str] = set((non_pure_top_targets - fn_own_locals) | non_pure_top_funcs)
    tainted_data_vars: Set[str] = set(tainted_vars - imported_module_aliases - immutable_builder_names)
    local_tainted_return_funcs: Set[str] = set(non_pure_top_funcs)
    nested_funcs: Dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {
        sub.name: sub
        for sub in all_nodes
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub is not fn_node
    }
    mutating_callable_aliases: Set[str] = set()
    tainted_module_vars: Set[str] = set(imported_module_aliases)

    def _taint_func_params(fn_ast: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> bool:
        loc_changed = False
        for p_arg in _all_function_params(fn_ast.args):
            if p_arg.arg not in tainted_vars:
                tainted_vars.add(p_arg.arg)
                tainted_data_vars.add(p_arg.arg)
                loc_changed = True
        return loc_changed

    changed = True
    _ex_iters = 0
    _ex_max_iters = max(128, len(all_nodes) * 2 + 32)
    while changed and _ex_iters < _ex_max_iters:
        _ex_iters += 1
        changed = False
        any_tainted_used_now = any(
            isinstance(n, ast.Name) and n.id in tainted_vars for n in all_nodes
        )
        for sub in all_nodes:
            # NOTE: NO `and sub is not fn_node`! Defaults of fn_node itself taint its params too!
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                pos_args = list(sub.args.posonlyargs) + list(sub.args.args)
                n_def = len(sub.args.defaults)
                for arg_node, def_expr in zip(pos_args[len(pos_args) - n_def :], sub.args.defaults):
                    if _expr_references_any(def_expr, tainted_vars, local_tainted_return_funcs, top_mod_env):
                        if arg_node.arg not in tainted_vars:
                            tainted_vars.add(arg_node.arg)
                            tainted_data_vars.add(arg_node.arg)
                            changed = True
                for kw_node, kw_def in zip(sub.args.kwonlyargs, sub.args.kw_defaults):
                    if kw_def is not None and _expr_references_any(kw_def, tainted_vars, local_tainted_return_funcs, top_mod_env):
                        if kw_node.arg not in tainted_vars:
                            tainted_vars.add(kw_node.arg)
                            tainted_data_vars.add(kw_node.arg)
                            changed = True
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub is not fn_node:
                    for inner_n in ast.walk(sub):
                        if isinstance(inner_n, (ast.Return, ast.Yield, ast.YieldFrom)) and inner_n.value is not None:
                            if _expr_references_any(inner_n.value, tainted_vars, local_tainted_return_funcs, top_mod_env):
                                if sub.name not in local_tainted_return_funcs:
                                    local_tainted_return_funcs.add(sub.name)
                                    changed = True
            elif isinstance(sub, ast.ClassDef):
                if sub.name not in tainted_vars:
                    tainted_vars.add(sub.name)
                    tainted_data_vars.add(sub.name)
                    changed = True
                if sub.name not in local_tainted_return_funcs:
                    local_tainted_return_funcs.add(sub.name)
                    changed = True
            elif isinstance(sub, ast.Assign):
                is_mut_attr = (
                    isinstance(sub.value, ast.Attribute)
                    and sub.value.attr in MUTATING_METHODS
                    and (
                        _expr_references_any(sub.value.value, tainted_vars, local_tainted_return_funcs, top_mod_env, allow_module_attr_read=False)
                        or (
                            any_tainted_used_now
                            and isinstance(sub.value.value, ast.Name)
                            and sub.value.value.id in {"list", "dict", "set", "bytearray", "object"}
                        )
                    )
                )
                is_taint_rhs = _expr_references_any(sub.value, tainted_vars, local_tainted_return_funcs, top_mod_env)
                is_mod_rhs = _expr_references_any(sub.value, tainted_module_vars, None, top_mod_env)
                is_taint_fn_alias = isinstance(sub.value, ast.Name) and sub.value.id in local_tainted_return_funcs
                is_mut_alias_rhs = isinstance(sub.value, ast.Name) and sub.value.id in mutating_callable_aliases
                if is_taint_rhs or is_mut_attr or is_taint_fn_alias or is_mut_alias_rhs or is_mod_rhs:
                    is_data_rhs = is_taint_rhs and _expr_references_any(sub.value, tainted_data_vars, local_tainted_return_funcs, top_mod_env)
                    for tgt in sub.targets:
                        for nm in _target_bound_names(tgt) | _target_root_names(tgt):
                            if (is_taint_rhs or is_mut_attr or is_mut_alias_rhs) and nm not in tainted_vars:
                                tainted_vars.add(nm)
                                changed = True
                            if is_data_rhs and nm not in tainted_data_vars:
                                tainted_data_vars.add(nm)
                                changed = True
                            if is_mod_rhs and nm not in tainted_module_vars:
                                tainted_module_vars.add(nm)
                                changed = True
                            if (is_mut_attr or is_mut_alias_rhs) and nm not in mutating_callable_aliases:
                                mutating_callable_aliases.add(nm)
                                changed = True
                            if is_taint_fn_alias and nm not in local_tainted_return_funcs:
                                local_tainted_return_funcs.add(nm)
                                changed = True
            elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                if _expr_references_any(sub.value, tainted_vars, local_tainted_return_funcs, top_mod_env):
                    is_data_rhs = _expr_references_any(sub.value, tainted_data_vars, local_tainted_return_funcs, top_mod_env)
                    is_mod_rhs = _expr_references_any(sub.value, tainted_module_vars, None, top_mod_env)
                    for nm in _target_bound_names(sub.target) | _target_root_names(sub.target):
                        if nm not in tainted_vars:
                            tainted_vars.add(nm)
                            changed = True
                        if is_data_rhs and nm not in tainted_data_vars:
                            tainted_data_vars.add(nm)
                            changed = True
                        if is_mod_rhs and nm not in tainted_module_vars:
                            tainted_module_vars.add(nm)
                            changed = True
            elif isinstance(sub, ast.AugAssign):
                if _expr_references_any(sub.value, tainted_vars, local_tainted_return_funcs, top_mod_env):
                    is_data_rhs = _expr_references_any(sub.value, tainted_data_vars, local_tainted_return_funcs, top_mod_env)
                    is_mod_rhs = _expr_references_any(sub.value, tainted_module_vars, None, top_mod_env)
                    for nm in _target_bound_names(sub.target) | _target_root_names(sub.target):
                        if nm not in tainted_vars:
                            tainted_vars.add(nm)
                            changed = True
                        if is_data_rhs and nm not in tainted_data_vars:
                            tainted_data_vars.add(nm)
                            changed = True
                        if is_mod_rhs and nm not in tainted_module_vars:
                            tainted_module_vars.add(nm)
                            changed = True
            elif isinstance(sub, ast.NamedExpr):
                if _expr_references_any(sub.value, tainted_vars, local_tainted_return_funcs, top_mod_env):
                    nm = sub.target.id
                    if nm not in tainted_vars:
                        tainted_vars.add(nm)
                        changed = True
                    if _expr_references_any(sub.value, tainted_data_vars, local_tainted_return_funcs, top_mod_env) and nm not in tainted_data_vars:
                        tainted_data_vars.add(nm)
                        changed = True
                    if _expr_references_any(sub.value, tainted_module_vars, None, top_mod_env) and nm not in tainted_module_vars:
                        tainted_module_vars.add(nm)
                        changed = True
            elif isinstance(sub, (ast.For, ast.AsyncFor, ast.comprehension)):
                if _expr_references_any(sub.iter, tainted_vars, local_tainted_return_funcs, top_mod_env):
                    is_data_iter = _expr_references_any(sub.iter, tainted_data_vars, local_tainted_return_funcs, top_mod_env)
                    is_mod_iter = _expr_references_any(sub.iter, tainted_module_vars, None, top_mod_env)
                    for nm in _target_bound_names(sub.target) | _target_root_names(sub.target):
                        if nm not in tainted_vars:
                            tainted_vars.add(nm)
                            changed = True
                        if is_data_iter and nm not in tainted_data_vars:
                            tainted_data_vars.add(nm)
                            changed = True
                        if is_mod_iter and nm not in tainted_module_vars:
                            tainted_module_vars.add(nm)
                            changed = True
            elif isinstance(sub, (ast.With, ast.AsyncWith)):
                for item in sub.items:
                    if item.optional_vars is not None and _expr_references_any(item.context_expr, tainted_vars, local_tainted_return_funcs, top_mod_env):
                        is_data_ctx = _expr_references_any(item.context_expr, tainted_data_vars, local_tainted_return_funcs, top_mod_env)
                        is_mod_ctx = _expr_references_any(item.context_expr, tainted_module_vars, None, top_mod_env)
                        for nm in _target_bound_names(item.optional_vars) | _target_root_names(item.optional_vars):
                            if nm not in tainted_vars:
                                tainted_vars.add(nm)
                                changed = True
                            if is_data_ctx and nm not in tainted_data_vars:
                                tainted_data_vars.add(nm)
                                changed = True
                            if is_mod_ctx and nm not in tainted_module_vars:
                                tainted_module_vars.add(nm)
                                changed = True
            elif isinstance(sub, ast.Match):
                if _expr_references_any(sub.subject, tainted_vars, local_tainted_return_funcs, top_mod_env):
                    from_data = _expr_references_any(sub.subject, tainted_data_vars, local_tainted_return_funcs, top_mod_env)
                    from_mod = _expr_references_any(sub.subject, tainted_module_vars, None, top_mod_env)
                    for case in sub.cases:
                        for nm in _collect_pattern_bound_names(case.pattern):
                            if nm not in tainted_vars:
                                tainted_vars.add(nm)
                                changed = True
                            if from_data and nm not in tainted_data_vars:
                                tainted_data_vars.add(nm)
                                changed = True
                            if from_mod and nm not in tainted_module_vars:
                                tainted_module_vars.add(nm)
                                changed = True
            elif isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name) and sub.func.id in nested_funcs:
                    arg_exprs = list(sub.args) + [kw.value for kw in sub.keywords]
                    if any(_expr_references_any(ae, tainted_vars, local_tainted_return_funcs, top_mod_env) for ae in arg_exprs):
                        if _taint_func_params(nested_funcs[sub.func.id]):
                            changed = True
                elif isinstance(sub.func, ast.Lambda):
                    arg_exprs = list(sub.args) + [kw.value for kw in sub.keywords]
                    if any(_expr_references_any(ae, tainted_vars, local_tainted_return_funcs, top_mod_env) for ae in arg_exprs):
                        if _taint_func_params(sub.func):
                            changed = True

    if changed:
        return "fixed-point taint analysis exceeded safety bound (fail-closed)"

    any_tainted_used = any(isinstance(sub, ast.Name) and sub.id in tainted_vars for sub in all_nodes)
    call_tainted_vars = set(tainted_vars - immutable_builder_names)

    # Collect ALL locally bound names across fn_node and its nested scopes (for nested clean helpers)
    all_fn_local_bindings: Set[str] = set(fn_own_locals)
    for sub_n in all_nodes:
        if isinstance(sub_n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            all_fn_local_bindings.update(p.arg for p in _all_function_params(sub_n.args))
            if not isinstance(sub_n, ast.Lambda) and sub_n is not fn_node:
                all_fn_local_bindings.add(sub_n.name)
                all_fn_local_bindings.update(_collect_own_scope_bound_names(sub_n.body))
        elif isinstance(sub_n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for gen in sub_n.generators:
                all_fn_local_bindings.update(_target_bound_names(gen.target))

    def _check_target_mutation(tgt_expr: ast.AST, ctx_label: str) -> str | None:
        for elt in _iter_atomic_targets(tgt_expr):
            # Unconditionally reject ANY attribute write in exempt code
            if isinstance(elt, ast.Attribute):
                return f"{ctx_label} attribute '.{elt.attr}' inside exempt function"
            # Unconditionally reject ANY non-local subscript write (e.g. Box.val[0]=, get_box().val[0]=, g()[0]=, X[0]=)
            if isinstance(elt, ast.Subscript):
                if (
                    not isinstance(elt.value, ast.Name)
                    or elt.value.id in tainted_vars
                    or elt.value.id not in all_fn_local_bindings
                ):
                    return f"{ctx_label} non-local subscript write inside exempt function"
        return None

    for sub in all_nodes:
        if isinstance(sub, ast.Name):
            if sub.id in non_pure_top_funcs or (sub.id in non_pure_top_targets and sub.id not in fn_own_locals and sub.id not in imported_module_aliases and sub.id not in immutable_builder_names):
                return f"references non-pure module/helper/class target '{sub.id}'"
        if isinstance(sub, ast.Assign):
            for tgt in sub.targets:
                msg = _check_target_mutation(tgt, "assigns")
                if msg is not None:
                    return msg
        elif isinstance(sub, ast.AnnAssign):
            msg = _check_target_mutation(sub.target, "annot-assigns")
            if msg is not None:
                return msg
        elif isinstance(sub, ast.AugAssign):
            msg = _check_target_mutation(sub.target, "aug-assigns")
            if msg is not None:
                return msg
            if isinstance(sub.target, ast.Name) and sub.target.id in tainted_vars:
                return f"aug-assigns tainted module-state alias '{sub.target.id}'"
        elif isinstance(sub, ast.Delete):
            for tgt in sub.targets:
                msg = _check_target_mutation(tgt, "deletes")
                if msg is not None:
                    return msg
                for elt in _iter_atomic_targets(tgt):
                    if isinstance(elt, ast.Name) and elt.id in tainted_vars:
                        return f"deletes module variable '{elt.id}'"
        elif isinstance(sub, (ast.For, ast.AsyncFor, ast.comprehension)):
            msg = _check_target_mutation(sub.target, "for-assigns")
            if msg is not None:
                return msg
        elif isinstance(sub, (ast.With, ast.AsyncWith)):
            for item in sub.items:
                if item.optional_vars is not None:
                    msg = _check_target_mutation(item.optional_vars, "with-assigns")
                    if msg is not None:
                        return msg
        elif isinstance(sub, ast.Attribute) and sub.attr in MUTATING_METHODS:
            if _expr_references_any(sub.value, tainted_vars, local_tainted_return_funcs, top_mod_env, allow_module_attr_read=False):
                return f"accesses mutating method '.{sub.attr}' on module/non-pure state"
            if (
                any_tainted_used
                and isinstance(sub.value, ast.Name)
                and sub.value.id in {"list", "dict", "set", "bytearray", "object"}
            ):
                return f"accesses unbound mutating method '{sub.value.id}.{sub.attr}'"
            if not isinstance(sub.value, ast.Name) or sub.value.id not in all_fn_local_bindings:
                return f"accesses mutating method '.{sub.attr}' on non-local expression"
        elif isinstance(sub, ast.Call):
            all_call_args = list(sub.args) + [kw.value for kw in sub.keywords]
            if isinstance(sub.func, ast.Attribute):
                mod_parts = _module_chain_parts(sub.func.value, top_mod_env)
                if mod_parts is not None:
                    if (
                        sub.func.attr in MUTATING_MODULE_CALLS
                        or any(p in {"fp", "libmp", "random", "ctypeslib", "testing", "io"} for p in mod_parts[1:])
                    ):
                        return f"calls unsafe/mutating module attribute '.{sub.func.attr}'"
                elif _expr_references_any(sub.func.value, tainted_module_vars, None, top_mod_env, allow_module_attr_read=False):
                    return f"calls method '.{sub.func.attr}' on aliased module state"
                if sub.func.attr in MUTATING_METHODS:
                    if _expr_references_any(sub.func.value, tainted_vars, local_tainted_return_funcs, top_mod_env, allow_module_attr_read=False):
                        return f"calls mutating method '.{sub.func.attr}' on module/non-pure state"
                    for arg_node in all_call_args:
                        if _expr_references_any(arg_node, tainted_vars, local_tainted_return_funcs, top_mod_env):
                            return f"passes module state into mutating method '.{sub.func.attr}'"
            elif isinstance(sub.func, ast.Name):
                if sub.func.id in mutating_callable_aliases:
                    return f"calls aliased mutating method '{sub.func.id}'"
                if sub.func.id in non_pure_top_funcs:
                    return f"calls non-pure helper '{sub.func.id}'"
                if sub.func.id in exempt_func_names:
                    for arg_node in all_call_args:
                        if _expr_references_any(arg_node, call_tainted_vars, local_tainted_return_funcs, top_mod_env):
                            return f"passes module state to exempt helper '{sub.func.id}'"
            elif _expr_references_any(sub.func, mutating_callable_aliases, None, None):
                return "calls aliased mutating callable"

            for arg_node in all_call_args:
                if _expr_references_any(arg_node, tainted_data_vars, local_tainted_return_funcs, top_mod_env):
                    return "passes non-local state into call"
                if _expr_references_any(arg_node, call_tainted_vars, local_tainted_return_funcs, top_mod_env):
                    return "passes module/global state into call"
    return None


# ============================================================================
# Priority 1 & Priority 3: Unified Strict Lexical & Static-Numeric Auditor
# ============================================================================

def audit_source_ast_prime_free(
    source_code: str,
    entry_names: Sequence[str] | None = None,
    exempt_names: Sequence[str] | None = None,
    *,
    raise_on_failure: bool = True,
    missing_entry_as_violation: bool = False,
) -> Dict[str, Any]:
    """
    Audit Python source code using the unified construction-tight prime-free AST firewall.
    """
    tree = ast.parse(source_code)

    docstring_nodes: Set[int] = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
                if isinstance(n.body[0].value.value, str):
                    docstring_nodes.add(id(n.body[0].value))

    violations: List[str] = []
    convergence_failures: List[str] = []

    # Bypass 1 (E16): Forbid ANY assignment, shadowing, deletion, or mutation of `__name__`
    # anywhere in the AST (including top-level, exempt, non-exempt, and __main__ blocks).
    for _nd in ast.walk(tree):
        _bad_name_rebind = False
        if isinstance(_nd, ast.Name) and _nd.id == "__name__" and isinstance(_nd.ctx, (ast.Store, ast.Del)):
            _bad_name_rebind = True
        elif isinstance(_nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and _nd.name == "__name__":
            _bad_name_rebind = True
        elif isinstance(_nd, ast.arg) and _nd.arg == "__name__":
            _bad_name_rebind = True
        elif isinstance(_nd, (ast.Global, ast.Nonlocal)) and "__name__" in _nd.names:
            _bad_name_rebind = True
        elif isinstance(_nd, ast.Import) and any((al.asname or al.name.split(".", 1)[0]) == "__name__" for al in _nd.names):
            _bad_name_rebind = True
        elif isinstance(_nd, ast.ImportFrom) and any((al.asname or al.name) == "__name__" for al in _nd.names):
            _bad_name_rebind = True
        elif isinstance(_nd, ast.ExceptHandler) and _nd.name == "__name__":
            _bad_name_rebind = True
        elif isinstance(_nd, (ast.MatchAs, ast.MatchStar)) and _nd.name == "__name__":
            _bad_name_rebind = True
        elif isinstance(_nd, ast.MatchMapping) and _nd.rest == "__name__":
            _bad_name_rebind = True
        elif isinstance(_nd, (ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple)) and _nd.name == "__name__":
            _bad_name_rebind = True
        elif isinstance(_nd, ast.TypeAlias) and isinstance(_nd.name, ast.Name) and _nd.name.id == "__name__":
            _bad_name_rebind = True
        if _bad_name_rebind:
            violations.append("<module>: assignment, shadowing, or mutation of '__name__' is forbidden")
            break

    flat_top_stmts: List[Tuple[ast.stmt, bool]] = []
    for idx, stmt in enumerate(tree.body):
        if (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue
        if _is_main_guard(stmt):
            for else_stmt in stmt.orelse:
                flat_top_stmts.append((else_stmt, False))
            continue
        flat_top_stmts.append((stmt, True))

    top_funcs: Dict[str, List[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
    top_class_map: Dict[str, List[ast.ClassDef]] = {}
    for stmt, is_direct_top in flat_top_stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_funcs.setdefault(stmt.name, []).append(stmt)
        elif isinstance(stmt, ast.ClassDef):
            top_class_map.setdefault(stmt.name, []).append(stmt)
        else:
            # Forbid conditional FunctionDef / AsyncFunctionDef / ClassDef inside top-level control flow
            st_stack: List[ast.AST] = list(ast.iter_child_nodes(stmt))
            while st_stack:
                ch = st_stack.pop()
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    violations.append(f"<module>: conditional top-level definition '{ch.name}' is forbidden")
                    continue
                if isinstance(ch, ast.stmt):
                    st_stack.extend(ast.iter_child_nodes(ch))

    # Priority 2: Unconditionally reject duplicate top-level def / async def / class redefinitions
    for fn_nm, fn_list in sorted(top_funcs.items()):
        if len(fn_list) > 1:
            violations.append(f"<module>: duplicate top-level function redefinition '{fn_nm}'")
    for cls_nm, cls_list in sorted(top_class_map.items()):
        if len(cls_list) > 1:
            violations.append(f"<module>: duplicate top-level class redefinition '{cls_nm}'")

    unique_top_funcs: Dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {
        nm: fn_list[0] for nm, fn_list in top_funcs.items() if len(fn_list) == 1
    }
    top_class_nodes: List[ast.ClassDef] = [cls_list[0] for cls_list in top_class_map.values()]
    top_classes: Set[str] = set(top_class_map.keys())

    # Verified self-audit exact AST dumps against actual on-disk wrappers
    self_func_dumps: Dict[str, str] = {}
    guard_dir = Path(__file__).resolve().parent
    for ref_path in (
        guard_dir / "local_origin_and_nogo.py",
        guard_dir.parent / "supplement" / "prime_free_emergence.py",
    ):
        if ref_path.exists():
            try:
                ref_tree = ast.parse(ref_path.read_text(encoding="utf-8"))
                for st in ref_tree.body:
                    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name in SELF_AUDIT_EXACT_NAMES:
                        self_func_dumps[st.name] = ast.dump(st)
            except OSError:
                pass

    verified_self_audit_funcs: Set[str] = set()
    for nm in SELF_AUDIT_EXACT_NAMES:
        fn_node = unique_top_funcs.get(nm)
        if fn_node is not None and ast.dump(fn_node) == self_func_dumps.get(nm):
            verified_self_audit_funcs.add(nm)

    def _is_exempt_name(name: str) -> bool:
        if exempt_names is not None:
            return name in set(exempt_names)
        if name in verified_self_audit_funcs:
            return True
        if name in {
            "verify_conrey_li_obstruction",
            "main",
            "summarize_minimal_emergence_triad",
            "verify_bellissard_diagnostics_suite",
        }:
            return True
        if name.endswith("_oracle"):
            return True
        if name.startswith(("run_", "diagnose_")):
            return True
        return False

    # Collect top-level imports & builder tuple hygiene
    top_stmts_only = [st for st, _ in flat_top_stmts]
    module_var_names: Set[str] = _collect_own_scope_bound_names(top_stmts_only)
    top_mod_env: Dict[str, str] = {}
    imported_module_aliases: Set[str] = set()
    allowed_from_imported_symbols: Set[str] = set()
    allowed_from_imported_callables: Set[str] = set()
    from_origin: Dict[str, Tuple[str, str]] = {}
    top_typing_names: Set[str] = set()
    dataclass_names: Set[str] = set()

    def _count_name_bindings_or_mutations(
        node: ast.AST,
        target_name: str,
        inside_func_or_class: bool = False,
    ) -> int:
        count = 0
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not inside_func_or_class and node.name == target_name:
                count += 1
            for child in ast.iter_child_nodes(node):
                count += _count_name_bindings_or_mutations(child, target_name, inside_func_or_class=True)
            return count
        if isinstance(node, ast.Global) and target_name in node.names:
            count += 1
        elif isinstance(node, ast.Nonlocal) and target_name in node.names:
            count += 1
        elif isinstance(node, ast.Delete):
            for tgt in node.targets:
                if not inside_func_or_class and target_name in _target_bound_names(tgt):
                    count += 1
                else:
                    for elt in _iter_atomic_targets(tgt):
                        if isinstance(elt, (ast.Attribute, ast.Subscript)) and _root_name_of_expr(elt) == target_name:
                            count += 1
        elif isinstance(node, ast.Attribute) and node.attr in MUTATING_METHODS and _root_name_of_expr(node.value) == target_name:
            count += 1
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in MUTATING_METHODS
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in {"list", "dict", "set", "bytearray"}
            ):
                args_to_check = node.args if any(isinstance(a, ast.Starred) for a in node.args) else node.args[:1]
                for arg_node in args_to_check:
                    if _root_name_of_expr(arg_node) == target_name:
                        count += 1
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if not inside_func_or_class and target_name in _target_bound_names(tgt):
                    count += 1
                else:
                    for elt in _iter_atomic_targets(tgt):
                        if isinstance(elt, (ast.Attribute, ast.Subscript)) and _root_name_of_expr(elt) == target_name:
                            count += 1
        elif isinstance(node, ast.AnnAssign):
            if not inside_func_or_class and target_name in _target_bound_names(node.target):
                count += 1
            else:
                for elt in _iter_atomic_targets(node.target):
                    if isinstance(elt, (ast.Attribute, ast.Subscript)) and _root_name_of_expr(elt) == target_name:
                        count += 1
        elif isinstance(node, ast.AugAssign):
            if not inside_func_or_class and target_name in _target_bound_names(node.target):
                count += 1
            else:
                for elt in _iter_atomic_targets(node.target):
                    if isinstance(elt, (ast.Attribute, ast.Subscript)) and _root_name_of_expr(elt) == target_name:
                        count += 1
        elif not inside_func_or_class:
            if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)) and target_name in _target_bound_names(node.target):
                count += 1
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None and target_name in _target_bound_names(item.optional_vars):
                        count += 1
            elif isinstance(node, ast.ExceptHandler) and node.name == target_name:
                count += 1
            elif isinstance(node, ast.MatchAs) and node.name == target_name:
                count += 1
            elif isinstance(node, ast.MatchStar) and node.name == target_name:
                count += 1
            elif isinstance(node, ast.MatchMapping) and node.rest == target_name:
                count += 1
            elif isinstance(node, ast.NamedExpr) and node.target.id == target_name:
                count += 1
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if (alias.asname or alias.name.split(".", 1)[0]) == target_name:
                        count += 1
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name != "*" and (alias.asname or alias.name) == target_name:
                        count += 1
        for child in ast.iter_child_nodes(node):
            count += _count_name_bindings_or_mutations(child, target_name, inside_func_or_class=inside_func_or_class)
        return count

    top_level_non_exempt: List[Tuple[str, ast.AST, bool]] = []
    exempt_func_nodes: List[ast.FunctionDef | ast.AsyncFunctionDef] = []
    compat_alias_entries: List[Tuple[int, int]] = []
    pure_builder_defs: List[Tuple[int, ast.AST]] = []
    pure_builder_touch_count = 0
    prime_free_touch_count = 0
    local_builder_defs: List[Tuple[int, ast.AST]] = []
    local_builder_touch_count = 0

    for stmt_idx, (stmt, is_direct_top) in enumerate(flat_top_stmts):
        pure_builder_touch_count += _count_name_bindings_or_mutations(stmt, "PURE_INTEGER_BUILDERS")
        prime_free_touch_count += _count_name_bindings_or_mutations(stmt, "PRIME_FREE_BUILDERS")
        local_builder_touch_count += _count_name_bindings_or_mutations(stmt, "LOCAL_PHYSICAL_CONSTRUCTORS")

        if is_direct_top and isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bound_mod = alias.asname or alias.name.split(".", 1)[0]
                if alias.name in ALLOWED_TOP_MODULES:
                    resolved = alias.name.split(".", 1)[0] if not alias.asname else alias.name
                    if bound_mod in top_mod_env and top_mod_env[bound_mod] != resolved:
                        violations.append(f"<module-import>: conflicting module binding for '{bound_mod}'")
                    imported_module_aliases.add(bound_mod)
                    top_mod_env[bound_mod] = resolved
        elif is_direct_top and isinstance(stmt, ast.ImportFrom):
            mod_name = stmt.module or ""
            if stmt.level == 0 and mod_name in ALLOWED_IMPORT_FROM_EXPORTS:
                for alias in stmt.names:
                    if alias.name != "*" and alias.name in ALLOWED_IMPORT_FROM_EXPORTS[mod_name]:
                        bound_sym = alias.asname or alias.name
                        allowed_from_imported_symbols.add(bound_sym)
                        from_origin[bound_sym] = (mod_name, alias.name)
                        if mod_name == "typing":
                            top_typing_names.add(bound_sym)
                        elif (mod_name, alias.name) in ALLOWED_SUBMODULE_PATHS:
                            sub_path = ALLOWED_SUBMODULE_PATHS[(mod_name, alias.name)]
                            if bound_sym in top_mod_env and top_mod_env[bound_sym] != sub_path:
                                violations.append(f"<module-import>: conflicting submodule binding for '{bound_sym}'")
                            imported_module_aliases.add(bound_sym)
                            top_mod_env[bound_sym] = sub_path
                        else:
                            allowed_from_imported_callables.add(bound_sym)
                            if mod_name == "dataclasses" and alias.name == "dataclass":
                                dataclass_names.add(bound_sym)

        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_exempt_name(stmt.name):
                exempt_func_nodes.append(stmt)
            else:
                top_level_non_exempt.append((stmt.name, stmt, False))
        else:
            if (
                is_direct_top
                and isinstance(stmt, ast.Assign)
                and not ("type_comment" in type(stmt)._fields and stmt.type_comment)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == "PRIME_FREE_BUILDERS"
                and isinstance(stmt.value, ast.Name)
                and stmt.value.id == "PURE_INTEGER_BUILDERS"
            ):
                compat_alias_entries.append((stmt_idx, id(stmt)))
            elif is_direct_top and (
                (
                    isinstance(stmt, ast.Assign)
                    and not ("type_comment" in type(stmt)._fields and stmt.type_comment)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "PURE_INTEGER_BUILDERS"
                )
                or (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == "PURE_INTEGER_BUILDERS"
                    and stmt.value is not None
                )
            ):
                rhs_expr = stmt.value
                if isinstance(rhs_expr, ast.Tuple) and all(
                    isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    for elt in rhs_expr.elts
                ):
                    pure_builder_defs.append((stmt_idx, stmt))
            elif is_direct_top and (
                (
                    isinstance(stmt, ast.Assign)
                    and not ("type_comment" in type(stmt)._fields and stmt.type_comment)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "LOCAL_PHYSICAL_CONSTRUCTORS"
                )
                or (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == "LOCAL_PHYSICAL_CONSTRUCTORS"
                    and stmt.value is not None
                )
            ):
                rhs_expr = stmt.value
                if isinstance(rhs_expr, ast.Tuple) and all(
                    isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    for elt in rhs_expr.elts
                ):
                    local_builder_defs.append((stmt_idx, stmt))
            scope_lbl = "<module-import>" if (is_direct_top and isinstance(stmt, (ast.Import, ast.ImportFrom))) else "<module>"
            top_level_non_exempt.append((scope_lbl, stmt, is_direct_top and isinstance(stmt, (ast.Import, ast.ImportFrom))))

    # Check missing entrypoints
    entry_list: List[str] | None = list(entry_names) if entry_names is not None else None
    if entry_list is not None:
        missing = [name for name in entry_list if name not in top_funcs]
        if missing:
            if missing_entry_as_violation:
                for fn_name in missing:
                    violations.append(f"Missing target builder function: {fn_name}")
            else:
                raise ValueError(f"Requested AST audit entrypoints not found: {missing}")

    immutable_builder_names: Set[str] = set()
    if len(local_builder_defs) == 1 and local_builder_touch_count == 1:
        immutable_builder_names.add("LOCAL_PHYSICAL_CONSTRUCTORS")
    elif local_builder_touch_count > 0 or local_builder_defs:
        violations.append("LOCAL_PHYSICAL_CONSTRUCTORS must be a single immutable tuple of strings with zero writes")

    if len(pure_builder_defs) == 1 and pure_builder_touch_count == 1:
        immutable_builder_names.add("PURE_INTEGER_BUILDERS")
    elif pure_builder_touch_count > 0 or pure_builder_defs:
        violations.append("PURE_INTEGER_BUILDERS must be a single immutable tuple of strings with zero writes")

    if prime_free_touch_count > 0 or compat_alias_entries:
        if (
            len(compat_alias_entries) == 1
            and prime_free_touch_count == 1
            and len(pure_builder_defs) == 1
            and pure_builder_touch_count == 1
            and pure_builder_defs[0][0] < compat_alias_entries[0][0]
        ):
            immutable_builder_names.add("PRIME_FREE_BUILDERS")
        else:
            violations.append("PRIME_FREE_BUILDERS must be a single immutable alias of PURE_INTEGER_BUILDERS")

    immutable_from_imports: Set[str] = {
        sym
        for sym in allowed_from_imported_symbols
        if sum(_count_name_bindings_or_mutations(st, sym) for st, _ in flat_top_stmts) == 1
    }

    # Reject any top-level rebinding, cross-kind conflict, deletion, or `global` mutation of top-level defs/classes
    for def_nm in sorted(set(top_funcs.keys()) | top_classes):
        touch_cnt = sum(_count_name_bindings_or_mutations(st, def_nm) for st, _ in flat_top_stmts)
        if touch_cnt > 1:
            violations.append(f"<module>: rebinding/mutation of top-level definition '{def_nm}' is forbidden")

    # Priority 2: Classify strict pure-data dataclasses vs mutable/method classes (NO clean_top_classes subtraction!)
    pure_data_classes: Set[str] = {
        cls_node.name
        for cls_node in top_class_nodes
        if _is_strict_pure_data_dataclass(cls_node, dataclass_names, top_mod_env)
    }
    mutable_or_method_classes: Set[str] = top_classes - pure_data_classes

    top_func_names_set: Set[str] = set(top_funcs.keys())
    top_data_vars: Set[str] = set(
        module_var_names
        - top_func_names_set
        - top_classes
        - top_typing_names
        - imported_module_aliases
        - immutable_builder_names
        - immutable_from_imports
    )

    # Transitive pure-constant-only helper & mutable target classification
    non_pure_top_targets: Set[str] = set(top_data_vars | mutable_or_method_classes)
    non_pure_top_funcs: Set[str] = set(mutable_or_method_classes)

    for nm, fn_node in unique_top_funcs.items():
        if nm in verified_self_audit_funcs:
            continue
        if isinstance(fn_node, ast.AsyncFunctionDef) or _has_non_immutable_default(fn_node):
            non_pure_top_funcs.add(nm)
            continue
        nested_fn_names: Set[str] = {
            inner.name
            for inner in ast.walk(fn_node)
            if isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef)) and inner is not fn_node
        }
        for sub in ast.walk(fn_node):
            if isinstance(sub, (ast.Global, ast.Nonlocal, ast.Import, ast.ImportFrom, ast.ClassDef, ast.Yield, ast.YieldFrom)):
                non_pure_top_funcs.add(nm)
                break
            if isinstance(sub, ast.Attribute) and not isinstance(sub.ctx, ast.Load):
                non_pure_top_funcs.add(nm)
                break
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and sub is not fn_node:
                if _has_non_immutable_default(sub):
                    non_pure_top_funcs.add(nm)
                    break
            if isinstance(sub, ast.Return) and sub.value is not None:
                if any(
                    isinstance(r_sub, ast.Lambda)
                    or (isinstance(r_sub, ast.Name) and r_sub.id in nested_fn_names)
                    for r_sub in ast.walk(sub.value)
                ):
                    non_pure_top_funcs.add(nm)
                    break

    purity_changed = True
    _purity_iters = 0
    _max_purity_iters = max(128, len(unique_top_funcs) * 4 + 32)
    while purity_changed and _purity_iters < _max_purity_iters:
        _purity_iters += 1
        purity_changed = False
        for nm, fn_node in unique_top_funcs.items():
            if nm in verified_self_audit_funcs or nm in non_pure_top_funcs:
                continue
            fn_own = {p.arg for p in _all_function_params(fn_node.args)} | _collect_own_scope_bound_names(fn_node.body)
            external_bad = (non_pure_top_targets - fn_own) | non_pure_top_funcs
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.Name) and sub.id in external_bad:
                    non_pure_top_funcs.add(nm)
                    purity_changed = True
                    break
    if purity_changed:
        for nm in unique_top_funcs:
            if nm not in verified_self_audit_funcs:
                non_pure_top_funcs.add(nm)
        convergence_failures.append("<module>: helper purity fixed-point did not converge (fail-closed)")

    # Determine tainted functions & isolate exempt functions
    tainted_funcs: Set[str] = {name for name in top_funcs if not _is_exempt_name(name)}
    work_queue: List[str] = sorted(tainted_funcs)

    if entry_list is not None:
        for name in entry_list:
            if name in top_funcs and name not in tainted_funcs:
                tainted_funcs.add(name)
                work_queue.append(name)

    exempt_func_names: Set[str] = {fn_node.name for fn_node in exempt_func_nodes}
    ast_and_path_aliases: Set[str] = {"ast", "Path"}
    exempt_shadow_blacklist: Set[str] = (
        imported_module_aliases
        | allowed_from_imported_symbols
        | pure_data_classes
        | ast_and_path_aliases
        | ALLOWED_BUILTINS
        | DISALLOWED_BUILTINS
        | {"str", "object", "__name__"}
    )

    for fn_node in exempt_func_nodes:
        is_verified_audit = fn_node.name in verified_self_audit_funcs
        iso_reason = _check_exempt_func_isolation(
            fn_node=fn_node,
            non_pure_top_targets=non_pure_top_targets,
            non_pure_top_funcs=non_pure_top_funcs,
            exempt_func_names=exempt_func_names,
            imported_module_aliases=imported_module_aliases,
            top_mod_env=top_mod_env,
            immutable_builder_names=immutable_builder_names,
            is_verified_self_audit=is_verified_audit,
            ast_and_path_aliases=ast_and_path_aliases,
            pure_data_classes=pure_data_classes,
            exempt_shadow_blacklist=exempt_shadow_blacklist,
        )
        if iso_reason is not None:
            violations.append(f"{fn_node.name}: exempt function {iso_reason}")
            if fn_node.name not in tainted_funcs:
                tainted_funcs.add(fn_node.name)
                work_queue.append(fn_node.name)
        if is_verified_audit:
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.Name) and sub.id.lower() in {
                    "mp", "np", "mpmath", "numpy", "scipy", "special",
                    "zeta", "zetazero", "hurwitz", "nzeros", "backlunds", "grampoint",
                }:
                    violations.append(f"{fn_node.name}: self-audit function must not reference '{sub.id}'")
                elif isinstance(sub, ast.Attribute) and sub.attr.lower() in {
                    "zeta", "zetazero", "hurwitz", "nzeros", "backlunds", "grampoint",
                }:
                    violations.append(f"{fn_node.name}: self-audit function must not access '.{sub.attr}'")
        elif fn_node.name not in tainted_funcs:
            sig_nodes: List[ast.AST] = (
                list(fn_node.decorator_list)
                + list(fn_node.args.defaults)
                + [d for d in fn_node.args.kw_defaults if d is not None]
                + (list(fn_node.type_params) if "type_params" in type(fn_node)._fields else [])
            )
            if fn_node.returns is not None:
                sig_nodes.append(fn_node.returns)
            for sn in sig_nodes:
                for ref in _extract_local_call_targets(sn):
                    if ref in top_funcs and ref not in tainted_funcs:
                        tainted_funcs.add(ref)
                        work_queue.append(ref)

    for _, stmt_node, _ in top_level_non_exempt:
        for ref in _extract_local_call_targets(stmt_node):
            if ref in top_funcs and ref not in tainted_funcs:
                tainted_funcs.add(ref)
                work_queue.append(ref)

    while work_queue:
        cur = work_queue.pop(0)
        for fn_node in top_funcs.get(cur, ()):
            for ref in _extract_local_call_targets(fn_node):
                if ref in top_funcs and ref not in tainted_funcs:
                    tainted_funcs.add(ref)
                    work_queue.append(ref)

    # Shadowing blacklist in every non-exempt scope
    forbidden_shadow_names: Set[str] = (
        imported_module_aliases
        | allowed_from_imported_symbols
        | ast_and_path_aliases
        | ALLOWED_BUILTINS
        | DISALLOWED_BUILTINS
        | {"str", "object", "__name__"}
    )

    # Identify all numeric cast symbols (by name or module.attr)
    cast_from_names: Set[str] = set()
    mp_cast_from_names: Set[str] = set()
    for sym, (m_n, s_n) in from_origin.items():
        if m_n == "numpy" and s_n in NP_NUMERIC_CAST_ATTRS:
            cast_from_names.add(sym)
        elif m_n == "mpmath" and s_n in MP_NUMERIC_CAST_ATTRS:
            mp_cast_from_names.add(sym)

    def _is_cast_callable_expr(expr: ast.AST) -> Tuple[str, bool] | None:
        """Return `(kind, is_seq_cast)` where kind is `'builtin_np'` or `'mp'`, or None."""
        if isinstance(expr, ast.Name):
            if expr.id in BUILTIN_NUMERIC_CASTS:
                return ("builtin_np", False)
            if expr.id in cast_from_names:
                _, sym_n = from_origin[expr.id]
                return ("builtin_np", sym_n not in NP_SCALAR_CAST_ATTRS)
            if expr.id in mp_cast_from_names:
                _, sym_n = from_origin[expr.id]
                return ("mp", sym_n == "matrix")
        elif isinstance(expr, ast.Attribute):
            res = _resolve_module_attr(expr, top_mod_env)
            if res is not None:
                mod_p, attr = res
                if mod_p == "numpy" and attr in NP_NUMERIC_CAST_ATTRS:
                    return ("builtin_np", attr not in NP_SCALAR_CAST_ATTRS)
                if mod_p in {"mpmath", "mpmath.mp", "mpmath.iv"} and attr in MP_NUMERIC_CAST_ATTRS:
                    return ("mp", attr == "matrix")
        return None

    def _is_library_callable_expr(expr: ast.AST) -> Tuple[str, str] | None:
        """
        Return `(mod_p, attr)` if `expr` resolves to an allowlisted numeric/array
        library callable (`math`, `cmath`, `scipy.special`, `numpy*`, `mpmath*`),
        excluding scalar constants, submodules, and `ndarray`/`dps`.
        """
        mod_p: str | None = None
        attr: str | None = None
        if isinstance(expr, ast.Name) and expr.id in from_origin:
            mod_p, attr = from_origin[expr.id]
        elif isinstance(expr, ast.Attribute):
            res = _resolve_module_attr(expr, top_mod_env)
            if res is not None:
                mod_p, attr = res
        if mod_p is None or attr is None:
            return None
        if mod_p not in {
            "math", "cmath", "scipy.special",
            "numpy", "numpy.linalg", "numpy.polynomial.legendre",
            "mpmath", "mpmath.mp", "mpmath.iv",
        }:
            return None
        allowed = ALLOWED_MODULE_ATTR_MAP.get(mod_p)
        if allowed is None or attr not in allowed:
            return None
        if (mod_p, attr) in ALLOWED_SUBMODULE_PATHS:
            return None
        if attr in SAFE_MODULE_SCALAR_CONSTANTS or attr in {"dps", "ndarray"}:
            return None
        return mod_p, attr

    def _is_pure_library_ho_callback(expr: ast.AST) -> bool:
        lib = _is_library_callable_expr(expr)
        if lib is None:
            return False
        _, attr = lib
        if attr in MUTATING_MODULE_CALLS or attr in {"fill_diagonal", "workdps", "extradps"}:
            return False
        return True

    def _is_valid_dtype_expr(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Name):
            if expr.id in ALLOWED_NUMERIC_BUILTIN_DTYPES:
                return True
            if expr.id in from_origin and from_origin[expr.id][0] == "numpy" and from_origin[expr.id][1] in ALLOWED_NUMERIC_NP_DTYPES:
                return True
            return False
        if isinstance(expr, ast.Attribute):
            res = _resolve_module_attr(expr, top_mod_env)
            return res is not None and res[0] == "numpy" and res[1] in ALLOWED_NUMERIC_NP_DTYPES
        return False

    # ------------------------------------------------------------------------
    # Priority 3: Closed Static Numeric Type Checker & Interprocedural Analysis
    # ------------------------------------------------------------------------

    def _always_returns_or_raises(stmts: Sequence[ast.stmt]) -> bool:
        for st in stmts:
            if isinstance(st, ast.Return) and st.value is not None:
                return True
            if isinstance(st, ast.Raise):
                return True
            if isinstance(st, (ast.With, ast.AsyncWith)):
                if _always_returns_or_raises(st.body):
                    return True
            if isinstance(st, ast.If) and st.orelse:
                if _always_returns_or_raises(st.body) and _always_returns_or_raises(st.orelse):
                    return True
        return False

    # Pre-seed required numeric parameters from explicit numeric annotations
    func_param_list: Dict[str, List[str]] = {}
    func_param_arities: Dict[str, Tuple[int, int | None, bool]] = {}
    func_param_decl_types: Dict[str, Dict[str, str | None]] = {}
    func_type_var_envs: Dict[str, Dict[str, str]] = {}
    required_numeric_params: Dict[str, Dict[str, str]] = {}
    func_return_types: Dict[str, str | None] = {}

    def _is_pure_numeric_const_default(expr: ast.AST | None, depth: int = 0) -> bool:
        if expr is None or depth > 24:
            return False
        if isinstance(expr, ast.Constant):
            return isinstance(expr.value, (int, float, complex, bool))
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub, ast.Invert)):
            return isinstance(expr.operand, ast.Constant) and isinstance(expr.operand.value, (int, float, complex)) and not isinstance(expr.operand.value, bool)
        if isinstance(expr, ast.Tuple):
            return all(_is_pure_numeric_const_default(elt, depth + 1) for elt in expr.elts)
        return False

    def _declared_param_types(
        fn_args: ast.arguments,
        type_var_env: Dict[str, str] | None = None,
    ) -> Tuple[List[str], Dict[str, str | None], Dict[str, str]]:
        pos_names = [a.arg for a in list(fn_args.posonlyargs) + list(fn_args.args)]
        decl_map: Dict[str, str | None] = {}
        req_map: Dict[str, str] = {}

        all_pos = list(fn_args.posonlyargs) + list(fn_args.args)
        pos_def_start = len(all_pos) - len(fn_args.defaults)
        for idx, arg_n in enumerate(all_pos):
            ann_t = _annotation_static_type(arg_n.annotation, top_mod_env, from_origin, type_var_env)
            if idx >= pos_def_start:
                def_e = fn_args.defaults[idx - pos_def_start]
                if isinstance(def_e, ast.Constant) and def_e.value is None:
                    if ann_t not in {T_MAYBE_NONE, T_MAYBE_NONE_ARRAY}:
                        ann_t = None
                elif not _is_pure_numeric_const_default(def_e):
                    ann_t = None
            decl_map[arg_n.arg] = ann_t
            if ann_t in _ANY_STATIC_PARAM_TYPES:
                req_map[arg_n.arg] = ann_t

        for arg_n, kw_def in zip(fn_args.kwonlyargs, fn_args.kw_defaults):
            ann_t = _annotation_static_type(arg_n.annotation, top_mod_env, from_origin, type_var_env)
            if kw_def is not None:
                if isinstance(kw_def, ast.Constant) and kw_def.value is None:
                    if ann_t not in {T_MAYBE_NONE, T_MAYBE_NONE_ARRAY}:
                        ann_t = None
                elif not _is_pure_numeric_const_default(kw_def):
                    ann_t = None
            decl_map[arg_n.arg] = ann_t
            if ann_t in _ANY_STATIC_PARAM_TYPES:
                req_map[arg_n.arg] = ann_t

        if fn_args.vararg is not None:
            decl_map[fn_args.vararg.arg] = None
        if fn_args.kwarg is not None:
            decl_map[fn_args.kwarg.arg] = None
        return pos_names, decl_map, req_map

    for nm, fn_node in unique_top_funcs.items():
        if _is_exempt_name(nm) and nm not in tainted_funcs:
            continue
        tv_env = _resolve_type_var_env(getattr(fn_node, "type_params", ()), None, top_mod_env, from_origin)
        func_type_var_envs[nm] = tv_env
        pos_names, decl_map, req_map = _declared_param_types(fn_node.args, type_var_env=tv_env)
        func_param_list[nm] = pos_names
        func_param_arities[nm] = _fn_args_arity(fn_node.args)
        func_param_decl_types[nm] = decl_map
        required_numeric_params[nm] = req_map

    def _is_scalar_returning_call(call_node: ast.Call) -> bool:
        if isinstance(call_node.func, ast.Name):
            fn_id = call_node.func.id
            if fn_id in {"len", "bool", "int", "float", "complex", "abs", "round", "pow", "divmod", "range"}:
                return True
            if fn_id == "sum":
                return len(call_node.args) == 1 and not call_node.keywords and not any(isinstance(a, ast.Starred) for a in call_node.args)
            if fn_id in from_origin:
                m_n, s_n = from_origin[fn_id]
                if m_n in {"math", "cmath"}:
                    return True
                if m_n == "mpmath" and s_n in MP_SCALAR_CAST_ATTRS:
                    return True
        elif isinstance(call_node.func, ast.Attribute):
            res = _resolve_module_attr(call_node.func, top_mod_env)
            if res is not None:
                mod_p, attr = res
                if mod_p in {"math", "cmath"}:
                    return True
                if mod_p in {"mpmath", "mpmath.mp", "mpmath.iv"} and attr in MP_SCALAR_CAST_ATTRS:
                    return True
        return False

    _FRESH_ALLOC_NUM_ATTRS: Set[str] = {
        "zeros", "ones", "empty", "eye", "full", "arange", "linspace",
        "geomspace", "leggauss", "diag_indices_from", "zeros_like", "ones_like",
        "copy", "triu", "tril",
        "exp", "expm1", "log", "log10", "log1p", "log2",
        "sin", "cos", "tan", "sinh", "cosh", "tanh", "sqrt", "abs", "fabs",
        "sign", "ceil", "floor", "round",
        "matrix", "lu_solve", "eigh", "eig", "qr", "svd", "cholesky",
        "inv", "pinv", "solve", "lstsq", "norm", "cond", "det", "matrix_rank",
        "roots_legendre", "eval_legendre",
    }

    def _is_fresh_alloc_call(call_node: ast.Call) -> bool:
        if isinstance(call_node.func, ast.Name) and call_node.func.id in from_origin:
            mod_n, sym_n = from_origin[call_node.func.id]
            if mod_n in {"numpy", "numpy.linalg", "numpy.polynomial.legendre", "scipy.special", "mpmath"} and sym_n in _FRESH_ALLOC_NUM_ATTRS:
                return True
        elif isinstance(call_node.func, ast.Attribute) and _module_chain_parts(call_node.func.value, top_mod_env) is not None:
            mod_attr = _resolve_module_attr(call_node.func, top_mod_env)
            if mod_attr is not None and mod_attr[0] in {"numpy", "numpy.linalg", "numpy.polynomial.legendre", "scipy.special", "mpmath", "mpmath.mp", "mpmath.iv"} and mod_attr[1] in _FRESH_ALLOC_NUM_ATTRS:
                return True
        return False

    def _extract_alias_expr_names(
        e: ast.AST | None,
        depth: int = 0,
        captured_ret_map: Dict[str, Set[str]] | None = None,
    ) -> Set[str]:
        if e is None:
            return set()
        out_names: Set[str] = set()
        work: List[Tuple[ast.AST, frozenset[str]]] = [(e, frozenset())]
        while work:
            cur, excl = work.pop()
            if isinstance(cur, ast.Name):
                if (
                    cur.id not in excl
                    and cur.id not in top_mod_env
                    and cur.id not in from_origin
                    and cur.id not in ALLOWED_BUILTINS
                ):
                    out_names.add(cur.id)
            elif isinstance(cur, ast.Attribute):
                if _module_chain_parts(cur, top_mod_env) is None and _module_chain_parts(cur.value, top_mod_env) is None:
                    work.append((cur.value, excl))
            elif isinstance(cur, (ast.Subscript, ast.Starred, ast.NamedExpr, ast.Await)):
                work.append((cur.value, excl))
            elif isinstance(cur, (ast.Yield, ast.YieldFrom)):
                if cur.value is not None:
                    work.append((cur.value, excl))
            elif isinstance(cur, ast.IfExp):
                work.append((cur.body, excl))
                work.append((cur.orelse, excl))
            elif isinstance(cur, ast.BoolOp):
                for v in cur.values:
                    work.append((v, excl))
            elif isinstance(cur, (ast.Tuple, ast.List, ast.Set)):
                for elt in cur.elts:
                    work.append((elt, excl))
            elif isinstance(cur, ast.Dict):
                for v in cur.values:
                    work.append((v, excl))
            elif isinstance(cur, ast.BinOp):
                work.append((cur.left, excl))
                work.append((cur.right, excl))
            elif isinstance(cur, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                comp_tgts: Set[str] = set()
                for gi, g in enumerate(cur.generators):
                    iter_excl = excl if gi == 0 else (excl | frozenset(comp_tgts))
                    work.append((g.iter, iter_excl))
                    comp_tgts.update(_target_bound_names(g.target))
                    body_excl = excl | frozenset(comp_tgts)
                    work.append((g.target, body_excl))
                    for if_e in g.ifs:
                        work.append((if_e, body_excl))
                final_excl = excl | frozenset(comp_tgts)
                if isinstance(cur, ast.DictComp):
                    work.append((cur.value, final_excl))
                else:
                    work.append((cur.elt, final_excl))
            elif isinstance(cur, ast.Call):
                if _is_scalar_returning_call(cur):
                    continue
                if isinstance(cur.func, ast.Attribute) and _module_chain_parts(cur.func.value, top_mod_env) is not None:
                    mod_attr = _resolve_module_attr(cur.func, top_mod_env)
                    if (
                        mod_attr is not None
                        and mod_attr[0] in {"numpy", "numpy.linalg", "numpy.polynomial.legendre", "mpmath", "mpmath.mp", "mpmath.iv"}
                        and mod_attr[1] in {"zeros", "ones", "empty", "eye", "full", "arange", "linspace", "leggauss", "diag_indices_from"}
                    ):
                        continue
                if isinstance(cur.func, ast.Name) and captured_ret_map and cur.func.id in captured_ret_map:
                    for v in captured_ret_map[cur.func.id]:
                        if v not in excl:
                            out_names.add(v)
                elif isinstance(cur.func, ast.Lambda):
                    lam_ps = frozenset(p.arg for p in _all_function_params(cur.func.args))
                    work.append((cur.func.body, excl | lam_ps))
                    for d_e in cur.func.args.defaults:
                        work.append((d_e, excl))
                    for kd_e in cur.func.args.kw_defaults:
                        if kd_e is not None:
                            work.append((kd_e, excl))
                elif isinstance(cur.func, ast.Attribute) and _module_chain_parts(cur.func.value, top_mod_env) is None:
                    work.append((cur.func.value, excl))
                for a_idx, a in enumerate(cur.args):
                    if a_idx == 0 and isinstance(cur.func, ast.Name) and cur.func.id == "filter":
                        continue
                    if a_idx == 0 and isinstance(cur.func, ast.Name) and cur.func.id == "map":
                        if isinstance(a, ast.Name):
                            if captured_ret_map and a.id in captured_ret_map:
                                for v in captured_ret_map[a.id]:
                                    if v not in excl:
                                        out_names.add(v)
                                continue
                        else:
                            work.append((a, excl))
                            continue
                    work.append((a, excl))
                for kw in cur.keywords:
                    if kw.arg in {"dtype", "key"}:
                        continue
                    work.append((kw.value, excl))
            elif isinstance(cur, ast.Lambda):
                lam_ps = frozenset(p.arg for p in _all_function_params(cur.args))
                work.append((cur.body, excl | lam_ps))
                for d_e in cur.args.defaults:
                    work.append((d_e, excl))
                for kd_e in cur.args.kw_defaults:
                    if kd_e is not None:
                        work.append((kd_e, excl))
        return out_names

    def _extract_direct_rhs_names(
        e: ast.AST | None,
        depth: int = 0,
        captured_ret_map: Dict[str, Set[str]] | None = None,
    ) -> Tuple[Set[str], Set[str]]:
        """Return (direct_var_names, extracted_from_container_names) for RHS assignment tracking."""
        if e is None:
            return set(), set()
        direct_out: Set[str] = set()
        ext_out: Set[str] = set()
        work_d: List[Tuple[ast.AST, bool]] = [(e, True)]
        while work_d:
            cur, is_direct = work_d.pop()
            if isinstance(cur, ast.Name):
                if cur.id not in top_mod_env and cur.id not in from_origin and cur.id not in ALLOWED_BUILTINS:
                    if is_direct:
                        direct_out.add(cur.id)
                    else:
                        ext_out.add(cur.id)
            elif isinstance(cur, (ast.Subscript, ast.Starred)):
                ext_out.update(_extract_alias_expr_names(cur.value, captured_ret_map=captured_ret_map))
            elif isinstance(cur, ast.Attribute):
                if _module_chain_parts(cur, top_mod_env) is None and _module_chain_parts(cur.value, top_mod_env) is None:
                    ext_out.update(_extract_alias_expr_names(cur.value, captured_ret_map=captured_ret_map))
            elif isinstance(cur, ast.NamedExpr):
                work_d.append((cur.value, is_direct))
            elif isinstance(cur, ast.Await):
                work_d.append((cur.value, False))
            elif isinstance(cur, (ast.Yield, ast.YieldFrom)):
                if cur.value is not None:
                    work_d.append((cur.value, False))
            elif isinstance(cur, ast.IfExp):
                work_d.append((cur.body, is_direct))
                work_d.append((cur.orelse, is_direct))
            elif isinstance(cur, ast.BoolOp):
                for v in cur.values:
                    work_d.append((v, is_direct))
            elif isinstance(cur, ast.Call):
                if _is_scalar_returning_call(cur) or _is_fresh_alloc_call(cur):
                    continue
                if isinstance(cur.func, ast.Attribute) and _module_chain_parts(cur.func.value, top_mod_env) is None:
                    ext_out.update(_extract_alias_expr_names(cur.func.value, captured_ret_map=captured_ret_map))
                else:
                    ext_out.update(_extract_alias_expr_names(cur, captured_ret_map=captured_ret_map))
            elif isinstance(cur, ast.Lambda):
                ext_out.update(_extract_alias_expr_names(cur, captured_ret_map=captured_ret_map))
        return direct_out, ext_out

    # Track parameters mutated in-place by each non-exempt function (direct or transitive)
    # so callers (e.g. `mut(x)`) cannot smuggle un-typable mutations into a typed list/array `x`.
    def _direct_mutated_var_sets(
        body_stmts: Sequence[ast.stmt],
        captured_ret_map: Dict[str, Set[str]] | None = None,
    ) -> Tuple[Set[str], Set[str]]:
        direct_mut: Set[str] = set()
        deep_mut: Set[str] = set()
        stk: List[ast.AST] = list(reversed(body_stmts))
        while stk:
            nd = stk.pop()
            if isinstance(nd, ast.Assign):
                for tgt in nd.targets:
                    for elt in _iter_atomic_targets(tgt):
                        if isinstance(elt, (ast.Subscript, ast.Attribute)):
                            vals = _extract_alias_expr_names(elt.value, captured_ret_map=captured_ret_map)
                            direct_mut.update(vals)
                            if not isinstance(elt.value, ast.Name):
                                deep_mut.update(vals)
            elif isinstance(nd, ast.AnnAssign):
                for elt in _iter_atomic_targets(nd.target):
                    if isinstance(elt, (ast.Subscript, ast.Attribute)):
                        vals = _extract_alias_expr_names(elt.value, captured_ret_map=captured_ret_map)
                        direct_mut.update(vals)
                        if not isinstance(elt.value, ast.Name):
                            deep_mut.update(vals)
            elif isinstance(nd, ast.AugAssign):
                for elt in _iter_atomic_targets(nd.target):
                    if isinstance(elt, (ast.Subscript, ast.Attribute)):
                        vals = _extract_alias_expr_names(elt.value, captured_ret_map=captured_ret_map)
                        direct_mut.update(vals)
                        deep_mut.update(vals)
                    elif isinstance(elt, ast.Name):
                        direct_mut.add(elt.id)
            elif isinstance(nd, ast.Delete):
                for tgt in nd.targets:
                    for elt in _iter_atomic_targets(tgt):
                        if isinstance(elt, (ast.Subscript, ast.Attribute)):
                            vals = _extract_alias_expr_names(elt.value, captured_ret_map=captured_ret_map)
                            direct_mut.update(vals)
                            if not isinstance(elt.value, ast.Name):
                                deep_mut.update(vals)
            elif isinstance(nd, (ast.For, ast.AsyncFor, ast.comprehension)):
                for elt in _iter_atomic_targets(nd.target):
                    if isinstance(elt, (ast.Subscript, ast.Attribute)):
                        vals = _extract_alias_expr_names(elt.value, captured_ret_map=captured_ret_map)
                        direct_mut.update(vals)
                        if not isinstance(elt.value, ast.Name):
                            deep_mut.update(vals)
            elif isinstance(nd, (ast.With, ast.AsyncWith)):
                for item in nd.items:
                    if item.optional_vars is not None:
                        for elt in _iter_atomic_targets(item.optional_vars):
                            if isinstance(elt, (ast.Subscript, ast.Attribute)):
                                vals = _extract_alias_expr_names(elt.value, captured_ret_map=captured_ret_map)
                                direct_mut.update(vals)
                                if not isinstance(elt.value, ast.Name):
                                    deep_mut.update(vals)
            elif isinstance(nd, ast.Call) and isinstance(nd.func, ast.Attribute) and nd.func.attr in CONTAINER_MUTATOR_METHODS:
                vals_v = _extract_alias_expr_names(nd.func.value, captured_ret_map=captured_ret_map)
                direct_mut.update(vals_v)
                if not isinstance(nd.func.value, ast.Name):
                    deep_mut.update(vals_v)
                if isinstance(nd.func.value, ast.Name) and nd.func.value.id in {"list", "dict", "set", "bytearray"}:
                    for a_e in nd.args:
                        vals_a = _extract_alias_expr_names(a_e, captured_ret_map=captured_ret_map)
                        direct_mut.update(vals_a)
                        if not isinstance(a_e, ast.Name):
                            deep_mut.update(vals_a)
            stk.extend(reversed(list(ast.iter_child_nodes(nd))))
        return direct_mut, deep_mut

    def _direct_mutated_var_names(
        body_stmts: Sequence[ast.stmt],
        captured_ret_map: Dict[str, Set[str]] | None = None,
    ) -> Set[str]:
        d_m, dp_m = _direct_mutated_var_sets(body_stmts, captured_ret_map=captured_ret_map)
        return d_m | dp_m

    SigShape = Tuple[List[str], Set[str], Optional[str], Optional[str]]

    def _func_sig_shape(fn_args: ast.arguments) -> SigShape:
        pos_list = [a.arg for a in list(fn_args.posonlyargs) + list(fn_args.args)]
        kwonly_set = {a.arg for a in fn_args.kwonlyargs}
        vararg_nm = fn_args.vararg.arg if fn_args.vararg is not None else None
        kwarg_nm = fn_args.kwarg.arg if fn_args.kwarg is not None else None
        return pos_list, kwonly_set, vararg_nm, kwarg_nm

    def _call_mutated_arg_exprs(
        call_node: ast.Call,
        callee_sig: SigShape,
        callee_mut: Set[str],
    ) -> List[ast.AST]:
        if not callee_mut:
            return []
        pos_list, kwonly_set, vararg_nm, kwarg_nm = callee_sig
        explicit_set = set(pos_list) | kwonly_set
        matched: List[ast.AST] = []
        seen_starred = False
        for idx_a, arg_e in enumerate(call_node.args):
            if isinstance(arg_e, ast.Starred):
                seen_starred = True
                matched.append(arg_e)
            elif seen_starred:
                matched.append(arg_e)
            elif idx_a < len(pos_list):
                if pos_list[idx_a] in callee_mut:
                    matched.append(arg_e)
            elif vararg_nm is not None and vararg_nm in callee_mut:
                matched.append(arg_e)
        for kw in call_node.keywords:
            if kw.arg is None:
                matched.append(kw.value)
            elif kw.arg in callee_mut:
                matched.append(kw.value)
            elif kw.arg not in explicit_set and kwarg_nm is not None and kwarg_nm in callee_mut:
                matched.append(kw.value)
        return matched

    def _propagate_alias_flows_into(
        body_stmts: Sequence[ast.stmt],
        p_self: Dict[str, Set[str]],
        p_elem: Dict[str, Set[str]] | None = None,
        p_wrap: Dict[str, Set[str]] | None = None,
        captured_ret_map: Dict[str, Set[str]] | None = None,
    ) -> None:
        if p_elem is None:
            p_elem = {}
        if p_wrap is None:
            p_wrap = {}
        keys = set(p_self.keys()) | set(p_elem.keys()) | set(p_wrap.keys())
        if not keys:
            return
        for k in keys:
            p_self.setdefault(k, set())
            p_elem.setdefault(k, set())
            p_wrap.setdefault(k, set())

        local_aliases: Dict[str, Set[str]] = {}

        def _link_local_dir(a_nm: str, b_nm: str) -> bool:
            if a_nm == b_nm:
                return False
            loc_ch = False
            if b_nm not in local_aliases.get(a_nm, ()):
                local_aliases.setdefault(a_nm, set()).add(b_nm)
                local_aliases.setdefault(b_nm, set()).add(a_nm)
                loc_ch = True
            return loc_ch

        def _local_alias_closure(seed_nms: Iterable[str]) -> Set[str]:
            seen_la: Set[str] = set()
            q_la: List[str] = list(seed_nms)
            while q_la:
                cur_la = q_la.pop()
                if cur_la in seen_la:
                    continue
                seen_la.add(cur_la)
                for nb_la in local_aliases.get(cur_la, ()):
                    if nb_la not in seen_la:
                        q_la.append(nb_la)
            return seen_la

        def _flow_rhs_into(target_nm: str, r_all: Set[str], r_dir: Set[str], r_ext: Set[str]) -> bool:
            loc_ch = False
            for k in keys:
                sset, eset, wset = p_self[k], p_elem[k], p_wrap[k]
                any_set = sset | eset | wset
                if r_dir & sset:
                    if target_nm not in sset:
                        sset.add(target_nm)
                        loc_ch = True
                if (r_dir & eset) or (r_ext & any_set):
                    if target_nm not in eset:
                        eset.add(target_nm)
                        loc_ch = True
                if (r_dir & wset) or (r_all & any_set):
                    if target_nm not in wset:
                        wset.add(target_nm)
                        loc_ch = True
            return loc_ch

        changed_f = True
        _iters_f = 0
        _node_cnt_f = sum(1 for _sb in body_stmts for _ in ast.walk(_sb))
        _max_iters_f = max(256, (len(keys) + _node_cnt_f) * 4 + 64)
        while changed_f and _iters_f < _max_iters_f:
            _iters_f += 1
            changed_f = False
            stk: List[ast.AST] = list(reversed(body_stmts))
            while stk:
                nd = stk.pop()
                if isinstance(nd, ast.Assign):
                    r_all = _extract_alias_expr_names(nd.value, captured_ret_map=captured_ret_map)
                    r_dir, r_ext = _extract_direct_rhs_names(nd.value, captured_ret_map=captured_ret_map)
                    if r_all or r_dir or r_ext:
                        for tgt in nd.targets:
                            for t_nm in _target_bound_names(tgt):
                                for d_nm in r_dir:
                                    if _link_local_dir(t_nm, d_nm):
                                        changed_f = True
                                if _flow_rhs_into(t_nm, r_all, r_dir, r_ext):
                                    changed_f = True
                            tgt_roots = _target_root_names(tgt) - _target_bound_names(tgt)
                            for elt in _iter_atomic_targets(tgt):
                                if isinstance(elt, (ast.Subscript, ast.Attribute)):
                                    tgt_roots.update(_extract_alias_expr_names(elt.value, captured_ret_map=captured_ret_map))
                            for t_nm in _local_alias_closure(tgt_roots):
                                for k in keys:
                                    any_set = p_self[k] | p_elem[k] | p_wrap[k]
                                    if (r_all & any_set) and t_nm not in p_wrap[k]:
                                        p_wrap[k].add(t_nm)
                                        changed_f = True
                elif isinstance(nd, ast.AnnAssign) and nd.value is not None:
                    r_all = _extract_alias_expr_names(nd.value, captured_ret_map=captured_ret_map)
                    r_dir, r_ext = _extract_direct_rhs_names(nd.value, captured_ret_map=captured_ret_map)
                    if r_all or r_dir or r_ext:
                        for t_nm in _target_bound_names(nd.target):
                            for d_nm in r_dir:
                                if _link_local_dir(t_nm, d_nm):
                                    changed_f = True
                            if _flow_rhs_into(t_nm, r_all, r_dir, r_ext):
                                changed_f = True
                        tgt_roots = _target_root_names(nd.target) - _target_bound_names(nd.target)
                        for elt in _iter_atomic_targets(nd.target):
                            if isinstance(elt, (ast.Subscript, ast.Attribute)):
                                tgt_roots.update(_extract_alias_expr_names(elt.value, captured_ret_map=captured_ret_map))
                        for t_nm in _local_alias_closure(tgt_roots):
                            for k in keys:
                                any_set = p_self[k] | p_elem[k] | p_wrap[k]
                                if (r_all & any_set) and t_nm not in p_wrap[k]:
                                    p_wrap[k].add(t_nm)
                                    changed_f = True
                elif isinstance(nd, ast.AugAssign):
                    r_all = _extract_alias_expr_names(nd.value, captured_ret_map=captured_ret_map)
                    if r_all:
                        for t_nm in _local_alias_closure(_target_bound_names(nd.target)):
                            if _flow_rhs_into(t_nm, r_all, set(), set()):
                                changed_f = True
                        tgt_roots = _target_root_names(nd.target) - _target_bound_names(nd.target)
                        for elt in _iter_atomic_targets(nd.target):
                            if isinstance(elt, (ast.Subscript, ast.Attribute)):
                                tgt_roots.update(_extract_alias_expr_names(elt.value, captured_ret_map=captured_ret_map))
                        for t_nm in _local_alias_closure(tgt_roots):
                            for k in keys:
                                any_set = p_self[k] | p_elem[k] | p_wrap[k]
                                if (r_all & any_set) and t_nm not in p_wrap[k]:
                                    p_wrap[k].add(t_nm)
                                    changed_f = True
                elif isinstance(nd, ast.NamedExpr) and isinstance(nd.target, ast.Name):
                    r_all = _extract_alias_expr_names(nd.value, captured_ret_map=captured_ret_map)
                    r_dir, r_ext = _extract_direct_rhs_names(nd.value, captured_ret_map=captured_ret_map)
                    if r_all or r_dir or r_ext:
                        for d_nm in r_dir:
                            if _link_local_dir(nd.target.id, d_nm):
                                changed_f = True
                        if _flow_rhs_into(nd.target.id, r_all, r_dir, r_ext):
                            changed_f = True
                elif isinstance(nd, (ast.For, ast.AsyncFor, ast.comprehension)):
                    r_all = _extract_alias_expr_names(nd.iter, captured_ret_map=captured_ret_map)
                    if r_all:
                        for t_nm in _target_bound_names(nd.target):
                            if _flow_rhs_into(t_nm, r_all, set(), r_all):
                                changed_f = True
                        tgt_roots = _target_root_names(nd.target) - _target_bound_names(nd.target)
                        for elt in _iter_atomic_targets(nd.target):
                            if isinstance(elt, (ast.Subscript, ast.Attribute)):
                                tgt_roots.update(_extract_alias_expr_names(elt.value, captured_ret_map=captured_ret_map))
                        for t_nm in _local_alias_closure(tgt_roots):
                            for k in keys:
                                any_set = p_self[k] | p_elem[k] | p_wrap[k]
                                if (r_all & any_set) and t_nm not in p_wrap[k]:
                                    p_wrap[k].add(t_nm)
                                    changed_f = True
                elif isinstance(nd, (ast.With, ast.AsyncWith)):
                    for item in nd.items:
                        if item.optional_vars is not None:
                            r_all = _extract_alias_expr_names(item.context_expr, captured_ret_map=captured_ret_map)
                            if r_all:
                                for t_nm in _target_bound_names(item.optional_vars):
                                    if _flow_rhs_into(t_nm, r_all, set(), r_all):
                                        changed_f = True
                                tgt_roots = _target_root_names(item.optional_vars) - _target_bound_names(item.optional_vars)
                                for elt in _iter_atomic_targets(item.optional_vars):
                                    if isinstance(elt, (ast.Subscript, ast.Attribute)):
                                        tgt_roots.update(_extract_alias_expr_names(elt.value, captured_ret_map=captured_ret_map))
                                for t_nm in _local_alias_closure(tgt_roots):
                                    for k in keys:
                                        any_set = p_self[k] | p_elem[k] | p_wrap[k]
                                        if (r_all & any_set) and t_nm not in p_wrap[k]:
                                            p_wrap[k].add(t_nm)
                                            changed_f = True
                elif isinstance(nd, ast.Match):
                    r_all = _extract_alias_expr_names(nd.subject, captured_ret_map=captured_ret_map)
                    if r_all:
                        for case in nd.cases:
                            for t_nm in _collect_pattern_bound_names(case.pattern):
                                if _flow_rhs_into(t_nm, r_all, set(), r_all):
                                    changed_f = True
                elif isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    pos_a = list(nd.args.posonlyargs) + list(nd.args.args)
                    n_def = len(nd.args.defaults)
                    for arg_n, def_e in zip(pos_a[len(pos_a) - n_def :], nd.args.defaults):
                        r_all = _extract_alias_expr_names(def_e, captured_ret_map=captured_ret_map)
                        r_dir, r_ext = _extract_direct_rhs_names(def_e, captured_ret_map=captured_ret_map)
                        if r_all or r_dir or r_ext:
                            if _flow_rhs_into(arg_n.arg, r_all, r_dir, r_ext):
                                changed_f = True
                    for kw_n, kw_def in zip(nd.args.kwonlyargs, nd.args.kw_defaults):
                        if kw_def is not None:
                            r_all = _extract_alias_expr_names(kw_def, captured_ret_map=captured_ret_map)
                            r_dir, r_ext = _extract_direct_rhs_names(kw_def, captured_ret_map=captured_ret_map)
                            if r_all or r_dir or r_ext:
                                if _flow_rhs_into(kw_n.arg, r_all, r_dir, r_ext):
                                    changed_f = True
                elif isinstance(nd, ast.Call) and isinstance(nd.func, ast.Attribute) and nd.func.attr in {"append", "insert", "extend", "update", "setdefault"}:
                    if isinstance(nd.func.value, ast.Name):
                        box_nms = _local_alias_closure((nd.func.value.id,))
                        for arg_e in nd.args:
                            a_all = _extract_alias_expr_names(arg_e, captured_ret_map=captured_ret_map)
                            if a_all:
                                for box_nm in box_nms:
                                    for k in keys:
                                        any_set = p_self[k] | p_elem[k] | p_wrap[k]
                                        if (a_all & any_set) and box_nm not in p_wrap[k]:
                                            p_wrap[k].add(box_nm)
                                            changed_f = True
                stk.extend(reversed(list(ast.iter_child_nodes(nd))))
        if changed_f:
            all_body_names: Set[str] = {
                sub_n.id
                for st_b in body_stmts
                for sub_n in ast.walk(st_b)
                if isinstance(sub_n, ast.Name)
            }
            for k in keys:
                p_wrap[k].update(all_body_names)
            convergence_failures.append("_propagate_alias_flows_into fixed-point exceeded safety ceiling (fail-closed)")

    def _scope_param_aliases(
        body_stmts: Sequence[ast.stmt],
        p_names: Sequence[str],
        captured_ret_map: Dict[str, Set[str]] | None = None,
    ) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]], Dict[str, Set[str]]]:
        p_self: Dict[str, Set[str]] = {pn: {pn} for pn in p_names}
        p_elem: Dict[str, Set[str]] = {pn: set() for pn in p_names}
        p_wrap: Dict[str, Set[str]] = {pn: set() for pn in p_names}
        _propagate_alias_flows_into(body_stmts, p_self, p_elem, p_wrap, captured_ret_map=captured_ret_map)
        return p_self, p_elem, p_wrap

    def _merge_sig_maps(
        base: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]],
        overlay: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]],
    ) -> Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]]:
        out: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]] = {k: list(v) for k, v in base.items()}
        for k, v in overlay.items():
            out.setdefault(k, []).extend(v)
        return out

    def _collect_direct_nested_callables(
        cur_stmts: Sequence[ast.stmt],
    ) -> List[Tuple[str, Sequence[ast.stmt], ast.arguments]]:
        found: List[Tuple[str, Sequence[ast.stmt], ast.arguments]] = []

        def _scan_expr_nested_lambdas(expr: ast.AST | None) -> None:
            if expr is None:
                return
            e_stk: List[ast.AST] = [expr]
            while e_stk:
                nd_e = e_stk.pop()
                if isinstance(nd_e, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(nd_e, ast.Lambda):
                    for d in nd_e.args.defaults:
                        e_stk.append(d)
                    for kd in nd_e.args.kw_defaults:
                        if kd is not None:
                            e_stk.append(kd)
                    continue
                if isinstance(nd_e, ast.NamedExpr) and isinstance(nd_e.target, ast.Name) and isinstance(nd_e.value, ast.Lambda):
                    found.append((nd_e.target.id, [ast.Return(value=nd_e.value.body)], nd_e.value.args))
                for ch_e in ast.iter_child_nodes(nd_e):
                    e_stk.append(ch_e)

        st_stk: List[ast.stmt] = list(cur_stmts)
        while st_stk:
            st = st_stk.pop()
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found.append((st.name, st.body, st.args))
                for dec in st.decorator_list:
                    _scan_expr_nested_lambdas(dec)
                for d in st.args.defaults:
                    _scan_expr_nested_lambdas(d)
                for kd in st.args.kw_defaults:
                    if kd is not None:
                        _scan_expr_nested_lambdas(kd)
                continue
            if isinstance(st, ast.ClassDef):
                for dec in st.decorator_list:
                    _scan_expr_nested_lambdas(dec)
                for b in st.bases:
                    _scan_expr_nested_lambdas(b)
                for kw in st.keywords:
                    _scan_expr_nested_lambdas(kw.value)
                st_stk.extend(st.body)
                continue
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and isinstance(st.value, ast.Lambda)
            ):
                found.append((st.targets[0].id, [ast.Return(value=st.value.body)], st.value.args))
                for d in st.value.args.defaults:
                    _scan_expr_nested_lambdas(d)
                for kd in st.value.args.kw_defaults:
                    if kd is not None:
                        _scan_expr_nested_lambdas(kd)
                continue
            for ch in ast.iter_child_nodes(st):
                if isinstance(ch, ast.stmt):
                    st_stk.append(ch)
                elif isinstance(ch, ast.expr):
                    _scan_expr_nested_lambdas(ch)
        return found

    def _compute_scope_captured_returns(
        cur_stmts: Sequence[ast.stmt],
        outer_captured: Dict[str, Set[str]] | None = None,
    ) -> Dict[str, Set[str]]:
        callables = _collect_direct_nested_callables(cur_stmts)
        if not callables:
            return {k: set(v) for k, v in (outer_captured or {}).items()}
        direct_callable_names = {c_nm for c_nm, _, _ in callables}
        cur_non_callable_bound = _collect_own_scope_bound_names(cur_stmts) - direct_callable_names
        cap_map: Dict[str, Set[str]] = {
            k: set(v)
            for k, v in (outer_captured or {}).items()
            if k not in direct_callable_names and k not in cur_non_callable_bound
        }
        for c_nm in direct_callable_names:
            cap_map[c_nm] = set()

        changed_cap = True
        iters_cap = 0
        max_iters_cap = max(128, len(callables) * 4 + 32)
        all_observed_outer: Set[str] = set()
        while changed_cap and iters_cap < max_iters_cap:
            changed_cap = False
            iters_cap += 1
            for c_nm, c_body, c_args in callables:
                c_own_params = {p.arg for p in _all_function_params(c_args)}
                c_own_bound = _collect_own_scope_bound_names(c_body)
                outer_for_c: Dict[str, Set[str]] = {
                    k: {f"{OUTER_CAP_PREFIX}{v}" for v in vs}
                    for k, vs in cap_map.items()
                    if k not in c_own_params and k not in c_own_bound and vs
                }
                c_cap_map = _compute_scope_captured_returns(c_body, outer_for_c)
                outer_refs: Set[str] = set()
                for sub_root in c_body:
                    for sub_n in ast.walk(sub_root):
                        if isinstance(sub_n, ast.Name) and sub_n.id not in (c_own_params | c_own_bound):
                            if sub_n.id not in top_mod_env and sub_n.id not in from_origin and sub_n.id not in ALLOWED_BUILTINS:
                                outer_refs.add(sub_n.id)
                                all_observed_outer.add(sub_n.id)
                for ref_v in _extract_alias_expr_names_from_defaults(c_args, cap_map):
                    tag_rv = f"{OUTER_CAP_PREFIX}{ref_v}"
                    outer_refs.add(tag_rv)
                    all_observed_outer.add(ref_v)
                for cap_vs in c_cap_map.values():
                    for cap_v in cap_vs:
                        if cap_v.startswith(OUTER_CAP_PREFIX):
                            outer_refs.add(cap_v)
                cap_expand_q: List[str] = list(outer_refs)
                while cap_expand_q:
                    cand_fn = cap_expand_q.pop()
                    for cap_v in c_cap_map.get(cand_fn, ()):
                        if (cap_v.startswith(OUTER_CAP_PREFIX) or cap_v not in (c_own_params | c_own_bound)) and cap_v not in outer_refs:
                            outer_refs.add(cap_v)
                            cap_expand_q.append(cap_v)
                if not outer_refs:
                    continue
                c_self: Dict[str, Set[str]] = {bv: {bv} for bv in outer_refs}
                c_elem: Dict[str, Set[str]] = {bv: set() for bv in outer_refs}
                c_wrap: Dict[str, Set[str]] = {bv: set() for bv in outer_refs}
                pos_a = list(c_args.posonlyargs) + list(c_args.args)
                n_def = len(c_args.defaults)
                for arg_n, def_e in zip(pos_a[len(pos_a) - n_def :], c_args.defaults):
                    d_r, x_r = _extract_direct_rhs_names(def_e, captured_ret_map=cap_map)
                    for bv in _extract_alias_expr_names(def_e, captured_ret_map=cap_map):
                        tag_bv = f"{OUTER_CAP_PREFIX}{bv}"
                        if tag_bv in outer_refs:
                            c_wrap.setdefault(tag_bv, set()).add(arg_n.arg)
                            if bv in d_r:
                                c_self.setdefault(tag_bv, set()).add(arg_n.arg)
                            elif bv in x_r:
                                c_elem.setdefault(tag_bv, set()).add(arg_n.arg)
                for kw_n, kw_def in zip(c_args.kwonlyargs, c_args.kw_defaults):
                    if kw_def is not None:
                        d_r, x_r = _extract_direct_rhs_names(kw_def, captured_ret_map=cap_map)
                        for bv in _extract_alias_expr_names(kw_def, captured_ret_map=cap_map):
                            tag_bv = f"{OUTER_CAP_PREFIX}{bv}"
                            if tag_bv in outer_refs:
                                c_wrap.setdefault(tag_bv, set()).add(kw_n.arg)
                                if bv in d_r:
                                    c_self.setdefault(tag_bv, set()).add(kw_n.arg)
                                elif bv in x_r:
                                    c_elem.setdefault(tag_bv, set()).add(kw_n.arg)
                _propagate_alias_flows_into(c_body, c_self, c_elem, c_wrap, captured_ret_map=c_cap_map)
                r_stk: List[ast.AST] = list(c_body)
                while r_stk:
                    rs = r_stk.pop()
                    if isinstance(rs, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                        continue
                    if isinstance(rs, (ast.Return, ast.Yield, ast.YieldFrom)) and rs.value is not None:
                        ret_nms = _extract_alias_expr_names(rs.value, captured_ret_map=c_cap_map)
                        for bv in outer_refs:
                            if ret_nms & (c_self.get(bv, set()) | c_elem.get(bv, set()) | c_wrap.get(bv, set())):
                                out_bv = bv[len(OUTER_CAP_PREFIX):] if bv.startswith(OUTER_CAP_PREFIX) else bv
                                if out_bv not in cap_map[c_nm]:
                                    cap_map[c_nm].add(out_bv)
                                    changed_cap = True
                    for ch in ast.iter_child_nodes(rs):
                        r_stk.append(ch)
        if changed_cap:
            over_approx: Set[str] = set(all_observed_outer)
            for vs in cap_map.values():
                over_approx.update(vs)
            for c_nm in direct_callable_names:
                cap_map[c_nm].update(over_approx)
            convergence_failures.append("_compute_scope_captured_returns fixed-point exceeded safety ceiling (fail-closed)")
        return cap_map

    def _extract_alias_expr_names_from_defaults(
        fn_args: ast.arguments,
        cap_map: Dict[str, Set[str]] | None = None,
    ) -> Set[str]:
        out: Set[str] = set()
        for def_e in fn_args.defaults:
            out.update(_extract_alias_expr_names(def_e, captured_ret_map=cap_map))
        for kw_def in fn_args.kw_defaults:
            if kw_def is not None:
                out.update(_extract_alias_expr_names(kw_def, captured_ret_map=cap_map))
        return out

    def _higher_order_mutated_seq_exprs(
        call_node: ast.Call,
        avail_sigs: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]],
        captured_ret_map: Dict[str, Set[str]] | None = None,
    ) -> Tuple[List[ast.AST], bool]:
        """
        Return `(seq_exprs, elements_passed)` when `call_node` is a higher-order call
        (`map`/`filter`/`sorted`/`min`/`max`/`.sort`) invoking a mutating or unverified callback.
        """
        cb_expr: ast.AST | None = None
        seq_exprs: List[ast.AST] = []
        elements_passed = True
        is_map = False
        if isinstance(call_node.func, ast.Name):
            fn_id = call_node.func.id
            if fn_id == "map" and len(call_node.args) >= 2:
                cb_expr = call_node.args[0]
                seq_exprs = list(call_node.args[1:])
                is_map = True
            elif fn_id == "filter" and len(call_node.args) >= 2:
                cb_expr = call_node.args[0]
                seq_exprs = [call_node.args[1]]
            elif fn_id in {"sorted", "min", "max"}:
                cb_expr = next((kw.value for kw in call_node.keywords if kw.arg == "key"), None)
                seq_exprs = list(call_node.args)
                if fn_id in {"min", "max"} and len(call_node.args) >= 2:
                    elements_passed = False
        elif isinstance(call_node.func, ast.Attribute) and call_node.func.attr == "sort":
            cb_expr = next((kw.value for kw in call_node.keywords if kw.arg == "key"), None)
            seq_exprs = [call_node.func.value]
        if cb_expr is None or not seq_exprs:
            return [], False
        if isinstance(cb_expr, ast.Constant) and cb_expr.value is None:
            return (seq_exprs, elements_passed) if is_map else ([], False)
        mutates_arg = False
        if isinstance(cb_expr, ast.Lambda):
            l_any, l_dp = _analyze_single_body_mut_set([ast.Return(value=cb_expr.body)], cb_expr.args, avail_sigs, captured_ret_map=captured_ret_map)
            if l_any or l_dp:
                mutates_arg = True
        elif isinstance(cb_expr, ast.Name):
            if cb_expr.id in PURE_HIGHER_ORDER_BUILTINS or _is_pure_library_ho_callback(cb_expr):
                mutates_arg = False
            elif cb_expr.id in avail_sigs:
                if any(c_any or c_deep for _, c_any, c_deep in avail_sigs[cb_expr.id]):
                    mutates_arg = True
            else:
                # Arbitrary variable alias `cb` or unverified callable
                mutates_arg = True
        elif isinstance(cb_expr, ast.Attribute):
            if not _is_pure_library_ho_callback(cb_expr):
                mutates_arg = True
        else:
            # Call return (`make_mut()`), subscript (`fns[0]`), etc.
            mutates_arg = True
        return (seq_exprs, elements_passed) if mutates_arg else ([], False)

    def _analyze_single_body_mut_set(
        body_stmts: Sequence[ast.stmt],
        fn_args: ast.arguments,
        outer_sigs: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]],
        captured_ret_map: Dict[str, Set[str]] | None = None,
    ) -> Tuple[Set[str], Set[str]]:
        inner_sigs, local_cap_map = _collect_scope_nested_mut_sigs_and_caps(body_stmts, outer_sigs, captured_ret_map)
        avail_sigs = _merge_sig_maps(outer_sigs, inner_sigs)
        all_ps = [a.arg for a in _all_function_params(fn_args)]
        if not all_ps:
            return set(), set()
        p_self, p_elem, p_wrap = _scope_param_aliases(body_stmts, all_ps, captured_ret_map=local_cap_map)
        dir_mut, dp_mut = _direct_mutated_var_sets(body_stmts, captured_ret_map=local_cap_map)
        mut_any: Set[str] = set()
        mut_deep: Set[str] = set()
        for pn in all_ps:
            any_pn = p_self[pn] | p_elem[pn] | p_wrap[pn]
            if (dir_mut & (p_self[pn] | p_elem[pn])) or (dp_mut & any_pn):
                mut_any.add(pn)
            if (dir_mut & p_elem[pn]) or (dp_mut & any_pn):
                mut_deep.add(pn)

        stk_c: List[ast.AST] = list(body_stmts)
        while stk_c:
            nd = stk_c.pop()
            if isinstance(nd, ast.Call):
                variants: List[Tuple[SigShape, Set[str], Set[str]]] = []
                if isinstance(nd.func, ast.Name) and nd.func.id in avail_sigs:
                    variants.extend(avail_sigs[nd.func.id])
                elif isinstance(nd.func, ast.Lambda):
                    lam_sig = _func_sig_shape(nd.func.args)
                    lam_any, lam_dp = _analyze_single_body_mut_set([ast.Return(value=nd.func.body)], nd.func.args, avail_sigs, captured_ret_map=local_cap_map)
                    variants.append((lam_sig, lam_any, lam_dp))
                elif (
                    (isinstance(nd.func, ast.Attribute) and _resolve_module_attr(nd.func, top_mod_env) is None and nd.func.attr not in (PURE_NUMERIC_VALUE_METHODS | {"keys", "values", "items"}))
                    or (isinstance(nd.func, ast.Name) and nd.func.id not in avail_sigs and nd.func.id not in ALLOWED_BUILTINS and nd.func.id not in pure_data_classes and not _is_pure_library_ho_callback(nd.func) and _is_cast_callable_expr(nd.func) is None)
                    or (not isinstance(nd.func, (ast.Name, ast.Attribute, ast.Lambda)))
                ):
                    for arg_e in list(nd.args) + [kw.value for kw in nd.keywords]:
                        a_all = _extract_alias_expr_names(arg_e, captured_ret_map=local_cap_map)
                        for pn in all_ps:
                            any_pn = p_self[pn] | p_elem[pn] | p_wrap[pn]
                            if a_all & any_pn:
                                mut_any.add(pn)
                                mut_deep.add(pn)
                for c_sig, c_any, c_deep in variants:
                    for arg_e in _call_mutated_arg_exprs(nd, c_sig, c_any):
                        a_dir, a_ext = _extract_direct_rhs_names(arg_e, captured_ret_map=local_cap_map)
                        for pn in all_ps:
                            any_pn = p_self[pn] | p_elem[pn] | p_wrap[pn]
                            if a_dir & p_self[pn]:
                                mut_any.add(pn)
                            if (a_dir & p_elem[pn]) or (a_ext & any_pn):
                                mut_any.add(pn)
                                mut_deep.add(pn)
                    for arg_e in _call_mutated_arg_exprs(nd, c_sig, c_deep):
                        a_all = _extract_alias_expr_names(arg_e, captured_ret_map=local_cap_map)
                        for pn in all_ps:
                            any_pn = p_self[pn] | p_elem[pn] | p_wrap[pn]
                            if a_all & any_pn:
                                mut_any.add(pn)
                                mut_deep.add(pn)
                ho_seqs, ho_elems = _higher_order_mutated_seq_exprs(nd, avail_sigs, captured_ret_map=local_cap_map)
                for seq_e in ho_seqs:
                    if ho_elems:
                        a_all = _extract_alias_expr_names(seq_e, captured_ret_map=local_cap_map)
                        for pn in all_ps:
                            any_pn = p_self[pn] | p_elem[pn] | p_wrap[pn]
                            if a_all & any_pn:
                                mut_any.add(pn)
                                mut_deep.add(pn)
                    else:
                        a_dir, a_ext = _extract_direct_rhs_names(seq_e, captured_ret_map=local_cap_map)
                        for pn in all_ps:
                            any_pn = p_self[pn] | p_elem[pn] | p_wrap[pn]
                            if a_dir & p_self[pn]:
                                mut_any.add(pn)
                            if (a_dir & p_elem[pn]) or (a_ext & any_pn):
                                mut_any.add(pn)
                                mut_deep.add(pn)
            for ch_nd in ast.iter_child_nodes(nd):
                stk_c.append(ch_nd)
        return mut_any, mut_deep

    def _collect_scope_nested_mut_sigs_and_caps(
        cur_stmts: Sequence[ast.stmt],
        outer_sigs: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]],
        outer_captured: Dict[str, Set[str]] | None = None,
    ) -> Tuple[Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]], Dict[str, Set[str]]]:
        cap_map = _compute_scope_captured_returns(cur_stmts, outer_captured)
        callables = _collect_direct_nested_callables(cur_stmts)
        if not callables:
            return {}, cap_map
        cur_sigs: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]] = {}
        for c_nm, _, c_args in callables:
            cur_sigs.setdefault(c_nm, []).append((_func_sig_shape(c_args), set(), set()))

        changed_l = True
        iters_l = 0
        max_iters_l = max(128, len(callables) * 4 + 32)
        while changed_l and iters_l < max_iters_l:
            changed_l = False
            iters_l += 1
            avail = _merge_sig_maps(outer_sigs, cur_sigs)
            next_sigs: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]] = {}
            idx_map: Dict[str, int] = {}
            for c_nm, c_body, c_args in callables:
                c_idx = idx_map.get(c_nm, 0)
                idx_map[c_nm] = c_idx + 1
                prev_sig, prev_any, prev_deep = cur_sigs[c_nm][c_idx]
                new_any, new_deep = _analyze_single_body_mut_set(c_body, c_args, avail, captured_ret_map=cap_map)
                if (new_any - prev_any) or (new_deep - prev_deep):
                    changed_l = True
                next_sigs.setdefault(c_nm, []).append((prev_sig, prev_any | new_any, prev_deep | new_deep))
            cur_sigs = next_sigs
        if changed_l:
            for c_nm, variants_c in cur_sigs.items():
                cur_sigs[c_nm] = [
                    (
                        sig_c,
                        set(sig_c[0]) | sig_c[1] | ({sig_c[2]} if sig_c[2] else set()) | ({sig_c[3]} if sig_c[3] else set()),
                        set(sig_c[0]) | sig_c[1] | ({sig_c[2]} if sig_c[2] else set()) | ({sig_c[3]} if sig_c[3] else set()),
                    )
                    for sig_c, _, _ in variants_c
                ]
            convergence_failures.append("_collect_scope_nested_mut_sigs_and_caps fixed-point exceeded safety ceiling (fail-closed)")
        return cur_sigs, cap_map

    def _collect_scope_nested_mut_sigs(
        cur_stmts: Sequence[ast.stmt],
        outer_sigs: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]],
    ) -> Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]]:
        sigs, _ = _collect_scope_nested_mut_sigs_and_caps(cur_stmts, outer_sigs)
        return sigs

    func_mut_sigs: Dict[str, Tuple[SigShape, Set[str], Set[str]]] = {}
    func_mutated_params: Dict[str, Set[str]] = {}
    func_deep_mutated_params: Dict[str, Set[str]] = {}
    top_sig_shapes: Dict[str, SigShape] = {}
    for nm, fn_node in unique_top_funcs.items():
        if _is_exempt_name(nm) and nm not in tainted_funcs:
            continue
        top_sig_shapes[nm] = _func_sig_shape(fn_node.args)
        func_mutated_params[nm] = set()
        func_deep_mutated_params[nm] = set()

    mut_changed = True
    _mut_iters = 0
    _max_mut_iters = max(128, len(unique_top_funcs) * 8 + 32)
    while mut_changed and _mut_iters < _max_mut_iters:
        _mut_iters += 1
        mut_changed = False
        outer_top_map: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]] = {
            t_nm: [(top_sig_shapes[t_nm], func_mutated_params[t_nm], func_deep_mutated_params[t_nm])]
            for t_nm in func_mutated_params
        }
        for nm, fn_node in unique_top_funcs.items():
            if _is_exempt_name(nm) and nm not in tainted_funcs:
                continue
            new_any, new_deep = _analyze_single_body_mut_set(fn_node.body, fn_node.args, outer_top_map)
            if (new_any - func_mutated_params[nm]) or (new_deep - func_deep_mutated_params[nm]):
                func_mutated_params[nm].update(new_any)
                func_deep_mutated_params[nm].update(new_deep)
                mut_changed = True
    if mut_changed:
        for nm, sig_t in top_sig_shapes.items():
            all_p_t = set(sig_t[0]) | sig_t[1] | ({sig_t[2]} if sig_t[2] else set()) | ({sig_t[3]} if sig_t[3] else set())
            func_mutated_params[nm].update(all_p_t)
            func_deep_mutated_params[nm].update(all_p_t)
        convergence_failures.append("<module>: top-level mutation fixed-point exceeded safety ceiling (fail-closed)")

    for nm, mset in func_mutated_params.items():
        func_mut_sigs[nm] = (top_sig_shapes[nm], mset, func_deep_mutated_params[nm])

    # Identify pure, non-mutating, non-generator top-level functions safe as higher-order callbacks
    pure_top_ho_defs: Set[str] = set()
    _top_ho_candidates: Set[str] = set()
    for nm, fn_node in unique_top_funcs.items():
        if (_is_exempt_name(nm) and nm not in tainted_funcs) or nm in exempt_func_names or nm in verified_self_audit_funcs:
            continue
        if isinstance(fn_node, ast.AsyncFunctionDef) or _has_non_immutable_default(fn_node):
            continue
        if any(
            isinstance(sub, (ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal, ast.ClassDef, ast.Await, ast.AsyncFunctionDef))
            or (isinstance(sub, ast.Attribute) and not isinstance(sub.ctx, ast.Load))
            for sub in ast.walk(fn_node)
        ):
            continue
        if nm in func_mut_sigs and (func_mut_sigs[nm][1] or func_mut_sigs[nm][2]):
            continue
        dir_t, dp_t = _direct_mutated_var_sets(fn_node.body)
        if (dir_t | dp_t) & (top_data_vars | mutable_or_method_classes):
            continue
        _top_ho_candidates.add(nm)
    # Remove any top-level candidate that mutates outer globals inside nested units or calls non-pure/external helpers
    for nm in list(_top_ho_candidates):
        fn_node = unique_top_funcs[nm]
        fn_own_nms = {p.arg for p in _all_function_params(fn_node.args)} | _collect_own_scope_bound_names(fn_node.body)
        bad_ho = False
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name):
                    fid = sub.func.id
                    if fid in fn_own_nms:
                        continue
                    if fid in ALLOWED_BUILTINS or fid in from_origin or _is_cast_callable_expr(sub.func) is not None or fid in _top_ho_candidates:
                        continue
                    bad_ho = True
                    break
                elif isinstance(sub.func, ast.Attribute):
                    if _resolve_module_attr(sub.func, top_mod_env) is not None:
                        continue
                    if sub.func.attr not in (PURE_NUMERIC_VALUE_METHODS | PURE_LIST_METHODS):
                        bad_ho = True
                        break
                elif not isinstance(sub.func, ast.Lambda):
                    bad_ho = True
                    break
        if not bad_ho:
            pure_top_ho_defs.add(nm)
    _pruned_top_ho = True
    while _pruned_top_ho:
        _pruned_top_ho = False
        for nm in list(pure_top_ho_defs):
            fn_node = unique_top_funcs[nm]
            fn_own_nms = {p.arg for p in _all_function_params(fn_node.args)} | _collect_own_scope_bound_names(fn_node.body)
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                    fid = sub.func.id
                    if fid not in fn_own_nms and fid in unique_top_funcs and fid not in pure_top_ho_defs:
                        pure_top_ho_defs.discard(nm)
                        _pruned_top_ho = True
                        break

    def _expr_direct_param_flow(expr: ast.AST | None, direct_names: Set[str]) -> bool:
        if expr is None or not direct_names:
            return False
        stk_d: List[ast.AST] = [expr]
        while stk_d:
            cur_d = stk_d.pop()
            if isinstance(cur_d, ast.Name):
                if cur_d.id in direct_names:
                    return True
            elif isinstance(cur_d, ast.Attribute):
                if cur_d.attr in {"real", "imag", "T"} and _module_chain_parts(cur_d.value, top_mod_env) is None:
                    stk_d.append(cur_d.value)
            elif isinstance(cur_d, ast.BinOp):
                stk_d.append(cur_d.left)
                stk_d.append(cur_d.right)
            elif isinstance(cur_d, ast.UnaryOp):
                stk_d.append(cur_d.operand)
            elif isinstance(cur_d, ast.BoolOp):
                stk_d.extend(cur_d.values)
            elif isinstance(cur_d, ast.Compare):
                stk_d.append(cur_d.left)
                stk_d.extend(cur_d.comparators)
            elif isinstance(cur_d, ast.IfExp):
                stk_d.append(cur_d.body)
                stk_d.append(cur_d.orelse)
            elif isinstance(cur_d, ast.NamedExpr):
                stk_d.append(cur_d.value)
        return False

    def _compute_scope_type_info(
        stmts: Sequence[ast.stmt],
        initial_types: Dict[str, str] | None = None,
        fn_return_map: Dict[str, str | None] | None = None,
        nonlocal_poisoned: Set[str] | None = None,
        out_meta: Dict[str, Any] | None = None,
        outer_nested_mut_sigs: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]] | None = None,
        inherited_array_group: Set[str] | None = None,
        type_var_env: Dict[str, str] | None = None,
        fn_req_map: Dict[str, Dict[str, str]] | None = None,
        fn_pos_map: Dict[str, List[str]] | None = None,
        fn_arity_map: Dict[str, Tuple[int, int | None, bool]] | None = None,
        non_callable_shadow_vars: Set[str] | None = None,
        outer_pure_ho_defs: Set[str] | None = None,
        outer_callable_shadows: Set[str] | None = None,
        unsettled_params: Set[str] | None = None,
        allow_unsettled_call_bot: bool = False,
        ancestor_call_targets: Dict[str, List[Tuple[List[str | None], Dict[str, str | None]]]] | None = None,
        current_self_name: str | None = None,
        out_self_calls: List[Tuple[List[str | None], Dict[str, str | None]]] | None = None,
        out_top_call_args: Dict[str, List[Tuple[List[str | None], Dict[str, str | None]]]] | None = None,
    ) -> Tuple[Dict[str, str], Dict[str, Any], Dict[int, str], Set[str]]:
        """
        Compute strict per-scope static variable types & const_env WITHOUT descending
        into nested FunctionDef/ClassDef/Lambda/comprehension scopes.
        Returns `(var_types, const_env, expr_type_cache, poisoned_vars)`.
        """
        bound_in_scope = _collect_own_scope_bound_names(stmts)
        scope_vars: Set[str] = set(bound_in_scope) | set(initial_types or ()) | set(nonlocal_poisoned or ())
        assign_counts: Dict[str, int] = {}
        poisoned: Set[str] = set(nonlocal_poisoned or ())
        var_types: Dict[str, str] = {}
        empty_lists: Set[str] = set()
        const_env: Dict[str, Any] = {}
        expr_cache: Dict[int, str] = {}
        nested_fn_ret_map: Dict[str, str | None] = {}
        nested_fn_mut_params: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]] = {}
        nested_fn_req_params: Dict[str, Dict[str, str]] = {}
        nested_fn_param_lists: Dict[str, List[str]] = {}
        nested_fn_arities: Dict[str, Tuple[int, int | None, bool]] = {}
        nested_explicit_defs: Set[str] = set()
        nested_defs_mutating_outer: Set[str] = set()
        pure_nested_ho_defs: Set[str] = set()
        known_list_vars: Set[str] = set()
        known_dict_vars: Set[str] = set()
        known_set_vars: Set[str] = set()
        pure_dataclass_vars: Set[str] = set()
        local_class_names: Set[str] = set()
        array_group_vars: Set[str] = set(inherited_array_group or ())
        array_elem_expr_ids: Set[int] = set()
        alias_graph: Dict[str, Set[str]] = {}
        mutated_in_scope: Set[str] = set()
        deep_mutated_in_scope: Set[str] = set()
        contained_vars: Dict[str, Set[str]] = {}
        wrapped_in: Dict[str, Set[str]] = {}
        extracted_parent: Dict[str, Set[str]] = {}
        extracted_children: Dict[str, Set[str]] = {}

        # Detect duplicate, overwritten, or conditional nested def/lambda definitions in this scope
        nested_def_counts: Dict[str, int] = {}
        conditional_nested_defs: Set[str] = set()
        rebound_nested_names: Set[str] = set()

        def _scan_expr_walrus_rebinding(expr: ast.AST | None) -> None:
            if expr is None:
                return
            e_stk: List[ast.AST] = [expr]
            while e_stk:
                nd_e = e_stk.pop()
                if isinstance(nd_e, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(nd_e, ast.Lambda):
                    for d in nd_e.args.defaults:
                        e_stk.append(d)
                    for kd in nd_e.args.kw_defaults:
                        if kd is not None:
                            e_stk.append(kd)
                    continue
                if isinstance(nd_e, ast.NamedExpr) and isinstance(nd_e.target, ast.Name):
                    rebound_nested_names.add(nd_e.target.id)
                for ch_e in ast.iter_child_nodes(nd_e):
                    e_stk.append(ch_e)

        def _collect_nested_defs(cur_stmts: Sequence[ast.stmt], in_ctrl: bool) -> None:
            for st in cur_stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    nested_def_counts[st.name] = nested_def_counts.get(st.name, 0) + 1
                    if in_ctrl:
                        conditional_nested_defs.add(st.name)
                    for dec in st.decorator_list:
                        _scan_expr_walrus_rebinding(dec)
                    for d in st.args.defaults:
                        _scan_expr_walrus_rebinding(d)
                    for kd in st.args.kw_defaults:
                        if kd is not None:
                            _scan_expr_walrus_rebinding(kd)
                elif isinstance(st, ast.ClassDef):
                    rebound_nested_names.add(st.name)
                    for dec in st.decorator_list:
                        _scan_expr_walrus_rebinding(dec)
                    for b in st.bases:
                        _scan_expr_walrus_rebinding(b)
                    for kw in st.keywords:
                        _scan_expr_walrus_rebinding(kw.value)
                    continue
                elif isinstance(st, ast.Assign):
                    _scan_expr_walrus_rebinding(st.value)
                    for tgt in st.targets:
                        _scan_expr_walrus_rebinding(tgt)
                    if len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and isinstance(st.value, ast.Lambda):
                        nm_l = st.targets[0].id
                        nested_def_counts[nm_l] = nested_def_counts.get(nm_l, 0) + 1
                        if in_ctrl:
                            conditional_nested_defs.add(nm_l)
                    else:
                        for tgt in st.targets:
                            rebound_nested_names.update(_target_bound_names(tgt))
                elif isinstance(st, ast.AnnAssign):
                    _scan_expr_walrus_rebinding(st.target)
                    _scan_expr_walrus_rebinding(st.annotation)
                    _scan_expr_walrus_rebinding(st.value)
                    rebound_nested_names.update(_target_bound_names(st.target))
                elif isinstance(st, ast.AugAssign):
                    _scan_expr_walrus_rebinding(st.target)
                    _scan_expr_walrus_rebinding(st.value)
                    rebound_nested_names.update(_target_bound_names(st.target))
                elif isinstance(st, ast.Delete):
                    for tgt in st.targets:
                        _scan_expr_walrus_rebinding(tgt)
                        rebound_nested_names.update(_target_bound_names(tgt))
                elif isinstance(st, ast.If):
                    _scan_expr_walrus_rebinding(st.test)
                    _collect_nested_defs(st.body, True)
                    _collect_nested_defs(st.orelse, True)
                elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                    if isinstance(st, (ast.For, ast.AsyncFor)):
                        _scan_expr_walrus_rebinding(st.target)
                        _scan_expr_walrus_rebinding(st.iter)
                        rebound_nested_names.update(_target_bound_names(st.target))
                    else:
                        _scan_expr_walrus_rebinding(st.test)
                    _collect_nested_defs(st.body, True)
                    _collect_nested_defs(st.orelse, True)
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        _scan_expr_walrus_rebinding(item.context_expr)
                        if item.optional_vars is not None:
                            _scan_expr_walrus_rebinding(item.optional_vars)
                            rebound_nested_names.update(_target_bound_names(item.optional_vars))
                    _collect_nested_defs(st.body, in_ctrl)
                elif isinstance(st, ast.Try) or (hasattr(ast, "TryStar") and isinstance(st, ast.TryStar)):
                    for h in st.handlers:
                        _scan_expr_walrus_rebinding(h.type)
                        if h.name:
                            rebound_nested_names.add(h.name)
                    _collect_nested_defs(st.body, True)
                    _collect_nested_defs(st.orelse, True)
                    _collect_nested_defs(st.finalbody, True)
                    for h in st.handlers:
                        _collect_nested_defs(h.body, True)
                elif isinstance(st, ast.Match):
                    _scan_expr_walrus_rebinding(st.subject)
                    for case in st.cases:
                        _scan_expr_walrus_rebinding(case.guard)
                        rebound_nested_names.update(_collect_pattern_bound_names(case.pattern))
                        _collect_nested_defs(case.body, True)
                elif isinstance(st, ast.TypeAlias):
                    if isinstance(st.name, ast.Name):
                        rebound_nested_names.add(st.name.id)
                else:
                    for ch_nd in ast.iter_child_nodes(st):
                        if isinstance(ch_nd, ast.expr):
                            _scan_expr_walrus_rebinding(ch_nd)

        _collect_nested_defs(stmts, False)
        ambiguous_nested_defs: Set[str] = conditional_nested_defs | (rebound_nested_names & set(nested_def_counts.keys())) | {
            nm for nm, cnt in nested_def_counts.items() if cnt > 1
        }
        for st_top in stmts:
            if isinstance(st_top, ast.FunctionDef) and st_top.name not in ambiguous_nested_defs:
                nested_explicit_defs.add(st_top.name)
            elif isinstance(st_top, ast.ClassDef):
                local_class_names.add(st_top.name)
        for st_any in stmts:
            for sub_cls in ast.walk(st_any):
                if isinstance(sub_cls, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and sub_cls is not st_any:
                    if isinstance(sub_cls, ast.ClassDef):
                        local_class_names.add(sub_cls.name)
        # Non-callable bindings in THIS scope (excludes unambiguous local def / name = lambda)
        cur_non_callable_shadows: Set[str] = (
            (set(non_callable_shadow_vars or ()) - (set(nested_def_counts.keys()) - ambiguous_nested_defs))
            | (
                (bound_in_scope | (set(nonlocal_poisoned or ()) - set(outer_callable_shadows or ())))
                - (set(nested_def_counts.keys()) - ambiguous_nested_defs)
            )
            | (rebound_nested_names & bound_in_scope)
            | set(initial_types or ())
        )
        top_shadows_here: Set[str] = (
            cur_non_callable_shadows
            | set(nested_def_counts.keys())
            | set(outer_callable_shadows or ())
        )
        base_pure_ho: Set[str] = set(pure_top_ho_defs if outer_pure_ho_defs is None else outer_pure_ho_defs)

        top_mut_sig_map: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]] = {
            t_nm: [t_val]
            for t_nm, t_val in func_mut_sigs.items()
            if t_nm not in top_shadows_here
        }
        visible_outer_mut_sigs: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]] = {
            o_nm: o_val
            for o_nm, o_val in (outer_nested_mut_sigs or {}).items()
            if o_nm not in cur_non_callable_shadows and o_nm not in nested_def_counts
        }
        base_mut_sigs = _merge_sig_maps(top_mut_sig_map, visible_outer_mut_sigs)
        local_nested_mut_sigs, local_cap_map = _collect_scope_nested_mut_sigs_and_caps(stmts, base_mut_sigs)
        nested_fn_mut_params.update(visible_outer_mut_sigs)
        nested_fn_mut_params.update(local_nested_mut_sigs)
        all_scope_mut_sigs = _merge_sig_maps(base_mut_sigs, local_nested_mut_sigs)

        def _mark_array_group(nm: str) -> None:
            q_a = [nm]
            seen_a: Set[str] = set()
            while q_a:
                cur_a = q_a.pop()
                if cur_a in seen_a:
                    continue
                seen_a.add(cur_a)
                array_group_vars.add(cur_a)
                for nb in alias_graph.get(cur_a, ()):
                    if nb not in seen_a:
                        q_a.append(nb)
                for elem_v in contained_vars.get(cur_a, ()):
                    if elem_v not in seen_a:
                        q_a.append(elem_v)
                for box_v in wrapped_in.get(cur_a, ()):
                    if box_v not in seen_a and var_types.get(box_v) != T_SCALAR:
                        q_a.append(box_v)
                for ch_v, pars in extracted_parent.items():
                    if cur_a in pars and ch_v not in seen_a:
                        q_a.append(ch_v)

        def _poison_var_group(nm: str, is_mutation: bool = False, deep_mutation: bool = False) -> bool:
            """Poison `nm` and all variables in its mutable alias / containment component."""
            if deep_mutation:
                is_mutation = True
            changed_p = False

            def _scalar_in_mut_chain(cand_v: str) -> bool:
                if cand_v in extracted_parent:
                    return True
                if cand_v not in alias_graph:
                    return False
                seen_ac: Set[str] = {cand_v}
                q_ac: List[str] = [cand_v]
                while q_ac:
                    u_ac = q_ac.pop()
                    for w_ac in alias_graph.get(u_ac, ()):
                        if w_ac in extracted_parent or w_ac in array_group_vars or var_types.get(w_ac) != T_SCALAR or w_ac in mutated_in_scope:
                            return True
                        if w_ac not in seen_ac:
                            seen_ac.add(w_ac)
                            q_ac.append(w_ac)
                return False

            q: List[Tuple[str, bool, bool]] = [(nm, deep_mutation, is_mutation)]
            seen_states: Set[Tuple[str, bool, bool]] = set()
            while q:
                cur_v, cur_deep, cur_mut = q.pop()
                if (cur_v, cur_deep, cur_mut) in seen_states:
                    continue
                seen_states.add((cur_v, cur_deep, cur_mut))
                # Immutable scalar variables cannot contain mutable sub-elements and cannot be mutated,
                # EXCEPT elements/views linked to T_ARRAY or extracted/aliased variables during mutation!
                if (
                    cur_v != nm
                    and var_types.get(cur_v) == T_SCALAR
                    and cur_v not in array_group_vars
                    and not (cur_mut and _scalar_in_mut_chain(cur_v))
                ):
                    continue
                if cur_mut:
                    mutated_in_scope.add(cur_v)
                if cur_deep and cur_mut:
                    deep_mutated_in_scope.add(cur_v)
                if cur_v not in poisoned:
                    poisoned.add(cur_v)
                    changed_p = True
                cur_t_v = var_types.get(cur_v)
                if cur_v in var_types:
                    var_types.pop(cur_v, None)
                    changed_p = True
                if cur_v in empty_lists:
                    empty_lists.discard(cur_v)
                    changed_p = True
                for nb in alias_graph.get(cur_v, ()):
                    q.append((nb, cur_deep, cur_mut))
                for box_v in wrapped_in.get(cur_v, ()):
                    q.append((box_v, cur_deep, cur_mut))
                for ch_v in extracted_children.get(cur_v, ()):
                    q.append((ch_v, cur_deep, False))
                if cur_mut:
                    for par_box in extracted_parent.get(cur_v, ()):
                        q.append((par_box, True, True))
                if cur_deep and (cur_t_v != T_SCALAR or cur_v in array_group_vars):
                    for elem_v in contained_vars.get(cur_v, ()):
                        q.append((elem_v, True, cur_mut))
            return changed_p

        def _link_alias(a: str, b: str) -> bool:
            if (
                a == b
                or a in top_mod_env
                or b in top_mod_env
                or a in from_origin
                or b in from_origin
                or a in ALLOWED_BUILTINS
                or b in ALLOWED_BUILTINS
            ):
                return False
            alias_graph.setdefault(a, set()).add(b)
            alias_graph.setdefault(b, set()).add(a)
            if (
                a in array_group_vars
                or var_types.get(a) in _ARRAY_BEARING_STATIC_TYPES
                or b in array_group_vars
                or var_types.get(b) in _ARRAY_BEARING_STATIC_TYPES
            ):
                _mark_array_group(a)
                _mark_array_group(b)
            ch_l = False
            if a in mutated_in_scope or a in deep_mutated_in_scope:
                if _poison_var_group(a, is_mutation=True, deep_mutation=(a in deep_mutated_in_scope)):
                    ch_l = True
            if b in mutated_in_scope or b in deep_mutated_in_scope:
                if _poison_var_group(b, is_mutation=True, deep_mutation=(b in deep_mutated_in_scope)):
                    ch_l = True
            return ch_l

        def _link_container_elem(box_nm: str, elem_nm: str) -> bool:
            if (
                box_nm == elem_nm
                or box_nm in top_mod_env
                or elem_nm in top_mod_env
                or box_nm in from_origin
                or elem_nm in from_origin
                or box_nm in ALLOWED_BUILTINS
                or elem_nm in ALLOWED_BUILTINS
            ):
                return False
            contained_vars.setdefault(box_nm, set()).add(elem_nm)
            wrapped_in.setdefault(elem_nm, set()).add(box_nm)
            if box_nm in array_group_vars or var_types.get(box_nm) in _ARRAY_BEARING_STATIC_TYPES:
                _mark_array_group(elem_nm)
            if (elem_nm in array_group_vars or var_types.get(elem_nm) in _ARRAY_BEARING_STATIC_TYPES) and var_types.get(box_nm) != T_SCALAR:
                _mark_array_group(box_nm)
            ch_c = False
            if elem_nm in mutated_in_scope or elem_nm in deep_mutated_in_scope:
                if _poison_var_group(box_nm, is_mutation=False, deep_mutation=False):
                    ch_c = True
            if box_nm in deep_mutated_in_scope:
                if _poison_var_group(elem_nm, is_mutation=True, deep_mutation=True):
                    ch_c = True
            return ch_c

        def _link_extracted(child_nm: str, parent_nm: str) -> bool:
            if (
                child_nm == parent_nm
                or child_nm in top_mod_env
                or parent_nm in top_mod_env
                or child_nm in from_origin
                or parent_nm in from_origin
                or child_nm in ALLOWED_BUILTINS
                or parent_nm in ALLOWED_BUILTINS
            ):
                return False
            extracted_parent.setdefault(child_nm, set()).add(parent_nm)
            extracted_children.setdefault(parent_nm, set()).add(child_nm)
            ch_e = False
            if parent_nm in array_group_vars or var_types.get(parent_nm) in _ARRAY_BEARING_STATIC_TYPES:
                _mark_array_group(child_nm)
            if child_nm in mutated_in_scope or child_nm in deep_mutated_in_scope:
                if _poison_var_group(parent_nm, is_mutation=True, deep_mutation=True):
                    ch_e = True
            if parent_nm in deep_mutated_in_scope:
                if _poison_var_group(child_nm, is_mutation=False, deep_mutation=True):
                    ch_e = True
            elif parent_nm in mutated_in_scope:
                if _poison_var_group(child_nm, is_mutation=False, deep_mutation=False):
                    ch_e = True
            return ch_e

        if initial_types:
            for k, v in initial_types.items():
                if k in poisoned:
                    continue
                if v in _ANY_STATIC_PARAM_TYPES:
                    var_types[k] = v
                    if v in _ARRAY_BEARING_STATIC_TYPES:
                        array_group_vars.add(k)
                else:
                    poisoned.add(k)

        # Count single-assignment local variables for bounded constant folding, collect non-numeric bindings,
        # and link mutable aliases across expressions (including NamedExpr inside comprehensions).
        def _scan_expr_aliases_and_walrus(expr: ast.AST | None, in_comp: bool = False) -> None:
            if expr is None:
                return
            stk_e: List[Tuple[ast.AST, bool]] = [(expr, in_comp)]
            while stk_e:
                nd_e, cmp_flag = stk_e.pop()
                if isinstance(nd_e, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if isinstance(nd_e, ast.Lambda):
                        for d in nd_e.args.defaults:
                            stk_e.append((d, cmp_flag))
                        for kd in nd_e.args.kw_defaults:
                            if kd is not None:
                                stk_e.append((kd, cmp_flag))
                    continue
                if isinstance(nd_e, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    for gi, g in enumerate(nd_e.generators):
                        stk_e.append((g.iter, cmp_flag or gi > 0))
                        stk_e.append((g.target, True))
                        for if_c in g.ifs:
                            stk_e.append((if_c, True))
                    if isinstance(nd_e, ast.DictComp):
                        stk_e.append((nd_e.key, True))
                        stk_e.append((nd_e.value, True))
                    else:
                        stk_e.append((nd_e.elt, True))
                    continue
                if isinstance(nd_e, ast.NamedExpr) and isinstance(nd_e.target, ast.Name):
                    nm_w = nd_e.target.id
                    assign_counts[nm_w] = assign_counts.get(nm_w, 0) + 1
                    if cmp_flag:
                        poisoned.add(nm_w)
                    r_d_e, r_x_e = _extract_direct_rhs_names(nd_e.value, captured_ret_map=local_cap_map)
                    for ra in _extract_alias_expr_names(nd_e.value, captured_ret_map=local_cap_map):
                        if ra in r_d_e:
                            _link_alias(nm_w, ra)
                        if ra in r_x_e:
                            _link_extracted(nm_w, ra)
                        elif ra not in r_d_e:
                            _link_container_elem(nm_w, ra)
                for ch_e in ast.iter_child_nodes(nd_e):
                    stk_e.append((ch_e, cmp_flag))

        def _count_direct_stmts(cur_stmts: Sequence[ast.stmt]) -> None:
            for st in cur_stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    assign_counts[st.name] = assign_counts.get(st.name, 0) + 2
                    poisoned.add(st.name)
                    for dec in st.decorator_list:
                        _scan_expr_aliases_and_walrus(dec)
                    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        for d in st.args.defaults:
                            _scan_expr_aliases_and_walrus(d)
                        for kd in st.args.kw_defaults:
                            if kd is not None:
                                _scan_expr_aliases_and_walrus(kd)
                    else:
                        for b in st.bases:
                            _scan_expr_aliases_and_walrus(b)
                        for kw in st.keywords:
                            _scan_expr_aliases_and_walrus(kw.value)
                    continue
                if isinstance(st, ast.Assign):
                    _scan_expr_aliases_and_walrus(st.value)
                    if (
                        len(st.targets) == 1
                        and isinstance(st.targets[0], (ast.Tuple, ast.List))
                        and isinstance(st.value, (ast.Tuple, ast.List))
                        and len(st.targets[0].elts) == len(st.value.elts)
                        and not any(isinstance(e, ast.Starred) for e in list(st.targets[0].elts) + list(st.value.elts))
                    ):
                        for t_e, r_e in zip(st.targets[0].elts, st.value.elts):
                            _scan_expr_aliases_and_walrus(t_e)
                            r_al = _extract_alias_expr_names(r_e, captured_ret_map=local_cap_map)
                            r_d_e, r_x_e = _extract_direct_rhs_names(r_e, captured_ret_map=local_cap_map)
                            for nm in _target_bound_names(t_e):
                                assign_counts[nm] = assign_counts.get(nm, 0) + 1
                                for ra in r_al:
                                    if ra in r_d_e and not isinstance(t_e, (ast.Tuple, ast.List)):
                                        _link_alias(nm, ra)
                                    if ra in r_x_e or isinstance(t_e, (ast.Tuple, ast.List)):
                                        _link_extracted(nm, ra)
                                    elif ra not in r_d_e:
                                        _link_container_elem(nm, ra)
                    else:
                        rhs_aliases = _extract_alias_expr_names(st.value, captured_ret_map=local_cap_map)
                        r_d_e, r_x_e = _extract_direct_rhs_names(st.value, captured_ret_map=local_cap_map)
                        for tgt in st.targets:
                            _scan_expr_aliases_and_walrus(tgt)
                            for nm in _target_bound_names(tgt):
                                assign_counts[nm] = assign_counts.get(nm, 0) + 1
                                for ra in rhs_aliases:
                                    if ra in r_d_e and not isinstance(tgt, (ast.Tuple, ast.List)):
                                        _link_alias(nm, ra)
                                    if ra in r_x_e or isinstance(tgt, (ast.Tuple, ast.List)):
                                        _link_extracted(nm, ra)
                                    elif ra not in r_d_e:
                                        _link_container_elem(nm, ra)
                elif isinstance(st, ast.AnnAssign):
                    _scan_expr_aliases_and_walrus(st.target)
                    _scan_expr_aliases_and_walrus(st.value)
                    rhs_aliases = _extract_alias_expr_names(st.value, captured_ret_map=local_cap_map)
                    r_d_e, r_x_e = _extract_direct_rhs_names(st.value, captured_ret_map=local_cap_map)
                    for nm in _target_bound_names(st.target):
                        if st.value is not None:
                            assign_counts[nm] = assign_counts.get(nm, 0) + 1
                            for ra in rhs_aliases:
                                if ra in r_d_e:
                                    _link_alias(nm, ra)
                                if ra in r_x_e:
                                    _link_extracted(nm, ra)
                                elif ra not in r_d_e:
                                    _link_container_elem(nm, ra)
                        else:
                            assign_counts[nm] = assign_counts.get(nm, 0) + 2
                elif isinstance(st, ast.AugAssign):
                    _scan_expr_aliases_and_walrus(st.target)
                    _scan_expr_aliases_and_walrus(st.value)
                    aug_rhs_aliases = (
                        _extract_alias_expr_names(st.value, captured_ret_map=local_cap_map)
                        if isinstance(st.value, (ast.List, ast.Tuple, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp))
                        else set()
                    )
                    for nm in _target_bound_names(st.target):
                        assign_counts[nm] = assign_counts.get(nm, 0) + 2
                        for ra in aug_rhs_aliases:
                            _link_container_elem(nm, ra)
                    for elt_a in _iter_atomic_targets(st.target):
                        if isinstance(elt_a, (ast.Subscript, ast.Attribute)):
                            cands_a = _extract_alias_expr_names(elt_a.value, captured_ret_map=local_cap_map)
                            if not cands_a:
                                rn_a = _root_name_of_expr(elt_a.value)
                                cands_a = {rn_a} if rn_a is not None else set()
                            for rn_a in cands_a:
                                for ra in aug_rhs_aliases:
                                    _link_container_elem(rn_a, ra)
                elif isinstance(st, (ast.For, ast.AsyncFor)):
                    _scan_expr_aliases_and_walrus(st.target)
                    _scan_expr_aliases_and_walrus(st.iter)
                    for nm in _target_bound_names(st.target):
                        assign_counts[nm] = assign_counts.get(nm, 0) + 2
                    _count_direct_stmts(st.body)
                    _count_direct_stmts(st.orelse)
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        _scan_expr_aliases_and_walrus(item.context_expr)
                        if item.optional_vars is not None:
                            _scan_expr_aliases_and_walrus(item.optional_vars)
                            ctx_aliases = _extract_alias_expr_names(item.context_expr, captured_ret_map=local_cap_map)
                            for nm in _target_bound_names(item.optional_vars):
                                assign_counts[nm] = assign_counts.get(nm, 0) + 2
                                poisoned.add(nm)
                                for ra in ctx_aliases:
                                    _link_extracted(nm, ra)
                    _count_direct_stmts(st.body)
                elif isinstance(st, ast.If):
                    _scan_expr_aliases_and_walrus(st.test)
                    _count_direct_stmts(st.body)
                    _count_direct_stmts(st.orelse)
                elif isinstance(st, ast.While):
                    _scan_expr_aliases_and_walrus(st.test)
                    _count_direct_stmts(st.body)
                    _count_direct_stmts(st.orelse)
                elif isinstance(st, ast.Try) or (hasattr(ast, "TryStar") and isinstance(st, ast.TryStar)):
                    _count_direct_stmts(st.body)
                    _count_direct_stmts(st.orelse)
                    _count_direct_stmts(st.finalbody)
                    for h in st.handlers:
                        _scan_expr_aliases_and_walrus(h.type)
                        if h.name:
                            assign_counts[h.name] = assign_counts.get(h.name, 0) + 2
                            poisoned.add(h.name)
                        _count_direct_stmts(h.body)
                elif isinstance(st, ast.Match):
                    _scan_expr_aliases_and_walrus(st.subject)
                    subj_aliases = _extract_alias_expr_names(st.subject, captured_ret_map=local_cap_map)
                    for case in st.cases:
                        _scan_expr_aliases_and_walrus(case.guard)
                        for nm in _collect_pattern_bound_names(case.pattern):
                            assign_counts[nm] = assign_counts.get(nm, 0) + 2
                            poisoned.add(nm)
                            for ra in subj_aliases:
                                _link_extracted(nm, ra)
                        _count_direct_stmts(case.body)
                elif isinstance(st, ast.Delete):
                    for tgt in st.targets:
                        _scan_expr_aliases_and_walrus(tgt)
                        for nm in _target_bound_names(tgt):
                            poisoned.add(nm)
                elif isinstance(st, (ast.Global, ast.Nonlocal)):
                    for nm in st.names:
                        poisoned.add(nm)
                else:
                    for ch_nd in ast.iter_child_nodes(st):
                        if isinstance(ch_nd, ast.expr):
                            _scan_expr_aliases_and_walrus(ch_nd)

        _count_direct_stmts(stmts)
        if initial_types:
            for k in initial_types:
                assign_counts[k] = assign_counts.get(k, 0) + 2

        # Collect ALL outer variable mutations performed by nested closures/lambdas/classes/comprehensions
        closure_mutated_vars: Set[str] = set()
        closure_rebound_vars: Set[str] = set()

        def _analyze_closure_unit(
            unit_stmts: Sequence[ast.stmt],
            unit_args: ast.arguments | None,
            unit_own_bound: Set[str],
            avail_outer_sigs: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]],
            unit_cap_map: Dict[str, Set[str]],
        ) -> bool:
            did_mutate_outer = False
            unit_own_params: Set[str] = {p.arg for p in _all_function_params(unit_args)} if unit_args is not None else set()
            eff_own_bound = set(unit_own_bound)
            if (
                len(unit_stmts) == 1
                and isinstance(unit_stmts[0], ast.Expr)
                and isinstance(unit_stmts[0].value, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp))
                and unit_stmts[0].value.generators
            ):
                _g0 = unit_stmts[0].value.generators[0]
                _g0_iter_refs = _extract_alias_expr_names(_g0.iter, captured_ret_map=unit_cap_map) & scope_vars
                _g0_tgt_names = _target_bound_names(_g0.target)
                eff_own_bound -= (_g0_tgt_names & _g0_iter_refs)
            outer_self: Dict[str, Set[str]] = {}
            outer_elem: Dict[str, Set[str]] = {}
            outer_wrap: Dict[str, Set[str]] = {}
            key_to_bv: Dict[str, str] = {}
            for bv in scope_vars:
                if bv not in unit_own_params and bv not in eff_own_bound:
                    outer_self[bv] = {bv}
                    outer_elem[bv] = set()
                    outer_wrap[bv] = set()
                    key_to_bv[bv] = bv
                tag_bv = f"{OUTER_CAP_PREFIX}{bv}"
                outer_self[tag_bv] = {tag_bv}
                outer_elem[tag_bv] = set()
                outer_wrap[tag_bv] = set()
                key_to_bv[tag_bv] = bv
            if unit_args is not None:
                pos_a = list(unit_args.posonlyargs) + list(unit_args.args)
                n_def = len(unit_args.defaults)
                for arg_n, def_e in zip(pos_a[len(pos_a) - n_def :], unit_args.defaults):
                    d_r, x_r = _extract_direct_rhs_names(def_e, captured_ret_map=unit_cap_map)
                    for bv in _extract_alias_expr_names(def_e, captured_ret_map=unit_cap_map) & scope_vars:
                        tag_bv = f"{OUTER_CAP_PREFIX}{bv}"
                        outer_wrap.setdefault(tag_bv, set()).add(arg_n.arg)
                        outer_self.setdefault(tag_bv, set())
                        outer_elem.setdefault(tag_bv, set())
                        key_to_bv[tag_bv] = bv
                        if bv in d_r:
                            outer_self[tag_bv].add(arg_n.arg)
                        elif bv in x_r:
                            outer_elem[tag_bv].add(arg_n.arg)
                for kw_n, kw_def in zip(unit_args.kwonlyargs, unit_args.kw_defaults):
                    if kw_def is not None:
                        d_r, x_r = _extract_direct_rhs_names(kw_def, captured_ret_map=unit_cap_map)
                        for bv in _extract_alias_expr_names(kw_def, captured_ret_map=unit_cap_map) & scope_vars:
                            tag_bv = f"{OUTER_CAP_PREFIX}{bv}"
                            outer_wrap.setdefault(tag_bv, set()).add(kw_n.arg)
                            outer_self.setdefault(tag_bv, set())
                            outer_elem.setdefault(tag_bv, set())
                            key_to_bv[tag_bv] = bv
                            if bv in d_r:
                                outer_self[tag_bv].add(kw_n.arg)
                            elif bv in x_r:
                                outer_elem[tag_bv].add(kw_n.arg)

            tagged_unit_cap_map: Dict[str, Set[str]] = {
                k: {f"{OUTER_CAP_PREFIX}{v}" for v in vs}
                for k, vs in unit_cap_map.items()
                if k not in unit_own_params and k not in eff_own_bound and vs
            }
            unit_inner_sigs, unit_inner_caps = _collect_scope_nested_mut_sigs_and_caps(unit_stmts, avail_outer_sigs, tagged_unit_cap_map)
            unit_avail_sigs = _merge_sig_maps(avail_outer_sigs, unit_inner_sigs)

            _propagate_alias_flows_into(unit_stmts, outer_self, outer_elem, outer_wrap, captured_ret_map=unit_inner_caps)
            dir_m, dp_m = _direct_mutated_var_sets(unit_stmts, captured_ret_map=unit_inner_caps)
            if (dir_m | dp_m) - eff_own_bound - unit_own_params:
                did_mutate_outer = True
            all_bvs = set(outer_self.keys()) | set(outer_elem.keys()) | set(outer_wrap.keys())
            for bv_k in all_bvs:
                any_bv = outer_self.get(bv_k, set()) | outer_elem.get(bv_k, set()) | outer_wrap.get(bv_k, set())
                if (dir_m & (outer_self.get(bv_k, set()) | outer_elem.get(bv_k, set()))) or (dp_m & any_bv):
                    closure_mutated_vars.add(key_to_bv[bv_k])
                    did_mutate_outer = True

            for r_nd in unit_stmts:
                for sub in ast.walk(r_nd):
                    if isinstance(sub, (ast.Yield, ast.YieldFrom, ast.Global, ast.ClassDef, ast.AsyncFunctionDef, ast.Await)):
                        did_mutate_outer = True
                    if isinstance(sub, ast.Nonlocal):
                        closure_mutated_vars.update(sub.names)
                        closure_rebound_vars.update(sub.names)
                        did_mutate_outer = True
                    elif isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                        if sub.target.id in scope_vars and sub.target.id not in unit_own_params and sub.target.id not in eff_own_bound:
                            closure_mutated_vars.add(sub.target.id)
                            closure_rebound_vars.add(sub.target.id)
                            did_mutate_outer = True
                    elif isinstance(sub, ast.Call):
                        c_variants: List[Tuple[SigShape, Set[str], Set[str]]] = []
                        if isinstance(sub.func, ast.Name) and sub.func.id in unit_avail_sigs:
                            c_variants.extend(unit_avail_sigs[sub.func.id])
                        elif isinstance(sub.func, ast.Lambda):
                            lam_sig = _func_sig_shape(sub.func.args)
                            lam_any, lam_dp = _analyze_single_body_mut_set([ast.Return(value=sub.func.body)], sub.func.args, unit_avail_sigs, captured_ret_map=unit_inner_caps)
                            c_variants.append((lam_sig, lam_any, lam_dp))
                        for c_sig, c_any, c_deep in c_variants:
                            for arg_e in _call_mutated_arg_exprs(sub, c_sig, c_any):
                                d_a, x_a = _extract_direct_rhs_names(arg_e, captured_ret_map=unit_inner_caps)
                                for bv_k in all_bvs:
                                    any_bv = outer_self.get(bv_k, set()) | outer_elem.get(bv_k, set()) | outer_wrap.get(bv_k, set())
                                    if (d_a & (outer_self.get(bv_k, set()) | outer_elem.get(bv_k, set()))) or (x_a & any_bv):
                                        closure_mutated_vars.add(key_to_bv[bv_k])
                                        did_mutate_outer = True
                            for arg_e in _call_mutated_arg_exprs(sub, c_sig, c_deep):
                                a_all = _extract_alias_expr_names(arg_e, captured_ret_map=unit_inner_caps)
                                for bv_k in all_bvs:
                                    any_bv = outer_self.get(bv_k, set()) | outer_elem.get(bv_k, set()) | outer_wrap.get(bv_k, set())
                                    if a_all & any_bv:
                                        closure_mutated_vars.add(key_to_bv[bv_k])
                                        did_mutate_outer = True
                        ho_seqs, ho_elems = _higher_order_mutated_seq_exprs(sub, unit_avail_sigs, captured_ret_map=unit_inner_caps)
                        for seq_e in ho_seqs:
                            if ho_elems:
                                a_all = _extract_alias_expr_names(seq_e, captured_ret_map=unit_inner_caps)
                                for bv_k in all_bvs:
                                    any_bv = outer_self.get(bv_k, set()) | outer_elem.get(bv_k, set()) | outer_wrap.get(bv_k, set())
                                    if a_all & any_bv:
                                        closure_mutated_vars.add(key_to_bv[bv_k])
                                        did_mutate_outer = True
                            else:
                                d_a, x_a = _extract_direct_rhs_names(seq_e, captured_ret_map=unit_inner_caps)
                                for bv_k in all_bvs:
                                    any_bv = outer_self.get(bv_k, set()) | outer_elem.get(bv_k, set()) | outer_wrap.get(bv_k, set())
                                    if (d_a & (outer_self.get(bv_k, set()) | outer_elem.get(bv_k, set()))) or (x_a & any_bv):
                                        closure_mutated_vars.add(key_to_bv[bv_k])
                                        did_mutate_outer = True
            return did_mutate_outer

        def _scan_enclosing_expr_mutations(expr: ast.AST | None) -> None:
            if expr is None:
                return
            e_stk: List[ast.AST] = [expr]
            while e_stk:
                sub = e_stk.pop()
                if isinstance(sub, ast.Lambda):
                    for d in sub.args.defaults:
                        e_stk.append(d)
                    for kd in sub.args.kw_defaults:
                        if kd is not None:
                            e_stk.append(kd)
                    _analyze_closure_unit([ast.Return(value=sub.body)], sub.args, set(), all_scope_mut_sigs, local_cap_map)
                    continue
                if isinstance(sub, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    comp_tgts: Set[str] = set()
                    for gi, g in enumerate(sub.generators):
                        comp_tgts.update(_target_bound_names(g.target))
                        if gi == 0:
                            e_stk.append(g.iter)
                    _analyze_closure_unit([ast.Expr(value=sub)], None, comp_tgts, all_scope_mut_sigs, local_cap_map)
                    continue
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    if sub.target.id in scope_vars:
                        closure_mutated_vars.add(sub.target.id)
                        closure_rebound_vars.add(sub.target.id)
                elif isinstance(sub, ast.comprehension):
                    for elt in _iter_atomic_targets(sub.target):
                        if isinstance(elt, (ast.Subscript, ast.Attribute)):
                            for ref_v in _extract_alias_expr_names(elt.value, captured_ret_map=local_cap_map):
                                if ref_v in scope_vars:
                                    closure_mutated_vars.add(ref_v)
                elif isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Attribute) and sub.func.attr in CONTAINER_MUTATOR_METHODS:
                        for ref_v in _extract_alias_expr_names(sub.func.value, captured_ret_map=local_cap_map):
                            if ref_v in scope_vars:
                                closure_mutated_vars.add(ref_v)
                        if isinstance(sub.func.value, ast.Name) and sub.func.value.id in {"list", "dict", "set", "bytearray"}:
                            for a_e in sub.args:
                                for ref_v in _extract_alias_expr_names(a_e, captured_ret_map=local_cap_map):
                                    if ref_v in scope_vars:
                                        closure_mutated_vars.add(ref_v)
                    elif isinstance(sub.func, ast.Name) and sub.func.id in all_scope_mut_sigs:
                        for c_sig, c_any, c_deep in all_scope_mut_sigs[sub.func.id]:
                            for arg_e in _call_mutated_arg_exprs(sub, c_sig, c_any | c_deep):
                                for ref_v in _extract_alias_expr_names(arg_e, captured_ret_map=local_cap_map):
                                    if ref_v in scope_vars:
                                        closure_mutated_vars.add(ref_v)
                    elif isinstance(sub.func, ast.Lambda):
                        lam_sig = _func_sig_shape(sub.func.args)
                        lam_any, lam_deep = _analyze_single_body_mut_set([ast.Return(value=sub.func.body)], sub.func.args, all_scope_mut_sigs, captured_ret_map=local_cap_map)
                        for arg_e in _call_mutated_arg_exprs(sub, lam_sig, lam_any | lam_deep):
                            for ref_v in _extract_alias_expr_names(arg_e, captured_ret_map=local_cap_map):
                                if ref_v in scope_vars:
                                    closure_mutated_vars.add(ref_v)
                    ho_seqs, _ = _higher_order_mutated_seq_exprs(sub, all_scope_mut_sigs, captured_ret_map=local_cap_map)
                    for seq_e in ho_seqs:
                        for ref_v in _extract_alias_expr_names(seq_e, captured_ret_map=local_cap_map):
                            if ref_v in scope_vars:
                                closure_mutated_vars.add(ref_v)
                for ch_sub in ast.iter_child_nodes(sub):
                    e_stk.append(ch_sub)

        _direct_def_nodes: Dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}

        def _collect_nested_closure_mutations(cur_stmts: Sequence[ast.stmt]) -> None:
            stk_n: List[ast.AST] = list(cur_stmts)
            while stk_n:
                nd = stk_n.pop()
                if isinstance(nd, ast.ClassDef):
                    for dec in nd.decorator_list:
                        _scan_enclosing_expr_mutations(dec)
                    for b in nd.bases:
                        _scan_enclosing_expr_mutations(b)
                    for kw in nd.keywords:
                        _scan_enclosing_expr_mutations(kw.value)
                    cls_nonlocal: Set[str] = set()
                    for c_sub in ast.walk(nd):
                        if isinstance(c_sub, ast.Nonlocal):
                            cls_nonlocal.update(c_sub.names)
                    cls_own = _collect_own_scope_bound_names(nd.body) - cls_nonlocal
                    _analyze_closure_unit(nd.body, None, cls_own, all_scope_mut_sigs, local_cap_map)
                    continue
                if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        for dec in nd.decorator_list:
                            _scan_enclosing_expr_mutations(dec)
                        nd_body: Sequence[ast.stmt] = nd.body
                        nd_nonlocal: Set[str] = set()
                        for f_sub in ast.walk(nd):
                            if isinstance(f_sub, ast.Nonlocal):
                                nd_nonlocal.update(f_sub.names)
                        nd_own_bound = _collect_own_scope_bound_names(nd.body) - nd_nonlocal
                    else:
                        nd_body = [ast.Return(value=nd.body)]
                        nd_own_bound = set()
                    for d in nd.args.defaults:
                        _scan_enclosing_expr_mutations(d)
                    for kd in nd.args.kw_defaults:
                        if kd is not None:
                            _scan_enclosing_expr_mutations(kd)
                    mut_outer = _analyze_closure_unit(nd_body, nd.args, nd_own_bound, all_scope_mut_sigs, local_cap_map)
                    if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _direct_def_nodes[nd.name] = nd
                        if mut_outer or isinstance(nd, ast.AsyncFunctionDef) or _has_non_immutable_default(nd):
                            nested_defs_mutating_outer.add(nd.name)
                    continue
                if isinstance(nd, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    comp_tgts: Set[str] = set()
                    for gi, g in enumerate(nd.generators):
                        comp_tgts.update(_target_bound_names(g.target))
                        if gi == 0:
                            stk_n.append(g.iter)
                    _analyze_closure_unit([ast.Expr(value=nd)], None, comp_tgts, all_scope_mut_sigs, local_cap_map)
                    continue
                for ch_nd in ast.iter_child_nodes(nd):
                    stk_n.append(ch_nd)

        _collect_nested_closure_mutations(stmts)
        for d_nm, d_nd in _direct_def_nodes.items():
            if d_nm not in ambiguous_nested_defs and d_nm not in closure_mutated_vars:
                nested_fn_arities[d_nm] = _fn_args_arity(d_nd.args)
        # Transitively taint nested defs calling outer-mutating helpers or non-pure external funcs
        _dirty_nd = True
        _nd_iters = 0
        _nd_max_iters = max(128, len(_direct_def_nodes) * 4 + 32)
        while _dirty_nd and _nd_iters < _nd_max_iters:
            _nd_iters += 1
            _dirty_nd = False
            for d_nm, d_nd in _direct_def_nodes.items():
                if d_nm in nested_defs_mutating_outer:
                    continue
                d_own = {p.arg for p in _all_function_params(d_nd.args)} | _collect_own_scope_bound_names(d_nd.body)
                for sub_d in ast.walk(d_nd):
                    if isinstance(sub_d, ast.Call):
                        if isinstance(sub_d.func, ast.Name):
                            fid = sub_d.func.id
                            if fid in d_own:
                                continue
                            if fid in nested_defs_mutating_outer:
                                nested_defs_mutating_outer.add(d_nm)
                                _dirty_nd = True
                                break
                            if fid in top_funcs and fid not in top_shadows_here and fid not in pure_top_ho_defs:
                                nested_defs_mutating_outer.add(d_nm)
                                _dirty_nd = True
                                break
                            if (
                                fid not in ALLOWED_BUILTINS
                                and fid not in from_origin
                                and _is_cast_callable_expr(sub_d.func) is None
                                and fid not in (_direct_def_nodes.keys() - ambiguous_nested_defs - closure_mutated_vars)
                                and fid not in (base_pure_ho - cur_non_callable_shadows - set(nested_def_counts.keys()))
                            ):
                                nested_defs_mutating_outer.add(d_nm)
                                _dirty_nd = True
                                break
                        elif isinstance(sub_d.func, ast.Attribute):
                            if _resolve_module_attr(sub_d.func, top_mod_env) is None and sub_d.func.attr not in (PURE_NUMERIC_VALUE_METHODS | PURE_LIST_METHODS):
                                nested_defs_mutating_outer.add(d_nm)
                                _dirty_nd = True
                                break
                        elif not isinstance(sub_d.func, ast.Lambda):
                            nested_defs_mutating_outer.add(d_nm)
                            _dirty_nd = True
                            break
        if _dirty_nd:
            nested_defs_mutating_outer.update(_direct_def_nodes.keys())
            convergence_failures.append(
                f"{current_self_name or '<scope>'}: nested mutation propagation exceeded safety ceiling (fail-closed)"
            )
        ambiguous_nested_defs.update(closure_mutated_vars & set(nested_def_counts.keys()))

        def _merge_types(t1: str | None, t2: str | None) -> str | None:
            return _merge_static_types(t1, t2)

        for cm_var in list(closure_mutated_vars):
            _poison_var_group(cm_var, is_mutation=True, deep_mutation=True)

        def _has_uninit_local_ref(
            expr: ast.AST | None,
            local_env: Dict[str, str],
            local_poison: Set[str],
        ) -> bool:
            if expr is None:
                return False
            comp_bound: Set[str] = set()
            stack: List[Tuple[ast.AST, Set[str]]] = [(expr, comp_bound)]
            while stack:
                nd, bnd = stack.pop()
                if isinstance(nd, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(nd, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    new_bnd = set(bnd)
                    for gen in nd.generators:
                        new_bnd.update(_target_bound_names(gen.target))
                        stack.append((gen.iter, bnd))
                        stack.append((gen.target, new_bnd))
                        for if_c in gen.ifs:
                            stack.append((if_c, new_bnd))
                    if isinstance(nd, ast.DictComp):
                        stack.append((nd.key, new_bnd))
                        stack.append((nd.value, new_bnd))
                    else:
                        stack.append((nd.elt, new_bnd))
                    continue
                if isinstance(nd, ast.Name) and isinstance(nd.ctx, ast.Load):
                    if (
                        _allow_bot_flag
                        and nd.id not in bnd
                        and nd.id in nested_def_counts
                        and nd.id not in ambiguous_nested_defs
                        and nd.id not in closure_mutated_vars
                        and nested_fn_ret_map.get(nd.id) in {None, T_BOTTOM, T_CORO_BOTTOM}
                    ):
                        return True
                    if (
                        nd.id not in bnd
                        and nd.id in bound_in_scope
                        and nd.id not in local_env
                        and nd.id not in local_poison
                        and nd.id not in top_mod_env
                        and nd.id not in from_origin
                        and nd.id not in nested_fn_ret_map
                    ):
                        return True
                for ch_nd in ast.iter_child_nodes(nd):
                    stack.append((ch_nd, bnd))
            return False

        _unsettled_p_set: Set[str] = set(unsettled_params or ()) - bound_in_scope

        def _has_unsettled_param_ref(
            expr: ast.AST | None,
            local_env: Dict[str, str],
            local_poison: Set[str],
        ) -> bool:
            if not allow_unsettled_call_bot or not _unsettled_p_set or expr is None:
                return False
            stack_u: List[Tuple[ast.AST, Set[str]]] = [(expr, set())]
            while stack_u:
                nd, bnd = stack_u.pop()
                if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    continue
                if isinstance(nd, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    new_bnd = set(bnd)
                    for gen in nd.generators:
                        new_bnd.update(_target_bound_names(gen.target))
                        stack_u.append((gen.iter, bnd))
                        stack_u.append((gen.target, new_bnd))
                        for if_c in gen.ifs:
                            stack_u.append((if_c, new_bnd))
                    if isinstance(nd, ast.DictComp):
                        stack_u.append((nd.key, new_bnd))
                        stack_u.append((nd.value, new_bnd))
                    else:
                        stack_u.append((nd.elt, new_bnd))
                    continue
                if isinstance(nd, ast.Name) and isinstance(nd.ctx, ast.Load):
                    if (
                        nd.id not in bnd
                        and nd.id in _unsettled_p_set
                        and nd.id not in local_env
                        and nd.id in local_poison
                    ):
                        return True
                for ch_nd in ast.iter_child_nodes(nd):
                    stack_u.append((ch_nd, bnd))
            return False

        for k_init, v_init in list(var_types.items()):
            if v_init in _ARRAY_BEARING_STATIC_TYPES:
                _mark_array_group(k_init)

        def _bind_var(nm: str, typ: str | None, allow_poison: bool = True) -> bool:
            if nm in poisoned:
                return False
            if typ is None:
                if not allow_poison:
                    if var_types.get(nm) in {T_BOTTOM, T_CORO_BOTTOM}:
                        var_types.pop(nm, None)
                        return True
                    if nm not in var_types and nm not in empty_lists:
                        return False
                poisoned.add(nm)
                var_types.pop(nm, None)
                empty_lists.discard(nm)
                return True
            if typ in _ARRAY_BEARING_STATIC_TYPES and nm not in array_group_vars:
                _mark_array_group(nm)
            if typ == T_EMPTY_SEQ:
                if nm not in var_types:
                    var_types[nm] = T_EMPTY_SEQ
                    empty_lists.add(nm)
                    return True
                return False
            if nm in empty_lists:
                empty_lists.discard(nm)
            if nm not in var_types:
                var_types[nm] = typ
                if typ in _ARRAY_BEARING_STATIC_TYPES:
                    _mark_array_group(nm)
                return True
            merged = _merge_types(var_types[nm], typ)
            if merged is None:
                poisoned.add(nm)
                var_types.pop(nm, None)
                return True
            if merged != var_types[nm]:
                var_types[nm] = merged
                if merged in _ARRAY_BEARING_STATIC_TYPES:
                    _mark_array_group(nm)
                return True
            return False

        def _promote_seq_aliases_to_array_seq(root_nm: str) -> bool:
            q_sa: List[str] = [root_nm]
            seen_sa: Set[str] = set()
            ch_sa = False
            while q_sa:
                cur_sa = q_sa.pop()
                if cur_sa in seen_sa:
                    continue
                seen_sa.add(cur_sa)
                for nb in alias_graph.get(cur_sa, ()):
                    if nb not in seen_sa:
                        q_sa.append(nb)
                    if nb not in poisoned and var_types.get(nb) in {T_SEQ, T_EMPTY_SEQ}:
                        if _bind_var(nb, T_ARRAY_SEQ):
                            ch_sa = True
            return ch_sa

        # Identify local nested explicit defs eligible as pure higher-order callbacks
        for d_nm, d_nd in _direct_def_nodes.items():
            if (
                isinstance(d_nd, ast.FunctionDef)
                and d_nm not in ambiguous_nested_defs
                and d_nm not in closure_mutated_vars
                and d_nm not in nested_defs_mutating_outer
                and not _has_non_immutable_default(d_nd)
                and not any(
                    isinstance(s, (ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal, ast.ClassDef, ast.Await, ast.AsyncFunctionDef))
                    for s in ast.walk(d_nd)
                )
            ):
                if all((not m_any and not m_dp) for _, m_any, m_dp in nested_fn_mut_params.get(d_nm, ())):
                    pure_nested_ho_defs.add(d_nm)
        pure_ho_callbacks_in_scope: Set[str] = (
            (base_pure_ho - cur_non_callable_shadows - set(nested_def_counts.keys()))
            | pure_nested_ho_defs
        )

        # Track non-self call-site argument types for nested helpers inside this scope
        _active_nested_eval: List[str] = []
        _active_comp_shadows: List[Set[str]] = []
        _active_comp_arr_vars: List[Set[str]] = []
        _active_lambda_shadows: List[Set[str]] = []
        _active_narrowed_stack: List[Set[str]] = []
        nested_outer_call_args: Dict[str, List[Tuple[List[str | None], Dict[str, str | None]]]] = {}
        child_ancestor_recorded: Dict[str, List[Tuple[List[str | None], Dict[str, str | None]]]] = {}
        top_call_args_acc: Dict[str, List[Tuple[List[str | None], Dict[str, str | None]]]] = {}

        def _record_nested_call_site(
            fn_id: str,
            pos_ts: List[str | None],
            kw_ts: Dict[str, str | None],
        ) -> None:
            if any(fn_id in sh for sh in _active_comp_shadows):
                return
            if current_self_name is not None and fn_id == current_self_name and out_self_calls is not None:
                if fn_id not in bound_in_scope and fn_id not in cur_non_callable_shadows:
                    out_self_calls.append((pos_ts, kw_ts))
                return
            if fn_id in _active_nested_eval:
                return
            if fn_id in nested_def_counts:
                nested_outer_call_args.setdefault(fn_id, []).append((pos_ts, kw_ts))
            elif (
                ancestor_call_targets is not None
                and fn_id in ancestor_call_targets
                and fn_id not in bound_in_scope
                and fn_id not in cur_non_callable_shadows
            ):
                child_ancestor_recorded.setdefault(fn_id, []).append((pos_ts, kw_ts))

        def _record_top_call_site(
            fn_id: str,
            pos_ts: List[str | None],
            kw_ts: Dict[str, str | None],
        ) -> None:
            if out_top_call_args is None:
                return
            if any(fn_id in sh for sh in _active_comp_shadows):
                return
            if (
                fn_id in unique_top_funcs
                and fn_id not in top_shadows_here
                and fn_id not in bound_in_scope
                and fn_id not in cur_non_callable_shadows
                and fn_id not in nested_def_counts
                and fn_id not in nested_fn_ret_map
                and fn_id not in from_origin
            ):
                top_call_args_acc.setdefault(fn_id, []).append((list(pos_ts), dict(kw_ts)))

        def _eval_ho_cb_lambda_body(
            lam: ast.Lambda,
            seq_exprs: Sequence[ast.AST],
            local_env: Dict[str, str],
            local_poison: Set[str],
            *,
            multi_scalar: bool = False,
            seq_ts: Sequence[str | None] | None = None,
        ) -> Tuple[str | None, bool]:
            lam_pos = list(lam.args.posonlyargs) + list(lam.args.args)
            all_lam_ps = {p.arg for p in _all_function_params(lam.args)}
            if seq_ts is None:
                seq_ts = [_expr_type_in_env(se, local_env, local_poison) for se in seq_exprs]
            elem_ts: List[str] = []
            has_arr_seq = False
            for se, st in zip(seq_exprs, seq_ts):
                is_arr_s = (
                    st in _ARRAY_BEARING_STATIC_TYPES
                    or (st != T_SEQ_TUPLE and id(se) in array_elem_expr_ids)
                    or (st != T_SEQ_TUPLE and bool(_extract_alias_expr_names(se, captured_ret_map=local_cap_map) & array_group_vars))
                )
                if is_arr_s:
                    has_arr_seq = True
                    elem_ts.append(T_ARRAY)
                elif st == T_SEQ_TUPLE:
                    elem_ts.append(T_SEQ)
                else:
                    elem_ts.append(T_SCALAR)
            verified_scalar_inputs = (
                not lam.args.vararg
                and not lam.args.kwarg
                and not lam.args.kwonlyargs
                and not has_arr_seq
                and (
                    (multi_scalar and len(lam_pos) == 1 and all(st == T_SCALAR for st in seq_ts))
                    or (
                        not multi_scalar
                        and len(lam_pos) == len(seq_exprs)
                        and all(st in {T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ} for st in seq_ts)
                    )
                )
            )
            verified_seq_inputs = (
                not lam.args.vararg
                and not lam.args.kwarg
                and not lam.args.kwonlyargs
                and not multi_scalar
                and len(lam_pos) == len(seq_exprs)
                and all(st in (_NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}) for st in seq_ts)
            )
            lam_env = dict(local_env)
            lam_poison = set(local_poison)
            lam_pos_idx = {p_a.arg: idx_p for idx_p, p_a in enumerate(lam_pos)}
            for p_a in _all_function_params(lam.args):
                if verified_scalar_inputs and p_a in lam_pos:
                    lam_env[p_a.arg] = T_SCALAR
                    lam_poison.discard(p_a.arg)
                elif verified_seq_inputs and p_a in lam_pos:
                    lam_env[p_a.arg] = elem_ts[lam_pos_idx[p_a.arg]]
                    lam_poison.discard(p_a.arg)
                else:
                    lam_env.pop(p_a.arg, None)
                    lam_poison.add(p_a.arg)
            _active_comp_shadows.append(all_lam_ps)
            _active_lambda_shadows.append(all_lam_ps)
            try:
                body_t = _expr_type_in_env(lam.body, lam_env, lam_poison)
            finally:
                _active_lambda_shadows.pop()
                _active_comp_shadows.pop()
            n_expected_lam = 1 if multi_scalar else len(seq_exprs)
            if (
                lam.args.vararg is not None
                or lam.args.kwarg is not None
                or lam.args.kwonlyargs
                or len(lam_pos) != n_expected_lam
            ):
                return None, False
            return body_t, verified_scalar_inputs

        def _ho_callback_return_type(
            cb_e: ast.AST,
            seq_exprs: Sequence[ast.AST],
            local_env: Dict[str, str],
            local_poison: Set[str],
            *,
            seq_ts: Sequence[str | None] | None = None,
        ) -> str | None:
            if not seq_exprs:
                return None
            if seq_ts is None:
                seq_ts = [_expr_type_in_env(se, local_env, local_poison) for se in seq_exprs]
            if any(st not in (_NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}) for st in seq_ts):
                return None
            elem_ts_cb: List[str] = []
            has_arr_seq = False
            has_nested_seq = False
            for se, st in zip(seq_exprs, seq_ts):
                if st in _ARRAY_BEARING_STATIC_TYPES or (
                    st != T_SEQ_TUPLE
                    and (
                        id(se) in array_elem_expr_ids
                        or bool(_extract_alias_expr_names(se, captured_ret_map=local_cap_map) & array_group_vars)
                    )
                ):
                    has_arr_seq = True
                    elem_ts_cb.append(T_ARRAY)
                elif st == T_SEQ_TUPLE:
                    has_nested_seq = True
                    elem_ts_cb.append(T_SEQ)
                else:
                    elem_ts_cb.append(T_SCALAR)
            if isinstance(cb_e, ast.Lambda):
                body_t, verified_scalar = _eval_ho_cb_lambda_body(
                    cb_e, seq_exprs, local_env, local_poison, seq_ts=seq_ts
                )
                if verified_scalar and body_t == T_SCALAR:
                    return T_SCALAR
                lam_pos_cb = list(cb_e.args.posonlyargs) + list(cb_e.args.args)
                if (
                    not cb_e.args.vararg
                    and not cb_e.args.kwarg
                    and not cb_e.args.kwonlyargs
                    and len(lam_pos_cb) == len(seq_exprs)
                    and body_t in (_NUMERIC_VALUE_TYPES | {T_SEQ})
                ):
                    if body_t == T_ARRAY or (body_t != T_SEQ and id(cb_e.body) in array_elem_expr_ids):
                        return T_ARRAY
                    return body_t
                return None
            if isinstance(cb_e, ast.Name):
                cid = cb_e.id
                if cid in cur_non_callable_shadows or any(cid in sh for sh in _active_comp_shadows):
                    return None
                if cid in {"len", "all", "any", "bool"}:
                    return T_SCALAR
                if cid in BUILTIN_NUMERIC_CASTS:
                    return None if has_nested_seq else T_SCALAR
                if cid in {"abs", "round", "pow"}:
                    if has_nested_seq:
                        return None
                    if not has_arr_seq:
                        return T_SCALAR
                    return T_ARRAY if cid == "abs" else None
                cc = _is_cast_callable_expr(cb_e)
                if cc is not None and not cc[1]:
                    if (
                        cid in from_origin
                        and from_origin[cid][0] == "numpy"
                        and from_origin[cid][1] in NP_SCALAR_CAST_ATTRS
                    ):
                        return T_ARRAY if (has_arr_seq or has_nested_seq) else T_SCALAR
                    return None if (has_arr_seq or has_nested_seq) else T_SCALAR
                lib = _is_library_callable_expr(cb_e)
                if lib is not None:
                    mod_p, attr = lib
                    if mod_p in {"math", "cmath"} and attr not in {"modf", "frexp"}:
                        return None if has_nested_seq else T_SCALAR
                    if mod_p in {"mpmath", "mpmath.mp", "mpmath.iv"} and attr in MP_SCALAR_CAST_ATTRS:
                        return None if has_nested_seq else T_SCALAR
                    if mod_p == "numpy":
                        if attr in NP_SCALAR_CAST_ATTRS or attr in PURE_NUMERIC_SCALAR_NP_FUNCS:
                            return T_ARRAY if (has_arr_seq or has_nested_seq) else T_SCALAR
                        if attr in {"copy", "asarray", "array", "asfarray", "ravel", "flatten", "real", "imag", "conj", "conjugate", "abs", "fabs", "positive", "negative"}:
                            return T_ARRAY
                    if not has_arr_seq and not has_nested_seq and mod_p in {"mpmath", "mpmath.mp", "mpmath.iv"} and attr not in (
                        {"matrix", "zeros", "eye", "lu_solve", "eigsy", "eighe", "eigh", "eig", "qr", "svd"}
                        | MUTATING_MODULE_CALLS
                        | {"workdps", "extradps"}
                    ):
                        return T_SCALAR
                    return None
                if cid in pure_ho_callbacks_in_scope:
                    _cb_elem_ts = list(elem_ts_cb)
                    _record_nested_call_site(cid, _cb_elem_ts, {})
                    _record_top_call_site(cid, _cb_elem_ts, {})
                    if cid in nested_fn_ret_map:
                        ret_c = nested_fn_ret_map.get(cid)
                        if cid in ambiguous_nested_defs or cid in closure_mutated_vars:
                            return None
                        if not _arity_accepts(nested_fn_arities.get(cid), len(_cb_elem_ts)):
                            return None
                        n_req_c = nested_fn_req_params.get(cid, {})
                        n_pos_c = nested_fn_param_lists.get(cid, [])
                        for idx_c, el_c in enumerate(_cb_elem_ts):
                            if idx_c < len(n_pos_c) and n_pos_c[idx_c] in n_req_c:
                                if not _arg_matches_req(el_c, n_req_c[n_pos_c[idx_c]], allow_bot=False):
                                    return None
                        if (
                            ret_c != T_SCALAR
                            and any(
                                v in array_group_vars or local_env.get(v, var_types.get(v)) != T_SCALAR
                                for v in local_cap_map.get(cid, ())
                            )
                        ):
                            return None
                        return ret_c if ret_c in (_NUMERIC_VALUE_TYPES | {T_SEQ}) else None
                    if (
                        fn_return_map is not None
                        and cid in fn_return_map
                        and cid not in nested_def_counts
                    ):
                        eff_arity_all = fn_arity_map if fn_arity_map is not None else func_param_arities
                        if not _arity_accepts(eff_arity_all.get(cid), len(_cb_elem_ts)):
                            return None
                        eff_req_all = fn_req_map if fn_req_map is not None else required_numeric_params
                        eff_pos_all = fn_pos_map if fn_pos_map is not None else func_param_list
                        f_req_m = eff_req_all.get(cid, {})
                        f_pos_l = eff_pos_all.get(cid, [])
                        for idx_f, el_f in enumerate(_cb_elem_ts):
                            if idx_f < len(f_pos_l) and f_pos_l[idx_f] in f_req_m:
                                if not _arg_matches_req(el_f, f_req_m[f_pos_l[idx_f]], allow_bot=False):
                                    return None
                        ret_f = fn_return_map.get(cid)
                        return ret_f if ret_f in (_NUMERIC_VALUE_TYPES | {T_SEQ}) else None
                return None
            if isinstance(cb_e, ast.Attribute):
                cc = _is_cast_callable_expr(cb_e)
                lib = _is_library_callable_expr(cb_e)
                if cc is not None and not cc[1]:
                    if (
                        lib is not None
                        and lib[0] == "numpy"
                        and lib[1] in NP_SCALAR_CAST_ATTRS
                    ):
                        return T_ARRAY if (has_arr_seq or has_nested_seq) else T_SCALAR
                    return None if (has_arr_seq or has_nested_seq) else T_SCALAR
                if lib is not None:
                    mod_p, attr = lib
                    if mod_p in {"math", "cmath"} and attr not in {"modf", "frexp"}:
                        return None if has_nested_seq else T_SCALAR
                    if mod_p in {"mpmath", "mpmath.mp", "mpmath.iv"} and attr in MP_SCALAR_CAST_ATTRS:
                        return None if has_nested_seq else T_SCALAR
                    if mod_p == "numpy":
                        if attr in NP_SCALAR_CAST_ATTRS or attr in PURE_NUMERIC_SCALAR_NP_FUNCS:
                            return T_ARRAY if (has_arr_seq or has_nested_seq) else T_SCALAR
                        if attr in {"copy", "asarray", "array", "asfarray", "ravel", "flatten", "real", "imag", "conj", "conjugate", "abs", "fabs", "positive", "negative"}:
                            return T_ARRAY
                    if not has_arr_seq and not has_nested_seq and mod_p in {"mpmath", "mpmath.mp", "mpmath.iv"} and attr not in (
                        {"matrix", "zeros", "eye", "lu_solve", "eigsy", "eighe", "eigh", "eig", "qr", "svd"}
                        | MUTATING_MODULE_CALLS
                        | {"workdps", "extradps"}
                    ):
                        return T_SCALAR
                return None
            return None

        def _is_pure_ho_callback_in_scope(cb_e: ast.AST, allow_seq_cast: bool = False) -> bool:
            if isinstance(cb_e, ast.Name):
                cid = cb_e.id
                if cid in cur_non_callable_shadows or any(cid in sh for sh in _active_comp_shadows):
                    return False
                if cid in PURE_HIGHER_ORDER_BUILTINS:
                    return True
                cc = _is_cast_callable_expr(cb_e)
                if cc is not None and (allow_seq_cast or not cc[1]):
                    return True
                if _is_pure_library_ho_callback(cb_e):
                    return True
                return cid in pure_ho_callbacks_in_scope
            if isinstance(cb_e, ast.Attribute):
                if _is_pure_library_ho_callback(cb_e):
                    return True
                cc = _is_cast_callable_expr(cb_e)
                if cc is not None and (allow_seq_cast or not cc[1]):
                    return True
                return False
            if isinstance(cb_e, ast.Lambda):
                if _has_non_immutable_default(cb_e):
                    return False
                if any(isinstance(s, (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr)) for s in ast.walk(cb_e)):
                    return False
                lam_any, lam_dp = _analyze_single_body_mut_set(
                    [ast.Return(value=cb_e.body)],
                    cb_e.args,
                    all_scope_mut_sigs,
                    captured_ret_map=local_cap_map,
                )
                if lam_any or lam_dp:
                    return False
                dm_l, dp_l = _direct_mutated_var_sets([ast.Return(value=cb_e.body)], captured_ret_map=local_cap_map)
                if dm_l or dp_l:
                    return False
                lam_ps = {p.arg for p in _all_function_params(cb_e.args)}
                for sub_c in ast.walk(cb_e.body):
                    if isinstance(sub_c, ast.Call):
                        if isinstance(sub_c.func, ast.Name):
                            fid = sub_c.func.id
                            if fid in lam_ps:
                                continue
                            if fid in ALLOWED_BUILTINS or fid in from_origin or _is_cast_callable_expr(sub_c.func) is not None:
                                continue
                            if fid in pure_ho_callbacks_in_scope:
                                continue
                            return False
                        elif isinstance(sub_c.func, ast.Attribute):
                            if _resolve_module_attr(sub_c.func, top_mod_env) is not None:
                                continue
                            if sub_c.func.attr not in (PURE_NUMERIC_VALUE_METHODS | PURE_LIST_METHODS):
                                return False
                        elif not isinstance(sub_c.func, ast.Lambda):
                            return False
                return True
            return False

        def _expr_type_in_env(expr: ast.AST | None, local_env: Dict[str, str], local_poison: Set[str]) -> str | None:
            if expr is None:
                return None
            res_t = _eval_expr_type(expr, local_env, local_poison)
            if res_t is None:
                array_elem_expr_ids.discard(id(expr))
                expr_cache.pop(id(expr), None)
            else:
                expr_cache[id(expr)] = res_t
            return res_t

        def _eval_target_subexprs(tgt: ast.AST | None, local_env: Dict[str, str], local_poison: Set[str]) -> None:
            if tgt is None:
                return
            for elt_t in _iter_atomic_targets(tgt):
                if isinstance(elt_t, ast.Subscript):
                    _expr_type_in_env(elt_t.value, local_env, local_poison)
                    _expr_type_in_env(elt_t.slice, local_env, local_poison)
                elif isinstance(elt_t, ast.Attribute):
                    _expr_type_in_env(elt_t.value, local_env, local_poison)

        def _eval_expr_type(expr: ast.AST, local_env: Dict[str, str], local_poison: Set[str]) -> str | None:
            if isinstance(expr, ast.Constant):
                if isinstance(expr.value, (int, float, complex, bool)):
                    return T_SCALAR
                if expr.value is None:
                    return T_NONE
                return None
            if isinstance(expr, ast.Name):
                res_nm_t: str | None = None
                if expr.id in local_poison:
                    res_nm_t = None
                elif expr.id in local_env:
                    res_nm_t = local_env[expr.id]
                elif expr.id in from_origin and from_origin[expr.id][1] in SAFE_MODULE_SCALAR_CONSTANTS:
                    res_nm_t = T_SCALAR
                if res_nm_t is not None and (
                    (expr.id in array_group_vars and not any(expr.id in sh for sh in _active_comp_shadows))
                    or any(expr.id in ca for ca in _active_comp_arr_vars)
                ):
                    array_elem_expr_ids.add(id(expr))
                elif res_nm_t is None:
                    array_elem_expr_ids.discard(id(expr))
                return res_nm_t
            if isinstance(expr, ast.UnaryOp):
                ot = _expr_type_in_env(expr.operand, local_env, local_poison)
                if ot in _NUMERIC_VALUE_TYPES or ot == T_BOTTOM:
                    return ot
                return None
            if isinstance(expr, ast.BinOp):
                lt = _expr_type_in_env(expr.left, local_env, local_poison)
                rt = _expr_type_in_env(expr.right, local_env, local_poison)
                if (lt in _NUMERIC_VALUE_TYPES or lt == T_BOTTOM) and (rt in _NUMERIC_VALUE_TYPES or rt == T_BOTTOM):
                    if lt == T_BOTTOM or rt == T_BOTTOM:
                        return T_BOTTOM
                    return T_ARRAY if (lt == T_ARRAY or rt == T_ARRAY) else T_SCALAR
                if isinstance(expr.op, ast.Mult):
                    if (lt in {T_ARRAY_SEQ, T_ARRAY_TUPLE} and rt == T_SCALAR) or (
                        lt == T_SCALAR and rt in {T_ARRAY_SEQ, T_ARRAY_TUPLE}
                    ):
                        seq_side_t = lt if rt == T_SCALAR else rt
                        array_elem_expr_ids.add(id(expr))
                        return T_ARRAY_TUPLE if seq_side_t == T_ARRAY_TUPLE else T_ARRAY_SEQ
                    if lt in {T_SEQ_TUPLE} and rt == T_SCALAR:
                        return T_SEQ_TUPLE
                    if lt == T_SCALAR and rt in {T_SEQ_TUPLE}:
                        return T_SEQ_TUPLE
                    if lt in {T_SEQ, T_SCALAR_TUPLE} and rt == T_SCALAR:
                        if id(expr.left) in array_elem_expr_ids:
                            array_elem_expr_ids.add(id(expr))
                        return T_SEQ
                    if lt == T_SCALAR and rt in {T_SEQ, T_SCALAR_TUPLE}:
                        if id(expr.right) in array_elem_expr_ids:
                            array_elem_expr_ids.add(id(expr))
                        return T_SEQ
                if isinstance(expr.op, ast.Add):
                    if lt == T_EMPTY_SEQ and rt == T_EMPTY_SEQ:
                        return T_EMPTY_SEQ
                    if lt in {T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ} and rt in {T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ}:
                        if id(expr.left) in array_elem_expr_ids or id(expr.right) in array_elem_expr_ids:
                            array_elem_expr_ids.add(id(expr))
                        return T_SEQ
                    _seq_add_ok = {T_ARRAY_SEQ, T_ARRAY_TUPLE, T_SEQ, T_SCALAR_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}
                    if lt in _seq_add_ok and rt in _seq_add_ok:
                        if (
                            lt in {T_ARRAY_SEQ, T_ARRAY_TUPLE}
                            or rt in {T_ARRAY_SEQ, T_ARRAY_TUPLE}
                            or id(expr.left) in array_elem_expr_ids
                            or id(expr.right) in array_elem_expr_ids
                        ):
                            array_elem_expr_ids.add(id(expr))
                            return T_ARRAY_SEQ
                        if lt in {T_SEQ_TUPLE, T_EMPTY_SEQ} and rt in {T_SEQ_TUPLE, T_EMPTY_SEQ}:
                            return T_SEQ_TUPLE
                return None
            if isinstance(expr, ast.Compare):
                lt = _expr_type_in_env(expr.left, local_env, local_poison)
                comp_ts: List[str | None] = []
                if expr.comparators:
                    comp_ts.append(_expr_type_in_env(expr.comparators[0], local_env, local_poison))
                    for comp in expr.comparators[1:]:
                        comp_written = _own_scope_written_names_expr(comp)
                        if comp_written:
                            sc_env = dict(local_env)
                            sc_poison = set(local_poison)
                            comp_ts.append(_expr_type_in_env(comp, sc_env, sc_poison))
                            for w_nm in comp_written:
                                if _active_narrowed_stack and not any(w_nm in sh for sh in _active_lambda_shadows):
                                    _active_narrowed_stack[-1].discard(w_nm)
                                if w_nm in poisoned or w_nm in local_poison or w_nm in sc_poison:
                                    local_env.pop(w_nm, None)
                                    local_poison.add(w_nm)
                                else:
                                    m_w = _merge_types(local_env.get(w_nm), sc_env.get(w_nm))
                                    if m_w is None or m_w in {T_NONE, T_MAYBE_NONE, T_MAYBE_NONE_ARRAY}:
                                        local_env.pop(w_nm, None)
                                        local_poison.add(w_nm)
                                    else:
                                        local_env[w_nm] = m_w
                                        local_poison.discard(w_nm)
                        else:
                            comp_ts.append(_expr_type_in_env(comp, local_env, local_poison))
                all_c_ts = [lt, *comp_ts]
                if any(t not in (_NUMERIC_VALUE_TYPES | {T_BOTTOM}) for t in all_c_ts):
                    return None
                if T_BOTTOM in all_c_ts:
                    return T_BOTTOM
                return T_ARRAY if T_ARRAY in all_c_ts else T_SCALAR
            if isinstance(expr, ast.BoolOp):
                val_ts: List[str | None] = []
                if expr.values:
                    val_ts.append(_expr_type_in_env(expr.values[0], local_env, local_poison))
                    for v_nd in expr.values[1:]:
                        val_written = _own_scope_written_names_expr(v_nd)
                        if val_written:
                            sc_env = dict(local_env)
                            sc_poison = set(local_poison)
                            val_ts.append(_expr_type_in_env(v_nd, sc_env, sc_poison))
                            for w_nm in val_written:
                                if _active_narrowed_stack and not any(w_nm in sh for sh in _active_lambda_shadows):
                                    _active_narrowed_stack[-1].discard(w_nm)
                                if w_nm in poisoned or w_nm in local_poison or w_nm in sc_poison:
                                    local_env.pop(w_nm, None)
                                    local_poison.add(w_nm)
                                else:
                                    m_w = _merge_types(local_env.get(w_nm), sc_env.get(w_nm))
                                    if m_w is None or m_w in {T_NONE, T_MAYBE_NONE, T_MAYBE_NONE_ARRAY}:
                                        local_env.pop(w_nm, None)
                                        local_poison.add(w_nm)
                                    else:
                                        local_env[w_nm] = m_w
                                        local_poison.discard(w_nm)
                        else:
                            val_ts.append(_expr_type_in_env(v_nd, local_env, local_poison))
                if any(t not in (_NUMERIC_VALUE_TYPES | {T_BOTTOM}) for t in val_ts):
                    return None
                if T_BOTTOM in val_ts:
                    return T_BOTTOM
                return T_ARRAY if T_ARRAY in val_ts else T_SCALAR
            if isinstance(expr, ast.IfExp):
                _expr_type_in_env(expr.test, local_env, local_poison)
                var_nm_ie, is_none_ie = _is_is_none_test(expr.test)
                b_env = dict(local_env)
                b_poison = set(local_poison)
                o_env = dict(local_env)
                o_poison = set(local_poison)
                if var_nm_ie is not None and local_env.get(var_nm_ie) in {T_MAYBE_NONE, T_MAYBE_NONE_ARRAY}:
                    narrowed_t_ie = T_ARRAY if local_env.get(var_nm_ie) == T_MAYBE_NONE_ARRAY else T_SCALAR
                    if not is_none_ie:
                        b_env[var_nm_ie] = narrowed_t_ie
                        b_poison.discard(var_nm_ie)
                        o_env[var_nm_ie] = T_NONE
                        o_poison.discard(var_nm_ie)
                    else:
                        b_env[var_nm_ie] = T_NONE
                        b_poison.discard(var_nm_ie)
                        o_env[var_nm_ie] = narrowed_t_ie
                        o_poison.discard(var_nm_ie)
                bt = _expr_type_in_env(expr.body, b_env, b_poison)
                ot = _expr_type_in_env(expr.orelse, o_env, o_poison)
                ie_written = _own_scope_written_names_expr(expr.body) | _own_scope_written_names_expr(expr.orelse)
                for w_nm in ie_written:
                    if _active_narrowed_stack and not any(w_nm in sh for sh in _active_lambda_shadows):
                        _active_narrowed_stack[-1].discard(w_nm)
                    if w_nm in poisoned:
                        local_env.pop(w_nm, None)
                        local_poison.add(w_nm)
                    else:
                        bt_w = None if w_nm in b_poison else b_env.get(w_nm)
                        ot_w = None if w_nm in o_poison else o_env.get(w_nm)
                        m_w = _merge_types(bt_w, ot_w)
                        if m_w is None or m_w in {T_NONE, T_MAYBE_NONE, T_MAYBE_NONE_ARRAY}:
                            local_env.pop(w_nm, None)
                            local_poison.add(w_nm)
                        else:
                            local_env[w_nm] = m_w
                            local_poison.discard(w_nm)
                merged_ie = _merge_types(bt, ot)
                if merged_ie is None:
                    array_elem_expr_ids.discard(id(expr))
                    return None
                if (
                    bt in _ARRAY_BEARING_STATIC_TYPES
                    or ot in _ARRAY_BEARING_STATIC_TYPES
                    or id(expr.body) in array_elem_expr_ids
                    or id(expr.orelse) in array_elem_expr_ids
                ):
                    array_elem_expr_ids.add(id(expr))
                return merged_ie
            if isinstance(expr, ast.NamedExpr):
                _eval_target_subexprs(expr.target, local_env, local_poison)
                vt_w = _expr_type_in_env(expr.value, local_env, local_poison)
                if isinstance(expr.target, ast.Name):
                    nm_w = expr.target.id
                    if _active_narrowed_stack and not any(nm_w in sh for sh in _active_lambda_shadows):
                        _active_narrowed_stack[-1].discard(nm_w)
                    if nm_w in poisoned or vt_w is None or vt_w in {T_NONE, T_MAYBE_NONE, T_MAYBE_NONE_ARRAY}:
                        local_env.pop(nm_w, None)
                        local_poison.add(nm_w)
                    else:
                        local_env[nm_w] = vt_w
                        local_poison.discard(nm_w)
                    if nm_w in local_poison:
                        array_elem_expr_ids.discard(id(expr))
                        return None
                if vt_w is None:
                    array_elem_expr_ids.discard(id(expr))
                    return None
                if id(expr.value) in array_elem_expr_ids or vt_w == T_ARRAY:
                    array_elem_expr_ids.add(id(expr))
                return vt_w
            if isinstance(expr, ast.Starred):
                _expr_type_in_env(expr.value, local_env, local_poison)
                return None
            if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
                if not expr.elts:
                    return T_EMPTY_SEQ
                elt_types: List[str | None] = []
                saw_empty_star = False
                has_arr_elt = False
                for e in expr.elts:
                    if isinstance(e, ast.Starred):
                        st_u = _expr_type_in_env(e.value, local_env, local_poison)
                        if st_u in _ARRAY_BEARING_STATIC_TYPES or (st_u != T_SEQ_TUPLE and id(e.value) in array_elem_expr_ids):
                            has_arr_elt = True
                        if st_u == T_EMPTY_SEQ:
                            saw_empty_star = True
                        elif st_u in {T_SEQ, T_SCALAR_TUPLE}:
                            elt_types.append(T_SCALAR)
                        elif st_u in {T_ARRAY, T_NUM_ITER, T_ARRAY_SEQ, T_ARRAY_TUPLE}:
                            elt_types.append(T_ARRAY)
                        elif st_u == T_SEQ_TUPLE:
                            elt_types.append(T_SEQ)
                        else:
                            elt_types.append(None)
                    else:
                        et_i = _expr_type_in_env(e, local_env, local_poison)
                        if et_i in _ARRAY_BEARING_STATIC_TYPES or (et_i != T_SEQ_TUPLE and id(e) in array_elem_expr_ids):
                            has_arr_elt = True
                        elt_types.append(et_i)
                if any(t is None for t in elt_types):
                    array_elem_expr_ids.discard(id(expr))
                    return None
                if not elt_types and saw_empty_star:
                    array_elem_expr_ids.discard(id(expr))
                    return T_EMPTY_SEQ
                if all(t == T_SCALAR for t in elt_types):
                    if has_arr_elt:
                        array_elem_expr_ids.add(id(expr))
                    return T_SCALAR_TUPLE if isinstance(expr, ast.Tuple) else T_SEQ
                if all(t == T_ARRAY for t in elt_types):
                    array_elem_expr_ids.add(id(expr))
                    return T_ARRAY_TUPLE if isinstance(expr, ast.Tuple) else T_ARRAY_SEQ
                if all(t in _NUMERIC_VALUE_TYPES for t in elt_types):
                    array_elem_expr_ids.add(id(expr))
                    return T_ARRAY_TUPLE if isinstance(expr, ast.Tuple) else T_ARRAY_SEQ
                if all(t in {T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ} for t in elt_types):
                    if has_arr_elt:
                        array_elem_expr_ids.add(id(expr))
                    return T_SEQ_TUPLE
                if any(t in {T_ARRAY, T_ARRAY_SEQ, T_ARRAY_TUPLE} for t in elt_types) and all(
                    t in {T_ARRAY, T_ARRAY_SEQ, T_ARRAY_TUPLE, T_SEQ, T_SCALAR_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ} for t in elt_types
                ):
                    array_elem_expr_ids.add(id(expr))
                    return T_ARRAY_SEQ
                array_elem_expr_ids.discard(id(expr))
                return None
            if isinstance(expr, ast.Dict):
                for dk, dv in zip(expr.keys, expr.values):
                    if dk is not None:
                        _expr_type_in_env(dk, local_env, local_poison)
                    _expr_type_in_env(dv, local_env, local_poison)
                return None
            if isinstance(expr, ast.Slice):
                if expr.lower is not None:
                    _expr_type_in_env(expr.lower, local_env, local_poison)
                if expr.upper is not None:
                    _expr_type_in_env(expr.upper, local_env, local_poison)
                if expr.step is not None:
                    _expr_type_in_env(expr.step, local_env, local_poison)
                return T_SLICE
            if isinstance(expr, ast.Await):
                wt = _expr_type_in_env(expr.value, local_env, local_poison)
                return _unwrap_coro_type(wt)
            if isinstance(expr, ast.Yield):
                if expr.value is not None:
                    _expr_type_in_env(expr.value, local_env, local_poison)
                return None
            if isinstance(expr, ast.YieldFrom):
                _expr_type_in_env(expr.value, local_env, local_poison)
                return None
            if isinstance(expr, ast.Lambda):
                for d_l in expr.args.defaults:
                    _expr_type_in_env(d_l, local_env, local_poison)
                for kd_l in expr.args.kw_defaults:
                    if kd_l is not None:
                        _expr_type_in_env(kd_l, local_env, local_poison)
                return None
            if isinstance(expr, ast.FormattedValue):
                _expr_type_in_env(expr.value, local_env, local_poison)
                if expr.format_spec is not None:
                    _expr_type_in_env(expr.format_spec, local_env, local_poison)
                return None
            if isinstance(expr, ast.JoinedStr):
                for jv in expr.values:
                    _expr_type_in_env(jv, local_env, local_poison)
                return None
            def _iter_elem_static_type(it_tp: str | None) -> str | None:
                if it_tp in {T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ}:
                    return T_SCALAR
                if it_tp in {T_ARRAY, T_NUM_ITER, T_ARRAY_SEQ, T_ARRAY_TUPLE}:
                    return T_ARRAY
                if it_tp == T_SEQ_TUPLE:
                    return T_SEQ
                return None

            def _bind_comp_gen_targets(
                gen_nd: ast.comprehension,
                it_tp: str | None,
                is_arr_src: bool,
                cur_env: Dict[str, str],
                cur_poison: Set[str],
            ) -> Tuple[Dict[str, str | None], Set[str], bool]:
                tgt_nd = gen_nd.target
                bound_nms_g = _target_bound_names(tgt_nd)
                binds_g: Dict[str, str | None] = {}
                arr_tgts_g: Set[str] = set()
                if gen_nd.is_async:
                    return binds_g, arr_tgts_g, False
                if isinstance(tgt_nd, ast.Name):
                    el_tp = _iter_elem_static_type(it_tp)
                    if el_tp is None:
                        return binds_g, arr_tgts_g, False
                    binds_g[tgt_nd.id] = el_tp
                    if is_arr_src or el_tp in _ARRAY_BEARING_STATIC_TYPES:
                        arr_tgts_g.add(tgt_nd.id)
                    return binds_g, arr_tgts_g, True
                if (
                    isinstance(tgt_nd, (ast.Tuple, ast.List))
                    and not any(isinstance(e, ast.Starred) for e in tgt_nd.elts)
                    and all(isinstance(e, ast.Name) for e in tgt_nd.elts)
                ):
                    if (
                        it_tp == T_ZIP
                        and isinstance(gen_nd.iter, ast.Call)
                        and len(gen_nd.iter.args) == len(tgt_nd.elts)
                    ):
                        for z_arg, e_tgt in zip(gen_nd.iter.args, tgt_nd.elts):
                            zt_i = expr_cache.get(id(z_arg))
                            ze_tp = _iter_elem_static_type(zt_i)
                            if ze_tp is None:
                                return {}, set(), False
                            binds_g[e_tgt.id] = ze_tp
                            z_arr_i = (
                                zt_i in _ARRAY_BEARING_STATIC_TYPES
                                or (zt_i != T_SEQ_TUPLE and id(z_arg) in array_elem_expr_ids)
                                or (zt_i != T_SEQ_TUPLE and bool(_extract_alias_expr_names(z_arg, captured_ret_map=local_cap_map) & (array_group_vars | set().union(*_active_comp_arr_vars) if _active_comp_arr_vars else array_group_vars)))
                            )
                            if z_arr_i or ze_tp in _ARRAY_BEARING_STATIC_TYPES:
                                arr_tgts_g.add(e_tgt.id)
                        return binds_g, arr_tgts_g, True
                    if (
                        it_tp == T_ENUM
                        and len(tgt_nd.elts) == 2
                        and isinstance(gen_nd.iter, ast.Call)
                        and len(gen_nd.iter.args) >= 1
                    ):
                        base_e = gen_nd.iter.args[0]
                        bt_i = expr_cache.get(id(base_e))
                        be_tp = _iter_elem_static_type(bt_i)
                        if be_tp is None:
                            return {}, set(), False
                        binds_g[tgt_nd.elts[0].id] = T_SCALAR
                        binds_g[tgt_nd.elts[1].id] = be_tp
                        b_arr_i = (
                            bt_i in _ARRAY_BEARING_STATIC_TYPES
                            or (bt_i != T_SEQ_TUPLE and id(base_e) in array_elem_expr_ids)
                            or (bt_i != T_SEQ_TUPLE and bool(_extract_alias_expr_names(base_e, captured_ret_map=local_cap_map) & (array_group_vars | (set().union(*_active_comp_arr_vars) if _active_comp_arr_vars else set()))))
                        )
                        if b_arr_i or be_tp in _ARRAY_BEARING_STATIC_TYPES:
                            arr_tgts_g.add(tgt_nd.elts[1].id)
                        return binds_g, arr_tgts_g, True
                    if it_tp == T_SEQ_TUPLE:
                        for e_tgt in tgt_nd.elts:
                            binds_g[e_tgt.id] = T_SCALAR
                        return binds_g, set(), True
                return binds_g, arr_tgts_g, False

            if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
                comp_env = dict(local_env)
                comp_poison = set(local_poison)
                comp_sh: Set[str] = set()
                comp_arr: Set[str] = set()
                ok_all_gens = True
                for gi, gen in enumerate(expr.generators):
                    if gi == 0:
                        it_t = _expr_type_in_env(gen.iter, local_env, local_poison)
                        is_arr_it = (
                            it_t in _ARRAY_BEARING_STATIC_TYPES
                            or (it_t != T_SEQ_TUPLE and id(gen.iter) in array_elem_expr_ids)
                            or (it_t != T_SEQ_TUPLE and bool(_extract_alias_expr_names(gen.iter, captured_ret_map=local_cap_map) & array_group_vars))
                        )
                    else:
                        _active_comp_shadows.append(comp_sh)
                        _active_comp_arr_vars.append(comp_arr)
                        try:
                            it_t = _expr_type_in_env(gen.iter, comp_env, comp_poison)
                            is_arr_it = (
                                it_t in _ARRAY_BEARING_STATIC_TYPES
                                or (it_t != T_SEQ_TUPLE and id(gen.iter) in array_elem_expr_ids)
                                or (it_t != T_SEQ_TUPLE and bool(_extract_alias_expr_names(gen.iter, captured_ret_map=local_cap_map) & (array_group_vars | comp_arr)))
                            )
                        finally:
                            _active_comp_arr_vars.pop()
                            _active_comp_shadows.pop()
                    _active_comp_shadows.append(comp_sh)
                    _active_comp_arr_vars.append(comp_arr)
                    try:
                        binds_g, arr_tgts_g, ok_gen = _bind_comp_gen_targets(gen, it_t, is_arr_it, comp_env, comp_poison)
                    finally:
                        _active_comp_arr_vars.pop()
                        _active_comp_shadows.pop()
                    tgt_nms_g = _target_bound_names(gen.target)
                    comp_sh.update(tgt_nms_g)
                    comp_arr = (comp_arr - tgt_nms_g) | (arr_tgts_g if ok_gen else (tgt_nms_g if is_arr_it else set()))
                    if ok_gen:
                        for nm_g in tgt_nms_g:
                            b_tp = binds_g.get(nm_g)
                            if b_tp is not None:
                                comp_poison.discard(nm_g)
                                comp_env[nm_g] = b_tp
                            else:
                                comp_poison.add(nm_g)
                                comp_env.pop(nm_g, None)
                                ok_all_gens = False
                    else:
                        ok_all_gens = False
                        comp_poison.update(tgt_nms_g)
                        for nm_g in tgt_nms_g:
                            comp_env.pop(nm_g, None)
                    _active_comp_shadows.append(comp_sh)
                    _active_comp_arr_vars.append(comp_arr)
                    try:
                        _eval_target_subexprs(gen.target, comp_env, comp_poison)
                        for if_e in gen.ifs:
                            _expr_type_in_env(if_e, comp_env, comp_poison)
                    finally:
                        _active_comp_arr_vars.pop()
                        _active_comp_shadows.pop()
                _active_comp_shadows.append(comp_sh)
                _active_comp_arr_vars.append(comp_arr)
                try:
                    elt_t = _expr_type_in_env(expr.elt, comp_env, comp_poison)
                finally:
                    _active_comp_arr_vars.pop()
                    _active_comp_shadows.pop()
                if not ok_all_gens:
                    array_elem_expr_ids.discard(id(expr))
                    return None
                comp_ret_t: str | None = None
                if elt_t == T_SCALAR:
                    comp_ret_t = T_SEQ
                elif elt_t == T_ARRAY:
                    comp_ret_t = T_ARRAY_SEQ
                elif elt_t in {T_SEQ, T_SCALAR_TUPLE}:
                    comp_ret_t = T_SEQ_TUPLE
                elif elt_t in {T_ARRAY_SEQ, T_ARRAY_TUPLE}:
                    comp_ret_t = T_ARRAY_SEQ
                if comp_ret_t is None:
                    array_elem_expr_ids.discard(id(expr))
                    return None
                if elt_t in _ARRAY_BEARING_STATIC_TYPES or (elt_t != T_SEQ_TUPLE and id(expr.elt) in array_elem_expr_ids):
                    array_elem_expr_ids.add(id(expr))
                return comp_ret_t
            if isinstance(expr, ast.DictComp):
                comp_env_d = dict(local_env)
                comp_poison_d = set(local_poison)
                dict_sh: Set[str] = set()
                dict_arr: Set[str] = set()
                for gi, gen_d in enumerate(expr.generators):
                    if gi == 0:
                        it_td = _expr_type_in_env(gen_d.iter, local_env, local_poison)
                        is_arr_d = (
                            it_td in _ARRAY_BEARING_STATIC_TYPES
                            or (it_td != T_SEQ_TUPLE and id(gen_d.iter) in array_elem_expr_ids)
                            or (it_td != T_SEQ_TUPLE and bool(_extract_alias_expr_names(gen_d.iter, captured_ret_map=local_cap_map) & array_group_vars))
                        )
                    else:
                        _active_comp_shadows.append(dict_sh)
                        _active_comp_arr_vars.append(dict_arr)
                        try:
                            it_td = _expr_type_in_env(gen_d.iter, comp_env_d, comp_poison_d)
                            is_arr_d = (
                                it_td in _ARRAY_BEARING_STATIC_TYPES
                                or (it_td != T_SEQ_TUPLE and id(gen_d.iter) in array_elem_expr_ids)
                                or (it_td != T_SEQ_TUPLE and bool(_extract_alias_expr_names(gen_d.iter, captured_ret_map=local_cap_map) & (array_group_vars | dict_arr)))
                            )
                        finally:
                            _active_comp_arr_vars.pop()
                            _active_comp_shadows.pop()
                    _active_comp_shadows.append(dict_sh)
                    _active_comp_arr_vars.append(dict_arr)
                    try:
                        binds_d, arr_tgts_d, ok_gd = _bind_comp_gen_targets(gen_d, it_td, is_arr_d, comp_env_d, comp_poison_d)
                    finally:
                        _active_comp_arr_vars.pop()
                        _active_comp_shadows.pop()
                    tgt_nms_d = _target_bound_names(gen_d.target)
                    dict_sh.update(tgt_nms_d)
                    dict_arr = (dict_arr - tgt_nms_d) | (arr_tgts_d if ok_gd else (tgt_nms_d if is_arr_d else set()))
                    if ok_gd:
                        for nm_d in tgt_nms_d:
                            bd_tp = binds_d.get(nm_d)
                            if bd_tp is not None:
                                comp_poison_d.discard(nm_d)
                                comp_env_d[nm_d] = bd_tp
                            else:
                                comp_poison_d.add(nm_d)
                                comp_env_d.pop(nm_d, None)
                    else:
                        comp_poison_d.update(tgt_nms_d)
                        for nm_d in tgt_nms_d:
                            comp_env_d.pop(nm_d, None)
                    _active_comp_shadows.append(dict_sh)
                    _active_comp_arr_vars.append(dict_arr)
                    try:
                        _eval_target_subexprs(gen_d.target, comp_env_d, comp_poison_d)
                        for if_ed in gen_d.ifs:
                            _expr_type_in_env(if_ed, comp_env_d, comp_poison_d)
                    finally:
                        _active_comp_arr_vars.pop()
                        _active_comp_shadows.pop()
                _active_comp_shadows.append(dict_sh)
                _active_comp_arr_vars.append(dict_arr)
                try:
                    _expr_type_in_env(expr.key, comp_env_d, comp_poison_d)
                    _expr_type_in_env(expr.value, comp_env_d, comp_poison_d)
                finally:
                    _active_comp_arr_vars.pop()
                    _active_comp_shadows.pop()
                return None
            if isinstance(expr, ast.Subscript):
                vt = _expr_type_in_env(expr.value, local_env, local_poison)
                st = _expr_type_in_env(expr.slice, local_env, local_poison)
                is_scalar_idx = (
                    st in {T_SCALAR, T_BOTTOM}
                    and not isinstance(expr.slice, (ast.Slice, ast.Tuple))
                )
                sub_ret_t: str | None = None
                if vt == T_ARRAY:
                    sub_ret_t = T_ARRAY
                elif vt == T_NUM_ITER:
                    sub_ret_t = T_ARRAY if is_scalar_idx else T_NUM_ITER
                elif vt == T_ARRAY_SEQ:
                    sub_ret_t = T_ARRAY if is_scalar_idx else T_ARRAY_SEQ
                elif vt == T_SEQ:
                    sub_ret_t = T_SCALAR if is_scalar_idx else T_SEQ
                elif vt == T_SCALAR_TUPLE:
                    sub_ret_t = T_SCALAR if is_scalar_idx else T_SCALAR_TUPLE
                elif vt == T_ARRAY_TUPLE:
                    sub_ret_t = T_ARRAY if is_scalar_idx else T_ARRAY_TUPLE
                elif vt == T_SEQ_TUPLE:
                    sub_ret_t = T_SEQ if is_scalar_idx else T_SEQ_TUPLE
                if sub_ret_t is None:
                    array_elem_expr_ids.discard(id(expr))
                    return None
                if not is_scalar_idx and (vt in _ARRAY_BEARING_STATIC_TYPES or (vt != T_SEQ_TUPLE and id(expr.value) in array_elem_expr_ids)):
                    array_elem_expr_ids.add(id(expr))
                elif is_scalar_idx and vt in {T_ARRAY, T_NUM_ITER, T_ARRAY_SEQ, T_ARRAY_TUPLE}:
                    array_elem_expr_ids.add(id(expr))
                return sub_ret_t
            if isinstance(expr, ast.Attribute):
                res = _resolve_module_attr(expr, top_mod_env)
                if res is not None:
                    mod_p, attr = res
                    if (
                        mod_p in ALLOWED_MODULE_ATTR_MAP
                        and attr in ALLOWED_MODULE_ATTR_MAP[mod_p]
                        and (mod_p, attr) not in ALLOWED_SUBMODULE_PATHS
                        and attr in SAFE_MODULE_SCALAR_CONSTANTS
                    ):
                        return T_SCALAR
                    return None
                vt = _expr_type_in_env(expr.value, local_env, local_poison)
                if vt in _NUMERIC_VALUE_TYPES:
                    if expr.attr in {"T", "real", "imag"}:
                        if vt == T_ARRAY or id(expr.value) in array_elem_expr_ids:
                            array_elem_expr_ids.add(id(expr))
                        return vt
                    if expr.attr in {"ndim", "size", "numerator", "denominator"}:
                        return T_SCALAR
                    if expr.attr == "shape":
                        return T_SCALAR_TUPLE
                return None
            if isinstance(expr, ast.Call):
                _mod_attr_res: Tuple[str, str] | None = None
                _attr_recv_t: str | None = None
                if isinstance(expr.func, ast.Lambda):
                    for _d_l in expr.func.args.defaults:
                        _expr_type_in_env(_d_l, local_env, local_poison)
                    for _kd_l in expr.func.args.kw_defaults:
                        if _kd_l is not None:
                            _expr_type_in_env(_kd_l, local_env, local_poison)
                elif isinstance(expr.func, ast.Attribute):
                    _mod_attr_res = _resolve_module_attr(expr.func, top_mod_env)
                    if _mod_attr_res is None:
                        _attr_recv_t = _expr_type_in_env(expr.func.value, local_env, local_poison)
                elif not isinstance(expr.func, ast.Name):
                    _expr_type_in_env(expr.func, local_env, local_poison)

                _pre_arg_ts = [_expr_type_in_env(_arg, local_env, local_poison) for _arg in expr.args]
                _pre_kw_val_ts: List[str | None] = []
                _pre_kw_ts: Dict[str, str | None] = {}
                for _kw in expr.keywords:
                    _kw_vt = _expr_type_in_env(_kw.value, local_env, local_poison)
                    _pre_kw_val_ts.append(_kw_vt)
                    if _kw.arg is not None:
                        _pre_kw_ts[_kw.arg] = _kw_vt

                if any(isinstance(a, ast.Starred) for a in expr.args) or any(kw.arg is None for kw in expr.keywords):
                    if isinstance(expr.func, ast.Name):
                        _star_arg_ts = [None] * max(1, len(expr.args))
                        _star_kw_ts = {"*": None}
                        _record_nested_call_site(expr.func.id, _star_arg_ts, _star_kw_ts)
                        _record_top_call_site(expr.func.id, _star_arg_ts, _star_kw_ts)
                    elif isinstance(expr.func, ast.Lambda):
                        _lam_all = {p.arg for p in _all_function_params(expr.func.args)}
                        _lam_env = dict(local_env)
                        _lam_poison = set(local_poison) | _lam_all
                        for _pa in _lam_all:
                            _lam_env.pop(_pa, None)
                        _active_comp_shadows.append(_lam_all)
                        _active_lambda_shadows.append(_lam_all)
                        try:
                            _expr_type_in_env(expr.func.body, _lam_env, _lam_poison)
                        finally:
                            _active_lambda_shadows.pop()
                            _active_comp_shadows.pop()
                    return None
                if isinstance(expr.func, ast.Lambda):
                    _lam_pos = list(expr.func.args.posonlyargs) + list(expr.func.args.args)
                    _lam_all = {p.arg for p in _all_function_params(expr.func.args)}
                    _lam_env = dict(local_env)
                    _lam_poison = set(local_poison)
                    for _pa in _all_function_params(expr.func.args):
                        _lam_env.pop(_pa.arg, None)
                        _lam_poison.add(_pa.arg)
                    for _idx_l, _at_l in enumerate(_pre_arg_ts):
                        if _idx_l < len(_lam_pos):
                            if _at_l is not None:
                                _lam_env[_lam_pos[_idx_l].arg] = _at_l
                                _lam_poison.discard(_lam_pos[_idx_l].arg)
                    _active_comp_shadows.append(_lam_all)
                    _active_lambda_shadows.append(_lam_all)
                    try:
                        _expr_type_in_env(expr.func.body, _lam_env, _lam_poison)
                    finally:
                        _active_lambda_shadows.pop()
                        _active_comp_shadows.pop()
                    return None
                def _resolve_library_call_type(
                    call_nd: ast.Call,
                    mod_p: str,
                    attr: str,
                ) -> str | None:
                    _seq_or_num_all = (
                        _NUMERIC_VALUE_TYPES
                        | _NUMERIC_SEQ_TYPES
                        | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}
                    )
                    if mod_p in {"math", "cmath"} and attr in ALLOWED_MODULE_ATTR_MAP[mod_p] and (mod_p, attr) not in ALLOWED_SUBMODULE_PATHS:
                        if call_nd.keywords or not all(t in _NUMERIC_VALUE_TYPES for t in _pre_arg_ts):
                            return None
                        if mod_p == "math" and attr in {"modf", "frexp"}:
                            return T_SCALAR_TUPLE
                        return T_SCALAR
                    if mod_p == "scipy.special" and attr in ALLOWED_SCIPY_SPECIAL_EXPORTS:
                        if call_nd.keywords or not all(t in _NUMERIC_VALUE_TYPES for t in _pre_arg_ts):
                            return None
                        if attr == "roots_legendre":
                            return T_ARRAY_TUPLE
                        return T_ARRAY
                    if mod_p == "numpy.polynomial.legendre" and attr in ALLOWED_NUMPY_LEGENDRE_EXPORTS:
                        allowed_leg_ts = _NUMERIC_VALUE_TYPES if attr == "leggauss" else _seq_or_num_all
                        if call_nd.keywords or not all(t in allowed_leg_ts for t in _pre_arg_ts):
                            return None
                        return T_ARRAY_TUPLE if attr == "leggauss" else T_ARRAY
                    if mod_p == "numpy.linalg" and attr in ALLOWED_NUMPY_LINALG_EXPORTS:
                        has_nonempty_axis = False
                        has_keepdims_true = False
                        for kw, kw_t in zip(call_nd.keywords, _pre_kw_val_ts):
                            if kw.arg == "ord" and (
                                (isinstance(kw.value, ast.Constant) and (kw.value.value is None or (attr == "norm" and kw.value.value in {"fro", "nuc"})))
                                or kw_t in _NUMERIC_VALUE_TYPES
                            ):
                                continue
                            if kw.arg in {"compute_uv", "full_matrices"} and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
                                continue
                            if kw.arg in {"axis", "keepdims", "rcond"} and (
                                (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                                or kw_t in (_NUMERIC_VALUE_TYPES | {T_SEQ, T_SCALAR_TUPLE})
                            ):
                                if kw.arg == "axis" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                                    has_nonempty_axis = True
                                if kw.arg == "keepdims" and not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                                    has_keepdims_true = True
                                continue
                            return None
                        if attr == "norm":
                            if len(call_nd.args) >= 3 and not (isinstance(call_nd.args[2], ast.Constant) and call_nd.args[2].value is None):
                                has_nonempty_axis = True
                            if len(call_nd.args) >= 4 and not (isinstance(call_nd.args[3], ast.Constant) and call_nd.args[3].value is False):
                                has_keepdims_true = True
                        if not all(
                            (attr == "norm" and i_a >= 1 and isinstance(a, ast.Constant) and (a.value is None or (i_a == 1 and a.value in {"fro", "nuc"})))
                            or a_t in _seq_or_num_all
                            for i_a, (a, a_t) in enumerate(zip(call_nd.args, _pre_arg_ts))
                        ):
                            return None
                        if attr == "norm" and not has_nonempty_axis and not has_keepdims_true:
                            return T_SCALAR
                        if attr in {"norm", "cond", "det", "matrix_rank"}:
                            array_elem_expr_ids.add(id(call_nd))
                            return T_ARRAY
                        if attr in {"eig", "eigh", "qr", "slogdet"}:
                            return T_ARRAY_TUPLE
                        if attr == "svd":
                            comp_uv = True
                            for kw in call_nd.keywords:
                                if kw.arg == "compute_uv" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                                    comp_uv = False
                            return T_ARRAY if not comp_uv else T_ARRAY_TUPLE
                        return T_ARRAY
                    if mod_p == "numpy" and attr in ALLOWED_NUMPY_EXPORTS:
                        if attr == "einsum":
                            if len(call_nd.args) < 2:
                                return None
                            sub_e = call_nd.args[0]
                            if not (
                                isinstance(sub_e, ast.Constant)
                                and isinstance(sub_e.value, str)
                                and len(sub_e.value) <= 64
                                and _EINSUM_SUBSCRIPTS_RE.match(sub_e.value)
                            ):
                                return None
                            for kw, kw_t in zip(call_nd.keywords, _pre_kw_val_ts):
                                if kw.arg == "dtype" and _is_valid_dtype_expr(kw.value):
                                    continue
                                if kw.arg == "optimize" and (
                                    kw_t in _NUMERIC_VALUE_TYPES
                                    or (isinstance(kw.value, ast.Constant) and kw.value.value in {"greedy", "optimal"})
                                ):
                                    continue
                                return None
                            if not all(a_t in _seq_or_num_all for a_t in _pre_arg_ts[1:]):
                                return None
                            return T_ARRAY
                        has_linspace_retstep = False
                        for kw, kw_t in zip(call_nd.keywords, _pre_kw_val_ts):
                            if kw.arg == "dtype" and _is_valid_dtype_expr(kw.value):
                                continue
                            if kw.arg in {"axis", "ddof", "keepdims", "copy", "ndmin", "subok", "k", "deg", "closed", "endpoint", "retstep", "check_finite", "overwrite_a", "overwrite_b"} and (
                                (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                                or kw_t in (_NUMERIC_VALUE_TYPES | {T_SEQ, T_SCALAR_TUPLE})
                            ):
                                if kw.arg == "retstep" and not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                                    has_linspace_retstep = True
                                continue
                            if attr in {"allclose", "isclose"} and kw.arg in {"atol", "rtol", "equal_nan"} and kw_t in _NUMERIC_VALUE_TYPES:
                                continue
                            if attr in {"allclose", "isclose"} and kw.arg in {"a", "b"} and kw_t in _seq_or_num_all:
                                continue
                            return None
                        if attr == "linspace" and len(call_nd.args) >= 5 and not (
                            isinstance(call_nd.args[4], ast.Constant) and call_nd.args[4].value is False
                        ):
                            has_linspace_retstep = True
                        if attr in NP_SCALAR_CAST_ATTRS:
                            if not call_nd.keywords and len(call_nd.args) == 1:
                                a0_t = _pre_arg_ts[0]
                                if a0_t in {T_SCALAR, T_BOTTOM}:
                                    return a0_t
                                if a0_t == T_ARRAY:
                                    array_elem_expr_ids.add(id(call_nd))
                                    return T_ARRAY
                            return None
                        if attr in {"array", "asarray", "atleast_1d", "atleast_2d"}:
                            if call_nd.args and _pre_arg_ts[0] in _seq_or_num_all:
                                return T_ARRAY
                            return None
                        for i_a, (a, a_t) in enumerate(zip(call_nd.args, _pre_arg_ts)):
                            if attr == "linspace" and i_a == 5:
                                if not ((isinstance(a, ast.Constant) and a.value is None) or _is_valid_dtype_expr(a)):
                                    return None
                            elif a_t not in _seq_or_num_all:
                                return None
                        if attr == "diag_indices_from":
                            return T_ARRAY_TUPLE
                        if attr == "linspace" and has_linspace_retstep:
                            array_elem_expr_ids.add(id(call_nd))
                            return T_ARRAY_SEQ
                        if attr == "allclose":
                            return T_SCALAR
                        return T_ARRAY
                    if mod_p in {"mpmath", "mpmath.mp", "mpmath.iv"} and attr in ALLOWED_MODULE_ATTR_MAP[mod_p] and (mod_p, attr) not in ALLOWED_SUBMODULE_PATHS:
                        if attr in (MUTATING_MODULE_CALLS | {"workdps", "extradps", "mp", "iv", "dps"}):
                            return None
                        if attr in MP_SCALAR_CAST_ATTRS:
                            if not call_nd.keywords and 1 <= len(call_nd.args) <= (2 if attr == "mpc" else 1):
                                if all(
                                    (a_t in _NUMERIC_VALUE_TYPES)
                                    or (isinstance(a, ast.Constant) and isinstance(a.value, str) and _is_valid_mp_decimal_literal_str(a.value))
                                    for a, a_t in zip(call_nd.args, _pre_arg_ts)
                                ):
                                    return T_SCALAR
                            return None
                        if attr in {"matrix", "zeros", "eye", "lu_solve"}:
                            if not call_nd.keywords and all(a_t in _seq_or_num_all for a_t in _pre_arg_ts):
                                return T_ARRAY
                            return None
                        if attr in {"eigsy", "eighe", "eigh", "eig", "qr", "svd"}:
                            if not call_nd.keywords and all(a_t in _NUMERIC_VALUE_TYPES for a_t in _pre_arg_ts):
                                return T_ARRAY_TUPLE
                            return None
                        if attr in {"fsum", "fprod", "fdot"}:
                            if not call_nd.keywords and all(
                                a_t in (_NUMERIC_VALUE_TYPES | {T_SEQ, T_NUM_ITER, T_SCALAR_TUPLE, T_EMPTY_SEQ})
                                for a_t in _pre_arg_ts
                            ):
                                return T_SCALAR
                            return None
                        if not call_nd.keywords and all(a_t in _NUMERIC_VALUE_TYPES for a_t in _pre_arg_ts):
                            return T_SCALAR
                        return None
                    return None

                def _ho_cb_name_compatible(cb_nm: str, cb_arg_ts: Sequence[str | None], is_key_cb: bool = False) -> bool:
                    if cb_nm in cur_non_callable_shadows or any(cb_nm in sh for sh in _active_comp_shadows):
                        return False
                    _valid_key_ret = _NUMERIC_VALUE_TYPES | _NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}
                    if cb_nm in nested_fn_ret_map:
                        if cb_nm in ambiguous_nested_defs or cb_nm in closure_mutated_vars:
                            return False
                        if not _arity_accepts(nested_fn_arities.get(cb_nm), len(cb_arg_ts)):
                            return False
                        n_req_c = nested_fn_req_params.get(cb_nm, {})
                        n_pos_c = nested_fn_param_lists.get(cb_nm, [])
                        for idx_c, el_c in enumerate(cb_arg_ts):
                            if idx_c < len(n_pos_c) and n_pos_c[idx_c] in n_req_c:
                                if not _arg_matches_req(el_c, n_req_c[n_pos_c[idx_c]], allow_bot=False):
                                    return False
                        ret_n_cb = nested_fn_ret_map.get(cb_nm)
                        if not _allow_bot_flag and ret_n_cb is None:
                            return False
                        if is_key_cb and ret_n_cb is not None and ret_n_cb not in (_valid_key_ret | {T_BOTTOM}):
                            return False
                        return True
                    if fn_return_map is not None and cb_nm in fn_return_map and cb_nm not in nested_def_counts:
                        eff_arity_all_cb = fn_arity_map if fn_arity_map is not None else func_param_arities
                        if not _arity_accepts(eff_arity_all_cb.get(cb_nm), len(cb_arg_ts)):
                            return False
                        eff_req_all_cb = fn_req_map if fn_req_map is not None else required_numeric_params
                        eff_pos_all_cb = fn_pos_map if fn_pos_map is not None else func_param_list
                        f_req_m = eff_req_all_cb.get(cb_nm, {})
                        f_pos_l = eff_pos_all_cb.get(cb_nm, [])
                        for idx_f, el_f in enumerate(cb_arg_ts):
                            if idx_f < len(f_pos_l) and f_pos_l[idx_f] in f_req_m:
                                if not _arg_matches_req(el_f, f_req_m[f_pos_l[idx_f]], allow_bot=False):
                                    return False
                        ret_f_cb = fn_return_map.get(cb_nm)
                        if not _allow_bot_flag and ret_f_cb is None:
                            return False
                        if is_key_cb and ret_f_cb is not None and ret_f_cb not in (_valid_key_ret | {T_BOTTOM}):
                            return False
                        return True
                    if any(el_t == T_SEQ for el_t in cb_arg_ts):
                        if cb_nm in (BUILTIN_NUMERIC_CASTS - {"bool"}) or cb_nm in {"abs", "round", "pow"}:
                            return False
                        if cb_nm in from_origin and from_origin[cb_nm][0] in {"math", "cmath", "mpmath", "mpmath.mp", "mpmath.iv"}:
                            return False
                    return True

                if isinstance(expr.func, ast.Name):
                    fn_id = expr.func.id
                    if fn_id == "len" and len(expr.args) == 1 and not expr.keywords:
                        return T_SCALAR
                    if fn_id == "slice":
                        return T_SLICE
                    if fn_id in {"abs", "round", "pow"} and not expr.keywords and expr.args:
                        arg_ts = _pre_arg_ts
                        if all(t in (_NUMERIC_VALUE_TYPES | {T_BOTTOM}) for t in arg_ts):
                            if T_BOTTOM in arg_ts:
                                return T_BOTTOM
                            if T_ARRAY in arg_ts:
                                array_elem_expr_ids.add(id(expr))
                                return T_ARRAY
                            return T_SCALAR
                        return None
                    if fn_id == "divmod" and len(expr.args) == 2 and not expr.keywords:
                        arg_ts = _pre_arg_ts
                        if all(t == T_SCALAR for t in arg_ts):
                            return T_SCALAR_TUPLE
                        return None
                    if fn_id == "range" and 1 <= len(expr.args) <= 3 and not expr.keywords:
                        if all(t == T_SCALAR for t in _pre_arg_ts):
                            return T_SEQ
                        return None
                    if fn_id == "sum" and 1 <= len(expr.args) <= 2 and not expr.keywords:
                        s_t = _pre_arg_ts[0]
                        start_t = _pre_arg_ts[1] if len(expr.args) == 2 else T_SCALAR
                        sum_ret_t: str | None = None
                        if s_t == T_EMPTY_SEQ:
                            if start_t in (_NUMERIC_VALUE_TYPES | {T_SEQ, T_ARRAY_SEQ, T_SEQ_TUPLE, T_EMPTY_SEQ}):
                                sum_ret_t = start_t
                        elif s_t in {T_SEQ, T_SCALAR_TUPLE} and start_t in _NUMERIC_VALUE_TYPES:
                            sum_ret_t = T_ARRAY if start_t == T_ARRAY else T_SCALAR
                        elif s_t in {T_ARRAY, T_NUM_ITER, T_ARRAY_SEQ, T_ARRAY_TUPLE} and start_t in _NUMERIC_VALUE_TYPES:
                            sum_ret_t = T_ARRAY
                        elif s_t == T_SEQ_TUPLE and start_t == T_EMPTY_SEQ:
                            sum_ret_t = T_SEQ
                        if sum_ret_t is None:
                            array_elem_expr_ids.discard(id(expr))
                            return None
                        if (
                            s_t in _ARRAY_BEARING_STATIC_TYPES
                            or (s_t != T_SEQ_TUPLE and id(expr.args[0]) in array_elem_expr_ids)
                            or (
                                len(expr.args) == 2
                                and (start_t in _ARRAY_BEARING_STATIC_TYPES or (start_t != T_SEQ_TUPLE and id(expr.args[1]) in array_elem_expr_ids))
                            )
                        ):
                            array_elem_expr_ids.add(id(expr))
                        return sum_ret_t
                    if fn_id in {"min", "max"} and expr.args:
                        seen_mm_kw: Set[str] = set()
                        mm_key_e: ast.AST | None = None
                        mm_def_e: ast.AST | None = None
                        mm_def_idx: int | None = None
                        ok_mm_kws = True
                        for kw_i, kw in enumerate(expr.keywords):
                            if kw.arg not in {"key", "default"} or kw.arg in seen_mm_kw:
                                ok_mm_kws = False
                                break
                            seen_mm_kw.add(kw.arg)
                            if kw.arg == "key":
                                mm_key_e = kw.value
                            else:
                                mm_def_e = kw.value
                                mm_def_idx = kw_i
                        if not ok_mm_kws:
                            return None
                        if mm_key_e is not None and not (isinstance(mm_key_e, ast.Constant) and mm_key_e.value is None):
                            if isinstance(mm_key_e, ast.Lambda):
                                mm_lam_bt, _ = _eval_ho_cb_lambda_body(
                                    mm_key_e,
                                    expr.args,
                                    local_env,
                                    local_poison,
                                    multi_scalar=(len(expr.args) >= 2),
                                    seq_ts=_pre_arg_ts,
                                )
                                if mm_lam_bt not in (_NUMERIC_VALUE_TYPES | _NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}):
                                    return None
                            elif isinstance(mm_key_e, ast.Name) and _is_pure_ho_callback_in_scope(mm_key_e) and expr.args:
                                if len(expr.args) >= 2:
                                    _mm_elem_t = (
                                        T_ARRAY
                                        if (
                                            any(t in _ARRAY_BEARING_STATIC_TYPES for t in _pre_arg_ts)
                                            or any(id(a_mm) in array_elem_expr_ids for a_mm in expr.args)
                                        )
                                        else T_SCALAR
                                    )
                                else:
                                    _mm_elem_t = (
                                        T_ARRAY
                                        if (
                                            _pre_arg_ts[0] in _ARRAY_BEARING_STATIC_TYPES
                                            or (_pre_arg_ts[0] != T_SEQ_TUPLE and id(expr.args[0]) in array_elem_expr_ids)
                                        )
                                        else (T_SEQ if _pre_arg_ts[0] == T_SEQ_TUPLE else T_SCALAR)
                                    )
                                _record_nested_call_site(mm_key_e.id, [_mm_elem_t], {})
                                _record_top_call_site(mm_key_e.id, [_mm_elem_t], {})
                                if not _ho_cb_name_compatible(mm_key_e.id, [_mm_elem_t], is_key_cb=True):
                                    return None
                            if not _is_pure_ho_callback_in_scope(mm_key_e):
                                return None
                        mm_def_t: str | None = None
                        if mm_def_e is not None:
                            if len(expr.args) != 1:
                                return None
                            assert mm_def_idx is not None
                            mm_def_t = _pre_kw_val_ts[mm_def_idx]
                            if mm_def_t not in _NUMERIC_VALUE_TYPES:
                                return None
                        if len(expr.args) == 1:
                            s_t = _pre_arg_ts[0]
                            valid_mm_seq = _NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE} | ({T_EMPTY_SEQ} if mm_def_e is not None else set())
                            if s_t not in valid_mm_seq:
                                return None
                            if s_t == T_EMPTY_SEQ:
                                return mm_def_t
                            if s_t == T_SEQ_TUPLE:
                                return _merge_static_types(T_SEQ, mm_def_t) if mm_def_e is not None else T_SEQ
                            if (
                                s_t in {T_ARRAY, T_NUM_ITER, T_ARRAY_SEQ, T_ARRAY_TUPLE}
                                or mm_def_t == T_ARRAY
                                or id(expr.args[0]) in array_elem_expr_ids
                            ):
                                array_elem_expr_ids.add(id(expr))
                                return T_ARRAY
                            return T_SCALAR
                        arg_ts = _pre_arg_ts
                        if all(t in (_NUMERIC_VALUE_TYPES | {T_BOTTOM}) for t in arg_ts):
                            if T_BOTTOM in arg_ts:
                                return T_BOTTOM
                            if T_ARRAY in arg_ts or any(id(a) in array_elem_expr_ids for a in expr.args):
                                array_elem_expr_ids.add(id(expr))
                                return T_ARRAY
                            return T_SCALAR
                        return None
                    if fn_id in BUILTIN_NUMERIC_CASTS:
                        if expr.keywords:
                            return None
                        if len(expr.args) == 0:
                            return T_SCALAR
                        if len(expr.args) <= (2 if fn_id == "complex" else 1):
                            arg_ts = _pre_arg_ts
                            if all(t in (_NUMERIC_VALUE_TYPES | {T_BOTTOM}) for t in arg_ts):
                                return T_BOTTOM if T_BOTTOM in arg_ts else T_SCALAR
                        return None
                    if fn_id in {"list", "tuple", "reversed", "iter"} and len(expr.args) == 1 and not expr.keywords:
                        s_t = _pre_arg_ts[0]
                        if s_t not in (_NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}):
                            return None
                        if s_t == T_SEQ_TUPLE:
                            return T_SEQ_TUPLE
                        if s_t in _ARRAY_BEARING_STATIC_TYPES or id(expr.args[0]) in array_elem_expr_ids:
                            array_elem_expr_ids.add(id(expr))
                            return T_ARRAY_TUPLE if (fn_id == "tuple" and s_t == T_ARRAY_TUPLE) else T_ARRAY_SEQ
                        if s_t == T_EMPTY_SEQ:
                            return T_EMPTY_SEQ
                        return T_SCALAR_TUPLE if (fn_id == "tuple" and s_t == T_SCALAR_TUPLE) else T_SEQ
                    if fn_id == "next" and 1 <= len(expr.args) <= 2 and not expr.keywords:
                        it_e = expr.args[0]
                        it_t = _pre_arg_ts[0]
                        if it_t is None or it_t not in (_NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ, T_ZIP, T_ENUM}):
                            array_elem_expr_ids.discard(id(expr))
                            return None
                        it_arr = (
                            it_t in _ARRAY_BEARING_STATIC_TYPES
                            or (it_t in {T_SEQ, T_SCALAR_TUPLE} and id(it_e) in array_elem_expr_ids)
                        )
                        if it_t == T_EMPTY_SEQ:
                            if len(expr.args) == 2:
                                def_t_n = _pre_arg_ts[1]
                                if def_t_n is None:
                                    array_elem_expr_ids.discard(id(expr))
                                    return None
                                if def_t_n in _ARRAY_BEARING_STATIC_TYPES or (def_t_n != T_SEQ_TUPLE and id(expr.args[1]) in array_elem_expr_ids):
                                    array_elem_expr_ids.add(id(expr))
                                return def_t_n
                            array_elem_expr_ids.discard(id(expr))
                            return None
                        next_elem_t: str | None = None
                        next_is_arr = it_arr
                        if it_t == T_SEQ_TUPLE:
                            next_elem_t = T_SEQ
                        elif it_t in {T_ARRAY, T_NUM_ITER, T_ARRAY_SEQ, T_ARRAY_TUPLE} or it_arr:
                            next_elem_t = T_ARRAY
                        elif it_t in {T_SEQ, T_SCALAR_TUPLE}:
                            next_elem_t = T_SCALAR
                        elif it_t == T_ENUM and isinstance(it_e, ast.Call) and it_e.args:
                            base_en = it_e.args[0]
                            bt_en = expr_cache.get(id(base_en))
                            if bt_en == T_SEQ_TUPLE:
                                next_elem_t = T_SEQ_TUPLE
                            elif bt_en in _ARRAY_BEARING_STATIC_TYPES or id(base_en) in array_elem_expr_ids:
                                next_is_arr = True
                                next_elem_t = T_ARRAY_TUPLE
                            elif bt_en is not None:
                                next_elem_t = T_SCALAR_TUPLE
                        elif it_t == T_ZIP and isinstance(it_e, ast.Call) and it_e.args:
                            z_ts = [expr_cache.get(id(za)) for za in it_e.args]
                            if all(zt is not None for zt in z_ts):
                                z_arr = any(
                                    zt in _ARRAY_BEARING_STATIC_TYPES
                                    or (zt != T_SEQ_TUPLE and id(za) in array_elem_expr_ids)
                                    for za, zt in zip(it_e.args, z_ts)
                                )
                                if z_arr:
                                    next_is_arr = True
                                    next_elem_t = T_ARRAY_TUPLE
                                elif any(zt == T_SEQ_TUPLE for zt in z_ts):
                                    next_elem_t = T_SEQ_TUPLE
                                else:
                                    next_elem_t = T_SCALAR_TUPLE
                        if next_elem_t is None:
                            array_elem_expr_ids.discard(id(expr))
                            return None
                        if len(expr.args) == 2:
                            def_t_n = _pre_arg_ts[1]
                            if def_t_n is None:
                                array_elem_expr_ids.discard(id(expr))
                                return None
                            merged_next_t = _merge_static_types(next_elem_t, def_t_n)
                            if merged_next_t is None:
                                array_elem_expr_ids.discard(id(expr))
                                return None
                            if (
                                next_is_arr
                                or merged_next_t in _ARRAY_BEARING_STATIC_TYPES
                                or def_t_n == T_ARRAY
                                or (def_t_n != T_SEQ_TUPLE and id(expr.args[1]) in array_elem_expr_ids)
                            ):
                                array_elem_expr_ids.add(id(expr))
                            return merged_next_t
                        if next_is_arr:
                            array_elem_expr_ids.add(id(expr))
                        return next_elem_t
                    if fn_id == "sorted" and len(expr.args) == 1:
                        seen_srt_kw: Set[str] = set()
                        srt_key_e: ast.AST | None = None
                        ok_srt = True
                        for kw, kw_t in zip(expr.keywords, _pre_kw_val_ts):
                            if kw.arg not in {"key", "reverse"} or kw.arg in seen_srt_kw:
                                ok_srt = False
                                break
                            seen_srt_kw.add(kw.arg)
                            if kw.arg == "reverse":
                                if kw_t != T_SCALAR:
                                    ok_srt = False
                                    break
                            else:
                                srt_key_e = kw.value
                        if not ok_srt:
                            return None
                        if srt_key_e is not None and not (isinstance(srt_key_e, ast.Constant) and srt_key_e.value is None):
                            if isinstance(srt_key_e, ast.Lambda):
                                srt_lam_bt, _ = _eval_ho_cb_lambda_body(srt_key_e, [expr.args[0]], local_env, local_poison, seq_ts=[_pre_arg_ts[0]])
                                if srt_lam_bt not in (_NUMERIC_VALUE_TYPES | _NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}):
                                    return None
                            elif isinstance(srt_key_e, ast.Name) and _is_pure_ho_callback_in_scope(srt_key_e):
                                _s_elem_t = (
                                    T_ARRAY
                                    if (
                                        _pre_arg_ts[0] in _ARRAY_BEARING_STATIC_TYPES
                                        or (_pre_arg_ts[0] != T_SEQ_TUPLE and id(expr.args[0]) in array_elem_expr_ids)
                                    )
                                    else (T_SEQ if _pre_arg_ts[0] == T_SEQ_TUPLE else T_SCALAR)
                                )
                                _record_nested_call_site(srt_key_e.id, [_s_elem_t], {})
                                _record_top_call_site(srt_key_e.id, [_s_elem_t], {})
                                if not _ho_cb_name_compatible(srt_key_e.id, [_s_elem_t], is_key_cb=True):
                                    return None
                            if not _is_pure_ho_callback_in_scope(srt_key_e):
                                return None
                        s_t = _pre_arg_ts[0]
                        if s_t not in (_NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}):
                            return None
                        if s_t == T_SEQ_TUPLE:
                            return T_SEQ_TUPLE
                        if s_t in _ARRAY_BEARING_STATIC_TYPES or id(expr.args[0]) in array_elem_expr_ids:
                            array_elem_expr_ids.add(id(expr))
                            return T_ARRAY_SEQ
                        if s_t == T_EMPTY_SEQ:
                            return T_EMPTY_SEQ
                        return T_SEQ
                    if fn_id == "map" and len(expr.args) >= 2 and not expr.keywords:
                        if _is_pure_ho_callback_in_scope(expr.args[0], allow_seq_cast=False):
                            cb_ret_t = _ho_callback_return_type(
                                expr.args[0], expr.args[1:], local_env, local_poison, seq_ts=_pre_arg_ts[1:]
                            )
                            if cb_ret_t == T_ARRAY:
                                array_elem_expr_ids.add(id(expr))
                                return T_ARRAY_SEQ
                            if cb_ret_t == T_SEQ:
                                return T_SEQ_TUPLE
                            if cb_ret_t == T_SCALAR:
                                return T_SEQ
                        array_elem_expr_ids.discard(id(expr))
                        return None
                    if fn_id == "filter" and len(expr.args) == 2 and not expr.keywords:
                        cb_f, seq_f = expr.args
                        ok_f_cb = (isinstance(cb_f, ast.Constant) and cb_f.value is None) or _is_pure_ho_callback_in_scope(cb_f)
                        if isinstance(cb_f, ast.Lambda):
                            f_lam_bt, _ = _eval_ho_cb_lambda_body(cb_f, [seq_f], local_env, local_poison, seq_ts=[_pre_arg_ts[1]])
                            if f_lam_bt is None:
                                ok_f_cb = False
                        elif isinstance(cb_f, ast.Name) and _is_pure_ho_callback_in_scope(cb_f):
                            _f_elem_t = (
                                T_ARRAY
                                if (
                                    _pre_arg_ts[1] in _ARRAY_BEARING_STATIC_TYPES
                                    or (_pre_arg_ts[1] != T_SEQ_TUPLE and id(seq_f) in array_elem_expr_ids)
                                )
                                else (T_SEQ if _pre_arg_ts[1] == T_SEQ_TUPLE else T_SCALAR)
                            )
                            _record_nested_call_site(cb_f.id, [_f_elem_t], {})
                            _record_top_call_site(cb_f.id, [_f_elem_t], {})
                            if not _ho_cb_name_compatible(cb_f.id, [_f_elem_t]):
                                ok_f_cb = False
                        s_f_t = _pre_arg_ts[1]
                        if not ok_f_cb or s_f_t not in (_NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}):
                            array_elem_expr_ids.discard(id(expr))
                            return None
                        if s_f_t == T_SEQ_TUPLE:
                            return T_SEQ_TUPLE
                        if s_f_t in _ARRAY_BEARING_STATIC_TYPES or id(seq_f) in array_elem_expr_ids:
                            array_elem_expr_ids.add(id(expr))
                            return T_ARRAY_SEQ
                        if s_f_t == T_EMPTY_SEQ:
                            return T_EMPTY_SEQ
                        return T_SEQ
                    if fn_id == "zip" and expr.args:
                        for kw, kw_t in zip(expr.keywords, _pre_kw_val_ts):
                            if kw.arg != "strict" or kw_t != T_SCALAR:
                                array_elem_expr_ids.discard(id(expr))
                                return None
                        zip_ts = _pre_arg_ts
                        if all(zt in (_NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}) for zt in zip_ts):
                            if any(zt in _ARRAY_BEARING_STATIC_TYPES or (zt != T_SEQ_TUPLE and id(a) in array_elem_expr_ids) for a, zt in zip(expr.args, zip_ts)):
                                array_elem_expr_ids.add(id(expr))
                            return T_ZIP
                        array_elem_expr_ids.discard(id(expr))
                        return None
                    if fn_id == "enumerate" and 1 <= len(expr.args) <= 2:
                        if any(kw.arg != "start" for kw in expr.keywords) or len(expr.keywords) > 1 or (len(expr.args) == 2 and expr.keywords):
                            array_elem_expr_ids.discard(id(expr))
                            return None
                        if len(expr.keywords) == 1 and _pre_kw_val_ts[0] != T_SCALAR:
                            array_elem_expr_ids.discard(id(expr))
                            return None
                        s_t = _pre_arg_ts[0]
                        if s_t in (_NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}) and (
                            len(expr.args) == 1 or _pre_arg_ts[1] == T_SCALAR
                        ):
                            if s_t in _ARRAY_BEARING_STATIC_TYPES or (s_t != T_SEQ_TUPLE and id(expr.args[0]) in array_elem_expr_ids):
                                array_elem_expr_ids.add(id(expr))
                            return T_ENUM
                        array_elem_expr_ids.discard(id(expr))
                        return None
                    # `from`-imported functions
                    if fn_id in from_origin:
                        mod_n, sym_n = from_origin[fn_id]
                        return _resolve_library_call_type(expr, mod_n, sym_n)
                    # Record call-site argument types for local nested, sibling, ancestor, or self-recursive helpers
                    def _elevate_call_arg_t(arg_nd: ast.AST, arg_t: str | None) -> str | None:
                        if arg_t is None and (
                            (_allow_bot_flag and _has_uninit_local_ref(arg_nd, local_env, local_poison))
                            or _has_unsettled_param_ref(arg_nd, local_env, local_poison)
                        ):
                            return T_BOTTOM
                        if not (isinstance(arg_nd, ast.Name) and arg_t == T_SCALAR) and id(arg_nd) in array_elem_expr_ids:
                            if arg_t == T_SCALAR:
                                return T_ARRAY
                            if arg_t in {T_SEQ, T_SCALAR_TUPLE}:
                                return T_ARRAY_SEQ
                        return arg_t

                    _eff_arg_ts = [_elevate_call_arg_t(_a_nd, _at) for _a_nd, _at in zip(expr.args, _pre_arg_ts)]
                    _eff_kw_ts: Dict[str, str | None] = {}
                    for _kw_c, _kw_vt in zip(expr.keywords, _pre_kw_val_ts):
                        if _kw_c.arg is not None:
                            _eff_kw_ts[_kw_c.arg] = _elevate_call_arg_t(_kw_c.value, _kw_vt)
                    _record_nested_call_site(fn_id, _eff_arg_ts, _eff_kw_ts)
                    _record_top_call_site(fn_id, _eff_arg_ts, _eff_kw_ts)
                    # User-defined pure numeric helper (nested or top-level)
                    if (
                        fn_id in nested_fn_ret_map
                        and nested_fn_ret_map[fn_id] is not None
                        and fn_id not in ambiguous_nested_defs
                        and fn_id not in closure_mutated_vars
                    ):
                        n_req = nested_fn_req_params.get(fn_id, {})
                        n_pos_l = nested_fn_param_lists.get(fn_id, [])
                        arg_ts = _pre_arg_ts
                        kw_ts = _pre_kw_ts
                        ok_args = True
                        for idx_a, at in enumerate(arg_ts):
                            req_t = n_req.get(n_pos_l[idx_a]) if idx_a < len(n_pos_l) else None
                            if not _arg_matches_req(at, req_t, allow_bot=True):
                                ok_args = False
                                break
                        ok_kws = True
                        if ok_args:
                            for kw_nm, at in kw_ts.items():
                                req_t = n_req.get(kw_nm)
                                if not _arg_matches_req(at, req_t, allow_bot=True):
                                    ok_kws = False
                                    break
                        if ok_args and ok_kws:
                            all_pass_ts = arg_ts + list(kw_ts.values())
                            callee_rt = nested_fn_ret_map[fn_id]
                            if T_BOTTOM in all_pass_ts or T_CORO_BOTTOM in all_pass_ts:
                                return T_CORO_BOTTOM if (isinstance(callee_rt, str) and callee_rt.startswith(T_CORO_PREFIX)) else T_BOTTOM
                            if (
                                isinstance(callee_rt, str)
                                and callee_rt in {T_BOTTOM, T_CORO_BOTTOM}
                                and any(at is None for at in all_pass_ts)
                            ):
                                return None
                            return callee_rt
                        return None
                    eff_req_all = fn_req_map if fn_req_map is not None else required_numeric_params
                    eff_pos_all = fn_pos_map if fn_pos_map is not None else func_param_list
                    if (
                        fn_return_map is not None
                        and fn_id in fn_return_map
                        and fn_id not in cur_non_callable_shadows
                        and fn_id not in nested_fn_ret_map
                        and fn_id not in nested_def_counts
                    ):
                        has_bot_arg = False
                        if fn_id in eff_req_all and eff_req_all[fn_id]:
                            req_m = eff_req_all[fn_id]
                            pos_l = eff_pos_all.get(fn_id, [])
                            for idx_a, at in enumerate(_pre_arg_ts):
                                if idx_a < len(pos_l) and pos_l[idx_a] in req_m:
                                    if at == T_BOTTOM:
                                        has_bot_arg = True
                                        continue
                                    req_t = req_m[pos_l[idx_a]]
                                    if not _arg_matches_req(at, req_t, allow_bot=False):
                                        return None
                            for kw, at in zip(expr.keywords, _pre_kw_val_ts):
                                if kw.arg and kw.arg in req_m:
                                    if at == T_BOTTOM:
                                        has_bot_arg = True
                                        continue
                                    req_t = req_m[kw.arg]
                                    if not _arg_matches_req(at, req_t, allow_bot=False):
                                        return None
                        callee_top_rt = fn_return_map[fn_id]
                        if has_bot_arg:
                            return T_CORO_BOTTOM if (isinstance(callee_top_rt, str) and callee_top_rt.startswith(T_CORO_PREFIX)) else T_BOTTOM
                        if (
                            isinstance(callee_top_rt, str)
                            and callee_top_rt in {T_BOTTOM, T_CORO_BOTTOM}
                            and any(at is None for at in list(_pre_arg_ts) + list(_pre_kw_val_ts))
                        ):
                            return None
                        return callee_top_rt
                    return None
                if isinstance(expr.func, ast.Attribute):
                    if _mod_attr_res is not None:
                        mod_p, attr = _mod_attr_res
                        return _resolve_library_call_type(expr, mod_p, attr)
                    # Method calls on statically typed receiver
                    rt = _attr_recv_t
                    if rt in _NUMERIC_VALUE_TYPES:
                        if expr.func.attr == "astype":
                            d_arg = expr.args[0] if len(expr.args) == 1 else None
                            ok_ast = len(expr.args) <= 1
                            for kw, kw_t in zip(expr.keywords, _pre_kw_val_ts):
                                if kw.arg == "dtype":
                                    if d_arg is not None:
                                        ok_ast = False
                                    d_arg = kw.value
                                elif kw.arg == "copy":
                                    if kw_t not in _NUMERIC_VALUE_TYPES:
                                        ok_ast = False
                                else:
                                    ok_ast = False
                            if ok_ast and d_arg is not None and _is_valid_dtype_expr(d_arg):
                                if rt == T_ARRAY or id(expr.func.value) in array_elem_expr_ids:
                                    array_elem_expr_ids.add(id(expr))
                                    return T_ARRAY
                                return rt
                            return None
                        if expr.func.attr in {"conj", "conjugate", "copy"}:
                            if not _pre_arg_ts and not expr.keywords:
                                if rt == T_ARRAY or id(expr.func.value) in array_elem_expr_ids:
                                    array_elem_expr_ids.add(id(expr))
                                    return T_ARRAY
                                return rt
                            return None
                        if expr.func.attr == "transpose":
                            if expr.keywords:
                                return None
                            if rt == T_SCALAR:
                                if not _pre_arg_ts or (len(expr.args) == 1 and isinstance(expr.args[0], ast.Tuple) and not expr.args[0].elts):
                                    if id(expr.func.value) in array_elem_expr_ids:
                                        array_elem_expr_ids.add(id(expr))
                                        return T_ARRAY
                                    return T_SCALAR
                                return None
                            if rt == T_ARRAY and all(
                                t in (_NUMERIC_VALUE_TYPES | {T_SCALAR_TUPLE, T_SEQ, T_EMPTY_SEQ, T_BOTTOM})
                                for t in _pre_arg_ts
                            ):
                                array_elem_expr_ids.add(id(expr))
                                return T_ARRAY
                            return None
                        if expr.func.attr in {"flatten", "ravel"}:
                            if not _pre_arg_ts and not expr.keywords:
                                array_elem_expr_ids.add(id(expr))
                                return T_ARRAY
                            return None
                        if expr.func.attr == "reshape":
                            if not expr.keywords and _pre_arg_ts and all(
                                t in (_NUMERIC_VALUE_TYPES | {T_SCALAR_TUPLE, T_SEQ, T_EMPTY_SEQ, T_BOTTOM})
                                for t in _pre_arg_ts
                            ):
                                array_elem_expr_ids.add(id(expr))
                                return T_ARRAY
                            return None
                        if expr.func.attr == "clip":
                            if len(expr.args) <= 2 and (expr.args or expr.keywords):
                                seen_clip_k: Set[str] = set()
                                ok_clip = True
                                for kw_c in expr.keywords:
                                    if kw_c.arg not in {"min", "max"} or kw_c.arg in seen_clip_k:
                                        ok_clip = False
                                        break
                                    seen_clip_k.add(kw_c.arg)
                                    if (kw_c.arg == "min" and len(expr.args) >= 1) or (kw_c.arg == "max" and len(expr.args) >= 2):
                                        ok_clip = False
                                        break
                                if ok_clip:
                                    bound_ts = list(_pre_arg_ts) + list(_pre_kw_val_ts)
                                    valid_bound_ts = _NUMERIC_VALUE_TYPES | _NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ, T_NONE, T_BOTTOM}
                                    if all(bt in valid_bound_ts for bt in bound_ts):
                                        if (
                                            rt == T_SCALAR
                                            and id(expr.func.value) not in array_elem_expr_ids
                                            and all(bt in {T_SCALAR, T_NONE, T_BOTTOM} for bt in bound_ts)
                                        ):
                                            return T_SCALAR
                                        array_elem_expr_ids.add(id(expr))
                                        return T_ARRAY
                            return None
                        if expr.func.attr == "dot":
                            if rt == T_ARRAY and not expr.keywords and len(_pre_arg_ts) == 1:
                                if _pre_arg_ts[0] in (_NUMERIC_VALUE_TYPES | _NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ, T_BOTTOM}):
                                    array_elem_expr_ids.add(id(expr))
                                    return T_ARRAY
                            return None
                        if expr.func.attr in {"item", "is_integer"} and not expr.args and not expr.keywords:
                            return T_SCALAR
                        if expr.func.attr in {"min", "max", "sum", "mean", "std", "var", "prod", "argmin", "argmax", "all", "any"}:
                            if not expr.args and not expr.keywords:
                                return T_SCALAR
                            ok_rm = all(
                                t in (_NUMERIC_VALUE_TYPES | {T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ})
                                for t in _pre_arg_ts
                            ) and all(
                                (kw.arg == "dtype" and _is_valid_dtype_expr(kw.value))
                                or (
                                    kw.arg in {"axis", "ddof", "keepdims", "copy"}
                                    and (
                                        (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                                        or kw_t in (_NUMERIC_VALUE_TYPES | {T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ})
                                    )
                                )
                                for kw, kw_t in zip(expr.keywords, _pre_kw_val_ts)
                            )
                            if ok_rm:
                                array_elem_expr_ids.add(id(expr))
                                return T_ARRAY
                            return None
                        if expr.func.attr == "tolist" and not expr.args and not expr.keywords:
                            if rt == T_ARRAY or id(expr.func.value) in array_elem_expr_ids:
                                array_elem_expr_ids.add(id(expr))
                                return T_ARRAY_SEQ
                            return T_SCALAR
                    if rt in {T_SEQ, T_ARRAY_SEQ, T_SEQ_TUPLE} and expr.func.attr == "copy" and not expr.args and not expr.keywords:
                        if rt == T_ARRAY_SEQ or (rt != T_SEQ_TUPLE and id(expr.func.value) in array_elem_expr_ids):
                            array_elem_expr_ids.add(id(expr))
                        return rt
                    if expr.func.attr == "sort":
                        for _kw in expr.keywords:
                            if _kw.arg == "key":
                                if isinstance(_kw.value, ast.Lambda):
                                    _eval_ho_cb_lambda_body(
                                        _kw.value, [expr.func.value], local_env, local_poison, seq_ts=[rt]
                                    )
                                elif isinstance(_kw.value, ast.Name) and _is_pure_ho_callback_in_scope(_kw.value) and rt in (_NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}):
                                    _srt_el_t = (
                                        T_ARRAY
                                        if (
                                            rt in _ARRAY_BEARING_STATIC_TYPES
                                            or (rt != T_SEQ_TUPLE and id(expr.func.value) in array_elem_expr_ids)
                                        )
                                        else (T_SEQ if rt == T_SEQ_TUPLE else T_SCALAR)
                                    )
                                    _record_nested_call_site(_kw.value.id, [_srt_el_t], {})
                                    _record_top_call_site(_kw.value.id, [_srt_el_t], {})
                                    _ho_cb_name_compatible(_kw.value.id, [_srt_el_t], is_key_cb=True)
                    return None
                return None

        def _atomic_target_container_names(elt: ast.AST) -> Set[str]:
            if isinstance(elt, (ast.Subscript, ast.Attribute)):
                res_n = _extract_alias_expr_names(elt.value, captured_ret_map=local_cap_map)
                res_n |= _target_root_names(elt)
                return res_n
            return set()

        def _target_all_container_names(tgt: ast.AST) -> Set[str]:
            out_n: Set[str] = set(_target_root_names(tgt))
            for elt in _iter_atomic_targets(tgt):
                if isinstance(elt, (ast.Subscript, ast.Attribute)):
                    out_n.update(_extract_alias_expr_names(elt.value, captured_ret_map=local_cap_map))
            return out_n

        # Fixed-point pass over statements in THIS scope ONLY
        def _bind_target_from_type(tgt: ast.AST, rhs_t: str | None, allow_poison: bool = True) -> bool:
            ch = False
            if isinstance(tgt, ast.Name):
                return _bind_var(tgt.id, rhs_t, allow_poison=allow_poison)
            if isinstance(tgt, ast.Starred):
                return _bind_target_from_type(tgt.value, None, allow_poison=allow_poison)
            if isinstance(tgt, (ast.Tuple, ast.List)):
                if any(isinstance(e, ast.Starred) for e in tgt.elts):
                    for elt in tgt.elts:
                        if _bind_target_from_type(elt, None, allow_poison=allow_poison):
                            ch = True
                    return ch
                sub_t: str | None = None
                if rhs_t in {T_SCALAR_TUPLE, T_SEQ}:
                    sub_t = T_SCALAR
                elif rhs_t in {T_ARRAY_TUPLE, T_ARRAY_SEQ, T_ARRAY, T_NUM_ITER}:
                    sub_t = T_ARRAY
                elif rhs_t == T_SEQ_TUPLE:
                    sub_t = T_SEQ
                for elt in tgt.elts:
                    if _bind_target_from_type(elt, sub_t, allow_poison=allow_poison):
                        ch = True
                return ch
            # Subscript or Attribute target (e.g. arr[i] = val, get_x()[0] = s, get_x().real = s)
            cands_tgt = _atomic_target_container_names(tgt)
            for rn in cands_tgt:
                if isinstance(tgt, ast.Subscript) and rn in var_types and var_types[rn] in {T_SEQ, T_ARRAY, T_ARRAY_SEQ}:
                    _is_slice_tgt = (
                        isinstance(tgt.slice, ast.Slice)
                        or expr_cache.get(id(tgt.slice)) == T_SLICE
                        or (
                            isinstance(tgt.slice, ast.Tuple)
                            and any(isinstance(se, ast.Slice) or expr_cache.get(id(se)) == T_SLICE for se in tgt.slice.elts)
                        )
                    )
                    if _is_slice_tgt:
                        if var_types[rn] == T_ARRAY:
                            if rhs_t not in (_NUMERIC_VALUE_TYPES | _NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_EMPTY_SEQ}):
                                if _poison_var_group(rn, is_mutation=True, deep_mutation=(not isinstance(tgt.value, ast.Name))):
                                    ch = True
                        elif rhs_t in {T_ARRAY, T_ARRAY_SEQ, T_ARRAY_TUPLE}:
                            if _bind_var(rn, T_ARRAY_SEQ, allow_poison=allow_poison):
                                ch = True
                            if _promote_seq_aliases_to_array_seq(rn):
                                ch = True
                        elif rhs_t not in {T_SCALAR, T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ}:
                            if _poison_var_group(rn, is_mutation=True, deep_mutation=(not isinstance(tgt.value, ast.Name))):
                                ch = True
                    elif rhs_t == T_ARRAY and var_types[rn] in {T_SEQ, T_ARRAY_SEQ}:
                        if _bind_var(rn, T_ARRAY_SEQ, allow_poison=allow_poison):
                            ch = True
                        if _promote_seq_aliases_to_array_seq(rn):
                            ch = True
                    elif rhs_t not in _NUMERIC_VALUE_TYPES:
                        if _poison_var_group(rn, is_mutation=True, deep_mutation=(not isinstance(tgt.value, ast.Name))):
                            ch = True
                elif (
                    _allow_bot_flag
                    and rn in bound_in_scope
                    and rn not in var_types
                    and rn not in poisoned
                    and rn not in empty_lists
                ):
                    pass
                else:
                    if _poison_var_group(rn, is_mutation=True, deep_mutation=(not isinstance(tgt.value, ast.Name))):
                        ch = True
            return ch

        def _is_is_none_test(test: ast.AST) -> Tuple[str | None, bool]:
            if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
                op = test.ops[0]
                if isinstance(op, (ast.Is, ast.IsNot)):
                    l, r = test.left, test.comparators[0]
                    if isinstance(l, ast.Name) and isinstance(r, ast.Constant) and r.value is None:
                        return l.id, isinstance(op, ast.Is)
                    if isinstance(r, ast.Name) and isinstance(l, ast.Constant) and l.value is None:
                        return r.id, isinstance(op, ast.Is)
            return None, False

        def _scan_mutators_and_calls_items(
            init_items: Sequence[Tuple[ast.AST, bool, bool, bool]],
            cur_e: Dict[str, str],
            cur_p: Set[str],
        ) -> bool:
            cur_e = dict(cur_e)
            cur_p = set(cur_p)
            _saved_narrow_stk = list(_active_narrowed_stack)
            _active_narrowed_stack.clear()
            try:
                return _scan_mutators_and_calls_items_impl(init_items, cur_e, cur_p)
            finally:
                _active_narrowed_stack[:] = _saved_narrow_stk

        def _scan_mutators_and_calls_items_impl(
            init_items: Sequence[Tuple[ast.AST, bool, bool, bool]],
            cur_e: Dict[str, str],
            cur_p: Set[str],
        ) -> bool:
            ch_m = False
            stack_m: List[Tuple[ast.AST, bool, bool, bool]] = list(init_items)
            while stack_m:
                nd, in_nested_expr, in_comp_expr, in_lambda_body = stack_m.pop()
                if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.stmt)):
                    continue
                if isinstance(nd, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    for gi, g in enumerate(nd.generators):
                        stack_m.append((g.iter, in_nested_expr or (gi > 0), in_comp_expr or (gi > 0), in_lambda_body))
                        stack_m.append((g.target, True, True, in_lambda_body))
                        for elt in _iter_atomic_targets(g.target):
                            if isinstance(elt, (ast.Subscript, ast.Attribute)):
                                cands_t = _extract_alias_expr_names(elt.value, captured_ret_map=local_cap_map)
                                if not cands_t:
                                    cands_t = {
                                        sub_n.id
                                        for sub_n in ast.walk(elt.value)
                                        if isinstance(sub_n, ast.Name) and sub_n.id in scope_vars
                                    }
                                for ref_v in cands_t:
                                    if ref_v in scope_vars and _poison_var_group(ref_v, is_mutation=True, deep_mutation=(not isinstance(elt.value, ast.Name))):
                                        ch_m = True
                        for if_c in g.ifs:
                            stack_m.append((if_c, True, True, in_lambda_body))
                    if isinstance(nd, ast.DictComp):
                        stack_m.append((nd.key, True, True, in_lambda_body))
                        stack_m.append((nd.value, True, True, in_lambda_body))
                    else:
                        stack_m.append((nd.elt, True, True, in_lambda_body))
                    continue
                if isinstance(nd, ast.Lambda):
                    for d in nd.args.defaults:
                        stack_m.append((d, in_nested_expr, in_comp_expr, in_lambda_body))
                    for kd in nd.args.kw_defaults:
                        if kd is not None:
                            stack_m.append((kd, in_nested_expr, in_comp_expr, in_lambda_body))
                    stack_m.append((nd.body, True, in_comp_expr, True))
                    continue
                if isinstance(nd, ast.NamedExpr) and isinstance(nd.target, ast.Name):
                    nm_w = nd.target.id
                    if _record_target_container_kind(nd.target, None):
                        ch_m = True
                    if not in_lambda_body:
                        if in_comp_expr:
                            if _poison_var_group(nm_w, is_mutation=True, deep_mutation=True):
                                ch_m = True
                        else:
                            vt = _expr_type_in_env(nd.value, cur_e, cur_p)
                            if vt is None:
                                if _poison_var_group(nm_w):
                                    ch_m = True
                            elif _bind_var(nm_w, vt):
                                ch_m = True
                            if nm_w not in poisoned and id(nd.value) in array_elem_expr_ids and nm_w not in array_group_vars:
                                _mark_array_group(nm_w)
                                ch_m = True
                elif isinstance(nd, ast.Call):
                    if isinstance(nd.func, ast.Attribute) and nd.func.attr in CONTAINER_MUTATOR_METHODS:
                        if isinstance(nd.func.value, ast.Name) and nd.func.value.id in {"list", "dict", "set", "bytearray"}:
                            for arg_e in nd.args:
                                for ref_v in _extract_alias_expr_names(arg_e, captured_ret_map=local_cap_map):
                                    if ref_v in scope_vars and _poison_var_group(ref_v, is_mutation=True, deep_mutation=(not isinstance(arg_e, ast.Name))):
                                        ch_m = True
                        elif isinstance(nd.func.value, ast.Name) and not in_nested_expr:
                            recv = nd.func.value.id
                            if nd.func.attr in {"append", "insert", "extend", "update", "setdefault"}:
                                for arg_e in nd.args:
                                    arg_aliases = _extract_alias_expr_names(arg_e, captured_ret_map=local_cap_map)
                                    has_ref_alias = any(
                                        ra in array_group_vars or ra in alias_graph or ra in extracted_parent
                                        for ra in arg_aliases
                                    )
                                    if _expr_type_in_env(arg_e, cur_e, cur_p) != T_SCALAR or has_ref_alias:
                                        for ra in arg_aliases:
                                            if _link_container_elem(recv, ra):
                                                ch_m = True
                            if nd.func.attr in {"append", "insert"}:
                                ok_app_ins = (
                                    (nd.func.attr == "append" and len(nd.args) == 1)
                                    or (nd.func.attr == "insert" and len(nd.args) == 2)
                                ) and not nd.keywords and not any(isinstance(a, ast.Starred) for a in nd.args)
                                if ok_app_ins:
                                    arg_idx = 1 if nd.func.attr == "insert" else 0
                                    vt = _expr_type_in_env(nd.args[arg_idx], cur_e, cur_p)
                                    ok_ins_idx = (nd.func.attr == "append") or (_expr_type_in_env(nd.args[0], cur_e, cur_p) == T_SCALAR)
                                    if ok_ins_idx and vt in _NUMERIC_VALUE_TYPES and var_types.get(recv) in {T_EMPTY_SEQ, T_SEQ, T_ARRAY_SEQ}:
                                        app_seq_t = (
                                            T_ARRAY_SEQ
                                            if (vt == T_ARRAY or id(nd.args[arg_idx]) in array_elem_expr_ids)
                                            else T_SEQ
                                        )
                                        if _bind_var(recv, app_seq_t):
                                            ch_m = True
                                        if app_seq_t == T_ARRAY_SEQ and _promote_seq_aliases_to_array_seq(recv):
                                            ch_m = True
                                    elif _poison_var_group(recv, is_mutation=True):
                                        ch_m = True
                                else:
                                    if _poison_var_group(recv, is_mutation=True, deep_mutation=True):
                                        ch_m = True
                                    for arg_e in list(nd.args) + [kw.value for kw in nd.keywords]:
                                        for sub_n in ast.walk(arg_e):
                                            if isinstance(sub_n, ast.Name) and isinstance(sub_n.ctx, ast.Load) and sub_n.id in scope_vars:
                                                if (var_types.get(sub_n.id) != T_SCALAR or sub_n.id in array_group_vars or sub_n.id in alias_graph or sub_n.id in extracted_parent):
                                                    if _poison_var_group(sub_n.id, is_mutation=True, deep_mutation=True):
                                                        ch_m = True
                            elif nd.func.attr == "extend" and len(nd.args) == 1 and not nd.keywords and not any(isinstance(a, ast.Starred) for a in nd.args):
                                st_t = _expr_type_in_env(nd.args[0], cur_e, cur_p)
                                if st_t in (_NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_EMPTY_SEQ}) and var_types.get(recv) in {T_EMPTY_SEQ, T_SEQ, T_ARRAY_SEQ}:
                                    if st_t == T_EMPTY_SEQ:
                                        ext_seq_t = T_EMPTY_SEQ
                                    elif st_t in {T_ARRAY, T_ARRAY_SEQ, T_ARRAY_TUPLE} or id(nd.args[0]) in array_elem_expr_ids:
                                        ext_seq_t = T_ARRAY_SEQ
                                    else:
                                        ext_seq_t = T_SEQ
                                    if _bind_var(recv, ext_seq_t):
                                        ch_m = True
                                    if ext_seq_t == T_ARRAY_SEQ and _promote_seq_aliases_to_array_seq(recv):
                                        ch_m = True
                                elif _poison_var_group(recv, is_mutation=True):
                                    ch_m = True
                            elif nd.func.attr == "reverse" and var_types.get(recv) in {T_EMPTY_SEQ, T_SEQ, T_ARRAY_SEQ} and not nd.keywords and not nd.args:
                                pass
                            elif (
                                nd.func.attr == "sort"
                                and var_types.get(recv) in {T_EMPTY_SEQ, T_SEQ, T_ARRAY_SEQ}
                                and not nd.args
                                and all(
                                    (kw.arg == "reverse" and _expr_type_in_env(kw.value, cur_e, cur_p) == T_SCALAR)
                                    or (
                                        kw.arg == "key"
                                        and (
                                            (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                                            or _is_pure_ho_callback_in_scope(kw.value)
                                        )
                                    )
                                    for kw in nd.keywords
                                )
                            ):
                                pass
                            elif _poison_var_group(
                                recv,
                                is_mutation=True,
                                deep_mutation=(recv not in (raw_list_vars - bad_list_vars) | (raw_dict_vars - bad_dict_vars) | (raw_set_vars - bad_set_vars)),
                            ):
                                ch_m = True
                        else:
                            cand_names = _extract_alias_expr_names(nd.func.value, captured_ret_map=local_cap_map)
                            if not cand_names:
                                cand_names = {
                                    sub_n.id
                                    for sub_n in ast.walk(nd.func.value)
                                    if isinstance(sub_n, ast.Name) and sub_n.id in scope_vars
                                }
                            is_deep_recv = not isinstance(nd.func.value, ast.Name)
                            for ref_v in cand_names:
                                if ref_v in scope_vars and _poison_var_group(ref_v, is_mutation=True, deep_mutation=is_deep_recv):
                                    ch_m = True
                    elif isinstance(nd.func, ast.Attribute):
                        if (
                            _resolve_module_attr(nd.func, top_mod_env) is None
                            and nd.func.attr not in PURE_NUMERIC_VALUE_METHODS
                        ):
                            # Non-module method calls on unverified receivers (e.g. H().get(x, s)) conservatively poison receiver & args
                            recv_r = nd.func.value
                            cur_verified_vars = (
                                (
                                    (raw_list_vars - bad_list_vars)
                                    | (raw_dict_vars - bad_dict_vars)
                                    | (raw_set_vars - bad_set_vars)
                                )
                                - set(initial_types or ())
                                - set(nonlocal_poisoned or ())
                                - closure_rebound_vars
                            )
                            is_verified_recv = (
                                (isinstance(recv_r, ast.Name) and recv_r.id in cur_verified_vars)
                                or isinstance(recv_r, (ast.List, ast.ListComp, ast.Dict, ast.DictComp, ast.Set, ast.SetComp))
                                or _expr_type_in_env(recv_r, cur_e, cur_p) in {T_SCALAR, T_ARRAY, T_SEQ, T_ARRAY_SEQ, T_EMPTY_SEQ, T_SCALAR_TUPLE, T_ARRAY_TUPLE, T_SEQ_TUPLE}
                            )
                            if not is_verified_recv or isinstance(recv_r, ast.Call):
                                for ref_v in _extract_alias_expr_names(recv_r, captured_ret_map=local_cap_map):
                                    if ref_v in scope_vars and _poison_var_group(ref_v, is_mutation=True, deep_mutation=True):
                                        ch_m = True
                                for arg_e in list(nd.args) + [kw.value for kw in nd.keywords]:
                                    for sub_n in ast.walk(arg_e):
                                        if isinstance(sub_n, ast.Name) and isinstance(sub_n.ctx, ast.Load) and sub_n.id in scope_vars:
                                            if (var_types.get(sub_n.id) != T_SCALAR or sub_n.id in array_group_vars or sub_n.id in alias_graph or sub_n.id in extracted_parent):
                                                if _poison_var_group(sub_n.id, is_mutation=True, deep_mutation=True):
                                                    ch_m = True
                    elif isinstance(nd.func, ast.Name):
                        fn_id = nd.func.id
                        callee_variants: List[Tuple[SigShape, Set[str], Set[str]]] = []
                        if fn_id in nested_fn_mut_params and fn_id not in cur_non_callable_shadows:
                            callee_variants.extend(nested_fn_mut_params[fn_id])
                        elif fn_id in top_mut_sig_map:
                            callee_variants.extend(top_mut_sig_map[fn_id])
                        if callee_variants:
                            for c_sig, c_any, c_deep in callee_variants:
                                for arg_e in _call_mutated_arg_exprs(nd, c_sig, c_any):
                                    is_deep_a = not isinstance(arg_e, ast.Name)
                                    for sub_n in ast.walk(arg_e):
                                        if isinstance(sub_n, ast.Name) and isinstance(sub_n.ctx, ast.Load) and sub_n.id in scope_vars:
                                            if (var_types.get(sub_n.id) != T_SCALAR or sub_n.id in array_group_vars or sub_n.id in alias_graph or sub_n.id in extracted_parent) and _poison_var_group(sub_n.id, is_mutation=True, deep_mutation=is_deep_a):
                                                ch_m = True
                                    for ref_v in _extract_alias_expr_names(arg_e, captured_ret_map=local_cap_map):
                                        if ref_v in scope_vars and (var_types.get(ref_v) != T_SCALAR or ref_v in array_group_vars or ref_v in alias_graph or ref_v in extracted_parent):
                                            if _poison_var_group(ref_v, is_mutation=True, deep_mutation=is_deep_a):
                                                ch_m = True
                                for arg_e in _call_mutated_arg_exprs(nd, c_sig, c_deep):
                                    for sub_n in ast.walk(arg_e):
                                        if isinstance(sub_n, ast.Name) and isinstance(sub_n.ctx, ast.Load) and sub_n.id in scope_vars:
                                            if (var_types.get(sub_n.id) != T_SCALAR or sub_n.id in array_group_vars or sub_n.id in alias_graph or sub_n.id in extracted_parent) and _poison_var_group(sub_n.id, is_mutation=True, deep_mutation=True):
                                                ch_m = True
                                    for ref_v in _extract_alias_expr_names(arg_e, captured_ret_map=local_cap_map):
                                        if ref_v in scope_vars and (var_types.get(ref_v) != T_SCALAR or ref_v in array_group_vars or ref_v in alias_graph or ref_v in extracted_parent):
                                            if _poison_var_group(ref_v, is_mutation=True, deep_mutation=True):
                                                ch_m = True
                        elif (
                            fn_id not in ALLOWED_BUILTINS
                            and (fn_id in cur_non_callable_shadows or fn_id not in from_origin)
                            and (fn_id in cur_non_callable_shadows or fn_id not in pure_data_classes)
                            and _is_cast_callable_expr(nd.func) is None
                        ):
                            for arg_e in list(nd.args) + [kw.value for kw in nd.keywords]:
                                for sub_n in ast.walk(arg_e):
                                    if isinstance(sub_n, ast.Name) and isinstance(sub_n.ctx, ast.Load) and sub_n.id in scope_vars:
                                        if (var_types.get(sub_n.id) != T_SCALAR or sub_n.id in array_group_vars or sub_n.id in alias_graph or sub_n.id in extracted_parent) and _poison_var_group(sub_n.id, is_mutation=True, deep_mutation=True):
                                            ch_m = True
                                for ref_v in _extract_alias_expr_names(arg_e, captured_ret_map=local_cap_map):
                                    if ref_v in scope_vars and (var_types.get(ref_v) != T_SCALAR or ref_v in array_group_vars or ref_v in alias_graph or ref_v in extracted_parent):
                                        if _poison_var_group(ref_v, is_mutation=True, deep_mutation=True):
                                            ch_m = True
                    elif isinstance(nd.func, ast.Lambda):
                        lam_sig = _func_sig_shape(nd.func.args)
                        lam_any, lam_deep = _analyze_single_body_mut_set([ast.Return(value=nd.func.body)], nd.func.args, all_scope_mut_sigs, captured_ret_map=local_cap_map)
                        for arg_e in _call_mutated_arg_exprs(nd, lam_sig, lam_any | lam_deep):
                            is_deep_l = not isinstance(arg_e, ast.Name) or bool(lam_deep)
                            for sub_n in ast.walk(arg_e):
                                if isinstance(sub_n, ast.Name) and isinstance(sub_n.ctx, ast.Load) and sub_n.id in scope_vars:
                                    if (var_types.get(sub_n.id) != T_SCALAR or sub_n.id in array_group_vars or sub_n.id in alias_graph or sub_n.id in extracted_parent) and _poison_var_group(sub_n.id, is_mutation=True, deep_mutation=is_deep_l):
                                        ch_m = True
                            for ref_v in _extract_alias_expr_names(arg_e, captured_ret_map=local_cap_map):
                                if ref_v in scope_vars and (var_types.get(ref_v) != T_SCALAR or ref_v in array_group_vars or ref_v in alias_graph or ref_v in extracted_parent):
                                    if _poison_var_group(ref_v, is_mutation=True, deep_mutation=is_deep_l):
                                        ch_m = True
                    else:
                        for arg_e in list(nd.args) + [kw.value for kw in nd.keywords]:
                            for sub_n in ast.walk(arg_e):
                                if isinstance(sub_n, ast.Name) and isinstance(sub_n.ctx, ast.Load) and sub_n.id in scope_vars:
                                    if (var_types.get(sub_n.id) != T_SCALAR or sub_n.id in array_group_vars or sub_n.id in alias_graph or sub_n.id in extracted_parent) and _poison_var_group(sub_n.id, is_mutation=True, deep_mutation=True):
                                        ch_m = True
                            for ref_v in _extract_alias_expr_names(arg_e, captured_ret_map=local_cap_map):
                                if ref_v in scope_vars and (var_types.get(ref_v) != T_SCALAR or ref_v in array_group_vars or ref_v in alias_graph or ref_v in extracted_parent):
                                    if _poison_var_group(ref_v, is_mutation=True, deep_mutation=True):
                                        ch_m = True
                    ho_seqs, ho_elems = _higher_order_mutated_seq_exprs(nd, all_scope_mut_sigs, captured_ret_map=local_cap_map)
                    for seq_e in ho_seqs:
                        for sub_n in ast.walk(seq_e):
                            if isinstance(sub_n, ast.Name) and isinstance(sub_n.ctx, ast.Load) and sub_n.id in scope_vars:
                                if (var_types.get(sub_n.id) != T_SCALAR or sub_n.id in array_group_vars or sub_n.id in alias_graph or sub_n.id in extracted_parent) and _poison_var_group(sub_n.id, is_mutation=True, deep_mutation=True):
                                    ch_m = True
                        for ref_v in _extract_alias_expr_names(seq_e, captured_ret_map=local_cap_map):
                            if ref_v in scope_vars and (var_types.get(ref_v) != T_SCALAR or ref_v in array_group_vars or ref_v in alias_graph or ref_v in extracted_parent):
                                if _poison_var_group(ref_v, is_mutation=True, deep_mutation=True):
                                    ch_m = True
                for child_n in ast.iter_child_nodes(nd):
                    stack_m.append((child_n, in_nested_expr, in_comp_expr, in_lambda_body))
            return ch_m

        def _scan_stmt_mutators_and_calls(cur_st: ast.stmt, cur_e: Dict[str, str], cur_p: Set[str]) -> bool:
            init_items = [
                (ch_n, False, False, False)
                for ch_n in ast.iter_child_nodes(cur_st)
                if not isinstance(ch_n, ast.stmt)
            ]
            return _scan_mutators_and_calls_items(init_items, cur_e, cur_p)

        def _extract_fn_req_params(
            fn_body_stmts: Sequence[ast.stmt],
            fn_args_obj: ast.arguments,
            base_decl: Dict[str, str],
            extra_nested_req: Dict[str, Dict[str, str]] | None = None,
            extra_nested_pos: Dict[str, List[str]] | None = None,
        ) -> Dict[str, str]:
            req_out: Dict[str, str] = dict(base_decl)
            all_p_nms = {a.arg for a in _all_function_params(fn_args_obj)}
            if not all_p_nms:
                return req_out
            p_flows: Dict[str, Set[str]] = {pn: {pn} for pn in all_p_nms}
            p_direct: Dict[str, Set[str]] = {pn: {pn} for pn in all_p_nms}

            def _record_req_usage(a_e: ast.AST, req_t_raw: str) -> None:
                for pn in all_p_nms:
                    if pn in base_decl:
                        continue
                    eff_req: str | None = None
                    if _expr_direct_param_flow(a_e, p_direct[pn]):
                        eff_req = req_t_raw
                    elif _expr_references_any(a_e, p_flows[pn]):
                        eff_req = T_ARRAY_SEQ
                    if eff_req is None:
                        continue
                    if pn not in req_out or (req_out[pn] == T_ARRAY_SEQ and eff_req != T_ARRAY_SEQ):
                        req_out[pn] = eff_req

            _req_stmt_cnt = sum(
                1
                for _rs in ast.walk(ast.Module(body=list(fn_body_stmts), type_ignores=[]))
                if isinstance(_rs, ast.stmt)
            )
            _fl_max_iters = max(128, (len(all_p_nms) + _req_stmt_cnt) * 4 + 32)
            _fl_iters = 0
            fl_ch = True
            while fl_ch and _fl_iters < _fl_max_iters:
                _fl_iters += 1
                fl_ch = False
                f_stk: List[ast.AST] = list(reversed(fn_body_stmts))
                while f_stk:
                    sub = f_stk.pop()
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        continue
                    if isinstance(sub, ast.Assign):
                        for tgt in sub.targets:
                            for t_nm in _target_bound_names(tgt) | _target_root_names(tgt):
                                for pn, pset in p_flows.items():
                                    if _expr_references_any(sub.value, pset) and t_nm not in pset:
                                        pset.add(t_nm)
                                        fl_ch = True
                                    if isinstance(tgt, ast.Name) and _expr_direct_param_flow(sub.value, p_direct[pn]) and t_nm not in p_direct[pn]:
                                        p_direct[pn].add(t_nm)
                                        fl_ch = True
                    elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                        for t_nm in _target_bound_names(sub.target) | _target_root_names(sub.target):
                            for pn, pset in p_flows.items():
                                if _expr_references_any(sub.value, pset) and t_nm not in pset:
                                    pset.add(t_nm)
                                    fl_ch = True
                                if isinstance(sub.target, ast.Name) and _expr_direct_param_flow(sub.value, p_direct[pn]) and t_nm not in p_direct[pn]:
                                    p_direct[pn].add(t_nm)
                                    fl_ch = True
                    elif isinstance(sub, ast.AugAssign):
                        for t_nm in _target_bound_names(sub.target) | _target_root_names(sub.target):
                            for pn, pset in p_flows.items():
                                if _expr_references_any(sub.value, pset) and t_nm not in pset:
                                    pset.add(t_nm)
                                    fl_ch = True
                    elif isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                        t_nm = sub.target.id
                        for pn, pset in p_flows.items():
                            if _expr_references_any(sub.value, pset) and t_nm not in pset:
                                pset.add(t_nm)
                                fl_ch = True
                            if _expr_direct_param_flow(sub.value, p_direct[pn]) and t_nm not in p_direct[pn]:
                                p_direct[pn].add(t_nm)
                                fl_ch = True
                    elif isinstance(sub, (ast.For, ast.AsyncFor, ast.comprehension)):
                        for t_nm in _target_bound_names(sub.target) | _target_root_names(sub.target):
                            for pn, pset in p_flows.items():
                                if _expr_references_any(sub.iter, pset) and t_nm not in pset:
                                    pset.add(t_nm)
                                    fl_ch = True
                    elif isinstance(sub, (ast.With, ast.AsyncWith)):
                        for item in sub.items:
                            if item.optional_vars is not None:
                                for t_nm in _target_bound_names(item.optional_vars) | _target_root_names(item.optional_vars):
                                    for pn, pset in p_flows.items():
                                        if _expr_references_any(item.context_expr, pset) and t_nm not in pset:
                                            pset.add(t_nm)
                                            fl_ch = True
                    elif isinstance(sub, ast.Match):
                        for case in sub.cases:
                            for t_nm in _collect_pattern_bound_names(case.pattern):
                                for pn, pset in p_flows.items():
                                    if _expr_references_any(sub.subject, pset) and t_nm not in pset:
                                        pset.add(t_nm)
                                        fl_ch = True
                    elif isinstance(sub, ast.Call):
                        cast_c = _is_cast_callable_expr(sub.func)
                        if cast_c is not None:
                            req_kind = T_ARRAY_SEQ if cast_c[1] else T_SCALAR
                            for a_e in list(sub.args) + [kw.value for kw in sub.keywords]:
                                _record_req_usage(a_e, req_kind)
                        else:
                            lib_c = _is_library_callable_expr(sub.func)
                            if lib_c is not None:
                                m_p, attr_n = lib_c
                                seq_ok = (
                                    m_p in {"numpy", "numpy.linalg"}
                                    or (m_p == "numpy.polynomial.legendre" and attr_n in {"legval", "legder", "legint"})
                                    or (m_p in {"mpmath", "mpmath.mp", "mpmath.iv"} and attr_n in {"matrix", "zeros", "eye", "lu_solve", "fsum", "fprod", "fdot"})
                                )
                                req_kind = T_ARRAY_SEQ if seq_ok else T_SCALAR
                                for a_e in list(sub.args) + [kw.value for kw in sub.keywords if kw.arg != "dtype"]:
                                    _record_req_usage(a_e, req_kind)
                            elif isinstance(sub.func, ast.Attribute) and sub.func.attr == "astype":
                                _record_req_usage(sub.func.value, T_ARRAY)
                            elif isinstance(sub.func, ast.Name) and sub.func.id in {"abs", "round", "pow"} and sub.func.id not in all_p_nms:
                                for a_e in sub.args:
                                    _record_req_usage(a_e, T_SCALAR)
                            elif isinstance(sub.func, ast.Name):
                                c_req: Dict[str, str] | None = None
                                c_pos: List[str] = []
                                if extra_nested_req and sub.func.id in extra_nested_req:
                                    c_req = extra_nested_req[sub.func.id]
                                    c_pos = (extra_nested_pos or {}).get(sub.func.id, [])
                                elif fn_req_map is not None and sub.func.id in fn_req_map:
                                    c_req = fn_req_map[sub.func.id]
                                    c_pos = (fn_pos_map or {}).get(sub.func.id, [])
                                elif sub.func.id in required_numeric_params:
                                    c_req = required_numeric_params[sub.func.id]
                                    c_pos = func_param_list.get(sub.func.id, [])
                                if c_req:
                                    for a_idx, a_e in enumerate(sub.args):
                                        if a_idx < len(c_pos) and c_pos[a_idx] in c_req:
                                            _record_req_usage(a_e, c_req[c_pos[a_idx]])
                                    for kw in sub.keywords:
                                        if kw.arg and kw.arg in c_req:
                                            _record_req_usage(kw.value, c_req[kw.arg])
                    f_stk.extend(reversed(list(ast.iter_child_nodes(sub))))
            if fl_ch:
                for pn in all_p_nms:
                    req_out.setdefault(pn, T_SCALAR)
                convergence_failures.append(
                    f"{current_self_name or '<scope>'}: parameter requirement flow exceeded safety ceiling (fail-closed)"
                )
            return req_out

        # Identify direct bare loads in this scope (outside Call.func / pure HO callbacks)
        bare_loaded_in_stmts: Set[str] = set()
        _b_stk: List[Tuple[ast.AST, ast.AST | None, ast.AST | None]] = [(s, None, None) for s in stmts]
        while _b_stk:
            _nd, _par, _gp = _b_stk.pop()
            if isinstance(_nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                continue
            if isinstance(_nd, ast.Name) and isinstance(_nd.ctx, ast.Load):
                _is_direct_b = isinstance(_par, ast.Call) and _par.func is _nd
                _is_ho_b = (
                    (
                        isinstance(_par, ast.Call)
                        and isinstance(_par.func, ast.Name)
                        and _par.func.id in {"map", "filter"}
                        and bool(_par.args)
                        and _par.args[0] is _nd
                    )
                    or (
                        isinstance(_par, ast.keyword)
                        and _par.arg == "key"
                        and _par.value is _nd
                        and isinstance(_gp, ast.Call)
                        and (
                            (isinstance(_gp.func, ast.Name) and _gp.func.id in {"sorted", "min", "max"})
                            or (isinstance(_gp.func, ast.Attribute) and _gp.func.attr == "sort")
                        )
                    )
                )
                if not (_is_direct_b or (_is_ho_b and _nd.id in pure_ho_callbacks_in_scope)):
                    bare_loaded_in_stmts.add(_nd.id)
            for _ch in ast.iter_child_nodes(_nd):
                _b_stk.append((_ch, _nd, _par))

        raw_list_vars: Set[str] = set()
        bad_list_vars: Set[str] = set()
        raw_dict_vars: Set[str] = set()
        bad_dict_vars: Set[str] = set()
        raw_set_vars: Set[str] = set()
        bad_set_vars: Set[str] = set()
        raw_dc_vars: Set[str] = set()
        bad_dc_vars: Set[str] = set()

        def _is_verified_scalar_mult_operand(e: ast.AST) -> bool:
            if expr_cache.get(id(e)) == T_SCALAR:
                return True
            if isinstance(e, ast.Name) and var_types.get(e.id) == T_SCALAR and e.id not in poisoned:
                return True
            if isinstance(e, ast.Constant) and isinstance(e.value, (int, bool)):
                return True
            return False

        def _expr_container_kind(expr: ast.AST | None, depth: int = 0) -> str | None:
            if expr is None or depth > 24:
                return None
            if isinstance(expr, (ast.List, ast.ListComp)):
                return "LIST"
            if isinstance(expr, (ast.Dict, ast.DictComp)):
                return "DICT"
            if isinstance(expr, (ast.Set, ast.SetComp)):
                return "SET"
            if isinstance(expr, ast.Name):
                _non_fresh_e = set(initial_types or ()) | set(nonlocal_poisoned or ()) | closure_rebound_vars
                if expr.id in (raw_list_vars - bad_list_vars - _non_fresh_e):
                    return "LIST"
                if expr.id in (raw_dict_vars - bad_dict_vars - _non_fresh_e):
                    return "DICT"
                if expr.id in (raw_set_vars - bad_set_vars - _non_fresh_e):
                    return "SET"
                if expr.id in (raw_dc_vars - bad_dc_vars - _non_fresh_e):
                    return "DATACLASS"
                return None
            if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Slice):
                if _expr_container_kind(expr.value, depth + 1) == "LIST":
                    return "LIST"
                return None
            if isinstance(expr, ast.IfExp):
                bk = _expr_container_kind(expr.body, depth + 1)
                ok = _expr_container_kind(expr.orelse, depth + 1)
                return bk if (bk is not None and bk == ok) else None
            if isinstance(expr, ast.BinOp):
                lk = _expr_container_kind(expr.left, depth + 1)
                rk = _expr_container_kind(expr.right, depth + 1)
                if isinstance(expr.op, ast.Add) and lk == "LIST" and rk == "LIST":
                    return "LIST"
                if isinstance(expr.op, ast.Mult) and (
                    (lk == "LIST" and _is_verified_scalar_mult_operand(expr.right))
                    or (rk == "LIST" and _is_verified_scalar_mult_operand(expr.left))
                ):
                    return "LIST"
                if isinstance(expr.op, ast.BitOr) and lk == "DICT" and rk == "DICT":
                    return "DICT"
                if isinstance(expr.op, (ast.BitOr, ast.BitAnd, ast.Sub, ast.BitXor)) and lk == "SET" and rk == "SET":
                    return "SET"
                return None
            if isinstance(expr, ast.Call):
                if isinstance(expr.func, ast.Name):
                    if expr.func.id in {"list", "sorted"}:
                        return "LIST"
                    if expr.func.id == "dict":
                        return "DICT"
                    if expr.func.id == "set":
                        return "SET"
                    if expr.func.id in pure_data_classes and expr.func.id not in cur_non_callable_shadows:
                        return "DATACLASS"
                elif isinstance(expr.func, ast.Attribute) and expr.func.attr == "copy" and not expr.args and not expr.keywords:
                    return _expr_container_kind(expr.func.value, depth + 1)
            return None

        def _record_target_container_kind(tgt: ast.AST, rhs_expr: ast.AST | None) -> bool:
            ch_k = False
            kind = _expr_container_kind(rhs_expr) if isinstance(tgt, ast.Name) else None
            for nm in _target_bound_names(tgt):
                if kind == "LIST":
                    if nm not in raw_list_vars:
                        raw_list_vars.add(nm)
                        ch_k = True
                elif nm not in bad_list_vars:
                    bad_list_vars.add(nm)
                    ch_k = True
                if kind == "DICT":
                    if nm not in raw_dict_vars:
                        raw_dict_vars.add(nm)
                        ch_k = True
                elif nm not in bad_dict_vars:
                    bad_dict_vars.add(nm)
                    ch_k = True
                if kind == "SET":
                    if nm not in raw_set_vars:
                        raw_set_vars.add(nm)
                        ch_k = True
                elif nm not in bad_set_vars:
                    bad_set_vars.add(nm)
                    ch_k = True
                if kind == "DATACLASS":
                    if nm not in raw_dc_vars:
                        raw_dc_vars.add(nm)
                        ch_k = True
                elif nm not in bad_dc_vars:
                    bad_dc_vars.add(nm)
                    ch_k = True
            return ch_k

        prev_outer_calls: Dict[str, List[Tuple[List[str | None], Dict[str, str | None]]]] = {}
        bad_inferred_params: Dict[str, Set[str]] = {}
        self_call_args_meta: Dict[str, List[Tuple[List[str | None], Dict[str, str | None]]]] = {}

        def _infer_nested_call_defaults_and_args(
            fn_nm: str,
            fn_args: ast.arguments,
            decl_map: Dict[str, str | None],
        ) -> Dict[str, str]:
            seeded: Dict[str, str] = {}
            all_pos = list(fn_args.posonlyargs) + list(fn_args.args)
            pos_def_start = len(all_pos) - len(fn_args.defaults)
            calls_seen = prev_outer_calls.get(fn_nm, [])
            bad_ps = bad_inferred_params.get(fn_nm, ())
            has_star_call = any("*" in kw_ts for _, kw_ts in calls_seen)
            can_use_calls = (
                bool(calls_seen)
                and not has_star_call
                and fn_nm not in ambiguous_nested_defs
                and fn_nm not in bare_loaded_in_stmts
            )

            for idx, arg_n in enumerate(all_pos):
                p_nm = arg_n.arg
                decl_t = decl_map.get(p_nm)
                if decl_t is not None:
                    cur_decl: Optional[str] = decl_t
                    for pos_ts, kw_ts in calls_seen:
                        if cur_decl is None:
                            break
                        if idx < len(pos_ts):
                            cur_decl = _widen_param_type_from_arg(cur_decl, pos_ts[idx])
                        elif p_nm in kw_ts:
                            cur_decl = _widen_param_type_from_arg(cur_decl, kw_ts[p_nm])
                    for pos_ts, kw_ts in self_call_args_meta.get(fn_nm, ()):
                        if cur_decl is None:
                            break
                        if idx < len(pos_ts):
                            cur_decl = _widen_param_type_from_arg(cur_decl, pos_ts[idx])
                        elif p_nm in kw_ts:
                            cur_decl = _widen_param_type_from_arg(cur_decl, kw_ts[p_nm])
                    if cur_decl != decl_t:
                        seeded[p_nm] = cur_decl
                    continue
                if p_nm in bad_ps:
                    continue
                def_expr = fn_args.defaults[idx - pos_def_start] if idx >= pos_def_start else None
                if def_expr is not None and not _is_pure_numeric_const_default(def_expr):
                    continue
                def_t: str | None = None
                if _is_pure_numeric_const_default(def_expr):
                    def_t = T_SCALAR_TUPLE if isinstance(def_expr, ast.Tuple) else T_SCALAR
                if can_use_calls:
                    col_ts: List[str | None] = []
                    ok_all = True
                    for pos_ts, kw_ts in calls_seen:
                        if idx < len(pos_ts):
                            col_ts.append(pos_ts[idx])
                        elif p_nm in kw_ts:
                            col_ts.append(kw_ts[p_nm])
                        elif def_t is not None:
                            col_ts.append(def_t)
                        else:
                            ok_all = False
                            break
                    non_bot_col = [t for t in col_ts if t != T_BOTTOM]
                    if ok_all and col_ts and non_bot_col and all(t == T_BOTTOM or t in _ANY_STATIC_PARAM_TYPES for t in col_ts):
                        cur_t = non_bot_col[0]
                        for ot in non_bot_col[1:]:
                            cur_t = _merge_types(cur_t, ot)
                        if cur_t is not None:
                            seeded[p_nm] = cur_t
                            continue
                if (
                    def_t is not None
                    and not has_star_call
                    and fn_nm not in ambiguous_nested_defs
                    and fn_nm not in bare_loaded_in_stmts
                    and (
                        not calls_seen
                        or all(
                            (
                                pos_ts[idx] == T_BOTTOM or pos_ts[idx] in _ANY_STATIC_PARAM_TYPES
                                if idx < len(pos_ts)
                                else (kw_ts[p_nm] == T_BOTTOM or kw_ts[p_nm] in _ANY_STATIC_PARAM_TYPES if p_nm in kw_ts else True)
                            )
                            for pos_ts, kw_ts in calls_seen
                        )
                    )
                ):
                    seeded[p_nm] = def_t

            for arg_n, kw_def in zip(fn_args.kwonlyargs, fn_args.kw_defaults):
                p_nm = arg_n.arg
                decl_t = decl_map.get(p_nm)
                if decl_t is not None:
                    cur_decl_kw: Optional[str] = decl_t
                    for _, kw_ts in calls_seen:
                        if cur_decl_kw is None:
                            break
                        if p_nm in kw_ts:
                            cur_decl_kw = _widen_param_type_from_arg(cur_decl_kw, kw_ts[p_nm])
                    for _, kw_ts in self_call_args_meta.get(fn_nm, ()):
                        if cur_decl_kw is None:
                            break
                        if p_nm in kw_ts:
                            cur_decl_kw = _widen_param_type_from_arg(cur_decl_kw, kw_ts[p_nm])
                    if cur_decl_kw != decl_t:
                        seeded[p_nm] = cur_decl_kw
                    continue
                if p_nm in bad_ps:
                    continue
                if kw_def is not None and not _is_pure_numeric_const_default(kw_def):
                    continue
                def_t = None
                if _is_pure_numeric_const_default(kw_def):
                    def_t = T_SCALAR_TUPLE if isinstance(kw_def, ast.Tuple) else T_SCALAR
                if can_use_calls:
                    col_ts = []
                    ok_all = True
                    for _, kw_ts in calls_seen:
                        if p_nm in kw_ts:
                            col_ts.append(kw_ts[p_nm])
                        elif def_t is not None:
                            col_ts.append(def_t)
                        else:
                            ok_all = False
                            break
                    non_bot_col = [t for t in col_ts if t != T_BOTTOM]
                    if ok_all and col_ts and non_bot_col and all(t == T_BOTTOM or t in _ANY_STATIC_PARAM_TYPES for t in col_ts):
                        cur_t = non_bot_col[0]
                        for ot in non_bot_col[1:]:
                            cur_t = _merge_types(cur_t, ot)
                        if cur_t is not None:
                            seeded[p_nm] = cur_t
                            continue
                if (
                    def_t is not None
                    and not has_star_call
                    and fn_nm not in ambiguous_nested_defs
                    and fn_nm not in bare_loaded_in_stmts
                    and (
                        not calls_seen
                        or all(
                            (kw_ts[p_nm] == T_BOTTOM or kw_ts[p_nm] in _ANY_STATIC_PARAM_TYPES if p_nm in kw_ts else True)
                            for _, kw_ts in calls_seen
                        )
                    )
                ):
                    seeded[p_nm] = def_t
            return seeded

        _allow_bot_flag = True

        def _own_scope_written_names_expr(e: ast.AST | None) -> Set[str]:
            if e is None:
                return set()
            w_out: Set[str] = set()
            w_stk: List[ast.AST] = [e]
            while w_stk:
                cur_w = w_stk.pop()
                if isinstance(cur_w, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    continue
                if isinstance(cur_w, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    for gi_w, g_w in enumerate(cur_w.generators):
                        w_stk.append(g_w.iter)
                        for if_w in g_w.ifs:
                            w_stk.append(if_w)
                    if isinstance(cur_w, ast.DictComp):
                        w_stk.append(cur_w.key)
                        w_stk.append(cur_w.value)
                    else:
                        w_stk.append(cur_w.elt)
                    continue
                if isinstance(cur_w, ast.NamedExpr) and isinstance(cur_w.target, ast.Name):
                    w_out.add(cur_w.target.id)
                for ch_w in ast.iter_child_nodes(cur_w):
                    w_stk.append(ch_w)
            return w_out

        def _own_scope_written_names_seq(seq_stmts: Sequence[ast.stmt]) -> Set[str]:
            w_out: Set[str] = set()
            s_stk: List[ast.stmt] = list(seq_stmts)
            while s_stk:
                cur_s = s_stk.pop()
                if isinstance(cur_s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    w_out.add(cur_s.name)
                    continue
                if isinstance(cur_s, ast.Assign):
                    for tgt_w in cur_s.targets:
                        w_out.update(_target_bound_names(tgt_w))
                        w_out.update(_own_scope_written_names_expr(tgt_w))
                    w_out.update(_own_scope_written_names_expr(cur_s.value))
                elif isinstance(cur_s, ast.AnnAssign):
                    w_out.update(_target_bound_names(cur_s.target))
                    w_out.update(_own_scope_written_names_expr(cur_s.target))
                    w_out.update(_own_scope_written_names_expr(cur_s.value))
                elif isinstance(cur_s, ast.AugAssign):
                    w_out.update(_target_bound_names(cur_s.target))
                    w_out.update(_own_scope_written_names_expr(cur_s.target))
                    w_out.update(_own_scope_written_names_expr(cur_s.value))
                elif isinstance(cur_s, ast.Delete):
                    for tgt_w in cur_s.targets:
                        w_out.update(_target_bound_names(tgt_w))
                        w_out.update(_own_scope_written_names_expr(tgt_w))
                elif isinstance(cur_s, (ast.For, ast.AsyncFor)):
                    w_out.update(_target_bound_names(cur_s.target))
                    w_out.update(_own_scope_written_names_expr(cur_s.target))
                    w_out.update(_own_scope_written_names_expr(cur_s.iter))
                    s_stk.extend(cur_s.body)
                    s_stk.extend(cur_s.orelse)
                elif isinstance(cur_s, (ast.With, ast.AsyncWith)):
                    for item_w in cur_s.items:
                        w_out.update(_own_scope_written_names_expr(item_w.context_expr))
                        if item_w.optional_vars is not None:
                            w_out.update(_target_bound_names(item_w.optional_vars))
                            w_out.update(_own_scope_written_names_expr(item_w.optional_vars))
                    s_stk.extend(cur_s.body)
                elif isinstance(cur_s, (ast.If, ast.While)):
                    w_out.update(_own_scope_written_names_expr(cur_s.test))
                    s_stk.extend(cur_s.body)
                    s_stk.extend(cur_s.orelse)
                elif isinstance(cur_s, ast.Try) or (hasattr(ast, "TryStar") and isinstance(cur_s, ast.TryStar)):
                    s_stk.extend(cur_s.body)
                    s_stk.extend(cur_s.orelse)
                    s_stk.extend(cur_s.finalbody)
                    for h_w in cur_s.handlers:
                        if h_w.name:
                            w_out.add(h_w.name)
                        s_stk.extend(h_w.body)
                elif isinstance(cur_s, ast.Match):
                    w_out.update(_own_scope_written_names_expr(cur_s.subject))
                    for c_w in cur_s.cases:
                        w_out.update(_collect_pattern_bound_names(c_w.pattern))
                        w_out.update(_own_scope_written_names_expr(c_w.guard))
                        s_stk.extend(c_w.body)
                else:
                    for ch_s in ast.iter_child_nodes(cur_s):
                        if isinstance(ch_s, ast.expr):
                            w_out.update(_own_scope_written_names_expr(ch_s))
            return w_out

        def _sync_narrowed_from_var_types(
            n_env: Dict[str, str],
            n_poison: Set[str],
            n_active: Set[str] | None = None,
        ) -> None:
            for k, v in var_types.items():
                if k not in poisoned:
                    cur_nv = n_env.get(k)
                    is_narrow = n_active is not None and k in n_active
                    if (
                        cur_nv is None
                        or (cur_nv == T_EMPTY_SEQ and v != T_EMPTY_SEQ)
                        or (cur_nv == T_SCALAR and v == T_ARRAY)
                        or (cur_nv == T_SEQ and v in {T_ARRAY_SEQ, T_NUM_ITER})
                        or (cur_nv in {T_SCALAR, T_ARRAY} and v == T_ARRAY_SEQ)
                        or (cur_nv == T_MAYBE_NONE and v == T_MAYBE_NONE_ARRAY)
                    ):
                        n_env[k] = v
                    elif cur_nv == T_SCALAR and v == T_MAYBE_NONE_ARRAY:
                        n_env[k] = T_ARRAY if is_narrow else T_MAYBE_NONE_ARRAY
                    elif v in _ANY_STATIC_PARAM_TYPES and cur_nv not in {v, T_SCALAR, T_ARRAY, T_NONE}:
                        if not ((v == T_MAYBE_NONE and cur_nv == T_SCALAR) or (v == T_MAYBE_NONE_ARRAY and cur_nv == T_ARRAY)):
                            n_env[k] = v
                    elif (
                        not is_narrow
                        and cur_nv != v
                        and cur_nv in {T_SCALAR, T_ARRAY, T_NONE}
                        and v in {T_MAYBE_NONE, T_MAYBE_NONE_ARRAY}
                    ):
                        n_env[k] = v
            for p_k in poisoned:
                n_env.pop(p_k, None)
                n_poison.add(p_k)
                if n_active is not None:
                    n_active.discard(p_k)

        def _walk_stmt_list(
            cur_stmts: Sequence[ast.stmt],
            cur_env: Dict[str, str],
            cur_poison: Set[str],
            cur_narrowed: Set[str] | None = None,
            enclosing_later_writes: Set[str] | None = None,
            out_env: Dict[str, str] | None = None,
            out_poison: Set[str] | None = None,
        ) -> bool:
            active_narrowed: Set[str] = set(cur_narrowed or ())
            _active_narrowed_stack.append(active_narrowed)
            try:
                return _walk_stmt_list_impl(
                    cur_stmts,
                    cur_env,
                    cur_poison,
                    active_narrowed,
                    enclosing_later_writes,
                    out_env,
                    out_poison,
                )
            finally:
                _active_narrowed_stack.pop()

        def _walk_stmt_list_impl(
            cur_stmts: Sequence[ast.stmt],
            cur_env: Dict[str, str],
            cur_poison: Set[str],
            active_narrowed: Set[str],
            enclosing_later_writes: Set[str] | None = None,
            out_env: Dict[str, str] | None = None,
            out_poison: Set[str] | None = None,
        ) -> bool:
            ch = False
            # Track block-level flow narrowing for `if p is None: ...`
            narrowed_env = dict(cur_env)
            narrowed_poison = set(cur_poison)

            def _invalidate_narrowed(names_to_drop: Set[str]) -> None:
                for d_nm in names_to_drop:
                    active_narrowed.discard(d_nm)
                    if d_nm in poisoned or d_nm not in var_types:
                        narrowed_env.pop(d_nm, None)
                        if d_nm in poisoned:
                            narrowed_poison.add(d_nm)
                    else:
                        narrowed_env[d_nm] = var_types[d_nm]
                        narrowed_poison.discard(d_nm)

            for st_idx, st in enumerate(cur_stmts):
                stmt_later_writes = (enclosing_later_writes or set()) | _own_scope_written_names_seq(cur_stmts[st_idx + 1:])
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    hdr_items: List[Tuple[ast.AST, bool, bool, bool]] = (
                        [(dec, False, False, False) for dec in st.decorator_list]
                        + [(d, False, False, False) for d in st.args.defaults]
                        + [(kd, False, False, False) for kd in st.args.kw_defaults if kd is not None]
                    )
                    if hdr_items and _scan_mutators_and_calls_items(hdr_items, narrowed_env, narrowed_poison):
                        ch = True
                        _sync_narrowed_from_var_types(narrowed_env, narrowed_poison, active_narrowed)
                    for hdr_e, _, _, _ in hdr_items:
                        _expr_type_in_env(hdr_e, narrowed_env, narrowed_poison)
                    child_tv_env = _resolve_type_var_env(getattr(st, "type_params", ()), type_var_env, top_mod_env, from_origin)
                    n_pos, n_decl_map, base_ann_req = _declared_param_types(st.args, type_var_env=child_tv_env)
                    nested_fn_param_lists[st.name] = n_pos
                    if st.name not in ambiguous_nested_defs and st.name not in closure_mutated_vars:
                        nested_fn_arities[st.name] = _fn_args_arity(st.args)

                    combined_req_map = dict(fn_req_map if fn_req_map is not None else required_numeric_params)
                    combined_pos_map = dict(fn_pos_map if fn_pos_map is not None else func_param_list)
                    combined_arity_map = dict(fn_arity_map if fn_arity_map is not None else func_param_arities)
                    for shadow_nm in cur_non_callable_shadows | ambiguous_nested_defs | closure_mutated_vars:
                        combined_req_map.pop(shadow_nm, None)
                        combined_arity_map.pop(shadow_nm, None)
                    for nk, nreq in nested_fn_req_params.items():
                        if nk not in ambiguous_nested_defs and nk not in closure_mutated_vars:
                            combined_req_map[nk] = nreq
                            if nk in nested_fn_param_lists:
                                combined_pos_map[nk] = nested_fn_param_lists[nk]
                            if nk in nested_fn_arities:
                                combined_arity_map[nk] = nested_fn_arities[nk]
                    for nk, n_ar in nested_fn_arities.items():
                        if nk not in ambiguous_nested_defs and nk not in closure_mutated_vars:
                            combined_arity_map[nk] = n_ar

                    extracted_req = _extract_fn_req_params(
                        st.body,
                        st.args,
                        base_ann_req,
                        extra_nested_req=combined_req_map,
                        extra_nested_pos=combined_pos_map,
                    )
                    if st.name in nested_fn_req_params:
                        nested_fn_req_params[st.name].update(extracted_req)
                    else:
                        nested_fn_req_params[st.name] = extracted_req

                    if st.name in ambiguous_nested_defs or st.name in closure_mutated_vars:
                        if nested_fn_ret_map.get(st.name) is not None:
                            nested_fn_ret_map[st.name] = None
                            ch = True
                        elif st.name not in nested_fn_ret_map:
                            nested_fn_ret_map[st.name] = None
                        continue

                    # Infer return type of nested helper cleanly in current lexical environment
                    n_init: Dict[str, str] = {}
                    for k, v in narrowed_env.items():
                        if k in active_narrowed and k in stmt_later_writes and k in var_types and k not in poisoned:
                            n_init[k] = var_types[k]
                        else:
                            n_init[k] = v
                    n_unannot_poison: Set[str] = set(narrowed_poison)
                    inferred_n = _infer_nested_call_defaults_and_args(st.name, st.args, n_decl_map)
                    for p_nm, at in n_decl_map.items():
                        eff_at = inferred_n[p_nm] if p_nm in inferred_n else at
                        if eff_at is not None:
                            n_init[p_nm] = eff_at
                            n_unannot_poison.discard(p_nm)
                        else:
                            n_init.pop(p_nm, None)
                            n_unannot_poison.add(p_nm)
                    combined_ret_map = dict(fn_return_map or {})
                    for shadow_nm in cur_non_callable_shadows | ambiguous_nested_defs | closure_mutated_vars:
                        combined_ret_map.pop(shadow_nm, None)
                    for nk, nv in nested_fn_ret_map.items():
                        if nv is not None and nk not in ambiguous_nested_defs and nk not in closure_mutated_vars:
                            combined_ret_map[nk] = nv
                    if (
                        _allow_bot_flag
                        and st.name not in ambiguous_nested_defs
                        and st.name not in closure_mutated_vars
                        and not any(isinstance(x, (ast.Yield, ast.YieldFrom)) for x in ast.walk(st))
                        and _always_returns_or_raises(st.body)
                    ):
                        combined_ret_map.setdefault(st.name, T_CORO_BOTTOM if isinstance(st, ast.AsyncFunctionDef) else T_BOTTOM)
                    child_own_names = _collect_own_scope_bound_names(st.body) | {a.arg for a in _all_function_params(st.args)}
                    child_shadow_vars = cur_non_callable_shadows | {a.arg for a in _all_function_params(st.args)}
                    child_anc: Dict[str, List[Tuple[List[str | None], Dict[str, str | None]]]] = {}
                    if ancestor_call_targets:
                        for ak in ancestor_call_targets:
                            if ak not in bound_in_scope and ak not in cur_non_callable_shadows and ak not in child_own_names:
                                child_anc[ak] = child_ancestor_recorded.setdefault(ak, [])
                    for nk in nested_def_counts:
                        if (
                            nk not in ambiguous_nested_defs
                            and nk not in closure_mutated_vars
                            and nk not in child_own_names
                            and nk not in _active_nested_eval
                        ):
                            child_anc[nk] = nested_outer_call_args.setdefault(nk, [])
                    st_self_calls: List[Tuple[List[str | None], Dict[str, str | None]]] = []
                    st_self_nm: str | None = None
                    if st.name not in child_own_names:
                        child_anc[st.name] = st_self_calls
                        st_self_nm = st.name
                    _active_nested_eval.append(st.name)
                    try:
                        nv_t, _, n_cache, n_pois = _compute_scope_type_info(
                            st.body,
                            initial_types=n_init,
                            fn_return_map=combined_ret_map,
                            nonlocal_poisoned=n_unannot_poison,
                            outer_nested_mut_sigs=all_scope_mut_sigs,
                            inherited_array_group=array_group_vars,
                            type_var_env=child_tv_env,
                            fn_req_map=combined_req_map,
                            fn_pos_map=combined_pos_map,
                            fn_arity_map=combined_arity_map,
                            non_callable_shadow_vars=child_shadow_vars,
                            outer_pure_ho_defs=pure_ho_callbacks_in_scope,
                            outer_callable_shadows=set(outer_callable_shadows or ()) | set(nested_def_counts.keys()),
                            unsettled_params={
                                p_nm
                                for p_nm in n_decl_map
                                if p_nm not in n_init and p_nm not in bad_inferred_params.get(st.name, ())
                            },
                            allow_unsettled_call_bot=_allow_bot_flag,
                            ancestor_call_targets=child_anc,
                            current_self_name=st_self_nm,
                            out_self_calls=st_self_calls,
                            out_top_call_args=top_call_args_acc,
                        )
                    finally:
                        _active_nested_eval.pop()
                    if st_self_calls:
                        self_call_args_meta[st.name] = list(st_self_calls)
                    self_bad_added = False
                    if st_self_calls and inferred_n:
                        all_st_pos = list(st.args.posonlyargs) + list(st.args.args)
                        st_def_start = len(all_st_pos) - len(st.args.defaults)
                        for idx_s, a_s in enumerate(all_st_pos):
                            p_s = a_s.arg
                            if p_s not in inferred_n:
                                continue
                            req_pt = inferred_n[p_s]
                            def_s_e = st.args.defaults[idx_s - st_def_start] if idx_s >= st_def_start else None
                            def_s_t = (
                                (T_SCALAR_TUPLE if isinstance(def_s_e, ast.Tuple) else T_SCALAR)
                                if _is_pure_numeric_const_default(def_s_e)
                                else None
                            )
                            for c_pos, c_kw in st_self_calls:
                                if "*" in c_kw:
                                    bad_inferred_params.setdefault(st.name, set()).add(p_s)
                                    self_bad_added = True
                                    ch = True
                                    break
                                arg_t_s: str | None = None
                                has_arg = False
                                if idx_s < len(c_pos):
                                    arg_t_s = c_pos[idx_s]
                                    has_arg = True
                                elif p_s in c_kw:
                                    arg_t_s = c_kw[p_s]
                                    has_arg = True
                                elif def_s_t is not None:
                                    arg_t_s = def_s_t
                                    has_arg = True
                                if not has_arg or (arg_t_s != T_BOTTOM and (arg_t_s not in _ANY_STATIC_PARAM_TYPES or _merge_types(req_pt, arg_t_s) is None)):
                                    bad_inferred_params.setdefault(st.name, set()).add(p_s)
                                    self_bad_added = True
                                    ch = True
                                    break
                        for a_k, kw_d in zip(st.args.kwonlyargs, st.args.kw_defaults):
                            p_k = a_k.arg
                            if p_k not in inferred_n:
                                continue
                            req_pt = inferred_n[p_k]
                            def_k_t = (
                                (T_SCALAR_TUPLE if isinstance(kw_d, ast.Tuple) else T_SCALAR)
                                if _is_pure_numeric_const_default(kw_d)
                                else None
                            )
                            for _, c_kw in st_self_calls:
                                if "*" in c_kw:
                                    bad_inferred_params.setdefault(st.name, set()).add(p_k)
                                    self_bad_added = True
                                    ch = True
                                    break
                                arg_t_k: str | None = None
                                has_arg = False
                                if p_k in c_kw:
                                    arg_t_k = c_kw[p_k]
                                    has_arg = True
                                elif def_k_t is not None:
                                    arg_t_k = def_k_t
                                    has_arg = True
                                if not has_arg or (arg_t_k != T_BOTTOM and (arg_t_k not in _ANY_STATIC_PARAM_TYPES or _merge_types(req_pt, arg_t_k) is None)):
                                    bad_inferred_params.setdefault(st.name, set()).add(p_k)
                                    self_bad_added = True
                                    ch = True
                                    break
                    n_ret_t: str | None = None
                    if not self_bad_added and not any(isinstance(x, (ast.Yield, ast.YieldFrom)) for x in ast.walk(st)) and _always_returns_or_raises(st.body):
                        n_rets: List[ast.AST | None] = []
                        nr_stack: List[ast.stmt] = list(st.body)
                        while nr_stack:
                            rs = nr_stack.pop()
                            if isinstance(rs, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                                continue
                            if isinstance(rs, ast.Return):
                                n_rets.append(rs.value)
                            else:
                                for rch in ast.iter_child_nodes(rs):
                                    if isinstance(rch, ast.stmt):
                                        nr_stack.append(rch)
                        if n_rets and all(rv is not None for rv in n_rets):
                            nr_ts = []
                            for rv in n_rets:
                                assert rv is not None
                                tr = n_cache.get(id(rv))
                                if tr is None and isinstance(rv, ast.Name) and rv.id not in n_pois:
                                    tr = nv_t.get(rv.id)
                                nr_ts.append(tr)
                            if all(t is not None for t in nr_ts):
                                n_cur = nr_ts[0]
                                for ot in nr_ts[1:]:
                                    n_cur = _merge_types(n_cur, ot)
                                n_ret_t = _wrap_coro_type(n_cur) if isinstance(st, ast.AsyncFunctionDef) else n_cur
                    _keep_bot_n = (
                        _allow_bot_flag
                        and n_ret_t is None
                        and not self_bad_added
                        and st.name not in ambiguous_nested_defs
                        and st.name not in closure_mutated_vars
                        and nested_fn_ret_map.get(st.name) in {T_BOTTOM, T_CORO_BOTTOM}
                        and any(
                            p_nm not in n_init and p_nm not in bad_inferred_params.get(st.name, ())
                            for p_nm in n_decl_map
                        )
                        and not any(isinstance(x, (ast.Yield, ast.YieldFrom)) for x in ast.walk(st))
                        and _always_returns_or_raises(st.body)
                    )
                    if not _keep_bot_n and nested_fn_ret_map.get(st.name) != n_ret_t:
                        nested_fn_ret_map[st.name] = n_ret_t
                        ch = True
                    continue
                if isinstance(st, ast.ClassDef):
                    cls_items: List[Tuple[ast.AST, bool, bool, bool]] = (
                        [(dec, False, False, False) for dec in st.decorator_list]
                        + [(b, False, False, False) for b in st.bases]
                        + [(kw.value, False, False, False) for kw in st.keywords]
                    )
                    if cls_items and _scan_mutators_and_calls_items(cls_items, narrowed_env, narrowed_poison):
                        ch = True
                        _sync_narrowed_from_var_types(narrowed_env, narrowed_poison, active_narrowed)
                    for cls_e, _, _, _ in cls_items:
                        _expr_type_in_env(cls_e, narrowed_env, narrowed_poison)
                    continue
                if _scan_stmt_mutators_and_calls(st, narrowed_env, narrowed_poison):
                    ch = True
                    _sync_narrowed_from_var_types(narrowed_env, narrowed_poison, active_narrowed)
                if isinstance(st, ast.Assign):
                    if (
                        len(st.targets) == 1
                        and isinstance(st.targets[0], ast.Name)
                        and isinstance(st.value, ast.Lambda)
                        and st.targets[0].id not in ambiguous_nested_defs
                        and st.targets[0].id not in closure_mutated_vars
                    ):
                        lam_nm = st.targets[0].id
                        lam_pos, lam_decl_map, lam_ann_req = _declared_param_types(st.value.args, type_var_env=type_var_env)
                        nested_fn_param_lists[lam_nm] = lam_pos
                        nested_fn_arities[lam_nm] = _fn_args_arity(st.value.args)
                        combined_req_l = dict(fn_req_map if fn_req_map is not None else required_numeric_params)
                        combined_pos_l = dict(fn_pos_map if fn_pos_map is not None else func_param_list)
                        combined_arity_l = dict(fn_arity_map if fn_arity_map is not None else func_param_arities)
                        for shadow_nm in cur_non_callable_shadows | ambiguous_nested_defs | closure_mutated_vars:
                            combined_req_l.pop(shadow_nm, None)
                            combined_arity_l.pop(shadow_nm, None)
                        for nk, nreq in nested_fn_req_params.items():
                            if nk not in ambiguous_nested_defs and nk not in closure_mutated_vars:
                                combined_req_l[nk] = nreq
                                if nk in nested_fn_param_lists:
                                    combined_pos_l[nk] = nested_fn_param_lists[nk]
                                if nk in nested_fn_arities:
                                    combined_arity_l[nk] = nested_fn_arities[nk]
                        for nk, n_ar in nested_fn_arities.items():
                            if nk not in ambiguous_nested_defs and nk not in closure_mutated_vars:
                                combined_arity_l[nk] = n_ar
                        nested_fn_req_params[lam_nm] = _extract_fn_req_params(
                            [ast.Return(value=st.value.body)],
                            st.value.args,
                            lam_ann_req,
                            extra_nested_req=combined_req_l,
                            extra_nested_pos=combined_pos_l,
                        )
                        l_init: Dict[str, str] = {}
                        for k_l, v_l in narrowed_env.items():
                            if k_l in active_narrowed and k_l in stmt_later_writes and k_l in var_types and k_l not in poisoned:
                                l_init[k_l] = var_types[k_l]
                            else:
                                l_init[k_l] = v_l
                        l_poison: Set[str] = set(narrowed_poison)
                        inferred_l = _infer_nested_call_defaults_and_args(lam_nm, st.value.args, lam_decl_map)
                        for p_nm, at in lam_decl_map.items():
                            eff_at = at if at is not None else inferred_l.get(p_nm)
                            if eff_at is not None:
                                l_init[p_nm] = eff_at
                                l_poison.discard(p_nm)
                            else:
                                l_init.pop(p_nm, None)
                                l_poison.add(p_nm)
                        combined_ret_l = dict(fn_return_map or {})
                        for shadow_nm in cur_non_callable_shadows | ambiguous_nested_defs | closure_mutated_vars:
                            combined_ret_l.pop(shadow_nm, None)
                        for nk, nv in nested_fn_ret_map.items():
                            if nv is not None and nk not in ambiguous_nested_defs and nk not in closure_mutated_vars:
                                combined_ret_l[nk] = nv
                        lam_shadow_vars = cur_non_callable_shadows | {a.arg for a in _all_function_params(st.value.args)}
                        lam_param_nms = {a.arg for a in _all_function_params(st.value.args)}
                        lam_anc: Dict[str, List[Tuple[List[str | None], Dict[str, str | None]]]] = {}
                        if ancestor_call_targets:
                            for ak in ancestor_call_targets:
                                if ak not in bound_in_scope and ak not in cur_non_callable_shadows and ak not in lam_param_nms:
                                    lam_anc[ak] = child_ancestor_recorded.setdefault(ak, [])
                        for nk in nested_def_counts:
                            if (
                                nk not in ambiguous_nested_defs
                                and nk not in closure_mutated_vars
                                and nk not in lam_param_nms
                                and nk not in _active_nested_eval
                            ):
                                lam_anc[nk] = nested_outer_call_args.setdefault(nk, [])
                        lam_self_calls: List[Tuple[List[str | None], Dict[str, str | None]]] = []
                        lam_self_nm: str | None = None
                        if lam_nm not in lam_param_nms:
                            lam_anc[lam_nm] = lam_self_calls
                            lam_self_nm = lam_nm
                        if not any(isinstance(x, (ast.Yield, ast.YieldFrom)) for x in ast.walk(st.value.body)):
                            lv_t, _, l_cache, l_pois = _compute_scope_type_info(
                                [ast.Return(value=st.value.body)],
                                initial_types=l_init,
                                fn_return_map=combined_ret_l,
                                nonlocal_poisoned=l_poison,
                                outer_nested_mut_sigs=all_scope_mut_sigs,
                                inherited_array_group=array_group_vars,
                                type_var_env=type_var_env,
                                fn_req_map=combined_req_l,
                                fn_pos_map=combined_pos_l,
                                fn_arity_map=combined_arity_l,
                                non_callable_shadow_vars=lam_shadow_vars,
                                outer_pure_ho_defs=pure_ho_callbacks_in_scope,
                                outer_callable_shadows=set(outer_callable_shadows or ()) | set(nested_def_counts.keys()),
                                unsettled_params={
                                    p_nm
                                    for p_nm in lam_decl_map
                                    if p_nm not in l_init and p_nm not in bad_inferred_params.get(lam_nm, ())
                                },
                                allow_unsettled_call_bot=_allow_bot_flag,
                                ancestor_call_targets=lam_anc,
                                current_self_name=lam_self_nm,
                                out_self_calls=lam_self_calls,
                                out_top_call_args=top_call_args_acc,
                            )
                            if lam_self_calls:
                                self_call_args_meta[lam_nm] = list(lam_self_calls)
                            lam_bad_added = False
                            if lam_self_calls and inferred_l:
                                all_l_pos = list(st.value.args.posonlyargs) + list(st.value.args.args)
                                l_def_start = len(all_l_pos) - len(st.value.args.defaults)
                                for idx_s, a_s in enumerate(all_l_pos):
                                    p_s = a_s.arg
                                    if p_s not in inferred_l:
                                        continue
                                    req_pt = inferred_l[p_s]
                                    def_s_e = st.value.args.defaults[idx_s - l_def_start] if idx_s >= l_def_start else None
                                    def_s_t = (
                                        (T_SCALAR_TUPLE if isinstance(def_s_e, ast.Tuple) else T_SCALAR)
                                        if _is_pure_numeric_const_default(def_s_e)
                                        else None
                                    )
                                    for c_pos, c_kw in lam_self_calls:
                                        if "*" in c_kw:
                                            bad_inferred_params.setdefault(lam_nm, set()).add(p_s)
                                            lam_bad_added = True
                                            ch = True
                                            break
                                        arg_t_s: str | None = None
                                        has_arg = False
                                        if idx_s < len(c_pos):
                                            arg_t_s = c_pos[idx_s]
                                            has_arg = True
                                        elif p_s in c_kw:
                                            arg_t_s = c_kw[p_s]
                                            has_arg = True
                                        elif def_s_t is not None:
                                            arg_t_s = def_s_t
                                            has_arg = True
                                        if not has_arg or (arg_t_s != T_BOTTOM and (arg_t_s not in _ANY_STATIC_PARAM_TYPES or _merge_types(req_pt, arg_t_s) is None)):
                                            bad_inferred_params.setdefault(lam_nm, set()).add(p_s)
                                            lam_bad_added = True
                                            ch = True
                                            break
                                for a_k, kw_d in zip(st.value.args.kwonlyargs, st.value.args.kw_defaults):
                                    p_k = a_k.arg
                                    if p_k not in inferred_l:
                                        continue
                                    req_pt = inferred_l[p_k]
                                    def_k_t = (
                                        (T_SCALAR_TUPLE if isinstance(kw_d, ast.Tuple) else T_SCALAR)
                                        if _is_pure_numeric_const_default(kw_d)
                                        else None
                                    )
                                    for _, c_kw in lam_self_calls:
                                        if "*" in c_kw:
                                            bad_inferred_params.setdefault(lam_nm, set()).add(p_k)
                                            lam_bad_added = True
                                            ch = True
                                            break
                                        arg_t_k: str | None = None
                                        has_arg = False
                                        if p_k in c_kw:
                                            arg_t_k = c_kw[p_k]
                                            has_arg = True
                                        elif def_k_t is not None:
                                            arg_t_k = def_k_t
                                            has_arg = True
                                        if not has_arg or (arg_t_k != T_BOTTOM and (arg_t_k not in _ANY_STATIC_PARAM_TYPES or _merge_types(req_pt, arg_t_k) is None)):
                                            bad_inferred_params.setdefault(lam_nm, set()).add(p_k)
                                            lam_bad_added = True
                                            ch = True
                                            break
                            l_ret_t = None if lam_bad_added else l_cache.get(id(st.value.body))
                            if not lam_bad_added and l_ret_t is None and isinstance(st.value.body, ast.Name) and st.value.body.id not in l_pois:
                                l_ret_t = lv_t.get(st.value.body.id)
                            _keep_bot_l = (
                                _allow_bot_flag
                                and l_ret_t is None
                                and not lam_bad_added
                                and nested_fn_ret_map.get(lam_nm) in {T_BOTTOM, T_CORO_BOTTOM}
                                and any(
                                    p_nm not in l_init and p_nm not in bad_inferred_params.get(lam_nm, ())
                                    for p_nm in lam_decl_map
                                )
                            )
                            if not _keep_bot_l and nested_fn_ret_map.get(lam_nm) != l_ret_t:
                                nested_fn_ret_map[lam_nm] = l_ret_t
                                ch = True
                    # Also handle tuple literal unpack `a, b = expr1, expr2` elementwise
                    if (
                        len(st.targets) == 1
                        and isinstance(st.targets[0], (ast.Tuple, ast.List))
                        and isinstance(st.value, (ast.Tuple, ast.List))
                        and len(st.targets[0].elts) == len(st.value.elts)
                        and not any(isinstance(e, ast.Starred) for e in list(st.targets[0].elts) + list(st.value.elts))
                    ):
                        for t_e, r_e in zip(st.targets[0].elts, st.value.elts):
                            _eval_target_subexprs(t_e, narrowed_env, narrowed_poison)
                            rt = _expr_type_in_env(r_e, narrowed_env, narrowed_poison)
                            if _record_target_container_kind(t_e, r_e):
                                ch = True
                            allow_p = not _has_uninit_local_ref(r_e, narrowed_env, narrowed_poison)
                            if _bind_target_from_type(t_e, rt, allow_poison=allow_p):
                                ch = True
                            if id(r_e) in array_elem_expr_ids:
                                for b_nm in _target_bound_names(t_e):
                                    if b_nm not in poisoned and b_nm not in array_group_vars:
                                        _mark_array_group(b_nm)
                                        ch = True
                            for elt in _iter_atomic_targets(t_e):
                                if isinstance(elt, (ast.Subscript, ast.Attribute)):
                                    cands_s = _atomic_target_container_names(elt)
                                    for rn in cands_s:
                                        if rn in scope_vars and not (
                                            isinstance(elt, ast.Subscript)
                                            and narrowed_env.get(rn) == T_ARRAY
                                            and rt in _NUMERIC_VALUE_TYPES
                                        ):
                                            for ra in _extract_alias_expr_names(r_e, captured_ret_map=local_cap_map):
                                                if _link_container_elem(rn, ra):
                                                    ch = True
                            if isinstance(t_e, ast.Name) and t_e.id not in poisoned:
                                c_v = _eval_const_expr(r_e, const_env=const_env)
                                if c_v is not None and assign_counts.get(t_e.id, 0) == 1 and t_e.id not in const_env:
                                    const_env[t_e.id] = c_v
                                    ch = True
                            if isinstance(t_e, ast.Name):
                                if t_e.id in poisoned:
                                    active_narrowed.discard(t_e.id)
                                    narrowed_env.pop(t_e.id, None)
                                    narrowed_poison.add(t_e.id)
                                elif rt in _NUMERIC_VALUE_TYPES or rt == T_NONE:
                                    narrowed_env[t_e.id] = rt
                                    narrowed_poison.discard(t_e.id)
                                    if var_types.get(t_e.id) != rt:
                                        active_narrowed.add(t_e.id)
                                    else:
                                        active_narrowed.discard(t_e.id)
                                else:
                                    _invalidate_narrowed({t_e.id})
                            else:
                                _invalidate_narrowed(_target_bound_names(t_e))
                            _invalidate_narrowed(_own_scope_written_names_expr(r_e))
                    else:
                        rt = _expr_type_in_env(st.value, narrowed_env, narrowed_poison)
                        allow_p = not _has_uninit_local_ref(st.value, narrowed_env, narrowed_poison)
                        for tgt in st.targets:
                            _eval_target_subexprs(tgt, narrowed_env, narrowed_poison)
                            if _record_target_container_kind(tgt, st.value):
                                ch = True
                            if _bind_target_from_type(tgt, rt, allow_poison=allow_p):
                                ch = True
                            if id(st.value) in array_elem_expr_ids and isinstance(tgt, ast.Name):
                                if tgt.id not in poisoned and tgt.id not in array_group_vars:
                                    _mark_array_group(tgt.id)
                                    ch = True
                            elif id(st.value) in array_elem_expr_ids and isinstance(tgt, (ast.Tuple, ast.List)):
                                for b_nm in _target_bound_names(tgt):
                                    if b_nm not in poisoned and b_nm not in array_group_vars:
                                        _mark_array_group(b_nm)
                                        ch = True
                            for elt in _iter_atomic_targets(tgt):
                                if isinstance(elt, (ast.Subscript, ast.Attribute)):
                                    cands_s = _atomic_target_container_names(elt)
                                    for rn in cands_s:
                                        if rn in scope_vars and not (
                                            isinstance(elt, ast.Subscript)
                                            and narrowed_env.get(rn) == T_ARRAY
                                            and rt in _NUMERIC_VALUE_TYPES
                                        ):
                                            for ra in _extract_alias_expr_names(st.value, captured_ret_map=local_cap_map):
                                                if _link_container_elem(rn, ra):
                                                    ch = True
                            if isinstance(tgt, ast.Name) and tgt.id not in poisoned:
                                c_v = _eval_const_expr(st.value, const_env=const_env)
                                if c_v is not None and assign_counts.get(tgt.id, 0) == 1 and tgt.id not in const_env:
                                    const_env[tgt.id] = c_v
                                    ch = True
                        if len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and not isinstance(st.value, ast.Lambda):
                            tgt_nm_a = st.targets[0].id
                            if tgt_nm_a in poisoned:
                                active_narrowed.discard(tgt_nm_a)
                                narrowed_env.pop(tgt_nm_a, None)
                                narrowed_poison.add(tgt_nm_a)
                            elif rt in _NUMERIC_VALUE_TYPES or rt == T_NONE:
                                narrowed_env[tgt_nm_a] = rt
                                narrowed_poison.discard(tgt_nm_a)
                                if var_types.get(tgt_nm_a) != rt:
                                    active_narrowed.add(tgt_nm_a)
                                else:
                                    active_narrowed.discard(tgt_nm_a)
                            else:
                                _invalidate_narrowed({tgt_nm_a})
                        else:
                            for tgt_i in st.targets:
                                _invalidate_narrowed(_target_bound_names(tgt_i))
                        _invalidate_narrowed(_own_scope_written_names_expr(st.value))
                elif isinstance(st, ast.AnnAssign):
                    _eval_target_subexprs(st.target, narrowed_env, narrowed_poison)
                    rt = (
                        _expr_type_in_env(st.value, narrowed_env, narrowed_poison)
                        if st.value is not None
                        else None
                    )
                    if _record_target_container_kind(st.target, st.value):
                        ch = True
                    if st.value is not None:
                        allow_p = not _has_uninit_local_ref(st.value, narrowed_env, narrowed_poison)
                        if _bind_target_from_type(st.target, rt, allow_poison=allow_p):
                            ch = True
                        if id(st.value) in array_elem_expr_ids:
                            for b_nm in _target_bound_names(st.target):
                                if b_nm not in poisoned and b_nm not in array_group_vars:
                                    _mark_array_group(b_nm)
                                    ch = True
                        for elt in _iter_atomic_targets(st.target):
                            if isinstance(elt, (ast.Subscript, ast.Attribute)):
                                cands_s = _atomic_target_container_names(elt)
                                for rn in cands_s:
                                    if rn in scope_vars and not (
                                        isinstance(elt, ast.Subscript)
                                        and narrowed_env.get(rn) == T_ARRAY
                                        and rt in _NUMERIC_VALUE_TYPES
                                    ):
                                        for ra in _extract_alias_expr_names(st.value, captured_ret_map=local_cap_map):
                                            if _link_container_elem(rn, ra):
                                                ch = True
                        if isinstance(st.target, ast.Name) and st.target.id not in poisoned:
                            c_v = _eval_const_expr(st.value, const_env=const_env)
                            if c_v is not None and assign_counts.get(st.target.id, 0) == 1 and st.target.id not in const_env:
                                const_env[st.target.id] = c_v
                                ch = True
                    if st.value is not None and isinstance(st.target, ast.Name):
                        tgt_nm_aa = st.target.id
                        if tgt_nm_aa in poisoned:
                            active_narrowed.discard(tgt_nm_aa)
                            narrowed_env.pop(tgt_nm_aa, None)
                            narrowed_poison.add(tgt_nm_aa)
                        elif rt in _NUMERIC_VALUE_TYPES or rt == T_NONE:
                            narrowed_env[tgt_nm_aa] = rt
                            narrowed_poison.discard(tgt_nm_aa)
                            if var_types.get(tgt_nm_aa) != rt:
                                active_narrowed.add(tgt_nm_aa)
                            else:
                                active_narrowed.discard(tgt_nm_aa)
                        else:
                            _invalidate_narrowed({tgt_nm_aa})
                    else:
                        _invalidate_narrowed(_target_bound_names(st.target))
                    _invalidate_narrowed(_own_scope_written_names_expr(st.value))
                elif isinstance(st, ast.AugAssign):
                    _eval_target_subexprs(st.target, narrowed_env, narrowed_poison)
                    rt = _expr_type_in_env(st.value, narrowed_env, narrowed_poison)
                    rhs_aug_aliases = _extract_alias_expr_names(st.value, captured_ret_map=local_cap_map)
                    if isinstance(st.target, ast.Name):
                        cur_t = narrowed_env.get(st.target.id)
                        if cur_t in _NUMERIC_VALUE_TYPES and rt in _NUMERIC_VALUE_TYPES:
                            merged_aug = _merge_types(cur_t, rt)
                            if merged_aug != cur_t and _bind_var(st.target.id, merged_aug):
                                ch = True
                            if merged_aug is not None:
                                narrowed_env[st.target.id] = merged_aug
                                if var_types.get(st.target.id) != merged_aug:
                                    active_narrowed.add(st.target.id)
                                else:
                                    active_narrowed.discard(st.target.id)
                            if merged_aug == T_ARRAY and st.target.id not in array_group_vars:
                                _mark_array_group(st.target.id)
                                ch = True
                        elif (
                            (
                                cur_t in {T_SEQ, T_ARRAY_SEQ, T_EMPTY_SEQ}
                                and rt in {T_SEQ, T_ARRAY_SEQ, T_SCALAR_TUPLE, T_ARRAY_TUPLE, T_EMPTY_SEQ}
                                and isinstance(st.op, ast.Add)
                            )
                            or (
                                cur_t in {T_SEQ, T_EMPTY_SEQ}
                                and rt in {T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ}
                                and isinstance(st.op, (ast.BitOr, ast.BitAnd, ast.Sub, ast.BitXor))
                                and st.target.id in (raw_set_vars - bad_set_vars)
                                and _expr_container_kind(st.value) == "SET"
                            )
                        ):
                            if isinstance(st.op, ast.Add):
                                if cur_t == T_EMPTY_SEQ and rt == T_EMPTY_SEQ:
                                    new_aug_t = T_EMPTY_SEQ
                                elif (
                                    cur_t == T_ARRAY_SEQ
                                    or rt in {T_ARRAY_SEQ, T_ARRAY_TUPLE}
                                    or id(st.value) in array_elem_expr_ids
                                ):
                                    new_aug_t = T_ARRAY_SEQ
                                else:
                                    new_aug_t = T_SEQ
                            else:
                                new_aug_t = T_EMPTY_SEQ if (cur_t == T_EMPTY_SEQ and rt == T_EMPTY_SEQ) else T_SEQ
                            if _bind_var(st.target.id, new_aug_t):
                                ch = True
                            if new_aug_t == T_ARRAY_SEQ and _promote_seq_aliases_to_array_seq(st.target.id):
                                ch = True
                            if new_aug_t == T_ARRAY_SEQ and st.target.id not in array_group_vars:
                                _mark_array_group(st.target.id)
                                ch = True
                            if id(st.value) in array_elem_expr_ids and st.target.id not in array_group_vars:
                                _mark_array_group(st.target.id)
                                ch = True
                            for ra in rhs_aug_aliases:
                                if _link_container_elem(st.target.id, ra):
                                    ch = True
                            if _record_target_container_kind(st.target, ast.BinOp(left=st.target, op=st.op, right=st.value)):
                                ch = True
                            _invalidate_narrowed({st.target.id})
                        else:
                            _non_box_names = (
                                set(extracted_parent.keys())
                                | set(initial_types or ())
                                | set(nonlocal_poisoned or ())
                                | closure_rebound_vars
                            )
                            _known_clean_boxes = (
                                (raw_list_vars - bad_list_vars)
                                | (raw_dict_vars - bad_dict_vars)
                                | (raw_set_vars - bad_set_vars)
                            )
                            is_verified_box = (
                                st.target.id in (_known_clean_boxes - _non_box_names)
                                and not (alias_graph.get(st.target.id, set()) & set(extracted_parent.keys()))
                                and (
                                    (st.target.id in (raw_dict_vars - bad_dict_vars) and isinstance(st.op, ast.BitOr) and _expr_container_kind(st.value) == "DICT")
                                    or (st.target.id in (raw_list_vars - bad_list_vars) and isinstance(st.op, ast.Add) and _expr_container_kind(st.value) == "LIST")
                                    or (st.target.id in (raw_set_vars - bad_set_vars) and isinstance(st.op, (ast.BitOr, ast.BitAnd, ast.Sub, ast.BitXor)) and _expr_container_kind(st.value) == "SET")
                                )
                            )
                            is_mut_target = (
                                cur_t not in _NUMERIC_VALUE_TYPES
                                or st.target.id in array_group_vars
                                or st.target.id in alias_graph
                                or st.target.id in extracted_parent
                            )
                            if _poison_var_group(st.target.id, is_mutation=is_mut_target, deep_mutation=(is_mut_target and not is_verified_box)):
                                ch = True
                            if id(st.value) in array_elem_expr_ids and st.target.id not in array_group_vars:
                                _mark_array_group(st.target.id)
                                ch = True
                            for ra in rhs_aug_aliases:
                                if _link_container_elem(st.target.id, ra):
                                    ch = True
                            if _record_target_container_kind(st.target, ast.BinOp(left=st.target, op=st.op, right=st.value)):
                                ch = True
                            _invalidate_narrowed({st.target.id})
                    elif isinstance(st.target, ast.Subscript):
                        cands_aug = _atomic_target_container_names(st.target)
                        for rn in cands_aug:
                            if rn in narrowed_env and narrowed_env[rn] in {T_ARRAY, T_SEQ, T_ARRAY_SEQ}:
                                if rt == T_ARRAY and narrowed_env[rn] in {T_SEQ, T_ARRAY_SEQ}:
                                    if _bind_var(rn, T_ARRAY_SEQ):
                                        ch = True
                                    if _promote_seq_aliases_to_array_seq(rn):
                                        ch = True
                                elif rt not in _NUMERIC_VALUE_TYPES:
                                    if _poison_var_group(rn, is_mutation=True, deep_mutation=True):
                                        ch = True
                            else:
                                if _poison_var_group(rn, is_mutation=True, deep_mutation=True):
                                    ch = True
                            if rn in scope_vars and not (
                                narrowed_env.get(rn) == T_ARRAY and rt in _NUMERIC_VALUE_TYPES
                            ):
                                for ra in rhs_aug_aliases:
                                    if _link_container_elem(rn, ra):
                                        ch = True
                    elif isinstance(st.target, ast.Attribute):
                        cands_attr_aug = _atomic_target_container_names(st.target)
                        for rn in cands_attr_aug:
                            if _poison_var_group(rn, is_mutation=True, deep_mutation=True):
                                ch = True
                            if rn in scope_vars:
                                for ra in rhs_aug_aliases:
                                    if _link_container_elem(rn, ra):
                                        ch = True
                    _invalidate_narrowed(_own_scope_written_names_expr(st.value))
                elif isinstance(st, (ast.For, ast.AsyncFor)):
                    _eval_target_subexprs(st.target, narrowed_env, narrowed_poison)
                    _record_target_container_kind(st.target, None)
                    it_t = _expr_type_in_env(st.iter, narrowed_env, narrowed_poison)
                    for rn in _target_all_container_names(st.target):
                        if _poison_var_group(rn, is_mutation=True, deep_mutation=True):
                            ch = True
                    iter_aliases = _extract_alias_expr_names(st.iter, captured_ret_map=local_cap_map)
                    need_iter_alias = (
                        it_t not in {T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ, T_ZIP, T_ENUM}
                        or id(st.iter) in array_elem_expr_ids
                        or any(
                            ra in array_group_vars
                            or ra in poisoned
                            or var_types.get(ra) not in {T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ}
                            for ra in iter_aliases
                        )
                    )
                    if need_iter_alias:
                        for t_nm in _target_bound_names(st.target):
                            for ra in iter_aliases:
                                if _link_extracted(t_nm, ra):
                                    ch = True
                            if id(st.iter) in array_elem_expr_ids and t_nm not in array_group_vars:
                                _mark_array_group(t_nm)
                                ch = True
                    for elt in _iter_atomic_targets(st.target):
                        if isinstance(elt, (ast.Subscript, ast.Attribute)):
                            cands_f = _atomic_target_container_names(elt)
                            for rn in cands_f:
                                if rn in scope_vars and not (
                                    isinstance(elt, ast.Subscript)
                                    and narrowed_env.get(rn) == T_ARRAY
                                    and it_t in (_NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_EMPTY_SEQ})
                                ):
                                    for ra in iter_aliases:
                                        if _link_container_elem(rn, ra):
                                            ch = True
                    def _for_iter_elem_t(seq_t: str | None) -> str | None:
                        if seq_t in {T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ}:
                            return T_SCALAR
                        if seq_t in {T_ARRAY, T_NUM_ITER, T_ARRAY_SEQ, T_ARRAY_TUPLE}:
                            return T_ARRAY
                        if seq_t == T_SEQ_TUPLE:
                            return T_SEQ
                        return None
                    if isinstance(st.target, ast.Name):
                        elt_t = _for_iter_elem_t(it_t)
                        if _bind_var(st.target.id, elt_t):
                            ch = True
                    elif isinstance(st.target, (ast.Tuple, ast.List)) and not any(isinstance(e, ast.Starred) for e in st.target.elts):
                        if it_t == T_ZIP and isinstance(st.iter, ast.Call) and len(st.iter.args) == len(st.target.elts) and all(isinstance(e, ast.Name) for e in st.target.elts):
                            for z_arg, e_tgt in zip(st.iter.args, st.target.elts):
                                z_elt_t = _for_iter_elem_t(expr_cache.get(id(z_arg)))
                                if _bind_var(e_tgt.id, z_elt_t):
                                    ch = True
                        elif it_t == T_ENUM and len(st.target.elts) == 2 and isinstance(st.iter, ast.Call) and st.iter.args and all(isinstance(e, ast.Name) for e in st.target.elts):
                            e_elt_t = _for_iter_elem_t(expr_cache.get(id(st.iter.args[0])))
                            if _bind_var(st.target.elts[0].id, T_SCALAR):
                                ch = True
                            if _bind_var(st.target.elts[1].id, e_elt_t):
                                ch = True
                        elif it_t == T_SEQ_TUPLE and all(isinstance(e, ast.Name) for e in st.target.elts):
                            for e_tgt in st.target.elts:
                                if _bind_var(e_tgt.id, T_SCALAR):
                                    ch = True
                        else:
                            for nm in _target_bound_names(st.target):
                                if _bind_var(nm, None):
                                    ch = True
                    else:
                        for nm in _target_bound_names(st.target):
                            if _bind_var(nm, None):
                                ch = True
                    # Re-sync narrowed_env and clear any loop-written narrowed vars before walking body
                    _invalidate_narrowed(_own_scope_written_names_seq([st]))
                    _sync_narrowed_from_var_types(narrowed_env, narrowed_poison, active_narrowed)
                    loop_later = stmt_later_writes | _own_scope_written_names_seq(st.body) | _own_scope_written_names_seq(st.orelse)
                    if _walk_stmt_list(st.body, narrowed_env, narrowed_poison, active_narrowed, loop_later):
                        ch = True
                    if _walk_stmt_list(st.orelse, narrowed_env, narrowed_poison, active_narrowed, stmt_later_writes):
                        ch = True
                elif isinstance(st, ast.If):
                    _expr_type_in_env(st.test, narrowed_env, narrowed_poison)
                    _invalidate_narrowed(_own_scope_written_names_expr(st.test))
                    var_nm, is_none_chk = _is_is_none_test(st.test)
                    body_env = dict(narrowed_env)
                    body_poison = set(narrowed_poison)
                    body_narrowed = set(active_narrowed)
                    else_env = dict(narrowed_env)
                    else_poison = set(narrowed_poison)
                    else_narrowed = set(active_narrowed)
                    cur_if_t = narrowed_env.get(var_nm) if var_nm is not None else None
                    if var_nm is not None and var_nm not in poisoned:
                        if cur_if_t in {T_MAYBE_NONE, T_MAYBE_NONE_ARRAY}:
                            narrowed_if_t = T_ARRAY if cur_if_t == T_MAYBE_NONE_ARRAY else T_SCALAR
                            if not is_none_chk:
                                body_env[var_nm] = narrowed_if_t
                                body_narrowed.add(var_nm)
                                else_env[var_nm] = T_NONE
                                else_narrowed.add(var_nm)
                            else:
                                body_env[var_nm] = T_NONE
                                body_narrowed.add(var_nm)
                                else_env[var_nm] = narrowed_if_t
                                else_narrowed.add(var_nm)
                        elif cur_if_t == T_NONE:
                            if is_none_chk:
                                else_env[var_nm] = T_BOTTOM
                                else_narrowed.add(var_nm)
                            else:
                                body_env[var_nm] = T_BOTTOM
                                body_narrowed.add(var_nm)
                    b_end_env: Dict[str, str] = {}
                    b_end_pois: Set[str] = set()
                    e_end_env: Dict[str, str] = {}
                    e_end_pois: Set[str] = set()
                    if _walk_stmt_list(st.body, body_env, body_poison, body_narrowed, stmt_later_writes, out_env=b_end_env, out_poison=b_end_pois):
                        ch = True
                    if _walk_stmt_list(st.orelse, else_env, else_poison, else_narrowed, stmt_later_writes, out_env=e_end_env, out_poison=e_end_pois):
                        ch = True
                    b_exit = _always_returns_or_raises(st.body)
                    e_exit = _always_returns_or_raises(st.orelse)
                    join_vars = (
                        set(active_narrowed)
                        | ({var_nm} if var_nm is not None and cur_if_t in {T_MAYBE_NONE, T_MAYBE_NONE_ARRAY, T_NONE} else set())
                        | (_own_scope_written_names_seq([st]) & set(narrowed_env.keys()))
                    )
                    for k_j in join_vars:
                        if k_j in poisoned:
                            active_narrowed.discard(k_j)
                            narrowed_env.pop(k_j, None)
                            narrowed_poison.add(k_j)
                            continue
                        b_t = None if k_j in b_end_pois else b_end_env.get(k_j)
                        e_t = None if k_j in e_end_pois else e_end_env.get(k_j)
                        if b_exit and not e_exit:
                            j_t = e_t
                        elif e_exit and not b_exit:
                            j_t = b_t
                        else:
                            j_t = _merge_types(b_t, e_t)
                        if j_t in {T_SCALAR, T_ARRAY, T_NONE}:
                            narrowed_env[k_j] = j_t
                            narrowed_poison.discard(k_j)
                            if j_t == T_ARRAY and k_j not in array_group_vars:
                                _mark_array_group(k_j)
                            if var_types.get(k_j) != j_t:
                                active_narrowed.add(k_j)
                            else:
                                active_narrowed.discard(k_j)
                        else:
                            _invalidate_narrowed({k_j})
                elif isinstance(st, ast.While):
                    _invalidate_narrowed(_own_scope_written_names_seq([st]))
                    _sync_narrowed_from_var_types(narrowed_env, narrowed_poison, active_narrowed)
                    _expr_type_in_env(st.test, narrowed_env, narrowed_poison)
                    while_later = stmt_later_writes | _own_scope_written_names_seq([st])
                    if _walk_stmt_list(st.body, narrowed_env, narrowed_poison, active_narrowed, while_later):
                        ch = True
                    if _walk_stmt_list(st.orelse, narrowed_env, narrowed_poison, active_narrowed, stmt_later_writes):
                        ch = True
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        _expr_type_in_env(item.context_expr, narrowed_env, narrowed_poison)
                        if item.optional_vars is not None:
                            _eval_target_subexprs(item.optional_vars, narrowed_env, narrowed_poison)
                            _record_target_container_kind(item.optional_vars, None)
                            if _bind_target_from_type(item.optional_vars, None):
                                ch = True
                            ctx_aliases_w = _extract_alias_expr_names(item.context_expr, captured_ret_map=local_cap_map)
                            for elt in _iter_atomic_targets(item.optional_vars):
                                if isinstance(elt, (ast.Subscript, ast.Attribute)):
                                    cands_w = _atomic_target_container_names(elt)
                                    for rn in cands_w:
                                        if rn in scope_vars:
                                            for ra in ctx_aliases_w:
                                                if _link_container_elem(rn, ra):
                                                    ch = True
                    _invalidate_narrowed(_own_scope_written_names_seq([st]))
                    _sync_narrowed_from_var_types(narrowed_env, narrowed_poison, active_narrowed)
                    if _walk_stmt_list(st.body, narrowed_env, narrowed_poison, active_narrowed, stmt_later_writes):
                        ch = True
                elif isinstance(st, ast.Try):
                    _invalidate_narrowed(_own_scope_written_names_seq([st]))
                    _sync_narrowed_from_var_types(narrowed_env, narrowed_poison, active_narrowed)
                    if _walk_stmt_list(st.body, narrowed_env, narrowed_poison, active_narrowed, stmt_later_writes):
                        ch = True
                    for h in st.handlers:
                        if h.type is not None:
                            _expr_type_in_env(h.type, narrowed_env, narrowed_poison)
                        if h.name:
                            _record_target_container_kind(ast.Name(id=h.name, ctx=ast.Store()), None)
                        if _walk_stmt_list(h.body, narrowed_env, narrowed_poison, active_narrowed, stmt_later_writes):
                            ch = True
                    if _walk_stmt_list(st.orelse, narrowed_env, narrowed_poison, active_narrowed, stmt_later_writes):
                        ch = True
                    if _walk_stmt_list(st.finalbody, narrowed_env, narrowed_poison, active_narrowed, stmt_later_writes):
                        ch = True
                elif hasattr(ast, "TryStar") and isinstance(st, ast.TryStar):
                    _invalidate_narrowed(_own_scope_written_names_seq([st]))
                    _sync_narrowed_from_var_types(narrowed_env, narrowed_poison, active_narrowed)
                    if _walk_stmt_list(st.body, narrowed_env, narrowed_poison, active_narrowed, stmt_later_writes):
                        ch = True
                    for h in st.handlers:
                        if h.type is not None:
                            _expr_type_in_env(h.type, narrowed_env, narrowed_poison)
                        if h.name:
                            _record_target_container_kind(ast.Name(id=h.name, ctx=ast.Store()), None)
                        if _walk_stmt_list(h.body, narrowed_env, narrowed_poison, active_narrowed, stmt_later_writes):
                            ch = True
                    if _walk_stmt_list(st.orelse, narrowed_env, narrowed_poison, active_narrowed, stmt_later_writes):
                        ch = True
                    if _walk_stmt_list(st.finalbody, narrowed_env, narrowed_poison, active_narrowed, stmt_later_writes):
                        ch = True
                elif isinstance(st, ast.Match):
                    _expr_type_in_env(st.subject, narrowed_env, narrowed_poison)
                    _invalidate_narrowed(_own_scope_written_names_expr(st.subject))
                    for case in st.cases:
                        for p_nm in _collect_pattern_bound_names(case.pattern):
                            _record_target_container_kind(ast.Name(id=p_nm, ctx=ast.Store()), None)
                        _invalidate_narrowed(_collect_pattern_bound_names(case.pattern) | _own_scope_written_names_seq(case.body))
                        _sync_narrowed_from_var_types(narrowed_env, narrowed_poison, active_narrowed)
                        if case.guard is not None:
                            _expr_type_in_env(case.guard, narrowed_env, narrowed_poison)
                        if _walk_stmt_list(case.body, narrowed_env, narrowed_poison, active_narrowed, stmt_later_writes):
                            ch = True
                elif isinstance(st, ast.Delete):
                    for d_tgt in st.targets:
                        _eval_target_subexprs(d_tgt, narrowed_env, narrowed_poison)
                        _record_target_container_kind(d_tgt, None)
                        _invalidate_narrowed(_target_bound_names(d_tgt))
                elif isinstance(st, ast.TypeAlias):
                    continue
                else:
                    # Check expressions inside Expr / Return / etc.
                    # Walk direct expressions (each ast.expr evaluates all child exprs cleanly via _eval_expr_type)
                    e_stack: List[ast.AST] = [st]
                    while e_stack:
                        nd = e_stack.pop()
                        if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            continue
                        if isinstance(nd, ast.expr):
                            _expr_type_in_env(nd, narrowed_env, narrowed_poison)
                            _invalidate_narrowed(_own_scope_written_names_expr(nd))
                            continue
                        for child in ast.iter_child_nodes(nd):
                            e_stack.append(child)
                # Refresh narrowed_env from any updates to var_types / poisoned
                _sync_narrowed_from_var_types(narrowed_env, narrowed_poison, active_narrowed)
            if out_env is not None:
                out_env.clear()
                out_env.update(narrowed_env)
            if out_poison is not None:
                out_poison.clear()
                out_poison.update(narrowed_poison)
            return ch

        # Pre-seed non-generator always-returning local defs with T_BOTTOM / T_CORO_BOTTOM for self-recursion fixed point
        for d_nm, d_nd in _direct_def_nodes.items():
            if (
                isinstance(d_nd, (ast.FunctionDef, ast.AsyncFunctionDef))
                and d_nm not in ambiguous_nested_defs
                and d_nm not in closure_mutated_vars
                and not any(isinstance(x, (ast.Yield, ast.YieldFrom)) for x in ast.walk(d_nd))
                and _always_returns_or_raises(d_nd.body)
            ):
                nested_fn_ret_map[d_nm] = T_CORO_BOTTOM if isinstance(d_nd, ast.AsyncFunctionDef) else T_BOTTOM

        # Run monotone fixed point until convergence
        _total_scope_stmts = sum(
            1
            for _sb in stmts
            for _sn in ast.walk(_sb)
            if isinstance(_sn, ast.stmt)
        )
        _scope_max_iters = max(128, (len(_direct_def_nodes) + len(scope_vars) + _total_scope_stmts) * 4 + 32)
        changed = True
        iters = 0
        while changed and iters < _scope_max_iters:
            iters += 1
            nested_outer_call_args.clear()
            child_ancestor_recorded.clear()
            self_call_args_meta.clear()
            top_call_args_acc.clear()
            changed = _walk_stmt_list(stmts, dict(var_types), set(poisoned))
            if nested_outer_call_args != prev_outer_calls:
                prev_outer_calls = {k: list(v) for k, v in nested_outer_call_args.items()}
                changed = True
        if changed:
            var_types.clear()
            empty_lists.clear()
            poisoned.update(scope_vars)
            for nk in list(nested_fn_ret_map):
                nested_fn_ret_map[nk] = None
            convergence_failures.append(
                f"{current_self_name or '<scope>'}: scope type fixed-point exceeded safety ceiling (fail-closed)"
            )

        # Strip ungrounded T_BOTTOM / T_CORO_BOTTOM (e.g. non-terminating direct cycles without base case)
        _allow_bot_flag = False
        bot_cleared = False
        for nk, nv in list(nested_fn_ret_map.items()):
            if nv in {T_BOTTOM, T_CORO_BOTTOM}:
                nested_fn_ret_map[nk] = None
                bot_cleared = True
        for vk, vv in list(var_types.items()):
            if vv in {T_BOTTOM, T_CORO_BOTTOM}:
                var_types.pop(vk, None)
                bot_cleared = True
        has_unresolved_nested_def = any(
            k not in ambiguous_nested_defs
            and k not in closure_mutated_vars
            and nested_fn_ret_map.get(k) is None
            for k in nested_def_counts
        )
        has_unbound_scope_var = any(
            k not in var_types and k not in poisoned and k not in nested_def_counts
            for k in bound_in_scope
        )
        if bot_cleared or has_unresolved_nested_def or has_unbound_scope_var:
            ch_nb = True
            iters_nb = 0
            while ch_nb and iters_nb < _scope_max_iters:
                iters_nb += 1
                nested_outer_call_args.clear()
                child_ancestor_recorded.clear()
                self_call_args_meta.clear()
                top_call_args_acc.clear()
                ch_nb = _walk_stmt_list(stmts, dict(var_types), set(poisoned))
                if nested_outer_call_args != prev_outer_calls:
                    prev_outer_calls = {k: list(v) for k, v in nested_outer_call_args.items()}
                    ch_nb = True
                for nk, nv in list(nested_fn_ret_map.items()):
                    if nv in {T_BOTTOM, T_CORO_BOTTOM}:
                        nested_fn_ret_map[nk] = None
                        ch_nb = True
            if ch_nb:
                var_types.clear()
                empty_lists.clear()
                poisoned.update(scope_vars)
                for nk in list(nested_fn_ret_map):
                    nested_fn_ret_map[nk] = None
                convergence_failures.append(
                    f"{current_self_name or '<scope>'}: scope bottom-stripping fixed-point exceeded safety ceiling (fail-closed)"
                )

        # Final pass to populate expr_cache after fixed point settles
        expr_cache.clear()
        nested_outer_call_args.clear()
        child_ancestor_recorded.clear()
        self_call_args_meta.clear()
        top_call_args_acc.clear()
        _walk_stmt_list(stmts, dict(var_types), set(poisoned))
        if out_top_call_args is not None:
            for tk_c, tv_c in top_call_args_acc.items():
                if tv_c:
                    out_top_call_args.setdefault(tk_c, []).extend(tv_c)
        if ancestor_call_targets is not None:
            for ak_c, av_c in child_ancestor_recorded.items():
                if ak_c in ancestor_call_targets and av_c:
                    ancestor_call_targets[ak_c].extend(av_c)
        if out_meta is not None:
            all_calls_meta: Dict[str, List[Tuple[List[str | None], Dict[str, str | None]]]] = {
                k: list(v) for k, v in prev_outer_calls.items()
            }
            for sk, sv in self_call_args_meta.items():
                if sv:
                    all_calls_meta.setdefault(sk, []).extend(sv)
            out_meta["array_group_vars"] = array_group_vars
            out_meta["array_elem_expr_ids"] = array_elem_expr_ids
            out_meta["nested_fn_ret_map"] = nested_fn_ret_map
            out_meta["nested_fn_mut_params"] = nested_fn_mut_params
            out_meta["nested_fn_req_params"] = nested_fn_req_params
            out_meta["nested_fn_param_lists"] = nested_fn_param_lists
            out_meta["nested_fn_arities"] = nested_fn_arities
            out_meta["ambiguous_nested_defs"] = ambiguous_nested_defs
            out_meta["nested_defs_mutating_outer"] = nested_defs_mutating_outer
            out_meta["pure_ho_callbacks"] = pure_ho_callbacks_in_scope
            out_meta["all_nested_call_arg_types"] = all_calls_meta
            out_meta["closure_rebound_vars"] = closure_rebound_vars
            _non_fresh = set(initial_types or ()) | set(nonlocal_poisoned or ()) | closure_rebound_vars
            out_meta["known_list_vars"] = raw_list_vars - bad_list_vars - _non_fresh
            out_meta["known_dict_vars"] = raw_dict_vars - bad_dict_vars - _non_fresh
            out_meta["known_set_vars"] = raw_set_vars - bad_set_vars - _non_fresh
            out_meta["pure_dataclass_vars"] = raw_dc_vars - bad_dc_vars - _non_fresh
            out_meta["local_class_names"] = local_class_names
            out_meta["local_cap_map"] = local_cap_map
            out_meta["cur_non_callable_shadows"] = cur_non_callable_shadows
            out_meta["top_shadows"] = top_shadows_here
        return var_types, const_env, expr_cache, poisoned

    # Pre-seed non-exempt non-generator always-returning top-level functions with T_BOTTOM / T_CORO_BOTTOM for recursion
    for nm, fn_node in unique_top_funcs.items():
        if _is_exempt_name(nm) and nm not in tainted_funcs:
            continue
        if (
            isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and not any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(fn_node))
            and _always_returns_or_raises(fn_node.body)
        ):
            func_return_types[nm] = T_CORO_BOTTOM if isinstance(fn_node, ast.AsyncFunctionDef) else T_BOTTOM

    # Interprocedural fixed-point computation of pure numeric return types & multi-hop required numeric params
    valid_compat_alias_ids: Set[int] = set()
    if (
        len(compat_alias_entries) == 1
        and prime_free_touch_count == 1
        and len(pure_builder_defs) == 1
        and pure_builder_touch_count == 1
        and pure_builder_defs[0][0] < compat_alias_entries[0][0]
    ):
        valid_compat_alias_ids.add(compat_alias_entries[0][1])

    top_observed_param_types: Dict[str, Dict[str, str]] = {}
    bad_top_inferred_params: Dict[str, Set[str]] = {}
    _top_mod_non_fn_stmts: List[ast.stmt] = [
        st_m
        for _, st_m, _ in top_level_non_exempt
        if id(st_m) not in valid_compat_alias_ids
        and not isinstance(st_m, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]

    top_bare_refs: Set[str] = set()

    def _collect_top_bare_expr(expr: ast.AST | None, sh_b: Set[str], par_b: ast.AST | None, gp_b: ast.AST | None) -> None:
        if expr is None:
            return
        stk_b: List[Tuple[ast.AST, Set[str], ast.AST | None, ast.AST | None]] = [(expr, sh_b, par_b, gp_b)]
        while stk_b:
            nd_b, cur_sh, cur_par, cur_gp = stk_b.pop()
            if isinstance(nd_b, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inner_sh = cur_sh | _collect_own_scope_bound_names(nd_b.body) | {a.arg for a in _all_function_params(nd_b.args)}
                for dec_b in nd_b.decorator_list:
                    stk_b.append((dec_b, cur_sh, nd_b, cur_par))
                for d_b in nd_b.args.defaults:
                    stk_b.append((d_b, cur_sh, nd_b, cur_par))
                for kd_b in nd_b.args.kw_defaults:
                    if kd_b is not None:
                        stk_b.append((kd_b, cur_sh, nd_b, cur_par))
                for st_in in nd_b.body:
                    stk_b.append((st_in, inner_sh, nd_b, cur_par))
                continue
            if isinstance(nd_b, ast.ClassDef):
                inner_sh = cur_sh | _collect_own_scope_bound_names(nd_b.body)
                for dec_b in nd_b.decorator_list:
                    stk_b.append((dec_b, cur_sh, nd_b, cur_par))
                for b_b in nd_b.bases:
                    stk_b.append((b_b, cur_sh, nd_b, cur_par))
                for kw_b in nd_b.keywords:
                    stk_b.append((kw_b.value, cur_sh, kw_b, nd_b))
                for st_in in nd_b.body:
                    stk_b.append((st_in, inner_sh, nd_b, cur_par))
                continue
            if isinstance(nd_b, ast.Lambda):
                lam_sh = cur_sh | {a.arg for a in _all_function_params(nd_b.args)}
                for d_b in nd_b.args.defaults:
                    stk_b.append((d_b, cur_sh, nd_b, cur_par))
                for kd_b in nd_b.args.kw_defaults:
                    if kd_b is not None:
                        stk_b.append((kd_b, cur_sh, nd_b, cur_par))
                stk_b.append((nd_b.body, lam_sh, nd_b, cur_par))
                continue
            if isinstance(nd_b, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                comp_sh = set(cur_sh)
                for gi_b, g_b in enumerate(nd_b.generators):
                    if gi_b == 0:
                        stk_b.append((g_b.iter, cur_sh, g_b, nd_b))
                    else:
                        stk_b.append((g_b.iter, comp_sh, g_b, nd_b))
                    comp_sh.update(_target_bound_names(g_b.target))
                    stk_b.append((g_b.target, comp_sh, g_b, nd_b))
                    for if_b in g_b.ifs:
                        stk_b.append((if_b, comp_sh, g_b, nd_b))
                if isinstance(nd_b, ast.DictComp):
                    stk_b.append((nd_b.key, comp_sh, nd_b, cur_par))
                    stk_b.append((nd_b.value, comp_sh, nd_b, cur_par))
                else:
                    stk_b.append((nd_b.elt, comp_sh, nd_b, cur_par))
                continue
            if isinstance(nd_b, ast.AnnAssign):
                stk_b.append((nd_b.target, cur_sh, nd_b, cur_par))
                if nd_b.value is not None:
                    stk_b.append((nd_b.value, cur_sh, nd_b, cur_par))
                continue
            if isinstance(nd_b, ast.TypeAlias):
                continue
            if isinstance(nd_b, ast.Name) and isinstance(nd_b.ctx, ast.Load):
                if nd_b.id in unique_top_funcs and nd_b.id not in cur_sh:
                    is_direct_call = isinstance(cur_par, ast.Call) and cur_par.func is nd_b
                    is_ho_cb = (
                        (
                            isinstance(cur_par, ast.Call)
                            and isinstance(cur_par.func, ast.Name)
                            and cur_par.func.id in {"map", "filter"}
                            and cur_par.args
                            and cur_par.args[0] is nd_b
                        )
                        or (
                            isinstance(cur_par, ast.keyword)
                            and cur_par.arg == "key"
                            and cur_par.value is nd_b
                            and isinstance(cur_gp, ast.Call)
                            and (
                                (isinstance(cur_gp.func, ast.Name) and cur_gp.func.id in {"sorted", "min", "max"})
                                or (isinstance(cur_gp.func, ast.Attribute) and cur_gp.func.attr == "sort")
                            )
                        )
                    )
                    if not (is_direct_call or is_ho_cb):
                        top_bare_refs.add(nd_b.id)
                continue
            for ch_b in ast.iter_child_nodes(nd_b):
                stk_b.append((ch_b, cur_sh, nd_b, cur_par))

    for st_b in _top_mod_non_fn_stmts:
        _collect_top_bare_expr(st_b, set(), None, None)
    for fn_b_nm, fn_b_node in unique_top_funcs.items():
        if _is_exempt_name(fn_b_nm) and fn_b_nm not in tainted_funcs:
            for dec_b in fn_b_node.decorator_list:
                _collect_top_bare_expr(dec_b, set(), fn_b_node, None)
            for d_b in fn_b_node.args.defaults:
                _collect_top_bare_expr(d_b, set(), fn_b_node, None)
            for kd_b in fn_b_node.args.kw_defaults:
                if kd_b is not None:
                    _collect_top_bare_expr(kd_b, set(), fn_b_node, None)
            continue
        _collect_top_bare_expr(fn_b_node, set(), None, None)

    def _merge_top_inferred_param_ts(ts: List[str | None]) -> str | None:
        valid_inf = _NUMERIC_VALUE_TYPES | _NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}
        if not ts or any(t != T_BOTTOM and t not in valid_inf for t in ts):
            return None
        non_bot = [t for t in ts if t != T_BOTTOM and t is not None]
        if not non_bot:
            return None
        cur_mt: str | None = non_bot[0]
        for ot_mt in non_bot[1:]:
            cur_mt = _merge_static_types(cur_mt, ot_mt)
            if cur_mt is None:
                return None
        return cur_mt

    def _run_top_return_fixed_point(allow_bot_top: bool = True) -> None:
        _top_ret_max_iters = max(128, len(unique_top_funcs) * 8 + 32)
        _top_ret_iters = 0
        ret_changed = True
        while ret_changed and _top_ret_iters < _top_ret_max_iters:
            _top_ret_iters += 1
            ret_changed = False
            iter_top_calls: Dict[str, List[Tuple[List[str | None], Dict[str, str | None]]]] = {}
            iter_top_self_calls: Dict[str, List[Tuple[List[str | None], Dict[str, str | None]]]] = {}
            if _top_mod_non_fn_stmts:
                _compute_scope_type_info(
                    _top_mod_non_fn_stmts,
                    initial_types={},
                    fn_return_map=func_return_types,
                    nonlocal_poisoned=set(),
                    fn_req_map=required_numeric_params,
                    fn_pos_map=func_param_list,
                    fn_arity_map=func_param_arities,
                    out_top_call_args=iter_top_calls,
                )
            for nm, fn_node in unique_top_funcs.items():
                if _is_exempt_name(nm) and nm not in tainted_funcs:
                    continue
                obs_p = top_observed_param_types.get(nm, {})
                init_p: Dict[str, str] = {}
                for p, t in func_param_decl_types.get(nm, {}).items():
                    eff_t = obs_p[p] if p in obs_p else t
                    if eff_t is not None:
                        init_p[p] = eff_t
                unannot_p = {
                    a.arg
                    for a in _all_function_params(fn_node.args)
                    if init_p.get(a.arg) is None
                }
                nm_calls_acc: Dict[str, List[Tuple[List[str | None], Dict[str, str | None]]]] = {}
                v_types, _, expr_cache, poisoned_v = _compute_scope_type_info(
                    fn_node.body,
                    initial_types=init_p,
                    fn_return_map=func_return_types,
                    nonlocal_poisoned=unannot_p,
                    type_var_env=func_type_var_envs.get(nm),
                    fn_req_map=required_numeric_params,
                    fn_pos_map=func_param_list,
                    fn_arity_map=func_param_arities,
                    non_callable_shadow_vars={a.arg for a in _all_function_params(fn_node.args)},
                    unsettled_params=unannot_p - bad_top_inferred_params.get(nm, set()),
                    allow_unsettled_call_bot=allow_bot_top,
                    out_top_call_args=nm_calls_acc,
                )
                for c_k, c_vs in nm_calls_acc.items():
                    if c_k == nm:
                        iter_top_self_calls.setdefault(nm, []).extend(c_vs)
                    else:
                        iter_top_calls.setdefault(c_k, []).extend(c_vs)
                # Determine static return type of fn_node
                has_yield = any(
                    isinstance(n, (ast.Yield, ast.YieldFrom))
                    for n in ast.walk(fn_node)
                )
                ret_t: str | None = None
                if not has_yield and _always_returns_or_raises(fn_node.body):
                    # Collect direct return stmts in fn_node (not inside nested defs/classes)
                    ret_vals: List[ast.AST | None] = []
                    r_stack: List[ast.stmt] = list(fn_node.body)
                    while r_stack:
                        rs = r_stack.pop()
                        if isinstance(rs, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            continue
                        if isinstance(rs, ast.Return):
                            ret_vals.append(rs.value)
                        else:
                            for ch in ast.iter_child_nodes(rs):
                                if isinstance(ch, ast.stmt):
                                    r_stack.append(ch)
                    if ret_vals and all(rv is not None for rv in ret_vals):
                        r_types: List[str | None] = []
                        for rv in ret_vals:
                            assert rv is not None
                            t_r = expr_cache.get(id(rv))
                            if t_r is None and isinstance(rv, ast.Name) and rv.id not in poisoned_v:
                                t_r = v_types.get(rv.id)
                            r_types.append(t_r)
                        if all(t is not None for t in r_types):
                            cur_rt = r_types[0]
                            for ot in r_types[1:]:
                                cur_rt = _merge_static_types(cur_rt, ot)
                            ret_t = _wrap_coro_type(cur_rt) if isinstance(fn_node, ast.AsyncFunctionDef) else cur_rt
                _keep_bot_top = (
                    allow_bot_top
                    and ret_t is None
                    and func_return_types.get(nm) in {T_BOTTOM, T_CORO_BOTTOM}
                    and bool(unannot_p - bad_top_inferred_params.get(nm, set()))
                    and not has_yield
                    and _always_returns_or_raises(fn_node.body)
                )
                if not _keep_bot_top and func_return_types.get(nm) != ret_t:
                    func_return_types[nm] = ret_t
                    ret_changed = True
                if nm in unique_top_funcs:  # keep indentation block valid
                    pass

                # Propagate multi-hop required_numeric_params inside fn_node
                param_names = set(func_param_decl_types.get(nm, {}).keys())
                if param_names:
                    param_flows: Dict[str, Set[str]] = {pn: {pn} for pn in param_names}
                    param_direct: Dict[str, Set[str]] = {pn: {pn} for pn in param_names}
                    nm_decl_params = func_param_decl_types.get(nm, {})

                    def _record_top_req(a_e: ast.AST, req_t_raw: str) -> None:
                        nonlocal ret_changed
                        for pn in param_names:
                            if nm_decl_params.get(pn) is not None:
                                continue
                            eff_req: str | None = None
                            if _expr_direct_param_flow(a_e, param_direct[pn]):
                                eff_req = req_t_raw
                            elif _expr_references_any(a_e, param_flows[pn]):
                                eff_req = T_ARRAY_SEQ
                            if eff_req is None:
                                continue
                            if pn not in required_numeric_params[nm] or (
                                required_numeric_params[nm][pn] == T_ARRAY_SEQ and eff_req != T_ARRAY_SEQ
                            ):
                                required_numeric_params[nm][pn] = eff_req
                                ret_changed = True

                    _top_stmt_cnt = sum(1 for _rs in ast.walk(fn_node) if isinstance(_rs, ast.stmt))
                    _top_fl_max = max(128, (len(param_names) + _top_stmt_cnt) * 4 + 32)
                    _top_fl_iters = 0
                    fl_ch = True
                    while fl_ch and _top_fl_iters < _top_fl_max:
                        _top_fl_iters += 1
                        fl_ch = False
                        f_stack: List[ast.AST] = list(reversed(fn_node.body))
                        while f_stack:
                            sub = f_stack.pop()
                            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                                continue
                            if isinstance(sub, ast.Assign):
                                for tgt in sub.targets:
                                    for t_nm in _target_bound_names(tgt) | _target_root_names(tgt):
                                        for pn, pset in param_flows.items():
                                            if _expr_references_any(sub.value, pset) and t_nm not in pset:
                                                pset.add(t_nm)
                                                fl_ch = True
                                            if isinstance(tgt, ast.Name) and _expr_direct_param_flow(sub.value, param_direct[pn]) and t_nm not in param_direct[pn]:
                                                param_direct[pn].add(t_nm)
                                                fl_ch = True
                            elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                                for t_nm in _target_bound_names(sub.target) | _target_root_names(sub.target):
                                    for pn, pset in param_flows.items():
                                        if _expr_references_any(sub.value, pset) and t_nm not in pset:
                                            pset.add(t_nm)
                                            fl_ch = True
                                        if isinstance(sub.target, ast.Name) and _expr_direct_param_flow(sub.value, param_direct[pn]) and t_nm not in param_direct[pn]:
                                            param_direct[pn].add(t_nm)
                                            fl_ch = True
                            elif isinstance(sub, ast.AugAssign):
                                for t_nm in _target_bound_names(sub.target) | _target_root_names(sub.target):
                                    for pn, pset in param_flows.items():
                                        if _expr_references_any(sub.value, pset) and t_nm not in pset:
                                            pset.add(t_nm)
                                            fl_ch = True
                            elif isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                                t_nm = sub.target.id
                                for pn, pset in param_flows.items():
                                    if _expr_references_any(sub.value, pset) and t_nm not in pset:
                                        pset.add(t_nm)
                                        fl_ch = True
                                    if _expr_direct_param_flow(sub.value, param_direct[pn]) and t_nm not in param_direct[pn]:
                                        param_direct[pn].add(t_nm)
                                        fl_ch = True
                            elif isinstance(sub, (ast.For, ast.AsyncFor, ast.comprehension)):
                                for t_nm in _target_bound_names(sub.target) | _target_root_names(sub.target):
                                    for pn, pset in param_flows.items():
                                        if _expr_references_any(sub.iter, pset) and t_nm not in pset:
                                            pset.add(t_nm)
                                            fl_ch = True
                            elif isinstance(sub, (ast.With, ast.AsyncWith)):
                                for item in sub.items:
                                    if item.optional_vars is not None:
                                        for t_nm in _target_bound_names(item.optional_vars) | _target_root_names(item.optional_vars):
                                            for pn, pset in param_flows.items():
                                                if _expr_references_any(item.context_expr, pset) and t_nm not in pset:
                                                    pset.add(t_nm)
                                                    fl_ch = True
                            elif isinstance(sub, ast.Match):
                                for case in sub.cases:
                                    for t_nm in _collect_pattern_bound_names(case.pattern):
                                        for pn, pset in param_flows.items():
                                            if _expr_references_any(sub.subject, pset) and t_nm not in pset:
                                                pset.add(t_nm)
                                                fl_ch = True
                            elif isinstance(sub, ast.Call):
                                callee_req: Dict[str, str] | None = None
                                callee_pos: List[str] = []
                                cast_c = _is_cast_callable_expr(sub.func)
                                if cast_c is not None:
                                    req_kind = T_ARRAY_SEQ if cast_c[1] else T_SCALAR
                                    for a_e in list(sub.args) + [kw.value for kw in sub.keywords]:
                                        _record_top_req(a_e, req_kind)
                                else:
                                    lib_c = _is_library_callable_expr(sub.func)
                                    if lib_c is not None:
                                        m_p, attr_n = lib_c
                                        seq_ok = (
                                            m_p in {"numpy", "numpy.linalg"}
                                            or (m_p == "numpy.polynomial.legendre" and attr_n in {"legval", "legder", "legint"})
                                            or (m_p in {"mpmath", "mpmath.mp", "mpmath.iv"} and attr_n in {"matrix", "zeros", "eye", "lu_solve", "fsum", "fprod", "fdot"})
                                        )
                                        req_kind = T_ARRAY_SEQ if seq_ok else T_SCALAR
                                        for a_e in list(sub.args) + [kw.value for kw in sub.keywords if kw.arg != "dtype"]:
                                            _record_top_req(a_e, req_kind)
                                    elif isinstance(sub.func, ast.Attribute) and sub.func.attr == "astype":
                                        _record_top_req(sub.func.value, T_ARRAY)
                                    elif isinstance(sub.func, ast.Name) and sub.func.id in {"abs", "round", "pow"} and sub.func.id not in param_names:
                                        for a_e in sub.args:
                                            _record_top_req(a_e, T_SCALAR)
                                    elif isinstance(sub.func, ast.Name) and sub.func.id in required_numeric_params:
                                        callee_req = required_numeric_params[sub.func.id]
                                        callee_pos = func_param_list.get(sub.func.id, [])
                                        for a_idx, a_e in enumerate(sub.args):
                                            if a_idx < len(callee_pos) and callee_pos[a_idx] in callee_req:
                                                _record_top_req(a_e, callee_req[callee_pos[a_idx]])
                                        for kw in sub.keywords:
                                            if kw.arg and kw.arg in callee_req:
                                                _record_top_req(kw.value, callee_req[kw.arg])
                            f_stack.extend(reversed(list(ast.iter_child_nodes(sub))))
                    if fl_ch:
                        for pn in param_names:
                            required_numeric_params[nm].setdefault(pn, T_SCALAR)
                        convergence_failures.append(
                            f"{nm}: parameter requirement flow exceeded safety ceiling (fail-closed)"
                        )
            for callee_nm, calls_list in iter_top_calls.items():
                callee_fn = unique_top_funcs.get(callee_nm)
                if callee_fn is None:
                    continue
                callee_decl = func_param_decl_types.get(callee_nm, {})
                callee_pos = func_param_list.get(callee_nm, [])
                obs_map = top_observed_param_types.setdefault(callee_nm, {})
                self_calls_list = iter_top_self_calls.get(callee_nm, [])
                all_raw_top_calls = list(calls_list) + self_calls_list
                has_star_top = any("*" in kw_ts for _, kw_ts in all_raw_top_calls)
                bad_top_ps = bad_top_inferred_params.setdefault(callee_nm, set())

                pos_a_top = list(callee_fn.args.posonlyargs) + list(callee_fn.args.args)
                def_start_top = len(pos_a_top) - len(callee_fn.args.defaults)
                for idx_t, arg_n_t in enumerate(pos_a_top):
                    p_nm = arg_n_t.arg
                    decl_t = callee_decl.get(p_nm)
                    if decl_t is not None:
                        cur_pt: Optional[str] = obs_map[p_nm] if p_nm in obs_map else decl_t
                        for pos_ts, kw_ts in all_raw_top_calls:
                            if cur_pt is None:
                                break
                            if idx_t < len(pos_ts):
                                cur_pt = _widen_param_type_from_arg(cur_pt, pos_ts[idx_t])
                            elif p_nm in kw_ts:
                                cur_pt = _widen_param_type_from_arg(cur_pt, kw_ts[p_nm])
                        cur_obs = obs_map[p_nm] if p_nm in obs_map else decl_t
                        if cur_pt != cur_obs and (p_nm in obs_map or cur_pt != decl_t):
                            obs_map[p_nm] = cur_pt
                            ret_changed = True
                        continue
                    if p_nm in bad_top_ps or callee_nm in top_bare_refs or has_star_top or not calls_list:
                        if p_nm in obs_map:
                            obs_map.pop(p_nm, None)
                            bad_top_ps.add(p_nm)
                            ret_changed = True
                        continue
                    def_e_t = callee_fn.args.defaults[idx_t - def_start_top] if idx_t >= def_start_top else None
                    if def_e_t is not None and not _is_pure_numeric_const_default(def_e_t):
                        if p_nm in obs_map:
                            obs_map.pop(p_nm, None)
                            bad_top_ps.add(p_nm)
                            ret_changed = True
                        continue
                    def_t_top: str | None = (
                        (T_SCALAR_TUPLE if isinstance(def_e_t, ast.Tuple) else T_SCALAR)
                        if _is_pure_numeric_const_default(def_e_t)
                        else None
                    )
                    col_ts_t: List[str | None] = []
                    ok_all_t = True
                    for pos_ts, kw_ts in calls_list:
                        if idx_t < len(pos_ts):
                            col_ts_t.append(pos_ts[idx_t])
                        elif p_nm in kw_ts:
                            col_ts_t.append(kw_ts[p_nm])
                        elif def_t_top is not None:
                            col_ts_t.append(def_t_top)
                        else:
                            ok_all_t = False
                            break
                    merged_t = _merge_top_inferred_param_ts(col_ts_t) if ok_all_t else None
                    if merged_t is not None and self_calls_list:
                        for pos_ts, kw_ts in self_calls_list:
                            s_has = False
                            s_at: str | None = None
                            if idx_t < len(pos_ts):
                                s_at = pos_ts[idx_t]
                                s_has = True
                            elif p_nm in kw_ts:
                                s_at = kw_ts[p_nm]
                                s_has = True
                            elif def_t_top is not None:
                                s_at = def_t_top
                                s_has = True
                            if not s_has or (s_at != T_BOTTOM and _merge_top_inferred_param_ts([merged_t, s_at]) is None):
                                merged_t = None
                                break
                            if s_at not in {None, T_BOTTOM}:
                                merged_t = _merge_top_inferred_param_ts([merged_t, s_at])
                    if merged_t is None:
                        if p_nm in obs_map:
                            obs_map.pop(p_nm, None)
                            if not ok_all_t or not any(t is None for t in col_ts_t):
                                bad_top_ps.add(p_nm)
                            ret_changed = True
                    elif obs_map.get(p_nm) != merged_t:
                        w_inf = _merge_static_types(obs_map[p_nm], merged_t) if p_nm in obs_map else merged_t
                        if w_inf is None:
                            obs_map.pop(p_nm, None)
                            bad_top_ps.add(p_nm)
                            ret_changed = True
                        elif obs_map.get(p_nm) != w_inf:
                            obs_map[p_nm] = w_inf
                            ret_changed = True

                for arg_n_t, kw_def_t in zip(callee_fn.args.kwonlyargs, callee_fn.args.kw_defaults):
                    p_nm = arg_n_t.arg
                    decl_t = callee_decl.get(p_nm)
                    if decl_t is not None:
                        cur_pt_kw: Optional[str] = obs_map[p_nm] if p_nm in obs_map else decl_t
                        for _, kw_ts in all_raw_top_calls:
                            if cur_pt_kw is None:
                                break
                            if p_nm in kw_ts:
                                cur_pt_kw = _widen_param_type_from_arg(cur_pt_kw, kw_ts[p_nm])
                        cur_obs_kw = obs_map[p_nm] if p_nm in obs_map else decl_t
                        if cur_pt_kw != cur_obs_kw and (p_nm in obs_map or cur_pt_kw != decl_t):
                            obs_map[p_nm] = cur_pt_kw
                            ret_changed = True
                        continue
                    if p_nm in bad_top_ps or callee_nm in top_bare_refs or has_star_top or not calls_list:
                        if p_nm in obs_map:
                            obs_map.pop(p_nm, None)
                            bad_top_ps.add(p_nm)
                            ret_changed = True
                        continue
                    if kw_def_t is not None and not _is_pure_numeric_const_default(kw_def_t):
                        if p_nm in obs_map:
                            obs_map.pop(p_nm, None)
                            bad_top_ps.add(p_nm)
                            ret_changed = True
                        continue
                    def_t_top = (
                        (T_SCALAR_TUPLE if isinstance(kw_def_t, ast.Tuple) else T_SCALAR)
                        if _is_pure_numeric_const_default(kw_def_t)
                        else None
                    )
                    col_ts_t = []
                    ok_all_t = True
                    for _, kw_ts in calls_list:
                        if p_nm in kw_ts:
                            col_ts_t.append(kw_ts[p_nm])
                        elif def_t_top is not None:
                            col_ts_t.append(def_t_top)
                        else:
                            ok_all_t = False
                            break
                    merged_t = _merge_top_inferred_param_ts(col_ts_t) if ok_all_t else None
                    if merged_t is not None and self_calls_list:
                        for _, kw_ts in self_calls_list:
                            s_has = False
                            s_at = None
                            if p_nm in kw_ts:
                                s_at = kw_ts[p_nm]
                                s_has = True
                            elif def_t_top is not None:
                                s_at = def_t_top
                                s_has = True
                            if not s_has or (s_at != T_BOTTOM and _merge_top_inferred_param_ts([merged_t, s_at]) is None):
                                merged_t = None
                                break
                            if s_at not in {None, T_BOTTOM}:
                                merged_t = _merge_top_inferred_param_ts([merged_t, s_at])
                    if merged_t is None:
                        if p_nm in obs_map:
                            obs_map.pop(p_nm, None)
                            if not ok_all_t or not any(t is None for t in col_ts_t):
                                bad_top_ps.add(p_nm)
                            ret_changed = True
                    elif obs_map.get(p_nm) != merged_t:
                        w_inf = _merge_static_types(obs_map[p_nm], merged_t) if p_nm in obs_map else merged_t
                        if w_inf is None:
                            obs_map.pop(p_nm, None)
                            bad_top_ps.add(p_nm)
                            ret_changed = True
                        elif obs_map.get(p_nm) != w_inf:
                            obs_map[p_nm] = w_inf
                            ret_changed = True
        if ret_changed:
            for fn_k in list(func_return_types):
                func_return_types[fn_k] = None
            convergence_failures.append(
                "<module>: top-level return type fixed-point exceeded safety ceiling (fail-closed)"
            )

    _run_top_return_fixed_point(allow_bot_top=True)
    _cleared_top_bot = False
    for fn_k, fn_v in list(func_return_types.items()):
        if fn_v in {T_BOTTOM, T_CORO_BOTTOM}:
            func_return_types[fn_k] = None
            _cleared_top_bot = True
    if _cleared_top_bot:
        _run_top_return_fixed_point(allow_bot_top=False)
        for fn_k, fn_v in list(func_return_types.items()):
            if fn_v in {T_BOTTOM, T_CORO_BOTTOM}:
                func_return_types[fn_k] = None

    # ------------------------------------------------------------------------
    # Recursive Per-Scope Validation (Strict Lexical Isolation!)
    # ------------------------------------------------------------------------

    def _check_ident_token(scope: str, label: str, ident: str) -> None:
        low = ident.lower()
        for part in [low, *(p for p in low.split(".") if p)]:
            for bad in FORBIDDEN_IDENT_SUBSTRINGS:
                if bad in part:
                    violations.append(f"{scope}: forbidden {label} '{ident}'")
            if part in FORBIDDEN_EXACT_LOW:
                violations.append(f"{scope}: forbidden reflection/dynamic {label} '{ident}'")

    def _check_numeric_value(scope: str, val: int | float | complex) -> None:
        candidates: List[float] = []
        if isinstance(val, complex):
            for comp in (val.real, val.imag):
                try:
                    c_f = abs(float(comp))
                    if math.isfinite(c_f):
                        candidates.append(c_f)
                except (OverflowError, ValueError):
                    pass
        else:
            if isinstance(val, int) and abs(val) > 10**15:
                return
            try:
                v_f = abs(float(val))
                if math.isfinite(v_f):
                    candidates.append(v_f)
            except (OverflowError, ValueError):
                return
        for c_val in candidates:
            for z_ref in FORBIDDEN_NUMERIC_PREFIXES:
                if abs(c_val - z_ref) < 1e-4:
                    violations.append(f"{scope}: forbidden hardcoded Riemann zero constant {c_val}")
            for s_ref, s_tol in FORBIDDEN_SPECIAL_CONSTANTS:
                if abs(c_val - s_ref) < s_tol:
                    violations.append(f"{scope}: forbidden hardcoded spectral/obstruction constant {c_val}")
            frac = c_val - int(c_val)
            for f_ref in FORBIDDEN_FRAC_PARTS:
                if abs(frac - f_ref) < 1e-4:
                    violations.append(f"{scope}: forbidden Riemann zero fractional constant {c_val}")

    def _check_string_value(scope: str, val: str) -> None:
        if len(val) > MAX_CLEAN_STRING_LEN:
            violations.append(f"{scope}: oversized >{MAX_CLEAN_STRING_LEN}-char string literal is forbidden")
        s_low = val.lower()
        s_compact = s_low.replace("_", "")
        for bad in FORBIDDEN_STRING_FRAGMENTS:
            if bad in s_low or bad in s_compact:
                violations.append(f"{scope}: forbidden string literal '{val[:40]}'")
        if s_low.strip() in FORBIDDEN_EXACT_STRINGS or s_compact.strip() in FORBIDDEN_EXACT_STRINGS:
            violations.append(f"{scope}: forbidden dynamic token string '{val[:40]}'")
        parsed_num = _try_parse_numeric_string(val)
        if parsed_num is not None:
            _check_numeric_value(scope, parsed_num)

    visited_ast_ids: Set[int] = set()

    def _is_allowed_raise_expr(expr_node: ast.AST, parent_of: Dict[int, ast.AST]) -> bool:
        cur: ast.AST = expr_node
        if isinstance(cur, ast.JoinedStr):
            while True:
                par = parent_of.get(id(cur))
                if isinstance(par, ast.FormattedValue) and par.format_spec is cur:
                    par2 = parent_of.get(id(par))
                    if isinstance(par2, ast.JoinedStr):
                        cur = par2
                        continue
                    return False
                break
        for sub in ast.walk(cur):
            if isinstance(sub, (ast.NamedExpr, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                return False
        par = parent_of.get(id(cur))
        if isinstance(par, ast.Raise) and par.exc is cur:
            return True
        if isinstance(par, ast.Call):
            par2 = parent_of.get(id(par))
            if isinstance(par2, ast.Raise) and par2.exc is par:
                if (
                    isinstance(par.func, ast.Name)
                    and par.func.id in {
                        "ArithmeticError",
                        "AssertionError",
                        "Exception",
                        "IndexError",
                        "KeyError",
                        "RuntimeError",
                        "TypeError",
                        "ValueError",
                        "ZeroDivisionError",
                    }
                    and not par.keywords
                    and all(not isinstance(a, ast.Starred) for a in par.args)
                    and any(a is cur for a in par.args)
                ):
                    return True
        return False

    def _scan_annotation_expr(scope: str, ann_expr: ast.AST) -> None:
        """Scan type annotations strictly in module scope (forbidding calls, walrus, bare modules/submodules)."""
        for nd in ast.walk(ann_expr):
            visited_ast_ids.add(id(nd))
            if isinstance(nd, (ast.Call, ast.NamedExpr, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.JoinedStr, ast.Await, ast.Yield, ast.YieldFrom)):
                violations.append(f"{scope}: dynamic expression '{type(nd).__name__}' inside type annotation is forbidden")
            elif isinstance(nd, ast.Name):
                _check_ident_token(scope, "annotation identifier", nd.id)
                if nd.id in ast_and_path_aliases:
                    violations.append(f"{scope}: forbidden AST/Path identifier '{nd.id}' in annotation")
                if nd.id in DISALLOWED_BUILTINS:
                    violations.append(f"{scope}: disallowed builtin '{nd.id}' in annotation")
                if nd.id in top_mod_env:
                    # Must be immediate .value of ast.Attribute resolving to allowlisted non-submodule export
                    ok_mod = False
                    for par in ast.walk(ann_expr):
                        if isinstance(par, ast.Attribute) and par.value is nd:
                            ok_mod = True
                            break
                    if not ok_mod:
                        violations.append(f"{scope}: bare module reference '{nd.id}' inside type annotation is forbidden")
            elif isinstance(nd, ast.Attribute):
                _check_ident_token(scope, "annotation attribute", nd.attr)
                res = _resolve_module_attr(nd, top_mod_env)
                if res is not None:
                    mod_p, attr = res
                    allowed = ALLOWED_MODULE_ATTR_MAP.get(mod_p)
                    if allowed is None or attr not in allowed:
                        violations.append(f"{scope}: disallowed module attribute '{mod_p}.{attr}' in annotation")
                    elif (mod_p, attr) in ALLOWED_SUBMODULE_PATHS:
                        has_parent_attr = any(
                            isinstance(par, ast.Attribute) and par.value is nd
                            for par in ast.walk(ann_expr)
                        )
                        if not has_parent_attr:
                            violations.append(f"{scope}: bare submodule '{mod_p}.{attr}' in annotation is forbidden")
            elif isinstance(nd, ast.Constant):
                if isinstance(nd.value, str):
                    _check_string_value(scope, nd.value)
                elif isinstance(nd.value, bytes):
                    _check_string_value(scope, nd.value.decode("latin-1"))
                elif isinstance(nd.value, (int, float, complex)) and not isinstance(nd.value, bool):
                    _check_numeric_value(scope, nd.value)

    def _scan_scope_statements(
        scope: str,
        stmts: Sequence[ast.stmt],
        inherited_types: Dict[str, str],
        inherited_poison: Set[str],
        scope_params: Sequence[ast.arg] = (),
        param_init_types: Dict[str, str] | None = None,
        allow_direct_import: bool = False,
        is_class_scope: bool = False,
        in_function_name: str | None = None,
        inherited_callables: Dict[str, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda] | None = None,
        inherited_explicit_defs: Set[str] | None = None,
        inherited_fn_ret_map: Dict[str, str | None] | None = None,
        inherited_fn_req_params: Dict[str, Dict[str, str]] | None = None,
        inherited_fn_param_lists: Dict[str, List[str]] | None = None,
        inherited_fn_arities: Dict[str, Tuple[int, int | None, bool]] | None = None,
        inherited_fn_mut_sigs: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]] | None = None,
        inherited_defs_mutating_outer: Set[str] | None = None,
        inherited_array_group: Set[str] | None = None,
        inherited_type_var_env: Dict[str, str] | None = None,
        non_callable_shadow_vars: Set[str] | None = None,
        outer_pure_ho_defs: Set[str] | None = None,
        outer_callable_shadows: Set[str] | None = None,
        unshadowed_top_data_vars: Set[str] | None = None,
        allowed_direct_import_ids: Set[int] | None = None,
    ) -> None:
        own_bound = _collect_own_scope_bound_names(stmts)
        # Priority 1: Zero shadowing of imported modules, from-imports, builtins, str, object
        for p_arg in scope_params:
            visited_ast_ids.add(id(p_arg))
            _check_ident_token(scope, "parameter", p_arg.arg)
            if p_arg.arg in forbidden_shadow_names:
                violations.append(f"{scope}: forbidden shadowing parameter '{p_arg.arg}'")
        if allowed_direct_import_ids is not None:
            _bound_to_check = _collect_own_scope_bound_names(
                [s for s in stmts if id(s) not in allowed_direct_import_ids]
            )
        elif allow_direct_import and len(stmts) == 1 and isinstance(stmts[0], (ast.Import, ast.ImportFrom)):
            _bound_to_check = set()
        else:
            _bound_to_check = own_bound
        for nm in _bound_to_check:
            if nm in forbidden_shadow_names:
                violations.append(f"{scope}: forbidden shadowing binding '{nm}'")

        # Pre-collect local nested callables defined directly in stmts (not inside inner defs/classes)
        pre_local_callables: Set[str] = set()
        _pre_stk: List[ast.stmt] = list(stmts)
        while _pre_stk:
            _pst = _pre_stk.pop()
            if isinstance(_pst, (ast.FunctionDef, ast.AsyncFunctionDef)):
                pre_local_callables.add(_pst.name)
                continue
            if isinstance(_pst, ast.ClassDef):
                continue
            if isinstance(_pst, ast.Assign) and len(_pst.targets) == 1 and isinstance(_pst.targets[0], ast.Name) and isinstance(_pst.value, ast.Lambda):
                pre_local_callables.add(_pst.targets[0].id)
            for _ch_p in ast.iter_child_nodes(_pst):
                if isinstance(_ch_p, ast.stmt):
                    _pre_stk.append(_ch_p)

        scope_global_decls: Set[str] = set()
        scope_nonlocal_decls: Set[str] = set()
        _gn_stk: List[ast.stmt] = list(stmts)
        while _gn_stk:
            _gst = _gn_stk.pop()
            if isinstance(_gst, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(_gst, ast.Global):
                scope_global_decls.update(_gst.names)
            elif isinstance(_gst, ast.Nonlocal):
                scope_nonlocal_decls.update(_gst.names)
            for _gch in ast.iter_child_nodes(_gst):
                if isinstance(_gch, ast.stmt):
                    _gn_stk.append(_gch)

        _scope_param_names = {p.arg for p in scope_params}
        _effective_local_binds = (own_bound | _scope_param_names) - scope_global_decls - scope_nonlocal_decls
        cur_unshadowed_top_data: Set[str] = (
            (set(unshadowed_top_data_vars or ()) - _effective_local_binds)
            | ((scope_global_decls & top_data_vars) if in_function_name is not None else set())
        )
        _own_non_callable_binds = (own_bound - pre_local_callables) | _scope_param_names
        _early_shadows: Set[str] = (
            (set(non_callable_shadow_vars or ()) - pre_local_callables)
            | _own_non_callable_binds
            | ((set(inherited_types.keys()) | set(inherited_poison)) - set(inherited_callables or ()) - pre_local_callables)
        )

        # Compute THIS scope's own static type environment
        merged_init: Dict[str, str] = {}
        merged_poison: Set[str] = set()
        for k, v in inherited_types.items():
            if k not in own_bound and k not in _scope_param_names:
                merged_init[k] = v
        for p in inherited_poison:
            if p not in own_bound and p not in _scope_param_names:
                merged_poison.add(p)
        if in_function_name is not None:
            merged_poison.update(scope_global_decls & top_data_vars)
        if param_init_types:
            merged_init.update(param_init_types)
        for p_arg in scope_params:
            if not param_init_types or p_arg.arg not in param_init_types:
                merged_poison.add(p_arg.arg)

        _inherited_callees = set(inherited_callables or ())
        eff_fn_ret_map: Dict[str, str | None] = dict(func_return_types)
        for _sh in _early_shadows | pre_local_callables | _inherited_callees:
            eff_fn_ret_map.pop(_sh, None)
        if inherited_fn_ret_map:
            for _k_inh, _v_inh in inherited_fn_ret_map.items():
                if _k_inh not in (_early_shadows | pre_local_callables):
                    eff_fn_ret_map[_k_inh] = _v_inh

        eff_fn_req_map: Dict[str, Dict[str, str]] = dict(required_numeric_params)
        for _sh in _early_shadows | pre_local_callables | _inherited_callees:
            eff_fn_req_map.pop(_sh, None)
        if inherited_fn_req_params:
            for _k_inh, _v_inh in inherited_fn_req_params.items():
                if _k_inh not in (_early_shadows | pre_local_callables):
                    eff_fn_req_map[_k_inh] = _v_inh

        eff_fn_pos_map: Dict[str, List[str]] = dict(func_param_list)
        for _sh in _early_shadows | pre_local_callables | _inherited_callees:
            eff_fn_pos_map.pop(_sh, None)
        if inherited_fn_param_lists:
            for _k_inh, _v_inh in inherited_fn_param_lists.items():
                if _k_inh not in (_early_shadows | pre_local_callables):
                    eff_fn_pos_map[_k_inh] = _v_inh

        eff_fn_arity_map: Dict[str, Tuple[int, int | None, bool]] = dict(func_param_arities)
        for _sh in _early_shadows | pre_local_callables | _inherited_callees:
            eff_fn_arity_map.pop(_sh, None)
        if inherited_fn_arities:
            for _k_inh, _v_inh in inherited_fn_arities.items():
                if _k_inh not in (_early_shadows | pre_local_callables):
                    eff_fn_arity_map[_k_inh] = _v_inh

        scope_meta: Dict[str, Any] = {}
        var_types, const_env, expr_cache, poisoned_vars = _compute_scope_type_info(
            stmts,
            initial_types=merged_init,
            fn_return_map=eff_fn_ret_map,
            nonlocal_poisoned=merged_poison,
            out_meta=scope_meta,
            outer_nested_mut_sigs=inherited_fn_mut_sigs,
            inherited_array_group=inherited_array_group,
            type_var_env=inherited_type_var_env,
            fn_req_map=eff_fn_req_map,
            fn_pos_map=eff_fn_pos_map,
            fn_arity_map=eff_fn_arity_map,
            non_callable_shadow_vars=_early_shadows,
            outer_pure_ho_defs=outer_pure_ho_defs,
            outer_callable_shadows=set(_inherited_callees) | set(outer_callable_shadows or ()),
        )
        array_group_vars: Set[str] = scope_meta.get("array_group_vars", set())
        array_elem_expr_ids: Set[int] = scope_meta.get("array_elem_expr_ids", set())
        nested_fn_ret_map: Dict[str, str | None] = scope_meta.get("nested_fn_ret_map", {})
        nested_fn_mut_params: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]] = scope_meta.get("nested_fn_mut_params", {})
        nested_fn_req_params: Dict[str, Dict[str, str]] = scope_meta.get("nested_fn_req_params", {})
        nested_fn_param_lists: Dict[str, List[str]] = scope_meta.get("nested_fn_param_lists", {})
        nested_fn_arities: Dict[str, Tuple[int, int | None, bool]] = scope_meta.get("nested_fn_arities", {})
        ambiguous_nested_defs: Set[str] = scope_meta.get("ambiguous_nested_defs", set())
        nested_defs_mutating_outer: Set[str] = scope_meta.get("nested_defs_mutating_outer", set())
        pure_ho_callbacks: Set[str] = scope_meta.get("pure_ho_callbacks", set())
        known_list_vars: Set[str] = scope_meta.get("known_list_vars", set())
        known_dict_vars: Set[str] = scope_meta.get("known_dict_vars", set())
        known_set_vars: Set[str] = scope_meta.get("known_set_vars", set())
        pure_dataclass_vars: Set[str] = scope_meta.get("pure_dataclass_vars", set())
        local_class_names: Set[str] = scope_meta.get("local_class_names", set())
        local_cap_map: Dict[str, Set[str]] = scope_meta.get("local_cap_map", {})

        # Map parents ONLY within nodes belonging directly to this scope's expressions/statements
        direct_nodes: List[ast.AST] = []
        parent_of: Dict[int, ast.AST] = {}
        ann_ids: Set[int] = set()

        def _collect_direct(nd: ast.AST, parent: ast.AST | None) -> None:
            if parent is not None:
                parent_of[id(nd)] = parent
            if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                direct_nodes.append(nd)
                return
            if isinstance(nd, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                direct_nodes.append(nd)
                if isinstance(nd, ast.Lambda):
                    for d in nd.args.defaults:
                        _collect_direct(d, nd)
                    for kd in nd.args.kw_defaults:
                        if kd is not None:
                            _collect_direct(kd, nd)
                else:
                    for gi, g in enumerate(nd.generators):
                        visited_ast_ids.add(id(g))
                        parent_of[id(g)] = nd
                        if gi == 0:
                            _collect_direct(g.iter, g)
                return
            direct_nodes.append(nd)
            if isinstance(nd, ast.AnnAssign):
                for a_n in ast.walk(nd.annotation):
                    ann_ids.add(id(a_n))
                    visited_ast_ids.add(id(a_n))
                _collect_direct(nd.target, nd)
                if nd.value is not None:
                    _collect_direct(nd.value, nd)
                return
            if isinstance(nd, ast.TypeAlias):
                for tp in getattr(nd, "type_params", ()):
                    for a_n in ast.walk(tp):
                        ann_ids.add(id(a_n))
                        visited_ast_ids.add(id(a_n))
                for a_n in ast.walk(nd.value):
                    ann_ids.add(id(a_n))
                    visited_ast_ids.add(id(a_n))
                _collect_direct(nd.name, nd)
                return
            for ch in ast.iter_child_nodes(nd):
                _collect_direct(ch, nd)

        for st in stmts:
            _collect_direct(st, None)

        # Collect locally defined nested callables in THIS scope + visible inherited callables
        local_nested_callables: Dict[str, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda] = {}
        nested_calls_by_name: Dict[str, List[ast.Call]] = {}
        bare_nested_refs: Set[str] = set()

        for nd in direct_nodes:
            if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)):
                local_nested_callables[nd.name] = nd
            elif isinstance(nd, ast.Assign) and len(nd.targets) == 1 and isinstance(nd.targets[0], ast.Name) and isinstance(nd.value, ast.Lambda):
                local_nested_callables[nd.targets[0].id] = nd.value

        local_bound_all = own_bound | _scope_param_names
        visible_inherited_callables = {
            k: v for k, v in (inherited_callables or {}).items()
            if k not in local_bound_all
        }
        nested_callables: Dict[str, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda] = dict(visible_inherited_callables)
        nested_callables.update(local_nested_callables)

        local_explicit_defs: Set[str] = {
            nm for nm, cnd in local_nested_callables.items() if isinstance(cnd, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        visible_inherited_explicit = {
            k for k in (inherited_explicit_defs or ()) if k not in local_bound_all
        }
        all_explicit_nested_defs: Set[str] = visible_inherited_explicit | local_explicit_defs

        local_non_callable_shadows = _early_shadows | scope_meta.get("cur_non_callable_shadows", set())
        local_shadow_names = local_non_callable_shadows
        allowed_local_callables = (
            ALLOWED_BUILTINS
            | (
                (set(top_funcs.keys()) | pure_data_classes | allowed_from_imported_callables)
                - local_non_callable_shadows
            )
            | set(nested_callables.keys())
        )

        # Merge local and visible inherited helper metadata for call checking
        closure_rebound_vars: Set[str] = scope_meta.get("closure_rebound_vars", set())
        merged_req_params: Dict[str, Dict[str, str]] = {}
        if inherited_fn_req_params:
            for k, req_v in inherited_fn_req_params.items():
                if k in visible_inherited_callables and k not in local_nested_callables:
                    merged_req_params[k] = req_v
        merged_req_params.update(nested_fn_req_params)
        for k_bad in ambiguous_nested_defs | closure_rebound_vars:
            if k_bad in local_nested_callables:
                merged_req_params[k_bad] = {}

        merged_param_lists: Dict[str, List[str]] = {}
        if inherited_fn_param_lists:
            for k, pos_v in inherited_fn_param_lists.items():
                if k in visible_inherited_callables and k not in local_nested_callables:
                    merged_param_lists[k] = pos_v
        merged_param_lists.update(nested_fn_param_lists)
        for k_bad in ambiguous_nested_defs | closure_rebound_vars:
            if k_bad in local_nested_callables:
                merged_param_lists[k_bad] = []

        merged_arity_map: Dict[str, Tuple[int, int | None, bool]] = {}
        if inherited_fn_arities:
            for k, ar_v in inherited_fn_arities.items():
                if k in visible_inherited_callables and k not in local_nested_callables:
                    merged_arity_map[k] = ar_v
        merged_arity_map.update(nested_fn_arities)
        for k_bad in ambiguous_nested_defs | closure_rebound_vars:
            if k_bad in local_nested_callables:
                merged_arity_map.pop(k_bad, None)

        merged_ret_map_out: Dict[str, str | None] = {}
        if inherited_fn_ret_map:
            for k, rt_v in inherited_fn_ret_map.items():
                if k not in local_bound_all:
                    merged_ret_map_out[k] = rt_v
        merged_ret_map_out.update(nested_fn_ret_map)
        for k_bad in ambiguous_nested_defs | closure_rebound_vars:
            if k_bad in local_nested_callables or k_bad in nested_fn_ret_map:
                merged_ret_map_out[k_bad] = None

        merged_mut_sigs_out: Dict[str, List[Tuple[SigShape, Set[str], Set[str]]]] = {}
        if inherited_fn_mut_sigs:
            for k, ms_v in inherited_fn_mut_sigs.items():
                if k not in local_bound_all:
                    merged_mut_sigs_out[k] = ms_v
        merged_mut_sigs_out.update(nested_fn_mut_params)

        merged_defs_mutating_outer: Set[str] = {
            k for k in (inherited_defs_mutating_outer or ()) if k not in local_bound_all
        } | nested_defs_mutating_outer

        def _is_pure_nested_ho_pos(nm_nd: ast.AST, par_nd: ast.AST | None, gp_nd: ast.AST | None) -> bool:
            if not isinstance(nm_nd, ast.Name) or nm_nd.id not in pure_ho_callbacks:
                return False
            if (
                isinstance(par_nd, ast.Call)
                and isinstance(par_nd.func, ast.Name)
                and par_nd.func.id in {"map", "filter"}
                and bool(par_nd.args)
                and par_nd.args[0] is nm_nd
            ):
                return True
            if (
                isinstance(par_nd, ast.keyword)
                and par_nd.arg == "key"
                and par_nd.value is nm_nd
                and isinstance(gp_nd, ast.Call)
                and (
                    (isinstance(gp_nd.func, ast.Name) and gp_nd.func.id in {"sorted", "min", "max"})
                    or (isinstance(gp_nd.func, ast.Attribute) and gp_nd.func.attr == "sort")
                )
            ):
                return True
            return False

        for nd in direct_nodes:
            if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name) and nd.func.id in local_nested_callables:
                nested_calls_by_name.setdefault(nd.func.id, []).append(nd)
            elif isinstance(nd, ast.Name) and isinstance(nd.ctx, ast.Load) and nd.id in local_nested_callables:
                par = parent_of.get(id(nd))
                gp = parent_of.get(id(par)) if par is not None else None
                if not ((isinstance(par, ast.Call) and par.func is nd) or _is_pure_nested_ho_pos(nd, par, gp)):
                    bare_nested_refs.add(nd.id)
            elif isinstance(nd, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                # Collect non-shadowed comprehension calls and bare refs for local nested helpers
                def _scan_comp_calls(c_nd: ast.AST, sh_names: Set[str], c_par: ast.AST | None, c_gp: ast.AST | None) -> None:
                    if isinstance(c_nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                        return
                    if isinstance(c_nd, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                        new_sh = set(sh_names)
                        for g in c_nd.generators:
                            _scan_comp_calls(g.iter, new_sh, g, c_nd)
                            new_sh.update(_target_bound_names(g.target))
                            for if_e in g.ifs:
                                _scan_comp_calls(if_e, new_sh, g, c_nd)
                        if isinstance(c_nd, ast.DictComp):
                            _scan_comp_calls(c_nd.key, new_sh, c_nd, c_par)
                            _scan_comp_calls(c_nd.value, new_sh, c_nd, c_par)
                        else:
                            _scan_comp_calls(c_nd.elt, new_sh, c_nd, c_par)
                        return
                    if isinstance(c_nd, ast.Call) and isinstance(c_nd.func, ast.Name):
                        if c_nd.func.id in local_nested_callables and c_nd.func.id not in sh_names:
                            nested_calls_by_name.setdefault(c_nd.func.id, []).append(c_nd)
                    elif isinstance(c_nd, ast.Name) and isinstance(c_nd.ctx, ast.Load):
                        if c_nd.id in local_nested_callables and c_nd.id not in sh_names:
                            if not ((isinstance(c_par, ast.Call) and c_par.func is c_nd) or _is_pure_nested_ho_pos(c_nd, c_par, c_gp)):
                                bare_nested_refs.add(c_nd.id)
                    for ch_c in ast.iter_child_nodes(c_nd):
                        _scan_comp_calls(ch_c, sh_names, c_nd, c_par)

                _comp_par = parent_of.get(id(nd))
                _comp_gp = parent_of.get(id(_comp_par)) if _comp_par is not None else None
                _scan_comp_calls(nd, set(), _comp_par, _comp_gp)

        # Check child FunctionDef / Lambda bodies for bare references to local nested helpers
        for nd in direct_nodes:
            if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                def _scan_child_bare(sub_nd: ast.AST, sh_n: Set[str], s_par: ast.AST | None, s_gp: ast.AST | None) -> None:
                    if isinstance(sub_nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and sub_nd is not nd:
                        inner_sh = sh_n | {p.arg for p in _all_function_params(sub_nd.args)}
                        if isinstance(sub_nd, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            inner_sh |= _collect_own_scope_bound_names(sub_nd.body)
                            for st_b in sub_nd.body:
                                _scan_child_bare(st_b, inner_sh, sub_nd, s_par)
                        else:
                            _scan_child_bare(sub_nd.body, inner_sh, sub_nd, s_par)
                        return
                    if isinstance(sub_nd, ast.ClassDef):
                        return
                    if isinstance(sub_nd, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                        comp_sh = set(sh_n)
                        for g in sub_nd.generators:
                            _scan_child_bare(g.iter, comp_sh, g, sub_nd)
                            comp_sh.update(_target_bound_names(g.target))
                            for if_e in g.ifs:
                                _scan_child_bare(if_e, comp_sh, g, sub_nd)
                        if isinstance(sub_nd, ast.DictComp):
                            _scan_child_bare(sub_nd.key, comp_sh, sub_nd, s_par)
                            _scan_child_bare(sub_nd.value, comp_sh, sub_nd, s_par)
                        else:
                            _scan_child_bare(sub_nd.elt, comp_sh, sub_nd, s_par)
                        return
                    if isinstance(sub_nd, ast.Name) and isinstance(sub_nd.ctx, ast.Load):
                        if sub_nd.id in local_nested_callables and sub_nd.id not in sh_n:
                            if not ((isinstance(s_par, ast.Call) and s_par.func is sub_nd) or _is_pure_nested_ho_pos(sub_nd, s_par, s_gp)):
                                bare_nested_refs.add(sub_nd.id)
                    for ch_s in ast.iter_child_nodes(sub_nd):
                        _scan_child_bare(ch_s, sh_n, sub_nd, s_par)

                init_ch_sh = {p.arg for p in _all_function_params(nd.args)}
                _nd_par = parent_of.get(id(nd))
                if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    init_ch_sh |= _collect_own_scope_bound_names(nd.body)
                    for st_b in nd.body:
                        _scan_child_bare(st_b, init_ch_sh, nd, _nd_par)
                else:
                    _scan_child_bare(nd.body, init_ch_sh, nd, _nd_par)

        def _validate_ho_callback(
            cb_expr: ast.AST,
            call_label: str,
            allow_none: bool = False,
            allow_seq_cast: bool = False,
            seq_exprs: Sequence[ast.AST] = (),
            multi_scalar: bool = False,
            ret_node: ast.Call | None = None,
        ) -> None:
            if allow_none and isinstance(cb_expr, ast.Constant) and cb_expr.value is None:
                return
            cb_arg_tuples: List[List[str | None]] = []
            has_nested_seq = False
            if seq_exprs:
                seq_ts_cb = [_get_expr_static_t(se) for se in seq_exprs]
                if multi_scalar:
                    for se, st in zip(seq_exprs, seq_ts_cb):
                        el_t: str | None = (
                            T_ARRAY
                            if (
                                st in _ARRAY_BEARING_STATIC_TYPES
                                or (
                                    st != T_SEQ_TUPLE
                                    and (
                                        id(se) in array_elem_expr_ids
                                        or bool(_extract_alias_expr_names(se, captured_ret_map=local_cap_map) & array_group_vars)
                                    )
                                )
                            )
                            else st
                        )
                        if el_t in {T_SEQ, T_SCALAR_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}:
                            has_nested_seq = True
                        cb_arg_tuples.append([el_t])
                elif all(st in (_NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}) for st in seq_ts_cb):
                    one_call_ts: List[str | None] = []
                    for se, st in zip(seq_exprs, seq_ts_cb):
                        if st in _ARRAY_BEARING_STATIC_TYPES or (
                            st != T_SEQ_TUPLE
                            and (
                                id(se) in array_elem_expr_ids
                                or bool(_extract_alias_expr_names(se, captured_ret_map=local_cap_map) & array_group_vars)
                            )
                        ):
                            one_call_ts.append(T_ARRAY)
                        elif st == T_SEQ_TUPLE:
                            has_nested_seq = True
                            one_call_ts.append(T_SEQ)
                        else:
                            one_call_ts.append(T_SCALAR)
                    cb_arg_tuples.append(one_call_ts)
            if isinstance(cb_expr, ast.Name):
                cid = cb_expr.id
                if cid in local_non_callable_shadows:
                    violations.append(f"{scope}: aliased/variable callback '{cid}' in {call_label} is forbidden")
                    return
                is_ho_builtin = cid in PURE_HIGHER_ORDER_BUILTINS
                cc = _is_cast_callable_expr(cb_expr)
                is_allowed_cast = cc is not None and (allow_seq_cast or not cc[1])
                is_lib_cb = _is_pure_library_ho_callback(cb_expr)
                is_user_cb = cid in pure_ho_callbacks and cid not in merged_defs_mutating_outer
                if not (is_ho_builtin or is_allowed_cast or is_lib_cb or is_user_cb):
                    violations.append(f"{scope}: non-pure or aliased callback '{cid}' in {call_label} is forbidden")
                    return
                if cb_arg_tuples:
                    if has_nested_seq and cid not in {"len", "all", "any", "bool"} and not is_user_cb:
                        lib_cb = _is_library_callable_expr(cb_expr)
                        is_np_cb = (
                            (lib_cb is not None and lib_cb[0] == "numpy")
                            or (cid in from_origin and from_origin[cid][0] == "numpy")
                        )
                        if (
                            cid in (BUILTIN_NUMERIC_CASTS - {"bool"})
                            or cid in {"abs", "round", "pow"}
                            or (is_allowed_cast and not is_np_cb)
                            or (is_lib_cb and not is_np_cb)
                        ):
                            violations.append(
                                f"{scope}: passing incompatible element type to callback '{cid}' in {call_label} is forbidden"
                            )
                            return
                    if is_user_cb:
                        if cid in nested_callables:
                            cb_req_all, cb_pos_all, cb_ret_all, cb_ar_all = (
                                merged_req_params,
                                merged_param_lists,
                                merged_ret_map_out,
                                merged_arity_map,
                            )
                        elif cid not in local_non_callable_shadows:
                            cb_req_all, cb_pos_all, cb_ret_all, cb_ar_all = (
                                eff_fn_req_map,
                                eff_fn_pos_map,
                                eff_fn_ret_map,
                                eff_fn_arity_map,
                            )
                        else:
                            cb_req_all, cb_pos_all, cb_ret_all, cb_ar_all = {}, {}, {}, {}
                        if cb_arg_tuples and not _arity_accepts(cb_ar_all.get(cid), len(cb_arg_tuples[0])):
                            violations.append(
                                f"{scope}: passing incompatible element type or arity to callback '{cid}' in {call_label} is forbidden"
                            )
                            return
                        req_map_cb = cb_req_all.get(cid, {})
                        pos_names_cb = cb_pos_all.get(cid, [])
                        for cb_arg_ts in cb_arg_tuples:
                            for idx_c, el_c in enumerate(cb_arg_ts):
                                if idx_c < len(pos_names_cb) and pos_names_cb[idx_c] in req_map_cb:
                                    if not _arg_matches_req(el_c, req_map_cb[pos_names_cb[idx_c]], allow_bot=False):
                                        violations.append(
                                            f"{scope}: passing incompatible element type to callback '{cid}' in {call_label} is forbidden"
                                        )
                                        return
                        if cid in cb_ret_all:
                            if cb_ret_all[cid] is None:
                                violations.append(
                                    f"{scope}: passing incompatible element type to callback '{cid}' in {call_label} is forbidden"
                                )
                                return
                            if "key=" in call_label and cb_ret_all[cid] not in (_NUMERIC_VALUE_TYPES | _NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}):
                                violations.append(
                                    f"{scope}: passing incompatible element type to callback '{cid}' in {call_label} is forbidden"
                                )
                                return
                return
            if isinstance(cb_expr, ast.Attribute):
                is_lib_attr = _is_pure_library_ho_callback(cb_expr)
                cc = _is_cast_callable_expr(cb_expr)
                is_cast_attr = cc is not None and (allow_seq_cast or not cc[1])
                if not (is_lib_attr or is_cast_attr):
                    violations.append(f"{scope}: attribute callback in {call_label} is forbidden")
                    return
                if cb_arg_tuples and has_nested_seq:
                    lib_cb = _is_library_callable_expr(cb_expr)
                    is_np_attr = lib_cb is not None and lib_cb[0] == "numpy"
                    if not is_np_attr:
                        violations.append(
                            f"{scope}: passing incompatible element type to callback in {call_label} is forbidden"
                        )
                return
            if isinstance(cb_expr, ast.Lambda):
                if _has_non_immutable_default(cb_expr):
                    violations.append(f"{scope}: mutable default on callback lambda in {call_label} is forbidden")
                    return
                if any(isinstance(s, (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr)) for s in ast.walk(cb_expr)):
                    violations.append(f"{scope}: yield/await/walrus inside callback lambda in {call_label} is forbidden")
                    return
                _ho_top_sh = scope_meta.get("top_shadows", local_non_callable_shadows | set(nested_callables.keys()))
                merged_avail = _merge_sig_maps(
                    {t_nm: [t_val] for t_nm, t_val in func_mut_sigs.items() if t_nm not in _ho_top_sh},
                    merged_mut_sigs_out,
                )
                lam_any, lam_dp = _analyze_single_body_mut_set(
                    [ast.Return(value=cb_expr.body)],
                    cb_expr.args,
                    merged_avail,
                )
                if lam_any or lam_dp:
                    violations.append(f"{scope}: mutating callback lambda in {call_label} is forbidden")
                    return
                dm_l, dp_l = _direct_mutated_var_sets([ast.Return(value=cb_expr.body)])
                if dm_l or dp_l:
                    violations.append(f"{scope}: mutating callback lambda in {call_label} is forbidden")
                    return
                lam_ps = {p.arg for p in _all_function_params(cb_expr.args)}
                for sub_c in ast.walk(cb_expr.body):
                    if isinstance(sub_c, ast.Call):
                        if isinstance(sub_c.func, ast.Name):
                            fid = sub_c.func.id
                            if fid in lam_ps:
                                continue
                            if fid in ALLOWED_BUILTINS or fid in from_origin or _is_cast_callable_expr(sub_c.func) is not None:
                                continue
                            if fid in pure_ho_callbacks and fid not in merged_defs_mutating_outer:
                                continue
                            violations.append(f"{scope}: non-pure call '{fid}()' inside callback lambda in {call_label} is forbidden")
                            return
                        elif isinstance(sub_c.func, ast.Attribute):
                            if _resolve_module_attr(sub_c.func, top_mod_env) is not None:
                                continue
                            if sub_c.func.attr not in (PURE_NUMERIC_VALUE_METHODS | PURE_LIST_METHODS):
                                violations.append(f"{scope}: non-pure method '.{sub_c.func.attr}()' inside callback lambda in {call_label} is forbidden")
                                return
                        elif not isinstance(sub_c.func, ast.Lambda):
                            violations.append(f"{scope}: indirect call inside callback lambda in {call_label} is forbidden")
                            return
                lam_pos_cb = list(cb_expr.args.posonlyargs) + list(cb_expr.args.args)
                if cb_arg_tuples and (
                    cb_expr.args.vararg is not None
                    or cb_expr.args.kwarg is not None
                    or cb_expr.args.kwonlyargs
                    or len(lam_pos_cb) != len(cb_arg_tuples[0])
                ):
                    violations.append(f"{scope}: passing incompatible element type or arity to callback lambda in {call_label} is forbidden")
                    return
                if ret_node is not None and cb_arg_tuples and _get_expr_static_t(ret_node) is None:
                    violations.append(f"{scope}: passing incompatible element type to callback lambda in {call_label} is forbidden")
                    return
                if ret_node is None and cb_arg_tuples:
                    lam_bt_chk = expr_cache.get(id(cb_expr.body))
                    if lam_bt_chk not in (_NUMERIC_VALUE_TYPES | _NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}):
                        violations.append(f"{scope}: passing incompatible element type to callback lambda in {call_label} is forbidden")
                        return
                return
            violations.append(f"{scope}: dynamic/unverified callback '{type(cb_expr).__name__}' in {call_label} is forbidden")

        def _get_expr_static_t(e: ast.AST) -> str | None:
            ct = expr_cache.get(id(e))
            if ct is None and isinstance(e, ast.Name) and e.id not in poisoned_vars:
                ct = var_types.get(e.id)
            return ct

        def _is_expr_numeric(e: ast.AST) -> bool:
            return _get_expr_static_t(e) in _NUMERIC_VALUE_TYPES

        def _is_expr_numeric_or_seq(e: ast.AST) -> bool:
            valid_seq = _NUMERIC_VALUE_TYPES | _NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}
            return _get_expr_static_t(e) in valid_seq

        def _is_expr_seq_or_empty(seq_e: ast.AST) -> bool:
            if _is_expr_numeric_or_seq(seq_e):
                return True
            return _get_expr_static_t(seq_e) == T_EMPTY_SEQ

        def _is_expr_compatible(e: ast.AST, req_t: str) -> bool:
            et = _get_expr_static_t(e)
            if et == T_BOTTOM:
                return True
            if req_t in {T_SCALAR, T_ARRAY}:
                return et in _NUMERIC_VALUE_TYPES
            if req_t == T_MAYBE_NONE:
                if isinstance(e, ast.Constant) and e.value is None:
                    return True
                return et in (_NUMERIC_VALUE_TYPES | {T_MAYBE_NONE, T_NONE})
            if req_t == T_MAYBE_NONE_ARRAY:
                if isinstance(e, ast.Constant) and e.value is None:
                    return True
                return et in (_NUMERIC_VALUE_TYPES | {T_MAYBE_NONE, T_MAYBE_NONE_ARRAY, T_NONE})
            if req_t == T_SEQ:
                return et in {T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ}
            if req_t == T_ARRAY_SEQ:
                return et in {T_ARRAY, T_NUM_ITER, T_ARRAY_SEQ, T_ARRAY_TUPLE, T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ}
            if req_t == T_NUM_ITER:
                return et in {T_ARRAY, T_SEQ, T_NUM_ITER, T_SCALAR_TUPLE, T_EMPTY_SEQ}
            if req_t == T_SEQ_TUPLE:
                return et in {T_SEQ_TUPLE, T_EMPTY_SEQ}
            if req_t == T_ARRAY_TUPLE:
                return et in {T_ARRAY_TUPLE, T_EMPTY_SEQ}
            return _is_expr_seq_or_empty(e)

        def _check_cast_call(call_node: ast.Call, cast_info: Tuple[str, bool], label: str) -> None:
            cast_kind, is_seq_cast = cast_info
            if any(isinstance(a, ast.Starred) for a in call_node.args) or any(kw.arg is None for kw in call_node.keywords):
                violations.append(f"{scope}: {label}(*args/**kw) is forbidden in prime-free code")
                return
            for kw in call_node.keywords:
                if kw.arg == "dtype":
                    if not _is_valid_dtype_expr(kw.value):
                        violations.append(f"{scope}: non-numeric dtype in {label}() is forbidden")
                elif kw.arg in {"copy", "ndmin", "subok"} and is_seq_cast:
                    if not _is_expr_numeric(kw.value):
                        violations.append(f"{scope}: non-numeric keyword '{kw.arg}' in {label}()")
                else:
                    violations.append(f"{scope}: unsupported keyword '{kw.arg}' in {label}()")
            for arg_e in call_node.args:
                if cast_kind == "mp" and not is_seq_cast:
                    if isinstance(arg_e, ast.Constant) and isinstance(arg_e.value, str):
                        if not _is_valid_mp_decimal_literal_str(arg_e.value):
                            violations.append(f"{scope}: non-decimal or oversized string literal in {label}() is forbidden")
                        continue
                    if _is_expr_numeric(arg_e):
                        continue
                    violations.append(f"{scope}: {label}(<non-numeric/dynamic_expr>) is forbidden in prime-free code")
                else:
                    ok = _is_expr_numeric_or_seq(arg_e) if is_seq_cast else _is_expr_numeric(arg_e)
                    if not ok:
                        violations.append(f"{scope}: {label}(<non-numeric_expr>) is forbidden in prime-free code")

        def _check_library_call(call_node: ast.Call, mod_p: str, attr: str) -> None:
            if _is_cast_callable_expr(call_node.func) is not None:
                return
            if any(isinstance(a, ast.Starred) for a in call_node.args) or any(kw.arg is None for kw in call_node.keywords):
                violations.append(f"{scope}: {mod_p}.{attr}(*args/**kw) is forbidden in prime-free code")
                return
            if mod_p in {"mpmath", "mpmath.mp", "mpmath.iv"} and attr in {"workdps", "extradps"}:
                if call_node.keywords or len(call_node.args) != 1 or not _is_expr_numeric(call_node.args[0]):
                    violations.append(f"{scope}: invalid {mod_p}.{attr}() arguments in prime-free code")
                return
            if mod_p == "numpy" and attr == "einsum":
                if len(call_node.args) < 2:
                    violations.append(f"{scope}: np.einsum() requires subscripts string and at least one operand")
                    return
                sub_e = call_node.args[0]
                if not (
                    isinstance(sub_e, ast.Constant)
                    and isinstance(sub_e.value, str)
                    and len(sub_e.value) <= 64
                    and _EINSUM_SUBSCRIPTS_RE.match(sub_e.value)
                ):
                    violations.append(f"{scope}: invalid or non-constant subscripts in np.einsum()")
                for kw in call_node.keywords:
                    if kw.arg == "dtype":
                        if not _is_valid_dtype_expr(kw.value):
                            violations.append(f"{scope}: non-numeric dtype in np.einsum() is forbidden")
                    elif kw.arg == "optimize":
                        if not (
                            _is_expr_numeric(kw.value)
                            or (isinstance(kw.value, ast.Constant) and kw.value.value in {"greedy", "optimal"})
                        ):
                            violations.append(f"{scope}: invalid optimize= keyword in np.einsum()")
                    else:
                        violations.append(f"{scope}: unsupported keyword '{kw.arg}' in np.einsum() is forbidden")
                for arg_e in call_node.args[1:]:
                    if not _is_expr_numeric_or_seq(arg_e):
                        violations.append(f"{scope}: np.einsum(<non-numeric/unverified_expr>) is forbidden in prime-free code")
                return
            seq_ok = (
                mod_p in {"numpy", "numpy.linalg"}
                or (mod_p == "numpy.polynomial.legendre" and attr in {"legval", "legder", "legint"})
                or (
                    mod_p in {"mpmath", "mpmath.mp", "mpmath.iv"}
                    and attr in {"matrix", "zeros", "eye", "lu_solve", "fsum", "fprod", "fdot"}
                )
            )
            allowed_num_kw = {
                "compute_uv", "full_matrices", "axis", "ddof", "keepdims",
                "copy", "ndmin", "subok", "ord", "rcond", "k", "deg",
                "closed", "endpoint", "retstep", "check_finite",
                "overwrite_a", "overwrite_b",
            }
            if mod_p == "numpy" and attr in {"allclose", "isclose"}:
                allowed_num_kw = allowed_num_kw | {"atol", "rtol", "equal_nan", "a", "b"}
            for kw in call_node.keywords:
                if kw.arg == "dtype":
                    if not _is_valid_dtype_expr(kw.value):
                        violations.append(f"{scope}: non-numeric dtype in {mod_p}.{attr}() is forbidden")
                elif mod_p == "numpy.linalg" and attr == "norm" and kw.arg == "ord":
                    if not (
                        (isinstance(kw.value, ast.Constant) and (kw.value.value is None or kw.value.value in {"fro", "nuc"}))
                        or _is_expr_numeric(kw.value)
                    ):
                        violations.append(f"{scope}: non-numeric keyword '{kw.arg}' in {mod_p}.{attr}() is forbidden")
                elif kw.arg in allowed_num_kw:
                    if not (
                        (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                        or _is_expr_numeric_or_seq(kw.value)
                    ):
                        violations.append(f"{scope}: non-numeric keyword '{kw.arg}' in {mod_p}.{attr}() is forbidden")
                else:
                    violations.append(f"{scope}: unsupported keyword '{kw.arg}' in {mod_p}.{attr}() is forbidden")
            for i_a, arg_e in enumerate(call_node.args):
                if mod_p == "numpy" and attr == "linspace" and i_a == 5:
                    if not ((isinstance(arg_e, ast.Constant) and arg_e.value is None) or _is_valid_dtype_expr(arg_e)):
                        violations.append(f"{scope}: non-numeric dtype in {mod_p}.{attr}() is forbidden")
                    continue
                if mod_p == "numpy.linalg" and attr == "norm" and (
                    (i_a == 1 and isinstance(arg_e, ast.Constant) and (arg_e.value is None or arg_e.value in {"fro", "nuc"}))
                    or (i_a == 2 and isinstance(arg_e, ast.Constant) and arg_e.value is None)
                ):
                    continue
                ok = _is_expr_numeric_or_seq(arg_e) if seq_ok else _is_expr_numeric(arg_e)
                if not ok:
                    violations.append(f"{scope}: {mod_p}.{attr}(<non-numeric/unverified_expr>) is forbidden in prime-free code")

        const_fold_memo: Dict[int, Any] = {}
        for node in direct_nodes:
            visited_ast_ids.add(id(node))
            if isinstance(node, ast.Import):
                if not ((allow_direct_import and node in stmts) or (allowed_direct_import_ids is not None and id(node) in allowed_direct_import_ids)):
                    violations.append(f"{scope}: nested/conditional import is forbidden")
                for alias in node.names:
                    if alias.name not in ALLOWED_TOP_MODULES:
                        violations.append(f"{scope}: disallowed module import 'import {alias.name}'")
                    _check_ident_token(scope, "import", alias.name)
                    if alias.asname:
                        _check_ident_token(scope, "import alias", alias.asname)
                        if alias.asname in ALLOWED_BUILTINS or alias.asname in DISALLOWED_BUILTINS or alias.asname in {"str", "object"}:
                            violations.append(f"{scope}: forbidden builtin-shadowing import alias '{alias.asname}'")
            elif isinstance(node, ast.ImportFrom):
                if not ((allow_direct_import and node in stmts) or (allowed_direct_import_ids is not None and id(node) in allowed_direct_import_ids)):
                    violations.append(f"{scope}: nested/conditional import-from is forbidden")
                if node.level != 0 or not node.module:
                    violations.append(f"{scope}: relative import is forbidden")
                else:
                    if node.module not in ALLOWED_IMPORT_FROM_EXPORTS:
                        violations.append(f"{scope}: disallowed module import-from 'from {node.module} import ...'")
                    _check_ident_token(scope, "import-from module", node.module)
                    for alias in node.names:
                        if alias.name == "*":
                            violations.append(f"{scope}: wildcard import 'from {node.module} import *' is forbidden")
                        elif node.module in ALLOWED_IMPORT_FROM_EXPORTS and alias.name not in ALLOWED_IMPORT_FROM_EXPORTS[node.module]:
                            violations.append(f"{scope}: disallowed symbol 'from {node.module} import {alias.name}'")
                        _check_ident_token(scope, "imported symbol", alias.name)
                        if alias.asname:
                            _check_ident_token(scope, "imported alias", alias.asname)
                            if alias.asname in ALLOWED_BUILTINS or alias.asname in DISALLOWED_BUILTINS or alias.asname in {"str", "object"}:
                                violations.append(f"{scope}: forbidden builtin-shadowing import alias '{alias.asname}'")
            elif isinstance(node, ast.AnnAssign):
                _scan_annotation_expr(scope, node.annotation)
            elif isinstance(node, ast.TypeAlias):
                violations.append(f"{scope}: type alias statement is forbidden in prime-free code")
                _check_ident_token(scope, "type-alias", node.name.id if isinstance(node.name, ast.Name) else str(node.name))
                if "type_params" in type(node)._fields:
                    for tp in node.type_params:
                        _scan_type_param(scope, tp)
                _scan_annotation_expr(scope, node.value)
            elif isinstance(node, ast.JoinedStr):
                if not _is_allowed_raise_expr(node, parent_of):
                    violations.append(f"{scope}: f-string (JoinedStr) outside raise statement is forbidden in prime-free code")
            elif isinstance(node, ast.NamedExpr):
                violations.append(f"{scope}: walrus ':=' (NamedExpr) is forbidden in prime-free code")
            elif isinstance(node, ast.Name):
                _check_ident_token(scope, "identifier", node.id)
                if scope != "<module-import>":
                    if node.id in ast_and_path_aliases:
                        violations.append(f"{scope}: forbidden AST/Path identifier '{node.id}'")
                    if node.id in DISALLOWED_BUILTINS:
                        violations.append(f"{scope}: disallowed builtin/reflection identifier '{node.id}'")
                    if node.id in {"str", "object"} and id(node) not in ann_ids:
                        violations.append(f"{scope}: '{node.id}' is forbidden outside type annotations")
                    if in_function_name is not None and id(node) not in ann_ids and node.id in cur_unshadowed_top_data:
                        violations.append(f"{scope}: referencing mutable/module-level global '{node.id}' is forbidden in prime-free code")

                    # Priority 1: Zero bare-module reference outside direct allowlisted .attr read
                    if node.id in top_mod_env:
                        par = parent_of.get(id(node))
                        if not (isinstance(par, ast.Attribute) and par.value is node and isinstance(par.ctx, ast.Load)):
                            violations.append(f"{scope}: bare module reference '{node.id}' outside direct attribute access is forbidden")

                    # Forbid using numeric cast symbols, library callables, non-pure classes, or user callables as bare values
                    # (allowed ONLY as Call.func, in type annotations, as numpy dtype=, or verified HO callbacks)
                    par = parent_of.get(id(node))
                    is_direct_call = isinstance(par, ast.Call) and par.func is node
                    is_dtype_kw = (
                        (isinstance(par, ast.keyword) and par.arg == "dtype" and par.value is node)
                        or (
                            isinstance(par, ast.Call)
                            and isinstance(par.func, ast.Attribute)
                            and par.func.attr == "astype"
                            and par.args
                            and par.args[0] is node
                        )
                        or (
                            isinstance(par, ast.Call)
                            and _is_library_callable_expr(par.func) == ("numpy", "linspace")
                            and len(par.args) >= 6
                            and par.args[5] is node
                        )
                    )
                    is_map_arg = (
                        isinstance(par, ast.Call)
                        and isinstance(par.func, ast.Name)
                        and par.func.id in {"map", "filter"}
                        and par.args
                        and par.args[0] is node
                    )
                    is_sorted_key = (
                        isinstance(par, ast.keyword)
                        and par.arg == "key"
                        and par.value is node
                        and isinstance(parent_of.get(id(par)), ast.Call)
                        and (
                            (isinstance(parent_of[id(par)].func, ast.Name) and parent_of[id(par)].func.id in {"sorted", "min", "max"})
                            or (isinstance(parent_of[id(par)].func, ast.Attribute) and parent_of[id(par)].func.attr == "sort")
                        )
                    )
                    if isinstance(node.ctx, ast.Load) and id(node) not in ann_ids:
                        if node.id in (mutable_or_method_classes | local_class_names) and node.id not in local_non_callable_shadows:
                            violations.append(f"{scope}: bare reference to non-pure class '{node.id}' is forbidden")
                        if _is_cast_callable_expr(node) is not None:
                            if not (is_direct_call or is_dtype_kw or is_map_arg or is_sorted_key):
                                violations.append(f"{scope}: bare reference to numeric cast '{node.id}' is forbidden")
                        elif _is_library_callable_expr(node) is not None:
                            if not (is_direct_call or is_map_arg or is_sorted_key):
                                violations.append(f"{scope}: bare reference to library callable '{node.id}' is forbidden")
                        if (
                            (
                                node.id not in local_non_callable_shadows
                                and node.id in required_numeric_params
                                and required_numeric_params[node.id]
                            )
                            or (
                                node.id in nested_callables
                                and node.id in merged_req_params
                                and merged_req_params[node.id]
                            )
                        ):
                            if not (is_direct_call or ((is_map_arg or is_sorted_key) and node.id in pure_ho_callbacks)):
                                violations.append(f"{scope}: bare reference to numeric-parameter helper '{node.id}' is forbidden")
                        elif (
                            node.id in nested_callables
                            or (node.id in top_funcs and node.id not in local_non_callable_shadows and node.id not in from_origin)
                        ):
                            if not (is_direct_call or ((is_map_arg or is_sorted_key) and node.id in pure_ho_callbacks)):
                                violations.append(f"{scope}: bare reference to non-pure or aliased callable '{node.id}' is forbidden")
            elif isinstance(node, ast.Attribute):
                _check_ident_token(scope, "attribute", node.attr)
                if not isinstance(node.ctx, ast.Load) and _module_chain_parts(node.value, top_mod_env) is not None:
                    violations.append(f"{scope}: attribute mutation on imported module is forbidden")
                if node.attr in CONTAINER_MUTATOR_METHODS:
                    par_mut = parent_of.get(id(node))
                    if not (isinstance(par_mut, ast.Call) and par_mut.func is node):
                        violations.append(f"{scope}: bare reference to container mutator '.{node.attr}' outside direct call is forbidden")
                mod_res = _resolve_module_attr(node, top_mod_env)
                if mod_res is not None:
                    mod_p, attr = mod_res
                    allowed_set = ALLOWED_MODULE_ATTR_MAP.get(mod_p)
                    if allowed_set is None or attr not in allowed_set:
                        violations.append(f"{scope}: disallowed module attribute '{mod_p}.{attr}'")
                    elif (mod_p, attr) in ALLOWED_SUBMODULE_PATHS:
                        par = parent_of.get(id(node))
                        if not (isinstance(par, ast.Attribute) and par.value is node and isinstance(par.ctx, ast.Load)):
                            violations.append(f"{scope}: submodule reference '{mod_p}.{attr}' outside direct attribute access is forbidden")
                    elif _is_cast_callable_expr(node) is not None and id(node) not in ann_ids:
                        par = parent_of.get(id(node))
                        is_direct_call = isinstance(par, ast.Call) and par.func is node
                        is_dtype_kw = (
                            (isinstance(par, ast.keyword) and par.arg == "dtype" and par.value is node)
                            or (
                                isinstance(par, ast.Call)
                                and isinstance(par.func, ast.Attribute)
                                and par.func.attr == "astype"
                                and par.args
                                and par.args[0] is node
                            )
                            or (
                                isinstance(par, ast.Call)
                                and _is_library_callable_expr(par.func) == ("numpy", "linspace")
                                and len(par.args) >= 6
                                and par.args[5] is node
                            )
                        )
                        is_map_arg = (
                            isinstance(par, ast.Call)
                            and isinstance(par.func, ast.Name)
                            and par.func.id in {"map", "filter"}
                            and par.args
                            and par.args[0] is node
                        )
                        is_sorted_key = (
                            isinstance(par, ast.keyword)
                            and par.arg == "key"
                            and par.value is node
                            and isinstance(parent_of.get(id(par)), ast.Call)
                            and (
                                (isinstance(parent_of[id(par)].func, ast.Name) and parent_of[id(par)].func.id in {"sorted", "min", "max"})
                                or (isinstance(parent_of[id(par)].func, ast.Attribute) and parent_of[id(par)].func.attr == "sort")
                            )
                        )
                        if not (is_direct_call or is_dtype_kw or is_map_arg or is_sorted_key):
                            violations.append(f"{scope}: bare reference to module numeric cast '{mod_p}.{attr}' is forbidden")
                    elif _is_library_callable_expr(node) is not None and id(node) not in ann_ids:
                        par = parent_of.get(id(node))
                        is_direct_call = isinstance(par, ast.Call) and par.func is node
                        is_map_arg = (
                            isinstance(par, ast.Call)
                            and isinstance(par.func, ast.Name)
                            and par.func.id in {"map", "filter"}
                            and par.args
                            and par.args[0] is node
                        )
                        is_sorted_key = (
                            isinstance(par, ast.keyword)
                            and par.arg == "key"
                            and par.value is node
                            and isinstance(parent_of.get(id(par)), ast.Call)
                            and (
                                (isinstance(parent_of[id(par)].func, ast.Name) and parent_of[id(par)].func.id in {"sorted", "min", "max"})
                                or (isinstance(parent_of[id(par)].func, ast.Attribute) and parent_of[id(par)].func.attr == "sort")
                            )
                        )
                        if not (is_direct_call or is_map_arg or is_sorted_key):
                            violations.append(f"{scope}: bare reference to library callable '{mod_p}.{attr}' is forbidden")
                else:
                    # Priority 1: declared_class_attrs DELETED — strictly allow only ALLOWED_NONMODULE_ATTRS!
                    if node.attr not in ALLOWED_NONMODULE_ATTRS:
                        violations.append(f"{scope}: disallowed attribute '.{node.attr}'")
                    elif isinstance(node.ctx, ast.Load):
                        par_a = parent_of.get(id(node))
                        if not (isinstance(par_a, ast.Call) and par_a.func is node) and node.attr in (
                            PURE_LIST_METHODS | PURE_DICT_METHODS | PURE_SET_METHODS | {"astype", "conj", "conjugate", "copy", "reshape", "transpose", "flatten", "ravel", "clip", "dot", "tolist", "item", "min", "max", "sum", "mean", "std", "var", "prod", "argmin", "argmax", "all", "any", "is_integer"}
                        ):
                            violations.append(f"{scope}: bare reference to non-module method '.{node.attr}' outside direct call is forbidden")
            elif isinstance(node, ast.Call):
                cast_kind = _is_cast_callable_expr(node.func)
                if cast_kind is not None:
                    lbl = ast.unparse(node.func) if hasattr(ast, "unparse") else "cast"
                    _check_cast_call(node, cast_kind, lbl)
                else:
                    lib_call = _is_library_callable_expr(node.func)
                    if lib_call is not None:
                        _check_library_call(node, lib_call[0], lib_call[1])
                if isinstance(node.func, ast.Name):
                    fn_id = node.func.id
                    if fn_id in DISALLOWED_BUILTINS or fn_id in {"str", "object"}:
                        violations.append(f"{scope}: disallowed builtin call '{fn_id}()'")
                    elif fn_id not in allowed_local_callables:
                        violations.append(f"{scope}: unallowlisted call '{fn_id}()'")

                    # Higher-order map / filter / sorted / min / max static numeric verification + callback validation
                    if fn_id == "map":
                        if any(isinstance(a, ast.Starred) for a in node.args) or node.keywords or len(node.args) < 2:
                            violations.append(f"{scope}: invalid or non-numeric map() call")
                        else:
                            _validate_ho_callback(
                                node.args[0],
                                "map()",
                                allow_none=False,
                                allow_seq_cast=False,
                                seq_exprs=node.args[1:],
                                ret_node=node,
                            )
                            if not all(_is_expr_seq_or_empty(it_e) for it_e in node.args[1:]):
                                violations.append(f"{scope}: map(<fn>, <non-numeric_seq>) is forbidden")
                    elif fn_id == "filter":
                        if any(isinstance(a, ast.Starred) for a in node.args) or node.keywords or len(node.args) != 2:
                            violations.append(f"{scope}: invalid or non-numeric filter() call")
                        else:
                            _validate_ho_callback(
                                node.args[0],
                                "filter()",
                                allow_none=True,
                                allow_seq_cast=False,
                                seq_exprs=[node.args[1]],
                                ret_node=node,
                            )
                            if not _is_expr_seq_or_empty(node.args[1]):
                                violations.append(f"{scope}: filter(<fn>, <non-numeric_seq>) is forbidden")
                    elif fn_id == "sum":
                        if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg != "start" for kw in node.keywords) or not (1 <= len(node.args) <= 2):
                            violations.append(f"{scope}: invalid sum() arguments in prime-free code")
                        else:
                            ok_sum_start = len(node.args) < 2 or _is_expr_numeric(node.args[1])
                            for kw in node.keywords:
                                if kw.arg == "start" and not _is_expr_numeric(kw.value):
                                    ok_sum_start = False
                            if not _is_expr_seq_or_empty(node.args[0]) or not ok_sum_start:
                                violations.append(f"{scope}: sum(<non-numeric_seq>) is forbidden")
                    elif fn_id == "next":
                        _valid_next_iters = _NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ, T_ZIP, T_ENUM}
                        if (
                            any(isinstance(a, ast.Starred) for a in node.args)
                            or node.keywords
                            or not (1 <= len(node.args) <= 2)
                            or _get_expr_static_t(node.args[0]) not in _valid_next_iters
                            or (len(node.args) == 2 and not _is_expr_numeric_or_seq(node.args[1]))
                        ):
                            violations.append(f"{scope}: next(<non-numeric_iterable>) is forbidden")
                    elif fn_id == "iter":
                        _valid_iter_args = _NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ, T_ZIP, T_ENUM}
                        if (
                            any(isinstance(a, ast.Starred) for a in node.args)
                            or node.keywords
                            or len(node.args) != 1
                            or _get_expr_static_t(node.args[0]) not in _valid_iter_args
                        ):
                            violations.append(f"{scope}: iter(<non-numeric_iterable>) is forbidden")
                    elif fn_id in {"sorted", "min", "max"}:
                        if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
                            violations.append(f"{scope}: {fn_id}(*args/**kw) is forbidden in prime-free code")
                        else:
                            allowed_kw = {"key", "reverse"} if fn_id == "sorted" else {"key", "default"}
                            seen_ho_kw: Set[str] = set()
                            has_default_kw = False
                            for kw in node.keywords:
                                if kw.arg not in allowed_kw or kw.arg in seen_ho_kw:
                                    violations.append(f"{scope}: unsupported/duplicate keyword '{kw.arg}' in {fn_id}()")
                                    continue
                                seen_ho_kw.add(kw.arg)
                                if kw.arg == "key":
                                    _ho_seq_args = (
                                        ([node.args[0]] if len(node.args) == 1 else ())
                                        if fn_id == "sorted"
                                        else node.args
                                    )
                                    _ho_multi = fn_id in {"min", "max"} and len(node.args) > 1
                                    _validate_ho_callback(
                                        kw.value,
                                        f"{fn_id}(key=...)",
                                        allow_none=True,
                                        seq_exprs=_ho_seq_args,
                                        multi_scalar=_ho_multi,
                                        ret_node=node,
                                    )
                                    if not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                                        if fn_id == "sorted":
                                            if not node.args or not _is_expr_seq_or_empty(node.args[0]):
                                                violations.append(f"{scope}: sorted(..., key=...) on non-numeric sequence is forbidden")
                                        else:
                                            if len(node.args) == 1:
                                                if not (_is_expr_numeric_or_seq(node.args[0]) or _is_expr_seq_or_empty(node.args[0])):
                                                    violations.append(f"{scope}: {fn_id}(seq, key=...) on non-numeric sequence is forbidden")
                                            elif not node.args or not all(_is_expr_numeric(a) for a in node.args):
                                                violations.append(f"{scope}: {fn_id}(*args, key=...) with non-numeric argument is forbidden")
                                elif kw.arg == "reverse":
                                    if not _is_expr_numeric(kw.value):
                                        violations.append(f"{scope}: non-numeric reverse= in sorted()")
                                elif kw.arg == "default":
                                    has_default_kw = True
                                    if not _is_expr_numeric(kw.value):
                                        violations.append(f"{scope}: {fn_id}(..., default=<non-numeric>) is forbidden")
                            if fn_id == "sorted" and (len(node.args) != 1 or not _is_expr_seq_or_empty(node.args[0])):
                                violations.append(f"{scope}: sorted(<non-numeric_seq>) is forbidden")
                            elif fn_id in {"min", "max"}:
                                if not node.args:
                                    violations.append(f"{scope}: {fn_id}() requires at least one numeric argument")
                                elif len(node.args) == 1:
                                    if _get_expr_static_t(node.args[0]) not in (_NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}):
                                        if has_default_kw:
                                            violations.append(f"{scope}: {fn_id}(<non-numeric_seq>, default=...) is forbidden")
                                        else:
                                            violations.append(f"{scope}: {fn_id}(<non-numeric_seq>) is forbidden")
                                elif has_default_kw or not all(_is_expr_numeric(a) for a in node.args):
                                    violations.append(f"{scope}: {fn_id}(<non-numeric_expr>) is forbidden")

                    # Check calls to top-level helpers and nested helpers with required numeric parameters
                    _helper_pairs = []
                    if fn_id in nested_callables:
                        _helper_pairs.append((merged_req_params, merged_param_lists))
                    elif fn_id not in local_non_callable_shadows:
                        _helper_pairs.append((required_numeric_params, func_param_list))
                    for helper_req_map, helper_pos_map in _helper_pairs:
                        if fn_id in helper_req_map and helper_req_map[fn_id]:
                            req_map = helper_req_map[fn_id]
                            pos_names = helper_pos_map.get(fn_id, [])
                            if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
                                violations.append(f"{scope}: passing *args/**kwargs to numeric helper '{fn_id}()' is forbidden")
                            else:
                                for idx_a, arg_e in enumerate(node.args):
                                    if idx_a < len(pos_names) and pos_names[idx_a] in req_map:
                                        if not _is_expr_compatible(arg_e, req_map[pos_names[idx_a]]):
                                            violations.append(f"{scope}: passing non-numeric argument '{pos_names[idx_a]}' to '{fn_id}()' is forbidden")
                                for kw in node.keywords:
                                    if kw.arg and kw.arg in req_map:
                                        if not _is_expr_compatible(kw.value, req_map[kw.arg]):
                                            violations.append(f"{scope}: passing non-numeric keyword '{kw.arg}' to '{fn_id}()' is forbidden")
                elif isinstance(node.func, ast.Attribute):
                    if node.func.attr == "join":
                        violations.append(f"{scope}: str.join is forbidden in prime-free code")
                    elif (
                        node.func.attr in CONTAINER_MUTATOR_METHODS
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id in {"list", "dict", "set", "bytearray"}
                    ):
                        violations.append(f"{scope}: unbound container mutator '{node.func.value.id}.{node.func.attr}()' is forbidden")
                    elif node.func.attr == "astype":
                        if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
                            violations.append(f"{scope}: .astype(*args/**kw) is forbidden in prime-free code")
                        elif not _is_expr_numeric(node.func.value):
                            violations.append(f"{scope}: .astype() on non-numeric receiver is forbidden")
                        else:
                            dtype_e: ast.AST | None = node.args[0] if len(node.args) == 1 else None
                            bad_kw = False
                            for kw in node.keywords:
                                if kw.arg == "dtype":
                                    if dtype_e is not None:
                                        bad_kw = True
                                    dtype_e = kw.value
                                elif kw.arg == "copy":
                                    if not _is_expr_numeric(kw.value):
                                        bad_kw = True
                                else:
                                    bad_kw = True
                            if bad_kw or len(node.args) > 1 or dtype_e is None or not _is_valid_dtype_expr(dtype_e):
                                violations.append(f"{scope}: non-numeric .astype() dtype or arguments are forbidden")
                    elif node.func.attr == "sort":
                        if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords) or node.args:
                            violations.append(f"{scope}: invalid .sort() arguments in prime-free code")
                        else:
                            recv_s = node.func.value
                            recv_s_t = expr_cache.get(id(recv_s))
                            if recv_s_t is None and isinstance(recv_s, ast.Name) and recv_s.id not in poisoned_vars:
                                recv_s_t = var_types.get(recv_s.id)
                            recv_s_root = _root_name_of_expr(recv_s)
                            ok_sort_recv = (
                                (recv_s_t in {T_SEQ, T_ARRAY_SEQ, T_EMPTY_SEQ} and (recv_s_root is None or recv_s_root not in (known_dict_vars | known_set_vars | pure_dataclass_vars)))
                                or (isinstance(recv_s, ast.Name) and recv_s.id in known_list_vars)
                            )
                            if not ok_sort_recv:
                                violations.append(f"{scope}: .sort() on non-list or unverified receiver is forbidden")
                            for kw in node.keywords:
                                if kw.arg == "key":
                                    _validate_ho_callback(
                                        kw.value,
                                        ".sort(key=...)",
                                        allow_none=True,
                                        seq_exprs=[node.func.value],
                                    )
                                    if not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                                        if not _is_expr_seq_or_empty(node.func.value):
                                            violations.append(f"{scope}: .sort(key=...) on non-numeric sequence is forbidden")
                                elif kw.arg == "reverse":
                                    if not _is_expr_numeric(kw.value):
                                        violations.append(f"{scope}: non-numeric reverse= in .sort()")
                                else:
                                    violations.append(f"{scope}: unsupported keyword '{kw.arg}' in .sort()")
                    elif _resolve_module_attr(node.func, top_mod_env) is None:
                        # Strictly allow method calls ONLY on statically verified numeric, list/seq, dict, or set receivers!
                        recv = node.func.value
                        m_attr = node.func.attr
                        if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
                            violations.append(f"{scope}: .{m_attr}(*args/**kw) is forbidden in prime-free code")
                        else:
                            recv_t = expr_cache.get(id(recv))
                            if recv_t is None and isinstance(recv, ast.Name) and recv.id not in poisoned_vars:
                                recv_t = var_types.get(recv.id)
                            recv_root = _root_name_of_expr(recv)
                            not_special_box = recv_root is None or recv_root not in (known_dict_vars | known_set_vars | pure_dataclass_vars)
                            is_num_recv = recv_t in _NUMERIC_VALUE_TYPES and not_special_box and not isinstance(recv, (ast.Tuple, ast.List, ast.Dict, ast.Set))
                            is_list_recv = (
                                (recv_t in {T_SEQ, T_ARRAY_SEQ, T_EMPTY_SEQ, T_SCALAR_TUPLE, T_SEQ_TUPLE, T_ARRAY_TUPLE} and not_special_box)
                                or (isinstance(recv, ast.Name) and recv.id in known_list_vars)
                                or isinstance(recv, (ast.List, ast.ListComp))
                            )
                            is_dict_recv = (
                                (isinstance(recv, ast.Name) and recv.id in known_dict_vars)
                                or isinstance(recv, (ast.Dict, ast.DictComp))
                                or (isinstance(recv, ast.Call) and isinstance(recv.func, ast.Name) and recv.func.id == "dict")
                            )
                            is_set_recv = (
                                (isinstance(recv, ast.Name) and recv.id in known_set_vars)
                                or isinstance(recv, (ast.Set, ast.SetComp))
                                or (isinstance(recv, ast.Call) and isinstance(recv.func, ast.Name) and recv.func.id == "set")
                            )
                            if is_num_recv and m_attr in PURE_NUMERIC_VALUE_METHODS:
                                if m_attr in {"conj", "conjugate", "copy", "flatten", "ravel", "tolist", "item", "is_integer"}:
                                    if node.args or node.keywords:
                                        violations.append(f"{scope}: invalid arguments/keywords in .{m_attr}()")
                                elif m_attr == "reshape":
                                    if node.keywords or not node.args or any(
                                        _get_expr_static_t(a) not in (_NUMERIC_VALUE_TYPES | {T_SCALAR_TUPLE, T_SEQ, T_EMPTY_SEQ, T_BOTTOM})
                                        for a in node.args
                                    ):
                                        violations.append(f"{scope}: invalid arguments/keywords in .reshape()")
                                elif m_attr == "transpose":
                                    if node.keywords:
                                        violations.append(f"{scope}: unsupported keyword in .transpose()")
                                    elif recv_t == T_SCALAR:
                                        if not (not node.args or (len(node.args) == 1 and isinstance(node.args[0], ast.Tuple) and not node.args[0].elts)):
                                            violations.append(f"{scope}: invalid axis arguments in scalar .transpose()")
                                    elif any(
                                        _get_expr_static_t(a) not in (_NUMERIC_VALUE_TYPES | {T_SCALAR_TUPLE, T_SEQ, T_EMPTY_SEQ, T_BOTTOM})
                                        for a in node.args
                                    ):
                                        violations.append(f"{scope}: non-numeric axis argument in .transpose()")
                                elif m_attr == "clip":
                                    if not node.args and not node.keywords:
                                        violations.append(f"{scope}: empty .clip() requires min or max bound")
                                    if len(node.args) > 2:
                                        violations.append(f"{scope}: too many positional arguments in .clip()")
                                    seen_clip_k: Set[str] = set()
                                    for kw in node.keywords:
                                        if kw.arg not in {"min", "max"} or kw.arg in seen_clip_k:
                                            violations.append(f"{scope}: unsupported/duplicate keyword '{kw.arg}' in .clip()")
                                            continue
                                        seen_clip_k.add(kw.arg)
                                        if (kw.arg == "min" and len(node.args) >= 1) or (kw.arg == "max" and len(node.args) >= 2):
                                            violations.append(f"{scope}: conflicting positional and keyword bound '{kw.arg}' in .clip()")
                                        elif not (
                                            (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                                            or _get_expr_static_t(kw.value) == T_NONE
                                            or _is_expr_seq_or_empty(kw.value)
                                        ):
                                            violations.append(f"{scope}: non-numeric keyword '{kw.arg}' in .clip()")
                                    for a in node.args:
                                        if not (
                                            (isinstance(a, ast.Constant) and a.value is None)
                                            or _get_expr_static_t(a) == T_NONE
                                            or _is_expr_seq_or_empty(a)
                                        ):
                                            violations.append(f"{scope}: non-numeric argument in .clip()")
                                elif m_attr == "dot":
                                    if recv_t != T_ARRAY:
                                        violations.append(f"{scope}: .dot() is forbidden on scalar receiver in prime-free code")
                                    elif node.keywords or len(node.args) != 1 or not _is_expr_numeric_or_seq(node.args[0]):
                                        violations.append(f"{scope}: invalid arguments/keywords in .dot()")
                                else:
                                    for kw in node.keywords:
                                        if kw.arg == "dtype":
                                            if not _is_valid_dtype_expr(kw.value):
                                                violations.append(f"{scope}: non-numeric dtype in .{m_attr}() is forbidden")
                                        elif kw.arg not in {"axis", "ddof", "keepdims", "copy"} or not (
                                            (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                                            or _is_expr_numeric_or_seq(kw.value)
                                        ):
                                            violations.append(f"{scope}: unsupported/non-numeric keyword '{kw.arg}' in .{m_attr}()")
                                    if any(not _is_expr_numeric_or_seq(a) for a in node.args):
                                        violations.append(f"{scope}: non-numeric argument in .{m_attr}() is forbidden")
                            elif is_list_recv and m_attr in PURE_LIST_METHODS:
                                min_a, max_a = _PURE_LIST_ARITIES[m_attr]
                                if node.keywords or len(node.args) < min_a or (max_a is not None and len(node.args) > max_a):
                                    violations.append(f"{scope}: invalid arguments/keywords in list.{m_attr}()")
                            elif is_dict_recv and m_attr in PURE_DICT_METHODS:
                                min_a, max_a = _PURE_DICT_ARITIES[m_attr]
                                if node.keywords or len(node.args) < min_a or (max_a is not None and len(node.args) > max_a):
                                    violations.append(f"{scope}: invalid arguments/keywords in dict.{m_attr}()")
                            elif is_set_recv and m_attr in PURE_SET_METHODS:
                                min_a, max_a = _PURE_SET_ARITIES[m_attr]
                                if node.keywords or len(node.args) < min_a or (max_a is not None and len(node.args) > max_a):
                                    violations.append(f"{scope}: invalid arguments/keywords in set.{m_attr}()")
                            else:
                                violations.append(f"{scope}: disallowed method call '.{m_attr}()' on non-pure or unverified receiver")
                else:
                    # Indirect Call.func like Cast()(), fns[0](), (lambda ...)(...)
                    violations.append(f"{scope}: indirect callable invocation '{type(node.func).__name__}(...)' is forbidden")
            elif isinstance(node, ast.keyword) and node.arg is not None:
                _check_ident_token(scope, "keyword", node.arg)
            elif isinstance(node, ast.Global):
                for nm in node.names:
                    _check_ident_token(scope, "global/nonlocal", nm)
                    if in_function_name is not None and nm in cur_unshadowed_top_data:
                        violations.append(f"{scope}: referencing mutable/module-level global '{nm}' is forbidden in prime-free code")
            elif isinstance(node, ast.Nonlocal):
                for nm in node.names:
                    _check_ident_token(scope, "global/nonlocal", nm)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                _check_ident_token(scope, "except-handler", node.name)
            elif isinstance(node, ast.MatchAs) and node.name:
                _check_ident_token(scope, "match-as", node.name)
            elif isinstance(node, ast.MatchStar) and node.name:
                _check_ident_token(scope, "match-star", node.name)
            elif isinstance(node, ast.MatchMapping) and node.rest:
                _check_ident_token(scope, "match-rest", node.rest)
            elif isinstance(node, ast.MatchClass):
                for k_attr in node.kwd_attrs:
                    _check_ident_token(scope, "match-class-attr", k_attr)
            elif isinstance(node, ast.Constant):
                if isinstance(node.value, str):
                    if id(node) not in docstring_nodes:
                        _check_string_value(scope, node.value)
                elif isinstance(node.value, bytes):
                    _check_string_value(scope, node.value.decode("latin-1"))
                elif isinstance(node.value, (int, float, complex)) and not isinstance(node.value, bool):
                    _check_numeric_value(scope, node.value)
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                # Explicitly catch huge str/bytes * int constant obfuscations before folding cap
                lv = _eval_const_expr(node.left, const_env=const_env, memo=const_fold_memo)
                rv = _eval_const_expr(node.right, const_env=const_env, memo=const_fold_memo)
                if (isinstance(lv, (str, bytes)) and isinstance(rv, int) and not isinstance(rv, bool) and len(lv) * rv > MAX_CLEAN_STRING_LEN) or (
                    isinstance(rv, (str, bytes)) and isinstance(lv, int) and not isinstance(lv, bool) and len(rv) * lv > MAX_CLEAN_STRING_LEN
                ):
                    violations.append(f"{scope}: oversized >{MAX_CLEAN_STRING_LEN}-char string multiplication is forbidden")
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
                lv_mod = _eval_const_expr(node.left, const_env=const_env, memo=const_fold_memo)
                if isinstance(lv_mod, str) and not _is_allowed_raise_expr(node, parent_of):
                    violations.append(f"{scope}: string '%' formatting outside raise statement is forbidden in prime-free code")

            if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.JoinedStr, ast.Subscript, ast.Call, ast.Name)):
                folded = _eval_const_expr_raw(node, const_env=const_env, memo=const_fold_memo)
                if folded is _CONST_LIMIT_FAIL:
                    violations.append(f"{scope}: constant-folding depth/buffer limit exceeded")
                elif isinstance(folded, str):
                    _check_string_value(scope, folded)
                elif isinstance(folded, bytes):
                    _check_string_value(scope, folded.decode("latin-1"))
                elif isinstance(folded, (int, float, complex)) and not isinstance(folded, bool):
                    _check_numeric_value(scope, folded)

            lit_msg = _check_literal_prime_sequence(node, const_env=const_env)
            if lit_msg is not None:
                violations.append(f"{scope}: {lit_msg}")

            if imported_module_aliases:
                def _check_mod_tgt(tgt_expr: ast.AST, msg_label: str) -> None:
                    for elt in _iter_atomic_targets(tgt_expr):
                        if isinstance(elt, ast.Attribute) and _module_chain_parts(elt.value, top_mod_env) is not None:
                            violations.append(f"{scope}: {msg_label}")

                if isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        _check_mod_tgt(tgt, "attribute assignment on imported module is forbidden")
                elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                    _check_mod_tgt(node.target, "attribute mutation on imported module is forbidden")
                elif isinstance(node, ast.Delete):
                    for tgt in node.targets:
                        _check_mod_tgt(tgt, "attribute deletion on imported module is forbidden")
                elif isinstance(node, (ast.For, ast.AsyncFor)):
                    _check_mod_tgt(node.target, "attribute mutation via loop on imported module is forbidden")
                elif isinstance(node, (ast.With, ast.AsyncWith)):
                    for item in node.items:
                        if item.optional_vars is not None:
                            _check_mod_tgt(item.optional_vars, "attribute mutation via with-statement on imported module is forbidden")

            def _is_array_mutation_target(elt: ast.AST) -> bool:
                if not isinstance(elt, (ast.Subscript, ast.Attribute)):
                    return False
                if isinstance(elt, ast.Attribute) and _module_chain_parts(elt.value, top_mod_env) is not None:
                    return False
                if expr_cache.get(id(elt.value)) in {T_ARRAY, T_ARRAY_SEQ, T_ARRAY_TUPLE}:
                    return True
                rn = _root_name_of_expr(elt.value)
                if rn is not None and (rn in array_group_vars or var_types.get(rn) in {T_ARRAY, T_ARRAY_SEQ, T_ARRAY_TUPLE}):
                    return True
                return any(
                    nm in array_group_vars or var_types.get(nm) in {T_ARRAY, T_ARRAY_SEQ, T_ARRAY_TUPLE}
                    for nm in _extract_alias_expr_names(elt.value, captured_ret_map=local_cap_map)
                )

            def _is_scalar_indexed_sub_or_arr_attr(elt: ast.AST) -> bool:
                if isinstance(elt, ast.Attribute):
                    return elt.attr in {"real", "imag", "T"}
                if isinstance(elt, ast.Subscript):
                    if isinstance(elt.slice, ast.Slice) or expr_cache.get(id(elt.slice)) == T_SLICE:
                        return False
                    if isinstance(elt.slice, ast.Tuple) and any(
                        isinstance(se, ast.Slice) or expr_cache.get(id(se)) == T_SLICE
                        for se in elt.slice.elts
                    ):
                        return False
                    return True
                return False

            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    for elt in _iter_atomic_targets(tgt):
                        if isinstance(elt, (ast.Subscript, ast.Attribute)):
                            if _is_array_mutation_target(elt) and tgt is elt and _is_scalar_indexed_sub_or_arr_attr(elt):
                                if not _is_expr_numeric(node.value):
                                    violations.append(f"{scope}: non-numeric target write into numeric array is forbidden")
                            elif not _is_expr_numeric_or_seq(node.value):
                                violations.append(f"{scope}: non-numeric/unverified target write into subscript/attribute is forbidden in prime-free code")
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                for elt in _iter_atomic_targets(node.target):
                    if isinstance(elt, (ast.Subscript, ast.Attribute)):
                        if _is_array_mutation_target(elt) and node.target is elt and _is_scalar_indexed_sub_or_arr_attr(elt):
                            if not _is_expr_numeric(node.value):
                                violations.append(f"{scope}: non-numeric annotated target write into numeric array is forbidden")
                        elif not _is_expr_numeric_or_seq(node.value):
                            violations.append(f"{scope}: non-numeric/unverified target write into subscript/attribute is forbidden in prime-free code")
            elif isinstance(node, ast.AugAssign):
                for elt in _iter_atomic_targets(node.target):
                    if isinstance(elt, (ast.Subscript, ast.Attribute)):
                        if _is_array_mutation_target(elt) and node.target is elt and _is_scalar_indexed_sub_or_arr_attr(elt):
                            if not _is_expr_numeric(node.value):
                                violations.append(f"{scope}: non-numeric augmented target write into numeric array is forbidden")
                        elif not _is_expr_numeric_or_seq(node.value):
                            violations.append(f"{scope}: non-numeric/unverified target write into subscript/attribute is forbidden in prime-free code")
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                for elt in _iter_atomic_targets(node.target):
                    if isinstance(elt, (ast.Subscript, ast.Attribute)):
                        if _is_array_mutation_target(elt) and not _is_expr_numeric_or_seq(node.iter):
                            violations.append(f"{scope}: non-numeric loop target write into numeric array is forbidden")
                        elif not _is_expr_numeric_or_seq(node.iter):
                            violations.append(f"{scope}: non-numeric/unverified target write into subscript/attribute is forbidden in prime-free code")
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None:
                        for elt in _iter_atomic_targets(item.optional_vars):
                            if isinstance(elt, (ast.Subscript, ast.Attribute)):
                                violations.append(f"{scope}: with-target subscript/attribute write is forbidden in prime-free code")
            elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                for g in node.generators:
                    for elt in _iter_atomic_targets(g.target):
                        if not isinstance(elt, ast.Name):
                            violations.append(f"{scope}: non-simple comprehension target '{type(elt).__name__}' is forbidden in prime-free code")
                        if isinstance(elt, ast.Attribute) and imported_module_aliases and _module_chain_parts(elt.value, top_mod_env) is not None:
                            violations.append(f"{scope}: attribute mutation via comprehension on imported module is forbidden")
                        if _is_array_mutation_target(elt) and not _is_expr_numeric_or_seq(g.iter):
                            violations.append(f"{scope}: non-numeric comprehension target write into numeric array is forbidden")

        # Recurse into child scopes defined directly inside this scope!
        # First pass: determine any call-inferred parameter types ONLY for direct local nested defs/lambdas
        def _infer_nested_param_types(
            fn_nm: str,
            fn_ast: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
            child_tv_env: Dict[str, str] | None = None,
        ) -> Dict[str, str]:
            _pos_names, _decl_map, _req_map = _declared_param_types(fn_ast.args, type_var_env=child_tv_env)
            p_types: Dict[str, str] = {k: t for k, t in _decl_map.items() if t is not None}
            can_infer = bool(fn_nm) and fn_nm not in ambiguous_nested_defs and fn_nm not in bare_nested_refs
            raw_direct_calls = nested_calls_by_name.get(fn_nm, []) if fn_nm else []
            raw_meta_calls = scope_meta.get("all_nested_call_arg_types", {}).get(fn_nm, []) if fn_nm else []
            direct_calls = raw_direct_calls if can_infer else []
            meta_calls = raw_meta_calls if can_infer else []
            has_bad_star = any(
                any(isinstance(a, ast.Starred) for a in c.args) or any(kw.arg is None for kw in c.keywords)
                for c in direct_calls
            ) or any("*" in kw_ts for _, kw_ts in meta_calls)

            def _direct_arg_t(arg_e: ast.AST) -> str | None:
                ct = expr_cache.get(id(arg_e))
                if ct is None and isinstance(arg_e, ast.Name) and arg_e.id not in poisoned_vars:
                    ct = var_types.get(arg_e.id)
                if ct is not None:
                    if not (isinstance(arg_e, ast.Name) and ct == T_SCALAR) and id(arg_e) in array_elem_expr_ids:
                        if ct == T_SCALAR:
                            return T_ARRAY
                        if ct in {T_SEQ, T_SCALAR_TUPLE}:
                            return T_ARRAY_SEQ
                    return ct
                if _is_expr_numeric(arg_e):
                    return T_SCALAR
                if _is_expr_numeric_or_seq(arg_e):
                    return T_ARRAY_SEQ
                return None

            def _merge_inferred_param_ts(ts: List[str | None]) -> str | None:
                valid_inferred = _NUMERIC_VALUE_TYPES | _NUMERIC_SEQ_TYPES | {T_ARRAY_TUPLE, T_SEQ_TUPLE, T_EMPTY_SEQ}
                if not ts or any(t != T_BOTTOM and t not in valid_inferred for t in ts):
                    return None
                non_bot = [t for t in ts if t != T_BOTTOM and t is not None]
                if not non_bot:
                    return None
                cur: str | None = non_bot[0]
                for ot in non_bot[1:]:
                    cur = _merge_static_types(cur, ot)
                    if cur is None:
                        return None
                return cur

            all_raw_records: List[Tuple[List[str | None], Dict[str, str | None]]] = [
                (
                    [_direct_arg_t(a) for a in c.args],
                    {kw.arg: _direct_arg_t(kw.value) for kw in c.keywords if kw.arg is not None},
                )
                for c in raw_direct_calls
                if not any(isinstance(a, ast.Starred) for a in c.args) and not any(kw.arg is None for kw in c.keywords)
            ] + list(raw_meta_calls)
            all_call_records: List[Tuple[List[str | None], Dict[str, str | None]]] = [
                (
                    [_direct_arg_t(a) for a in c.args],
                    {kw.arg: _direct_arg_t(kw.value) for kw in c.keywords if kw.arg is not None},
                )
                for c in direct_calls
            ] + list(meta_calls)

            pos_a = list(fn_ast.args.posonlyargs) + list(fn_ast.args.args)
            first_def_idx = len(pos_a) - len(fn_ast.args.defaults)
            if all_raw_records:
                for p_idx, arg_n in enumerate(pos_a):
                    if arg_n.arg in p_types:
                        cur_pt: Optional[str] = p_types[arg_n.arg]
                        for c_pos, c_kw in all_raw_records:
                            if cur_pt is None:
                                break
                            if p_idx < len(c_pos):
                                cur_pt = _widen_param_type_from_arg(cur_pt, c_pos[p_idx])
                            elif arg_n.arg in c_kw:
                                cur_pt = _widen_param_type_from_arg(cur_pt, c_kw[arg_n.arg])
                        if cur_pt is None:
                            p_types.pop(arg_n.arg, None)
                        else:
                            p_types[arg_n.arg] = cur_pt
                for arg_n in fn_ast.args.kwonlyargs:
                    if arg_n.arg in p_types:
                        cur_pt = p_types[arg_n.arg]
                        for _, c_kw in all_raw_records:
                            if cur_pt is None:
                                break
                            if arg_n.arg in c_kw:
                                cur_pt = _widen_param_type_from_arg(cur_pt, c_kw[arg_n.arg])
                        if cur_pt is None:
                            p_types.pop(arg_n.arg, None)
                        else:
                            p_types[arg_n.arg] = cur_pt

            if can_infer and not has_bad_star:
                for p_idx, arg_n in enumerate(pos_a):
                    if arg_n.arg in p_types:
                        continue
                    def_t: str | None = None
                    if p_idx >= first_def_idx:
                        def_expr = fn_ast.args.defaults[p_idx - first_def_idx]
                        if not _is_pure_numeric_const_default(def_expr):
                            continue
                        def_t = T_SCALAR_TUPLE if isinstance(def_expr, ast.Tuple) else T_SCALAR
                    if all_call_records:
                        col_ts: List[str | None] = []
                        ok_all = True
                        for c_pos, c_kw in all_call_records:
                            if p_idx < len(c_pos):
                                col_ts.append(c_pos[p_idx])
                            elif arg_n.arg in c_kw:
                                col_ts.append(c_kw[arg_n.arg])
                            elif def_t is not None:
                                col_ts.append(def_t)
                            else:
                                ok_all = False
                                break
                        if ok_all and col_ts:
                            merged_p = _merge_inferred_param_ts(col_ts)
                            if merged_p is not None:
                                p_types[arg_n.arg] = merged_p
                    elif def_t is not None:
                        p_types[arg_n.arg] = def_t

                for arg_n, kw_def in zip(fn_ast.args.kwonlyargs, fn_ast.args.kw_defaults):
                    if arg_n.arg in p_types:
                        continue
                    def_t = None
                    if kw_def is not None:
                        if not _is_pure_numeric_const_default(kw_def):
                            continue
                        def_t = T_SCALAR_TUPLE if isinstance(kw_def, ast.Tuple) else T_SCALAR
                    if all_call_records:
                        col_ts = []
                        ok_all = True
                        for _, c_kw in all_call_records:
                            if arg_n.arg in c_kw:
                                col_ts.append(c_kw[arg_n.arg])
                            elif def_t is not None:
                                col_ts.append(def_t)
                            else:
                                ok_all = False
                                break
                        if ok_all and col_ts:
                            merged_p = _merge_inferred_param_ts(col_ts)
                            if merged_p is not None:
                                p_types[arg_n.arg] = merged_p
                    elif def_t is not None:
                        p_types[arg_n.arg] = def_t
            return p_types

        for nd in direct_nodes:
            if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _check_ident_token(scope, "definition", nd.name)
                if nd.name in forbidden_shadow_names:
                    violations.append(f"{scope}: forbidden shadowing definition '{nd.name}'")
                # Scan signature (defaults, kw_defaults, decorators, annotations, type_params) strictly in THIS (enclosing) scope!
                sig_scope = f"{nd.name}<signature>" if in_function_name is None else f"{scope}.{nd.name}<signature>"
                for dec in nd.decorator_list:
                    _scan_signature_expr(sig_scope, dec, is_decorator=True)
                for d in nd.args.defaults:
                    _scan_signature_expr(sig_scope, d)
                for kd in nd.args.kw_defaults:
                    if kd is not None:
                        _scan_signature_expr(sig_scope, kd)
                if "type_params" in type(nd)._fields:
                    for tp in nd.type_params:
                        _scan_type_param(sig_scope, tp)
                if nd.returns is not None:
                    _scan_annotation_expr(sig_scope, nd.returns)
                for arg_n in _all_function_params(nd.args):
                    if arg_n.annotation is not None:
                        _scan_annotation_expr(sig_scope, arg_n.annotation)

                child_scope_nm = nd.name if in_function_name is None else f"{scope}.{nd.name}"
                child_tv_env = _resolve_type_var_env(getattr(nd, "type_params", ()), inherited_type_var_env, top_mod_env, from_origin)
                _top_obs_c = top_observed_param_types.get(nd.name, {})
                p_init = (
                    {
                        p: eff_t
                        for p, t in func_param_decl_types[nd.name].items()
                        for eff_t in (_top_obs_c[p] if p in _top_obs_c else t,)
                        if eff_t is not None
                    }
                    if in_function_name is None and nd.name in func_param_decl_types
                    else _infer_nested_param_types(nd.name, nd, child_tv_env=child_tv_env)
                )
                _scan_scope_statements(
                    child_scope_nm,
                    nd.body,
                    inherited_types=var_types,
                    inherited_poison=poisoned_vars,
                    scope_params=_all_function_params(nd.args),
                    param_init_types=p_init,
                    in_function_name=child_scope_nm,
                    inherited_callables=nested_callables,
                    inherited_explicit_defs=all_explicit_nested_defs,
                    inherited_fn_ret_map=merged_ret_map_out,
                    inherited_fn_req_params=merged_req_params,
                    inherited_fn_param_lists=merged_param_lists,
                    inherited_fn_arities=merged_arity_map,
                    inherited_fn_mut_sigs=merged_mut_sigs_out,
                    inherited_defs_mutating_outer=merged_defs_mutating_outer,
                    inherited_array_group=array_group_vars,
                    inherited_type_var_env=child_tv_env,
                    non_callable_shadow_vars=local_non_callable_shadows,
                    outer_pure_ho_defs=pure_ho_callbacks,
                    outer_callable_shadows=set(nested_callables.keys()) | set(outer_callable_shadows or ()),
                    unshadowed_top_data_vars=cur_unshadowed_top_data,
                )
            elif isinstance(nd, ast.ClassDef):
                _check_ident_token(scope, "definition", nd.name)
                if nd.name in forbidden_shadow_names:
                    violations.append(f"{scope}: forbidden shadowing definition '{nd.name}'")
                if in_function_name is not None and not _is_strict_pure_data_dataclass(nd, dataclass_names, top_mod_env):
                    violations.append(f"{scope}: non-pure class '{nd.name}' inside prime-free function is forbidden")
                cls_sig_scope = f"{nd.name}<class-header>"
                for dec in nd.decorator_list:
                    _scan_signature_expr(cls_sig_scope, dec, is_decorator=True)
                for b in nd.bases:
                    _scan_signature_expr(cls_sig_scope, b)
                for kw in nd.keywords:
                    _scan_signature_expr(cls_sig_scope, kw.value)
                if "type_params" in type(nd)._fields:
                    for tp in nd.type_params:
                        _scan_type_param(cls_sig_scope, tp)
                _scan_scope_statements(
                    f"{scope}.{nd.name}" if in_function_name else nd.name,
                    nd.body,
                    inherited_types={},
                    inherited_poison=set(var_types.keys()) | poisoned_vars,
                    is_class_scope=True,
                    in_function_name=f"{scope}.{nd.name}" if in_function_name else nd.name,
                    unshadowed_top_data_vars=cur_unshadowed_top_data if in_function_name is not None else set(),
                )
            elif isinstance(nd, ast.Lambda):
                for d in nd.args.defaults:
                    _scan_signature_expr(f"{scope}<lambda-default>", d)
                for kd in nd.args.kw_defaults:
                    if kd is not None:
                        _scan_signature_expr(f"{scope}<lambda-default>", kd)
                # Check if lambda is bound to a local variable name or pure higher-order scalar-seq callback
                bound_nm = ""
                par = parent_of.get(id(nd))
                if isinstance(par, ast.Assign) and len(par.targets) == 1 and isinstance(par.targets[0], ast.Name) and par.value is nd:
                    bound_nm = par.targets[0].id
                lam_p_init = _infer_nested_param_types(bound_nm, nd, child_tv_env=inherited_type_var_env) if bound_nm else {}
                if (
                    not lam_p_init
                    and not nd.args.vararg
                    and not nd.args.kwarg
                    and not nd.args.kwonlyargs
                ):
                    lam_pos_ps = list(nd.args.posonlyargs) + list(nd.args.args)
                    def _seq_static_type(se: ast.AST) -> str | None:
                        st_s = expr_cache.get(id(se))
                        if st_s is None and isinstance(se, ast.Name) and se.id not in poisoned_vars:
                            st_s = var_types.get(se.id)
                        return st_s
                    if isinstance(par, ast.keyword) and par.arg == "key" and par.value is nd:
                        ho_call = parent_of.get(id(par))
                        if isinstance(ho_call, ast.Call):
                            seq_arg: ast.AST | None = None
                            multi_scalar = False
                            if isinstance(ho_call.func, ast.Name) and ho_call.func.id in {"sorted", "min", "max"}:
                                if len(ho_call.args) == 1:
                                    seq_arg = ho_call.args[0]
                                elif len(ho_call.args) >= 2 and ho_call.func.id in {"min", "max"}:
                                    multi_scalar = all(
                                        _seq_static_type(a) == T_SCALAR and not (_extract_alias_expr_names(a, captured_ret_map=local_cap_map) & array_group_vars)
                                        for a in ho_call.args
                                    )
                            elif isinstance(ho_call.func, ast.Attribute) and ho_call.func.attr == "sort":
                                seq_arg = ho_call.func.value
                            if len(lam_pos_ps) == 1:
                                if multi_scalar:
                                    lam_p_init[lam_pos_ps[0].arg] = T_SCALAR
                                elif seq_arg is not None and _seq_static_type(seq_arg) in {T_SEQ, T_SCALAR_TUPLE} and not (_extract_alias_expr_names(seq_arg, captured_ret_map=local_cap_map) & array_group_vars):
                                    lam_p_init[lam_pos_ps[0].arg] = T_SCALAR
                    elif isinstance(par, ast.Call) and isinstance(par.func, ast.Name):
                        if par.func.id == "filter" and len(par.args) == 2 and par.args[0] is nd and len(lam_pos_ps) == 1:
                            seq_arg = par.args[1]
                            if _seq_static_type(seq_arg) in {T_SEQ, T_SCALAR_TUPLE} and not (_extract_alias_expr_names(seq_arg, captured_ret_map=local_cap_map) & array_group_vars):
                                lam_p_init[lam_pos_ps[0].arg] = T_SCALAR
                        elif par.func.id == "map" and len(par.args) >= 2 and par.args[0] is nd and len(lam_pos_ps) == len(par.args) - 1:
                            seq_args = par.args[1:]
                            if all(_seq_static_type(sa) in {T_SEQ, T_SCALAR_TUPLE} and not (_extract_alias_expr_names(sa, captured_ret_map=local_cap_map) & array_group_vars) for sa in seq_args):
                                for lp in lam_pos_ps:
                                    lam_p_init[lp.arg] = T_SCALAR
                _scan_scope_statements(
                    f"{scope}<lambda>",
                    [ast.Return(value=nd.body)],
                    inherited_types=var_types,
                    inherited_poison=poisoned_vars,
                    scope_params=_all_function_params(nd.args),
                    param_init_types=lam_p_init,
                    in_function_name=scope,
                    inherited_callables=nested_callables,
                    inherited_explicit_defs=all_explicit_nested_defs,
                    inherited_fn_ret_map=merged_ret_map_out,
                    inherited_fn_req_params=merged_req_params,
                    inherited_fn_param_lists=merged_param_lists,
                    inherited_fn_arities=merged_arity_map,
                    inherited_fn_mut_sigs=merged_mut_sigs_out,
                    inherited_defs_mutating_outer=merged_defs_mutating_outer,
                    inherited_array_group=array_group_vars,
                    inherited_type_var_env=inherited_type_var_env,
                    non_callable_shadow_vars=local_non_callable_shadows,
                    outer_pure_ho_defs=pure_ho_callbacks,
                    outer_callable_shadows=set(nested_callables.keys()) | set(outer_callable_shadows or ()),
                    unshadowed_top_data_vars=cur_unshadowed_top_data,
                )
            elif isinstance(nd, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                # Evaluate comprehension in its OWN child scope (never leaking targets into parent scope!)
                comp_init: Dict[str, str] = {}
                comp_poison: Set[str] = set()
                comp_array_group: Set[str] = set(array_group_vars)
                seq_comp_types: Dict[str, str | None] = {}
                comp_param_order: List[str] = []
                comp_param_seen: Set[str] = set()

                def _comp_iter_elem_t(it_tp: str | None) -> str | None:
                    if it_tp in {T_SEQ, T_SCALAR_TUPLE, T_EMPTY_SEQ}:
                        return T_SCALAR
                    if it_tp in {T_ARRAY, T_NUM_ITER, T_ARRAY_SEQ, T_ARRAY_TUPLE}:
                        return T_ARRAY
                    if it_tp == T_SEQ_TUPLE:
                        return T_SEQ
                    return None

                for gi, gen_nd in enumerate(nd.generators):
                    it_g_t = expr_cache.get(id(gen_nd.iter))
                    if it_g_t is None and isinstance(gen_nd.iter, ast.Name):
                        if gi > 0 and gen_nd.iter.id in seq_comp_types:
                            it_g_t = seq_comp_types.get(gen_nd.iter.id)
                        elif gen_nd.iter.id not in poisoned_vars:
                            it_g_t = var_types.get(gen_nd.iter.id)
                    tgt_names_g = _target_bound_names(gen_nd.target)
                    is_arr_g = (
                        it_g_t in _ARRAY_BEARING_STATIC_TYPES
                        or (it_g_t != T_SEQ_TUPLE and id(gen_nd.iter) in array_elem_expr_ids)
                        or (it_g_t != T_SEQ_TUPLE and bool(_extract_alias_expr_names(gen_nd.iter, captured_ret_map=local_cap_map) & comp_array_group))
                    )
                    if is_arr_g:
                        comp_array_group.update(tgt_names_g)
                    gen_binds: Dict[str, str | None] = {}
                    if not gen_nd.is_async:
                        if isinstance(gen_nd.target, ast.Name):
                            gen_binds[gen_nd.target.id] = _comp_iter_elem_t(it_g_t)
                        elif (
                            isinstance(gen_nd.target, (ast.Tuple, ast.List))
                            and not any(isinstance(e, ast.Starred) for e in gen_nd.target.elts)
                            and all(isinstance(e, ast.Name) for e in gen_nd.target.elts)
                        ):
                            if (
                                it_g_t == T_ZIP
                                and isinstance(gen_nd.iter, ast.Call)
                                and len(gen_nd.iter.args) == len(gen_nd.target.elts)
                            ):
                                for z_arg, e_tgt in zip(gen_nd.iter.args, gen_nd.target.elts):
                                    zt_g = expr_cache.get(id(z_arg))
                                    if zt_g is None and isinstance(z_arg, ast.Name):
                                        if gi > 0 and z_arg.id in seq_comp_types:
                                            zt_g = seq_comp_types.get(z_arg.id)
                                        elif z_arg.id not in poisoned_vars:
                                            zt_g = var_types.get(z_arg.id)
                                    gen_binds[e_tgt.id] = _comp_iter_elem_t(zt_g)
                                    if (
                                        zt_g in _ARRAY_BEARING_STATIC_TYPES
                                        or (zt_g != T_SEQ_TUPLE and id(z_arg) in array_elem_expr_ids)
                                        or (zt_g != T_SEQ_TUPLE and bool(_extract_alias_expr_names(z_arg, captured_ret_map=local_cap_map) & comp_array_group))
                                    ):
                                        comp_array_group.add(e_tgt.id)
                            elif (
                                it_g_t == T_ENUM
                                and len(gen_nd.target.elts) == 2
                                and isinstance(gen_nd.iter, ast.Call)
                                and gen_nd.iter.args
                            ):
                                base_g = gen_nd.iter.args[0]
                                bt_g = expr_cache.get(id(base_g))
                                if bt_g is None and isinstance(base_g, ast.Name):
                                    if gi > 0 and base_g.id in seq_comp_types:
                                        bt_g = seq_comp_types.get(base_g.id)
                                    elif base_g.id not in poisoned_vars:
                                        bt_g = var_types.get(base_g.id)
                                gen_binds[gen_nd.target.elts[0].id] = T_SCALAR
                                gen_binds[gen_nd.target.elts[1].id] = _comp_iter_elem_t(bt_g)
                            elif it_g_t == T_SEQ_TUPLE:
                                for e_tgt in gen_nd.target.elts:
                                    gen_binds[e_tgt.id] = T_SCALAR
                    for nm in tgt_names_g:
                        if nm not in comp_param_seen:
                            comp_param_seen.add(nm)
                            comp_param_order.append(nm)
                        bound_t = gen_binds.get(nm)
                        if nm not in seq_comp_types:
                            seq_comp_types[nm] = bound_t
                        elif seq_comp_types[nm] != bound_t:
                            seq_comp_types[nm] = None
                for nm, final_t in seq_comp_types.items():
                    if final_t is not None:
                        comp_init[nm] = final_t
                    else:
                        comp_init.pop(nm, None)
                        comp_poison.add(nm)
                comp_params: List[ast.arg] = [ast.arg(arg=nm) for nm in comp_param_order]

                # Build dummy return statement over child expressions (additional iters, ifs, elt/key/value)
                comp_exprs: List[ast.stmt] = []
                for gi, g in enumerate(nd.generators):
                    if gi > 0:
                        comp_exprs.append(ast.Expr(value=g.iter))
                    comp_exprs.append(ast.Expr(value=g.target))
                    for if_e in g.ifs:
                        comp_exprs.append(ast.Expr(value=if_e))
                if isinstance(nd, ast.DictComp):
                    comp_exprs.append(ast.Expr(value=nd.key))
                    comp_exprs.append(ast.Expr(value=nd.value))
                else:
                    comp_exprs.append(ast.Expr(value=nd.elt))

                _scan_scope_statements(
                    f"{scope}<comp>",
                    comp_exprs,
                    inherited_types=var_types,
                    inherited_poison=poisoned_vars | comp_poison,
                    scope_params=comp_params,
                    param_init_types=comp_init,
                    in_function_name=scope,
                    inherited_callables=nested_callables,
                    inherited_explicit_defs=all_explicit_nested_defs,
                    inherited_fn_ret_map=merged_ret_map_out,
                    inherited_fn_req_params=merged_req_params,
                    inherited_fn_param_lists=merged_param_lists,
                    inherited_fn_arities=merged_arity_map,
                    inherited_fn_mut_sigs=merged_mut_sigs_out,
                    inherited_defs_mutating_outer=merged_defs_mutating_outer,
                    inherited_array_group=comp_array_group,
                    inherited_type_var_env=inherited_type_var_env,
                    non_callable_shadow_vars=local_non_callable_shadows,
                    outer_pure_ho_defs=pure_ho_callbacks,
                    outer_callable_shadows=set(nested_callables.keys()) | set(outer_callable_shadows or ()),
                    unshadowed_top_data_vars=cur_unshadowed_top_data,
                )

    def _scan_type_param(sig_scope: str, tp: ast.AST) -> None:
        visited_ast_ids.add(id(tp))
        if isinstance(tp, ast.TypeVar):
            _check_ident_token(sig_scope, "type-var", tp.name)
            if tp.name in forbidden_shadow_names:
                violations.append(f"{sig_scope}: forbidden shadowing type-var '{tp.name}'")
            if tp.bound is not None:
                _scan_annotation_expr(sig_scope, tp.bound)
            if hasattr(tp, "default_value") and tp.default_value is not None:
                _scan_annotation_expr(sig_scope, tp.default_value)
        elif isinstance(tp, ast.ParamSpec):
            _check_ident_token(sig_scope, "param-spec", tp.name)
            if tp.name in forbidden_shadow_names:
                violations.append(f"{sig_scope}: forbidden shadowing param-spec '{tp.name}'")
            if hasattr(tp, "default_value") and tp.default_value is not None:
                _scan_annotation_expr(sig_scope, tp.default_value)
        elif isinstance(tp, ast.TypeVarTuple):
            _check_ident_token(sig_scope, "type-var-tuple", tp.name)
            if tp.name in forbidden_shadow_names:
                violations.append(f"{sig_scope}: forbidden shadowing type-var-tuple '{tp.name}'")
            if hasattr(tp, "default_value") and tp.default_value is not None:
                _scan_annotation_expr(sig_scope, tp.default_value)

    def _scan_signature_expr(sig_scope: str, expr: ast.AST, is_decorator: bool = False) -> None:
        """Scan signature default / decorator / class base expression strictly in module scope."""
        if is_decorator:
            target = expr.func if isinstance(expr, ast.Call) else expr
            is_dc = (
                (isinstance(target, ast.Name) and target.id in dataclass_names)
                or (isinstance(target, ast.Attribute) and _resolve_module_attr(target, top_mod_env) == ("dataclasses", "dataclass"))
            )
            if not is_dc:
                violations.append(f"{sig_scope}: disallowed decorator in prime-free code")
        # Reuse _scan_scope_statements on a synthetic Expr(expr) in strict module-level scope (no local names!)
        _scan_scope_statements(
            sig_scope,
            [ast.Expr(value=expr)],
            inherited_types={},
            inherited_poison=set(module_var_names),
            in_function_name="<signature>",
            unshadowed_top_data_vars=set(top_data_vars),
        )

    # ------------------------------------------------------------------------
    # Execute Scans over Top-Level Statements, Tainted Functions, and Exempt Signatures
    # ------------------------------------------------------------------------

    backstop_roots: List[Tuple[str, ast.AST]] = []

    # Scan top-level non-function statements sequentially as a single module scope
    top_mod_non_fn_stmts: List[ast.stmt] = []
    top_allowed_import_ids: Set[int] = set()
    for scope_lbl, stmt_node, allow_imp in top_level_non_exempt:
        if id(stmt_node) in valid_compat_alias_ids:
            for _vn in ast.walk(stmt_node):
                visited_ast_ids.add(id(_vn))
            continue
        if isinstance(stmt_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        backstop_roots.append((scope_lbl, stmt_node))
        if isinstance(stmt_node, ast.stmt):
            top_mod_non_fn_stmts.append(stmt_node)
            if allow_imp and isinstance(stmt_node, (ast.Import, ast.ImportFrom)):
                top_allowed_import_ids.add(id(stmt_node))
    if top_mod_non_fn_stmts:
        _scan_scope_statements(
            "<module>",
            top_mod_non_fn_stmts,
            inherited_types={},
            inherited_poison=set(),
            allowed_direct_import_ids=top_allowed_import_ids,
        )

    # Scan every non-exempt function & every tainted function (top-level functions)
    for fn_name in sorted(set(top_funcs.keys()) if entry_names is None else (set(tainted_funcs) | {n for n in top_funcs if not _is_exempt_name(n)})):
        if fn_name in verified_self_audit_funcs and fn_name not in tainted_funcs:
            continue
        for fn_node in top_funcs[fn_name]:
            if _is_exempt_name(fn_name) and fn_name not in tainted_funcs:
                continue
            visited_ast_ids.add(id(fn_node))
            backstop_roots.append((fn_node.name, fn_node))
            if fn_node.name not in verified_self_audit_funcs and not _is_exempt_name(fn_node.name):
                _check_ident_token("<module>", "definition", fn_node.name)
                if fn_node.name in forbidden_shadow_names:
                    violations.append(f"<module>: forbidden shadowing definition '{fn_node.name}'")
            sig_scope = f"{fn_node.name}<signature>"
            for dec in fn_node.decorator_list:
                _scan_signature_expr(sig_scope, dec, is_decorator=True)
            for d in fn_node.args.defaults:
                _scan_signature_expr(sig_scope, d)
            for kd in fn_node.args.kw_defaults:
                if kd is not None:
                    _scan_signature_expr(sig_scope, kd)
            if "type_params" in type(fn_node)._fields:
                for tp in fn_node.type_params:
                    _scan_type_param(sig_scope, tp)
            if fn_node.returns is not None:
                _scan_annotation_expr(sig_scope, fn_node.returns)
            for arg_n in _all_function_params(fn_node.args):
                if arg_n.annotation is not None:
                    _scan_annotation_expr(sig_scope, arg_n.annotation)

            _top_obs_fn = top_observed_param_types.get(fn_node.name, {})
            p_init = (
                {
                    p: eff_t
                    for p, t in func_param_decl_types[fn_node.name].items()
                    for eff_t in (_top_obs_fn[p] if p in _top_obs_fn else t,)
                    if eff_t is not None
                }
                if fn_node.name in func_param_decl_types
                else {}
            )
            _scan_scope_statements(
                fn_node.name,
                fn_node.body,
                inherited_types={},
                inherited_poison=set(top_data_vars),
                scope_params=_all_function_params(fn_node.args),
                param_init_types=p_init,
                in_function_name=fn_node.name,
                inherited_type_var_env=func_type_var_envs.get(fn_node.name),
                unshadowed_top_data_vars=set(top_data_vars),
            )

    # Scan signatures of isolated exempt functions strictly against module-level scope
    for fn_node in exempt_func_nodes:
        if fn_node.name in verified_self_audit_funcs or fn_node.name in tainted_funcs:
            continue
        sig_scope = f"{fn_node.name}<signature>"
        for dec in fn_node.decorator_list:
            backstop_roots.append((sig_scope, dec))
            _scan_signature_expr(sig_scope, dec, is_decorator=True)
        for d in fn_node.args.defaults:
            backstop_roots.append((sig_scope, d))
            _scan_signature_expr(sig_scope, d)
        for kd in fn_node.args.kw_defaults:
            if kd is not None:
                backstop_roots.append((sig_scope, kd))
                _scan_signature_expr(sig_scope, kd)
        if "type_params" in type(fn_node)._fields:
            for tp in fn_node.type_params:
                backstop_roots.append((sig_scope, tp))
                _scan_type_param(sig_scope, tp)
        if fn_node.returns is not None:
            backstop_roots.append((sig_scope, fn_node.returns))
            _scan_annotation_expr(sig_scope, fn_node.returns)
        for arg_n in _all_function_params(fn_node.args):
            if arg_n.annotation is not None:
                backstop_roots.append((sig_scope, arg_n.annotation))
                _scan_annotation_expr(sig_scope, arg_n.annotation)

    # Structural exhaustive ast.walk safety net: zero critical AST nodes inside audited roots may escape inspection
    _BACKSTOP_CRITICAL_TYPES = (
        ast.Call,
        ast.Attribute,
        ast.Name,
        ast.Import,
        ast.ImportFrom,
        ast.Subscript,
        ast.NamedExpr,
        ast.JoinedStr,
        ast.FormattedValue,
        ast.Constant,
        ast.TypeAlias,
        ast.Lambda,
        ast.ListComp,
        ast.SetComp,
        ast.DictComp,
        ast.GeneratorExp,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.TypeVar,
        ast.ParamSpec,
        ast.TypeVarTuple,
        ast.comprehension,
        ast.Match,
        ast.match_case,
        ast.With,
        ast.AsyncWith,
        ast.Try,
        ast.ExceptHandler,
        ast.For,
        ast.AsyncFor,
        ast.Assign,
        ast.AnnAssign,
        ast.AugAssign,
        ast.Delete,
        ast.Global,
        ast.Nonlocal,
        ast.Raise,
        ast.Return,
        ast.Yield,
        ast.YieldFrom,
        ast.Await,
    ) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())
    for root_scope, root_node in backstop_roots:
        for sub_n in ast.walk(root_node):
            if isinstance(sub_n, _BACKSTOP_CRITICAL_TYPES) and id(sub_n) not in visited_ast_ids:
                violations.append(
                    f"{root_scope}: unvisited AST node '{type(sub_n).__name__}' (line {getattr(sub_n, 'lineno', '?')}) caught by structural backstop"
                )

    violations.extend(convergence_failures)
    audited_functions = sorted(tainted_funcs)
    violations = sorted(set(violations))

    if violations and raise_on_failure:
        raise AssertionError("Phase 4 AST prime-free firewall FAILED:\n  - " + "\n  - ".join(violations))

    return {
        "passed": len(violations) == 0,
        "audited_functions": audited_functions,
        "n_audited_functions": len(audited_functions),
        "violations": violations,
    }
