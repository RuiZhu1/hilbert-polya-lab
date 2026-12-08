#!/usr/bin/env python3
"""
grh_lean_bridge_audit.py
========================
Read-only contract, toolchain, statement-AST, and bypass audit bridging the upstream
`lsernau/grh-lean` (`grh-compact`) formalization with `HilbertPolya.GRHLeanBridge`.

Safety guarantees (14 GiB RAM / OOM guardrail):
- Strictly read-only: never invokes `lake` or `lean` anywhere (especially never inside
  `sources/grh-lean/grh-compact/src/Lib`), never modifies `sources/grh-lean/`, and
  never performs network/remote git blob fetches.
- Accounts transparently for git sparse-checkout / blobless clones: scans every
  checked-out `.lean` file on disk (`221` files under `grh-compact/src/` when `Lib/`
  is sparse-excluded, or all `794` on a full checkout) and verifies the complete
  `794`-module (`573 Lib + 219 New + 2 Main/Statements`) upstream manifest from the
  local git tree.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

EXPECTED_LEAN_TOOLCHAIN = "leanprover/lean4:v4.35.0"
EXPECTED_MATHLIB_REV = "56a005855ea17e0b0958f73ec801ae140b0a1679"
EXPECTED_PERMITTED_AXIOMS = ["propext", "Quot.sound", "Classical.choice"]
EXPECTED_SHARED_PROPS = [
    "RiemannZetaZerosOnLine",
    "DirichletLNonvanishingRightOfHalf",
    "DirichletLZerosOnLine",
    "PrimitiveDirichletLZerosOnLine",
]
EXPECTED_COMPARATOR_THEOREMS = [
    "riemannHypothesis",
    "riemannZeta_eq_zero_re",
    "LFunction_ne_zero_of_half_lt_re",
    "LFunction_eq_zero_re",
    "LFunction_eq_zero_re_of_isPrimitive",
]
EXPECTED_BRIDGE_THEOREMS = [
    "riemannHypothesis_eq_statements",
    "riemannHypothesis_iff_statements",
    "zeta_zeros_on_line_of_dirichlet_nonvanishing",
    "riemannHypothesis_of_dirichlet_nonvanishing",
    "dirichletL_zero_iff_completedL_zero_of_re_pos",
    "dirichletL_zero_implies_primitive_exists",
    "primitive_dirichlet_zeros_on_line_of_nonvanishing",
    "dirichlet_zeros_on_line_of_primitive",
    "dirichlet_zeros_on_line_of_nonvanishing",
    "dirichlet_nonvanishing_right_of_half_of_zeros_on_line",
    "dirichlet_nonvanishing_right_of_half_iff_zeros_on_line",
    "dirichlet_zeros_on_line_iff_primitive",
    "dirichlet_nonvanishing_right_of_half_iff_primitive",
    "chiral_dirichlet_nonvanishing_right_of_half_of_primitive",
    "chiral_suzuki_denom_nonvanishing_closed_uhp_of_grh",
    "alpoge_grh_master_implies_hilbert_polya_suite",
]
CORE_ZERO_RH_FIREWALL_LEAN_FILES = [
    "ReversePositivity.lean",
    "LocalNoGo.lean",
    "SeesawReduction.lean",
    "ParityCombExpansion.lean",
    "Prime5GlobalPolySeesaw.lean",
    "UnitBoundaryLayer.lean",
    "SchattenKonigDeterminant.lean",
]
PHASE9_ZERO_RH_FIREWALL_LEAN_FILES = [
    "InKernelIntervalCAP.lean",
    "AlpogeEndgameBlueprint.lean",
    "DeBrangesCanonicalFoundation.lean",
    "IntrinsicOmegaZeroSystem.lean",
]
ZERO_RH_FIREWALL_LEAN_FILES = [
    *CORE_ZERO_RH_FIREWALL_LEAN_FILES,
    *PHASE9_ZERO_RH_FIREWALL_LEAN_FILES,
]
EXPECTED_UPSTREAM_RFL_THEOREMS = {
    "riemannZetaZerosOnLine_eq_statements": "RiemannZetaZerosOnLine",
    "dirichletLNonvanishingRightOfHalf_eq_statements": "DirichletLNonvanishingRightOfHalf",
    "dirichletLZerosOnLine_eq_statements": "DirichletLZerosOnLine",
    "primitiveDirichletLZerosOnLine_eq_statements": "PrimitiveDirichletLZerosOnLine",
}
EXPECTED_UPSTREAM_MAIN_SIGNATURES = {
    "riemannHypothesis": "RiemannHypothesis",
    "riemannZeta_eq_zero_re": "_root_.RiemannZetaZerosOnLine",
    "LFunction_ne_zero_of_half_lt_re": "_root_.DirichletLNonvanishingRightOfHalf",
    "LFunction_eq_zero_re": "_root_.DirichletLZerosOnLine",
    "LFunction_eq_zero_re_of_isPrimitive": "_root_.PrimitiveDirichletLZerosOnLine",
}
EXPECTED_UPSTREAM_DIRECT_LINK_THEOREMS = [
    *EXPECTED_UPSTREAM_RFL_THEOREMS.keys(),
    *EXPECTED_UPSTREAM_MAIN_SIGNATURES.keys(),
    "upstream_direct_grh_implies_hilbert_polya_suite",
]
BYPASS_KEYWORDS = ("sorry", "axiom", "opaque", "native_decide")

_LEAN_TOKEN_RE = re.compile(
    r":=|->|<-|↔|→|∀|∃|¬|≠|≤|≥|⟨|⟩|[A-Za-z_][A-Za-z0-9_'.]*|\d+|[^\s]"
)


def strip_lean_comments(source: str, *, strip_strings: bool = False) -> str:
    """
    Remove Lean 4 `--` line comments and nested `/- ... -/` block comments.

    Preserves newline counts so line positions remain interpretable, and respects
    double-quoted string literals so embedded `--` or `/-` do not start comments.
    """
    out: List[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_string = False

    while i < n:
        if block_depth > 0:
            if source.startswith("/-", i):
                block_depth += 1
                i += 2
            elif source.startswith("-/", i):
                block_depth -= 1
                i += 2
            else:
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            continue

        if in_string:
            ch = source[i]
            if ch == "\\" and i + 1 < n:
                if not strip_strings:
                    out.append(source[i : i + 2])
                i += 2
            elif ch == '"':
                in_string = False
                if not strip_strings:
                    out.append(ch)
                i += 1
            else:
                if not strip_strings:
                    out.append(ch)
                elif ch == "\n":
                    out.append("\n")
                i += 1
            continue

        if source.startswith("/-", i):
            block_depth += 1
            i += 2
        elif source.startswith("--", i):
            nl = source.find("\n", i)
            if nl == -1:
                break
            out.append("\n")
            i = nl + 1
        elif source[i] == '"':
            in_string = True
            out.append('""' if strip_strings else '"')
            i += 1
        else:
            out.append(source[i])
            i += 1

    return "".join(out)


def tokenize_lean(code: str) -> List[str]:
    """Tokenize comment-stripped Lean code for structural AST/token comparison."""
    return _LEAN_TOKEN_RE.findall(code)


def scan_bypass_keywords(source: str) -> Dict[str, int]:
    """Count uncommented, non-string occurrences of Lean proof bypass keywords."""
    cleaned = strip_lean_comments(source, strip_strings=True)
    counts: Dict[str, int] = {}
    for kw in BYPASS_KEYWORDS:
        hits = re.findall(rf"(?<![A-Za-z0-9_]){kw}(?![A-Za-z0-9_])", cleaned)
        if hits:
            counts[kw] = len(hits)
    return counts


def _extract_imports(code: str) -> List[str]:
    """Extract top-level `import ...` module names from comment-stripped Lean code."""
    imports: List[str] = []
    for line in code.splitlines():
        stripped = line.strip()
        if stripped.startswith("import "):
            imports.append(stripped[len("import ") :].strip())
    return imports


def _extract_named_declarations(
    code: str,
    kind: str,
) -> Dict[str, Dict[str, Any]]:
    """
    Extract top-level declarations (`def` or `theorem`) with normalized signature/body tokens.
    """
    header_re = re.compile(
        rf"(?m)^(?:@\[[^\]]+\]\s*)*(?:private\s+|protected\s+)?{kind}\s+([A-Za-z_][A-Za-z0-9_'.]*)\b"
    )
    end_marker_re = re.compile(
        r"(?m)^(?:@\[[^\]]+\]\s*)*(?:private\s+|protected\s+)?(?:def|theorem|lemma|end|namespace|section|structure|inductive)\b"
    )
    matches = list(header_re.finditer(code))
    decls: Dict[str, Dict[str, Any]] = {}

    for idx, m in enumerate(matches):
        name = m.group(1)
        start = m.end()
        next_limit = len(code)
        if idx + 1 < len(matches):
            next_limit = matches[idx + 1].start()
        end_m = end_marker_re.search(code, pos=start, endpos=next_limit)
        end = end_m.start() if end_m else next_limit

        raw_decl = code[m.start() : end].strip()
        body_part = code[start:end].strip()
        type_part = body_part.split(":=", 1)[0].strip() if ":=" in body_part else body_part
        rhs_part = body_part.split(":=", 1)[1].strip() if ":=" in body_part else ""

        tokens_full = tokenize_lean(raw_decl)
        tokens_type = tokenize_lean(type_part)
        decls[name] = {
            "raw": raw_decl,
            "normalized": " ".join(tokens_full),
            "tokens_full": tokens_full,
            "tokens_type": tokens_type,
            "type_normalized": " ".join(tokens_type),
            "rhs_tokens": tokenize_lean(rhs_part),
        }
    return decls


def check_toolchain_and_manifest(lab_root: Path) -> Dict[str, Any]:
    """Verify exact toolchain and `lake-manifest.json` Mathlib commit parity."""
    local_lean = lab_root / "lean"
    upstream_compact = lab_root / "sources" / "grh-lean" / "grh-compact"

    local_tc = (local_lean / "lean-toolchain").read_text(encoding="utf-8").strip()
    upstream_tc = (upstream_compact / "lean-toolchain").read_text(encoding="utf-8").strip()

    local_manifest = json.loads((local_lean / "lake-manifest.json").read_text(encoding="utf-8"))
    upstream_manifest = json.loads(
        (upstream_compact / "lake-manifest.json").read_text(encoding="utf-8")
    )

    local_pkgs = {pkg["name"]: pkg["rev"] for pkg in local_manifest.get("packages", [])}
    upstream_pkgs = {pkg["name"]: pkg["rev"] for pkg in upstream_manifest.get("packages", [])}

    local_mathlib_rev = local_pkgs.get("mathlib")
    upstream_mathlib_rev = upstream_pkgs.get("mathlib")

    passed = (
        local_tc == EXPECTED_LEAN_TOOLCHAIN
        and upstream_tc == EXPECTED_LEAN_TOOLCHAIN
        and local_tc == upstream_tc
        and local_mathlib_rev == EXPECTED_MATHLIB_REV
        and upstream_mathlib_rev == EXPECTED_MATHLIB_REV
        and local_pkgs == upstream_pkgs
    )
    return {
        "passed": passed,
        "local_toolchain": local_tc,
        "upstream_toolchain": upstream_tc,
        "toolchain_exact_match": local_tc == upstream_tc == EXPECTED_LEAN_TOOLCHAIN,
        "local_mathlib_rev": local_mathlib_rev,
        "upstream_mathlib_rev": upstream_mathlib_rev,
        "mathlib_rev_exact_match": (
            local_mathlib_rev == upstream_mathlib_rev == EXPECTED_MATHLIB_REV
        ),
        "package_count_local": len(local_pkgs),
        "package_count_upstream": len(upstream_pkgs),
        "all_packages_rev_match": local_pkgs == upstream_pkgs,
    }


def check_statements_and_comparator(lab_root: Path) -> Dict[str, Any]:
    """
    Parse and comment-strip upstream `Statements.lean`, `Challenge.lean`, `comparator.json`,
    `src/Main.lean`, and local `HilbertPolya/Statements.lean`, verifying 100% normalized
    token equality across all 4 shared `Prop` definitions and all 5 comparator theorems.
    """
    upstream_compact = lab_root / "sources" / "grh-lean" / "grh-compact"
    local_statements_path = lab_root / "lean" / "HilbertPolya" / "Statements.lean"
    upstream_statements_path = upstream_compact / "src" / "Statements.lean"
    challenge_path = upstream_compact / "Challenge.lean"
    main_path = upstream_compact / "src" / "Main.lean"
    comparator_path = upstream_compact / "comparator.json"

    local_stmt_code = strip_lean_comments(local_statements_path.read_text(encoding="utf-8"))
    upstream_stmt_code = strip_lean_comments(upstream_statements_path.read_text(encoding="utf-8"))
    challenge_code = strip_lean_comments(challenge_path.read_text(encoding="utf-8"))
    main_code = strip_lean_comments(main_path.read_text(encoding="utf-8"))
    comparator_cfg = json.loads(comparator_path.read_text(encoding="utf-8"))

    local_defs = _extract_named_declarations(local_stmt_code, "def")
    upstream_defs = _extract_named_declarations(upstream_stmt_code, "def")

    prop_comparisons: Dict[str, Dict[str, Any]] = {}
    all_props_equal = True
    for prop_name in EXPECTED_SHARED_PROPS:
        in_local = prop_name in local_defs
        in_upstream = prop_name in upstream_defs
        tok_eq = (
            in_local
            and in_upstream
            and local_defs[prop_name]["tokens_full"] == upstream_defs[prop_name]["tokens_full"]
        )
        norm_eq = (
            in_local
            and in_upstream
            and local_defs[prop_name]["normalized"] == upstream_defs[prop_name]["normalized"]
        )
        prop_ok = in_local and in_upstream and tok_eq and norm_eq
        all_props_equal = all_props_equal and prop_ok
        prop_comparisons[prop_name] = {
            "in_local": in_local,
            "in_upstream": in_upstream,
            "token_equal": tok_eq,
            "normalized_equal": norm_eq,
            "token_count": len(local_defs[prop_name]["tokens_full"]) if in_local else 0,
        }

    local_stmt_imports = _extract_imports(local_stmt_code)
    upstream_stmt_imports = _extract_imports(upstream_stmt_code)
    challenge_imports = _extract_imports(challenge_code)
    main_imports = _extract_imports(main_code)

    challenge_thms = _extract_named_declarations(challenge_code, "theorem")
    main_thms = _extract_named_declarations(main_code, "theorem")

    theorem_type_comparisons: Dict[str, Dict[str, Any]] = {}
    all_challenge_main_match = True
    for thm_name in EXPECTED_COMPARATOR_THEOREMS:
        in_challenge = thm_name in challenge_thms
        in_main = thm_name in main_thms
        type_eq = (
            in_challenge
            and in_main
            and challenge_thms[thm_name]["tokens_type"] == main_thms[thm_name]["tokens_type"]
        )
        challenge_has_sorry = (
            in_challenge and "sorry" in challenge_thms[thm_name]["rhs_tokens"]
        )
        main_has_sorry = in_main and "sorry" in main_thms[thm_name]["rhs_tokens"]
        thm_ok = in_challenge and in_main and type_eq and challenge_has_sorry and not main_has_sorry
        all_challenge_main_match = all_challenge_main_match and thm_ok
        theorem_type_comparisons[thm_name] = {
            "in_challenge": in_challenge,
            "in_main": in_main,
            "type_token_equal": type_eq,
            "challenge_is_sorry_stub": challenge_has_sorry,
            "main_has_sorry": main_has_sorry,
        }

    main_bypasses = scan_bypass_keywords(main_path.read_text(encoding="utf-8"))
    local_stmt_bypasses = scan_bypass_keywords(local_statements_path.read_text(encoding="utf-8"))
    upstream_stmt_bypasses = scan_bypass_keywords(upstream_statements_path.read_text(encoding="utf-8"))
    challenge_bypasses = scan_bypass_keywords(challenge_path.read_text(encoding="utf-8"))

    comparator_ok = (
        comparator_cfg.get("challenge_module") == "Challenge"
        and comparator_cfg.get("solution_module") == "Main"
        and comparator_cfg.get("theorem_names") == EXPECTED_COMPARATOR_THEOREMS
        and comparator_cfg.get("definition_names") == []
        and comparator_cfg.get("permitted_axioms") == EXPECTED_PERMITTED_AXIOMS
        and comparator_cfg.get("enable_nanoda") is True
    )

    passed = (
        all_props_equal
        and local_stmt_imports == ["Mathlib"]
        and upstream_stmt_imports == ["Mathlib"]
        and challenge_imports == ["Statements"]
        and main_imports == ["New.Main"]
        and comparator_ok
        and all_challenge_main_match
        and len(main_thms) == len(EXPECTED_COMPARATOR_THEOREMS)
        and len(challenge_thms) == len(EXPECTED_COMPARATOR_THEOREMS)
        and main_bypasses == {}
        and local_stmt_bypasses == {}
        and upstream_stmt_bypasses == {}
        and challenge_bypasses == {"sorry": len(EXPECTED_COMPARATOR_THEOREMS)}
    )

    return {
        "passed": passed,
        "shared_props_all_equal": all_props_equal,
        "shared_props": prop_comparisons,
        "local_statements_imports": local_stmt_imports,
        "upstream_statements_imports": upstream_stmt_imports,
        "challenge_imports": challenge_imports,
        "main_imports": main_imports,
        "comparator_config": comparator_cfg,
        "comparator_contract_valid": comparator_ok,
        "permitted_axioms": comparator_cfg.get("permitted_axioms", []),
        "theorem_type_comparisons": theorem_type_comparisons,
        "main_bypasses": main_bypasses,
        "local_statements_bypasses": local_stmt_bypasses,
        "upstream_statements_bypasses": upstream_stmt_bypasses,
        "challenge_bypasses": challenge_bypasses,
    }


def _run_git_readonly(repo_dir: Path, args: Sequence[str]) -> str:
    """Execute a strictly local read-only git inspection command."""
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def scan_upstream_grh_compact_modules(lab_root: Path) -> Dict[str, Any]:
    """
    Scan all checked-out `.lean` modules under `sources/grh-lean/grh-compact/src/`
    for uncommented `sorry`/`axiom`/`opaque`/`native_decide`, and confirm the full
    794-module (`573 Lib + 219 New + 2 Main/Statements`) upstream manifest via local
    git tree/index metadata (without modifying or fetching `sources/grh-lean`).
    """
    upstream_repo = lab_root / "sources" / "grh-lean"
    upstream_src = upstream_repo / "grh-compact" / "src"

    on_disk_files = sorted(upstream_src.rglob("*.lean"))
    disk_rel_paths = [
        p.relative_to(upstream_src).as_posix() for p in on_disk_files
    ]
    disk_lib = [rp for rp in disk_rel_paths if rp.startswith("Lib/")]
    disk_new = [rp for rp in disk_rel_paths if rp.startswith("New/")]
    disk_root = [rp for rp in disk_rel_paths if "/" not in rp]

    bypass_violations: Dict[str, Dict[str, int]] = {}
    total_disk_lines = 0
    for fpath in on_disk_files:
        raw = fpath.read_text(encoding="utf-8")
        total_disk_lines += raw.count("\n") + (1 if raw and not raw.endswith("\n") else 0)
        hits = scan_bypass_keywords(raw)
        if hits:
            bypass_violations[fpath.relative_to(upstream_src).as_posix()] = hits

    ls_tree_out = _run_git_readonly(
        upstream_repo, ["ls-tree", "-r", "--name-only", "HEAD", "grh-compact/src/"]
    )
    git_tree_lean = [ln for ln in ls_tree_out.splitlines() if ln.endswith(".lean")]
    git_tree_lib = [ln for ln in git_tree_lean if ln.startswith("grh-compact/src/Lib/")]
    git_tree_new = [ln for ln in git_tree_lean if ln.startswith("grh-compact/src/New/")]
    git_tree_root = [
        ln for ln in git_tree_lean if "/" not in ln[len("grh-compact/src/") :]
    ]

    ls_files_v_out = _run_git_readonly(
        upstream_repo, ["ls-files", "-v", "grh-compact/src/"]
    )
    skip_worktree_lean = [
        ln[2:]
        for ln in ls_files_v_out.splitlines()
        if ln.startswith("S ") and ln.endswith(".lean")
    ]
    checked_out_index_lean = [
        ln[2:]
        for ln in ls_files_v_out.splitlines()
        if ln.startswith("H ") and ln.endswith(".lean")
    ]

    is_sparse = (
        _run_git_readonly(
            upstream_repo, ["config", "--default", "false", "--bool", "core.sparsecheckout"]
        ).strip()
        == "true"
    )
    partial_filter = _run_git_readonly(
        upstream_repo, ["config", "--default", "", "--get", "remote.origin.partialclonefilter"]
    ).strip()

    expected_checked_out_match = (
        len(disk_new) == 219
        and len(disk_root) == 2
        and len(on_disk_files) in (221, 794)
    )
    git_counts_ok = (
        len(git_tree_lean) == 794
        and len(git_tree_lib) == 573
        and len(git_tree_new) == 219
        and len(git_tree_root) == 2
        and len(skip_worktree_lean) + len(checked_out_index_lean) == 794
    )

    passed = (
        len(bypass_violations) == 0
        and expected_checked_out_match
        and git_counts_ok
    )

    return {
        "passed": passed,
        "git_tree_total_modules": len(git_tree_lean),
        "git_tree_lib_modules": len(git_tree_lib),
        "git_tree_new_modules": len(git_tree_new),
        "git_tree_root_modules": len(git_tree_root),
        "checked_out_modules_scanned": len(on_disk_files),
        "checked_out_lib_modules": len(disk_lib),
        "checked_out_new_modules": len(disk_new),
        "checked_out_root_modules": len(disk_root),
        "checked_out_lines_scanned": total_disk_lines,
        "sparse_checkout_enabled": is_sparse,
        "partial_clone_filter": partial_filter,
        "sparse_excluded_lib_modules": len(skip_worktree_lean),
        "bypass_violations": bypass_violations,
    }


def check_lakefile_upstream_statements_mount(lab_root: Path) -> Dict[str, Any]:
    """
    Audit `lean/lakefile.toml` to confirm the live read-only upstream `Statements`
    library mount (`srcDir = "../sources/grh-lean/grh-compact/src"`, `globs = ["Statements"]`)
    is configured safely without mounting `Lib` or `New` on 14 GiB workstations, and
    verify `src/scripts/link_upstream_grh_bigmem.sh` exists with its memory guard.
    """
    local_lean = lab_root / "lean"
    lakefile_path = local_lean / "lakefile.toml"
    cfg = tomllib.loads(lakefile_path.read_text(encoding="utf-8"))

    default_targets = cfg.get("defaultTargets", [])
    lean_options = cfg.get("leanOptions", {})
    lean_libs = cfg.get("lean_lib", [])
    lib_by_name = {lib.get("name"): lib for lib in lean_libs if isinstance(lib, dict)}

    stmt_lib = lib_by_name.get("Statements")
    expected_src_dir_raw = "../sources/grh-lean/grh-compact/src"
    expected_src_dir_resolved = (
        lab_root / "sources" / "grh-lean" / "grh-compact" / "src"
    ).resolve()

    stmt_src_dir_raw = stmt_lib.get("srcDir") if stmt_lib else None
    stmt_src_dir_resolved = (
        (local_lean / stmt_src_dir_raw).resolve()
        if isinstance(stmt_src_dir_raw, str)
        else None
    )
    stmt_globs = stmt_lib.get("globs") if stmt_lib else None
    stmt_file_exists = (
        stmt_src_dir_resolved is not None
        and (stmt_src_dir_resolved / "Statements.lean").is_file()
    )

    heavy_targets_mounted = any(
        name in lib_by_name or name in default_targets
        for name in ("Lib", "New", "Main")
    )
    lean_options_ok = (
        lean_options.get("autoImplicit") is False
        and lean_options.get("relaxedAutoImplicit") is False
    )
    default_targets_ok = default_targets == ["HilbertPolya"]

    bigmem_script = lab_root / "src" / "scripts" / "link_upstream_grh_bigmem.sh"
    bigmem_exists = bigmem_script.is_file()
    bigmem_exec = bigmem_exists and os.access(bigmem_script, os.X_OK)
    bigmem_text = bigmem_script.read_text(encoding="utf-8") if bigmem_exists else ""
    bigmem_has_mem_guard = (
        "/proc/meminfo" in bigmem_text
        and "62914560" in bigmem_text
        and "--dry-run" in bigmem_text
        and "lake build New.Main" in bigmem_text
    )

    statements_mount_ok = (
        stmt_lib is not None
        and stmt_src_dir_raw == expected_src_dir_raw
        and stmt_src_dir_resolved == expected_src_dir_resolved
        and stmt_globs == ["Statements"]
        and stmt_file_exists
    )

    passed = (
        statements_mount_ok
        and default_targets_ok
        and lean_options_ok
        and not heavy_targets_mounted
        and bigmem_exists
        and bigmem_exec
        and bigmem_has_mem_guard
    )

    return {
        "passed": passed,
        "lakefile_path": str(lakefile_path),
        "default_targets": default_targets,
        "default_targets_ok": default_targets_ok,
        "lean_options_ok": lean_options_ok,
        "heavy_targets_mounted": heavy_targets_mounted,
        "statements_mount_present": stmt_lib is not None,
        "statements_src_dir": stmt_src_dir_raw,
        "statements_src_dir_resolved": (
            str(stmt_src_dir_resolved) if stmt_src_dir_resolved else None
        ),
        "statements_globs": stmt_globs,
        "statements_file_exists": stmt_file_exists,
        "statements_mount_ok": statements_mount_ok,
        "bigmem_script_path": str(bigmem_script),
        "bigmem_script_executable": bigmem_exec,
        "bigmem_script_guarded": bigmem_has_mem_guard,
    }


def check_upstream_direct_link(lab_root: Path) -> Dict[str, Any]:
    """
    Audit `lean/HilbertPolya/UpstreamDirectLink.lean` to verify live `import Statements`
    and `import HilbertPolya.GRHLeanBridge`, `rfl` definitional equalities between
    `_root_.*` and `HilbertPolya.Statements.*`, all 5 `Main.lean` theorem signatures,
    and `upstream_direct_grh_implies_hilbert_polya_suite` with zero bypass keywords.
    """
    link_path = lab_root / "lean" / "HilbertPolya" / "UpstreamDirectLink.lean"
    if not link_path.is_file():
        return {
            "passed": False,
            "path": str(link_path),
            "exists": False,
        }

    raw = link_path.read_text(encoding="utf-8")
    code = strip_lean_comments(raw, strip_strings=True)
    imports = _extract_imports(code)
    theorems = _extract_named_declarations(code, "theorem")
    bypasses = scan_bypass_keywords(raw)
    has_auto_implicit_false = "set_option autoImplicit false" in code

    forbidden_heavy_imports = {"New.Main", "New", "Lib", "Main"}
    heavy_imports_found = [imp for imp in imports if imp in forbidden_heavy_imports]
    imports_ok = (
        "Statements" in imports
        and "HilbertPolya.GRHLeanBridge" in imports
        and not heavy_imports_found
    )

    missing_theorems = [
        t for t in EXPECTED_UPSTREAM_DIRECT_LINK_THEOREMS if t not in theorems
    ]

    rfl_checks: Dict[str, Dict[str, Any]] = {}
    all_rfl_ok = True
    for thm_name, prop_name in EXPECTED_UPSTREAM_RFL_THEOREMS.items():
        decl = theorems.get(thm_name)
        if decl is None:
            rfl_checks[thm_name] = {"present": False, "is_rfl": False, "matches_prop": False}
            all_rfl_ok = False
            continue
        type_toks = decl["tokens_type"]
        is_rfl = decl["rhs_tokens"] == ["rfl"]
        matches_prop = (
            f"_root_.{prop_name}" in type_toks
            and f"HilbertPolya.Statements.{prop_name}" in type_toks
            and "=" in type_toks
        )
        ok = is_rfl and matches_prop
        all_rfl_ok = all_rfl_ok and ok
        rfl_checks[thm_name] = {
            "present": True,
            "is_rfl": is_rfl,
            "matches_prop": matches_prop,
        }

    main_sig_checks: Dict[str, Dict[str, Any]] = {}
    all_main_sigs_ok = True
    for thm_name, expected_ret in EXPECTED_UPSTREAM_MAIN_SIGNATURES.items():
        decl = theorems.get(thm_name)
        if decl is None:
            main_sig_checks[thm_name] = {
                "present": False,
                "takes_upstream_grh": False,
                "returns_expected_type": False,
            }
            all_main_sigs_ok = False
            continue
        type_toks = decl["tokens_type"]
        takes_upstream_grh = "_root_.DirichletLNonvanishingRightOfHalf" in type_toks
        returns_expected = expected_ret in type_toks
        ok = takes_upstream_grh and returns_expected
        all_main_sigs_ok = all_main_sigs_ok and ok
        main_sig_checks[thm_name] = {
            "present": True,
            "takes_upstream_grh": takes_upstream_grh,
            "returns_expected_type": returns_expected,
        }

    suite_decl = theorems.get("upstream_direct_grh_implies_hilbert_polya_suite")
    suite_ok = (
        suite_decl is not None
        and "_root_.DirichletLNonvanishingRightOfHalf" in suite_decl["tokens_type"]
        and "HilbertPolya.GRHLeanBridge.alpoge_grh_master_implies_hilbert_polya_suite"
        in suite_decl["rhs_tokens"]
    )

    passed = (
        has_auto_implicit_false
        and imports_ok
        and not missing_theorems
        and all_rfl_ok
        and all_main_sigs_ok
        and suite_ok
        and bypasses == {}
    )

    return {
        "passed": passed,
        "path": str(link_path),
        "exists": True,
        "has_auto_implicit_false": has_auto_implicit_false,
        "imports": imports,
        "imports_ok": imports_ok,
        "heavy_imports_found": heavy_imports_found,
        "theorem_count": len(theorems),
        "theorem_names": list(theorems.keys()),
        "missing_expected_theorems": missing_theorems,
        "rfl_equality_checks": rfl_checks,
        "all_rfl_equalities_ok": all_rfl_ok,
        "main_signature_checks": main_sig_checks,
        "all_main_signatures_ok": all_main_sigs_ok,
        "suite_discharge_ok": suite_ok,
        "bypasses": bypasses,
    }


def check_local_grh_lean_bridge_and_firewalls(
    lab_root: Path,
    *,
    require_all_firewalls: bool = False,
) -> Dict[str, Any]:
    """
    Audit `lean/HilbertPolya/GRHLeanBridge.lean` and confirm Zero-RH Lean firewall
    modules remain strictly isolated from `Statements`, `GlobalInfiniteHorizon`,
    `GRHLeanBridge`, `UpstreamDirectLink`, and `grh-lean`.
    """
    hilbert_dir = lab_root / "lean" / "HilbertPolya"
    bridge_path = hilbert_dir / "GRHLeanBridge.lean"
    bridge_raw = bridge_path.read_text(encoding="utf-8")
    bridge_code = strip_lean_comments(bridge_raw)

    bridge_imports = _extract_imports(bridge_code)
    bridge_theorems = _extract_named_declarations(bridge_code, "theorem")
    bridge_bypasses = scan_bypass_keywords(bridge_raw)
    has_auto_implicit_false = "set_option autoImplicit false" in bridge_code

    missing_theorems = [t for t in EXPECTED_BRIDGE_THEOREMS if t not in bridge_theorems]

    firewall_violations: Dict[str, List[str]] = {}
    firewall_modules_checked: List[str] = []
    firewall_modules_pending: List[str] = []
    firewall_missing_required: List[str] = []
    forbidden_firewall_tokens = (
        "Statements",
        "GRHLeanBridge",
        "UpstreamDirectLink",
        "GlobalInfiniteHorizon",
        "RiemannZetaZerosOnLine",
        "DirichletLZerosOnLine",
        "PrimitiveDirichletLZerosOnLine",
        "grh-lean",
    )
    for fname in ZERO_RH_FIREWALL_LEAN_FILES:
        fpath = hilbert_dir / fname
        if not fpath.is_file():
            if fname in CORE_ZERO_RH_FIREWALL_LEAN_FILES or require_all_firewalls:
                firewall_missing_required.append(fname)
            else:
                firewall_modules_pending.append(fname)
            continue
        fcode = strip_lean_comments(fpath.read_text(encoding="utf-8"), strip_strings=True)
        hits = [tok for tok in forbidden_firewall_tokens if tok in fcode]
        if hits:
            firewall_violations[fname] = hits
        firewall_modules_checked.append(fname)

    passed = (
        has_auto_implicit_false
        and "HilbertPolya.PostGRHSumRuleAndHyperfunction" in bridge_imports
        and len(bridge_theorems) >= 10
        and not missing_theorems
        and bridge_bypasses == {}
        and firewall_violations == {}
        and firewall_missing_required == []
    )

    return {
        "passed": passed,
        "bridge_path": str(bridge_path),
        "has_auto_implicit_false": has_auto_implicit_false,
        "bridge_imports": bridge_imports,
        "bridge_theorem_count": len(bridge_theorems),
        "bridge_theorem_names": list(bridge_theorems.keys()),
        "missing_expected_theorems": missing_theorems,
        "bridge_bypasses": bridge_bypasses,
        "firewall_modules_checked": firewall_modules_checked,
        "firewall_modules_pending": firewall_modules_pending,
        "firewall_missing_required": firewall_missing_required,
        "firewall_violations": firewall_violations,
    }


def run_grh_lean_bridge_audit(
    lab_root: Optional[Path] = None,
    *,
    require_all_firewalls: bool = False,
) -> Dict[str, Any]:
    """
    Run the complete read-only `grh-lean` <-> `HilbertPolya` contract, AST/token,
    lakefile live mount, `UpstreamDirectLink`, bypass, and firewall audit, returning
    a structured verification report dict.
    """
    root = Path(lab_root) if lab_root is not None else Path(__file__).resolve().parents[2]
    toolchain_manifest = check_toolchain_and_manifest(root)
    statements_comparator = check_statements_and_comparator(root)
    upstream_modules = scan_upstream_grh_compact_modules(root)
    lakefile_mount = check_lakefile_upstream_statements_mount(root)
    upstream_direct_link = check_upstream_direct_link(root)
    local_bridge = check_local_grh_lean_bridge_and_firewalls(
        root, require_all_firewalls=require_all_firewalls
    )

    all_passed = (
        toolchain_manifest["passed"]
        and statements_comparator["passed"]
        and upstream_modules["passed"]
        and lakefile_mount["passed"]
        and upstream_direct_link["passed"]
        and local_bridge["passed"]
    )
    return {
        "passed": all_passed,
        "lab_root": str(root),
        "toolchain_and_manifest": toolchain_manifest,
        "statements_and_comparator": statements_comparator,
        "upstream_grh_compact_modules": upstream_modules,
        "lakefile_statements_mount": lakefile_mount,
        "upstream_direct_link": upstream_direct_link,
        "local_grh_lean_bridge": local_bridge,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Read-only audit of upstream grh-lean <-> HilbertPolya contract bridge."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full structured JSON verification report.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run strictly read-only audit in dry-run inspection mode (no side effects).",
    )
    parser.add_argument(
        "--require-all-firewalls",
        action="store_true",
        help="Require all 11 Zero-RH firewall Lean modules (including Phase 9 files) to exist.",
    )
    args = parser.parse_args()

    report = run_grh_lean_bridge_audit(require_all_firewalls=args.require_all_firewalls)
    if args.dry_run:
        report = {**report, "dry_run": True}
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        tm = report["toolchain_and_manifest"]
        sc = report["statements_and_comparator"]
        um = report["upstream_grh_compact_modules"]
        lm = report["lakefile_statements_mount"]
        udl = report["upstream_direct_link"]
        lb = report["local_grh_lean_bridge"]
        banner = (
            "=== GRH-Lean Bridge Read-Only Audit [dry-run] ==="
            if args.dry_run
            else "=== GRH-Lean Bridge Read-Only Audit ==="
        )
        print(banner)
        print(
            f"Toolchain & Mathlib parity : passed={tm['passed']} "
            f"({tm['local_toolchain']}, mathlib={tm['local_mathlib_rev'][:8]})"
        )
        print(
            f"Statements & Comparator    : passed={sc['passed']} "
            f"(4/4 shared Props token-equal={sc['shared_props_all_equal']}, "
            f"axioms={sc['permitted_axioms']})"
        )
        print(
            f"Upstream grh-compact scan  : passed={um['passed']} "
            f"(git_tree={um['git_tree_total_modules']} = "
            f"{um['git_tree_lib_modules']} Lib + {um['git_tree_new_modules']} New + "
            f"{um['git_tree_root_modules']} Root; "
            f"on_disk_scanned={um['checked_out_modules_scanned']}, "
            f"bypass_hits={len(um['bypass_violations'])})"
        )
        print(
            f"Lakefile Statements mount  : passed={lm['passed']} "
            f"(mount={lm['statements_mount_ok']}, "
            f"globs={lm['statements_globs']}, "
            f"bigmem_guard={lm['bigmem_script_guarded']})"
        )
        print(
            f"UpstreamDirectLink audit   : passed={udl['passed']} "
            f"(theorems={udl.get('theorem_count', 0)}, "
            f"rfl_4_4={udl.get('all_rfl_equalities_ok')}, "
            f"main_5_5={udl.get('all_main_signatures_ok')}, "
            f"suite={udl.get('suite_discharge_ok')}, "
            f"bypasses={udl.get('bypasses')})"
        )
        print(
            f"Local GRHLeanBridge audit  : passed={lb['passed']} "
            f"(theorems={lb['bridge_theorem_count']}, "
            f"checked_firewalls={len(lb['firewall_modules_checked'])}, "
            f"pending_firewalls={lb['firewall_modules_pending']}, "
            f"bypasses={lb['bridge_bypasses']}, "
            f"firewall_violations={lb['firewall_violations']})"
        )
    if not report["passed"]:
        raise SystemExit(1)
