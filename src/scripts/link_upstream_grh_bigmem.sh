#!/usr/bin/env bash
# link_upstream_grh_bigmem.sh
# ===========================
# Big-memory (>= 64 GiB RAM) verification script for full upstream lsernau/grh-lean
# sparse-unhide, `lake build New.Main`, and direct `import New.Main` verification
# wired into `HilbertPolya.UpstreamDirectLink`.
#
# Safety guardrails:
# - Strictly checks `/proc/meminfo` `MemTotal >= 60 GiB` (62914560 kB) before running
#   any `git sparse-checkout disable`, `lake`, or `lean` commands.
# - Supports `--dry-run` on 14-16 GiB workstations without touching `sources/grh-lean/`
#   or invoking `lake`/`lean`.

set -euo pipefail

DRY_RUN=0
MIN_MEM_GIB=60
MIN_MEM_KB=62914560 # Default 60 GiB = 62914560 KiB

usage() {
  cat <<'EOF'
Usage: link_upstream_grh_bigmem.sh [--min-mem-gib <INT>] [--dry-run] [--help]

Automates on big-memory hosts (default >= 60 GiB RAM; configurable down to 24 GiB
via --min-mem-gib matching grh-compact README build specs):
  1. Full sparse-unhide of `sources/grh-lean` (all 794 grh-compact/src modules).
  2. `lake exe cache get && lake build New.Main && lake build Main` in `sources/grh-lean/grh-compact`.
  3. Direct `import New.Main` + `#print axioms` verification, plus `scripts/PrintAxioms.lean`.
  4. Local `HilbertPolya.AxiomCheck` (297 decls) + cross-package
     `import New.Main` + `import HilbertPolya.UpstreamDirectLink` discharge check.
  5. Read-only `src/core/grh_lean_bridge_audit.py` confirmation.

Options:
  --min-mem-gib <INT>  Minimum /proc/meminfo MemTotal in GiB (integer >= 24, default 60).
  --dry-run            Inspect `/proc/meminfo` and repository paths and print the exact
                       commands without modifying `sources/grh-lean/` or running `lake`/`lean`.
  -h, --help           Show this help message and exit.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --min-mem-gib)
      if [[ $# -lt 2 || ! "$2" =~ ^[0-9]+$ || "$2" -lt 24 ]]; then
        echo "ERROR: --min-mem-gib requires an integer >= 24 (got '${2:-}')." >&2
        exit 2
      fi
      MIN_MEM_GIB="$2"
      MIN_MEM_KB=$((MIN_MEM_GIB * 1024 * 1024))
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAB_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
UPSTREAM_REPO="$LAB_ROOT/sources/grh-lean"
UPSTREAM_COMPACT="$UPSTREAM_REPO/grh-compact"
LOCAL_LEAN="$LAB_ROOT/lean"

if [[ ! -r /proc/meminfo ]]; then
  echo "ERROR: /proc/meminfo is not readable; cannot verify MemTotal >= ${MIN_MEM_GIB} GiB safety guard." >&2
  exit 1
fi

MEM_TOTAL_KB="$(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo)"
if [[ -z "$MEM_TOTAL_KB" || ! "$MEM_TOTAL_KB" =~ ^[0-9]+$ ]]; then
  echo "ERROR: Could not parse MemTotal from /proc/meminfo." >&2
  exit 1
fi
MEM_TOTAL_GIB="$(awk -v kb="$MEM_TOTAL_KB" 'BEGIN {printf "%.2f", kb / 1048576.0}')"

echo "=== Upstream grh-lean Big-Memory Link & Verification ==="
echo "Lab root          : $LAB_ROOT"
echo "Upstream repo     : $UPSTREAM_REPO"
echo "grh-compact dir   : $UPSTREAM_COMPACT"
echo "Local Lean dir    : $LOCAL_LEAN"
echo "Host MemTotal     : ${MEM_TOTAL_GIB} GiB (${MEM_TOTAL_KB} kB)"
echo "Required MemTotal : >= ${MIN_MEM_GIB}.00 GiB (${MIN_MEM_KB} kB)"

if [[ "$MEM_TOTAL_KB" -lt "$MIN_MEM_KB" ]]; then
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] SAFETY NOTICE: Host MemTotal (${MEM_TOTAL_GIB} GiB) < ${MIN_MEM_GIB} GiB; live mode would abort to prevent OOM."
  else
    echo "ERROR: Aborting to protect workstation against OOM: MemTotal=${MEM_TOTAL_GIB} GiB (${MEM_TOTAL_KB} kB) < ${MIN_MEM_GIB} GiB (${MIN_MEM_KB} kB)." >&2
    echo "       Full grh-lean Lib/New.Main build requires >= ${MIN_MEM_GIB} GiB RAM. Pass --dry-run on smaller hosts." >&2
    exit 1
  fi
else
  echo "Memory check      : PASS (${MEM_TOTAL_GIB} GiB >= ${MIN_MEM_GIB} GiB)"
fi

if [[ ! -d "$UPSTREAM_REPO/.git" && ! -f "$UPSTREAM_REPO/.git" ]]; then
  echo "ERROR: Upstream submodule directory missing: $UPSTREAM_REPO" >&2
  exit 1
fi
if [[ ! -f "$UPSTREAM_COMPACT/lakefile.toml" ]]; then
  echo "ERROR: Missing upstream lakefile: $UPSTREAM_COMPACT/lakefile.toml" >&2
  exit 1
fi
if [[ ! -f "$LOCAL_LEAN/lakefile.toml" || ! -f "$LOCAL_LEAN/HilbertPolya/UpstreamDirectLink.lean" ]]; then
  echo "ERROR: Missing local Lean bridge files under $LOCAL_LEAN" >&2
  exit 1
fi

UPSTREAM_STATUS="$(git -C "$UPSTREAM_REPO" status --porcelain)"
if [[ -n "$UPSTREAM_STATUS" ]]; then
  echo "ERROR: sources/grh-lean has uncommitted changes; refusing to proceed:" >&2
  echo "$UPSTREAM_STATUS" >&2
  exit 1
fi

ELAN_BIN="${ELAN_BIN:-$HOME/.elan/bin}"
if [[ -x "$ELAN_BIN/lake" ]]; then
  LAKE_BIN="$ELAN_BIN/lake"
elif command -v lake >/dev/null 2>&1; then
  LAKE_BIN="$(command -v lake)"
else
  LAKE_BIN="$ELAN_BIN/lake"
fi

if [[ -n "${PYTHON_BIN:-}" ]]; then
  :
elif [[ -x "/home/marcelo-group/miniconda3/envs/quantumcomputing/bin/python" ]]; then
  PYTHON_BIN="/home/marcelo-group/miniconda3/envs/quantumcomputing/bin/python"
else
  PYTHON_BIN="$(command -v python3)"
fi

ON_DISK_COUNT="$(find "$UPSTREAM_COMPACT/src" -name '*.lean' | wc -l | tr -d ' ')"
echo "Current grh-compact/src/*.lean on disk: $ON_DISK_COUNT"
echo "Resolved LAKE_BIN : $LAKE_BIN"
echo "Resolved PYTHON   : $PYTHON_BIN"

if [[ "$DRY_RUN" -eq 1 ]]; then
  cat <<EOF
[dry-run] Planned big-memory execution pipeline (no files modified, no lake/lean executed):
  Step 1 [sparse-unhide]:
    git -C "$UPSTREAM_REPO" sparse-checkout disable
    verify find "$UPSTREAM_COMPACT/src" -name '*.lean' count == 794 (573 Lib + 219 New + 2 Main/Statements)
    verify git -C "$UPSTREAM_REPO" status --porcelain is empty
  Step 2 [upstream build]:
    cd "$UPSTREAM_COMPACT"
    "$LAKE_BIN" exe cache get
    "$LAKE_BIN" build New.Main
    "$LAKE_BIN" build Main
  Step 3 [direct import New.Main verification]:
    cd "$UPSTREAM_COMPACT"
    "$LAKE_BIN" env lean <tmp_direct_new_main_check.lean>
      (imports New.Main & Statements; checks New.grh, New.zeros_on_line, New.zeta_zeros_on_line;
       verifies #print axioms contains only [propext, Classical.choice, Quot.sound])
    "$LAKE_BIN" env lean scripts/PrintAxioms.lean
  Step 4 [local AxiomCheck + UpstreamDirectLink cross-package verification]:
    cd "$LOCAL_LEAN"
    "$LAKE_BIN" exe cache get
    "$LAKE_BIN" build Statements
    "$LAKE_BIN" build HilbertPolya.UpstreamDirectLink
    "$LAKE_BIN" build HilbertPolya.AxiomCheck
    "$LAKE_BIN" env lean HilbertPolya/AxiomCheck.lean  (verifies all 297 local checks)
    verify combined import New.Main + HilbertPolya.UpstreamDirectLink discharging
      HilbertPolya.UpstreamDirectLink.upstream_direct_grh_implies_hilbert_polya_suite New.grh
  Step 5 [read-only contract audit]:
    "$PYTHON_BIN" -W error "$LAB_ROOT/src/core/grh_lean_bridge_audit.py"
EOF
  exit 0
fi

if [[ ! -x "$LAKE_BIN" ]]; then
  echo "ERROR: lake binary not found/executable: $LAKE_BIN" >&2
  exit 1
fi

ulimit -s unlimited 2>/dev/null || true

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

check_axioms_output() {
  local label="$1"
  local min_count="$2"
  local output="$3"
  "$PYTHON_BIN" - "$label" "$min_count" "$output" <<'PY'
import re
import sys

label, min_count_str, out = sys.argv[1], sys.argv[2], sys.argv[3]
min_count = int(min_count_str)
allowed = {"propext", "Classical.choice", "Quot.sound"}
entries = re.findall(
    r"'([^']+)'\s+(?:(does not depend on any axioms)|depends on axioms:\s*\[(.*?)\])",
    out,
    re.DOTALL,
)
if len(entries) < min_count:
    raise SystemExit(
        f"[{label}] Expected >= {min_count} '#print axioms' declarations, got {len(entries)}"
    )
for decl, no_axioms, bracket_body in entries:
    if no_axioms:
        continue
    axioms = {tok.strip() for tok in bracket_body.split(",") if tok.strip()}
    bad = axioms - allowed
    if bad:
        raise SystemExit(f"[{label}] Forbidden axioms {bad} in '{decl}': {axioms}")
print(f"Axiom verification passed for {label}: {len(entries)} declarations.")
PY
}

echo "[1/5] Performing full sparse-unhide of sources/grh-lean ..."
git -C "$UPSTREAM_REPO" sparse-checkout disable
UNHIDDEN_COUNT="$(find "$UPSTREAM_COMPACT/src" -name '*.lean' | wc -l | tr -d ' ')"
if [[ "$UNHIDDEN_COUNT" -ne 794 ]]; then
  echo "ERROR: Expected 794 .lean files after sparse-unhide, found $UNHIDDEN_COUNT" >&2
  exit 1
fi
if [[ -n "$(git -C "$UPSTREAM_REPO" status --porcelain)" ]]; then
  echo "ERROR: sources/grh-lean working tree became dirty after sparse-unhide" >&2
  exit 1
fi
echo "      Verified all $UNHIDDEN_COUNT upstream .lean modules checked out cleanly."

echo "[2/5] Fetching Mathlib cache and building New.Main + Main in grh-compact ..."
(
  cd "$UPSTREAM_COMPACT"
  "$LAKE_BIN" exe cache get
  "$LAKE_BIN" build New.Main
  "$LAKE_BIN" build Main
)

echo "[3/5] Running direct 'import New.Main' type & axiom verification ..."
TMP_DIRECT="$TMP_DIR/DirectNewMainCheck.lean"
cat > "$TMP_DIRECT" <<'EOF'
import New.Main
import Statements

#check (New.grh : DirichletLNonvanishingRightOfHalf)
#check (New.zeros_on_line : DirichletLNonvanishingRightOfHalf → DirichletLZerosOnLine)
#check (New.zeta_zeros_on_line : DirichletLNonvanishingRightOfHalf → RiemannZetaZerosOnLine)
#print axioms New.grh
#print axioms New.zeros_on_line
#print axioms New.zeta_zeros_on_line
EOF

DIRECT_OUT="$(
  cd "$UPSTREAM_COMPACT" && "$LAKE_BIN" env lean "$TMP_DIRECT"
)"
echo "$DIRECT_OUT"
check_axioms_output "direct import New.Main" 3 "$DIRECT_OUT"

if [[ -f "$UPSTREAM_COMPACT/scripts/PrintAxioms.lean" ]]; then
  echo "[3b/5] Running upstream scripts/PrintAxioms.lean ..."
  PRINT_AXIOMS_OUT="$(
    cd "$UPSTREAM_COMPACT" && "$LAKE_BIN" env lean scripts/PrintAxioms.lean
  )"
  echo "$PRINT_AXIOMS_OUT"
  check_axioms_output "upstream scripts/PrintAxioms.lean" 5 "$PRINT_AXIOMS_OUT"
fi

echo "[4/5] Building local Statements + HilbertPolya.UpstreamDirectLink + AxiomCheck & verifying cross-import discharge ..."
(
  cd "$LOCAL_LEAN"
  "$LAKE_BIN" exe cache get
  "$LAKE_BIN" build Statements
  "$LAKE_BIN" build HilbertPolya.UpstreamDirectLink
  "$LAKE_BIN" build HilbertPolya.AxiomCheck
)

LOCAL_AXIOM_OUT="$(
  cd "$LOCAL_LEAN" && "$LAKE_BIN" env lean HilbertPolya/AxiomCheck.lean
)"
check_axioms_output "local HilbertPolya/AxiomCheck.lean" 297 "$LOCAL_AXIOM_OUT"

UPSTREAM_LEAN_PATH="$(cd "$UPSTREAM_COMPACT" && "$LAKE_BIN" env printenv LEAN_PATH)"
TMP_CROSS="$TMP_DIR/CrossUpstreamLinkCheck.lean"
cat > "$TMP_CROSS" <<'EOF'
import New.Main
import HilbertPolya.UpstreamDirectLink

theorem full_riemannHypothesis_from_upstream : RiemannHypothesis :=
  HilbertPolya.UpstreamDirectLink.riemannHypothesis New.grh

set_option linter.defProp false in
def full_hilbert_polya_suite_from_upstream :=
  HilbertPolya.UpstreamDirectLink.upstream_direct_grh_implies_hilbert_polya_suite New.grh

#print axioms full_riemannHypothesis_from_upstream
#print axioms full_hilbert_polya_suite_from_upstream
EOF

CROSS_OUT="$(
  cd "$UPSTREAM_COMPACT" && \
    "$LAKE_BIN" env env \
      LEAN_PATH="$LOCAL_LEAN/.lake/build/lib/lean:$UPSTREAM_LEAN_PATH" \
      lean "$TMP_CROSS"
)"
echo "$CROSS_OUT"
check_axioms_output "cross-package New.Main + UpstreamDirectLink" 2 "$CROSS_OUT"

echo "[5/5] Running final read-only grh_lean_bridge_audit.py ..."
"$PYTHON_BIN" -W error "$LAB_ROOT/src/core/grh_lean_bridge_audit.py" --require-all-firewalls

echo "=== Big-memory upstream grh-lean verification SUCCEEDED ==="
