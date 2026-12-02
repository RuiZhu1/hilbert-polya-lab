# Primary Literature & Formal Verification Sources Manifest

This directory holds primary reference papers and pinned upstream Lean 4 / blueprint checkouts referenced across `paper/`, `docs/`, `src/`, and `lean/`:

1. **L. Alpöge (2026-11-20), *A Remark on the Riemann Hypothesis* (`remark.pdf`, `remark.txt`)**
   - 4-page announcement describing the formalization of RH and Dirichlet GRH in Lean 4.
2. **`sources/grh-lean` (Git submodule: `https://github.com/lsernau/grh-lean.git`, commit `72fead102f663d5c7a407964a13dc0cf9d977207`)**
   - Condensed Lean 4 (`v4.35.0`) formal proof artifact (`grh-compact`).
   - Initialize locally via `git submodule update --init sources/grh-lean` (do **not** recompile `grh-compact/src/Lib` on 14 GiB workstations; see root `README.md`).
3. **`sources/riemann-rev` (Git submodule: `https://github.com/nasqret/riemann-rev.git`, commit `9b3e7d1681761a36a22cb9bea3ff701f06a8728d`)**
   - Independent audit write-up, condensed summary (`summary/grh-condensed-summary.tex`), and Riemann Proof Atlas declaration metadata (`Edition 34`, 794 modules, 112,827 lines, 10,967 declarations, 0 `sorry`, 0 `axiom`).
4. **M. Suzuki (2012), *On canonical systems associated with the Riemann zeta-function*, `arXiv:1204.1827v2` (`suzuki_1204.1827.pdf`, `suzuki_1204.1827.txt`)**
   - Primary mathematical reference for truncated arithmetic Hankel operators $H_{\omega,a}$, inner functions $\Theta_\omega(z)$, $2\times 2$ canonical Dirac systems, and Appendix A smoothed kernels $g_\omega^{\langle 1\rangle}$, $h_\omega^{\langle 1\rangle}$.
5. **J. B. Conrey & X.-J. Li (1998/2000), *A note on some positivity conditions related to zeta- and L-functions*, `arXiv:math/9812166v1`, *Int. Math. Res. Not.* 2000(18), 929–940**
   - Verified rank-1 single-cavity positivity counterexamples reproduced in Appendix B / `src/supplement/prime_free_emergence.py`.
