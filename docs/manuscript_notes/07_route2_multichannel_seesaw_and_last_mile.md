# Note 07: Route 2 Multi-Channel Seesaw Deflation Beyond $a = \sqrt{2}$ and Formal Resolution of the $a \to +\infty$ "Last Mile"

## Overview

In Phases 3 and 4 (`docs/manuscript_notes/04_reverse_positivity_and_cap_bounds.md`, `06_origin_mystery_nogo_and_triad.md`), we established unconditional (`mpmath.iv`, zero-RH) contraction $\|H_{\omega,a}\|_{L^2(0,a)} < 1$ up to $a = 1.25$ via uniform 3-term bounds and up to $a = 1.35$ via a global $2\times 2$ Block-Schur row-sum reduction over piecewise Legendre spaces $V_M$. Because $\sqrt{2} \approx 1.41421$, every prior certified truncation $a \leq 1.35$ lay strictly before the second arithmetic threshold $s = \ln 2$ ($p = 2$). Route 2 directly answers whether the self-contained 1D Suzuki operator program can:
1. Unconditionally cross $a = \sqrt{2}$ (activating the first prime cusp $p = 2$) without peeking at `zeta`, `zetazero`, or `grh-lean`; and
2. Push all the way to $a \to +\infty$ using a fixed finite number of auxiliary deflation modes (a "1D violin with $K = 2\text{--}3$ auxiliary resonance strings").

We resolve both questions definitively—achieving the finite-$a$ breakthrough to $a = 1.45 > \sqrt{2}$ for both $\omega = 0.35$ and $\omega = 0.25$ via a $K = 3$ $C^1$ cubic Hermite spline seesaw deflation, while proving rigorously in Lean~4 (`v4.35.0`, zero `sorry`) and `mpmath` diagnostics why a fixed-$K$ channel ceiling forces $K_{\min}(a) \to +\infty$ as $a \to +\infty$.

---

## 1. Machine-Checked Formalism (`lean/HilbertPolya/SeesawReduction.lean`)

All 14 theorems in `SeesawReduction.lean` (registered in `AxiomCheck.lean`, bringing the verified library total to 61 declarations across 6 modules) pass `lake env lean HilbertPolya/AxiomCheck.lean` depending strictly on `[propext, Classical.choice, Quot.sound]`, under the same RH-free import firewall forbidding `Statements.lean`:

- **Orthogonal Seesaw Block-Schur Contraction:**
  - `orthProj_pythagoras`, `two_by_two_symm_quad_bound`, `opNorm_bound_of_orthProj_block_schur`, `strict_contraction_of_seesaw_deflation`, `proj_compl_image_le_residual`, `selfAdjoint_quad_alignment_bound`.
  - Keeping $H_{\omega,a}$ **unsplit** on the top $K$-dimensional subspace $U_K = \mathrm{Ran}(P)$ yields $\|\mathcal{A}_K\|_2 \leq a < 1$, avoiding the $s_{\mathrm{cusp}} \approx 0.25\text{--}0.32$ cusp triangle penalty on the largest eigenvalue. Applying the cusp + Galerkin split strictly on $Q = I - P$ leaves $\|Q H_{\omega,a} Q\|_2 \leq d < 1$. Whenever $b^2 < (1 - a)(1 - d)$ with $b = \|Q H_{\omega,a} P\|_2 \leq \|\mathcal{B}_K\|_{\mathrm{HS}}$, the full operator satisfies $\|H_{\omega,a}\| \leq \frac{1}{2}\bigl(a + d + \sqrt{(a-d)^2 + 4b^2}\bigr) < 1$.
- **Finite-Rank Channel Ceiling ($a \to +\infty$ No-Go):**
  - `exists_nonzero_orth_to_K_channels`, `rayleigh_lower_bound_on_pos_eigenmodes`, `fixed_K_channel_deflation_lower_bound`, `channel_count_diverges_of_mode_accumulation`.
  - Any $K$-dimensional subspace leaves at least one nonzero unit vector inside a $(K+1)$-dimensional high-mode span, forcing $\|Q_K H_{\omega,a} Q_K\| \geq |\lambda_{K+1}(H_{\omega,a})|$. Once $H_{\omega,a}$ accumulates $K+1$ modes near $1$, no fixed $K$ can certify contraction under cusp splitting.
- **Structural Correspondence with Alpöge's `grh-lean` Rallis Seesaw:**
  - `covolume_seesaw_star_cancellation`, `seesaw_chain_length_lower_bound`, `fixed_rank_seesaw_cannot_reach_rh_exponent`.
  - Connects our finite-$K$ deflation barrier directly to `grh-lean`'s `star_inequality` (`sources/grh-lean/grh-compact/src/New/Main.lean` & `SeesawTheorem.lean`): overcoming the covolume/budget term requires $m(x) \gtrsim x^{1/2 - 8\varepsilon}$ across rank-$r \asymp x^5$ unitary theta lifts, so no fixed-rank seesaw suffices asymptotically.
- **Coupled $(\omega \to 0^+, a \to +\infty)$ Double-Scaling Law:**
  - `coupled_omega_schedule_contractive`: formalizes the coupled parameter schedule required so contraction margins survive simultaneously as $\omega \to 0^+$ and $a \to +\infty$.

---

## 2. Unconditional (`mpmath.iv`, Zero-RH, Zeta-Poisoned) CAP Beyond $a = \sqrt{2}$

Implemented in [`src/core/multichannel_seesaw_reduction.py`](file:///home/marcelo-group/Desktop/hilbert-polya-lab/src/core/multichannel_seesaw_reduction.py) (`certify_suzuki_contraction_multichannel_seesaw_iv`), verified under runtime poisoning of `mp.zeta`, `mp.zetazero`, and `mp.iv.zeta` in `src/tests/test_phase5_route2_seesaw.py`:

1. **Orthonormal $C^1$ Cubic Hermite Channels ($K=3$, `n_cells_spline=128`):** Constructed by an exact 1D convolution Legendre-to-Hermite trial solver (zero $s=0^+$ quadrature blowup) and 2-pass `mpmath` Modified Gram–Schmidt (`dps=38`), yielding verified Gram error $\|G_U - I\|_F \leq 6.70\times 10^{-38}$ ($\omega=0.35$) and $7.25\times 10^{-38}$ ($\omega=0.25$).
2. **Unsplit Block $\mathcal{A}_K$ & Pythagorean Residual $\mathcal{B}_K$:** Enclosed via a cusp-relative offset ($\sigma = s - \ln n$, $\delta_0 = 10^{-24}$) piecewise `Jet3` kernel table paired with deterministic IEEE-754 Higham rounding bounds over $1829$ graded $\xi_1$-panels (`target_step = 0.0014`) and independent pure-`mpmath.iv` Cholesky bisection (`verify_symm_op_norm_cholesky_iv`).
3. **Deflated Complement $Q_U H_{\omega,a} Q_U$:** Certified via coarse Block-Schur decomposition (`n_cells_d=140, eps_d=0.002` at $\omega=0.35$; `n_cells_d=160, eps_d=0.00095` at $\omega=0.25$), exact `mp.iv` Legendre–Hermite overlap $C_{\mathrm{ov}}$, IEEE-754 GEMM error bounds on $Q_0 A_D Q_0$, and `sigma_U` alignment transfer:

| Parameter $(\omega, a)$ | $a_{\mathrm{ub}}$ (Cholesky + Alignment) | $b_{\mathrm{ub}}$ ($b_{\mathrm{crit}}$) | $d_{\mathrm{cusp}} + d_{\mathrm{smooth}} = d_{\mathrm{compl}}$ | Certified $\|H_{\omega,a}\|_2 \leq \mathrm{op}_{\mathrm{ub}} < 1$ | Margin $1 - \mathrm{op}_{\mathrm{ub}}$ | Peak `VmHWM` |
| --- | --- | --- | --- | --- | --- | --- |
| $(0.35,\; 1.45)$ | `0.99980850` | `1.504e-3` (`5.182e-3`) | `0.25048 + 0.60927 = 0.85975` | **`0.99982464`** | **`+1.754e-4`** | `232.9 MiB` |
| $(0.25,\; 1.45)$ | `0.99992621` | `1.809e-3` (`2.026e-3`) | `0.31855 + 0.62584 = 0.94439` | **`0.99998508`** | **`+1.492e-5`** | `273.5 MiB` |

Both certificates cross $a = 1.45 > \sqrt{2}$ (first prime cusp $p = 2$ inside $[0, 2\ln a]$) unconditionally without zeta or RH, within $< 280\,\mathrm{MiB}$ peak per-process memory (`VmHWM`).

---

## 3. Why the "Last Mile" Requires Growing Multiplicity ($K_{\min}(a) \to +\infty$)

Numerical spectral diagnostics (`compute_channel_growth_staircase`, `quantify_alpoge_seesaw_multiplicity_barrier`, `analyze_coupled_omega_a_trajectory`, Fig. 10) establish the quantitative structure of the asymptotic barrier:

1. **Channel-Growth Staircase ($\omega = 0.25$, $s_{\mathrm{cusp,ref}} = 0.20$):**
   The required deflation channel count $K_{\min}(a) = \#\{j : |\lambda_j(H_{0.25,a})| \geq 0.80\}$ increases monotonically with $a$:
   - $a = 1.15$: $K_{\min} = 1$ ($|\lambda_4| = 0.63186$)
   - $a = 1.45$: $K_{\min} = 3$ ($|\lambda_4| = 0.79814$) — $K = 3$ cleanly suffices!
   - $a = 1.80$: $K_{\min} = 6$ ($|\lambda_4| = 0.99606$)
   - $a = 2.00$: $K_{\min} = 9$ ($|\lambda_4| = 0.99999$)
   - $a = 3.20$: $K_{\min} = 17$ ($|\lambda_4| \approx 1.0$)
2. **Structural Equivalence to `grh-lean`:**
   Even though Route 2 grows roughly logarithmically ($K_{\min} \sim \ln x$ where $x = a^2$) versus Alpöge's algebraic rank $r \asymp x^5$ (`x^5` reaches $206{,}438$ at $a = 3.40, x = 11.56$ while $K_{\min} = 17$), *neither* mechanism can bypass rising rank as $x \to +\infty$. Fixed-rank spectral realizations ($K = 2\text{--}3$) hit an inescapable Courant–Fischer spectral accumulation wall once $|\lambda_{K+1}| \to 1$.
3. **Non-Commuting Double Limit $(\omega \to 0^+, a \to +\infty)$:**
   While the first-order prime-comb perturbation $K_{1,a}$ preserves definite parity push ($K_{1,++} < 0 < K_{1,--}$, e.g. $\lambda_{\max}(K_{1,++}) = -2.81 \times 10^{-4} < 0 < +1.74 \times 10^{-2} = \lambda_{\min}(K_{1,--})$ at $a = 1.45$), its spectral push decays exponentially alongside the contraction gap $1 - \|H_{\omega,a}\|_2$ (`0.087` at $a=1.15, \omega=0.35$ down to `5.80e-11` at $a=1.90, \omega=0.35$, and `5.03e-12` at $a=1.90, \omega=0.06$). An unconditional proof at $a \to +\infty$ must therefore co-scale rank/multimode structure and $\omega(a)$ together rather than holding $K$ fixed or taking $\omega \to 0^+$ naively before $a \to +\infty$.
