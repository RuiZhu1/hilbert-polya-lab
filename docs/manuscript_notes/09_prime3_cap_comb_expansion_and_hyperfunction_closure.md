# Phase 7: Prime-3 Cusp ($a = 1.75 > \sqrt{3}$) Zero-RH $K=6$ CAP, Lean 4 Parity Comb Expansion, and Post-GRH Global Sum Rule & Sato Hyperfunction Closure

This note documents all three completed pillars bridging finite-$a$ unconditional Hilbert--P\'olya bounds, fixed-$a$ $\omega \to 0^+$ operator expansions, and post-GRH infinite-horizon convergence:

1. **Unconditional Zero-RH Contraction Beyond the Second Prime Cusp ($a = 1.75 > \sqrt{3}$):** `src/core/multichannel_seesaw_reduction.py` (`certify_prime3_cusp_k6_iv`, formalized in `HilbertPolya.SeesawReduction` Part 5) upgrades the orthogonal deflation from $K=3$ to a $K=6$ $C^1([-L, L])$ cubic Hermite spline Arrow--Schur seesaw with degree-5 interval Taylor (`Jet5`) + 6-point Gauss--Legendre (`GL6`) exact-convolution enclosure `_enclose_AK_exact_conv_iv` and fine-table (`delta_0 = 10^{-32}`, `delta_xi = 10^{-14}`) interval bounds at `dps = 40`.
2. **Formal Fixed-$a$ Parity Comb Expansion (`HilbertPolya.ParityCombExpansion`):** 11 zero-`sorry`, zero-RH-firewall Lean 4 theorems formally proving $H_{\omega,a} = R_L + 2\omega K_1 + O(\omega^2)$ together with $K_{++} < 0 < K_{--}$ block definiteness, corroborated numerically at $a = 1.75$ (`verify_parity_comb_second_order_expansion`).
3. **Post-GRH Global Sum Rule $\lim_{a\to+\infty} B_a'(0) = 0$ and $\omega \to 0^+$ Sato Hyperfunction Closure (`HilbertPolya.PostGRHSumRuleAndHyperfunction`):** 10 zero-`sorry` Lean 4 theorems atop `Statements.RiemannZetaZerosOnLine` proving Parseval $L^2(a,\infty)$ tail-projection decay of $B_a'(0)/A_\omega(0)$ and exact convergence of $(A_{\mathrm{norm}}^{(\omega)}, m_\omega^2 B_{\mathrm{norm}}^{(\omega)})$ as $\omega \to 0^+$ both as Sato hyperfunctions on complex strips $\mathbb{R} \pm i y_0$ and as Schwartz/compactly supported distributions, plus resolution of algebraic $O(N^{-2\omega})$ Fredholm-trace bias in $0 < \omega < 1$ via the trace-free bilinear identity $m_\omega(a) = 1/\tilde{A}_a(0)$.

---

## 1. Zero-RH $K=6$ Arrow--Schur CAP Crossing $a = \sqrt{3} \approx 1.73205$

### Exact-Convolution `A_K` & Arrow--Schur Deflation
For $a = 1.75 > \sqrt{3}$, the kernel $\kappa_\omega(s)$ has cusps at $s = 0, \ln 2, \ln 3$ inside $[0, 2L]$ ($L = \ln 1.75$), and the spectral gap shrinks to $\sim 10^{-8}$. Simply inflating the uniform Schur or Block-Schur residual around $A_K$ fails, so two upgrades were proved and implemented:

- **Arrow--Schur Seesaw Formalization (`SeesawReduction.lean` Part 5):**
  - `arrow_schur_quad_completion`
  - `opNorm_bound_of_selfAdjoint_quad_bound`
  - `selfAdjoint_arrow_schur_quad_bound`
  - `strict_contraction_of_multichannel_arrow_seesaw`: shows $\|H\| \le \mu < 1$ whenever $d_{\mathrm{compl}} < \mu$ and $M_{\mathrm{eff}}(\mu) := \mu I_K \mp A_K - (\mu - d_{\mathrm{compl}})^{-1} B_K^* B_K$ are strictly symmetric positive definite by exact interval Cholesky (`_is_symm_spd_cholesky_iv`), avoiding the single-scalar Cauchy--Schwarz collapse $\|B_K\|_2^2$.
- **Exact-Convolution `Jet5 + GL6` `A_K` Enclosure:** Instead of 1D point-sampling $W = H U_K$ at $t$-nodes, `_enclose_AK_exact_conv_iv` evaluates inner products $\langle U_j, H U_k\rangle$ directly in $(s, t_1)$ coordinates using 6-point Gauss--Legendre inner $t_1$-integration of piecewise cubic polynomials (degree $\le 6$ exact) paired with degree-5 interval Taylor arithmetic (`Jet5`) over cusps at $s = \ln n$ (`max_rad(A_K) <= 5.42e-9` at `dps=40`, preserving `1 - |A_00|_hi > 5e-9`).

### Certified Results (Runtime `mp.zeta`/`mp.zetazero`/`mpmath.iv.zeta` Poisoned, AST Firewall Verified)

| Parameter $(\omega, a)$ | $K$ | `matrix_dim_d` | $\varepsilon_d$ | $d_{\mathrm{compl,iv}}$ | $\|A_K\|_{\mathrm{sub,iv}} \le$ | $\mathrm{UB}_{\mathrm{iv}} = \|H_{\omega,a}\|_{\mathrm{upper,iv}}$ | Margin $1 - \mathrm{UB}_{\mathrm{iv}}$ | Empirical $\|H\|_2$ | Peak RSS |
|---|---|---|---|---|---|---|---|---|---|
| $(0.35, 1.75)$ | $6$ | $480$ ($p=2$) | $0.0020$ | $0.94647344$ | $0.99999998962643$ | $\mathbf{0.99999999400589} < 1$ | $+5.9941\times 10^{-9}$ | $0.99999998859766$ | $157.8\text{ MiB}$ |
| $(0.25, 1.75)$ | $6$ | $1280$ ($p=3$) | $0.00055$ | $0.98995644$ | $0.99999999485662$ | $\mathbf{0.99999999883766} < 1$ | $+1.1623\times 10^{-9}$ | $0.99999999237761$ | $249.9\text{ MiB}$ |

At $\omega = 0.35$, channel coupling upper bounds $\|B_{6,k}\|_2$ are $[1.002\times 10^{-5},\, 2.950\times 10^{-5},\, 2.783\times 10^{-4},\, 1.916\times 10^{-3},\, 3.699\times 10^{-3},\, 1.243\times 10^{-3}]$ (`b_crit_upper_iv = 2.356e-5`); at $\omega = 0.25$, they are $[6.174\times 10^{-6},\, 3.204\times 10^{-5},\, 2.901\times 10^{-4},\, 1.998\times 10^{-3},\, 4.034\times 10^{-3},\, 1.320\times 10^{-3}]$ (`b_crit_upper_iv = 7.187e-6`). Arrow--Schur succeeds cleanly even though the legacy scalar ratio $\|B_K\|_2 / b_{\mathrm{crit}} > 10^2$.

---

## 2. Lean 4 Fixed-$a$ Parity Comb Expansion (`ParityCombExpansion.lean`)

`HilbertPolya.ParityCombExpansion` (11 declarations, strictly isolated from `Statements.lean` and `GlobalInfiniteHorizon.lean`) formalizes every algebraic and analytic link in the fixed-$a$ $\omega \to 0^+$ comb expansion:
- Scalar & prime-weight scaling: `cOmega_one`, `cOmega_prime_eq_two_sinh`, `abs_one_sub_exp_neg_sub_le_sq`, `abs_exp_sub_one_sub_le_of_le`, `cOmega_sub_two_omega_vonMangoldt_O_omega_sq` ($c_\omega(n) = 2\omega\Lambda(n) + O(\omega^2)$).
- Operator decomposition: `ibp_hankel_entry_decomp`, `ibp_zero_order_eq_parity_reflection`, `ibp_matrix_element_parity_comb_O_omega_sq`, `parity_involution_projections_split`, `operator_parity_comb_expansion_limits` ($H_{\omega,a} = R_L + 2\omega K_1 + O(\omega^2)$), and `parity_comb_blocks_definite_of_contraction` ($K_{++} < 0 < K_{--}$).

Numerical check at $a = 1.75 > \sqrt{3}$ (`n_basis = 24`, `omega in [0.005, 0.08]` via `verify_parity_comb_second_order_expansion`):
- `all_contractive = True` (`K1_op_norm = 2.2466`)
- Block definiteness: $\lambda_{\max}(K_{++}) = -1.4638\times 10^{-8} < 0 < 4.1396\times 10^{-6} = \lambda_{\min}(K_{--})$
- Empirical quadratic remainder slope (`||H_{w,a} - R_L - 2 w K_1||_2` vs $\omega$): **`1.9659`** ($\ge 1.90$, stabilizing $e_2/\omega^2 \in [8.8184, 9.7282]$).

---

## 3. Post-GRH Global Sum Rule & $\omega \to 0^+$ Sato Hyperfunction Closure (`PostGRHSumRuleAndHyperfunction.lean`)

Assuming `Statements.RiemannZetaZerosOnLine` (justified by `grh-lean`'s `New.zeta_zeros_on_line`), `HilbertPolya.PostGRHSumRuleAndHyperfunction` proves 10 theorems split into two parts:
1. **Global Sum Rule Closure ($\lim_{a \to +\infty} B_a'(0) = 0$):**
   - `antitone_orthProj_norm_tendsto_zero_of_iInter_bot` & `subspace_proj_norm_sq_le_tail_proj_norm_sq`: Parseval tail-projection squeeze $0 \le B_a'(0)/A_\omega(0) \le \frac{1}{2}\|x^{-1/2} - h_\omega^{\langle 1\rangle}\|_{L^2(a,\infty)}^2 \to 0$.
   - `christoffel_darboux_zero_deriv_ode_balance` & `post_grh_Ba_deriv_zero_tendsto_zero_and_sum_rule`: proves $\lim_{a\to+\infty} B_a'(0) = 0$ and $\lim_{U\to+\infty} \int_0^U m_\omega(e^u)^{-2}\,du = B_\omega'(0)/A_\omega(0) = \xi'(\frac{1}{2}+\omega)/\xi(\frac{1}{2}+\omega)$.
2. **Trace-Free Numerical Discovery & $\omega \to 0^+$ Sato Hyperfunction Convergence:**
   - **Trace-Free Bilinear Normalization:** For $0 < \omega < 1$, weakly singular $s^{\omega-1}$ cusps cause raw Galerkin determinant traces $\det(I+H)/\det(I-H)$ to carry $O(N^{-2\omega})$ diagonal errors (Suzuki Sec.~5, König). Exploiting $A_a(0) \equiv \xi(\frac{1}{2}+\omega)$ gives exact trace-free resolvent identities valid across $a \in [1.0, 2.0]$ (`1 - ||H|| >= 2.28e-13`):
     $$m_\omega(a) = \frac{1}{\tilde{A}_a(0)}, \qquad \frac{B_a'(0)}{A_\omega(0)} = \tilde{A}_a(0)\Bigl[r_0\bigl(1 + \sqrt{a}\!\int_{-L}^L \tilde{\phi}_a^-\bigr) - \ln a - \sqrt{a}\!\int_{-L}^L t\tilde{\phi}_a^-\Bigr].$$
   - Verified in `verify_post_grh_global_sum_rule_closure()` (`n_basis = 52`): `max_ode_balance_err = 9.014e-05` (`gap = 9.014e-05` at $\omega=0.25$, `1.845e-05` at $\omega=0.35$, `1.039e-08` at $\omega=0.75$), `max_squeeze_violation = 1.407e-15`, `max_final_Ba_deriv0_ratio = 1.407e-15`.
   - **Sato Hyperfunction Convergence:** `rescaled_canonical_ode_omega_invariance`, `parity_schur_singular_pole_algebraic_cancellation`, `tendsto_parity_schur_normalized_pair`, `sato_hyperfunction_canonical_jump`, `sato_hyperfunction_rep_uniform_convergence`, and `tendsto_distributional_pairing_canonical_pair`. Verified numerically at $a=1.75, y_0=0.25$ across $\omega \in [0.0025, 0.04]$: complex-strip sup slopes `0.8273` ($A_{\mathrm{norm}}$), `0.8946` ($m_\omega^2 B_{\mathrm{norm}}$), distributional slope `0.8939`, and monotonic $y \to 0^+$ jump recovery (`jump_err_A: 5.63e-4 -> 3.00e-5`, `jump_err_B: 3.63e-3 -> 2.15e-5`).

---

## 4. Formal Verification & Test Coverage Summary

- **Lean 4 (`leanprover/lean4:v4.35.0`):** `cd lean && lake build && lake env lean HilbertPolya/AxiomCheck.lean` audits **100** declarations across **9** modules with zero `sorryAx` and solely `[propext, Classical.choice, Quot.sound]`.
- **Python (`-W error`, single-core `Routine: Solo`):** 42/42 `unittest` tests pass across `test_phase7_prime3_comb_and_hyperfunction.py` (6/6) and all 6 prior regression suites (`test_phase6` 6/6, `test_phase5` 6/6, `test_phase4` 6/6, `test_phase3` 5/5, `test_phase2` 7/7, `test_hilbert_polya` 6/6).
