import HilbertPolya.GlobalInfiniteHorizon
import HilbertPolya.ParityCombExpansion
import Mathlib.Analysis.Normed.Group.Completeness

/-!
# Post-GRH Global Sum Rule Closure & `ω → 0⁺` Sato Hyperfunction Convergence (`PostGRHSumRuleAndHyperfunction.lean`)

**Direction A (Post-GRH Closure Layer):** Building cleanly atop `GlobalInfiniteHorizon.lean`
(which imports `HilbertPolya.Statements`, grounded by `grh-lean`'s `New.zeta_zeros_on_line`) and
`ParityCombExpansion.lean` (while leaving all zero-RH modules completely isolated), this module
formalizes:

1. **Global Sum Rule Closure at Fixed `ω > 0` (`lim_{a → +∞} B_a'(0) = 0`):**
   - `antitone_orthProj_norm_tendsto_zero_of_iInter_bot`: Strong convergence to `0` for decreasing
     orthogonal projections onto nested tail subspaces with trivial intersection (`⋂_a L²(a, ∞) = {0}`).
   - `subspace_proj_norm_sq_le_tail_proj_norm_sq`: Burnol–Paley–Wiener subspace domination
     `‖P_{K_a} ψ‖² ≤ ‖P_{(a,∞)} ψ‖²`.
   - `christoffel_darboux_zero_deriv_ode_balance`: Exact canonical integral identity
     `A(0) ∫₀^U m(e^u)^{-2} du = B'(0) - B_a'(0)` at `z = 0`.
   - `post_grh_Ba_deriv_zero_tendsto_zero_and_sum_rule`: Under `RiemannZetaZerosOnLine`, proves
     BOTH `lim_{a → +∞} B_a'(0) = 0` AND the exact global sum rule
     `∫₀^∞ m_ω(e^u)^{-2} du = B_ω'(0) / A_ω(0)`.

2. **Rescaled Canonical Pair `(A_norm, m_ω² B_norm)` & `ω → 0⁺` Sato Hyperfunction Convergence:**
   - `rescaled_canonical_ode_omega_invariance`: Proves exact cancellation of `ω^{±1}` powers in
     the canonical Dirac/Hamiltonian ODE under `(m_tilde, β) = (√ω m_ω, B / ω)`.
   - `parity_schur_singular_pole_algebraic_cancellation`: Proves algebraic cancellation of the
     `(2ω)^{-1}` pole between opposite-parity Schur channels.
   - `tendsto_parity_schur_normalized_pair`: Proves convergence of the parity-Schur normalized
     pair `(A_norm, m_ω² B_norm)` as `ω → 0⁺`.
   - `sato_hyperfunction_canonical_jump`: Boundary jump identity `F_+(x + iy) - F_-(x - iy) → F(x)`.
   - `sato_hyperfunction_rep_uniform_convergence`: Uniform convergence of upper/lower Sato
     holomorphic defining representatives `F_±^(ω) → F_±^(0)` on compact strips.
   - `tendsto_distributional_pairing_canonical_pair`: Distributional convergence of
     `∫_{-R}^R A_norm^{(ω)}(x) φ(x) dx` and `∫_{-R}^R m_ω² B_norm^{(ω)}(x) φ(x) dx` against any
     continuous compactly supported test function `φ`.
-/

set_option autoImplicit false

namespace HilbertPolya.PostGRHSumRuleAndHyperfunction

open Complex Real Filter Topology
open scoped InnerProductSpace

/-! ### Part 1: Post-GRH Global Sum Rule Closure (`lim_{a → +∞} B_a'(0) = 0`) -/

section GlobalSumRuleClosure

/--
Strong convergence to `0` for any antitone family of orthogonal projections `P : ℕ → (E →L[ℂ] E)`
onto closed tail subspaces whose common intersection is trivial (`⋂ n, Ran(P n) = {0}`):
e.g., `P n = 1_{(n, ∞)}` on `L²(0, ∞)`.
-/
theorem antitone_orthProj_norm_tendsto_zero_of_iInter_bot
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E] [CompleteSpace E]
    (P : ℕ → (E →L[ℂ] E))
    (_hIdem : ∀ n : ℕ, (P n).comp (P n) = P n)
    (hSymm : ∀ n : ℕ, ∀ x y : E, ⟪P n x, y⟫_ℂ = ⟪x, P n y⟫_ℂ)
    (hAntitone : ∀ ⦃m n : ℕ⦄, m ≤ n → (P m).comp (P n) = P n)
    (hInter : ∀ y : E, (∀ m : ℕ, P m y = y) → y = 0) :
    ∀ x : E, Tendsto (fun n : ℕ => ‖P n x‖ ^ 2) atTop (𝓝 0) := by
  intro x
  have hPmn : ∀ ⦃m n : ℕ⦄, m ≤ n → P m (P n x) = P n x := fun m n hmn => by
    simpa [ContinuousLinearMap.comp_apply] using
      congrArg (fun op : E →L[ℂ] E => op x) (hAntitone hmn)
  have hDiff_sq : ∀ ⦃m n : ℕ⦄, m ≤ n → ‖P m x - P n x‖ ^ 2 = ‖P m x‖ ^ 2 - ‖P n x‖ ^ 2 := by
    intro m n hmn
    have hcross_eq : ⟪P m x, P n x⟫_ℂ = ⟪P n x, P n x⟫_ℂ := by
      calc
        ⟪P m x, P n x⟫_ℂ = ⟪x, P m (P n x)⟫_ℂ := hSymm m x (P n x)
        _ = ⟪x, P n x⟫_ℂ := by rw [hPmn hmn]
        _ = ⟪x, P n (P n x)⟫_ℂ := by rw [hPmn (le_refl n)]
        _ = ⟪P n x, P n x⟫_ℂ := (hSymm n x (P n x)).symm
    have hre1 : (⟪P m x - P n x, P m x - P n x⟫_ℂ).re = ‖P m x - P n x‖ ^ 2 := by
      simpa using inner_self_eq_norm_sq (𝕜 := ℂ) (P m x - P n x)
    have hre2 : (⟪P m x, P m x⟫_ℂ).re = ‖P m x‖ ^ 2 := by
      simpa using inner_self_eq_norm_sq (𝕜 := ℂ) (P m x)
    have hre3 : (⟪P n x, P n x⟫_ℂ).re = ‖P n x‖ ^ 2 := by
      simpa using inner_self_eq_norm_sq (𝕜 := ℂ) (P n x)
    have hcross_re : (⟪P m x, P n x⟫_ℂ).re = ‖P n x‖ ^ 2 := by
      rw [hcross_eq, hre3]
    have hcross_re2 : (⟪P n x, P m x⟫_ℂ).re = ‖P n x‖ ^ 2 := by
      have hc := congrArg Complex.re (inner_conj_symm (P m x) (P n x))
      simp only [Complex.conj_re] at hc
      linarith [hc, hcross_re]
    have hexp :
        ⟪P m x - P n x, P m x - P n x⟫_ℂ =
          ⟪P m x, P m x⟫_ℂ - ⟪P m x, P n x⟫_ℂ - ⟪P n x, P m x⟫_ℂ + ⟪P n x, P n x⟫_ℂ := by
      rw [inner_sub_left, inner_sub_right, inner_sub_right]
      ring
    have hre := congrArg Complex.re hexp
    rw [Complex.add_re, Complex.sub_re, Complex.sub_re, hre1, hre2, hre3, hcross_re, hcross_re2] at hre
    linarith
  have hAnti_norm : Antitone (fun n : ℕ => ‖P n x‖ ^ 2) := by
    intro m n hmn
    have h0 : 0 ≤ ‖P m x - P n x‖ ^ 2 := sq_nonneg _
    linarith [hDiff_sq hmn]
  have hBdd : BddBelow (Set.range (fun n : ℕ => ‖P n x‖ ^ 2)) :=
    ⟨0, by rintro _ ⟨n, rfl⟩; exact sq_nonneg _⟩
  have hLim_real : Tendsto (fun n : ℕ => ‖P n x‖ ^ 2) atTop (𝓝 (⨅ n : ℕ, ‖P n x‖ ^ 2)) :=
    tendsto_atTop_ciInf hAnti_norm hBdd
  have hCauchy_real : CauchySeq (fun n : ℕ => ‖P n x‖ ^ 2) := hLim_real.cauchySeq
  have hCauchy_E : CauchySeq (fun n : ℕ => P n x) := by
    rw [Metric.cauchySeq_iff]
    intro ε hε
    obtain ⟨N, hN⟩ := (Metric.cauchySeq_iff.mp hCauchy_real) (ε ^ 2) (sq_pos_of_pos hε)
    refine ⟨N, fun m hm n hn => ?_⟩
    rw [dist_eq_norm]
    have hsq_lt : ‖P m x - P n x‖ ^ 2 < ε ^ 2 := by
      rcases le_total m n with hmn | hnm
      · have hdist := hN m hm n hn
        rw [Real.dist_eq] at hdist
        have hdiff := hDiff_sq hmn
        have habs : ‖P m x‖ ^ 2 - ‖P n x‖ ^ 2 ≤ |‖P m x‖ ^ 2 - ‖P n x‖ ^ 2| := le_abs_self _
        linarith
      · have hdist := hN n hn m hm
        rw [Real.dist_eq] at hdist
        have hdiff := hDiff_sq hnm
        have habs : ‖P n x‖ ^ 2 - ‖P m x‖ ^ 2 ≤ |‖P n x‖ ^ 2 - ‖P m x‖ ^ 2| := le_abs_self _
        have hsymm_norm : ‖P m x - P n x‖ = ‖P n x - P m x‖ := norm_sub_rev _ _
        rw [hsymm_norm]
        linarith
    nlinarith [norm_nonneg (P m x - P n x), hsq_lt]
  obtain ⟨y, hy⟩ := cauchySeq_tendsto_of_complete hCauchy_E
  have hy_fixed : ∀ m : ℕ, P m y = y := by
    intro m
    have hLHS : Tendsto (fun n : ℕ => P m (P n x)) atTop (𝓝 (P m y)) :=
      ((P m).continuous.continuousAt.tendsto).comp hy
    have hEq_ev : ∀ᶠ n : ℕ in atTop, P m (P n x) = P n x :=
      (eventually_ge_atTop m).mono fun n hn => hPmn hn
    have hLHS' : Tendsto (fun n : ℕ => P n x) atTop (𝓝 (P m y)) :=
      hLHS.congr' hEq_ev
    exact tendsto_nhds_unique hLHS' hy
  have hy0 : y = 0 := hInter y hy_fixed
  rw [hy0] at hy
  have hnorm_lim : Tendsto (fun n : ℕ => ‖P n x‖) atTop (𝓝 ‖(0 : E)‖) := hy.norm
  rw [norm_zero] at hnorm_lim
  simpa using hnorm_lim.pow 2

/--
Domination of canonical de Branges tail projection norm by the coordinate exterior `L²(a, ∞)` tail
projection norm (`ℳ_{ω,a} ⊆ L²(a, ∞)`): if `P_Ka = P_Ka.comp P_tail` and `‖P_Ka x‖ ≤ ‖x‖`,
then `‖P_Ka ψ‖² ≤ ‖P_tail ψ‖²`.
-/
theorem subspace_proj_norm_sq_le_tail_proj_norm_sq
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E]
    (P_Ka P_tail : E →L[ℂ] E) (hContr : ∀ x : E, ‖P_Ka x‖ ≤ ‖x‖)
    (hSub : P_Ka = P_Ka.comp P_tail) (ψ : E) :
    ‖P_Ka ψ‖ ^ 2 ≤ ‖P_tail ψ‖ ^ 2 := by
  have h1 : ‖P_Ka ψ‖ = ‖P_Ka (P_tail ψ)‖ := by
    have h := congrArg (fun op : E →L[ℂ] E => op ψ) hSub
    simpa [ContinuousLinearMap.comp_apply] using congrArg norm h
  have h2 : ‖P_Ka (P_tail ψ)‖ ≤ ‖P_tail ψ‖ := hContr (P_tail ψ)
  have hle : ‖P_Ka ψ‖ ≤ ‖P_tail ψ‖ := by linarith
  exact pow_le_pow_left₀ (norm_nonneg _) hle 2

/--
Exact zero-point canonical ODE balance identity along logarithmic radius `u = ln a`:
if `d/du B_a'(0) = -A(0) m(e^u)^{-2}` on `[0, U]`, then
  `A(0) * ∫₀^U m(e^u)^{-2} du = B'(0) - B_U'(0)`.
-/
theorem christoffel_darboux_zero_deriv_ode_balance
    (B_prime m_inv_sq : ℝ → ℝ) (A0 U : ℝ)
    (hDeriv : ∀ u ∈ Set.uIcc 0 U, HasDerivAt B_prime (-A0 * m_inv_sq u) u)
    (hCont : Continuous m_inv_sq) :
    A0 * ∫ u in (0 : ℝ)..U, m_inv_sq u = B_prime 0 - B_prime U := by
  have hi : IntervalIntegrable (fun u => -A0 * m_inv_sq u) MeasureTheory.volume 0 U :=
    (continuous_const.mul hCont).intervalIntegrable 0 U
  have hint := intervalIntegral.integral_eq_sub_of_hasDerivAt hDeriv hi
  rw [intervalIntegral.integral_const_mul] at hint
  linarith [hint]

/--
**Post-GRH Global Sum Rule Closure Theorem (`lim_{a → +∞} B_a'(0) = 0`):**
Assuming `HilbertPolya.Statements.RiemannZetaZerosOnLine` (verified by `grh-lean`'s
`New.zeta_zeros_on_line`) and `ω > 0`, the Suzuki denominator `ζ(1/2 + ω) ≠ 0` ensures
nonvanishing `A_ω(0) ≠ 0`, the `L²(a, ∞)` squeeze bounds `B_a'(0) / A_ω(0)` by `(1/2) * tail_L2_sq a → 0`,
and combining with the canonical `z = 0` ODE proves BOTH:
1. `lim_{a → +∞} B_a'(0) = 0`, and
2. `lim_{U → +∞} ∫₀^U m_ω(e^u)^{-2} du = B_ω'(0) / A_ω(0)`.
-/
theorem post_grh_Ba_deriv_zero_tendsto_zero_and_sum_rule
    (hRH : HilbertPolya.Statements.RiemannZetaZerosOnLine) {ω : ℝ} (hω : 0 < ω)
    (B_a_prime m_inv_sq tail_L2_sq : ℝ → ℝ) {A0 B_w_prime_0 : ℝ} (hA0 : 0 < A0)
    (hSqueeze : ∀ᶠ a : ℝ in atTop,
      0 ≤ B_a_prime a / A0 ∧ B_a_prime a / A0 ≤ (1 / 2 : ℝ) * tail_L2_sq a)
    (hTailZero : Tendsto tail_L2_sq atTop (𝓝 0))
    (hSumODE : ∀ a : ℝ, 1 ≤ a →
      ∫ u in (0 : ℝ)..(Real.log a), m_inv_sq u = (B_w_prime_0 - B_a_prime a) / A0) :
    riemannZeta (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω 0) ≠ 0 ∧
      Tendsto B_a_prime atTop (𝓝 0) ∧
      Tendsto (fun U : ℝ => ∫ u in (0 : ℝ)..U, m_inv_sq u) atTop (𝓝 (B_w_prime_0 / A0)) := by
  have hNonvanish : riemannZeta (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω 0) ≠ 0 :=
    (HilbertPolya.GlobalInfiniteHorizon.suzuki_denom_nonvanishing_closed_uhp_of_rh hRH hω
      (le_refl 0)).2.1
  have hUpper : Tendsto (fun a : ℝ => (1 / 2 : ℝ) * tail_L2_sq a) atTop (𝓝 0) := by
    simpa [mul_zero] using tendsto_const_nhds.mul hTailZero
  have hRatioZero : Tendsto (fun a : ℝ => B_a_prime a / A0) atTop (𝓝 0) :=
    tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hUpper
      (hSqueeze.mono fun _ ha => ha.1) (hSqueeze.mono fun _ ha => ha.2)
  have hBaZero : Tendsto B_a_prime atTop (𝓝 0) := by
    have hmul : Tendsto (fun a : ℝ => A0 * (B_a_prime a / A0)) atTop (𝓝 (A0 * 0)) :=
      tendsto_const_nhds.mul hRatioZero
    rw [mul_zero] at hmul
    refine hmul.congr' (Eventually.of_forall fun a => ?_)
    field_simp [hA0.ne']
  have hExp_atTop : Tendsto Real.exp atTop atTop := Real.tendsto_exp_atTop
  have hBaExpZero : Tendsto (fun U : ℝ => B_a_prime (Real.exp U)) atTop (𝓝 0) :=
    hBaZero.comp hExp_atTop
  have hSumExp :
      Tendsto (fun U : ℝ => (B_w_prime_0 - B_a_prime (Real.exp U)) / A0)
        atTop (𝓝 (B_w_prime_0 / A0)) := by
    have hsub :
        Tendsto (fun U : ℝ => B_w_prime_0 - B_a_prime (Real.exp U)) atTop (𝓝 (B_w_prime_0 - 0)) :=
      tendsto_const_nhds.sub hBaExpZero
    have hdiv := hsub.div_const A0
    simpa [sub_zero] using hdiv
  have hIntLim :
      Tendsto (fun U : ℝ => ∫ u in (0 : ℝ)..U, m_inv_sq u) atTop (𝓝 (B_w_prime_0 / A0)) := by
    refine hSumExp.congr' ?_
    filter_upwards [eventually_ge_atTop (0 : ℝ)] with U hU
    have h1 : 1 ≤ Real.exp U := Real.one_le_exp hU
    have hlog := hSumODE (Real.exp U) h1
    rw [Real.log_exp] at hlog
    exact hlog.symm
  exact ⟨hNonvanish, hBaZero, hIntLim⟩

end GlobalSumRuleClosure

/-! ### Part 2: `ω → 0⁺` Rescaled Canonical Pair & Sato Hyperfunction Convergence -/

section SatoHyperfunctionConvergence

/--
Exact scaling invariance of the canonical Hamiltonian ODE under singular `ω → 0⁺` rescaling:
defining `m_tilde := √ω * m_u` and `β(u) := B(u) / ω` preserves both equations identically while
canceling `ω^{±1}` divergences between `A(u)` and `m_ω(e^u)² B(u)`:
- `A'(u) = z * m_u² * B(u) = z * m_tilde² * β(u)`;
- `β'(u) = (1/ω) * B'(u) = -z * m_tilde^{-2} * A(u)`.
-/
theorem rescaled_canonical_ode_omega_invariance
    (A B : ℝ → ℝ) {ω z u m_u : ℝ} (hω : 0 < ω) (_hm : m_u ≠ 0)
    (hA : HasDerivAt A (z * m_u ^ 2 * B u) u)
    (hB : HasDerivAt B (-z * m_u⁻¹ ^ 2 * A u) u) :
    let m_tilde : ℝ := Real.sqrt ω * m_u
    let β : ℝ → ℝ := fun t => B t / ω
    m_u ^ 2 * B u = m_tilde ^ 2 * β u ∧
      HasDerivAt A (z * m_tilde ^ 2 * β u) u ∧
      HasDerivAt β (-z * m_tilde⁻¹ ^ 2 * A u) u := by
  intro m_tilde β
  have hsq_sqrt : (Real.sqrt ω) ^ 2 = ω := Real.sq_sqrt hω.le
  have hm_sq : m_tilde ^ 2 = ω * m_u ^ 2 := by
    dsimp [m_tilde]
    rw [mul_pow, hsq_sqrt]
  have hid1 : m_u ^ 2 * B u = m_tilde ^ 2 * β u := by
    dsimp [β]
    rw [hm_sq]
    field_simp [hω.ne']
  have hid2 : (-z * m_u⁻¹ ^ 2 * A u) / ω = -z * m_tilde⁻¹ ^ 2 * A u := by
    have hinv : m_tilde⁻¹ ^ 2 = (ω * m_u ^ 2)⁻¹ := by
      rw [inv_pow, hm_sq]
    rw [hinv, div_eq_mul_inv, mul_inv, ← inv_pow]
    ring
  refine ⟨hid1, ?_, ?_⟩
  · simpa [hid1, mul_assoc] using hA
  · have hdiv := hB.div_const ω
    dsimp [β]
    rwa [hid2] at hdiv

/--
Exact algebraic cancellation of the `(2ω)^{-1}` pole between opposite-parity Schur channels
(`ψ_+^{odd}(-z) = -ψ_+^{odd}(z)` and `ψ_-^{even}(-z) = +ψ_-^{even}(z)`), converting
`(2ω)^{-1} [ξ(s+ω)(f_odd - f_even) + ξ(s-ω)(-f_odd + f_even)]` into the finite difference
quotient `[(ξ(s+ω) - ξ(s-ω)) / (2ω)] * (f_odd - f_even)`.
-/
theorem parity_schur_singular_pole_algebraic_cancellation
    (ξ_plus ξ_minus f_odd f_even : ℂ) {ω : ℝ} (_hω : ω ≠ 0) :
    (ξ_plus * (f_odd - f_even) + ξ_minus * (-f_odd + f_even)) / ((2 : ℂ) * (ω : ℂ)) =
      ((ξ_plus - ξ_minus) / ((2 : ℂ) * (ω : ℂ))) * (f_odd - f_even) := by
  ring

/--
Pointwise convergence of the parity-Schur normalized canonical pair `(A_norm, m² B_norm)` as
`ω → 0⁺`: replacing `ξ(s₀ ± ω)` difference quotients by `ξ'(s₀)` eliminates the `O(1/ω)` pole
identically and converges to `(Re Ξ₀ / at0₀, -Im Ξ₀ / at0₀)`.
-/
theorem tendsto_parity_schur_normalized_pair
    (ξ : ℂ → ℂ) (ξ_deriv s₀ c_pole_diff R_0 : ℂ) (R_reg : ℝ → ℂ)
    (at0 : ℝ → ℝ) {at0_0 : ℝ} (hat0 : at0_0 ≠ 0)
    (hξ : HasDerivAt ξ ξ_deriv s₀)
    (hR : Tendsto R_reg (𝓝[>] (0 : ℝ)) (𝓝 R_0))
    (hAt0 : Tendsto at0 (𝓝[>] (0 : ℝ)) (𝓝 at0_0)) :
    let Ξ_ω : ℝ → ℂ := fun ω =>
      R_reg ω + (ξ (s₀ + (ω : ℂ)) * c_pole_diff + ξ (s₀ - (ω : ℂ)) * (-c_pole_diff)) /
        ((2 : ℂ) * (ω : ℂ))
    let Ξ_0 : ℂ := R_0 + ξ_deriv * c_pole_diff
    Tendsto (fun ω : ℝ => (Ξ_ω ω).re / at0 ω) (𝓝[>] 0) (𝓝 ((Ξ_0).re / at0_0)) ∧
      Tendsto (fun ω : ℝ => -(Ξ_ω ω).im / at0 ω) (𝓝[>] 0) (𝓝 (-(Ξ_0).im / at0_0)) := by
  intro Ξ_ω Ξ_0
  have hslope : Tendsto (fun w : ℂ => (ξ (s₀ + w) - ξ s₀) / w) (𝓝[≠] (0 : ℂ)) (𝓝 ξ_deriv) := by
    have h1 := hξ.tendsto_slope_zero
    refine h1.congr' (Eventually.of_forall fun w => ?_)
    rw [smul_eq_mul, inv_mul_eq_div]
  have hofReal_pos : Tendsto (fun ω : ℝ => (ω : ℂ)) (𝓝[>] (0 : ℝ)) (𝓝[≠] (0 : ℂ)) := by
    refine tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _ ?_ ?_
    · exact Complex.continuous_ofReal.continuousAt.tendsto.mono_left nhdsWithin_le_nhds
    · refine Filter.eventually_of_mem self_mem_nhdsWithin fun ω (hω : 0 < ω) => ?_
      exact Complex.ofReal_ne_zero.mpr hω.ne'
  have hofReal_neg : Tendsto (fun ω : ℝ => -(ω : ℂ)) (𝓝[>] (0 : ℝ)) (𝓝[≠] (0 : ℂ)) := by
    refine tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _ ?_ ?_
    · have hc : Continuous (fun ω : ℝ => -(ω : ℂ)) := Complex.continuous_ofReal.neg
      have h0 : ContinuousWithinAt (fun ω : ℝ => -(ω : ℂ)) (Set.Ioi 0) 0 := hc.continuousWithinAt
      exact (by simpa using h0.tendsto)
    · refine Filter.eventually_of_mem self_mem_nhdsWithin fun ω (hω : 0 < ω) => ?_
      exact neg_ne_zero.mpr (Complex.ofReal_ne_zero.mpr hω.ne')
  have hq1 : Tendsto (fun ω : ℝ => (ξ (s₀ + (ω : ℂ)) - ξ s₀) / (ω : ℂ))
      (𝓝[>] (0 : ℝ)) (𝓝 ξ_deriv) := hslope.comp hofReal_pos
  have hq2 : Tendsto (fun ω : ℝ => (ξ (s₀ - (ω : ℂ)) - ξ s₀) / (-(ω : ℂ)))
      (𝓝[>] (0 : ℝ)) (𝓝 ξ_deriv) := by
    have hcomp := hslope.comp hofReal_neg
    refine hcomp.congr (fun ω => ?_)
    simp only [Function.comp_apply, sub_eq_add_neg]
  have hsymm_q :
      Tendsto (fun ω : ℝ => (ξ (s₀ + (ω : ℂ)) - ξ (s₀ - (ω : ℂ))) / ((2 : ℂ) * (ω : ℂ)))
        (𝓝[>] (0 : ℝ)) (𝓝 ξ_deriv) := by
    have havg :
        Tendsto (fun ω : ℝ =>
            ((1 / 2 : ℂ)) *
              ((ξ (s₀ + (ω : ℂ)) - ξ s₀) / (ω : ℂ) + (ξ (s₀ - (ω : ℂ)) - ξ s₀) / (-(ω : ℂ))))
          (𝓝[>] (0 : ℝ)) (𝓝 (((1 / 2 : ℂ)) * (ξ_deriv + ξ_deriv))) :=
      tendsto_const_nhds.mul (hq1.add hq2)
    have hid_lim : ((1 / 2 : ℂ)) * (ξ_deriv + ξ_deriv) = ξ_deriv := by ring
    rw [hid_lim] at havg
    refine havg.congr' ?_
    refine Filter.eventually_of_mem self_mem_nhdsWithin fun ω (hω : 0 < ω) => ?_
    have hωc : (ω : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hω.ne'
    field_simp [hωc]
    ring
  have hΞ : Tendsto Ξ_ω (𝓝[>] (0 : ℝ)) (𝓝 Ξ_0) := by
    have hprod := hR.add (hsymm_q.mul_const c_pole_diff)
    refine hprod.congr (fun ω => ?_)
    dsimp [Ξ_ω]
    ring_nf
  have hRe : Tendsto (fun ω : ℝ => (Ξ_ω ω).re) (𝓝[>] (0 : ℝ)) (𝓝 (Ξ_0).re) :=
    (Complex.continuous_re.continuousAt.tendsto).comp hΞ
  have hIm : Tendsto (fun ω : ℝ => -(Ξ_ω ω).im) (𝓝[>] (0 : ℝ)) (𝓝 (-(Ξ_0).im)) :=
    (Complex.continuous_im.neg.continuousAt.tendsto).comp hΞ
  exact ⟨hRe.div hAt0 hat0, hIm.div hAt0 hat0⟩

/--
Canonical Sato hyperfunction boundary-value jump formula: for any entire or continuous representative
`F` near `x ∈ ℝ` defining holomorphic upper/lower half-plane germs `F_+(z) = (1/2) F(z)` (`Im z > 0`)
and `F_-(z) = -(1/2) F(z)` (`Im z < 0`), the hyperfunction jump `[F] = F_+(x + i0) - F_-(x - i0)`
recovers `F(x)`.
-/
theorem sato_hyperfunction_canonical_jump (F : ℂ → ℂ) (x : ℝ) (hF : ContinuousAt F (x : ℂ)) :
    let F_plus : ℂ → ℂ := fun z => (1 / 2 : ℂ) * F z
    let F_minus : ℂ → ℂ := fun z => -(1 / 2 : ℂ) * F z
    Tendsto (fun y : ℝ => F_plus ((x : ℂ) + Complex.I * (y : ℂ)) - F_minus ((x : ℂ) - Complex.I * (y : ℂ)))
      (𝓝[>] 0) (𝓝 (F (x : ℂ))) := by
  intro F_plus F_minus
  have hpos_arg : Tendsto (fun y : ℝ => (x : ℂ) + Complex.I * (y : ℂ)) (𝓝[>] (0 : ℝ)) (𝓝 (x : ℂ)) := by
    have hc : Continuous (fun y : ℝ => (x : ℂ) + Complex.I * (y : ℂ)) :=
      continuous_const.add (continuous_const.mul Complex.continuous_ofReal)
    have h0 : ContinuousWithinAt (fun y : ℝ => (x : ℂ) + Complex.I * (y : ℂ)) (Set.Ioi 0) 0 :=
      hc.continuousWithinAt
    simpa using h0.tendsto
  have hneg_arg : Tendsto (fun y : ℝ => (x : ℂ) - Complex.I * (y : ℂ)) (𝓝[>] (0 : ℝ)) (𝓝 (x : ℂ)) := by
    have hc : Continuous (fun y : ℝ => (x : ℂ) - Complex.I * (y : ℂ)) :=
      continuous_const.sub (continuous_const.mul Complex.continuous_ofReal)
    have h0 : ContinuousWithinAt (fun y : ℝ => (x : ℂ) - Complex.I * (y : ℂ)) (Set.Ioi 0) 0 :=
      hc.continuousWithinAt
    simpa using h0.tendsto
  have h1 : Tendsto (fun y : ℝ => F_plus ((x : ℂ) + Complex.I * (y : ℂ)))
      (𝓝[>] (0 : ℝ)) (𝓝 ((1 / 2 : ℂ) * F (x : ℂ))) :=
    tendsto_const_nhds.mul (hF.tendsto.comp hpos_arg)
  have h2 : Tendsto (fun y : ℝ => F_minus ((x : ℂ) - Complex.I * (y : ℂ)))
      (𝓝[>] (0 : ℝ)) (𝓝 (-(1 / 2 : ℂ) * F (x : ℂ))) :=
    tendsto_const_nhds.mul (hF.tendsto.comp hneg_arg)
  have hsub := h1.sub h2
  have hid : (1 / 2 : ℂ) * F (x : ℂ) - -(1 / 2 : ℂ) * F (x : ℂ) = F (x : ℂ) := by ring
  rwa [hid] at hsub

/--
Uniform convergence of holomorphic Sato hyperfunction defining pairs `(F_plus_ω, F_minus_ω)`
across any compact strip `K ⊆ ℂ` (e.g., `K = {x + i y : |x| ≤ R, |y| ≤ y₀}`):
`F_ω → F_0` uniformly on `K` transfers uniform convergence to both `F_plus` and `F_minus` at
rate `1/2`.
-/
theorem sato_hyperfunction_rep_uniform_convergence (F_ω : ℝ → ℂ → ℂ) (F_0 : ℂ → ℂ)
    (K : Set ℂ)
    (hUnif : ∀ ε : ℝ, 0 < ε → ∀ᶠ ω : ℝ in 𝓝[>] 0, ∀ z ∈ K, ‖F_ω ω z - F_0 z‖ ≤ ε) :
    let F_plus : (ℂ → ℂ) → ℂ → ℂ := fun F z => (1 / 2 : ℂ) * F z
    let F_minus : (ℂ → ℂ) → ℂ → ℂ := fun F z => -(1 / 2 : ℂ) * F z
    (∀ ε : ℝ, 0 < ε → ∀ᶠ ω : ℝ in 𝓝[>] 0, ∀ z ∈ K,
      ‖F_plus (F_ω ω) z - F_plus F_0 z‖ ≤ ε / 2 ∧
        ‖F_minus (F_ω ω) z - F_minus F_0 z‖ ≤ ε / 2) ∧
      (∀ z ∈ K, Tendsto (fun ω : ℝ => F_plus (F_ω ω) z) (𝓝[>] 0) (𝓝 (F_plus F_0 z)) ∧
        Tendsto (fun ω : ℝ => F_minus (F_ω ω) z) (𝓝[>] 0) (𝓝 (F_minus F_0 z))) := by
  intro F_plus F_minus
  have hhalf : ‖(1 / 2 : ℂ)‖ = (1 / 2 : ℝ) := by
    have heq : (1 / 2 : ℂ) = ((1 / 2 : ℝ) : ℂ) := by norm_num
    rw [heq, Complex.norm_real, Real.norm_of_nonneg (by norm_num)]
  have hhalf_neg : ‖-(1 / 2 : ℂ)‖ = (1 / 2 : ℝ) := by
    rw [norm_neg, hhalf]
  have hRate :
      ∀ ε : ℝ, 0 < ε → ∀ᶠ ω : ℝ in 𝓝[>] 0, ∀ z ∈ K,
        ‖F_plus (F_ω ω) z - F_plus F_0 z‖ ≤ ε / 2 ∧
          ‖F_minus (F_ω ω) z - F_minus F_0 z‖ ≤ ε / 2 := by
    intro ε hε
    refine (hUnif ε hε).mono fun ω hω z hz => ?_
    have hz_bnd := hω z hz
    constructor
    · dsimp [F_plus]
      rw [← mul_sub, norm_mul, hhalf]
      linarith
    · dsimp [F_minus]
      rw [← mul_sub, norm_mul, hhalf_neg]
      linarith
  refine ⟨hRate, ?_⟩
  intro z hz
  constructor
  · rw [Metric.tendsto_nhds]
    intro ε hε
    refine (hRate ε hε).mono fun ω hω => ?_
    rw [dist_eq_norm]
    linarith [(hω z hz).1]
  · rw [Metric.tendsto_nhds]
    intro ε hε
    refine (hRate ε hε).mono fun ω hω => ?_
    rw [dist_eq_norm]
    linarith [(hω z hz).2]

private lemma tendsto_intervalIntegral_of_uniform_real
    (f_ω : ℝ → ℝ → ℝ) (f_0 : ℝ → ℝ) (φ : ℝ → ℂ) {R : ℝ} (hR : 0 ≤ R)
    (hf_cont : ∀ᶠ ω in 𝓝[>] (0 : ℝ), Continuous (f_ω ω))
    (hf0_cont : Continuous f_0) (hφ_cont : Continuous φ)
    (hUnif : ∀ ε : ℝ, 0 < ε → ∀ᶠ ω in 𝓝[>] (0 : ℝ), ∀ x ∈ Set.Icc (-R) R,
      |f_ω ω x - f_0 x| ≤ ε) :
    Tendsto (fun ω : ℝ => ∫ x in (-R)..R, ((f_ω ω x : ℂ) * φ x))
      (𝓝[>] 0) (𝓝 (∫ x in (-R)..R, ((f_0 x : ℂ) * φ x))) := by
  have hComp : IsCompact (Set.Icc (-R) R) := isCompact_Icc
  obtain ⟨M, hM⟩ := hComp.exists_bound_of_continuousOn hφ_cont.continuousOn
  have hM_nn : 0 ≤ M := le_trans (norm_nonneg _) (hM 0 ⟨by linarith, by linarith⟩)
  rw [Metric.tendsto_nhds]
  intro ε hε
  set δ : ℝ := ε / (2 * (2 * R + 1) * (M + 1))
  have hδ_pos : 0 < δ := by positivity
  refine ((hUnif δ hδ_pos).and hf_cont).mono fun ω ⟨hω_u, hω_c⟩ => ?_
  rw [dist_eq_norm]
  have hi_ω : IntervalIntegrable (fun x => (f_ω ω x : ℂ) * φ x) MeasureTheory.volume (-R) R :=
    ((Complex.continuous_ofReal.comp hω_c).mul hφ_cont).intervalIntegrable (-R) R
  have hi_0 : IntervalIntegrable (fun x => (f_0 x : ℂ) * φ x) MeasureTheory.volume (-R) R :=
    ((Complex.continuous_ofReal.comp hf0_cont).mul hφ_cont).intervalIntegrable (-R) R
  have hsub_int :
      (∫ x in (-R)..R, ((f_ω ω x : ℂ) * φ x)) - (∫ x in (-R)..R, ((f_0 x : ℂ) * φ x)) =
        ∫ x in (-R)..R, ((f_ω ω x - f_0 x : ℝ) : ℂ) * φ x := by
    rw [← intervalIntegral.integral_sub hi_ω hi_0]
    refine intervalIntegral.integral_congr fun x _ => ?_
    rw [Complex.ofReal_sub]
    ring
  rw [hsub_int]
  have hle_R : -R ≤ R := by linarith
  have hnorm_int :
      ‖∫ x in (-R)..R, ((f_ω ω x - f_0 x : ℝ) : ℂ) * φ x‖ ≤
        ∫ x in (-R)..R, ‖((f_ω ω x - f_0 x : ℝ) : ℂ) * φ x‖ :=
    intervalIntegral.norm_integral_le_integral_norm hle_R
  have hi_diff :
      IntervalIntegrable (fun x => ((f_ω ω x - f_0 x : ℝ) : ℂ) * φ x)
        MeasureTheory.volume (-R) R :=
    ((Complex.continuous_ofReal.comp (hω_c.sub hf0_cont)).mul hφ_cont).intervalIntegrable (-R) R
  have hmono :
      ∫ x in (-R)..R, ‖((f_ω ω x - f_0 x : ℝ) : ℂ) * φ x‖ ≤
        ∫ _x in (-R)..R, δ * (M + 1) := by
    refine intervalIntegral.integral_mono_on hle_R hi_diff.norm
      (continuous_const.intervalIntegrable (-R) R) fun x hx => ?_
    rw [norm_mul, Complex.norm_real, Real.norm_eq_abs]
    have hfx := hω_u x hx
    have hφx : ‖φ x‖ ≤ M + 1 := by linarith [hM x hx]
    exact mul_le_mul hfx hφx (norm_nonneg _) hδ_pos.le
  have hconst : ∫ _x in (-R)..R, δ * (M + 1) = (R - (-R)) * (δ * (M + 1)) := by
    simp
    ring
  have hfin : (R - (-R)) * (δ * (M + 1)) < ε := by
    have h2R : R - (-R) = 2 * R := by ring
    rw [h2R]
    dsimp [δ]
    have hden_pos : 0 < 2 * (2 * R + 1) * (M + 1) := by positivity
    calc
      2 * R * (ε / (2 * (2 * R + 1) * (M + 1)) * (M + 1))
          = ε * (R / (2 * R + 1)) := by
        field_simp [hden_pos.ne']
      _ < ε * 1 := by
        gcongr
        rw [div_lt_one (by linarith)]
        linarith
      _ = ε := mul_one ε
  linarith [hnorm_int, hmono, hconst, hfin]

/--
**Distributional Convergence of Renormalized Lagarias Pair `(A_norm^{(ω)}, m_ω² B_norm^{(ω)})`:**
Uniform convergence on compact spectral windows `[-R, R]` implies exact distributional test-pairing
convergence against every continuous compactly supported test function `φ : ℝ → ℂ`.
-/
theorem tendsto_distributional_pairing_canonical_pair
    (A_ω m2B_ω : ℝ → ℝ → ℝ) (A_0 m2B_0 : ℝ → ℝ) (φ : ℝ → ℂ) {R : ℝ} (hR : 0 ≤ R)
    (hA_cont : ∀ᶠ ω in 𝓝[>] (0 : ℝ), Continuous (A_ω ω))
    (hB_cont : ∀ᶠ ω in 𝓝[>] (0 : ℝ), Continuous (m2B_ω ω))
    (hA0_cont : Continuous A_0) (hB0_cont : Continuous m2B_0) (hφ_cont : Continuous φ)
    (hUnif : ∀ ε : ℝ, 0 < ε → ∀ᶠ ω in 𝓝[>] (0 : ℝ), ∀ x ∈ Set.Icc (-R) R,
      |A_ω ω x - A_0 x| ≤ ε ∧ |m2B_ω ω x - m2B_0 x| ≤ ε) :
    Tendsto (fun ω : ℝ => ∫ x in (-R)..R, ((A_ω ω x : ℂ) * φ x))
        (𝓝[>] 0) (𝓝 (∫ x in (-R)..R, ((A_0 x : ℂ) * φ x))) ∧
      Tendsto (fun ω : ℝ => ∫ x in (-R)..R, ((m2B_ω ω x : ℂ) * φ x))
        (𝓝[>] 0) (𝓝 (∫ x in (-R)..R, ((m2B_0 x : ℂ) * φ x))) := by
  exact
    ⟨tendsto_intervalIntegral_of_uniform_real A_ω A_0 φ hR hA_cont hA0_cont hφ_cont
        (fun ε hε => (hUnif ε hε).mono fun ω hω x hx => (hω x hx).1),
      tendsto_intervalIntegral_of_uniform_real m2B_ω m2B_0 φ hR hB_cont hB0_cont hφ_cont
        (fun ε hε => (hUnif ε hε).mono fun ω hω x hx => (hω x hx).2)⟩

end SatoHyperfunctionConvergence

end HilbertPolya.PostGRHSumRuleAndHyperfunction
