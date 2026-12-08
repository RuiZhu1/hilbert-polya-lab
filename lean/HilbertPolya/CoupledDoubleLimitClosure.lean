import HilbertPolya.PostGRHSumRuleAndHyperfunction

/-!
# Post-GRH Non-Commuting Double Limit & Coupled Diagonal Closure (`CoupledDoubleLimitClosure.lean`)

**Direction A (Post-GRH Closure Layer):** Building cleanly atop `PostGRHSumRuleAndHyperfunction.lean`
(which imports `GlobalInfiniteHorizon.lean` and `HilbertPolya.Statements`), this module formalizes
the resolution of the non-commuting double limit `(ω → 0⁺, a → +∞)` in the Suzuki–Burnol canonical
system and its coupled diagonal closure to the Lagarias de Branges space `B(E_Lag)`:

1. **Lorentzian Spike Blow-Up & Uncoupled `L²(ℝ)` Failure (`lim_{ω→0+} lim_{a→+∞} I_ω(a)/(4ω²) = +∞`):**
   - `lorentzian_inv_sq_integral_exact`: Exact arctangent evaluation
     `∫_{-δ}^{δ} (t^2 + ω^2)⁻¹ dt = (2 / ω) * arctan(δ / ω)`.
   - `lorentzian_spike_integral_lower_bound` & `lorentzian_spike_integral_inv_omega_blowup`:
     Proves that around any zero `γ₀ ≠ 0`,
     `(∫_{γ₀ - δ}^{γ₀ + δ} (ω^2 / ((u - γ₀)^2 + ω^2)) * (1 / u^2) du) / ω^2 ≥ c / ω → +∞` as `ω → 0⁺`.
   - `uncoupled_plancherel_renorm_tendsto_atTop`: Proves that any Plancherel renormalized energy
     dominating a positive multiple of the Lorentzian spike diverges to `+∞` as `ω → 0⁺`,
     explaining why uncoupled `L²(ℝ)` commutation fails.

2. **Shifted Mellin Strip Cauchy–Schwarz Tail Bound:**
   - `mellin_kernel_l2_tail_integral`: Exact `L²(a, ∞)` norm squared `∫_a^∞ ‖x^{-1/2 + i z}‖² dx = a^{-2 Im z} / (2 Im z)`
     for `a > 0` and `Im z > 0`.
   - `mellin_strip_tail_cauchy_schwarz_bound` & `mellin_strip_tail_uniform_y0_bound`:
     Applies Cauchy–Schwarz (`MeasureTheory.integral_mul_norm_le_Lp_mul_Lq`) on `(a, ∞)` with Lebesgue
     measure `dx`, yielding `‖∫_a^∞ D_ω(x) x^{-1/2 + i z} dx‖ ≤ √(∫_a^∞ ‖D_ω‖² dx) * a^{-y₀} / √(2 y₀)`.

3. **Universal Logarithmic Coupling Schedule (`ω(a) = c (ln a)^{-α}`):**
   - `universal_log_schedule_tail_tendsto_zero`: For every `c > 0`, `α > 0`, `y₀ > 0`, proves both
     `ω(a) → 0⁺` and `ω(a)^{-1/2} * a^{-y₀} → 0` as `a → +∞`.
   - `coupled_schedule_mellin_tail_tendsto_zero`: Transfers `tail_L2_sq(ω, a) ≤ M / ω` to
     `√(tail_L2_sq (ω a) a) * a^{-y₀} → 0`.

4. **Off-Axis Quadratic Cayley Convergence (`O(ω²)`):**
   - `symmetric_odd_even_taylor_bounds`: Elementary `O(ω²)` error bounds for symmetric difference
     quotients `(F(ω) - F(-ω)) / (2ω)` and midpoint averages `(F(ω) + F(-ω)) / 2` of any analytic
     function.
   - `cayley_off_axis_quadratic_convergence`: Proves
     `‖(1 / ω) * (1 - Θ_ω(z)) / (1 + Θ_ω(z)) - ξ'(1/2 - i z) / ξ(1/2 - i z)‖ ≤ C * ω²`.

5. **Post-GRH Coupled Strip Closure to `-i B_Lag(z) / A_Lag(z)` & Sum-Rule Closure:**
   - `completedRiemannXi_eq_completedRiemannZeta`, `completedRiemannXi_entire`,
     `completedRiemannXi_symm`, `completedRiemannXi_deriv_half`, `completedRiemannXi_ne_zero_of_rh`:
     Establishes the entire completed `ξ(s)` from Mathlib's `completedRiemannZeta₀` and its RH
     nonvanishing on `Re(s) > 1/2`.
   - `post_grh_coupled_strip_tendsto_lagarias` & `post_grh_coupled_strip_abs_im_tendsto_lagarias`:
     Under `Statements.RiemannZetaZerosOnLine`, proves convergence of the finite-horizon Cayley–Sato
     representative `C_{ω(a), a}(z)` along `ω(a) = c (ln a)^{-α}` to `ξ'(1/2 - i z) / ξ(1/2 - i z)`
     throughout `|Im z| ≥ y₀ > 0`.
   - `tendsto_suzuki_zero_slope_eq_lagarias` & `post_grh_coupled_sum_rule_tendsto_lagarias_zero_sum`:
     Under `Statements.RiemannZetaZerosOnLine`, proves `(1 / ω(a)) * ∫₀^{ln a} m_{ω(a)}(e^u)^{-2} du → B_Lag'(0) / A_Lag(0)`.
-/

set_option autoImplicit false

namespace HilbertPolya.CoupledDoubleLimitClosure

open Complex Real Filter Topology MeasureTheory
open scoped InnerProductSpace

/-! ### Part 1: Lorentzian Spike Blow-Up & Uncoupled `L²(ℝ)` Commutation Failure -/

section LorentzianBlowup

/--
Exact arctangent integral of the symmetric Lorentzian kernel on `[-δ, δ]`:
`∫ t in (-δ)..δ, (t^2 + ω^2)⁻¹ = (2 / ω) * Real.arctan (δ / ω)`.
-/
theorem lorentzian_inv_sq_integral_exact (δ : ℝ) {ω : ℝ} (hω : ω ≠ 0) :
    ∫ t in (-δ)..δ, (t ^ 2 + ω ^ 2)⁻¹ = (2 / ω) * Real.arctan (δ / ω) := by
  have hfun : (fun t : ℝ => (t ^ 2 + ω ^ 2)⁻¹) = fun t : ℝ => (ω ^ 2 + t ^ 2)⁻¹ := by
    ext t
    rw [add_comm]
  rw [hfun, integral_inv_sq_add_sq hω, neg_div, Real.arctan_neg]
  ring

/--
Exact lower bound for the normalized Lorentzian zero-spike integral around `γ₀ ≠ 0`:
when `0 < δ < |γ₀|` and `0 < ω`,
`(2 * arctan(δ / ω)) / ((|γ₀| + δ)^2 * ω) ≤ (∫_{γ₀ - δ}^{γ₀ + δ} (ω^2 / ((u - γ₀)^2 + ω^2)) * (1 / u^2) du) / ω^2`.
-/
theorem lorentzian_spike_integral_lower_bound
    {γ₀ δ ω : ℝ} (hδ_pos : 0 < δ) (hδ_lt : δ < |γ₀|) (hω : 0 < ω) :
    (2 * Real.arctan (δ / ω)) / ((|γ₀| + δ) ^ 2 * ω) ≤
      (∫ u in (γ₀ - δ)..(γ₀ + δ), (ω ^ 2 / ((u - γ₀) ^ 2 + ω ^ 2)) * (1 / u ^ 2)) / ω ^ 2 := by
  have hle : γ₀ - δ ≤ γ₀ + δ := by linarith
  have hu_ne : ∀ u ∈ Set.Icc (γ₀ - δ) (γ₀ + δ), u ≠ 0 := by
    intro u hu
    have hdiff : |γ₀ - u| ≤ δ := abs_le.mpr ⟨by linarith [hu.2], by linarith [hu.1]⟩
    have htri : |γ₀| ≤ |u| + |γ₀ - u| := by
      calc
        |γ₀| = |u + (γ₀ - u)| := by ring_nf
        _ ≤ |u| + |γ₀ - u| := abs_add_le u (γ₀ - u)
    have hpos_abs : 0 < |u| := by linarith
    exact abs_pos.mp hpos_abs
  have hu_sq_le : ∀ u ∈ Set.Icc (γ₀ - δ) (γ₀ + δ), u ^ 2 ≤ (|γ₀| + δ) ^ 2 := by
    intro u hu
    have hdiff : |u - γ₀| ≤ δ := abs_le.mpr ⟨by linarith [hu.1], by linarith [hu.2]⟩
    have htri : |u| ≤ |γ₀| + δ := by
      calc
        |u| = |(u - γ₀) + γ₀| := by ring_nf
        _ ≤ |u - γ₀| + |γ₀| := abs_add_le (u - γ₀) γ₀
        _ ≤ δ + |γ₀| := by linarith
        _ = |γ₀| + δ := add_comm _ _
    have hsq : |u| ^ 2 ≤ (|γ₀| + δ) ^ 2 := pow_le_pow_left₀ (abs_nonneg u) htri 2
    simpa [sq_abs] using hsq
  have hden_pos : 0 < (|γ₀| + δ) ^ 2 := by positivity
  let f : ℝ → ℝ := fun u => ((u - γ₀) ^ 2 + ω ^ 2)⁻¹ * ((|γ₀| + δ) ^ 2)⁻¹
  let g : ℝ → ℝ := fun u => ((u - γ₀) ^ 2 + ω ^ 2)⁻¹ * (u ^ 2)⁻¹
  have hf_cont : Continuous f := by
    refine Continuous.mul ?_ continuous_const
    refine Continuous.inv₀ ?_ (fun u => by positivity)
    exact ((continuous_id.sub continuous_const).pow 2).add continuous_const
  have hf_int : IntervalIntegrable f volume (γ₀ - δ) (γ₀ + δ) :=
    hf_cont.intervalIntegrable (γ₀ - δ) (γ₀ + δ)
  have hg_cont : ContinuousOn g (Set.Icc (γ₀ - δ) (γ₀ + δ)) := by
    refine ContinuousOn.mul ?_ ?_
    · refine ContinuousOn.inv₀ ?_ (fun u _ => by positivity)
      exact (((continuousOn_id.sub continuousOn_const).pow 2).add continuousOn_const)
    · refine ContinuousOn.inv₀ (continuousOn_id.pow 2) ?_
      intro u hu
      exact pow_ne_zero 2 (hu_ne u hu)
  have hg_int : IntervalIntegrable g volume (γ₀ - δ) (γ₀ + δ) :=
    hg_cont.intervalIntegrable_of_Icc hle
  have hpt : ∀ u ∈ Set.Icc (γ₀ - δ) (γ₀ + δ), f u ≤ g u := by
    intro u hu
    have hu2_pos : 0 < u ^ 2 := sq_pos_of_ne_zero (hu_ne u hu)
    have hinv_le : ((|γ₀| + δ) ^ 2)⁻¹ ≤ (u ^ 2)⁻¹ :=
      inv_anti₀ hu2_pos (hu_sq_le u hu)
    have hlor_nn : 0 ≤ ((u - γ₀) ^ 2 + ω ^ 2)⁻¹ := by positivity
    exact mul_le_mul_of_nonneg_left hinv_le hlor_nn
  have hmono : ∫ u in (γ₀ - δ)..(γ₀ + δ), f u ≤ ∫ u in (γ₀ - δ)..(γ₀ + δ), g u :=
    intervalIntegral.integral_mono_on hle hf_int hg_int hpt
  have hg_eq :
      (∫ u in (γ₀ - δ)..(γ₀ + δ), (ω ^ 2 / ((u - γ₀) ^ 2 + ω ^ 2)) * (1 / u ^ 2)) / ω ^ 2 =
        ∫ u in (γ₀ - δ)..(γ₀ + δ), g u := by
    rw [← intervalIntegral.integral_div]
    congr 1
    ext u
    dsimp [g]
    have hω2_ne : ω ^ 2 ≠ 0 := pow_ne_zero 2 hω.ne'
    calc
      (ω ^ 2 / ((u - γ₀) ^ 2 + ω ^ 2) * (1 / u ^ 2)) / ω ^ 2
          = (ω ^ 2 / ω ^ 2) * (((u - γ₀) ^ 2 + ω ^ 2)⁻¹ * (u ^ 2)⁻¹) := by ring
      _ = ((u - γ₀) ^ 2 + ω ^ 2)⁻¹ * (u ^ 2)⁻¹ := by rw [div_self hω2_ne, one_mul]
  have hf_eq :
      ∫ u in (γ₀ - δ)..(γ₀ + δ), f u = (2 * Real.arctan (δ / ω)) / ((|γ₀| + δ) ^ 2 * ω) := by
    dsimp [f]
    rw [intervalIntegral.integral_mul_const]
    have hshift :
        ∫ u in (γ₀ - δ)..(γ₀ + δ), ((u - γ₀) ^ 2 + ω ^ 2)⁻¹ =
          ∫ t in (-δ)..δ, (t ^ 2 + ω ^ 2)⁻¹ := by
      rw [intervalIntegral.integral_comp_sub_right (fun t : ℝ => (t ^ 2 + ω ^ 2)⁻¹) γ₀]
      have h1 : γ₀ - δ - γ₀ = -δ := by ring
      have h2 : γ₀ + δ - γ₀ = δ := by ring
      rw [h1, h2]
    rw [hshift, lorentzian_inv_sq_integral_exact δ hω.ne']
    field_simp [hω.ne', hden_pos.ne']
  rw [hg_eq]
  linarith [hmono, hf_eq]

/--
**Lorentzian Spike `1/ω` Blow-Up Theorem:**
Around any zero `γ₀ ≠ 0` and radius `0 < δ < |γ₀|`, the normalized spike integral satisfies
`c / ω ≤ (∫_{γ₀ - δ}^{γ₀ + δ} (ω^2 / ((u - γ₀)^2 + ω^2)) * (1 / u^2) du) / ω^2` on `0 < ω ≤ δ`
for `c = π / (2 * (|γ₀| + δ)^2) > 0`, and therefore diverges to `+∞` as `ω → 0⁺`.
-/
theorem lorentzian_spike_integral_inv_omega_blowup
    {γ₀ δ : ℝ} (hδ_pos : 0 < δ) (hδ_lt : δ < |γ₀|) :
    let c : ℝ := Real.pi / (2 * (|γ₀| + δ) ^ 2)
    0 < c ∧
      (∀ ω ∈ Set.Ioc 0 δ,
        c / ω ≤
          (∫ u in (γ₀ - δ)..(γ₀ + δ), (ω ^ 2 / ((u - γ₀) ^ 2 + ω ^ 2)) * (1 / u ^ 2)) / ω ^ 2) ∧
      Tendsto
        (fun ω : ℝ =>
          (∫ u in (γ₀ - δ)..(γ₀ + δ), (ω ^ 2 / ((u - γ₀) ^ 2 + ω ^ 2)) * (1 / u ^ 2)) / ω ^ 2)
        (𝓝[>] 0) atTop := by
  intro c
  have hc_pos : 0 < c := by
    dsimp [c]
    positivity
  have hIoc_bnd : ∀ ω ∈ Set.Ioc 0 δ,
      c / ω ≤
        (∫ u in (γ₀ - δ)..(γ₀ + δ), (ω ^ 2 / ((u - γ₀) ^ 2 + ω ^ 2)) * (1 / u ^ 2)) / ω ^ 2 := by
    intro ω hω
    have hω_pos : 0 < ω := hω.1
    have hω_le : ω ≤ δ := hω.2
    have h1_le : 1 ≤ δ / ω := (one_le_div hω_pos).mpr hω_le
    have harctan : Real.pi / 4 ≤ Real.arctan (δ / ω) := by
      calc
        Real.pi / 4 = Real.arctan 1 := Real.arctan_one.symm
        _ ≤ Real.arctan (δ / ω) := Real.arctan_mono h1_le
    have hden_pos : 0 < (|γ₀| + δ) ^ 2 * ω := by positivity
    have hnum_le : Real.pi / 2 ≤ 2 * Real.arctan (δ / ω) := by linarith
    have hdiv_le :
        (Real.pi / 2) / ((|γ₀| + δ) ^ 2 * ω) ≤
          (2 * Real.arctan (δ / ω)) / ((|γ₀| + δ) ^ 2 * ω) :=
      div_le_div_of_nonneg_right hnum_le hden_pos.le
    have hden_ne : (|γ₀| + δ) ^ 2 ≠ 0 := by positivity
    have hc_eq : c / ω = (Real.pi / 2) / ((|γ₀| + δ) ^ 2 * ω) := by
      dsimp [c]
      field_simp [hω_pos.ne', hden_ne]
    exact (hc_eq.le.trans hdiv_le).trans (lorentzian_spike_integral_lower_bound hδ_pos hδ_lt hω_pos)
  have hc_top : Tendsto (fun ω : ℝ => c / ω) (𝓝[>] 0) atTop := by
    rw [Filter.tendsto_atTop]
    intro M
    have hinv := (Filter.tendsto_atTop.mp tendsto_inv_nhdsGT_zero) (M / c)
    refine hinv.mono fun ω hω => ?_
    rw [div_eq_mul_inv, mul_comm]
    exact (div_le_iff₀ hc_pos).mp hω
  have hspike_top :
      Tendsto
        (fun ω : ℝ =>
          (∫ u in (γ₀ - δ)..(γ₀ + δ), (ω ^ 2 / ((u - γ₀) ^ 2 + ω ^ 2)) * (1 / u ^ 2)) / ω ^ 2)
        (𝓝[>] 0) atTop := by
    refine tendsto_atTop_mono' (𝓝[>] 0) ?_ hc_top
    filter_upwards [Ioc_mem_nhdsGT hδ_pos] with ω hω
    exact hIoc_bnd ω hω
  exact ⟨hc_pos, hIoc_bnd, hspike_top⟩

/--
**Uncoupled `L²(ℝ)` Plancherel Divergence Theorem:**
Any renormalized Plancherel energy `I_renorm(ω)` (such as `I_ω(∞) / (4 ω²)`) that dominates a
positive multiple `κ > 0` of a Lorentzian spike around a critical-line zero `γ₀ ≠ 0` diverges to
`+∞` as `ω → 0⁺`, ruling out any finite limit `lim_{ω→0+} lim_{a→+∞} I_ω(a)/(4ω²)`.
-/
theorem uncoupled_plancherel_renorm_tendsto_atTop
    (I_renorm : ℝ → ℝ) {γ₀ δ κ : ℝ} (hδ_pos : 0 < δ) (hδ_lt : δ < |γ₀|) (hκ : 0 < κ)
    (hDom : ∀ᶠ ω : ℝ in 𝓝[>] 0,
      κ * ((∫ u in (γ₀ - δ)..(γ₀ + δ), (ω ^ 2 / ((u - γ₀) ^ 2 + ω ^ 2)) * (1 / u ^ 2)) / ω ^ 2) ≤
        I_renorm ω) :
    Tendsto I_renorm (𝓝[>] 0) atTop ∧ ¬ ∃ L : ℝ, Tendsto I_renorm (𝓝[>] 0) (𝓝 L) := by
  have hspike := (lorentzian_spike_integral_inv_omega_blowup hδ_pos hδ_lt).2.2
  have hscaled :
      Tendsto
        (fun ω : ℝ =>
          κ * ((∫ u in (γ₀ - δ)..(γ₀ + δ), (ω ^ 2 / ((u - γ₀) ^ 2 + ω ^ 2)) * (1 / u ^ 2)) / ω ^ 2))
        (𝓝[>] 0) atTop := by
    rw [Filter.tendsto_atTop]
    intro M
    have hM := (Filter.tendsto_atTop.mp hspike) (M / κ)
    refine hM.mono fun ω hω => ?_
    exact (div_le_iff₀' hκ).mp hω
  have hTop : Tendsto I_renorm (𝓝[>] 0) atTop := tendsto_atTop_mono' (𝓝[>] 0) hDom hscaled
  refine ⟨hTop, ?_⟩
  rintro ⟨L, hL⟩
  exact not_tendsto_nhds_of_tendsto_atTop hTop L hL

end LorentzianBlowup

/-! ### Part 2: Shifted Mellin Strip Cauchy–Schwarz Tail Bound -/

section MellinStripCauchySchwarz

private lemma re_neg_half_add_I_mul (z : ℂ) :
    (-(1 / 2 : ℂ) + Complex.I * z).re = -1 / 2 - z.im := by
  have h12 : (1 / 2 : ℂ) = ((1 / 2 : ℝ) : ℂ) := by push_cast; rfl
  rw [Complex.add_re, Complex.neg_re, h12, Complex.ofReal_re, Complex.mul_re,
    Complex.I_re, Complex.I_im]
  ring

/--
Exact `L²((a, ∞), dx)` norm squared of the shifted Mellin kernel `x^{-1/2 + i z}` for `a > 0`
and `z.im > 0`:
`∫_{x > a} ‖x^{-1/2 + i z}‖² dx = a^{-2 z.im} / (2 z.im)`.
-/
theorem mellin_kernel_l2_tail_integral {a : ℝ} (ha : 0 < a) {z : ℂ} (hz : 0 < z.im) :
    IntegrableOn (fun x : ℝ => ‖(x : ℂ) ^ (-(1 / 2 : ℂ) + Complex.I * z)‖ ^ 2) (Set.Ioi a) ∧
      ∫ x in Set.Ioi a, ‖(x : ℂ) ^ (-(1 / 2 : ℂ) + Complex.I * z)‖ ^ 2 =
        a ^ (-2 * z.im) / (2 * z.im) := by
  have hlt : -1 - 2 * z.im < -1 := by linarith
  have hint_rpow : IntegrableOn (fun x : ℝ => x ^ (-1 - 2 * z.im)) (Set.Ioi a) :=
    integrableOn_Ioi_rpow_of_lt hlt ha
  have heq_on : Set.EqOn
      (fun x : ℝ => ‖(x : ℂ) ^ (-(1 / 2 : ℂ) + Complex.I * z)‖ ^ 2)
      (fun x : ℝ => x ^ (-1 - 2 * z.im)) (Set.Ioi a) := by
    intro x hx
    have hx_pos : 0 < x := ha.trans hx
    dsimp only
    rw [Complex.norm_cpow_eq_rpow_re_of_pos hx_pos, re_neg_half_add_I_mul z,
      ← Real.rpow_two, ← Real.rpow_mul hx_pos.le]
    congr 1
    ring
  have hint_norm :
      IntegrableOn (fun x : ℝ => ‖(x : ℂ) ^ (-(1 / 2 : ℂ) + Complex.I * z)‖ ^ 2) (Set.Ioi a) :=
    hint_rpow.congr_fun heq_on.symm measurableSet_Ioi
  have hval :
      ∫ x in Set.Ioi a, ‖(x : ℂ) ^ (-(1 / 2 : ℂ) + Complex.I * z)‖ ^ 2 =
        a ^ (-2 * z.im) / (2 * z.im) := by
    rw [setIntegral_congr_fun measurableSet_Ioi heq_on, integral_Ioi_rpow_of_lt hlt ha]
    have hexp : -1 - 2 * z.im + 1 = -(2 * z.im) := by ring
    rw [hexp, neg_div_neg_eq]
    congr 2
    ring
  exact ⟨hint_norm, hval⟩

/--
**Mellin Strip Cauchy–Schwarz Tail Bound:**
For `a > 0`, `z.im > 0`, and any `L²(a, ∞)` defect function `D : ℝ → ℂ` (e.g. `D_ω(x)` in Suzuki's
Lebesgue measure `dx`),
`‖∫_{x > a} D(x) x^{-1/2 + i z} dx‖ ≤ √(∫_{x > a} ‖D x‖² dx) * (a^{-z.im} / √(2 z.im))`.
-/
theorem mellin_strip_tail_cauchy_schwarz_bound
    (D : ℝ → ℂ) {a : ℝ} (ha : 0 < a) {z : ℂ} (hz : 0 < z.im)
    (hD_meas : AEStronglyMeasurable D (volume.restrict (Set.Ioi a)))
    (hD_L2 : IntegrableOn (fun x : ℝ => ‖D x‖ ^ 2) (Set.Ioi a)) :
    ‖∫ x in Set.Ioi a, D x * (x : ℂ) ^ (-(1 / 2 : ℂ) + Complex.I * z)‖ ≤
      Real.sqrt (∫ x in Set.Ioi a, ‖D x‖ ^ 2) * (a ^ (-z.im) / Real.sqrt (2 * z.im)) := by
  let μ : Measure ℝ := volume.restrict (Set.Ioi a)
  let g : ℝ → ℂ := fun x => (x : ℂ) ^ (-(1 / 2 : ℂ) + Complex.I * z)
  have hg_meas : AEStronglyMeasurable g μ := by
    refine ContinuousOn.aestronglyMeasurable (fun x hx => ?_) measurableSet_Ioi
    exact (Complex.continuousAt_ofReal_cpow_const _ _ (Or.inr (ha.trans hx).ne')).continuousWithinAt
  obtain ⟨hg_L2, hg_val⟩ := mellin_kernel_l2_tail_integral ha hz
  have h_two : ENNReal.ofReal (2 : ℝ) = 2 := by simp
  have hD_memLp : MemLp D (ENNReal.ofReal 2) μ := by
    rw [h_two]
    exact (memLp_two_iff_integrable_sq_norm hD_meas).mpr hD_L2
  have hg_memLp : MemLp g (ENNReal.ofReal 2) μ := by
    rw [h_two]
    exact (memLp_two_iff_integrable_sq_norm hg_meas).mpr hg_L2
  have hpq : Real.HolderConjugate 2 2 := by
    rw [Real.holderConjugate_iff]
    norm_num
  have hnorm_le :
      ‖∫ x in Set.Ioi a, D x * g x‖ ≤ ∫ x in Set.Ioi a, ‖D x‖ * ‖g x‖ := by
    calc
      ‖∫ x in Set.Ioi a, D x * g x‖ ≤ ∫ x in Set.Ioi a, ‖D x * g x‖ :=
        MeasureTheory.norm_integral_le_integral_norm _
      _ = ∫ x in Set.Ioi a, ‖D x‖ * ‖g x‖ := by
        simp_rw [norm_mul]
  have hcs := MeasureTheory.integral_mul_norm_le_Lp_mul_Lq hpq hD_memLp hg_memLp
  have hsqrt_g :
      (∫ x in Set.Ioi a, ‖g x‖ ^ (2 : ℝ)) ^ (1 / 2 : ℝ) = a ^ (-z.im) / Real.sqrt (2 * z.im) := by
    simp_rw [Real.rpow_two]
    rw [← Real.sqrt_eq_rpow, hg_val, Real.sqrt_div (Real.rpow_nonneg ha.le _)]
    have hsq : a ^ (-2 * z.im) = (a ^ (-z.im)) ^ 2 := by
      rw [← Real.rpow_two, ← Real.rpow_mul ha.le]
      congr 1
      ring
    rw [hsq, Real.sqrt_sq (Real.rpow_nonneg ha.le _)]
  have hsqrt_D :
      (∫ x in Set.Ioi a, ‖D x‖ ^ (2 : ℝ)) ^ (1 / 2 : ℝ) =
        Real.sqrt (∫ x in Set.Ioi a, ‖D x‖ ^ 2) := by
    simp_rw [Real.rpow_two]
    rw [← Real.sqrt_eq_rpow]
  calc
    ‖∫ x in Set.Ioi a, D x * g x‖ ≤ ∫ x in Set.Ioi a, ‖D x‖ * ‖g x‖ := hnorm_le
    _ ≤ (∫ x in Set.Ioi a, ‖D x‖ ^ (2 : ℝ)) ^ (1 / 2 : ℝ) *
          (∫ x in Set.Ioi a, ‖g x‖ ^ (2 : ℝ)) ^ (1 / 2 : ℝ) := hcs
    _ = Real.sqrt (∫ x in Set.Ioi a, ‖D x‖ ^ 2) * (a ^ (-z.im) / Real.sqrt (2 * z.im)) := by
      rw [hsqrt_D, hsqrt_g]

/--
Uniform-in-strip version of `mellin_strip_tail_cauchy_schwarz_bound` for `1 ≤ a` and `0 < y₀ ≤ z.im`.
-/
theorem mellin_strip_tail_uniform_y0_bound
    (D : ℝ → ℂ) {a y₀ : ℝ} (ha1 : 1 ≤ a) (hy₀ : 0 < y₀) {z : ℂ} (hz : y₀ ≤ z.im)
    (hD_meas : AEStronglyMeasurable D (volume.restrict (Set.Ioi a)))
    (hD_L2 : IntegrableOn (fun x : ℝ => ‖D x‖ ^ 2) (Set.Ioi a)) :
    ‖∫ x in Set.Ioi a, D x * (x : ℂ) ^ (-(1 / 2 : ℂ) + Complex.I * z)‖ ≤
      Real.sqrt (∫ x in Set.Ioi a, ‖D x‖ ^ 2) * (a ^ (-y₀) / Real.sqrt (2 * y₀)) := by
  have ha_pos : 0 < a := zero_lt_one.trans_le ha1
  have hz_pos : 0 < z.im := hy₀.trans_le hz
  have hbase := mellin_strip_tail_cauchy_schwarz_bound D ha_pos hz_pos hD_meas hD_L2
  have ha_pow : a ^ (-z.im) ≤ a ^ (-y₀) :=
    Real.rpow_le_rpow_of_exponent_le ha1 (by linarith)
  have hden_le : Real.sqrt (2 * y₀) ≤ Real.sqrt (2 * z.im) :=
    Real.sqrt_le_sqrt (by linarith)
  have hden_pos : 0 < Real.sqrt (2 * y₀) := Real.sqrt_pos.mpr (by positivity)
  have hfrac : a ^ (-z.im) / Real.sqrt (2 * z.im) ≤ a ^ (-y₀) / Real.sqrt (2 * y₀) :=
    div_le_div₀ (Real.rpow_nonneg ha_pos.le _) ha_pow hden_pos hden_le
  exact hbase.trans (mul_le_mul_of_nonneg_left hfrac (Real.sqrt_nonneg _))

end MellinStripCauchySchwarz

/-! ### Part 3: Universal Logarithmic Coupling Schedule `ω(a) = c * (Real.log a) ^ (-α)` -/

section UniversalLogSchedule

/--
**Universal Logarithmic Schedule Theorem:**
For EVERY `c > 0`, `α > 0`, and `y₀ > 0`, setting `ω(a) := c * (Real.log a) ^ (-α)` yields both
`ω(a) → 0⁺` (`Tendsto ω atTop (𝓝[>] 0)`) and `ω(a) ^ (-1/2) * a ^ (-y₀) → 0` as `a → +∞`.
-/
theorem universal_log_schedule_tail_tendsto_zero
    {c α y₀ : ℝ} (hc : 0 < c) (hα : 0 < α) (hy₀ : 0 < y₀) :
    let ω : ℝ → ℝ := fun a => c * (Real.log a) ^ (-α)
    Tendsto ω atTop (𝓝[>] 0) ∧
      Tendsto (fun a : ℝ => ω a ^ (-(1 / 2 : ℝ)) * a ^ (-y₀)) atTop (𝓝 0) := by
  intro ω
  have h_rpow_zero : Tendsto (fun a : ℝ => (Real.log a) ^ (-α)) atTop (𝓝 0) :=
    (tendsto_rpow_neg_atTop hα).comp Real.tendsto_log_atTop
  have hω_nhds : Tendsto ω atTop (𝓝 0) := by
    have hmul := (tendsto_const_nhds (x := c)).mul h_rpow_zero
    simpa [ω, mul_zero] using hmul
  have hω_pos : ∀ᶠ a : ℝ in atTop, ω a ∈ Set.Ioi (0 : ℝ) := by
    filter_upwards [eventually_gt_atTop (1 : ℝ)] with a ha1
    have hlog : 0 < Real.log a := Real.log_pos ha1
    exact mul_pos hc (Real.rpow_pos_of_pos hlog (-α))
  have hω_within : Tendsto ω atTop (𝓝[>] 0) :=
    tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within ω hω_nhds hω_pos
  have hlog_o : Tendsto (fun a : ℝ => Real.log a ^ (α / 2) / a ^ y₀) atTop (𝓝 0) :=
    (isLittleO_log_rpow_rpow_atTop (α / 2) hy₀).tendsto_div_nhds_zero
  have hscaled :
      Tendsto (fun a : ℝ => c ^ (-(1 / 2 : ℝ)) * (Real.log a ^ (α / 2) / a ^ y₀))
        atTop (𝓝 0) := by
    simpa [mul_zero] using (tendsto_const_nhds (x := c ^ (-(1 / 2 : ℝ)))).mul hlog_o
  have htail :
      Tendsto (fun a : ℝ => ω a ^ (-(1 / 2 : ℝ)) * a ^ (-y₀)) atTop (𝓝 0) := by
    refine hscaled.congr' ?_
    filter_upwards [eventually_gt_atTop (1 : ℝ)] with a ha1
    have ha_pos : 0 < a := zero_lt_one.trans ha1
    have hlog_pos : 0 < Real.log a := Real.log_pos ha1
    have hrpow_nn : 0 ≤ (Real.log a) ^ (-α) := (Real.rpow_pos_of_pos hlog_pos (-α)).le
    have hexp_prod :
        ((Real.log a) ^ (-α)) ^ (-(1 / 2 : ℝ)) = Real.log a ^ (α / 2) := by
      rw [← Real.rpow_mul hlog_pos.le]
      congr 1
      ring
    dsimp [ω]
    rw [Real.mul_rpow hc.le hrpow_nn, hexp_prod, Real.rpow_neg ha_pos.le]
    ring
  exact ⟨hω_within, htail⟩

/--
Whenever the `L²(a, ∞)` defect energy obeys the `1 / ω` Plancherel bound `tail_L2_sq(ω, a) ≤ M / ω`,
every logarithmic coupling schedule `ω(a) = c * (Real.log a) ^ (-α)` drives `√(tail_L2_sq(ω(a), a)) * a ^ (-y₀) → 0`.
-/
theorem coupled_schedule_mellin_tail_tendsto_zero
    (tail_L2_sq : ℝ → ℝ → ℝ) {c α y₀ M : ℝ} (hc : 0 < c) (hα : 0 < α) (hy₀ : 0 < y₀) (hM : 0 ≤ M)
    (hBound : ∀ᶠ a : ℝ in atTop,
      let ω := c * (Real.log a) ^ (-α)
      0 ≤ tail_L2_sq ω a ∧ tail_L2_sq ω a ≤ M / ω) :
    let ω : ℝ → ℝ := fun a => c * (Real.log a) ^ (-α)
    Tendsto (fun a : ℝ => Real.sqrt (tail_L2_sq (ω a) a) * a ^ (-y₀)) atTop (𝓝 0) := by
  intro ω
  have ⟨_hω_gt, h_env⟩ := universal_log_schedule_tail_tendsto_zero hc hα hy₀
  have h_upper :
      Tendsto (fun a : ℝ => Real.sqrt M * (ω a ^ (-(1 / 2 : ℝ)) * a ^ (-y₀))) atTop (𝓝 0) := by
    simpa [mul_zero] using (tendsto_const_nhds (x := Real.sqrt M)).mul h_env
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds h_upper ?_ ?_
  · filter_upwards [eventually_gt_atTop (0 : ℝ)] with a ha
    exact mul_nonneg (Real.sqrt_nonneg _) (Real.rpow_nonneg ha.le _)
  · filter_upwards [eventually_gt_atTop (1 : ℝ), hBound] with a ha1 ⟨_, hle⟩
    have ha_pos : 0 < a := zero_lt_one.trans ha1
    have hω_pos : 0 < ω a := mul_pos hc (Real.rpow_pos_of_pos (Real.log_pos ha1) (-α))
    have hsqrt_le : Real.sqrt (tail_L2_sq (ω a) a) ≤ Real.sqrt M * ω a ^ (-(1 / 2 : ℝ)) := by
      have hs := Real.sqrt_le_sqrt hle
      rw [Real.sqrt_div hM, div_eq_mul_inv, Real.sqrt_eq_rpow (ω a),
        ← Real.rpow_neg hω_pos.le] at hs
      exact hs
    have ha_nn : 0 ≤ a ^ (-y₀) := Real.rpow_nonneg ha_pos.le _
    calc
      Real.sqrt (tail_L2_sq (ω a) a) * a ^ (-y₀)
          ≤ (Real.sqrt M * ω a ^ (-(1 / 2 : ℝ))) * a ^ (-y₀) :=
        mul_le_mul_of_nonneg_right hsqrt_le ha_nn
      _ = Real.sqrt M * (ω a ^ (-(1 / 2 : ℝ)) * a ^ (-y₀)) := mul_assoc _ _ _

end UniversalLogSchedule

/-! ### Part 4: Off-Axis Quadratic Cayley Convergence (`O(ω²)`) -/

section CayleyQuadraticConvergence

/--
Elementary `O(ω²)` bounds for symmetric difference quotients and midpoint averages of any
complex function `ξ : ℂ → ℂ` analytic at `s₀`:
- `‖(ξ(s₀ + ω) - ξ(s₀ - ω)) / (2ω) - deriv ξ s₀‖ ≤ (M₃ / 6) * ω²`
- `‖(ξ(s₀ + ω) + ξ(s₀ - ω)) / 2 - ξ s₀‖ ≤ (M₂ / 2) * ω²`
on `0 < ω ≤ δ`.
-/
theorem symmetric_odd_even_taylor_bounds
    {ξ : ℂ → ℂ} {s₀ : ℂ} (hAn : AnalyticAt ℂ ξ s₀) :
    ∃ δ M₂ M₃ : ℝ, 0 < δ ∧ 0 ≤ M₂ ∧ 0 ≤ M₃ ∧
      ∀ ω : ℝ, 0 < ω → ω ≤ δ →
        ‖(ξ (s₀ + (ω : ℂ)) - ξ (s₀ - (ω : ℂ))) / ((2 : ℂ) * (ω : ℂ)) - deriv ξ s₀‖ ≤
            (M₃ / 6) * ω ^ 2 ∧
          ‖(ξ (s₀ + (ω : ℂ)) + ξ (s₀ - (ω : ℂ))) / 2 - ξ s₀‖ ≤ (M₂ / 2) * ω ^ 2 := by
  obtain ⟨r, hr, hball⟩ := hAn.exists_ball_analyticOnNhd
  set δ : ℝ := r / 2
  have hδ : 0 < δ := half_pos hr
  let ξ₁ : ℂ → ℂ := deriv ξ
  let ξ₂ : ℂ → ℂ := deriv ξ₁
  let ξ₃ : ℂ → ℂ := deriv ξ₂
  have hAn1 : AnalyticOnNhd ℂ ξ₁ (Metric.ball s₀ r) := hball.deriv
  have hAn2 : AnalyticOnNhd ℂ ξ₂ (Metric.ball s₀ r) := hAn1.deriv
  have hAn3 : AnalyticOnNhd ℂ ξ₃ (Metric.ball s₀ r) := hAn2.deriv
  have hmem_ball : ∀ t ∈ Set.Icc (-δ) δ, s₀ + (t : ℂ) ∈ Metric.ball s₀ r := by
    intro t ht
    rw [Metric.mem_ball, dist_eq_norm, add_sub_cancel_left, Complex.norm_real, Real.norm_eq_abs]
    have habs : |t| ≤ δ := abs_le.mpr ⟨ht.1, ht.2⟩
    dsimp only [δ] at habs
    linarith
  let F : ℝ → ℂ := fun t => ξ (s₀ + (t : ℂ))
  let F' : ℝ → ℂ := fun t => ξ₁ (s₀ + (t : ℂ))
  let F'' : ℝ → ℂ := fun t => ξ₂ (s₀ + (t : ℂ))
  let F''' : ℝ → ℂ := fun t => ξ₃ (s₀ + (t : ℂ))
  have hF_deriv : ∀ t ∈ Set.Icc (-δ) δ, HasDerivAt F (F' t) t := by
    intro t ht
    have hdiff : HasDerivAt ξ (ξ₁ (s₀ + (t : ℂ))) (s₀ + (t : ℂ)) :=
      (hball _ (hmem_ball t ht)).differentiableAt.hasDerivAt
    have hlin : HasDerivAt (fun w : ℂ => s₀ + w) 1 (t : ℂ) :=
      (hasDerivAt_id (t : ℂ)).const_add s₀
    have hcomp : HasDerivAt (fun w : ℂ => ξ (s₀ + w)) (ξ₁ (s₀ + (t : ℂ)) * 1) (t : ℂ) :=
      hdiff.comp (t : ℂ) hlin
    simpa only [mul_one] using hcomp.comp_ofReal
  have hF'_deriv : ∀ t ∈ Set.Icc (-δ) δ, HasDerivAt F' (F'' t) t := by
    intro t ht
    have hdiff : HasDerivAt ξ₁ (ξ₂ (s₀ + (t : ℂ))) (s₀ + (t : ℂ)) :=
      (hAn1 _ (hmem_ball t ht)).differentiableAt.hasDerivAt
    have hlin : HasDerivAt (fun w : ℂ => s₀ + w) 1 (t : ℂ) :=
      (hasDerivAt_id (t : ℂ)).const_add s₀
    have hcomp : HasDerivAt (fun w : ℂ => ξ₁ (s₀ + w)) (ξ₂ (s₀ + (t : ℂ)) * 1) (t : ℂ) :=
      hdiff.comp (t : ℂ) hlin
    simpa only [mul_one] using hcomp.comp_ofReal
  have hF''_deriv : ∀ t ∈ Set.Icc (-δ) δ, HasDerivAt F'' (F''' t) t := by
    intro t ht
    have hdiff : HasDerivAt ξ₂ (ξ₃ (s₀ + (t : ℂ))) (s₀ + (t : ℂ)) :=
      (hAn2 _ (hmem_ball t ht)).differentiableAt.hasDerivAt
    have hlin : HasDerivAt (fun w : ℂ => s₀ + w) 1 (t : ℂ) :=
      (hasDerivAt_id (t : ℂ)).const_add s₀
    have hcomp : HasDerivAt (fun w : ℂ => ξ₂ (s₀ + w)) (ξ₃ (s₀ + (t : ℂ)) * 1) (t : ℂ) :=
      hdiff.comp (t : ℂ) hlin
    simpa only [mul_one] using hcomp.comp_ofReal
  have hCont_F' : ContinuousOn F' (Set.Icc (-δ) δ) :=
    hAn1.continuousOn.comp (continuous_const.add Complex.continuous_ofReal).continuousOn hmem_ball
  have hCont_F'' : ContinuousOn F'' (Set.Icc (-δ) δ) :=
    hAn2.continuousOn.comp (continuous_const.add Complex.continuous_ofReal).continuousOn hmem_ball
  have hCont_F''' : ContinuousOn F''' (Set.Icc (-δ) δ) :=
    hAn3.continuousOn.comp (continuous_const.add Complex.continuous_ofReal).continuousOn hmem_ball
  obtain ⟨M₂, hM₂⟩ := isCompact_Icc.exists_bound_of_continuousOn hCont_F''
  obtain ⟨M₃, hM₃⟩ := isCompact_Icc.exists_bound_of_continuousOn hCont_F'''
  have hM₂_nn : 0 ≤ M₂ := le_trans (norm_nonneg _) (hM₂ 0 ⟨by linarith, by linarith⟩)
  have hM₃_nn : 0 ≤ M₃ := le_trans (norm_nonneg _) (hM₃ 0 ⟨by linarith, by linarith⟩)
  refine ⟨δ, M₂, M₃, hδ, hM₂_nn, hM₃_nn, fun ω hω_pos hω_le => ?_⟩
  have hF'_symm : ∀ t ∈ Set.Icc 0 δ, ‖F' t - F' (-t)‖ ≤ 2 * M₂ * t := by
    intro t ht
    have hsub : Set.Icc (-t) t ⊆ Set.Icc (-δ) δ :=
      Set.Icc_subset_Icc (by linarith [ht.2]) ht.2
    have hmv : ‖F' t - F' (-t)‖ ≤ M₂ * ‖t - (-t)‖ :=
      Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
        (fun x hx => (hF'_deriv x (hsub hx)).hasDerivWithinAt)
        (fun x hx => hM₂ x (hsub hx))
        (convex_Icc (-t) t)
        (⟨le_rfl, by linarith [ht.1]⟩ : -t ∈ Set.Icc (-t) t)
        (⟨by linarith [ht.1], le_rfl⟩ : t ∈ Set.Icc (-t) t)
    have hdist : ‖t - (-t)‖ = 2 * t := by
      rw [Real.norm_eq_abs, abs_of_nonneg (by linarith [ht.1])]
      ring
    rw [hdist] at hmv
    exact hmv.trans_eq (by ring)
  have hF''_symm : ∀ t ∈ Set.Icc 0 δ, ‖F'' t - F'' (-t)‖ ≤ 2 * M₃ * t := by
    intro t ht
    have hsub : Set.Icc (-t) t ⊆ Set.Icc (-δ) δ :=
      Set.Icc_subset_Icc (by linarith [ht.2]) ht.2
    have hmv : ‖F'' t - F'' (-t)‖ ≤ M₃ * ‖t - (-t)‖ :=
      Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
        (fun x hx => (hF''_deriv x (hsub hx)).hasDerivWithinAt)
        (fun x hx => hM₃ x (hsub hx))
        (convex_Icc (-t) t)
        (⟨le_rfl, by linarith [ht.1]⟩ : -t ∈ Set.Icc (-t) t)
        (⟨by linarith [ht.1], le_rfl⟩ : t ∈ Set.Icc (-t) t)
    have hdist : ‖t - (-t)‖ = 2 * t := by
      rw [Real.norm_eq_abs, abs_of_nonneg (by linarith [ht.1])]
      ring
    rw [hdist] at hmv
    exact hmv.trans_eq (by ring)
  have hF'_neg_deriv : ∀ t ∈ Set.Icc (-δ) δ, HasDerivAt (fun y : ℝ => F (-y)) (-F' (-t)) t := by
    intro t ht
    have hneg_mem : -t ∈ Set.Icc (-δ) δ := ⟨by linarith [ht.2], by linarith [ht.1]⟩
    have hd := (hF_deriv (-t) hneg_mem).scomp t (hasDerivAt_id t).neg
    simpa only [Function.comp_def, Pi.neg_apply, id_eq, neg_one_smul] using hd
  have hF''_neg_deriv : ∀ t ∈ Set.Icc (-δ) δ, HasDerivAt (fun y : ℝ => F' (-y)) (-F'' (-t)) t := by
    intro t ht
    have hneg_mem : -t ∈ Set.Icc (-δ) δ := ⟨by linarith [ht.2], by linarith [ht.1]⟩
    have hd := (hF'_deriv (-t) hneg_mem).scomp t (hasDerivAt_id t).neg
    simpa only [Function.comp_def, Pi.neg_apply, id_eq, neg_one_smul] using hd
  -- Even part bound: ‖(F ω + F (-ω)) / 2 - F 0‖ ≤ (M₂ / 2) * ω ^ 2
  let h_even : ℝ → ℂ := fun t => F t + F (-t) - 2 * F 0
  have h_even_deriv : ∀ t ∈ Set.Icc 0 ω, HasDerivAt h_even (F' t - F' (-t)) t := by
    intro t ht
    have ht_mem : t ∈ Set.Icc (-δ) δ := ⟨by linarith [ht.1, hδ], ht.2.trans hω_le⟩
    have hd := ((hF_deriv t ht_mem).add (hF'_neg_deriv t ht_mem)).sub_const (2 * F 0)
    simpa only [h_even, Pi.add_apply, sub_eq_add_neg] using hd
  have h_even_cont : ContinuousOn (fun t => F' t - F' (-t)) (Set.Icc 0 ω) :=
    (hCont_F'.mono (Set.Icc_subset_Icc (by linarith) hω_le)).sub
      ((hCont_F'.comp continuous_neg.continuousOn
        fun t ht => ⟨by linarith [ht.2, hω_le], by linarith [ht.1, hδ]⟩))
  have h_even_int :
      h_even ω = ∫ t in (0 : ℝ)..ω, (F' t - F' (-t)) := by
    have hi := intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun t ht => h_even_deriv t (by rwa [Set.uIcc_of_le hω_pos.le] at ht))
      (h_even_cont.intervalIntegrable_of_Icc hω_pos.le)
    have h0 : h_even 0 = 0 := by
      dsimp [h_even]
      simp only [neg_zero]
      ring
    rw [hi, h0, sub_zero]
  have h_even_norm : ‖h_even ω‖ ≤ M₂ * ω ^ 2 := by
    rw [h_even_int]
    have hmono :
        ∫ t in (0 : ℝ)..ω, ‖F' t - F' (-t)‖ ≤ ∫ t in (0 : ℝ)..ω, 2 * M₂ * t := by
      refine intervalIntegral.integral_mono_on hω_pos.le
        (h_even_cont.norm.intervalIntegrable_of_Icc hω_pos.le)
        ((continuous_const.mul continuous_id).intervalIntegrable 0 ω) fun t ht => ?_
      exact hF'_symm t ⟨ht.1, ht.2.trans hω_le⟩
    have hint_id : ∫ t in (0 : ℝ)..ω, 2 * M₂ * t = M₂ * ω ^ 2 := by
      rw [intervalIntegral.integral_const_mul, integral_id]
      ring
    exact (intervalIntegral.norm_integral_le_integral_norm hω_pos.le).trans (hmono.trans_eq hint_id)
  have heven_fin : ‖(ξ (s₀ + (ω : ℂ)) + ξ (s₀ - (ω : ℂ))) / 2 - ξ s₀‖ ≤ (M₂ / 2) * ω ^ 2 := by
    have h_eq : (ξ (s₀ + (ω : ℂ)) + ξ (s₀ - (ω : ℂ))) / 2 - ξ s₀ = h_even ω / 2 := by
      dsimp [h_even, F]
      simp only [Complex.ofReal_neg, sub_eq_add_neg]
      ring
    rw [h_eq, norm_div]
    have h2 : ‖(2 : ℂ)‖ = 2 := by norm_num
    rw [h2]
    have hdiv := div_le_div_of_nonneg_right h_even_norm (by norm_num : (0 : ℝ) ≤ 2)
    linarith [hdiv]
  -- Odd part bound: ‖(F ω - F (-ω)) / (2 ω) - F' 0‖ ≤ (M₃ / 6) * ω ^ 2
  let g₁ : ℝ → ℂ := fun t => F' t + F' (-t) - 2 * F' 0
  have hg₁_deriv : ∀ t ∈ Set.Icc 0 δ, HasDerivAt g₁ (F'' t - F'' (-t)) t := by
    intro t ht
    have ht_mem : t ∈ Set.Icc (-δ) δ := ⟨by linarith [ht.1, hδ], ht.2⟩
    have hd := ((hF'_deriv t ht_mem).add (hF''_neg_deriv t ht_mem)).sub_const (2 * F' 0)
    simpa only [g₁, Pi.add_apply, sub_eq_add_neg] using hd
  have hg₁_cont_δ : ContinuousOn (fun t => F'' t - F'' (-t)) (Set.Icc 0 δ) :=
    (hCont_F''.mono (Set.Icc_subset_Icc (by linarith) le_rfl)).sub
      (hCont_F''.comp continuous_neg.continuousOn
        fun t ht => ⟨by linarith [ht.2], by linarith [ht.1, hδ]⟩)
  have hg₁_norm : ∀ t ∈ Set.Icc 0 ω, ‖g₁ t‖ ≤ M₃ * t ^ 2 := by
    intro t ht
    have htδ : t ∈ Set.Icc 0 δ := ⟨ht.1, ht.2.trans hω_le⟩
    have hi := intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun u hu => hg₁_deriv u ⟨by rw [Set.uIcc_of_le ht.1] at hu; exact hu.1,
        by rw [Set.uIcc_of_le ht.1] at hu; exact hu.2.trans htδ.2⟩)
      ((hg₁_cont_δ.mono (Set.Icc_subset_Icc le_rfl htδ.2)).intervalIntegrable_of_Icc ht.1)
    have h0 : g₁ 0 = 0 := by
      dsimp [g₁]
      simp only [neg_zero]
      ring
    rw [h0, sub_zero] at hi
    rw [← hi]
    have hmono :
        ∫ u in (0 : ℝ)..t, ‖F'' u - F'' (-u)‖ ≤ ∫ u in (0 : ℝ)..t, 2 * M₃ * u := by
      refine intervalIntegral.integral_mono_on ht.1
        ((hg₁_cont_δ.mono (Set.Icc_subset_Icc le_rfl htδ.2)).norm.intervalIntegrable_of_Icc ht.1)
        ((continuous_const.mul continuous_id).intervalIntegrable 0 t) fun u hu => ?_
      exact hF''_symm u ⟨hu.1, hu.2.trans htδ.2⟩
    have hint_id : ∫ u in (0 : ℝ)..t, 2 * M₃ * u = M₃ * t ^ 2 := by
      rw [intervalIntegral.integral_const_mul, integral_id]
      ring
    exact (intervalIntegral.norm_integral_le_integral_norm ht.1).trans (hmono.trans_eq hint_id)
  let g_odd : ℝ → ℂ := fun t => F t - F (-t) - 2 * (t : ℂ) * F' 0
  have hg_odd_deriv : ∀ t ∈ Set.Icc 0 ω, HasDerivAt g_odd (g₁ t) t := by
    intro t ht
    have ht_mem : t ∈ Set.Icc (-δ) δ := ⟨by linarith [ht.1, hδ], ht.2.trans hω_le⟩
    have hlin : HasDerivAt (fun y : ℝ => 2 * (y : ℂ) * F' 0) (2 * F' 0) t := by
      have h1 : HasDerivAt (fun w : ℂ => 2 * w * F' 0) (2 * 1 * F' 0) (t : ℂ) :=
        (((hasDerivAt_id (t : ℂ)).const_mul 2).mul_const (F' 0))
      simpa only [mul_one] using h1.comp_ofReal
    have hd := ((hF_deriv t ht_mem).sub (hF'_neg_deriv t ht_mem)).sub hlin
    convert hd using 1
    dsimp [g₁]
    ring
  have hg₁_cont : ContinuousOn g₁ (Set.Icc 0 ω) :=
    ((hCont_F'.mono (Set.Icc_subset_Icc (by linarith) hω_le)).add
      (hCont_F'.comp continuous_neg.continuousOn
        fun t ht => ⟨by linarith [ht.2, hω_le], by linarith [ht.1, hδ]⟩)).sub continuousOn_const
  have hg_odd_int : g_odd ω = ∫ t in (0 : ℝ)..ω, g₁ t := by
    have hi := intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun t ht => hg_odd_deriv t (by rwa [Set.uIcc_of_le hω_pos.le] at ht))
      (hg₁_cont.intervalIntegrable_of_Icc hω_pos.le)
    have h0 : g_odd 0 = 0 := by simp [g_odd]
    rw [hi, h0, sub_zero]
  have hg_odd_norm : ‖g_odd ω‖ ≤ (M₃ / 3) * ω ^ 3 := by
    rw [hg_odd_int]
    have hmono :
        ∫ t in (0 : ℝ)..ω, ‖g₁ t‖ ≤ ∫ t in (0 : ℝ)..ω, M₃ * t ^ 2 := by
      refine intervalIntegral.integral_mono_on hω_pos.le
        (hg₁_cont.norm.intervalIntegrable_of_Icc hω_pos.le)
        ((continuous_const.mul (continuous_id.pow 2)).intervalIntegrable 0 ω) hg₁_norm
    have hint_sq : ∫ t in (0 : ℝ)..ω, M₃ * t ^ 2 = (M₃ / 3) * ω ^ 3 := by
      rw [intervalIntegral.integral_const_mul, integral_pow]
      norm_num
      ring
    exact (intervalIntegral.norm_integral_le_integral_norm hω_pos.le).trans (hmono.trans_eq hint_sq)
  have hodd_fin :
      ‖(ξ (s₀ + (ω : ℂ)) - ξ (s₀ - (ω : ℂ))) / ((2 : ℂ) * (ω : ℂ)) - deriv ξ s₀‖ ≤
        (M₃ / 6) * ω ^ 2 := by
    have hωc : (ω : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hω_pos.ne'
    have h_eq :
        (ξ (s₀ + (ω : ℂ)) - ξ (s₀ - (ω : ℂ))) / ((2 : ℂ) * (ω : ℂ)) - deriv ξ s₀ =
          g_odd ω / ((2 : ℂ) * (ω : ℂ)) := by
      dsimp [g_odd, F, F', ξ₁]
      simp only [Complex.ofReal_neg, sub_eq_add_neg]
      field_simp [hωc]
      ring
    rw [h_eq, norm_div, norm_mul, Complex.norm_real, Real.norm_of_nonneg hω_pos.le]
    have h2 : ‖(2 : ℂ)‖ = 2 := by norm_num
    rw [h2]
    have hdiv : ‖g_odd ω‖ / (2 * ω) ≤ ((M₃ / 3) * ω ^ 3) / (2 * ω) :=
      div_le_div_of_nonneg_right hg_odd_norm (by positivity)
    have hsimp : ((M₃ / 3) * ω ^ 3) / (2 * ω) = (M₃ / 6) * ω ^ 2 := by
      field_simp [hω_pos.ne']
      ring
    exact hdiv.trans_eq hsimp
  exact ⟨hodd_fin, heven_fin⟩

/--
**Off-Axis Quadratic Cayley Convergence (`O(ω²)`):**
For any `ξ` analytic at `s = 1/2 - i z` with `ξ s ≠ 0` (i.e. `z` away from poles of `ξ'/ξ`),
setting `Θ_ω(ω) := ξ(s - ω) / ξ(s + ω)`, there exists `C > 0` such that eventually as `ω → 0⁺`,
`‖(1 / ω) * (1 - Θ_ω(ω)) / (1 + Θ_ω(ω)) - deriv ξ s / ξ s‖ ≤ C * ω²`.
-/
theorem cayley_off_axis_quadratic_convergence
    {ξ : ℂ → ℂ} {s : ℂ} (hAn : AnalyticAt ℂ ξ s) (hξ_ne : ξ s ≠ 0) :
    let Θ_ω : ℝ → ℂ := fun ω => ξ (s - (ω : ℂ)) / ξ (s + (ω : ℂ))
    ∃ C : ℝ, 0 < C ∧
      ∀ᶠ ω : ℝ in 𝓝[>] 0,
        ‖(1 / (ω : ℂ)) * ((1 - Θ_ω ω) / (1 + Θ_ω ω)) - deriv ξ s / ξ s‖ ≤ C * ω ^ 2 := by
  intro Θ_ω
  obtain ⟨δ, M₂, M₃, hδ, hM₂_nn, hM₃_nn, hTay⟩ := symmetric_odd_even_taylor_bounds hAn
  have hs_norm_pos : 0 < ‖ξ s‖ := norm_pos_iff.mpr hξ_ne
  set C : ℝ := ((M₃ / 6) * ‖ξ s‖ + ‖deriv ξ s‖ * (M₂ / 2)) / (‖ξ s‖ ^ 2 / 2) + 1
  have hC_pos : 0 < C := by
    dsimp [C]
    positivity
  refine ⟨C, hC_pos, ?_⟩
  have hcont_p : Tendsto (fun ω : ℝ => ξ (s + (ω : ℂ))) (𝓝[>] 0) (𝓝 (ξ s)) := by
    have harg : Tendsto (fun ω : ℝ => s + (ω : ℂ)) (𝓝[>] (0 : ℝ)) (𝓝 s) := by
      have hc : Continuous (fun ω : ℝ => s + (ω : ℂ)) :=
        continuous_const.add Complex.continuous_ofReal
      simpa using (hc.continuousAt (x := (0 : ℝ))).tendsto.mono_left nhdsWithin_le_nhds
    exact (hAn.continuousAt.tendsto.comp harg).congr (fun _ => rfl)
  have hcont_m : Tendsto (fun ω : ℝ => ξ (s - (ω : ℂ))) (𝓝[>] 0) (𝓝 (ξ s)) := by
    have harg : Tendsto (fun ω : ℝ => s - (ω : ℂ)) (𝓝[>] (0 : ℝ)) (𝓝 s) := by
      have hc : Continuous (fun ω : ℝ => s - (ω : ℂ)) :=
        continuous_const.sub Complex.continuous_ofReal
      simpa using (hc.continuousAt (x := (0 : ℝ))).tendsto.mono_left nhdsWithin_le_nhds
    exact (hAn.continuousAt.tendsto.comp harg).congr (fun _ => rfl)
  have hp_near : ∀ᶠ ω : ℝ in 𝓝[>] 0, ‖ξ (s + (ω : ℂ)) - ξ s‖ < ‖ξ s‖ / 2 :=
    (hcont_p.eventually (Metric.ball_mem_nhds (ξ s) (half_pos hs_norm_pos))).mono
      fun ω hω => by simpa [Metric.mem_ball, dist_eq_norm] using hω
  have hm_near : ∀ᶠ ω : ℝ in 𝓝[>] 0, ‖ξ (s - (ω : ℂ)) - ξ s‖ < ‖ξ s‖ / 2 :=
    (hcont_m.eventually (Metric.ball_mem_nhds (ξ s) (half_pos hs_norm_pos))).mono
      fun ω hω => by simpa [Metric.mem_ball, dist_eq_norm] using hω
  filter_upwards [Ioc_mem_nhdsGT hδ, hp_near, hm_near] with ω ⟨hω_pos, hω_le⟩ hp_b hm_b
  have hp_ne : ξ (s + (ω : ℂ)) ≠ 0 := by
    intro h0
    rw [h0, zero_sub, norm_neg] at hp_b
    linarith
  have hD_norm : ‖ξ s‖ / 2 ≤ ‖(ξ (s + (ω : ℂ)) + ξ (s - (ω : ℂ))) / 2‖ := by
    have hdiff :
        ‖(ξ (s + (ω : ℂ)) + ξ (s - (ω : ℂ))) / 2 - ξ s‖ < ‖ξ s‖ / 2 := by
      have heq :
          (ξ (s + (ω : ℂ)) + ξ (s - (ω : ℂ))) / 2 - ξ s =
            ((ξ (s + (ω : ℂ)) - ξ s) + (ξ (s - (ω : ℂ)) - ξ s)) / 2 := by ring
      rw [heq, norm_div]
      have h2 : ‖(2 : ℂ)‖ = 2 := by norm_num
      rw [h2]
      calc
        ‖(ξ (s + (ω : ℂ)) - ξ s) + (ξ (s - (ω : ℂ)) - ξ s)‖ / 2
            ≤ (‖ξ (s + (ω : ℂ)) - ξ s‖ + ‖ξ (s - (ω : ℂ)) - ξ s‖) / 2 := by
          gcongr
          exact norm_add_le _ _
        _ < (‖ξ s‖ / 2 + ‖ξ s‖ / 2) / 2 := by linarith
        _ = ‖ξ s‖ / 2 := by ring
    have hrev := norm_sub_norm_le (ξ s) ((ξ (s + (ω : ℂ)) + ξ (s - (ω : ℂ))) / 2)
    rw [norm_sub_rev] at hrev
    linarith
  have hD_ne : (ξ (s + (ω : ℂ)) + ξ (s - (ω : ℂ))) / 2 ≠ 0 :=
    norm_pos_iff.mp (by linarith)
  have hsum_ne : ξ (s + (ω : ℂ)) + ξ (s - (ω : ℂ)) ≠ 0 := by
    intro h0
    apply hD_ne
    rw [h0, zero_div]
  have hωc : (ω : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hω_pos.ne'
  set N := (ξ (s + (ω : ℂ)) - ξ (s - (ω : ℂ))) / ((2 : ℂ) * (ω : ℂ))
  set D := (ξ (s + (ω : ℂ)) + ξ (s - (ω : ℂ))) / 2
  have h_cay_eq :
      (1 / (ω : ℂ)) * ((1 - Θ_ω ω) / (1 + Θ_ω ω)) = N / D := by
    dsimp [Θ_ω, N, D]
    field_simp [hωc, hp_ne, hsum_ne]
  rw [h_cay_eq]
  have h_diff_eq :
      N / D - deriv ξ s / ξ s =
        ((N - deriv ξ s) * ξ s + deriv ξ s * (ξ s - D)) / (D * ξ s) := by
    field_simp [hD_ne, hξ_ne]
    ring
  rw [h_diff_eq, norm_div, norm_mul]
  obtain ⟨hN_bnd, hD_bnd⟩ := hTay ω hω_pos hω_le
  have hD_bnd' : ‖ξ s - D‖ ≤ (M₂ / 2) * ω ^ 2 := by
    rw [norm_sub_rev]
    exact hD_bnd
  have hnum_le :
      ‖(N - deriv ξ s) * ξ s + deriv ξ s * (ξ s - D)‖ ≤
        ((M₃ / 6) * ‖ξ s‖ + ‖deriv ξ s‖ * (M₂ / 2)) * ω ^ 2 := by
    calc
      ‖(N - deriv ξ s) * ξ s + deriv ξ s * (ξ s - D)‖
          ≤ ‖(N - deriv ξ s) * ξ s‖ + ‖deriv ξ s * (ξ s - D)‖ := norm_add_le _ _
      _ = ‖N - deriv ξ s‖ * ‖ξ s‖ + ‖deriv ξ s‖ * ‖ξ s - D‖ := by
        rw [norm_mul, norm_mul]
      _ ≤ ((M₃ / 6) * ω ^ 2) * ‖ξ s‖ + ‖deriv ξ s‖ * ((M₂ / 2) * ω ^ 2) := by
        gcongr
      _ = ((M₃ / 6) * ‖ξ s‖ + ‖deriv ξ s‖ * (M₂ / 2)) * ω ^ 2 := by ring
  have hden_lb : ‖ξ s‖ ^ 2 / 2 ≤ ‖D‖ * ‖ξ s‖ := by
    have hmul := mul_le_mul_of_nonneg_right hD_norm hs_norm_pos.le
    linarith
  have hden_pos : 0 < ‖ξ s‖ ^ 2 / 2 := by positivity
  calc
    ‖(N - deriv ξ s) * ξ s + deriv ξ s * (ξ s - D)‖ / (‖D‖ * ‖ξ s‖)
        ≤ (((M₃ / 6) * ‖ξ s‖ + ‖deriv ξ s‖ * (M₂ / 2)) * ω ^ 2) / (‖ξ s‖ ^ 2 / 2) :=
      div_le_div₀ (by positivity) hnum_le hden_pos hden_lb
    _ = (((M₃ / 6) * ‖ξ s‖ + ‖deriv ξ s‖ * (M₂ / 2)) / (‖ξ s‖ ^ 2 / 2)) * ω ^ 2 := by ring
    _ ≤ C * ω ^ 2 := by
      dsimp [C]
      gcongr
      linarith

end CayleyQuadraticConvergence

/-! ### Part 5: Post-GRH Coupled Strip Closure to Lagarias & Sum-Rule Closure -/

section PostGRHCoupledClosure

/--
Completed Riemann xi function constructed cleanly from Mathlib's entire `completedRiemannZeta₀`:
`completedRiemannXi s = (1 / 2) * s * (s - 1) * completedRiemannZeta₀ s + 1 / 2`,
agreeing with `(1 / 2) * s * (s - 1) * completedRiemannZeta s` away from `0` and `1`.
-/
noncomputable def completedRiemannXi (s : ℂ) : ℂ :=
  (1 / 2 : ℂ) * s * (s - 1) * completedRiemannZeta₀ s + 1 / 2

theorem completedRiemannXi_eq_completedRiemannZeta {s : ℂ} (hs0 : s ≠ 0) (hs1 : s ≠ 1) :
    completedRiemannXi s = (1 / 2 : ℂ) * s * (s - 1) * completedRiemannZeta s := by
  have hs1' : 1 - s ≠ 0 := sub_ne_zero.mpr hs1.symm
  unfold completedRiemannXi
  rw [completedRiemannZeta_eq s]
  field_simp [hs0, hs1']
  ring

theorem completedRiemannXi_entire : Differentiable ℂ completedRiemannXi := by
  unfold completedRiemannXi
  exact ((((differentiable_const (1 / 2 : ℂ)).mul differentiable_id).mul
    (differentiable_id.sub (differentiable_const 1))).mul differentiable_completedZeta₀).add
    (differentiable_const (1 / 2 : ℂ))

theorem completedRiemannXi_symm (s : ℂ) :
    completedRiemannXi (1 - s) = completedRiemannXi s := by
  unfold completedRiemannXi
  rw [completedRiemannZeta₀_one_sub s]
  ring

theorem completedRiemannXi_deriv_half :
    deriv completedRiemannXi (1 / 2 : ℂ) = 0 := by
  have hsymm : (fun s : ℂ => completedRiemannXi (1 - s)) = completedRiemannXi :=
    funext completedRiemannXi_symm
  have hdiff : HasDerivAt completedRiemannXi (deriv completedRiemannXi (1 / 2 : ℂ)) (1 / 2 : ℂ) :=
    (completedRiemannXi_entire (1 / 2 : ℂ)).hasDerivAt
  have hcomp :
      HasDerivAt (fun s : ℂ => completedRiemannXi (1 - s))
        (deriv completedRiemannXi (1 / 2 : ℂ) * (-1)) (1 / 2 : ℂ) := by
    have h1 : HasDerivAt (fun s : ℂ => (1 : ℂ) - s) (-1) (1 / 2 : ℂ) :=
      (hasDerivAt_id (1 / 2 : ℂ)).const_sub 1
    exact hdiff.comp_of_eq (1 / 2 : ℂ) h1 (by norm_num)
  rw [hsymm] at hcomp
  have heq : deriv completedRiemannXi (1 / 2 : ℂ) * (-1) = deriv completedRiemannXi (1 / 2 : ℂ) :=
    hcomp.unique hdiff
  have h2 : (2 : ℂ) * deriv completedRiemannXi (1 / 2 : ℂ) = 0 := by
    linear_combination -heq
  exact (mul_eq_zero.mp h2).resolve_left (by norm_num)

theorem completedRiemannXi_ne_zero_of_rh
    (hRH : HilbertPolya.Statements.RiemannZetaZerosOnLine) {s : ℂ} (hs : 1 / 2 < s.re) :
    completedRiemannXi s ≠ 0 := by
  by_cases hs1 : s = 1
  · rw [hs1]
    unfold completedRiemannXi
    norm_num
  · have hs0 : s ≠ 0 := by
      intro h0
      rw [h0, Complex.zero_re] at hs
      linarith
    rw [completedRiemannXi_eq_completedRiemannZeta hs0 hs1]
    have hcomp :=
      HilbertPolya.GlobalInfiniteHorizon.completedRiemannZeta_ne_zero_of_half_lt_re_of_rh
        hRH hs hs1
    refine mul_ne_zero (mul_ne_zero (mul_ne_zero ?_ hs0) (sub_ne_zero.mpr hs1)) hcomp
    norm_num

/--
**Post-GRH Coupled Upper-Strip Closure Theorem:**
Under `Statements.RiemannZetaZerosOnLine`, for any `z : ℂ` on the off-axis strip `y₀ ≤ z.im` (`y₀ > 0`),
along ANY logarithmic schedule `ω(a) = c * (Real.log a) ^ (-α)` (`c > 0`, `α > 0`), the finite-horizon
truncated Mellin–Cayley/Sato representative `C_{ω(a), a}(z)` converges to
`-i B_Lag(z) / A_Lag(z) = ξ'(1/2 - i z) / ξ(1/2 - i z)`.
-/
theorem post_grh_coupled_strip_tendsto_lagarias
    (hRH : HilbertPolya.Statements.RiemannZetaZerosOnLine)
    {c α y₀ : ℝ} (hc : 0 < c) (hα : 0 < α) (hy₀ : 0 < y₀)
    {z : ℂ} (hz : y₀ ≤ z.im)
    (D : ℝ → ℝ → ℂ) (Θ_trunc : ℝ → ℝ → ℂ) {M : ℝ} (hM : 0 ≤ M)
    (hTrunc : ∀ᶠ a : ℝ in atTop,
      let ω := c * (Real.log a) ^ (-α)
      let s := (1 / 2 : ℂ) - Complex.I * z
      completedRiemannXi (s - (ω : ℂ)) / completedRiemannXi (s + (ω : ℂ)) - Θ_trunc ω a =
        2 * (ω : ℂ) * (Complex.I * z) *
          ∫ x in Set.Ioi a, D ω x * (x : ℂ) ^ (-(1 / 2 : ℂ) + Complex.I * z))
    (hD : ∀ᶠ a : ℝ in atTop,
      let ω := c * (Real.log a) ^ (-α)
      AEStronglyMeasurable (D ω) (volume.restrict (Set.Ioi a)) ∧
        IntegrableOn (fun x : ℝ => ‖D ω x‖ ^ 2) (Set.Ioi a) ∧
        ∫ x in Set.Ioi a, ‖D ω x‖ ^ 2 ≤ M / ω) :
    let ω : ℝ → ℝ := fun a => c * (Real.log a) ^ (-α)
    let s : ℂ := (1 / 2 : ℂ) - Complex.I * z
    completedRiemannXi s ≠ 0 ∧
      Tendsto
        (fun a : ℝ => (1 / (ω a : ℂ)) * ((1 - Θ_trunc (ω a) a) / (1 + Θ_trunc (ω a) a)))
        atTop (𝓝 (deriv completedRiemannXi s / completedRiemannXi s)) := by
  intro ω s
  have hs_re : s.re = 1 / 2 + z.im := by
    simp [s]
  have hs_gt : 1 / 2 < s.re := by linarith
  have hs_ne : completedRiemannXi s ≠ 0 := completedRiemannXi_ne_zero_of_rh hRH hs_gt
  refine ⟨hs_ne, ?_⟩
  let Θ_ω : ℝ → ℂ := fun w => completedRiemannXi (s - (w : ℂ)) / completedRiemannXi (s + (w : ℂ))
  let C_inf : ℝ → ℂ := fun w => (1 / (w : ℂ)) * ((1 - Θ_ω w) / (1 + Θ_ω w))
  let C_tr : ℝ → ℂ := fun a => (1 / (ω a : ℂ)) * ((1 - Θ_trunc (ω a) a) / (1 + Θ_trunc (ω a) a))
  have ⟨hω_within, hω_env⟩ := universal_log_schedule_tail_tendsto_zero hc hα hy₀
  have hAn_s : AnalyticAt ℂ completedRiemannXi s := completedRiemannXi_entire.analyticAt s
  obtain ⟨C_o2, _hC_pos, hCay_ev⟩ := cayley_off_axis_quadratic_convergence hAn_s hs_ne
  -- Step 1: C_inf (ω a) → deriv ξ s / ξ s
  have hC_inf_lim : Tendsto (fun a : ℝ => C_inf (ω a)) atTop
      (𝓝 (deriv completedRiemannXi s / completedRiemannXi s)) := by
    have h_o2 : Tendsto (fun w : ℝ => C_inf w - deriv completedRiemannXi s / completedRiemannXi s)
        (𝓝[>] 0) (𝓝 0) := by
      have hC_sq : Tendsto (fun w : ℝ => C_o2 * w ^ 2) (𝓝[>] 0) (𝓝 0) := by
        have hc0 : Continuous (fun w : ℝ => C_o2 * w ^ 2) :=
          continuous_const.mul (continuous_id.pow 2)
        simpa using (hc0.continuousAt (x := (0 : ℝ))).tendsto.mono_left nhdsWithin_le_nhds
      rw [tendsto_zero_iff_norm_tendsto_zero]
      exact tendsto_of_tendsto_of_tendsto_of_le_of_le'
        (tendsto_const_nhds (x := (0 : ℝ))) hC_sq
        (Eventually.of_forall fun _ => norm_nonneg _) hCay_ev
    have hC_nhds : Tendsto C_inf (𝓝[>] 0) (𝓝 (deriv completedRiemannXi s / completedRiemannXi s)) := by
      have hsum := (h_o2.add (tendsto_const_nhds (x := deriv completedRiemannXi s / completedRiemannXi s))).congr
        (fun _ => rfl)
      simpa only [sub_add_cancel, zero_add] using hsum
    exact (hC_nhds.comp hω_within).congr (fun _ => rfl)
  -- Step 2: Θ_ω (ω a) → 1
  have hΘ_lim : Tendsto (fun a : ℝ => Θ_ω (ω a)) atTop (𝓝 1) := by
    have hω0 : Tendsto (fun a : ℝ => (ω a : ℂ)) atTop (𝓝 0) :=
      (Complex.continuous_ofReal.continuousAt.tendsto.comp
        (hω_within.mono_right nhdsWithin_le_nhds)).congr (fun _ => rfl)
    have harg_sub : Tendsto (fun a : ℝ => s - (ω a : ℂ)) atTop (𝓝 s) := by
      have h := ((tendsto_const_nhds (x := s)).sub hω0).congr (fun _ => rfl)
      simpa only [sub_zero] using h
    have harg_add : Tendsto (fun a : ℝ => s + (ω a : ℂ)) atTop (𝓝 s) := by
      have h := ((tendsto_const_nhds (x := s)).add hω0).congr (fun _ => rfl)
      simpa only [add_zero] using h
    have hnum : Tendsto (fun a : ℝ => completedRiemannXi (s - (ω a : ℂ))) atTop (𝓝 (completedRiemannXi s)) :=
      ((completedRiemannXi_entire.continuous.continuousAt (x := s)).tendsto.comp harg_sub).congr
        (fun _ => rfl)
    have hden : Tendsto (fun a : ℝ => completedRiemannXi (s + (ω a : ℂ))) atTop (𝓝 (completedRiemannXi s)) :=
      ((completedRiemannXi_entire.continuous.continuousAt (x := s)).tendsto.comp harg_add).congr
        (fun _ => rfl)
    have hq : Tendsto (fun a : ℝ => Θ_ω (ω a)) atTop
        (𝓝 (completedRiemannXi s / completedRiemannXi s)) :=
      (hnum.div hden hs_ne).congr (fun _ => rfl)
    simpa only [div_self hs_ne] using hq
  -- Step 3: (Θ_ω (ω a) - Θ_trunc (ω a) a) / ω a → 0
  have h_diff_over_w_zero :
      Tendsto (fun a : ℝ => (Θ_ω (ω a) - Θ_trunc (ω a) a) / (ω a : ℂ)) atTop (𝓝 0) := by
    rw [tendsto_zero_iff_norm_tendsto_zero]
    let K_cs : ℝ := 2 * ‖z‖ / Real.sqrt (2 * y₀)
    have h_env_M :
        Tendsto (fun a : ℝ => K_cs * (Real.sqrt M * (ω a ^ (-(1 / 2 : ℝ)) * a ^ (-y₀))))
          atTop (𝓝 0) := by
      have hmul :
          Tendsto (fun a : ℝ => K_cs * Real.sqrt M * (ω a ^ (-(1 / 2 : ℝ)) * a ^ (-y₀)))
            atTop (𝓝 0) := by
        have h := ((tendsto_const_nhds (x := K_cs * Real.sqrt M)).mul hω_env).congr (fun _ => rfl)
        simpa only [mul_zero] using h
      exact hmul.congr (fun a => by ring)
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds h_env_M ?_ ?_
    · exact Eventually.of_forall fun _ => norm_nonneg _
    · filter_upwards [eventually_gt_atTop (1 : ℝ), hTrunc, hD] with a ha1 htr ⟨hDm, hDL2, hDM⟩
      have ha_pos : 0 < a := zero_lt_one.trans ha1
      have hω_pos : 0 < ω a := mul_pos hc (Real.rpow_pos_of_pos (Real.log_pos ha1) (-α))
      have hωc : (ω a : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hω_pos.ne'
      have hsub_eq :
          (Θ_ω (ω a) - Θ_trunc (ω a) a) / (ω a : ℂ) =
            2 * (Complex.I * z) *
              ∫ x in Set.Ioi a, D (ω a) x * (x : ℂ) ^ (-(1 / 2 : ℂ) + Complex.I * z) := by
        dsimp [Θ_ω, ω, s] at *
        rw [htr]
        field_simp [hωc]
      rw [hsub_eq, norm_mul, norm_mul]
      have h2_norm : ‖(2 : ℂ)‖ = 2 := by norm_num
      have hIz_norm : ‖Complex.I * z‖ = ‖z‖ := by
        rw [norm_mul, Complex.norm_I, one_mul]
      rw [h2_norm, hIz_norm]
      have hcs := mellin_strip_tail_uniform_y0_bound (D (ω a)) ha1.le hy₀ hz hDm hDL2
      have hsqrt_D : Real.sqrt (∫ x in Set.Ioi a, ‖D (ω a) x‖ ^ 2) ≤
          Real.sqrt M * ω a ^ (-(1 / 2 : ℝ)) := by
        have hs := Real.sqrt_le_sqrt hDM
        rw [Real.sqrt_div hM, div_eq_mul_inv, Real.sqrt_eq_rpow (ω a),
          ← Real.rpow_neg hω_pos.le] at hs
        exact hs
      have hden_pos : 0 < Real.sqrt (2 * y₀) := Real.sqrt_pos.mpr (by positivity)
      have ha_nn : 0 ≤ a ^ (-y₀) := Real.rpow_nonneg ha_pos.le _
      calc
        2 * ‖z‖ * ‖∫ x in Set.Ioi a, D (ω a) x * (x : ℂ) ^ (-(1 / 2 : ℂ) + Complex.I * z)‖
            ≤ 2 * ‖z‖ * (Real.sqrt (∫ x in Set.Ioi a, ‖D (ω a) x‖ ^ 2) *
                (a ^ (-y₀) / Real.sqrt (2 * y₀))) := by
          gcongr
        _ ≤ 2 * ‖z‖ * ((Real.sqrt M * ω a ^ (-(1 / 2 : ℝ))) *
                (a ^ (-y₀) / Real.sqrt (2 * y₀))) := by
          gcongr
        _ = K_cs * (Real.sqrt M * (ω a ^ (-(1 / 2 : ℝ)) * a ^ (-y₀))) := by
          dsimp [K_cs]
          ring
  -- Step 4: Θ_trunc (ω a) a → 1 as well
  have hΘ_tr_lim : Tendsto (fun a : ℝ => Θ_trunc (ω a) a) atTop (𝓝 1) := by
    have hωc0 : Tendsto (fun a : ℝ => (ω a : ℂ)) atTop (𝓝 0) :=
      (Complex.continuous_ofReal.continuousAt.tendsto.comp
        (hω_within.mono_right nhdsWithin_le_nhds)).congr (fun _ => rfl)
    have h_diff_zero : Tendsto (fun a : ℝ => Θ_ω (ω a) - Θ_trunc (ω a) a) atTop (𝓝 0) := by
      have hmul := (h_diff_over_w_zero.mul hωc0).congr (fun _ => rfl)
      rw [zero_mul] at hmul
      refine hmul.congr' ?_
      filter_upwards [eventually_gt_atTop (1 : ℝ)] with a ha1
      have hω_pos : 0 < ω a := mul_pos hc (Real.rpow_pos_of_pos (Real.log_pos ha1) (-α))
      have hωc : (ω a : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hω_pos.ne'
      exact div_mul_cancel₀ _ hωc
    have hsub := (hΘ_lim.sub h_diff_zero).congr (fun _ => rfl)
    rw [sub_zero] at hsub
    exact hsub.congr (fun _ => sub_sub_cancel _ _)
  -- Step 5: C_tr a - C_inf (ω a) → 0
  have hC_diff_zero : Tendsto (fun a : ℝ => C_tr a - C_inf (ω a)) atTop (𝓝 0) := by
    have hden1 : Tendsto (fun a : ℝ => 1 + Θ_trunc (ω a) a) atTop (𝓝 2) := by
      have h := ((tendsto_const_nhds (x := (1 : ℂ))).add hΘ_tr_lim).congr (fun _ => rfl)
      rw [show (1 : ℂ) + 1 = 2 by norm_num] at h
      exact h
    have hden2 : Tendsto (fun a : ℝ => 1 + Θ_ω (ω a)) atTop (𝓝 2) := by
      have h := ((tendsto_const_nhds (x := (1 : ℂ))).add hΘ_lim).congr (fun _ => rfl)
      rw [show (1 : ℂ) + 1 = 2 by norm_num] at h
      exact h
    have hden : Tendsto (fun a : ℝ => (1 + Θ_trunc (ω a) a) * (1 + Θ_ω (ω a))) atTop (𝓝 4) := by
      have h := (hden1.mul hden2).congr (fun _ => rfl)
      rw [show (2 : ℂ) * 2 = 4 by norm_num] at h
      exact h
    have hnum :
        Tendsto (fun a : ℝ => 2 * ((Θ_ω (ω a) - Θ_trunc (ω a) a) / (ω a : ℂ))) atTop (𝓝 0) := by
      have h := ((tendsto_const_nhds (x := (2 : ℂ))).mul h_diff_over_w_zero).congr (fun _ => rfl)
      rw [mul_zero] at h
      exact h
    have hq := (hnum.div hden (by norm_num : (4 : ℂ) ≠ 0)).congr (fun _ => rfl)
    rw [zero_div] at hq
    refine hq.congr' ?_
    have hd1_ne : ∀ᶠ a : ℝ in atTop, 1 + Θ_trunc (ω a) a ≠ 0 :=
      hden1.eventually_ne (by norm_num)
    have hd2_ne : ∀ᶠ a : ℝ in atTop, 1 + Θ_ω (ω a) ≠ 0 :=
      hden2.eventually_ne (by norm_num)
    filter_upwards [eventually_gt_atTop (1 : ℝ), hd1_ne, hd2_ne] with a ha1 h1 h2
    have hω_pos : 0 < ω a := mul_pos hc (Real.rpow_pos_of_pos (Real.log_pos ha1) (-α))
    have hωc : (ω a : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hω_pos.ne'
    dsimp [C_tr, C_inf]
    field_simp [hωc, h1, h2]
    ring
  have hfin := (hC_inf_lim.add hC_diff_zero).congr (fun _ => rfl)
  rw [add_zero] at hfin
  exact hfin.congr (fun a => by ring)

/--
**Symmetric Two-Sided Strip Closure (`|Im z| ≥ y₀ > 0`):**
Combining `post_grh_coupled_strip_tendsto_lagarias` on `Im z ≥ y₀` with exact Schwarz reflection
`C^-(z) = -star (C^+(star z))` on `Im z ≤ -y₀` (and using `ξ(1 - s) = ξ(s)` so
`ξ'(1/2 - i z) / ξ(1/2 - i z) = -star (ξ'(1/2 - i (star z)) / ξ(1/2 - i (star z)))`),
the coupled finite-horizon representative converges to `-i B_Lag(z) / A_Lag(z) = ξ'(1/2 - i z) / ξ(1/2 - i z)`
throughout BOTH strips `|Im z| ≥ y₀`.
-/
theorem post_grh_coupled_strip_abs_im_tendsto_lagarias
    (hRH : HilbertPolya.Statements.RiemannZetaZerosOnLine)
    {c α y₀ : ℝ} (hc : 0 < c) (hα : 0 < α) (hy₀ : 0 < y₀)
    {z : ℂ} (hz : y₀ ≤ |z.im|)
    (D : ℝ → ℝ → ℂ) (Θ_trunc : ℝ → ℝ → ℂ) {M : ℝ} (hM : 0 ≤ M)
    (hRealSymm : ∀ w : ℂ, star (completedRiemannXi w) = completedRiemannXi (star w))
    (hTrunc_pos : 0 ≤ z.im → ∀ᶠ a : ℝ in atTop,
      let ω := c * (Real.log a) ^ (-α)
      let s := (1 / 2 : ℂ) - Complex.I * z
      completedRiemannXi (s - (ω : ℂ)) / completedRiemannXi (s + (ω : ℂ)) - Θ_trunc ω a =
        2 * (ω : ℂ) * (Complex.I * z) *
          ∫ x in Set.Ioi a, D ω x * (x : ℂ) ^ (-(1 / 2 : ℂ) + Complex.I * z))
    (hTrunc_neg : z.im < 0 → ∀ᶠ a : ℝ in atTop,
      let ω := c * (Real.log a) ^ (-α)
      let s_conj := (1 / 2 : ℂ) - Complex.I * star z
      completedRiemannXi (s_conj - (ω : ℂ)) / completedRiemannXi (s_conj + (ω : ℂ)) - Θ_trunc ω a =
        2 * (ω : ℂ) * (Complex.I * star z) *
          ∫ x in Set.Ioi a, D ω x * (x : ℂ) ^ (-(1 / 2 : ℂ) + Complex.I * star z))
    (hD : ∀ᶠ a : ℝ in atTop,
      let ω := c * (Real.log a) ^ (-α)
      AEStronglyMeasurable (D ω) (volume.restrict (Set.Ioi a)) ∧
        IntegrableOn (fun x : ℝ => ‖D ω x‖ ^ 2) (Set.Ioi a) ∧
        ∫ x in Set.Ioi a, ‖D ω x‖ ^ 2 ≤ M / ω) :
    let ω : ℝ → ℝ := fun a => c * (Real.log a) ^ (-α)
    let s : ℂ := (1 / 2 : ℂ) - Complex.I * z
    let C_sato : ℝ → ℂ := fun a =>
      if 0 ≤ z.im then
        (1 / (ω a : ℂ)) * ((1 - Θ_trunc (ω a) a) / (1 + Θ_trunc (ω a) a))
      else
        -star ((1 / (ω a : ℂ)) * ((1 - Θ_trunc (ω a) a) / (1 + Θ_trunc (ω a) a)))
    Tendsto C_sato atTop (𝓝 (deriv completedRiemannXi s / completedRiemannXi s)) := by
  intro ω s C_sato
  rcases le_or_gt 0 z.im with hz_nn | hz_neg
  · have hzim : y₀ ≤ z.im := by rwa [abs_of_nonneg hz_nn] at hz
    have hmain := (post_grh_coupled_strip_tendsto_lagarias hRH hc hα hy₀ hzim D Θ_trunc hM
      (hTrunc_pos hz_nn) hD).2
    refine hmain.congr fun a => ?_
    dsimp [C_sato, ω]
    simp [hz_nn]
  · have hzim_star : y₀ ≤ (star z).im := by
      have hstar : (star z).im = -z.im := by
        rw [Complex.star_def]
        exact Complex.conj_im z
      rw [abs_of_neg hz_neg] at hz
      linarith
    have hmain := (post_grh_coupled_strip_tendsto_lagarias hRH hc hα hy₀ hzim_star D Θ_trunc hM
      (hTrunc_neg hz_neg) hD).2
    have hstar_lim := hmain.star.neg
    have hstar_not : ¬ (0 ≤ z.im) := not_le.mpr hz_neg
    -- Show -star (deriv ξ (1/2 - I * star z) / ξ (1/2 - I * star z)) = deriv ξ (1/2 - I * z) / ξ (1/2 - I * z)
    have h_conj_deriv :
        ∀ w : ℂ, star (deriv completedRiemannXi w) = deriv completedRiemannXi (star w) := by
      intro w
      have hw : HasDerivAt completedRiemannXi (deriv completedRiemannXi w) w :=
        (completedRiemannXi_entire w).hasDerivAt
      have hw_star :
          HasDerivAt (star ∘ completedRiemannXi ∘ (starRingEnd ℂ))
            (star (deriv completedRiemannXi w)) ((starRingEnd ℂ) w) :=
        hw.star_conj
      have h_id : (star ∘ completedRiemannXi ∘ (starRingEnd ℂ)) = completedRiemannXi := by
        ext u
        simp only [Function.comp_apply, starRingEnd_apply]
        rw [hRealSymm (star u), star_star]
      rw [h_id, starRingEnd_apply] at hw_star
      exact hw_star.unique (completedRiemannXi_entire (star w)).hasDerivAt
    have h_symm_deriv :
        ∀ w : ℂ, deriv completedRiemannXi (1 - w) = -deriv completedRiemannXi w := by
      intro w
      have hdiff : HasDerivAt completedRiemannXi (deriv completedRiemannXi (1 - w)) (1 - w) :=
        (completedRiemannXi_entire (1 - w)).hasDerivAt
      have hcomp :
          HasDerivAt (fun u : ℂ => completedRiemannXi (1 - u))
            (deriv completedRiemannXi (1 - w) * (-1)) w :=
        hdiff.comp w ((hasDerivAt_id w).const_sub 1)
      have hid : (fun u : ℂ => completedRiemannXi (1 - u)) = completedRiemannXi :=
        funext completedRiemannXi_symm
      rw [hid] at hcomp
      have heq := hcomp.unique (completedRiemannXi_entire w).hasDerivAt
      linear_combination -heq
    have h_lim_eq :
        -star (deriv completedRiemannXi ((1 / 2 : ℂ) - Complex.I * star z) /
            completedRiemannXi ((1 / 2 : ℂ) - Complex.I * star z)) =
          deriv completedRiemannXi s / completedRiemannXi s := by
      have h1 : star ((1 / 2 : ℂ) - Complex.I * star z) = 1 - s := by
        have hhalf : (starRingEnd ℂ) (1 / 2 : ℂ) = (1 / 2 : ℂ) := by
          have h12 : (1 / 2 : ℂ) = ((1 / 2 : ℝ) : ℂ) := by push_cast; rfl
          rw [h12, Complex.conj_ofReal]
        dsimp [s]
        simp only [map_sub, map_mul, Complex.conj_I, starRingEnd_self_apply]
        rw [hhalf]
        ring
      rw [star_div₀, h_conj_deriv, hRealSymm, h1, h_symm_deriv, completedRiemannXi_symm,
        neg_div, neg_neg]
    rw [h_lim_eq] at hstar_lim
    refine hstar_lim.congr fun a => ?_
    dsimp [C_sato, ω]
    simp [hstar_not]

/--
**Suzuki-to-Lagarias Zero-Point Derivative Slope (`ω → 0⁺`):**
Because `ξ(1 - s) = ξ(s)` forces `ξ'(1/2) = 0`, Suzuki's `z = 0` logarithmic derivative ratio
satisfies `(1 / ω) * (ξ'(1/2 + ω) / ξ(1/2 + ω)) → ξ''(1/2) / ξ(1/2)` as `ω → 0⁺`.
-/
theorem tendsto_suzuki_zero_slope_eq_lagarias
    {ξ : ℂ → ℂ} (hAn : AnalyticAt ℂ ξ (1 / 2 : ℂ))
    (hξ_ne : ξ (1 / 2 : ℂ) ≠ 0) (hξ_deriv0 : deriv ξ (1 / 2 : ℂ) = 0) :
    Tendsto
      (fun ω : ℝ => (deriv ξ ((1 / 2 : ℂ) + (ω : ℂ)) / ξ ((1 / 2 : ℂ) + (ω : ℂ))) / (ω : ℂ))
      (𝓝[>] 0) (𝓝 (deriv (deriv ξ) (1 / 2 : ℂ) / ξ (1 / 2 : ℂ))) := by
  have hderiv2 : HasDerivAt (deriv ξ) (deriv (deriv ξ) (1 / 2 : ℂ)) (1 / 2 : ℂ) :=
    hAn.deriv.differentiableAt.hasDerivAt
  have hslope_c :
      Tendsto (fun w : ℂ => (deriv ξ ((1 / 2 : ℂ) + w) - deriv ξ (1 / 2 : ℂ)) / w)
        (𝓝[≠] (0 : ℂ)) (𝓝 (deriv (deriv ξ) (1 / 2 : ℂ))) := by
    have h1 := hderiv2.tendsto_slope_zero
    refine h1.congr' (Eventually.of_forall fun w => ?_)
    rw [smul_eq_mul, inv_mul_eq_div]
  have hofReal_pos : Tendsto (fun ω : ℝ => (ω : ℂ)) (𝓝[>] (0 : ℝ)) (𝓝[≠] (0 : ℂ)) := by
    refine tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _ ?_ ?_
    · exact Complex.continuous_ofReal.continuousAt.tendsto.mono_left nhdsWithin_le_nhds
    · refine Filter.eventually_of_mem self_mem_nhdsWithin fun ω (hω : 0 < ω) => ?_
      exact Complex.ofReal_ne_zero.mpr hω.ne'
  have hnum :
      Tendsto (fun ω : ℝ => deriv ξ ((1 / 2 : ℂ) + (ω : ℂ)) / (ω : ℂ))
        (𝓝[>] 0) (𝓝 (deriv (deriv ξ) (1 / 2 : ℂ))) := by
    have hcomp :
        Tendsto (fun ω : ℝ => (deriv ξ ((1 / 2 : ℂ) + (ω : ℂ)) - deriv ξ (1 / 2 : ℂ)) / (ω : ℂ))
          (𝓝[>] 0) (𝓝 (deriv (deriv ξ) (1 / 2 : ℂ))) :=
      (hslope_c.comp hofReal_pos).congr (fun _ => rfl)
    simpa only [hξ_deriv0, sub_zero] using hcomp
  have hden :
      Tendsto (fun ω : ℝ => ξ ((1 / 2 : ℂ) + (ω : ℂ))) (𝓝[>] 0) (𝓝 (ξ (1 / 2 : ℂ))) := by
    have harg : Tendsto (fun ω : ℝ => (1 / 2 : ℂ) + (ω : ℂ)) (𝓝[>] (0 : ℝ)) (𝓝 (1 / 2 : ℂ)) := by
      have hc : Continuous (fun ω : ℝ => (1 / 2 : ℂ) + (ω : ℂ)) :=
        continuous_const.add Complex.continuous_ofReal
      simpa using (hc.continuousAt (x := (0 : ℝ))).tendsto.mono_left nhdsWithin_le_nhds
    exact (hAn.continuousAt.tendsto.comp harg).congr (fun _ => rfl)
  have hdiv :
      Tendsto (fun ω : ℝ => (deriv ξ ((1 / 2 : ℂ) + (ω : ℂ)) / (ω : ℂ)) / ξ ((1 / 2 : ℂ) + (ω : ℂ)))
        (𝓝[>] 0) (𝓝 (deriv (deriv ξ) (1 / 2 : ℂ) / ξ (1 / 2 : ℂ))) :=
    (hnum.div hden hξ_ne).congr (fun _ => rfl)
  refine hdiv.congr (fun ω => ?_)
  ring

/--
**Post-GRH Coupled Diagonal Sum-Rule Closure to `B_Lag'(0) / A_Lag(0)`:**
Under `Statements.RiemannZetaZerosOnLine`, along ANY coupled schedule `ω(a) → 0⁺` for which
the `L²(a, ∞)` tail satisfies `tail_L2_sq(ω(a), a) / ω(a) → 0` as `a → +∞`, the rescaled
canonical sum rule converges to the Lagarias zero-sum invariant:
`(1 / ω(a)) * ∫₀^{ln a} m_{ω(a)}(e^u)^{-2} du → B_Lag'(0) / A_Lag(0)`.
-/
theorem post_grh_coupled_sum_rule_tendsto_lagarias_zero_sum
    (hRH : HilbertPolya.Statements.RiemannZetaZerosOnLine)
    (ω : ℝ → ℝ) (hω_lim : Tendsto ω atTop (𝓝[>] 0))
    (m_inv_sq tail_L2_sq : ℝ → ℝ → ℝ)
    (A0 B_deriv0 : ℝ → ℝ) (Ba_deriv0 : ℝ → ℝ → ℝ)
    {B_Lag_deriv0 A_Lag0 : ℝ}
    (hA0 : ∀ᶠ a : ℝ in atTop, 0 < A0 (ω a))
    (hSumODE : ∀ᶠ a : ℝ in atTop,
      ∫ u in (0 : ℝ)..(Real.log a), m_inv_sq (ω a) u =
        (B_deriv0 (ω a) - Ba_deriv0 (ω a) a) / A0 (ω a))
    (hSqueeze : ∀ᶠ a : ℝ in atTop,
      0 ≤ Ba_deriv0 (ω a) a / A0 (ω a) ∧
        Ba_deriv0 (ω a) a / A0 (ω a) ≤ (1 / 2 : ℝ) * tail_L2_sq (ω a) a)
    (hTailRatioZero : Tendsto (fun a : ℝ => tail_L2_sq (ω a) a / ω a) atTop (𝓝 0))
    (hLagSlope : Tendsto (fun w : ℝ => (B_deriv0 w / A0 w) / w) (𝓝[>] 0)
      (𝓝 (B_Lag_deriv0 / A_Lag0))) :
    (∀ᶠ a : ℝ in atTop,
      riemannZeta (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg (ω a) 0) ≠ 0) ∧
      Tendsto (fun a : ℝ => (Ba_deriv0 (ω a) a / A0 (ω a)) / ω a) atTop (𝓝 0) ∧
      Tendsto (fun a : ℝ => (ω a)⁻¹ * ∫ u in (0 : ℝ)..(Real.log a), m_inv_sq (ω a) u)
        atTop (𝓝 (B_Lag_deriv0 / A_Lag0)) := by
  have hω_pos : ∀ᶠ a : ℝ in atTop, 0 < ω a :=
    hω_lim.eventually self_mem_nhdsWithin
  have hNonvanish : ∀ᶠ a : ℝ in atTop,
      riemannZeta (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg (ω a) 0) ≠ 0 := by
    filter_upwards [hω_pos] with a ha_pos
    exact (HilbertPolya.GlobalInfiniteHorizon.suzuki_denom_nonvanishing_closed_uhp_of_rh
      hRH ha_pos (le_refl 0)).2.1
  have hUpper : Tendsto (fun a : ℝ => (1 / 2 : ℝ) * (tail_L2_sq (ω a) a / ω a)) atTop (𝓝 0) := by
    have h := ((tendsto_const_nhds (x := (1 / 2 : ℝ))).mul hTailRatioZero).congr (fun _ => rfl)
    simpa only [mul_zero] using h
  have hBa_ratio_zero :
      Tendsto (fun a : ℝ => (Ba_deriv0 (ω a) a / A0 (ω a)) / ω a) atTop (𝓝 0) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hUpper ?_ ?_
    · filter_upwards [hω_pos, hSqueeze] with a ha_pos ⟨h0, _⟩
      exact div_nonneg h0 ha_pos.le
    · filter_upwards [hω_pos, hSqueeze] with a ha_pos ⟨_, hle⟩
      have hdiv := div_le_div_of_nonneg_right hle ha_pos.le
      calc
        (Ba_deriv0 (ω a) a / A0 (ω a)) / ω a
            ≤ ((1 / 2 : ℝ) * tail_L2_sq (ω a) a) / ω a := hdiv
        _ = (1 / 2 : ℝ) * (tail_L2_sq (ω a) a / ω a) := by ring
  have hBw_comp :
      Tendsto (fun a : ℝ => (B_deriv0 (ω a) / A0 (ω a)) / ω a)
        atTop (𝓝 (B_Lag_deriv0 / A_Lag0)) :=
    (hLagSlope.comp hω_lim).congr (fun _ => rfl)
  have hsub :
      Tendsto (fun a : ℝ =>
          (B_deriv0 (ω a) / A0 (ω a)) / ω a - (Ba_deriv0 (ω a) a / A0 (ω a)) / ω a)
        atTop (𝓝 (B_Lag_deriv0 / A_Lag0)) := by
    have h := (hBw_comp.sub hBa_ratio_zero).congr (fun _ => rfl)
    simpa only [sub_zero] using h
  have hSum_lim :
      Tendsto (fun a : ℝ => (ω a)⁻¹ * ∫ u in (0 : ℝ)..(Real.log a), m_inv_sq (ω a) u)
        atTop (𝓝 (B_Lag_deriv0 / A_Lag0)) := by
    refine hsub.congr' ?_
    filter_upwards [hω_pos, hA0, hSumODE] with a ha_pos ha0 hode
    rw [hode]
    field_simp [ha_pos.ne', ha0.ne']
  exact ⟨hNonvanish, hBa_ratio_zero, hSum_lim⟩

end PostGRHCoupledClosure

end HilbertPolya.CoupledDoubleLimitClosure
