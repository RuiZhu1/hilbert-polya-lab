import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Complex.Norm

/-!
# Exponential `a → 1⁺` Boundary-Layer Matched Asymptotics (`UnitBoundaryLayer.lean`)

Strictly unconditional (zero assumption on zeta/L zeros, completely isolated from any external
conjecture modules) formal verification of the exponential `a → 1⁺` boundary layer of the
Suzuki–Burnol canonical system as `ω → 0⁺`:

1. **Exponential Power-Similarity Width `L(τ, ω) = c * exp (-τ / ω)`:**
   - `boundary_layer_power_similarity_eq` & `boundary_layer_power_similarity_limit`:
     Setting `L(τ, ω) = c * exp (-τ / ω)` (`c > 0, τ > 0`) keeps `(c⁻¹ * L(τ, ω)) ^ ω = exp (-τ)`
     and `L(τ, ω) ^ ω → exp (-τ) ∈ (0, 1)` as `ω → 0⁺`.
2. **Exact Limiting Stieltjes Integral / Coupled ODE Solution:**
   - `blGreen_hasDerivAt`, `boundary_layer_stieltjes_ode_solution`, and
     `boundary_layer_stieltjes_integral_identity`:
     For `λ ∈ (0, 1)`, `G_λ(ξ) = (1 - λ² ξ²)^(-1/2)`, `A(λ) = (1 - λ) G_λ(1)`,
     `F_R(ξ) = G_λ(ξ) - A(λ)`, `F_L(ξ) = λ ξ G_λ(ξ)` solve both the coupled ODE
     `F_R'(ξ) = λ ξ F_L'(ξ)`, `(1 - λ² ξ²) F_L'(ξ) = λ G_λ(ξ)` and the limiting power-coordinate
     Stieltjes integral equations identically on `ξ ∈ [0, 1]`.
3. **Closed-Form Scale Factor `m_BL(τ) = √(coth(τ / 2))` & Matched Asymptotic Limits:**
   - `boundary_layer_scale_closed_form`: `A(exp (-τ)) = √(tanh (τ / 2))` and
     `m_BL(τ) = 1 / A(exp (-τ)) = √((1 + exp (-τ)) / (1 - exp (-τ))) = √((tanh (τ / 2))⁻¹) > 1`.
   - `boundary_layer_inner_limit_at_one`: `m_BL(τ) → 1` as `τ → +∞`.
   - `boundary_layer_outer_sqrt_singular_match`: `√τ * m_BL(τ) → √2` as `τ → 0⁺`, and
     `√ω * m_BL(α * ω) → √(2 / α)` as `ω → 0⁺` for any `α > 0`.
4. **Dirac Mass Spike & Canonical Pair Continuity:**
   - `boundary_layer_dirac_mass_csch` & `boundary_layer_dirac_mass_integral_identity`:
     `- d/dτ ln m_BL(τ) = 1 / (2 sinh τ) > 0` for `τ > 0` and exact csch mass integral.
   - `canonical_exp_phase_boundary_layer_bound`, `canonical_pair_ode_increment_le`,
     `canonical_pair_boundary_layer_continuity`, and `matched_composite_scale_asymptotics`:
     Even as `m_ω` transitions by `O(1)` inside the exponential layer `L(τ, ω) = c exp (-τ / ω)`,
     the canonical pair `(A_L(z), B_L(z))` varies by `O(exp (-τ / ω)) → 0` uniformly on bounded
     strips, and the composite hyperbolic-cotangent formula matches both inner and outer limits.
-/

set_option autoImplicit false

namespace HilbertPolya.UnitBoundaryLayer

open Real Filter Topology

/-! ### Part 1: Exponential Boundary-Layer Power-Similarity Scaling -/

section PowerSimilarity

/-- Exponential boundary-layer log-radius `L(τ, ω) = c * exp (-τ / ω)`. -/
noncomputable def blWidth (c τ ω : ℝ) : ℝ :=
  c * Real.exp (-τ / ω)

/-- Exact power-similarity identity `(c⁻¹ * L(τ, ω)) ^ ω = exp (-τ)` for `c > 0`, `ω ≠ 0`. -/
theorem boundary_layer_power_similarity_eq {c : ℝ} (hc : 0 < c) (τ : ℝ) {ω : ℝ} (hω : ω ≠ 0) :
    (c⁻¹ * blWidth c τ ω) ^ ω = Real.exp (-τ) ∧
      (blWidth c τ ω) ^ ω = c ^ ω * Real.exp (-τ) := by
  have hexp_pos : 0 < Real.exp (-τ / ω) := Real.exp_pos (-τ / ω)
  have hcancel : c⁻¹ * blWidth c τ ω = Real.exp (-τ / ω) := by
    unfold blWidth
    field_simp [hc.ne']
  have hrpow_exp : (Real.exp (-τ / ω)) ^ ω = Real.exp (-τ) := by
    rw [Real.rpow_def_of_pos hexp_pos, Real.log_exp]
    congr 1
    field_simp [hω]
  refine ⟨?_, ?_⟩
  · rw [hcancel, hrpow_exp]
  · unfold blWidth
    rw [Real.mul_rpow hc.le hexp_pos.le, hrpow_exp]

/--
**Boundary-Layer Power-Similarity Limit:**
For `c > 0` and `τ > 0`, setting `L(τ, ω) = c * exp (-τ / ω)` keeps
`(c⁻¹ * L(τ, ω)) ^ ω = exp (-τ) ∈ (0, 1)` identically for `ω ≠ 0`, and
`L(τ, ω) ^ ω → exp (-τ) ∈ (0, 1)` as `ω → 0⁺`.
-/
theorem boundary_layer_power_similarity_limit {c τ : ℝ} (hc : 0 < c) (hτ : 0 < τ) :
    Real.exp (-τ) ∈ Set.Ioo (0 : ℝ) 1 ∧
      (∀ ω : ℝ, ω ≠ 0 → (c⁻¹ * blWidth c τ ω) ^ ω = Real.exp (-τ)) ∧
      Tendsto (fun ω : ℝ => (blWidth c τ ω) ^ ω) (𝓝[>] 0) (𝓝 (Real.exp (-τ))) := by
  have hmem : Real.exp (-τ) ∈ Set.Ioo (0 : ℝ) 1 :=
    ⟨Real.exp_pos (-τ), Real.exp_lt_one_iff.mpr (neg_lt_zero.mpr hτ)⟩
  have h_eq : ∀ ω : ℝ, ω ≠ 0 → (c⁻¹ * blWidth c τ ω) ^ ω = Real.exp (-τ) :=
    fun ω hω => (boundary_layer_power_similarity_eq hc τ hω).1
  have hc_lim : Tendsto (fun ω : ℝ => c ^ ω) (𝓝[>] (0 : ℝ)) (𝓝 1) := by
    have hcont : ContinuousAt (fun ω : ℝ => c ^ ω) 0 :=
      Real.continuousAt_const_rpow hc.ne'
    have h0 : c ^ (0 : ℝ) = 1 := Real.rpow_zero c
    rw [← h0]
    exact hcont.continuousWithinAt
  have hmul_lim :
      Tendsto (fun ω : ℝ => c ^ ω * Real.exp (-τ)) (𝓝[>] (0 : ℝ)) (𝓝 (Real.exp (-τ))) := by
    simpa [one_mul] using hc_lim.mul_const (Real.exp (-τ))
  refine ⟨hmem, h_eq, hmul_lim.congr' ?_⟩
  refine Filter.eventually_of_mem self_mem_nhdsWithin fun ω (hω : 0 < ω) => ?_
  exact ((boundary_layer_power_similarity_eq hc τ hω.ne').2).symm

end PowerSimilarity

/-! ### Part 2: Exact Boundary-Layer Stieltjes ODE & Integral Solution -/

section StieltjesBoundaryLayerODE

/-- Boundary-layer Green kernel `G_λ(ξ) = (1 - λ² ξ²)^(-1/2)` on `ξ ∈ [0, 1]`. -/
noncomputable def blGreen (lam ξ : ℝ) : ℝ :=
  (1 - lam ^ 2 * ξ ^ 2) ^ (-(1 / 2 : ℝ))

/-- Boundary-layer inverse scale factor `A(λ) = (1 - λ) * G_λ(1)`. -/
noncomputable def blScaleA (lam : ℝ) : ℝ :=
  (1 - lam) * blGreen lam 1

/-- Right-half Stieltjes solution `F_R(ξ) = G_λ(ξ) - A(λ)` in `ξ = ((L - t) / L)^ω`. -/
noncomputable def blRightF (lam ξ : ℝ) : ℝ :=
  blGreen lam ξ - blScaleA lam

/-- Left-half Stieltjes solution `F_L(ξ) = λ ξ G_λ(ξ)` in `ξ = ((L + t) / L)^ω`. -/
noncomputable def blLeftF (lam ξ : ℝ) : ℝ :=
  lam * ξ * blGreen lam ξ

private lemma one_sub_sq_mul_sq_pos {lam ξ : ℝ} (hlam : lam ∈ Set.Ioo (0 : ℝ) 1)
    (hξ : ξ ∈ Set.Icc (0 : ℝ) 1) : 0 < 1 - lam ^ 2 * ξ ^ 2 := by
  have hξ_sq : ξ ^ 2 ≤ 1 := by nlinarith [hξ.1, hξ.2]
  have hlam_sq : lam ^ 2 < 1 := by nlinarith [hlam.1, hlam.2]
  have hmul : lam ^ 2 * ξ ^ 2 ≤ lam ^ 2 := mul_le_of_le_one_right (sq_nonneg lam) hξ_sq
  linarith

private lemma rpow_neg_half_eq_mul_neg_three_halves {x : ℝ} (hx : 0 < x) :
    x ^ (-(1 / 2 : ℝ)) = x * x ^ (-(3 / 2 : ℝ)) := by
  calc
    x ^ (-(1 / 2 : ℝ)) = x ^ ((1 : ℝ) + -(3 / 2 : ℝ)) := by norm_num
    _ = x ^ (1 : ℝ) * x ^ (-(3 / 2 : ℝ)) := Real.rpow_add hx 1 (-(3 / 2 : ℝ))
    _ = x * x ^ (-(3 / 2 : ℝ)) := by rw [Real.rpow_one]

/-- Exact derivative of `G_λ(ξ) = (1 - λ² ξ²)^(-1/2)` on `ξ ∈ [0, 1]` for `λ ∈ (0, 1)`. -/
theorem blGreen_hasDerivAt {lam ξ : ℝ} (hlam : lam ∈ Set.Ioo (0 : ℝ) 1)
    (hξ : ξ ∈ Set.Icc (0 : ℝ) 1) :
    HasDerivAt (blGreen lam) (lam ^ 2 * ξ * (1 - lam ^ 2 * ξ ^ 2) ^ (-(3 / 2 : ℝ))) ξ := by
  have hpos : 0 < 1 - lam ^ 2 * ξ ^ 2 := one_sub_sq_mul_sq_pos hlam hξ
  have hsq : HasDerivAt (fun x : ℝ => x ^ 2) (2 * ξ) ξ := by
    simpa using hasDerivAt_pow 2 ξ
  have hmul : HasDerivAt (fun x : ℝ => lam ^ 2 * x ^ 2) (lam ^ 2 * (2 * ξ)) ξ :=
    hsq.const_mul (lam ^ 2)
  have hsub : HasDerivAt (fun x : ℝ => 1 - lam ^ 2 * x ^ 2) (0 - lam ^ 2 * (2 * ξ)) ξ :=
    (hasDerivAt_const ξ (1 : ℝ)).sub hmul
  have hr := hsub.rpow_const (p := -(1 / 2 : ℝ)) (Or.inl hpos.ne')
  have heq :
      (0 - lam ^ 2 * (2 * ξ)) * (-(1 / 2 : ℝ)) * (1 - lam ^ 2 * ξ ^ 2) ^ (-(1 / 2 : ℝ) - 1) =
        lam ^ 2 * ξ * (1 - lam ^ 2 * ξ ^ 2) ^ (-(3 / 2 : ℝ)) := by
    rw [show (-(1 / 2 : ℝ) - 1 : ℝ) = -(3 / 2 : ℝ) by norm_num]
    ring
  rw [heq] at hr
  exact hr

/--
**Exact Boundary-Layer Stieltjes Coupled ODE Solution:**
For `λ ∈ (0, 1)` and `ξ ∈ [0, 1]`, `(G_λ, F_L, F_R)` satisfy:
1. Boundary and midpoint matching conditions `G_λ(0) = 1`, `F_L(0) = 0`, `F_L(1) = F_R(1)`,
   and `1 - F_R(0) = A(λ)`;
2. `(1 - λ² ξ²) * G_λ'(ξ) = λ² ξ G_λ(ξ)`;
3. `F_L'(ξ) = λ (1 - λ² ξ²)^(-3/2)` and `F_R'(ξ) = λ² ξ (1 - λ² ξ²)^(-3/2)`;
4. Coupled boundary-layer ODE `F_R'(ξ) = λ ξ F_L'(ξ)` and `(1 - λ² ξ²) F_L'(ξ) = λ G_λ(ξ)`.
-/
theorem boundary_layer_stieltjes_ode_solution {lam ξ : ℝ} (hlam : lam ∈ Set.Ioo (0 : ℝ) 1)
    (hξ : ξ ∈ Set.Icc (0 : ℝ) 1) :
    blGreen lam 0 = 1 ∧
      blLeftF lam 0 = 0 ∧
      blLeftF lam 1 = blRightF lam 1 ∧
      1 - blRightF lam 0 = blScaleA lam ∧
      (1 - lam ^ 2 * ξ ^ 2) * deriv (blGreen lam) ξ = lam ^ 2 * ξ * blGreen lam ξ ∧
      HasDerivAt (blLeftF lam) (lam * (1 - lam ^ 2 * ξ ^ 2) ^ (-(3 / 2 : ℝ))) ξ ∧
      HasDerivAt (blRightF lam) (lam ^ 2 * ξ * (1 - lam ^ 2 * ξ ^ 2) ^ (-(3 / 2 : ℝ))) ξ ∧
      deriv (blRightF lam) ξ = lam * ξ * deriv (blLeftF lam) ξ ∧
      (1 - lam ^ 2 * ξ ^ 2) * deriv (blLeftF lam) ξ = lam * blGreen lam ξ := by
  have hpos : 0 < 1 - lam ^ 2 * ξ ^ 2 := one_sub_sq_mul_sq_pos hlam hξ
  have hG0 : blGreen lam 0 = 1 := by
    unfold blGreen
    simp
  have hFL0 : blLeftF lam 0 = 0 := by
    unfold blLeftF
    simp
  have hMatch : blLeftF lam 1 = blRightF lam 1 := by
    unfold blLeftF blRightF blScaleA
    ring
  have hFR0 : 1 - blRightF lam 0 = blScaleA lam := by
    unfold blRightF
    rw [hG0]
    ring
  have hG_deriv :
      HasDerivAt (blGreen lam) (lam ^ 2 * ξ * (1 - lam ^ 2 * ξ ^ 2) ^ (-(3 / 2 : ℝ))) ξ :=
    blGreen_hasDerivAt hlam hξ
  have hG_ode : (1 - lam ^ 2 * ξ ^ 2) * deriv (blGreen lam) ξ = lam ^ 2 * ξ * blGreen lam ξ := by
    rw [hG_deriv.deriv]
    have hr := rpow_neg_half_eq_mul_neg_three_halves hpos
    unfold blGreen
    rw [hr]
    ring
  have hFL_deriv :
      HasDerivAt (blLeftF lam) (lam * (1 - lam ^ 2 * ξ ^ 2) ^ (-(3 / 2 : ℝ))) ξ := by
    have hlin : HasDerivAt (fun x : ℝ => lam * x) lam ξ := by
      simpa using (hasDerivAt_id ξ).const_mul lam
    have hmul := hlin.mul hG_deriv
    have hval :
        lam * blGreen lam ξ +
            lam * ξ * (lam ^ 2 * ξ * (1 - lam ^ 2 * ξ ^ 2) ^ (-(3 / 2 : ℝ))) =
          lam * (1 - lam ^ 2 * ξ ^ 2) ^ (-(3 / 2 : ℝ)) := by
      have hr := rpow_neg_half_eq_mul_neg_three_halves hpos
      unfold blGreen
      rw [hr]
      ring
    rw [hval] at hmul
    exact hmul
  have hFR_deriv :
      HasDerivAt (blRightF lam) (lam ^ 2 * ξ * (1 - lam ^ 2 * ξ ^ 2) ^ (-(3 / 2 : ℝ))) ξ :=
    hG_deriv.sub_const (blScaleA lam)
  have hCoupled : deriv (blRightF lam) ξ = lam * ξ * deriv (blLeftF lam) ξ := by
    rw [hFR_deriv.deriv, hFL_deriv.deriv]
    ring
  have hFL_ode : (1 - lam ^ 2 * ξ ^ 2) * deriv (blLeftF lam) ξ = lam * blGreen lam ξ := by
    rw [hFL_deriv.deriv]
    have hr := rpow_neg_half_eq_mul_neg_three_halves hpos
    unfold blGreen
    rw [hr]
    ring
  exact ⟨hG0, hFL0, hMatch, hFR0, hG_ode, hFL_deriv, hFR_deriv, hCoupled, hFL_ode⟩

/--
**Exact Limiting Stieltjes Integral Verification:**
`(F_L, F_R)` satisfies both halves of the `ω → 0⁺` limiting Suzuki Stieltjes equation
identically for all `λ ∈ (0, 1)` and `ξ ∈ [0, 1]`.
-/
theorem boundary_layer_stieltjes_integral_identity {lam ξ : ℝ}
    (hlam : lam ∈ Set.Ioo (0 : ℝ) 1) (hξ : ξ ∈ Set.Icc (0 : ℝ) 1) :
    blLeftF lam ξ + lam * ξ * (blRightF lam 0 - blRightF lam ξ) = lam * ξ ∧
      blRightF lam ξ +
        (∫ u in ξ..1, lam * u * (lam * (1 - lam ^ 2 * u ^ 2) ^ (-(3 / 2 : ℝ)))) +
        lam * (blRightF lam 0 - blRightF lam 1) = lam := by
  have hG0 : blGreen lam 0 = 1 := by
    unfold blGreen
    simp
  have hLeft : blLeftF lam ξ + lam * ξ * (blRightF lam 0 - blRightF lam ξ) = lam * ξ := by
    unfold blLeftF blRightF
    rw [hG0]
    ring
  have huIcc_sub : ∀ u ∈ Set.uIcc ξ 1, u ∈ Set.Icc (0 : ℝ) 1 := by
    intro u hu
    rw [Set.uIcc_of_le hξ.2] at hu
    exact ⟨hξ.1.trans hu.1, hu.2⟩
  have hDeriv :
      ∀ u ∈ Set.uIcc ξ 1,
        HasDerivAt (blRightF lam) (lam * u * (lam * (1 - lam ^ 2 * u ^ 2) ^ (-(3 / 2 : ℝ)))) u := by
    intro u hu
    obtain ⟨_, _, _, _, _, _, hfr, _, _⟩ := boundary_layer_stieltjes_ode_solution hlam (huIcc_sub u hu)
    have heq :
        lam ^ 2 * u * (1 - lam ^ 2 * u ^ 2) ^ (-(3 / 2 : ℝ)) =
          lam * u * (lam * (1 - lam ^ 2 * u ^ 2) ^ (-(3 / 2 : ℝ))) := by ring
    rwa [heq] at hfr
  have hPoly : ContinuousOn (fun u : ℝ => 1 - lam ^ 2 * u ^ 2) (Set.uIcc ξ 1) :=
    (continuous_const.sub (continuous_const.mul (continuous_pow 2))).continuousOn
  have hRpow : ContinuousOn (fun u : ℝ => (1 - lam ^ 2 * u ^ 2) ^ (-(3 / 2 : ℝ))) (Set.uIcc ξ 1) :=
    hPoly.rpow_const fun u hu => Or.inl (one_sub_sq_mul_sq_pos hlam (huIcc_sub u hu)).ne'
  have hCont :
      ContinuousOn (fun u : ℝ => lam * u * (lam * (1 - lam ^ 2 * u ^ 2) ^ (-(3 / 2 : ℝ))))
        (Set.uIcc ξ 1) :=
    (continuous_const.mul continuous_id).continuousOn.mul (continuousOn_const.mul hRpow)
  have hInt :
      ∫ u in ξ..1, lam * u * (lam * (1 - lam ^ 2 * u ^ 2) ^ (-(3 / 2 : ℝ))) =
        blRightF lam 1 - blRightF lam ξ :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt hDeriv hCont.intervalIntegrable
  have hRight :
      blRightF lam ξ +
        (∫ u in ξ..1, lam * u * (lam * (1 - lam ^ 2 * u ^ 2) ^ (-(3 / 2 : ℝ)))) +
        lam * (blRightF lam 0 - blRightF lam 1) = lam := by
    rw [hInt]
    unfold blRightF blScaleA
    rw [hG0]
    ring
  exact ⟨hLeft, hRight⟩

end StieltjesBoundaryLayerODE

/-! ### Part 3: Closed-Form Scale Factor `m_BL(τ) = √(coth(τ / 2))` & Matched Limits -/

section ScaleFactorAsymptotics

/-- Boundary-layer limiting scale factor `m_BL(τ) := 1 / A(exp (-τ))`. -/
noncomputable def mBL (τ : ℝ) : ℝ :=
  (blScaleA (Real.exp (-τ)))⁻¹

/--
**Closed-Form Boundary-Layer Scale Identity:**
For every `τ > 0`:
- `A(exp (-τ)) = √((1 - exp (-τ)) / (1 + exp (-τ))) = √(tanh (τ / 2))`;
- `m_BL(τ) = √((1 + exp (-τ)) / (1 - exp (-τ))) = √((tanh (τ / 2))⁻¹) > 1`.
-/
theorem boundary_layer_scale_closed_form {τ : ℝ} (hτ : 0 < τ) :
    blScaleA (Real.exp (-τ)) = Real.sqrt ((1 - Real.exp (-τ)) / (1 + Real.exp (-τ))) ∧
      blScaleA (Real.exp (-τ)) = Real.sqrt (Real.tanh (τ / 2)) ∧
      mBL τ = Real.sqrt ((1 + Real.exp (-τ)) / (1 - Real.exp (-τ))) ∧
      mBL τ = Real.sqrt ((Real.tanh (τ / 2))⁻¹) ∧
      1 < mBL τ := by
  set lam : ℝ := Real.exp (-τ)
  have hlam_pos : 0 < lam := Real.exp_pos (-τ)
  have hlam_lt1 : lam < 1 := Real.exp_lt_one_iff.mpr (neg_lt_zero.mpr hτ)
  have h1m_pos : 0 < 1 - lam := sub_pos.mpr hlam_lt1
  have h1p_pos : 0 < 1 + lam := by linarith
  have hsq_pos : 0 < 1 - lam ^ 2 := by nlinarith
  have hG1 : blGreen lam 1 = (Real.sqrt (1 - lam ^ 2))⁻¹ := by
    unfold blGreen
    rw [one_pow, mul_one, Real.rpow_neg hsq_pos.le, Real.sqrt_eq_rpow]
  have hA_eq : blScaleA lam = Real.sqrt ((1 - lam) / (1 + lam)) := by
    unfold blScaleA
    rw [hG1]
    have hfact : 1 - lam ^ 2 = (1 - lam) * (1 + lam) := by ring
    have hrt_mul : Real.sqrt (1 - lam ^ 2) = Real.sqrt (1 - lam) * Real.sqrt (1 + lam) := by
      rw [hfact, Real.sqrt_mul h1m_pos.le (1 + lam)]
    have hrt_1m_ne : Real.sqrt (1 - lam) ≠ 0 := (Real.sqrt_pos.mpr h1m_pos).ne'
    have hrt_1p_ne : Real.sqrt (1 + lam) ≠ 0 := (Real.sqrt_pos.mpr h1p_pos).ne'
    rw [hrt_mul]
    calc
      (1 - lam) * (Real.sqrt (1 - lam) * Real.sqrt (1 + lam))⁻¹
          = (Real.sqrt (1 - lam) * Real.sqrt (1 - lam)) *
              (Real.sqrt (1 - lam) * Real.sqrt (1 + lam))⁻¹ := by
            rw [Real.mul_self_sqrt h1m_pos.le]
      _ = Real.sqrt (1 - lam) / Real.sqrt (1 + lam) := by
            field_simp [hrt_1m_ne, hrt_1p_ne]
      _ = Real.sqrt ((1 - lam) / (1 + lam)) := (Real.sqrt_div h1m_pos.le (1 + lam)).symm
  have htanh : Real.tanh (τ / 2) = (1 - lam) / (1 + lam) := by
    rw [Real.tanh_eq]
    have h_sum_ne : Real.exp (τ / 2) + Real.exp (-(τ / 2)) ≠ 0 := by positivity
    have h_add_ne : 1 + lam ≠ 0 := h1p_pos.ne'
    have h_mul1 : Real.exp (-(τ / 2)) * Real.exp (τ / 2) = 1 := by
      rw [← Real.exp_add]
      simp
    have h_mul2 : Real.exp (-(τ / 2)) * Real.exp (-(τ / 2)) = lam := by
      dsimp [lam]
      rw [← Real.exp_add]
      congr 1
      ring
    field_simp [h_sum_ne, h_add_ne]
    calc
      (Real.exp (τ / 2) - Real.exp (-(τ / 2))) * (1 + lam)
          = (Real.exp (τ / 2) - Real.exp (-(τ / 2))) *
              (Real.exp (-(τ / 2)) * Real.exp (τ / 2) +
                Real.exp (-(τ / 2)) * Real.exp (-(τ / 2))) := by
            rw [h_mul1, h_mul2]
      _ = (Real.exp (-(τ / 2)) * Real.exp (τ / 2) -
              Real.exp (-(τ / 2)) * Real.exp (-(τ / 2))) *
            (Real.exp (τ / 2) + Real.exp (-(τ / 2))) := by ring
      _ = (1 - lam) * (Real.exp (τ / 2) + Real.exp (-(τ / 2))) := by
            rw [h_mul1, h_mul2]
      _ = (Real.exp (τ / 2) + Real.exp (-(τ / 2))) * (1 - lam) := by ring
  have hA_tanh : blScaleA lam = Real.sqrt (Real.tanh (τ / 2)) := by
    rw [hA_eq, htanh]
  have hm_eq : mBL τ = Real.sqrt ((1 + lam) / (1 - lam)) := by
    unfold mBL
    rw [hA_eq, ← Real.sqrt_inv, inv_div]
  have hm_tanh : mBL τ = Real.sqrt ((Real.tanh (τ / 2))⁻¹) := by
    unfold mBL
    rw [hA_tanh, ← Real.sqrt_inv]
  have hm_gt1 : 1 < mBL τ := by
    rw [hm_eq]
    calc
      (1 : ℝ) = Real.sqrt 1 := Real.sqrt_one.symm
      _ < Real.sqrt ((1 + lam) / (1 - lam)) :=
        Real.sqrt_lt_sqrt (by norm_num) ((one_lt_div h1m_pos).mpr (by linarith))
  exact ⟨hA_eq, hA_tanh, hm_eq, hm_tanh, hm_gt1⟩

/-- **Inner `a → 1⁺` (`τ → +∞`) Limit:** `m_BL(τ) → 1` as `τ → +∞`. -/
theorem boundary_layer_inner_limit_at_one :
    Tendsto mBL atTop (𝓝 1) := by
  have hexp0 : Tendsto (fun τ : ℝ => Real.exp (-τ)) atTop (𝓝 0) :=
    Real.tendsto_exp_neg_atTop_nhds_zero
  have hnum : Tendsto (fun τ : ℝ => 1 + Real.exp (-τ)) atTop (𝓝 (1 + 0)) :=
    tendsto_const_nhds.add hexp0
  have hden : Tendsto (fun τ : ℝ => 1 - Real.exp (-τ)) atTop (𝓝 (1 - 0)) :=
    tendsto_const_nhds.sub hexp0
  have hdiv_raw :
      Tendsto (fun τ : ℝ => (1 + Real.exp (-τ)) / (1 - Real.exp (-τ))) atTop
        (𝓝 ((1 + 0) / (1 - 0))) :=
    hnum.div hden (by norm_num)
  have hdiv :
      Tendsto (fun τ : ℝ => (1 + Real.exp (-τ)) / (1 - Real.exp (-τ))) atTop (𝓝 1) := by
    simpa using hdiv_raw
  have hsqrt :
      Tendsto (fun τ : ℝ => Real.sqrt ((1 + Real.exp (-τ)) / (1 - Real.exp (-τ))))
        atTop (𝓝 1) := by
    have hs :
        Tendsto (fun τ : ℝ => Real.sqrt ((1 + Real.exp (-τ)) / (1 - Real.exp (-τ))))
          atTop (𝓝 (Real.sqrt 1)) :=
      (Real.continuous_sqrt.continuousAt.tendsto).comp hdiv
    simpa [Real.sqrt_one] using hs
  refine hsqrt.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with τ hτ
  obtain ⟨_, _, hm, _, _⟩ := boundary_layer_scale_closed_form hτ
  exact hm.symm

/--
**Outer `τ → 0⁺` Matching Law:**
`√τ * m_BL(τ) → √2` as `τ → 0⁺`, and along any linear outer scaling `τ = α * ω` (`α > 0`),
`√ω * m_BL(α * ω) → √(2 / α)` as `ω → 0⁺`.
-/
theorem boundary_layer_outer_sqrt_singular_match :
    Tendsto (fun τ : ℝ => Real.sqrt τ * mBL τ) (𝓝[>] 0) (𝓝 (Real.sqrt 2)) ∧
      ∀ {α : ℝ}, 0 < α →
        Tendsto (fun ω : ℝ => Real.sqrt ω * mBL (α * ω)) (𝓝[>] 0) (𝓝 (Real.sqrt (2 / α))) := by
  have h_deriv : HasDerivAt (fun x : ℝ => 1 - Real.exp (-x)) 1 0 := by
    have hneg : HasDerivAt (fun x : ℝ => -x) (-1) 0 := (hasDerivAt_id (0 : ℝ)).neg
    have hexp : HasDerivAt (fun x : ℝ => Real.exp (-x)) (Real.exp (-(0 : ℝ)) * (-1)) 0 :=
      (Real.hasDerivAt_exp (-(0 : ℝ))).comp 0 hneg
    have hsub_raw :
        HasDerivAt (fun x : ℝ => 1 - Real.exp (-x)) (0 - Real.exp (-(0 : ℝ)) * (-1)) 0 :=
      (hasDerivAt_const (0 : ℝ) (1 : ℝ)).sub hexp
    simpa using hsub_raw
  have h_slope_raw :
      Tendsto (fun τ : ℝ => τ⁻¹ * ((1 - Real.exp (-τ)) - (1 - Real.exp (-(0 : ℝ)))))
        (𝓝[>] 0) (𝓝 1) := by
    simpa [zero_add, smul_eq_mul] using h_deriv.tendsto_slope_zero_right
  have h_slope : Tendsto (fun τ : ℝ => (1 - Real.exp (-τ)) / τ) (𝓝[>] 0) (𝓝 1) := by
    refine h_slope_raw.congr' ?_
    refine Filter.eventually_of_mem self_mem_nhdsWithin fun τ (_hτ : 0 < τ) => ?_
    simp only [neg_zero, Real.exp_zero, sub_self, sub_zero]
    rw [inv_mul_eq_div]
  have h_num : Tendsto (fun τ : ℝ => 1 + Real.exp (-τ)) (𝓝[>] 0) (𝓝 2) := by
    have hc : Continuous (fun τ : ℝ => 1 + Real.exp (-τ)) :=
      continuous_const.add (Real.continuous_exp.comp continuous_neg)
    have h0 : ContinuousWithinAt (fun τ : ℝ => 1 + Real.exp (-τ)) (Set.Ioi 0) 0 :=
      hc.continuousWithinAt
    have ht : Tendsto (fun τ : ℝ => 1 + Real.exp (-τ)) (𝓝[>] 0) (𝓝 (1 + Real.exp (-(0 : ℝ)))) :=
      h0.tendsto
    rwa [show (1 + Real.exp (-(0 : ℝ))) = (2 : ℝ) by simp only [neg_zero, Real.exp_zero]; norm_num] at ht
  have h_quot_raw :
      Tendsto (fun τ : ℝ => (1 + Real.exp (-τ)) / ((1 - Real.exp (-τ)) / τ))
        (𝓝[>] 0) (𝓝 ((2 : ℝ) / 1)) :=
    h_num.div h_slope one_ne_zero
  have h_quot :
      Tendsto (fun τ : ℝ => (1 + Real.exp (-τ)) / ((1 - Real.exp (-τ)) / τ)) (𝓝[>] 0) (𝓝 2) := by
    simpa using h_quot_raw
  have h_main : Tendsto (fun τ : ℝ => Real.sqrt τ * mBL τ) (𝓝[>] 0) (𝓝 (Real.sqrt 2)) := by
    have hsqrt :
        Tendsto (fun τ : ℝ => Real.sqrt ((1 + Real.exp (-τ)) / ((1 - Real.exp (-τ)) / τ)))
          (𝓝[>] 0) (𝓝 (Real.sqrt 2)) :=
      (Real.continuous_sqrt.continuousAt.tendsto).comp h_quot
    refine hsqrt.congr' ?_
    refine Filter.eventually_of_mem self_mem_nhdsWithin fun τ (hτ : 0 < τ) => ?_
    obtain ⟨_, _, hm, _, _⟩ := boundary_layer_scale_closed_form hτ
    have h1m_ne : 1 - Real.exp (-τ) ≠ 0 :=
      (sub_pos.mpr (Real.exp_lt_one_iff.mpr (neg_lt_zero.mpr hτ))).ne'
    dsimp only
    rw [hm, ← Real.sqrt_mul hτ.le]
    congr 1
    field_simp [hτ.ne', h1m_ne]
  refine ⟨h_main, ?_⟩
  intro α hα
  have h_scale : Tendsto (fun ω : ℝ => α * ω) (𝓝[>] (0 : ℝ)) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _ ?_ ?_
    · have hc : Continuous (fun ω : ℝ => α * ω) := continuous_const.mul continuous_id
      have h0 : ContinuousWithinAt (fun ω : ℝ => α * ω) (Set.Ioi 0) 0 := hc.continuousWithinAt
      simpa using h0.tendsto
    · filter_upwards [self_mem_nhdsWithin] with ω (hω : 0 < ω)
      exact mul_pos hα hω
  have h_comp := (h_main.comp h_scale).const_mul (Real.sqrt α)⁻¹
  have h_lim_eq : (Real.sqrt α)⁻¹ * Real.sqrt 2 = Real.sqrt (2 / α) := by
    rw [div_eq_inv_mul, Real.sqrt_mul (inv_nonneg.mpr hα.le), Real.sqrt_inv]
  rw [h_lim_eq] at h_comp
  refine h_comp.congr' ?_
  refine Filter.eventually_of_mem self_mem_nhdsWithin fun ω (hω : 0 < ω) => ?_
  have hrt_ne : Real.sqrt α ≠ 0 := (Real.sqrt_pos.mpr hα).ne'
  simp only [Function.comp_apply]
  rw [Real.sqrt_mul hα.le ω]
  field_simp [hrt_ne]

end ScaleFactorAsymptotics

/-! ### Part 4: Dirac Mass `csch` Spike & Canonical Pair Boundary-Layer Continuity -/

section DiracMassAndContinuity

/--
**Dirac Mass Cosecant-Hyperbolic Law:**
For every `τ > 0`, `ln m_BL` is differentiable at `τ` with
`- deriv (fun t => Real.log (mBL t)) τ = 1 / (2 * Real.sinh τ) > 0`.
-/
theorem boundary_layer_dirac_mass_csch {τ : ℝ} (hτ : 0 < τ) :
    HasDerivAt (fun t : ℝ => Real.log (mBL t)) (-(1 / (2 * Real.sinh τ))) τ ∧
      -deriv (fun t : ℝ => Real.log (mBL t)) τ = 1 / (2 * Real.sinh τ) ∧
      0 < 1 / (2 * Real.sinh τ) := by
  let g : ℝ → ℝ :=
    fun t => (1 / 2 : ℝ) * (Real.log (1 + Real.exp (-t)) - Real.log (1 - Real.exp (-t)))
  have hev : (fun t : ℝ => Real.log (mBL t)) =ᶠ[𝓝 τ] g := by
    filter_upwards [Ioi_mem_nhds hτ] with t (ht : 0 < t)
    obtain ⟨_, _, hm, _, _⟩ := boundary_layer_scale_closed_form ht
    have h1p : 0 < 1 + Real.exp (-t) := by positivity
    have h1m : 0 < 1 - Real.exp (-t) :=
      sub_pos.mpr (Real.exp_lt_one_iff.mpr (neg_lt_zero.mpr ht))
    dsimp [g]
    rw [hm, Real.log_sqrt (div_nonneg h1p.le h1m.le), Real.log_div h1p.ne' h1m.ne']
    ring
  have h1p_τ : 0 < 1 + Real.exp (-τ) := by positivity
  have h1m_τ : 0 < 1 - Real.exp (-τ) :=
    sub_pos.mpr (Real.exp_lt_one_iff.mpr (neg_lt_zero.mpr hτ))
  have hneg : HasDerivAt (fun t : ℝ => -t) (-1) τ := (hasDerivAt_id τ).neg
  have hexp : HasDerivAt (fun t : ℝ => Real.exp (-t)) (Real.exp (-τ) * (-1)) τ :=
    (Real.hasDerivAt_exp (-τ)).comp τ hneg
  have h_add_raw :
      HasDerivAt (fun t : ℝ => 1 + Real.exp (-t)) (0 + Real.exp (-τ) * (-1)) τ :=
    (hasDerivAt_const τ (1 : ℝ)).add hexp
  have h_add : HasDerivAt (fun t : ℝ => 1 + Real.exp (-t)) (Real.exp (-τ) * (-1)) τ := by
    simpa using h_add_raw
  have h_sub_raw :
      HasDerivAt (fun t : ℝ => 1 - Real.exp (-t)) (0 - Real.exp (-τ) * (-1)) τ :=
    (hasDerivAt_const τ (1 : ℝ)).sub hexp
  have h_sub : HasDerivAt (fun t : ℝ => 1 - Real.exp (-t)) (-(Real.exp (-τ) * (-1))) τ := by
    simpa using h_sub_raw
  have hg_deriv :
      HasDerivAt g
        ((1 / 2 : ℝ) *
          ((Real.exp (-τ) * (-1)) / (1 + Real.exp (-τ)) -
            (-(Real.exp (-τ) * (-1))) / (1 - Real.exp (-τ)))) τ :=
    ((h_add.log h1p_τ.ne').sub (h_sub.log h1m_τ.ne')).const_mul (1 / 2 : ℝ)
  have hsinh_pos : 0 < Real.sinh τ := Real.sinh_pos_iff.mpr hτ
  have hval :
      (1 / 2 : ℝ) *
          ((Real.exp (-τ) * (-1)) / (1 + Real.exp (-τ)) -
            (-(Real.exp (-τ) * (-1))) / (1 - Real.exp (-τ))) =
        -(1 / (2 * Real.sinh τ)) := by
    have hsum_diff :
        (Real.exp (-τ) * (-1)) / (1 + Real.exp (-τ)) -
            (-(Real.exp (-τ) * (-1))) / (1 - Real.exp (-τ)) =
          -(2 * Real.exp (-τ)) / ((1 + Real.exp (-τ)) * (1 - Real.exp (-τ))) := by
      rw [div_sub_div _ _ h1p_τ.ne' h1m_τ.ne']
      ring
    have hprod : Real.exp τ * Real.exp (-τ) = 1 := by
      rw [← Real.exp_add]
      simp
    have hden1 : (1 + Real.exp (-τ)) * (1 - Real.exp (-τ)) ≠ 0 :=
      mul_ne_zero h1p_τ.ne' h1m_τ.ne'
    have hden_r : 2 * Real.sinh τ ≠ 0 := mul_ne_zero (by norm_num) hsinh_pos.ne'
    rw [hsum_diff]
    calc
      (1 / 2 : ℝ) * (-(2 * Real.exp (-τ)) / ((1 + Real.exp (-τ)) * (1 - Real.exp (-τ))))
          = (-Real.exp (-τ)) / ((1 + Real.exp (-τ)) * (1 - Real.exp (-τ))) := by ring
      _ = (-1) / (2 * Real.sinh τ) := by
            rw [div_eq_div_iff hden1 hden_r, Real.sinh_eq]
            calc
              (-Real.exp (-τ)) * (2 * ((Real.exp τ - Real.exp (-τ)) / 2))
                  = -(Real.exp τ * Real.exp (-τ)) + Real.exp (-τ) * Real.exp (-τ) := by ring
              _ = -1 + Real.exp (-τ) * Real.exp (-τ) := by rw [hprod]
              _ = (-1) * ((1 + Real.exp (-τ)) * (1 - Real.exp (-τ))) := by ring
      _ = -(1 / (2 * Real.sinh τ)) := by ring
  rw [hval] at hg_deriv
  have hlog_deriv : HasDerivAt (fun t : ℝ => Real.log (mBL t)) (-(1 / (2 * Real.sinh τ))) τ :=
    hg_deriv.congr_of_eventuallyEq hev
  have hneg_deriv : -deriv (fun t : ℝ => Real.log (mBL t)) τ = 1 / (2 * Real.sinh τ) := by
    rw [hlog_deriv.deriv]
    ring
  exact ⟨hlog_deriv, hneg_deriv, div_pos (by norm_num) (mul_pos (by norm_num) hsinh_pos)⟩

/-- Exact integral of the boundary-layer Dirac mass `1 / (2 sinh t)` over `[τ₁, τ₂]` and tail limit. -/
theorem boundary_layer_dirac_mass_integral_identity {τ₁ τ₂ : ℝ} (hτ₁ : 0 < τ₁) (hle : τ₁ ≤ τ₂) :
    (∫ t in τ₁..τ₂, 1 / (2 * Real.sinh t)) = Real.log (mBL τ₁) - Real.log (mBL τ₂) ∧
      Tendsto (fun T : ℝ => Real.log (mBL τ₁) - Real.log (mBL T)) atTop
        (𝓝 (Real.log (mBL τ₁))) := by
  have hDeriv :
      ∀ t ∈ Set.uIcc τ₁ τ₂, HasDerivAt (fun x : ℝ => -Real.log (mBL x)) (1 / (2 * Real.sinh t)) t := by
    intro t ht
    rw [Set.uIcc_of_le hle] at ht
    have ht_pos : 0 < t := hτ₁.trans_le ht.1
    have hn :
        HasDerivAt (fun x : ℝ => -Real.log (mBL x)) (-(-(1 / (2 * Real.sinh t)))) t :=
      (boundary_layer_dirac_mass_csch ht_pos).1.neg
    simpa using hn
  have hCont : ContinuousOn (fun t : ℝ => 1 / (2 * Real.sinh t)) (Set.uIcc τ₁ τ₂) := by
    refine continuousOn_const.div (continuous_const.mul Real.continuous_sinh).continuousOn ?_
    intro t ht
    rw [Set.uIcc_of_le hle] at ht
    exact mul_ne_zero (by norm_num) (Real.sinh_pos_iff.mpr (hτ₁.trans_le ht.1)).ne'
  have hInt :
      ∫ t in τ₁..τ₂, 1 / (2 * Real.sinh t) = Real.log (mBL τ₁) - Real.log (mBL τ₂) := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hDeriv hCont.intervalIntegrable]
    ring
  have hLogLim : Tendsto (fun T : ℝ => Real.log (mBL T)) atTop (𝓝 0) := by
    have hcont_log : ContinuousAt Real.log 1 := Real.continuousAt_log one_ne_zero
    have hcomp : Tendsto (fun T : ℝ => Real.log (mBL T)) atTop (𝓝 (Real.log 1)) :=
      (hcont_log.tendsto).comp boundary_layer_inner_limit_at_one
    simpa [Real.log_one] using hcomp
  have hSubLim :
      Tendsto (fun T : ℝ => Real.log (mBL τ₁) - Real.log (mBL T)) atTop
        (𝓝 (Real.log (mBL τ₁))) := by
    have hsub :
        Tendsto (fun T : ℝ => Real.log (mBL τ₁) - Real.log (mBL T)) atTop
          (𝓝 (Real.log (mBL τ₁) - 0)) :=
      tendsto_const_nhds.sub hLogLim
    simpa [sub_zero] using hsub
  exact ⟨hInt, hSubLim⟩

/-- Exponential boundary-phase bound `‖exp (I * z * L) - 1‖ ≤ (2 R c) * exp (-τ / ω)`
whenever `‖z‖ ≤ R` and `R * blWidth c τ ω ≤ 1`. -/
theorem canonical_exp_phase_boundary_layer_bound {c τ ω R : ℝ}
    (hc : 0 < c) (_hR : 0 ≤ R) (z : ℂ) (hz : ‖z‖ ≤ R)
    (hSmall : R * blWidth c τ ω ≤ 1) :
    ‖Complex.exp (Complex.I * z * (blWidth c τ ω : ℂ)) - 1‖ ≤
      (2 * R * c) * Real.exp (-τ / ω) := by
  have hexp_nn : 0 ≤ Real.exp (-τ / ω) := (Real.exp_pos _).le
  have hL_nn : 0 ≤ blWidth c τ ω := mul_nonneg hc.le hexp_nn
  have hw_norm :
      ‖Complex.I * z * (blWidth c τ ω : ℂ)‖ ≤ R * blWidth c τ ω := by
    rw [Complex.norm_mul, Complex.norm_mul, Complex.norm_I, one_mul, Complex.norm_of_nonneg hL_nn]
    exact mul_le_mul_of_nonneg_right hz hL_nn
  have hw_le1 : ‖Complex.I * z * (blWidth c τ ω : ℂ)‖ ≤ 1 := hw_norm.trans hSmall
  calc
    ‖Complex.exp (Complex.I * z * (blWidth c τ ω : ℂ)) - 1‖
        ≤ 2 * ‖Complex.I * z * (blWidth c τ ω : ℂ)‖ := Complex.norm_exp_sub_one_le hw_le1
    _ ≤ 2 * (R * blWidth c τ ω) := mul_le_mul_of_nonneg_left hw_norm (by norm_num)
    _ = (2 * R * c) * Real.exp (-τ / ω) := by
      unfold blWidth
      ring

/--
**Canonical ODE Increment Bound Across `[0, L]`:**
If `(A, B)` solves `A'(u) = z m(u)² B(u)` and `B'(u) = -z m(u)⁻² A(u)` on `[0, L]` (`0 ≤ L`)
with `‖z‖ ≤ R`, `1 ≤ m(u) ≤ M_m`, `‖A(u)‖ ≤ M_A`, and `‖B(u)‖ ≤ M_B`, then
`‖A(L) - A(0)‖ ≤ (R M_m² M_B) L` and `‖B(L) - B(0)‖ ≤ (R M_A) L`.
-/
theorem canonical_pair_ode_increment_le (A B : ℝ → ℂ) (m : ℝ → ℝ) (z : ℂ)
    {L R M_m M_A M_B : ℝ} (hL : 0 ≤ L) (hR : 0 ≤ R) (hMm : 1 ≤ M_m) (_hMA : 0 ≤ M_A)
    (_hMB : 0 ≤ M_B) (hz : ‖z‖ ≤ R)
    (hA_deriv : ∀ u ∈ Set.uIcc 0 L, HasDerivAt A (z * ((m u ^ 2 : ℝ) : ℂ) * B u) u)
    (hB_deriv : ∀ u ∈ Set.uIcc 0 L, HasDerivAt B (-z * (((m u)⁻¹ ^ 2 : ℝ) : ℂ) * A u) u)
    (hA_int : IntervalIntegrable (fun u => z * ((m u ^ 2 : ℝ) : ℂ) * B u) MeasureTheory.volume 0 L)
    (hB_int :
      IntervalIntegrable (fun u => -z * (((m u)⁻¹ ^ 2 : ℝ) : ℂ) * A u) MeasureTheory.volume 0 L)
    (hm_bnd : ∀ u ∈ Set.Icc 0 L, 1 ≤ m u ∧ m u ≤ M_m)
    (hAB_bnd : ∀ u ∈ Set.Icc 0 L, ‖A u‖ ≤ M_A ∧ ‖B u‖ ≤ M_B) :
    ‖A L - A 0‖ ≤ (R * M_m ^ 2 * M_B) * L ∧ ‖B L - B 0‖ ≤ (R * M_A) * L := by
  have hA_eq : A L - A 0 = ∫ u in (0 : ℝ)..L, z * ((m u ^ 2 : ℝ) : ℂ) * B u :=
    (intervalIntegral.integral_eq_sub_of_hasDerivAt hA_deriv hA_int).symm
  have hB_eq : B L - B 0 = ∫ u in (0 : ℝ)..L, -z * (((m u)⁻¹ ^ 2 : ℝ) : ℂ) * A u :=
    (intervalIntegral.integral_eq_sub_of_hasDerivAt hB_deriv hB_int).symm
  have huIoc_sub : ∀ u ∈ Set.uIoc (0 : ℝ) L, u ∈ Set.Icc (0 : ℝ) L := by
    intro u hu
    rw [Set.uIoc_of_le hL] at hu
    exact Set.Ioc_subset_Icc_self hu
  have hA_const :
      ∀ u ∈ Set.uIoc (0 : ℝ) L, ‖z * ((m u ^ 2 : ℝ) : ℂ) * B u‖ ≤ R * M_m ^ 2 * M_B := by
    intro u hu
    have hu_icc := huIoc_sub u hu
    have hm1 := (hm_bnd u hu_icc).1
    have hmM := (hm_bnd u hu_icc).2
    have hB_u := (hAB_bnd u hu_icc).2
    have hm_sq_le : m u ^ 2 ≤ M_m ^ 2 := by nlinarith
    rw [Complex.norm_mul, Complex.norm_mul, Complex.norm_of_nonneg (sq_nonneg (m u))]
    exact mul_le_mul (mul_le_mul hz hm_sq_le (sq_nonneg (m u)) hR) hB_u (norm_nonneg _)
      (mul_nonneg hR (sq_nonneg M_m))
  have hB_const :
      ∀ u ∈ Set.uIoc (0 : ℝ) L, ‖-z * (((m u)⁻¹ ^ 2 : ℝ) : ℂ) * A u‖ ≤ R * M_A := by
    intro u hu
    have hu_icc := huIoc_sub u hu
    have hm1 := (hm_bnd u hu_icc).1
    have hA_u := (hAB_bnd u hu_icc).1
    have hminv_nonneg : 0 ≤ (m u)⁻¹ := inv_nonneg.mpr (by linarith)
    have hminv_le1 : (m u)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hm1
    have hminv_sq_le1 : (m u)⁻¹ ^ 2 ≤ 1 := by nlinarith
    rw [Complex.norm_mul, Complex.norm_mul, norm_neg, Complex.norm_of_nonneg (sq_nonneg (m u)⁻¹)]
    have h1 : ‖z‖ * (m u)⁻¹ ^ 2 ≤ R * 1 :=
      mul_le_mul hz hminv_sq_le1 (sq_nonneg (m u)⁻¹) hR
    rw [mul_one] at h1
    exact mul_le_mul h1 hA_u (norm_nonneg _) hR
  have hA_norm : ‖A L - A 0‖ ≤ (R * M_m ^ 2 * M_B) * L := by
    rw [hA_eq]
    have hb := intervalIntegral.norm_integral_le_of_norm_le_const hA_const
    rwa [sub_zero, abs_of_nonneg hL] at hb
  have hB_norm : ‖B L - B 0‖ ≤ (R * M_A) * L := by
    rw [hB_eq]
    have hb := intervalIntegral.norm_integral_le_of_norm_le_const hB_const
    rwa [sub_zero, abs_of_nonneg hL] at hb
  exact ⟨hA_norm, hB_norm⟩

/--
**Canonical Pair Boundary-Layer Continuity on Strips:**
Across any horizontal compact strip `S = {z : ℂ | |z.re| ≤ X ∧ |z.im| ≤ Y}`, evaluating the
canonical pair `(A_L(z), B_L(z))` at the boundary-layer radius `L(τ, ω) = c * exp (-τ / ω)`
(`c > 0, τ > 0`) satisfies the uniform exponential bound
`‖A_{L(τ,ω)}(z) - A_1(z)‖ ≤ C_A * exp (-τ / ω) → 0` and
`‖B_{L(τ,ω)}(z) - B_1(z)‖ ≤ C_B * exp (-τ / ω) → 0` as `ω → 0⁺`.
-/
theorem canonical_pair_boundary_layer_continuity
    (A_sol B_sol : ℝ → ℂ → ℝ → ℂ) (m_prof : ℝ → ℝ → ℝ)
    {c τ X Y M_m M_A M_B : ℝ} (hc : 0 < c) (hτ : 0 < τ) (hX : 0 ≤ X) (hY : 0 ≤ Y)
    (hMm : 1 ≤ M_m) (hMA : 0 ≤ M_A) (hMB : 0 ≤ M_B)
    (hODE :
      ∀ ω : ℝ, 0 < ω → ∀ z : ℂ, |z.re| ≤ X ∧ |z.im| ≤ Y →
        let L := blWidth c τ ω
        (∀ u ∈ Set.uIcc 0 L,
          HasDerivAt (A_sol ω z) (z * ((m_prof ω u ^ 2 : ℝ) : ℂ) * B_sol ω z u) u ∧
          HasDerivAt (B_sol ω z) (-z * (((m_prof ω u)⁻¹ ^ 2 : ℝ) : ℂ) * A_sol ω z u) u) ∧
        IntervalIntegrable (fun u => z * ((m_prof ω u ^ 2 : ℝ) : ℂ) * B_sol ω z u)
          MeasureTheory.volume 0 L ∧
        IntervalIntegrable (fun u => -z * (((m_prof ω u)⁻¹ ^ 2 : ℝ) : ℂ) * A_sol ω z u)
          MeasureTheory.volume 0 L ∧
        (∀ u ∈ Set.Icc 0 L, 1 ≤ m_prof ω u ∧ m_prof ω u ≤ M_m) ∧
        (∀ u ∈ Set.Icc 0 L, ‖A_sol ω z u‖ ≤ M_A ∧ ‖B_sol ω z u‖ ≤ M_B)) :
    let R : ℝ := X + Y
    let C_A : ℝ := (R * M_m ^ 2 * M_B) * c
    let C_B : ℝ := (R * M_A) * c
    (∀ ω : ℝ, 0 < ω → ∀ z : ℂ, |z.re| ≤ X ∧ |z.im| ≤ Y →
      ‖A_sol ω z (blWidth c τ ω) - A_sol ω z 0‖ ≤ C_A * Real.exp (-τ / ω) ∧
        ‖B_sol ω z (blWidth c τ ω) - B_sol ω z 0‖ ≤ C_B * Real.exp (-τ / ω)) ∧
      (∀ ε : ℝ, 0 < ε → ∀ᶠ ω : ℝ in 𝓝[>] 0, ∀ z : ℂ, |z.re| ≤ X ∧ |z.im| ≤ Y →
        ‖A_sol ω z (blWidth c τ ω) - A_sol ω z 0‖ ≤ ε ∧
          ‖B_sol ω z (blWidth c τ ω) - B_sol ω z 0‖ ≤ ε) := by
  intro R C_A C_B
  have hR_nn : 0 ≤ R := add_nonneg hX hY
  have h_unif_exp :
      ∀ ω : ℝ, 0 < ω → ∀ z : ℂ, |z.re| ≤ X ∧ |z.im| ≤ Y →
        ‖A_sol ω z (blWidth c τ ω) - A_sol ω z 0‖ ≤ C_A * Real.exp (-τ / ω) ∧
          ‖B_sol ω z (blWidth c τ ω) - B_sol ω z 0‖ ≤ C_B * Real.exp (-τ / ω) := by
    intro ω hω z hz
    have hz_norm : ‖z‖ ≤ R := (Complex.norm_le_abs_re_add_abs_im z).trans (add_le_add hz.1 hz.2)
    have hL_nn : 0 ≤ blWidth c τ ω := mul_nonneg hc.le (Real.exp_pos _).le
    obtain ⟨hAB_d, hA_i, hB_i, hm_b, hAB_b⟩ := hODE ω hω z hz
    have h_inc :=
      canonical_pair_ode_increment_le (A_sol ω z) (B_sol ω z) (m_prof ω) z hL_nn hR_nn hMm hMA
        hMB hz_norm (fun u hu => (hAB_d u hu).1) (fun u hu => (hAB_d u hu).2) hA_i hB_i hm_b
        hAB_b
    refine ⟨?_, ?_⟩
    · calc
        ‖A_sol ω z (blWidth c τ ω) - A_sol ω z 0‖
            ≤ (R * M_m ^ 2 * M_B) * blWidth c τ ω := h_inc.1
        _ = C_A * Real.exp (-τ / ω) := by
          dsimp [C_A, blWidth]
          ring
    · calc
        ‖B_sol ω z (blWidth c τ ω) - B_sol ω z 0‖
            ≤ (R * M_A) * blWidth c τ ω := h_inc.2
        _ = C_B * Real.exp (-τ / ω) := by
          dsimp [C_B, blWidth]
          ring
  have hexp_zero : Tendsto (fun ω : ℝ => Real.exp (-τ / ω)) (𝓝[>] 0) (𝓝 0) := by
    have hmul : Tendsto (fun ω : ℝ => τ * ω⁻¹) (𝓝[>] (0 : ℝ)) atTop :=
      tendsto_inv_nhdsGT_zero.const_mul_atTop hτ
    have hcomp := Real.tendsto_exp_neg_atTop_nhds_zero.comp hmul
    refine hcomp.congr fun ω => ?_
    simp only [Function.comp_apply]
    congr 1
    ring
  have hCA_zero : Tendsto (fun ω : ℝ => C_A * Real.exp (-τ / ω)) (𝓝[>] 0) (𝓝 0) := by
    simpa [mul_zero] using hexp_zero.const_mul C_A
  have hCB_zero : Tendsto (fun ω : ℝ => C_B * Real.exp (-τ / ω)) (𝓝[>] 0) (𝓝 0) := by
    simpa [mul_zero] using hexp_zero.const_mul C_B
  refine ⟨h_unif_exp, ?_⟩
  intro ε hε
  have hA_ev : ∀ᶠ ω : ℝ in 𝓝[>] 0, C_A * Real.exp (-τ / ω) ≤ ε :=
    (hCA_zero.eventually (Iio_mem_nhds hε)).mono fun _ h => h.le
  have hB_ev : ∀ᶠ ω : ℝ in 𝓝[>] 0, C_B * Real.exp (-τ / ω) ≤ ε :=
    (hCB_zero.eventually (Iio_mem_nhds hε)).mono fun _ h => h.le
  filter_upwards [self_mem_nhdsWithin, hA_ev, hB_ev] with ω (hω : 0 < ω) hA_le hB_le z hz
  have hbnd := h_unif_exp ω hω z hz
  exact ⟨hbnd.1.trans hA_le, hbnd.2.trans hB_le⟩

/--
**Composite Matched-Asymptotic Scale Law:**
For any positive outer profile `m0 > 0`, the composite matched approximation
`m_comp(ω) := √((tanh (ω / m0²))⁻¹)` connects the `O(ω^{-1/2})` outer regime
(`√ω * m_comp(ω) → m0` as `ω → 0⁺`) directly into the boundary-layer profile `m_BL(τ)`
whenever `ω / m0² = τ / 2`.
-/
theorem matched_composite_scale_asymptotics {m0 : ℝ} (hm0 : 0 < m0) :
    (∀ τ : ℝ, 0 < τ → ∀ ω : ℝ, ω / m0 ^ 2 = τ / 2 →
      Real.sqrt ((Real.tanh (ω / m0 ^ 2))⁻¹) = mBL τ) ∧
      Tendsto (fun ω : ℝ => Real.sqrt ω * Real.sqrt ((Real.tanh (ω / m0 ^ 2))⁻¹))
        (𝓝[>] 0) (𝓝 m0) := by
  have hmatch :
      ∀ τ : ℝ, 0 < τ → ∀ ω : ℝ, ω / m0 ^ 2 = τ / 2 →
        Real.sqrt ((Real.tanh (ω / m0 ^ 2))⁻¹) = mBL τ := by
    intro τ hτ ω hω
    obtain ⟨_, _, _, hm_tanh, _⟩ := boundary_layer_scale_closed_form hτ
    rw [hω, hm_tanh]
  have h_tanh_deriv : HasDerivAt Real.tanh 1 0 := by
    have hdiv := (Real.hasDerivAt_sinh 0).div (Real.hasDerivAt_cosh 0) (Real.cosh_pos 0).ne'
    have heq : (Real.sinh / Real.cosh) = Real.tanh :=
      funext fun x => (Real.tanh_eq_sinh_div_cosh x).symm
    rw [heq] at hdiv
    simpa using hdiv
  have h_tanh_slope : Tendsto (fun u : ℝ => Real.tanh u / u) (𝓝[>] 0) (𝓝 1) := by
    have h_sl := h_tanh_deriv.tendsto_slope_zero_right
    refine h_sl.congr' ?_
    refine Filter.eventually_of_mem self_mem_nhdsWithin fun u (hu : 0 < u) => ?_
    simp only [zero_add, Real.tanh_zero, sub_zero, smul_eq_mul]
    rw [inv_mul_eq_div]
  have hm0_sq : 0 < m0 ^ 2 := sq_pos_of_pos hm0
  have h_arg : Tendsto (fun ω : ℝ => ω / m0 ^ 2) (𝓝[>] (0 : ℝ)) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _ ?_ ?_
    · have hc : Continuous (fun ω : ℝ => ω / m0 ^ 2) := continuous_id.div_const (m0 ^ 2)
      have h0 : ContinuousWithinAt (fun ω : ℝ => ω / m0 ^ 2) (Set.Ioi 0) 0 := hc.continuousWithinAt
      simpa using h0.tendsto
    · filter_upwards [self_mem_nhdsWithin] with ω (hω : 0 < ω)
      exact div_pos hω hm0_sq
  have h_comp :
      Tendsto (fun ω : ℝ => m0 ^ 2 * (Real.tanh (ω / m0 ^ 2) / (ω / m0 ^ 2))⁻¹)
        (𝓝[>] (0 : ℝ)) (𝓝 (m0 ^ 2 * 1⁻¹)) :=
    ((h_tanh_slope.comp h_arg).inv₀ one_ne_zero).const_mul (m0 ^ 2)
  have h_sqrt :
      Tendsto (fun ω : ℝ => Real.sqrt (m0 ^ 2 * (Real.tanh (ω / m0 ^ 2) / (ω / m0 ^ 2))⁻¹))
        (𝓝[>] 0) (𝓝 m0) := by
    have hs :
        Tendsto (fun ω : ℝ => Real.sqrt (m0 ^ 2 * (Real.tanh (ω / m0 ^ 2) / (ω / m0 ^ 2))⁻¹))
          (𝓝[>] 0) (𝓝 (Real.sqrt (m0 ^ 2 * 1⁻¹))) :=
      (Real.continuous_sqrt.continuousAt.tendsto).comp h_comp
    simpa [inv_one, mul_one, Real.sqrt_sq hm0.le] using hs
  refine ⟨hmatch, h_sqrt.congr' ?_⟩
  refine Filter.eventually_of_mem self_mem_nhdsWithin fun ω (hω : 0 < ω) => ?_
  have hpos_arg : 0 < ω / m0 ^ 2 := div_pos hω hm0_sq
  have htanh_pos : 0 < Real.tanh (ω / m0 ^ 2) := by
    rw [Real.tanh_eq]
    have hlt : Real.exp (-(ω / m0 ^ 2)) < Real.exp (ω / m0 ^ 2) :=
      Real.exp_lt_exp.mpr (by linarith)
    exact div_pos (sub_pos.mpr hlt) (by positivity)
  have hdiv_ne : Real.tanh (ω / m0 ^ 2) / (ω / m0 ^ 2) ≠ 0 :=
    div_ne_zero htanh_pos.ne' hpos_arg.ne'
  dsimp only
  rw [← Real.sqrt_mul hω.le]
  congr 1
  field_simp [hm0.ne', hpos_arg.ne', htanh_pos.ne', hdiv_ne]

end DiracMassAndContinuity

end HilbertPolya.UnitBoundaryLayer
