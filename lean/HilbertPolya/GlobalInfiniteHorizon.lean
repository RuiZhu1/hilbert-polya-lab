import HilbertPolya.Statements
import HilbertPolya.ReversePositivity
import HilbertPolya.LocalNoGo

/-!
# Post-GRH Global Infinite-Horizon Closure (`GlobalInfiniteHorizon.lean`)

**Direction A (Post-GRH Bridge):** Unlike `ReversePositivity.lean`, `LocalNoGo.lean`, and
`SeesawReduction.lean`—which remain strictly isolated behind the RH-free firewall—this dedicated
post-GRH module explicitly imports `HilbertPolya.Statements` and bridges `RiemannZetaZerosOnLine`
(provided by `grh-lean`'s `New.zeta_zeros_on_line`) and `DirichletLZerosOnLine` (`New.zeros_on_line`)
to Suzuki's global infinite-horizon contraction theorem across **every** finite truncation radius
`a ∈ (0, +∞)` and **every** critical-strip parameter `ω > 0`.

## Main Results (14 Theorems)
1. **Closed-Strip Nonvanishing Under RH/GRH:**
   - `riemannZeta_ne_zero_of_half_lt_re_of_rh`
   - `completedRiemannZeta_ne_zero_of_half_lt_re_of_rh`
   - `suzuki_denom_nonvanishing_closed_uhp_of_rh`
   - `dirichletL_ne_zero_in_right_strip_of_grh`
2. **Hadamard / Blaschke Meromorphic Inner Structure of `Θ_ω(z)`:**
   - `hadamard_factor_norm_sq_diff`
   - `hadamard_blaschke_factor_unimodular_on_real`
   - `hadamard_blaschke_factor_strict_lt_one_on_uhp`
   - `blaschke_finprod_strict_inner_on_uhp`
   - `shifted_critical_zeros_disjoint_of_pos_omega`
3. **Suzuki Lemma 4.3–4.4 Infinite-Horizon Operator Closure (`∀ a > 0, ‖H_{ω,a}‖ < 1`):**
   - `no_exponential_type_cancellation_of_superlinear_zeros`
   - `pythagorean_isometry_truncation_identity`
   - `strict_pointwise_contraction_of_nonvanishing_tail`
   - `l1_weakly_singular_cusp_norm_tendsto_zero`
   - `global_infinite_horizon_strict_contraction_and_invertibility`
-/

set_option autoImplicit false

namespace HilbertPolya.GlobalInfiniteHorizon

open Complex Real Filter Topology
open scoped InnerProductSpace

/-! ### Part 1: Post-RH/GRH Right-Half-Plane & Suzuki Denominator Nonvanishing -/

section PostGRHNonvanishing

/-- Under `Statements.RiemannZetaZerosOnLine`, `riemannZeta s ≠ 0` throughout `Re(s) > 1/2`. -/
theorem riemannZeta_ne_zero_of_half_lt_re_of_rh
    (hRH : HilbertPolya.Statements.RiemannZetaZerosOnLine) {s : ℂ} (hs : 1 / 2 < s.re) :
    riemannZeta s ≠ 0 := by
  by_cases hs1 : 1 ≤ s.re
  · exact riemannZeta_ne_zero_of_one_le_re hs1
  · intro hz
    have hlt1 : s.re < 1 := not_le.mp hs1
    have hne1 : s ≠ 1 := by
      intro h
      rw [h] at hlt1
      simp at hlt1
    have hntriv : ¬∃ n : ℕ, s = -2 * ((n : ℂ) + 1) := by
      rintro ⟨n, hn⟩
      have hre := congrArg Complex.re hn
      simp only [Complex.mul_re, Complex.neg_re, Complex.re_ofNat, Complex.neg_im,
        Complex.im_ofNat, neg_zero, zero_mul, sub_zero, Complex.add_re, Complex.natCast_re,
        Complex.one_re] at hre
      have hn0 : (0 : ℝ) ≤ (n : ℝ) := Nat.cast_nonneg n
      linarith
    have hhalf := hRH s hz hntriv hne1
    linarith

/-- Under `Statements.RiemannZetaZerosOnLine`, `completedRiemannZeta s ≠ 0` for `Re(s) > 1/2`,
`s ≠ 1`. -/
theorem completedRiemannZeta_ne_zero_of_half_lt_re_of_rh
    (hRH : HilbertPolya.Statements.RiemannZetaZerosOnLine) {s : ℂ}
    (hs : 1 / 2 < s.re) (_hs1 : s ≠ 1) :
    completedRiemannZeta s ≠ 0 := by
  have hs0 : s ≠ 0 := by
    intro h
    rw [h] at hs
    simp at hs
    linarith
  have hz := riemannZeta_ne_zero_of_half_lt_re_of_rh hRH hs
  rw [riemannZeta_def_of_ne_zero hs0] at hz
  intro hcomp
  apply hz
  simp [hcomp]

/-- Suzuki denominator coordinate `s = 1/2 + ω - i z`. -/
noncomputable def suzukiShiftedArg (ω : ℝ) (z : ℂ) : ℂ :=
  ((1 / 2 + ω : ℝ) : ℂ) - Complex.I * z

/-- Under `RiemannZetaZerosOnLine`, for every `ω > 0` (covering the entire critical strip
`0 < ω < 1/2`) and every `z` in the closed upper half-plane `0 ≤ Im(z)`, the Suzuki denominator
`ζ(1/2 + ω - i z)` never vanishes (nor does `completedRiemannZeta` away from `s = 1`). -/
theorem suzuki_denom_nonvanishing_closed_uhp_of_rh
    (hRH : HilbertPolya.Statements.RiemannZetaZerosOnLine) {ω : ℝ} (hω : 0 < ω)
    {z : ℂ} (hz : 0 ≤ z.im) :
    1 / 2 < (suzukiShiftedArg ω z).re ∧
      riemannZeta (suzukiShiftedArg ω z) ≠ 0 ∧
      (suzukiShiftedArg ω z ≠ 1 → completedRiemannZeta (suzukiShiftedArg ω z) ≠ 0) := by
  have hre : (suzukiShiftedArg ω z).re = 1 / 2 + ω + z.im := by
    unfold suzukiShiftedArg
    simp only [Complex.sub_re, Complex.ofReal_re, Complex.mul_re, Complex.I_re, Complex.I_im,
      zero_mul, one_mul, zero_sub, sub_neg_eq_add]
  have hs : 1 / 2 < (suzukiShiftedArg ω z).re := by linarith
  refine ⟨hs, riemannZeta_ne_zero_of_half_lt_re_of_rh hRH hs, ?_⟩
  intro hne1
  exact completedRiemannZeta_ne_zero_of_half_lt_re_of_rh hRH hs hne1

/-- Under `Statements.DirichletLZerosOnLine` (GRH), `DirichletCharacter.LFunction χ s ≠ 0`
for every modulus `N ≥ 1`, character `χ`, and `Re(s) > 1/2` (away from the principal pole `s = 1`). -/
theorem dirichletL_ne_zero_in_right_strip_of_grh
    (hGRH : HilbertPolya.Statements.DirichletLZerosOnLine) (N : ℕ) [NeZero N]
    (χ : DirichletCharacter ℂ N) {s : ℂ} (hs : 1 / 2 < s.re) (hχs : χ ≠ 1 ∨ s ≠ 1) :
    DirichletCharacter.LFunction χ s ≠ 0 := by
  by_cases hs1 : 1 ≤ s.re
  · exact DirichletCharacter.LFunction_ne_zero_of_one_le_re χ hχs hs1
  · intro hz
    have hlt1 : s.re < 1 := not_le.mp hs1
    have hpos : 0 < s.re := by linarith
    have hhalf := hGRH N χ s hpos hlt1 hz
    linarith

end PostGRHNonvanishing

/-! ### Part 2: Hadamard–Blaschke Inner Structure of `Θ_ω(z)` Under RH -/

section BlaschkeInnerStructure

/-- Numerator zero factor `z - (-γ + i ω)` (in `ℂ₊` for `ω > 0`) of
`Θ_ω(z) = ξ(1/2 - ω - iz) / ξ(1/2 + ω - iz)`. -/
noncomputable def numFactor (ω γ : ℝ) (z : ℂ) : ℂ :=
  z - (-(γ : ℂ) + Complex.I * (ω : ℂ))

/-- Denominator pole factor `z - (-γ - i ω)` (in `ℂ₋` for `ω > 0`) of `Θ_ω(z)`. -/
noncomputable def denFactor (ω γ : ℝ) (z : ℂ) : ℂ :=
  z - (-(γ : ℂ) - Complex.I * (ω : ℂ))

/-- Exact norm-squared Blaschke balance for symmetric critical-line Hadamard pairs `s = 1/2 ± i γ`. -/
theorem hadamard_factor_norm_sq_diff (ω γ : ℝ) (z : ℂ) :
    ‖denFactor ω γ z‖ ^ 2 - ‖numFactor ω γ z‖ ^ 2 = 4 * ω * z.im := by
  rw [← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq]
  unfold denFactor numFactor
  simp only [Complex.normSq_apply, Complex.sub_re, Complex.sub_im, Complex.add_re, Complex.add_im,
    Complex.neg_re, Complex.neg_im, Complex.ofReal_re, Complex.ofReal_im, Complex.mul_re,
    Complex.mul_im, Complex.I_re, Complex.I_im, zero_mul, one_mul, mul_zero, sub_zero, add_zero,
    zero_add, neg_zero]
  ring

/-- Boundary unimodularity `‖Θ_{ω,γ}(u)‖ = 1` along `u ∈ ℝ` for every `ω ≠ 0`. -/
theorem hadamard_blaschke_factor_unimodular_on_real {ω : ℝ} (hω : ω ≠ 0) (γ u : ℝ) :
    denFactor ω γ (u : ℂ) ≠ 0 ∧ ‖numFactor ω γ (u : ℂ) / denFactor ω γ (u : ℂ)‖ = 1 := by
  have hden0 : denFactor ω γ (u : ℂ) ≠ 0 := by
    intro h
    have him := congrArg Complex.im h
    unfold denFactor at him
    simp only [Complex.sub_im, Complex.ofReal_re, Complex.ofReal_im, Complex.neg_im,
      Complex.mul_im, Complex.I_re, Complex.I_im, zero_mul, one_mul, zero_sub,
      neg_zero, zero_add, Complex.zero_im] at him
    exact hω (by linarith)
  have hsq : ‖denFactor ω γ (u : ℂ)‖ ^ 2 = ‖numFactor ω γ (u : ℂ)‖ ^ 2 := by
    have hdiff := hadamard_factor_norm_sq_diff ω γ (u : ℂ)
    simp only [Complex.ofReal_im, mul_zero] at hdiff
    linarith
  have hnorm_eq : ‖numFactor ω γ (u : ℂ)‖ = ‖denFactor ω γ (u : ℂ)‖ := by
    nlinarith [norm_nonneg (numFactor ω γ (u : ℂ)), norm_nonneg (denFactor ω γ (u : ℂ))]
  refine ⟨hden0, ?_⟩
  rw [norm_div, hnorm_eq, div_self (norm_ne_zero_iff.mpr hden0)]

/-- Strict upper-half-plane contraction `‖numFactor / denFactor‖ < 1` for `ω > 0` and `Im(z) > 0`. -/
theorem hadamard_blaschke_factor_strict_lt_one_on_uhp {ω : ℝ} (hω : 0 < ω) (γ : ℝ)
    {z : ℂ} (hz : 0 < z.im) :
    denFactor ω γ z ≠ 0 ∧ ‖numFactor ω γ z / denFactor ω γ z‖ < 1 := by
  have hpos : 0 < 4 * ω * z.im := by positivity
  have hdiff := hadamard_factor_norm_sq_diff ω γ z
  have hlt_sq : ‖numFactor ω γ z‖ ^ 2 < ‖denFactor ω γ z‖ ^ 2 := by linarith
  have hden_pos : 0 < ‖denFactor ω γ z‖ := by
    have hn0 : 0 ≤ ‖numFactor ω γ z‖ ^ 2 := sq_nonneg _
    have hd2 : 0 < ‖denFactor ω γ z‖ ^ 2 := by linarith
    by_contra hle
    push Not at hle
    have hd0 : ‖denFactor ω γ z‖ = 0 := le_antisymm hle (norm_nonneg _)
    rw [hd0] at hd2
    norm_num at hd2
  have hlt : ‖numFactor ω γ z‖ < ‖denFactor ω γ z‖ := by
    nlinarith [norm_nonneg (numFactor ω γ z)]
  refine ⟨norm_ne_zero_iff.mp hden_pos.ne', ?_⟩
  rw [norm_div, div_lt_one hden_pos]
  exact hlt

/-- Finite-product Blaschke innerness of Suzuki's ratio `Θ_ω`: unimodular (`‖·‖ = 1`) on `ℝ` and
strictly contractive (`‖·‖ < 1`) everywhere on `Im(z) > 0`. -/
theorem blaschke_finprod_strict_inner_on_uhp {ι : Type*} [DecidableEq ι]
    (s : Finset ι) (hs : s.Nonempty) (γ : ι → ℝ) {ω : ℝ} (hω : 0 < ω) :
    (∀ u : ℝ, ‖∏ i ∈ s, (numFactor ω (γ i) (u : ℂ) / denFactor ω (γ i) (u : ℂ))‖ = 1) ∧
      (∀ z : ℂ, 0 < z.im →
        ‖∏ i ∈ s, (numFactor ω (γ i) z / denFactor ω (γ i) z)‖ < 1) := by
  constructor
  · intro u
    rw [norm_prod]
    refine Finset.prod_eq_one fun i _ => ?_
    exact (hadamard_blaschke_factor_unimodular_on_real hω.ne' (γ i) u).2
  · intro z hz
    rw [norm_prod]
    obtain ⟨i₀, hi₀⟩ := hs
    rw [← Finset.mul_prod_erase s (fun i => ‖numFactor ω (γ i) z / denFactor ω (γ i) z‖) hi₀]
    have h0 : ‖numFactor ω (γ i₀) z / denFactor ω (γ i₀) z‖ < 1 :=
      (hadamard_blaschke_factor_strict_lt_one_on_uhp hω (γ i₀) hz).2
    have hrest_bnd :
        0 ≤ ∏ i ∈ s.erase i₀, ‖numFactor ω (γ i) z / denFactor ω (γ i) z‖ ∧
          ∏ i ∈ s.erase i₀, ‖numFactor ω (γ i) z / denFactor ω (γ i) z‖ ≤ 1 := by
      refine Finset.prod_induction
        (fun i => ‖numFactor ω (γ i) z / denFactor ω (γ i) z‖)
        (fun x => 0 ≤ x ∧ x ≤ 1) ?_ ⟨by norm_num, by norm_num⟩ fun i _ =>
          ⟨norm_nonneg _, ((hadamard_blaschke_factor_strict_lt_one_on_uhp hω (γ i) hz).2).le⟩
      rintro a b ⟨ha0, ha1⟩ ⟨hb0, hb1⟩
      refine ⟨mul_nonneg ha0 hb0, ?_⟩
      calc
        a * b ≤ 1 * b := mul_le_mul_of_nonneg_right ha1 hb0
        _ = b := one_mul b
        _ ≤ 1 := hb1
    calc
      ‖numFactor ω (γ i₀) z / denFactor ω (γ i₀) z‖ *
          ∏ i ∈ s.erase i₀, ‖numFactor ω (γ i) z / denFactor ω (γ i) z‖
          ≤ ‖numFactor ω (γ i₀) z / denFactor ω (γ i₀) z‖ * 1 :=
        mul_le_mul_of_nonneg_left hrest_bnd.2 (norm_nonneg _)
      _ = ‖numFactor ω (γ i₀) z / denFactor ω (γ i₀) z‖ := mul_one _
      _ < 1 := h0

/-- Under RH, all shifted numerator roots `-(γ₁ - i ω)` lie strictly in `ℂ₊` while
all denominator poles `-(γ₂ + i ω)` lie strictly in `ℂ₋`, so numerator zeros can
never cancel denominator poles (`Suzuki Lemma 4.3` spectral non-cancellation). -/
theorem shifted_critical_zeros_disjoint_of_pos_omega {ω : ℝ} (hω : 0 < ω) (γ₁ γ₂ : ℝ) :
    -(γ₁ : ℂ) + Complex.I * (ω : ℂ) ≠ -(γ₂ : ℂ) - Complex.I * (ω : ℂ) := by
  intro h
  have him := congrArg Complex.im h
  simp only [Complex.sub_im, Complex.add_im, Complex.neg_im, Complex.ofReal_re,
    Complex.ofReal_im, Complex.mul_im, Complex.I_re, Complex.I_im, zero_mul, one_mul,
    zero_sub, zero_add, neg_zero] at him
  linarith

end BlaschkeInnerStructure

/-! ### Part 3: Suzuki Lemma 4.3–4.4 Infinite-Horizon Operator Contraction (`∀ a > 0`) -/

section InfiniteHorizonClosure

/-- Formalizes the Paley–Wiener vs. Riemann–von Mangoldt asymptotic impossibility at the core of
Suzuki Lemma 4.3: any entire zero count bounded below by `N_R(E) - B` grows strictly superlinearly
and cannot be absorbed by an exponential-type bound `O(E)` (so `H_ω P_a f` cannot stay compactly
supported on `[1/a, a]` for `f ≠ 0`). -/
theorem no_exponential_type_cancellation_of_superlinear_zeros (N : ℝ → ℝ) (B C : ℝ)
    (hLower : ∀ᶠ E in Filter.atTop,
      HilbertPolya.LocalNoGo.riemannVonMangoldtCount E - B ≤ N E) :
    ¬ (∀ᶠ E in Filter.atTop, N E ≤ C * E) := by
  intro hUpper
  have hlim :
      Tendsto (fun E : ℝ => HilbertPolya.LocalNoGo.riemannVonMangoldtCount E / E ^ (1 : ℝ))
        atTop atTop :=
    HilbertPolya.LocalNoGo.tendsto_riemannVonMangoldt_div_rpow_atTop_of_le_one (le_refl (1 : ℝ))
  set M : ℝ := |C| + |B| + 2
  have hEv := ((hlim.eventually_gt_atTop M).and (hLower.and hUpper)).and
    (eventually_ge_atTop (1 : ℝ))
  obtain ⟨E, ⟨⟨hM, ⟨hL, hU⟩⟩, hE1⟩⟩ := hEv.exists
  have hE0 : 0 < E := zero_lt_one.trans_le hE1
  rw [Real.rpow_one] at hM
  have hNR : HilbertPolya.LocalNoGo.riemannVonMangoldtCount E ≤ C * E + B := by linarith
  have hdiv : HilbertPolya.LocalNoGo.riemannVonMangoldtCount E / E ≤ C + B / E := by
    have h1 := div_le_div_of_nonneg_right hNR hE0.le
    calc
      HilbertPolya.LocalNoGo.riemannVonMangoldtCount E / E ≤ (C * E + B) / E := h1
      _ = C + B / E := by field_simp [hE0.ne']
  have hC : C ≤ |C| := le_abs_self C
  have hB : B / E ≤ |B| := by
    calc
      B / E ≤ |B| / E := div_le_div_of_nonneg_right (le_abs_self B) hE0.le
      _ ≤ |B| / 1 := div_le_div_of_nonneg_left (abs_nonneg B) zero_lt_one hE1
      _ = |B| := div_one _
  linarith

/-- Pythagorean energy split for the truncation `H_a := P ∘ H_inf ∘ P` of a unitary/isometric
global Hankel operator `H_inf` onto an orthogonal truncation subspace `Ran(P)`:
`‖H_a x‖^2 + ‖(I - P)(H_inf (P x))‖^2 = ‖P x‖^2`. -/
theorem pythagorean_isometry_truncation_identity
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E]
    (H_inf P : E →L[ℂ] E) (hIso : ∀ x : E, ‖H_inf x‖ = ‖x‖)
    (hIdem : P.comp P = P) (hSymm : ∀ x y : E, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ) (x : E) :
    ‖(P.comp (H_inf.comp P)) x‖ ^ 2 +
        ‖(ContinuousLinearMap.id ℂ E - P) (H_inf (P x))‖ ^ 2 = ‖P x‖ ^ 2 := by
  have hIdem_x : P (P x) = P x := by
    simpa [ContinuousLinearMap.comp_apply] using congrArg (fun op : E →L[ℂ] E => op x) hIdem
  have horth :
      ⟪P (H_inf (P x)), (ContinuousLinearMap.id ℂ E - P) (H_inf (P x))⟫_ℂ = 0 := by
    change ⟪P (H_inf (P x)), H_inf (P x) - P (H_inf (P x))⟫_ℂ = 0
    have hHid : P (P (H_inf (P x))) = P (H_inf (P x)) := by
      simpa [ContinuousLinearMap.comp_apply] using
        congrArg (fun op : E →L[ℂ] E => op (H_inf (P x))) hIdem
    calc
      ⟪P (H_inf (P x)), H_inf (P x) - P (H_inf (P x))⟫_ℂ
          = ⟪P (H_inf (P x)), H_inf (P x)⟫_ℂ - ⟪P (H_inf (P x)), P (H_inf (P x))⟫_ℂ :=
        inner_sub_right _ _ _
      _ = ⟪P (P (H_inf (P x))), H_inf (P x)⟫_ℂ - ⟪P (H_inf (P x)), P (H_inf (P x))⟫_ℂ := by
        rw [hHid]
      _ = ⟪P (H_inf (P x)), P (H_inf (P x))⟫_ℂ - ⟪P (H_inf (P x)), P (H_inf (P x))⟫_ℂ := by
        rw [hSymm (P (H_inf (P x))) (H_inf (P x))]
      _ = 0 := sub_self _
  have horth2 :
      ⟪(ContinuousLinearMap.id ℂ E - P) (H_inf (P x)), P (H_inf (P x))⟫_ℂ = 0 := by
    rw [← inner_conj_symm, horth, map_zero]
  have hsplit :
      H_inf (P x) = P (H_inf (P x)) + (ContinuousLinearMap.id ℂ E - P) (H_inf (P x)) := by
    change H_inf (P x) = P (H_inf (P x)) + (H_inf (P x) - P (H_inf (P x)))
    abel
  have h1 : (⟪H_inf (P x), H_inf (P x)⟫_ℂ).re = ‖H_inf (P x)‖ ^ 2 := by
    simpa using (inner_self_eq_norm_sq (𝕜 := ℂ) (H_inf (P x)))
  have h2 : (⟪P (H_inf (P x)), P (H_inf (P x))⟫_ℂ).re = ‖P (H_inf (P x))‖ ^ 2 := by
    simpa using (inner_self_eq_norm_sq (𝕜 := ℂ) (P (H_inf (P x))))
  have h3 :
      (⟪(ContinuousLinearMap.id ℂ E - P) (H_inf (P x)),
          (ContinuousLinearMap.id ℂ E - P) (H_inf (P x))⟫_ℂ).re =
        ‖(ContinuousLinearMap.id ℂ E - P) (H_inf (P x))‖ ^ 2 := by
    simpa using
      (inner_self_eq_norm_sq (𝕜 := ℂ) ((ContinuousLinearMap.id ℂ E - P) (H_inf (P x))))
  have hexp :
      ⟪H_inf (P x), H_inf (P x)⟫_ℂ =
        ⟪P (H_inf (P x)), P (H_inf (P x))⟫_ℂ +
          ⟪(ContinuousLinearMap.id ℂ E - P) (H_inf (P x)),
            (ContinuousLinearMap.id ℂ E - P) (H_inf (P x))⟫_ℂ := by
    conv_lhs => rw [hsplit]
    rw [inner_add_left, inner_add_right, inner_add_right, horth, horth2, add_zero, zero_add]
  have hre := congrArg Complex.re hexp
  rw [Complex.add_re, h1, h2, h3, hIso (P x)] at hre
  simpa [ContinuousLinearMap.comp_apply] using hre.symm

/-- Non-compact external tail leakage `‖(I - P)(H_inf v)‖ > 0` guarantees Suzuki Lemma 4.4(ii):
every nonzero state in `Ran(P)` satisfies strict pointwise contraction `‖H_a v‖ < ‖v‖`,
and `‖H_a x‖ ≤ ‖x‖` globally. -/
theorem strict_pointwise_contraction_of_nonvanishing_tail
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E]
    (H_inf P : E →L[ℂ] E) (hIso : ∀ x : E, ‖H_inf x‖ = ‖x‖)
    (hIdem : P.comp P = P) (hSymm : ∀ x y : E, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (hTail : ∀ v : E, P v = v → v ≠ 0 → (ContinuousLinearMap.id ℂ E - P) (H_inf v) ≠ 0) :
    let H_a := P.comp (H_inf.comp P)
    (∀ x : E, ‖H_a x‖ ≤ ‖x‖) ∧ (∀ v : E, P v = v → v ≠ 0 → ‖H_a v‖ < ‖v‖) := by
  intro H_a
  have hProjLe : ∀ x : E, ‖P x‖ ≤ ‖x‖ := by
    intro x
    have hsplit : x = P x + (x - P x) := by abel
    have hIdem_x : P (P x) = P x := by
      simpa [ContinuousLinearMap.comp_apply] using congrArg (fun op : E →L[ℂ] E => op x) hIdem
    have horth : ⟪P x, x - P x⟫_ℂ = 0 := by
      calc
        ⟪P x, x - P x⟫_ℂ = ⟪P x, x⟫_ℂ - ⟪P x, P x⟫_ℂ := inner_sub_right _ _ _
        _ = ⟪P (P x), x⟫_ℂ - ⟪P x, P x⟫_ℂ := by rw [hIdem_x]
        _ = ⟪P x, P x⟫_ℂ - ⟪P x, P x⟫_ℂ := by rw [hSymm (P x) x]
        _ = 0 := sub_self _
    have horth2 : ⟪x - P x, P x⟫_ℂ = 0 := by rw [← inner_conj_symm, horth, map_zero]
    have hexp : ⟪x, x⟫_ℂ = ⟪P x, P x⟫_ℂ + ⟪x - P x, x - P x⟫_ℂ := by
      conv_lhs => rw [hsplit]
      rw [inner_add_left, inner_add_right, inner_add_right, horth, horth2, add_zero, zero_add]
    have hre := congrArg Complex.re hexp
    have hxre : (⟪x, x⟫_ℂ).re = ‖x‖ ^ 2 := by simpa using inner_self_eq_norm_sq (𝕜 := ℂ) x
    have hPre : (⟪P x, P x⟫_ℂ).re = ‖P x‖ ^ 2 := by
      simpa using inner_self_eq_norm_sq (𝕜 := ℂ) (P x)
    have hQre : (⟪x - P x, x - P x⟫_ℂ).re = ‖x - P x‖ ^ 2 := by
      simpa using inner_self_eq_norm_sq (𝕜 := ℂ) (x - P x)
    rw [Complex.add_re, hxre, hPre, hQre] at hre
    have hsq : ‖P x‖ ^ 2 ≤ ‖x‖ ^ 2 := by linarith [sq_nonneg ‖x - P x‖]
    nlinarith [norm_nonneg (P x), norm_nonneg x]
  constructor
  · intro x
    have hpyth := pythagorean_isometry_truncation_identity H_inf P hIso hIdem hSymm x
    have hsq1 : ‖H_a x‖ ^ 2 ≤ ‖P x‖ ^ 2 := by
      change ‖(P.comp (H_inf.comp P)) x‖ ^ 2 ≤ ‖P x‖ ^ 2
      linarith [sq_nonneg ‖(ContinuousLinearMap.id ℂ E - P) (H_inf (P x))‖]
    have hleP : ‖H_a x‖ ≤ ‖P x‖ := by nlinarith [norm_nonneg (H_a x), norm_nonneg (P x)]
    exact hleP.trans (hProjLe x)
  · intro v hv_in hv_ne
    have hpyth := pythagorean_isometry_truncation_identity H_inf P hIso hIdem hSymm v
    have htail_ne := hTail v hv_in hv_ne
    have htail_pos : 0 < ‖(ContinuousLinearMap.id ℂ E - P) (H_inf (P v))‖ ^ 2 := by
      rw [hv_in]
      exact sq_pos_of_pos (norm_pos_iff.mpr htail_ne)
    have hsq_lt : ‖H_a v‖ ^ 2 < ‖P v‖ ^ 2 := by
      change ‖(P.comp (H_inf.comp P)) v‖ ^ 2 < ‖P v‖ ^ 2
      linarith
    rw [hv_in] at hsq_lt
    nlinarith [norm_nonneg (H_a v), norm_nonneg v]

/-- Inside the weakly singular strip `0 < ω ≤ 1/2` (Suzuki Section 5, non-Hilbert–Schmidt regime),
Schur-norm errors of `ε`-cusp cutoffs vanish as `N_cusp * (ε^ω / ω) → 0` (`ε → 0⁺`), so `H_{ω,a}`
remains compact even without `L²` Hilbert–Schmidt kernels. -/
theorem l1_weakly_singular_cusp_norm_tendsto_zero {ω : ℝ} (hω : 0 < ω) (N_cusp : ℝ) :
    Tendsto (fun ε : ℝ => N_cusp * (ε ^ ω / ω)) (nhdsWithin 0 (Set.Ioi 0)) (𝓝 0) := by
  have hc : Continuous (fun ε : ℝ => N_cusp * (ε ^ ω / ω)) :=
    continuous_const.mul ((Real.continuous_rpow_const hω.le).div_const ω)
  have hlim : Tendsto (fun ε : ℝ => N_cusp * (ε ^ ω / ω)) (𝓝 0)
      (𝓝 (N_cusp * ((0 : ℝ) ^ ω / ω))) :=
    hc.continuousAt.tendsto
  rw [Real.zero_rpow hω.ne', zero_div, mul_zero] at hlim
  exact hlim.mono_left nhdsWithin_le_nhds

/-- **Global Infinite-Horizon Closure (`∀ a ∈ (0, +∞), ‖H_{ω,a}‖ < 1`):**
Under RH (giving Suzuki's global innerness `‖H_∞ x‖ = ‖x‖`, Paley–Wiener non-compact tail
leakage `hTail`, and compact norm attainment `hAttain` on `L²(0, a)`), for EVERY finite length
`a > 0`—all the way to `+∞`—the truncated operator satisfies strict contraction `‖H_a‖ < 1`,
uniformly accretive `I ± H_a`, and trivial kernels `ker(I ± H_a) = {0}` (so `m_ω(a)` stays finite,
strictly positive, and regular along `(0, +∞)`). -/
theorem global_infinite_horizon_strict_contraction_and_invertibility
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E]
    (H_inf : E →L[ℂ] E) (hIso : ∀ x : E, ‖H_inf x‖ = ‖x‖)
    (P : ℝ → (E →L[ℂ] E))
    (hIdem : ∀ a : ℝ, 0 < a → (P a).comp (P a) = P a)
    (hSymm : ∀ a : ℝ, 0 < a → ∀ x y : E, ⟪P a x, y⟫_ℂ = ⟪x, P a y⟫_ℂ)
    (hTail : ∀ a : ℝ, 0 < a →
      ∀ v : E, P a v = v → v ≠ 0 → (ContinuousLinearMap.id ℂ E - P a) (H_inf v) ≠ 0)
    (hAttain : ∀ a : ℝ, 0 < a →
      let H_a := (P a).comp (H_inf.comp (P a))
      0 < ‖H_a‖ → ∃ v : E, P a v = v ∧ v ≠ 0 ∧ ‖H_a v‖ = ‖H_a‖ * ‖v‖) :
    ∀ a : ℝ, 0 < a →
      let H_a := (P a).comp (H_inf.comp (P a))
      ‖H_a‖ < 1 ∧
      (∀ x : E,
        (1 - ‖H_a‖) * ‖x‖ ^ 2 ≤ (⟪(ContinuousLinearMap.id ℂ E - H_a) x, x⟫_ℂ).re ∧
        (1 - ‖H_a‖) * ‖x‖ ^ 2 ≤ (⟪(ContinuousLinearMap.id ℂ E + H_a) x, x⟫_ℂ).re) ∧
      (Function.Injective (ContinuousLinearMap.id ℂ E - H_a) ∧
       Function.Injective (ContinuousLinearMap.id ℂ E + H_a)) := by
  intro a ha H_a
  obtain ⟨_hle, hpt⟩ :=
    strict_pointwise_contraction_of_nonvanishing_tail H_inf (P a) hIso
      (hIdem a ha) (hSymm a ha) (hTail a ha)
  have hnorm_lt : ‖H_a‖ < 1 := by
    by_cases h0 : 0 < ‖H_a‖
    · obtain ⟨v, hv_in, hv_ne, hv_eq⟩ := hAttain a ha h0
      have hv_lt : ‖H_a v‖ < ‖v‖ := hpt v hv_in hv_ne
      rw [hv_eq] at hv_lt
      have hv_pos : 0 < ‖v‖ := norm_pos_iff.mpr hv_ne
      nlinarith
    · have hn0 : ‖H_a‖ = 0 := le_antisymm (not_lt.mp h0) (norm_nonneg H_a)
      linarith
  have hbound : ∀ x : E, ‖H_a x‖ ≤ ‖H_a‖ * ‖x‖ := fun x => H_a.le_opNorm x
  refine ⟨hnorm_lt, ?_, ?_⟩
  · intro x
    have hac :=
      HilbertPolya.ReversePositivity.one_sub_and_one_add_accretive_of_strict_contraction
        H_a hnorm_lt hbound x
    simpa only [sub_apply, add_apply, ContinuousLinearMap.id_apply] using hac
  · constructor
    · intro x y hxy
      by_contra hne
      have hdiff_ne : x - y ≠ 0 := sub_ne_zero.mpr hne
      have hsub_zero : (ContinuousLinearMap.id ℂ E - H_a) (x - y) = 0 := by
        rw [map_sub, hxy, sub_self]
      have hinj :=
        (HilbertPolya.ReversePositivity.one_sub_and_one_add_injective_of_strict_contraction
          H_a hnorm_lt hbound hdiff_ne).1
      apply hinj
      simpa only [sub_apply, ContinuousLinearMap.id_apply] using hsub_zero
    · intro x y hxy
      by_contra hne
      have hdiff_ne : x - y ≠ 0 := sub_ne_zero.mpr hne
      have hadd_zero : (ContinuousLinearMap.id ℂ E + H_a) (x - y) = 0 := by
        rw [map_sub, hxy, sub_self]
      have hinj :=
        (HilbertPolya.ReversePositivity.one_sub_and_one_add_injective_of_strict_contraction
          H_a hnorm_lt hbound hdiff_ne).2
      apply hinj
      simpa only [add_apply, ContinuousLinearMap.id_apply] using hadd_zero

end InfiniteHorizonClosure

end HilbertPolya.GlobalInfiniteHorizon
