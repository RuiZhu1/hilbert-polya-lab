import HilbertPolya.ParityCombExpansion
import HilbertPolya.SchattenKonigDeterminant
import HilbertPolya.ReversePositivity
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Data.Fintype.Pigeonhole

/-!
# Pure ω = 0 Intrinsic Renormalized Canonical System

Formalizes the analytic, algebraic, and positivity core of the pure `ω = 0` intrinsic
renormalized system (without any `ω > 0` regularizer and under strict zero-critical-line-assumption
firewall isolation):

1. **Shifted partial-reflection operator** `S_{τ,L} f t = if τ - L ≤ t ∧ t ≤ L then f (τ - t) else 0`:
   exact partial involution (`S_{τ,L}^2 f = 1_{[τ-L, L]} f`), `L^2(-L, L)` symmetry, and
   `L^2(-L, L)` contraction (`∫_{-L}^L |S_{τ,L} f|^2 ≤ ∫_{-L}^L |f|^2`).
2. **Exact step-comb IBP decomposition**:
   `-∫_0^{2L} (∑ n ∈ S, w n * 1_{(τ n, 2L]}(s)) * C'(s) ds = ∑ n ∈ S, w n * C (τ n)` whenever
   `C (2L) = 0`, together with the `K_1 = K_1^{Arch} + K_1^{arith}` split.
3. **Intrinsic `ω = 0` parity-Schur pole cancellation**:
   orthogonality of even/odd parity projections (`⟪R x, y⟫ = ⟪x, R y⟫`, `R p = p`, `R u = -u`)
   annihilates the `ω⁻¹` residue identically (`intrinsic_omega_zero_pole_cancels_by_parity`),
   yielding the finite `ω → 0` pairing limit and exact finite-block parity-Schur solution.
4. **Archimedean-preconditioned relative determinant factorization**:
   `det (A₀⁻¹ * A) = det (1 + A₀⁻¹ * (A - A₀))`, equality to `det A / det A₀`, parity-block
   relative Fredholm ratio `R_{0,int}`, and boundary-layer scale drift cancellation.
5. **RH-free critical-line implication** (`intrinsic_omega_zero_weil_positivity_implies_critical_line`):
   Weil explicit positivity over critical-line-nonnegative test functions (via explicit
   polynomial-Gaussian witnesses and Dirichlet pigeonhole alignment) as well as the strict
   Hermite-Biehler canonical pair route both imply `ρ.re = 1 / 2`.
-/

set_option autoImplicit false

noncomputable section

open scoped Real InnerProductSpace BigOperators Topology

namespace HilbertPolya
namespace IntrinsicOmegaZero

open MeasureTheory Set Filter Matrix

/-! ## Part 1: Shifted Partial-Reflection Operator on `L^2(-L, L)` -/

/-- Shifted partial-reflection operator on `[-L, L]`:
`(S_{τ, L} f)(t) = f(τ - t)` when `τ - L ≤ t ≤ L`, and `0` otherwise. -/
def shiftedPartialReflection (τ L : ℝ) (f : ℝ → ℝ) (t : ℝ) : ℝ :=
  if τ - L ≤ t ∧ t ≤ L then f (τ - t) else 0

@[simp]
lemma shiftedPartialReflection_eq_of_mem {τ L : ℝ} (f : ℝ → ℝ) {t : ℝ}
    (h1 : τ - L ≤ t) (h2 : t ≤ L) :
    shiftedPartialReflection τ L f t = f (τ - t) := by
  simp [shiftedPartialReflection, h1, h2]

@[simp]
lemma shiftedPartialReflection_eq_zero_of_not_mem {τ L : ℝ} (f : ℝ → ℝ) {t : ℝ}
    (ht : ¬ (τ - L ≤ t ∧ t ≤ L)) :
    shiftedPartialReflection τ L f t = 0 := by
  simp only [shiftedPartialReflection, ht, ↓reduceIte]

lemma shiftedPartialReflection_eq_zero_of_lt {τ L : ℝ} (f : ℝ → ℝ) {t : ℝ}
    (ht : t < τ - L) :
    shiftedPartialReflection τ L f t = 0 :=
  shiftedPartialReflection_eq_zero_of_not_mem f (fun h => not_le_of_gt ht h.1)

/-- Pointwise partial-involution law: `S_{τ, L}^2 f = 1_{[τ - L, L]} f`. -/
theorem shiftedPartialReflection_partial_involution (τ L : ℝ) (f : ℝ → ℝ) (t : ℝ) :
    shiftedPartialReflection τ L (shiftedPartialReflection τ L f) t =
      if τ - L ≤ t ∧ t ≤ L then f t else 0 := by
  by_cases h : τ - L ≤ t ∧ t ≤ L
  · have h_refl : τ - L ≤ τ - t ∧ τ - t ≤ L := ⟨by linarith [h.2], by linarith [h.1]⟩
    simp only [shiftedPartialReflection, h, h_refl, and_self, ↓reduceIte, sub_sub_cancel]
  · simp only [shiftedPartialReflection, h, ↓reduceIte]

private lemma shiftedPartialReflection_integral_left_zero (τ L : ℝ) (hτ : 0 ≤ τ)
    (φ : ℝ → ℝ → ℝ) (h0 : ∀ t, φ t 0 = 0) (f : ℝ → ℝ) :
    ∫ t in (-L)..(τ - L), φ t (shiftedPartialReflection τ L f t) = 0 := by
  have hle : -L ≤ τ - L := by linarith
  apply intervalIntegral.integral_zero_ae
  have hae : ∀ᵐ t : ℝ ∂volume, t ≠ τ - L :=
    MeasureTheory.ae_iff.mpr (by
      have hset : ({t : ℝ | ¬ t ≠ τ - L} : Set ℝ) = {τ - L} := by
        ext t; simp
      rw [hset, Real.volume_singleton])
  filter_upwards [hae] with t hne hx
  rw [Set.uIoc_of_le hle] at hx
  have hlt : t < τ - L := lt_of_le_of_ne hx.2 hne
  rw [shiftedPartialReflection_eq_zero_of_lt f hlt, h0 t]

private lemma shiftedPartialReflection_integral_right_eq (τ L : ℝ) (hτL : τ ≤ 2 * L)
    (F : ℝ → ℝ → ℝ) (f : ℝ → ℝ) :
    ∫ t in (τ - L)..L, F t (shiftedPartialReflection τ L f t) =
      ∫ t in (τ - L)..L, F t (f (τ - t)) := by
  have hle : τ - L ≤ L := by linarith
  apply intervalIntegral.integral_congr_ae
  filter_upwards with t ht
  rw [Set.uIoc_of_le hle] at ht
  rw [shiftedPartialReflection_eq_of_mem f ht.1.le ht.2]

private lemma intervalIntegrable_mul_shifted_left {τ L : ℝ} (hτ : 0 ≤ τ)
    (g f : ℝ → ℝ) :
    IntervalIntegrable (fun t => g t * shiftedPartialReflection τ L f t) volume (-L) (τ - L) := by
  have hle : -L ≤ τ - L := by linarith
  have h0 : IntervalIntegrable (fun _ : ℝ => (0 : ℝ)) volume (-L) (τ - L) :=
    intervalIntegrable_const
  apply h0.congr_ae
  have hae : ∀ᵐ t : ℝ ∂volume, t ≠ τ - L :=
    MeasureTheory.ae_iff.mpr (by
      have hset : ({t : ℝ | ¬ t ≠ τ - L} : Set ℝ) = {τ - L} := by
        ext t; simp
      rw [hset, Real.volume_singleton])
  filter_upwards [ae_restrict_of_ae hae, ae_restrict_mem measurableSet_uIoc] with t hne ht
  rw [Set.uIoc_of_le hle] at ht
  have hlt : t < τ - L := lt_of_le_of_ne ht.2 hne
  simp [shiftedPartialReflection_eq_zero_of_lt f hlt]

private lemma intervalIntegrable_sq_shifted_left {τ L : ℝ} (hτ : 0 ≤ τ)
    (f : ℝ → ℝ) :
    IntervalIntegrable (fun t => (shiftedPartialReflection τ L f t) ^ 2) volume (-L) (τ - L) := by
  have hle : -L ≤ τ - L := by linarith
  have h0 : IntervalIntegrable (fun _ : ℝ => (0 : ℝ)) volume (-L) (τ - L) :=
    intervalIntegrable_const
  apply h0.congr_ae
  have hae : ∀ᵐ t : ℝ ∂volume, t ≠ τ - L :=
    MeasureTheory.ae_iff.mpr (by
      have hset : ({t : ℝ | ¬ t ≠ τ - L} : Set ℝ) = {τ - L} := by
        ext t; simp
      rw [hset, Real.volume_singleton])
  filter_upwards [ae_restrict_of_ae hae, ae_restrict_mem measurableSet_uIoc] with t hne ht
  rw [Set.uIoc_of_le hle] at ht
  have hlt : t < τ - L := lt_of_le_of_ne ht.2 hne
  simp [shiftedPartialReflection_eq_zero_of_lt f hlt]

private lemma intervalIntegrable_mul_shifted_right {τ L : ℝ} (hτL : τ ≤ 2 * L)
    (g f : ℝ → ℝ) (hint : IntervalIntegrable (fun t => g t * f (τ - t)) volume (τ - L) L) :
    IntervalIntegrable (fun t => g t * shiftedPartialReflection τ L f t) volume (τ - L) L := by
  have hle : τ - L ≤ L := by linarith
  apply hint.congr_ae
  filter_upwards [ae_restrict_mem measurableSet_uIoc] with t ht
  rw [Set.uIoc_of_le hle] at ht
  simp [shiftedPartialReflection_eq_of_mem f ht.1.le ht.2]

private lemma intervalIntegrable_sq_shifted_right {τ L : ℝ} (hτL : τ ≤ 2 * L)
    (f : ℝ → ℝ) (hint : IntervalIntegrable (fun t => (f (τ - t)) ^ 2) volume (τ - L) L) :
    IntervalIntegrable (fun t => (shiftedPartialReflection τ L f t) ^ 2) volume (τ - L) L := by
  have hle : τ - L ≤ L := by linarith
  apply hint.congr_ae
  filter_upwards [ae_restrict_mem measurableSet_uIoc] with t ht
  rw [Set.uIoc_of_le hle] at ht
  simp [shiftedPartialReflection_eq_of_mem f ht.1.le ht.2]

/-- Symmetry of `S_{τ, L}` on `L^2(-L, L)` for `τ ≥ 0`, `L ≥ 0`. -/
theorem shiftedPartialReflection_symmetric {τ L : ℝ} (hτ : 0 ≤ τ)
    (f g : ℝ → ℝ)
    (hint : IntervalIntegrable (fun t => g t * f (τ - t)) volume (τ - L) L) :
    ∫ t in (-L)..L, g t * shiftedPartialReflection τ L f t =
      ∫ t in (-L)..L, shiftedPartialReflection τ L g t * f t := by
  by_cases hτL : τ ≤ 2 * L
  · have h_lhs_left := shiftedPartialReflection_integral_left_zero τ L hτ (fun t x => g t * x)
      (fun _ => mul_zero _) f
    have h_rhs_left := shiftedPartialReflection_integral_left_zero τ L hτ (fun t x => x * f t)
      (fun _ => zero_mul _) g
    have hint_swap : IntervalIntegrable (fun t => g (τ - t) * f t) volume (τ - L) L := by
      simpa [sub_sub_cancel] using (hint.comp_sub_left τ).symm
    have h_split_lhs :
        ∫ t in (-L)..L, g t * shiftedPartialReflection τ L f t =
          (∫ t in (-L)..(τ - L), g t * shiftedPartialReflection τ L f t) +
            ∫ t in (τ - L)..L, g t * shiftedPartialReflection τ L f t :=
      (intervalIntegral.integral_add_adjacent_intervals
        (intervalIntegrable_mul_shifted_left hτ g f)
        (intervalIntegrable_mul_shifted_right hτL g f hint)).symm
    have h_split_rhs :
        ∫ t in (-L)..L, shiftedPartialReflection τ L g t * f t =
          (∫ t in (-L)..(τ - L), shiftedPartialReflection τ L g t * f t) +
            ∫ t in (τ - L)..L, shiftedPartialReflection τ L g t * f t := by
      have h1 : IntervalIntegrable (fun t => shiftedPartialReflection τ L g t * f t)
          volume (-L) (τ - L) := by
        have := intervalIntegrable_mul_shifted_left (L := L) hτ f g
        simpa [mul_comm] using this
      have h2 : IntervalIntegrable (fun t => shiftedPartialReflection τ L g t * f t)
          volume (τ - L) L := by
        have hint' : IntervalIntegrable (fun t => f t * g (τ - t)) volume (τ - L) L := by
          simpa [mul_comm] using hint_swap
        have := intervalIntegrable_mul_shifted_right (L := L) hτL f g hint'
        simpa [mul_comm] using this
      exact (intervalIntegral.integral_add_adjacent_intervals h1 h2).symm
    rw [h_split_lhs, h_split_rhs, h_lhs_left, h_rhs_left, zero_add, zero_add]
    rw [shiftedPartialReflection_integral_right_eq τ L hτL (fun t x => g t * x) f,
      shiftedPartialReflection_integral_right_eq τ L hτL (fun t x => x * f t) g]
    have hcomp := intervalIntegral.integral_comp_sub_left
      (f := fun u => g (τ - u) * f u) (a := τ - L) (b := L) τ
    have hfun : (fun x => g (τ - (τ - x)) * f (τ - x)) = fun x => g x * f (τ - x) := by
      ext x; ring_nf
    rw [hfun] at hcomp
    have hlim : τ - (τ - L) = L := by ring
    rw [hlim] at hcomp
    exact hcomp
  · have h_empty : ∀ t : ℝ, ¬ (τ - L ≤ t ∧ t ≤ L) := fun t h => hτL (by linarith [h.1, h.2])
    have hf0 : shiftedPartialReflection τ L f = 0 := by
      ext t; exact shiftedPartialReflection_eq_zero_of_not_mem f (h_empty t)
    have hg0 : shiftedPartialReflection τ L g = 0 := by
      ext t; exact shiftedPartialReflection_eq_zero_of_not_mem g (h_empty t)
    simp [hf0, hg0]

/-- `L^2(-L, L)` contraction of `S_{τ, L}` for `L ≥ 0`, `τ ≥ 0`:
`∫_{-L}^L |S_{τ, L} f(t)|^2 dt ≤ ∫_{-L}^L |f(t)|^2 dt`. -/
theorem shiftedPartialReflection_l2_contraction {τ L : ℝ} (hL : 0 ≤ L) (hτ : 0 ≤ τ)
    (f : ℝ → ℝ)
    (hf2 : IntervalIntegrable (fun t => (f t) ^ 2) volume (-L) L) :
    ∫ t in (-L)..L, (shiftedPartialReflection τ L f t) ^ 2 ≤
      ∫ t in (-L)..L, (f t) ^ 2 := by
  by_cases hτL : τ ≤ 2 * L
  · have hle1 : -L ≤ τ - L := by linarith
    have hle2 : τ - L ≤ L := by linarith
    have hf2_left : IntervalIntegrable (fun t => (f t) ^ 2) volume (-L) (τ - L) :=
      hf2.mono_set (by
        rw [Set.uIcc_of_le hle1, Set.uIcc_of_le (by linarith)]
        exact Set.Icc_subset_Icc le_rfl hle2)
    have hf2_right : IntervalIntegrable (fun t => (f t) ^ 2) volume (τ - L) L :=
      hf2.mono_set (by
        rw [Set.uIcc_of_le hle2, Set.uIcc_of_le (by linarith)]
        exact Set.Icc_subset_Icc hle1 le_rfl)
    have hf2_refl : IntervalIntegrable (fun t => (f (τ - t)) ^ 2) volume (τ - L) L := by
      simpa [sub_sub_cancel] using (hf2_right.comp_sub_left τ).symm
    have h_split_lhs :
        ∫ t in (-L)..L, (shiftedPartialReflection τ L f t) ^ 2 =
          (∫ t in (-L)..(τ - L), (shiftedPartialReflection τ L f t) ^ 2) +
            ∫ t in (τ - L)..L, (shiftedPartialReflection τ L f t) ^ 2 :=
      (intervalIntegral.integral_add_adjacent_intervals
        (intervalIntegrable_sq_shifted_left hτ f)
        (intervalIntegrable_sq_shifted_right hτL f hf2_refl)).symm
    have h_left_zero :
        ∫ t in (-L)..(τ - L), (shiftedPartialReflection τ L f t) ^ 2 = 0 :=
      shiftedPartialReflection_integral_left_zero τ L hτ (fun _ x => x ^ 2) (by norm_num) f
    have h_right_eq :
        ∫ t in (τ - L)..L, (shiftedPartialReflection τ L f t) ^ 2 =
          ∫ t in (τ - L)..L, (f t) ^ 2 := by
      rw [shiftedPartialReflection_integral_right_eq τ L hτL (fun _ x => x ^ 2) f]
      have hcomp := intervalIntegral.integral_comp_sub_left
        (f := fun u => (f u) ^ 2) (a := τ - L) (b := L) τ
      have hlim : τ - (τ - L) = L := by ring
      rw [hlim] at hcomp
      exact hcomp
    have h_split_rhs :
        ∫ t in (-L)..L, (f t) ^ 2 =
          (∫ t in (-L)..(τ - L), (f t) ^ 2) + ∫ t in (τ - L)..L, (f t) ^ 2 :=
      (intervalIntegral.integral_add_adjacent_intervals hf2_left hf2_right).symm
    have h_nonneg_left : 0 ≤ ∫ t in (-L)..(τ - L), (f t) ^ 2 :=
      intervalIntegral.integral_nonneg hle1 (fun _ _ => sq_nonneg _)
    linarith [h_split_lhs, h_left_zero, h_right_eq, h_split_rhs, h_nonneg_left]
  · have h_empty : ∀ t : ℝ, ¬ (τ - L ≤ t ∧ t ≤ L) := fun t h => hτL (by linarith [h.1, h.2])
    have hf0 : shiftedPartialReflection τ L f = 0 := by
      ext t; exact shiftedPartialReflection_eq_zero_of_not_mem f (h_empty t)
    have h_lhs_zero : ∫ t in (-L)..L, (shiftedPartialReflection τ L f t) ^ 2 = 0 := by
      rw [hf0]
      simp
    rw [h_lhs_zero]
    exact intervalIntegral.integral_nonneg (by linarith) (fun _ _ => sq_nonneg _)

/-! ## Part 2: Exact Step-Comb IBP Decomposition Theorem -/

private lemma integrable_indicator_Ioc_mul {L τ : ℝ} (hL : 0 ≤ L)
    (C' : ℝ → ℝ) (hint : IntervalIntegrable C' volume 0 (2 * L)) :
    IntervalIntegrable (fun s => (Set.Ioc τ (2 * L)).indicator (fun _ => (1 : ℝ)) s * C' s)
      volume 0 (2 * L) := by
  have h2L : (0 : ℝ) ≤ 2 * L := by linarith
  rw [intervalIntegrable_iff_integrableOn_Ioc_of_le h2L] at hint ⊢
  have h_eq : (fun s => (Set.Ioc τ (2 * L)).indicator (fun _ => (1 : ℝ)) s * C' s) =
      (Set.Ioc τ (2 * L)).indicator C' := by
    ext s
    by_cases hs : s ∈ Set.Ioc τ (2 * L) <;> simp [hs]
  rw [h_eq]
  exact hint.indicator measurableSet_Ioc

/-- Single step-comb IBP evaluation:
`-∫_0^{2L} 1_{(τ, 2L]}(s) C'(s) ds = C(τ)` when `0 ≤ τ ≤ 2L` and `C(2L) = 0`. -/
theorem single_step_comb_ibp_eq {L τ : ℝ} (hL : 0 ≤ L) (hτ0 : 0 ≤ τ) (hτL : τ ≤ 2 * L)
    {C C' : ℝ → ℝ}
    (hderiv : ∀ s ∈ Set.Icc (0 : ℝ) (2 * L), HasDerivAt C (C' s) s)
    (hint : IntervalIntegrable C' volume 0 (2 * L))
    (hC_end : C (2 * L) = 0) :
    -∫ s in (0 : ℝ)..(2 * L), (Set.Ioc τ (2 * L)).indicator (fun _ => (1 : ℝ)) s * C' s = C τ := by
  have h2L : (0 : ℝ) ≤ 2 * L := by linarith
  have h_eq : (fun s => (Set.Ioc τ (2 * L)).indicator (fun _ => (1 : ℝ)) s * C' s) =
      (Set.Ioc τ (2 * L)).indicator C' := by
    ext s
    by_cases hs : s ∈ Set.Ioc τ (2 * L) <;> simp [hs]
  have hint_sub : IntervalIntegrable C' volume τ (2 * L) := by
    apply hint.mono_set
    rw [Set.uIcc_of_le hτL, Set.uIcc_of_le h2L]
    exact Set.Icc_subset_Icc hτ0 le_rfl
  have h_ftc : ∫ s in τ..(2 * L), C' s = C (2 * L) - C τ := by
    apply intervalIntegral.integral_eq_sub_of_hasDerivAt _ hint_sub
    intro s hs
    rw [Set.uIcc_of_le hτL] at hs
    exact hderiv s ⟨hτ0.trans hs.1, hs.2⟩
  have h_int_eq :
      ∫ s in (0 : ℝ)..(2 * L), (Set.Ioc τ (2 * L)).indicator (fun _ => (1 : ℝ)) s * C' s =
        ∫ s in τ..(2 * L), C' s := by
    rw [h_eq, intervalIntegral.integral_of_le h2L, intervalIntegral.integral_of_le hτL,
      MeasureTheory.setIntegral_indicator measurableSet_Ioc]
    congr 1
    rw [Set.Ioc_inter_Ioc, max_eq_right hτ0, min_self]
  rw [h_int_eq, h_ftc, hC_end, zero_sub, neg_neg]

/-- Exact finite step-comb IBP decomposition theorem:
`-∫_0^{2L} (∑ n ∈ S, w n * 1_{(τ n, 2L]}(s)) C'(s) ds = ∑ n ∈ S, w n * C(τ n)` when `C(2L) = 0`. -/
theorem step_comb_ibp_decomposition {ι : Type*} (S : Finset ι) (w τ : ι → ℝ)
    {L : ℝ} (hL : 0 ≤ L) (hτ_mem : ∀ n ∈ S, 0 ≤ τ n ∧ τ n ≤ 2 * L)
    {C C' : ℝ → ℝ}
    (hderiv : ∀ s ∈ Set.Icc (0 : ℝ) (2 * L), HasDerivAt C (C' s) s)
    (hint : IntervalIntegrable C' volume 0 (2 * L))
    (hC_end : C (2 * L) = 0) :
    -∫ s in (0 : ℝ)..(2 * L),
        (∑ n ∈ S, w n * (Set.Ioc (τ n) (2 * L)).indicator (fun _ => (1 : ℝ)) s) * C' s =
      ∑ n ∈ S, w n * C (τ n) := by
  have h_sum_int :
      (fun s => (∑ n ∈ S, w n * (Set.Ioc (τ n) (2 * L)).indicator (fun _ => (1 : ℝ)) s) * C' s) =
        fun s => ∑ n ∈ S, w n * ((Set.Ioc (τ n) (2 * L)).indicator (fun _ => (1 : ℝ)) s * C' s) := by
    ext s
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun n _ => by ring
  have h_integrable : ∀ n ∈ S,
      IntervalIntegrable
        (fun s => w n * ((Set.Ioc (τ n) (2 * L)).indicator (fun _ => (1 : ℝ)) s * C' s))
        volume 0 (2 * L) := fun n hn =>
    (integrable_indicator_Ioc_mul hL C' hint).const_mul (w n)
  rw [h_sum_int, intervalIntegral.integral_finsetSum h_integrable]
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun n hn => ?_
  rw [intervalIntegral.integral_const_mul]
  have h1 := single_step_comb_ibp_eq hL (hτ_mem n hn).1 (hτ_mem n hn).2 hderiv hint hC_end
  calc
    -(w n * ∫ s in (0 : ℝ)..(2 * L),
        (Set.Ioc (τ n) (2 * L)).indicator (fun _ => (1 : ℝ)) s * C' s)
        = w n * (-∫ s in (0 : ℝ)..(2 * L),
            (Set.Ioc (τ n) (2 * L)).indicator (fun _ => (1 : ℝ)) s * C' s) := by ring
    _ = w n * C (τ n) := by rw [h1]

/-- Combined Archimedean + arithmetic IBP split `K_1 = K_1^{Arch} + K_1^{arith}` on `[0, 2L]`. -/
theorem k1_arch_arith_step_comb_decomposition {ι : Type*} (S : Finset ι) (w τ : ι → ℝ)
    {L : ℝ} (hL : 0 ≤ L) (hτ_mem : ∀ n ∈ S, 0 ≤ τ n ∧ τ n ≤ 2 * L)
    {Arch C C' : ℝ → ℝ}
    (hArch : IntervalIntegrable (fun s => Arch s * C' s) volume 0 (2 * L))
    (hderiv : ∀ s ∈ Set.Icc (0 : ℝ) (2 * L), HasDerivAt C (C' s) s)
    (hint : IntervalIntegrable C' volume 0 (2 * L))
    (hC_end : C (2 * L) = 0) :
    ∫ s in (0 : ℝ)..(2 * L),
        (Arch s - ∑ n ∈ S, w n * (Set.Ioc (τ n) (2 * L)).indicator (fun _ => (1 : ℝ)) s) * C' s =
      (∫ s in (0 : ℝ)..(2 * L), Arch s * C' s) + ∑ n ∈ S, w n * C (τ n) := by
  have h_step_int :
      IntervalIntegrable
        (fun s => (∑ n ∈ S, w n * (Set.Ioc (τ n) (2 * L)).indicator (fun _ => (1 : ℝ)) s) * C' s)
        volume 0 (2 * L) := by
    have h_eq :
        (fun s => (∑ n ∈ S, w n * (Set.Ioc (τ n) (2 * L)).indicator (fun _ => (1 : ℝ)) s) * C' s) =
          ∑ n ∈ S, fun s => w n * ((Set.Ioc (τ n) (2 * L)).indicator (fun _ => (1 : ℝ)) s * C' s) := by
      ext s
      rw [Finset.sum_mul, Finset.sum_apply]
      refine Finset.sum_congr rfl fun n _ => by ring
    rw [h_eq]
    exact IntervalIntegrable.sum S fun n hn =>
      (integrable_indicator_Ioc_mul hL C' hint).const_mul (w n)
  have h_sub_fun :
      (fun s => (Arch s -
          ∑ n ∈ S, w n * (Set.Ioc (τ n) (2 * L)).indicator (fun _ => (1 : ℝ)) s) * C' s) =
        fun s => Arch s * C' s -
          (∑ n ∈ S, w n * (Set.Ioc (τ n) (2 * L)).indicator (fun _ => (1 : ℝ)) s) * C' s := by
    ext s; ring
  rw [h_sub_fun, intervalIntegral.integral_sub hArch h_step_int]
  have h_comb := step_comb_ibp_decomposition S w τ hL hτ_mem hderiv hint hC_end
  linarith

/-! ## Part 3: Intrinsic `ω = 0` Parity-Schur Pole Cancellation -/

/-- Even and odd parity eigenvectors of a symmetric involution `R` are orthogonal. -/
theorem parity_reflection_even_odd_orthogonal {H : Type*}
    [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (R : H → H) (hR_symm : ∀ x y : H, ⟪R x, y⟫_ℝ = ⟪x, R y⟫_ℝ)
    {p u : H} (hp : R p = p) (hu : R u = -u) :
    ⟪p, u⟫_ℝ = 0 := by
  have h_eq : ⟪p, u⟫_ℝ = -⟪p, u⟫_ℝ := by
    calc
      ⟪p, u⟫_ℝ = ⟪R p, u⟫_ℝ := by rw [hp]
      _ = ⟪p, R u⟫_ℝ := hR_symm p u
      _ = ⟪p, -u⟫_ℝ := by rw [hu]
      _ = -⟪p, u⟫_ℝ := inner_neg_right p u
  linarith

/-- Intrinsic `ω = 0` pole cancellation by parity:
if `⟪p_even, u_odd⟫_ℝ = 0` (exact even-odd orthogonality under parity `R_L`), then the `ω⁻¹`
singular pole in the finite-`ω` perturbation pairing
`⟪p_even + ω • q, u_even + ω⁻¹ • u_odd⟫_ℝ` vanishes identically for all `ω ≠ 0`, yielding the
regular limit `⟪p_even, u_even⟫_ℝ + ⟪q, u_odd⟫_ℝ` as `ω → 0`. -/
theorem intrinsic_omega_zero_pole_cancels_by_parity {H : Type*}
    [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (p_even q u_even u_odd : H) (h_orth : ⟪p_even, u_odd⟫_ℝ = 0) :
    (∀ ω : ℝ, ω ≠ 0 →
      ⟪p_even + ω • q, u_even + ω⁻¹ • u_odd⟫_ℝ =
        (⟪p_even, u_even⟫_ℝ + ⟪q, u_odd⟫_ℝ) + ω * ⟪q, u_even⟫_ℝ) ∧
    Tendsto (fun ω : ℝ => ⟪p_even + ω • q, u_even + ω⁻¹ • u_odd⟫_ℝ) (𝓝[{0}ᶜ] 0)
      (𝓝 (⟪p_even, u_even⟫_ℝ + ⟪q, u_odd⟫_ℝ)) := by
  have h_alg : ∀ ω : ℝ, ω ≠ 0 →
      ⟪p_even + ω • q, u_even + ω⁻¹ • u_odd⟫_ℝ =
        (⟪p_even, u_even⟫_ℝ + ⟪q, u_odd⟫_ℝ) + ω * ⟪q, u_even⟫_ℝ := by
    intro ω hω
    calc
      ⟪p_even + ω • q, u_even + ω⁻¹ • u_odd⟫_ℝ
          = ⟪p_even, u_even⟫_ℝ + ⟪p_even, ω⁻¹ • u_odd⟫_ℝ +
              ⟪ω • q, u_even⟫_ℝ + ⟪ω • q, ω⁻¹ • u_odd⟫_ℝ := by
            simp only [inner_add_left, inner_add_right]
            ring
      _ = ⟪p_even, u_even⟫_ℝ + ω⁻¹ * ⟪p_even, u_odd⟫_ℝ +
              ω * ⟪q, u_even⟫_ℝ + (ω * ω⁻¹) * ⟪q, u_odd⟫_ℝ := by
            simp only [real_inner_smul_left, real_inner_smul_right]
            ring
      _ = (⟪p_even, u_even⟫_ℝ + ⟪q, u_odd⟫_ℝ) + ω * ⟪q, u_even⟫_ℝ := by
            rw [h_orth, mul_inv_cancel₀ hω]
            ring
  refine ⟨h_alg, ?_⟩
  have h_tendsto_aff :
      Tendsto (fun ω : ℝ => (⟪p_even, u_even⟫_ℝ + ⟪q, u_odd⟫_ℝ) + ω * ⟪q, u_even⟫_ℝ) (𝓝[{0}ᶜ] 0)
        (𝓝 (⟪p_even, u_even⟫_ℝ + ⟪q, u_odd⟫_ℝ)) := by
    have h_cont :
        Continuous (fun ω : ℝ => (⟪p_even, u_even⟫_ℝ + ⟪q, u_odd⟫_ℝ) + ω * ⟪q, u_even⟫_ℝ) := by
      fun_prop
    have h0 :
        Tendsto (fun ω : ℝ => (⟪p_even, u_even⟫_ℝ + ⟪q, u_odd⟫_ℝ) + ω * ⟪q, u_even⟫_ℝ) (𝓝 0)
          (𝓝 ((⟪p_even, u_even⟫_ℝ + ⟪q, u_odd⟫_ℝ) + 0 * ⟪q, u_even⟫_ℝ)) :=
      h_cont.tendsto 0
    simp only [zero_mul, add_zero] at h0
    exact h0.mono_left nhdsWithin_le_nhds
  refine h_tendsto_aff.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with ω hω
  exact (h_alg ω (Set.mem_compl_singleton_iff.mp hω)).symm

/-- Exact finite-block `ω = 0` parity-Schur algebraic solution verifying that the pure `ω = 0`
pair `(ψ_even, ψ_odd)` defined by `ψ_odd = K_{--}⁻¹ b_-`, `ψ_even = (1/2)(b_+ - K_{+-} ψ_odd)`
solves the upper-triangular `ω = 0` Schur system cleanly with zero `ω > 0` regularizer. -/
theorem intrinsic_omega_zero_parity_schur_block_solution {n m : ℕ} {K : Type*} [Field K]
    [CharZero K]
    (K_mm : Matrix (Fin m) (Fin m) K) (hK_mm : K_mm.det ≠ 0)
    (K_pm : Matrix (Fin n) (Fin m) K)
    (b_p : Fin n → K) (b_m : Fin m → K) :
    let ψ_odd : Fin m → K := K_mm⁻¹ *ᵥ b_m
    let ψ_even : Fin n → K := ((1 / 2 : K)) • (b_p - K_pm *ᵥ ψ_odd)
    (2 : K) • ψ_even + K_pm *ᵥ ψ_odd = b_p ∧ K_mm *ᵥ ψ_odd = b_m := by
  intro ψ_odd ψ_even
  refine ⟨?_, ?_⟩
  · dsimp [ψ_even]
    ext i
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Pi.sub_apply]
    ring
  · dsimp [ψ_odd]
    rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv K_mm (isUnit_iff_ne_zero.mpr hK_mm),
      Matrix.one_mulVec]

/-! ## Part 4: Archimedean-Preconditioned Relative Determinant & Scale Cancellation -/

/-- Exact relative Fredholm determinant factorization on finite matrices:
`det (A₀⁻¹ * A) = det (1 + A₀⁻¹ * (A - A₀))` whenever `A₀` is invertible. -/
theorem archimedean_relative_det_factorization {n : ℕ} {K : Type*} [Field K]
    (A₀ A : Matrix (Fin n) (Fin n) K) (hA₀ : A₀.det ≠ 0) :
    (A₀⁻¹ * A).det = (1 + A₀⁻¹ * (A - A₀)).det := by
  have h_inv : A₀⁻¹ * A₀ = 1 :=
    Matrix.nonsing_inv_mul A₀ (isUnit_iff_ne_zero.mpr hA₀)
  congr 1
  calc
    A₀⁻¹ * A = 1 + A₀⁻¹ * A - A₀⁻¹ * A₀ := by rw [h_inv]; abel
    _ = 1 + (A₀⁻¹ * A - A₀⁻¹ * A₀) := by rw [add_sub_assoc]
    _ = 1 + A₀⁻¹ * (A - A₀) := by rw [Matrix.mul_sub]

/-- Multiplicative determinant ratio identity:
`det (1 + A₀⁻¹ * (A - A₀)) = det A / det A₀`. -/
theorem archimedean_relative_det_eq_div {n : ℕ} {K : Type*} [Field K]
    (A₀ A : Matrix (Fin n) (Fin n) K) (hA₀ : A₀.det ≠ 0) :
    (1 + A₀⁻¹ * (A - A₀)).det = A.det / A₀.det := by
  rw [← archimedean_relative_det_factorization A₀ A hA₀, Matrix.det_mul, Matrix.det_nonsing_inv,
    Ring.inverse_eq_inv, inv_mul_eq_div]

/-- Exact parity-block relative determinant ratio `R_{0,int}` equals raw parity determinant ratio
divided by the pure Archimedean parity determinant ratio. -/
theorem archimedean_preconditioned_R0_ratio_eq {n m : ℕ} {K : Type*} [Field K]
    (Ka_pp Kr_pp : Matrix (Fin n) (Fin n) K) (Ka_mm Kr_mm : Matrix (Fin m) (Fin m) K)
    (hKa_pp : Ka_pp.det ≠ 0) (hKa_mm : Ka_mm.det ≠ 0)
    (hKt_pp : (Ka_pp + Kr_pp).det ≠ 0) :
    (1 + Ka_mm⁻¹ * Kr_mm).det / (1 + Ka_pp⁻¹ * Kr_pp).det =
      ((Ka_mm + Kr_mm).det / (Ka_pp + Kr_pp).det) / (Ka_mm.det / Ka_pp.det) := by
  have h1 : Ka_mm + Kr_mm - Ka_mm = Kr_mm := add_sub_cancel_left Ka_mm Kr_mm
  have h2 : Ka_pp + Kr_pp - Ka_pp = Kr_pp := add_sub_cancel_left Ka_pp Kr_pp
  have hmm := archimedean_relative_det_eq_div Ka_mm (Ka_mm + Kr_mm) hKa_mm
  have hpp := archimedean_relative_det_eq_div Ka_pp (Ka_pp + Kr_pp) hKa_pp
  rw [h1] at hmm
  rw [h2] at hpp
  rw [hmm, hpp]
  field_simp [hKa_pp, hKa_mm, hKt_pp]

/-- Exact boundary-layer `1 / ln M` truncation scale factor cancellation:
common positive boundary-layer drift factor `c_M` cancels identically in `m_M / m_{Arch, M}`. -/
theorem archimedean_boundary_layer_scale_cancellation {K : Type*} [Field K]
    (c_M m_int m_arch_int : K) (hc : c_M ≠ 0) :
    (c_M * m_int) / (c_M * m_arch_int) = m_int / m_arch_int := by
  by_cases ha : m_arch_int = 0
  · simp [ha]
  · field_simp [hc, ha]

/-! ## Part 5: RH-Free Positivity Implication for Critical-Line Zeros -/

/-- Explicit polynomial-Gaussian Weil test family parameterized by center `γ₀ : ℝ` and width `α : ℝ`:
`Φ_{γ₀, α}(s) = ((s - 1/2)/I - γ₀)^2 * exp(-α * ((s - 1/2)/I - γ₀)^2)`. -/
def weilGaussianPolyTest (γ₀ α : ℝ) (s : ℂ) : ℂ :=
  let w : ℂ := (s - (1 / 2 : ℂ)) / Complex.I - (γ₀ : ℂ)
  w ^ 2 * Complex.exp (-(α : ℂ) * w ^ 2)

/-- Every `weilGaussianPolyTest γ₀ α` is real and nonnegative on the critical line `Re(s) = 1/2`. -/
theorem weilGaussianPolyTest_critical_line_nonneg (γ₀ α t : ℝ) :
    0 ≤ (weilGaussianPolyTest γ₀ α ((1 / 2 : ℂ) + Complex.I * (t : ℂ))).re := by
  have hw : ((1 / 2 : ℂ) + Complex.I * (t : ℂ) - (1 / 2 : ℂ)) / Complex.I - (γ₀ : ℂ) =
      ((t - γ₀ : ℝ) : ℂ) := by
    have h1 : (1 / 2 : ℂ) + Complex.I * (t : ℂ) - (1 / 2 : ℂ) = Complex.I * (t : ℂ) := by ring
    rw [h1, mul_div_cancel_left₀ _ Complex.I_ne_zero]
    push_cast
    ring
  dsimp [weilGaussianPolyTest]
  rw [hw]
  have hreal : ((t - γ₀ : ℝ) : ℂ) ^ 2 * Complex.exp (-(α : ℂ) * ((t - γ₀ : ℝ) : ℂ) ^ 2) =
      (((t - γ₀) ^ 2 * Real.exp (-α * (t - γ₀) ^ 2) : ℝ) : ℂ) := by
    have hexp_arg : -(α : ℂ) * ((t - γ₀ : ℝ) : ℂ) ^ 2 = ((-α * (t - γ₀) ^ 2 : ℝ) : ℂ) := by
      push_cast
      ring
    rw [hexp_arg, ← Complex.ofReal_pow, ← Complex.ofReal_exp, ← Complex.ofReal_mul]
  rw [hreal, Complex.ofReal_re]
  exact mul_nonneg (sq_nonneg _) (Real.exp_pos _).le

/-- Simultaneous Dirichlet-pigeonhole phase alignment on any finite set of real frequencies `θ`:
for every finite `S` and threshold `H`, there exists `α ≥ max H 1` such that `cos(α * θ k) ≥ 1/2`
simultaneously for all `k ∈ S`. -/
theorem simultaneous_cos_lower_bound (S : Finset ℕ) (θ : ℕ → ℝ) (H : ℝ) :
    ∃ α : ℝ, max H 1 ≤ α ∧ ∀ k ∈ S, (1 / 2 : ℝ) ≤ Real.cos (α * θ k) := by
  set H₀ : ℝ := max H 1
  have hH₀_pos : 0 < H₀ := lt_of_lt_of_le zero_lt_one (le_max_right H 1)
  by_cases hS : S.Nonempty
  · set d : ℕ := S.card
    set N : ℕ := 6 ^ d + 1
    let bucketFn : Fin N → (↥S → Fin 6) := fun n k =>
      let z : ℝ := (n : ℝ) * H₀ * θ k.1 / (2 * Real.pi)
      have hz0 : 0 ≤ (⌊(6 : ℝ) * Int.fract z⌋).toNat := Nat.zero_le _
      have hz_floor0 : 0 ≤ ⌊(6 : ℝ) * Int.fract z⌋ :=
        Int.floor_nonneg.mpr (mul_nonneg (by norm_num) (Int.fract_nonneg z))
      have hz_floor6 : ⌊(6 : ℝ) * Int.fract z⌋ < 6 :=
        Int.floor_lt.mpr (by
          have hf := Int.fract_lt_one z
          norm_cast
          linarith)
      ⟨(⌊(6 : ℝ) * Int.fract z⌋).toNat, by omega⟩
    have hcard : Fintype.card (↥S → Fin 6) < Fintype.card (Fin N) := by
      rw [Fintype.card_fun, Fintype.card_coe, Fintype.card_fin, Fintype.card_fin]
      exact Nat.lt_succ_self (6 ^ d)
    obtain ⟨n₁, n₂, hne, hbeq⟩ := Fintype.exists_ne_map_eq_of_card_lt bucketFn hcard
    have hn_order : (n₁ : ℕ) < (n₂ : ℕ) ∨ (n₂ : ℕ) < (n₁ : ℕ) :=
      lt_or_gt_of_ne (Fin.val_ne_of_ne hne)
    obtain ⟨a, b, hab, hba_eq⟩ :
        ∃ a b : Fin N, (a : ℕ) < (b : ℕ) ∧ bucketFn a = bucketFn b := by
      rcases hn_order with hlt | hgt
      · exact ⟨n₁, n₂, hlt, hbeq⟩
      · exact ⟨n₂, n₁, hgt, hbeq.symm⟩
    set m : ℕ := (b : ℕ) - (a : ℕ)
    have hm1 : 1 ≤ m := Nat.sub_pos_of_lt hab
    set α : ℝ := (m : ℝ) * H₀
    refine ⟨α, ?_, ?_⟩
    · have hm_real : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm1
      nlinarith
    · intro k hk
      let z₁ : ℝ := (a : ℝ) * H₀ * θ k / (2 * Real.pi)
      let z₂ : ℝ := (b : ℝ) * H₀ * θ k / (2 * Real.pi)
      have h_bkt := congrArg (fun f => (f ⟨k, hk⟩).val) hba_eq
      dsimp [bucketFn] at h_bkt
      have hf1 : 0 ≤ ⌊(6 : ℝ) * Int.fract z₁⌋ :=
        Int.floor_nonneg.mpr (mul_nonneg (by norm_num) (Int.fract_nonneg z₁))
      have hf2 : 0 ≤ ⌊(6 : ℝ) * Int.fract z₂⌋ :=
        Int.floor_nonneg.mpr (mul_nonneg (by norm_num) (Int.fract_nonneg z₂))
      have hfloor_eq : ⌊(6 : ℝ) * Int.fract z₁⌋ = ⌊(6 : ℝ) * Int.fract z₂⌋ := by
        zify at h_bkt
        rwa [Int.toNat_of_nonneg hf1, Int.toNat_of_nonneg hf2] at h_bkt
      have h_fdiff : |Int.fract z₂ - Int.fract z₁| ≤ 1 / 6 := by
        have h1_lo : (⌊(6 : ℝ) * Int.fract z₁⌋ : ℝ) ≤ 6 * Int.fract z₁ := Int.floor_le _
        have h1_hi : 6 * Int.fract z₁ < (⌊(6 : ℝ) * Int.fract z₁⌋ : ℝ) + 1 :=
          Int.lt_floor_add_one _
        have h2_lo : (⌊(6 : ℝ) * Int.fract z₂⌋ : ℝ) ≤ 6 * Int.fract z₂ := Int.floor_le _
        have h2_hi : 6 * Int.fract z₂ < (⌊(6 : ℝ) * Int.fract z₂⌋ : ℝ) + 1 :=
          Int.lt_floor_add_one _
        rw [← hfloor_eq] at h2_lo h2_hi
        rw [abs_sub_le_iff]
        constructor <;> linarith
      set p : ℤ := ⌊z₂⌋ - ⌊z₁⌋
      set φ : ℝ := α * θ k - (p : ℝ) * (2 * Real.pi)
      have hz_diff : z₂ - z₁ = α * θ k / (2 * Real.pi) := by
        dsimp [z₁, z₂, α, m]
        rw [Nat.cast_sub hab.le]
        ring
      have h_diff_fract : (z₂ - z₁) - ((⌊z₂⌋ : ℝ) - (⌊z₁⌋ : ℝ)) = Int.fract z₂ - Int.fract z₁ := by
        linarith [Int.floor_add_fract z₁, Int.floor_add_fract z₂]
      have h_φ_eq : φ = (2 * Real.pi) * (Int.fract z₂ - Int.fract z₁) := by
        have hpi0 : (2 * Real.pi) ≠ 0 := by positivity
        dsimp [φ, p]
        calc
          α * θ k - (((⌊z₂⌋ - ⌊z₁⌋ : ℤ) : ℝ)) * (2 * Real.pi)
              = (2 * Real.pi) * (α * θ k / (2 * Real.pi) - ((⌊z₂⌋ : ℝ) - (⌊z₁⌋ : ℝ))) := by
                push_cast; field_simp [hpi0]
          _ = (2 * Real.pi) * ((z₂ - z₁) - ((⌊z₂⌋ : ℝ) - (⌊z₁⌋ : ℝ))) := by rw [hz_diff]
          _ = (2 * Real.pi) * (Int.fract z₂ - Int.fract z₁) := by rw [h_diff_fract]
      have h_abs_φ : |φ| ≤ Real.pi / 3 := by
        rw [h_φ_eq, abs_mul, abs_of_pos (by positivity : 0 < 2 * Real.pi)]
        calc
          (2 * Real.pi) * |Int.fract z₂ - Int.fract z₁|
              ≤ (2 * Real.pi) * (1 / 6) :=
                mul_le_mul_of_nonneg_left h_fdiff (by positivity)
          _ = Real.pi / 3 := by ring
      have h_cos_eq : Real.cos (α * θ k) = Real.cos φ := by
        have hsum : α * θ k = φ + (p : ℝ) * (2 * Real.pi) := by dsimp [φ]; ring
        rw [hsum, Real.cos_add_int_mul_two_pi]
      rw [h_cos_eq, ← Real.cos_abs, ← Real.cos_pi_div_three]
      exact Real.cos_le_cos_of_nonneg_of_le_pi (abs_nonneg φ) (by linarith [Real.pi_pos]) h_abs_φ
  · refine ⟨H₀, le_rfl, fun k hk => False.elim (hS ⟨k, hk⟩)⟩

private lemma weilGaussianPolyTest_formula (γ₀ α : ℝ) (s : ℂ) :
    let δ : ℝ := s.re - 1 / 2
    let γ : ℝ := s.im
    let E : ℝ := δ ^ 2 - (γ - γ₀) ^ 2
    let θ : ℝ := -2 * (γ - γ₀) * δ
    ‖weilGaussianPolyTest γ₀ α s‖ = ((γ - γ₀) ^ 2 + δ ^ 2) * Real.exp (α * E) ∧
    (weilGaussianPolyTest γ₀ α s).re =
      Real.exp (α * E) * (-E * Real.cos (α * θ) + θ * Real.sin (α * θ)) := by
  intro δ γ E θ
  set w : ℂ := (s - (1 / 2 : ℂ)) / Complex.I - (γ₀ : ℂ)
  have hw_re : w.re = γ - γ₀ := by
    dsimp [w, γ]
    simp [div_eq_mul_inv, Complex.inv_I]
  have hw_im : w.im = -δ := by
    dsimp [w, δ]
    simp [div_eq_mul_inv, Complex.inv_I]
  have hw2_re : (w ^ 2).re = -E := by
    rw [sq, Complex.mul_re, hw_re, hw_im]
    dsimp [E]
    ring
  have hw2_im : (w ^ 2).im = θ := by
    rw [sq, Complex.mul_im, hw_re, hw_im]
    dsimp [θ]
    ring
  have hnorm_w2 : ‖w ^ 2‖ = (γ - γ₀) ^ 2 + δ ^ 2 := by
    rw [norm_pow, Complex.norm_def, Real.sq_sqrt (Complex.normSq_nonneg w),
      Complex.normSq_apply, hw_re, hw_im]
    ring
  have hexp_re : (-(α : ℂ) * w ^ 2).re = α * E := by
    rw [Complex.mul_re, Complex.neg_re, Complex.neg_im, Complex.ofReal_re, Complex.ofReal_im,
      hw2_re, hw2_im]
    ring
  have hexp_im : (-(α : ℂ) * w ^ 2).im = -(α * θ) := by
    rw [Complex.mul_im, Complex.neg_re, Complex.neg_im, Complex.ofReal_re, Complex.ofReal_im,
      hw2_re, hw2_im]
    ring
  refine ⟨?_, ?_⟩
  · dsimp [weilGaussianPolyTest]
    change ‖w ^ 2 * Complex.exp (-(α : ℂ) * w ^ 2)‖ = _
    rw [norm_mul, Complex.norm_exp, hnorm_w2, hexp_re]
  · dsimp [weilGaussianPolyTest]
    change (w ^ 2 * Complex.exp (-(α : ℂ) * w ^ 2)).re = _
    rw [Complex.mul_re, Complex.exp_re, Complex.exp_im, hw2_re, hw2_im, hexp_re, hexp_im,
      Real.cos_neg, Real.sin_neg]
    ring

private lemma weil_ties_sum_le
    (Ties : Finset ℕ) (hTies_ne : Ties.Nonempty)
    (ρ : ℕ → ℂ) (δ γ E θ : ℕ → ℝ) (γ_star δ_sup E_max E_cut α : ℝ)
    (hE_max_ge_cut : E_cut < E_max)
    (hE_cut_eq : E_cut = (98 / 100 : ℝ) * δ_sup ^ 2)
    (h_mem : ∀ k ∈ Ties,
      E_cut ≤ E k ∧ E k = E_max ∧ E k = (δ k) ^ 2 - (γ k - γ_star) ^ 2 ∧
        θ k = -2 * (γ k - γ_star) * δ k ∧ (δ k) ^ 2 ≤ δ_sup ^ 2)
    (h_re : ∀ k ∈ Ties, (weilGaussianPolyTest γ_star α (ρ k)).re =
      Real.exp (α * E k) * (-E k * Real.cos (α * θ k) + θ k * Real.sin (α * θ k)))
    (h_cos : ∀ k ∈ Ties, (1 / 2 : ℝ) ≤ Real.cos (α * θ k)) :
    Real.exp (-α * E_max) * ∑ k ∈ Ties, (weilGaussianPolyTest γ_star α (ρ k)).re ≤
      -(19 / 100 : ℝ) * δ_sup ^ 2 := by
  rw [Finset.mul_sum]
  have h_each : ∀ k ∈ Ties,
      Real.exp (-α * E_max) * (weilGaussianPolyTest γ_star α (ρ k)).re ≤
        -(19 / 100 : ℝ) * δ_sup ^ 2 := by
    intro k hk
    obtain ⟨hk_F, hk_E, hk_Edef, hk_θ, hδ_sq⟩ := h_mem k hk
    have h_mul_exp :
        Real.exp (-α * E_max) * (weilGaussianPolyTest γ_star α (ρ k)).re =
          -E_max * Real.cos (α * θ k) + θ k * Real.sin (α * θ k) := by
      rw [h_re k hk, hk_E, ← mul_assoc, ← Real.exp_add]
      have hz : -α * E_max + α * E_max = 0 := by ring
      rw [hz, Real.exp_zero, one_mul]
    have h_Emax_neg : -E_max ≤ -(98 / 100 : ℝ) * δ_sup ^ 2 := by linarith
    have h_cos_ge : (1 / 2 : ℝ) ≤ Real.cos (α * θ k) := h_cos k hk
    have h_term1 : -E_max * Real.cos (α * θ k) ≤ -(49 / 100 : ℝ) * δ_sup ^ 2 := by
      have h1 : -E_max * Real.cos (α * θ k) ≤ (-(98 / 100 : ℝ) * δ_sup ^ 2) * Real.cos (α * θ k) :=
        mul_le_mul_of_nonneg_right h_Emax_neg (by linarith)
      have h2 : (-(98 / 100 : ℝ) * δ_sup ^ 2) * Real.cos (α * θ k) ≤
          (-(98 / 100 : ℝ) * δ_sup ^ 2) * (1 / 2 : ℝ) := by
        have hneg : -(98 / 100 : ℝ) * δ_sup ^ 2 ≤ 0 := by nlinarith [sq_nonneg δ_sup]
        exact mul_le_mul_of_nonpos_left h_cos_ge hneg
      linarith
    have h_y_sq : (θ k) ^ 2 ≤ ((3 / 10 : ℝ) * δ_sup ^ 2) ^ 2 := by
      have hγ_sq : (γ k - γ_star) ^ 2 ≤ (2 / 100 : ℝ) * δ_sup ^ 2 := by linarith
      rw [hk_θ]
      calc
        (-2 * (γ k - γ_star) * δ k) ^ 2
            = 4 * ((γ k - γ_star) ^ 2 * (δ k) ^ 2) := by ring
        _ ≤ 4 * (((2 / 100 : ℝ) * δ_sup ^ 2) * δ_sup ^ 2) :=
            mul_le_mul_of_nonneg_left
              (mul_le_mul hγ_sq hδ_sq (sq_nonneg _) (by positivity)) (by norm_num)
        _ ≤ ((3 / 10 : ℝ) * δ_sup ^ 2) ^ 2 := by nlinarith [sq_nonneg (δ_sup ^ 2)]
    have h_abs_y : |θ k| ≤ (3 / 10 : ℝ) * δ_sup ^ 2 :=
      le_of_sq_le_sq (by rwa [sq_abs]) (by positivity)
    have h_term2 : θ k * Real.sin (α * θ k) ≤ (3 / 10 : ℝ) * δ_sup ^ 2 := by
      calc
        θ k * Real.sin (α * θ k) ≤ |θ k * Real.sin (α * θ k)| := le_abs_self _
        _ = |θ k| * |Real.sin (α * θ k)| := abs_mul _ _
        _ ≤ ((3 / 10 : ℝ) * δ_sup ^ 2) * 1 :=
            mul_le_mul h_abs_y (Real.abs_sin_le_one _) (abs_nonneg _) (by positivity)
        _ = (3 / 10 : ℝ) * δ_sup ^ 2 := mul_one _
    rw [h_mul_exp]
    linarith
  obtain ⟨k_t, hk_t⟩ := hTies_ne
  calc
    ∑ k ∈ Ties, Real.exp (-α * E_max) * (weilGaussianPolyTest γ_star α (ρ k)).re
        = (Real.exp (-α * E_max) * (weilGaussianPolyTest γ_star α (ρ k_t)).re) +
            ∑ k ∈ Ties.erase k_t, Real.exp (-α * E_max) * (weilGaussianPolyTest γ_star α (ρ k)).re :=
          (Finset.add_sum_erase Ties _ hk_t).symm
    _ ≤ -(19 / 100 : ℝ) * δ_sup ^ 2 + 0 := by
          refine add_le_add (h_each k_t hk_t) (Finset.sum_nonpos fun k hk => ?_)
          have hk_t' := h_each k (Finset.mem_of_mem_erase hk)
          linarith [sq_nonneg δ_sup]
    _ = -(19 / 100 : ℝ) * δ_sup ^ 2 := add_zero _

private lemma weil_off_ties_sum_le
    (OffTies : Finset ℕ) (ρ : ℕ → ℂ) (δ γ E : ℕ → ℝ)
    (γ_star E_max Δ_off α target C_off : ℝ)
    (hC_off : C_off = ∑ k ∈ OffTies, ((γ k - γ_star) ^ 2 + (δ k) ^ 2))
    (htarget : 0 < target) (hΔ_off : 0 < Δ_off) (hα : 0 < α)
    (hH_off : C_off / (Δ_off * target) ≤ α)
    (hgap : ∀ k ∈ OffTies, E k - E_max ≤ -Δ_off)
    (hnorm : ∀ k ∈ OffTies,
      ‖weilGaussianPolyTest γ_star α (ρ k)‖ = ((γ k - γ_star) ^ 2 + (δ k) ^ 2) * Real.exp (α * E k)) :
    Real.exp (-α * E_max) * ∑ k ∈ OffTies, (weilGaussianPolyTest γ_star α (ρ k)).re ≤ target := by
  by_cases hOff : OffTies.Nonempty
  · have hC_off_nonneg : 0 ≤ C_off := by
      rw [hC_off]; exact Finset.sum_nonneg fun _ _ => by positivity
    have h_exp_off : C_off * Real.exp (-(α * Δ_off)) ≤ target := by
      have h_inv_exp : Real.exp (-(α * Δ_off)) ≤ (1 + α * Δ_off)⁻¹ := by
        rw [Real.exp_neg]
        exact inv_anti₀ (by positivity) (by linarith [Real.add_one_le_exp (α * Δ_off)])
      have h_lin : C_off ≤ target * (α * Δ_off) := by
        rw [div_le_iff₀ (by positivity)] at hH_off
        linarith
      calc
        C_off * Real.exp (-(α * Δ_off))
            ≤ C_off * (1 + α * Δ_off)⁻¹ := mul_le_mul_of_nonneg_left h_inv_exp hC_off_nonneg
        _ ≤ (target * (α * Δ_off)) * (1 + α * Δ_off)⁻¹ :=
            mul_le_mul_of_nonneg_right h_lin (by positivity)
        _ ≤ target := by
            rw [mul_assoc, ← div_eq_mul_inv]
            exact mul_le_of_le_one_right htarget.le
              (div_le_one_of_le₀ (by linarith) (by positivity))
    rw [Finset.mul_sum]
    calc
      ∑ k ∈ OffTies, Real.exp (-α * E_max) * (weilGaussianPolyTest γ_star α (ρ k)).re
          ≤ ∑ k ∈ OffTies, ((γ k - γ_star) ^ 2 + (δ k) ^ 2) * Real.exp (-(α * Δ_off)) := by
            refine Finset.sum_le_sum fun k hk => ?_
            have h1 := hnorm k hk
            have h2 : (weilGaussianPolyTest γ_star α (ρ k)).re ≤ ‖weilGaussianPolyTest γ_star α (ρ k)‖ :=
              Complex.re_le_norm _
            have hE_gap : -α * E_max + α * E k ≤ -(α * Δ_off) := by
              have h_sub := hgap k hk
              nlinarith [hα, h_sub]
            calc
              Real.exp (-α * E_max) * (weilGaussianPolyTest γ_star α (ρ k)).re
                  ≤ Real.exp (-α * E_max) * ‖weilGaussianPolyTest γ_star α (ρ k)‖ :=
                    mul_le_mul_of_nonneg_left h2 (Real.exp_pos _).le
              _ = ((γ k - γ_star) ^ 2 + (δ k) ^ 2) * Real.exp (-α * E_max + α * E k) := by
                    rw [h1, Real.exp_add]; ring
              _ ≤ ((γ k - γ_star) ^ 2 + (δ k) ^ 2) * Real.exp (-(α * Δ_off)) :=
                    mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hE_gap) (by positivity)
      _ = C_off * Real.exp (-(α * Δ_off)) := by rw [← Finset.sum_mul, ← hC_off]
      _ ≤ target := h_exp_off
  · have h_empty : OffTies = ∅ := Finset.not_nonempty_iff_eq_empty.mp hOff
    rw [h_empty, Finset.sum_empty, mul_zero]
    exact htarget.le

private lemma weil_tail_sum_le
    (F : Finset ℕ) (ρ : ℕ → ℂ) (δ γ E : ℕ → ℝ)
    (γ_star E_max E_cut Δ α target : ℝ)
    (hF : ∀ k, E_cut ≤ E k → k ∈ F)
    (hΔ : Δ = E_max - E_cut) (hΔ_pos : 0 < Δ) (htarget : 0 < target) (hα1 : 1 ≤ α)
    (h_tail_sum : Summable (fun k => ‖weilGaussianPolyTest γ_star 1 (ρ k)‖))
    (h_out_sum : Summable (fun k => if k ∈ F then 0 else (weilGaussianPolyTest γ_star α (ρ k)).re))
    (h_norm : ∀ (k : ℕ) (β : ℝ),
      ‖weilGaussianPolyTest γ_star β (ρ k)‖ = ((γ k - γ_star) ^ 2 + (δ k) ^ 2) * Real.exp (β * E k))
    (hH_tail : 1 + (Real.exp (-E_max) * ∑' k, ‖weilGaussianPolyTest γ_star 1 (ρ k)‖) / (Δ * target) ≤ α) :
    Real.exp (-α * E_max) *
        ∑' k : ℕ, (if k ∈ F then 0 else (weilGaussianPolyTest γ_star α (ρ k)).re) ≤ target := by
  let T₁ : ℝ := ∑' k : ℕ, ‖weilGaussianPolyTest γ_star 1 (ρ k)‖
  let M_tail : ℝ := Real.exp (-E_max) * T₁
  have hT₁_nonneg : 0 ≤ T₁ := tsum_nonneg fun _ => norm_nonneg _
  have hM_tail_nonneg : 0 ≤ M_tail := mul_nonneg (Real.exp_pos _).le hT₁_nonneg
  have hg_sum : Summable (fun k : ℕ =>
      (Real.exp (-E_max) * Real.exp (-((α - 1) * Δ))) * ‖weilGaussianPolyTest γ_star 1 (ρ k)‖) :=
    h_tail_sum.mul_left _
  have h_term : ∀ k : ℕ,
      Real.exp (-α * E_max) * (if k ∈ F then 0 else (weilGaussianPolyTest γ_star α (ρ k)).re) ≤
        (Real.exp (-E_max) * Real.exp (-((α - 1) * Δ))) * ‖weilGaussianPolyTest γ_star 1 (ρ k)‖ := by
    intro k
    by_cases hk : k ∈ F
    · simp only [hk, ↓reduceIte, mul_zero]
      exact mul_nonneg (mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le) (norm_nonneg _)
    · have hk_lt : E k < E_cut := lt_of_not_ge (fun hle => hk (hF k hle))
      have hfα := h_norm k α
      have hf1 := h_norm k 1
      have h_exp_cmp :
          Real.exp (-α * E_max + α * E k) ≤
            Real.exp (-E_max) * Real.exp (-((α - 1) * Δ)) * Real.exp (1 * E k) := by
        rw [← Real.exp_add, ← Real.exp_add]
        apply Real.exp_le_exp.mpr
        have h1 : (α - 1) * E k ≤ (α - 1) * (E_max - Δ) :=
          mul_le_mul_of_nonneg_left (by linarith) (by linarith)
        linarith
      simp only [hk, ↓reduceIte]
      calc
        Real.exp (-α * E_max) * (weilGaussianPolyTest γ_star α (ρ k)).re
            ≤ Real.exp (-α * E_max) * ‖weilGaussianPolyTest γ_star α (ρ k)‖ :=
              mul_le_mul_of_nonneg_left (Complex.re_le_norm _) (Real.exp_pos _).le
        _ = ((γ k - γ_star) ^ 2 + (δ k) ^ 2) * Real.exp (-α * E_max + α * E k) := by
              rw [hfα, Real.exp_add]; ring
        _ ≤ ((γ k - γ_star) ^ 2 + (δ k) ^ 2) *
              (Real.exp (-E_max) * Real.exp (-((α - 1) * Δ)) * Real.exp (1 * E k)) :=
              mul_le_mul_of_nonneg_left h_exp_cmp (by positivity)
        _ = (Real.exp (-E_max) * Real.exp (-((α - 1) * Δ))) * ‖weilGaussianPolyTest γ_star 1 (ρ k)‖ := by
              rw [hf1]; ring
  have h_tsum_le :
      Real.exp (-α * E_max) *
          ∑' k : ℕ, (if k ∈ F then 0 else (weilGaussianPolyTest γ_star α (ρ k)).re) ≤
        M_tail * Real.exp (-((α - 1) * Δ)) := by
    rw [← tsum_mul_left]
    calc
      ∑' k : ℕ, Real.exp (-α * E_max) *
            (if k ∈ F then 0 else (weilGaussianPolyTest γ_star α (ρ k)).re)
          ≤ ∑' k : ℕ, (Real.exp (-E_max) * Real.exp (-((α - 1) * Δ))) *
              ‖weilGaussianPolyTest γ_star 1 (ρ k)‖ :=
            Summable.tsum_le_tsum h_term (h_out_sum.mul_left _) hg_sum
      _ = (Real.exp (-E_max) * Real.exp (-((α - 1) * Δ))) * T₁ := tsum_mul_left
      _ = M_tail * Real.exp (-((α - 1) * Δ)) := by ring
  have h_tail_exp_le : M_tail * Real.exp (-((α - 1) * Δ)) ≤ target := by
    have h_inv_exp : Real.exp (-((α - 1) * Δ)) ≤ (1 + (α - 1) * Δ)⁻¹ := by
      rw [Real.exp_neg]
      exact inv_anti₀ (by positivity) (by linarith [Real.add_one_le_exp ((α - 1) * Δ)])
    have h_lin : M_tail ≤ target * ((α - 1) * Δ) := by
      have h_sub : M_tail / (Δ * target) ≤ α - 1 := by
        dsimp [M_tail, T₁]
        linarith
      rw [div_le_iff₀ (by positivity)] at h_sub
      linarith
    calc
      M_tail * Real.exp (-((α - 1) * Δ))
          ≤ M_tail * (1 + (α - 1) * Δ)⁻¹ := mul_le_mul_of_nonneg_left h_inv_exp hM_tail_nonneg
      _ ≤ (target * ((α - 1) * Δ)) * (1 + (α - 1) * Δ)⁻¹ :=
          mul_le_mul_of_nonneg_right h_lin (by positivity)
      _ ≤ target := by
          rw [mul_assoc, ← div_eq_mul_inv]
          refine mul_le_of_le_one_right htarget.le ?_
          exact div_le_one_of_le₀ (by linarith) (by
            have h0 : 0 ≤ (α - 1) * Δ := mul_nonneg (by linarith) hΔ_pos.le
            linarith)
  exact h_tsum_le.trans h_tail_exp_le

/-- **RH-free critical-line theorem (Direct Fejér-Weil route)**:
If a discrete strip sequence `ρ : ℕ → ℂ` satisfies local finiteness in horizontal strips,
Gaussian tail summability, and Weil explicit-formula positivity on critical-line-nonnegative
polynomial-Gaussian test functions `weilGaussianPolyTest γ₀ α`, then every zero lies on the
critical line `Re(ρ k) = 1 / 2`. Zero imports from critical-line target modules. -/
theorem intrinsic_omega_zero_weil_positivity_implies_critical_line
    (ρ : ℕ → ℂ)
    (h_strip : ∀ k : ℕ, 0 < (ρ k).re ∧ (ρ k).re < 1)
    (h_local_finite : ∀ γ₀ R : ℝ, Set.Finite {k : ℕ | |(ρ k).im - γ₀| ≤ R})
    (h_tail_summable : ∀ γ₀ : ℝ, Summable (fun k : ℕ => ‖weilGaussianPolyTest γ₀ 1 (ρ k)‖))
    (h_weil_pos : ∀ γ₀ α : ℝ, 1 ≤ α →
      0 ≤ ∑' k : ℕ, (weilGaussianPolyTest γ₀ α (ρ k)).re) :
    ∀ k : ℕ, (ρ k).re = 1 / 2 := by
  by_contra h_not
  obtain ⟨k₀, hk₀⟩ := not_forall.mp h_not
  let δ : ℕ → ℝ := fun k => (ρ k).re - 1 / 2
  let γ : ℕ → ℝ := fun k => (ρ k).im
  have hδ_lt_half : ∀ k : ℕ, |δ k| < 1 / 2 := fun k => by
    have hk := h_strip k
    dsimp [δ]
    rw [abs_lt]
    constructor <;> linarith
  have hbdd : BddAbove (Set.range (fun k => |δ k|)) :=
    ⟨1 / 2, by rintro _ ⟨k, rfl⟩; exact (hδ_lt_half k).le⟩
  set δ_sup : ℝ := ⨆ k : ℕ, |δ k|
  have hδ_le_sup : ∀ k : ℕ, |δ k| ≤ δ_sup := fun k => le_ciSup hbdd k
  have hδ_k₀_pos : 0 < |δ k₀| := abs_pos.mpr (sub_ne_zero.mpr hk₀)
  have hδ_sup_pos : 0 < δ_sup := lt_of_lt_of_le hδ_k₀_pos (hδ_le_sup k₀)
  have h99 : (99 / 100 : ℝ) * δ_sup < δ_sup := by linarith
  obtain ⟨k_star, hk_star⟩ := exists_lt_of_lt_ciSup h99
  set γ_star : ℝ := γ k_star
  let E : ℕ → ℝ := fun k => (δ k) ^ 2 - (γ k - γ_star) ^ 2
  let θ : ℕ → ℝ := fun k => -2 * (γ k - γ_star) * δ k
  set E_cut : ℝ := (98 / 100 : ℝ) * δ_sup ^ 2
  have hE_le : ∀ k : ℕ, E k ≤ δ_sup ^ 2 := fun k => by
    have h1 : (δ k) ^ 2 ≤ δ_sup ^ 2 := by
      rw [← sq_abs (δ k)]
      exact sq_le_sq' (by linarith [abs_nonneg (δ k), hδ_sup_pos]) (hδ_le_sup k)
    have h2 : 0 ≤ (γ k - γ_star) ^ 2 := sq_nonneg _
    dsimp [E]; linarith
  have hE_k_star : E_cut < E k_star := by
    have hk_sq : ((99 / 100 : ℝ) * δ_sup) ^ 2 < (δ k_star) ^ 2 := by
      rw [← sq_abs (δ k_star)]
      exact pow_lt_pow_left₀ hk_star (by positivity) (by norm_num)
    have h_diff_zero : γ k_star - γ_star = 0 := sub_self _
    dsimp [E, E_cut]
    rw [h_diff_zero, zero_pow (by norm_num), sub_zero]
    nlinarith [sq_nonneg δ_sup]
  let Fset : Set ℕ := {k : ℕ | E_cut ≤ E k}
  have hF_sub : Fset ⊆ {k : ℕ | |γ k - γ_star| ≤ δ_sup} := by
    intro k hk
    have hk' : E_cut ≤ (δ k) ^ 2 - (γ k - γ_star) ^ 2 := hk
    have h1 : (δ k) ^ 2 ≤ δ_sup ^ 2 := by
      rw [← sq_abs (δ k)]
      exact sq_le_sq' (by linarith [abs_nonneg (δ k), hδ_sup_pos]) (hδ_le_sup k)
    have h_gap : (γ k - γ_star) ^ 2 ≤ δ_sup ^ 2 := by
      dsimp [E_cut] at hk'
      nlinarith [sq_nonneg δ_sup]
    rw [← sq_abs (γ k - γ_star)] at h_gap
    exact le_of_sq_le_sq h_gap hδ_sup_pos.le
  have hF_fin : Set.Finite Fset := (h_local_finite γ_star δ_sup).subset hF_sub
  let F : Finset ℕ := hF_fin.toFinset
  have hk_star_F : k_star ∈ F := hF_fin.mem_toFinset.mpr hE_k_star.le
  have hF_ne : F.Nonempty := ⟨k_star, hk_star_F⟩
  set E_max : ℝ := F.sup' hF_ne E
  have hE_max_ge_cut : E_cut < E_max :=
    lt_of_lt_of_le hE_k_star (Finset.le_sup' E hk_star_F)
  let Ties : Finset ℕ := F.filter (fun k => E k = E_max)
  have hTies_ne : Ties.Nonempty := by
    obtain ⟨k_m, hk_m, hEm⟩ := Finset.exists_mem_eq_sup' hF_ne E
    exact ⟨k_m, Finset.mem_filter.mpr ⟨hk_m, hEm.symm⟩⟩
  let OffTies : Finset ℕ := F.filter (fun k => E k ≠ E_max)
  have hF_disj : Disjoint Ties OffTies :=
    Finset.disjoint_filter.mpr fun _ _ h1 h2 => h2 h1
  have hF_union : Ties ∪ OffTies = F := by
    ext k
    simp only [Finset.mem_union, Finset.mem_filter, Ties, OffTies]
    tauto
  set Δ : ℝ := E_max - E_cut
  have hΔ_pos : 0 < Δ := sub_pos.mpr hE_max_ge_cut
  let C_off : ℝ := ∑ k ∈ OffTies, ((γ k - γ_star) ^ 2 + (δ k) ^ 2)
  set T₁ : ℝ := ∑' k : ℕ, ‖weilGaussianPolyTest γ_star 1 (ρ k)‖
  set M_tail : ℝ := Real.exp (-E_max) * T₁
  set target : ℝ := (5 / 100 : ℝ) * δ_sup ^ 2
  have htarget_pos : 0 < target := by positivity
  set H_tail : ℝ := 1 + M_tail / (Δ * target)
  let Δ_off : ℝ :=
    if hOff : OffTies.Nonempty then E_max - OffTies.sup' hOff E else 1
  have hΔ_off_pos : 0 < Δ_off := by
    dsimp [Δ_off]
    split_ifs with hOff
    · obtain ⟨k_o, hk_oF, hk_o_eq⟩ := Finset.exists_mem_eq_sup' hOff E
      rw [hk_o_eq]
      have hk_o_mem := Finset.mem_filter.mp hk_oF
      exact sub_pos.mpr (lt_of_le_of_ne (Finset.le_sup' E hk_o_mem.1) hk_o_mem.2)
    · exact zero_lt_one
  set H_off : ℝ := C_off / (Δ_off * target)
  set H : ℝ := max H_tail H_off
  obtain ⟨α, hα_ge, hα_cos⟩ := simultaneous_cos_lower_bound Ties θ H
  have hα_tail : H_tail ≤ α := (le_max_left _ _).trans ((le_max_left _ _).trans hα_ge)
  have hα_off : H_off ≤ α := (le_max_right _ _).trans ((le_max_left _ _).trans hα_ge)
  have hα_ge_one : 1 ≤ α := by
    have : 1 ≤ H_tail := by
      dsimp [H_tail]
      have : 0 ≤ M_tail / (Δ * target) := by positivity
      linarith
    exact this.trans hα_tail
  have hα_pos : 0 < α := lt_of_lt_of_le zero_lt_one hα_ge_one
  have h_summable_re : Summable (fun k : ℕ => (weilGaussianPolyTest γ_star α (ρ k)).re) := by
    have h_norm_bdd : ∀ k : ℕ,
        ‖(weilGaussianPolyTest γ_star α (ρ k)).re‖ ≤
          Real.exp ((α - 1) * δ_sup ^ 2) * ‖weilGaussianPolyTest γ_star 1 (ρ k)‖ := by
      intro k
      have hfα := (weilGaussianPolyTest_formula γ_star α (ρ k)).1
      have hf1 := (weilGaussianPolyTest_formula γ_star 1 (ρ k)).1
      rw [Real.norm_eq_abs]
      calc
        |(weilGaussianPolyTest γ_star α (ρ k)).re|
            ≤ ‖weilGaussianPolyTest γ_star α (ρ k)‖ := Complex.abs_re_le_norm _
        _ = ((γ k - γ_star) ^ 2 + (δ k) ^ 2) * Real.exp (α * E k) := hfα
        _ = (((γ k - γ_star) ^ 2 + (δ k) ^ 2) * Real.exp (1 * E k)) *
              Real.exp ((α - 1) * E k) := by
            rw [mul_assoc, ← Real.exp_add]; ring_nf
        _ ≤ ‖weilGaussianPolyTest γ_star 1 (ρ k)‖ * Real.exp ((α - 1) * δ_sup ^ 2) := by
            rw [← hf1]
            apply mul_le_mul_of_nonneg_left _ (norm_nonneg _)
            exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (hE_le k) (by linarith))
        _ = Real.exp ((α - 1) * δ_sup ^ 2) * ‖weilGaussianPolyTest γ_star 1 (ρ k)‖ := mul_comm _ _
    exact ((h_tail_summable γ_star).mul_left (Real.exp ((α - 1) * δ_sup ^ 2))).of_norm_bounded
      h_norm_bdd
  let f_re : ℕ → ℝ := fun k => (weilGaussianPolyTest γ_star α (ρ k)).re
  let f_in : ℕ → ℝ := fun k => if k ∈ F then f_re k else 0
  let f_out : ℕ → ℝ := fun k => if k ∈ F then 0 else f_re k
  have hf_in_sum : Summable f_in := by
    apply summable_of_ne_finset_zero (s := F)
    intro k hk; simp [f_in, hk]
  have hf_out_sum : Summable f_out := by
    have h_eq : f_out = fun k => f_re k - f_in k := by
      ext k; by_cases hk : k ∈ F <;> simp [f_in, f_out, hk]
    rw [h_eq]
    exact h_summable_re.sub hf_in_sum
  have h_tsum_split : ∑' k : ℕ, f_re k = (∑ k ∈ F, f_re k) + ∑' k : ℕ, f_out k := by
    have h_eq : f_re = fun k => f_in k + f_out k := by
      ext k; by_cases hk : k ∈ F <;> simp [f_in, f_out, hk]
    have h_fin : ∑' k : ℕ, f_in k = ∑ k ∈ F, f_re k := by
      rw [tsum_eq_sum (s := F) (fun k hk => by simp [f_in, hk])]
      exact Finset.sum_congr rfl fun k hk => by simp [f_in, hk]
    nth_rw 1 [h_eq]
    rw [hf_in_sum.tsum_add hf_out_sum, h_fin]
  have h_ties_bound :
      Real.exp (-α * E_max) * ∑ k ∈ Ties, f_re k ≤ -(19 / 100 : ℝ) * δ_sup ^ 2 :=
    weil_ties_sum_le Ties hTies_ne ρ δ γ E θ γ_star δ_sup E_max E_cut α
      hE_max_ge_cut rfl
      (fun k hk => by
        have hk_filt := Finset.mem_filter.mp hk
        have hδ_sq : (δ k) ^ 2 ≤ δ_sup ^ 2 := by
          rw [← sq_abs (δ k)]
          exact sq_le_sq' (by linarith [abs_nonneg (δ k), hδ_sup_pos]) (hδ_le_sup k)
        exact ⟨hF_fin.mem_toFinset.mp hk_filt.1, hk_filt.2, rfl, rfl, hδ_sq⟩)
      (fun k _ => (weilGaussianPolyTest_formula γ_star α (ρ k)).2)
      hα_cos
  have h_off_bound : Real.exp (-α * E_max) * ∑ k ∈ OffTies, f_re k ≤ target :=
    weil_off_ties_sum_le OffTies ρ δ γ E γ_star E_max Δ_off α target C_off rfl
      htarget_pos hΔ_off_pos hα_pos hα_off
      (fun k hk => by
        have hOff : OffTies.Nonempty := ⟨k, hk⟩
        have h_eq : Δ_off = E_max - OffTies.sup' hOff E := by
          dsimp [Δ_off]
          simp only [hOff, ↓reduceDIte]
        rw [h_eq]
        have hle := Finset.le_sup' E hk
        linarith)
      (fun k _ => (weilGaussianPolyTest_formula γ_star α (ρ k)).1)
  have h_tail_bound : Real.exp (-α * E_max) * ∑' k : ℕ, f_out k ≤ target :=
    weil_tail_sum_le F ρ δ γ E γ_star E_max E_cut Δ α target
      (fun k hk => hF_fin.mem_toFinset.mpr hk) rfl hΔ_pos htarget_pos hα_ge_one
      (h_tail_summable γ_star) hf_out_sum
      (fun k β => (weilGaussianPolyTest_formula γ_star β (ρ k)).1)
      hα_tail
  have hF_sum_eq : ∑ k ∈ F, f_re k = (∑ k ∈ Ties, f_re k) + ∑ k ∈ OffTies, f_re k := by
    rw [← hF_union, Finset.sum_union hF_disj]
  have h_neg : Real.exp (-α * E_max) * ∑' k : ℕ, f_re k < 0 := by
    rw [h_tsum_split, hF_sum_eq, mul_add, mul_add]
    dsimp [target] at h_off_bound h_tail_bound
    have h_sq : 0 < δ_sup ^ 2 := sq_pos_of_pos hδ_sup_pos
    linarith [h_ties_bound, h_off_bound, h_tail_bound, h_sq]
  have h_pos := mul_nonneg (Real.exp_pos (-α * E_max)).le (h_weil_pos γ_star α hα_ge_one)
  exact absurd h_neg (not_lt_of_ge h_pos)

/-- Canonical Hermite-Biehler positivity implication connecting the pure `ω = 0` canonical pair
`(A₀, B₀)` to critical-line zeros via `ReversePositivity.critical_line_zeros_of_strict_hermiteBiehler`. -/
theorem intrinsic_omega_zero_canonical_pair_critical_line
    (A₀ B₀ Z : ℂ → ℂ)
    (hA₀_real : ∀ z : ℂ, ReversePositivity.sharpFn A₀ z = A₀ z)
    (hB₀_real : ∀ z : ℂ, ReversePositivity.sharpFn B₀ z = B₀ z)
    (hHB : ∀ z : ℂ, 0 < z.im →
      ‖ReversePositivity.sharpFn (fun w => A₀ w - Complex.I * B₀ w) z‖ <
        ‖A₀ z - Complex.I * B₀ z‖)
    (hZ : ∀ z : ℂ, Z ((1 / 2 : ℂ) - Complex.I * z) = 0 ↔ A₀ z = 0) :
    ∀ s : ℂ, Z s = 0 → s.re = 1 / 2 :=
  ReversePositivity.critical_line_zeros_of_strict_hermiteBiehler A₀ B₀ Z hA₀_real hB₀_real hHB hZ

end IntrinsicOmegaZero
end HilbertPolya
