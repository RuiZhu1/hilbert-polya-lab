import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Complex.Norm
import Mathlib.Topology.Algebra.Order.Field

/-!
# Reverse Positivity & Unconditional Zero-Exclusion Backbone (`ReversePositivity.lean`)

Strictly unconditional (zero assumption on critical-line zeros) operator-to-analytic
implications running in the **forward Hilbert–Pólya direction**:
`Operator Positivity / Contraction / Approximation  ==>  Zero-Free Regions`.

This module observes an absolute import firewall: it imports only Mathlib and does
NOT depend on any target conjecture statements.

## Main Results
1. **Nyman–Beurling–Báez-Duarte Reverse Core:**
   - `nbb_approx_lower_bound`: Cauchy–Schwarz lower bound in any complex inner product space.
   - `nbb_zeta_zero_lower_bound`: Explicit positive lower bound `(2 * s₀.re - 1) / ‖s₀‖ ^ 2 ≤ ‖u₀ - ∑ c_k v_k‖ ^ 2`
     whenever `Z s₀ = 0` with `1 / 2 < s₀.re`.
   - `zero_free_right_of_half_of_dense_approx`: Dense approximation implies `∀ s, 1 / 2 < s.re → Z s ≠ 0`.
   - `critical_line_zeros_of_dense_approx_and_symm`: Combining dense approximation with
     functional zero reflection `s ↔ 1 - s` pins all strip zeros onto `s.re = 1 / 2`.
2. **Hermite–Biehler, Cayley/Möbius, and Suzuki Innerness Reverse Implications:**
   - `upper_half_zero_free_of_strict_hermiteBiehler`: `‖E^#(z)‖ < ‖E(z)‖` implies `E z ≠ 0` on `Im z > 0`.
   - `real_part_zeros_only_of_strict_hermiteBiehler`: Strict Hermite–Biehler on `E = A - i B`
     for real-symmetric `A, B` forces every zero of `A` to satisfy `z.im = 0`.
   - `critical_line_zeros_of_strict_hermiteBiehler`: Maps `z.im = 0` to `s.re = 1 / 2`.
   - `cayley_re_pos_iff_norm_lt_one`: Exact equivalence `‖w‖ < 1 ↔ (w ≠ -1 ∧ 0 < ((1 - w) / (1 + w)).re)`.
   - `suzuki_inner_zero_free_right` & `suzuki_inner_family_critical_line`:
     If `‖ξ(s - ω)‖ < ‖ξ(s + ω)‖` holds on `1 / 2 < s.re`, then `ξ` is zero-free on `1 / 2 + ω < s.re`
     (and on `s.re ≠ 1 / 2` across all `ω > 0` under `s ↔ 1 - s`).
3. **Hilbert-Space Truncation Limit & Strict Contraction Stability:**
   - `norm_le_of_tendsto_truncation`: Uniform contraction of strongly convergent truncations
     transfers to the global operator (`Suzuki Theorem 2.2` reverse abstract core).
   - `strict_contraction_of_three_term_split`: `c₁ + c₂ + c₃ < 1` bounds yield a strict contraction `< 1`.
   - `one_sub_and_one_add_accretive_of_strict_contraction`: Strict contraction `r < 1` guarantees
     `0 < Re ⟪(I ± T) x, x⟫` for `x ≠ 0`, ruling out `±1` eigenvalues.
-/

set_option autoImplicit false

namespace HilbertPolya.ReversePositivity

open Complex Filter Topology
open scoped InnerProductSpace

/-! ### Part 1: Nyman–Beurling–Báez-Duarte Reverse Zero-Exclusion Core -/

section NBBReverseCore

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]

/--
General Cauchy–Schwarz approximation barrier in a complex inner product space:
if `φ` is orthogonal to every basis element `v k` while `⟪u₀, φ⟫_ℂ ≠ 0`, then any finite
linear combination `∑ c_k • v_k` stays bounded away from `u₀`.
-/
theorem nbb_approx_lower_bound {N : ℕ} (u₀ φ : H) (v : Fin N → H) (c : Fin N → ℂ)
    (hφ : 0 < ‖φ‖) (hv : ∀ k : Fin N, ⟪v k, φ⟫_ℂ = 0) :
    ‖⟪u₀, φ⟫_ℂ‖ ^ 2 / ‖φ‖ ^ 2 ≤ ‖u₀ - ∑ k : Fin N, c k • v k‖ ^ 2 := by
  have hsum : ⟪∑ k : Fin N, c k • v k, φ⟫_ℂ = 0 := by
    rw [sum_inner]
    refine Finset.sum_eq_zero fun k _ => ?_
    rw [inner_smul_left, hv k, mul_zero]
  have hinner : ⟪u₀ - ∑ k : Fin N, c k • v k, φ⟫_ℂ = ⟪u₀, φ⟫_ℂ := by
    rw [inner_sub_left, hsum, sub_zero]
  have hcs : ‖⟪u₀, φ⟫_ℂ‖ ≤ ‖u₀ - ∑ k : Fin N, c k • v k‖ * ‖φ‖ := by
    rw [← hinner]
    exact norm_inner_le_norm (u₀ - ∑ k : Fin N, c k • v k) φ
  have hsq : ‖⟪u₀, φ⟫_ℂ‖ ^ 2 ≤ (‖u₀ - ∑ k : Fin N, c k • v k‖ * ‖φ‖) ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) hcs 2
  have hφ_sq : 0 < ‖φ‖ ^ 2 := sq_pos_of_pos hφ
  rw [div_le_iff₀ hφ_sq]
  simpa [mul_pow] using hsq

/--
Explicit Mellin-space Nyman–Beurling–Báez-Duarte lower bound at an off-line zero `Z s₀ = 0`
with `1 / 2 < s₀.re`:
`0 < (2 * s₀.re - 1) / ‖s₀‖ ^ 2 ≤ ‖u₀ - ∑ k, c_k • v_k‖ ^ 2`.
-/
theorem nbb_zeta_zero_lower_bound {N : ℕ} (u₀ φ : H) (v : Fin N → H) (c : Fin N → ℂ)
    (Z : ℂ → ℂ) (g : Fin N → ℂ) {s₀ : ℂ} (hs₀ : 1 / 2 < s₀.re)
    (hφ : ‖φ‖ ^ 2 = (2 * s₀.re - 1)⁻¹)
    (hu₀ : ‖⟪u₀, φ⟫_ℂ‖ = ‖s₀‖⁻¹)
    (hv : ∀ k : Fin N, ⟪v k, φ⟫_ℂ = Z s₀ * g k)
    (hZ : Z s₀ = 0) :
    0 < (2 * s₀.re - 1) / ‖s₀‖ ^ 2 ∧
      (2 * s₀.re - 1) / ‖s₀‖ ^ 2 ≤ ‖u₀ - ∑ k : Fin N, c k • v k‖ ^ 2 := by
  have hden_pos : 0 < 2 * s₀.re - 1 := by linarith
  have hφ_sq_pos : 0 < ‖φ‖ ^ 2 := by rw [hφ]; exact inv_pos.mpr hden_pos
  have hφ_pos : 0 < ‖φ‖ := by
    by_contra hle
    push Not at hle
    have h0 : ‖φ‖ = 0 := le_antisymm hle (norm_nonneg φ)
    rw [h0] at hφ_sq_pos
    norm_num at hφ_sq_pos
  have hs₀_ne : s₀ ≠ 0 := by
    intro h0
    rw [h0, Complex.zero_re] at hs₀
    linarith
  have hs₀_norm_pos : 0 < ‖s₀‖ := norm_pos_iff.mpr hs₀_ne
  have hs₀_sq_pos : 0 < ‖s₀‖ ^ 2 := sq_pos_of_pos hs₀_norm_pos
  have h_pos : 0 < (2 * s₀.re - 1) / ‖s₀‖ ^ 2 := div_pos hden_pos hs₀_sq_pos
  have hv0 : ∀ k : Fin N, ⟪v k, φ⟫_ℂ = 0 := fun k => by rw [hv k, hZ, zero_mul]
  have h_bound := nbb_approx_lower_bound u₀ φ v c hφ_pos hv0
  have h_eq : ‖⟪u₀, φ⟫_ℂ‖ ^ 2 / ‖φ‖ ^ 2 = (2 * s₀.re - 1) / ‖s₀‖ ^ 2 := by
    rw [hu₀, hφ, inv_pow, div_inv_eq_mul, inv_eq_one_div, one_div_mul_eq_div]
  rw [h_eq] at h_bound
  exact ⟨h_pos, h_bound⟩

/--
Reverse Zero-Exclusion Theorem:
If `u₀` lies in the closure of `span {v k}` in `H`, and every point `s` with `1 / 2 < s.re`
carries a Mellin probe `φ s` orthogonal to `v k` whenever `Z s = 0` while `‖⟪u₀, φ s⟫‖ = ‖s‖⁻¹`,
then `Z` has NO zeros in the open right half-plane `1 / 2 < s.re`.
-/
theorem zero_free_right_of_half_of_dense_approx
    (u₀ : H) (φ : ℂ → H) (v : ℕ → H) (Z : ℂ → ℂ) (g : ℕ → ℂ → ℂ)
    (hφ : ∀ s : ℂ, 1 / 2 < s.re → ‖φ s‖ ^ 2 = (2 * s.re - 1)⁻¹)
    (hu₀ : ∀ s : ℂ, 1 / 2 < s.re → ‖⟪u₀, φ s⟫_ℂ‖ = ‖s‖⁻¹)
    (hv : ∀ (s : ℂ), 1 / 2 < s.re → ∀ k : ℕ, ⟪v k, φ s⟫_ℂ = Z s * g k s)
    (hdense : ∀ ε : ℝ, 0 < ε →
      ∃ (N : ℕ) (c : Fin N → ℂ), ‖u₀ - ∑ k : Fin N, c k • v k‖ ^ 2 < ε) :
    ∀ s : ℂ, 1 / 2 < s.re → Z s ≠ 0 := by
  intro s hs hZ
  have hs_ne : s ≠ 0 := by
    intro h0
    rw [h0, Complex.zero_re] at hs
    linarith
  have hε : 0 < (2 * s.re - 1) / ‖s‖ ^ 2 :=
    div_pos (by linarith) (sq_pos_of_pos (norm_pos_iff.mpr hs_ne))
  obtain ⟨N, c, happrox⟩ := hdense ((2 * s.re - 1) / ‖s‖ ^ 2) hε
  have ⟨_, h_lb⟩ :=
    nbb_zeta_zero_lower_bound u₀ (φ s) (fun k : Fin N => v k) c Z (fun k : Fin N => g k s)
      hs (hφ s hs) (hu₀ s hs) (fun k => hv s hs k) hZ
  linarith

/--
Critical-Line Consequence of Dense Approximation + Functional Reflection Symmetry:
Zero-freeness in `1 / 2 < s.re` together with `Z s = 0 → Z (1 - s) = 0` forces every zero of `Z`
inside the critical strip `0 < s.re < 1` onto `s.re = 1 / 2`.
-/
theorem critical_line_zeros_of_dense_approx_and_symm
    (u₀ : H) (φ : ℂ → H) (v : ℕ → H) (Z : ℂ → ℂ) (g : ℕ → ℂ → ℂ)
    (hφ : ∀ s : ℂ, 1 / 2 < s.re → ‖φ s‖ ^ 2 = (2 * s.re - 1)⁻¹)
    (hu₀ : ∀ s : ℂ, 1 / 2 < s.re → ‖⟪u₀, φ s⟫_ℂ‖ = ‖s‖⁻¹)
    (hv : ∀ (s : ℂ), 1 / 2 < s.re → ∀ k : ℕ, ⟪v k, φ s⟫_ℂ = Z s * g k s)
    (hdense : ∀ ε : ℝ, 0 < ε →
      ∃ (N : ℕ) (c : Fin N → ℂ), ‖u₀ - ∑ k : Fin N, c k • v k‖ ^ 2 < ε)
    (hsymm : ∀ s : ℂ, 0 < s.re → s.re < 1 → Z s = 0 → Z (1 - s) = 0) :
    ∀ s : ℂ, 0 < s.re → s.re < 1 → Z s = 0 → s.re = 1 / 2 := by
  have hright := zero_free_right_of_half_of_dense_approx u₀ φ v Z g hφ hu₀ hv hdense
  intro s hs0 hs1 hZs
  by_contra hne
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · have h1s_re : 1 / 2 < (1 - s).re := by
      simp only [Complex.sub_re, Complex.one_re]
      linarith
    exact hright (1 - s) h1s_re (hsymm s hs0 hs1 hZs)
  · exact hright s hgt hZs

end NBBReverseCore

/-! ### Part 2: Hermite–Biehler, Cayley/Möbius, and Suzuki Innerness Reverse Zero Exclusion -/

section ReverseHermiteBiehler

/-- Schwarz reflection `E^#(z) = star (E (star z))`. -/
noncomputable def sharpFn (E : ℂ → ℂ) (z : ℂ) : ℂ :=
  star (E (star z))

/-- Strict Hermite–Biehler positivity on `Im z > 0` implies zero-freeness of `E` on `Im z > 0`. -/
theorem upper_half_zero_free_of_strict_hermiteBiehler (E : ℂ → ℂ)
    (hHB : ∀ z : ℂ, 0 < z.im → ‖sharpFn E z‖ < ‖E z‖) :
    ∀ z : ℂ, 0 < z.im → E z ≠ 0 := by
  intro z hz hEz
  have hlt := hHB z hz
  rw [hEz, norm_zero] at hlt
  exact not_lt.mpr (norm_nonneg _) hlt

/--
If `E = A - I * B` for real-symmetric functions `A, B` (`star (A (star z)) = A z`) satisfies
the strict Hermite–Biehler inequality on `Im z > 0`, then every zero of `A` lies on `Im z = 0`.
-/
theorem real_part_zeros_only_of_strict_hermiteBiehler (A B : ℂ → ℂ)
    (hA_real : ∀ z : ℂ, sharpFn A z = A z)
    (hB_real : ∀ z : ℂ, sharpFn B z = B z)
    (hHB : ∀ z : ℂ, 0 < z.im → ‖sharpFn (fun w => A w - Complex.I * B w) z‖ < ‖A z - Complex.I * B z‖) :
    ∀ z : ℂ, A z = 0 → z.im = 0 := by
  have hE_sharp : ∀ z : ℂ,
      sharpFn (fun w => A w - Complex.I * B w) z = A z + Complex.I * B z := by
    intro z
    unfold sharpFn
    simp only [star_sub, star_mul, Complex.star_def, Complex.conj_I]
    have hA : (starRingEnd ℂ) (A ((starRingEnd ℂ) z)) = A z := by simpa [sharpFn] using hA_real z
    have hB : (starRingEnd ℂ) (B ((starRingEnd ℂ) z)) = B z := by simpa [sharpFn] using hB_real z
    rw [hA, hB]
    ring
  have h_upper : ∀ z : ℂ, 0 < z.im → A z ≠ 0 := by
    intro z hz hAz
    have hlt := hHB z hz
    rw [hE_sharp z, hAz, zero_add, zero_sub, norm_neg] at hlt
    exact lt_irrefl _ hlt
  have h_lower : ∀ z : ℂ, z.im < 0 → A z ≠ 0 := by
    intro z hz hAz
    have hstar_pos : 0 < (star z).im := by
      simp only [Complex.star_def, Complex.conj_im]
      linarith
    have hstar_zero : A (star z) = 0 := by
      have h1 : sharpFn A (star z) = A (star z) := hA_real (star z)
      unfold sharpFn at h1
      rw [star_star, hAz, star_zero] at h1
      exact h1.symm
    exact h_upper (star z) hstar_pos hstar_zero
  intro z hAz
  by_contra hne
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · exact h_lower z hlt hAz
  · exact h_upper z hgt hAz

/--
Transferring real-line zeros of `A` along `s = 1 / 2 - I * z` places every zero of `Z`
on the critical line `s.re = 1 / 2`.
-/
theorem critical_line_zeros_of_strict_hermiteBiehler (A B Z : ℂ → ℂ)
    (hA_real : ∀ z : ℂ, sharpFn A z = A z)
    (hB_real : ∀ z : ℂ, sharpFn B z = B z)
    (hHB : ∀ z : ℂ, 0 < z.im → ‖sharpFn (fun w => A w - Complex.I * B w) z‖ < ‖A z - Complex.I * B z‖)
    (hZ : ∀ z : ℂ, Z ((1 / 2 : ℂ) - Complex.I * z) = 0 ↔ A z = 0) :
    ∀ s : ℂ, Z s = 0 → s.re = 1 / 2 := by
  intro s hZs
  let z : ℂ := Complex.I * (s - (1 / 2 : ℂ))
  have hs_eq : (1 / 2 : ℂ) - Complex.I * z = s := by
    dsimp [z]
    calc
      (1 / 2 : ℂ) - Complex.I * (Complex.I * (s - (1 / 2 : ℂ)))
          = (1 / 2 : ℂ) - (Complex.I * Complex.I) * (s - (1 / 2 : ℂ)) := by ring
      _ = (1 / 2 : ℂ) - (-1 : ℂ) * (s - (1 / 2 : ℂ)) := by rw [Complex.I_mul_I]
      _ = s := by ring
  have hAz : A z = 0 := (hZ z).mp (by rwa [hs_eq])
  have hzim : z.im = 0 := real_part_zeros_only_of_strict_hermiteBiehler A B hA_real hB_real hHB z hAz
  have hzim' : s.re - 1 / 2 = 0 := by
    have hcalc : z.im = s.re - 1 / 2 := by
      dsimp [z]
      simp [Complex.mul_im, Complex.sub_re]
    linarith
  linarith

/--
Exact Cayley/Möbius equivalence between disk contraction `‖w‖ < 1` and strictly positive real part
`0 < ((1 - w) / (1 + w)).re`.
-/
theorem cayley_re_pos_iff_norm_lt_one (w : ℂ) :
    ‖w‖ < 1 ↔ (1 + w ≠ 0 ∧ 0 < ((1 - w) / (1 + w)).re) := by
  have hre_eq :
      ((1 - w) / (1 + w)).re = (1 - Complex.normSq w) / Complex.normSq (1 + w) := by
    rw [Complex.div_re, Complex.normSq_apply, Complex.normSq_apply]
    simp only [Complex.sub_re, Complex.one_re, Complex.sub_im, Complex.one_im, zero_sub,
      Complex.add_re, Complex.add_im, zero_add]
    ring
  constructor
  · intro hw
    have hns_lt : Complex.normSq w < 1 := by
      rw [Complex.normSq_eq_norm_sq]
      nlinarith [norm_nonneg w]
    have h1w_ne : 1 + w ≠ 0 := by
      intro h0
      have hw1 : w = -1 := eq_neg_of_add_eq_zero_right h0
      rw [hw1, norm_neg, norm_one] at hw
      exact lt_irrefl 1 hw
    have hden_pos : 0 < Complex.normSq (1 + w) := Complex.normSq_pos.mpr h1w_ne
    refine ⟨h1w_ne, ?_⟩
    rw [hre_eq]
    exact div_pos (sub_pos.mpr hns_lt) hden_pos
  · rintro ⟨h1w_ne, hre_pos⟩
    have hden_pos : 0 < Complex.normSq (1 + w) := Complex.normSq_pos.mpr h1w_ne
    rw [hre_eq, div_pos_iff_of_pos_right hden_pos, sub_pos] at hre_pos
    rw [Complex.normSq_eq_norm_sq] at hre_pos
    nlinarith [norm_nonneg w]

/--
Reverse Suzuki Proposition 1.2 for a single `ω₀ > 0`:
if `‖ξ(s - ω₀)‖ < ‖ξ(s + ω₀)‖` for all `1 / 2 < s.re`, then `ξ` has NO zeros in `1 / 2 + ω₀ < s₀.re`.
-/
theorem suzuki_inner_zero_free_right (ξ : ℂ → ℂ) {ω₀ : ℝ} (_hω₀ : 0 < ω₀)
    (hInner : ∀ s : ℂ, 1 / 2 < s.re → ‖ξ (s - (ω₀ : ℂ))‖ < ‖ξ (s + (ω₀ : ℂ))‖) :
    ∀ s₀ : ℂ, 1 / 2 + ω₀ < s₀.re → ξ s₀ ≠ 0 := by
  intro s₀ hs₀ hξ0
  let s : ℂ := s₀ - (ω₀ : ℂ)
  have hs_re : 1 / 2 < s.re := by
    change 1 / 2 < (s₀ - (ω₀ : ℂ)).re
    simp only [Complex.sub_re, Complex.ofReal_re]
    linarith
  have hlt := hInner s hs_re
  have hplus : s + (ω₀ : ℂ) = s₀ := by
    dsimp [s]
    ring
  rw [hplus, hξ0, norm_zero] at hlt
  exact not_lt.mpr (norm_nonneg _) hlt

/--
Reverse Suzuki Proposition 1.2 for the full family `ω > 0`:
if `‖ξ(s - ω)‖ < ‖ξ(s + ω)‖` holds on `1 / 2 < s.re` for every `ω > 0` and `ξ(1 - s) = ξ s`,
then every zero of `ξ` lies on `s.re = 1 / 2`.
-/
theorem suzuki_inner_family_critical_line (ξ : ℂ → ℂ)
    (hInnerAll : ∀ ω : ℝ, 0 < ω → ∀ s : ℂ, 1 / 2 < s.re → ‖ξ (s - (ω : ℂ))‖ < ‖ξ (s + (ω : ℂ))‖)
    (hSymm : ∀ s : ℂ, ξ (1 - s) = ξ s) :
    ∀ s : ℂ, ξ s = 0 → s.re = 1 / 2 := by
  have hright : ∀ s₀ : ℂ, 1 / 2 < s₀.re → ξ s₀ ≠ 0 := by
    intro s₀ hs₀
    let ω₀ : ℝ := (s₀.re - 1 / 2) / 2
    have hω₀ : 0 < ω₀ := by dsimp [ω₀]; linarith
    have hs₀' : 1 / 2 + ω₀ < s₀.re := by dsimp [ω₀]; linarith
    exact suzuki_inner_zero_free_right ξ hω₀ (hInnerAll ω₀ hω₀) s₀ hs₀'
  intro s hξs
  by_contra hne
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · have h1s_re : 1 / 2 < (1 - s).re := by
      simp only [Complex.sub_re, Complex.one_re]
      linarith
    have h1s_zero : ξ (1 - s) = 0 := by rw [hSymm s, hξs]
    exact hright (1 - s) h1s_re h1s_zero
  · exact hright s hgt hξs

end ReverseHermiteBiehler

/-! ### Part 3: Hilbert-Space Strict Contraction & Truncation Convergence -/

section ContractionStability

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]

/--
Uniform truncation bound transfers strongly to the global operator (`Suzuki Theorem 2.2` core):
if `P n x → x` for every `x` and `‖P n (T x)‖ ≤ C * ‖x‖` uniformly in `n`, then `‖T x‖ ≤ C * ‖x‖`.
-/
theorem norm_le_of_tendsto_truncation (T : H →L[ℂ] H) (P : ℕ → H →L[ℂ] H) (C : ℝ)
    (hconv : ∀ y : H, Tendsto (fun n : ℕ => P n y) atTop (𝓝 y))
    (hbound : ∀ (n : ℕ) (x : H), ‖P n (T x)‖ ≤ C * ‖x‖) :
    ∀ x : H, ‖T x‖ ≤ C * ‖x‖ := by
  intro x
  have hnorm_tendsto : Tendsto (fun n : ℕ => ‖P n (T x)‖) atTop (𝓝 ‖T x‖) :=
    (hconv (T x)).norm
  exact le_of_tendsto hnorm_tendsto (Eventually.of_forall fun n => hbound n x)

/--
Three-term operator-splitting contraction bound:
if `T = T₁ + T₂ + T₃` has component bounds `c₁, c₂, c₃` with `c₁ + c₂ + c₃ < 1`,
then `T` is a strict contraction with rate `c₁ + c₂ + c₃ < 1`.
-/
theorem strict_contraction_of_three_term_split (T₁ T₂ T₃ : H →L[ℂ] H) (c₁ c₂ c₃ : ℝ)
    (h₁ : ∀ x : H, ‖T₁ x‖ ≤ c₁ * ‖x‖)
    (h₂ : ∀ x : H, ‖T₂ x‖ ≤ c₂ * ‖x‖)
    (h₃ : ∀ x : H, ‖T₃ x‖ ≤ c₃ * ‖x‖)
    (hsum : c₁ + c₂ + c₃ < 1) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖(T₁ + T₂ + T₃) x‖ ≤ r * ‖x‖ := by
  refine ⟨c₁ + c₂ + c₃, hsum, fun x => ?_⟩
  have htri : ‖(T₁ + T₂ + T₃) x‖ ≤ ‖T₁ x‖ + ‖T₂ x‖ + ‖T₃ x‖ := by
    calc
      ‖(T₁ + T₂ + T₃) x‖ = ‖(T₁ x + T₂ x) + T₃ x‖ := rfl
      _ ≤ ‖T₁ x + T₂ x‖ + ‖T₃ x‖ := norm_add_le _ _
      _ ≤ (‖T₁ x‖ + ‖T₂ x‖) + ‖T₃ x‖ := add_le_add (norm_add_le _ _) le_rfl
      _ = ‖T₁ x‖ + ‖T₂ x‖ + ‖T₃ x‖ := by ring
  calc
    ‖(T₁ + T₂ + T₃) x‖ ≤ ‖T₁ x‖ + ‖T₂ x‖ + ‖T₃ x‖ := htri
    _ ≤ c₁ * ‖x‖ + c₂ * ‖x‖ + c₃ * ‖x‖ := add_le_add (add_le_add (h₁ x) (h₂ x)) (h₃ x)
    _ = (c₁ + c₂ + c₃) * ‖x‖ := by ring

/--
Strict Hilbert-space contraction `‖T x‖ ≤ r * ‖x‖` (`r < 1`) enforces strict accretivity of both
`I - T` and `I + T`, guaranteeing trivial kernels (zero `±1` eigenvalues).
-/
theorem one_sub_and_one_add_accretive_of_strict_contraction (T : H →L[ℂ] H) {r : ℝ}
    (_hr : r < 1) (hT : ∀ x : H, ‖T x‖ ≤ r * ‖x‖) (x : H) :
    (1 - r) * ‖x‖ ^ 2 ≤ (⟪x - T x, x⟫_ℂ).re ∧
      (1 - r) * ‖x‖ ^ 2 ≤ (⟪x + T x, x⟫_ℂ).re := by
  have hre_bound : |((⟪T x, x⟫_ℂ).re)| ≤ r * ‖x‖ ^ 2 := by
    calc
      |((⟪T x, x⟫_ℂ).re)| ≤ ‖⟪T x, x⟫_ℂ‖ := Complex.abs_re_le_norm _
      _ ≤ ‖T x‖ * ‖x‖ := norm_inner_le_norm (T x) x
      _ ≤ (r * ‖x‖) * ‖x‖ := mul_le_mul_of_nonneg_right (hT x) (norm_nonneg x)
      _ = r * ‖x‖ ^ 2 := by ring
  have h_abs := abs_le.mp hre_bound
  have hself : (⟪x, x⟫_ℂ).re = ‖x‖ ^ 2 := by
    simpa using (inner_self_eq_norm_sq (𝕜 := ℂ) x)
  constructor
  · rw [inner_sub_left, Complex.sub_re, hself]
    linarith [h_abs.2]
  · rw [inner_add_left, Complex.add_re, hself]
    linarith [h_abs.1]

/-- Any strict contraction (`r < 1`) has `I - T` and `I + T` injective (`x ≠ 0 → x ± T x ≠ 0`). -/
theorem one_sub_and_one_add_injective_of_strict_contraction (T : H →L[ℂ] H) {r : ℝ}
    (hr : r < 1) (hT : ∀ x : H, ‖T x‖ ≤ r * ‖x‖) {x : H} (hx : x ≠ 0) :
    x - T x ≠ 0 ∧ x + T x ≠ 0 := by
  have hx_pos : 0 < (1 - r) * ‖x‖ ^ 2 :=
    mul_pos (sub_pos.mpr hr) (sq_pos_of_pos (norm_pos_iff.mpr hx))
  obtain ⟨hsub, hadd⟩ := one_sub_and_one_add_accretive_of_strict_contraction T hr hT x
  constructor
  · intro h0
    rw [h0, inner_zero_left, Complex.zero_re] at hsub
    linarith
  · intro h0
    rw [h0, inner_zero_left, Complex.zero_re] at hadd
    linarith

/--
Operator Cayley-transform accretivity: for any strict contraction `‖T y‖ ≤ r * ‖y‖` (`r < 1`),
`Re ⟪(I - T) y, (I + T) y⟫_ℂ = ‖y‖ ^ 2 - ‖T y‖ ^ 2 ≥ (1 - r ^ 2) * ‖y‖ ^ 2 ≥ 0`
(strictly positive for `y ≠ 0`).
-/
theorem cayley_operator_accretive_of_strict_contraction (T : H →L[ℂ] H) {r : ℝ}
    (hT : ∀ x : H, ‖T x‖ ≤ r * ‖x‖) (y : H) :
    (1 - r ^ 2) * ‖y‖ ^ 2 ≤ (⟪y - T y, y + T y⟫_ℂ).re := by
  have hre_cross : (⟪y, T y⟫_ℂ - ⟪T y, y⟫_ℂ).re = 0 := by
    rw [← inner_conj_symm (T y) y, Complex.sub_re, Complex.conj_re, sub_self]
  have hre_eq : (⟪y - T y, y + T y⟫_ℂ).re = ‖y‖ ^ 2 - ‖T y‖ ^ 2 := by
    have hexp : ⟪y - T y, y + T y⟫_ℂ =
        ⟪y, y⟫_ℂ - ⟪T y, T y⟫_ℂ + (⟪y, T y⟫_ℂ - ⟪T y, y⟫_ℂ) := by
      rw [inner_sub_left, inner_add_right, inner_add_right]
      ring
    rw [hexp, Complex.add_re, hre_cross, add_zero, Complex.sub_re]
    have hy : (⟪y, y⟫_ℂ).re = ‖y‖ ^ 2 := by
      simpa using (inner_self_eq_norm_sq (𝕜 := ℂ) y)
    have hTy : (⟪T y, T y⟫_ℂ).re = ‖T y‖ ^ 2 := by
      simpa using (inner_self_eq_norm_sq (𝕜 := ℂ) (T y))
    rw [hy, hTy]
  have hsq : ‖T y‖ ^ 2 ≤ r ^ 2 * ‖y‖ ^ 2 := by
    have h1 := pow_le_pow_left₀ (norm_nonneg (T y)) (hT y) 2
    simpa [mul_pow] using h1
  rw [hre_eq]
  linarith

end ContractionStability

end HilbertPolya.ReversePositivity
