import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.Calculus.Deriv.Mul

/-!
# Hermite–Biehler Positivity, Chiral Resolvent Hermiticity, and Cauchy-Kernel Positivity

Formal verification of the structural operator-theoretic lemmas underlying
both symmetric (`ζ(s)`) and chiral time-reversal-breaking (`L(s, χ)`) de Branges
Hilbert space reconstructions (Hard Problem B):

1. **Finite-Product Real-Zero Hermite–Biehler Positivity:**
   For any nonzero polynomial `P(z) = c * ∏ i ∈ s, (z - γ i)` with real roots `γ i : ℝ`
   and nonempty `s`, on the upper half-plane `0 < z.im`:
   - `-(P'(z) / P(z))` has strictly positive imaginary part (Laguerre positivity);
   - `E(z) := P(z) + i * P'(z)` satisfies the strict Hermite–Biehler inequality
     `‖E^#(z)‖ < ‖E(z)‖`, and `‖E^#(x)‖ = ‖E(x)‖` on `ℝ`.
2. **Exact Chiral Reproducing Kernel & General Resolvent Matrix (`B₀ ≠ 0`):**
   - Exact Hermiticity of `reproKernel A B w₁ w₂`.
   - Exact algebraic equivalence between the rank-one-corrected chiral resolvent matrix
     `chiralResolventMatrix A B A₀ B₀ w₁ w₂` and
     `(1 / star w₂) * (K(w₁, w₂) - (star (A w₂) / A₀) * K(w₁, 0))`
     for general chiral functions with `B₀ ≠ 0`.
   - Exact Hermiticity `star (R_{w₂,w₁}) = R_{w₁,w₂}` for all real `A₀ ≠ 0, B₀ ∈ ℝ`.
3. **Cauchy-Kernel Gram Matrix Positive Semi-Definiteness:**
   For any finite nodes `w : Fin n → ℂ` in the upper half-plane `0 < (w j).im`, the
   Cauchy-Gram matrix `1 / (I * (star (w k) - w j))` is positive semi-definite.
-/

namespace HilbertPolya.HermiteBiehlerPositivity

open Complex Filter MeasureTheory intervalIntegral
open scoped Topology

/-! ### Part 1: Finite-Product Real-Zero Hermite–Biehler Positivity -/

section RealZeroHermiteBiehler

variable {ι : Type*} [DecidableEq ι]

noncomputable def polyOfRoots (c : ℝ) (s : Finset ι) (γ : ι → ℝ) (z : ℂ) : ℂ :=
  (c : ℂ) * ∏ i ∈ s, (z - (γ i : ℂ))

noncomputable def polyDerivOfRoots (c : ℝ) (s : Finset ι) (γ : ι → ℝ) (z : ℂ) : ℂ :=
  (c : ℂ) * ∑ i ∈ s, ∏ j ∈ s.erase i, (z - (γ j : ℂ))

noncomputable def hermiteBiehlerE (c : ℝ) (s : Finset ι) (γ : ι → ℝ) (z : ℂ) : ℂ :=
  polyOfRoots c s γ z + Complex.I * polyDerivOfRoots c s γ z

noncomputable def hermiteBiehlerESharp (c : ℝ) (s : Finset ι) (γ : ι → ℝ) (z : ℂ) : ℂ :=
  star (hermiteBiehlerE c s γ (star z))

theorem hasDerivAt_polyOfRoots (c : ℝ) (s : Finset ι) (γ : ι → ℝ) (z : ℂ) :
    HasDerivAt (polyOfRoots c s γ) (polyDerivOfRoots c s γ z) z := by
  unfold polyOfRoots polyDerivOfRoots
  have hprod :
      HasDerivAt (fun w : ℂ => ∏ i ∈ s, (w - (γ i : ℂ)))
        (∑ i ∈ s, (∏ j ∈ s.erase i, (z - (γ j : ℂ))) • (1 : ℂ)) z :=
    HasDerivAt.fun_finsetProd (u := s)
      (f := fun i w => w - (γ i : ℂ)) (f' := fun _ => (1 : ℂ)) fun i _ =>
      (hasDerivAt_id z).sub_const (γ i : ℂ)
  simpa [smul_eq_mul] using hprod.const_mul (c : ℂ)

lemma sub_ofReal_ne_zero_of_im_pos {z : ℂ} (hz : 0 < z.im) (r : ℝ) :
    z - (r : ℂ) ≠ 0 := by
  intro h
  have him : (z - (r : ℂ)).im = 0 := by rw [h]; simp
  simp only [Complex.sub_im, Complex.ofReal_im, sub_zero] at him
  linarith

omit [DecidableEq ι] in
theorem polyOfRoots_ne_zero_of_im_pos {c : ℝ} (hc : c ≠ 0) (s : Finset ι) (γ : ι → ℝ)
    {z : ℂ} (hz : 0 < z.im) : polyOfRoots c s γ z ≠ 0 := by
  unfold polyOfRoots
  refine mul_ne_zero (Complex.ofReal_ne_zero.mpr hc) ?_
  refine Finset.prod_ne_zero_iff.mpr fun i _ => sub_ofReal_ne_zero_of_im_pos hz (γ i)

theorem logDeriv_polyOfRoots {c : ℝ} (hc : c ≠ 0) (s : Finset ι) (γ : ι → ℝ)
    {z : ℂ} (hz : 0 < z.im) :
    polyDerivOfRoots c s γ z / polyOfRoots c s γ z = ∑ i ∈ s, (z - (γ i : ℂ))⁻¹ := by
  have hc' : (c : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hc
  have hprod_ne : (∏ j ∈ s, (z - (γ j : ℂ))) ≠ 0 :=
    Finset.prod_ne_zero_iff.mpr fun j _ => sub_ofReal_ne_zero_of_im_pos hz (γ j)
  unfold polyDerivOfRoots polyOfRoots
  rw [mul_div_mul_left _ _ hc', Finset.sum_div]
  refine Finset.sum_congr rfl fun i hi => ?_
  have hi_ne : z - (γ i : ℂ) ≠ 0 := sub_ofReal_ne_zero_of_im_pos hz (γ i)
  have hsplit : (z - (γ i : ℂ)) * (∏ j ∈ s.erase i, (z - (γ j : ℂ))) = ∏ j ∈ s, (z - (γ j : ℂ)) :=
    Finset.mul_prod_erase s (fun j => z - (γ j : ℂ)) hi
  calc
    (∏ j ∈ s.erase i, (z - (γ j : ℂ))) / (∏ j ∈ s, (z - (γ j : ℂ)))
        = (∏ j ∈ s.erase i, (z - (γ j : ℂ))) /
            ((z - (γ i : ℂ)) * ∏ j ∈ s.erase i, (z - (γ j : ℂ))) := by rw [hsplit]
    _ = (z - (γ i : ℂ))⁻¹ := by
          have herase_ne : (∏ j ∈ s.erase i, (z - (γ j : ℂ))) ≠ 0 := by
            intro h0
            rw [h0, mul_zero] at hsplit
            exact hprod_ne hsplit.symm
          field_simp [hi_ne, herase_ne]

lemma neg_inv_sub_ofReal_im_pos {z : ℂ} (hz : 0 < z.im) (r : ℝ) :
    0 < (-(z - (r : ℂ))⁻¹).im := by
  have hne : z - (r : ℂ) ≠ 0 := sub_ofReal_ne_zero_of_im_pos hz r
  have hns : 0 < Complex.normSq (z - (r : ℂ)) := Complex.normSq_pos.mpr hne
  rw [Complex.neg_im, Complex.inv_im]
  simp only [Complex.sub_im, Complex.ofReal_im, sub_zero]
  rw [neg_div, neg_neg]
  exact div_pos hz hns

theorem neg_logDeriv_im_pos {c : ℝ} (hc : c ≠ 0) {s : Finset ι} (hs : s.Nonempty) (γ : ι → ℝ)
    {z : ℂ} (hz : 0 < z.im) :
    0 < (-(polyDerivOfRoots c s γ z / polyOfRoots c s γ z)).im := by
  rw [logDeriv_polyOfRoots hc s γ hz, ← Finset.sum_neg_distrib, Complex.im_sum]
  exact Finset.sum_pos (fun i _ => neg_inv_sub_ofReal_im_pos hz (γ i)) hs

lemma hermiteBiehlerESharp_eq (c : ℝ) (s : Finset ι) (γ : ι → ℝ) (z : ℂ) :
    hermiteBiehlerESharp c s γ z = polyOfRoots c s γ z - Complex.I * polyDerivOfRoots c s γ z := by
  unfold hermiteBiehlerESharp hermiteBiehlerE polyOfRoots polyDerivOfRoots
  simp [star_sum, star_prod, sub_eq_add_neg]

lemma normSq_one_add_mul_I_sub (w : ℂ) :
    Complex.normSq (1 + Complex.I * w) - Complex.normSq (1 - Complex.I * w) = 4 * (-w).im := by
  simp only [Complex.normSq_apply, Complex.add_re, Complex.add_im, Complex.sub_re, Complex.sub_im,
    Complex.one_re, Complex.one_im, Complex.mul_re, Complex.mul_im, Complex.I_re, Complex.I_im,
    Complex.neg_im]
  ring

theorem hermiteBiehler_normSq_diff {c : ℝ} (hc : c ≠ 0) (s : Finset ι) (γ : ι → ℝ)
    {z : ℂ} (hz : 0 < z.im) :
    Complex.normSq (hermiteBiehlerE c s γ z) - Complex.normSq (hermiteBiehlerESharp c s γ z) =
      4 * Complex.normSq (polyOfRoots c s γ z) *
        (-(polyDerivOfRoots c s γ z / polyOfRoots c s γ z)).im := by
  set P := polyOfRoots c s γ z
  set D := polyDerivOfRoots c s γ z
  set w := D / P
  have hP : P ≠ 0 := polyOfRoots_ne_zero_of_im_pos hc s γ hz
  have hD : D = P * w := by simp [w, mul_div_cancel₀ _ hP]
  rw [hermiteBiehlerESharp_eq]
  unfold hermiteBiehlerE
  change Complex.normSq (P + Complex.I * D) - Complex.normSq (P - Complex.I * D) =
    4 * Complex.normSq P * (-w).im
  have h1 : P + Complex.I * D = P * (1 + Complex.I * w) := by rw [hD]; ring
  have h2 : P - Complex.I * D = P * (1 - Complex.I * w) := by rw [hD]; ring
  rw [h1, h2, Complex.normSq_mul, Complex.normSq_mul, ← mul_sub, normSq_one_add_mul_I_sub w]
  ring

/-- Strict Hermite–Biehler inequality `‖E^#(z)‖ < ‖E(z)‖` for `Im z > 0`. -/
theorem hermiteBiehler_strict_pos {c : ℝ} (hc : c ≠ 0) {s : Finset ι} (hs : s.Nonempty)
    (γ : ι → ℝ) {z : ℂ} (hz : 0 < z.im) :
    ‖hermiteBiehlerESharp c s γ z‖ < ‖hermiteBiehlerE c s γ z‖ := by
  have hP : 0 < Complex.normSq (polyOfRoots c s γ z) :=
    Complex.normSq_pos.mpr (polyOfRoots_ne_zero_of_im_pos hc s γ hz)
  have him : 0 < (-(polyDerivOfRoots c s γ z / polyOfRoots c s γ z)).im :=
    neg_logDeriv_im_pos hc hs γ hz
  have hdiff :
      0 < Complex.normSq (hermiteBiehlerE c s γ z) -
            Complex.normSq (hermiteBiehlerESharp c s γ z) := by
    rw [hermiteBiehler_normSq_diff hc s γ hz]
    positivity
  have hns_lt :
      Complex.normSq (hermiteBiehlerESharp c s γ z) < Complex.normSq (hermiteBiehlerE c s γ z) :=
    sub_pos.mp hdiff
  rw [Complex.normSq_eq_norm_sq, Complex.normSq_eq_norm_sq] at hns_lt
  nlinarith [norm_nonneg (hermiteBiehlerESharp c s γ z), norm_nonneg (hermiteBiehlerE c s γ z)]

/-- Exact unimodularity boundary symmetry `‖E^#(x)‖ = ‖E(x)‖` along `x : ℝ`. -/
theorem hermiteBiehler_boundary_eq (c : ℝ) (s : Finset ι) (γ : ι → ℝ) (x : ℝ) :
    ‖hermiteBiehlerESharp c s γ (x : ℂ)‖ = ‖hermiteBiehlerE c s γ (x : ℂ)‖ := by
  unfold hermiteBiehlerESharp
  have hx : star (x : ℂ) = (x : ℂ) := by simp
  rw [hx, norm_star]

end RealZeroHermiteBiehler

/-! ### Part 2: General Chiral Reproducing Kernel & Chiral Resolvent Matrix (`B₀ ≠ 0`) -/

section ChiralResolventMatrix

/-- Reproducing kernel `K(w₁, w₂) = (B(w₁) * star(A(w₂)) - A(w₁) * star(B(w₂))) / (π * (w₁ - star w₂))`. -/
noncomputable def reproKernel (A B : ℂ → ℂ) (w₁ w₂ : ℂ) : ℂ :=
  (B w₁ * star (A w₂) - A w₁ * star (B w₂)) / ((Real.pi : ℂ) * (w₁ - star w₂))

/-- General chiral resolvent matrix `R_{jk} = ⟨R₀ K(·, w_k), K(·, w_j)⟩` including the rank-one `B₀ ≠ 0` correction. -/
noncomputable def chiralResolventMatrix (A B : ℂ → ℂ) (A₀ B₀ : ℝ) (w₁ w₂ : ℂ) : ℂ :=
  (star w₂ * B w₁ * star (A w₂) - w₁ * A w₁ * star (B w₂)) /
      ((Real.pi : ℂ) * w₁ * star w₂ * (w₁ - star w₂)) +
    ((B₀ : ℂ) / ((Real.pi : ℂ) * (A₀ : ℂ))) * (A w₁ * star (A w₂)) / (w₁ * star w₂)

theorem reproKernel_hermitian (A B : ℂ → ℂ) (w₁ w₂ : ℂ) :
    star (reproKernel A B w₂ w₁) = reproKernel A B w₁ w₂ := by
  unfold reproKernel
  simp only [star_div₀, star_sub, star_mul, star_star]
  have hpi : star (Real.pi : ℂ) = (Real.pi : ℂ) := Complex.conj_ofReal _
  rw [hpi]
  have h_top : A w₁ * star (B w₂) - B w₁ * star (A w₂) = -(B w₁ * star (A w₂) - A w₁ * star (B w₂)) := by
    ring
  have h_bot : (star w₂ - w₁) * (Real.pi : ℂ) = -((Real.pi : ℂ) * (w₁ - star w₂)) := by
    ring
  rw [h_top, h_bot, neg_div_neg_eq]

/--
Exact algebraic identity showing that the general rank-one-corrected chiral resolvent matrix
equals `(1 / star w₂) * (K(w₁, w₂) - (star (A w₂) / A₀) * K(w₁, 0))` even when `B₀ ≠ 0`.
-/
theorem chiralResolventMatrix_eq_kernel_diff (A B : ℂ → ℂ) {A₀ B₀ : ℝ}
    (hA₀ : A₀ ≠ 0) {w₁ w₂ : ℂ} (hw₁ : w₁ ≠ 0) (hw₂ : w₂ ≠ 0) (hne : w₁ ≠ star w₂) :
    chiralResolventMatrix A B A₀ B₀ w₁ w₂ =
      (1 / star w₂) *
        (reproKernel A B w₁ w₂ -
          (star (A w₂) / (A₀ : ℂ)) * ((B w₁ * (A₀ : ℂ) - A w₁ * (B₀ : ℂ)) / ((Real.pi : ℂ) * w₁))) := by
  unfold chiralResolventMatrix reproKernel
  have hA₀' : (A₀ : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hA₀
  have hpi : (Real.pi : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr Real.pi_ne_zero
  have hw₂' : star w₂ ≠ 0 := star_ne_zero.mpr hw₂
  have hsub : w₁ - star w₂ ≠ 0 := sub_ne_zero.mpr hne
  field_simp [hA₀', hpi, hw₁, hw₂', hsub]
  ring

/-- Exact Hermiticity of the general chiral resolvent matrix `star(R_{w₂,w₁}) = R_{w₁,w₂}` with `B₀ ≠ 0`. -/
theorem chiralResolventMatrix_hermitian (A B : ℂ → ℂ) (A₀ B₀ : ℝ) (w₁ w₂ : ℂ) :
    star (chiralResolventMatrix A B A₀ B₀ w₂ w₁) = chiralResolventMatrix A B A₀ B₀ w₁ w₂ := by
  unfold chiralResolventMatrix
  simp only [star_add, star_div₀, star_sub, star_mul, star_star]
  have hpi : star (Real.pi : ℂ) = (Real.pi : ℂ) := Complex.conj_ofReal _
  have hA₀ : star (A₀ : ℂ) = (A₀ : ℂ) := Complex.conj_ofReal _
  have hB₀ : star (B₀ : ℂ) = (B₀ : ℂ) := Complex.conj_ofReal _
  rw [hpi, hA₀, hB₀]
  have hd1 :
      (star w₂ - w₁) * (w₁ * (star w₂ * (Real.pi : ℂ))) =
        -((Real.pi : ℂ) * w₁ * star w₂ * (w₁ - star w₂)) := by ring
  have hnum1 :
      A w₁ * (star (B w₂) * w₁) - B w₁ * (star (A w₂) * star w₂) =
        -(star w₂ * B w₁ * star (A w₂) - w₁ * A w₁ * star (B w₂)) := by ring
  rw [hd1, hnum1, neg_div_neg_eq]
  congr 1
  rw [show A w₁ * star (A w₂) * ((B₀ : ℂ) / ((A₀ : ℂ) * (Real.pi : ℂ))) / (w₁ * star w₂) =
        (B₀ : ℂ) / ((Real.pi : ℂ) * (A₀ : ℂ)) * (A w₁ * star (A w₂)) / (w₁ * star w₂) by ring]

/-- Uncorrected resolvent matrix obtained by omitting the `B₀` rank-one term (`B₀ = 0` specialization). -/
noncomputable def chiralResolventBase (A B : ℂ → ℂ) (w₁ w₂ : ℂ) : ℂ :=
  (star w₂ * B w₁ * star (A w₂) - w₁ * A w₁ * star (B w₂)) /
    ((Real.pi : ℂ) * w₁ * star w₂ * (w₁ - star w₂))

/-- Even when `B₀ ≠ 0`, omitting the rank-one term STILL leaves `chiralResolventBase` algebraically Hermitian! -/
theorem chiralResolventBase_hermitian (A B : ℂ → ℂ) (w₁ w₂ : ℂ) :
    star (chiralResolventBase A B w₂ w₁) = chiralResolventBase A B w₁ w₂ := by
  unfold chiralResolventBase
  simp only [star_div₀, star_sub, star_mul, star_star]
  have hpi : star (Real.pi : ℂ) = (Real.pi : ℂ) := Complex.conj_ofReal _
  rw [hpi]
  have hd1 :
      (star w₂ - w₁) * (w₁ * (star w₂ * (Real.pi : ℂ))) =
        -((Real.pi : ℂ) * w₁ * star w₂ * (w₁ - star w₂)) := by ring
  have hnum1 :
      A w₁ * (star (B w₂) * w₁) - B w₁ * (star (A w₂) * star w₂) =
        -(star w₂ * B w₁ * star (A w₂) - w₁ * A w₁ * star (B w₂)) := by ring
  rw [hd1, hnum1, neg_div_neg_eq]

/--
Exact discrepancy when omitting the `B₀` rank-one term: `chiralResolventMatrix - chiralResolventBase`
equals the Hermitian rank-one outer product `(B₀ / (π * A₀)) * (A w₁ * star (A w₂)) / (w₁ * star w₂)`,
which is nonzero whenever `B₀ ≠ 0`, `A w₁ ≠ 0`, and `A w₂ ≠ 0`.
-/
theorem chiralResolventMatrix_sub_base_eq (A B : ℂ → ℂ) (A₀ B₀ : ℝ) (w₁ w₂ : ℂ) :
    chiralResolventMatrix A B A₀ B₀ w₁ w₂ - chiralResolventBase A B w₁ w₂ =
      ((B₀ : ℂ) / ((Real.pi : ℂ) * (A₀ : ℂ))) * (A w₁ * star (A w₂)) / (w₁ * star w₂) := by
  unfold chiralResolventMatrix chiralResolventBase
  ring

/-- Diagonal reproducing kernel for `A = P`, `B = -P'` in terms of `‖E(w)‖² - ‖E^#(w)‖²`. -/
theorem reproKernel_polyOfRoots_diag_eq {ι : Type*} [DecidableEq ι]
    {c : ℝ} (hc : c ≠ 0) (s : Finset ι) (γ : ι → ℝ) {w : ℂ} (hw : 0 < w.im) :
    reproKernel (polyOfRoots c s γ) (fun z => -polyDerivOfRoots c s γ z) w w =
      (((Complex.normSq (hermiteBiehlerE c s γ w) -
          Complex.normSq (hermiteBiehlerESharp c s γ w)) / (4 * Real.pi * w.im) : ℝ) : ℂ) := by
  set P := polyOfRoots c s γ w
  set D := polyDerivOfRoots c s γ w
  have hP : P ≠ 0 := polyOfRoots_ne_zero_of_im_pos hc s γ hw
  have hD : D = P * (D / P) := by simp [mul_div_cancel₀ _ hP]
  have hw_sub : w - star w = ((2 * w.im : ℝ) : ℂ) * Complex.I := by
    apply Complex.ext
    · simp [Complex.conj_re]
    · simp [Complex.conj_im]; ring
  have h_num :
      (-D) * star P - P * star (-D) =
        ((2 * Complex.normSq P * (-(D / P)).im : ℝ) : ℂ) * Complex.I := by
    have h_conj : P * star (D / P) * star P - (D / P) * P * star P =
        -(Complex.normSq P : ℂ) * ((D / P) - star (D / P)) := by
      have hns : (Complex.normSq P : ℂ) = P * star P := by
        rw [Complex.normSq_eq_conj_mul_self]; exact mul_comm _ _
      rw [hns]
      ring
    have h_im_fn : ∀ u : ℂ, u - star u = ((2 * u.im : ℝ) : ℂ) * Complex.I := by
      intro u
      apply Complex.ext
      · simp [Complex.conj_re]
      · simp [Complex.conj_im]; ring
    have h_im : (D / P) - star (D / P) = ((2 * (D / P).im : ℝ) : ℂ) * Complex.I :=
      h_im_fn (D / P)
    calc
      (-D) * star P - P * star (-D)
          = P * star D - D * star P := by simp only [star_neg]; ring
      _ = P * star (P * (D / P)) - (P * (D / P)) * star P := by rw [← hD]
      _ = P * star (D / P) * star P - (D / P) * P * star P := by
          simp only [star_mul]; ring
      _ = -(Complex.normSq P : ℂ) * ((D / P) - star (D / P)) := h_conj
      _ = -(Complex.normSq P : ℂ) * (((2 * (D / P).im : ℝ) : ℂ) * Complex.I) := by rw [h_im]
      _ = ((2 * Complex.normSq P * (-(D / P)).im : ℝ) : ℂ) * Complex.I := by
          simp only [Complex.neg_im, Complex.ofReal_mul, Complex.ofReal_neg, Complex.ofReal_ofNat]
          ring
  have h_pi : (Real.pi : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr Real.pi_ne_zero
  have h_wim : ((2 * w.im : ℝ) : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (by linarith)
  unfold reproKernel
  rw [h_num, hw_sub, hermiteBiehler_normSq_diff hc s γ hw]
  simp only [Complex.ofReal_div, Complex.ofReal_mul, Complex.ofReal_ofNat]
  field_simp [h_pi, h_wim, Complex.I_ne_zero]
  ring

/-- Strict positivity of the diagonal reproducing kernel `0 < K(w, w).re` on `Im w > 0`. -/
theorem reproKernel_polyOfRoots_diag_pos {ι : Type*} [DecidableEq ι]
    {c : ℝ} (hc : c ≠ 0) {s : Finset ι} (hs : s.Nonempty) (γ : ι → ℝ)
    {w : ℂ} (hw : 0 < w.im) :
    0 < (reproKernel (polyOfRoots c s γ) (fun z => -polyDerivOfRoots c s γ z) w w).re := by
  rw [reproKernel_polyOfRoots_diag_eq hc s γ hw, Complex.ofReal_re, hermiteBiehler_normSq_diff hc s γ hw]
  have hP : 0 < Complex.normSq (polyOfRoots c s γ w) :=
    Complex.normSq_pos.mpr (polyOfRoots_ne_zero_of_im_pos hc s γ hw)
  have him : 0 < (-(polyDerivOfRoots c s γ w / polyOfRoots c s γ w)).im :=
    neg_logDeriv_im_pos hc hs γ hw
  have hden : 0 < 4 * Real.pi * w.im := by positivity
  exact div_pos (by positivity) hden

end ChiralResolventMatrix

/-! ### Part 3: Cauchy-Kernel Gram Matrix Positive Semi-Definiteness -/

section CauchyKernelPositivity

lemma im_mul_I_sub_star_neg {z₁ z₂ : ℂ} (hz₁ : 0 < z₁.im) (hz₂ : 0 < z₂.im) :
    (Complex.I * (z₁ - star z₂)).re < 0 := by
  simp only [Complex.mul_re, Complex.I_re, Complex.I_im, zero_mul, Complex.sub_im,
    Complex.star_def, Complex.conj_im, sub_neg_eq_add]
  linarith

lemma I_mul_sub_star_ne_zero {z₁ z₂ : ℂ} (hz₁ : 0 < z₁.im) (hz₂ : 0 < z₂.im) :
    Complex.I * (z₁ - star z₂) ≠ 0 := by
  intro h
  have hre := im_mul_I_sub_star_neg hz₁ hz₂
  rw [h, Complex.zero_re] at hre
  exact lt_irrefl 0 hre

lemma tendsto_exp_mul_I_sub_star_zero {z₁ z₂ : ℂ} (hz₁ : 0 < z₁.im) (hz₂ : 0 < z₂.im) :
    Tendsto (fun R : ℝ => Complex.exp (Complex.I * (z₁ - star z₂) * (R : ℂ))) atTop (𝓝 0) := by
  rw [tendsto_zero_iff_norm_tendsto_zero]
  have hnorm :
      (fun R : ℝ => ‖Complex.exp (Complex.I * (z₁ - star z₂) * (R : ℂ))‖) =
        fun R : ℝ => Real.exp ((Complex.I * (z₁ - star z₂)).re * R) := by
    ext R
    rw [Complex.norm_exp]
    simp [Complex.mul_re]
  rw [hnorm]
  refine Real.tendsto_exp_atBot.comp ?_
  have hneg : (Complex.I * (z₁ - star z₂)).re < 0 := im_mul_I_sub_star_neg hz₁ hz₂
  exact tendsto_id.const_mul_atTop_of_neg hneg

/--
Positive semi-definiteness of the upper-half-plane Cauchy kernel:
for any `w : Fin n → ℂ` with `0 < (w j).im` and any `c : Fin n → ℂ`,
`0 ≤ (∑ j, ∑ k, star (c j) * c k / (I * (star (w j) - w k))).re`.
-/
theorem cauchy_kernel_gram_nonneg {n : ℕ} (w : Fin n → ℂ) (hw : ∀ j, 0 < (w j).im)
    (c : Fin n → ℂ) :
    0 ≤ (∑ j : Fin n, ∑ k : Fin n,
      star (c j) * c k / (Complex.I * (star (w j) - w k))).re := by
  let f : ℝ → ℂ := fun t => ∑ j : Fin n, c j * Complex.exp (Complex.I * w j * (t : ℂ))
  have hf_cont : Continuous f := by
    refine continuous_finsetSum _ fun j _ => continuous_const.mul ?_
    exact Complex.continuous_exp.comp (continuous_const.mul Complex.continuous_ofReal)
  have h_nonneg_int : ∀ R : ℝ, 0 ≤ R → 0 ≤ ∫ t in (0 : ℝ)..R, ‖f t‖ ^ 2 := by
    intro R hR
    exact intervalIntegral.integral_nonneg hR fun t _ => sq_nonneg _
  have h_normSq_eq : ∀ t : ℝ,
      ((‖f t‖ ^ 2 : ℝ) : ℂ) =
        ∑ j : Fin n, ∑ k : Fin n,
          star (c j) * c k * Complex.exp (Complex.I * (w k - star (w j)) * (t : ℂ)) := by
    intro t
    have hnorm : ((‖f t‖ ^ 2 : ℝ) : ℂ) = star (f t) * f t := by
      rw [← Complex.normSq_eq_norm_sq, Complex.normSq_eq_conj_mul_self]
      rfl
    rw [hnorm]
    simp only [f, star_sum, star_mul, Complex.star_def, ← Complex.exp_conj]
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hexp :
        (starRingEnd ℂ) (Complex.I * w j * (t : ℂ)) + Complex.I * w k * (t : ℂ) =
          Complex.I * (w k - star (w j)) * (t : ℂ) := by
      simp only [map_mul, Complex.conj_I, Complex.conj_ofReal]
      change -Complex.I * star (w j) * (t : ℂ) + Complex.I * w k * (t : ℂ) =
        Complex.I * (w k - star (w j)) * (t : ℂ)
      ring
    calc
      Complex.exp ((starRingEnd ℂ) (Complex.I * w j * (t : ℂ))) * (starRingEnd ℂ) (c j) *
          (c k * Complex.exp (Complex.I * w k * (t : ℂ)))
          = (starRingEnd ℂ) (c j) * c k *
              (Complex.exp ((starRingEnd ℂ) (Complex.I * w j * (t : ℂ))) *
                Complex.exp (Complex.I * w k * (t : ℂ))) := by ring
      _ = (starRingEnd ℂ) (c j) * c k * Complex.exp (Complex.I * (w k - star (w j)) * (t : ℂ)) := by
          rw [← Complex.exp_add, hexp]
  have h_int_eq : ∀ R : ℝ,
      ((∫ t in (0 : ℝ)..R, ‖f t‖ ^ 2 : ℝ) : ℂ) =
        ∑ j : Fin n, ∑ k : Fin n,
          star (c j) * c k *
            ((Complex.exp (Complex.I * (w k - star (w j)) * (R : ℂ)) - 1) /
              (Complex.I * (w k - star (w j)))) := by
    intro R
    rw [← intervalIntegral.integral_ofReal]
    simp_rw [h_normSq_eq]
    have hint_term : ∀ j k : Fin n,
        IntervalIntegrable
          (fun t : ℝ => star (c j) * c k * Complex.exp (Complex.I * (w k - star (w j)) * (t : ℂ)))
          volume 0 R := fun j k =>
      (Continuous.intervalIntegrable (by fun_prop) 0 R)
    have hint_row : ∀ j : Fin n,
        IntervalIntegrable
          (fun t : ℝ => ∑ k : Fin n,
            star (c j) * c k * Complex.exp (Complex.I * (w k - star (w j)) * (t : ℂ)))
          volume 0 R := fun j =>
      (Continuous.intervalIntegrable (by fun_prop) 0 R)
    rw [intervalIntegral.integral_finsetSum fun j _ => hint_row j]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [intervalIntegral.integral_finsetSum fun k _ => hint_term j k]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [intervalIntegral.integral_const_mul]
    have hne : Complex.I * (w k - star (w j)) ≠ 0 := I_mul_sub_star_ne_zero (hw k) (hw j)
    rw [_root_.integral_exp_mul_complex hne]
    simp only [Complex.ofReal_zero, mul_zero, Complex.exp_zero]
  have h_tendsto :
      Tendsto (fun R : ℝ => ∫ t in (0 : ℝ)..R, ‖f t‖ ^ 2) atTop
        (𝓝 (∑ j : Fin n, ∑ k : Fin n,
          star (c j) * c k / (Complex.I * (star (w j) - w k))).re) := by
    have h_eq_re :
        (fun R : ℝ => ∫ t in (0 : ℝ)..R, ‖f t‖ ^ 2) =
          fun R : ℝ =>
            (∑ j : Fin n, ∑ k : Fin n,
              star (c j) * c k *
                ((Complex.exp (Complex.I * (w k - star (w j)) * (R : ℂ)) - 1) /
                  (Complex.I * (w k - star (w j))))).re := by
      ext R
      rw [← Complex.ofReal_re (∫ t in (0 : ℝ)..R, ‖f t‖ ^ 2), h_int_eq R]
    rw [h_eq_re]
    refine (Complex.continuous_re.continuousAt.tendsto.comp ?_)
    have h_term : ∀ j k : Fin n,
        Tendsto
          (fun R : ℝ =>
            star (c j) * c k *
              ((Complex.exp (Complex.I * (w k - star (w j)) * (R : ℂ)) - 1) /
                (Complex.I * (w k - star (w j)))))
          atTop
          (𝓝 (star (c j) * c k / (Complex.I * (star (w j) - w k)))) := by
      intro j k
      have hexp0 := tendsto_exp_mul_I_sub_star_zero (hw k) (hw j)
      have hdiv := ((hexp0.sub_const 1).div_const (Complex.I * (w k - star (w j)))).const_mul
        (star (c j) * c k)
      have hlim :
          star (c j) * c k * (((0 : ℂ) - 1) / (Complex.I * (w k - star (w j)))) =
            star (c j) * c k / (Complex.I * (star (w j) - w k)) := by
        rw [show Complex.I * (w k - star (w j)) = -(Complex.I * (star (w j) - w k)) by ring]
        rw [zero_sub, neg_div_neg_eq, mul_div_assoc', mul_one]
      rwa [hlim] at hdiv
    exact tendsto_finsetSum Finset.univ fun j _ =>
      tendsto_finsetSum Finset.univ fun k _ => h_term j k
  exact ge_of_tendsto h_tendsto (eventually_ge_atTop (0 : ℝ) |>.mono h_nonneg_int)

end CauchyKernelPositivity

end HilbertPolya.HermiteBiehlerPositivity
