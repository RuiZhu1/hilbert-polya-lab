import HilbertPolya.HermiteBiehlerPositivity
import HilbertPolya.SchattenKonigDeterminant
import Mathlib.Analysis.Calculus.Deriv.Star
import Mathlib.Analysis.Calculus.Deriv.Slope
import Mathlib.Analysis.ODE.Gronwall
import Mathlib.Analysis.Complex.Order
import Mathlib.Analysis.SpecialFunctions.Log.Summable
import Mathlib.LinearAlgebra.Matrix.PosDef

/-!
# Infinite-Dimensional Krein–de Branges, 2×2 Canonical Systems & `ℓ^p` Regularized Determinants

Strictly unconditional (Zero-RH isolated: zero dependence on critical-line conjectures)
formalization of the general analytic and operator-theoretic foundation underlying
de Branges spaces, canonical differential systems, and infinite-dimensional Schatten–Carleman
regularized determinants:

1. **General Hermite–Biehler Functions & Reproducing Kernels:**
   - Schwarz conjugate reflection `conjReflect E z = star (E (star z))`, Hermite–Biehler
     components `hbA`, `hbB` (`E = hbA E - i * hbB E`), strict Hermite–Biehler predicate
     `IsHermiteBiehler E`, de Branges reproducing kernel `deBrangesKernel E z w`, and
     diagonal kernel `deBrangesDiagKernel E z`.
   - Upper half-plane zero-freeness (`E z ≠ 0` on `0 < z.im`), exact identity
     `‖E z‖ ^ 2 - ‖conjReflect E z‖ ^ 2 = 4 * (hbB E z * star (hbA E z)).im`,
     strict diagonal kernel positivity on `0 < z.im`, real-axis Wronskian derivative limit
     (`Tendsto (fun w => deBrangesKernel E w x) (nhdsWithin (x : ℂ) {(x : ℂ)}ᶜ) ...`),
     and Hardy / reproducing Gram matrix PSD + Cauchy–Schwarz point-evaluation bound.
2. **Continuous 2×2 Canonical Differential Systems on `[0, L]`:**
   - For any continuous real-symmetric positive semi-definite `2 × 2` Hamiltonian `H(t)` on
     `[0, L]` and differentiable canonical solution `(A(t, z), B(t, z))` satisfying
     `A'(t, z) = -z (H_{10}(t) A(t, z) + H_{11}(t) B(t, z))` and
     `B'(t, z) =  z (H_{00}(t) A(t, z) + H_{01}(t) B(t, z))`:
   - Pointwise symplectic Wronskian `HasDerivAt`, Grönwall propagation of real-symmetry and
     backward nonvanishing, **Christoffel–Darboux Canonical Integral Formula** via
     `intervalIntegral.integral_eq_sub_of_hasDerivAt`, and the **Krein–de Branges Forward
     Hermite–Biehler Theorem** (positive integrated Hamiltonian energy implies strict
     `‖E^#(L, z)‖ < ‖E(L, z)‖` on `0 < z.im`, plus positive-definite Hamiltonian corollary and
     canonical Gram-matrix PSD).
3. **Infinite-Dimensional `ℓ^p(ℕ)` Regularized Determinants `det_p(I + Λ)`:**
   - Single-sided Weierstrass log-factor `weierstrassLogFactor p u` and sharp power-law bound
     `|weierstrassLogFactor p u| ≤ |u| ^ p / (p * (1 - r))` for `p ≥ 1`, `|u| ≤ r < 1`.
   - Summability on `ℓ^p(ℕ)` with `|λ n| ≤ r < 1`, definition `fredholmDetP p lam := exp (∑' n, ...)`,
     strict positivity `0 < fredholmDetP p lam`, infinite-product `HasProd` and partial-product
     convergence, and ratio/inversion/order-stepping identities.
-/

set_option autoImplicit false

namespace HilbertPolya.DeBrangesCanonicalFoundation

open Complex Real Filter MeasureTheory Topology Finset

/-! ### Part 1: General Hermite–Biehler Functions & Reproducing Kernels -/

section GeneralHermiteBiehler

/-- Schwarz conjugate reflection `E^#(z) = star (E (star z))`. -/
noncomputable def conjReflect (E : ℂ → ℂ) (z : ℂ) : ℂ :=
  star (E (star z))

/-- Real-part canonical generator `A(z) = (E(z) + E^#(z)) / 2`. -/
noncomputable def hbA (E : ℂ → ℂ) (z : ℂ) : ℂ :=
  (E z + conjReflect E z) / 2

/-- Imaginary-part canonical generator `B(z) = i (E(z) - E^#(z)) / 2`, so `E = A - i B`. -/
noncomputable def hbB (E : ℂ → ℂ) (z : ℂ) : ℂ :=
  Complex.I * (E z - conjReflect E z) / 2

/-- Strict Hermite–Biehler class: `‖E^#(z)‖ < ‖E(z)‖` for all `z` in the open upper half-plane. -/
def IsHermiteBiehler (E : ℂ → ℂ) : Prop :=
  ∀ z : ℂ, 0 < z.im → ‖conjReflect E z‖ < ‖E z‖

/-- General de Branges reproducing kernel `K_E(z, w) = (B(z) star(A(w)) - A(z) star(B(w))) / (π (z - star w))`. -/
noncomputable def deBrangesKernel (E : ℂ → ℂ) (z w : ℂ) : ℂ :=
  HermiteBiehlerPositivity.reproKernel (hbA E) (hbB E) z w

/-- Diagonal de Branges kernel `(‖E(z)‖² - ‖E^#(z)‖²) / (4 π Im z)`. -/
noncomputable def deBrangesDiagKernel (E : ℂ → ℂ) (z : ℂ) : ℝ :=
  (‖E z‖ ^ 2 - ‖conjReflect E z‖ ^ 2) / (4 * Real.pi * z.im)

@[simp]
theorem conjReflect_involutive (E : ℂ → ℂ) (z : ℂ) :
    conjReflect (conjReflect E) z = E z := by
  unfold conjReflect
  rw [star_star, star_star]

@[simp]
theorem conjReflect_real_eq (E : ℂ → ℂ) (x : ℝ) :
    conjReflect E (x : ℂ) = star (E (x : ℂ)) := by
  unfold conjReflect
  rw [Complex.star_def, Complex.conj_ofReal]

@[simp]
theorem hbA_sub_I_mul_hbB (E : ℂ → ℂ) (z : ℂ) :
    hbA E z - Complex.I * hbB E z = E z := by
  unfold hbA hbB
  calc
    (E z + conjReflect E z) / 2 - Complex.I * (Complex.I * (E z - conjReflect E z) / 2)
        = (E z + conjReflect E z) / 2 - (Complex.I * Complex.I) * (E z - conjReflect E z) / 2 := by
          ring
    _ = (E z + conjReflect E z) / 2 - (-1 : ℂ) * (E z - conjReflect E z) / 2 := by
          rw [Complex.I_mul_I]
    _ = E z := by ring

@[simp]
theorem hbA_add_I_mul_hbB (E : ℂ → ℂ) (z : ℂ) :
    hbA E z + Complex.I * hbB E z = conjReflect E z := by
  unfold hbA hbB
  calc
    (E z + conjReflect E z) / 2 + Complex.I * (Complex.I * (E z - conjReflect E z) / 2)
        = (E z + conjReflect E z) / 2 + (Complex.I * Complex.I) * (E z - conjReflect E z) / 2 := by
          ring
    _ = (E z + conjReflect E z) / 2 + (-1 : ℂ) * (E z - conjReflect E z) / 2 := by
          rw [Complex.I_mul_I]
    _ = conjReflect E z := by ring

@[simp]
theorem conjReflect_hbA (E : ℂ → ℂ) (z : ℂ) :
    conjReflect (hbA E) z = hbA E z := by
  unfold conjReflect hbA
  simp only [conjReflect, star_div₀, star_add, star_star]
  have h2 : star (2 : ℂ) = 2 := by simp
  rw [h2]
  ring

@[simp]
theorem conjReflect_hbB (E : ℂ → ℂ) (z : ℂ) :
    conjReflect (hbB E) z = hbB E z := by
  unfold conjReflect hbB
  simp only [conjReflect, star_div₀, star_mul, star_sub, star_star]
  have hI : star Complex.I = -Complex.I := by rw [Complex.star_def, Complex.conj_I]
  have h2 : star (2 : ℂ) = 2 := by simp
  rw [hI, h2]
  ring

theorem hbA_real_at_ofReal (E : ℂ → ℂ) (x : ℝ) :
    star (hbA E (x : ℂ)) = hbA E (x : ℂ) := by
  have h := conjReflect_hbA E (x : ℂ)
  rwa [conjReflect_real_eq] at h

theorem hbB_real_at_ofReal (E : ℂ → ℂ) (x : ℝ) :
    star (hbB E (x : ℂ)) = hbB E (x : ℂ) := by
  have h := conjReflect_hbB E (x : ℂ)
  rwa [conjReflect_real_eq] at h

/-- Strict Hermite–Biehler functions are zero-free on the open upper half-plane `0 < z.im`. -/
theorem IsHermiteBiehler.ne_zero_of_im_pos {E : ℂ → ℂ} (hE : IsHermiteBiehler E)
    {z : ℂ} (hz : 0 < z.im) : E z ≠ 0 := by
  intro hEz
  have hlt := hE z hz
  rw [hEz, norm_zero] at hlt
  exact not_lt.mpr (norm_nonneg _) hlt

/-- Exact Hermite–Biehler norm-squared difference identity:
`‖E z‖² - ‖conjReflect E z‖² = 4 * (hbB E z * star (hbA E z)).im`. -/
theorem norm_sq_sub_conjReflect_sq_eq (E : ℂ → ℂ) (z : ℂ) :
    ‖E z‖ ^ 2 - ‖conjReflect E z‖ ^ 2 = 4 * (hbB E z * star (hbA E z)).im := by
  have h1 : E z = hbA E z - Complex.I * hbB E z := (hbA_sub_I_mul_hbB E z).symm
  have h2 : conjReflect E z = hbA E z + Complex.I * hbB E z := (hbA_add_I_mul_hbB E z).symm
  rw [h1, h2, ← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq]
  simp only [Complex.normSq_apply, Complex.sub_re, Complex.sub_im, Complex.add_re, Complex.add_im,
    Complex.mul_re, Complex.mul_im, Complex.I_re, Complex.I_im, Complex.star_def,
    Complex.conj_re, Complex.conj_im]
  ring

theorem IsHermiteBiehler.im_hbB_mul_conj_hbA_pos {E : ℂ → ℂ} (hE : IsHermiteBiehler E)
    {z : ℂ} (hz : 0 < z.im) :
    0 < (hbB E z * star (hbA E z)).im := by
  have hlt := hE z hz
  have hsq : ‖conjReflect E z‖ ^ 2 < ‖E z‖ ^ 2 := by
    nlinarith [norm_nonneg (conjReflect E z), norm_nonneg (E z)]
  have hdiff : 0 < ‖E z‖ ^ 2 - ‖conjReflect E z‖ ^ 2 := sub_pos.mpr hsq
  rw [norm_sq_sub_conjReflect_sq_eq] at hdiff
  linarith

theorem deBrangesKernel_hermitian (E : ℂ → ℂ) (z w : ℂ) :
    star (deBrangesKernel E w z) = deBrangesKernel E z w :=
  HermiteBiehlerPositivity.reproKernel_hermitian (hbA E) (hbB E) z w

/-- Exact equivalence between the `(A, B)` form and the `(E, E^#)` form of the de Branges kernel. -/
theorem deBrangesKernel_eq_E_form (E : ℂ → ℂ) (z w : ℂ) :
    deBrangesKernel E z w =
      (E z * star (E w) - conjReflect E z * star (conjReflect E w)) /
        (2 * (Real.pi : ℂ) * Complex.I * (star w - z)) := by
  unfold deBrangesKernel HermiteBiehlerPositivity.reproKernel
  by_cases hzw : z - star w = 0
  · have hwz : star w - z = 0 := by
      calc
        star w - z = -(z - star w) := by ring
        _ = 0 := by rw [hzw, neg_zero]
    rw [hzw, hwz, mul_zero, div_zero, mul_zero, div_zero]
  · have hwz : star w - z ≠ 0 := by
      intro h
      apply hzw
      calc
        z - star w = -(star w - z) := by ring
        _ = 0 := by rw [h, neg_zero]
    have hpi : (Real.pi : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr Real.pi_ne_zero
    have hnum :
        hbB E z * star (hbA E w) - hbA E z * star (hbB E w) =
          (Complex.I / 2) * (E z * star (E w) - conjReflect E z * star (conjReflect E w)) := by
      unfold hbA hbB
      simp only [star_div₀, star_mul, star_sub, star_add]
      have hI : star Complex.I = -Complex.I := by rw [Complex.star_def, Complex.conj_I]
      have h2 : star (2 : ℂ) = 2 := by simp
      rw [hI, h2]
      ring
    rw [hnum]
    field_simp [hpi, Complex.I_ne_zero, hzw, hwz]
    rw [Complex.I_sq]
    ring

theorem deBrangesDiagKernel_eq_im (E : ℂ → ℂ) {z : ℂ} (hz : z.im ≠ 0) :
    deBrangesDiagKernel E z = (hbB E z * star (hbA E z)).im / (Real.pi * z.im) := by
  unfold deBrangesDiagKernel
  rw [norm_sq_sub_conjReflect_sq_eq]
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp [hpi, hz]

theorem deBrangesKernel_diag_eq (E : ℂ → ℂ) {z : ℂ} (hz : z.im ≠ 0) :
    deBrangesKernel E z z = (deBrangesDiagKernel E z : ℂ) := by
  rw [deBrangesKernel_eq_E_form]
  have hsub : star z - z = ((-2 * z.im : ℝ) : ℂ) * Complex.I := by
    apply Complex.ext
    · simp
    · simp; ring
  have hnum :
      E z * star (E z) - conjReflect E z * star (conjReflect E z) =
        ((‖E z‖ ^ 2 - ‖conjReflect E z‖ ^ 2 : ℝ) : ℂ) := by
    have hE1 : E z * star (E z) = ((‖E z‖ ^ 2 : ℝ) : ℂ) := by
      rw [Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq]
    have hE2 : conjReflect E z * star (conjReflect E z) = ((‖conjReflect E z‖ ^ 2 : ℝ) : ℂ) := by
      rw [Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq]
    rw [hE1, hE2]
    push_cast
    rfl
  have hpi : (Real.pi : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr Real.pi_ne_zero
  have hzim : (z.im : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hz
  rw [hnum, hsub]
  unfold deBrangesDiagKernel
  push_cast
  field_simp [hpi, hzim, Complex.I_ne_zero]
  rw [Complex.I_sq]
  ring

/-- Strict diagonal kernel positivity on `0 < z.im` for any Hermite–Biehler function. -/
theorem IsHermiteBiehler.diagKernel_pos {E : ℂ → ℂ} (hE : IsHermiteBiehler E)
    {z : ℂ} (hz : 0 < z.im) :
    0 < deBrangesDiagKernel E z := by
  rw [deBrangesDiagKernel_eq_im E hz.ne']
  exact div_pos (hE.im_hbB_mul_conj_hbA_pos hz) (mul_pos Real.pi_pos hz)

theorem IsHermiteBiehler.deBrangesKernel_diag_re_pos {E : ℂ → ℂ} (hE : IsHermiteBiehler E)
    {z : ℂ} (hz : 0 < z.im) :
    0 < (deBrangesKernel E z z).re := by
  rw [deBrangesKernel_diag_eq E hz.ne', Complex.ofReal_re]
  exact hE.diagKernel_pos hz

/-- Complex derivative of `conjReflect E` at `star z₀` from `HasDerivAt E E' z₀`. -/
theorem hasDerivAt_conjReflect {E : ℂ → ℂ} {E' z₀ : ℂ} (hE : HasDerivAt E E' z₀) :
    HasDerivAt (conjReflect E) (star E') (star z₀) := by
  unfold conjReflect
  convert hE.conj_conj
  · simp
  · simp
  · simp

/-- Real-axis Wronskian derivative limit for general reproducing kernels `reproKernel A B`. -/
theorem tendsto_reproKernel_real_axis (A B : ℂ → ℂ) {A' B' : ℂ} (x : ℝ)
    (hA : HasDerivAt A A' (x : ℂ)) (hB : HasDerivAt B B' (x : ℂ))
    (hA_real : star (A (x : ℂ)) = A (x : ℂ))
    (hB_real : star (B (x : ℂ)) = B (x : ℂ)) :
    Tendsto (fun w : ℂ => HermiteBiehlerPositivity.reproKernel A B w (x : ℂ))
      (nhdsWithin (x : ℂ) {(x : ℂ)}ᶜ)
      (𝓝 ((B' * A (x : ℂ) - A' * B (x : ℂ)) / (Real.pi : ℂ))) := by
  have hA_slope : Tendsto (slope A (x : ℂ)) (nhdsWithin (x : ℂ) {(x : ℂ)}ᶜ) (𝓝 A') :=
    hA.tendsto_slope
  have hB_slope : Tendsto (slope B (x : ℂ)) (nhdsWithin (x : ℂ) {(x : ℂ)}ᶜ) (𝓝 B') :=
    hB.tendsto_slope
  have hlim :
      Tendsto (fun w : ℂ => (slope B (x : ℂ) w * A (x : ℂ) - slope A (x : ℂ) w * B (x : ℂ)) /
          (Real.pi : ℂ))
        (nhdsWithin (x : ℂ) {(x : ℂ)}ᶜ)
        (𝓝 ((B' * A (x : ℂ) - A' * B (x : ℂ)) / (Real.pi : ℂ))) :=
    ((hB_slope.mul_const (A (x : ℂ))).sub (hA_slope.mul_const (B (x : ℂ)))).div_const
      (Real.pi : ℂ)
  refine hlim.congr' ?_
  refine Filter.eventually_of_mem self_mem_nhdsWithin fun w (hw : w ∈ ({(x : ℂ)}ᶜ : Set ℂ)) => ?_
  have hwne : w - (x : ℂ) ≠ 0 := sub_ne_zero.mpr (Set.mem_compl_singleton_iff.mp hw)
  have hpi : (Real.pi : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr Real.pi_ne_zero
  unfold HermiteBiehlerPositivity.reproKernel
  rw [hA_real, hB_real, Complex.star_def, Complex.conj_ofReal]
  simp only [slope_def_field]
  field_simp [hwne, hpi]
  ring

/-- Real-axis Wronskian derivative limit of `deBrangesKernel E w x` as `w → x` (`w ≠ x`). -/
theorem tendsto_deBrangesKernel_real_axis {E : ℂ → ℂ} {E' : ℂ} (x : ℝ)
    (hE : HasDerivAt E E' (x : ℂ)) :
    Tendsto (fun w : ℂ => deBrangesKernel E w (x : ℂ))
      (nhdsWithin (x : ℂ) {(x : ℂ)}ᶜ)
      (𝓝 (((star E' * E (x : ℂ)).im / Real.pi : ℝ) : ℂ)) := by
  have hE_refl : HasDerivAt (conjReflect E) (star E') (x : ℂ) := by
    have h := hasDerivAt_conjReflect hE
    rwa [Complex.star_def, Complex.conj_ofReal] at h
  have hA : HasDerivAt (hbA E) ((E' + star E') / 2) (x : ℂ) := by
    unfold hbA
    exact (hE.fun_add hE_refl).div_const (2 : ℂ)
  have hB : HasDerivAt (hbB E) (Complex.I * (E' - star E') / 2) (x : ℂ) := by
    unfold hbB
    exact ((hE.fun_sub hE_refl).const_mul Complex.I).div_const (2 : ℂ)
  have hlim :=
    tendsto_reproKernel_real_axis (hbA E) (hbB E) x hA hB
      (hbA_real_at_ofReal E x) (hbB_real_at_ofReal E x)
  have hval :
      (Complex.I * (E' - star E') / 2 * hbA E (x : ℂ) -
          (E' + star E') / 2 * hbB E (x : ℂ)) / (Real.pi : ℂ) =
        (((star E' * E (x : ℂ)).im / Real.pi : ℝ) : ℂ) := by
    unfold hbA hbB
    rw [conjReflect_real_eq]
    apply Complex.ext
    · rw [Complex.div_ofReal_re, Complex.ofReal_re]
      simp only [Complex.sub_re, Complex.sub_im, Complex.add_re, Complex.add_im, Complex.mul_re,
        Complex.mul_im, Complex.I_re, Complex.I_im, Complex.star_def, Complex.conj_re,
        Complex.conj_im, Complex.div_ofNat_re, Complex.div_ofNat_im]
      ring
    · rw [Complex.div_ofReal_im, Complex.ofReal_im]
      simp only [Complex.sub_re, Complex.sub_im, Complex.add_re, Complex.add_im, Complex.mul_re,
        Complex.mul_im, Complex.I_re, Complex.I_im, Complex.star_def, Complex.conj_re,
        Complex.conj_im, Complex.div_ofNat_re, Complex.div_ofNat_im]
      ring
  rwa [hval] at hlim

/-- Hardy-space Cauchy–Szegő kernel Gram matrix PSD from `HermiteBiehlerPositivity.cauchy_kernel_gram_nonneg`. -/
theorem hardy_cauchy_kernel_gram_nonneg {n : ℕ} (w : Fin n → ℂ) (hw : ∀ j, 0 < (w j).im)
    (c : Fin n → ℂ) :
    0 ≤ (∑ j : Fin n, ∑ k : Fin n,
      star (c j) * c k / (2 * (Real.pi : ℂ) * Complex.I * (star (w k) - w j))).re := by
  have hbase :=
    HermiteBiehlerPositivity.cauchy_kernel_gram_nonneg w hw (fun j => star (c j))
  have hsum_eq :
      (∑ j : Fin n, ∑ k : Fin n,
        star (c j) * c k / (2 * (Real.pi : ℂ) * Complex.I * (star (w k) - w j))) =
        ((1 / (2 * Real.pi) : ℝ) : ℂ) *
          (∑ k : Fin n, ∑ j : Fin n,
            star (star (c k)) * star (c j) / (Complex.I * (star (w k) - w j))) := by
    rw [Finset.sum_comm, Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [star_star]
    have hmul :
        2 * (Real.pi : ℂ) * Complex.I * (star (w k) - w j) =
          (2 * (Real.pi : ℂ)) * (Complex.I * (star (w k) - w j)) := by ring
    rw [div_eq_mul_inv, hmul, mul_inv, div_eq_mul_inv]
    push_cast
    ring
  rw [hsum_eq]
  have hre :
      (((1 / (2 * Real.pi) : ℝ) : ℂ) *
          (∑ k : Fin n, ∑ j : Fin n,
            star (star (c k)) * star (c j) / (Complex.I * (star (w k) - w j)))).re =
        (1 / (2 * Real.pi)) *
          (∑ k : Fin n, ∑ j : Fin n,
            star (star (c k)) * star (c j) / (Complex.I * (star (w k) - w j))).re := by
    simp [Complex.mul_re]
  rw [hre]
  exact mul_nonneg (by positivity) hbase

/-- Weighted Hardy Cauchy–Szegő kernel Gram matrix PSD for any function `E : ℂ → ℂ`. -/
theorem hardy_weighted_cauchy_gram_nonneg (E : ℂ → ℂ) {n : ℕ} (w : Fin n → ℂ)
    (hw : ∀ j, 0 < (w j).im) (c : Fin n → ℂ) :
    0 ≤ (∑ j : Fin n, ∑ k : Fin n,
      star (c j) * c k *
        (E (w j) * star (E (w k)) / (2 * (Real.pi : ℂ) * Complex.I * (star (w k) - w j)))).re := by
  have h := hardy_cauchy_kernel_gram_nonneg w hw (fun j => c j * star (E (w j)))
  refine h.trans_eq (congrArg Complex.re ?_)
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => ?_
  simp only [star_mul, star_star]
  ring

section RKHSBounds

open scoped InnerProductSpace

/--
**Hardy-Space Contraction de Branges Gram-Matrix Positivity:**
If `kC : ℂ → H` realizes the Hardy Cauchy–Szegő kernel
`⟪kC z, kC w⟫_ℂ = 1 / (2 π i (star w - z))` and `S : H →ₗ[ℂ] H` is a contraction (`‖S x‖ ≤ ‖x‖`,
representing `M_{E^#/E}^*` on `H²(ℂ₊)`) satisfying `S (star (E z) • kC z) = star (E^# z) • kC z`,
then the de Branges reproducing kernel Gram matrix is positive semi-definite.
-/
theorem deBranges_hardy_contraction_gram_nonneg
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (E : ℂ → ℂ) (kC : ℂ → H) (S : H →ₗ[ℂ] H)
    (hkC : ∀ z w : ℂ, 0 < z.im → 0 < w.im →
      ⟪kC z, kC w⟫_ℂ = 1 / (2 * (Real.pi : ℂ) * Complex.I * (star w - z)))
    (hS_contr : ∀ x : H, ‖S x‖ ≤ ‖x‖)
    (hS_eig : ∀ z : ℂ, 0 < z.im →
      S (star (E z) • kC z) = star (conjReflect E z) • kC z)
    {n : ℕ} (w : Fin n → ℂ) (hw : ∀ j, 0 < (w j).im) (c : Fin n → ℂ) :
    0 ≤ (∑ j : Fin n, ∑ k : Fin n,
      star (c j) * c k * deBrangesKernel E (w j) (w k)).re := by
  let u : Fin n → H := fun j => star (E (w j)) • kC (w j)
  let x : H := ∑ j : Fin n, c j • u j
  have hSu : ∀ j : Fin n, S (u j) = star (conjReflect E (w j)) • kC (w j) :=
    fun j => hS_eig (w j) (hw j)
  have hterm : ∀ j k : Fin n,
      star (c j) * c k * deBrangesKernel E (w j) (w k) =
        ⟪c j • u j, c k • u k⟫_ℂ - ⟪c j • S (u j), c k • S (u k)⟫_ℂ := by
    intro j k
    have h1 : ⟪u j, u k⟫_ℂ =
        E (w j) * star (E (w k)) / (2 * (Real.pi : ℂ) * Complex.I * (star (w k) - w j)) := by
      dsimp [u]
      rw [inner_smul_left, inner_smul_right, hkC (w j) (w k) (hw j) (hw k)]
      simp only [starRingEnd_apply, star_star]
      ring
    have h2 : ⟪S (u j), S (u k)⟫_ℂ =
        conjReflect E (w j) * star (conjReflect E (w k)) /
          (2 * (Real.pi : ℂ) * Complex.I * (star (w k) - w j)) := by
      rw [hSu j, hSu k, inner_smul_left, inner_smul_right, hkC (w j) (w k) (hw j) (hw k)]
      simp only [starRingEnd_apply, star_star]
      ring
    rw [inner_smul_left (u j) (c k • u k) (c j), inner_smul_right (u j) (u k) (c k),
      inner_smul_left (S (u j)) (c k • S (u k)) (c j), inner_smul_right (S (u j)) (S (u k)) (c k),
      h1, h2, deBrangesKernel_eq_E_form]
    simp only [starRingEnd_apply]
    ring
  have hsum :
      (∑ j : Fin n, ∑ k : Fin n, star (c j) * c k * deBrangesKernel E (w j) (w k)) =
        ⟪x, x⟫_ℂ - ⟪S x, S x⟫_ℂ := by
    have hSx : S x = ∑ j : Fin n, c j • S (u j) := by
      dsimp [x]
      simp only [map_sum, map_smul]
    rw [hSx]
    dsimp [x]
    simp_rw [sum_inner, inner_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => hterm j k
  rw [hsum, Complex.sub_re]
  have hx1 : (⟪x, x⟫_ℂ).re = ‖x‖ ^ 2 := by
    simpa using inner_self_eq_norm_sq (𝕜 := ℂ) x
  have hx2 : (⟪S x, S x⟫_ℂ).re = ‖S x‖ ^ 2 := by
    simpa using inner_self_eq_norm_sq (𝕜 := ℂ) (S x)
  rw [hx1, hx2]
  have hsq : ‖S x‖ ^ 2 ≤ ‖x‖ ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) (hS_contr x) 2
  linarith

/-- Reproducing-kernel Gram matrix PSD in any inner product space realizing `deBrangesKernel E`. -/
theorem reproducing_kernel_gram_nonneg
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (E : ℂ → ℂ) (k : ℂ → H)
    (hk : ∀ z w : ℂ, 0 < z.im → 0 < w.im → ⟪k z, k w⟫_ℂ = deBrangesKernel E z w)
    {n : ℕ} (w : Fin n → ℂ) (hw : ∀ j, 0 < (w j).im) (c : Fin n → ℂ) :
    0 ≤ (∑ j : Fin n, ∑ k' : Fin n,
      star (c j) * c k' * deBrangesKernel E (w j) (w k')).re := by
  let x : H := ∑ j : Fin n, c j • k (w j)
  have hsum :
      (∑ j : Fin n, ∑ k' : Fin n, star (c j) * c k' * deBrangesKernel E (w j) (w k')) = ⟪x, x⟫_ℂ := by
    dsimp [x]
    simp_rw [sum_inner, inner_sum]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k' _ => ?_
    rw [inner_smul_left, inner_smul_right, hk (w j) (w k') (hw j) (hw k')]
    simp only [starRingEnd_apply]
    ring
  rw [hsum]
  have hx : (⟪x, x⟫_ℂ).re = ‖x‖ ^ 2 := by
    simpa using inner_self_eq_norm_sq (𝕜 := ℂ) x
  rw [hx]
  exact sq_nonneg _

section MatrixPosSemidefGram

open scoped ComplexOrder

/-- `Matrix.PosSemidef` formulation of the reproducing-kernel Gram matrix on `Fin n`. -/
theorem reproducing_kernel_matrix_posSemidef
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (E : ℂ → ℂ) (k : ℂ → H)
    (hk : ∀ z w : ℂ, 0 < z.im → 0 < w.im → ⟪k z, k w⟫_ℂ = deBrangesKernel E z w)
    {n : ℕ} (w : Fin n → ℂ) (hw : ∀ j, 0 < (w j).im) :
    Matrix.PosSemidef (fun j k' : Fin n => deBrangesKernel E (w j) (w k')) := by
  let G : Matrix (Fin n) (Fin n) ℂ := fun j k' => deBrangesKernel E (w j) (w k')
  have hHerm : G.IsHermitian := by
    ext j k'
    exact deBrangesKernel_hermitian E (w j) (w k')
  refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg hHerm fun c => ?_
  let x : H := ∑ j : Fin n, c j • k (w j)
  have hdot : star c ⬝ᵥ Matrix.mulVec G c = ⟪x, x⟫_ℂ := by
    dsimp [x, G, dotProduct, Matrix.mulVec]
    simp_rw [sum_inner, inner_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k' _ => ?_
    rw [inner_smul_left, inner_smul_right, hk (w j) (w k') (hw j) (hw k')]
    simp only [starRingEnd_apply]
    ring
  rw [hdot, inner_self_eq_norm_sq_to_K, sq]
  exact mul_nonneg (Complex.zero_le_real.mpr (norm_nonneg x))
    (Complex.zero_le_real.mpr (norm_nonneg x))

end MatrixPosSemidefGram

/--
**Cauchy–Schwarz Point-Evaluation Bound in a Reproducing Kernel Hilbert Space:**
If `k z` represents evaluation `f(z) = ⟪k z, f⟫_ℂ` with `⟪k z, k z⟫_ℂ = deBrangesKernel E z z`,
then `‖⟪k z, f⟫_ℂ‖ ≤ ‖f‖ * √(deBrangesDiagKernel E z)` and
`‖⟪k z, f⟫_ℂ‖² ≤ ‖f‖² * deBrangesDiagKernel E z` on `0 < z.im`.
-/
theorem reproducing_kernel_point_eval_bound
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (E : ℂ → ℂ) (k : ℂ → H)
    (hk_diag : ∀ z : ℂ, 0 < z.im → ⟪k z, k z⟫_ℂ = deBrangesKernel E z z)
    (f : H) {z : ℂ} (hz : 0 < z.im) :
    ‖⟪k z, f⟫_ℂ‖ ≤ ‖f‖ * Real.sqrt (deBrangesDiagKernel E z) ∧
      ‖⟪k z, f⟫_ℂ‖ ^ 2 ≤ ‖f‖ ^ 2 * deBrangesDiagKernel E z := by
  have hnorm_sq : ‖k z‖ ^ 2 = deBrangesDiagKernel E z := by
    have h1 : ‖k z‖ ^ 2 = (⟪k z, k z⟫_ℂ).re := by
      simpa using (inner_self_eq_norm_sq (𝕜 := ℂ) (k z)).symm
    rw [h1, hk_diag z hz, deBrangesKernel_diag_eq E hz.ne', Complex.ofReal_re]
  have hdiag_nonneg : 0 ≤ deBrangesDiagKernel E z := by
    rw [← hnorm_sq]
    exact sq_nonneg _
  have hnorm_eq : ‖k z‖ = Real.sqrt (deBrangesDiagKernel E z) := by
    rw [← hnorm_sq, Real.sqrt_sq (norm_nonneg _)]
  have hcs : ‖⟪k z, f⟫_ℂ‖ ≤ ‖f‖ * Real.sqrt (deBrangesDiagKernel E z) := by
    calc
      ‖⟪k z, f⟫_ℂ‖ ≤ ‖k z‖ * ‖f‖ := norm_inner_le_norm (k z) f
      _ = ‖f‖ * Real.sqrt (deBrangesDiagKernel E z) := by rw [hnorm_eq, mul_comm]
  have hcs_sq : ‖⟪k z, f⟫_ℂ‖ ^ 2 ≤ ‖f‖ ^ 2 * deBrangesDiagKernel E z := by
    have hpow := pow_le_pow_left₀ (norm_nonneg _) hcs 2
    rw [mul_pow, Real.sq_sqrt hdiag_nonneg] at hpow
    exact hpow
  exact ⟨hcs, hcs_sq⟩

end RKHSBounds

end GeneralHermiteBiehler

/-! ### Part 2: Continuous 2×2 Canonical Differential Systems on `[0, L]` -/

section CanonicalDifferentialSystems

/--
Canonical `2 × 2` Dirac / de Branges differential system on `[0, L]` with Hamiltonian
`H : ℝ → Matrix (Fin 2) (Fin 2) ℝ`:
- `A'(t, z) = -z * (H_{10}(t) A(t, z) + H_{11}(t) B(t, z))`
- `B'(t, z) =  z * (H_{00}(t) A(t, z) + H_{01}(t) B(t, z))`
Equivalently `J Y'(t, z) = -z H(t) Y(t, z)` for `J = [[0, -1], [1, 0]]`.
-/
def IsCanonicalODESol (H : ℝ → Matrix (Fin 2) (Fin 2) ℝ) (A B : ℝ → ℂ → ℂ) (L : ℝ) : Prop :=
  ∀ z : ℂ, ∀ t ∈ Set.uIcc 0 L,
    HasDerivAt (fun s => A s z) (-z * ((H t 1 0 : ℂ) * A t z + (H t 1 1 : ℂ) * B t z)) t ∧
    HasDerivAt (fun s => B s z) (z * ((H t 0 0 : ℂ) * A t z + (H t 0 1 : ℂ) * B t z)) t

/-- Symplectic Wronskian `W(t; z, w) = B(t, z) star(A(t, w)) - A(t, z) star(B(t, w))`. -/
noncomputable def symplecticWronskian (A B : ℝ → ℂ → ℂ) (z w : ℂ) (t : ℝ) : ℂ :=
  B t z * star (A t w) - A t z * star (B t w)

/-- Sesquilinear Hamiltonian form `⟨H u₂, u₁⟩` for a real-symmetric `2 × 2` matrix `M`. -/
noncomputable def hamSesqui (M : Matrix (Fin 2) (Fin 2) ℝ) (a₁ b₁ a₂ b₂ : ℂ) : ℂ :=
  (M 0 0 : ℂ) * (a₁ * star a₂) + (M 0 1 : ℂ) * (b₁ * star a₂ + a₁ * star b₂) +
    (M 1 1 : ℂ) * (b₁ * star b₂)

/-- Real Hamiltonian quadratic energy density `Re ⟨H u, u⟩`. -/
noncomputable def hamQuad (M : Matrix (Fin 2) (Fin 2) ℝ) (a b : ℂ) : ℝ :=
  (hamSesqui M a b a b).re

lemma hamSesqui_self_eq_ofReal (M : Matrix (Fin 2) (Fin 2) ℝ) (a b : ℂ) :
    hamSesqui M a b a b = (hamQuad M a b : ℂ) := by
  unfold hamQuad hamSesqui
  apply Complex.ext
  · simp
  · simp only [Complex.ofReal_im, Complex.add_im, Complex.mul_im, Complex.ofReal_re, zero_mul,
      add_zero, Complex.star_def, Complex.conj_re, Complex.conj_im]
    ring

private lemma hamQuad_eq_re_im_dotProduct {M : Matrix (Fin 2) (Fin 2) ℝ} (hM : M.IsHermitian)
    (a b : ℂ) :
    let v_re : Fin 2 → ℝ := ![a.re, b.re]
    let v_im : Fin 2 → ℝ := ![a.im, b.im]
    hamQuad M a b = (star v_re ⬝ᵥ Matrix.mulVec M v_re) + (star v_im ⬝ᵥ Matrix.mulVec M v_im) := by
  intro v_re v_im
  have h10 : M 1 0 = M 0 1 := by
    have h := congrFun (congrFun hM.eq 1) 0
    simpa [Matrix.conjTranspose_apply] using h.symm
  unfold hamQuad hamSesqui
  dsimp only [v_re, v_im]
  simp only [dotProduct, Matrix.mulVec, Fin.sum_univ_two, star_trivial, Matrix.cons_val_zero,
    Matrix.cons_val_one, Complex.add_re, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im,
    zero_mul, sub_zero, Complex.star_def, Complex.conj_re, Complex.conj_im]
  rw [h10]
  ring

theorem hamQuad_nonneg_of_posSemidef {M : Matrix (Fin 2) (Fin 2) ℝ} (hM : M.PosSemidef)
    (a b : ℂ) :
    0 ≤ hamQuad M a b := by
  rw [hamQuad_eq_re_im_dotProduct hM.isHermitian]
  exact add_nonneg (hM.dotProduct_mulVec_nonneg _) (hM.dotProduct_mulVec_nonneg _)

theorem hamQuad_pos_of_posDef {M : Matrix (Fin 2) (Fin 2) ℝ} (hM : M.PosDef)
    {a b : ℂ} (hab : a ≠ 0 ∨ b ≠ 0) :
    0 < hamQuad M a b := by
  let v_re : Fin 2 → ℝ := ![a.re, b.re]
  let v_im : Fin 2 → ℝ := ![a.im, b.im]
  rw [hamQuad_eq_re_im_dotProduct hM.isHermitian]
  have hv : v_re ≠ 0 ∨ v_im ≠ 0 := by
    by_contra hboth
    rw [not_or, not_ne_iff, not_ne_iff] at hboth
    have har : a.re = 0 := by simpa [v_re] using congrFun hboth.1 0
    have hbr : b.re = 0 := by simpa [v_re] using congrFun hboth.1 1
    have hai : a.im = 0 := by simpa [v_im] using congrFun hboth.2 0
    have hbi : b.im = 0 := by simpa [v_im] using congrFun hboth.2 1
    rcases hab with ha | hb
    · exact ha (Complex.ext har hai)
    · exact hb (Complex.ext hbr hbi)
  rcases hv with hre | him
  · exact add_pos_of_pos_of_nonneg (hM.dotProduct_mulVec_pos hre)
      (hM.posSemidef.dotProduct_mulVec_nonneg _)
  · exact add_pos_of_nonneg_of_pos (hM.posSemidef.dotProduct_mulVec_nonneg _)
      (hM.dotProduct_mulVec_pos him)

/-- Pointwise symplectic Wronskian derivative `HasDerivAt` for canonical system solutions. -/
theorem hasDerivAt_symplecticWronskian
    (H : ℝ → Matrix (Fin 2) (Fin 2) ℝ) (A B : ℝ → ℂ → ℂ) (z w : ℂ) (t : ℝ)
    (hSymm : (H t).IsHermitian)
    (hAz : HasDerivAt (fun s => A s z) (-z * ((H t 1 0 : ℂ) * A t z + (H t 1 1 : ℂ) * B t z)) t)
    (hBz : HasDerivAt (fun s => B s z) (z * ((H t 0 0 : ℂ) * A t z + (H t 0 1 : ℂ) * B t z)) t)
    (hAw : HasDerivAt (fun s => A s w) (-w * ((H t 1 0 : ℂ) * A t w + (H t 1 1 : ℂ) * B t w)) t)
    (hBw : HasDerivAt (fun s => B s w) (w * ((H t 0 0 : ℂ) * A t w + (H t 0 1 : ℂ) * B t w)) t) :
    HasDerivAt (symplecticWronskian A B z w)
      ((z - star w) * hamSesqui (H t) (A t z) (B t z) (A t w) (B t w)) t := by
  have hAw_star :
      HasDerivAt (fun s => star (A s w))
        (star (-w * ((H t 1 0 : ℂ) * A t w + (H t 1 1 : ℂ) * B t w))) t :=
    hAw.star
  have hBw_star :
      HasDerivAt (fun s => star (B s w))
        (star (w * ((H t 0 0 : ℂ) * A t w + (H t 0 1 : ℂ) * B t w))) t :=
    hBw.star
  have hW :
      HasDerivAt (symplecticWronskian A B z w)
        ((z * ((H t 0 0 : ℂ) * A t z + (H t 0 1 : ℂ) * B t z)) * star (A t w) +
            B t z * star (-w * ((H t 1 0 : ℂ) * A t w + (H t 1 1 : ℂ) * B t w)) -
          ((-z * ((H t 1 0 : ℂ) * A t z + (H t 1 1 : ℂ) * B t z)) * star (B t w) +
            A t z * star (w * ((H t 0 0 : ℂ) * A t w + (H t 0 1 : ℂ) * B t w)))) t :=
    (hBz.mul hAw_star).sub (hAz.mul hBw_star)
  refine hW.congr_deriv ?_
  have h10 : H t 1 0 = H t 0 1 := by
    have h := congrFun (congrFun hSymm.eq 1) 0
    simpa [Matrix.conjTranspose_apply] using h.symm
  have hstar_real : ∀ r : ℝ, star (r : ℂ) = (r : ℂ) := fun r => by
    rw [Complex.star_def, Complex.conj_ofReal]
  unfold hamSesqui
  rw [h10]
  simp only [star_neg, star_mul, star_add, hstar_real]
  ring

private lemma continuousOn_of_uIcc_hasDerivAt {f f' : ℝ → ℂ} {L : ℝ}
    (h : ∀ t ∈ Set.uIcc 0 L, HasDerivAt f (f' t) t) :
    ContinuousOn f (Set.uIcc 0 L) :=
  fun t ht => (h t ht).continuousAt.continuousWithinAt

/--
**Christoffel–Darboux Canonical Integral Formula on `[0, L]`:**
For any continuous real-symmetric Hamiltonian `H` on `[0, L]` and canonical ODE solution `(A, B)`,
`W(L; z, w) - W(0; z, w) = (z - star w) * ∫ t in 0..L, ⟨H(t) Y(t, w), Y(t, z)⟩ dt`.
-/
theorem christoffel_darboux_canonical_integral
    (H : ℝ → Matrix (Fin 2) (Fin 2) ℝ) (A B : ℝ → ℂ → ℂ) (L : ℝ)
    (hH_cont : ContinuousOn H (Set.uIcc 0 L))
    (hH_symm : ∀ t ∈ Set.uIcc 0 L, (H t).IsHermitian)
    (hODE : IsCanonicalODESol H A B L) (z w : ℂ) :
    symplecticWronskian A B z w L - symplecticWronskian A B z w 0 =
      (z - star w) *
        ∫ t in (0 : ℝ)..L, hamSesqui (H t) (A t z) (B t z) (A t w) (B t w) := by
  have hDeriv :
      ∀ t ∈ Set.uIcc 0 L,
        HasDerivAt (symplecticWronskian A B z w)
          ((z - star w) * hamSesqui (H t) (A t z) (B t z) (A t w) (B t w)) t :=
    fun t ht =>
      hasDerivAt_symplecticWronskian H A B z w t (hH_symm t ht)
        (hODE z t ht).1 (hODE z t ht).2 (hODE w t ht).1 (hODE w t ht).2
  have hAz_c : ContinuousOn (fun t => A t z) (Set.uIcc 0 L) :=
    continuousOn_of_uIcc_hasDerivAt fun t ht => (hODE z t ht).1
  have hBz_c : ContinuousOn (fun t => B t z) (Set.uIcc 0 L) :=
    continuousOn_of_uIcc_hasDerivAt fun t ht => (hODE z t ht).2
  have hAw_c : ContinuousOn (fun t => A t w) (Set.uIcc 0 L) :=
    continuousOn_of_uIcc_hasDerivAt fun t ht => (hODE w t ht).1
  have hBw_c : ContinuousOn (fun t => B t w) (Set.uIcc 0 L) :=
    continuousOn_of_uIcc_hasDerivAt fun t ht => (hODE w t ht).2
  have hH_entry : ∀ i j : Fin 2, ContinuousOn (fun t => (H t i j : ℂ)) (Set.uIcc 0 L) := by
    intro i j
    have hreal : ContinuousOn (fun t => H t i j) (Set.uIcc 0 L) :=
      (continuous_apply j).comp_continuousOn ((continuous_apply i).comp_continuousOn hH_cont)
    exact Complex.continuous_ofReal.comp_continuousOn hreal
  have hham_cont :
      ContinuousOn (fun t => hamSesqui (H t) (A t z) (B t z) (A t w) (B t w)) (Set.uIcc 0 L) := by
    unfold hamSesqui
    have hAw_star : ContinuousOn (fun t => star (A t w)) (Set.uIcc 0 L) :=
      continuous_star.comp_continuousOn hAw_c
    have hBw_star : ContinuousOn (fun t => star (B t w)) (Set.uIcc 0 L) :=
      continuous_star.comp_continuousOn hBw_c
    exact (((hH_entry 0 0).mul (hAz_c.mul hAw_star)).add
      ((hH_entry 0 1).mul ((hBz_c.mul hAw_star).add (hAz_c.mul hBw_star)))).add
      ((hH_entry 1 1).mul (hBz_c.mul hBw_star))
  have hint_ham :
      IntervalIntegrable (fun t => hamSesqui (H t) (A t z) (B t z) (A t w) (B t w))
        MeasureTheory.volume 0 L :=
    hham_cont.intervalIntegrable
  have hint_prod :
      IntervalIntegrable
        (fun t => (z - star w) * hamSesqui (H t) (A t z) (B t z) (A t w) (B t w))
        MeasureTheory.volume 0 L :=
    hint_ham.const_mul (z - star w)
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hDeriv hint_prod
  rw [intervalIntegral.integral_const_mul] at hftc
  exact hftc.symm

/-- Reproducing-kernel Christoffel–Darboux identity for `z ≠ star w`. -/
theorem christoffel_darboux_reproKernel_integral
    (H : ℝ → Matrix (Fin 2) (Fin 2) ℝ) (A B : ℝ → ℂ → ℂ) (L : ℝ)
    (hH_cont : ContinuousOn H (Set.uIcc 0 L))
    (hH_symm : ∀ t ∈ Set.uIcc 0 L, (H t).IsHermitian)
    (hODE : IsCanonicalODESol H A B L) {z w : ℂ} (hzw : z ≠ star w) :
    HermiteBiehlerPositivity.reproKernel (A L) (B L) z w -
        HermiteBiehlerPositivity.reproKernel (A 0) (B 0) z w =
      (1 / (Real.pi : ℂ)) *
        ∫ t in (0 : ℝ)..L, hamSesqui (H t) (A t z) (B t z) (A t w) (B t w) := by
  have hW := christoffel_darboux_canonical_integral H A B L hH_cont hH_symm hODE z w
  have hsub : z - star w ≠ 0 := sub_ne_zero.mpr hzw
  have hpi : (Real.pi : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr Real.pi_ne_zero
  unfold HermiteBiehlerPositivity.reproKernel
  change symplecticWronskian A B z w L / ((Real.pi : ℂ) * (z - star w)) -
      symplecticWronskian A B z w 0 / ((Real.pi : ℂ) * (z - star w)) =
    (1 / (Real.pi : ℂ)) *
      ∫ t in (0 : ℝ)..L, hamSesqui (H t) (A t z) (B t z) (A t w) (B t w)
  rw [← sub_div, hW]
  field_simp [hsub, hpi]

/--
Grönwall real-symmetry propagation: if `A(0, ·)` and `B(0, ·)` are real-symmetric
(`conjReflect (A 0) = A 0`, `conjReflect (B 0) = B 0`) and `(A, B)` solves the canonical ODE
with continuous real Hamiltonian `H` on `[0, L]` (`0 ≤ L`), then `A(t, ·)` and `B(t, ·)` remain
real-symmetric for every `t ∈ [0, L]`.
-/
theorem canonical_ode_preserves_real_symmetry
    (H : ℝ → Matrix (Fin 2) (Fin 2) ℝ) (A B : ℝ → ℂ → ℂ) {L : ℝ} (hL : 0 ≤ L)
    (hH_cont : ContinuousOn H (Set.Icc 0 L))
    (hODE : IsCanonicalODESol H A B L)
    (hA0 : ∀ z : ℂ, conjReflect (A 0) z = A 0 z)
    (hB0 : ∀ z : ℂ, conjReflect (B 0) z = B 0 z) :
    ∀ t ∈ Set.Icc 0 L, ∀ z : ℂ,
      conjReflect (A t) z = A t z ∧ conjReflect (B t) z = B t z := by
  have hH_bnd : ∀ i j : Fin 2, ∃ M : ℝ, ∀ t ∈ Set.Icc 0 L, ‖H t i j‖ ≤ M := by
    intro i j
    have hcont : ContinuousOn (fun t => H t i j) (Set.Icc 0 L) :=
      (continuous_apply j).comp_continuousOn ((continuous_apply i).comp_continuousOn hH_cont)
    exact isCompact_Icc.exists_bound_of_continuousOn hcont
  obtain ⟨M₀₀, hM₀₀⟩ := hH_bnd 0 0
  obtain ⟨M₀₁, hM₀₁⟩ := hH_bnd 0 1
  obtain ⟨M₁₀, hM₁₀⟩ := hH_bnd 1 0
  obtain ⟨M₁₁, hM₁₁⟩ := hH_bnd 1 1
  let M : ℝ := max (max (max |M₀₀| |M₀₁|) (max |M₁₀| |M₁₁|)) 0
  have hM_entry : ∀ t ∈ Set.Icc 0 L, ∀ i j : Fin 2, |H t i j| ≤ M := by
    intro t ht i j
    fin_cases i <;> fin_cases j
    · exact (hM₀₀ t ht).trans ((le_abs_self M₀₀).trans
        ((le_max_left _ _).trans ((le_max_left _ _).trans (le_max_left _ _))))
    · exact (hM₀₁ t ht).trans ((le_abs_self M₀₁).trans
        ((le_max_right _ _).trans ((le_max_left _ _).trans (le_max_left _ _))))
    · exact (hM₁₀ t ht).trans ((le_abs_self M₁₀).trans
        ((le_max_left _ _).trans ((le_max_right _ _).trans (le_max_left _ _))))
    · exact (hM₁₁ t ht).trans ((le_abs_self M₁₁).trans
        ((le_max_right _ _).trans ((le_max_right _ _).trans (le_max_left _ _))))
  intro t ht z
  let f : ℝ → ℂ × ℂ := fun s => (conjReflect (A s) z - A s z, conjReflect (B s) z - B s z)
  let f' : ℝ → ℂ × ℂ := fun s =>
    (-z * ((H s 1 0 : ℂ) * (f s).1 + (H s 1 1 : ℂ) * (f s).2),
      z * ((H s 0 0 : ℂ) * (f s).1 + (H s 0 1 : ℂ) * (f s).2))
  have hf_deriv : ∀ s ∈ Set.Icc 0 L, HasDerivAt f (f' s) s := by
    intro s hs
    have hs_u : s ∈ Set.uIcc 0 L := by rwa [Set.uIcc_of_le hL]
    have hAz := (hODE z s hs_u).1
    have hBz := (hODE z s hs_u).2
    have hAs := (hODE (star z) s hs_u).1
    have hBs := (hODE (star z) s hs_u).2
    have hstar_real : ∀ r : ℝ, star (r : ℂ) = (r : ℂ) := fun r => by
      rw [Complex.star_def, Complex.conj_ofReal]
    have hAs_star :
        HasDerivAt (fun u => conjReflect (A u) z)
          (-z * ((H s 1 0 : ℂ) * conjReflect (A s) z +
            (H s 1 1 : ℂ) * conjReflect (B s) z)) s := by
      change HasDerivAt (fun u => star (A u (star z))) _ s
      convert hAs.star using 1
      dsimp only [conjReflect]
      simp only [star_neg, star_mul, star_add, star_star, hstar_real]
      ring
    have hBs_star :
        HasDerivAt (fun u => conjReflect (B u) z)
          (z * ((H s 0 0 : ℂ) * conjReflect (A s) z +
            (H s 0 1 : ℂ) * conjReflect (B s) z)) s := by
      change HasDerivAt (fun u => star (B u (star z))) _ s
      convert hBs.star using 1
      dsimp only [conjReflect]
      simp only [star_mul, star_add, star_star, hstar_real]
      ring
    have hf1 : HasDerivAt (fun u => (f u).1) (f' s).1 s := by
      convert hAs_star.sub hAz using 1
      dsimp [f, f']
      ring
    have hf2 : HasDerivAt (fun u => (f u).2) (f' s).2 s := by
      convert hBs_star.sub hBz using 1
      dsimp [f, f']
      ring
    exact hf1.prodMk hf2
  have hf_cont : ContinuousOn f (Set.Icc 0 L) :=
    fun s hs => (hf_deriv s hs).continuousAt.continuousWithinAt
  have hf_right : ∀ s ∈ Set.Ico 0 L, HasDerivWithinAt f (f' s) (Set.Ici s) s :=
    fun s hs => (hf_deriv s (Set.Ico_subset_Icc_self hs)).hasDerivWithinAt
  have hf0 : f 0 = 0 := by
    ext <;> simp [f, hA0 z, hB0 z]
  have hbound : ∀ s ∈ Set.Ico 0 L, ‖f' s‖ ≤ (2 * ‖z‖ * M) * ‖f s‖ := by
    intro s hs
    have hs_icc := Set.Ico_subset_Icc_self hs
    have h10 := hM_entry s hs_icc 1 0
    have h11 := hM_entry s hs_icc 1 1
    have h00 := hM_entry s hs_icc 0 0
    have h01 := hM_entry s hs_icc 0 1
    have hf1_le : ‖(f s).1‖ ≤ ‖f s‖ := le_max_left _ _
    have hf2_le : ‖(f s).2‖ ≤ ‖f s‖ := le_max_right _ _
    have hM_nn : 0 ≤ M := le_max_right _ _
    have hc1 : ‖(f' s).1‖ ≤ (2 * ‖z‖ * M) * ‖f s‖ := by
      dsimp [f']
      rw [Complex.norm_mul, norm_neg]
      calc
        ‖z‖ * ‖(H s 1 0 : ℂ) * (f s).1 + (H s 1 1 : ℂ) * (f s).2‖
            ≤ ‖z‖ * (‖(H s 1 0 : ℂ) * (f s).1‖ + ‖(H s 1 1 : ℂ) * (f s).2‖) :=
          mul_le_mul_of_nonneg_left (norm_add_le _ _) (norm_nonneg _)
        _ = ‖z‖ * (|H s 1 0| * ‖(f s).1‖ + |H s 1 1| * ‖(f s).2‖) := by
          simp only [norm_mul, Complex.norm_real, Real.norm_eq_abs]
        _ ≤ ‖z‖ * (M * ‖f s‖ + M * ‖f s‖) := by
          refine mul_le_mul_of_nonneg_left (add_le_add ?_ ?_) (norm_nonneg _)
          · exact mul_le_mul h10 hf1_le (norm_nonneg _) hM_nn
          · exact mul_le_mul h11 hf2_le (norm_nonneg _) hM_nn
        _ = (2 * ‖z‖ * M) * ‖f s‖ := by ring
    have hc2 : ‖(f' s).2‖ ≤ (2 * ‖z‖ * M) * ‖f s‖ := by
      dsimp [f']
      rw [Complex.norm_mul]
      calc
        ‖z‖ * ‖(H s 0 0 : ℂ) * (f s).1 + (H s 0 1 : ℂ) * (f s).2‖
            ≤ ‖z‖ * (‖(H s 0 0 : ℂ) * (f s).1‖ + ‖(H s 0 1 : ℂ) * (f s).2‖) :=
          mul_le_mul_of_nonneg_left (norm_add_le _ _) (norm_nonneg _)
        _ = ‖z‖ * (|H s 0 0| * ‖(f s).1‖ + |H s 0 1| * ‖(f s).2‖) := by
          simp only [norm_mul, Complex.norm_real, Real.norm_eq_abs]
        _ ≤ ‖z‖ * (M * ‖f s‖ + M * ‖f s‖) := by
          refine mul_le_mul_of_nonneg_left (add_le_add ?_ ?_) (norm_nonneg _)
          · exact mul_le_mul h00 hf1_le (norm_nonneg _) hM_nn
          · exact mul_le_mul h01 hf2_le (norm_nonneg _) hM_nn
        _ = (2 * ‖z‖ * M) * ‖f s‖ := by ring
    rw [Prod.norm_def]
    exact max_le hc1 hc2
  have hzero :=
    eq_zero_of_abs_deriv_le_mul_abs_self_of_eq_zero_right hf_cont hf_right hf0 hbound t ht
  have h1 : (f t).1 = 0 := congrArg Prod.fst hzero
  have h2 : (f t).2 = 0 := congrArg Prod.snd hzero
  exact ⟨sub_eq_zero.mp h1, sub_eq_zero.mp h2⟩

/-- Backward Grönwall nonvanishing: `(A(0, z), B(0, z)) ≠ (0, 0)` propagates to all `t ∈ [0, L]`. -/
theorem canonical_ode_nonvanishing_of_initial
    (H : ℝ → Matrix (Fin 2) (Fin 2) ℝ) (A B : ℝ → ℂ → ℂ) {L : ℝ} (hL : 0 ≤ L)
    (hH_cont : ContinuousOn H (Set.Icc 0 L))
    (hODE : IsCanonicalODESol H A B L) {z : ℂ}
    (hinit : A 0 z ≠ 0 ∨ B 0 z ≠ 0) :
    ∀ t₀ ∈ Set.Icc 0 L, A t₀ z ≠ 0 ∨ B t₀ z ≠ 0 := by
  have hH_bnd : ∀ i j : Fin 2, ∃ M : ℝ, ∀ t ∈ Set.Icc 0 L, ‖H t i j‖ ≤ M := by
    intro i j
    have hcont : ContinuousOn (fun t => H t i j) (Set.Icc 0 L) :=
      (continuous_apply j).comp_continuousOn ((continuous_apply i).comp_continuousOn hH_cont)
    exact isCompact_Icc.exists_bound_of_continuousOn hcont
  obtain ⟨M₀₀, hM₀₀⟩ := hH_bnd 0 0
  obtain ⟨M₀₁, hM₀₁⟩ := hH_bnd 0 1
  obtain ⟨M₁₀, hM₁₀⟩ := hH_bnd 1 0
  obtain ⟨M₁₁, hM₁₁⟩ := hH_bnd 1 1
  let M : ℝ := max (max (max |M₀₀| |M₀₁|) (max |M₁₀| |M₁₁|)) 0
  have hM_entry : ∀ t ∈ Set.Icc 0 L, ∀ i j : Fin 2, |H t i j| ≤ M := by
    intro t ht i j
    fin_cases i <;> fin_cases j
    · exact (hM₀₀ t ht).trans ((le_abs_self M₀₀).trans
        ((le_max_left _ _).trans ((le_max_left _ _).trans (le_max_left _ _))))
    · exact (hM₀₁ t ht).trans ((le_abs_self M₀₁).trans
        ((le_max_right _ _).trans ((le_max_left _ _).trans (le_max_left _ _))))
    · exact (hM₁₀ t ht).trans ((le_abs_self M₁₀).trans
        ((le_max_left _ _).trans ((le_max_right _ _).trans (le_max_left _ _))))
    · exact (hM₁₁ t ht).trans ((le_abs_self M₁₁).trans
        ((le_max_right _ _).trans ((le_max_right _ _).trans (le_max_left _ _))))
  intro t₀ ht₀
  by_contra hzero_t₀
  rw [not_or, not_ne_iff, not_ne_iff] at hzero_t₀
  let g : ℝ → ℂ × ℂ := fun s => (A (t₀ - s) z, B (t₀ - s) z)
  let g' : ℝ → ℂ × ℂ := fun s =>
    (-(-z * ((H (t₀ - s) 1 0 : ℂ) * (g s).1 + (H (t₀ - s) 1 1 : ℂ) * (g s).2)),
      -(z * ((H (t₀ - s) 0 0 : ℂ) * (g s).1 + (H (t₀ - s) 0 1 : ℂ) * (g s).2)))
  have hg_deriv : ∀ s ∈ Set.Icc 0 t₀, HasDerivAt g (g' s) s := by
    intro s hs
    have hts : t₀ - s ∈ Set.Icc 0 L := ⟨by linarith [hs.2], by linarith [hs.1, ht₀.2]⟩
    have hts_u : t₀ - s ∈ Set.uIcc 0 L := by rwa [Set.uIcc_of_le hL]
    have hA_d := (hODE z (t₀ - s) hts_u).1
    have hB_d := (hODE z (t₀ - s) hts_u).2
    have hsub : HasDerivAt (fun u : ℝ => t₀ - u) (-1 : ℝ) s := by
      simpa using (hasDerivAt_id s).const_sub t₀
    have hg1 : HasDerivAt (fun u => (g u).1) (g' s).1 s := by
      dsimp only [g, g']
      simpa [Function.comp_def] using hA_d.scomp s hsub
    have hg2 : HasDerivAt (fun u => (g u).2) (g' s).2 s := by
      dsimp only [g, g']
      simpa [Function.comp_def] using hB_d.scomp s hsub
    exact hg1.prodMk hg2
  have hg_cont : ContinuousOn g (Set.Icc 0 t₀) :=
    fun s hs => (hg_deriv s hs).continuousAt.continuousWithinAt
  have hg_right : ∀ s ∈ Set.Ico 0 t₀, HasDerivWithinAt g (g' s) (Set.Ici s) s :=
    fun s hs => (hg_deriv s (Set.Ico_subset_Icc_self hs)).hasDerivWithinAt
  have hg0 : g 0 = 0 := by
    ext <;> simp [g, hzero_t₀.1, hzero_t₀.2]
  have hbound : ∀ s ∈ Set.Ico 0 t₀, ‖g' s‖ ≤ (2 * ‖z‖ * M) * ‖g s‖ := by
    intro s hs
    have hts : t₀ - s ∈ Set.Icc 0 L := ⟨by linarith [hs.2.le], by linarith [hs.1, ht₀.2]⟩
    have h10 := hM_entry (t₀ - s) hts 1 0
    have h11 := hM_entry (t₀ - s) hts 1 1
    have h00 := hM_entry (t₀ - s) hts 0 0
    have h01 := hM_entry (t₀ - s) hts 0 1
    have hg1_le : ‖(g s).1‖ ≤ ‖g s‖ := le_max_left _ _
    have hg2_le : ‖(g s).2‖ ≤ ‖g s‖ := le_max_right _ _
    have hM_nn : 0 ≤ M := le_max_right _ _
    have hc1 : ‖(g' s).1‖ ≤ (2 * ‖z‖ * M) * ‖g s‖ := by
      dsimp [g']
      rw [norm_neg, Complex.norm_mul, norm_neg]
      calc
        ‖z‖ * ‖(H (t₀ - s) 1 0 : ℂ) * (g s).1 + (H (t₀ - s) 1 1 : ℂ) * (g s).2‖
            ≤ ‖z‖ * (‖(H (t₀ - s) 1 0 : ℂ) * (g s).1‖ + ‖(H (t₀ - s) 1 1 : ℂ) * (g s).2‖) :=
          mul_le_mul_of_nonneg_left (norm_add_le _ _) (norm_nonneg _)
        _ = ‖z‖ * (|H (t₀ - s) 1 0| * ‖(g s).1‖ + |H (t₀ - s) 1 1| * ‖(g s).2‖) := by
          simp only [norm_mul, Complex.norm_real, Real.norm_eq_abs]
        _ ≤ ‖z‖ * (M * ‖g s‖ + M * ‖g s‖) := by
          refine mul_le_mul_of_nonneg_left (add_le_add ?_ ?_) (norm_nonneg _)
          · exact mul_le_mul h10 hg1_le (norm_nonneg _) hM_nn
          · exact mul_le_mul h11 hg2_le (norm_nonneg _) hM_nn
        _ = (2 * ‖z‖ * M) * ‖g s‖ := by ring
    have hc2 : ‖(g' s).2‖ ≤ (2 * ‖z‖ * M) * ‖g s‖ := by
      dsimp [g']
      rw [norm_neg, Complex.norm_mul]
      calc
        ‖z‖ * ‖(H (t₀ - s) 0 0 : ℂ) * (g s).1 + (H (t₀ - s) 0 1 : ℂ) * (g s).2‖
            ≤ ‖z‖ * (‖(H (t₀ - s) 0 0 : ℂ) * (g s).1‖ + ‖(H (t₀ - s) 0 1 : ℂ) * (g s).2‖) :=
          mul_le_mul_of_nonneg_left (norm_add_le _ _) (norm_nonneg _)
        _ = ‖z‖ * (|H (t₀ - s) 0 0| * ‖(g s).1‖ + |H (t₀ - s) 0 1| * ‖(g s).2‖) := by
          simp only [norm_mul, Complex.norm_real, Real.norm_eq_abs]
        _ ≤ ‖z‖ * (M * ‖g s‖ + M * ‖g s‖) := by
          refine mul_le_mul_of_nonneg_left (add_le_add ?_ ?_) (norm_nonneg _)
          · exact mul_le_mul h00 hg1_le (norm_nonneg _) hM_nn
          · exact mul_le_mul h01 hg2_le (norm_nonneg _) hM_nn
        _ = (2 * ‖z‖ * M) * ‖g s‖ := by ring
    rw [Prod.norm_def]
    exact max_le hc1 hc2
  have hzero :=
    eq_zero_of_abs_deriv_le_mul_abs_self_of_eq_zero_right hg_cont hg_right hg0 hbound t₀
      ⟨ht₀.1, le_rfl⟩
  have hA0_zero : A 0 z = 0 := by simpa [g] using congrArg Prod.fst hzero
  have hB0_zero : B 0 z = 0 := by simpa [g] using congrArg Prod.snd hzero
  rcases hinit with hA0_ne | hB0_ne
  · exact hA0_ne hA0_zero
  · exact hB0_ne hB0_zero

/-- Diagonal Christoffel–Darboux energy identity for `E(t, z) = A(t, z) - i B(t, z)`. -/
theorem christoffel_darboux_energy_identity
    (H : ℝ → Matrix (Fin 2) (Fin 2) ℝ) (A B : ℝ → ℂ → ℂ) {L : ℝ} (hL : 0 ≤ L)
    (hH_cont : ContinuousOn H (Set.uIcc 0 L))
    (hH_symm : ∀ t ∈ Set.uIcc 0 L, (H t).IsHermitian)
    (hODE : IsCanonicalODESol H A B L)
    (hA0 : ∀ w : ℂ, conjReflect (A 0) w = A 0 w)
    (hB0 : ∀ w : ℂ, conjReflect (B 0) w = B 0 w)
    (z : ℂ) :
    let E : ℝ → ℂ → ℂ := fun t w => A t w - Complex.I * B t w
    (‖E L z‖ ^ 2 - ‖conjReflect (E L) z‖ ^ 2) -
        (‖E 0 z‖ ^ 2 - ‖conjReflect (E 0) z‖ ^ 2) =
      4 * z.im * ∫ t in (0 : ℝ)..L, hamQuad (H t) (A t z) (B t z) := by
  intro E
  have hH_cont_Icc : ContinuousOn H (Set.Icc 0 L) := by rwa [← Set.uIcc_of_le hL]
  have hsymm_0 :=
    canonical_ode_preserves_real_symmetry H A B hL hH_cont_Icc hODE hA0 hB0 0 ⟨le_rfl, hL⟩ z
  have hsymm_L :=
    canonical_ode_preserves_real_symmetry H A B hL hH_cont_Icc hODE hA0 hB0 L ⟨hL, le_rfl⟩ z
  have hhb_eq : ∀ t : ℝ, conjReflect (A t) z = A t z → conjReflect (B t) z = B t z →
      hbA (E t) z = A t z ∧ hbB (E t) z = B t z := by
    intro t hAt hBt
    have hE_refl : conjReflect (E t) z = A t z + Complex.I * B t z := by
      dsimp [E]
      unfold conjReflect
      simp only [star_sub, star_mul, Complex.star_def, Complex.conj_I]
      have hA_eq : (starRingEnd ℂ) (A t ((starRingEnd ℂ) z)) = A t z := by
        simpa [conjReflect] using hAt
      have hB_eq : (starRingEnd ℂ) (B t ((starRingEnd ℂ) z)) = B t z := by
        simpa [conjReflect] using hBt
      rw [hA_eq, hB_eq]
      ring
    constructor
    · unfold hbA
      rw [hE_refl]
      dsimp [E]
      ring
    · unfold hbB
      rw [hE_refl]
      dsimp [E]
      calc
        Complex.I * (A t z - Complex.I * B t z - (A t z + Complex.I * B t z)) / 2
            = -(Complex.I * Complex.I) * B t z := by ring
        _ = -(-1 : ℂ) * B t z := by rw [Complex.I_mul_I]
        _ = B t z := by ring
  obtain ⟨hAL, hBL⟩ := hhb_eq L hsymm_L.1 hsymm_L.2
  obtain ⟨hA0_hb, hB0_hb⟩ := hhb_eq 0 hsymm_0.1 hsymm_0.2
  have hW := christoffel_darboux_canonical_integral H A B L hH_cont hH_symm hODE z z
  have hW_im : ∀ t : ℝ, symplecticWronskian A B z z t =
      (2 * (B t z * star (A t z)).im : ℝ) * Complex.I := by
    intro t
    unfold symplecticWronskian
    have hconj : A t z * star (B t z) = star (B t z * star (A t z)) := by
      rw [star_mul, star_star, mul_comm]
    rw [hconj]
    apply Complex.ext
    · simp
    · simp; ring
  have hham_ofReal :
      (∫ t in (0 : ℝ)..L, hamSesqui (H t) (A t z) (B t z) (A t z) (B t z)) =
        ((∫ t in (0 : ℝ)..L, hamQuad (H t) (A t z) (B t z) : ℝ) : ℂ) := by
    have heq :
        (fun t : ℝ => hamSesqui (H t) (A t z) (B t z) (A t z) (B t z)) =
          fun t : ℝ => (hamQuad (H t) (A t z) (B t z) : ℂ) :=
      funext fun t => hamSesqui_self_eq_ofReal (H t) (A t z) (B t z)
    rw [heq, intervalIntegral.integral_ofReal]
  have hz_sub : z - star z = (2 * z.im : ℝ) * Complex.I := by
    apply Complex.ext
    · simp
    · simp; ring
  rw [hW_im L, hW_im 0, hz_sub, hham_ofReal] at hW
  have him_eq := congrArg Complex.im hW
  simp only [Complex.sub_im, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, Complex.I_re,
    Complex.I_im, mul_zero, mul_one, add_zero, Complex.star_def, Complex.conj_re,
    Complex.conj_im] at him_eq
  have hdiff :
      (B L z * star (A L z)).im - (B 0 z * star (A 0 z)).im =
        z.im * ∫ t in (0 : ℝ)..L, hamQuad (H t) (A t z) (B t z) := by
    simp only [Complex.mul_im, Complex.star_def, Complex.conj_re, Complex.conj_im] at him_eq ⊢
    linarith [him_eq]
  rw [norm_sq_sub_conjReflect_sq_eq (E L) z, norm_sq_sub_conjReflect_sq_eq (E 0) z,
    hAL, hBL, hA0_hb, hB0_hb]
  linarith

/--
**Krein–de Branges Forward Hermite–Biehler Theorem (Positive Integrated Energy):**
For `0 ≤ L`, continuous real-symmetric PSD Hamiltonian `H` on `[0, L]`, canonical solution
`(A, B)` with real-symmetric initial data satisfying `‖E^#(0, z)‖ ≤ ‖E(0, z)‖` (for instance,
`(A(0, z), B(0, z)) = (1, 0)`), strictly positive integrated Hamiltonian energy on `[0, L]`
implies the strict Hermite–Biehler inequality `‖E^#(L, z)‖ < ‖E(L, z)‖` on `0 < z.im`.
-/
theorem krein_deBranges_forward_hermiteBiehler_of_pos_energy
    (H : ℝ → Matrix (Fin 2) (Fin 2) ℝ) (A B : ℝ → ℂ → ℂ) {L : ℝ} (hL : 0 ≤ L)
    (hH_cont : ContinuousOn H (Set.uIcc 0 L))
    (hH_symm : ∀ t ∈ Set.uIcc 0 L, (H t).IsHermitian)
    (hODE : IsCanonicalODESol H A B L)
    (hA0 : ∀ w : ℂ, conjReflect (A 0) w = A 0 w)
    (hB0 : ∀ w : ℂ, conjReflect (B 0) w = B 0 w)
    {z : ℂ} (hz : 0 < z.im)
    (hE0 : ‖conjReflect (fun w => A 0 w - Complex.I * B 0 w) z‖ ≤
      ‖A 0 z - Complex.I * B 0 z‖)
    (hEnergy : 0 < ∫ t in (0 : ℝ)..L, hamQuad (H t) (A t z) (B t z)) :
    let E_L : ℂ → ℂ := fun w => A L w - Complex.I * B L w
    ‖conjReflect E_L z‖ < ‖E_L z‖ := by
  intro E_L
  have hid := christoffel_darboux_energy_identity H A B hL hH_cont hH_symm hODE hA0 hB0 z
  have hE0_sq : 0 ≤ ‖A 0 z - Complex.I * B 0 z‖ ^ 2 -
      ‖conjReflect (fun w => A 0 w - Complex.I * B 0 w) z‖ ^ 2 := by
    have hsq := pow_le_pow_left₀ (norm_nonneg _) hE0 2
    linarith
  have hrhs_pos : 0 < 4 * z.im * ∫ t in (0 : ℝ)..L, hamQuad (H t) (A t z) (B t z) := by
    positivity
  have hEL_sq : ‖conjReflect E_L z‖ ^ 2 < ‖E_L z‖ ^ 2 := by
    dsimp [E_L]
    linarith [hid, hE0_sq, hrhs_pos]
  nlinarith [norm_nonneg (conjReflect E_L z), norm_nonneg (E_L z)]

/--
**Krein–de Branges Forward Hermite–Biehler Theorem (Positive-Definite Hamiltonian):**
If `0 < L`, `H` is continuous and PSD on `[0, L]`, `H t₀` is strictly positive definite at some
`t₀ ∈ [0, L]`, and `(A 0, B 0)` is real-symmetric with `(A 0 z, B 0 z) ≠ (0, 0)` and
`‖E^#(0, z)‖ ≤ ‖E(0, z)‖` (e.g. `(A 0 z, B 0 z) = (1, 0)`), then `‖E^#(L, z)‖ < ‖E(L, z)‖`.
-/
theorem krein_deBranges_forward_hermiteBiehler_of_posDef
    (H : ℝ → Matrix (Fin 2) (Fin 2) ℝ) (A B : ℝ → ℂ → ℂ) {L : ℝ} (hL : 0 < L)
    (hH_cont : ContinuousOn H (Set.Icc 0 L))
    (hH_psd : ∀ t ∈ Set.Icc 0 L, (H t).PosSemidef)
    (hODE : IsCanonicalODESol H A B L)
    (hA0 : ∀ w : ℂ, conjReflect (A 0) w = A 0 w)
    (hB0 : ∀ w : ℂ, conjReflect (B 0) w = B 0 w)
    {t₀ : ℝ} (ht₀ : t₀ ∈ Set.Icc 0 L) (hH_posDef : (H t₀).PosDef)
    {z : ℂ} (hz : 0 < z.im) (hinit : A 0 z ≠ 0 ∨ B 0 z ≠ 0)
    (hE0 : ‖conjReflect (fun w => A 0 w - Complex.I * B 0 w) z‖ ≤
      ‖A 0 z - Complex.I * B 0 z‖) :
    let E_L : ℂ → ℂ := fun w => A L w - Complex.I * B L w
    ‖conjReflect E_L z‖ < ‖E_L z‖ := by
  have hH_cont_u : ContinuousOn H (Set.uIcc 0 L) := by rwa [Set.uIcc_of_le hL.le]
  have hH_symm : ∀ t ∈ Set.uIcc 0 L, (H t).IsHermitian := by
    intro t ht
    rw [Set.uIcc_of_le hL.le] at ht
    exact (hH_psd t ht).isHermitian
  have hAz_c : ContinuousOn (fun t => A t z) (Set.Icc 0 L) := by
    rw [← Set.uIcc_of_le hL.le]
    exact continuousOn_of_uIcc_hasDerivAt fun t ht => (hODE z t ht).1
  have hBz_c : ContinuousOn (fun t => B t z) (Set.Icc 0 L) := by
    rw [← Set.uIcc_of_le hL.le]
    exact continuousOn_of_uIcc_hasDerivAt fun t ht => (hODE z t ht).2
  have hH_entry : ∀ i j : Fin 2, ContinuousOn (fun t => (H t i j : ℂ)) (Set.Icc 0 L) := by
    intro i j
    have hreal : ContinuousOn (fun t => H t i j) (Set.Icc 0 L) :=
      (continuous_apply j).comp_continuousOn ((continuous_apply i).comp_continuousOn hH_cont)
    exact Complex.continuous_ofReal.comp_continuousOn hreal
  have hham_cont : ContinuousOn (fun t => hamQuad (H t) (A t z) (B t z)) (Set.Icc 0 L) := by
    have hAz_s : ContinuousOn (fun t => star (A t z)) (Set.Icc 0 L) :=
      continuous_star.comp_continuousOn hAz_c
    have hBz_s : ContinuousOn (fun t => star (B t z)) (Set.Icc 0 L) :=
      continuous_star.comp_continuousOn hBz_c
    have hsesqui_cont :
        ContinuousOn (fun t => hamSesqui (H t) (A t z) (B t z) (A t z) (B t z)) (Set.Icc 0 L) := by
      unfold hamSesqui
      exact (((hH_entry 0 0).mul (hAz_c.mul hAz_s)).add
        ((hH_entry 0 1).mul ((hBz_c.mul hAz_s).add (hAz_c.mul hBz_s)))).add
        ((hH_entry 1 1).mul (hBz_c.mul hBz_s))
    exact Complex.continuous_re.comp_continuousOn hsesqui_cont
  have hnonneg : ∀ t ∈ Set.Ioc 0 L, 0 ≤ hamQuad (H t) (A t z) (B t z) :=
    fun t ht => hamQuad_nonneg_of_posSemidef (hH_psd t (Set.Ioc_subset_Icc_self ht)) _ _
  have hnonzero_t₀ :=
    canonical_ode_nonvanishing_of_initial H A B hL.le hH_cont hODE hinit t₀ ht₀
  have hpos_t₀ : 0 < hamQuad (H t₀) (A t₀ z) (B t₀ z) :=
    hamQuad_pos_of_posDef hH_posDef hnonzero_t₀
  have hEnergy : 0 < ∫ t in (0 : ℝ)..L, hamQuad (H t) (A t z) (B t z) :=
    intervalIntegral.integral_pos hL hham_cont hnonneg ⟨t₀, ht₀, hpos_t₀⟩
  exact krein_deBranges_forward_hermiteBiehler_of_pos_energy H A B hL.le hH_cont_u hH_symm hODE
    hA0 hB0 hz hE0 hEnergy

/--
Canonical system de Branges reproducing kernel Gram matrix PSD from `0 ≤ H(t)` and
trivial initial kernel (`B(0, w) = 0`, e.g. `(A 0 w, B 0 w) = (1, 0)`).
-/
theorem canonical_system_deBrangesKernel_gram_nonneg
    (H : ℝ → Matrix (Fin 2) (Fin 2) ℝ) (A B : ℝ → ℂ → ℂ) {L : ℝ} (hL : 0 ≤ L)
    (hH_cont : ContinuousOn H (Set.Icc 0 L))
    (hH_psd : ∀ t ∈ Set.Icc 0 L, (H t).PosSemidef)
    (hODE : IsCanonicalODESol H A B L)
    (hA0 : ∀ w : ℂ, conjReflect (A 0) w = A 0 w)
    (hB0_zero : ∀ w : ℂ, B 0 w = 0)
    {n : ℕ} (w : Fin n → ℂ) (hw : ∀ j, 0 < (w j).im) (c : Fin n → ℂ) :
    let E_L : ℂ → ℂ := fun z => A L z - Complex.I * B L z
    0 ≤ (∑ j : Fin n, ∑ k : Fin n,
      star (c j) * c k * deBrangesKernel E_L (w j) (w k)).re := by
  intro E_L
  have hH_cont_u : ContinuousOn H (Set.uIcc 0 L) := by rwa [Set.uIcc_of_le hL]
  have hH_symm : ∀ t ∈ Set.uIcc 0 L, (H t).IsHermitian := by
    intro t ht
    rw [Set.uIcc_of_le hL] at ht
    exact (hH_psd t ht).isHermitian
  have hB0_refl : ∀ w : ℂ, conjReflect (B 0) w = B 0 w := fun w => by
    simp [conjReflect, hB0_zero]
  have hsymm_L :=
    fun j : Fin n => canonical_ode_preserves_real_symmetry H A B hL hH_cont hODE hA0 hB0_refl
      L ⟨hL, le_rfl⟩ (w j)
  have hKernel_eq : ∀ j k : Fin n,
      deBrangesKernel E_L (w j) (w k) =
        (1 / (Real.pi : ℂ)) *
          ∫ t in (0 : ℝ)..L, hamSesqui (H t) (A t (w j)) (B t (w j)) (A t (w k)) (B t (w k)) := by
    intro j k
    have hEj : hbA E_L (w j) = A L (w j) ∧ hbB E_L (w j) = B L (w j) := by
      have hrefl : conjReflect E_L (w j) = A L (w j) + Complex.I * B L (w j) := by
        dsimp [E_L]
        unfold conjReflect
        simp only [star_sub, star_mul, Complex.star_def, Complex.conj_I]
        have hA_eq : (starRingEnd ℂ) (A L ((starRingEnd ℂ) (w j))) = A L (w j) := by
          simpa [conjReflect] using (hsymm_L j).1
        have hB_eq : (starRingEnd ℂ) (B L ((starRingEnd ℂ) (w j))) = B L (w j) := by
          simpa [conjReflect] using (hsymm_L j).2
        rw [hA_eq, hB_eq]
        ring
      constructor
      · unfold hbA; rw [hrefl]; dsimp [E_L]; ring
      · unfold hbB; rw [hrefl]; dsimp [E_L]
        calc
          Complex.I * (A L (w j) - Complex.I * B L (w j) - (A L (w j) + Complex.I * B L (w j))) / 2
              = -(Complex.I * Complex.I) * B L (w j) := by ring
          _ = -(-1 : ℂ) * B L (w j) := by rw [Complex.I_mul_I]
          _ = B L (w j) := by ring
    have hEk : hbA E_L (w k) = A L (w k) ∧ hbB E_L (w k) = B L (w k) := by
      have hrefl : conjReflect E_L (w k) = A L (w k) + Complex.I * B L (w k) := by
        dsimp [E_L]
        unfold conjReflect
        simp only [star_sub, star_mul, Complex.star_def, Complex.conj_I]
        have hA_eq : (starRingEnd ℂ) (A L ((starRingEnd ℂ) (w k))) = A L (w k) := by
          simpa [conjReflect] using (hsymm_L k).1
        have hB_eq : (starRingEnd ℂ) (B L ((starRingEnd ℂ) (w k))) = B L (w k) := by
          simpa [conjReflect] using (hsymm_L k).2
        rw [hA_eq, hB_eq]
        ring
      constructor
      · unfold hbA; rw [hrefl]; dsimp [E_L]; ring
      · unfold hbB; rw [hrefl]; dsimp [E_L]
        calc
          Complex.I * (A L (w k) - Complex.I * B L (w k) - (A L (w k) + Complex.I * B L (w k))) / 2
              = -(Complex.I * Complex.I) * B L (w k) := by ring
          _ = -(-1 : ℂ) * B L (w k) := by rw [Complex.I_mul_I]
          _ = B L (w k) := by ring
    have hzw : w j ≠ star (w k) := by
      intro heq
      have him := congrArg Complex.im heq
      simp only [Complex.star_def, Complex.conj_im] at him
      linarith [hw j, hw k]
    have hcd := christoffel_darboux_reproKernel_integral H A B L hH_cont_u hH_symm hODE hzw
    have hK0 : HermiteBiehlerPositivity.reproKernel (A 0) (B 0) (w j) (w k) = 0 := by
      unfold HermiteBiehlerPositivity.reproKernel
      simp [hB0_zero]
    rw [hK0, sub_zero] at hcd
    unfold deBrangesKernel HermiteBiehlerPositivity.reproKernel
    rw [hEj.1, hEj.2, hEk.1, hEk.2]
    exact hcd
  have hham_int : ∀ j k : Fin n,
      IntervalIntegrable (fun t => hamSesqui (H t) (A t (w j)) (B t (w j)) (A t (w k)) (B t (w k)))
        MeasureTheory.volume 0 L := by
    intro j k
    have hAz_c : ContinuousOn (fun t => A t (w j)) (Set.uIcc 0 L) :=
      continuousOn_of_uIcc_hasDerivAt fun t ht => (hODE (w j) t ht).1
    have hBz_c : ContinuousOn (fun t => B t (w j)) (Set.uIcc 0 L) :=
      continuousOn_of_uIcc_hasDerivAt fun t ht => (hODE (w j) t ht).2
    have hAw_c : ContinuousOn (fun t => A t (w k)) (Set.uIcc 0 L) :=
      continuousOn_of_uIcc_hasDerivAt fun t ht => (hODE (w k) t ht).1
    have hBw_c : ContinuousOn (fun t => B t (w k)) (Set.uIcc 0 L) :=
      continuousOn_of_uIcc_hasDerivAt fun t ht => (hODE (w k) t ht).2
    have hH_entry : ∀ i l : Fin 2, ContinuousOn (fun t => (H t i l : ℂ)) (Set.uIcc 0 L) := by
      intro i l
      have hreal : ContinuousOn (fun t => H t i l) (Set.uIcc 0 L) :=
        (continuous_apply l).comp_continuousOn ((continuous_apply i).comp_continuousOn hH_cont_u)
      exact Complex.continuous_ofReal.comp_continuousOn hreal
    have hcont :
        ContinuousOn (fun t => hamSesqui (H t) (A t (w j)) (B t (w j)) (A t (w k)) (B t (w k)))
          (Set.uIcc 0 L) := by
      unfold hamSesqui
      exact (((hH_entry 0 0).mul (hAz_c.mul (continuous_star.comp_continuousOn hAw_c))).add
        ((hH_entry 0 1).mul
          ((hBz_c.mul (continuous_star.comp_continuousOn hAw_c)).add
            (hAz_c.mul (continuous_star.comp_continuousOn hBw_c))))).add
        ((hH_entry 1 1).mul (hBz_c.mul (continuous_star.comp_continuousOn hBw_c)))
    exact hcont.intervalIntegrable
  let a_sum : ℝ → ℂ := fun t => ∑ j : Fin n, star (c j) * A t (w j)
  let b_sum : ℝ → ℂ := fun t => ∑ j : Fin n, star (c j) * B t (w j)
  have hsum_eq :
      (∑ j : Fin n, ∑ k : Fin n, star (c j) * c k * deBrangesKernel E_L (w j) (w k)) =
        (1 / (Real.pi : ℂ)) *
          ∫ t in (0 : ℝ)..L, (hamQuad (H t) (a_sum t) (b_sum t) : ℂ) := by
    have h1 :
        (∑ j : Fin n, ∑ k : Fin n, star (c j) * c k * deBrangesKernel E_L (w j) (w k)) =
          (1 / (Real.pi : ℂ)) *
            ∑ j : Fin n, ∑ k : Fin n,
              ∫ t in (0 : ℝ)..L,
                star (c j) * c k *
                  hamSesqui (H t) (A t (w j)) (B t (w j)) (A t (w k)) (B t (w k)) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [hKernel_eq j k, intervalIntegral.integral_const_mul]
      ring
    have h2 :
        (∑ j : Fin n, ∑ k : Fin n,
          ∫ t in (0 : ℝ)..L,
            star (c j) * c k *
              hamSesqui (H t) (A t (w j)) (B t (w j)) (A t (w k)) (B t (w k))) =
          ∫ t in (0 : ℝ)..L,
            ∑ j : Fin n, ∑ k : Fin n,
              star (c j) * c k *
                hamSesqui (H t) (A t (w j)) (B t (w j)) (A t (w k)) (B t (w k)) := by
      have hInt_fun : ∀ (s : Finset (Fin n)) (g : Fin n → ℝ → ℂ),
          (∀ i ∈ s, IntervalIntegrable (g i) MeasureTheory.volume 0 L) →
          IntervalIntegrable (fun t => ∑ i ∈ s, g i t) MeasureTheory.volume 0 L := by
        intro s g hg
        classical
        induction s using Finset.induction_on with
        | empty => simp
        | @insert i s hi ih =>
          simpa [Finset.sum_insert hi] using
            (hg i (Finset.mem_insert_self i s)).add
              (ih fun m hm => hg m (Finset.mem_insert_of_mem hm))
      have h2_inner : ∀ j : Fin n,
          (∑ k : Fin n, ∫ t in (0 : ℝ)..L,
            star (c j) * c k *
              hamSesqui (H t) (A t (w j)) (B t (w j)) (A t (w k)) (B t (w k))) =
            ∫ t in (0 : ℝ)..L,
              ∑ k : Fin n, star (c j) * c k *
                hamSesqui (H t) (A t (w j)) (B t (w j)) (A t (w k)) (B t (w k)) := by
        intro j
        rw [← intervalIntegral.integral_finsetSum]
        intro k _
        exact (hham_int j k).const_mul _
      simp_rw [h2_inner]
      rw [← intervalIntegral.integral_finsetSum]
      intro j _
      exact hInt_fun Finset.univ _ fun k _ => (hham_int j k).const_mul _
    have h3 : ∀ t : ℝ,
        (∑ j : Fin n, ∑ k : Fin n,
          star (c j) * c k *
            hamSesqui (H t) (A t (w j)) (B t (w j)) (A t (w k)) (B t (w k))) =
          (hamQuad (H t) (a_sum t) (b_sum t) : ℂ) := by
      intro t
      rw [← hamSesqui_self_eq_ofReal (H t) (a_sum t) (b_sum t)]
      dsimp [a_sum, b_sum]
      unfold hamSesqui
      have hT : ∀ (u v : Fin n → ℂ) (α : ℂ),
          (∑ j : Fin n, ∑ k : Fin n, star (c j) * c k * (α * (u j * star (v k)))) =
            α * ((∑ j : Fin n, star (c j) * u j) * star (∑ k : Fin n, star (c k) * v k)) := by
        intro u v α
        rw [star_sum, Finset.sum_mul, Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun k _ => ?_
        rw [star_mul, star_star]
        ring
      have hterm : ∀ j k : Fin n,
          star (c j) * c k *
            ((H t 0 0 : ℂ) * (A t (w j) * star (A t (w k))) +
              (H t 0 1 : ℂ) * (B t (w j) * star (A t (w k)) + A t (w j) * star (B t (w k))) +
              (H t 1 1 : ℂ) * (B t (w j) * star (B t (w k)))) =
            (star (c j) * c k * ((H t 0 0 : ℂ) * (A t (w j) * star (A t (w k)))) +
              (star (c j) * c k * ((H t 0 1 : ℂ) * (B t (w j) * star (A t (w k)))) +
                star (c j) * c k * ((H t 0 1 : ℂ) * (A t (w j) * star (B t (w k)))))) +
              star (c j) * c k * ((H t 1 1 : ℂ) * (B t (w j) * star (B t (w k)))) := by
        intro j k; ring
      calc
        (∑ j : Fin n, ∑ k : Fin n,
            star (c j) * c k *
              ((H t 0 0 : ℂ) * (A t (w j) * star (A t (w k))) +
                (H t 0 1 : ℂ) * (B t (w j) * star (A t (w k)) + A t (w j) * star (B t (w k))) +
                (H t 1 1 : ℂ) * (B t (w j) * star (B t (w k)))))
            = ∑ j : Fin n, ∑ k : Fin n,
                ((star (c j) * c k * ((H t 0 0 : ℂ) * (A t (w j) * star (A t (w k)))) +
                  (star (c j) * c k * ((H t 0 1 : ℂ) * (B t (w j) * star (A t (w k)))) +
                    star (c j) * c k * ((H t 0 1 : ℂ) * (A t (w j) * star (B t (w k)))))) +
                  star (c j) * c k * ((H t 1 1 : ℂ) * (B t (w j) * star (B t (w k))))) := by
              refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => hterm j k
        _ = ((∑ j : Fin n, ∑ k : Fin n,
                star (c j) * c k * ((H t 0 0 : ℂ) * (A t (w j) * star (A t (w k))))) +
              ((∑ j : Fin n, ∑ k : Fin n,
                  star (c j) * c k * ((H t 0 1 : ℂ) * (B t (w j) * star (A t (w k))))) +
                (∑ j : Fin n, ∑ k : Fin n,
                  star (c j) * c k * ((H t 0 1 : ℂ) * (A t (w j) * star (B t (w k))))))) +
              (∑ j : Fin n, ∑ k : Fin n,
                star (c j) * c k * ((H t 1 1 : ℂ) * (B t (w j) * star (B t (w k))))) := by
              simp only [Finset.sum_add_distrib]
        _ = _ := by
              rw [hT (fun j => A t (w j)) (fun k => A t (w k)) (H t 0 0 : ℂ),
                hT (fun j => B t (w j)) (fun k => A t (w k)) (H t 0 1 : ℂ),
                hT (fun j => A t (w j)) (fun k => B t (w k)) (H t 0 1 : ℂ),
                hT (fun j => B t (w j)) (fun k => B t (w k)) (H t 1 1 : ℂ)]
              simp only [Complex.star_def]
              ring
    rw [h1, h2]
    congr 1
    exact intervalIntegral.integral_congr fun t _ => h3 t
  rw [hsum_eq, intervalIntegral.integral_ofReal]
  have hre :
      ((1 / (Real.pi : ℂ)) * ((∫ t in (0 : ℝ)..L, hamQuad (H t) (a_sum t) (b_sum t) : ℝ) : ℂ)).re =
        (1 / Real.pi) * ∫ t in (0 : ℝ)..L, hamQuad (H t) (a_sum t) (b_sum t) := by
    simp [Complex.mul_re]
  rw [hre]
  refine mul_nonneg (by positivity) ?_
  refine intervalIntegral.integral_nonneg hL fun t ht => ?_
  exact hamQuad_nonneg_of_posSemidef (hH_psd t ht) (a_sum t) (b_sum t)

end CanonicalDifferentialSystems

/-! ### Part 3: Infinite-Dimensional `ℓ^p(ℕ)` Regularized Determinants `det_p(I + Λ)` -/

section FredholmDeterminantLp

/--
Single-sided `p`-regularized Weierstrass logarithmic factor:
`weierstrassLogFactor p u = log (1 + u) + ∑_{k=1}^{p-1} (-1)^k u^k / k`.
For `p = 1`, this is `log (1 + u)`; for `p ≥ 2`, it subtracts the first `p - 1` Taylor terms.
-/
noncomputable def weierstrassLogFactor (p : ℕ) (u : ℝ) : ℝ :=
  Real.log (1 + u) + ∑ k ∈ Finset.Ico 1 p, (-1 : ℝ) ^ k * u ^ k / k

/-- Single-sided `p`-regularized Weierstrass multiplicative factor `(1 + u) * exp(∑_{k=1}^{p-1} (-1)^k u^k / k)`. -/
noncomputable def weierstrassFactor (p : ℕ) (u : ℝ) : ℝ :=
  SchattenKonigDeterminant.konigWeierstrassFactor p u

/-- Infinite-dimensional `ℓ^p(ℕ)` Fredholm–Carleman regularized determinant `det_p(I + Λ)`. -/
noncomputable def fredholmDetP (p : ℕ) (lam : ℕ → ℝ) : ℝ :=
  Real.exp (∑' n : ℕ, weierstrassLogFactor p (lam n))

lemma weierstrassLogFactor_eq_konig (p : ℕ) (u : ℝ) :
    weierstrassLogFactor p u =
      Real.log (1 + u) + SchattenKonigDeterminant.konigLogCounterterm p u :=
  rfl

@[simp]
lemma weierstrassLogFactor_zero (p : ℕ) : weierstrassLogFactor p 0 = 0 := by
  unfold weierstrassLogFactor
  rw [add_zero, Real.log_one, zero_add]
  refine Finset.sum_eq_zero fun k hk => ?_
  have hk1 : 1 ≤ k := (Finset.mem_Ico.mp hk).1
  rw [zero_pow (by omega), mul_zero, zero_div]

lemma exp_weierstrassLogFactor {p : ℕ} {u : ℝ} (hu : -1 < u) :
    Real.exp (weierstrassLogFactor p u) = weierstrassFactor p u := by
  unfold weierstrassLogFactor weierstrassFactor SchattenKonigDeterminant.konigWeierstrassFactor
    SchattenKonigDeterminant.konigLogCounterterm
  rw [Real.exp_add, Real.exp_log (by linarith)]

lemma log_weierstrassFactor {p : ℕ} {u : ℝ} (hu : -1 < u) :
    Real.log (weierstrassFactor p u) = weierstrassLogFactor p u := by
  rw [← exp_weierstrassLogFactor hu, Real.log_exp]

lemma weierstrassFactor_pos {p : ℕ} {u : ℝ} (hu : -1 < u) :
    0 < weierstrassFactor p u := by
  rw [← exp_weierstrassLogFactor hu]
  exact Real.exp_pos _

lemma weierstrassLogFactor_succ (p : ℕ) (u : ℝ) (hp : 1 ≤ p) :
    weierstrassLogFactor (p + 1) u =
      weierstrassLogFactor p u + (-1 : ℝ) ^ p * u ^ p / p := by
  unfold weierstrassLogFactor
  rw [Finset.sum_Ico_succ_top hp]
  ring

lemma hasDerivAt_weierstrassLogFactor (p : ℕ) {t : ℝ} (ht : -1 < t) :
    HasDerivAt (weierstrassLogFactor p) ((-t) ^ (p - 1) / (1 + t)) t := by
  have h1t : (1 + t) ≠ 0 := by linarith
  have hlog : HasDerivAt (fun x : ℝ => Real.log (1 + x)) (1 / (1 + t)) t := by
    have h := ((hasDerivAt_id t).const_add (1 : ℝ)).log h1t
    simpa [one_div] using h
  have hsum :
      HasDerivAt (fun x : ℝ => ∑ k ∈ Finset.Ico 1 p, (-1 : ℝ) ^ k * x ^ k / k)
        (∑ k ∈ Finset.Ico 1 p, (-1 : ℝ) ^ k * t ^ (k - 1)) t := by
    refine HasDerivAt.fun_sum fun k hk => ?_
    have hk1 : 1 ≤ k := (Finset.mem_Ico.mp hk).1
    have hk_ne : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
    have hpow := (hasDerivAt_pow k t).const_mul ((-1 : ℝ) ^ k / (k : ℝ))
    refine hpow.congr_of_eventuallyEq (Eventually.of_forall fun x => ?_) |>.congr_deriv ?_
    · dsimp only; ring
    · field_simp [hk_ne]
  refine (hlog.add hsum).congr_deriv ?_
  have hsum_eq :
      (∑ k ∈ Finset.Ico 1 p, (-1 : ℝ) ^ k * t ^ (k - 1)) =
        -(∑ j ∈ Finset.range (p - 1), (-t) ^ j) := by
    rw [Finset.sum_Ico_eq_sum_range, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Nat.add_comm 1 j, Nat.add_sub_cancel, pow_succ', neg_pow t j]
    ring
  rw [hsum_eq]
  have hgeom : (1 + t) * (∑ j ∈ Finset.range (p - 1), (-t) ^ j) = 1 - (-t) ^ (p - 1) := by
    have hg := geom_sum_mul_neg (-t) (p - 1)
    rw [show 1 - -t = 1 + t by ring] at hg
    linarith [hg]
  field_simp [h1t]
  linarith [hgeom]

/--
**Sharp Power-Law Bound for `weierstrassLogFactor`:**
For any `p ≥ 1` and `|u| ≤ r < 1`,
`|weierstrassLogFactor p u| ≤ |u| ^ p / (p * (1 - r))`.
-/
theorem weierstrassLogFactor_bound {p : ℕ} (hp : 1 ≤ p) {u r : ℝ}
    (hu : |u| ≤ r) (hr : r < 1) :
    |weierstrassLogFactor p u| ≤ |u| ^ p / ((p : ℝ) * (1 - r)) := by
  have hr1_pos : 0 < 1 - r := sub_pos.mpr hr
  have hp_pos : (0 : ℝ) < p := Nat.cast_pos.mpr (by omega)
  have hderiv :
      ∀ t ∈ Set.uIcc (0 : ℝ) u,
        HasDerivAt (weierstrassLogFactor p) ((-t) ^ (p - 1) / (1 + t)) t := by
    intro t ht
    have htu : |t| ≤ |u| := by
      rcases Set.mem_uIcc.mp ht with ⟨ht0, htu⟩ | ⟨htu, ht0⟩
      · rw [abs_of_nonneg ht0, abs_of_nonneg (ht0.trans htu)]
        exact htu
      · rw [abs_of_nonpos ht0, abs_of_nonpos (htu.trans ht0)]
        linarith
    have htr : |t| ≤ r := htu.trans hu
    have ht_neg1 : -1 < t := by linarith [(abs_le.mp htr).1, hr]
    exact hasDerivAt_weierstrassLogFactor p ht_neg1
  have hcont :
      ContinuousOn (fun t : ℝ => (-t) ^ (p - 1) / (1 + t)) (Set.uIcc (0 : ℝ) u) := by
    refine ContinuousOn.div ((continuous_neg.pow (p - 1)).continuousOn)
      (continuous_const.add continuous_id).continuousOn fun t ht => ?_
    have htu : |t| ≤ |u| := by
      rcases Set.mem_uIcc.mp ht with ⟨ht0, htu⟩ | ⟨htu, ht0⟩
      · rw [abs_of_nonneg ht0, abs_of_nonneg (ht0.trans htu)]
        exact htu
      · rw [abs_of_nonpos ht0, abs_of_nonpos (htu.trans ht0)]
        linarith
    have ht_neg1 : -1 < t := by linarith [(abs_le.mp (htu.trans hu)).1, hr]
    linarith
  have hi :
      IntervalIntegrable (fun t : ℝ => (-t) ^ (p - 1) / (1 + t)) MeasureTheory.volume 0 u :=
    hcont.intervalIntegrable
  have hint :
      weierstrassLogFactor p u = ∫ t in (0 : ℝ)..u, (-t) ^ (p - 1) / (1 + t) := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hi, weierstrassLogFactor_zero,
      sub_zero]
  rw [hint]
  by_cases hu0 : 0 ≤ u
  · have h_abs :
        |∫ t in (0 : ℝ)..u, (-t) ^ (p - 1) / (1 + t)| ≤
          ∫ t in (0 : ℝ)..u, |(-t) ^ (p - 1) / (1 + t)| :=
      intervalIntegral.abs_integral_le_integral_abs hu0
    have hmono :
        ∫ t in (0 : ℝ)..u, |(-t) ^ (p - 1) / (1 + t)| ≤
          ∫ t in (0 : ℝ)..u, t ^ (p - 1) / (1 - r) := by
      refine intervalIntegral.integral_mono_on hu0 hi.abs
        (((continuous_id.pow (p - 1)).div_const (1 - r)).intervalIntegrable 0 u) fun t ht => ?_
      have htu : t ≤ r := ht.2.trans (by rwa [abs_of_nonneg hu0] at hu)
      have h1t_pos : 0 < 1 + t := by linarith [ht.1]
      have h1t_ge : 1 - r ≤ 1 + t := by linarith [ht.1]
      rw [abs_div, abs_pow, abs_neg, abs_of_nonneg ht.1, abs_of_pos h1t_pos]
      exact div_le_div_of_nonneg_left (pow_nonneg ht.1 (p - 1)) hr1_pos h1t_ge
    have hrhs :
        ∫ t in (0 : ℝ)..u, t ^ (p - 1) / (1 - r) = |u| ^ p / ((p : ℝ) * (1 - r)) := by
      rw [intervalIntegral.integral_div, integral_pow]
      have h0 : (0 : ℝ) ^ ((p - 1) + 1) = 0 := zero_pow (by omega)
      have hp_eq : ((p - 1 : ℕ) : ℝ) + 1 = (p : ℝ) := by
        rw [Nat.cast_sub hp, Nat.cast_one]
        ring
      rw [h0, sub_zero, Nat.sub_add_cancel hp, abs_of_nonneg hu0, hp_eq]
      have hp_ne : (p : ℝ) ≠ 0 := hp_pos.ne'
      field_simp [hp_ne, hr1_pos.ne']
    exact h_abs.trans (hmono.trans_eq hrhs)
  · have hu_neg : u < 0 := lt_of_not_ge hu0
    have hsymm :
        (∫ t in (0 : ℝ)..u, (-t) ^ (p - 1) / (1 + t)) =
          -(∫ t in u..(0 : ℝ), (-t) ^ (p - 1) / (1 + t)) :=
      intervalIntegral.integral_symm u 0
    rw [hsymm, abs_neg]
    have h_abs :
        |∫ t in u..(0 : ℝ), (-t) ^ (p - 1) / (1 + t)| ≤
          ∫ t in u..(0 : ℝ), |(-t) ^ (p - 1) / (1 + t)| :=
      intervalIntegral.abs_integral_le_integral_abs hu_neg.le
    have hi_rev :
        IntervalIntegrable (fun t : ℝ => (-t) ^ (p - 1) / (1 + t)) MeasureTheory.volume u 0 :=
      hi.symm
    have hmono :
        ∫ t in u..(0 : ℝ), |(-t) ^ (p - 1) / (1 + t)| ≤
          ∫ t in u..(0 : ℝ), (-t) ^ (p - 1) / (1 - r) := by
      refine intervalIntegral.integral_mono_on hu_neg.le hi_rev.abs
        (((continuous_neg.pow (p - 1)).div_const (1 - r)).intervalIntegrable u 0) fun t ht => ?_
      have hnt_nn : 0 ≤ -t := by linarith [ht.2]
      have hnu_le_r : -u ≤ r := by rwa [abs_of_neg hu_neg] at hu
      have h1t_ge : 1 - r ≤ 1 + t := by linarith [ht.1, hnu_le_r]
      have h1t_pos : 0 < 1 + t := lt_of_lt_of_le hr1_pos h1t_ge
      rw [abs_div, abs_pow, abs_of_nonneg hnt_nn, abs_of_pos h1t_pos]
      exact div_le_div_of_nonneg_left (pow_nonneg hnt_nn (p - 1)) hr1_pos h1t_ge
    have hrhs :
        ∫ t in u..(0 : ℝ), (-t) ^ (p - 1) / (1 - r) = |u| ^ p / ((p : ℝ) * (1 - r)) := by
      have hcomp :=
        intervalIntegral.integral_comp_neg (a := u) (b := (0 : ℝ))
          (f := fun s : ℝ => s ^ (p - 1) / (1 - r))
      have hcomp' :
          ∫ t in u..(0 : ℝ), (-t) ^ (p - 1) / (1 - r) =
            ∫ s in (0 : ℝ)..(-u), s ^ (p - 1) / (1 - r) := by
        simpa [neg_zero] using hcomp
      rw [hcomp', intervalIntegral.integral_div, integral_pow]
      have h0 : (0 : ℝ) ^ ((p - 1) + 1) = 0 := zero_pow (by omega)
      have hp_eq : ((p - 1 : ℕ) : ℝ) + 1 = (p : ℝ) := by
        rw [Nat.cast_sub hp, Nat.cast_one]
        ring
      rw [h0, sub_zero, Nat.sub_add_cancel hp, abs_of_neg hu_neg, hp_eq]
      have hp_ne : (p : ℝ) ≠ 0 := hp_pos.ne'
      field_simp [hp_ne, hr1_pos.ne']
    exact h_abs.trans (hmono.trans_eq hrhs)

/-- Summability of `weierstrassLogFactor p (lam n)` for `lam ∈ ℓ^p(ℕ)` with `|lam n| ≤ r < 1`. -/
theorem weierstrassLogFactor_summable {p : ℕ} (hp : 1 ≤ p) (lam : ℕ → ℝ) {r : ℝ}
    (hr : r < 1) (hlam : ∀ n : ℕ, |lam n| ≤ r)
    (hLp : Summable (fun n : ℕ => |lam n| ^ p)) :
    Summable (fun n : ℕ => weierstrassLogFactor p (lam n)) := by
  let C : ℝ := ((p : ℝ) * (1 - r))⁻¹
  refine Summable.of_norm_bounded (hLp.mul_left C) fun n => ?_
  rw [Real.norm_eq_abs]
  have hb := weierstrassLogFactor_bound hp (hlam n) hr
  have hC : C * |lam n| ^ p = |lam n| ^ p / ((p : ℝ) * (1 - r)) := by
    dsimp [C]
    ring
  linarith [hb, hC]

/-- Monotonicity of `ℓ^p` summability under contraction `|lam n| ≤ r < 1`. -/
theorem lp_summable_le {lam : ℕ → ℝ} {r : ℝ} (hr : r < 1) (hlam : ∀ n : ℕ, |lam n| ≤ r)
    {p q : ℕ} (hpq : p ≤ q) (hLp : Summable (fun n : ℕ => |lam n| ^ p)) :
    Summable (fun n : ℕ => |lam n| ^ q) :=
  SchattenKonigDeterminant.schatten_even_summable_implies_odd_summable lam
    ((abs_nonneg (lam 0)).trans (hlam 0)) hr hlam hpq hLp

theorem fredholmDetP_pos (p : ℕ) (lam : ℕ → ℝ) : 0 < fredholmDetP p lam :=
  Real.exp_pos _

@[simp]
theorem fredholmDetP_zero (p : ℕ) : fredholmDetP p (fun _ => 0) = 1 := by
  unfold fredholmDetP
  simp [weierstrassLogFactor_zero]

/-- Infinite-product `HasProd` convergence `∏_n E_p(λ_n) = det_p(I + Λ)`. -/
theorem fredholmDetP_hasProd {p : ℕ} (hp : 1 ≤ p) (lam : ℕ → ℝ) {r : ℝ}
    (hr : r < 1) (hlam : ∀ n : ℕ, |lam n| ≤ r)
    (hLp : Summable (fun n : ℕ => |lam n| ^ p)) :
    HasProd (fun n : ℕ => weierstrassFactor p (lam n)) (fredholmDetP p lam) := by
  have hsum := weierstrassLogFactor_summable hp lam hr hlam hLp
  have hprod := hsum.hasSum.rexp
  unfold fredholmDetP
  refine hprod.congr_fun fun n => ?_
  have hn_gt : -1 < lam n := by linarith [(abs_le.mp (hlam n)).1, hr]
  exact (exp_weierstrassLogFactor hn_gt).symm

/-- Sequential partial-product convergence `∏_{n < N} E_p(λ_n) → det_p(I + Λ)`. -/
theorem fredholmDetP_tendsto_prod_nat {p : ℕ} (hp : 1 ≤ p) (lam : ℕ → ℝ) {r : ℝ}
    (hr : r < 1) (hlam : ∀ n : ℕ, |lam n| ≤ r)
    (hLp : Summable (fun n : ℕ => |lam n| ^ p)) :
    Tendsto (fun N : ℕ => ∏ n ∈ Finset.range N, weierstrassFactor p (lam n))
      atTop (𝓝 (fredholmDetP p lam)) :=
  (fredholmDetP_hasProd hp lam hr hlam hLp).tendsto_prod_nat

/-- Exact `tprod` equality `∏' n, E_p(λ_n) = det_p(I + Λ)`. -/
theorem fredholmDetP_eq_tprod {p : ℕ} (hp : 1 ≤ p) (lam : ℕ → ℝ) {r : ℝ}
    (hr : r < 1) (hlam : ∀ n : ℕ, |lam n| ≤ r)
    (hLp : Summable (fun n : ℕ => |lam n| ^ p)) :
    (∏' n : ℕ, weierstrassFactor p (lam n)) = fredholmDetP p lam :=
  (fredholmDetP_hasProd hp lam hr hlam hLp).tprod_eq

/-- Finite-rank reduction: if `λ_n = 0` for `n ≥ N`, `det_p(I + Λ)` collapses to a finite product. -/
theorem fredholmDetP_finite_support {p N : ℕ} (lam : ℕ → ℝ)
    (hsupp : ∀ n : ℕ, N ≤ n → lam n = 0)
    (hgt : ∀ n ∈ Finset.range N, -1 < lam n) :
    fredholmDetP p lam = ∏ n ∈ Finset.range N, weierstrassFactor p (lam n) := by
  unfold fredholmDetP
  rw [tsum_eq_sum (s := Finset.range N) (fun n hn => by
    rw [Finset.mem_range, not_lt] at hn
    rw [hsupp n hn, weierstrassLogFactor_zero])]
  rw [Real.exp_sum]
  exact Finset.prod_congr rfl fun n hn => exp_weierstrassLogFactor (hgt n hn)

/-- General ratio identity `det_p(I + A) / det_p(I + B)` and infinite-product ratio `HasProd`. -/
theorem fredholmDetP_div_eq_exp (p : ℕ) (a b : ℕ → ℝ)
    (ha : Summable (fun n : ℕ => weierstrassLogFactor p (a n)))
    (hb : Summable (fun n : ℕ => weierstrassLogFactor p (b n))) :
    fredholmDetP p a / fredholmDetP p b =
      Real.exp (∑' n : ℕ, (weierstrassLogFactor p (a n) - weierstrassLogFactor p (b n))) := by
  unfold fredholmDetP
  rw [← Real.exp_sub, ha.tsum_sub hb]

theorem fredholmDetP_div_hasProd {p : ℕ} (hp : 1 ≤ p) (a b : ℕ → ℝ) {r : ℝ}
    (hr : r < 1) (ha_bnd : ∀ n : ℕ, |a n| ≤ r) (hb_bnd : ∀ n : ℕ, |b n| ≤ r)
    (ha_lp : Summable (fun n : ℕ => |a n| ^ p))
    (hb_lp : Summable (fun n : ℕ => |b n| ^ p)) :
    HasProd (fun n : ℕ => weierstrassFactor p (a n) / weierstrassFactor p (b n))
      (fredholmDetP p a / fredholmDetP p b) := by
  have ha_sum := weierstrassLogFactor_summable hp a hr ha_bnd ha_lp
  have hb_sum := weierstrassLogFactor_summable hp b hr hb_bnd hb_lp
  have hdiff : HasSum (fun n : ℕ => weierstrassLogFactor p (a n) - weierstrassLogFactor p (b n))
      ((∑' n, weierstrassLogFactor p (a n)) - ∑' n, weierstrassLogFactor p (b n)) :=
    ha_sum.hasSum.sub hb_sum.hasSum
  have hprod := hdiff.rexp
  rw [Real.exp_sub] at hprod
  refine hprod.congr_fun fun n => ?_
  have han : -1 < a n := by linarith [(abs_le.mp (ha_bnd n)).1, hr]
  have hbn : -1 < b n := by linarith [(abs_le.mp (hb_bnd n)).1, hr]
  change weierstrassFactor p (a n) / weierstrassFactor p (b n) =
    Real.exp (weierstrassLogFactor p (a n) - weierstrassLogFactor p (b n))
  rw [Real.exp_sub, exp_weierstrassLogFactor han, exp_weierstrassLogFactor hbn]

/-- Exact bridge to `SchattenKonigDeterminant`: `det_{2m}(I+Λ)/det_{2m}(I-Λ) = det_{2m+1}(I+Λ)/det_{2m+1}(I-Λ)`. -/
theorem fredholmDetP_symm_ratio_eq_weierstrassOdd {m : ℕ} (hm : 1 ≤ m) (lam : ℕ → ℝ) {r : ℝ}
    (hr : r < 1) (hlam : ∀ n : ℕ, |lam n| ≤ r)
    (hLp : Summable (fun n : ℕ => |lam n| ^ (2 * m))) :
    fredholmDetP (2 * m) lam / fredholmDetP (2 * m) (-lam) =
        Real.exp (∑' n : ℕ, SchattenKonigDeterminant.weierstrassOddLogRemainder m (lam n)) ∧
      fredholmDetP (2 * m + 1) lam / fredholmDetP (2 * m + 1) (-lam) =
        fredholmDetP (2 * m) lam / fredholmDetP (2 * m) (-lam) := by
  have hneg_bnd : ∀ n : ℕ, |(-lam) n| ≤ r := fun n => by
    change |-lam n| ≤ r
    rw [abs_neg]
    exact hlam n
  have hneg_lp2m : Summable (fun n : ℕ => |(-lam) n| ^ (2 * m)) := by
    simpa [abs_neg] using hLp
  have hLp2m1 : Summable (fun n : ℕ => |lam n| ^ (2 * m + 1)) :=
    lp_summable_le hr hlam (by omega) hLp
  have hneg_lp2m1 : Summable (fun n : ℕ => |(-lam) n| ^ (2 * m + 1)) := by
    simpa [abs_neg] using hLp2m1
  have hs1 := weierstrassLogFactor_summable (by omega) lam hr hlam hLp
  have hs2 := weierstrassLogFactor_summable (by omega) (-lam) hr hneg_bnd hneg_lp2m
  have hs3 := weierstrassLogFactor_summable (by omega) lam hr hlam hLp2m1
  have hs4 := weierstrassLogFactor_summable (by omega) (-lam) hr hneg_bnd hneg_lp2m1
  have hpt_even : ∀ n : ℕ,
      weierstrassLogFactor (2 * m) (lam n) - weierstrassLogFactor (2 * m) ((-lam) n) =
        SchattenKonigDeterminant.weierstrassOddLogRemainder m (lam n) := by
    intro n
    have hlt : |lam n| < 1 := lt_of_le_of_lt (hlam n) hr
    have hneg_eq : (-lam) n = -lam n := rfl
    rw [hneg_eq]
    simpa [weierstrassLogFactor_eq_konig, sub_eq_add_neg] using
      SchattenKonigDeterminant.konig_log_ratio_eq_weierstrass m hlt
  have hpt_odd : ∀ n : ℕ,
      weierstrassLogFactor (2 * m + 1) (lam n) - weierstrassLogFactor (2 * m + 1) ((-lam) n) =
        weierstrassLogFactor (2 * m) (lam n) - weierstrassLogFactor (2 * m) ((-lam) n) := by
    intro n
    have hneg_eq : (-lam) n = -lam n := rfl
    rw [hneg_eq]
    simpa [weierstrassLogFactor_eq_konig, sub_eq_add_neg] using
      SchattenKonigDeterminant.konig_ratio_even_counterterms_cancel m (lam n)
  rw [fredholmDetP_div_eq_exp (2 * m) lam (-lam) hs1 hs2,
    fredholmDetP_div_eq_exp (2 * m + 1) lam (-lam) hs3 hs4]
  constructor
  · exact congrArg Real.exp (tsum_congr hpt_even)
  · exact congrArg Real.exp (tsum_congr hpt_odd)

/-- Paired determinant product identity `det_{2m}(I + Λ) * det_{2m}(I - Λ) = det_m(I - Λ²)`. -/
theorem fredholmDetP_symm_mul_even {m : ℕ} (hm : 1 ≤ m) (lam : ℕ → ℝ) {r : ℝ}
    (hr : r < 1) (hlam : ∀ n : ℕ, |lam n| ≤ r)
    (hLp : Summable (fun n : ℕ => |lam n| ^ (2 * m))) :
    fredholmDetP (2 * m) lam * fredholmDetP (2 * m) (-lam) =
      fredholmDetP m (fun n => -(lam n ^ 2)) := by
  have hneg_bnd : ∀ n : ℕ, |(-lam) n| ≤ r := fun n => by
    change |-lam n| ≤ r
    rw [abs_neg]
    exact hlam n
  have hneg_lp : Summable (fun n : ℕ => |(-lam) n| ^ (2 * m)) := by
    simpa [abs_neg] using hLp
  have hs1 := weierstrassLogFactor_summable (by omega) lam hr hlam hLp
  have hs2 := weierstrassLogFactor_summable (by omega) (-lam) hr hneg_bnd hneg_lp
  have hpt : ∀ n : ℕ,
      weierstrassLogFactor (2 * m) (lam n) + weierstrassLogFactor (2 * m) ((-lam) n) =
        weierstrassLogFactor m (-(lam n ^ 2)) := by
    intro n
    have hn : |lam n| < 1 := lt_of_le_of_lt (hlam n) hr
    have h1p : (1 + lam n) ≠ 0 := by linarith [(abs_lt.mp hn).1]
    have h1m : (1 + -lam n) ≠ 0 := by linarith [(abs_lt.mp hn).2]
    have hneg_eq : (-lam) n = -lam n := rfl
    rw [hneg_eq]
    unfold weierstrassLogFactor
    have hlog : Real.log (1 + lam n) + Real.log (1 + -lam n) = Real.log (1 + -(lam n ^ 2)) := by
      rw [← Real.log_mul h1p h1m]
      congr 1
      ring
    have hsum :
        (∑ k ∈ Finset.Ico 1 (2 * m), (-1 : ℝ) ^ k * lam n ^ k / k) +
            (∑ k ∈ Finset.Ico 1 (2 * m), (-1 : ℝ) ^ k * (-lam n) ^ k / k) =
          ∑ k ∈ Finset.Ico 1 m, (-1 : ℝ) ^ k * (-(lam n ^ 2)) ^ k / k := by
      rw [← Finset.sum_add_distrib]
      have hterm :
          ∀ k : ℕ,
            (-1 : ℝ) ^ k * lam n ^ k / k + (-1 : ℝ) ^ k * (-lam n) ^ k / k =
              if Even k then (2 : ℝ) * (lam n ^ k / k) else 0 := by
        intro k
        rcases Nat.even_or_odd k with ⟨j, rfl⟩ | ⟨j, rfl⟩
        · simp only [Even.add_self, ↓reduceIte]
          rw [Even.neg_pow ⟨j, rfl⟩, Even.neg_pow ⟨j, rfl⟩]
          ring
        · have hodd : ¬ Even (2 * j + 1) := Nat.not_even_iff_odd.mpr ⟨j, rfl⟩
          simp only [hodd, ↓reduceIte]
          rw [Odd.neg_pow ⟨j, rfl⟩, Odd.neg_pow ⟨j, rfl⟩]
          ring
      simp_rw [hterm]
      have hs :
          (∑ k ∈ Finset.Ico 1 (2 * m), if Even k then (2 : ℝ) * (lam n ^ k / k) else 0) =
            ∑ j ∈ Finset.Ico 1 m, (2 : ℝ) * (lam n ^ (2 * j) / ((2 * j : ℕ) : ℝ)) := by
        clear hlog h1p h1m hn hs1 hs2 hneg_lp hneg_bnd hLp hlam hr
        induction m, hm using Nat.le_induction with
        | base => simp
        | succ k hk ih =>
          rw [show 2 * (k + 1) = (2 * k + 1) + 1 by omega]
          rw [Finset.sum_Ico_succ_top (by omega : 1 ≤ 2 * k + 1)]
          rw [Finset.sum_Ico_succ_top (by omega : 1 ≤ 2 * k)]
          rw [Finset.sum_Ico_succ_top hk]
          have hodd : ¬ Even (2 * k + 1) := Nat.not_even_iff_odd.mpr ⟨k, rfl⟩
          have hev : Even (2 * k) := ⟨k, two_mul k⟩
          simp only [hodd, hev, ↓reduceIte, add_zero]
          rw [ih]
      rw [hs]
      refine Finset.sum_congr rfl fun j hj => ?_
      have hj1 : 1 ≤ j := (Finset.mem_Ico.mp hj).1
      have hj_ne : (j : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
      have hpow : (-(lam n ^ 2)) ^ j = (-1 : ℝ) ^ j * lam n ^ (2 * j) := by
        rw [neg_eq_neg_one_mul, mul_pow, pow_mul]
      rw [hpow]
      have hneg1 :
          (-1 : ℝ) ^ j * ((-1 : ℝ) ^ j * lam n ^ (2 * j)) =
            ((-1 : ℝ) ^ j) ^ 2 * lam n ^ (2 * j) := by ring
      rw [mul_div_assoc', hneg1, ← pow_mul, mul_comm j 2, Even.neg_pow ⟨j, two_mul j⟩ (1 : ℝ),
        one_pow, one_mul]
      push_cast
      field_simp [hj_ne]
    linarith [hlog, hsum]
  unfold fredholmDetP
  rw [← Real.exp_add, ← hs1.tsum_add hs2]
  exact congrArg Real.exp (tsum_congr hpt)

/-- Regularization-order stepping identity `det_{p+1}(I + Λ) = det_p(I + Λ) * exp((-1)^p / p * Tr(Λ^p))`. -/
theorem fredholmDetP_succ_eq {p : ℕ} (hp : 1 ≤ p) (lam : ℕ → ℝ) {r : ℝ}
    (hr : r < 1) (hlam : ∀ n : ℕ, |lam n| ≤ r)
    (hLp : Summable (fun n : ℕ => |lam n| ^ p)) :
    fredholmDetP (p + 1) lam =
      fredholmDetP p lam * Real.exp (((-1 : ℝ) ^ p / p) * ∑' n : ℕ, lam n ^ p) := by
  have hs_p := weierstrassLogFactor_summable hp lam hr hlam hLp
  have hpow : Summable (fun n : ℕ => lam n ^ p) :=
    Summable.of_norm_bounded hLp fun n => by rw [Real.norm_eq_abs, abs_pow]
  have hterm : Summable (fun n : ℕ => (-1 : ℝ) ^ p * lam n ^ p / p) := by
    have h := hpow.mul_left ((-1 : ℝ) ^ p / p)
    refine h.congr fun n => ?_
    ring
  have hpt : ∀ n : ℕ,
      weierstrassLogFactor (p + 1) (lam n) =
        weierstrassLogFactor p (lam n) + (-1 : ℝ) ^ p * lam n ^ p / p :=
    fun n => weierstrassLogFactor_succ p (lam n) hp
  unfold fredholmDetP
  rw [← Real.exp_add, tsum_congr hpt, hs_p.tsum_add hterm, ← tsum_mul_left]
  congr 2
  refine tsum_congr fun n => ?_
  ring

/-- Inverse of `fredholmDetP p lam` via negated log-series. -/
theorem fredholmDetP_inv_eq_exp (p : ℕ) (lam : ℕ → ℝ) :
    (fredholmDetP p lam)⁻¹ = Real.exp (∑' n : ℕ, -weierstrassLogFactor p (lam n)) := by
  unfold fredholmDetP
  rw [← Real.exp_neg, tsum_neg]

/--
**Trace-Class (`p = 1`) Exact Inversion Identity `det_1((I + Λ)⁻¹) = (det_1(I + Λ))⁻¹`:**
With `μ_n = -λ_n / (1 + λ_n)` (`1 + μ_n = (1 + λ_n)⁻¹`), `μ ∈ ℓ¹(ℕ)` and
`det_1(I + Λ) * det_1(I + M) = 1`.
-/
theorem fredholmDet1_inverse_identity (lam : ℕ → ℝ) {r : ℝ}
    (hr : r < 1) (hlam : ∀ n : ℕ, |lam n| ≤ r)
    (hL1 : Summable (fun n : ℕ => |lam n| ^ 1)) :
    let mu : ℕ → ℝ := fun n => -lam n / (1 + lam n)
    Summable (fun n : ℕ => |mu n| ^ 1) ∧
      Summable (fun n : ℕ => weierstrassLogFactor 1 (mu n)) ∧
      fredholmDetP 1 lam * fredholmDetP 1 mu = 1 ∧
      fredholmDetP 1 mu = (fredholmDetP 1 lam)⁻¹ := by
  intro mu
  have hr_nn : 0 ≤ r := (abs_nonneg (lam 0)).trans (hlam 0)
  have hr1_pos : 0 < 1 - r := sub_pos.mpr hr
  have hmu_bnd : ∀ n : ℕ, |mu n| ≤ (1 - r)⁻¹ * |lam n| ^ 1 := by
    intro n
    have h1n_ge : 1 - r ≤ 1 + lam n := by linarith [(abs_le.mp (hlam n)).1]
    have h1n_pos : 0 < 1 + lam n := lt_of_lt_of_le hr1_pos h1n_ge
    dsimp [mu]
    rw [abs_div, abs_neg, abs_of_pos h1n_pos, pow_one, mul_comm, ← div_eq_mul_inv]
    exact div_le_div_of_nonneg_left (abs_nonneg _) hr1_pos h1n_ge
  have hmu_L1 : Summable (fun n : ℕ => |mu n| ^ 1) := by
    refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_)
      (hL1.mul_left (1 - r)⁻¹)
    simpa only [pow_one] using hmu_bnd n
  have hlog_eq : ∀ n : ℕ, weierstrassLogFactor 1 (mu n) = -weierstrassLogFactor 1 (lam n) := by
    intro n
    have h1n_pos : 0 < 1 + lam n := by linarith [(abs_le.mp (hlam n)).1, hr]
    have h1mu : 1 + mu n = (1 + lam n)⁻¹ := by
      dsimp [mu]
      field_simp [h1n_pos.ne']
      ring
    unfold weierstrassLogFactor
    simp [h1mu, Real.log_inv]
  have hlam_sum : Summable (fun n : ℕ => weierstrassLogFactor 1 (lam n)) :=
    weierstrassLogFactor_summable le_rfl lam hr hlam hL1
  have hmu_sum : Summable (fun n : ℕ => weierstrassLogFactor 1 (mu n)) := by
    simpa only [hlog_eq] using hlam_sum.neg
  have hmul : fredholmDetP 1 lam * fredholmDetP 1 mu = 1 := by
    unfold fredholmDetP
    rw [← Real.exp_add, tsum_congr hlog_eq, tsum_neg, add_neg_cancel, Real.exp_zero]
  have hinv : fredholmDetP 1 mu = (fredholmDetP 1 lam)⁻¹ := by
    have hpos := fredholmDetP_pos 1 lam
    field_simp [hpos.ne']
    linarith [hmul]
  exact ⟨hmu_L1, hmu_sum, hmul, hinv⟩

/--
**General `ℓ^p(ℕ)` Relative Multiplicative / Counterterm Identity:**
If `a, b ∈ ℓ^p(ℕ)` (`|a n| ≤ r < 1`, `|b n| ≤ r < 1`) and `c n := a n + b n + a n * b n`
satisfies `|c n| ≤ r' < 1`, then `c ∈ ℓ^p(ℕ)` (`(1 + c n) = (1 + a n)(1 + b n)`) and
`det_p(I + C) / (det_p(I + A) * det_p(I + B)) = exp(∑' n, (K_p(c n) - K_p(a n) - K_p(b n)))`.
-/
theorem fredholmDetP_mul_relative_identity {p : ℕ} (hp : 1 ≤ p) (a b : ℕ → ℝ)
    {r r' : ℝ} (hr : r < 1) (hr' : r' < 1)
    (ha_bnd : ∀ n : ℕ, |a n| ≤ r) (hb_bnd : ∀ n : ℕ, |b n| ≤ r)
    (ha_lp : Summable (fun n : ℕ => |a n| ^ p))
    (hb_lp : Summable (fun n : ℕ => |b n| ^ p))
    (hc_bnd : ∀ n : ℕ, |a n + b n + a n * b n| ≤ r') :
    let c : ℕ → ℝ := fun n => a n + b n + a n * b n
    Summable (fun n : ℕ => |c n| ^ p) ∧
      fredholmDetP p c / (fredholmDetP p a * fredholmDetP p b) =
        Real.exp (∑' n : ℕ,
          (SchattenKonigDeterminant.konigLogCounterterm p (c n) -
            SchattenKonigDeterminant.konigLogCounterterm p (a n) -
            SchattenKonigDeterminant.konigLogCounterterm p (b n))) := by
  intro c
  have hr_nn : 0 ≤ r := (abs_nonneg (a 0)).trans (ha_bnd 0)
  have hc_le : ∀ n : ℕ, |c n| ^ p ≤ (2 : ℝ) ^ p * (2 ^ p * (|a n| ^ p + |b n| ^ p)) := by
    intro n
    have h1 : |c n| ≤ 2 * (|a n| + |b n|) := by
      dsimp [c]
      have hmul : |a n * b n| ≤ |a n| := by
        rw [abs_mul]
        exact mul_le_of_le_one_right (abs_nonneg _) ((hb_bnd n).trans hr.le)
      calc
        |a n + b n + a n * b n|
            ≤ |a n + b n| + |a n * b n| := abs_add_le _ _
        _ ≤ (|a n| + |b n|) + |a n| := add_le_add (abs_add_le _ _) hmul
        _ ≤ 2 * (|a n| + |b n|) := by linarith [abs_nonneg (b n)]
    have h2 : (|a n| + |b n|) ^ p ≤ 2 ^ p * (|a n| ^ p + |b n| ^ p) := by
      have hmax : |a n| + |b n| ≤ 2 * max |a n| |b n| := by
        linarith [le_max_left |a n| |b n|, le_max_right |a n| |b n|]
      have hp1 := pow_le_pow_left₀ (by positivity) hmax p
      rw [mul_pow] at hp1
      have hp2 : (max |a n| |b n|) ^ p ≤ |a n| ^ p + |b n| ^ p := by
        rcases le_total |a n| |b n| with h | h
        · rw [max_eq_right h]
          linarith [pow_nonneg (abs_nonneg (a n)) p]
        · rw [max_eq_left h]
          linarith [pow_nonneg (abs_nonneg (b n)) p]
      exact hp1.trans (mul_le_mul_of_nonneg_left hp2 (by positivity))
    calc
      |c n| ^ p ≤ (2 * (|a n| + |b n|)) ^ p := pow_le_pow_left₀ (abs_nonneg _) h1 p
      _ = 2 ^ p * (|a n| + |b n|) ^ p := mul_pow 2 _ p
      _ ≤ 2 ^ p * (2 ^ p * (|a n| ^ p + |b n| ^ p)) := mul_le_mul_of_nonneg_left h2 (by positivity)
  have hc_lp : Summable (fun n : ℕ => |c n| ^ p) :=
    Summable.of_nonneg_of_le (fun n => by positivity) hc_le
      (((ha_lp.add hb_lp).mul_left (2 ^ p)).mul_left (2 ^ p))
  have ha_sum := weierstrassLogFactor_summable hp a hr ha_bnd ha_lp
  have hb_sum := weierstrassLogFactor_summable hp b hr hb_bnd hb_lp
  have hc_sum := weierstrassLogFactor_summable hp c hr' hc_bnd hc_lp
  have hpt : ∀ n : ℕ,
      weierstrassLogFactor p (c n) -
          (weierstrassLogFactor p (a n) + weierstrassLogFactor p (b n)) =
        SchattenKonigDeterminant.konigLogCounterterm p (c n) -
          SchattenKonigDeterminant.konigLogCounterterm p (a n) -
          SchattenKonigDeterminant.konigLogCounterterm p (b n) := by
    intro n
    have han_pos : 0 < 1 + a n := by linarith [(abs_le.mp (ha_bnd n)).1, hr]
    have hbn_pos : 0 < 1 + b n := by linarith [(abs_le.mp (hb_bnd n)).1, hr]
    have hcn_eq : 1 + c n = (1 + a n) * (1 + b n) := by
      dsimp [c]
      ring
    rw [weierstrassLogFactor_eq_konig, weierstrassLogFactor_eq_konig, weierstrassLogFactor_eq_konig,
      hcn_eq, Real.log_mul han_pos.ne' hbn_pos.ne']
    ring
  refine ⟨hc_lp, ?_⟩
  unfold fredholmDetP
  rw [← Real.exp_add, ← Real.exp_sub, ← ha_sum.tsum_add hb_sum, ← hc_sum.tsum_sub (ha_sum.add hb_sum)]
  exact congrArg Real.exp (tsum_congr hpt)

/--
**General `ℓ^p(ℕ)` Inversion Identity `(I + Λ)⁻¹ = I + M` for `|λ_n| ≤ r < 1/2`:**
When `r < 1/2`, `μ_n = -λ_n / (1 + λ_n)` satisfies `|μ_n| ≤ r / (1 - r) < 1`, `μ ∈ ℓ^p(ℕ)`,
and `det_p(I + Λ) * det_p(I + M) = exp(∑' n, (K_p(λ_n) + K_p(μ_n)))`.
-/
theorem fredholmDetP_inverse_counterterm_identity {p : ℕ} (hp : 1 ≤ p) (lam : ℕ → ℝ) {r : ℝ}
    (hr : r < 1 / 2) (hlam : ∀ n : ℕ, |lam n| ≤ r)
    (hLp : Summable (fun n : ℕ => |lam n| ^ p)) :
    let mu : ℕ → ℝ := fun n => -lam n / (1 + lam n)
    Summable (fun n : ℕ => |mu n| ^ p) ∧
      Summable (fun n : ℕ => weierstrassLogFactor p (mu n)) ∧
      fredholmDetP p lam * fredholmDetP p mu =
        Real.exp (∑' n : ℕ,
          (SchattenKonigDeterminant.konigLogCounterterm p (lam n) +
            SchattenKonigDeterminant.konigLogCounterterm p (mu n))) := by
  intro mu
  have hr_nn : 0 ≤ r := (abs_nonneg (lam 0)).trans (hlam 0)
  have hr1_pos : 0 < 1 - r := by linarith
  have hr_lt1 : r < 1 := by linarith
  let r' : ℝ := r / (1 - r)
  have hr' : r' < 1 := by
    dsimp [r']
    rw [div_lt_one hr1_pos]
    linarith
  have hmu_le : ∀ n : ℕ, |mu n| ≤ (1 - r)⁻¹ * |lam n| := by
    intro n
    have h1n_ge : 1 - r ≤ 1 + lam n := by linarith [(abs_le.mp (hlam n)).1]
    have h1n_pos : 0 < 1 + lam n := lt_of_lt_of_le hr1_pos h1n_ge
    dsimp [mu]
    rw [abs_div, abs_neg, abs_of_pos h1n_pos, mul_comm, ← div_eq_mul_inv]
    exact div_le_div_of_nonneg_left (abs_nonneg _) hr1_pos h1n_ge
  have hmu_bnd : ∀ n : ℕ, |mu n| ≤ r' := fun n => by
    calc
      |mu n| ≤ (1 - r)⁻¹ * |lam n| := hmu_le n
      _ ≤ (1 - r)⁻¹ * r := mul_le_mul_of_nonneg_left (hlam n) (inv_nonneg.mpr hr1_pos.le)
      _ = r' := by dsimp [r']; ring
  have hmu_lp : Summable (fun n : ℕ => |mu n| ^ p) := by
    refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_)
      (hLp.mul_left ((1 - r)⁻¹ ^ p))
    calc
      |mu n| ^ p ≤ ((1 - r)⁻¹ * |lam n|) ^ p := pow_le_pow_left₀ (abs_nonneg _) (hmu_le n) p
      _ = (1 - r)⁻¹ ^ p * |lam n| ^ p := mul_pow _ _ p
  have hlam_sum := weierstrassLogFactor_summable hp lam hr_lt1 hlam hLp
  have hmu_sum := weierstrassLogFactor_summable hp mu hr' hmu_bnd hmu_lp
  have hpt : ∀ n : ℕ,
      weierstrassLogFactor p (lam n) + weierstrassLogFactor p (mu n) =
        SchattenKonigDeterminant.konigLogCounterterm p (lam n) +
          SchattenKonigDeterminant.konigLogCounterterm p (mu n) := by
    intro n
    have h1n_pos : 0 < 1 + lam n := by linarith [(abs_le.mp (hlam n)).1, hr_lt1]
    have h1mu : 1 + mu n = (1 + lam n)⁻¹ := by
      dsimp [mu]
      field_simp [h1n_pos.ne']
      ring
    rw [weierstrassLogFactor_eq_konig, weierstrassLogFactor_eq_konig, h1mu, Real.log_inv]
    ring
  refine ⟨hmu_lp, hmu_sum, ?_⟩
  unfold fredholmDetP
  rw [← Real.exp_add, ← hlam_sum.tsum_add hmu_sum]
  exact congrArg Real.exp (tsum_congr hpt)

end FredholmDeterminantLp

end HilbertPolya.DeBrangesCanonicalFoundation
