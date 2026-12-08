import HilbertPolya.PostGRHSumRuleAndHyperfunction
import Mathlib.NumberTheory.LSeries.RiemannZeta
import Mathlib.NumberTheory.LSeries.DirichletContinuation
import Mathlib.NumberTheory.LSeries.Nonvanishing

/-!
# Upstream `grh-lean` Formal Contract Bridge (`GRHLeanBridge.lean`)

**Direction A (Upstream `grh-lean` Bridge):** Connects the exact `Prop` statement boundary in
`HilbertPolya.Statements` (mirrored token-for-token from `lsernau/grh-lean`'s
`grh-compact/src/Statements.lean`) to Mathlib's `RiemannHypothesis`, `DirichletCharacter.LFunction`,
and our downstream post-GRH closure modules (`GlobalInfiniteHorizon` and
`PostGRHSumRuleAndHyperfunction`), without modifying or importing `sources/grh-lean/`.

## Main Results (16 Zero-`sorry` Theorems)
1. **Exact `RiemannHypothesis` Contract Equivalence:**
   - `riemannHypothesis_eq_statements` (`rfl`)
   - `riemannHypothesis_iff_statements` (`Iff.rfl`)
   - `zeta_zeros_on_line_of_dirichlet_nonvanishing`
   - `riemannHypothesis_of_dirichlet_nonvanishing`
2. **Completed L-Function & Conductor Reduction Bridges:**
   - `dirichletL_zero_iff_completedL_zero_of_re_pos`
   - `dirichletL_zero_implies_primitive_exists`
   - `primitive_dirichlet_zeros_on_line_of_nonvanishing`
   - `dirichlet_zeros_on_line_of_primitive`
   - `dirichlet_zeros_on_line_of_nonvanishing`
   - `dirichlet_nonvanishing_right_of_half_of_zeros_on_line`
   - `dirichlet_nonvanishing_right_of_half_iff_zeros_on_line`
   - `dirichlet_zeros_on_line_iff_primitive`
   - `dirichlet_nonvanishing_right_of_half_iff_primitive`
3. **Chiral Complex Dirichlet & Downstream Hilbert–Pólya Master Closure:**
   - `chiral_dirichlet_nonvanishing_right_of_half_of_primitive`
   - `chiral_suzuki_denom_nonvanishing_closed_uhp_of_grh`
   - `alpoge_grh_master_implies_hilbert_polya_suite`
-/

set_option autoImplicit false

namespace HilbertPolya.GRHLeanBridge

open Complex Real Filter Topology
open scoped InnerProductSpace

/-! ### Part 1: Definitional & Functional-Equation Equivalence for `RiemannHypothesis` -/

section RiemannHypothesisBridge

/-- Mathlib's `RiemannHypothesis` is definitionally equal (`rfl`) to
`HilbertPolya.Statements.RiemannZetaZerosOnLine`. -/
theorem riemannHypothesis_eq_statements :
    RiemannHypothesis = HilbertPolya.Statements.RiemannZetaZerosOnLine :=
  rfl

/-- Logical equivalence between Mathlib's `RiemannHypothesis` and
`HilbertPolya.Statements.RiemannZetaZerosOnLine`. -/
theorem riemannHypothesis_iff_statements :
    RiemannHypothesis ↔ HilbertPolya.Statements.RiemannZetaZerosOnLine :=
  Iff.rfl

/-- Pure-Mathlib reproduction of `grh-lean`'s `New.zeta_zeros_on_line`:
nonvanishing of all Dirichlet L-functions in `Re(s) > 1/2` (away from the principal pole `s = 1`)
implies `HilbertPolya.Statements.RiemannZetaZerosOnLine`. -/
theorem zeta_zeros_on_line_of_dirichlet_nonvanishing
    (h : HilbertPolya.Statements.DirichletLNonvanishingRightOfHalf) :
    HilbertPolya.Statements.RiemannZetaZerosOnLine := by
  intro s hs_zero hs_ntriv hs_ne1
  have hzeta_ne : ∀ w : ℂ, 1 / 2 < w.re → w ≠ 1 → riemannZeta w ≠ 0 := by
    intro w hw hw1
    have hL := h 1 (1 : DirichletCharacter ℂ 1) w hw (Or.inr hw1)
    rw [DirichletCharacter.LFunction_modOne_eq] at hL
    exact hL
  have hs0 : s ≠ 0 := by
    intro h0
    rw [h0, riemannZeta_zero] at hs_zero
    norm_num at hs_zero
  by_contra hs_ne_half
  rcases lt_or_gt_of_ne hs_ne_half with hs_lt | hs_gt
  · have h1s_re : 1 / 2 < (1 - s).re := by
      rw [Complex.sub_re, Complex.one_re]
      linarith
    have h1s_ne1 : 1 - s ≠ 1 := by
      intro h1
      apply hs0
      calc
        s = 1 - (1 - s) := by ring
        _ = 1 - 1 := by rw [h1]
        _ = 0 := by ring
    have h1s_ne0 : 1 - s ≠ 0 := sub_ne_zero.mpr hs_ne1.symm
    have hGamma : Complex.Gammaℝ s ≠ 0 := by
      rw [ne_eq, Complex.Gammaℝ_eq_zero_iff]
      rintro ⟨n, hn⟩
      rcases n with _ | k
      · apply hs0
        rw [Nat.cast_zero, mul_zero, neg_zero] at hn
        exact hn
      · apply hs_ntriv
        refine ⟨k, ?_⟩
        rw [hn]
        push_cast
        ring
    have hcomp_s : completedRiemannZeta s = 0 := by
      have hdef := riemannZeta_def_of_ne_zero hs0
      rw [hs_zero] at hdef
      exact (div_eq_zero_iff.mp hdef.symm).resolve_right hGamma
    have hcomp_1s : completedRiemannZeta (1 - s) = 0 := by
      rw [completedRiemannZeta_one_sub, hcomp_s]
    have hzeta_1s : riemannZeta (1 - s) = 0 := by
      rw [riemannZeta_def_of_ne_zero h1s_ne0, hcomp_1s, zero_div]
    exact hzeta_ne (1 - s) h1s_re h1s_ne1 hzeta_1s
  · exact hzeta_ne s hs_gt hs_ne1 hs_zero

/-- Direct derivation of Mathlib's `RiemannHypothesis` from
`HilbertPolya.Statements.DirichletLNonvanishingRightOfHalf`. -/
theorem riemannHypothesis_of_dirichlet_nonvanishing
    (h : HilbertPolya.Statements.DirichletLNonvanishingRightOfHalf) :
    RiemannHypothesis :=
  (riemannHypothesis_iff_statements).mpr (zeta_zeros_on_line_of_dirichlet_nonvanishing h)

end RiemannHypothesisBridge

/-! ### Part 2: Dirichlet L-Function Conductor Reduction & Three-Way GRH Equivalence -/

section DirichletConductorBridge

/-- Inside the open right half-plane `Re(s) > 0`, `DirichletCharacter.gammaFactor χ s ≠ 0`,
so `LFunction χ s = 0` holds if and only if `completedLFunction χ s = 0`. -/
theorem dirichletL_zero_iff_completedL_zero_of_re_pos
    {N : ℕ} [NeZero N] (χ : DirichletCharacter ℂ N) {s : ℂ} (hs : 0 < s.re) :
    DirichletCharacter.LFunction χ s = 0 ↔ DirichletCharacter.completedLFunction χ s = 0 := by
  have hs0 : s ≠ 0 := by
    intro h0
    rw [h0, Complex.zero_re] at hs
    exact lt_irrefl 0 hs
  have hdef :
      DirichletCharacter.LFunction χ s =
        DirichletCharacter.completedLFunction χ s / DirichletCharacter.gammaFactor χ s :=
    DirichletCharacter.LFunction_eq_completed_div_gammaFactor χ s (Or.inl hs0)
  have hgam : DirichletCharacter.gammaFactor χ s ≠ 0 := by
    rcases χ.even_or_odd with hχ | hχ
    · rw [hχ.gammaFactor_def]
      exact Complex.Gammaℝ_ne_zero_of_re_pos hs
    · rw [hχ.gammaFactor_def]
      have hs1 : 0 < (s + 1).re := by
        rw [Complex.add_re, Complex.one_re]
        linarith
      exact Complex.Gammaℝ_ne_zero_of_re_pos hs1
  refine ⟨fun hL => (div_eq_zero_iff.mp (hdef.symm.trans hL)).resolve_right hgam, ?_⟩
  intro hC
  rw [hdef, hC, zero_div]

/-- Because every Euler factor `1 - χ₀(p) p^{-s}` is nonzero on `Re(s) > 0`, any zero of
`LFunction χ s` with `Re(s) > 0` and `s ≠ 1` induces a zero of the underlying primitive
character `χ.primitiveCharacter` modulo `χ.conductor`. -/
theorem dirichletL_zero_implies_primitive_exists
    {N : ℕ} [NeZero N] (χ : DirichletCharacter ℂ N) {s : ℂ}
    (hs_pos : 0 < s.re) (hs_ne1 : s ≠ 1)
    (hL : DirichletCharacter.LFunction χ s = 0) :
    ∃ (M : ℕ) (_ : NeZero M) (χ₀ : DirichletCharacter ℂ M),
      χ₀.IsPrimitive ∧ DirichletCharacter.LFunction χ₀ s = 0 := by
  have hM_ne : χ.conductor ≠ 0 := χ.conductor_ne_zero
  have : NeZero χ.conductor := ⟨hM_ne⟩
  refine ⟨χ.conductor, inferInstance, χ.primitiveCharacter,
    χ.primitiveCharacter_isPrimitive, ?_⟩
  have hchg :=
    DirichletCharacter.LFunction_changeLevel χ.conductor_dvd_level χ.primitiveCharacter
      (Or.inr hs_ne1)
  rw [χ.changeLevel_primitiveCharacter, hL] at hchg
  have hprod_ne :
      (∏ p ∈ N.primeFactors, (1 - χ.primitiveCharacter p * (p : ℂ) ^ (-s))) ≠ 0 := by
    refine Finset.prod_ne_zero_iff.mpr fun p hp => ?_
    have hprime : p.Prime := Nat.prime_of_mem_primeFactors hp
    have hp_one : (1 : ℝ) < (p : ℝ) := by exact_mod_cast hprime.one_lt
    have hcpow : ‖(p : ℂ) ^ (-s)‖ < 1 := by
      rw [Complex.norm_natCast_cpow_of_pos hprime.pos (-s), Complex.neg_re]
      exact Real.rpow_lt_one_of_one_lt_of_neg hp_one (neg_lt_zero.mpr hs_pos)
    have hnorm : ‖χ.primitiveCharacter p * (p : ℂ) ^ (-s)‖ < 1 := by
      rw [norm_mul]
      calc
        ‖χ.primitiveCharacter p‖ * ‖(p : ℂ) ^ (-s)‖
            ≤ 1 * ‖(p : ℂ) ^ (-s)‖ :=
          mul_le_mul_of_nonneg_right (χ.primitiveCharacter.norm_le_one p) (norm_nonneg _)
        _ = ‖(p : ℂ) ^ (-s)‖ := one_mul _
        _ < 1 := hcpow
    intro hfac
    have heq : χ.primitiveCharacter p * (p : ℂ) ^ (-s) = 1 := (sub_eq_zero.mp hfac).symm
    rw [heq, norm_one] at hnorm
    exact lt_irrefl 1 hnorm
  exact (mul_eq_zero.mp hchg.symm).resolve_right hprod_ne

/-- Derivation of `HilbertPolya.Statements.PrimitiveDirichletLZerosOnLine` from
`HilbertPolya.Statements.DirichletLNonvanishingRightOfHalf` using the functional equation
`DirichletCharacter.IsPrimitive.completedLFunction_one_sub`. -/
theorem primitive_dirichlet_zeros_on_line_of_nonvanishing
    (h : HilbertPolya.Statements.DirichletLNonvanishingRightOfHalf) :
    HilbertPolya.Statements.PrimitiveDirichletLZerosOnLine := by
  intro N hN χ hprim s hs_pos hs_lt hs_zero
  have : NeZero N := hN
  have hs_ne1 : s ≠ 1 := by
    intro h1
    rw [h1, Complex.one_re] at hs_lt
    exact lt_irrefl 1 hs_lt
  by_contra hs_ne_half
  rcases lt_or_gt_of_ne hs_ne_half with hs_half_lt | hs_gt_half
  · have h1s_re : 1 / 2 < (1 - s).re := by
      rw [Complex.sub_re, Complex.one_re]
      linarith
    have h1s_ne0 : 1 - s ≠ 0 := sub_ne_zero.mpr hs_ne1.symm
    have h1s_ne1 : 1 - s ≠ 1 := by
      intro h1
      have hs0 : s = 0 := by
        calc
          s = 1 - (1 - s) := by ring
          _ = 1 - 1 := by rw [h1]
          _ = 0 := by ring
      rw [hs0, Complex.zero_re] at hs_pos
      exact lt_irrefl 0 hs_pos
    have hcomp_s : DirichletCharacter.completedLFunction χ s = 0 :=
      (dirichletL_zero_iff_completedL_zero_of_re_pos χ hs_pos).mp hs_zero
    have hprim_inv : χ⁻¹.IsPrimitive := by
      rw [DirichletCharacter.isPrimitive_def, DirichletCharacter.conductor_inv]
      exact hprim
    have hfe := hprim_inv.completedLFunction_one_sub s
    rw [inv_inv, hcomp_s, mul_zero] at hfe
    have hL_1s : DirichletCharacter.LFunction χ⁻¹ (1 - s) = 0 := by
      rw [DirichletCharacter.LFunction_eq_completed_div_gammaFactor χ⁻¹ (1 - s) (Or.inl h1s_ne0),
        hfe, zero_div]
    exact h N χ⁻¹ (1 - s) h1s_re (Or.inr h1s_ne1) hL_1s
  · exact h N χ s hs_gt_half (Or.inr hs_ne1) hs_zero

/-- Conductor reduction from `PrimitiveDirichletLZerosOnLine` to general-modulus
`DirichletLZerosOnLine`. -/
theorem dirichlet_zeros_on_line_of_primitive
    (hPrim : HilbertPolya.Statements.PrimitiveDirichletLZerosOnLine) :
    HilbertPolya.Statements.DirichletLZerosOnLine := by
  intro N hN χ s hs_pos hs_lt hs_zero
  have : NeZero N := hN
  have hs_ne1 : s ≠ 1 := by
    intro h1
    rw [h1, Complex.one_re] at hs_lt
    exact lt_irrefl 1 hs_lt
  obtain ⟨M, hM, χ₀, hχ₀_prim, hL0⟩ :=
    dirichletL_zero_implies_primitive_exists χ hs_pos hs_ne1 hs_zero
  have : NeZero M := hM
  exact hPrim M χ₀ hχ₀_prim s hs_pos hs_lt hL0

/-- Pure-Mathlib reproduction of `grh-lean`'s `New.zeros_on_line`:
`DirichletLNonvanishingRightOfHalf` implies `DirichletLZerosOnLine` for all moduli `N ≥ 1`
and all Dirichlet characters (primitive or imprimitive). -/
theorem dirichlet_zeros_on_line_of_nonvanishing
    (h : HilbertPolya.Statements.DirichletLNonvanishingRightOfHalf) :
    HilbertPolya.Statements.DirichletLZerosOnLine :=
  dirichlet_zeros_on_line_of_primitive (primitive_dirichlet_zeros_on_line_of_nonvanishing h)

/-- Reverse direction: `DirichletLZerosOnLine` implies `DirichletLNonvanishingRightOfHalf`
via `GlobalInfiniteHorizon.dirichletL_ne_zero_in_right_strip_of_grh` and Mathlib's `Re(s) ≥ 1`
nonvanishing theorem. -/
theorem dirichlet_nonvanishing_right_of_half_of_zeros_on_line
    (hGRH : HilbertPolya.Statements.DirichletLZerosOnLine) :
    HilbertPolya.Statements.DirichletLNonvanishingRightOfHalf :=
  fun N _ χ _s hs hχs =>
    HilbertPolya.GlobalInfiniteHorizon.dirichletL_ne_zero_in_right_strip_of_grh hGRH N χ hs hχs

/-- Exact equivalence between half-plane GRH (`DirichletLNonvanishingRightOfHalf`) and
critical-strip GRH (`DirichletLZerosOnLine`). -/
theorem dirichlet_nonvanishing_right_of_half_iff_zeros_on_line :
    HilbertPolya.Statements.DirichletLNonvanishingRightOfHalf ↔
      HilbertPolya.Statements.DirichletLZerosOnLine :=
  ⟨dirichlet_zeros_on_line_of_nonvanishing,
    dirichlet_nonvanishing_right_of_half_of_zeros_on_line⟩

/-- Exact equivalence between general-modulus GRH (`DirichletLZerosOnLine`) and
primitive-character GRH (`PrimitiveDirichletLZerosOnLine`). -/
theorem dirichlet_zeros_on_line_iff_primitive :
    HilbertPolya.Statements.DirichletLZerosOnLine ↔
      HilbertPolya.Statements.PrimitiveDirichletLZerosOnLine :=
  ⟨fun hGRH N _ χ _ s hs0 hs1 hL => hGRH N χ s hs0 hs1 hL,
    dirichlet_zeros_on_line_of_primitive⟩

/-- Exact equivalence between `DirichletLNonvanishingRightOfHalf` and
`PrimitiveDirichletLZerosOnLine`, closing the three-way GRH equivalence triangle. -/
theorem dirichlet_nonvanishing_right_of_half_iff_primitive :
    HilbertPolya.Statements.DirichletLNonvanishingRightOfHalf ↔
      HilbertPolya.Statements.PrimitiveDirichletLZerosOnLine :=
  dirichlet_nonvanishing_right_of_half_iff_zeros_on_line.trans
    dirichlet_zeros_on_line_iff_primitive

end DirichletConductorBridge

/-! ### Part 3: Chiral Dirichlet L-Functions & Downstream Hilbert–Pólya Master Suite -/

section ChiralAndMasterClosure

/-- Under `PrimitiveDirichletLZerosOnLine`, every chiral pair `(χ, χ⁻¹)` of Dirichlet
characters of any modulus `N ≥ 1` satisfies simultaneous nonvanishing of both `LFunction` and
`completedLFunction` throughout `Re(s) > 1/2` (away from the principal pole `s = 1`). -/
theorem chiral_dirichlet_nonvanishing_right_of_half_of_primitive
    (hPrim : HilbertPolya.Statements.PrimitiveDirichletLZerosOnLine)
    (N : ℕ) [NeZero N] (χ : DirichletCharacter ℂ N) {s : ℂ}
    (hs : 1 / 2 < s.re) (hχs : χ ≠ 1 ∨ s ≠ 1) :
    DirichletCharacter.LFunction χ s ≠ 0 ∧
      DirichletCharacter.LFunction χ⁻¹ s ≠ 0 ∧
      DirichletCharacter.completedLFunction χ s ≠ 0 ∧
      DirichletCharacter.completedLFunction χ⁻¹ s ≠ 0 := by
  have hGRH := dirichlet_zeros_on_line_of_primitive hPrim
  have hNV := dirichlet_nonvanishing_right_of_half_of_zeros_on_line hGRH
  have hχs_inv : χ⁻¹ ≠ 1 ∨ s ≠ 1 :=
    hχs.imp_left fun hne hinv => hne (by rw [← inv_inv χ, hinv, inv_one])
  have hL : DirichletCharacter.LFunction χ s ≠ 0 := hNV N χ s hs hχs
  have hL_inv : DirichletCharacter.LFunction χ⁻¹ s ≠ 0 := hNV N χ⁻¹ s hs hχs_inv
  have hs_pos : 0 < s.re := by linarith
  have hC : DirichletCharacter.completedLFunction χ s ≠ 0 :=
    mt (dirichletL_zero_iff_completedL_zero_of_re_pos χ hs_pos).mpr hL
  have hC_inv : DirichletCharacter.completedLFunction χ⁻¹ s ≠ 0 :=
    mt (dirichletL_zero_iff_completedL_zero_of_re_pos χ⁻¹ hs_pos).mpr hL_inv
  exact ⟨hL, hL_inv, hC, hC_inv⟩

/-- Under `DirichletLZerosOnLine`, for every `ω > 0` and every `z` in the closed upper half-plane
`0 ≤ Im(z)`, the chiral Suzuki-shifted denominator `LFunction χ (1/2 + ω - i z)`, its conjugate
`LFunction χ⁻¹ (1/2 + ω - i z)`, and `completedLFunction χ (1/2 + ω - i z)` are all nonzero
(whenever `χ ≠ 1` or `1/2 + ω - i z ≠ 1`). -/
theorem chiral_suzuki_denom_nonvanishing_closed_uhp_of_grh
    (hGRH : HilbertPolya.Statements.DirichletLZerosOnLine)
    (N : ℕ) [NeZero N] (χ : DirichletCharacter ℂ N)
    {ω : ℝ} (hω : 0 < ω) {z : ℂ} (hz : 0 ≤ z.im)
    (hχs : χ ≠ 1 ∨ HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω z ≠ 1) :
    1 / 2 < (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω z).re ∧
      DirichletCharacter.LFunction χ (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω z) ≠ 0 ∧
      DirichletCharacter.LFunction χ⁻¹
        (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω z) ≠ 0 ∧
      DirichletCharacter.completedLFunction χ
        (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω z) ≠ 0 := by
  have hre : (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω z).re = 1 / 2 + ω + z.im := by
    unfold HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg
    simp only [Complex.sub_re, Complex.ofReal_re, Complex.mul_re, Complex.I_re, Complex.I_im,
      zero_mul, one_mul, zero_sub, sub_neg_eq_add]
  have hs : 1 / 2 < (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω z).re := by linarith
  have hPrim : HilbertPolya.Statements.PrimitiveDirichletLZerosOnLine :=
    dirichlet_zeros_on_line_iff_primitive.mp hGRH
  obtain ⟨hL, hL_inv, hC, _hC_inv⟩ :=
    chiral_dirichlet_nonvanishing_right_of_half_of_primitive hPrim N χ hs hχs
  exact ⟨hs, hL, hL_inv, hC⟩

/-- **Master Contract Welding Theorem (`grh-lean` → Hilbert–Pólya Suite):**
Starting from the single upstream `grh-lean` root theorem type
`hNewGRH : HilbertPolya.Statements.DirichletLNonvanishingRightOfHalf`, simultaneously derives:
1. Mathlib's `RiemannHypothesis`,
2. `HilbertPolya.Statements.RiemannZetaZerosOnLine`,
3. `HilbertPolya.Statements.DirichletLZerosOnLine`,
4. `HilbertPolya.Statements.PrimitiveDirichletLZerosOnLine`,
5. Suzuki closed-UHP denominator nonvanishing (`suzuki_denom_nonvanishing_closed_uhp_of_rh`),
6. Global infinite-horizon operator contraction (`∀ a > 0, ‖H_a‖ < 1`), and
7. Post-GRH global sum-rule closure (`lim_{a → +∞} B_a'(0) = 0`). -/
theorem alpoge_grh_master_implies_hilbert_polya_suite
    (hNewGRH : HilbertPolya.Statements.DirichletLNonvanishingRightOfHalf) :
    RiemannHypothesis ∧
      HilbertPolya.Statements.RiemannZetaZerosOnLine ∧
      HilbertPolya.Statements.DirichletLZerosOnLine ∧
      HilbertPolya.Statements.PrimitiveDirichletLZerosOnLine ∧
      (∀ {ω : ℝ}, 0 < ω → ∀ {z : ℂ}, 0 ≤ z.im →
        1 / 2 < (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω z).re ∧
          riemannZeta (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω z) ≠ 0 ∧
          (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω z ≠ 1 →
            completedRiemannZeta (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω z) ≠ 0)) ∧
      (∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E]
        (H_inf : E →L[ℂ] E), (∀ x : E, ‖H_inf x‖ = ‖x‖) →
        ∀ (P : ℝ → (E →L[ℂ] E)),
          (∀ a : ℝ, 0 < a → (P a).comp (P a) = P a) →
          (∀ a : ℝ, 0 < a → ∀ x y : E, ⟪P a x, y⟫_ℂ = ⟪x, P a y⟫_ℂ) →
          (∀ a : ℝ, 0 < a →
            ∀ v : E, P a v = v → v ≠ 0 → (ContinuousLinearMap.id ℂ E - P a) (H_inf v) ≠ 0) →
          (∀ a : ℝ, 0 < a →
            let H_a := (P a).comp (H_inf.comp (P a))
            0 < ‖H_a‖ → ∃ v : E, P a v = v ∧ v ≠ 0 ∧ ‖H_a v‖ = ‖H_a‖ * ‖v‖) →
          ∀ a : ℝ, 0 < a →
            let H_a := (P a).comp (H_inf.comp (P a))
            ‖H_a‖ < 1 ∧
            (∀ x : E,
              (1 - ‖H_a‖) * ‖x‖ ^ 2 ≤ (⟪(ContinuousLinearMap.id ℂ E - H_a) x, x⟫_ℂ).re ∧
              (1 - ‖H_a‖) * ‖x‖ ^ 2 ≤ (⟪(ContinuousLinearMap.id ℂ E + H_a) x, x⟫_ℂ).re) ∧
            (Function.Injective (ContinuousLinearMap.id ℂ E - H_a) ∧
             Function.Injective (ContinuousLinearMap.id ℂ E + H_a))) ∧
      (∀ {ω : ℝ}, 0 < ω →
        ∀ (B_a_prime m_inv_sq tail_L2_sq : ℝ → ℝ) {A0 B_w_prime_0 : ℝ}, 0 < A0 →
        (∀ᶠ a : ℝ in atTop,
          0 ≤ B_a_prime a / A0 ∧ B_a_prime a / A0 ≤ (1 / 2 : ℝ) * tail_L2_sq a) →
        Tendsto tail_L2_sq atTop (𝓝 0) →
        (∀ a : ℝ, 1 ≤ a →
          ∫ u in (0 : ℝ)..(Real.log a), m_inv_sq u = (B_w_prime_0 - B_a_prime a) / A0) →
        riemannZeta (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω 0) ≠ 0 ∧
          Tendsto B_a_prime atTop (𝓝 0) ∧
          Tendsto (fun U : ℝ => ∫ u in (0 : ℝ)..U, m_inv_sq u) atTop (𝓝 (B_w_prime_0 / A0))) := by
  have hRH : RiemannHypothesis := riemannHypothesis_of_dirichlet_nonvanishing hNewGRH
  have hRZ : HilbertPolya.Statements.RiemannZetaZerosOnLine :=
    zeta_zeros_on_line_of_dirichlet_nonvanishing hNewGRH
  have hGRH : HilbertPolya.Statements.DirichletLZerosOnLine :=
    dirichlet_zeros_on_line_of_nonvanishing hNewGRH
  have hPrim : HilbertPolya.Statements.PrimitiveDirichletLZerosOnLine :=
    primitive_dirichlet_zeros_on_line_of_nonvanishing hNewGRH
  refine ⟨hRH, hRZ, hGRH, hPrim, ?_, ?_, ?_⟩
  · intro ω hω z hz
    exact HilbertPolya.GlobalInfiniteHorizon.suzuki_denom_nonvanishing_closed_uhp_of_rh hRZ hω hz
  · intro E _ _ H_inf hIso P hIdem hSymm hTail hAttain a ha
    exact HilbertPolya.GlobalInfiniteHorizon.global_infinite_horizon_strict_contraction_and_invertibility
      H_inf hIso P hIdem hSymm hTail hAttain a ha
  · intro ω hω B_a_prime m_inv_sq tail_L2_sq A0 B_w_prime_0 hA0 hSqueeze hTailZero hSumODE
    exact HilbertPolya.PostGRHSumRuleAndHyperfunction.post_grh_Ba_deriv_zero_tendsto_zero_and_sum_rule
      hRZ hω B_a_prime m_inv_sq tail_L2_sq hA0 hSqueeze hTailZero hSumODE

end ChiralAndMasterClosure

end HilbertPolya.GRHLeanBridge
