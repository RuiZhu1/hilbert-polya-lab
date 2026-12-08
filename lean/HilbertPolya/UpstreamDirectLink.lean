import Statements
import HilbertPolya.GRHLeanBridge

/-!
# Direct Live-Mount Link to Upstream `grh-lean` (`UpstreamDirectLink.lean`)

**Direction A (Live Upstream `Statements` Mount):** Unlike `GRHLeanBridge.lean`—which mirrors
the four target propositions in `HilbertPolya.Statements`—this module imports the upstream
`Statements` library **directly** from `sources/grh-lean/grh-compact/src/Statements.lean`
(mounted read-only in `lean/lakefile.toml` via `globs = ["Statements"]`, never compiling `Lib`
or `New` on memory-constrained workstations) together with `HilbertPolya.GRHLeanBridge`.

## Main Results (11 Zero-`sorry` Theorems)
1. **Definitional (`rfl`) Identity Between Upstream `_root_.*` and `HilbertPolya.Statements.*`:**
   - `riemannZetaZerosOnLine_eq_statements`
   - `dirichletLNonvanishingRightOfHalf_eq_statements`
   - `dirichletLZerosOnLine_eq_statements`
   - `primitiveDirichletLZerosOnLine_eq_statements`
2. **Exact Reproduction of All 5 `grh-compact/src/Main.lean` Signatures from `_root_.DirichletLNonvanishingRightOfHalf`:**
   - `riemannHypothesis`
   - `riemannZeta_eq_zero_re`
   - `LFunction_ne_zero_of_half_lt_re`
   - `LFunction_eq_zero_re`
   - `LFunction_eq_zero_re_of_isPrimitive`
3. **Direct Upstream Post-GRH Hilbert–Pólya Suite Discharge:**
   - `upstream_direct_grh_implies_hilbert_polya_suite`
   - `chiral_suzuki_denom_nonvanishing_of_upstream_grh`
-/

set_option autoImplicit false

namespace HilbertPolya.UpstreamDirectLink

open Complex Real Filter Topology
open scoped InnerProductSpace

/-! ### Part 1: Definitional (`rfl`) Equalities with Upstream `Statements` -/

section UpstreamStatementEqualities

/-- Upstream `_root_.RiemannZetaZerosOnLine` from `sources/grh-lean/grh-compact/src/Statements.lean`
is definitionally equal (`rfl`) to `HilbertPolya.Statements.RiemannZetaZerosOnLine`. -/
theorem riemannZetaZerosOnLine_eq_statements :
    _root_.RiemannZetaZerosOnLine = HilbertPolya.Statements.RiemannZetaZerosOnLine :=
  rfl

/-- Upstream `_root_.DirichletLNonvanishingRightOfHalf` from
`sources/grh-lean/grh-compact/src/Statements.lean` is definitionally equal (`rfl`) to
`HilbertPolya.Statements.DirichletLNonvanishingRightOfHalf`. -/
theorem dirichletLNonvanishingRightOfHalf_eq_statements :
    _root_.DirichletLNonvanishingRightOfHalf =
      HilbertPolya.Statements.DirichletLNonvanishingRightOfHalf :=
  rfl

/-- Upstream `_root_.DirichletLZerosOnLine` from `sources/grh-lean/grh-compact/src/Statements.lean`
is definitionally equal (`rfl`) to `HilbertPolya.Statements.DirichletLZerosOnLine`. -/
theorem dirichletLZerosOnLine_eq_statements :
    _root_.DirichletLZerosOnLine = HilbertPolya.Statements.DirichletLZerosOnLine :=
  rfl

/-- Upstream `_root_.PrimitiveDirichletLZerosOnLine` from
`sources/grh-lean/grh-compact/src/Statements.lean` is definitionally equal (`rfl`) to
`HilbertPolya.Statements.PrimitiveDirichletLZerosOnLine`. -/
theorem primitiveDirichletLZerosOnLine_eq_statements :
    _root_.PrimitiveDirichletLZerosOnLine =
      HilbertPolya.Statements.PrimitiveDirichletLZerosOnLine :=
  rfl

end UpstreamStatementEqualities

/-! ### Part 2: Reproduction of All 5 `grh-compact/src/Main.lean` Signatures -/

section UpstreamMainSignatures

/-- Direct reproduction of `Main.riemannHypothesis` from upstream
`_root_.DirichletLNonvanishingRightOfHalf`. -/
theorem riemannHypothesis
    (hGRH : _root_.DirichletLNonvanishingRightOfHalf) :
    RiemannHypothesis :=
  HilbertPolya.GRHLeanBridge.riemannHypothesis_of_dirichlet_nonvanishing hGRH

/-- Direct reproduction of `Main.riemannZeta_eq_zero_re` from upstream
`_root_.DirichletLNonvanishingRightOfHalf`. -/
theorem riemannZeta_eq_zero_re
    (hGRH : _root_.DirichletLNonvanishingRightOfHalf) :
    _root_.RiemannZetaZerosOnLine :=
  riemannHypothesis hGRH

/-- Direct reproduction of `Main.LFunction_ne_zero_of_half_lt_re` from upstream
`_root_.DirichletLNonvanishingRightOfHalf`. -/
theorem LFunction_ne_zero_of_half_lt_re
    (hGRH : _root_.DirichletLNonvanishingRightOfHalf) :
    _root_.DirichletLNonvanishingRightOfHalf :=
  hGRH

/-- Direct reproduction of `Main.LFunction_eq_zero_re` from upstream
`_root_.DirichletLNonvanishingRightOfHalf`. -/
theorem LFunction_eq_zero_re
    (hGRH : _root_.DirichletLNonvanishingRightOfHalf) :
    _root_.DirichletLZerosOnLine :=
  HilbertPolya.GRHLeanBridge.dirichlet_zeros_on_line_of_nonvanishing hGRH

/-- Direct reproduction of `Main.LFunction_eq_zero_re_of_isPrimitive` from upstream
`_root_.DirichletLNonvanishingRightOfHalf`. -/
theorem LFunction_eq_zero_re_of_isPrimitive
    (hGRH : _root_.DirichletLNonvanishingRightOfHalf) :
    _root_.PrimitiveDirichletLZerosOnLine :=
  fun N _ χ _ => LFunction_eq_zero_re hGRH N χ

end UpstreamMainSignatures

/-! ### Part 3: Direct Post-GRH Hilbert–Pólya Suite Discharge -/

section UpstreamSuiteDischarge

/-- **Direct Upstream Post-GRH Master Discharge:**
Starting directly from the live upstream `_root_.DirichletLNonvanishingRightOfHalf` type
(matching `New.grh` in `sources/grh-lean/grh-compact/src/New/Main.lean`), discharges:
1. Mathlib's `RiemannHypothesis`,
2. Upstream `_root_.RiemannZetaZerosOnLine`,
3. Upstream `_root_.DirichletLZerosOnLine`,
4. Upstream `_root_.PrimitiveDirichletLZerosOnLine`,
5. Suzuki closed-UHP denominator nonvanishing (`suzuki_denom_nonvanishing_closed_uhp_of_rh`),
6. Global infinite-horizon operator contraction (`∀ a > 0, ‖H_a‖ < 1`), and
7. Post-GRH global sum-rule closure (`lim_{a → +∞} B_a'(0) = 0`). -/
theorem upstream_direct_grh_implies_hilbert_polya_suite
    (hNewGRH : _root_.DirichletLNonvanishingRightOfHalf) :
    RiemannHypothesis ∧
      _root_.RiemannZetaZerosOnLine ∧
      _root_.DirichletLZerosOnLine ∧
      _root_.PrimitiveDirichletLZerosOnLine ∧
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
          Tendsto (fun U : ℝ => ∫ u in (0 : ℝ)..U, m_inv_sq u) atTop (𝓝 (B_w_prime_0 / A0))) :=
  HilbertPolya.GRHLeanBridge.alpoge_grh_master_implies_hilbert_polya_suite hNewGRH

/-- Direct chiral Suzuki denominator nonvanishing on the closed upper half-plane from
upstream `_root_.DirichletLNonvanishingRightOfHalf`. -/
theorem chiral_suzuki_denom_nonvanishing_of_upstream_grh
    (hGRH : _root_.DirichletLNonvanishingRightOfHalf)
    (N : ℕ) [NeZero N] (χ : DirichletCharacter ℂ N)
    {ω : ℝ} (hω : 0 < ω) {z : ℂ} (hz : 0 ≤ z.im)
    (hχs : χ ≠ 1 ∨ HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω z ≠ 1) :
    1 / 2 < (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω z).re ∧
      DirichletCharacter.LFunction χ
        (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω z) ≠ 0 ∧
      DirichletCharacter.LFunction χ⁻¹
        (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω z) ≠ 0 ∧
      DirichletCharacter.completedLFunction χ
        (HilbertPolya.GlobalInfiniteHorizon.suzukiShiftedArg ω z) ≠ 0 :=
  HilbertPolya.GRHLeanBridge.chiral_suzuki_denom_nonvanishing_closed_uhp_of_grh
    (LFunction_eq_zero_re hGRH) N χ hω hz hχs

end UpstreamSuiteDischarge

end HilbertPolya.UpstreamDirectLink
