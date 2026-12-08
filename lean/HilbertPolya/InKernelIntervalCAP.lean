import HilbertPolya.SeesawReduction
import HilbertPolya.Prime5GlobalPolySeesaw
import HilbertPolya.VonMangoldtLimit
import Mathlib.Analysis.SpecialFunctions.Gamma.Basic
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Integrability.Basic

/-!
# Pure In-Kernel Rational Interval Arithmetic & Integer-Scaled `L D L^T` CAP

This module provides a self-contained, strictly Zero-RH-independent in-kernel verification engine
for Hilbert–Pólya Suzuki Hankel contraction bounds:

1. **Verified Rational Interval Arithmetic (`RatInterval`) & Pure-`Int` Fraction Kernel (`QPair`)**:
   Total computable rational interval arithmetic (`add`, `neg`, `sub`, `mul`, `sq`, `invPos`,
   `divPos`, `powNat`, `powNonneg`), alternating Taylor remainder bounds for `Real.exp (-u)` and
   `Real.log (1 + u)` (`0 ≤ u`), a Taylor-verified lower bound for `Real.Gamma ω` (`0 < ω`),
   root-free rational power enclosures for `ω = 1/4, 7/20`, and pure in-kernel rational enclosures
   of Suzuki cusp weights `VonMangoldtLimit.cOmega p ω` for primes `p ∈ {2, 3, 5, 7, 11}` via
   kernel `by decide` (with pure `Int × Int` cross-multiplication avoiding `ℚ` GCD reduction inside `decide`).

2. **Self-Contained Base-Horizon Kernel Contraction (`in_kernel_suzuki_base_horizon_contraction`)**:
   Analytic Schur `L^1` cusp + `5 × 5` Hilbert–Schmidt smooth decomposition on `(0, ln a)` proving
   `‖H_{ω,a}‖ < 1` at `a = 1.05` (`ω = 1/4, 7/20`) directly inside the Lean 4 kernel via `decide`.

3. **Integer-Scaled Residual `L D L^T` Arrow-Schur Verifier**:
   Decidable pure-`Int` checker `checkIntLDLPosDef` (`Nat.ble`-backed, zero `ℚ` GCD overhead inside
   the `O(n^3)` matrix loop) proved over `ℝ` (`int_ldl_certificate_implies_posSemidef`), together
   with `checkArrowSchurIntCert` and `int_ldl_arrow_schur_implies_strict_contraction` bridging into
   `SeesawReduction.strict_contraction_of_multichannel_arrow_seesaw`.

4. **Concrete In-Kernel CAP Certificates (`by decide`)**:
   Integer-scaled Arrow-Schur witnesses exported by `src/core/in_kernel_cap_exporter.py`.
-/

set_option autoImplicit false

namespace HilbertPolya.InKernelIntervalCAP

open scoped BigOperators InnerProductSpace Topology
open Complex Real MeasureTheory Filter Set

/-! ### Part 1: Verified Rational Interval Arithmetic (`RatInterval`) & Pure-`Int` Fractions (`QPair`) -/

/-- Closed rational interval `[lo, hi]` with proof `lo ≤ hi`. -/
structure RatInterval where
  lo : ℚ
  hi : ℚ
  le : lo ≤ hi
  deriving Repr, DecidableEq

namespace RatInterval

/-- Membership of a real number `x : ℝ` in a rational interval `I`. -/
def mem (I : RatInterval) (x : ℝ) : Prop :=
  (I.lo : ℝ) ≤ x ∧ x ≤ (I.hi : ℝ)

/-- Singleton rational interval `[q, q]`. -/
def const (q : ℚ) : RatInterval := ⟨q, q, le_rfl⟩

theorem mem_const (q : ℚ) : (const q).mem (q : ℝ) := ⟨le_rfl, le_rfl⟩

/-- Order-safe interval constructor clamping `hi := max a b`. -/
def mkSafe (a b : ℚ) : RatInterval := ⟨a, max a b, le_max_left a b⟩

theorem mem_mkSafe {a b : ℚ} {x : ℝ} (ha : (a : ℝ) ≤ x) (hb : x ≤ (b : ℝ)) :
    (mkSafe a b).mem x :=
  ⟨ha, le_trans hb (by exact_mod_cast le_max_right a b)⟩

theorem mem_of_bounds {I : RatInterval} {x : ℝ} (hlo : (I.lo : ℝ) ≤ x) (hhi : x ≤ (I.hi : ℝ)) :
    I.mem x := ⟨hlo, hhi⟩

/-- Interval addition. -/
def add (I J : RatInterval) : RatInterval :=
  ⟨I.lo + J.lo, I.hi + J.hi, add_le_add I.le J.le⟩

theorem mem_add {I J : RatInterval} {x y : ℝ} (hx : I.mem x) (hy : J.mem y) :
    (I.add J).mem (x + y) := by
  refine ⟨?_, ?_⟩
  · push_cast [add]; exact add_le_add hx.1 hy.1
  · push_cast [add]; exact add_le_add hx.2 hy.2

/-- Interval negation. -/
def neg (I : RatInterval) : RatInterval :=
  ⟨-I.hi, -I.lo, neg_le_neg I.le⟩

theorem mem_neg {I : RatInterval} {x : ℝ} (hx : I.mem x) : I.neg.mem (-x) := by
  refine ⟨?_, ?_⟩
  · push_cast [neg]; exact neg_le_neg hx.2
  · push_cast [neg]; exact neg_le_neg hx.1

/-- Interval subtraction. -/
def sub (I J : RatInterval) : RatInterval := I.add J.neg

theorem mem_sub {I J : RatInterval} {x y : ℝ} (hx : I.mem x) (hy : J.mem y) :
    (I.sub J).mem (x - y) := by
  rw [sub_eq_add_neg]
  exact mem_add hx (mem_neg hy)

/-- Interval multiplication via 4-corner extremum enclosure. -/
def mul (I J : RatInterval) : RatInterval :=
  let p1 := I.lo * J.lo
  let p2 := I.lo * J.hi
  let p3 := I.hi * J.lo
  let p4 := I.hi * J.hi
  ⟨min (min p1 p2) (min p3 p4), max (max p1 p2) (max p3 p4),
    le_trans (min_le_left _ _) (le_trans (min_le_left _ _) (le_trans (le_max_left _ _) (le_max_left _ _)))⟩

private lemma mul_mem_corners {a₁ a a₂ b₁ b b₂ : ℝ}
    (ha₁ : a₁ ≤ a) (ha₂ : a ≤ a₂) (hb₁ : b₁ ≤ b) (hb₂ : b ≤ b₂) :
    min (min (a₁ * b₁) (a₁ * b₂)) (min (a₂ * b₁) (a₂ * b₂)) ≤ a * b ∧
      a * b ≤ max (max (a₁ * b₁) (a₁ * b₂)) (max (a₂ * b₁) (a₂ * b₂)) := by
  have h1 : ∀ t : ℝ, b₁ ≤ t → t ≤ b₂ →
      min (a₁ * b₁) (a₁ * b₂) ≤ a₁ * t ∧ a₁ * t ≤ max (a₁ * b₁) (a₁ * b₂) := by
    intro t ht₁ ht₂
    rcases le_total 0 a₁ with h0 | h0
    · exact ⟨le_trans (min_le_left _ _) (mul_le_mul_of_nonneg_left ht₁ h0),
        le_trans (mul_le_mul_of_nonneg_left ht₂ h0) (le_max_right _ _)⟩
    · exact ⟨le_trans (min_le_right _ _) (mul_le_mul_of_nonpos_left ht₂ h0),
        le_trans (mul_le_mul_of_nonpos_left ht₁ h0) (le_max_left _ _)⟩
  have h2 : ∀ t : ℝ, b₁ ≤ t → t ≤ b₂ →
      min (a₂ * b₁) (a₂ * b₂) ≤ a₂ * t ∧ a₂ * t ≤ max (a₂ * b₁) (a₂ * b₂) := by
    intro t ht₁ ht₂
    rcases le_total 0 a₂ with h0 | h0
    · exact ⟨le_trans (min_le_left _ _) (mul_le_mul_of_nonneg_left ht₁ h0),
        le_trans (mul_le_mul_of_nonneg_left ht₂ h0) (le_max_right _ _)⟩
    · exact ⟨le_trans (min_le_right _ _) (mul_le_mul_of_nonpos_left ht₂ h0),
        le_trans (mul_le_mul_of_nonpos_left ht₁ h0) (le_max_left _ _)⟩
  rcases h1 b hb₁ hb₂ with ⟨hl₁, hu₁⟩
  rcases h2 b hb₁ hb₂ with ⟨hl₂, hu₂⟩
  rcases le_total 0 b with hb0 | hb0
  · refine ⟨?_, ?_⟩
    · exact le_trans (min_le_left _ _) (le_trans hl₁ (mul_le_mul_of_nonneg_right ha₁ hb0))
    · exact le_trans (mul_le_mul_of_nonneg_right ha₂ hb0) (le_trans hu₂ (le_max_right _ _))
  · refine ⟨?_, ?_⟩
    · exact le_trans (min_le_right _ _) (le_trans hl₂ (mul_le_mul_of_nonpos_right ha₂ hb0))
    · exact le_trans (mul_le_mul_of_nonpos_right ha₁ hb0) (le_trans hu₁ (le_max_left _ _))

theorem mem_mul {I J : RatInterval} {x y : ℝ} (hx : I.mem x) (hy : J.mem y) :
    (I.mul J).mem (x * y) := by
  have hc := mul_mem_corners hx.1 hx.2 hy.1 hy.2
  refine ⟨?_, ?_⟩
  · dsimp [mul]; push_cast; exact hc.1
  · dsimp [mul]; push_cast; exact hc.2

private lemma sq_neg_le_rat {a b : ℚ} (hle : a ≤ b) (hb : b ≤ 0) : b ^ 2 ≤ a ^ 2 := by
  have h1 : 0 ≤ -b := neg_nonneg.mpr hb
  have h2 : -b ≤ -a := neg_le_neg hle
  simpa [neg_sq] using pow_le_pow_left₀ h1 h2 2

/-- Exact non-negative interval squaring. -/
def sq (I : RatInterval) : RatInterval :=
  if h1 : 0 ≤ I.lo then
    ⟨I.lo ^ 2, I.hi ^ 2, pow_le_pow_left₀ h1 I.le 2⟩
  else if h2 : I.hi ≤ 0 then
    ⟨I.hi ^ 2, I.lo ^ 2, sq_neg_le_rat I.le h2⟩
  else
    ⟨0, max (I.lo ^ 2) (I.hi ^ 2), le_trans (sq_nonneg _) (le_max_left _ _)⟩

theorem mem_sq {I : RatInterval} {x : ℝ} (hx : I.mem x) : I.sq.mem (x ^ 2) := by
  by_cases h1 : 0 ≤ I.lo
  · have hx0 : 0 ≤ x := le_trans (by exact_mod_cast h1) hx.1
    refine ⟨?_, ?_⟩
    · simp only [sq, dif_pos h1]; push_cast
      exact pow_le_pow_left₀ (by exact_mod_cast h1) hx.1 2
    · simp only [sq, dif_pos h1]; push_cast
      exact pow_le_pow_left₀ hx0 hx.2 2
  · by_cases h2 : I.hi ≤ 0
    · have hx0 : x ≤ 0 := le_trans hx.2 (by exact_mod_cast h2)
      refine ⟨?_, ?_⟩
      · simp only [sq, dif_neg h1, dif_pos h2]; push_cast
        simpa [neg_sq] using pow_le_pow_left₀ (neg_nonneg.mpr (by exact_mod_cast h2))
          (neg_le_neg hx.2) 2
      · simp only [sq, dif_neg h1, dif_pos h2]; push_cast
        simpa [neg_sq] using pow_le_pow_left₀ (neg_nonneg.mpr hx0) (neg_le_neg hx.1) 2
    · refine ⟨?_, ?_⟩
      · simp only [sq, dif_neg h1, dif_neg h2]; push_cast; exact sq_nonneg x
      · simp only [sq, dif_neg h1, dif_neg h2]; push_cast
        rcases le_total 0 x with hx0 | hx0
        · exact le_trans (pow_le_pow_left₀ hx0 hx.2 2) (le_max_right _ _)
        · have hx_sq : x ^ 2 ≤ (I.lo : ℝ) ^ 2 := by
            simpa [neg_sq] using pow_le_pow_left₀ (neg_nonneg.mpr hx0) (neg_le_neg hx.1) 2
          exact le_trans hx_sq (le_max_left _ _)

/-- Interval reciprocal on strictly positive intervals (`0 < I.lo`). Defaults to `[0, 0]` otherwise. -/
def invPos (I : RatInterval) : RatInterval :=
  if h : 0 < I.lo then
    ⟨I.hi⁻¹, I.lo⁻¹, inv_anti₀ h I.le⟩
  else const 0

theorem mem_invPos {I : RatInterval} {x : ℝ} (hx : I.mem x) (hpos : 0 < I.lo) :
    I.invPos.mem x⁻¹ := by
  have hloR : (0 : ℝ) < (I.lo : ℝ) := by exact_mod_cast hpos
  have hx0 : 0 < x := lt_of_lt_of_le hloR hx.1
  have hhiR : x ≤ (I.hi : ℝ) := hx.2
  simp only [invPos, dif_pos hpos]
  refine ⟨?_, ?_⟩
  · push_cast; exact inv_anti₀ hx0 hhiR
  · push_cast; exact inv_anti₀ hloR hx.1

/-- Interval division by strictly positive interval (`0 < J.lo`). -/
def divPos (I J : RatInterval) : RatInterval := I.mul J.invPos

theorem mem_divPos {I J : RatInterval} {x y : ℝ} (hx : I.mem x) (hy : J.mem y)
    (hpos : 0 < J.lo) : (I.divPos J).mem (x / y) := by
  rw [div_eq_mul_inv]
  exact mem_mul hx (mem_invPos hy hpos)

/-- Interval natural power for non-negative intervals (`0 ≤ I.lo`). -/
def powNonneg (I : RatInterval) (k : ℕ) : RatInterval :=
  if h : 0 ≤ I.lo then ⟨I.lo ^ k, I.hi ^ k, pow_le_pow_left₀ h I.le k⟩ else const 0

theorem mem_powNonneg {I : RatInterval} {x : ℝ} (hx : I.mem x) (h0 : 0 ≤ I.lo) (k : ℕ) :
    (I.powNonneg k).mem (x ^ k) := by
  have hx0 : 0 ≤ x := le_trans (by exact_mod_cast h0) hx.1
  simp only [powNonneg, dif_pos h0]
  refine ⟨?_, ?_⟩
  · push_cast; exact pow_le_pow_left₀ (by exact_mod_cast h0) hx.1 k
  · push_cast; exact pow_le_pow_left₀ hx0 hx.2 k

/-- General interval natural power via repeated interval multiplication. -/
def powNat (I : RatInterval) : ℕ → RatInterval
  | 0 => const 1
  | k + 1 => I.mul (I.powNat k)

theorem mem_powNat {I : RatInterval} {x : ℝ} (hx : I.mem x) :
    ∀ k : ℕ, (I.powNat k).mem (x ^ k)
  | 0 => by simpa [powNat] using mem_const 1
  | k + 1 => by
      rw [pow_succ']
      exact mem_mul hx (mem_powNat hx k)

end RatInterval

/-! ### Fast `Int`-Backed Rational Comparison & Fraction Arithmetic for `by decide` -/

section FastIntRat

/-- Fast kernel `Int` comparison delegating directly to `Nat.ble`. -/
def intLeBool : Int → Int → Bool
  | Int.ofNat a, Int.ofNat b => Nat.ble a b
  | Int.negSucc _, Int.ofNat _ => true
  | Int.ofNat _, Int.negSucc _ => false
  | Int.negSucc a, Int.negSucc b => Nat.ble b a

theorem intLeBool_eq_true (a b : Int) : intLeBool a b = true ↔ a ≤ b := by
  cases a <;> cases b <;> simp [intLeBool, Nat.ble_eq] <;> omega

/-- Fast strict `Int` comparison `a < b`. -/
def intLtBool (a b : Int) : Bool := intLeBool (a + 1) b

theorem intLtBool_eq_true (a b : Int) : intLtBool a b = true ↔ a < b := by
  simpa [intLtBool, Int.add_one_le_iff] using intLeBool_eq_true (a + 1) b

/-- Non-negative `Int` absolute value (`|a|`). -/
def intAbs : Int → Int
  | Int.ofNat a => Int.ofNat a
  | Int.negSucc a => Int.ofNat (a + 1)

theorem intAbs_cast (a : Int) : ((intAbs a : Int) : ℝ) = |(a : ℝ)| := by
  cases a with
  | ofNat n =>
      simp [intAbs, abs_of_nonneg (Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
  | negSucc n =>
      have h1 : (0 : ℝ) ≤ (n : ℝ) + 1 := by positivity
      have hcast : ((Int.negSucc n : Int) : ℝ) = -((n : ℝ) + 1) := by
        rw [Int.negSucc_eq]; push_cast; ring
      rw [intAbs, hcast, abs_neg, abs_of_nonneg h1]
      push_cast; simp

/-- Pure-integer fraction pair `(num, den)` avoiding `ℚ` `Nat.gcd` reduction inside `decide`. -/
abbrev QPair := Int × Int

namespace QPair

/-- Cast `QPair` to `ℝ`. -/
noncomputable def toReal (a : QPair) : ℝ := (a.1 : ℝ) / (a.2 : ℝ)

/-- Cast `QPair` to `ℚ`. -/
def toRat (a : QPair) : ℚ := (a.1 : ℚ) / (a.2 : ℚ)

lemma toRat_cast (a : QPair) : (a.toRat : ℝ) = a.toReal := by
  simp [toRat, toReal]

/-- Strict denominator positivity `0 < den`. -/
def posDen (a : QPair) : Bool := intLtBool 0 a.2

theorem posDen_pos {a : QPair} (h : posDen a = true) : (0 : ℝ) < (a.2 : ℝ) := by
  exact_mod_cast (intLtBool_eq_true 0 a.2).mp h

/-- Non-negativity `0 ≤ a` (assuming `0 < a.2`). -/
def nonneg (a : QPair) : Bool := posDen a && intLeBool 0 a.1

/-- Strict positivity `0 < a` (assuming `0 < a.2`). -/
def pos (a : QPair) : Bool := posDen a && intLtBool 0 a.1

/-- Order comparison `a ≤ b` (assuming `0 < a.2`, `0 < b.2`). -/
def le (a b : QPair) : Bool := posDen a && posDen b && intLeBool (a.1 * b.2) (b.1 * a.2)

/-- Strict order comparison `a < b` (assuming `0 < a.2`, `0 < b.2`). -/
def lt (a b : QPair) : Bool := posDen a && posDen b && intLtBool (a.1 * b.2) (b.1 * a.2)

/-- Fraction equality `a == b` (assuming `0 < a.2`, `0 < b.2`). -/
def eqv (a b : QPair) : Bool := posDen a && posDen b && ((a.1 * b.2) == (b.1 * a.2))

def add (a b : QPair) : QPair := (a.1 * b.2 + b.1 * a.2, a.2 * b.2)
def sub (a b : QPair) : QPair := (a.1 * b.2 - b.1 * a.2, a.2 * b.2)
def mul (a b : QPair) : QPair := (a.1 * b.1, a.2 * b.2)
def divPos (a b : QPair) : QPair := (a.1 * b.2, a.2 * b.1)
def pow (a : QPair) (k : ℕ) : QPair := (a.1 ^ k, a.2 ^ k)
def ofNat (n : ℕ) : QPair := (Int.ofNat n, 1)
def ofInt (n : Int) : QPair := (n, 1)

theorem nonneg_toReal {a : QPair} (h : nonneg a = true) : 0 ≤ a.toReal := by
  simp only [nonneg, Bool.and_eq_true] at h
  exact div_nonneg (by exact_mod_cast (intLeBool_eq_true 0 a.1).mp h.2) (posDen_pos h.1).le

theorem pos_toReal {a : QPair} (h : pos a = true) : 0 < a.toReal := by
  simp only [pos, Bool.and_eq_true] at h
  exact div_pos (by exact_mod_cast (intLtBool_eq_true 0 a.1).mp h.2) (posDen_pos h.1)

theorem le_toReal {a b : QPair} (h : le a b = true) : a.toReal ≤ b.toReal := by
  simp only [le, Bool.and_eq_true] at h
  have ha := posDen_pos h.1.1
  have hb := posDen_pos h.1.2
  have hmul : (a.1 : ℝ) * (b.2 : ℝ) ≤ (b.1 : ℝ) * (a.2 : ℝ) := by
    exact_mod_cast (intLeBool_eq_true _ _).mp h.2
  exact (div_le_div_iff₀ ha hb).mpr hmul

theorem lt_toReal {a b : QPair} (h : lt a b = true) : a.toReal < b.toReal := by
  simp only [lt, Bool.and_eq_true] at h
  have ha := posDen_pos h.1.1
  have hb := posDen_pos h.1.2
  have hmul : (a.1 : ℝ) * (b.2 : ℝ) < (b.1 : ℝ) * (a.2 : ℝ) := by
    exact_mod_cast (intLtBool_eq_true _ _).mp h.2
  exact (div_lt_div_iff₀ ha hb).mpr hmul

theorem eqv_toReal {a b : QPair} (h : eqv a b = true) : a.toReal = b.toReal := by
  simp only [eqv, Bool.and_eq_true, beq_iff_eq] at h
  have ha := posDen_pos h.1.1
  have hb := posDen_pos h.1.2
  have hmul : (a.1 : ℝ) * (b.2 : ℝ) = (b.1 : ℝ) * (a.2 : ℝ) := by exact_mod_cast h.2
  exact (div_eq_div_iff ha.ne' hb.ne').mpr hmul

theorem add_posDen {a b : QPair} (ha : posDen a = true) (hb : posDen b = true) :
    posDen (add a b) = true := by
  dsimp only [posDen]; rw [intLtBool_eq_true]
  exact Int.mul_pos ((intLtBool_eq_true 0 a.2).mp ha) ((intLtBool_eq_true 0 b.2).mp hb)

theorem sub_posDen {a b : QPair} (ha : posDen a = true) (hb : posDen b = true) :
    posDen (sub a b) = true := add_posDen ha hb

theorem mul_posDen {a b : QPair} (ha : posDen a = true) (hb : posDen b = true) :
    posDen (mul a b) = true := add_posDen ha hb

theorem divPos_posDen {a b : QPair} (ha : posDen a = true) (hb : pos b = true) :
    posDen (divPos a b) = true := by
  simp only [pos, Bool.and_eq_true] at hb
  dsimp only [posDen]; rw [intLtBool_eq_true]
  exact Int.mul_pos ((intLtBool_eq_true 0 a.2).mp ha) ((intLtBool_eq_true 0 b.1).mp hb.2)

theorem pow_posDen {a : QPair} (ha : posDen a = true) (k : ℕ) : posDen (pow a k) = true := by
  dsimp only [posDen]; rw [intLtBool_eq_true]
  exact Int.pow_pos ((intLtBool_eq_true 0 a.2).mp ha)

theorem add_toReal {a b : QPair} (ha : posDen a = true) (hb : posDen b = true) :
    (add a b).toReal = a.toReal + b.toReal := by
  have haR := (posDen_pos ha).ne'
  have hbR := (posDen_pos hb).ne'
  dsimp [add, toReal]; push_cast; field_simp [haR, hbR]

theorem sub_toReal {a b : QPair} (ha : posDen a = true) (hb : posDen b = true) :
    (sub a b).toReal = a.toReal - b.toReal := by
  have haR := (posDen_pos ha).ne'
  have hbR := (posDen_pos hb).ne'
  dsimp [sub, toReal]; push_cast; field_simp [haR, hbR]

theorem mul_toReal (a b : QPair) : (mul a b).toReal = a.toReal * b.toReal := by
  dsimp [mul, toReal]; push_cast; ring

theorem divPos_toReal (a b : QPair) : (divPos a b).toReal = a.toReal / b.toReal := by
  dsimp [divPos, toReal]; push_cast
  simp only [div_eq_mul_inv, mul_inv, inv_inv]; ring

theorem pow_toReal (a : QPair) (k : ℕ) : (pow a k).toReal = a.toReal ^ k := by
  dsimp [pow, toReal]; push_cast; rw [div_pow]

end QPair

end FastIntRat

/-! ### Part 2: Alternating Taylor Bounds (`exp (-u)`, `log (1 + u)`), Gamma, Root-Free Powers & `c_ω(p)` -/

section TaylorAndRoots

/-- `k`-th alternating Taylor term `(-u)^k / k!` over `ℚ`. -/
def expNegTerm (k : ℕ) (u : ℚ) : ℚ := (-u) ^ k / (k.factorial : ℚ)

/-- Alternating Taylor partial sum of `exp (-u)` up to order `N - 1` over `ℚ`. -/
def expNegPartial (N : ℕ) (u : ℚ) : ℚ := ∑ k ∈ Finset.range N, expNegTerm k u

/-- Real counterpart of `expNegPartial`. -/
noncomputable def expNegPartialR (N : ℕ) (x : ℝ) : ℝ :=
  ∑ k ∈ Finset.range N, (-x) ^ k / (k.factorial : ℝ)

lemma expNegPartial_cast (N : ℕ) (u : ℚ) :
    ((expNegPartial N u : ℚ) : ℝ) = expNegPartialR N (u : ℝ) := by
  simp [expNegPartial, expNegTerm, expNegPartialR]

/-- Recursive pure-`Int` alternating Taylor sum for `exp (-u)` up to `N - 1`. -/
def expNegPartialP : ℕ → QPair → QPair
  | 0, _ => (0, 1)
  | k + 1, u => (expNegPartialP k u).add ((-u.1) ^ k, u.2 ^ k * Int.ofNat k.factorial)

lemma expNegPartialP_posDen (u : QPair) (hu : u.posDen = true) :
    ∀ N : ℕ, (expNegPartialP N u).posDen = true
  | 0 => by simp [expNegPartialP]; decide
  | k + 1 => by
      refine QPair.add_posDen (expNegPartialP_posDen u hu k) ?_
      dsimp only [QPair.posDen]; rw [intLtBool_eq_true]
      have hu2 : 0 < u.2 := (intLtBool_eq_true 0 u.2).mp hu
      have hpow : 0 < u.2 ^ k := Int.pow_pos hu2
      have hfac : 0 < Int.ofNat k.factorial := by
        change 0 < (k.factorial : Int); exact_mod_cast Nat.factorial_pos k
      exact Int.mul_pos hpow hfac

lemma expNegPartialP_toReal (u : QPair) (hu : u.posDen = true) :
    ∀ N : ℕ, (expNegPartialP N u).toReal = expNegPartialR N u.toReal
  | 0 => by simp [expNegPartialP, expNegPartialR, QPair.toReal]
  | k + 1 => by
      have hk_den : (u.2 ^ k * Int.ofNat k.factorial > 0) := by
        have hu2 : 0 < u.2 := (intLtBool_eq_true 0 u.2).mp hu
        have hfac : 0 < Int.ofNat k.factorial := by
          change 0 < (k.factorial : Int); exact_mod_cast Nat.factorial_pos k
        exact Int.mul_pos (Int.pow_pos hu2) hfac
      have hterm_den : QPair.posDen ((-u.1) ^ k, u.2 ^ k * Int.ofNat k.factorial) = true := by
        dsimp only [QPair.posDen]; exact (intLtBool_eq_true 0 _).mpr hk_den
      have h_rhs : expNegPartialR (k + 1) u.toReal =
          expNegPartialR k u.toReal + (-u.toReal) ^ k / (k.factorial : ℝ) := by
        unfold expNegPartialR; rw [Finset.sum_range_succ]
      rw [expNegPartialP, QPair.add_toReal (expNegPartialP_posDen u hu k) hterm_den,
        expNegPartialP_toReal u hu k, h_rhs]
      congr 1
      dsimp [QPair.toReal]
      have huR : (u.2 : ℝ) ≠ 0 := (QPair.posDen_pos hu).ne'
      have hfacR : (k.factorial : ℝ) ≠ 0 := by positivity
      push_cast
      rw [← neg_div, div_pow, div_div]

private lemma expNegPartialR_zero (N : ℕ) (hN : 0 < N) : expNegPartialR N 0 = 1 := by
  unfold expNegPartialR
  rcases Nat.exists_eq_succ_of_ne_zero hN.ne' with ⟨m, rfl⟩
  rw [Finset.sum_range_succ']
  simp

private lemma hasDerivAt_expNegPartialR (m : ℕ) (t : ℝ) :
    HasDerivAt (expNegPartialR (m + 1)) (-expNegPartialR m t) t := by
  unfold expNegPartialR
  have hfn : (fun x : ℝ => ∑ k ∈ Finset.range (m + 1), (-x) ^ k / (k.factorial : ℝ)) =
      fun x : ℝ => (1 : ℝ) + ∑ k ∈ Finset.range m, (-x) ^ (k + 1) / ((k + 1).factorial : ℝ) := by
    ext x
    rw [Finset.sum_range_succ']
    simp [add_comm]
  rw [hfn]
  have h0 : HasDerivAt (fun _ : ℝ => (1 : ℝ)) 0 t := hasDerivAt_const t _
  have h_sum : HasDerivAt
      (fun x : ℝ => ∑ k ∈ Finset.range m, (-x) ^ (k + 1) / ((k + 1).factorial : ℝ))
      (∑ k ∈ Finset.range m, -((-t) ^ k / (k.factorial : ℝ))) t := by
    refine HasDerivAt.fun_sum (fun k _ => ?_)
    have hpow : HasDerivAt (fun x : ℝ => (-x) ^ (k + 1))
        (((k + 1 : ℕ) : ℝ) * (-t) ^ k * (-1)) t := by
      simpa only [Nat.add_sub_cancel] using (hasDerivAt_neg t).fun_pow (k + 1)
    have hdiv := hpow.div_const (((k + 1).factorial : ℕ) : ℝ)
    convert hdiv using 1
    have hfac : ((k + 1).factorial : ℝ) = ((k + 1 : ℕ) : ℝ) * (k.factorial : ℝ) := by
      exact_mod_cast Nat.factorial_succ k
    rw [hfac]
    have hk1 : ((k + 1 : ℕ) : ℝ) ≠ 0 := by positivity
    field_simp [hk1]
  convert (h0.add h_sum) using 1
  simp [Finset.sum_neg_distrib, expNegPartialR]

private lemma expNegPartialR_alt_bounds :
    ∀ m : ℕ, ∀ x : ℝ, 0 ≤ x →
      (Even m → expNegPartialR m x ≤ Real.exp (-x)) ∧
      (Odd m → Real.exp (-x) ≤ expNegPartialR m x)
  | 0, x, _ => by
      refine ⟨fun _ => ?_, fun hodd => False.elim ((Nat.not_odd_zero) hodd)⟩
      simp [expNegPartialR, (Real.exp_pos (-x)).le]
  | m + 1, x, hx => by
      have ih := expNegPartialR_alt_bounds m
      have hderiv : ∀ t ∈ uIcc 0 x,
          HasDerivAt (fun s => Real.exp (-s) - expNegPartialR (m + 1) s)
            (-(Real.exp (-t) - expNegPartialR m t)) t := by
        intro t _
        have h1 : HasDerivAt (fun s : ℝ => Real.exp (-s)) (-Real.exp (-t)) t := by
          have := (hasDerivAt_id t).neg.exp
          simpa using this
        have h2 := hasDerivAt_expNegPartialR m t
        convert h1.sub h2 using 1
        ring
      have hcont : Continuous (fun t : ℝ => -(Real.exp (-t) - expNegPartialR m t)) := by
        refine Continuous.neg (Continuous.sub (Real.continuous_exp.comp continuous_neg) ?_)
        unfold expNegPartialR
        exact continuous_finset_sum _ (fun k _ => (continuous_neg.pow k).div_const _)
      have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv (hcont.intervalIntegrable 0 x)
      have h0val : Real.exp (-(0 : ℝ)) - expNegPartialR (m + 1) 0 = 0 := by
        simp [expNegPartialR_zero (m + 1) (Nat.succ_pos m)]
      rw [h0val, sub_zero] at hftc
      refine ⟨fun heven => ?_, fun hodd => ?_⟩
      · have hm_odd : Odd m := Nat.not_even_iff_odd.mp (Nat.even_add_one.mp heven)
        have h_nonneg : 0 ≤ ∫ t in (0 : ℝ)..x, -(Real.exp (-t) - expNegPartialR m t) := by
          refine intervalIntegral.integral_nonneg hx (fun t ht => ?_)
          exact neg_nonneg.mpr (sub_nonpos.mpr ((ih t ht.1).2 hm_odd))
        rw [hftc] at h_nonneg
        linarith
      · have hm_even : Even m := Nat.not_odd_iff_even.mp (Nat.odd_add_one.mp hodd)
        have h_nonpos : ∫ t in (0 : ℝ)..x, -(Real.exp (-t) - expNegPartialR m t) ≤ 0 := by
          have h1 : 0 ≤ ∫ t in (0 : ℝ)..x, (Real.exp (-t) - expNegPartialR m t) := by
            refine intervalIntegral.integral_nonneg hx (fun t ht => ?_)
            exact sub_nonneg.mpr ((ih t ht.1).1 hm_even)
          have hneg : ∫ t in (0 : ℝ)..x, -(Real.exp (-t) - expNegPartialR m t) =
              -∫ t in (0 : ℝ)..x, (Real.exp (-t) - expNegPartialR m t) :=
            intervalIntegral.integral_neg
          linarith
        rw [hftc] at h_nonpos
        linarith

theorem expNegPartial_even_le {n : ℕ} {x : ℝ} (hx : 0 ≤ x) :
    expNegPartialR (2 * n) x ≤ Real.exp (-x) :=
  (expNegPartialR_alt_bounds (2 * n) x hx).1 (even_two_mul n)

theorem expNegPartial_odd_ge {n : ℕ} {x : ℝ} (hx : 0 ≤ x) :
    Real.exp (-x) ≤ expNegPartialR (2 * n + 1) x :=
  (expNegPartialR_alt_bounds (2 * n + 1) x hx).2 ⟨n, rfl⟩

/-- Verified rational interval enclosure of `Real.exp (-x)` on non-negative interval `I`. -/
def RatInterval.expNeg (n : ℕ) (I : RatInterval) : RatInterval :=
  if 0 ≤ I.lo then
    RatInterval.mkSafe (expNegPartial (2 * n) I.hi) (expNegPartial (2 * n + 1) I.lo)
  else RatInterval.const 0

theorem RatInterval.mem_expNeg {n : ℕ} {I : RatInterval} {x : ℝ}
    (hx : I.mem x) (h0 : 0 ≤ I.lo) :
    (I.expNeg n).mem (Real.exp (-x)) := by
  have hx0 : 0 ≤ x := le_trans (by exact_mod_cast h0) hx.1
  have hlo0 : (0 : ℝ) ≤ (I.lo : ℝ) := by exact_mod_cast h0
  have hhi0 : (0 : ℝ) ≤ (I.hi : ℝ) := le_trans hx0 hx.2
  have hlo_b : (expNegPartial (2 * n) I.hi : ℝ) ≤ Real.exp (-x) := by
    calc (expNegPartial (2 * n) I.hi : ℝ)
        = expNegPartialR (2 * n) (I.hi : ℝ) := expNegPartial_cast _ _
      _ ≤ Real.exp (-(I.hi : ℝ)) := expNegPartial_even_le hhi0
      _ ≤ Real.exp (-x) := Real.exp_le_exp.mpr (neg_le_neg hx.2)
  have hhi_b : Real.exp (-x) ≤ (expNegPartial (2 * n + 1) I.lo : ℝ) := by
    calc Real.exp (-x)
        ≤ Real.exp (-(I.lo : ℝ)) := Real.exp_le_exp.mpr (neg_le_neg hx.1)
      _ ≤ expNegPartialR (2 * n + 1) (I.lo : ℝ) := expNegPartial_odd_ge hlo0
      _ = (expNegPartial (2 * n + 1) I.lo : ℝ) := (expNegPartial_cast _ _).symm
  simpa [RatInterval.expNeg, h0] using RatInterval.mem_mkSafe hlo_b hhi_b

/-- `k`-th alternating Taylor term `(-1)^k u^{k+1} / (k+1)` for `log (1 + u)` over `ℚ`. -/
def log1pTerm (k : ℕ) (u : ℚ) : ℚ := (-1 : ℚ) ^ k * u ^ (k + 1) / ((k + 1 : ℕ) : ℚ)

/-- Alternating Taylor partial sum of `log (1 + u)` over `ℚ`. -/
def log1pPartial (N : ℕ) (u : ℚ) : ℚ := ∑ k ∈ Finset.range N, log1pTerm k u

/-- Real counterpart of `log1pPartial`. -/
noncomputable def log1pPartialR (N : ℕ) (x : ℝ) : ℝ :=
  ∑ k ∈ Finset.range N, (-1 : ℝ) ^ k * x ^ (k + 1) / ((k + 1 : ℕ) : ℝ)

lemma log1pPartial_cast (N : ℕ) (u : ℚ) :
    ((log1pPartial N u : ℚ) : ℝ) = log1pPartialR N (u : ℝ) := by
  simp [log1pPartial, log1pTerm, log1pPartialR]

private lemma hasDerivAt_log1pPartialR (N : ℕ) (t : ℝ) :
    HasDerivAt (log1pPartialR N) (∑ k ∈ Finset.range N, (-t) ^ k) t := by
  unfold log1pPartialR
  refine HasDerivAt.fun_sum (fun k _ => ?_)
  have hpow : HasDerivAt (fun x : ℝ => (-1 : ℝ) ^ k * x ^ (k + 1))
      ((-1 : ℝ) ^ k * (((k + 1 : ℕ) : ℝ) * t ^ k)) t := by
    simpa only [id_eq, Nat.add_sub_cancel, mul_one] using
      ((hasDerivAt_id t).fun_pow (k + 1)).const_mul ((-1 : ℝ) ^ k)
  convert hpow.div_const ((k + 1 : ℕ) : ℝ) using 1
  have hk : ((k + 1 : ℕ) : ℝ) ≠ 0 := by positivity
  field_simp [hk]
  rw [← mul_pow, neg_one_mul]

theorem log1pPartial_alt_bounds (N : ℕ) {x : ℝ} (hx : 0 ≤ x) :
    (Even N → log1pPartialR N x ≤ Real.log (1 + x)) ∧
    (Odd N → Real.log (1 + x) ≤ log1pPartialR N x) := by
  have hderiv : ∀ t ∈ uIcc 0 x,
      HasDerivAt (fun s => Real.log (1 + s) - log1pPartialR N s)
        ((-t) ^ N / (1 + t)) t := by
    intro t ht
    have ht0 : 0 ≤ t := by rw [uIcc_of_le hx] at ht; exact ht.1
    have ht1 : 1 + t ≠ 0 := by linarith
    have hlog : HasDerivAt (fun s : ℝ => Real.log (1 + s)) (1 / (1 + t)) t := by
      have harg : HasDerivAt (fun s : ℝ => 1 + s) 1 t := by
        simpa using (hasDerivAt_const t (1 : ℝ)).fun_add (hasDerivAt_id t)
      convert harg.log ht1 using 1
    convert hlog.sub (hasDerivAt_log1pPartialR N t) using 1
    have hgeom : (∑ k ∈ Finset.range N, (-t) ^ k) * ((-t) - 1) = (-t) ^ N - 1 :=
      geom_sum_mul (-t) N
    have h_alg : (1 + t) * ∑ k ∈ Finset.range N, (-t) ^ k = 1 - (-t) ^ N := by
      linarith [hgeom]
    field_simp [ht1]
    linarith [h_alg]
  have hcont : ContinuousOn (fun t : ℝ => (-t) ^ N / (1 + t)) (uIcc 0 x) := by
    rw [uIcc_of_le hx]
    refine ContinuousOn.div (continuous_neg.pow N).continuousOn
      (continuous_const.add continuous_id).continuousOn (fun t ht => by linarith [ht.1])
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv (hcont.intervalIntegrable)
  have h0val : Real.log (1 + (0 : ℝ)) - log1pPartialR N 0 = 0 := by
    simp [log1pPartialR]
  rw [h0val, sub_zero] at hftc
  refine ⟨fun heven => ?_, fun hodd => ?_⟩
  · have h_nonneg : 0 ≤ ∫ t in (0 : ℝ)..x, (-t) ^ N / (1 + t) := by
      refine intervalIntegral.integral_nonneg hx (fun t ht => ?_)
      have hpow : (-t) ^ N = t ^ N := heven.neg_pow t
      rw [hpow]
      exact div_nonneg (pow_nonneg ht.1 N) (by linarith [ht.1])
    linarith [hftc]
  · have h_nonpos : ∫ t in (0 : ℝ)..x, (-t) ^ N / (1 + t) ≤ 0 := by
      have h1 : 0 ≤ ∫ t in (0 : ℝ)..x, -((-t) ^ N / (1 + t)) := by
        refine intervalIntegral.integral_nonneg hx (fun t ht => ?_)
        have hpow : (-t) ^ N = -(t ^ N) := hodd.neg_pow t
        rw [hpow, neg_div, neg_neg]
        exact div_nonneg (pow_nonneg ht.1 N) (by linarith [ht.1])
      rw [intervalIntegral.integral_neg] at h1
      linarith
    linarith [hftc]

theorem log1pPartial_even_le {n : ℕ} {x : ℝ} (hx : 0 ≤ x) :
    log1pPartialR (2 * n) x ≤ Real.log (1 + x) :=
  (log1pPartial_alt_bounds (2 * n) hx).1 (even_two_mul n)

theorem log1pPartial_odd_ge {n : ℕ} {x : ℝ} (hx : 0 ≤ x) :
    Real.log (1 + x) ≤ log1pPartialR (2 * n + 1) x :=
  (log1pPartial_alt_bounds (2 * n + 1) hx).2 ⟨n, rfl⟩

/-- Verified rational interval enclosure of `Real.log (1 + x)` on non-negative interval `I`. -/
def RatInterval.log1p (n : ℕ) (I : RatInterval) : RatInterval :=
  if 0 ≤ I.lo then
    RatInterval.mkSafe (log1pPartial (2 * n) I.lo) (log1pPartial (2 * n + 1) I.hi)
  else RatInterval.const 0

theorem RatInterval.mem_log1p {n : ℕ} {I : RatInterval} {x : ℝ}
    (hx : I.mem x) (h0 : 0 ≤ I.lo) :
    (I.log1p n).mem (Real.log (1 + x)) := by
  have hx0 : 0 ≤ x := le_trans (by exact_mod_cast h0) hx.1
  have hlo0 : (0 : ℝ) ≤ (I.lo : ℝ) := by exact_mod_cast h0
  have hhi0 : (0 : ℝ) ≤ (I.hi : ℝ) := le_trans hx0 hx.2
  have hlo_b : (log1pPartial (2 * n) I.lo : ℝ) ≤ Real.log (1 + x) := by
    calc (log1pPartial (2 * n) I.lo : ℝ)
        = log1pPartialR (2 * n) (I.lo : ℝ) := log1pPartial_cast _ _
      _ ≤ Real.log (1 + (I.lo : ℝ)) := log1pPartial_even_le hlo0
      _ ≤ Real.log (1 + x) := Real.log_le_log (by linarith) (by linarith [hx.1])
  have hhi_b : Real.log (1 + x) ≤ (log1pPartial (2 * n + 1) I.hi : ℝ) := by
    calc Real.log (1 + x)
        ≤ Real.log (1 + (I.hi : ℝ)) := Real.log_le_log (by linarith) (by linarith [hx.2])
      _ ≤ log1pPartialR (2 * n + 1) (I.hi : ℝ) := log1pPartial_odd_ge hhi0
      _ = (log1pPartial (2 * n + 1) I.hi : ℝ) := (log1pPartial_cast _ _).symm
  simpa [RatInterval.log1p, h0] using RatInterval.mem_mkSafe hlo_b hhi_b

/-- Taylor sum `∑_{k < N} (-M)^k / (k! * (k + ω))` over `ℚ`. -/
def gammaPartialSum (N : ℕ) (M ω : ℚ) : ℚ :=
  ∑ k ∈ Finset.range N, (-M) ^ k / ((k.factorial : ℚ) * ((k : ℚ) + ω))

/-- Pure-`Int` fraction version of `gammaPartialSum` for fast kernel `decide`. -/
def gammaPartialSumP : ℕ → QPair → QPair → QPair
  | 0, _, _ => (0, 1)
  | k + 1, M, ω =>
      let denom := M.2 ^ k * Int.ofNat k.factorial * (Int.ofNat k * ω.2 + ω.1)
      let num := (-M.1) ^ k * ω.2
      (gammaPartialSumP k M ω).add (num, denom)

lemma gammaPartialSumP_posDen (M ω : QPair) (hM : M.posDen = true) (hω : ω.pos = true) :
    ∀ N : ℕ, (gammaPartialSumP N M ω).posDen = true
  | 0 => by simp [gammaPartialSumP]; decide
  | k + 1 => by
      refine QPair.add_posDen (gammaPartialSumP_posDen M ω hM hω k) ?_
      dsimp only [QPair.posDen]; rw [intLtBool_eq_true]
      simp only [QPair.pos, Bool.and_eq_true] at hω
      have hM2 : 0 < M.2 := (intLtBool_eq_true 0 M.2).mp hM
      have hω1 : 0 < ω.1 := (intLtBool_eq_true 0 ω.1).mp hω.2
      have hω2 : 0 < ω.2 := (intLtBool_eq_true 0 ω.2).mp hω.1
      have hk_nn : 0 ≤ Int.ofNat k * ω.2 := Int.mul_nonneg (Int.ofNat_nonneg k) hω2.le
      have hfac : 0 < Int.ofNat k.factorial := by
        change 0 < (k.factorial : Int); exact_mod_cast Nat.factorial_pos k
      exact Int.mul_pos (Int.mul_pos (Int.pow_pos hM2) hfac)
        (by omega)

lemma gammaPartialSumP_toReal (M ω : QPair) (hM : M.posDen = true) (hω : ω.pos = true) :
    ∀ N : ℕ, (gammaPartialSumP N M ω).toReal =
      ∑ k ∈ Finset.range N, (-M.toReal) ^ k / ((k.factorial : ℝ) * ((k : ℝ) + ω.toReal))
  | 0 => by simp [gammaPartialSumP, QPair.toReal]
  | k + 1 => by
      simp only [QPair.pos, Bool.and_eq_true] at hω
      have hM2 : 0 < M.2 := (intLtBool_eq_true 0 M.2).mp hM
      have hω1 : 0 < ω.1 := (intLtBool_eq_true 0 ω.1).mp hω.2
      have hω2 : 0 < ω.2 := (intLtBool_eq_true 0 ω.2).mp hω.1
      have hterm_den : QPair.posDen
          ((-M.1) ^ k * ω.2, M.2 ^ k * Int.ofNat k.factorial * (Int.ofNat k * ω.2 + ω.1)) = true := by
        dsimp only [QPair.posDen]; rw [intLtBool_eq_true]
        have hk_nn : 0 ≤ Int.ofNat k * ω.2 := Int.mul_nonneg (Int.ofNat_nonneg k) hω2.le
        have hfac : 0 < Int.ofNat k.factorial := by
          change 0 < (k.factorial : Int); exact_mod_cast Nat.factorial_pos k
        exact Int.mul_pos (Int.mul_pos (Int.pow_pos hM2) hfac)
          (by omega)
      have hω_full : ω.pos = true := by simp [QPair.pos, hω]
      have h_rhs :
          (∑ j ∈ Finset.range (k + 1), (-M.toReal) ^ j / ((j.factorial : ℝ) * ((j : ℝ) + ω.toReal))) =
          (∑ j ∈ Finset.range k, (-M.toReal) ^ j / ((j.factorial : ℝ) * ((j : ℝ) + ω.toReal))) +
            (-M.toReal) ^ k / ((k.factorial : ℝ) * ((k : ℝ) + ω.toReal)) := by
        rw [Finset.sum_range_succ]
      rw [gammaPartialSumP, QPair.add_toReal (gammaPartialSumP_posDen M ω hM hω_full k) hterm_den,
        gammaPartialSumP_toReal M ω hM hω_full k, h_rhs]
      congr 1
      dsimp [QPair.toReal]
      have hM2R : (M.2 : ℝ) ≠ 0 := (QPair.posDen_pos hM).ne'
      have hω2R : (ω.2 : ℝ) ≠ 0 := (QPair.posDen_pos hω.1).ne'
      have hω1R : (0 : ℝ) < (ω.1 : ℝ) := by exact_mod_cast hω1
      have h_lin : (k : ℝ) * (ω.2 : ℝ) + (ω.1 : ℝ) ≠ 0 := by positivity
      have hfacR : (k.factorial : ℝ) ≠ 0 := by positivity
      push_cast
      rw [← neg_div, div_pow]
      field_simp [hM2R, hω2R, h_lin, hfacR]

/-- Pure analytic lower bound for `Real.Gamma ω` from truncating `[0, M]` and even `exp (-t)` Taylor. -/
theorem gamma_lower_bound_of_expNeg (n : ℕ) {M ω : ℝ} (hM : 0 < M) (hω : 0 < ω) :
    M ^ ω * (∑ k ∈ Finset.range (2 * n), (-M) ^ k / ((k.factorial : ℝ) * ((k : ℝ) + ω))) ≤
      Real.Gamma ω := by
  rw [Real.Gamma_eq_integral hω]
  have hint_Ioi := Real.GammaIntegral_convergent hω
  have h_nonneg_ae : 0 ≤ᵐ[volume.restrict (Ioi (0 : ℝ))]
      (fun t => Real.exp (-t) * t ^ (ω - 1)) := by
    refine ae_restrict_of_forall_mem measurableSet_Ioi (fun t ht => ?_)
    exact mul_nonneg (Real.exp_pos _).le (Real.rpow_nonneg (le_of_lt ht) _)
  have h_le_set : (Ioc (0 : ℝ) M : Set ℝ) ≤ᵐ[volume] Ioi (0 : ℝ) :=
    Eventually.of_forall (fun _ hx => hx.1)
  have h_mono_set :
      ∫ t in Ioc (0 : ℝ) M, Real.exp (-t) * t ^ (ω - 1) ≤
        ∫ t in Ioi (0 : ℝ), Real.exp (-t) * t ^ (ω - 1) :=
    setIntegral_mono_set hint_Ioi h_nonneg_ae h_le_set
  have h_exp_int : IntervalIntegrable (fun t => Real.exp (-t) * t ^ (ω - 1)) volume 0 M :=
    (intervalIntegrable_iff_integrableOn_Ioc_of_le hM.le).mpr
      (hint_Ioi.mono_set Ioc_subset_Ioi_self)
  have h_term_int : ∀ k ∈ Finset.range (2 * n),
      IntervalIntegrable (fun t : ℝ => ((-1 : ℝ) ^ k / (k.factorial : ℝ)) * t ^ ((k : ℝ) + ω - 1))
        volume 0 M := by
    intro k _
    have hkω : -1 < (k : ℝ) + ω - 1 := by
      have hk0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
      linarith
    exact (intervalIntegral.intervalIntegrable_rpow' hkω).const_mul _
  have h_sum_fn : (fun t : ℝ => ∑ k ∈ Finset.range (2 * n),
      ((-1 : ℝ) ^ k / (k.factorial : ℝ)) * t ^ ((k : ℝ) + ω - 1)) =
      ∑ k ∈ Finset.range (2 * n), fun t : ℝ =>
        ((-1 : ℝ) ^ k / (k.factorial : ℝ)) * t ^ ((k : ℝ) + ω - 1) := by
    ext t; simp
  have h_sum_int : IntervalIntegrable
      (fun t : ℝ => ∑ k ∈ Finset.range (2 * n),
        ((-1 : ℝ) ^ k / (k.factorial : ℝ)) * t ^ ((k : ℝ) + ω - 1))
      volume 0 M := by
    rw [h_sum_fn]
    exact IntervalIntegrable.sum (Finset.range (2 * n)) h_term_int
  have h_le_Ioo : ∀ t ∈ Ioo (0 : ℝ) M,
      (∑ k ∈ Finset.range (2 * n),
        ((-1 : ℝ) ^ k / (k.factorial : ℝ)) * t ^ ((k : ℝ) + ω - 1)) ≤
      Real.exp (-t) * t ^ (ω - 1) := by
    intro t ht
    have ht0 : 0 < t := ht.1
    have h_eq : (∑ k ∈ Finset.range (2 * n),
        ((-1 : ℝ) ^ k / (k.factorial : ℝ)) * t ^ ((k : ℝ) + ω - 1)) =
        expNegPartialR (2 * n) t * t ^ (ω - 1) := by
      rw [expNegPartialR, Finset.sum_mul]
      refine Finset.sum_congr rfl (fun k _ => ?_)
      have hrpow : t ^ ((k : ℝ) + ω - 1) = t ^ k * t ^ (ω - 1) := by
        have hadd : (k : ℝ) + ω - 1 = (k : ℝ) + (ω - 1) := by ring
        rw [hadd, Real.rpow_add ht0, Real.rpow_natCast]
      rw [hrpow, neg_eq_neg_one_mul t, mul_pow]
      ring
    rw [h_eq]
    exact mul_le_mul_of_nonneg_right (expNegPartial_even_le ht0.le) (Real.rpow_nonneg ht0.le _)
  have h_int_mono :
      (∫ t in (0 : ℝ)..M, ∑ k ∈ Finset.range (2 * n),
        ((-1 : ℝ) ^ k / (k.factorial : ℝ)) * t ^ ((k : ℝ) + ω - 1)) ≤
      ∫ t in (0 : ℝ)..M, Real.exp (-t) * t ^ (ω - 1) :=
    intervalIntegral.integral_mono_on_of_le_Ioo hM.le h_sum_int h_exp_int h_le_Ioo
  have h_int_eval :
      (∫ t in (0 : ℝ)..M, ∑ k ∈ Finset.range (2 * n),
        ((-1 : ℝ) ^ k / (k.factorial : ℝ)) * t ^ ((k : ℝ) + ω - 1)) =
      M ^ ω * ∑ k ∈ Finset.range (2 * n), (-M) ^ k / ((k.factorial : ℝ) * ((k : ℝ) + ω)) := by
    rw [intervalIntegral.integral_finsetSum h_term_int, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [intervalIntegral.integral_const_mul]
    have hkω : -1 < (k : ℝ) + ω - 1 := by
      have hk0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
      linarith
    have hpow := integral_rpow (a := (0 : ℝ)) (b := M) (Or.inl hkω)
    have h_exp : (k : ℝ) + ω - 1 + 1 = (k : ℝ) + ω := by ring
    have h_pos : 0 < (k : ℝ) + ω := by
      have hk0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
      linarith
    rw [hpow, h_exp, Real.zero_rpow h_pos.ne', sub_zero, Real.rpow_add hM, Real.rpow_natCast]
    rw [neg_eq_neg_one_mul M, mul_pow]
    have hfac : (k.factorial : ℝ) ≠ 0 := by positivity
    field_simp [h_pos.ne', hfac]
  have h_ioc_eq :
      ∫ t in (0 : ℝ)..M, Real.exp (-t) * t ^ (ω - 1) =
        ∫ t in Ioc (0 : ℝ) M, Real.exp (-t) * t ^ (ω - 1) :=
    intervalIntegral.integral_of_le hM.le
  linarith [h_mono_set, h_int_mono, h_int_eval, h_ioc_eq]

/-- Root-free rational power enclosure `x ^ (k / n) ∈ [lo, hi]` over `ℝ`. -/
theorem rpow_rat_mem_of_bounds {x : ℝ} {X : RatInterval} (hX : X.mem x) (hX0 : 0 ≤ X.lo)
    {k n : ℕ} (hn : 0 < n) {lo hi : ℚ} (hlo0 : 0 ≤ lo) (hle : lo ≤ hi)
    (hl : lo ^ n ≤ X.lo ^ k) (hu : X.hi ^ k ≤ hi ^ n) :
    (⟨lo, hi, hle⟩ : RatInterval).mem (x ^ ((k : ℝ) / (n : ℝ))) := by
  have hx0 : 0 ≤ x := le_trans (by exact_mod_cast hX0) hX.1
  have hnR : (n : ℝ) ≠ 0 := by positivity
  have hpow_n : (x ^ ((k : ℝ) / (n : ℝ))) ^ n = x ^ k := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hx0, div_mul_cancel₀ _ hnR, Real.rpow_natCast]
  have hloR : (0 : ℝ) ≤ (lo : ℝ) := by exact_mod_cast hlo0
  have hhiR : (0 : ℝ) ≤ (hi : ℝ) := le_trans hloR (by exact_mod_cast hle)
  have hpow_x_ge : (lo : ℝ) ^ n ≤ (x ^ ((k : ℝ) / (n : ℝ))) ^ n := by
    rw [hpow_n]
    calc (lo : ℝ) ^ n ≤ (X.lo : ℝ) ^ k := by exact_mod_cast hl
      _ ≤ x ^ k := pow_le_pow_left₀ (by exact_mod_cast hX0) hX.1 k
  have hpow_x_le : (x ^ ((k : ℝ) / (n : ℝ))) ^ n ≤ (hi : ℝ) ^ n := by
    rw [hpow_n]
    calc x ^ k ≤ (X.hi : ℝ) ^ k := pow_le_pow_left₀ hx0 hX.2 k
      _ ≤ (hi : ℝ) ^ n := by exact_mod_cast hu
  refine ⟨?_, ?_⟩
  · exact (pow_le_pow_iff_left₀ hloR (Real.rpow_nonneg hx0 _) hn.ne').mp hpow_x_ge
  · exact (pow_le_pow_iff_left₀ (Real.rpow_nonneg hx0 _) hhiR hn.ne').mp hpow_x_le

/-- Pure-`Int` fraction root-free power check (`lo^n ≤ xLo^k` and `xHi^k ≤ hi^n`) for `decide`. -/
def checkRpowQ (xLo xHi : QPair) (k n : ℕ) (lo hi : QPair) : Bool :=
  decide (0 < n) &&
  QPair.nonneg xLo &&
  QPair.posDen xHi &&
  QPair.nonneg lo &&
  QPair.le lo hi &&
  QPair.le (QPair.pow lo n) (QPair.pow xLo k) &&
  QPair.le (QPair.pow xHi k) (QPair.pow hi n)

private lemma mem_of_checkRpowQ_clean {x : ℝ} {xLo xHi lo hi : QPair} {k n : ℕ}
    (hxLo : xLo.toReal ≤ x) (hxHi : x ≤ xHi.toReal)
    (hchk : checkRpowQ xLo xHi k n lo hi = true) :
    lo.toReal ≤ x ^ ((k : ℝ) / (n : ℝ)) ∧ x ^ ((k : ℝ) / (n : ℝ)) ≤ hi.toReal := by
  unfold checkRpowQ at hchk
  rw [Bool.and_eq_true, Bool.and_eq_true, Bool.and_eq_true, Bool.and_eq_true,
    Bool.and_eq_true, Bool.and_eq_true] at hchk
  have hn : 0 < n := of_decide_eq_true hchk.1.1.1.1.1.1
  have hx0 : 0 ≤ xLo.toReal := QPair.nonneg_toReal hchk.1.1.1.1.1.2
  have hlo0 : 0 ≤ lo.toReal := QPair.nonneg_toReal hchk.1.1.1.2
  have hleh : lo.toReal ≤ hi.toReal := QPair.le_toReal hchk.1.1.2
  have hl : (QPair.pow lo n).toReal ≤ (QPair.pow xLo k).toReal := QPair.le_toReal hchk.1.2
  have hu : (QPair.pow xHi k).toReal ≤ (QPair.pow hi n).toReal := QPair.le_toReal hchk.2
  rw [QPair.pow_toReal, QPair.pow_toReal] at hl hu
  have hx0R : 0 ≤ x := hx0.trans hxLo
  have hnR : (n : ℝ) ≠ 0 := by positivity
  have hpow_n : (x ^ ((k : ℝ) / (n : ℝ))) ^ n = x ^ k := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hx0R, div_mul_cancel₀ _ hnR, Real.rpow_natCast]
  have hpow_ge : lo.toReal ^ n ≤ (x ^ ((k : ℝ) / (n : ℝ))) ^ n := by
    rw [hpow_n]
    exact hl.trans (pow_le_pow_left₀ hx0 hxLo k)
  have hpow_le : (x ^ ((k : ℝ) / (n : ℝ))) ^ n ≤ hi.toReal ^ n := by
    rw [hpow_n]
    exact (pow_le_pow_left₀ hx0R hxHi k).trans hu
  have hhi0 : 0 ≤ hi.toReal := hlo0.trans hleh
  exact ⟨(pow_le_pow_iff_left₀ hlo0 (Real.rpow_nonneg hx0R _) hn.ne').mp hpow_ge,
    (pow_le_pow_iff_left₀ (Real.rpow_nonneg hx0R _) hhi0 hn.ne').mp hpow_le⟩

/-- Pure in-kernel rational interval formula for `cOmega p ω = p^ω * (1 - p^{-2ω})` when `p` is prime. -/
theorem cOmega_prime_eq {p : ℕ} (hp : Nat.Prime p) (ω : ℝ) :
    HilbertPolya.VonMangoldtLimit.cOmega p ω =
      (p : ℝ) ^ ω * (1 - (p : ℝ) ^ (-2 * ω)) := by
  unfold HilbertPolya.VonMangoldtLimit.cOmega
  simp [Nat.primeFactors, Nat.primeFactorsList_prime hp]

/-- Pure-`Int` decidable certificate verifying `cOmega p (k / n) ∈ [cLo, cHi]` via `QPair` arithmetic. -/
def checkPrimeCOmega (p k n k2 n2 : ℕ)
    (lo1 hi1 lo2 hi2 cLo cHi : QPair) : Bool :=
  let i2Lo := QPair.divPos (1, 1) hi2
  let i2Hi := QPair.divPos (1, 1) lo2
  let oneMinusLo := QPair.sub (1, 1) i2Hi
  let oneMinusHi := QPair.sub (1, 1) i2Lo
  Nat.Prime p &&
  QPair.pos lo2 &&
  QPair.eqv (Int.ofNat k2, Int.ofNat n2) (Int.ofNat (2 * k), Int.ofNat n) &&
  checkRpowQ (QPair.ofNat p) (QPair.ofNat p) k n lo1 hi1 &&
  checkRpowQ (QPair.ofNat p) (QPair.ofNat p) k2 n2 lo2 hi2 &&
  QPair.posDen cLo &&
  QPair.posDen cHi &&
  QPair.nonneg oneMinusLo &&
  QPair.le cLo (lo1.mul oneMinusLo) &&
  QPair.le (hi1.mul oneMinusHi) cHi

theorem mem_cOmega_of_checkPrimeCOmega {p k n k2 n2 : ℕ}
    {lo1 hi1 lo2 hi2 cLo cHi : QPair}
    (hle : cLo.toRat ≤ cHi.toRat)
    (hchk : checkPrimeCOmega p k n k2 n2 lo1 hi1 lo2 hi2 cLo cHi = true) :
    (⟨cLo.toRat, cHi.toRat, hle⟩ : RatInterval).mem
      (HilbertPolya.VonMangoldtLimit.cOmega p ((k : ℝ) / (n : ℝ))) := by
  unfold checkPrimeCOmega at hchk
  simp only [Bool.and_eq_true] at hchk
  have hp : Nat.Prime p := of_decide_eq_true hchk.1.1.1.1.1.1.1.1.1
  have hlo2_pos : QPair.pos lo2 = true := hchk.1.1.1.1.1.1.1.1.2
  have heqv : QPair.eqv (Int.ofNat k2, Int.ofNat n2) (Int.ofNat (2 * k), Int.ofNat n) = true :=
    hchk.1.1.1.1.1.1.1.2
  have hr1 : checkRpowQ (QPair.ofNat p) (QPair.ofNat p) k n lo1 hi1 = true :=
    hchk.1.1.1.1.1.1.2
  have hr2 : checkRpowQ (QPair.ofNat p) (QPair.ofNat p) k2 n2 lo2 hi2 = true :=
    hchk.1.1.1.1.1.2
  have hcLo_den : QPair.posDen cLo = true := hchk.1.1.1.1.2
  have hcHi_den : QPair.posDen cHi = true := hchk.1.1.1.2
  have h_om_nn : QPair.nonneg (QPair.sub (1, 1) (QPair.divPos (1, 1) lo2)) = true := hchk.1.1.2
  have h_lb : QPair.le cLo (lo1.mul (QPair.sub (1, 1) (QPair.divPos (1, 1) lo2))) = true := hchk.1.2
  have h_ub : QPair.le (hi1.mul (QPair.sub (1, 1) (QPair.divPos (1, 1) hi2))) cHi = true := hchk.2
  have hpR_eq : (QPair.ofNat p).toReal = (p : ℝ) := by simp [QPair.ofNat, QPair.toReal]
  have hm1 := mem_of_checkRpowQ_clean hpR_eq.le hpR_eq.ge hr1
  have hm2 := mem_of_checkRpowQ_clean hpR_eq.le hpR_eq.ge hr2
  have h_lo1_nn : 0 ≤ lo1.toReal := by
    have hr := hr1
    unfold checkRpowQ at hr
    simp only [Bool.and_eq_true] at hr
    exact QPair.nonneg_toReal hr.1.1.1.2
  have h_hi1_nn : 0 ≤ hi1.toReal := by
    have hr := hr1
    unfold checkRpowQ at hr
    simp only [Bool.and_eq_true] at hr
    exact h_lo1_nn.trans (QPair.le_toReal hr.1.1.2)
  have h_lo2_posR : 0 < lo2.toReal := QPair.pos_toReal hlo2_pos
  have h_hi2_posR : 0 < hi2.toReal := by
    have hr := hr2
    unfold checkRpowQ at hr
    simp only [Bool.and_eq_true] at hr
    exact h_lo2_posR.trans_le (QPair.le_toReal hr.1.1.2)
  have heqvR := QPair.eqv_toReal heqv
  have hexp : -2 * ((k : ℝ) / (n : ℝ)) = -((k2 : ℝ) / (n2 : ℝ)) := by
    dsimp [QPair.toReal] at heqvR
    push_cast at heqvR
    have heqvR' : (k2 : ℝ) / (n2 : ℝ) = 2 * ((k : ℝ) / (n : ℝ)) := by
      calc (k2 : ℝ) / (n2 : ℝ) = (2 * (k : ℝ)) / (n : ℝ) := heqvR
        _ = 2 * ((k : ℝ) / (n : ℝ)) := by ring
    linarith
  have hp_pos : (0 : ℝ) < (p : ℝ) := by exact_mod_cast hp.pos
  have hp_neg_eq : (p : ℝ) ^ (-2 * ((k : ℝ) / (n : ℝ))) = ((p : ℝ) ^ ((k2 : ℝ) / (n2 : ℝ)))⁻¹ := by
    rw [hexp, Real.rpow_neg hp_pos.le]
  have h_inv_bounds : hi2.toReal⁻¹ ≤ (p : ℝ) ^ (-2 * ((k : ℝ) / (n : ℝ))) ∧
      (p : ℝ) ^ (-2 * ((k : ℝ) / (n : ℝ))) ≤ lo2.toReal⁻¹ := by
    rw [hp_neg_eq]
    exact ⟨inv_anti₀ (Real.rpow_pos_of_pos hp_pos _) hm2.2,
      inv_anti₀ h_lo2_posR hm2.1⟩
  have h_om_bounds :
      (QPair.sub (1, 1) (QPair.divPos (1, 1) lo2)).toReal ≤ 1 - (p : ℝ) ^ (-2 * ((k : ℝ) / (n : ℝ))) ∧
      1 - (p : ℝ) ^ (-2 * ((k : ℝ) / (n : ℝ))) ≤ (QPair.sub (1, 1) (QPair.divPos (1, 1) hi2)).toReal := by
    have h1_den : QPair.posDen (1, 1) = true := by decide
    have hd_lo : QPair.posDen (QPair.divPos (1, 1) lo2) = true := QPair.divPos_posDen h1_den hlo2_pos
    have h_hi2_pos : QPair.pos hi2 = true := by
      simp only [QPair.pos, Bool.and_eq_true]
      have hr := hr2; unfold checkRpowQ at hr; simp only [Bool.and_eq_true] at hr
      have hleh := hr.1.1.2
      simp only [QPair.le, Bool.and_eq_true] at hleh
      refine ⟨hleh.1.2, ?_⟩
      rw [intLtBool_eq_true]
      have hlo2_d := hleh.1.1
      have hlo2_n := ((intLtBool_eq_true 0 lo2.1).mp (by
        simp only [QPair.pos, Bool.and_eq_true] at hlo2_pos; exact hlo2_pos.2))
      have hhi2_d := hleh.1.2
      have hmul : lo2.1 * hi2.2 ≤ hi2.1 * lo2.2 := (intLeBool_eq_true _ _).mp hleh.2
      have hpos_m : 0 < lo2.1 * hi2.2 := Int.mul_pos hlo2_n ((intLtBool_eq_true 0 hi2.2).mp hhi2_d)
      have hlo2_dp : 0 < lo2.2 := (intLtBool_eq_true 0 lo2.2).mp hlo2_d
      nlinarith
    have hd_hi : QPair.posDen (QPair.divPos (1, 1) hi2) = true := QPair.divPos_posDen h1_den h_hi2_pos
    rw [QPair.sub_toReal h1_den hd_lo, QPair.sub_toReal h1_den hd_hi,
      QPair.divPos_toReal, QPair.divPos_toReal]
    have h1r : QPair.toReal (1, 1) = 1 := by norm_num [QPair.toReal]
    rw [h1r]
    simp only [one_div]
    constructor <;> linarith [h_inv_bounds.1, h_inv_bounds.2]
  have h_om_lo_nn : 0 ≤ (QPair.sub (1, 1) (QPair.divPos (1, 1) lo2)).toReal :=
    QPair.nonneg_toReal h_om_nn
  have h_om_real_nn : 0 ≤ 1 - (p : ℝ) ^ (-2 * ((k : ℝ) / (n : ℝ))) :=
    h_om_lo_nn.trans h_om_bounds.1
  have h_prod_bounds :
      (lo1.mul (QPair.sub (1, 1) (QPair.divPos (1, 1) lo2))).toReal ≤
        HilbertPolya.VonMangoldtLimit.cOmega p ((k : ℝ) / (n : ℝ)) ∧
      HilbertPolya.VonMangoldtLimit.cOmega p ((k : ℝ) / (n : ℝ)) ≤
        (hi1.mul (QPair.sub (1, 1) (QPair.divPos (1, 1) hi2))).toReal := by
    rw [cOmega_prime_eq hp, QPair.mul_toReal, QPair.mul_toReal]
    exact ⟨mul_le_mul hm1.1 h_om_bounds.1 h_om_lo_nn (Real.rpow_nonneg hp_pos.le _),
      mul_le_mul hm1.2 h_om_bounds.2 h_om_real_nn h_hi1_nn⟩
  refine ⟨?_, ?_⟩
  · dsimp [RatInterval.mem]
    rw [QPair.toRat_cast]
    exact (QPair.le_toReal h_lb).trans h_prod_bounds.1
  · dsimp [RatInterval.mem]
    rw [QPair.toRat_cast]
    exact h_prod_bounds.2.trans (QPair.le_toReal h_ub)

/- Concrete in-kernel rational enclosures of `cOmega p ω` at `ω = 1/4, 7/20` for `p ∈ {2,3,5,7,11}` via `by decide`. -/

theorem cOmega_2_w0p25_in_kernel :
    (⟨17/50, 7/20, by norm_num⟩ : RatInterval).mem
      (HilbertPolya.VonMangoldtLimit.cOmega 2 ((1 : ℝ) / 4)) := by
  have hchk : checkPrimeCOmega 2 1 4 1 2
      (2973, 2500) (11893, 10000) (7071, 5000) (14143, 10000) (17, 50) (7, 20) = true := by decide
  have hm := mem_cOmega_of_checkPrimeCOmega (by norm_num [QPair.toRat]) hchk
  norm_num [QPair.toRat] at hm
  exact hm

theorem cOmega_3_w0p25_in_kernel :
    (⟨11/20, 14/25, by norm_num⟩ : RatInterval).mem
      (HilbertPolya.VonMangoldtLimit.cOmega 3 ((1 : ℝ) / 4)) := by
  have hchk : checkPrimeCOmega 3 1 4 1 2
      (329, 250) (13161, 10000) (433, 250) (17321, 10000) (11, 20) (14, 25) = true := by decide
  have hm := mem_cOmega_of_checkPrimeCOmega (by norm_num [QPair.toRat]) hchk
  norm_num [QPair.toRat] at hm
  exact hm

theorem cOmega_5_w0p25_in_kernel :
    (⟨82/100, 84/100, by norm_num⟩ : RatInterval).mem
      (HilbertPolya.VonMangoldtLimit.cOmega 5 ((1 : ℝ) / 4)) := by
  have hchk : checkPrimeCOmega 5 1 4 1 2
      (14953, 10000) (7477, 5000) (559, 250) (22361, 10000) (82, 100) (84, 100) = true := by decide
  have hm := mem_cOmega_of_checkPrimeCOmega (by norm_num [QPair.toRat]) hchk
  convert hm using 2 <;> norm_num [QPair.toRat]

theorem cOmega_7_w0p25_in_kernel :
    (⟨1, 102/100, by norm_num⟩ : RatInterval).mem
      (HilbertPolya.VonMangoldtLimit.cOmega 7 ((1 : ℝ) / 4)) := by
  have hchk : checkPrimeCOmega 7 1 4 1 2
      (3253, 2000) (8133, 5000) (26457, 10000) (13229, 5000) (1, 1) (102, 100) = true := by decide
  have hm := mem_cOmega_of_checkPrimeCOmega (by norm_num [QPair.toRat]) hchk
  convert hm using 2 <;> norm_num [QPair.toRat]

theorem cOmega_11_w0p25_in_kernel :
    (⟨126/100, 128/100, by norm_num⟩ : RatInterval).mem
      (HilbertPolya.VonMangoldtLimit.cOmega 11 ((1 : ℝ) / 4)) := by
  have hchk : checkPrimeCOmega 11 1 4 1 2
      (18211, 10000) (4553, 2500) (16583, 5000) (33167, 10000) (126, 100) (128, 100) = true := by decide
  have hm := mem_cOmega_of_checkPrimeCOmega (by norm_num [QPair.toRat]) hchk
  convert hm using 2 <;> norm_num [QPair.toRat]

theorem cOmega_2_w0p35_in_kernel :
    (⟨48/100, 50/100, by norm_num⟩ : RatInterval).mem
      (HilbertPolya.VonMangoldtLimit.cOmega 2 ((7 : ℝ) / 20)) := by
  have hchk : checkPrimeCOmega 2 7 20 7 10
      (2549, 2000) (6373, 5000) (3249, 2000) (8123, 5000) (48, 100) (50, 100) = true := by decide
  have hm := mem_cOmega_of_checkPrimeCOmega (by norm_num [QPair.toRat]) hchk
  convert hm using 2 <;> norm_num [QPair.toRat]

theorem cOmega_3_w0p35_in_kernel :
    (⟨78/100, 80/100, by norm_num⟩ : RatInterval).mem
      (HilbertPolya.VonMangoldtLimit.cOmega 3 ((7 : ℝ) / 20)) := by
  have hchk : checkPrimeCOmega 3 7 20 7 10
      (14689, 10000) (1469, 1000) (2697, 1250) (21577, 10000) (78, 100) (80, 100) = true := by decide
  have hm := mem_cOmega_of_checkPrimeCOmega (by norm_num [QPair.toRat]) hchk
  convert hm using 2 <;> norm_num [QPair.toRat]

theorem cOmega_5_w0p35_in_kernel :
    (⟨118/100, 120/100, by norm_num⟩ : RatInterval).mem
      (HilbertPolya.VonMangoldtLimit.cOmega 5 ((7 : ℝ) / 20)) := by
  have hchk : checkPrimeCOmega 5 7 20 7 10
      (4391, 2500) (3513, 2000) (30851, 10000) (7713, 2500) (118, 100) (120, 100) = true := by decide
  have hm := mem_cOmega_of_checkPrimeCOmega (by norm_num [QPair.toRat]) hchk
  convert hm using 2 <;> norm_num [QPair.toRat]

theorem cOmega_7_w0p35_in_kernel :
    (⟨146/100, 148/100, by norm_num⟩ : RatInterval).mem
      (HilbertPolya.VonMangoldtLimit.cOmega 7 ((7 : ℝ) / 20)) := by
  have hchk : checkPrimeCOmega 7 7 20 7 10
      (19759, 10000) (247, 125) (7809, 2000) (19523, 5000) (146, 100) (148, 100) = true := by decide
  have hm := mem_cOmega_of_checkPrimeCOmega (by norm_num [QPair.toRat]) hchk
  convert hm using 2 <;> norm_num [QPair.toRat]

theorem cOmega_11_w0p35_in_kernel :
    (⟨187/100, 189/100, by norm_num⟩ : RatInterval).mem
      (HilbertPolya.VonMangoldtLimit.cOmega 11 ((7 : ℝ) / 20)) := by
  have hchk : checkPrimeCOmega 11 7 20 7 10
      (11573, 5000) (23147, 10000) (6697, 1250) (53577, 10000) (187, 100) (189, 100) = true := by decide
  have hm := mem_cOmega_of_checkPrimeCOmega (by norm_num [QPair.toRat]) hchk
  convert hm using 2 <;> norm_num [QPair.toRat]

end TaylorAndRoots

/-! ### Part 3: Self-Contained Base-Horizon Kernel Contraction (`a = 1.05`, `ω = 1/4, 7/20`) -/

section BaseHorizonContraction

/-- Exact Suzuki base-horizon kernel in isometric logarithmic coordinates (`0 < s < ln 2`),
coming from `e^{s/2} h_ω(e^s) = e^{-s/2} g_ω(e^{-s})`. -/
noncomputable def suzukiKernelBase (ω s : ℝ) : ℝ :=
  (2 * Real.pi ^ ω / Real.Gamma ω) *
    (Real.exp (-(5 / 2 - ω) * s) * (1 - Real.exp (-2 * s)) ^ (ω - 1) -
      ω * Real.exp ((1 / 2 - ω) * s) *
        ∫ t in (Real.exp (-2 * s))..1, t ^ ((1 / 2 : ℝ) - ω) * (1 - t) ^ (ω - 1))

private lemma beta_tail_bound {ω z : ℝ} (hω0 : 0 < ω) (hωhalf : ω ≤ 1 / 2)
    (hz0 : 0 < z) (hz1 : z < 1) :
    0 ≤ (∫ t in z..1, t ^ ((1 / 2 : ℝ) - ω) * (1 - t) ^ (ω - 1)) ∧
      ω * (∫ t in z..1, t ^ ((1 / 2 : ℝ) - ω) * (1 - t) ^ (ω - 1)) ≤ (1 - z) ^ ω := by
  have h_sub_int : IntervalIntegrable (fun t : ℝ => (1 - t) ^ (ω - 1)) volume z 1 := by
    have hr := (intervalIntegral.intervalIntegrable_rpow' (a := 0) (b := 1 - z) (by linarith : -1 < ω - 1))
    have hcomp := hr.comp_sub_left 1
    simpa [sub_sub_cancel] using hcomp.symm
  have h_prod_cont : ContinuousOn (fun t : ℝ => t ^ ((1 / 2 : ℝ) - ω) * (1 - t) ^ (ω - 1)) (Ico z 1) := by
    refine ContinuousOn.mul ?_ ?_
    · exact ContinuousOn.rpow_const continuousOn_id (fun t ht => Or.inl (lt_of_lt_of_le hz0 ht.1).ne')
    · exact ContinuousOn.rpow_const (continuousOn_const.sub continuousOn_id)
        (fun t ht => Or.inl (sub_pos.mpr ht.2).ne')
  have h_prod_int : IntervalIntegrable (fun t : ℝ => t ^ ((1 / 2 : ℝ) - ω) * (1 - t) ^ (ω - 1)) volume z 1 := by
    rw [intervalIntegrable_iff_integrableOn_Ioo_of_le hz1.le]
    refine (h_sub_int.1.mono_set Ioo_subset_Ioc_self).mono'
      ((h_prod_cont.mono Ioo_subset_Ico_self).aestronglyMeasurable measurableSet_Ioo) ?_
    refine ae_restrict_of_forall_mem measurableSet_Ioo (fun t ht => ?_)
    have ht0 : 0 ≤ t := (lt_trans hz0 ht.1).le
    have ht1 : t ≤ 1 := ht.2.le
    have h1t : 0 ≤ (1 - t) ^ (ω - 1) := Real.rpow_nonneg (sub_nonneg.mpr ht1) _
    have hpow : t ^ ((1 / 2 : ℝ) - ω) ≤ 1 := Real.rpow_le_one ht0 ht1 (by linarith)
    rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (Real.rpow_nonneg ht0 _) h1t)]
    exact mul_le_of_le_one_left h1t hpow
  have h_nonneg : 0 ≤ ∫ t in z..1, t ^ ((1 / 2 : ℝ) - ω) * (1 - t) ^ (ω - 1) := by
    refine intervalIntegral.integral_nonneg hz1.le (fun t ht => ?_)
    exact mul_nonneg (Real.rpow_nonneg (le_trans hz0.le ht.1) _) (Real.rpow_nonneg (sub_nonneg.mpr ht.2) _)
  have h_mono :
      (∫ t in z..1, t ^ ((1 / 2 : ℝ) - ω) * (1 - t) ^ (ω - 1)) ≤
        ∫ t in z..1, (1 - t) ^ (ω - 1) := by
    refine intervalIntegral.integral_mono_on hz1.le h_prod_int h_sub_int (fun t ht => ?_)
    have ht0 : 0 ≤ t := le_trans hz0.le ht.1
    have h1t : 0 ≤ (1 - t) ^ (ω - 1) := Real.rpow_nonneg (sub_nonneg.mpr ht.2) _
    exact mul_le_of_le_one_left h1t (Real.rpow_le_one ht0 ht.2 (by linarith))
  have h_eval : (∫ t in z..1, (1 - t) ^ (ω - 1)) = (1 - z) ^ ω / ω := by
    have hcomp := intervalIntegral.integral_comp_sub_left (fun u : ℝ => u ^ (ω - 1)) (a := z) (b := 1) 1
    simp only [sub_self] at hcomp
    rw [hcomp, integral_rpow (Or.inl (by linarith : -1 < ω - 1))]
    have hexp : ω - 1 + 1 = ω := by ring
    rw [hexp, Real.zero_rpow hω0.ne', sub_zero]
  refine ⟨h_nonneg, ?_⟩
  calc ω * (∫ t in z..1, t ^ ((1 / 2 : ℝ) - ω) * (1 - t) ^ (ω - 1))
      ≤ ω * ((1 - z) ^ ω / ω) := mul_le_mul_of_nonneg_left (h_mono.trans_eq h_eval) hω0.le
    _ = (1 - z) ^ ω := mul_div_cancel₀ _ hω0.ne'

/-- On `0 < s ≤ 1/5`, `0 ≤ suzukiKernelBase ω s` and it is pointwise bounded by
`(2 π^ω / Γ(ω)) e^{-2s} (1 - e^{-2s})^{ω-1}`. -/
theorem suzukiKernelBase_bounds_small {ω s : ℝ} (hω0 : 0 < ω) (hωhalf : ω ≤ 1 / 2)
    (hs0 : 0 < s) (hs15 : s ≤ 1 / 5) :
    0 ≤ suzukiKernelBase ω s ∧
      suzukiKernelBase ω s ≤
        (2 * Real.pi ^ ω / Real.Gamma ω) *
          (Real.exp (-2 * s) * (1 - Real.exp (-2 * s)) ^ (ω - 1)) := by
  set z : ℝ := Real.exp (-2 * s)
  have hz0 : 0 < z := Real.exp_pos _
  have hz1 : z < 1 := Real.exp_lt_one_iff.mpr (by linarith)
  have h1z : 0 < 1 - z := sub_pos.mpr hz1
  rcases beta_tail_bound hω0 hωhalf hz0 hz1 with ⟨hb0, hbu⟩
  have h3s_lb : 1 - 3 * s ≤ Real.exp (-3 * s) := by
    have h2 := expNegPartial_even_le (n := 1) (x := 3 * s) (by linarith)
    simpa [expNegPartialR, Finset.sum_range_succ, Nat.factorial] using h2
  have h2s_lb : 1 - 2 * s ≤ z := by
    have h2 := expNegPartial_even_le (n := 1) (x := 2 * s) (by linarith)
    simpa [z, expNegPartialR, Finset.sum_range_succ, Nat.factorial] using h2
  have h_1z_le_3s : 1 - z ≤ Real.exp (-3 * s) := by linarith
  have h_exp_prod : Real.exp ((1 / 2 - ω) * s) * (1 - z) ≤ Real.exp (-(5 / 2 - ω) * s) := by
    calc Real.exp ((1 / 2 - ω) * s) * (1 - z)
        ≤ Real.exp ((1 / 2 - ω) * s) * Real.exp (-3 * s) :=
          mul_le_mul_of_nonneg_left h_1z_le_3s (Real.exp_pos _).le
      _ = Real.exp (((1 / 2 - ω) * s) + (-3 * s)) := (Real.exp_add _ _).symm
      _ ≤ Real.exp (-(5 / 2 - ω) * s) := Real.exp_le_exp.mpr (by nlinarith)
  have h_term2_le_term1 :
      ω * Real.exp ((1 / 2 - ω) * s) * (∫ t in z..1, t ^ ((1 / 2 : ℝ) - ω) * (1 - t) ^ (ω - 1)) ≤
        Real.exp (-(5 / 2 - ω) * s) * (1 - z) ^ (ω - 1) := by
    calc ω * Real.exp ((1 / 2 - ω) * s) * (∫ t in z..1, t ^ ((1 / 2 : ℝ) - ω) * (1 - t) ^ (ω - 1))
        = Real.exp ((1 / 2 - ω) * s) *
            (ω * ∫ t in z..1, t ^ ((1 / 2 : ℝ) - ω) * (1 - t) ^ (ω - 1)) := by ring
      _ ≤ Real.exp ((1 / 2 - ω) * s) * (1 - z) ^ ω :=
          mul_le_mul_of_nonneg_left hbu (Real.exp_pos _).le
      _ = Real.exp ((1 / 2 - ω) * s) * ((1 - z) * (1 - z) ^ (ω - 1)) := by
          have hr : (1 - z) ^ ω = (1 - z) ^ (1 + (ω - 1)) := by ring_nf
          rw [hr, Real.rpow_add h1z, Real.rpow_one]
      _ = (Real.exp ((1 / 2 - ω) * s) * (1 - z)) * (1 - z) ^ (ω - 1) := by ring
      _ ≤ Real.exp (-(5 / 2 - ω) * s) * (1 - z) ^ (ω - 1) :=
          mul_le_mul_of_nonneg_right h_exp_prod (Real.rpow_nonneg h1z.le _)
  have h_pref_pos : 0 ≤ 2 * Real.pi ^ ω / Real.Gamma ω := by
    positivity [Real.pi_pos, Real.Gamma_pos_of_pos hω0]
  have h_term2_nonneg :
      0 ≤ ω * Real.exp ((1 / 2 - ω) * s) *
        (∫ t in z..1, t ^ ((1 / 2 : ℝ) - ω) * (1 - t) ^ (ω - 1)) :=
    mul_nonneg (mul_nonneg hω0.le (Real.exp_pos _).le) hb0
  have h_exp2_ge : Real.exp (-(5 / 2 - ω) * s) ≤ Real.exp (-2 * s) :=
    Real.exp_le_exp.mpr (by nlinarith)
  refine ⟨?_, ?_⟩
  · unfold suzukiKernelBase
    exact mul_nonneg h_pref_pos (sub_nonneg.mpr h_term2_le_term1)
  · unfold suzukiKernelBase
    refine mul_le_mul_of_nonneg_left ?_ h_pref_pos
    have h_sub_le : Real.exp (-(5 / 2 - ω) * s) * (1 - z) ^ (ω - 1) -
        ω * Real.exp ((1 / 2 - ω) * s) *
          (∫ t in z..1, t ^ ((1 / 2 : ℝ) - ω) * (1 - t) ^ (ω - 1)) ≤
        Real.exp (-(5 / 2 - ω) * s) * (1 - z) ^ (ω - 1) :=
      sub_le_self _ h_term2_nonneg
    exact h_sub_le.trans (mul_le_mul_of_nonneg_right h_exp2_ge (Real.rpow_nonneg h1z.le _))

/-- Analytic cusp `L¹` integral bound on `(0, ε)` (`0 < ε ≤ 1/5`):
`∫_0^ε |suzukiKernelBase ω s| ds ≤ (π^ω / (ω Γ(ω))) (1 - exp (-2 ε))^ω`. -/
theorem suzukiKernelBase_cusp_integral_le {ω ε : ℝ} (hω0 : 0 < ω) (hωhalf : ω ≤ 1 / 2)
    (hε0 : 0 < ε) (hε15 : ε ≤ 1 / 5)
    (hInt : IntervalIntegrable (fun s => |suzukiKernelBase ω s|) volume 0 ε) :
    (∫ s in (0 : ℝ)..ε, |suzukiKernelBase ω s|) ≤
      (Real.pi ^ ω / (ω * Real.Gamma ω)) * (1 - Real.exp (-2 * ε)) ^ ω := by
  let g : ℝ → ℝ := fun s => Real.exp (-2 * s) * (1 - Real.exp (-2 * s)) ^ (ω - 1)
  let F : ℝ → ℝ := fun s => (1 - Real.exp (-2 * s)) ^ ω / (2 * ω)
  have hF_deriv : ∀ s ∈ Ioo 0 ε, HasDerivAt F (g s) s := by
    intro s hs
    have h1z : 0 < 1 - Real.exp (-2 * s) := sub_pos.mpr (Real.exp_lt_one_iff.mpr (by linarith [hs.1]))
    have h_inner : HasDerivAt (fun x : ℝ => 1 - Real.exp (-2 * x)) (2 * Real.exp (-2 * s)) s := by
      have hmul : HasDerivAt (fun x : ℝ => (-2 : ℝ) * x) (-2) s := by
        simpa only [id_eq, mul_one] using (hasDerivAt_id s).const_mul (-2 : ℝ)
      have hexp : HasDerivAt (fun x : ℝ => Real.exp ((-2 : ℝ) * x)) (Real.exp (-2 * s) * (-2)) s :=
        (Real.hasDerivAt_exp ((-2 : ℝ) * s)).comp s hmul
      have hsub := (hasDerivAt_const s (1 : ℝ)).fun_sub hexp
      convert hsub using 1
      ring
    have hrpow := h_inner.rpow_const (p := ω) (Or.inl h1z.ne')
    have hdiv := hrpow.div_const (2 * ω)
    convert hdiv using 1
    dsimp [g]
    have h2ω : 2 * ω ≠ 0 := by linarith
    field_simp [h2ω]
  have hg_int : IntervalIntegrable g volume 0 ε := by
    have h_rpow := (intervalIntegral.intervalIntegrable_rpow' (a := 0) (b := ε) (by linarith : -1 < ω - 1))
    have hg_cont : ContinuousOn g (Ioo 0 ε) := by
      refine ContinuousOn.mul (Real.continuous_exp.comp (continuous_const.mul continuous_id)).continuousOn ?_
      exact ContinuousOn.rpow_const
        (continuousOn_const.sub (Real.continuous_exp.comp (continuous_const.mul continuous_id)).continuousOn)
        (fun s hs => Or.inl (sub_pos.mpr (Real.exp_lt_one_iff.mpr (by linarith [hs.1]))).ne')
    rw [intervalIntegrable_iff_integrableOn_Ioo_of_le hε0.le]
    refine (h_rpow.1.mono_set Ioo_subset_Ioc_self).mono' (hg_cont.aestronglyMeasurable measurableSet_Ioo) ?_
    refine ae_restrict_of_forall_mem measurableSet_Ioo (fun s hs => ?_)
    have hs0 : 0 < s := hs.1
    have hs15 : s ≤ 1 / 5 := le_trans hs.2.le hε15
    have h_exp3 := expNegPartial_odd_ge (n := 1) (x := 2 * s) (by linarith)
    have h_s_le : s ≤ 1 - Real.exp (-2 * s) := by
      have h3 : expNegPartialR 3 (2 * s) = 1 - 2 * s + 2 * s ^ 2 := by
        simp [expNegPartialR, Finset.sum_range_succ, Nat.factorial]
        ring
      norm_num only at h_exp3
      rw [h3] at h_exp3
      have hneg : -(2 * s) = -2 * s := by ring
      rw [hneg] at h_exp3
      nlinarith [hs0, hs15]
    have h1z : 0 < 1 - Real.exp (-2 * s) := lt_of_lt_of_le hs0 h_s_le
    have h_rpow_le : (1 - Real.exp (-2 * s)) ^ (ω - 1) ≤ s ^ (ω - 1) :=
      Real.rpow_le_rpow_of_nonpos hs0 h_s_le (by linarith)
    have hg0 : 0 ≤ g s := mul_nonneg (Real.exp_pos _).le (Real.rpow_nonneg h1z.le _)
    rw [Real.norm_eq_abs, abs_of_nonneg hg0]
    calc g s = Real.exp (-2 * s) * (1 - Real.exp (-2 * s)) ^ (ω - 1) := rfl
      _ ≤ 1 * (1 - Real.exp (-2 * s)) ^ (ω - 1) :=
          mul_le_mul_of_nonneg_right (Real.exp_le_one_iff.mpr (by linarith)) (Real.rpow_nonneg h1z.le _)
      _ ≤ s ^ (ω - 1) := by simpa using h_rpow_le
  have hF_cont : Continuous F :=
    ((continuous_const.sub (Real.continuous_exp.comp (continuous_const.mul continuous_id))).rpow_const
      (fun _ => Or.inr hω0.le)).div_const _
  have ha_tend : Tendsto F (𝓝[>] (0 : ℝ)) (𝓝 (0 : ℝ)) := by
    have h0 : F 0 = 0 := by simp [F, Real.zero_rpow hω0.ne']
    conv_rhs => rw [← h0]
    exact hF_cont.continuousWithinAt
  have hb_tend : Tendsto F (𝓝[<] ε) (𝓝 (F ε)) := hF_cont.continuousWithinAt
  have h_ftc := intervalIntegral.integral_eq_sub_of_hasDerivAt_of_tendsto hε0 hF_deriv hg_int ha_tend hb_tend
  rw [sub_zero] at h_ftc
  have h_mono :
      (∫ s in (0 : ℝ)..ε, |suzukiKernelBase ω s|) ≤
        ∫ s in (0 : ℝ)..ε, (2 * Real.pi ^ ω / Real.Gamma ω) * g s := by
    refine intervalIntegral.integral_mono_on_of_le_Ioo hε0.le hInt (hg_int.const_mul _) (fun s hs => ?_)
    have hsb := suzukiKernelBase_bounds_small hω0 hωhalf hs.1 (le_trans hs.2.le hε15)
    rw [abs_of_nonneg hsb.1]
    exact hsb.2
  rw [intervalIntegral.integral_const_mul, h_ftc] at h_mono
  refine h_mono.trans_eq ?_
  dsimp [F]
  have hΓ : Real.Gamma ω ≠ 0 := (Real.Gamma_pos_of_pos hω0).ne'
  field_simp [hω0.ne', hΓ]

/-- Pure-`Int` decidable certificate validating the base-horizon Schur + `5×5` HS contraction
at `(a = 1 + uA, ω = kW / nW)`. Zero `ℚ` GCD inside `decide`. -/
structure BaseHorizonCert where
  kW : ℕ
  nW : ℕ
  uA : QPair
  lUb : QPair
  eps : QPair
  gammaM : QPair
  gammaTerms : ℕ
  gammaMLo : QPair
  gammaMHi : QPair
  piWLo : QPair
  piWHi : QPair
  zEpsWLo : QPair
  zEpsWHi : QPair
  hsLoList : List QPair
  hsHiList : List QPair
  hsSqBound : QPair
  hsRatUb : QPair
  deriving Repr

private def baseS0List : List QPair :=
  [(1, 50), (3, 100), (1, 25), (1, 20), (3, 50), (7, 100), (2, 25)]

private def piLoQ : QPair := (31415, 10000)
private def piHiQ : QPair := (31416, 10000)

/-- Cell HS density upper bound as `QPair` for bucket `idx`. -/
def baseCellUbQ (C : BaseHorizonCert) (idx : ℕ) : QPair :=
  let wQ : QPair := (Int.ofNat C.kW, Int.ofNat C.nW)
  let gLb := C.gammaMLo.mul (gammaPartialSumP (2 * C.gammaTerms) C.gammaM wQ)
  let prefHsUb := QPair.mul (2, 1) (C.piWHi.divPos gLb)
  let s0 := baseS0List.getD idx (1, 1)
  let u0 := QPair.mul (2, 1) s0
  let expU0Ub := expNegPartialP 3 u0
  let zLb := QPair.sub (1, 1) expU0Ub
  let zWUb := C.hsHiList.getD idx (1, 1)
  let kValUb := (prefHsUb.mul expU0Ub).mul (zWUb.divPos zLb)
  QPair.mul (QPair.mul (1, 100) (1, 100)) (kValUb.mul kValUb)

/-- Pure-`Int` check of a `BaseHorizonCert` (`by decide` reduces completely in kernel `Int`/`Nat`). -/
def verifyBaseHorizonCert (C : BaseHorizonCert) : Bool :=
  let wQ : QPair := (Int.ofNat C.kW, Int.ofNat C.nW)
  let gSum := gammaPartialSumP (2 * C.gammaTerms) C.gammaM wQ
  let gLb := C.gammaMLo.mul gSum
  let uEps := QPair.mul (2, 1) C.eps
  let oneMinusExpEpsUb := QPair.sub (1, 1) (expNegPartialP 4 uEps)
  let cuspUb := (C.piWHi.divPos (wQ.mul gLb)).mul C.zEpsWHi
  let hsSq : QPair :=
    let c0 := QPair.mul (5, 1) (baseCellUbQ C 0)
    let c1 := QPair.mul (4, 1) (baseCellUbQ C 1)
    let c2 := QPair.mul (5, 1) (baseCellUbQ C 2)
    let c3 := QPair.mul (4, 1) (baseCellUbQ C 3)
    let c4 := QPair.mul (3, 1) (baseCellUbQ C 4)
    let c5 := QPair.mul (2, 1) (baseCellUbQ C 5)
    let c6 := baseCellUbQ C 6
    (((((c0.add c1).add c2).add c3).add c4).add c5).add c6
  decide (0 < C.kW ∧ 0 < C.nW ∧ 2 * C.kW ≤ C.nW) &&
  QPair.nonneg C.uA &&
  QPair.eqv C.lUb (1, 20) &&
  QPair.eqv C.eps (1, 50) &&
  QPair.le C.uA C.lUb &&
  QPair.pos C.gammaM &&
  QPair.pos C.gammaMLo &&
  checkRpowQ C.gammaM C.gammaM C.kW C.nW C.gammaMLo C.gammaMHi &&
  QPair.pos gSum &&
  checkRpowQ piLoQ piHiQ C.kW C.nW C.piWLo C.piWHi &&
  checkRpowQ oneMinusExpEpsUb oneMinusExpEpsUb C.kW C.nW C.zEpsWLo C.zEpsWHi &&
  (C.hsLoList.length == 7) &&
  (C.hsHiList.length == 7) &&
  (List.zipWith (fun s0 lh =>
    let u0 := QPair.mul (2, 1) s0
    let zLb := QPair.sub (1, 1) (expNegPartialP 3 u0)
    QPair.pos zLb && checkRpowQ zLb zLb C.kW C.nW lh.1 lh.2)
    baseS0List (C.hsLoList.zip C.hsHiList)).all (fun b => b) &&
  QPair.posDen C.hsSqBound &&
  QPair.nonneg C.hsRatUb &&
  QPair.le hsSq C.hsSqBound &&
  QPair.le C.hsSqBound (C.hsRatUb.mul C.hsRatUb) &&
  QPair.lt (cuspUb.add C.hsRatUb) (1, 1)

private lemma cell_s_lo_map (i j : ℕ) (hi : i < 5) (hj : j < 5) (hij : ¬ (i = 0 ∧ j = 0)) :
    let idx := if i + j ≤ 2 then 0 else i + j - 2
    idx < 7 ∧
      max (1 / 50 : ℝ) (((i + j : ℕ) : ℝ) * (1 / 100 : ℝ)) =
        (baseS0List.getD idx (1, 1)).toReal := by
  interval_cases i <;> interval_cases j <;>
    first
    | exact absurd ⟨rfl, rfl⟩ hij
    | (dsimp only; exact ⟨by decide, by norm_num [baseS0List, QPair.toReal]⟩)

private lemma pi_bounds_mem :
    piLoQ.toReal ≤ Real.pi ∧ Real.pi ≤ piHiQ.toReal := by
  refine ⟨?_, ?_⟩
  · dsimp [piLoQ, QPair.toReal]; exact le_trans (by norm_num) Real.pi_gt_d4.le
  · dsimp [piHiQ, QPair.toReal]; exact le_trans Real.pi_lt_d4.le (by norm_num)

private lemma base_hs_pointwise {C : BaseHorizonCert} {ω s : ℝ} {idx : ℕ}
    (hω_kn : ω = (C.kW : ℝ) / (C.nW : ℝ))
    (hω0 : 0 < ω) (hωhalf : ω ≤ 1 / 2)
    (hs0_le : (baseS0List.getD idx (1, 1)).toReal ≤ s) (hs_le : s ≤ 1 / 10)
    (hs0_nn : 0 ≤ (baseS0List.getD idx (1, 1)).toReal)
    (hs0_den : (baseS0List.getD idx (1, 1)).posDen = true)
    (hzLb_pos : QPair.pos (QPair.sub (1, 1) (expNegPartialP 3 (QPair.mul (2, 1) (baseS0List.getD idx (1, 1))))) = true)
    (hzpow : checkRpowQ
      (QPair.sub (1, 1) (expNegPartialP 3 (QPair.mul (2, 1) (baseS0List.getD idx (1, 1)))))
      (QPair.sub (1, 1) (expNegPartialP 3 (QPair.mul (2, 1) (baseS0List.getD idx (1, 1)))))
      C.kW C.nW (C.hsLoList.getD idx (1, 1)) (C.hsHiList.getD idx (1, 1)) = true) :
    let s0Q := baseS0List.getD idx (1, 1)
    let expU0Ub := expNegPartialP 3 (QPair.mul (2, 1) s0Q)
    let zLb := QPair.sub (1, 1) expU0Ub
    let zWUb := C.hsHiList.getD idx (1, 1)
    Real.exp (-2 * s) * (1 - Real.exp (-2 * s)) ^ (ω - 1) ≤
      ((expU0Ub.mul (zWUb.divPos zLb)).toReal) := by
  set s0Q := baseS0List.getD idx (1, 1)
  set u0Q := QPair.mul (2, 1) s0Q
  set expU0Ub := expNegPartialP 3 u0Q
  set zLb := QPair.sub (1, 1) expU0Ub
  set zWUb := C.hsHiList.getD idx (1, 1)
  have h1_den : QPair.posDen (1, 1) = true := by decide
  have h2_den : QPair.posDen (2, 1) = true := by decide
  have hu0_den : u0Q.posDen = true := QPair.mul_posDen h2_den hs0_den
  have hexp_den : expU0Ub.posDen = true := expNegPartialP_posDen u0Q hu0_den 3
  have hzLb_den : zLb.posDen = true := QPair.sub_posDen h1_den hexp_den
  have h_u0_real : u0Q.toReal = 2 * s0Q.toReal := by
    dsimp [u0Q]; rw [QPair.mul_toReal]; norm_num [QPair.toReal]
  have h_exp_ub : Real.exp (-2 * s0Q.toReal) ≤ expU0Ub.toReal := by
    dsimp [expU0Ub]
    rw [expNegPartialP_toReal u0Q hu0_den 3, h_u0_real]
    have h3 := expNegPartial_odd_ge (n := 1) (x := 2 * s0Q.toReal) (by linarith)
    norm_num only at h3
    have hneg : -(2 * s0Q.toReal) = -2 * s0Q.toReal := by ring
    rw [hneg] at h3
    exact h3
  have h_exp_s : Real.exp (-2 * s) ≤ Real.exp (-2 * s0Q.toReal) :=
    Real.exp_le_exp.mpr (by linarith)
  have hzLb_le_z0 : zLb.toReal ≤ 1 - Real.exp (-2 * s0Q.toReal) := by
    dsimp [zLb]
    rw [QPair.sub_toReal h1_den hexp_den]
    have h1r : QPair.toReal (1, 1) = 1 := by norm_num [QPair.toReal]
    rw [h1r]; linarith
  have hz0_le_zs : 1 - Real.exp (-2 * s0Q.toReal) ≤ 1 - Real.exp (-2 * s) := by linarith
  have hzLb_le_zs : zLb.toReal ≤ 1 - Real.exp (-2 * s) := hzLb_le_z0.trans hz0_le_zs
  have hzLb_posR : 0 < zLb.toReal := QPair.pos_toReal hzLb_pos
  have h_rpow_mono : (1 - Real.exp (-2 * s)) ^ (ω - 1) ≤ zLb.toReal ^ (ω - 1) :=
    Real.rpow_le_rpow_of_nonpos hzLb_posR hzLb_le_zs (by linarith)
  have h_zpow := mem_of_checkRpowQ_clean le_rfl le_rfl hzpow
  have h_zpow_hi : zLb.toReal ^ ω ≤ zWUb.toReal := by
    rw [hω_kn]; exact h_zpow.2
  have h_zwm1 : zLb.toReal ^ (ω - 1) ≤ zWUb.toReal / zLb.toReal := by
    have hadd : ω - 1 = ω + (-1 : ℝ) := by ring
    rw [hadd, Real.rpow_add hzLb_posR, Real.rpow_neg_one, ← div_eq_mul_inv]
    exact div_le_div_of_nonneg_right h_zpow_hi hzLb_posR.le
  have h_lhs_le : Real.exp (-2 * s) ≤ expU0Ub.toReal := h_exp_s.trans h_exp_ub
  have h_rpow_nn : 0 ≤ (1 - Real.exp (-2 * s)) ^ (ω - 1) :=
    Real.rpow_nonneg (sub_nonneg.mpr (Real.exp_le_one_iff.mpr (by linarith))) _
  have h_exp_nn : 0 ≤ expU0Ub.toReal := (Real.exp_pos _).le.trans h_exp_ub
  dsimp only
  rw [QPair.mul_toReal, QPair.divPos_toReal]
  exact mul_le_mul h_lhs_le (h_rpow_mono.trans h_zwm1) h_rpow_nn h_exp_nn

private lemma all_zipWith_getD {α β : Type*} (f : α → β → Bool) (dA : α) (dB : β) :
    ∀ (xs : List α) (ys : List β), (List.zipWith f xs ys).all (fun b => b) = true →
      ∀ idx, idx < xs.length → idx < ys.length → f (xs.getD idx dA) (ys.getD idx dB) = true
  | [], _, _, _, h, _ => by simp at h
  | _ :: _, [], _, _, _, h => by simp at h
  | _ :: _, _ :: _, hall, 0, _, _ => by
      simp only [List.zipWith_cons_cons, List.all_cons, Bool.and_eq_true] at hall
      exact hall.1
  | _ :: xs, _ :: ys, hall, idx + 1, hx, hy => by
      simp only [List.zipWith_cons_cons, List.all_cons, Bool.and_eq_true] at hall
      exact all_zipWith_getD f dA dB xs ys hall.2 idx
        (Nat.succ_lt_succ_iff.mp hx) (Nat.succ_lt_succ_iff.mp hy)

private lemma getD_zip {α β : Type*} (dA : α) (dB : β) :
    ∀ (xs : List α) (ys : List β) (idx : ℕ), idx < xs.length → idx < ys.length →
      (xs.zip ys).getD idx (dA, dB) = (xs.getD idx dA, ys.getD idx dB)
  | [], _, _, hx, _ => by simp at hx
  | _ :: _, [], _, _, hy => by simp at hy
  | _ :: _, _ :: _, 0, _, _ => rfl
  | _ :: xs, _ :: ys, idx + 1, hx, hy =>
      getD_zip dA dB xs ys idx (Nat.succ_lt_succ_iff.mp hx) (Nat.succ_lt_succ_iff.mp hy)

/-- Self-contained base-horizon kernel contraction theorem (`‖H_{ω,a}‖ < 1`):
Given any operator decomposition `T = T_cusp + T_smooth` on a Hilbert space `H`, any
kernel-verified `verifyBaseHorizonCert C = true` proves `‖T‖ < 1`. -/
theorem in_kernel_suzuki_base_horizon_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T T_cusp T_smooth : H →L[ℂ] H)
    (hSplit : T = T_cusp + T_smooth)
    (C : BaseHorizonCert)
    (hCusp_int : IntervalIntegrable (fun s => |suzukiKernelBase ((C.kW : ℝ) / (C.nW : ℝ)) s|)
      volume 0 C.eps.toReal)
    (hCusp : ∀ f : H,
      ‖T_cusp f‖ ≤ (∫ s in (0 : ℝ)..C.eps.toReal, |suzukiKernelBase ((C.kW : ℝ) / (C.nW : ℝ)) s|) * ‖f‖)
    (K_smooth : ℝ → ℝ → ℝ)
    (hK_bound : ∀ x ∈ Icc 0 (Real.log (1 + C.uA.toReal)),
      ∀ y ∈ Icc 0 (Real.log (1 + C.uA.toReal)),
      0 ≤ K_smooth x y ∧
      (x + y ≤ C.eps.toReal → K_smooth x y = 0) ∧
      (C.eps.toReal < x + y → K_smooth x y ≤ suzukiKernelBase ((C.kW : ℝ) / (C.nW : ℝ)) (x + y) ^ 2))
    (hK_int_y : ∀ x ∈ Icc 0 (Real.log (1 + C.uA.toReal)),
      IntervalIntegrable (fun y => K_smooth x y) volume 0 (Real.log (1 + C.uA.toReal)))
    (hK_int_x : IntervalIntegrable
      (fun x => ∫ y in (0 : ℝ)..(Real.log (1 + C.uA.toReal)), K_smooth x y)
      volume 0 (Real.log (1 + C.uA.toReal)))
    (hHS : ∀ f : H,
      ‖T_smooth f‖ ^ 2 ≤
        (∫ x in (0 : ℝ)..(Real.log (1 + C.uA.toReal)),
          ∫ y in (0 : ℝ)..(Real.log (1 + C.uA.toReal)), K_smooth x y) * ‖f‖ ^ 2)
    (hchk : verifyBaseHorizonCert C = true) :
    ∃ r : ℝ, r < 1 ∧ ∀ f : H, ‖T f‖ ≤ r * ‖f‖ := by
  unfold verifyBaseHorizonCert at hchk
  simp only [Bool.and_eq_true] at hchk
  have hW : 0 < C.kW ∧ 0 < C.nW ∧ 2 * C.kW ≤ C.nW :=
    of_decide_eq_true hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have huA_nn : C.uA.nonneg = true := hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hlub_eqv : C.lUb.eqv (1, 20) = true := hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have heps_eqv : C.eps.eqv (1, 50) = true := hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have huA_le_lub : C.uA.le C.lUb = true := hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hM_pos : C.gammaM.pos = true := hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hMlo_pos : C.gammaMLo.pos = true := hchk.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hMpow : checkRpowQ C.gammaM C.gammaM C.kW C.nW C.gammaMLo C.gammaMHi = true :=
    hchk.1.1.1.1.1.1.1.1.1.1.1.2
  have hgSum_pos : (gammaPartialSumP (2 * C.gammaTerms) C.gammaM (Int.ofNat C.kW, Int.ofNat C.nW)).pos = true :=
    hchk.1.1.1.1.1.1.1.1.1.1.2
  have hpipow : checkRpowQ piLoQ piHiQ C.kW C.nW C.piWLo C.piWHi = true :=
    hchk.1.1.1.1.1.1.1.1.1.2
  have hzeps : checkRpowQ (QPair.sub (1, 1) (expNegPartialP 4 (QPair.mul (2, 1) C.eps)))
      (QPair.sub (1, 1) (expNegPartialP 4 (QPair.mul (2, 1) C.eps))) C.kW C.nW C.zEpsWLo C.zEpsWHi = true :=
    hchk.1.1.1.1.1.1.1.1.2
  have hlen1 : (C.hsLoList.length == 7) = true := hchk.1.1.1.1.1.1.1.2
  have hlen2 : (C.hsHiList.length == 7) = true := hchk.1.1.1.1.1.1.2
  have h7 : (List.zipWith (fun s0 lh =>
      let u0 := QPair.mul (2, 1) s0
      let zLb := QPair.sub (1, 1) (expNegPartialP 3 u0)
      QPair.pos zLb && checkRpowQ zLb zLb C.kW C.nW lh.1 lh.2)
      baseS0List (C.hsLoList.zip C.hsHiList)).all (fun b => b) = true := hchk.1.1.1.1.1.2
  have hsq_den : C.hsSqBound.posDen = true := hchk.1.1.1.1.2
  have hrat_nn : C.hsRatUb.nonneg = true := hchk.1.1.1.2
  have hhs_le : QPair.le (((((((QPair.mul (5, 1) (baseCellUbQ C 0)).add (QPair.mul (4, 1) (baseCellUbQ C 1))).add
      (QPair.mul (5, 1) (baseCellUbQ C 2))).add (QPair.mul (4, 1) (baseCellUbQ C 3))).add
      (QPair.mul (3, 1) (baseCellUbQ C 4))).add (QPair.mul (2, 1) (baseCellUbQ C 5))).add (baseCellUbQ C 6))
      C.hsSqBound = true := hchk.1.1.2
  have hsq_le_rat : QPair.le C.hsSqBound (C.hsRatUb.mul C.hsRatUb) = true := hchk.1.2
  have hsum_lt1 : QPair.lt ((C.piWHi.divPos (QPair.mul (Int.ofNat C.kW, Int.ofNat C.nW)
      (C.gammaMLo.mul (gammaPartialSumP (2 * C.gammaTerms) C.gammaM (Int.ofNat C.kW, Int.ofNat C.nW))))).mul C.zEpsWHi |>.add C.hsRatUb)
      (1, 1) = true := hchk.2
  set ω : ℝ := (C.kW : ℝ) / (C.nW : ℝ)
  have hω0 : 0 < ω := div_pos (by exact_mod_cast hW.1) (by exact_mod_cast hW.2.1)
  have hωhalf : ω ≤ 1 / 2 := by
    have hk2n : 2 * (C.kW : ℝ) ≤ (C.nW : ℝ) := by exact_mod_cast hW.2.2
    have hn : (0 : ℝ) < C.nW := by exact_mod_cast hW.2.1
    dsimp [ω]; rw [div_le_iff₀ hn]; linarith
  have hlub_val : C.lUb.toReal = 1 / 20 := by
    have := QPair.eqv_toReal hlub_eqv
    simpa [QPair.toReal] using this
  have heps_val : C.eps.toReal = 1 / 50 := by
    have := QPair.eqv_toReal heps_eqv
    simpa [QPair.toReal] using this
  have hε0 : 0 < C.eps.toReal := by linarith
  have hε15 : C.eps.toReal ≤ 1 / 5 := by linarith
  set wQ : QPair := (Int.ofNat C.kW, Int.ofNat C.nW)
  have hwQ_pos : wQ.pos = true := by
    dsimp only [wQ, QPair.pos, QPair.posDen]
    simp only [Bool.and_eq_true, intLtBool_eq_true]
    exact ⟨by change 0 < (C.nW : Int); exact_mod_cast hW.2.1,
      by change 0 < (C.kW : Int); exact_mod_cast hW.1⟩
  have hwQ_den : wQ.posDen = true := by
    simp only [QPair.pos, Bool.and_eq_true] at hwQ_pos; exact hwQ_pos.1
  have hwQ_real : wQ.toReal = ω := by simp [wQ, ω, QPair.toReal]
  have hM_den : C.gammaM.posDen = true := by
    simp only [QPair.pos, Bool.and_eq_true] at hM_pos; exact hM_pos.1
  have hMlo_den : C.gammaMLo.posDen = true := by
    simp only [QPair.pos, Bool.and_eq_true] at hMlo_pos; exact hMlo_pos.1
  set gSumQ : QPair := gammaPartialSumP (2 * C.gammaTerms) C.gammaM wQ
  have hgSum_den : gSumQ.posDen = true := gammaPartialSumP_posDen C.gammaM wQ hM_den hwQ_pos _
  set gLbQ : QPair := C.gammaMLo.mul gSumQ
  have hgLb_den : gLbQ.posDen = true := QPair.mul_posDen hMlo_den hgSum_den
  have hgSum_posR : 0 < gSumQ.toReal := QPair.pos_toReal hgSum_pos
  have hMlo_posR : 0 < C.gammaMLo.toReal := QPair.pos_toReal hMlo_pos
  have hgLb_posR : 0 < gLbQ.toReal := by rw [QPair.mul_toReal]; exact mul_pos hMlo_posR hgSum_posR
  have hgLb_pos : gLbQ.pos = true := by
    simp only [QPair.pos, Bool.and_eq_true, hgLb_den, true_and]
    simp only [QPair.pos, Bool.and_eq_true] at hMlo_pos hgSum_pos
    rw [intLtBool_eq_true]
    exact Int.mul_pos ((intLtBool_eq_true 0 _).mp hMlo_pos.2) ((intLtBool_eq_true 0 _).mp hgSum_pos.2)
  have hm_bounds := mem_of_checkRpowQ_clean le_rfl le_rfl hMpow
  have h_gl := gamma_lower_bound_of_expNeg C.gammaTerms (QPair.pos_toReal hM_pos) hω0
  have hgLb_le_Gamma : gLbQ.toReal ≤ Real.Gamma ω := by
    have hsum_eq := gammaPartialSumP_toReal C.gammaM wQ hM_den hwQ_pos (2 * C.gammaTerms)
    rw [hwQ_real] at hsum_eq
    have hsum_nn : 0 ≤ ∑ k ∈ Finset.range (2 * C.gammaTerms),
        (-C.gammaM.toReal) ^ k / ((k.factorial : ℝ) * ((k : ℝ) + ω)) := by
      rw [← hsum_eq]; exact hgSum_posR.le
    dsimp [gLbQ]; rw [QPair.mul_toReal, hsum_eq]
    have hmul : C.gammaMLo.toReal * (∑ k ∈ Finset.range (2 * C.gammaTerms),
        (-C.gammaM.toReal) ^ k / ((k.factorial : ℝ) * ((k : ℝ) + ω))) ≤
        C.gammaM.toReal ^ ω * (∑ k ∈ Finset.range (2 * C.gammaTerms),
        (-C.gammaM.toReal) ^ k / ((k.factorial : ℝ) * ((k : ℝ) + ω))) :=
      mul_le_mul_of_nonneg_right hm_bounds.1 hsum_nn
    exact hmul.trans h_gl
  have hpi_bounds := mem_of_checkRpowQ_clean pi_bounds_mem.1 pi_bounds_mem.2 hpipow
  have hpiWHi_nn : 0 ≤ C.piWHi.toReal := (Real.rpow_pos_of_pos Real.pi_pos _).le.trans hpi_bounds.2
  have hpi_den : C.piWHi.posDen = true := by
    have hp := hpipow; unfold checkRpowQ at hp; simp only [Bool.and_eq_true] at hp
    have hleh := hp.1.1.2
    have hl2 : (QPair.pow piHiQ C.kW).toReal ≤ (QPair.pow C.piWHi C.nW).toReal := QPair.le_toReal hp.2
    simp only [QPair.le, Bool.and_eq_true] at hleh; exact hleh.1.2
  have h2_den : QPair.posDen (2, 1) = true := by decide
  have h1_den : QPair.posDen (1, 1) = true := by decide
  -- 1. Cusp integral bound
  have heps_den : C.eps.posDen = true := by
    simp only [QPair.eqv, Bool.and_eq_true] at heps_eqv; exact heps_eqv.1.1
  have huEps_den : QPair.posDen (QPair.mul (2, 1) C.eps) = true := QPair.mul_posDen h2_den heps_den
  have hexpEps_den : QPair.posDen (expNegPartialP 4 (QPair.mul (2, 1) C.eps)) = true :=
    expNegPartialP_posDen _ huEps_den 4
  set oneMinusEpsUbQ := QPair.sub (1, 1) (expNegPartialP 4 (QPair.mul (2, 1) C.eps))
  have h_exp_eps : 1 - Real.exp (-2 * C.eps.toReal) ≤ oneMinusEpsUbQ.toReal := by
    dsimp [oneMinusEpsUbQ]
    rw [QPair.sub_toReal h1_den hexpEps_den, expNegPartialP_toReal _ huEps_den 4]
    have h2e : (QPair.mul (2, 1) C.eps).toReal = 2 * C.eps.toReal := by
      rw [QPair.mul_toReal]; norm_num [QPair.toReal]
    rw [h2e]
    have h4 := expNegPartial_even_le (n := 2) (x := 2 * C.eps.toReal) (by linarith)
    norm_num only at h4
    have hneg : -(2 * C.eps.toReal) = -2 * C.eps.toReal := by ring
    rw [hneg] at h4
    have h1r : QPair.toReal (1, 1) = 1 := by norm_num [QPair.toReal]
    rw [h1r]; linarith
  have h_zeps := mem_of_checkRpowQ_clean le_rfl le_rfl hzeps
  have h_1meps_nn : 0 ≤ 1 - Real.exp (-2 * C.eps.toReal) :=
    sub_nonneg.mpr (Real.exp_le_one_iff.mpr (by linarith))
  have h_zeps_bound : (1 - Real.exp (-2 * C.eps.toReal)) ^ ω ≤ C.zEpsWHi.toReal :=
    (Real.rpow_le_rpow h_1meps_nn h_exp_eps hω0.le).trans h_zeps.2
  set cuspUbQ : QPair := (C.piWHi.divPos (wQ.mul gLbQ)).mul C.zEpsWHi
  have hwg_den : (wQ.mul gLbQ).posDen = true := QPair.mul_posDen hwQ_den hgLb_den
  have hwg_pos : (wQ.mul gLbQ).pos = true := by
    simp only [QPair.pos, Bool.and_eq_true, hwg_den, true_and]
    simp only [QPair.pos, Bool.and_eq_true] at hwQ_pos hgLb_pos
    rw [intLtBool_eq_true]
    exact Int.mul_pos ((intLtBool_eq_true 0 _).mp hwQ_pos.2) ((intLtBool_eq_true 0 _).mp hgLb_pos.2)
  have h_div_den : (C.piWHi.divPos (wQ.mul gLbQ)).posDen = true := QPair.divPos_posDen hpi_den hwg_pos
  have h_zEps_den : C.zEpsWHi.posDen = true := by
    have hz := hzeps; unfold checkRpowQ at hz; simp only [Bool.and_eq_true] at hz
    have hleh := hz.1.1.2; simp only [QPair.le, Bool.and_eq_true] at hleh; exact hleh.1.2
  have h_cusp_den : cuspUbQ.posDen = true := QPair.mul_posDen h_div_den h_zEps_den
  have h_cusp_le : (∫ s in (0 : ℝ)..C.eps.toReal, |suzukiKernelBase ω s|) ≤ cuspUbQ.toReal := by
    have h_cusp_ana := suzukiKernelBase_cusp_integral_le hω0 hωhalf hε0 hε15 hCusp_int
    have h_wg_le : (wQ.mul gLbQ).toReal ≤ ω * Real.Gamma ω := by
      rw [QPair.mul_toReal, hwQ_real]
      exact mul_le_mul_of_nonneg_left hgLb_le_Gamma hω0.le
    have h_wg_posR : 0 < (wQ.mul gLbQ).toReal := QPair.pos_toReal hwg_pos
    have h_p1 : Real.pi ^ ω / (ω * Real.Gamma ω) ≤ (C.piWHi.divPos (wQ.mul gLbQ)).toReal := by
      rw [QPair.divPos_toReal]
      exact div_le_div₀ hpiWHi_nn hpi_bounds.2 h_wg_posR h_wg_le
    have h_p1_nn : 0 ≤ (C.piWHi.divPos (wQ.mul gLbQ)).toReal := by
      rw [QPair.divPos_toReal]; exact div_nonneg hpiWHi_nn h_wg_posR.le
    dsimp [cuspUbQ]
    rw [QPair.mul_toReal]
    calc (∫ s in (0 : ℝ)..C.eps.toReal, |suzukiKernelBase ω s|)
        ≤ (Real.pi ^ ω / (ω * Real.Gamma ω)) * (1 - Real.exp (-2 * C.eps.toReal)) ^ ω := h_cusp_ana
      _ ≤ (C.piWHi.divPos (wQ.mul gLbQ)).toReal * C.zEpsWHi.toReal :=
          mul_le_mul h_p1 h_zeps_bound (Real.rpow_nonneg h_1meps_nn _) h_p1_nn
  -- 2. Double-integral HS bound on [0, L]^2
  have huA0 : 0 ≤ C.uA.toReal := QPair.nonneg_toReal huA_nn
  set L : ℝ := Real.log (1 + C.uA.toReal)
  have hL0 : 0 ≤ L := Real.log_nonneg (by linarith)
  have hL_le_lub : L ≤ C.lUb.toReal := by
    have h1 := log1pPartial_odd_ge (n := 0) huA0
    have h1_eq : log1pPartialR 1 C.uA.toReal = C.uA.toReal := by
      simp [log1pPartialR, Finset.sum_range_one]
    rw [h1_eq] at h1
    exact h1.trans (QPair.le_toReal huA_le_lub)
  set hR : ℝ := (1 / 100 : ℝ)
  have hh0 : 0 ≤ hR := by norm_num [hR]
  have hL_le_5h : L ≤ ((5 : ℕ) : ℝ) * hR := by
    have h5 : ((5 : ℕ) : ℝ) * hR = C.lUb.toReal := by rw [hlub_val]; norm_num [hR]
    linarith
  let pts : ℕ → ℝ := fun i => min ((i : ℝ) * hR) L
  have hpts0 : pts 0 = 0 := by simp [pts, hL0]
  have hpts5 : pts 5 = L := by
    simp only [pts]
    exact min_eq_right (by simpa using hL_le_5h)
  have hpts_mono : ∀ i : ℕ, pts i ≤ pts (i + 1) := fun i =>
    min_le_min (mul_le_mul_of_nonneg_right (by exact_mod_cast Nat.le_succ i) hh0) le_rfl
  have hpts_width : ∀ i : ℕ, pts (i + 1) - pts i ≤ hR := by
    intro i
    by_cases hi : ((i + 1 : ℕ) : ℝ) * hR ≤ L
    · have hi0 : (i : ℝ) * hR ≤ L :=
        le_trans (mul_le_mul_of_nonneg_right (by exact_mod_cast Nat.le_succ i) hh0) hi
      simp only [pts, min_eq_left hi, min_eq_left hi0]; push_cast; linarith
    · rw [show pts (i + 1) = L from min_eq_right (le_of_not_ge hi)]
      by_cases hi0 : (i : ℝ) * hR ≤ L
      · simp only [pts, min_eq_left hi0]
        linarith [le_of_not_ge hi, (by push_cast; ring : ((i + 1 : ℕ) : ℝ) * hR = (i : ℝ) * hR + hR)]
      · simp only [pts, min_eq_right (le_of_not_ge hi0), sub_self]; exact hh0
  have hlen1' : C.hsLoList.length = 7 := of_decide_eq_true hlen1
  have hlen2' : C.hsHiList.length = 7 := of_decide_eq_true hlen2
  have h_zip_spec : ∀ idx < 7,
      let s0 := baseS0List.getD idx (1, 1)
      let zLb := QPair.sub (1, 1) (expNegPartialP 3 (QPair.mul (2, 1) s0))
      QPair.pos zLb = true ∧
        checkRpowQ zLb zLb C.kW C.nW (C.hsLoList.getD idx (1, 1)) (C.hsHiList.getD idx (1, 1)) = true := by
    intro idx hidx
    have hlen_zip : (C.hsLoList.zip C.hsHiList).length = 7 := by simp [List.length_zip, hlen1', hlen2']
    have hlen_s : baseS0List.length = 7 := rfl
    have h_zw := all_zipWith_getD (fun s0 lh =>
        let u0 := QPair.mul (2, 1) s0
        let zLb := QPair.sub (1, 1) (expNegPartialP 3 u0)
        QPair.pos zLb && checkRpowQ zLb zLb C.kW C.nW lh.1 lh.2)
      (1, 1) ((1, 1), (1, 1)) baseS0List (C.hsLoList.zip C.hsHiList) h7 idx
      (by omega) (by omega)
    rw [getD_zip (1, 1) (1, 1) C.hsLoList C.hsHiList idx (by omega) (by omega)] at h_zw
    simp only [Bool.and_eq_true] at h_zw
    exact h_zw
  have h_s0_pos : ∀ idx < 7, (baseS0List.getD idx (1, 1)).pos = true := by
    intro idx hidx
    interval_cases idx <;> decide
  let kValP : ℕ → QPair := fun idx =>
    let prefHsUb := QPair.mul (2, 1) (C.piWHi.divPos gLbQ)
    let s0 := baseS0List.getD idx (1, 1)
    let expU0Ub := expNegPartialP 3 (QPair.mul (2, 1) s0)
    let zLb := QPair.sub (1, 1) expU0Ub
    let zWUb := C.hsHiList.getD idx (1, 1)
    (prefHsUb.mul expU0Ub).mul (zWUb.divPos zLb)
  have hcell_eq : ∀ idx : ℕ,
      (baseCellUbQ C idx).toReal = (1 / 100 : ℝ) * ((1 / 100 : ℝ) * (kValP idx).toReal ^ 2) := by
    intro idx
    dsimp [baseCellUbQ, kValP, gLbQ, gSumQ, wQ]
    rw [QPair.mul_toReal, QPair.mul_toReal, QPair.mul_toReal, sq]
    have h100 : QPair.toReal (1, 100) = 1 / 100 := by norm_num [QPair.toReal]
    rw [h100]; ring
  have hpref_le : 2 * Real.pi ^ ω / Real.Gamma ω ≤ (QPair.mul (2, 1) (C.piWHi.divPos gLbQ)).toReal := by
    rw [QPair.mul_toReal, QPair.divPos_toReal]
    have h2r : QPair.toReal (2, 1) = 2 := by norm_num [QPair.toReal]
    rw [h2r, mul_div_assoc']
    exact div_le_div₀ (by positivity [Real.pi_pos]) (by linarith [hpi_bounds.2]) hgLb_posR hgLb_le_Gamma
  have h_cell_y : ∀ (i : ℕ), i < 5 → ∀ (j : ℕ), j < 5 → (i : ℝ) * hR ≤ L →
      ∀ x ∈ Icc (pts i) (pts (i + 1)),
        (∫ y in pts j..pts (j + 1), K_smooth x y) ≤
          (if i + j = 0 then (0 : ℝ) else hR * ((kValP (if i + j ≤ 2 then 0 else i + j - 2)).toReal ^ 2)) := by
    intro i hi j hj hiL x hx
    have h_rhs_nn :
        0 ≤ (if i + j = 0 then (0 : ℝ) else hR * ((kValP (if i + j ≤ 2 then 0 else i + j - 2)).toReal ^ 2)) := by
      by_cases hij : i + j = 0
      · rw [if_pos hij]
      · rw [if_neg hij]; exact mul_nonneg hh0 (sq_nonneg _)
    by_cases hjL : (j : ℝ) * hR ≤ L
    swap
    · have hpt_j : pts j = L := min_eq_right (le_of_not_ge hjL)
      have hpt_j1 : pts (j + 1) = L := min_eq_right (le_trans (le_of_not_ge hjL)
        (mul_le_mul_of_nonneg_right (by exact_mod_cast Nat.le_succ j) hh0))
      rw [hpt_j, hpt_j1, intervalIntegral.integral_same]
      exact h_rhs_nn
    have hxi_0 : 0 ≤ pts i := le_min (mul_nonneg (Nat.cast_nonneg i) hh0) hL0
    have hxi_L : pts (i + 1) ≤ L := min_le_right _ _
    have hyj_0 : 0 ≤ pts j := le_min (mul_nonneg (Nat.cast_nonneg j) hh0) hL0
    have hyj_L : pts (j + 1) ≤ L := min_le_right _ _
    have hx_L : x ∈ Icc 0 L := ⟨le_trans hxi_0 hx.1, le_trans hx.2 hxi_L⟩
    have h_int_sub : IntervalIntegrable (fun y => K_smooth x y) volume (pts j) (pts (j + 1)) :=
      (hK_int_y x hx_L).mono_set (uIcc_subset_uIcc
        (by rw [uIcc_of_le hL0]; exact ⟨hyj_0, le_trans (hpts_mono j) hyj_L⟩)
        (by rw [uIcc_of_le hL0]; exact ⟨le_trans hyj_0 (hpts_mono j), hyj_L⟩))
    by_cases hij0 : i + j = 0
    · have hi0 : i = 0 := by omega
      have hj0 : j = 0 := by omega
      subst hi0; subst hj0
      simp only [↓reduceIte]
      have h_zero : ∀ y ∈ Icc (pts 0) (pts 1), K_smooth x y ≤ 0 := by
        intro y hy
        have hy_L : y ∈ Icc 0 L := ⟨le_trans hyj_0 hy.1, le_trans hy.2 hyj_L⟩
        have hpt1 : pts 1 ≤ hR := by
          simp only [pts, Nat.cast_one, one_mul]; exact min_le_left _ _
        have hx_ub : x ≤ hR := hx.2.trans hpt1
        have hy_ub : y ≤ hR := hy.2.trans hpt1
        have hxy : x + y ≤ C.eps.toReal := by
          dsimp only [hR] at hx_ub hy_ub; rw [heps_val]; linarith [hx_ub, hy_ub]
        rw [(hK_bound x hx_L y hy_L).2.1 hxy]
      have h_c0 : (∫ y in pts 0..pts 1, K_smooth x y) ≤ ∫ _y in pts 0..pts 1, (0 : ℝ) :=
        intervalIntegral.integral_mono_on (hpts_mono 0) h_int_sub intervalIntegrable_const h_zero
      simpa using h_c0
    · simp only [hij0, ↓reduceIte]
      set idx := if i + j ≤ 2 then 0 else i + j - 2
      have h_ij_not_00 : ¬ (i = 0 ∧ j = 0) := fun h => hij0 (by omega)
      have h_cell := cell_s_lo_map i j hi hj h_ij_not_00
      have hzspec := h_zip_spec idx h_cell.1
      have hs0p := h_s0_pos idx h_cell.1
      have hs0_den : (baseS0List.getD idx (1, 1)).posDen = true := by
        simp only [QPair.pos, Bool.and_eq_true] at hs0p; exact hs0p.1
      have h_ptwise : ∀ y ∈ Icc (pts j) (pts (j + 1)),
          K_smooth x y ≤ (kValP idx).toReal ^ 2 := by
        intro y hy
        have hy_L : y ∈ Icc 0 L := ⟨le_trans hyj_0 hy.1, le_trans hy.2 hyj_L⟩
        by_cases h_le_eps : x + y ≤ C.eps.toReal
        · rw [(hK_bound x hx_L y hy_L).2.1 h_le_eps]; exact sq_nonneg _
        · have h_gt_eps : C.eps.toReal < x + y := lt_of_not_ge h_le_eps
          have h_k2 := (hK_bound x hx_L y hy_L).2.2 h_gt_eps
          have hs_lo : (baseS0List.getD idx (1, 1)).toReal ≤ x + y := by
            rw [← h_cell.2]
            refine max_le (by linarith) ?_
            have hx_ge : (i : ℝ) * hR ≤ x := by simpa [pts, min_eq_left hiL] using hx.1
            have hy_ge : (j : ℝ) * hR ≤ y := by simpa [pts, min_eq_left hjL] using hy.1
            have h_sum_eq : ((i + j : ℕ) : ℝ) * (1 / 100 : ℝ) = (i : ℝ) * hR + (j : ℝ) * hR := by
              change ((i + j : ℕ) : ℝ) * hR = (i : ℝ) * hR + (j : ℝ) * hR
              push_cast; ring
            exact h_sum_eq.trans_le (add_le_add hx_ge hy_ge)
          have hs_ub : x + y ≤ 1 / 10 := by linarith [hx_L.2, hy_L.2, hL_le_lub, hlub_val]
          have hs_gt0 : 0 < x + y := lt_of_lt_of_le hε0 h_gt_eps.le
          have hkb := suzukiKernelBase_bounds_small hω0 hωhalf hs_gt0 (by linarith)
          have hpt_z := base_hs_pointwise rfl hω0 hωhalf hs_lo hs_ub
            (QPair.pos_toReal hs0p).le hs0_den hzspec.1 hzspec.2
          have hk_le_kval : suzukiKernelBase ω (x + y) ≤ (kValP idx).toReal := by
            have h_ez_nn : 0 ≤ Real.exp (-2 * (x + y)) * (1 - Real.exp (-2 * (x + y))) ^ (ω - 1) :=
              mul_nonneg (Real.exp_pos _).le
                (Real.rpow_nonneg (sub_nonneg.mpr (Real.exp_le_one_iff.mpr (by linarith))) _)
            have h_pref_nn : 0 ≤ (QPair.mul (2, 1) (C.piWHi.divPos gLbQ)).toReal := by
              rw [QPair.mul_toReal, QPair.divPos_toReal]
              exact mul_nonneg (by norm_num [QPair.toReal]) (div_nonneg hpiWHi_nn hgLb_posR.le)
            dsimp [kValP]
            rw [QPair.mul_toReal, QPair.mul_toReal, mul_assoc]
            calc suzukiKernelBase ω (x + y)
                ≤ (2 * Real.pi ^ ω / Real.Gamma ω) *
                    (Real.exp (-2 * (x + y)) * (1 - Real.exp (-2 * (x + y))) ^ (ω - 1)) := hkb.2
              _ ≤ (QPair.mul (2, 1) (C.piWHi.divPos gLbQ)).toReal * _ :=
                  mul_le_mul hpref_le hpt_z h_ez_nn h_pref_nn
              _ = _ := by simp only [QPair.mul_toReal]
          exact h_k2.trans (pow_le_pow_left₀ hkb.1 hk_le_kval 2)
      have h_c1 : (∫ y in pts j..pts (j + 1), K_smooth x y) ≤
          ∫ _y in pts j..pts (j + 1), (kValP idx).toReal ^ 2 :=
        intervalIntegral.integral_mono_on (hpts_mono j) h_int_sub intervalIntegrable_const h_ptwise
      rw [intervalIntegral.integral_const, smul_eq_mul] at h_c1
      exact h_c1.trans (mul_le_mul_of_nonneg_right (hpts_width j) (sq_nonneg _))
  have h_row_i : ∀ i ∈ Finset.range 5,
      (∫ x in pts i..pts (i + 1), ∫ y in (0 : ℝ)..L, K_smooth x y) ≤
        ∑ j ∈ Finset.range 5,
          (if i + j = 0 then (0 : ℝ) else (baseCellUbQ C (if i + j ≤ 2 then 0 else i + j - 2)).toReal) := by
    intro i hi_mem
    have hi : i < 5 := Finset.mem_range.mp hi_mem
    have h_sum_rhs_nn : 0 ≤ ∑ j ∈ Finset.range 5,
        (if i + j = 0 then (0 : ℝ) else (baseCellUbQ C (if i + j ≤ 2 then 0 else i + j - 2)).toReal) := by
      refine Finset.sum_nonneg (fun j _ => ?_)
      by_cases hij : i + j = 0
      · simp [hij]
      · simp [hij]; rw [hcell_eq]; positivity
    by_cases hiL : (i : ℝ) * hR ≤ L
    swap
    · have hpt_i : pts i = L := min_eq_right (le_of_not_ge hiL)
      have hpt_i1 : pts (i + 1) = L := min_eq_right (le_trans (le_of_not_ge hiL)
        (mul_le_mul_of_nonneg_right (by exact_mod_cast Nat.le_succ i) hh0))
      rw [hpt_i, hpt_i1, intervalIntegral.integral_same]
      exact h_sum_rhs_nn
    have hxi_0 : 0 ≤ pts i := le_min (mul_nonneg (Nat.cast_nonneg i) hh0) hL0
    have hxi_L : pts (i + 1) ≤ L := min_le_right _ _
    have h_outer_int : IntervalIntegrable
        (fun x => ∫ y in (0 : ℝ)..L, K_smooth x y) volume (pts i) (pts (i + 1)) :=
      hK_int_x.mono_set (uIcc_subset_uIcc
        (by rw [uIcc_of_le hL0]; exact ⟨hxi_0, le_trans (hpts_mono i) hxi_L⟩)
        (by rw [uIcc_of_le hL0]; exact ⟨le_trans hxi_0 (hpts_mono i), hxi_L⟩))
    set rowMax : ℝ := ∑ j ∈ Finset.range 5,
        (if i + j = 0 then (0 : ℝ) else hR * ((kValP (if i + j ≤ 2 then 0 else i + j - 2)).toReal ^ 2))
    have h_rowMax_nn : 0 ≤ rowMax := by
      refine Finset.sum_nonneg (fun j _ => ?_)
      by_cases hij : i + j = 0
      · rw [if_pos hij]
      · rw [if_neg hij]; exact mul_nonneg hh0 (sq_nonneg _)
    have h_pt_outer : ∀ x ∈ Icc (pts i) (pts (i + 1)),
        (∫ y in (0 : ℝ)..L, K_smooth x y) ≤ rowMax := by
      intro x hx
      have hx_L : x ∈ Icc 0 L := ⟨le_trans hxi_0 hx.1, le_trans hx.2 hxi_L⟩
      have h_split :
          ∑ j ∈ Finset.range 5, (∫ y in pts j..pts (j + 1), K_smooth x y) =
            ∫ y in (0 : ℝ)..L, K_smooth x y := by
        have hadj := intervalIntegral.sum_integral_adjacent_intervals (a := pts) (n := 5)
          (fun j _ => (hK_int_y x hx_L).mono_set (uIcc_subset_uIcc
            (by rw [uIcc_of_le hL0]; exact ⟨le_min (mul_nonneg (Nat.cast_nonneg j) hh0) hL0,
              le_trans (hpts_mono j) (min_le_right _ _)⟩)
            (by rw [uIcc_of_le hL0]; exact ⟨le_trans (le_min (mul_nonneg (Nat.cast_nonneg j) hh0) hL0)
              (hpts_mono j), min_le_right _ _⟩)))
        simpa [hpts0, hpts5] using hadj
      rw [← h_split]
      exact Finset.sum_le_sum (fun j hj => h_cell_y i hi j (Finset.mem_range.mp hj) hiL x hx)
    have h_int_row : (∫ x in pts i..pts (i + 1), ∫ y in (0 : ℝ)..L, K_smooth x y) ≤
        ∫ _x in pts i..pts (i + 1), rowMax :=
      intervalIntegral.integral_mono_on (hpts_mono i) h_outer_int intervalIntegrable_const h_pt_outer
    rw [intervalIntegral.integral_const, smul_eq_mul] at h_int_row
    calc (∫ x in pts i..pts (i + 1), ∫ y in (0 : ℝ)..L, K_smooth x y)
        ≤ (pts (i + 1) - pts i) * rowMax := h_int_row
      _ ≤ hR * rowMax := mul_le_mul_of_nonneg_right (hpts_width i) h_rowMax_nn
      _ = ∑ j ∈ Finset.range 5,
            (if i + j = 0 then (0 : ℝ) else (baseCellUbQ C (if i + j ≤ 2 then 0 else i + j - 2)).toReal) := by
          dsimp [rowMax]; rw [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun j _ => ?_)
          by_cases hij : i + j = 0
          · simp only [hij, ↓reduceIte, mul_zero]
          · simp only [hij, ↓reduceIte, hcell_eq]; dsimp only [hR]; try ring
  -- Denominator positivity of `baseCellUbQ C idx` for `idx < 7`
  have hcell_den : ∀ idx < 7, (baseCellUbQ C idx).posDen = true := by
    intro idx hidx
    have hz := h_zip_spec idx hidx
    have hs0p := h_s0_pos idx hidx
    have hs0_den : (baseS0List.getD idx (1, 1)).posDen = true := by
      simp only [QPair.pos, Bool.and_eq_true] at hs0p; exact hs0p.1
    have h_u0_den : (QPair.mul (2, 1) (baseS0List.getD idx (1, 1))).posDen = true :=
      QPair.mul_posDen h2_den hs0_den
    have h_exp_den := expNegPartialP_posDen _ h_u0_den 3
    have h_zLb_den := QPair.sub_posDen h1_den h_exp_den
    have h_zW_den : (C.hsHiList.getD idx (1, 1)).posDen = true := by
      have hcz := hz.2; unfold checkRpowQ at hcz; simp only [Bool.and_eq_true] at hcz
      have hleh := hcz.1.1.2; simp only [QPair.le, Bool.and_eq_true] at hleh; exact hleh.1.2
    have h100 : QPair.posDen (1, 100) = true := by decide
    have hk_den : (kValP idx).posDen = true :=
      QPair.mul_posDen (QPair.mul_posDen (QPair.mul_posDen h2_den (QPair.divPos_posDen hpi_den hgLb_pos)) h_exp_den)
        (QPair.divPos_posDen h_zW_den hz.1)
    exact QPair.mul_posDen (QPair.mul_posDen h100 h100) (QPair.mul_posDen hk_den hk_den)
  have h_double_le :
      (∫ x in (0 : ℝ)..L, ∫ y in (0 : ℝ)..L, K_smooth x y) ≤ C.hsSqBound.toReal := by
    have h_split_x :
        ∑ i ∈ Finset.range 5, (∫ x in pts i..pts (i + 1), ∫ y in (0 : ℝ)..L, K_smooth x y) =
          ∫ x in (0 : ℝ)..L, ∫ y in (0 : ℝ)..L, K_smooth x y := by
      have hadj := intervalIntegral.sum_integral_adjacent_intervals (a := pts) (n := 5)
        (fun i _ => hK_int_x.mono_set (uIcc_subset_uIcc
          (by rw [uIcc_of_le hL0]; exact ⟨le_min (mul_nonneg (Nat.cast_nonneg i) hh0) hL0,
            le_trans (hpts_mono i) (min_le_right _ _)⟩)
          (by rw [uIcc_of_le hL0]; exact ⟨le_trans (le_min (mul_nonneg (Nat.cast_nonneg i) hh0) hL0)
            (hpts_mono i), min_le_right _ _⟩)))
      simpa [hpts0, hpts5] using hadj
    have h_sum_25 := Finset.sum_le_sum h_row_i
    rw [h_split_x] at h_sum_25
    have h_comb :
        (∑ i ∈ Finset.range 5, ∑ j ∈ Finset.range 5,
          (if i + j = 0 then (0 : ℝ) else (baseCellUbQ C (if i + j ≤ 2 then 0 else i + j - 2)).toReal)) =
        (((((((QPair.mul (5, 1) (baseCellUbQ C 0)).add (QPair.mul (4, 1) (baseCellUbQ C 1))).add
          (QPair.mul (5, 1) (baseCellUbQ C 2))).add (QPair.mul (4, 1) (baseCellUbQ C 3))).add
          (QPair.mul (3, 1) (baseCellUbQ C 4))).add (QPair.mul (2, 1) (baseCellUbQ C 5))).add (baseCellUbQ C 6)).toReal := by
      have hm_den : ∀ m : Int, QPair.posDen (m, 1) = true := fun _ => by
        dsimp only [QPair.posDen]; decide
      have ha0 := QPair.mul_posDen (hm_den 5) (hcell_den 0 (by omega))
      have ha1 := QPair.mul_posDen (hm_den 4) (hcell_den 1 (by omega))
      have ha2 := QPair.mul_posDen (hm_den 5) (hcell_den 2 (by omega))
      have ha3 := QPair.mul_posDen (hm_den 4) (hcell_den 3 (by omega))
      have ha4 := QPair.mul_posDen (hm_den 3) (hcell_den 4 (by omega))
      have ha5 := QPair.mul_posDen (hm_den 2) (hcell_den 5 (by omega))
      have ha6 := hcell_den 6 (by omega)
      rw [QPair.add_toReal (QPair.add_posDen (QPair.add_posDen (QPair.add_posDen (QPair.add_posDen
          (QPair.add_posDen ha0 ha1) ha2) ha3) ha4) ha5) ha6,
        QPair.add_toReal (QPair.add_posDen (QPair.add_posDen (QPair.add_posDen
          (QPair.add_posDen ha0 ha1) ha2) ha3) ha4) ha5,
        QPair.add_toReal (QPair.add_posDen (QPair.add_posDen (QPair.add_posDen ha0 ha1) ha2) ha3) ha4,
        QPair.add_toReal (QPair.add_posDen (QPair.add_posDen ha0 ha1) ha2) ha3,
        QPair.add_toReal (QPair.add_posDen ha0 ha1) ha2,
        QPair.add_toReal ha0 ha1]
      simp only [QPair.mul_toReal, Finset.sum_range_succ, Finset.sum_range_zero, zero_add]
      norm_num [QPair.toReal]
      ring
    rw [h_comb] at h_sum_25
    exact h_sum_25.trans (QPair.le_toReal hhs_le)
  have h_tot_lt1 : cuspUbQ.toReal + C.hsRatUb.toReal < 1 := by
    have h_rat_den : C.hsRatUb.posDen = true := by
      simp only [QPair.nonneg, Bool.and_eq_true] at hrat_nn; exact hrat_nn.1
    have h_lt : (cuspUbQ.add C.hsRatUb).toReal < QPair.toReal (1, 1) := QPair.lt_toReal hsum_lt1
    rw [QPair.add_toReal h_cusp_den h_rat_den] at h_lt
    have h1r : QPair.toReal (1, 1) = 1 := by norm_num [QPair.toReal]
    linarith [h_lt, h1r]
  refine ⟨cuspUbQ.toReal + C.hsRatUb.toReal, h_tot_lt1, fun f => ?_⟩
  have hT_tri : ‖T f‖ ≤ ‖T_cusp f‖ + ‖T_smooth f‖ := by
    rw [hSplit, ContinuousLinearMap.add_apply]; exact norm_add_le _ _
  have h_cusp_f : ‖T_cusp f‖ ≤ cuspUbQ.toReal * ‖f‖ :=
    (hCusp f).trans (mul_le_mul_of_nonneg_right h_cusp_le (norm_nonneg f))
  have h_hs_sq_f : ‖T_smooth f‖ ^ 2 ≤ (C.hsRatUb.toReal * ‖f‖) ^ 2 := by
    have h_sq_ub : C.hsSqBound.toReal ≤ C.hsRatUb.toReal ^ 2 := by
      have h := QPair.le_toReal hsq_le_rat
      rw [QPair.mul_toReal, ← sq] at h
      exact h
    calc ‖T_smooth f‖ ^ 2
        ≤ (∫ x in (0 : ℝ)..L, ∫ y in (0 : ℝ)..L, K_smooth x y) * ‖f‖ ^ 2 := hHS f
      _ ≤ C.hsSqBound.toReal * ‖f‖ ^ 2 := mul_le_mul_of_nonneg_right h_double_le (sq_nonneg _)
      _ ≤ C.hsRatUb.toReal ^ 2 * ‖f‖ ^ 2 := mul_le_mul_of_nonneg_right h_sq_ub (sq_nonneg _)
      _ = (C.hsRatUb.toReal * ‖f‖) ^ 2 := by ring
  have h_hs_f : ‖T_smooth f‖ ≤ C.hsRatUb.toReal * ‖f‖ := by
    have hr_nn : 0 ≤ C.hsRatUb.toReal * ‖f‖ :=
      mul_nonneg (QPair.nonneg_toReal hrat_nn) (norm_nonneg f)
    nlinarith [norm_nonneg (T_smooth f), hr_nn, h_hs_sq_f]
  linarith [hT_tri, h_cusp_f, h_hs_f]

/-- Concrete kernel-verified base-horizon certificate for `a = 1.05 = 1 + 1/20` at `ω = 1/4`. -/
def baseCertA1p05W0p25 : BaseHorizonCert where
  kW := 1
  nW := 4
  uA := (1, 20)
  lUb := (1, 20)
  eps := (1, 50)
  gammaM := (3, 1)
  gammaTerms := 7
  gammaMLo := (329, 250)
  gammaMHi := (13161, 10000)
  piWLo := (13313, 10000)
  piWHi := (6657, 5000)
  zEpsWLo := (4449, 10000)
  zEpsWHi := (89, 200)
  hsLoList := [(4449, 10000), (4911, 10000), (329, 625), (5551, 10000), (1159, 2000), (3003, 5000), (3097, 5000)]
  hsHiList := [(89, 200), (307, 625), (1053, 2000), (347, 625), (1449, 2500), (6007, 10000), (1239, 2000)]
  hsSqBound := (729, 10000)
  hsRatUb := (27, 100)

/-- Concrete kernel-verified base-horizon certificate for `a = 1.05 = 1 + 1/20` at `ω = 7/20`. -/
def baseCertA1p05W0p35 : BaseHorizonCert where
  kW := 7
  nW := 20
  uA := (1, 20)
  lUb := (1, 20)
  eps := (1, 50)
  gammaM := (3, 1)
  gammaTerms := 7
  gammaMLo := (14689, 10000)
  gammaMHi := (1469, 1000)
  piWLo := (14927, 10000)
  piWHi := (14929, 10000)
  zEpsWLo := (1609, 5000)
  zEpsWHi := (3219, 10000)
  hsLoList := [(1609, 5000), (739, 2000), (509, 1250), (4387, 10000), (4659, 10000), (4899, 10000), (2557, 5000)]
  hsHiList := [(3219, 10000), (231, 625), (4073, 10000), (1097, 2500), (233, 500), (49, 100), (1023, 2000)]
  hsSqBound := (64, 625)
  hsRatUb := (8, 25)

theorem baseCertA1p05W0p25_valid : verifyBaseHorizonCert baseCertA1p05W0p25 = true := by decide

theorem baseCertA1p05W0p35_valid : verifyBaseHorizonCert baseCertA1p05W0p35 = true := by decide

/-- Unconditional in-kernel base-horizon contraction at `a = 1.05, ω = 1/4`. -/
theorem base_horizon_a1p05_w0p25_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T T_cusp T_smooth : H →L[ℂ] H) (hSplit : T = T_cusp + T_smooth)
    (hCusp_int : IntervalIntegrable (fun s => |suzukiKernelBase ((1 : ℝ) / 4) s|) volume 0 (1 / 50 : ℝ))
    (hCusp : ∀ f : H, ‖T_cusp f‖ ≤ (∫ s in (0 : ℝ)..(1 / 50 : ℝ), |suzukiKernelBase ((1 : ℝ) / 4) s|) * ‖f‖)
    (K_smooth : ℝ → ℝ → ℝ)
    (hK_bound : ∀ x ∈ Icc 0 (Real.log (1 + (1 / 20 : ℝ))),
      ∀ y ∈ Icc 0 (Real.log (1 + (1 / 20 : ℝ))),
      0 ≤ K_smooth x y ∧ (x + y ≤ (1 / 50 : ℝ) → K_smooth x y = 0) ∧
      ((1 / 50 : ℝ) < x + y → K_smooth x y ≤ suzukiKernelBase ((1 : ℝ) / 4) (x + y) ^ 2))
    (hK_int_y : ∀ x ∈ Icc 0 (Real.log (1 + (1 / 20 : ℝ))),
      IntervalIntegrable (fun y => K_smooth x y) volume 0 (Real.log (1 + (1 / 20 : ℝ))))
    (hK_int_x : IntervalIntegrable
      (fun x => ∫ y in (0 : ℝ)..(Real.log (1 + (1 / 20 : ℝ))), K_smooth x y)
      volume 0 (Real.log (1 + (1 / 20 : ℝ))))
    (hHS : ∀ f : H, ‖T_smooth f‖ ^ 2 ≤
      (∫ x in (0 : ℝ)..(Real.log (1 + (1 / 20 : ℝ))),
        ∫ y in (0 : ℝ)..(Real.log (1 + (1 / 20 : ℝ))), K_smooth x y) * ‖f‖ ^ 2) :
    ∃ r : ℝ, r < 1 ∧ ∀ f : H, ‖T f‖ ≤ r * ‖f‖ := by
  have hk := in_kernel_suzuki_base_horizon_contraction T T_cusp T_smooth hSplit baseCertA1p05W0p25
  have h_w : ((baseCertA1p05W0p25.kW : ℝ) / (baseCertA1p05W0p25.nW : ℝ)) = (1 : ℝ) / 4 := by
    norm_num [baseCertA1p05W0p25]
  have h_eps : baseCertA1p05W0p25.eps.toReal = (1 / 50 : ℝ) := by
    norm_num [baseCertA1p05W0p25, QPair.toReal]
  have h_uA : baseCertA1p05W0p25.uA.toReal = (1 / 20 : ℝ) := by
    norm_num [baseCertA1p05W0p25, QPair.toReal]
  rw [h_w, h_eps, h_uA] at hk
  exact hk hCusp_int hCusp K_smooth hK_bound hK_int_y hK_int_x hHS baseCertA1p05W0p25_valid

/-- Unconditional in-kernel base-horizon contraction at `a = 1.05, ω = 7/20`. -/
theorem base_horizon_a1p05_w0p35_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T T_cusp T_smooth : H →L[ℂ] H) (hSplit : T = T_cusp + T_smooth)
    (hCusp_int : IntervalIntegrable (fun s => |suzukiKernelBase ((7 : ℝ) / 20) s|) volume 0 (1 / 50 : ℝ))
    (hCusp : ∀ f : H, ‖T_cusp f‖ ≤ (∫ s in (0 : ℝ)..(1 / 50 : ℝ), |suzukiKernelBase ((7 : ℝ) / 20) s|) * ‖f‖)
    (K_smooth : ℝ → ℝ → ℝ)
    (hK_bound : ∀ x ∈ Icc 0 (Real.log (1 + (1 / 20 : ℝ))),
      ∀ y ∈ Icc 0 (Real.log (1 + (1 / 20 : ℝ))),
      0 ≤ K_smooth x y ∧ (x + y ≤ (1 / 50 : ℝ) → K_smooth x y = 0) ∧
      ((1 / 50 : ℝ) < x + y → K_smooth x y ≤ suzukiKernelBase ((7 : ℝ) / 20) (x + y) ^ 2))
    (hK_int_y : ∀ x ∈ Icc 0 (Real.log (1 + (1 / 20 : ℝ))),
      IntervalIntegrable (fun y => K_smooth x y) volume 0 (Real.log (1 + (1 / 20 : ℝ))))
    (hK_int_x : IntervalIntegrable
      (fun x => ∫ y in (0 : ℝ)..(Real.log (1 + (1 / 20 : ℝ))), K_smooth x y)
      volume 0 (Real.log (1 + (1 / 20 : ℝ))))
    (hHS : ∀ f : H, ‖T_smooth f‖ ^ 2 ≤
      (∫ x in (0 : ℝ)..(Real.log (1 + (1 / 20 : ℝ))),
        ∫ y in (0 : ℝ)..(Real.log (1 + (1 / 20 : ℝ))), K_smooth x y) * ‖f‖ ^ 2) :
    ∃ r : ℝ, r < 1 ∧ ∀ f : H, ‖T f‖ ≤ r * ‖f‖ := by
  have hk := in_kernel_suzuki_base_horizon_contraction T T_cusp T_smooth hSplit baseCertA1p05W0p35
  have h_w : ((baseCertA1p05W0p35.kW : ℝ) / (baseCertA1p05W0p35.nW : ℝ)) = (7 : ℝ) / 20 := by
    norm_num [baseCertA1p05W0p35]
  have h_eps : baseCertA1p05W0p35.eps.toReal = (1 / 50 : ℝ) := by
    norm_num [baseCertA1p05W0p35, QPair.toReal]
  have h_uA : baseCertA1p05W0p35.uA.toReal = (1 / 20 : ℝ) := by
    norm_num [baseCertA1p05W0p35, QPair.toReal]
  rw [h_w, h_eps, h_uA] at hk
  exact hk hCusp_int hCusp K_smooth hK_bound hK_int_y hK_int_x hHS baseCertA1p05W0p35_valid

end BaseHorizonContraction

/-! ### Part 4: Integer-Scaled Square-Free `L D L^T` Kernel Verifier & Arrow-Schur Bridge -/

section IntLDLCertificate

/-- Check that `row i` has exact length `start + i`. -/
def checkTriLengths (start : ℕ) : List (List Int) → Bool
  | [] => true
  | row :: rest => row.length == start && checkTriLengths (start + 1) rest

lemma checkTriLengths_length {start : ℕ} {tri : List (List Int)}
    (h : checkTriLengths start tri = true) {i : ℕ} (hi : i < tri.length) :
    (tri.getD i []).length = start + i := by
  induction tri generalizing start i with
  | nil => simp at hi
  | cons row rest ih =>
      simp only [checkTriLengths, Bool.and_eq_true, beq_iff_eq] at h
      cases i with
      | zero => simpa using h.1
      | succ i' =>
          have hi' : i' < rest.length := Nat.succ_lt_succ_iff.mp (by simpa using hi)
          rw [List.getD_cons_succ, ih h.2 hi']
          omega

/-- Componentwise `Int` product stopping at the shorter list. -/
def zipWithIntMul : List Int → List Int → List Int
  | a :: as, b :: bs => (a * b) :: zipWithIntMul as bs
  | _, _ => []

/-- Dot product of two `Int` lists stopping at the shorter list. -/
def dotPrefix : List Int → List Int → Int
  | a :: as, b :: bs => a * b + dotPrefix as bs
  | _, _ => 0

private lemma zipWithIntMul_getD (xs ys : List Int) (k : ℕ) :
    (zipWithIntMul xs ys).getD k 0 =
      if k < min xs.length ys.length then xs.getD k 0 * ys.getD k 0 else 0 := by
  induction xs generalizing ys k with
  | nil => simp [zipWithIntMul]
  | cons x xs ih =>
      cases ys with
      | nil => simp [zipWithIntMul]
      | cons y ys =>
          cases k with
          | zero => simp [zipWithIntMul]
          | succ k' => simpa [zipWithIntMul, Nat.succ_lt_succ_iff] using ih ys k'

private lemma zipWithIntMul_length (xs ys : List Int) :
    (zipWithIntMul xs ys).length = min xs.length ys.length := by
  induction xs generalizing ys with
  | nil => simp [zipWithIntMul]
  | cons x xs ih =>
      cases ys with
      | nil => simp [zipWithIntMul]
      | cons y ys => simpa [zipWithIntMul] using ih ys

private lemma zipWith_getD {α β γ : Type*} (f : α → β → γ)
    (dA : α) (dB : β) (dC : γ) (xs : List α) (ys : List β) (i : ℕ)
    (hx : i < xs.length) (hy : i < ys.length) :
    (List.zipWith f xs ys).getD i dC = f (xs.getD i dA) (ys.getD i dB) := by
  induction xs generalizing ys i with
  | nil => simp at hx
  | cons x xs ih =>
      cases ys with
      | nil => simp at hy
      | cons y ys =>
          cases i with
          | zero => simp [List.zipWith]
          | succ i' =>
              exact ih ys i' (Nat.succ_lt_succ_iff.mp hx) (Nat.succ_lt_succ_iff.mp hy)

private lemma map_getD {α β : Type*} (f : α → β) (dA : α) (dB : β) (xs : List α) (i : ℕ)
    (hx : i < xs.length) :
    (xs.map f).getD i dB = f (xs.getD i dA) := by
  induction xs generalizing i with
  | nil => simp at hx
  | cons x xs ih =>
      cases i with
      | zero => simp
      | succ i' => exact ih i' (Nat.succ_lt_succ_iff.mp hx)

private lemma dotPrefix_eq_sum (xs ys : List Int) (m : ℕ)
    (hx : m ≤ xs.length) (hy : ys.length = m) :
    dotPrefix xs ys = ∑ k ∈ Finset.range m, xs.getD k 0 * ys.getD k 0 := by
  induction xs generalizing ys m with
  | nil =>
      have hm : m = 0 := by simpa using hx
      subst hm; simp [dotPrefix]
  | cons x xs ih =>
      cases ys with
      | nil =>
          have hm : m = 0 := by simpa using hy.symm
          subst hm; simp [dotPrefix]
      | cons y ys =>
          cases m with
          | zero => simp at hy
          | succ m' =>
              have hx' : m' ≤ xs.length := Nat.succ_le_succ_iff.mp hx
              have hy' : ys.length = m' := Nat.succ.inj hy
              rw [dotPrefix, ih ys m' hx' hy', Finset.sum_range_succ']
              simp [add_comm]

/-- Compute lower-triangular residual `E = scale * M - L D L^T` row-by-row with zero `get!` calls. -/
def computeETri (scale : Int) (mTri lTri : List (List Int)) (dVec : List Int) : List (List Int) :=
  let ldTri := lTri.map (fun l => zipWithIntMul l dVec)
  List.zipWith (fun mRow ldRow =>
    List.zipWith (fun m_ij lRow_j => scale * m_ij - dotPrefix ldRow lRow_j) mRow lTri)
    mTri ldTri

/-- Split non-empty list into `(init, last)`. -/
def splitLast? : List Int → Option (List Int × Int)
  | [] => none
  | [x] => some ([], x)
  | x :: y :: rest =>
      match splitLast? (y :: rest) with
      | some (ys, d) => some (x :: ys, d)
      | none => none

private lemma splitLast?_eq_some {xs ys : List Int} {d : Int}
    (h : splitLast? xs = some (ys, d)) :
    xs.length = ys.length + 1 ∧
      (∀ j < ys.length, xs.getD j 0 = ys.getD j 0) ∧
      xs.getD ys.length 0 = d := by
  match xs with
  | [] => simp [splitLast?] at h
  | [x] =>
      simp only [splitLast?, Option.some.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      simp
  | x :: y :: rest =>
      simp only [splitLast?] at h
      cases hsub : splitLast? (y :: rest) with
      | none => rw [hsub] at h; simp at h
      | some p =>
          rw [hsub] at h
          rcases p with ⟨zs, d'⟩
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          rcases h with ⟨rfl, rfl⟩
          have ih := splitLast?_eq_some hsub
          refine ⟨by simp [ih.1], fun j hj => ?_, ?_⟩
          · cases j with
            | zero => simp
            | succ j' => exact ih.2.1 j' (Nat.succ_lt_succ_iff.mp hj)
          · exact ih.2.2

/-- Sum of `intAbs` over a list. -/
def sumIntAbs : List Int → Int
  | [] => 0
  | x :: xs => intAbs x + sumIntAbs xs

private lemma sumIntAbs_eq (xs : List Int) :
    sumIntAbs xs = ∑ j ∈ Finset.range xs.length, intAbs (xs.getD j 0) := by
  induction xs with
  | nil => simp [sumIntAbs]
  | cons x xs ih =>
      rw [sumIntAbs, ih]
      simp only [List.length_cons, Finset.sum_range_succ', List.getD_cons_zero, List.getD_cons_succ]
      ring

/-- Pointwise addition `|off[j]| + acc[j]` extending past shorter lists cleanly. -/
def addAbsOff : List Int → List Int → List Int
  | a :: as, b :: bs => (intAbs a + b) :: addAbsOff as bs
  | a :: as, [] => intAbs a :: addAbsOff as []
  | [], bs => bs

private lemma addAbsOff_getD (off acc : List Int) (j : ℕ) :
    (addAbsOff off acc).getD j 0 =
      (if j < off.length then intAbs (off.getD j 0) else 0) + acc.getD j 0 := by
  induction off generalizing acc j with
  | nil => simp [addAbsOff]
  | cons a as ih =>
      cases acc with
      | nil =>
          cases j with
          | zero => simp [addAbsOff]
          | succ j' => simpa [addAbsOff, Nat.succ_lt_succ_iff] using ih [] j'
      | cons b bs =>
          cases j with
          | zero => simp [addAbsOff]
          | succ j' => simpa [addAbsOff, Nat.succ_lt_succ_iff] using ih bs j'

/-- Backwards fold checking diagonal dominance on a lower-triangular matrix `eTri`. -/
def checkGershgorinAux : List (List Int) → ℕ → Option (List Int)
  | [], _ => some []
  | row :: rest, i =>
      match checkGershgorinAux rest (i + 1), splitLast? row with
      | some colSums, some (off, diag) =>
          let rowOff := sumIntAbs off
          let colOff := colSums.getD i 0
          if intLeBool (rowOff + colOff) diag then
            some (addAbsOff off colSums)
          else none
      | _, _ => none

/-- Check symmetric Gershgorin dominance `E_{ii} ≥ ∑_{j ≠ i} |E_{ij}|` on lower-triangular `eTri`. -/
def checkGershgorinTri (eTri : List (List Int)) : Bool :=
  (checkGershgorinAux eTri 0).isSome

/-- Fast decidable in-kernel positivity checker on integer lower-triangular matrices:
verifies `scale > 0`, triangular shapes, `dVec ≥ 0`, and symmetric Gershgorin diagonal dominance
of the exact residual `E = scale * M - L D L^T`. Zero `ℚ` GCD overhead. -/
def checkIntLDLPosDef (scale : Int) (mTri lTri : List (List Int)) (dVec : List Int) : Bool :=
  intLtBool 0 scale &&
  (mTri.length == dVec.length) &&
  (lTri.length == dVec.length) &&
  dVec.all (intLeBool 0 ·) &&
  checkTriLengths 1 mTri &&
  checkTriLengths 1 lTri &&
  checkGershgorinTri (computeETri scale mTri lTri dVec)

/-- Symmetric lookup from lower-triangular `List (List Int)`. -/
def symTriGet (tri : List (List Int)) (i j : ℕ) : Int :=
  if j ≤ i then (tri.getD i []).getD j 0 else (tri.getD j []).getD i 0

/-- Lower-triangular lookup (`0` above diagonal). -/
def lTriGet (tri : List (List Int)) (i k : ℕ) : Int :=
  if k ≤ i then (tri.getD i []).getD k 0 else 0

lemma symTriGet_symm (tri : List (List Int)) (i j : ℕ) :
    symTriGet tri i j = symTriGet tri j i := by
  by_cases h1 : j ≤ i <;> by_cases h2 : i ≤ j
  · have hij : i = j := Nat.le_antisymm h2 h1
    subst hij; rfl
  · simp [symTriGet, h1, h2]
  · simp [symTriGet, h1, h2]
  · exfalso; exact h1 (Nat.le_of_lt (Nat.lt_of_not_ge h2))

private lemma checkGershgorinAux_spec :
    ∀ (rows : List (List Int)) (start : ℕ) (colSums : List Int),
      checkTriLengths (start + 1) rows = true →
      checkGershgorinAux rows start = some colSums →
      (∀ j : ℕ, colSums.getD j 0 =
        ∑ k ∈ Finset.range rows.length,
          if j < start + k then intAbs ((rows.getD k []).getD j 0) else 0) ∧
      (∀ p < rows.length,
        (∑ j ∈ Finset.range (start + p), intAbs ((rows.getD p []).getD j 0)) +
          (∑ k ∈ Finset.range (rows.length - (p + 1)),
            intAbs ((rows.getD (p + 1 + k) []).getD (start + p) 0)) ≤
          (rows.getD p []).getD (start + p) 0) := by
  intro rows
  induction rows with
  | nil =>
      intro start colSums _ haux
      simp only [checkGershgorinAux, Option.some.injEq] at haux
      subst haux
      exact ⟨fun j => by simp, fun p hp => by simp at hp⟩
  | cons row rest ih =>
      intro start colSums hlen haux
      simp only [checkTriLengths, Bool.and_eq_true, beq_iff_eq] at hlen
      simp only [checkGershgorinAux] at haux
      cases hsub : checkGershgorinAux rest (start + 1) with
      | none => rw [hsub] at haux; simp at haux
      | some cs =>
          rw [hsub] at haux
          cases hsp : splitLast? row with
          | none => rw [hsp] at haux; simp at haux
          | some p =>
              rw [hsp] at haux
              rcases p with ⟨off, diag⟩
              have hsp_eq := splitLast?_eq_some hsp
              have hoff_len : off.length = start := by omega
              by_cases hle : intLeBool (sumIntAbs off + cs.getD start 0) diag = true
              · simp only [hle, ↓reduceIte, Option.some.injEq] at haux
                subst haux
                have ih_res := ih (start + 1) cs hlen.2 hsub
                constructor
                · intro j
                  rw [addAbsOff_getD, ih_res.1 j, List.length_cons, Finset.sum_range_succ']
                  simp only [Nat.add_zero, List.getD_cons_zero]
                  have h_head : (if j < start then intAbs (row.getD j 0) else 0) =
                      (if j < off.length then intAbs (off.getD j 0) else 0) := by
                    rw [hoff_len]
                    split_ifs with hj
                    · rw [hsp_eq.2.1 j (by omega)]
                    · rfl
                  have h_tail : (∑ x ∈ Finset.range rest.length,
                      if j < start + (x + 1) then intAbs (((row :: rest).getD (x + 1) []).getD j 0) else 0) =
                      (∑ k ∈ Finset.range rest.length,
                        if j < start + 1 + k then intAbs ((rest.getD k []).getD j 0) else 0) := by
                    refine Finset.sum_congr rfl (fun k _ => ?_)
                    rw [List.getD_cons_succ, show start + (k + 1) = start + 1 + k by omega]
                  rw [← h_head, ← h_tail, add_comm]
                · intro p hp
                  cases p with
                  | zero =>
                      have h_dom := (intLeBool_eq_true _ _).mp hle
                      have h_off_eq : sumIntAbs off =
                          ∑ j ∈ Finset.range start, intAbs (row.getD j 0) := by
                        rw [sumIntAbs_eq, hoff_len]
                        refine Finset.sum_congr rfl (fun j hj => ?_)
                        rw [hsp_eq.2.1 j (by rw [hoff_len]; exact Finset.mem_range.mp hj)]
                      have h_cs_eq : cs.getD start 0 =
                          ∑ k ∈ Finset.range rest.length,
                            intAbs ((rest.getD k []).getD start 0) := by
                        rw [ih_res.1 start]
                        refine Finset.sum_congr rfl (fun k _ => ?_)
                        have hlt : start < start + 1 + k := by omega
                        simp [hlt]
                      have h_diag_eq : (row.getD start 0) = diag := by
                        rw [← hoff_len]; exact hsp_eq.2.2
                      simp only [Nat.add_zero, List.length_cons, Nat.add_sub_cancel,
                        List.getD_cons_zero]
                      have h_shift :
                          (∑ k ∈ Finset.range rest.length,
                            intAbs (((row :: rest).getD (1 + k) []).getD start 0)) =
                          ∑ k ∈ Finset.range rest.length,
                            intAbs ((rest.getD k []).getD start 0) := by
                        refine Finset.sum_congr rfl (fun k _ => ?_)
                        rw [show 1 + k = k + 1 by omega]; rfl
                      rw [h_shift, ← h_off_eq, ← h_cs_eq, h_diag_eq]
                      exact h_dom
                  | succ p' =>
                      have hp' : p' < rest.length := Nat.succ_lt_succ_iff.mp (by simpa using hp)
                      have ih2 := ih_res.2 p' hp'
                      have h_idx : start + 1 + p' = start + (p' + 1) := by omega
                      have h_sub : (row :: rest).length - (p' + 1 + 1) = rest.length - (p' + 1) := by
                        simp only [List.length_cons]; omega
                      rw [h_sub]
                      have h_get1 : ((row :: rest).getD (p' + 1) []) = rest.getD p' [] := rfl
                      rw [h_get1, ← h_idx]
                      have h_shift :
                          (∑ k ∈ Finset.range (rest.length - (p' + 1)),
                            intAbs (((row :: rest).getD (p' + 1 + 1 + k) []).getD (start + 1 + p') 0)) =
                          ∑ k ∈ Finset.range (rest.length - (p' + 1)),
                            intAbs ((rest.getD (p' + 1 + k) []).getD (start + 1 + p') 0) := by
                        refine Finset.sum_congr rfl (fun k _ => ?_)
                        have h_p1k : p' + 1 + 1 + k = (p' + 1 + k) + 1 := by omega
                        rw [h_p1k]; rfl
                      rw [h_shift]
                      exact ih2
              · simp only [hle, Bool.false_eq_true, ↓reduceIte] at haux
                simp at haux

/-- **Main In-Kernel Matrix Positivity Theorem**:
If `checkIntLDLPosDef scale mTri lTri dVec = true`, then the symmetric real quadratic form
`v ↦ ∑ i j, (symTriGet mTri i j : ℝ) * v i * v j` is positive semidefinite on `Fin n → ℝ`. -/
theorem int_ldl_certificate_implies_posSemidef
    {n : ℕ} {scale : Int} {mTri lTri : List (List Int)} {dVec : List Int}
    (hchk : checkIntLDLPosDef scale mTri lTri dVec = true)
    (hlen : mTri.length = n) :
    ∀ v : Fin n → ℝ,
      0 ≤ ∑ i : Fin n, ∑ j : Fin n, (symTriGet mTri i.1 j.1 : ℝ) * v i * v j := by
  unfold checkIntLDLPosDef at hchk
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at hchk
  have hscale := hchk.1.1.1.1.1.1
  have hm_len := hchk.1.1.1.1.1.2
  have hl_len := hchk.1.1.1.1.2
  have hd_nn := hchk.1.1.1.2
  have hm_tri := hchk.1.1.2
  have hl_tri := hchk.1.2
  have hgersh := hchk.2
  have hscale_pos : (0 : Int) < scale := (intLtBool_eq_true 0 scale).mp hscale
  have hscaleR : (0 : ℝ) < (scale : ℝ) := by exact_mod_cast hscale_pos
  have hd_len : dVec.length = n := by omega
  have hl_len' : lTri.length = n := by omega
  have hd_nonneg : ∀ k : Fin n, (0 : ℝ) ≤ (dVec.getD k.1 0 : ℝ) := by
    intro k
    have hmem : dVec.getD k.1 0 ∈ dVec := by
      rw [List.getD_eq_getElem?_getD]
      have hk : k.1 < dVec.length := by omega
      simp [List.getElem?_eq_getElem hk]
    exact_mod_cast (intLeBool_eq_true 0 (dVec.getD k.1 0)).mp (hd_nn _ hmem)
  set eTri := computeETri scale mTri lTri dVec
  have he_len : eTri.length = n := by
    simp [eTri, computeETri, List.length_zipWith, hlen, hl_len']
  have he_tri : checkTriLengths 1 eTri = true := by
    have h_aux : ∀ (s : ℕ) (ms lds : List (List Int)),
        checkTriLengths s ms = true → ms.length = lds.length → s + ms.length ≤ lTri.length + 1 →
        checkTriLengths s (List.zipWith (fun mRow ldRow =>
          List.zipWith (fun m_ij lRow_j => scale * m_ij - dotPrefix ldRow lRow_j) mRow lTri) ms lds) = true := by
      intro s ms
      induction ms generalizing s with
      | nil => intro lds _ _ _; cases lds <;> simp [List.zipWith, checkTriLengths]
      | cons mRow mRest ih =>
          intro lds hm hmlen hsl
          cases lds with
          | nil => simp at hmlen
          | cons ldRow ldRest =>
              simp only [checkTriLengths, Bool.and_eq_true, beq_iff_eq] at hm
              simp only [List.zipWith, checkTriLengths, Bool.and_eq_true, beq_iff_eq, List.length_zipWith]
              constructor
              · simp at hsl; omega
              · exact ih (s + 1) ldRest hm.2 (Nat.succ.inj hmlen) (by simp at hsl; omega)
    exact h_aux 1 mTri (lTri.map (fun l => zipWithIntMul l dVec)) hm_tri
      (by simp [hm_len, hl_len]) (by simp [hm_len, hl_len]; omega)
  have he_dom_spec : ∀ i : Fin n,
      (∑ j ∈ Finset.univ.erase i, |(symTriGet eTri i.1 j.1 : ℝ)|) ≤ (symTriGet eTri i.1 i.1 : ℝ) := by
    unfold checkGershgorinTri at hgersh
    cases hopt : checkGershgorinAux eTri 0 with
    | none => rw [hopt] at hgersh; simp at hgersh
    | some colSums =>
        have hspec := checkGershgorinAux_spec eTri 0 colSums he_tri hopt
        intro i
        have hi_e : i.1 < eTri.length := by omega
        have hi_spec := hspec.2 i.1 hi_e
        simp only [Nat.zero_add] at hi_spec
        have h_erase_split :
            (∑ j ∈ Finset.univ.erase i, |(symTriGet eTri i.1 j.1 : ℝ)|) =
            (∑ j ∈ Finset.range i.1, |((eTri.getD i.1 []).getD j 0 : ℝ)|) +
            (∑ k ∈ Finset.range (n - (i.1 + 1)), |((eTri.getD (i.1 + 1 + k) []).getD i.1 0 : ℝ)|) := by
          have h_bij :
              (∑ j : Fin n, if j ≠ i then |(symTriGet eTri i.1 j.1 : ℝ)| else 0) =
              (∑ j ∈ Finset.range i.1, |((eTri.getD i.1 []).getD j 0 : ℝ)|) +
              (∑ k ∈ Finset.range (n - (i.1 + 1)), |((eTri.getD (i.1 + 1 + k) []).getD i.1 0 : ℝ)|) := by
            have hr0 : (∑ j : Fin n, if j ≠ i then |(symTriGet eTri i.1 j.1 : ℝ)| else 0) =
                ∑ j : Fin n, if j.1 ≠ i.1 then |(symTriGet eTri i.1 j.1 : ℝ)| else 0 :=
              Finset.sum_congr rfl (fun j _ => by simp [Fin.ext_iff])
            have hr : (∑ j : Fin n, if j.1 ≠ i.1 then |(symTriGet eTri i.1 j.1 : ℝ)| else 0) =
                ∑ j ∈ Finset.range n, if j ≠ i.1 then |(symTriGet eTri i.1 j : ℝ)| else 0 :=
              Fin.sum_univ_eq_sum_range (fun j => if j ≠ i.1 then |(symTriGet eTri i.1 j : ℝ)| else 0) n
            rw [hr0, hr]
            let f : ℕ → ℝ := fun j => if j ≠ i.1 then |(symTriGet eTri i.1 j : ℝ)| else 0
            have hn_split : n = i.1 + (1 + (n - (i.1 + 1))) := by omega
            have hs1 : ∑ j ∈ Finset.range n, f j = ∑ j ∈ Finset.range (i.1 + (1 + (n - (i.1 + 1)))), f j :=
              congrArg (fun m => ∑ j ∈ Finset.range m, f j) hn_split
            change ∑ j ∈ Finset.range n, f j = _
            rw [hs1, Finset.sum_range_add, Finset.sum_range_add, Finset.sum_range_one]
            have h_mid : f (i.1 + 0) = 0 := by simp [f]
            rw [h_mid, zero_add]
            congr 1
            · refine Finset.sum_congr rfl (fun j hj => ?_)
              have hji : j < i.1 := Finset.mem_range.mp hj
              simp [f, hji.ne, symTriGet, hji.le]
            · refine Finset.sum_congr rfl (fun k _ => ?_)
              have hik : i.1 < i.1 + 1 + k := by omega
              have h_ne : i.1 + 1 + k ≠ i.1 := hik.ne'
              have h_nle : ¬ (i.1 + 1 + k ≤ i.1) := by omega
              simp [f, h_ne, symTriGet, h_nle, Nat.add_assoc]
          rw [← Finset.sum_filter, Finset.filter_ne'] at h_bij
          simpa using h_bij
        rw [h_erase_split]
        have h_diag_eq : symTriGet eTri i.1 i.1 = (eTri.getD i.1 []).getD i.1 0 := by simp [symTriGet]
        rw [h_diag_eq]
        have hi_cast : ((∑ j ∈ Finset.range i.1, intAbs ((eTri.getD i.1 []).getD j 0)) +
            (∑ k ∈ Finset.range (eTri.length - (i.1 + 1)),
              intAbs ((eTri.getD (i.1 + 1 + k) []).getD i.1 0)) : Int) ≤
            ((eTri.getD i.1 []).getD i.1 0) := hi_spec
        have hi_castR :
            (∑ j ∈ Finset.range i.1, |((eTri.getD i.1 []).getD j 0 : ℝ)|) +
            (∑ k ∈ Finset.range (n - (i.1 + 1)), |((eTri.getD (i.1 + 1 + k) []).getD i.1 0 : ℝ)|) ≤
            ((eTri.getD i.1 []).getD i.1 0 : ℝ) := by
          have h_r :
              ((∑ j ∈ Finset.range i.1, intAbs ((eTri.getD i.1 []).getD j 0) +
                ∑ k ∈ Finset.range (eTri.length - (i.1 + 1)),
                  intAbs ((eTri.getD (i.1 + 1 + k) []).getD i.1 0) : Int) : ℝ) ≤
                ((eTri.getD i.1 []).getD i.1 0 : ℝ) := by exact_mod_cast hi_cast
          push_cast [he_len] at h_r
          simpa [intAbs_cast] using h_r
        exact hi_castR
  have he_formula : ∀ i j : Fin n,
      (symTriGet eTri i.1 j.1 : ℝ) =
        (scale : ℝ) * (symTriGet mTri i.1 j.1 : ℝ) -
          ∑ k : Fin n, (lTriGet lTri i.1 k.1 : ℝ) * (lTriGet lTri j.1 k.1 : ℝ) * (dVec.getD k.1 0 : ℝ) := by
    have he_tri_ij : ∀ p q : ℕ, q ≤ p → p < n →
        (eTri.getD p []).getD q 0 =
          scale * (mTri.getD p []).getD q 0 -
            ∑ k ∈ Finset.range n, lTriGet lTri p k * lTriGet lTri q k * dVec.getD k 0 := by
      intro p q hqp hp
      have hm_p_len : (mTri.getD p []).length = p + 1 := by
        have := checkTriLengths_length hm_tri (by omega : p < mTri.length); omega
      have hl_p_len : (lTri.getD p []).length = p + 1 := by
        have := checkTriLengths_length hl_tri (by omega : p < lTri.length); omega
      have hl_q_len : (lTri.getD q []).length = q + 1 := by
        have := checkTriLengths_length hl_tri (by omega : q < lTri.length); omega
      have h_e_row : eTri.getD p [] =
          List.zipWith (fun m_ij lRow_j => scale * m_ij -
            dotPrefix (zipWithIntMul (lTri.getD p []) dVec) lRow_j) (mTri.getD p []) lTri := by
        dsimp [eTri, computeETri]
        rw [zipWith_getD _ [] [] [] mTri (lTri.map (fun l => zipWithIntMul l dVec)) p
            (by omega) (by simp [hl_len', hp]),
          map_getD (fun l => zipWithIntMul l dVec) [] [] lTri p (by omega)]
      have h_e_elem : (eTri.getD p []).getD q 0 =
          scale * (mTri.getD p []).getD q 0 -
            dotPrefix (zipWithIntMul (lTri.getD p []) dVec) (lTri.getD q []) := by
        rw [h_e_row, zipWith_getD _ 0 [] 0 (mTri.getD p []) lTri q (by omega) (by omega)]
      rw [h_e_elem]
      have h_ld_len : (zipWithIntMul (lTri.getD p []) dVec).length = p + 1 := by
        rw [zipWithIntMul_length, hl_p_len, hd_len]; omega
      rw [dotPrefix_eq_sum _ _ (q + 1) (by omega) hl_q_len]
      have h_sum_split :
          (∑ k ∈ Finset.range n, lTriGet lTri p k * lTriGet lTri q k * dVec.getD k 0) =
          ∑ k ∈ Finset.range (q + 1), lTriGet lTri p k * lTriGet lTri q k * dVec.getD k 0 := by
        have hn_eq : n = (q + 1) + (n - (q + 1)) := by omega
        conv_lhs => rw [hn_eq, Finset.sum_range_add]
        have h_tail_zero :
            (∑ x ∈ Finset.range (n - (q + 1)),
              lTriGet lTri p (q + 1 + x) * lTriGet lTri q (q + 1 + x) * dVec.getD (q + 1 + x) 0) = 0 := by
          refine Finset.sum_eq_zero (fun x _ => ?_)
          have hnot : ¬ (q + 1 + x ≤ q) := by omega
          simp [lTriGet, hnot]
        rw [h_tail_zero, add_zero]
      rw [h_sum_split]
      congr 1
      refine Finset.sum_congr rfl (fun k hk => ?_)
      have hkq : k ≤ q := Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)
      have hkp : k ≤ p := hkq.trans hqp
      have hk_ld : k < min (lTri.getD p []).length dVec.length := by omega
      rw [zipWithIntMul_getD, if_pos hk_ld]
      simp [lTriGet, hkp, hkq]; ring
    intro i j
    by_cases hij : j.1 ≤ i.1
    · have hij_e : symTriGet eTri i.1 j.1 = (eTri.getD i.1 []).getD j.1 0 := by simp [symTriGet, hij]
      have hij_m : symTriGet mTri i.1 j.1 = (mTri.getD i.1 []).getD j.1 0 := by simp [symTriGet, hij]
      rw [hij_e, hij_m, he_tri_ij i.1 j.1 hij i.2,
        Fin.sum_univ_eq_sum_range (fun k => (lTriGet lTri i.1 k : ℝ) * (lTriGet lTri j.1 k : ℝ) * (dVec.getD k 0 : ℝ)) n]
      push_cast; rfl
    · have hji : i.1 ≤ j.1 := Nat.le_of_lt (Nat.lt_of_not_ge hij)
      rw [symTriGet_symm eTri i.1 j.1, symTriGet_symm mTri i.1 j.1]
      have hij_e : symTriGet eTri j.1 i.1 = (eTri.getD j.1 []).getD i.1 0 := by simp [symTriGet, hji]
      have hij_m : symTriGet mTri j.1 i.1 = (mTri.getD j.1 []).getD i.1 0 := by simp [symTriGet, hji]
      rw [hij_e, hij_m, he_tri_ij j.1 i.1 hji j.2,
        Fin.sum_univ_eq_sum_range (fun k => (lTriGet lTri i.1 k : ℝ) * (lTriGet lTri j.1 k : ℝ) * (dVec.getD k 0 : ℝ)) n]
      push_cast; congr 1; refine Finset.sum_congr rfl (fun k _ => by ring)
  intro v
  have h_decomp :
      (scale : ℝ) * ∑ i : Fin n, ∑ j : Fin n, (symTriGet mTri i.1 j.1 : ℝ) * v i * v j =
      (∑ k : Fin n, (dVec.getD k.1 0 : ℝ) * (∑ i : Fin n, (lTriGet lTri i.1 k.1 : ℝ) * v i) ^ 2) +
      (∑ i : Fin n, ∑ j : Fin n, (symTriGet eTri i.1 j.1 : ℝ) * v i * v j) := by
    have h_ldl :
        (∑ k : Fin n, (dVec.getD k.1 0 : ℝ) * (∑ i : Fin n, (lTriGet lTri i.1 k.1 : ℝ) * v i) ^ 2) =
        ∑ i : Fin n, ∑ j : Fin n,
          (∑ k : Fin n, (lTriGet lTri i.1 k.1 : ℝ) * (lTriGet lTri j.1 k.1 : ℝ) * (dVec.getD k.1 0 : ℝ)) *
            v i * v j := by
      simp only [sq, Finset.sum_mul, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun j _ => Finset.sum_congr rfl (fun k _ => by ring))
    rw [h_ldl, Finset.mul_sum]
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
    rw [he_formula i j]; ring
  have h_ldl_nn :
      0 ≤ ∑ k : Fin n, (dVec.getD k.1 0 : ℝ) * (∑ i : Fin n, (lTriGet lTri i.1 k.1 : ℝ) * v i) ^ 2 :=
    Finset.sum_nonneg (fun k _ => mul_nonneg (hd_nonneg k) (sq_nonneg _))
  have h_e_nn :
      0 ≤ ∑ i : Fin n, ∑ j : Fin n, (symTriGet eTri i.1 j.1 : ℝ) * v i * v j := by
    have h_split_diag :
        (∑ i : Fin n, ∑ j : Fin n, (symTriGet eTri i.1 j.1 : ℝ) * v i * v j) =
        (∑ i : Fin n, (symTriGet eTri i.1 i.1 : ℝ) * v i ^ 2) +
          (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, (symTriGet eTri i.1 j.1 : ℝ) * v i * v j) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]; ring_nf
    have h_off_bound :
        -(∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, (symTriGet eTri i.1 j.1 : ℝ) * v i * v j) ≤
          ∑ i : Fin n, (∑ j ∈ Finset.univ.erase i, |(symTriGet eTri i.1 j.1 : ℝ)|) * v i ^ 2 := by
      have h_pair :
          -(∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, (symTriGet eTri i.1 j.1 : ℝ) * v i * v j) ≤
            ∑ i : Fin n, ∑ j ∈ Finset.univ.erase i,
              |(symTriGet eTri i.1 j.1 : ℝ)| * ((v i ^ 2 + v j ^ 2) / 2) := by
        rw [← Finset.sum_neg_distrib]
        refine Finset.sum_le_sum (fun i _ => ?_)
        rw [← Finset.sum_neg_distrib]
        refine Finset.sum_le_sum (fun j _ => ?_)
        have h1 : -((symTriGet eTri i.1 j.1 : ℝ) * v i * v j) ≤
            |(symTriGet eTri i.1 j.1 : ℝ)| * |v i * v j| := by
          rw [mul_assoc, ← abs_mul]; exact neg_le_abs _
        have h2 : |v i * v j| ≤ (v i ^ 2 + v j ^ 2) / 2 := by
          rw [abs_mul]; nlinarith [sq_abs (v i), sq_abs (v j), sq_nonneg (|v i| - |v j|)]
        nlinarith [abs_nonneg (symTriGet eTri i.1 j.1 : ℝ)]
      have h_symm_half :
          (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i,
            |(symTriGet eTri i.1 j.1 : ℝ)| * ((v i ^ 2 + v j ^ 2) / 2)) =
          ∑ i : Fin n, (∑ j ∈ Finset.univ.erase i, |(symTriGet eTri i.1 j.1 : ℝ)|) * v i ^ 2 := by
        have h_s1 :
            (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i,
              |(symTriGet eTri i.1 j.1 : ℝ)| * ((v i ^ 2 + v j ^ 2) / 2)) =
            (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, |(symTriGet eTri i.1 j.1 : ℝ)| * v i ^ 2 / 2) +
            (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, |(symTriGet eTri i.1 j.1 : ℝ)| * v j ^ 2 / 2) := by
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl (fun i _ => ?_)
          rw [← Finset.sum_add_distrib]; refine Finset.sum_congr rfl (fun j _ => by ring)
        have h_swap :
            (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, |(symTriGet eTri i.1 j.1 : ℝ)| * v j ^ 2 / 2) =
            ∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, |(symTriGet eTri i.1 j.1 : ℝ)| * v i ^ 2 / 2 := by
          have h_if : ∀ f : Fin n → Fin n → ℝ,
              (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, f i j) =
              ∑ i : Fin n, ∑ j : Fin n, if j ≠ i then f i j else 0 := fun f => by
            refine Finset.sum_congr rfl (fun i _ => ?_); rw [← Finset.sum_filter, Finset.filter_ne']
          rw [h_if, h_if, Finset.sum_comm]
          refine Finset.sum_congr rfl (fun j _ => Finset.sum_congr rfl (fun i _ => ?_))
          by_cases hji : j ≠ i
          · simp [hji, hji.symm, symTriGet_symm eTri i.1 j.1]
          · simp [hji, show ¬ i ≠ j from fun h => hji h.symm]
        rw [h_s1, h_swap, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [← Finset.sum_add_distrib, Finset.sum_mul]
        refine Finset.sum_congr rfl (fun j _ => by ring)
      exact h_pair.trans_eq h_symm_half
    have h_diff_nn :
        0 ≤ ∑ i : Fin n,
          ((symTriGet eTri i.1 i.1 : ℝ) - ∑ j ∈ Finset.univ.erase i, |(symTriGet eTri i.1 j.1 : ℝ)|) * v i ^ 2 :=
      Finset.sum_nonneg (fun i _ => mul_nonneg (sub_nonneg.mpr (he_dom_spec i)) (sq_nonneg _))
    have h_alg :
        (∑ i : Fin n,
          ((symTriGet eTri i.1 i.1 : ℝ) - ∑ j ∈ Finset.univ.erase i, |(symTriGet eTri i.1 j.1 : ℝ)|) * v i ^ 2) =
        (∑ i : Fin n, (symTriGet eTri i.1 i.1 : ℝ) * v i ^ 2) -
          ∑ i : Fin n, (∑ j ∈ Finset.univ.erase i, |(symTriGet eTri i.1 j.1 : ℝ)|) * v i ^ 2 := by
      simp_rw [sub_mul, Finset.sum_sub_distrib]
    linarith [h_split_diag, h_off_bound, h_diff_nn, h_alg]
  nlinarith [h_decomp, h_ldl_nn, h_e_nn, hscaleR]

/-- Symmetric off-diagonal lookup from strict lower triangle `aOffTri` (`row p` has length `p`). -/
def aOffSym (aOffTri : List (List Int)) (p q : ℕ) : Int :=
  if q < p then (aOffTri.getD p []).getD q 0
  else if p < q then (aOffTri.getD q []).getD p 0
  else 0

lemma aOffSym_symm (tri : List (List Int)) (p q : ℕ) :
    aOffSym tri p q = aOffSym tri q p := by
  by_cases h1 : q < p <;> by_cases h2 : p < q
  · omega
  · simp [aOffSym, h1, h2]
  · simp [aOffSym, h1, h2]
  · have hpq : p = q := by omega
    subst hpq; rfl

/-- Integer-scaled Arrow-Schur certificate supporting both exact uncompressed (`r = K`) and
single-tail block-compressed (`r < K`) multi-channel Suzuki seesaw certificates. -/
structure ArrowSchurIntCert where
  K : ℕ
  r : ℕ
  qA : Int
  muNum : Int
  muDen : Int
  dNum : Int
  dDen : Int
  gapNum : Int
  gapDen : Int
  aDiagLo : List Int
  aDiagHi : List Int
  aOffTri : List (List Int)
  bHi : List Int
  bTail : Int
  aCrossTail : List Int
  tailFrob : Int
  aTailBlkPos : Int
  aTailBlkNeg : Int
  wPos : List Int
  denPosNum : Int
  denPosDen : Int
  scalePos : Int
  mPosTri : List (List Int)
  lPosTri : List (List Int)
  dPosVec : List Int
  wNeg : List Int
  denNegNum : Int
  denNegDen : Int
  scaleNeg : Int
  mNegTri : List (List Int)
  lNegTri : List (List Int)
  dNegVec : List Int
  deriving Repr

/-- Effective dimension `n = if r < K then r + 1 else K`. -/
def ArrowSchurIntCert.effDim (C : ArrowSchurIntCert) : ℕ :=
  if C.r < C.K then C.r + 1 else C.K

/-- Effective channel boundary vector entry `bEff` in integer units `qA`. -/
def ArrowSchurIntCert.bEff (C : ArrowSchurIntCert) (i : ℕ) : Int :=
  if i < C.r then C.bHi.getD i 0 else C.bTail

/-- Effective diagonal upper bound `aDiagHi_eff` in integer units `qA`. -/
def ArrowSchurIntCert.aEffHi (C : ArrowSchurIntCert) (i : ℕ) : Int :=
  if i < C.r then C.aDiagHi.getD i 0 else C.aTailBlkPos

/-- Effective diagonal lower bound `aDiagLo_eff` in integer units `qA`. -/
def ArrowSchurIntCert.aEffLo (C : ArrowSchurIntCert) (i : ℕ) : Int :=
  if i < C.r then C.aDiagLo.getD i 0 else C.aTailBlkNeg

/-- Effective off-diagonal upper bound `aOff_eff` in integer units `qA`. -/
def ArrowSchurIntCert.aEffOff (C : ArrowSchurIntCert) (i j : ℕ) : Int :=
  if i < C.r then
    if j < C.r then aOffSym C.aOffTri i j else C.aCrossTail.getD i 0
  else
    if j < C.r then C.aCrossTail.getD j 0 else 0

lemma ArrowSchurIntCert.aEffOff_symm (C : ArrowSchurIntCert) (i j : ℕ) :
    C.aEffOff i j = C.aEffOff j i := by
  by_cases hi : i < C.r <;> by_cases hj : j < C.r
  · simp [ArrowSchurIntCert.aEffOff, hi, hj, aOffSym_symm]
  · simp [ArrowSchurIntCert.aEffOff, hi, hj]
  · simp [ArrowSchurIntCert.aEffOff, hi, hj]
  · simp [ArrowSchurIntCert.aEffOff, hi, hj]

/-- Exact numerator `S_num_±(i, j)` over positive denominator `D_S = muDen * qA^2 * gapNum`. -/
def ArrowSchurIntCert.sNum (C : ArrowSchurIntCert) (isPos : Bool) (i j : ℕ) : Int :=
  let diagMu := if i == j then C.muNum * C.qA * C.qA * C.gapNum else 0
  let aTerm :=
    if i == j then
      if isPos then -(C.aEffHi i * C.muDen * C.qA * C.gapNum)
      else C.aEffLo i * C.muDen * C.qA * C.gapNum
    else -(C.aEffOff i j * C.muDen * C.qA * C.gapNum)
  let bTerm := C.bEff i * C.bEff j * C.muDen * C.gapDen
  diagMu + aTerm - bTerm

/-- Columnwise dominance helper for `checkDomRows`. -/
def checkDomCols (C : ArrowSchurIntCert) (isPos : Bool) (wi : Int) (w : List Int)
    (denNum denDen D_S : Int) (i j : ℕ) : List Int → Bool
  | [] => true
  | mij :: rest =>
      let wj := w.getD j 0
      let lhs := mij * D_S * denDen
      let rhs := denNum * wi * wj * C.sNum isPos i j
      intLeBool lhs rhs && checkDomCols C isPos wi w denNum denDen D_S i (j + 1) rest

/-- Fast recursive lower-triangular entrywise dominance check:
`M[i,j] * D_S * denDen ≤ denNum * w[i] * w[j] * S_num_±(i, j)` for all `0 ≤ j ≤ i < n`. -/
def checkDomRows (C : ArrowSchurIntCert) (isPos : Bool) (w : List Int)
    (denNum denDen D_S : Int) (i : ℕ) : List (List Int) → Bool
  | [] => true
  | mRow :: mRest =>
      checkDomCols C isPos (w.getD i 0) w denNum denDen D_S i 0 mRow &&
      checkDomRows C isPos w denNum denDen D_S (i + 1) mRest

private lemma checkDomCols_spec (C : ArrowSchurIntCert) (isPos : Bool) (wi : Int) (w : List Int)
    (denNum denDen D_S : Int) (i : ℕ) :
    ∀ (j0 : ℕ) (cs : List Int),
      checkDomCols C isPos wi w denNum denDen D_S i j0 cs = true →
      ∀ t < cs.length,
        cs.getD t 0 * D_S * denDen ≤
          denNum * wi * w.getD (j0 + t) 0 * C.sNum isPos i (j0 + t) := by
  intro j0 cs
  induction cs generalizing j0 with
  | nil => intro _ t ht; simp at ht
  | cons mij rest ih_c =>
      intro hc t ht
      simp only [checkDomCols, Bool.and_eq_true] at hc
      cases t with
      | zero => simpa using (intLeBool_eq_true _ _).mp hc.1
      | succ t' =>
          have ht' : t' < rest.length := Nat.succ_lt_succ_iff.mp (by simpa using ht)
          have ih_res := ih_c (j0 + 1) hc.2 t' ht'
          rw [show j0 + (t' + 1) = j0 + 1 + t' by omega]
          exact ih_res

private lemma checkDomRows_spec (C : ArrowSchurIntCert) (isPos : Bool) (w : List Int)
    (denNum denDen D_S : Int) :
    ∀ (start : ℕ) (mRows : List (List Int)),
      checkDomRows C isPos w denNum denDen D_S start mRows = true →
      ∀ k < mRows.length, ∀ j < (mRows.getD k []).length,
        ((mRows.getD k []).getD j 0) * D_S * denDen ≤
          denNum * w.getD (start + k) 0 * w.getD j 0 * C.sNum isPos (start + k) j := by
  intro start mRows
  induction mRows generalizing start with
  | nil => intro _ k hk; simp at hk
  | cons mRow mRest ih =>
      intro h k hk j hj
      simp only [checkDomRows, Bool.and_eq_true] at h
      cases k with
      | zero =>
          have hj' : j < mRow.length := by simpa using hj
          simpa using checkDomCols_spec C isPos (w.getD start 0) w denNum denDen D_S start 0 mRow h.1 j hj'
      | succ k' =>
          have hk' : k' < mRest.length := Nat.succ_lt_succ_iff.mp (by simpa using hk)
          have ih_res := ih (start + 1) h.2 k' hk' j hj
          rw [show start + (k' + 1) = start + 1 + k' by omega]
          exact ih_res

/-- Check tail compression inequalities cleanly when `r < K`. -/
def checkTailBounds (C : ArrowSchurIntCert) : Bool :=
  if C.r < C.K then
    let tailIdx := (List.range (C.K - C.r)).map (· + C.r)
    let bSqSum := tailIdx.foldl (fun acc p => acc + (C.bHi.getD p 0) * (C.bHi.getD p 0)) 0
    let frobSq := tailIdx.foldl (fun acc p =>
      acc + tailIdx.foldl (fun acc2 q =>
        if q < p then
          let apq := aOffSym C.aOffTri p q
          acc2 + 2 * apq * apq
        else acc2) 0) 0
    intLeBool 0 C.bTail &&
    intLeBool 0 C.tailFrob &&
    (C.aCrossTail.length == C.r) &&
    C.aCrossTail.all (intLeBool 0 ·) &&
    intLeBool bSqSum (C.bTail * C.bTail) &&
    ((List.range C.r).all fun i =>
      let ci := C.aCrossTail.getD i 0
      let crossSq := tailIdx.foldl (fun acc p =>
        let ap := aOffSym C.aOffTri p i
        acc + ap * ap) 0
      intLeBool crossSq (ci * ci)) &&
    intLeBool frobSq (C.tailFrob * C.tailFrob) &&
    tailIdx.all (fun p =>
      intLeBool (C.aDiagHi.getD p 0 + C.tailFrob) C.aTailBlkPos &&
      intLeBool C.aTailBlkNeg (C.aDiagLo.getD p 0 - C.tailFrob))
  else true

/-- Complete pure-integer decidable Arrow-Schur certificate validator. -/
def checkArrowSchurIntCert (C : ArrowSchurIntCert) : Bool :=
  let n := C.effDim
  let D_S := C.muDen * C.qA * C.qA * C.gapNum
  decide (0 < C.K ∧ C.r ≤ C.K) &&
  intLtBool 0 C.qA &&
  intLtBool 0 C.muDen &&
  intLtBool C.muNum C.muDen &&
  intLtBool 0 C.dDen &&
  intLtBool 0 C.gapNum &&
  intLtBool 0 C.gapDen &&
  intLeBool (C.dNum * C.gapDen * C.muDen + C.gapNum * C.dDen * C.muDen)
    (C.muNum * C.dDen * C.gapDen) &&
  (C.aDiagLo.length == C.K) &&
  (C.aDiagHi.length == C.K) &&
  (C.bHi.length == C.K) &&
  C.bHi.all (intLeBool 0 ·) &&
  (C.aOffTri.length == C.K) &&
  checkTriLengths 0 C.aOffTri &&
  C.aOffTri.all (fun row => row.all (intLeBool 0 ·)) &&
  checkTailBounds C &&
  (C.wPos.length == n) &&
  C.wPos.all (intLtBool 0 ·) &&
  intLtBool 0 C.denPosNum &&
  intLtBool 0 C.denPosDen &&
  (C.mPosTri.length == n) &&
  checkIntLDLPosDef C.scalePos C.mPosTri C.lPosTri C.dPosVec &&
  (C.wNeg.length == n) &&
  C.wNeg.all (intLtBool 0 ·) &&
  intLtBool 0 C.denNegNum &&
  intLtBool 0 C.denNegDen &&
  (C.mNegTri.length == n) &&
  checkIntLDLPosDef C.scaleNeg C.mNegTri C.lNegTri C.dNegVec &&
  checkDomRows C true C.wPos C.denPosNum C.denPosDen D_S 0 C.mPosTri &&
  checkDomRows C false C.wNeg C.denNegNum C.denNegDen D_S 0 C.mNegTri

private lemma foldl_add_list_eq_sum (xs : List ℕ) (f : ℕ → Int) (init : Int) :
    xs.foldl (fun acc p => acc + f p) init = init + (xs.map f).sum := by
  induction xs generalizing init with
  | nil => simp
  | cons x xs ih =>
      simp only [List.foldl_cons, List.map_cons, List.sum_cons, ih]
      ring

private lemma map_range_add_sum (m off : ℕ) (f : ℕ → Int) :
    (((List.range m).map (· + off)).map f).sum =
      ∑ k ∈ Finset.range m, f (k + off) := by
  induction m with
  | zero => simp
  | succ m' ih =>
      rw [List.range_succ, List.map_append, List.map_append, List.sum_append, ih,
        Finset.sum_range_succ]
      simp

private lemma bEff_nonneg_fin (C : ArrowSchurIntCert) (hchk : checkArrowSchurIntCert C = true)
    (i : Fin C.effDim) : (0 : ℝ) ≤ (C.bEff i.1 : ℝ) := by
  unfold checkArrowSchurIntCert at hchk
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at hchk
  have hK_r : 0 < C.K ∧ C.r ≤ C.K :=
    of_decide_eq_true hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have hbLen : C.bHi.length = C.K :=
    hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hb_nn : ∀ a ∈ C.bHi, intLeBool 0 a = true :=
    hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have htail : checkTailBounds C = true :=
    hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  by_cases hir : i.1 < C.r
  · simp only [ArrowSchurIntCert.bEff, if_pos hir]
    have hiK : i.1 < C.bHi.length := by omega
    have hmem : C.bHi.getD i.1 0 ∈ C.bHi := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hiK]; simp
    exact_mod_cast (intLeBool_eq_true 0 _).mp (hb_nn _ hmem)
  · have hrK : C.r < C.K := by
      by_contra hnot
      have h_eqDim : C.effDim = C.K := by simp [ArrowSchurIntCert.effDim, hnot]
      have h_eq : C.r = C.K := by omega
      have := i.2
      omega
    simp only [ArrowSchurIntCert.bEff, if_neg hir]
    unfold checkTailBounds at htail
    rw [if_pos hrK] at htail
    simp only [Bool.and_eq_true] at htail
    exact_mod_cast (intLeBool_eq_true 0 C.bTail).mp htail.1.1.1.1.1.1.1

private lemma cross_tail_sq_sum_le (C : ArrowSchurIntCert)
    (hrK : C.r < C.K) (htail : checkTailBounds C = true) (i : ℕ) (hi : i < C.r) :
    (∑ k ∈ Finset.range (C.K - C.r),
      ((aOffSym C.aOffTri (k + C.r) i : ℝ)) ^ 2) ≤ (C.aCrossTail.getD i 0 : ℝ) ^ 2 := by
  unfold checkTailBounds at htail
  rw [if_pos hrK] at htail
  simp only [Bool.and_eq_true, List.all_eq_true] at htail
  have h_all := htail.1.1.2
  have hi_mem : i ∈ List.range C.r := List.mem_range.mpr hi
  have hi_chk := (intLeBool_eq_true _ _).mp (h_all i hi_mem)
  rw [foldl_add_list_eq_sum, zero_add, map_range_add_sum] at hi_chk
  have h_r : ((∑ k ∈ Finset.range (C.K - C.r), aOffSym C.aOffTri (k + C.r) i * aOffSym C.aOffTri (k + C.r) i : Int) : ℝ) ≤
      ((C.aCrossTail.getD i 0 * C.aCrossTail.getD i 0 : Int) : ℝ) := by exact_mod_cast hi_chk
  push_cast at h_r
  simpa [sq] using h_r

private lemma b_tail_sq_sum_le (C : ArrowSchurIntCert)
    (hrK : C.r < C.K) (htail : checkTailBounds C = true) :
    (∑ k ∈ Finset.range (C.K - C.r), ((C.bHi.getD (k + C.r) 0 : ℝ)) ^ 2) ≤ (C.bTail : ℝ) ^ 2 := by
  unfold checkTailBounds at htail
  rw [if_pos hrK] at htail
  simp only [Bool.and_eq_true] at htail
  have hb_chk := (intLeBool_eq_true _ _).mp htail.1.1.1.2
  rw [foldl_add_list_eq_sum, zero_add, map_range_add_sum] at hb_chk
  have h_r : ((∑ k ∈ Finset.range (C.K - C.r), C.bHi.getD (k + C.r) 0 * C.bHi.getD (k + C.r) 0 : Int) : ℝ) ≤
      ((C.bTail * C.bTail : Int) : ℝ) := by exact_mod_cast hb_chk
  push_cast at h_r
  simpa [sq] using h_r

private lemma tail_frob_sq_sum_le (C : ArrowSchurIntCert)
    (hrK : C.r < C.K) (htail : checkTailBounds C = true) :
    (∑ p ∈ Finset.range (C.K - C.r), ∑ q ∈ Finset.range (C.K - C.r),
      if p ≠ q then ((aOffSym C.aOffTri (p + C.r) (q + C.r) : ℝ)) ^ 2 else 0) ≤ (C.tailFrob : ℝ) ^ 2 := by
  unfold checkTailBounds at htail
  rw [if_pos hrK] at htail
  simp only [Bool.and_eq_true] at htail
  have hf_chk := (intLeBool_eq_true _ _).mp htail.1.2
  set tailIdx := (List.range (C.K - C.r)).map (· + C.r)
  have h_fold :
      tailIdx.foldl (fun acc p =>
        acc + tailIdx.foldl (fun acc2 q =>
          if q < p then
            let apq := aOffSym C.aOffTri p q
            acc2 + 2 * apq * apq
          else acc2) 0) 0 =
      ∑ p ∈ Finset.range (C.K - C.r), ∑ q ∈ Finset.range (C.K - C.r),
        if q < p then 2 * aOffSym C.aOffTri (p + C.r) (q + C.r) * aOffSym C.aOffTri (p + C.r) (q + C.r) else 0 := by
    rw [foldl_add_list_eq_sum, zero_add, map_range_add_sum]
    refine Finset.sum_congr rfl (fun p _ => ?_)
    have h_inner : ∀ (xs : List ℕ) (init : Int),
        xs.foldl (fun acc2 q => if q < p + C.r then acc2 + 2 * aOffSym C.aOffTri (p + C.r) q * aOffSym C.aOffTri (p + C.r) q else acc2) init =
        init + (xs.map (fun q => if q < p + C.r then 2 * aOffSym C.aOffTri (p + C.r) q * aOffSym C.aOffTri (p + C.r) q else 0)).sum := by
      intro xs
      induction xs with
      | nil => intro init; simp
      | cons x xs ih =>
          intro init
          simp only [List.foldl_cons, List.map_cons, List.sum_cons]
          split_ifs with hlt <;> rw [ih] <;> ring
    rw [h_inner, zero_add, map_range_add_sum]
    refine Finset.sum_congr rfl (fun q _ => by
      by_cases hqp : q < p
      · have : q + C.r < p + C.r := by omega
        simp [hqp, this]
      · have : ¬ q + C.r < p + C.r := by omega
        simp [hqp, this])
  rw [h_fold] at hf_chk
  have hf_r :
      ((∑ p ∈ Finset.range (C.K - C.r), ∑ q ∈ Finset.range (C.K - C.r),
        if q < p then 2 * aOffSym C.aOffTri (p + C.r) (q + C.r) * aOffSym C.aOffTri (p + C.r) (q + C.r) else 0 : Int) : ℝ) ≤
      ((C.tailFrob * C.tailFrob : Int) : ℝ) := by exact_mod_cast hf_chk
  push_cast at hf_r
  have h_eq_double :
      (∑ p ∈ Finset.range (C.K - C.r), ∑ q ∈ Finset.range (C.K - C.r),
        if p ≠ q then ((aOffSym C.aOffTri (p + C.r) (q + C.r) : ℝ)) ^ 2 else 0) =
      ∑ p ∈ Finset.range (C.K - C.r), ∑ q ∈ Finset.range (C.K - C.r),
        if q < p then 2 * (aOffSym C.aOffTri (p + C.r) (q + C.r) : ℝ) * (aOffSym C.aOffTri (p + C.r) (q + C.r) : ℝ) else 0 := by
    have h_split_ne :
        (∑ p ∈ Finset.range (C.K - C.r), ∑ q ∈ Finset.range (C.K - C.r),
          if p ≠ q then ((aOffSym C.aOffTri (p + C.r) (q + C.r) : ℝ)) ^ 2 else 0) =
        (∑ p ∈ Finset.range (C.K - C.r), ∑ q ∈ Finset.range (C.K - C.r),
          if q < p then ((aOffSym C.aOffTri (p + C.r) (q + C.r) : ℝ)) ^ 2 else 0) +
        (∑ p ∈ Finset.range (C.K - C.r), ∑ q ∈ Finset.range (C.K - C.r),
          if p < q then ((aOffSym C.aOffTri (p + C.r) (q + C.r) : ℝ)) ^ 2 else 0) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun p _ => ?_)
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun q _ => ?_)
      by_cases h1 : q < p <;> by_cases h2 : p < q
      · omega
      · simp [h1, h2, h1.ne']
      · simp [h1, h2, h2.ne]
      · have : p = q := by omega
        subst this; simp
    have h_swap_lt :
        (∑ p ∈ Finset.range (C.K - C.r), ∑ q ∈ Finset.range (C.K - C.r),
          if p < q then ((aOffSym C.aOffTri (p + C.r) (q + C.r) : ℝ)) ^ 2 else 0) =
        ∑ p ∈ Finset.range (C.K - C.r), ∑ q ∈ Finset.range (C.K - C.r),
          if q < p then ((aOffSym C.aOffTri (p + C.r) (q + C.r) : ℝ)) ^ 2 else 0 := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun q _ => Finset.sum_congr rfl (fun p _ => ?_))
      rw [aOffSym_symm C.aOffTri (p + C.r) (q + C.r)]
    rw [h_split_ne, h_swap_lt, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun p _ => ?_)
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun q _ => ?_)
    split_ifs <;> ring
  rw [h_eq_double]
  exact hf_r.trans (by ring_nf; exact le_rfl)

private lemma tail_diag_bounds (C : ArrowSchurIntCert)
    (hrK : C.r < C.K) (htail : checkTailBounds C = true) (k : ℕ) (hk : k < C.K - C.r) :
    C.aDiagHi.getD (k + C.r) 0 + C.tailFrob ≤ C.aTailBlkPos ∧
      C.aTailBlkNeg ≤ C.aDiagLo.getD (k + C.r) 0 - C.tailFrob := by
  unfold checkTailBounds at htail
  rw [if_pos hrK] at htail
  simp only [Bool.and_eq_true, List.all_eq_true] at htail
  have hall := htail.2
  have hmem : k + C.r ∈ (List.range (C.K - C.r)).map (· + C.r) :=
    List.mem_map.mpr ⟨k, List.mem_range.mpr hk, rfl⟩
  have hpair := hall (k + C.r) hmem
  exact ⟨(intLeBool_eq_true _ _).mp hpair.1, (intLeBool_eq_true _ _).mp hpair.2⟩

private lemma conj_mul_self_re (w z : ℂ) : (starRingEnd ℂ w * w * z).re = ‖w‖ ^ 2 * z.re := by
  rw [Complex.conj_mul']
  have hr : ((‖w‖ ^ 2 : ℂ) * z) = (((‖w‖ ^ 2 : ℝ) : ℂ) * z) := by norm_cast
  rw [hr, Complex.re_ofReal_mul]

private lemma sum_fin_split' {K r : ℕ} (hrK : r ≤ K) (f : ℕ → ℝ) :
    (∑ p : Fin K, f p.1) =
      (∑ i ∈ Finset.range r, f i) + (∑ k ∈ Finset.range (K - r), f (k + r)) := by
  rw [Fin.sum_univ_eq_sum_range]
  conv_lhs => rw [show K = r + (K - r) by omega, Finset.sum_range_add]
  congr 1
  refine Finset.sum_congr rfl (fun k _ => ?_)
  rw [Nat.add_comm]

private lemma arrow_quad_compressed_step (C : ArrowSchurIntCert)
    (hK_r : 0 < C.K ∧ C.r ≤ C.K) (hrK : C.r < C.K) (htail : checkTailBounds C = true)
    (hqA_pos : (0 : ℝ) < (C.qA : ℝ)) (D_S : Int) (μ gap d_rem : ℝ)
    (hgap_pos : 0 < gap) (hgap_le : gap ≤ μ - d_rem)
    (x : Fin C.K → ℝ) (hx_nn : ∀ p : Fin C.K, 0 ≤ x p)
    (hb_nonneg : ∀ p : Fin C.K, 0 ≤ (C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ))
    (hb_nn : ∀ i : Fin C.effDim, (0 : ℝ) ≤ (C.bEff i.1 : ℝ))
    (h_s_form : ∀ (isPos : Bool) (y : Fin C.effDim → ℝ),
      (∑ i : Fin C.effDim, ∑ j : Fin C.effDim, ((C.sNum isPos i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j) =
      μ * (∑ i : Fin C.effDim, y i ^ 2) -
        (if isPos then
          (∑ i : Fin C.effDim, ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2)
         else
          -(∑ i : Fin C.effDim, ((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2)) -
        (∑ i : Fin C.effDim, ∑ j ∈ Finset.univ.erase i, ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j) -
        (∑ i : Fin C.effDim, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap)
    (h_s_pos_nn : ∀ y : Fin C.effDim → ℝ, (∀ i, 0 ≤ y i) →
      0 ≤ ∑ i : Fin C.effDim, ∑ j : Fin C.effDim, ((C.sNum true i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j)
    (h_s_neg_nn : ∀ y : Fin C.effDim → ℝ, (∀ i, 0 ≤ y i) →
      0 ≤ ∑ i : Fin C.effDim, ∑ j : Fin C.effDim, ((C.sNum false i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j)
    (qPos qNeg : ℝ)
    (hq_pos : qPos ≤
      (∑ p : Fin C.K, ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) +
      ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
        ((aOffSym C.aOffTri p.1 q.1 : ℝ) / (C.qA : ℝ)) * x p * x q)
    (hq_neg : qNeg ≤
      -(∑ p : Fin C.K, ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) +
      ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
        ((aOffSym C.aOffTri p.1 q.1 : ℝ) / (C.qA : ℝ)) * x p * x q) :
    (qPos + (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 / (μ - d_rem) ≤
      μ * ∑ p : Fin C.K, x p ^ 2) ∧
    (qNeg + (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 / (μ - d_rem) ≤
      μ * ∑ p : Fin C.K, x p ^ 2) := by
  set n := C.effDim
  have hn_eq : n = C.r + 1 := by simp [n, ArrowSchurIntCert.effDim, hrK]
  let m_tail : ℕ := C.K - C.r
  let xNat : ℕ → ℝ := fun p => if hp : p < C.K then x ⟨p, hp⟩ else 0
  let bNat : ℕ → ℝ := fun p => (C.bHi.getD p 0 : ℝ) / (C.qA : ℝ)
  let aOffNat : ℕ → ℕ → ℝ := fun p q => (aOffSym C.aOffTri p q : ℝ) / (C.qA : ℝ)
  let aHiNat : ℕ → ℝ := fun p => (C.aDiagHi.getD p 0 : ℝ) / (C.qA : ℝ)
  let aLoNat : ℕ → ℝ := fun p => (C.aDiagLo.getD p 0 : ℝ) / (C.qA : ℝ)
  have hxNat_nn : ∀ p : ℕ, 0 ≤ xNat p := fun p => by
    dsimp [xNat]; split_ifs; exact hx_nn _; exact le_rfl
  let yTail : ℝ := Real.sqrt (∑ k ∈ Finset.range m_tail, xNat (k + C.r) ^ 2)
  let yNat : ℕ → ℝ := fun i => if i < C.r then xNat i else yTail
  let y : Fin n → ℝ := fun i => yNat i.1
  have hy_nn : ∀ i : Fin n, 0 ≤ y i := fun i => by
    dsimp [y, yNat]; split_ifs
    · exact hxNat_nn _
    · exact Real.sqrt_nonneg _
  have hy_r_eq : ∀ (f : ℕ → ℝ),
      (∑ i : Fin n, f i.1) = (∑ i ∈ Finset.range C.r, f i) + f C.r := by
    intro f
    rw [Fin.sum_univ_eq_sum_range, show n = C.r + 1 from hn_eq, Finset.sum_range_succ]
  have h_norm_eq : ∑ i : Fin n, y i ^ 2 = ∑ p : Fin C.K, x p ^ 2 := by
    have h_lhs : (∑ i : Fin n, y i ^ 2) =
        (∑ i ∈ Finset.range C.r, yNat i ^ 2) + yNat C.r ^ 2 :=
      hy_r_eq (fun i => yNat i ^ 2)
    have h_rhs : (∑ p : Fin C.K, x p ^ 2) =
        (∑ i ∈ Finset.range C.r, xNat i ^ 2) +
          ∑ k ∈ Finset.range m_tail, xNat (k + C.r) ^ 2 := by
      have h_eq : (∑ p : Fin C.K, x p ^ 2) = ∑ p : Fin C.K, xNat p.1 ^ 2 := by
        refine Finset.sum_congr rfl (fun p _ => ?_); simp [xNat]
      rw [h_eq, sum_fin_split' hK_r.2 (fun p => xNat p ^ 2)]
    have h_head : (∑ i ∈ Finset.range C.r, yNat i ^ 2) = ∑ i ∈ Finset.range C.r, xNat i ^ 2 := by
      refine Finset.sum_congr rfl (fun i hi => ?_)
      simp [yNat, Finset.mem_range.mp hi]
    have h_tail : yNat C.r ^ 2 = ∑ k ∈ Finset.range m_tail, xNat (k + C.r) ^ 2 := by
      have : yNat C.r = yTail := by simp [yNat]
      rw [this, Real.sq_sqrt (Finset.sum_nonneg (fun _ _ => sq_nonneg _))]
    linarith [h_lhs, h_rhs, h_head, h_tail]
  have h_b_le : ∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ≤
      ∑ i : Fin n, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * y i := by
    have h_lhs : (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) =
        (∑ i ∈ Finset.range C.r, bNat i * xNat i) +
          ∑ k ∈ Finset.range m_tail, bNat (k + C.r) * xNat (k + C.r) := by
      have h_eq : (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) =
          ∑ p : Fin C.K, bNat p.1 * xNat p.1 := by
        refine Finset.sum_congr rfl (fun p _ => ?_); simp [bNat, xNat]
      rw [h_eq, sum_fin_split' hK_r.2 (fun p => bNat p * xNat p)]
    have h_rhs := hy_r_eq (fun i => ((C.bEff i : ℝ) / (C.qA : ℝ)) * yNat i)
    have h_head : (∑ i ∈ Finset.range C.r, bNat i * xNat i) =
        ∑ i ∈ Finset.range C.r, ((C.bEff i : ℝ) / (C.qA : ℝ)) * yNat i := by
      refine Finset.sum_congr rfl (fun i hi => ?_)
      simp [bNat, ArrowSchurIntCert.bEff, yNat, Finset.mem_range.mp hi]
    have h_tail_cs :
        (∑ k ∈ Finset.range m_tail, bNat (k + C.r) * xNat (k + C.r)) ≤
          ((C.bEff C.r : ℝ) / (C.qA : ℝ)) * yNat C.r := by
      have hbsq := b_tail_sq_sum_le C hrK htail
      have hbT_nn : 0 ≤ (C.bTail : ℝ) := by
        have := hb_nn ⟨C.r, by omega⟩
        simpa [ArrowSchurIntCert.bEff] using this
      have h_cs := Real.le_sqrt_of_sq_le
        (Finset.sum_mul_sq_le_sq_mul_sq (Finset.range m_tail)
          (fun k => (C.bHi.getD (k + C.r) 0 : ℝ)) (fun k => xNat (k + C.r)))
      rw [Real.sqrt_mul (Finset.sum_nonneg (fun k _ => sq_nonneg _))] at h_cs
      have h_sqrt_b : Real.sqrt (∑ k ∈ Finset.range m_tail, (C.bHi.getD (k + C.r) 0 : ℝ) ^ 2) ≤ (C.bTail : ℝ) :=
        Real.sqrt_le_iff.mpr ⟨hbT_nn, hbsq⟩
      have h_lhs_eq :
          (∑ k ∈ Finset.range m_tail, bNat (k + C.r) * xNat (k + C.r)) =
          (∑ k ∈ Finset.range m_tail, (C.bHi.getD (k + C.r) 0 : ℝ) * xNat (k + C.r)) / (C.qA : ℝ) := by
        rw [Finset.sum_div]; refine Finset.sum_congr rfl (fun k _ => by dsimp [bNat]; ring)
      have hyr_eq : yNat C.r = yTail := by simp [yNat]
      have hb_eff : C.bEff C.r = C.bTail := by simp [ArrowSchurIntCert.bEff]
      rw [h_lhs_eq, hyr_eq, hb_eff, div_le_iff₀ hqA_pos]
      calc ∑ k ∈ Finset.range m_tail, (C.bHi.getD (k + C.r) 0 : ℝ) * xNat (k + C.r)
          ≤ Real.sqrt (∑ k ∈ Finset.range m_tail, (C.bHi.getD (k + C.r) 0 : ℝ) ^ 2) * yTail := h_cs
        _ ≤ (C.bTail : ℝ) * yTail := mul_le_mul_of_nonneg_right h_sqrt_b (Real.sqrt_nonneg _)
        _ = (C.bTail : ℝ) / (C.qA : ℝ) * yTail * (C.qA : ℝ) := by field_simp [hqA_pos.ne']
    change _ ≤ (∑ i : Fin n, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * yNat i.1)
    linarith [h_lhs, h_rhs, h_head, h_tail_cs]
  have h_cross_le : ∀ i ∈ Finset.range C.r,
      (∑ k ∈ Finset.range m_tail, aOffNat i (k + C.r) * xNat i * xNat (k + C.r)) ≤
        ((C.aCrossTail.getD i 0 : ℝ) / (C.qA : ℝ)) * xNat i * yTail := by
    intro i hi_mem
    have hi' : i < C.r := Finset.mem_range.mp hi_mem
    have hcr := cross_tail_sq_sum_le C hrK htail i hi'
    have h_cross_nn : 0 ≤ (C.aCrossTail.getD i 0 : ℝ) := by
      have htail0 := htail
      unfold checkTailBounds at htail0; rw [if_pos hrK] at htail0
      simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at htail0
      have hi_len : i < C.aCrossTail.length := by rw [htail0.1.1.1.1.1.2]; exact hi'
      have hmem : C.aCrossTail.getD i 0 ∈ C.aCrossTail := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi_len]; simp
      exact_mod_cast (intLeBool_eq_true 0 _).mp (htail0.1.1.1.1.2 _ hmem)
    have h_cs := Real.le_sqrt_of_sq_le
      (Finset.sum_mul_sq_le_sq_mul_sq (Finset.range m_tail)
        (fun k => (aOffSym C.aOffTri (k + C.r) i : ℝ)) (fun k => xNat (k + C.r)))
    rw [Real.sqrt_mul (Finset.sum_nonneg (fun k _ => sq_nonneg _))] at h_cs
    have h_sq_c : Real.sqrt (∑ k ∈ Finset.range m_tail, (aOffSym C.aOffTri (k + C.r) i : ℝ) ^ 2) ≤
        (C.aCrossTail.getD i 0 : ℝ) := Real.sqrt_le_iff.mpr ⟨h_cross_nn, hcr⟩
    have h_lhs :
        (∑ k ∈ Finset.range m_tail, aOffNat i (k + C.r) * xNat i * xNat (k + C.r)) =
        (xNat i / (C.qA : ℝ)) *
          ∑ k ∈ Finset.range m_tail, (aOffSym C.aOffTri (k + C.r) i : ℝ) * xNat (k + C.r) := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun k _ => ?_)
      dsimp [aOffNat]; rw [aOffSym_symm C.aOffTri i (k + C.r)]; ring
    rw [h_lhs]
    have hxa : 0 ≤ xNat i / (C.qA : ℝ) := div_nonneg (hxNat_nn i) hqA_pos.le
    calc (xNat i / (C.qA : ℝ)) *
          ∑ k ∈ Finset.range m_tail, (aOffSym C.aOffTri (k + C.r) i : ℝ) * xNat (k + C.r)
        ≤ (xNat i / (C.qA : ℝ)) * ((C.aCrossTail.getD i 0 : ℝ) * yTail) :=
          mul_le_mul_of_nonneg_left (h_cs.trans (mul_le_mul_of_nonneg_right h_sq_c (Real.sqrt_nonneg _))) hxa
      _ = ((C.aCrossTail.getD i 0 : ℝ) / (C.qA : ℝ)) * xNat i * yTail := by ring
  have h_frob_le :
      (∑ p ∈ Finset.range m_tail, ∑ q ∈ Finset.range m_tail,
        if p ≠ q then aOffNat (p + C.r) (q + C.r) * xNat (p + C.r) * xNat (q + C.r) else 0) ≤
        ((C.tailFrob : ℝ) / (C.qA : ℝ)) * yTail ^ 2 := by
    have htf := tail_frob_sq_sum_le C hrK htail
    have htf_nn : 0 ≤ (C.tailFrob : ℝ) := by
      have htail0 := htail
      unfold checkTailBounds at htail0; rw [if_pos hrK] at htail0
      simp only [Bool.and_eq_true] at htail0
      exact_mod_cast (intLeBool_eq_true 0 C.tailFrob).mp htail0.1.1.1.1.1.1.2
    let S2 := (Finset.range m_tail) ×ˢ (Finset.range m_tail)
    have h_sum_prod :
        (∑ p ∈ Finset.range m_tail, ∑ q ∈ Finset.range m_tail,
          (if p ≠ q then (aOffSym C.aOffTri (p + C.r) (q + C.r) : ℝ) else 0) *
            (xNat (p + C.r) * xNat (q + C.r))) =
        ∑ pq ∈ S2, (if pq.1 ≠ pq.2 then (aOffSym C.aOffTri (pq.1 + C.r) (pq.2 + C.r) : ℝ) else 0) *
          (xNat (pq.1 + C.r) * xNat (pq.2 + C.r)) :=
      (Finset.sum_product' _ _ _).symm
    have h_cs2 := Real.le_sqrt_of_sq_le
      (Finset.sum_mul_sq_le_sq_mul_sq S2
        (fun pq => if pq.1 ≠ pq.2 then (aOffSym C.aOffTri (pq.1 + C.r) (pq.2 + C.r) : ℝ) else 0)
        (fun pq => xNat (pq.1 + C.r) * xNat (pq.2 + C.r)))
    rw [Real.sqrt_mul (Finset.sum_nonneg (fun _ _ => sq_nonneg _))] at h_cs2
    have h_s_a :
        (∑ pq ∈ S2, (if pq.1 ≠ pq.2 then (aOffSym C.aOffTri (pq.1 + C.r) (pq.2 + C.r) : ℝ) else 0) ^ 2) ≤
          (C.tailFrob : ℝ) ^ 2 := by
      rw [show (∑ pq ∈ S2, (if pq.1 ≠ pq.2 then (aOffSym C.aOffTri (pq.1 + C.r) (pq.2 + C.r) : ℝ) else 0) ^ 2) =
          ∑ p ∈ Finset.range m_tail, ∑ q ∈ Finset.range m_tail,
            (if p ≠ q then (aOffSym C.aOffTri (p + C.r) (q + C.r) : ℝ) else 0) ^ 2 from
        Finset.sum_product' (s := Finset.range m_tail) (t := Finset.range m_tail)
          (f := fun p q => (if p ≠ q then (aOffSym C.aOffTri (p + C.r) (q + C.r) : ℝ) else 0) ^ 2)]
      refine le_trans ?_ htf
      refine Finset.sum_le_sum (fun p _ => Finset.sum_le_sum (fun q _ => ?_))
      split_ifs <;> simp
    have h_s_x :
        (∑ pq ∈ S2, (xNat (pq.1 + C.r) * xNat (pq.2 + C.r)) ^ 2) = (yTail ^ 2) ^ 2 := by
      rw [show (∑ pq ∈ S2, (xNat (pq.1 + C.r) * xNat (pq.2 + C.r)) ^ 2) =
          ∑ p ∈ Finset.range m_tail, ∑ q ∈ Finset.range m_tail, (xNat (p + C.r) * xNat (q + C.r)) ^ 2 from
        Finset.sum_product' (s := Finset.range m_tail) (t := Finset.range m_tail)
          (f := fun p q => (xNat (p + C.r) * xNat (q + C.r)) ^ 2),
        Real.sq_sqrt (Finset.sum_nonneg (fun _ _ => sq_nonneg _)), sq]
      rw [Finset.sum_mul]; refine Finset.sum_congr rfl (fun p _ => ?_)
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun q _ => by ring)
    have h_sqrt_a : Real.sqrt _ ≤ (C.tailFrob : ℝ) := Real.sqrt_le_iff.mpr ⟨htf_nn, h_s_a⟩
    have h_sqrt_x : Real.sqrt (∑ pq ∈ S2, (xNat (pq.1 + C.r) * xNat (pq.2 + C.r)) ^ 2) = yTail ^ 2 := by
      rw [h_s_x, Real.sqrt_sq (sq_nonneg _)]
    have h_lhs :
        (∑ p ∈ Finset.range m_tail, ∑ q ∈ Finset.range m_tail,
          if p ≠ q then aOffNat (p + C.r) (q + C.r) * xNat (p + C.r) * xNat (q + C.r) else 0) =
        (∑ pq ∈ S2, (if pq.1 ≠ pq.2 then (aOffSym C.aOffTri (pq.1 + C.r) (pq.2 + C.r) : ℝ) else 0) *
          (xNat (pq.1 + C.r) * xNat (pq.2 + C.r))) / (C.qA : ℝ) := by
      rw [← h_sum_prod, Finset.sum_div]; refine Finset.sum_congr rfl (fun p _ => ?_)
      rw [Finset.sum_div]; refine Finset.sum_congr rfl (fun q _ => ?_)
      dsimp [aOffNat]; split_ifs <;> ring
    rw [h_lhs, div_le_iff₀ hqA_pos]
    have h_cs2' :
        (∑ pq ∈ S2, (if pq.1 ≠ pq.2 then (aOffSym C.aOffTri (pq.1 + C.r) (pq.2 + C.r) : ℝ) else 0) *
          (xNat (pq.1 + C.r) * xNat (pq.2 + C.r))) ≤ (C.tailFrob : ℝ) * yTail ^ 2 := by
      calc _ ≤ Real.sqrt _ * Real.sqrt _ := h_cs2
        _ = Real.sqrt _ * yTail ^ 2 := by rw [h_sqrt_x]
        _ ≤ (C.tailFrob : ℝ) * yTail ^ 2 := mul_le_mul_of_nonneg_right h_sqrt_a (sq_nonneg _)
    calc _ ≤ (C.tailFrob : ℝ) * yTail ^ 2 := h_cs2'
      _ = ((C.tailFrob : ℝ) / (C.qA : ℝ)) * yTail ^ 2 * (C.qA : ℝ) := by field_simp [hqA_pos.ne']
  have h_off_expand :
      (∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
        ((aOffSym C.aOffTri p.1 q.1 : ℝ) / (C.qA : ℝ)) * x p * x q) ≤
      (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i,
        ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j) +
        ((C.tailFrob : ℝ) / (C.qA : ℝ)) * yTail ^ 2 := by
    have h_off_if : ∀ (f : Fin C.K → Fin C.K → ℝ),
        (∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p, f p q) =
        ∑ p : Fin C.K, ∑ q : Fin C.K, if q ≠ p then f p q else 0 := fun f => by
      refine Finset.sum_congr rfl (fun p _ => ?_); rw [← Finset.sum_filter, Finset.filter_ne']
    have h_off_n_if : ∀ (f : Fin n → Fin n → ℝ),
        (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, f i j) =
        ∑ i : Fin n, ∑ j : Fin n, if j ≠ i then f i j else 0 := fun f => by
      refine Finset.sum_congr rfl (fun i _ => ?_); rw [← Finset.sum_filter, Finset.filter_ne']
    rw [h_off_if, h_off_n_if]
    have h_lhs_k :
        (∑ p : Fin C.K, ∑ q : Fin C.K,
          if q ≠ p then ((aOffSym C.aOffTri p.1 q.1 : ℝ) / (C.qA : ℝ)) * x p * x q else 0) =
        ∑ p : Fin C.K, ∑ q : Fin C.K,
          if q.1 ≠ p.1 then aOffNat p.1 q.1 * xNat p.1 * xNat q.1 else 0 := by
      refine Finset.sum_congr rfl (fun p _ => Finset.sum_congr rfl (fun q _ => ?_))
      by_cases hqp : q = p
      · subst hqp; simp
      · have hne : q.1 ≠ p.1 := Fin.val_ne_of_ne hqp
        simp [hqp, hne, aOffNat, xNat]
    have h_rhs_n :
        (∑ i : Fin n, ∑ j : Fin n,
          if j ≠ i then ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j else 0) =
        ∑ i : Fin n, ∑ j : Fin n,
          if j.1 ≠ i.1 then ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * yNat i.1 * yNat j.1 else 0 := by
      refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
      by_cases hji : j = i
      · subst hji; simp
      · have hne : j.1 ≠ i.1 := Fin.val_ne_of_ne hji
        simp [hji, hne, y]
    have h_split_k_inner : ∀ p : ℕ,
        (∑ q : Fin C.K, if q.1 ≠ p then aOffNat p q.1 * xNat p * xNat q.1 else 0) =
        (∑ q ∈ Finset.range C.r, if q ≠ p then aOffNat p q * xNat p * xNat q else 0) +
        (∑ k ∈ Finset.range m_tail, if k + C.r ≠ p then aOffNat p (k + C.r) * xNat p * xNat (k + C.r) else 0) :=
      fun p => sum_fin_split' hK_r.2 (fun q => if q ≠ p then aOffNat p q * xNat p * xNat q else 0)
    have h_split_n_inner : ∀ i : ℕ,
        (∑ j : Fin n, if j.1 ≠ i then ((C.aEffOff i j.1 : ℝ) / (C.qA : ℝ)) * yNat i * yNat j.1 else 0) =
        (∑ j ∈ Finset.range C.r, if j ≠ i then ((C.aEffOff i j : ℝ) / (C.qA : ℝ)) * yNat i * yNat j else 0) +
        (if C.r ≠ i then ((C.aEffOff i C.r : ℝ) / (C.qA : ℝ)) * yNat i * yNat C.r else 0) :=
      fun i => hy_r_eq (fun j => if j ≠ i then ((C.aEffOff i j : ℝ) / (C.qA : ℝ)) * yNat i * yNat j else 0)
    rw [h_lhs_k, h_rhs_n]
    rw [sum_fin_split' hK_r.2 (fun p => ∑ q : Fin C.K,
      if q.1 ≠ p then aOffNat p q.1 * xNat p * xNat q.1 else 0)]
    simp_rw [h_split_k_inner]
    rw [hy_r_eq (fun i => ∑ j : Fin n,
      if j.1 ≠ i then ((C.aEffOff i j.1 : ℝ) / (C.qA : ℝ)) * yNat i * yNat j.1 else 0)]
    simp_rw [h_split_n_inner]
    have h_core_core :
        (∑ p ∈ Finset.range C.r, ∑ q ∈ Finset.range C.r,
          if q ≠ p then aOffNat p q * xNat p * xNat q else 0) =
        ∑ i ∈ Finset.range C.r, ∑ j ∈ Finset.range C.r,
          if j ≠ i then ((C.aEffOff i j : ℝ) / (C.qA : ℝ)) * yNat i * yNat j else 0 := by
      refine Finset.sum_congr rfl (fun i hi => Finset.sum_congr rfl (fun j hj => ?_))
      have hi' : i < C.r := Finset.mem_range.mp hi
      have hj' : j < C.r := Finset.mem_range.mp hj
      split_ifs
      · simp [aOffNat, ArrowSchurIntCert.aEffOff, yNat, hi', hj']
      · rfl
    have h_core_tail :
        (∑ p ∈ Finset.range C.r, ∑ k ∈ Finset.range m_tail,
          if k + C.r ≠ p then aOffNat p (k + C.r) * xNat p * xNat (k + C.r) else 0) ≤
        ∑ i ∈ Finset.range C.r,
          (if C.r ≠ i then ((C.aEffOff i C.r : ℝ) / (C.qA : ℝ)) * yNat i * yNat C.r else 0) := by
      refine Finset.sum_le_sum (fun i hi => ?_)
      have hi' : i < C.r := Finset.mem_range.mp hi
      have h_if_eq :
          (∑ k ∈ Finset.range m_tail,
            if k + C.r ≠ i then aOffNat i (k + C.r) * xNat i * xNat (k + C.r) else 0) =
          ∑ k ∈ Finset.range m_tail, aOffNat i (k + C.r) * xNat i * xNat (k + C.r) :=
        Finset.sum_congr rfl (fun k _ => if_pos (by omega))
      rw [h_if_eq, if_pos (by omega)]
      simpa [ArrowSchurIntCert.aEffOff, yNat, hi', show ¬ C.r < C.r from lt_irrefl C.r] using h_cross_le i hi
    have h_tail_core :
        (∑ k ∈ Finset.range m_tail, ∑ q ∈ Finset.range C.r,
          if q ≠ k + C.r then aOffNat (k + C.r) q * xNat (k + C.r) * xNat q else 0) ≤
        ∑ j ∈ Finset.range C.r,
          if j ≠ C.r then ((C.aEffOff C.r j : ℝ) / (C.qA : ℝ)) * yNat C.r * yNat j else 0 := by
      rw [Finset.sum_comm]
      refine Finset.sum_le_sum (fun j hj => ?_)
      have hj' : j < C.r := Finset.mem_range.mp hj
      have h_if_eq :
          (∑ k ∈ Finset.range m_tail,
            if j ≠ k + C.r then aOffNat (k + C.r) j * xNat (k + C.r) * xNat j else 0) =
          ∑ k ∈ Finset.range m_tail, aOffNat j (k + C.r) * xNat j * xNat (k + C.r) := by
        refine Finset.sum_congr rfl (fun k _ => ?_)
        rw [if_pos (by omega)]; dsimp [aOffNat]; rw [aOffSym_symm C.aOffTri (k + C.r) j]; ring
      rw [h_if_eq, if_pos (by omega)]
      simpa [ArrowSchurIntCert.aEffOff, yNat, hj', show ¬ C.r < C.r from lt_irrefl C.r, mul_comm, mul_left_comm, mul_assoc]
        using h_cross_le j hj
    have h_tail_tail :
        (∑ p ∈ Finset.range m_tail, ∑ q ∈ Finset.range m_tail,
          if q + C.r ≠ p + C.r then aOffNat (p + C.r) (q + C.r) * xNat (p + C.r) * xNat (q + C.r) else 0) ≤
        ((C.tailFrob : ℝ) / (C.qA : ℝ)) * yTail ^ 2 := by
      refine le_trans (Finset.sum_le_sum (fun p _ => Finset.sum_le_sum (fun q _ => ?_))) h_frob_le
      by_cases hpq : p = q
      · subst hpq; simp
      · have hne : q + C.r ≠ p + C.r := by omega
        rw [if_pos hne, if_pos hpq]
    have h_rr0 : (if C.r ≠ C.r then ((C.aEffOff C.r C.r : ℝ) / (C.qA : ℝ)) * yNat C.r * yNat C.r else 0) = 0 := by
      simp
    simp_rw [Finset.sum_add_distrib]
    linarith [h_core_core, h_core_tail, h_tail_core, h_tail_tail, h_rr0]
  have h_diag_pos_cmp :
      (∑ p : Fin C.K, ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) +
        ((C.tailFrob : ℝ) / (C.qA : ℝ)) * yTail ^ 2 ≤
      ∑ i : Fin n, ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2 := by
    have h_lhs_k :
        (∑ p : Fin C.K, ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) =
        ∑ p : Fin C.K, aHiNat p.1 * xNat p.1 ^ 2 := by
      refine Finset.sum_congr rfl (fun p _ => ?_); simp [aHiNat, xNat]
    rw [h_lhs_k, sum_fin_split' hK_r.2 (fun p => aHiNat p * xNat p ^ 2),
      show (∑ i : Fin n, ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2) =
        ∑ i : Fin n, ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) * yNat i.1 ^ 2 from rfl,
      hy_r_eq (fun i => ((C.aEffHi i : ℝ) / (C.qA : ℝ)) * yNat i ^ 2)]
    have h_head :
        (∑ p ∈ Finset.range C.r, aHiNat p * xNat p ^ 2) =
        ∑ i ∈ Finset.range C.r, ((C.aEffHi i : ℝ) / (C.qA : ℝ)) * yNat i ^ 2 := by
      refine Finset.sum_congr rfl (fun i hi => ?_)
      simp [aHiNat, ArrowSchurIntCert.aEffHi, yNat, Finset.mem_range.mp hi]
    have h_tail_d :
        (∑ k ∈ Finset.range m_tail, aHiNat (k + C.r) * xNat (k + C.r) ^ 2) +
          ((C.tailFrob : ℝ) / (C.qA : ℝ)) * yTail ^ 2 ≤
        ((C.aEffHi C.r : ℝ) / (C.qA : ℝ)) * yNat C.r ^ 2 := by
      have hyr_sq : yNat C.r ^ 2 = yTail ^ 2 := by simp [yNat]
      have ha_eff : C.aEffHi C.r = C.aTailBlkPos := by simp [ArrowSchurIntCert.aEffHi]
      have hyt_eq : yTail ^ 2 = ∑ k ∈ Finset.range m_tail, xNat (k + C.r) ^ 2 :=
        Real.sq_sqrt (Finset.sum_nonneg (fun _ _ => sq_nonneg _))
      rw [hyr_sq, ha_eff, hyt_eq]
      simp_rw [Finset.mul_sum]
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_le_sum (fun k hk => ?_)
      have htd := (tail_diag_bounds C hrK htail k (Finset.mem_range.mp hk)).1
      have htdR : (C.aDiagHi.getD (k + C.r) 0 : ℝ) + (C.tailFrob : ℝ) ≤ (C.aTailBlkPos : ℝ) := by
        exact_mod_cast htd
      have hdiv : aHiNat (k + C.r) + ((C.tailFrob : ℝ) / (C.qA : ℝ)) ≤
          ((C.aTailBlkPos : ℝ) / (C.qA : ℝ)) := by
        dsimp [aHiNat]; rw [← add_div]; exact div_le_div_of_nonneg_right htdR hqA_pos.le
      nlinarith [sq_nonneg (xNat (k + C.r)), hdiv]
    linarith [h_head, h_tail_d]
  have h_diag_neg_cmp :
      -(∑ p : Fin C.K, ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) +
        ((C.tailFrob : ℝ) / (C.qA : ℝ)) * yTail ^ 2 ≤
      -(∑ i : Fin n, ((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2) := by
    have h_lhs_k :
        (∑ p : Fin C.K, ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) =
        ∑ p : Fin C.K, aLoNat p.1 * xNat p.1 ^ 2 := by
      refine Finset.sum_congr rfl (fun p _ => ?_); simp [aLoNat, xNat]
    rw [h_lhs_k, sum_fin_split' hK_r.2 (fun p => aLoNat p * xNat p ^ 2),
      show (∑ i : Fin n, ((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2) =
        ∑ i : Fin n, ((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)) * yNat i.1 ^ 2 from rfl,
      hy_r_eq (fun i => ((C.aEffLo i : ℝ) / (C.qA : ℝ)) * yNat i ^ 2)]
    have h_head :
        (∑ p ∈ Finset.range C.r, aLoNat p * xNat p ^ 2) =
        ∑ i ∈ Finset.range C.r, ((C.aEffLo i : ℝ) / (C.qA : ℝ)) * yNat i ^ 2 := by
      refine Finset.sum_congr rfl (fun i hi => ?_)
      simp [aLoNat, ArrowSchurIntCert.aEffLo, yNat, Finset.mem_range.mp hi]
    have h_tail_d :
        ((C.aEffLo C.r : ℝ) / (C.qA : ℝ)) * yNat C.r ^ 2 ≤
        (∑ k ∈ Finset.range m_tail, aLoNat (k + C.r) * xNat (k + C.r) ^ 2) -
          ((C.tailFrob : ℝ) / (C.qA : ℝ)) * yTail ^ 2 := by
      have hyr_sq : yNat C.r ^ 2 = yTail ^ 2 := by simp [yNat]
      have ha_eff : C.aEffLo C.r = C.aTailBlkNeg := by simp [ArrowSchurIntCert.aEffLo]
      have hyt_eq : yTail ^ 2 = ∑ k ∈ Finset.range m_tail, xNat (k + C.r) ^ 2 :=
        Real.sq_sqrt (Finset.sum_nonneg (fun _ _ => sq_nonneg _))
      rw [hyr_sq, ha_eff, hyt_eq]
      simp_rw [Finset.mul_sum]
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_le_sum (fun k hk => ?_)
      have htd := (tail_diag_bounds C hrK htail k (Finset.mem_range.mp hk)).2
      have htdR : (C.aTailBlkNeg : ℝ) ≤ (C.aDiagLo.getD (k + C.r) 0 : ℝ) - (C.tailFrob : ℝ) := by
        exact_mod_cast htd
      have hdiv : ((C.aTailBlkNeg : ℝ) / (C.qA : ℝ)) ≤
          aLoNat (k + C.r) - ((C.tailFrob : ℝ) / (C.qA : ℝ)) := by
        dsimp [aLoNat]; rw [← sub_div]; exact div_le_div_of_nonneg_right htdR hqA_pos.le
      nlinarith [sq_nonneg (xNat (k + C.r)), hdiv]
    linarith [h_head, h_tail_d]
  have h_b_gap :
      (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 / (μ - d_rem) ≤
        (∑ i : Fin n, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap := by
    have h_num_nn : 0 ≤ ∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p :=
      Finset.sum_nonneg (fun p _ => mul_nonneg (hb_nonneg p) (hx_nn p))
    have h_sq_le : (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 ≤
        (∑ i : Fin n, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 :=
      pow_le_pow_left₀ h_num_nn h_b_le 2
    calc (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 / (μ - d_rem)
        ≤ (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 / gap :=
          div_le_div_of_nonneg_left (sq_nonneg _) hgap_pos hgap_le
      _ ≤ (∑ i : Fin n, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap :=
          div_le_div_of_nonneg_right h_sq_le hgap_pos.le
  have hpos_eff := h_s_pos_nn y hy_nn
  rw [h_s_form true y] at hpos_eff
  have hneg_eff := h_s_neg_nn y hy_nn
  rw [h_s_form false y] at hneg_eff
  simp only [eq_self_iff_true, ↓reduceIte, Bool.false_eq_true] at hpos_eff hneg_eff
  change 0 ≤ μ * (∑ i : Fin n, y i ^ 2) -
      (∑ i : Fin n, ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2) -
      (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j) -
      (∑ i : Fin n, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap at hpos_eff
  change 0 ≤ μ * (∑ i : Fin n, y i ^ 2) -
      (-(∑ i : Fin n, ((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2)) -
      (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j) -
      (∑ i : Fin n, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap at hneg_eff
  refine ⟨?_, ?_⟩
  · have h_quad_pos : qPos ≤
        (∑ i : Fin n, ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2) +
        (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j) := by
      linarith [hq_pos, h_off_expand, h_diag_pos_cmp]
    have h_pos_bound :
        ((∑ i : Fin n, ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2) +
          (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j)) +
          (∑ i : Fin n, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap ≤
        μ * ∑ i : Fin n, y i ^ 2 := by
      linarith [hpos_eff]
    calc qPos + (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 / (μ - d_rem)
        ≤ ((∑ i : Fin n, ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2) +
            (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j)) +
            (∑ i : Fin n, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap := add_le_add h_quad_pos h_b_gap
      _ ≤ μ * ∑ i : Fin n, y i ^ 2 := h_pos_bound
      _ = μ * ∑ p : Fin C.K, x p ^ 2 := by rw [h_norm_eq]
  · have h_quad_neg : qNeg ≤
        -(∑ i : Fin n, ((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2) +
        (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j) := by
      linarith [hq_neg, h_off_expand, h_diag_neg_cmp]
    have h_neg_bound :
        (-(∑ i : Fin n, ((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2) +
          (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j)) +
          (∑ i : Fin n, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap ≤
        μ * ∑ i : Fin n, y i ^ 2 := by
      linarith [hneg_eff]
    calc qNeg + (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 / (μ - d_rem)
        ≤ (-(∑ i : Fin n, ((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2) +
            (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j)) +
            (∑ i : Fin n, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap := add_le_add h_quad_neg h_b_gap
      _ ≤ μ * ∑ i : Fin n, y i ^ 2 := h_neg_bound
      _ = μ * ∑ p : Fin C.K, x p ^ 2 := by rw [h_norm_eq]

private lemma arrow_quad_exact_step (C : ArrowSchurIntCert)
    (hK_r : 0 < C.K ∧ C.r ≤ C.K) (hrK : ¬ C.r < C.K)
    (D_S : Int) (μ gap d_rem : ℝ)
    (hgap_pos : 0 < gap) (hgap_le : gap ≤ μ - d_rem)
    (x : Fin C.K → ℝ) (hx_nn : ∀ p : Fin C.K, 0 ≤ x p)
    (h_s_form : ∀ (isPos : Bool) (y : Fin C.effDim → ℝ),
      (∑ i : Fin C.effDim, ∑ j : Fin C.effDim, ((C.sNum isPos i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j) =
      μ * (∑ i : Fin C.effDim, y i ^ 2) -
        (if isPos then
          (∑ i : Fin C.effDim, ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2)
         else
          -(∑ i : Fin C.effDim, ((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2)) -
        (∑ i : Fin C.effDim, ∑ j ∈ Finset.univ.erase i, ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j) -
        (∑ i : Fin C.effDim, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap)
    (h_s_pos_nn : ∀ y : Fin C.effDim → ℝ, (∀ i, 0 ≤ y i) →
      0 ≤ ∑ i : Fin C.effDim, ∑ j : Fin C.effDim, ((C.sNum true i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j)
    (h_s_neg_nn : ∀ y : Fin C.effDim → ℝ, (∀ i, 0 ≤ y i) →
      0 ≤ ∑ i : Fin C.effDim, ∑ j : Fin C.effDim, ((C.sNum false i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j)
    (qPos qNeg : ℝ)
    (hq_pos : qPos ≤
      (∑ p : Fin C.K, ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) +
      ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
        ((aOffSym C.aOffTri p.1 q.1 : ℝ) / (C.qA : ℝ)) * x p * x q)
    (hq_neg : qNeg ≤
      -(∑ p : Fin C.K, ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) +
      ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
        ((aOffSym C.aOffTri p.1 q.1 : ℝ) / (C.qA : ℝ)) * x p * x q) :
    (qPos + (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 / (μ - d_rem) ≤
      μ * ∑ p : Fin C.K, x p ^ 2) ∧
    (qNeg + (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 / (μ - d_rem) ≤
      μ * ∑ p : Fin C.K, x p ^ 2) := by
  set n := C.effDim
  have hr_eq : C.r = C.K := by omega
  have hn_eq : n = C.K := by simp [n, ArrowSchurIntCert.effDim, hrK]
  let castFin : Fin n ≃ Fin C.K := Fin.castOrderIso hn_eq |>.toEquiv
  let y : Fin n → ℝ := fun i => x (castFin i)
  have hy_nn : ∀ i : Fin n, 0 ≤ y i := fun i => hx_nn _
  have h_norm_eq : ∑ i : Fin n, y i ^ 2 = ∑ p : Fin C.K, x p ^ 2 :=
    Equiv.sum_comp castFin (fun p => x p ^ 2)
  have h_b_eq : ∑ i : Fin n, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * y i =
      ∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p := by
    calc ∑ i : Fin n, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * y i
        = ∑ i : Fin n, ((C.bHi.getD (castFin i).1 0 : ℝ) / (C.qA : ℝ)) * x (castFin i) := by
            refine Finset.sum_congr rfl (fun i _ => ?_)
            have hi : i.1 < C.r := by omega
            simp [ArrowSchurIntCert.bEff, y, hi, castFin]
      _ = ∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p :=
          Equiv.sum_comp castFin (fun p => ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p)
  have h_hi_eq : ∑ i : Fin n, ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2 =
      ∑ p : Fin C.K, ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2 := by
    calc ∑ i : Fin n, ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2
        = ∑ i : Fin n, ((C.aDiagHi.getD (castFin i).1 0 : ℝ) / (C.qA : ℝ)) * x (castFin i) ^ 2 := by
            refine Finset.sum_congr rfl (fun i _ => ?_)
            have hi : i.1 < C.r := by omega
            simp [ArrowSchurIntCert.aEffHi, y, hi, castFin]
      _ = ∑ p : Fin C.K, ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2 :=
          Equiv.sum_comp castFin (fun p => ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2)
  have h_lo_eq : ∑ i : Fin n, ((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2 =
      ∑ p : Fin C.K, ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2 := by
    calc ∑ i : Fin n, ((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2
        = ∑ i : Fin n, ((C.aDiagLo.getD (castFin i).1 0 : ℝ) / (C.qA : ℝ)) * x (castFin i) ^ 2 := by
            refine Finset.sum_congr rfl (fun i _ => ?_)
            have hi : i.1 < C.r := by omega
            simp [ArrowSchurIntCert.aEffLo, y, hi, castFin]
      _ = ∑ p : Fin C.K, ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2 :=
          Equiv.sum_comp castFin (fun p => ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2)
  have h_off_eq :
      (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j) =
      ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p, ((aOffSym C.aOffTri p.1 q.1 : ℝ) / (C.qA : ℝ)) * x p * x q := by
    have h_n_if : ∀ (f : Fin n → Fin n → ℝ),
        (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, f i j) =
        ∑ i : Fin n, ∑ j : Fin n, if j ≠ i then f i j else 0 := fun f => by
      refine Finset.sum_congr rfl (fun i _ => ?_); rw [← Finset.sum_filter, Finset.filter_ne']
    have h_k_if : ∀ (f : Fin C.K → Fin C.K → ℝ),
        (∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p, f p q) =
        ∑ p : Fin C.K, ∑ q : Fin C.K, if q ≠ p then f p q else 0 := fun f => by
      refine Finset.sum_congr rfl (fun p _ => ?_); rw [← Finset.sum_filter, Finset.filter_ne']
    rw [h_n_if, h_k_if]
    rw [(Equiv.sum_comp castFin (fun p => ∑ q : Fin C.K,
      if q ≠ p then ((aOffSym C.aOffTri p.1 q.1 : ℝ) / (C.qA : ℝ)) * x p * x q else 0)).symm]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [(Equiv.sum_comp castFin (fun q =>
      if q ≠ castFin i then ((aOffSym C.aOffTri (castFin i).1 q.1 : ℝ) / (C.qA : ℝ)) * x (castFin i) * x q else 0)).symm]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    have hi : i.1 < C.r := by omega
    have hj : j.1 < C.r := by omega
    have hne : (castFin j ≠ castFin i) ↔ (j ≠ i) := castFin.injective.ne_iff
    simp [hne, ArrowSchurIntCert.aEffOff, hi, hj, y, castFin]
  have h_b_gap :
      (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 / (μ - d_rem) ≤
        (∑ i : Fin n, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap := by
    rw [h_b_eq]
    exact div_le_div_of_nonneg_left (sq_nonneg _) hgap_pos hgap_le
  have hpos_eff := h_s_pos_nn y hy_nn
  rw [h_s_form true y, h_norm_eq, h_hi_eq, h_off_eq] at hpos_eff
  have hneg_eff := h_s_neg_nn y hy_nn
  rw [h_s_form false y, h_norm_eq, h_lo_eq, h_off_eq] at hneg_eff
  simp only [eq_self_iff_true, ↓reduceIte, Bool.false_eq_true] at hpos_eff hneg_eff
  refine ⟨?_, ?_⟩
  · linarith [hq_pos, h_b_gap, hpos_eff]
  · linarith [hq_neg, h_b_gap, hneg_eff]

/-- **Bridge Theorem**: Any `ArrowSchurIntCert` passing `checkArrowSchurIntCert C = true` (by `decide`)
proves `SeesawReduction.strict_contraction_of_multichannel_arrow_seesaw`, yielding `‖T‖ < 1`
on the underlying complex Hilbert space `H`. -/
theorem int_ldl_arrow_schur_implies_strict_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (C : ArrowSchurIntCert) (T P : H →L[ℂ] H)
    (u : Fin C.K → H) (c : H → Fin C.K → ℂ)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P)
    (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin C.K, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin C.K, ‖c z p‖ ^ 2)
    {d_cusp d_smooth : ℝ}
    (hc_nn : 0 ≤ d_cusp) (hs_nn : 0 ≤ d_smooth)
    (hd_ub : d_cusp + d_smooth ≤ (C.dNum : ℝ) / (C.dDen : ℝ))
    (hChannel : ∀ p : Fin C.K, ‖(1 - P) (T (u p))‖ ≤ (C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ))
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hADiagLo : ∀ p : Fin C.K, ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) ≤ (⟪T (u p), u p⟫_ℂ).re)
    (hADiagHi : ∀ p : Fin C.K, (⟪T (u p), u p⟫_ℂ).re ≤ ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)))
    (hAOff : ∀ p q : Fin C.K, p ≠ q →
      ‖⟪T (u p), u q⟫_ℂ‖ ≤ (aOffSym C.aOffTri p.1 q.1 : ℝ) / (C.qA : ℝ))
    (hchk : checkArrowSchurIntCert C = true) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ := by
  have hb_nn : ∀ i : Fin C.effDim, (0 : ℝ) ≤ (C.bEff i.1 : ℝ) := bEff_nonneg_fin C hchk
  have hchk0 := hchk
  unfold checkArrowSchurIntCert at hchk
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at hchk
  have hK_r : 0 < C.K ∧ C.r ≤ C.K :=
    of_decide_eq_true hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have hqA := hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hmuDen := hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hmuNum := hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hdDen := hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hgapNum := hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hgapDen := hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hd_gap_mu := hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hbLen := hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hb_list_nn := hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have htail := hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hwPosLen := hchk.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hwPos_gt := hchk.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hdenPosNum := hchk.1.1.1.1.1.1.1.1.1.1.1.2
  have hdenPosDen := hchk.1.1.1.1.1.1.1.1.1.1.2
  have hmPosLen := hchk.1.1.1.1.1.1.1.1.1.2
  have hPosLDL := hchk.1.1.1.1.1.1.1.1.2
  have hwNegLen := hchk.1.1.1.1.1.1.1.2
  have hwNeg_gt := hchk.1.1.1.1.1.1.2
  have hdenNegNum := hchk.1.1.1.1.1.2
  have hdenNegDen := hchk.1.1.1.1.2
  have hmNegLen := hchk.1.1.1.2
  have hNegLDL := hchk.1.1.2
  have hPosDom := hchk.1.2
  have hNegDom := hchk.2
  have hqA_pos : (0 : ℝ) < (C.qA : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 C.qA).mp hqA
  have hmuDen_pos : (0 : ℝ) < (C.muDen : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 C.muDen).mp hmuDen
  have hdDen_pos : (0 : ℝ) < (C.dDen : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 C.dDen).mp hdDen
  have hgapNum_pos : (0 : ℝ) < (C.gapNum : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 C.gapNum).mp hgapNum
  have hgapDen_pos : (0 : ℝ) < (C.gapDen : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 C.gapDen).mp hgapDen
  have hmu_lt1 : (C.muNum : ℝ) / (C.muDen : ℝ) < 1 := by
    have hlt : (C.muNum : ℝ) < (C.muDen : ℝ) := by exact_mod_cast (intLtBool_eq_true _ _).mp hmuNum
    exact (div_lt_one hmuDen_pos).mpr hlt
  have hd_gap_le_mu :
      (C.dNum : ℝ) / (C.dDen : ℝ) + (C.gapNum : ℝ) / (C.gapDen : ℝ) ≤ (C.muNum : ℝ) / (C.muDen : ℝ) := by
    have hi : ((C.dNum * C.gapDen * C.muDen + C.gapNum * C.dDen * C.muDen : Int) : ℝ) ≤
        ((C.muNum * C.dDen * C.gapDen : Int) : ℝ) :=
      by exact_mod_cast (intLeBool_eq_true _ _).mp hd_gap_mu
    push_cast at hi
    rw [div_add_div _ _ hdDen_pos.ne' hgapDen_pos.ne', div_le_div_iff₀ (by positivity) hmuDen_pos]
    linarith
  set μ : ℝ := (C.muNum : ℝ) / (C.muDen : ℝ)
  set gap : ℝ := (C.gapNum : ℝ) / (C.gapDen : ℝ)
  have hgap_pos : 0 < gap := div_pos hgapNum_pos hgapDen_pos
  have hd_lt_mu : d_cusp + d_smooth < μ := by linarith
  have hgap_le : gap ≤ μ - (d_cusp + d_smooth) := by linarith
  let b : Fin C.K → ℝ := fun p => (C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)
  have hb_nonneg : ∀ p : Fin C.K, 0 ≤ b p := fun p => by
    have hp : p.1 < C.bHi.length := by omega
    have hmem : C.bHi.getD p.1 0 ∈ C.bHi := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hp]; simp
    exact div_nonneg (by exact_mod_cast (intLeBool_eq_true 0 _).mp (hb_list_nn _ hmem)) hqA_pos.le
  set n : ℕ := C.effDim
  have hwPos_pos : ∀ i : Fin n, (0 : ℝ) < (C.wPos.getD i.1 0 : ℝ) := fun i => by
    have hi : i.1 < C.wPos.length := by omega
    have hmem : C.wPos.getD i.1 0 ∈ C.wPos := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]; simp
    exact_mod_cast (intLtBool_eq_true 0 _).mp (hwPos_gt _ hmem)
  have hwNeg_pos : ∀ i : Fin n, (0 : ℝ) < (C.wNeg.getD i.1 0 : ℝ) := fun i => by
    have hi : i.1 < C.wNeg.length := by omega
    have hmem : C.wNeg.getD i.1 0 ∈ C.wNeg := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]; simp
    exact_mod_cast (intLtBool_eq_true 0 _).mp (hwNeg_gt _ hmem)
  have hdenPosN_pos : (0 : ℝ) < (C.denPosNum : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 _).mp hdenPosNum
  have hdenPosD_pos : (0 : ℝ) < (C.denPosDen : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 _).mp hdenPosDen
  have hdenNegN_pos : (0 : ℝ) < (C.denNegNum : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 _).mp hdenNegNum
  have hdenNegD_pos : (0 : ℝ) < (C.denNegDen : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 _).mp hdenNegDen
  have hMpos_psd := int_ldl_certificate_implies_posSemidef hPosLDL hmPosLen
  have hMneg_psd := int_ldl_certificate_implies_posSemidef hNegLDL hmNegLen
  set D_S : Int := C.muDen * C.qA * C.qA * C.gapNum
  have hDS_pos : (0 : ℝ) < (D_S : ℝ) := by dsimp [D_S]; push_cast; positivity
  have h_tri_len_pos : ∀ k < C.mPosTri.length, (C.mPosTri.getD k []).length = k + 1 := by
    have hchkL := hPosLDL
    unfold checkIntLDLPosDef at hchkL; simp only [Bool.and_eq_true] at hchkL
    intro k hk
    have := checkTriLengths_length hchkL.1.1.2 hk; omega
  have h_tri_len_neg : ∀ k < C.mNegTri.length, (C.mNegTri.getD k []).length = k + 1 := by
    have hchkL := hNegLDL
    unfold checkIntLDLPosDef at hchkL; simp only [Bool.and_eq_true] at hchkL
    intro k hk
    have := checkTriLengths_length hchkL.1.1.2 hk; omega
  have h_dom_pos : ∀ i j : Fin n,
      (symTriGet C.mPosTri i.1 j.1 : ℝ) ≤
        ((C.denPosNum : ℝ) / (C.denPosDen : ℝ)) *
          (C.wPos.getD i.1 0 : ℝ) * (C.wPos.getD j.1 0 : ℝ) *
            ((C.sNum true i.1 j.1 : ℝ) / (D_S : ℝ)) := by
    have hspec := checkDomRows_spec C true C.wPos C.denPosNum C.denPosDen D_S 0 C.mPosTri hPosDom
    intro i j
    by_cases hij : j.1 ≤ i.1
    · have hi_m : i.1 < C.mPosTri.length := by omega
      have hj_m : j.1 < (C.mPosTri.getD i.1 []).length := by rw [h_tri_len_pos i.1 hi_m]; omega
      have h_le := hspec i.1 hi_m j.1 hj_m
      simp only [Nat.zero_add] at h_le
      have h_leR : (symTriGet C.mPosTri i.1 j.1 : ℝ) * (D_S : ℝ) * (C.denPosDen : ℝ) ≤
          (C.denPosNum : ℝ) * (C.wPos.getD i.1 0 : ℝ) * (C.wPos.getD j.1 0 : ℝ) *
            (C.sNum true i.1 j.1 : ℝ) := by
        have : symTriGet C.mPosTri i.1 j.1 = (C.mPosTri.getD i.1 []).getD j.1 0 := by simp [symTriGet, hij]
        rw [this]; exact_mod_cast h_le
      have h1 : (symTriGet C.mPosTri i.1 j.1 : ℝ) ≤
          ((C.denPosNum : ℝ) * (C.wPos.getD i.1 0 : ℝ) * (C.wPos.getD j.1 0 : ℝ) *
            (C.sNum true i.1 j.1 : ℝ)) / ((D_S : ℝ) * (C.denPosDen : ℝ)) := by
        rw [le_div_iff₀ (mul_pos hDS_pos hdenPosD_pos)]; linarith
      refine h1.trans_eq ?_; field_simp [hDS_pos.ne', hdenPosD_pos.ne']
    · have hji : i.1 ≤ j.1 := Nat.le_of_lt (Nat.lt_of_not_ge hij)
      have hj_m : j.1 < C.mPosTri.length := by omega
      have hi_m : i.1 < (C.mPosTri.getD j.1 []).length := by rw [h_tri_len_pos j.1 hj_m]; omega
      have h_le := hspec j.1 hj_m i.1 hi_m
      simp only [Nat.zero_add] at h_le
      have h_snum_symm : C.sNum true i.1 j.1 = C.sNum true j.1 i.1 := by
        have hij_ne : i.1 ≠ j.1 := fun h => hij (by omega)
        dsimp [ArrowSchurIntCert.sNum]
        rw [beq_false_of_ne hij_ne, beq_false_of_ne hij_ne.symm, C.aEffOff_symm i.1 j.1]
        simp only [Bool.false_eq_true, ↓reduceIte]; ring
      rw [symTriGet_symm, h_snum_symm]
      have h_leR : (symTriGet C.mPosTri j.1 i.1 : ℝ) * (D_S : ℝ) * (C.denPosDen : ℝ) ≤
          (C.denPosNum : ℝ) * (C.wPos.getD j.1 0 : ℝ) * (C.wPos.getD i.1 0 : ℝ) *
            (C.sNum true j.1 i.1 : ℝ) := by
        have : symTriGet C.mPosTri j.1 i.1 = (C.mPosTri.getD j.1 []).getD i.1 0 := by simp [symTriGet, hji]
        rw [this]; exact_mod_cast h_le
      have h1 : (symTriGet C.mPosTri j.1 i.1 : ℝ) ≤
          ((C.denPosNum : ℝ) * (C.wPos.getD j.1 0 : ℝ) * (C.wPos.getD i.1 0 : ℝ) *
            (C.sNum true j.1 i.1 : ℝ)) / ((D_S : ℝ) * (C.denPosDen : ℝ)) := by
        rw [le_div_iff₀ (mul_pos hDS_pos hdenPosD_pos)]; linarith
      refine h1.trans_eq ?_; field_simp [hDS_pos.ne', hdenPosD_pos.ne']
  have h_dom_neg : ∀ i j : Fin n,
      (symTriGet C.mNegTri i.1 j.1 : ℝ) ≤
        ((C.denNegNum : ℝ) / (C.denNegDen : ℝ)) *
          (C.wNeg.getD i.1 0 : ℝ) * (C.wNeg.getD j.1 0 : ℝ) *
            ((C.sNum false i.1 j.1 : ℝ) / (D_S : ℝ)) := by
    have hspec := checkDomRows_spec C false C.wNeg C.denNegNum C.denNegDen D_S 0 C.mNegTri hNegDom
    intro i j
    by_cases hij : j.1 ≤ i.1
    · have hi_m : i.1 < C.mNegTri.length := by omega
      have hj_m : j.1 < (C.mNegTri.getD i.1 []).length := by rw [h_tri_len_neg i.1 hi_m]; omega
      have h_le := hspec i.1 hi_m j.1 hj_m
      simp only [Nat.zero_add] at h_le
      have h_leR : (symTriGet C.mNegTri i.1 j.1 : ℝ) * (D_S : ℝ) * (C.denNegDen : ℝ) ≤
          (C.denNegNum : ℝ) * (C.wNeg.getD i.1 0 : ℝ) * (C.wNeg.getD j.1 0 : ℝ) *
            (C.sNum false i.1 j.1 : ℝ) := by
        have : symTriGet C.mNegTri i.1 j.1 = (C.mNegTri.getD i.1 []).getD j.1 0 := by simp [symTriGet, hij]
        rw [this]; exact_mod_cast h_le
      have h1 : (symTriGet C.mNegTri i.1 j.1 : ℝ) ≤
          ((C.denNegNum : ℝ) * (C.wNeg.getD i.1 0 : ℝ) * (C.wNeg.getD j.1 0 : ℝ) *
            (C.sNum false i.1 j.1 : ℝ)) / ((D_S : ℝ) * (C.denNegDen : ℝ)) := by
        rw [le_div_iff₀ (mul_pos hDS_pos hdenNegD_pos)]; linarith
      refine h1.trans_eq ?_; field_simp [hDS_pos.ne', hdenNegD_pos.ne']
    · have hji : i.1 ≤ j.1 := Nat.le_of_lt (Nat.lt_of_not_ge hij)
      have hj_m : j.1 < C.mNegTri.length := by omega
      have hi_m : i.1 < (C.mNegTri.getD j.1 []).length := by rw [h_tri_len_neg j.1 hj_m]; omega
      have h_le := hspec j.1 hj_m i.1 hi_m
      simp only [Nat.zero_add] at h_le
      have h_snum_symm : C.sNum false i.1 j.1 = C.sNum false j.1 i.1 := by
        have hij_ne : i.1 ≠ j.1 := fun h => hij (by omega)
        dsimp [ArrowSchurIntCert.sNum]
        rw [beq_false_of_ne hij_ne, beq_false_of_ne hij_ne.symm, C.aEffOff_symm i.1 j.1]
        simp only [Bool.false_eq_true, ↓reduceIte]; ring
      rw [symTriGet_symm, h_snum_symm]
      have h_leR : (symTriGet C.mNegTri j.1 i.1 : ℝ) * (D_S : ℝ) * (C.denNegDen : ℝ) ≤
          (C.denNegNum : ℝ) * (C.wNeg.getD j.1 0 : ℝ) * (C.wNeg.getD i.1 0 : ℝ) *
            (C.sNum false j.1 i.1 : ℝ) := by
        have : symTriGet C.mNegTri j.1 i.1 = (C.mNegTri.getD j.1 []).getD i.1 0 := by simp [symTriGet, hji]
        rw [this]; exact_mod_cast h_le
      have h1 : (symTriGet C.mNegTri j.1 i.1 : ℝ) ≤
          ((C.denNegNum : ℝ) * (C.wNeg.getD j.1 0 : ℝ) * (C.wNeg.getD i.1 0 : ℝ) *
            (C.sNum false j.1 i.1 : ℝ)) / ((D_S : ℝ) * (C.denNegDen : ℝ)) := by
        rw [le_div_iff₀ (mul_pos hDS_pos hdenNegD_pos)]; linarith
      refine h1.trans_eq ?_; field_simp [hDS_pos.ne', hdenNegD_pos.ne']
  have h_s_form : ∀ (isPos : Bool) (y : Fin n → ℝ),
      (∑ i : Fin n, ∑ j : Fin n, ((C.sNum isPos i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j) =
      μ * (∑ i : Fin n, y i ^ 2) -
        (if isPos then
          (∑ i : Fin n, ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2)
         else
          -(∑ i : Fin n, ((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2)) -
        (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j) -
        (∑ i : Fin n, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap := by
    intro isPos y
    have h_entry : ∀ i j : Fin n,
        ((C.sNum isPos i.1 j.1 : ℝ) / (D_S : ℝ)) =
        (if i = j then
          μ - (if isPos then ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) else -((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)))
         else
          -((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ))) -
        (((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * ((C.bEff j.1 : ℝ) / (C.qA : ℝ))) / gap := by
      intro i j
      dsimp [ArrowSchurIntCert.sNum, D_S, μ, gap]
      by_cases hij : i = j
      · subst hij
        cases isPos <;> simp <;>
          field_simp [hmuDen_pos.ne', hqA_pos.ne', hgapNum_pos.ne', hgapDen_pos.ne'] <;> ring
      · have hij_nat : i.1 ≠ j.1 := Fin.val_ne_of_ne hij
        cases isPos <;> simp [hij, hij_nat] <;>
          field_simp [hmuDen_pos.ne', hqA_pos.ne', hgapNum_pos.ne', hgapDen_pos.ne'] <;> ring
    simp_rw [h_entry, sub_mul, Finset.sum_sub_distrib]
    have h_b_sq :
        (∑ i : Fin n, ∑ j : Fin n,
          (((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * ((C.bEff j.1 : ℝ) / (C.qA : ℝ))) / gap * y i * y j) =
        (∑ i : Fin n, ((C.bEff i.1 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap := by
      rw [sq, Finset.sum_mul, Finset.sum_div]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [Finset.mul_sum, Finset.sum_div]
      refine Finset.sum_congr rfl (fun j _ => by ring)
    have h_diag_off :
        (∑ i : Fin n, ∑ j : Fin n,
          (if i = j then
            μ - (if isPos then ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) else -((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)))
           else
            -((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ))) * y i * y j) =
        μ * (∑ i : Fin n, y i ^ 2) -
          (if isPos then
            (∑ i : Fin n, ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2)
           else
            -(∑ i : Fin n, ((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)) * y i ^ 2)) -
          (∑ i : Fin n, ∑ j ∈ Finset.univ.erase i, ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j) := by
      have h_split : ∀ i : Fin n,
          (∑ j : Fin n,
            (if i = j then
              μ - (if isPos then ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) else -((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)))
             else
              -((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ))) * y i * y j) =
          (μ - (if isPos then ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) else -((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)))) * y i ^ 2 -
            ∑ j ∈ Finset.univ.erase i, ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j := by
        intro i
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
        have h_erase :
            (∑ j ∈ Finset.univ.erase i,
              (if i = j then
                μ - (if isPos then ((C.aEffHi i.1 : ℝ) / (C.qA : ℝ)) else -((C.aEffLo i.1 : ℝ) / (C.qA : ℝ)))
               else
                -((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ))) * y i * y j) =
            -∑ j ∈ Finset.univ.erase i, ((C.aEffOff i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j := by
          rw [← Finset.sum_neg_distrib]
          refine Finset.sum_congr rfl (fun j hj => ?_)
          have hij : i ≠ j := (Finset.mem_erase.mp hj).1.symm
          simp [hij]
        rw [if_pos rfl, h_erase]; ring
      simp_rw [h_split, Finset.sum_sub_distrib, sub_mul, Finset.sum_sub_distrib, Finset.mul_sum]
      cases isPos <;> simp [Finset.sum_neg_distrib, mul_assoc] <;> ring
    rw [h_diag_off, h_b_sq]
  have h_s_pos_nn : ∀ y : Fin n → ℝ, (∀ i, 0 ≤ y i) →
      0 ≤ ∑ i : Fin n, ∑ j : Fin n, ((C.sNum true i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j := by
    intro y hy
    let v : Fin n → ℝ := fun i => y i / (C.wPos.getD i.1 0 : ℝ)
    have hpsd := hMpos_psd v
    have h_le :
        (∑ i : Fin n, ∑ j : Fin n, (symTriGet C.mPosTri i.1 j.1 : ℝ) * v i * v j) ≤
        ((C.denPosNum : ℝ) / (C.denPosDen : ℝ)) *
          ∑ i : Fin n, ∑ j : Fin n, ((C.sNum true i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum (fun i _ => ?_)
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum (fun j _ => ?_)
      have hvi : 0 ≤ v i := div_nonneg (hy i) (hwPos_pos i).le
      have hvj : 0 ≤ v j := div_nonneg (hy j) (hwPos_pos j).le
      have hterm := mul_le_mul_of_nonneg_right (h_dom_pos i j) (mul_nonneg hvi hvj)
      rw [mul_assoc]; refine hterm.trans_eq ?_
      have hwi : (C.wPos.getD i.1 0 : ℝ) ≠ 0 := ne_of_gt (hwPos_pos i)
      have hwj : (C.wPos.getD j.1 0 : ℝ) ≠ 0 := ne_of_gt (hwPos_pos j)
      dsimp [v]
      rw [div_eq_mul_inv, div_eq_mul_inv]
      calc ((C.denPosNum : ℝ) / (C.denPosDen : ℝ)) * (C.wPos.getD i.1 0 : ℝ) * (C.wPos.getD j.1 0 : ℝ) *
            ((C.sNum true i.1 j.1 : ℝ) / (D_S : ℝ)) * ((y i * (C.wPos.getD i.1 0 : ℝ)⁻¹) * (y j * (C.wPos.getD j.1 0 : ℝ)⁻¹))
          = ((C.denPosNum : ℝ) / (C.denPosDen : ℝ)) * (((C.sNum true i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j) *
              (((C.wPos.getD i.1 0 : ℝ) * (C.wPos.getD i.1 0 : ℝ)⁻¹) *
                ((C.wPos.getD j.1 0 : ℝ) * (C.wPos.getD j.1 0 : ℝ)⁻¹)) := by ring
        _ = _ := by rw [mul_inv_cancel₀ hwi, mul_inv_cancel₀ hwj, mul_one, mul_one]; simp only [div_eq_mul_inv]; try ring
    exact nonneg_of_mul_nonneg_right (hpsd.trans h_le) (div_pos hdenPosN_pos hdenPosD_pos)
  have h_s_neg_nn : ∀ y : Fin n → ℝ, (∀ i, 0 ≤ y i) →
      0 ≤ ∑ i : Fin n, ∑ j : Fin n, ((C.sNum false i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j := by
    intro y hy
    let v : Fin n → ℝ := fun i => y i / (C.wNeg.getD i.1 0 : ℝ)
    have hpsd := hMneg_psd v
    have h_le :
        (∑ i : Fin n, ∑ j : Fin n, (symTriGet C.mNegTri i.1 j.1 : ℝ) * v i * v j) ≤
        ((C.denNegNum : ℝ) / (C.denNegDen : ℝ)) *
          ∑ i : Fin n, ∑ j : Fin n, ((C.sNum false i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum (fun i _ => ?_)
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum (fun j _ => ?_)
      have hvi : 0 ≤ v i := div_nonneg (hy i) (hwNeg_pos i).le
      have hvj : 0 ≤ v j := div_nonneg (hy j) (hwNeg_pos j).le
      have hterm := mul_le_mul_of_nonneg_right (h_dom_neg i j) (mul_nonneg hvi hvj)
      rw [mul_assoc]; refine hterm.trans_eq ?_
      have hwi : (C.wNeg.getD i.1 0 : ℝ) ≠ 0 := ne_of_gt (hwNeg_pos i)
      have hwj : (C.wNeg.getD j.1 0 : ℝ) ≠ 0 := ne_of_gt (hwNeg_pos j)
      dsimp [v]
      rw [div_eq_mul_inv, div_eq_mul_inv]
      calc ((C.denNegNum : ℝ) / (C.denNegDen : ℝ)) * (C.wNeg.getD i.1 0 : ℝ) * (C.wNeg.getD j.1 0 : ℝ) *
            ((C.sNum false i.1 j.1 : ℝ) / (D_S : ℝ)) * ((y i * (C.wNeg.getD i.1 0 : ℝ)⁻¹) * (y j * (C.wNeg.getD j.1 0 : ℝ)⁻¹))
          = ((C.denNegNum : ℝ) / (C.denNegDen : ℝ)) * (((C.sNum false i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j) *
              (((C.wNeg.getD i.1 0 : ℝ) * (C.wNeg.getD i.1 0 : ℝ)⁻¹) *
                ((C.wNeg.getD j.1 0 : ℝ) * (C.wNeg.getD j.1 0 : ℝ)⁻¹)) := by ring
        _ = _ := by rw [mul_inv_cancel₀ hwi, mul_inv_cancel₀ hwj, mul_one, mul_one]; simp only [div_eq_mul_inv]; try ring
    exact nonneg_of_mul_nonneg_right (hpsd.trans h_le) (div_pos hdenNegN_pos hdenNegD_pos)
  have hArrowBoth : ∀ z : H,
      ((⟪P (T (P z)), P z⟫_ℂ).re + (∑ p : Fin C.K, b p * ‖c z p‖) ^ 2 / (μ - (d_cusp + d_smooth)) ≤
        μ * ∑ p : Fin C.K, ‖c z p‖ ^ 2) ∧
      (-(⟪P (T (P z)), P z⟫_ℂ).re + (∑ p : Fin C.K, b p * ‖c z p‖) ^ 2 / (μ - (d_cusp + d_smooth)) ≤
        μ * ∑ p : Fin C.K, ‖c z p‖ ^ 2) := by
    intro z
    let x : Fin C.K → ℝ := fun p => ‖c z p‖
    have hx_nn : ∀ p : Fin C.K, 0 ≤ x p := fun p => norm_nonneg _
    have h_inner_eq :
        (⟪P (T (P z)), P z⟫_ℂ).re =
        (∑ p : Fin C.K, (⟪T (u p), u p⟫_ℂ).re * x p ^ 2) +
        ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
          (starRingEnd ℂ (c z p) * c z q * ⟪T (u p), u q⟫_ℂ).re := by
      have h1 : ⟪P (T (P z)), P z⟫_ℂ = ⟪T (P z), P z⟫_ℂ := by
        have hPPz : P (P z) = P z := by
          simpa [ContinuousLinearMap.comp_apply] using ContinuousLinearMap.ext_iff.mp hIdem z
        rw [hPSymm (T (P z)) (P z), hPPz]
      have h2 : ⟪T (P z), P z⟫_ℂ =
          ∑ p : Fin C.K, ∑ q : Fin C.K, starRingEnd ℂ (c z p) * c z q * ⟪T (u p), u q⟫_ℂ := by
        have hPz : P z = ∑ p : Fin C.K, c z p • u p := hExpand z
        conv_lhs => rw [hPz, map_sum]
        simp_rw [map_smul, sum_inner, inner_sum, inner_smul_left, inner_smul_right]
        refine Finset.sum_congr rfl (fun p _ => Finset.sum_congr rfl (fun q _ => by ring))
      have h_re_sum : (⟪P (T (P z)), P z⟫_ℂ).re =
          ∑ p : Fin C.K, ∑ q : Fin C.K, (starRingEnd ℂ (c z p) * c z q * ⟪T (u p), u q⟫_ℂ).re := by
        rw [h1, h2]; simp only [Complex.re_sum]
      rw [h_re_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun p _ => ?_)
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ p), conj_mul_self_re]
      dsimp only [x]; ring
    have h_quad_orig_bounds :
        (⟪P (T (P z)), P z⟫_ℂ).re ≤
          (∑ p : Fin C.K, ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) +
          ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
            ((aOffSym C.aOffTri p.1 q.1 : ℝ) / (C.qA : ℝ)) * x p * x q ∧
        -(⟪P (T (P z)), P z⟫_ℂ).re ≤
          -(∑ p : Fin C.K, ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) +
          ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
            ((aOffSym C.aOffTri p.1 q.1 : ℝ) / (C.qA : ℝ)) * x p * x q := by
      have h_off_abs : ∀ p : Fin C.K, ∀ q ∈ Finset.univ.erase p,
          |(starRingEnd ℂ (c z p) * c z q * ⟪T (u p), u q⟫_ℂ).re| ≤
            ((aOffSym C.aOffTri p.1 q.1 : ℝ) / (C.qA : ℝ)) * x p * x q := by
        intro p q hq
        have hpq : p ≠ q := (Finset.mem_erase.mp hq).1.symm
        calc |(starRingEnd ℂ (c z p) * c z q * ⟪T (u p), u q⟫_ℂ).re|
            ≤ ‖starRingEnd ℂ (c z p) * c z q * ⟪T (u p), u q⟫_ℂ‖ := Complex.abs_re_le_norm _
          _ = ‖starRingEnd ℂ (c z p)‖ * ‖c z q‖ * ‖⟪T (u p), u q⟫_ℂ‖ := by
              rw [norm_mul, norm_mul]
          _ = x p * x q * ‖⟪T (u p), u q⟫_ℂ‖ := by
              simp [x, Complex.norm_conj]
          _ ≤ x p * x q * ((aOffSym C.aOffTri p.1 q.1 : ℝ) / (C.qA : ℝ)) :=
              mul_le_mul_of_nonneg_left (hAOff p q hpq) (mul_nonneg (hx_nn p) (hx_nn q))
          _ = ((aOffSym C.aOffTri p.1 q.1 : ℝ) / (C.qA : ℝ)) * x p * x q := by ring
      have h_off_le :
          ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p, (starRingEnd ℂ (c z p) * c z q * ⟪T (u p), u q⟫_ℂ).re ≤
            ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
              ((aOffSym C.aOffTri p.1 q.1 : ℝ) / (C.qA : ℝ)) * x p * x q :=
        Finset.sum_le_sum (fun p _ => Finset.sum_le_sum (fun q hq => (le_abs_self _).trans (h_off_abs p q hq)))
      have h_off_neg_le :
          -(∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p, (starRingEnd ℂ (c z p) * c z q * ⟪T (u p), u q⟫_ℂ).re) ≤
            ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
              ((aOffSym C.aOffTri p.1 q.1 : ℝ) / (C.qA : ℝ)) * x p * x q := by
        rw [← Finset.sum_neg_distrib]
        refine Finset.sum_le_sum (fun p _ => ?_)
        rw [← Finset.sum_neg_distrib]
        exact Finset.sum_le_sum (fun q hq => (neg_le_abs _).trans (h_off_abs p q hq))
      have h_diag_ub :
          ∑ p : Fin C.K, (⟪T (u p), u p⟫_ℂ).re * x p ^ 2 ≤
            ∑ p : Fin C.K, ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2 :=
        Finset.sum_le_sum (fun p _ => mul_le_mul_of_nonneg_right (hADiagHi p) (sq_nonneg _))
      have h_diag_lb :
          -(∑ p : Fin C.K, (⟪T (u p), u p⟫_ℂ).re * x p ^ 2) ≤
            -(∑ p : Fin C.K, ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) := by
        rw [neg_le_neg_iff]
        exact Finset.sum_le_sum (fun p _ => mul_le_mul_of_nonneg_right (hADiagLo p) (sq_nonneg _))
      rw [h_inner_eq]
      exact ⟨add_le_add h_diag_ub h_off_le, by linarith [h_diag_lb, h_off_neg_le]⟩
    by_cases hrK : C.r < C.K
    · exact arrow_quad_compressed_step C hK_r hrK htail hqA_pos D_S μ gap (d_cusp + d_smooth)
        hgap_pos hgap_le x hx_nn hb_nonneg hb_nn h_s_form h_s_pos_nn h_s_neg_nn
        (⟪P (T (P z)), P z⟫_ℂ).re (-(⟪P (T (P z)), P z⟫_ℂ).re)
        h_quad_orig_bounds.1 h_quad_orig_bounds.2
    · exact arrow_quad_exact_step C hK_r hrK D_S μ gap (d_cusp + d_smooth)
        hgap_pos hgap_le x hx_nn h_s_form h_s_pos_nn h_s_neg_nn
        (⟪P (T (P z)), P z⟫_ℂ).re (-(⟪P (T (P z)), P z⟫_ℂ).re)
        h_quad_orig_bounds.1 h_quad_orig_bounds.2
  exact HilbertPolya.SeesawReduction.strict_contraction_of_multichannel_arrow_seesaw
    T P hTSymm hIdem hPSymm u c hExpand hParseval hb_nonneg hc_nn hs_nn hd_lt_mu hmu_lt1
    hChannel hQQ (fun z => (hArrowBoth z).1) (fun z => (hArrowBoth z).2)

/-- Fast kernel strict `ℕ` comparison `a < b` backed directly by `Nat.ble`. -/
def natLtBool (a b : ℕ) : Bool := Nat.ble (a + 1) b

theorem natLtBool_eq_true (a b : ℕ) : natLtBool a b = true ↔ a < b := by
  simp only [natLtBool, Nat.ble_eq]; omega

/-- 4-way unrolled `List.all` keeping Lean `Meta.whnf` recursion depth `≤ K / 4`. -/
def fastListAll {α : Type*} (p : α → Bool) : List α → Bool
  | [] => true
  | [a] => p a
  | [a, b] => p a && p b
  | [a, b, c] => p a && p b && p c
  | a :: b :: c :: d :: rest => p a && p b && p c && p d && fastListAll p rest

private lemma fastListAll_eq_aux {α : Type*} (p : α → Bool) :
    ∀ (n : ℕ) (xs : List α), xs.length ≤ n → fastListAll p xs = xs.all p := by
  intro n
  induction n with
  | zero =>
      intro xs hxs
      cases xs with
      | nil => rfl
      | cons _ _ => simp at hxs
  | succ m ih =>
      intro xs hxs
      match xs with
      | [] => rfl
      | [a] => simp [fastListAll]
      | [a, b] => simp [fastListAll]
      | [a, b, c] => simp [fastListAll, Bool.and_assoc]
      | a :: b :: c :: d :: rest =>
          have hlen : rest.length ≤ m := by simp at hxs; omega
          simp only [fastListAll, List.all_cons]
          rw [ih rest hlen]
          simp [Bool.and_assoc]

theorem fastListAll_eq {α : Type*} (p : α → Bool) (xs : List α) :
    fastListAll p xs = xs.all p :=
  fastListAll_eq_aux p xs.length xs le_rfl

/-- 4-way unrolled `List.length` keeping kernel `whnf` depth `≤ K / 4`. -/
def fastListLen {α : Type*} : List α → ℕ
  | [] => 0
  | [_] => 1
  | [_, _] => 2
  | [_, _, _] => 3
  | _ :: _ :: _ :: _ :: rest => 4 + fastListLen rest

private lemma fastListLen_eq_aux {α : Type*} :
    ∀ (n : ℕ) (xs : List α), xs.length ≤ n → fastListLen xs = xs.length := by
  intro n
  induction n with
  | zero =>
      intro xs hxs
      cases xs with
      | nil => rfl
      | cons _ _ => simp at hxs
  | succ m ih =>
      intro xs hxs
      match xs with
      | [] => rfl
      | [_] => rfl
      | [_, _] => rfl
      | [_, _, _] => rfl
      | _ :: _ :: _ :: _ :: rest =>
          have hlen : rest.length ≤ m := by simp only [List.length_cons] at hxs; omega
          simp only [fastListLen, List.length_cons]
          rw [ih rest hlen]
          omega

theorem fastListLen_eq {α : Type*} (xs : List α) : fastListLen xs = xs.length :=
  fastListLen_eq_aux xs.length xs le_rfl

/-- Arbitrary-partition bucket-compressed integer Arrow-Schur certificate (`K` channels mapped
via `bktOf` into `n` effective buckets with uniform off-diagonal cap `aOffCap / qA` and
per-bucket Cauchy-Schwarz Frobenius bounds). -/
structure ArrowSchurBucketCert where
  K : ℕ
  n : ℕ
  bktOf : List ℕ
  qA : Int
  muNum : Int
  muDen : Int
  dNum : Int
  dDen : Int
  gapNum : Int
  gapDen : Int
  aOffCap : Int
  aDiagLo : List Int
  aDiagHi : List Int
  bHi : List Int
  bEff : List Int
  intraFrob : List Int
  aEffLo : List Int
  aEffHi : List Int
  aEffOffTri : List (List Int)
  wPos : List Int
  denPosNum : Int
  denPosDen : Int
  scalePos : Int
  mPosTri : List (List Int)
  lPosTri : List (List Int)
  dPosVec : List Int
  wNeg : List Int
  denNegNum : Int
  denNegDen : Int
  scaleNeg : Int
  mNegTri : List (List Int)
  lNegTri : List (List Int)
  dNegVec : List Int
  deriving Repr

/-- Exact numerator `S_num_±(i, j)` for `ArrowSchurBucketCert`. -/
def ArrowSchurBucketCert.sNum (C : ArrowSchurBucketCert) (isPos : Bool) (i j : ℕ) : Int :=
  let diagMu := if i == j then C.muNum * C.qA * C.qA * C.gapNum else 0
  let aTerm :=
    if i == j then
      if isPos then -(C.aEffHi.getD i 0 * C.muDen * C.qA * C.gapNum)
      else C.aEffLo.getD i 0 * C.muDen * C.qA * C.gapNum
    else -(aOffSym C.aEffOffTri i j * C.muDen * C.qA * C.gapNum)
  let bTerm := C.bEff.getD i 0 * C.bEff.getD j 0 * C.muDen * C.gapDen
  diagMu + aTerm - bTerm

/-- Columnwise dominance helper for `checkBucketDomRows`. -/
def checkBucketDomCols (C : ArrowSchurBucketCert) (isPos : Bool) (wi : Int) (w : List Int)
    (denNum denDen D_S : Int) (i j : ℕ) : List Int → Bool
  | [] => true
  | mij :: rest =>
      let wj := w.getD j 0
      intLeBool (mij * D_S * denDen) (denNum * wi * wj * C.sNum isPos i j) &&
      checkBucketDomCols C isPos wi w denNum denDen D_S i (j + 1) rest

/-- Entrywise lower-triangular dominance check for `ArrowSchurBucketCert`. -/
def checkBucketDomRows (C : ArrowSchurBucketCert) (isPos : Bool) (w : List Int)
    (denNum denDen D_S : Int) (i : ℕ) : List (List Int) → Bool
  | [] => true
  | mRow :: mRest =>
      checkBucketDomCols C isPos (w.getD i 0) w denNum denDen D_S i 0 mRow &&
      checkBucketDomRows C isPos w denNum denDen D_S (i + 1) mRest

private lemma checkBucketDomCols_spec (C : ArrowSchurBucketCert) (isPos : Bool) (wi : Int) (w : List Int)
    (denNum denDen D_S : Int) (i : ℕ) :
    ∀ (j0 : ℕ) (cs : List Int),
      checkBucketDomCols C isPos wi w denNum denDen D_S i j0 cs = true →
      ∀ t < cs.length,
        cs.getD t 0 * D_S * denDen ≤
          denNum * wi * w.getD (j0 + t) 0 * C.sNum isPos i (j0 + t) := by
  intro j0 cs
  induction cs generalizing j0 with
  | nil => intro _ t ht; simp at ht
  | cons mij rest ih_c =>
      intro hc t ht
      simp only [checkBucketDomCols, Bool.and_eq_true] at hc
      cases t with
      | zero => simpa using (intLeBool_eq_true _ _).mp hc.1
      | succ t' =>
          have ht' : t' < rest.length := Nat.succ_lt_succ_iff.mp (by simpa using ht)
          have ih_res := ih_c (j0 + 1) hc.2 t' ht'
          rw [show j0 + (t' + 1) = j0 + 1 + t' by omega]
          exact ih_res

private lemma checkBucketDomRows_spec (C : ArrowSchurBucketCert) (isPos : Bool) (w : List Int)
    (denNum denDen D_S : Int) :
    ∀ (start : ℕ) (mRows : List (List Int)),
      checkBucketDomRows C isPos w denNum denDen D_S start mRows = true →
      ∀ k < mRows.length, ∀ j < (mRows.getD k []).length,
        ((mRows.getD k []).getD j 0) * D_S * denDen ≤
          denNum * w.getD (start + k) 0 * w.getD j 0 * C.sNum isPos (start + k) j := by
  intro start mRows
  induction mRows generalizing start with
  | nil => intro _ k hk; simp at hk
  | cons mRow mRest ih =>
      intro h k hk j hj
      simp only [checkBucketDomRows, Bool.and_eq_true] at h
      cases k with
      | zero =>
          have hj' : j < mRow.length := by simpa using hj
          simpa using checkBucketDomCols_spec C isPos (w.getD start 0) w denNum denDen D_S start 0 mRow h.1 j hj'
      | succ k' =>
          have hk' : k' < mRest.length := Nat.succ_lt_succ_iff.mp (by simpa using hk)
          have ih_res := ih (start + 1) h.2 k' hk' j hj
          rw [show start + (k' + 1) = start + 1 + k' by omega]
          exact ih_res

/-- Count occurrences of bucket `a` in `bktOf`. -/
def natCount (a : ℕ) : List ℕ → ℕ
  | [] => 0
  | x :: xs => (if x == a then 1 else 0) + natCount a xs

/-- 4-way unrolled `natCount` keeping kernel `whnf` depth `≤ K / 4`. -/
def natCount4 (a : ℕ) : List ℕ → ℕ
  | [] => 0
  | [x] => if x == a then 1 else 0
  | [x, y] => (if x == a then 1 else 0) + (if y == a then 1 else 0)
  | [x, y, z] => (if x == a then 1 else 0) + (if y == a then 1 else 0) + (if z == a then 1 else 0)
  | w :: x :: y :: z :: rest =>
      ((if w == a then 1 else 0) + (if x == a then 1 else 0) +
       (if y == a then 1 else 0) + (if z == a then 1 else 0)) + natCount4 a rest

private lemma natCount4_eq_aux (a : ℕ) :
    ∀ (n : ℕ) (xs : List ℕ), xs.length ≤ n → natCount4 a xs = natCount a xs := by
  intro n
  induction n with
  | zero =>
      intro xs hxs
      cases xs with
      | nil => rfl
      | cons _ _ => simp at hxs
  | succ m ih =>
      intro xs hxs
      match xs with
      | [] => rfl
      | [x] => simp [natCount4, natCount]
      | [x, y] => simp [natCount4, natCount]
      | [x, y, z] => simp [natCount4, natCount]; omega
      | w :: x :: y :: z :: rest =>
          have hlen : rest.length ≤ m := by simp at hxs; omega
          simp only [natCount4, natCount]
          rw [ih rest hlen]
          omega

lemma natCount4_eq (a : ℕ) (xs : List ℕ) : natCount4 a xs = natCount a xs :=
  natCount4_eq_aux a xs.length xs le_rfl

/-- Sum of `b_p^2` over channels `p` belonging to bucket `i`. -/
def sumBktBSq (i : ℕ) : List ℕ → List Int → Int
  | b :: bs, bp :: bps => (if b == i then bp * bp else 0) + sumBktBSq i bs bps
  | _, _ => 0

/-- 4-way unrolled `sumBktBSq` keeping kernel `whnf` depth `≤ K / 4`. -/
def sumBktBSq4 (i : ℕ) (bs : List ℕ) (bps : List Int) : Int :=
  match bs with
  | [] => 0
  | [b1] => match bps with | p1 :: _ => if b1 == i then p1 * p1 else 0 | [] => 0
  | [b1, b2] => match bps with
      | p1 :: p2 :: _ => (if b1 == i then p1 * p1 else 0) + (if b2 == i then p2 * p2 else 0)
      | [p1] => if b1 == i then p1 * p1 else 0
      | [] => 0
  | [b1, b2, b3] => match bps with
      | p1 :: p2 :: p3 :: _ =>
          (if b1 == i then p1 * p1 else 0) + (if b2 == i then p2 * p2 else 0) +
          (if b3 == i then p3 * p3 else 0)
      | [p1, p2] => (if b1 == i then p1 * p1 else 0) + (if b2 == i then p2 * p2 else 0)
      | [p1] => if b1 == i then p1 * p1 else 0
      | [] => 0
  | b1 :: b2 :: b3 :: b4 :: bs' => match bps with
      | p1 :: p2 :: p3 :: p4 :: ps' =>
          ((if b1 == i then p1 * p1 else 0) + (if b2 == i then p2 * p2 else 0) +
           (if b3 == i then p3 * p3 else 0) + (if b4 == i then p4 * p4 else 0)) + sumBktBSq4 i bs' ps'
      | [p1, p2, p3] =>
          (if b1 == i then p1 * p1 else 0) + (if b2 == i then p2 * p2 else 0) +
          (if b3 == i then p3 * p3 else 0)
      | [p1, p2] => (if b1 == i then p1 * p1 else 0) + (if b2 == i then p2 * p2 else 0)
      | [p1] => if b1 == i then p1 * p1 else 0
      | [] => 0

private lemma sumBktBSq4_eq_aux (i : ℕ) :
    ∀ (n : ℕ) (bs : List ℕ) (bps : List Int),
      bs.length ≤ n → bs.length = bps.length → sumBktBSq4 i bs bps = sumBktBSq i bs bps := by
  intro n
  induction n with
  | zero =>
      intro bs bps hbs hlen
      cases bs with
      | nil => cases bps with | nil => rfl | cons _ _ => simp at hlen
      | cons _ _ => simp at hbs
  | succ m ih =>
      intro bs bps hbs hlen
      match bs with
      | [] =>
          cases bps with
          | nil => rfl
          | cons _ _ => simp at hlen
      | [b1] =>
          rcases bps with _ | ⟨p1, _ | ⟨p2, ps⟩⟩ <;> simp at hlen
          simp [sumBktBSq4, sumBktBSq]
      | [b1, b2] =>
          rcases bps with _ | ⟨p1, _ | ⟨p2, _ | ⟨p3, ps⟩⟩⟩ <;> simp at hlen
          simp [sumBktBSq4, sumBktBSq]
      | [b1, b2, b3] =>
          rcases bps with _ | ⟨p1, _ | ⟨p2, _ | ⟨p3, _ | ⟨p4, ps⟩⟩⟩⟩ <;> simp at hlen
          simp [sumBktBSq4, sumBktBSq]; ring
      | b1 :: b2 :: b3 :: b4 :: bs' =>
          rcases bps with _ | ⟨p1, _ | ⟨p2, _ | ⟨p3, _ | ⟨p4, ps'⟩⟩⟩⟩
          · simp at hlen
          · simp at hlen
          · simp at hlen
          · simp at hlen
          · have hbs' : bs'.length ≤ m := by simp at hbs; omega
            have hlen' : bs'.length = ps'.length := by simp at hlen; omega
            simp only [sumBktBSq4, sumBktBSq]
            rw [ih bs' ps' hbs' hlen']
            ring

lemma sumBktBSq4_eq (i : ℕ) (bs : List ℕ) (bps : List Int) (hlen : bs.length = bps.length) :
    sumBktBSq4 i bs bps = sumBktBSq i bs bps :=
  sumBktBSq4_eq_aux i bs.length bs bps le_rfl hlen

/-- Linear-recursion check of diagonal bucket inclusion `aDiagLo_p - intraFrob_b ≥ aEffLo_b`
and `aDiagHi_p + intraFrob_b ≤ aEffHi_b`. -/
def checkBktDiagRows (intraFrob aEffLo aEffHi : List Int) :
    List ℕ → List Int → List Int → Bool
  | [], [], [] => true
  | b :: bs, lo :: los, hi :: his =>
      let fr := intraFrob.getD b 0
      intLeBool (hi + fr) (aEffHi.getD b 0) &&
      intLeBool (aEffLo.getD b 0) (lo - fr) &&
      checkBktDiagRows intraFrob aEffLo aEffHi bs los his
  | _, _, _ => false

/-- 4-way unrolled `checkBktDiagRows` keeping kernel `whnf` depth `≤ K / 4`. -/
def checkBktDiagRows4 (intraFrob aEffLo aEffHi : List Int) :
    List ℕ → List Int → List Int → Bool
  | [], [], [] => true
  | [b1], [l1], [h1] =>
      let fr1 := intraFrob.getD b1 0
      intLeBool (h1 + fr1) (aEffHi.getD b1 0) && intLeBool (aEffLo.getD b1 0) (l1 - fr1)
  | [b1, b2], [l1, l2], [h1, h2] =>
      let fr1 := intraFrob.getD b1 0
      let fr2 := intraFrob.getD b2 0
      intLeBool (h1 + fr1) (aEffHi.getD b1 0) && intLeBool (aEffLo.getD b1 0) (l1 - fr1) &&
      intLeBool (h2 + fr2) (aEffHi.getD b2 0) && intLeBool (aEffLo.getD b2 0) (l2 - fr2)
  | [b1, b2, b3], [l1, l2, l3], [h1, h2, h3] =>
      let fr1 := intraFrob.getD b1 0
      let fr2 := intraFrob.getD b2 0
      let fr3 := intraFrob.getD b3 0
      intLeBool (h1 + fr1) (aEffHi.getD b1 0) && intLeBool (aEffLo.getD b1 0) (l1 - fr1) &&
      intLeBool (h2 + fr2) (aEffHi.getD b2 0) && intLeBool (aEffLo.getD b2 0) (l2 - fr2) &&
      intLeBool (h3 + fr3) (aEffHi.getD b3 0) && intLeBool (aEffLo.getD b3 0) (l3 - fr3)
  | b1 :: b2 :: b3 :: b4 :: bs, l1 :: l2 :: l3 :: l4 :: los, h1 :: h2 :: h3 :: h4 :: his =>
      let fr1 := intraFrob.getD b1 0
      let fr2 := intraFrob.getD b2 0
      let fr3 := intraFrob.getD b3 0
      let fr4 := intraFrob.getD b4 0
      intLeBool (h1 + fr1) (aEffHi.getD b1 0) && intLeBool (aEffLo.getD b1 0) (l1 - fr1) &&
      intLeBool (h2 + fr2) (aEffHi.getD b2 0) && intLeBool (aEffLo.getD b2 0) (l2 - fr2) &&
      intLeBool (h3 + fr3) (aEffHi.getD b3 0) && intLeBool (aEffLo.getD b3 0) (l3 - fr3) &&
      intLeBool (h4 + fr4) (aEffHi.getD b4 0) && intLeBool (aEffLo.getD b4 0) (l4 - fr4) &&
      checkBktDiagRows4 intraFrob aEffLo aEffHi bs los his
  | _, _, _ => false

private lemma checkBktDiagRows4_eq_aux (intraFrob aEffLo aEffHi : List Int) :
    ∀ (n : ℕ) (bs : List ℕ) (los his : List Int),
      bs.length ≤ n → bs.length = los.length → bs.length = his.length →
      checkBktDiagRows4 intraFrob aEffLo aEffHi bs los his =
        checkBktDiagRows intraFrob aEffLo aEffHi bs los his := by
  intro n
  induction n with
  | zero =>
      intro bs los his hbs h1 h2
      cases bs with
      | nil =>
          cases los with
          | nil => cases his with | nil => rfl | cons _ _ => simp at h2
          | cons _ _ => simp at h1
      | cons _ _ => simp at hbs
  | succ m ih =>
      intro bs los his hbs h1 h2
      match bs with
      | [] =>
          cases los with
          | nil => cases his with | nil => rfl | cons _ _ => simp at h2
          | cons _ _ => simp at h1
      | [b1] =>
          rcases los with _ | ⟨l1, _ | ⟨l2, ls⟩⟩ <;> simp at h1
          rcases his with _ | ⟨h1v, _ | ⟨h2v, hs⟩⟩ <;> simp at h2
          simp [checkBktDiagRows4, checkBktDiagRows]
      | [b1, b2] =>
          rcases los with _ | ⟨l1, _ | ⟨l2, _ | ⟨l3, ls⟩⟩⟩ <;> simp at h1
          rcases his with _ | ⟨h1v, _ | ⟨h2v, _ | ⟨h3v, hs⟩⟩⟩ <;> simp at h2
          simp [checkBktDiagRows4, checkBktDiagRows, Bool.and_assoc]
      | [b1, b2, b3] =>
          rcases los with _ | ⟨l1, _ | ⟨l2, _ | ⟨l3, _ | ⟨l4, ls⟩⟩⟩⟩ <;> simp at h1
          rcases his with _ | ⟨h1v, _ | ⟨h2v, _ | ⟨h3v, _ | ⟨h4v, hs⟩⟩⟩⟩ <;> simp at h2
          simp [checkBktDiagRows4, checkBktDiagRows, Bool.and_assoc]
      | b1 :: b2 :: b3 :: b4 :: bs' =>
          rcases los with _ | ⟨l1, _ | ⟨l2, _ | ⟨l3, _ | ⟨l4, los'⟩⟩⟩⟩ <;> simp at h1
          rcases his with _ | ⟨h1v, _ | ⟨h2v, _ | ⟨h3v, _ | ⟨h4v, his'⟩⟩⟩⟩ <;> simp at h2
          have hbs' : bs'.length ≤ m := by simp at hbs; omega
          have h1' : bs'.length = los'.length := h1
          have h2' : bs'.length = his'.length := h2
          simp only [checkBktDiagRows4, checkBktDiagRows]
          rw [ih bs' los' his' hbs' h1' h2']
          simp [Bool.and_assoc]

lemma checkBktDiagRows4_eq (intraFrob aEffLo aEffHi : List Int)
    (bs : List ℕ) (los his : List Int)
    (h1 : bs.length = los.length) (h2 : bs.length = his.length) :
    checkBktDiagRows4 intraFrob aEffLo aEffHi bs los his =
      checkBktDiagRows intraFrob aEffLo aEffHi bs los his :=
  checkBktDiagRows4_eq_aux intraFrob aEffLo aEffHi bs.length bs los his le_rfl h1 h2

/-- Check scalar dimensions and gap invariants of `ArrowSchurBucketCert`. -/
def checkBktScalars (C : ArrowSchurBucketCert) : Bool :=
  decide (0 < C.K ∧ 0 < C.n) &&
  intLtBool 0 C.qA &&
  intLtBool 0 C.muDen &&
  intLtBool C.muNum C.muDen &&
  intLtBool 0 C.dDen &&
  intLtBool 0 C.gapNum &&
  intLtBool 0 C.gapDen &&
  intLeBool (C.dNum * C.gapDen * C.muDen + C.gapNum * C.dDen * C.muDen)
    (C.muNum * C.dDen * C.gapDen) &&
  intLeBool 0 C.aOffCap

/-- Check length-`K` vector dimensions, bucket indices, and non-negativity using 4-unrolled helpers. -/
def checkBktVecs (C : ArrowSchurBucketCert) : Bool :=
  (fastListLen C.bktOf == C.K) &&
  fastListAll (natLtBool · C.n) C.bktOf &&
  (fastListLen C.aDiagLo == C.K) &&
  (fastListLen C.aDiagHi == C.K) &&
  (fastListLen C.bHi == C.K) &&
  fastListAll (intLeBool 0 ·) C.bHi

/-- Check length-`n` effective bucket metadata and off-diagonal triangle shape. -/
def checkBktEffMeta (C : ArrowSchurBucketCert) : Bool :=
  (fastListLen C.bEff == C.n) &&
  fastListAll (intLeBool 0 ·) C.bEff &&
  (fastListLen C.intraFrob == C.n) &&
  fastListAll (intLeBool 0 ·) C.intraFrob &&
  (fastListLen C.aEffLo == C.n) &&
  (fastListLen C.aEffHi == C.n) &&
  (fastListLen C.aEffOffTri == C.n) &&
  checkTriLengths 0 C.aEffOffTri &&
  fastListAll (fun row => fastListAll (intLeBool 0 ·) row) C.aEffOffTri

/-- Check metadata, dimensions, and sign invariants of `ArrowSchurBucketCert`. -/
def checkBktMeta (C : ArrowSchurBucketCert) : Bool :=
  checkBktScalars C && checkBktVecs C && checkBktEffMeta C

/-- Check diagonal bucket inclusion `aDiagLo - intraFrob ≥ aEffLo` and `aDiagHi + intraFrob ≤ aEffHi`. -/
def checkBktDiag (C : ArrowSchurBucketCert) : Bool :=
  checkBktDiagRows4 C.intraFrob C.aEffLo C.aEffHi C.bktOf C.aDiagLo C.aDiagHi

/-- Check bucket coupling norm sums `∑_{p ∈ b} b_p^2 ≤ bEff_b^2`. -/
def checkBktBSum (C : ArrowSchurBucketCert) : Bool :=
  fastListAll (fun i =>
    let bi := C.bEff.getD i 0
    intLeBool (sumBktBSq4 i C.bktOf C.bHi) (bi * bi)) (List.range C.n)

/-- Check intra-bucket and inter-bucket Frobenius bounds from scalar cap `aOffCap`. -/
def checkBktFrob (C : ArrowSchurBucketCert) : Bool :=
  let cnts := (List.range C.n).map (fun i => natCount4 i C.bktOf)
  fastListAll (fun i =>
    let mi := Int.ofNat (cnts.getD i 0)
    let fr := C.intraFrob.getD i 0
    intLeBool (mi * (mi - 1) * C.aOffCap * C.aOffCap) (fr * fr)) (List.range C.n) &&
  fastListAll (fun i =>
    fastListAll (fun j =>
      let mi := Int.ofNat (cnts.getD i 0)
      let mj := Int.ofNat (cnts.getD j 0)
      let eij := (C.aEffOffTri.getD i []).getD j 0
      intLeBool (mi * mj * C.aOffCap * C.aOffCap) (eij * eij)) (List.range i)) (List.range C.n)

/-- Check positive-sign `L D L^T` certificate for `ArrowSchurBucketCert`. -/
def checkBktPosDef (C : ArrowSchurBucketCert) : Bool :=
  (C.wPos.length == C.n) &&
  fastListAll (intLtBool 0 ·) C.wPos &&
  intLtBool 0 C.denPosNum &&
  intLtBool 0 C.denPosDen &&
  (C.mPosTri.length == C.n) &&
  checkIntLDLPosDef C.scalePos C.mPosTri C.lPosTri C.dPosVec

/-- Check positive-sign entrywise dominance against `S_num_+(i, j)` for `ArrowSchurBucketCert`. -/
def checkBktPosDom (C : ArrowSchurBucketCert) : Bool :=
  let D_S := C.muDen * C.qA * C.qA * C.gapNum
  checkBucketDomRows C true C.wPos C.denPosNum C.denPosDen D_S 0 C.mPosTri

/-- Check negative-sign `L D L^T` certificate for `ArrowSchurBucketCert`. -/
def checkBktNegDef (C : ArrowSchurBucketCert) : Bool :=
  (C.wNeg.length == C.n) &&
  fastListAll (intLtBool 0 ·) C.wNeg &&
  intLtBool 0 C.denNegNum &&
  intLtBool 0 C.denNegDen &&
  (C.mNegTri.length == C.n) &&
  checkIntLDLPosDef C.scaleNeg C.mNegTri C.lNegTri C.dNegVec

/-- Check negative-sign entrywise dominance against `S_num_-(i, j)` for `ArrowSchurBucketCert`. -/
def checkBktNegDom (C : ArrowSchurBucketCert) : Bool :=
  let D_S := C.muDen * C.qA * C.qA * C.gapNum
  checkBucketDomRows C false C.wNeg C.denNegNum C.denNegDen D_S 0 C.mNegTri

/-- Complete decidable kernel verifier for `ArrowSchurBucketCert`. -/
def checkArrowSchurBucketCert (C : ArrowSchurBucketCert) : Bool :=
  checkBktMeta C && checkBktDiag C && checkBktBSum C && checkBktFrob C &&
  checkBktPosDef C && checkBktPosDom C && checkBktNegDef C && checkBktNegDom C

private lemma natCount_eq_sum (a : ℕ) (xs : List ℕ) :
    (natCount a xs : ℝ) = ∑ p : Fin xs.length, if xs.getD p.1 0 = a then (1 : ℝ) else 0 := by
  induction xs with
  | nil => simp [natCount]
  | cons x xs ih =>
      rw [natCount, Nat.cast_add, ih, List.length_cons, Fin.sum_univ_succ]
      simp only [Fin.val_zero, List.getD_cons_zero, Fin.val_succ, List.getD_cons_succ, beq_iff_eq]
      split_ifs <;> simp

private lemma sumBktBSq_eq_sum (i : ℕ) :
    ∀ (bs : List ℕ) (bps : List Int), bs.length = bps.length →
      (sumBktBSq i bs bps : ℝ) =
        ∑ p : Fin bs.length,
          if bs.getD p.1 0 = i then (bps.getD p.1 0 : ℝ) ^ 2 else 0 := by
  intro bs bps hlen
  induction bs generalizing bps with
  | nil =>
      cases bps with
      | nil => simp [sumBktBSq]
      | cons _ _ => simp at hlen
  | cons b bs ih =>
      cases bps with
      | nil => simp at hlen
      | cons bp bps =>
          have hlen' : bs.length = bps.length := Nat.succ.inj hlen
          rw [sumBktBSq, Int.cast_add, ih bps hlen', List.length_cons, Fin.sum_univ_succ]
          simp only [Fin.val_zero, List.getD_cons_zero, Fin.val_succ, List.getD_cons_succ,
            beq_iff_eq, Int.cast_ite, Int.cast_mul, Int.cast_zero, sq]
          try (split_ifs <;> ring)

private lemma checkBktDiagRows_spec (intraFrob aEffLo aEffHi : List Int) :
    ∀ (bs : List ℕ) (los his : List Int),
      checkBktDiagRows intraFrob aEffLo aEffHi bs los his = true →
      ∀ p : Fin bs.length,
        let b := bs.getD p.1 0
        his.getD p.1 0 + intraFrob.getD b 0 ≤ aEffHi.getD b 0 ∧
        aEffLo.getD b 0 ≤ los.getD p.1 0 - intraFrob.getD b 0 := by
  intro bs los his h
  induction bs generalizing los his with
  | nil => intro p; exact Fin.elim0 p
  | cons b bs ih =>
      cases los with
      | nil => simp [checkBktDiagRows] at h
      | cons lo los =>
          cases his with
          | nil => simp [checkBktDiagRows] at h
          | cons hi his =>
              simp only [checkBktDiagRows, Bool.and_eq_true] at h
              intro p
              cases p using Fin.cases with
              | zero =>
                  simpa using And.intro
                    ((intLeBool_eq_true _ _).mp h.1.1)
                    ((intLeBool_eq_true _ _).mp h.1.2)
              | succ p' =>
                  simpa using ih los his h.2 p'

private lemma tri_all_getD {P : Int → Prop}
    (tri : List (List Int))
    (htri : ∀ row ∈ tri, ∀ x ∈ row, P x)
    {p q : ℕ} (hp : p < tri.length) (hq : q < (tri.getD p []).length) :
    P ((tri.getD p []).getD q 0) := by
  have hp_mem : tri.getD p [] ∈ tri := by
    have hp_eq : tri.getD p [] = tri[p] := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hp]; rfl
    rw [hp_eq]; exact List.getElem_mem hp
  have hq_mem : (tri.getD p []).getD q 0 ∈ tri.getD p [] := by
    have hq_eq : (tri.getD p []).getD q 0 = (tri.getD p [])[q] := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hq]; rfl
    rw [hq_eq]; exact List.getElem_mem hq
  exact htri _ hp_mem _ hq_mem

private lemma arrow_quad_bucket_step (C : ArrowSchurBucketCert)
    (hK_pos : 0 < C.K) (hn_pos : 0 < C.n)
    (hbktLen : C.bktOf.length = C.K)
    (hbktBound : ∀ p : Fin C.K, C.bktOf.getD p.1 0 < C.n)
    (haEffOffSymm : ∀ i j : ℕ, aOffSym C.aEffOffTri i j = aOffSym C.aEffOffTri j i)
    (haEffOffTriLen : C.aEffOffTri.length = C.n)
    (haEffOffRowLen : ∀ i < C.aEffOffTri.length, (C.aEffOffTri.getD i []).length = i)
    (haEffOff_nn : ∀ i j : Fin C.n, (0 : ℝ) ≤ (aOffSym C.aEffOffTri i.1 j.1 : ℝ))
    (hbHi_nn : ∀ p : Fin C.K, 0 ≤ (C.bHi.getD p.1 0 : ℝ))
    (hbEff_nn : ∀ i : Fin C.n, 0 ≤ (C.bEff.getD i.1 0 : ℝ))
    (hintra_nn : ∀ i : Fin C.n, 0 ≤ (C.intraFrob.getD i.1 0 : ℝ))
    (hdiag_bkt : ∀ p : Fin C.K,
      let b := C.bktOf.getD p.1 0
      (C.aDiagHi.getD p.1 0 : ℝ) + (C.intraFrob.getD b 0 : ℝ) ≤ (C.aEffHi.getD b 0 : ℝ) ∧
      (C.aEffLo.getD b 0 : ℝ) ≤ (C.aDiagLo.getD p.1 0 : ℝ) - (C.intraFrob.getD b 0 : ℝ))
    (hb_bkt : ∀ i : Fin C.n,
      (∑ p : Fin C.K, if C.bktOf.getD p.1 0 = i.1 then (C.bHi.getD p.1 0 : ℝ) ^ 2 else 0) ≤
        (C.bEff.getD i.1 0 : ℝ) ^ 2)
    (hintra_bkt : ∀ i : Fin C.n,
      let mi : ℝ := (natCount i.1 C.bktOf : ℝ)
      mi * (mi - 1) * (C.aOffCap : ℝ) ^ 2 ≤ (C.intraFrob.getD i.1 0 : ℝ) ^ 2)
    (hinter_bkt : ∀ i j : Fin C.n, j.1 < i.1 →
      let mi : ℝ := (natCount i.1 C.bktOf : ℝ)
      let mj : ℝ := (natCount j.1 C.bktOf : ℝ)
      mi * mj * (C.aOffCap : ℝ) ^ 2 ≤ (aOffSym C.aEffOffTri i.1 j.1 : ℝ) ^ 2)
    (hqA_pos : (0 : ℝ) < (C.qA : ℝ))
    (D_S : Int) (μ gap d_rem : ℝ)
    (hgap_pos : 0 < gap) (hgap_le : gap ≤ μ - d_rem)
    (x : Fin C.K → ℝ) (hx_nn : ∀ p : Fin C.K, 0 ≤ x p)
    (h_s_form : ∀ (isPos : Bool) (y : Fin C.n → ℝ),
      (∑ i : Fin C.n, ∑ j : Fin C.n, ((C.sNum isPos i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j) =
      μ * (∑ i : Fin C.n, y i ^ 2) -
        (if isPos then
          (∑ i : Fin C.n, ((C.aEffHi.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2)
         else
          -(∑ i : Fin C.n, ((C.aEffLo.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2)) -
        (∑ i : Fin C.n, ∑ j ∈ Finset.univ.erase i, ((aOffSym C.aEffOffTri i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j) -
        (∑ i : Fin C.n, ((C.bEff.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap)
    (h_s_pos_nn : ∀ y : Fin C.n → ℝ, (∀ i, 0 ≤ y i) →
      0 ≤ ∑ i : Fin C.n, ∑ j : Fin C.n, ((C.sNum true i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j)
    (h_s_neg_nn : ∀ y : Fin C.n → ℝ, (∀ i, 0 ≤ y i) →
      0 ≤ ∑ i : Fin C.n, ∑ j : Fin C.n, ((C.sNum false i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j)
    (qPos qNeg : ℝ)
    (hq_pos : qPos ≤
      (∑ p : Fin C.K, ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) +
      ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
        ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q)
    (hq_neg : qNeg ≤
      -(∑ p : Fin C.K, ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) +
      ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
        ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q) :
    (qPos + (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 / (μ - d_rem) ≤
      μ * ∑ p : Fin C.K, x p ^ 2) ∧
    (qNeg + (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 / (μ - d_rem) ≤
      μ * ∑ p : Fin C.K, x p ^ 2) := by
  let bkt : Fin C.K → Fin C.n := fun p => ⟨C.bktOf.getD p.1 0, hbktBound p⟩
  let y : Fin C.n → ℝ := fun i => Real.sqrt (∑ p : Fin C.K, if bkt p = i then x p ^ 2 else 0)
  have hy_nn : ∀ i : Fin C.n, 0 ≤ y i := fun i => Real.sqrt_nonneg _
  have hy_sq : ∀ i : Fin C.n, y i ^ 2 = ∑ p : Fin C.K, if bkt p = i then x p ^ 2 else 0 := fun i =>
    Real.sq_sqrt (Finset.sum_nonneg (fun p _ => by split_ifs <;> positivity))
  have hm_sum : ∀ i : Fin C.n,
      (∑ p : Fin C.K, if bkt p = i then (1 : ℝ) else 0) = (natCount i.1 C.bktOf : ℝ) := by
    intro i
    rw [natCount_eq_sum]
    let e := Fin.castOrderIso hbktLen.symm |>.toEquiv
    rw [(Equiv.sum_comp e (fun p : Fin C.bktOf.length =>
      if C.bktOf.getD p.1 0 = i.1 then (1 : ℝ) else 0)).symm]
    refine Finset.sum_congr rfl (fun p _ => ?_)
    have heq : (bkt p = i) ↔ (C.bktOf.getD (e p).1 0 = i.1) := by simp [bkt, e, Fin.ext_iff]
    by_cases h1 : bkt p = i
    · rw [if_pos h1, if_pos (heq.mp h1)]
    · have h2 : C.bktOf.getD (e p).1 0 ≠ i.1 := fun hc => h1 (heq.mpr hc)
      rw [if_neg h1, if_neg h2]
  have h_norm_eq : ∑ i : Fin C.n, y i ^ 2 = ∑ p : Fin C.K, x p ^ 2 := by
    simp_rw [hy_sq]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun p _ => ?_)
    simp [Finset.sum_ite_eq']
  have h_b_le :
      (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ≤
        ∑ i : Fin C.n, ((C.bEff.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i := by
    have h_split :
        (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) =
          ∑ i : Fin C.n, ∑ p : Fin C.K,
            if bkt p = i then ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p else 0 := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun p _ => ?_)
      simp [Finset.sum_ite_eq']
    rw [h_split]
    refine Finset.sum_le_sum (fun i _ => ?_)
    have hcs := Real.le_sqrt_of_sq_le
      (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
        (fun p : Fin C.K => if bkt p = i then (C.bHi.getD p.1 0 : ℝ) else 0)
        (fun p : Fin C.K => if bkt p = i then x p else 0))
    rw [Real.sqrt_mul (Finset.sum_nonneg (fun _ _ => sq_nonneg _))] at hcs
    have h_lhs :
        (∑ p : Fin C.K,
          (if bkt p = i then (C.bHi.getD p.1 0 : ℝ) else 0) * (if bkt p = i then x p else 0)) =
          ∑ p : Fin C.K, if bkt p = i then (C.bHi.getD p.1 0 : ℝ) * x p else 0 := by
      refine Finset.sum_congr rfl (fun p _ => by split_ifs <;> ring)
    have h_s1 :
        (∑ p : Fin C.K, (if bkt p = i then (C.bHi.getD p.1 0 : ℝ) else 0) ^ 2) ≤
          (C.bEff.getD i.1 0 : ℝ) ^ 2 := by
      have h_eq : (∑ p : Fin C.K, (if bkt p = i then (C.bHi.getD p.1 0 : ℝ) else 0) ^ 2) =
          ∑ p : Fin C.K, if C.bktOf.getD p.1 0 = i.1 then (C.bHi.getD p.1 0 : ℝ) ^ 2 else 0 := by
        refine Finset.sum_congr rfl (fun p _ => ?_)
        have heq : (bkt p = i) ↔ (C.bktOf.getD p.1 0 = i.1) := by simp [bkt, Fin.ext_iff]
        by_cases h1 : bkt p = i
        · rw [if_pos h1, if_pos (heq.mp h1)]
        · have h2 : C.bktOf.getD p.1 0 ≠ i.1 := fun hc => h1 (heq.mpr hc)
          rw [if_neg h1, if_neg h2]; norm_num
      rw [h_eq]; exact hb_bkt i
    have h_s2 :
        Real.sqrt (∑ p : Fin C.K, (if bkt p = i then x p else 0) ^ 2) = y i := by
      congr 1; refine Finset.sum_congr rfl (fun p _ => by split_ifs <;> ring)
    have h_sqrt_b : Real.sqrt _ ≤ (C.bEff.getD i.1 0 : ℝ) :=
      Real.sqrt_le_iff.mpr ⟨hbEff_nn i, h_s1⟩
    have h_num : (∑ p : Fin C.K, if bkt p = i then (C.bHi.getD p.1 0 : ℝ) * x p else 0) ≤
        (C.bEff.getD i.1 0 : ℝ) * y i := by
      calc _ = ∑ p : Fin C.K, _ := h_lhs.symm
        _ ≤ Real.sqrt _ * Real.sqrt _ := hcs
        _ = Real.sqrt _ * y i := by rw [h_s2]
        _ ≤ (C.bEff.getD i.1 0 : ℝ) * y i := mul_le_mul_of_nonneg_right h_sqrt_b (hy_nn i)
    have h_div := div_le_div_of_nonneg_right h_num hqA_pos.le
    rw [Finset.sum_div] at h_div
    calc (∑ p : Fin C.K, if bkt p = i then ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p else 0)
        = ∑ p : Fin C.K, (if bkt p = i then (C.bHi.getD p.1 0 : ℝ) * x p else 0) / (C.qA : ℝ) := by
            refine Finset.sum_congr rfl (fun p _ => by split_ifs <;> ring)
      _ ≤ ((C.bEff.getD i.1 0 : ℝ) * y i) / (C.qA : ℝ) := h_div
      _ = ((C.bEff.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i := by ring
  have h_off_expand :
      (∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
        ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q) ≤
      (∑ i : Fin C.n, ∑ j ∈ Finset.univ.erase i,
        ((aOffSym C.aEffOffTri i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j) +
        ∑ i : Fin C.n, ((C.intraFrob.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2 := by
    have h_off_if : ∀ (f : Fin C.K → Fin C.K → ℝ),
        (∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p, f p q) =
        ∑ p : Fin C.K, ∑ q : Fin C.K, if q ≠ p then f p q else 0 := fun f => by
      refine Finset.sum_congr rfl (fun p _ => ?_); rw [← Finset.sum_filter, Finset.filter_ne']
    rw [h_off_if]
    have h_part :
        (∑ p : Fin C.K, ∑ q : Fin C.K,
          if q ≠ p then ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q else 0) =
        ∑ i : Fin C.n, ∑ j : Fin C.n,
          ∑ p : Fin C.K, ∑ q : Fin C.K,
            if bkt p = i ∧ bkt q = j ∧ q ≠ p then
              ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q
            else 0 := by
      calc (∑ p : Fin C.K, ∑ q : Fin C.K,
              if q ≠ p then ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q else 0)
          = ∑ p : Fin C.K, ∑ i : Fin C.n, ∑ q : Fin C.K,
              if bkt p = i ∧ q ≠ p then ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q else 0 := by
              refine Finset.sum_congr rfl (fun p _ => ?_)
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl (fun q _ => ?_)
              by_cases hqp : q ≠ p
              · simp [hqp, Finset.sum_ite_eq']
              · simp [hqp]
        _ = ∑ i : Fin C.n, ∑ p : Fin C.K, ∑ q : Fin C.K,
              if bkt p = i ∧ q ≠ p then ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q else 0 :=
              Finset.sum_comm
        _ = ∑ i : Fin C.n, ∑ j : Fin C.n, ∑ p : Fin C.K, ∑ q : Fin C.K,
              if bkt p = i ∧ bkt q = j ∧ q ≠ p then
                ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q else 0 := by
              refine Finset.sum_congr rfl (fun i _ => ?_)
              have hswap : ∀ p : Fin C.K,
                  (∑ q : Fin C.K,
                    if bkt p = i ∧ q ≠ p then ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q else 0) =
                  ∑ j : Fin C.n, ∑ q : Fin C.K,
                    if bkt p = i ∧ bkt q = j ∧ q ≠ p then
                      ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q else 0 := by
                intro p
                rw [Finset.sum_comm]
                refine Finset.sum_congr rfl (fun q _ => ?_)
                by_cases hbp : bkt p = i <;> by_cases hqp : q ≠ p
                · simp [hbp, hqp, Finset.sum_ite_eq']
                · simp [hbp, hqp]
                · simp [hbp, hqp]
                · simp [hbp, hqp]
              simp_rw [hswap]
              exact Finset.sum_comm
    rw [h_part]
    have h_split_j : ∀ i : Fin C.n,
        (∑ j : Fin C.n, ∑ p : Fin C.K, ∑ q : Fin C.K,
          if bkt p = i ∧ bkt q = j ∧ q ≠ p then
            ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q else 0) =
        (∑ p : Fin C.K, ∑ q : Fin C.K,
          if bkt p = i ∧ bkt q = i ∧ q ≠ p then
            ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q else 0) +
        (∑ j ∈ Finset.univ.erase i, ∑ p : Fin C.K, ∑ q : Fin C.K,
          if bkt p = i ∧ bkt q = j ∧ q ≠ p then
            ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q else 0) :=
      fun i => (Finset.add_sum_erase Finset.univ _ (Finset.mem_univ i)).symm
    simp_rw [h_split_j, Finset.sum_add_distrib]
    rw [add_comm]
    have h_intra : ∀ i : Fin C.n,
        (∑ p : Fin C.K, ∑ q : Fin C.K,
          if bkt p = i ∧ bkt q = i ∧ q ≠ p then
            ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q else 0) ≤
        ((C.intraFrob.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2 := by
      intro i
      let S2 := (Finset.univ : Finset (Fin C.K)) ×ˢ (Finset.univ : Finset (Fin C.K))
      have h_cs := Real.le_sqrt_of_sq_le
        (Finset.sum_mul_sq_le_sq_mul_sq S2
          (fun pq => if bkt pq.1 = i ∧ bkt pq.2 = i ∧ pq.2 ≠ pq.1 then (C.aOffCap : ℝ) else 0)
          (fun pq => if bkt pq.1 = i ∧ bkt pq.2 = i then x pq.1 * x pq.2 else 0))
      rw [Real.sqrt_mul (Finset.sum_nonneg (fun _ _ => sq_nonneg _))] at h_cs
      have h_sa :
          (∑ pq ∈ S2,
            (if bkt pq.1 = i ∧ bkt pq.2 = i ∧ pq.2 ≠ pq.1 then (C.aOffCap : ℝ) else 0) ^ 2) ≤
            (C.intraFrob.getD i.1 0 : ℝ) ^ 2 := by
        rw [show (∑ pq ∈ S2,
              (if bkt pq.1 = i ∧ bkt pq.2 = i ∧ pq.2 ≠ pq.1 then (C.aOffCap : ℝ) else 0) ^ 2) =
            ∑ p : Fin C.K, ∑ q : Fin C.K,
              if bkt p = i ∧ bkt q = i ∧ q ≠ p then (C.aOffCap : ℝ) ^ 2 else 0 from by
          dsimp only [S2]
          rw [Finset.sum_product (s := Finset.univ) (t := Finset.univ)]
          refine Finset.sum_congr rfl (fun p _ => Finset.sum_congr rfl (fun q _ => by
            split_ifs <;> simp))]
        have h_card :
            (∑ p : Fin C.K, ∑ q : Fin C.K,
              if bkt p = i ∧ bkt q = i ∧ q ≠ p then (C.aOffCap : ℝ) ^ 2 else 0) =
            (natCount i.1 C.bktOf : ℝ) * ((natCount i.1 C.bktOf : ℝ) - 1) * (C.aOffCap : ℝ) ^ 2 := by
          have h_inner : ∀ p : Fin C.K, bkt p = i →
              (∑ q : Fin C.K, if bkt q = i ∧ q ≠ p then (1 : ℝ) else 0) = (natCount i.1 C.bktOf : ℝ) - 1 := by
            intro p hp
            have h_eq : (∑ q : Fin C.K, if bkt q = i ∧ q ≠ p then (1 : ℝ) else 0) =
                (∑ q : Fin C.K, if bkt q = i then (1 : ℝ) else 0) -
                  (∑ q : Fin C.K, if q = p then (1 : ℝ) else 0) := by
              rw [← Finset.sum_sub_distrib]
              refine Finset.sum_congr rfl (fun q _ => ?_)
              by_cases hqp : q = p
              · subst hqp; simp [hp]
              · simp [hqp]
            rw [h_eq, hm_sum i]
            simp
          calc (∑ p : Fin C.K, ∑ q : Fin C.K,
                  if bkt p = i ∧ bkt q = i ∧ q ≠ p then (C.aOffCap : ℝ) ^ 2 else 0)
              = ∑ p : Fin C.K, if bkt p = i then
                  (∑ q : Fin C.K, if bkt q = i ∧ q ≠ p then (1 : ℝ) else 0) * (C.aOffCap : ℝ) ^ 2 else 0 := by
                  refine Finset.sum_congr rfl (fun p _ => ?_)
                  by_cases hp : bkt p = i
                  · rw [if_pos hp, Finset.sum_mul]
                    refine Finset.sum_congr rfl (fun q _ => by
                      by_cases hq : bkt q = i <;> by_cases hqp : q ≠ p <;> simp [hp, hq, hqp])
                  · rw [if_neg hp]
                    refine Finset.sum_eq_zero (fun q _ => by simp [hp])
            _ = (∑ p : Fin C.K, if bkt p = i then (1 : ℝ) else 0) *
                  (((natCount i.1 C.bktOf : ℝ) - 1) * (C.aOffCap : ℝ) ^ 2) := by
                  rw [Finset.sum_mul]
                  refine Finset.sum_congr rfl (fun p _ => ?_)
                  by_cases hp : bkt p = i
                  · simp_rw [if_pos hp]; rw [h_inner p hp]; ring
                  · simp [hp]
            _ = (natCount i.1 C.bktOf : ℝ) * ((natCount i.1 C.bktOf : ℝ) - 1) * (C.aOffCap : ℝ) ^ 2 := by
                  rw [hm_sum i]; ring
        exact h_card.le.trans (hintra_bkt i)
      have h_sx :
          (∑ pq ∈ S2, (if bkt pq.1 = i ∧ bkt pq.2 = i then x pq.1 * x pq.2 else 0) ^ 2) =
            (y i ^ 2) ^ 2 := by
        rw [show (∑ pq ∈ S2, (if bkt pq.1 = i ∧ bkt pq.2 = i then x pq.1 * x pq.2 else 0) ^ 2) =
            ∑ p : Fin C.K, ∑ q : Fin C.K, (if bkt p = i ∧ bkt q = i then x p * x q else 0) ^ 2 from
          Finset.sum_product' (s := Finset.univ) (t := Finset.univ)
            (f := fun p q => (if bkt p = i ∧ bkt q = i then x p * x q else 0) ^ 2),
          hy_sq i, sq, Finset.sum_mul]
        refine Finset.sum_congr rfl (fun p _ => ?_)
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun q _ => by
          by_cases hp : bkt p = i <;> by_cases hq : bkt q = i <;> simp [hp, hq] <;> ring)
      have h_sqrt_a : Real.sqrt _ ≤ (C.intraFrob.getD i.1 0 : ℝ) :=
        Real.sqrt_le_iff.mpr ⟨hintra_nn i, h_sa⟩
      have h_sqrt_x : Real.sqrt (∑ pq ∈ S2, (if bkt pq.1 = i ∧ bkt pq.2 = i then x pq.1 * x pq.2 else 0) ^ 2) =
          y i ^ 2 := by
        rw [h_sx, Real.sqrt_sq (sq_nonneg _)]
      have h_num_le :
          (∑ p : Fin C.K, ∑ q : Fin C.K,
            if bkt p = i ∧ bkt q = i ∧ q ≠ p then (C.aOffCap : ℝ) * (x p * x q) else 0) ≤
          (C.intraFrob.getD i.1 0 : ℝ) * y i ^ 2 := by
        have h_prod :
            (∑ p : Fin C.K, ∑ q : Fin C.K,
              if bkt p = i ∧ bkt q = i ∧ q ≠ p then (C.aOffCap : ℝ) * (x p * x q) else 0) =
            ∑ pq ∈ S2,
              (if bkt pq.1 = i ∧ bkt pq.2 = i ∧ pq.2 ≠ pq.1 then (C.aOffCap : ℝ) else 0) *
              (if bkt pq.1 = i ∧ bkt pq.2 = i then x pq.1 * x pq.2 else 0) := by
          rw [Finset.sum_product' (s := Finset.univ) (t := Finset.univ)
            (f := fun p q =>
              (if bkt p = i ∧ bkt q = i ∧ q ≠ p then (C.aOffCap : ℝ) else 0) *
              (if bkt p = i ∧ bkt q = i then x p * x q else 0))]
          refine Finset.sum_congr rfl (fun p _ => Finset.sum_congr rfl (fun q _ => by
            by_cases hp : bkt p = i <;> by_cases hq : bkt q = i <;> by_cases hqp : q ≠ p <;> simp [hp, hq, hqp] <;> ring))
        rw [h_prod]
        calc _ ≤ Real.sqrt _ * Real.sqrt _ := h_cs
          _ = Real.sqrt _ * y i ^ 2 := by rw [h_sqrt_x]
          _ ≤ (C.intraFrob.getD i.1 0 : ℝ) * y i ^ 2 := mul_le_mul_of_nonneg_right h_sqrt_a (sq_nonneg _)
      have h_div := div_le_div_of_nonneg_right h_num_le hqA_pos.le
      have h_lhs_eq :
          (∑ p : Fin C.K, ∑ q : Fin C.K,
            if bkt p = i ∧ bkt q = i ∧ q ≠ p then ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q else 0) =
          (∑ p : Fin C.K, ∑ q : Fin C.K,
            if bkt p = i ∧ bkt q = i ∧ q ≠ p then (C.aOffCap : ℝ) * (x p * x q) else 0) / (C.qA : ℝ) := by
        rw [Finset.sum_div]; refine Finset.sum_congr rfl (fun p _ => ?_)
        rw [Finset.sum_div]; refine Finset.sum_congr rfl (fun q _ => by split_ifs <;> ring)
      rw [h_lhs_eq]
      exact h_div.trans_eq (by ring)
    have h_inter : ∀ i : Fin C.n, ∀ j ∈ Finset.univ.erase i,
        (∑ p : Fin C.K, ∑ q : Fin C.K,
          if bkt p = i ∧ bkt q = j ∧ q ≠ p then
            ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q else 0) ≤
        ((aOffSym C.aEffOffTri i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j := by
      intro i j hj
      have hij : i ≠ j := (Finset.mem_erase.mp hj).1.symm
      let S2 := (Finset.univ : Finset (Fin C.K)) ×ˢ (Finset.univ : Finset (Fin C.K))
      have h_cs := Real.le_sqrt_of_sq_le
        (Finset.sum_mul_sq_le_sq_mul_sq S2
          (fun pq => if bkt pq.1 = i ∧ bkt pq.2 = j ∧ pq.2 ≠ pq.1 then (C.aOffCap : ℝ) else 0)
          (fun pq => if bkt pq.1 = i ∧ bkt pq.2 = j then x pq.1 * x pq.2 else 0))
      rw [Real.sqrt_mul (Finset.sum_nonneg (fun _ _ => sq_nonneg _))] at h_cs
      have h_sa :
          (∑ pq ∈ S2,
            (if bkt pq.1 = i ∧ bkt pq.2 = j ∧ pq.2 ≠ pq.1 then (C.aOffCap : ℝ) else 0) ^ 2) ≤
            (aOffSym C.aEffOffTri i.1 j.1 : ℝ) ^ 2 := by
        rw [show (∑ pq ∈ S2,
              (if bkt pq.1 = i ∧ bkt pq.2 = j ∧ pq.2 ≠ pq.1 then (C.aOffCap : ℝ) else 0) ^ 2) =
            ∑ p : Fin C.K, ∑ q : Fin C.K,
              if bkt p = i ∧ bkt q = j ∧ q ≠ p then (C.aOffCap : ℝ) ^ 2 else 0 from by
          dsimp only [S2]
          rw [Finset.sum_product (s := Finset.univ) (t := Finset.univ)]
          refine Finset.sum_congr rfl (fun p _ => Finset.sum_congr rfl (fun q _ => by
            split_ifs <;> simp))]
        have h_cap :
            (∑ p : Fin C.K, ∑ q : Fin C.K,
              if bkt p = i ∧ bkt q = j ∧ q ≠ p then (C.aOffCap : ℝ) ^ 2 else 0) ≤
            (∑ p : Fin C.K, ∑ q : Fin C.K,
              if bkt p = i ∧ bkt q = j then (C.aOffCap : ℝ) ^ 2 else 0) := by
          refine Finset.sum_le_sum (fun p _ => Finset.sum_le_sum (fun q _ => ?_))
          by_cases hp : bkt p = i <;> by_cases hq : bkt q = j <;> by_cases hqp : q ≠ p <;>
            simp [hp, hq, hqp] <;> positivity
        have h_card :
            (∑ p : Fin C.K, ∑ q : Fin C.K,
              if bkt p = i ∧ bkt q = j then (C.aOffCap : ℝ) ^ 2 else 0) =
            (natCount i.1 C.bktOf : ℝ) * (natCount j.1 C.bktOf : ℝ) * (C.aOffCap : ℝ) ^ 2 := by
          calc (∑ p : Fin C.K, ∑ q : Fin C.K,
                  if bkt p = i ∧ bkt q = j then (C.aOffCap : ℝ) ^ 2 else 0)
              = (∑ p : Fin C.K, if bkt p = i then (1 : ℝ) else 0) *
                  (∑ q : Fin C.K, if bkt q = j then (1 : ℝ) else 0) * (C.aOffCap : ℝ) ^ 2 := by
                  rw [Finset.sum_mul, Finset.sum_mul]
                  refine Finset.sum_congr rfl (fun p _ => ?_)
                  rw [Finset.mul_sum, Finset.sum_mul]
                  refine Finset.sum_congr rfl (fun q _ => by
                    by_cases hp : bkt p = i <;> by_cases hq : bkt q = j <;> simp [hp, hq] <;> ring)
            _ = _ := by rw [hm_sum i, hm_sum j]
        have h_bound :
            (natCount i.1 C.bktOf : ℝ) * (natCount j.1 C.bktOf : ℝ) * (C.aOffCap : ℝ) ^ 2 ≤
              (aOffSym C.aEffOffTri i.1 j.1 : ℝ) ^ 2 := by
          rcases Nat.lt_or_gt_of_ne (Fin.val_ne_of_ne hij) with hlt | hgt
          · rw [haEffOffSymm i.1 j.1]
            calc (natCount i.1 C.bktOf : ℝ) * (natCount j.1 C.bktOf : ℝ) * (C.aOffCap : ℝ) ^ 2
                = (natCount j.1 C.bktOf : ℝ) * (natCount i.1 C.bktOf : ℝ) * (C.aOffCap : ℝ) ^ 2 := by ring
              _ ≤ (aOffSym C.aEffOffTri j.1 i.1 : ℝ) ^ 2 := hinter_bkt j i hlt
          · exact hinter_bkt i j hgt
        exact h_cap.trans (h_card.le.trans h_bound)
      have h_sx :
          (∑ pq ∈ S2, (if bkt pq.1 = i ∧ bkt pq.2 = j then x pq.1 * x pq.2 else 0) ^ 2) =
            (y i * y j) ^ 2 := by
        rw [show (∑ pq ∈ S2, (if bkt pq.1 = i ∧ bkt pq.2 = j then x pq.1 * x pq.2 else 0) ^ 2) =
            ∑ p : Fin C.K, ∑ q : Fin C.K, (if bkt p = i ∧ bkt q = j then x p * x q else 0) ^ 2 from
          Finset.sum_product' (s := Finset.univ) (t := Finset.univ)
            (f := fun p q => (if bkt p = i ∧ bkt q = j then x p * x q else 0) ^ 2),
          mul_pow, hy_sq i, hy_sq j, Finset.sum_mul]
        refine Finset.sum_congr rfl (fun p _ => ?_)
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun q _ => by
          by_cases hp : bkt p = i <;> by_cases hq : bkt q = j <;> simp [hp, hq] <;> ring)
      have h_sqrt_a : Real.sqrt _ ≤ (aOffSym C.aEffOffTri i.1 j.1 : ℝ) :=
        Real.sqrt_le_iff.mpr ⟨haEffOff_nn i j, h_sa⟩
      have h_sqrt_x : Real.sqrt (∑ pq ∈ S2, (if bkt pq.1 = i ∧ bkt pq.2 = j then x pq.1 * x pq.2 else 0) ^ 2) =
          y i * y j := by
        rw [h_sx, Real.sqrt_sq (mul_nonneg (hy_nn i) (hy_nn j))]
      have h_num_le :
          (∑ p : Fin C.K, ∑ q : Fin C.K,
            if bkt p = i ∧ bkt q = j ∧ q ≠ p then (C.aOffCap : ℝ) * (x p * x q) else 0) ≤
          (aOffSym C.aEffOffTri i.1 j.1 : ℝ) * (y i * y j) := by
        have h_prod :
            (∑ p : Fin C.K, ∑ q : Fin C.K,
              if bkt p = i ∧ bkt q = j ∧ q ≠ p then (C.aOffCap : ℝ) * (x p * x q) else 0) =
            ∑ pq ∈ S2,
              (if bkt pq.1 = i ∧ bkt pq.2 = j ∧ pq.2 ≠ pq.1 then (C.aOffCap : ℝ) else 0) *
              (if bkt pq.1 = i ∧ bkt pq.2 = j then x pq.1 * x pq.2 else 0) := by
          rw [Finset.sum_product' (s := Finset.univ) (t := Finset.univ)
            (f := fun p q =>
              (if bkt p = i ∧ bkt q = j ∧ q ≠ p then (C.aOffCap : ℝ) else 0) *
              (if bkt p = i ∧ bkt q = j then x p * x q else 0))]
          refine Finset.sum_congr rfl (fun p _ => Finset.sum_congr rfl (fun q _ => by
            by_cases hp : bkt p = i <;> by_cases hq : bkt q = j <;> by_cases hqp : q ≠ p <;> simp [hp, hq, hqp] <;> ring))
        rw [h_prod]
        calc _ ≤ Real.sqrt _ * Real.sqrt _ := h_cs
          _ = Real.sqrt _ * (y i * y j) := by rw [h_sqrt_x]
          _ ≤ (aOffSym C.aEffOffTri i.1 j.1 : ℝ) * (y i * y j) :=
              mul_le_mul_of_nonneg_right h_sqrt_a (mul_nonneg (hy_nn i) (hy_nn j))
      have h_div := div_le_div_of_nonneg_right h_num_le hqA_pos.le
      have h_lhs_eq :
          (∑ p : Fin C.K, ∑ q : Fin C.K,
            if bkt p = i ∧ bkt q = j ∧ q ≠ p then ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q else 0) =
          (∑ p : Fin C.K, ∑ q : Fin C.K,
            if bkt p = i ∧ bkt q = j ∧ q ≠ p then (C.aOffCap : ℝ) * (x p * x q) else 0) / (C.qA : ℝ) := by
        rw [Finset.sum_div]; refine Finset.sum_congr rfl (fun p _ => ?_)
        rw [Finset.sum_div]; refine Finset.sum_congr rfl (fun q _ => by split_ifs <;> ring)
      rw [h_lhs_eq]
      exact h_div.trans_eq (by ring)
    exact add_le_add (Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun j hj => h_inter i j hj)))
      (Finset.sum_le_sum (fun i _ => h_intra i))
  have h_diag_pos_cmp :
      (∑ p : Fin C.K, ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) +
        ∑ i : Fin C.n, ((C.intraFrob.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2 ≤
      ∑ i : Fin C.n, ((C.aEffHi.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2 := by
    have h_l1 :
        (∑ p : Fin C.K, ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) =
        ∑ i : Fin C.n, ∑ p : Fin C.K,
          if bkt p = i then ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2 else 0 := by
      rw [Finset.sum_comm]; refine Finset.sum_congr rfl (fun p _ => ?_); simp [Finset.sum_ite_eq']
    have h_l2 :
        (∑ i : Fin C.n, ((C.intraFrob.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2) =
        ∑ i : Fin C.n, ∑ p : Fin C.K,
          if bkt p = i then ((C.intraFrob.getD i.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2 else 0 := by
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [hy_sq i, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun p _ => by split_ifs <;> ring)
    have h_r :
        (∑ i : Fin C.n, ((C.aEffHi.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2) =
        ∑ i : Fin C.n, ∑ p : Fin C.K,
          if bkt p = i then ((C.aEffHi.getD i.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2 else 0 := by
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [hy_sq i, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun p _ => by split_ifs <;> ring)
    rw [h_l1, h_l2, h_r, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum (fun i _ => ?_)
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_le_sum (fun p _ => ?_)
    by_cases hp : bkt p = i
    · rw [if_pos hp, if_pos hp, if_pos hp]
      have hbi : C.bktOf.getD p.1 0 = i.1 := by simpa [bkt, Fin.ext_iff] using hp
      have hd := (hdiag_bkt p).1
      rw [hbi] at hd
      have hdiv : ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) + ((C.intraFrob.getD i.1 0 : ℝ) / (C.qA : ℝ)) ≤
          ((C.aEffHi.getD i.1 0 : ℝ) / (C.qA : ℝ)) := by
        rw [← add_div]; exact div_le_div_of_nonneg_right hd hqA_pos.le
      nlinarith [sq_nonneg (x p), hdiv]
    · simp [hp]
  have h_diag_neg_cmp :
      -(∑ p : Fin C.K, ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) +
        ∑ i : Fin C.n, ((C.intraFrob.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2 ≤
      -(∑ i : Fin C.n, ((C.aEffLo.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2) := by
    have h_l1 :
        (∑ p : Fin C.K, ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) =
        ∑ i : Fin C.n, ∑ p : Fin C.K,
          if bkt p = i then ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2 else 0 := by
      rw [Finset.sum_comm]; refine Finset.sum_congr rfl (fun p _ => ?_); simp [Finset.sum_ite_eq']
    have h_l2 :
        (∑ i : Fin C.n, ((C.intraFrob.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2) =
        ∑ i : Fin C.n, ∑ p : Fin C.K,
          if bkt p = i then ((C.intraFrob.getD i.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2 else 0 := by
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [hy_sq i, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun p _ => by split_ifs <;> ring)
    have h_r :
        (∑ i : Fin C.n, ((C.aEffLo.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2) =
        ∑ i : Fin C.n, ∑ p : Fin C.K,
          if bkt p = i then ((C.aEffLo.getD i.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2 else 0 := by
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [hy_sq i, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun p _ => by split_ifs <;> ring)
    have h_neg :
        (∑ i : Fin C.n, ((C.aEffLo.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2) ≤
        (∑ p : Fin C.K, ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) -
          ∑ i : Fin C.n, ((C.intraFrob.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2 := by
      rw [h_l1, h_l2, h_r, ← Finset.sum_sub_distrib]
      refine Finset.sum_le_sum (fun i _ => ?_)
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_le_sum (fun p _ => ?_)
      by_cases hp : bkt p = i
      · rw [if_pos hp, if_pos hp, if_pos hp]
        have hbi : C.bktOf.getD p.1 0 = i.1 := by simpa [bkt, Fin.ext_iff] using hp
        have hd := (hdiag_bkt p).2
        rw [hbi] at hd
        have hdiv : ((C.aEffLo.getD i.1 0 : ℝ) / (C.qA : ℝ)) ≤
            ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) - ((C.intraFrob.getD i.1 0 : ℝ) / (C.qA : ℝ)) := by
          rw [← sub_div]; exact div_le_div_of_nonneg_right hd hqA_pos.le
        nlinarith [sq_nonneg (x p), hdiv]
      · simp [hp]
    linarith
  have h_b_gap :
      (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 / (μ - d_rem) ≤
        (∑ i : Fin C.n, ((C.bEff.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap := by
    have h_num_nn : 0 ≤ ∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p :=
      Finset.sum_nonneg (fun p _ => mul_nonneg (div_nonneg (hbHi_nn p) hqA_pos.le) (hx_nn p))
    have h_sq_le : (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 ≤
        (∑ i : Fin C.n, ((C.bEff.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 :=
      pow_le_pow_left₀ h_num_nn h_b_le 2
    calc (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 / (μ - d_rem)
        ≤ (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 / gap :=
          div_le_div_of_nonneg_left (sq_nonneg _) hgap_pos hgap_le
      _ ≤ (∑ i : Fin C.n, ((C.bEff.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap :=
          div_le_div_of_nonneg_right h_sq_le hgap_pos.le
  have hpos_eff := h_s_pos_nn y hy_nn
  rw [h_s_form true y] at hpos_eff
  have hneg_eff := h_s_neg_nn y hy_nn
  rw [h_s_form false y] at hneg_eff
  simp only [eq_self_iff_true, ↓reduceIte, Bool.false_eq_true] at hpos_eff hneg_eff
  refine ⟨?_, ?_⟩
  · have h_qp : qPos ≤
        (∑ i : Fin C.n, ((C.aEffHi.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2) +
        (∑ i : Fin C.n, ∑ j ∈ Finset.univ.erase i, ((aOffSym C.aEffOffTri i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j) := by
      linarith [hq_pos, h_off_expand, h_diag_pos_cmp]
    have h_pb :
        ((∑ i : Fin C.n, ((C.aEffHi.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2) +
          (∑ i : Fin C.n, ∑ j ∈ Finset.univ.erase i, ((aOffSym C.aEffOffTri i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j)) +
          (∑ i : Fin C.n, ((C.bEff.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap ≤
        μ * ∑ i : Fin C.n, y i ^ 2 := by
      linarith [hpos_eff]
    calc qPos + (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 / (μ - d_rem)
        ≤ _ := add_le_add h_qp h_b_gap
      _ ≤ μ * ∑ i : Fin C.n, y i ^ 2 := h_pb
      _ = μ * ∑ p : Fin C.K, x p ^ 2 := by rw [h_norm_eq]
  · have h_qn : qNeg ≤
        -(∑ i : Fin C.n, ((C.aEffLo.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2) +
        (∑ i : Fin C.n, ∑ j ∈ Finset.univ.erase i, ((aOffSym C.aEffOffTri i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j) := by
      linarith [hq_neg, h_off_expand, h_diag_neg_cmp]
    have h_nb :
        (-(∑ i : Fin C.n, ((C.aEffLo.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2) +
          (∑ i : Fin C.n, ∑ j ∈ Finset.univ.erase i, ((aOffSym C.aEffOffTri i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j)) +
          (∑ i : Fin C.n, ((C.bEff.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap ≤
        μ * ∑ i : Fin C.n, y i ^ 2 := by
      linarith [hneg_eff]
    calc qNeg + (∑ p : Fin C.K, ((C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p) ^ 2 / (μ - d_rem)
        ≤ _ := add_le_add h_qn h_b_gap
      _ ≤ μ * ∑ i : Fin C.n, y i ^ 2 := h_nb
      _ = μ * ∑ p : Fin C.K, x p ^ 2 := by rw [h_norm_eq]

/-- **Bucket-Compressed Bridge Theorem**: Any `ArrowSchurBucketCert` passing
`checkArrowSchurBucketCert C = true` (by `decide`) proves
`SeesawReduction.strict_contraction_of_multichannel_arrow_seesaw`, yielding `‖T‖ < 1`. -/
theorem int_ldl_bucket_arrow_schur_implies_strict_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (C : ArrowSchurBucketCert) (T P : H →L[ℂ] H)
    (u : Fin C.K → H) (c : H → Fin C.K → ℂ)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P)
    (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin C.K, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin C.K, ‖c z p‖ ^ 2)
    {d_cusp d_smooth : ℝ}
    (hc_nn : 0 ≤ d_cusp) (hs_nn : 0 ≤ d_smooth)
    (hd_ub : d_cusp + d_smooth ≤ (C.dNum : ℝ) / (C.dDen : ℝ))
    (hChannel : ∀ p : Fin C.K, ‖(1 - P) (T (u p))‖ ≤ (C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ))
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hADiagLo : ∀ p : Fin C.K, ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) ≤ (⟪T (u p), u p⟫_ℂ).re)
    (hADiagHi : ∀ p : Fin C.K, (⟪T (u p), u p⟫_ℂ).re ≤ ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)))
    (hAOff : ∀ p q : Fin C.K, p ≠ q →
      ‖⟪T (u p), u q⟫_ℂ‖ ≤ (C.aOffCap : ℝ) / (C.qA : ℝ))
    (hchk : checkArrowSchurBucketCert C = true) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ := by
  simp only [checkArrowSchurBucketCert, Bool.and_eq_true] at hchk
  rcases hchk with ⟨⟨⟨⟨⟨⟨⟨hMeta, hDiag⟩, hBSum⟩, hFrob⟩, hPosDef⟩, hPosDom⟩, hNegDef⟩, hNegDom⟩
  simp only [checkBktMeta, Bool.and_eq_true] at hMeta
  rcases hMeta with ⟨⟨hMetaS, hMetaV⟩, hMetaE⟩
  simp only [checkBktScalars, Bool.and_eq_true] at hMetaS
  rcases hMetaS with ⟨⟨⟨⟨⟨⟨⟨⟨hK_n_dec, hqA⟩, hmuDen⟩, hmuNum⟩, hdDen⟩,
    hgapNum⟩, hgapDen⟩, hd_gap_mu⟩, _haOffCap⟩
  simp only [checkBktVecs, Bool.and_eq_true, beq_iff_eq, fastListLen_eq, fastListAll_eq,
    List.all_eq_true] at hMetaV
  rcases hMetaV with ⟨⟨⟨⟨⟨hbktLen, hbktMem⟩, haLoLen⟩, haHiLen⟩, hbLen⟩, hb_list_nn⟩
  simp only [checkBktEffMeta, Bool.and_eq_true, beq_iff_eq, fastListLen_eq, fastListAll_eq,
    List.all_eq_true] at hMetaE
  rcases hMetaE with ⟨⟨⟨⟨⟨⟨⟨⟨hbEffLen, hbEff_nn⟩, hintraLen⟩, hintra_list_nn⟩, haEffLoLen⟩,
    haEffHiLen⟩, haEffOffLen⟩, haEffOffTriLen⟩, haEffOff_list_nn⟩
  have hK_n : 0 < C.K ∧ 0 < C.n := of_decide_eq_true hK_n_dec
  unfold checkBktDiag at hDiag
  simp only [checkBktBSum, fastListAll_eq, List.all_eq_true, List.mem_range] at hBSum
  simp only [checkBktFrob, Bool.and_eq_true, fastListAll_eq, List.all_eq_true, List.mem_range] at hFrob
  rcases hFrob with ⟨hintraChk, hinterChk⟩
  simp only [checkBktPosDef, Bool.and_eq_true, beq_iff_eq, fastListAll_eq, List.all_eq_true] at hPosDef
  rcases hPosDef with ⟨⟨⟨⟨⟨hwPosLen, hwPos_gt⟩, hdenPosNum⟩, hdenPosDen⟩, hmPosLen⟩, hPosLDL⟩
  simp only [checkBktNegDef, Bool.and_eq_true, beq_iff_eq, fastListAll_eq, List.all_eq_true] at hNegDef
  rcases hNegDef with ⟨⟨⟨⟨⟨hwNegLen, hwNeg_gt⟩, hdenNegNum⟩, hdenNegDen⟩, hmNegLen⟩, hNegLDL⟩
  unfold checkBktPosDom at hPosDom
  unfold checkBktNegDom at hNegDom
  dsimp only at hPosDom hNegDom
  have hdiagChk : checkBktDiagRows C.intraFrob C.aEffLo C.aEffHi C.bktOf C.aDiagLo C.aDiagHi = true := by
    rwa [checkBktDiagRows4_eq C.intraFrob C.aEffLo C.aEffHi C.bktOf C.aDiagLo C.aDiagHi
      (by omega) (by omega)] at hDiag
  have hqA_pos : (0 : ℝ) < (C.qA : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 C.qA).mp hqA
  have hmuDen_pos : (0 : ℝ) < (C.muDen : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 C.muDen).mp hmuDen
  have hdDen_pos : (0 : ℝ) < (C.dDen : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 C.dDen).mp hdDen
  have hgapNum_pos : (0 : ℝ) < (C.gapNum : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 C.gapNum).mp hgapNum
  have hgapDen_pos : (0 : ℝ) < (C.gapDen : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 C.gapDen).mp hgapDen
  have hmu_lt1 : (C.muNum : ℝ) / (C.muDen : ℝ) < 1 := by
    have hlt : (C.muNum : ℝ) < (C.muDen : ℝ) := by exact_mod_cast (intLtBool_eq_true _ _).mp hmuNum
    exact (div_lt_one hmuDen_pos).mpr hlt
  have hd_gap_le_mu :
      (C.dNum : ℝ) / (C.dDen : ℝ) + (C.gapNum : ℝ) / (C.gapDen : ℝ) ≤ (C.muNum : ℝ) / (C.muDen : ℝ) := by
    have hi : ((C.dNum * C.gapDen * C.muDen + C.gapNum * C.dDen * C.muDen : Int) : ℝ) ≤
        ((C.muNum * C.dDen * C.gapDen : Int) : ℝ) :=
      by exact_mod_cast (intLeBool_eq_true _ _).mp hd_gap_mu
    push_cast at hi
    rw [div_add_div _ _ hdDen_pos.ne' hgapDen_pos.ne', div_le_div_iff₀ (by positivity) hmuDen_pos]
    linarith
  set μ : ℝ := (C.muNum : ℝ) / (C.muDen : ℝ)
  set gap : ℝ := (C.gapNum : ℝ) / (C.gapDen : ℝ)
  have hgap_pos : 0 < gap := div_pos hgapNum_pos hgapDen_pos
  have hd_lt_mu : d_cusp + d_smooth < μ := by linarith
  have hgap_le : gap ≤ μ - (d_cusp + d_smooth) := by linarith
  let b : Fin C.K → ℝ := fun p => (C.bHi.getD p.1 0 : ℝ) / (C.qA : ℝ)
  have hbHi_nn : ∀ p : Fin C.K, 0 ≤ (C.bHi.getD p.1 0 : ℝ) := fun p => by
    have hp : p.1 < C.bHi.length := by omega
    have hmem : C.bHi.getD p.1 0 ∈ C.bHi := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hp]; simp
    exact_mod_cast (intLeBool_eq_true 0 _).mp (hb_list_nn _ hmem)
  have hb_nonneg : ∀ p : Fin C.K, 0 ≤ b p := fun p => div_nonneg (hbHi_nn p) hqA_pos.le
  have hbEff_nnR : ∀ i : Fin C.n, 0 ≤ (C.bEff.getD i.1 0 : ℝ) := fun i => by
    have hi : i.1 < C.bEff.length := by omega
    have hmem : C.bEff.getD i.1 0 ∈ C.bEff := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]; simp
    exact_mod_cast (intLeBool_eq_true 0 _).mp (hbEff_nn _ hmem)
  have hintra_nnR : ∀ i : Fin C.n, 0 ≤ (C.intraFrob.getD i.1 0 : ℝ) := fun i => by
    have hi : i.1 < C.intraFrob.length := by omega
    have hmem : C.intraFrob.getD i.1 0 ∈ C.intraFrob := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]; simp
    exact_mod_cast (intLeBool_eq_true 0 _).mp (hintra_list_nn _ hmem)
  have hbktBound : ∀ p : Fin C.K, C.bktOf.getD p.1 0 < C.n := fun p => by
    have hp : p.1 < C.bktOf.length := by omega
    have hmem : C.bktOf.getD p.1 0 ∈ C.bktOf := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hp]; simp
    exact (natLtBool_eq_true _ C.n).mp (hbktMem _ hmem)
  have haEffOffRowLen_spec : ∀ i < C.aEffOffTri.length, (C.aEffOffTri.getD i []).length = i := fun i hi =>
    by simpa using checkTriLengths_length haEffOffTriLen hi
  have haEffOff_nn : ∀ i j : Fin C.n, (0 : ℝ) ≤ (aOffSym C.aEffOffTri i.1 j.1 : ℝ) := by
    intro i j
    rcases lt_trichotomy j.1 i.1 with hlt | heq | hgt
    · have hi : i.1 < C.aEffOffTri.length := by omega
      have hj : j.1 < (C.aEffOffTri.getD i.1 []).length := by rw [haEffOffRowLen_spec i.1 hi]; exact hlt
      simp only [aOffSym, hlt, ↓reduceIte]
      exact_mod_cast (intLeBool_eq_true 0 _).mp (tri_all_getD C.aEffOffTri haEffOff_list_nn hi hj)
    · simp [aOffSym, heq]
    · have hj : j.1 < C.aEffOffTri.length := by omega
      have hi : i.1 < (C.aEffOffTri.getD j.1 []).length := by rw [haEffOffRowLen_spec j.1 hj]; exact hgt
      have hnlt : ¬ j.1 < i.1 := by omega
      simp only [aOffSym, hnlt, hgt, ↓reduceIte]
      exact_mod_cast (intLeBool_eq_true 0 _).mp (tri_all_getD C.aEffOffTri haEffOff_list_nn hj hi)
  have hdiag_bkt : ∀ p : Fin C.K,
      let b := C.bktOf.getD p.1 0
      (C.aDiagHi.getD p.1 0 : ℝ) + (C.intraFrob.getD b 0 : ℝ) ≤ (C.aEffHi.getD b 0 : ℝ) ∧
      (C.aEffLo.getD b 0 : ℝ) ≤ (C.aDiagLo.getD p.1 0 : ℝ) - (C.intraFrob.getD b 0 : ℝ) := by
    intro p
    let p' : Fin C.bktOf.length := ⟨p.1, by omega⟩
    have hd := checkBktDiagRows_spec C.intraFrob C.aEffLo C.aEffHi C.bktOf C.aDiagLo C.aDiagHi hdiagChk p'
    exact ⟨by exact_mod_cast hd.1, by exact_mod_cast hd.2⟩
  have hb_bkt : ∀ i : Fin C.n,
      (∑ p : Fin C.K, if C.bktOf.getD p.1 0 = i.1 then (C.bHi.getD p.1 0 : ℝ) ^ 2 else 0) ≤
        (C.bEff.getD i.1 0 : ℝ) ^ 2 := by
    intro i
    have hchk_i := (intLeBool_eq_true _ _).mp (hBSum i.1 i.2)
    have hr : (sumBktBSq4 i.1 C.bktOf C.bHi : ℝ) ≤ ((C.bEff.getD i.1 0 * C.bEff.getD i.1 0 : Int) : ℝ) := by
      exact_mod_cast hchk_i
    rw [sumBktBSq4_eq i.1 C.bktOf C.bHi (by omega), sumBktBSq_eq_sum i.1 C.bktOf C.bHi (by omega)] at hr
    push_cast at hr
    let e := Fin.castOrderIso hbktLen.symm |>.toEquiv
    rw [(Equiv.sum_comp e (fun p : Fin C.bktOf.length =>
      if C.bktOf.getD p.1 0 = i.1 then (C.bHi.getD p.1 0 : ℝ) ^ 2 else 0)).symm] at hr
    simpa [e, sq] using hr
  have hintra_bkt : ∀ i : Fin C.n,
      (natCount i.1 C.bktOf : ℝ) * ((natCount i.1 C.bktOf : ℝ) - 1) * (C.aOffCap : ℝ) ^ 2 ≤
        (C.intraFrob.getD i.1 0 : ℝ) ^ 2 := by
    intro i
    have hi := (intLeBool_eq_true _ _).mp (hintraChk i.1 i.2)
    have hcnt : ((List.range C.n).map (fun j => natCount4 j C.bktOf)).getD i.1 0 = natCount i.1 C.bktOf := by
      rw [map_getD (fun j => natCount4 j C.bktOf) 0 0 (List.range C.n) i.1 (by simp [i.2])]
      have hrg : (List.range C.n).getD i.1 0 = i.1 := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_range i.2]; rfl
      rw [hrg, natCount4_eq]
    rw [hcnt] at hi
    have hr : ((Int.ofNat (natCount i.1 C.bktOf) * (Int.ofNat (natCount i.1 C.bktOf) - 1) * C.aOffCap * C.aOffCap : Int) : ℝ) ≤
        ((C.intraFrob.getD i.1 0 * C.intraFrob.getD i.1 0 : Int) : ℝ) := by exact_mod_cast hi
    push_cast at hr
    linarith [show (natCount i.1 C.bktOf : ℝ) * ((natCount i.1 C.bktOf : ℝ) - 1) * (C.aOffCap : ℝ) ^ 2 =
      ↑(Int.ofNat (natCount i.1 C.bktOf)) * (↑(Int.ofNat (natCount i.1 C.bktOf)) - 1) *
        (C.aOffCap : ℝ) * (C.aOffCap : ℝ) by norm_num; ring,
      show (C.intraFrob.getD i.1 0 : ℝ) ^ 2 = (C.intraFrob.getD i.1 0 : ℝ) * (C.intraFrob.getD i.1 0 : ℝ) by ring]
  have hinter_bkt : ∀ i j : Fin C.n, j.1 < i.1 →
      (natCount i.1 C.bktOf : ℝ) * (natCount j.1 C.bktOf : ℝ) * (C.aOffCap : ℝ) ^ 2 ≤
        (aOffSym C.aEffOffTri i.1 j.1 : ℝ) ^ 2 := by
    intro i j hji
    have hij := (intLeBool_eq_true _ _).mp (hinterChk i.1 i.2 j.1 hji)
    have hci : ((List.range C.n).map (fun k => natCount4 k C.bktOf)).getD i.1 0 = natCount i.1 C.bktOf := by
      rw [map_getD (fun k => natCount4 k C.bktOf) 0 0 (List.range C.n) i.1 (by simp [i.2])]
      have hrg : (List.range C.n).getD i.1 0 = i.1 := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_range i.2]; rfl
      rw [hrg, natCount4_eq]
    have hcj : ((List.range C.n).map (fun k => natCount4 k C.bktOf)).getD j.1 0 = natCount j.1 C.bktOf := by
      rw [map_getD (fun k => natCount4 k C.bktOf) 0 0 (List.range C.n) j.1 (by simp [j.2])]
      have hrg : (List.range C.n).getD j.1 0 = j.1 := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_range j.2]; rfl
      rw [hrg, natCount4_eq]
    rw [hci, hcj] at hij
    have hr : ((Int.ofNat (natCount i.1 C.bktOf) * Int.ofNat (natCount j.1 C.bktOf) * C.aOffCap * C.aOffCap : Int) : ℝ) ≤
        (((C.aEffOffTri.getD i.1 []).getD j.1 0 * (C.aEffOffTri.getD i.1 []).getD j.1 0 : Int) : ℝ) := by
      exact_mod_cast hij
    push_cast at hr
    have hsym : aOffSym C.aEffOffTri i.1 j.1 = (C.aEffOffTri.getD i.1 []).getD j.1 0 := by simp [aOffSym, hji]
    rw [hsym]
    linarith [show (natCount i.1 C.bktOf : ℝ) * (natCount j.1 C.bktOf : ℝ) * (C.aOffCap : ℝ) ^ 2 =
      ↑(Int.ofNat (natCount i.1 C.bktOf)) * ↑(Int.ofNat (natCount j.1 C.bktOf)) *
        (C.aOffCap : ℝ) * (C.aOffCap : ℝ) by norm_num; ring,
      show ((C.aEffOffTri.getD i.1 []).getD j.1 0 : ℝ) ^ 2 =
        ((C.aEffOffTri.getD i.1 []).getD j.1 0 : ℝ) * ((C.aEffOffTri.getD i.1 []).getD j.1 0 : ℝ) by ring]
  have hwPos_pos : ∀ i : Fin C.n, (0 : ℝ) < (C.wPos.getD i.1 0 : ℝ) := fun i => by
    have hi : i.1 < C.wPos.length := by omega
    have hmem : C.wPos.getD i.1 0 ∈ C.wPos := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]; simp
    exact_mod_cast (intLtBool_eq_true 0 _).mp (hwPos_gt _ hmem)
  have hwNeg_pos : ∀ i : Fin C.n, (0 : ℝ) < (C.wNeg.getD i.1 0 : ℝ) := fun i => by
    have hi : i.1 < C.wNeg.length := by omega
    have hmem : C.wNeg.getD i.1 0 ∈ C.wNeg := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]; simp
    exact_mod_cast (intLtBool_eq_true 0 _).mp (hwNeg_gt _ hmem)
  have hdenPosN_pos : (0 : ℝ) < (C.denPosNum : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 _).mp hdenPosNum
  have hdenPosD_pos : (0 : ℝ) < (C.denPosDen : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 _).mp hdenPosDen
  have hdenNegN_pos : (0 : ℝ) < (C.denNegNum : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 _).mp hdenNegNum
  have hdenNegD_pos : (0 : ℝ) < (C.denNegDen : ℝ) := by exact_mod_cast (intLtBool_eq_true 0 _).mp hdenNegDen
  have hMpos_psd := int_ldl_certificate_implies_posSemidef hPosLDL hmPosLen
  have hMneg_psd := int_ldl_certificate_implies_posSemidef hNegLDL hmNegLen
  set D_S : Int := C.muDen * C.qA * C.qA * C.gapNum
  have hDS_pos : (0 : ℝ) < (D_S : ℝ) := by dsimp [D_S]; push_cast; positivity
  have h_tri_len_pos : ∀ k < C.mPosTri.length, (C.mPosTri.getD k []).length = k + 1 := by
    have hchkL := hPosLDL
    unfold checkIntLDLPosDef at hchkL; simp only [Bool.and_eq_true] at hchkL
    intro k hk; have := checkTriLengths_length hchkL.1.1.2 hk; omega
  have h_tri_len_neg : ∀ k < C.mNegTri.length, (C.mNegTri.getD k []).length = k + 1 := by
    have hchkL := hNegLDL
    unfold checkIntLDLPosDef at hchkL; simp only [Bool.and_eq_true] at hchkL
    intro k hk; have := checkTriLengths_length hchkL.1.1.2 hk; omega
  have h_dom_pos : ∀ i j : Fin C.n,
      (symTriGet C.mPosTri i.1 j.1 : ℝ) ≤
        ((C.denPosNum : ℝ) / (C.denPosDen : ℝ)) *
          (C.wPos.getD i.1 0 : ℝ) * (C.wPos.getD j.1 0 : ℝ) *
            ((C.sNum true i.1 j.1 : ℝ) / (D_S : ℝ)) := by
    have hspec := checkBucketDomRows_spec C true C.wPos C.denPosNum C.denPosDen D_S 0 C.mPosTri hPosDom
    intro i j
    by_cases hij : j.1 ≤ i.1
    · have hi_m : i.1 < C.mPosTri.length := by omega
      have hj_m : j.1 < (C.mPosTri.getD i.1 []).length := by rw [h_tri_len_pos i.1 hi_m]; omega
      have h_le := hspec i.1 hi_m j.1 hj_m
      simp only [Nat.zero_add] at h_le
      have h_leR : (symTriGet C.mPosTri i.1 j.1 : ℝ) * (D_S : ℝ) * (C.denPosDen : ℝ) ≤
          (C.denPosNum : ℝ) * (C.wPos.getD i.1 0 : ℝ) * (C.wPos.getD j.1 0 : ℝ) *
            (C.sNum true i.1 j.1 : ℝ) := by
        have : symTriGet C.mPosTri i.1 j.1 = (C.mPosTri.getD i.1 []).getD j.1 0 := by simp [symTriGet, hij]
        rw [this]; exact_mod_cast h_le
      have h1 : (symTriGet C.mPosTri i.1 j.1 : ℝ) ≤
          ((C.denPosNum : ℝ) * (C.wPos.getD i.1 0 : ℝ) * (C.wPos.getD j.1 0 : ℝ) *
            (C.sNum true i.1 j.1 : ℝ)) / ((D_S : ℝ) * (C.denPosDen : ℝ)) := by
        rw [le_div_iff₀ (mul_pos hDS_pos hdenPosD_pos)]; linarith
      refine h1.trans_eq ?_; field_simp [hDS_pos.ne', hdenPosD_pos.ne']
    · have hji : i.1 ≤ j.1 := Nat.le_of_lt (Nat.lt_of_not_ge hij)
      have hj_m : j.1 < C.mPosTri.length := by omega
      have hi_m : i.1 < (C.mPosTri.getD j.1 []).length := by rw [h_tri_len_pos j.1 hj_m]; omega
      have h_le := hspec j.1 hj_m i.1 hi_m
      simp only [Nat.zero_add] at h_le
      have h_snum_symm : C.sNum true i.1 j.1 = C.sNum true j.1 i.1 := by
        have hij_ne : i.1 ≠ j.1 := fun h => hij (by omega)
        dsimp [ArrowSchurBucketCert.sNum]
        rw [beq_false_of_ne hij_ne, beq_false_of_ne hij_ne.symm, aOffSym_symm C.aEffOffTri i.1 j.1]
        simp only [Bool.false_eq_true, ↓reduceIte]; ring
      rw [symTriGet_symm, h_snum_symm]
      have h_leR : (symTriGet C.mPosTri j.1 i.1 : ℝ) * (D_S : ℝ) * (C.denPosDen : ℝ) ≤
          (C.denPosNum : ℝ) * (C.wPos.getD j.1 0 : ℝ) * (C.wPos.getD i.1 0 : ℝ) *
            (C.sNum true j.1 i.1 : ℝ) := by
        have : symTriGet C.mPosTri j.1 i.1 = (C.mPosTri.getD j.1 []).getD i.1 0 := by simp [symTriGet, hji]
        rw [this]; exact_mod_cast h_le
      have h1 : (symTriGet C.mPosTri j.1 i.1 : ℝ) ≤
          ((C.denPosNum : ℝ) * (C.wPos.getD j.1 0 : ℝ) * (C.wPos.getD i.1 0 : ℝ) *
            (C.sNum true j.1 i.1 : ℝ)) / ((D_S : ℝ) * (C.denPosDen : ℝ)) := by
        rw [le_div_iff₀ (mul_pos hDS_pos hdenPosD_pos)]; linarith
      refine h1.trans_eq ?_; field_simp [hDS_pos.ne', hdenPosD_pos.ne']
  have h_dom_neg : ∀ i j : Fin C.n,
      (symTriGet C.mNegTri i.1 j.1 : ℝ) ≤
        ((C.denNegNum : ℝ) / (C.denNegDen : ℝ)) *
          (C.wNeg.getD i.1 0 : ℝ) * (C.wNeg.getD j.1 0 : ℝ) *
            ((C.sNum false i.1 j.1 : ℝ) / (D_S : ℝ)) := by
    have hspec := checkBucketDomRows_spec C false C.wNeg C.denNegNum C.denNegDen D_S 0 C.mNegTri hNegDom
    intro i j
    by_cases hij : j.1 ≤ i.1
    · have hi_m : i.1 < C.mNegTri.length := by omega
      have hj_m : j.1 < (C.mNegTri.getD i.1 []).length := by rw [h_tri_len_neg i.1 hi_m]; omega
      have h_le := hspec i.1 hi_m j.1 hj_m
      simp only [Nat.zero_add] at h_le
      have h_leR : (symTriGet C.mNegTri i.1 j.1 : ℝ) * (D_S : ℝ) * (C.denNegDen : ℝ) ≤
          (C.denNegNum : ℝ) * (C.wNeg.getD i.1 0 : ℝ) * (C.wNeg.getD j.1 0 : ℝ) *
            (C.sNum false i.1 j.1 : ℝ) := by
        have : symTriGet C.mNegTri i.1 j.1 = (C.mNegTri.getD i.1 []).getD j.1 0 := by simp [symTriGet, hij]
        rw [this]; exact_mod_cast h_le
      have h1 : (symTriGet C.mNegTri i.1 j.1 : ℝ) ≤
          ((C.denNegNum : ℝ) * (C.wNeg.getD i.1 0 : ℝ) * (C.wNeg.getD j.1 0 : ℝ) *
            (C.sNum false i.1 j.1 : ℝ)) / ((D_S : ℝ) * (C.denNegDen : ℝ)) := by
        rw [le_div_iff₀ (mul_pos hDS_pos hdenNegD_pos)]; linarith
      refine h1.trans_eq ?_; field_simp [hDS_pos.ne', hdenNegD_pos.ne']
    · have hji : i.1 ≤ j.1 := Nat.le_of_lt (Nat.lt_of_not_ge hij)
      have hj_m : j.1 < C.mNegTri.length := by omega
      have hi_m : i.1 < (C.mNegTri.getD j.1 []).length := by rw [h_tri_len_neg j.1 hj_m]; omega
      have h_le := hspec j.1 hj_m i.1 hi_m
      simp only [Nat.zero_add] at h_le
      have h_snum_symm : C.sNum false i.1 j.1 = C.sNum false j.1 i.1 := by
        have hij_ne : i.1 ≠ j.1 := fun h => hij (by omega)
        dsimp [ArrowSchurBucketCert.sNum]
        rw [beq_false_of_ne hij_ne, beq_false_of_ne hij_ne.symm, aOffSym_symm C.aEffOffTri i.1 j.1]
        simp only [Bool.false_eq_true, ↓reduceIte]; ring
      rw [symTriGet_symm, h_snum_symm]
      have h_leR : (symTriGet C.mNegTri j.1 i.1 : ℝ) * (D_S : ℝ) * (C.denNegDen : ℝ) ≤
          (C.denNegNum : ℝ) * (C.wNeg.getD j.1 0 : ℝ) * (C.wNeg.getD i.1 0 : ℝ) *
            (C.sNum false j.1 i.1 : ℝ) := by
        have : symTriGet C.mNegTri j.1 i.1 = (C.mNegTri.getD j.1 []).getD i.1 0 := by simp [symTriGet, hji]
        rw [this]; exact_mod_cast h_le
      have h1 : (symTriGet C.mNegTri j.1 i.1 : ℝ) ≤
          ((C.denNegNum : ℝ) * (C.wNeg.getD j.1 0 : ℝ) * (C.wNeg.getD i.1 0 : ℝ) *
            (C.sNum false j.1 i.1 : ℝ)) / ((D_S : ℝ) * (C.denNegDen : ℝ)) := by
        rw [le_div_iff₀ (mul_pos hDS_pos hdenNegD_pos)]; linarith
      refine h1.trans_eq ?_; field_simp [hDS_pos.ne', hdenNegD_pos.ne']
  have h_s_form : ∀ (isPos : Bool) (y : Fin C.n → ℝ),
      (∑ i : Fin C.n, ∑ j : Fin C.n, ((C.sNum isPos i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j) =
      μ * (∑ i : Fin C.n, y i ^ 2) -
        (if isPos then
          (∑ i : Fin C.n, ((C.aEffHi.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2)
         else
          -(∑ i : Fin C.n, ((C.aEffLo.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2)) -
        (∑ i : Fin C.n, ∑ j ∈ Finset.univ.erase i, ((aOffSym C.aEffOffTri i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j) -
        (∑ i : Fin C.n, ((C.bEff.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap := by
    intro isPos y
    have h_entry : ∀ i j : Fin C.n,
        ((C.sNum isPos i.1 j.1 : ℝ) / (D_S : ℝ)) =
        (if i = j then
          μ - (if isPos then ((C.aEffHi.getD i.1 0 : ℝ) / (C.qA : ℝ))
               else -((C.aEffLo.getD i.1 0 : ℝ) / (C.qA : ℝ)))
         else
          -((aOffSym C.aEffOffTri i.1 j.1 : ℝ) / (C.qA : ℝ))) -
        (((C.bEff.getD i.1 0 : ℝ) / (C.qA : ℝ)) * ((C.bEff.getD j.1 0 : ℝ) / (C.qA : ℝ))) / gap := by
      intro i j
      dsimp [ArrowSchurBucketCert.sNum, D_S, μ, gap]
      by_cases hij : i = j
      · subst hij
        cases isPos <;> simp <;>
          field_simp [hmuDen_pos.ne', hqA_pos.ne', hgapNum_pos.ne', hgapDen_pos.ne'] <;> ring
      · have hij_nat : i.1 ≠ j.1 := Fin.val_ne_of_ne hij
        cases isPos <;> simp [hij, hij_nat] <;>
          field_simp [hmuDen_pos.ne', hqA_pos.ne', hgapNum_pos.ne', hgapDen_pos.ne'] <;> ring
    simp_rw [h_entry, sub_mul, Finset.sum_sub_distrib]
    have h_b_sq :
        (∑ i : Fin C.n, ∑ j : Fin C.n,
          (((C.bEff.getD i.1 0 : ℝ) / (C.qA : ℝ)) * ((C.bEff.getD j.1 0 : ℝ) / (C.qA : ℝ))) / gap * y i * y j) =
        (∑ i : Fin C.n, ((C.bEff.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i) ^ 2 / gap := by
      rw [sq, Finset.sum_mul, Finset.sum_div]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [Finset.mul_sum, Finset.sum_div]
      refine Finset.sum_congr rfl (fun j _ => by ring)
    have h_diag_off :
        (∑ i : Fin C.n, ∑ j : Fin C.n,
          (if i = j then
            μ - (if isPos then ((C.aEffHi.getD i.1 0 : ℝ) / (C.qA : ℝ))
                 else -((C.aEffLo.getD i.1 0 : ℝ) / (C.qA : ℝ)))
           else
            -((aOffSym C.aEffOffTri i.1 j.1 : ℝ) / (C.qA : ℝ))) * y i * y j) =
        μ * (∑ i : Fin C.n, y i ^ 2) -
          (if isPos then
            (∑ i : Fin C.n, ((C.aEffHi.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2)
           else
            -(∑ i : Fin C.n, ((C.aEffLo.getD i.1 0 : ℝ) / (C.qA : ℝ)) * y i ^ 2)) -
          (∑ i : Fin C.n, ∑ j ∈ Finset.univ.erase i, ((aOffSym C.aEffOffTri i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j) := by
      have h_split : ∀ i : Fin C.n,
          (∑ j : Fin C.n,
            (if i = j then
              μ - (if isPos then ((C.aEffHi.getD i.1 0 : ℝ) / (C.qA : ℝ))
                   else -((C.aEffLo.getD i.1 0 : ℝ) / (C.qA : ℝ)))
             else
              -((aOffSym C.aEffOffTri i.1 j.1 : ℝ) / (C.qA : ℝ))) * y i * y j) =
          (μ - (if isPos then ((C.aEffHi.getD i.1 0 : ℝ) / (C.qA : ℝ))
                else -((C.aEffLo.getD i.1 0 : ℝ) / (C.qA : ℝ)))) * y i ^ 2 -
            ∑ j ∈ Finset.univ.erase i, ((aOffSym C.aEffOffTri i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j := by
        intro i
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
        have h_erase :
            (∑ j ∈ Finset.univ.erase i,
              (if i = j then
                μ - (if isPos then ((C.aEffHi.getD i.1 0 : ℝ) / (C.qA : ℝ))
                     else -((C.aEffLo.getD i.1 0 : ℝ) / (C.qA : ℝ)))
               else
                -((aOffSym C.aEffOffTri i.1 j.1 : ℝ) / (C.qA : ℝ))) * y i * y j) =
            -∑ j ∈ Finset.univ.erase i, ((aOffSym C.aEffOffTri i.1 j.1 : ℝ) / (C.qA : ℝ)) * y i * y j := by
          rw [← Finset.sum_neg_distrib]
          refine Finset.sum_congr rfl (fun j hj => ?_)
          have hij : i ≠ j := (Finset.mem_erase.mp hj).1.symm
          simp [hij]
        rw [if_pos rfl, h_erase]; ring
      simp_rw [h_split, Finset.sum_sub_distrib, sub_mul, Finset.sum_sub_distrib, Finset.mul_sum]
      cases isPos <;> simp [Finset.sum_neg_distrib, mul_assoc] <;> ring
    rw [h_diag_off, h_b_sq]
  have h_s_pos_nn : ∀ y : Fin C.n → ℝ, (∀ i, 0 ≤ y i) →
      0 ≤ ∑ i : Fin C.n, ∑ j : Fin C.n, ((C.sNum true i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j := by
    intro y hy
    let v : Fin C.n → ℝ := fun i => y i / (C.wPos.getD i.1 0 : ℝ)
    have hpsd := hMpos_psd v
    have h_le :
        (∑ i : Fin C.n, ∑ j : Fin C.n, (symTriGet C.mPosTri i.1 j.1 : ℝ) * v i * v j) ≤
        ((C.denPosNum : ℝ) / (C.denPosDen : ℝ)) *
          ∑ i : Fin C.n, ∑ j : Fin C.n, ((C.sNum true i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j := by
      rw [Finset.mul_sum]; refine Finset.sum_le_sum (fun i _ => ?_)
      rw [Finset.mul_sum]; refine Finset.sum_le_sum (fun j _ => ?_)
      have hvi : 0 ≤ v i := div_nonneg (hy i) (hwPos_pos i).le
      have hvj : 0 ≤ v j := div_nonneg (hy j) (hwPos_pos j).le
      have hterm := mul_le_mul_of_nonneg_right (h_dom_pos i j) (mul_nonneg hvi hvj)
      rw [mul_assoc]; refine hterm.trans_eq ?_
      have hwi : (C.wPos.getD i.1 0 : ℝ) ≠ 0 := ne_of_gt (hwPos_pos i)
      have hwj : (C.wPos.getD j.1 0 : ℝ) ≠ 0 := ne_of_gt (hwPos_pos j)
      dsimp [v]; rw [div_eq_mul_inv, div_eq_mul_inv]
      calc ((C.denPosNum : ℝ) / (C.denPosDen : ℝ)) * (C.wPos.getD i.1 0 : ℝ) * (C.wPos.getD j.1 0 : ℝ) *
            ((C.sNum true i.1 j.1 : ℝ) / (D_S : ℝ)) * ((y i * (C.wPos.getD i.1 0 : ℝ)⁻¹) * (y j * (C.wPos.getD j.1 0 : ℝ)⁻¹))
          = ((C.denPosNum : ℝ) / (C.denPosDen : ℝ)) * (((C.sNum true i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j) *
              (((C.wPos.getD i.1 0 : ℝ) * (C.wPos.getD i.1 0 : ℝ)⁻¹) *
                ((C.wPos.getD j.1 0 : ℝ) * (C.wPos.getD j.1 0 : ℝ)⁻¹)) := by ring
        _ = _ := by rw [mul_inv_cancel₀ hwi, mul_inv_cancel₀ hwj, mul_one, mul_one]; simp only [div_eq_mul_inv]; try ring
    exact nonneg_of_mul_nonneg_right (hpsd.trans h_le) (div_pos hdenPosN_pos hdenPosD_pos)
  have h_s_neg_nn : ∀ y : Fin C.n → ℝ, (∀ i, 0 ≤ y i) →
      0 ≤ ∑ i : Fin C.n, ∑ j : Fin C.n, ((C.sNum false i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j := by
    intro y hy
    let v : Fin C.n → ℝ := fun i => y i / (C.wNeg.getD i.1 0 : ℝ)
    have hpsd := hMneg_psd v
    have h_le :
        (∑ i : Fin C.n, ∑ j : Fin C.n, (symTriGet C.mNegTri i.1 j.1 : ℝ) * v i * v j) ≤
        ((C.denNegNum : ℝ) / (C.denNegDen : ℝ)) *
          ∑ i : Fin C.n, ∑ j : Fin C.n, ((C.sNum false i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j := by
      rw [Finset.mul_sum]; refine Finset.sum_le_sum (fun i _ => ?_)
      rw [Finset.mul_sum]; refine Finset.sum_le_sum (fun j _ => ?_)
      have hvi : 0 ≤ v i := div_nonneg (hy i) (hwNeg_pos i).le
      have hvj : 0 ≤ v j := div_nonneg (hy j) (hwNeg_pos j).le
      have hterm := mul_le_mul_of_nonneg_right (h_dom_neg i j) (mul_nonneg hvi hvj)
      rw [mul_assoc]; refine hterm.trans_eq ?_
      have hwi : (C.wNeg.getD i.1 0 : ℝ) ≠ 0 := ne_of_gt (hwNeg_pos i)
      have hwj : (C.wNeg.getD j.1 0 : ℝ) ≠ 0 := ne_of_gt (hwNeg_pos j)
      dsimp [v]; rw [div_eq_mul_inv, div_eq_mul_inv]
      calc ((C.denNegNum : ℝ) / (C.denNegDen : ℝ)) * (C.wNeg.getD i.1 0 : ℝ) * (C.wNeg.getD j.1 0 : ℝ) *
            ((C.sNum false i.1 j.1 : ℝ) / (D_S : ℝ)) * ((y i * (C.wNeg.getD i.1 0 : ℝ)⁻¹) * (y j * (C.wNeg.getD j.1 0 : ℝ)⁻¹))
          = ((C.denNegNum : ℝ) / (C.denNegDen : ℝ)) * (((C.sNum false i.1 j.1 : ℝ) / (D_S : ℝ)) * y i * y j) *
              (((C.wNeg.getD i.1 0 : ℝ) * (C.wNeg.getD i.1 0 : ℝ)⁻¹) *
                ((C.wNeg.getD j.1 0 : ℝ) * (C.wNeg.getD j.1 0 : ℝ)⁻¹)) := by ring
        _ = _ := by rw [mul_inv_cancel₀ hwi, mul_inv_cancel₀ hwj, mul_one, mul_one]; simp only [div_eq_mul_inv]; try ring
    exact nonneg_of_mul_nonneg_right (hpsd.trans h_le) (div_pos hdenNegN_pos hdenNegD_pos)
  have hArrowBoth : ∀ z : H,
      ((⟪P (T (P z)), P z⟫_ℂ).re + (∑ p : Fin C.K, b p * ‖c z p‖) ^ 2 / (μ - (d_cusp + d_smooth)) ≤
        μ * ∑ p : Fin C.K, ‖c z p‖ ^ 2) ∧
      (-(⟪P (T (P z)), P z⟫_ℂ).re + (∑ p : Fin C.K, b p * ‖c z p‖) ^ 2 / (μ - (d_cusp + d_smooth)) ≤
        μ * ∑ p : Fin C.K, ‖c z p‖ ^ 2) := by
    intro z
    let x : Fin C.K → ℝ := fun p => ‖c z p‖
    have hx_nn : ∀ p : Fin C.K, 0 ≤ x p := fun p => norm_nonneg _
    have h_inner_eq :
        (⟪P (T (P z)), P z⟫_ℂ).re =
        (∑ p : Fin C.K, (⟪T (u p), u p⟫_ℂ).re * x p ^ 2) +
        ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
          (starRingEnd ℂ (c z p) * c z q * ⟪T (u p), u q⟫_ℂ).re := by
      have h1 : ⟪P (T (P z)), P z⟫_ℂ = ⟪T (P z), P z⟫_ℂ := by
        have hPPz : P (P z) = P z := by
          simpa [ContinuousLinearMap.comp_apply] using ContinuousLinearMap.ext_iff.mp hIdem z
        rw [hPSymm (T (P z)) (P z), hPPz]
      have h2 : ⟪T (P z), P z⟫_ℂ =
          ∑ p : Fin C.K, ∑ q : Fin C.K, starRingEnd ℂ (c z p) * c z q * ⟪T (u p), u q⟫_ℂ := by
        have hPz : P z = ∑ p : Fin C.K, c z p • u p := hExpand z
        conv_lhs => rw [hPz, map_sum]
        simp_rw [map_smul, sum_inner, inner_sum, inner_smul_left, inner_smul_right]
        refine Finset.sum_congr rfl (fun p _ => Finset.sum_congr rfl (fun q _ => by ring))
      have h_re_sum : (⟪P (T (P z)), P z⟫_ℂ).re =
          ∑ p : Fin C.K, ∑ q : Fin C.K, (starRingEnd ℂ (c z p) * c z q * ⟪T (u p), u q⟫_ℂ).re := by
        rw [h1, h2]; simp only [Complex.re_sum]
      rw [h_re_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun p _ => ?_)
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ p), conj_mul_self_re]
      dsimp only [x]; ring
    have h_quad_orig_bounds :
        (⟪P (T (P z)), P z⟫_ℂ).re ≤
          (∑ p : Fin C.K, ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) +
          ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
            ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q ∧
        -(⟪P (T (P z)), P z⟫_ℂ).re ≤
          -(∑ p : Fin C.K, ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) +
          ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
            ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q := by
      have h_off_abs : ∀ p : Fin C.K, ∀ q ∈ Finset.univ.erase p,
          |(starRingEnd ℂ (c z p) * c z q * ⟪T (u p), u q⟫_ℂ).re| ≤
            ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q := by
        intro p q hq
        have hpq : p ≠ q := (Finset.mem_erase.mp hq).1.symm
        calc |(starRingEnd ℂ (c z p) * c z q * ⟪T (u p), u q⟫_ℂ).re|
            ≤ ‖starRingEnd ℂ (c z p) * c z q * ⟪T (u p), u q⟫_ℂ‖ := Complex.abs_re_le_norm _
          _ = ‖starRingEnd ℂ (c z p)‖ * ‖c z q‖ * ‖⟪T (u p), u q⟫_ℂ‖ := by rw [norm_mul, norm_mul]
          _ = x p * x q * ‖⟪T (u p), u q⟫_ℂ‖ := by simp [x, Complex.norm_conj]
          _ ≤ x p * x q * ((C.aOffCap : ℝ) / (C.qA : ℝ)) :=
              mul_le_mul_of_nonneg_left (hAOff p q hpq) (mul_nonneg (hx_nn p) (hx_nn q))
          _ = ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q := by ring
      have h_off_le :
          ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p, (starRingEnd ℂ (c z p) * c z q * ⟪T (u p), u q⟫_ℂ).re ≤
            ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
              ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q :=
        Finset.sum_le_sum (fun p _ => Finset.sum_le_sum (fun q hq => (le_abs_self _).trans (h_off_abs p q hq)))
      have h_off_neg_le :
          -(∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p, (starRingEnd ℂ (c z p) * c z q * ⟪T (u p), u q⟫_ℂ).re) ≤
            ∑ p : Fin C.K, ∑ q ∈ Finset.univ.erase p,
              ((C.aOffCap : ℝ) / (C.qA : ℝ)) * x p * x q := by
        rw [← Finset.sum_neg_distrib]; refine Finset.sum_le_sum (fun p _ => ?_)
        rw [← Finset.sum_neg_distrib]
        exact Finset.sum_le_sum (fun q hq => (neg_le_abs _).trans (h_off_abs p q hq))
      have h_diag_ub :
          ∑ p : Fin C.K, (⟪T (u p), u p⟫_ℂ).re * x p ^ 2 ≤
            ∑ p : Fin C.K, ((C.aDiagHi.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2 :=
        Finset.sum_le_sum (fun p _ => mul_le_mul_of_nonneg_right (hADiagHi p) (sq_nonneg _))
      have h_diag_lb :
          -(∑ p : Fin C.K, (⟪T (u p), u p⟫_ℂ).re * x p ^ 2) ≤
            -(∑ p : Fin C.K, ((C.aDiagLo.getD p.1 0 : ℝ) / (C.qA : ℝ)) * x p ^ 2) := by
        rw [neg_le_neg_iff]
        exact Finset.sum_le_sum (fun p _ => mul_le_mul_of_nonneg_right (hADiagLo p) (sq_nonneg _))
      rw [h_inner_eq]
      exact ⟨add_le_add h_diag_ub h_off_le, by linarith [h_diag_lb, h_off_neg_le]⟩
    exact arrow_quad_bucket_step C hK_n.1 hK_n.2 hbktLen hbktBound (fun i j => aOffSym_symm C.aEffOffTri i j)
      haEffOffLen haEffOffRowLen_spec haEffOff_nn hbHi_nn hbEff_nnR hintra_nnR hdiag_bkt
      hb_bkt hintra_bkt hinter_bkt hqA_pos D_S μ gap (d_cusp + d_smooth) hgap_pos hgap_le
      x hx_nn h_s_form h_s_pos_nn h_s_neg_nn (⟪P (T (P z)), P z⟫_ℂ).re (-(⟪P (T (P z)), P z⟫_ℂ).re)
      h_quad_orig_bounds.1 h_quad_orig_bounds.2
  exact HilbertPolya.SeesawReduction.strict_contraction_of_multichannel_arrow_seesaw
    T P hTSymm hIdem hPSymm u c hExpand hParseval hb_nonneg hc_nn hs_nn hd_lt_mu hmu_lt1
    hChannel hQQ (fun z => (hArrowBoth z).1) (fun z => (hArrowBoth z).2)

end IntLDLCertificate

/-! ### Part 5: Concrete In-Kernel Arrow-Schur Witnesses (`by decide`) -/


/-- Exact integer-scaled `L D L^T` Arrow-Schur witness for `a = 1.45, ω = 0.35`
(`K = 3, r = 1, effDim = 2, μ ≤ 0.999895`). -/
def arrowCert_a1p45_w0p35 : ArrowSchurIntCert where
  K := 3
  r := 1
  qA := 1000000000
  muNum := 999895
  muDen := 1000000
  dNum := 85948628
  dDen := 100000000
  gapNum := 14040872
  gapDen := 100000000
  aDiagLo := [999788390, -987155018, 831174150]
  aDiagHi := [999788393, -987155016, 831174153]
  aOffTri := [[], [10972], [1958, 20094]]
  bHi := [74293, 516643, 1377178]
  bTail := 1470898
  aCrossTail := [11146]
  tailFrob := 28418
  aTailBlkPos := 831202571
  aTailBlkNeg := -987183436
  wPos := [32, 1]
  denPosNum := 4096
  denPosDen := 1
  scalePos := 32768
  mPosTri := [[446], [-2, 690]]
  lPosTri := [[64], [-1, 64]]
  dPosVec := [1962, 3914]
  wNeg := [1, 16]
  denNegNum := 4096
  denNegDen := 1
  scaleNeg := 32768
  mNegTri := [[8190], [-1, 13312]]
  lNegTri := [[64], [0, 64]]
  dNegVec := [36036, 77011]

theorem arrowCert_a1p45_w0p35_valid : checkArrowSchurIntCert arrowCert_a1p45_w0p35 = true := by decide

/-- Unconditional Zero-RH strict contraction `‖T‖ < 1` for `a = 1.45, ω = 0.35`
via `int_ldl_arrow_schur_implies_strict_contraction` and kernel `by decide`. -/
theorem arrowCert_a1p45_w0p35_strict_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T P : H →L[ℂ] H) (u : Fin 3 → H) (c : H → Fin 3 → ℂ)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P)
    (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin 3, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin 3, ‖c z p‖ ^ 2)
    {d_cusp d_smooth : ℝ}
    (hc_nn : 0 ≤ d_cusp) (hs_nn : 0 ≤ d_smooth)
    (hd_ub : d_cusp + d_smooth ≤ (arrowCert_a1p45_w0p35.dNum : ℝ) / (arrowCert_a1p45_w0p35.dDen : ℝ))
    (hChannel : ∀ p : Fin 3, ‖(1 - P) (T (u p))‖ ≤ (arrowCert_a1p45_w0p35.bHi.getD p.1 0 : ℝ) / (arrowCert_a1p45_w0p35.qA : ℝ))
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hADiagLo : ∀ p : Fin 3, ((arrowCert_a1p45_w0p35.aDiagLo.getD p.1 0 : ℝ) / (arrowCert_a1p45_w0p35.qA : ℝ)) ≤ (⟪T (u p), u p⟫_ℂ).re)
    (hADiagHi : ∀ p : Fin 3, (⟪T (u p), u p⟫_ℂ).re ≤ ((arrowCert_a1p45_w0p35.aDiagHi.getD p.1 0 : ℝ) / (arrowCert_a1p45_w0p35.qA : ℝ)))
    (hAOff : ∀ p q : Fin 3, p ≠ q →
      ‖⟪T (u p), u q⟫_ℂ‖ ≤ (aOffSym arrowCert_a1p45_w0p35.aOffTri p.1 q.1 : ℝ) / (arrowCert_a1p45_w0p35.qA : ℝ)) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ :=
  int_ldl_arrow_schur_implies_strict_contraction arrowCert_a1p45_w0p35 T P u c hTSymm hIdem hPSymm hExpand hParseval
    hc_nn hs_nn hd_ub hChannel hQQ hADiagLo hADiagHi hAOff arrowCert_a1p45_w0p35_valid

/-- Exact integer-scaled `L D L^T` Arrow-Schur witness for `a = 1.45, ω = 0.25`
(`K = 3, r = 1, effDim = 2, μ ≤ 0.999928`). -/
def arrowCert_a1p45_w0p25 : ArrowSchurIntCert where
  K := 3
  r := 1
  qA := 1000000000
  muNum := 999928
  muDen := 1000000
  dNum := 94428832
  dDen := 100000000
  gapNum := 5563968
  gapDen := 100000000
  aDiagLo := [999854318, -991074768, 877174748]
  aDiagHi := [999854324, -991074763, 877174754]
  aOffTri := [[], [2], [2, 3]]
  bHi := [86963, 604796, 1648879]
  bTail := 1756298
  aCrossTail := [3]
  tailFrob := 5
  aTailBlkPos := 877174759
  aTailBlkNeg := -991074773
  wPos := [32, 1]
  denPosNum := 4096
  denPosDen := 1
  scalePos := 32768
  mPosTri := [[308], [-1, 502]]
  lPosTri := [[64], [0, 64]]
  dPosVec := [1355, 2907]
  wNeg := [1, 16]
  denNegNum := 4096
  denNegDen := 1
  scaleNeg := 32768
  mNegTri := [[8191], [-1, 9225]]
  lNegTri := [[64], [0, 64]]
  dNegVec := [36040, 44312]

theorem arrowCert_a1p45_w0p25_valid : checkArrowSchurIntCert arrowCert_a1p45_w0p25 = true := by decide

/-- Unconditional Zero-RH strict contraction `‖T‖ < 1` for `a = 1.45, ω = 0.25`
via `int_ldl_arrow_schur_implies_strict_contraction` and kernel `by decide`. -/
theorem arrowCert_a1p45_w0p25_strict_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T P : H →L[ℂ] H) (u : Fin 3 → H) (c : H → Fin 3 → ℂ)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P)
    (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin 3, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin 3, ‖c z p‖ ^ 2)
    {d_cusp d_smooth : ℝ}
    (hc_nn : 0 ≤ d_cusp) (hs_nn : 0 ≤ d_smooth)
    (hd_ub : d_cusp + d_smooth ≤ (arrowCert_a1p45_w0p25.dNum : ℝ) / (arrowCert_a1p45_w0p25.dDen : ℝ))
    (hChannel : ∀ p : Fin 3, ‖(1 - P) (T (u p))‖ ≤ (arrowCert_a1p45_w0p25.bHi.getD p.1 0 : ℝ) / (arrowCert_a1p45_w0p25.qA : ℝ))
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hADiagLo : ∀ p : Fin 3, ((arrowCert_a1p45_w0p25.aDiagLo.getD p.1 0 : ℝ) / (arrowCert_a1p45_w0p25.qA : ℝ)) ≤ (⟪T (u p), u p⟫_ℂ).re)
    (hADiagHi : ∀ p : Fin 3, (⟪T (u p), u p⟫_ℂ).re ≤ ((arrowCert_a1p45_w0p25.aDiagHi.getD p.1 0 : ℝ) / (arrowCert_a1p45_w0p25.qA : ℝ)))
    (hAOff : ∀ p q : Fin 3, p ≠ q →
      ‖⟪T (u p), u q⟫_ℂ‖ ≤ (aOffSym arrowCert_a1p45_w0p25.aOffTri p.1 q.1 : ℝ) / (arrowCert_a1p45_w0p25.qA : ℝ)) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ :=
  int_ldl_arrow_schur_implies_strict_contraction arrowCert_a1p45_w0p25 T P u c hTSymm hIdem hPSymm hExpand hParseval
    hc_nn hs_nn hd_ub hChannel hQQ hADiagLo hADiagHi hAOff arrowCert_a1p45_w0p25_valid

/-- Exact integer-scaled `L D L^T` Arrow-Schur witness for `a = 1.75, ω = 0.35`
(`K = 6, r = 3, effDim = 4, μ ≤ 0.99999999701`). -/
def arrowCert_a1p75_w0p35 : ArrowSchurIntCert where
  K := 6
  r := 3
  qA := 100000000000000
  muNum := 99999999701
  muDen := 100000000000
  dNum := 9464734425035
  dDen := 10000000000000
  gapNum := 535265545065
  gapDen := 10000000000000
  aDiagLo := [99999986421745, -99999676871399, 99964360353925, -98129291778967, 80245192236749, -75040022414248]
  aDiagHi := [99999986623805, -99999676658120, 99964360581093, -98129291566455, 80245192451701, -75040022202660]
  aOffTri := [
      [],
      [815392214],
      [662728646, 2731424722],
      [807982282, 846387175, 1787452551],
      [380768298, 297952913, 2872041, 2250702935],
      [143334645, 103131860, 90367118, 249648637, 3382886674]
    ]
  bHi := [1001515588, 2950172145, 27834536713, 191592423046, 369856627756, 124285987023]
  bTail := 434682169216
  aCrossTail := [904635112, 903207268, 1789737715]
  tailFrob := 5757067030
  aTailBlkPos := 80250949518731
  aTailBlkNeg := -98135048845997
  wPos := [4096, 1, 64, 4]
  denPosNum := 29078
  denPosDen := 1
  scalePos := 1048576
  mPosTri := [[62882], [-972, 58155], [-50915, -52, 42275], [-4698, -2, -302, 91717]]
  lPosTri := [[256], [-4, 256], [-208, -4, 256], [-19, 0, -1608, 256]]
  dPosVec := [1002433, 926559, 10497, 1044017]
  wNeg := [1, 1024, 1, 8]
  denNegNum := 4096
  denNegDen := 1
  scaleNeg := 32768
  mNegTri := [[8191], [-35, 13795], [-1, -116, 8190], [-1, -384, -2, 4796]]
  lNegTri := [[64], [0, 64], [0, -1, 64], [0, -2, 0, 64]]
  dNegVec := [48321, 93151, 48304, 21059]

theorem arrowCert_a1p75_w0p35_valid : checkArrowSchurIntCert arrowCert_a1p75_w0p35 = true := by decide

/-- Unconditional Zero-RH strict contraction `‖T‖ < 1` for `a = 1.75, ω = 0.35`
via `int_ldl_arrow_schur_implies_strict_contraction` and kernel `by decide`. -/
theorem arrowCert_a1p75_w0p35_strict_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T P : H →L[ℂ] H) (u : Fin 6 → H) (c : H → Fin 6 → ℂ)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P)
    (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin 6, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin 6, ‖c z p‖ ^ 2)
    {d_cusp d_smooth : ℝ}
    (hc_nn : 0 ≤ d_cusp) (hs_nn : 0 ≤ d_smooth)
    (hd_ub : d_cusp + d_smooth ≤ (arrowCert_a1p75_w0p35.dNum : ℝ) / (arrowCert_a1p75_w0p35.dDen : ℝ))
    (hChannel : ∀ p : Fin 6, ‖(1 - P) (T (u p))‖ ≤ (arrowCert_a1p75_w0p35.bHi.getD p.1 0 : ℝ) / (arrowCert_a1p75_w0p35.qA : ℝ))
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hADiagLo : ∀ p : Fin 6, ((arrowCert_a1p75_w0p35.aDiagLo.getD p.1 0 : ℝ) / (arrowCert_a1p75_w0p35.qA : ℝ)) ≤ (⟪T (u p), u p⟫_ℂ).re)
    (hADiagHi : ∀ p : Fin 6, (⟪T (u p), u p⟫_ℂ).re ≤ ((arrowCert_a1p75_w0p35.aDiagHi.getD p.1 0 : ℝ) / (arrowCert_a1p75_w0p35.qA : ℝ)))
    (hAOff : ∀ p q : Fin 6, p ≠ q →
      ‖⟪T (u p), u q⟫_ℂ‖ ≤ (aOffSym arrowCert_a1p75_w0p35.aOffTri p.1 q.1 : ℝ) / (arrowCert_a1p75_w0p35.qA : ℝ)) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ :=
  int_ldl_arrow_schur_implies_strict_contraction arrowCert_a1p75_w0p35 T P u c hTSymm hIdem hPSymm hExpand hParseval
    hc_nn hs_nn hd_ub hChannel hQQ hADiagLo hADiagHi hAOff arrowCert_a1p75_w0p35_valid

/-- Exact integer-scaled `L D L^T` Arrow-Schur witness for `a = 1.75, ω = 0.25`
(`K = 6, r = 3, effDim = 4, μ ≤ 0.99999999942`). -/
def arrowCert_a1p75_w0p25 : ArrowSchurIntCert where
  K := 6
  r := 3
  qA := 100000000000000
  muNum := 99999999942
  muDen := 100000000000
  dNum := 9899564352308
  dDen := 10000000000000
  gapNum := 100435641892
  gapDen := 10000000000000
  aDiagLo := [99999998993312, -99999783214273, 99975816734648, -98714400540327, 85517738493117, -81455884179768]
  aDiagHi := [99999999485622, -99999782698867, 99975817275326, -98714400019871, 85517739034930, -81455883650276]
  aOffTri := [
      [],
      [195448],
      [146482, 216084],
      [86339, 154358, 202277],
      [156577, 195368, 206725, 233479],
      [196732, 238831, 222022, 175911, 211364]
    ]
  bHi := [617416613, 3203505820, 29013404611, 199759680095, 403448197629, 131975585659]
  bTail := 469139566837
  aCrossTail := [265847, 345015, 364617]
  tailFrob := 510161
  aTailBlkPos := 85517739545091
  aTailBlkNeg := -98714401050488
  wPos := [65536, 1, 128, 4]
  denPosNum := 4096
  denPosDen := 1
  scalePos := 32768
  mPosTri := [[13515], [-6, 8191], [-6179, -1, 15666], [-3100, -1, -285, 9347]]
  lPosTri := [[64], [0, 64], [-37, 0, 64], [-18, 0, -14, 64]]
  dPosVec := [86025, 43433, 74828, 41880]
  wNeg := [1, 1024, 1, 16]
  denNegNum := 4096
  denNegDen := 1
  scaleNeg := 32768
  mNegTri := [[8191], [-1, 8869], [-1, -4, 8190], [-1, -1005, -9, 11182]]
  lNegTri := [[64], [0, 64], [0, 0, 64], [0, -12, 0, 64]]
  dNegVec := [36046, 41470, 36038, 58415]

theorem arrowCert_a1p75_w0p25_valid : checkArrowSchurIntCert arrowCert_a1p75_w0p25 = true := by decide

/-- Unconditional Zero-RH strict contraction `‖T‖ < 1` for `a = 1.75, ω = 0.25`
via `int_ldl_arrow_schur_implies_strict_contraction` and kernel `by decide`. -/
theorem arrowCert_a1p75_w0p25_strict_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T P : H →L[ℂ] H) (u : Fin 6 → H) (c : H → Fin 6 → ℂ)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P)
    (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin 6, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin 6, ‖c z p‖ ^ 2)
    {d_cusp d_smooth : ℝ}
    (hc_nn : 0 ≤ d_cusp) (hs_nn : 0 ≤ d_smooth)
    (hd_ub : d_cusp + d_smooth ≤ (arrowCert_a1p75_w0p25.dNum : ℝ) / (arrowCert_a1p75_w0p25.dDen : ℝ))
    (hChannel : ∀ p : Fin 6, ‖(1 - P) (T (u p))‖ ≤ (arrowCert_a1p75_w0p25.bHi.getD p.1 0 : ℝ) / (arrowCert_a1p75_w0p25.qA : ℝ))
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hADiagLo : ∀ p : Fin 6, ((arrowCert_a1p75_w0p25.aDiagLo.getD p.1 0 : ℝ) / (arrowCert_a1p75_w0p25.qA : ℝ)) ≤ (⟪T (u p), u p⟫_ℂ).re)
    (hADiagHi : ∀ p : Fin 6, (⟪T (u p), u p⟫_ℂ).re ≤ ((arrowCert_a1p75_w0p25.aDiagHi.getD p.1 0 : ℝ) / (arrowCert_a1p75_w0p25.qA : ℝ)))
    (hAOff : ∀ p q : Fin 6, p ≠ q →
      ‖⟪T (u p), u q⟫_ℂ‖ ≤ (aOffSym arrowCert_a1p75_w0p25.aOffTri p.1 q.1 : ℝ) / (arrowCert_a1p75_w0p25.qA : ℝ)) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ :=
  int_ldl_arrow_schur_implies_strict_contraction arrowCert_a1p75_w0p25 T P u c hTSymm hIdem hPSymm hExpand hParseval
    hc_nn hs_nn hd_ub hChannel hQQ hADiagLo hADiagHi hAOff arrowCert_a1p75_w0p25_valid

private def arrowCert_a2p02_w0p35_aDiagLo : List Int := [999999999999864330, -999999999918165618, 999999972597603379, -999994375280657059, 999434249460029574, -980953111878486234, 847877100593254479, -751290656440775321, 737510379178999206, -697518715689812025, 682274935839952759, -645626391915040284, 615700709345556930, -608402124735123034, 600300546182005155, -594264294477359739, 571970305571984898, -565362270237074451, 554701318900198160, -552716808656644664, 540978491708963012, 524725956775877739, -524037037987485767, -515191782663273718]
private def arrowCert_a2p02_w0p35_aDiagHi : List Int := [999999999999864331, -999999999918165617, 999999972597603380, -999994375280657058, 999434249460029575, -980953111878486233, 847877100593254480, -751290656440775320, 737510379178999207, -697518715689812024, 682274935839952760, -645626391915040283, 615700709345556931, -608402124735123033, 600300546182005156, -594264294477359738, 571970305571984899, -565362270237074450, 554701318900198161, -552716808656644663, 540978491708963013, 524725956775877740, -524037037987485766, -515191782663273717]
private def arrowCert_a2p02_w0p35_bHi : List Int := [36669698694, 974367496506, 16576456837836, 225453935864865, 2039525601085130, 10041992315768236, 22873853200038305, 8101936238549036, 8987710882108487, 4868345388647494, 21208185694789831, 10665576957572130, 22684343841976904, 4138607146543900, 10745189621667386, 9368239506678025, 10809055801373392, 3475387052859995, 22740843956573365, 11623670669632951, 12714202343120216, 6438625585057628, 3762451849452003, 16589046169125220]
private def arrowCert_a2p02_w0p35_aOffTri_c0 : List (List Int) := [
    [],
    [1],
    [1, 1],
    [1, 1, 1],
    [1, 1, 1, 1],
    [1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p02_w0p35_aOffTri_c1 : List (List Int) := [
    [1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p02_w0p35_aOffTri_c2 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p02_w0p35_aOffTri_c3 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p02_w0p35_aOffTri : List (List Int) := arrowCert_a2p02_w0p35_aOffTri_c0 ++ arrowCert_a2p02_w0p35_aOffTri_c1 ++ arrowCert_a2p02_w0p35_aOffTri_c2 ++ arrowCert_a2p02_w0p35_aOffTri_c3

/-- Exact integer-scaled `L D L^T` Arrow-Schur witness for `a = 2.02, ω = 0.35`
(`K = 24, r = 5, effDim = 6, μ ≤ 0.999999999999936`). -/
def arrowCert_a2p02_w0p35 : ArrowSchurIntCert where
  K := 24
  r := 5
  qA := 1000000000000000000
  muNum := 999999999999936
  muDen := 1000000000000000
  dNum := 76124752046349151
  dDen := 100000000000000000
  gapNum := 23875247953644449
  gapDen := 100000000000000000
  aDiagLo := arrowCert_a2p02_w0p35_aDiagLo
  aDiagHi := arrowCert_a2p02_w0p35_aDiagHi
  aOffTri := arrowCert_a2p02_w0p35_aOffTri
  bHi := arrowCert_a2p02_w0p35_bHi
  bTail := 58019627078997026
  aCrossTail := [5, 5, 5, 5, 5]
  tailFrob := 19
  aTailBlkPos := 847877100593254499
  aTailBlkNeg := -980953111878486253
  wPos := [4194304, 1, 8192, 1, 64, 4]
  denPosNum := 4096
  denPosDen := 1
  scalePos := 32768
  mPosTri := [
      [4758],
      [-1, 8191],
      [-359, -1, 7215],
      [-1, -1, -1, 8191],
      [-345, -1, -305, -1, 9199],
      [-613, -1, -541, -1, -520, 9045]
    ]
  lPosTri := [[64], [0, 64], [-8, 0, 64], [0, 0, 0, 64], [-8, 0, -4, 0, 64], [-14, 0, -8, 0, -6, 64]]
  dPosVec := [21676, 49140, 40952, 49140, 56661, 53794]
  wNeg := [1, 131072, 1, 512, 1, 16]
  denNegNum := 4096
  denNegDen := 1
  scaleNeg := 32768
  mNegTri := [
      [8191],
      [-1, 5474],
      [-1, -1, 8191],
      [-1, -253, -1, 5810],
      [-1, -5, -1, -5, 8189],
      [-1, -2034, -1, -1839, -33, 5187]
    ]
  lNegTri := [[64], [0, 64], [0, 0, 64], [0, -4, 0, 64], [0, 0, 0, 0, 64], [0, -30, 0, -27, 0, 64]]
  dNegVec := [56407, 34671, 56407, 37241, 56391, 18150]

theorem arrowCert_a2p02_w0p35_valid : checkArrowSchurIntCert arrowCert_a2p02_w0p35 = true := by decide

/-- Unconditional Zero-RH strict contraction `‖T‖ < 1` for `a = 2.02, ω = 0.35`
via `int_ldl_arrow_schur_implies_strict_contraction` and kernel `by decide`. -/
theorem arrowCert_a2p02_w0p35_strict_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T P : H →L[ℂ] H) (u : Fin 24 → H) (c : H → Fin 24 → ℂ)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P)
    (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin 24, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin 24, ‖c z p‖ ^ 2)
    {d_cusp d_smooth : ℝ}
    (hc_nn : 0 ≤ d_cusp) (hs_nn : 0 ≤ d_smooth)
    (hd_ub : d_cusp + d_smooth ≤ (arrowCert_a2p02_w0p35.dNum : ℝ) / (arrowCert_a2p02_w0p35.dDen : ℝ))
    (hChannel : ∀ p : Fin 24, ‖(1 - P) (T (u p))‖ ≤ (arrowCert_a2p02_w0p35.bHi.getD p.1 0 : ℝ) / (arrowCert_a2p02_w0p35.qA : ℝ))
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hADiagLo : ∀ p : Fin 24, ((arrowCert_a2p02_w0p35.aDiagLo.getD p.1 0 : ℝ) / (arrowCert_a2p02_w0p35.qA : ℝ)) ≤ (⟪T (u p), u p⟫_ℂ).re)
    (hADiagHi : ∀ p : Fin 24, (⟪T (u p), u p⟫_ℂ).re ≤ ((arrowCert_a2p02_w0p35.aDiagHi.getD p.1 0 : ℝ) / (arrowCert_a2p02_w0p35.qA : ℝ)))
    (hAOff : ∀ p q : Fin 24, p ≠ q →
      ‖⟪T (u p), u q⟫_ℂ‖ ≤ (aOffSym arrowCert_a2p02_w0p35.aOffTri p.1 q.1 : ℝ) / (arrowCert_a2p02_w0p35.qA : ℝ)) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ :=
  int_ldl_arrow_schur_implies_strict_contraction arrowCert_a2p02_w0p35 T P u c hTSymm hIdem hPSymm hExpand hParseval
    hc_nn hs_nn hd_ub hChannel hQQ hADiagLo hADiagHi hAOff arrowCert_a2p02_w0p35_valid

private def arrowCert_a2p02_w0p25_aDiagLo : List Int := [9999999999999113405, -9999999999464853729, 9999999819294924506, -9999962413423815055, 9996160386313100834, -9868641576514935902, 8901220621127747110, -8152778666025162728, 8044950521205962061, -7730971761353573217, 7612761684981229959, -7316475715028716330, 7073349833897389334, -7012113798243147422, 6944882629566561825, -6894678097253588281, 6709919721993908389, -6654905555125760310, 6563942166899817309, -6546733696642198466, 6447489293168973895, 6308542070565767301, -6302687239243710018, -6226647575644301266, 6209071535753053727, -5991554766427825168, 5974814631820361657, -5882702228404387842, 5797552286895804100, -5746694637943738516, 5742435358043388892, -5646939862687418403]
private def arrowCert_a2p02_w0p25_aDiagHi : List Int := [9999999999999113406, -9999999999464853728, 9999999819294924507, -9999962413423815054, 9996160386313100835, -9868641576514935901, 8901220621127747111, -8152778666025162727, 8044950521205962062, -7730971761353573216, 7612761684981229960, -7316475715028716329, 7073349833897389335, -7012113798243147421, 6944882629566561826, -6894678097253588280, 6709919721993908390, -6654905555125760309, 6563942166899817310, -6546733696642198465, 6447489293168973896, 6308542070565767302, -6302687239243710017, -6226647575644301265, 6209071535753053728, -5991554766427825167, 5974814631820361658, -5882702228404387841, 5797552286895804101, -5746694637943738515, 5742435358043388893, -5646939862687418402]
private def arrowCert_a2p02_w0p25_bHi : List Int := [303238139592, 8186244047508, 141944970061098, 1926112708018450, 17999740704061432, 87740846132746156, 209077945385963319, 71863004086766158, 82532584071804757, 41257975646998761, 193222840523470894, 96203712624694767, 206334678281065807, 37590284485338900, 96995000582699556, 85782205017706103, 98404807025505419, 30438725253183487, 205096059966795709, 98079708555777781, 115925661648382734, 56665213591220913, 32083560540314079, 114545664490229596, 219228931661837671, 234735025143459990, 130595990051544313, 155924978969317220, 237570122813136970, 233941534797741011, 406571432363012151, 524624973881703790]
private def arrowCert_a2p02_w0p25_aOffTri_c0 : List (List Int) := [
    [],
    [1],
    [1, 1],
    [1, 1, 1],
    [1, 1, 1, 1],
    [1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p02_w0p25_aOffTri_c1 : List (List Int) := [
    [1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p02_w0p25_aOffTri_c2 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p02_w0p25_aOffTri_c3 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p02_w0p25_aOffTri_c4 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p02_w0p25_aOffTri_c5 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p02_w0p25_aOffTri : List (List Int) := arrowCert_a2p02_w0p25_aOffTri_c0 ++ arrowCert_a2p02_w0p25_aOffTri_c1 ++ arrowCert_a2p02_w0p25_aOffTri_c2 ++ arrowCert_a2p02_w0p25_aOffTri_c3 ++ arrowCert_a2p02_w0p25_aOffTri_c4 ++ arrowCert_a2p02_w0p25_aOffTri_c5

/-- Exact integer-scaled `L D L^T` Arrow-Schur witness for `a = 2.02, ω = 0.25`
(`K = 32, r = 6, effDim = 7, μ ≤ 0.9999999999999598`). -/
def arrowCert_a2p02_w0p25 : ArrowSchurIntCert where
  K := 32
  r := 6
  qA := 10000000000000000000
  muNum := 9999999999999598
  muDen := 10000000000000000
  dNum := 849173539366760682
  dDen := 1000000000000000000
  gapNum := 150826460633199118
  gapDen := 1000000000000000000
  aDiagLo := arrowCert_a2p02_w0p25_aDiagLo
  aDiagHi := arrowCert_a2p02_w0p25_aDiagHi
  aOffTri := arrowCert_a2p02_w0p25_aOffTri
  bHi := arrowCert_a2p02_w0p25_bHi
  bTail := 976759475733969440
  aCrossTail := [6, 6, 6, 6, 6, 6]
  tailFrob := 26
  aTailBlkPos := 8901220621127747137
  aTailBlkNeg := -8152778666025162754
  wPos := [8388608, 1, 8192, 1, 64, 1, 8]
  denPosNum := 4096
  denPosDen := 1
  scalePos := 32768
  mPosTri := [
      [12210],
      [-1, 8191],
      [-804, -1, 4599],
      [-2, -1, -1, 8191],
      [-796, -1, -364, -1, 6081],
      [-61, -1, -28, -1, -28, 8136],
      [-5399, -1, -2468, -5, -2445, -187, 12221]
    ]
  lPosTri := [
      [64],
      [0, 64],
      [-5, 0, 64],
      [0, 0, 0, 64],
      [-5, 0, -8, 0, 64],
      [0, 0, -1, 0, 0, 64],
      [-31, 0, -52, 0, -41, -2, 64]
    ]
  dPosVec := [89450, 57298, 28100, 57298, 39561, 56851, 33746]
  wNeg := [1, 262144, 1, 1024, 1, 16, 4]
  denNegNum := 4096
  denNegDen := 1
  scaleNeg := 32768
  mNegTri := [
      [8191],
      [-1, 13801],
      [-1, -1, 8191],
      [-1, -1150, -1, 15086],
      [-1, -11, -1, -10, 8190],
      [-1, -819, -1, -752, -7, 13238],
      [-1, -2277, -1, -2093, -20, -1490, 7960]
    ]
  lNegTri := [
      [64],
      [0, 64],
      [0, 0, 64],
      [0, -7, 0, 64],
      [0, 0, 0, 0, 64],
      [0, -5, 0, -4, 0, 64],
      [0, -13, 0, -12, 0, -11, 64]
    ]
  dNegVec := [43690, 88570, 43690, 97894, 43682, 83123, 32003]

theorem arrowCert_a2p02_w0p25_valid : checkArrowSchurIntCert arrowCert_a2p02_w0p25 = true := by decide

/-- Unconditional Zero-RH strict contraction `‖T‖ < 1` for `a = 2.02, ω = 0.25`
via `int_ldl_arrow_schur_implies_strict_contraction` and kernel `by decide`. -/
theorem arrowCert_a2p02_w0p25_strict_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T P : H →L[ℂ] H) (u : Fin 32 → H) (c : H → Fin 32 → ℂ)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P)
    (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin 32, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin 32, ‖c z p‖ ^ 2)
    {d_cusp d_smooth : ℝ}
    (hc_nn : 0 ≤ d_cusp) (hs_nn : 0 ≤ d_smooth)
    (hd_ub : d_cusp + d_smooth ≤ (arrowCert_a2p02_w0p25.dNum : ℝ) / (arrowCert_a2p02_w0p25.dDen : ℝ))
    (hChannel : ∀ p : Fin 32, ‖(1 - P) (T (u p))‖ ≤ (arrowCert_a2p02_w0p25.bHi.getD p.1 0 : ℝ) / (arrowCert_a2p02_w0p25.qA : ℝ))
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hADiagLo : ∀ p : Fin 32, ((arrowCert_a2p02_w0p25.aDiagLo.getD p.1 0 : ℝ) / (arrowCert_a2p02_w0p25.qA : ℝ)) ≤ (⟪T (u p), u p⟫_ℂ).re)
    (hADiagHi : ∀ p : Fin 32, (⟪T (u p), u p⟫_ℂ).re ≤ ((arrowCert_a2p02_w0p25.aDiagHi.getD p.1 0 : ℝ) / (arrowCert_a2p02_w0p25.qA : ℝ)))
    (hAOff : ∀ p q : Fin 32, p ≠ q →
      ‖⟪T (u p), u q⟫_ℂ‖ ≤ (aOffSym arrowCert_a2p02_w0p25.aOffTri p.1 q.1 : ℝ) / (arrowCert_a2p02_w0p25.qA : ℝ)) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ :=
  int_ldl_arrow_schur_implies_strict_contraction arrowCert_a2p02_w0p25 T P u c hTSymm hIdem hPSymm hExpand hParseval
    hc_nn hs_nn hd_ub hChannel hQQ hADiagLo hADiagHi hAOff arrowCert_a2p02_w0p25_valid

private def arrowCert_a2p24_w0p35_aDiagLo : List Int := [99999999999999999664055, -99999999999999649838257, 99999999999822165461416, -99999999939087727201149, 99999985654902216510583, -99998237181843715091693, 99916001945354688723896, -97289707580606532677232, 81013284754376461635761, -76461995242181939322722, -74299791457145952874225, 74214029248935048978749, 67411641225003698263840, -65500324008384343086500, -63342021317804527103260, 63086948939415453591979, 61000671560710400276851, 58672843698737124113936, -58538844680735347809979, -57983550253990105369004, 57398548539106685771274, -55208559455766898346832, 54852047078271649237936, -54354185775370763012994, 53871221362640762369920, -52786992046489947264386, 52534465541125514765511, -52500418029899451767521]
private def arrowCert_a2p24_w0p35_aDiagHi : List Int := [99999999999999999664056, -99999999999999649838256, 99999999999822165461417, -99999999939087727201148, 99999985654902216510584, -99998237181843715091692, 99916001945354688723897, -97289707580606532677231, 81013284754376461635762, -76461995242181939322720, -74299791457145952874224, 74214029248935048978750, 67411641225003698263842, -65500324008384343086498, -63342021317804527103259, 63086948939415453591981, 61000671560710400276852, 58672843698737124113937, -58538844680735347809978, -57983550253990105369003, 57398548539106685771275, -55208559455766898346830, 54852047078271649237937, -54354185775370763012993, 53871221362640762369922, -52786992046489947264385, 52534465541125514765512, -52500418029899451767520]
private def arrowCert_a2p24_w0p35_bHi : List Int := [26374164320669, 773697355576134, 19647172670652675, 299098009521890516, 4982840585561883659, 53640302290355173319, 269790367476213372739, 2052571043861444950555, 1582720673516342342413, 1914696670204574477586, 314652231237651789310, 477639643303729296820, 2434211506948431126830, 1272798180432368517602, 1138829883609440102114, 577946501071631921783, 1724233568004873358248, 1235642995302445089006, 880330255050311624889, 1111110811632270363708, 642304309454065148370, 3667787194450751123028, 2804615053654129713231, 1717052704385448265730, 4305649841462118172224, 729857663519011760020, 687100260642393542713, 415887665035986739372]
private def arrowCert_a2p24_w0p35_aOffTri_c0 : List (List Int) := [
    [],
    [1],
    [1, 1],
    [1, 1, 1],
    [1, 1, 1, 1],
    [1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p24_w0p35_aOffTri_c1 : List (List Int) := [
    [1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p24_w0p35_aOffTri_c2 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p24_w0p35_aOffTri_c3 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p24_w0p35_aOffTri_c4 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p24_w0p35_aOffTri : List (List Int) := arrowCert_a2p24_w0p35_aOffTri_c0 ++ arrowCert_a2p24_w0p35_aOffTri_c1 ++ arrowCert_a2p24_w0p35_aOffTri_c2 ++ arrowCert_a2p24_w0p35_aOffTri_c3 ++ arrowCert_a2p24_w0p35_aOffTri_c4

/-- Exact integer-scaled `L D L^T` Arrow-Schur witness for `a = 2.24, ω = 0.35`
(`K = 28, r = 8, effDim = 9, μ ≤ 0.99999999999999999857`). -/
def arrowCert_a2p24_w0p35 : ArrowSchurIntCert where
  K := 28
  r := 8
  qA := 100000000000000000000000
  muNum := 99999999999999999857
  muDen := 100000000000000000000
  dNum := 7991755194143044761328
  dDen := 10000000000000000000000
  gapNum := 2008244805856955224372
  gapDen := 10000000000000000000000
  aDiagLo := arrowCert_a2p24_w0p35_aDiagLo
  aDiagHi := arrowCert_a2p24_w0p35_aDiagHi
  aOffTri := arrowCert_a2p24_w0p35_aOffTri
  bHi := arrowCert_a2p24_w0p35_bHi
  bTail := 8159635363225768013312
  aCrossTail := [5, 5, 5, 5, 5, 5, 5, 5]
  tailFrob := 20
  aTailBlkPos := 81013284754376461635782
  aTailBlkNeg := -76461995242181939322742
  wPos := [1073741824, 1, 1048576, 1, 4096, 1, 64, 1, 4]
  denPosNum := 4096
  denPosDen := 1
  scalePos := 32768
  mPosTri := [
      [7475],
      [-1, 8191],
      [-1190, -1, 7143],
      [-1, -1, -1, 8191],
      [-1179, -1, -858, -1, 9008],
      [-4, -1, -3, -1, -3, 8191],
      [-998, -1, -726, -1, -719, -2, 13484],
      [-119, -1, -87, -1, -86, -1, -73, 8072],
      [-1886, -1, -1372, -1, -1359, -4, -1150, -137, 10270]
    ]
  lPosTri := [
      [64],
      [0, 64],
      [-13, 0, 64],
      [0, 0, 0, 64],
      [-13, 0, -14, 0, 64],
      [0, 0, 0, 0, 0, 64],
      [-11, 0, -12, 0, -11, 0, 64],
      [-1, 0, -1, 0, -1, 0, -1, 64],
      [-21, 0, -22, 0, -20, 0, -12, -3, 64]
    ]
  dPosVec := [45420, 51148, 40769, 51148, 53808, 51148, 89200, 50121, 48986]
  wNeg := [1, 33554432, 1, 65536, 1, 256, 1, 8, 4]
  denNegNum := 4096
  denNegDen := 1
  scaleNeg := 32768
  mNegTri := [
      [8191],
      [-1, 14767],
      [-1, -1, 8191],
      [-1, -1038, -1, 9932],
      [-1, -1, -1, -1, 8191],
      [-1, -728, -1, -549, -1, 4347],
      [-1, -15, -1, -11, -1, -8, 8188],
      [-1, -870, -1, -657, -1, -460, -10, 6554],
      [-1, -1729, -1, -1305, -1, -915, -18, -1094, 13253]
    ]
  lNegTri := [
      [64],
      [0, 64],
      [0, 0, 64],
      [0, -5, 0, 64],
      [0, 0, 0, 0, 64],
      [0, -4, 0, -5, 0, 64],
      [0, 0, 0, 0, 0, 0, 64],
      [0, -4, 0, -6, 0, -14, 0, 64],
      [0, -8, 0, -11, 0, -28, 0, -22, 64]
    ]
  dNegVec := [51790, 104398, 51790, 65058, 51790, 20351, 51766, 36715, 80084]

theorem arrowCert_a2p24_w0p35_valid : checkArrowSchurIntCert arrowCert_a2p24_w0p35 = true := by decide

/-- Unconditional Zero-RH strict contraction `‖T‖ < 1` for `a = 2.24, ω = 0.35`
via `int_ldl_arrow_schur_implies_strict_contraction` and kernel `by decide`. -/
theorem arrowCert_a2p24_w0p35_strict_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T P : H →L[ℂ] H) (u : Fin 28 → H) (c : H → Fin 28 → ℂ)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P)
    (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin 28, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin 28, ‖c z p‖ ^ 2)
    {d_cusp d_smooth : ℝ}
    (hc_nn : 0 ≤ d_cusp) (hs_nn : 0 ≤ d_smooth)
    (hd_ub : d_cusp + d_smooth ≤ (arrowCert_a2p24_w0p35.dNum : ℝ) / (arrowCert_a2p24_w0p35.dDen : ℝ))
    (hChannel : ∀ p : Fin 28, ‖(1 - P) (T (u p))‖ ≤ (arrowCert_a2p24_w0p35.bHi.getD p.1 0 : ℝ) / (arrowCert_a2p24_w0p35.qA : ℝ))
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hADiagLo : ∀ p : Fin 28, ((arrowCert_a2p24_w0p35.aDiagLo.getD p.1 0 : ℝ) / (arrowCert_a2p24_w0p35.qA : ℝ)) ≤ (⟪T (u p), u p⟫_ℂ).re)
    (hADiagHi : ∀ p : Fin 28, (⟪T (u p), u p⟫_ℂ).re ≤ ((arrowCert_a2p24_w0p35.aDiagHi.getD p.1 0 : ℝ) / (arrowCert_a2p24_w0p35.qA : ℝ)))
    (hAOff : ∀ p q : Fin 28, p ≠ q →
      ‖⟪T (u p), u q⟫_ℂ‖ ≤ (aOffSym arrowCert_a2p24_w0p35.aOffTri p.1 q.1 : ℝ) / (arrowCert_a2p24_w0p35.qA : ℝ)) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ :=
  int_ldl_arrow_schur_implies_strict_contraction arrowCert_a2p24_w0p35 T P u c hTSymm hIdem hPSymm hExpand hParseval
    hc_nn hs_nn hd_ub hChannel hQQ hADiagLo hADiagHi hAOff arrowCert_a2p24_w0p35_valid

private def arrowCert_a2p24_w0p25_aDiagLo : List Int := [99999999999999999785022, -99999999999999775092635, 99999999999885248811371, -99999999960373310130466, 99999990607106939454298, -99998830237448967629495, 99943714953472026836797, -98160879400931127006281, 86088606802751689422246, -82623900035583079437245, -80872149500567768557637, 80808830856034573021186, 75513613068468532630883, -73922794020588319875705, -72169979381064815504396, 71958543182432438667178, 70275718277859015549438, 68329205869630450075028, -68213254167888009686688, -67763829077854641758561, 67267665528018919395654, -65688263648212952355937, 65372830474283431810572, -64727377612688514705954, 64575856439722177783110, -63364414639144027118302, 63145716262172678138866, -63112780550669475358923, 62194881791242930945531, -61579602572880309686877, -60938772085829377625183, 60904363270543120479772]
private def arrowCert_a2p24_w0p25_aDiagHi : List Int := [99999999999999999785023, -99999999999999775092634, 99999999999885248811372, -99999999960373310130465, 99999990607106939454299, -99998830237448967629493, 99943714953472026836799, -98160879400931127006279, 86088606802751689422249, -82623900035583079437240, -80872149500567768557633, 80808830856034573021189, 75513613068468532630889, -73922794020588319875700, -72169979381064815504391, 71958543182432438667183, 70275718277859015549442, 68329205869630450075037, -68213254167888009686680, -67763829077854641758556, 67267665528018919395658, -65688263648212952355926, 65372830474283431810582, -64727377612688514705946, 64575856439722177783118, -63364414639144027118298, 63145716262172678138871, -63112780550669475358918, 62194881791242930945538, -61579602572880309686867, -60938772085829377625171, 60904363270543120479778]
private def arrowCert_a2p24_w0p25_bHi : List Int := [20688374503127, 554835082936369, 14046151923975287, 240249681198858182, 3509343621157732231, 42170799151495082222, 203479287904690830674, 1562384663401716401178, 1319853316159533498769, 1453455693617602730930, 207236090826855468566, 392542671084949741826, 2064360550357039340899, 945363533564216512693, 819904583755465281465, 441189259251737147925, 1515884237811258405503, 894722039054563948518, 539687047311680432516, 729406867877475270126, 604334494060437949567, 1573159257056508513928, 2099999464503372950730, 589065390633583841365, 1897160390240233284814, 606367606496205996801, 336649511344733128739, 277969702683206479901, 1254096406296319817065, 2990640249123100690180, 3184448327466222411533, 1088722423350087151843]
private def arrowCert_a2p24_w0p25_aOffTri_c0 : List (List Int) := [
    [],
    [1],
    [1, 1],
    [1, 1, 1],
    [1, 1, 1, 1],
    [1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p24_w0p25_aOffTri_c1 : List (List Int) := [
    [1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 2],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 2],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2]
  ]
private def arrowCert_a2p24_w0p25_aOffTri_c2 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 2, 2, 4, 3, 3, 3, 3]
  ]
private def arrowCert_a2p24_w0p25_aOffTri_c3 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 2, 2, 3, 3, 3, 3, 2, 4],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 2, 2, 4, 3, 3, 3, 3, 5, 4, 3, 2],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 2, 5, 4, 3, 2, 5],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 2, 4, 4, 3, 2, 4, 4]
  ]
private def arrowCert_a2p24_w0p25_aOffTri_c4 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 2, 4, 4, 3, 2, 5, 4, 4],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 2, 2, 3, 3, 2, 2],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 2, 2, 2, 2, 3, 3, 2, 2, 3, 3, 3, 3, 2],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 2, 2, 3, 3, 2, 2, 3, 3, 3, 3, 2, 2],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 2, 2, 3, 3, 3, 3, 2, 4, 4, 3, 2, 4, 4, 3, 4, 2, 3, 3]
  ]
private def arrowCert_a2p24_w0p25_aOffTri_c5 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 2, 2, 4, 3, 3, 3, 3, 5, 4, 3, 2, 5, 5, 4, 4, 3, 3, 3, 4],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 2, 2, 3, 3, 3, 3, 3, 5, 4, 3, 2, 5, 5, 4, 5, 3, 3, 3, 4, 5],
    [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 2, 3, 2, 2, 3, 3, 2, 2, 3, 3, 3, 3, 2, 2, 2, 3, 3, 4]
  ]
private def arrowCert_a2p24_w0p25_aOffTri : List (List Int) := arrowCert_a2p24_w0p25_aOffTri_c0 ++ arrowCert_a2p24_w0p25_aOffTri_c1 ++ arrowCert_a2p24_w0p25_aOffTri_c2 ++ arrowCert_a2p24_w0p25_aOffTri_c3 ++ arrowCert_a2p24_w0p25_aOffTri_c4 ++ arrowCert_a2p24_w0p25_aOffTri_c5

/-- Exact integer-scaled `L D L^T` Arrow-Schur witness for `a = 2.24, ω = 0.25`
(`K = 32, r = 8, effDim = 9, μ ≤ 0.99999999999999999929`). -/
def arrowCert_a2p24_w0p25 : ArrowSchurIntCert where
  K := 32
  r := 8
  qA := 100000000000000000000000
  muNum := 99999999999999999929
  muDen := 100000000000000000000
  dNum := 8938326376072061386113
  dDen := 10000000000000000000000
  gapNum := 1061673623927938606787
  gapDen := 10000000000000000000000
  aDiagLo := arrowCert_a2p24_w0p25_aDiagLo
  aDiagHi := arrowCert_a2p24_w0p25_aDiagHi
  aOffTri := arrowCert_a2p24_w0p25_aOffTri
  bHi := arrowCert_a2p24_w0p25_bHi
  bTail := 6898750599892361431230
  aCrossTail := [5, 5, 5, 5, 5, 5, 5, 5]
  tailFrob := 66
  aTailBlkPos := 86088606802751689422315
  aTailBlkNeg := -82623900035583079437311
  wPos := [1073741824, 1, 1048576, 1, 4096, 1, 64, 1, 4]
  denPosNum := 15853
  denPosDen := 1
  scalePos := 32768
  mPosTri := [
      [18946],
      [-1, 31705],
      [-4886, -1, 16762],
      [-1, -1, -1, 31705],
      [-4768, -1, -3162, -1, 21896],
      [-14, -1, -10, -1, -10, 31705],
      [-4320, -1, -2865, -1, -2796, -9, 34015],
      [-519, -1, -344, -1, -336, -1, -304, 31377],
      [-9154, -1, -6069, -1, -5923, -18, -5367, -644, 23915]
    ]
  lPosTri := [
      [64],
      [0, 64],
      [-17, 0, 64],
      [0, 0, 0, 64],
      [-17, 0, -19, 0, 64],
      [0, 0, 0, 0, 0, 64],
      [-15, 0, -17, 0, -17, 0, 64],
      [-2, 0, -2, 0, -2, 0, -2, 64],
      [-32, 0, -36, 0, -37, 0, -27, -4, 64]
    ]
  dPosVec := [147429, 249501, 119594, 249501, 150676, 249501, 240220, 246338, 18599]
  wNeg := [1, 33554432, 1, 65536, 1, 512, 1, 8, 4]
  denNegNum := 4096
  denNegDen := 1
  scaleNeg := 32768
  mNegTri := [
      [8191],
      [-1, 9031],
      [-1, -1, 8191],
      [-1, -1131, -1, 6014],
      [-1, -1, -1, -1, 8191],
      [-1, -1551, -1, -1312, -1, 10761],
      [-1, -15, -1, -13, -1, -17, 8189],
      [-1, -898, -1, -760, -1, -1042, -10, 4218],
      [-1, -1983, -1, -1677, -1, -2299, -22, -1331, 8449]
    ]
  lNegTri := [
      [64],
      [0, 64],
      [0, 0, 64],
      [0, -9, 0, 64],
      [0, 0, 0, 0, 64],
      [0, -12, 0, -19, 0, 64],
      [0, 0, 0, 0, 0, 0, 64],
      [0, -7, 0, -11, 0, -10, 0, 64],
      [0, -15, 0, -25, 0, -23, 0, -52, 64]
    ]
  dNegVec := [59365, 66085, 59365, 40710, 59365, 73943, 59348, 23691, 26866]

theorem arrowCert_a2p24_w0p25_valid : checkArrowSchurIntCert arrowCert_a2p24_w0p25 = true := by decide

/-- Unconditional Zero-RH strict contraction `‖T‖ < 1` for `a = 2.24, ω = 0.25`
via `int_ldl_arrow_schur_implies_strict_contraction` and kernel `by decide`. -/
theorem arrowCert_a2p24_w0p25_strict_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T P : H →L[ℂ] H) (u : Fin 32 → H) (c : H → Fin 32 → ℂ)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P)
    (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin 32, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin 32, ‖c z p‖ ^ 2)
    {d_cusp d_smooth : ℝ}
    (hc_nn : 0 ≤ d_cusp) (hs_nn : 0 ≤ d_smooth)
    (hd_ub : d_cusp + d_smooth ≤ (arrowCert_a2p24_w0p25.dNum : ℝ) / (arrowCert_a2p24_w0p25.dDen : ℝ))
    (hChannel : ∀ p : Fin 32, ‖(1 - P) (T (u p))‖ ≤ (arrowCert_a2p24_w0p25.bHi.getD p.1 0 : ℝ) / (arrowCert_a2p24_w0p25.qA : ℝ))
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hADiagLo : ∀ p : Fin 32, ((arrowCert_a2p24_w0p25.aDiagLo.getD p.1 0 : ℝ) / (arrowCert_a2p24_w0p25.qA : ℝ)) ≤ (⟪T (u p), u p⟫_ℂ).re)
    (hADiagHi : ∀ p : Fin 32, (⟪T (u p), u p⟫_ℂ).re ≤ ((arrowCert_a2p24_w0p25.aDiagHi.getD p.1 0 : ℝ) / (arrowCert_a2p24_w0p25.qA : ℝ)))
    (hAOff : ∀ p q : Fin 32, p ≠ q →
      ‖⟪T (u p), u q⟫_ℂ‖ ≤ (aOffSym arrowCert_a2p24_w0p25.aOffTri p.1 q.1 : ℝ) / (arrowCert_a2p24_w0p25.qA : ℝ)) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ :=
  int_ldl_arrow_schur_implies_strict_contraction arrowCert_a2p24_w0p25 T P u c hTSymm hIdem hPSymm hExpand hParseval
    hc_nn hs_nn hd_ub hChannel hQQ hADiagLo hADiagHi hAOff arrowCert_a2p24_w0p25_valid

private def arrowCert_a2p66_w0p35_aDiagLo : List Int := [9999999999999999999999999998788297, -9999999999999999999999996943739922, 9999999999999999999996589374076166, -9999999999999999997403445491001768, 9999999999999998381998720073343236, -9999999999999342183375361647962910, 9999999999870166701820129417185046, -9999999982467512505543991350060259, 9999997344232408498161998460087059, -9999759182112160907311284748180085, 9992205085825016726402555294971792, -9796402098240887232972860287014336, 8441312279760288802675185708449102, -7841616259467382953253377251611709, -7694306011391942087902794880680429, 7691072238959929610698580763474640, 7401147310033296791972159964706638, -7315287631740933342970229080965698, 6686793429809325683974434650886262, -6647502011307817048987490647696690, 6561992989615174841646382830548221, -6489775854206392468230397422710001, 6439018690540275706465621470499151, 6238466636813825482233115790896154]
private def arrowCert_a2p66_w0p35_aDiagHi : List Int := [9999999999999999999999999998788298, -9999999999999999999999996943739921, 9999999999999999999996589374076167, -9999999999999999997403445491001767, 9999999999999998381998720073343237, -9999999999999342183375361647962909, 9999999999870166701820129417185047, -9999999982467512505543991350060258, 9999997344232408498161998460087060, -9999759182112160907311284748180084, 9992205085825016726402555294971793, -9796402098240887232972860287014335, 8441312279760288802675185708449103, -7841616259467382953253377251611708, -7694306011391942087902794880680428, 7691072238959929610698580763474641, 7401147310033296791972159964706639, -7315287631740933342970229080965697, 6686793429809325683974434650886263, -6647502011307817048987490647696689, 6561992989615174841646382830548222, -6489775854206392468230397422710000, 6439018690540275706465621470499152, 6238466636813825482233115790896155]
private def arrowCert_a2p66_w0p35_bHi : List Int := [18056747786400512654, 805834116806611284900, 23902513915236325359533, 708298595518322681431397, 18509280060301275714139799, 322858969820051023146609573, 4707532420141131342838510893, 53548171157659787772636920918, 595448907491084004917726083147, 6195749631165993965001381914109, 26556878784204793678162834791272, 147347607201828832113427778266425, 248384253954432247001149140381130, 155239094552299985061951030395006, 33236949845572107665609338527403, 28506841613006072748974929838105, 155279243436183432415901734475996, 33899253219921253150774400119495, 163351518449893907826582566092593, 149694076049137517460572841537746, 422196800344526741693354221475796, 26166429015128369693555506856261, 345658850897504706148458691929412, 273243421214721090352133067807046]
private def arrowCert_a2p66_w0p35_aOffTri_c0 : List (List Int) := [
    [],
    [1],
    [1, 1],
    [1, 1, 1],
    [1, 1, 1, 1],
    [1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p66_w0p35_aOffTri_c1 : List (List Int) := [
    [1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p66_w0p35_aOffTri_c2 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p66_w0p35_aOffTri_c3 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p66_w0p35_aOffTri : List (List Int) := arrowCert_a2p66_w0p35_aOffTri_c0 ++ arrowCert_a2p66_w0p35_aOffTri_c1 ++ arrowCert_a2p66_w0p35_aOffTri_c2 ++ arrowCert_a2p66_w0p35_aOffTri_c3
private def arrowCert_a2p66_w0p35_mPosTri_c0 : List (List Int) := [
    [6639],
    [-1, 10933],
    [-1257, -1, 7992],
    [-1, -1, -1, 10933],
    [-1901, -1, -1229, -1, 14076],
    [-1, -1, -1, -1, -1, 10933]
  ]
private def arrowCert_a2p66_w0p35_mPosTri_c1 : List (List Int) := [
    [-1889, -1, -1221, -1, -1846, -1, 17676],
    [-1, -1, -1, -1, -1, -1, -1, 10933],
    [-934, -1, -604, -1, -913, -1, -907, -1, 5642],
    [-5, -1, -4, -1, -5, -1, -5, -1, -3, 10933],
    [-1301, -1, -841, -1, -1272, -1, -1263, -1, -625, -4, 16585],
    [-113, -1, -73, -1, -111, -1, -110, -1, -55, -1, -76, 10816]
  ]
private def arrowCert_a2p66_w0p35_mPosTri_c2 : List (List Int) := [
    [-2239, -1, -1448, -1, -2189, -1, -2175, -1, -1075, -6, -1498, -130, 11056]
  ]
private def arrowCert_a2p66_w0p35_mPosTri : List (List Int) := arrowCert_a2p66_w0p35_mPosTri_c0 ++ arrowCert_a2p66_w0p35_mPosTri_c1 ++ arrowCert_a2p66_w0p35_mPosTri_c2
private def arrowCert_a2p66_w0p35_lPosTri_c0 : List (List Int) := [
    [64],
    [0, 64],
    [-14, 0, 64],
    [0, 0, 0, 64],
    [-21, 0, -15, 0, 64],
    [0, 0, 0, 0, 0, 64]
  ]
private def arrowCert_a2p66_w0p35_lPosTri_c1 : List (List Int) := [
    [-21, 0, -15, 0, -15, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 64],
    [-10, 0, -7, 0, -7, 0, -7, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 64],
    [-14, 0, -10, 0, -10, 0, -10, 0, -22, 0, 64],
    [-1, 0, -1, 0, -1, 0, -1, 0, -2, 0, -1, 64]
  ]
private def arrowCert_a2p66_w0p35_lPosTri_c2 : List (List Int) := [
    [-24, 0, -18, 0, -17, 0, -17, 0, -37, 0, -19, -3, 64]
  ]
private def arrowCert_a2p66_w0p35_lPosTri : List (List Int) := arrowCert_a2p66_w0p35_lPosTri_c0 ++ arrowCert_a2p66_w0p35_lPosTri_c1 ++ arrowCert_a2p66_w0p35_lPosTri_c2
private def arrowCert_a2p66_w0p35_mNegTri_c0 : List (List Int) := [
    [8191],
    [-1, 5344],
    [-1, -1, 8191],
    [-1, -608, -1, 4382],
    [-1, -1, -1, -1, 8191],
    [-1, -542, -1, -465, -1, 4326]
  ]
private def arrowCert_a2p66_w0p35_mNegTri_c1 : List (List Int) := [
    [-1, -1, -1, -1, -1, -1, 8191],
    [-1, -702, -1, -603, -1, -536, -1, 7016],
    [-1, -1, -1, -1, -1, -1, -1, -1, 8191],
    [-1, -634, -1, -545, -1, -485, -1, -628, -1, 5896],
    [-1, -11, -1, -10, -1, -9, -1, -11, -1, -10, 8188],
    [-1, -472, -1, -405, -1, -361, -1, -467, -1, -422, -8, 5023]
  ]
private def arrowCert_a2p66_w0p35_mNegTri_c2 : List (List Int) := [
    [-1, -1170, -1, -1004, -1, -894, -1, -1159, -1, -1047, -18, -779, 12213]
  ]
private def arrowCert_a2p66_w0p35_mNegTri : List (List Int) := arrowCert_a2p66_w0p35_mNegTri_c0 ++ arrowCert_a2p66_w0p35_mNegTri_c1 ++ arrowCert_a2p66_w0p35_mNegTri_c2
private def arrowCert_a2p66_w0p35_lNegTri_c0 : List (List Int) := [
    [64],
    [0, 64],
    [0, 0, 64],
    [0, -9, 0, 64],
    [0, 0, 0, 0, 64],
    [0, -8, 0, -10, 0, 64]
  ]
private def arrowCert_a2p66_w0p35_lNegTri_c1 : List (List Int) := [
    [0, 0, 0, 0, 0, 0, 64],
    [0, -10, 0, -13, 0, -14, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 0, 64],
    [0, -9, 0, -12, 0, -13, 0, -11, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64],
    [0, -7, 0, -9, 0, -10, 0, -8, 0, -11, 0, 64]
  ]
private def arrowCert_a2p66_w0p35_lNegTri_c2 : List (List Int) := [
    [0, -17, 0, -22, 0, -24, 0, -21, 0, -28, 0, -32, 64]
  ]
private def arrowCert_a2p66_w0p35_lNegTri : List (List Int) := arrowCert_a2p66_w0p35_lNegTri_c0 ++ arrowCert_a2p66_w0p35_lNegTri_c1 ++ arrowCert_a2p66_w0p35_lNegTri_c2

/-- Exact integer-scaled `L D L^T` Arrow-Schur witness for `a = 2.66, ω = 0.35`
(`K = 24, r = 12, effDim = 13, μ ≤ 0.9999999999999999999999999999581`). -/
def arrowCert_a2p66_w0p35 : ArrowSchurIntCert where
  K := 24
  r := 12
  qA := 10000000000000000000000000000000000
  muNum := 9999999999999999999999999999581
  muDen := 10000000000000000000000000000000
  dNum := 818413890269736777561681640149271
  dDen := 1000000000000000000000000000000000
  gapNum := 181586109730263222438318359808829
  gapDen := 1000000000000000000000000000000000
  aDiagLo := arrowCert_a2p66_w0p35_aDiagLo
  aDiagHi := arrowCert_a2p66_w0p35_aDiagHi
  aOffTri := arrowCert_a2p66_w0p35_aOffTri
  bHi := arrowCert_a2p66_w0p35_bHi
  bTail := 731533263364179208995545417989440
  aCrossTail := [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]
  tailFrob := 12
  aTailBlkPos := 8441312279760288802675185708449115
  aTailBlkNeg := -7841616259467382953253377251611721
  wPos := [140737488355328, 1, 68719476736, 1, 134217728, 1, 524288, 1, 2048, 1, 64, 1, 4]
  denPosNum := 5467
  denPosDen := 1
  scalePos := 32768
  mPosTri := arrowCert_a2p66_w0p35_mPosTri
  lPosTri := arrowCert_a2p66_w0p35_lPosTri
  dPosVec := [47134, 81486, 55813, 81486, 98660, 81486, 122344, 81486, 34417, 81486, 113594, 80424, 32977]
  wNeg := [1, 2199023255552, 1, 2147483648, 1, 4194304, 1, 32768, 1, 256, 1, 8, 4]
  denNegNum := 4096
  denNegDen := 1
  scaleNeg := 32768
  mNegTri := arrowCert_a2p66_w0p35_mNegTri
  lNegTri := arrowCert_a2p66_w0p35_lNegTri
  dNegVec := [58442, 35666, 58442, 27306, 58442, 26314, 58442, 45711, 58442, 35949, 58416, 29653, 62081]

theorem arrowCert_a2p66_w0p35_valid : checkArrowSchurIntCert arrowCert_a2p66_w0p35 = true := by decide

/-- Unconditional Zero-RH strict contraction `‖T‖ < 1` for `a = 2.66, ω = 0.35`
via `int_ldl_arrow_schur_implies_strict_contraction` and kernel `by decide`. -/
theorem arrowCert_a2p66_w0p35_strict_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T P : H →L[ℂ] H) (u : Fin 24 → H) (c : H → Fin 24 → ℂ)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P)
    (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin 24, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin 24, ‖c z p‖ ^ 2)
    {d_cusp d_smooth : ℝ}
    (hc_nn : 0 ≤ d_cusp) (hs_nn : 0 ≤ d_smooth)
    (hd_ub : d_cusp + d_smooth ≤ (arrowCert_a2p66_w0p35.dNum : ℝ) / (arrowCert_a2p66_w0p35.dDen : ℝ))
    (hChannel : ∀ p : Fin 24, ‖(1 - P) (T (u p))‖ ≤ (arrowCert_a2p66_w0p35.bHi.getD p.1 0 : ℝ) / (arrowCert_a2p66_w0p35.qA : ℝ))
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hADiagLo : ∀ p : Fin 24, ((arrowCert_a2p66_w0p35.aDiagLo.getD p.1 0 : ℝ) / (arrowCert_a2p66_w0p35.qA : ℝ)) ≤ (⟪T (u p), u p⟫_ℂ).re)
    (hADiagHi : ∀ p : Fin 24, (⟪T (u p), u p⟫_ℂ).re ≤ ((arrowCert_a2p66_w0p35.aDiagHi.getD p.1 0 : ℝ) / (arrowCert_a2p66_w0p35.qA : ℝ)))
    (hAOff : ∀ p q : Fin 24, p ≠ q →
      ‖⟪T (u p), u q⟫_ℂ‖ ≤ (aOffSym arrowCert_a2p66_w0p35.aOffTri p.1 q.1 : ℝ) / (arrowCert_a2p66_w0p35.qA : ℝ)) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ :=
  int_ldl_arrow_schur_implies_strict_contraction arrowCert_a2p66_w0p35 T P u c hTSymm hIdem hPSymm hExpand hParseval
    hc_nn hs_nn hd_ub hChannel hQQ hADiagLo hADiagHi hAOff arrowCert_a2p66_w0p35_valid

private def arrowCert_a2p66_w0p25_aDiagLo_c0 : List Int := [9999999999999999999999999999246739, -9999999999999999999999998080291601, 9999999999999999999997845449032203, -9999999999999999998365857208384573, 9999999999999998978919494694620903, -9999999999999579112215822853985250, 9999999999916428924649882900565512, -9999999988723892836908743092316818, 9999998271924073122436198745081067, -9999839425202852406307350795962835, 9994799693233574365149804649078800, -9863284728617799458126118420468280, 8877883114687755067889834964992457, -8419285296206251046757990955169989, -8304087292789115248142760896178220, 8301590316818180958987829732353859, 8066388898488968470289502400779423, -7995981366127051928590940914306139, 7506408144901754025300544709610969, -7486385298713954721204311593967116, 7437262728420306946934193124566536, -7345031463626168854312618960610164, 7316620831173292059319868395704077, 7146635965954174275591694975622512, -7095602359340959300810002640926882, -6817830396168776585087724911733969, -6740712484047135629518625328123312, 6736584861178434527264210856406665, -6595283941702858293430635836474287, 6590583689304359065173729927630239, 6533333659862148110533818506379763, -6455738169022499031562156274529135, 6379479233845174139558266148732704, -6342742945800668211759043960368920, 6305295153525209511230499377767775, -6305069420879125276738056442699367]
private def arrowCert_a2p66_w0p25_aDiagLo_c1 : List Int := [6218752560424601964957361679618919, -6192624827088388187947897554512465, 6075732137622323843729799350698650, -6031281426206166842351718454724209, 5940110474357495903482474811250099, -5872138649445791652915222382836022, 5867982555244190799297018422953962, -5835427112718575583128601190550561]
private def arrowCert_a2p66_w0p25_aDiagLo : List Int := arrowCert_a2p66_w0p25_aDiagLo_c0 ++ arrowCert_a2p66_w0p25_aDiagLo_c1
private def arrowCert_a2p66_w0p25_aDiagHi_c0 : List Int := [9999999999999999999999999999246740, -9999999999999999999999998080291600, 9999999999999999999997845449032204, -9999999999999999998365857208384572, 9999999999999998978919494694620904, -9999999999999579112215822853985249, 9999999999916428924649882900565513, -9999999988723892836908743092316817, 9999998271924073122436198745081068, -9999839425202852406307350795962834, 9994799693233574365149804649078801, -9863284728617799458126118420468279, 8877883114687755067889834964992458, -8419285296206251046757990955169988, -8304087292789115248142760896178219, 8301590316818180958987829732353860, 8066388898488968470289502400779424, -7995981366127051928590940914306138, 7506408144901754025300544709610970, -7486385298713954721204311593967115, 7437262728420306946934193124566537, -7345031463626168854312618960610163, 7316620831173292059319868395704078, 7146635965954174275591694975622513, -7095602359340959300810002640926881, -6817830396168776585087724911733968, -6740712484047135629518625328123311, 6736584861178434527264210856406666, -6595283941702858293430635836474286, 6590583689304359065173729927630240, 6533333659862148110533818506379764, -6455738169022499031562156274529134, 6379479233845174139558266148732705, -6342742945800668211759043960368919, 6305295153525209511230499377767776, -6305069420879125276738056442699366]
private def arrowCert_a2p66_w0p25_aDiagHi_c1 : List Int := [6218752560424601964957361679618920, -6192624827088388187947897554512464, 6075732137622323843729799350698651, -6031281426206166842351718454724208, 5940110474357495903482474811250100, -5872138649445791652915222382836021, 5867982555244190799297018422953963, -5835427112718575583128601190550560]
private def arrowCert_a2p66_w0p25_aDiagHi : List Int := arrowCert_a2p66_w0p25_aDiagHi_c0 ++ arrowCert_a2p66_w0p25_aDiagHi_c1
private def arrowCert_a2p66_w0p25_bHi_c0 : List Int := [12535257114527948354, 609075594319482443569, 18287414713940106315987, 531406437169276246606739, 13877350880090864082830565, 248346907477625454122133210, 3524441365273104770369225726, 41314326665562578323411404379, 464357047633988400304450524517, 4845301319362622812139596857965, 21333269009172547045341738292261, 115281760046979144133588918337881, 207451474912130865991706030541435, 125293640692122702869935278935004, 22791432953327159543219128047219, 23116173096378942256356180939686, 131412371505471159164813081093834, 28379238667987920859735668478965, 133084331236798432606506586017027, 80735294000131260563754813778615, 344405728679102373780825693719745, 23164139235327953161252513033007, 194687891924306314646933359075680, 118165300546587958238668679522165, 101030265661649475884149903509871, 188183971219878344718369438329419, 145102945129975087728950688385996, 217017533773618695467442116089123, 39447930975118491782381433661888, 129357209992747750390287522327525, 124523227595530410037124980748817, 101840174860612672660867043402687, 196369509837210098371266121834192, 12875297876936218178345458377674, 7945345557017615119008503621027, 40188883145265693514949017726830]
private def arrowCert_a2p66_w0p25_bHi_c1 : List Int := [396256319075576382182365434958093, 231555450356835472222412232867535, 296958405902240136770561202568820, 69668391096467618580040987850632, 351053193840168262351702111468834, 190814661560414856026195426943517, 351519831353071896999653106965757, 581187810626276872473104143268141]
private def arrowCert_a2p66_w0p25_bHi : List Int := arrowCert_a2p66_w0p25_bHi_c0 ++ arrowCert_a2p66_w0p25_bHi_c1
private def arrowCert_a2p66_w0p25_aOffTri_c0 : List (List Int) := [
    [],
    [1],
    [1, 1],
    [1, 1, 1],
    [1, 1, 1, 1],
    [1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p66_w0p25_aOffTri_c1 : List (List Int) := [
    [1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p66_w0p25_aOffTri_c2 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p66_w0p25_aOffTri_c3 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p66_w0p25_aOffTri_c4 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p66_w0p25_aOffTri_c5 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p66_w0p25_aOffTri_c6 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p66_w0p25_aOffTri_c7 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p66_w0p25_aOffTri_c8 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p66_w0p25_aOffTri_c9 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a2p66_w0p25_aOffTri : List (List Int) := arrowCert_a2p66_w0p25_aOffTri_c0 ++ arrowCert_a2p66_w0p25_aOffTri_c1 ++ arrowCert_a2p66_w0p25_aOffTri_c2 ++ arrowCert_a2p66_w0p25_aOffTri_c3 ++ arrowCert_a2p66_w0p25_aOffTri_c4 ++ arrowCert_a2p66_w0p25_aOffTri_c5 ++ arrowCert_a2p66_w0p25_aOffTri_c6 ++ arrowCert_a2p66_w0p25_aOffTri_c7 ++ arrowCert_a2p66_w0p25_aOffTri_c8 ++ arrowCert_a2p66_w0p25_aOffTri_c9
private def arrowCert_a2p66_w0p25_mPosTri_c0 : List (List Int) := [
    [86221],
    [-1, 53403],
    [-14422, -1, 98399],
    [-1, -1, -1, 53403],
    [-10688, -1, -7614, -1, 43474],
    [-1, -1, -1, -1, -1, 53403]
  ]
private def arrowCert_a2p66_w0p25_mPosTri_c1 : List (List Int) := [
    [-10603, -1, -7553, -1, -5598, -1, 55786],
    [-1, -1, -1, -1, -1, -1, -1, 53403],
    [-10914, -1, -7775, -1, -5762, -1, -5716, -1, 71532],
    [-28, -1, -20, -1, -15, -1, -15, -1, -15, 53403],
    [-7835, -1, -5581, -1, -4136, -1, -4103, -1, -4224, -11, 53844],
    [-662, -1, -472, -1, -350, -1, -347, -1, -357, -1, -256, 53017]
  ]
private def arrowCert_a2p66_w0p25_mPosTri_c2 : List (List Int) := [
    [-4762, -1, -3392, -1, -2514, -1, -2494, -1, -2567, -7, -1843, -156, 46820],
    [-719, -1, -513, -1, -380, -1, -377, -1, -388, -1, -279, -24, -170, 49157],
    [-131, -1, -94, -1, -70, -1, -69, -1, -71, -1, -51, -5, -31, -5, 48874],
    [-531, -1, -378, -1, -281, -1, -278, -1, -287, -1, -206, -18, -125, -19, -4, 72547],
    [-3017, -1, -2149, -1, -1593, -1, -1580, -1, -1626, -5, -1168, -99, -710, -108, -20, -80, 82160],
    [-26361, -1, -18778, -1, -13916, -1, -13805, -1, -14210, -37, -10201, -862, -6200, -937, -171, -691, -3928, 72212]
  ]
private def arrowCert_a2p66_w0p25_mPosTri : List (List Int) := arrowCert_a2p66_w0p25_mPosTri_c0 ++ arrowCert_a2p66_w0p25_mPosTri_c1 ++ arrowCert_a2p66_w0p25_mPosTri_c2
private def arrowCert_a2p66_w0p25_lPosTri_c0 : List (List Int) := [
    [1024],
    [0, 1024],
    [-173, 0, 1024],
    [0, 0, 0, 1024],
    [-128, 0, -102, 0, 1024],
    [0, 0, 0, 0, 0, 1024]
  ]
private def arrowCert_a2p66_w0p25_lPosTri_c1 : List (List Int) := [
    [-127, 0, -101, 0, -200, 0, 1024],
    [0, 0, 0, 0, 0, 0, 0, 1024],
    [-131, 0, -104, 0, -206, 0, -193, 0, 1024],
    [0, 0, 0, 0, -1, 0, -1, 0, 0, 1024],
    [-94, 0, -75, 0, -148, 0, -138, 0, -133, -1, 1024],
    [-8, 0, -6, 0, -13, 0, -12, 0, -11, 0, -13, 1024]
  ]
private def arrowCert_a2p66_w0p25_lPosTri_c2 : List (List Int) := [
    [-57, 0, -45, 0, -90, 0, -84, 0, -81, 0, -91, -8, 1024],
    [-9, 0, -7, 0, -14, 0, -13, 0, -12, 0, -14, -1, -11, 1024],
    [-2, 0, -1, 0, -2, 0, -2, 0, -2, 0, -3, 0, -2, 0, 1024],
    [-6, 0, -5, 0, -10, 0, -9, 0, -9, 0, -10, -1, -8, -1, 0, 1024],
    [-36, 0, -29, 0, -57, 0, -53, 0, -51, 0, -58, -5, -45, -7, -1, -3, 1024],
    [-317, 0, -251, 0, -498, 0, -466, 0, -447, -2, -503, -46, -390, -57, -11, -29, -145, 1024]
  ]
private def arrowCert_a2p66_w0p25_lPosTri : List (List Int) := arrowCert_a2p66_w0p25_lPosTri_c0 ++ arrowCert_a2p66_w0p25_lPosTri_c1 ++ arrowCert_a2p66_w0p25_lPosTri_c2
private def arrowCert_a2p66_w0p25_mNegTri_c0 : List (List Int) := [
    [42863],
    [-1, 70205],
    [-1, -1, 42863],
    [-1, -7981, -1, 57806],
    [-1, -1, -1, -1, 42863],
    [-1, -7285, -1, -6207, -1, 57810]
  ]
private def arrowCert_a2p66_w0p25_mNegTri_c1 : List (List Int) := [
    [-1, -1, -1, -1, -1, -1, 42863],
    [-1, -4734, -1, -4034, -1, -3682, -1, 23556],
    [-1, -2, -1, -2, -1, -2, -1, -1, 42863],
    [-1, -8675, -1, -7391, -1, -6746, -1, -4384, -2, 82182],
    [-1, -75, -1, -64, -1, -59, -1, -38, -1, -70, 42852],
    [-1, -6450, -1, -5495, -1, -5016, -1, -3260, -2, -5973, -52, 70569]
  ]
private def arrowCert_a2p66_w0p25_mNegTri_c2 : List (List Int) := [
    [-1, -726, -1, -619, -1, -565, -1, -367, -1, -672, -6, -500, 40402],
    [-1, -1753, -1, -1494, -1, -1363, -1, -886, -1, -1623, -14, -1207, -136, 53876],
    [-1, -319, -1, -272, -1, -248, -1, -162, -1, -296, -3, -220, -25, -60, 58144],
    [-1, -81, -1, -69, -1, -63, -1, -41, -1, -75, -1, -56, -7, -16, -3, 39223],
    [-1, -460, -1, -392, -1, -358, -1, -233, -1, -426, -4, -317, -36, -86, -16, -4, 38697],
    [-1, -16063, -1, -13687, -1, -12493, -1, -8118, -3, -14876, -128, -11061, -1244, -3006, -547, -139, -789, 41172]
  ]
private def arrowCert_a2p66_w0p25_mNegTri : List (List Int) := arrowCert_a2p66_w0p25_mNegTri_c0 ++ arrowCert_a2p66_w0p25_mNegTri_c1 ++ arrowCert_a2p66_w0p25_mNegTri_c2
private def arrowCert_a2p66_w0p25_lNegTri_c0 : List (List Int) := [
    [1024],
    [0, 1024],
    [0, 0, 1024],
    [0, -118, 0, 1024],
    [0, 0, 0, 0, 1024],
    [0, -108, 0, -129, 0, 1024]
  ]
private def arrowCert_a2p66_w0p25_lNegTri_c1 : List (List Int) := [
    [0, 0, 0, 0, 0, 0, 1024],
    [0, -70, 0, -84, 0, -88, 0, 1024],
    [0, 0, 0, 0, 0, 0, 0, 0, 1024],
    [0, -128, 0, -154, 0, -162, 0, -307, 0, 1024],
    [0, -1, 0, -1, 0, -1, 0, -3, 0, -2, 1024],
    [0, -95, 0, -114, 0, -120, 0, -228, 0, -138, -3, 1024]
  ]
private def arrowCert_a2p66_w0p25_lNegTri_c2 : List (List Int) := [
    [0, -11, 0, -13, 0, -14, 0, -26, 0, -16, 0, -16, 1024],
    [0, -26, 0, -31, 0, -33, 0, -62, 0, -38, -1, -38, -8, 1024],
    [0, -5, 0, -6, 0, -6, 0, -11, 0, -7, 0, -7, -1, -3, 1024],
    [0, -1, 0, -1, 0, -2, 0, -3, 0, -2, 0, -2, 0, -1, 0, 1024],
    [0, -7, 0, -8, 0, -9, 0, -16, 0, -10, 0, -10, -2, -4, -1, 0, 1024],
    [0, -238, 0, -285, 0, -300, 0, -568, 0, -344, -6, -350, -74, -135, -23, -9, -50, 1024]
  ]
private def arrowCert_a2p66_w0p25_lNegTri : List (List Int) := arrowCert_a2p66_w0p25_lNegTri_c0 ++ arrowCert_a2p66_w0p25_lNegTri_c1 ++ arrowCert_a2p66_w0p25_lNegTri_c2

/-- Exact integer-scaled `L D L^T` Arrow-Schur witness for `a = 2.66, ω = 0.25`
(`K = 44, r = 17, effDim = 18, μ ≤ 0.999999999999999999999999999975`). -/
def arrowCert_a2p66_w0p25 : ArrowSchurIntCert where
  K := 44
  r := 17
  qA := 10000000000000000000000000000000000
  muNum := 9999999999999999999999999999750
  muDen := 10000000000000000000000000000000
  dNum := 835803778186419687205493524802432
  dDen := 1000000000000000000000000000000000
  gapNum := 164196221813580312794506475172568
  gapDen := 1000000000000000000000000000000000
  aDiagLo := arrowCert_a2p66_w0p25_aDiagLo
  aDiagHi := arrowCert_a2p66_w0p25_aDiagHi
  aOffTri := arrowCert_a2p66_w0p25_aOffTri
  bHi := arrowCert_a2p66_w0p25_bHi
  bTail := 1148506001613364035975549712063786
  aCrossTail := [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6]
  tailFrob := 27
  aTailBlkPos := 7506408144901754025300544709610997
  aTailBlkNeg := -7995981366127051928590940914306166
  wPos := [281474976710656, 1, 137438953472, 1, 134217728, 1, 524288, 1, 4096, 1, 64, 1, 4, 1, 1, 4, 4, 4]
  denPosNum := 26702
  denPosDen := 1
  scalePos := 33554432
  mPosTri := arrowCert_a2p66_w0p25_mPosTri
  lPosTri := arrowCert_a2p66_w0p25_lPosTri
  dPosVec := [2725963, 1675787, 3037527, 1675787, 1285211, 1675787, 1631174, 1675787, 2069948, 1675785, 1559201, 1662263, 1404454, 1538377, 1530807, 2287555, 2568901, 157183]
  wNeg := [1, 4398046511104, 1, 4294967296, 1, 8388608, 1, 32768, 1, 512, 1, 16, 1, 4, 4, 1, 1, 4]
  denNegNum := 21432
  denNegDen := 1
  scaleNeg := 33554432
  mNegTri := arrowCert_a2p66_w0p25_mNegTri
  lNegTri := arrowCert_a2p66_w0p25_lNegTri
  dNegVec := [1338489, 2213433, 1338489, 1787198, 1338489, 1763783, 1338489, 685131, 1338489, 2415823, 1338118, 2081188, 1257415, 1677294, 1827018, 1221980, 1204214, 108472]

theorem arrowCert_a2p66_w0p25_valid : checkArrowSchurIntCert arrowCert_a2p66_w0p25 = true := by decide

/-- Unconditional Zero-RH strict contraction `‖T‖ < 1` for `a = 2.66, ω = 0.25`
via `int_ldl_arrow_schur_implies_strict_contraction` and kernel `by decide`. -/
theorem arrowCert_a2p66_w0p25_strict_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T P : H →L[ℂ] H) (u : Fin 44 → H) (c : H → Fin 44 → ℂ)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P)
    (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin 44, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin 44, ‖c z p‖ ^ 2)
    {d_cusp d_smooth : ℝ}
    (hc_nn : 0 ≤ d_cusp) (hs_nn : 0 ≤ d_smooth)
    (hd_ub : d_cusp + d_smooth ≤ (arrowCert_a2p66_w0p25.dNum : ℝ) / (arrowCert_a2p66_w0p25.dDen : ℝ))
    (hChannel : ∀ p : Fin 44, ‖(1 - P) (T (u p))‖ ≤ (arrowCert_a2p66_w0p25.bHi.getD p.1 0 : ℝ) / (arrowCert_a2p66_w0p25.qA : ℝ))
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hADiagLo : ∀ p : Fin 44, ((arrowCert_a2p66_w0p25.aDiagLo.getD p.1 0 : ℝ) / (arrowCert_a2p66_w0p25.qA : ℝ)) ≤ (⟪T (u p), u p⟫_ℂ).re)
    (hADiagHi : ∀ p : Fin 44, (⟪T (u p), u p⟫_ℂ).re ≤ ((arrowCert_a2p66_w0p25.aDiagHi.getD p.1 0 : ℝ) / (arrowCert_a2p66_w0p25.qA : ℝ)))
    (hAOff : ∀ p q : Fin 44, p ≠ q →
      ‖⟪T (u p), u q⟫_ℂ‖ ≤ (aOffSym arrowCert_a2p66_w0p25.aOffTri p.1 q.1 : ℝ) / (arrowCert_a2p66_w0p25.qA : ℝ)) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ :=
  int_ldl_arrow_schur_implies_strict_contraction arrowCert_a2p66_w0p25 T P u c hTSymm hIdem hPSymm hExpand hParseval
    hc_nn hs_nn hd_ub hChannel hQQ hADiagLo hADiagHi hAOff arrowCert_a2p66_w0p25_valid

private def arrowCert_a3p02_w0p35_bktOf_c0 : List ℕ := [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 16, 17, 16, 17, 16, 17, 16, 17, 18, 17, 18, 17, 18, 18, 17, 19, 18, 19]
private def arrowCert_a3p02_w0p35_bktOf_c1 : List ℕ := [18, 19, 18, 19, 18, 19, 18, 20, 19, 20, 19, 20]
private def arrowCert_a3p02_w0p35_bktOf : List ℕ := arrowCert_a3p02_w0p35_bktOf_c0 ++ arrowCert_a3p02_w0p35_bktOf_c1
private def arrowCert_a3p02_w0p35_aDiagLo_c0 : List Int := [999999999999999999999999999999999999997061721, -999999999999999999999999999999999987417797433, 999999999999999999999999999999974276672084797, -999999999999999999999999999964283109678172004, 999999999999999999999999957377836439131112929, -999999999999999999999961768070770193765848258, 999999999999999999983072891329949258168521410, -999999999999999995676344113733852707686017618, 999999999999998741429713000796782807861041458, -999999999999658209101941376296743149866070027, 999999999958656134020014102733856080433295265, -999999996301503296853513057555864392705898547, 999999620700918316163482898442475592261725105, -999976372873813670399379552956623473020796315, 999172484609466016929125363150897171259526416, -982329466050791675495577706887375028217108822, 861308772071301741219806382639046366211589565, -791296008431112130409129274341995665388566988, 789375358732702398427084652730235927443438634, -774696847173891811544335932058820720827170986, 765581430278012913512831445197283746989513478, -756633903846453313153665135286708227167344404, 742915124332973400562851578802795771632613890, -729847888422591050938772767414929463463612697, 724666138184017554060464242364629556024541491, -706250278600480896965010247446673289737070363, 668109198239971138653288279378282597548986260, -656293325958872191918385926005443811376906005, 655821712560826004482395113390614615644368243, -647690648532549402763668462948303146192067048, 645863695084346611995250693719306928450757671, 625788342100486391675252343078571670913509692, -625748961201044530329723322749568510254404687, -601999507506594569672777153423924789609205849, 593011431689503865272101728710398902235466378, -561604422019683666993690405406718481453320531]
private def arrowCert_a3p02_w0p35_aDiagLo_c1 : List Int := [560550615577327179509283663730894153083621245, -560456988807325379968642320628642282349523233, 546687429002078653545717890285498076544643345, -544452098301830727240637784463323925571814664, 542879977053660692707315546473293743779755472, -541904247828603994449182603506356870926659557, 536046021871129896618864103116058915275169477, 520818559218010408603178508454675880713376738, -519666190249505445966692538855983252496444563, 517429705539801010831898390065584428102241236, -516170418251276164212002340252284266654828475, 496412394127740775253637081364791016737531507]
private def arrowCert_a3p02_w0p35_aDiagLo : List Int := arrowCert_a3p02_w0p35_aDiagLo_c0 ++ arrowCert_a3p02_w0p35_aDiagLo_c1
private def arrowCert_a3p02_w0p35_aDiagHi_c0 : List Int := [999999999999999999999999999999999999997061722, -999999999999999999999999999999999987417797432, 999999999999999999999999999999974276672084798, -999999999999999999999999999964283109678172003, 999999999999999999999999957377836439131112930, -999999999999999999999961768070770193765848257, 999999999999999999983072891329949258168521411, -999999999999999995676344113733852707686017617, 999999999999998741429713000796782807861041459, -999999999999658209101941376296743149866070026, 999999999958656134020014102733856080433295266, -999999996301503296853513057555864392705898546, 999999620700918316163482898442475592261725106, -999976372873813670399379552956623473020796314, 999172484609466016929125363150897171259526417, -982329466050791675495577706887375028217108821, 861308772071301741219806382639046366211589566, -791296008431112130409129274341995665388566987, 789375358732702398427084652730235927443438635, -774696847173891811544335932058820720827170985, 765581430278012913512831445197283746989513479, -756633903846453313153665135286708227167344403, 742915124332973400562851578802795771632613891, -729847888422591050938772767414929463463612696, 724666138184017554060464242364629556024541492, -706250278600480896965010247446673289737070362, 668109198239971138653288279378282597548986261, -656293325958872191918385926005443811376906004, 655821712560826004482395113390614615644368244, -647690648532549402763668462948303146192067047, 645863695084346611995250693719306928450757672, 625788342100486391675252343078571670913509693, -625748961201044530329723322749568510254404686, -601999507506594569672777153423924789609205848, 593011431689503865272101728710398902235466379, -561604422019683666993690405406718481453320530]
private def arrowCert_a3p02_w0p35_aDiagHi_c1 : List Int := [560550615577327179509283663730894153083621246, -560456988807325379968642320628642282349523232, 546687429002078653545717890285498076544643346, -544452098301830727240637784463323925571814663, 542879977053660692707315546473293743779755473, -541904247828603994449182603506356870926659556, 536046021871129896618864103116058915275169478, 520818559218010408603178508454675880713376739, -519666190249505445966692538855983252496444562, 517429705539801010831898390065584428102241237, -516170418251276164212002340252284266654828474, 496412394127740775253637081364791016737531508]
private def arrowCert_a3p02_w0p35_aDiagHi : List Int := arrowCert_a3p02_w0p35_aDiagHi_c0 ++ arrowCert_a3p02_w0p35_aDiagHi_c1
private def arrowCert_a3p02_w0p35_bHi_c0 : List Int := [7929152702553049014375360, 510886566105002769254460285, 21942165193504688498949373656, 814323959208725457364573093692, 30143024204519580243589315041164, 881004878324588866668016132905892, 16697966970989953689382259022183009, 264227254073212876169797720279777452, 4642070627484966729486596782202541606, 74588733030964409066412851489006733799, 784643508235246316394427717444500914054, 7296941728440783891066096540219535367475, 70556506673615775020629468223150383508897, 557953391465364374674745057714370808290586, 2999955706140868041362898860986611244108972, 12184468556089635149714984083467931030906419, 28209275877099661288584892085606136260990088, 2671349997797625895703410746564150802581527, 5786127908556381109394443871098732326638091, 8036832933882592236317622642649629211122731, 13332189335453217506262212503102630164355557, 4924422979525649438315634073065012026491697, 12933095958299739781217157441708323365101103, 9622330884710059343605002605356487295126661, 4511082638396000212675979409232350305246976, 16406298001949107274238065589262918616129907, 30702717381325302722877844966046472108145675, 5981521528431274053938142672343983312127968, 14885236130719545398628172264234179952202721, 14335433532385451393898776852644454294272902, 1660871006948558300106973260061196956214221, 17333267817325526950468614231841199515243398, 27544374503674283869797358342734218869814894, 11811865815754393800181177209344662895222651, 29051394526697187894904734158546140424336289, 12381920434894561596532110783109108199406199]
private def arrowCert_a3p02_w0p35_bHi_c1 : List Int := [12916133927786913921961467488552831677969288, 22694166991460869230468149855580353500931286, 11119561254399024827423399727099675606126232, 4420092812868603437078551876723889152532308, 6789078893602491549781535487615270634554618, 25036589535142795240390972759466178450427486, 23022605385001989786383130247558115069980358, 119668047717648695440499171069692367039714832, 47123472442831540712923713852304906034962627, 53893397442653420724405372291797757831118637, 120993021728382517374011814398309341083885917, 18597466175228196401188297201308973786125576]
private def arrowCert_a3p02_w0p35_bHi : List Int := arrowCert_a3p02_w0p35_bHi_c0 ++ arrowCert_a3p02_w0p35_bHi_c1
private def arrowCert_a3p02_w0p35_bEff : List Int := [7929152702553049014375360, 510886566105002769254460285, 21942165193504688498949373656, 814323959208725457364573093692, 30143024204519580243589315041164, 881004878324588866668016132905892, 16697966970989953689382259022183009, 264227254073212876169797720279777452, 4642070627484966729486596782202541606, 74588733030964409066412851489006733799, 784643508235246316394427717444500914054, 7296941728440783891066096540219535367475, 70556506673615775020629468223150383508897, 557953391465364374674745057714370808290586, 2999955706140868041362898860986611244108972, 12184468556089635149714984083467931030906419, 34563052987227434651698708375768692715714679, 38179947918219425541291606440137759933032621, 56373880547709518084613001250503201643885040, 135329813201683319321709219137629752552835083, 132554915716483348738462733820037308884520435]
private def arrowCert_a3p02_w0p35_intraFrob : List Int := [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 8, 9, 7, 3]
private def arrowCert_a3p02_w0p35_aEffLo : List Int := [999999999999999999999999999999999999997061721, -999999999999999999999999999999999987417797433, 999999999999999999999999999999974276672084797, -999999999999999999999999999964283109678172004, 999999999999999999999999957377836439131112929, -999999999999999999999961768070770193765848258, 999999999999999999983072891329949258168521410, -999999999999999995676344113733852707686017618, 999999999999998741429713000796782807861041458, -999999999999658209101941376296743149866070027, 999999999958656134020014102733856080433295265, -999999996301503296853513057555864392705898547, 999999620700918316163482898442475592261725105, -999976372873813670399379552956623473020796315, 999172484609466016929125363150897171259526416, -982329466050791675495577706887375028217108822, 724666138184017554060464242364629556024541486, -791296008431112130409129274341995665388566996, 536046021871129896618864103116058915275169468, -601999507506594569672777153423924789609205856, 496412394127740775253637081364791016737531504]
private def arrowCert_a3p02_w0p35_aEffHi : List Int := [999999999999999999999999999999999999997061722, -999999999999999999999999999999999987417797432, 999999999999999999999999999999974276672084798, -999999999999999999999999999964283109678172003, 999999999999999999999999957377836439131112930, -999999999999999999999961768070770193765848257, 999999999999999999983072891329949258168521411, -999999999999999995676344113733852707686017617, 999999999999998741429713000796782807861041459, -999999999999658209101941376296743149866070026, 999999999958656134020014102733856080433295266, -999999996301503296853513057555864392705898546, 999999620700918316163482898442475592261725106, -999976372873813670399379552956623473020796314, 999172484609466016929125363150897171259526417, -982329466050791675495577706887375028217108821, 861308772071301741219806382639046366211589571, -625748961201044530329723322749568510254404678, 668109198239971138653288279378282597548986270, -516170418251276164212002340252284266654828467, 520818559218010408603178508454675880713376742]
private def arrowCert_a3p02_w0p35_wPos : List Int := [36893488147419103232, 1, 9007199254740992, 1, 8796093022208, 1, 8589934592, 1, 33554432, 1, 262144, 1, 2048, 1, 64, 1, 4, 1, 2, 1, 2]
private def arrowCert_a3p02_w0p35_dPosVec : List Int := [4320200, 2389384, 2242364, 2389384, 3459079, 2389384, 1308007, 2389384, 1455608, 2389384, 2955168, 2389384, 1633375, 2389381, 3545623, 2365480, 2338681, 1907627, 1330492, 1388838, 231090]
private def arrowCert_a3p02_w0p35_wNeg : List Int := [1, 576460752303423488, 1, 281474976710656, 1, 274877906944, 1, 536870912, 1, 2097152, 1, 32768, 1, 256, 1, 8, 1, 4, 1, 2, 1]
private def arrowCert_a3p02_w0p35_dNegVec : List Int := [671512, 1281816, 671512, 861766, 671512, 858897, 671512, 364372, 671512, 435764, 671512, 1180447, 671512, 445213, 671203, 333393, 571097, 1029477, 495538, 157013, 194720]
private def arrowCert_a3p02_w0p35_aEffOffTri_c0 : List (List Int) := [
    [],
    [1],
    [1, 1],
    [1, 1, 1],
    [1, 1, 1, 1],
    [1, 1, 1, 1, 1]
  ]
private def arrowCert_a3p02_w0p35_aEffOffTri_c1 : List (List Int) := [
    [1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a3p02_w0p35_aEffOffTri_c2 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
    [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 7]
  ]
private def arrowCert_a3p02_w0p35_aEffOffTri_c3 : List (List Int) := [
    [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 7, 9],
    [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 6, 8, 8],
    [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 5, 6, 5]
  ]
private def arrowCert_a3p02_w0p35_aEffOffTri : List (List Int) := arrowCert_a3p02_w0p35_aEffOffTri_c0 ++ arrowCert_a3p02_w0p35_aEffOffTri_c1 ++ arrowCert_a3p02_w0p35_aEffOffTri_c2 ++ arrowCert_a3p02_w0p35_aEffOffTri_c3
private def arrowCert_a3p02_w0p35_mPosTri_c0 : List (List Int) := [
    [136213],
    [-1, 75875],
    [-10479, -1, 72094],
    [-1, -1, -1, 75875],
    [-14058, -1, -9498, -1, 112367],
    [-1, -1, -1, -1, -1, 75875]
  ]
private def arrowCert_a3p02_w0p35_mPosTri_c1 : List (List Int) := [
    [-7605, -1, -5138, -1, -6893, -1, 43655],
    [-1, -1, -1, -1, -1, -1, -1, 75875],
    [-8259, -1, -5580, -1, -7486, -1, -4050, -1, 49361],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, 75875],
    [-10906, -1, -7368, -1, -9885, -1, -5348, -1, -5807, -1, 100118],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 75875]
  ]
private def arrowCert_a3p02_w0p35_mPosTri_c2 : List (List Int) := [
    [-7662, -1, -5177, -1, -6944, -1, -3757, -1, -4080, -1, -5387, -1, 56571],
    [-30, -1, -20, -1, -27, -1, -15, -1, -16, -1, -21, -1, -15, 75875],
    [-10180, -1, -6878, -1, -9227, -1, -4992, -1, -5421, -1, -7158, -1, -5029, -20, 121909],
    [-647, -1, -437, -1, -586, -1, -317, -1, -344, -1, -455, -1, -320, -2, -424, 75178],
    [-7331, -1, -4953, -1, -6644, -1, -3595, -1, -3903, -1, -5155, -1, -3621, -14, -4811, -306, 80722],
    [-2025, -1, -1368, -1, -1835, -1, -993, -1, -1078, -1, -1424, -1, -1000, -4, -1329, -85, -957, 61413]
  ]
private def arrowCert_a3p02_w0p35_mPosTri_c3 : List (List Int) := [
    [-5978, -1, -4039, -1, -5419, -1, -2932, -1, -3183, -1, -4204, -1, -2953, -12, -3924, -249, -2826, -781, 48061],
    [-7176, -1, -4848, -1, -6504, -1, -3519, -1, -3821, -1, -5046, -1, -3545, -14, -4710, -299, -3391, -937, -2766, 54201],
    [-14057, -1, -9497, -1, -12740, -1, -6892, -1, -7485, -1, -9884, -1, -6944, -27, -9226, -586, -6643, -1835, -5418, -6503, 59978]
  ]
private def arrowCert_a3p02_w0p35_mPosTri : List (List Int) := arrowCert_a3p02_w0p35_mPosTri_c0 ++ arrowCert_a3p02_w0p35_mPosTri_c1 ++ arrowCert_a3p02_w0p35_mPosTri_c2 ++ arrowCert_a3p02_w0p35_mPosTri_c3
private def arrowCert_a3p02_w0p35_lPosTri_c0 : List (List Int) := [
    [1024],
    [0, 1024],
    [-79, 0, 1024],
    [0, 0, 0, 1024],
    [-107, 0, -155, 0, 1024],
    [0, 0, 0, 0, 0, 1024]
  ]
private def arrowCert_a3p02_w0p35_lPosTri_c1 : List (List Int) := [
    [-58, 0, -84, 0, -81, 0, 1024],
    [0, 0, 0, 0, 0, 0, 0, 1024],
    [-63, 0, -91, 0, -88, 0, -144, 0, 1024],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 1024],
    [-83, 0, -120, 0, -116, 0, -190, 0, -210, 0, 1024],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1024]
  ]
private def arrowCert_a3p02_w0p35_lPosTri_c2 : List (List Int) := [
    [-58, 0, -84, 0, -82, 0, -134, 0, -148, 0, -111, 0, 1024],
    [0, 0, 0, 0, 0, 0, -1, 0, -1, 0, 0, 0, -1, 1024],
    [-77, 0, -112, 0, -108, 0, -178, 0, -196, 0, -147, 0, -216, -1, 1024],
    [-5, 0, -7, 0, -7, 0, -11, 0, -12, 0, -9, 0, -14, 0, -10, 1024],
    [-56, 0, -81, 0, -78, 0, -128, 0, -141, 0, -106, 0, -156, 0, -110, -12, 1024],
    [-15, 0, -22, 0, -22, 0, -35, 0, -39, 0, -29, 0, -43, 0, -30, -3, -38, 1024]
  ]
private def arrowCert_a3p02_w0p35_lPosTri_c3 : List (List Int) := [
    [-45, 0, -66, 0, -64, 0, -104, 0, -115, 0, -87, 0, -127, 0, -90, -10, -113, -43, 1024],
    [-54, 0, -79, 0, -76, 0, -125, 0, -138, 0, -104, 0, -152, 0, -108, -12, -136, -52, -224, 1024],
    [-107, 0, -155, 0, -150, 0, -245, 0, -271, 0, -203, 0, -298, -1, -212, -23, -266, -102, -439, -597, 1024]
  ]
private def arrowCert_a3p02_w0p35_lPosTri : List (List Int) := arrowCert_a3p02_w0p35_lPosTri_c0 ++ arrowCert_a3p02_w0p35_lPosTri_c1 ++ arrowCert_a3p02_w0p35_lPosTri_c2 ++ arrowCert_a3p02_w0p35_lPosTri_c3
private def arrowCert_a3p02_w0p35_mNegTri_c0 : List (List Int) := [
    [43177],
    [-1, 81321],
    [-1, -1, 43177],
    [-1, -6963, -1, 55673],
    [-1, -1, -1, -1, 43177],
    [-1, -7356, -1, -5725, -1, 56316]
  ]
private def arrowCert_a3p02_w0p35_mNegTri_c1 : List (List Int) := [
    [-1, -1, -1, -1, -1, -1, 43177],
    [-1, -4309, -1, -3354, -1, -3544, -1, 24828],
    [-1, -1, -1, -1, -1, -1, -1, -1, 43177],
    [-1, -4752, -1, -3698, -1, -3907, -1, -2289, -1, 29929],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 43177],
    [-1, -7263, -1, -5653, -1, -5973, -1, -3499, -1, -3858, -1, 79838]
  ]
private def arrowCert_a3p02_w0p35_mNegTri_c2 : List (List Int) := [
    [-1, -3, -1, -2, -1, -2, -1, -2, -1, -2, -1, -2, 43177],
    [-1, -4339, -1, -3377, -1, -3568, -1, -2090, -1, -2305, -1, -3523, -2, 31324],
    [-1, -92, -1, -71, -1, -75, -1, -44, -1, -49, -1, -74, -1, -45, 43159],
    [-1, -2961, -1, -2305, -1, -2435, -1, -1427, -1, -1573, -1, -2404, -1, -1436, -31, 23435],
    [-1, -1050, -1, -818, -1, -864, -1, -506, -1, -558, -1, -853, -1, -510, -11, -348, 37110],
    [-1, -4639, -1, -3611, -1, -3815, -1, -2235, -1, -2464, -1, -3767, -2, -2250, -48, -1536, -545, 69685]
  ]
private def arrowCert_a3p02_w0p35_mNegTri_c3 : List (List Int) := [
    [-1, -1713, -1, -1333, -1, -1409, -1, -825, -1, -910, -1, -1391, -1, -831, -18, -567, -201, -888, 32833],
    [-1, -8222, -1, -6399, -1, -6761, -1, -3960, -1, -4367, -1, -6675, -2, -3988, -84, -2722, -965, -4264, -1574, 26814],
    [-1, -4027, -1, -3134, -1, -3311, -1, -1940, -1, -2139, -1, -3269, -1, -1953, -42, -1333, -473, -2088, -771, -3701, 30493]
  ]
private def arrowCert_a3p02_w0p35_mNegTri : List (List Int) := arrowCert_a3p02_w0p35_mNegTri_c0 ++ arrowCert_a3p02_w0p35_mNegTri_c1 ++ arrowCert_a3p02_w0p35_mNegTri_c2 ++ arrowCert_a3p02_w0p35_mNegTri_c3
private def arrowCert_a3p02_w0p35_lNegTri_c0 : List (List Int) := [
    [256],
    [0, 256],
    [0, 0, 256],
    [0, -22, 0, 256],
    [0, 0, 0, 0, 256],
    [0, -24, 0, -30, 0, 256]
  ]
private def arrowCert_a3p02_w0p35_lNegTri_c1 : List (List Int) := [
    [0, 0, 0, 0, 0, 0, 256],
    [0, -14, 0, -18, 0, -21, 0, 256],
    [0, 0, 0, 0, 0, 0, 0, 0, 256],
    [0, -15, 0, -20, 0, -23, 0, -36, 0, 256],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 256],
    [0, -23, 0, -30, 0, -35, 0, -55, 0, -58, 0, 256]
  ]
private def arrowCert_a3p02_w0p35_lNegTri_c2 : List (List Int) := [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 256],
    [0, -14, 0, -18, 0, -21, 0, -33, 0, -34, 0, -22, 0, 256],
    [0, 0, 0, 0, 0, 0, 0, -1, 0, -1, 0, 0, 0, -1, 256],
    [0, -9, 0, -12, 0, -14, 0, -23, 0, -23, 0, -15, 0, -28, 0, 256],
    [0, -3, 0, -4, 0, -5, 0, -8, 0, -8, 0, -5, 0, -10, 0, -10, 256],
    [0, -15, 0, -19, 0, -22, 0, -35, 0, -37, 0, -24, 0, -43, -1, -46, -11, 256]
  ]
private def arrowCert_a3p02_w0p35_lNegTri_c3 : List (List Int) := [
    [0, -5, 0, -7, 0, -8, 0, -13, 0, -14, 0, -9, 0, -16, 0, -17, -4, -10, 256],
    [0, -26, 0, -34, 0, -40, 0, -63, 0, -65, 0, -42, 0, -77, -1, -81, -19, -46, -39, 256],
    [0, -13, 0, -17, 0, -20, 0, -31, 0, -32, 0, -21, 0, -38, -1, -40, -9, -23, -19, -298, 256]
  ]
private def arrowCert_a3p02_w0p35_lNegTri : List (List Int) := arrowCert_a3p02_w0p35_lNegTri_c0 ++ arrowCert_a3p02_w0p35_lNegTri_c1 ++ arrowCert_a3p02_w0p35_lNegTri_c2 ++ arrowCert_a3p02_w0p35_lNegTri_c3

/-- Exact bucket-compressed integer `L D L^T` Arrow-Schur witness for `a = 3.02, ω = 0.35`
(`K = 48, effDim = 21, μ ≤ 0.9999999999999999999999999999999999999999999`). -/
def arrowCert_a3p02_w0p35 : ArrowSchurBucketCert where
  K := 48
  n := 21
  bktOf := arrowCert_a3p02_w0p35_bktOf
  qA := 1000000000000000000000000000000000000000000000
  muNum := 9999999999999999999999999999999999999999999
  muDen := 10000000000000000000000000000000000000000000
  dNum := 79067837249514923091074128082912696527384533
  dDen := 100000000000000000000000000000000000000000000
  gapNum := 20932162750485076908925871917087303472615457
  gapDen := 100000000000000000000000000000000000000000000
  aOffCap := 1
  aDiagLo := arrowCert_a3p02_w0p35_aDiagLo
  aDiagHi := arrowCert_a3p02_w0p35_aDiagHi
  bHi := arrowCert_a3p02_w0p35_bHi
  bEff := arrowCert_a3p02_w0p35_bEff
  intraFrob := arrowCert_a3p02_w0p35_intraFrob
  aEffLo := arrowCert_a3p02_w0p35_aEffLo
  aEffHi := arrowCert_a3p02_w0p35_aEffHi
  aEffOffTri := arrowCert_a3p02_w0p35_aEffOffTri
  wPos := arrowCert_a3p02_w0p35_wPos
  denPosNum := 37938
  denPosDen := 1
  scalePos := 33554432
  mPosTri := arrowCert_a3p02_w0p35_mPosTri
  lPosTri := arrowCert_a3p02_w0p35_lPosTri
  dPosVec := arrowCert_a3p02_w0p35_dPosVec
  wNeg := arrowCert_a3p02_w0p35_wNeg
  denNegNum := 21589
  denNegDen := 1
  scaleNeg := 1048576
  mNegTri := arrowCert_a3p02_w0p35_mNegTri
  lNegTri := arrowCert_a3p02_w0p35_lNegTri
  dNegVec := arrowCert_a3p02_w0p35_dNegVec

private theorem arrowCert_a3p02_w0p35_metaScalars : checkBktScalars arrowCert_a3p02_w0p35 = true := by decide
private theorem arrowCert_a3p02_w0p35_metaVecs : checkBktVecs arrowCert_a3p02_w0p35 = true := by decide
private theorem arrowCert_a3p02_w0p35_metaEff : checkBktEffMeta arrowCert_a3p02_w0p35 = true := by decide
private theorem arrowCert_a3p02_w0p35_meta : checkBktMeta arrowCert_a3p02_w0p35 = true := by
  simp only [checkBktMeta, Bool.and_eq_true]
  exact ⟨⟨arrowCert_a3p02_w0p35_metaScalars, arrowCert_a3p02_w0p35_metaVecs⟩, arrowCert_a3p02_w0p35_metaEff⟩
private theorem arrowCert_a3p02_w0p35_diag : checkBktDiag arrowCert_a3p02_w0p35 = true := by decide
private theorem arrowCert_a3p02_w0p35_bsum : checkBktBSum arrowCert_a3p02_w0p35 = true := by decide
private theorem arrowCert_a3p02_w0p35_frob : checkBktFrob arrowCert_a3p02_w0p35 = true := by decide
private theorem arrowCert_a3p02_w0p35_posDef : checkBktPosDef arrowCert_a3p02_w0p35 = true := by decide
private theorem arrowCert_a3p02_w0p35_posDom : checkBktPosDom arrowCert_a3p02_w0p35 = true := by decide
private theorem arrowCert_a3p02_w0p35_negDef : checkBktNegDef arrowCert_a3p02_w0p35 = true := by decide
private theorem arrowCert_a3p02_w0p35_negDom : checkBktNegDom arrowCert_a3p02_w0p35 = true := by decide

theorem arrowCert_a3p02_w0p35_valid : checkArrowSchurBucketCert arrowCert_a3p02_w0p35 = true := by
  simp only [checkArrowSchurBucketCert, Bool.and_eq_true]
  exact ⟨⟨⟨⟨⟨⟨⟨arrowCert_a3p02_w0p35_meta, arrowCert_a3p02_w0p35_diag⟩, arrowCert_a3p02_w0p35_bsum⟩, arrowCert_a3p02_w0p35_frob⟩,
    arrowCert_a3p02_w0p35_posDef⟩, arrowCert_a3p02_w0p35_posDom⟩, arrowCert_a3p02_w0p35_negDef⟩, arrowCert_a3p02_w0p35_negDom⟩

/-- Unconditional Zero-RH strict contraction `‖T‖ < 1` for `a = 3.02, ω = 0.35`
via `int_ldl_bucket_arrow_schur_implies_strict_contraction` and kernel `by decide`. -/
theorem arrowCert_a3p02_w0p35_strict_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T P : H →L[ℂ] H) (u : Fin 48 → H) (c : H → Fin 48 → ℂ)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P)
    (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin 48, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin 48, ‖c z p‖ ^ 2)
    {d_cusp d_smooth : ℝ}
    (hc_nn : 0 ≤ d_cusp) (hs_nn : 0 ≤ d_smooth)
    (hd_ub : d_cusp + d_smooth ≤ (arrowCert_a3p02_w0p35.dNum : ℝ) / (arrowCert_a3p02_w0p35.dDen : ℝ))
    (hChannel : ∀ p : Fin 48, ‖(1 - P) (T (u p))‖ ≤ (arrowCert_a3p02_w0p35.bHi.getD p.1 0 : ℝ) / (arrowCert_a3p02_w0p35.qA : ℝ))
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hADiagLo : ∀ p : Fin 48, ((arrowCert_a3p02_w0p35.aDiagLo.getD p.1 0 : ℝ) / (arrowCert_a3p02_w0p35.qA : ℝ)) ≤ (⟪T (u p), u p⟫_ℂ).re)
    (hADiagHi : ∀ p : Fin 48, (⟪T (u p), u p⟫_ℂ).re ≤ ((arrowCert_a3p02_w0p35.aDiagHi.getD p.1 0 : ℝ) / (arrowCert_a3p02_w0p35.qA : ℝ)))
    (hAOff : ∀ p q : Fin 48, p ≠ q →
      ‖⟪T (u p), u q⟫_ℂ‖ ≤ (arrowCert_a3p02_w0p35.aOffCap : ℝ) / (arrowCert_a3p02_w0p35.qA : ℝ)) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ :=
  int_ldl_bucket_arrow_schur_implies_strict_contraction arrowCert_a3p02_w0p35 T P u c hTSymm hIdem hPSymm hExpand hParseval
    hc_nn hs_nn hd_ub hChannel hQQ hADiagLo hADiagHi hAOff arrowCert_a3p02_w0p35_valid

private def arrowCert_a3p02_w0p25_bktOf_c0 : List ℕ := [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 16, 17, 18, 17, 18, 17, 18, 17, 19, 19, 17, 17, 19, 17, 19, 17, 19, 17]
private def arrowCert_a3p02_w0p25_bktOf_c1 : List ℕ := [19, 20, 20, 19, 21, 20, 21, 20, 21, 20, 21, 20, 21, 20, 21, 20, 22, 23, 22, 23, 22, 22, 23, 23, 22, 23, 24, 23, 24, 23, 24, 24, 23, 24, 23, 23]
private def arrowCert_a3p02_w0p25_bktOf_c2 : List ℕ := [24, 23, 24, 23, 24, 23, 24, 23, 24, 23, 24, 23]
private def arrowCert_a3p02_w0p25_bktOf : List ℕ := arrowCert_a3p02_w0p25_bktOf_c0 ++ arrowCert_a3p02_w0p25_bktOf_c1 ++ arrowCert_a3p02_w0p25_bktOf_c2
private def arrowCert_a3p02_w0p25_aDiagLo_c0 : List Int := [999999999999999999999999999999999999998233647, -999999999999999999999999999999999992449502901, 999999999999999999999999999999984603894231276, -999999999999999999999999999978497107362292289, 999999999999999999999999973976815894184906805, -999999999999999999999976246475032002841728850, 999999999999999999989338570717680472300244940, -999999999999999997298581945516215733104309987, 999999999999999218863971550086067811681628846, -999999999999783386623819604892884887592244913, 999999999973486637711429472401916440085300469, -999999997629466417626373355065118127211097405, 999999753798562029304975951164182111131199497, -999984521817452113422996078783930255537064002, 999450298656808977981151133374975743166357353, -988098226454472029994356049022004445804501718, 901759411804418522947356624037153949525365312, -847968728748272550058997021931721043385170951, 846502343271944323660898584557837692152216786, -835528898740452643711286670816272770629147597, 829575071118511105458773507336874613168831759, -820175000389385176490701467749843523044864569, 810303682836919858853837830220340549656962043, -800338392689804300949675600115740644913890916, 793959593702320976692849984698596966595775053, -781300814826863429967008819452650171499725346, 753185004604793646116425853410448979073499230, 741701003497988963470883779905268672071709240, -741550678491326215311216298408437086733656327, -733837177190051285825310193513519802494903469, 731453101462634782472595523598571948015204599, -719426378945849327727571556873706859513664638, 718155066953396676376593049188291720436988892, -696678649048242871904580425163928137116365562, 695140713893621712422835112346478921829147557, -682625845670201894655649993721486344199805731]
private def arrowCert_a3p02_w0p25_aDiagLo_c1 : List Int := [680202613424034726929169063690693020156418076, -662400914826129398802550344318791736109334991, -661214337490370277801312231202064153080239764, 660986471726015712610922853656448361498793780, 651141892442076349967966687401207840220706912, -650342529914251536680681937554386771471347455, 649383122747323508401869052411830262884956140, -647429641548904543977178329874235546993431328, 646225341174808190574224282694930068033014327, -644893848627383507805262401535955259085380905, 640027771841640413167497937847112225415031559, -626039393624305828361210171062395770519432533, 625018203219741431753019287538484953031884124, -608777282813893586643832705172705224292423318, 606298906818981780109312932686628308954493146, -605444491944941053414105271849401284178919431, 604015787183274763791163495570982087198679133, -600773364571321610250820639677908176290885145, 599601767092813852150379606908871739902700397, -595973204924750695050437228786223045394215007, 595945785479522683690723281027884239310134843, 589905175530831897165559278697685860559194870, -589870239976540841417851983424891625947087688, -587743179212873523842441405082006983695239040, 584328861460600063461607457635144271823669932, -575966107740468947127673616209066276279220056, 573967397255721741753486519344558798210690182, -573573494199761745848434568503170382378571855, 562207498578683914975541949692112717457109114, -559960783284268862189733411039365091798671510, 558922808404621264458162397061554282512979703, 556574935667181000758817236389169741368951584, -556432254201764492871498968989221239383812586, 555087562895806508586738530480276197256521844, -553857687739818147202197945375334560198828851, -548775555018875368939273974651316310207687954]
private def arrowCert_a3p02_w0p25_aDiagLo_c2 : List Int := [545373187817130948090301387308953791311869009, -544867144158908256157978054512372547556011593, 541848735473888362320310379196300576102631458, -540935403751814720786085546694176125407864387, 540439889328417264272878405423297602253886498, -537398947456346173722052072039972824425084069, 533749919364367102918827581893944409304986642, -533326445395532988471196971036844303502709528, 531977847232100675000245240395896004551110677, -530742251227601612952760601325380024267123467, 528947869925087737499201335365164273789384502, -528664401114962108925261540213250856684438314]
private def arrowCert_a3p02_w0p25_aDiagLo : List Int := arrowCert_a3p02_w0p25_aDiagLo_c0 ++ arrowCert_a3p02_w0p25_aDiagLo_c1 ++ arrowCert_a3p02_w0p25_aDiagLo_c2
private def arrowCert_a3p02_w0p25_aDiagHi_c0 : List Int := [999999999999999999999999999999999999998233648, -999999999999999999999999999999999992449502900, 999999999999999999999999999999984603894231277, -999999999999999999999999999978497107362292288, 999999999999999999999999973976815894184906806, -999999999999999999999976246475032002841728849, 999999999999999999989338570717680472300244941, -999999999999999997298581945516215733104309986, 999999999999999218863971550086067811681628847, -999999999999783386623819604892884887592244912, 999999999973486637711429472401916440085300470, -999999997629466417626373355065118127211097404, 999999753798562029304975951164182111131199498, -999984521817452113422996078783930255537064001, 999450298656808977981151133374975743166357354, -988098226454472029994356049022004445804501717, 901759411804418522947356624037153949525365313, -847968728748272550058997021931721043385170950, 846502343271944323660898584557837692152216787, -835528898740452643711286670816272770629147596, 829575071118511105458773507336874613168831760, -820175000389385176490701467749843523044864568, 810303682836919858853837830220340549656962044, -800338392689804300949675600115740644913890915, 793959593702320976692849984698596966595775054, -781300814826863429967008819452650171499725345, 753185004604793646116425853410448979073499231, 741701003497988963470883779905268672071709241, -741550678491326215311216298408437086733656326, -733837177190051285825310193513519802494903468, 731453101462634782472595523598571948015204600, -719426378945849327727571556873706859513664637, 718155066953396676376593049188291720436988893, -696678649048242871904580425163928137116365561, 695140713893621712422835112346478921829147558, -682625845670201894655649993721486344199805730]
private def arrowCert_a3p02_w0p25_aDiagHi_c1 : List Int := [680202613424034726929169063690693020156418077, -662400914826129398802550344318791736109334990, -661214337490370277801312231202064153080239763, 660986471726015712610922853656448361498793781, 651141892442076349967966687401207840220706913, -650342529914251536680681937554386771471347454, 649383122747323508401869052411830262884956141, -647429641548904543977178329874235546993431327, 646225341174808190574224282694930068033014328, -644893848627383507805262401535955259085380904, 640027771841640413167497937847112225415031560, -626039393624305828361210171062395770519432532, 625018203219741431753019287538484953031884125, -608777282813893586643832705172705224292423317, 606298906818981780109312932686628308954493147, -605444491944941053414105271849401284178919430, 604015787183274763791163495570982087198679134, -600773364571321610250820639677908176290885144, 599601767092813852150379606908871739902700398, -595973204924750695050437228786223045394215006, 595945785479522683690723281027884239310134844, 589905175530831897165559278697685860559194871, -589870239976540841417851983424891625947087687, -587743179212873523842441405082006983695239039, 584328861460600063461607457635144271823669933, -575966107740468947127673616209066276279220055, 573967397255721741753486519344558798210690183, -573573494199761745848434568503170382378571854, 562207498578683914975541949692112717457109115, -559960783284268862189733411039365091798671509, 558922808404621264458162397061554282512979704, 556574935667181000758817236389169741368951585, -556432254201764492871498968989221239383812585, 555087562895806508586738530480276197256521845, -553857687739818147202197945375334560198828850, -548775555018875368939273974651316310207687953]
private def arrowCert_a3p02_w0p25_aDiagHi_c2 : List Int := [545373187817130948090301387308953791311869010, -544867144158908256157978054512372547556011592, 541848735473888362320310379196300576102631459, -540935403751814720786085546694176125407864386, 540439889328417264272878405423297602253886499, -537398947456346173722052072039972824425084068, 533749919364367102918827581893944409304986643, -533326445395532988471196971036844303502709527, 531977847232100675000245240395896004551110678, -530742251227601612952760601325380024267123466, 528947869925087737499201335365164273789384503, -528664401114962108925261540213250856684438313]
private def arrowCert_a3p02_w0p25_aDiagHi : List Int := arrowCert_a3p02_w0p25_aDiagHi_c0 ++ arrowCert_a3p02_w0p25_aDiagHi_c1 ++ arrowCert_a3p02_w0p25_aDiagHi_c2
private def arrowCert_a3p02_w0p25_bHi_c0 : List Int := [4782220571485343295085095, 306648827135352538397935327, 13568725455285216531745548022, 492914096860642102007036883901, 18687131132264640310615562285001, 541304005956107254491110698900944, 10458466215077560638620396858905599, 168174142228144260183779852333446509, 2798115118307848609388086817697259377, 48671732236576543595001257897912977649, 503025923484021624443149219341884003278, 4587288894518715990965624434122096693554, 47707559391190180211202923734608387574779, 345861063508197031023765058466189124140784, 2033507356279885873597762020321801965197844, 7926373661497633642140448054551506072132956, 19148495860771008667448322050729675159957878, 1613909202633579291805498650775663583849111, 4069100146339847934616947862378793947840887, 4408852120033455410071098058036687963122260, 8800719297687523126057379220196051715776352, 4131187629742881194508306756449074018999329, 7376208400879429827924180120729585593101229, 7619532371411178300093660691683647473944469, 3732068871304255913894789102871794659276879, 9276760725561783518485343001811119302500005, 20231578627100691459221079877350264068346733, 5201612075184690967320647694673468207232242, 2785987957139187373129403394096024532640914, 9473194336432575500129140686908608808115236, 1203219354713116651779962433420256208988825, 8847802855540927877831681030809044392222983, 3279427615342269618652340288018371869263480, 4414292524077294824945307183602268810362571, 19760097131883360979375490698865781746023631, 16262181330680461267510038553376095691137786]
private def arrowCert_a3p02_w0p25_bHi_c1 : List Int := [4949803039564205731599009440269619836298236, 11930768136561667186253594829307216886940593, 8559587015983633548218215766210456558820773, 3317452426441135376550817050149733360304425, 30040640600557170417749385185185451495795149, 27123874561215974729818749498804061539301491, 2742871629552460263623693905861061427871306, 6506357183999414470804339636354955908616492, 5774409885502205522415448002693749071107465, 28045922840458716849938494684794707046117013, 4583784872488937425739491983133174871622026, 5419950943309137899018191388434590832356848, 2829452502180461310943319708715359768889466, 86665635702126523943454000025392960564637336, 14987764839801589185494617595184313479133346, 64854036890919578595294346354108597296976209, 90488527880165416701752399842682182098526673, 16184206914102197247444003711522805163756888, 56600934131475402835632041696349359324507340, 15574907099661139546403739078453812187536611, 16247282328606580605152740315937174906602786, 27674500537564509819476369125706779914728620, 24288825047151420619532914612756259680060656, 12118024717961377352365831152567696511078796, 4812536045940109735440296336491031993254388, 15260769210838280841087040304954500598590729, 29040114258272077122424347414224367764150582, 10846866468720765045411852897411244270353045, 41348996668215047233640594302813263998094775, 29887276447943430332946829968096221115464952, 4852817525565295199577614761667342837339612, 17414056264648073050300514853116907276171966, 21384437229098615104819426283539201731181828, 5657841938422897573870564311215905214408582, 10441845059430268924443586533563261363456660, 18709680752574976531756760080837226943202951]
private def arrowCert_a3p02_w0p25_bHi_c2 : List Int := [4348164952517548745707802768619168881741258, 12139680448689156126980428871455162218441770, 5362843129715572922376344461929596169689645, 1972220723405962044602078768064160527185646, 8924945725685013668458256515733385602024508, 21040270727016706828975250819915452868572768, 2639362703964341679786464233159744774889243, 13416516659798202246885395486585781416088573, 734614411693812171695701876141683889655946, 16016807085050074367487337875083588128654545, 3604701447397074051701533615529058530147482, 2662950885460600825435649005366782131428633]
private def arrowCert_a3p02_w0p25_bHi : List Int := arrowCert_a3p02_w0p25_bHi_c0 ++ arrowCert_a3p02_w0p25_bHi_c1 ++ arrowCert_a3p02_w0p25_bHi_c2
private def arrowCert_a3p02_w0p25_bEff : List Int := [4782220571485343295085095, 306648827135352538397935327, 13568725455285216531745548022, 492914096860642102007036883901, 18687131132264640310615562285001, 541304005956107254491110698900944, 10458466215077560638620396858905599, 168174142228144260183779852333446509, 2798115118307848609388086817697259377, 48671732236576543595001257897912977649, 503025923484021624443149219341884003278, 4587288894518715990965624434122096693554, 47707559391190180211202923734608387574779, 345861063508197031023765058466189124140784, 2033507356279885873597762020321801965197844, 7926373661497633642140448054551506072132956, 19576068801751474842275129109866757834939565, 25356581583581721718807886799808036158264772, 12074330150780707733670907413892360381358384, 29572680020903324885318053544254331058601166, 116303805535907798256653649477842461085203840, 34597069559521651627130449743704773688534564, 111556497295037342964412396045026115092142753, 66626270901717199198649358716201707967510337, 55314547616002168063756186898955002881558460]
private def arrowCert_a3p02_w0p25_intraFrob : List Int := [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 10, 3, 7, 8, 6, 5, 16, 11]
private def arrowCert_a3p02_w0p25_aEffLo : List Int := [999999999999999999999999999999999999998233647, -999999999999999999999999999999999992449502901, 999999999999999999999999999999984603894231276, -999999999999999999999999999978497107362292289, 999999999999999999999999973976815894184906805, -999999999999999999999976246475032002841728850, 999999999999999999989338570717680472300244940, -999999999999999997298581945516215733104309987, 999999999999999218863971550086067811681628846, -999999999999783386623819604892884887592244913, 999999999973486637711429472401916440085300469, -999999997629466417626373355065118127211097405, 999999753798562029304975951164182111131199497, -999984521817452113422996078783930255537064002, 999450298656808977981151133374975743166357353, -988098226454472029994356049022004445804501718, 846502343271944323660898584557837692152216784, -847968728748272550058997021931721043385170961, 793959593702320976692849984698596966595775050, 660986471726015712610922853656448361498793773, -662400914826129398802550344318791736109334999, 606298906818981780109312932686628308954493140, 584328861460600063461607457635144271823669927, -600773364571321610250820639677908176290885161, 528947869925087737499201335365164273789384491]
private def arrowCert_a3p02_w0p25_aEffHi : List Int := [999999999999999999999999999999999999998233648, -999999999999999999999999999999999992449502900, 999999999999999999999999999999984603894231277, -999999999999999999999999999978497107362292288, 999999999999999999999999973976815894184906806, -999999999999999999999976246475032002841728849, 999999999999999999989338570717680472300244941, -999999999999999997298581945516215733104309986, 999999999999999218863971550086067811681628847, -999999999999783386623819604892884887592244912, 999999999973486637711429472401916440085300470, -999999997629466417626373355065118127211097404, 999999753798562029304975951164182111131199498, -999984521817452113422996078783930255537064001, 999450298656808977981151133374975743166357354, -988098226454472029994356049022004445804501717, 901759411804418522947356624037153949525365315, -682625845670201894655649993721486344199805720, 829575071118511105458773507336874613168831763, 753185004604793646116425853410448979073499238, -605444491944941053414105271849401284178919422, 651141892442076349967966687401207840220706919, 604015787183274763791163495570982087198679139, -528664401114962108925261540213250856684438297, 573967397255721741753486519344558798210690194]
private def arrowCert_a3p02_w0p25_wPos : List Int := [36893488147419103232, 1, 9007199254740992, 1, 8796093022208, 1, 17179869184, 1, 67108864, 1, 262144, 1, 4096, 1, 64, 1, 4, 1, 4, 4, 1, 2, 2, 1, 2]
private def arrowCert_a3p02_w0p25_dPosVec : List Int := [812467446, 741072374, 421434672, 741072374, 664123163, 741072374, 1056200416, 741072374, 1171170320, 741072374, 602268126, 741072374, 1351697980, 741066151, 744299978, 736285868, 545792550, 619325391, 995575068, 1372678499, 501065160, 477560683, 143556206, 404751845, 8026315]
private def arrowCert_a3p02_w0p25_wNeg : List Int := [1, 576460752303423488, 1, 281474976710656, 1, 274877906944, 1, 1073741824, 1, 4194304, 1, 32768, 1, 512, 1, 16, 1, 4, 1, 1, 4, 1, 1, 2, 1]
private def arrowCert_a3p02_w0p25_dNegVec : List Int := [23669386, 27195082, 23669386, 18450298, 23669386, 19098309, 23669386, 33418685, 23669386, 40252362, 23669386, 27148516, 23669386, 43490645, 23662197, 33483186, 21778316, 26992630, 21194045, 19476768, 22928897, 18355822, 11887686, 3496074, 3755883]
private def arrowCert_a3p02_w0p25_aEffOffTri_c0 : List (List Int) := [
    [],
    [1],
    [1, 1],
    [1, 1, 1],
    [1, 1, 1, 1],
    [1, 1, 1, 1, 1]
  ]
private def arrowCert_a3p02_w0p25_aEffOffTri_c1 : List (List Int) := [
    [1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a3p02_w0p25_aEffOffTri_c2 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
    [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5]
  ]
private def arrowCert_a3p02_w0p25_aEffOffTri_c3 : List (List Int) := [
    [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 6],
    [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 9, 5],
    [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 9, 5, 8],
    [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 8, 5, 7, 7],
    [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 8, 4, 6, 7, 6],
    [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 6, 13, 7, 11, 12, 10, 9]
  ]
private def arrowCert_a3p02_w0p25_aEffOffTri_c4 : List (List Int) := [
    [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 11, 6, 9, 10, 9, 8, 14]
  ]
private def arrowCert_a3p02_w0p25_aEffOffTri : List (List Int) := arrowCert_a3p02_w0p25_aEffOffTri_c0 ++ arrowCert_a3p02_w0p25_aEffOffTri_c1 ++ arrowCert_a3p02_w0p25_aEffOffTri_c2 ++ arrowCert_a3p02_w0p25_aEffOffTri_c3 ++ arrowCert_a3p02_w0p25_aEffOffTri_c4
private def arrowCert_a3p02_w0p25_mPosTri_c0 : List (List Int) := [
    [3175138],
    [-1, 2896251],
    [-212175, -1, 1661851],
    [-1, -1, -1, 2896251],
    [-285363, -1, -197673, -1, 2649865],
    [-1, -1, -1, -1, -1, 2896251]
  ]
private def arrowCert_a3p02_w0p25_mPosTri_c1 : List (List Int) := [
    [-311927, -1, -216074, -1, -290607, -1, 4239156],
    [-1, -1, -1, -1, -1, -1, -1, 2896251],
    [-325995, -1, -225819, -1, -303714, -1, -331986, -1, 4747439],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, 2896251],
    [-228927, -1, -158579, -1, -213280, -1, -233133, -1, -243648, -1, 2467364],
    [-8, -1, -6, -1, -8, -1, -9, -1, -9, -1, -6, 2896251]
  ]
private def arrowCert_a3p02_w0p25_mPosTri_c2 : List (List Int) := [
    [-339244, -1, -234997, -1, -316057, -1, -345479, -1, -361059, -1, -253550, -9, 5605859],
    [-601, -1, -416, -1, -560, -1, -612, -1, -640, -1, -449, -1, -666, 2896228],
    [-225939, -1, -156510, -1, -210496, -1, -230091, -1, -240468, -1, -168866, -6, -250241, -443, 3093904],
    [-13761, -1, -9533, -1, -12821, -1, -14014, -1, -14646, -1, -10285, -1, -15241, -27, -10151, 2878398],
    [-135941, -1, -94168, -1, -126650, -1, -138440, -1, -144683, -1, -101602, -4, -150563, -267, -100276, -6108, 2215902],
    [-44021, -1, -30494, -1, -41012, -1, -44830, -1, -46852, -1, -32901, -2, -48756, -87, -32472, -1978, -19538, 2430327]
  ]
private def arrowCert_a3p02_w0p25_mPosTri_c3 : List (List Int) := [
    [-83848, -1, -58082, -1, -78117, -1, -85388, -1, -89239, -1, -62667, -3, -92866, -165, -61850, -3767, -37213, -12051, 3925795],
    [-205360, -1, -142255, -1, -191324, -1, -209134, -1, -218566, -1, -153486, -6, -227449, -403, -151483, -9226, -91143, -29514, -56216, 5581022],
    [-201911, -1, -139865, -1, -188111, -1, -205621, -1, -214895, -1, -150908, -6, -223629, -396, -148938, -9071, -89612, -29019, -55272, -135373, 2191787],
    [-120126, -1, -83212, -1, -111915, -1, -122333, -1, -127850, -1, -89782, -4, -133047, -236, -88610, -5397, -53314, -17265, -32884, -80539, -79187, 1973650],
    [-387338, -1, -268312, -1, -360864, -1, -394456, -1, -412246, -1, -289495, -11, -429001, -760, -285718, -17402, -171908, -55668, -106032, -259694, -255332, -151908, 1803921],
    [-115668, -1, -80124, -1, -107762, -1, -117793, -1, -123106, -1, -86450, -4, -128109, -227, -85322, -5197, -51336, -16624, -31664, -77550, -76248, -45363, -146271, 2170019]
  ]
private def arrowCert_a3p02_w0p25_mPosTri_c4 : List (List Int) := [
    [-192059, -1, -133041, -1, -178932, -1, -195589, -1, -204410, -1, -143545, -5, -212717, -377, -141671, -8629, -85240, -27603, -52575, -128768, -126605, -75323, -242874, -72528, 2347368]
  ]
private def arrowCert_a3p02_w0p25_mPosTri : List (List Int) := arrowCert_a3p02_w0p25_mPosTri_c0 ++ arrowCert_a3p02_w0p25_mPosTri_c1 ++ arrowCert_a3p02_w0p25_mPosTri_c2 ++ arrowCert_a3p02_w0p25_mPosTri_c3 ++ arrowCert_a3p02_w0p25_mPosTri_c4
private def arrowCert_a3p02_w0p25_lPosTri_c0 : List (List Int) := [
    [65536],
    [0, 65536],
    [-4381, 0, 65536],
    [0, 0, 0, 65536],
    [-5893, 0, -8629, 0, 65536],
    [0, 0, 0, 0, 0, 65536]
  ]
private def arrowCert_a3p02_w0p25_lPosTri_c1 : List (List Int) := [
    [-6441, 0, -9432, 0, -8838, 0, 65536],
    [0, 0, 0, 0, 0, 0, 0, 65536],
    [-6732, 0, -9857, 0, -9237, 0, -7132, 0, 65536],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 65536],
    [-4727, 0, -6922, 0, -6486, 0, -5008, 0, -5212, 0, 65536],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 65536]
  ]
private def arrowCert_a3p02_w0p25_lPosTri_c2 : List (List Int) := [
    [-7005, 0, -10258, 0, -9612, 0, -7422, 0, -7723, 0, -11741, 0, 65536],
    [-12, 0, -18, 0, -17, 0, -13, 0, -14, 0, -21, 0, -15, 65536],
    [-4666, 0, -6832, 0, -6402, 0, -4943, 0, -5144, 0, -7819, 0, -5787, -21, 65536],
    [-284, 0, -416, 0, -390, 0, -301, 0, -313, 0, -476, 0, -352, -1, -483, 65536],
    [-2807, 0, -4111, 0, -3852, 0, -2974, 0, -3095, 0, -4705, 0, -3482, -13, -4770, -329, 65536],
    [-909, 0, -1331, 0, -1247, 0, -963, 0, -1002, 0, -1524, 0, -1128, -4, -1545, -107, -1421, 65536]
  ]
private def arrowCert_a3p02_w0p25_lPosTri_c3 : List (List Int) := [
    [-1731, 0, -2535, 0, -2376, 0, -1834, 0, -1909, 0, -2902, 0, -2148, -8, -2942, -203, -2707, -824, 65536],
    [-4241, 0, -6210, 0, -5819, 0, -4493, 0, -4675, 0, -7107, 0, -5260, -19, -7206, -497, -6631, -2019, -2408, 65536],
    [-4169, 0, -6105, 0, -5721, 0, -4417, 0, -4597, 0, -6988, 0, -5172, -19, -7085, -489, -6520, -1985, -2368, -4269, 65536],
    [-2481, 0, -3632, 0, -3404, 0, -2628, 0, -2735, 0, -4157, 0, -3077, -11, -4215, -291, -3879, -1181, -1409, -2540, -7294, 65536],
    [-7998, 0, -11712, 0, -10975, 0, -8474, 0, -8818, 0, -13405, 0, -9921, -36, -13591, -938, -12507, -3808, -4542, -8189, -23520, -17428, 65536],
    [-2389, 0, -3498, 0, -3277, 0, -2530, 0, -2633, 0, -4003, 0, -2963, -11, -4059, -280, -3735, -1137, -1356, -2446, -7023, -5204, -60430, 65536]
  ]
private def arrowCert_a3p02_w0p25_lPosTri_c4 : List (List Int) := [
    [-3966, 0, -5807, 0, -5442, 0, -4202, 0, -4372, 0, -6647, 0, -4919, -18, -6739, -465, -6201, -1888, -2252, -4061, -11662, -8642, -100340, -43443, 65536]
  ]
private def arrowCert_a3p02_w0p25_lPosTri : List (List Int) := arrowCert_a3p02_w0p25_lPosTri_c0 ++ arrowCert_a3p02_w0p25_lPosTri_c1 ++ arrowCert_a3p02_w0p25_lPosTri_c2 ++ arrowCert_a3p02_w0p25_lPosTri_c3 ++ arrowCert_a3p02_w0p25_lPosTri_c4
private def arrowCert_a3p02_w0p25_mNegTri_c0 : List (List Int) := [
    [371271],
    [-1, 426360],
    [-1, -1, 371271],
    [-1, -30936, -1, 291975],
    [-1, -1, -1, -1, 371271],
    [-1, -33177, -1, -26040, -1, 305247]
  ]
private def arrowCert_a3p02_w0p25_mNegTri_c1 : List (List Int) := [
    [-1, -1, -1, -1, -1, -1, 371271],
    [-1, -40264, -1, -31602, -1, -33891, -1, 537037],
    [-1, -1, -1, -1, -1, -1, -1, -1, 371271],
    [-1, -45519, -1, -35727, -1, -38315, -1, -46499, -1, 654836],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 371271],
    [-1, -33517, -1, -26307, -1, -28212, -1, -34238, -1, -38707, -1, 444006]
  ]
private def arrowCert_a3p02_w0p25_mNegTri_c2 : List (List Int) := [
    [-1, -11, -1, -9, -1, -9, -1, -11, -1, -13, -1, -10, 371271],
    [-1, -39485, -1, -30991, -1, -33235, -1, -40335, -1, -45599, -1, -33576, -11, 713666],
    [-1, -454, -1, -356, -1, -382, -1, -464, -1, -524, -1, -386, -1, -455, 371164],
    [-1, -28278, -1, -22195, -1, -23803, -1, -28887, -1, -32657, -1, -24046, -8, -28328, -326, 545318],
    [-1, -4365, -1, -3426, -1, -3675, -1, -4459, -1, -5041, -1, -3712, -2, -4373, -51, -3132, 342293],
    [-1, -22616, -1, -17751, -1, -19036, -1, -23103, -1, -26118, -1, -19231, -7, -22655, -261, -16226, -2505, 438583]
  ]
private def arrowCert_a3p02_w0p25_mNegTri_c3 : List (List Int) := [
    [-1, -2693, -1, -2114, -1, -2267, -1, -2751, -1, -3110, -1, -2290, -1, -2697, -31, -1932, -299, -1545, 332839],
    [-1, -6594, -1, -5176, -1, -5551, -1, -6736, -1, -7615, -1, -5608, -2, -6606, -76, -4731, -731, -3784, -451, 307235],
    [-1, -103731, -1, -81416, -1, -87313, -1, -105964, -1, -119794, -1, -88207, -28, -103913, -1194, -74421, -11488, -59518, -7086, -17354, 729737],
    [-1, -7715, -1, -6055, -1, -6494, -1, -7881, -1, -8909, -1, -6560, -3, -7728, -89, -5535, -855, -4427, -527, -1291, -20302, 296677],
    [-1, -24875, -1, -19524, -1, -20938, -1, -25410, -1, -28726, -1, -21152, -7, -24918, -287, -17846, -2755, -14273, -1700, -4162, -65463, -4869, 278410],
    [-1, -29712, -1, -23320, -1, -25010, -1, -30352, -1, -34313, -1, -25266, -9, -29764, -342, -21317, -3291, -17048, -2030, -4971, -78194, -5816, -18751, 274046]
  ]
private def arrowCert_a3p02_w0p25_mNegTri_c4 : List (List Int) := [
    [-1, -12334, -1, -9681, -1, -10382, -1, -12600, -1, -14244, -1, -10488, -4, -12356, -142, -8849, -1366, -7077, -843, -2064, -32459, -2414, -7784, -9298, 279968]
  ]
private def arrowCert_a3p02_w0p25_mNegTri : List (List Int) := arrowCert_a3p02_w0p25_mNegTri_c0 ++ arrowCert_a3p02_w0p25_mNegTri_c1 ++ arrowCert_a3p02_w0p25_mNegTri_c2 ++ arrowCert_a3p02_w0p25_mNegTri_c3 ++ arrowCert_a3p02_w0p25_mNegTri_c4
private def arrowCert_a3p02_w0p25_lNegTri_c0 : List (List Int) := [
    [4096],
    [0, 4096],
    [0, 0, 4096],
    [0, -298, 0, 4096],
    [0, 0, 0, 0, 4096],
    [0, -320, 0, -404, 0, 4096]
  ]
private def arrowCert_a3p02_w0p25_lNegTri_c1 : List (List Int) := [
    [0, 0, 0, 0, 0, 0, 4096],
    [0, -388, 0, -491, 0, -555, 0, 4096],
    [0, 0, 0, 0, 0, 0, 0, 0, 4096],
    [0, -439, 0, -555, 0, -628, 0, -484, 0, 4096],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4096],
    [0, -323, 0, -408, 0, -462, 0, -356, 0, -369, 0, 4096]
  ]
private def arrowCert_a3p02_w0p25_lNegTri_c2 : List (List Int) := [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4096],
    [0, -381, 0, -481, 0, -544, 0, -420, 0, -435, 0, -533, 0, 4096],
    [0, -4, 0, -6, 0, -6, 0, -5, 0, -5, 0, -6, 0, -5, 4096],
    [0, -273, 0, -345, 0, -390, 0, -301, 0, -312, 0, -382, 0, -312, -7, 4096],
    [0, -42, 0, -53, 0, -60, 0, -46, 0, -48, 0, -59, 0, -48, -1, -50, 4096],
    [0, -218, 0, -276, 0, -312, 0, -240, 0, -249, 0, -305, 0, -249, -6, -257, -66, 4096]
  ]
private def arrowCert_a3p02_w0p25_lNegTri_c3 : List (List Int) := [
    [0, -26, 0, -33, 0, -37, 0, -29, 0, -30, 0, -36, 0, -30, -1, -31, -8, -33, 4096],
    [0, -64, 0, -80, 0, -91, 0, -70, 0, -73, 0, -89, 0, -73, -2, -75, -19, -80, -13, 4096],
    [0, -1000, 0, -1264, 0, -1430, 0, -1103, 0, -1143, 0, -1401, -1, -1144, -27, -1177, -301, -1263, -204, -546, 4096],
    [0, -74, 0, -94, 0, -106, 0, -82, 0, -85, 0, -104, 0, -85, -2, -88, -22, -94, -15, -41, -547, 4096],
    [0, -240, 0, -303, 0, -343, 0, -264, 0, -274, 0, -336, 0, -274, -6, -282, -72, -303, -49, -131, -1763, -458, 4096],
    [0, -286, 0, -362, 0, -410, 0, -316, 0, -327, 0, -401, 0, -328, -8, -337, -86, -362, -59, -156, -2106, -547, -2816, 4096]
  ]
private def arrowCert_a3p02_w0p25_lNegTri_c4 : List (List Int) := [
    [0, -119, 0, -150, 0, -170, 0, -131, 0, -136, 0, -167, 0, -136, -3, -140, -36, -150, -24, -65, -874, -227, -1169, -7482, 4096]
  ]
private def arrowCert_a3p02_w0p25_lNegTri : List (List Int) := arrowCert_a3p02_w0p25_lNegTri_c0 ++ arrowCert_a3p02_w0p25_lNegTri_c1 ++ arrowCert_a3p02_w0p25_lNegTri_c2 ++ arrowCert_a3p02_w0p25_lNegTri_c3 ++ arrowCert_a3p02_w0p25_lNegTri_c4

/-- Exact bucket-compressed integer `L D L^T` Arrow-Schur witness for `a = 3.02, ω = 0.25`
(`K = 84, effDim = 25, μ ≤ 0.9999999999999999999999999999999999999999999`). -/
def arrowCert_a3p02_w0p25 : ArrowSchurBucketCert where
  K := 84
  n := 25
  bktOf := arrowCert_a3p02_w0p25_bktOf
  qA := 1000000000000000000000000000000000000000000000
  muNum := 9999999999999999999999999999999999999999999
  muDen := 10000000000000000000000000000000000000000000
  dNum := 85282948617994514975518459169251611964868154
  dDen := 100000000000000000000000000000000000000000000
  gapNum := 14717051382005485024481540830748388035131836
  gapDen := 100000000000000000000000000000000000000000000
  aOffCap := 1
  aDiagLo := arrowCert_a3p02_w0p25_aDiagLo
  aDiagHi := arrowCert_a3p02_w0p25_aDiagHi
  bHi := arrowCert_a3p02_w0p25_bHi
  bEff := arrowCert_a3p02_w0p25_bEff
  intraFrob := arrowCert_a3p02_w0p25_intraFrob
  aEffLo := arrowCert_a3p02_w0p25_aEffLo
  aEffHi := arrowCert_a3p02_w0p25_aEffHi
  aEffOffTri := arrowCert_a3p02_w0p25_aEffOffTri
  wPos := arrowCert_a3p02_w0p25_wPos
  denPosNum := 1448126
  denPosDen := 1
  scalePos := 1099511627776
  mPosTri := arrowCert_a3p02_w0p25_mPosTri
  lPosTri := arrowCert_a3p02_w0p25_lPosTri
  dPosVec := arrowCert_a3p02_w0p25_dPosVec
  wNeg := arrowCert_a3p02_w0p25_wNeg
  denNegNum := 185636
  denNegDen := 1
  scaleNeg := 1073741824
  mNegTri := arrowCert_a3p02_w0p25_mNegTri
  lNegTri := arrowCert_a3p02_w0p25_lNegTri
  dNegVec := arrowCert_a3p02_w0p25_dNegVec

private theorem arrowCert_a3p02_w0p25_metaScalars : checkBktScalars arrowCert_a3p02_w0p25 = true := by decide
private theorem arrowCert_a3p02_w0p25_metaVecs : checkBktVecs arrowCert_a3p02_w0p25 = true := by decide
private theorem arrowCert_a3p02_w0p25_metaEff : checkBktEffMeta arrowCert_a3p02_w0p25 = true := by decide
private theorem arrowCert_a3p02_w0p25_meta : checkBktMeta arrowCert_a3p02_w0p25 = true := by
  simp only [checkBktMeta, Bool.and_eq_true]
  exact ⟨⟨arrowCert_a3p02_w0p25_metaScalars, arrowCert_a3p02_w0p25_metaVecs⟩, arrowCert_a3p02_w0p25_metaEff⟩
private theorem arrowCert_a3p02_w0p25_diag : checkBktDiag arrowCert_a3p02_w0p25 = true := by decide
private theorem arrowCert_a3p02_w0p25_bsum : checkBktBSum arrowCert_a3p02_w0p25 = true := by decide
private theorem arrowCert_a3p02_w0p25_frob : checkBktFrob arrowCert_a3p02_w0p25 = true := by decide
private theorem arrowCert_a3p02_w0p25_posDef : checkBktPosDef arrowCert_a3p02_w0p25 = true := by decide
private theorem arrowCert_a3p02_w0p25_posDom : checkBktPosDom arrowCert_a3p02_w0p25 = true := by decide
private theorem arrowCert_a3p02_w0p25_negDef : checkBktNegDef arrowCert_a3p02_w0p25 = true := by decide
private theorem arrowCert_a3p02_w0p25_negDom : checkBktNegDom arrowCert_a3p02_w0p25 = true := by decide

theorem arrowCert_a3p02_w0p25_valid : checkArrowSchurBucketCert arrowCert_a3p02_w0p25 = true := by
  simp only [checkArrowSchurBucketCert, Bool.and_eq_true]
  exact ⟨⟨⟨⟨⟨⟨⟨arrowCert_a3p02_w0p25_meta, arrowCert_a3p02_w0p25_diag⟩, arrowCert_a3p02_w0p25_bsum⟩, arrowCert_a3p02_w0p25_frob⟩,
    arrowCert_a3p02_w0p25_posDef⟩, arrowCert_a3p02_w0p25_posDom⟩, arrowCert_a3p02_w0p25_negDef⟩, arrowCert_a3p02_w0p25_negDom⟩

/-- Unconditional Zero-RH strict contraction `‖T‖ < 1` for `a = 3.02, ω = 0.25`
via `int_ldl_bucket_arrow_schur_implies_strict_contraction` and kernel `by decide`. -/
theorem arrowCert_a3p02_w0p25_strict_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T P : H →L[ℂ] H) (u : Fin 84 → H) (c : H → Fin 84 → ℂ)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P)
    (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin 84, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin 84, ‖c z p‖ ^ 2)
    {d_cusp d_smooth : ℝ}
    (hc_nn : 0 ≤ d_cusp) (hs_nn : 0 ≤ d_smooth)
    (hd_ub : d_cusp + d_smooth ≤ (arrowCert_a3p02_w0p25.dNum : ℝ) / (arrowCert_a3p02_w0p25.dDen : ℝ))
    (hChannel : ∀ p : Fin 84, ‖(1 - P) (T (u p))‖ ≤ (arrowCert_a3p02_w0p25.bHi.getD p.1 0 : ℝ) / (arrowCert_a3p02_w0p25.qA : ℝ))
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hADiagLo : ∀ p : Fin 84, ((arrowCert_a3p02_w0p25.aDiagLo.getD p.1 0 : ℝ) / (arrowCert_a3p02_w0p25.qA : ℝ)) ≤ (⟪T (u p), u p⟫_ℂ).re)
    (hADiagHi : ∀ p : Fin 84, (⟪T (u p), u p⟫_ℂ).re ≤ ((arrowCert_a3p02_w0p25.aDiagHi.getD p.1 0 : ℝ) / (arrowCert_a3p02_w0p25.qA : ℝ)))
    (hAOff : ∀ p q : Fin 84, p ≠ q →
      ‖⟪T (u p), u q⟫_ℂ‖ ≤ (arrowCert_a3p02_w0p25.aOffCap : ℝ) / (arrowCert_a3p02_w0p25.qA : ℝ)) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ :=
  int_ldl_bucket_arrow_schur_implies_strict_contraction arrowCert_a3p02_w0p25 T P u c hTSymm hIdem hPSymm hExpand hParseval
    hc_nn hs_nn hd_ub hChannel hQQ hADiagLo hADiagHi hAOff arrowCert_a3p02_w0p25_valid

private def arrowCert_a3p33_w0p35_bktOf_c0 : List ℕ := [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 19, 20, 21, 20, 21, 20, 21, 20, 21, 20, 21, 20, 21, 20, 21]
private def arrowCert_a3p33_w0p35_bktOf_c1 : List ℕ := [20, 21, 21, 20, 20, 21, 20, 21, 20, 21, 20, 20, 21, 20, 21, 21, 20, 21, 20, 21, 20, 21, 20, 21, 20, 21, 20, 21, 20, 21, 20, 21, 20, 21, 20, 21]
private def arrowCert_a3p33_w0p35_bktOf_c2 : List ℕ := [20, 21, 21, 20, 20, 21, 20, 21]
private def arrowCert_a3p33_w0p35_bktOf : List ℕ := arrowCert_a3p33_w0p35_bktOf_c0 ++ arrowCert_a3p33_w0p35_bktOf_c1 ++ arrowCert_a3p33_w0p35_bktOf_c2
private def arrowCert_a3p33_w0p35_aDiagLo_c0 : List Int := [999999999999999999999999999999999999999999999999854802, -999999999999999999999999999999999999999999999044741058, 999999999999999999999999999999999999999996975098352375, -999999999999999999999999999999999999993254638006850653, 999999999999999999999999999999999987598753241112926472, -999999999999999999999999999999982778872035891735399630, 999999999999999999999999999987337420080051681622042953, -999999999999999999999999994626431892745691989128289958, 999999999999999999999997367201385028995350451587269157, -999999999999999999998583921573935552879285273653167159, 999999999999999999646596411721456059135060091561941723, -999999999999999947157125066572681843081115082155086369, 999999999999990059517485552041611528758950545864647432, -999999999998445255265040043034978227996960740782980378, 999999999845275695395891720743534844340429995335141408, -999999988443147843551940673426583095100724543246525804, 999999251766422893034318448922284401309413926150403326, -999960551391407827219826916639795380405645661512808238, 998946470412895779529083650568722670546048336342146975, -978456576668837842135365521408321236869882935650769823, 859244090362991375561158725449838689473365496121222770, -813571303192503186243094593379835903598878762986064881, 793572337507441279085525919860183717475629301188851355, -790818772206356663327601460701803817714162948758104078, 769972372108935622019196804623064254069758823046135531, -769269848893586780351871457734397471754566280012734972, 761474846476541661735460262097575330440958586723483129, -757876437697063594568528332304704059539503996492984725, 739879363077029091980311093401796345044068151630577673, -727314944418280190374582247584658783521258732980181094, 704095642799889277850599518182626748789949354004681815, -702312099369453084365420896793363605598954655123756020, 677977171230559168917730702732978260610407525881356455, -662429999709187241149173059609910600179173020927400823, 659221694455455603635483852340171482821566902724244908, -639320472380800571537095214123392611005589233784838768]
private def arrowCert_a3p33_w0p35_aDiagLo_c1 : List Int := [638781032524922023124066400079481491628600729538227777, -636185345084465037672577159615762492014635582138131822, -626693198535065010268536738324529633938127256339781063, 626648693781269538861944373419781646594279690993468381, 625026140399823489003128111954856383789483460775494618, -612228471885845211452025126155490969563498817719045196, 611651140980566119983150005424247061960351917172500947, -590630917212785234072568907825010686023422676443180426, 590239420309208818396592009597631655549216658279162900, -580520622804387373065785850810571293187721945470475657, 577933924649566276020385304487660149761916896966221762, 570153542907073788486907934833080166051976722127670034, -567798359213145401212629605714203895309011567497219299, 553337424555663480184177132833880011527840535290644034, -550942032882596855019086700732100310977112610521919336, -539705681309244696686285058933237756957076400465550753, 539189258324555913589520662299789006894381007923399635, -528965678281602327290151798527130671996720248553195377, 527578835708961675882818082872689317358215135688994963, -522803936253835097039831941673894781889856032836026179, 518475473332611253506599096878154644397962632231366355, -518423914070948431012874317145273407594877864102355614, 502332766150393063996661049812810464394962670457188671, -499415576116141350409013428416092869705593076874887241, 499054638909815518227912881632778339663746916644813315, -496680515453784049005938441382433151355965840468634114, 495424272928982899707498546130543814295161453721157483, -490042338804843798241109842823245147806835412051009027, 478865000617198172774146670040288806055918375037711288, -478845618476723485096908767273046429101365979509499803, 475432101476335655687757141871934587485795550190852155, -471706085427139888587533163663605988386782879616137927, 464785654880155811135752033742430384468585927928777852, -464052860939331930419937346388206560934957872903777387, 462611775969389734610253388734553867832178069225463875, -459186307334689055157385174540616945131049809149291804]
private def arrowCert_a3p33_w0p35_aDiagLo_c2 : List Int := [458349231719484480771796930688284356621539225789429106, -452233787296129209457005440466872392929058488184953199, -449539039862900994921732650428353352507222876341349869, 449533457261980667465789253421638236091778871454707436, 443981875381744680866598959233811971017551142505388102, -442664085436187476685309590431393646745280583201668598, 435760894218064858425082046411688997672798042938884879, -433906830121937830554174578226855936334583902043567789]
private def arrowCert_a3p33_w0p35_aDiagLo : List Int := arrowCert_a3p33_w0p35_aDiagLo_c0 ++ arrowCert_a3p33_w0p35_aDiagLo_c1 ++ arrowCert_a3p33_w0p35_aDiagLo_c2
private def arrowCert_a3p33_w0p35_aDiagHi_c0 : List Int := [999999999999999999999999999999999999999999999999854803, -999999999999999999999999999999999999999999999044741057, 999999999999999999999999999999999999999996975098352376, -999999999999999999999999999999999999993254638006850652, 999999999999999999999999999999999987598753241112926473, -999999999999999999999999999999982778872035891735399629, 999999999999999999999999999987337420080051681622042954, -999999999999999999999999994626431892745691989128289957, 999999999999999999999997367201385028995350451587269158, -999999999999999999998583921573935552879285273653167158, 999999999999999999646596411721456059135060091561941724, -999999999999999947157125066572681843081115082155086368, 999999999999990059517485552041611528758950545864647433, -999999999998445255265040043034978227996960740782980377, 999999999845275695395891720743534844340429995335141409, -999999988443147843551940673426583095100724543246525803, 999999251766422893034318448922284401309413926150403327, -999960551391407827219826916639795380405645661512808237, 998946470412895779529083650568722670546048336342146976, -978456576668837842135365521408321236869882935650769822, 859244090362991375561158725449838689473365496121222771, -813571303192503186243094593379835903598878762986064880, 793572337507441279085525919860183717475629301188851356, -790818772206356663327601460701803817714162948758104077, 769972372108935622019196804623064254069758823046135532, -769269848893586780351871457734397471754566280012734971, 761474846476541661735460262097575330440958586723483130, -757876437697063594568528332304704059539503996492984724, 739879363077029091980311093401796345044068151630577674, -727314944418280190374582247584658783521258732980181093, 704095642799889277850599518182626748789949354004681816, -702312099369453084365420896793363605598954655123756019, 677977171230559168917730702732978260610407525881356456, -662429999709187241149173059609910600179173020927400822, 659221694455455603635483852340171482821566902724244909, -639320472380800571537095214123392611005589233784838767]
private def arrowCert_a3p33_w0p35_aDiagHi_c1 : List Int := [638781032524922023124066400079481491628600729538227778, -636185345084465037672577159615762492014635582138131821, -626693198535065010268536738324529633938127256339781062, 626648693781269538861944373419781646594279690993468382, 625026140399823489003128111954856383789483460775494619, -612228471885845211452025126155490969563498817719045195, 611651140980566119983150005424247061960351917172500948, -590630917212785234072568907825010686023422676443180425, 590239420309208818396592009597631655549216658279162901, -580520622804387373065785850810571293187721945470475656, 577933924649566276020385304487660149761916896966221763, 570153542907073788486907934833080166051976722127670035, -567798359213145401212629605714203895309011567497219298, 553337424555663480184177132833880011527840535290644035, -550942032882596855019086700732100310977112610521919335, -539705681309244696686285058933237756957076400465550752, 539189258324555913589520662299789006894381007923399636, -528965678281602327290151798527130671996720248553195376, 527578835708961675882818082872689317358215135688994964, -522803936253835097039831941673894781889856032836026178, 518475473332611253506599096878154644397962632231366356, -518423914070948431012874317145273407594877864102355613, 502332766150393063996661049812810464394962670457188672, -499415576116141350409013428416092869705593076874887240, 499054638909815518227912881632778339663746916644813316, -496680515453784049005938441382433151355965840468634113, 495424272928982899707498546130543814295161453721157484, -490042338804843798241109842823245147806835412051009026, 478865000617198172774146670040288806055918375037711289, -478845618476723485096908767273046429101365979509499802, 475432101476335655687757141871934587485795550190852156, -471706085427139888587533163663605988386782879616137926, 464785654880155811135752033742430384468585927928777853, -464052860939331930419937346388206560934957872903777386, 462611775969389734610253388734553867832178069225463876, -459186307334689055157385174540616945131049809149291803]
private def arrowCert_a3p33_w0p35_aDiagHi_c2 : List Int := [458349231719484480771796930688284356621539225789429107, -452233787296129209457005440466872392929058488184953198, -449539039862900994921732650428353352507222876341349868, 449533457261980667465789253421638236091778871454707437, 443981875381744680866598959233811971017551142505388103, -442664085436187476685309590431393646745280583201668597, 435760894218064858425082046411688997672798042938884880, -433906830121937830554174578226855936334583902043567788]
private def arrowCert_a3p33_w0p35_aDiagHi : List Int := arrowCert_a3p33_w0p35_aDiagHi_c0 ++ arrowCert_a3p33_w0p35_aDiagHi_c1 ++ arrowCert_a3p33_w0p35_aDiagHi_c2
private def arrowCert_a3p33_w0p35_bHi_c0 : List Int := [44249028849373239982857151747, 3332929426732167025623673773408, 190890900571400196300957425552249, 8879654602289416334645873618780188, 386463073532107816007754205042544823, 14678335194093796686294878363657983656, 361121216734454755277603897410563895761, 7450489987147094625316273018998096406113, 172876936563409749422859075165259726256590, 3899725777845960018743740319612125823636227, 59497881804595107916144418468450679895252477, 694197248986087566580637211121255706567751417, 9699746383126104039847280228305177624334590461, 123264986143289655850858101318065139550122114741, 1126588283194291576994819994037721527803458509399, 10137671044620093493690167348596322962645851545412, 76397265276046054748532963785014451387704777155143, 535835335112206026481038994218054027365443876770441, 2614386670483301582729930036428751304961918895756934, 10519951508367147209008846545592295631191413282879532, 16747255099814921397445153798738161161516665545645344, 9106522887137087109274791922372822744637027778483263, 7824043989764461414592993877986154606397816595003757, 2072688847500489475909304599118690070039893013078588, 1520092996772071382885462766877822999103632293147039, 2389646565661717217388379036165934492967248867915946, 7290311401926669125362247134162294147492232966447592, 2175253293666185671549222190933978319047919204937219, 17087153676656483238567569323999208245618441787002871, 2786177984792433153908327467494767674014667038326687, 3580596891305048138921819626571473560739388106958647, 6248750893834209354363553212660509157951904995792927, 26112050423659587636488727848513570728432267315781243, 3519215244641116233994506539257631299249078751215476, 9774006683235152586679336002466155129039593430585744, 2143472560931334567361966074124025150743066248560458]
private def arrowCert_a3p33_w0p35_bHi_c1 : List Int := [3455768644975072856781937554136445381222112406977339, 9652981096621334616133016499842726727118472355742650, 2723052534017130613785740144792253209908100055669462, 1082268209924380234083134725051731550039039450080384, 16631077328726648055966438063564190558918440270302952, 19254093297001874603716741891873185590065675457895362, 10522496501525416863549975350605998841897125745792179, 3903388554507064775276323358462094794629632767798861, 10578055532005869495348377587820928036434853035896744, 12655965709324557700663564297172800946445865703422383, 17934007883556734055108644178027370970762469612628190, 5090519101292121607709992003355959807517097898983548, 2338794158181216642260584647384195851627272807192075, 14103420938472766571382658348410989520088660055040931, 3798268304887678018545796519768764497755436700730989, 8665841903743642741059867597307873258173330026013293, 4878848284285372269017924768357792482497683908811898, 2253827013509735532304119648424008259539947198150104, 2823010309430745377465152216141183431366482783778184, 10745791522193023071127565958415178116139355837997801, 5765433162471082190581965649967110254953737557553450, 2051047005549726714040111261748970426605693310538772, 46980034180330330333759992495264804615974547289604340, 27259654683312988225252902554953161156856166667110327, 2271124097907559231650574669599590716733037564733593, 49986879233884314899234447108704215165511800903445349, 46725924394778272347477780314152101536687270709007032, 26399811738203688763056014510995908498495568105532044, 4025401194125866531507297004162185419392590143288144, 1891526460802890290750377537164991508887036509351266, 12327944124046230650022255035338528199734846947729105, 22065369039806842584558727793330501952345402414859917, 1959415750307116107416533323501310597395784547252598, 12531474139040246891209090055402251942936522544732605, 18288491281276955559552248565141638618582955858496302, 11692108003370849121899511084102085961805622653877708]
private def arrowCert_a3p33_w0p35_bHi_c2 : List Int := [4608039318978303011717404931036449661735548653947392, 9124504032693720980508331682483192743033877986406957, 4937027624647005581269422630605645748636023140860076, 12074569386510857095091212426540189611718676579393010, 25601245579148594386645329359572878027519321832593637, 4615143027050318304016841895722116403120006913500760, 18848159569551256193730625723632647215415546062507905, 11787252470454353679720638083597992715222880806819397]
private def arrowCert_a3p33_w0p35_bHi : List Int := arrowCert_a3p33_w0p35_bHi_c0 ++ arrowCert_a3p33_w0p35_bHi_c1 ++ arrowCert_a3p33_w0p35_bHi_c2
private def arrowCert_a3p33_w0p35_bEff : List Int := [44249028849373239982857151747, 3332929426732167025623673773408, 190890900571400196300957425552249, 8879654602289416334645873618780188, 386463073532107816007754205042544823, 14678335194093796686294878363657983656, 361121216734454755277603897410563895761, 7450489987147094625316273018998096406113, 172876936563409749422859075165259726256590, 3899725777845960018743740319612125823636227, 59497881804595107916144418468450679895252477, 694197248986087566580637211121255706567751417, 9699746383126104039847280228305177624334590461, 123264986143289655850858101318065139550122114741, 1126588283194291576994819994037721527803458509399, 10137671044620093493690167348596322962645851545412, 76397265276046054748532963785014451387704777155143, 535835335112206026481038994218054027365443876770441, 2614386670483301582729930036428751304961918895756934, 13913954823570033580387778929675513999154115404732472, 93181990301398238005558037848125307553228132076899627, 77044160646025093568787743095297759724548026428961237]
private def arrowCert_a3p33_w0p35_intraFrob : List Int := [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 30, 29]
private def arrowCert_a3p33_w0p35_aEffLo : List Int := [999999999999999999999999999999999999999999999999854802, -999999999999999999999999999999999999999999999044741058, 999999999999999999999999999999999999999996975098352375, -999999999999999999999999999999999999993254638006850653, 999999999999999999999999999999999987598753241112926472, -999999999999999999999999999999982778872035891735399630, 999999999999999999999999999987337420080051681622042953, -999999999999999999999999994626431892745691989128289958, 999999999999999999999997367201385028995350451587269157, -999999999999999999998583921573935552879285273653167159, 999999999999999999646596411721456059135060091561941723, -999999999999999947157125066572681843081115082155086369, 999999999999990059517485552041611528758950545864647432, -999999999998445255265040043034978227996960740782980378, 999999999845275695395891720743534844340429995335141408, -999999988443147843551940673426583095100724543246525804, 999999251766422893034318448922284401309413926150403326, -999960551391407827219826916639795380405645661512808238, 998946470412895779529083650568722670546048336342146975, -978456576668837842135365521408321236869882935650769825, 435760894218064858425082046411688997672798042938884849, -790818772206356663327601460701803817714162948758104107]
private def arrowCert_a3p33_w0p35_aEffHi : List Int := [999999999999999999999999999999999999999999999999854803, -999999999999999999999999999999999999999999999044741057, 999999999999999999999999999999999999999996975098352376, -999999999999999999999999999999999999993254638006850652, 999999999999999999999999999999999987598753241112926473, -999999999999999999999999999999982778872035891735399629, 999999999999999999999999999987337420080051681622042954, -999999999999999999999999994626431892745691989128289957, 999999999999999999999997367201385028995350451587269158, -999999999999999999998583921573935552879285273653167158, 999999999999999999646596411721456059135060091561941724, -999999999999999947157125066572681843081115082155086368, 999999999999990059517485552041611528758950545864647433, -999999999998445255265040043034978227996960740782980377, 999999999845275695395891720743534844340429995335141409, -999999988443147843551940673426583095100724543246525803, 999999251766422893034318448922284401309413926150403327, -999960551391407827219826916639795380405645661512808237, 998946470412895779529083650568722670546048336342146976, -813571303192503186243094593379835903598878762986064878, 859244090362991375561158725449838689473365496121222801, -433906830121937830554174578226855936334583902043567759]
private def arrowCert_a3p33_w0p35_wPos : List Int := [4835703278458516698824704, 1, 1180591620717411303424, 1, 576460752303423488, 1, 562949953421312, 1, 1099511627776, 1, 2147483648, 1, 16777216, 1, 131072, 1, 2048, 1, 32, 1, 4, 1]
private def arrowCert_a3p33_w0p35_dPosVec : List Int := [5808889, 3703865, 7246706, 3703865, 7032983, 3703865, 6889216, 3703865, 5365343, 3703865, 2735086, 3703865, 4705609, 3703865, 4488351, 3703865, 5282258, 3703797, 1804638, 3349556, 369286, 804621]
private def arrowCert_a3p33_w0p35_wNeg : List Int := [1, 37778931862957161709568, 1, 18446744073709551616, 1, 9007199254740992, 1, 17592186044416, 1, 34359738368, 1, 268435456, 1, 1048576, 1, 16384, 1, 256, 1, 8, 1, 4]
private def arrowCert_a3p33_w0p35_dNegVec : List Int := [103619, 62131, 103619, 110703, 103619, 62453, 103619, 76949, 103619, 76341, 103619, 187873, 103619, 77288, 103619, 148057, 103619, 122922, 103559, 58024, 63065, 75260]
private def arrowCert_a3p33_w0p35_aEffOffTri_c0 : List (List Int) := [
    [],
    [1],
    [1, 1],
    [1, 1, 1],
    [1, 1, 1, 1],
    [1, 1, 1, 1, 1]
  ]
private def arrowCert_a3p33_w0p35_aEffOffTri_c1 : List (List Int) := [
    [1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a3p33_w0p35_aEffOffTri_c2 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a3p33_w0p35_aEffOffTri_c3 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 8],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 8, 30]
  ]
private def arrowCert_a3p33_w0p35_aEffOffTri : List (List Int) := arrowCert_a3p33_w0p35_aEffOffTri_c0 ++ arrowCert_a3p33_w0p35_aEffOffTri_c1 ++ arrowCert_a3p33_w0p35_aEffOffTri_c2 ++ arrowCert_a3p33_w0p35_aEffOffTri_c3
private def arrowCert_a3p33_w0p35_mPosTri_c0 : List (List Int) := [
    [182793],
    [-1, 117011],
    [-16552, -1, 229234],
    [-1, -1, -1, 117011],
    [-16362, -1, -17233, -1, 224069],
    [-1, -1, -1, -1, -1, 117011]
  ]
private def arrowCert_a3p33_w0p35_mPosTri_c1 : List (List Int) := [
    [-14931, -1, -15726, -1, -15545, -1, 220595],
    [-1, -1, -1, -1, -1, -1, -1, 117011],
    [-13961, -1, -14704, -1, -14535, -1, -13264, -1, 173815],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, 117011],
    [-9384, -1, -9884, -1, -9771, -1, -8916, -1, -8336, -1, 89748],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 117011]
  ]
private def arrowCert_a3p33_w0p35_mPosTri_c2 : List (List Int) := [
    [-11952, -1, -12588, -1, -12444, -1, -11356, -1, -10618, -1, -7137, -1, 154609],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 117011],
    [-10845, -1, -11423, -1, -11292, -1, -10304, -1, -9634, -1, -6476, -1, -8248, -1, 148033],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 117011],
    [-11492, -1, -12103, -1, -11964, -1, -10918, -1, -10208, -1, -6862, -1, -8740, -1, -7930, -1, 175208],
    [-40, -1, -42, -1, -41, -1, -38, -1, -35, -1, -24, -1, -30, -1, -28, -1, -29, 117009]
  ]
private def arrowCert_a3p33_w0p35_mPosTri_c3 : List (List Int) := [
    [-6145, -1, -6472, -1, -6398, -1, -5838, -1, -5459, -1, -3669, -1, -4673, -1, -4241, -1, -4493, -16, 60714],
    [-1022, -1, -1077, -1, -1064, -1, -971, -1, -908, -1, -611, -1, -778, -1, -706, -1, -748, -3, -400, 106038],
    [-27375, -1, -28832, -1, -28501, -1, -26008, -1, -24318, -1, -16346, -1, -20819, -1, -18891, -2, -20017, -69, -10703, -1781, 84077],
    [-5659, -1, -5960, -1, -5892, -1, -5376, -1, -5027, -1, -3379, -1, -4304, -1, -3905, -1, -4138, -15, -2213, -368, -9857, 81854]
  ]
private def arrowCert_a3p33_w0p35_mPosTri : List (List Int) := arrowCert_a3p33_w0p35_mPosTri_c0 ++ arrowCert_a3p33_w0p35_mPosTri_c1 ++ arrowCert_a3p33_w0p35_mPosTri_c2 ++ arrowCert_a3p33_w0p35_mPosTri_c3
private def arrowCert_a3p33_w0p35_lPosTri_c0 : List (List Int) := [
    [1024],
    [0, 1024],
    [-93, 0, 1024],
    [0, 0, 0, 1024],
    [-92, 0, -85, 0, 1024],
    [0, 0, 0, 0, 0, 1024]
  ]
private def arrowCert_a3p33_w0p35_lPosTri_c1 : List (List Int) := [
    [-84, 0, -77, 0, -85, 0, 1024],
    [0, 0, 0, 0, 0, 0, 0, 1024],
    [-79, 0, -72, 0, -80, 0, -81, 0, 1024],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 1024],
    [-53, 0, -49, 0, -54, 0, -54, 0, -71, 0, 1024],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1024]
  ]
private def arrowCert_a3p33_w0p35_lPosTri_c2 : List (List Int) := [
    [-67, 0, -62, 0, -68, 0, -69, 0, -90, 0, -131, 0, 1024],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1024],
    [-61, 0, -56, 0, -62, 0, -63, 0, -82, 0, -119, 0, -97, 0, 1024],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1024],
    [-65, 0, -59, 0, -66, 0, -67, 0, -87, 0, -126, 0, -103, 0, -108, 0, 1024],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1024]
  ]
private def arrowCert_a3p33_w0p35_lPosTri_c3 : List (List Int) := [
    [-35, 0, -32, 0, -35, 0, -36, 0, -46, 0, -68, 0, -55, 0, -58, 0, -57, 0, 1024],
    [-6, 0, -5, 0, -6, 0, -6, 0, -8, 0, -11, 0, -9, 0, -10, 0, -10, 0, -16, 1024],
    [-154, 0, -142, 0, -156, 0, -159, 0, -207, 0, -301, 0, -245, 0, -258, 0, -255, -1, -441, -43, 1024],
    [-32, 0, -29, 0, -32, 0, -33, 0, -43, 0, -62, 0, -51, 0, -53, 0, -53, 0, -91, -9, -2182, 1024]
  ]
private def arrowCert_a3p33_w0p35_lPosTri : List (List Int) := arrowCert_a3p33_w0p35_lPosTri_c0 ++ arrowCert_a3p33_w0p35_lPosTri_c1 ++ arrowCert_a3p33_w0p35_lPosTri_c2 ++ arrowCert_a3p33_w0p35_lPosTri_c3
private def arrowCert_a3p33_w0p35_mNegTri_c0 : List (List Int) := [
    [14217],
    [-1, 9031],
    [-1, -1, 14217],
    [-1, -861, -1, 15198],
    [-1, -1, -1, -1, 14217],
    [-1, -695, -1, -904, -1, 9203]
  ]
private def arrowCert_a3p33_w0p35_mNegTri_c1 : List (List Int) := [
    [-1, -1, -1, -1, -1, -1, 14217],
    [-1, -689, -1, -896, -1, -723, -1, 11106],
    [-1, -1, -1, -1, -1, -1, -1, -1, 14217],
    [-1, -704, -1, -916, -1, -739, -1, -733, -1, 11136],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14217],
    [-1, -979, -1, -1274, -1, -1028, -1, -1019, -1, -1042, -1, 25620]
  ]
private def arrowCert_a3p33_w0p35_mNegTri_c2 : List (List Int) := [
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14217],
    [-1, -679, -1, -883, -1, -713, -1, -707, -1, -723, -1, -1005, -1, 11455],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14217],
    [-1, -873, -1, -1135, -1, -916, -1, -908, -1, -929, -1, -1291, -1, -896, -1, 20903],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14217],
    [-1, -721, -1, -938, -1, -757, -1, -750, -1, -767, -1, -1067, -1, -740, -1, -951, -1, 17594]
  ]
private def arrowCert_a3p33_w0p35_mNegTri_c3 : List (List Int) := [
    [-1, -14, -1, -18, -1, -15, -1, -15, -1, -15, -1, -21, -1, -15, -1, -19, -1, -15, 14210],
    [-1, -585, -1, -761, -1, -614, -1, -609, -1, -623, -1, -866, -1, -601, -1, -772, -1, -637, -13, 9284],
    [-1, -490, -1, -637, -1, -514, -1, -510, -1, -521, -1, -725, -1, -503, -1, -646, -1, -534, -11, -433, 9844],
    [-1, -1619, -1, -2106, -1, -1700, -1, -1685, -1, -1723, -1, -2396, -1, -1662, -1, -2135, -1, -1764, -34, -1431, -1198, 19832]
  ]
private def arrowCert_a3p33_w0p35_mNegTri : List (List Int) := arrowCert_a3p33_w0p35_mNegTri_c0 ++ arrowCert_a3p33_w0p35_mNegTri_c1 ++ arrowCert_a3p33_w0p35_mNegTri_c2 ++ arrowCert_a3p33_w0p35_mNegTri_c3
private def arrowCert_a3p33_w0p35_lNegTri_c0 : List (List Int) := [
    [64],
    [0, 64],
    [0, 0, 64],
    [0, -7, 0, 64],
    [0, 0, 0, 0, 64],
    [0, -6, 0, -5, 0, 64]
  ]
private def arrowCert_a3p33_w0p35_lNegTri_c1 : List (List Int) := [
    [0, 0, 0, 0, 0, 0, 64],
    [0, -6, 0, -4, 0, -7, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 0, 64],
    [0, -6, 0, -5, 0, -7, 0, -6, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64],
    [0, -8, 0, -6, 0, -10, 0, -9, 0, -10, 0, 64]
  ]
private def arrowCert_a3p33_w0p35_lNegTri_c2 : List (List Int) := [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64],
    [0, -6, 0, -4, 0, -7, 0, -6, 0, -7, 0, -4, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64],
    [0, -7, 0, -6, 0, -9, 0, -8, 0, -9, 0, -6, 0, -10, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64],
    [0, -6, 0, -5, 0, -7, 0, -7, 0, -7, 0, -5, 0, -9, 0, -7, 0, 64]
  ]
private def arrowCert_a3p33_w0p35_lNegTri_c3 : List (List Int) := [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64],
    [0, -5, 0, -4, 0, -6, 0, -5, 0, -6, 0, -4, 0, -7, 0, -5, 0, -6, 0, 64],
    [0, -4, 0, -3, 0, -5, 0, -4, 0, -5, 0, -3, 0, -6, 0, -4, 0, -5, 0, -9, 64],
    [0, -13, 0, -11, 0, -16, 0, -15, 0, -17, 0, -10, 0, -19, 0, -15, 0, -16, 0, -31, -28, 64]
  ]
private def arrowCert_a3p33_w0p35_lNegTri : List (List Int) := arrowCert_a3p33_w0p35_lNegTri_c0 ++ arrowCert_a3p33_w0p35_lNegTri_c1 ++ arrowCert_a3p33_w0p35_lNegTri_c2 ++ arrowCert_a3p33_w0p35_lNegTri_c3

/-- Exact bucket-compressed integer `L D L^T` Arrow-Schur witness for `a = 3.33, ω = 0.35`
(`K = 80, effDim = 22, μ ≤ 0.9999999999999999999999999999999999999999999999999999`). -/
def arrowCert_a3p33_w0p35 : ArrowSchurBucketCert where
  K := 80
  n := 22
  bktOf := arrowCert_a3p33_w0p35_bktOf
  qA := 1000000000000000000000000000000000000000000000000000000
  muNum := 9999999999999999999999999999999999999999999999999999
  muDen := 10000000000000000000000000000000000000000000000000000
  dNum := 82954358269401441422822441745392506654011022249051166
  dDen := 100000000000000000000000000000000000000000000000000000
  gapNum := 17045641730598558577177558254607493345988977750948824
  gapDen := 100000000000000000000000000000000000000000000000000000
  aOffCap := 1
  aDiagLo := arrowCert_a3p33_w0p35_aDiagLo
  aDiagHi := arrowCert_a3p33_w0p35_aDiagHi
  bHi := arrowCert_a3p33_w0p35_bHi
  bEff := arrowCert_a3p33_w0p35_bEff
  intraFrob := arrowCert_a3p33_w0p35_intraFrob
  aEffLo := arrowCert_a3p33_w0p35_aEffLo
  aEffHi := arrowCert_a3p33_w0p35_aEffHi
  aEffOffTri := arrowCert_a3p33_w0p35_aEffOffTri
  wPos := arrowCert_a3p33_w0p35_wPos
  denPosNum := 58506
  denPosDen := 1
  scalePos := 33554432
  mPosTri := arrowCert_a3p33_w0p35_mPosTri
  lPosTri := arrowCert_a3p33_w0p35_lPosTri
  dPosVec := arrowCert_a3p33_w0p35_dPosVec
  wNeg := arrowCert_a3p33_w0p35_wNeg
  denNegNum := 7109
  denNegDen := 1
  scaleNeg := 32768
  mNegTri := arrowCert_a3p33_w0p35_mNegTri
  lNegTri := arrowCert_a3p33_w0p35_lNegTri
  dNegVec := arrowCert_a3p33_w0p35_dNegVec

private theorem arrowCert_a3p33_w0p35_metaScalars : checkBktScalars arrowCert_a3p33_w0p35 = true := by decide
private theorem arrowCert_a3p33_w0p35_metaVecs : checkBktVecs arrowCert_a3p33_w0p35 = true := by decide
private theorem arrowCert_a3p33_w0p35_metaEff : checkBktEffMeta arrowCert_a3p33_w0p35 = true := by decide
private theorem arrowCert_a3p33_w0p35_meta : checkBktMeta arrowCert_a3p33_w0p35 = true := by
  simp only [checkBktMeta, Bool.and_eq_true]
  exact ⟨⟨arrowCert_a3p33_w0p35_metaScalars, arrowCert_a3p33_w0p35_metaVecs⟩, arrowCert_a3p33_w0p35_metaEff⟩
private theorem arrowCert_a3p33_w0p35_diag : checkBktDiag arrowCert_a3p33_w0p35 = true := by decide
private theorem arrowCert_a3p33_w0p35_bsum : checkBktBSum arrowCert_a3p33_w0p35 = true := by decide
private theorem arrowCert_a3p33_w0p35_frob : checkBktFrob arrowCert_a3p33_w0p35 = true := by decide
private theorem arrowCert_a3p33_w0p35_posDef : checkBktPosDef arrowCert_a3p33_w0p35 = true := by decide
private theorem arrowCert_a3p33_w0p35_posDom : checkBktPosDom arrowCert_a3p33_w0p35 = true := by decide
private theorem arrowCert_a3p33_w0p35_negDef : checkBktNegDef arrowCert_a3p33_w0p35 = true := by decide
private theorem arrowCert_a3p33_w0p35_negDom : checkBktNegDom arrowCert_a3p33_w0p35 = true := by decide

theorem arrowCert_a3p33_w0p35_valid : checkArrowSchurBucketCert arrowCert_a3p33_w0p35 = true := by
  simp only [checkArrowSchurBucketCert, Bool.and_eq_true]
  exact ⟨⟨⟨⟨⟨⟨⟨arrowCert_a3p33_w0p35_meta, arrowCert_a3p33_w0p35_diag⟩, arrowCert_a3p33_w0p35_bsum⟩, arrowCert_a3p33_w0p35_frob⟩,
    arrowCert_a3p33_w0p35_posDef⟩, arrowCert_a3p33_w0p35_posDom⟩, arrowCert_a3p33_w0p35_negDef⟩, arrowCert_a3p33_w0p35_negDom⟩

/-- Unconditional Zero-RH strict contraction `‖T‖ < 1` for `a = 3.33, ω = 0.35`
via `int_ldl_bucket_arrow_schur_implies_strict_contraction` and kernel `by decide`. -/
theorem arrowCert_a3p33_w0p35_strict_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T P : H →L[ℂ] H) (u : Fin 80 → H) (c : H → Fin 80 → ℂ)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P)
    (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin 80, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin 80, ‖c z p‖ ^ 2)
    {d_cusp d_smooth : ℝ}
    (hc_nn : 0 ≤ d_cusp) (hs_nn : 0 ≤ d_smooth)
    (hd_ub : d_cusp + d_smooth ≤ (arrowCert_a3p33_w0p35.dNum : ℝ) / (arrowCert_a3p33_w0p35.dDen : ℝ))
    (hChannel : ∀ p : Fin 80, ‖(1 - P) (T (u p))‖ ≤ (arrowCert_a3p33_w0p35.bHi.getD p.1 0 : ℝ) / (arrowCert_a3p33_w0p35.qA : ℝ))
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hADiagLo : ∀ p : Fin 80, ((arrowCert_a3p33_w0p35.aDiagLo.getD p.1 0 : ℝ) / (arrowCert_a3p33_w0p35.qA : ℝ)) ≤ (⟪T (u p), u p⟫_ℂ).re)
    (hADiagHi : ∀ p : Fin 80, (⟪T (u p), u p⟫_ℂ).re ≤ ((arrowCert_a3p33_w0p35.aDiagHi.getD p.1 0 : ℝ) / (arrowCert_a3p33_w0p35.qA : ℝ)))
    (hAOff : ∀ p q : Fin 80, p ≠ q →
      ‖⟪T (u p), u q⟫_ℂ‖ ≤ (arrowCert_a3p33_w0p35.aOffCap : ℝ) / (arrowCert_a3p33_w0p35.qA : ℝ)) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ :=
  int_ldl_bucket_arrow_schur_implies_strict_contraction arrowCert_a3p33_w0p35 T P u c hTSymm hIdem hPSymm hExpand hParseval
    hc_nn hs_nn hd_ub hChannel hQQ hADiagLo hADiagHi hAOff arrowCert_a3p33_w0p35_valid

private def arrowCert_a3p33_w0p25_bktOf_c0 : List ℕ := [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 19, 20, 21, 20, 21, 20, 21, 20, 21, 20, 21, 20, 21, 20, 20]
private def arrowCert_a3p33_w0p25_bktOf_c1 : List ℕ := [21, 21, 20, 21, 20, 21, 20, 20, 21, 21, 20, 20, 21, 20, 21, 20, 21, 21, 20, 21, 20, 21, 20, 21, 20, 21, 20, 21, 20, 20, 21, 21, 20, 22, 20, 22]
private def arrowCert_a3p33_w0p25_bktOf_c2 : List ℕ := [22, 20, 20, 22, 20, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22]
private def arrowCert_a3p33_w0p25_bktOf_c3 : List ℕ := [22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22]
private def arrowCert_a3p33_w0p25_bktOf : List ℕ := arrowCert_a3p33_w0p25_bktOf_c0 ++ arrowCert_a3p33_w0p25_bktOf_c1 ++ arrowCert_a3p33_w0p25_bktOf_c2 ++ arrowCert_a3p33_w0p25_bktOf_c3
private def arrowCert_a3p33_w0p25_aDiagLo_c0 : List Int := [9999999999999999999999999999999999999999999999999126493, -9999999999999999999999999999999999999999999994213390769, 9999999999999999999999999999999999999999981808428305886, -9999999999999999999999999999999999999959511984035631421, 9999999999999999999999999999999999924824736771049663898, -9999999999999999999999999999999894203933701923775962635, 9999999999999999999999999999921451819926683103771122522, -9999999999999999999999999966980699434525451859695714686, 9999999999999999999999983878938731323442551579173724020, -9999999999999999999991148892695333186449237709137776964, 9999999999999999997774637667077135577735391994214798511, -9999999999999999671235954699322649731624240580392077843, 9999999999999938219211475864554293924911076898309366861, -9999999999990198187111009988008646516494777225194499257, 9999999999012832528350694014660427046620419087800529080, -9999999925553897363038041427344753978413860957287786193, 9999995135604677482512961383309595466465253806202353213, -9999742673472375346611828931606821576106031012392338777, 9993102586481813197063371529378966637213026058092134951, -9855662391634278668624377236121657584143745972403580507, 8996389672661854174554276708978910080202000655522981820, -8671198924789593584667657839289536635979772719530608062, 8522863116075898932109029919992476801879094335449698961, -8486407460812876343698398479827322216544892797158164630, 8312776765382962138730270341574548047020369965057500243, -8309642690632350724516511364086309494275076828460354441, 8244662874907721036591976383503407146783484785312772479, -8212275032931198872359042198935852692265179258893943003, 8077350845113704408375006236776476186500529477547359936, -7962884305959080662110971031819468775600904585231634203, 7818611813837019251260737401955341280848676492305416806, -7817235829870175083440408068317591092599334153450074855, 7605219740394701073472268245630698669156030993160156920, -7467744561713559382981423329956861750809964390170208785, 7441158252677701467848206504313778287147001960626208684, 7276949981493467531314833825702099589520336502236562427]
private def arrowCert_a3p33_w0p25_aDiagLo_c1 : List Int := [-7276519015894951452909577018484385899675131002315019429, -7258878825890576281212548637372964977076708783332729134, 7184542734303537647121772291558571943757311945562558758, -7163111491214604056630119287472385670395280203593828818, 7158162189114762079923201252240042686893989406531170440, -7100031624411052793282582852502924417622750802672577617, 7065708905570810275785413296760343279151547635786407895, 6870273069394883902473171379958486628355239167146341708, -6867276725660090064064944065738784610026415926430551308, -6807791555296722313469216847719969986784757234360883049, 6793205349564229940426625360382965709989411938348583033, 6689835171977093558143257376174566073436410732669246060, -6668862899772307473878684123202850141842820430878140127, 6589856737824201674467659037920129921617425032259569614, -6579616595049120211079804877483241285619193910229343198, 6544976152471628083517241887036282806512503795609070069, -6525872356831143380310212087971335646491092288509110810, -6436002838760214139001202271134652872014923678316799091, 6430542745046590904466324969518778599453031114205669824, -6344347933401370121122547707873862294717094778912933551, 6331139400940299161501619720479715214854887889716731971, -6291646205027969184047899396135646437899203844975545951, 6254029655379775787701805344184304117280560382705522313, -6250399518063377596204950123607790218642428219180783146, 6224667093111457041485009098562559557339043187758777610, -6204055226632417913700178634398399743349070587724429250, 6098152932901448061536236675891779218408986014924323202, -6084007006682751847482778023071757733657031502645042660, 6083826586781654838160726000402077187648158270798198044, 6048950430456414912240825994728609270983091280307139494, -6048077988562907119694805943048840259249934335440270017, -6009873877617619912536242792206068643658127888187063324, 5913415607303773638253349906030045535709475710183267223, -5911759859983012781862157851800800000525992667371691562, 5885650053165261790657237862552952998910753731737198243, -5854666175714426752393848122889787679276247760616704840]
private def arrowCert_a3p33_w0p25_aDiagLo_c2 : List Int := [-5780377489980447773875683376714295353316475556246668935, 5780147807638378813472877818241280910104023366398755187, 5779231754418116991694738699304080767393586441285182805, -5737395202514901297053550605398655340196347067681020676, 5723806660311463890767972363430232028126397768951993185, -5672059394910615402219461073210019166059200123134476339, 5643467226246297849200227216063365206306811838154400925, -5641130162537243825265794560742840635545587374839383268, 5616998812695045570978090630878511770459337501204214763, -5608883111461687212961238216088928335764445134921565334, 5602925172942493993131043597106669545042942608816991028, -5596087198163236681457611998159419237227103566300992677, -5579207123051230319090851425238009609149264217330824869, 5558838324568420082721649600859205556333878634196289472, 5513948779009772123582891017185201203332249020217783080, -5513924812636887547893586728384533621677097160050335446, 5506497812805383203391802947133805463173114700034649303, -5497618663314500740457535424023675588067911267725985392, 5454727371910661125925661545534188052159439512365472183, -5453425085374934846437121212874550363045636456076492685, 5447522429519011633536277504194314894284267353375307393, -5439394351942728575327949408864340531731852494971921085, 5425092986295280720052382688200823436048868098256813954, -5416382226352352763958795365861697385306517976140861338, 5407388940830794706344662986347112391341350126207717560, -5389948426470646320609631250609087858573165656481240770, 5360223374546075764909851227669406430934322304122007483, -5357723619383915902525858745542271543212331562983874784, 5353801087791349031333674405544669332894834520709227419, -5346411394822354000340287253260385761507006777680461373, 5338055839132131437856366269853912371595367819985650703, -5335763563783339438004347535784575687439797290780852468, 5328105036254985536955934369760032810115317661872021339, 5316470362765244598051379225412959214639461937733643806, -5307488575621269881038149968250246217422830672267592619, -5298964762671441317490205064871480256686667383080867933]
private def arrowCert_a3p33_w0p25_aDiagLo_c3 : List Int := [5293293173490451850510177005683920409918578926836537839, -5282460816725232966815358329382225518335126573729218874, 5274288874409729760696790373843026007784274347969522934, 5210707214056374174710835344098406914362971880669316351, -5204183304913413098637537951812497804800575383583543916, -5176705447219061192064687226655483867413905706069892236, 5163795991696339144486055107545783795965039174158652811, 5114534814102033093950695397833955766099042123181840324, -5102691324304166107579431018451422762201311934818594859, -5002440952579192669981109694609042134682774329337815969, 4995853951865319198044669901188262794899340521249685957, -4989980916264742480592479289268276011676573950871001748]
private def arrowCert_a3p33_w0p25_aDiagLo : List Int := arrowCert_a3p33_w0p25_aDiagLo_c0 ++ arrowCert_a3p33_w0p25_aDiagLo_c1 ++ arrowCert_a3p33_w0p25_aDiagLo_c2 ++ arrowCert_a3p33_w0p25_aDiagLo_c3
private def arrowCert_a3p33_w0p25_aDiagHi_c0 : List Int := [9999999999999999999999999999999999999999999999999126494, -9999999999999999999999999999999999999999999994213390768, 9999999999999999999999999999999999999999981808428305887, -9999999999999999999999999999999999999959511984035631420, 9999999999999999999999999999999999924824736771049663899, -9999999999999999999999999999999894203933701923775962634, 9999999999999999999999999999921451819926683103771122523, -9999999999999999999999999966980699434525451859695714685, 9999999999999999999999983878938731323442551579173724021, -9999999999999999999991148892695333186449237709137776963, 9999999999999999997774637667077135577735391994214798512, -9999999999999999671235954699322649731624240580392077842, 9999999999999938219211475864554293924911076898309366862, -9999999999990198187111009988008646516494777225194499256, 9999999999012832528350694014660427046620419087800529081, -9999999925553897363038041427344753978413860957287786192, 9999995135604677482512961383309595466465253806202353214, -9999742673472375346611828931606821576106031012392338776, 9993102586481813197063371529378966637213026058092134952, -9855662391634278668624377236121657584143745972403580506, 8996389672661854174554276708978910080202000655522981821, -8671198924789593584667657839289536635979772719530608061, 8522863116075898932109029919992476801879094335449698962, -8486407460812876343698398479827322216544892797158164629, 8312776765382962138730270341574548047020369965057500244, -8309642690632350724516511364086309494275076828460354440, 8244662874907721036591976383503407146783484785312772480, -8212275032931198872359042198935852692265179258893943002, 8077350845113704408375006236776476186500529477547359937, -7962884305959080662110971031819468775600904585231634202, 7818611813837019251260737401955341280848676492305416807, -7817235829870175083440408068317591092599334153450074854, 7605219740394701073472268245630698669156030993160156921, -7467744561713559382981423329956861750809964390170208784, 7441158252677701467848206504313778287147001960626208685, 7276949981493467531314833825702099589520336502236562428]
private def arrowCert_a3p33_w0p25_aDiagHi_c1 : List Int := [-7276519015894951452909577018484385899675131002315019428, -7258878825890576281212548637372964977076708783332729133, 7184542734303537647121772291558571943757311945562558759, -7163111491214604056630119287472385670395280203593828817, 7158162189114762079923201252240042686893989406531170441, -7100031624411052793282582852502924417622750802672577616, 7065708905570810275785413296760343279151547635786407896, 6870273069394883902473171379958486628355239167146341709, -6867276725660090064064944065738784610026415926430551307, -6807791555296722313469216847719969986784757234360883048, 6793205349564229940426625360382965709989411938348583034, 6689835171977093558143257376174566073436410732669246061, -6668862899772307473878684123202850141842820430878140126, 6589856737824201674467659037920129921617425032259569615, -6579616595049120211079804877483241285619193910229343197, 6544976152471628083517241887036282806512503795609070070, -6525872356831143380310212087971335646491092288509110809, -6436002838760214139001202271134652872014923678316799090, 6430542745046590904466324969518778599453031114205669825, -6344347933401370121122547707873862294717094778912933550, 6331139400940299161501619720479715214854887889716731972, -6291646205027969184047899396135646437899203844975545950, 6254029655379775787701805344184304117280560382705522314, -6250399518063377596204950123607790218642428219180783145, 6224667093111457041485009098562559557339043187758777611, -6204055226632417913700178634398399743349070587724429249, 6098152932901448061536236675891779218408986014924323203, -6084007006682751847482778023071757733657031502645042659, 6083826586781654838160726000402077187648158270798198045, 6048950430456414912240825994728609270983091280307139495, -6048077988562907119694805943048840259249934335440270016, -6009873877617619912536242792206068643658127888187063323, 5913415607303773638253349906030045535709475710183267224, -5911759859983012781862157851800800000525992667371691561, 5885650053165261790657237862552952998910753731737198244, -5854666175714426752393848122889787679276247760616704839]
private def arrowCert_a3p33_w0p25_aDiagHi_c2 : List Int := [-5780377489980447773875683376714295353316475556246668934, 5780147807638378813472877818241280910104023366398755188, 5779231754418116991694738699304080767393586441285182806, -5737395202514901297053550605398655340196347067681020675, 5723806660311463890767972363430232028126397768951993186, -5672059394910615402219461073210019166059200123134476338, 5643467226246297849200227216063365206306811838154400926, -5641130162537243825265794560742840635545587374839383267, 5616998812695045570978090630878511770459337501204214764, -5608883111461687212961238216088928335764445134921565333, 5602925172942493993131043597106669545042942608816991029, -5596087198163236681457611998159419237227103566300992676, -5579207123051230319090851425238009609149264217330824868, 5558838324568420082721649600859205556333878634196289473, 5513948779009772123582891017185201203332249020217783081, -5513924812636887547893586728384533621677097160050335445, 5506497812805383203391802947133805463173114700034649304, -5497618663314500740457535424023675588067911267725985391, 5454727371910661125925661545534188052159439512365472184, -5453425085374934846437121212874550363045636456076492684, 5447522429519011633536277504194314894284267353375307394, -5439394351942728575327949408864340531731852494971921084, 5425092986295280720052382688200823436048868098256813955, -5416382226352352763958795365861697385306517976140861337, 5407388940830794706344662986347112391341350126207717561, -5389948426470646320609631250609087858573165656481240769, 5360223374546075764909851227669406430934322304122007484, -5357723619383915902525858745542271543212331562983874783, 5353801087791349031333674405544669332894834520709227420, -5346411394822354000340287253260385761507006777680461372, 5338055839132131437856366269853912371595367819985650704, -5335763563783339438004347535784575687439797290780852467, 5328105036254985536955934369760032810115317661872021340, 5316470362765244598051379225412959214639461937733643807, -5307488575621269881038149968250246217422830672267592618, -5298964762671441317490205064871480256686667383080867932]
private def arrowCert_a3p33_w0p25_aDiagHi_c3 : List Int := [5293293173490451850510177005683920409918578926836537840, -5282460816725232966815358329382225518335126573729218873, 5274288874409729760696790373843026007784274347969522935, 5210707214056374174710835344098406914362971880669316352, -5204183304913413098637537951812497804800575383583543915, -5176705447219061192064687226655483867413905706069892235, 5163795991696339144486055107545783795965039174158652812, 5114534814102033093950695397833955766099042123181840325, -5102691324304166107579431018451422762201311934818594858, -5002440952579192669981109694609042134682774329337815968, 4995853951865319198044669901188262794899340521249685958, -4989980916264742480592479289268276011676573950871001747]
private def arrowCert_a3p33_w0p25_aDiagHi : List Int := arrowCert_a3p33_w0p25_aDiagHi_c0 ++ arrowCert_a3p33_w0p25_aDiagHi_c1 ++ arrowCert_a3p33_w0p25_aDiagHi_c2 ++ arrowCert_a3p33_w0p25_aDiagHi_c3
private def arrowCert_a3p33_w0p25_bHi_c0 : List Int := [305630125271504632327144350269, 24103375793678092888458783458848, 1307662783921350960623220451301221, 62665355732591290743320742583730798, 2768499352382410160684586979237288812, 101069031200313418913330973671217112116, 2640584440871418558115814192620439704782, 52078286697975985000557524475919449736320, 1215269502073945112749642223237998148552395, 28746802365359295514642279360517743006222568, 415034353983568242818249598603958434053957742, 5109469177094943834983308601019698590400276050, 68675403716425277168089919322204871617110660266, 881645678069796335404387650939882563367090412174, 8442742034179108692070705077978828961155993904337, 71198458090594087525537934342261691018451609660418, 583829744975364166657551858602112639672497835414181, 3785437392621983716007750847716138015689714615984885, 19758024425620029727228926820359017394688325762454502, 78061686610527466947686019240217032510792573578507799, 128753423323041068677378799569853835608610930448883699, 65275546451861414938540274124633337880574810869573991, 67744872987639299327691885998710723406079502477010239, 22878188729647314419371877800231492520436540115095550, 7920489775896087447426876160869799151698528782193361, 15386704061143039409840592788991514331520795461635996, 62046614438886729298544109673338565330370503113846116, 17100379640633992220248972766667853061040110808474795, 135012680659779167544615389158240366887647770578820842, 25198737532584618437456441130428973494141547075007298, 9189076736942271271830688891045331284622424152166596, 40684378563948798568726981949268019259040542684480843, 198755920202856914331776717628063102824708503472938074, 29455218193887314369967031240020185214295971881825113, 73369739358718733443191176107828002288925816041321457, 9648538011764389888783344565064422757802477446626003]
private def arrowCert_a3p33_w0p25_bHi_c1 : List Int := [30816256672640317435538709749376688678548801394479008, 65881714650122290670162409141235337205070199425509714, 107694666171557191328102984120514728226385202498906804, 26566903004450280217968775517862159860258974244308740, 16211525123725868378115849024604958121581892245041606, 113838275606880665088433462585286740046080894325632725, 45885224592855861791339964890035460612054475705045646, 90210578645847001272972894493925270399441103518242348, 24953914638121375317642437965388384534283758806638465, 54051262561602544027510633369756516978860761075650114, 133878741237493040877938575866999565802025867468451644, 39159746181907970270855818388707640549709405530250202, 19407061333350884319993568337095917729103938286902205, 190967548504892779262808369539549357067456590380848907, 176934338771577493715626020262625742088401602025480843, 58338746162752345468360217751490403404080122368403542, 30853071620558515449642495084544158107783662019243569, 73455895734072714813998623638629613439853027093263573, 21356572056464083470364681639647519351443742236551235, 18739930915226315686644871590378722421735017740153434, 23328206085119596362088036881464373966592754899240177, 60503570848166282857749567496483153777351737307018500, 65708115034486461637212269155668415219249199471310002, 20027398130491389889174774281153712522627120960253858, 125951028345166764125949108486186022663222549110158619, 149353714448470029398371314635123458447468338524988448, 147068667555167904107166850227492513759843358148296192, 60347530452872521345998182080995968102122340505663374, 8663802319741846536264820311537284238616505401561652, 94135565103633861549931371176223729362012259771477042, 83024562780087551388983017702071128515774103145198520, 189262611483492526595180811281538688724508240111128999, 38894640543240714110556075544268206046639015595406594, 26278603920568748628483061459774805046989999023635105, 91030068117950372313368911114355317144075233480209887, 178889253283235165665145380333715123394676206544021381]
private def arrowCert_a3p33_w0p25_bHi_c2 : List Int := [24560626734193902020437351746473758399969761238809577, 47548816244166411890681982460089911187010593817646960, 53014764563267586978199073519712323948490536252323698, 141324208906489391351146125881906477748476677101060143, 21904145159250059503170513954152527951447477466847469, 63321433452317948610502690473018482348373731593307236, 93663524198490901219099973408642153666260775773900136, 52316113753782465754106667648615087914783103497142391, 144161510725739253771657823657405698070666651996778183, 109952223580682494948039199978327087326717786575736713, 431877193538346068743972731439148465145079433356543400, 589572076095195805320351769648186630390105525286284119, 305178175136009478443890734171894868938577771646574234, 358768868974205257762800556250047138494933760497079039, 120378145244216776036606973039318699438164349382203193, 96228942724154746243916333305763566649807592176045456, 224638426730870581431556261994287002066395711333002644, 52483207052800518780207605636121961612729540654947797, 957069415325286755799718586131224405045345169324192483, 893737305832331136344407825320458646043874665649691673, 79131368506489582942265031757873279256984795402015142, 232336200892375363565715812390141545080895906707878248, 54353039708123303019089389943608326667741089404114916, 155923977229414152199571833889809935111321496257275337, 37618071726563133861288896561802346345983049790762122, 130994056915063878246866420909131955949981370681335367, 117352714272876064492535219425154926797216997947033906, 81017818060471831676552289136491471293378622248349127, 11272529332334997837994816072168277539608980000715426, 28861291150901921230863274137756779843384463392097329, 53983613481602425151628324828043809816562949836840113, 6718907198879285643639039884841864902772029788963399, 74585007381157907973142340376173432752648159763323518, 66055687134435799152889424985746111175189352482557239, 133820405042854368300631481078395181958602435847422973, 97210984196837258235435039413981572355447435980007006]
private def arrowCert_a3p33_w0p25_bHi_c3 : List Int := [54692481703200302520755691479048245968651685410529901, 25876431930863357665847327152815640277746132182057837, 83699334160624548427607365709352693026440070098685153, 31395621054647882063253636596383772079387954433381695, 20347743723713015012941937154174479204513815302700356, 106654956574491549502733800928145795897726933443608152, 97450787259633579854980918581305570685900700266737929, 157406491607672101881578328610871492599026494127722980, 51038497327322914052146540759696651565598480817389867, 38608989497414308982492625783266898802531644686891585, 46837709747679958074351133343953461756304633130400921, 91196072337781921192126331451243196957528163726710486]
private def arrowCert_a3p33_w0p25_bHi : List Int := arrowCert_a3p33_w0p25_bHi_c0 ++ arrowCert_a3p33_w0p25_bHi_c1 ++ arrowCert_a3p33_w0p25_bHi_c2 ++ arrowCert_a3p33_w0p25_bHi_c3
private def arrowCert_a3p33_w0p25_bEff : List Int := [305630125271504632327144350269, 24103375793678092888458783458848, 1307662783921350960623220451301221, 62665355732591290743320742583730798, 2768499352382410160684586979237288812, 101069031200313418913330973671217112116, 2640584440871418558115814192620439704782, 52078286697975985000557524475919449736320, 1215269502073945112749642223237998148552395, 28746802365359295514642279360517743006222568, 415034353983568242818249598603958434053957742, 5109469177094943834983308601019698590400276050, 68675403716425277168089919322204871617110660266, 881645678069796335404387650939882563367090412174, 8442742034179108692070705077978828961155993904337, 71198458090594087525537934342261691018451609660418, 583829744975364166657551858602112639672497835414181, 3785437392621983716007750847716138015689714615984885, 19758024425620029727228926820359017394688325762454502, 101757180980357944310188538193120959935495286603657264, 486727328830602008261488855872195874408954768194995793, 371233661609523542688755065237245410796150463175094647, 1699788293779161683808077745356410375422820380579317309]
private def arrowCert_a3p33_w0p25_intraFrob : List Int := [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 29, 23, 47]
private def arrowCert_a3p33_w0p25_aEffLo : List Int := [9999999999999999999999999999999999999999999999999126493, -9999999999999999999999999999999999999999999994213390769, 9999999999999999999999999999999999999999981808428305886, -9999999999999999999999999999999999999959511984035631421, 9999999999999999999999999999999999924824736771049663898, -9999999999999999999999999999999894203933701923775962635, 9999999999999999999999999999921451819926683103771122522, -9999999999999999999999999966980699434525451859695714686, 9999999999999999999999983878938731323442551579173724020, -9999999999999999999991148892695333186449237709137776964, 9999999999999999997774637667077135577735391994214798511, -9999999999999999671235954699322649731624240580392077843, 9999999999999938219211475864554293924911076898309366861, -9999999999990198187111009988008646516494777225194499257, 9999999999012832528350694014660427046620419087800529080, -9999999925553897363038041427344753978413860957287786193, 9999995135604677482512961383309595466465253806202353213, -9999742673472375346611828931606821576106031012392338777, 9993102586481813197063371529378966637213026058092134951, -9855662391634278668624377236121657584143745972403580509, 5723806660311463890767972363430232028126397768951993156, -8486407460812876343698398479827322216544892797158164653, -5911759859983012781862157851800800000525992667371691609]
private def arrowCert_a3p33_w0p25_aEffHi : List Int := [9999999999999999999999999999999999999999999999999126494, -9999999999999999999999999999999999999999999994213390768, 9999999999999999999999999999999999999999981808428305887, -9999999999999999999999999999999999999959511984035631420, 9999999999999999999999999999999999924824736771049663899, -9999999999999999999999999999999894203933701923775962634, 9999999999999999999999999999921451819926683103771122523, -9999999999999999999999999966980699434525451859695714685, 9999999999999999999999983878938731323442551579173724021, -9999999999999999999991148892695333186449237709137776963, 9999999999999999997774637667077135577735391994214798512, -9999999999999999671235954699322649731624240580392077842, 9999999999999938219211475864554293924911076898309366862, -9999999999990198187111009988008646516494777225194499256, 9999999999012832528350694014660427046620419087800529081, -9999999925553897363038041427344753978413860957287786192, 9999995135604677482512961383309595466465253806202353214, -9999742673472375346611828931606821576106031012392338776, 9993102586481813197063371529378966637213026058092134952, -8671198924789593584667657839289536635979772719530608059, 8996389672661854174554276708978910080202000655522981850, -6009873877617619912536242792206068643658127888187063300, 5643467226246297849200227216063365206306811838154400973]
private def arrowCert_a3p33_w0p25_wPos : List Int := [4835703278458516698824704, 1, 1180591620717411303424, 1, 576460752303423488, 1, 562949953421312, 1, 1099511627776, 1, 4294967296, 1, 16777216, 1, 131072, 1, 2048, 1, 64, 1, 4, 1, 2]
private def arrowCert_a3p33_w0p25_dPosVec : List Int := [114253, 118037, 144976, 118037, 141637, 118037, 141752, 118037, 108146, 118037, 240938, 118037, 95769, 118037, 93134, 118037, 114024, 118037, 163284, 109439, 73250, 91487, 25777]
private def arrowCert_a3p33_w0p25_wNeg : List Int := [1, 75557863725914323419136, 1, 18446744073709551616, 1, 18014398509481984, 1, 35184372088832, 1, 68719476736, 1, 268435456, 1, 1048576, 1, 16384, 1, 256, 1, 16, 1, 4, 2]
private def arrowCert_a3p33_w0p25_dNegVec : List Int := [93795, 153811, 93795, 57922, 93795, 159672, 93795, 193203, 93795, 195916, 93795, 107104, 93795, 42807, 93795, 88868, 93795, 73905, 93763, 171832, 70489, 106470, 21527]
private def arrowCert_a3p33_w0p25_aEffOffTri_c0 : List (List Int) := [
    [],
    [1],
    [1, 1],
    [1, 1, 1],
    [1, 1, 1, 1],
    [1, 1, 1, 1, 1]
  ]
private def arrowCert_a3p33_w0p25_aEffOffTri_c1 : List (List Int) := [
    [1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a3p33_w0p25_aEffOffTri_c2 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  ]
private def arrowCert_a3p33_w0p25_aEffOffTri_c3 : List (List Int) := [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 8],
    [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 7, 26],
    [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 10, 37, 33]
  ]
private def arrowCert_a3p33_w0p25_aEffOffTri : List (List Int) := arrowCert_a3p33_w0p25_aEffOffTri_c0 ++ arrowCert_a3p33_w0p25_aEffOffTri_c1 ++ arrowCert_a3p33_w0p25_aEffOffTri_c2 ++ arrowCert_a3p33_w0p25_aEffOffTri_c3
private def arrowCert_a3p33_w0p25_mPosTri_c0 : List (List Int) := [
    [15604],
    [-1, 16077],
    [-850, -1, 19495],
    [-1, -1, -1, 16077],
    [-879, -1, -918, -1, 19133],
    [-1, -1, -1, -1, -1, 16077]
  ]
private def arrowCert_a3p33_w0p25_mPosTri_c1 : List (List Int) := [
    [-819, -1, -855, -1, -884, -1, 19188],
    [-1, -1, -1, -1, -1, -1, -1, 16077],
    [-736, -1, -769, -1, -795, -1, -740, -1, 15002],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, 16077],
    [-982, -1, -1026, -1, -1060, -1, -988, -1, -888, -1, 31817],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 16077]
  ]
private def arrowCert_a3p33_w0p25_mPosTri_c2 : List (List Int) := [
    [-635, -1, -663, -1, -685, -1, -639, -1, -574, -1, -766, -1, 13485],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 16077],
    [-610, -1, -637, -1, -658, -1, -613, -1, -551, -1, -735, -1, -475, -1, 13177],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 16077],
    [-659, -1, -688, -1, -711, -1, -663, -1, -596, -1, -794, -1, -514, -1, -493, -1, 15869],
    [-3, -1, -3, -1, -3, -1, -3, -1, -2, -1, -3, -1, -2, -1, -2, -1, -2, 16077]
  ]
private def arrowCert_a3p33_w0p25_mPosTri_c3 : List (List Int) := [
    [-697, -1, -728, -1, -752, -1, -701, -1, -630, -1, -840, -1, -543, -1, -522, -1, -564, -2, 22115],
    [-57, -1, -59, -1, -61, -1, -57, -1, -51, -1, -68, -1, -44, -1, -42, -1, -46, -1, -48, 15005],
    [-1072, -1, -1120, -1, -1158, -1, -1079, -1, -970, -1, -1293, -1, -836, -1, -803, -1, -868, -3, -918, -74, 11496],
    [-205, -1, -214, -1, -221, -1, -206, -1, -185, -1, -247, -1, -160, -1, -154, -1, -166, -1, -175, -15, -270, 12819],
    [-1872, -1, -1956, -1, -2022, -1, -1883, -1, -1693, -1, -2258, -1, -1460, -1, -1402, -1, -1515, -5, -1602, -129, -2466, -471, 9703]
  ]
private def arrowCert_a3p33_w0p25_mPosTri : List (List Int) := arrowCert_a3p33_w0p25_mPosTri_c0 ++ arrowCert_a3p33_w0p25_mPosTri_c1 ++ arrowCert_a3p33_w0p25_mPosTri_c2 ++ arrowCert_a3p33_w0p25_mPosTri_c3
private def arrowCert_a3p33_w0p25_lPosTri_c0 : List (List Int) := [
    [64],
    [0, 64],
    [-4, 0, 64],
    [0, 0, 0, 64],
    [-4, 0, -3, 0, 64],
    [0, 0, 0, 0, 0, 64]
  ]
private def arrowCert_a3p33_w0p25_lPosTri_c1 : List (List Int) := [
    [-4, 0, -3, 0, -4, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 64],
    [-3, 0, -3, 0, -3, 0, -3, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 64],
    [-4, 0, -4, 0, -4, 0, -4, 0, -5, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64]
  ]
private def arrowCert_a3p33_w0p25_lPosTri_c2 : List (List Int) := [
    [-3, 0, -2, 0, -3, 0, -3, 0, -3, 0, -2, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64],
    [-3, 0, -2, 0, -3, 0, -3, 0, -3, 0, -2, 0, -4, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64],
    [-3, 0, -3, 0, -3, 0, -3, 0, -4, 0, -2, 0, -4, 0, -4, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64]
  ]
private def arrowCert_a3p33_w0p25_lPosTri_c3 : List (List Int) := [
    [-3, 0, -3, 0, -3, 0, -3, 0, -4, 0, -2, 0, -4, 0, -4, 0, -4, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64],
    [-5, 0, -4, 0, -5, 0, -5, 0, -6, 0, -4, 0, -6, 0, -6, 0, -6, 0, -5, -1, 64],
    [-1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -3, 64],
    [-8, 0, -7, 0, -8, 0, -8, 0, -10, 0, -6, 0, -11, 0, -11, 0, -11, 0, -8, -1, -30, -6, 64]
  ]
private def arrowCert_a3p33_w0p25_lPosTri : List (List Int) := arrowCert_a3p33_w0p25_lPosTri_c0 ++ arrowCert_a3p33_w0p25_lPosTri_c1 ++ arrowCert_a3p33_w0p25_lPosTri_c2 ++ arrowCert_a3p33_w0p25_lPosTri_c3
private def arrowCert_a3p33_w0p25_mNegTri_c0 : List (List Int) := [
    [13047],
    [-1, 20549],
    [-1, -1, 13047],
    [-1, -637, -1, 8584],
    [-1, -1, -1, -1, 13047],
    [-1, -1003, -1, -637, -1, 21396]
  ]
private def arrowCert_a3p33_w0p25_mNegTri_c1 : List (List Int) := [
    [-1, -1, -1, -1, -1, -1, 13047],
    [-1, -1009, -1, -641, -1, -1009, -1, 25652],
    [-1, -1, -1, -1, -1, -1, -1, -1, 13047],
    [-1, -1088, -1, -691, -1, -1088, -1, -1095, -1, 26089],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 13047],
    [-1, -756, -1, -480, -1, -755, -1, -760, -1, -820, -1, 14886]
  ]
private def arrowCert_a3p33_w0p25_mNegTri_c2 : List (List Int) := [
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 13047],
    [-1, -509, -1, -324, -1, -509, -1, -513, -1, -553, -1, -384, -1, 6772],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 13047],
    [-1, -643, -1, -408, -1, -643, -1, -647, -1, -697, -1, -484, -1, -327, -1, 12626],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 13047],
    [-1, -534, -1, -339, -1, -534, -1, -537, -1, -579, -1, -402, -1, -271, -1, -342, -1, 10718]
  ]
private def arrowCert_a3p33_w0p25_mNegTri_c3 : List (List Int) := [
    [-1, -11, -1, -7, -1, -11, -1, -11, -1, -12, -1, -9, -1, -6, -1, -7, -1, -6, 13043],
    [-1, -897, -1, -569, -1, -897, -1, -902, -1, -973, -1, -676, -1, -456, -1, -575, -1, -477, -10, 23305],
    [-1, -268, -1, -171, -1, -268, -1, -270, -1, -291, -1, -202, -1, -137, -1, -172, -1, -143, -3, -240, 10186],
    [-1, -818, -1, -519, -1, -818, -1, -823, -1, -887, -1, -616, -1, -415, -1, -524, -1, -436, -9, -731, -219, 15132],
    [-1, -1872, -1, -1189, -1, -1872, -1, -1884, -1, -2031, -1, -1410, -1, -951, -1, -1199, -1, -996, -21, -1674, -501, -1527, 7174]
  ]
private def arrowCert_a3p33_w0p25_mNegTri : List (List Int) := arrowCert_a3p33_w0p25_mNegTri_c0 ++ arrowCert_a3p33_w0p25_mNegTri_c1 ++ arrowCert_a3p33_w0p25_mNegTri_c2 ++ arrowCert_a3p33_w0p25_mNegTri_c3
private def arrowCert_a3p33_w0p25_lNegTri_c0 : List (List Int) := [
    [64],
    [0, 64],
    [0, 0, 64],
    [0, -2, 0, 64],
    [0, 0, 0, 0, 64],
    [0, -3, 0, -6, 0, 64]
  ]
private def arrowCert_a3p33_w0p25_lNegTri_c1 : List (List Int) := [
    [0, 0, 0, 0, 0, 0, 64],
    [0, -3, 0, -6, 0, -4, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 0, 64],
    [0, -4, 0, -6, 0, -4, 0, -3, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64],
    [0, -3, 0, -4, 0, -3, 0, -2, 0, -3, 0, 64]
  ]
private def arrowCert_a3p33_w0p25_lNegTri_c2 : List (List Int) := [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64],
    [0, -2, 0, -3, 0, -2, 0, -2, 0, -2, 0, -2, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64],
    [0, -2, 0, -4, 0, -2, 0, -2, 0, -2, 0, -3, 0, -5, 0, 64],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64],
    [0, -2, 0, -3, 0, -2, 0, -2, 0, -2, 0, -3, 0, -4, 0, -3, 0, 64]
  ]
private def arrowCert_a3p33_w0p25_lNegTri_c3 : List (List Int) := [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64],
    [0, -3, 0, -5, 0, -3, 0, -3, 0, -3, 0, -4, 0, -8, 0, -5, 0, -5, 0, 64],
    [0, -1, 0, -2, 0, -1, 0, -1, 0, -1, 0, -1, 0, -2, 0, -1, 0, -2, 0, -1, 64],
    [0, -3, 0, -5, 0, -3, 0, -3, 0, -3, 0, -4, 0, -7, 0, -4, 0, -5, 0, -4, -3, 64],
    [0, -6, 0, -11, 0, -7, 0, -6, 0, -7, 0, -9, 0, -16, 0, -10, 0, -11, 0, -8, -6, -13, 64]
  ]
private def arrowCert_a3p33_w0p25_lNegTri : List (List Int) := arrowCert_a3p33_w0p25_lNegTri_c0 ++ arrowCert_a3p33_w0p25_lNegTri_c1 ++ arrowCert_a3p33_w0p25_lNegTri_c2 ++ arrowCert_a3p33_w0p25_lNegTri_c3

/-- Exact bucket-compressed integer `L D L^T` Arrow-Schur witness for `a = 3.33, ω = 0.25`
(`K = 120, effDim = 23, μ ≤ 0.99999999999999999999999999999999999999999999999999999`). -/
def arrowCert_a3p33_w0p25 : ArrowSchurBucketCert where
  K := 120
  n := 23
  bktOf := arrowCert_a3p33_w0p25_bktOf
  qA := 10000000000000000000000000000000000000000000000000000000
  muNum := 99999999999999999999999999999999999999999999999999999
  muDen := 100000000000000000000000000000000000000000000000000000
  dNum := 784190992366174373076746308873974031228293313233734807
  dDen := 1000000000000000000000000000000000000000000000000000000
  gapNum := 215809007633825626923253691126025968771706686766265183
  gapDen := 1000000000000000000000000000000000000000000000000000000
  aOffCap := 1
  aDiagLo := arrowCert_a3p33_w0p25_aDiagLo
  aDiagHi := arrowCert_a3p33_w0p25_aDiagHi
  bHi := arrowCert_a3p33_w0p25_bHi
  bEff := arrowCert_a3p33_w0p25_bEff
  intraFrob := arrowCert_a3p33_w0p25_intraFrob
  aEffLo := arrowCert_a3p33_w0p25_aEffLo
  aEffHi := arrowCert_a3p33_w0p25_aEffHi
  aEffOffTri := arrowCert_a3p33_w0p25_aEffOffTri
  wPos := arrowCert_a3p33_w0p25_wPos
  denPosNum := 8039
  denPosDen := 1
  scalePos := 32768
  mPosTri := arrowCert_a3p33_w0p25_mPosTri
  lPosTri := arrowCert_a3p33_w0p25_lPosTri
  dPosVec := arrowCert_a3p33_w0p25_dPosVec
  wNeg := arrowCert_a3p33_w0p25_wNeg
  denNegNum := 6524
  denNegDen := 1
  scaleNeg := 32768
  mNegTri := arrowCert_a3p33_w0p25_mNegTri
  lNegTri := arrowCert_a3p33_w0p25_lNegTri
  dNegVec := arrowCert_a3p33_w0p25_dNegVec

private theorem arrowCert_a3p33_w0p25_metaScalars : checkBktScalars arrowCert_a3p33_w0p25 = true := by decide
private theorem arrowCert_a3p33_w0p25_metaVecs : checkBktVecs arrowCert_a3p33_w0p25 = true := by decide
private theorem arrowCert_a3p33_w0p25_metaEff : checkBktEffMeta arrowCert_a3p33_w0p25 = true := by decide
private theorem arrowCert_a3p33_w0p25_meta : checkBktMeta arrowCert_a3p33_w0p25 = true := by
  simp only [checkBktMeta, Bool.and_eq_true]
  exact ⟨⟨arrowCert_a3p33_w0p25_metaScalars, arrowCert_a3p33_w0p25_metaVecs⟩, arrowCert_a3p33_w0p25_metaEff⟩
private theorem arrowCert_a3p33_w0p25_diag : checkBktDiag arrowCert_a3p33_w0p25 = true := by decide
private theorem arrowCert_a3p33_w0p25_bsum : checkBktBSum arrowCert_a3p33_w0p25 = true := by decide
private theorem arrowCert_a3p33_w0p25_frob : checkBktFrob arrowCert_a3p33_w0p25 = true := by decide
private theorem arrowCert_a3p33_w0p25_posDef : checkBktPosDef arrowCert_a3p33_w0p25 = true := by decide
private theorem arrowCert_a3p33_w0p25_posDom : checkBktPosDom arrowCert_a3p33_w0p25 = true := by decide
private theorem arrowCert_a3p33_w0p25_negDef : checkBktNegDef arrowCert_a3p33_w0p25 = true := by decide
private theorem arrowCert_a3p33_w0p25_negDom : checkBktNegDom arrowCert_a3p33_w0p25 = true := by decide

theorem arrowCert_a3p33_w0p25_valid : checkArrowSchurBucketCert arrowCert_a3p33_w0p25 = true := by
  simp only [checkArrowSchurBucketCert, Bool.and_eq_true]
  exact ⟨⟨⟨⟨⟨⟨⟨arrowCert_a3p33_w0p25_meta, arrowCert_a3p33_w0p25_diag⟩, arrowCert_a3p33_w0p25_bsum⟩, arrowCert_a3p33_w0p25_frob⟩,
    arrowCert_a3p33_w0p25_posDef⟩, arrowCert_a3p33_w0p25_posDom⟩, arrowCert_a3p33_w0p25_negDef⟩, arrowCert_a3p33_w0p25_negDom⟩

/-- Unconditional Zero-RH strict contraction `‖T‖ < 1` for `a = 3.33, ω = 0.25`
via `int_ldl_bucket_arrow_schur_implies_strict_contraction` and kernel `by decide`. -/
theorem arrowCert_a3p33_w0p25_strict_contraction
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    (T P : H →L[ℂ] H) (u : Fin 120 → H) (c : H → Fin 120 → ℂ)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P)
    (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin 120, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin 120, ‖c z p‖ ^ 2)
    {d_cusp d_smooth : ℝ}
    (hc_nn : 0 ≤ d_cusp) (hs_nn : 0 ≤ d_smooth)
    (hd_ub : d_cusp + d_smooth ≤ (arrowCert_a3p33_w0p25.dNum : ℝ) / (arrowCert_a3p33_w0p25.dDen : ℝ))
    (hChannel : ∀ p : Fin 120, ‖(1 - P) (T (u p))‖ ≤ (arrowCert_a3p33_w0p25.bHi.getD p.1 0 : ℝ) / (arrowCert_a3p33_w0p25.qA : ℝ))
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hADiagLo : ∀ p : Fin 120, ((arrowCert_a3p33_w0p25.aDiagLo.getD p.1 0 : ℝ) / (arrowCert_a3p33_w0p25.qA : ℝ)) ≤ (⟪T (u p), u p⟫_ℂ).re)
    (hADiagHi : ∀ p : Fin 120, (⟪T (u p), u p⟫_ℂ).re ≤ ((arrowCert_a3p33_w0p25.aDiagHi.getD p.1 0 : ℝ) / (arrowCert_a3p33_w0p25.qA : ℝ)))
    (hAOff : ∀ p q : Fin 120, p ≠ q →
      ‖⟪T (u p), u q⟫_ℂ‖ ≤ (arrowCert_a3p33_w0p25.aOffCap : ℝ) / (arrowCert_a3p33_w0p25.qA : ℝ)) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ :=
  int_ldl_bucket_arrow_schur_implies_strict_contraction arrowCert_a3p33_w0p25 T P u c hTSymm hIdem hPSymm hExpand hParseval
    hc_nn hs_nn hd_ub hChannel hQQ hADiagLo hADiagHi hAOff arrowCert_a3p33_w0p25_valid

end HilbertPolya.InKernelIntervalCAP
