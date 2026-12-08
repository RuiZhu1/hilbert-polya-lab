import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.GroupTheory.Perm.Fin

/-!
# Higher-Order Schatten–König Regularized Determinants & `ω → 0⁺` Anomaly Cancellation

Strictly unconditional (Zero-RH isolated: zero dependence on critical-line conjectures)
formalization of König's higher-order `p`-regularized determinants `det_p(I ± H_{ω,a})`
for `p > 1 / ω` and exact parity-reflection anomaly cancellation as `ω → 0⁺`:

1. **Sharp Weierstrass / König Log-Remainder Bound & Schatten-`p` Summability:**
   - `weierstrass_log_remainder_bound`: For `|λ| ≤ r < 1` and `m : ℕ`,
     `|log((1 + λ) / (1 - λ)) - 2 * ∑_{k < m} λ^(2k+1) / (2k+1)| ≤ 2 * |λ|^(2m+1) / ((2m+1) * (1 - r²))`.
   - `schatten_p_det_series_summable`: Any eigenvalue sequence in `𝒮_{2m+1}` (`Summable (|λ j|^(2m+1))`,
     `|λ j| ≤ r < 1`) makes the König log-ratio remainder series `Summable`.
   - `schatten_even_summable_implies_odd_summable`: Contraction `|λ j| ≤ r < 1` lifts `𝒮_{2m}`
     summability (`m ≥ 1`) to `𝒮_{2m+1}`.

2. **Exact Even-Counterterm Cancellation (`det_{2m}` vs `det_{2m+1}`):**
   - `konig_even_counterterm_cancels`: `((-λ)^(2k) / (2k)) - (λ^(2k) / (2k)) = 0`.
   - `konig_ratio_even_counterterms_cancel`: The log-ratios of `det_{2m}(I+T)/det_{2m}(I-T)` and
     `det_{2m+1}(I+T)/det_{2m+1}(I-T)` coincide identically.
   - `konig_log_ratio_eq_weierstrass` & `konig_det_prod_ratio_eq_exp`: Exact match between
     König's regularized determinant ratio and the truncated Weierstrass odd-power remainder.

3. **Odd vs Even Cyclic-Sum Jacobians (`T_{2r+1}` vs `T_{2r}`):**
   - `odd_cyclic_sum_left_inv`, `odd_cyclic_sum_right_inv`, `odd_cyclic_sum_det_eq_two`,
     `three_cyclic_sum_det_eq_two_ne_zero`, `odd_cyclic_sum_invertible_det_two`:
     The `(2r+1) × (2r+1)` cyclic-sum system `u_i = t_i + t_{(i+1) mod (2r+1)}` is globally
     invertible with Jacobian determinant `det = 2 ≠ 0` and explicit alternating inverse
     `t_i = (1/2) * ∑_{s=0}^{2r} (-1)^s u_{(i+s) mod (2r+1)}`.
   - `even_cyclic_sum_ker_nontrivial`: For even `2r ≥ 2`, the alternating vector `((-1)^i)` lies
     in the kernel and `det = 0`, explaining why only odd continuous traces `T_{2k+1}` exist
     and enter `m_ω^{(p)}(a)`.

4. **Order-`p` Invariance & `ω → 0⁺` Parity-Reflection Anomaly Cancellation:**
   - `konig_completed_scale_p_invariant`: Raising regularization order `p ↦ p + 2` preserves
     `m_ω^{(p)}(a) = (det_p(I+H)/det_p(I-H)) * exp(2 * ∑_{k<m} T_{2k+1}/(2k+1))` whenever
     `T_{2m+1} = ∑_j λ_j^(2m+1)`.
   - `konig_completed_scale_finite_eq_det_one`: Finite-rank matrices using discrete eigenvalues in
     `T_{2k+1}` collapse identically to `det_1`, explaining why continuous traces `T_{2k+1}(ω, a)`
     are essential to eliminate the `O(M^{-2ω})` truncation bias.
   - `parity_reflection_odd_trace_vanishes`, `balanced_parity_operator_odd_trace_vanishes`,
     `parity_reflection_log_p_anomaly_cancels`: On balanced parity subspaces (`Tr(R_L^{2k+1}) = 0`)
     under `H_{ω,a} = R_L + 2ω K_1 + O(ω²)`, both the `± log ω` divergences and the `± 1` odd
     König counterterms cancel identically between parity partners, converging to the finite
     trace-free ratio.
-/

set_option autoImplicit false

namespace HilbertPolya.SchattenKonigDeterminant

open Real Filter Topology Finset

/-! ### Part 1: Sharp Weierstrass / König Log-Remainder Bound & Schatten-`p` Summability -/

section WeierstrassBounds

/--
Truncated odd-power Weierstrass log-determinant remainder:
`log((1 + x) / (1 - x)) - 2 * ∑_{k < m} x^(2k+1) / (2k+1)`.
-/
noncomputable def weierstrassOddLogRemainder (m : ℕ) (x : ℝ) : ℝ :=
  Real.log ((1 + x) / (1 - x)) - 2 * ∑ k ∈ Finset.range m, x ^ (2 * k + 1) / (2 * k + 1)

private noncomputable def halfOddLogRemainder (m : ℕ) (t : ℝ) : ℝ :=
  1 / 2 * Real.log ((1 + t) / (1 - t)) - ∑ k ∈ Finset.range m, t ^ (2 * k + 1) / (2 * k + 1)

private lemma halfOddLogRemainder_zero (m : ℕ) : halfOddLogRemainder m 0 = 0 := by
  unfold halfOddLogRemainder
  simp

private lemma halfOddLogRemainder_neg (m : ℕ) (t : ℝ) :
    halfOddLogRemainder m (-t) = -halfOddLogRemainder m t := by
  unfold halfOddLogRemainder
  have hfrac : (1 + -t) / (1 - -t) = ((1 + t) / (1 - t))⁻¹ := by
    rw [inv_div]
    ring_nf
  have hlog : Real.log ((1 + -t) / (1 - -t)) = -Real.log ((1 + t) / (1 - t)) := by
    rw [hfrac, Real.log_inv]
  have hsum :
      (∑ k ∈ Finset.range m, (-t) ^ (2 * k + 1) / (2 * k + 1)) =
        -(∑ k ∈ Finset.range m, t ^ (2 * k + 1) / (2 * k + 1)) := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Odd.neg_pow ⟨k, rfl⟩ t, neg_div]
  rw [hlog, hsum]
  ring

private lemma halfOddLogRemainder_bound_nonneg {t r : ℝ} (ht0 : 0 ≤ t) (htr : t ≤ r)
    (hr1 : r < 1) (m : ℕ) :
    0 ≤ halfOddLogRemainder m t ∧
      halfOddLogRemainder m t ≤ t ^ (2 * m + 1) / ((2 * m + 1 : ℝ) * (1 - r ^ 2)) := by
  have ht1 : t < 1 := lt_of_le_of_lt htr hr1
  have hderiv :
      ∀ y ∈ Set.uIcc (0 : ℝ) t,
        HasDerivAt (halfOddLogRemainder m) ((y ^ 2) ^ m / (1 - y ^ 2)) y := by
    intro y hy
    rw [Set.uIcc_of_le ht0] at hy
    exact Real.hasDerivAt_half_log_one_add_div_one_sub_sub_sum_range m
      (by linarith [hy.1]) (by linarith [hy.2, ht1])
  have hcont : ContinuousOn (fun y : ℝ => (y ^ 2) ^ m / (1 - y ^ 2)) (Set.uIcc (0 : ℝ) t) := by
    refine ContinuousOn.div ((continuous_id.pow 2).pow m).continuousOn
      (continuous_const.sub (continuous_id.pow 2)).continuousOn fun y hy => ?_
    rw [Set.uIcc_of_le ht0] at hy
    have hpos : 0 < 1 - y ^ 2 := by nlinarith [hy.1, hy.2, ht1]
    exact hpos.ne'
  have hi : IntervalIntegrable (fun y : ℝ => (y ^ 2) ^ m / (1 - y ^ 2)) MeasureTheory.volume 0 t :=
    hcont.intervalIntegrable
  have hint :
      ∫ y in (0 : ℝ)..t, (y ^ 2) ^ m / (1 - y ^ 2) = halfOddLogRemainder m t := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hi, halfOddLogRemainder_zero, sub_zero]
  have hnonneg : 0 ≤ halfOddLogRemainder m t := by
    rw [← hint]
    refine intervalIntegral.integral_nonneg ht0 fun y hy => ?_
    have hden : 0 ≤ 1 - y ^ 2 := by nlinarith [hy.1, hy.2, ht1]
    exact div_nonneg (by positivity) hden
  have hr2_pos : 0 < 1 - r ^ 2 := by nlinarith [ht0, htr, hr1]
  have hmono :
      ∫ y in (0 : ℝ)..t, (y ^ 2) ^ m / (1 - y ^ 2) ≤
        ∫ y in (0 : ℝ)..t, y ^ (2 * m) * (1 - r ^ 2)⁻¹ := by
    refine intervalIntegral.integral_mono_on ht0 hi
      (((continuous_id.pow (2 * m)).mul continuous_const).intervalIntegrable 0 t) fun y hy => ?_
    have hy2_le : y ^ 2 ≤ r ^ 2 := by nlinarith [hy.1, hy.2, htr]
    have hden_le : 1 - r ^ 2 ≤ 1 - y ^ 2 := by linarith
    have hpow_eq : (y ^ 2) ^ m = y ^ (2 * m) := by rw [← pow_mul]
    rw [hpow_eq, ← div_eq_mul_inv]
    exact div_le_div_of_nonneg_left (pow_nonneg hy.1 (2 * m)) hr2_pos hden_le
  have hrhs :
      ∫ y in (0 : ℝ)..t, y ^ (2 * m) * (1 - r ^ 2)⁻¹ =
        t ^ (2 * m + 1) / ((2 * m + 1 : ℝ) * (1 - r ^ 2)) := by
    rw [intervalIntegral.integral_mul_const, integral_pow]
    have h0 : (0 : ℝ) ^ (2 * m + 1) = 0 := zero_pow (by omega)
    rw [h0, sub_zero]
    push_cast
    have hden_ne : (2 * (m : ℝ) + 1 : ℝ) ≠ 0 := by positivity
    have hr2_ne : 1 - r ^ 2 ≠ 0 := hr2_pos.ne'
    field_simp [hden_ne, hr2_ne]
  rw [hint, hrhs] at hmono
  exact ⟨hnonneg, hmono⟩

/--
**Sharp Truncated Weierstrass / König Log-Determinant Remainder Bound:**
For any `|x| ≤ r < 1` and `m : ℕ`,
`|log((1 + x)/(1 - x)) - 2 * ∑_{k < m} x^(2k+1)/(2k+1)| ≤ 2 * |x|^(2m+1) / ((2m+1) * (1 - r²))`.
-/
theorem weierstrass_log_remainder_bound {x r : ℝ} (_hr0 : 0 ≤ r) (hr1 : r < 1) (hx : |x| ≤ r)
    (m : ℕ) :
    |weierstrassOddLogRemainder m x| ≤
      2 * |x| ^ (2 * m + 1) / ((2 * m + 1 : ℝ) * (1 - r ^ 2)) := by
  have heq : weierstrassOddLogRemainder m x = 2 * halfOddLogRemainder m x := by
    unfold weierstrassOddLogRemainder halfOddLogRemainder
    ring
  rw [heq, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  have hhalf :
      |halfOddLogRemainder m x| ≤ |x| ^ (2 * m + 1) / ((2 * m + 1 : ℝ) * (1 - r ^ 2)) := by
    by_cases hx0 : 0 ≤ x
    · have hbn := halfOddLogRemainder_bound_nonneg hx0 (by rwa [abs_of_nonneg hx0] at hx) hr1 m
      rw [abs_of_nonneg hbn.1, abs_of_nonneg hx0]
      exact hbn.2
    · have hnx0 : 0 ≤ -x := by linarith
      have hnxr : -x ≤ r := by rwa [abs_of_neg (lt_of_not_ge hx0)] at hx
      have hbn := halfOddLogRemainder_bound_nonneg hnx0 hnxr hr1 m
      have habs : |halfOddLogRemainder m x| = halfOddLogRemainder m (-x) := by
        rw [← abs_neg (halfOddLogRemainder m x), ← halfOddLogRemainder_neg, abs_of_nonneg hbn.1]
      rw [habs, abs_of_neg (lt_of_not_ge hx0)]
      exact hbn.2
  calc
    2 * |halfOddLogRemainder m x|
        ≤ 2 * (|x| ^ (2 * m + 1) / ((2 * m + 1 : ℝ) * (1 - r ^ 2))) :=
      mul_le_mul_of_nonneg_left hhalf (by norm_num)
    _ = 2 * |x| ^ (2 * m + 1) / ((2 * m + 1 : ℝ) * (1 - r ^ 2)) := by ring

/--
**Schatten-`p` (`p = 2m + 1`) Determinant Remainder Summability:**
If `‖T‖ ≤ r < 1` and `T ∈ 𝒮_{2m+1}` (`Summable (fun j => |lam j| ^ (2 * m + 1))`), then
the Weierstrass odd-power log-determinant remainder series is `Summable`.
-/
theorem schatten_p_det_series_summable (lam : ℕ → ℝ) {r : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1)
    (hlam : ∀ j : ℕ, |lam j| ≤ r) (m : ℕ)
    (hSchatten : Summable (fun j : ℕ => |lam j| ^ (2 * m + 1))) :
    Summable (fun j : ℕ => weierstrassOddLogRemainder m (lam j)) := by
  let C : ℝ := 2 / ((2 * m + 1 : ℝ) * (1 - r ^ 2))
  refine Summable.of_norm_bounded (hSchatten.mul_left C) fun j => ?_
  rw [Real.norm_eq_abs]
  have hb := weierstrass_log_remainder_bound hr0 hr1 (hlam j) m
  have hC : C * |lam j| ^ (2 * m + 1) =
      2 * |lam j| ^ (2 * m + 1) / ((2 * m + 1 : ℝ) * (1 - r ^ 2)) := by
    dsimp [C]
    ring
  linarith [hb, hC]

/--
Any contractive sequence (`|lam j| ≤ r < 1`) in an even Schatten class `𝒮_{2m}` (`m ≥ 1`)
automatically belongs to `𝒮_{2m+1}` and `𝒮_{2m+3}`, hence makes `weierstrassOddLogRemainder`
summable at both `m` and `m + 1`.
-/
theorem schatten_even_summable_implies_odd_summable (lam : ℕ → ℝ) {r : ℝ} (_hr0 : 0 ≤ r)
    (hr1 : r < 1) (hlam : ∀ j : ℕ, |lam j| ≤ r) {p q : ℕ} (hpq : p ≤ q)
    (hSchatten : Summable (fun j : ℕ => |lam j| ^ p)) :
    Summable (fun j : ℕ => |lam j| ^ q) := by
  refine Summable.of_nonneg_of_le (fun j => by positivity) (fun j => ?_) hSchatten
  have hle1 : |lam j| ≤ 1 := (hlam j).trans hr1.le
  exact pow_le_pow_of_le_one (abs_nonneg _) hle1 hpq

end WeierstrassBounds

/-! ### Part 2: Exact Even-Counterterm Cancellation (`det_{2m}` vs `det_{2m+1}`) -/

section EvenCountertermCancellation

/--
König logarithmic regularization counterterm of order `p`:
`∑_{n = 1}^{p - 1} (-1)^n * x^n / n`.
-/
noncomputable def konigLogCounterterm (p : ℕ) (x : ℝ) : ℝ :=
  ∑ n ∈ Finset.Ico 1 p, (-1 : ℝ) ^ n * x ^ n / n

/-- König `p`-regularized Weierstrass factor `(1 + x) * exp(∑_{n=1}^{p-1} (-1)^n x^n / n)`. -/
noncomputable def konigWeierstrassFactor (p : ℕ) (x : ℝ) : ℝ :=
  (1 + x) * Real.exp (konigLogCounterterm p x)

/-- Exact cancellation of every individual even exponential counterterm `(-λ)^(2k) - λ^(2k) = 0`. -/
theorem konig_even_counterterm_cancels (k : ℕ) (x : ℝ) :
    ((-1 : ℝ) ^ (2 * k) * x ^ (2 * k) / (2 * k : ℝ)) -
        ((-1 : ℝ) ^ (2 * k) * (-x) ^ (2 * k) / (2 * k : ℝ)) = 0 := by
  rw [Even.neg_pow ⟨k, two_mul k⟩ x]
  ring

private lemma konigLogCounterterm_two_mul_succ (m : ℕ) (x : ℝ) :
    konigLogCounterterm (2 * m + 2) x =
      konigLogCounterterm (2 * m + 1) x + (-1 : ℝ) ^ (2 * m + 1) * x ^ (2 * m + 1) / (2 * m + 1) := by
  unfold konigLogCounterterm
  have hle : 1 ≤ 2 * m + 1 := by omega
  rw [show 2 * m + 2 = (2 * m + 1) + 1 by omega, Finset.sum_Ico_succ_top hle]
  push_cast
  rfl

private lemma konigLogCounterterm_two_mul_succ_odd (m : ℕ) (x : ℝ) :
    konigLogCounterterm (2 * m + 3) x =
      konigLogCounterterm (2 * m + 2) x + (-1 : ℝ) ^ (2 * m + 2) * x ^ (2 * m + 2) / (2 * m + 2) := by
  unfold konigLogCounterterm
  have hle : 1 ≤ 2 * m + 2 := by omega
  rw [show 2 * m + 3 = (2 * m + 2) + 1 by omega, Finset.sum_Ico_succ_top hle]
  push_cast
  rfl

/--
**Exact Cancellation Between `det_{2m}` and `det_{2m+1}` Ratios:**
Every even counterterm `(-λ)^{2m} - λ^{2m}` cancels between `det_p(I + T)` and `det_p(I - T)`,
so `det_{2m}(I+T)/det_{2m}(I-T)` and `det_{2m+1}(I+T)/det_{2m+1}(I-T)` have identical log-factors.
-/
theorem konig_ratio_even_counterterms_cancel (m : ℕ) (x : ℝ) :
    (Real.log (1 + x) + konigLogCounterterm (2 * m + 1) x) -
        (Real.log (1 - x) + konigLogCounterterm (2 * m + 1) (-x)) =
      (Real.log (1 + x) + konigLogCounterterm (2 * m) x) -
        (Real.log (1 - x) + konigLogCounterterm (2 * m) (-x)) := by
  cases m with
  | zero =>
    unfold konigLogCounterterm
    simp
  | succ k =>
    rw [show 2 * (k + 1) + 1 = 2 * k + 3 by omega, show 2 * (k + 1) = 2 * k + 2 by omega]
    rw [konigLogCounterterm_two_mul_succ_odd, konigLogCounterterm_two_mul_succ_odd]
    have heven :
        ((-1 : ℝ) ^ (2 * k + 2) * x ^ (2 * k + 2) / (2 * k + 2)) -
            ((-1 : ℝ) ^ (2 * k + 2) * (-x) ^ (2 * k + 2) / (2 * k + 2)) = 0 := by
      have hpow : (-x) ^ (2 * k + 2) = x ^ (2 * k + 2) :=
        Even.neg_pow ⟨k + 1, by omega⟩ x
      rw [hpow]
      ring
    linarith

private lemma konigLogCounterterm_diff_odd_eq (m : ℕ) (x : ℝ) :
    konigLogCounterterm (2 * m) x - konigLogCounterterm (2 * m) (-x) =
      -2 * ∑ k ∈ Finset.range m, x ^ (2 * k + 1) / (2 * k + 1) := by
  induction m with
  | zero =>
    unfold konigLogCounterterm
    simp
  | succ m ih =>
    have hcancel :
        konigLogCounterterm (2 * m + 1) x - konigLogCounterterm (2 * m + 1) (-x) =
          konigLogCounterterm (2 * m) x - konigLogCounterterm (2 * m) (-x) := by
      have h1 := konig_ratio_even_counterterms_cancel m x
      linarith
    rw [show 2 * (m + 1) = 2 * m + 2 by omega, konigLogCounterterm_two_mul_succ,
      konigLogCounterterm_two_mul_succ, Finset.sum_range_succ]
    have hstep :
        ((-1 : ℝ) ^ (2 * m + 1) * x ^ (2 * m + 1) / (2 * m + 1)) -
            ((-1 : ℝ) ^ (2 * m + 1) * (-x) ^ (2 * m + 1) / (2 * m + 1)) =
          -2 * (x ^ (2 * m + 1) / (2 * m + 1)) := by
      rw [Odd.neg_pow ⟨m, rfl⟩ (1 : ℝ), Odd.neg_pow ⟨m, rfl⟩ x]
      ring
    linarith [hcancel, ih, hstep]

/--
Exact equality between the König `p = 2m` (and `p = 2m + 1`) log-determinant difference and
`weierstrassOddLogRemainder m x` for `|x| < 1`.
-/
theorem konig_log_ratio_eq_weierstrass (m : ℕ) {x : ℝ} (hx : |x| < 1) :
    (Real.log (1 + x) + konigLogCounterterm (2 * m) x) -
        (Real.log (1 - x) + konigLogCounterterm (2 * m) (-x)) =
      weierstrassOddLogRemainder m x := by
  have hx1 : -1 < x ∧ x < 1 := abs_lt.mp hx
  have h1p : (1 + x) ≠ 0 := by linarith
  have h1m : (1 - x) ≠ 0 := by linarith
  unfold weierstrassOddLogRemainder
  rw [Real.log_div h1p h1m]
  linarith [konigLogCounterterm_diff_odd_eq m x]

/--
Finite-rank multiplicative König determinant ratio identity:
`∏_j det_p(1 + λ_j) / ∏_j det_p(1 - λ_j) = exp(∑_j weierstrassOddLogRemainder m (λ_j))`
for both `p = 2m` and `p = 2m + 1`.
-/
theorem konig_det_prod_ratio_eq_exp {N : ℕ} (lam : Fin N → ℝ) (hlam : ∀ j, |lam j| < 1)
    (m : ℕ) :
    (∏ j : Fin N, konigWeierstrassFactor (2 * m) (lam j)) /
        (∏ j : Fin N, konigWeierstrassFactor (2 * m) (-lam j)) =
      Real.exp (∑ j : Fin N, weierstrassOddLogRemainder m (lam j)) ∧
      (∏ j : Fin N, konigWeierstrassFactor (2 * m + 1) (lam j)) /
          (∏ j : Fin N, konigWeierstrassFactor (2 * m + 1) (-lam j)) =
        (∏ j : Fin N, konigWeierstrassFactor (2 * m) (lam j)) /
          (∏ j : Fin N, konigWeierstrassFactor (2 * m) (-lam j)) := by
  have hpt :
      ∀ j : Fin N,
        konigWeierstrassFactor (2 * m) (lam j) / konigWeierstrassFactor (2 * m) (-lam j) =
          Real.exp (weierstrassOddLogRemainder m (lam j)) := by
    intro j
    have hj := abs_lt.mp (hlam j)
    have h1p : 0 < 1 + lam j := by linarith
    have h1m : 0 < 1 - lam j := by linarith
    unfold konigWeierstrassFactor
    rw [show 1 + -lam j = 1 - lam j by ring]
    rw [← Real.exp_log h1p, ← Real.exp_log h1m, ← Real.exp_add, ← Real.exp_add, ← Real.exp_sub]
    rw [konig_log_ratio_eq_weierstrass m (hlam j)]
  have hpt_odd :
      ∀ j : Fin N,
        konigWeierstrassFactor (2 * m + 1) (lam j) / konigWeierstrassFactor (2 * m + 1) (-lam j) =
          konigWeierstrassFactor (2 * m) (lam j) / konigWeierstrassFactor (2 * m) (-lam j) := by
    intro j
    have hj := abs_lt.mp (hlam j)
    have h1p : 0 < 1 + lam j := by linarith
    have h1m : 0 < 1 - lam j := by linarith
    unfold konigWeierstrassFactor
    rw [show 1 + -lam j = 1 - lam j by ring]
    rw [← Real.exp_log h1p, ← Real.exp_log h1m, ← Real.exp_add, ← Real.exp_add, ← Real.exp_sub,
      ← Real.exp_add, ← Real.exp_add, ← Real.exp_sub]
    rw [konig_ratio_even_counterterms_cancel m (lam j)]
  have h1 :
      (∏ j : Fin N, konigWeierstrassFactor (2 * m) (lam j)) /
          (∏ j : Fin N, konigWeierstrassFactor (2 * m) (-lam j)) =
        Real.exp (∑ j : Fin N, weierstrassOddLogRemainder m (lam j)) := by
    rw [← Finset.prod_div_distrib, Real.exp_sum]
    exact Finset.prod_congr rfl fun j _ => hpt j
  have h2 :
      (∏ j : Fin N, konigWeierstrassFactor (2 * m + 1) (lam j)) /
          (∏ j : Fin N, konigWeierstrassFactor (2 * m + 1) (-lam j)) =
        (∏ j : Fin N, konigWeierstrassFactor (2 * m) (lam j)) /
          (∏ j : Fin N, konigWeierstrassFactor (2 * m) (-lam j)) := by
    rw [← Finset.prod_div_distrib, ← Finset.prod_div_distrib]
    exact Finset.prod_congr rfl fun j _ => hpt_odd j
  exact ⟨h1, h2⟩

end EvenCountertermCancellation

/-! ### Part 3: Odd-Circulant Invertibility (`det = 2`) vs Even-Circulant Kernel -/

section CyclicSumJacobians

open scoped Fin.NatCast

/--
Cyclic-sum matrix `C_n` on `Fin n` implementing `(C_n t)_i = t_i + t_{(i+1) mod n}`
for the `(2k+1)`-cycle trace change of variables `u_i = t_i + t_{i+1}`.
-/
def cyclicSumMatrix (n : ℕ) [NeZero n] : Matrix (Fin n) (Fin n) ℝ :=
  fun i j => (if j = i then (1 : ℝ) else 0) + (if j = i + 1 then (1 : ℝ) else 0)

@[simp]
lemma cyclicSumMatrix_mulVec (n : ℕ) [NeZero n] (t : Fin n → ℝ) (i : Fin n) :
    Matrix.mulVec (cyclicSumMatrix n) t i = t i + t (i + 1) := by
  unfold cyclicSumMatrix
  simp only [Matrix.mulVec, dotProduct, add_mul, Finset.sum_add_distrib, ite_mul, one_mul,
    zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]

/--
Explicit alternating inverse map for the odd `(2r+1) × (2r+1)` cyclic-sum system:
`t_i = (1 / 2) * ∑_{s = 0}^{2r} (-1)^s * u_{(i + s) mod (2r+1)}`.
-/
noncomputable def oddCyclicSumInv (r : ℕ) (u : Fin (2 * r + 1) → ℝ) : Fin (2 * r + 1) → ℝ :=
  fun i => (1 / 2 : ℝ) * ∑ s ∈ Finset.range (2 * r + 1), (-1 : ℝ) ^ s * u (i + (s : Fin (2 * r + 1)))

/-- Left inverse identity: `oddCyclicSumInv r (Matrix.mulVec (cyclicSumMatrix (2r+1)) t) = t`. -/
theorem odd_cyclic_sum_left_inv (r : ℕ) (t : Fin (2 * r + 1) → ℝ) :
    oddCyclicSumInv r (Matrix.mulVec (cyclicSumMatrix (2 * r + 1)) t) = t := by
  ext i
  unfold oddCyclicSumInv
  simp only [cyclicSumMatrix_mulVec, mul_add]
  rw [Finset.sum_add_distrib]
  have h1 :
      (∑ s ∈ Finset.range (2 * r + 1), (-1 : ℝ) ^ s * t (i + (s : Fin (2 * r + 1)))) =
        t i + ∑ s ∈ Finset.range (2 * r), (-1 : ℝ) ^ (s + 1) * t (i + ((s + 1 : ℕ) : Fin (2 * r + 1))) := by
    rw [Finset.sum_range_succ']
    simp [add_comm]
  have h2 :
      (∑ s ∈ Finset.range (2 * r + 1), (-1 : ℝ) ^ s * t (i + (s : Fin (2 * r + 1)) + 1)) =
        -(∑ s ∈ Finset.range (2 * r),
            (-1 : ℝ) ^ (s + 1) * t (i + ((s + 1 : ℕ) : Fin (2 * r + 1)))) + t i := by
    rw [Finset.sum_range_succ]
    have hsum_eq :
        (∑ s ∈ Finset.range (2 * r), (-1 : ℝ) ^ s * t (i + (s : Fin (2 * r + 1)) + 1)) =
          -(∑ s ∈ Finset.range (2 * r),
              (-1 : ℝ) ^ (s + 1) * t (i + ((s + 1 : ℕ) : Fin (2 * r + 1)))) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun s _ => ?_
      have harg : i + (s : Fin (2 * r + 1)) + 1 = i + ((s + 1 : ℕ) : Fin (2 * r + 1)) := by
        rw [Nat.cast_add, Nat.cast_one]
        abel
      rw [harg, pow_succ]
      ring
    have hlast :
        (-1 : ℝ) ^ (2 * r) * t (i + ((2 * r : ℕ) : Fin (2 * r + 1)) + 1) = t i := by
      have hwrap : i + ((2 * r : ℕ) : Fin (2 * r + 1)) + 1 = i := by
        calc
          i + ((2 * r : ℕ) : Fin (2 * r + 1)) + 1
              = i + ((2 * r + 1 : ℕ) : Fin (2 * r + 1)) := by
            rw [Nat.cast_add, Nat.cast_one]
            abel
          _ = i + 0 := by rw [Fin.natCast_self]
          _ = i := add_zero i
      rw [hwrap, Even.neg_pow ⟨r, by omega⟩ (1 : ℝ), one_pow, one_mul]
    rw [hsum_eq, hlast]
  linarith [h1, h2]

/-- Right inverse identity: `Matrix.mulVec (cyclicSumMatrix (2r+1)) (oddCyclicSumInv r u) = u`. -/
theorem odd_cyclic_sum_right_inv (r : ℕ) (u : Fin (2 * r + 1) → ℝ) :
    Matrix.mulVec (cyclicSumMatrix (2 * r + 1)) (oddCyclicSumInv r u) = u := by
  ext i
  rw [cyclicSumMatrix_mulVec]
  unfold oddCyclicSumInv
  have hshift :
      (∑ s ∈ Finset.range (2 * r + 1), (-1 : ℝ) ^ s * u (i + 1 + (s : Fin (2 * r + 1)))) =
        -(∑ s ∈ Finset.range (2 * r),
            (-1 : ℝ) ^ (s + 1) * u (i + ((s + 1 : ℕ) : Fin (2 * r + 1)))) + u i := by
    rw [Finset.sum_range_succ]
    have hsum_eq :
        (∑ s ∈ Finset.range (2 * r), (-1 : ℝ) ^ s * u (i + 1 + (s : Fin (2 * r + 1)))) =
          -(∑ s ∈ Finset.range (2 * r),
              (-1 : ℝ) ^ (s + 1) * u (i + ((s + 1 : ℕ) : Fin (2 * r + 1)))) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun s _ => ?_
      have harg : i + 1 + (s : Fin (2 * r + 1)) = i + ((s + 1 : ℕ) : Fin (2 * r + 1)) := by
        rw [Nat.cast_add, Nat.cast_one]
        abel
      rw [harg, pow_succ]
      ring
    have hlast :
        (-1 : ℝ) ^ (2 * r) * u (i + 1 + ((2 * r : ℕ) : Fin (2 * r + 1))) = u i := by
      have hwrap : i + 1 + ((2 * r : ℕ) : Fin (2 * r + 1)) = i := by
        calc
          i + 1 + ((2 * r : ℕ) : Fin (2 * r + 1))
              = i + ((2 * r + 1 : ℕ) : Fin (2 * r + 1)) := by
            rw [Nat.cast_add, Nat.cast_one]
            abel
          _ = i + 0 := by rw [Fin.natCast_self]
          _ = i := add_zero i
      rw [hwrap, Even.neg_pow ⟨r, by omega⟩ (1 : ℝ), one_pow, one_mul]
    rw [hsum_eq, hlast]
  have hbase :
      (∑ s ∈ Finset.range (2 * r + 1), (-1 : ℝ) ^ s * u (i + (s : Fin (2 * r + 1)))) =
        u i + ∑ s ∈ Finset.range (2 * r), (-1 : ℝ) ^ (s + 1) * u (i + ((s + 1 : ℕ) : Fin (2 * r + 1))) := by
    rw [Finset.sum_range_succ']
    simp [add_comm]
  linarith [hbase, hshift]

private lemma fin_one_ne_zero_succ2 (m : ℕ) : (1 : Fin (m + 2)) ≠ 0 := by
  intro h
  have hval := congrArg Fin.val h
  have h1 : ((1 : Fin (m + 2)) : ℕ) = 1 := by
    rw [Fin.val_one', Nat.mod_eq_of_lt (by omega)]
  rw [h1, Fin.val_zero] at hval
  omega

private lemma fin_add_one_ne_self_succ2 (m : ℕ) (i : Fin (m + 2)) : i + 1 ≠ i := by
  intro h
  have h1 : i + 1 = i + 0 := by rw [add_zero]; exact h
  exact fin_one_ne_zero_succ2 m (add_left_cancel h1)

private lemma cyclicSumMatrix_det_succ2 (m : ℕ) :
    (cyclicSumMatrix (m + 2)).det = 1 + (-1 : ℝ) ^ (m + 1) := by
  rw [← Matrix.det_transpose, Matrix.det_apply']
  let term : Equiv.Perm (Fin (m + 2)) → ℝ :=
    fun σ => ((Equiv.Perm.sign σ : ℤ) : ℝ) * ∏ i : Fin (m + 2), cyclicSumMatrix (m + 2) i (σ i)
  have hsupport :
      ∀ σ : Equiv.Perm (Fin (m + 2)),
        (∏ i : Fin (m + 2), cyclicSumMatrix (m + 2) i (σ i)) ≠ 0 →
          σ = 1 ∨ σ = finRotate (m + 2) := by
    intro σ hprod
    have hentry : ∀ i : Fin (m + 2), σ i = i ∨ σ i = i + 1 := by
      intro i
      have hi_ne : cyclicSumMatrix (m + 2) i (σ i) ≠ 0 :=
        Finset.prod_ne_zero_iff.mp hprod i (Finset.mem_univ i)
      by_contra hnone
      rw [not_or] at hnone
      have hzero : cyclicSumMatrix (m + 2) i (σ i) = 0 := by
        unfold cyclicSumMatrix
        simp [hnone.1, hnone.2]
      exact hi_ne hzero
    by_cases hfix : ∃ i₀ : Fin (m + 2), σ i₀ = i₀
    · left
      obtain ⟨i₀, hi₀⟩ := hfix
      have hback : ∀ k : ℕ, σ (i₀ - (k : Fin (m + 2))) = i₀ - (k : Fin (m + 2)) := by
        intro k
        induction k with
        | zero => simpa using hi₀
        | succ k ih =>
          let j : Fin (m + 2) := i₀ - ((k + 1 : ℕ) : Fin (m + 2))
          have hj_add : j + 1 = i₀ - (k : Fin (m + 2)) := by
            dsimp [j]
            rw [Nat.cast_add, Nat.cast_one]
            abel
          rcases hentry j with hjj | hjs
          · exact hjj
          · exfalso
            have hcol : σ j = σ (i₀ - (k : Fin (m + 2))) := by rw [hjs, hj_add, ih]
            have hinj : j = i₀ - (k : Fin (m + 2)) := σ.injective hcol
            rw [← hj_add] at hinj
            exact fin_add_one_ne_self_succ2 m j hinj.symm
      refine Equiv.ext fun x => ?_
      have hx := hback (i₀ - x).val
      rw [Fin.cast_val_eq_self, sub_sub_cancel] at hx
      rw [Equiv.Perm.one_apply]
      exact hx
    · right
      refine Equiv.ext fun x => ?_
      push Not at hfix
      have hneq : σ x ≠ x := hfix x
      have hstep : σ x = x + 1 := (hentry x).resolve_left hneq
      rw [finRotate_apply]
      exact hstep
  have hsplit :
      ∀ σ : Equiv.Perm (Fin (m + 2)),
        term σ =
          (if σ = 1 then term 1 else 0) +
            (if σ = finRotate (m + 2) then term (finRotate (m + 2)) else 0) := by
    intro σ
    have h1_ne_rot : (1 : Equiv.Perm (Fin (m + 2))) ≠ finRotate (m + 2) := by
      intro h
      have h0 := congrArg (fun p : Equiv.Perm (Fin (m + 2)) => p 0) h
      simp only [Equiv.Perm.one_apply, finRotate_apply, zero_add] at h0
      exact fin_one_ne_zero_succ2 m h0.symm
    by_cases h1 : σ = 1
    · subst h1
      simp [h1_ne_rot]
    · by_cases h2 : σ = finRotate (m + 2)
      · subst h2
        simp [h1_ne_rot.symm]
      · have hprod0 : (∏ i : Fin (m + 2), cyclicSumMatrix (m + 2) i (σ i)) = 0 := by
          by_contra hne
          rcases hsupport σ hne with rfl | rfl <;> contradiction
        simp [term, h1, h2, hprod0]
  change ∑ σ : Equiv.Perm (Fin (m + 2)), term σ = 1 + (-1 : ℝ) ^ (m + 1)
  have hsum_eq :
      ∑ σ : Equiv.Perm (Fin (m + 2)), term σ = term 1 + term (finRotate (m + 2)) := by
    calc
      ∑ σ : Equiv.Perm (Fin (m + 2)), term σ
          = ∑ σ : Equiv.Perm (Fin (m + 2)),
              ((if σ = 1 then term 1 else 0) +
                (if σ = finRotate (m + 2) then term (finRotate (m + 2)) else 0)) :=
        Finset.sum_congr rfl fun σ _ => hsplit σ
      _ = (∑ σ : Equiv.Perm (Fin (m + 2)), if σ = 1 then term 1 else 0) +
            (∑ σ : Equiv.Perm (Fin (m + 2)),
              if σ = finRotate (m + 2) then term (finRotate (m + 2)) else 0) :=
        Finset.sum_add_distrib
      _ = term 1 + term (finRotate (m + 2)) := by simp
  have hterm1 : term 1 = 1 := by
    have hprod1 : (∏ i : Fin (m + 2), cyclicSumMatrix (m + 2) i ((1 : Equiv.Perm (Fin (m + 2))) i)) = 1 := by
      refine Finset.prod_eq_one fun i _ => ?_
      unfold cyclicSumMatrix
      rw [Equiv.Perm.one_apply]
      have hne : i ≠ i + 1 := Ne.symm (fin_add_one_ne_self_succ2 m i)
      simp [hne]
    dsimp [term]
    have hprod1' : (∏ i : Fin (m + 2), cyclicSumMatrix (m + 2) i i) = 1 := by
      simpa only [Equiv.Perm.one_apply] using hprod1
    rw [hprod1', Equiv.Perm.sign_one, Units.val_one, Int.cast_one, mul_one]
  have hterm_rot : term (finRotate (m + 2)) = (-1 : ℝ) ^ (m + 1) := by
    have hprod2 :
        (∏ i : Fin (m + 2), cyclicSumMatrix (m + 2) i (finRotate (m + 2) i)) = 1 := by
      refine Finset.prod_eq_one fun i _ => ?_
      unfold cyclicSumMatrix
      rw [finRotate_apply]
      simp [fin_add_one_ne_self_succ2 m i]
    have hsign :
        ((Equiv.Perm.sign (finRotate (m + 2)) : ℤ) : ℝ) = (-1 : ℝ) ^ (m + 1) := by
      have hsub : m + 2 - 1 = m + 1 := by omega
      rw [_root_.sign_finRotate, hsub, Units.val_pow_eq_pow_val, Units.coe_neg_one,
        Int.cast_pow, Int.cast_neg, Int.cast_one]
    dsimp [term]
    rw [hprod2, hsign, mul_one]
  rw [hsum_eq, hterm1, hterm_rot]

private lemma cyclicSumMatrix_det_of_eq {n m : ℕ} [hn : NeZero n] [hm : NeZero m] (hnm : n = m) :
    (cyclicSumMatrix n).det = (cyclicSumMatrix m).det := by
  subst hnm
  exact congrArg (fun inst : NeZero n => (@cyclicSumMatrix n inst).det) (Subsingleton.elim hn hm)

/-- Exact Jacobian determinant `det = 2` for every `(2r+1) × (2r+1)` odd cyclic-sum system. -/
theorem odd_cyclic_sum_det_eq_two (r : ℕ) : (cyclicSumMatrix (2 * r + 1)).det = 2 := by
  cases r with
  | zero =>
    have h1 : (cyclicSumMatrix (2 * 0 + 1)).det = (cyclicSumMatrix 1).det :=
      cyclicSumMatrix_det_of_eq (by omega)
    rw [h1, Matrix.det_unique, Fin.default_eq_zero]
    unfold cyclicSumMatrix
    have h01 : (0 : Fin 1) + 1 = 0 := Subsingleton.elim _ _
    rw [h01]
    simp
    norm_num
  | succ k =>
    have hstep :
        (cyclicSumMatrix (2 * (k + 1) + 1)).det = (cyclicSumMatrix ((2 * k + 1) + 2)).det :=
      cyclicSumMatrix_det_of_eq (by omega)
    rw [hstep, cyclicSumMatrix_det_succ2]
    have heven : (-1 : ℝ) ^ ((2 * k + 1) + 1) = 1 := by
      rw [Even.neg_pow ⟨k + 1, by omega⟩ (1 : ℝ), one_pow]
    rw [heven]
    norm_num

/--
Explicit `2r + 1 = 3` Jacobian verification (`det = 2 ≠ 0`) for the 3-cycle integral
`T_3(ω, a) = (1/2) ∫∫∫ κ_ω(u_1) κ_ω(u_2) κ_ω(u_3) du_1 du_2 du_3`.
-/
theorem three_cyclic_sum_det_eq_two_ne_zero :
    (cyclicSumMatrix 3).det = 2 ∧ (cyclicSumMatrix 3).det ≠ 0 := by
  have hdet : (cyclicSumMatrix 3).det = 2 := by
    rw [cyclicSumMatrix_det_of_eq (by omega : 3 = 2 * 1 + 1)]
    exact odd_cyclic_sum_det_eq_two 1
  exact ⟨hdet, by rw [hdet]; norm_num⟩

/--
Complete `(2r+1) × (2r+1)` odd-circulant cyclic-sum invertibility package:
`det = 2 ≠ 0` together with both left and right explicit inverses.
-/
theorem odd_cyclic_sum_invertible_det_two (r : ℕ) :
    (cyclicSumMatrix (2 * r + 1)).det = 2 ∧
      (cyclicSumMatrix (2 * r + 1)).det ≠ 0 ∧
      (∀ t : Fin (2 * r + 1) → ℝ,
        oddCyclicSumInv r (Matrix.mulVec (cyclicSumMatrix (2 * r + 1)) t) = t) ∧
      (∀ u : Fin (2 * r + 1) → ℝ,
        Matrix.mulVec (cyclicSumMatrix (2 * r + 1)) (oddCyclicSumInv r u) = u) :=
  ⟨odd_cyclic_sum_det_eq_two r,
    by rw [odd_cyclic_sum_det_eq_two r]; norm_num,
    odd_cyclic_sum_left_inv r,
    odd_cyclic_sum_right_inv r⟩

/--
**Even-Cycle Singularity (`2r ≥ 2`):**
For every even cycle length `2r ≥ 2`, the alternating vector `v_i = (-1)^i` is nonzero and lies
in `ker(C_{2r})`, and `det(C_{2r}) = 0`, explaining why no even-order Jacobian change of variables
exists and why only odd continuous traces `T_{2k+1}` enter König regularization.
-/
theorem even_cyclic_sum_ker_nontrivial (r : ℕ) (hr : 1 ≤ r) :
    have : NeZero (2 * r) := ⟨by omega⟩
    let v : Fin (2 * r) → ℝ := fun i => (-1 : ℝ) ^ (i : ℕ)
    v ≠ 0 ∧ Matrix.mulVec (cyclicSumMatrix (2 * r)) v = 0 ∧ (cyclicSumMatrix (2 * r)).det = 0 := by
  intro _hnz v
  have : NeZero (2 * r) := ⟨by omega⟩
  have hv_ne : v ≠ 0 := by
    intro h0
    have hval := congrArg (fun f : Fin (2 * r) → ℝ => f 0) h0
    simp [v] at hval
  have hv_ker : Matrix.mulVec (cyclicSumMatrix (2 * r)) v = 0 := by
    ext i
    rw [cyclicSumMatrix_mulVec, Pi.zero_apply]
    dsimp [v]
    have h1val : ((1 : Fin (2 * r)) : ℕ) = 1 := by
      rw [Fin.val_one', Nat.mod_eq_of_lt (by omega)]
    have hadd_val : ((i + 1 : Fin (2 * r)) : ℕ) = ((i : ℕ) + 1) % (2 * r) := by
      rw [Fin.val_add, h1val]
    rcases lt_or_eq_of_le (Nat.succ_le_of_lt i.isLt) with hlt | heq
    · have hmod : ((i + 1 : Fin (2 * r)) : ℕ) = (i : ℕ) + 1 := by
        rw [hadd_val, Nat.mod_eq_of_lt hlt]
      rw [hmod, pow_succ]
      ring
    · have hmod : ((i + 1 : Fin (2 * r)) : ℕ) = 0 := by
        rw [hadd_val, ← Nat.succ_eq_add_one, heq, Nat.mod_self]
      have hodd : ∃ k : ℕ, (i : ℕ) = 2 * k + 1 := ⟨r - 1, by omega⟩
      rw [hmod, pow_zero, Odd.neg_pow hodd (1 : ℝ), one_pow]
      ring
  have hdet0 : (cyclicSumMatrix (2 * r)).det = 0 := by
    obtain ⟨k, hk⟩ : ∃ k : ℕ, 2 * r = 2 * k + 2 := ⟨r - 1, by omega⟩
    have hstep : (cyclicSumMatrix (2 * r)).det = (cyclicSumMatrix (2 * k + 2)).det :=
      cyclicSumMatrix_det_of_eq hk
    rw [hstep, cyclicSumMatrix_det_succ2]
    have hodd : (-1 : ℝ) ^ (2 * k + 1) = -1 := by
      rw [Odd.neg_pow ⟨k, rfl⟩ (1 : ℝ), one_pow]
    rw [hodd]
    norm_num
  exact ⟨hv_ne, hv_ker, hdet0⟩

end CyclicSumJacobians

/-! ### Part 4: Order-`p` Invariance of König's Completed Scale Factor -/

section OrderInvariance

/-- Infinite-series König log-ratio remainder `∑' j, weierstrassOddLogRemainder m (lam j)`. -/
noncomputable def konigLogDetRatio (lam : ℕ → ℝ) (m : ℕ) : ℝ :=
  ∑' j : ℕ, weierstrassOddLogRemainder m (lam j)

/--
Logarithm of König's `p`-regularized completed scale factor (`p = 2m` or `2m + 1`):
`log m_ω^{(p)}(a) = log(det_p(I+H)/det_p(I-H)) + 2 * ∑_{k < m} T_{2k+1} / (2k+1)`.
-/
noncomputable def konigCompletedLogScale (lam T : ℕ → ℝ) (m : ℕ) : ℝ :=
  konigLogDetRatio lam m + 2 * ∑ k ∈ Finset.range m, T k / (2 * k + 1)

/--
König's `p`-regularized completed scale factor:
`m_ω^{(p)}(a) = (det_p(I+H)/det_p(I-H)) * exp(2 * ∑_{k < m} T_{2k+1} / (2k+1))`.
-/
noncomputable def konigCompletedScale (lam T : ℕ → ℝ) (m : ℕ) : ℝ :=
  Real.exp (konigCompletedLogScale lam T m)

theorem konig_completed_scale_eq_prod (lam T : ℕ → ℝ) (m : ℕ) :
    konigCompletedScale lam T m =
      Real.exp (konigLogDetRatio lam m) *
        Real.exp (2 * ∑ k ∈ Finset.range m, T k / (2 * k + 1)) := by
  unfold konigCompletedScale konigCompletedLogScale
  exact Real.exp_add _ _

theorem konig_log_det_ratio_step (lam : ℕ → ℝ) {r : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1)
    (hlam : ∀ j : ℕ, |lam j| ≤ r) (m : ℕ)
    (hSchatten : Summable (fun j : ℕ => |lam j| ^ (2 * m + 1))) :
    konigLogDetRatio lam (m + 1) =
      konigLogDetRatio lam m - 2 * ((∑' j : ℕ, lam j ^ (2 * m + 1)) / (2 * m + 1)) := by
  have hDetSum : Summable (fun j : ℕ => weierstrassOddLogRemainder m (lam j)) :=
    schatten_p_det_series_summable lam hr0 hr1 hlam m hSchatten
  have hPow : Summable (fun j : ℕ => lam j ^ (2 * m + 1)) :=
    Summable.of_norm_bounded hSchatten fun j => by rw [Real.norm_eq_abs, abs_pow]
  have hTermSum :
      Summable (fun j : ℕ => 2 * (lam j ^ (2 * m + 1) / (2 * m + 1))) :=
    (hPow.div_const (2 * m + 1 : ℝ)).mul_left 2
  have hpt :
      ∀ j : ℕ,
        weierstrassOddLogRemainder (m + 1) (lam j) =
          weierstrassOddLogRemainder m (lam j) - 2 * (lam j ^ (2 * m + 1) / (2 * m + 1)) := by
    intro j
    unfold weierstrassOddLogRemainder
    rw [Finset.sum_range_succ]
    ring
  unfold konigLogDetRatio
  calc
    ∑' j : ℕ, weierstrassOddLogRemainder (m + 1) (lam j)
        = ∑' j : ℕ, (weierstrassOddLogRemainder m (lam j) - 2 * (lam j ^ (2 * m + 1) / (2 * m + 1))) :=
      tsum_congr hpt
    _ = (∑' j : ℕ, weierstrassOddLogRemainder m (lam j)) -
          ∑' j : ℕ, 2 * (lam j ^ (2 * m + 1) / (2 * m + 1)) :=
      hDetSum.tsum_sub hTermSum
    _ = (∑' j : ℕ, weierstrassOddLogRemainder m (lam j)) -
          2 * ((∑' j : ℕ, lam j ^ (2 * m + 1)) / (2 * m + 1)) := by
      rw [tsum_mul_left, tsum_div_const]

/--
**Order-`p` Invariance of König's Completed Scale Factor:**
Whenever `T_m = ∑' j, λ_j^{2m+1}` holds in `𝒮_{2m+1}`, raising the regularization order from
`p = 2m` (or `2m+1`) to `p + 2 = 2(m+1)` (or `2m+3`) leaves König's completed scale factor
`m_ω^{(p)}(a)` strictly invariant.
-/
theorem konig_completed_scale_p_invariant (lam T : ℕ → ℝ) {r : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1)
    (hlam : ∀ j : ℕ, |lam j| ≤ r) (m : ℕ)
    (hSchatten : Summable (fun j : ℕ => |lam j| ^ (2 * m + 1)))
    (hTrace : T m = ∑' j : ℕ, lam j ^ (2 * m + 1)) :
    konigCompletedLogScale lam T (m + 1) = konigCompletedLogScale lam T m ∧
      konigCompletedScale lam T (m + 1) = konigCompletedScale lam T m := by
  have hlog :
      konigCompletedLogScale lam T (m + 1) = konigCompletedLogScale lam T m := by
    unfold konigCompletedLogScale
    rw [konig_log_det_ratio_step lam hr0 hr1 hlam m hSchatten, Finset.sum_range_succ, hTrace]
    ring
  exact ⟨hlog, congrArg Real.exp hlog⟩

/--
**Finite-Truncation Discrete-Trace Collapse:**
For any finite `N`-dimensional truncation (`λ : Fin N → ℝ`), substituting the discrete Galerkin
traces `T_disc(k) = ∑ j, λ_j^{2k+1}` into König's completed log-scale factor collapses
identically back to `det_1` for every `m`, proving why replacing `T_{2k+1}` by continuous
integral traces `T_{2k+1}(ω, a)` is essential to remove the `O(M^{-2ω})` truncation error.
-/
theorem konig_completed_scale_finite_eq_det_one {N : ℕ} (lam : Fin N → ℝ) (m : ℕ) :
    let T_disc : ℕ → ℝ := fun k => ∑ j : Fin N, lam j ^ (2 * k + 1)
    (∑ j : Fin N, weierstrassOddLogRemainder m (lam j)) +
        2 * ∑ k ∈ Finset.range m, T_disc k / (2 * k + 1) =
      ∑ j : Fin N, Real.log ((1 + lam j) / (1 - lam j)) := by
  intro T_disc
  unfold weierstrassOddLogRemainder
  rw [Finset.sum_sub_distrib]
  have hswap :
      (∑ j : Fin N, 2 * ∑ k ∈ Finset.range m, lam j ^ (2 * k + 1) / (2 * k + 1)) =
        2 * ∑ k ∈ Finset.range m, T_disc k / (2 * k + 1) := by
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun k _ => ?_
    dsimp [T_disc]
    rw [Finset.sum_div, Finset.mul_sum]
  linarith

end OrderInvariance

/-! ### Part 5: `ω → 0⁺` Parity-Reflection Odd-Trace Vanishing & Anomaly Cancellation -/

section ParityAnomalyCancellation

/-- Diagonal parity reflection matrix `R_L = diag((-1)^j)` on a balanced `2d`-dimensional space. -/
def parityReflectionDiag (d : ℕ) : Matrix (Fin (2 * d)) (Fin (2 * d)) ℝ :=
  Matrix.diagonal fun j : Fin (2 * d) => (-1 : ℝ) ^ (j : ℕ)

theorem parityReflectionDiag_sq (d : ℕ) :
    parityReflectionDiag d * parityReflectionDiag d = 1 := by
  unfold parityReflectionDiag
  rw [Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
  congr 1
  ext j
  rw [← sq, ← pow_mul, mul_comm, pow_mul, neg_one_sq, one_pow]

theorem parity_reflection_odd_pow (d k : ℕ) :
    parityReflectionDiag d ^ (2 * k + 1) = parityReflectionDiag d := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [show 2 * (k + 1) + 1 = (2 * k + 1) + 2 by omega, pow_add, ih, sq, ← mul_assoc,
      parityReflectionDiag_sq, one_mul]

private lemma sum_fin_two_mul_neg_one_pow (d : ℕ) :
    (∑ j : Fin (2 * d), (-1 : ℝ) ^ (j : ℕ)) = 0 := by
  induction d with
  | zero => simp
  | succ d ih =>
    rw [show 2 * (d + 1) = (2 * d + 1) + 1 by omega, Fin.sum_univ_castSucc,
      Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last]
    have hpair : (-1 : ℝ) ^ (2 * d) + (-1 : ℝ) ^ (2 * d + 1) = 0 := by
      rw [pow_succ]
      ring
    linarith [ih, hpair]

/--
**Parity-Reflection Odd-Trace Vanishing:**
On any balanced `2d`-dimensional parity subspace (`e_{2k}` even, `e_{2k+1}` odd), every odd power
of the parity reflection `R_L^{2k+1}` has identically zero trace: `Tr(R_L^{2k+1}) = 0`.
-/
theorem parity_reflection_odd_trace_vanishes (d k : ℕ) :
    Matrix.trace (parityReflectionDiag d ^ (2 * k + 1)) = 0 := by
  rw [parity_reflection_odd_pow, parityReflectionDiag]
  unfold Matrix.trace
  simpa using sum_fin_two_mul_neg_one_pow d

/--
Abstract balanced-parity operator odd-trace vanishing: any involution `R_L = P_+ - P_-`
(`R_L^2 = 1`) with `Tr(P_+) = Tr(P_-)` satisfies `Tr(R_L^{2k+1}) = 0` for all `k`.
-/
theorem balanced_parity_operator_odd_trace_vanishes {n : ℕ}
    (R_L P_plus P_minus : Matrix (Fin n) (Fin n) ℝ)
    (hInv : R_L * R_L = 1) (hSplit : R_L = P_plus - P_minus)
    (hBal : Matrix.trace P_plus = Matrix.trace P_minus) (k : ℕ) :
    Matrix.trace (R_L ^ (2 * k + 1)) = 0 := by
  have hpow : R_L ^ (2 * k + 1) = R_L := by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [show 2 * (k + 1) + 1 = (2 * k + 1) + 2 by omega, pow_add, ih, sq, ← mul_assoc,
        hInv, one_mul]
  rw [hpow, hSplit, Matrix.trace_sub, hBal, sub_self]

/--
**`ω → 0⁺` König Log-`p` Anomaly Cancellation Across Parity Partners:**
Under `H_{ω,a} = R_L + 2ω K_1 + O(ω²)` (`K_{++} < 0 < K_{--}`), a parity-partner eigenvalue pair
`(λ_+(ω), λ_-(ω))` satisfies:
`λ_+(ω) = 1 - 2ω α + r_+(ω)` (`α > 0`), `λ_-(ω) = -1 + 2ω β + r_-(ω)` (`β > 0`),
with `|r_±(ω)| ≤ C ω²` on `(0, ω₀]`. Then as `ω → 0⁺`:
1. The individual `± log ω` divergences cancel pairwise:
   `log((1 + λ_+)/(1 - λ_+)) + log((1 + λ_-)/(1 - λ_-)) → log(β / α)`;
2. Every odd König counterterm vanishes pairwise:
   `λ_+(ω)^{2k+1} + λ_-(ω)^{2k+1} → 1^{2k+1} + (-1)^{2k+1} = 0`;
3. For every regularization order `m : ℕ` (`p = 2m` or `2m + 1`), the paired Weierstrass
   log-remainder converges to the finite trace-free parity-Schur limit `log(β / α)`.
-/
theorem parity_reflection_log_p_anomaly_cancels
    (r_plus r_minus : ℝ → ℝ) {α β C ω₀ : ℝ}
    (hα : 0 < α) (hβ : 0 < β) (_hC : 0 ≤ C) (hω₀ : 0 < ω₀)
    (hrp : ∀ ω ∈ Set.Ioc (0 : ℝ) ω₀, |r_plus ω| ≤ C * ω ^ 2)
    (hrm : ∀ ω ∈ Set.Ioc (0 : ℝ) ω₀, |r_minus ω| ≤ C * ω ^ 2)
    (m : ℕ) :
    let lam_plus : ℝ → ℝ := fun ω => 1 - 2 * ω * α + r_plus ω
    let lam_minus : ℝ → ℝ := fun ω => -1 + 2 * ω * β + r_minus ω
    Tendsto (fun ω =>
        Real.log ((1 + lam_plus ω) / (1 - lam_plus ω)) +
          Real.log ((1 + lam_minus ω) / (1 - lam_minus ω)))
      (𝓝[>] 0) (𝓝 (Real.log (β / α))) ∧
    (∀ k : ℕ,
      Tendsto (fun ω => lam_plus ω ^ (2 * k + 1) + lam_minus ω ^ (2 * k + 1))
        (𝓝[>] 0) (𝓝 0)) ∧
    Tendsto (fun ω =>
        weierstrassOddLogRemainder m (lam_plus ω) +
          weierstrassOddLogRemainder m (lam_minus ω))
      (𝓝[>] 0) (𝓝 (Real.log (β / α))) := by
  intro lam_plus lam_minus
  have hIoc : Set.Ioc (0 : ℝ) ω₀ ∈ 𝓝[>] (0 : ℝ) := Ioc_mem_nhdsGT hω₀
  have hrem_zero :
      ∀ r_fn : ℝ → ℝ, (∀ ω ∈ Set.Ioc (0 : ℝ) ω₀, |r_fn ω| ≤ C * ω ^ 2) →
        Tendsto r_fn (𝓝[>] 0) (𝓝 0) ∧
          Tendsto (fun ω => r_fn ω / (2 * ω)) (𝓝[>] 0) (𝓝 0) := by
    intro r_fn hr_fn
    constructor
    · have h_zero : Tendsto (fun ω : ℝ => C * ω ^ 2) (𝓝[>] 0) (𝓝 0) := by
        have hc : Continuous (fun ω : ℝ => C * ω ^ 2) := continuous_const.mul (continuous_id.pow 2)
        have h0 : ContinuousWithinAt (fun ω : ℝ => C * ω ^ 2) (Set.Ioi 0) 0 := hc.continuousWithinAt
        simpa using h0.tendsto
      rw [tendsto_iff_norm_sub_tendsto_zero]
      refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_ h_zero
      refine Filter.eventually_of_mem hIoc fun ω hω => ?_
      rw [Real.norm_eq_abs]
      simpa only [sub_zero] using hr_fn ω hω
    · have h_zero : Tendsto (fun ω : ℝ => (C / 2) * ω) (𝓝[>] 0) (𝓝 0) := by
        have hc : Continuous (fun ω : ℝ => (C / 2) * ω) := continuous_const.mul continuous_id
        have h0 : ContinuousWithinAt (fun ω : ℝ => (C / 2) * ω) (Set.Ioi 0) 0 := hc.continuousWithinAt
        simpa using h0.tendsto
      rw [tendsto_iff_norm_sub_tendsto_zero]
      refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_ h_zero
      refine Filter.eventually_of_mem hIoc fun ω hω => ?_
      have hω_pos : 0 < ω := hω.1
      rw [sub_zero, Real.norm_eq_abs, abs_div, abs_of_pos (by linarith : 0 < 2 * ω)]
      calc
        |r_fn ω| / (2 * ω) ≤ (C * ω ^ 2) / (2 * ω) :=
          div_le_div_of_nonneg_right (hr_fn ω hω) (by linarith)
        _ = (C / 2) * ω := by field_simp [hω_pos.ne']
  obtain ⟨hrp0, hrp_div⟩ := hrem_zero r_plus hrp
  obtain ⟨hrm0, hrm_div⟩ := hrem_zero r_minus hrm
  have h2w_zero : Tendsto (fun ω : ℝ => 2 * ω) (𝓝[>] 0) (𝓝 0) := by
    have hc : Continuous (fun ω : ℝ => 2 * ω) := continuous_const.mul continuous_id
    have h0 : ContinuousWithinAt (fun ω : ℝ => 2 * ω) (Set.Ioi 0) 0 := hc.continuousWithinAt
    simpa using h0.tendsto
  have hlim_lp : Tendsto lam_plus (𝓝[>] 0) (𝓝 1) := by
    have hsub : Tendsto (fun ω : ℝ => 1 - 2 * ω * α + r_plus ω) (𝓝[>] 0)
        (𝓝 (1 - 0 * α + 0)) :=
      ((tendsto_const_nhds (x := (1 : ℝ))).sub (h2w_zero.mul_const α)).add hrp0
    simpa [lam_plus] using hsub
  have hlim_lm : Tendsto lam_minus (𝓝[>] 0) (𝓝 (-1)) := by
    have hadd : Tendsto (fun ω : ℝ => -1 + 2 * ω * β + r_minus ω) (𝓝[>] 0)
        (𝓝 (-1 + 0 * β + 0)) :=
      ((tendsto_const_nhds (x := (-1 : ℝ))).add (h2w_zero.mul_const β)).add hrm0
    simpa [lam_minus] using hadd
  have hlim_1p : Tendsto (fun ω => 1 + lam_plus ω) (𝓝[>] 0) (𝓝 2) := by
    have h1p : Tendsto (fun ω : ℝ => 1 + lam_plus ω) (𝓝[>] 0) (𝓝 (1 + 1)) :=
      (tendsto_const_nhds (x := (1 : ℝ))).add hlim_lp
    simpa [show (1 : ℝ) + 1 = 2 by norm_num] using h1p
  have hlim_1m : Tendsto (fun ω => 1 - lam_minus ω) (𝓝[>] 0) (𝓝 2) := by
    have h1m : Tendsto (fun ω : ℝ => 1 - lam_minus ω) (𝓝[>] 0) (𝓝 (1 - (-1))) :=
      (tendsto_const_nhds (x := (1 : ℝ))).sub hlim_lm
    simpa [show (1 : ℝ) - (-1 : ℝ) = 2 by norm_num] using h1m
  have hlim_gap_p : Tendsto (fun ω => (1 - lam_plus ω) / (2 * ω)) (𝓝[>] 0) (𝓝 α) := by
    have hsub : Tendsto (fun ω => α - r_plus ω / (2 * ω)) (𝓝[>] 0) (𝓝 (α - 0)) :=
      (tendsto_const_nhds (x := α)).sub hrp_div
    rw [sub_zero] at hsub
    refine hsub.congr' ?_
    refine Filter.eventually_of_mem self_mem_nhdsWithin fun ω (hω : 0 < ω) => ?_
    have h2w : (2 : ℝ) * ω ≠ 0 := by linarith
    dsimp [lam_plus]
    field_simp [h2w]
    ring
  have hlim_gap_m : Tendsto (fun ω => (1 + lam_minus ω) / (2 * ω)) (𝓝[>] 0) (𝓝 β) := by
    have hadd : Tendsto (fun ω => β + r_minus ω / (2 * ω)) (𝓝[>] 0) (𝓝 (β + 0)) :=
      (tendsto_const_nhds (x := β)).add hrm_div
    rw [add_zero] at hadd
    refine hadd.congr' ?_
    refine Filter.eventually_of_mem self_mem_nhdsWithin fun ω (hω : 0 < ω) => ?_
    have h2w : (2 : ℝ) * ω ≠ 0 := by linarith
    dsimp [lam_minus]
    field_simp [h2w]
    ring
  have hratio_lim :
      Tendsto (fun ω =>
          ((1 + lam_plus ω) * ((1 + lam_minus ω) / (2 * ω))) /
            (((1 - lam_plus ω) / (2 * ω)) * (1 - lam_minus ω)))
        (𝓝[>] 0) (𝓝 ((2 * β) / (α * 2))) :=
    (hlim_1p.mul hlim_gap_m).div (hlim_gap_p.mul hlim_1m) (mul_ne_zero hα.ne' (by norm_num))
  have hratio_eq : (2 * β) / (α * 2) = β / α := by field_simp [hα.ne']
  rw [hratio_eq] at hratio_lim
  have hlog_ratio_lim :
      Tendsto (fun ω =>
          Real.log (((1 + lam_plus ω) * ((1 + lam_minus ω) / (2 * ω))) /
            (((1 - lam_plus ω) / (2 * ω)) * (1 - lam_minus ω))))
        (𝓝[>] 0) (𝓝 (Real.log (β / α))) :=
    (Real.continuousAt_log (div_ne_zero hβ.ne' hα.ne')).tendsto.comp hratio_lim
  have hev_1p : ∀ᶠ ω in 𝓝[>] (0 : ℝ), 0 < 1 + lam_plus ω := hlim_1p (Ioi_mem_nhds (by norm_num))
  have hev_1m : ∀ᶠ ω in 𝓝[>] (0 : ℝ), 0 < 1 - lam_minus ω := hlim_1m (Ioi_mem_nhds (by norm_num))
  have hev_gp : ∀ᶠ ω in 𝓝[>] (0 : ℝ), 0 < (1 - lam_plus ω) / (2 * ω) :=
    hlim_gap_p (Ioi_mem_nhds hα)
  have hev_gm : ∀ᶠ ω in 𝓝[>] (0 : ℝ), 0 < (1 + lam_minus ω) / (2 * ω) :=
    hlim_gap_m (Ioi_mem_nhds hβ)
  have hLogPair :
      Tendsto (fun ω =>
          Real.log ((1 + lam_plus ω) / (1 - lam_plus ω)) +
            Real.log ((1 + lam_minus ω) / (1 - lam_minus ω)))
        (𝓝[>] 0) (𝓝 (Real.log (β / α))) := by
    refine hlog_ratio_lim.congr' ?_
    filter_upwards [self_mem_nhdsWithin, hev_1p, hev_1m, hev_gp, hev_gm] with
        ω (hω : 0 < ω) h1p h1m hgp hgm
    have h2w : 0 < 2 * ω := by linarith
    have h_lp_m : 0 < 1 - lam_plus ω := by
      have := mul_pos hgp h2w
      rwa [div_mul_cancel₀ _ h2w.ne'] at this
    have h_lm_p : 0 < 1 + lam_minus ω := by
      have := mul_pos hgm h2w
      rwa [div_mul_cancel₀ _ h2w.ne'] at this
    have hmul_eq :
        ((1 + lam_plus ω) * ((1 + lam_minus ω) / (2 * ω))) /
            (((1 - lam_plus ω) / (2 * ω)) * (1 - lam_minus ω)) =
          ((1 + lam_plus ω) / (1 - lam_plus ω)) *
            ((1 + lam_minus ω) / (1 - lam_minus ω)) := by
      field_simp [h2w.ne', h_lp_m.ne', h1m.ne']
    rw [hmul_eq, Real.log_mul (div_pos h1p h_lp_m).ne' (div_pos h_lm_p h1m).ne']
  have hOddPow :
      ∀ k : ℕ,
        Tendsto (fun ω => lam_plus ω ^ (2 * k + 1) + lam_minus ω ^ (2 * k + 1))
          (𝓝[>] 0) (𝓝 0) := by
    intro k
    have hpow := (hlim_lp.pow (2 * k + 1)).add (hlim_lm.pow (2 * k + 1))
    have hlim0 : (1 : ℝ) ^ (2 * k + 1) + (-1 : ℝ) ^ (2 * k + 1) = 0 := by
      rw [one_pow, Odd.neg_pow ⟨k, rfl⟩ (1 : ℝ), one_pow]
      ring
    rwa [hlim0] at hpow
  have hSumZero :
      Tendsto (fun ω =>
          2 * ∑ k ∈ Finset.range m,
            (lam_plus ω ^ (2 * k + 1) + lam_minus ω ^ (2 * k + 1)) / (2 * k + 1))
        (𝓝[>] 0) (𝓝 0) := by
    have hfin :
        Tendsto (fun ω =>
            ∑ k ∈ Finset.range m,
              (lam_plus ω ^ (2 * k + 1) + lam_minus ω ^ (2 * k + 1)) / (2 * k + 1))
          (𝓝[>] 0) (𝓝 (∑ _k ∈ Finset.range m, (0 : ℝ))) :=
      tendsto_finsetSum _ fun k _ => by
        have hk0 := (hOddPow k).div_const (2 * (k : ℝ) + 1)
        rw [zero_div] at hk0
        exact hk0
    simp only [Finset.sum_const_zero] at hfin
    have hmul0 := (tendsto_const_nhds (x := (2 : ℝ))).mul hfin
    rw [mul_zero] at hmul0
    exact hmul0
  have hWeierstrass :
      Tendsto (fun ω =>
          weierstrassOddLogRemainder m (lam_plus ω) +
            weierstrassOddLogRemainder m (lam_minus ω))
        (𝓝[>] 0) (𝓝 (Real.log (β / α))) := by
    have hsub := hLogPair.sub hSumZero
    rw [sub_zero] at hsub
    refine hsub.congr fun ω => ?_
    unfold weierstrassOddLogRemainder
    have hsum_add :
        (∑ k ∈ Finset.range m, lam_plus ω ^ (2 * k + 1) / (2 * k + 1)) +
            (∑ k ∈ Finset.range m, lam_minus ω ^ (2 * k + 1) / (2 * k + 1)) =
          ∑ k ∈ Finset.range m,
            (lam_plus ω ^ (2 * k + 1) + lam_minus ω ^ (2 * k + 1)) / (2 * k + 1) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun k _ => ?_
      ring
    linarith [hsum_add]
  exact ⟨hLogPair, hOddPow, hWeierstrass⟩

end ParityAnomalyCancellation

end HilbertPolya.SchattenKonigDeterminant
