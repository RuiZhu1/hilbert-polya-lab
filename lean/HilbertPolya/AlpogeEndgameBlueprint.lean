import Mathlib.Analysis.SpecialFunctions.Gamma.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.Normed.Algebra.Exponential
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Topology.Algebra.InfiniteSum.ENNReal

/-!
# Endgame Deduction Spine: Arakelov Cancellation, Polar Window Transfer & Landau Convergence

Strictly unconditional (Zero-RH isolated: imports only Mathlib, with zero dependence on
critical-line conjectures or external bridge modules) formalization of the four-step
mathematical deduction spine in `New/Main.lean` and `New/Endgame/OneSidedCriterion.lean`:

1. **Arakelov Covolume Star Cancellation (`arakelov_covolume_star_cancellation`):**
   Cancels the dominant height `d * h_main` between Theorem C (`integral_forms_long`) and
   Theorems A + B (`short_forms`, `enough_forms`, `exists_family_covolumeSq_le`) while
   absorbing the rank defect `(d - n) * (-h) ≤ (4 / b²) * d * (b² * x⁹⁹) = 4 * d * x⁹⁹`
   and the `D`-index term `2 * δ ≤ 10 * d * log(1 + b²) * budget`, yielding the `(⋆)` bound
   `m * rem ≤ 4 * L + 4 * x ^ 99 + 10 * log (1 + b ^ 2) * budget` (and `≤ logB ^ 2 * budget`
   under `star_inequality_of_budget_dom`).

2. **Chain-Length `√x` Saving (`chain_length_sqrt_x_saving`):**
   Dividing `logB ^ 2 * (f * a * logB ^ 3)` by `m * a * thick` with `m ≥ √x`,
   `f = phiN * tops`, `tops / thick ≤ logB`, and `logB = x ^ ε` isolates the `x ^ (-1/2)`
   saving from the theta-lift chain length `m`, giving `phiN * x ^ (6 * ε - 1 / 2)`
   (and `x ^ (8 * ε - 1 / 2)` once `phiN + 1 ≤ x ^ (2 * ε)` for large `x`).

3. **Polar Two-Scale Window Transfer (`polar_two_scale_window_transfer`):**
   Proves the moment-method contradiction lemma (`polar_window_existence_of_moments` via
   exact Gamma-factorial Laplace moments `laplace_pow_exp_neg`) guaranteeing a second scale
   `u ∈ [t, t²]` with `E u - X * E' u ≤ exp (-t)`, and combines `Data.remainder_eq` with
   `(⋆)` and the polar window bound to eliminate `x₁` completely.

4. **Nonnegative-Density Landau Integral Convergence & Dirichlet-Pole Comparison
   (`landau_nonneg_dirichlet_integral_convergence`):**
   Establishes explicit Laplace (`v ∈ (0, ∞)`) and Mellin (`x ∈ (1, ∞)`) integrals
   `C / (σ - β)` for the one-sided barrier `C * x ^ (β - 1)`, proves via Tonelli/Monotone
   Convergence (`lintegral_tsum`) on the nonnegative defect `g(v) = C e^{(β-1)v} - R(e^v) ≥ 0`
   that real-axis convergence on `σ > β` (and complex absolute convergence on `Re s > β`)
   follows from anchor Taylor-moment summability on `(β, s₀]`, proves the real-axis bound
   `∫ x in Ioi 1, R x * x ^ (-σ) ≤ C / (σ - β)`, and proves explicit Dirichlet-pole residue
   exclusion (`dirichlet_pole_residue_exclusion`).

5. **End-to-End Spine Assembly (`alpoge_endgame_zero_free_spine`):**
   Composes Steps 1–4 into a single unconditional pipeline theorem.
-/

set_option autoImplicit false

namespace HilbertPolya.AlpogeEndgameBlueprint

open Real Filter Topology MeasureTheory
open scoped BigOperators Nat

/-! ### Part 1: Arakelov Covolume Star Cancellation (`New/Main.lean`, Theorem C vs A+B) -/

section ArakelovStarCancellation

/--
**Arakelov Covolume Star Cancellation (`New/Main.lean:star_inequality`):**
Combines Theorem C (`d * (h_main - 3 * L) ≤ V + 2 * δ`) with the Theorems A+B upper
covolume bound (`V ≤ n * (h_main - m * rem + L)`), rank defect `d - n ≤ (4 / b²) * d`,
crude height bound `-(h_main - m * rem + L) ≤ b² * x⁹⁹`, and index bound
`δ ≤ 5 * d * log(1 + b²) * budget`. Dividing by `d > 0` cancels `d * h_main` identically.
-/
theorem arakelov_covolume_star_cancellation
    {d n m b x L budget h_main rem V δ : ℝ}
    (hd : 0 < d) (hb : 0 < b) (hx : 0 ≤ x)
    (hnd : n ≤ d)
    (h_gap : d - n ≤ 4 / b ^ 2 * d)
    (hV : V ≤ n * (h_main - m * rem + L))
    (hCrude : -(h_main - m * rem + L) ≤ b ^ 2 * x ^ 99)
    (hIndex : δ ≤ 5 * d * Real.log (1 + b ^ 2) * budget)
    (hThmC : d * (h_main - 3 * L) ≤ V + 2 * δ) :
    m * rem ≤ 4 * L + 4 * x ^ 99 + 10 * Real.log (1 + b ^ 2) * budget := by
  set h : ℝ := h_main - m * rem + L
  have hdn_nonneg : 0 ≤ d - n := sub_nonneg.mpr hnd
  have hbx_nonneg : 0 ≤ b ^ 2 * x ^ 99 := by positivity
  have h_split : n * h = d * h + (d - n) * (-h) := by ring
  have h_defect_step1 : (d - n) * (-h) ≤ (d - n) * (b ^ 2 * x ^ 99) :=
    mul_le_mul_of_nonneg_left hCrude hdn_nonneg
  have h_defect_step2 : (d - n) * (b ^ 2 * x ^ 99) ≤ (4 / b ^ 2 * d) * (b ^ 2 * x ^ 99) :=
    mul_le_mul_of_nonneg_right h_gap hbx_nonneg
  have h_defect_eq : (4 / b ^ 2 * d) * (b ^ 2 * x ^ 99) = d * (4 * x ^ 99) := by
    have hb2 : b ^ 2 ≠ 0 := pow_ne_zero 2 hb.ne'
    field_simp [hb2]
  have h_defect : (d - n) * (-h) ≤ d * (4 * x ^ 99) :=
    h_defect_step1.trans (h_defect_step2.trans_eq h_defect_eq)
  have h_two_delta : 2 * δ ≤ d * (10 * Real.log (1 + b ^ 2) * budget) := by
    linarith [hIndex]
  have h_both : d * (h_main - 3 * L) ≤ d * (h + 4 * x ^ 99 + 10 * Real.log (1 + b ^ 2) * budget) := by
    calc
      d * (h_main - 3 * L) ≤ V + 2 * δ := hThmC
      _ ≤ n * h + 2 * δ := add_le_add hV le_rfl
      _ = d * h + (d - n) * (-h) + 2 * δ := by rw [h_split]
      _ ≤ d * h + d * (4 * x ^ 99) + d * (10 * Real.log (1 + b ^ 2) * budget) :=
        add_le_add (add_le_add le_rfl h_defect) h_two_delta
      _ = d * (h + 4 * x ^ 99 + 10 * Real.log (1 + b ^ 2) * budget) := by ring
  have h_div := le_of_mul_le_mul_left h_both hd
  dsimp [h] at h_div
  linarith

/--
Under the scale comparison `4 * (logB * budget) + 4 * x ^ 99 + 10 * log (1 + b ^ 2) * budget ≤
logB ^ 2 * budget`, `arakelov_covolume_star_cancellation` closes the exact `(⋆)` inequality
`m * rem ≤ logB ^ 2 * budget`.
-/
theorem star_inequality_of_budget_dom
    {d n m b x logB budget h_main rem V δ : ℝ}
    (hd : 0 < d) (hb : 0 < b) (hx : 0 ≤ x)
    (hnd : n ≤ d)
    (h_gap : d - n ≤ 4 / b ^ 2 * d)
    (hV : V ≤ n * (h_main - m * rem + logB * budget))
    (hCrude : -(h_main - m * rem + logB * budget) ≤ b ^ 2 * x ^ 99)
    (hIndex : δ ≤ 5 * d * Real.log (1 + b ^ 2) * budget)
    (hThmC : d * (h_main - 3 * (logB * budget)) ≤ V + 2 * δ)
    (hLogDom :
      4 * (logB * budget) + 4 * x ^ 99 + 10 * Real.log (1 + b ^ 2) * budget ≤
        logB ^ 2 * budget) :
    m * rem ≤ logB ^ 2 * budget :=
  (arakelov_covolume_star_cancellation hd hb hx hnd h_gap hV hCrude hIndex hThmC).trans hLogDom

end ArakelovStarCancellation

/-! ### Part 2: Chain-Length `√x` Saving (`New/Main.lean:eventually_primeError_le_rpow`) -/

section ChainLengthSaving

/--
**Chain-Length `√x` Saving (`New/Main.lean`):**
With `f = phiN * tops`, `tops / thick ≤ logB`, `logB = x ^ ε`, and theta-lift chain length
`m ≥ √x`, the normalized `(⋆)` upper bound satisfies
`logB ^ 2 * (f * a * logB ^ 3) / m / a / thick ≤ phiN * x ^ (6 * ε - 1 / 2)`.
-/
theorem chain_length_sqrt_x_saving
    {x ε m a f tops thick phiN logB : ℝ}
    (hx : 1 ≤ x) (_hε : 0 < ε)
    (hm : Real.sqrt x ≤ m) (ha : 0 < a) (hthick : 0 < thick)
    (_htops : 0 ≤ tops) (hphi : 0 ≤ phiN)
    (hf : f = phiN * tops)
    (htops_thick : tops / thick ≤ logB)
    (hlogB : logB = x ^ ε) :
    logB ^ 2 * (f * a * logB ^ 3) / m / a / thick ≤ phiN * x ^ (6 * ε - 1 / 2) := by
  have hx_pos : 0 < x := lt_of_lt_of_le zero_lt_one hx
  have hsqrt_pos : 0 < Real.sqrt x := Real.sqrt_pos.mpr hx_pos
  have hm_pos : 0 < m := lt_of_lt_of_le hsqrt_pos hm
  have hlogB_nonneg : 0 ≤ logB := by
    rw [hlogB]
    exact Real.rpow_nonneg hx_pos.le ε
  have h_rewrite :
      logB ^ 2 * (f * a * logB ^ 3) / m / a / thick =
        phiN * (tops / thick) * logB ^ 5 / m := by
    rw [hf]
    field_simp [ha.ne', hthick.ne', hm_pos.ne']
  have h_step1 :
      phiN * (tops / thick) * logB ^ 5 / m ≤ phiN * logB * logB ^ 5 / m := by
    have hmul1 : phiN * (tops / thick) ≤ phiN * logB :=
      mul_le_mul_of_nonneg_left htops_thick hphi
    have hmul2 : phiN * (tops / thick) * logB ^ 5 ≤ phiN * logB * logB ^ 5 :=
      mul_le_mul_of_nonneg_right hmul1 (pow_nonneg hlogB_nonneg 5)
    exact div_le_div_of_nonneg_right hmul2 hm_pos.le
  have h_step2 : phiN * logB * logB ^ 5 / m = phiN * logB ^ 6 / m := by ring
  have h_step3 : phiN * logB ^ 6 / m ≤ phiN * logB ^ 6 / Real.sqrt x := by
    have hnum_nonneg : 0 ≤ phiN * logB ^ 6 := mul_nonneg hphi (pow_nonneg hlogB_nonneg 6)
    exact div_le_div_of_nonneg_left hnum_nonneg hsqrt_pos hm
  have h_pow6 : logB ^ 6 = x ^ (6 * ε) := by
    rw [hlogB, ← Real.rpow_natCast (x ^ ε) 6, ← Real.rpow_mul hx_pos.le]
    congr 1
    push_cast
    ring
  have h_sqrt : Real.sqrt x = x ^ (1 / 2 : ℝ) := Real.sqrt_eq_rpow x
  have h_final : phiN * logB ^ 6 / Real.sqrt x = phiN * x ^ (6 * ε - 1 / 2) := by
    rw [h_pow6, h_sqrt, mul_div_assoc, ← Real.rpow_sub hx_pos]
  exact h_rewrite.le.trans (h_step1.trans (h_step2.le.trans (h_step3.trans_eq h_final)))

/--
For any fixed constant `C` and positive exponent `δ > 0`, `C + 1 ≤ x ^ δ` holds for all
sufficiently large `x`.
-/
theorem eventually_const_add_one_le_rpow (C : ℝ) {δ : ℝ} (hδ : 0 < δ) :
    ∀ᶠ x : ℝ in atTop, C + 1 ≤ x ^ δ :=
  (tendsto_rpow_atTop hδ).eventually_ge_atTop (C + 1)

/--
Absorbs the constant `phiN` and the polar window tail `x ^ (-10^6)` into the slack
`2 * ε`, upgrading `phiN * x ^ (6 * ε - 1 / 2) + x ^ (-10^6)` to `x ^ (8 * ε - 1 / 2)`
whenever `phiN + 1 ≤ x ^ (2 * ε)` and `1 ≤ x`.
-/
theorem chain_length_sqrt_x_saving_with_tail
    {x ε m a f tops thick phiN logB : ℝ}
    (hx : 1 ≤ x) (hε : 0 < ε)
    (hm : Real.sqrt x ≤ m) (ha : 0 < a) (hthick : 0 < thick)
    (htops : 0 ≤ tops) (hphi : 0 ≤ phiN)
    (hf : f = phiN * tops)
    (htops_thick : tops / thick ≤ logB)
    (hlogB : logB = x ^ ε)
    (hphi_absorb : phiN + 1 ≤ x ^ (2 * ε)) :
    logB ^ 2 * (f * a * logB ^ 3) / m / a / thick + x ^ (-((10 : ℝ) ^ 6)) ≤
      x ^ (8 * ε - 1 / 2) := by
  have hx_pos : 0 < x := lt_of_lt_of_le zero_lt_one hx
  have hmain := chain_length_sqrt_x_saving hx hε hm ha hthick htops hphi hf htops_thick hlogB
  have htail : x ^ (-((10 : ℝ) ^ 6)) ≤ x ^ (6 * ε - 1 / 2) := by
    refine Real.rpow_le_rpow_of_exponent_le hx ?_
    norm_num
    linarith
  have hsum :
      phiN * x ^ (6 * ε - 1 / 2) + x ^ (-((10 : ℝ) ^ 6)) ≤
        (phiN + 1) * x ^ (6 * ε - 1 / 2) := by
    linarith
  have hrpow_pos : 0 ≤ x ^ (6 * ε - 1 / 2) := (Real.rpow_pos_of_pos hx_pos _).le
  have h_absorb :
      (phiN + 1) * x ^ (6 * ε - 1 / 2) ≤ x ^ (2 * ε) * x ^ (6 * ε - 1 / 2) :=
    mul_le_mul_of_nonneg_right hphi_absorb hrpow_pos
  have h_combine : x ^ (2 * ε) * x ^ (6 * ε - 1 / 2) = x ^ (8 * ε - 1 / 2) := by
    rw [← Real.rpow_add hx_pos]
    congr 1
    ring
  exact (add_le_add hmain le_rfl).trans (hsum.trans (h_absorb.trans_eq h_combine))

end ChainLengthSaving

/-! ### Part 3: Polar Two-Scale Window Transfer (`OneSidedCriterion.lean`, `New/Main.lean`) -/

section PolarWindowTransfer

private lemma log_three_lt_two : Real.log 3 < 2 := by
  have h2e : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
  have h3_lt_exp2 : (3 : ℝ) < Real.exp 2 := by
    calc
      (3 : ℝ) < 4 := by norm_num
      _ = 2 ^ 2 := by norm_num
      _ ≤ (Real.exp 1) ^ 2 := pow_le_pow_left₀ (by norm_num) h2e 2
      _ = Real.exp 2 := by rw [← Real.exp_nat_mul 1 2]; norm_num
  exact (Real.log_lt_iff_lt_exp (by norm_num)).mpr h3_lt_exp2

/--
Exact Gamma-factorial Laplace moment evaluation on `(0, ∞)`:
for every `c > 0` and `k : ℕ`, `v ^ k * exp (-c * v)` is integrable on `Set.Ioi 0`
with `∫ v in Set.Ioi 0, v ^ k * exp (-c * v) = k ! / c ^ (k + 1)`.
-/
theorem laplace_pow_exp_neg {c : ℝ} (hc : 0 < c) (k : ℕ) :
    IntegrableOn (fun v : ℝ => v ^ k * Real.exp (-c * v)) (Set.Ioi 0) ∧
      ∫ v in Set.Ioi 0, v ^ k * Real.exp (-c * v) = (k ! : ℝ) / c ^ (k + 1) := by
  let g : ℝ → ℝ := fun u => Real.exp (-u) * u ^ (((k : ℝ) + 1) - 1)
  have hk_pos : (0 : ℝ) < (k : ℝ) + 1 := by positivity
  have hg_int : IntegrableOn g (Set.Ioi 0) := Real.GammaIntegral_convergent hk_pos
  have hg_val : ∫ u in Set.Ioi 0, g u = (k ! : ℝ) := by
    have h1 : Real.Gamma ((k : ℝ) + 1) = ∫ u in Set.Ioi 0, g u := Real.Gamma_eq_integral hk_pos
    have h2 : Real.Gamma ((k : ℝ) + 1) = (k ! : ℝ) := Real.Gamma_nat_eq_factorial k
    linarith
  have h_comp_int : IntegrableOn (fun v : ℝ => g (c * v)) (Set.Ioi 0) := by
    rw [integrableOn_Ioi_comp_mul_left_iff g 0 hc, mul_zero]
    exact hg_int
  have h_comp_eq :
      ∀ v ∈ Set.Ioi (0 : ℝ), g (c * v) = c ^ k * (v ^ k * Real.exp (-c * v)) := by
    intro v _hv
    dsimp [g]
    rw [show ((k : ℝ) + 1) - 1 = (k : ℝ) by ring, Real.rpow_natCast, mul_pow, neg_mul]
    ring
  have h_int : IntegrableOn (fun v : ℝ => v ^ k * Real.exp (-c * v)) (Set.Ioi 0) := by
    have h_scaled : IntegrableOn (fun v : ℝ => (c ^ k)⁻¹ * g (c * v)) (Set.Ioi 0) :=
      h_comp_int.const_mul (c ^ k)⁻¹
    refine h_scaled.congr_fun (fun v hv => ?_) measurableSet_Ioi
    dsimp only
    rw [h_comp_eq v hv]
    have hck_ne : c ^ k ≠ 0 := pow_ne_zero k hc.ne'
    field_simp [hck_ne]
  have h_comp_val :
      ∫ v in Set.Ioi 0, g (c * v) = c⁻¹ * ∫ u in Set.Ioi 0, g u := by
    have h := integral_comp_mul_left_Ioi g 0 hc
    rw [mul_zero, smul_eq_mul] at h
    exact h
  have h_val :
      ∫ v in Set.Ioi 0, v ^ k * Real.exp (-c * v) = (k ! : ℝ) / c ^ (k + 1) := by
    have h_eq1 :
        ∫ v in Set.Ioi 0, g (c * v) =
          ∫ v in Set.Ioi 0, c ^ k * (v ^ k * Real.exp (-c * v)) :=
      setIntegral_congr_fun measurableSet_Ioi h_comp_eq
    have h_eq2 :
        ∫ v in Set.Ioi 0, c ^ k * (v ^ k * Real.exp (-c * v)) =
          c ^ k * ∫ v in Set.Ioi 0, v ^ k * Real.exp (-c * v) :=
      MeasureTheory.integral_const_mul (c ^ k) (fun v : ℝ => v ^ k * Real.exp (-c * v))
    have h_mul : c ^ k * ∫ v in Set.Ioi 0, v ^ k * Real.exp (-c * v) = c⁻¹ * (k ! : ℝ) := by
      rw [← h_eq2, ← h_eq1, h_comp_val, hg_val]
    have hck_ne : c ^ k ≠ 0 := pow_ne_zero k hc.ne'
    calc
      ∫ v in Set.Ioi 0, v ^ k * Real.exp (-c * v)
          = (c ^ k)⁻¹ * (c ^ k * ∫ v in Set.Ioi 0, v ^ k * Real.exp (-c * v)) := by
            field_simp [hck_ne]
      _ = (c ^ k)⁻¹ * (c⁻¹ * (k ! : ℝ)) := by rw [h_mul]
      _ = (k ! : ℝ) / c ^ (k + 1) := by
            rw [pow_succ]
            field_simp [hck_ne, hc.ne']
  exact ⟨h_int, h_val⟩

/--
**Polar Window Moment Lemma (`OneSidedCriterion.lean:IsPolar.exists_window_sub_mul_le`):**
For `R ∈ (3, 4)` and `t ≥ max 9 (80 / log (R / 3))`, if `E, E' : ℝ → ℝ` satisfy
`|E(v)| ≤ t e^v`, `|E'(v)| ≤ t e^v` for `v ≥ 0` and exponential moment bounds
`|∫₀^∞ v^k e^{-3v} E(v) dv| ≤ k! t / R^k` (and likewise for `E'`), then for every
`X ∈ [0, e^t]` there exists `u ∈ [t, t²]` with `E(u) - X E'(u) ≤ e^{-t}`.
-/
theorem polar_window_existence_of_moments
    {E E' : ℝ → ℝ} {R t X : ℝ}
    (hR3 : 3 < R) (hR4 : R < 4)
    (ht9 : 9 ≤ t) (ht_log : 80 / Real.log (R / 3) ≤ t)
    (hX0 : 0 ≤ X) (hXt : X ≤ Real.exp t)
    (hE_pt : ∀ v : ℝ, 0 ≤ v → |E v| ≤ t * Real.exp v)
    (hE'_pt : ∀ v : ℝ, 0 ≤ v → |E' v| ≤ t * Real.exp v)
    (hE_int : ∀ k : ℕ, IntegrableOn (fun v : ℝ => v ^ k * Real.exp (-3 * v) * E v) (Set.Ioi 0))
    (hE'_int : ∀ k : ℕ, IntegrableOn (fun v : ℝ => v ^ k * Real.exp (-3 * v) * E' v) (Set.Ioi 0))
    (hE_mom : ∀ k : ℕ,
      |∫ v in Set.Ioi 0, v ^ k * Real.exp (-3 * v) * E v| ≤ (k ! : ℝ) * t / R ^ k)
    (hE'_mom : ∀ k : ℕ,
      |∫ v in Set.Ioi 0, v ^ k * Real.exp (-3 * v) * E' v| ≤ (k ! : ℝ) * t / R ^ k) :
    ∃ u ∈ Set.Icc t (t ^ 2), E u - X * E' u ≤ Real.exp (-t) := by
  by_contra! hContra
  have ht_pos : 0 < t := by linarith
  have hR_pos : 0 < R := by linarith
  let k : ℕ := ⌈t ^ 2 / 9⌉₊
  have hk_ge : t ^ 2 / 9 ≤ (k : ℝ) := Nat.le_ceil _
  have hk_lt : (k : ℝ) < t ^ 2 / 9 + 1 := Nat.ceil_lt_add_one (by positivity)
  have hK : t + t * X + 1 < Real.exp (2 * t) := by
    have h_add_one : t + 1 ≤ Real.exp t := by linarith [Real.add_one_le_exp t]
    have h_mul : t * X ≤ t * Real.exp t := mul_le_mul_of_nonneg_left hXt ht_pos.le
    have h_step : t + t * X + 1 ≤ (t + 1) * Real.exp t := by linarith
    have h_lt : (t + 1) * Real.exp t < Real.exp t * Real.exp t := by
      have h_strict : t + 1 < Real.exp t := by
        have h_pos_t2 : 0 < t ^ 2 / 2 := by positivity
        have h_sq : 1 + t + t ^ 2 / 2 ≤ Real.exp t := by
          have h_exp_series : Real.exp t = ∑' n : ℕ, t ^ n / (n ! : ℝ) := by
            rw [Real.exp_eq_exp_ℝ]
            exact congrFun (NormedSpace.exp_eq_tsum_div (𝔸 := ℝ)) t
          have h_sum := (Real.summable_pow_div_factorial t).sum_le_tsum (Finset.range 3)
            (fun n _ => div_nonneg (pow_nonneg ht_pos.le n) (Nat.cast_nonneg _))
          have h_eval :
              (∑ n ∈ Finset.range 3, t ^ n / (n ! : ℝ)) = 1 + t + t ^ 2 / 2 := by
            simp [Finset.sum_range_succ, Nat.factorial]
          linarith only [h_exp_series, h_sum, h_eval]
        linarith
      exact mul_lt_mul_of_pos_right h_strict (Real.exp_pos t)
    have h_exp2 : Real.exp t * Real.exp t = Real.exp (2 * t) := by
      rw [← Real.exp_add]
      ring_nf
    linarith
  -- Construct the nonnegative test combination on `(0, ∞)`
  let f1 : ℝ → ℝ := fun v => v ^ k * Real.exp (-R * v) * Real.exp (7 * t)
  let f2 : ℝ → ℝ := fun v => v ^ k * Real.exp (-1 * v) * Real.exp (2 * t - t ^ 2)
  let f3 : ℝ → ℝ := fun v => v ^ k * Real.exp (-3 * v) * E v
  let f4 : ℝ → ℝ := fun v => X * (v ^ k * Real.exp (-3 * v) * E' v)
  let f5 : ℝ → ℝ := fun v => v ^ k * Real.exp (-3 * v) * Real.exp (-t)
  let G : ℝ → ℝ := fun v => f1 v + f2 v + f3 v - f4 v - f5 v

  have hG_nonneg : ∀ v ∈ Set.Ioi (0 : ℝ), 0 ≤ G v := by
    intro v hv
    have hv_pos : 0 < v := hv
    have hvk_nn : 0 ≤ v ^ k := pow_nonneg hv_pos.le k
    have hG_eq :
        G v =
          v ^ k *
            (Real.exp (-R * v) * Real.exp (7 * t) + Real.exp (-1 * v) * Real.exp (2 * t - t ^ 2) +
              Real.exp (-3 * v) * (E v - X * E' v - Real.exp (-t))) := by
      dsimp [G, f1, f2, f3, f4, f5]
      ring
    rw [hG_eq]
    refine mul_nonneg hvk_nn ?_
    by_cases hwin : v ∈ Set.Icc t (t ^ 2)
    · have h_in := hContra v hwin
      have h1_nn : 0 ≤ Real.exp (-R * v) * Real.exp (7 * t) := by positivity
      have h2_nn : 0 ≤ Real.exp (-1 * v) * Real.exp (2 * t - t ^ 2) := by positivity
      have h3_nn : 0 ≤ Real.exp (-3 * v) * (E v - X * E' v - Real.exp (-t)) :=
        mul_nonneg (Real.exp_pos _).le (by linarith)
      linarith
    · have h_absE : -E v ≤ t * Real.exp v := (abs_le.mp (hE_pt v hv_pos.le)).1 |> fun h => by linarith
      have h_absE' : E' v ≤ t * Real.exp v := (abs_le.mp (hE'_pt v hv_pos.le)).2
      have h_expt : Real.exp (-t) ≤ Real.exp v := Real.exp_le_exp.mpr (by linarith)
      have h_diff_lb : -(Real.exp (2 * t) * Real.exp v) ≤ E v - X * E' v - Real.exp (-t) := by
        have h1 : -(t + t * X + 1) * Real.exp v ≤ E v - X * E' v - Real.exp (-t) := by
          have hXE : X * E' v ≤ t * X * Real.exp v := by
            calc
              X * E' v ≤ X * (t * Real.exp v) := mul_le_mul_of_nonneg_left h_absE' hX0
              _ = t * X * Real.exp v := by ring
          have h_exp_eq :
              -(t + t * X + 1) * Real.exp v =
                -(t * Real.exp v) - t * X * Real.exp v - Real.exp v := by ring
          linarith only [h_exp_eq, h_absE, hXE, h_expt]
        have h2 : (t + t * X + 1) * Real.exp v ≤ Real.exp (2 * t) * Real.exp v :=
          mul_le_mul_of_nonneg_right hK.le (Real.exp_pos v).le
        linarith
      have h_exp_prod :
          Real.exp (-3 * v) * (Real.exp (2 * t) * Real.exp v) = Real.exp (-2 * v + 2 * t) := by
        rw [← mul_assoc, ← Real.exp_add, ← Real.exp_add]
        ring_nf
      have h_third :
          -Real.exp (-2 * v + 2 * t) ≤
            Real.exp (-3 * v) * (E v - X * E' v - Real.exp (-t)) := by
        calc
          -Real.exp (-2 * v + 2 * t) = Real.exp (-3 * v) * -(Real.exp (2 * t) * Real.exp v) := by
            rw [mul_neg, h_exp_prod]
          _ ≤ Real.exp (-3 * v) * (E v - X * E' v - Real.exp (-t)) :=
            mul_le_mul_of_nonneg_left h_diff_lb (Real.exp_pos _).le
      rcases lt_or_ge v t with hv_lt | hv_ge
      · have h_dom1 :
            Real.exp (-2 * v + 2 * t) ≤ Real.exp (-R * v) * Real.exp (7 * t) := by
          rw [← Real.exp_add]
          refine Real.exp_le_exp.mpr ?_
          have hRv : R * v ≤ 4 * v := mul_le_mul_of_nonneg_right hR4.le hv_pos.le
          linarith only [hRv, hv_lt, ht_pos]
        have h2_nn : 0 ≤ Real.exp (-1 * v) * Real.exp (2 * t - t ^ 2) := by positivity
        linarith only [h_third, h_dom1, h2_nn]
      · have hv_gt_sq : t ^ 2 < v := by
          by_contra hle
          exact hwin ⟨hv_ge, le_of_not_gt hle⟩
        have h_dom2 :
            Real.exp (-2 * v + 2 * t) ≤ Real.exp (-1 * v) * Real.exp (2 * t - t ^ 2) := by
          rw [← Real.exp_add]
          refine Real.exp_le_exp.mpr ?_
          linarith only [hv_gt_sq]
        have h1_nn : 0 ≤ Real.exp (-R * v) * Real.exp (7 * t) := by positivity
        linarith only [h_third, h_dom2, h1_nn]

  -- Integrability and exact evaluations of pieces f1, f2, f5 and bounds on f3, f4
  obtain ⟨hf1_base_int, hf1_base_val⟩ := laplace_pow_exp_neg hR_pos k
  obtain ⟨hf2_base_int, hf2_base_val⟩ := laplace_pow_exp_neg (one_pos : (0 : ℝ) < 1) k
  obtain ⟨hf5_base_int, hf5_base_val⟩ := laplace_pow_exp_neg (by positivity : (0 : ℝ) < 3) k
  have hf1_int : IntegrableOn f1 (Set.Ioi 0) := hf1_base_int.mul_const _
  have hf2_int : IntegrableOn f2 (Set.Ioi 0) := hf2_base_int.mul_const _
  have hf3_int : IntegrableOn f3 (Set.Ioi 0) := hE_int k
  have hf4_int : IntegrableOn f4 (Set.Ioi 0) := (hE'_int k).const_mul X
  have hf5_int : IntegrableOn f5 (Set.Ioi 0) := hf5_base_int.mul_const _

  have hG_int_nonneg : 0 ≤ ∫ v in Set.Ioi 0, G v :=
    setIntegral_nonneg measurableSet_Ioi hG_nonneg

  have h_eq_split :
      ∫ v in Set.Ioi 0, G v =
        (∫ v in Set.Ioi 0, f1 v) + (∫ v in Set.Ioi 0, f2 v) + (∫ v in Set.Ioi 0, f3 v) -
          (∫ v in Set.Ioi 0, f4 v) - (∫ v in Set.Ioi 0, f5 v) := by
    have h12 : IntegrableOn (fun v => f1 v + f2 v) (Set.Ioi 0) := hf1_int.add hf2_int
    have h123 : IntegrableOn (fun v => f1 v + f2 v + f3 v) (Set.Ioi 0) := h12.add hf3_int
    have h1234 : IntegrableOn (fun v => f1 v + f2 v + f3 v - f4 v) (Set.Ioi 0) := h123.sub hf4_int
    dsimp [G]
    rw [MeasureTheory.integral_sub h1234 hf5_int, MeasureTheory.integral_sub h123 hf4_int,
      MeasureTheory.integral_add h12 hf3_int, MeasureTheory.integral_add hf1_int hf2_int]

  have hf1_val : ∫ v in Set.Ioi 0, f1 v = (k ! : ℝ) * Real.exp (7 * t) / R ^ (k + 1) := by
    dsimp [f1]
    rw [MeasureTheory.integral_mul_const, hf1_base_val]
    ring
  have hf2_val : ∫ v in Set.Ioi 0, f2 v = (k ! : ℝ) * Real.exp (2 * t - t ^ 2) := by
    dsimp [f2]
    rw [MeasureTheory.integral_mul_const, hf2_base_val, one_pow, div_one]
  have hf5_val : ∫ v in Set.Ioi 0, f5 v = (k ! : ℝ) * Real.exp (-t) / 3 ^ (k + 1) := by
    dsimp [f5]
    rw [MeasureTheory.integral_mul_const, hf5_base_val]
    ring
  have hf34_ub :
      (∫ v in Set.Ioi 0, f3 v) - (∫ v in Set.Ioi 0, f4 v) <
        (k ! : ℝ) * Real.exp (2 * t) / R ^ k := by
    have h3 : ∫ v in Set.Ioi 0, f3 v ≤ (k ! : ℝ) * t / R ^ k := (abs_le.mp (hE_mom k)).2
    have h4 : -(∫ v in Set.Ioi 0, f4 v) ≤ X * ((k ! : ℝ) * t / R ^ k) := by
      have h4_eq : ∫ v in Set.Ioi 0, f4 v = X * ∫ v in Set.Ioi 0, v ^ k * Real.exp (-3 * v) * E' v := by
        dsimp [f4]
        exact MeasureTheory.integral_const_mul X _
      rw [h4_eq]
      have h_neg : -(∫ v in Set.Ioi 0, v ^ k * Real.exp (-3 * v) * E' v) ≤ (k ! : ℝ) * t / R ^ k := by
        linarith [(abs_le.mp (hE'_mom k)).1]
      calc
        -(X * ∫ v in Set.Ioi 0, v ^ k * Real.exp (-3 * v) * E' v)
            = X * -(∫ v in Set.Ioi 0, v ^ k * Real.exp (-3 * v) * E' v) := by ring
        _ ≤ X * ((k ! : ℝ) * t / R ^ k) := mul_le_mul_of_nonneg_left h_neg hX0
    have h_sum_ub :
        (∫ v in Set.Ioi 0, f3 v) - (∫ v in Set.Ioi 0, f4 v) ≤
          (k ! : ℝ) * (t + t * X) / R ^ k := by
      have h_rhs : (k ! : ℝ) * t / R ^ k + X * ((k ! : ℝ) * t / R ^ k) =
          (k ! : ℝ) * (t + t * X) / R ^ k := by ring
      linarith
    have hk_fac_pos : (0 : ℝ) < (k ! : ℝ) := by positivity
    have hRk_pos : 0 < R ^ k := pow_pos hR_pos k
    have h_strict : (k ! : ℝ) * (t + t * X) / R ^ k < (k ! : ℝ) * Real.exp (2 * t) / R ^ k := by
      refine div_lt_div_of_pos_right (mul_lt_mul_of_pos_left (by linarith) hk_fac_pos) hRk_pos
    exact h_sum_ub.trans_lt h_strict

  -- Compare each of the 3 positive pieces against 1/3 of `f5`
  have h_logR3_pos : 0 < Real.log (R / 3) := Real.log_pos (by linarith)
  have ht_mul_log : 80 ≤ t * Real.log (R / 3) := (div_le_iff₀ h_logR3_pos).mp ht_log
  have hk_log : (80 / 9 : ℝ) * t ≤ (k : ℝ) * Real.log (R / 3) := by
    calc
      (80 / 9 : ℝ) * t = (t / 9) * 80 := by ring
      _ ≤ (t / 9) * (t * Real.log (R / 3)) :=
        mul_le_mul_of_nonneg_left ht_mul_log (by positivity)
      _ = (t ^ 2 / 9) * Real.log (R / 3) := by ring
      _ ≤ (k : ℝ) * Real.log (R / 3) := mul_le_mul_of_nonneg_right hk_ge h_logR3_pos.le
  have hk_fac_nn : (0 : ℝ) ≤ (k ! : ℝ) := by positivity
  have h_three_kp1 : (0 : ℝ) < 3 ^ (k + 1) := by positivity

  have h_piece1 :
      ∫ v in Set.Ioi 0, f1 v ≤ (1 / 3 : ℝ) * ((k ! : ℝ) * Real.exp (-t) / 3 ^ (k + 1)) := by
    rw [hf1_val]
    have h_exp_ineq : 3 * Real.exp (8 * t) ≤ (R / 3) ^ (k + 1) := by
      have h_lhs : 3 * Real.exp (8 * t) = Real.exp (8 * t + Real.log 3) := by
        rw [Real.exp_add, Real.exp_log (by norm_num)]
        ring
      have h_rhs : (R / 3) ^ (k + 1) = Real.exp (((k : ℝ) + 1) * Real.log (R / 3)) := by
        rw [← Real.rpow_natCast, Real.rpow_def_of_pos (by linarith)]
        push_cast
        rw [mul_comm]
      rw [h_lhs, h_rhs]
      refine Real.exp_le_exp.mpr ?_
      have h_log3_lt : Real.log 3 < 2 := log_three_lt_two
      have hk1_log : (80 / 9 : ℝ) * t ≤ ((k : ℝ) + 1) * Real.log (R / 3) := by
        linarith only [hk_log, h_logR3_pos]
      linarith only [hk1_log, ht9, h_log3_lt]
    have h_div_ineq : Real.exp (7 * t) / R ^ (k + 1) ≤ (1 / 3 : ℝ) * Real.exp (-t) / 3 ^ (k + 1) := by
      have h_div_R3 : (R / 3) ^ (k + 1) = R ^ (k + 1) / 3 ^ (k + 1) := div_pow R 3 (k + 1)
      rw [h_div_R3] at h_exp_ineq
      have h_mul : 3 * 3 ^ (k + 1) * Real.exp (8 * t) ≤ R ^ (k + 1) := by
        have h := (le_div_iff₀ h_three_kp1).mp h_exp_ineq
        calc
          3 * 3 ^ (k + 1) * Real.exp (8 * t) = 3 * Real.exp (8 * t) * 3 ^ (k + 1) := by ring
          _ ≤ R ^ (k + 1) := h
      have h_exp8 : Real.exp (8 * t) * Real.exp (-t) = Real.exp (7 * t) := by
        rw [← Real.exp_add]
        ring_nf
      rw [div_le_div_iff₀ (pow_pos hR_pos (k + 1)) h_three_kp1]
      calc
        Real.exp (7 * t) * 3 ^ (k + 1) = (Real.exp (8 * t) * Real.exp (-t)) * 3 ^ (k + 1) := by
          rw [h_exp8]
        _ = (1 / 3 : ℝ) * Real.exp (-t) * (3 * 3 ^ (k + 1) * Real.exp (8 * t)) := by ring
        _ ≤ (1 / 3 : ℝ) * Real.exp (-t) * R ^ (k + 1) :=
          mul_le_mul_of_nonneg_left h_mul (by positivity)
    calc
      (k ! : ℝ) * Real.exp (7 * t) / R ^ (k + 1)
          = (k ! : ℝ) * (Real.exp (7 * t) / R ^ (k + 1)) := by ring
      _ ≤ (k ! : ℝ) * ((1 / 3 : ℝ) * Real.exp (-t) / 3 ^ (k + 1)) :=
        mul_le_mul_of_nonneg_left h_div_ineq hk_fac_nn
      _ = (1 / 3 : ℝ) * ((k ! : ℝ) * Real.exp (-t) / 3 ^ (k + 1)) := by ring

  have h_piece2 :
      ∫ v in Set.Ioi 0, f2 v ≤ (1 / 3 : ℝ) * ((k ! : ℝ) * Real.exp (-t) / 3 ^ (k + 1)) := by
    rw [hf2_val]
    have h_exp_ineq : 3 * 3 ^ (k + 1) * Real.exp (2 * t - t ^ 2) ≤ Real.exp (-t) := by
      have h_lhs : 3 * 3 ^ (k + 1) * Real.exp (2 * t - t ^ 2) =
          Real.exp (((k : ℝ) + 2) * Real.log 3 + 2 * t - t ^ 2) := by
        have h3_pow : (3 : ℝ) * 3 ^ (k + 1) = Real.exp (((k : ℝ) + 2) * Real.log 3) := by
          rw [show (3 : ℝ) * 3 ^ (k + 1) = (3 : ℝ) ^ (k + 2) by rw [pow_succ]; ring,
            ← Real.rpow_natCast, Real.rpow_def_of_pos (by norm_num)]
          push_cast
          rw [mul_comm]
        rw [h3_pow, ← Real.exp_add]
        congr 1
        ring
      rw [h_lhs]
      refine Real.exp_le_exp.mpr ?_
      have h_log3_lt : Real.log 3 < 2 := log_three_lt_two
      have h_log3_nn : 0 ≤ Real.log 3 := Real.log_nonneg (by norm_num)
      have h_mul_log : ((k : ℝ) + 2) * Real.log 3 ≤ (t ^ 2 / 9 + 3) * 2 :=
        mul_le_mul (by linarith only [hk_lt]) h_log3_lt.le h_log3_nn (by positivity)
      have h9t : 9 * t ≤ t ^ 2 := by nlinarith only [ht9]
      linarith only [h_mul_log, h9t, ht9]
    have h_div_ineq : Real.exp (2 * t - t ^ 2) ≤ (1 / 3 : ℝ) * Real.exp (-t) / 3 ^ (k + 1) := by
      rw [le_div_iff₀ h_three_kp1]
      calc
        Real.exp (2 * t - t ^ 2) * 3 ^ (k + 1)
            = (1 / 3 : ℝ) * (3 * 3 ^ (k + 1) * Real.exp (2 * t - t ^ 2)) := by ring
        _ ≤ (1 / 3 : ℝ) * Real.exp (-t) :=
            mul_le_mul_of_nonneg_left h_exp_ineq (by norm_num)
    calc
      (k ! : ℝ) * Real.exp (2 * t - t ^ 2)
          ≤ (k ! : ℝ) * ((1 / 3 : ℝ) * Real.exp (-t) / 3 ^ (k + 1)) :=
        mul_le_mul_of_nonneg_left h_div_ineq hk_fac_nn
      _ = (1 / 3 : ℝ) * ((k ! : ℝ) * Real.exp (-t) / 3 ^ (k + 1)) := by ring

  have h_piece3 :
      (k ! : ℝ) * Real.exp (2 * t) / R ^ k ≤
        (1 / 3 : ℝ) * ((k ! : ℝ) * Real.exp (-t) / 3 ^ (k + 1)) := by
    have h_exp_ineq : 9 * Real.exp (3 * t) ≤ (R / 3) ^ k := by
      have h_lhs : 9 * Real.exp (3 * t) = Real.exp (3 * t + 2 * Real.log 3) := by
        have h9 : (9 : ℝ) = Real.exp (2 * Real.log 3) := by
          rw [show (2 : ℝ) * Real.log 3 = ↑(2 : ℕ) * Real.log 3 by norm_num,
            Real.exp_nat_mul (Real.log 3) 2, Real.exp_log (by norm_num)]
          norm_num
        rw [h9, ← Real.exp_add]
        congr 1
        ring
      have h_rhs : (R / 3) ^ k = Real.exp ((k : ℝ) * Real.log (R / 3)) := by
        rw [← Real.rpow_natCast, Real.rpow_def_of_pos (by linarith), mul_comm]
      rw [h_lhs, h_rhs]
      refine Real.exp_le_exp.mpr ?_
      have h_log3_lt : Real.log 3 < 2 := log_three_lt_two
      linarith only [hk_log, ht9, h_log3_lt]
    have h_div_ineq : Real.exp (2 * t) / R ^ k ≤ (1 / 3 : ℝ) * Real.exp (-t) / 3 ^ (k + 1) := by
      rw [div_pow R 3 k, le_div_iff₀ (pow_pos (by norm_num : (0 : ℝ) < 3) k)] at h_exp_ineq
      have h_mul : 3 * 3 ^ (k + 1) * Real.exp (3 * t) ≤ R ^ k := by
        calc
          3 * 3 ^ (k + 1) * Real.exp (3 * t) = 9 * Real.exp (3 * t) * 3 ^ k := by
            rw [pow_succ]
            ring
          _ ≤ R ^ k := h_exp_ineq
      have h_exp3 : Real.exp (3 * t) * Real.exp (-t) = Real.exp (2 * t) := by
        rw [← Real.exp_add]
        ring_nf
      rw [div_le_div_iff₀ (pow_pos hR_pos k) h_three_kp1]
      calc
        Real.exp (2 * t) * 3 ^ (k + 1) = (Real.exp (3 * t) * Real.exp (-t)) * 3 ^ (k + 1) := by
          rw [h_exp3]
        _ = (1 / 3 : ℝ) * Real.exp (-t) * (3 * 3 ^ (k + 1) * Real.exp (3 * t)) := by ring
        _ ≤ (1 / 3 : ℝ) * Real.exp (-t) * R ^ k :=
          mul_le_mul_of_nonneg_left h_mul (by positivity)
    calc
      (k ! : ℝ) * Real.exp (2 * t) / R ^ k
          = (k ! : ℝ) * (Real.exp (2 * t) / R ^ k) := by ring
      _ ≤ (k ! : ℝ) * ((1 / 3 : ℝ) * Real.exp (-t) / 3 ^ (k + 1)) :=
        mul_le_mul_of_nonneg_left h_div_ineq hk_fac_nn
      _ = (1 / 3 : ℝ) * ((k ! : ℝ) * Real.exp (-t) / 3 ^ (k + 1)) := by ring

  have hG_lt_zero : ∫ v in Set.Ioi 0, G v < 0 := by
    rw [h_eq_split, hf5_val]
    linarith only [h_piece1, h_piece2, hf34_ub, h_piece3]
  linarith only [hG_int_nonneg, hG_lt_zero]

/--
**Polar Two-Scale Window Transfer (`New/Main.lean:eventually_primeError_le_rpow`):**
Eliminates the secondary scale `x₁` completely by combining the exact remainder identity
`rem = a * (thick * (R_N0 x - R_N0 x₁) + tops * R_1 x₁)` (`Data.remainder_eq`),
the `(⋆)` inequality `m * rem ≤ logB ^ 2 * budget`, and the polar window bound
`R_N0 x₁ - (tops / thick) * R_1 x₁ ≤ tail`.
-/
theorem polar_two_scale_window_transfer
    (R_N0 R_1 : ℝ → ℝ)
    {x x₁ ε m a tops thick phiN logB rem budget tail : ℝ}
    (hx : 1 ≤ x) (hε : 0 < ε)
    (hm : Real.sqrt x ≤ m) (ha : 0 < a) (hthick : 0 < thick)
    (htops : 0 ≤ tops) (hphi : 0 ≤ phiN)
    (hrem_eq : rem = a * (thick * (R_N0 x - R_N0 x₁) + tops * R_1 x₁))
    (hStar : m * rem ≤ logB ^ 2 * budget)
    (hWindow : R_N0 x₁ - (tops / thick) * R_1 x₁ ≤ tail)
    (hbudget : budget = phiN * tops * a * logB ^ 3)
    (htops_thick : tops / thick ≤ logB)
    (hlogB : logB = x ^ ε) :
    R_N0 x = m * rem / m / a / thick + (R_N0 x₁ - (tops / thick) * R_1 x₁) ∧
      R_N0 x ≤ phiN * x ^ (6 * ε - 1 / 2) + tail := by
  have hx_pos : 0 < x := lt_of_lt_of_le zero_lt_one hx
  have hm_pos : 0 < m := lt_of_lt_of_le (Real.sqrt_pos.mpr hx_pos) hm
  have h_id :
      R_N0 x = m * rem / m / a / thick + (R_N0 x₁ - (tops / thick) * R_1 x₁) := by
    rw [hrem_eq]
    field_simp [hm_pos.ne', ha.ne', hthick.ne']
    ring
  have h_div_star :
      m * rem / m / a / thick ≤ logB ^ 2 * budget / m / a / thick := by
    exact div_le_div_of_nonneg_right
      (div_le_div_of_nonneg_right (div_le_div_of_nonneg_right hStar hm_pos.le) ha.le)
      hthick.le
  have h_chain :=
    chain_length_sqrt_x_saving hx hε hm ha hthick htops hphi rfl htops_thick hlogB
  have h_budget_eq : logB ^ 2 * budget / m / a / thick =
      logB ^ 2 * (phiN * tops * a * logB ^ 3) / m / a / thick := by
    rw [hbudget]
  refine ⟨h_id, ?_⟩
  rw [h_id]
  linarith [h_div_star, h_budget_eq, h_chain, hWindow]

end PolarWindowTransfer

/-! ### Part 4: Nonnegative-Density Landau Convergence & Dirichlet-Pole Comparison -/

section LandauDirichletConvergence

/--
**Explicit Laplace Comparison Integral:**
For every real `C`, `β < σ`, the one-sided barrier `C * exp ((β - 1) * v)` has convergent
real-axis Laplace transform on `σ > β` with exact simple pole `C / (σ - β)` at `σ = β`.
-/
theorem laplace_barrier_integrable_and_eq (C : ℝ) {β σ : ℝ} (hβσ : β < σ) :
    IntegrableOn (fun v : ℝ => C * Real.exp ((β - 1) * v) * Real.exp ((1 - σ) * v)) (Set.Ioi 0) ∧
      ∫ v in Set.Ioi 0, C * Real.exp ((β - 1) * v) * Real.exp ((1 - σ) * v) = C / (σ - β) := by
  have hneg : β - σ < 0 := by linarith
  have heq :
      (fun v : ℝ => C * Real.exp ((β - 1) * v) * Real.exp ((1 - σ) * v)) =
        fun v : ℝ => C * Real.exp ((β - σ) * v) := by
    ext v
    rw [mul_assoc, ← Real.exp_add]
    congr 2
    ring
  rw [heq]
  have hint : IntegrableOn (fun v : ℝ => C * Real.exp ((β - σ) * v)) (Set.Ioi 0) :=
    (integrableOn_exp_mul_Ioi hneg 0).const_mul C
  have hval : ∫ v in Set.Ioi 0, C * Real.exp ((β - σ) * v) = C / (σ - β) := by
    rw [MeasureTheory.integral_const_mul, integral_exp_mul_Ioi hneg 0, mul_zero, Real.exp_zero]
    have hne : β - σ ≠ 0 := hneg.ne
    field_simp [hne]
    ring
  exact ⟨hint, hval⟩

/--
**Explicit Mellin Comparison Integral:**
In multiplicative coordinates `x ∈ (1, ∞)`, the barrier `C * x ^ (β - 1)` has convergent
Mellin transform `∫ x in Ioi 1, C * x ^ (β - 1) * x ^ (-σ) = C / (σ - β)` for `σ > β`.
-/
theorem mellin_barrier_integrable_and_eq (C : ℝ) {β σ : ℝ} (hβσ : β < σ) :
    IntegrableOn (fun x : ℝ => C * x ^ (β - 1) * x ^ (-σ)) (Set.Ioi 1) ∧
      ∫ x in Set.Ioi 1, C * x ^ (β - 1) * x ^ (-σ) = C / (σ - β) := by
  have hlt : β - σ - 1 < -1 := by linarith
  have heq_on :
      Set.EqOn (fun x : ℝ => C * x ^ (β - 1) * x ^ (-σ))
        (fun x : ℝ => C * x ^ (β - σ - 1)) (Set.Ioi (1 : ℝ)) := by
    intro x hx
    have hx_pos : 0 < x := zero_lt_one.trans hx
    dsimp only
    rw [mul_assoc, ← Real.rpow_add hx_pos]
    congr 2
    ring
  have hint_base : IntegrableOn (fun x : ℝ => C * x ^ (β - σ - 1)) (Set.Ioi 1) :=
    (integrableOn_Ioi_rpow_of_lt hlt zero_lt_one).const_mul C
  have hint : IntegrableOn (fun x : ℝ => C * x ^ (β - 1) * x ^ (-σ)) (Set.Ioi 1) :=
    hint_base.congr_fun heq_on.symm measurableSet_Ioi
  have hval : ∫ x in Set.Ioi 1, C * x ^ (β - 1) * x ^ (-σ) = C / (σ - β) := by
    rw [setIntegral_congr_fun measurableSet_Ioi heq_on, MeasureTheory.integral_const_mul,
      integral_Ioi_rpow_of_lt hlt zero_lt_one, Real.one_rpow]
    have hne : β - σ - 1 + 1 ≠ 0 := by linarith
    field_simp [hne]
    ring
  exact ⟨hint, hval⟩

/--
**Complex Laplace Comparison Integral:**
For `s : ℂ` with `β < s.re`, the barrier `C * exp (((β - 1) + (1 - s)) * v)` is integrable
on `(0, ∞)` with value `C / (s - β)`.
-/
theorem complex_laplace_barrier_integrable_and_eq (C : ℝ) {β : ℝ} {s : ℂ} (hβs : β < s.re) :
    IntegrableOn (fun v : ℝ => (C : ℂ) * Complex.exp (((β : ℂ) - s) * (v : ℂ))) (Set.Ioi (0 : ℝ)) ∧
      ∫ v : ℝ in Set.Ioi (0 : ℝ), (C : ℂ) * Complex.exp (((β : ℂ) - s) * (v : ℂ)) =
        (C : ℂ) / (s - (β : ℂ)) := by
  have hneg : ((β : ℂ) - s).re < 0 := by
    simp only [Complex.sub_re, Complex.ofReal_re]
    linarith
  have hint :
      IntegrableOn (fun v : ℝ => (C : ℂ) * Complex.exp (((β : ℂ) - s) * (v : ℂ))) (Set.Ioi (0 : ℝ)) :=
    (integrableOn_exp_mul_complex_Ioi hneg 0).const_mul (C : ℂ)
  have hval :
      ∫ v : ℝ in Set.Ioi (0 : ℝ), (C : ℂ) * Complex.exp (((β : ℂ) - s) * (v : ℂ)) =
        (C : ℂ) / (s - (β : ℂ)) := by
    rw [MeasureTheory.integral_const_mul, integral_exp_mul_complex_Ioi hneg 0, Complex.ofReal_zero,
      mul_zero, Complex.exp_zero]
    have hne1 : (β : ℂ) - s ≠ 0 := by
      intro h0
      have hre := congrArg Complex.re h0
      simp at hre
      linarith
    have hne2 : s - (β : ℂ) ≠ 0 := by
      intro h0
      apply hne1
      rw [← neg_sub s (β : ℂ), h0, neg_zero]
    field_simp [hne1, hne2]
    ring
  exact ⟨hint, hval⟩

/--
**Landau Nonnegative-Density Real-Axis Convergence via Anchor Taylor Moments:**
If `g(v) ≥ 0` on `(0, ∞)` is measurable and at an anchor `s₀ ≥ σ` its moments
`v^k * exp((1 - s₀) * v) * g(v)` are integrable on `(0, ∞)` with summable Taylor series
at step `s₀ - σ`, then `g(v) * exp((1 - σ) * v)` is `IntegrableOn (Set.Ioi 0)` and its
integral equals the Taylor sum (proved via `lintegral_tsum` / Monotone Convergence).
Moreover, the same holds for all `σ' ≥ σ` (covering `σ' > s₀` by exponential monotonicity).
-/
theorem landau_nonneg_laplace_converges_of_taylor_moments
    (g : ℝ → ℝ)
    (hg_meas : AEStronglyMeasurable g (volume.restrict (Set.Ioi 0)))
    (hg_nn : ∀ v ∈ Set.Ioi (0 : ℝ), 0 ≤ g v)
    {σ s₀ : ℝ} (hσs : σ ≤ s₀)
    (hMoments : ∀ k : ℕ, IntegrableOn (fun v : ℝ => v ^ k * Real.exp ((1 - s₀) * v) * g v) (Set.Ioi 0))
    (hSeries :
      Summable (fun k : ℕ =>
        ((s₀ - σ) ^ k / (k ! : ℝ)) *
          ∫ v in Set.Ioi 0, v ^ k * Real.exp ((1 - s₀) * v) * g v)) :
    IntegrableOn (fun v : ℝ => g v * Real.exp ((1 - σ) * v)) (Set.Ioi 0) ∧
      ∫ v in Set.Ioi 0, g v * Real.exp ((1 - σ) * v) =
        ∑' k : ℕ,
          ((s₀ - σ) ^ k / (k ! : ℝ)) *
            ∫ v in Set.Ioi 0, v ^ k * Real.exp ((1 - s₀) * v) * g v := by
  let μ : Measure ℝ := volume.restrict (Set.Ioi 0)
  have hσs_nn : 0 ≤ s₀ - σ := sub_nonneg.mpr hσs
  let T : ℕ → ℝ → ℝ :=
    fun k v => ((s₀ - σ) ^ k / (k ! : ℝ)) * (v ^ k * Real.exp ((1 - s₀) * v) * g v)
  have hT_int : ∀ k : ℕ, Integrable (T k) μ := fun k =>
    (hMoments k).const_mul ((s₀ - σ) ^ k / (k ! : ℝ))
  have hT_nn : ∀ k : ℕ, ∀ v ∈ Set.Ioi (0 : ℝ), 0 ≤ T k v := by
    intro k v hv
    dsimp [T]
    have hv0 : 0 ≤ v := le_of_lt hv
    have hgv : 0 ≤ g v := hg_nn v hv
    positivity
  have hT_nn_ae : ∀ k : ℕ, 0 ≤ᵐ[μ] T k := by
    intro k
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with v hv
    exact hT_nn k v hv
  have h_prod_nn_ae : 0 ≤ᵐ[μ] fun v : ℝ => g v * Real.exp ((1 - σ) * v) := by
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with v hv
    exact mul_nonneg (hg_nn v hv) (Real.exp_pos _).le
  have h_exp_series : ∀ v : ℝ,
      Real.exp ((s₀ - σ) * v) = ∑' k : ℕ, ((s₀ - σ) * v) ^ k / (k ! : ℝ) := by
    intro v
    rw [Real.exp_eq_exp_ℝ]
    exact congrFun (NormedSpace.exp_eq_tsum_div (𝔸 := ℝ)) ((s₀ - σ) * v)
  have h_pt_eq :
      ∀ v ∈ Set.Ioi (0 : ℝ),
        ENNReal.ofReal (g v * Real.exp ((1 - σ) * v)) = ∑' k : ℕ, ENNReal.ofReal (T k v) := by
    intro v hv
    have h_summ : Summable (fun k : ℕ => T k v) := by
      have h_eq : (fun k : ℕ => T k v) =
          fun k : ℕ => (((s₀ - σ) * v) ^ k / (k ! : ℝ)) * (Real.exp ((1 - s₀) * v) * g v) := by
        ext k
        dsimp [T]
        rw [mul_pow]
        ring
      rw [h_eq]
      exact (Real.summable_pow_div_factorial ((s₀ - σ) * v)).mul_right _
    have h_sum_val : g v * Real.exp ((1 - σ) * v) = ∑' k : ℕ, T k v := by
      have h_exp_split :
          g v * Real.exp ((1 - σ) * v) =
            Real.exp ((s₀ - σ) * v) * (Real.exp ((1 - s₀) * v) * g v) := by
        symm
        rw [← mul_assoc, ← Real.exp_add, mul_comm _ (g v)]
        congr 2
        ring
      calc
        g v * Real.exp ((1 - σ) * v)
            = Real.exp ((s₀ - σ) * v) * (Real.exp ((1 - s₀) * v) * g v) := h_exp_split
        _ = (∑' k : ℕ, ((s₀ - σ) * v) ^ k / (k ! : ℝ)) * (Real.exp ((1 - s₀) * v) * g v) := by
              rw [h_exp_series v]
        _ = ∑' k : ℕ, (((s₀ - σ) * v) ^ k / (k ! : ℝ)) * (Real.exp ((1 - s₀) * v) * g v) :=
              tsum_mul_right.symm
        _ = ∑' k : ℕ, T k v := by
              refine tsum_congr fun k => ?_
              dsimp [T]
              rw [mul_pow]
              ring
    rw [h_sum_val]
    exact ENNReal.ofReal_tsum_of_nonneg (fun k => hT_nn k v hv) h_summ
  have h_lint_eq :
      ∫⁻ v, ENNReal.ofReal (g v * Real.exp ((1 - σ) * v)) ∂μ =
        ENNReal.ofReal
          (∑' k : ℕ,
            ((s₀ - σ) ^ k / (k ! : ℝ)) *
              ∫ v in Set.Ioi 0, v ^ k * Real.exp ((1 - s₀) * v) * g v) := by
    have h_ae :
        (fun v : ℝ => ENNReal.ofReal (g v * Real.exp ((1 - σ) * v))) =ᵐ[μ]
          fun v : ℝ => ∑' k : ℕ, ENNReal.ofReal (T k v) := by
      filter_upwards [ae_restrict_mem measurableSet_Ioi] with v hv
      exact h_pt_eq v hv
    have h_aem : ∀ k : ℕ, AEMeasurable (fun v : ℝ => ENNReal.ofReal (T k v)) μ := fun k =>
      ENNReal.measurable_ofReal.comp_aemeasurable (hT_int k).aestronglyMeasurable.aemeasurable
    have h_term_int :
        ∀ k : ℕ,
          ∫⁻ v, ENNReal.ofReal (T k v) ∂μ =
            ENNReal.ofReal
              (((s₀ - σ) ^ k / (k ! : ℝ)) *
                ∫ v in Set.Ioi 0, v ^ k * Real.exp ((1 - s₀) * v) * g v) := by
      intro k
      rw [← ofReal_integral_eq_lintegral_ofReal (hT_int k) (hT_nn_ae k)]
      dsimp [T]
      rw [MeasureTheory.integral_const_mul]
    have h_term_nn :
        ∀ k : ℕ,
          0 ≤
            ((s₀ - σ) ^ k / (k ! : ℝ)) *
              ∫ v in Set.Ioi 0, v ^ k * Real.exp ((1 - s₀) * v) * g v := by
      intro k
      have h_int_nn : 0 ≤ ∫ v in Set.Ioi 0, v ^ k * Real.exp ((1 - s₀) * v) * g v := by
        refine setIntegral_nonneg measurableSet_Ioi fun v hv => ?_
        have hv0 : 0 ≤ v := le_of_lt hv
        have hgv : 0 ≤ g v := hg_nn v hv
        positivity
      exact mul_nonneg (div_nonneg (pow_nonneg hσs_nn k) (Nat.cast_nonneg _)) h_int_nn
    calc
      ∫⁻ v, ENNReal.ofReal (g v * Real.exp ((1 - σ) * v)) ∂μ
          = ∫⁻ v, ∑' k : ℕ, ENNReal.ofReal (T k v) ∂μ := lintegral_congr_ae h_ae
      _ = ∑' k : ℕ, ∫⁻ v, ENNReal.ofReal (T k v) ∂μ := lintegral_tsum h_aem
      _ = ∑' k : ℕ,
            ENNReal.ofReal
              (((s₀ - σ) ^ k / (k ! : ℝ)) *
                ∫ v in Set.Ioi 0, v ^ k * Real.exp ((1 - s₀) * v) * g v) :=
            tsum_congr h_term_int
      _ = ENNReal.ofReal
            (∑' k : ℕ,
              ((s₀ - σ) ^ k / (k ! : ℝ)) *
                ∫ v in Set.Ioi 0, v ^ k * Real.exp ((1 - s₀) * v) * g v) :=
            (ENNReal.ofReal_tsum_of_nonneg h_term_nn hSeries).symm
  have h_fin : HasFiniteIntegral (fun v : ℝ => g v * Real.exp ((1 - σ) * v)) μ := by
    rw [hasFiniteIntegral_iff_ofReal h_prod_nn_ae, h_lint_eq]
    exact ENNReal.ofReal_lt_top
  have h_meas : AEStronglyMeasurable (fun v : ℝ => g v * Real.exp ((1 - σ) * v)) μ :=
    hg_meas.mul (Continuous.aestronglyMeasurable (by fun_prop))
  have h_int : IntegrableOn (fun v : ℝ => g v * Real.exp ((1 - σ) * v)) (Set.Ioi 0) :=
    ⟨h_meas, h_fin⟩
  have h_val :
      ∫ v in Set.Ioi 0, g v * Real.exp ((1 - σ) * v) =
        ∑' k : ℕ,
          ((s₀ - σ) ^ k / (k ! : ℝ)) *
            ∫ v in Set.Ioi 0, v ^ k * Real.exp ((1 - s₀) * v) * g v := by
    have h_lhs_nn : 0 ≤ ∫ v in Set.Ioi 0, g v * Real.exp ((1 - σ) * v) :=
      setIntegral_nonneg measurableSet_Ioi fun v hv => mul_nonneg (hg_nn v hv) (Real.exp_pos _).le
    have h_rhs_nn :
        0 ≤
          ∑' k : ℕ,
            ((s₀ - σ) ^ k / (k ! : ℝ)) *
              ∫ v in Set.Ioi 0, v ^ k * Real.exp ((1 - s₀) * v) * g v := by
      refine tsum_nonneg fun k => ?_
      have h_int_nn : 0 ≤ ∫ v in Set.Ioi 0, v ^ k * Real.exp ((1 - s₀) * v) * g v := by
        refine setIntegral_nonneg measurableSet_Ioi fun v hv => ?_
        have hv0 : 0 ≤ v := le_of_lt hv
        have hgv : 0 ≤ g v := hg_nn v hv
        positivity
      exact mul_nonneg (div_nonneg (pow_nonneg hσs_nn k) (Nat.cast_nonneg _)) h_int_nn
    have h_ofReal :
        ENNReal.ofReal (∫ v in Set.Ioi 0, g v * Real.exp ((1 - σ) * v)) =
          ENNReal.ofReal
            (∑' k : ℕ,
              ((s₀ - σ) ^ k / (k ! : ℝ)) *
                ∫ v in Set.Ioi 0, v ^ k * Real.exp ((1 - s₀) * v) * g v) := by
      rw [ofReal_integral_eq_lintegral_ofReal h_int h_prod_nn_ae, h_lint_eq]
    exact (ENNReal.ofReal_eq_ofReal_iff h_lhs_nn h_rhs_nn).mp h_ofReal
  exact ⟨h_int, h_val⟩

/--
**Explicit Dirichlet-Pole Residue Exclusion (`OneSidedCriterion.lean`):**
If `Φ : ℝ → ℝ` satisfies the one-sided barrier bound `Φ σ ≤ C / (σ - β)` for all `σ > σ₀`
(where `β < σ₀`) and exhibits a real pole-comparison limit `(σ - σ₀) * Φ σ → r₀` as `σ → σ₀⁺`
with nonnegative Dirichlet-zero residue `0 ≤ r₀`, then necessarily `r₀ = 0`.
-/
theorem dirichlet_pole_residue_exclusion
    (Φ : ℝ → ℝ) {C β σ₀ r₀ : ℝ}
    (hβσ : β < σ₀)
    (hΦ_ub : ∀ σ : ℝ, σ₀ < σ → Φ σ ≤ C / (σ - β))
    (hr₀_nn : 0 ≤ r₀)
    (hPole : Tendsto (fun σ : ℝ => (σ - σ₀) * Φ σ) (𝓝[>] σ₀) (𝓝 r₀)) :
    r₀ = 0 := by
  by_contra hr₀_ne
  have hr₀_pos : 0 < r₀ := lt_of_le_of_ne hr₀_nn (Ne.symm hr₀_ne)
  obtain ⟨u, hu, hsub⟩ :=
    mem_nhdsGT_iff_exists_Ioo_subset.mp (hPole.eventually (Ioi_mem_nhds (by linarith : r₀ / 2 < r₀)))
  have hu_pos : 0 < u - σ₀ := sub_pos.mpr hu
  have hden_pos : 0 < σ₀ - β := sub_pos.mpr hβσ
  set M : ℝ := |C| / (σ₀ - β) + 1
  have hM_pos : 0 < M := by positivity
  set ε : ℝ := min ((u - σ₀) / 2) (r₀ / (2 * M))
  have hε_pos : 0 < ε := lt_min (half_pos hu_pos) (div_pos hr₀_pos (by positivity))
  have hε_lt_u : ε < u - σ₀ := lt_of_le_of_lt (min_le_left _ _) (by linarith)
  have hε_le_r : ε ≤ r₀ / (2 * M) := min_le_right _ _
  set σ : ℝ := σ₀ + ε
  have hσ_mem : σ ∈ Set.Ioo σ₀ u := ⟨by linarith, by linarith⟩
  have h_lb : r₀ / 2 < (σ - σ₀) * Φ σ := hsub hσ_mem
  have h_ub_phi : Φ σ ≤ M := by
    have h1 := hΦ_ub σ hσ_mem.1
    have h2 : C / (σ - β) ≤ |C| / (σ₀ - β) := by
      have h_cle : C ≤ |C| := le_abs_self C
      have h_inv : (σ - β)⁻¹ ≤ (σ₀ - β)⁻¹ := inv_anti₀ hden_pos (by linarith [hσ_mem.1])
      calc
        C / (σ - β) = C * (σ - β)⁻¹ := div_eq_mul_inv _ _
        _ ≤ |C| * (σ - β)⁻¹ := mul_le_mul_of_nonneg_right h_cle (inv_nonneg.mpr (by linarith))
        _ ≤ |C| * (σ₀ - β)⁻¹ := mul_le_mul_of_nonneg_left h_inv (abs_nonneg C)
        _ = |C| / (σ₀ - β) := (div_eq_mul_inv _ _).symm
    linarith
  have h_prod_ub : (σ - σ₀) * Φ σ ≤ r₀ / 2 := by
    have hσε : σ - σ₀ = ε := by ring
    rw [hσε]
    calc
      ε * Φ σ ≤ ε * M := mul_le_mul_of_nonneg_left h_ub_phi hε_pos.le
      _ ≤ (r₀ / (2 * M)) * M := mul_le_mul_of_nonneg_right hε_le_r hM_pos.le
      _ = r₀ / 2 := by field_simp [hM_pos.ne']
  linarith

/--
**Landau Nonnegative-Density Real-Axis & Complex Half-Plane Integral Convergence
(`OneSidedCriterion.lean`):**
Given a remainder function `R : ℝ → ℝ` satisfying the smoothed one-sided prime error bound
`R(x) ≤ C * x ^ (β - 1)` for `x > 1` (equivalently `R(e^v) ≤ C * e^{(β-1)v}` for `v > 0`)
and anchor-moment Taylor summability of the nonnegative defect `g(v) = C e^{(β-1)v} - R(e^v) ≥ 0`
on `(β, s₀]`, establishes:
1. Real-axis Laplace integral convergence `IntegrableOn (fun v => R (exp v) * exp ((1 - σ) * v)) (Ioi 0)`
   for every `σ > β`;
2. Real-axis Mellin integral convergence `IntegrableOn (fun x => R x * x ^ (-σ)) (Ioi 1)`
   for every `σ > β`;
3. Complex absolute convergence `IntegrableOn (fun v => (R (exp v) : ℂ) * Complex.exp ((1 - s) * v)) (Ioi 0)`
   throughout the half-plane `β < s.re`;
4. Explicit Dirichlet-pole upper bound `∫ x in Ioi 1, R x * x ^ (-σ) = ∫ v in Ioi 0, R (exp v) * exp ((1 - σ) * v) ≤ C / (σ - β)`.
-/
theorem landau_nonneg_dirichlet_integral_convergence
    (R : ℝ → ℝ) {C β s₀ : ℝ}
    (hR_meas : AEStronglyMeasurable (fun v : ℝ => R (Real.exp v)) (volume.restrict (Set.Ioi 0)))
    (hR_oneSided : ∀ x : ℝ, 1 < x → R x ≤ C * x ^ (β - 1))
    (hMoments : ∀ k : ℕ,
      IntegrableOn
        (fun v : ℝ => v ^ k * Real.exp ((1 - s₀) * v) * (C * Real.exp ((β - 1) * v) - R (Real.exp v)))
        (Set.Ioi 0))
    (hTaylor : ∀ σ : ℝ, β < σ → σ ≤ s₀ →
      Summable (fun k : ℕ =>
        ((s₀ - σ) ^ k / (k ! : ℝ)) *
          ∫ v in Set.Ioi 0,
            v ^ k * Real.exp ((1 - s₀) * v) * (C * Real.exp ((β - 1) * v) - R (Real.exp v)))) :
    (∀ σ : ℝ, β < σ →
      IntegrableOn (fun v : ℝ => R (Real.exp v) * Real.exp ((1 - σ) * v)) (Set.Ioi 0) ∧
        IntegrableOn (fun x : ℝ => R x * x ^ (-σ)) (Set.Ioi 1) ∧
        ∫ x in Set.Ioi 1, R x * x ^ (-σ) = ∫ v in Set.Ioi 0, R (Real.exp v) * Real.exp ((1 - σ) * v) ∧
        ∫ v in Set.Ioi 0, R (Real.exp v) * Real.exp ((1 - σ) * v) ≤ C / (σ - β)) ∧
    (∀ s : ℂ, β < s.re →
      IntegrableOn (fun v : ℝ => (R (Real.exp v) : ℂ) * Complex.exp ((1 - s) * (v : ℂ)))
        (Set.Ioi (0 : ℝ))) := by
  let g : ℝ → ℝ := fun v => C * Real.exp ((β - 1) * v) - R (Real.exp v)
  have hg_meas : AEStronglyMeasurable g (volume.restrict (Set.Ioi 0)) :=
    (Continuous.aestronglyMeasurable (by fun_prop)).sub hR_meas
  have hR_exp_ub : ∀ v ∈ Set.Ioi (0 : ℝ), R (Real.exp v) ≤ C * Real.exp ((β - 1) * v) := by
    intro v hv
    have hexp_gt : 1 < Real.exp v := Real.one_lt_exp_iff.mpr hv
    have h1 := hR_oneSided (Real.exp v) hexp_gt
    have hpow : (Real.exp v) ^ (β - 1) = Real.exp ((β - 1) * v) := by
      rw [Real.rpow_def_of_pos (Real.exp_pos v), Real.log_exp]
      ring_nf
    rwa [hpow] at h1
  have hg_nn : ∀ v ∈ Set.Ioi (0 : ℝ), 0 ≤ g v := fun v hv => sub_nonneg.mpr (hR_exp_ub v hv)
  have hg_conv : ∀ σ : ℝ, β < σ →
      IntegrableOn (fun v : ℝ => g v * Real.exp ((1 - σ) * v)) (Set.Ioi 0) := by
    intro σ hβσ
    rcases le_or_gt σ s₀ with hle | hgt
    · exact (landau_nonneg_laplace_converges_of_taylor_moments g hg_meas hg_nn hle
        hMoments (hTaylor σ hβσ hle)).1
    · have h0 : IntegrableOn (fun v : ℝ => g v * Real.exp ((1 - s₀) * v)) (Set.Ioi 0) := by
        have h_eq : (fun v : ℝ => g v * Real.exp ((1 - s₀) * v)) =
            fun v : ℝ => v ^ 0 * Real.exp ((1 - s₀) * v) * g v := by
          ext v
          rw [pow_zero, one_mul, mul_comm]
        rw [h_eq]
        exact hMoments 0
      refine h0.mono' (hg_meas.mul (Continuous.aestronglyMeasurable (by fun_prop))) ?_
      filter_upwards [ae_restrict_mem measurableSet_Ioi] with v hv
      have hv_pos : 0 < v := hv
      have h_nn : 0 ≤ g v * Real.exp ((1 - σ) * v) := mul_nonneg (hg_nn v hv) (Real.exp_pos _).le
      rw [Real.norm_of_nonneg h_nn]
      refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (hg_nn v hv)
      exact mul_le_mul_of_nonneg_right (by linarith) hv_pos.le
  have h_real : ∀ σ : ℝ, β < σ →
      IntegrableOn (fun v : ℝ => R (Real.exp v) * Real.exp ((1 - σ) * v)) (Set.Ioi 0) ∧
        IntegrableOn (fun x : ℝ => R x * x ^ (-σ)) (Set.Ioi 1) ∧
        ∫ x in Set.Ioi 1, R x * x ^ (-σ) = ∫ v in Set.Ioi 0, R (Real.exp v) * Real.exp ((1 - σ) * v) ∧
        ∫ v in Set.Ioi 0, R (Real.exp v) * Real.exp ((1 - σ) * v) ≤ C / (σ - β) := by
    intro σ hβσ
    obtain ⟨hbar_int, hbar_val⟩ := laplace_barrier_integrable_and_eq C hβσ
    have hg_int := hg_conv σ hβσ
    have hR_eq :
        (fun v : ℝ => R (Real.exp v) * Real.exp ((1 - σ) * v)) =
          fun v : ℝ =>
            C * Real.exp ((β - 1) * v) * Real.exp ((1 - σ) * v) - g v * Real.exp ((1 - σ) * v) := by
      ext v
      dsimp [g]
      ring
    have hR_lap_int :
        IntegrableOn (fun v : ℝ => R (Real.exp v) * Real.exp ((1 - σ) * v)) (Set.Ioi 0) := by
      rw [hR_eq]
      exact hbar_int.sub hg_int
    have h_exp_sub :
        (fun v : ℝ => Real.exp v • (R (Real.exp v) * (Real.exp v) ^ (-σ))) =
          fun v : ℝ => R (Real.exp v) * Real.exp ((1 - σ) * v) := by
      ext v
      rw [smul_eq_mul, Real.rpow_def_of_pos (Real.exp_pos v), Real.log_exp]
      calc
        Real.exp v * (R (Real.exp v) * Real.exp (v * -σ))
            = R (Real.exp v) * (Real.exp v * Real.exp (v * -σ)) := by ring
        _ = R (Real.exp v) * Real.exp (v + v * -σ) := by rw [← Real.exp_add]
        _ = R (Real.exp v) * Real.exp ((1 - σ) * v) := by congr 2; ring
    have hR_mel_int : IntegrableOn (fun x : ℝ => R x * x ^ (-σ)) (Set.Ioi 1) := by
      have h_iff := integrableOn_comp_exp_Ioi (fun x : ℝ => R x * x ^ (-σ)) 0
      rw [Real.exp_zero, h_exp_sub] at h_iff
      exact h_iff.mp hR_lap_int
    have hR_mel_eq :
        ∫ x in Set.Ioi 1, R x * x ^ (-σ) =
          ∫ v in Set.Ioi 0, R (Real.exp v) * Real.exp ((1 - σ) * v) := by
      have h := integral_comp_exp_Ioi (fun x : ℝ => R x * x ^ (-σ)) 0
      rw [Real.exp_zero, h_exp_sub] at h
      exact h.symm
    have hR_ub_int : ∫ v in Set.Ioi 0, R (Real.exp v) * Real.exp ((1 - σ) * v) ≤ C / (σ - β) := by
      rw [← hbar_val]
      refine setIntegral_mono_on hR_lap_int hbar_int measurableSet_Ioi fun v hv => ?_
      exact mul_le_mul_of_nonneg_right (hR_exp_ub v hv) (Real.exp_pos _).le
    exact ⟨hR_lap_int, hR_mel_int, hR_mel_eq, hR_ub_int⟩
  refine ⟨h_real, ?_⟩
  intro s hβs
  obtain ⟨hbar_abs_int, _⟩ := laplace_barrier_integrable_and_eq (|C|) hβs
  have hg_int := hg_conv s.re hβs
  have h_dom_int :
      IntegrableOn
        (fun v : ℝ =>
          |C| * Real.exp ((β - 1) * v) * Real.exp ((1 - s.re) * v) +
            g v * Real.exp ((1 - s.re) * v))
        (Set.Ioi 0) :=
    hbar_abs_int.add hg_int
  have hc_meas :
      AEStronglyMeasurable (fun v : ℝ => (R (Real.exp v) : ℂ) * Complex.exp ((1 - s) * (v : ℂ)))
        (volume.restrict (Set.Ioi (0 : ℝ))) :=
    (Complex.continuous_ofReal.comp_aestronglyMeasurable hR_meas).mul
      (Continuous.aestronglyMeasurable (by fun_prop))
  refine h_dom_int.mono' hc_meas ?_
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with v hv
  have h_exp_norm : ‖Complex.exp ((1 - s) * (v : ℂ))‖ = Real.exp ((1 - s.re) * v) := by
    rw [Complex.norm_exp]
    congr 1
    simp [Complex.mul_re]
  have h_R_abs : |R (Real.exp v)| ≤ |C| * Real.exp ((β - 1) * v) + g v := by
    have h_eq_R : R (Real.exp v) = C * Real.exp ((β - 1) * v) - g v := by
      dsimp [g]
      ring
    rw [h_eq_R]
    calc
      |C * Real.exp ((β - 1) * v) - g v|
          ≤ |C * Real.exp ((β - 1) * v)| + |g v| := abs_sub _ _
      _ = |C| * Real.exp ((β - 1) * v) + g v := by
            rw [abs_mul, abs_of_pos (Real.exp_pos _), abs_of_nonneg (hg_nn v hv)]
  rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, h_exp_norm]
  calc
    |R (Real.exp v)| * Real.exp ((1 - s.re) * v)
        ≤ (|C| * Real.exp ((β - 1) * v) + g v) * Real.exp ((1 - s.re) * v) :=
          mul_le_mul_of_nonneg_right h_R_abs (Real.exp_pos _).le
    _ = |C| * Real.exp ((β - 1) * v) * Real.exp ((1 - s.re) * v) + g v * Real.exp ((1 - s.re) * v) := by
          ring

end LandauDirichletConvergence

/-! ### Part 5: End-to-End Endgame Spine Assembly -/

section EndgameSpineAssembly

/--
**Complete Endgame Blueprint Spine (`New/Main.lean` + `OneSidedCriterion.lean`):**
Composes all four links unconditionally without any reference to target conjectures:
1. Arakelov covolume star cancellation (`(⋆)` bound `m * rem ≤ logB ^ 2 * budget`),
2. Chain-length `√x` saving + polar two-scale window transfer (`R_N0 x ≤ x ^ (8 * ε - 1 / 2)`),
3. Real-axis and complex half-plane Landau integral convergence on `Re s > β` with
   explicit Dirichlet-pole bound `≤ C / (σ - β)`.
-/
theorem alpoge_endgame_zero_free_spine
    (R_N0 R_1 : ℝ → ℝ)
    {d n m b x x₁ ε a tops thick phiN logB h_main rem V δ C β s₀ : ℝ}
    (hd : 0 < d) (hb : 0 < b) (hx : 1 ≤ x) (hε : 0 < ε)
    (hnd : n ≤ d)
    (h_gap : d - n ≤ 4 / b ^ 2 * d)
    (hm : Real.sqrt x ≤ m) (ha : 0 < a) (hthick : 0 < thick)
    (htops : 0 ≤ tops) (hphi : 0 ≤ phiN)
    (hbudget_pos : 0 ≤ phiN * tops * a * logB ^ 3)
    (hV : V ≤ n * (h_main - m * rem + logB * (phiN * tops * a * logB ^ 3)))
    (hCrude : -(h_main - m * rem + logB * (phiN * tops * a * logB ^ 3)) ≤ b ^ 2 * x ^ 99)
    (hIndex : δ ≤ 5 * d * Real.log (1 + b ^ 2) * (phiN * tops * a * logB ^ 3))
    (hThmC : d * (h_main - 3 * (logB * (phiN * tops * a * logB ^ 3))) ≤ V + 2 * δ)
    (hLogDom :
      4 * (logB * (phiN * tops * a * logB ^ 3)) + 4 * x ^ 99 +
          10 * Real.log (1 + b ^ 2) * (phiN * tops * a * logB ^ 3) ≤
        logB ^ 2 * (phiN * tops * a * logB ^ 3))
    (hrem_eq : rem = a * (thick * (R_N0 x - R_N0 x₁) + tops * R_1 x₁))
    (hWindow : R_N0 x₁ - (tops / thick) * R_1 x₁ ≤ x ^ (-((10 : ℝ) ^ 6)))
    (htops_thick : tops / thick ≤ logB)
    (hlogB : logB = x ^ ε)
    (hphi_absorb : phiN + 1 ≤ x ^ (2 * ε))
    (hR_meas : AEStronglyMeasurable (fun v : ℝ => R_N0 (Real.exp v)) (volume.restrict (Set.Ioi 0)))
    (hR_oneSided : ∀ y : ℝ, 1 < y → R_N0 y ≤ C * y ^ (β - 1))
    (hMoments : ∀ k : ℕ,
      IntegrableOn
        (fun v : ℝ =>
          v ^ k * Real.exp ((1 - s₀) * v) * (C * Real.exp ((β - 1) * v) - R_N0 (Real.exp v)))
        (Set.Ioi 0))
    (hTaylor : ∀ σ : ℝ, β < σ → σ ≤ s₀ →
      Summable (fun k : ℕ =>
        ((s₀ - σ) ^ k / (k ! : ℝ)) *
          ∫ v in Set.Ioi 0,
            v ^ k * Real.exp ((1 - s₀) * v) * (C * Real.exp ((β - 1) * v) - R_N0 (Real.exp v)))) :
    m * rem ≤ logB ^ 2 * (phiN * tops * a * logB ^ 3) ∧
      R_N0 x ≤ x ^ (8 * ε - 1 / 2) ∧
      (∀ σ : ℝ, β < σ →
        IntegrableOn (fun y : ℝ => R_N0 y * y ^ (-σ)) (Set.Ioi 1) ∧
          ∫ y in Set.Ioi 1, R_N0 y * y ^ (-σ) ≤ C / (σ - β)) ∧
      (∀ s : ℂ, β < s.re →
        IntegrableOn (fun v : ℝ => (R_N0 (Real.exp v) : ℂ) * Complex.exp ((1 - s) * (v : ℂ)))
          (Set.Ioi (0 : ℝ))) := by
  have _ := hbudget_pos
  have hx0 : 0 ≤ x := zero_le_one.trans hx
  have hStar : m * rem ≤ logB ^ 2 * (phiN * tops * a * logB ^ 3) :=
    star_inequality_of_budget_dom hd hb hx0 hnd h_gap hV hCrude hIndex hThmC hLogDom
  have hTransfer :=
    polar_two_scale_window_transfer R_N0 R_1 hx hε hm ha hthick htops hphi hrem_eq hStar hWindow
      rfl htops_thick hlogB
  have hSaving :=
    chain_length_sqrt_x_saving_with_tail hx hε hm ha hthick htops hphi rfl htops_thick hlogB
      hphi_absorb
  have hm_pos : 0 < m := lt_of_lt_of_le (Real.sqrt_pos.mpr (lt_of_lt_of_le zero_lt_one hx)) hm
  have h_RN0_bound : R_N0 x ≤ x ^ (8 * ε - 1 / 2) := by
    have h_div_star :
        m * rem / m / a / thick ≤
          logB ^ 2 * (phiN * tops * a * logB ^ 3) / m / a / thick :=
      div_le_div_of_nonneg_right
        (div_le_div_of_nonneg_right (div_le_div_of_nonneg_right hStar hm_pos.le) ha.le)
        hthick.le
    linarith [hTransfer.1, h_div_star, hWindow, hSaving]
  obtain ⟨hLandauReal, hLandauC⟩ :=
    landau_nonneg_dirichlet_integral_convergence R_N0 hR_meas hR_oneSided hMoments hTaylor
  refine ⟨hStar, h_RN0_bound, ?_, hLandauC⟩
  intro σ hβσ
  obtain ⟨_, hMel, hEq, hUb⟩ := hLandauReal σ hβσ
  exact ⟨hMel, hEq.trans_le hUb⟩

end EndgameSpineAssembly

end HilbertPolya.AlpogeEndgameBlueprint
