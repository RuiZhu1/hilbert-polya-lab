import HilbertPolya.VonMangoldtLimit
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Asymptotics.Defs

/-!
# Fixed-`a` Parity-Reflection & First-Order Prime-Comb Expansion (`ParityCombExpansion.lean`)

Strictly unconditional (zero assumption on zeta/L zeros, NEVER importing conjecture statements)
formal verification of the fixed-`a` operator asymptotic expansion as `ω → 0⁺`:

  `H_{ω,a} = R_L + 2 ω K_1 + O(ω²)`

together with the forced parity-block definiteness `K_{++} ≤ 0 ≤ K_{--}` implied by `‖H_{ω,a}‖ ≤ 1`.

## Main Results (14 Theorems)
1. **Quadratic-Order Arithmetic Emergence of `Λ(n)`:**
   - `cOmega_one`: Exact `c_ω(1) = 1` unit weight generating the identity/parity term `R_L`.
   - `cOmega_prime_eq_two_sinh`: Exact `c_ω(p) = 2 * sinh(ω * log p)` identity for primes.
   - `abs_one_sub_exp_neg_sub_le_sq` & `abs_exp_sub_one_sub_le_of_le`: Explicit quadratic Taylor error bounds.
   - `cOmega_sub_two_omega_vonMangoldt_O_omega_sq`: For every `n ≥ 2`, `|c_ω(n) - 2 ω Λ(n)| ≤ C_n ω²` on `[0, 1]`.
2. **Exact Integration-by-Parts Matrix-Element Reduction:**
   - `ibp_hankel_entry_decomp`: Converts `∫₀^{2L} κ(s) C_{jk}(s) ds` to `-∫₀^{2L} K^{⟨1⟩}(s) C'_{jk}(s) ds`.
   - `ibp_zero_order_eq_parity_reflection`: Proves the zeroth-order term equals `[R_L]_{jk} = (-1)^k δ_{jk}`.
   - `ibp_matrix_element_parity_comb_O_omega_sq`: Proves `|H_{ω,a,jk} - ([R_L]_{jk} + 2 ω [K_1]_{jk})| ≤ C ω²`.
3. **Finite-Dimensional Galerkin Asymptotics, Pointwise Quadratic-Form Definiteness, and Infinite-Dimensional Calkin Obstruction:**
   - `parity_involution_projections_split` & `operator_parity_comb_expansion_limits`: Splits `R_L = P_+ - P_-`, proves `H_ω - R_L - 2ω K_1 =O[𝓝[>] 0] (fun ω => ω²)`, `H_ω → R_L`, and `(2ω)⁻¹ (H_ω - R_L) → K_1` on any fixed finite-dimensional `R_L`-invariant Galerkin subspace `E_M`.
   - `parity_comb_blocks_definite_of_contraction`: Contraction `‖H_ω‖ ≤ 1` forces `K_{++} ≤ 0 ≤ K_{--}` from uniform finite-dimensional bounds.
   - `quadratic_form_parity_comb_blocks_definite`: Derives `K_{++} ≤ 0 ≤ K_{--}` on any parity vector `v` from the pointwise quadratic-form remainder `O_v(ω²)` alone (valid on dense `H^1` cores without false uniform operator-norm assumptions).
   - `involution_sub_compact_mode_opNorm_lower_bound` & `no_uniform_opNorm_quadratic_expansion_of_compact_modes`: Formalizes the infinite-dimensional Calkin/high-frequency obstruction showing `1 - 2ω ‖K_1‖ ≤ ‖H_ω - (R_L + 2ω K_1)‖`, ruling out uniform operator-norm `O(ω²)` convergence whenever `H_ω(u_m) → 0` on unit modes `‖R_L u_m‖ = 1`.
-/

set_option autoImplicit false

namespace HilbertPolya.ParityCombExpansion

open Real Filter Topology Asymptotics
open scoped ArithmeticFunction InnerProductSpace

/-! ### Part 1: Quadratic-Order Arithmetic Emergence `|c_ω(n) - 2ω Λ(n)| ≤ C_n ω²` -/

section ArithmeticCombOrder

/-- At `n = 1`, the empty prime product yields `cOmega 1 ω = 1` for every `ω`, supplying `R_L`. -/
theorem cOmega_one (ω : ℝ) : HilbertPolya.VonMangoldtLimit.cOmega 1 ω = 1 := by
  unfold HilbertPolya.VonMangoldtLimit.cOmega
  simp

/-- For any prime `p`, `c_ω(p) = 2 * sinh(ω * log p)`. -/
theorem cOmega_prime_eq_two_sinh {p : ℕ} (hp : p.Prime) (ω : ℝ) :
    HilbertPolya.VonMangoldtLimit.cOmega p ω = 2 * Real.sinh (ω * Real.log p) := by
  have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr hp.pos
  unfold HilbertPolya.VonMangoldtLimit.cOmega
  rw [hp.primeFactors, Finset.prod_singleton]
  have hr1 : (p : ℝ) ^ ω = Real.exp (ω * Real.log p) := by
    rw [Real.rpow_def_of_pos hp_pos, mul_comm]
  have hr2 : (p : ℝ) ^ (-2 * ω) = Real.exp (-(2 * (ω * Real.log p))) := by
    rw [Real.rpow_def_of_pos hp_pos]
    congr 1
    ring
  rw [hr1, hr2, Real.sinh_eq]
  have hmul :
      Real.exp (ω * Real.log p) * Real.exp (-(2 * (ω * Real.log p))) =
        Real.exp (-(ω * Real.log p)) := by
    rw [← Real.exp_add]
    congr 1
    ring
  nlinarith [hmul]

/-- Explicit non-negative quadratic bound `|(1 - exp (-t)) - t| ≤ t ^ 2 / 2` for `0 ≤ t`. -/
theorem abs_one_sub_exp_neg_sub_le_sq {t : ℝ} (ht : 0 ≤ t) :
    |(1 - Real.exp (-t)) - t| ≤ t ^ 2 / 2 := by
  have hderiv : ∀ u ∈ Set.uIcc 0 t,
      HasDerivAt (fun x : ℝ => x + Real.exp (-x)) (1 - Real.exp (-u)) u := by
    intro u _
    have hneg : HasDerivAt (fun x : ℝ => -x) (-1) u := (hasDerivAt_id u).neg
    have hexp : HasDerivAt (fun x : ℝ => Real.exp (-x)) (Real.exp (-u) * (-1)) u :=
      (Real.hasDerivAt_exp (-u)).comp u hneg
    convert (hasDerivAt_id u).add hexp using 1
    · ext x
      rfl
    · ring
  have hcont : Continuous (fun u : ℝ => 1 - Real.exp (-u)) :=
    continuous_const.sub (Real.continuous_exp.comp continuous_neg)
  have hint_eq : ∫ u in (0 : ℝ)..t, (1 - Real.exp (-u)) = t - (1 - Real.exp (-t)) := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv (hcont.intervalIntegrable 0 t)]
    simp
    ring
  have hnonneg : ∀ u ∈ Set.Icc (0 : ℝ) t, 0 ≤ 1 - Real.exp (-u) := fun u hu =>
    sub_nonneg.mpr (Real.exp_le_one_iff.mpr (neg_nonpos.mpr hu.1))
  have hle_u : ∀ u ∈ Set.Icc (0 : ℝ) t, 1 - Real.exp (-u) ≤ u := by
    intro u _
    linarith [Real.add_one_le_exp (-u)]
  have hint_nonneg : 0 ≤ ∫ u in (0 : ℝ)..t, (1 - Real.exp (-u)) :=
    intervalIntegral.integral_nonneg ht hnonneg
  have hint_le : ∫ u in (0 : ℝ)..t, (1 - Real.exp (-u)) ≤ ∫ u in (0 : ℝ)..t, u := by
    refine intervalIntegral.integral_mono_on ht (hcont.intervalIntegrable 0 t)
      (continuous_id.intervalIntegrable 0 t) hle_u
  have hid_eq : ∫ u in (0 : ℝ)..t, u = t ^ 2 / 2 := by
    simp
  rw [hint_eq] at hint_nonneg hint_le
  rw [hid_eq] at hint_le
  have habs : |(1 - Real.exp (-t)) - t| = t - (1 - Real.exp (-t)) := by
    rw [abs_sub_comm]
    exact abs_of_nonneg hint_nonneg
  linarith

/-- Explicit quadratic Taylor bound `|(exp t - 1) - t| ≤ (exp B / 2) * t ^ 2` for `0 ≤ t ≤ B`. -/
theorem abs_exp_sub_one_sub_le_of_le {t B : ℝ} (ht0 : 0 ≤ t) (htB : t ≤ B) :
    |(Real.exp t - 1) - t| ≤ Real.exp B / 2 * t ^ 2 := by
  have hderiv : ∀ u ∈ Set.uIcc 0 t,
      HasDerivAt (fun x : ℝ => Real.exp x - x) (Real.exp u - 1) u := by
    intro u _
    exact (Real.hasDerivAt_exp u).sub (hasDerivAt_id u)
  have hcont : Continuous (fun u : ℝ => Real.exp u - 1) := Real.continuous_exp.sub continuous_const
  have hint_eq : ∫ u in (0 : ℝ)..t, (Real.exp u - 1) = (Real.exp t - 1) - t := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv (hcont.intervalIntegrable 0 t)]
    simp
    ring
  have hexp_le : ∀ u ∈ Set.Icc (0 : ℝ) t, Real.exp u - 1 ≤ Real.exp B * u := by
    intro u hu
    have hd : ∀ v ∈ Set.uIcc 0 u, HasDerivAt Real.exp (Real.exp v) v := fun v _ =>
      Real.hasDerivAt_exp v
    have heq : ∫ v in (0 : ℝ)..u, Real.exp v = Real.exp u - 1 := by
      rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd (Real.continuous_exp.intervalIntegrable 0 u)]
      simp
    have hmono : ∫ v in (0 : ℝ)..u, Real.exp v ≤ ∫ _v in (0 : ℝ)..u, Real.exp B := by
      refine intervalIntegral.integral_mono_on hu.1 (Real.continuous_exp.intervalIntegrable 0 u)
        (continuous_const.intervalIntegrable 0 u) fun v hv => ?_
      exact Real.exp_le_exp.mpr (hv.2.trans (hu.2.trans htB))
    have hconst : ∫ _v in (0 : ℝ)..u, Real.exp B = Real.exp B * u := by
      simp [mul_comm]
    linarith [heq, hmono, hconst]
  have hint_nonneg : 0 ≤ (Real.exp t - 1) - t := by
    linarith [Real.add_one_le_exp t]
  have hint_le :
      ∫ u in (0 : ℝ)..t, (Real.exp u - 1) ≤ ∫ u in (0 : ℝ)..t, Real.exp B * u :=
    intervalIntegral.integral_mono_on ht0 (hcont.intervalIntegrable 0 t)
      ((continuous_const.mul continuous_id).intervalIntegrable 0 t) hexp_le
  have hrhs : ∫ u in (0 : ℝ)..t, Real.exp B * u = Real.exp B / 2 * t ^ 2 := by
    rw [intervalIntegral.integral_const_mul]
    simp
    ring
  rw [hint_eq, hrhs] at hint_le
  rwa [abs_of_nonneg hint_nonneg]

private lemma abs_exp_mul_sub_one_sub_le (c : ℝ) {ω : ℝ} (hω0 : 0 ≤ ω) (hω1 : ω ≤ 1) :
    |Real.exp (c * ω) - 1 - c * ω| ≤ Real.exp |c| * c ^ 2 / 2 * ω ^ 2 := by
  by_cases hc : 0 ≤ c
  · have hct0 : 0 ≤ c * ω := mul_nonneg hc hω0
    have hctB : c * ω ≤ |c| := by
      calc
        c * ω ≤ c * 1 := mul_le_mul_of_nonneg_left hω1 hc
        _ = c := mul_one c
        _ ≤ |c| := le_abs_self c
    have h1 := abs_exp_sub_one_sub_le_of_le hct0 hctB
    have hsq : Real.exp |c| / 2 * (c * ω) ^ 2 = Real.exp |c| * c ^ 2 / 2 * ω ^ 2 := by ring
    linarith [h1, hsq]
  · have hc_lt : c < 0 := lt_of_not_ge hc
    have hnt0 : 0 ≤ (-c) * ω := mul_nonneg (neg_pos.mpr hc_lt).le hω0
    have h1 := abs_one_sub_exp_neg_sub_le_sq hnt0
    have heq : |(Real.exp (c * ω) - 1) - c * ω| = |(1 - Real.exp (-((-c) * ω))) - (-c) * ω| := by
      have hid : (Real.exp (c * ω) - 1) - c * ω = -((1 - Real.exp (-((-c) * ω))) - (-c) * ω) := by
        ring_nf
      rw [hid, abs_neg]
    have hexp_ge1 : 1 ≤ Real.exp |c| := Real.one_le_exp (abs_nonneg c)
    have hsq_nonneg : 0 ≤ (c * ω) ^ 2 / 2 := by positivity
    calc
      |Real.exp (c * ω) - 1 - c * ω| = |(1 - Real.exp (-((-c) * ω))) - (-c) * ω| := heq
      _ ≤ ((-c) * ω) ^ 2 / 2 := h1
      _ = 1 * ((c * ω) ^ 2 / 2) := by ring
      _ ≤ Real.exp |c| * ((c * ω) ^ 2 / 2) := mul_le_mul_of_nonneg_right hexp_ge1 hsq_nonneg
      _ = Real.exp |c| * c ^ 2 / 2 * ω ^ 2 := by ring

/--
**Second-Order Arithmetic Prime-Comb Theorem:**
For every natural number `n ≥ 2`, Suzuki's `c_ω(n)` approximates `2 * ω * Λ(n)` with uniform
quadratic remainder on `ω ∈ [0, 1]`:
  `∃ C_n ≥ 0, ∀ ω ∈ [0, 1], |c_ω(n) - 2 ω Λ(n)| ≤ C_n ω²`.
-/
theorem cOmega_sub_two_omega_vonMangoldt_O_omega_sq (n : ℕ) (hn : 2 ≤ n) :
    ∃ C_n : ℝ, 0 ≤ C_n ∧ ∀ ω ∈ Set.Icc (0 : ℝ) 1,
      |HilbertPolya.VonMangoldtLimit.cOmega n ω - 2 * ω * Λ n| ≤ C_n * ω ^ 2 := by
  by_cases hpp : IsPrimePow n
  · obtain ⟨p, hp_eq⟩ := Finset.card_eq_one.mp (isPrimePow_iff_card_primeFactors_eq_one.mp hpp)
    have hp_mem : p ∈ n.primeFactors := by simp [hp_eq]
    have hp_prime : p.Prime := Nat.prime_of_mem_primeFactors hp_mem
    have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr hp_prime.pos
    have h_minFac_mem : n.minFac ∈ n.primeFactors :=
      Nat.mem_primeFactors.mpr ⟨Nat.minFac_prime hpp.ne_one, Nat.minFac_dvd n, hpp.ne_zero⟩
    have h_minFac_eq : n.minFac = p := by simpa [hp_eq] using h_minFac_mem
    have h_lam : Λ n = Real.log p := by
      simp [ArithmeticFunction.vonMangoldt_apply, hpp, h_minFac_eq]
    have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (by omega)
    let a : ℝ := Real.log n
    let b : ℝ := Real.log n - 2 * Real.log p
    refine ⟨Real.exp |a| * a ^ 2 / 2 + Real.exp |b| * b ^ 2 / 2, by positivity, ?_⟩
    rintro ω ⟨hω0, hω1⟩
    have hc_eq :
        HilbertPolya.VonMangoldtLimit.cOmega n ω =
          Real.exp (a * ω) - Real.exp (b * ω) := by
      unfold HilbertPolya.VonMangoldtLimit.cOmega
      rw [hp_eq, Finset.prod_singleton]
      have hr1 : (n : ℝ) ^ ω = Real.exp (a * ω) := by
        rw [Real.rpow_def_of_pos hn_pos, mul_comm]
      have hr2 : (p : ℝ) ^ (-2 * ω) = Real.exp ((-2 * Real.log p) * ω) := by
        rw [Real.rpow_def_of_pos hp_pos]
        congr 1
        ring
      rw [hr1, hr2, mul_sub, mul_one, ← Real.exp_add]
      congr 2
      dsimp [a, b]
      ring
    have hdiff_eq :
        HilbertPolya.VonMangoldtLimit.cOmega n ω - 2 * ω * Λ n =
          (Real.exp (a * ω) - 1 - a * ω) - (Real.exp (b * ω) - 1 - b * ω) := by
      rw [hc_eq, h_lam]
      dsimp [a, b]
      ring
    rw [hdiff_eq]
    have ha := abs_exp_mul_sub_one_sub_le a hω0 hω1
    have hb := abs_exp_mul_sub_one_sub_le b hω0 hω1
    calc
      |(Real.exp (a * ω) - 1 - a * ω) - (Real.exp (b * ω) - 1 - b * ω)|
          ≤ |Real.exp (a * ω) - 1 - a * ω| + |Real.exp (b * ω) - 1 - b * ω| := abs_sub _ _
      _ ≤ Real.exp |a| * a ^ 2 / 2 * ω ^ 2 + Real.exp |b| * b ^ 2 / 2 * ω ^ 2 := add_le_add ha hb
      _ = (Real.exp |a| * a ^ 2 / 2 + Real.exp |b| * b ^ 2 / 2) * ω ^ 2 := by ring
  · have h_lam0 : Λ n = 0 := ArithmeticFunction.vonMangoldt_eq_zero_iff.mpr hpp
    obtain ⟨p, hp_mem, q, hq_mem, hpq⟩ :=
      (Nat.not_isPrimePow_iff_nontrivial_of_two_le hn).mp hpp
    have hp_ge1 : (1 : ℝ) ≤ (p : ℝ) := by exact_mod_cast (Nat.prime_of_mem_primeFactors hp_mem).one_lt.le
    have hq_ge1 : (1 : ℝ) ≤ (q : ℝ) := by exact_mod_cast (Nat.prime_of_mem_primeFactors hq_mem).one_lt.le
    have hp_pos : (0 : ℝ) < (p : ℝ) := by linarith
    have hq_pos : (0 : ℝ) < (q : ℝ) := by linarith
    have hlogp : 0 ≤ Real.log p := Real.log_nonneg hp_ge1
    have hlogq : 0 ≤ Real.log q := Real.log_nonneg hq_ge1
    refine ⟨(n : ℝ) * (4 * Real.log p * Real.log q), by positivity, ?_⟩
    rintro ω ⟨hω0, hω1⟩
    rw [h_lam0, mul_zero, sub_zero, abs_of_nonneg (HilbertPolya.VonMangoldtLimit.cOmega_nonneg hω0)]
    have hq_erase : q ∈ n.primeFactors.erase p := Finset.mem_erase.mpr ⟨hpq.symm, hq_mem⟩
    have hn_le : (n : ℝ) ^ ω ≤ (n : ℝ) := by
      have hn1 : (1 : ℝ) ≤ (n : ℝ) := by exact_mod_cast (show 1 ≤ n by omega)
      calc
        (n : ℝ) ^ ω ≤ (n : ℝ) ^ (1 : ℝ) := Real.rpow_le_rpow_of_exponent_le hn1 hω1
        _ = (n : ℝ) := Real.rpow_one _
    have hfac_p : 1 - (p : ℝ) ^ (-2 * ω) ≤ 2 * Real.log p * ω := by
      rw [Real.rpow_def_of_pos hp_pos,
        show Real.log (p : ℝ) * (-2 * ω) = -(2 * ω * Real.log p) by ring]
      linarith [Real.add_one_le_exp (-(2 * ω * Real.log p))]
    have hfac_q : 1 - (q : ℝ) ^ (-2 * ω) ≤ 2 * Real.log q * ω := by
      rw [Real.rpow_def_of_pos hq_pos,
        show Real.log (q : ℝ) * (-2 * ω) = -(2 * ω * Real.log q) by ring]
      linarith [Real.add_one_le_exp (-(2 * ω * Real.log q))]
    have hp_nn : 0 ≤ 1 - (p : ℝ) ^ (-2 * ω) := sub_nonneg.mpr (Real.rpow_le_one_of_one_le_of_nonpos hp_ge1 (by linarith))
    have hq_nn : 0 ≤ 1 - (q : ℝ) ^ (-2 * ω) := sub_nonneg.mpr (Real.rpow_le_one_of_one_le_of_nonpos hq_ge1 (by linarith))
    have htail_nn :
        0 ≤ ∏ r ∈ (n.primeFactors.erase p).erase q, (1 - (r : ℝ) ^ (-2 * ω)) := by
      refine Finset.prod_nonneg fun r hr => sub_nonneg.mpr ?_
      have hr1 : (1 : ℝ) ≤ (r : ℝ) := by
        exact_mod_cast (Nat.prime_of_mem_primeFactors (Finset.mem_of_mem_erase (Finset.mem_of_mem_erase hr))).one_lt.le
      exact Real.rpow_le_one_of_one_le_of_nonpos hr1 (by linarith)
    have htail_le1 :
        ∏ r ∈ (n.primeFactors.erase p).erase q, (1 - (r : ℝ) ^ (-2 * ω)) ≤ 1 := by
      have hsub_ge1 : ∀ r ∈ (n.primeFactors.erase p).erase q, (1 : ℝ) ≤ (r : ℝ) := by
        intro r hr
        exact_mod_cast (Nat.prime_of_mem_primeFactors (Finset.mem_of_mem_erase (Finset.mem_of_mem_erase hr))).one_lt.le
      have hpair :
          ∀ (s : Finset ℕ), (∀ r ∈ s, (1 : ℝ) ≤ (r : ℝ)) →
            0 ≤ ∏ r ∈ s, (1 - (r : ℝ) ^ (-2 * ω)) ∧
              ∏ r ∈ s, (1 - (r : ℝ) ^ (-2 * ω)) ≤ 1 := by
        intro s hs
        induction s using Finset.induction with
        | empty => simp
        | @insert r s hr_notin ih =>
            have hr1 : (1 : ℝ) ≤ (r : ℝ) := hs r (Finset.mem_insert_self r s)
            have hr_pos : (0 : ℝ) < (r : ℝ) := by linarith
            have hih := ih fun u hu => hs u (Finset.mem_insert_of_mem hu)
            have h0r : 0 ≤ 1 - (r : ℝ) ^ (-2 * ω) :=
              sub_nonneg.mpr (Real.rpow_le_one_of_one_le_of_nonpos hr1 (by linarith))
            have h1r : 1 - (r : ℝ) ^ (-2 * ω) ≤ 1 := by
              linarith [Real.rpow_pos_of_pos hr_pos (-2 * ω)]
            rw [Finset.prod_insert hr_notin]
            exact ⟨mul_nonneg h0r hih.1, (mul_le_of_le_one_left hih.1 h1r).trans hih.2⟩
      exact (hpair ((n.primeFactors.erase p).erase q) hsub_ge1).2
    unfold HilbertPolya.VonMangoldtLimit.cOmega
    rw [← Finset.mul_prod_erase n.primeFactors (fun r => 1 - (r : ℝ) ^ (-2 * ω)) hp_mem]
    rw [← Finset.mul_prod_erase (n.primeFactors.erase p) (fun r => 1 - (r : ℝ) ^ (-2 * ω)) hq_erase]
    have h_pq : (1 - (p : ℝ) ^ (-2 * ω)) * (1 - (q : ℝ) ^ (-2 * ω)) ≤
        (2 * Real.log p * ω) * (2 * Real.log q * ω) :=
      mul_le_mul hfac_p hfac_q hq_nn (by positivity)
    have h_prod_le :
        (1 - (p : ℝ) ^ (-2 * ω)) *
            ((1 - (q : ℝ) ^ (-2 * ω)) *
              ∏ r ∈ (n.primeFactors.erase p).erase q, (1 - (r : ℝ) ^ (-2 * ω))) ≤
          4 * Real.log p * Real.log q * ω ^ 2 := by
      calc
        (1 - (p : ℝ) ^ (-2 * ω)) *
            ((1 - (q : ℝ) ^ (-2 * ω)) *
              ∏ r ∈ (n.primeFactors.erase p).erase q, (1 - (r : ℝ) ^ (-2 * ω)))
            = ((1 - (p : ℝ) ^ (-2 * ω)) * (1 - (q : ℝ) ^ (-2 * ω))) *
                ∏ r ∈ (n.primeFactors.erase p).erase q, (1 - (r : ℝ) ^ (-2 * ω)) := by ring
        _ ≤ ((2 * Real.log p * ω) * (2 * Real.log q * ω)) * 1 :=
            mul_le_mul h_pq htail_le1 htail_nn (by positivity)
        _ = 4 * Real.log p * Real.log q * ω ^ 2 := by ring
    have hn_rpow_nn : 0 ≤ (n : ℝ) ^ ω := Real.rpow_nonneg (Nat.cast_nonneg n) ω
    have hrest_nn :
        0 ≤ (1 - (p : ℝ) ^ (-2 * ω)) *
          ((1 - (q : ℝ) ^ (-2 * ω)) *
            ∏ r ∈ (n.primeFactors.erase p).erase q, (1 - (r : ℝ) ^ (-2 * ω))) :=
      mul_nonneg hp_nn (mul_nonneg hq_nn htail_nn)
    calc
      (n : ℝ) ^ ω *
          ((1 - (p : ℝ) ^ (-2 * ω)) *
            ((1 - (q : ℝ) ^ (-2 * ω)) *
              ∏ r ∈ (n.primeFactors.erase p).erase q, (1 - (r : ℝ) ^ (-2 * ω))))
          ≤ (n : ℝ) * (4 * Real.log p * Real.log q * ω ^ 2) :=
        mul_le_mul hn_le h_prod_le hrest_nn (by positivity)
      _ = (n : ℝ) * (4 * Real.log p * Real.log q) * ω ^ 2 := by ring

end ArithmeticCombOrder

/-! ### Part 2: Exact Integration-by-Parts Matrix-Element Reduction -/

section IBPCombReduction

/--
Exact zero-cancellation IBP transformation for the Galerkin matrix element:
since `K^{⟨1⟩}(0) = 0` and the Legendre overlap satisfies `C_{jk}(2L) = 0`,
`∫₀^{2L} κ(s) C_{jk}(s) ds = - ∫₀^{2L} K^{⟨1⟩}(s) C'_{jk}(s) ds`.
-/
theorem ibp_hankel_entry_decomp {L : ℝ} (K_antideriv C_jk C_deriv κ : ℝ → ℝ)
    (hK_deriv : ∀ s ∈ Set.uIcc 0 (2 * L), HasDerivAt K_antideriv (κ s) s)
    (hC_deriv : ∀ s ∈ Set.uIcc 0 (2 * L), HasDerivAt C_jk (C_deriv s) s)
    (hκ_cont : Continuous κ) (hCd_cont : Continuous C_deriv)
    (hK0 : K_antideriv 0 = 0) (hC2L : C_jk (2 * L) = 0) :
    ∫ s in (0 : ℝ)..(2 * L), κ s * C_jk s =
      - ∫ s in (0 : ℝ)..(2 * L), K_antideriv s * C_deriv s := by
  have hiκ : IntervalIntegrable κ MeasureTheory.volume 0 (2 * L) :=
    hκ_cont.intervalIntegrable 0 (2 * L)
  have hiCd : IntervalIntegrable C_deriv MeasureTheory.volume 0 (2 * L) :=
    hCd_cont.intervalIntegrable 0 (2 * L)
  have hint :=
    intervalIntegral.integral_mul_deriv_eq_deriv_mul hK_deriv hC_deriv hiκ hiCd
  rw [hK0, hC2L, mul_zero, zero_mul, sub_zero] at hint
  have hK_contOn : ContinuousOn K_antideriv (Set.uIcc 0 (2 * L)) := fun s hs =>
    (hK_deriv s hs).continuousAt.continuousWithinAt
  have hC_contOn : ContinuousOn C_jk (Set.uIcc 0 (2 * L)) := fun s hs =>
    (hC_deriv s hs).continuousAt.continuousWithinAt
  have hi1 : IntervalIntegrable (fun s => K_antideriv s * C_deriv s) MeasureTheory.volume 0 (2 * L) :=
    (hK_contOn.mul hCd_cont.continuousOn).intervalIntegrable
  have hi2 : IntervalIntegrable (fun s => κ s * C_jk s) MeasureTheory.volume 0 (2 * L) :=
    (hκ_cont.continuousOn.mul hC_contOn).intervalIntegrable
  have hlin := intervalIntegral.integral_add hi1 hi2
  linarith [hint, hlin]

/--
The zeroth-order IBP constant `K^{⟨1⟩} ≡ 1` recovers the exact parity-reflection matrix
`[R_L]_{jk} = ∫_{-L}^L e_j(t) e_k(-t) dt = (-1)^k δ_{jk}`.
-/
theorem ibp_zero_order_eq_parity_reflection {L : ℝ} (C_jk C_deriv e_j e_k : ℝ → ℝ) (k : ℕ) (δ_jk : ℝ)
    (hC_deriv : ∀ s ∈ Set.uIcc 0 (2 * L), HasDerivAt C_jk (C_deriv s) s)
    (hCd_cont : Continuous C_deriv) (hC2L : C_jk (2 * L) = 0)
    (hC0 : C_jk 0 = ∫ t in (-L)..L, e_j t * e_k (-t))
    (hParity : ∀ t : ℝ, e_k (-t) = (-1 : ℝ) ^ k * e_k t)
    (hOrtho : ∫ t in (-L)..L, e_j t * e_k t = δ_jk) :
    - ∫ s in (0 : ℝ)..(2 * L), (1 : ℝ) * C_deriv s = (-1 : ℝ) ^ k * δ_jk := by
  have hiCd : IntervalIntegrable C_deriv MeasureTheory.volume 0 (2 * L) :=
    hCd_cont.intervalIntegrable 0 (2 * L)
  have hint_cd : ∫ s in (0 : ℝ)..(2 * L), (1 : ℝ) * C_deriv s = C_jk (2 * L) - C_jk 0 := by
    simpa [one_mul] using intervalIntegral.integral_eq_sub_of_hasDerivAt hC_deriv hiCd
  have h_even_odd :
      (∫ t in (-L)..L, e_j t * e_k (-t)) = (-1 : ℝ) ^ k * ∫ t in (-L)..L, e_j t * e_k t := by
    have hfun : (fun t : ℝ => e_j t * e_k (-t)) = fun t : ℝ => (-1 : ℝ) ^ k * (e_j t * e_k t) := by
      ext t
      rw [hParity t]
      ring
    rw [hfun, intervalIntegral.integral_const_mul]
  rw [hint_cd, hC2L, zero_sub, neg_neg, hC0, h_even_odd, hOrtho]

/--
Exact matrix-element remainder estimate: if `K^{⟨1⟩}_ω(s) = 1 - 2ω D_tilde(ω, s)` and
`|D_tilde(ω, s) - D_0(s)| ≤ M_D ω` uniformly on `[0, 2L]` for `ω ∈ [0, 1]`, then
  `|(-∫₀^{2L} K^{⟨1⟩}_ω(s) C'_{jk}(s) ds) - ([R_L]_{jk} + 2ω [K_1]_{jk})| ≤ C ω²`.
-/
theorem ibp_matrix_element_parity_comb_O_omega_sq {L M_D : ℝ} (_hL : 0 ≤ L) (_hM : 0 ≤ M_D)
    (K_antideriv D_tilde : ℝ → ℝ → ℝ) (D_0 C_jk C_deriv : ℝ → ℝ)
    (hK_def : ∀ ω ∈ Set.Icc (0 : ℝ) 1, ∀ s ∈ Set.Icc 0 (2 * L),
      K_antideriv ω s = 1 - 2 * ω * D_tilde ω s)
    (hD_err : ∀ ω ∈ Set.Icc (0 : ℝ) 1, ∀ s ∈ Set.Icc 0 (2 * L),
      |D_tilde ω s - D_0 s| ≤ M_D * ω)
    (hC_deriv : ∀ s ∈ Set.uIcc 0 (2 * L), HasDerivAt C_jk (C_deriv s) s)
    (hC2L : C_jk (2 * L) = 0)
    (hDt_cont : ∀ ω ∈ Set.Icc (0 : ℝ) 1, Continuous (D_tilde ω))
    (hD0_cont : Continuous D_0) (hCd_cont : Continuous C_deriv) :
    let K1_jk : ℝ := ∫ s in (0 : ℝ)..(2 * L), D_0 s * C_deriv s
    ∀ ω ∈ Set.Icc (0 : ℝ) 1,
      |(- ∫ s in (0 : ℝ)..(2 * L), K_antideriv ω s * C_deriv s) -
          (C_jk 0 + 2 * ω * K1_jk)| ≤
        (2 * M_D * ∫ s in (0 : ℝ)..(2 * L), |C_deriv s|) * ω ^ 2 := by
  intro K1_jk ω hω
  have h2L : 0 ≤ 2 * L := by linarith
  have h_eqOn :
      Set.EqOn (fun s => K_antideriv ω s * C_deriv s)
        (fun s => C_deriv s - 2 * ω * (D_0 s * C_deriv s) - 2 * ω * ((D_tilde ω s - D_0 s) * C_deriv s))
        (Set.uIcc 0 (2 * L)) := by
    intro s hs
    have hs_icc : s ∈ Set.Icc 0 (2 * L) := by rwa [Set.uIcc_of_le h2L] at hs
    dsimp only
    rw [hK_def ω hω s hs_icc]
    ring
  have h_int_congr :
      ∫ s in (0 : ℝ)..(2 * L), K_antideriv ω s * C_deriv s =
        ∫ s in (0 : ℝ)..(2 * L),
          (C_deriv s - 2 * ω * (D_0 s * C_deriv s) - 2 * ω * ((D_tilde ω s - D_0 s) * C_deriv s)) :=
    intervalIntegral.integral_congr h_eqOn
  have hiC : IntervalIntegrable C_deriv MeasureTheory.volume 0 (2 * L) :=
    hCd_cont.intervalIntegrable 0 (2 * L)
  have hiD0 : IntervalIntegrable (fun s => 2 * ω * (D_0 s * C_deriv s)) MeasureTheory.volume 0 (2 * L) :=
    (continuous_const.mul (hD0_cont.mul hCd_cont)).intervalIntegrable 0 (2 * L)
  have hiRem :
      IntervalIntegrable (fun s => 2 * ω * ((D_tilde ω s - D_0 s) * C_deriv s))
        MeasureTheory.volume 0 (2 * L) :=
    (continuous_const.mul (((hDt_cont ω hω).sub hD0_cont).mul hCd_cont)).intervalIntegrable 0 (2 * L)
  have h_int_C : ∫ s in (0 : ℝ)..(2 * L), C_deriv s = C_jk (2 * L) - C_jk 0 :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt hC_deriv hiC
  have h_int_split :
      ∫ s in (0 : ℝ)..(2 * L),
          (C_deriv s - 2 * ω * (D_0 s * C_deriv s) - 2 * ω * ((D_tilde ω s - D_0 s) * C_deriv s)) =
        (∫ s in (0 : ℝ)..(2 * L), C_deriv s) -
          (∫ s in (0 : ℝ)..(2 * L), 2 * ω * (D_0 s * C_deriv s)) -
          (∫ s in (0 : ℝ)..(2 * L), 2 * ω * ((D_tilde ω s - D_0 s) * C_deriv s)) := by
    rw [intervalIntegral.integral_sub (hiC.sub hiD0) hiRem, intervalIntegral.integral_sub hiC hiD0]
  have h_sub_eq :
      (- ∫ s in (0 : ℝ)..(2 * L), K_antideriv ω s * C_deriv s) - (C_jk 0 + 2 * ω * K1_jk) =
        2 * ω * ∫ s in (0 : ℝ)..(2 * L), (D_tilde ω s - D_0 s) * C_deriv s := by
    rw [h_int_congr, h_int_split, h_int_C, hC2L, zero_sub]
    rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul]
    dsimp [K1_jk]
    ring
  rw [h_sub_eq, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2), abs_of_nonneg hω.1]
  have hi_err : IntervalIntegrable (fun s => (D_tilde ω s - D_0 s) * C_deriv s) MeasureTheory.volume 0 (2 * L) :=
    (((hDt_cont ω hω).sub hD0_cont).mul hCd_cont).intervalIntegrable 0 (2 * L)
  have hi_abs_C : IntervalIntegrable (fun s => |C_deriv s|) MeasureTheory.volume 0 (2 * L) :=
    hCd_cont.abs.intervalIntegrable 0 (2 * L)
  have h_abs_int :
      |∫ s in (0 : ℝ)..(2 * L), (D_tilde ω s - D_0 s) * C_deriv s| ≤
        ∫ s in (0 : ℝ)..(2 * L), |(D_tilde ω s - D_0 s) * C_deriv s| :=
    intervalIntegral.abs_integral_le_integral_abs h2L
  have h_pt_le :
      ∫ s in (0 : ℝ)..(2 * L), |(D_tilde ω s - D_0 s) * C_deriv s| ≤
        ∫ s in (0 : ℝ)..(2 * L), (M_D * ω) * |C_deriv s| := by
    refine intervalIntegral.integral_mono_on h2L hi_err.abs (hi_abs_C.const_mul (M_D * ω)) ?_
    intro s hs
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right (hD_err ω hω s hs) (abs_nonneg _)
  have h_const_out :
      ∫ s in (0 : ℝ)..(2 * L), (M_D * ω) * |C_deriv s| =
        (M_D * ω) * ∫ s in (0 : ℝ)..(2 * L), |C_deriv s| :=
    intervalIntegral.integral_const_mul _ _
  have h_bound :
      |∫ s in (0 : ℝ)..(2 * L), (D_tilde ω s - D_0 s) * C_deriv s| ≤
        (M_D * ω) * ∫ s in (0 : ℝ)..(2 * L), |C_deriv s| := by
    linarith [h_abs_int, h_pt_le, h_const_out]
  calc
    2 * ω * |∫ s in (0 : ℝ)..(2 * L), (D_tilde ω s - D_0 s) * C_deriv s|
        ≤ 2 * ω * ((M_D * ω) * ∫ s in (0 : ℝ)..(2 * L), |C_deriv s|) :=
      mul_le_mul_of_nonneg_left h_bound (by linarith [hω.1])
    _ = (2 * M_D * ∫ s in (0 : ℝ)..(2 * L), |C_deriv s|) * ω ^ 2 := by ring

end IBPCombReduction

/-! ### Part 3: Operator Asymptotic `H_ω = R_L + 2ω K_1 + O(ω²)` & Parity Block Definiteness -/

section OperatorCombExpansion

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E]

/--
Any self-adjoint involution `R_L` (`R_L ∘L R_L = id`, symmetric) decomposes canonically into
complementary orthogonal projections `P_+ = (1/2)(I + R_L)` and `P_- = (1/2)(I - R_L)`
satisfying `P_+ + P_- = I` and `R_L = P_+ - P_-`.
-/
theorem parity_involution_projections_split (R_L : E →L[ℂ] E)
    (hInv : R_L.comp R_L = ContinuousLinearMap.id ℂ E) :
    let P_plus : E →L[ℂ] E := ((1 / 2 : ℝ) : ℂ) • (ContinuousLinearMap.id ℂ E + R_L)
    let P_minus : E →L[ℂ] E := ((1 / 2 : ℝ) : ℂ) • (ContinuousLinearMap.id ℂ E - R_L)
    P_plus.comp P_plus = P_plus ∧
      P_minus.comp P_minus = P_minus ∧
      P_plus.comp P_minus = 0 ∧
      P_plus + P_minus = ContinuousLinearMap.id ℂ E ∧
      P_plus - P_minus = R_L := by
  intro P_plus P_minus
  have hRL_x : ∀ x : E, R_L (R_L x) = x := fun x => by
    simpa [ContinuousLinearMap.comp_apply] using congrArg (fun op : E →L[ℂ] E => op x) hInv
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> ext x <;>
    simp only [P_plus, P_minus, ContinuousLinearMap.comp_apply, add_apply,
      sub_apply, smul_apply, ContinuousLinearMap.id_apply,
      zero_apply, map_add, map_sub, map_smul, hRL_x] <;>
    module

/--
**Hilbert-Space Operator Convergence & Asymptotic Remainder Theorem:**
If `‖H ω - (R_L + (2 * ω : ℂ) • K_1)‖ ≤ C₂ * ω ^ 2` for `ω ∈ (0, ω₀]`, then:
1. `H ω - R_L - (2 * ω : ℂ) • K_1 =O[𝓝[>] 0] (fun ω => ω ^ 2)`;
2. `H ω → R_L` in operator norm as `ω → 0⁺`;
3. `((2 * ω : ℝ)⁻¹ : ℂ) • (H ω - R_L) → K_1` in operator norm as `ω → 0⁺`.
-/
theorem operator_parity_comb_expansion_limits (H : ℝ → E →L[ℂ] E) (R_L K_1 : E →L[ℂ] E)
    {ω₀ C₂ : ℝ} (hω₀ : 0 < ω₀) (_hC₂ : 0 ≤ C₂)
    (hBound : ∀ ω ∈ Set.Ioc (0 : ℝ) ω₀,
      ‖H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)‖ ≤ C₂ * ω ^ 2) :
    (fun ω : ℝ => H ω - R_L - ((2 * ω : ℝ) : ℂ) • K_1) =O[𝓝[>] 0] (fun ω : ℝ => ω ^ 2) ∧
      Tendsto H (𝓝[>] 0) (𝓝 R_L) ∧
      Tendsto (fun ω : ℝ => (((2 * ω : ℝ)⁻¹ : ℝ) : ℂ) • (H ω - R_L)) (𝓝[>] 0) (𝓝 K_1) := by
  have hIoc_mem : Set.Ioc (0 : ℝ) ω₀ ∈ 𝓝[>] (0 : ℝ) := Ioc_mem_nhdsGT hω₀
  refine ⟨?_, ?_, ?_⟩
  · refine Asymptotics.isBigO_iff.mpr ⟨C₂, ?_⟩
    refine Filter.eventually_of_mem hIoc_mem fun ω hω => ?_
    have h1 := hBound ω hω
    have heq : H ω - R_L - ((2 * ω : ℝ) : ℂ) • K_1 = H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1) := by
      abel
    rw [heq, Real.norm_eq_abs, abs_of_nonneg (sq_nonneg ω)]
    exact h1
  · have h_zero : Tendsto (fun ω : ℝ => ((2 * ω : ℝ) * ‖K_1‖ + C₂ * ω ^ 2)) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
      have hc : Continuous (fun ω : ℝ => (2 * ω) * ‖K_1‖ + C₂ * ω ^ 2) :=
        ((continuous_const.mul continuous_id).mul continuous_const).add
          (continuous_const.mul (continuous_id.pow 2))
      have h0 : ContinuousWithinAt (fun ω : ℝ => (2 * ω) * ‖K_1‖ + C₂ * ω ^ 2) (Set.Ioi 0) 0 :=
        hc.continuousWithinAt
      simpa using h0.tendsto
    rw [tendsto_iff_norm_sub_tendsto_zero]
    refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_ h_zero
    refine Filter.eventually_of_mem hIoc_mem fun ω hω => ?_
    have hsplit : H ω - R_L = (H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) + ((2 * ω : ℝ) : ℂ) • K_1 := by
      abel
    calc
      ‖H ω - R_L‖ = ‖(H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) + ((2 * ω : ℝ) : ℂ) • K_1‖ := by
        rw [hsplit]
      _ ≤ ‖H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)‖ + ‖((2 * ω : ℝ) : ℂ) • K_1‖ :=
        norm_add_le _ _
      _ ≤ C₂ * ω ^ 2 + (2 * ω) * ‖K_1‖ := by
        have hKnorm : ‖((2 * ω : ℝ) : ℂ) • K_1‖ = (2 * ω) * ‖K_1‖ := by
          rw [norm_smul, Complex.norm_real, Real.norm_of_nonneg (by linarith [hω.1])]
        rw [hKnorm]
        exact add_le_add (hBound ω hω) le_rfl
      _ = (2 * ω) * ‖K_1‖ + C₂ * ω ^ 2 := by ring
  · have h_zero : Tendsto (fun ω : ℝ => (C₂ / 2) * ω) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
      have hc : Continuous (fun ω : ℝ => (C₂ / 2) * ω) := continuous_const.mul continuous_id
      have h0 : ContinuousWithinAt (fun ω : ℝ => (C₂ / 2) * ω) (Set.Ioi 0) 0 := hc.continuousWithinAt
      simpa using h0.tendsto
    rw [tendsto_iff_norm_sub_tendsto_zero]
    refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_ h_zero
    refine Filter.eventually_of_mem hIoc_mem fun ω hω => ?_
    have h2ω : (2 * ω : ℝ) ≠ 0 := by linarith [hω.1]
    have hdiff :
        ((((2 * ω : ℝ)⁻¹ : ℝ) : ℂ) • (H ω - R_L)) - K_1 =
          ((((2 * ω : ℝ)⁻¹ : ℝ) : ℂ)) • (H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) := by
      have hK_cancel : ((((2 * ω : ℝ)⁻¹ : ℝ) : ℂ)) • (((2 * ω : ℝ) : ℂ) • K_1) = K_1 := by
        rw [smul_smul, ← Complex.ofReal_mul, inv_mul_cancel₀ h2ω, Complex.ofReal_one, one_smul]
      calc
        ((((2 * ω : ℝ)⁻¹ : ℝ) : ℂ) • (H ω - R_L)) - K_1
            = ((((2 * ω : ℝ)⁻¹ : ℝ) : ℂ) • (H ω - R_L)) -
                ((((2 * ω : ℝ)⁻¹ : ℝ) : ℂ) • (((2 * ω : ℝ) : ℂ) • K_1)) := by
          rw [hK_cancel]
        _ = ((((2 * ω : ℝ)⁻¹ : ℝ) : ℂ)) • ((H ω - R_L) - ((2 * ω : ℝ) : ℂ) • K_1) := by
          rw [← smul_sub]
        _ = ((((2 * ω : ℝ)⁻¹ : ℝ) : ℂ)) • (H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) := by
          congr 1; abel
    rw [hdiff, norm_smul, Complex.norm_real, Real.norm_of_nonneg (inv_nonneg.mpr (by linarith [hω.1]))]
    calc
      (2 * ω)⁻¹ * ‖H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)‖
          ≤ (2 * ω)⁻¹ * (C₂ * ω ^ 2) :=
        mul_le_mul_of_nonneg_left (hBound ω hω) (inv_nonneg.mpr (by linarith [hω.1]))
      _ = (C₂ / 2) * ω := by
        field_simp [hω.1.ne']

/--
**Parity-Comb Definiteness From Contraction (`K_{++} ≤ 0 ≤ K_{--}`):**
Whenever `‖H ω‖ ≤ 1` for small `ω ∈ (0, ω₀]` and `‖H ω - (R_L + 2ω K_1)‖ ≤ C₂ ω²`,
every even vector (`R_L v_+ = v_+`) satisfies `Re ⟪K_1 v_+, v_+⟫ ≤ 0`, and every odd vector
(`R_L v_- = -v_-`) satisfies `0 ≤ Re ⟪K_1 v_-, v_-⟫`.
-/
theorem parity_comb_blocks_definite_of_contraction (H : ℝ → E →L[ℂ] E) (R_L K_1 : E →L[ℂ] E)
    {ω₀ C₂ : ℝ} (hω₀ : 0 < ω₀) (_hC₂ : 0 ≤ C₂)
    (hContr : ∀ ω ∈ Set.Ioc (0 : ℝ) ω₀, ∀ x : E, ‖H ω x‖ ≤ ‖x‖)
    (hBound : ∀ ω ∈ Set.Ioc (0 : ℝ) ω₀,
      ‖H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)‖ ≤ C₂ * ω ^ 2) :
    (∀ v : E, R_L v = v → (⟪K_1 v, v⟫_ℂ).re ≤ 0) ∧
      (∀ v : E, R_L v = -v → 0 ≤ (⟪K_1 v, v⟫_ℂ).re) := by
  have hIoc_mem : Set.Ioc (0 : ℝ) ω₀ ∈ 𝓝[>] (0 : ℝ) := Ioc_mem_nhdsGT hω₀
  have hRem : ∀ (ω : ℝ) (hω : ω ∈ Set.Ioc (0 : ℝ) ω₀) (v : E),
      |(⟪(H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) v, v⟫_ℂ).re| ≤ C₂ * ω ^ 2 * ‖v‖ ^ 2 := by
    intro ω hω v
    calc
      |(⟪(H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) v, v⟫_ℂ).re|
          ≤ ‖⟪(H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) v, v⟫_ℂ‖ := Complex.abs_re_le_norm _
      _ ≤ ‖(H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) v‖ * ‖v‖ := norm_inner_le_norm _ _
      _ ≤ (‖H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)‖ * ‖v‖) * ‖v‖ :=
        mul_le_mul_of_nonneg_right ((H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)).le_opNorm v) (norm_nonneg v)
      _ ≤ ((C₂ * ω ^ 2) * ‖v‖) * ‖v‖ := by
        gcongr
        exact hBound ω hω
      _ = C₂ * ω ^ 2 * ‖v‖ ^ 2 := by ring
  constructor
  · intro v hv
    have h_ev : ∀ᶠ ω in 𝓝[>] (0 : ℝ), (⟪K_1 v, v⟫_ℂ).re ≤ (C₂ * ‖v‖ ^ 2 / 2) * ω := by
      refine Filter.eventually_of_mem hIoc_mem fun ω hω => ?_
      have hHle : (⟪H ω v, v⟫_ℂ).re ≤ ‖v‖ ^ 2 := by
        calc
          (⟪H ω v, v⟫_ℂ).re ≤ |(⟪H ω v, v⟫_ℂ).re| := le_abs_self _
          _ ≤ ‖⟪H ω v, v⟫_ℂ‖ := Complex.abs_re_le_norm _
          _ ≤ ‖H ω v‖ * ‖v‖ := norm_inner_le_norm _ _
          _ ≤ ‖v‖ * ‖v‖ := mul_le_mul_of_nonneg_right (hContr ω hω v) (norm_nonneg v)
          _ = ‖v‖ ^ 2 := by ring
      have hsplit :
          H ω v = R_L v + ((2 * ω : ℝ) : ℂ) • K_1 v +
            (H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) v := by
        simp only [sub_apply, add_apply, smul_apply]
        abel
      have hin :
          (⟪H ω v, v⟫_ℂ).re =
            ‖v‖ ^ 2 + (2 * ω) * (⟪K_1 v, v⟫_ℂ).re +
              (⟪(H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) v, v⟫_ℂ).re := by
        conv_lhs => rw [hsplit, hv, inner_add_left, inner_add_left, Complex.add_re, Complex.add_re]
        have hself : (⟪v, v⟫_ℂ).re = ‖v‖ ^ 2 := by
          simpa using inner_self_eq_norm_sq (𝕜 := ℂ) v
        have hsm : (⟪((2 * ω : ℝ) : ℂ) • K_1 v, v⟫_ℂ).re = (2 * ω) * (⟪K_1 v, v⟫_ℂ).re := by
          rw [inner_smul_left, Complex.conj_ofReal, Complex.re_ofReal_mul]
        rw [hself, hsm]
      have hrem_lo := (abs_le.mp (hRem ω hω v)).1
      have h2ω_le : (2 * ω) * (⟪K_1 v, v⟫_ℂ).re ≤ C₂ * ω ^ 2 * ‖v‖ ^ 2 := by linarith
      have hpos_2ω : 0 < 2 * ω := by linarith [hω.1]
      exact le_of_mul_le_mul_left
        (by linarith [show 2 * ω * (C₂ * ‖v‖ ^ 2 / 2 * ω) = C₂ * ω ^ 2 * ‖v‖ ^ 2 by ring])
        hpos_2ω
    have h_lim : Tendsto (fun ω : ℝ => (C₂ * ‖v‖ ^ 2 / 2) * ω) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
      have hc : Continuous (fun ω : ℝ => (C₂ * ‖v‖ ^ 2 / 2) * ω) := continuous_const.mul continuous_id
      have h0 : ContinuousWithinAt (fun ω : ℝ => (C₂ * ‖v‖ ^ 2 / 2) * ω) (Set.Ioi 0) 0 :=
        hc.continuousWithinAt
      simpa using h0.tendsto
    exact le_of_tendsto_of_tendsto tendsto_const_nhds h_lim h_ev
  · intro v hv
    have h_ev : ∀ᶠ ω in 𝓝[>] (0 : ℝ), -((C₂ * ‖v‖ ^ 2 / 2) * ω) ≤ (⟪K_1 v, v⟫_ℂ).re := by
      refine Filter.eventually_of_mem hIoc_mem fun ω hω => ?_
      have hHge : -‖v‖ ^ 2 ≤ (⟪H ω v, v⟫_ℂ).re := by
        have habs : |(⟪H ω v, v⟫_ℂ).re| ≤ ‖v‖ ^ 2 := by
          calc
            |(⟪H ω v, v⟫_ℂ).re| ≤ ‖⟪H ω v, v⟫_ℂ‖ := Complex.abs_re_le_norm _
            _ ≤ ‖H ω v‖ * ‖v‖ := norm_inner_le_norm _ _
            _ ≤ ‖v‖ * ‖v‖ := mul_le_mul_of_nonneg_right (hContr ω hω v) (norm_nonneg v)
            _ = ‖v‖ ^ 2 := by ring
        linarith [(abs_le.mp habs).1]
      have hsplit :
          H ω v = R_L v + ((2 * ω : ℝ) : ℂ) • K_1 v +
            (H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) v := by
        simp only [sub_apply, add_apply, smul_apply]
        abel
      have hin :
          (⟪H ω v, v⟫_ℂ).re =
            -‖v‖ ^ 2 + (2 * ω) * (⟪K_1 v, v⟫_ℂ).re +
              (⟪(H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) v, v⟫_ℂ).re := by
        conv_lhs => rw [hsplit, hv, inner_add_left, inner_add_left, Complex.add_re, Complex.add_re]
        have hself : (⟪-v, v⟫_ℂ).re = -‖v‖ ^ 2 := by
          rw [inner_neg_left, Complex.neg_re]
          simpa using congrArg Neg.neg (inner_self_eq_norm_sq (𝕜 := ℂ) v)
        have hsm : (⟪((2 * ω : ℝ) : ℂ) • K_1 v, v⟫_ℂ).re = (2 * ω) * (⟪K_1 v, v⟫_ℂ).re := by
          rw [inner_smul_left, Complex.conj_ofReal, Complex.re_ofReal_mul]
        rw [hself, hsm]
      have hrem_hi := (abs_le.mp (hRem ω hω v)).2
      have h2ω_ge : -(C₂ * ω ^ 2 * ‖v‖ ^ 2) ≤ (2 * ω) * (⟪K_1 v, v⟫_ℂ).re := by linarith
      have hpos_2ω : 0 < 2 * ω := by linarith [hω.1]
      exact le_of_mul_le_mul_left
        (by linarith [show 2 * ω * (-((C₂ * ‖v‖ ^ 2 / 2) * ω)) = -(C₂ * ω ^ 2 * ‖v‖ ^ 2) by ring])
        hpos_2ω
    have h_lim : Tendsto (fun ω : ℝ => -((C₂ * ‖v‖ ^ 2 / 2) * ω)) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
      have hc : Continuous (fun ω : ℝ => -((C₂ * ‖v‖ ^ 2 / 2) * ω)) :=
        (continuous_const.mul continuous_id).neg
      have h0 : ContinuousWithinAt (fun ω : ℝ => -((C₂ * ‖v‖ ^ 2 / 2) * ω)) (Set.Ioi 0) 0 :=
        hc.continuousWithinAt
      simpa using h0.tendsto
    exact le_of_tendsto_of_tendsto h_lim tendsto_const_nhds h_ev

/--
**Pointwise Quadratic-Form Definiteness (`K_{++} ≤ 0 ≤ K_{--}`):**
On an infinite-dimensional Hilbert space (where uniform operator-norm convergence `H_ω → R_L`
fails), pointwise contraction `‖H_ω v‖ ≤ ‖v‖` together with a vector-dependent quadratic-form
remainder `|(⟪(H_ω - R_L - 2ω K_1) v, v⟫_ℂ).re| ≤ C_v ω²` on a dense invariant core (such as
`H^1(-L, L)`) already suffices to prove `Re ⟪K_1 v, v⟫ ≤ 0` on even eigenvectors and
`0 ≤ Re ⟪K_1 v, v⟫` on odd eigenvectors.
-/
theorem quadratic_form_parity_comb_blocks_definite
    (H : ℝ → E →L[ℂ] E) (R_L K_1 : E →L[ℂ] E) {ω₀ : ℝ} (hω₀ : 0 < ω₀) (v : E)
    (hContr : ∀ ω ∈ Set.Ioc (0 : ℝ) ω₀, ‖H ω v‖ ≤ ‖v‖)
    (hQuad : ∃ C_v : ℝ, 0 ≤ C_v ∧ ∀ ω ∈ Set.Ioc (0 : ℝ) ω₀,
      |(⟪(H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) v, v⟫_ℂ).re| ≤ C_v * ω ^ 2) :
    (R_L v = v → (⟪K_1 v, v⟫_ℂ).re ≤ 0) ∧
      (R_L v = -v → 0 ≤ (⟪K_1 v, v⟫_ℂ).re) := by
  obtain ⟨C_v, _hCv, hBound⟩ := hQuad
  have hIoc_mem : Set.Ioc (0 : ℝ) ω₀ ∈ 𝓝[>] (0 : ℝ) := Ioc_mem_nhdsGT hω₀
  constructor
  · intro hv
    have h_ev : ∀ᶠ ω in 𝓝[>] (0 : ℝ), (⟪K_1 v, v⟫_ℂ).re ≤ (C_v / 2) * ω := by
      refine Filter.eventually_of_mem hIoc_mem fun ω hω => ?_
      have hHle : (⟪H ω v, v⟫_ℂ).re ≤ ‖v‖ ^ 2 := by
        calc
          (⟪H ω v, v⟫_ℂ).re ≤ |(⟪H ω v, v⟫_ℂ).re| := le_abs_self _
          _ ≤ ‖⟪H ω v, v⟫_ℂ‖ := Complex.abs_re_le_norm _
          _ ≤ ‖H ω v‖ * ‖v‖ := norm_inner_le_norm _ _
          _ ≤ ‖v‖ * ‖v‖ := mul_le_mul_of_nonneg_right (hContr ω hω) (norm_nonneg v)
          _ = ‖v‖ ^ 2 := by ring
      have hsplit :
          H ω v = R_L v + ((2 * ω : ℝ) : ℂ) • K_1 v +
            (H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) v := by
        simp only [sub_apply, add_apply, smul_apply]
        abel
      have hin :
          (⟪H ω v, v⟫_ℂ).re =
            ‖v‖ ^ 2 + (2 * ω) * (⟪K_1 v, v⟫_ℂ).re +
              (⟪(H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) v, v⟫_ℂ).re := by
        conv_lhs => rw [hsplit, hv, inner_add_left, inner_add_left, Complex.add_re, Complex.add_re]
        have hself : (⟪v, v⟫_ℂ).re = ‖v‖ ^ 2 := by
          simpa using inner_self_eq_norm_sq (𝕜 := ℂ) v
        have hsm : (⟪((2 * ω : ℝ) : ℂ) • K_1 v, v⟫_ℂ).re = (2 * ω) * (⟪K_1 v, v⟫_ℂ).re := by
          rw [inner_smul_left, Complex.conj_ofReal, Complex.re_ofReal_mul]
        rw [hself, hsm]
      have hrem_lo := (abs_le.mp (hBound ω hω)).1
      have h2ω_le : (2 * ω) * (⟪K_1 v, v⟫_ℂ).re ≤ C_v * ω ^ 2 := by linarith
      have hpos_2ω : 0 < 2 * ω := by linarith [hω.1]
      exact le_of_mul_le_mul_left
        (by linarith [show 2 * ω * (C_v / 2 * ω) = C_v * ω ^ 2 by ring])
        hpos_2ω
    have h_lim : Tendsto (fun ω : ℝ => (C_v / 2) * ω) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
      have hc : Continuous (fun ω : ℝ => (C_v / 2) * ω) := continuous_const.mul continuous_id
      have h0 : ContinuousWithinAt (fun ω : ℝ => (C_v / 2) * ω) (Set.Ioi 0) 0 :=
        hc.continuousWithinAt
      simpa using h0.tendsto
    exact le_of_tendsto_of_tendsto tendsto_const_nhds h_lim h_ev
  · intro hv
    have h_ev : ∀ᶠ ω in 𝓝[>] (0 : ℝ), -((C_v / 2) * ω) ≤ (⟪K_1 v, v⟫_ℂ).re := by
      refine Filter.eventually_of_mem hIoc_mem fun ω hω => ?_
      have hHge : -‖v‖ ^ 2 ≤ (⟪H ω v, v⟫_ℂ).re := by
        have habs : |(⟪H ω v, v⟫_ℂ).re| ≤ ‖v‖ ^ 2 := by
          calc
            |(⟪H ω v, v⟫_ℂ).re| ≤ ‖⟪H ω v, v⟫_ℂ‖ := Complex.abs_re_le_norm _
            _ ≤ ‖H ω v‖ * ‖v‖ := norm_inner_le_norm _ _
            _ ≤ ‖v‖ * ‖v‖ := mul_le_mul_of_nonneg_right (hContr ω hω) (norm_nonneg v)
            _ = ‖v‖ ^ 2 := by ring
        linarith [(abs_le.mp habs).1]
      have hsplit :
          H ω v = R_L v + ((2 * ω : ℝ) : ℂ) • K_1 v +
            (H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) v := by
        simp only [sub_apply, add_apply, smul_apply]
        abel
      have hin :
          (⟪H ω v, v⟫_ℂ).re =
            -‖v‖ ^ 2 + (2 * ω) * (⟪K_1 v, v⟫_ℂ).re +
              (⟪(H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) v, v⟫_ℂ).re := by
        conv_lhs => rw [hsplit, hv, inner_add_left, inner_add_left, Complex.add_re, Complex.add_re]
        have hself : (⟪-v, v⟫_ℂ).re = -‖v‖ ^ 2 := by
          rw [inner_neg_left, Complex.neg_re]
          simpa using congrArg Neg.neg (inner_self_eq_norm_sq (𝕜 := ℂ) v)
        have hsm : (⟪((2 * ω : ℝ) : ℂ) • K_1 v, v⟫_ℂ).re = (2 * ω) * (⟪K_1 v, v⟫_ℂ).re := by
          rw [inner_smul_left, Complex.conj_ofReal, Complex.re_ofReal_mul]
        rw [hself, hsm]
      have hrem_hi := (abs_le.mp (hBound ω hω)).2
      have h2ω_ge : -(C_v * ω ^ 2) ≤ (2 * ω) * (⟪K_1 v, v⟫_ℂ).re := by linarith
      have hpos_2ω : 0 < 2 * ω := by linarith [hω.1]
      exact le_of_mul_le_mul_left
        (by linarith [show 2 * ω * (-((C_v / 2) * ω)) = -(C_v * ω ^ 2) by ring])
        hpos_2ω
    have h_lim : Tendsto (fun ω : ℝ => -((C_v / 2) * ω)) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
      have hc : Continuous (fun ω : ℝ => -((C_v / 2) * ω)) :=
        (continuous_const.mul continuous_id).neg
      have h0 : ContinuousWithinAt (fun ω : ℝ => -((C_v / 2) * ω)) (Set.Ioi 0) 0 :=
        hc.continuousWithinAt
      simpa using h0.tendsto
    exact le_of_tendsto_of_tendsto h_lim tendsto_const_nhds h_ev

/--
**Infinite-Dimensional Calkin / High-Frequency Norm Obstruction:**
Whenever `H` maps an infinite sequence of unit vectors `u m` (on which the reflection `R_L` acts
isometrically, `‖R_L (u m)‖ = 1`) to zero in norm (`‖H (u m)‖ → 0`, as holds for every compact
integral operator on `L^2(-L, L)` by Riemann–Lebesgue decay), the operator-norm distance obeys
`1 ≤ ‖H - R_L‖` and `1 - 2ω ‖K_1‖ ≤ ‖H - (R_L + 2ω K_1)‖`.
-/
theorem involution_sub_compact_mode_opNorm_lower_bound
    (H R_L K_1 : E →L[ℂ] E) {ω : ℝ} (hω : 0 ≤ ω)
    (u : ℕ → E) (hUnit : ∀ m : ℕ, ‖u m‖ = 1) (hEigen : ∀ m : ℕ, ‖R_L (u m)‖ = 1)
    (hCompact : Tendsto (fun m : ℕ => ‖H (u m)‖) atTop (𝓝 0)) :
    1 ≤ ‖H - R_L‖ ∧
      1 - (2 * ω) * ‖K_1‖ ≤ ‖H - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)‖ := by
  have hLower_m : ∀ m : ℕ, 1 - ‖H (u m)‖ ≤ ‖H - R_L‖ := by
    intro m
    have h_tri : ‖R_L (u m)‖ ≤ ‖H (u m)‖ + ‖(H - R_L) (u m)‖ := by
      have h_eq : R_L (u m) = H (u m) - (H - R_L) (u m) := by
        simp only [ContinuousLinearMap.sub_apply]
        abel
      calc
        ‖R_L (u m)‖ = ‖H (u m) - (H - R_L) (u m)‖ := by rw [h_eq]
        _ ≤ ‖H (u m)‖ + ‖(H - R_L) (u m)‖ := norm_sub_le _ _
    have h_op : ‖(H - R_L) (u m)‖ ≤ ‖H - R_L‖ := by
      calc
        ‖(H - R_L) (u m)‖ ≤ ‖H - R_L‖ * ‖u m‖ := (H - R_L).le_opNorm (u m)
        _ = ‖H - R_L‖ := by rw [hUnit m, mul_one]
    linarith [hEigen m]
  have hDist : 1 ≤ ‖H - R_L‖ := by
    have h_tend : Tendsto (fun m : ℕ => 1 - ‖H (u m)‖) atTop (𝓝 (1 - 0)) :=
      tendsto_const_nhds.sub hCompact
    rw [sub_zero] at h_tend
    exact le_of_tendsto_of_tendsto h_tend tendsto_const_nhds (Eventually.of_forall hLower_m)
  have hSplit :
      H - R_L = (H - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) + ((2 * ω : ℝ) : ℂ) • K_1 := by
    abel
  have hKnorm : ‖((2 * ω : ℝ) : ℂ) • K_1‖ = (2 * ω) * ‖K_1‖ := by
    rw [norm_smul, Complex.norm_real, Real.norm_of_nonneg (by linarith)]
  have hTri_op : ‖H - R_L‖ ≤ ‖H - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)‖ + (2 * ω) * ‖K_1‖ := by
    calc
      ‖H - R_L‖ = ‖(H - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)) + ((2 * ω : ℝ) : ℂ) • K_1‖ := by
        rw [hSplit]
      _ ≤ ‖H - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)‖ + ‖((2 * ω : ℝ) : ℂ) • K_1‖ :=
        norm_add_le _ _
      _ = ‖H - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)‖ + (2 * ω) * ‖K_1‖ := by rw [hKnorm]
  exact ⟨hDist, by linarith⟩

/--
**No-Go for Uniform Infinite-Dimensional Operator-Norm `O(ω²)` Expansion:**
If each `H ω` annihilates a high-frequency unit mode sequence `u m` with `‖R_L (u m)‖ = 1`, then
no finite constant `C₂` can satisfy the uniform operator-norm bound
`‖H ω - (R_L + 2ω K_1)‖ ≤ C₂ ω²` on `(0, ω₀]`. Hence on infinite-dimensional `L^2(-L, L)`,
the expansion `H_{ω,a} = R_L + 2ω K_1 + O(ω²)` holds in SOT / `H^1` quadratic forms (and on
every fixed finite-dimensional Galerkin projection `E_M`), never in full-space operator norm.
-/
theorem no_uniform_opNorm_quadratic_expansion_of_compact_modes
    (H : ℝ → E →L[ℂ] E) (R_L K_1 : E →L[ℂ] E) {ω₀ : ℝ} (hω₀ : 0 < ω₀)
    (u : ℕ → E) (hUnit : ∀ m : ℕ, ‖u m‖ = 1) (hEigen : ∀ m : ℕ, ‖R_L (u m)‖ = 1)
    (hCompact : ∀ ω ∈ Set.Ioc (0 : ℝ) ω₀, Tendsto (fun m : ℕ => ‖H ω (u m)‖) atTop (𝓝 0)) :
    ¬ ∃ C₂ : ℝ, ∀ ω ∈ Set.Ioc (0 : ℝ) ω₀,
      ‖H ω - (R_L + ((2 * ω : ℝ) : ℂ) • K_1)‖ ≤ C₂ * ω ^ 2 := by
  rintro ⟨C₂, hBound⟩
  have hIoc_mem : Set.Ioc (0 : ℝ) ω₀ ∈ 𝓝[>] (0 : ℝ) := Ioc_mem_nhdsGT hω₀
  have h_ev : ∀ᶠ ω in 𝓝[>] (0 : ℝ), 1 - (2 * ω) * ‖K_1‖ ≤ C₂ * ω ^ 2 := by
    refine Filter.eventually_of_mem hIoc_mem fun ω hω => ?_
    have hLow :=
      (involution_sub_compact_mode_opNorm_lower_bound (H ω) R_L K_1 hω.1.le u hUnit hEigen
        (hCompact ω hω)).2
    exact hLow.trans (hBound ω hω)
  have h_lhs : Tendsto (fun ω : ℝ => 1 - (2 * ω) * ‖K_1‖) (𝓝[>] (0 : ℝ)) (𝓝 1) := by
    have hc : Continuous (fun ω : ℝ => 1 - (2 * ω) * ‖K_1‖) :=
      continuous_const.sub ((continuous_const.mul continuous_id).mul continuous_const)
    have h0 : ContinuousWithinAt (fun ω : ℝ => 1 - (2 * ω) * ‖K_1‖) (Set.Ioi 0) 0 :=
      hc.continuousWithinAt
    simpa using h0.tendsto
  have h_rhs : Tendsto (fun ω : ℝ => C₂ * ω ^ 2) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    have hc : Continuous (fun ω : ℝ => C₂ * ω ^ 2) :=
      continuous_const.mul (continuous_id.pow 2)
    have h0 : ContinuousWithinAt (fun ω : ℝ => C₂ * ω ^ 2) (Set.Ioi 0) 0 := hc.continuousWithinAt
    simpa using h0.tendsto
  have h10 : (1 : ℝ) ≤ 0 := le_of_tendsto_of_tendsto h_lhs h_rhs h_ev
  linarith

end OperatorCombExpansion

end HilbertPolya.ParityCombExpansion
