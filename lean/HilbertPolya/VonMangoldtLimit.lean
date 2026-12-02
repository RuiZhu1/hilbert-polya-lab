import Mathlib.NumberTheory.ArithmeticFunction.VonMangoldt
import Mathlib.Data.Nat.Factorization.PrimePow
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv

/-!
# Singular Limit `ω → 0+` of Suzuki's Arithmetic Coefficient `c_ω(n)`

Formal proof of the von Mangoldt prime comb emergence theorem (Hard Problem A):
For every natural number `n ≥ 2`, Suzuki's Jordan-totient coefficient
`c_ω(n) := n^ω * ∏ p ∈ n.primeFactors, (1 - p^{-2ω})`
satisfies
`lim_{ω → 0+} c_ω(n) / (2 * ω) = Λ(n)`,
where `Λ = ArithmeticFunction.vonMangoldt` is the von Mangoldt function:
- If `n = p^m` (`IsPrimePow n`), the single factor yields `Real.log p`.
- If `¬ IsPrimePow n` (`2 ≤ n`), `n.primeFactors` has at least two distinct primes `p ≠ q`,
  so dividing by `2 * ω` leaves an extra factor `(1 - q^{-2ω}) → 0`, annihilating all
  multi-prime composites (`6, 10, 12, 14, 15, 30, ...`) in the `ω → 0+` limit.
-/

namespace HilbertPolya.VonMangoldtLimit

open Filter Topology
open scoped ArithmeticFunction

/-- Suzuki's arithmetic coefficient `c_ω(n) = n^ω * ∏_{p | n} (1 - p^{-2ω})`. -/
noncomputable def cOmega (n : ℕ) (ω : ℝ) : ℝ :=
  (n : ℝ) ^ ω * ∏ p ∈ n.primeFactors, (1 - (p : ℝ) ^ (-2 * ω))

lemma cOmega_nonneg {n : ℕ} {ω : ℝ} (hω : 0 ≤ ω) : 0 ≤ cOmega n ω := by
  unfold cOmega
  refine mul_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) ω) ?_
  refine Finset.prod_nonneg fun p hp => sub_nonneg.mpr ?_
  have hp_ge_one : (1 : ℝ) ≤ (p : ℝ) := by
    exact_mod_cast (Nat.prime_of_mem_primeFactors hp).one_lt.le
  exact Real.rpow_le_one_of_one_le_of_nonpos hp_ge_one (by linarith)

/-- For any positive real `a`, `((1 - a ^ (-2 * ω)) / (2 * ω)) → Real.log a` as `ω → 0+`. -/
lemma tendsto_one_sub_rpow_neg_two_div {a : ℝ} (ha : 0 < a) :
    Tendsto (fun ω : ℝ => (1 - a ^ (-2 * ω)) / (2 * ω)) (𝓝[>] 0) (𝓝 (Real.log a)) := by
  have h_deriv : HasDerivAt (fun x : ℝ => a ^ (-2 * x)) (-2 * Real.log a) 0 := by
    have h1 : HasDerivAt (fun x : ℝ => a ^ x) (a ^ (-2 * (0 : ℝ)) * Real.log a) (-2 * (0 : ℝ)) :=
      (Real.hasStrictDerivAt_const_rpow ha (-2 * (0 : ℝ))).hasDerivAt
    have h2 : HasDerivAt (fun x : ℝ => -2 * x) (-2) 0 := by
      simpa using (hasDerivAt_id (0 : ℝ)).const_mul (-2 : ℝ)
    have hcomp : HasDerivAt (fun x : ℝ => a ^ (-2 * x)) (a ^ (-2 * (0 : ℝ)) * Real.log a * (-2)) 0 :=
      h1.comp 0 h2
    have hval : a ^ (-2 * (0 : ℝ)) * Real.log a * (-2) = -2 * Real.log a := by
      simp [mul_comm]
    rwa [hval] at hcomp
  have h_slope : Tendsto (fun ω : ℝ => ω⁻¹ * (a ^ (-2 * ω) - 1)) (𝓝[≠] 0) (𝓝 (-2 * Real.log a)) := by
    simpa [sub_zero, smul_eq_mul, Real.rpow_zero] using h_deriv.tendsto_slope_zero
  have h_scaled :
      Tendsto (fun ω : ℝ => (-1 / 2 : ℝ) * (ω⁻¹ * (a ^ (-2 * ω) - 1)))
        (𝓝[≠] 0) (𝓝 ((-1 / 2 : ℝ) * (-2 * Real.log a))) :=
    h_slope.const_mul (-1 / 2 : ℝ)
  have h_lim : (-1 / 2 : ℝ) * (-2 * Real.log a) = Real.log a := by ring
  rw [h_lim] at h_scaled
  refine (h_scaled.mono_left (nhdsWithin_mono (0 : ℝ) fun _ hx => ne_of_gt hx)).congr' ?_
  refine Filter.eventually_of_mem self_mem_nhdsWithin fun ω (hω : 0 < ω) => ?_
  have hω_ne : ω ≠ 0 := ne_of_gt hω
  field_simp [hω_ne]
  ring

/-- For any positive real `a`, `1 - a ^ (-2 * ω) → 0` as `ω → 0+`. -/
lemma tendsto_one_sub_rpow_neg_two_zero {a : ℝ} (ha : 0 < a) :
    Tendsto (fun ω : ℝ => 1 - a ^ (-2 * ω)) (𝓝[>] 0) (𝓝 0) := by
  have h_cont : ContinuousAt (fun ω : ℝ => 1 - a ^ (-2 * ω)) 0 := by
    refine continuousAt_const.sub ?_
    exact (Real.continuousAt_const_rpow ha.ne').comp (continuousAt_const.mul continuousAt_id)
  have h0 : (fun ω : ℝ => 1 - a ^ (-2 * ω)) 0 = 0 := by simp
  have ht : Tendsto (fun ω : ℝ => 1 - a ^ (-2 * ω)) (𝓝[>] (0 : ℝ)) (𝓝 ((fun ω : ℝ => 1 - a ^ (-2 * ω)) 0)) :=
    h_cont.continuousWithinAt
  rwa [h0] at ht

/-- `(n : ℝ) ^ ω → 1` as `ω → 0+` when `n ≠ 0`. -/
lemma tendsto_nat_rpow_zero {n : ℕ} (hn : n ≠ 0) :
    Tendsto (fun ω : ℝ => (n : ℝ) ^ ω) (𝓝[>] 0) (𝓝 1) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
  have h_cont : ContinuousAt (fun ω : ℝ => (n : ℝ) ^ ω) 0 :=
    Real.continuousAt_const_rpow hn_pos.ne'
  have h0 : (n : ℝ) ^ (0 : ℝ) = 1 := Real.rpow_zero (n : ℝ)
  rw [← h0]
  exact h_cont.continuousWithinAt

/-- Exact `ω → 0+` limit for prime powers `n` (`IsPrimePow n`). -/
theorem tendsto_cOmega_div_two_omega_primePow {n : ℕ} (hpp : IsPrimePow n) :
    Tendsto (fun ω : ℝ => cOmega n ω / (2 * ω)) (𝓝[>] 0) (𝓝 (Λ n)) := by
  have hn_ne_zero : n ≠ 0 := hpp.ne_zero
  have hn_ne_one : n ≠ 1 := hpp.ne_one
  have hcard : n.primeFactors.card = 1 := isPrimePow_iff_card_primeFactors_eq_one.mp hpp
  obtain ⟨p, hp_eq⟩ := Finset.card_eq_one.mp hcard
  have hp_mem : p ∈ n.primeFactors := by simp [hp_eq]
  have hp_prime : p.Prime := Nat.prime_of_mem_primeFactors hp_mem
  have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr hp_prime.pos
  have h_minFac_mem : n.minFac ∈ n.primeFactors :=
    Nat.mem_primeFactors.mpr ⟨Nat.minFac_prime hn_ne_one, Nat.minFac_dvd n, hn_ne_zero⟩
  have h_minFac_eq : n.minFac = p := by simpa [hp_eq] using h_minFac_mem
  have h_lam : Λ n = Real.log p := by
    simp [ArithmeticFunction.vonMangoldt_apply, hpp, h_minFac_eq]
  rw [h_lam]
  have h_eq :
      (fun ω : ℝ => cOmega n ω / (2 * ω)) =
        fun ω : ℝ => (n : ℝ) ^ ω * ((1 - (p : ℝ) ^ (-2 * ω)) / (2 * ω)) := by
    ext ω
    unfold cOmega
    rw [hp_eq, Finset.prod_singleton]
    ring
  rw [h_eq]
  simpa using (tendsto_nat_rpow_zero hn_ne_zero).mul (tendsto_one_sub_rpow_neg_two_div hp_pos)

/-- Exact `ω → 0+` annihilation for multi-prime composites (`2 ≤ n` and `¬ IsPrimePow n`). -/
theorem tendsto_cOmega_div_two_omega_composite {n : ℕ} (hn : 2 ≤ n) (hnpp : ¬ IsPrimePow n) :
    Tendsto (fun ω : ℝ => cOmega n ω / (2 * ω)) (𝓝[>] 0) (𝓝 0) := by
  have hn_ne_zero : n ≠ 0 := by omega
  have h_nontriv : n.primeFactors.Nontrivial :=
    (Nat.not_isPrimePow_iff_nontrivial_of_two_le hn).mp hnpp
  obtain ⟨p, hp_mem, q, hq_mem, hpq⟩ := h_nontriv
  have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr (Nat.prime_of_mem_primeFactors hp_mem).pos
  have hq_pos : (0 : ℝ) < (q : ℝ) := Nat.cast_pos.mpr (Nat.prime_of_mem_primeFactors hq_mem).pos
  have hq_erase : q ∈ n.primeFactors.erase p := Finset.mem_erase.mpr ⟨hpq.symm, hq_mem⟩
  have h_eq :
      (fun ω : ℝ => cOmega n ω / (2 * ω)) =
        fun ω : ℝ =>
          (n : ℝ) ^ ω *
            (((1 - (p : ℝ) ^ (-2 * ω)) / (2 * ω)) *
              ((1 - (q : ℝ) ^ (-2 * ω)) *
                ∏ r ∈ (n.primeFactors.erase p).erase q, (1 - (r : ℝ) ^ (-2 * ω)))) := by
    ext ω
    unfold cOmega
    rw [← Finset.mul_prod_erase n.primeFactors (fun r => 1 - (r : ℝ) ^ (-2 * ω)) hp_mem]
    rw [← Finset.mul_prod_erase (n.primeFactors.erase p) (fun r => 1 - (r : ℝ) ^ (-2 * ω)) hq_erase]
    ring
  rw [h_eq]
  have h_tail :
      Tendsto (fun ω : ℝ => ∏ r ∈ (n.primeFactors.erase p).erase q, (1 - (r : ℝ) ^ (-2 * ω)))
        (𝓝[>] 0) (𝓝 (∏ _r ∈ (n.primeFactors.erase p).erase q, (0 : ℝ))) := by
    refine tendsto_finsetProd _ fun r hr => ?_
    have hr_mem : r ∈ n.primeFactors := Finset.mem_of_mem_erase (Finset.mem_of_mem_erase hr)
    have hr_pos : (0 : ℝ) < (r : ℝ) := Nat.cast_pos.mpr (Nat.prime_of_mem_primeFactors hr_mem).pos
    exact tendsto_one_sub_rpow_neg_two_zero hr_pos
  have h_prod :
      Tendsto
        (fun ω : ℝ =>
          (n : ℝ) ^ ω *
            (((1 - (p : ℝ) ^ (-2 * ω)) / (2 * ω)) *
              ((1 - (q : ℝ) ^ (-2 * ω)) *
                ∏ r ∈ (n.primeFactors.erase p).erase q, (1 - (r : ℝ) ^ (-2 * ω)))))
        (𝓝[>] 0)
        (𝓝 (1 * (Real.log p * (0 * ∏ _r ∈ (n.primeFactors.erase p).erase q, (0 : ℝ))))) :=
    (tendsto_nat_rpow_zero hn_ne_zero).mul
      ((tendsto_one_sub_rpow_neg_two_div hp_pos).mul
        ((tendsto_one_sub_rpow_neg_two_zero hq_pos).mul h_tail))
  simpa using h_prod

/--
Main Theorem (Hard Problem A):
For every integer `n ≥ 2`, Suzuki's rescaled arithmetic coefficient satisfies
`c_ω(n) / (2 * ω) → Λ(n)` as `ω → 0+`.
-/
theorem tendsto_cOmega_div_two_omega_eq_vonMangoldt (n : ℕ) (hn : 2 ≤ n) :
    Tendsto (fun ω : ℝ => cOmega n ω / (2 * ω)) (𝓝[>] 0) (𝓝 (Λ n)) := by
  by_cases hpp : IsPrimePow n
  · exact tendsto_cOmega_div_two_omega_primePow hpp
  · rw [ArithmeticFunction.vonMangoldt_eq_zero_iff.mpr hpp]
    exact tendsto_cOmega_div_two_omega_composite hn hpp

end HilbertPolya.VonMangoldtLimit
