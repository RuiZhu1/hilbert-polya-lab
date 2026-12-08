import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.LinearAlgebra.Dimension.Finrank

/-!
# Multi-Channel Seesaw Deflation, Fixed-Rank Ceiling & Coupled Scaling (`SeesawReduction.lean`)

Strictly unconditional (zero assumption on zeta/L zeros, zero reference to external conjecture
modules) operator-theoretic backbone for Route 2:

1. **Orthogonal Seesaw Block-Schur Contraction Engine:**
   - `orthProj_pythagoras`: `⟪P x, (1 - P) x⟫_ℂ = 0` and `‖x‖^2 = ‖P x‖^2 + ‖(1 - P) x‖^2`.
   - `two_by_two_symm_quad_bound`: Exact quadratic form bound for a `2 × 2` symmetric majorant
     with `b^2 ≤ (μ - a)(μ - d)`.
   - `opNorm_bound_of_orthProj_block_schur`: Transfers block bounds across `P ⊕ (1 - P)` to `‖T x‖ ≤ μ ‖x‖`.
   - `strict_contraction_of_seesaw_deflation`: Strict Schur inequality `b^2 < (1 - a)(1 - (d_cusp + d_smooth))`
     yields a strict Hilbert-space contraction `r < 1`.
   - `proj_compl_image_le_residual`: Complement coupling `‖Q (T (u p))‖` is bounded by the Ritz residual
     `‖T (u p) - ∑ q, A_{qp} u_q‖`.
   - `selfAdjoint_quad_alignment_bound`: Transfers quadratic-form deflation bounds across an alignment perturbation `δ`.

2. **Finite-Rank Auxiliary Channel Ceiling (Why Fixed `K` Cannot Reach `a → +∞`):**
   - `exists_nonzero_orth_to_K_channels`: Any `K` auxiliary channels leave a nonzero vector in any `(K + 1)`-dimensional subspace orthogonal to all `K` channels.
   - `rayleigh_lower_bound_on_pos_eigenmodes`: Uniform lower bound on Rayleigh quotients inside a span of eigenmodes with eigenvalues `≥ σ`.
   - `fixed_K_channel_deflation_lower_bound`: Any `K`-channel deflation on an operator possessing `K + 1` orthonormal eigenmodes `≥ σ` forces `‖Q (T (Q v))‖ ≥ σ ‖Q v‖`, blocking `s_cusp + d_defl ≤ 1` whenever `1 < s_cusp + σ`.
   - `channel_count_diverges_of_mode_accumulation`: Forces `K_used(n) → +∞` when modes accumulate past threshold.

3. **Covolume Seesaw Multiplicity Scaling (`grh-lean` Bridge):**
   - `covolume_seesaw_star_cancellation`: Formalizes `h_main` cancellation between upper and lower covolume bounds.
   - `seesaw_chain_length_lower_bound`: Derives `B * x^(1/2 - 8ε) ≤ m` from `B / m ≤ x^(8ε - 1/2)`.
   - `fixed_rank_seesaw_cannot_reach_rh_exponent`: Rules out any bounded-rank (`m(x) ≤ M₀`) seesaw achieving the `x^(8ε - 1/2)` exponent.

4. **Coupled `(ω → 0⁺, a → +∞)` Double-Scaling Law:**
   - `coupled_omega_schedule_contractive`: Shows `ω(a) = η / (1 + K_norm a)` maintains `2 ω(a) K_norm(a) < 1` while `ω(a) → 0⁺`.
-/

set_option autoImplicit false

namespace HilbertPolya.SeesawReduction

open Real Filter Topology
open scoped InnerProductSpace

/-! ### Part 1: Orthogonal Seesaw Block-Schur Contraction Engine -/

section BlockSchurEngine

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]

/--
Orthogonal projection decomposition: if `P` is idempotent (`P ∘L P = P`) and symmetric
(`⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ`), then `P x ⟂ (1 - P) x` and `‖x‖ ^ 2 = ‖P x‖ ^ 2 + ‖(1 - P) x‖ ^ 2`.
-/
theorem orthProj_pythagoras (P : H →L[ℂ] H) (hIdem : P ∘L P = P)
    (hSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ) (x : H) :
    ⟪P x, (1 - P) x⟫_ℂ = 0 ∧ ‖x‖ ^ 2 = ‖P x‖ ^ 2 + ‖(1 - P) x‖ ^ 2 := by
  have hIdem_x : P (P x) = P x := by
    simpa [ContinuousLinearMap.comp_apply] using congrArg (fun op : H →L[ℂ] H => op x) hIdem
  have horth : ⟪P x, (1 - P) x⟫_ℂ = 0 := by
    calc
      ⟪P x, (1 - P) x⟫_ℂ = ⟪P x, x - P x⟫_ℂ := rfl
      _ = ⟪P x, x⟫_ℂ - ⟪P x, P x⟫_ℂ := inner_sub_right _ _ _
      _ = ⟪P (P x), x⟫_ℂ - ⟪P x, P x⟫_ℂ := by rw [hIdem_x]
      _ = ⟪P x, P x⟫_ℂ - ⟪P x, P x⟫_ℂ := by rw [hSymm (P x) x]
      _ = 0 := sub_self _
  have horth2 : ⟪(1 - P) x, P x⟫_ℂ = 0 := by
    rw [← inner_conj_symm, horth, map_zero]
  have hx_split : x = P x + (1 - P) x := by
    change x = P x + (x - P x)
    abel
  have hre1 : (⟪x, x⟫_ℂ).re = ‖x‖ ^ 2 := by
    simpa using (inner_self_eq_norm_sq (𝕜 := ℂ) x)
  have hre2 : (⟪P x, P x⟫_ℂ).re = ‖P x‖ ^ 2 := by
    simpa using (inner_self_eq_norm_sq (𝕜 := ℂ) (P x))
  have hre3 : (⟪(1 - P) x, (1 - P) x⟫_ℂ).re = ‖(1 - P) x‖ ^ 2 := by
    simpa using (inner_self_eq_norm_sq (𝕜 := ℂ) ((1 - P) x))
  have hexp : ⟪x, x⟫_ℂ = ⟪P x, P x⟫_ℂ + ⟪(1 - P) x, (1 - P) x⟫_ℂ := by
    conv_lhs => rw [hx_split]
    rw [inner_add_left, inner_add_right, inner_add_right, horth, horth2, add_zero, zero_add]
  have hre := congrArg Complex.re hexp
  rw [Complex.add_re, hre1, hre2, hre3] at hre
  exact ⟨horth, hre⟩

/--
Exact `2 × 2` symmetric spectral majorant inequality:
if `0 ≤ a, b, d`, `a < μ`, `d < μ`, and `b^2 ≤ (μ - a)(μ - d)`, then the norm of the
`2 × 2` matrix `[[a, b], [b, d]]` is at most `μ`.
-/
theorem two_by_two_symm_quad_bound {a b d μ ξ η : ℝ}
    (ha : 0 ≤ a) (_hb : 0 ≤ b) (hd : 0 ≤ d) (haμ : a < μ) (hdμ : d < μ)
    (hdet : b ^ 2 ≤ (μ - a) * (μ - d)) :
    (a * ξ + b * η) ^ 2 + (b * ξ + d * η) ^ 2 ≤ μ ^ 2 * (ξ ^ 2 + η ^ 2) := by
  set N11 : ℝ := μ ^ 2 - a ^ 2 - b ^ 2
  set N12 : ℝ := -b * (a + d)
  set N22 : ℝ := μ ^ 2 - d ^ 2 - b ^ 2
  have hdiff :
      μ ^ 2 * (ξ ^ 2 + η ^ 2) - ((a * ξ + b * η) ^ 2 + (b * ξ + d * η) ^ 2) =
        N11 * ξ ^ 2 + 2 * N12 * ξ * η + N22 * η ^ 2 := by
    dsimp [N11, N12, N22]
    ring
  have hN11_lb : (μ - a) * (a + d) ≤ N11 := by
    dsimp [N11]
    nlinarith [hdet]
  have hN22_lb : (μ - d) * (a + d) ≤ N22 := by
    dsimp [N22]
    nlinarith [hdet]
  have hN11_nonneg : 0 ≤ N11 :=
    le_trans (mul_nonneg (sub_nonneg.mpr haμ.le) (add_nonneg ha hd)) hN11_lb
  have hN22_nonneg : 0 ≤ N22 :=
    le_trans (mul_nonneg (sub_nonneg.mpr hdμ.le) (add_nonneg ha hd)) hN22_lb
  have hquad_nonneg : 0 ≤ N11 * ξ ^ 2 + 2 * N12 * ξ * η + N22 * η ^ 2 := by
    rcases eq_or_lt_of_le hN11_nonneg with hN11_eq | hN11_pos
    · have had_zero : (μ - a) * (a + d) = 0 := by nlinarith
      have ha_d_zero : a + d = 0 := by
        rcases mul_eq_zero.mp had_zero with hμa | had0
        · exfalso; linarith
        · exact had0
      have ha0 : a = 0 := by linarith
      have hd0 : d = 0 := by linarith
      have hN12_0 : N12 = 0 := by dsimp [N12]; rw [ha0, hd0]; ring
      rw [← hN11_eq, hN12_0]
      nlinarith [sq_nonneg η, hN22_nonneg]
    · have hprod_id :
          N11 * (N11 * ξ ^ 2 + 2 * N12 * ξ * η + N22 * η ^ 2) =
            (N11 * ξ + N12 * η) ^ 2 +
              ((μ - a) * (μ - d) - b ^ 2) * ((μ + a) * (μ + d) - b ^ 2) * η ^ 2 := by
        dsimp [N11, N12, N22]
        ring
      have hfac1 : 0 ≤ (μ - a) * (μ - d) - b ^ 2 := sub_nonneg.mpr hdet
      have hfac2 : 0 ≤ (μ + a) * (μ + d) - b ^ 2 := by
        have hma : μ - a ≤ μ + a := by linarith
        have hmd : μ - d ≤ μ + d := by linarith
        have hmul : (μ - a) * (μ - d) ≤ (μ + a) * (μ + d) :=
          mul_le_mul hma hmd (sub_nonneg.mpr hdμ.le) (by linarith)
        linarith
      have hsq_pos :
          0 ≤ (N11 * ξ + N12 * η) ^ 2 +
            ((μ - a) * (μ - d) - b ^ 2) * ((μ + a) * (μ + d) - b ^ 2) * η ^ 2 :=
        add_nonneg (sq_nonneg _) (mul_nonneg (mul_nonneg hfac1 hfac2) (sq_nonneg η))
      rw [← hprod_id] at hsq_pos
      nlinarith
  linarith [hdiff, hquad_nonneg]

/--
Block-Schur operator norm transfer across an orthogonal projection `P` and its complement `Q = 1 - P`:
bounded blocks `(a, b; b, d)` with `b^2 ≤ (μ - a)(μ - d)` enforce `‖T x‖ ≤ μ ‖x‖`.
-/
theorem opNorm_bound_of_orthProj_block_schur (T P : H →L[ℂ] H)
    (hIdem : P ∘L P = P) (hSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    {a b d μ : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hd : 0 ≤ d) (haμ : a < μ) (hdμ : d < μ)
    (hdet : b ^ 2 ≤ (μ - a) * (μ - d))
    (hPP : ∀ x : H, ‖P (T (P x))‖ ≤ a * ‖P x‖)
    (hPQ : ∀ x : H, ‖P (T ((1 - P) x))‖ ≤ b * ‖(1 - P) x‖)
    (hQP : ∀ x : H, ‖(1 - P) (T (P x))‖ ≤ b * ‖P x‖)
    (hQQ : ∀ x : H, ‖(1 - P) (T ((1 - P) x))‖ ≤ d * ‖(1 - P) x‖) :
    ∀ x : H, ‖T x‖ ≤ μ * ‖x‖ := by
  intro x
  set Q : H →L[ℂ] H := 1 - P
  have hx_split : x = P x + Q x := by
    change x = P x + (x - P x)
    abel
  have hTx_split : T x = T (P x) + T (Q x) := by
    conv_lhs => rw [hx_split]
    exact map_add T (P x) (Q x)
  have hPT : ‖P (T x)‖ ≤ a * ‖P x‖ + b * ‖Q x‖ := by
    have h1 : P (T x) = P (T (P x)) + P (T (Q x)) := by
      rw [hTx_split, map_add]
    calc
      ‖P (T x)‖ = ‖P (T (P x)) + P (T (Q x))‖ := by rw [h1]
      _ ≤ ‖P (T (P x))‖ + ‖P (T (Q x))‖ := norm_add_le _ _
      _ ≤ a * ‖P x‖ + b * ‖Q x‖ := add_le_add (hPP x) (hPQ x)
  have hQT : ‖Q (T x)‖ ≤ b * ‖P x‖ + d * ‖Q x‖ := by
    have h1 : Q (T x) = Q (T (P x)) + Q (T (Q x)) := by
      rw [hTx_split, map_add]
    calc
      ‖Q (T x)‖ = ‖Q (T (P x)) + Q (T (Q x))‖ := by rw [h1]
      _ ≤ ‖Q (T (P x))‖ + ‖Q (T (Q x))‖ := norm_add_le _ _
      _ ≤ b * ‖P x‖ + d * ‖Q x‖ := add_le_add (hQP x) (hQQ x)
  have hpyth_Tx := (orthProj_pythagoras P hIdem hSymm (T x)).2
  have hpyth_x := (orthProj_pythagoras P hIdem hSymm x).2
  have hsq1 : ‖P (T x)‖ ^ 2 ≤ (a * ‖P x‖ + b * ‖Q x‖) ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) hPT 2
  have hsq2 : ‖Q (T x)‖ ^ 2 ≤ (b * ‖P x‖ + d * ‖Q x‖) ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) hQT 2
  have h2x2 :
      (a * ‖P x‖ + b * ‖Q x‖) ^ 2 + (b * ‖P x‖ + d * ‖Q x‖) ^ 2 ≤
        μ ^ 2 * (‖P x‖ ^ 2 + ‖Q x‖ ^ 2) :=
    two_by_two_symm_quad_bound ha hb hd haμ hdμ hdet
  have hsq_final : ‖T x‖ ^ 2 ≤ (μ * ‖x‖) ^ 2 := by
    calc
      ‖T x‖ ^ 2 = ‖P (T x)‖ ^ 2 + ‖Q (T x)‖ ^ 2 := hpyth_Tx
      _ ≤ (a * ‖P x‖ + b * ‖Q x‖) ^ 2 + (b * ‖P x‖ + d * ‖Q x‖) ^ 2 := add_le_add hsq1 hsq2
      _ ≤ μ ^ 2 * (‖P x‖ ^ 2 + ‖Q x‖ ^ 2) := h2x2
      _ = μ ^ 2 * ‖x‖ ^ 2 := by rw [← hpyth_x]
      _ = (μ * ‖x‖) ^ 2 := by ring
  have hμ_pos : 0 ≤ μ := le_trans ha haμ.le
  nlinarith [norm_nonneg (T x), mul_nonneg hμ_pos (norm_nonneg x), hsq_final]

/--
**Route 2 Strict Contraction via Multi-Channel Seesaw Deflation:**
If `‖A_K‖ ≤ a < 1`, `‖Q T Q‖ ≤ d_cusp + d_smooth < 1`, and the channel coupling `b`
satisfies `b^2 < (1 - a)(1 - (d_cusp + d_smooth))`, then `T` is a strict contraction (`r < 1`).
-/
theorem strict_contraction_of_seesaw_deflation (T P : H →L[ℂ] H)
    (hIdem : P ∘L P = P) (hSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    {a b d_cusp d_smooth : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ d_cusp) (hs : 0 ≤ d_smooth)
    (ha1 : a < 1) (hd1 : d_cusp + d_smooth < 1)
    (hdet : b ^ 2 < (1 - a) * (1 - (d_cusp + d_smooth)))
    (hPP : ∀ x : H, ‖P (T (P x))‖ ≤ a * ‖P x‖)
    (hPQ : ∀ x : H, ‖P (T ((1 - P) x))‖ ≤ b * ‖(1 - P) x‖)
    (hQP : ∀ x : H, ‖(1 - P) (T (P x))‖ ≤ b * ‖P x‖)
    (hQQ : ∀ x : H, ‖(1 - P) (T ((1 - P) x))‖ ≤ (d_cusp + d_smooth) * ‖(1 - P) x‖) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ := by
  set d : ℝ := d_cusp + d_smooth
  have hd : 0 ≤ d := add_nonneg hc hs
  have hgap1 : 0 < 1 - a := sub_pos.mpr ha1
  have hgap2 : 0 < 1 - d := sub_pos.mpr hd1
  have hgap_sum : 0 < 2 - a - d := by linarith
  have hdet_pos : 0 < (1 - a) * (1 - d) - b ^ 2 := sub_pos.mpr hdet
  set δ : ℝ :=
    min ((1 - a) / 2) (min ((1 - d) / 2) (((1 - a) * (1 - d) - b ^ 2) / (2 * (2 - a - d))))
  have hδ1 : 0 < (1 - a) / 2 := half_pos hgap1
  have hδ2 : 0 < (1 - d) / 2 := half_pos hgap2
  have hδ3 : 0 < ((1 - a) * (1 - d) - b ^ 2) / (2 * (2 - a - d)) :=
    div_pos hdet_pos (by positivity)
  have _hδ_pos : 0 < δ := lt_min hδ1 (lt_min hδ2 hδ3)
  have hδ_le1 : δ ≤ (1 - a) / 2 := min_le_left _ _
  have hδ_le2 : δ ≤ (1 - d) / 2 := le_trans (min_le_right _ _) (min_le_left _ _)
  have hδ_le3 : δ ≤ ((1 - a) * (1 - d) - b ^ 2) / (2 * (2 - a - d)) :=
    le_trans (min_le_right _ _) (min_le_right _ _)
  set μ : ℝ := 1 - δ
  have hμ1 : μ < 1 := by linarith
  have haμ : a < μ := by dsimp [μ]; linarith
  have hdμ : d < μ := by dsimp [μ]; linarith
  have hδ_mul : δ * (2 - a - d) ≤ ((1 - a) * (1 - d) - b ^ 2) / 2 := by
    have := mul_le_mul_of_nonneg_right hδ_le3 hgap_sum.le
    calc
      δ * (2 - a - d) ≤ ((1 - a) * (1 - d) - b ^ 2) / (2 * (2 - a - d)) * (2 - a - d) := this
      _ = ((1 - a) * (1 - d) - b ^ 2) / 2 := by
        have hne : 2 - a - d ≠ 0 := hgap_sum.ne'
        field_simp [hne]
  have hdet_μ : b ^ 2 ≤ (μ - a) * (μ - d) := by
    have hid : (μ - a) * (μ - d) = (1 - a) * (1 - d) - δ * (2 - a - d) + δ ^ 2 := by
      dsimp [μ]; ring
    nlinarith [sq_nonneg δ, hδ_mul, hdet_pos]
  refine ⟨μ, hμ1, ?_⟩
  exact opNorm_bound_of_orthProj_block_schur T P hIdem hSymm ha hb hd haμ hdμ hdet_μ hPP hPQ hQP hQQ

/--
Ritz residual bound for complement coupling:
if `u_1, …, u_K ∈ ran(P)`, then `‖(1 - P)(T u_p)‖ ≤ ‖T u_p - ∑ q, A_{qp} u_q‖`.
-/
theorem proj_compl_image_le_residual {K : ℕ} (T P : H →L[ℂ] H)
    (hIdem : P ∘L P = P) (hSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (u : Fin K → H) (hu : ∀ p : Fin K, P (u p) = u p) (A_mat : Fin K → Fin K → ℂ) :
    ∀ p : Fin K, ‖(1 - P) (T (u p))‖ ≤ ‖T (u p) - ∑ q : Fin K, A_mat q p • u q‖ := by
  intro p
  set Q : H →L[ℂ] H := 1 - P
  have hQu : ∀ q : Fin K, Q (u q) = 0 := fun q => by
    change u q - P (u q) = 0
    rw [hu q, sub_self]
  have hQ_res : Q (T (u p) - ∑ q : Fin K, A_mat q p • u q) = Q (T (u p)) := by
    rw [map_sub, map_sum]
    have hsum0 : ∑ q : Fin K, Q (A_mat q p • u q) = 0 := by
      refine Finset.sum_eq_zero fun q _ => ?_
      rw [map_smul, hQu q, smul_zero]
    rw [hsum0, sub_zero]
  have hpyth := (orthProj_pythagoras P hIdem hSymm (T (u p) - ∑ q : Fin K, A_mat q p • u q)).2
  have hsq : ‖Q (T (u p))‖ ^ 2 ≤ ‖T (u p) - ∑ q : Fin K, A_mat q p • u q‖ ^ 2 := by
    rw [← hQ_res]
    linarith [sq_nonneg ‖P (T (u p) - ∑ q : Fin K, A_mat q p • u q)‖, hpyth]
  nlinarith [norm_nonneg (Q (T (u p))), norm_nonneg (T (u p) - ∑ q : Fin K, A_mat q p • u q), hsq]

/--
Alignment stability for symmetric quadratic forms:
if `v = v_perp + v_par` with `‖v_perp‖ ≤ 1` and `‖v_par‖ ≤ δ`, then
`|Re ⟪S v, v⟫| ≤ |Re ⟪S v_perp, v_perp⟫| + ‖S‖ (2δ + δ^2)`.
-/
theorem selfAdjoint_quad_alignment_bound (S : H →L[ℂ] H)
    (hSymm : ∀ x y : H, ⟪S x, y⟫_ℂ = ⟪x, S y⟫_ℂ)
    {M_norm δ d_defl : ℝ} (hM : 0 ≤ M_norm) (hδ : 0 ≤ δ)
    (hNorm : ∀ x : H, ‖S x‖ ≤ M_norm * ‖x‖)
    {v v_perp v_par : H} (hv : v = v_perp + v_par)
    (hperp : ‖v_perp‖ ≤ 1) (hpar : ‖v_par‖ ≤ δ)
    (hdefl : |(⟪S v_perp, v_perp⟫_ℂ).re| ≤ d_defl) :
    |(⟪S v, v⟫_ℂ).re| ≤ d_defl + M_norm * (2 * δ + δ ^ 2) := by
  have hcross_re : (⟪S v_perp, v_par⟫_ℂ).re = (⟪S v_par, v_perp⟫_ℂ).re := by
    rw [hSymm v_perp v_par, ← inner_conj_symm, Complex.conj_re]
  have hexp :
      ⟪S v, v⟫_ℂ =
        ⟪S v_perp, v_perp⟫_ℂ + ⟪S v_perp, v_par⟫_ℂ + ⟪S v_par, v_perp⟫_ℂ + ⟪S v_par, v_par⟫_ℂ := by
    rw [hv, map_add, inner_add_left, inner_add_right, inner_add_right]
    ring
  have hre :
      (⟪S v, v⟫_ℂ).re =
        (⟪S v_perp, v_perp⟫_ℂ).re + 2 * (⟪S v_par, v_perp⟫_ℂ).re + (⟪S v_par, v_par⟫_ℂ).re := by
    have h1 := congrArg Complex.re hexp
    simp only [Complex.add_re] at h1
    linarith
  have h_cross_abs : |(⟪S v_par, v_perp⟫_ℂ).re| ≤ M_norm * δ := by
    calc
      |(⟪S v_par, v_perp⟫_ℂ).re| ≤ ‖⟪S v_par, v_perp⟫_ℂ‖ := Complex.abs_re_le_norm _
      _ ≤ ‖S v_par‖ * ‖v_perp‖ := norm_inner_le_norm _ _
      _ ≤ (M_norm * δ) * 1 := by
        refine mul_le_mul (le_trans (hNorm v_par) (mul_le_mul_of_nonneg_left hpar hM)) hperp
          (norm_nonneg _) (mul_nonneg hM hδ)
      _ = M_norm * δ := mul_one _
  have h_par_abs : |(⟪S v_par, v_par⟫_ℂ).re| ≤ M_norm * δ ^ 2 := by
    calc
      |(⟪S v_par, v_par⟫_ℂ).re| ≤ ‖⟪S v_par, v_par⟫_ℂ‖ := Complex.abs_re_le_norm _
      _ ≤ ‖S v_par‖ * ‖v_par‖ := norm_inner_le_norm _ _
      _ ≤ (M_norm * δ) * δ := by
        refine mul_le_mul (le_trans (hNorm v_par) (mul_le_mul_of_nonneg_left hpar hM)) hpar
          (norm_nonneg _) (mul_nonneg hM hδ)
      _ = M_norm * δ ^ 2 := by ring
  rw [hre]
  calc
    |(⟪S v_perp, v_perp⟫_ℂ).re + 2 * (⟪S v_par, v_perp⟫_ℂ).re + (⟪S v_par, v_par⟫_ℂ).re|
        ≤ |(⟪S v_perp, v_perp⟫_ℂ).re + 2 * (⟪S v_par, v_perp⟫_ℂ).re| + |(⟪S v_par, v_par⟫_ℂ).re| :=
          abs_add_le _ _
    _ ≤ (|(⟪S v_perp, v_perp⟫_ℂ).re| + |2 * (⟪S v_par, v_perp⟫_ℂ).re|) + |(⟪S v_par, v_par⟫_ℂ).re| :=
          add_le_add (abs_add_le _ _) le_rfl
    _ = |(⟪S v_perp, v_perp⟫_ℂ).re| + 2 * |(⟪S v_par, v_perp⟫_ℂ).re| + |(⟪S v_par, v_par⟫_ℂ).re| := by
          rw [abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
    _ ≤ d_defl + 2 * (M_norm * δ) + M_norm * δ ^ 2 := by
          linarith [hdefl, h_cross_abs, h_par_abs]
    _ = d_defl + M_norm * (2 * δ + δ ^ 2) := by ring

end BlockSchurEngine

/-! ### Part 2: Finite-Rank Auxiliary Channel Ceiling -/

section FixedKCeiling

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]

/--
Linear-algebraic pigeonhole lemma: given any `K` auxiliary channel vectors `u : Fin K → H`
and any `K + 1` linearly independent vectors `e : Fin (K + 1) → H`, there exists a nonzero
vector `v ∈ span(e)` strictly orthogonal to every `u p`.
-/
theorem exists_nonzero_orth_to_K_channels (K : ℕ) (e : Fin (K + 1) → H)
    (he : LinearIndependent ℂ e) (u : Fin K → H) :
    ∃ v : H, v ≠ 0 ∧ v ∈ Submodule.span ℂ (Set.range e) ∧
      (∃ c : Fin (K + 1) → ℂ, c ≠ 0 ∧ v = ∑ j : Fin (K + 1), c j • e j) ∧
      ∀ p : Fin K, ⟪u p, v⟫_ℂ = 0 := by
  let L : (Fin (K + 1) → ℂ) →ₗ[ℂ] (Fin K → ℂ) :=
    { toFun := fun c p => ⟪u p, ∑ j : Fin (K + 1), c j • e j⟫_ℂ
      map_add' := fun c₁ c₂ => by
        ext p
        simp only [Pi.add_apply, add_smul, Finset.sum_add_distrib, inner_add_right]
      map_smul' := fun α c => by
        ext p
        simp only [Pi.smul_apply, smul_eq_mul, mul_smul, ← Finset.smul_sum, inner_smul_right,
          RingHom.id_apply] }
  have hfin : Module.finrank ℂ (Fin K → ℂ) < Module.finrank ℂ (Fin (K + 1) → ℂ) := by
    simp only [Module.finrank_fin_fun]
    omega
  have hker_ne : LinearMap.ker L ≠ ⊥ := LinearMap.ker_ne_bot_of_finrank_lt hfin
  obtain ⟨c, hc_mem, hc_ne⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hker_ne
  have hLc : L c = 0 := LinearMap.mem_ker.mp hc_mem
  let v : H := ∑ j : Fin (K + 1), c j • e j
  have hv_ne : v ≠ 0 := by
    intro hv0
    apply hc_ne
    ext j
    exact Fintype.linearIndependent_iff.mp he c hv0 j
  have hv_span : v ∈ Submodule.span ℂ (Set.range e) := by
    refine Submodule.sum_mem _ fun j _ => Submodule.smul_mem _ _ (Submodule.subset_span ⟨j, rfl⟩)
  have hv_orth : ∀ p : Fin K, ⟪u p, v⟫_ℂ = 0 := fun p => congrFun hLc p
  exact ⟨v, hv_ne, hv_span, ⟨c, hc_ne, rfl⟩, hv_orth⟩

/--
Rayleigh quotient lower bound on a finite orthonormal family of eigenmodes with eigenvalues `≥ σ`.
-/
theorem rayleigh_lower_bound_on_pos_eigenmodes {K : ℕ} (e : Fin (K + 1) → H)
    (hOrtho : Orthonormal ℂ e) (T : H →L[ℂ] H) (eig : Fin (K + 1) → ℝ)
    (σ : ℝ) (heig : ∀ j : Fin (K + 1), σ ≤ eig j)
    (hT : ∀ j : Fin (K + 1), T (e j) = (eig j : ℂ) • e j) (c : Fin (K + 1) → ℂ) :
    σ * ‖∑ j : Fin (K + 1), c j • e j‖ ^ 2 ≤
      (⟪T (∑ j : Fin (K + 1), c j • e j), ∑ j : Fin (K + 1), c j • e j⟫_ℂ).re := by
  have h_inner_jk : ∀ j k : Fin (K + 1), ⟪e j, e k⟫_ℂ = if j = k then (1 : ℂ) else 0 := by
    intro j k
    split_ifs with hjk
    · subst hjk
      rw [inner_self_eq_norm_sq_to_K, hOrtho.1 j]
      norm_num
    · exact hOrtho.2 hjk
  have hnorm_sq : ‖∑ j : Fin (K + 1), c j • e j‖ ^ 2 = ∑ j : Fin (K + 1), ‖c j‖ ^ 2 := by
    have h2 : ⟪∑ j : Fin (K + 1), c j • e j, ∑ k : Fin (K + 1), c k • e k⟫_ℂ =
        ∑ j : Fin (K + 1), ((‖c j‖ ^ 2 : ℝ) : ℂ) := by
      rw [sum_inner]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [inner_smul_left, inner_sum]
      have hs : ∑ k : Fin (K + 1), ⟪e j, c k • e k⟫_ℂ = c j := by
        calc
          ∑ k : Fin (K + 1), ⟪e j, c k • e k⟫_ℂ
              = ∑ k : Fin (K + 1), c k * ⟪e j, e k⟫_ℂ := by
                  refine Finset.sum_congr rfl fun k _ => inner_smul_right _ _ _
          _ = ∑ k : Fin (K + 1), c k * (if j = k then (1 : ℂ) else 0) := by
                  refine Finset.sum_congr rfl fun k _ => by rw [h_inner_jk j k]
          _ = c j := by simp
      rw [hs]
      push_cast
      exact Complex.conj_mul' (c j)
    have hre1 : (⟪∑ j : Fin (K + 1), c j • e j, ∑ k : Fin (K + 1), c k • e k⟫_ℂ).re =
        ‖∑ j : Fin (K + 1), c j • e j‖ ^ 2 := by
      simpa using (inner_self_eq_norm_sq (𝕜 := ℂ) (∑ j : Fin (K + 1), c j • e j))
    have hre2 := congrArg Complex.re h2
    rw [hre1, Complex.re_sum] at hre2
    refine hre2.trans ?_
    refine Finset.sum_congr rfl fun j _ => ?_
    exact Complex.ofReal_re (‖c j‖ ^ 2)
  have hinner_val :
      ⟪T (∑ j : Fin (K + 1), c j • e j), ∑ k : Fin (K + 1), c k • e k⟫_ℂ =
        ∑ j : Fin (K + 1), (eig j : ℂ) * ((‖c j‖ ^ 2 : ℝ) : ℂ) := by
    rw [map_sum, sum_inner]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [map_smul, hT j, inner_smul_left, inner_smul_left, inner_sum]
    have hinner_sum : ∑ k : Fin (K + 1), ⟪e j, c k • e k⟫_ℂ = c j := by
      calc
        ∑ k : Fin (K + 1), ⟪e j, c k • e k⟫_ℂ
            = ∑ k : Fin (K + 1), c k * ⟪e j, e k⟫_ℂ := by
                refine Finset.sum_congr rfl fun k _ => inner_smul_right _ _ _
        _ = ∑ k : Fin (K + 1), c k * (if j = k then (1 : ℂ) else 0) := by
                refine Finset.sum_congr rfl fun k _ => by rw [h_inner_jk j k]
        _ = c j := by simp
    rw [hinner_sum]
    have hcc : (starRingEnd ℂ) (c j) * c j = ((‖c j‖ ^ 2 : ℝ) : ℂ) := by
      push_cast
      exact Complex.conj_mul' (c j)
    have hstar_eig : (starRingEnd ℂ) (eig j : ℂ) = (eig j : ℂ) := Complex.conj_ofReal (eig j)
    rw [hstar_eig]
    calc
      (starRingEnd ℂ) (c j) * ((eig j : ℂ) * c j)
          = (eig j : ℂ) * ((starRingEnd ℂ) (c j) * c j) := by ring
      _ = (eig j : ℂ) * ((‖c j‖ ^ 2 : ℝ) : ℂ) := by rw [hcc]
  have hre :
      (⟪T (∑ j : Fin (K + 1), c j • e j), ∑ j : Fin (K + 1), c j • e j⟫_ℂ).re =
        ∑ j : Fin (K + 1), eig j * ‖c j‖ ^ 2 := by
    rw [hinner_val, Complex.re_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hreal : (eig j : ℂ) * ((‖c j‖ ^ 2 : ℝ) : ℂ) = ((eig j * ‖c j‖ ^ 2 : ℝ) : ℂ) := by
      push_cast; rfl
    rw [hreal, Complex.ofReal_re]
  rw [hre, hnorm_sq, Finset.mul_sum]
  refine Finset.sum_le_sum fun j _ => ?_
  exact mul_le_mul_of_nonneg_right (heig j) (sq_nonneg _)

/--
**Fixed-Rank Channel Deflation No-Go (Courant–Fischer Ceiling):**
Whenever `T` possesses `K + 1` orthonormal eigenmodes with eigenvalues `≥ σ`,
ANY `K`-channel orthogonal complement projection `Q = 1 - P` satisfies `‖Q (T (Q v))‖ ≥ σ ‖Q v‖`
on some nonzero mode `v = Q v`, prohibiting `s_cusp + d_defl ≤ 1` once `1 < s_cusp + σ`.
-/
theorem fixed_K_channel_deflation_lower_bound (K : ℕ) (e : Fin (K + 1) → H)
    (hOrtho : Orthonormal ℂ e) (T P : H →L[ℂ] H)
    (hSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (u : Fin K → H) (hP_orth : ∀ w : H, (∀ p : Fin K, ⟪u p, w⟫_ℂ = 0) → P w = 0)
    (eig : Fin (K + 1) → ℝ) (σ : ℝ) (_hσ : 0 ≤ σ)
    (heig : ∀ j : Fin (K + 1), σ ≤ eig j)
    (hT : ∀ j : Fin (K + 1), T (e j) = (eig j : ℂ) • e j) :
    (∃ v : H, v ≠ 0 ∧ (1 - P) v = v ∧ σ * ‖(1 - P) v‖ ≤ ‖(1 - P) (T ((1 - P) v))‖) ∧
      (∀ d_defl s_cusp : ℝ,
        (∀ x : H, ‖(1 - P) (T ((1 - P) x))‖ ≤ d_defl * ‖(1 - P) x‖) →
        1 < s_cusp + σ → ¬ (s_cusp + d_defl ≤ 1)) := by
  set Q : H →L[ℂ] H := 1 - P
  obtain ⟨v, hv_ne, _, ⟨c, _, hv_eq⟩, hv_orth⟩ :=
    exists_nonzero_orth_to_K_channels K e hOrtho.linearIndependent u
  have hPv : P v = 0 := hP_orth v hv_orth
  have hQv : Q v = v := by
    change v - P v = v
    rw [hPv, sub_zero]
  have hQ_symm : ∀ x y : H, ⟪Q x, y⟫_ℂ = ⟪x, Q y⟫_ℂ := fun x y => by
    change ⟪x - P x, y⟫_ℂ = ⟪x, y - P y⟫_ℂ
    rw [inner_sub_left, inner_sub_right, hSymm x y]
  have hray : σ * ‖v‖ ^ 2 ≤ (⟪T v, v⟫_ℂ).re := by
    rw [hv_eq]
    exact rayleigh_lower_bound_on_pos_eigenmodes e hOrtho T eig σ heig hT c
  have hinner_Q : ⟪Q (T (Q v)), Q v⟫_ℂ = ⟪T v, v⟫_ℂ := by
    rw [hQv, hQ_symm (T v) v, hQv]
  have hre_cs : (⟪Q (T (Q v)), Q v⟫_ℂ).re ≤ ‖Q (T (Q v))‖ * ‖Q v‖ :=
    le_trans (Complex.re_le_norm _) (norm_inner_le_norm _ _)
  have hnorm_pos : 0 < ‖Q v‖ := by
    rw [hQv]
    exact norm_pos_iff.mpr hv_ne
  have hbound : σ * ‖Q v‖ ≤ ‖Q (T (Q v))‖ := by
    have hsq_le : σ * ‖Q v‖ ^ 2 ≤ ‖Q (T (Q v))‖ * ‖Q v‖ := by
      calc
        σ * ‖Q v‖ ^ 2 = σ * ‖v‖ ^ 2 := by rw [hQv]
        _ ≤ (⟪T v, v⟫_ℂ).re := hray
        _ = (⟪Q (T (Q v)), Q v⟫_ℂ).re := by rw [hinner_Q]
        _ ≤ ‖Q (T (Q v))‖ * ‖Q v‖ := hre_cs
    nlinarith
  refine ⟨⟨v, hv_ne, hQv, hbound⟩, ?_⟩
  intro d_defl s_cusp hd_bound hgt hle
  have hQv_bound : ‖Q (T (Q v))‖ ≤ d_defl * ‖Q v‖ := hd_bound v
  have hσ_le_d : σ ≤ d_defl := by nlinarith
  linarith

/--
Any mode-accumulating sequence forcing `K_used n < n + 1` to fail contractivity
necessarily drives the required auxiliary channel count `K_used n → +∞`.
-/
theorem channel_count_diverges_of_mode_accumulation (K_used : ℕ → ℕ) (d_defl δ : ℕ → ℝ)
    (hδ : ∀ n : ℕ, 0 < δ n)
    (hValid : ∀ n : ℕ, d_defl n ≤ 1 - 2 * δ n)
    (hObstruction : ∀ n : ℕ, K_used n < n + 1 → 1 - δ n ≤ d_defl n) :
    (∀ n : ℕ, n + 1 ≤ K_used n) ∧ Tendsto K_used atTop atTop := by
  have h_ge : ∀ n : ℕ, n + 1 ≤ K_used n := by
    intro n
    by_contra hlt
    have hlt' : K_used n < n + 1 := Nat.lt_of_not_ge hlt
    have h1 := hObstruction n hlt'
    have h2 := hValid n
    have h3 := hδ n
    linarith
  refine ⟨h_ge, ?_⟩
  exact tendsto_atTop_mono (fun n => h_ge n |>.trans' (Nat.le_succ n)) tendsto_id

end FixedKCeiling

/-! ### Part 3: Covolume Seesaw Multiplicity Scaling -/

section CovolumeSeesawScaling

/--
Abstract `grh-lean` star-inequality cancellation: when `d * (h_main - c₁ * L) ≤ V_cov` and
`V_cov ≤ d * (h_main - m * rem + c₂ * L)`, the dominant height `h_main` cancels exactly,
leaving `rem ≤ (c₁ + c₂) * L / m`.
-/
theorem covolume_seesaw_star_cancellation {d m h_main c₁ c₂ L rem V_cov : ℝ}
    (hd : 0 < d) (hm : 0 < m)
    (hLower : d * (h_main - c₁ * L) ≤ V_cov)
    (hUpper : V_cov ≤ d * (h_main - m * rem + c₂ * L)) :
    rem ≤ (c₁ + c₂) * L / m := by
  have hboth : d * (h_main - c₁ * L) ≤ d * (h_main - m * rem + c₂ * L) := hLower.trans hUpper
  have hdiv : h_main - c₁ * L ≤ h_main - m * rem + c₂ * L := le_of_mul_le_mul_left hboth hd
  have hm_rem : m * rem ≤ (c₁ + c₂) * L := by linarith
  exact (le_div_iff₀ hm).mpr (by rw [mul_comm]; exact hm_rem)

/--
From `B / m ≤ x ^ (8 * ε - 1 / 2)` (`m > 0`, `x > 0`), the seesaw chain length must satisfy
`B * x ^ (1 / 2 - 8 * ε) ≤ m`.
-/
theorem seesaw_chain_length_lower_bound {m B x ε : ℝ}
    (hm : 0 < m) (hx : 0 < x)
    (hBound : B / m ≤ x ^ (8 * ε - 1 / 2)) :
    B * x ^ (1 / 2 - 8 * ε) ≤ m := by
  have hB_le : B ≤ m * x ^ (8 * ε - 1 / 2) := by
    have h1 := (div_le_iff₀ hm).mp hBound
    linarith [h1]
  have hpow_pos : 0 ≤ x ^ (1 / 2 - 8 * ε) := (Real.rpow_pos_of_pos hx _).le
  have hmul : B * x ^ (1 / 2 - 8 * ε) ≤ m * (x ^ (8 * ε - 1 / 2) * x ^ (1 / 2 - 8 * ε)) := by
    calc
      B * x ^ (1 / 2 - 8 * ε) ≤ (m * x ^ (8 * ε - 1 / 2)) * x ^ (1 / 2 - 8 * ε) :=
        mul_le_mul_of_nonneg_right hB_le hpow_pos
      _ = m * (x ^ (8 * ε - 1 / 2) * x ^ (1 / 2 - 8 * ε)) := by ring
  have hpow_one : x ^ (8 * ε - 1 / 2) * x ^ (1 / 2 - 8 * ε) = 1 := by
    rw [← Real.rpow_add hx]
    have hexp : (8 * ε - 1 / 2 : ℝ) + (1 / 2 - 8 * ε) = 0 := by ring
    rw [hexp, Real.rpow_zero]
  rw [hpow_one, mul_one] at hmul
  exact hmul

/--
**No-Fixed-Rank Seesaw Theorem:**
No bounded-rank (`m(x) ≤ M₀`) seesaw with nontrivial budget `B(x) ≥ B₀ > 0` can attain the
exponent `x ^ (8 * ε - 1 / 2)` for `8 * ε < 1 / 2`.
-/
theorem fixed_rank_seesaw_cannot_reach_rh_exponent (m B : ℝ → ℝ) {M₀ B₀ ε : ℝ}
    (_hM₀ : 0 < M₀) (hB₀ : 0 < B₀) (hε : 8 * ε < 1 / 2)
    (hm_bdd : ∀ x : ℝ, 1 ≤ x → 0 < m x ∧ m x ≤ M₀)
    (hB_lb : ∀ x : ℝ, 1 ≤ x → B₀ ≤ B x) :
    ¬ (∀ᶠ x in atTop, B x / m x ≤ x ^ (8 * ε - 1 / 2)) := by
  intro hEv
  have hExp : 0 < 1 / 2 - 8 * ε := sub_pos.mpr hε
  have hTendsto : Tendsto (fun x : ℝ => B₀ * x ^ (1 / 2 - 8 * ε)) atTop atTop :=
    Tendsto.const_mul_atTop hB₀ (tendsto_rpow_atTop hExp)
  have hLarge : ∀ᶠ x in atTop, M₀ + 1 ≤ B₀ * x ^ (1 / 2 - 8 * ε) :=
    tendsto_atTop.mp hTendsto (M₀ + 1)
  obtain ⟨x, hx1, hBx_div, hLarge_x⟩ :=
    ((eventually_ge_atTop (1 : ℝ)).and (hEv.and hLarge)).exists
  have hx_pos : 0 < x := lt_of_lt_of_le zero_lt_one hx1
  obtain ⟨hm_pos, hm_le⟩ := hm_bdd x hx1
  have hB_le : B₀ ≤ B x := hB_lb x hx1
  have h_chain : B x * x ^ (1 / 2 - 8 * ε) ≤ m x :=
    seesaw_chain_length_lower_bound hm_pos hx_pos hBx_div
  have hpow_pos : 0 ≤ x ^ (1 / 2 - 8 * ε) := (Real.rpow_pos_of_pos hx_pos _).le
  have h1 : B₀ * x ^ (1 / 2 - 8 * ε) ≤ B x * x ^ (1 / 2 - 8 * ε) :=
    mul_le_mul_of_nonneg_right hB_le hpow_pos
  linarith

end CovolumeSeesawScaling

/-! ### Part 4: Coupled Double-Scaling Schedule `(ω → 0⁺, a → +∞)` -/

section CoupledScaling

/--
Along the coupled double-scaling trajectory `ω(a) = η / (1 + K_norm a)` with `0 < η < 1 / 2`,
one simultaneously achieves `ω(a) > 0`, `ω(a) → 0⁺`, and `2 * ω(a) * K_norm(a) < 1` as `K_norm(a) → +∞`.
-/
theorem coupled_omega_schedule_contractive (K_norm : ℝ → ℝ)
    (hK_nonneg : ∀ a : ℝ, 0 ≤ K_norm a) (hK_top : Tendsto K_norm atTop atTop)
    {η : ℝ} (hη_pos : 0 < η) (hη_lt : η < 1 / 2) :
    let ω : ℝ → ℝ := fun a => η / (1 + K_norm a)
    (∀ a : ℝ, 0 < ω a) ∧ Tendsto ω atTop (𝓝 0) ∧ (∀ a : ℝ, 2 * ω a * K_norm a < 1) := by
  intro ω
  refine ⟨?_, ?_, ?_⟩
  · intro a
    have hden : 0 < 1 + K_norm a := by linarith [hK_nonneg a]
    exact div_pos hη_pos hden
  · have hden_top : Tendsto (fun a : ℝ => 1 + K_norm a) atTop atTop :=
      tendsto_const_nhds.add_atTop hK_top
    exact tendsto_const_nhds.div_atTop hden_top
  · intro a
    have hK0 : 0 ≤ K_norm a := hK_nonneg a
    have hden : 0 < 1 + K_norm a := by linarith
    have hnum : 2 * η * K_norm a < 1 + K_norm a := by nlinarith
    dsimp [ω]
    calc
      2 * (η / (1 + K_norm a)) * K_norm a = (2 * η * K_norm a) / (1 + K_norm a) := by ring
      _ < (1 + K_norm a) / (1 + K_norm a) := div_lt_div_of_pos_right hnum hden
      _ = 1 := div_self hden.ne'

end CoupledScaling

/-! ### Part 5: Self-Adjoint Channel-Resolved Arrow-Schur Contraction Engine -/

section ArrowSchurEngine

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]

/--
Scalar completion-of-squares lemma for the channel-resolved Arrow-Schur bound:
for any `b_lin η μ d : ℝ` with `d < μ`,
`2 * b_lin * η + d * η ^ 2 ≤ μ * η ^ 2 + b_lin ^ 2 / (μ - d)`.
-/
theorem arrow_schur_quad_completion {b_lin η μ d : ℝ} (hdμ : d < μ) :
    2 * b_lin * η + d * η ^ 2 ≤ μ * η ^ 2 + b_lin ^ 2 / (μ - d) := by
  have hden : 0 < μ - d := sub_pos.mpr hdμ
  have hsq : 0 ≤ (μ - d) * (η - b_lin / (μ - d)) ^ 2 :=
    mul_nonneg hden.le (sq_nonneg _)
  have hid :
      (μ - d) * (η - b_lin / (μ - d)) ^ 2 =
        μ * η ^ 2 + b_lin ^ 2 / (μ - d) - (2 * b_lin * η + d * η ^ 2) := by
    field_simp [hden.ne']
    ring
  linarith [hsq, hid]

/--
Polarization norm identity for symmetric operators on a complex inner product space:
if `∀ x y, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ` and `∀ z, |(⟪T z, z⟫_ℂ).re| ≤ μ * ‖z‖ ^ 2` (`0 ≤ μ`),
then `∀ x, ‖T x‖ ≤ μ * ‖x‖`.
-/
theorem opNorm_bound_of_selfAdjoint_quad_bound (T : H →L[ℂ] H)
    (hSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    {μ : ℝ} (hμ : 0 ≤ μ)
    (hQuad : ∀ z : H, |(⟪T z, z⟫_ℂ).re| ≤ μ * ‖z‖ ^ 2) :
    ∀ x : H, ‖T x‖ ≤ μ * ‖x‖ := by
  intro x
  by_cases hTx : T x = 0
  · rw [hTx, norm_zero]
    exact mul_nonneg hμ (norm_nonneg x)
  by_cases hx : x = 0
  · rw [hx, map_zero, norm_zero, mul_zero]
  have hx_pos : 0 < ‖x‖ := norm_pos_iff.mpr hx
  have hTx_pos : 0 < ‖T x‖ := norm_pos_iff.mpr hTx
  set c : ℝ := ‖x‖ / ‖T x‖
  have hc_nonneg : 0 ≤ c := div_nonneg hx_pos.le hTx_pos.le
  set y : H := c • T x
  have hy_norm : ‖y‖ = ‖x‖ := by
    dsimp [y]
    rw [norm_smul, Real.norm_of_nonneg hc_nonneg]
    dsimp [c]
    field_simp [hTx_pos.ne']
  have hpol :
      (⟪T (x + y), x + y⟫_ℂ).re - (⟪T (x - y), x - y⟫_ℂ).re = 4 * ‖x‖ * ‖T x‖ := by
    have hadd :
        ⟪T (x + y), x + y⟫_ℂ =
          ⟪T x, x⟫_ℂ + ⟪T x, y⟫_ℂ + ⟪T y, x⟫_ℂ + ⟪T y, y⟫_ℂ := by
      rw [map_add, inner_add_left, inner_add_right, inner_add_right]
      ring
    have hsub :
        ⟪T (x - y), x - y⟫_ℂ =
          ⟪T x, x⟫_ℂ - ⟪T x, y⟫_ℂ - ⟪T y, x⟫_ℂ + ⟪T y, y⟫_ℂ := by
      rw [map_sub, inner_sub_left, inner_sub_right, inner_sub_right]
      ring
    have hdiff :
        ⟪T (x + y), x + y⟫_ℂ - ⟪T (x - y), x - y⟫_ℂ = 2 * (⟪T x, y⟫_ℂ + ⟪T y, x⟫_ℂ) := by
      rw [hadd, hsub]
      ring
    have hcross_re : (⟪T y, x⟫_ℂ).re = (⟪T x, y⟫_ℂ).re := by
      rw [hSymm y x]
      have hconj := congrArg Complex.re (inner_conj_symm y (T x))
      simp only [Complex.conj_re] at hconj
      exact hconj.symm
    have hTxy_re : (⟪T x, y⟫_ℂ).re = c * ‖T x‖ ^ 2 := by
      dsimp [y]
      rw [← algebraMap_smul ℂ c (T x), Complex.coe_algebraMap, inner_smul_right,
        Complex.re_ofReal_mul]
      have hself : (⟪T x, T x⟫_ℂ).re = ‖T x‖ ^ 2 := by
        simpa using inner_self_eq_norm_sq (𝕜 := ℂ) (T x)
      rw [hself]
    have hdiff_re := congrArg Complex.re hdiff
    rw [Complex.sub_re, Complex.mul_re, Complex.re_ofNat, Complex.im_ofNat, zero_mul, sub_zero,
      Complex.add_re, hcross_re, hTxy_re] at hdiff_re
    have hc_mul : c * ‖T x‖ ^ 2 = ‖x‖ * ‖T x‖ := by
      dsimp [c]
      field_simp [hTx_pos.ne']
    rw [hc_mul] at hdiff_re
    linarith
  have h1 : (⟪T (x + y), x + y⟫_ℂ).re ≤ μ * ‖x + y‖ ^ 2 := (abs_le.mp (hQuad (x + y))).2
  have h2 : -(⟪T (x - y), x - y⟫_ℂ).re ≤ μ * ‖x - y‖ ^ 2 := by
    linarith [(abs_le.mp (hQuad (x - y))).1]
  have hpara : ‖x + y‖ ^ 2 + ‖x - y‖ ^ 2 = 4 * ‖x‖ ^ 2 := by
    have hp := parallelogram_law_with_norm ℂ x y
    have hsq : ‖x + y‖ ^ 2 + ‖x - y‖ ^ 2 = 2 * (‖x‖ ^ 2 + ‖y‖ ^ 2) := by
      nlinarith [hp]
    rw [hsq, hy_norm]
    ring
  have h4 : 4 * ‖x‖ * ‖T x‖ ≤ 4 * ‖x‖ * (μ * ‖x‖) := by
    calc
      4 * ‖x‖ * ‖T x‖ = (⟪T (x + y), x + y⟫_ℂ).re - (⟪T (x - y), x - y⟫_ℂ).re := hpol.symm
      _ ≤ μ * ‖x + y‖ ^ 2 + μ * ‖x - y‖ ^ 2 := by linarith
      _ = μ * (‖x + y‖ ^ 2 + ‖x - y‖ ^ 2) := by ring
      _ = μ * (4 * ‖x‖ ^ 2) := by rw [hpara]
      _ = 4 * ‖x‖ * (μ * ‖x‖) := by ring
  exact le_of_mul_le_mul_left h4 (by positivity)

/--
**Self-Adjoint Channel-Resolved Arrow-Schur Quadratic Form Bound:**
Separates per-channel coupling residuals `‖(1 - P)(T (u p))‖ ≤ b p` (`p : Fin K`) instead
of lumping them into a scalar Hilbert–Schmidt Frobenius norm `‖B_K‖_F`. Whenever `d < μ` on
the complement `Q = 1 - P` and the channel-resolved Arrow-Schur matrix condition holds on `U_K`,
the full quadratic form satisfies `|(⟪T z, z⟫_ℂ).re| ≤ μ * ‖z‖ ^ 2`.
-/
theorem selfAdjoint_arrow_schur_quad_bound {K : ℕ} (T P : H →L[ℂ] H)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P) (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (u : Fin K → H) (c : H → Fin K → ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin K, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin K, ‖c z p‖ ^ 2)
    {b : Fin K → ℝ} {d μ : ℝ} (_hb : ∀ p : Fin K, 0 ≤ b p) (hdμ : d < μ)
    (hChannel : ∀ p : Fin K, ‖(1 - P) (T (u p))‖ ≤ b p)
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤ d * ‖(1 - P) w‖ ^ 2)
    (hArrowPos : ∀ z : H,
      (⟪P (T (P z)), P z⟫_ℂ).re + (∑ p : Fin K, b p * ‖c z p‖) ^ 2 / (μ - d) ≤
        μ * ∑ p : Fin K, ‖c z p‖ ^ 2)
    (hArrowNeg : ∀ z : H,
      -(⟪P (T (P z)), P z⟫_ℂ).re + (∑ p : Fin K, b p * ‖c z p‖) ^ 2 / (μ - d) ≤
        μ * ∑ p : Fin K, ‖c z p‖ ^ 2) :
    ∀ z : H, |(⟪T z, z⟫_ℂ).re| ≤ μ * ‖z‖ ^ 2 := by
  intro z
  set Q : H →L[ℂ] H := 1 - P
  have hQIdem : ∀ w : H, Q (Q w) = Q w := fun w => by
    have hIdem_w : P (P w) = P w := by
      simpa [ContinuousLinearMap.comp_apply] using congrArg (fun op : H →L[ℂ] H => op w) hIdem
    change (w - P w) - P (w - P w) = w - P w
    rw [map_sub, hIdem_w]
    abel
  have hQSymm : ∀ x y : H, ⟪Q x, y⟫_ℂ = ⟪x, Q y⟫_ℂ := fun x y => by
    change ⟪x - P x, y⟫_ℂ = ⟪x, y - P y⟫_ℂ
    rw [inner_sub_left, inner_sub_right, hPSymm x y]
  have hz_split : z = P z + Q z := by
    change z = P z + (z - P z)
    abel
  have hpyth_z := (orthProj_pythagoras P hIdem hPSymm z).2
  have hT_re_split :
      (⟪T z, z⟫_ℂ).re =
        (⟪P (T (P z)), P z⟫_ℂ).re +
          2 * (⟪Q (T (P z)), Q z⟫_ℂ).re +
          (⟪Q (T (Q z)), Q z⟫_ℂ).re := by
    have hPIdem_z : P (P z) = P z := by
      simpa [ContinuousLinearMap.comp_apply] using congrArg (fun op : H →L[ℂ] H => op z) hIdem
    have h1 : ⟪T (P z), P z⟫_ℂ = ⟪P (T (P z)), P z⟫_ℂ := by
      calc
        ⟪T (P z), P z⟫_ℂ = ⟪T (P z), P (P z)⟫_ℂ := by rw [hPIdem_z]
        _ = ⟪P (T (P z)), P z⟫_ℂ := by rw [hPSymm (T (P z)) (P z)]
    have h2 : ⟪T (P z), Q z⟫_ℂ = ⟪Q (T (P z)), Q z⟫_ℂ := by
      calc
        ⟪T (P z), Q z⟫_ℂ = ⟪T (P z), Q (Q z)⟫_ℂ := by rw [hQIdem z]
        _ = ⟪Q (T (P z)), Q z⟫_ℂ := by rw [hQSymm (T (P z)) (Q z)]
    have h3 : ⟪T (Q z), Q z⟫_ℂ = ⟪Q (T (Q z)), Q z⟫_ℂ := by
      calc
        ⟪T (Q z), Q z⟫_ℂ = ⟪T (Q z), Q (Q z)⟫_ℂ := by rw [hQIdem z]
        _ = ⟪Q (T (Q z)), Q z⟫_ℂ := by rw [hQSymm (T (Q z)) (Q z)]
    have h4 : (⟪T (Q z), P z⟫_ℂ).re = (⟪Q (T (P z)), Q z⟫_ℂ).re := by
      rw [hTSymm (Q z) (P z)]
      have hconj := congrArg Complex.re (inner_conj_symm (Q z) (T (P z)))
      simp only [Complex.conj_re] at hconj
      rw [← hconj, h2]
    have hexp :
        ⟪T z, z⟫_ℂ =
          ⟪T (P z), P z⟫_ℂ + ⟪T (P z), Q z⟫_ℂ + ⟪T (Q z), P z⟫_ℂ + ⟪T (Q z), Q z⟫_ℂ := by
      conv_lhs => rw [hz_split, map_add]
      rw [inner_add_left, inner_add_right, inner_add_right]
      ring
    have hre := congrArg Complex.re hexp
    rw [Complex.add_re, Complex.add_re, Complex.add_re, h1, h2, h3, h4] at hre
    linarith
  set b_lin : ℝ := ∑ p : Fin K, b p * ‖c z p‖
  have hcross_abs : |2 * (⟪Q (T (P z)), Q z⟫_ℂ).re| ≤ 2 * b_lin * ‖Q z‖ := by
    have hQTP : Q (T (P z)) = ∑ p : Fin K, c z p • Q (T (u p)) := by
      rw [hExpand z, map_sum, map_sum]
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [map_smul, map_smul]
    have hnorm_QTP : ‖Q (T (P z))‖ ≤ b_lin := by
      rw [hQTP]
      calc
        ‖∑ p : Fin K, c z p • Q (T (u p))‖ ≤ ∑ p : Fin K, ‖c z p • Q (T (u p))‖ :=
          norm_sum_le _ _
        _ = ∑ p : Fin K, ‖c z p‖ * ‖Q (T (u p))‖ := by
          refine Finset.sum_congr rfl fun p _ => norm_smul _ _
        _ ≤ ∑ p : Fin K, b p * ‖c z p‖ := by
          refine Finset.sum_le_sum fun p _ => ?_
          rw [mul_comm (b p) ‖c z p‖]
          exact mul_le_mul_of_nonneg_left (hChannel p) (norm_nonneg (c z p))
    have hcs : |2 * (⟪Q (T (P z)), Q z⟫_ℂ).re| ≤ 2 * (‖Q (T (P z))‖ * ‖Q z‖) := by
      calc
        |2 * (⟪Q (T (P z)), Q z⟫_ℂ).re| = 2 * |(⟪Q (T (P z)), Q z⟫_ℂ).re| := by
          rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
        _ ≤ 2 * ‖⟪Q (T (P z)), Q z⟫_ℂ‖ := by
          gcongr
          exact Complex.abs_re_le_norm _
        _ ≤ 2 * (‖Q (T (P z))‖ * ‖Q z‖) := by
          gcongr
          exact norm_inner_le_norm _ _
    have hmul : 2 * (‖Q (T (P z))‖ * ‖Q z‖) ≤ 2 * b_lin * ‖Q z‖ := by
      have h0 : 0 ≤ ‖Q z‖ := norm_nonneg _
      nlinarith [hnorm_QTP, h0]
    exact hcs.trans hmul
  have hQQ_abs := hQQ z
  have hcomp := arrow_schur_quad_completion (b_lin := b_lin) (η := ‖Q z‖) hdμ
  have hArrowP := hArrowPos z
  have hArrowN := hArrowNeg z
  have hPar_z := hParseval z
  have habs_tri :
      |(⟪T z, z⟫_ℂ).re| ≤
        |(⟪P (T (P z)), P z⟫_ℂ).re| + 2 * b_lin * ‖Q z‖ + d * ‖Q z‖ ^ 2 := by
    rw [hT_re_split]
    have hc1 := (abs_le.mp hcross_abs)
    have hq1 := (abs_le.mp hQQ_abs)
    rw [abs_le]
    constructor
    · linarith [neg_le_abs ((⟪P (T (P z)), P z⟫_ℂ).re), hc1.1, hq1.1]
    · linarith [le_abs_self ((⟪P (T (P z)), P z⟫_ℂ).re), hc1.2, hq1.2]
  have hpm :
      |(⟪P (T (P z)), P z⟫_ℂ).re| + b_lin ^ 2 / (μ - d) ≤ μ * ∑ p : Fin K, ‖c z p‖ ^ 2 := by
    rcases le_or_gt 0 (⟪P (T (P z)), P z⟫_ℂ).re with hpos | hneg
    · rw [abs_of_nonneg hpos]
      exact hArrowP
    · rw [abs_of_neg hneg]
      exact hArrowN
  have hz_mu_split : μ * ‖z‖ ^ 2 = μ * ∑ p : Fin K, ‖c z p‖ ^ 2 + μ * ‖Q z‖ ^ 2 := by
    have hpyth_Q : ‖z‖ ^ 2 = ‖P z‖ ^ 2 + ‖Q z‖ ^ 2 := hpyth_z
    rw [hpyth_Q, hPar_z]
    ring
  have habs_m := abs_le.mp habs_tri
  rw [abs_le]
  constructor
  · linarith [habs_m.1, hcomp, hpm, hz_mu_split]
  · linarith [habs_m.2, hcomp, hpm, hz_mu_split]

/--
**Multi-Channel Arrow-Schur Strict Contraction (`r < 1`):**
Whenever `d_cusp + d_smooth < μ < 1` and both `+A_K` and `-A_K` pass the `K × K` Arrow-Schur
matrix inequality on `U_K`, `T` is a strict Hilbert-space contraction (`‖T x‖ ≤ μ ‖x‖`, `μ < 1`).
-/
theorem strict_contraction_of_multichannel_arrow_seesaw {K : ℕ} (T P : H →L[ℂ] H)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P) (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (u : Fin K → H) (c : H → Fin K → ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin K, c z p • u p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin K, ‖c z p‖ ^ 2)
    {b : Fin K → ℝ} {d_cusp d_smooth μ : ℝ}
    (_hb : ∀ p : Fin K, 0 ≤ b p) (hc : 0 ≤ d_cusp) (hs : 0 ≤ d_smooth)
    (hdμ : d_cusp + d_smooth < μ) (hμ1 : μ < 1)
    (hChannel : ∀ p : Fin K, ‖(1 - P) (T (u p))‖ ≤ b p)
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hArrowPos : ∀ z : H,
      (⟪P (T (P z)), P z⟫_ℂ).re + (∑ p : Fin K, b p * ‖c z p‖) ^ 2 / (μ - (d_cusp + d_smooth)) ≤
        μ * ∑ p : Fin K, ‖c z p‖ ^ 2)
    (hArrowNeg : ∀ z : H,
      -(⟪P (T (P z)), P z⟫_ℂ).re + (∑ p : Fin K, b p * ‖c z p‖) ^ 2 / (μ - (d_cusp + d_smooth)) ≤
        μ * ∑ p : Fin K, ‖c z p‖ ^ 2) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ := by
  have hμ0 : 0 ≤ μ := by linarith
  refine ⟨μ, hμ1, ?_⟩
  exact opNorm_bound_of_selfAdjoint_quad_bound T hTSymm hμ0
    (selfAdjoint_arrow_schur_quad_bound T P hTSymm hIdem hPSymm u c hExpand hParseval _hb hdμ
      hChannel hQQ hArrowPos hArrowNeg)

end ArrowSchurEngine

end HilbertPolya.SeesawReduction
