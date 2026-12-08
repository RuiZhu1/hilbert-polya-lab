import HilbertPolya.SeesawReduction

/-!
# Global Polynomial Subspace Seesaw, Cholesky Arrow-Schur & Multi-Cusp Transfer (`Prime5GlobalPolySeesaw.lean`)

Strictly unconditional (zero assumption on zeta/L zeros, zero reference to external conjecture
or statement modules) Hilbert-space operator-theoretic layer supporting Phase 8 (`n = 4 = 2^2`
and `p = 5`, `a = 2.02` and `a = 2.24`):

1. **Exact Orthogonal Basis Change `G_U - I` Transfer for Global Polynomial Subspaces:**
   - `gram_perturbation_frame_energy_bound`: Frame energy bounds `(1 - η) ∑ ‖c_p‖^2 ≤ ‖∑ c_p u_p‖^2 ≤ (1 + η) ∑ ‖c_p‖^2`
     under Gram perturbation `‖G_U - I‖ ≤ η`.
   - `gram_matrix_frob_entry_bound`: Transfers Frobenius entrywise Gram deviation `∑_{p,q} ‖G_{pq} - δ_{pq}‖^2 ≤ η^2`
     to quadratic-form frame perturbation `η`.
   - `basis_change_matrix_quad_transfer`: Transfers quadratic-form matrix bounds from a numerical global
     polynomial frame `u_p` to the exact orthonormal basis `e_p` of `ran(P)` with slack `‖T‖(2δ_g + δ_g^2)`.
   - `basis_change_channel_residual_transfer`: Transfers per-channel complement coupling bounds `b_hat_p`
     across `e_p = u_p + ∑_q E_{qp} u_q` with Cauchy-Schwarz slack `δ_g * B_norm`.

2. **Sub-Machine-Epsilon Arbitrary-Precision Arrow-Schur Certificate Validity (`Real` margins `μ < 1`):**
   - `cholesky_factor_quad_nonneg`: Any symmetric matrix admitting a Cholesky lower-triangular
     factorization `L * Lᵀ ≤ M` on the diagonal (with `=` off-diagonal) has nonnegative quadratic form.
   - `arrow_schur_cholesky_certificate_valid`: Certifying Cholesky positivity of the comparison
     matrices `S_±(μ)` discharges `SeesawReduction.strict_contraction_of_multichannel_arrow_seesaw` (`r < 1`).
   - `sub_machine_eps_contraction_and_invertibility`: Valid `ℝ`-valued margins `0 < 1 - μ` (even strictly
     below IEEE-754 binary64 machine epsilon `2^(-53)`) enforce strict contraction `r < 1` and injectivity of `I ± T`.

3. **Two-Level Nested Subspace Residual Decomposition:**
   - `nested_subspace_orth_decomp`: For nested symmetric orthogonal projections `P_U` (`U_K`) and `P_W` (`V_{M_W}`)
     with `P_W ∘L P_U = P_U`, decomposes `‖(1 - P_U) x‖^2 = ‖(P_W - P_U) x‖^2 + ‖(1 - P_W) x‖^2`.
   - `two_level_galerkin_residual_pythagoras`: Splits the complement residual `‖(1 - P_U)(T u_p)‖^2`
     into the in-space Galerkin residual plus the high-degree polynomial tail `‖(1 - P_W)(T u_p)‖^2`.
   - `coarse_deflated_complement_schur_transfer`: Transfers the coarse-space (`V_{M_D}`) deflated `2 × 2`
     coupling bound `(d_11, d_12; d_12, d_22)` to `‖Q_U H_smooth Q_U‖ ≤ d_smooth`.

4. **Prime-Power + Prime Multi-Cusp Contraction Transfer:**
   - `multi_cusp_sum_norm_bound`: Aggregates any finite collection of active cusp Schur operators
     `T_cusp i` (covering primes `2, 3, 5` and prime powers such as `4 = 2^2` at `a > 2`).
   - `prime_power_multi_cusp_contraction_transfer`: Combines the multi-cusp aggregate bound, coarse deflated
     smooth bound, and Arrow-Schur Cholesky certificate into strict Hilbert-space contraction `r < 1`.
   - `suzuki_prime_power_cusp_weight_pos`: Verifies strict positivity of arithmetic cusp weights `(n : ℝ)^ω (1 - p^{-2ω})`
     for all prime powers and multiples `n ≥ 2, p ≥ 2, ω > 0`.
-/

set_option autoImplicit false

namespace HilbertPolya.Prime5GlobalPolySeesaw

open Real Filter Topology
open scoped InnerProductSpace

/-! ### Part 1: Exact Orthogonal Basis Change `G_U - I` Transfer -/

section GlobalPolyBasisTransfer

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]

/--
Frame energy transfer under Gram-matrix perturbation:
if `|Re ⟪∑ c_p u_p, ∑ c_p u_p⟫_ℂ - ∑ ‖c_p‖^2| ≤ η ∑ ‖c_p‖^2`, then
`(1 - η) ∑ ‖c_p‖^2 ≤ ‖∑ c_p u_p‖^2 ≤ (1 + η) ∑ ‖c_p‖^2`.
-/
theorem gram_perturbation_frame_energy_bound {K : ℕ} (u : Fin K → H) {η : ℝ}
    (hGram : ∀ c : Fin K → ℂ,
      |(⟪∑ p : Fin K, c p • u p, ∑ p : Fin K, c p • u p⟫_ℂ).re - ∑ p : Fin K, ‖c p‖ ^ 2| ≤
        η * ∑ p : Fin K, ‖c p‖ ^ 2)
    (c : Fin K → ℂ) :
    (1 - η) * ∑ p : Fin K, ‖c p‖ ^ 2 ≤ ‖∑ p : Fin K, c p • u p‖ ^ 2 ∧
      ‖∑ p : Fin K, c p • u p‖ ^ 2 ≤ (1 + η) * ∑ p : Fin K, ‖c p‖ ^ 2 := by
  have hself :
      (⟪∑ p : Fin K, c p • u p, ∑ p : Fin K, c p • u p⟫_ℂ).re =
        ‖∑ p : Fin K, c p • u p‖ ^ 2 := by
    simpa using inner_self_eq_norm_sq (𝕜 := ℂ) (∑ p : Fin K, c p • u p)
  have habs := abs_le.mp (hGram c)
  rw [hself] at habs
  have h1 :
      (1 - η) * ∑ p : Fin K, ‖c p‖ ^ 2 =
        (∑ p : Fin K, ‖c p‖ ^ 2) - η * ∑ p : Fin K, ‖c p‖ ^ 2 := by ring
  have h2 :
      (1 + η) * ∑ p : Fin K, ‖c p‖ ^ 2 =
        (∑ p : Fin K, ‖c p‖ ^ 2) + η * ∑ p : Fin K, ‖c p‖ ^ 2 := by ring
  exact ⟨by linarith [habs.1, h1], by linarith [habs.2, h2]⟩

/--
Frobenius Gram deviation `‖G_U - I‖_F ≤ η` implies the frame Gram quadratic-form bound with constant `η`.
-/
theorem gram_matrix_frob_entry_bound {K : ℕ} (u : Fin K → H) (G : Fin K → Fin K → ℂ)
    (hG : ∀ p q : Fin K, G p q = ⟪u p, u q⟫_ℂ) {η : ℝ} (hη : 0 ≤ η)
    (hFrob : ∑ p : Fin K, ∑ q : Fin K, ‖G p q - (if p = q then (1 : ℂ) else 0)‖ ^ 2 ≤ η ^ 2)
    (c : Fin K → ℂ) :
    |(⟪∑ p : Fin K, c p • u p, ∑ q : Fin K, c q • u q⟫_ℂ).re - ∑ p : Fin K, ‖c p‖ ^ 2| ≤
      η * ∑ p : Fin K, ‖c p‖ ^ 2 := by
  set S : ℝ := ∑ p : Fin K, ‖c p‖ ^ 2
  have hS_nonneg : 0 ≤ S := Finset.sum_nonneg fun p _ => sq_nonneg _
  have hinner :
      ⟪∑ p : Fin K, c p • u p, ∑ q : Fin K, c q • u q⟫_ℂ =
        ∑ p : Fin K, ∑ q : Fin K, (starRingEnd ℂ (c p) * c q) * G p q := by
    rw [sum_inner]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [inner_smul_left, inner_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun q _ => ?_
    rw [inner_smul_right, hG p q]
    ring
  have hdiag :
      (∑ p : Fin K, ((‖c p‖ ^ 2 : ℝ) : ℂ)) =
        ∑ p : Fin K, ∑ q : Fin K, (starRingEnd ℂ (c p) * c q) * (if p = q then (1 : ℂ) else 0) := by
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [Finset.sum_eq_single p]
    · simp only [↓reduceIte, mul_one]
      push_cast
      exact (Complex.conj_mul' (c p)).symm
    · intro q _ hqp
      simp only [hqp.symm, ↓reduceIte, mul_zero]
    · intro hp_abs
      exact absurd (Finset.mem_univ p) hp_abs
  have hdiff_c :
      ⟪∑ p : Fin K, c p • u p, ∑ q : Fin K, c q • u q⟫_ℂ - ∑ p : Fin K, ((‖c p‖ ^ 2 : ℝ) : ℂ) =
        ∑ p : Fin K, ∑ q : Fin K,
          (starRingEnd ℂ (c p) * c q) * (G p q - (if p = q then (1 : ℂ) else 0)) := by
    rw [hinner, hdiag, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun q _ => by ring
  have hre_sub :
      (⟪∑ p : Fin K, c p • u p, ∑ q : Fin K, c q • u q⟫_ℂ).re - S =
        (⟪∑ p : Fin K, c p • u p, ∑ q : Fin K, c q • u q⟫_ℂ -
          ∑ p : Fin K, ((‖c p‖ ^ 2 : ℝ) : ℂ)).re := by
    rw [Complex.sub_re, Complex.re_sum]
    simp only [Complex.ofReal_re]
    rfl
  have hle_sum :
      |(⟪∑ p : Fin K, c p • u p, ∑ q : Fin K, c q • u q⟫_ℂ).re - S| ≤
        ∑ p : Fin K, ∑ q : Fin K,
          (‖c p‖ * ‖c q‖) * ‖G p q - (if p = q then (1 : ℂ) else 0)‖ := by
    rw [hre_sub]
    calc
      |(⟪∑ p : Fin K, c p • u p, ∑ q : Fin K, c q • u q⟫_ℂ -
          ∑ p : Fin K, ((‖c p‖ ^ 2 : ℝ) : ℂ)).re|
          ≤ ‖⟪∑ p : Fin K, c p • u p, ∑ q : Fin K, c q • u q⟫_ℂ -
              ∑ p : Fin K, ((‖c p‖ ^ 2 : ℝ) : ℂ)‖ := Complex.abs_re_le_norm _
      _ = ‖∑ p : Fin K, ∑ q : Fin K,
              (starRingEnd ℂ (c p) * c q) * (G p q - (if p = q then (1 : ℂ) else 0))‖ := by
            rw [hdiff_c]
      _ ≤ ∑ p : Fin K, ‖∑ q : Fin K,
              (starRingEnd ℂ (c p) * c q) * (G p q - (if p = q then (1 : ℂ) else 0))‖ :=
            norm_sum_le _ _
      _ ≤ ∑ p : Fin K, ∑ q : Fin K,
              ‖(starRingEnd ℂ (c p) * c q) * (G p q - (if p = q then (1 : ℂ) else 0))‖ :=
            Finset.sum_le_sum fun p _ => norm_sum_le _ _
      _ = ∑ p : Fin K, ∑ q : Fin K,
              (‖c p‖ * ‖c q‖) * ‖G p q - (if p = q then (1 : ℂ) else 0)‖ := by
            refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_
            rw [norm_mul, norm_mul, Complex.norm_conj]
  let f : Fin K × Fin K → ℝ := fun pq => ‖c pq.1‖ * ‖c pq.2‖
  let g : Fin K × Fin K → ℝ := fun pq => ‖G pq.1 pq.2 - (if pq.1 = pq.2 then (1 : ℂ) else 0)‖
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin K × Fin K)) f g
  have hsum_fg :
      ∑ pq : Fin K × Fin K, f pq * g pq =
        ∑ p : Fin K, ∑ q : Fin K,
          (‖c p‖ * ‖c q‖) * ‖G p q - (if p = q then (1 : ℂ) else 0)‖ :=
    Fintype.sum_prod_type _
  have hsum_f2 : ∑ pq : Fin K × Fin K, f pq ^ 2 = S ^ 2 := by
    rw [Fintype.sum_prod_type]
    have h1 :
        ∑ p : Fin K, ∑ q : Fin K, (‖c p‖ * ‖c q‖) ^ 2 =
          ∑ p : Fin K, ∑ q : Fin K, ‖c p‖ ^ 2 * ‖c q‖ ^ 2 := by
      refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => mul_pow _ _ 2
    dsimp [f]
    rw [h1, ← Finset.sum_mul_sum]
    change S * S = S ^ 2
    ring
  have hsum_g2 : ∑ pq : Fin K × Fin K, g pq ^ 2 ≤ η ^ 2 := by
    rw [Fintype.sum_prod_type]
    exact hFrob
  have hsq_le : (∑ pq : Fin K × Fin K, f pq * g pq) ^ 2 ≤ (η * S) ^ 2 := by
    have hmul : (∑ pq : Fin K × Fin K, f pq ^ 2) * ∑ pq : Fin K × Fin K, g pq ^ 2 ≤ S ^ 2 * η ^ 2 := by
      rw [hsum_f2]
      exact mul_le_mul_of_nonneg_left hsum_g2 (sq_nonneg S)
    nlinarith [hcs, hmul, show S ^ 2 * η ^ 2 = (η * S) ^ 2 by ring]
  have hsum_nonneg : 0 ≤ ∑ pq : Fin K × Fin K, f pq * g pq :=
    Finset.sum_nonneg fun pq _ => mul_nonneg (mul_nonneg (norm_nonneg _) (norm_nonneg _)) (norm_nonneg _)
  have hprod_nonneg : 0 ≤ η * S := mul_nonneg hη hS_nonneg
  have hbound : ∑ pq : Fin K × Fin K, f pq * g pq ≤ η * S := by
    nlinarith
  rw [hsum_fg] at hbound
  exact hle_sum.trans hbound

/--
Exact orthogonal basis-change quadratic-form transfer:
if `e : Fin K → H` is an orthonormal basis for `ran(P)` and `u : Fin K → H` is a numerical frame
satisfying `‖∑ p, c z p • (e p - u p)‖ ≤ δ_g * ‖P z‖`, then
`|Re ⟪P (T (P z)), P z⟫ - Re ⟪T (∑ p, c z p • u p), ∑ p, c z p • u p⟫| ≤ M_T * (2δ_g + δ_g^2) * ∑ ‖c z p‖^2`.
-/
theorem basis_change_matrix_quad_transfer {K : ℕ} (T P : H →L[ℂ] H)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P) (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    {M_T δ_g : ℝ} (hMT : 0 ≤ M_T) (_hδ : 0 ≤ δ_g)
    (hTNorm : ∀ x : H, ‖T x‖ ≤ M_T * ‖x‖)
    (e u : Fin K → H) (c : H → Fin K → ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin K, c z p • e p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin K, ‖c z p‖ ^ 2)
    (hDiff : ∀ z : H, ‖∑ p : Fin K, c z p • (e p - u p)‖ ≤ δ_g * ‖P z‖) :
    ∀ z : H,
      |(⟪P (T (P z)), P z⟫_ℂ).re -
          (⟪T (∑ p : Fin K, c z p • u p), ∑ p : Fin K, c z p • u p⟫_ℂ).re| ≤
        M_T * (2 * δ_g + δ_g ^ 2) * ∑ p : Fin K, ‖c z p‖ ^ 2 := by
  intro z
  set x_e : H := P z
  set x_u : H := ∑ p : Fin K, c z p • u p
  set Δ : H := x_e - x_u
  have hΔ_eq : Δ = ∑ p : Fin K, c z p • (e p - u p) := by
    dsimp [Δ, x_e, x_u]
    rw [hExpand z, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [smul_sub]
  have hΔ_norm : ‖Δ‖ ≤ δ_g * ‖x_e‖ := by
    rw [hΔ_eq]
    exact hDiff z
  have hx_u_eq : x_u = x_e - Δ := by
    dsimp [Δ]
    abel
  have hPIdem_z : P (P z) = P z := by
    simpa [ContinuousLinearMap.comp_apply] using congrArg (fun op : H →L[ℂ] H => op z) hIdem
  have hPTP : ⟪P (T x_e), x_e⟫_ℂ = ⟪T x_e, x_e⟫_ℂ := by
    dsimp [x_e]
    rw [hPSymm (T (P z)) (P z), hPIdem_z]
  have hcross_re : (⟪T Δ, x_e⟫_ℂ).re = (⟪T x_e, Δ⟫_ℂ).re := by
    rw [hTSymm Δ x_e, ← inner_conj_symm, Complex.conj_re]
  have hdiff_c :
      ⟪T x_e, x_e⟫_ℂ - ⟪T x_u, x_u⟫_ℂ =
        ⟪T x_e, Δ⟫_ℂ + ⟪T Δ, x_e⟫_ℂ - ⟪T Δ, Δ⟫_ℂ := by
    simp only [hx_u_eq, map_sub, inner_sub_left, inner_sub_right]
    ring
  have hdiff_re :
      (⟪P (T x_e), x_e⟫_ℂ).re - (⟪T x_u, x_u⟫_ℂ).re =
        2 * (⟪T x_e, Δ⟫_ℂ).re - (⟪T Δ, Δ⟫_ℂ).re := by
    rw [hPTP, ← Complex.sub_re, hdiff_c, Complex.sub_re, Complex.add_re, hcross_re]
    ring
  have hxe_Δ : |(⟪T x_e, Δ⟫_ℂ).re| ≤ M_T * δ_g * ‖x_e‖ ^ 2 := by
    calc
      |(⟪T x_e, Δ⟫_ℂ).re| ≤ ‖⟪T x_e, Δ⟫_ℂ‖ := Complex.abs_re_le_norm _
      _ ≤ ‖T x_e‖ * ‖Δ‖ := norm_inner_le_norm _ _
      _ ≤ (M_T * ‖x_e‖) * (δ_g * ‖x_e‖) :=
          mul_le_mul (hTNorm x_e) hΔ_norm (norm_nonneg _) (mul_nonneg hMT (norm_nonneg _))
      _ = M_T * δ_g * ‖x_e‖ ^ 2 := by ring
  have hΔΔ : |(⟪T Δ, Δ⟫_ℂ).re| ≤ M_T * δ_g ^ 2 * ‖x_e‖ ^ 2 := by
    calc
      |(⟪T Δ, Δ⟫_ℂ).re| ≤ ‖⟪T Δ, Δ⟫_ℂ‖ := Complex.abs_re_le_norm _
      _ ≤ ‖T Δ‖ * ‖Δ‖ := norm_inner_le_norm _ _
      _ ≤ (M_T * ‖Δ‖) * ‖Δ‖ := mul_le_mul_of_nonneg_right (hTNorm Δ) (norm_nonneg _)
      _ = M_T * ‖Δ‖ ^ 2 := by ring
      _ ≤ M_T * (δ_g * ‖x_e‖) ^ 2 := by
          refine mul_le_mul_of_nonneg_left ?_ hMT
          exact pow_le_pow_left₀ (norm_nonneg _) hΔ_norm 2
      _ = M_T * δ_g ^ 2 * ‖x_e‖ ^ 2 := by ring
  rw [hdiff_re]
  calc
    |2 * (⟪T x_e, Δ⟫_ℂ).re - (⟪T Δ, Δ⟫_ℂ).re|
        ≤ |2 * (⟪T x_e, Δ⟫_ℂ).re| + |(⟪T Δ, Δ⟫_ℂ).re| := abs_sub _ _
    _ = 2 * |(⟪T x_e, Δ⟫_ℂ).re| + |(⟪T Δ, Δ⟫_ℂ).re| := by
          rw [abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
    _ ≤ 2 * (M_T * δ_g * ‖x_e‖ ^ 2) + M_T * δ_g ^ 2 * ‖x_e‖ ^ 2 :=
          add_le_add (mul_le_mul_of_nonneg_left hxe_Δ (by norm_num)) hΔΔ
    _ = M_T * (2 * δ_g + δ_g ^ 2) * ‖x_e‖ ^ 2 := by ring
    _ = M_T * (2 * δ_g + δ_g ^ 2) * ∑ p : Fin K, ‖c z p‖ ^ 2 := by
          rw [← hParseval z]

/--
Channel-coupling residual transfer under orthonormalization `e_p = u_p + ∑_q E_{qp} u_q`:
when `∑_q ‖E_{qp}‖^2 ≤ δ_g^2`, `‖(1 - P)(T u_q)‖ ≤ b_hat_q`, and `∑_q b_hat_q^2 ≤ B_norm^2`,
the exact orthonormal basis residuals obey `‖(1 - P)(T e_p)‖ ≤ b_hat_p + δ_g * B_norm`.
-/
theorem basis_change_channel_residual_transfer {K : ℕ} (T P : H →L[ℂ] H)
    (e u : Fin K → H) (E : Fin K → Fin K → ℂ) (b_hat : Fin K → ℝ) {δ_g B_norm : ℝ}
    (hδ : 0 ≤ δ_g) (hB : 0 ≤ B_norm)
    (hRel : ∀ p : Fin K, e p = u p + ∑ q : Fin K, E q p • u q)
    (hCol : ∀ p : Fin K, ∑ q : Fin K, ‖E q p‖ ^ 2 ≤ δ_g ^ 2)
    (hRes : ∀ q : Fin K, ‖(1 - P) (T (u q))‖ ≤ b_hat q)
    (hB_frob : ∑ q : Fin K, b_hat q ^ 2 ≤ B_norm ^ 2) :
    ∀ p : Fin K, ‖(1 - P) (T (e p))‖ ≤ b_hat p + δ_g * B_norm := by
  intro p
  set Q : H →L[ℂ] H := 1 - P
  have hQTe : Q (T (e p)) = Q (T (u p)) + ∑ q : Fin K, E q p • Q (T (u q)) := by
    rw [hRel p, map_add, map_add, map_sum, map_sum]
    congr 1
    refine Finset.sum_congr rfl fun q _ => ?_
    rw [map_smul, map_smul]
  have htri :
      ‖Q (T (e p))‖ ≤ ‖Q (T (u p))‖ + ∑ q : Fin K, ‖E q p‖ * ‖Q (T (u q))‖ := by
    rw [hQTe]
    calc
      ‖Q (T (u p)) + ∑ q : Fin K, E q p • Q (T (u q))‖
          ≤ ‖Q (T (u p))‖ + ‖∑ q : Fin K, E q p • Q (T (u q))‖ := norm_add_le _ _
      _ ≤ ‖Q (T (u p))‖ + ∑ q : Fin K, ‖E q p • Q (T (u q))‖ :=
            add_le_add le_rfl (norm_sum_le _ _)
      _ = ‖Q (T (u p))‖ + ∑ q : Fin K, ‖E q p‖ * ‖Q (T (u q))‖ := by
            congr 1
            refine Finset.sum_congr rfl fun q _ => norm_smul _ _
  have hsum_b :
      ∑ q : Fin K, ‖E q p‖ * ‖Q (T (u q))‖ ≤ ∑ q : Fin K, ‖E q p‖ * b_hat q :=
    Finset.sum_le_sum fun q _ => mul_le_mul_of_nonneg_left (hRes q) (norm_nonneg _)
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin K)) (fun q => ‖E q p‖) b_hat
  have hprod :
      (∑ q : Fin K, ‖E q p‖ ^ 2) * ∑ q : Fin K, b_hat q ^ 2 ≤ (δ_g * B_norm) ^ 2 := by
    have h1 := mul_le_mul (hCol p) hB_frob (Finset.sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg δ_g)
    linarith [show δ_g ^ 2 * B_norm ^ 2 = (δ_g * B_norm) ^ 2 by ring]
  have hsum_nonneg : 0 ≤ ∑ q : Fin K, ‖E q p‖ * b_hat q := by
    refine Finset.sum_nonneg fun q _ => ?_
    exact mul_nonneg (norm_nonneg _) (le_trans (norm_nonneg _) (hRes q))
  have hcs_lin : ∑ q : Fin K, ‖E q p‖ * b_hat q ≤ δ_g * B_norm := by
    have hsq : (∑ q : Fin K, ‖E q p‖ * b_hat q) ^ 2 ≤ (δ_g * B_norm) ^ 2 := hcs.trans hprod
    nlinarith [mul_nonneg hδ hB]
  linarith [htri, hRes p, hsum_b, hcs_lin]

end GlobalPolyBasisTransfer

/-! ### Part 2: Sub-Machine-Epsilon Arbitrary-Precision Arrow-Schur Cholesky Certificates -/

section ArrowSchurCholesky

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]

/--
Cholesky factorization positivity: if a `K × K` real matrix `M` dominates `L * Lᵀ`
on the diagonal (`∑ r, L p r * L p r ≤ M p p`) and equals `L * Lᵀ` off the diagonal,
then its quadratic form `∑_{p,q} M_{pq} x_p x_q` is everywhere nonnegative.
-/
theorem cholesky_factor_quad_nonneg {K : ℕ} (M L : Fin K → Fin K → ℝ)
    (hDiag : ∀ p : Fin K, ∑ r : Fin K, L p r * L p r ≤ M p p)
    (hOff : ∀ p q : Fin K, p ≠ q → M p q = ∑ r : Fin K, L p r * L q r)
    (x : Fin K → ℝ) :
    0 ≤ ∑ p : Fin K, ∑ q : Fin K, M p q * x p * x q := by
  have hL_sq :
      ∑ p : Fin K, ∑ q : Fin K, (∑ r : Fin K, L p r * L q r) * x p * x q =
        ∑ r : Fin K, (∑ p : Fin K, L p r * x p) ^ 2 := by
    calc
      ∑ p : Fin K, ∑ q : Fin K, (∑ r : Fin K, L p r * L q r) * x p * x q
          = ∑ p : Fin K, ∑ q : Fin K, ∑ r : Fin K, (L p r * x p) * (L q r * x q) := by
            refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_
            rw [Finset.sum_mul, Finset.sum_mul]
            refine Finset.sum_congr rfl fun r _ => by ring
      _ = ∑ p : Fin K, ∑ r : Fin K, ∑ q : Fin K, (L p r * x p) * (L q r * x q) := by
            refine Finset.sum_congr rfl fun p _ => Finset.sum_comm
      _ = ∑ r : Fin K, ∑ p : Fin K, ∑ q : Fin K, (L p r * x p) * (L q r * x q) :=
            Finset.sum_comm
      _ = ∑ r : Fin K, (∑ p : Fin K, L p r * x p) ^ 2 := by
            refine Finset.sum_congr rfl fun r _ => ?_
            rw [sq, Finset.sum_mul_sum]
  have hM_ge :
      ∑ p : Fin K, ∑ q : Fin K, (∑ r : Fin K, L p r * L q r) * x p * x q ≤
        ∑ p : Fin K, ∑ q : Fin K, M p q * x p * x q := by
    refine Finset.sum_le_sum fun p _ => ?_
    rw [← Finset.add_sum_erase Finset.univ (fun q => (∑ r : Fin K, L p r * L q r) * x p * x q)
        (Finset.mem_univ p)]
    rw [← Finset.add_sum_erase Finset.univ (fun q => M p q * x p * x q) (Finset.mem_univ p)]
    refine add_le_add ?_ (Finset.sum_le_sum fun q hq => ?_)
    · have hx2 : 0 ≤ x p * x p := mul_self_nonneg (x p)
      have hmul := mul_le_mul_of_nonneg_right (hDiag p) hx2
      linarith [show (∑ r : Fin K, L p r * L p r) * x p * x p =
            (∑ r : Fin K, L p r * L p r) * (x p * x p) by ring,
        show M p p * x p * x p = M p p * (x p * x p) by ring]
    · have hpq : p ≠ q := (Finset.mem_erase.mp hq).1.symm
      rw [hOff p q hpq]
  have hsum_nonneg : 0 ≤ ∑ r : Fin K, (∑ p : Fin K, L p r * x p) ^ 2 :=
    Finset.sum_nonneg fun r _ => sq_nonneg _
  linarith [hL_sq, hM_ge, hsum_nonneg]

/--
**Arrow-Schur Cholesky Certificate Soundness:**
If the `K × K` Arrow-Schur comparison matrices `S_+` and `S_-` admit lower-triangular Cholesky
factors `L_pos, L_neg` at level `μ < 1` above `d_cusp + d_smooth`, then `T` is a strict contraction `r < 1`.
-/
theorem arrow_schur_cholesky_certificate_valid {K : ℕ} (T P : H →L[ℂ] H)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P) (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (e : Fin K → H) (c : H → Fin K → ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin K, c z p • e p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin K, ‖c z p‖ ^ 2)
    {A_diag_lo A_diag_hi b : Fin K → ℝ} {A_off : Fin K → Fin K → ℝ}
    {d_cusp d_smooth μ : ℝ}
    (hb : ∀ p : Fin K, 0 ≤ b p) (hc : 0 ≤ d_cusp) (hs : 0 ≤ d_smooth)
    (hdμ : d_cusp + d_smooth < μ) (hμ1 : μ < 1)
    (hDiagLo : ∀ p : Fin K, A_diag_lo p ≤ (⟪T (e p), e p⟫_ℂ).re)
    (hDiagHi : ∀ p : Fin K, (⟪T (e p), e p⟫_ℂ).re ≤ A_diag_hi p)
    (hOff : ∀ p q : Fin K, p ≠ q → ‖⟪T (e p), e q⟫_ℂ‖ ≤ A_off p q)
    (hChannel : ∀ p : Fin K, ‖(1 - P) (T (e p))‖ ≤ b p)
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (L_pos L_neg : Fin K → Fin K → ℝ)
    (hCholPosDiag : ∀ p : Fin K,
      ∑ r : Fin K, L_pos p r * L_pos p r ≤
        μ - A_diag_hi p - b p ^ 2 / (μ - (d_cusp + d_smooth)))
    (hCholPosOff : ∀ p q : Fin K, p ≠ q →
      -(A_off p q + b p * b q / (μ - (d_cusp + d_smooth))) = ∑ r : Fin K, L_pos p r * L_pos q r)
    (hCholNegDiag : ∀ p : Fin K,
      ∑ r : Fin K, L_neg p r * L_neg p r ≤
        μ + A_diag_lo p - b p ^ 2 / (μ - (d_cusp + d_smooth)))
    (hCholNegOff : ∀ p q : Fin K, p ≠ q →
      -(A_off p q + b p * b q / (μ - (d_cusp + d_smooth))) = ∑ r : Fin K, L_neg p r * L_neg q r) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖T x‖ ≤ r * ‖x‖ := by
  set d : ℝ := d_cusp + d_smooth
  let S_pos : Fin K → Fin K → ℝ := fun p q =>
    if p = q then μ - A_diag_hi p - b p ^ 2 / (μ - d)
    else -(A_off p q + b p * b q / (μ - d))
  let S_neg : Fin K → Fin K → ℝ := fun p q =>
    if p = q then μ + A_diag_lo p - b p ^ 2 / (μ - d)
    else -(A_off p q + b p * b q / (μ - d))
  have hS_pos_nonneg : ∀ x : Fin K → ℝ, 0 ≤ ∑ p : Fin K, ∑ q : Fin K, S_pos p q * x p * x q :=
    cholesky_factor_quad_nonneg S_pos L_pos
      (fun p => by simpa [S_pos] using hCholPosDiag p)
      (fun p q hpq => by simpa [S_pos, hpq] using hCholPosOff p q hpq)
  have hS_neg_nonneg : ∀ x : Fin K → ℝ, 0 ≤ ∑ p : Fin K, ∑ q : Fin K, S_neg p q * x p * x q :=
    cholesky_factor_quad_nonneg S_neg L_neg
      (fun p => by simpa [S_neg] using hCholNegDiag p)
      (fun p q hpq => by simpa [S_neg, hpq] using hCholNegOff p q hpq)
  have hPTP_expand : ∀ z : H,
      (⟪P (T (P z)), P z⟫_ℂ).re =
        ∑ p : Fin K, ‖c z p‖ ^ 2 * (⟪T (e p), e p⟫_ℂ).re +
          ∑ p : Fin K, ∑ q ∈ Finset.univ.erase p,
            ((starRingEnd ℂ (c z p) * c z q) * ⟪T (e p), e q⟫_ℂ).re := by
    intro z
    have hPIdem_z : P (P z) = P z := by
      simpa [ContinuousLinearMap.comp_apply] using congrArg (fun op : H →L[ℂ] H => op z) hIdem
    have h1 : ⟪P (T (P z)), P z⟫_ℂ = ⟪T (P z), P z⟫_ℂ := by
      rw [hPSymm (T (P z)) (P z), hPIdem_z]
    have h2 :
        ⟪T (P z), P z⟫_ℂ =
          ∑ p : Fin K, ∑ q : Fin K, (starRingEnd ℂ (c z p) * c z q) * ⟪T (e p), e q⟫_ℂ := by
      rw [hExpand z, map_sum, sum_inner]
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [map_smul, inner_smul_left, inner_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => ?_
      rw [inner_smul_right]
      ring
    rw [h1, h2, Complex.re_sum]
    have h3 :
        ∑ p : Fin K, (∑ q : Fin K, (starRingEnd ℂ (c z p) * c z q) * ⟪T (e p), e q⟫_ℂ).re =
          ∑ p : Fin K,
            (‖c z p‖ ^ 2 * (⟪T (e p), e p⟫_ℂ).re +
              ∑ q ∈ Finset.univ.erase p, ((starRingEnd ℂ (c z p) * c z q) * ⟪T (e p), e q⟫_ℂ).re) := by
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [Complex.re_sum, ← Finset.add_sum_erase Finset.univ
        (fun q => ((starRingEnd ℂ (c z p) * c z q) * ⟪T (e p), e q⟫_ℂ).re) (Finset.mem_univ p)]
      congr 1
      have hcc : starRingEnd ℂ (c z p) * c z p = ((‖c z p‖ ^ 2 : ℝ) : ℂ) := by
        push_cast
        exact Complex.conj_mul' (c z p)
      rw [hcc, Complex.re_ofReal_mul]
    rw [h3, Finset.sum_add_distrib]
  have hArrowPos : ∀ z : H,
      (⟪P (T (P z)), P z⟫_ℂ).re + (∑ p : Fin K, b p * ‖c z p‖) ^ 2 / (μ - d) ≤
        μ * ∑ p : Fin K, ‖c z p‖ ^ 2 := by
    intro z
    let x : Fin K → ℝ := fun p => ‖c z p‖
    have hQuad_le :
        (⟪P (T (P z)), P z⟫_ℂ).re ≤
          ∑ p : Fin K, A_diag_hi p * x p ^ 2 +
            ∑ p : Fin K, ∑ q ∈ Finset.univ.erase p, A_off p q * x p * x q := by
      rw [hPTP_expand z]
      refine add_le_add (Finset.sum_le_sum fun p _ => ?_) (Finset.sum_le_sum fun p _ => ?_)
      · rw [mul_comm]
        exact mul_le_mul_of_nonneg_right (hDiagHi p) (sq_nonneg _)
      · refine Finset.sum_le_sum fun q hq => ?_
        have hpq : p ≠ q := (Finset.mem_erase.mp hq).1.symm
        calc
          ((starRingEnd ℂ (c z p) * c z q) * ⟪T (e p), e q⟫_ℂ).re
              ≤ ‖(starRingEnd ℂ (c z p) * c z q) * ⟪T (e p), e q⟫_ℂ‖ := Complex.re_le_norm _
          _ = x p * x q * ‖⟪T (e p), e q⟫_ℂ‖ := by
                rw [norm_mul, norm_mul, Complex.norm_conj]
          _ ≤ x p * x q * A_off p q :=
                mul_le_mul_of_nonneg_left (hOff p q hpq) (mul_nonneg (norm_nonneg _) (norm_nonneg _))
          _ = A_off p q * x p * x q := by ring
    have hb_split :
        (∑ p : Fin K, b p * x p) ^ 2 / (μ - d) =
          ∑ p : Fin K, (b p ^ 2 / (μ - d)) * x p ^ 2 +
            ∑ p : Fin K, ∑ q ∈ Finset.univ.erase p, (b p * b q / (μ - d)) * x p * x q := by
      have hfull :
          (∑ p : Fin K, b p * x p) ^ 2 / (μ - d) =
            ∑ p : Fin K, ∑ q : Fin K, (b p * b q / (μ - d)) * x p * x q := by
        rw [sq, Finset.sum_mul_sum, Finset.sum_div]
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [Finset.sum_div]
        refine Finset.sum_congr rfl fun q _ => by ring
      rw [hfull]
      have hsplit :
          ∑ p : Fin K, ∑ q : Fin K, (b p * b q / (μ - d)) * x p * x q =
            ∑ p : Fin K, ((b p ^ 2 / (μ - d)) * x p ^ 2 +
              ∑ q ∈ Finset.univ.erase p, (b p * b q / (μ - d)) * x p * x q) := by
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [← Finset.add_sum_erase Finset.univ
          (fun q => (b p * b q / (μ - d)) * x p * x q) (Finset.mem_univ p)]
        congr 1
        ring
      rw [hsplit, Finset.sum_add_distrib]
    have hS_split :
        ∑ p : Fin K, ∑ q : Fin K, S_pos p q * x p * x q =
          μ * ∑ p : Fin K, x p ^ 2 -
            ((∑ p : Fin K, A_diag_hi p * x p ^ 2 +
                ∑ p : Fin K, ∑ q ∈ Finset.univ.erase p, A_off p q * x p * x q) +
              (∑ p : Fin K, (b p ^ 2 / (μ - d)) * x p ^ 2 +
                ∑ p : Fin K, ∑ q ∈ Finset.univ.erase p, (b p * b q / (μ - d)) * x p * x q)) := by
      have h1 :
          ∑ p : Fin K, ∑ q : Fin K, S_pos p q * x p * x q =
            ∑ p : Fin K, ((μ * x p ^ 2 - A_diag_hi p * x p ^ 2 - (b p ^ 2 / (μ - d)) * x p ^ 2) +
              ∑ q ∈ Finset.univ.erase p,
                (-(A_off p q * x p * x q) + -((b p * b q / (μ - d)) * x p * x q))) := by
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [← Finset.add_sum_erase Finset.univ (fun q => S_pos p q * x p * x q) (Finset.mem_univ p)]
        congr 1
        · dsimp [S_pos]; simp only [↓reduceIte]; ring
        · refine Finset.sum_congr rfl fun q hq => ?_
          have hpq : p ≠ q := (Finset.mem_erase.mp hq).1.symm
          dsimp [S_pos]; simp only [hpq, ↓reduceIte]; ring
      rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_sub_distrib, Finset.mul_sum]
      have h_off :
          ∑ p : Fin K, ∑ q ∈ Finset.univ.erase p,
              (-(A_off p q * x p * x q) + -((b p * b q / (μ - d)) * x p * x q)) =
            -(∑ p : Fin K, ∑ q ∈ Finset.univ.erase p, A_off p q * x p * x q) -
              (∑ p : Fin K, ∑ q ∈ Finset.univ.erase p, (b p * b q / (μ - d)) * x p * x q) := by
        simp_rw [Finset.sum_add_distrib, Finset.sum_neg_distrib]
        ring
      rw [h_off]
      ring
    have hS0 := hS_pos_nonneg x
    linarith [hQuad_le, hb_split, hS_split, hS0]
  have hArrowNeg : ∀ z : H,
      -(⟪P (T (P z)), P z⟫_ℂ).re + (∑ p : Fin K, b p * ‖c z p‖) ^ 2 / (μ - d) ≤
        μ * ∑ p : Fin K, ‖c z p‖ ^ 2 := by
    intro z
    let x : Fin K → ℝ := fun p => ‖c z p‖
    have hQuad_le :
        -(⟪P (T (P z)), P z⟫_ℂ).re ≤
          ∑ p : Fin K, (-A_diag_lo p) * x p ^ 2 +
            ∑ p : Fin K, ∑ q ∈ Finset.univ.erase p, A_off p q * x p * x q := by
      rw [hPTP_expand z, neg_add, ← Finset.sum_neg_distrib, ← Finset.sum_neg_distrib]
      refine add_le_add (Finset.sum_le_sum fun p _ => ?_) (Finset.sum_le_sum fun p _ => ?_)
      · have hdiag_neg : -(x p ^ 2 * (⟪T (e p), e p⟫_ℂ).re) ≤ (-A_diag_lo p) * x p ^ 2 := by
          have h1 : A_diag_lo p * x p ^ 2 ≤ (⟪T (e p), e p⟫_ℂ).re * x p ^ 2 :=
            mul_le_mul_of_nonneg_right (hDiagLo p) (sq_nonneg _)
          linarith
        exact hdiag_neg
      · rw [← Finset.sum_neg_distrib]
        refine Finset.sum_le_sum fun q hq => ?_
        have hpq : p ≠ q := (Finset.mem_erase.mp hq).1.symm
        calc
          -((starRingEnd ℂ (c z p) * c z q) * ⟪T (e p), e q⟫_ℂ).re
              ≤ |((starRingEnd ℂ (c z p) * c z q) * ⟪T (e p), e q⟫_ℂ).re| := neg_le_abs _
          _ ≤ ‖(starRingEnd ℂ (c z p) * c z q) * ⟪T (e p), e q⟫_ℂ‖ := Complex.abs_re_le_norm _
          _ = x p * x q * ‖⟪T (e p), e q⟫_ℂ‖ := by
                rw [norm_mul, norm_mul, Complex.norm_conj]
          _ ≤ x p * x q * A_off p q :=
                mul_le_mul_of_nonneg_left (hOff p q hpq) (mul_nonneg (norm_nonneg _) (norm_nonneg _))
          _ = A_off p q * x p * x q := by ring
    have hb_split :
        (∑ p : Fin K, b p * x p) ^ 2 / (μ - d) =
          ∑ p : Fin K, (b p ^ 2 / (μ - d)) * x p ^ 2 +
            ∑ p : Fin K, ∑ q ∈ Finset.univ.erase p, (b p * b q / (μ - d)) * x p * x q := by
      have hfull :
          (∑ p : Fin K, b p * x p) ^ 2 / (μ - d) =
            ∑ p : Fin K, ∑ q : Fin K, (b p * b q / (μ - d)) * x p * x q := by
        rw [sq, Finset.sum_mul_sum, Finset.sum_div]
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [Finset.sum_div]
        refine Finset.sum_congr rfl fun q _ => by ring
      rw [hfull]
      have hsplit :
          ∑ p : Fin K, ∑ q : Fin K, (b p * b q / (μ - d)) * x p * x q =
            ∑ p : Fin K, ((b p ^ 2 / (μ - d)) * x p ^ 2 +
              ∑ q ∈ Finset.univ.erase p, (b p * b q / (μ - d)) * x p * x q) := by
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [← Finset.add_sum_erase Finset.univ
          (fun q => (b p * b q / (μ - d)) * x p * x q) (Finset.mem_univ p)]
        congr 1
        ring
      rw [hsplit, Finset.sum_add_distrib]
    have hS_split :
        ∑ p : Fin K, ∑ q : Fin K, S_neg p q * x p * x q =
          μ * ∑ p : Fin K, x p ^ 2 -
            ((∑ p : Fin K, (-A_diag_lo p) * x p ^ 2 +
                ∑ p : Fin K, ∑ q ∈ Finset.univ.erase p, A_off p q * x p * x q) +
              (∑ p : Fin K, (b p ^ 2 / (μ - d)) * x p ^ 2 +
                ∑ p : Fin K, ∑ q ∈ Finset.univ.erase p, (b p * b q / (μ - d)) * x p * x q)) := by
      have h1 :
          ∑ p : Fin K, ∑ q : Fin K, S_neg p q * x p * x q =
            ∑ p : Fin K, ((μ * x p ^ 2 + A_diag_lo p * x p ^ 2 - (b p ^ 2 / (μ - d)) * x p ^ 2) +
              ∑ q ∈ Finset.univ.erase p,
                (-(A_off p q * x p * x q) + -((b p * b q / (μ - d)) * x p * x q))) := by
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [← Finset.add_sum_erase Finset.univ (fun q => S_neg p q * x p * x q) (Finset.mem_univ p)]
        congr 1
        · dsimp [S_neg]; simp only [↓reduceIte]; ring
        · refine Finset.sum_congr rfl fun q hq => ?_
          have hpq : p ≠ q := (Finset.mem_erase.mp hq).1.symm
          dsimp [S_neg]; simp only [hpq, ↓reduceIte]; ring
      have h_add_neg :
          ∑ p : Fin K, (μ * x p ^ 2 + A_diag_lo p * x p ^ 2 - (b p ^ 2 / (μ - d)) * x p ^ 2) =
            ∑ p : Fin K, μ * x p ^ 2 - ∑ p : Fin K, (-A_diag_lo p) * x p ^ 2 -
              ∑ p : Fin K, (b p ^ 2 / (μ - d)) * x p ^ 2 := by
        have h_rw :
            ∑ p : Fin K, (μ * x p ^ 2 + A_diag_lo p * x p ^ 2 - (b p ^ 2 / (μ - d)) * x p ^ 2) =
              ∑ p : Fin K, (μ * x p ^ 2 - (-A_diag_lo p) * x p ^ 2 - (b p ^ 2 / (μ - d)) * x p ^ 2) := by
          refine Finset.sum_congr rfl fun p _ => by ring
        rw [h_rw, Finset.sum_sub_distrib, Finset.sum_sub_distrib]
      rw [h1, Finset.sum_add_distrib, h_add_neg, Finset.mul_sum]
      have h_off :
          ∑ p : Fin K, ∑ q ∈ Finset.univ.erase p,
              (-(A_off p q * x p * x q) + -((b p * b q / (μ - d)) * x p * x q)) =
            -(∑ p : Fin K, ∑ q ∈ Finset.univ.erase p, A_off p q * x p * x q) -
              (∑ p : Fin K, ∑ q ∈ Finset.univ.erase p, (b p * b q / (μ - d)) * x p * x q) := by
        simp_rw [Finset.sum_add_distrib, Finset.sum_neg_distrib]
        ring
      rw [h_off]
      ring
    have hS0 := hS_neg_nonneg x
    linarith [hQuad_le, hb_split, hS_split, hS0]
  exact HilbertPolya.SeesawReduction.strict_contraction_of_multichannel_arrow_seesaw
    T P hTSymm hIdem hPSymm e c hExpand hParseval hb hc hs hdμ hμ1 hChannel hQQ hArrowPos hArrowNeg

/--
**Sub-Machine-Epsilon Arbitrary-Precision Certificate Validity:**
For any `ℝ`-valued Arrow-Schur bound `μ < 1` (even when `0 < 1 - μ < ε` for arbitrarily small
`ε > 0`, e.g. `ε = 2^(-53)` in IEEE-754 binary64), `T` is strictly contractive with positive margin
`0 < 1 - r` and both `I - T` and `I + T` have trivial kernels.
-/
theorem sub_machine_eps_contraction_and_invertibility {K : ℕ} (T P : H →L[ℂ] H)
    (hTSymm : ∀ x y : H, ⟪T x, y⟫_ℂ = ⟪x, T y⟫_ℂ)
    (hIdem : P ∘L P = P) (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (e : Fin K → H) (c : H → Fin K → ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin K, c z p • e p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin K, ‖c z p‖ ^ 2)
    {b : Fin K → ℝ} {d_cusp d_smooth μ ε : ℝ}
    (hb : ∀ p : Fin K, 0 ≤ b p) (hc : 0 ≤ d_cusp) (hs : 0 ≤ d_smooth)
    (hdμ : d_cusp + d_smooth < μ) (hμ1 : μ < 1) (_hSubEps : 1 - μ < ε)
    (hChannel : ∀ p : Fin K, ‖(1 - P) (T (e p))‖ ≤ b p)
    (hQQ : ∀ w : H, |(⟪(1 - P) (T ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      (d_cusp + d_smooth) * ‖(1 - P) w‖ ^ 2)
    (hArrowPos : ∀ z : H,
      (⟪P (T (P z)), P z⟫_ℂ).re + (∑ p : Fin K, b p * ‖c z p‖) ^ 2 / (μ - (d_cusp + d_smooth)) ≤
        μ * ∑ p : Fin K, ‖c z p‖ ^ 2)
    (hArrowNeg : ∀ z : H,
      -(⟪P (T (P z)), P z⟫_ℂ).re + (∑ p : Fin K, b p * ‖c z p‖) ^ 2 / (μ - (d_cusp + d_smooth)) ≤
        μ * ∑ p : Fin K, ‖c z p‖ ^ 2) :
    ∃ r : ℝ, r < 1 ∧ 0 < 1 - r ∧ (∀ x : H, ‖T x‖ ≤ r * ‖x‖) ∧
      (∀ x : H, x ≠ 0 → x - T x ≠ 0 ∧ x + T x ≠ 0) := by
  obtain ⟨r, hr1, hrT⟩ :=
    HilbertPolya.SeesawReduction.strict_contraction_of_multichannel_arrow_seesaw
      T P hTSymm hIdem hPSymm e c hExpand hParseval hb hc hs hdμ hμ1 hChannel hQQ hArrowPos hArrowNeg
  refine ⟨r, hr1, sub_pos.mpr hr1, hrT, ?_⟩
  intro x hx
  have hx_pos : 0 < (1 - r) * ‖x‖ ^ 2 :=
    mul_pos (sub_pos.mpr hr1) (sq_pos_of_pos (norm_pos_iff.mpr hx))
  have hre_bound : |(⟪T x, x⟫_ℂ).re| ≤ r * ‖x‖ ^ 2 := by
    calc
      |(⟪T x, x⟫_ℂ).re| ≤ ‖⟪T x, x⟫_ℂ‖ := Complex.abs_re_le_norm _
      _ ≤ ‖T x‖ * ‖x‖ := norm_inner_le_norm (T x) x
      _ ≤ (r * ‖x‖) * ‖x‖ := mul_le_mul_of_nonneg_right (hrT x) (norm_nonneg x)
      _ = r * ‖x‖ ^ 2 := by ring
  have h_abs := abs_le.mp hre_bound
  have hself : (⟪x, x⟫_ℂ).re = ‖x‖ ^ 2 := by
    simpa using inner_self_eq_norm_sq (𝕜 := ℂ) x
  have hsub : (1 - r) * ‖x‖ ^ 2 ≤ (⟪x - T x, x⟫_ℂ).re := by
    rw [inner_sub_left, Complex.sub_re, hself]
    linarith [h_abs.2, show (1 - r) * ‖x‖ ^ 2 = ‖x‖ ^ 2 - r * ‖x‖ ^ 2 by ring]
  have hadd : (1 - r) * ‖x‖ ^ 2 ≤ (⟪x + T x, x⟫_ℂ).re := by
    rw [inner_add_left, Complex.add_re, hself]
    linarith [h_abs.1, show (1 - r) * ‖x‖ ^ 2 = ‖x‖ ^ 2 - r * ‖x‖ ^ 2 by ring]
  constructor
  · intro h0
    rw [h0, inner_zero_left, Complex.zero_re] at hsub
    linarith
  · intro h0
    rw [h0, inner_zero_left, Complex.zero_re] at hadd
    linarith

end ArrowSchurCholesky

/-! ### Part 3: Two-Level Nested Subspace Residual & Coarse Deflation Transfer -/

section NestedSubspaces

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]

/--
Two-level nested orthogonal projection decomposition (`U_K ⊆ V_{M_W}`):
if `P_U` and `P_W` are symmetric orthogonal projections with `P_W ∘L P_U = P_U`, then `P_U ∘L P_W = P_U`,
`P_W - P_U` is a symmetric orthogonal projection orthogonal to `1 - P_W`, and
`‖(1 - P_U) x‖^2 = ‖(P_W - P_U) x‖^2 + ‖(1 - P_W) x‖^2`.
-/
theorem nested_subspace_orth_decomp (P_U P_W : H →L[ℂ] H)
    (hIdemU : P_U ∘L P_U = P_U) (hSymmU : ∀ x y : H, ⟪P_U x, y⟫_ℂ = ⟪x, P_U y⟫_ℂ)
    (hIdemW : P_W ∘L P_W = P_W) (hSymmW : ∀ x y : H, ⟪P_W x, y⟫_ℂ = ⟪x, P_W y⟫_ℂ)
    (hNested : P_W ∘L P_U = P_U) (x : H) :
    P_U ∘L P_W = P_U ∧
      ((P_W - P_U) ∘L (P_W - P_U) = P_W - P_U) ∧
      ⟪(P_W - P_U) x, (1 - P_W) x⟫_ℂ = 0 ∧
      ‖(1 - P_U) x‖ ^ 2 = ‖(P_W - P_U) x‖ ^ 2 + ‖(1 - P_W) x‖ ^ 2 := by
  have hWU_app : ∀ y : H, P_W (P_U y) = P_U y := fun y => by
    simpa [ContinuousLinearMap.comp_apply] using congrArg (fun op : H →L[ℂ] H => op y) hNested
  have hUW : P_U ∘L P_W = P_U := by
    ext y
    refine ext_inner_right ℂ fun z => ?_
    change ⟪P_U (P_W y), z⟫_ℂ = ⟪P_U y, z⟫_ℂ
    rw [hSymmU (P_W y) z, hSymmW y (P_U z), hWU_app z, ← hSymmU y z]
  have hUW_app : ∀ y : H, P_U (P_W y) = P_U y := fun y => by
    simpa [ContinuousLinearMap.comp_apply] using congrArg (fun op : H →L[ℂ] H => op y) hUW
  have hUU_app : ∀ y : H, P_U (P_U y) = P_U y := fun y => by
    simpa [ContinuousLinearMap.comp_apply] using congrArg (fun op : H →L[ℂ] H => op y) hIdemU
  have hWW_app : ∀ y : H, P_W (P_W y) = P_W y := fun y => by
    simpa [ContinuousLinearMap.comp_apply] using congrArg (fun op : H →L[ℂ] H => op y) hIdemW
  have hIdemDiff : (P_W - P_U) ∘L (P_W - P_U) = P_W - P_U := by
    ext y
    change (P_W (P_W y - P_U y) - P_U (P_W y - P_U y)) = P_W y - P_U y
    rw [map_sub, map_sub, hWW_app y, hWU_app y, hUW_app y, hUU_app y]
    abel
  have horth : ⟪(P_W - P_U) x, (1 - P_W) x⟫_ℂ = 0 := by
    change ⟪P_W x - P_U x, x - P_W x⟫_ℂ = 0
    rw [inner_sub_left, inner_sub_right, inner_sub_right]
    have h1 : ⟪P_W x, P_W x⟫_ℂ = ⟪P_W x, x⟫_ℂ :=
      calc
        ⟪P_W x, P_W x⟫_ℂ = ⟪P_W (P_W x), x⟫_ℂ := (hSymmW (P_W x) x).symm
        _ = ⟪P_W x, x⟫_ℂ := by rw [hWW_app x]
    have h2 : ⟪P_U x, P_W x⟫_ℂ = ⟪P_U x, x⟫_ℂ :=
      calc
        ⟪P_U x, P_W x⟫_ℂ = ⟪P_W (P_U x), x⟫_ℂ := (hSymmW (P_U x) x).symm
        _ = ⟪P_U x, x⟫_ℂ := by rw [hWU_app x]
    rw [h1, h2]
    ring
  have horth2 : ⟪(1 - P_W) x, (P_W - P_U) x⟫_ℂ = 0 := by
    rw [← inner_conj_symm, horth, map_zero]
  have hsplit : (1 - P_U) x = (P_W - P_U) x + (1 - P_W) x := by
    change x - P_U x = (P_W x - P_U x) + (x - P_W x)
    abel
  have hre1 : (⟪(1 - P_U) x, (1 - P_U) x⟫_ℂ).re = ‖(1 - P_U) x‖ ^ 2 := by
    simpa using inner_self_eq_norm_sq (𝕜 := ℂ) ((1 - P_U) x)
  have hre2 : (⟪(P_W - P_U) x, (P_W - P_U) x⟫_ℂ).re = ‖(P_W - P_U) x‖ ^ 2 := by
    simpa using inner_self_eq_norm_sq (𝕜 := ℂ) ((P_W - P_U) x)
  have hre3 : (⟪(1 - P_W) x, (1 - P_W) x⟫_ℂ).re = ‖(1 - P_W) x‖ ^ 2 := by
    simpa using inner_self_eq_norm_sq (𝕜 := ℂ) ((1 - P_W) x)
  have hexp :
      ⟪(1 - P_U) x, (1 - P_U) x⟫_ℂ =
        ⟪(P_W - P_U) x, (P_W - P_U) x⟫_ℂ + ⟪(1 - P_W) x, (1 - P_W) x⟫_ℂ := by
    conv_lhs => rw [hsplit]
    rw [inner_add_left, inner_add_right, inner_add_right, horth, horth2, add_zero, zero_add]
  have hre := congrArg Complex.re hexp
  rw [Complex.add_re, hre1, hre2, hre3] at hre
  exact ⟨hUW, hIdemDiff, horth, hre⟩

/--
Two-level Galerkin residual Pythagoras decomposition (`U_K ⊆ V_{M_W}`):
for any basis channel `u p ∈ ran(P_U)` and any `K × K` matrix `A_mat`,
`‖(1 - P_U)(T u_p)‖^2 ≤ ‖P_W (T u_p) - ∑ q, A_{qp} u_q‖^2 + ‖(1 - P_W)(T u_p)‖^2`.
When `u_p` is an exact eigenmode of `P_W T P_W`, the first term vanishes identically.
-/
theorem two_level_galerkin_residual_pythagoras {K : ℕ} (T P_U P_W : H →L[ℂ] H)
    (hIdemU : P_U ∘L P_U = P_U) (hSymmU : ∀ x y : H, ⟪P_U x, y⟫_ℂ = ⟪x, P_U y⟫_ℂ)
    (hIdemW : P_W ∘L P_W = P_W) (hSymmW : ∀ x y : H, ⟪P_W x, y⟫_ℂ = ⟪x, P_W y⟫_ℂ)
    (hNested : P_W ∘L P_U = P_U)
    (u : Fin K → H) (hu : ∀ p : Fin K, P_U (u p) = u p) (A_mat : Fin K → Fin K → ℂ) :
    ∀ p : Fin K,
      ‖(1 - P_U) (T (u p))‖ ^ 2 ≤
        ‖P_W (T (u p)) - ∑ q : Fin K, A_mat q p • u q‖ ^ 2 + ‖(1 - P_W) (T (u p))‖ ^ 2 := by
  intro p
  obtain ⟨hUW, _, _, hpyth_WU⟩ :=
    nested_subspace_orth_decomp P_U P_W hIdemU hSymmU hIdemW hSymmW hNested (T (u p))
  have hUW_app : ∀ y : H, P_U (P_W y) = P_U y := fun y => by
    simpa [ContinuousLinearMap.comp_apply] using congrArg (fun op : H →L[ℂ] H => op y) hUW
  set res_W : H := P_W (T (u p)) - ∑ q : Fin K, A_mat q p • u q
  have h1PU_res : (1 - P_U) res_W = (P_W - P_U) (T (u p)) := by
    dsimp [res_W]
    change (P_W (T (u p)) - ∑ q : Fin K, A_mat q p • u q) -
        P_U (P_W (T (u p)) - ∑ q : Fin K, A_mat q p • u q) =
      P_W (T (u p)) - P_U (T (u p))
    rw [map_sub, map_sum, hUW_app (T (u p))]
    have hsum_U : ∑ q : Fin K, P_U (A_mat q p • u q) = ∑ q : Fin K, A_mat q p • u q := by
      refine Finset.sum_congr rfl fun q _ => ?_
      rw [map_smul, hu q]
    rw [hsum_U]
    abel
  have hpyth_U := (HilbertPolya.SeesawReduction.orthProj_pythagoras P_U hIdemU hSymmU res_W).2
  have hle_diff : ‖(P_W - P_U) (T (u p))‖ ^ 2 ≤ ‖res_W‖ ^ 2 := by
    rw [← h1PU_res]
    linarith [sq_nonneg ‖P_U res_W‖, hpyth_U]
  rw [hpyth_WU]
  exact add_le_add hle_diff le_rfl

/--
Coarse-grid deflated complement `2 × 2` Schur transfer (`V_{M_D} ⊕ V_{M_D}^⊥`):
if `(⟪H_smooth v, v⟫_ℂ).re` on `v = Q_U z` is bounded by the symmetric `2 × 2` quadratic form
`d_11 * x^2 + 2 * d_12 * x * y + d_22 * y^2` with `x^2 + y^2 ≤ ‖v‖^2` and
`d_12^2 ≤ (d_smooth - d_11) * (d_smooth - d_22)`, then `|(⟪H_smooth v, v⟫_ℂ).re| ≤ d_smooth * ‖v‖^2`.
-/
theorem coarse_deflated_complement_schur_transfer {d_11 d_12 d_22 d_smooth x y norm_v : ℝ}
    {q_val : ℝ} (hq : |q_val| ≤ d_11 * x ^ 2 + 2 * d_12 * x * y + d_22 * y ^ 2)
    (hd_smooth : 0 ≤ d_smooth)
    (hd11 : d_11 ≤ d_smooth) (_hd22 : d_22 ≤ d_smooth)
    (hdet : d_12 ^ 2 ≤ (d_smooth - d_11) * (d_smooth - d_22))
    (hnorm : x ^ 2 + y ^ 2 ≤ norm_v ^ 2) :
    |q_val| ≤ d_smooth * norm_v ^ 2 := by
  have h1 : 0 ≤ (d_smooth - d_11) * x ^ 2 - 2 * d_12 * x * y + (d_smooth - d_22) * y ^ 2 := by
    rcases eq_or_lt_of_le (sub_nonneg.mpr hd11) with h0 | hpos
    · have h12_sq : d_12 ^ 2 ≤ 0 := by nlinarith [h0, hdet]
      have h12_0 : d_12 = 0 := by nlinarith [sq_nonneg d_12]
      rw [← h0, h12_0]
      nlinarith [sq_nonneg y, sub_nonneg.mpr _hd22]
    · have hid :
          (d_smooth - d_11) * ((d_smooth - d_11) * x ^ 2 - 2 * d_12 * x * y + (d_smooth - d_22) * y ^ 2) =
            ((d_smooth - d_11) * x - d_12 * y) ^ 2 +
              ((d_smooth - d_11) * (d_smooth - d_22) - d_12 ^ 2) * y ^ 2 := by
        ring
      have hsq_pos :
          0 ≤ ((d_smooth - d_11) * x - d_12 * y) ^ 2 +
            ((d_smooth - d_11) * (d_smooth - d_22) - d_12 ^ 2) * y ^ 2 :=
        add_nonneg (sq_nonneg _) (mul_nonneg (sub_nonneg.mpr hdet) (sq_nonneg y))
      rw [← hid] at hsq_pos
      nlinarith
  have h2 : d_11 * x ^ 2 + 2 * d_12 * x * y + d_22 * y ^ 2 ≤ d_smooth * (x ^ 2 + y ^ 2) := by
    linarith
  have h3 : d_smooth * (x ^ 2 + y ^ 2) ≤ d_smooth * norm_v ^ 2 :=
    mul_le_mul_of_nonneg_left hnorm hd_smooth
  exact hq.trans (h2.trans h3)

end NestedSubspaces

/-! ### Part 4: Prime-Power + Prime Multi-Cusp Contraction Transfer -/

section PrimePowerMultiCusp

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]

/--
Multi-cusp Schur aggregation bound:
splitting `T = T_smooth + ∑ i : Fin N, T_cusp i` (representing primes and prime powers
such as `n = 1, 2, 3, 4 = 2^2, 5`), bounded cusps `‖T_cusp i x‖ ≤ s i * ‖x‖` together with
a deflated smooth quadratic bound `d_smooth` yield the complement bound `d_smooth + ∑ i, s i`.
-/
theorem multi_cusp_sum_norm_bound {N : ℕ} (T_smooth : H →L[ℂ] H)
    (T_cusp : Fin N → (H →L[ℂ] H)) (P : H →L[ℂ] H) (s : Fin N → ℝ) (d_smooth : ℝ)
    (hSmooth : ∀ w : H, |(⟪(1 - P) (T_smooth ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      d_smooth * ‖(1 - P) w‖ ^ 2)
    (hCusp : ∀ (i : Fin N) (x : H), ‖T_cusp i x‖ ≤ s i * ‖x‖)
    (hNormQ : ∀ y : H, ‖(1 - P) y‖ ≤ ‖y‖) :
    ∀ w : H,
      |(⟪(1 - P) ((T_smooth + ∑ i : Fin N, T_cusp i) ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
        (d_smooth + ∑ i : Fin N, s i) * ‖(1 - P) w‖ ^ 2 := by
  intro w
  set Q : H →L[ℂ] H := 1 - P
  have hsplit :
      (T_smooth + ∑ i : Fin N, T_cusp i) (Q w) =
        T_smooth (Q w) + ∑ i : Fin N, T_cusp i (Q w) := by
    simp only [add_apply, _root_.sum_apply]
  have hQ_split :
      Q ((T_smooth + ∑ i : Fin N, T_cusp i) (Q w)) =
        Q (T_smooth (Q w)) + ∑ i : Fin N, Q (T_cusp i (Q w)) := by
    rw [hsplit, map_add, map_sum]
  have hCusp_re :
      |(⟪∑ i : Fin N, Q (T_cusp i (Q w)), Q w⟫_ℂ).re| ≤ (∑ i : Fin N, s i) * ‖Q w‖ ^ 2 := by
    calc
      |(⟪∑ i : Fin N, Q (T_cusp i (Q w)), Q w⟫_ℂ).re|
          ≤ ‖⟪∑ i : Fin N, Q (T_cusp i (Q w)), Q w⟫_ℂ‖ := Complex.abs_re_le_norm _
      _ ≤ ‖∑ i : Fin N, Q (T_cusp i (Q w))‖ * ‖Q w‖ := norm_inner_le_norm _ _
      _ ≤ (∑ i : Fin N, ‖Q (T_cusp i (Q w))‖) * ‖Q w‖ :=
            mul_le_mul_of_nonneg_right (norm_sum_le _ _) (norm_nonneg _)
      _ ≤ (∑ i : Fin N, ‖T_cusp i (Q w)‖) * ‖Q w‖ :=
            mul_le_mul_of_nonneg_right (Finset.sum_le_sum fun i _ => hNormQ _) (norm_nonneg _)
      _ ≤ (∑ i : Fin N, s i * ‖Q w‖) * ‖Q w‖ :=
            mul_le_mul_of_nonneg_right (Finset.sum_le_sum fun i _ => hCusp i (Q w)) (norm_nonneg _)
      _ = (∑ i : Fin N, s i) * ‖Q w‖ ^ 2 := by
            rw [← Finset.sum_mul]
            ring
  rw [hQ_split, inner_add_left, Complex.add_re]
  calc
    |(⟪Q (T_smooth (Q w)), Q w⟫_ℂ).re + (⟪∑ i : Fin N, Q (T_cusp i (Q w)), Q w⟫_ℂ).re|
        ≤ |(⟪Q (T_smooth (Q w)), Q w⟫_ℂ).re| + |(⟪∑ i : Fin N, Q (T_cusp i (Q w)), Q w⟫_ℂ).re| :=
          abs_add_le _ _
    _ ≤ d_smooth * ‖Q w‖ ^ 2 + (∑ i : Fin N, s i) * ‖Q w‖ ^ 2 :=
          add_le_add (hSmooth w) hCusp_re
    _ = (d_smooth + ∑ i : Fin N, s i) * ‖Q w‖ ^ 2 := by ring

/--
**Prime-Power + Prime Multi-Cusp Contraction Transfer:**
Unifies `multi_cusp_sum_norm_bound` (for active cusps `n = 1, 2, 3, 4 = 2^2, 5`) with
`SeesawReduction.strict_contraction_of_multichannel_arrow_seesaw` to deduce strict contraction `r < 1`.
-/
theorem prime_power_multi_cusp_contraction_transfer {K N : ℕ}
    (T_smooth : H →L[ℂ] H) (T_cusp : Fin N → (H →L[ℂ] H)) (P : H →L[ℂ] H)
    (hTSymm : ∀ x y : H,
      ⟪(T_smooth + ∑ i : Fin N, T_cusp i) x, y⟫_ℂ =
        ⟪x, (T_smooth + ∑ i : Fin N, T_cusp i) y⟫_ℂ)
    (hIdem : P ∘L P = P) (hPSymm : ∀ x y : H, ⟪P x, y⟫_ℂ = ⟪x, P y⟫_ℂ)
    (e : Fin K → H) (c : H → Fin K → ℂ)
    (hExpand : ∀ z : H, P z = ∑ p : Fin K, c z p • e p)
    (hParseval : ∀ z : H, ‖P z‖ ^ 2 = ∑ p : Fin K, ‖c z p‖ ^ 2)
    {b : Fin K → ℝ} {s : Fin N → ℝ} {d_smooth μ : ℝ}
    (hb : ∀ p : Fin K, 0 ≤ b p) (hs_cusp : ∀ i : Fin N, 0 ≤ s i) (hs_smooth : 0 ≤ d_smooth)
    (hdμ : (∑ i : Fin N, s i) + d_smooth < μ) (hμ1 : μ < 1)
    (hChannel : ∀ p : Fin K, ‖(1 - P) ((T_smooth + ∑ i : Fin N, T_cusp i) (e p))‖ ≤ b p)
    (hSmooth : ∀ w : H, |(⟪(1 - P) (T_smooth ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
      d_smooth * ‖(1 - P) w‖ ^ 2)
    (hCusp : ∀ (i : Fin N) (x : H), ‖T_cusp i x‖ ≤ s i * ‖x‖)
    (hArrowPos : ∀ z : H,
      (⟪P ((T_smooth + ∑ i : Fin N, T_cusp i) (P z)), P z⟫_ℂ).re +
          (∑ p : Fin K, b p * ‖c z p‖) ^ 2 / (μ - ((∑ i : Fin N, s i) + d_smooth)) ≤
        μ * ∑ p : Fin K, ‖c z p‖ ^ 2)
    (hArrowNeg : ∀ z : H,
      -(⟪P ((T_smooth + ∑ i : Fin N, T_cusp i) (P z)), P z⟫_ℂ).re +
          (∑ p : Fin K, b p * ‖c z p‖) ^ 2 / (μ - ((∑ i : Fin N, s i) + d_smooth)) ≤
        μ * ∑ p : Fin K, ‖c z p‖ ^ 2) :
    ∃ r : ℝ, r < 1 ∧ ∀ x : H, ‖(T_smooth + ∑ i : Fin N, T_cusp i) x‖ ≤ r * ‖x‖ := by
  have hNormQ : ∀ y : H, ‖(1 - P) y‖ ≤ ‖y‖ := fun y => by
    have hpyth := (HilbertPolya.SeesawReduction.orthProj_pythagoras P hIdem hPSymm y).2
    have hsq : ‖(1 - P) y‖ ^ 2 ≤ ‖y‖ ^ 2 := by
      linarith [sq_nonneg ‖P y‖, hpyth]
    nlinarith [norm_nonneg ((1 - P) y), norm_nonneg y]
  have hQQ : ∀ w : H,
      |(⟪(1 - P) ((T_smooth + ∑ i : Fin N, T_cusp i) ((1 - P) w)), (1 - P) w⟫_ℂ).re| ≤
        ((∑ i : Fin N, s i) + d_smooth) * ‖(1 - P) w‖ ^ 2 := fun w => by
    have h1 := multi_cusp_sum_norm_bound T_smooth T_cusp P s d_smooth hSmooth hCusp hNormQ w
    linarith [h1, show (d_smooth + ∑ i : Fin N, s i) * ‖(1 - P) w‖ ^ 2 =
      ((∑ i : Fin N, s i) + d_smooth) * ‖(1 - P) w‖ ^ 2 by ring]
  have hcusp_nonneg : 0 ≤ ∑ i : Fin N, s i := Finset.sum_nonneg fun i _ => hs_cusp i
  exact HilbertPolya.SeesawReduction.strict_contraction_of_multichannel_arrow_seesaw
    (T_smooth + ∑ i : Fin N, T_cusp i) P hTSymm hIdem hPSymm e c hExpand hParseval
    hb hcusp_nonneg hs_smooth hdμ hμ1 hChannel hQQ hArrowPos hArrowNeg

/--
Strict positivity of the arithmetic Suzuki cusp weight `(n : ℝ)^ω * (1 - (p : ℝ)^(-2*ω))`
for prime powers `n = p^k` (`n ≥ 1`, `p ≥ 2`, `ω > 0`), confirming that `n = 4 = 2^2` activates
a genuine singular cusp alongside primes `p = 2, 3, 5`.
-/
theorem suzuki_prime_power_cusp_weight_pos {n p : ℕ} (hn : 0 < n) (hp : 1 < p)
    {ω : ℝ} (hω : 0 < ω) :
    0 < (n : ℝ) ^ ω * (1 - (p : ℝ) ^ (-2 * ω)) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hp_gt_one : (1 : ℝ) < (p : ℝ) := by exact_mod_cast hp
  have h1 : 0 < (n : ℝ) ^ ω := Real.rpow_pos_of_pos hn_pos ω
  have h2 : (p : ℝ) ^ (-2 * ω) < 1 := Real.rpow_lt_one_of_one_lt_of_neg hp_gt_one (by linarith)
  exact mul_pos h1 (sub_pos.mpr h2)

end PrimePowerMultiCusp

end HilbertPolya.Prime5GlobalPolySeesaw
