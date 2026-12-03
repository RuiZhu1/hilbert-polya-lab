import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Analysis.Complex.Norm

/-!
# Local Operator No-Go Theorems & Multi-Channel Seesaw Positivity (`LocalNoGo.lean`)

Strictly unconditional (zero assumption on zeta/L zeros, NEVER importing `HilbertPolya.Statements`)
structural obstructions ruling out naive local 1D single-channel Hilbert–Pólya operators while
establishing the multi-channel adjoint seesaw positivity backbone:

1. **Power-Law Weyl Counting No-Go:**
   The Riemann–von Mangoldt asymptotic count
   `N_R(E) = (E / (2 * π)) * log (E / (2 * π * e)) + 7 / 8`
   grows strictly faster than `c * E ^ α` for every `α ≤ 1` (`N_R(E) / E ^ α → +∞`) and
   strictly slower than `c * E ^ α` for every `α > 1` (`N_R(E) / E ^ α → 0`).
   Hence NO operator with power-law Weyl scaling `N(E) / E ^ α → c > 0` (such as smooth
   1D confining Schrödinger potentials `V(x) ~ |x|^p` or elliptic Laplacians on manifolds)
   can reproduce `N_R(E)` up to `o(E ^ α)` or bounded `O(1)` error.

2. **Bellissard Proper-Isometry, Approximate-Null & Deficiency `(1, 0)` Obstructions:**
   - Any proper isometry `S` (`S† ∘L S = 1` with nontrivial `(1 - S ∘L S†) v = v ≠ 0`, or
     any operator with nontrivial `ker(S†)`) is NOT surjective and admits NO bounded right or
     two-sided inverse, blocking global similarity conjugation `H = S⁻¹ H₀ S`.
   - Any operator `S` admitting a bounded-below sequence `‖ψₙ‖ ≥ c > 0` with `‖S(ψₙ)‖ → 0`
     admits NO bounded left inverse (unbounded inverse obstruction).
   - No symmetric operator can possess a non-real eigenvalue, and asymmetric deficiency spaces
     (`K₊` nontrivial while `K₋ = ⊥`, e.g. von Neumann indices `(1, 0)` for `p = -i ∂_x`
     on `L²(0, ∞)`) admit NO injective/isometric Cayley pairing `K₊ → K₋`.

3. **Adjoint Seesaw & Multi-Channel Gram Positivity:**
   - Exact seesaw nonnegativity `⟪(Θ† ∘L Θ) x, x⟫_ℂ = (‖Θ x‖ ^ 2 : ℂ)` (`re ≥ 0`).
   - Positive semi-definiteness of finite multi-channel Gram forms `0 ≤ Re ∑_{j,k} c̄_j c_k ⟪v_j, v_k⟫`.
-/

set_option autoImplicit false

namespace HilbertPolya.LocalNoGo

open Real Filter Topology
open scoped InnerProductSpace InnerProduct

/-! ### Part 1: Power-Law Weyl Counting No-Go -/

section PowerLawWeylNoGo

/-- Semiclassical Riemann–von Mangoldt / Berry–Keating `xp` mean counting function
`N_R(E) = (E / (2 * π)) * log (E / (2 * π * exp 1)) + 7 / 8`. -/
noncomputable def riemannVonMangoldtCount (E : ℝ) : ℝ :=
  E / (2 * Real.pi) * Real.log (E / (2 * Real.pi * Real.exp 1)) + 7 / 8

private lemma riemannVonMangoldtCount_div_rpow_eq {E α : ℝ} (hE : 0 < E) :
    riemannVonMangoldtCount E / E ^ α =
      E ^ (1 - α) * ((Real.log E - Real.log (2 * Real.pi * Real.exp 1)) / (2 * Real.pi)) +
        (7 / 8 : ℝ) / E ^ α := by
  have hpi : (2 * Real.pi * Real.exp 1) ≠ 0 := by positivity
  have h1a : E / E ^ α = E ^ (1 - α) := by
    rw [Real.rpow_sub hE 1 α, Real.rpow_one]
  unfold riemannVonMangoldtCount
  rw [add_div, Real.log_div hE.ne' hpi]
  calc
    E / (2 * Real.pi) * (Real.log E - Real.log (2 * Real.pi * Real.exp 1)) / E ^ α +
        7 / 8 / E ^ α
        = (E / E ^ α) * ((Real.log E - Real.log (2 * Real.pi * Real.exp 1)) / (2 * Real.pi)) +
            7 / 8 / E ^ α := by ring
    _ = E ^ (1 - α) * ((Real.log E - Real.log (2 * Real.pi * Real.exp 1)) / (2 * Real.pi)) +
          (7 / 8 : ℝ) / E ^ α := by rw [h1a]

/-- For every power `α ≤ 1`, `N_R(E) / E ^ α → +∞` as `E → +∞`. -/
theorem tendsto_riemannVonMangoldt_div_rpow_atTop_of_le_one {α : ℝ} (hα : α ≤ 1) :
    Tendsto (fun E : ℝ => riemannVonMangoldtCount E / E ^ α) atTop atTop := by
  set C : ℝ := Real.log (2 * Real.pi * Real.exp 1)
  have hbase : Tendsto (fun E : ℝ => (Real.log E - C) / (2 * Real.pi)) atTop atTop := by
    refine Tendsto.atTop_div_const (by positivity) ?_
    exact Real.tendsto_log_atTop.atTop_add tendsto_const_nhds
  refine tendsto_atTop_mono' atTop ?_ hbase
  filter_upwards [eventually_ge_atTop (1 : ℝ), hbase.eventually_ge_atTop (0 : ℝ)] with E hE1 hEpos
  have hE0 : 0 < E := zero_lt_one.trans_le hE1
  rw [riemannVonMangoldtCount_div_rpow_eq hE0]
  have hrpow1 : 1 ≤ E ^ (1 - α) := Real.one_le_rpow hE1 (sub_nonneg.mpr hα)
  have hmul : (Real.log E - C) / (2 * Real.pi) ≤
      E ^ (1 - α) * ((Real.log E - C) / (2 * Real.pi)) := by
    simpa [one_mul] using mul_le_mul_of_nonneg_right hrpow1 hEpos
  have htail : 0 ≤ (7 / 8 : ℝ) / E ^ α := by
    exact div_nonneg (by norm_num) (Real.rpow_pos_of_pos hE0 α).le
  linarith

/-- For every power `α > 1`, `N_R(E) / E ^ α → 0` as `E → +∞`. -/
theorem tendsto_riemannVonMangoldt_div_rpow_zero_of_one_lt {α : ℝ} (hα : 1 < α) :
    Tendsto (fun E : ℝ => riemannVonMangoldtCount E / E ^ α) atTop (𝓝 0) := by
  set C : ℝ := Real.log (2 * Real.pi * Real.exp 1)
  have hlog : Tendsto (fun E : ℝ => Real.log E / E ^ (α - 1)) atTop (𝓝 0) :=
    (isLittleO_log_rpow_atTop (sub_pos.mpr hα)).tendsto_div_nhds_zero
  have h1 : Tendsto (fun E : ℝ => E ^ (-(α - 1))) atTop (𝓝 0) :=
    tendsto_rpow_neg_atTop (sub_pos.mpr hα)
  have h2 : Tendsto (fun E : ℝ => E ^ (-α)) atTop (𝓝 0) :=
    tendsto_rpow_neg_atTop (zero_lt_one.trans hα)
  have hlim :
      Tendsto
        (fun E : ℝ =>
          (1 / (2 * Real.pi)) * (Real.log E / E ^ (α - 1)) -
            (C / (2 * Real.pi)) * E ^ (-(α - 1)) +
            (7 / 8 : ℝ) * E ^ (-α))
        atTop (𝓝 ((1 / (2 * Real.pi)) * 0 - (C / (2 * Real.pi)) * 0 + (7 / 8 : ℝ) * 0)) :=
    ((tendsto_const_nhds.mul hlog).sub (tendsto_const_nhds.mul h1)).add
      (tendsto_const_nhds.mul h2)
  have hzero : (1 / (2 * Real.pi)) * (0 : ℝ) - (C / (2 * Real.pi)) * 0 + (7 / 8 : ℝ) * 0 = 0 := by
    ring
  rw [hzero] at hlim
  refine hlim.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with E hE
  rw [riemannVonMangoldtCount_div_rpow_eq hE]
  have hpow_neg1 : E ^ (-(α - 1)) = E ^ (1 - α) := by
    congr 1; ring
  have hlog_eq : E ^ (1 - α) * Real.log E = Real.log E / E ^ (α - 1) := by
    rw [← hpow_neg1, Real.rpow_neg hE.le, inv_mul_eq_div]
  have htail_eq : (7 / 8 : ℝ) / E ^ α = (7 / 8 : ℝ) * E ^ (-α) := by
    rw [Real.rpow_neg hE.le, div_eq_mul_inv]
  rw [← htail_eq]
  calc
    (1 / (2 * Real.pi)) * (Real.log E / E ^ (α - 1)) - (C / (2 * Real.pi)) * E ^ (-(α - 1)) +
        (7 / 8 : ℝ) / E ^ α
        = (1 / (2 * Real.pi)) * (E ^ (1 - α) * Real.log E) -
            (C / (2 * Real.pi)) * E ^ (1 - α) + (7 / 8 : ℝ) / E ^ α := by
            rw [hlog_eq, hpow_neg1]
    _ = E ^ (1 - α) * ((Real.log E - C) / (2 * Real.pi)) + (7 / 8 : ℝ) / E ^ α := by ring

/-- No power law `c * E ^ α` (`c > 0`, any `α : ℝ`) matches `riemannVonMangoldtCount`. -/
theorem riemannVonMangoldt_not_tendsto_div_rpow (α : ℝ) {c : ℝ} (hc : 0 < c) :
    ¬ Tendsto (fun E : ℝ => riemannVonMangoldtCount E / E ^ α) atTop (𝓝 c) := by
  intro hlim
  rcases le_or_gt α 1 with hle | hgt
  · exact not_tendsto_nhds_of_tendsto_atTop
      (tendsto_riemannVonMangoldt_div_rpow_atTop_of_le_one hle) c hlim
  · have h0 := tendsto_riemannVonMangoldt_div_rpow_zero_of_one_lt hgt
    have heq : c = 0 := tendsto_nhds_unique hlim h0
    linarith

/--
**Power-Law Weyl Counting No-Go (`o(E^α)` error version):**
Any operator whose spectral staircase satisfies `N(E) / E ^ α → c > 0` CANNOT match
`riemannVonMangoldtCount` up to `o(E ^ α)` error.
-/
theorem powerLaw_weyl_no_go_littleO (N : ℝ → ℝ) {α c : ℝ} (hc : 0 < c)
    (hWeyl : Tendsto (fun E : ℝ => N E / E ^ α) atTop (𝓝 c))
    (hMatch : Tendsto (fun E : ℝ => (N E - riemannVonMangoldtCount E) / E ^ α) atTop (𝓝 0)) :
    False := by
  have hlim : Tendsto (fun E : ℝ => riemannVonMangoldtCount E / E ^ α) atTop (𝓝 c) := by
    have hsub : Tendsto
        (fun E : ℝ => N E / E ^ α - (N E - riemannVonMangoldtCount E) / E ^ α)
        atTop (𝓝 (c - 0)) := hWeyl.sub hMatch
    rw [sub_zero] at hsub
    refine hsub.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with E _hE
    ring
  exact riemannVonMangoldt_not_tendsto_div_rpow α hc hlim

/--
**Power-Law Weyl Counting No-Go (`O(1)` discrepancy version):**
Even assuming only bounded discrepancy `|N(E) - N_R(E)| ≤ B`, NO power-law Weyl operator
`N(E) / E ^ α → c > 0` can match `N_R(E)`.
-/
theorem powerLaw_weyl_no_go_bounded_error (N : ℝ → ℝ) {α c : ℝ} (hc : 0 < c)
    (hWeyl : Tendsto (fun E : ℝ => N E / E ^ α) atTop (𝓝 c))
    (hBound : ∃ B : ℝ, ∀ᶠ E in atTop, |N E - riemannVonMangoldtCount E| ≤ B) :
    False := by
  obtain ⟨B, hB⟩ := hBound
  rcases le_or_gt α 0 with hle0 | hgt0
  · have hrpow_bdd : ∀ᶠ E in (atTop : Filter ℝ), E ^ α ≤ 1 := by
      filter_upwards [eventually_ge_atTop (1 : ℝ)] with E hE1
      exact Real.rpow_le_one_of_one_le_of_nonpos hE1 hle0
    have hN_ub : ∀ᶠ E in (atTop : Filter ℝ), N E ≤ (c + 1) := by
      have hlt := hWeyl.eventually (Iio_mem_nhds (by linarith : c < c + 1))
      filter_upwards [eventually_gt_atTop (0 : ℝ), hrpow_bdd, hlt] with E hE0 hEpow hEratio
      have hpow_pos : 0 < E ^ α := Real.rpow_pos_of_pos hE0 α
      have hN_le : N E ≤ (c + 1) * E ^ α := by
        have := (div_lt_iff₀ hpow_pos).mp hEratio
        linarith
      have hc1 : 0 ≤ c + 1 := by linarith
      exact hN_le.trans (by simpa [mul_one] using mul_le_mul_of_nonneg_left hEpow hc1)
    have hNR_top : Tendsto riemannVonMangoldtCount atTop atTop := by
      have h1 := tendsto_riemannVonMangoldt_div_rpow_atTop_of_le_one (α := 0) (by norm_num)
      simpa [Real.rpow_zero] using h1
    have hNR_gt : ∀ᶠ E in (atTop : Filter ℝ), (c + 1) + B + 1 ≤ riemannVonMangoldtCount E :=
      tendsto_atTop.mp hNR_top ((c + 1) + B + 1)
    obtain ⟨E, hEB, hEN, hENR⟩ := (hB.and (hN_ub.and hNR_gt)).exists
    have hdiff := (abs_le.mp hEB).1
    linarith
  · have hdiv_zero : Tendsto (fun E : ℝ => (N E - riemannVonMangoldtCount E) / E ^ α) atTop (𝓝 0) := by
      have hB_div : Tendsto (fun E : ℝ => B / E ^ α) atTop (𝓝 0) := by
        have h0 : Tendsto (fun E : ℝ => B * E ^ (-α)) atTop (𝓝 (B * 0)) :=
          (tendsto_const_nhds (x := B)).mul (tendsto_rpow_neg_atTop hgt0)
        rw [mul_zero] at h0
        refine h0.congr' ?_
        filter_upwards [eventually_ge_atTop (0 : ℝ)] with E hE
        rw [Real.rpow_neg hE, div_eq_mul_inv]
      have hnegB_div : Tendsto (fun E : ℝ => -B / E ^ α) atTop (𝓝 0) := by
        have h0 : Tendsto (fun E : ℝ => -B * E ^ (-α)) atTop (𝓝 (-B * 0)) :=
          (tendsto_const_nhds (x := -B)).mul (tendsto_rpow_neg_atTop hgt0)
        rw [mul_zero] at h0
        refine h0.congr' ?_
        filter_upwards [eventually_ge_atTop (0 : ℝ)] with E hE
        rw [Real.rpow_neg hE, div_eq_mul_inv]
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le' hnegB_div hB_div ?_ ?_
      · filter_upwards [eventually_gt_atTop (0 : ℝ), hB] with E hE0 hEB
        have hpow_pos : 0 < E ^ α := Real.rpow_pos_of_pos hE0 α
        exact div_le_div_of_nonneg_right (abs_le.mp hEB).1 hpow_pos.le
      · filter_upwards [eventually_gt_atTop (0 : ℝ), hB] with E hE0 hEB
        have hpow_pos : 0 < E ^ α := Real.rpow_pos_of_pos hE0 α
        exact div_le_div_of_nonneg_right (abs_le.mp hEB).2 hpow_pos.le
    exact powerLaw_weyl_no_go_littleO N hc hWeyl hdiv_zero

end PowerLawWeylNoGo

/-! ### Part 2: Bellissard Proper-Isometry, Approximate-Null & Deficiency Obstructions -/

section BellissardObstructions

section HilbertSpaceObstructions

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]

/-- Every operator satisfying `S† ∘L S = 1` preserves Hilbert-space norms (`‖S x‖ = ‖x‖`). -/
theorem norm_eq_of_adjoint_comp_self (S : H →L[ℂ] H) (hIso : S† ∘L S = 1) (x : H) :
    ‖S x‖ = ‖x‖ := by
  rw [ContinuousLinearMap.apply_norm_eq_sqrt_inner_adjoint_left, hIso]
  have h1 : (1 : H →L[ℂ] H) x = x := rfl
  rw [h1, inner_self_eq_norm_sq (𝕜 := ℂ) x, Real.sqrt_sq (norm_nonneg x)]

/--
Any nonzero vector `v ∈ ker(S†)` is orthogonal to the entire range of `S` and hence lies
strictly outside `ran(S)` (`∀ x, S x ≠ v`).
-/
theorem not_in_range_of_ker_adjoint {S : H →L[ℂ] H} {v : H} (hv_ne : v ≠ 0)
    (hv_ker : (S†) v = 0) (x : H) : S x ≠ v := by
  intro hSx
  have h_inner : ⟪v, v⟫_ℂ = 0 := by
    calc
      ⟪v, v⟫_ℂ = ⟪S x, v⟫_ℂ := by rw [hSx]
      _ = ⟪x, (S†) v⟫_ℂ := (S.adjoint_inner_right x v).symm
      _ = 0 := by rw [hv_ker, inner_zero_right]
  exact hv_ne (inner_self_eq_zero.mp h_inner)

/--
**Bellissard Proper-Isometry No-Go (`arXiv:1704.02644`):**
For the unit shift `(S f)(x) = f(x - 1)` on `L²(0, ∞)`, `S† ∘L S = 1` while `1 - S ∘L S† = P`
projects onto `L²(0, 1) ≠ 0` (`P v = v ≠ 0`). Then `v ∈ ker(S†)`, `S` is NOT surjective,
and `S` admits NO bounded right inverse and NO bounded two-sided inverse, blocking
global similarity conjugation `H = S⁻¹ H₀ S`.
-/
theorem proper_isometry_no_bounded_inverse (S P : H →L[ℂ] H) (hIso : S† ∘L S = 1)
    (hProj : 1 - S ∘L S† = P) {v : H} (hv_ne : v ≠ 0) (hv_fix : P v = v) :
    (S†) v = 0 ∧
      ¬ Function.Surjective S ∧
      (¬ ∃ R : H →L[ℂ] H, S ∘L R = 1) ∧
      (¬ ∃ T : H →L[ℂ] H, S ∘L T = 1 ∧ T ∘L S = 1) := by
  have hv_ss : S ((S†) v) = 0 := by
    have hsub : v - S ((S†) v) = v := by
      have happ : (1 - S ∘L S†) v = P v := congrArg (fun op : H →L[ℂ] H => op v) hProj
      rw [hv_fix] at happ
      simpa [sub_apply, ContinuousLinearMap.comp_apply] using happ
    exact sub_eq_self.mp hsub
  have hv_ker : (S†) v = 0 := by
    calc
      (S†) v = (S† ∘L S) ((S†) v) := by rw [hIso]; rfl
      _ = (S†) (S ((S†) v)) := rfl
      _ = (S†) 0 := by rw [hv_ss]
      _ = 0 := map_zero _
  have hnot_surj : ¬ Function.Surjective S := by
    intro hsurj
    obtain ⟨x, hx⟩ := hsurj v
    exact not_in_range_of_ker_adjoint hv_ne hv_ker x hx
  have hno_right : ¬ ∃ R : H →L[ℂ] H, S ∘L R = 1 := by
    rintro ⟨R, hSR⟩
    have hv_eq : S (R v) = v := by
      simpa [ContinuousLinearMap.comp_apply] using
        congrArg (fun op : H →L[ℂ] H => op v) hSR
    exact not_in_range_of_ker_adjoint hv_ne hv_ker (R v) hv_eq
  have hno_two_sided : ¬ ∃ T : H →L[ℂ] H, S ∘L T = 1 ∧ T ∘L S = 1 := by
    rintro ⟨T, hST, _⟩
    exact hno_right ⟨T, hST⟩
  exact ⟨hv_ker, hnot_surj, hno_right, hno_two_sided⟩

end HilbertSpaceObstructions

section UnboundedInverseObstructions

variable {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℂ E]
  [NormedAddCommGroup F] [NormedSpace ℂ F]

/--
**Approximate-Null-Sequence / Unbounded-Inverse Obstruction:**
If `S : E →L[ℂ] F` maps a sequence `ψₙ` bounded away from zero (`‖ψₙ‖ ≥ c > 0`) to
`‖S (ψₙ)‖ → 0`, then `S` cannot satisfy a lower coercivity bound `κ * ‖x‖ ≤ ‖S x‖` (`κ > 0`)
and admits NO bounded left inverse `T : F →L[ℂ] E` (`T ∘L S = 1`) — and hence NO bounded
two-sided inverse.
-/
theorem no_bounded_left_inverse_of_approx_null (S : E →L[ℂ] F) (ψ : ℕ → E) {c : ℝ}
    (hc : 0 < c) (hψ : ∀ n : ℕ, c ≤ ‖ψ n‖)
    (hnull : Tendsto (fun n : ℕ => ‖S (ψ n)‖) atTop (𝓝 0)) :
    (¬ ∃ κ : ℝ, 0 < κ ∧ ∀ x : E, κ * ‖x‖ ≤ ‖S x‖) ∧
      (¬ ∃ T : F →L[ℂ] E, T ∘L S = 1) ∧
      (¬ ∃ T : F →L[ℂ] E, S ∘L T = 1 ∧ T ∘L S = 1) := by
  have hno_coercive : ¬ ∃ κ : ℝ, 0 < κ ∧ ∀ x : E, κ * ‖x‖ ≤ ‖S x‖ := by
    rintro ⟨κ, hκ, hbound⟩
    have hκc : 0 < κ * c := mul_pos hκ hc
    obtain ⟨n, hn⟩ := (hnull.eventually (Iio_mem_nhds hκc)).exists
    have hle : κ * c ≤ ‖S (ψ n)‖ :=
      (mul_le_mul_of_nonneg_left (hψ n) hκ.le).trans (hbound (ψ n))
    linarith
  have hno_left : ¬ ∃ T : F →L[ℂ] E, T ∘L S = 1 := by
    rintro ⟨T, hTS⟩
    have hTnorm : 0 ≤ ‖T‖ := norm_nonneg T
    have hκ : 0 < (1 + ‖T‖)⁻¹ := inv_pos.mpr (by linarith)
    apply hno_coercive
    refine ⟨(1 + ‖T‖)⁻¹, hκ, fun x => ?_⟩
    have hx_eq : T (S x) = x := by
      simpa [ContinuousLinearMap.comp_apply] using
        congrArg (fun op : E →L[ℂ] E => op x) hTS
    have hx_le : ‖x‖ ≤ ‖T‖ * ‖S x‖ := by
      conv_lhs => rw [← hx_eq]
      exact T.le_opNorm (S x)
    have hx_le2 : ‖x‖ ≤ (1 + ‖T‖) * ‖S x‖ := by
      calc
        ‖x‖ ≤ ‖T‖ * ‖S x‖ := hx_le
        _ ≤ (1 + ‖T‖) * ‖S x‖ :=
            mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg (S x))
    calc
      (1 + ‖T‖)⁻¹ * ‖x‖ ≤ (1 + ‖T‖)⁻¹ * ((1 + ‖T‖) * ‖S x‖) :=
        mul_le_mul_of_nonneg_left hx_le2 hκ.le
      _ = ‖S x‖ := by
        have hne : (1 + ‖T‖ : ℝ) ≠ 0 := by linarith
        field_simp [hne]
  have hno_two : ¬ ∃ T : F →L[ℂ] E, S ∘L T = 1 ∧ T ∘L S = 1 := by
    rintro ⟨T, _, hTS⟩
    exact hno_left ⟨T, hTS⟩
  exact ⟨hno_coercive, hno_left, hno_two⟩

/--
Quantitative inverse-amplification blowup: if `‖ψₙ‖ ≥ c > 0` and `‖S(ψₙ)‖ → 0`,
then for every bound `M : ℝ`, there exists `n` with `M * ‖S(ψₙ)‖ < ‖ψₙ‖`.
-/
theorem inverse_ratio_unbounded_of_approx_null (S : E →L[ℂ] F) (ψ : ℕ → E) {c : ℝ}
    (hc : 0 < c) (hψ : ∀ n : ℕ, c ≤ ‖ψ n‖)
    (hnull : Tendsto (fun n : ℕ => ‖S (ψ n)‖) atTop (𝓝 0)) (M : ℝ) :
    ∃ n : ℕ, M * ‖S (ψ n)‖ < ‖ψ n‖ := by
  by_cases hM : M ≤ 0
  · refine ⟨0, ?_⟩
    have hmul : M * ‖S (ψ 0)‖ ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hM (norm_nonneg _)
    linarith [hψ 0]
  · have hMpos : 0 < M := lt_of_not_ge hM
    have hε : 0 < c / M := div_pos hc hMpos
    obtain ⟨n, hn⟩ := (hnull.eventually (Iio_mem_nhds hε)).exists
    refine ⟨n, ?_⟩
    have hlt : M * ‖S (ψ n)‖ < c := (lt_div_iff₀' hMpos).mp hn
    linarith [hψ n]

end UnboundedInverseObstructions

section DeficiencyObstructions

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]

/--
Any symmetric linear operator (`⟪A x, y⟫ = ⟪x, A y⟫` on all `x, y`) admits NO non-real
eigenvalues (`A v = μ • v` with `v ≠ 0` forces `μ.im = 0`).
-/
theorem symmetric_no_nonreal_eigenvalue (A : H →ₗ[ℂ] H)
    (hSymm : ∀ x y : H, ⟪A x, y⟫_ℂ = ⟪x, A y⟫_ℂ)
    {v : H} (hv : v ≠ 0) {μ : ℂ} (hEig : A v = μ • v) :
    μ.im = 0 := by
  have hv_sq_pos : 0 < ‖v‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hv)
  have heq : ⟪A v, v⟫_ℂ = ⟪v, A v⟫_ℂ := hSymm v v
  have hL : ⟪A v, v⟫_ℂ = star μ * ((‖v‖ ^ 2 : ℝ) : ℂ) := by
    rw [hEig, inner_smul_left, inner_self_eq_norm_sq_to_K]
    push_cast; rfl
  have hR : ⟪v, A v⟫_ℂ = μ * ((‖v‖ ^ 2 : ℝ) : ℂ) := by
    rw [hEig, inner_smul_right, inner_self_eq_norm_sq_to_K]
    push_cast; rfl
  rw [hL, hR] at heq
  have him := congrArg Complex.im heq
  simp only [Complex.mul_im, Complex.star_def, Complex.conj_re, Complex.conj_im,
    Complex.ofReal_re, Complex.ofReal_im, mul_zero] at him
  nlinarith

/--
**Deficiency Index `(n_+, n_-) = (1, 0)` Self-Adjoint Extension No-Go:**
If `K₊` contains a nonzero deficiency mode `g ≠ 0` while `K₋` is trivial (`K_minus = ⊥`),
then there exists NO injective (in particular, no isometric or unitary) linear map `U : K₊ →ₗ[ℂ] K₋`.
By von Neumann's extension theorem, `p = -i ∂_x` on `H¹₀(0, ∞)` (with `n_+ = 1, n_- = 0`)
admits NO self-adjoint extension.
-/
theorem deficiency_asymmetry_no_injective_pairing {K_plus K_minus : Submodule ℂ H}
    {g : H} (hg_mem : g ∈ K_plus) (hg_ne : g ≠ 0)
    (hK_minus : K_minus = ⊥) :
    ¬ ∃ U : K_plus →ₗ[ℂ] K_minus, Function.Injective U := by
  rintro ⟨U, hU_inj⟩
  let gSub : K_plus := ⟨g, hg_mem⟩
  have hgSub_ne : gSub ≠ 0 := by
    intro h0
    apply hg_ne
    exact congrArg Subtype.val h0
  have hU_eq : U gSub = 0 := by
    apply Subtype.ext
    have hmem : (U gSub : H) ∈ (⊥ : Submodule ℂ H) := hK_minus ▸ (U gSub).2
    simpa [Submodule.mem_bot] using hmem
  have hg_zero : gSub = 0 := hU_inj (hU_eq.trans (map_zero U).symm)
  exact hgSub_ne hg_zero

end DeficiencyObstructions

end BellissardObstructions

/-! ### Part 3: Adjoint Seesaw & Multi-Channel Gram Positivity -/

section SeesawPositivity

/--
Exact two-mode / multi-channel adjoint seesaw identity (`⟪(Θ† ∘L Θ) x, x⟫_ℂ = ‖Θ x‖ ^ 2`):
bridges `grh-lean`'s `SeesawTheorem` (`⟨Φ_H, Θ ψ_G⟩ = ⟨Θ† Φ_H, ψ_G⟩`) with nonnegativity.
-/
theorem adjoint_seesaw_inner_eq_norm_sq
    {H₁ H₂ : Type*} [NormedAddCommGroup H₁] [InnerProductSpace ℂ H₁] [CompleteSpace H₁]
    [NormedAddCommGroup H₂] [InnerProductSpace ℂ H₂] [CompleteSpace H₂]
    (Θ : H₁ →L[ℂ] H₂) (x : H₁) :
    ⟪(Θ† ∘L Θ) x, x⟫_ℂ = ((‖Θ x‖ ^ 2 : ℝ) : ℂ) := by
  have h1 : ⟪(Θ† ∘L Θ) x, x⟫_ℂ = ⟪Θ x, Θ x⟫_ℂ := by
    simpa [ContinuousLinearMap.comp_apply] using Θ.adjoint_inner_left x (Θ x)
  rw [h1, inner_self_eq_norm_sq_to_K]
  push_cast; rfl

/-- Real part of the seesaw quadratic form `⟪(Θ† ∘L Θ) x, x⟫_ℂ` is `‖Θ x‖ ^ 2 ≥ 0`. -/
theorem adjoint_seesaw_inner_nonneg
    {H₁ H₂ : Type*} [NormedAddCommGroup H₁] [InnerProductSpace ℂ H₁] [CompleteSpace H₁]
    [NormedAddCommGroup H₂] [InnerProductSpace ℂ H₂] [CompleteSpace H₂]
    (Θ : H₁ →L[ℂ] H₂) (x : H₁) :
    0 ≤ (⟪(Θ† ∘L Θ) x, x⟫_ℂ).re := by
  rw [adjoint_seesaw_inner_eq_norm_sq, Complex.ofReal_re]
  exact sq_nonneg _

/--
Multi-channel Gram matrix positive semi-definiteness across any finite channel family
`{v_j}_{j=1}^n` in a complex Hilbert space (`0 ≤ Re ∑_{j,k} c̄_j c_k ⟪v_j, v_k⟫_ℂ`).
-/
theorem multi_channel_gram_nonneg
    {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
    {n : ℕ} (v : Fin n → H) (c : Fin n → ℂ) :
    0 ≤ (∑ j : Fin n, ∑ k : Fin n, star (c j) * c k * ⟪v j, v k⟫_ℂ).re := by
  let ψ : H := ∑ j : Fin n, c j • v j
  have hsum :
      (∑ j : Fin n, ∑ k : Fin n, star (c j) * c k * ⟪v j, v k⟫_ℂ) = ⟪ψ, ψ⟫_ℂ := by
    dsimp [ψ]
    rw [sum_inner]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [inner_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [inner_smul_left, inner_smul_right]
    ring
  rw [hsum]
  have hre : (⟪ψ, ψ⟫_ℂ).re = ‖ψ‖ ^ 2 := by
    simpa using (inner_self_eq_norm_sq (𝕜 := ℂ) ψ)
  rw [hre]
  exact sq_nonneg _

end SeesawPositivity

end HilbertPolya.LocalNoGo
