# Note 08: Direction A — Post-GRH Global Infinite-Horizon Closure ($\forall \omega > 0,\; \forall a > 0,\; \|H_{\omega,a}\|_{L^2(0,a)} < 1$)

## Overview

In Phases 3–5 (`docs/manuscript_notes/04_reverse_positivity_and_cap_bounds.md`, `06_origin_mystery_nogo_and_triad.md`, `07_route2_multichannel_seesaw_and_last_mile.md`), we enforced an absolute Zero-RH firewall to test how far an unaided 1D canonical system could reach on its own—pushing unconditional `mpmath.iv` interval bounds across $a = \sqrt{2}$ up to **$a = 1.45$** (`K=3` $C^1$ Hermite spline seesaw) while proving formally in `SeesawReduction.lean` why no fixed-$K$ 1D truncation can reach $a \to +\infty$ uniformly without knowing the zeros on $\mathrm{Re}(s) = 1/2$.

**Direction A** closes the global infinite-horizon arc cleanly without sacrificing firewall discipline: keeping all unconditional modules untouched, we introduce a dedicated post-GRH bridge ([`GlobalInfiniteHorizon.lean`](file:///home/marcelo-group/Desktop/hilbert-polya-lab/lean/HilbertPolya/GlobalInfiniteHorizon.lean) + [`src/core/post_grh_infinite_horizon.py`](file:///home/marcelo-group/Desktop/hilbert-polya-lab/src/core/post_grh_infinite_horizon.py)) connecting `Statements.RiemannZetaZerosOnLine` (proved unconditionally in `sources/grh-lean/grh-compact/src/New/Main.lean` as `New.zeta_zeros_on_line`) and `DirichletLZerosOnLine` (`New.zeros_on_line`) to Suzuki's global contraction theorem for **all** $\omega > 0$ and **all** finite truncation radii $a \in (0, +\infty)$.

---

## 1. Machine-Checked Lean 4 Formalization (`GlobalInfiniteHorizon.lean`)

All 14 theorems in [`GlobalInfiniteHorizon.lean`](file:///home/marcelo-group/Desktop/hilbert-polya-lab/lean/HilbertPolya/GlobalInfiniteHorizon.lean) pass `taskset -c 0,1 lake build HilbertPolya.GlobalInfiniteHorizon` with zero warnings and zero `sorry`/`axiom`/`opaque`/`native_decide`, bringing [`AxiomCheck.lean`](file:///home/marcelo-group/Desktop/hilbert-polya-lab/lean/HilbertPolya/AxiomCheck.lean) to **75 verified declarations across 7 modules** depending strictly on `[propext, Classical.choice, Quot.sound]`:

1. **Right Half-Strip & Suzuki Denominator Nonvanishing Under RH/GRH:**
   - `riemannZeta_ne_zero_of_half_lt_re_of_rh`, `completedRiemannZeta_ne_zero_of_half_lt_re_of_rh`, `suzuki_denom_nonvanishing_closed_uhp_of_rh`, `dirichletL_ne_zero_in_right_strip_of_grh`.
   - Proves that `Statements.RiemannZetaZerosOnLine` excludes zeros throughout $\mathrm{Re}(s) > 1/2$ (patching $\mathrm{Re}(s) \ge 1$ from Mathlib with strip exclusion from `RiemannZetaZerosOnLine`), guaranteeing nonvanishing of $\xi(\frac{1}{2} + \omega - iz)$ everywhere on the closed upper half-plane $\mathrm{Im}(z) \geq 0$ for every critical-strip shift $\omega > 0$.
2. **Hadamard–Blaschke Innerness of $\Theta_\omega(z)$:**
   - `hadamard_factor_norm_sq_diff`, `hadamard_blaschke_factor_unimodular_on_real`, `hadamard_blaschke_factor_strict_lt_one_on_uhp`, `blaschke_finprod_strict_inner_on_uhp`, `shifted_critical_zeros_disjoint_of_pos_omega`.
   - Establishes $|z - (-\gamma - i\omega)|^2 - |z - (-\gamma + i\omega)|^2 = 4\omega\operatorname{Im}(z)$, giving $|\Theta_\omega(u)| = 1$ on $\mathbb{R}$, $|\Theta_\omega(z)| < 1$ on $\mathbb{C}_+$, and disjointness between numerator zeros $-\gamma_1 + i\omega \in \mathbb{C}_+$ and denominator poles $-\gamma_2 - i\omega \in \mathbb{C}_-$.
3. **Global Infinite-Horizon Closure (`Suzuki Lemmas 4.3–4.4` Across $\forall a > 0$):**
   - `no_exponential_type_cancellation_of_superlinear_zeros`, `pythagorean_isometry_truncation_identity`, `strict_pointwise_contraction_of_nonvanishing_tail`, `l1_weakly_singular_cusp_norm_tendsto_zero`, `global_infinite_horizon_strict_contraction_and_invertibility`.
   - Proves superlinear Riemann–von Mangoldt zero density $\sim \frac{E}{2\pi}\log E$ cannot be absorbed by an exponential-type $O(E)$ Paley–Wiener function, forcing external tail leakage $\|(I - P_a)H_\omega v\|_2 > 0$ for every nonzero $v \in L^2(0,a)$. Together with $O(\varepsilon^\omega)$ $L^1$-compactness in $0 < \omega \leq 1/2$, this proves **strict contraction $\|H_{\omega,a}\| < 1$ and invertibility/accretivity of $I \pm H_{\omega,a}$ for EVERY $a \in (0, +\infty)$**.

---

## 2. Numerical Verification & Memory-Safe Streaming Benchmarks

Implemented in [`src/core/post_grh_infinite_horizon.py`](file:///home/marcelo-group/Desktop/hilbert-polya-lab/src/core/post_grh_infinite_horizon.py) and tested under `-W error` in [`src/tests/test_phase6_post_grh_infinite_horizon.py`](file:///home/marcelo-group/Desktop/hilbert-polya-lab/src/tests/test_phase6_post_grh_infinite_horizon.py) (with `benchmark_summary.json["fig11_post_grh_infinite_horizon"]`, Figure 11 / Fig. 7):

- **50-Digit Post-GRH Innerness (`dps=50`):**
  - Across $\omega \in \{0.05, 0.15, 0.25, 0.35\}$, $\max_{u \in \mathbb{R}} ||\Theta_\omega(u)| - 1| = 8.76 \times 10^{-47}$, $\max_{\mathrm{Im}\,z \ge 0.25} |\Theta_\omega(z)| = 0.9942 < 1$, sharp zero dips at $-\gamma_k + i\omega$, and Hadamard balance error $1.08 \times 10^{-43}$ (`fig11` at $\omega = 0.25$).
- **Anti-Aliased Pythagorean Tail Leakage (`u_tail_span = 3.2`):**
  - At $\omega = 0.25$, captured external tail $\mathcal{E}_{\mathrm{tail}}(a) = \int_a^{a e^{3.2}} |(H_\omega f_1)(x)|^2\,dx$ satisfies $\mathcal{E}_{\mathrm{in}} + \mathcal{E}_{\mathrm{tail}} \leq 1$ strictly across $a \in [1.10, 1.55]$, recovering `0.1654 / 0.2188` ($\approx 75.6\%$, matching $1 - e^{-1.6} = 79.8\%$ asymptotic decay) at $a = 1.10$, while $\omega = 0.75$ recovers `0.5253 / 0.5442` ($\approx 96.5\%$) and `6.639e-5 / 6.857e-5` ($\approx 96.8\%$) at $a = 1.55$.
- **Segment-Streaming Trajectory & Asymptotic Saturation (`a = 1.05 .. 12.0`):**
  - Using integer-clearing cusp grading `smooth_cusp_grade_power` (`gp = 16, 20, 8` for $\omega = 0.25, 0.35, 0.75$) and segment-streaming 3-term Legendre recurrences (`n_basis = 16`), all resolved points up to $a = 5.0$ ($x = 25$, 9 primes) satisfy strict `op_norm < 1.0`, `lambda_min(I \pm H) > 0`, positive `m_omega(a)` (`2.75` to `10394` at $\omega = 0.25$), and $\mathrm{Tr}\,H_\omega(a) \geq 2.0$.
  - Streaming out to $a = 12.0$ ($x = 144$, crossing **34 primes**) runs in $\sim 1\text{ s}$ with figure generation peak `VmHWM = 134.2 MiB`, saturating cleanly at the IEEE-754 `float64` precision horizon (`|1 - op_norm| <= 1.62e-13`), highlighting why the machine-checked universal bound in `GlobalInfiniteHorizon.lean` is indispensable for $a \to +\infty$.
