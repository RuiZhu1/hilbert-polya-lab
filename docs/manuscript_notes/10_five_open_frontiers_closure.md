# Note 10: Complete Closure of the Five Open Spectral, Asymptotic, and Formal Frontiers

> **Epistemic Hygiene Notice:** Every statement below explicitly separates **(A) Proven Lean 4 theorems** (`lean/HilbertPolya/*.lean`, zero `sorry`, verified against `[propext, Classical.choice, Quot.sound]`), **(B) Directed-rounding `mpmath.iv` Computer-Assisted Proofs (CAPs)** executed under AST and runtime `mp.zeta` / `mp.zetazero` firewalls, **(C) arbitrary-precision `mpmath` numerical diagnostics**, and **(D) rigorous non-claims / boundary obstructions** (no unconditional global proof of RH/GRH is claimed from finite-$a$ Zero-RH CAPs, and post-GRH canonical theorems explicitly hypothesize `Statements.RiemannZetaZerosOnLine` or upstream `grh-lean` contracts).

---

## Overview & Unified Architecture (`Fig. 13` / Main `Fig. 9`)

| Frontier Problem | Core Core Module | Formal Lean 4 Module (Decls) | Firewall Regime | Headline Verified Closure |
| :--- | :--- | :--- | :--- | :--- |
| **1. Zero-RH Global-Poly CAP past $n=4, p=5$** | `src/core/prime5_global_poly_cap.py` | `Prime5GlobalPolySeesaw.lean` (13) | **Strict Zero-RH** (AST + runtime `zeta` poisoned) | Certified $\|H_{\omega,a}\|_{L^2(0,a)} < 1$ across $a \in \{2.02, 2.24\}$, $\omega \in \{0.35, 0.25\}$ (smallest margin $+1.43\times 10^{-18}$, $d_{\mathrm{compl}} \leq 0.8938$, `peak_vmhwm_mib = 485.43 < 512 MiB`) |
| **2. Exact $a \to 1^+$ Boundary Layer** | `src/core/unit_boundary_layer.py` | `UnitBoundaryLayer.lean` (14) | **Strict Zero-RH** (AST + runtime `zeta` poisoned) | Matched asymptotic master law $m_{\mathrm{BL}}(\tau)=\sqrt{\coth(\tau/2)}$ with $\tau = \omega\ln(c_{\mathrm{BL}}/L)$, $c_{\mathrm{BL}} = e^{-\gamma_{\mathrm{EM}}}/(4\pi)$, $O(\omega^2)$ slope $\geq 1.83$, underflow-free down to $\ln L = -200$ ($1.21\times 10^{-5}$ err) |
| **3. Upstream `grh-lean` & Mathlib Bridge** | `src/core/grh_lean_bridge_audit.py` | `GRHLeanBridge.lean` (16) | Bridge (isolated from 7 Zero-RH modules) | Static + formal contract welding across `grh-compact` (794 tree modules, 221 checked out, 34,977 lines, 0 bypasses), `4/4` shared `Prop`s, bidirectional Mathlib `RiemannHypothesis`, and 185 `AxiomCheck` declarations across 14 modules |
| **4. Schatten–König Determinants & Anomaly** | `src/core/schatten_konig_determinants.py` | `SchattenKonigDeterminant.lean` (22) | **Strict Zero-RH** | Exact critical threshold $p_{\mathrm{crit}} = 1/\omega$ ($s_j \asymp j^{-\omega}$), trace-free König scale $m_\omega^{(p)}(a) = 1/\tilde{A}_a(0)$ ($\le 3.86\times 10^{-3}$ rel err), even circulant singularity $\det C_{2r}=0$ vs $\det C_{2r+1}=2$, and balanced $\omega\to 0^+$ Weierstrass anomaly cancellation (`+47.46` / `-47.45` branch divergence vs `0.991` paired spread) |
| **5. Non-Commuting vs. Coupled Double Limit** | `src/core/coupled_double_limit.py` | `CoupledDoubleLimitClosure.lean` (20) | Post-GRH canonical bridge | Uncoupled $1/\omega$ Plancherel blowup (slope $-0.9862$) vs. coupled $\omega(a)=c(\ln a)^{-\alpha}$ closure on Sato strips ($\max$ err $\to 0.3278$ at $a=24$) and sum rule $\to B_{\mathrm{Lag}}'(0)/A_{\mathrm{Lag}}(0) = \xi''(1/2)/\xi(1/2) \approx 0.046210$ (err $2.03\times 10^{-6}$) |

---

## Problem 1: Zero-RH Global-Polynomial Cholesky Arrow–Schur CAP Past $n=4$ ($a > 2$) and $p=5$ ($a > \sqrt{5}$)

### Analytic & Algorithmic Formulation
At $a = 2.02 > \sqrt{4} = 2$ ($n = 2^2$) and $a = 2.24 > \sqrt{5}$, the critical-strip Hankel operator $H_{\omega,a}$ activates both the composite prime-power cusp at $s = \ln 4$ (Suzuki cusp weight $4^\omega(1 - 2^{-2\omega}) > 0$) and the fifth integer cusp $p = 5$ at $s = \ln 5$. Moreover, as $a$ crosses $2$, $1 - \|H_{\omega,a}\|_{L^2(0,a)}$ shrinks below the binary64 ULP ($2^{-53} \approx 1.11\times 10^{-16}$), rendering double-precision eigenvalue comparisons meaningless.

To certify strict contraction without invoking RH or evaluating $\zeta$:
1. **Orthonormal Global Polynomial Trial Subspace ($K \in [24, 32]$, $M_W \in [84, 112]$):** Using $95\text{–}100$ decimal digits in `mpmath.iv` with piecewise $\sigma = s - \ln n$ degree-31 Taylor jets (`Jet31`) paired with Gauss–Legendre interval quadrature and analytic head tails ($\delta_0 = 10^{-108}$), the trial frame $U$ is orthonormalized via `mp.iv` modified Gram–Schmidt (`||G_U - I||_F <= 2.16e-94`).
2. **Exact Arithmetic Basis-Change Transfer & Sub-ULP Cholesky Arrow–Schur Certificate:** Instead of eigendecomposing float64 matrices, we project onto the Arrow–Schur comparison matrices $S_\pm(\mu)$ at arbitrary-precision rational targets $\mu = 1 - \Delta$ using exact Cholesky factorization $L L^\top \leq S_\pm(\mu)$ (`arrow_schur_cholesky_certificate_valid` and `sub_machine_eps_contraction_and_invertibility` in `Prime5GlobalPolySeesaw.lean`).
3. **Memory-Lean Cusp-Clustered Complementary Bound (`VmHWM < 512 MiB`):** The orthogonal complement $(1-P)H_{\omega,a}(1-P)$ splits across an inner cusp-clustered `2 x 2` Schur region ($\varepsilon_d \in [3.5\times 10^{-4}, 1.2\times 10^{-3}]$) plus a graded cubic Galerkin mesh ($N_{\mathrm{cells}} \in [200, 660]$, matrix dimension $4 N_{\mathrm{cells}} \leq 2640$). Symmetric residual bounds $B_{\mathrm{mat}}, D_{\mathrm{mat}}$ are enclosed via Cholesky-certified symmetric spectral norms (`Higham2002`) rather than coarse last-row sums (-37% to -40% tighter), while deflated `JOBZ=N` QR projections keep `peak_vmhwm_mib = 485.43 MiB < 512 MiB`.

### Certified Results (`results/phase8_prime5_cap_certificate.json`, AST + runtime `mp.zeta`/`mp.zetazero` poisoned)
| Case | $(M_W, K, N_{\mathrm{cells}}, \varepsilon_d, \mathrm{dps})$ | Certified $\|H_{\omega,a}\|_{\mathrm{iv}}$ Upper Bound | Certified Margin $1 - \mathrm{UB}_{\mathrm{iv}}$ | $d_{\mathrm{compl}}$ ($<1$) | Gram $\eta_U$ | `VmHWM` (MiB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `(2.02, 0.35)` | `(84, 24, 200, 1.2e-3, 95)` | `0.999999999999870667560474022076532281` | `1.29332439525977923467719e-13` | `0.761248` | `1.82e-94` | `200.6` |
| `(2.02, 0.25)` | `(88, 32, 360, 6.0e-4, 95)` | `0.99999999999991956929042666433009754` | `8.04307095733356699024602e-14` | `0.849174` | `2.07e-94` | `245.3` |
| `(2.24, 0.35)` | `(96, 28, 500, 6.5e-4, 95)` | `0.999999999999999997134227782238051158` | `2.86577221776194884171574e-18` | `0.799176` | `2.16e-94` | `319.4` |
| `(2.24, 0.25)` | `(112, 32, 660, 3.5e-4, 100)` | `0.999999999999999998570478411016463747` | `1.42952158898353625254197e-18` | `0.893833` | `2.08e-99` | `485.4` |

**Lean 4 Formal Verification (`Prime5GlobalPolySeesaw.lean`, 13 theorems, zero RH imports):** Proves frame energy stability (`gram_perturbation_frame_energy_bound`), Frobenius Gram transfer (`basis_change_matrix_quad_transfer`, `basis_change_channel_residual_transfer`), Cholesky arrow-Schur contraction (`arrow_schur_cholesky_certificate_valid`), sub-machine-epsilon invertibility (`sub_machine_eps_contraction_and_invertibility`), nested complement transfer (`coarse_deflated_complement_schur_transfer`), and positive Suzuki prime-power cusp activation at $n=4$ (`suzuki_prime_power_cusp_weight_pos`).

---

## Problem 2: Exact $a \to 1^+$ Exponential Boundary-Layer Matched Asymptotics

In the singular corner $L = \ln a \to 0^+$ ($a \to 1^+$) and $\omega \to 0^+$:
1. **Stieltjes Eigenvalue Concentration:** The rank-one Archimedean defect kernel acts with effective weight $\tau = \omega \ln(c_{\mathrm{BL}}/L)$, where
   $$c_{\mathrm{BL}} = \frac{e^{-\gamma_{\mathrm{EM}}}}{4\pi} \approx 0.04467952607774628,$$
   and `c_BL` matches $2 + \gamma_{\mathrm{EM}} - \ln(4\pi)$ (Vasyunin / Báez-Duarte gap) via $c_\omega(1) - \frac{1}{2} = \omega\ln(1/c_{\mathrm{BL}}) + O(\omega^2)$.
2. **Closed-Form Boundary-Layer Master Law:** Solving the reduced hyperbolic Dirac boundary-layer system yields the universal scaling function (`boundary_layer_scale_closed_form` in `UnitBoundaryLayer.lean`):
   $$m_{\mathrm{BL}}(\tau) = \sqrt{\coth\!\left(\frac{\tau}{2}\right)} = \sqrt{\frac{1 + e^{-\tau}}{1 - e^{-\tau}}}, \qquad \lim_{\tau\to+\infty} m_{\mathrm{BL}}(\tau) = 1, \quad m_{\mathrm{BL}}(\tau) \sim \sqrt{\frac{2}{\tau}} \; (\tau\to 0^+).$$
3. **Underflow-Free Log-Coordinate Continuation (`ln L = -200` and beyond):** Parameterizing purely by $\ln L = \ln\ln a$ avoids catastrophic `a - 1` underflow (`a - 1 ~ 1.38e-87` at $\ln L = -200$), yielding `O(omega^2)` empirical collapse slope $\geq 1.8273$, final collapse relative error $3.987\times 10^{-4}$, `ln L = -200` relative error $1.210\times 10^{-5}$, and Dirac mass $\operatorname{csch}$ integral identity error $1.998\times 10^{-15}$.

**Lean 4 Formal Verification (`UnitBoundaryLayer.lean`, 14 theorems + 2 lemmas, zero RH imports):** Formalizes $c_{\mathrm{BL}} > 0$, `boundary_layer_scale_closed_form`, `dirac_boundary_mass_integral_identity`, exponential Stieltjes bridge transfer (`exponential_stieltjes_transition_rate`), and the composite multiplicative approximation.

---

## Problem 3: Upstream `grh-lean` Contract Welding & Mathlib `RiemannHypothesis` Bridge

To eliminate any semantic gap between our local `Statements.lean` and Alpöge's upstream `sources/grh-lean/grh-compact`:
1. **Static Parity & Sparse-Checkout Audit (`grh_lean_bridge_audit.py`):** Verifies matching Lean toolchain (`leanprover/lean4:v4.35.0`), Mathlib git revision (`56a00585`), all 9/9 lakefile package requirements, token-for-token equality of all `4/4` shared `Prop` definitions and `5/5` comparator theorems across `Statements.lean` and `grh-compact/New/Comparator.lean`, and scans all `221` checked-out modules (`34,977` lines out of `794` git-tree `.lean` modules) with **0** bypasses (`passed = True`), without ever recompiling `grh-compact/src/Lib` (obeying the 14 GiB RAM guardrail).
2. **Formal Bidirectional Mathlib Bridge (`GRHLeanBridge.lean`, 16 theorems):** Constructs an explicit term-level equivalence between Mathlib's canonical `RiemannHypothesis` predicate on `riemannZeta` (and trivial-zero / analytic-extension exclusion via `CompletedZetaVanishingParity`) and `HilbertPolya.Statements.RiemannZetaZerosOnLine`, discharging `alpoge_grh_master_implies_hilbert_polya_suite` (packing Suzuki infinite-horizon strict contraction, canonical ODE sum-rule closure, and Sato hyperfunction convergence into a single corollary).
3. **AxiomCheck Hygiene Across 14 Modules:** `AxiomCheck.lean` certifies **185** declarations across **14** modules relying exclusively on `[propext, Classical.choice, Quot.sound]` (`0` `sorry`/`axiom`/`opaque`/`native_decide`), with strict import isolation verified across all **7 Zero-RH firewall modules** (`ReversePositivity`, `LocalNoGo`, `SeesawReduction`, `ParityCombExpansion`, `Prime5GlobalPolySeesaw`, `UnitBoundaryLayer`, `SchattenKonigDeterminant`).

---

## Problem 4: Higher-Order Schatten–König Regularized Determinants & $\omega \to 0^+$ Anomaly Cancellation

Inside the critical strip $0 < \omega < 1/2$, $H_{\omega,a}$ is NOT trace-class ($p_{\mathrm{crit}} = 1/\omega > 2$, empirical singular values decay as $s_j \asymp j^{-\alpha}$ with $\alpha \in \{0.609, 0.406, 0.284, 0.223\}$ for $\omega \in \{0.60, 0.40, 0.28, 0.22\}$). Using Carleman / Gohberg–Krein regularized determinants $\det_p(I \pm H_{\omega,a})$ ($p > 1/\omega$):
1. **Parity-Selection & Counterterm Cancellation:** In the Weierstrass quotient $\det_p(I + H_{\omega,a}) / \det_p(I - H_{\omega,a})$, all even-order trace counterterms $\operatorname{Tr}(H_{\omega,a}^{2m})$ cancel identically ($\text{diff} \leq 5.33\times 10^{-15}$), while odd powers match the exact trace-free canonical scale $1/\tilde{A}_a(0)$ via König $p$-regularized scale factors $m_\omega^{(p)}(a)$ ($\text{rel err} \leq 3.86\times 10^{-3}$, step invariance across $p\mapsto p+1$ $\leq 7.15\times 10^{-4}$).
2. **Exact Odd vs. Even Circulant Jacobian Dichotomy (`odd_circulant_shift_invertible`, `even_circulant_shift_singular`):** On discrete finite-mode truncations, $C_{2r+1} = I + S_{2r+1}$ has $\det C_{2r+1} = 2$ (invertible), whereas $C_{2r}$ has $(-1)$ eigenvector and $\det C_{2r} = 0$.
3. **$\omega \to 0^+$ Anomaly Cancellation:** As $\omega \to 0^+$, $H_{\omega,a} \to R_L + 2\omega K_1 + O(\omega^2)$ drives the positive-branch log-determinant to $+\infty$ (`+47.46`) and negative-branch to $-\infty$ (`-47.45`), while the balanced Weierstrass $p=6$ pairing cancels $\operatorname{Tr}(R_L^{2k+1}) = 0$ identically (`max_rl_odd_trace = 0`, paired spread `0.9911`, $>45\times$ branch suppression).

**Lean 4 Formal Verification (`SchattenKonigDeterminant.lean`, 22 `#print axioms` declarations + 12 supporting lemmas, zero RH imports).**

---

## Problem 5: Non-Commuting Double Limit ($\omega \to 0^+, a \to +\infty$) & Coupled Scaling Closure

The naive double limit does **not** commute:
1. **Uncoupled Plancherel Blowup ($a = +\infty$ first, then $\omega \to 0^+$):** Along the full half-line $(1, \infty)$, Parseval/Plancherel scaling gives $I_\omega(\infty)/(4\omega^2) \sim \xi''(1/2)/(2\omega\,\xi(1/2))$ (empirical log-log slope $-0.9862 \approx -1$) together with a uniform $\arctan$ spike lower bound (`plancherel_unbounded_blowup_as_omega_zero` in `CoupledDoubleLimitClosure.lean`), blocking uncoupled commutation.
2. **Coupled Double-Limit Closure ($\omega(a) = c\,(\ln a)^{-\alpha}$ with $0 < \alpha \leq 1$):** Coupling the regularizer slowly to the horizon logarithm ($c = 0.30$ on off-axis Sato strips $\mathbb{R} \pm i y_0$ for $y_0 \in \{0.25, 0.50\}$, and $c = 0.08$ in the trace-free sum rule) keeps both cusp defects and $\omega(a)$ under simultaneous control: off-axis strip errors decrease monotonically (`0.3278` at $a = 24$, $\omega = 0.0944$, resolving $\gamma_1 \approx 14.13$), while the normalized sum rule converges monotonically to $B_{\mathrm{Lag}}'(0)/A_{\mathrm{Lag}}(0) = \xi''(1/2)/\xi(1/2) \approx 0.046209986$ with final error $2.03\times 10^{-6}$ (Christoffel–Darboux ODE balance error $\leq 1.52\times 10^{-5}$).

**Lean 4 Formal Verification (`CoupledDoubleLimitClosure.lean`, 20 theorems + 1 lemma).**

---

## Strict Non-Claims & Remaining Open Boundaries
1. No finite-$a$ Zero-RH CAP (`Prime5GlobalPolySeesaw.lean` / `phase8_prime5_cap_certificate.json`, verified up to $a = 2.24 > \sqrt{5}$) proves RH globally: `SeesawReduction.fixed_rank_deflation_obstruction` proves that any fixed channel rank $K$ eventually hits an eigenvalue-accumulation ceiling as $a \to +\infty$.
2. All global $a \in (0, \infty)$ contractions, sum-rule limits, and Sato double-limit closures (`GlobalInfiniteHorizon`, `PostGRHSumRuleAndHyperfunction`, `CoupledDoubleLimitClosure`) explicitly take `Statements.RiemannZetaZerosOnLine` / upstream `grh-lean` contracts as hypotheses, preserving epistemic transparency.
