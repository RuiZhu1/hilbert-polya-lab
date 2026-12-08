# Hilbert–Pólya Lab (`hilbert-polya-lab`)

**Chiral Dirichlet Resolvents, Singular $\omega \to 0^+$ Renormalization, Unconditional Global-Polynomial & Pure In-Kernel Lean 4 `by decide` CAPs Past $p = 11$, 221-Module `grh-lean` Same-Kernel Blueprint, Infinite-Dimensional de Branges Foundations, and Pure $\omega = 0$ Intrinsic Canonical Systems**  
*Paired Arbitrary-Precision Spectral / Interval Algorithms (`mpmath`, `mpmath.iv`) and Zero-`sorry` Lean 4 (`v4.35.0`) Formal Verification (300 Axiom-Checked Declarations across 19 Modules)*

---

## Manuscript & Repository Architecture

This repository is organized directly around the publication manuscript **[`paper/main.pdf`](paper/main.pdf)** ([`paper/main.tex`](paper/main.tex)), cleanly separating our **original publishable mathematical-physics contributions** (Main Text Sections II–VII, Figures 1–10, `src/core/`, `lean/`) from **classical calibration benchmarks, AST-audited pedagogical integer demonstrations, and Conrey–Li counterexample checks** (Appendices A–C, Figures S1–S4, `src/supplement/`):

```text
hilbert-polya-lab/
├── paper/                                               # Publication-ready RevTeX 4.2 manuscript
│   ├── main.tex / main.pdf / main.bbl / references.bib
│   └── figures/
│       ├── main/                                        # Main-text novel vector figures (Figs. 1–10)
│       │   ├── fig1_chiral_dirichlet_gue_spectrum.pdf
│       │   ├── fig2_suzuki_canonical_hamiltonian.pdf
│       │   ├── fig3_omega_zero_von_mangoldt_emergence.pdf
│       │   ├── fig4_suzuki_singular_regimes_and_omega_zero.pdf
│       │   ├── fig5_unconditional_reverse_positivity.pdf
│       │   ├── fig6_multichannel_seesaw_and_barrier.pdf
│       │   ├── fig7_higher_prime_cap_and_in_kernel_decide.pdf
│       │   ├── fig8_local_nogo_and_emergence_triad.pdf
│       │   ├── fig9_conditional_infinite_horizon.pdf
│       │   └── fig10_conditional_asymptotics_and_grh_audit.pdf
│       └── supplement/                                  # Appendix calibration & benchmark figures (Figs. S1–S4)
│           ├── figS1_euler_halfplane_resolvent_spectrum.pdf
│           ├── figS2_debranges_phase_and_berry_keating.pdf
│           ├── figS3_prime_periodic_orbits_trace.pdf
│           └── figS4_prime_free_emergence_and_conrey_li.pdf
│
├── src/                                                 # Python Dual-Engine Computational & CAP Suite
│   ├── core/                                            # [MAIN NOVELTY] Core algorithms, derivations & CAP proofs
│   │   ├── dirichlet_gue_operator.py                    # Sec. II: Chiral L(s,chi) resolvent R_0(chi), B_chi(0) rank-1 theorem & AB trace
│   │   ├── canonical_hamiltonian.py                     # Sec. III.A: 1D log-Legendre-Galerkin projection & O(1) Dirac spinor gauge
│   │   ├── omega_zero_limit.py                          # Sec. III.B: Suzuki omega->0+ open limit, closed-form A_inf(x) & parity Schur
│   │   ├── unconditional_reverse_positivity.py          # Sec. IV.A: Zero-RH mpmath.iv CAP (uniform <=1.25 + Block-Schur a=1.35)
│   │   ├── asymptotic_cancellation_explorer.py          # Sec. IV.B: Plancherel omega->0+ blowup & two-scale Delta H_{omega;a,a_1}
│   │   ├── prime_free_ast_guard.py                      # Shared construction-tight static AST firewall for Sec. V & App. B
│   │   ├── local_origin_and_nogo.py                     # Sec. V: AST-audited Wu-Sprung smooth/fractal, BBM/Bellissard & Minimal Triad
│   │   ├── multichannel_seesaw_reduction.py             # Sec. VI: Route 2 K=3/K=6 Hermite spline Arrow-Schur CAP (a=1.45>sqrt(2), a=1.75>sqrt(3))
│   │   ├── post_grh_infinite_horizon.py                 # Sec. VII: Direction A post-GRH |Theta_w|<1, sum rule B_a'(0)->0 & Sato hyperfunction limit
│   │   ├── prime5_global_poly_cap.py                    # Sec. VIII.A: Zero-RH Global-Poly Cholesky Arrow-Schur CAP past n=4 & p=5 (a=2.02, 2.24)
│   │   ├── unit_boundary_layer.py                       # Sec. VIII.B: Exact a->1+ exponential boundary-layer collapse m_BL(tau)=sqrt(coth(tau/2))
│   │   ├── grh_lean_bridge_audit.py                     # Sec. VIII.C & IX.A: Upstream grh-lean sparse-checkout contract, DirectLink & 11-module firewall auditor
│   │   ├── schatten_konig_determinants.py               # Sec. VIII.D: Schatten-Konig p-determinants & omega->0+ parity-anomaly cancellation
│   │   ├── coupled_double_limit.py                      # Sec. VIII.E: Non-commuting 1/omega Plancherel blowup vs coupled omega(a)=c/(ln a)^alpha
│   │   ├── higher_prime_global_poly_cap.py              # Sec. IV.B: Zero-RH mpmath.iv CAP past p=7 (2.66), n=8,9 (3.02), p=11 (3.33) + p=13 probe
│   │   ├── ieee754_packed_cholesky.c                    # App. D: Self-contained ISO C99 packed binary64 strict-IEEE-754 Stage-2 Cholesky kernel
│   │   ├── in_kernel_cap_exporter.py                    # Sec. IV.C: Pure in-kernel Lean 4 rational/bucketed-int LDL^T witness exporter (14/14 by decide)
│   │   ├── grh_new_blueprint_digest.py                  # Sec. IX.C: 221-module grh-compact New/ acyclic DAG, 3,456 SHA-256 riemann-rev & live audit
│   │   └── intrinsic_omega_zero_system.py               # Sec. IX.E: Pure omega=0 K_{1,a} decomposition, M-preconditioning & Fejer-Weil W_a > 0
│   ├── supplement/                                      # [APPENDIX BENCHMARKS] Classical & AST-audited reproductions
│   │   └── prime_free_emergence.py                      # App. B: AST prime-free S^1 theta ring, Vasyunin gcd NBB & Conrey-Li (2000) check
│   ├── scripts/
│   │   ├── make_figures.py                              # Regenerates all 14 PNG+PDF pairs, paper PDFs & results/benchmark_summary.json
│   │   └── link_upstream_grh_bigmem.sh                  # Sec. IX.A: >=60 GiB RAM-guarded full upstream grh-lean New.Main verification (--dry-run on <=16 GiB)
│   └── tests/                                           # 54 deterministic zero-warning (-W error) unit tests across 9 suites
│       ├── test_hilbert_polya.py                        # 6 tests: HB positivity, Euler resolvent, phase, trace & Suzuki ODE
│       ├── test_phase2_frontier.py                      # 7 tests: omega->0+ comb, A_inf(x), Cayley O(w^2), parity Schur & chiral GUE
│       ├── test_phase3_uncharted.py                     # 5 tests: Lean/AST firewalls, mpmath.iv CAP (< 1), Cholesky & asymptotic probes
│       ├── test_phase4_origin_and_nogo.py               # 6 tests: LocalNoGo Lean/AST firewalls, Wu-Sprung, BBM/Bellissard, triad & a=1.35 CAP
│       ├── test_phase5_route2_seesaw.py                 # 6 tests: SeesawReduction Lean/AST firewalls, Hermite CAP (a=1.45), staircase & RSS
│       ├── test_phase6_post_grh_infinite_horizon.py     # 6 tests: GlobalInfiniteHorizon axioms, streaming Galerkin, tail leakage & a->12 horizon
│       ├── test_phase7_prime3_comb_and_hyperfunction.py # 6 tests: Prime-3 K=6 CAP (a=1.75), ParityCombExpansion O(w^2), sum rule & Sato limit
│       ├── test_phase8_five_frontiers_closure.py        # 5 tests: Phase 8 closure across Problems 1-5 (prime5 CAP, BL, GRHBridge, Konig, DoubleLimit)
│       └── test_phase9_six_problems_complete.py         # 7 tests: Phase 9 closure across Frontiers 1-6 + full 19-module / 300-check AxiomCheck audit
│
├── lean/                                                # [FORMAL ARTIFACT] Standalone Lean 4 v4.35.0 Proofs (300 checks, 19 modules, 0 sorry)
│   ├── lean-toolchain / lakefile.toml / lake-manifest.json
│   └── HilbertPolya/
│       ├── HermiteBiehlerPositivity.lean                # Thm. II.1: Chiral resolvent rank-1 decomposition, Hermiticity & HB/Cauchy PSD
│       ├── VonMangoldtLimit.lean                        # Thm. III.1: lim_{w->0+} c_w(n)/(2w) = Lambda(n) & composite annihilation
│       ├── ReversePositivity.lean                       # Sec. IV.A (RH-free firewall): 15 reverse contraction/Cayley/HB/NBB theorems
│       ├── LocalNoGo.lean                               # Sec. V (RH-free firewall): 15 Weyl no-go, Bellissard isometry/deficiency & seesaw thms
│       ├── SeesawReduction.lean                         # Sec. VI (RH-free firewall): 18 orthogonal & Arrow-Schur seesaw, K_min(a)->inf thms
│       ├── ParityCombExpansion.lean                     # Sec. III.B (RH-free firewall): 14 fixed-a parity comb (SOT/H^1 quad-form + Calkin op-norm obstruction) thms
│       ├── GlobalInfiniteHorizon.lean                   # Sec. VII (Post-GRH bridge): 14 theorems closing forall w>0, forall a>0, ||H|| < 1
│       ├── PostGRHSumRuleAndHyperfunction.lean          # Sec. VII (Post-GRH bridge): 10 sum-rule B_a'(0)->0 & w->0+ Sato hyperfunction thms
│       ├── Prime5GlobalPolySeesaw.lean                  # Sec. VIII.A (RH-free firewall): 13 Gram-transfer & sub-ULP Cholesky Arrow-Schur thms
│       ├── UnitBoundaryLayer.lean                       # Sec. VIII.B (RH-free firewall): 14 a->1+ boundary-layer m_BL(tau)=sqrt(coth(tau/2)) thms
│       ├── GRHLeanBridge.lean                           # Sec. VIII.C (Post-GRH bridge): 16 upstream grh-lean & Mathlib RiemannHypothesis thms
│       ├── SchattenKonigDeterminant.lean                # Sec. VIII.D (RH-free firewall): 22 Schatten-Konig & w->0+ parity-anomaly cancellation checks
│       ├── CoupledDoubleLimitClosure.lean               # Sec. VIII.E (Post-GRH bridge): 20 Plancherel blowup & coupled w(a)->0+ closure thms
│       ├── UpstreamDirectLink.lean                      # Sec. IX.A (Post-GRH live mount): 11 rfl equalities & all 5 Main.lean signatures directly from Statements
│       ├── InKernelIntervalCAP.lean                     # Sec. IX.B (RH-free firewall): 48 checks — RatInterval, a=1.05 base horizon, and 14/14 by decide CAPs
│       ├── AlpogeEndgameBlueprint.lean                  # Sec. IX.C (RH-free firewall): 13 Arakelov covolume star_inequality & Landau endgame spine theorems
│       ├── DeBrangesCanonicalFoundation.lean            # Sec. IX.D (RH-free firewall): 23 infinite-dim Krein-de Branges ODE & ell^p Fredholm det theorems
│       ├── IntrinsicOmegaZeroSystem.lean                # Sec. IX.E (RH-free firewall): 17 pure omega=0 comb, Archimedean precond & Fejer-Weil theorems
│       ├── Statements.lean                              # Post-GRH contract boundary definitions
│       └── AxiomCheck.lean                              # Kernel #print axioms verification (300 decls across 19 modules: [propext, Classical.choice, Quot.sound])
│
├── docs/                                                # Detailed Mathematical-Physics Derivation Notes
│   ├── manuscript_notes/
│   │   ├── 01_alpoge_oscillator_and_positivity.md       # Quantum-optical anatomy of grh-lean (Fock, Heisenberg, Rallis seesaw)
│   │   ├── 02_chiral_dirichlet_gue_operator.md          # Chiral Dirichlet L(s,chi) resolvent & rank-1 boundary pollution proof
│   │   ├── 03_omega_zero_prime_comb_limit.md            # Singular omega->0+ limit, closed-form D_0(x) & parity-reflection Schur limit
│   │   ├── 04_reverse_positivity_and_cap_bounds.md      # Zero-RH mpmath.iv CAP contraction bounds, emergence & a->+inf obstructions
│   │   ├── 06_origin_mystery_nogo_and_triad.md          # Phase 4 resolution: Local No-Go, Wu-Sprung, BBM/Bellissard, a=1.35 & Triad
│   │   ├── 07_route2_multichannel_seesaw_and_last_mile.md # Route 2 resolution: a=1.45 > sqrt(2) CAP & K_min(a) -> +inf last-mile limit
│   │   ├── 08_post_grh_infinite_horizon_closure.md      # Direction A post-GRH closure: forall w>0, forall a in (0,+inf), ||H|| < 1
│   │   ├── 09_prime3_cap_comb_expansion_and_hyperfunction_closure.md # Phase 7: K=6 a=1.75 CAP, ParityComb O(w^2), sum rule & Sato limit
│   │   ├── 10_five_open_frontiers_closure.md            # Phase 8: Problems 1-5 closures (Prime-5 CAP, BL, GRHBridge, Konig, DoubleLimit)
│   │   └── 11_six_problems_complete_resolution.md       # Phase 9: Frontiers 1-6 complete closure (In-kernel CAP, p=11, 221-mod DAG, Krein-dB, omega=0)
│   └── background_notes/
│       └── 05_canonical_hamiltonian_foundations.md      # Baseline symmetric zeta(s) resolvent, Berry-Keating xp & Suzuki foundations
│
├── results/                                             # Quantitative Benchmark Outputs & Full Figure Archive
│   ├── benchmark_summary.json                           # Complete machine-verified numerical metrics across all experiments
│   ├── f1_upstream_grh_full_replay.json                 # Full 794-module grh-lean + 19-module HilbertPolya replay (41.48 GiB peak RAM)
│   ├── phase7_k6_cap_certificate.json                   # Certified Zero-RH K=6 CAP bounds at a = 1.75 > sqrt(3) (w = 0.35, 0.25)
│   ├── phase8_prime5_cap_certificate.json               # Certified Zero-RH Global-Poly CAPs at a = 2.02 > 2 & a = 2.24 > sqrt(5) (485.4 MiB)
│   ├── phase9_higher_prime_cap_certificate.json         # Certified Zero-RH pure-binary64 CAPs p=7..11 (a=2.66, 3.02, 3.33, <=828.7 MiB) + p=13 probe
│   ├── grh_new_blueprint_audit.json                     # Complete 221-module grh-compact New/ DAG, 3,456 SHA-256s & live Edition 40 audit
│   └── figures/                                         # Complete archive of fig1..fig14 (.png and .pdf)
│
├── sources/                                             # Primary Literature & Upstream Submodule Pointers
│   ├── SOURCES_MANIFEST.md
│   ├── remark.{pdf,txt}                                 # L. Alpoge announcement note (2026-11-20)
│   ├── suzuki_1204.1827.{pdf,txt}                       # M. Suzuki, arXiv:1204.1827v2 (2012)
│   ├── grh-lean/                                        # Submodule: lsernau/grh-lean @ 72fead1
│   └── riemann-rev/                                     # Submodule: nasqret/riemann-rev @ 9b3e7d1
└── AGENTS.md                                            # Mathematical integrity, interval rigor & 14 GiB workstation guardrails
```

---

## Core Publishable Contributions (Main Text Summary)

1. **Chiral Dirichlet GUE Resolvents & Rank-One Boundary Pollution Theorem (`Sec. II`, `Fig. 1`, `HermiteBiehlerPositivity.lean`):**
   - Constructs root-number-rotated de Branges spaces $\mathcal{B}(E_\chi)$ for time-reversal-breaking complex primitive characters ($\chi_5 \bmod 5$ odd, $\chi_7 \bmod 7$ even) where $B_\chi(0) \neq 0$.
   - Proves formally and numerically that omitting the Hermitian rank-one boundary term $+\frac{B_\chi(0)}{\pi A_\chi(0)}\frac{A_\chi(w_j)\overline{A_\chi(w_k)}}{w_j\bar{w}_k}$ injects spurious generalized resolvent eigenvalues $|\lambda_{\max}(\mathcal{G}^{-1}\mathcal{R}^{\mathrm{base}})| \sim 10^{13}\text{–}10^{15}$, whereas including it recovers asymmetric positive/negative critical-line zeros to **$1.43\times 10^{-32}\text{–}7.44\times 10^{-20}$** relative error from Euler-product samples at $\mathrm{Re}(s)=1.5>1$ together with the scalar boundary ratio $B_\chi(0)/A_\chi(0)$ at $s=1/2$, while revealing imaginary Aharonov–Bohm flux peaks and conductor extinction at $\tau = \ln q$.
2. **Pollution-Free 1D Log-Galerkin Discretization, Suzuki's $\omega \to 0^+$ Limit, Boundary Layers & Pure $\omega = 0$ Reconstruction (`Sec. III`, `Figs. 2–4, 7d`, `VonMangoldtLimit.lean`, `ParityCombExpansion.lean`, `UnitBoundaryLayer.lean`, `SchattenKonigDeterminant.lean`, `DeBrangesCanonicalFoundation.lean`, `IntrinsicOmegaZeroSystem.lean`):**
   - Straightens hyperbolic singularities $xy = n \mapsto s = \ln n$ via an isometric logarithmic graded Legendre–Galerkin projection (maintaining $\|H_{0.35,a}^{(M)}\|_2 = 1 - 7.3\times 10^{-10} < 1$) and $O(1)$ Dirac spinor gauge.
   - Resolves Suzuki's (`arXiv:1204.1827`, Sec. 5) open $\omega \to 0^+$ limit: machine-checked proof of $\lim_{\omega\to 0^+}c_\omega(n)/(2\omega) = \Lambda(n)$ with $O(\omega^{\nu(n)-1})$ multi-prime composite annihilation; elementary closed-form Archimedean defect $\mathcal{A}_\infty(x)$ canceling the PNT main term $2$; $O(\omega^2)$ Cayley bridge; parity-reflection degeneration $H_{\omega,a} \to R_L + 2\omega K_1$ ($K_{++} < 0, K_{--} > 0$, empirical slope $1.9659$ at $a=1.75$); exact $a\to 1^+$ boundary-layer master law $m_{\mathrm{BL}}(\tau)=\sqrt{\coth(\tau/2)}$ down to $\ln L = -200$ ($1.21\times 10^{-5}$ rel err, $O(\omega^2)$ slope $\geq 1.827$); Schatten–König $s_j \asymp j^{-\omega}$ scaling and parity-anomaly cancellation (`22` checks); infinite-dimensional Krein–de Branges ODE / $\ell^p$ Fredholm foundations (`23` checks); and strictly $\omega$-free (`Part A`, AST + runtime-`zeta` clean) Archimedean-preconditioned reconstruction with 80-digit `mpmath` Fejér–Weil positivity $W_a > 0$ on $a \in [1.2, 10.0]$ (`17` checks).
3. **Unified Unconditional (Zero-RH) `mpmath.iv` Contraction Proofs, Lean 4 `by decide` TCB & Multiplicity Ceiling (`Sec. IV`, `Figs. 5–7`, `ReversePositivity.lean`, `SeesawReduction.lean`, `Prime5GlobalPolySeesaw.lean`, `InKernelIntervalCAP.lean`):**
   - Certifies $\|H_{\omega,a}\|_{L^2(0,a)} < 1$ inside $0 < \omega < 1/2$ ($\omega \in \{0.35, 0.25\}$) under runtime `mp.zeta`/`mp.zetazero` poisoning: uniform 3-term bounds up to $a=1.25$, $2\times 2$ Block-Schur to $a=1.35$, $K=3$ cubic Hermite spline deflation past $\sqrt{2}$ ($a=1.45$, margins $+1.754\times 10^{-4}$ / $+1.492\times 10^{-5}$), $K=6$ Arrow–Schur past $\sqrt{3}$ ($a=1.75$, $+5.994\times 10^{-9}$ / $+1.162\times 10^{-9}$), sub-binary64 global-polynomial Cholesky CAPs past $n=4$ ($a=2.02$) and $p=5$ ($a=2.24$, down to $+1.430\times 10^{-18}$), and adaptive multi-precision + open-source C99 packed-`binary64` Stage-2 bounds past $p=7$ ($2.66$), $n=8,9$ ($3.02$), and $p=11$ ($3.33$, margins down to **$+7.792\times 10^{-50}$**, **`max_vmhwm_mib = 828.68 < 850 MiB`**, plus $p=13$ probe $1-|A_{00}|=3.434\times 10^{-60}$).
   - Separates the end-to-end analytic-to-norm kernel proof at $a=1.05$ from the 14 higher-prime integer-scaled $LDL^\top$ Arrow–Schur certificates ($a \in [1.45, 3.33]$) verified inside Lean 4's trusted kernel via `by decide` (`0` `maxRecDepth`, `0` `native_decide`; `3.56 GiB` RSS), while explicitly keeping continuous singular quadrature inside the Python `mpmath.iv` TCB.
   - Proves the Courant–Fischer fixed-$K$ channel ceiling ($\|Q_K H Q_K\| \geq |\lambda_{K+1}| \implies K_{\min}(a) \to +\infty$, analogous to `grh-lean`'s $r \asymp x^5$ rank growth) and quantifies the $a\to +\infty$ cancellation obstructions ($\varepsilon^\omega$, $\varepsilon^{\omega-2}h^{3/2}$, $x^{-(\omega+1/2)}$, $\omega^{-1}$ Plancherel blowup).
4. **Local Physical No-Go Theorems & Structural Emergence Criterion (`Sec. V`, `Fig. 8`, `LocalNoGo.lean`):**
   - Formalizes 15 zero-`sorry`, RH-free Lean 4 theorems ruling out power-law Weyl counting $N(E)\sim cE^\alpha$ and Bellissard proper-isometry / $(n_+,n_-)=(1,0)$ / approximate-null obstructions while proving multi-channel adjoint Gram positivity $\sum_k \Theta_k^*\Theta_k \geq 0$.
   - Contrasts smooth Abel-inverted Wu–Sprung 1D Schrödinger spectra (zero prime peaks, $\sim 2500\times$ suppressed at $\ln 2$) against $d\approx 1.43\text{–}1.50$ fractal inverse potentials and BBM/Bellissard Laguerre diagnostics ($\kappa(S_N) \to 1.30\times 10^5$, $\int_0^R |\psi_{1/2+i\gamma_1}|^2\,dx \sim R^2$), synthesizing the structural emergence criterion across all five architectures: `(1) Continuous xp dilation + (2) Discrete Z lattice + (3) Multi-channel positive seesaw`.
5. **Conditional Global Infinite-Horizon Closure, Coupled Double Limits & Upstream `grh-lean` Bridge (`Sec. VI`, `Figs. 9–10`, `GlobalInfiniteHorizon.lean`, `PostGRHSumRuleAndHyperfunction.lean`, `CoupledDoubleLimitClosure.lean`, `GRHLeanBridge.lean`, `UpstreamDirectLink.lean`, `AlpogeEndgameBlueprint.lean`):**
   - Bridges `Statements.RiemannZetaZerosOnLine` inside isolated conditional modules (`14 + 10 + 20 = 44` zero-`sorry` theorems, leaving all 11 Zero-RH firewall modules untouched) to prove $|\Theta_\omega(z)| < 1$, Paley–Wiener tail leakage, global strict contraction $\|H_{\omega,a}\|_{L^2(0,a)} < 1$ for **all** $\omega > 0$ and **all** $a \in (0, +\infty)$, global sum-rule closure $\lim_{a\to+\infty} B_a'(0) = 0$ (ODE error $\leq 9.01\times 10^{-5}$), $\omega \to 0^+$ Sato hyperfunction convergence of $(A_{\mathrm{norm}}, m_\omega^2 B_{\mathrm{norm}})$, and coupled $\omega(a) = c(\ln a)^{-\alpha}$ closure on off-axis Sato strips ($\max$ err $\to 0.3278$ at $a=24$) and sum rules ($\to 2.03\times 10^{-6}$) contrasted against uncoupled $1/\omega$ Plancherel blowup (slope $-0.986$).
   - Proves bidirectional equivalence with Mathlib `RiemannHypothesis` (`GRHLeanBridge.lean`, `16` theorems), verifies all `221` checked-out `New/` + Root modules of `grh-compact` (`794` total, DAG depth `30`, `2,622` decls, `0` bypasses, `3,456/3,456` `riemann-rev` SHA-256 parity; live Edition `40`, human refereeing pending) alongside `AlpogeEndgameBlueprint.lean` (`13` checks), mounts `Statements.lean` read-only via `UpstreamDirectLink.lean` (`11` theorems, `4/4` `rfl`, `5/5` `Main.lean` signatures), and archives the completed 794-module (`9,841`-job) + 19-module (`297`-check snapshot; `300` current checks) full cross-package replay (`results/f1_upstream_grh_full_replay.json`, `41.48 GiB` peak RAM on `50.99 GiB` AMD EPYC 7B12, discharging `full_riemannHypothesis_from_upstream` and `full_hilbert_polya_suite_from_upstream` under `[propext, Classical.choice, Quot.sound]`).

---

## Reproducibility Guide

### 1. Python Zero-Warning Verification Suites & Figure Generation
Requires Python $\geq 3.10$ with `numpy`, `scipy`, `mpmath`, and `matplotlib`:

```bash
python -W error src/tests/test_hilbert_polya.py                  # 6 tests (~29s)
python -W error src/tests/test_phase2_frontier.py                # 7 tests (~200s)
python -W error src/tests/test_phase3_uncharted.py               # 5 tests (~210s)
python -W error src/tests/test_phase4_origin_and_nogo.py         # 6 tests (~380s)
python -W error src/tests/test_phase5_route2_seesaw.py           # 6 tests (~221s)
python -W error src/tests/test_phase6_post_grh_infinite_horizon.py  # 6 tests (~27s)
python -W error src/tests/test_phase7_prime3_comb_and_hyperfunction.py  # 6 tests (~509s)
PYTHONPATH=src/core python -W error -m unittest src/tests/test_phase8_five_frontiers_closure.py -v  # 5 tests (~86s)
python -W error -m pytest -v src/tests/test_phase9_six_problems_complete.py  # 7 tests (Frontiers 1-6)

# Regenerate all 14 figures in results/figures/, paper/figures/, and results/benchmark_summary.json
python -W error src/scripts/make_figures.py
```

### 2. Lean 4 (`v4.35.0`) Formal Verification (Memory-Safe Sequential Mode)
Inside `lean/` (`leanprover/lean4:v4.35.0`; fetch precompiled Mathlib cache first and build sequentially on $\le 16\text{ GiB}$ workstations):

```bash
cd lean
lake exe cache get
taskset -c 0,1 lake build HilbertPolya.Statements
taskset -c 0,1 lake build HilbertPolya.VonMangoldtLimit
taskset -c 0,1 lake build HilbertPolya.HermiteBiehlerPositivity
taskset -c 0,1 lake build HilbertPolya.ReversePositivity
taskset -c 0,1 lake build HilbertPolya.LocalNoGo
taskset -c 0,1 lake build HilbertPolya.SeesawReduction
taskset -c 0,1 lake build HilbertPolya.ParityCombExpansion
taskset -c 0,1 lake build HilbertPolya.GlobalInfiniteHorizon
taskset -c 0,1 lake build HilbertPolya.PostGRHSumRuleAndHyperfunction
taskset -c 0,1 lake build HilbertPolya.Prime5GlobalPolySeesaw
taskset -c 0,1 lake build HilbertPolya.UnitBoundaryLayer
taskset -c 0,1 lake build HilbertPolya.GRHLeanBridge
taskset -c 0,1 lake build HilbertPolya.SchattenKonigDeterminant
taskset -c 0,1 lake build HilbertPolya.CoupledDoubleLimitClosure
taskset -c 0,1 lake build HilbertPolya.UpstreamDirectLink
taskset -c 0,1 lake build HilbertPolya.InKernelIntervalCAP
taskset -c 0,1 lake build HilbertPolya.AlpogeEndgameBlueprint
taskset -c 0,1 lake build HilbertPolya.DeBrangesCanonicalFoundation
taskset -c 0,1 lake build HilbertPolya.IntrinsicOmegaZeroSystem
taskset -c 0,1 lake build HilbertPolya.AxiomCheck
taskset -c 0,1 lake env lean HilbertPolya/AxiomCheck.lean
```

### 3. Manuscript Compilation (`paper/main.pdf`)

```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
