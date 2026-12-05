# Hilbert–Pólya Lab (`hilbert-polya-lab`)

**Chiral Dirichlet Resolvents, Singular $\omega \to 0^+$ Renormalization, Unconditional Multi-Channel Seesaw Contraction Beyond $a = \sqrt{2}$, Origin Mystery, and Post-GRH Infinite-Horizon Closure**  
*Paired Arbitrary-Precision Spectral / Interval Algorithms (`mpmath`, `mpmath.iv`) and Zero-`sorry` Lean 4 (`v4.35.0`) Formal Verification*

---

## Manuscript & Repository Architecture

This repository is organized directly around the publication manuscript **[`paper/main.pdf`](paper/main.pdf)** ([`paper/main.tex`](paper/main.tex)), cleanly separating our **six novel publishable mathematical-physics contributions** (Main Text Sections II–VII, Figures 1–7, `src/core/`, `lean/`) from **classical calibration benchmarks, AST-audited pedagogical integer demonstrations, and Conrey–Li counterexample checks** (Appendices A–C, Figures S1–S4, `src/supplement/`):

```text
hilbert-polya-lab/
├── paper/                                               # Publication-ready RevTeX 4.2 manuscript
│   ├── main.tex / main.pdf / main.bbl / references.bib
│   └── figures/
│       ├── main/                                        # Main-text novel vector figures (Figs. 1–7)
│       │   ├── fig1_chiral_dirichlet_gue_spectrum.pdf
│       │   ├── fig2_suzuki_canonical_hamiltonian.pdf
│       │   ├── fig3_omega_zero_von_mangoldt_emergence.pdf
│       │   ├── fig4_unconditional_reverse_positivity.pdf
│       │   ├── fig5_local_nogo_and_emergence_triad.pdf
│       │   ├── fig6_route2_multichannel_seesaw.pdf
│       │   └── fig7_post_grh_infinite_horizon.pdf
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
│   │   ├── multichannel_seesaw_reduction.py             # Sec. VI: Route 2 K=3 C^1 Hermite spline CAP (a=1.45 > sqrt(2)) & K_min(a) -> inf
│   │   └── post_grh_infinite_horizon.py                 # Sec. VII: Direction A post-GRH |Theta_w| < 1, tail leakage & streaming out to a=12
│   ├── supplement/                                      # [APPENDIX BENCHMARKS] Classical & AST-audited reproductions
│   │   └── prime_free_emergence.py                      # App. B: AST prime-free S^1 theta ring, Vasyunin gcd NBB & Conrey-Li (2000) check
│   ├── scripts/
│   │   └── make_figures.py                              # Regenerates all 11 PNG+PDF pairs, paper PDFs & results/benchmark_summary.json
│   └── tests/                                           # 36 deterministic zero-warning (-W error) unit tests
│       ├── test_hilbert_polya.py                        # 6 tests: HB positivity, Euler resolvent, phase, trace & Suzuki ODE
│       ├── test_phase2_frontier.py                      # 7 tests: omega->0+ comb, A_inf(x), Cayley O(w^2), parity Schur & chiral GUE
│       ├── test_phase3_uncharted.py                     # 5 tests: Lean/AST firewalls, mpmath.iv CAP (< 1), Cholesky & asymptotic probes
│       ├── test_phase4_origin_and_nogo.py               # 6 tests: LocalNoGo Lean/AST firewalls, Wu-Sprung, BBM/Bellissard, triad & a=1.35 CAP
│       ├── test_phase5_route2_seesaw.py                 # 6 tests: SeesawReduction Lean/AST firewalls, Hermite CAP (a=1.45), staircase & RSS
│       └── test_phase6_post_grh_infinite_horizon.py     # 6 tests: GlobalInfiniteHorizon axioms, streaming Galerkin, tail leakage & a->12 horizon
│
├── lean/                                                # [FORMAL ARTIFACT] Standalone Lean 4 v4.35.0 Proofs (75 decls, 0 sorry)
│   ├── lean-toolchain / lakefile.toml / lake-manifest.json
│   └── HilbertPolya/
│       ├── HermiteBiehlerPositivity.lean                # Thm. II.1: Chiral resolvent rank-1 decomposition, Hermiticity & HB/Cauchy PSD
│       ├── VonMangoldtLimit.lean                        # Thm. III.1: lim_{w->0+} c_w(n)/(2w) = Lambda(n) & composite annihilation
│       ├── ReversePositivity.lean                       # Sec. IV.A (RH-free firewall): 15 reverse contraction/Cayley/HB/NBB theorems
│       ├── LocalNoGo.lean                               # Sec. V (RH-free firewall): 15 Weyl no-go, Bellissard isometry/deficiency & seesaw thms
│       ├── SeesawReduction.lean                         # Sec. VI (RH-free firewall): 14 orthogonal seesaw, K_min(a)->inf & coupled limit thms
│       ├── GlobalInfiniteHorizon.lean                   # Sec. VII (Post-GRH bridge): 14 theorems closing forall w>0, forall a>0, ||H|| < 1
│       ├── Statements.lean                              # Post-GRH contract boundary definitions
│       └── AxiomCheck.lean                              # Kernel #print axioms verification ([propext, Classical.choice, Quot.sound])
│
├── docs/                                                # Detailed Mathematical-Physics Derivation Notes
│   ├── manuscript_notes/
│   │   ├── 01_alpoge_oscillator_and_positivity.md       # Quantum-optical anatomy of grh-lean (Fock, Heisenberg, Rallis seesaw)
│   │   ├── 02_chiral_dirichlet_gue_operator.md          # Chiral Dirichlet L(s,chi) resolvent & rank-1 boundary pollution proof
│   │   ├── 03_omega_zero_prime_comb_limit.md            # Singular omega->0+ limit, closed-form D_0(x) & parity-reflection Schur limit
│   │   ├── 04_reverse_positivity_and_cap_bounds.md      # Zero-RH mpmath.iv CAP contraction bounds, emergence & a->+inf obstructions
│   │   ├── 06_origin_mystery_nogo_and_triad.md          # Phase 4 resolution: Local No-Go, Wu-Sprung, BBM/Bellissard, a=1.35 & Triad
│   │   ├── 07_route2_multichannel_seesaw_and_last_mile.md # Route 2 resolution: a=1.45 > sqrt(2) CAP & K_min(a) -> +inf last-mile limit
│   │   └── 08_post_grh_infinite_horizon_closure.md      # Direction A post-GRH closure: forall w>0, forall a in (0,+inf), ||H|| < 1
│   └── background_notes/
│       └── 05_canonical_hamiltonian_foundations.md      # Baseline symmetric zeta(s) resolvent, Berry-Keating xp & Suzuki foundations
│
├── results/                                             # Quantitative Benchmark Outputs & Full Figure Archive
│   ├── benchmark_summary.json                           # Complete machine-verified numerical metrics across all experiments
│   └── figures/                                         # Complete archive of fig1..fig11 (.png and .pdf)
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
   - Proves formally and numerically that omitting the Hermitian rank-one boundary term $+\frac{B_\chi(0)}{\pi A_\chi(0)}\frac{A_\chi(w_j)\overline{A_\chi(w_k)}}{w_j\bar{w}_k}$ injects spurious spectral-pollution eigenvalues of magnitude $10^{13}\text{–}10^{15}$, whereas including it recovers asymmetric positive/negative critical-line zeros to **$1.43\times 10^{-32}\text{–}7.44\times 10^{-20}$** relative error solely from Euler-product samples at $\mathrm{Re}(s)=1.5>1$, while revealing imaginary Aharonov–Bohm flux peaks and conductor extinction at $\tau = \ln q$.
2. **Pollution-Free 1D Log-Galerkin Discretization & Suzuki's Open $\omega \to 0^+$ Limit (`Sec. III`, `Figs. 2–3`, `VonMangoldtLimit.lean`):**
   - Straightens hyperbolic singularities $xy = n \mapsto s = \ln n$ via an isometric logarithmic graded Legendre–Galerkin projection (maintaining $\|H_{0.35,a}^{(M)}\|_2 = 1 - 7.1\times 10^{-10} < 1$) and $O(1)$ Dirac spinor gauge.
   - Advances Suzuki's (`arXiv:1204.1827`, Sec. 5) open $\omega \to 0^+$ problem: machine-checked proof of $\lim_{\omega\to 0^+}c_\omega(n)/(2\omega) = \Lambda(n)$ with $O(\omega^{\nu(n)-1})$ multi-prime composite annihilation; exact elementary closed-form Archimedean defect $\mathcal{A}_\infty(x)$ canceling the PNT main term $2$; $O(\omega^2)$ Cayley bridge; parity-reflection degeneration $H_{\omega,a} \to R_L + 2\omega K_1$ ($K_{++} < 0, K_{--} > 0$), and pure $\omega=0^+$ parity Schur complement recovery.
3. **Unconditional (Zero-RH) `mpmath.iv` Computer-Assisted Contraction Proofs in $0 < \omega < 1/2$ (`Sec. IV`, `Fig. 4`, `ReversePositivity.lean`):**
   - Certifies $\|H_{\omega,a}\|_{L^2(0,a)} < 1$ inside the critical strip ($\omega \in \{0.35, 0.25\}$) up to $a = 1.25$ via uniform 3-term bounds and breaks through the uniform $\varepsilon^{\omega-2}h^{3/2}$ boundary-layer wall to **$a = 1.35$** via a $2\times 2$ Block-Schur + per-cell row-sum + $C^1$ `(F_alpha, F'_alpha)` + Hankel-replay streaming Rump upgrade under `< 1 GiB` RAM and runtime `mp.zeta`/`mp.zetazero` poisoning, backed by 15 RH-free Lean 4 reverse theorems.
   - Quantifies the analytic mechanisms governing $a \to +\infty$: $\varepsilon^\omega$ triangle-inequality margin collapse, $\varepsilon^{\omega-2}h^{3/2}$ uniform boundary-layer squeeze, $x^{-(\omega+1/2)}$ head-tail cancellation, $\omega^{-1}$ Plancherel blowup of $I_\omega(\infty)/(4\omega^2)$, and two-scale $\Delta H_{\omega;a,a_1}$ cusp activation across $a = \sqrt{n}$.
4. **Origin Mystery, Local No-Go Theorems & Minimal Physical Emergence Triad (`Sec. V`, `Fig. 5`, `LocalNoGo.lean`):**
   - Formalizes 15 zero-`sorry`, RH-free Lean 4 theorems ruling out power-law Weyl counting $N(E)\sim cE^\alpha$ and Bellissard proper-isometry / $(n_+,n_-)=(1,0)$ / approximate-null obstructions while proving multi-channel adjoint Gram positivity $\sum_k \Theta_k^*\Theta_k \geq 0$.
   - Contrasts smooth Abel-inverted Wu–Sprung 1D Schrödinger spectra (zero prime peaks, $\sim 2500\times$ suppressed at $\ln 2$) against $d\approx 1.43\text{–}1.50$ fractal inverse potentials and BBM/Bellissard Laguerre diagnostics ($\kappa(S_N) \to 1.30\times 10^5$, $\int_0^R |\psi_{1/2+i\gamma_1}|^2\,dx \sim R^2$), establishing the Minimal Emergence Triad: `(1) Continuous xp dilation + (2) Discrete Z lattice + (3) Multi-channel positive seesaw`.
5. **Route 2 Multi-Channel Seesaw Deflation Beyond $a = \sqrt{2}$ & Last-Mile Resolution (`Sec. VI`, `Fig. 6` / `fig10`, `SeesawReduction.lean`):**
   - Formalizes 14 zero-`sorry`, RH-free Lean 4 theorems proving the $2\times 2$ orthogonal seesaw block-Schur contraction criterion, the Courant–Fischer fixed-$K$ channel ceiling ($\|Q_K H Q_K\| \geq |\lambda_{K+1}| \implies K_{\min}(a) \to +\infty$), correspondence with `grh-lean`'s `star_inequality` ($r \asymp x^5$), and coupled $(\omega \to 0^+, a \to +\infty)$ survival scaling.
   - Breaks unconditionally past the first prime cusp $a = \sqrt{2}$ to **$a = 1.45$** via $K=3$ $C^1$ cubic Hermite spline seesaw deflation under runtime `mp.zeta`/`mp.zetazero` poisoning ($\|H_{0.35, 1.45}\|_2 \leq 0.99982464$, $\|H_{0.25, 1.45}\|_2 \leq 0.99998508$, peak `VmHWM` `< 280 MiB`).
6. **Direction A Post-GRH Global Infinite-Horizon Closure (`Sec. VII`, `Fig. 7` / `fig11`, `GlobalInfiniteHorizon.lean`):**
   - Bridges `Statements.RiemannZetaZerosOnLine` (provided by `grh-lean`'s `New.zeta_zeros_on_line`) inside an isolated post-GRH module (14 zero-`sorry` theorems, leaving all zero-RH modules untouched) to prove $\zeta(\frac{1}{2}+\omega-iz) \neq 0$ on $\mathrm{Im}\,z \geq 0$, Hadamard–Blaschke innerness $|\Theta_\omega(z)| < 1$, Paley–Wiener non-compact tail leakage, $O(\varepsilon^\omega)$ $L^1$ compactness, and global strict contraction $\|H_{\omega,a}\|_{L^2(0,a)} < 1$ plus invertibility of $I \pm H_{\omega,a}$ for **all** $\omega > 0$ and **all** $a \in (0, +\infty)$.
   - Corroborated via 50-digit `mpmath` critical-strip innerness ($\leq 8.76 \times 10^{-47}$ boundary error), cusp-resolved Pythagorean tail leakage ($\mathcal{E}_{\mathrm{in}}+\mathcal{E}_{\mathrm{tail}} \leq 1$), and OOM-safe segment-streaming Galerkin trajectories out to $a = 12.0$ ($x = 144$, 34 primes, peak `VmHWM = 134.17 MiB`).

---

## Reproducibility Guide

### 1. Python Zero-Warning Verification Suites & Figure Generation
Requires Python $\geq 3.10$ with `numpy`, `scipy`, `mpmath`, and `matplotlib`:

```bash
python -W error src/tests/test_hilbert_polya.py                  # 6 tests (~29s)
python -W error src/tests/test_phase2_frontier.py                # 7 tests (~200s)
python -W error src/tests/test_phase3_uncharted.py               # 5 tests (~210s)
python -W error src/tests/test_phase4_origin_and_nogo.py         # 6 tests (~380s)
python -W error src/tests/test_phase5_route2_seesaw.py           # 6 tests (~225s)
python -W error src/tests/test_phase6_post_grh_infinite_horizon.py  # 6 tests (~29s)

# Regenerate all 11 figures in results/figures/, paper/figures/, and results/benchmark_summary.json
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
taskset -c 0,1 lake build HilbertPolya.GlobalInfiniteHorizon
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
