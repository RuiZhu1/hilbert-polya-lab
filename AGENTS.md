# Hilbert–Pólya Lab Project Guardrails

## 1. Mathematical Integrity & Spectral Honesty
- Never use curve-fitting, regression, or root-finding loops disguised as Hilbert–Pólya operator eigenvalues. Every spectral realization must originate from an explicit self-adjoint operator or canonical differential system derived from prime/Euler-product data.
- Explicitly separate (a) proven mathematical theorems, (b) high-precision `mpmath` numerical checks, and (c) open conjectures (such as the $\omega \to 0^+$ renormalized determinant convergence as $a \to \infty$).
- **Reverse-Direction & Emergence Firewalls (Phase 3+):** Any module claiming to derive zero-free regions *from* operator positivity MUST pass automated import checks proving zero dependency on `RiemannZetaZerosOnLine` / `DirichletLZerosOnLine`; any "prime-free emergence" module MUST pass an AST check confirming zero calls to `zeta`, `hurwitz`, prime sieves, factorization, or Möbius helpers.
- **Novelty & Smooth-Local No-Go Discipline:** Keep original publishable theorems/CAP (`src/core/`, `lean/`, `paper/` main text) strictly separated from classical benchmark reproductions or counterexample checks (`src/supplement/`, `paper/` appendices). Never present smooth single-channel fitted potentials as spontaneous prime emergence; pair every domain-broken or fractal potential (e.g., Wu–Sprung, BBM) with explicit mathematical obstruction diagnostics.

## 2. Numerical Operator Standards
- For unbounded multiplication operators $M_\theta$ on de Branges spaces $\mathcal{B}(E)$, always compress the compact self-adjoint resolvent $R_0 = (M_\theta - z_0)^{-1}$ in high precision (`mpmath`) rather than raw differential matrices, preventing spectral pollution and Cauchy-Gram ill-conditioning.
- When $T$-symmetry is broken ($B(0) \neq 0$), always include the Hermitian rank-1 boundary correction $+\frac{B(0)}{\pi A(0)}\frac{A(w_j)\overline{A(w_k)}}{w_j\bar{w}_k}$ and evaluate eigenvalue errors in full `mpmath` precision (`workdps`) before exporting to `float64`.
- For truncated Hankel operators $H_{\omega,a}$ on $L^2(0,a)$, use the isometric logarithmic-coordinate 1D graded Legendre–Galerkin projection so that operator contractivity $\|H_{\omega,a}^{(M)}\| < 1$ holds algebraically for all $\omega > 0$.
- Always evaluate exponential thresholds near $s \to (\ln n)^+$ in logarithmic coordinates using `-np.expm1(ln_n - s)` (never raw `1 - n/np.exp(s)`) to prevent `float64` underflow of singular $s^{\omega-1}$ peak mass.
- For unconditional (RH-free) finite-$a$ operator norm proofs inside $0 < \omega < 1/2$, use `mpmath.iv` directed-rounding interval arithmetic with cusp-adapted non-uniform Galerkin cells near $s = (\ln n)^+$ (preventing $\varepsilon^{\omega-2}h^{3/2}$ uniform-grid blowup), outward rounding (`math.nextafter`), and explicit analytic tail bounds.

## 3. Formal Verification & Hardware Guardrails (14 GiB RAM)
- Use `/home/marcelo-group/.elan/bin/{lean,lake}` targeting `leanprover/lean4:v4.35.0`.
- Never recompile `sources/grh-lean/grh-compact/src/Lib` locally (risk of OOM on 14 GiB RAM). Inside `lean/`, always run `lake exe cache get` first and build module-by-module sequentially (`lake build HilbertPolya.Statements`, etc., then `lake build`; note Lake 5.0.0 in Lean `v4.35.0` does not support `-j`).
- No `sorry`, `axiom`, or `opaque` bypasses in completed Lean modules; always verify `#print axioms`.

## 4. Repository Layout, Plotting & Workspace Isolation
- Respect the publication layout: `src/{core,supplement,scripts,tests}/`, `docs/{manuscript_notes,background_notes}/`, `paper/`, `results/`, `lean/`, and `sources/` (with `grh-lean` and `riemann-rev` tracked as submodules). Keep `paper/main.tex` free of undefined citations/references.
- Run Python scripts with `/home/marcelo-group/miniconda3/envs/quantumcomputing/bin/python -W error` (all tests in `src/tests/`).
- Use `\leq` and `\geq` (never `\le` or `\ge`) in Matplotlib `mathtext` labels.
- **Strictly Off-Limits:** Never edit `/home/marcelo-group/Desktop/UncertaintyPrincipleofQubits`, `/home/marcelo-group/Desktop/quantum-light-majorization`, or `/home/marcelo-group/Desktop/quantum-light-followups`.
