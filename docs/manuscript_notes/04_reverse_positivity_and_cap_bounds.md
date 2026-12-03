# Step 5: Logic Reversed, Prime-Free Emergence, and the $a \to +\infty$ Open Frontier

> **Core Scientific Separation**: Phases 1–2 established the *inverse-scattering* half (assuming/encoding zeta zeros or primes to reconstruct canonical Dirac–Hankel systems and the $\omega \to 0^+$ von Mangoldt prime comb). Phase 3 directly attacks the **unsolved reverse & emergence half**:
> 1. **Battle 1 (Logic Reversed — Zero RH Assumptions)**: Unconditional Lean 4 operator-to-zero-exclusion proofs + `mpmath.iv` interval-certified strict contractions $\|H_{\omega,a}\|_{L^2(0,a)} < 1$ inside $0 < \omega < 1/2$ (supported isometrically on $L^2(1/a, a)$ since $H_{\omega,a} = 0$ on $(0, 1/a)$), together with the honest identification of the $a \geq 1.35$ triangle-inequality / HS-tail obstruction frontier.
> 2. **Battle 2 (Prime-Free Spontaneous Emergence vs. Inverse Scattering)**: Strictly AST-audited prime-free integer quantum/combinatorial systems ($S^1$ free ring modes $E_n = \pi n^2$ and Vasyunin $\gcd$-cotangent NBB projection) contrasted with Conrey–Li's `arXiv:math/9812166` rank-1 single-cavity breakdown and Alpöge's multi-channel theta-lift seesaw (`grh-compact` Edition 34).
> 3. **Battle 3 ($a \to +\infty$ Open Frontier)**: Quantitative exploration of Suzuki Theorem A.1(2) $L^2(1, A)$ defect energy convergence vs. Plancherel, $\omega \to 0^+$ renormalized $L^2$ blowup ($I_\omega / (4\omega^2)$), and two-scale rescaled difference operators $\Delta H_{\omega; a, a_1}$ across new integer cusp thresholds $a = \sqrt{n}$.

---

## 1. Battle 1: Unconditional Reverse Positivity (Zero RH Assumptions)

### 1.1 Lean 4 Formalization with Strict Import Firewall

* **Module**: [ReversePositivity.lean](file:///home/marcelo-group/Desktop/hilbert-polya-lab/lean/HilbertPolya/ReversePositivity.lean) (437 lines, `set_option autoImplicit false`, zero `sorry`, `axiom`, `opaque`, `native_decide`, `admit`)
* **Axiom Audit**: [AxiomCheck.lean](file:///home/marcelo-group/Desktop/hilbert-polya-lab/lean/HilbertPolya/AxiomCheck.lean)
* **Strict Firewall**: Imports *only* `Mathlib.Analysis.InnerProductSpace.Basic`, `Mathlib.Analysis.Complex.Norm`, and `Mathlib.Topology.Algebra.Order.Field`. It **never imports `HilbertPolya.Statements`** and never references `RiemannZetaZerosOnLine`, `DirichletLZerosOnLine`, or `PrimitiveDirichletLZerosOnLine`. Every proved theorem depends solely on `[propext, Classical.choice, Quot.sound]`.

Fifteen unconditional theorems formalize the forward Hilbert–Pólya implication (`Operator Positivity / Contraction / Approximation ==> Zero-Free Half-Plane`):

| Family | Key Theorems in `HilbertPolya.ReversePositivity` | Mathematical Statement (Zero RH Inputs) |
| :--- | :--- | :--- |
| **NBB Reverse Core** | `nbb_approx_lower_bound`, `nbb_zeta_zero_lower_bound`, `zero_free_right_of_half_of_dense_approx`, `critical_line_zeros_of_dense_approx_and_symm` | Off-line zero `Z s_0 = 0` (`Re(s_0) > 1/2`) enforces `(2*Re(s_0)-1)/||s_0||^2 <= ||u_0 - sum c_k v_k||^2`; hence $L^2$-density excludes `Re(s) > 1/2` zeros and (with `s <-> 1 - s`) forces critical-strip zeros onto `Re(s) = 1/2`. |
| **Hermite–Biehler & Cayley** | `upper_half_zero_free_of_strict_hermiteBiehler`, `real_part_zeros_only_of_strict_hermiteBiehler`, `critical_line_zeros_of_strict_hermiteBiehler`, `cayley_re_pos_iff_norm_lt_one` | Strict inequality `||E^#(z)|| < ||E(z)||` on `Im(z) > 0` excludes upper-half-plane zeros of `E`, forces zeros of `A` (`E = A - iB`, `A^#=A, B^#=B`) onto `Im(z) = 0`, and equates `||w|| < 1` with `w != -1` and `Re((1-w)/(1+w)) > 0`. |
| **Suzuki Innerness** | `suzuki_inner_zero_free_right`, `suzuki_inner_family_critical_line` | Single-`omega_0` ratio `||xi(s - omega_0)|| < ||xi(s + omega_0)||` (`Re(s) > 1/2`) excludes zeros on `Re(s) > 1/2 + omega_0`; family `forall omega > 0` + `xi(1-s) = xi(s)` implies RH. |
| **Hilbert Contraction** | `norm_le_of_tendsto_truncation`, `strict_contraction_of_three_term_split`, `one_sub_and_one_add_accretive_of_strict_contraction`, `one_sub_and_one_add_injective_of_strict_contraction`, `cayley_operator_accretive_of_strict_contraction` | Strong truncation bounds (`||P_n T x|| <= C||x||`) pass to `||T x|| <= C||x||` (`Suzuki Thm 2.2`); 3-term split `c_1 + c_2 + c_3 < 1` implies strict contraction `r < 1`, yielding `(1 - r)||x||^2 <= Re<<x +/- T x, x>>`, trivial `ker(I +/- T)`, and operator Cayley accretivity `(1 - r^2)||y||^2 <= Re<<(I - T)y, (I + T)y>>`. |

### 1.2 Rigorous `mpmath.iv` Critical-Strip Contraction Certificates (`0 < omega < 1/2`)

* **Implementation**: [unconditional_reverse_positivity.py](file:///home/marcelo-group/Desktop/hilbert-polya-lab/src/core/unconditional_reverse_positivity.py)
* **Figure**: [fig7_unconditional_reverse_positivity.png](file:///home/marcelo-group/Desktop/hilbert-polya-lab/results/figures/fig7_unconditional_reverse_positivity.png) Panel `(a)`

To certify $\|H_{\omega,a}\|_{L^2(0,a)} < 1$ (equivalently on its active support $L^2(1/a, a)$, since $h_\omega(xy) = 0$ whenever $xy < 1$) inside the critical strip ($0 < \omega < 1/2$) without *any* zeta evaluation or uncertified quadrature rounding, we split the log-coordinate kernel $\kappa(s) = e^{s/2} h_\omega(e^s)$ ($s \in (0, 2\ln a)$) across a continuous concave quadratic ramp at $\varepsilon > 0$ into $H_{\omega,a} = H_{\mathrm{cusp}}^{(\varepsilon)} + Q_M H_{\mathrm{smooth}}^{(\varepsilon)} Q_M + (H_{\mathrm{smooth}}^{(\varepsilon)} - Q_M H_{\mathrm{smooth}}^{(\varepsilon)} Q_M)$:

$$\|H_{\omega,a}\|_{L^2} \leq \|H_{\mathrm{cusp}}^{(\varepsilon)}\|_{\mathrm{Schur}} + \|Q_M H_{\mathrm{smooth}}^{(\varepsilon)} Q_M\|_2 + \sqrt{\|H_{\mathrm{smooth}}^{(\varepsilon)}\|_{\mathrm{HS}}^2 - \|Q_M H_{\mathrm{smooth}}^{(\varepsilon)} Q_M\|_F^2}.$$

Every building block uses directed-rounding `mpmath.iv` (`dps = 35`) and 2nd-order interval Taylor arithmetic (`Jet2`), with exact `mp.mpf` breakpoint partitioning (`_partition_breakpoints_iv`, isolating non-$C^2$ corners into conservative interval hulls and preventing `(A + B) - A` wrapping):
1. Analytic cusp head bound on $(0, 10^{-18})$ plus geometric `Jet2` midpoint-remainder panels on $[10^{-18}, \varepsilon]$ (cross-checked directly against adaptive `mp.quad` in `test_phase3_uncharted.py`).
2. Breakpoint-partitioned (`ln n`, `ln n + eps`, `s_mid`) piecewise-quadratic ($p=2$) shifted-Legendre Galerkin projection $Q_M$ using exact `Fraction` bivariate convolution polynomials and 4-point Gauss–Legendre integration + `Jet2` remainder, certified by Rump–Higham's IEEE-754 floating-point theorem in `mp.iv` (`_verify_symm_op_norm_rump_iv`, explicitly accounting for all $O(M\cdot 2^{-53})$ BLAS GEMM and vector-sum rounding factors, and cross-checked directly by pure-`mp.iv` Cholesky `verify_symm_op_norm_cholesky_iv` on both a `36x36` matrix and the actual `M=144` Suzuki Galerkin matrix at `(0.35, 1.05)`).
3. Rigorous enclosure of $\|H_{\mathrm{smooth}}^{(\varepsilon)}\|_{\mathrm{HS}}^2 = \int_0^{2\ln a} (2\ln a - s)\,\kappa_{\mathrm{smooth}}(s)^2\,ds$ via cubic-graded subpanels strictly between kernel breakpoints.

From [benchmark_summary.json](file:///home/marcelo-group/Desktop/hilbert-polya-lab/results/benchmark_summary.json) (`fig7_unconditional_reverse_positivity`):

| Regime | $\omega$ | $a$ | $M$ | $\varepsilon$ | Schur Cusp $\leq$ | $\\|H_M\\|_2 \leq$ | HS Tail $\leq$ | Certified `UB_iv` | Margin $1 - \mathrm{UB}_{iv}$ | Empirical $\\|H\\|_2$ | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Certified | 0.35 | 1.05 | 144 | 0.005 | 0.25625 | 0.46635 | 0.00791 | **0.730509** | **+0.269491** | 0.701095 | `< 1` Certified |
| Certified | 0.35 | 1.15 | 288 | 0.010 | 0.32644 | 0.60583 | 0.00811 | **0.940381** | **+0.059619** | 0.912849 | `< 1` Certified |
| Certified | 0.35 | 1.25 | 690 | 0.012 | 0.34781 | 0.64353 | 0.00574 | **0.997082** | **+0.002918** | 0.978207 | `< 1` Certified |
| Certified | 0.25 | 1.05 | 144 | 0.005 | 0.38696 | 0.41205 | 0.00795 | **0.806966** | **+0.193034** | 0.777044 | `< 1` Certified |
| Certified | 0.25 | 1.15 | 330 | 0.010 | 0.45981 | 0.49557 | 0.00631 | **0.961681** | **+0.038319** | 0.937590 | `< 1` Certified |
| Certified | 0.25 | 1.25 | 960 | 0.010 | 0.45981 | 0.53562 | 0.00434 | **0.999769** | **+0.000231** | 0.984654 | `< 1` Certified |
| Frontier | 0.35 | 1.35 | 360 | 0.010 | — | — | — | 1.034702 | $-0.034702$ | 0.997178 | 3-Term Gap $>1$ |
| Frontier | 0.35 | 1.45 | 360 | 0.010 | — | — | — | 1.172401 | $-0.172401$ | 0.999788 | 3-Term Gap $>1$ |
| Frontier | 0.35 | 1.55 | 360 | 0.010 | — | — | — | 1.212021 | $-0.212021$ | 0.999988 | 3-Term Gap $>1$ |
| Frontier | 0.25 | 1.35 | 360 | 0.010 | — | — | — | 1.032175 | $-0.032175$ | 0.998048 | 3-Term Gap $>1$ |
| Frontier | 0.25 | 1.45 | 360 | 0.010 | — | — | — | 1.170113 | $-0.170113$ | 0.999854 | 3-Term Gap $>1$ |
| Frontier | 0.25 | 1.55 | 360 | 0.010 | — | — | — | 1.204682 | $-0.204682$ | 0.999992 | 3-Term Gap $>1$ |

**Why does the 3-term split hit a computational/analytic wall at $a \geq 1.35$ even though $\|H_{\omega,a}\|_2 < 1$?**
1. The true spectral gap $1 - \|H_{\omega,a}\|_2$ shrinks rapidly with $a$ (`n_panels=32`: $2.822 \times 10^{-3}$ at $a=1.35, \omega=0.35$; $2.117 \times 10^{-4}$ at $a=1.45, \omega=0.35$; down to **$7.992 \times 10^{-6}$** at $a=1.55, \omega=0.25$, or $7.971 \times 10^{-6}$ at `n_panels=64`).
2. Two distinct obstructions conspire against the 3-term split here:
   * **Triangle-inequality margin collapse ($\varepsilon^\omega$ scaling)**: By the triangle inequality, $\|H_{\mathrm{cusp}}^{(\varepsilon)}\|_{\mathrm{Schur}} + \|H_{\mathrm{smooth}}^{(\varepsilon)}\|_2 \geq \|H_{\mathrm{cusp}}^{(\varepsilon)}\|_2 + \|H_{\mathrm{smooth}}^{(\varepsilon)}\|_2 \geq \|H_{\omega,a}\|_2$ strictly. Using high-resolution cusp-graded quadrature (`n_basis = 48`–`160`, `grade_power = 8` on $(\ln n, \ln n + \varepsilon)$ plus dyadic multi-scale panels across $\ln n + 2^k\varepsilon$) resolving the $\varepsilon^{\omega - 1}$ boundary spike, the exact continuum 2-term sum under our concave quadratic ramp split stays close to or above $1$: for $(\omega=0.35, a=1.35)$ it is `0.99920` at $\varepsilon = 5 \times 10^{-4}$ (`0.99826` at $\varepsilon = 10^{-4}$; `0.99928` / `0.99831` using the `_enclose_cusp_schur_iv.b` interval Schur upper bound), and for $(\omega=0.25, a=1.35)$ it still *exceeds* `1` at $\varepsilon = 5 \times 10^{-4}$ (`1.00030`, dropping only to `0.99942` at $\varepsilon = 10^{-4}$; `1.00040` / `0.99948` with interval Schur UB). By $a = 1.55$ (where the $n=2$ cusp also enters and the true spectral margin is only $7.992 \times 10^{-6}$ at $\omega = 0.25$), shrinking $\varepsilon = 10^{-5}$ still leaves the cusp-graded 2-term sum strictly above `1` (`1.01128` at $\omega = 0.35$ and `1.02378` at $\omega = 0.25$; `1.01131` / `1.02381` with interval Schur UB). Since $\|H_{\mathrm{cusp}}^{(\varepsilon)}\|_{\mathrm{Schur}} \sim c\,\varepsilon^\omega$ (`~ 1.815 * eps^{0.25}` at $a=1.55, \omega=0.25$), forcing the Schur cusp norm alone below the $7.992 \times 10^{-6}$ margin would require $\varepsilon \sim 10^{-22}$.
   * **Uniform-grid HS boundary-layer squeeze ($\varepsilon^{\omega - 2} h^{3/2}$)**: Moreover, because $\kappa_{\mathrm{smooth}}$ has $C^0$ slope jumps of size $O(\varepsilon^{\omega - 2})$ at $s = \ln n, \ln n + \varepsilon$ and $\kappa_{\mathrm{smooth}}''(s) \sim \varepsilon^{\omega - 3}$ on the $\varepsilon$-ramp (matching $O(\varepsilon^{\omega-1/2})$ ramp mass when $h \gtrsim \varepsilon$), the Hilbert–Schmidt tail on a uniform Galerkin grid of cell size $h \lesssim \varepsilon$ scales as $O(\varepsilon^{\omega - 2} h^{3/2})$. Keeping that tail smaller than the shrinking $1 - (\|H_{\mathrm{cusp}}\|_{\mathrm{Schur}} + \|H_{\mathrm{smooth}}\|_2)$ margin requires $h \ll \varepsilon$ (and hence dense $M \sim 10^4$–$10^5$ matrices already at $a = 1.35$, completely intractable as $a$ grows).

### 1.3 Positive-Head vs. Negative-Tail Cancellation Ratio $\mathcal{C}_\omega(x)$

In `fig7(b)` (`measure_cancellation_ratio_profile`, $x \in [4.5, 2400.5]$), comparing the exact smoothed kernel $|h_\omega^{\langle 1\rangle}(x)|$ against its triangle-inequality envelope without sign cancellation $h_\omega^{\langle 1\rangle,\mathrm{abs}}(x)$ reveals deep destructive arithmetic cancellation scaling precisely as $x^{-(\omega + 1/2)}$:
* $\omega = 0.25$: empirical slope **$-0.778$** (theory $-0.750$), $\mathcal{C}_{0.25}^{\langle 1\rangle}(2400.5) = 5.185 \times 10^{-3}$
* $\omega = 0.35$: empirical slope **$-0.868$** (theory $-0.850$), $\mathcal{C}_{0.35}^{\langle 1\rangle}(2400.5) = 2.139 \times 10^{-3}$
* $\omega = 0.75$: empirical slope **$-1.259$** (theory $-1.250$), $\mathcal{C}_{0.75}^{\langle 1\rangle}(2400.5) = 8.912 \times 10^{-5}$
* $\omega = 1.20$: empirical slope **$-1.707$** (theory $-1.700$), $\mathcal{C}_{1.20}^{\langle 1\rangle}(2400.5) = 3.095 \times 10^{-6}$

This explicitly quantifies *why* triangle-inequality / positivity bounds fail at large scale $x$: ignoring sign cancellation blows up relative to the true kernel by $x^{\omega + 1/2}$.

---

## 2. Battle 2: Prime-Free Spontaneous Emergence vs. Rank-1 & Multi-Channel Obstructions

* **Module**: [prime_free_emergence.py](file:///home/marcelo-group/Desktop/hilbert-polya-lab/src/supplement/prime_free_emergence.py)
* **Figure**: [fig8_prime_free_emergence_and_conrey_li.png](file:///home/marcelo-group/Desktop/hilbert-polya-lab/results/figures/fig8_prime_free_emergence_and_conrey_li.png)

### 2.1 Strict AST Static Firewall (`audit_prime_free_ast`)

`audit_prime_free_ast` parses Python ASTs of all 11 core System I & System II builder functions and rejects **any** reference, import, call, or hardcoded prime literal tuple/list mentioning `zeta`, `hurwitz`, `siegel`, `mangoldt`, `mobius`, `moebius`, `isprime`, `primerange`, `factorint`, `primefactors`, `primes`, or `sympy.ntheory` (verified by both positive audit and negative injection tests in `test_phase3_uncharted.py`).

### 2.2 System I ($S^1$ Free Quantum Ring $E_n = \pi n^2$, Pure Integer Modes)

Using *only* the partition sum $\psi_{\mathrm{ring}}(x) = \sum_{n=1}^{16} e^{-\pi n^2 x}$ of a free quantum particle on $S^1$ ($E_n = \pi n^2$) and Poisson modular duality (giving $+1/2$ constant term in $\xi(s) = \frac{1}{2} + \frac{s(s-1)}{2}\int_1^\infty \psi_{\mathrm{ring}}(x)(x^{s/2-1} + x^{(1-s)/2-1})\,dx$), `build_ring_resolvent_spectrum` reconstructs the Lagarias–de Branges Euler-half-plane resolvent at $\mathrm{Re}(s) = 1.5$ (`gram_min_eig = 4.28e-52`, `hermiticity_error = 3.86e-89`, $\xi(1/2) = 0.497120778$, top-10 zero max relative error $4.35 \times 10^{-5}$; `u_max=36.0` top-6 relative error `< 1e-9`).

Extracting **all 58 critical-line ring zeros below `160.0`** (via Illinois/bisection hybrid and phase-recurrence scanning, matching exact zeta zeros to `max_rel_err = 4.447e-16`) and applying the Gaussian-windowed Fourier periodic-orbit trace (`fig8(a)`, subtracting *only* the smooth Archimedean digamma Weyl term + pole $\cosh(\tau/2)$) spontaneously generates sharp peaks at $\ln 2, \ln 3, 2\ln 2, \ln 5, \ln 7, 2\ln 3, \ln 11$ matching the exact prime-power guide across all peaks (`rms < 1e-5`) while collapsing to `+0.00477` at exact composite $\tau = \ln 6$.

> **Honest Scope Caveat**: Although zero primes or `zeta` functions appear in the code, modular invariance of $\theta(x) = 1 + 2\psi_{\mathrm{ring}}(x)$ analytically *is* the Poisson completion of $\sum n^{-s} = \prod_p (1-p^{-s})^{-1}$. System I therefore demonstrates *arithmetically blind modular emergence*, not a prime-oblivious simple differential Hamiltonian without Poisson summation.

### 2.3 System II (NBB Sawtooth & Vasyunin Pure-Integer `gcd`-Cotangent Projection)

Using *only* Vasyunin's exact integer-arithmetic Gram matrix formula (built exclusively from `math.gcd`, rational products, and elementary `ln` / finite trigonometric cotangent sums — zero Möbius or primes) for sawtooth basis functions $\rho_k(x) = \{1/(kx)\}$ on $L^2(0,1)$:
* The optimal orthogonal projection weights $c_k^{(N)}$ (`weights_neg1`, projecting $-1$) spontaneously converge toward $\mu(k)$ (`fig8(b)`): at $N = 100$, **13/13** squarefree weights for $k \leq 20$ match the exact sign of $\mu(k)$, while non-squarefree weights are suppressed to RMS `0.04586`.
* $d_N^2$ decays monotonically (`0.02281` at $N=10$ down to `0.010028` at $N=100$), while $d_N^2 \ln N$ tracks the Báez-Duarte–Balazard–Landreau–Saias constant $2 + \gamma_{\mathrm{EM}} - \ln(4\pi) \approx 0.046191418$ with small critical-line zero-frequency oscillations (`0.05253 -> 0.04818 -> 0.04598 -> 0.04613 -> 0.04731 -> 0.046180` across $N = 10, 20, 40, 60, 80, 100$).
* **Exact 1/4-Shift Gap Documented**: This differs from Suzuki's critical-line sum rule $\xi''(1/2)/\xi(1/2) = \sum_\rho \gamma^{-2} \approx 0.046209986$ by **$1.85682986 \times 10^{-5}$** because $\sum_\rho |\rho|^{-2} = \sum_\rho (\frac{1}{4} + \gamma^2)^{-1} \neq \sum_\rho \gamma^{-2}$ under RH.

### 2.4 System III (Conrey–Li `arXiv:math/9812166v1` Breakdown vs. Alpöge Multi-Channel Seesaw)

*Verified numerically to 115 decimal digits* (`verify_conrey_li_obstruction`, using Conrey–Li normalization $\xi_{\mathrm{CL}}(s) = s(s-1)\pi^{-s/2}\Gamma(s/2)\zeta(s) = 2\xi(s)$):
1. **Eq. (3.2) Counterexample (`fig8(c)`)**: For single-cavity $E(z) = \xi_{\mathrm{CL}}(1 - iz)$, positivity fails cleanly at the **34th upper-half-plane zeta zero** $\rho_{34} = 1/2 + i\,111.0295355431696745246565\dots$:
   $$-\mathrm{Re}\{\xi'_{\mathrm{CL}}(\rho_{34})\,\xi_{\mathrm{CL}}(1 + \rho_{34})\} = -5.3891005071829451814 \times 10^{-69} < 0,$$
   whereas zeros $1 \dots 33$ remain strictly positive.
2. **Eq. (3.4) Counterexample (`fig8(d)`)**: For $W(z) = 1/\xi_{\mathrm{CL}}(1 - iz)$, positivity fails along the shifted line at $w = -282$:
   $$\mathrm{Re}\{\xi_{\mathrm{CL}}(1 + i\,282) / \xi_{\mathrm{CL}}(2 + i\,282)\} = -0.0001319572933720834 < 0.$$
3. **Why Rank-1 Fails Where Alpöge Succeeds**: Rank-1 single-cavity de Branges positivity (`Branges: 0`, `positivity: 0` in `grh-compact` Edition 34: `794` modules, `112,827` lines, `10,967` declarations, `sorry: 0`, `axiom: 0`) asks for positivity of a single scalar analytic reproducing kernel — destroyed by phase-alignment resonances at height $\sim 111$ and $282$. Alpöge escapes this obstruction via a multi-channel automorphic theta-lift seesaw (`theta: 706`, `seesaw: 313`, `covolume: 8`) whose rank scales asymptotically as $r \asymp x^5$ ($m \asymp \sqrt{x}$).

---

## 3. Battle 3: $a \to +\infty$ Open Mathematical Frontier

* **Module**: [asymptotic_cancellation_explorer.py](file:///home/marcelo-group/Desktop/hilbert-polya-lab/src/core/asymptotic_cancellation_explorer.py)
* **Figure**: `fig7` Panels `(c)` and `(d)`

1. **Suzuki Theorem A.1(2) $L^2(1,A)$ Convergence vs. Plancherel (`fig7(c)`)**: Partitioning quadrature cleanly at every integer breakpoint $n$, $I_\omega(A) = \int_1^A |x^{-1/2} - h_\omega^{\langle 1\rangle}(x)|^2\,dx$ approaches the Plancherel integral $I_\omega(\infty) = \frac{1}{\pi}\int_0^\infty \frac{|1-\Theta_\omega(u)|^2}{u^2}\,du$ monotonically across $\omega \in \{1.20, 0.75, 0.35, 0.25\}$ (note: the Plancherel equality holds unconditionally for $\omega \geq 1/2$, and conditionally on zero-freeness in $\mathrm{Re}(s) \geq 1/2 + \omega$ for $0 < \omega < 1/2$):
   * $\omega = 1.20$: $I_\omega(80) = 0.110047$ vs. Plancherel $0.110689$ (`rel_gap = 5.800e-3`)
   * $\omega = 0.75$: $I_\omega(80) = 0.067865$ vs. Plancherel $0.069174$ (`rel_gap = 1.892e-2`)
   * $\omega = 0.35$: $I_\omega(80) = 0.028639$ vs. Plancherel $0.031974$ (`rel_gap = 1.043e-1`)
   * $\omega = 0.25$: $I_\omega(80) = 0.018689$ vs. Plancherel $0.022690$ (`rel_gap = 1.764e-1`)
   Notice convergence *slows dramatically* as $\omega \to 0^+$.
2. **Why $\omega \to 0^+$ Renormalized $L^2$ Blows Up (`fig7(c)` inset)**: With sub-$\omega$ grid resolution ($\Delta u \leq 0.4\omega$) resolving the narrow Lorentzian spikes of $1 - \Theta_\omega(u)$ at each zeta zero $\gamma_n$, $I_\omega(\infty)/\omega$ converges smoothly toward $2\,\xi''(1/2)/\xi(1/2) \approx 0.092420$ (`0.09223 -> 0.09135 -> 0.09076 -> 0.08957 -> 0.08878 -> 0.08832` on $u \leq 180$ as $\omega$ drops from `0.75` to `0.03`). Consequently, $I_\omega(\infty) \to 0$ (`0.06917 -> 0.002650`), while the renormalized energy $I_\omega(\infty)/(4\omega^2)$ **diverges** monotonically as $\propto \omega^{-1}$ (`0.03074 -> 0.06525 -> 0.09076 -> 0.18660 -> 0.36991 -> 0.73598`) because $\frac{1}{u}\frac{\xi'(1/2-iu)}{\xi(1/2-iu)}$ fails to belong to $L^2(\mathbb{R})$ at the critical-line zeta poles.
3. **Two-Scale Rescaled Difference Operator $\Delta H_{\omega; a, a_1}$ (`fig7(d)`)**: Comparing $H_{\omega,a}$ against optimally scaled smaller-interval copies from $a_1 = 1.25$ ($\omega = 0.35$) shows that *unitary dilation* $U_\lambda H_{\omega,a_1} U_\lambda^*$ achieves residual ratio $0.0999$ before any new integer cusp ($a = 1.35$), climbing cleanly through each newly activated integer breakpoint: `0.2449` at $a=1.50$ ($n=2$), `0.3288` at $a=1.75$ ($n=2,3$), `0.4763` at $a=2.05$ ($n=2,3,4$), and `0.5138` at $a=2.30$ ($n=2,3,4,5$) — pinning the asymptotic obstruction to both multi-cusp $n$-branch activation and shrinking $1 - \|H_{\omega,a}\|_2$ margins.

---

## 4. Verification Summary Matrix

| Claim / Artifact | Verification Level | Evidence |
| :--- | :--- | :--- |
| Lean 4 `ReversePositivity.lean` (15 thms, zero RH imports, `[propext, Classical.choice, Quot.sound]`) | **Formally Verified (Lean 4)** | `lake build HilbertPolya.ReversePositivity`, `lake build`, `lake env lean HilbertPolya/AxiomCheck.lean` (`0` sorry/axiom) |
| `mpmath.iv` Contraction $\\|H_{\omega,a}\\| < 1$ for $a \in \{1.05, 1.15, 1.25\}$, $\omega \in \{0.35, 0.25\}$ | **Rigorous Interval Proof (`mp.iv`, zero RH)** | `test_02` in `test_phase3_uncharted.py`; cross-checked vs `mp.quad`, runtime zero-`zeta` guard, `M=144` pure-`mp.iv` Cholesky, and `evaluate_suzuki_canonical_point` |
| AST prime-free firewall across 11 builders + System I/II emergence + Conrey–Li eqs. (3.2) & (3.4) | **Deterministic AST + `mpmath` Verified** | `test_03` & `test_04` in `test_phase3_uncharted.py`; 115-dps check vs `arXiv:math/9812166` |
| Battle 3 Plancherel convergence, $\omega \to 0^+$ divergence, two-scale $\Delta H$ ratios | **Numerically Validated (`unittest -W error`)** | `test_05` in `test_phase3_uncharted.py`; piecewise-GL at integer breakpoints |
| Uniform unconditional proof of $\\|H_{\omega,a}\\| < 1$ for $a \to +\infty$ ($0 < \omega < 1/2$) | **Open Mathematical Problem** | Uniform-grid 3-term UB crosses `1` at $a \geq 1.35$ due to $\varepsilon^{\omega-2} h^{3/2}$ boundary-layer squeeze and $\varepsilon^\omega$ triangle-inequality margin collapse; true margin shrinks to $7.992\times 10^{-6}$ at $(0.25, 1.55)$ (`n_panels=32`) |
| Simple physical Hamiltonian generating $\gamma_n$ without Poisson/modular/zeta encoding | **Open Scientific Frontier** | System I succeeds via $S^1$ modular Poisson duality; no prime-oblivious simple physical law yet known |
