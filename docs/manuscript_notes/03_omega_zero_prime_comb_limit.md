# Step 3：硬骨头 A —— $\omega \to 0^+$ 奇异极限、von Mangoldt 素数梳涌现与重整化 Lagarias 极限系统

本笔记系统推导并数值—形式化双重验证了 **Hard Problem A（Suzuki–Burnol 正则系统在 $\omega \to 0^+$ 奇异极限下的重整化通道）**，对应实现代码为 [omega_zero_limit.py](file:///home/marcelo-group/Desktop/hilbert-polya-lab/src/core/omega_zero_limit.py)、自动化检验套件 [test_phase2_frontier.py](file:///home/marcelo-group/Desktop/hilbert-polya-lab/src/tests/test_phase2_frontier.py)、核心图件 [fig5_omega_zero_von_mangoldt_emergence.png](file:///home/marcelo-group/Desktop/hilbert-polya-lab/results/figures/fig5_omega_zero_von_mangoldt_emergence.png) 以及 Lean 4 形式化模块 [VonMangoldtLimit.lean](file:///home/marcelo-group/Desktop/hilbert-polya-lab/lean/HilbertPolya/VonMangoldtLimit.lean)。

贯彻本实验室的 **Anthropic 双引擎方法论**与学术诚实规范，本文明确区分：(a) **Lean 4 机械验证或初等严格证明的定理**；(b) **高精度 `mpmath` + 无混淆 Galerkin 数值预言机验证的定量标度律**；(c) **$\omega \to 0^+$ 分布极限与 $a \to +\infty$ 渐近中尚未闭合的开放数学问题**。

---

## 1. 算术奇异标度定理：多素因子合数湮灭与 von Mangoldt 素数梳

在 [Step 2](file:///home/marcelo-group/Desktop/hilbert-polya-lab/docs/background_notes/05_canonical_hamiltonian_foundations.md) 中，Suzuki–Burnol 截断 Hankel 核 $h_\omega(x)$（[suzuki_1204.1827.pdf](file:///home/marcelo-group/Desktop/hilbert-polya-lab/sources/suzuki_1204.1827.pdf) Eq. (2.1)–(2.3)）在**所有整数阈值 $n \ge 1$** 处都带有算术权重（基于 Jordan 欧拉函数比值）：
$$c_\omega(n) := n^\omega \prod_{p \mid n}\left(1 - p^{-2\omega}\right).$$
当 $\omega > 0$ 为有限正数时，不仅是素数幂（$2, 3, 4, 5, 7, 8, 9,\dots$），所有无平方因子或混合合数（$6 = 2\cdot 3$, $10 = 2\cdot 5$, $12 = 2^2\cdot 3$, $14, 15, 30,\dots$）的系数 $c_\omega(n)$ 也严格非零。为什么在 $\omega \to 0^+$ 极限下它们会自动退耦，只留下真正的素数幂 von Mangoldt 梳？

### 定理 1（von Mangoldt 素数梳涌现定理，已在 Lean 4 中零 `sorry` 形式化）
对任意正整数 $n \ge 2$，记 $\nu(n) := \#\{p \text{ prime} : p \mid n\}$ 为 $n$ 的不同素因子个数，则：
$$\lim_{\omega \to 0^+} \frac{c_\omega(n)}{2\omega} = \Lambda(n) = \begin{cases} \ln p, & n = p^m \;(m \ge 1,\;\nu(n)=1), \\ 0, & \nu(n) \ge 2. \end{cases}$$
进一步，其渐近展开按 $\nu(n)$ 严格分层：
1. **素数幂 $n = p^m$（$\nu(n) = 1$）：** 令 $t = \omega \ln p$，则
   $$\frac{c_\omega(p^m)}{2\omega} = \ln p \cdot \frac{e^{mt} - e^{(m-2)t}}{2t} = \ln p + (m - 1)(\ln p)^2\,\omega + \frac{3m^2 - 6m + 4}{6}(\ln p)^3\,\omega^2 + O(\omega^3).$$
   特别地，当 $n = p$ 为**素数**（$m = 1$）时，一次项系数 $(m-1)$ 精确为零，函数化为偶函数 $\ln p \cdot \frac{\sinh(\omega\ln p)}{\omega\ln p} = \ln p + \frac{(\ln p)^3}{6}\omega^2 + O(\omega^4)$，呈现 **$O(\omega^2)$ 超线性收敛**；而高次素数幂（$m \ge 2$）呈 $O(\omega)$ 收敛。
2. **多素因子合数（$\nu(n) \ge 2$）：** 由于每个不同素因子 $p \mid n$ 贡献因子 $1 - p^{-2\omega} = 2\omega\ln p + O(\omega^2)$，除以单一 $2\omega$ 后仍剩余 $\nu(n) - 1$ 个正比于 $\omega$ 的消去因子：
   $$\frac{c_\omega(n)}{2\omega} = 2^{\nu(n)-1}\left(\prod_{p \mid n}\ln p\right)\omega^{\nu(n)-1} + O(\omega^{\nu(n)}) \xrightarrow{\omega\to 0^+} 0.$$
   因此 $\nu(n)=2$ 合数（$6, 10, 12, 14, 15$）以 $O(\omega)$ 湮灭，$\nu(n)=3$ 合数（$30 = 2\cdot 3\cdot 5$）以 **$O(\omega^2)$** 湮灭。
3. **单位元 $n = 1$ 的边界奇性：** 对 $n = 1$，空乘积为 $1$，故 $c_\omega(1) \equiv 1$，$\frac{c_\omega(1)}{2\omega} = \frac{1}{2\omega} \to +\infty$。这恰对应空间算符零阶恒等/宇称反射项 $\delta(xy - 1)$，与素数无关。

### Lean 4 形式化与高精度数值核验
- **形式化证明：** 在 [VonMangoldtLimit.lean](file:///home/marcelo-group/Desktop/hilbert-polya-lab/lean/HilbertPolya/VonMangoldtLimit.lean) 中，`tendsto_cOmega_div_two_omega_eq_vonMangoldt` 对全体 $n \ge 2$ 在实数过滤器 $\mathcal{N}_>(0)$ 下机械证明了上述极限（拆分为素数幂引理 `tendsto_cOmega_div_two_omega_primePow` 与合数湮灭引理 `tendsto_cOmega_div_two_omega_composite`），经 [AxiomCheck.lean](file:///home/marcelo-group/Desktop/hilbert-polya-lab/lean/HilbertPolya/AxiomCheck.lean) 验证零 `sorry` 且仅依赖 `[propext, Classical.choice, Quot.sound]`。
- **数值标度核验（`omega_zero_limit.py` / `test_phase2_frontier.py` `test_01`）：** 用无相消 `-math.expm1(-2*omega*ln p)` 测得误差 $|c_\omega(n)/(2\omega) - \Lambda(n)|$ 在 $\omega \in \{10^{-1}, 10^{-2}, 10^{-3}, 10^{-4}\}$ 下的精确衰减如下（见 [fig5](file:///home/marcelo-group/Desktop/hilbert-polya-lab/results/figures/fig5_omega_zero_von_mangoldt_emergence.png)a）：

| 整数 $n$ | $\nu(n)$ | $\Lambda(n)$ | 理论阶 | $\omega = 10^{-2}$ 误差 | $\omega = 10^{-3}$ 误差 | $\omega = 10^{-4}$ 误差 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $2$（素数） | $1$ | $\ln 2 \approx 0.693147$ | $O(\omega^2)$ | $5.550\times 10^{-6}$ | $5.550\times 10^{-8}$ | $5.550\times 10^{-10}$ |
| $3$（素数） | $1$ | $\ln 3 \approx 1.098612$ | $O(\omega^2)$ | $2.210\times 10^{-5}$ | $2.210\times 10^{-7}$ | $2.210\times 10^{-9}$ |
| $4 = 2^2$ | $1$ | $\ln 2 \approx 0.693147$ | $O(\omega)$ | $4.827\times 10^{-3}$ | $4.807\times 10^{-4}$ | $4.805\times 10^{-5}$ |
| $6 = 2\cdot 3$ | $2$ | $0$ | $O(\omega)$ | $1.523\times 10^{-2}$ | $1.523\times 10^{-3}$ | $1.523\times 10^{-4}$ |
| $12 = 2^2\cdot 3$ | $2$ | $0$ | $O(\omega)$ | $1.534\times 10^{-2}$ | $1.524\times 10^{-3}$ | $1.523\times 10^{-4}$ |
| $30 = 2\cdot 3\cdot 5$ | $3$ | $0$ | $O(\omega^2)$ | $4.903\times 10^{-4}$ | $4.902\times 10^{-6}$ | $4.902\times 10^{-8}$ |

---

## 2. Suzuki 附录 A 平滑积分核与阿基米德 Mellin 逆的严格闭合推导

当 $\omega \to 0^+$ 时，原始核 $g_\omega(x) \sim \frac{(2\pi)^\omega}{\Gamma(\omega)}(1-x)^{\omega-1}$ 在 $x=1^-$ 形成奇异分布，直接逐点评估会发散。为此必须使用 **Suzuki 附录 A（[suzuki_1204.1827.txt](file:///home/marcelo-group/Desktop/hilbert-polya-lab/sources/suzuki_1204.1827.txt) 第 3039–3135 行）** 引入的一次积分平滑核：
$$g_\omega^{\langle 1\rangle}(x) := x^{-1/2}\int_x^1 y^{-1/2} g_\omega(y)\,dy \quad (0 < x < 1),$$
以及与之相伴的求和核函数：
$$h_\omega^{\langle 1\rangle}(x) := \frac{1}{x}\sum_{1 \le n < x} c_\omega(n)\,g_\omega^{\langle 1\rangle}\!\left(\frac{n}{x}\right) = x^{-1/2}\int_1^x y^{-1/2} h_\omega(y)\,dy \quad (x > 1).$$
其中对 $\omega \neq \tfrac{1}{2}$，Eq. (A.1) 给出显式不完全 Beta 闭式：
$$g_\omega^{\langle 1\rangle}(x) = \frac{\pi^\omega}{(2\omega - 1)\Gamma(\omega)}\left[4\omega x^{\omega-1}\beta\!\left(x^2; \frac{3-2\omega}{2}, \omega\right) - (2\omega + 1)x^{-1/2}\beta\!\left(x^2; \frac{5-2\omega}{4}, \omega\right)\right],$$
而在临界点 $\omega = \tfrac{1}{2}$ 退化为初等函数 $g_{1/2}^{\langle 1\rangle}(x) = \frac{2}{\sqrt{x}}\bigl(2\sqrt{1-x^2} + \ln x - \ln(1 + \sqrt{1-x^2})\bigr)$，在 $\omega = 1$ 退化为 $4\pi(2 - x - x^{-1/2})$（均在 `test_phase2_frontier.py` `test_02` 中验至 $10^{-40}$）。在对数坐标 $s = -\ln x > 0$ 下，使用 $- \mathrm{expm1}(-2s) = 1 - e^{-2s}$ 与 Gauss 超几何函数 ${}_2F_1(\omega, 1-p; \omega+1; 1-z)$ 避免大 $z \to 1$ 附近的灾难性抵消。

### 2.1 重整化算术缺陷 $\mathcal{D}_\omega(x)$ 与 $\mathcal{A}_\infty(x)$ 的精确解析推导
根据 Suzuki Theorem A.1 / Proposition A.3（设 $s = \tfrac{1}{2} - iz$，在绝对收敛半平面 $\operatorname{Re} s > 1 + \omega$ 即 $\operatorname{Im} z > \tfrac{1}{2} + \omega$ 内）：
$$\int_1^\infty h_\omega^{\langle 1\rangle}(x)\,x^{-s}\,dx = \frac{\Theta_\omega(z)}{s - 1/2}, \qquad \Theta_\omega(z) := \frac{\xi(s - \omega)}{\xi(s + \omega)}.$$
定义**重整化缺陷函数（renormalized defect）**：
$$\mathcal{D}_\omega(x) := \frac{x^{-1/2}\mathbf{1}_{(1,\infty)}(x) - h_\omega^{\langle 1\rangle}(x)}{2\omega} \qquad (x > 1).$$
对其作 Mellin 变换并取 $\omega \to 0^+$ 极限，在 $\operatorname{Re} s > 1$ 内立即得到：
$$\int_1^\infty \mathcal{D}_0(x)\,x^{-s}\,dx = \lim_{\omega \to 0^+}\frac{1 - \Theta_\omega(z)}{2\omega\,(s - 1/2)} = \frac{1}{s - 1/2}\frac{\xi'(s)}{\xi(s)} = \frac{1}{s - 1/2}\left(\frac{\gamma'(s)}{\gamma(s)} + \frac{\zeta'(s)}{\zeta(s)}\right),$$
其中 $\gamma(s) = \tfrac{1}{2}s(s-1)\pi^{-s/2}\Gamma(s/2)$。我们逐项严格求逆 Mellin 变换：

1. **素数幂 Dirichlet 项 $\frac{1}{s - 1/2}\frac{\zeta'(s)}{\zeta(s)}$：**
   利用 $-\frac{\zeta'(s)}{\zeta(s)} = \sum_{n=2}^\infty \Lambda(n) n^{-s}$（$\operatorname{Re} s > 1$）及恒等式
   $$\int_n^\infty x^{-1/2} n^{-1/2} x^{-s}\,dx = n^{-1/2}\frac{n^{1/2 - s}}{s - 1/2} = \frac{n^{-s}}{s - 1/2},$$
   逐项反演直接给出纯素数幂加权 Chebyshev 阶梯和：
   $$\mathcal{M}^{-1}\!\left[\frac{1}{s - 1/2}\frac{\zeta'(s)}{\zeta(s)}\right](x) = -x^{-1/2}\sum_{2 \le n < x}\frac{\Lambda(n)}{\sqrt{n}} \qquad (x \in (1,\infty)\setminus\mathbb{N}).$$
2. **阿基米德 $\gamma$-因子项 $\mathcal{A}_\infty(x) = \mathcal{M}^{-1}\!\left[\frac{1}{s - 1/2}\frac{\gamma'(s)}{\gamma(s)}\right](x)$：**
   取对数导数 $\frac{\gamma'(s)}{\gamma(s)} = \frac{1}{s} + \frac{1}{s-1} - \frac{1}{2}\ln\pi + \frac{1}{2}\psi(s/2)$，拆为三块：
   - 极点部分：$\frac{1}{s - 1/2}\left(\frac{1}{s} + \frac{1}{s-1}\right) = \frac{2}{s(s-1)} = \frac{2}{s-1} - \frac{2}{s} = \int_1^\infty \left(2 - \frac{2}{x}\right)x^{-s}\,dx$；
   - $s = \tfrac{1}{2}$ 处的常数余数：利用 $\psi(\tfrac{1}{4}) = -\gamma_{\mathrm{EM}} - 3\ln 2 - \frac{\pi}{2}$，有
     $$\frac{1}{2}\psi\!\left(\frac{1}{4}\right) - \frac{1}{2}\ln\pi = -\left(\frac{\gamma_{\mathrm{EM}}}{2} + \frac{1}{2}\ln(8\pi) + \frac{\pi}{4}\right) =: -c_\infty,$$
     除以 $(s - 1/2)$ 对应 $-c_\infty x^{-1/2}\mathbf{1}_{(1,\infty)}(x)$；
   - 双伽马差值部分：利用部分分式级数 $\psi(s/2) - \psi(1/4) = \sum_{k=0}^\infty\left(\frac{4}{4k+1} - \frac{2}{s + 2k}\right)$，得
     $$\frac{\frac{1}{2}\bigl(\psi(s/2) - \psi(1/4)\bigr)}{s - 1/2} = \sum_{k=0}^\infty \frac{2}{(4k+1)(s + 2k)} = \int_0^1 u^{2s-2}\left(\sum_{k=0}^\infty \frac{4u^{4k+1}}{4k+1}\right)du.$$
     注意 $\sum_{k=0}^\infty \frac{4u^{4k+1}}{4k+1} = 2\arctan u - \ln\frac{1-u}{1+u}$；作代换 $u = x^{-1/2}$（$du = -\frac{1}{2}x^{-3/2}dx$，$u^{2s-2}du = -\frac{1}{2}x^{-1/2}x^{-s}dx$），正好得到
     $$\int_1^\infty x^{-1/2}\left[\arctan(x^{-1/2}) - \frac{1}{2}\ln\!\left(\frac{1 - x^{-1/2}}{1 + x^{-1/2}}\right)\right]x^{-s}\,dx.$$

合并以上三项，得到无需任何截断拟合的**精确闭式极限核**：
$$\mathcal{D}_0(x) = \mathcal{A}_\infty(x) - x^{-1/2}\sum_{2 \le n < x}\frac{\Lambda(n)}{\sqrt{n}},$$
其中
$$\mathcal{A}_\infty(x) = 2 - \frac{2}{x} - x^{-1/2}\left[\frac{\gamma_{\mathrm{EM}}}{2} + \frac{1}{2}\ln(8\pi) + \frac{\pi}{4} + \frac{1}{2}\ln\!\left(\frac{1 - x^{-1/2}}{1 + x^{-1/2}}\right) - \arctan(x^{-1/2})\right] \quad (x > 1).$$

### 物理与渐近结构检验
- **大 $x$ PNT 精确抵消：** 当 $x \to \infty$ 时，$\mathcal{A}_\infty(x) = 2 - c_\infty x^{-1/2} + \frac{2}{5}x^{-3} + O(x^{-5})$（其中 $-2/x$ 项与括号展开的 $+2/x$ 精确相消，且 $\frac{1}{2}\ln\frac{1-u}{1+u}-\arctan u = -2u - \frac{2}{5}u^5 - \frac{2}{9}u^9 - \dots$ 中的 $u^3$ 项亦精确抵消，故无 $x^{-2}$ 项）；与此同时，由素数定理 $x^{-1/2}\sum_{2 \le n < x}\frac{\Lambda(n)}{\sqrt{n}} = 2 + O(x^{-1/2}\ln^2 x)$，**两者常数主项 $2$ 精确抵消**，使得 $\mathcal{D}_0(x) = O(x^{-1/2}\ln^2 x)$（恰好处于 $L^2((1,\infty),dx)$ 临界边缘）。
- **逐点收敛与素数幂跳跃选择定则：** 在 $(1,\infty)\setminus\mathbb{N}$ 上（[fig5](file:///home/marcelo-group/Desktop/hilbert-polya-lab/results/figures/fig5_omega_zero_von_mangoldt_emergence.png)b），$\mathcal{D}_\omega(x)$ 以 $O(\omega)$ 速率逐点收敛至 $\mathcal{D}_0(x)$：在 $x = n \in \{2, 3, 4, 5, 7, \dots\}$ 产生高度精确为 $-\Lambda(n)/n$ 的向下阶跃（在对数坐标反导数 $K_0^{\langle 1\rangle}(s) = \sqrt{e^s}\mathcal{D}_0(e^s)$ 中阶跃为 $-\Lambda(n)/\sqrt{n}$），而在 $n = 6, 10, 12,\dots$ 处跳跃严格消失（`test_02` 误差 $< 10^{-4}$，Mellin 数值积分匹配 $( \gamma'(s)/\gamma(s) )/(s - 1/2)$ 至 $10^{-9}$ 精度）。

---

## 3. Cayley 变换桥梁与 $O(\omega^2)$ 对称加速收敛

记 $s = \tfrac{1}{2} - iz$，$f(s) := \ln\xi(s)$。在非零点区域对 $\ln\Theta_\omega(z) = f(s-\omega) - f(s+\omega)$ 作 $\omega \to 0^+$ 展开：
$$\ln\Theta_\omega(z) = -2\omega f'(s) - \frac{\omega^3}{3}f'''(s) - O(\omega^5),$$
从而
$$\Theta_\omega(z) = 1 - 2\omega\frac{\xi'(s)}{\xi(s)} + 2\omega^2\left(\frac{\xi'(s)}{\xi(s)}\right)^2 - \omega^3\left(\frac{4}{3}\left(\frac{\xi'}{\xi}\right)^3 + \frac{1}{3}\left(\frac{\xi'}{\xi}\right)''\right) + O(\omega^4).$$
对比两种将模型空间 $\mathcal{K}(\Theta_\omega) \simeq \mathcal{B}(E_\omega)$ 映回 **Lagarias 空间 $\mathcal{B}(E_{\mathrm{Lag}})$** 的 Cayley 商：
1. **线性差分商（$O(\omega)$ 收敛）：**
   $$\frac{1 - \Theta_\omega(z)}{2\omega} = \frac{\xi'(s)}{\xi(s)} - \omega\left(\frac{\xi'(s)}{\xi(s)}\right)^2 + O(\omega^2);$$
2. **Cayley 对称化双曲正切商（$O(\omega^2)$ 收敛）：**
   $$\frac{1}{\omega}\frac{1 - \Theta_\omega(z)}{1 + \Theta_\omega(z)} = \frac{1}{\omega}\tanh\!\left(-\frac{1}{2}\ln\Theta_\omega(z)\right) = \frac{\xi'(s)}{\xi(s)} + \left[\frac{1}{6}\left(\frac{\xi'}{\xi}\right)''(s) - \frac{1}{3}\left(\frac{\xi'(s)}{\xi(s)}\right)^3\right]\omega^2 + O(\omega^4).$$
而在 Lagarias 空间中，由于 $\Theta_{\mathrm{Lag}}(z) = \frac{E_{\mathrm{Lag}}^\#(z)}{E_{\mathrm{Lag}}(z)} = \frac{A_{\mathrm{Lag}}(z) + iB_{\mathrm{Lag}}(z)}{A_{\mathrm{Lag}}(z) - iB_{\mathrm{Lag}}(z)}$，直接成立精确代数恒等式：
$$\frac{1 - \Theta_{\mathrm{Lag}}(z)}{1 + \Theta_{\mathrm{Lag}}(z)} = -i\frac{B_{\mathrm{Lag}}(z)}{A_{\mathrm{Lag}}(z)} = \frac{\xi'(\tfrac{1}{2} - iz)}{\xi(\tfrac{1}{2} - iz)}.$$
在 `z = 2.1 + 0.4i`、`dps = 65` 下的数值测验（[fig5](file:///home/marcelo-group/Desktop/hilbert-polya-lab/results/figures/fig5_omega_zero_von_mangoldt_emergence.png)c，`test_03`）完美验证了上述收敛阶：
- $\omega = 0.08 \to 0.02 \to 0.004$：线性差商误差由 $7.909\times 10^{-4}$ 降至 $3.958\times 10^{-5}$（比例 $\propto \omega$），而 Cayley 商误差由 $1.159\times 10^{-6}$ 骤降至 **$2.897\times 10^{-9}$**（严格按 $\omega^2$ 缩放）；Lagarias 自身 Cayley 恒等式误差仅为 **$3.995\times 10^{-67}$**。

---

## 4. 对数坐标零相消分部积分、宇称反射极限与 Schur 补降维

### 4.1 无混淆分部积分（IBP）矩阵元与压缩性保持
直接用原核 $\kappa_\omega(s) = e^{s/2}h_\omega(e^s)$ 在 $\omega \ll 1$ 时会因 $s^{\omega-1}$ 的强发散而在求积上失效。引入对数坐标有界原函数
$$K_\omega^{\langle 1\rangle}(s) := e^{s/2} h_\omega^{\langle 1\rangle}(e^s) = \int_0^s \kappa_\omega(u)\,du = 1 - 2\omega\, e^{s/2}\mathcal{D}_\omega(e^s) \qquad (s \in (0, 2L],\; L = \ln a),$$
对标准正交 Legendre 卷积核 $C_{jk}(s) = \int_{s-L}^L e_j(t_1)e_k(s-t_1)\,dt_1$ 实施**精确分部积分（IBP）**：
$$[H_{\omega,a}]_{jk} = \int_0^{2L} \kappa_\omega(s)C_{jk}(s)\,ds = \Bigl[K_\omega^{\langle 1\rangle}(s)C_{jk}(s)\Bigr]_0^{2L} - \int_0^{2L} K_\omega^{\langle 1\rangle}(s)\,C'_{jk}(s)\,ds = -\int_0^{2L} K_\omega^{\langle 1\rangle}(s)\,C'_{jk}(s)\,ds,$$
（因 $K_\omega^{\langle 1\rangle}(0) = 0$ 且 $C_{jk}(2L) = 0$），其中导数矩阵 $C'_{jk}(s) = -e_j(s-L)e_k(L) + \int_{s-L}^L e_j(t_1)e'_k(s-t_1)\,dt_1$。利用这一零相消公式（`build_ibp_hankel_galerkin`），即便深入极奇异区 $\omega = 0.004$，离散 Galerkin 投影依然严格保持收缩性 $\|H_{\omega,a}^{(M)}\| < 1$！

### 4.2 零阶宇称反射极限与一阶素数梳微扰算符 $K_1$
将 $K_\omega^{\langle 1\rangle}(s) = 1 - 2\omega e^{s/2}\mathcal{D}_\omega(e^s)$ 代入 IBP 公式并利用牛顿–莱布尼茨公式 $-\int_0^{2L} C'_{jk}(s)\,ds = C_{jk}(0) - C_{jk}(2L) = \int_{-L}^L e_j(t)e_k(-t)\,dt = (-1)^k \delta_{jk} =: [R_L]_{jk}$，立刻导出算符在 $\omega \to 0^+$ 的精确渐近展开：
$$H_{\omega,a} = R_L + 2\omega K_1 + O(\omega^2), \qquad [K_1]_{jk} := \int_0^{2L} e^{s/2}\mathcal{D}_0(e^s)\,C'_{jk}(s)\,ds.$$
这里：
1. **零阶算符 $R_L$：** 为对数空间 $L^2(-L, L)$ 上的精确宇称反射算符 $(R_L\tilde{f})(t) = \tilde{f}(-t)$，偶函数子空间 $P_+$（偶阶 Legendre 模态 $j=0,2,4,\dots$）本征值为 $+1$，奇函数子空间 $P_-$（奇阶模态 $j=1,3,5,\dots$）本征值为 $-1$。
2. **一阶素数梳微扰核 $K_1$：** 其积分权重 $e^{s/2}\mathcal{D}_0(e^s) = e^{s/2}\mathcal{A}_\infty(e^s) - \sum_{2\le n < e^s}\frac{\Lambda(n)}{\sqrt{n}}$ **完全剔除了所有 $\nu(n)\ge 2$ 合数阈值，仅由阿基米德核与纯素数幂 von Mangoldt 阶梯梳构成**！
3. **宇称分块正定性（由 $\|H_{\omega,a}\|<1$ 强制）：** 在偶、奇正交子空间 $P_+ \oplus P_-$ 下：
   $$H_{\omega,a} = \begin{pmatrix} I_+ + 2\omega K_{++} & 2\omega K_{+-} \\ 2\omega K_{-+} & -I_- + 2\omega K_{--} \end{pmatrix} + O(\omega^2).$$
   由于 $\|H_{\omega,a}\| < 1$（由 `New.zeta_zeros_on_line` 保证）要求所有本征值落在 $(-1, 1)$ 内，迫使一阶微扰对角块严格满足：
   $$K_{++} := P_+ K_1 P_+ \le 0, \qquad K_{--} := P_- K_1 P_- \ge 0.$$
   在 $a = 1.55, N_{\mathrm{basis}} = 12$ 下实测 $\lambda_{\max}(K_{++}) = -1.563\times 10^{-5} < 0$，$\lambda_{\min}(K_{--}) = +1.978\times 10^{-3} > 0$，且 $\max|H_{\omega,a} - R_L| = 9.01\times 10^{-3}$ at $\omega = 0.004$（[fig5](file:///home/marcelo-group/Desktop/hilbert-polya-lab/results/figures/fig5_omega_zero_von_mangoldt_emergence.png)c）。

### 4.3 宇称 Schur 补降维、Carleman 正则化与重整化 Lagarias 规范对
在 $P_+ \oplus P_-$ 分块下考察积分方程 $(I + H_{\omega,a})\varphi_a^+ = r_a$ 与 $(I - H_{\omega,a})\varphi_a^- = r_a$：
$$I + H_{\omega,a} = \begin{pmatrix} 2I_+ + 2\omega K_{++} & 2\omega K_{+-} \\ 2\omega K_{-+} & 2\omega K_{--} \end{pmatrix} + O(\omega^2), \qquad I - H_{\omega,a} = \begin{pmatrix} -2\omega K_{++} & -2\omega K_{+-} \\ -2\omega K_{-+} & 2I_- - 2\omega K_{--} \end{pmatrix} + O(\omega^2).$$
- $(I + H_{\omega,a})$ 的奇分量块为 $O(\omega)$（经 Schur 补消去 $O(1)$ 偶分量后，其主导奇异响应由与 `omega_zero_limit.py` 中 `extract_parity_schur_lagarias_limit` 函数完全一致的纯偶/奇极限算符方程唯一决定：
  $$\psi_+^{\mathrm{odd}} := \lim_{\omega \to 0^+}(2\omega c_+^{\mathrm{odd}}) = K_{--}^{-1} b_{0,-}, \qquad \psi_+^{\mathrm{even}} := \lim_{\omega \to 0^+} c_+^{\mathrm{even}} = \frac{1}{2}\left(b_{0,+} - K_{+-}\psi_+^{\mathrm{odd}}\right),$$
  $$\psi_-^{\mathrm{even}} := \lim_{\omega \to 0^+}(2\omega c_-^{\mathrm{even}}) = -K_{++}^{-1} b_{0,+}, \qquad \psi_-^{\mathrm{odd}} := \lim_{\omega \to 0^+} c_-^{\mathrm{odd}} = \frac{1}{2}\left(b_{0,-} + K_{-+}\psi_-^{\mathrm{even}}\right),$$
  且主导 $O(1/\omega)$ 奇异块在投影 $\tilde{e}_+(z)$ 中因宇称正交而精确零相消）；在 [omega_zero_limit.py](file:///home/marcelo-group/Desktop/hilbert-polya-lab/src/core/omega_zero_limit.py) 的 `extract_parity_schur_lagarias_limit` 中，我们直接仅从 $\omega$-无关算子三元组 $(R_L, K_1, b_0)$ 求解这一 $\omega=0^+$ 宇称 Schur 补（无需传入任何有限 $\omega$ 参数）。需要指出的是，有限 $M$ 维 Legendre 截断下的未归一化 $z=0$ 残余因子 `at0_zero` 随基维数以对数速率缓慢趋零（`at0_zero ~ 1/\ln M \to 0`，反映 $1/\sqrt{s}$ 边界层的截断特征），而消去该因子后的重整化规范对 `(A_schur0, m2_B_schur0)` 随 $M$ 稳定收敛，并与 $\omega = 0.01$ 有限 IBP 解在 $a=1.18$ 上吻合到 $< 5\times 10^{-5}$（相对 $\omega=0.12$ 的最大偏差为 $1.65\times 10^{-4}$ / $1.67\times 10^{-4}$）。
- **Carleman $\det_2$ 正则化与幂坐标 Stieltjes 连续标度律：** 对 $\omega \le \tfrac{1}{2}$，$H_{\omega,a}$ 不再属于 Hilbert–Schmidt 类（普通 $\det(1\pm H)$ 的特征值求和发散）。由于连续对角线迹
  $$\operatorname{Tr}_{\mathrm{cont}}(H_{\omega,a}) = \int_{1/a}^a h_\omega(x^2)\,dx = \frac{1}{2}K_\omega^{\langle 1\rangle}(2L) \xrightarrow{\omega\to 0^+} \frac{1}{2}$$
  对一切 $\omega > 0$ 有限存在，我们利用 **Carleman $\det_2$ 正则化**
  $$\ln m_{\omega,\mathrm{Carl}}(a) := \sum_j \left(\ln\frac{1+\lambda_j}{1-\lambda_j} - 2\lambda_j\right) + 2\operatorname{Tr}_{\mathrm{cont}}(H_{\omega,a})$$
  在 Legendre $M=32$ 截断下于 $\omega \in [0.16, 0.50]$ 范围内提取到 $\sqrt{\omega}\,m_{\omega,\mathrm{Carl}}(a)$ 趋于 $O(1)$ 平台（实现中由 `_validate_even_basis` 严格要求 `n_basis` 为 $\ge 2$ 的偶数以保证 $\operatorname{Tr}(R_L)=0$ 而不污染 $\ln m_{\omega,\mathrm{Carl}}$），同时在 $\omega = 0.50$ 上以 Carleman Dirac 旋量规范 ODE 从 $a = 1.03 \to 1.18$ 积分，与直接积分方程解吻合到 $O(10^{-4})$。为彻底消除有限基在 $s \to 0^+$ 的截断误差，我们进一步实现了幂坐标 $\eta = (\delta/L)^\omega$ 的连续 Stieltjes 求解器 `compute_continuum_m_omega_stieltjes`，适用于无内奇点的单分支（$n=1$）区间 $0 < a < \sqrt{2}$（此时 $2L < \ln 2$；跨越阈值 $a \ge \sqrt{2}$ 时应使用分片分级求积的 `build_ibp_hankel_galerkin`），将 $\sqrt{\omega}\,m_\omega(a)$ 的稳定平台一直推进至 $\omega = 0.015$（$a=1.05$ 处平滑收敛至 $1.883$，$a=1.20$ 处平滑收敛至 $7.652$，见图 [fig5](file:///home/marcelo-group/Desktop/hilbert-polya-lab/results/figures/fig5_omega_zero_von_mangoldt_emergence.png)d 插图）。
- **精确 $z = 0$ 归一化不变量 $(A_{\mathrm{norm}}, m^2 B_{\mathrm{norm}})$：**
  注意到正则微分方程在 $z = 0$ 处有 $\partial_u A_a(0) = 0 \implies A_a(0) \equiv A_\omega(0) = \xi(\tfrac{1}{2}+\omega)$，故 $m_\omega(a) = 1 / \tilde{A}_a(0)$ 精确成立。更为深刻的是，在 Dirac 规范对 $\bigl(A_{\mathrm{norm}}(z),\, m_\omega(a)^2 B_{\mathrm{norm}}(z)\bigr)$ 中，一切 $\omega$ 发散标度因子精确抵消：如图 [fig5](file:///home/marcelo-group/Desktop/hilbert-polya-lab/results/figures/fig5_omega_zero_von_mangoldt_emergence.png)d 所示，$\omega = 0.50$、$\omega = 0.12$ 与纯 $\omega = 0^+$ 宇称 Schur 补曲线几乎完全重合（`test_04` 检验有限 $\omega=0.01$ 与纯 $\omega=0^+$ Schur 极限差异 $< 5\times 10^{-5}$）！并且结合 $\partial_u B_a'(0) = -m_\omega(a)^{-2}A_\omega(0)$，在**假设渐近边界条件 $\lim_{a \to +\infty} B_a'(0) = 0$ 成立**的前提下（见第 5 节关于 $a \to +\infty$ 极限的开放问题），我们导出如下**全局和规则（sum rule）**：
  $$\int_0^\infty m_\omega(e^u)^{-2}\,du = \frac{B_\omega'(0)}{A_\omega(0)} = \omega\,\frac{B_{\mathrm{Lag}}'(0)}{A_{\mathrm{Lag}}(0)} + O(\omega^3) \approx 0.046210\,\omega.$$
  实测显示 $C_\omega(a) := m_\omega(a)^2 B_a'(0)/A_\omega(0)$ 在固定 $a > 1$（如 $a=1.08$ 处 $0.0478$，$a=1.18$ 处 $0.0390$—如 $M=28, \omega=0.12$ 时为 `0.038969`；在 $M=32$ 下随 $\omega \in \{0.12, 0.06, 0.01, 0^+\}$ 依次收敛至 `0.038959 -> 0.038977 -> 0.039028 -> 0.039042`）对 $\omega \to 0^+$ 迅速收敛到与 $\omega$ 无关的有限函数 $C_0(a)$（注：$a \to 1^+$ 时存在 $C_\omega(1) = O(\omega)$ 的奇异边界层，见第 5 节）。由 $m_\omega(a)^{-2}A_\omega(0) = B_a'(0)/C_\omega(a)$ 代入即得一阶线性常微分方程 $dB_a'(0)/du = -(1/C_0(e^u))B_a'(0)$（其中 $A_\omega(0)$ 精确消去），自洽支撑了 $m_\omega(a) \sim \tilde{m}_0(a)\,\omega^{-1/2}$ 的标度律。

---

## 5. 诚实的边界审计：已证明 vs. 数值验证 vs. 严格开放问题

1. **不可交换双极限、有限基 $O(M^{-2\omega})$ 边界层效应与幂坐标 Stieltjes 消去（重要数值诊断）：**
   在固定截断阶数 $M$（如 $M = 32$）的 Legendre 基下，$\lim_{\omega\to 0^+}\lim_{M\to\infty}$ 与 $\lim_{M\to\infty}\lim_{\omega\to 0^+}$ 在标度因子 $m_\omega(a)$ 上并不可交换：当 $\omega$ 降至 $\omega \lesssim 0.10$ 时，多项式最小节点尺度 $s_0 \sim 2L/M^2$ 无法解析 $\kappa_\omega(s) \sim \omega s^{\omega-1}$ 在 $s \in [0, s_0]$ 内的尖峰质量（遗漏比例正比于 $M^{-2\omega}$，导致固定 $M$ 下 $a_{t0}$ 提前饱和）。这解释了为什么图 [fig5](file:///home/marcelo-group/Desktop/hilbert-polya-lab/results/figures/fig5_omega_zero_von_mangoldt_emergence.png)d 插图中固定 $M=32$ 的 $\sqrt{\omega}\,m_{\omega,\mathrm{Carl}}(a)$ 在 $\omega = 0.06$ 处向下弯曲（在 $a=1.05$ 从 $M=32 \to 64 \to 96$ 测得 $m_{\mathrm{Carl}}(0.06)$ 持续爬升：$6.310 \to 6.508 \to 6.608$，且 $M^{-2\omega}$ 收敛极慢）；而改用 [omega_zero_limit.py](file:///home/marcelo-group/Desktop/hilbert-polya-lab/src/core/omega_zero_limit.py) 中的幂坐标 $\eta = (\delta/L)^\omega$ 连续 Stieltjes 求解（`compute_continuum_m_omega_stieltjes`）后，该下弯伪影彻底消失并在 $\omega \in [0.015, 0.50]$ 保持单调平稳平台（$\omega = 0.015$ 处 $a=1.05 \to 1.8830$，$a=1.20 \to 7.6516$）。与此同时，归一化不变量 $\bigl(A_{\mathrm{norm}}(z), m_\omega(a)^2 B_{\mathrm{norm}}(z)\bigr)$ 与 $C_\omega(a)$ 即使在 $M=32$ 下也已高度收敛，并与纯 $\omega = 0^+$ 宇称 Schur 补 `extract_parity_schur_lagarias_limit` 精确吻合。
2. **尚待严格证明的开放分布/解析难题：**
   - **König $p$-重整化行列式通道：** 尽管因变量替换 $u_1=t_1+t_2,\,u_2=t_2+t_3,\,u_3=t_3+t_1$ 具有非奇异雅可比 $\det = 2 \neq 0$ 使得连续三维迹积分 $\operatorname{Tr}_{\mathrm{cont}}(H_{\omega,a}^3)$ 对一切 $\omega > 0$ 仍保持有限，但当 $0 < \omega \le \tfrac{1}{3}$ 时算子 $H_{\omega,a}$ 本身因特征值缓衰减尾部不再属于 Schatten 类 $\mathcal{S}_3$（$\sum_j |\lambda_j|^3 = \infty$）；理论完备化需要引入高阶 Schatten–König 行列式 $\det_p(1 \pm H_{\omega,a})$（$p > 1/\omega$）及反常对消项在 $\omega \to 0^+$ 下的分布极限（Suzuki 第 5 节，Ref. [14]）。
   - **$a \to 1^+$ 奇异边界层：** 如何在超函数空间严格刻画尺度因子从 $m_\omega(1) = 1$（$B_\omega(z) = O(\omega)$）穿过边界层 $u \sim e^{-1/\omega}$ 跃迁至固定 $a > 1$ 上的有限不变量 $(A_{\mathrm{Lag},a}, m^2 B_{\mathrm{Lag},a})$ 的过程，目前仍是开放课题。
   - **$a \to +\infty$ 极限与 $\mathcal{B}(E_{\mathrm{Lag}})$ 的全局闭合：** 正如 Suzuki 本人（[suzuki_1204.1827.pdf](file:///home/marcelo-group/Desktop/hilbert-polya-lab/sources/suzuki_1204.1827.pdf) 第 2 节第 9 页）所强调，即使在 $\omega > 1$ 条件下，证明 $\lim_{a\to+\infty}(A_a(z), B_a(z)) = (\xi(\tfrac{1}{2}+\omega), 0)$ 也需要控制无穷算术序列 $\{c_\omega(n)\}_{n\ge 1}$ 的精细相消；而 $\omega \to 0^+$ 重整化 Lagarias 正则系统的 $a \to +\infty$ 全局极限行为，依旧是黎曼猜想算符理论中完全开放的核心难题。
