# Step 4：硬骨头 B —— 破缺时间反演对称性的手征复 Dirichlet $L(s,\chi)$ GUE 算符

本笔记系统推导并数值—形式化双重验证了 **Hard Problem B（复本原 Dirichlet 特征 $\chi \neq \bar{\chi}$ 的手征 GUE Hilbert–Pólya 紧预解算符与算术 Aharonov–Bohm 磁通迹公式）**，对应实现代码为 [dirichlet_gue_operator.py](file:///home/marcelo-group/Desktop/hilbert-polya-lab/src/core/dirichlet_gue_operator.py)、自动化检验套件 [test_phase2_frontier.py](file:///home/marcelo-group/Desktop/hilbert-polya-lab/src/tests/test_phase2_frontier.py)、核心图件 [fig6_chiral_dirichlet_gue_spectrum.png](file:///home/marcelo-group/Desktop/hilbert-polya-lab/results/figures/fig6_chiral_dirichlet_gue_spectrum.png) 以及 Lean 4 形式化模块 [HermiteBiehlerPositivity.lean](file:///home/marcelo-group/Desktop/hilbert-polya-lab/lean/HilbertPolya/HermiteBiehlerPositivity.lean)。

---

## 1. 为什么必须走向复 Dirichlet $L(s,\chi)$？从 GOE 到真正破缺 $T$-对称的 GUE 算符

Berry 与 Keating（1999）早就指出，黎曼 $\zeta(s)$ 非平凡零点的短程与长程能级统计遵循**高斯酉系综（GUE）**而非正交系综（GOE），因此对应的量子混沌哈密顿算符**必须破缺时间反演对称性（$T$-symmetry breaking）**。

然而，在只看 $\zeta(s)$ 本身时存在一个视觉“盲区”：因为 $\overline{\zeta(s)} = \zeta(\bar{s})$，临界线上的零点必然呈 $\pm\gamma_n$ 严格正负对称成对出现；这使得对应的 Lagarias 实整函数满足偶/奇宇称 $A(-z) = A(z), B(-z) = -B(z), B(0) = 0$，掩盖了算符底层的非互易手征流。

激活 `grh-lean` 的全部威力（[Statements.lean](file:///home/marcelo-group/Desktop/hilbert-polya-lab/sources/grh-lean/grh-compact/src/Statements.lean) 中的 **`DirichletLZerosOnLine` 与 `PrimitiveDirichletLZerosOnLine`**）彻底打破了这一限制！选取任意**复本原 Dirichlet 特征 $\chi \neq \bar{\chi}$**，由于欧拉乘积系数 $\chi(p) \in \mathbb{C}\setminus\mathbb{R}$ 携带了非零复相位 $\theta_p := -\arg\chi(p)$，物理上等同于在 Berry–Keating 素数周期轨道网络上外加了**破缺时间反演对称性的算术 Aharonov–Bohm 磁通**，其最直接的谱指纹就是临界线正负零点反射对称性的彻底破坏：
$$\{\gamma_n^+(\chi)\} \neq \{-\gamma_n^-(\chi)\}, \qquad B_\chi(0) \neq 0.$$

为了同时覆盖奇偶两种 $\Gamma$-因子宇称，本实验室构造并精确验证了一对典型的复本原特征：
1. **奇特征（$\mathfrak{a}=1$）：$\chi_5 \bmod 5$**，由 $\chi_5(2) = i$ 生成（$\chi_5(1)=1,\;\chi_5(2)=i,\;\chi_5(3)=-i,\;\chi_5(4)=-1$，故 $\chi_5(-1) = -1$）。
2. **偶特征（$\mathfrak{a}=0$）：$\chi_7 \bmod 7$**，由原根 $3 \bmod 7$ 生成的 3 阶特征 $\chi_7(3) = e^{2\pi i/3}$（由于 $3^1=3, 3^2=2, 3^3=6\equiv -1 \pmod 7$，故 $\chi_7(-1) = e^{2\pi i} = +1$；取值 $\chi_7(1,6)=1,\;\chi_7(3,4)=e^{2\pi i/3},\;\chi_7(2,5)=e^{-2\pi i/3}$）。

---

## 2. 完备手征 $L$-函数、Root Number 相位旋转与严格 Hermite–Biehler 正性

### 2.1 全平面高精度计算与 $\varepsilon(\chi)^{-1/2}$ 实整旋转
借助 Hurwitz zeta 分解
$$L(s, \chi) = q^{-s}\sum_{a=1}^{q-1}\chi(a)\,\zeta\!\left(s, \frac{a}{q}\right)$$
（对非主特征 $\sum_{a=1}^{q-1}\chi(a) = 0$，极点 $s=1$ 精确抵消，可用 `mp.hurwitz(s, a/q)` 在全复平面任意高精度求值），定义完备 $L$-函数、Gauss 和与 root number（符号因子）：
$$\Lambda(s, \chi) := \left(\frac{q}{\pi}\right)^{\frac{s+\mathfrak{a}}{2}}\Gamma\!\left(\frac{s+\mathfrak{a}}{2}\right)L(s,\chi), \qquad \tau(\chi) := \sum_{a=1}^{q-1}\chi(a)e^{2\pi i a/q}, \qquad \varepsilon(\chi) := \frac{\tau(\chi)}{i^{\mathfrak{a}}\sqrt{q}}.$$
由于 $\chi$ 本原，必有 $|\tau(\chi)| = \sqrt{q}$、$|\varepsilon(\chi)| = 1$，且满足精确**复共轭函数方程**：
$$\Lambda(s, \chi) = \varepsilon(\chi)\,\Lambda(1 - s, \bar{\chi}).$$
现沿临界线参数化 $s = \tfrac{1}{2} - iz$，引入 **Root Number 半角相位旋转**：
$$A_\chi(z) := \varepsilon(\chi)^{-1/2}\Lambda\!\left(\frac{1}{2} - iz,\, \chi\right), \qquad B_\chi(z) := -A'_\chi(z), \qquad E_\chi(z) := A_\chi(z) - i B_\chi(z).$$
**命题 1（手征实整性）：** 对任意复本原特征 $\chi$，$A_\chi(z)$ 与 $B_\chi(z)$ 均为**实整函数**（$A_\chi^\#(z) := \overline{A_\chi(\bar{z})} = A_\chi(z)$，$B_\chi^\# = B_\chi$），且在实轴 $z \in \mathbb{R}$ 上取严格实值；然而当 $\chi \neq \bar{\chi}$ 时，$A_\chi(-z) \neq A_\chi(z)$ 且 $B_\chi(0) \neq 0$。

*证明：* 由 Schwarz 反射与函数方程，
$$\overline{A_\chi(\bar{z})} = \overline{\varepsilon(\chi)^{-1/2}}\,\overline{\Lambda\!\left(\frac{1}{2} - i\bar{z}, \chi\right)} = \varepsilon(\chi)^{1/2}\,\Lambda\!\left(\frac{1}{2} + iz, \bar{\chi}\right) = \varepsilon(\chi)^{1/2}\,\varepsilon(\chi)^{-1}\Lambda\!\left(\frac{1}{2} - iz, \chi\right) = A_\chi(z). \quad \square$$

在 55 位十进制高精度（`mp.dps = 55`）下的直接验算（[test_phase2_frontier.py](file:///home/marcelo-group/Desktop/hilbert-polya-lab/src/tests/test_phase2_frontier.py) `test_05`）：
- **$\chi_5$（奇）：** $\varepsilon(\chi_5) = e^{0.176208\pi i}$，$|\varepsilon|-1 = 1.02\times 10^{-56}$，函数方程相对误差 $7.91\times 10^{-56}$，实轴虚部相对残差 $5.75\times 10^{-56}$，$A_{\chi_5}(0) = 1.3786425$，$B_{\chi_5}(0) = +0.1250853 \neq 0$；
- **$\chi_7$（偶）：** $\varepsilon(\chi_7) = e^{-0.146494\pi i}$，$|\varepsilon|-1 = 2.04\times 10^{-56}$，函数方程相对误差 $1.02\times 10^{-55}$，实轴虚部相对残差 $6.16\times 10^{-56}$，$A_{\chi_7}(0) = 1.4107699$，$B_{\chi_7}(0) = -0.1045633 \neq 0$。

### 2.2 `PrimitiveDirichletLZerosOnLine` 与严格手征 Hermite–Biehler 正性
在 `grh-lean` 的 `PrimitiveDirichletLZerosOnLine` 下，$\Lambda(s, \chi)$ 的全部非平凡零点均位于临界线 $\operatorname{Re}(s) = \tfrac{1}{2}$，即 $A_\chi(z)$ 的全部零点 $\{\gamma_n(\chi)\}$ 均位于实轴 $\mathbb{R}$ 上（不再正负成对！）。由于 $A_\chi(z)$ 为亏格 1 的实整函数且属 Laguerre–Pólya 类（Lagarias 2006），Hadamard 乘积给出对 $\operatorname{Im} z > 0$ 严格成立：
$$\operatorname{Im}\!\left(\frac{B_\chi(z)}{A_\chi(z)}\right) = -\operatorname{Im}\!\left(\frac{A'_\chi(z)}{A_\chi(z)}\right) = \operatorname{Im}(z)\sum_{\gamma \in \mathcal{Z}(A_\chi)}\frac{1}{|z - \gamma|^2} > 0 \qquad (\forall\,\operatorname{Im} z > 0),$$
于是
$$|E_\chi(z)|^2 - |E_\chi^\#(z)|^2 = 4|A_\chi(z)|^2\operatorname{Im}\!\left(\frac{B_\chi(z)}{A_\chi(z)}\right) > 0 \qquad (\forall\,\operatorname{Im} z > 0)$$
（见 [fig6](file:///home/marcelo-group/Desktop/hilbert-polya-lab/results/figures/fig6_chiral_dirichlet_gue_spectrum.png)a）。对任意有限实根乘积，该严格 Hermite–Biehler 不等式及边界等模性已作为通用定理在 [HermiteBiehlerPositivity.lean](file:///home/marcelo-group/Desktop/hilbert-polya-lab/lean/HilbertPolya/HermiteBiehlerPositivity.lean) 中机械证毕（`neg_logDeriv_im_pos`, `hermiteBiehler_strict_pos`, `hermiteBiehler_boundary_eq`）。

---

## 3. 含 $B_\chi(0)\neq 0$ 秩一修正的广义手征紧自伴预解算符 $R_0(\chi)$

在 [Step 2](file:///home/marcelo-group/Desktop/hilbert-polya-lab/docs/background_notes/05_canonical_hamiltonian_foundations.md) 中针对 $\zeta(s)$ 推导 $R_0 = M_{\pi/2}^{-1}$ 矩阵元时，我们曾利用了 $B_{\mathrm{Lag}}(0) = 0$ 这一对称简化条件。**但在时间反演破缺的手征空间 $\mathcal{B}(E_\chi)$ 中，$B_\chi(0) \neq 0$**！若直接套用无修正公式，虽仍保持代数厄米性（`chiralResolventBase_hermitian`，实测 $\sim 10^{-72}$），却等价于减去一条不属于空间 $\mathcal{B}(E_\chi)$ 的矢量 $v_j = A_\chi(w_j)/w_j$ 上的无界秩一外积（`chiralResolventMatrix_sub_base_eq`），从而破坏 $\mathcal{R}_{jk} = \langle R_0 K(\cdot, w_k), K(\cdot, w_j)\rangle$ 并注入巨幅“谱污染”（spectral pollution）伪本征值（在 `u_max=22, n_pos=12` 实测未修正 $|\lambda_{\max}|$ 飙升至 $\chi_5:\,9.48\times 10^{15}$、$\chi_7:\,5.98\times 10^{13}$，而加回 $B_\chi(0)$ 秩一修正后 $|\lambda_{\max}| < 1$）。下面从第一性原理导出精确且普适的手征预解矩阵元：

### 定理 2（一般手征 de Branges 紧预解算符矩阵元，已在 Lean 4 机械验证）
设 $A_\chi(0) \neq 0$。在 $\mathcal{B}(E_\chi)$ 中，自伴扩张 $M_{\pi/2}$ 满足 $f \in D(M_{\pi/2}), M_{\pi/2} f = g \iff z f(z) - g(z) = c A_\chi(z)$。由再生核定义，对任意 $w \in \mathbb{C}\setminus\{0\}$：
$$(z - \bar{w})K_\chi(z, w) = \frac{B_\chi(z)A_\chi(\bar{w}) - A_\chi(z)B_\chi(\bar{w})}{\pi}, \qquad z K_\chi(z, 0) = \frac{B_\chi(z)A_\chi(0) - A_\chi(z)B_\chi(0)}{\pi}.$$
从第二式解出 $B_\chi(z) = \frac{\pi z K_\chi(z, 0) + B_\chi(0)A_\chi(z)}{A_\chi(0)}$ 代入第一式消去非 $L^2$ 项 $B_\chi(z)$，立得：
$$u_w(z) := K_\chi(z, w) - \frac{A_\chi(\bar{w})}{A_\chi(0)} K_\chi(z, 0) \in D(M_{\pi/2}), \qquad \bigl(M_{\pi/2} u_w\bigr)(z) = \bar{w}\,K_\chi(z, w).$$
两边作用 $R_0(\chi) := M_{\pi/2}^{-1}$ 并与 $K_\chi(\cdot, w_j)$ 作内积，代入 $K_\chi(w_j, 0) = \frac{B_\chi(w_j)A_\chi(0) - A_\chi(w_j)B_\chi(0)}{\pi w_j}$，得到**带秩一修正的精确手征预解矩阵**：
$$\mathcal{R}_{jk}(\chi) = \langle R_0(\chi)K_\chi(\cdot, w_k), K_\chi(\cdot, w_j)\rangle_{\mathcal{B}(E_\chi)} = \frac{\bar{w}_k B_\chi(w_j)\overline{A_\chi(w_k)} - w_j A_\chi(w_j)\overline{B_\chi(w_k)}}{\pi w_j \bar{w}_k (w_j - \bar{w}_k)} + \frac{B_\chi(0)}{\pi A_\chi(0)}\frac{A_\chi(w_j)\overline{A_\chi(w_k)}}{w_j \bar{w}_k}.$$

注意到最后一项正比于 $B_\chi(0)/A_\chi(0)$ 的**厄米秩一修正项**——在 Lean 4 模块 [HermiteBiehlerPositivity.lean](file:///home/marcelo-group/Desktop/hilbert-polya-lab/lean/HilbertPolya/HermiteBiehlerPositivity.lean) 中，定理 `chiralResolventMatrix_eq_kernel_diff` 与 `chiralResolventMatrix_hermitian` 已经零 `sorry` 严格证明了该算符分解恒等式及对任意 $B_0 \neq 0$ 的**精确厄米对称性** $\overline{\mathcal{R}_{kj}} = \mathcal{R}_{jk}$，而 `chiralResolventBase_hermitian` 与 `chiralResolventMatrix_sub_base_eq` 进一步证出省去 $B_0$ 项的基底矩阵虽仍厄米却与真预解相差一个非紧秩一外积（`reproKernel_polyOfRoots_diag_eq`、`reproKernel_polyOfRoots_diag_pos` 与 `cauchy_kernel_gram_nonneg` 则分别证出多项式再生核对角元及上半平面 Cauchy 核 Gram 矩阵的正定/半正定性）。

### 纯 Euler 乘积半平面（$\operatorname{Re} s = 1.5 > 1$）对非对称零点谱的零拟合重构
在 $\operatorname{Im} w_j = \eta = 1.0 > \tfrac{1}{2}$ 上取 $N = 36$ 个对称横坐标节点 $w_j = u_j + i$（对应 $s_j = \tfrac{1}{2} - iw_j = \mathbf{1.5 - iu_j}$，**全部严格位于 Dirichlet 级数与素数 Euler 乘积 $\prod_p (1 - \chi(p)p^{-s})^{-1}$ 绝对收敛半平面 $\operatorname{Re} s > 1$ 内部**，利用实整性 $A_\chi(\bar{w}_k) = \overline{A_\chi(w_k)}$ 全程完全不查询临界线），在 `mp.dps = 100` 下对角化广义厄米特征系统 $\mathcal{R}(\chi)c = \lambda \mathcal{G}(\chi)c$ 并与 `mpmath.findroot` 精修的临界线参考根比对（[fig6](file:///home/marcelo-group/Desktop/hilbert-polya-lab/results/figures/fig6_chiral_dirichlet_gue_spectrum.png)b，`test_06`）：

| 特征与指标 | $\mathcal{G}$ 最小本征值 | 厄米误差 | 正零点前 3 支（精确 / `mpmath` 相对误差） | 负零点前 3 支（精确 / `mpmath` 相对误差） |
| :--- | :---: | :---: | :--- | :--- |
| **$\chi_5 \bmod 5$（奇）** | $1.35\times 10^{-32} > 0$ | $4.77\times 10^{-103}$ | $+4.1329037,\; +9.4429311,\; +11.2828964$（$1.43\times 10^{-32},\, 6.84\times 10^{-29},\, 2.56\times 10^{-27}$） | $-6.1835782,\; -8.4572292,\; -12.6749464$（$3.39\times 10^{-31},\, 1.03\times 10^{-29},\, 1.53\times 10^{-26}$） |
| **$\chi_7 \bmod 7$（偶）** | $1.21\times 10^{-29} > 0$ | $1.49\times 10^{-102}$ | $+6.2012300,\; +7.9274309,\; +11.0104449$（$1.17\times 10^{-27},\, 2.17\times 10^{-26},\, 1.69\times 10^{-24}$） | $-4.3564016,\; -8.7855547,\; -10.7361200$（$3.07\times 10^{-29},\, 6.30\times 10^{-26},\, 3.80\times 10^{-24}$） |

可以看到，对于 $\chi_5$，最低正零点为 $+4.1329$ 而最低负零点为 $-6.1836$（不对称劈裂超过 $2.05$）；对于 $\chi_7$，最低正零点为 $+6.2012$ 而最低负零点为 $-4.3564$。仅仅依靠在 Euler 乘积区 $\operatorname{Re} s = 1.5$ 的采样，单个紧自伴预解算符 $R_0(\chi)$ 便同步将两条非对称正负零点谱的前 5 支恢复至 **`mpmath` 相对误差 $1.4\times 10^{-32}\text{–}7.4\times 10^{-20}$**（前 8 支全部 $< 1.1\times 10^{-12} \ll 10^{-10}$；见 [fig6](file:///home/marcelo-group/Desktop/hilbert-polya-lab/results/figures/fig6_chiral_dirichlet_gue_spectrum.png)b）。若如 `diagnose_omitted_b0_pollution` 所示省去 $B_\chi(0)$ 秩一修正，则尽管未修正矩阵仍厄米至 $\sim 10^{-72}$，却立即产生高达 $9.48\times 10^{15}$（$\chi_5$）与 $5.98\times 10^{13}$（$\chi_7$）的虚假谱污染极点！

---

## 4. 算术 Aharonov–Bohm 磁通：手征 Weil / Gutzwiller 周期轨道迹对偶

为了揭示时间反演破缺在素数轨道网络中的物理图像，我们对全部非对称临界线零点 $\{\gamma_n^+(\chi)\} \cup \{\gamma_n^-(\chi)\}$ 施加复指数高斯窗迹变换（对本原非主特征 $\chi \neq 1$，$\Lambda(s,\chi)$ 为整函数，**无极点贡献**）：
$$T_\chi(\tau) := -\sqrt{2\pi}\,\sigma_\tau\left[\sum_{\gamma} e^{+i\gamma\tau - \frac{1}{2}\sigma_\tau^2\gamma^2} - W_{\mathrm{arch},\chi}(\tau)\right],$$
其中阿基米德光滑背景项为纯实偶函数：
$$W_{\mathrm{arch},\chi}(\tau) = \frac{1}{\pi}\int_0^\infty \left[\ln\frac{q}{\pi} + \operatorname{Re}\psi\!\left(\frac{\tfrac{1}{2} + \mathfrak{a} + iE}{2}\right)\right]\cos(E\tau)\,e^{-\frac{1}{2}\sigma_\tau^2 E^2}\,dE.$$
将对数导数围道移回 $\operatorname{Re}(1-s) > 1$（对应 $\tau > 0$），手征 Weil 显式公式给出复磁通调制的 Gutzwiller 周期轨道和：
$$T_\chi(\tau) = \sum_{\substack{p \nmid q \\ m \ge 1}} \overline{\chi(p^m)}\,\frac{\ln p}{p^{m/2}}\,e^{-\frac{(\tau - m\ln p)^2}{2\sigma_\tau^2}} + \sum_{\substack{p \nmid q \\ m \ge 1}} \chi(p^m)\,\frac{\ln p}{p^{m/2}}\,e^{-\frac{(\tau + m\ln p)^2}{2\sigma_\tau^2}}.$$

在 [fig6](file:///home/marcelo-group/Desktop/hilbert-polya-lab/results/figures/fig6_chiral_dirichlet_gue_spectrum.png)c–d 中（$|\gamma| \le 170$，$\sigma_\tau = 0.032$），我们可以清晰读出两大时间反演破缺的手征磁通轨道特征（另注：对 $|\gamma|\le 170$ 的有限高度辐角原理计数也核验了零漏根——$\chi_5$ 共 $106+106=212$ 支、$\chi_7$ 共 $114+115=229$ 支——且相邻能级比满足强能级排斥 $\langle r\rangle \approx 0.65 > 0.531$；而渐近 GUE 间距分布本身是熟知解析性质，未在图 6 中绘制）：
1. **非零虚部磁通信号 $\operatorname{Im} T_\chi(\tau) \neq 0$：** 因为 $\gamma_n^+ \neq -\gamma_n^-$，$\sum_\gamma \sin(\gamma\tau)e^{-\sigma^2\gamma^2/2}$ 不再抵消，直接激发出正比于 $\operatorname{Im}[\overline{\chi(p^m)}] = \sin(m\theta_p)$ 的虚部周期轨道干涉峰（例如 $\chi_5$ 在 $\tau = \ln 2$ 处实部为零、呈现纯负虚峰 $-i\frac{\ln 2}{\sqrt{2}} \approx -0.4901\,i$；$\chi_7$ 在 $\tau = \ln 3$ 处呈现 $\mathbb{Z}/3\mathbb{Z}$ 磁通峰 $e^{-2\pi i/3}\frac{\ln 3}{\sqrt{3}}$），在加密零点搜索步长（`step = 0.06`）后复平面均方根吻合误差分别仅为 **`3.56\times 10^{-6}`（$\chi_5$）** 与 **`5.92\times 10^{-6}`（$\chi_7$）**。
2. **分歧素导子 $p = q$ 处周期轨道精确消光：** 当 $\tau = \ln q$（$\chi_5$ 对应 $\tau = \ln 5 \approx 1.6094$，$\chi_7$ 对应 $\tau = \ln 7 \approx 1.9459$）时，因为 $\chi(q) = 0$，对应的素数周期轨道被磁通拓扑阻塞而彻底熄灭（$|T_\chi(\ln q)| < 5\times 10^{-4}$）。

---

## 5. 双引擎形式化边界总结（Track L 覆盖范围）

| 模块 / 方法 | 已验证命题内容 | 验证等级 |
| :--- | :--- | :--- |
| [Statements.lean](file:///home/marcelo-group/Desktop/hilbert-polya-lab/lean/HilbertPolya/Statements.lean) | 与 `grh-lean` 一致的 `RiemannZetaZerosOnLine`、`DirichletLZerosOnLine`、`PrimitiveDirichletLZerosOnLine` 契约防火墙 | Lean 4 `v4.35.0` 类型检查 |
| [HermiteBiehlerPositivity.lean](file:///home/marcelo-group/Desktop/hilbert-polya-lab/lean/HilbertPolya/HermiteBiehlerPositivity.lean) | 实零点有限积的 Laguerre 对数导数正性、严格 Hermite–Biehler 不等式、带 $B_0\neq 0$ 秩一修正的手征预解矩阵恒等式与精确厄米性（含基底 `chiralResolventBase_hermitian` 及 `chiralResolventMatrix_sub_base_eq` 秩一差）、多项式再生核对角正性与 Cauchy-Gram 矩阵半正定性 | Lean 4 **零 `sorry`**，仅标准三公理 |
| [dirichlet_gue_operator.py](file:///home/marcelo-group/Desktop/hilbert-polya-lab/src/core/dirichlet_gue_operator.py) | $\chi_5, \chi_7$ 完备函数方程（含 $s=1,0$ digamma/反射去奇处理）、$\varepsilon(\chi)^{-1/2}$ 实整性、$\operatorname{Re} s = 1.5$ 紧预解谱重构非对称零点至 $10^{-32}\text{–}10^{-12}$、省去 $B_0$ 谱污染诊断、复磁通 Weil 迹 | `mpmath`（`dps = 100`）+ `unittest` 全绿 |
| **开放推广方向** | 将有限根乘积推广到整函数 Hadamard 无穷乘积在 Lean 4 中的解析形式化；以及构筑 $\chi$-扭转 Suzuki Hankel 算符 $H_{\omega,\chi,a}$（此时核变为复厄米而非实对称，对应手征一阶 Dirac 规范场势 $A_\chi(a)$） | 开放研究课题 |
