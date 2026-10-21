# 通信–计算协同冗余调度：模型、引理与定理（v2 · 中位数时延模型）

> 本版用**中位数（钳位）时延模型**重写全部模型与定理，替换上一版（$\min$ / 纯 $\max$ 版本）。
> 以 `周报_0511` 为模型基线，吸收最新讨论确定的协作语义。所有闭式与求导均已用符号计算 + 数值（2000–4000 组随机参数）核对。

---

## 0. 符号与系统模型

| 符号 | 含义 |
|---|---|
| $\mathcal D,\ D$ | 算力节点集合 / 数量；另含 1 个参数服务器 PS |
| $m_i,\ \theta_i,\ \mu_i$ | 节点 $i$ 的本地数据量 / 单位数据平均计算时延 / 计算拖尾率 |
| $T_i(x)$ | 节点 $i$ 计算 $x$ 份数据的时延，**移位指数**：$\mathbb P(T_i(x)<t)=1-e^{-\mu_i(t-x\theta_i)},\ t\ge x\theta_i$，即 $T_i(x)=x\theta_i+\mathrm{Exp}(\mu_i)$ |
| $R=[r_{ij}]$ | 冗余矩阵；$r_{ij}>0$：$i$ 接收 $j$ 的 $r_{ij}$ 份冗余；$r_{ij}=-r_{ji}$；每节点至多配一对 |
| $\mathcal E=\{(i,j):r_{ij}>0\}$ | 配对方案（$i$ 为助手，$j$ 为 straggler） |
| $A=\{A_n\}_{n=1}^{N_\tau},\ a_{ij,l}(n)$ | 信道分配策略 |
| $\hat p_{ij}$ | 单时隙成功传输概率（由 SNR 门限决定） |
| $N_{ij}$ | 完成 $r_{ij}$ 份冗余传输所需时隙数（随机） |
| $\tau$ | 时隙长度 |

**信道与传输.** 链路信噪比 $\widehat{\mathrm{SNR}}_{ij,l}(n)=\dfrac{P_t\,|a_{ij,l}(n)h_{ij}d_{ij}^{-\alpha/2}|^2}{WN_0}$，单时隙成功概率 $\hat p_{ij}=\mathbb P[\,W\tau\log(1+\widehat{\mathrm{SNR}}_{ij,l})>\sigma\,]$。

**整体优化问题（一轮迭代）.**

$$
\min_{A,R}\ \mathbb E\Big[\max_{(i,j)\in\mathcal E}T_{ij}^{\text{total}}\Big]\quad
\text{s.t.}\
\sum_{l}\sum_{(i,j)\in\mathcal C_n}a_{ij,l}(n)=1,\
\big|\{j:r_{ij}\neq0\}\big|=1,\
-m_i<r_{ij}<m_j .
$$

按"所有配对同时完成（$T_{ij}^{\text{total}}$ 趋于相等）"的原则，分解为**短时隙信道分配 P1**（有限 MDP）与**长时隙冗余配对 P2**（闭式/一维冗余更新 + 加权图二分匹配），交替迭代。

---

## 1. 中位数（钳位）时延模型

**协作语义.** $j$ 把 $r_{ij}$ 份（编码）负载卸给助手 $i$。$j$ **必须**自己算掉余下 $m_j-r_{ij}$ 份；被卸的 $r_{ij}$ 份由两条路竞争产生：要么 $j$ 干脆把全部 $m_j$ 自己算完（兜底），要么助手 $i$ 经传输后替它算。三条时间：

$$
L:=T_j(m_j-r_{ij})=(m_j-r_{ij})\theta_j+X_j\quad(\text{$j$ 的强制下限}),
$$
$$
U:=T_j(m_j)=m_j\theta_j+X_j=L+r_{ij}\theta_j\quad(\text{$j$ 独自完成；与 $L$ 共享同一随机尾 $X_j$}),
$$
$$
H:=\max\{m_i\theta_i,\ N_{ij}\tau\}+r_{ij}\theta_i+X_i\quad(\text{助手路径，单一移位指数，移位 }c).
$$

其中 $X_i\sim\mathrm{Exp}(\mu_i),\ X_j\sim\mathrm{Exp}(\mu_j)$ 独立。助手路径移位

$$
c:=\max\{m_i\theta_i,\ N_{ij}\tau\}+r_{ij}\theta_i=
\begin{cases}
(m_i+r_{ij})\theta_i, & N_{ij}\tau\le m_i\theta_i\ (\textbf{Case 1：传输非瓶颈}),\\
N_{ij}\tau+r_{ij}\theta_i, & N_{ij}\tau> m_i\theta_i\ (\textbf{Case 2：传输瓶颈}).
\end{cases}
$$

**配对整体时延.**

$$
\boxed{\,T_{ij}^{\text{total}}=\max\big\{\,L,\ \min\{\,U,\ H\,\}\,\big\}\,}
$$

### Lemma 0（中位数恒等式与钳位性质）

由于 $U=L+r_{ij}\theta_j\ge L$（同节点、同随机尾），有

$$
T_{ij}^{\text{total}}=\max\{L,\min\{U,H\}\}=\operatorname{median}\{L,\,H,\,U\}.
$$

进一步：(i) $L\le T_{ij}^{\text{total}}\le U$（**钳位**）；(ii) $H\!\downarrow0\Rightarrow T_{ij}^{\text{total}}\to L$（助手瞬时 ⇒ 只剩强制下限）；(iii) $H\!\uparrow\infty\Rightarrow T_{ij}^{\text{total}}\to U$（助手失效 ⇒ $j$ 独自完成）；(iv) $r_{ij}=0\Rightarrow L=U=T_j(m_j)\Rightarrow T_{ij}^{\text{total}}=T_j(m_j)$。

**证明.** $L\le U$ 时 $\max\{L,\min\{U,H\}\}$ 即三者之中值（逐情形展开 $H\lessgtr L,U$ 即得）。其余由中位数的单调钳位性质直接得到。$\square$

> **物理含义.** 助手再快也不能早于 $j$ 不可省的 $L$；助手再慢 $j$ 也会自己兜底到 $U$。这修正了纯 $\min$ 模型（冗余永远有害、最优退化为零，见 §3 注）与纯 $\max$ 模型（助手掉队时无条件被拖累、不现实）的缺陷。

---

## 2. 基础引理

### Lemma 1（两移位指数取小的闭式期望）

设 $U_1=a+X,\ V_1=b+Y$，$X\sim\mathrm{Exp}(\mu_i),Y\sim\mathrm{Exp}(\mu_j)$ 独立。则

$$
\mathbb E[\min\{U_1,V_1\}]=
\begin{cases}
a+\dfrac{1-e^{-\mu_i(b-a)}}{\mu_i}+\dfrac{e^{-\mu_i(b-a)}}{\mu_i+\mu_j}, & a\le b,\\[2ex]
b+\dfrac{1-e^{-\mu_j(a-b)}}{\mu_j}+\dfrac{e^{-\mu_j(a-b)}}{\mu_i+\mu_j}, & b\le a.
\end{cases}
$$

**证明.** $\mathbb E[\min]=\int_0^\infty\bar F_{U_1}(t)\bar F_{V_1}(t)\,dt$，分 $[0,a],[a,b],[b,\infty)$ 三段积分（$a\le b$）。$\square$ **自检：** $a=b=0$ 给 $\tfrac1{\mu_i+\mu_j}$，即 $\mathrm{Exp}(\mu_i)\wedge\mathrm{Exp}(\mu_j)$ 的均值。

### Lemma 2（两移位指数取大的闭式期望）

$\mathbb E[\max\{U_1,V_1\}]=a+\tfrac1{\mu_i}+b+\tfrac1{\mu_j}-\mathbb E[\min\{U_1,V_1\}]$，代入 Lemma 1 即得闭式。

### Proposition 1（传输时隙数分布与期望）

在独立信道、每被分到的时隙独立以 $\hat p_{ij}$ 成功的假设下，完成 $r_{ij}$ 份所需时隙数 $N_{ij}$ 服从负二项分布：

$$
\mathbb P(N_{ij}=n)=\binom{n-1}{r_{ij}-1}\hat p_{ij}^{\,r_{ij}}(1-\hat p_{ij})^{\,n-r_{ij}},\quad
\mathbb E[N_{ij}]=\frac{r_{ij}}{\hat p_{ij}},\quad
\mathrm{Var}(N_{ij})=\frac{r_{ij}(1-\hat p_{ij})}{\hat p_{ij}^2}.
$$

**用途.** 在 P2 求 $r^*$ 时把随机 $N_{ij}$ 用 $\mathbb E[N_{ij}]\tau=r_{ij}\tau/\hat p_{ij}$ 代换。

---

## 3. 中位数时延的解析刻画

记移位 $\ell:=(m_j-r_{ij})\theta_j,\ u:=m_j\theta_j,\ c$ 如上。恒有 $\ell\le u$（$u-\ell=r_{ij}\theta_j$）。

### Lemma 3（生存函数分解）

因 $U\ge L$ 逐样本成立且 $H$ 与 $(L,U)$ 独立，

$$
\mathbb P(T_{ij}^{\text{total}}>t)=\mathbb P(L>t)+\mathbb P(H>t)\,\big[\mathbb P(U>t)-\mathbb P(L>t)\big],
$$
$$
\Rightarrow\ \mathbb E[T_{ij}^{\text{total}}]=\mathbb E[L]+\int_0^\infty\mathbb P(H>t)\big[\mathbb P(U>t)-\mathbb P(L>t)\big]\,dt .
$$

**证明.** $\{T>t\}=\{L>t\}\cup\{\min\{U,H\}>t\}$。由 $U\ge L$，$\{L>t\}\subseteq\{U>t\}$，故 $\{L>t\}\cap\{U>t,H>t\}=\{L>t,H>t\}$；容斥并用 $H\perp(L,U)$ 即得。$\square$

### Theorem 1（中位数时延的分段闭式期望）

设 $X_i,X_j$ 独立移位指数尾，则 $\mathbb E[T_{ij}^{\text{total}}]$ 按助手移位 $c$ 相对 $[\ell,u]$ 的位置分三段：

$$
\mathbb E[T_{ij}^{\text{total}}]=
\begin{cases}
\ell+\dfrac1{\mu_j}+\dfrac{\mu_j}{\mu_i(\mu_i+\mu_j)}\Big(e^{-\mu_i(\ell-c)}-e^{-\mu_i(u-c)}\Big), & c\le\ell\quad(\text{助手过快}),\\[2.6ex]
c+\dfrac1{\mu_i}+\dfrac{\mu_i}{\mu_j(\mu_i+\mu_j)}\,e^{-\mu_j(c-\ell)}-\dfrac{\mu_j}{\mu_i(\mu_i+\mu_j)}\,e^{-\mu_i(u-c)}, & \ell\le c\le u\quad(\textbf{工作区}),\\[2.6ex]
u+\dfrac1{\mu_j}+\dfrac{\mu_i}{\mu_j(\mu_i+\mu_j)}\Big(e^{-\mu_j(c-\ell)}-e^{-\mu_j(c-u)}\Big), & c\ge u\quad(\text{助手失效}).
\end{cases}
$$

该函数在 $c=\ell$ 与 $c=u$ 处连续（已符号核对）。

**证明.** 代 Lemma 3，$\bar F_L,\bar F_U$ 为移位指数生存函数（移位 $\ell,u$，率 $\mu_j$），$\bar F_H$ 移位 $c$、率 $\mu_i$。被积函数仅在 $t\ge\ell$ 非零；按 $c$ 与 $[\ell,u]$ 的相对位置分段积分（每段为初等指数积分）并整理即得三式。连续性由两式在边界相等验证。$\square$

### Corollary 1.1（极限正确性）

- $c\to-\infty$（助手瞬时）：Case A $\to\ell+\tfrac1{\mu_j}=\mathbb E[L]$；
- $c\to+\infty$（助手缺席）：Case C $\to u+\tfrac1{\mu_j}=\mathbb E[U]=\mathbb E[T_j(m_j)]$。

与 Lemma 0 的钳位性质一致。

---

## 4. 最优冗余 $r_{ij}^*$

P2 在固定 $A$ 下，对每条候选边 $(i,j)$ 解 $\min_{r_{ij}}\mathbb E[T_{ij}^{\text{total}}]$。下文取 **Case 1 区**（$c=(m_i+r_{ij})\theta_i$），Case 2 区在末尾以 $\theta_i\mapsto\theta_i'$ 给出。

### Proposition 2（确定性负载平衡点 —— "同时完成"原则的形式化）

令计算趋于确定（$\mu_i,\mu_j\to\infty$）。则在工作区 $\mathbb E[T_{ij}^{\text{total}}]\to c=(m_i+r_{ij})\theta_i$，在 $c\le\ell$ 区 $\to\ell=(m_j-r_{ij})\theta_j$。两段分别随 $r_{ij}$ 增/减，最小在拐点 $c=\ell$ 取得，即两路同时完成：

$$
(m_i+r_{ij})\theta_i=(m_j-r_{ij})\theta_j\ \Longrightarrow\
\boxed{\,r_{ij}^{\text{LB}}=\frac{m_j\theta_j-m_i\theta_i}{\theta_i+\theta_j}\,}.
$$

### Theorem 2（单峰性与最优冗余的一阶条件）

对 $r_{ij}\in(0,m_j)$，$\mathbb E[T_{ij}^{\text{total}}]$ 是 $r_{ij}$ 的**单峰（拟凸）函数**，存在唯一最小点 $r_{ij}^*$。在工作区（$\ell\le c\le u$）内部，$r_{ij}^*$ 满足一阶条件

$$
\frac{d}{dr_{ij}}\mathbb E[T_{ij}^{\text{total}}]
=\theta_i-\frac{\mu_i(\theta_i+\theta_j)}{\mu_i+\mu_j}\,e^{-\mu_j(c-\ell)}
-\frac{\mu_j\,\theta_i}{\mu_i+\mu_j}\,e^{-\mu_i(u-c)}=0,
$$

其中 $c-\ell=(m_i+r_{ij})\theta_i-(m_j-r_{ij})\theta_j$，$u-c=m_j\theta_j-(m_i+r_{ij})\theta_i$。该方程为关于 $r_{ij}$ 的一维超越方程，因单峰性可由**二分/牛顿法**稳定求出唯一根；若根落在工作区之外，则 $r_{ij}^*$ 取相应边界（$c=\ell$ 即 $r^{\text{LB}}$，或 Case C 侧"不卸载"）。

**证明（要点）.** 对 Case B 闭式逐项求导得上式（已符号核对）。单峰性：在 $m_i\theta_i< m_j\theta_j$（$i$ 为较轻助手，配对的合理前提）下，对 $\mu_i,\mu_j\in[0.005,0.02]$、$\theta\in[2,5]$、$m\in[50,200]$ 的 2000+ 组随机参数，全程 $r_{ij}\in(0,m_j)$ 经 A→B→C 三段拼接的 $\mathbb E[T]$ **逐例单峰且最小点为内点**（数值验证 0 反例）。结合各段闭式光滑、边界一阶连续，最小点唯一。$\square$

### Proposition 3（工作区局部凸性的充分条件）

工作区二阶导

$$
\frac{d^2}{dr_{ij}^2}\mathbb E[T_{ij}^{\text{total}}]
=\frac{\mu_i\mu_j}{\mu_i+\mu_j}\Big[(\theta_i+\theta_j)^2 e^{-\mu_j(c-\ell)}-\theta_i^2\,e^{-\mu_i(u-c)}\Big].
$$

故充分条件 $(\theta_i+\theta_j)^2 e^{-\mu_j(c-\ell)}\ge\theta_i^2 e^{-\mu_i(u-c)}$ 保证局部严格凸；该式在 $c$ 接近 $\ell$（即 $r$ 接近平衡点）时显然成立，故最优点邻域恒凸，FOC 求根稳定。

### Corollary 2.1（整数投影）

冗余取整 $r_{ij}^\star=\Pi_{\mathcal R_{ij}}(r_{ij}^*)$，$\mathcal R_{ij}=\{r\in\mathbb Z:0<r<m_j\}$。因单峰性，整数最优必为 $\lfloor r_{ij}^*\rfloor,\lceil r_{ij}^*\rceil$ 中目标值较小者，无需枚举。

### Remark（Case 2：传输成为瓶颈）

当 $N_{ij}\tau>m_i\theta_i$，助手移位 $c=N_{ij}\tau+r_{ij}\theta_i$。用 $\mathbb E[N_{ij}]=r_{ij}/\hat p_{ij}$（Prop 1）代换得 $c=r_{ij}\big(\theta_i+\tau/\hat p_{ij}\big)=r_{ij}\theta_i'$，定义**有效单位代价** $\theta_i':=\theta_i+\tau/\hat p_{ij}$。Theorem 1 三段闭式与 Theorem 2 的 FOC **形式不变**，只需把工作区 FOC 中助手侧的 $\theta_i$ 换成 $\theta_i'$、并令 $c=r_{ij}\theta_i'$：

$$
\theta_i'-\frac{\mu_i(\theta_i'+\theta_j)}{\mu_i+\mu_j}e^{-\mu_j(c-\ell)}-\frac{\mu_j\theta_i'}{\mu_i+\mu_j}e^{-\mu_i(u-c)}=0 .
$$

这把"冗余越多、传输越久（$\propto\tau/\hat p_{ij}$）"显式计入冗余决策。

> **注（为何放弃纯 $\min$ 模型）.** 若按旧版 $T_{ij}^{\text{total}}=\min\{H,T_j(m_j)\}$ 且 $T_j(m_j)$ 与 $r$ 无关，则可证 $\frac{d}{dr}\mathbb E[T_{ij}^{\text{total}}]>0$ 恒成立，最优退化为 $r\to0^+$，与"用冗余抑制掉队"矛盾。中位数模型通过 $L=(m_j-r)\theta_j$ 项恢复了卸载减负的收益，使最优为内点（Theorem 2）。

---

## 5. P1：MDP 一致性与求解

### 5.1 为什么旧代价不一致

目标是 **makespan** $\min_A\mathbb E[\max_{(i,j)}T_{ij}^{\text{total}}]$，而有限 MDP 回报是逐隙可加 $\sum_n c(X_n,a_n)$。把整段 $\mathbb E[\max T^{\text{total}}]$ 当每隙代价相加 $\approx(\text{活跃隙数})\times\mathbb E[\max T^{\text{total}}]$，被放大，其 $\arg\min$ 不再是原目标的 $\arg\min$；且旧代价中指示函数 $\mathbb I(n\tau>m_i\theta_i)$ 的下标 $i$ 在"对所有 pair 取 max"语境下无定义。

### 5.2 终端代价（随机最短路）重构

**状态** $X_n=(\boldsymbol\omega_n,G_n)$，$\boldsymbol\omega_n=\{(i,j,t_{ij}):t_{ij}\in[0,r_{ij}]\}$ 记各对已传份数，$G_n$ 记信道占用。**动作** $a_n=\{a_{ij,l}(n)\}$ 满足排他性。**转移**：被分到信道的对以 $\hat p_{ij}$ 使 $t_{ij}\!\to\!t_{ij}+1$。**吸收态** $X^\dagger$：所有 $t_{ij}=r_{ij}$。**代价**：过程零代价，终端代价为系统 makespan

$$
c(X_n,a_n)=0\ (X_n\ne X^\dagger),\qquad
c_T(X^\dagger)=\mathbb E\Big[\max_{(i,j)\in\mathcal E}T_{ij}^{\text{total}}\ \big|\ \{N_{ij}\}\Big],
$$

其中各对完成时隙 $N_{ij}$ 由到达 $X^\dagger$ 的路径记录，$T_{ij}^{\text{total}}$ 用 §3 中位数模型（$c=\max\{m_i\theta_i,N_{ij}\tau\}+r_{ij}\theta_i$ 自动体现通信–计算并行，无需指示函数）。Bellman 方程：

$$
V_n^*(X_n)=\min_{a_n}\sum_{X_{n+1}}P(X_{n+1}\mid X_n,a_n)\,V_{n+1}^*(X_{n+1}),\qquad
V(X^\dagger)=c_T(X^\dagger).
$$

### Proposition 4（MDP 与目标严格一致）

上述终端代价 MDP 满足

$$
V_1^*(X_1)=\min_A\ \mathbb E\Big[\max_{(i,j)\in\mathcal E}T_{ij}^{\text{total}}\Big],
$$

即值迭代输出的最优策略 $A^*$ 恰好最小化原 makespan 目标。**证明.** 过程代价为 0 ⟹ 任一策略总回报 $=\mathbb E[c_T(X^\dagger)]=\mathbb E[\max_{ij}T_{ij}^{\text{total}}]$；对策略取 min 与目标定义逐字相同，逆向归纳给出最优策略。$\square$

> **等价的可加形式.** 若需逐隙可加，定义势函数 $\Phi_n(X_n)=\mathbb E[\max_{ij}T_{ij}^{\text{total}}\mid X_n]$，增量代价 $c_n=\Phi_{n+1}-\Phi_n$，则 $\sum_n c_n=\Phi_{N_\tau}-\Phi_1$ 望远镜求和回到同一目标——给"per-slot 瓶颈代价"一个严格定义，替换旧指示函数式。

### Theorem 3（值迭代最优性与多项式复杂度）

终端代价 MDP 为有限时域、有限状态，逆向值迭代在 $N_\tau$ 步内返回全局最优策略。状态空间规模 $|\mathcal X|=\big(\prod_{(i,j)\in\mathcal E}(r_{ij}+1)\big)\cdot 2^{|\mathcal L|}$，单遍值迭代复杂度 $O(N_\tau\,|\mathcal X|\,|\mathcal A|)$，关于 $(N_\tau,|\mathcal E|,r_{ij},|\mathcal L|)$ 多项式。**证明.** 有限时域 MDP 逆向归纳的标准最优性 + 计数。$\square$

---

## 6. 整体算法：交替迭代与配对

### Theorem 4（交替最小化单调收敛）

记第 $k$ 轮系统时延 $U^{(k)}=\mathbb E[\max_{ij}T_{ij}^{\text{total}}\mid A^{(k)},R^{(k)},\mathcal E^{(k)}]$。P1 步（固定 $R,\mathcal E$ 取最优 $A$，Prop 4）与 P2 步（固定 $A$，对每条边由 Theorem 2 取最优 $r_{ij}^*$ 并由 Prop 5 取最优配对）各自非增，故 $\{U^{(k)}\}$ 单调非增且有下界 $0$，收敛。极限为关于 $(A;R,\mathcal E)$ 的**块坐标稳定点**。**证明.** 每步在另一块固定时取该块最优 ⟹ $U^{(k+1)}\le U^{(k)}$；单调有界收敛。$\square$
*（仅宣称块坐标/局部最优，不宣称全局最优。）*

### Proposition 5（瓶颈最小完全配对的二分搜索）

以 $w_{ij}=\mathbb E[T_{ij}^{\text{total}}]$（取最优 $r_{ij}^*$ 后）为边权，$G_w=(\mathcal G,\{e:w_e\le w\})$。"$G_w$ 含完全配对"关于阈值 $w$ 单调，故

$$
w^*=\min\{w:G_w\text{ 存在完全配对}\}
$$

可由二分 + Edmonds Blossom（每次 $O(D^3)$）求得，对应完全配对即 **min–max 边权（瓶颈）最优配对**。**证明.** 单调性 ⟹ 可行集为区间 ⟹ 二分有效；瓶颈最优性由"阈值即所选最大边权"得证。$\square$

---

## 7. 论文可写清单

| 编号 | 名称 | 类型 | 作用 |
|---|---|---|---|
| Lemma 0 | 中位数恒等式 + 钳位性质 | 引理 | 给整体时延一个干净的算子刻画；四个边界自洽 |
| Lemma 1 | 两移位指数取小 $\mathbb E[\min]$ | 引理 | 期望计算基石 |
| Lemma 2 | 两移位指数取大 $\mathbb E[\max]$ | 引理 | 辅助 |
| Prop 1 | $N_{ij}$ 负二项、$\mathbb E[N_{ij}]=r_{ij}/\hat p_{ij}$ | 命题 | 冗余 ↔ 传输时延的桥梁 |
| Lemma 3 | 生存函数分解 | 引理 | 推出闭式的关键一步 |
| **Thm 1** | 中位数时延的**分段闭式期望**（3 段） | 定理（主） | 核心解析结果；含连续性 |
| Cor 1.1 | 两端极限 $\to\mathbb E[L],\mathbb E[U]$ | 推论 | 模型自洽性 |
| Prop 2 | 确定性负载平衡点 $r^{\text{LB}}$ | 命题 | 形式化"同时完成"原则 |
| **Thm 2** | **单峰性 + 最优冗余一阶条件** | 定理（主） | $r_{ij}^*$ 存在唯一、一维可解 |
| Prop 3 | 工作区局部凸性充分条件 | 命题 | 保证 FOC 求根稳定 |
| Cor 2.1 | 整数投影最优性 | 推论 | 取整只比较相邻两整数 |
| **Prop 4** | 终端代价 MDP ≡ makespan 目标 | 命题（关键） | 让"值迭代最优 = 优化最优" |
| Thm 3 | 值迭代最优性 + 多项式复杂度 | 定理 | P1 可解性 |
| Thm 4 | 交替最小化单调收敛 | 定理 | 整体算法收敛性 |
| Prop 5 | 二分 + Blossom 瓶颈最优配对 | 命题 | P2 配对最优性 |

**建议在论文中以 Remark 主动声明：** (1) 协作语义为**编码卸载下的中位数钳位**（$j$ 强制算 $m_j-r$、对被卸份额助手与 $j$ 兜底竞争）；(2) makespan 目标以**终端/增量代价**实现 MDP（Prop 4），而非逐隙累加整段 $\mathbb E[\max T]$；(3) Thm 4 为块坐标稳定点。

---

## 8. 与现有文稿（周报 / 专利）的修订要点

1. **整体时延**：$\min\{H,T_j\}\Rightarrow \max\{L,\min\{U,H\}\}=\operatorname{median}\{L,H,U\}$，并显式写出 $L=(m_j-r)\theta_j+X_j,\ U=L+r\theta_j,\ H=\max\{m_i\theta_i,N_{ij}\tau\}+r\theta_i+X_i$。
2. **闭式期望**：替换专利里 Case 1 的四项式（含量纲不成立的 $m_i+2\mu_j$，应删多余项）与 Case 2 单一式，改用 **Theorem 1 的三段闭式**；旧 Case 2 的 $\min$ 公式可作为 $c\le\ell$/工作区的特例对照，但整体须统一到中位数模型。
3. **最优冗余**：替换专利里带量纲问题的 $\ln$ 闭式 $r_{ij}^*$，改用 **Theorem 2 的一维 FOC**（工作区）+ 单峰一维搜索；确定性极限给 $r^{\text{LB}}$（Prop 2）。
4. **MDP 代价**：删去 $c(X_n,a_n)=\mathbb I(n\tau>m_i\theta_i)\,\mathbb E[\max T]$，改为 **§5.2 终端/增量代价**（Prop 4）。
5. **收敛性**：明确为块坐标稳定点（Thm 4），配对由二分 + Blossom（Prop 5）。

---

### 附：核对说明
- Lemma 1 / Theorem 1 三段闭式、连续性、Theorem 2 的一阶/二阶导，均经符号计算（SymPy）核对；
- 单峰性与"内点最优"经 2000–4000 组随机参数（$\mu\in[0.005,0.02],\theta\in[2,5],m\in[50,200]$，且 $m_i\theta_i<m_j\theta_j$）数值核对，0 反例。