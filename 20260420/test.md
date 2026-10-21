好，现在理解清楚了。结合图片2的时序：

- 节点 $i$：并行计算 $m_i\theta_i$，传输完成后追加计算冗余数据，耗时 $T_i^{\text{red}}$（服从移位指数分布，均值为 $r_{ij}\theta_i$ 的随机变量）
- 节点 $j$：独立计算全部 $m_j$ 份数据，耗时 $T_j$
- 配对 $(i,j)$ 的总时延取两者较小值：先完成者即为有效结果

所以整体时延为：

$$T_{ij}^{\text{total}} = \min\left\{\max\{N_{ij}\tau,\ m_i\theta_i\} + T_i^{\text{red}},\ T_j\right\}$$

---

### 3. 问题分解

整体优化涉及信道分配策略 $\boldsymbol{A}$ 与数据冗余矩阵 $\boldsymbol{R}$ 的联合优化，属于混合整数随机优化问题。$\boldsymbol{A}$ 作用于短时隙粒度的信道调度，$\boldsymbol{R}$ 决定长时隙粒度的冗余配对方案，两者耦合但尺度不同，故分解为两个子问题交替迭代：

**P1（短时隙信道分配）**：固定 $\boldsymbol{R}$ 与 $\mathcal{E}$，求最优信道分配策略 $\boldsymbol{A}^*$：

$$\mathcal{P}1:\ U(\boldsymbol{R}) = \min_{\boldsymbol{A}}\ \mathbb{E}\left[\max_{(i,j)\in\mathcal{E}} T_{ij}^{\text{total}}\right]$$

由于新目标函数引入了计算-通信并行结构，传输时延与计算时延的耦合关系发生变化：仅当 $N_{ij}\tau > m_i\theta_i$ 时，传输等待才构成瓶颈，影响整体时延；否则节点 $i$ 在传输完成前已计算完自身数据，信道分配不产生额外代价。P1 采用有限MDP建模，代价函数需针对上述并行机制重新定义。

**P2（长时隙冗余配对）**：以 P1 最优值 $U^*(\boldsymbol{R})$ 为目标，求最优冗余矩阵 $\boldsymbol{R}^*$ 与配对方案 $\mathcal{E}^*$：

$$\mathcal{P}2:\ \min_{\boldsymbol{R}}\ U^*(\boldsymbol{R})$$

在独立信道假设下，对每个候选配对 $(i,j)$ 的期望总时延 $\mathbb{E}[T_{ij}^{\text{total}}]$ 求闭式解并作为边权重，通过二分法图搜索求最优完全配对。注意新目标函数中 $\mathbb{E}[T_{ij}^{\text{total}}]$ 的闭式推导需结合 $\max\{N_{ij}\tau, m_i\theta_i\}$ 与 $T_i^{\text{red}}$、$T_j$ 三个随机变量的联合分布，与原问题有本质区别。

---

### 三、优化算法

#### 1. 初始化

在独立信道假设下，$N_{ij}$ 的期望简化为 $\mathbb{E}[N_{ij}] = r_{ij}/\hat{p}_{ij}$。此时配对 $(i,j)$ 的期望总时延为：

$$\mathbb{E}[T_{ij}^{\text{total}}] = \mathbb{E}\left[\min\left\{\max\left\{\frac{r_{ij}}{\hat{p}_{ij}}\tau,\ m_i\theta_i\right\} + T_i^{\text{red}},\ T_j\right\}\right]$$

其中 $T_i^{\text{red}}$ 服从均值为 $r_{ij}/\mu_i$ 的指数分布（移位指数，移位量为 $r_{ij}\theta_i$），$T_j$ 服从移位指数分布（移位量为 $m_j\theta_j$）。对 $r_{ij}$ 求导令其为零，得初始最优冗余 $r_{ij}^{(0)}$，投影至 $[0, m_j]$ 后，将各配对期望时延作为边权重，通过二分法图搜索得到初始配对方案 $\mathcal{E}^{(0)}$。

#### 2. P1：MDP求解最优信道分配

固定 $\boldsymbol{R}^{(k)}$ 与 $\mathcal{E}^{(k)}$，建立有限MDP，四要素定义如下：

**状态** $\mathcal{X}_n = (\omega_n, \mathcal{G}_n)$：$\omega_n = \{(i,j,t_{ij})|(i,j)\in\mathcal{E}\}$ 为待传输配对状态，$t_{ij}$ 为已成功传输包数（$0\leq t_{ij}\leq r_{ij}$）；$\mathcal{G}_n = \{g_l(n)|l\in\mathcal{L}\}$ 为信道占用状态。

**动作** $a_n = \{a_{ij,l}(n)\}$：第 $n$ 时隙的信道分配，满足 $\sum_{l\in\mathcal{L}}a_{ij,l}(n)\leq 1$。

**状态转移概率**：若配对 $(i,j)$ 分配信道 $l$，则以概率 $\hat{p}_{ij}$ 成功（$t_{ij}'\!=\!t_{ij}\!+\!1$，若 $t_{ij}'\!=\!r_{ij}$ 则移出 $\omega_n$），以概率 $1-\hat{p}_{ij}$ 失败（$t_{ij}'=t_{ij}$）。

**代价函数**：引入计算-通信并行机制后，仅当传输等待时间超过节点 $i$ 自身计算时延时，传输时隙才构成瓶颈。代价函数定义为：

$$c(\mathcal{X}_n, a_n) = \mathbb{I}(n\tau > m_i\theta_i)\cdot\mathbb{E}\left[\max_{(i,j)\in\mathcal{E}} T_{ij}^{\text{total}}\right]$$

其中指示函数 $\mathbb{I}(\cdot)$ 反映并行机制：当 $n\tau \leq m_i\theta_i$ 时，传输在节点 $i$ 计算完成前结束，该时隙的信道分配对整体时延无额外贡献，代价为零；当 $n\tau > m_i\theta_i$ 时，传输等待构成瓶颈，代价计入 $T_{ij}^{\text{total}}$ 的期望最大值。

采用值迭代法逆向求解Bellman最优方程：

$$V_n^*(\mathcal{X}_n) = \min_{a_n}\left\{c(\mathcal{X}_n, a_n) + \sum_{\mathcal{X}_{n+1}} P(\mathcal{X}_{n+1}|\mathcal{X}_n, a_n)\cdot V_{n+1}^*(\mathcal{X}_{n+1})\right\}$$

初始化 $V_{N_\tau}^* = c(\mathcal{X}_{N_\tau}, a_{N_\tau})$，从 $n=N_\tau-1$ 逆向迭代至 $n=1$，收敛后输出 $\boldsymbol{A}^{(k)}$ 及最优值 $\text{UB} = V_1^*(\mathcal{X}_1)$。

#### 3. P2：闭式冗余更新与二分法图配对

**冗余更新**：在 $\boldsymbol{A}^{(k)}$ 确定后，$N_{ij}$ 的分布具有解析形式，期望传输时隙数 $\mathbb{E}[N_{ij}]$ 可由下式计算：

$$\mathbb{E}[N_{ij}] = \sum_{n=1}^{N_\tau} n\cdot\mathbb{P}(N_{ij}=n)$$

进而期望总时延为：

$$\mathbb{E}[T_{ij}^{\text{total}}] = \mathbb{E}\left[\min\left\{\max\{N_{ij}\tau,\ m_i\theta_i\} + T_i^{\text{red}},\ T_j\right\}\right]$$

由于 $\max\{N_{ij}\tau, m_i\theta_i\}$ 依赖于 $N_{ij}$ 的实现值，需对 $N_{ij}$ 的所有取值分情况展开：当 $n\tau \leq m_i\theta_i$ 时，$\max\{\cdot\} = m_i\theta_i$，此后节点 $i$ 直接进入冗余计算阶段；当 $n\tau > m_i\theta_i$ 时，$\max\{\cdot\} = n\tau$，传输等待构成额外时延。结合 $T_i^{\text{red}}$ 与 $T_j$ 的移位指数分布，对 $r_{ij}$ 求偏导令其为零，得闭式最优冗余：

$$r_{ij}^{(k+1)} = \arg\left\{\frac{d}{dr_{ij}}\mathbb{E}[T_{ij}^{\text{total}}] = 0\right\}$$

**配对更新（二分法图搜索）**：将 $\mathbb{E}[T_{ij}^{\text{total}}]$ 作为加权图 $G=(V,E,W)$ 的边权重，通过二分法搜索最小可行阈值 $\omega^*$，使得权重不超过 $\omega^*$ 的子图存在完全配对：

- 初始化 $w_{\min} = \min_{(i,j)\in E}w_{ij}$，$w_{\max} = \max_{(i,j)\in E}w_{ij}$，令 $\omega = (w_{\min}+w_{\max})/2$；
- 构建子图 $G_\omega$，保留 $w_{ij}\leq\omega$ 的边，调用 Edmonds' Blossom 算法验证是否存在完全配对；
- 若存在则令 $w_{\max}\leftarrow\omega$，否则令 $w_{\min}\leftarrow\omega$，迭代至收敛；
- 最小可行阈值 $\omega^* = w_{\max}$ 对应的完全配对即为 $\mathcal{E}^{(k+1)}$，记当前阈值为 LB。

#### 4. 收敛判断

当 $|\text{LB} - \text{UB}| < \varepsilon$ 时，迭代收敛，输出最优解 $\boldsymbol{A}^{(k^*)},\ \boldsymbol{R}^{(k^*)},\ \mathcal{E}^{(k^*)}$。其中 LB 为独立信道假设下的期望时延下界（偏小），UB 为真实信道分配下的最优目标值（偏大），两者收敛说明当前加权图已充分反映真实信道竞争，期望时延达到最优。