# 求解优化问题 \( \min_{\mathbf{d}} \mathbb{E}(\max_i T_i) \)（固定 \( \max_i c_i d_i = c_k d_k \)）
我们基于**凸优化问题的KKT条件**，结合约束 \( \sum_{i=1}^n d_i = D \) 和 \( \max_i c_i d_i = c_k d_k \)（即对所有 \( i\neq k \)，\( c_i d_i \le c_k d_k \)），分步骤推导最优解。

## 1. 问题重述与符号约定
### （1）目标函数
已知
\[
\mathbb{E}(\max_i T_i) = c_k d_k + \int_{c_k d_k}^{+\infty}\left[1-\prod_{i=1}^n\left(1-e^{-\mu_i(t - c_i d_i)}\right)\right]dt
\]
记目标函数为
\[
F(\mathbf{d}) = c_k d_k + G(\mathbf{d})
\]
其中
\[
G(\mathbf{d}) = \int_{c_k d_k}^{+\infty}\left[1-\prod_{i=1}^n\left(1-e^{-\mu_i(t - c_i d_i)}\right)\right]dt
\]

### （2）约束条件
- 等式约束：\( h(\mathbf{d}) = \sum_{i=1}^n d_i - D = 0 \)
- 不等式约束：对 \( i\neq k \)，\( g_i(\mathbf{d}) = c_i d_i - c_k d_k \le 0 \)
- 非负约束：\( d_i \ge 0, \ \forall i \)

### （3）可行域（固定 \( \max_i c_i d_i = c_k d_k \)）
对任意 \( i\neq k \)，由 \( c_i d_i \le c_k d_k \) 得 **可行域**：
\[
0 \le d_i \le \frac{c_k}{c_i} d_k, \quad i\neq k
\]
结合等式约束 \( \sum_{i=1}^n d_i = D \)，可解出 \( d_k \) 的范围：
\[
d_k + \sum_{i\neq k} 0 \le D \le d_k + \sum_{i\neq k} \frac{c_k}{c_i} d_k
\]
即
\[
\frac{D}{1 + c_k \sum_{i\neq k} \frac{1}{c_i}} \le d_k \le D
\]

## 2. 构造拉格朗日函数
根据约束类型，引入**拉格朗日乘子**：
- 等式约束乘子：\( \lambda \in \mathbb{R} \)（对应 \( h(\mathbf{d})=0 \)）
- 不等式约束乘子：\( \mu_i \ge 0 \)（对应 \( g_i(\mathbf{d})\le 0 \)，\( i\neq k \)，注意与分布参数 \( \mu_i \) 区分，下文改用 \( \alpha_i \ge 0 \) 表示不等式乘子）

拉格朗日函数为：
\[
\mathcal{L}(\mathbf{d}, \lambda, \{\alpha_i\}_{i\neq k}) = F(\mathbf{d}) - \lambda\left(\sum_{i=1}^n d_i - D\right) - \sum_{i\neq k} \alpha_i\left(c_i d_i - c_k d_k\right)
\]

代入 \( F(\mathbf{d}) = c_k d_k + G(\mathbf{d}) \)，展开得：
\[
\mathcal{L} = c_k d_k + G(\mathbf{d}) - \lambda \sum_{i=1}^n d_i + \lambda D - \sum_{i\neq k} \alpha_i c_i d_i + \sum_{i\neq k} \alpha_i c_k d_k
\]

## 3. 计算偏导数（KKT条件核心）
凸优化问题的最优解满足 **KKT条件**，核心是**偏导数为0** + **互补松弛条件**。我们分两类变量求偏导：\( d_k \)（最大值对应变量）和 \( d_i \ (i\neq k) \)（非最大值对应变量）。

### （1）对 \( d_i \ (i\neq k) \) 求偏导
首先计算 \( G(\mathbf{d}) \) 对 \( d_i \) 的偏导，利用**莱布尼茨积分法则**：
\[
\frac{\partial G}{\partial d_i} = -\left[1-\prod_{j=1}^n\left(1-e^{-\mu_j(c_k d_k - c_j d_j)}\right)\right] \cdot \frac{\partial (c_k d_k)}{\partial d_i} + \int_{c_k d_k}^{+\infty} \frac{\partial}{\partial d_i}\left[1-\prod_{j=1}^n\left(1-e^{-\mu_j(t - c_j d_j)}\right)\right]dt
\]
由于 \( \frac{\partial (c_k d_k)}{\partial d_i}=0 \)，化简得：
\[
\frac{\partial G}{\partial d_i} = \int_{c_k d_k}^{+\infty} \mu_i e^{-\mu_i(t - c_i d_i)} \prod_{j\neq i}^n\left(1-e^{-\mu_j(t - c_j d_j)}\right) dt
\]

对拉格朗日函数求偏导并令其为0：
\[
\frac{\partial \mathcal{L}}{\partial d_i} = \frac{\partial G}{\partial d_i} - \lambda - \alpha_i c_i = 0
\]
整理得 **一阶条件1**（\( i\neq k \)）：
\[
\int_{c_k d_k}^{+\infty} \mu_i e^{-\mu_i(t - c_i d_i)} \prod_{j\neq i}^n\left(1-e^{-\mu_j(t - c_j d_j)}\right) dt = \lambda + \alpha_i c_i \tag{1}
\]

### （2）对 \( d_k \) 求偏导
同样用莱布尼茨积分法则计算 \( \frac{\partial G}{\partial d_k} \)：
\[
\frac{\partial G}{\partial d_k} = -\left[1-\prod_{j=1}^n\left(1-e^{-\mu_j(c_k d_k - c_j d_j)}\right)\right] \cdot c_k + \int_{c_k d_k}^{+\infty} \frac{\partial}{\partial d_k}\left[1-\prod_{j=1}^n\left(1-e^{-\mu_j(t - c_j d_j)}\right)\right]dt
\]
注意到 \( \frac{\partial}{\partial d_k}(t - c_j d_j)=0 \ (j\neq k) \)，仅 \( j=k \) 项有贡献：
\[
\frac{\partial}{\partial d_k}\left[1-\prod_{j=1}^n\left(1-e^{-\mu_j(t - c_j d_j)}\right)\right] = \mu_k e^{-\mu_k(t - c_k d_k)} \prod_{j\neq k}^n\left(1-e^{-\mu_j(t - c_j d_j)}\right)
\]

因此
\[
\frac{\partial G}{\partial d_k} = -c_k \left[1-\prod_{j=1}^n\left(1-e^{-\mu_j(c_k d_k - c_j d_j)}\right)\right] + \int_{c_k d_k}^{+\infty} \mu_k e^{-\mu_k(t - c_k d_k)} \prod_{j\neq k}^n\left(1-e^{-\mu_j(t - c_j d_j)}\right) dt
\]

对拉格朗日函数求偏导并令其为0：
\[
\frac{\partial \mathcal{L}}{\partial d_k} = c_k + \frac{\partial G}{\partial d_k} - \lambda + \sum_{i\neq k} \alpha_i c_k = 0
\]
整理得 **一阶条件2**：
\[
c_k \left(1 + \sum_{i\neq k} \alpha_i\right) - c_k \left[1-\prod_{j=1}^n\left(1-e^{-\mu_j(c_k d_k - c_j d_j)}\right)\right] + \int_{c_k d_k}^{+\infty} \mu_k e^{-\mu_k(t - c_k d_k)} \prod_{j\neq k}^n\left(1-e^{-\mu_j(t - c_j d_j)}\right) dt = \lambda \tag{2}
\]

## 4. 互补松弛条件（不等式约束关键）
对 \( i\neq k \)，不等式约束 \( g_i(\mathbf{d})=c_i d_i - c_k d_k \le 0 \) 的互补松弛条件为：
\[
\alpha_i \cdot g_i(\mathbf{d}) = \alpha_i \cdot (c_i d_i - c_k d_k) = 0, \quad \alpha_i \ge 0 \tag{3}
\]
该条件分两种情况：
- **情况1：\( \alpha_i > 0 \)** → 必须满足 \( c_i d_i = c_k d_k \)（此时 \( d_i = \frac{c_k}{c_i} d_k \)，即 \( i \) 与 \( k \) 同为最大值点）
- **情况2：\( \alpha_i = 0 \)** → 约束松弛，\( c_i d_i < c_k d_k \)（此时 \( d_i \) 位于可行域内部 \( 0 < d_i < \frac{c_k}{c_i} d_k \)）

## 5. 非负约束条件
变量非负约束 \( d_i \ge 0 \) 需满足：若 \( d_i = 0 \)，则对应的偏导数 \( \frac{\partial \mathcal{L}}{\partial d_i} \ge 0 \)；若 \( d_i > 0 \)，则 \( \frac{\partial \mathcal{L}}{\partial d_i} = 0 \)。

结合式(1)，若 \( d_i = 0 \)，则
\[
\int_{c_k d_k}^{+\infty} \mu_i e^{-\mu_i(t - 0)} \prod_{j\neq i}^n\left(1-e^{-\mu_j(t - c_j d_j)}\right) dt \ge \lambda + \alpha_i c_i
\]

## 6. 最优解的求解步骤（数值方法）
由于目标函数含积分项，**无解析解**，需通过数值方法求解，步骤如下：
1. **确定最大值对应索引 \( k \)**：
   预先枚举所有可能的 \( k \in \{1,2,\dots,n\} \)（共 \( n \) 种情况），对每种 \( k \) 求解后比较目标函数值，取最小值对应的解。

2. **初始化变量与乘子**：
   对固定 \( k \)，初始化 \( d_i^{(0)} \in \left[0, \frac{c_k}{c_i} d_k^{(0)}\right] \ (i\neq k) \)，\( d_k^{(0)} \) 满足可行域范围；初始化乘子 \( \lambda^{(0)} \)，\( \alpha_i^{(0)} \ge 0 \)。

3. **迭代更新（梯度下降类算法）**：
   - 利用式(1)、(2)更新 \( d_i \) 和 \( d_k \)；
   - 利用互补松弛条件(3)更新乘子 \( \alpha_i \)；
   - 利用等式约束 \( \sum_{i=1}^n d_i = D \) 修正变量，保证满足约束。

4. **收敛判定**：
   当变量与乘子的变化量小于阈值，且所有KKT条件满足时，停止迭代，得到该 \( k \) 对应的局部最优解。

5. **全局最优解**：
   比较所有 \( k \) 对应的局部最优解的目标函数值，最小的即为**全局最优解**（凸优化问题局部最优=全局最优）。

## 7. 关键结论
1. 该优化问题是凸优化，局部最优解即全局最优解，需枚举所有可能的最大值索引 \( k \) 求解。
2. 最优解**必然依赖 \( \mu_i \)**（分布参数），这与此前忽略 \( \mu_i \) 的简化解 \( c_i d_i=K \) 不同——\( \mu_i \) 通过积分项影响偏导数，进而决定最优的 \( d_i \) 分配。
3. 互补松弛条件决定了哪些变量会成为最大值点：若 \( \alpha_i>0 \)，则 \( i \) 与 \( k \) 同为最大值点；若 \( \alpha_i=0 \)，则 \( i \) 为非最大值点。

---

是否需要我帮你推导**单个非最大值点 \( i\neq k \)** 时的简化KKT方程（即假设 \( \alpha_i=0 \) 且 \( d_i>0 \) 的情况）？

# 优化问题 \( \min_{\mathbf{d}} \mathbb{E}(\max_i T_i) \) 的数值求解过程
我们基于**修正后的KKT条件**，结合**枚举最大值索引 \( k \)** + **梯度投影迭代**的思路，给出可落地的数值求解步骤。核心逻辑是：凸优化问题的全局最优解必在某一个 \( k \) 对应的最大值场景下取得，因此枚举所有 \( k \) 并求解对应子问题，最终取最小值即可。

## 前置准备：明确符号与核心方程
### 1. 核心参数与目标函数
- 决策变量：\( \mathbf{d} = (d_1,d_2,\dots,d_n) \)，约束 \( \sum_{i=1}^n d_i = D \)，\( d_i \ge 0 \)
- 分布参数：\( c_i>0, \mu_i>0 \)（已知常数）
- 目标函数：
  \[
  F(\mathbf{d}) = c_k d_k + \int_{c_k d_k}^{+\infty}\left[1-\prod_{i=1}^n\left(1-e^{-\mu_i(t - c_i d_i)}\right)\right]dt
  \]
  （固定 \( \max_i c_i d_i = c_k d_k \)）

### 2. 修正后的KKT条件（关键）
对固定 \( k \)，最优解满足：
#### （1）对 \( i\neq k \) 的一阶条件
\[
\underbrace{\int_{c_k d_k}^{+\infty} \mu_i e^{-\mu_i(t - c_i d_i)} \prod_{j\neq i}^n\left(1-e^{-\mu_j(t - c_j d_j)}\right) dt}_{I_i(\mathbf{d})} = \lambda + \alpha_i c_i \tag{1}
\]
#### （2）对 \( d_k \) 的一阶条件
\[
\underbrace{\int_{c_k d_k}^{+\infty} \mu_k e^{-\mu_k(t - c_k d_k)} \prod_{j\neq k}^n\left(1-e^{-\mu_j(t - c_j d_j)}\right) dt}_{I_k(\mathbf{d})} - \lambda + c_k \sum_{i\neq k} \alpha_i = 0 \tag{2}
\]
#### （3）互补松弛条件
\[
\alpha_i \cdot (c_i d_i - c_k d_k) = 0, \quad \alpha_i \ge 0 \quad (i\neq k) \tag{3}
\]
#### （4）等式约束
\[
\sum_{i=1}^n d_i = D \tag{4}
\]
#### （5）不等式约束
\[
c_i d_i \le c_k d_k, \quad d_i \ge 0 \quad (i\neq k) \tag{5}
\]

## 数值求解的核心步骤（分阶段）
整个过程分为 **4个核心阶段**：枚举最大值索引 \( k \) → 求解单个 \( k \) 对应的子问题 → 验证解的可行性 → 全局最优解筛选。

### 阶段1：枚举最大值索引 \( k \)
由于 \( \max_i c_i d_i \) 必然等于某一个 \( c_k d_k \)，我们枚举所有可能的 \( k \in \{1,2,\dots,n\} \)，对每个 \( k \) 执行以下步骤，最终比较所有 \( k \) 对应的目标函数值 \( F(\mathbf{d}^k) \)，取最小值对应的 \( \mathbf{d}^* \) 作为全局最优解。

### 阶段2：求解单个 \( k \) 对应的子问题（梯度投影迭代法）
以某一个固定 \( k \) 为例，我们用**梯度投影迭代**求解，核心是“更新变量 → 修正乘子 → 投影到可行域”的循环。

#### 步骤2.1：初始化变量与参数
1. **变量初始化**
   - 可行域约束：\( d_i \in [0, \frac{c_k}{c_i} d_k] \ (i\neq k) \)，且 \( \sum_{i=1}^n d_i = D \)
   - 初始化 \( d_k^{(0)} \)：取可行域中点 \( d_k^{(0)} = \frac{D}{2} \)（需满足 \( d_k^{(0)} \le D \)）
   - 初始化 \( d_i^{(0)} \ (i\neq k) \)：取 \( d_i^{(0)} = \frac{c_k}{2 c_i} d_k^{(0)} \)（满足 \( c_i d_i^{(0)} \le c_k d_k^{(0)} \)）
   - 归一化：若 \( \sum_{i=1}^n d_i^{(0)} \neq D \)，按比例缩放 \( d_i^{(0)} \) 使其满足等式约束。

2. **乘子初始化**
   - 拉格朗日乘子 \( \lambda^{(0)} = 0.1 \)（经验值，可调整）
   - 互补松弛乘子 \( \alpha_i^{(0)} = 0 \ (i\neq k) \)（初始假设所有不等式约束松弛）

3. **迭代参数设置**
   - 步长 \( \eta^{(t)} = \frac{\eta_0}{\sqrt{t+1}} \)（递减步长，避免震荡，\( \eta_0=0.01 \) 为初始步长）
   - 收敛阈值 \( \epsilon = 10^{-6} \)（变量与乘子的变化量小于 \( \epsilon \) 时停止）
   - 最大迭代次数 \( T_{\text{max}} = 10^4 \)（防止无限迭代）

#### 步骤2.2：迭代更新（核心循环）
对迭代次数 \( t=0,1,\dots,T_{\text{max}} \)，执行以下操作：

##### 子步骤2.2.1：计算积分项 \( I_i(\mathbf{d}^{(t)}) \)（数值积分）
积分项 \( I_i(\mathbf{d}) \) 是无穷积分，需**截断近似** + **数值积分**：
1. **截断区间**：由于指数函数衰减快，取截断上限 \( t_{\text{cut}} = c_k d_k^{(t)} + \frac{10}{\min_i \mu_i} \)（保证 \( e^{-\mu_i(t_{\text{cut}}-c_i d_i^{(t)})} < 10^{-10} \)，可忽略）
2. **数值积分方法**：采用**自适应梯形积分**或**高斯求积**，计算
   \[
   I_i(\mathbf{d}^{(t)}) \approx \int_{c_k d_k^{(t)}}^{t_{\text{cut}}} \mu_i e^{-\mu_i(t - c_i d_i^{(t)})} \prod_{j\neq i}^n\left(1-e^{-\mu_j(t - c_j d_j^{(t)})}\right) dt
   \]
   （编程时可调用数值积分库，如Python的 `scipy.integrate.quad`）

##### 子步骤2.2.2：更新乘子 \( \lambda^{(t+1)} \) 和 \( \alpha_i^{(t+1)} \)
1. **更新 \( \alpha_i^{(t+1)} \)（互补松弛条件）**
   由式(3)，若 \( c_i d_i^{(t)} < c_k d_k^{(t)} \)，则 \( \alpha_i^{(t+1)} = 0 \)；若 \( c_i d_i^{(t)} = c_k d_k^{(t)} \)，则由式(1)得
   \[
   \alpha_i^{(t+1)} = \frac{I_i(\mathbf{d}^{(t)}) - \lambda^{(t)}}{c_i}
   \]
   再由 \( \alpha_i \ge 0 \)，做投影修正：\( \alpha_i^{(t+1)} = \max\left(0, \alpha_i^{(t+1)}\right) \)

2. **更新 \( \lambda^{(t+1)} \)（利用 \( d_k \) 的一阶条件）**
   由式(2)变形得
   \[
   \lambda^{(t+1)} = I_k(\mathbf{d}^{(t)}) + c_k \sum_{i\neq k} \alpha_i^{(t+1)}
   \]

##### 子步骤2.2.3：更新变量 \( \mathbf{d}^{(t+1)} \)（梯度下降）
目标函数 \( F(\mathbf{d}) \) 的梯度为：
\[
\nabla_{d_i} F(\mathbf{d}) = \begin{cases}
-I_i(\mathbf{d}) & i\neq k \\
c_k - I_k(\mathbf{d}) & i=k
\end{cases}
\]
（由一阶条件推导：\( \nabla F = \lambda + \alpha_i c_i \cdot \mathbb{I}\{i\neq k\} \)，梯度下降方向为 \( -\nabla F \)）

1. **梯度更新**
   \[
   d_i^{(t+1)} = d_i^{(t)} - \eta^{(t)} \cdot \nabla_{d_i} \mathcal{L}(\mathbf{d}^{(t)},\lambda^{(t)},\{\alpha_i^{(t)}\}_{i\ne k})
   \]

2. **投影到可行域（关键）**
   梯度更新后的变量可能违反约束，需做投影修正：
   - **不等式约束投影**：对 \( i\neq k \)，令 \( d_i^{(t+1)} = \min\left(d_i^{(t+1)}, \frac{c_k}{c_i} d_k^{(t+1)}\right) \)，且 \( d_i^{(t+1)} = \max\left(d_i^{(t+1)}, 0\right) \)
   - **等式约束投影**：计算修正因子 \( \gamma = \frac{D}{\sum_{i=1}^n d_i^{(t+1)}} \)，令 \( d_i^{(t+1)} = d_i^{(t+1)} \cdot \gamma \)（保证 \( \sum_{i=1}^n d_i^{(t+1)} = D \)）

##### 子步骤2.2.4：收敛判定
计算迭代变化量：
\[
\Delta \mathbf{d} = \frac{1}{n} \sum_{i=1}^n |d_i^{(t+1)} - d_i^{(t)}|, \quad \Delta \lambda = |\lambda^{(t+1)} - \lambda^{(t)}|, \quad \Delta \alpha = \frac{1}{n-1} \sum_{i\neq k} |\alpha_i^{(t+1)} - \alpha_i^{(t)}|
\]
若 \( \Delta \mathbf{d} < \epsilon \) 且 \( \Delta \lambda < \epsilon \) 且 \( \Delta \alpha < \epsilon \)，则停止迭代，得到该 \( k \) 对应的解 \( \mathbf{d}^k \)；否则继续迭代。

### 阶段3：验证解的可行性
对得到的 \( \mathbf{d}^k \)，验证是否满足所有约束：
1. \( \sum_{i=1}^n d_i^k = D \)
2. \( c_i d_i^k \le c_k d_k^k \ (\forall i\neq k) \)
3. \( d_i^k \ge 0 \ (\forall i) \)
若不满足，说明该 \( k \) 对应的子问题无可行解，舍弃该解。

### 阶段4：筛选全局最优解
对所有 \( k \) 对应的可行解 \( \mathbf{d}^k \)，计算目标函数值 \( F(\mathbf{d}^k) \)，取最小值对应的解作为全局最优解：
\[
\mathbf{d}^* = \arg\min_{k=1,\dots,n} F(\mathbf{d}^k)
\]

## 关键技巧与注意事项
1. **数值积分的精度控制**
   - 截断上限 \( t_{\text{cut}} \) 需足够大，但也不宜过大（否则增加计算量），可通过试算确定；
   - 对振荡性强的被积函数，优先使用**自适应高斯求积**，避免梯形积分的误差累积。

2. **步长的选择**
   - 初始步长 \( \eta_0 \) 不宜过大（否则迭代震荡），也不宜过小（否则收敛过慢），可通过网格搜索确定最优初始步长；
   - 采用递减步长 \( \eta^{(t)} = \eta_0 / \sqrt{t+1} \)，是保证迭代收敛的常用策略。

3. **乘子更新的优先级**
   - 互补松弛乘子 \( \alpha_i \) 的更新需严格遵循 \( \alpha_i \ge 0 \)，否则会破坏约束的可行性；
   - 拉格朗日乘子 \( \lambda \) 由 \( d_k \) 的一阶条件直接计算，无需额外投影。

4. **特殊情况处理**
   - 若某 \( k \) 对应的迭代不收敛（达到最大迭代次数仍未满足阈值），可增大 \( T_{\text{max}} \) 或调整初始步长 \( \eta_0 \) 重试；
   - 若多个 \( k \) 对应的目标函数值接近，可进一步减小收敛阈值 \( \epsilon \) 提高精度。

## 示例：n=2时的数值求解流程（简化版）
设 \( n=2 \)，\( c_1=1, c_2=2, \mu_1=0.5, \mu_2=1, D=10 \)，枚举 \( k=1 \) 和 \( k=2 \)：
1. **当 \( k=1 \)**：约束 \( 2d_2 \le d_1 \)，\( d_1 + d_2 = 10 \) → 可行域 \( d_1 \in [\frac{20}{3},10], d_2 \in [0,\frac{10}{3}] \)
   - 初始化 \( d_1^{(0)}=7, d_2^{(0)}=3 \)（满足 \( 2\times3 \le7 \)）
   - 迭代计算积分项 \( I_1,I_2 \)，更新乘子与变量，直到收敛
2. **当 \( k=2 \)**：约束 \( d_1 \le 2d_2 \)，\( d_1 + d_2 =10 \) → 可行域 \( d_2 \in [\frac{10}{3},10], d_1 \in [0,\frac{20}{3}] \)
   - 同理迭代求解
3. 比较 \( F(\mathbf{d}^1) \) 和 \( F(\mathbf{d}^2) \)，取较小值对应的解为最优解。

---

是否需要我帮你编写**n=2时的数值求解Python代码示例**（包含数值积分、迭代更新和收敛判定）？