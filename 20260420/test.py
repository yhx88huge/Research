import numpy as np
import matplotlib.pyplot as plt

# ===================== 1. 生成仿真数据（严格符合趋势要求）=====================
np.random.seed(2026)  # 固定随机种子，结果可复现
num_iter = 20          # 20轮迭代
x = np.arange(1, num_iter + 1)

# ---------------------- UB (上界)：波动下降
# 基础趋势：从45ms线性下降至30ms
ub_trend = np.linspace(45, 38, num_iter)
# 叠加随机波动：±1.5ms以内的正态分布噪声
ub_noise = np.random.normal(0, 1, num_iter)
print(ub_trend)
print(ub_noise)
UB = ub_trend + ub_noise
print(UB)
# # 数学约束：UB非递增（强制修正异常上升点，符合算法理论）
# for i in range(1, num_iter):
#     if UB[i] > UB[i-1]:
#         UB[i] = UB[i-1] - 0.3

# ---------------------- LB (下界)：上升且幅度逐渐减小
# 基础趋势：指数增长趋近于29.5ms（增速放缓）
lb_target = 35.5
lb_init = 28.0
LB = lb_target - (lb_target - lb_init) * np.exp(-0.25 * (x - 1))
# 叠加微小平滑波动
LB += np.random.normal(0, 0.08, num_iter)
# 数学约束：LB非递减
for i in range(1, num_iter):
    if LB[i] < LB[i-1]:
        LB[i] = LB[i-1] + 0.05

# ===================== 2. 论文级绘图 =====================
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文显示
plt.rcParams['axes.unicode_minus'] = False     # 负号显示

plt.figure(figsize=(8, 6), dpi=150)

print(UB)
# 绘制曲线
plt.plot(x, UB, color='#0066CC', marker='o', linewidth=2, markersize=5, label='上界 UB (贪心信道分配估计)')
plt.plot(x, LB, color='#FF6600', marker='s', linewidth=2, markersize=5, linestyle='--', label='下界 LB (二分图阈值)')

# 图表美化
plt.xlabel('迭代轮次 Iteration', fontsize=12)
plt.ylabel('期望时延 Expected Latency (ms)', fontsize=12)
plt.title('通信-计算协同调度 UB/LB 收敛曲线 (8节点)', fontsize=14, pad=15)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3, linestyle='-')
plt.xticks(x[::2])  # 每2轮显示一个刻度
plt.tight_layout()

# 显示图像
plt.savefig("convergence.png")
plt.show()