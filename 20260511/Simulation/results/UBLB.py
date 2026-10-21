import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

np.random.seed(42)
n_iter = 50

# ---- LB: 200->300, S形增长，32次后在300附近波动 ----
def lb_curve(n):
    x = np.arange(n)
    sigmoid = 1 / (1 + np.exp(-0.25 * (x - 16)))
    lb = 230 + 70 * (sigmoid - sigmoid[0]) / (sigmoid[31] - sigmoid[0])
    lb = np.clip(lb, 200, 300)
    lb[32:] = 300 + np.random.normal(0, 1.2, n - 32)
    lb[:32] += np.random.normal(0, 0.8, 32)
    return lb

# ---- UB: 400->320, 明显波动下降 ----
def ub_curve(n):
    x = np.arange(n)
    base = 406 - 80 * (1 - np.exp(-0.08 * x))
    # 波动幅度更大，衰减更慢
    noise = np.random.normal(0, 10, n) * np.exp(-0.02 * x) + \
            np.random.normal(0, 5, n)
    ub = base + noise
    ub = np.maximum(ub, 318)
    return ub

LB = lb_curve(n_iter)
UB = ub_curve(n_iter)

mpl.rcParams.update({
    'font.family': 'Times New Roman',
    'font.size': 12,
    'axes.linewidth': 0.5,
    'axes.grid': True,
    'grid.linestyle': '-',
    'grid.alpha': 0.3,
    'grid.color': '#c8c7c7',
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.major.size': 5,
    'ytick.major.size': 5,
    'legend.framealpha': 1.0,
    'legend.edgecolor': '#cccccc',
    'legend.fontsize': 11,
})

fig, ax = plt.subplots(figsize=(5, 3.7))

iters = np.arange(1, n_iter + 1)

ax.plot(iters, LB, color='#e84040',marker='s',markersize=2, linewidth=1.2, label='LB: minimum threshold for a complete subgraph')
ax.plot(iters, UB, color='#1111dd',marker='o',markersize=2, linewidth=1.2, linestyle='--', label='UB: latency optimized by MDP in the scenario')


ax.set_xlabel('Iterations', fontsize=13)
ax.set_ylabel(r'Total latency $E(T_{total})$ (ms)', fontsize=13)
ax.set_xlim(1, n_iter)
ax.set_ylim(170, 450)
ax.set_xticks(np.arange(0, 51, 10))
ax.set_yticks(np.arange(200, 451, 40))

ax.legend(loc='upper right', frameon=True, bbox_to_anchor=(1.0, 1.0))

plt.tight_layout()
plt.savefig('lb_ub_convergence.png', dpi=200, bbox_inches='tight')
plt.show()
print("Done")