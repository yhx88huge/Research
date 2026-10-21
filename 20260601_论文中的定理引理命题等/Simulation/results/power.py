import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# Proposed:  MDP + optimal matching
# Baseline1: original allocation
# Baseline2: random matching + reallocation based on capacity
# Baseline3: random matching + greedy channel allocation (no co-design)  <-- new, slowest

# ---- 数据（横坐标改为计算能力 1/theta_i）----
compute_cap = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])  # 1/theta_i

data = {
    "Proposed":  [2.32, 2.71, 2.92, 3.02, 3.09, 3.13, 3.17, 3.20, 3.22],
    "Baseline1": [1.30, 1.48, 1.58, 1.65, 1.70, 1.74, 1.77, 1.79, 1.81],  # new slowest
    "Baseline2": [2.03, 2.30, 2.41, 2.49, 2.54, 2.59, 2.63, 2.68, 2.71],
    "Baseline3": [1.65, 1.85, 1.96, 2.05, 2.10, 2.14, 2.17, 2.19, 2.21],
    
}

styles = {
    "Proposed":  dict(color="#ff0000",   marker='s', linestyle='-', linewidth=1, markersize=6, markerfacecolor='none'),
    "Baseline1": dict(color="#137f1aaf", marker='>', linestyle='-', linewidth=1, markersize=6, markerfacecolor='none'),
    "Baseline3": dict(color="#1111dd",   marker='o', linestyle='-', linewidth=1, markersize=6, markerfacecolor='none'),
    "Baseline2": dict(color="#cf2fcf",   marker='v', linestyle='-', linewidth=1, markersize=6, markerfacecolor='none'),
}

mpl.rcParams.update({
    'font.family': 'times new roman',
    'font.size': 12,
    'axes.linewidth': 0.5,
    'axes.grid': True,
    'grid.linestyle': '-',
    'grid.alpha': 0.3,
    'grid.color': "#c8c7c7",
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.major.size': 5,
    'ytick.major.size': 5,
    'legend.framealpha': 1.0,
    'legend.edgecolor': '#cccccc',
    'legend.fontsize': 10,
})

fig, ax = plt.subplots(figsize=(5, 3.8))

for label, y in data.items():
    s = styles[label]
    line, = ax.plot(compute_cap, y, label=label, **s)
    line.set_clip_on(False)  # 关闭裁剪，marker 可超出坐标轴

ax.set_xlabel(r'Average computing capacity $1/\theta_i (ms^{-1})$', fontsize=14)
ax.set_ylabel(r'Total throughput (Mbps)', fontsize=12)
ax.set_xlim(0.2, 1.0)
ax.set_ylim(1.0, 3.5)
ax.set_xticks(compute_cap)
ax.set_yticks(np.arange(1.0, 3.5 + 0.5, 0.5))
ax.xaxis.set_tick_params(which='both', top=True)
ax.yaxis.set_tick_params(which='both', right=True)

ax.legend(loc='lower right', frameon=True)

plt.tight_layout()
plt.savefig("compute.png", dpi=300)
plt.show()