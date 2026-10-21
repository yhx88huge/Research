import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# Proposed: MDP + optimal matching
# Baseline1: original allocation
# Baseline2: random matching + reallocation based on capacity
# Baseline3: greedy channel allocation + optimal matching

# ---- 数据（根据图像目测还原）----
power = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0])

data = {
    "Baseline1":                  [2.03, 2.30, 2.41, 2.49, 2.54, 2.59, 2.63, 2.68, 2.71, 2.74],
    "Baseline2":                  [1.65, 1.85, 1.96, 2.05, 2.10, 2.14, 2.17, 2.19, 2.21, 2.22],
    "Proposed":                   [2.32, 2.71, 2.92, 3.02, 3.09, 3.13, 3.17, 3.20, 3.22, 3.24],
}

styles = {
    "Baseline1": dict(color="#137f1aaf",   marker='>', linestyle='-',  linewidth=1, markersize=6, markerfacecolor='none'),
    "Baseline2": dict(color="#1111dd", marker='o', linestyle='-', linewidth=1, markersize=6, markerfacecolor='none'),
    "Proposed":  dict(color="#ff0000", marker='s', linestyle='-',  linewidth=1, markersize=6, markerfacecolor='none'),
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
    line, = ax.plot(power, y, label=label, **s)
    line.set_clip_on(False)  # 关闭裁剪，marker 可超出坐标轴

ax.set_xlabel(r'Transmission power constraint $P_t$ (W)', fontsize=14)
ax.set_ylabel(r'Total throughput (Mbps)', fontsize=12)
ax.set_xlim(0.2, 2.0)
ax.set_ylim(1.5, 3.5)
ax.set_xticks(power)
ax.set_yticks(np.arange(1.5, 3.5+0.5, 0.5))
ax.xaxis.set_tick_params(which='both', top=True)
ax.yaxis.set_tick_params(which='both', right=True)

ax.legend(loc='lower right', frameon=True)

plt.tight_layout()

plt.savefig("power.png", dpi=300)
plt.show()
