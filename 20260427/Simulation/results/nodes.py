import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

D_vals = [2, 4, 8, 16]

data = {
    "Baseline1": [1.45, 1.18, 0.88, 0.68],
    "Baseline2": [1.24, 0.96, 0.70, 0.52],
    "Baseline3": [1.12, 0.87, 0.64, 0.46],
    "Proposed":  [0.88, 0.58, 0.40, 0.28],
}

colors = {
    "Baseline1": "#137f1a",
    "Baseline2": "#cf2fcf",
    "Baseline3": "#1111dd",
    "Proposed":  "#ff0000",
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
    'xtick.top': False,
    'ytick.right': False,
    'xtick.major.size': 5,
    'ytick.major.size': 5,
    'legend.framealpha': 1.0,
    'legend.edgecolor': '#cccccc',
    'legend.fontsize': 10,
})

fig, ax = plt.subplots(figsize=(5, 4))

ax.set_axisbelow(False)  # 柱子在网格上方

n_groups = len(D_vals)
n_bars = len(data)
bar_width = 0.18
x = np.arange(n_groups)

for i, (label, y) in enumerate(data.items()):
    offset = (i - n_bars / 2 + 0.5) * bar_width
    bars = ax.bar(x + offset, y, width=bar_width-0.02, label=label,
                  color=colors[label], alpha=1, edgecolor='black', linewidth=0.5,
                  zorder=3)  # zorder=3 确保柱子在网格之上

ax.grid(True, zorder=0)  # 网格 zorder=0 在柱子之下

ax.set_xlabel('Number of nodes $D$', fontsize=14)
ax.set_ylabel(r'Total latency $E(T_{total})$ (s)', fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(D_vals)
ax.set_ylim(0, 1.6)
ax.set_yticks(np.arange(0, 1.6 + 0.2, 0.2))

ax.legend(loc='upper right', frameon=True)

plt.tight_layout()
plt.savefig("nodes.png", dpi=300)
plt.show()
