import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# ---- 数据（根据图像目测还原）----
lambda_vals = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])

data = {
    "Greedy":                   [33, 27, 21, 16, 13, 11,  9,  8,  7],
    "OneNode":                  [29, 20, 14, 11,  9,  7,  6,  5,  5],
    "Static Optimal Code":      [24, 21, 17, 14, 12, 10,  9,  8,  7],
    "Proposed w. Q-learning":   [24, 14, 10,  8,  7,  6,  5,  4,  4],
    "Proposed w. Deep Dueling": [14,  9,  7,  6,  5,  4,  4,  3,  3],
}

styles = {
    "Greedy":                   dict(color='#e84040', marker='s',  linestyle='-',  linewidth=1.5, markersize=7),
    "OneNode":                  dict(color='black',   marker='>',  linestyle='-',  linewidth=1.5, markersize=7),
    "Static Optimal Code":      dict(color='#cc44cc', marker='D',  linestyle='-',  linewidth=1.5, markersize=7),
    "Proposed w. Q-learning":   dict(color='#3355cc', marker='+',  linestyle='--', linewidth=1.5, markersize=10, markeredgewidth=2),
    "Proposed w. Deep Dueling": dict(color='#1199dd', marker='o',  linestyle='-',  linewidth=1.5, markersize=7),
}

mpl.rcParams.update({
    'font.family': 'DejaVu Serif',
    'font.size': 12,
    'axes.linewidth': 1.0,
    'axes.grid': True,
    'grid.linestyle': '-',
    'grid.alpha': 0.3,
    'grid.color': '#999999',
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.major.size': 5,
    'ytick.major.size': 5,
    'legend.framealpha': 1.0,
    'legend.edgecolor': 'black',
    'legend.fontsize': 10,
})

fig, ax = plt.subplots(figsize=(6.5, 5))

for label, y in data.items():
    s = styles[label]
    ax.plot(lambda_vals, y, label=label, **s)

ax.set_xlabel(r'$\lambda$', fontsize=14)
ax.set_ylabel('Average delay (time slots)', fontsize=12)
ax.set_xlim(0.05, 0.95)
ax.set_ylim(0, 35)
ax.set_xticks(lambda_vals)
ax.set_yticks(np.arange(0, 36, 5))
ax.xaxis.set_tick_params(which='both', top=True)
ax.yaxis.set_tick_params(which='both', right=True)

ax.legend(loc='upper right', frameon=True)

plt.tight_layout()
plt.show()
print("Done")