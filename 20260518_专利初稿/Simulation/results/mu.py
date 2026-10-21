import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import font_manager

# Proposed: MDP + optimal matching
# Baseline1: original allocation
# Baseline2: random matching + reallocation based on capacity
# Baseline3: greedy channel allocation + optimal matching

# ---- 自动选择可用中文字体 ----
chinese_fonts = ['SimSun', 'Microsoft YaHei', 'SimHei', 'STSong', 'Noto Sans CJK SC']
available_fonts = set(f.name for f in font_manager.fontManager.ttflist)

for font in chinese_fonts:
    if font in available_fonts:
        chinese_font = font
        break
else:
    chinese_font = 'SimHei'   # 兜底
# ---- 数据（根据图像目测还原）----
power = np.array([0.4, 0.6, 0.8, 1, 1.2, 1.4, 1.6, 1.8, 2])

data = {
    "对比算法1":                  [1.18, 1.09, 1.02, 0.97, 0.942, 0.922, 0.900, 0.881, 0.862],
    "对比算法2":                  [0.92, 0.84, 0.77, 0.71, 0.67, 0.64, 0.62, 0.61, 0.60],
    "对比算法3":                  [0.80, 0.73, 0.67, 0.62, 0.59, 0.575, 0.57, 0.566, 0.564],
    "提出算法":                   [0.67, 0.617, 0.58, 0.56, 0.55, 0.54, 0.534, 0.53, 0.528],
}

styles = {
    "对比算法1": dict(color="#137f1aaf",   marker='>', linestyle='-',  linewidth=1, markersize=6, markerfacecolor='none'),
    "对比算法2": dict(color="#cf2fcf", marker='D', linestyle='-',  linewidth=1, markersize=6, markerfacecolor='none'),
    "对比算法3": dict(color="#1111dd", marker='o', linestyle='-', linewidth=1, markersize=6, markerfacecolor='none'),
    "提出算法":  dict(color="#ff0000", marker='s', linestyle='-',  linewidth=1, markersize=6, markerfacecolor='none'),
}

mpl.rcParams.update({
    # 中文字体放前面，Times New Roman 放后面
    'font.family': [chinese_font, 'Times New Roman'],

    # 数学公式字体使用 Times New Roman 风格
    'mathtext.fontset': 'stix',

    # 避免负号显示成方框
    'axes.unicode_minus': False,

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

fig, ax = plt.subplots(figsize=(5, 4))

for label, y in data.items():
    s = styles[label]
    line, = ax.plot(power, y, label=label, **s)
    line.set_clip_on(False)  # 关闭裁剪，marker 可超出坐标轴

ax.set_xlabel(r'计算随机性拖尾参数 $\mu$ ($\times 10^{-2}$ ms$^{-1}$)', fontsize=14)
ax.set_ylabel(r'平均整体时延 $E(T_{total})$ (s)', fontsize=12)
ax.set_xlim(0.4, 2)
ax.set_ylim(0.4, 1.2)
ax.set_xticks(power)
ax.set_yticks(np.arange(0.4, 1.2+0.2, 0.2))
ax.xaxis.set_tick_params(which='both', top=True)
ax.yaxis.set_tick_params(which='both', right=True)

ax.legend(loc='upper right', frameon=True, bbox_to_anchor=(0.98, 0.99))

plt.tight_layout()

plt.savefig("mu.png", dpi=300)
plt.show()
