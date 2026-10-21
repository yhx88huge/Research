import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import font_manager

# ---- 自动选择可用中文字体 ----
chinese_fonts = ['SimSun', 'Microsoft YaHei', 'SimHei', 'STSong', 'Noto Sans CJK SC']
available_fonts = set(f.name for f in font_manager.fontManager.ttflist)

for font in chinese_fonts:
    if font in available_fonts:
        chinese_font = font
        break
else:
    chinese_font = 'SimHei'   # 兜底

# ---- 数据 ----
power = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0])

data = {
    "对比算法1": [1.22, 1.222, 1.229, 1.221, 1.213, 1.225, 1.21, 1.223, 1.211, 1.212],
    "对比算法2": [0.88, 0.82, 0.765, 0.70, 0.65, 0.61, 0.58, 0.55, 0.52, 0.50],
    "对比算法3": [0.95, 0.83, 0.72, 0.63, 0.57, 0.52, 0.47, 0.44, 0.42, 0.40],
    "提出算法":  [0.61, 0.53, 0.47, 0.43, 0.39, 0.36, 0.35, 0.34, 0.34, 0.34],
}

styles = {
    "对比算法1": dict(color="#137f1aaf", marker='>', linestyle='-', linewidth=1, markersize=6, markerfacecolor='none'),
    "对比算法2": dict(color="#cf2fcf", marker='D', linestyle='-', linewidth=1, markersize=6, markerfacecolor='none'),
    "对比算法3": dict(color="#1111dd", marker='o', linestyle='-', linewidth=1, markersize=6, markerfacecolor='none'),
    "提出算法":  dict(color="#ff0000", marker='s', linestyle='-', linewidth=1, markersize=6, markerfacecolor='none'),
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
    line.set_clip_on(False)

ax.set_xlabel(r'参考信号发送功率约束 $P_t$ (W)', fontsize=14)
ax.set_ylabel(r'平均整体时延 $E(T_{total})$ (s)', fontsize=12)

ax.set_xlim(0.2, 2.0)
ax.set_ylim(0.2, 1.4)
ax.set_xticks(power)
ax.set_yticks(np.arange(0.2, 1.4 + 0.2, 0.2))

ax.xaxis.set_tick_params(which='both', top=True)
ax.yaxis.set_tick_params(which='both', right=True)

ax.legend(loc='upper right', frameon=True, bbox_to_anchor=(0.98, 0.8))

plt.tight_layout()
plt.savefig("power.png", dpi=300, bbox_inches='tight')
plt.show()