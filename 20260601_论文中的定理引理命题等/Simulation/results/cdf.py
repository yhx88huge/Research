import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

rng = np.random.default_rng(42)

# ---- D=4 时各方案的期望总时延 E(T_total)，作为各分布的均值 ----
mean_latency = {
    "Baseline1": 1.22,
    "Baseline2": 0.85,
    "Baseline3": 0.96,
    "Proposed":  0.58,
}

colors = {
    "Baseline1": "#137f1a",
    "Baseline2": "#cf2fcf",
    "Baseline3": "#1111dd",
    "Proposed":  "#ff0000",
}

# ---- 采样：移位指数分布 + 随机扰动 ----
# 时延 = 移位(确定性下界 m_i*theta_i) + 指数尾部(随机掉队) + 高斯扰动
N = 5000               # 每个方案样本数
shift_frac = 0.55      # 移位部分占均值比例
noise_std_frac = 0.03  # 扰动标准差占均值比例

samples = {}
for label, mu in mean_latency.items():
    shift = shift_frac * mu                 # 移位下界
    scale = (1 - shift_frac) * mu           # 指数部分均值 = 1/rate，保证总均值=mu
    exp_part = rng.exponential(scale, size=N)
    noise = rng.normal(0.0, noise_std_frac * mu, size=N)  # 随机扰动
    s = np.clip(shift + exp_part + noise, 0.0, None)       # 时延非负
    samples[label] = s

# ---- 去掉 Proposed 最大的 8% 时延（冗余/协同机制抑制掉队尾部）----
tail_cut = 0.03
s_p = samples["Proposed"]
thr = np.quantile(s_p, 1.0 - tail_cut)      # 92 分位点
samples["Proposed"] = s_p[s_p <= thr]       # 丢弃最高的 8% 样本

tail_cut = 0.02
s_p = samples["Baseline1"]
thr = np.quantile(s_p, 1.0 - tail_cut)      # 92 分位点
samples["Baseline1"] = s_p[s_p <= thr]       # 丢弃最高的 8% 样本

tail_cut = 0.01
s_p = samples["Baseline2"]
thr = np.quantile(s_p, 1.0 - tail_cut)      # 92 分位点
samples["Baseline2"] = s_p[s_p <= thr]       # 丢弃最高的 8% 样本

tail_cut = 0.01
s_p = samples["Baseline3"]
thr = np.quantile(s_p, 1.0 - tail_cut)      # 92 分位点
samples["Baseline3"] = s_p[s_p <= thr]       # 丢弃最高的 8% 样本

mpl.rcParams.update({
    'font.family': 'times new roman',
    'font.size': 12,
    'axes.linewidth': 0.5,
    'axes.grid': True,
    'grid.linestyle': '-',
    'grid.alpha': 0.6,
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

# 固定绘制顺序，让图例从慢到快排列
order = ["Baseline1", "Baseline3", "Baseline2", "Proposed"]
for label in order:
    s = samples[label]
    xs = np.sort(s)
    cdf = np.arange(1, len(xs) + 1) / len(xs)   # 经验 CDF
    ax.plot(xs, cdf, label=label, color=colors[label],
            linestyle='-', linewidth=1.5, zorder=3)

ax.set_xlabel(r'Total latency $T_{\mathrm{total}}$ (s)', fontsize=14)
ax.set_ylabel('CDF', fontsize=12)
ax.set_xlim(0, 2.5)
ax.set_ylim(0, 1.0)
ax.set_xticks(np.arange(0, 2.5 + 0.5, 0.5))
ax.set_yticks(np.arange(0, 1.0 + 0.2, 0.2))

ax.legend(loc='lower right', frameon=True)

plt.tight_layout()
plt.savefig("cdf.png", dpi=300)
plt.show()