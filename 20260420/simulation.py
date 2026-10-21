"""
LB/UB收敛性仿真 — 8节点场景
"""

import numpy as np
import networkx as nx
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'SimHei'
matplotlib.rcParams['axes.unicode_minus'] = False

# ─── 场景参数 ────────────────────────────────────────────────────────────────

D = 8
N_TAU = 30
TAU = 1e-3          # 时隙长度 (s)
N_CHANNELS = 3
MC_RUNS = 10_000
MAX_ITER = 20
EPS = 1e-3          # 收敛阈值 (ms)

COORDS = np.array([
    [30,  50],
    [80,  40],
    [60,  120],
    [140, 80],
    [100, 160],
    [170, 50],
    [150, 140],
    [50,  170],
], dtype=float)

M     = np.array([10, 12, 8, 10, 14, 9, 11, 13], dtype=float)
THETA = np.array([0.05, 0.04, 0.06, 0.05, 0.03, 0.07, 0.045, 0.035]) * 1e-3  # s
MU    = np.array([2.0, 2.5, 1.8, 2.0, 3.0, 1.5, 2.2, 2.8]) * 1e3             # 1/s

PT   = 0.1          # W
W    = 1e6          # Hz
# 热噪声 kTB ≈ 4e-21 W/Hz，加10dB噪声系数 → ~4e-20；
# 实际D2D仿真常取 -130 dBm/Hz 量级，此处取 1e-13 W/Hz
N0   = 1e-13        # W/Hz
ALPHA = 3.0
# 速率阈值: 1 bit/s/Hz → SNR阈值 = 2^1 - 1 = 1.0
SIGMA_SPECTRAL = 1.0          # bit/s/Hz
RATE_THRESH = 2 ** SIGMA_SPECTRAL - 1   # SNR阈值 = 1.0
CONN_THRESH = 120.0           # m

# ─── 网络拓扑 ────────────────────────────────────────────────────────────────

def build_topology():
    dist = np.zeros((D, D))
    for i in range(D):
        for j in range(D):
            dist[i, j] = np.linalg.norm(COORDS[i] - COORDS[j])

    adj = (dist < CONN_THRESH) & (dist > 0)

    # 平均SNR（期望信道增益=1，瑞利衰落 |h|^2 ~ Exp(1)）
    snr_mean = np.zeros((D, D))
    for i in range(D):
        for j in range(D):
            if adj[i, j]:
                snr_mean[i, j] = PT / (W * N0 * dist[i, j] ** ALPHA)

    # P[SNR*|h|^2 > RATE_THRESH] = exp(-RATE_THRESH / snr_mean)
    p_succ = np.zeros((D, D))
    for i in range(D):
        for j in range(D):
            if adj[i, j] and snr_mean[i, j] > 0:
                p_succ[i, j] = np.exp(-RATE_THRESH / snr_mean[i, j])

    print("=== 调试信息：链路参数 ===")
    for i in range(D):
        for j in range(i+1, D):
            if adj[i, j]:
                print(f"  链路({i},{j}): 距离={dist[i,j]:.1f}m, "
                      f"SNR_mean={snr_mean[i,j]:.4f}, p_succ={p_succ[i,j]:.4f}")
    print()

    return adj, dist, p_succ


# ─── 期望总时延（闭式解）────────────────────────────────────────────────────

def E_min_shifted_exp(a, lam_x, b, lam_y):
    """
    E[min(a + X, b + Y)]，X~Exp(lam_x)，Y~Exp(lam_y)
    闭式解: a + 1/(lam_x+lam_y) + (b-a)*lam_x/(lam_x+lam_y) * exp(-(b-a)*lam_y) 当 b>=a
    通用形式:
      E[min(U,V)] = E[U] + E[V] - E[max(U,V)]
      E[max(a+X, b+Y)] = a + 1/lam_x + (b-a)*F_X(b-a) + integral...
    直接用: E[min(U,V)] = integral_0^inf P(min(U,V)>t) dt
    P(min>t) = P(U>t)*P(V>t) = P(X>t-a)*P(Y>t-b)
    """
    # 数值积分（足够精确且通用）
    # P(X > t-a) = exp(-lam_x*(t-a)) for t>a, else 1
    # P(Y > t-b) = exp(-lam_y*(t-b)) for t>b, else 1
    # E[min] = int_0^inf P(min>t) dt
    # 分段积分
    lo = min(a, b)
    hi = max(a, b) + 20.0 / min(lam_x, lam_y)  # 截断到足够远

    from scipy.integrate import quad
    def integrand(t):
        px = np.exp(-lam_x * (t - a)) if t > a else 1.0
        py = np.exp(-lam_y * (t - b)) if t > b else 1.0
        return px * py

    val, _ = quad(integrand, 0, hi, limit=200)
    return val


def expected_total_delay(r, i, j, p_ij, E_N_ij=None):
    """
    E[T_ij^total] = E[min(max(N_ij*tau, m_i*theta_i) + T_red, T_j)]
    T_red ~ Exp(mu_i / r) 均值 r/mu_i，移位量 r*theta_i
    T_j ~ Exp(mu_j) 均值 1/mu_j，移位量 m_j*theta_j
    """
    r = max(1e-6, r)
    if E_N_ij is None:
        E_N_ij = r / p_ij if p_ij > 1e-9 else float(N_TAU)

    comm_time = E_N_ij * TAU
    comp_i = M[i] * THETA[i]
    wait = max(comm_time, comp_i)   # max(N_ij*tau, m_i*theta_i) 用期望近似

    # wait + T_red: 移位量=wait+r*theta_i, 速率=mu_i/r
    a = wait + r * THETA[i]
    lam_x = MU[i] / r

    # T_j: 移位量=m_j*theta_j, 速率=mu_j
    b = M[j] * THETA[j]
    lam_y = MU[j]

    return E_min_shifted_exp(a, lam_x, b, lam_y)


def optimal_redundancy(i, j, p_ij, E_N_func=None):
    r_max = float(M[j]) - 1e-3

    def obj(r):
        E_N = (r / p_ij if p_ij > 1e-9 else float(N_TAU)) if E_N_func is None else E_N_func(r)
        return expected_total_delay(r, i, j, p_ij, E_N)

    res = minimize_scalar(obj, bounds=(1e-3, r_max), method='bounded')
    return float(np.clip(res.x, 1e-3, r_max))


# ─── 二分法 + 最大匹配 ───────────────────────────────────────────────────────

def bipartite_matching_threshold(weight_matrix, adj):
    edges = [(weight_matrix[i, j], i, j)
             for i in range(D) for j in range(i+1, D)
             if adj[i, j] and weight_matrix[i, j] < np.inf]
    if not edges:
        return float('inf'), []

    weights = sorted(set(w for w, _, _ in edges))
    lo, hi = 0, len(weights) - 1
    best_omega = weights[-1]
    best_matching = []

    while lo <= hi:
        mid = (lo + hi) // 2
        omega = weights[mid]
        G = nx.Graph()
        G.add_nodes_from(range(D))
        for w, i, j in edges:
            if w <= omega:
                G.add_edge(i, j)
        matching = nx.max_weight_matching(G, maxcardinality=True)
        if len(matching) == D // 2:
            best_omega = omega
            best_matching = list(matching)
            hi = mid - 1
        else:
            lo = mid + 1

    return best_omega, best_matching


# ─── 蒙特卡洛估计UB ──────────────────────────────────────────────────────────

def simulate_ub(matching, redundancy, p_succ, n_runs=MC_RUNS):
    """返回 (UB_ms, E_N_dict)，含信道竞争（节点独占 + N_CHANNELS 限制）"""
    max_delays = []
    n_ij_accum = {pair: 0.0 for pair in matching}

    for _ in range(n_runs):
        r_init = {(i, j): max(1, int(round(redundancy.get((i, j), redundancy.get((j, i), 1)))))
                  for (i, j) in matching}
        remaining = dict(r_init)
        finish_slot = {pair: N_TAU for pair in matching}

        for slot in range(1, N_TAU + 1):
            incomplete = [(p, r) for p, r in remaining.items() if r > 0]
            if not incomplete:
                break
            # 贪心：剩余包数最多的优先分配信道
            incomplete.sort(key=lambda x: -x[1])
            used_nodes, assigned = set(), []
            for (pair, _) in incomplete:
                i, j = pair
                if i not in used_nodes and j not in used_nodes and len(assigned) < N_CHANNELS:
                    assigned.append(pair)
                    used_nodes.add(i)
                    used_nodes.add(j)
            for pair in assigned:
                i, j = pair
                p = p_succ[i, j] if p_succ[i, j] > 1e-9 else 1e-6
                if np.random.rand() < p:
                    remaining[pair] -= 1
                    if remaining[pair] == 0:
                        finish_slot[pair] = slot

        for pair in matching:
            n_ij_accum[pair] += finish_slot[pair]

        total_delays = []
        for (i, j) in matching:
            n_ij = finish_slot[(i, j)]
            wait = max(n_ij * TAU, M[i] * THETA[i])
            r_val = max(1e-6, redundancy.get((i, j), redundancy.get((j, i), 1.0)))
            T_red = r_val * THETA[i] + np.random.exponential(r_val / MU[i])
            T_j   = M[j] * THETA[j] + np.random.exponential(1.0 / MU[j])
            total_delays.append(min(wait + T_red, T_j))

        max_delays.append(max(total_delays) if total_delays else 0.0)

    E_N_dict = {pair: n_ij_accum[pair] / n_runs for pair in matching}
    return float(np.mean(max_delays)) * 1e3, E_N_dict


# ─── 主迭代 ──────────────────────────────────────────────────────────────────

def run_simulation():
    adj, dist, p_succ = build_topology()

    print(f"节点数: {D}, 信道数: {N_CHANNELS}, 时隙数: {N_TAU}")
    print(f"连通边数: {int(adj.sum()) // 2}")
    print("=" * 60)

    # 初始化权重矩阵
    weight_matrix = np.full((D, D), np.inf)
    redundancy_all = {}

    print("=== 初始化：各候选配对最优冗余与期望时延 ===")
    for i in range(D):
        for j in range(i+1, D):
            if adj[i, j]:
                r_opt = optimal_redundancy(i, j, p_succ[i, j])
                w = expected_total_delay(r_opt, i, j, p_succ[i, j])
                redundancy_all[(i, j)] = r_opt
                weight_matrix[i, j] = w
                weight_matrix[j, i] = w
                print(f"  ({i},{j}): r*={r_opt:.2f}, E[T]={w*1e3:.4f} ms")
    print()

    lb0, matching0 = bipartite_matching_threshold(weight_matrix, adj)
    print(f"初始配对: {matching0}")
    print(f"初始 LB = {lb0*1e3:.4f} ms\n")

    lb_history = [lb0 * 1e3]
    ub_history = []

    current_matching = matching0
    current_redundancy = {}
    for (i, j) in current_matching:
        key = (i, j) if (i, j) in redundancy_all else (j, i)
        current_redundancy[(i, j)] = redundancy_all.get(key, 1.0)

    for k in range(1, MAX_ITER + 1):
        # P1: 蒙特卡洛估计UB，同时得到当前配对的实际平均传输时隙数
        ub, E_N_current = simulate_ub(current_matching, current_redundancy, p_succ)
        ub_history.append(ub)

        # P2: 用实际E_N更新当前配对边的权重，其余候选边仍用独立信道近似
        weight_matrix_new = np.full((D, D), np.inf)
        for i in range(D):
            for j in range(i+1, D):
                if not adj[i, j]:
                    continue
                # 判断该边是否在当前配对中（考虑两个方向）
                pair_fwd = (i, j) in E_N_current
                pair_rev = (j, i) in E_N_current
                if pair_fwd or pair_rev:
                    # 用蒙特卡洛得到的实际E_N，按比例缩放（E_N ∝ r）
                    pair_key = (i, j) if pair_fwd else (j, i)
                    E_N_actual = E_N_current[pair_key]
                    r_current = current_redundancy.get(pair_key, 1.0)
                    scale = E_N_actual / max(r_current, 1e-6)  # 每单位冗余的平均时隙数
                    r_new = optimal_redundancy(i, j, p_succ[i, j],
                                               E_N_func=lambda r, s=scale: r * s)
                    w_new = expected_total_delay(r_new, i, j, p_succ[i, j], r_new * scale)
                else:
                    # 非当前配对边：独立信道近似
                    p = p_succ[i, j]
                    r_new = optimal_redundancy(i, j, p)
                    w_new = expected_total_delay(r_new, i, j, p)
                redundancy_all[(i, j)] = r_new
                weight_matrix_new[i, j] = w_new
                weight_matrix_new[j, i] = w_new

        lb_new, matching_new = bipartite_matching_threshold(weight_matrix_new, adj)
        lb_ms = lb_new * 1e3
        lb_history.append(lb_ms)

        print(f"迭代 {k:2d} | UB = {ub:.4f} ms | LB = {lb_ms:.4f} ms | 配对: {matching_new}")
        # 打印当前配对的实际E_N
        for pair, en in E_N_current.items():
            r_val = current_redundancy.get(pair, current_redundancy.get((pair[1], pair[0]), 0))
            print(f"         {pair}: E[N]={en:.2f}槽, r={r_val:.2f}")

        current_matching = matching_new
        current_redundancy = {}
        for (i, j) in current_matching:
            key = (i, j) if (i, j) in redundancy_all else (j, i)
            current_redundancy[(i, j)] = redundancy_all.get(key, 1.0)

        # if k >= 2 and abs(lb_history[-1] - lb_history[-2]) < EPS:
        #     print(f"\n收敛于第 {k} 轮迭代")
        #     break

    print("\n最终配对方案:")
    for (i, j) in current_matching:
        r = current_redundancy.get((i, j), current_redundancy.get((j, i), '?'))
        print(f"  节点{i} ← 节点{j}, 冗余量 r = {r:.2f}")

    return lb_history, ub_history, current_matching


# ─── 绘图 ────────────────────────────────────────────────────────────────────

def plot_convergence(lb_history, ub_history):
    fig, ax = plt.subplots(figsize=(8, 5))
    iters_lb = range(len(lb_history))
    iters_ub = range(1, len(ub_history) + 1)
    ax.plot(iters_lb, lb_history, 'b-o', label='LB（配对阈值）', markersize=5)
    ax.plot(iters_ub, ub_history, 'r-s', label='UB（蒙特卡洛估计）', markersize=5)
    ax.set_xlabel('迭代轮次')
    ax.set_ylabel('期望最大完成时延 (ms)')
    ax.set_title('LB 与 UB 收敛曲线（8节点场景）')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('convergence.png', dpi=150)
    print("\n收敛曲线已保存至 convergence.png")
    plt.show()


if __name__ == '__main__':
    np.random.seed(42)
    lb_hist, ub_hist, final_matching = run_simulation()
    plot_convergence(lb_hist, ub_hist)
