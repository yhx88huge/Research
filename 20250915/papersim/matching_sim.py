import numpy as np
import networkx as nx
import time
import matplotlib.pyplot as plt

np.random.seed(32101)


class worker:
    def __init__(self, c, mu):
        self.c = c
        self.mu = mu
        self.d = 0

    def set_data(self, d):
        self.d = d


def get_R(w1: worker, w2: worker):
    c1 = w1.c
    c2 = w2.c
    d1 = w1.d
    d2 = w2.d
    mu1 = w1.mu
    mu2 = w2.mu
    x1 = ((2 * c1 * d2 + c2 * d2) * (mu1 + mu2)) / (2 * c1 * d2 * (mu1 + 2 * mu2))
    r = (np.log(x1) - mu2 * (c1 * d1 - c2 * d2)) / (mu2 * d2 * (c1 + c2))
    return r


def get_time(w1: worker, w2: worker, r: float):
    mu1 = w1.mu
    mu2 = w2.mu
    c1 = w1.c
    c2 = w2.c
    d1 = w1.d
    d2 = w2.d
    h = (1 / mu2 + c2 * d2) - mu1 * np.exp(-mu2 * (c1 * (d1 + d2 * r) - c2 * d2)) / (
            mu2 * (mu1 + mu2)) + mu1 * np.exp(-mu2 * (2 * c1 * (d1 + d2 * r) - c2 * (2 * d2 - d2 * r))) / (
                2 * mu2 * (mu1 + 2 * mu2))
    return h


# 找到n个节点所有可能的配对，返回所有配对的时间最大值中的最小值,一共(n-1)!!个配对
def uniform_match(w: list):
    n = len(w)
    if n % 2 != 0:
        raise ValueError("节点数量必须为偶数。")
    pairs_list = []

    def generate_pairs(remaining_workers, current_pairs):
        if not remaining_workers:
            pairs_list.append(current_pairs[:])
            return
        first_worker = remaining_workers[0]
        for i in range(1, len(remaining_workers)):
            second_worker = remaining_workers[i]
            new_pairs = current_pairs + [(first_worker, second_worker)]
            new_remaining = remaining_workers[1:i] + remaining_workers[i + 1:]
            generate_pairs(new_remaining, new_pairs)

    generate_pairs(w, [])
    print(f"总配对数量为: {len(pairs_list)}")

    max_times = []
    for pairs in pairs_list:
        times = []
        for w1, w2 in pairs:
            r = get_R(w1, w2)
            time = get_time(w1, w2, r)
            times.append(time)
        max_times.append(max(times))
    return min(max_times)

# 二分查找寻找最优配对
def optimal_match(w: list):
    n = len(w)
    if n % 2 != 0:
        raise ValueError("节点数量必须为偶数。")

    # 构建图，计算所有边的权重
    G = nx.Graph()
    for i in range(n):
        for j in range(i + 1, n):
            r = get_R(w[i], w[j])
            t = get_time(w[i], w[j], r)
            G.add_edge(i, j, weight=t)

    # 二分查找
    t_left = min([data['weight'] for _, _, data in G.edges(data=True)])
    t_right = max([data['weight'] for _, _, data in G.edges(data=True)])
    while t_right - t_left > 1e-6:
        t_mid = (t_left + t_right) / 2
        # 生成子图
        G_mid = nx.Graph()
        for u, v, data in G.edges(data=True):
            if data['weight'] <= t_mid:
                G_mid.add_edge(u, v, weight=data['weight'])

        # 寻找最大匹配
        for i in range(int(np.ceil(n*n*n/500))):
            M = nx.max_weight_matching(G_mid, maxcardinality=True)
            if len(M) * 2 >= n - 1:
                t_right = t_mid
            else:
                t_left = t_mid

    return t_right

# 启发式算法：根据 mu 排序后首尾相连配对
def heuristic_match(w: list):
    n = len(w)
    if n % 2 != 0:
        raise ValueError("节点数量必须为偶数。")

    sorted_workers = sorted(w, key=lambda x: x.mu)
    pairs = []
    for i in range(n // 2):
        pairs.append((sorted_workers[i], sorted_workers[n - i - 1]))

    max_times = []
    for w1, w2 in pairs:
        r = get_R(w2, w1)
        time = get_time(w2, w1, r)
        max_times.append(time)

    return max(max_times)

if __name__ == '__main__':
    # 设置任务总量
    d = 20
    uniform_times = []
    optimal_times = []
    heuristic_times = []
    uniform_delays = []
    optimal_delays = []
    heuristic_delays = []
    node_counts = [10, 12, 14, 16]
    for n in node_counts:
        w = []
        # 初始化n个节点
        for i in range(n):
            # 随机生成c, mu
            c = np.random.uniform(2, 4)
            mu = np.random.uniform(0.2, 1.5)
            w.append(worker(c, mu))
        for i in range(n):
            # 根据c的值，计算d，按照c的比例分配
            w[i].set_data(d * w[i].c / sum([w[j].c for j in range(n)]))

        # 常规匹配算法
        start_time_uniform = time.time()
        min_time_uniform = uniform_match(w)
        delta_time_uniform = time.time() - start_time_uniform
        uniform_times.append(delta_time_uniform)
        uniform_delays.append(min_time_uniform)
        print(f"当n = {n}时，常规匹配算法的时间为: {delta_time_uniform}秒")
        print(f"当n = {n}时，常规匹配所有配对方案中的最小时间为: {min_time_uniform}")

        # 最优匹配算法
        start_time_optimal = time.time()
        min_time_optimal = optimal_match(w)
        delta_time_optimal = time.time() - start_time_optimal
        optimal_times.append(delta_time_optimal)
        optimal_delays.append(min_time_optimal)
        print(f"当n = {n}时，最优匹配算法的时间为: {delta_time_optimal}秒")
        print(f"当n = {n}时，最优配对方案中的最小时间为: {min_time_optimal}")
        
        # 启发式匹配算法
        start_time_heuristic = time.time()
        min_time_heuristic = heuristic_match(w)
        delta_time_heuristic = time.time() - start_time_heuristic
        heuristic_times.append(delta_time_heuristic)
        heuristic_delays.append(min_time_heuristic)
        print(f"当n = {n}时，启发式匹配算法的时间为: {delta_time_heuristic}秒")
        print(f"当n = {n}时，启发式配对方案中的最小时间为: {min_time_heuristic}")

# 绘制算法消耗时间随节点数量变化柱状图
    bar_width = 0.25
    index = np.arange(len(node_counts))
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.figure(figsize=(7, 5))
    # plt.bar(index, uniform_times, bar_width, label='Uniform Match')
    # plt.bar(index + bar_width, optimal_times, bar_width, label='Optimal Match')
    # plt.bar(index + 2 * bar_width, heuristic_times, bar_width, label='Heuristic Match')
    # 改成折线图，加上标签
    plt.plot(node_counts, uniform_times, marker='o', linestyle='-', label='Uniform Match')
    plt.plot(node_counts, optimal_times, marker='^', linestyle='-', label='Optimal Match')
    plt.plot(node_counts, heuristic_times, marker='s', linestyle='-', label='Heuristic Match')
    plt.xlabel('节点数量')
    plt.ylabel('算法消耗时间 (秒)')
    plt.title('算法消耗时间随节点数量变化曲线')
    plt.legend()
    plt.grid(True)
    plt.savefig('算法消耗时间随节点数量变化曲线.png')
    plt.show()

    # 绘制最优时延随节点数量变化柱状图
    plt.bar(index, uniform_delays, bar_width, label='Uniform Match')
    plt.bar(index + bar_width, optimal_delays, bar_width, label='Optimal Match')
    plt.bar(index + 2 * bar_width, heuristic_delays, bar_width, label='Heuristic Match')
    plt.xlabel('节点数量')
    plt.ylabel('优化时延')
    plt.title('优化时延随节点数量变化图')
    plt.xticks(index + bar_width, node_counts)
    plt.legend()
    plt.tight_layout()
    plt.savefig('最优时延随节点数量变化图.png')
    plt.show()
    