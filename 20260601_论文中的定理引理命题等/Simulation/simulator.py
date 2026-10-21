import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import time
import random
from scipy.stats import expon

# ————场景参数——————————————————————

D = 10
N_TAU = 30
TAU = 1         # time slot (ms)
L = 2           # number of channels
MAX_ITER = 20   # maximum number of iterations

# ————性能参数——————————————————————

P_SUCCESS = 1.0  # 固定成功传输概率

# ————节点类———————————————————————————

class Node:
    def __init__(self, id, m, theta, mu):
        self.id = id
        self.m = m         # 数据量(GB)
        self.theta = theta # 单位数据计算时延(s/GB)
        self.mu = mu       # 拖尾系数

    def __repr__(self):
        return f"Node{self.id}(m={self.m:.2f}, theta={self.theta:.2f}, mu={self.mu:.2f})"

# ————链路类（简化版）———————————————————————————

class Link:
    def __init__(self, node_i, node_j):
        self.node_i = node_i  # 源节点
        self.node_j = node_j  # 目的节点
        self.success_prob = P_SUCCESS  # 固定成功概率

    def __repr__(self):
        return f"Link({self.node_i.id}->{self.node_j.id}, prob={self.success_prob:.3f})"

# ————网络类（简化版）———————————————————————————

class Network:
    def __init__(self, nodes):
        self.nodes = nodes
        self.links = []
        self.adjacency_matrix = None  # 邻接矩阵（全连接）

    def build_topology(self):
        for i in range(len(self.nodes)):
            for j in range(i + 1, len(self.nodes)):
                node_i = self.nodes[i]
                node_j = self.nodes[j]
                link = Link(node_i, node_j)
                self.links.append(link)

        self.adjacency_matrix = np.ones((len(self.nodes), len(self.nodes)), dtype=int)
        np.fill_diagonal(self.adjacency_matrix, 0)

    def get_link(self, i, j):
        for link in self.links:
            if (link.node_i.id == i and link.node_j.id == j) or \
               (link.node_i.id == j and link.node_j.id == i):
                return link
        return None

    def print_topology(self):
        print("\n========== 网络拓扑信息 ==========")
        print(f"节点数量: {len(self.nodes)}")
        print(f"链路数量: {len(self.links)}")
        print("连接关系: 全连接")
        print("\n节点信息:")
        for node in self.nodes:
            print(f"  {node}")

# ————计算模型函数———————————————————————————

def sample_compute_latency(data_size, theta, mu):
    base_time = data_size * theta
    random_fluctuation = np.random.exponential(scale=1/mu)
    return base_time + random_fluctuation

# ————通信模型函数（简化版）———————————————————————————

def calculate_transmission_slots(r_ij, success_prob=P_SUCCESS, max_slots=N_TAU):
    if success_prob <= 0:
        return max_slots
    expected_slots = r_ij / success_prob
    return int(np.ceil(expected_slots))

# ————权重计算函数（基于系统模型）———————————————————————————

def calculate_pair_weight(node_i, node_j, r_ij=None):
    m_i = node_i.m
    m_j = node_j.m
    theta_i = node_i.theta
    theta_j = node_j.theta
    mu_i = node_i.mu
    mu_j = node_j.mu

    if r_ij is None:
        r_ij = m_j / 2  # 简单默认值

    expected_N_ij = r_ij / P_SUCCESS  # 因为成功概率为1

    def expected_total_delay():
        T_i_red_mean = r_ij * theta_i + 1 / mu_i
        T_j_mean = m_j * theta_j + 1 / mu_j
        T_j_red_mean = (m_j - r_ij) * theta_j + 1 / mu_j

        if expected_N_ij * TAU <= m_i * theta_i:
            delay_i = m_i * theta_i + T_i_red_mean
        else:
            delay_i = expected_N_ij * TAU + T_i_red_mean

        return min(max(delay_i, T_j_red_mean), T_j_mean)

    return expected_total_delay()

# ————独立信道假设下的最优冗余比例计算———————————————————————————

def calculate_optimal_redundancy_independent(node_i, node_j):
    m_i = node_i.m
    m_j = node_j.m
    theta_i = node_i.theta
    theta_j = node_j.theta
    mu_i = node_i.mu
    mu_j = node_j.mu

    def expected_total_delay(r_ij):
        if r_ij < 0 or r_ij >= m_j:
            return float('inf')

        expected_N = r_ij / P_SUCCESS  # 成功概率为1

        T_i_red_mean = r_ij * theta_i + 1 / mu_i
        T_j_mean = m_j * theta_j + 1 / mu_j
        T_j_red_mean = (m_j - r_ij) * theta_j + 1 / mu_j

        if expected_N * TAU <= m_i * theta_i:
            delay_i = m_i * theta_i + T_i_red_mean
        else:
            delay_i = expected_N * TAU + T_i_red_mean


        return min(max(delay_i, T_j_red_mean), T_j_mean)

    best_r = 0
    best_delay = float('inf')

    # best_r应该是0到m_j之间的值，并且是一个整数

    for r_test in range(0, m_j):
        delay = expected_total_delay(r_test)
        if delay < best_delay:
            best_delay = delay
            best_r = r_test

    return best_r

# ————二分图查找法获取最优配对方案———————————————————————————

def find_optimal_matching(weight_matrix):
    n = len(weight_matrix)
    if n % 2 != 0:
        print("警告: 节点数为奇数，无法完全配对")
        return []

    G = nx.Graph()
    for i in range(n):
        for j in range(i + 1, n):
            if weight_matrix[i][j] < float('inf'):
                G.add_edge(i, j, weight=weight_matrix[i][j])

    matching = nx.min_weight_matching(G)

    pairs = []
    matched = set()
    for u, v in matching:
        if u not in matched and v not in matched:
            pairs.append((u, v))
            matched.add(u)
            matched.add(v)

    return pairs

# ————MDP求解最优信道分配（简化版）———————————————————————————



# ————仿真主函数———————————————————————————

def initialize_simulation():
    print("========== 初始化仿真环境 ==========")

    nodes = []
    D = 16
    # 节点参数，16节点
    m = [8, 13, 7, 12, 10, 16, 7, 7, 10, 10,12,7,6,15,14,13]
    #随机生成theta
    theta = [random.uniform(0.5, 1.5) for _ in range(D)]
    
    mu = [0.8, 0.6, 0.6, 0.4, 0.6, 0.6, 0.4, 0.6, 0.6, 0.4, 0.6, 0.6, 0.4, 0.6, 0.6, 0.4, 0.6, 0.6]
    
    # 生成节点
    for i in range(D):
        node = Node(id=i, m=m[i], theta=theta[i], mu=mu[i])
        nodes.append(node)

    network = Network(nodes)
    network.build_topology()
    network.print_topology()

    print("\n========== 计算最优冗余比例（独立信道假设）==========")
    redundancy_matrix = np.zeros((D, D))
    weight_matrix = np.zeros((D, D))

    for i in range(D):
        for j in range(i + 1, D):
            node_i = nodes[i]
            node_j = nodes[j]
            
            optimal_r = calculate_optimal_redundancy_independent(node_i, node_j)
            redundancy_matrix[i][j] = optimal_r
            redundancy_matrix[j][i] = -optimal_r

            weight = calculate_pair_weight(node_i, node_j, optimal_r)
            weight_matrix[i][j] = weight
            weight_matrix[j][i] = weight
            print(f"  配对 ({i}, {j}): 最优冗余比例 = {optimal_r:.4f}, 权重 = {weight:.4f}")

    print("\n========== 二分图查找法获取最优配对 ==========")
    # 写一个迭代，每次迭代最优方案权重+6，被加过的不用加了，直到最大迭代次数
    visited_pairs = set()
    max_weights = []
    for _ in range(20):
        print(f"第 {_} 次迭代") 
        pairs = find_optimal_matching(weight_matrix)
        print(f"最优配对方案: {pairs}")
        max_weight = 0
        for pair in pairs:
            i, j = pair
            print(f"  配对 ({i}, {j}): 冗余比例 r_{i}{j} = {redundancy_matrix[i][j]:.4f}, 权重 = {weight_matrix[i][j]:.4f}")
            max_weight = max(max_weight, weight_matrix[i][j])

            # 只对visited_pairs中没有的配对加权重
            if (i, j) not in visited_pairs:
                weight_matrix[i][j] += 6
            if (j, i) not in visited_pairs:
                weight_matrix[j][i] += 6    
            # 记录已加过权重的配对，避免重复加
            visited_pairs.add((i, j))
            visited_pairs.add((j, i))
        # 记录该轮迭代最优方案最大权重
        max_weights.append(max_weight)
    print(max_weights)
    plt.plot(max_weights)
    plt.show()

            


    # print("\n========== MDP求解最优信道分配 ==========")
    # mdp_allocator = MDPChannelAllocator(network, pairs, redundancy_matrix, N_TAU)
    # policy = mdp_allocator.solve()
    policy = None

    return network, nodes, pairs, redundancy_matrix, policy

# ————主程序入口———————————————————————————

if __name__ == "__main__":
    print("=" * 60)
    print("面向分布式学习的通信-计算协同任务调度优化仿真")
    print("=" * 60)

    network, nodes, pairs, redundancy_matrix, policy = initialize_simulation()
