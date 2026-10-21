import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import time
import random
from scipy.stats import expon

seed = 42
np.random.seed(seed)

def runtime_model(d, c, mu):
    """
    计算节点执行任务的时间
    d: 任务数据量(GB)
    返回: 执行时间(s)
    """
    base_time = c * d
    random_fluctuation = expon.rvs(scale=1/mu) # 指数分布采样
    
    return base_time + random_fluctuation

class worker:
    def __init__(self, c, mu):
        self.c = c
        self.mu = mu
        self.d = 0
        
    def set_data(self, d):
        self.d = d
        
    def get_time(self):
        return runtime_model(self.d, self.c, self.mu)
    

def CalR(w1: worker, w2: worker):
    c1 = w1.c
    c2 = w2.c
    d1 = w1.d
    d2 = w2.d
    mu1 = w1.mu
    mu2 = w2.mu
    x1 = ((2 * c1 * d2 + c2 * d2) * (mu1 + mu2)) / (2 * c1 * d2 * (mu1 + 2 * mu2))
    r = (np.log(x1) - mu2 * (c1 * d1 - c2 * d2)) / (mu2 * d2 * (c1 + c2))
    return r

def get_redudant_time(w1:worker, w2:worker, r):
    t0 = w1.get_time()
    w1.set_data(w1.d + r * w2.d)
    w3 = w2
    w2.set_data(w2.d - r * w2.d)
    t1 = w1.get_time()
    t2 = w2.get_time()
    t3 = w3.get_time()
    return max(min(max(t1,t2), t3),t0)

"""
baseline:
1.BSP
2.DBS
3.RRP
4.Proposed
"""
class HeterogeneousComputingSimulator:
    Iteration = 1000
    def __init__(self, num_nodes=8, total_data=8):
        self.num_nodes = num_nodes    # 节点数量
        self.total_data = total_data    # 总数据量(GB)
        self.base_data = total_data / num_nodes    # 基础数据分配
        self.w = []
        # self.c = [0 for _ in range(num_nodes)]
        # self.mu = [0 for _ in range(num_nodes)]
        
    def set_param(self, c:list, mu:list):
        """初始化节点参数并分类节点性能"""
        if len(c) != self.num_nodes or len(mu) != self.num_nodes:
            raise ValueError("参数列表长度必须与节点数量一致")
        self.w = [worker(c[i], mu[i]) for i in range(self.num_nodes)] 
            
    # 第一种方案，无冗余，按照基础数据分配，返回时延列表
    def BSP(self, iterations=Iteration):
        total_delays = []
        # 分配数据
        for i in range(self.num_nodes):
            self.w[i].set_data(self.base_data)
        np.random.seed(seed)
        for _ in range(iterations):
            # 每个节点处理基础数据量的时延
            delays = [self.w[i].get_time() for i in range(self.num_nodes)]
            # 总时延由最慢的节点决定
            total_delays.append(max(delays))
            
        return total_delays
    
    # 第二种方案，根据计算能力c分配数据
    def DBS(self, iterations=Iteration):
        total_delays = []
        # # 分配数据
        # capacities = [1/worker.c for worker in self.w]
        # capacitiy_sum = sum(capacities)
        # for i in range(self.num_nodes):
        #     # 按计算能力比例分配数据
        #     data = self.total_data * capacities[i] / capacitiy_sum
        #     self.w[i].set_data(data)
        # 分配数据
        sum_c = 0
        sum_mu = 0
        for i in range(self.num_nodes):
            sum_c += 1/self.w[i].c
            sum_mu += 1/(self.w[i].c * self.w[i].mu)
        for i in range(self.num_nodes):
            data = ((sum_mu + self.total_data)/(sum_c)-1/self.w[i].mu)/self.w[i].c
            self.w[i].set_data(data)
        np.random.seed(seed)
        # 获取计算时延
        for _ in range(iterations):
            delays = [self.w[i].get_time() for i in range(self.num_nodes)]
            # 总时延由最慢的节点决定
            total_delays.append(max(delays))
        
        return total_delays
    
    # 第三种方案：随机配对
    def RRC(self, iterations=Iteration):
        total_delays = []
        # 分配数据
        sum_c = 0
        sum_mu = 0
        for i in range(self.num_nodes):
            sum_c += 1/self.w[i].c
            sum_mu += 1/(self.w[i].c * self.w[i].mu)
        for i in range(self.num_nodes):
            data = ((sum_mu + self.total_data)/(sum_c)-1/self.w[i].mu)/self.w[i].c
            self.w[i].set_data(data)
        np.random.seed(seed)
        # 获取计算时延
        for _ in range(iterations):
            if self.num_nodes == 2:
                pairs = [(self.w[0], self.w[1])]
            else:
                # 获得随机配对
                shuffled = self.w.copy()
                random.shuffle(shuffled)
                pairs = []
                for i in range(0, len(shuffled), 2):
                    pairs.append((shuffled[i], shuffled[i+1]))
            initial_delays = []
            for (w1, w2) in pairs:
                r = CalR(w1, w2)
                initial_delays.append(get_redudant_time(w1, w2, r))
            total_delays.append(max(initial_delays))
        
        return total_delays
    
    # 第四种方案：Proposed（带冗余计算的方案）
    def Proposed(self, iterations=Iteration):
        total_delays = []
        # 分配数据
        sum_c = 0
        sum_mu = 0
        for i in range(self.num_nodes):
            sum_c += 1/self.w[i].c
            sum_mu += 1/(self.w[i].c * self.w[i].mu)
        for i in range(self.num_nodes):
            data = ((sum_mu + self.total_data)/(sum_c)-1/self.w[i].mu)/self.w[i].c
            self.w[i].set_data(data)
        # 获取配对方案
        pairs_list = []
        def generate_pairs(remaining_w, current_pairs):
            if not remaining_w:
                pairs_list.append(current_pairs[:])
                return
            first_w = remaining_w[0]
            for i in range(1, len(remaining_w)):
                second_w = remaining_w[i]
                new_pairs = current_pairs + [(first_w, second_w)]
                new_remaining = remaining_w[1:i] + remaining_w[i+1:]
                generate_pairs(new_remaining, new_pairs)
        
        generate_pairs(self.w, [])
        np.random.seed(seed)
        # 获取计算时延
        for _ in range(iterations):
            schem_delays = []
            for pairs in pairs_list:
                initial_delays = []
                for (w1, w2) in pairs:
                    r = CalR(w1, w2)
                    initial_delays.append(get_redudant_time(w1, w2, r))
                schem_delays.append(max(initial_delays))
            total_delays.append(min(schem_delays))
        
        return total_delays


# 定义绘制累积分布函数的函数
def plot_cdf(data, label, color=None, add_99line=True):
    # 对数据进行排序
    sorted_data = np.sort(data)
    # 计算累积概率
    cdf = np.arange(0, len(sorted_data)) / len(sorted_data)
    # 绘制CDF曲线
    plt.plot(sorted_data, cdf, label=label, color=color, linewidth=1.5)
    
    # 在99%概率处添加竖线（第990个数据点）
    if add_99line and len(sorted_data) >= 990:
        value_99 = sorted_data[989]
        plt.axvline(x=value_99, ymin=0, ymax=0.942857, color=color, linestyle='--', linewidth=1)
        # plt.text(value_99, 0.95, f'{value_99:.2f}s', color=color, va='top', rotation=90)

# 运行仿真
if __name__ == "__main__":
    ### 累积分布曲线CDF
    simulator = HeterogeneousComputingSimulator(num_nodes=4, total_data=4)
    # 设置节点参数
    c = [2, 3, 3, 4]
    mu = [0.8, 0.6, 0.6, 0.4]
    
    # c = [2, 3]
    # mu = [0.8, 0.6]
    
    # c = [1.5,2, 2, 3, 3, 4]
    # mu = [0.8, 0.7, 0.8, 0.6, 0.6, 0.4]
        
    simulator.set_param(c, mu)
    l1 = simulator.BSP()
    l2 = simulator.DBS()
    l3 = simulator.RRC()
    l4 = simulator.Proposed()

    plot_cdf(l1, "BSP", color='blue', add_99line=True)
    plot_cdf(l2, "DBS", color='orange', add_99line=True)
    plot_cdf(l3, "RRC", color='green', add_99line=True)
    plot_cdf(l4, "Proposed", color='red', add_99line=True)
    plt.axhline(y=0.99, color='purple', linestyle='--', alpha=0.7, linewidth=1)
    plt.text(x=plt.xlim()[0], y=0.99-0.03, s='0.99', va='center', ha='right', color='purple')
    plt.xlabel("The Computation Latency (s)")
    plt.ylabel("Cumulative Distribution Function")
    plt.ylim([0, 1.05])
    plt.xlim([0, 25])
    plt.grid(linestyle='--')
    plt.legend(framealpha=1)
    plt.savefig("cdf.pdf", format='pdf', dpi=300, bbox_inches='tight')
    print("完成")
    
    ### 时延性能比较 +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    num_nodes = [2,4,6,8]
    T1 = []
    T2 = []
    T3 = []
    T4 = []
    # 设置节点参数
    # c0 = [2, 2, 3, 4, 5, 5, 6, 7]
    # mu0 = [0.8, 0.6, 0.6, 0.4, 0.4, 0.4, 0.3, 0.2]
    c0 = [4,3,3,2, 2, 1.5, 1.5, 1]
    mu0 = [0.4,0.6,0.6,0.8, 0.7, 0.8, 0.8, 0.9]
    for i in num_nodes:
        simulator = HeterogeneousComputingSimulator(num_nodes=i, total_data=4)
        c = c0[0:i]
        mu = mu0[0:i]
        simulator.set_param(c, mu)
        l1 = simulator.BSP()
        l2 = simulator.DBS()
        l3 = simulator.RRC()
        l4 = simulator.Proposed()

        T1.append(sum(l1)/len(l1))
        T2.append(sum(l2)/len(l2))
        T3.append(sum(l3)/len(l3))
        T4.append(sum(l4)/len(l4))
        print("完成")
    
    x = np.arange(len(num_nodes))
    width = 0.2  # 单个柱子的宽度

    # 创建画布
    plt.figure(figsize=(8, 6))

    plt.grid(alpha=0.3, color='gray', zorder=1)
    bar1 = plt.bar(x - 1.5*width, T1, width - 0.02, edgecolor='black', linewidth=0.5,label='BSP', zorder=2)  # T1：左1
    bar2 = plt.bar(x - 0.5*width, T2, width - 0.02, edgecolor='black', linewidth=0.5,label='DBS', zorder=2)  # T2：左2
    bar3 = plt.bar(x + 0.5*width, T3, width - 0.02, edgecolor='black', linewidth=0.5,label='RRC', zorder=2)  # T3：右2
    bar4 = plt.bar(x + 1.5*width, T4, width - 0.02, edgecolor='black', linewidth=0.5,label='Proposed', zorder=2)  # T4：右1
    
    plt.xticks(x, num_nodes, fontsize=11)
    
    plt.xlabel("Number of CPN Servers")
    plt.ylabel("Average Computation Latency (s)")
    plt.legend(fontsize=11, loc='upper right')

    plt.savefig("performance.pdf",format='pdf', dpi=300, bbox_inches='tight')

    
    ### 不同平均性能系数下的比较+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    
    
    
    