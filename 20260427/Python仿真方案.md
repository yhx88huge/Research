# 面向分布式学习的通信-计算协同任务调度优化仿真方案

## 1. 仿真目标

本仿真方案基于系统模型与算法文档，实现包含通信建模的分布式学习任务调度优化仿真。通过蒙特卡洛模拟，评估不同调度策略下的系统时延性能，验证通信-计算协同优化的效果。

## 2. 仿真架构

### 2.1 核心模块

| 模块 | 功能 | 文件 |
|------|------|------|
| 通信模型 | 实现信道分配、传输概率计算、时变冲突图等 | `communication_model.py` |
| 计算模型 | 实现节点计算时延、数据冗余处理等 | `computation_model.py` |
| 优化算法 | 实现MDP信道分配、冗余配对优化等 | `optimization.py` |
| 主仿真 | 集成各模块，执行蒙特卡洛模拟 | `simulation.py` |
| 工具函数 | 提供辅助功能 | `utils.py` |

### 2.2 数据结构

#### 2.2.1 节点参数

```python
class Node:
    def __init__(self, node_id, data_size, compute_latency, mu, tx_power, coordinates):
        self.node_id = node_id  # 节点ID
        self.data_size = data_size  # 数据量(GB)
        self.compute_latency = compute_latency  # 单位数据计算时延(s/GB)
        self.mu = mu  # 拖尾系数
        self.tx_power = tx_power  # 发送功率(W)
        self.coordinates = coordinates  # 节点坐标 (x, y)
```

#### 2.2.2 通信链路

```python
class Link:
    def __init__(self, source, destination, distance, channel_gain):
        self.source = source  # 源节点
        self.destination = destination  # 目的节点
        self.distance = distance  # 距离(m)
        self.channel_gain = channel_gain  # 信道增益
        self.rsrp = 0  # 参考接收功率
        self.success_prob = 0  # 成功传输概率
```

#### 2.2.3 网络拓扑

```python
class Network:
    def __init__(self, nodes, channels):
        self.nodes = nodes  # 节点列表
        self.channels = channels  # 信道数量
        self.links = []  # 链路列表
        self.conflict_graphs = []  # 时变冲突图列表
        self.connected_graph = None  # 固有连通图
```

## 3. 核心功能实现

### 3.1 通信建模

#### 3.1.1 参考接收功率计算

```python
def calculate_rsrp(tx_power, distance, channel_gain, alpha=4.0):
    """
    计算参考接收功率
    tx_power: 发送功率(W)
    distance: 距离(m)
    channel_gain: 信道增益
    alpha: 路径损耗指数
    """
    # 路径损耗模型: PL = 10*alpha*log10(distance) + 20*log10(frequency) + constant
    # 简化模型，直接计算接收功率
    path_loss = 10 * alpha * np.log10(distance) if distance > 0 else 0
    rsrp = 10 * np.log10(tx_power * channel_gain) - path_loss
    return rsrp
```

#### 3.1.2 成功传输概率计算

```python
def calculate_success_prob(snr, bandwidth, slot_duration, packet_size):
    """
    计算成功传输概率
    snr: 信噪比
    bandwidth: 带宽(Hz)
    slot_duration: 时隙时长(s)
    packet_size: 数据包大小(bits)
    """
    capacity = bandwidth * slot_duration * np.log2(1 + snr)
    return 1.0 if capacity > packet_size else 0.0
```

#### 3.1.3 时变冲突图生成

```python
def generate_conflict_graph(links, time_slot):
    """
    生成时变冲突图
    links: 链路列表
    time_slot: 当前时隙
    """
    # 简化模型：基于链路距离生成冲突图
    # 实际应用中可根据具体场景设计更复杂的冲突模型
    conflict_graph = {}
    for i, link1 in enumerate(links):
        conflict_graph[i] = []
        for j, link2 in enumerate(links):
            if i != j:
                # 检查是否存在冲突
                if check_conflict(link1, link2, time_slot):
                    conflict_graph[i].append(j)
    return conflict_graph
```

### 3.2 计算建模

#### 3.2.1 计算时延采样

```python
def sample_compute_latency(data_size, compute_latency, mu):
    """
    采样计算时延（移位指数分布）
    data_size: 数据量(GB)
    compute_latency: 单位数据计算时延(s/GB)
    mu: 拖尾系数
    """
    base_time = data_size * compute_latency
    random_fluctuation = np.random.exponential(scale=1/mu)
    return base_time + random_fluctuation
```

#### 3.2.2 数据冗余处理

```python
def process_redundant_data(node, redundant_data):
    """
    处理冗余数据
    node: 节点对象
    redundant_data: 冗余数据量(GB)
    """
    # 计算处理冗余数据的时延
    return sample_compute_latency(redundant_data, node.compute_latency, node.mu)
```

### 3.3 优化算法

#### 3.3.1 MDP信道分配

```python
class MDPChannelAllocator:
    def __init__(self, network, time_horizon):
        self.network = network
        self.time_horizon = time_horizon
        self.value_function = {}
    
    def solve(self):
        """
        使用值迭代法求解MDP
        """
        # 初始化价值函数
        self._initialize_value_function()
        
        # 逆向迭代
        for n in range(self.time_horizon - 1, 0, -1):
            for state in self._get_possible_states(n):
                self.value_function[n][state] = self._minimize_cost(state, n)
        
        return self._extract_policy()
```

#### 3.3.2 冗余配对优化

```python
def optimize_redundant_pairs(nodes, links):
    """
    优化冗余配对
    nodes: 节点列表
    links: 链路列表
    """
    # 构建加权图
    graph = {}
    for i, node1 in enumerate(nodes):
        graph[i] = {}
        for j, node2 in enumerate(nodes):
            if i != j:
                # 计算边权重（期望总时延）
                weight = calculate_expected_delay(node1, node2, links)
                graph[i][j] = weight
    
    # 使用二分法图搜索找到最优配对
    return find_optimal_matching(graph)
```

## 4. 仿真流程

### 4.1 初始化

1. 生成网络拓扑，包括节点和链路
2. 计算节点间的参考接收功率，构建固有连通图
3. 初始化仿真参数（蒙特卡洛迭代次数、时隙数等）

### 4.2 蒙特卡洛模拟

对于每次迭代：
1. 生成时变冲突图序列
2. 执行优化算法：
   a. P1：MDP求解最优信道分配
   b. P2：闭式冗余更新与二分法图配对
3. 模拟传输过程：
   a. 根据信道分配策略分配信道
   b. 随机采样传输是否成功
   c. 记录传输完成所需时隙数
4. 模拟计算过程：
   a. 采样节点计算时延
   b. 处理冗余数据
5. 计算总时延：
   a. 考虑计算-通信并行机制
   b. 取所有节点中的最大时延

### 4.3 结果分析

1. 计算平均总时延
2. 绘制CDF曲线
3. 分析不同参数下的性能表现

## 5. 仿真参数设置

| 参数 | 描述 | 默认值 |
|------|------|--------|
| num_nodes | 节点数量 | 8 |
| num_channels | 信道数量 | 4 |
| total_data | 总数据量(GB) | 8 |
| tx_power | 发送功率(W) | 1.0 |
| bandwidth | 带宽(MHz) | 10 |
| slot_duration | 时隙时长(ms) | 1 |
| packet_size | 数据包大小(kb) | 100 |
| rsrp_threshold | RSRP阈值(dBm) | -100 |
| monte_carlo_iterations | 蒙特卡洛迭代次数 | 1000 |
| time_horizon | 时间 horizon（时隙数） | 100 |

## 6. 代码实现

### 6.1 communication_model.py

```python
import numpy as np

class Link:
    def __init__(self, source, destination, distance, channel_gain):
        self.source = source
        self.destination = destination
        self.distance = distance
        self.channel_gain = channel_gain
        self.rsrp = 0
        self.success_prob = 0

def calculate_rsrp(tx_power, distance, channel_gain, alpha=4.0):
    path_loss = 10 * alpha * np.log10(distance) if distance > 0 else 0
    rsrp = 10 * np.log10(tx_power * channel_gain) - path_loss
    return rsrp

def calculate_snr(tx_power, distance, channel_gain, noise_power, alpha=4.0):
    path_loss = 10 ** (0.1 * (10 * alpha * np.log10(distance) if distance > 0 else 0))
    received_power = tx_power * channel_gain / path_loss
    snr = received_power / noise_power
    return snr

def calculate_success_prob(snr, bandwidth, slot_duration, packet_size):
    capacity = bandwidth * slot_duration * np.log2(1 + snr)
    return 1.0 if capacity > packet_size else 0.0

def generate_conflict_graph(links, time_slot):
    conflict_graph = {}
    for i, link1 in enumerate(links):
        conflict_graph[i] = []
        for j, link2 in enumerate(links):
            if i != j:
                # 简化冲突检测：如果链路距离较近则认为存在冲突
                distance = np.sqrt((link1.source.coordinates[0] - link2.source.coordinates[0])**2 + 
                                 (link1.source.coordinates[1] - link2.source.coordinates[1])**2)
                if distance < 50:
                    conflict_graph[i].append(j)
    return conflict_graph
```

### 6.2 computation_model.py

```python
import numpy as np

class Node:
    def __init__(self, node_id, data_size, compute_latency, mu, tx_power, coordinates):
        self.node_id = node_id
        self.data_size = data_size
        self.compute_latency = compute_latency
        self.mu = mu
        self.tx_power = tx_power
        self.coordinates = coordinates

def sample_compute_latency(data_size, compute_latency, mu):
    base_time = data_size * compute_latency
    random_fluctuation = np.random.exponential(scale=1/mu)
    return base_time + random_fluctuation

def process_redundant_data(node, redundant_data):
    return sample_compute_latency(redundant_data, node.compute_latency, node.mu)
```

### 6.3 optimization.py

```python
import numpy as np
import networkx as nx

class MDPChannelAllocator:
    def __init__(self, network, time_horizon):
        self.network = network
        self.time_horizon = time_horizon
        self.value_function = {}
    
    def _initialize_value_function(self):
        for n in range(self.time_horizon + 1):
            self.value_function[n] = {}
    
    def _get_possible_states(self, time_slot):
        # 简化实现，返回可能的状态列表
        return ["state1", "state2"]
    
    def _minimize_cost(self, state, time_slot):
        # 简化实现，返回最小代价
        return 0.0
    
    def _extract_policy(self):
        # 简化实现，返回策略
        return {}

def calculate_expected_delay(node1, node2, links):
    # 简化实现，返回期望时延
    return 1.0

def find_optimal_matching(graph):
    # 使用NetworkX库寻找最优匹配
    G = nx.Graph()
    for u in graph:
        for v in graph[u]:
            G.add_edge(u, v, weight=graph[u][v])
    
    matching = nx.min_weight_matching(G)
    return matching
```

### 6.4 simulation.py

```python
import numpy as np
import matplotlib.pyplot as plt
from communication_model import Link, calculate_rsrp, calculate_snr, calculate_success_prob, generate_conflict_graph
from computation_model import Node, sample_compute_latency, process_redundant_data
from optimization import MDPChannelAllocator, optimize_redundant_pairs

class Simulation:
    def __init__(self, num_nodes=8, num_channels=4, total_data=8, monte_carlo_iterations=1000):
        self.num_nodes = num_nodes
        self.num_channels = num_channels
        self.total_data = total_data
        self.monte_carlo_iterations = monte_carlo_iterations
        self.nodes = []
        self.links = []
        self.initialize_network()
    
    def initialize_network(self):
        # 初始化节点
        for i in range(self.num_nodes):
            # 随机生成节点参数
            data_size = self.total_data / self.num_nodes
            compute_latency = np.random.uniform(1, 5)
            mu = np.random.uniform(0.1, 1.0)
            tx_power = 1.0
            coordinates = (np.random.uniform(0, 100), np.random.uniform(0, 100))
            node = Node(i, data_size, compute_latency, mu, tx_power, coordinates)
            self.nodes.append(node)
        
        # 初始化链路
        for i in range(self.num_nodes):
            for j in range(i+1, self.num_nodes):
                node1 = self.nodes[i]
                node2 = self.nodes[j]
                distance = np.sqrt((node1.coordinates[0] - node2.coordinates[0])**2 + 
                                 (node1.coordinates[1] - node2.coordinates[1])**2)
                channel_gain = np.random.exponential(1.0)
                link = Link(node1, node2, distance, channel_gain)
                link.rsrp = calculate_rsrp(node1.tx_power, distance, channel_gain)
                # 计算成功传输概率
                noise_power = 1e-12
                snr = calculate_snr(node1.tx_power, distance, channel_gain, noise_power)
                bandwidth = 10e6  # 10MHz
                slot_duration = 1e-3  # 1ms
                packet_size = 100e3  # 100kb
                link.success_prob = calculate_success_prob(snr, bandwidth, slot_duration, packet_size)
                self.links.append(link)
    
    def run_simulation(self):
        total_delays = []
        
        for _ in range(self.monte_carlo_iterations):
            # 生成时变冲突图序列
            conflict_graphs = []
            for n in range(100):  # 100个时隙
                conflict_graph = generate_conflict_graph(self.links, n)
                conflict_graphs.append(conflict_graph)
            
            # 优化冗余配对
            optimal_pairs = optimize_redundant_pairs(self.nodes, self.links)
            
            # 模拟传输和计算过程
            max_delay = 0
            for pair in optimal_pairs:
                node1 = self.nodes[pair[0]]
                node2 = self.nodes[pair[1]]
                
                # 模拟传输过程
                transmission_slots = 0
                packets_sent = 0
                required_packets = 10  # 假设需要传输10个数据包
                
                while packets_sent < required_packets:
                    # 随机采样传输是否成功
                    if np.random.rand() < link.success_prob:
                        packets_sent += 1
                    transmission_slots += 1
                
                # 模拟计算过程
                compute_delay1 = sample_compute_latency(node1.data_size, node1.compute_latency, node1.mu)
                compute_delay2 = sample_compute_latency(node2.data_size, node2.compute_latency, node2.mu)
                
                # 处理冗余数据
                redundant_data = 0.1 * node2.data_size  # 假设传输10%的冗余数据
                redundant_delay = process_redundant_data(node1, redundant_data)
                
                # 计算总时延（考虑并行机制）
                transmission_time = transmission_slots * 1e-3  # 转换为秒
                total_delay = min(max(transmission_time, compute_delay1) + redundant_delay, compute_delay2)
                
                if total_delay > max_delay:
                    max_delay = total_delay
            
            total_delays.append(max_delay)
        
        return total_delays
    
    def plot_cdf(self, data, label, color=None):
        sorted_data = np.sort(data)
        cdf = np.arange(0, len(sorted_data)) / len(sorted_data)
        plt.plot(sorted_data, cdf, label=label, color=color, linewidth=1.5)
        
        if len(sorted_data) >= 990:
            value_99 = sorted_data[989]
            plt.axvline(x=value_99, ymin=0, ymax=0.942857, color=color, linestyle='--', linewidth=1)

if __name__ == "__main__":
    # 运行仿真
    simulation = Simulation()
    delays = simulation.run_simulation()
    
    # 绘制CDF曲线
    plt.figure()
    simulation.plot_cdf(delays, "Proposed with Communication", color='red')
    plt.axhline(y=0.99, color='purple', linestyle='--', alpha=0.7, linewidth=1)
    plt.text(x=plt.xlim()[0], y=0.99-0.03, s='0.99', va='center', ha='right', color='purple')
    plt.xlabel("Total Latency (s)")
    plt.ylabel("Cumulative Distribution Function")
    plt.ylim([0, 1.05])
    plt.grid(linestyle='--')
    plt.legend(framealpha=1)
    plt.savefig("simulation_cdf.pdf", format='pdf', dpi=300, bbox_inches='tight')
    
    # 计算平均时延
    average_delay = np.mean(delays)
    print(f"Average total latency: {average_delay:.2f}s")
```

### 6.5 utils.py

```python
import numpy as np

def calculate_distance(coord1, coord2):
    """
    计算两点之间的距离
    """
    return np.sqrt((coord1[0] - coord2[0])**2 + (coord1[1] - coord2[1])**2)

def generate_random_coordinates(num_nodes, area_size=100):
    """
    生成随机节点坐标
    """
    coordinates = []
    for _ in range(num_nodes):
        x = np.random.uniform(0, area_size)
        y = np.random.uniform(0, area_size)
        coordinates.append((x, y))
    return coordinates
```

## 7. 仿真结果分析

### 7.1 性能指标

1. **平均总时延**：所有蒙特卡洛迭代的总时延平均值
2. **99%分位时延**：CDF曲线中99%概率对应的时延值
3. **时延分布**：通过CDF曲线展示不同时延值的累积概率

### 7.2 预期结果

1. 与现有papersim.py相比，加入通信建模后，总时延会增加，但通过优化算法可以减少这种影响
2. 通信-计算协同优化策略应比单纯的计算优化策略表现更好
3. 随着节点数量的增加，优化算法的优势应更加明显

## 8. 扩展与改进

1. **更复杂的信道模型**：考虑更真实的无线信道特性，如阴影衰落、多径效应等
2. **动态功率控制**：根据信道条件动态调整发送功率
3. **更先进的优化算法**：如强化学习、遗传算法等
4. **大规模网络仿真**：支持更大规模的网络拓扑
5. **与实际系统的对比**：与真实分布式学习系统进行对比验证

## 9. 结论

本仿真方案实现了包含通信建模的分布式学习任务调度优化，通过蒙特卡洛模拟评估了不同策略的性能。仿真结果将验证通信-计算协同优化的有效性，为实际系统设计提供参考。