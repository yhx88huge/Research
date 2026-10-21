import numpy as np
import matplotlib.pyplot as plt
import tqdm

np.random.seed(2025)

def runtime_model(d, c, mu):
    u = np.random.random()
    t = c * d - np.log(1 - u) / mu
    return t


def Batch_sizeUpdate(d1, d2, t1, t2):
    delta = d1*d2*(t2 - t1)/(d1*t2 + d2*t1)
    return np.floor(delta/2)

class worker:
    def __init__(self, c, mu):
        self.c = c
        self.mu = mu
        self.d = 0

    def set_data(self, d):
        self.d = d

    def get_time(self):
        return runtime_model(self.d, self.c, self.mu)


# Parameters
Epoch = 50
Global_batch_size = 128
num_worker = 4
beta = 0.7
Local_batch_size = Global_batch_size / num_worker
L = Local_batch_size

# 初始化
w = [worker(10 / L, 10),
     worker(20 / L, 5),
     worker(20 / L, 3),
     worker(40 / L, 3)]
T = [[]]
ET = [[]]
Task = [[]]
for i in range(num_worker):
    w[i].set_data(Local_batch_size)
    T[0].append(w[i].get_time())
    ET[0].append(T[0][i])
    Task[0].append(w[i].d)

for k in range(1, Epoch):
    print(f'计算性能{w[0].c}')
    ET.append([])
    for i in range(num_worker):
        ET[k].append(beta*ET[k-1][i]+(1-beta)*T[k-1][i])
    ETime = ET[k]
    leader = np.argmin(ETime)
    straggler = np.argmax(ETime)
    deltaBatch_size = Batch_sizeUpdate(w[leader].d, w[straggler].d, ETime[leader], ETime[straggler])
    print(f'第{k}次迭代', "调整负载", leader, straggler, deltaBatch_size)
    w[leader].set_data(w[leader].d + deltaBatch_size)
    w[straggler].set_data(w[straggler].d - deltaBatch_size)
    T.append([])
    Task.append([])
    for i in range(num_worker):
        print(w[i].d)
        T[k].append(w[i].get_time())
        Task[k].append(w[i].d)
    print(T[k])
    print(ET[k])

np.savez('delay_data1.npz', T1=T)
T_grad = 15
plt.figure(1)
plt.rcParams['font.sans-serif'] = ['SimHei']
for i in range(num_worker):
    plt.plot(np.linspace(1, Epoch, Epoch), [T[k][i] for k in range(Epoch)], label=f'节点{i+1}')
plt.plot(np.linspace(1, Epoch, Epoch), [max(T[k]) + T_grad for k in range(Epoch)], label='整体时延')
plt.legend()
plt.title('节点计算时延随迭代次数变化曲线')
plt.xlabel('迭代次数')
plt.ylabel('计算时延/s')
plt.xlim(0,Epoch)

plt.figure(2)
for i in range(num_worker):
    plt.plot(np.linspace(1, Epoch, Epoch), [Task[k][i] for k in range(Epoch)], label=f'节点{i+1}')
plt.legend()
plt.title('节点任务负载随迭代次数变化曲线')
plt.xlabel('迭代次数')
plt.ylabel('局部batch size')
plt.xlim(0,Epoch)
plt.show()

