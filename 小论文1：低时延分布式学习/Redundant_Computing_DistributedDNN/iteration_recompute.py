import numpy as np
import matplotlib.pyplot as plt
import tqdm

np.random.seed(202)


def runtime_model(d, c, mu):
    u = np.random.random()
    t = c * d - np.log(1 - u) / mu
    return t


def Batch_sizeUpdate(d1, d2, t1, t2):
    delta = d1*d2*(t2 - t1)/(d1*t2 + d2*t1)
    return np.round(delta/2)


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


# Parameters
Epoch = 50
Global_batch_size = 600
num_worker = 4
beta = 0.7
Local_batch_size = Global_batch_size / num_worker
L = Local_batch_size

# 初始化
w = [worker(0.1 / L, 2 * L),
     worker(0.2 / L, 1 * L),
     worker(0.2 / L, 0.6 * L),
     worker(0.3 / L, 0.6 * L)]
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
    # 如果k=30,将w1的c设置为0.15
    # if k == 29:
    #     w[0].c = 0.17 / L
    #     print(f'计算性能{w[0].c}')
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
    # TODO: 改为冗余计算方案
    r1 = CalR(w[0], w[3])
    r2 = CalR(w[1], w[2])
    print(f'重叠比例{r1}和{r2}')
    for i in range(num_worker):
        print(i,w[i].d)
        if i == 0 or i == 1:
            T[k].append(w[i].get_time())
            print(f'节点{i}计算时延{T[k][i]}')
        elif i == 3:
            t1 = runtime_model(w[0].d+r1*w[3].d, w[0].c, w[0].mu)
            t2 = runtime_model(w[3].d-r1*w[3].d, w[3].c, w[3].mu)
            t22 = w[3].get_time()
            T[k].append(min(max(t1, t2), t22))
        else:
            t1 = runtime_model(w[1].d+r1*w[2].d, w[1].c, w[1].mu)
            t2 = runtime_model(w[2].d-r1*w[2].d, w[2].c, w[2].mu)
            t22 = w[2].get_time()
            T[k].append(min(max(t1, t2), t22))
        Task[k].append(w[i].d)


    print(T[k])
    print(ET[k])

np.savez('delay_data2.npz', T2=T)
T_grad = 15
plt.figure(1)
for i in range(num_worker):
    plt.plot(np.linspace(1, Epoch, Epoch), [T[k][i] for k in range(Epoch)], label=f'Node{i+1}', marker='o', markerfacecolor='none')
plt.legend(loc='upper right', fontsize=12, frameon=True, framealpha=1)
plt.grid()  # Add a grid to the plot for better readability and clearity
plt.xlabel('Epoch')
plt.ylabel('Average Batch Time (s)')
plt.xlim(0,50)
plt.ylim(0.05, 0.4)
plt.savefig('batch_time.png')

plt.figure(2)
for i in range(num_worker):
    plt.plot(np.linspace(1, Epoch, Epoch), [Task[k][i] for k in range(Epoch)], label=f'Node{i+1}')
plt.legend(loc='upper right', fontsize=12, frameon=True, framealpha=1)
plt.grid()  # Add a grid to the plot for better readability and clearity
plt.xlabel('Epoch')
plt.ylabel('Local Batch Size')
plt.xlim(0,50)
plt.ylim(50,300)
plt.savefig('batch_size.png')
plt.show()

# 输出最大时间序列,并保存为txt文件
# for i in range(Epoch):
#     print(max(T[i]))
with open('max_time_sequence.txt', 'w') as f:
    for i in range(Epoch):
        f.write(str(max(T[i])) + '\n')