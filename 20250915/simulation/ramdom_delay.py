import numpy as np
import matplotlib.pyplot as plt
import tqdm


def runtime_model(d, c, mu):
    u = np.random.random()
    t = c * d - np.log(1 - u) / mu
    return t


if __name__ == '__main__':
    c1 = 5
    c2 = 10
    d1 = 2
    d2 = 1.5
    mu1 = 1
    mu2 = 0.1
    num = 10000
    r_times = np.linspace(0,1,50)
    avg1 = []
    avg2 = []
    for r in tqdm.tqdm(r_times):
        t1 = []
        t2 = []
        for i in range(num):
            t1.append(runtime_model(d1, c1, mu1))
            delay1 = runtime_model(d1 + d2*r, c1, mu1)
            delay2 = runtime_model(d2 - d2*r, c2, mu2)
            delay22 = runtime_model(d2, c2, mu2)
            t22 = min(max(delay1, delay2), delay22)
            t2.append(t22)
        avg1.append(sum(t1)/num)
        avg2.append(sum(t2)/num)
    plt.figure(1)
    # plt.plot(r_times, avg1, label='1')
    plt.plot(r_times, avg2, label='计算时延')
    # plt.legend()

    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.grid()
    plt.title('不同任务重叠比下的节点2计算时延采样均值')
    plt.xlabel('任务重叠比r')
    plt.ylabel('计算时延/s')
    plt.xlim(0, 1)
    plt.show()
