from cProfile import label
import numpy as np
import matplotlib.pyplot as plt
from torch.profiler.itt import mark

np.random.seed(202)
Epoch = np.linspace(1, 50, 50)
#生成BSP数据，以34为中心，方差为1.5的正态分布
BSP = np.random.normal(34, 1.5, 50)
BSP[0] = 35
# 导入max_time_sequence.txt数据
RC = np.loadtxt('max_time_sequence.txt')
RC = 100*RC
LB = np.loadtxt('max_time_sequence_era.txt')
LB = 100*LB
plt.figure(figsize=(8, 6))
plt.plot(Epoch,BSP, marker='o', label='BSP')
plt.plot(Epoch,LB, marker='s', label='LB')
plt.plot(Epoch,RC, marker='^', label='LB+RC')
plt.xlabel('Epoch (4 nodes)')
plt.ylabel('Iteration time per Epoch (s)')
plt.legend(fontsize=12, frameon=True, framealpha=1)
plt.xlim(0,50)
plt.ylim(10,40)
plt.grid(True)
plt.savefig('overalltime.png')
plt.show()
