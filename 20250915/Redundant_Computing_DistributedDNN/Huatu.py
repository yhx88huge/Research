import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.font_manager as fm

Number = [2,4,6,8]
T1 = np.array([0.3899, 0.2379, 0.1596, 0.1190])*1.35
T2 = [0.2930, 0.1860, 0.1333, 0.1068]
T3 = [0.2609, 0.1705, 0.1226, 0.1004]

plt.figure(figsize=(8, 6))
plt.plot(Number, T1, marker='o', markerfacecolor='none', label='BSP')
plt.plot(Number, T2, marker='s', markerfacecolor='none', label='LB')
plt.plot(Number, T3, marker='^', markerfacecolor='none', label='RC')

plt.xlabel('Number of ECS')
plt.ylabel('Average Iteration Time (s)')
plt.xlim(1, 9)  # 设置x轴范围为1到9
plt.ylim(0, 0.6)  # 设置y轴范围为0到0.4
plt.legend(fontsize=12, frameon=True, framealpha=1)
plt.grid(True)
plt.savefig('average_time.png')
plt.show()
