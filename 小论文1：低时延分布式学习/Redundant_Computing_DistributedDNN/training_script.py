import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
import time
import matplotlib.pyplot as plt
import numpy as np

from MnistNet import AlexNet

def train():
    # 设置设备
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")
    
    # 数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    # 加载FashionMNIST数据集
    train_dataset = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=600, shuffle=True)
    
    # 初始化模型和优化器
    model = AlexNet().to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.5)
    
    # 记录时间
    batch_times = []
    
    # 训练循环
    for epoch in range(1):
        model.train()
        epoch_start = time.time()
        
        for batch_idx, (data, target) in enumerate(train_loader):
            batch_start = time.time()
            
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()
            
            batch_time = time.time() - batch_start
            batch_times.append(batch_time)
            
            if batch_idx % 1 == 0:
                print(f'Epoch: {epoch+1} [{batch_idx * len(data)}/{len(train_loader.dataset)} '
                      f'({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}\t'
                      f'Batch Time: {batch_time:.4f}s')
        epoch_time = time.time() - epoch_start
        print(f'\nEpoch {epoch+1} completed in {epoch_time:.2f} seconds\n')
    
    batch_times = batch_times[2:]  # 去掉第一个epoch的时间
    # 计算batch time统计量
    mean_time = np.mean(batch_times)
    std_time = np.std(batch_times)
    min_time = np.min(batch_times)
    max_time = np.max(batch_times)
    
    print(f'\nBatch Time Statistics:\n'
          f'Mean: {mean_time:.4f}s ± {std_time:.4f}s\n'
          f'Range: [{min_time:.4f}s, {max_time:.4f}s]\n')
    
    # 绘制训练时间图表
    plt.figure(figsize=(15, 5))
    
    # 子图1: 训练时间曲线
    plt.subplot(1, 2, 1)
    plt.plot(np.arange(len(batch_times)), batch_times, marker='s', markerfacecolor='none', label='Batch Time')
    plt.xlabel('Batch Number')
    plt.ylabel('Time (seconds)')
    plt.title('Training Time per Batch')
    plt.legend()
    plt.grid(True)
    
    # 子图2: 时间分布直方图
    plt.subplot(1, 2, 2)
    plt.hist(batch_times, bins=20, alpha=0.7, color='orange')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Frequency')
    plt.title('Batch Time Distribution')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_time.png')
    plt.show()
    

if __name__ == '__main__':
    train()
