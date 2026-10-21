import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
import time
import matplotlib.pyplot as plt
import numpy as np
import tqdm

from MnistNet import AlexNet

def train():
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    # 加载FashionMNIST数据集
    train_dataset = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=54, shuffle=True)
    
    # 初始化模型和优化器
    model = AlexNet().to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.5)
    
    # 记录训练过程中的loss和accuracy
    train_losses = []
    train_accuracies = []
    
    # 训练循环
    for epoch in range(50):
        model.train()
        epoch_start = time.time()
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in tqdm.tqdm(enumerate(train_loader)):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()
            
            # 计算准确率
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            
            # if batch_idx % 10 == 0:
            #     print(f'Epoch: {epoch+1} [{batch_idx * len(data)}/{len(train_loader.dataset)} '
            #           f'({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}')
        
        # 计算并记录epoch的loss和accuracy
        epoch_loss = loss.item()
        epoch_accuracy = 100 * correct / total
        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_accuracy)
        
        epoch_time = time.time() - epoch_start
        print(f'\nEpoch {epoch+1} completed in {epoch_time:.2f} seconds\n'
              f'Loss: {epoch_loss:.6f}\tAccuracy: {epoch_accuracy:.2f}%\n')
    
    # 绘制训练过程中的loss和accuracy曲线
    plt.figure(figsize=(12, 5))
    
    # 子图1: 训练loss曲线
    plt.subplot(1, 2, 1)
    plt.plot(np.arange(len(train_losses)), train_losses, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.legend()
    plt.grid(True)
    
    # 子图2: 训练accuracy曲线
    plt.subplot(1, 2, 2)
    plt.plot(np.arange(len(train_accuracies)), train_accuracies, label='Training Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Training Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('convergence_plot.png')
    plt.show()

if __name__ == '__main__':
    train()