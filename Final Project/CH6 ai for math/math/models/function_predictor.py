import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 新增字体设置
plt.rcParams['axes.unicode_minus'] = False    # 新增符号设置

# 生成训练数据（带归一化）
train_samples = 200
x_train = np.linspace(-5, 5, train_samples).reshape(-1, 1)
x_mean, x_std = x_train.mean(), x_train.std()
x_norm = (x_train - x_mean) / x_std  # 数据标准化
y_train = x_train**2 + np.sin(x_train**2) + 3*x_train

# 转换为PyTorch张量
X = torch.tensor(x_norm, dtype=torch.float32)
Y = torch.tensor(y_train, dtype=torch.float32)

class DynamicPredictor(nn.Module):
    def __init__(self, input_dim=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.net(x)

# 初始化模型
model = DynamicPredictor()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)

# 训练过程
for epoch in range(5000):
    optimizer.zero_grad()
    outputs = model(X)
    loss = criterion(outputs, Y)
    loss.backward()
    optimizer.step()
    
    if epoch % 500 == 0:
        print(f'Epoch {epoch:04d} | Loss: {loss.item():.4f}')

# 高精度可视化
with torch.no_grad():
    # 生成测试数据（范围扩展到-10到10）
    x_plot = np.linspace(-5,5, 2000).reshape(-1, 1)
    x_plot_norm = (x_plot - x_mean)/x_std  # 应用相同标准化
    y_true = x_plot**2 + np.sin(x_plot**2) + 3*x_plot
    
    # 预测
    X_plot = torch.tensor(x_plot_norm, dtype=torch.float32)
    pred = model(X_plot).numpy()

# 绘制对比图
plt.figure(figsize=(14, 8))
plt.plot(x_plot, y_true, 'b-', lw=1.5, label='真实函数')
plt.plot(x_plot, pred, 'r--', lw=1.2, label='神经网络预测')

plt.axvspan(-5, 5, alpha=0.1, color='gray', label='训练区域')
plt.xlabel('x', fontsize=12)
plt.ylabel('f(x)', fontsize=12)
plt.title('函数逼近性能对比', fontsize=14)
plt.legend(loc='upper left')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()