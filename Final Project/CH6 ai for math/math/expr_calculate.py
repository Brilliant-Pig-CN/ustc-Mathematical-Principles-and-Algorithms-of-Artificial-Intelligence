from tqdm import tqdm
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = ['sans-serif']  # 设置字体族
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置支持中文的字体
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号


# 定义目标函数
def example_function(x):
    return x + np.sin(x**2) + np.cos(x/2)

def create_dataset(func, start=-2, stop=2, total_samples=2000, train_ratio=0.75):
    """
    生成数据集并进行预处理
    参数:
        func: 目标函数 (callable)
        start: 数据范围起点
        stop: 数据范围终点
        total_samples: 总样本数
        train_ratio: 训练集比例
    返回:
        (x_train_tensor, y_train_tensor, x_test_tensor, x_mean, x_std)
    """
    # 生成训练测试集（保持原比例）
    x_train = np.linspace(start, stop, int(total_samples * train_ratio))
    x_test = np.linspace(start, stop, total_samples - int(total_samples * train_ratio))
    y_train = func(x_train)
    y_test = func(x_test)

    # 数据标准化
    x_mean, x_std = x_train.mean(), x_train.std()
    x_train_norm = (x_train - x_mean) / x_std
    x_test_norm = (x_test - x_mean) / x_std

    # 转换为PyTorch张量
    return (
        torch.tensor(x_train_norm, dtype=torch.float32).view(-1, 1),
        torch.tensor(y_train, dtype=torch.float32).view(-1, 1),
        torch.tensor(x_test_norm, dtype=torch.float32).view(-1, 1),
        x_mean,
        x_std,
        x_test,  # 新增返回原始测试数据
        y_test   # 新增返回测试标签
    )
    

# 定义神经网络结构
class SixLayerNet(nn.Module):
    """
    六层全连接神经网络模型
    
    结构：
        fc1: 输入层 (1 → 64)
        fc2: 隐藏层 (64 → 128)
        fc3: 隐藏层 (128 → 256) 
        fc4: 隐藏层 (256 → 128)
        fc5: 隐藏层 (128 → 64)
        fc6: 输出层 (64 → 1)
    """
    def __init__(self):
        super(SixLayerNet, self).__init__()
        self.fc1 = nn.Linear(1, 64)
        self.fc2 = nn.Linear(64, 128)
        self.fc3 = nn.Linear(128, 256)
        self.fc4 = nn.Linear(256, 128)
        self.fc5 = nn.Linear(128, 64)
        self.fc6 = nn.Linear(64, 1)
        self.dropout = nn.Dropout(0.1)
        self.leaky_relu = nn.LeakyReLU(0.01)

    def forward(self, x):
        x = self.leaky_relu(self.fc1(x))
        x = self.dropout(self.leaky_relu(self.fc2(x)))
        x = self.leaky_relu(self.fc3(x))
        x = self.dropout(self.leaky_relu(self.fc4(x)))
        x = self.leaky_relu(self.fc5(x))
        x = self.fc6(x)
        return x


def main():
    """
    主函数：执行完整的神经网络训练流程
    
    参数:
        无（参数在函数内部硬编码）
        
    返回:
        error_rate: numpy数组 - 测试集的误差率
        
    流程:
        1. 生成训练/测试数据集
        2. 初始化神经网络模型
        3. 配置损失函数和优化器
        4. 执行训练循环
        5. 评估模型性能
        6. 返回测试误差率
    """
    # 数据集生成和模型初始化
    x_train_tensor, y_train_tensor, x_test_tensor, x_mean, x_std, x_test, y_test = create_dataset(
        func=example_function,
        start=0,
        stop=100,
        total_samples=2000,
        train_ratio=0.75
    )
    
    model = SixLayerNet()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=500, T_mult=1, eta_min=1e-5)

    # 修改训练循环部分
    num_epochs = 20000
    with tqdm(total=num_epochs, desc="Training", unit="epoch") as pbar:
        for epoch in range(num_epochs):
            outputs = model(x_train_tensor)
            loss = criterion(outputs, y_train_tensor)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            # 更新进度条
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            pbar.update(1)

        if (epoch+1) % 500 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
    # 预测和绘图（保持原有绘图代码不变）
    with torch.no_grad():
        y_pred_tensor = model(x_test_tensor)
        y_pred = y_pred_tensor.numpy().flatten()

    x_plot = x_test * x_std + x_mean
    y_true = y_test                   # 直接使用原始生成的测试标签
    error = y_pred - y_true          # 计算预测误差
    error_rate = np.abs(error / y_true)  # 计算误差率
    print(f"平均误差: {np.mean(np.abs(error)):.4f}")
    print(f"平均误差率：{np.mean(np.abs(error / y_true)):.4f}")
    return error_rate
if __name__ == '__main__':
    main()
