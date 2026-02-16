import os
import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter  # 导入 TensorBoard 工具

# 设置随机种子以保证结果可复现
def set_seed(seed=42):
    """
    设置随机种子，确保每次运行代码时生成的随机数相同。
    这对于实验的可重复性非常重要。
    """
    torch.manual_seed(seed)

# 数据预处理与加载
def load_data(batch_size=64, num_workers=2):
    """
    加载 CIFAR-10 数据集，并进行预处理。
    - ToTensor(): 将图像数据转换为 PyTorch 张量。
    - Normalize(): 对图像数据进行标准化（减去均值，除以标准差）。
    """
    transform = transforms.Compose([
        transforms.ToTensor(),  # 将 PIL 图像或 NumPy 数组转换为张量
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),  # 标准化
    ])

    # 下载训练集trainset和测试集testset
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.join(script_dir, "data")
    trainset = torchvision.datasets.CIFAR10(root=root_dir, train=True, download=True, transform=transform)
    testset = torchvision.datasets.CIFAR10(root=root_dir, train=False, download=True, transform=transform)
    

    # 下载训练集trainset和测试集testset
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return trainloader, testloader

import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        """
        定义卷积神经网络结构：
        - 两个卷积层，每个卷积层后接ReLU激活函数和最大池化层。
        - 两个全连接层，最后一个全连接层输出10个类别（CIFAR-10数据集有10个类别）。
        """

        # 第1_1个卷积层：输入3通道（RGB度图），输出64通道，使用3x3卷积核，边缘填充1像素
        # 作用：提取图像的低级特征（如边缘、线条）
        self.conv1_1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)

        # 第1_2个卷积层：输入64通道，输出64通道，同样使用3x3卷积核
        # 作用：提取更复杂的特征（如形状、纹理）
        self.conv1_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)

        # 第2_1个卷积层：输入64通道，输出128通道，同样使用3x3卷积核
        self.conv2_1 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        # 第2_2个卷积层：输入128通道，输出128通道，同样使用3x3卷积核
        self.conv2_2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)

        # 最大池化层：窗口大小2x2，步长2
        # 作用：降低特征图尺寸，减少计算量，同时保留主要特征
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # 第1个全连接层：输入尺寸128*8*8（经过两次池化后的特征图大小），输出512个特征
        # 作用：将卷积层提取的特征进行组合，准备分类
        # 这里的128*8*8是因为输入图像大小为32x32，经过两次2x2池化后变为8x8
        # 注意：如果输入图像大小不同，需要根据实际情况调整这个值
        self.fc1 = nn.Linear(128*8*8, 512)

        # 第2个全连接层：输入512个特征，输出10个类别（对应CIFAR-10数据集的10个类别）
        # 作用：将组合后的特征映射到具体的类别上
        self.fc2 = nn.Linear(512, 10)

        # Dropout层：随机丢弃50%的神经元，防止模型过拟合（仅在训练时生效）
        # 作用：通过随机丢弃部分神经元来减少过拟合，提高模型的泛化能力
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        """
        定义数据的前向传播过程：
        x: 输入图像数据（形状：[batch_size, 3, 32, 32]）
        返回值：10个类别的预测概率（形状：[batch_size, 10]）
        """
        # 卷积层1_1 -> ReLU激活 -> 卷积层1_2 -> 池化（输出形状：[batch_size, 64, 16, 16]）
        x = torch.relu(self.conv1_1(x))

        # 卷积层1_2 -> ReLU激活 -> 池化（输出形状：[batch_size, 64, 16, 16]）
        x = self.pool(torch.relu(self.conv1_2(x)))

        # 卷积层2_1 -> ReLU激活 -> 卷积层2_2 -> 池化（输出形状：[batch_size, 128, 8, 8]）
        x = torch.relu(self.conv2_1(x))

        # 卷积层2_2 -> ReLU激活 -> 池化（输出形状：[batch_size, 128, 8, 8]）
        x = self.pool(torch.relu(self.conv2_2(x)))

        # 将特征图展平为一维向量（形状：[batch_size, 128*8*8=8192]）
        # 这里的128*8*8是因为经过两次池化后，特征图的大小变为8x8
        # 注意：如果输入图像大小不同，需要根据实际情况调整这个值
        x = x.view(-1, 128*8*8)

        # 全连接层1 -> ReLU激活（输出形状：[batch_size, 512]）
        x = torch.relu(self.fc1(x))

        # 应用Dropout（训练时随机丢弃部分神经元，测试时不丢弃）
        # 作用：通过随机丢弃部分神经元来减少过拟合，提高模型的泛化能力
        x = self.dropout(x)

        # 全连接层2（输出形状：[batch_size, 10]）
        # 这里的10是CIFAR-10数据集的类别数
        x = self.fc2(x)
        
        return x



# 训练模型
def train_model(net, trainloader, criterion, optimizer, device, writer, epochs=10):
    """
    训练模型：
    - 使用交叉熵损失函数和SGD优化器。
    - 每个epoch结束后记录平均损失到 TensorBoard。
    """
    print("Starting Training...")
    for epoch in range(epochs):
        running_loss = 0.0
        net.train()  # 切换到训练模式
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)  # 将数据移动到GPU/CPU

            optimizer.zero_grad()  # 清空梯度
            outputs = net(inputs)  # 前向传播
            loss = criterion(outputs, labels)  # 计算损失
            loss.backward()  # 反向传播
            optimizer.step()  # 更新参数

            running_loss += loss.item()

        avg_loss = running_loss / len(trainloader)
        print(f"Epoch {epoch+1} Loss: {avg_loss:.3f}")
        writer.add_scalar('Training Loss', avg_loss, epoch)  # 将损失写入 TensorBoard

    print('Finished Training')

# 测试模型
def test_model(net, testloader, device, writer, epoch):
    """
    测试模型：
    - 在测试集上评估模型性能。
    - 将测试准确率写入 TensorBoard。
    """
    correct = 0
    total = 0
    net.eval()  # 切换到评估模式
    with torch.no_grad():  # 不计算梯度
        for data in testloader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)  # 获取预测类别
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f'Accuracy on test set: {accuracy:.2f}%')
    writer.add_scalar('Test Accuracy', accuracy, epoch)  # 将准确率写入 TensorBoard

# 主函数
def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    set_seed()  # 设置随机种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 检查是否有GPU可用

    # 加载数据
    trainloader, testloader = load_data()

    # 初始化模型、损失函数和优化器
    net = CNN().to(device)
    criterion = nn.CrossEntropyLoss()  # 使用交叉熵损失函数
    optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)  # 使用SGD优化器

    # 创建 TensorBoard 的日志记录器
    writer_dir = os.path.join(script_dir, "runs/cifar10_experiment")
    writer = SummaryWriter(writer_dir)  # 日志保存在 runs/cifar10_experiment 文件夹中

    # 训练模型
    train_model(net, trainloader, criterion, optimizer, device, writer, epochs=19)

    # 测试模型
    test_model(net, testloader, device, writer, epoch=19)  # 测试最后一个epoch的结果

    writer.close()  # 关闭 TensorBoard 日志记录器

    print("要使用TensorBoard查看训练过程，可以在命令行运行： tensorboard --logdir=runs")

    modelpath = "/ghome/PB24261886/CNN/model"
    modelname = "cifar10_cnn.pth"
    print(f"模型保存于{modelpath}， 名称{modelname}")
    torch.save(net.state_dict(), os.path.join(modelpath, modelname))

if __name__ == '__main__':
    main()