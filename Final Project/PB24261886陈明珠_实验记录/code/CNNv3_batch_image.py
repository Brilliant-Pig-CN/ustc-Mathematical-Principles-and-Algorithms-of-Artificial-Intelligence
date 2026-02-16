import os
import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter 
from PIL import Image
from torch.utils.data import Dataset, DataLoader  
import cv2 

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.conv1_1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.conv1_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv2_1 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv2_2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(128*8*8, 512)
        self.fc2 = nn.Linear(512, 10)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = torch.relu(self.conv1_1(x))
        x = self.pool(torch.relu(self.conv1_2(x)))
        x = torch.relu(self.conv2_1(x))
        x = self.pool(torch.relu(self.conv2_2(x)))
        x = x.view(-1, 128*8*8)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

# 自定义数据集类，用于加载和处理图像数据
class CustomImageDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        """
        img_dir: 图像文件夹路径
        transform: 图像预处理流程
        """
        self.img_dir = img_dir
        # 获取所有.png/.jpg/.jpeg结尾的文件名
        self.img_names = [f for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        self.transform = transform

    def __len__(self):
        """返回数据集的样本数量"""
        return len(self.img_names)
    
    def __getitem__(self, idx):
        """加载并返回索引为idx的样本（图像和标签）"""
        # 拼接完整文件路径
        img_path = os.path.join(self.img_dir, self.img_names[idx])
        
        # 使用OpenCV读取图像
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"无法读取图像：{img_path}")
        
        # 将BGR格式转换为RGB格式（OpenCV默认读取为BGR）
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 提取文件名的数字部分
        label = int(os.path.splitext(self.img_names[idx])[0])
        
        # 应用预处理流程（如有）
        if self.transform:
            image = self.transform(image)
            
        return image, label

def deal_data(data_dir, batch_size=1):
    """
    构建数据预处理流程并创建数据加载器
    data_dir: 数据文件夹路径
    batch_size: 每次加载的样本数量
    """
    # 定义图像预处理步骤（顺序严格按照MNIST规范设计）
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(32),
        transforms.CenterCrop(32),
        transforms.ColorJitter(contrast=(3, 3)),
        transforms.ToTensor(), 
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    # 创建数据集实例
    dataset = CustomImageDataset(
        img_dir=data_dir,
        transform=transform
    )
    
    # 创建数据加载器
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,       # 测试时不需要打乱数据顺序
        num_workers=0        # 使用2个子进程加载数据（加快数据读取）
    )
    
    return loader

def test(model, device, test_loader):
    """评估模型在测试集上的准确率"""
    model.eval()  # 将模型切换到评估模式（关闭Dropout和BatchNorm的随机性）
    
    if not model or not test_loader:
        raise RuntimeError("需要先加载模型和数据集！")
    
    correct = 0  # 记录正确预测的数量
    
    # 禁用梯度计算（节省内存，加快计算速度）
    with torch.no_grad():
        for data, target in test_loader:
            # 将数据移动到设备（GPU/CPU）
            data, target = data.to(device), target.to(device)
            
            # 前向传播，得到预测结果
            output = model(data)
            
            # 获取预测类别（输出中最大值的索引）
            pred = output.argmax(dim=1, keepdim=True)
            
            # 累加正确预测数
            correct += pred.eq(target.view_as(pred)).sum().item()
            
            # 打印每个样本的预测结果
            print(f"True label: {target.item()}, Predicted result: {pred.item()}")
    
    # 计算准确率（正确数 / 总样本数 * 100）
    accuracy = 100. * correct / len(test_loader.dataset)
    
    return accuracy

def set_parameter_requires_grad(model, feature_extracting):
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False

def main():
    # 获取当前脚本路径，注意PBS系统中运行程序一定要绝对路径！！！
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # 选择设备：优先使用GPU（如果可用），否则使用CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 模型文件路径
    model_path = os.path.join(script_dir, "model/cifar10_cnn.pth")
    
    # 创建CNN实例，并将模型移动到设备
    model = CNN().to(device)
    
    # 加载预训练权重
    model.load_state_dict(torch.load(model_path))
    
    # 测试图像文件夹路径
    image_path =  os.path.join(script_dir, "data/numbersbyHAND")
    
    # 创建测试数据加载器
    test_loader = deal_data(image_path)
    
    # 测试模型
    accuracy = test(model, device, test_loader)
    
    # 输出最终准确率
    print(f'Model Accuracy: {accuracy:.1f}%')

if __name__ == "__main__":
    main()

