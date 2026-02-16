import os
import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter  # 导入 TensorBoard 工具
from PIL import Image
import torch.nn as nn
import torch.nn.functional as F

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

# 主函数
def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 检查是否有GPU可用
    # 模型文件路径
    model_path = os.path.join(script_dir, "model/cifar10_cnn.pth")
    # 初始化模型、损失函数和优化器
    net = CNN().to(device)
    # 加载预训练权重
    net.load_state_dict(torch.load(model_path))

    test_transform = transforms.Compose([
        transforms.Resize(32),
        transforms.CenterCrop(32),    
        transforms.ColorJitter(contrast=(3, 3)),  
        transforms.ToTensor(), 
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

    image_path = os.path.join(script_dir, "data/numbersbyZMY/3.jpg")
    img_pil=Image.open(image_path).convert("RGB")

    input_img=test_transform(img_pil)
    input_img = input_img.unsqueeze(0).to(device)
    pred_logits= net(input_img)
    pred_softmax=F.softmax(pred_logits,dim=1)
    pred_softmax = pred_softmax.detach().cpu()
    print('predicted label: ', pred_softmax.detach().numpy().argmax())

if __name__ == '__main__':
    main()