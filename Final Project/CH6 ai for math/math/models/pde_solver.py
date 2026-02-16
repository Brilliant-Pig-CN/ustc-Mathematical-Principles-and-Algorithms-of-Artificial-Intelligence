import torch
import torch.nn as nn

class PDEConvNet(nn.Module):
    def __init__(self):
        super(PDEConvNet, self).__init__()
        
        # 编码器：提取空间特征
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),  # [batch, 16, H, W]
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), # [batch, 32, H, W]
            nn.ReLU()
        )
        
        # 残差块：学习微分关系
        self.res_blocks = nn.Sequential(
            ResidualBlock(32),
            ResidualBlock(32),
            ResidualBlock(32)
        )
        
        # 解码器：生成解
        self.decoder = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 3, padding=1)   # 输出解u(x,y)
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.res_blocks(x)
        return self.decoder(x)

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1)
        )
        
    def forward(self, x):
        return x + self.conv(x)  # 残差连接
