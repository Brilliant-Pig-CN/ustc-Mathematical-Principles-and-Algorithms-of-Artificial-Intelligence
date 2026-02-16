import random
import numpy as np
import collections
import torch
import torch.nn as nn
import torch.nn.functional as F

class ReplayBuffer:
    """经验回放池"""
    def __init__(self, capacity):
        # 初始化经验回放池
        self.buffer = collections.deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        """TODO: 向缓冲区添加一个transition"""
        # 参数说明：
        # state: 当前状态
        # action: 执行的动作
        # reward: 获得的奖励
        # next_state: 下一个状态
        # done: 是否终止
        pass

    def sample(self, batch_size):
        """TODO: 从缓冲区中采样一个批量的transition"""
        """HINT: 使用random.sample()采样, 通过zip(*)将数据解包"""
        # 返回格式说明：
        # states, actions, rewards, next_states, dones
        pass

    def size(self):
        """TODO: 返回当前缓冲区中的数据数量"""
        pass


class Qnet(nn.Module):
    """Q网络定义(默认只有一层隐藏层,大家可以根据需求修改)"""
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(Qnet, self).__init__()
        """TODO: 构建网络层"""
        
    def forward(self, x):
        """TODO: 前向传播过程"""
        pass


class DQN:
    """DQN算法主体"""
    def __init__(self, state_dim, hidden_dim, action_dim, learning_rate, gamma,
                 epsilon, target_update, device):
        """TODO: 初始化Q网络和目标网络"""
        
        """TODO: 初始化优化器(Adam etc.)"""
        
        """TODO: 设置算法参数"""

        # 参数：折扣因子 探索概率 目标网络更新频率 动作维度 计数器(用于定期更新目标网络) 计算设备

    def take_action(self, state):
        """TODO: epsilon-贪婪策略选择动作"""
        """HINT: .argmax().item()返回tensor中最大值的索引, 并转换为Python整数"""
        # 输入说明：
        # state: numpy数组格式的观测状态(HINT:使用torch.from_numpy转化为张量)
        # 返回说明：
        # action: 动作值
        pass

    def update(self, transition_dict):
        """TODO: 网络更新"""
        # 需要完成的操作：
        # 1. 从transition_dict中提取数据并转换为张量(注意size)
        # 2. 计算当前Q值(HINT: 使用.gather())
        # 3. 计算目标Q值(TD误差目标)
        # 4. 计算损失(HINT: 使用均方误差F.mse_loss)
        # 5. 梯度清零,反向传播,参数更新
        # 6. 定期更新目标网络
        
        # 参数说明：
        # transition_dict: 包含多个transition的字典
        pass