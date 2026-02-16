import gym
import random
import torch
import numpy as np
from DQN import DQN, ReplayBuffer
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime
import os

"""TODO: 超参数设置区域"""
# -------------------------------
# 学习率
lr = 
# 总训练回合数
num_episodes = 
# 网络隐藏层维度(默认只有一层隐藏层,大家可以根据需求修改)
hidden_dim = 
# 折扣因子
gamma = 
# 探索率
epsilon = 
# 目标网络更新频率
target_update = 
# 经验回放池容量
buffer_size = 
# 开始训练的最小数据量
minimal_size = 
# 批大小
batch_size = 
# 随机种子(建议固定以复现结果)
_seed = 
random.seed(_seed)
np.random.seed(_seed)
torch.manual_seed(_seed)
# -------------------------------

"""TODO: 选择计算设备"""
device = 

"""TODO: 环境初始化"""
env_name = ''  # 选择环境('CartPole-v1', 'MountainCar-v0', 'Acrobot-v1')
env = gym.make(env_name)

"""TODO: 创建经验回放池实例"""
replay_buffer = 

"""确定状态和动作空间维度"""
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

""""TODO: 创建DQN网络实例"""
agent = 

return_list = []
for i_episode in tqdm(range(num_episodes), desc="Episodes"):
    """"TODO: 训练主循环"""
    # 需要完成的操作：
    # 1. 重置环境并获取初始状态(HINT: 使用env.reset()),初始化done为False
    # 2. 进入循环,与环境交互,直到done为True
    # 3. 在循环中，根据当前状态选择动作
    # 4. 将经验存入经验回放池
    # 5. 如果经验回放池中的数据量大于等于minimal_size，则开始更新网络
    # 6. 将回合奖励加入return_list


"""训练结果保存"""
# -------------------------------
# 获取当前时间戳
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# 创建 checkpoint 下以 timestamp 为名称的子文件夹
subfolder = os.path.join("checkpoint", timestamp)
os.makedirs(subfolder, exist_ok=True)

# 保存模型到子文件夹中
filepath = os.path.join(subfolder, "model.pth")
torch.save(agent.q_net.state_dict(), filepath)

# 绘制并保存图片到子文件夹中
episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('DQN on {}'.format(env_name))
plt.savefig(os.path.join(subfolder, "rewards.png"))
plt.show()

# -------------------------------
