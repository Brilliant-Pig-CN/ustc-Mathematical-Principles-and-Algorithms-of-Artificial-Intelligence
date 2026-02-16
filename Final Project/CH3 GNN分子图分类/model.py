import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
# 参考simple_GCN.jpg 定义图神经网络模型
class GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, dropout): # 输入维度、隐藏层维度、输出维度、层数、dropout概率（暂未使用）
        super(GCN, self).__init__()
        # TODO: 按照simple_GCN.jpg模型架构图，在GCN类的初始化函数中定义模型的基本组件，包括GCNConv层、global mean pooling层等等
        self.convs = None
        self.linear = None
        self.softmax = None
        self.pooling = None
        ############# Your code here ############
        ## Note:
        ## 1. 使用torch.nn.ModuleList类型定义self.convs，self.convs有num_layers个GCNConv层，这在处理多层GCN时会很有用
        ## 2. GCNConv层需要指定的初始化参数为(in_channels, out_channels)
        ## 可参考官方文档https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GCNConv.html#torch_geometric.nn.conv.GCNConv
        ## 3. global_mean_pool是全局平均池化层，用于将节点特征转换成图特征
        ## 可参考官方文档https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.pool.global_mean_pool.html#torch_geometric.nn.pool.global_mean_pool
        ## 4. Linear层用于映射图特征到输出(输出维度即图类别数)
        ## 5. torch.nn.LogSoftmax
        
        #########################################

        # self.dropout = dropout


    def forward(self, x, edge_index, batch):# x是节点特征，edge_index是边的信息（邻接矩阵），batch是节点所属的图的索引
        out = None
        #TODO: 实现GCN的前向传播过程
        ############# Your code here ############
        ## Note:
        ## 1. 对输入数据做前向传播操作（GCNConv、ReLu）
        ## 2. 使用global_mean_pool将节点特征转换成图特征(batch参数在这里很重要)
        ## 3. 最后的输出是一个shape为(batch_size, output_dim)的张量

        return out
    
    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        self.linear.reset_parameters()


class GNNLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GNNLayer, self).__init__()

    
    def reset_parameters(self):
        pass

    def forward(self, x, edge_index):
        # x: [N, in_channels]，edge_index: [2, E]
        # 注意：当我们使用minibatch时，上述N表示batch中所有图的节点数之和
        # 提示：如果你需要使用邻接矩阵进行计算，你需要考虑edge_index的shape
        #       以及如何将其转换为邻接矩阵，以及是否加自环边
        #       你可以参考torch_geometric.utils中的相关函数（如to_dense_adj, add_self_loops）
        return
    

    # 消息计算
    def message(self, x_j, edge_index):
        # 提示：你希望每个节点的消息定义是怎么样的？
        # e.g. （1）消息可以就是节点特征本身
        #      （2）消息可以是节点特征经过线性变换后的结果
        return x_j
    
    # 聚合消息
    def aggregate(self, message, adj):
        # 提示：你希望每个节点的消息聚合是怎么样的？
        #      在聚合时是如何处理不同节点的消息的？(主要是邻居节点和自身节点的区别)
        #      是否对他们进行区分取决于你想要的聚合方式
        # e.g. （1）聚合方式可以是求平均
        #       (2) 聚合方式可以是求平均后经过线性变换和激活
        return

 

# 利用上述GNNLayer实现my_GNN   
class my_GNN(nn.Module):
    def __init__(self, args):
        super(my_GNN, self).__init__()
        # 图神经网络中的参数

    def forward(self, x, edge_index, batch):
        return
    
