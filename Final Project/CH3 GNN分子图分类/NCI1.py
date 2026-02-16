from torch_geometric.datasets import TUDataset


# 可视化图结构
from torch_geometric.utils import to_networkx
import networkx as nx
import matplotlib.pyplot as plt
def visualize_graph(data):
    G = to_networkx(data, to_undirected=True)
    plt.figure(figsize=(6, 6))
    node_color = data.x.numpy() if data.x.dim() == 1 else data.x.argmax(dim=1).numpy()
    nx.draw(G, node_color=node_color, with_labels=True)
    plt.show()

if __name__ == "__main__":
    # 加载 TUDataset 中的 NCI1 数据集，root 是数据集的存储路径，name 是数据集的名称
    # (这里的TUDataset是一个类，用于加载图数据集，NCI1是其中的一个数据集)
    # (在集群中运行时建议使用绝对路径)
    nci1_dataset = TUDataset(root='./data', name='NCI1') # 会自动下载数据集，并且对数据集进行预处理, 对数据集索引即可得到单个的图数据

    # 大家可以通过打印来查看返回数据集的数据格式，弄清楚不同属性以及维度的含义。
    print(nci1_dataset)
    print(type(nci1_dataset))
    print(nci1_dataset.num_classes) # 输出数据集的类别数
    print(type(nci1_dataset[0])) # 输出数据集的第一个图数据

    visualize_graph(nci1_dataset[0])
