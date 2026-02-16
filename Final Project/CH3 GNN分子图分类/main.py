from torch.utils.tensorboard import SummaryWriter
from torch_geometric.data import DataLoader
from model import GCN  # 导入自定义的GCN模型
from torch_geometric.datasets import TUDataset
import torch
import torch.nn as nn
import os
from datetime import datetime


# 这个文件中的代码主要是实现了模型的训练、验证和评估过程，其中主要是pytorch框架的使用
# 大家对代码有疑问或者在补全时有困难可以去参考一些pytorch的官方文档以及相应的教程
# https://pytorch.org/tutorials/
# 当然询问LLM也是一个很好地选择，你可以询问某一段代码的作用，或者询问某个函数的用法

# train函数用于模型的训练
def train(model, train_loader, optimizer, loss_fn, epoch, device):
    avg_loss = 0
    ## TODO：实现模型的训练过程
    ## 1. 设置模型为训练模式
    ## 2. 遍历train_loader，对每个batch的数据进行前向传播、计算loss、反向传播和参数更新
    ##    a.梯度清零
    ##    b.前向传播
    ##    c.计算loss
    ##    d.反向传播
    ##    e.参数更新
    ## 3. 返回每个epoch的平均loss
    
    return avg_loss

# val函数用于模型的验证
def val(model, val_loader, loss_fn, device):
    avg_loss = 0
    ## TODO：实现模型的验证过程
    ## 1. 设置模型为评估模式
    ## 2. 遍历val_loader，对每个batch的数据进行前向传播、计算loss
    ##    a.前向传播
    ##    b.计算loss
    ## 3. 返回每个epoch的平均loss
    
    return avg_loss
# eval函数用于模型的评估
def eval(model, test_loader, device):
    acc = 0
    ## TODO：实现模型的评估过程
    ## 1. 设置模型为评估模式
    ## 2. 遍历test_loader，对每个batch的数据进行前向传播、计算预测准确率
    ##    a.前向传播
    ##    b.计算预测准确率,预测结果与标签一致则认为预测正确
    ## 3. 返回模型在test_loader上的平均准确率
    
    return acc


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    # 设置全局随机种子
    torch.manual_seed(12345)
    # 加载 TUDataset 中的 NCI1 数据集，root 是数据集的存储路径(在集群中运行时建议使用绝对路径)，name 是数据集的名称
    # (这里的TUDataset是一个类，用于加载图数据集，NCI1是其中的一个数据集)
    nci1_dataset = TUDataset(root='./data', name='NCI1') # 会自动下载数据集，并且对数据集进行预处理, 对数据集索引即可得到单个的图数据

    # 将数据集划分为训练集和验证集和测试集
    # 通常在训练过程中，我们会使用随机梯度下降算法，一次输入batch_size个数据。
    # 而对于图数据而言，不同图的节点个数，边的条数可能并不相同，简单地堆叠在一起并不可行。
    # 为了实现批量处理数据，在PyTorch Geometric中使用一个额外的属性batch来标记节点所属的图，例如batch_size为n时:
    #         batch = [0, ..., 0, 1, ..., n - 2, n - 1, ..., n - 1]
    # batch在对图数据分类时很关键，我们需要根据这个属性来确定对哪些节点特征做平均得到最终的图特征。
    dataset = nci1_dataset.shuffle()
    train_dataset = dataset[:int(0.8 * len(dataset))]
    val_dataset = dataset[int(0.8 * len(dataset)):int(0.9 * len(dataset))]
    test_dataset = dataset[int(0.9 * len(dataset)):]

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # 定义模型
    model = GCN(dataset.num_node_features, args["hidden_dim"], dataset.num_classes, args["num_layers"], args["dropout"]).to(device)
    # 定义损失函数和优化器
    loss_fn = nn.NLLLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args["lr"])
    
    # 模型保存路径(在集群中运行时建议使用绝对路径)
    os.makedirs("./logs/checkpoint", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    
    # 初始化 TensorBoard writer (在集群中运行时建议使用绝对路径)
    writer = SummaryWriter("./logs/" + timestamp)
    # 训练和评估循环
    model.reset_parameters()
    best_val_acc = 0.0
    best_model_state = None

    for epoch in range(1, 1 + args["epochs"]):
        print('Training...')
        train_loss = train(model, train_loader, optimizer, loss_fn, epoch, device)
        # 记录loss到TensorBoard
        writer.add_scalar('Loss/train', train_loss, epoch)

        with torch.no_grad():
            print('Validating...')
            val_loss = val(model, val_loader, loss_fn, device)
            # 记录loss到TensorBoard
            writer.add_scalar('Loss/val', val_loss, epoch)
            print(f'Epoch: {epoch:03d}, train_loss: {train_loss:.4f}, val_loss: {val_loss:.4f}')
            
            # 在验证集上评估模型
            print('Evaluating...')
            val_acc = eval(model, val_loader, device)
            writer.add_scalar('Accuracy/val', val_acc, epoch)
            print(f'Epoch: {epoch:03d}, Val Accuracy: {val_acc:.4f}')
            
            # 保存在val数据集上准确率最高的模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = model.state_dict()
                torch.save(best_model_state, "./logs/checkpoint/best_model.pth")

    # 在测试集上评估模型
    print('Loading best model...')
    model.load_state_dict(torch.load("./logs/checkpoint/best_model.pth"))
    print('Testing...')
    test_acc = eval(model, test_loader, device)
    print(f'Test Accuracy: {test_acc:.4f}')
    # 关闭 TensorBoard writer
    writer.close()


if __name__ == "__main__":
    # 设置超参数
    args = {
        "hidden_dim": 128,
        "num_layers": 3,
        "dropout": 0.5,
        "lr": 0.001,
        "epochs": 60,
    }
    main(args)