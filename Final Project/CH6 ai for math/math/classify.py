import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from transformers import BertForSequenceClassification, BertTokenizerFast
from torch.optim import AdamW
import re
from formula_extractor import FormulaParser
from expr_calculate import SixLayerNet as expr_model
import expr_calculate as ec
import numpy as np
import sympy as sp
# 自定义分词器
train_data = [
    "拟合一个代数表达式 y = a*x + b",
    "在一个笼子里，有鸡和兔共 35 个头，94 只脚。问鸡和兔各有多少只？",
    "用神经网络拟合表达式 f(x) = x^2 + 2*x + 1",
    "若三角形三边是 5, 12, 13，计算三个角度"
    "将圆锥曲线的方程 y = x^2 是否经过(1,2)"
]
train_labels = [3, 0, 3, 4, 2]
#以上为训练数据示例，请替换为classify_data.txt中的训练数据
class CustomTokenizer:
    """
    自定义文本分词器
    
    功能：
        1. 根据特殊词表进行分词
        2. 将分词结果转换为ID序列
        3. 处理未登录词（OOV）
    """
    def __init__(self, special_words):
        """
        初始化分词器
        
        参数:
            special_words: list[str] - 特殊词语列表，这些词语会被保留为独立token
        """
        self.special_words = special_words
        self.unk_token = "[UNK]"
        self.vocab = {word: idx for idx, word in enumerate(special_words, start=1)}
        self.vocab[self.unk_token] = 0

    def tokenize(self, text):
        """
        执行文本分词
        
        参数:
            text: str - 输入文本
            
        返回:
            list[str] - 分词结果，非特殊词替换为[UNK]
        """
        tokens = []
        for word in re.findall(r'\w+|[^\w\s]', text):
            if word in self.special_words:
                tokens.append(word)
            else:
                tokens.append(self.unk_token)
        return tokens

    def convert_tokens_to_ids(self, tokens):
        """
        将分词转换为ID序列
        
        参数:
            tokens: list[str] - 分词结果列表
            
        返回:
            list[int] - 对应的token ID序列
        """
        return [self.vocab.get(token, self.vocab[self.unk_token]) for token in tokens]

    def encode(self, text):
        """
        完整编码流程：文本 → 分词 → ID序列
        
        参数:
            text: str - 输入文本
            
        返回:
            list[int] - 编码后的ID序列
        """
        tokens = self.tokenize(text)
        input_ids = self.convert_tokens_to_ids(tokens)
        return input_ids

# 自定义数据集类
class CustomDataset(Dataset):
    """
    自定义文本分类数据集
    
    功能：
        1. 加载原始文本和标签
        2. 执行文本编码和填充
        3. 生成模型可用的数据格式
    """
    def __init__(self, texts, labels, tokenizer, max_length):
        """
        初始化数据集
        
        参数:
            texts: list[str] - 原始文本列表
            labels: list[int] - 对应标签列表
            tokenizer: CustomTokenizer - 文本编码器
            max_length: int - 最大序列长度
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        """
        获取数据集样本数
        
        返回:
            int - 总样本数量
        """
        return len(self.texts)

    def __getitem__(self, idx):
        """
        获取单个样本数据
        
        参数:
            idx: int - 样本索引
            
        返回:
            dict - 包含编码文本和标签的字典
        """
        text = self.texts[idx]
        label = self.labels[idx]
        input_ids = self.tokenizer.encode(text)
        input_ids = input_ids[:self.max_length]
        padding_length = self.max_length - len(input_ids)
        input_ids = input_ids + [0] * padding_length
        attention_mask = [1] * len(input_ids)
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            # 可以保留attention_mask但不使用（或直接移除）
            'labels': torch.tensor(label, dtype=torch.long)
        }


# 特殊词语词表，不在词语表中的词将被替换为[UNK]，这是一种非常粗糙的分词方法。事实上你也可以采用自己的分词方法,当然如果你延用这种方法，你需要将你的词语表中的词语加入到special_words中
special_words = ["拟合", "表达式", "鸡", "兔", "头",",","^2","+","=","-","*","脚"]
custom_tokenizer = CustomTokenizer(special_words)
print(custom_tokenizer.vocab)
# 数据集和数据加载器
max_length = 32
train_dataset = CustomDataset(train_data, train_labels, custom_tokenizer, max_length)
train_dataloader = DataLoader(train_dataset, batch_size=2, shuffle=True)

# 替换模型构建部分
class CustomClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.fc1 = nn.Linear(embed_dim * max_length, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 2)
        self.dropout = nn.Dropout(0.3)

    def forward(self, input_ids):
        embedded = self.embedding(input_ids)  # [batch_size, seq_len, embed_dim]
        flattened = embedded.view(embedded.size(0), -1)  # [batch_size, seq_len*embed_dim]
        output = torch.relu(self.fc1(flattened))
        output = self.dropout(output)
        return self.fc2(output)

class EnhancedClassifier(nn.Module):
    """
    增强版文本分类模型
    
    结构：
        1. 词嵌入层
        2. 双向LSTM层
        3. 全连接分类层
        4. 批归一化层
    """
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, num_classes=20):
        """
        初始化分类模型
        
        参数:
            vocab_size: int - 词表大小
            embed_dim: int - 词向量维度（默认128）
            hidden_dim: int - LSTM隐藏层维度（默认256）
            num_classes: int - 分类类别数（默认20）
        """
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.bn1 = nn.BatchNorm1d(embed_dim)  # 新增批归一化
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)  
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim*2, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)  # 修改输出维度为类别数
        )

    def forward(self, input_ids):
        embedded = self.embedding(input_ids)  # [batch_size, seq_len, embed_dim]
        embedded = self.bn1(embedded.permute(0, 2, 1)).permute(0, 2, 1)  # 批归一化
        lstm_out, _ = self.lstm(embedded)  # [batch_size, seq_len, hidden_dim*2]
        pooled = torch.mean(lstm_out, dim=1)  # 序列池化
        return self.fc(pooled)

# 初始化模型
model = EnhancedClassifier(vocab_size=len(custom_tokenizer.vocab))
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)  # 新增设备迁移

# 修改优化器配置
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)  # 新增权重衰减
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)  # 新增学习率调度

# 修改训练循环（添加验证逻辑）
for epoch in range(20):
    model.train()
    total_loss = 0
    for batch in train_dataloader:
        input_ids = batch['input_ids'].to(device)
        labels = batch['labels'].to(device)  # 直接使用真实标签
        
        optimizer.zero_grad()
        outputs = model(input_ids)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        
        total_loss += loss.item()
        loss.backward()
        optimizer.step()
    
    print(f'Epoch {epoch + 1}/20, Loss: {total_loss / len(train_dataloader):.4f}')

# 测试
def classify_question(question):
    """
    问题分类入口函数
    
    参数:
        question: str - 用户输入的自然语言问题
        
    返回:
        int - 预测的类别ID
        
    处理流程:
        1. 文本编码和填充
        2. 加载模型进行推理
        3. 输出分类结果
    """
    model.eval()
    input_ids = custom_tokenizer.encode(question)
    input_ids = input_ids[:max_length]
    padding_length = max_length - len(input_ids)
    input_ids = input_ids + [0] * padding_length
    
    # 移除attention_mask相关代码
    input_ids = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(input_ids)  # 只传入input_ids
        logits = outputs
        predicted_class = torch.argmax(logits, dim=1).item()
    
    return predicted_class

