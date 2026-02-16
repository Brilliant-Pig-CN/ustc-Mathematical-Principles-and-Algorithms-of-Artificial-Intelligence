import os
import tensorflow as tf
tf.get_logger().setLevel('ERROR')  # 仅显示错误日志
import numpy as np
import pickle

EPOCHS = 10
lr = 1e-3
Dropout_p = 0.5
BATCH_SIZE = 128
class CNN(tf.keras.Model):
    def __init__(self):
        super(CNN, self).__init__()

        """
        定义卷积神经网络结构：
        - 两个卷积层，每个卷积层后接ReLU激活函数和最大池化层。
        - 两个全连接层，最后一个全连接层输出10个类别（CIFAR-10数据集有10个类别）。
        - 添加Dropout层以防止过拟合。
        """ 

        # 第1_1个卷积层：输入3通道（RGB图像），输出64通道，使用3x3卷积核，边缘填充'same'
        # 作用：提取图像的低级特征（如边缘、线条）
        self.conv1_1 = tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu')

        # 第1_2个卷积层：输入64通道，输出64通道，同样使用3x3卷积核
        # 作用：提取更复杂的特征（如形状、纹理）
        self.conv1_2 = tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu')

        # 最大池化层：窗口大小2x2，步长2
        # 作用：降低特征图尺寸，减少计算量，同时保留主要特征
        self.pool1 = tf.keras.layers.MaxPooling2D(2)

        # 第2_1个卷积层：输入64通道，输出128通道，同样使用3x3卷积核
        self.conv2_1 = tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu')

        # 第2_2个卷积层：输入128通道，输出128通道，同样使用3x3卷积核
        self.conv2_2 = tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu')

        # 第二个最大池化层：窗口大小2x2，步长2
        # 作用：进一步降低特征图尺寸，减少计算量，同时保留主要特征
        self.pool2 = tf.keras.layers.MaxPooling2D(2)

        # 展平层：将多维特征图展平为一维向量
        # 作用：将卷积层提取的特征进行组合，准备输入全连接层
        self.flatten = tf.keras.layers.Flatten()

        # 第1个全连接层：输入尺寸128*8*8（经过两次池化后的特征图大小），输出512个特征
        # 作用：将卷积层提取的特征进行组合，准备分类
        self.dense1 = tf.keras.layers.Dense(512, activation='relu')

        # 第2个全连接层：输入512个特征，输出10个类别（对应CIFAR-10数据集的10个类别）
        # 作用：将组合后的特征映射到具体的类别上
        self.dense2 = tf.keras.layers.Dense(10)

        # Dropout层：随机丢弃50%的神经元，防止模型过拟合（仅在训练时生效）
        # 作用：通过随机丢弃部分神经元来减少过拟合，提高模型的泛化能力
        self.dropout = tf.keras.layers.Dropout(Dropout_p)  # 添加50%概率的神经元丢弃

    def call(self, inputs, training=False):
        """
        定义数据的前向传播过程：
        inputs: 输入图像数据（形状：[batch_size, 32, 32, 3]）
        training: 是否处于训练模式（用于启用或禁用Dropout）
        返回值：10个类别的预测概率（形状：[batch_size, 10]）
        """

        # 卷积层1_1 -> ReLU激活 -> 卷积层1_2 -> 池化（输出形状：[batch_size, 16, 16, 64]）
        x = self.conv1_1(inputs)

        # 卷积层1_2 -> ReLU激活 -> 池化（输出形状：[batch_size, 16, 16, 64]）
        x = self.conv1_2(x)

        # 最大池化层1（输出形状：[batch_size, 8, 8, 64]）
        x = self.pool1(x)

        # 卷积层2_1 -> ReLU激活 -> 卷积层2_2 -> 池化（输出形状：[batch_size, 8, 8, 128]）
        x = self.conv2_1(x)

        # 卷积层2_2 -> ReLU激活 -> 池化（输出形状：[batch_size, 8, 8, 128]）
        x = self.conv2_2(x)

        # 最大池化层2（输出形状：[batch_size, 4, 4, 128]）
        x = self.pool2(x)

        # 将特征图展平为一维向量（形状：[batch_size, 128*4*4]）
        x = self.flatten(x)

        # 全连接层1 -> ReLU激活（输出形状：[batch_size, 512]）
        x = self.dense1(x)

        # 应用Dropout（训练时随机丢弃部分神经元，测试时不丢弃）
        x = self.dropout(x, training=training)  # 仅在训练时启用

        # 全连接层2（输出形状：[batch_size, 10]）
        # 作用：将组合后的特征映射到具体的类别上
        return self.dense2(x)

def load_data():
    """
    加载CIFAR-10数据集
    返回训练集和测试集的TensorFlow数据集对象
    """
    def unpickle(file):
        """
        从文件中加载pickle格式的数据
        file: 文件路径
        返回值：加载的数据
        """
        with open(file, 'rb') as fo:
            return pickle.load(fo, encoding='bytes')
    
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # 训练文件列表（转换为绝对路径）
    train_files = [
        os.path.join(script_dir, f'data/cifar-10-batches-py/data_batch_{i}') 
        for i in range(1, 6)
    ]

    # 测试文件（转换为绝对路径）
    test_file = os.path.join(script_dir, 'data/cifar-10-batches-py/test_batch')
    
    # 加载训练数据
    train_data = []
    train_labels = []
    for f in train_files:
        batch = unpickle(f)
        train_data.append(batch[b'data'])
        train_labels.extend(batch[b'labels'])
    
    # 加载测试数据
    test_batch = unpickle(test_file)
    test_data = test_batch[b'data']
    test_labels = test_batch[b'labels']

    # 数据预处理
    def preprocess(data):
        data = data.reshape(-1, 3, 32, 32).transpose(0,2,3,1)
        return data.astype(np.float32) / 255.0
    
    x_train = preprocess(np.concatenate(train_data))
    x_test = preprocess(test_data)
    y_train = np.array(train_labels)
    y_test = np.array(test_labels)

    # 创建数据集
    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))
    
    return train_ds, test_ds

def train_epoch(model, optimizer, loss_fn, train_ds, train_acc_metric):
    """
    训练一个epoch
    model: CNN模型实例
    optimizer: 优化器实例
    loss_fn: 损失函数实例
    train_ds: 训练数据集
    train_acc_metric: 训练准确率指标实例
    返回值：当前epoch的损失和训练准确率
    """
    for x_batch, y_batch in train_ds:
        with tf.GradientTape() as tape:
            preds = model(x_batch, training=True)   # 前向传播，获取预测结果
            loss = loss_fn(y_batch, preds)  # 计算损失
        grads = tape.gradient(loss, model.trainable_variables)  # 计算梯度
        optimizer.apply_gradients(zip(grads, model.trainable_variables))    # 更新模型参数
        train_acc_metric.update_state(y_batch, preds)   # 更新训练准确率指标
    return loss, train_acc_metric.result()

def test_epoch(model, loss_fn, test_ds, test_acc_metric):
    for x_batch, y_batch in test_ds:
        preds = model(x_batch, training=False)  # 前向传播，获取预测结果
        loss = loss_fn(y_batch, preds)  # 计算损失
        test_acc_metric.update_state(y_batch, preds)    # 更新测试准确率指标
    return loss, test_acc_metric.result()

def main():

    # 获取当前脚本路径，注意PBS系统中运行程序一定要绝对路径！！！
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # 加载数据
    train_ds, test_ds = load_data()
    
    # 准备数据集
    train_ds = train_ds.shuffle(10000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    
    # 初始化模型和组件
    model = CNN()
    optimizer = tf.keras.optimizers.Adam(lr)    # 使用Adam优化器
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)   # 使用稀疏分类交叉熵损失函数
    train_acc_metric = tf.keras.metrics.SparseCategoricalAccuracy()
    test_acc_metric = tf.keras.metrics.SparseCategoricalAccuracy()
    
    modelsaveweight = os.path.join(script_dir, "best_model.h5")
    # 训练循环
    best_acc = 0.0
    for epoch in range(EPOCHS):
        # 训练阶段
        train_loss, train_acc = train_epoch(
            model, optimizer, loss_fn, train_ds, train_acc_metric
        )
        # 测试阶段
        test_loss, test_acc = test_epoch(
            model, loss_fn, test_ds, test_acc_metric
        )
        
        # 重置指标状态
        train_acc_metric.reset_state()
        test_acc_metric.reset_state()
        
        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            model.save_weights(modelsaveweight)
        
        print(f"Epoch {epoch+1}/{EPOCHS}")
        print(f"Train Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")
        print(f"Test Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}\n")
    
    # 加载最佳权重
    model.load_weights(modelsaveweight)
    
    # 最终评估
    test_acc_metric.reset_state()
    _, test_acc = test_epoch(model, loss_fn, test_ds, test_acc_metric)
    print(f"The final test accuracy: {test_acc:.4f}")
    
    # 保存完整模型
    modelsavepath = os.path.join(script_dir, "model/cifar10_cnn_tf.keras")
    model.save(modelsavepath) 

if __name__ == "__main__":
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
    main()