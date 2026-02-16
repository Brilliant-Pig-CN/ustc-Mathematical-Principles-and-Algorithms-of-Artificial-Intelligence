# 代码部分（完整可运行代码）

import numpy as np
import sys

exp_type = sys.argv[1] # 'linear' or 'nonlinear'
if exp_type not in ['linear', 'nonlinear']:
    raise Exception("`exp_type` parameter should be 'linear' or 'nonlinear'.")

np.random.seed(0)

def generate_linear_data(n_samples_per_class=100, n_features=10):
    """
    生成线性可分的高维多类数据
    参数：
        n_samples_per_class : 每个类别的样本数
        n_features : 总特征维度
    返回：
        X : 数据矩阵 (n_samples, n_features)
        y : 标签 (n_samples,)
    """
    X = []
    y = []
    for class_idx in range(4):
        mean = np.zeros(n_features)
        mean[class_idx] = 5
        data = np.random.normal(loc=mean, scale=1, 
                               size=(n_samples_per_class, n_features))
        labels = np.full(n_samples_per_class, class_idx, dtype=int)
        X.append(data)
        y.append(labels)

    X = np.vstack(X)
    y = np.concatenate(y)
    shuffle_idx = np.random.permutation(len(y))
    return X[shuffle_idx], y[shuffle_idx]

def generate_nonlinear_data(n_samples_per_class=100, n_features=10):
    """
    生成非线性可分的高维多类数据
    参数：
        n_samples_per_class : 每个类别的样本数
        n_features : 总特征维度(必须 >= 4)
    返回：
        X : 数据矩阵 (n_samples, n_features)
        y : 标签 (n_samples,)
    """
    noise = 0.3
    np.random.seed(42)
    assert n_features >= 4, "特征维度需至少为4"

    X = []
    y = []
    
    # 生成四类数据的核心非线性结构
    for class_idx in range(4):
        # 生成基础结构（前4个维度定义非线性关系）
        base_dims = np.zeros((n_samples_per_class, 4))
        
        # 不同类别的非线性模式
        if class_idx == 0:
            # 环形数据（内环）
            theta = np.linspace(0, 2*np.pi, n_samples_per_class)
            r = 2 + noise * np.random.randn(n_samples_per_class)
            base_dims[:, 0] = r * np.cos(theta)
            base_dims[:, 1] = r * np.sin(theta)
        elif class_idx == 1:
            # 环形数据（外环）
            theta = np.linspace(0, 2*np.pi, n_samples_per_class)
            r = 4 + noise * np.random.randn(n_samples_per_class)
            base_dims[:, 0] = r * np.cos(theta)
            base_dims[:, 1] = r * np.sin(theta)
        elif class_idx == 2:
            # 月牙形数据（类似sklearn的make_moons）
            theta = np.linspace(0, np.pi, n_samples_per_class)
            r = 3 + noise * np.random.randn(n_samples_per_class)
            base_dims[:, 2] = r * np.cos(theta)
            base_dims[:, 3] = r * np.sin(theta) + 2.5
        else:
            # 螺旋形数据
            theta = np.linspace(0, 4*np.pi, n_samples_per_class)
            r = np.linspace(0.5, 3, n_samples_per_class)
            base_dims[:, 2] = r * np.cos(theta)
            base_dims[:, 3] = r * np.sin(theta)
        
        # 添加噪声到其他维度
        noise_dims = noise * np.random.randn(n_samples_per_class, n_features-4)
        full_data = np.hstack([base_dims, noise_dims])
        
        X.append(full_data)
        y.extend([class_idx] * n_samples_per_class)
    
    X = np.vstack(X)
    y = np.array(y)
    return X, y

def relu(x):
    '''
    ReLU 函数
    '''
    return np.maximum(0, x)

def relu_derivative(x):
    '''
    ReLU 函数的导数
    '''
    return (x > 0).astype(float)

def softmax(x):
    '''
    Softmax 函数
    '''
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / np.sum(e_x, axis=1, keepdims=True)


class ReluNeuralNetwork:
    def __init__(self, input_size, hidden1_size, hidden2_size, output_size):
        # Xavier初始化
        stddev = np.sqrt(2 / (input_size + hidden1_size))
        self.weights_1 = np.random.normal(0,stddev, (input_size, hidden1_size))
        self.bias_1 = np.zeros((1, hidden1_size))
        

        stddev = np.sqrt(2 / (hidden1_size + hidden2_size))
        self.weights_2 = np.random.normal(0,stddev, (hidden1_size, hidden2_size))
        self.bias_2 = np.zeros((1, hidden2_size))

        stddev = np.sqrt(2 / (hidden2_size + output_size))
        self.weights_3 = np.random.normal(0,stddev, (hidden2_size, output_size))
        self.bias_3 = np.zeros((1, output_size))

    def forward(self, X):

        '''
        前向传播:第一隐藏层激活 a_1 的计算 [代码已经给出]
        '''
        self.z_1 = X @ self.weights_1 + self.bias_1
        self.a_1 = relu(self.z_1)
        
        '''
        TODO: 前向传播:第二隐藏层激活 a_2 的计算 [需要补全 None 代表部分的代码] 
        '''  
        self.z_2 = self.a_1 @ self.weights_2 + self.bias_2
        self.a_2 = relu(self.z_2)
        
        '''
        TODO: 前向传播:输出层 y_pred 的计算 [需要补全 None 代表部分的代码] 
        '''  
        self.z_3 = self.a_2 @ self.weights_3 + self.bias_3
        self.y_pred = softmax(self.z_3)

        return self.y_pred
    

    def backward(self, X, y, batch_size, y_pred, learning_rate):
        '''
        反向传播: self.weights_3, self.bias_3 参数梯度的计算和更新
        '''
        # 计算误差项 e_3
        e_3 = y_pred - y
        # self.weights_3, self.bias_3 参数梯度的计算
        grad_weights_3 = self.a_2.T @ e_3 / batch_size
        bias_weights_3 = np.sum(e_3, axis=0, keepdims=True) / batch_size
        # 梯度下降，更新网络参数
        self.weights_3 -= grad_weights_3 * learning_rate
        self.bias_3 -= bias_weights_3 * learning_rate

        '''
        TODO: 反向传播: self.weights_1, self.bias_1 参数梯度的计算和更新
         [需要补全 None 代表部分的代码] 
        '''
        # 计算误差项 e_2
        e_2 = (e_3 @ self.weights_3.T) * relu_derivative(self.z_2)
        # self.weights_2, self.bias_2 参数梯度的计算
        grad_weights_2 = self.a_1.T @ e_2 / batch_size
        grad_bias_2 = np.sum(e_2, axis=0, keepdims=True) / batch_size
        # 梯度下降，更新网络参数
        self.weights_2 -= grad_weights_2 * learning_rate
        self.bias_2 -= grad_bias_2 * learning_rate
        
        '''
        TODO: 反向传播: self.weights_2, self.bias_2 参数梯度的计算和更新
         [需要补全 None 代表部分的代码] 
        '''
        # 计算误差项 e_1
        e_1 = (e_2 @ self.weights_2.T) * relu_derivative(self.z_1)
        # self.weights_1, self.bias_1 参数梯度的计算
        grad_weights_1 = X.T @ e_1 / batch_size
        grad_bias_1 = np.sum(e_1, axis=0, keepdims=True) / batch_size
        # 梯度下降，更新网络参数
        self.weights_1 -= grad_weights_1 * learning_rate
        self.bias_1 -= grad_bias_1 * learning_rate


    def train(self, X, y, epochs, learning_rate):
        
        for epoch in range(epochs):
            batch_size = X.shape[0]

            # 前向传播过程
            y_pred = self.forward(X)

            # 反向传播过程
            self.backward(X, y, batch_size, y_pred, learning_rate)

            # 训练过程中每隔10个epoch，打印损失函数值
            if epoch % 10 == 0: 
                loss = -np.mean(y * np.log(y_pred + 1e-8))
                print(f"Epoch {epoch}, Loss: {loss:.4f}")


class LinearNeuralNetwork:
    def __init__(self, input_size, hidden1_size, hidden2_size, output_size):
        # Xavier初始化
        stddev = np.sqrt(2 / (input_size + hidden1_size))
        self.weights_1 = np.random.normal(0,stddev, (input_size, hidden1_size))
        self.bias_1 = np.zeros((1, hidden1_size))
        

        stddev = np.sqrt(2 / (hidden1_size + hidden2_size))
        self.weights_2 = np.random.normal(0,stddev, (hidden1_size, hidden2_size))
        self.bias_2 = np.zeros((1, hidden2_size))

        stddev = np.sqrt(2 / (hidden2_size + output_size))
        self.weights_3 = np.random.normal(0,stddev, (hidden2_size, output_size))
        self.bias_3 = np.zeros((1, output_size))

    def forward(self, X):

        '''
        TODO: 前向传播:第一隐藏层激活 a_1 的计算 [需要补全 None 代表部分的代码] 
        '''
        self.z_1 = X @ self.weights_1 + self.bias_1
        self.a_1 = self.z_1
        
        '''
        TODO: 前向传播:第二隐藏层激活 a_2 的计算 [需要补全 None 代表部分的代码] 
        '''  
        self.z_2 = self.a_1 @ self.weights_2 + self.bias_2
        self.a_2 = self.z_2
        
        '''
        TODO: 前向传播:输出层 y_pred 的计算 [需要补全 None 代表部分的代码] 
        '''  
        self.z_3 = self.a_2 @ self.weights_3 + self.bias_3
        self.y_pred = softmax(self.z_3)
        return self.y_pred
    

    def backward(self, X, y, batch_size, y_pred, learning_rate):
        '''
        TODO: 反向传播: self.weights_3, self.bias_3 参数梯度的计算和更新
         [需要补全 None 代表部分的代码] 
        '''
        # 计算误差项 e_3
        e_3 = y_pred - y
        # self.weights_3, self.bias_3 参数梯度的计算
        grad_weights_3 = self.a_2.T @ e_3 / batch_size
        bias_weights_3 = np.sum(e_3, axis=0, keepdims=True) / batch_size
        # 梯度下降，更新网络参数
        self.weights_3 -= grad_weights_3 * learning_rate
        self.bias_3 -= bias_weights_3 * learning_rate

        '''
        TODO: 反向传播: self.weights_2, self.bias_2 参数梯度的计算和更新
         [需要补全 None 代表部分的代码] 
        '''
        # 计算误差项 e_2
        e_2 = e_3 @ self.weights_3.T 
        # self.weights_2, self.bias_2 参数梯度的计算
        grad_weights_2 = self.a_1.T @ e_2 / batch_size
        grad_bias_2 = np.sum(e_2, axis=0, keepdims=True) / batch_size
        # 梯度下降，更新网络参数
        self.weights_2 -= grad_weights_2 * learning_rate
        self.bias_2 -= grad_bias_2 * learning_rate
        
        '''
        TODO: 反向传播: self.weights_1, self.bias_1 参数梯度的计算和更新
         [需要补全 None 代表部分的代码] 
        '''
        # 计算误差项 e_1
        e_1 = e_2 @ self.weights_2.T
        # self.weights_1, self.bias_1 参数梯度的计算
        grad_weights_1 = X.T @ e_1 / batch_size
        grad_bias_1 = np.sum(e_1, axis=0, keepdims=True) / batch_size
        # 梯度下降，更新网络参数
        self.weights_1 -= grad_weights_1 * learning_rate
        self.bias_1 -= grad_bias_1 * learning_rate


    def train(self, X, y, epochs, learning_rate):

        for epoch in range(epochs):
            batch_size = X.shape[0]

            # 前向传播过程
            y_pred = self.forward(X)

            # 反向传播过程
            self.backward(X, y, batch_size, y_pred, learning_rate)

            # 训练过程中每隔10个epoch，打印损失函数值
            if epoch % 10 == 0: 
                loss = -np.mean(y * np.log(y_pred + 1e-8))
                print(f"Epoch {epoch}, Loss: {loss:.4f}")


# 生成数据供训练、测试使用
if exp_type == 'nonlinear':
    # 生成非线性可分的数据（训练集，测试集）
    X_train, y_train = generate_nonlinear_data(n_samples_per_class=100, n_features=10)
    X_test, y_test = generate_nonlinear_data(n_samples_per_class=100, n_features=10)
    
else:
    # 生成线性可分的数据（训练集，测试集）
    X_train, y_train = generate_linear_data(n_samples_per_class=100, n_features=10)
    X_test, y_test = generate_linear_data(n_samples_per_class=100, n_features=10)

'''
生成数据信息:
X : 数据矩阵 shape = (n_samples, n_features) = (400, 10)
y : 标签 shape = (n_samples,) = (400,)
'''
print(X_train.shape, y_train.shape)
print('具体例子 X_train[0]:', X_train[0])
print('具体例子 y_train[0]:', y_train[0])

'''
将标签y转换one-hot向量
'''
y_train_onehot = np.eye(4)[y_train]
y_test_onehot = np.eye(4)[y_test]

print('具体例子 y_train_onehot[0]:', y_train_onehot[0])


# 配置神经网络中间层的尺寸
input_size = X_train.shape[1] # input_size = 10
hidden1_size = 16  
hidden2_size = 16
output_size = 4

# 初始化神经网络
nn_non_linear = ReluNeuralNetwork(input_size, hidden1_size, hidden2_size, output_size)
nn_linear = LinearNeuralNetwork(input_size, hidden1_size, hidden2_size, output_size)

# 训练神经网络
learning_rate = 0.1
nn_non_linear.train(X_train, y_train_onehot, epochs=300, learning_rate=learning_rate)
nn_linear.train(X_train, y_train_onehot, epochs=300, learning_rate=learning_rate)

# 进行预测并评估准确率
predictions = nn_non_linear.forward(X_test)
predicted_classes = np.argmax(predictions, axis=1)
accuracy = np.mean(predicted_classes == y_test)
print(f"非线性模型测试准确率: {accuracy:.2f}")

predictions = nn_linear.forward(X_test)
predicted_classes = np.argmax(predictions, axis=1)
accuracy = np.mean(predicted_classes == y_test)
print(f"线性模型测试准确率: {accuracy:.2f}")

# 运行结果
# nonlinear
'''
(400, 10) (400,)
具体例子 X_train[0]: [ 2.14901425  0.          0.          0.         -0.42461122 -0.1261936
 -0.10281435 -0.24068318 -0.04838571  0.12121526]
具体例子 y_train[0]: 0
具体例子 y_train_onehot[0]: [1. 0. 0. 0.]
Epoch 0, Loss: 0.3772
Epoch 10, Loss: 0.2715
Epoch 20, Loss: 0.2388
Epoch 30, Loss: 0.2192
Epoch 40, Loss: 0.2046
Epoch 50, Loss: 0.1924
Epoch 60, Loss: 0.1817
Epoch 70, Loss: 0.1719
Epoch 80, Loss: 0.1629
Epoch 90, Loss: 0.1542
Epoch 100, Loss: 0.1457
Epoch 110, Loss: 0.1365
Epoch 120, Loss: 0.1267
Epoch 130, Loss: 0.1174
Epoch 140, Loss: 0.1087
Epoch 150, Loss: 0.1008
Epoch 160, Loss: 0.0936
Epoch 170, Loss: 0.0869
Epoch 180, Loss: 0.0807
Epoch 190, Loss: 0.0748
Epoch 200, Loss: 0.0694
Epoch 210, Loss: 0.0644
Epoch 220, Loss: 0.0597
Epoch 230, Loss: 0.0554
Epoch 240, Loss: 0.0514
Epoch 250, Loss: 0.0477
Epoch 260, Loss: 0.0443
Epoch 270, Loss: 0.0411
Epoch 280, Loss: 0.0381
Epoch 290, Loss: 0.0354
Epoch 0, Loss: 0.4787
Epoch 10, Loss: 0.2504
Epoch 20, Loss: 0.2354
Epoch 30, Loss: 0.2276
Epoch 40, Loss: 0.2225
Epoch 50, Loss: 0.2189
Epoch 60, Loss: 0.2164
Epoch 70, Loss: 0.2144
Epoch 80, Loss: 0.2129
Epoch 90, Loss: 0.2117
Epoch 100, Loss: 0.2107
Epoch 110, Loss: 0.2098
Epoch 120, Loss: 0.2091
Epoch 130, Loss: 0.2085
Epoch 140, Loss: 0.2080
Epoch 150, Loss: 0.2075
Epoch 160, Loss: 0.2071
Epoch 170, Loss: 0.2067
Epoch 180, Loss: 0.2064
Epoch 190, Loss: 0.2060
Epoch 200, Loss: 0.2058
Epoch 210, Loss: 0.2055
Epoch 220, Loss: 0.2053
Epoch 230, Loss: 0.2051
Epoch 240, Loss: 0.2049
Epoch 250, Loss: 0.2047
Epoch 260, Loss: 0.2045
Epoch 270, Loss: 0.2044
Epoch 280, Loss: 0.2042
Epoch 290, Loss: 0.2041
非线性模型测试准确率: 0.99
线性模型测试准确率: 0.57
'''
# linear
'''
(400, 10) (400,)
具体例子 X_train[0]: [ 4.60477102 -1.15942052 -0.08593077  0.19429294  0.87583276 -0.11510747
  0.45741561 -0.96461201 -0.78262916 -0.1103893 ]
具体例子 y_train[0]: 0
具体例子 y_train_onehot[0]: [1. 0. 0. 0.]
Epoch 0, Loss: 0.4146
Epoch 10, Loss: 0.0882
Epoch 20, Loss: 0.0328
Epoch 30, Loss: 0.0173
Epoch 40, Loss: 0.0112
Epoch 50, Loss: 0.0082
Epoch 60, Loss: 0.0064
Epoch 70, Loss: 0.0052
Epoch 80, Loss: 0.0044
Epoch 90, Loss: 0.0038
Epoch 100, Loss: 0.0033
Epoch 110, Loss: 0.0030
Epoch 120, Loss: 0.0027
Epoch 130, Loss: 0.0024
Epoch 140, Loss: 0.0022
Epoch 150, Loss: 0.0021
Epoch 160, Loss: 0.0019
Epoch 170, Loss: 0.0018
Epoch 180, Loss: 0.0017
Epoch 190, Loss: 0.0015
Epoch 200, Loss: 0.0015
Epoch 210, Loss: 0.0014
Epoch 220, Loss: 0.0013
Epoch 230, Loss: 0.0012
Epoch 240, Loss: 0.0012
Epoch 250, Loss: 0.0011
Epoch 260, Loss: 0.0011
Epoch 270, Loss: 0.0010
Epoch 280, Loss: 0.0010
Epoch 290, Loss: 0.0009
Epoch 0, Loss: 0.4818
Epoch 10, Loss: 0.0214
Epoch 20, Loss: 0.0109
Epoch 30, Loss: 0.0073
Epoch 40, Loss: 0.0055
Epoch 50, Loss: 0.0044
Epoch 60, Loss: 0.0036
Epoch 70, Loss: 0.0031
Epoch 80, Loss: 0.0027
Epoch 90, Loss: 0.0024
Epoch 100, Loss: 0.0022
Epoch 110, Loss: 0.0019
Epoch 120, Loss: 0.0018
Epoch 130, Loss: 0.0016
Epoch 140, Loss: 0.0015
Epoch 150, Loss: 0.0014
Epoch 160, Loss: 0.0013
Epoch 170, Loss: 0.0012
Epoch 180, Loss: 0.0012
Epoch 190, Loss: 0.0011
Epoch 200, Loss: 0.0010
Epoch 210, Loss: 0.0010
Epoch 220, Loss: 0.0009
Epoch 230, Loss: 0.0009
Epoch 240, Loss: 0.0009
Epoch 250, Loss: 0.0008
Epoch 260, Loss: 0.0008
Epoch 270, Loss: 0.0008
Epoch 280, Loss: 0.0007
Epoch 290, Loss: 0.0007
非线性模型测试准确率: 1.00
线性模型测试准确率: 0.99
'''

# 不同数据分布时的效果差异性的总结
'''
1. 线性可分数据：
   - 线性模型表现良好，准确率高达99%。
   - 非线性模型也能很好地拟合数据，但可能会稍微复杂一些。
2. 非线性可分数据：
   - 非线性模型表现优异，准确率接近100%。
   - 线性模型的表现较差，准确率仅为57%。
3. 总结：
   - 线性模型在处理线性可分数据时表现良好，但在非线性可分数据上效果较差。
   - 非线性模型在处理复杂数据时表现更好，能够捕捉到数据的非线性特征。
   - 选择合适的模型对于不同类型的数据至关重要。
'''

# 思考题：不同网络结构（线性网络、非线性网络）在处理不同数据（线性可分、线性不可分）分布时的效果有何差异性？这种差异性由何而来？
'''
1. 线性网络在处理线性可分数据时表现良好，因为它能够找到一条直线将不同类别的数据分开。
   而对于非线性可分数据，线性网络无法找到合适的决策边界，导致分类效果差。
2. 非线性网络在处理线性可分数据和非线性可分数据时表现都很好，相较于线性网络，处理非线性可分数据时的表现更好。
   因为它能够通过激活函数（如ReLU）引入非线性变换，从而捕捉到数据的复杂特征。
   这种网络结构能够通过多层隐藏层和非线性激活函数来学习更复杂的决策边界。
3. 差异性来源于网络的结构和激活函数的选择。
   线性网络只能学习线性关系，而非线性网络能够学习更复杂的非线性关系。
4. 选择合适的模型对于不同类型的数据至关重要。
   线性模型适用于线性可分数据，而非线性模型适用于非线性可分数据。
5. 过拟合和欠拟合：
   - 线性模型在复杂数据上可能会欠拟合，而非线性模型在简单数据上可能会过拟合。
   - 需要根据数据的分布和复杂度来选择合适的模型结构和参数。
'''