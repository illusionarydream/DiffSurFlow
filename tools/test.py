import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


# 定义一个多层感知机（MLP）类，根据 hidden_layer_list 自动确定隐藏层的数量和维度
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_layer_list, output_dim):
        super(MLP, self).__init__()

        layers = []
        in_dim = input_dim

        # 根据 hidden_layer_list 构建隐藏层
        for hidden_dim in hidden_layer_list:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())  # 添加 ReLU 激活函数
            in_dim = hidden_dim

        # 输出层
        layers.append(nn.Linear(in_dim, output_dim))

        # 将所有层放在 nn.Sequential 中，按顺序执行
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def init_xy(x_np, y_np):
    for i in range(x_np.shape[0]):
        for j in range(x_np.shape[1]):
            x_np[i, j, 0] = i / x_np.shape[0]
            x_np[i, j, 1] = j / x_np.shape[1]
    for i in range(y_np.shape[0]):
        for j in range(y_np.shape[1]):
            y_np[i, j, 0] = i % 2 * 100
            y_np[i, j, 1] = 0


def PositionEmbedding(x_np, batch_shape_0, batch_shape_1, input_dim):
    # 生成位置嵌入
    for i in range(batch_shape_0):
        for j in range(batch_shape_1):
            for k in range(input_dim // 4):
                x_np[i, j, 4 * k] = np.sin((i + 0.5) * np.pi * (2**k) / batch_shape_0)
                x_np[i, j, 4 * k + 1] = np.sin((j + 0.5) * np.pi * (2**k) / batch_shape_1)
                x_np[i, j, 4 * k + 2] = np.cos((i + 0.5) * np.pi * (2**k) / batch_shape_0)
                x_np[i, j, 4 * k + 3] = np.cos((j + 0.5) * np.pi * (2**k) / batch_shape_1)
    return x_np


# 测试MLP（拟合位置到速度）
def test_mlp():
    # 设置随机种子以便复现
    torch.manual_seed(0)

    # 定义网络
    input_dim = 16
    hidden_layer_list = [32, 32]  # 隐藏层的维度列表
    output_dim = 2  # 输出维度（速度 vx, vy）
    batch_shape = (8, 8)  # 批次形状（例如，16x16的网格）
    lr = 0.001  # 学习率

    # 创建一个MLP实例
    model = MLP(input_dim, hidden_layer_list, output_dim)

    # 定义损失函数和优化器
    criterion = nn.MSELoss()  # 均方误差损失（用于回归任务）
    optimizer = optim.SGD(model.parameters(), lr=lr)  # 随机梯度下降优化器

    # 创建一些随机数据作为输入（假设10个样本，2个特征）
    x_np_raw = np.zeros((batch_shape[0], batch_shape[1], input_dim))
    x_np = PositionEmbedding(x_np_raw, batch_shape[0], batch_shape[1], input_dim)
    y_np = np.zeros((batch_shape[0], batch_shape[1], output_dim))
    init_xy(x_np, y_np)

    x = torch.tensor(x_np, dtype=torch.float32)  # 输入数据
    y = torch.tensor(y_np, dtype=torch.float32)  # 目标数据

    # 训练模型
    num_epochs = 100
    for epoch in range(num_epochs):
        # 前向传播
        outputs = model(x)
        loss = criterion(outputs, y)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}")

    # 测试模型
    # with torch.no_grad():
    # predictions = model(x)
    # 你可以打印预测值来检查结果
    # print("Predictions (Velocity):", predictions)
    # print("Ground Truth (Velocity):", y)


# 运行测试
test_mlp()
