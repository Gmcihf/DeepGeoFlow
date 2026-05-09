import torch
import torch.nn as nn
import numpy as np

class DeepGeoNet(nn.Module):
    def __init__(self, layers=[3, 50, 50, 50, 3]):
        super(DeepGeoNet, self).__init__()
        self.activation = nn.Tanh()
        self.layers = nn.ModuleList()
        
        # 构建全连接层
        for i in range(len(layers) - 1):
            self.layers.append(nn.Linear(layers[i], layers[i+1]))
        
        # 初始化权重 (Xavier)
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        # x: [batch, 3] (x, y, t)
        h = x
        for layer in self.layers[:-1]:
            h = layer(h)
            h = self.activation(h)
        
        # 输出层：预测速度场 (u, v) 和压力场 (p)
        outputs = self.layers[-1](h) 
        return outputs

def gamma_transform(v):
    """
    模拟深度几何变换: Z = Gamma(v + 1)
    这里使用 torch.lgamma 的逆运算近似，或者简单的指数变换来模拟势垒
    为了数值稳定性，MVP 版本使用 softplus 模拟 Gamma 的增长趋势
    """
    # 这是一个简化的“势垒”函数，模拟 Gamma 函数在 x->-1 时的发散
    # 实际论文中应使用 torch.special.gamma
    return torch.exp(v) + 1e-6

def depth_regularization(v):
    """
    深度正则化项：防止速度场进入“深渊”
    """
    # 惩罚过大的速度梯度，模拟深度曲面的平滑性
    return torch.mean(torch.abs(v))