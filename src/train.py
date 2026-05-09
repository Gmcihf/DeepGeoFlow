import torch
import numpy as np
import matplotlib.pyplot as plt
from .model import DeepGeoNet, gamma_transform
from .physics import navier_stokes_residual

class DeepGeoTrainer:
    def __init__(self, model, nu=0.01, lr=1e-3):
        """
        初始化训练器
        :param model: DeepGeoNet 实例
        :param nu: 运动粘度系数
        :param lr: 学习率
        """
        self.model = model
        self.nu = nu
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=2000, gamma=0.5)

    def generate_collocation_points(self, N=5000):
        """
        生成配位点 (用于计算物理残差的采样点)
        这里使用简单的随机采样，实际项目中可使用 Sobol 序列或自适应采样
        """
        # 在 [-1, 1] x [-1, 1] x [0, 1] 空间内采样
        x = torch.rand(N, 1) * 2 - 1
        y = torch.rand(N, 1) * 2 - 1
        t = torch.rand(N, 1) * 1.0
        return x, y, t

    def train(self, num_epochs=5000):
        """
        执行训练循环
        """
        print(f"🔥 开始训练 {num_epochs} 个周期...")
        
        # 记录损失历史
        history = []

        for epoch in range(num_epochs):
            self.optimizer.zero_grad()

            # 1. 采样
            x, y, t = self.generate_collocation_points(N=2000)
            x.requires_grad = True
            y.requires_grad = True
            t.requires_grad = True

            # 2. 前向传播 (预测流场)
            # 输入拼接
            inputs = torch.cat([x, y, t], dim=1)
            outputs = self.model(inputs)
            u, v, p = outputs[:, 0:1], outputs[:, 1:2], outputs[:, 2:3]

            # 3. 计算物理残差 (NS 方程)
            r_u, r_v, r_c = navier_stokes_residual(self.model, x, y, t, self.nu)

            # 4. 计算损失
            # A. 物理损失 (PDE Residuals)
            loss_physics = torch.mean(r_u**2) + torch.mean(r_v**2) + torch.mean(r_c**2)

            # B. 深度几何正则化损失 (核心创新!)
            # 我们惩罚深度场 Z 的剧烈变化，利用 Gamma 变换的平滑性
            # 这里 u, v 视为深度场的某种投影，我们约束其梯度
            u_grad_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
            v_grad_y = torch.autograd.grad(v, y, torch.ones_like(v), create_graph=True)[0]
            
            # 深度势垒项：模拟 Gamma 函数在极值处的行为
            # 当梯度很大时，惩罚急剧增加
            depth_barrier = torch.mean(torch.exp(torch.abs(u_grad_x)) + torch.exp(torch.abs(v_grad_y)))
            
            # 总损失
            # lambda_geo 控制几何正则化的权重
            loss = loss_physics + 0.01 * depth_barrier

            # 5. 反向传播
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

            # 记录
            history.append(loss.item())

            if epoch % 500 == 0:
                print(f"Epoch {epoch}: Loss={loss.item():.2e}, PhyLoss={loss_physics.item():.2e}, GeoLoss={depth_barrier.item():.2e}")

        print("✅ 训练完成！")
        return history

    def plot_loss(self, history):
        plt.figure(figsize=(10, 5))
        plt.plot(history)
        plt.title('Training Loss History')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.yscale('log')
        plt.grid(True, which="both", ls="-")
        plt.show()

    def save_model(self, path='checkpoint.pth'):
        torch.save(self.model.state_dict(), path)
        print(f"💾 模型已保存至 {path}")