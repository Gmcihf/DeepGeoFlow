import torch
import numpy as np
import matplotlib.pyplot as plt
from .model import DeepGeoNet
from .physics import navier_stokes_residual, is_inside_cylinder, cylinder_boundary_loss

class DeepGeoTrainer:
    def __init__(self, model, nu=0.01, lr=1e-3):
        self.model = model
        self.nu = nu
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=2000, gamma=0.5)

    def generate_collocation_points(self, N=5000):
        """
        生成配位点
        """
        x = torch.rand(N, 1) * 2 - 1  # [-1, 1]
        y = torch.rand(N, 1) * 2 - 1  # [-1, 1]
        t = torch.rand(N, 1) * 1.0    # [0, 1]
        return x, y, t

    def train(self, num_epochs=2000):
        print(f"🔥 开始训练 {num_epochs} 个周期...")
        history = []

        for epoch in range(num_epochs):
            self.optimizer.zero_grad()

            # --- 1. 采样流体区域 (避开圆柱内部) ---
            x, y, t = self.generate_collocation_points(N=4000)
            
            # 过滤掉圆柱内部的点
            mask = ~is_inside_cylinder(x, y, radius=0.2)
            x_f = x[mask]
            y_f = y[mask] 
            t_f = t[mask]

            # 安全检查：防止采样为空
            if x_f.size(0) == 0:
                continue
                
            # 确保张量保持二维形状 (N, 1)
            if x_f.dim() == 1:
                x_f = x_f.unsqueeze(1)
                y_f = y_f.unsqueeze(1)
                t_f = t_f.unsqueeze(1)
                
            x_f = x_f.clone().detach().requires_grad_(True)
            y_f = y_f.clone().detach().requires_grad_(True)
            t_f = t_f.clone().detach().requires_grad_(True)

            # --- 2. 前向传播 ---
            inputs = torch.cat([x_f, y_f, t_f], dim=1)
            outputs = self.model(inputs)
            u, v, p = outputs[:, 0:1], outputs[:, 1:2], outputs[:, 2:3]

            # --- 3. 计算物理残差 ---
            r_u, r_v, r_c = navier_stokes_residual(self.model, x_f, y_f, t_f, self.nu)
            loss_physics = torch.mean(r_u**2) + torch.mean(r_v**2) + torch.mean(r_c**2)

            # --- 4. 边界损失 (圆柱表面无滑移) ---
            loss_boundary = cylinder_boundary_loss(self.model)

            # --- 5. 深度几何正则化 ---
            u_x = torch.autograd.grad(u, x_f, grad_outputs=torch.ones_like(u), create_graph=True)[0]
            v_y = torch.autograd.grad(v, y_f, grad_outputs=torch.ones_like(v), create_graph=True)[0]
            depth_barrier = torch.mean(torch.exp(torch.abs(u_x)) + torch.exp(torch.abs(v_y)))

            # --- 6. 总损失 ---
            loss = loss_physics + 1.0 * loss_boundary + 0.01 * depth_barrier

            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

            history.append(loss.item())
            if epoch % 500 == 0:
                print(f"Epoch {epoch}: Loss={loss.item():.2e}, Phy={loss_physics.item():.2e}, Bnd={loss_boundary.item():.2e}")

        print("✅ 训练完成！")
        return history

    def save_model(self, path='checkpoint.pth'):
        torch.save(self.model.state_dict(), path)
        print(f"💾 模型已保存至 {path}")