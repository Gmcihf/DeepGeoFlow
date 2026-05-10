import torch
import numpy as np
import matplotlib.pyplot as plt
from .model import DeepGeoNet
from .physics import navier_stokes_residual, is_inside_cylinder, cylinder_boundary_loss

def far_field_pressure_loss(net, batch_size=128):
    """
    远场压力边界条件：在远离圆柱的区域，压力应该接近0
    """
    # 在边界附近采样远场点
    x_far = torch.cat([
        torch.rand(batch_size//4, 1) * 2 - 1,  # 左右边界
        torch.full((batch_size//2, 1), -1.0),   # 左边界
        torch.full((batch_size//4, 1), 1.0)     # 右边界  
    ], dim=0)
    y_far = torch.cat([
        torch.full((batch_size//4, 1), -1.0),   # 下边界
        torch.rand(batch_size//2, 1) * 2 - 1,   # 上下边界
        torch.full((batch_size//4, 1), 1.0)     # 上边界
    ], dim=0)
    t_far = torch.rand(x_far.size(0), 1) * 1.0
    
    inputs = torch.cat([x_far, y_far, t_far], dim=1).to(x_far.device)
    p_pred = net(inputs)[:, 2:3]  # 压力输出
    
    # 远场压力应该为0
    loss_p_far = torch.mean(p_pred**2)
    return loss_p_far

def inlet_velocity_loss(net, batch_size=128):
    """
    入口速度边界条件：在左侧边界 (x=-1)，u=1, v=0
    """
    x_inlet = torch.full((batch_size, 1), -1.0)
    y_inlet = torch.rand(batch_size, 1) * 2 - 1  # [-1, 1]
    t_inlet = torch.rand(batch_size, 1) * 1.0
    
    inputs = torch.cat([x_inlet, y_inlet, t_inlet], dim=1).to(x_inlet.device)
    u_pred = net(inputs)[:, 0:1]
    v_pred = net(inputs)[:, 1:2]
    
    # 入口速度条件：u=1, v=0
    loss_u_inlet = torch.mean((u_pred - 1.0)**2)
    loss_v_inlet = torch.mean(v_pred**2)
    
    return loss_u_inlet + loss_v_inlet

class DeepGeoTrainer:
    def __init__(self, model, nu=0.01, lr=1e-3):
        self.model = model
        self.nu = nu
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=2000, gamma=0.5)

    def generate_collocation_points(self, N=5000):
        """
        生成配位点，增加近壁区域的采样密度
        """
        # 主要区域采样
        x_main = torch.rand(N//2, 1) * 2 - 1  # [-1, 1]
        y_main = torch.rand(N//2, 1) * 2 - 1  # [-1, 1]
        
        # 近壁区域采样（在圆柱周围r∈[0.2, 0.4]的环形区域）
        theta_near = torch.rand(N//2, 1) * 2 * np.pi
        r_near = 0.2 + torch.rand(N//2, 1) * 0.2  # [0.2, 0.4]
        x_near = r_near * torch.cos(theta_near)
        y_near = r_near * torch.sin(theta_near)
        
        # 合并采样点
        x = torch.cat([x_main, x_near], dim=0)
        y = torch.cat([y_main, y_near], dim=0)
        t = torch.rand(x.size(0), 1) * 1.0    # [0, 1]
        return x, y, t

    def train(self, num_epochs=4000):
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
            # 强化粘性项的影响 - 使用更大的权重
            loss_physics = torch.mean(r_u**2) + torch.mean(r_v**2) + torch.mean(r_c**2)

            # --- 4. 边界损失 (圆柱表面无滑移) ---
            loss_boundary = cylinder_boundary_loss(self.model)
            
            # --- 5. 远场压力损失 ---
            loss_far_field = far_field_pressure_loss(self.model)
            
            # --- 6. 入口速度损失 ---
            loss_inlet = inlet_velocity_loss(self.model)

            # --- 7. 深度几何正则化 ---
            u_x = torch.autograd.grad(u, x_f, grad_outputs=torch.ones_like(u), create_graph=True)[0]
            v_y = torch.autograd.grad(v, y_f, grad_outputs=torch.ones_like(v), create_graph=True)[0]
            depth_barrier = torch.mean(torch.exp(torch.abs(u_x)) + torch.exp(torch.abs(v_y)))

            # --- 8. 总损失 ---
            # 调整权重：强化物理约束和入口条件，弱化远场压力约束
            loss = loss_physics + 0.5 * loss_boundary + 0.1 * loss_far_field + 1.0 * loss_inlet + 0.01 * depth_barrier

            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

            history.append(loss.item())
            if epoch % 500 == 0:
                print(f"Epoch {epoch}: Loss={loss.item():.2e}, Phy={loss_physics.item():.2e}, Bnd={loss_boundary.item():.2e}, Far={loss_far_field.item():.2e}, Inlet={loss_inlet.item():.2e}")

        print("✅ 训练完成！")
        return history

    def save_model(self, path='checkpoint.pth'):
        torch.save(self.model.state_dict(), path)
        print(f"💾 模型已保存至 {path}")