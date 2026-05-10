import torch
import numpy as np

def is_inside_cylinder(x, y, center_x=0, center_y=0, radius=0.2):
    """
    判断点是否在圆柱内部
    """
    return (x - center_x)**2 + (y - center_y)**2 <= radius**2

def cylinder_boundary_loss(net, batch_size=256):
    """
    计算圆柱表面的边界损失 
    只包含无滑移条件 (u=0, v=0)，压力通过内部物理约束学习
    """
    # 使用极坐标在圆柱表面采样
    theta = torch.rand(batch_size, 1) * 2 * np.pi
    radius = 0.2
    
    x_c = radius * torch.cos(theta)
    y_c = radius * torch.sin(theta)
    t_c = torch.rand(batch_size, 1) * 1.0
    
    inputs = torch.cat([x_c, y_c, t_c], dim=1).to(x_c.device)
    outputs = net(inputs)
    u_pred = outputs[:, 0:1]
    v_pred = outputs[:, 1:2]
    
    # 无滑移边界条件：速度为0
    loss_u = torch.mean(u_pred**2)
    loss_v = torch.mean(v_pred**2)
    
    return loss_u + loss_v

def navier_stokes_residual(net, x, y, t, nu=0.01):
    """
    原有的 NS 方程残差计算
    """
    # ... (保持你原有的代码不变) ...
    # 注意：确保 x, y, t 都有 requires_grad=True
    x.requires_grad = True
    y.requires_grad = True
    t.requires_grad = True
    
    inputs = torch.cat([x, y, t], dim=1)
    outputs = net(inputs)
    u = outputs[:, 0:1]
    v = outputs[:, 1:2]
    p = outputs[:, 2:3]

    # --- 自动微分计算 ---
    # u 对 x, y, t 的导数
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_y = torch.autograd.grad(u, y, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    u_yy = torch.autograd.grad(u_y, y, grad_outputs=torch.ones_like(u_y), create_graph=True)[0]

    # v 对 x, y, t 的导数
    v_x = torch.autograd.grad(v, x, grad_outputs=torch.ones_like(v), create_graph=True)[0]
    v_y = torch.autograd.grad(v, y, grad_outputs=torch.ones_like(v), create_graph=True)[0]
    v_t = torch.autograd.grad(v, t, grad_outputs=torch.ones_like(v), create_graph=True)[0]
    v_xx = torch.autograd.grad(v_x, x, grad_outputs=torch.ones_like(v_x), create_graph=True)[0]
    v_yy = torch.autograd.grad(v_y, y, grad_outputs=torch.ones_like(v_y), create_graph=True)[0]

    # p 对 x, y 的导数
    p_x = torch.autograd.grad(p, x, grad_outputs=torch.ones_like(p), create_graph=True)[0]
    p_y = torch.autograd.grad(p, y, grad_outputs=torch.ones_like(p), create_graph=True)[0]

    # --- NS 方程残差 ---
    # 动量方程 x 分量
    r_u = u_t + u * u_x + v * u_y + p_x - nu * (u_xx + u_yy)
    # 动量方程 y 分量
    r_v = v_t + u * v_x + v * v_y + p_y - nu * (v_xx + v_yy)
    # 连续性方程
    r_c = u_x + v_y

    return r_u, r_v, r_c