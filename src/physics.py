import torch

def navier_stokes_residual(net, x, y, t, nu=0.01):
    """
    计算不可压缩 NS 方程的残差
    输入: 坐标 (x, y, t)
    输出: 动量方程残差 (r_u, r_v) 和 连续性方程残差 (r_c)
    """
    x.requires_grad = True
    y.requires_grad = True
    t.requires_grad = True
    
    inputs = torch.cat([x, y, t], dim=1)
    outputs = net(inputs) # 输出 [u, v, p]
    
    u = outputs[:, 0:1]
    v = outputs[:, 1:2]
    p = outputs[:, 2:3]
    
    # 自动微分计算导数
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_y = torch.autograd.grad(u, y, torch.ones_like(u), create_graph=True)[0]
    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
    u_yy = torch.autograd.grad(u_y, y, torch.ones_like(u_y), create_graph=True)[0]
    
    v_x = torch.autograd.grad(v, x, torch.ones_like(v), create_graph=True)[0]
    v_y = torch.autograd.grad(v, y, torch.ones_like(v), create_graph=True)[0]
    v_t = torch.autograd.grad(v, t, torch.ones_like(v), create_graph=True)[0]
    v_xx = torch.autograd.grad(v_x, x, torch.ones_like(v_x), create_graph=True)[0]
    v_yy = torch.autograd.grad(v_y, y, torch.ones_like(v_y), create_graph=True)[0]
    
    p_x = torch.autograd.grad(p, x, torch.ones_like(p), create_graph=True)[0]
    p_y = torch.autograd.grad(p, y, torch.ones_like(p), create_graph=True)[0]
    
    # 动量方程残差
    # u_t + u*u_x + v*u_y = -p_x + nu * (u_xx + u_yy)
    r_u = u_t + u*u_x + v*u_y + p_x - nu * (u_xx + u_yy)
    
    # v_t + u*v_x + v*v_y = -p_y + nu * (v_xx + v_yy)
    r_v = v_t + u*v_x + v*v_y + p_y - nu * (v_xx + v_yy)
    
    # 连续性方程残差 (不可压缩: div(u) = 0)
    r_c = u_x + v_y
    
    return r_u, r_v, r_c