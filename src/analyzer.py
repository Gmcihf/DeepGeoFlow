import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from .model import DeepGeoNet # 确保路径正确

class ModelAnalyzer:
    def __init__(self, model_path, device='cpu'):
        self.device = device
        # 使用与训练时相同的网络结构: [3, 100, 100, 100, 100, 3]
        # 输入: (x, y, t), 输出: (u, v, p)
        self.model = DeepGeoNet(layers=[3, 100, 100, 100, 100, 3]) 
        self.load_model(model_path)
        print(f"✅ 模型已成功加载: {model_path}")

    def load_model(self, path):
        state_dict = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval() # 设置为评估模式

    def compute_force_coefficients(self, num_points=1000):
        """
        计算升力系数 CL 和阻力系数 CD
        通过对圆柱表面的压力和剪切应力进行积分
        """
        print("📊 正在计算升力系数 CL 和阻力系数 CD...")
        
        # 圆柱参数
        radius = 0.2
        diameter = 2 * radius
        
        # 在圆柱表面均匀采样点
        theta = torch.linspace(0, 2*np.pi, num_points, dtype=torch.float32).unsqueeze(1).to(self.device)
        x_surf = radius * torch.cos(theta)
        y_surf = radius * torch.sin(theta)
        t_surf = torch.zeros_like(x_surf)
        
        # 设置requires_grad以便计算导数
        x_surf.requires_grad_(True)
        y_surf.requires_grad_(True)
        t_surf.requires_grad_(True)
        
        # 模型推理
        inputs = torch.cat([x_surf, y_surf, t_surf], dim=1)
        outputs = self.model(inputs)
        u = outputs[:, 0:1]
        v = outputs[:, 1:2]
        p = outputs[:, 2:3]
        
        # 计算速度梯度（用于剪切应力）
        u_x = torch.autograd.grad(u, x_surf, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        u_y = torch.autograd.grad(u, y_surf, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        v_x = torch.autograd.grad(v, x_surf, grad_outputs=torch.ones_like(v), create_graph=True)[0]
        v_y = torch.autograd.grad(v, y_surf, grad_outputs=torch.ones_like(v), create_graph=True)[0]
        
        # 动力粘度（与训练时一致）
        nu = 0.01
        rho = 1.0  # 密度
        
        # 计算法向和切向单位向量
        # 法向向量指向外部: n = (cosθ, sinθ)
        n_x = torch.cos(theta)
        n_y = torch.sin(theta)
        
        # 切向向量: t = (-sinθ, cosθ)  
        t_x = -torch.sin(theta)
        t_y = torch.cos(theta)
        
        # 计算剪切应力张量的法向分量
        # τ_xx = 2*mu*u_x, τ_xy = mu*(u_y + v_x), τ_yy = 2*mu*v_y
        mu = nu * rho  # 动力粘度
        
        # 剪切应力在法向方向的分量
        tau_nx = 2*mu*u_x*n_x + mu*(u_y + v_x)*n_y
        tau_ny = mu*(u_y + v_x)*n_x + 2*mu*v_y*n_y
        
        # 总应力（压力 + 剪切应力）
        stress_x = -p * n_x + tau_nx
        stress_y = -p * n_y + tau_ny
        
        # 积分计算合力
        # ds = radius * dθ
        dtheta = 2*np.pi / (num_points - 1)
        ds = radius * dtheta
        
        Fx = torch.sum(stress_x * ds)
        Fy = torch.sum(stress_y * ds)
        
        # 无量纲化系数
        # CD = Fx / (0.5 * rho * U_inf^2 * diameter)
        # CL = Fy / (0.5 * rho * U_inf^2 * diameter)
        U_inf = 1.0  # 入口速度设为1.0
        denominator = 0.5 * rho * U_inf**2 * diameter
        
        CD = Fx.item() / denominator
        CL = Fy.item() / denominator
        
        print(f"📈 阻力系数 CD = {CD:.6f}")
        print(f"📈 升力系数 CL = {CL:.6f}")
        print(f"   (理论期望: CL ≈ 0, CD > 0)")
        
        return CL, CD

    def plot_streamlines_and_cp(self, save_path="img/analysis_result.png"):
        """
        绘制流线图 (Streamlines) 和 压力系数曲线 (Cp)
        使用直接的压力场计算 Cp，并进行量级检查
        """
        print("🎨 正在生成流线图和压力系数曲线...")
        
        # 确保img目录存在
        os.makedirs('img', exist_ok=True)
        
        # 1. 生成网格数据
        x = np.linspace(-1.0, 1.0, 200)
        y = np.linspace(-1.0, 1.0, 200)
        X, Y = np.meshgrid(x, y)  # 移除 indexing='ij' 参数
        
        # 展平并转为 Tensor
        x_flat = torch.tensor(X.flatten(), dtype=torch.float32).unsqueeze(1).to(self.device)
        y_flat = torch.tensor(Y.flatten(), dtype=torch.float32).unsqueeze(1).to(self.device)
        # 对于稳态分析，设置时间t=0
        t_flat = torch.zeros_like(x_flat).to(self.device)
        
        # 2. 模型推理
        with torch.no_grad():
            inputs = torch.cat([x_flat, y_flat, t_flat], dim=1)  # 现在是3维输入
            outputs = self.model(inputs)
            u_pred = outputs[:, 0].cpu().numpy().reshape(X.shape)
            v_pred = outputs[:, 1].cpu().numpy().reshape(Y.shape)
            p_pred = outputs[:, 2].cpu().numpy().reshape(X.shape)  # 压力场
            
        # 3. 计算速度幅值 (用于流线颜色)
        Velocity = np.sqrt(u_pred**2 + v_pred**2)
        
        # 4. 量级检查和调试信息
        U_inf_actual = np.mean(Velocity[np.abs(X + 1.0) < 0.1])  # 左侧边界平均速度
        p_max = np.max(p_pred)
        p_min = np.min(p_pred)
        p_range = p_max - p_min
        
        print(f"🔍 量级检查:")
        print(f"   入口速度 U_inf ≈ {U_inf_actual:.6f}")
        print(f"   压力范围: [{p_min:.6f}, {p_max:.6f}]")
        print(f"   压力差: {p_range:.6f}")
        
        # 5. 计算压力系数 Cp = (p - p_ref) / (0.5 * rho * U_inf^2)
        # 使用实际的入口速度进行归一化
        U_inf = max(U_inf_actual, 1e-6)  # 避免除零
        rho = 1.0
        
        # 参考压力 p_ref 使用远场平均压力（右侧边界）
        far_field_mask = (X > 0.8)  # 右侧远场
        if np.any(far_field_mask):
            p_ref = np.mean(p_pred[far_field_mask])
        else:
            p_ref = 0.0
        
        dynamic_pressure = 0.5 * rho * U_inf**2
        Cp_direct = (p_pred - p_ref) / dynamic_pressure
        
        print(f"   动压 = {dynamic_pressure:.6e}")
        print(f"   Cp 范围: [{np.min(Cp_direct):.6f}, {np.max(Cp_direct):.6f}]")
        
        # 6. 提取圆柱表面的 Cp (半径 r=0.2)
        theta = np.linspace(0, 2 * np.pi, 100)
        r = 0.2
        x_cyl = r * np.cos(theta)
        y_cyl = r * np.sin(theta)
        
        # 插值获取圆柱表面的 Cp
        from scipy.interpolate import griddata
        points = np.hstack((X.reshape(-1, 1), Y.reshape(-1, 1)))
        values = Cp_direct.reshape(-1)
        Cp_cyl = griddata(points, values, np.hstack((x_cyl.reshape(-1, 1), y_cyl.reshape(-1, 1))), method='cubic')

        # ==========================================
        # 绘图设置
        # ==========================================
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

        # --- 左图：流线图 (Streamlines) ---
        # 关键点：使用 vmin/vmax 强制固定颜色条范围
        strm = ax1.streamplot(X, Y, u_pred, v_pred, color=Velocity, density=2, 
                              cmap='viridis', linewidth=1, 
                              arrowsize=1.5, minlength=0.1)
        
        # 绘制圆柱障碍物
        circle = plt.Circle((0, 0), 0.2, color='red', alpha=0.5, zorder=10)
        ax1.add_artist(circle)
        
        ax1.set_title(f'Streamlines (Color: Velocity Magnitude)', fontsize=14)
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_aspect('equal')
        ax1.set_xlim([-1, 1])
        ax1.set_ylim([-1, 1])
        
        # 添加颜色条
        cbar1 = fig.colorbar(strm.lines, ax=ax1)
        cbar1.set_label('Velocity ||u||')

        # --- 右图：圆柱表面压力系数 (Cp) ---
        ax2.plot(theta, Cp_cyl, color='blue', linewidth=2, label=r'$C_p$ Distribution')
        ax2.set_title(f'Pressure Coefficient ($C_p$) on Cylinder Surface', fontsize=14)
        ax2.set_xlabel(r'Angle $\theta$ (radians)')
        ax2.set_ylabel(r'$C_p = (p - p_{\infty}) / (0.5 \rho U_{\infty}^2)$')
        ax2.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi])
        ax2.set_xticklabels(['0', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$'])
        ax2.grid(True, linestyle='--', alpha=0.6)
        ax2.axhline(0, color='black', linewidth=0.8)
        ax2.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"✅ 图表已保存至: {save_path}")
        plt.show()

    def plot_pressure_field(self, save_path="img/pressure_field.png"):
        """
        绘制压力场分布图
        """
        print("🎨 正在生成压力场分布图...")
        
        # 确保img目录存在
        os.makedirs('img', exist_ok=True)
        
        # 1. 生成网格数据
        x = np.linspace(-1.0, 1.0, 200)
        y = np.linspace(-1.0, 1.0, 200)
        X, Y = np.meshgrid(x, y)
        
        # 展平并转为 Tensor
        x_flat = torch.tensor(X.flatten(), dtype=torch.float32).unsqueeze(1).to(self.device)
        y_flat = torch.tensor(Y.flatten(), dtype=torch.float32).unsqueeze(1).to(self.device)
        t_flat = torch.zeros_like(x_flat).to(self.device)
        
        # 2. 模型推理
        with torch.no_grad():
            inputs = torch.cat([x_flat, y_flat, t_flat], dim=1)
            outputs = self.model(inputs)
            p_pred = outputs[:, 2].cpu().numpy().reshape(X.shape)  # 压力场
            
        # 3. 绘制压力场
        plt.figure(figsize=(10, 8))
        contour = plt.contourf(X, Y, p_pred, levels=50, cmap='coolwarm')
        plt.colorbar(contour, label='Pressure')
        
        # 绘制圆柱障碍物
        circle = plt.Circle((0, 0), 0.2, color='black', alpha=0.8, zorder=10)
        plt.gca().add_artist(circle)
        
        plt.title('Pressure Field Distribution', fontsize=16)
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.axis('equal')
        plt.xlim([-1, 1])
        plt.ylim([-1, 1])
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ 压力场图已保存至: {save_path}")
        plt.show()