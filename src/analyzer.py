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

    def plot_streamlines_and_cp(self, save_path="img/analysis_result.png"):
        """
        绘制流线图 (Streamlines) 和 压力系数曲线 (Cp)
        使用直接的压力场计算 Cp，而不是速度场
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
        
        # 4. 计算压力系数 Cp = (p - p_ref) / (0.5 * rho * U_inf^2)
        # 假设 rho = 1, U_inf = 1, 所以分母 = 0.5
        # 参考压力 p_ref 使用远场平均压力
        far_field_mask = (np.abs(X) > 0.8) | (np.abs(Y) > 0.8)
        p_ref = np.mean(p_pred[far_field_mask]) if np.any(far_field_mask) else 0.0
        
        Cp_direct = (p_pred - p_ref) / 0.5  # 因为 0.5 * 1 * 1^2 = 0.5
        
        # 5. 提取圆柱表面的 Cp (半径 r=0.2)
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