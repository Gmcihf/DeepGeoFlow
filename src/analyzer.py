import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.patches import Circle
from .model import DeepGeoNet

class ModelAnalyzer:
    def __init__(self, model_path, device='cpu'):
        self.device = device
        self.model = DeepGeoNet(layers=[3, 50, 50, 50, 3])
        self.load_model(model_path)
        print(f"✅ 模型已成功加载: {model_path}")

    def load_model(self, path):
        state_dict = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    def infer(self, x, y, t):
        with torch.no_grad():
            inputs = torch.cat([x, y, t], dim=1).to(self.device)
            outputs = self.model(inputs)
            return outputs[:, 0], outputs[:, 1], outputs[:, 2]

    def analyze_flow_field(self, resolution=100, save_dir='img'):
        print("🔬 正在分析流场特征...")
        os.makedirs(save_dir, exist_ok=True)

        # 生成网格
        x = torch.linspace(-1, 1, resolution).reshape(-1, 1)
        y = torch.linspace(-1, 1, resolution).reshape(-1, 1)
        # 修复维度警告
        xx, yy = torch.meshgrid(x.squeeze(), y.squeeze(), indexing='ij') 
        
        x_flat = xx.reshape(-1, 1)
        y_flat = yy.reshape(-1, 1)
        t_flat = torch.zeros_like(x_flat)

        u, v, p = self.infer(x_flat, y_flat, t_flat)
        
        # 计算速度幅值
        u_np = u.cpu().numpy().reshape(resolution, resolution)
        v_np = v.cpu().numpy().reshape(resolution, resolution)
        velocity_mag = np.sqrt(u_np**2 + v_np**2)
        
        # 深度能量
        depth_energy = np.exp(velocity_mag)

        # --- 可视化 ---
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # 共享的坐标轴范围
        coords_x = x_flat.cpu().numpy().reshape(resolution, resolution)
        coords_y = y_flat.cpu().numpy().reshape(resolution, resolution)

        # 1. 速度云图
        im1 = axes[0].contourf(coords_x, coords_y, velocity_mag, levels=20, cmap='viridis')
        axes[0].set_title('Velocity Magnitude')
        plt.colorbar(im1, ax=axes[0])
        
        # 2. 深度能量
        im2 = axes[1].contourf(coords_x, coords_y, depth_energy, levels=20, cmap='plasma')
        axes[1].set_title('Depth Energy Field')
        plt.colorbar(im2, ax=axes[1])

        # 3. 流线图
        # 降采样
        step = 5
        axes[2].quiver(coords_x[::step, ::step], coords_y[::step, ::step], 
                      u_np[::step, ::step], v_np[::step, ::step], 
                      color='white', scale=50)
        axes[2].set_title('Velocity Vectors')
        
        # --- 关键修改：画出圆柱 ---
        for ax in axes:
            cylinder = Circle((0, 0), 0.2, color='red', alpha=0.3, label='Cylinder')
            ax.add_patch(cylinder)
            ax.set_xlim(-1, 1)
            ax.set_ylim(-1, 1)
            ax.set_aspect('equal')

        plt.suptitle('DeepGeoFlow Analysis: Flow Around a Cylinder')
        plt.tight_layout()
        plt.savefig(f'{save_dir}/flow_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()