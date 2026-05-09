import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from .model import DeepGeoNet

class ModelAnalyzer:
    def __init__(self, model_path, device='cpu'):
        """
        初始化分析器
        :param model_path: .pth 文件路径
        :param device: 运行设备 (cpu 或 cuda)
        """
        self.device = device
        self.model = DeepGeoNet(layers=[3, 50, 50, 50, 3]) # 必须与训练时的结构一致
        self.load_model(model_path)
        print(f"✅ 模型已成功加载: {model_path}")

    def load_model(self, path):
        """
        安全加载模型权重
        """
        try:
            # map_location 确保在 CPU 上也能加载 GPU 训练的模型
            state_dict = torch.load(path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval() # 切换到推理模式
        except Exception as e:
            print(f"❌ 加载失败: {e}")
            raise e

    def predict(self, x, y, t):
        """
        执行预测
        """
        with torch.no_grad():
            inputs = torch.tensor(np.column_stack([x, y, t]), dtype=torch.float32)
            outputs = self.model(inputs)
            return outputs.numpy()

    def plot_velocity_field(self, x_range, y_range, t_val=0.0, resolution=50):
        """
        绘制速度场
        """
        x = np.linspace(x_range[0], x_range[1], resolution)
        y = np.linspace(y_range[0], y_range[1], resolution)
        X, Y = np.meshgrid(x, y)
        T = np.full_like(X, t_val)

        u_pred, v_pred, p_pred = self.predict(X.ravel(), Y.ravel(), T.ravel()).T
        U = u_pred.reshape(X.shape)
        V = v_pred.reshape(Y.shape)

        plt.figure(figsize=(10, 8))
        plt.quiver(X, Y, U, V, scale=50)
        plt.title('Velocity Field Prediction')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.grid(True)
        plt.show()

    def plot_pressure_field(self, x_range, y_range, t_val=0.0, resolution=50):
        """
        绘制压力场
        """
        x = np.linspace(x_range[0], x_range[1], resolution)
        y = np.linspace(y_range[0], y_range[1], resolution)
        X, Y = np.meshgrid(x, y)
        T = np.full_like(X, t_val)

        u_pred, v_pred, p_pred = self.predict(X.ravel(), Y.ravel(), T.ravel()).T
        P = p_pred.reshape(X.shape)

        plt.figure(figsize=(10, 8))
        plt.contourf(X, Y, P, levels=20, cmap='viridis')
        plt.colorbar(label='Pressure')
        plt.title('Pressure Field Prediction')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.show()

    def infer(self, x, y, t):
        """
        执行推理
        :param x, y, t: 坐标张量 [N, 1]
        :return: u, v, p 速度压力场
        """
        with torch.no_grad():
            inputs = torch.cat([x, y, t], dim=1).to(self.device)
            outputs = self.model(inputs)
            return outputs[:, 0], outputs[:, 1], outputs[:, 2]

    def analyze_flow_field(self, resolution=100, save_dir=None):
        """
        生成流场分析图：速度云图 + 深度几何能量分布
        :param resolution: 网格分辨率
        :param save_dir: 保存图片的目录路径，如果为None则只显示不保存
        """
        print("🔬 正在分析流场特征...")
        
        # 1. 生成网格
        x = torch.linspace(-1, 1, resolution).reshape(-1, 1)
        y = torch.linspace(-1, 1, resolution).reshape(-1, 1)
        xx, yy = torch.meshgrid(x.squeeze(), y.squeeze(), indexing='ij')
        
        # 展平用于推理
        x_flat = xx.reshape(-1, 1)
        y_flat = yy.reshape(-1, 1)
        t_flat = torch.zeros_like(x_flat)
        
        # 2. 推理
        u, v, p = self.infer(x_flat, y_flat, t_flat)
        
        # 3. 计算深度几何特征 (模拟 Gamma 变换能量)
        # 这里简单使用 exp(|u|) 模拟深度势垒能量分布
        u_np = u.cpu().numpy()
        v_np = v.cpu().numpy()
        velocity_mag = np.sqrt(u_np**2 + v_np**2)
        
        # 深度能量 Z ~ exp(Velocity)
        depth_energy = np.exp(velocity_mag) 

        # 图1: 速度大小
        plt.figure(figsize=(10, 8))
        plt.tricontourf(x_flat.numpy().squeeze(), y_flat.numpy().squeeze(), velocity_mag, levels=20, cmap='viridis')
        plt.title('Velocity Magnitude (|u|)')
        plt.colorbar()
        plt.xlabel('x')
        plt.ylabel('y')
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            plt.savefig(os.path.join(save_dir, 'velocity_magnitude.png'), dpi=300, bbox_inches='tight')
        plt.show()
        plt.close()
        
        # 图2: 深度能量 (你的理论特色)
        plt.figure(figsize=(10, 8))
        plt.tricontourf(x_flat.numpy().squeeze(), y_flat.numpy().squeeze(), depth_energy, levels=20, cmap='plasma')
        plt.title('Depth Energy Field (exp(|u|))')
        plt.colorbar()
        plt.xlabel('x')
        plt.ylabel('y')
        if save_dir is not None:
            plt.savefig(os.path.join(save_dir, 'depth_energy.png'), dpi=300, bbox_inches='tight')
        plt.show()
        plt.close()

        # 图3: 速度向量图 (Quiver)
        plt.figure(figsize=(10, 8))
        # 降采样显示向量，避免太密
        step = 5
        plt.quiver(x_flat.numpy()[::step].squeeze(), y_flat.numpy()[::step].squeeze(), 
                   u_np[::step].squeeze(), v_np[::step].squeeze(), 
                   color='black', alpha=0.5)
        plt.title('Vector Field')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.grid(True)
        if save_dir is not None:
            plt.savefig(os.path.join(save_dir, 'vector_field.png'), dpi=300, bbox_inches='tight')
        plt.show()
        plt.close()
        
        if save_dir is not None:
            print(f"✅ 三张流场分析图已保存至: {save_dir}/")
        
    def check_gradients(self):
        """
        检查模型的梯度健康度 (防止梯度消失/爆炸)
        """
        print("📊 检查模型梯度...")
        if self.model.training == False:
            print("ℹ️ 当前处于推理模式 (eval)，无梯度信息是正常的。")
            return
            
        grads = []
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                grads.append(param.grad.norm().item())
        
        if not grads:
            print("⚠️ 未检测到梯度，请先进行一次前向/反向传播。")
        else:
            print(f"平均梯度范数: {np.mean(grads):.4e}")
            print(f"最大梯度范数: {np.max(grads):.4e}")
