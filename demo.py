import torch
import matplotlib.pyplot as plt
import os
from src.model import DeepGeoNet
from src.train import DeepGeoTrainer
from src.analyzer import ModelAnalyzer # 引入分析器

def main():
    print("🚀 初始化 DeepGeoFlow 求解器...")
    
    # --- 第一阶段：训练 ---
    # 增加网络容量：[3, 100, 100, 100, 100, 3]
    model = DeepGeoNet(layers=[3, 100, 100, 100, 100, 3])
    trainer = DeepGeoTrainer(model, nu=0.01, lr=1e-3)
    
    # 增加训练轮数
    history = trainer.train(num_epochs=4000)
    
    # 创建img文件夹
    os.makedirs('img', exist_ok=True)
    
    # 保存训练损失图
    plt.figure(figsize=(10, 5))
    plt.plot(history)
    plt.title('Training Loss History')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.yscale('log')
    plt.grid(True, which="both", ls="-")
    plt.savefig('img/training_loss.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ 训练损失图已保存至: img/training_loss.png")
    
    # 保存模型
    trainer.save_model('deep_geo_flow.pth')
    
    print("\n" + "="*30)
    print("🔄 演示结束，现在开始演示【读取与分析】")
    print("="*30 + "\n")

    # --- 第二阶段：加载与分析 ---
    # 实例化分析器，读取刚才保存的文件
    analyzer = ModelAnalyzer('deep_geo_flow.pth')
    
    # 计算升力系数和阻力系数
    CL, CD = analyzer.compute_force_coefficients()
    
    # 生成流线图和 Cp 曲线
    analyzer.plot_streamlines_and_cp()
    
    # 生成压力场分布图
    analyzer.plot_pressure_field()

if __name__ == "__main__":
    main()