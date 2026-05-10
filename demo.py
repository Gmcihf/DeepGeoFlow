import torch
import matplotlib.pyplot as plt
import os
from src.model import DeepGeoNet
from src.train import DeepGeoTrainer
from src.analyzer import ModelAnalyzer # 引入分析器

def main():
    print("🚀 初始化 DeepGeoFlow 求解器...")
    
    # --- 第一阶段：训练 ---
    model = DeepGeoNet(layers=[3, 50, 50, 50, 3])
    trainer = DeepGeoTrainer(model, nu=0.01, lr=1e-3)
    
    # 训练 (演示用，步数较少)
    history = trainer.train(num_epochs=2000)
    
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
    
    # 创建img文件夹
    os.makedirs('img', exist_ok=True)
    
    # 执行流场分析绘图并保存
    analyzer.analyze_flow_field(resolution=80, save_dir='img')
    
    # 注释掉不存在的check_gradients方法调用
    # analyzer.check_gradients()

if __name__ == "__main__":
    main()