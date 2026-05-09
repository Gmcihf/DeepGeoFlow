# 🌊 DeepGeoFlow: 基于深度几何正则化的物理信息神经网络求解器

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Version: mvp

> **NS方程物理信息流体求解器：基于深度几何正则化的 AI for Science 框架**

> **让流体“看见”深度：用 Gamma 几何约束解决 NS 方程奇点问题。**


## 🚀 简介

DeepGeoFlow 是一个基于 PyTorch 的轻量级流体求解器。不同于传统的 PINN，我们引入了 **“阶乘深度几何”** 理论，通过 Gamma 函数变换将流场映射到高维深度空间，从数学结构上抑制梯度爆炸，实现更稳定的湍流预测。

## 💡 核心创新

- **深度几何映射**: 将速度场 $u$ 映射为深度场 $Z$，利用 $\Gamma$ 函数的势垒特性防止非物理奇点。

- **Legendre-KINN**: 结合勒让德多项式基，加速高频流场特征的收敛。
  
- **无网格求解**: 纯数据驱动 + 物理约束，无需生成网格。


## 感谢

Qianwen AI

+ AI推论

+ AI编写代码

# Welcome to DeepGeoFlow!

+ 欢迎参与贡献！
  
+ 欢迎提交 Pull Request

+ 欢迎提出 Issue，分享问题或建议。