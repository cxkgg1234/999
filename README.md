# 🌸 花朵分类识别系统（PyTorch）

## 项目介绍
本项目基于PyTorch实现5类花朵图像分类，采用迁移学习方法，利用预训练模型进行微调。

### 分类类别
- 🌼 **雏菊** (daisy)
- 🌻 **向日葵** (sunflower)
- 🌹 **玫瑰** (rose)
- 🌷 **郁金香** (tulip)
- 🌻 **蒲公英** (dandelion)

---

## 📚 预训练模型出处

### ResNet34 预训练权重
- **来源**: [PyTorch Hub - TorchVision Models](https://pytorch.org/vision/stable/models.html)
- **权重文件**: `ResNet34_Weights.DEFAULT`
- **下载链接**: https://download.pytorch.org/models/resnet34-b627a593.pth
- **原始论文**: [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- **训练数据集**: ImageNet (1.2M 训练图像, 1000 类别)
- **许可证**: [BSD-3-Clause](https://github.com/pytorch/pytorch/blob/main/LICENSE)

### 模型架构
```python
from torchvision import models
model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
```

---

## 📊 数据集说明

### 训练数据
- **来源**: 本地数据集 `./data/train` 和 `./data/val`
- **数据划分**:
  - 训练集: 50张图像
  - 验证集: 50张图像
- **数据增强**:
  - 随机裁剪 (224x224)
  - 随机水平/垂直翻转
  - 随机旋转 (±45°)
  - 颜色抖动 (亮度、对比度、饱和度、色调)
  - 随机仿射变换

### 类别分布
| 类别 | 英文名 | 训练样本 | 验证样本 |
|------|--------|---------|---------|
| 雏菊 | daisy | 5 | 5 |
| 蒲公英 | dandelion | 5 | 5 |
| 玫瑰 | rose | 5 | 5 |
| 向日葵 | sunflower | 5 | 5 |
| 郁金香 | tulip | 5 | 5 |

---

## 🚀 快速开始

### 安装依赖
```bash
pip install torch torchvision flask pillow matplotlib onnx onnxruntime
```

### 训练模型
```bash
python train.py
```

### 启动Web服务
```bash
python app.py
```
访问 http://127.0.0.1:5000

### 导出ONNX模型
```bash
python export_onnx.py
```

### 单张图片预测
```bash
python predict.py
```

---

## 📁 项目结构

```
flower-classification/
├── README.md              # 项目说明文档
├── GITHUB_GUIDE.md        # GitHub连接指南
├── requirements.txt        # Python依赖
├── app.py                 # Flask Web应用
├── train.py               # 模型训练脚本
├── predict.py             # 单张图片预测脚本
├── export_onnx.py         # ONNX模型导出脚本
├── data/                  # 数据集
│   ├── train/            # 训练数据
│   └── val/              # 验证数据
├── models/               # 模型文件
│   ├── best_model.pth    # PyTorch模型权重
│   └── flower_model.onnx # ONNX模型
├── templates/            # Flask HTML模板
│   └── index.html
└── static/               # 静态文件
    └── style.css
```

---

## ⚙️ 训练配置

| 参数 | 值 |
|------|-----|
| 基础模型 | ResNet34 |
| 预训练权重 | ImageNet |
| 优化器 | AdamW |
| 初始学习率 | 0.0005 |
| 权重衰减 | 0.01 |
| 批次大小 | 4 |
| 训练轮数 | 80 (早停) |
| 标签平滑 | 0.1 |
| 学习率调度 | CosineAnnealingWarmRestarts |

### 微调策略
- 冻结层: layer1, layer2 (及其之前所有层)
- 微调层: layer3, layer4
- 全连接层: 全部解冻

### 全连接层结构
```
Linear(512) → BatchNorm → ReLU → Dropout(0.5)
    ↓
Linear(512→256) → BatchNorm → ReLU → Dropout(0.4)
    ↓
Linear(256→128) → BatchNorm → ReLU → Dropout(0.3)
    ↓
Linear(128→5)
```

---

## 📈 模型性能

| 指标 | 数值 |
|------|------|
| 验证准确率 | 90% |
| 最佳验证损失 | ~0.75 |
# 999
