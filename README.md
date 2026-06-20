#  Cat VS Dog — 基于 PyTorch 的猫狗图像分类

##  项目简介

本项目是一个**猫狗二分类图像识别**的深度学习 Demo，基于 Kaggle 经典竞赛 **"Dogs vs. Cats"** 数据集，使用 **PyTorch** 从零搭建三层卷积神经网络（CNN），实现猫狗图片自动分类。

---

##  项目结构

```
Cat VS Dog/
├── README.md           # 项目说明
├── requirements.txt    # 依赖列表
├── .gitignore          # 忽略数据集、模型权重等
├── paths.py            # 项目路径配置（相对路径）
├── manage_data.py      # 数据集划分（训练/验证/测试）
├── resize.py           # 图片统一缩放至 224×224
├── train_model.py      # 模型训练主程序
└── predict.py          # 验证集准确率评估
```

本地运行还会生成（不上传 GitHub）：

```
├── data/               # 原始与预处理后的图片（需自行准备）
└── model/
    └── model_best.pth  # 训练后保存的最优权重
```

---

##  工作流程

### 第一步：划分数据集（`manage_data.py`）

从 Kaggle 原始数据中，按文件名前缀 `cat` / `dog` 区分，随机打乱后划分：

| 用途   | 猫    | 狗    |
| ------ | ----- | ----- |
| 训练集 | 10000 | 10000 |
| 验证集 | 1250  | 1250  |
| 测试集 | 1250  | 1250  |

### 第二步：统一尺寸（`resize.py`）

将所有图片缩放至 **224×224**，保存到 `data/manage_data/`。

### 第三步：训练模型（`train_model.py`）

```bash
python train_model.py
```

训练时使用随机裁剪、水平翻转、旋转等数据增强；每个 epoch 结束后在测试集上评估，准确率更高时保存为 `model/model_best.pth`。

### 第四步：验证模型（`predict.py`）

```bash
python predict.py
```

在验证集上加载 `model_best.pth` 并输出准确率。

---

##  模型架构

```
输入 (3×224×224)
    ↓
Conv2d(3→16)  → ReLU → MaxPool2d
    ↓
Conv2d(16→64) → ReLU → MaxPool2d
    ↓
Conv2d(64→128) → ReLU → MaxPool2d
    ↓
Flatten → Linear(100352→1) → logits
```

| 组件     | 详情                              |
| -------- | --------------------------------- |
| 损失函数 | BCEWithLogitsLoss                 |
| 优化器   | Adam（lr=9e-6, betas=(0.9, 0.999)）|
| 分类阈值 | Sigmoid 后 > 0.5 为狗，≤ 0.5 为猫 |

**标签**：猫 = 0，狗 = 1

---

##  训练配置

| 参数       | 值                      |
| ---------- | ----------------------- |
| Epochs     | 13                      |
| Batch Size | 32                      |
| 学习率     | 9e-6                    |
| 输入尺寸   | 224 × 224 × 3           |
| 设备       | GPU（若可用）否则 CPU   |
| 模型保存   | `model/model_best.pth`  |

---

##  环境依赖

```bash
pip install -r requirements.txt
```

或手动安装：

```bash
pip install torch torchvision Pillow
```

---

##  注意事项

1. **数据集未包含在仓库中**：需自行下载 Kaggle Dogs vs. Cats 数据，放到 `data/kaggle猫狗大战/kaggle/train/`。
2. **路径**：所有脚本通过 `paths.py` 使用相对路径，clone 后可直接运行（需先准备好数据）。
3. **训练顺序**：先 `manage_data.py` → `resize.py` → `train_model.py` → `predict.py`。

---

##  总结

本项目涵盖猫狗分类的完整流程：

-  数据集划分与整理
-  图像预处理（统一尺寸）
-  自定义 Dataset / DataLoader
-  从零搭建 CNN
-  训练、评估与模型保存
-  GPU / CPU 自适应
