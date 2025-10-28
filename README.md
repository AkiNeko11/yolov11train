# YOLOv11 训练模板

一个超简单的 YOLOv11 训练模板，专为 AutoDL 平台设计。

## 📁 项目结构

```
yolov11train/
├── dataset/              # 数据集目录
│   ├── images/          # 图像文件
│   │   ├── train/       # 训练集图像
│   │   ├── val/         # 验证集图像
│   │   └── test/        # 测试集图像
│   └── labels/          # 标注文件（YOLO格式）
│       ├── train/       # 训练集标注
│       └── val/         # 验证集标注
├── runs/                # 训练结果保存目录
├── data.yaml           # 数据集配置文件
├── train.py            # 训练脚本（就这一个！）
├── test_yolo.py        # 预测脚本
├── requirements.txt    # Python依赖
└── yolo11n.pt         # 预训练权重文件
```

##  三步开始训练

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据集

把你的数据集放到 `dataset` 目录，按这个结构：

```
dataset/
├── images/
│   ├── train/    # 训练图片
│   └── val/      # 验证图片
└── labels/
    ├── train/    # 训练标注（txt文件）
    └── val/      # 验证标注（txt文件）
```

**标注格式**（YOLO格式，每行一个目标）：
```
类别id 中心x 中心y 宽度 高度
0 0.5 0.5 0.3 0.4
```

**修改 `data.yaml`**：
```yaml
train: dataset/images/train
val: dataset/images/val
nc: 2                    # 你的类别数
names: ['类别1', '类别2']  # 类别名称
```

### 3. 开始训练

打开 `train.py`，修改几个参数：

```python
EPOCHS = 100     # 训练轮次
BATCH = 16       # 批次大小（显存小就改成8）
DEVICE = 0       # 0=GPU，'cpu'=CPU
```

然后运行：
```bash
python train.py
```

训练完成后，最佳模型在：`runs/detect/train/weights/best.pt`

### 4. 预测（可选）

修改 `test_yolo.py` 的参数，然后：
```bash
python test_yolo.py
```

##  参数调整（都在 train.py 里）

| 参数 | 说明 | 默认值 | 怎么改 |
|------|------|--------|--------|
| `EPOCHS` | 训练轮次 | 100 | 数据多就改大（200+） |
| `BATCH` | 批次大小 | 16 | 显存不够就改小（8） |
| `IMGSZ` | 图像尺寸 | 640 | 目标小就改大（1280） |
| `DEVICE` | 设备 | 0 | GPU用0，CPU用'cpu' |

## 监控训练
```bash
watch -n 1 nvidia-smi  # 实时看GPU占用
```



