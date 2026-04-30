#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLOv11 微调脚本（基于已有 last.pt 在新数据集上继续训练）

适用场景：
- 你已经训练过一轮，得到了 last.pt（或 best.pt）
- 现在数据集发生了变化（比如新加了 demo1.jpg / demo2.jpg）
- 想以 last.pt 为起点，在新数据集上再训练

注意：这不是 resume=True（断点续训）。
resume=True 要求数据集完全不变，只续上没跑完的 epoch；
加了新数据必须用本脚本这种"加载权重 + 全新训练"的微调方式。
"""

from ultralytics import YOLO
import torch
from pathlib import Path

# ============ 训练参数配置 ============
# 上一轮训练得到的权重路径
# 微调加新数据 → 推荐用 best.pt（泛化更稳，不易过拟合）
# 断点续训（数据没变、上次训练崩了）→ 才用 last.pt
MODEL = "runs/detect/train/weights/best.pt"

DATA = "data.yaml"            # 数据集配置文件（已包含 demo1/demo2）
EPOCHS = 60                   # CPU 跑，少一点；2 张图 60 轮足够把它背下来
BATCH = 2                     # 只有 2 张图，BATCH 不用大
IMGSZ = 640
DEVICE = "cpu"                # 当前环境装的是 CPU 版 torch，只能用 cpu

# ============ 微调相关参数 ============
LR0 = 0.001                   # 微调建议小学习率，避免把原模型带偏
LRF = 0.01
FREEZE = 10                   # 冻结主干前 10 层，只让检测头适应新图，不破坏原能力

# ============ 其他参数 ============
WORKERS = 0                   # CPU 训练时 workers=0 最稳，避免 Windows 多进程坑
PATIENCE = 0                  # 关掉早停，把 EPOCHS 跑满
PROJECT = "runs/detect"
NAME = "train_finetune"       # 用新名字，避免覆盖旧的 train 目录
# =====================================


def check_gpu():
    if torch.cuda.is_available():
        print("=" * 60)
        print("✓ GPU 可用")
        print(f"  - GPU: {torch.cuda.get_device_name(0)}")
        print(f"  - 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print("=" * 60)
    else:
        print("\n⚠ GPU 不可用，将使用 CPU（速度很慢）\n")


def check_model_exists():
    if not Path(MODEL).is_file():
        print("=" * 60)
        print(f"✗ 找不到权重文件: {MODEL}")
        print("  请把 MODEL 变量改成你 last.pt 的实际路径，例如：")
        print("    runs/detect/train/weights/last.pt")
        print("    runs/detect/train2/weights/best.pt")
        print("=" * 60)
        raise FileNotFoundError(MODEL)


if __name__ == '__main__':
    check_gpu()
    check_model_exists()

    print(f"\n加载已有权重: {MODEL}")
    model = YOLO(MODEL)

    print(f"\n开始微调...")
    print(f"训练轮次: {EPOCHS} | 批次大小: {BATCH} | 图像尺寸: {IMGSZ} | 学习率: {LR0}")
    print("=" * 60 + "\n")

    results = model.train(
        data=DATA,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        patience=PATIENCE,
        project=PROJECT,
        name=NAME,
        lr0=LR0,
        lrf=LRF,
        freeze=FREEZE,
        # 注意：这里没有 resume=True，是有意为之
        # 加了新数据必须重新开始训练，只是把权重起点换成 last.pt
    )

    print("\n" + "=" * 60)
    print("✓ 微调完成！")
    print(f"最佳模型: {PROJECT}/{NAME}/weights/best.pt")
    print(f"最新模型: {PROJECT}/{NAME}/weights/last.pt")
    print("=" * 60)
