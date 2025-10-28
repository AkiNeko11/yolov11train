#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLOv11 简单训练脚本
直接修改下面的参数即可
"""

from ultralytics import YOLO
import torch

# ============ 训练参数配置 ============
MODEL = "yolo11n.pt"          # 预训练模型
DATA = "data.yaml"            # 数据集配置文件
EPOCHS = 100                  # 训练轮次
BATCH = 16                    # 批次大小（根据显存调整：6GB用8，12GB用16，24GB用32）
IMGSZ = 640                   # 图像尺寸
DEVICE = 0                    # 0=GPU, 'cpu'=CPU, '0,1'=多GPU

# ============ 其他参数 ============
WORKERS = 8                   # 数据加载线程数（AutoDL建议4-8）
PATIENCE = 50                 # 早停轮次，50轮不提升则停止
PROJECT = "runs/detect"       # 结果保存路径
NAME = "train"               # 实验名称
# =====================================


def check_gpu():
    """检查GPU"""
    if torch.cuda.is_available():
        print("=" * 60)
        print("✓ GPU 可用")
        print(f"  - GPU: {torch.cuda.get_device_name(0)}")
        print(f"  - 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print("=" * 60)
    else:
        print("\n⚠ GPU 不可用，将使用 CPU（速度很慢）\n")


if __name__ == '__main__':
    # 检查GPU
    check_gpu()
    
    # 加载模型
    print(f"\n加载模型: {MODEL}")
    model = YOLO(MODEL)
    
    # 开始训练
    print(f"\n开始训练...")
    print(f"训练轮次: {EPOCHS} | 批次大小: {BATCH} | 图像尺寸: {IMGSZ}")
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
    )
    
    print("\n" + "=" * 60)
    print("✓ 训练完成！")
    print(f"最佳模型: {PROJECT}/{NAME}/weights/best.pt")
    print("=" * 60)

