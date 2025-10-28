#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLOv11 简单预测脚本
"""

from ultralytics import YOLO

# ============ 预测参数配置 ============
MODEL = "runs/detect/train/weights/best.pt"  # 训练好的模型
SOURCE = "dataset/images/test"               # 预测图片文件夹
CONF = 0.5                                   # 置信度阈值
# =====================================

if __name__ == '__main__':
    # 加载模型
    print(f"加载模型: {MODEL}")
    model = YOLO(MODEL)
    
    # 预测
    print(f"预测图片: {SOURCE}")
    results = model.predict(
        source=SOURCE,
        save=True,
        conf=CONF
    )
    
    # 打印结果
    print("\n" + "=" * 60)
    for result in results:
        print(f"图片: {result.path}")
        print(f"检测数量: {len(result.boxes)}")
        print("-" * 60)
