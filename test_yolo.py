#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLOv11 简单预测脚本（改进版）
"""

from ultralytics import YOLO

# ============ 预测参数配置 ============
MODEL = "runs/detect/train/weights/best.pt"
SOURCE = "crops_new/test"
CONF = 0.5
# =====================================

if __name__ == '__main__':
    print(f"加载模型: {MODEL}")
    model = YOLO(MODEL)
    
    print(f"预测图片: {SOURCE}")
    results = model.predict(
        source=SOURCE,
        save=True,
        conf=CONF,
        iou=0.45,      # ✅ 降低 NMS 阈值
        imgsz=640,     # ✅ 确保足够分辨率
        max_det=100    # ✅ 保证最多输出足够的框
    )
    
    print("\n" + "=" * 60)
    for result in results:
        print(f"图片: {result.path}")
        print(f"检测数量: {len(result.boxes)}")
        print(f"置信度: {result.boxes.conf.cpu().numpy()}")
        print("-" * 60)
