## 第一步：装依赖
```bash
pip install -r requirements.txt
```

## 第二步：改配置

### 修改 `data.yaml`
```yaml
train: dataset/images/train
val: dataset/images/val
nc: 2                      # 改成你的类别数
names: ['类别1', '类别2']   # 改成你的类别名
```

### 修改 `train.py` 的参数
```python
EPOCHS = 100      # 训练轮次
BATCH = 16        # 显存不够就改 8
DEVICE = 0        # 用GPU
```

## 第三步：开始训练
```bash
python train.py
```

## 训练完成后

**模型位置**: `runs/detect/train/weights/best.pt`

**测试模型**: 修改 `test_yolo.py` 然后运行
```bash
python test_yolo.py
```

---


