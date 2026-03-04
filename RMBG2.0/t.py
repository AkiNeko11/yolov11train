# ==== 新文件：sam2_perfect_dish_split.py ====
from segment_anything_2 import sam2_model, sam2_predictor
import numpy as np
import cv2
from PIL import Image
import torch
from pathlib import Path
import os

# 自动下载最强 checkpoint（~2.5GB，首次运行下载）
predictor = sam2_predictor("sam2.1_hiera_large.pt", device="cuda" if torch.cuda.is_available() else "cpu")

def extract_dishes_with_sam2(image_path, output_dir="extracted_sam2"):
    img = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    predictor.set_image(img)
    
    # 策略：先用 rembg 粗分割得到一个总 mask
    from rembg import remove
    rough = remove(Image.open(image_path))
    rough_mask = np.array(rough)[..., 3] > 50
    
    # 在粗 mask 上均匀撒点作为正提示（超级稳！）
    step = 60  # 点间距，越大越少点（速度快），太小会卡死
    points = []
    for y in range(0, rough_mask.shape[0], step):
        for x in range(0, rough_mask.shape[1], step):
            if rough_mask[y, x]:
                points.append([x, y])
    
    if len(points) == 0:
        print("rembg没扣出东西，跳过")
        return []
    
    input_points = np.array(points)
    input_labels = np.ones(len(points), dtype=int)  # 1=前景
    
    # SAM2 一键自动多物体分割（这行就是神）
    masks, scores, logits = predictor.predict(
        point_coords=input_points,
        point_labels=input_labels,
        multimask_output=True,   # 关键！返回多个候选
    )
    
    # 选质量最好的几个 mask（一般前 3~8 个就是每道菜）
    # 处理 multimask_output=True 的情况：masks 是 (N, H, W) 形状
    if len(masks.shape) == 3:
        sorted_idx = np.argsort(-scores)
        top_masks = masks[sorted_idx][:12]  # 最多取12个
    else:
        top_masks = masks[:12] if len(masks) > 12 else masks
    
    Path(output_dir).mkdir(exist_ok=True)
    saved = []
    valid_masks = []  # 保存有效的 mask 用于预览
    dish_idx = 0
    for i, mask in enumerate(top_masks):
        if mask.sum() < 3000:  # 过滤太小的
            continue
        
        dish_idx += 1
        valid_masks.append(mask)
            
        # 用这个精准 mask 从原图抠出来
        result = img.copy()
        result[~mask] = 0
        result = np.concatenate([result, mask[..., None].astype(np.uint8)*255], axis=2)  # 加alpha
        
        pil = Image.fromarray(result, mode="RGBA")
        out_path = Path(output_dir) / f"dish_{dish_idx:02d}_sam2.png"
        pil.save(out_path)
        saved.append(str(out_path))
        print(f"SAM2 第 {dish_idx} 道菜 → {out_path.name}  像素面积 {mask.sum():,}")
    
    # 自动生成预览
    if saved and valid_masks:
        try:
            import supervision as sv
            annotator = sv.MaskAnnotator(opacity=0.6)
            # 将列表转换为 numpy 数组
            masks_array = np.array(valid_masks) if len(valid_masks) > 0 else np.array([])
            if len(masks_array) > 0:
                annotated = annotator.annotate(img.copy(), masks=masks_array)
                cv2.imwrite(f"{output_dir}/SAM2_PREVIEW.jpg", cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
                print(f"预览图已保存: {output_dir}/SAM2_PREVIEW.jpg")
        except ImportError:
            print("警告: supervision 未安装，跳过预览图生成")
    
    return saved

# 使用（一行调用）


# ==================== 使用示例 ====================
if __name__ == "__main__":
    # 推荐使用更强的模型（首次运行会自动下载 ~300MB）
    os.environ["U2NET_HOME"] = str(Path("models"))  # 可自定义模型缓存路径

    extract_dishes_with_sam2("test.jpg", "perfect_dishes")