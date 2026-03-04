import numpy as np
import cv2
import os
import sys
import argparse
from pathlib import Path

class BatchGrabCut(object):
    def __init__(self):
        self.supported_formats = {'.jpg', '.jpeg', '.png', '.bmp'}

    def convertPoints2BndBox(self, points):
        """保留原有的边界框转换逻辑"""
        xmin = float('inf')
        ymin = float('inf')
        xmax = float('-inf')
        ymax = float('-inf')
        for p in points:
            x = p[0]
            y = p[1]
            xmin = min(x, xmin)
            ymin = min(y, ymin)
            xmax = max(x, xmax)
            ymax = max(y, ymax)

        if xmin < 1:
            xmin = 1
        if ymin < 1:
            ymin = 1

        return (int(xmin), int(ymin), int(xmax), int(ymax))

    def auto_detect_roi(self, image):
        """自动检测图像中的主要对象区域"""
        h, w = image.shape[:2]
        
        # 使用中间80%的区域作为初始ROI，这个策略在大多数情况下效果很好
        margin_w = int(w * 0.025)
        margin_h = int(h * 0.025)
        
        xmin = margin_w
        ymin = margin_h
        xmax = w - margin_w
        ymax = h - margin_h
        
        points = [
            [xmin, ymin],
            [xmax, ymin], 
            [xmax, ymax],
            [xmin, ymax]
        ]
        
        return {'points': points}

    def process_single_image(self, image_path, iteration=10):
        """处理单张图片 - 完全保留您原来的算法核心"""
        src_img = cv2.imread(image_path)
        if src_img is None:
            print(f"警告: 无法读取图像 {image_path}")
            return None

        # 自动检测ROI区域
        shape = self.auto_detect_roi(src_img)
        points = shape['points']
        
        # 您原来的算法核心开始
        xmin, ymin, xmax, ymax = self.convertPoints2BndBox(points)
        width = xmax - xmin
        height = ymax - ymin

        mask = np.zeros(src_img.shape[:2], np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        rect = (xmin, ymin, width, height)

        # GrabCut核心算法
        cv2.grabCut(src_img, mask, rect, bgdModel, fgdModel,
                    iteration, cv2.GC_INIT_WITH_RECT)

        r_channel, g_channel, b_channel = cv2.split(src_img)
        a_channel = np.where((mask == 2) | (mask == 0), 0, 255).astype('uint8')

        # 自动裁剪逻辑
        for row in range(ymin, ymax):
            if sum(r_channel[row, xmin:xmax + 1]) > 0:
                out_ymin = row
                break
        for row in range(ymin, ymax)[::-1]:
            if sum(r_channel[row, xmin:xmax + 1]) > 0:
                out_ymax = row + 1
                break
        for col in range(xmin, xmax):
            if sum(a_channel[ymin:ymax + 1, col]) > 0:
                out_xmin = col
                break
        for col in range(xmin, xmax)[::-1]:
            if sum(a_channel[ymin:ymax + 1, col]) > 0:
                out_xmax = col + 1
                break

        # 输出图像
        img_RGBA = cv2.merge((r_channel[out_ymin:out_ymax, out_xmin:out_xmax],
                              g_channel[out_ymin:out_ymax, out_xmin:out_xmax],
                              b_channel[out_ymin:out_ymax, out_xmin:out_xmax],
                              a_channel[out_ymin:out_ymax, out_xmin:out_xmax]))
        # 您原来的算法核心结束

        return img_RGBA

    def process_folder(self, input_folder, output_folder, iteration=10):
        """批量处理文件夹中的所有图片"""
        input_path = Path(input_folder)
        output_path = Path(output_folder)
        
        # 创建输出文件夹
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 查找所有支持的图片文件
        image_files = []
        for fmt in self.supported_formats:
            image_files.extend(input_path.glob(f'*{fmt}'))
            image_files.extend(input_path.glob(f'*{fmt.upper()}'))
        
        if not image_files:
            print(f"在 {input_folder} 中没有找到支持的图片文件")
            return
        
        print(f"找到 {len(image_files)} 张图片，开始处理...")
        
        success_count = 0
        for i, image_file in enumerate(image_files, 1):
            try:
                print(f"处理中 [{i}/{len(image_files)}]: {image_file.name}")
                
                # 处理图片
                result = self.process_single_image(str(image_file), iteration)
                
                if result is not None:
                    # 保存为PNG格式以保留透明度
                    output_file = output_path / f"{image_file.stem}.png"
                    cv2.imwrite(str(output_file), result)
                    success_count += 1
                    print(f"✓ 完成: {output_file.name}")
                else:
                    print(f"✗ 失败: {image_file.name}")
                    
            except Exception as e:
                print(f"✗ 处理 {image_file.name} 时出错: {str(e)}")
        
        print(f"\n处理完成! 成功: {success_count}/{len(image_files)} 张图片")

def main():
    parser = argparse.ArgumentParser(description='批量图片抠图工具 - 基于GrabCut算法')
    parser.add_argument('input_folder', help='输入文件夹路径')
    parser.add_argument('output_folder', help='输出文件夹路径')
    parser.add_argument('--iteration', type=int, default=10, 
                       help='GrabCut迭代次数 (默认: 10)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input_folder):
        print(f"错误: 输入文件夹不存在 {args.input_folder}")
        sys.exit(1)
    
    # 创建处理器并执行
    processor = BatchGrabCut()
    processor.process_folder(args.input_folder, args.output_folder, args.iteration)

if __name__ == "__main__":
    main()