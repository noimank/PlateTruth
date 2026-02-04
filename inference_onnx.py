"""ONNX模型推理脚本

使用ONNX Runtime对ONNX模型进行推理，比较两张车牌图片的相似度。

使用方法:
    python inference_onnx.py models/export/platetruth.onnx img1.jpg img2.jpg
    python inference_onnx.py models/export/platetruth.onnx img1.jpg img2.jpg --threshold 0.8
"""
import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image
import onnxruntime as ort


def preprocess_image(image: Image.Image, target_size: tuple = (224, 224)) -> np.ndarray:
    """预处理图片

    Args:
        image: PIL图片
        target_size: 目标尺寸

    Returns:
        预处理后的numpy数组，形状 (1, C, H, W)
    """
    image = image.resize(target_size, Image.LANCZOS)
    img_array = np.array(image, dtype=np.float32)
    img_array = img_array.transpose(2, 0, 1)
    img_array = img_array / 255.0

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    for i in range(3):
        img_array[i] = (img_array[i] - mean[i]) / std[i]

    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def cosine_similarity(f1: np.ndarray, f2: np.ndarray) -> float:
    """计算余弦相似度

    Args:
        f1: 特征向量1
        f2: 特征向量2

    Returns:
        余弦相似度
    """
    f1 = f1 / (np.linalg.norm(f1, axis=1, keepdims=True) + 1e-8)
    f2 = f2 / (np.linalg.norm(f2, axis=1, keepdims=True) + 1e-8)
    similarity = np.sum(f1 * f2, axis=1)[0]
    return float(similarity)


class ONNXInferencer:
    """ONNX模型推理器"""

    def __init__(self, model_path: str, device: str = "cpu"):
        """初始化推理器

        Args:
            model_path: ONNX模型文件路径
            device: 设备 ('cpu' 或 'cuda')
        """
        self.model_path = model_path
        self.threshold = 0.85

        if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.device = device

    def extract(self, image: Image.Image) -> np.ndarray:
        """提取图片特征

        Args:
            image: PIL图片

        Returns:
            特征向量
        """
        img_array = preprocess_image(image)
        inputs = {self.input_name: img_array.astype(np.float32)}
        outputs = self.session.run([self.output_name], inputs)
        return outputs[0]

    def compare(self, image1: Image.Image, image2: Image.Image) -> Tuple[float, bool]:
        """比较两张图片的相似度

        Args:
            image1: 第一张图片
            image2: 第二张图片

        Returns:
            (相似度, 是否为同一车辆)
        """
        feat1 = self.extract(image1)
        feat2 = self.extract(image2)
        similarity = cosine_similarity(feat1, feat2)
        return similarity, similarity >= self.threshold


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="使用ONNX模型比较两张车牌图片的相似度",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", default="models/export/platetruth.onnx",type=str, help="ONNX模型文件路径")
    parser.add_argument("image1", type=str, help="第一张图片路径")
    parser.add_argument("image2", type=str, help="第二张图片路径")
    parser.add_argument("--threshold", type=float, default=0.85, help="相似度阈值")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="推理设备")

    args = parser.parse_args()

    if not Path(args.model).exists():
        print(f"[!] 模型文件不存在: {args.model}")
        sys.exit(1)
    if not Path(args.image1).exists():
        print(f"[!] 图片1不存在: {args.image1}")
        sys.exit(1)
    if not Path(args.image2).exists():
        print(f"[!] 图片2不存在: {args.image2}")
        sys.exit(1)

    print("加载ONNX模型...")
    try:
        inferencer = ONNXInferencer(args.model, device=args.device)
        inferencer.threshold = args.threshold

        model_size = Path(args.model).stat().st_size / (1024 * 1024)
        print(f"    模型: {Path(args.model).name}")
        print(f"    Provider: {inferencer.session.get_providers()[0]}")
        print(f"    模型大小: {model_size:.2f} MB")

    except Exception as e:
        print(f"[!] 加载模型失败: {e}")
        sys.exit(1)

    print(f"\n加载图片: {args.image1}")
    img1 = Image.open(args.image1).convert("RGB")
    print(f"加载图片: {args.image2}")
    img2 = Image.open(args.image2).convert("RGB")

    print("\n正在进行相似度比较...")
    start_time = time.time()
    similarity, is_same = inferencer.compare(img1, img2)
    inference_time = time.time() - start_time

    print("\n" + "=" * 50)
    print("推理结果")
    print("=" * 50)
    print(f"模型: {Path(args.model).name}")
    print(f"设备: {args.device.upper()}")
    print(f"图片1: {args.image1}")
    print(f"图片2: {args.image2}")
    print("-" * 50)
    print(f"相似度: {similarity:.4f}")
    print(f"阈值: {args.threshold}")
    print(f"推理时间: {inference_time*1000:.2f} ms")
    print("-" * 50)
    print(f"是否为同一车辆: {'是' if is_same else '否'}")
    print("=" * 50)

    return 0 if is_same else 1


if __name__ == "__main__":
    sys.exit(main())
