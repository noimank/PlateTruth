"""ONNX推理模块"""
from typing import List, Tuple, Optional
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from tqdm.auto import tqdm


class ONNXInferencer:
    """ONNX推理器"""

    def __init__(
        self,
        model_path: str,
        threshold: float = 0.85,
        device: str = "cpu",
    ):
        """
        Args:
            model_path: ONNX模型路径
            threshold: 相似度阈值
            device: 设备 ('cpu' 或 'cuda')
        """
        self.model_path = model_path
        self.threshold = threshold
        self.device = device

        # 选择providers
        if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        # 创建session
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        # 获取特征维度
        self.feature_dim = self.session.get_outputs()[0].shape[1]

    def preprocess(self, image: Image.Image, target_size: tuple = (224, 224)) -> np.ndarray:
        """预处理图片"""
        image = image.resize(target_size, Image.LANCZOS)
        img_array = np.array(image, dtype=np.float32)
        img_array = img_array.transpose(2, 0, 1)
        img_array = img_array / 255.0

        # ImageNet标准化
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        for i in range(3):
            img_array[i] = (img_array[i] - mean[i]) / std[i]

        img_array = np.expand_dims(img_array, axis=0)
        return img_array

    def extract(self, image: Image.Image) -> np.ndarray:
        """提取单张图片的特征向量"""
        img_array = self.preprocess(image)
        inputs = {self.input_name: img_array.astype(np.float32)}
        outputs = self.session.run([self.output_name], inputs)
        return outputs[0][0]

    def extract_batch(self, images: List[Image.Image]) -> np.ndarray:
        """批量提取图片特征"""
        if not images:
            return np.empty((0, self.feature_dim))

        img_arrays = np.stack([self.preprocess(img)[0] for img in images])
        inputs = {self.input_name: img_arrays.astype(np.float32)}
        outputs = self.session.run([self.output_name], inputs)
        return outputs[0]

    def cosine_similarity(self, f1: np.ndarray, f2: np.ndarray) -> float:
        """计算余弦相似度"""
        f1 = f1 / (np.linalg.norm(f1) + 1e-8)
        f2 = f2 / (np.linalg.norm(f2) + 1e-8)
        return float(np.dot(f1, f2))

    def compare(
        self,
        image1: Image.Image,
        image2: Image.Image,
    ) -> Tuple[float, bool]:
        """比较两张图片的相似度"""
        feat1 = self.extract(image1)
        feat2 = self.extract(image2)
        similarity = self.cosine_similarity(feat1, feat2)
        is_same = similarity >= self.threshold
        return similarity, is_same

    def compare_features(
        self,
        features1: np.ndarray,
        features2: np.ndarray,
    ) -> Tuple[float, bool]:
        """比较两个特征向量的相似度"""
        f1 = features1.flatten() if features1.ndim > 1 else features1
        f2 = features2.flatten() if features2.ndim > 1 else features2
        similarity = self.cosine_similarity(f1, f2)
        is_same = similarity >= self.threshold
        return similarity, is_same

    def batch_compare(
        self,
        image_pairs: List[Tuple[Image.Image, Image.Image]],
    ) -> List[dict]:
        """批量比较图片对"""
        results = []
        for img1, img2 in tqdm(image_pairs, desc="Comparing"):
            similarity, is_same = self.compare(img1, img2)
            results.append({
                "similarity": similarity,
                "is_same_vehicle": is_same,
                "threshold": self.threshold,
            })
        return results

    def compare_from_paths(
        self,
        path1: str,
        path2: str,
    ) -> Tuple[float, bool]:
        """从文件路径比较两张图片"""
        img1 = Image.open(path1).convert("RGB")
        img2 = Image.open(path2).convert("RGB")
        return self.compare(img1, img2)

    def find_similar(
        self,
        query_image: Image.Image,
        gallery_images: List[Image.Image],
        top_k: int = 5,
    ) -> List[dict]:
        """在图库中查找与查询图片最相似的图片"""
        query_emb = self.extract(query_image)

        if not gallery_images:
            return []

        gallery_embs = self.extract_batch(gallery_images)

        # 计算相似度
        similarities = []
        for gallery_emb in gallery_embs:
            sim = self.cosine_similarity(query_emb, gallery_emb)
            similarities.append(sim)

        # 排序并返回top_k
        indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in indices:
            results.append({
                "index": int(idx),
                "similarity": float(similarities[idx]),
                "is_same_vehicle": bool(similarities[idx] >= self.threshold),
            })

        return results


def load_onnx_inferencer(
    model_path: str,
    threshold: float = 0.85,
    device: str = "cpu",
) -> ONNXInferencer:
    """加载ONNX推理器"""
    return ONNXInferencer(model_path=model_path, threshold=threshold, device=device)
