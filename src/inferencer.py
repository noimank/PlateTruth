"""推理模块"""
from typing import List, Tuple, Optional
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm

from .model import PlateEncoder, load_model, cosine_similarity
from .transforms import ImageTransforms
from .config import DEVICE, SIMILARITY_THRESHOLD


class Inferencer:
    """推理器"""

    def __init__(
        self,
        model: PlateEncoder,
        device: Optional[torch.device] = None,
        threshold: float = SIMILARITY_THRESHOLD,
    ):
        """
        Args:
            model: 已加载的模型
            device: 计算设备
            threshold: 相似度阈值
        """
        self.model = model
        self.device = device or torch.device(DEVICE)
        self.threshold = threshold

        # 移动模型到设备并设置eval模式
        self.model.to(self.device)
        self.model.eval()

        # 图像变换
        self.transform = ImageTransforms.get_inference_transform()

    @torch.no_grad()
    def extract(self, image: Image.Image) -> torch.Tensor:
        """提取单张图片的特征向量

        Args:
            image: PIL图像

        Returns:
            归一化的特征向量
        """
        image_tensor = self.transform(image).unsqueeze(0)
        image_tensor = image_tensor.to(self.device)
        feature = self.model(image_tensor)
        return feature.squeeze(0)

    @torch.no_grad()
    def extract_batch(self, images: List[Image.Image]) -> torch.Tensor:
        """批量提取图片特征

        Args:
            images: PIL图像列表

        Returns:
            特征矩阵 (N, feature_dim)
        """
        if not images:
            return torch.empty(0, self.model.feature_head[-1].out_features)

        tensors = [self.transform(img) for img in images]
        batch = torch.stack(tensors)
        batch = batch.to(self.device)
        features = self.model(batch)
        return features

    @torch.no_grad()
    def compare(
        self,
        image1: Image.Image,
        image2: Image.Image,
    ) -> Tuple[float, bool]:
        """比较两张图片的相似度

        Args:
            image1: 第一张图片
            image2: 第二张图片

        Returns:
            (相似度, 是否为同一车辆)
        """
        emb1 = self.extract(image1)
        emb2 = self.extract(image2)

        similarity = F.cosine_similarity(emb1, emb2, dim=0).item()
        is_same = similarity >= self.threshold

        return similarity, is_same

    @torch.no_grad()
    def compare_features(
        self,
        features1: torch.Tensor,
        features2: torch.Tensor,
    ) -> Tuple[float, bool]:
        """比较两个特征向量的相似度

        Args:
            features1: 特征向量1
            features2: 特征向量2

        Returns:
            (相似度, 是否为同一车辆)
        """
        similarity = cosine_similarity(features1, features2).item()
        is_same = similarity >= self.threshold
        return similarity, is_same

    @torch.no_grad()
    def batch_compare(
        self,
        image_pairs: List[Tuple[Image.Image, Image.Image]],
    ) -> List[dict]:
        """批量比较图片对

        Args:
            image_pairs: 图片对列表

        Returns:
            比较结果列表
        """
        results = []
        for img1, img2 in tqdm(image_pairs, desc="Comparing"):
            similarity, is_same = self.compare(img1, img2)
            results.append({
                "similarity": similarity,
                "is_same_vehicle": is_same,
                "threshold": self.threshold,
            })
        return results

    @torch.no_grad()
    def compare_from_paths(
        self,
        path1: str,
        path2: str,
    ) -> Tuple[float, bool]:
        """从文件路径比较两张图片

        Args:
            path1: 第一张图片路径
            path2: 第二张图片路径

        Returns:
            (相似度, 是否为同一车辆)
        """
        img1 = Image.open(path1).convert("RGB")
        img2 = Image.open(path2).convert("RGB")
        return self.compare(img1, img2)

    @torch.no_grad()
    def find_similar(
        self,
        query_image: Image.Image,
        gallery_images: List[Image.Image],
        top_k: int = 5,
    ) -> List[dict]:
        """在图库中查找与查询图片最相似的图片

        Args:
            query_image: 查询图片
            gallery_images: 图库图片列表
            top_k: 返回前k个最相似结果

        Returns:
            按相似度排序的结果列表
        """
        query_emb = self.extract(query_image)

        if not gallery_images:
            return []

        gallery_embs = self.extract_batch(gallery_images)

        # 计算相似度
        similarities = cosine_similarity(query_emb.unsqueeze(0), gallery_embs)
        similarities = similarities.cpu().numpy()

        # 排序并返回top_k
        indices = similarities.argsort()[::-1][:top_k]

        results = []
        for idx in indices:
            results.append({
                "index": int(idx),
                "similarity": float(similarities[idx]),
                "is_same_vehicle": bool(similarities[idx] >= self.threshold),
            })

        return results


def load_inferencer(
    model_path: str,
    device: Optional[torch.device] = None,
    threshold: float = SIMILARITY_THRESHOLD,
) -> Inferencer:
    """加载推理器

    Args:
        model_path: 模型文件路径
        device: 计算设备
        threshold: 相似度阈值

    Returns:
        推理器实例
    """
    model = load_model(model_path, device)
    return Inferencer(model=model, device=device, threshold=threshold)
