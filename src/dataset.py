"""数据集定义"""
import random
from pathlib import Path
from typing import List, Tuple, Optional
from PIL import Image

import torch
from torch.utils.data import Dataset

from .transforms import ImageTransforms


class PlateDataset(Dataset):
    """车辆相似度学习数据集

    根据文件名自动生成正样本对（同一车辆）和负样本对（不同车辆）
    """

    def __init__(
        self,
        data_dir: str,
        transform: Optional[ImageTransforms] = None,
        sample_ratio: float = 1.0,
        positive_ratio: float = 0.5,
    ):
        """
        Args:
            data_dir: 图片目录路径
            transform: 图像变换
            sample_ratio: 采样比例 (0-1)
            positive_ratio: 正样本对占比
        """
        self.data_dir = Path(data_dir)
        self.transform = transform or ImageTransforms.get_inference_transform()
        self.sample_ratio = sample_ratio
        self.positive_ratio = positive_ratio

        # 收集所有图片，按车辆ID分组
        self.images_by_id = self._group_images_by_id()
        self.plate_ids = list(self.images_by_id.keys())

        # 生成样本对
        self.samples = self._generate_pairs()

    def _group_images_by_id(self) -> dict:
        """按车辆ID分组图片

        目录结构:
            data_dir/
                plate_id_001/
                    img1.jpg
                    img2.jpg
                plate_id_002/
                    img3.jpg
                    img4.jpg
        """
        images_by_id = {}
        for plate_dir in self.data_dir.iterdir():
            if plate_dir.is_dir():
                plate_id = plate_dir.name
                images = [
                    img_path for img_path in plate_dir.iterdir()
                    if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
                ]
                if images:
                    images_by_id[plate_id] = images
        return images_by_id

    def _generate_pairs(self) -> List[Tuple[Path, Path, int]]:
        """生成正负样本对

        Returns:
            [(img1_path, img2_path, label), ...]
            label=1 表示正样本对（同一车辆）
            label=0 表示负样本对（不同车辆）
        """
        samples = []

        # 采样所有图片的子集
        all_images = []
        for plate_id, images in self.images_by_id.items():
            sampled = images[:int(len(images) * self.sample_ratio) + 1]
            for img in sampled:
                all_images.append((img, plate_id))

        # 生成正样本对
        positive_count = int(len(all_images) * self.positive_ratio)
        for _ in range(positive_count):
            img1, plate_id = random.choice(all_images)
            same_plate_images = [
                (img, pid) for img, pid in all_images if pid == plate_id and img != img1
            ]
            if same_plate_images:
                img2, _ = random.choice(same_plate_images)
                samples.append((img1, img2, 1))

        # 生成负样本对
        negative_count = len(all_images) - positive_count
        for _ in range(negative_count):
            (img1, plate_id1), (img2, plate_id2) = random.sample(all_images, 2)
            if plate_id1 != plate_id2:
                samples.append((img1, img2, 0))

        random.shuffle(samples)
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int, str, str]:
        """获取样本对

        Returns:
            (img1_tensor, img2_tensor, label, img1_id, img2_id)
        """
        img1_path, img2_path, label = self.samples[idx]

        # 加载并转换图片
        img1 = Image.open(img1_path).convert("RGB")
        img2 = Image.open(img2_path).convert("RGB")

        img1_tensor = self.transform(img1)
        img2_tensor = self.transform(img2)

        # 提取图片ID（使用父文件夹名）
        img1_id = img1_path.parent.name
        img2_id = img2_path.parent.name

        return img1_tensor, img2_tensor, label, img1_id, img2_id


class SingleImageDataset(Dataset):
    """单图片数据集（用于推理）"""

    def __init__(self, image_paths: List[str], transform: Optional[ImageTransforms] = None):
        self.image_paths = image_paths
        self.transform = transform or ImageTransforms.get_inference_transform()

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        image_tensor = self.transform(image)
        return image_tensor, img_path
