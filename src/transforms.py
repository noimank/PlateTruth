"""数据增强和预处理变换"""
from typing import Tuple
from PIL import Image
import torch
from torchvision import transforms


class ImageTransforms:
    """图像预处理变换"""

    def __init__(
        self,
        image_size: Tuple[int, int] = (224, 224),
        augment: bool = False,
    ):
        self.image_size = image_size
        self.augment = augment

        # 基础变换（训练和推理共用）
        self.base_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        # 数据增强（仅训练时使用）
        # 注意：车辆重识别任务不使用颜色增强，避免同车型不同颜色被误判为同一辆
        if augment:
            self.augment_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=5),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.1, 0.1),
                    scale=(0.95, 1.05),
                ),
            ])
        else:
            self.augment_transform = None

    def __call__(self, image: Image.Image) -> torch.Tensor:
        """应用变换到图像"""
        if self.augment_transform is not None:
            image = self.augment_transform(image)
        return self.base_transform(image)

    @staticmethod
    def get_train_transform(image_size: Tuple[int, int] = (224, 224)) -> "ImageTransforms":
        """获取带增强的训练变换"""
        return ImageTransforms(image_size=image_size, augment=True)

    @staticmethod
    def get_inference_transform() -> "ImageTransforms":
        """获取推理变换（无增强）"""
        return ImageTransforms(augment=False)


def load_image(image_path: str) -> Image.Image:
    """加载图像"""
    from PIL import Image
    return Image.open(image_path).convert("RGB")


def preprocess_image(
    image: Image.Image,
    transform: transforms.Compose,
) -> torch.Tensor:
    """预处理图像"""
    if transform is not None:
        image = transform(image)
    return image
