"""模型定义"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .config import MODEL_NAME, FEATURE_DIM


class PlateEncoder(nn.Module):
    """车辆特征编码器

    基于预训练ResNet的特征提取器，输出L2归一化的特征向量
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        feature_dim: int = FEATURE_DIM,
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ):
        """
        Args:
            model_name: ResNet模型名称 (resnet18, resnet34, resnet50)
            feature_dim: 特征向量维度
            pretrained: 是否使用预训练权重
            freeze_backbone: 是否冻结backbone参数
        """
        super().__init__()

        # 保存模型配置
        self.model_name = model_name
        self.feature_dim_cfg = feature_dim

        # 加载ResNet backbone
        if model_name == "resnet18":
            backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            num_features = 512
        elif model_name == "resnet34":
            backbone = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
            num_features = 512
        elif model_name == "resnet50":
            backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
            num_features = 2048
        else:
            raise ValueError(f"Unsupported model: {model_name}")

        self.backbone = backbone

        # 冻结backbone（可选）
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # 移除原始分类头，添加自定义特征头
        self.backbone.fc = nn.Identity()

        # 特征投影层
        self.feature_head = nn.Sequential(
            nn.Linear(num_features, feature_dim),
            nn.BatchNorm1d(feature_dim),
        )

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """初始化特征头权重"""
        for module in self.feature_head:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            x: 输入图片 tensor, shape (B, C, H, W)

        Returns:
            L2归一化的特征向量, shape (B, feature_dim)
        """
        # 提取特征
        features = self.backbone(x)

        # 投影到指定维度
        features = self.feature_head(features)

        # L2归一化
        features = F.normalize(features, p=2, dim=1)

        return features


class ContrastiveLoss(nn.Module):
    """对比损失函数

    用于训练时衡量两个样本的相似性
    """

    def __init__(self, margin: float = 0.5, reduction: str = "mean"):
        """
        Args:
            margin: 正负样本对之间的最小间隔
            reduction: 损失聚合方式 ('mean', 'sum', 'none')
        """
        super().__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(
        self,
        embeddings1: torch.Tensor,
        embeddings2: torch.Tensor,
        label: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            embeddings1: 样本1的特征向量
            embeddings2: 样本2的特征向量
            label: 标签 (1=正样本, 0=负样本)

        Returns:
            对比损失
        """
        # 计算余弦相似度
        similarity = F.cosine_similarity(embeddings1, embeddings2, dim=1)

        # 计算对比损失
        # 正样本对：距离越小越好 (similarity应该接近1)
        # 负样本对：距离应该大于margin (similarity应该小于1-margin)
        positive_loss = (1 - similarity[label == 1]).clamp(min=0).pow(2)
        negative_loss = (similarity[label == 0] - (1 - self.margin)).clamp(min=0).pow(2)

        loss = torch.cat([positive_loss, negative_loss])
        loss = loss.mean() if self.reduction == "mean" else loss.sum() if self.reduction == "sum" else loss

        return loss


def cosine_similarity(f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:
    """计算余弦相似度

    Args:
        f1: 特征向量1
        f2: 特征向量2

    Returns:
        余弦相似度
    """
    return F.cosine_similarity(f1, f2, dim=-1)


def load_model(model_path: str, device: torch.device = None) -> PlateEncoder:
    """加载训练好的模型"""
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model = PlateEncoder(
        model_name=checkpoint.get("model_name", MODEL_NAME),
        feature_dim=checkpoint.get("feature_dim", FEATURE_DIM),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    if device:
        model.to(device)
    model.eval()
    return model
