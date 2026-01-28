"""训练器模块"""
import os
from typing import Optional, Dict, Any
from pathlib import Path
import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from tqdm.auto import tqdm

from .model import PlateEncoder, ContrastiveLoss, cosine_similarity
from .dataset import PlateDataset
from .transforms import ImageTransforms
from .config import (
    BATCH_SIZE,
    NUM_EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    NUM_WORKERS,
    MARGIN,
    BEST_MODEL_PATH,
    CHECKPOINTS_DIR,
    MODEL_NAME,
    FEATURE_DIM,
    SIMILARITY_THRESHOLD,
    SAVE_INTERVAL,
)


class Trainer:
    """模型训练器"""

    def __init__(
        self,
        model: PlateEncoder,
        train_dataset: PlateDataset,
        val_dataset: Optional[PlateDataset] = None,
        batch_size: int = BATCH_SIZE,
        num_epochs: int = NUM_EPOCHS,
        learning_rate: float = LEARNING_RATE,
        weight_decay: float = WEIGHT_DECAY,
        margin: float = MARGIN,
        device: Optional[torch.device] = None,
        num_workers: int = NUM_WORKERS,
        checkpoint_dir: str = str(CHECKPOINTS_DIR),
        save_interval: int = SAVE_INTERVAL,
    ):
        """
        Args:
            model: 模型
            train_dataset: 训练数据集
            val_dataset: 验证数据集
            batch_size: 批大小
            num_epochs: 训练轮数
            learning_rate: 学习率
            weight_decay: 权重衰减
            margin: Contrastive Loss边界
            device: 训练设备
            num_workers: 数据加载线程数
            checkpoint_dir: 检查点保存目录
        """
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.margin = margin
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_dir = Path(checkpoint_dir)
        self.save_interval = save_interval

        # 创建数据加载器
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(self.device.type != "cpu"),
            drop_last=True,
        )

        self.val_loader = None
        if val_dataset:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=(self.device.type != "cpu"),
            )

        # 移动模型到设备
        self.model.to(self.device)

        # 损失函数
        self.criterion = ContrastiveLoss(margin=margin)

        # 优化器
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        # 学习率调度器
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs,
            eta_min=1e-6,
        )

        # 最佳指标
        self.best_val_loss = float("inf")

        # 创建检查点目录
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个epoch

        Returns:
            训练指标字典
        """
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.num_epochs} [Train]")
        for batch_idx, (img1, img2, labels, _, _) in enumerate(pbar):
            # 移动数据到设备
            img1 = img1.to(self.device)
            img2 = img2.to(self.device)
            labels = labels.to(self.device)

            # 前向传播 - 并行推理：拼接后单次通过模型
            self.optimizer.zero_grad()
            combined_img = torch.cat([img1, img2], dim=0)  # (2*B, C, H, W)
            combined_emb = self.model(combined_img)  # 单次推理
            emb1, emb2 = torch.chunk(combined_emb, 2, dim=0)  # 拆分回 (B, dim) 和 (B, dim)

            # 计算损失
            loss = self.criterion(emb1, emb2, labels)

            # 反向传播
            loss.backward()
            self.optimizer.step()

            # 计算准确率
            similarities = cosine_similarity(emb1, emb2)
            predictions = (similarities >= SIMILARITY_THRESHOLD).long()
            correct = (predictions == labels).sum().item()
            total_correct += correct
            total_samples += labels.size(0)

            # 更新进度条
            total_loss += loss.item()
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{correct / labels.size(0):.4f}",
            })

        num_batches = len(self.train_loader)
        avg_loss = total_loss / num_batches
        accuracy = total_correct / total_samples if total_samples > 0 else 0.0

        return {"loss": avg_loss, "accuracy": accuracy}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """验证

        Returns:
            验证指标字典
        """
        if self.val_loader is None:
            return {}

        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for img1, img2, labels, _, _ in tqdm(self.val_loader, desc="[Val]"):
            img1 = img1.to(self.device)
            img2 = img2.to(self.device)
            labels = labels.to(self.device)

            # 并行推理：拼接后单次通过模型
            combined_img = torch.cat([img1, img2], dim=0)
            combined_emb = self.model(combined_img)
            emb1, emb2 = torch.chunk(combined_emb, 2, dim=0)

            loss = self.criterion(emb1, emb2, labels)

            similarities = cosine_similarity(emb1, emb2)
            predictions = (similarities >= SIMILARITY_THRESHOLD).long()
            correct = (predictions == labels).sum().item()

            total_loss += loss.item()
            total_correct += correct
            total_samples += labels.size(0)

        num_batches = len(self.val_loader)
        avg_loss = total_loss / num_batches
        accuracy = total_correct / total_samples if total_samples > 0 else 0.0

        return {"val_loss": avg_loss, "val_accuracy": accuracy}

    def train(self) -> Dict[str, Any]:
        """完整训练流程

        Returns:
            训练历史记录
        """
        history = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}

        for epoch in range(self.num_epochs):
            # 训练
            train_metrics = self.train_epoch(epoch)
            history["train_loss"].append(train_metrics["loss"])
            history["train_accuracy"].append(train_metrics["accuracy"])

            # 验证
            val_metrics = self.validate()
            if val_metrics:
                history["val_loss"].append(val_metrics["val_loss"])
                history["val_accuracy"].append(val_metrics["val_accuracy"])

                # 保存最佳模型
                if val_metrics["val_loss"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["val_loss"]
                    # 保存模型的配置信息
                    model_name = self.model.model_name
                    feature_dim = self.model.feature_dim_cfg
                    self.save_checkpoint(BEST_MODEL_PATH, epoch, val_metrics, model_name, feature_dim)

            # 更新学习率
            self.scheduler.step()

            # 定期保存 checkpoint
            if (epoch + 1) % self.save_interval == 0:
                ckpt_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pth"
                self.save_checkpoint(str(ckpt_path), epoch, train_metrics, self.model.model_name, self.model.feature_dim_cfg)

            # 打印进度
            log_msg = f"Epoch {epoch+1}/{self.num_epochs} - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f}"
            if val_metrics:
                log_msg += f", Val Loss: {val_metrics['val_loss']:.4f}, Val Acc: {val_metrics['val_accuracy']:.4f}"
            print(log_msg)

        return history

    def save_checkpoint(
        self,
        path: str,
        epoch: int,
        metrics: Dict[str, float],
        model_name: str = "resnet34",
        feature_dim: int = 512,
    ):
        """保存检查点"""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "metrics": metrics,
            "model_name": model_name,
            "feature_dim": feature_dim,
        }
        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        train_dataset: PlateDataset,
        val_dataset: Optional[PlateDataset] = None,
        device: Optional[torch.device] = None,
    ) -> "Trainer":
        """从检查点恢复训练器"""
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

        model = PlateEncoder(
            model_name=checkpoint.get("model_name", "resnet34"),
            feature_dim=checkpoint.get("feature_dim", 512),
            pretrained=False,
        )

        trainer = cls(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            device=device,
        )

        trainer.model.load_state_dict(checkpoint["model_state_dict"])
        trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        trainer.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        trainer.best_val_loss = checkpoint.get("metrics", {}).get("val_loss", float("inf"))

        return trainer
