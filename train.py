"""训练入口脚本"""
import argparse
import sys
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

# 添加src目录到路径
sys.path.insert(0, str(Path(__file__).parent / "src"))


def set_seed(seed: int = 42):
    """设置随机种子以确保结果可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # CuDNN 可能需要确定性算法
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

from src.config import (
    DATA_PROCESSED,
    BATCH_SIZE,
    NUM_EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    MARGIN,
    MODEL_NAME,
    FEATURE_DIM,
    NUM_WORKERS,
    CHECKPOINTS_DIR,
    BEST_MODEL_PATH,
    SEED,
    SAVE_INTERVAL,
)
from src.dataset import PlateDataset
from src.transforms import ImageTransforms
from src.model import PlateEncoder
from src.trainer import Trainer


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="训练车牌识别模型 PlateTruth",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(DATA_PROCESSED),
        help="处理后的数据目录路径"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="训练批次大小"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=NUM_EPOCHS,
        help="训练轮数"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=LEARNING_RATE,
        help="学习率"
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=WEIGHT_DECAY,
        help="权重衰减系数，用于正则化"
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=MARGIN,
        help="对比损失的边界值"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_NAME,
        choices=["resnet18", "resnet34", "resnet50"],
        help="骨干网络模型类型"
    )
    parser.add_argument(
        "--feature-dim",
        type=int,
        default=FEATURE_DIM,
        help="特征向量维度"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=NUM_WORKERS,
        help="数据加载的进程数"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(CHECKPOINTS_DIR),
        help="检查点保存目录"
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="验证集比例 (0-1)"
    )
    parser.add_argument(
        "--sample-ratio",
        type=float,
        default=1.0,
        help="使用数据的比例 (0-1)，用于快速训练"
    )
    parser.add_argument(
        "--positive-ratio",
        type=float,
        default=0.5,
        help="训练数据中正样本对的比例 (0-1)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="随机种子，用于确保结果可复现"
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=SAVE_INTERVAL,
        help="每 N 个 epoch 保存一次 checkpoint"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="是否从 best_model.pth 检查点恢复训练 (默认: True)"
    )
    parser.add_argument(
        "--no-resume",
        action="store_false",
        dest="resume",
        help="不从检查点恢复，重新训练"
    )
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()

    # 设置随机种子
    set_seed(args.seed)

    print("=" * 60)
    print("PlateTruth Model Training")
    print("=" * 60)
    print(f"Data directory: {args.data_dir}")
    print(f"Model: {args.model}, Feature dim: {args.feature_dim}")
    print(f"Batch size: {args.batch_size}, Epochs: {args.epochs}")
    print(f"Learning rate: {args.lr}, Weight decay: {args.weight_decay}")
    print("=" * 60)

    # 创建变换
    train_transform = ImageTransforms.get_train_transform()
    val_transform = ImageTransforms.get_inference_transform()

    # 加载数据集
    train_dataset = PlateDataset(
        data_dir=str(Path(args.data_dir) / "train"),
        transform=train_transform,
        sample_ratio=args.sample_ratio,
        positive_ratio=args.positive_ratio,
    )
    print(f"Training samples: {len(train_dataset)}")

    # 尝试加载验证集
    val_path = Path(args.data_dir) / "val"
    val_dataset = None
    if val_path.exists():
        val_dataset = PlateDataset(
            data_dir=str(val_path),
            transform=val_transform,
            sample_ratio=args.sample_ratio,
            positive_ratio=args.positive_ratio,
        )
        print(f"Validation samples: {len(val_dataset)}")

    # 检测是否存在最佳模型检查点
    if args.resume and Path(BEST_MODEL_PATH).exists():
        print(f"Found existing checkpoint: {BEST_MODEL_PATH}")
        print("Resuming training from checkpoint...")
        # 从检查点恢复训练器
        trainer = Trainer.from_checkpoint(
            checkpoint_path=str(BEST_MODEL_PATH),
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
        # 更新训练器参数
        trainer.batch_size = args.batch_size
        trainer.num_epochs = args.epochs
        trainer.learning_rate = args.lr
        trainer.margin = args.margin
        # 重新创建 DataLoader 以应用新的 batch_size
        trainer.train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=(trainer.device.type != "cpu"),
            drop_last=True,
        )
        if val_dataset:
            trainer.val_loader = DataLoader(
                val_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.workers,
                pin_memory=(trainer.device.type != "cpu"),
            )
        # 重新创建优化器和调度器（使用新的学习率）
        trainer.optimizer = torch.optim.AdamW(
            trainer.model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        trainer.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            trainer.optimizer,
            T_max=args.epochs,
            eta_min=1e-6,
        )
    else:
        # 创建模型
        model = PlateEncoder(
            model_name=args.model,
            feature_dim=args.feature_dim,
            pretrained=True,
            freeze_backbone=False,
        )
        print(f"Model created: {args.model}")

        # 创建训练器
        trainer = Trainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            batch_size=args.batch_size,
            num_epochs=args.epochs,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            margin=args.margin,
            num_workers=args.workers,
            checkpoint_dir=args.output_dir,
            save_interval=args.save_interval,
        )

    # 开始训练
    print("\nStarting training...")
    history = trainer.train()

    print("\nTraining completed!")
    print(f"Best model saved to: {BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
