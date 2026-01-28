"""配置文件"""
import os
from pathlib import Path
from typing import Literal

# 基础路径
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# 数据路径
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"

# 模型路径
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pth"
EXPORT_DIR = MODELS_DIR / "export"

# 模型配置
MODEL_NAME: Literal["resnet18", "resnet34", "resnet50"] = "resnet34"
FEATURE_DIM = 512

# 图像配置
IMAGE_SIZE = (224, 224)
IMAGE_FORMATS = (".jpg", ".jpeg", ".png", ".bmp")

# 训练配置
BATCH_SIZE = 8
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
SAVE_INTERVAL = 2  # 每 N 个 epoch 保存一次 checkpoint

# 推理配置
SIMILARITY_THRESHOLD = 0.85
# DEVICE = "cuda"  # 自动检测GPU
DEVICE = "cpu"  # 自动检测GPU

# 对比损失参数
MARGIN = 0.5  # Contrastive Loss边界

# 训练可复现性
SEED = 42  # 随机种子，确保结果可复现

# 创建目录
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(DATA_RAW, exist_ok=True)
os.makedirs(DATA_PROCESSED, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
os.makedirs(EXPORT_DIR, exist_ok=True)
