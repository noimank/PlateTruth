# PlateTruth

基于PyTorch的套牌车识别系统，采用ResNet作为特征提取器，通过比较车辆图片的相似度来判断是否为同一车辆。

## 功能特性

- **特征提取**: 使用预训练ResNet提取512维车辆特征向量
- **相似度判断**: 基于余弦相似度判断两张图片是否为同一车辆
- **模型训练**: 支持Contrastive Loss训练
- **模型评估**: 在测试集上计算准确率、精确率、召回率、F1分数

## 技术栈

| 组件 | 技术选型 |
|------|----------|
| 深度学习框架 | PyTorch 2.x + TorchVision |
| 包管理 | uv (Python 3.12) |
| 图像处理 | Pillow, NumPy |

## 快速开始

### 安装依赖

```bash
uv sync
```

### 准备数据

将车辆图片放入 `data/raw` 目录，每个车辆的图片放在以车辆ID命名的文件夹中：

```
data/raw/
├── plate_id_001/
│   ├── img1.jpg
│   └── img2.jpg
└── plate_id_002/
    ├── img3.jpg
    └── img4.jpg
```

### 数据预处理

```bash
python prepare_data.py
```

### 训练模型

```bash
python train.py --epochs 50 --batch-size 32
```

### 测试集评估

```bash
python eval.py
```

### 推理测试

```bash
python inference_test.py <图片1路径> <图片2路径>
# 比如
python inference_test.py img1.jpg img3.jpg

```

## 部署

docker build -t hub.uimpcloud.com/algorithms/platetruth:latest .

docker push hub.uimpcloud.com/algorithms/platetruth:latest

docker run -d -p 28754:8000 --name platetruth hub.uimpcloud.com/algorithms/platetruth:latest

### 子路径部署（BASE_URL_PREFIX）

当服务部署在反向代理的子路径下时（例如 `https://host/platetruth/`），通过 `BASE_URL_PREFIX` 环境变量告知前端与 OpenAPI 文档使用的前缀：

```bash
docker run -d -p 28754:8000 -e BASE_URL_PREFIX=/platetruth --name platetruth hub.uimpcloud.com/algorithms/platetruth:latest
```

容器内部始终在 `/` 提供服务（路由不受 `BASE_URL_PREFIX` 影响），反向代理负责剥离前缀后再转发。以 Nginx 为例：

```nginx
location /platetruth/ {
    proxy_pass http://127.0.0.1:28754/;   # 结尾的 / 会剥离 /platetruth 前缀
}
```

## 项目结构

```
platetruth/
├── pyproject.toml
├── README.md
├── prepare_data.py        # 数据预处理（划分train/val/test）
├── train.py               # 训练入口
├── eval.py                # 测试集评估脚本
├── inference_test.py      # 推理测试脚本
├── api/                   # FastAPI服务
│   ├── main.py
│   ├── routes.py
│   └── schemas.py
├── src/
│   ├── __init__.py
│   ├── config.py          # 配置文件
│   ├── dataset.py         # 数据集定义（动态生成正负样本对）
│   ├── transforms.py      # 图像变换
│   ├── model.py           # ResNet特征提取器
│   ├── trainer.py         # 训练器
│   ├── inferencer.py      # 推理模块
│   └── export.py          # 模型导出
├── data/
│   ├── raw/               # 原始数据
│   └── processed/         # 预处理后数据
│       ├── train/         # 训练集（80%）
│       ├── val/           # 验证集（10%）
│       └── test/          # 测试集（10%）
└── tests/
    ├── __init__.py
    ├── test_dataset.py
    ├── test_model.py
    └── test_inferencer.py
```

## 数据划分

数据按**车辆ID**进行划分，确保同一辆车的图片不会被分散到不同集合中：

| 集合 | 比例 | 用途 |
|------|------|------|
| train | 80% | 模型训练 |
| val | 10% | 验证（保存最佳模型） |
| test | 10% | 最终评估 |

## 配置

在 `src/config.py` 中修改配置：

```python
MODEL_NAME = "resnet34"      # ResNet模型 (resnet18/34/50)
FEATURE_DIM = 512            # 特征维度
BATCH_SIZE = 32              # 批大小
NUM_EPOCHS = 50              # 训练轮数
LEARNING_RATE = 1e-4         # 学习率
MARGIN = 0.3                 # Contrastive Loss边界
SIMILARITY_THRESHOLD = 0.7   # 相似度阈值
```

## 模型架构

```
ResNet (预训练)
    ↓
全局平均池化
    ↓
全连接层 (512 → 512)
    ↓
L2归一化
    ↓
输出: 512维归一化特征向量
```

相似度计算: `cosine_similarity(f1, f2)`

## 训练流程

1. **数据预处理**: `prepare_data.py` 按车辆ID划分数据
2. **模型训练**: `train.py` 使用train集训练，val集验证
3. **模型评估**: `eval.py` 在test集上评估最终性能

## 作者

- 作者: noimank (康康)
- 邮箱: noimank@163.com
