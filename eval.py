"""测试集评估脚本"""
import argparse
import sys
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np

# 添加src目录到路径
sys.path.insert(0, str(Path(__file__).parent / "src"))

import torch
from tqdm import tqdm

from src.config import DATA_PROCESSED, BEST_MODEL_PATH, SIMILARITY_THRESHOLD, SEED
from src.inferencer import load_inferencer


def get_all_image_pairs(data_dir: str) -> List[Tuple[str, str, int]]:
    """获取目录下所有图片对及其真实标签

    Args:
        data_dir: 数据目录（包含按车辆ID分组的子目录）

    Returns:
        [(img1_path, img2_path, label), ...]
        label=1: 同一车辆, label=0: 不同车辆
    """
    data_path = Path(data_dir)
    plate_dirs = [d for d in data_path.iterdir() if d.is_dir()]

    # 按车辆ID分组图片
    images_by_id = defaultdict(list)
    for plate_dir in plate_dirs:
        plate_id = plate_dir.name
        for img_path in plate_dir.iterdir():
            if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                images_by_id[plate_id].append(str(img_path))

    pairs = []
    plate_ids = list(images_by_id.keys())

    # 生成正样本对（同一车辆）
    for plate_id, images in images_by_id.items():
        if len(images) >= 2:
            for i in range(len(images)):
                for j in range(i + 1, len(images)):
                    pairs.append((images[i], images[j], 1))

    # 生成负样本对（不同车辆），采样与正样本对相同数量
    positive_count = len(pairs)

    # 计算可能的最大负样本对数量
    max_neg_pairs = 0
    for i in range(len(plate_ids)):
        for j in range(i + 1, len(plate_ids)):
            id1, id2 = plate_ids[i], plate_ids[j]
            max_neg_pairs += len(images_by_id[id1]) * len(images_by_id[id2])
    
    # 限制负样本对数量不超过可能的最大值
    target_neg_count = min(positive_count, max_neg_pairs)

    neg_pairs = set()
    max_iterations = target_neg_count * 10  # 防止无限循环
    iterations = 0
    
    while len(neg_pairs) < target_neg_count and iterations < max_iterations:
        id1, id2 = random.sample(plate_ids, 2)
        img1 = random.choice(images_by_id[id1])
        img2 = random.choice(images_by_id[id2])
        pair = (min(img1, img2), max(img1, img2))
        neg_pairs.add(pair)
        iterations += 1

    for img1, img2 in neg_pairs:
        pairs.append((img1, img2, 0))

    random.shuffle(pairs)
    return pairs


def evaluate_inferencer(
    inferencer,
    image_pairs: List[Tuple[str, str, int]],
    batch_size: int = 32,
) -> Dict:
    """评估推理器性能

    Args:
        inferencer: 推理器实例
        image_pairs: 图片对列表 [(img1_path, img2_path, label), ...]
        batch_size: 批处理大小

    Returns:
        评估指标字典
    """
    from PIL import Image
    import torch.nn.functional as F

    all_labels = []
    all_predictions = []
    all_similarities = []
    inference_times = []

    # 批量处理
    total_start_time = time.time()
    for i in tqdm(range(0, len(image_pairs), batch_size), desc="Evaluating"):
        batch = image_pairs[i:i + batch_size]

        images1, images2, labels = [], [], []
        for img1_path, img2_path, label in batch:
            img1 = Image.open(img1_path).convert("RGB")
            img2 = Image.open(img2_path).convert("RGB")
            images1.append(img1)
            images2.append(img2)
            labels.append(label)

        # 提取特征（计时）
        batch_start_time = time.time()
        emb1 = inferencer.extract_batch(images1)
        emb2 = inferencer.extract_batch(images2)

        # 计算相似度
        similarities = F.cosine_similarity(emb1, emb2, dim=1).cpu().numpy()
        predictions = (similarities >= inferencer.threshold).astype(int)
        batch_time = time.time() - batch_start_time
        
        # 记录每个样本的平均推理时间
        avg_time_per_pair = batch_time / len(batch)
        inference_times.extend([avg_time_per_pair] * len(batch))

        all_labels.extend(labels)
        all_predictions.extend(predictions)
        all_similarities.extend(similarities)
    
    total_inference_time = time.time() - total_start_time

    # 计算指标

    all_labels = torch.tensor(all_labels)
    all_predictions = torch.tensor(all_predictions)
    all_similarities = torch.tensor(all_similarities)

    tp = ((all_predictions == 1) & (all_labels == 1)).sum().item()
    tn = ((all_predictions == 0) & (all_labels == 0)).sum().item()
    fp = ((all_predictions == 1) & (all_labels == 0)).sum().item()
    fn = ((all_predictions == 0) & (all_labels == 1)).sum().item()

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # 计算推理时间统计
    avg_inference_time = sum(inference_times) / len(inference_times) if inference_times else 0
    min_inference_time = min(inference_times) if inference_times else 0
    max_inference_time = max(inference_times) if inference_times else 0
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "total": len(image_pairs),
        "total_inference_time": total_inference_time,
        "avg_inference_time": avg_inference_time,
        "min_inference_time": min_inference_time,
        "max_inference_time": max_inference_time,
    }


def main():
    """主函数"""
    # 设置随机种子以确保可复现性
    random.seed(SEED)
    np.random.seed(SEED)

    parser = argparse.ArgumentParser(
        description="在测试集上评估训练好的模型",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(DATA_PROCESSED / "test"),
        help="测试数据目录路径"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(BEST_MODEL_PATH),
        help="训练好的模型checkpoint文件路径"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="评估批次大小"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=SIMILARITY_THRESHOLD,
        help="判断为同一车辆的相似度阈值"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("PlateTruth Model Evaluation")
    print("=" * 60)
    print(f"Test data directory: {args.data_dir}")
    print(f"Model path: {args.model_path}")
    print(f"Threshold: {args.threshold}")
    print("=" * 60)

    # 检查测试集是否存在
    if not Path(args.data_dir).exists():
        print(f"错误: 测试集目录不存在: {args.data_dir}")
        print("请先运行 prepare_data.py 划分数据")
        sys.exit(1)

    # 加载模型
    print("加载模型...")
    try:
        inferencer = load_inferencer(args.model_path, threshold=args.threshold)
    except FileNotFoundError:
        print(f"错误: 模型文件不存在: {args.model_path}")
        print("请先运行 train.py 训练模型")
        sys.exit(1)

    # 获取测试集图片对
    print("准备测试数据...")
    image_pairs = get_all_image_pairs(args.data_dir)
    print(f"测试样本数: {len(image_pairs)} (正样本: {sum(1 for p in image_pairs if p[2] == 1)}, 负样本: {sum(1 for p in image_pairs if p[2] == 0)})")

    # 评估
    print("\n开始评估...")
    metrics = evaluate_inferencer(inferencer, image_pairs, args.batch_size)

    # 输出结果
    print("\n" + "=" * 60)
    print("评估结果")
    print("=" * 60)
    print(f"准确率 (Accuracy):  {metrics['accuracy']:.4f}")
    print(f"精确率 (Precision): {metrics['precision']:.4f}")
    print(f"召回率 (Recall):    {metrics['recall']:.4f}")
    print(f"F1 分数 (F1):       {metrics['f1']:.4f}")
    print("-" * 60)
    print(f"真阳性 (TP): {metrics['tp']}")
    print(f"真阴性 (TN): {metrics['tn']}")
    print(f"假阳性 (FP): {metrics['fp']}")
    print(f"假阴性 (FN): {metrics['fn']}")
    print(f"总样本数:    {metrics['total']}")
    print("-" * 60)
    print("推理时间统计:")
    print(f"  总推理时间:     {metrics['total_inference_time']:.2f} s")
    print(f"  平均推理时间:   {metrics['avg_inference_time']*1000:.2f} ms/样本对")
    print(f"  最快推理时间:   {metrics['min_inference_time']*1000:.2f} ms/样本对")
    print(f"  最慢推理时间:   {metrics['max_inference_time']*1000:.2f} ms/样本对")
    print(f"  吞吐量:         {metrics['total']/metrics['total_inference_time']:.2f} 样本对/秒")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
