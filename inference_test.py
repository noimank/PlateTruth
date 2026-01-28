"""车牌图片相似度推理测试脚本"""
import argparse
import sys
import time
from pathlib import Path

# 添加src目录到路径
sys.path.insert(0, str(Path(__file__).parent / "src"))

from PIL import Image
from src.inferencer import load_inferencer
from src.config import BEST_MODEL_PATH, SIMILARITY_THRESHOLD


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="比较两张车牌图片的相似度，判断是否为同一车辆",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "image1",
        type=str,
        help="第一张图片的路径"
    )
    parser.add_argument(
        "image2",
        type=str,
        help="第二张图片的路径"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(BEST_MODEL_PATH),
        help="模型checkpoint文件路径"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=SIMILARITY_THRESHOLD,
        help="相似度阈值，超过此值认为是同一车辆"
    )
    args = parser.parse_args()

    image1_path = args.image1
    image2_path = args.image2

    # 检查文件是否存在
    if not Path(image1_path).exists():
        print(f"错误: 图片1不存在: {image1_path}")
        sys.exit(1)
    if not Path(image2_path).exists():
        print(f"错误: 图片2不存在: {image2_path}")
        sys.exit(1)

    # 加载推理器
    print("加载模型...")
    try:
        inferencer = load_inferencer(args.model_path, threshold=args.threshold)
    except FileNotFoundError:
        print(f"错误: 模型文件不存在: {BEST_MODEL_PATH}")
        print("请先运行 train.py 训练模型")
        sys.exit(1)

    # 加载图片
    print(f"加载图片: {image1_path}")
    img1 = Image.open(image1_path).convert("RGB")

    print(f"加载图片: {image2_path}")
    img2 = Image.open(image2_path).convert("RGB")

    # 比较图片
    print("\n正在进行相似度比较...")
    start_time = time.time()
    similarity, is_same = inferencer.compare(img1, img2)
    inference_time = time.time() - start_time

    # 输出结果
    print("\n" + "=" * 50)
    print("推理结果")
    print("=" * 50)
    print(f"图片1: {image1_path}")
    print(f"图片2: {image2_path}")
    print(f"相似度: {similarity:.4f}")
    print(f"阈值: {SIMILARITY_THRESHOLD}")
    print(f"是否为同一车辆: {'是' if is_same else '否'}")
    print(f"推理时间: {inference_time*1000:.2f} ms")
    print("=" * 50)

    return 0 if is_same else 1


if __name__ == "__main__":
    sys.exit(main())
