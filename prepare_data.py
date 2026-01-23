"""数据准备脚本"""
import argparse
import shutil
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

# 添加src目录到路径
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.config import DATA_RAW, DATA_PROCESSED


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="准备数据集，划分训练/验证/测试集",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=str(DATA_RAW),
        help="原始数据目录路径（包含按车牌ID分组的子文件夹）"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DATA_PROCESSED),
        help="输出目录路径"
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="训练集比例 (0-1)"
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="验证集比例 (0-1)"
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="测试集比例 (0-1)"
    )
    return parser.parse_args()


def organize_dataset(
    raw_dir: str = str(DATA_RAW),
    output_dir: str = str(DATA_PROCESSED),
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
):
    """组织数据集，划分训练/验证/测试集

    目录结构:
        raw_dir/
            plate_id_001/
                img1.jpg
                img2.jpg
            plate_id_002/
                img3.jpg

    Args:
        raw_dir: 原始数据目录（包含按车辆ID分组的子文件夹）
        output_dir: 输出目录
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
    """
    raw_path = Path(raw_dir)
    output_path = Path(output_dir)

    # 按车辆ID分组（直接遍历子文件夹）
    plate_groups = {}
    for plate_dir in raw_path.iterdir():
        if plate_dir.is_dir():
            plate_id = plate_dir.name
            images = [
                img_path for img_path in plate_dir.iterdir()
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
            ]
            if images:
                plate_groups[plate_id] = images

    print(f"Found {len(plate_groups)} unique plates")

    # 划分车辆ID
    plate_ids = list(plate_groups.keys())
    train_ids, temp_ids = train_test_split(plate_ids, train_size=train_ratio)
    val_ids, test_ids = train_test_split(
        temp_ids,
        train_size=val_ratio / (val_ratio + test_ratio),
    )

    print(f"Train: {len(train_ids)}, Val: {len(val_ids)}, Test: {len(test_ids)}")

    # 创建目录
    for split in ["train", "val", "test"]:
        (output_path / split).mkdir(parents=True, exist_ok=True)

    # 复制文件（保持子目录结构）
    def copy_images(ids, split):
        dest_dir = output_path / split
        count = 0
        for plate_id in tqdm(ids, desc=f"Copying {split}"):
            plate_dest_dir = dest_dir / plate_id
            plate_dest_dir.mkdir(parents=True, exist_ok=True)
            for img_path in plate_groups[plate_id]:
                dest_path = plate_dest_dir / img_path.name
                if not dest_path.exists():
                    shutil.copy2(img_path.absolute(), dest_path)
                count += 1
        return count

    train_count = copy_images(train_ids, "train")
    val_count = copy_images(val_ids, "val")
    test_count = copy_images(test_ids, "test")

    print(f"\nDataset organized:")
    print(f"  Train: {train_count} images")
    print(f"  Val: {val_count} images")
    print(f"  Test: {test_count} images")

    # 保存划分信息
    split_info = {
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
    }
    split_info_path = output_path / "split_info.json"
    import json
    with open(split_info_path, "w") as f:
        json.dump(split_info, f, indent=2)
    print(f"\nSplit info saved to {split_info_path}")


if __name__ == "__main__":
    args = parse_args()
    organize_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
