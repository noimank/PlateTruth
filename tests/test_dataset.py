"""数据集测试"""
import tempfile
from pathlib import Path
import torch
from PIL import Image

from src.dataset import PlateDataset, SingleImageDataset
from src.transforms import ImageTransforms


def test_image_transforms():
    """测试图像变换"""
    transform = ImageTransforms(augment=False)
    assert transform is not None

    # 创建测试图片
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        img_path = f.name

    img = Image.new("RGB", (640, 480), color="red")
    img.save(img_path)

    try:
        tensor = transform(img)
        assert tensor.shape == (3, 224, 224)
        assert tensor.dtype == torch.float32
        print("test_image_transforms passed")
    finally:
        Path(img_path).unlink()


def test_plate_dataset():
    """测试数据集创建（新目录格式）"""
    # 创建临时数据目录（子目录格式）
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # 创建测试图片（每个车辆一个子目录）
        for plate_id in ["001", "002", "003"]:
            plate_dir = tmpdir / plate_id
            plate_dir.mkdir()

            for j in range(2):
                img = Image.new("RGB", (100, 50), color="blue")
                img.save(plate_dir / f"{j}.jpg")

        dataset = PlateDataset(tmpdir, sample_ratio=1.0, positive_ratio=0.5)
        assert len(dataset) > 0
        print(f"test_plate_dataset passed: {len(dataset)} samples")


def test_single_image_dataset():
    """测试单图片数据集"""
    with tempfile.TemporaryDirectory() as tmpdir:
        img_paths = []
        for i in range(3):
            img = Image.new("RGB", (100, 50), color="green")
            path = f"{tmpdir}/{i}.jpg"
            img.save(path)
            img_paths.append(path)

        dataset = SingleImageDataset(img_paths)
        assert len(dataset) == 3

        tensor, path = dataset[0]
        assert tensor.shape == (3, 224, 224)
        print("test_single_image_dataset passed")


if __name__ == "__main__":
    test_image_transforms()
    test_plate_dataset()
    test_single_image_dataset()
    print("\nAll tests passed!")
