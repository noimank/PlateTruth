"""推理模块测试"""
import tempfile
from pathlib import Path
from PIL import Image
import torch

from src.inferencer import Inferencer
from src.model import PlateEncoder


def create_test_image(color="red", size=(224, 224)):
    """创建测试图片"""
    img = Image.new("RGB", size, color=color)
    return img


def test_inferencer_init():
    """测试推理器初始化"""
    model = PlateEncoder(model_name="resnet34", pretrained=False)
    device = torch.device("cpu")

    inferencer = Inferencer(model=model, device=device, threshold=0.7)
    assert inferencer.threshold == 0.7
    print("test_inferencer_init passed")


def test_extract_feature():
    """测试特征提取"""
    model = PlateEncoder(model_name="resnet34", pretrained=False)
    inferencer = Inferencer(model=model, device=torch.device("cpu"))

    img = create_test_image("blue")
    feature = inferencer.extract(img)

    assert feature.shape == (512,)
    assert torch.allclose(feature.norm(), torch.tensor(1.0), atol=1e-5)
    print("test_extract_feature passed")


def test_compare_images():
    """测试图片比较"""
    model = PlateEncoder(model_name="resnet34", pretrained=False)
    inferencer = Inferencer(model=model, device=torch.device("cpu"))

    img1 = create_test_image("blue")
    img2 = create_test_image("blue")
    img3 = create_test_image("green")

    # 相同图片应该高度相似
    sim1, same1 = inferencer.compare(img1, img2)
    assert 0 <= sim1 <= 1.0001  # 允许浮点误差
    assert isinstance(same1, bool)

    # 不同颜色图片应该有差异
    sim2, same2 = inferencer.compare(img1, img3)
    assert 0 <= sim2 <= 1

    print(f"test_compare_images passed: same={sim1:.4f}, diff={sim2:.4f}")


def test_extract_batch():
    """测试批量特征提取"""
    model = PlateEncoder(model_name="resnet34", pretrained=False)
    inferencer = Inferencer(model=model, device=torch.device("cpu"))

    images = [create_test_image("red"), create_test_image("blue"), create_test_image("green")]
    features = inferencer.extract_batch(images)

    assert features.shape == (3, 512)
    print("test_extract_batch passed")


def test_find_similar():
    """测试相似图片查找"""
    model = PlateEncoder(model_name="resnet34", pretrained=False)
    inferencer = Inferencer(model=model, device=torch.device("cpu"))

    query = create_test_image("blue")
    gallery = [create_test_image("blue"), create_test_image("red"), create_test_image("green")]

    results = inferencer.find_similar(query, gallery, top_k=2)

    assert len(results) == 2
    assert results[0]["similarity"] >= results[1]["similarity"]
    print("test_find_similar passed")


if __name__ == "__main__":
    test_inferencer_init()
    test_extract_feature()
    test_compare_images()
    test_extract_batch()
    test_find_similar()
    print("\nAll tests passed!")
