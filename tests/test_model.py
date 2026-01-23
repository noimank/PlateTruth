"""模型测试"""
import torch

from src.model import PlateEncoder, ContrastiveLoss, cosine_similarity


def test_plate_encoder():
    """测试特征编码器"""
    model = PlateEncoder(model_name="resnet34", feature_dim=512, pretrained=False)

    # 测试前向传播
    x = torch.randn(2, 3, 224, 224)
    features = model(x)

    assert features.shape == (2, 512)
    assert torch.allclose(features.norm(dim=1), torch.ones(2), atol=1e-5)
    print("test_plate_encoder passed")


def test_contrastive_loss():
    """测试对比损失"""
    loss_fn = ContrastiveLoss(margin=0.5)

    emb1 = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    emb2 = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    labels = torch.tensor([1, 0])

    loss = loss_fn(emb1, emb2, labels)
    assert loss >= 0
    print(f"test_contrastive_loss passed: loss={loss.item():.4f}")


def test_cosine_similarity():
    """测试余弦相似度"""
    f1 = torch.tensor([[1.0, 0.0]])
    f2 = torch.tensor([[1.0, 0.0]])
    f3 = torch.tensor([[-1.0, 0.0]])

    sim_same = cosine_similarity(f1, f2)
    sim_diff = cosine_similarity(f1, f3)

    assert abs(sim_same.item() - 1.0) < 1e-5
    assert abs(sim_diff.item() - (-1.0)) < 1e-5
    print("test_cosine_similarity passed")


def test_different_resnet_sizes():
    """测试不同ResNet模型"""
    for model_name in ["resnet18", "resnet34"]:
        model = PlateEncoder(model_name=model_name, pretrained=False)
        model.eval()  # 设置为eval模式避免batchnorm问题
        x = torch.randn(2, 3, 224, 224)  # batch=2 避免batchnorm问题
        features = model(x)
        assert features.shape[1] == 512
        print(f"test_different_resnet_sizes passed: {model_name}")


if __name__ == "__main__":
    test_plate_encoder()
    test_contrastive_loss()
    test_cosine_similarity()
    test_different_resnet_sizes()
    print("\nAll tests passed!")
