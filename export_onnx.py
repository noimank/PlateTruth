"""ONNX模型导出脚本

将训练好的PyTorch模型导出为ONNX格式，支持后续使用ONNX Runtime进行推理。

使用方法:
    python export_onnx.py --model-path models/best_model.pth --output models/export/platetruth.onnx

可选参数:
    --model-path     模型checkpoint文件路径 (默认: models/best_model.pth)
    --output         输出ONNX文件路径
    --input-shape    输入形状，格式: N,C,H,W (默认: 1,3,224,224)
    --opset-version  ONNX opset版本 (默认: 11)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import torch

from src.model import load_model, PlateEncoder
from src.config import EXPORT_DIR, MODEL_NAME, FEATURE_DIM


def export_onnx(
    model: PlateEncoder,
    output_path: str,
    input_shape: tuple = (1, 3, 224, 224),
    opset_version: int = 11,
):
    """导出模型为ONNX格式

    Args:
        model: PyTorch模型
        output_path: 输出文件路径
        input_shape: 输入形状
        opset_version: ONNX opset版本
    """
    model.eval()

    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.randn(input_shape)

    print(f"输入形状: {input_shape}")
    print(f"导出到: {output_path}")
    print(f"OpSet版本: {opset_version}")

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=opset_version,
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
        do_constant_folding=True,
    )
    print(f"[OK] ONNX模型已导出")


def get_model_size_info(model_path: str) -> dict:
    """获取模型文件大小信息"""
    model_file = Path(model_path)
    if not model_file.exists():
        return {}

    size_bytes = model_file.stat().st_size
    size_mb = size_bytes / (1024 * 1024)

    return {
        "path": str(model_file),
        "bytes": size_bytes,
        "mb": round(size_mb, 2),
    }


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="将PyTorch模型导出为ONNX格式",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model-path", type=str, default="models/best_model.pth", help="PyTorch模型路径")
    parser.add_argument("--output", type=str, default=None, help="输出ONNX文件路径")
    parser.add_argument("--input-shape", type=str, default="1,3,224,224", help="输入形状 N,C,H,W")
    parser.add_argument("--opset-version", type=int, default=11, help="ONNX opset版本")

    args = parser.parse_args()

    try:
        input_shape = tuple(map(int, args.input_shape.split(",")))
        if len(input_shape) != 4:
            raise ValueError("输入形状必须是4个整数: N,C,H,W")
    except ValueError as e:
        print(f"[!] 无效的输入形状: {e}")
        sys.exit(1)

    if not Path(args.model_path).exists():
        print(f"[!] 模型文件不存在: {args.model_path}")
        sys.exit(1)

    if args.output is None:
        model_name = Path(args.model_path).stem
        if model_name in ["best_model", "checkpoint"]:
            model_name = "platetruth"
        args.output = str(Path(EXPORT_DIR) / f"{model_name}.onnx")

    print("加载PyTorch模型...")
    try:
        model = load_model(args.model_path)
        print(f"    模型架构: {MODEL_NAME}")
        print(f"    特征维度: {FEATURE_DIM}")

        pytorch_info = get_model_size_info(args.model_path)
        if pytorch_info:
            print(f"    PyTorch模型大小: {pytorch_info['mb']:.2f} MB")
    except Exception as e:
        print(f"[!] 加载模型失败: {e}")
        sys.exit(1)

    print("\n导出ONNX模型...")
    export_onnx(model, args.output, input_shape, args.opset_version)

    onnx_info = get_model_size_info(args.output)
    if onnx_info:
        print(f"\nONNX模型大小: {onnx_info['mb']:.2f} MB")

    print("\n" + "=" * 50)
    print("推荐推理命令:")
    print(f"  python inference_onnx.py {args.output} <image1> <image2>")
    print("=" * 50)

    return 0


if __name__ == "__main__":
    sys.exit(main())
