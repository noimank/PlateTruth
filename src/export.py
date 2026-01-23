"""模型导出模块"""
import torch
import torch.nn as nn
from pathlib import Path

from .model import PlateEncoder
from .config import EXPORT_DIR


def export_onnx(
    model: nn.Module,
    output_path: str,
    input_shape: tuple = (1, 3, 224, 224),
    opset_version: int = 11,
    simplify: bool = True,
):
    """导出模型为ONNX格式

    Args:
        model: PyTorch模型
        output_path: 输出文件路径
        input_shape: 输入形状
        opset_version: ONNX opset版本
        simplify: 是否简化模型
    """
    model.eval()

    # 创建示例输入
    dummy_input = torch.randn(input_shape)

    # 导出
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
    )
    print(f"Exported model to {output_path}")

    # 简化模型（如果需要）
    if simplify:
        try:
            import onnx
            from onnxsim import simplify

            onnx_model = onnx.load(output_path)
            simplified_model, check = simplify(onnx_model)
            if check:
                simplified_path = output_path.replace(".onnx", "_simplified.onnx")
                onnx.save(simplified_model, simplified_path)
                print(f"Simplified model saved to {simplified_path}")
        except ImportError:
            print("onnxsim not installed, skipping simplification")


def export_torchscript(
    model: nn.Module,
    output_path: str,
    input_shape: tuple = (1, 3, 224, 224),
):
    """导出模型为TorchScript格式

    Args:
        model: PyTorch模型
        output_path: 输出文件路径
        input_shape: 输入形状
    """
    model.eval()

    # 追踪模式
    dummy_input = torch.randn(input_shape)
    traced_script = torch.jit.trace(model, dummy_input)
    traced_script.save(output_path)
    print(f"Exported TorchScript model to {output_path}")


def export_all(
    model: PlateEncoder,
    model_name: str = "platetruth",
    input_shape: tuple = (1, 3, 224, 224),
):
    """导出所有格式的模型

    Args:
        model: PyTorch模型
        model_name: 模型名称
        input_shape: 输入形状
    """
    output_dir = Path(EXPORT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 导出ONNX
    onnx_path = str(output_dir / f"{model_name}.onnx")
    export_onnx(model, onnx_path, input_shape)

    # 导出TorchScript
    ts_path = str(output_dir / f"{model_name}.pt")
    export_torchscript(model, ts_path, input_shape)

    return {
        "onnx": onnx_path,
        "torchscript": ts_path,
    }


def get_model_size(model: nn.Module) -> dict:
    """获取模型大小信息

    Args:
        model: PyTorch模型

    Returns:
        模型大小信息字典
    """
    param_size = 0
    buffer_size = 0

    for param in model.parameters():
        param_size += param.numel() * param.element_size()

    for buffer in model.buffers():
        buffer_size += buffer.numel() * buffer.element_size()

    size_dict = {
        "parameters_bytes": param_size,
        "buffers_bytes": buffer_size,
        "total_bytes": param_size + buffer_size,
        "parameters_mb": param_size / 1024**2,
        "buffers_mb": buffer_size / 1024**2,
        "total_mb": (param_size + buffer_size) / 1024**2,
    }

    return size_dict
