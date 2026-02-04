"""API路由 - 使用ONNX推理"""
import time
from typing import List, Optional

from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from PIL import Image
import io

from .schemas import (
    HealthResponse,
    ModelInfoResponse,
    CompareResponse,
    BatchCompareResponse,
    ExtractResponse,
)

router = APIRouter()


# 全局变量，由main.py设置
_inferencer = None
_threshold = 0.85


def set_inferencer(inferencer, threshold: float = 0.85):
    """设置推理器实例"""
    global _inferencer, _threshold
    _inferencer = inferencer
    _threshold = threshold


def get_inferencer():
    """获取推理器实例"""
    if _inferencer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return _inferencer


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查"""
    inferencer = get_inferencer()
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_name="PlateTruth-ONNX",
        device=inferencer.device,
    )


@router.get("/model/info", response_model=ModelInfoResponse)
async def model_info():
    """获取模型信息"""
    inferencer = get_inferencer()
    return ModelInfoResponse(
        model_name="PlateTruth-ONNX",
        feature_dim=inferencer.feature_dim,
        threshold=inferencer.threshold,
        device=inferencer.device,
        status="ready",
    )


@router.post("/extract", response_model=ExtractResponse)
async def extract_feature(file: UploadFile = File(...)):
    """提取单张图片特征"""
    inferencer = get_inferencer()
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        start_time = time.time()
        feature = inferencer.extract(image)
        inference_time = (time.time() - start_time) * 1000
        feature_dim = feature.shape[0] if hasattr(feature, 'shape') else len(feature)

        return ExtractResponse(
            feature_dim=feature_dim,
            success=True,
            inference_time_ms=inference_time,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/compare", response_model=CompareResponse)
async def compare_images(
    file1: UploadFile = File(...),
    file2: UploadFile = File(...),
    threshold: Optional[float] = Form(default=None),
):
    """比较两张图片的相似度"""
    inferencer = get_inferencer()
    use_threshold = threshold if threshold is not None else _threshold

    try:
        contents1 = await file1.read()
        contents2 = await file2.read()

        image1 = Image.open(io.BytesIO(contents1)).convert("RGB")
        image2 = Image.open(io.BytesIO(contents2)).convert("RGB")

        start_time = time.time()
        similarity, is_same = inferencer.compare(image1, image2)
        inference_time = (time.time() - start_time) * 1000

        return CompareResponse(
            similarity=similarity,
            is_same_vehicle=is_same,
            threshold=use_threshold,
            inference_time_ms=inference_time,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/batch-compare", response_model=BatchCompareResponse)
async def batch_compare(
    files: List[UploadFile] = File(...),
    threshold: Optional[float] = Form(default=None),
):
    """批量比较多张图片"""
    if len(files) < 2:
        raise HTTPException(status_code=400, detail="At least 2 images required")

    inferencer = get_inferencer()
    use_threshold = threshold if threshold is not None else _threshold

    try:
        images = []
        for file in files:
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert("RGB")
            images.append(image)

        start_time = time.time()
        features = inferencer.extract_batch(images)
        feature_extraction_time = time.time() - start_time

        results = []
        same_count = 0
        n = len(images)
        total_pairs = n * (n - 1) // 2
        avg_time_per_pair = (feature_extraction_time * 1000) / total_pairs if total_pairs > 0 else 0

        for i in range(n):
            for j in range(i + 1, n):
                emb1 = features[i]
                emb2 = features[j]
                similarity, is_same = inferencer.compare_features(emb1, emb2)
                if is_same:
                    same_count += 1
                results.append(CompareResponse(
                    similarity=similarity,
                    is_same_vehicle=is_same,
                    threshold=use_threshold,
                    inference_time_ms=avg_time_per_pair,
                ))

        return BatchCompareResponse(
            results=results,
            total_pairs=len(results),
            same_vehicle_count=same_count,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
