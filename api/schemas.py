"""Pydantic模型定义"""
from typing import List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    model_loaded: bool
    model_name: Optional[str] = None
    device: Optional[str] = None


class ModelInfoResponse(BaseModel):
    """模型信息响应"""
    model_name: str
    feature_dim: int
    threshold: float
    device: str
    status: str


class CompareRequest(BaseModel):
    """图片比较请求"""
    threshold: Optional[float] = Field(default=None, ge=0, le=1, description="相似度阈值")


class CompareResponse(BaseModel):
    """图片比较响应"""
    similarity: float = Field(..., description="余弦相似度")
    is_same_vehicle: bool = Field(..., description="是否为同一车辆")
    threshold: float = Field(..., description="使用的阈值")
    inference_time_ms: Optional[float] = Field(default=None, description="推理时间（毫秒）")


class BatchCompareRequest(BaseModel):
    """批量比较请求"""
    threshold: Optional[float] = Field(default=None, ge=0, le=1, description="相似度阈值")


class BatchCompareItem(BaseModel):
    """批量比较项"""
    id: Optional[str] = None
    image1_idx: int = Field(..., description="第一张图片索引")
    image2_idx: int = Field(..., description="第二张图片索引")


class BatchCompareResponse(BaseModel):
    """批量比较响应"""
    results: List[CompareResponse]
    total_pairs: int
    same_vehicle_count: int


class ExtractResponse(BaseModel):
    """特征提取响应"""
    feature_dim: int
    success: bool
    error: Optional[str] = None
    inference_time_ms: Optional[float] = Field(default=None, description="推理时间（毫秒）")


class ErrorResponse(BaseModel):
    """错误响应"""
    error: str
    detail: Optional[str] = None
