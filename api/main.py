"""FastAPI应用入口"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routes import router, set_inferencer
from .schemas import HealthResponse
from src.config import BEST_MODEL_PATH, SIMILARITY_THRESHOLD, DEVICE
from src.inferencer import load_inferencer, Inferencer

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# 全局推理器实例
_inferencer: Inferencer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global _inferencer

    # 启动时加载模型
    model_path = BEST_MODEL_PATH
    if Path(model_path).exists():
        logger.info(f"Loading model from {model_path}")
        try:
            import torch
            device = torch.device(DEVICE)
            _inferencer = load_inferencer(
                model_path=model_path,
                device=device,
                threshold=SIMILARITY_THRESHOLD,
            )
            # 同步到 routes 模块
            set_inferencer(_inferencer, SIMILARITY_THRESHOLD)
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            _inferencer = None
    else:
        logger.warning(f"Model not found at {model_path}, API will run without model")
        _inferencer = None

    yield

    # 关闭时清理
    logger.info("Shutting down...")


# 创建FastAPI应用
app = FastAPI(
    title="PlateTruth API",
    description="License plate similarity detection system",
    version="1.0.0",
    lifespan=lifespan,
)

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(router, prefix="/api/v1")


@app.get("/", response_model=HealthResponse)
async def root():
    """根路径健康检查"""
    return HealthResponse(
        status="healthy" if _inferencer else "running_without_model",
        model_loaded=_inferencer is not None,
    )


def create_app() -> FastAPI:
    """创建应用实例"""
    return app


def main():
    """启动服务"""
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )


if __name__ == "__main__":
    main()
