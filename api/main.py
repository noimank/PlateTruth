"""FastAPI应用入口 - 使用ONNX推理"""
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse

from .routes import router, set_inferencer
from .schemas import HealthResponse
from src.onnx_inferencer import load_onnx_inferencer, ONNXInferencer

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# 部署在子路径时通过 BASE_URL_PREFIX 环境变量指定前缀（例如 /platetruth）。
# 仅用于前端请求前缀与 OpenAPI 文档，不影响容器内部路由（反代负责剥离前缀）。
BASE_URL_PREFIX = os.getenv("BASE_URL_PREFIX", "").rstrip("/")

# 全局推理器实例
_inferencer: ONNXInferencer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global _inferencer

    # 启动时加载ONNX模型
    model_path = Path(__file__).parent.parent / "models" / "export" / "platetruth.onnx"
    if not model_path.exists():
        model_path = Path("/app/models/platetruth.onnx")

    if model_path.exists():
        logger.info(f"Loading ONNX model from {model_path}")
        try:
            _inferencer = load_onnx_inferencer(
                model_path=str(model_path),
                threshold=0.85,
                device="cpu",
            )
            set_inferencer(_inferencer, 0.85)
            logger.info("ONNX model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load ONNX model: {e}")
            _inferencer = None
    else:
        logger.warning(f"ONNX model not found at {model_path}, API will run without model")
        _inferencer = None

    yield

    # 关闭时清理
    logger.info("Shutting down...")


# 创建FastAPI应用
# root_path 仅影响 OpenAPI 文档/外部 URL 生成，不参与路由匹配
app = FastAPI(
    title="PlateTruth API",
    description="License plate similarity detection system (ONNX)",
    version="1.0.0",
    lifespan=lifespan,
    root_path=BASE_URL_PREFIX,
)

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态文件目录
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# 注册路由
app.include_router(router, prefix="/api/v1")


@app.get("/", response_class=HTMLResponse)
async def root():
    """返回网页界面，并注入 BASE_URL_PREFIX 供前端拼接 API 地址"""
    index_file = static_dir / "index.html"
    if not index_file.exists():
        index_file = Path(__file__).parent.parent / "api" / "static" / "index.html"

    if index_file.exists():
        html = index_file.read_text(encoding="utf-8")
        # 在 <head> 后注入 BASE_URL_PREFIX，前端据此拼接 API 请求地址
        inject = f"\n    <script>window.BASE_URL_PREFIX = {json.dumps(BASE_URL_PREFIX)};</script>"
        return HTMLResponse(content=html.replace("<head>", "<head>" + inject, 1))
    return HTMLResponse(content="index.html not found", status_code=404)


@app.get("/api/health", response_model=HealthResponse)
async def api_health():
    """API健康检查（JSON格式）"""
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
