# PlateTruth ONNX 推理服务 Docker 镜像
# 仅包含推理所需的最小依赖，使用 ONNX 模型

FROM python:3.12-slim

# 设置工作目录
WORKDIR /app

# 设置环境变量
# BASE_URL_PREFIX：部署在子路径时设置（例如 /platetruth），用于前端请求前缀与 OpenAPI 文档。
# 反向代理需剥离该前缀后再转发到容器，容器内部始终在 / 提供服务。
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    BASE_URL_PREFIX=""

# 安装系统依赖
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 复制 ONNX 模型
COPY models/export/platetruth.onnx ./models/platetruth.onnx

# 复制源代码
COPY src/ ./src/
COPY api/ ./api/
COPY inference_onnx.py ./

# 确保静态文件存在
RUN ls -la /app/api/static/ || echo "Static files will be copied"

# 安装推理依赖（最小化）
RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    onnxruntime==1.23.2 \
    pillow==12.1.0 \
    fastapi==0.115.0 \
    uvicorn[standard]==0.34.0 \
    pydantic==2.10.6 \
    python-multipart==0.0.21 \
    tqdm==4.67.1

# 暴露端口
EXPOSE 8000

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/api/v1/health', timeout=5)" || exit 1

# 启动 API 服务
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
