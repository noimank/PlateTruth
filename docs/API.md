# PlateTruth API 接口文档

## 概述

PlateTruth 是一个车牌/克隆车辆检测系统，通过对比车辆图片的余弦相似度来判断是否为同一车辆（同一车牌）。

- **Base URL**: `http://localhost:8000`
- **API版本**: v1
- **Content-Type**: `multipart/form-data` (图片上传) / `application/json`

---

## 认证

当前版本无需认证，所有接口均可公开访问。

---

## 通用说明

### 响应格式

所有接口返回 JSON 格式数据。

### 状态码

| 状态码 | 说明 |
|--------|------|
| 200 | 请求成功 |
| 400 | 请求参数错误 |
| 503 | 服务不可用（模型未加载） |

### 相似度判断规则

- **相似度 (similarity)**: 0.0 ~ 1.0
- **阈值 (threshold)**: 默认 0.85，可在请求中自定义
- **判断结果**: `similarity >= threshold` → 同一车辆 (`is_same_vehicle: true`)

---

## 接口列表

### 1. 健康检查

获取服务健康状态。

**请求**

```http
GET /api/v1/health
```

**响应 (200 OK)**

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "PlateTruth-ONNX",
  "device": "cpu"
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| status | string | 服务状态: `healthy` / `unhealthy` |
| model_loaded | boolean | 模型是否已加载 |
| model_name | string | 模型名称 |
| device | string | 推理设备: `cpu` / `cuda` |

---

### 2. 模型信息

获取当前加载模型的配置信息。

**请求**

```http
GET /api/v1/model/info
```

**响应 (200 OK)**

```json
{
  "model_name": "PlateTruth-ONNX",
  "feature_dim": 512,
  "threshold": 0.85,
  "device": "cpu",
  "status": "ready"
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| model_name | string | 模型名称 |
| feature_dim | int | 特征向量维度 |
| threshold | float | 默认相似度阈值 |
| device | string | 推理设备 |
| status | string | 模型状态: `ready` |

---

### 3. 特征提取

从单张图片中提取 512 维特征向量。

**请求**

```http
POST /api/v1/extract
Content-Type: multipart/form-data

file: [图片文件]
```

| 参数 | 类型 | 位置 | 必填 | 说明 |
|------|------|------|------|------|
| file | File | form-data | 是 | 支持 JPG, PNG, BMP 等格式 |

**请求示例 (cURL)**

```bash
curl -X POST http://localhost:8000/api/v1/extract \
  -F "file=@/path/to/image.jpg"
```

**响应 (200 OK)**

```json
{
  "feature_dim": 512,
  "success": true,
  "inference_time_ms": 45.32
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| feature_dim | int | 特征向量维度 |
| success | boolean | 是否成功 |
| inference_time_ms | float | 推理耗时（毫秒） |

**错误响应 (400 Bad Request)**

```json
{
  "detail": "Invalid image format or corrupted file"
}
```

---

### 4. 图片对比

对比两张图片的相似度，判断是否为同一车辆。

**请求**

```http
POST /api/v1/compare
Content-Type: multipart/form-data

file1: [第一张图片]
file2: [第二张图片]
threshold: [可选，相似度阈值 0.0-1.0]
```

| 参数 | 类型 | 位置 | 必填 | 说明 |
|------|------|------|------|------|
| file1 | File | form-data | 是 | 第一张图片 |
| file2 | File | form-data | 是 | 第二张图片 |
| threshold | number | form-data | 否 | 自定义阈值 (0.0-1.0)，默认 0.85 |

**请求示例 (cURL)**

```bash
curl -X POST http://localhost:8000/api/v1/compare \
  -F "file1=@image1.jpg" \
  -F "file2=@image2.jpg" \
  -F "threshold=0.85"
```

**响应 (200 OK)**

```json
{
  "similarity": 0.92,
  "is_same_vehicle": true,
  "threshold": 0.85,
  "inference_time_ms": 52.18
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| similarity | float | 余弦相似度 (0.0-1.0) |
| is_same_vehicle | boolean | 是否为同一车辆 |
| threshold | float | 使用的判断阈值 |
| inference_time_ms | float | 推理耗时（毫秒） |

---

### 5. 批量对比

比较多张图片，返回所有两两组合的对比结果。

**请求**

```http
POST /api/v1/batch-compare
Content-Type: multipart/form-data

files: [图片文件列表，至少2张]
threshold: [可选，相似度阈值 0.0-1.0]
```

| 参数 | 类型 | 位置 | 必填 | 说明 |
|------|------|------|------|------|
| files | List[File] | form-data | 是 | 图片列表（至少2张） |
| threshold | number | form-data | 否 | 自定义阈值 (0.0-1.0)，默认 0.85 |

**请求示例 (cURL)**

```bash
curl -X POST http://localhost:8000/api/v1/batch-compare \
  -F "files=@image1.jpg" \
  -F "files=@image2.jpg" \
  -F "files=@image3.jpg"
```

**响应 (200 OK)**

```json
{
  "results": [
    {
      "similarity": 0.92,
      "is_same_vehicle": true,
      "threshold": 0.85,
      "inference_time_ms": 45.0
    },
    {
      "similarity": 0.35,
      "is_same_vehicle": false,
      "threshold": 0.85,
      "inference_time_ms": 45.0
    },
    {
      "similarity": 0.78,
      "is_same_vehicle": false,
      "threshold": 0.85,
      "inference_time_ms": 45.0
    }
  ],
  "total_pairs": 3,
  "same_vehicle_count": 1
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| results | Array | 所有两两对比结果 |
| results[].similarity | float | 余弦相似度 |
| results[].is_same_vehicle | boolean | 是否为同一车辆 |
| results[].threshold | float | 使用的阈值 |
| results[].inference_time_ms | float | 单对推理耗时 |
| total_pairs | int | 总对比对数 (n*(n-1)/2) |
| same_vehicle_count | int | 判断为同一车辆的对数 |

**错误响应 (400 Bad Request)**

```json
{
  "detail": "At least 2 images required"
}
```

---

## 前端集成示例

### JavaScript (Fetch API)

```javascript
const API_BASE = 'http://localhost:8000/api/v1';

// 健康检查
async function healthCheck() {
  const res = await fetch(`${API_BASE}/health`);
  return res.json();
}

// 图片对比
async function compareImages(file1, file2, threshold = 0.85) {
  const formData = new FormData();
  formData.append('file1', file1);
  formData.append('file2', file2);
  if (threshold !== 0.85) {
    formData.append('threshold', threshold);
  }

  const res = await fetch(`${API_BASE}/compare`, {
    method: 'POST',
    body: formData,
  });
  return res.json();
}

// 批量对比
async function batchCompare(files, threshold = 0.85) {
  const formData = new FormData();
  files.forEach((file, i) => {
    formData.append('files', file);
  });
  if (threshold !== 0.85) {
    formData.append('threshold', threshold);
  }

  const res = await fetch(`${API_BASE}/batch-compare`, {
    method: 'POST',
    body: formData,
  });
  return res.json();
}
```

### 错误处理

```javascript
try {
  const result = await compareImages(file1, file2);
  if (result.is_same_vehicle) {
    console.log('同一车辆，相似度:', result.similarity);
  } else {
    console.log('不同车辆，相似度:', result.similarity);
  }
} catch (error) {
  console.error('请求失败:', error.detail);
}
```

---

## 注意事项

1. **图片要求**: 建议使用清晰的车辆图片，尺寸不小于 224x224
2. **性能**: 首次请求可能因模型加载较慢，后续请求会更快
3. **阈值调整**: 根据实际场景调整阈值，阈值越低越敏感（更多误判），阈值越高越严格（更多漏判）
4. **设备**: 默认使用 CPU 推理，如需 GPU 需配置环境
