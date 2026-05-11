# OmniVLA 推理服务

基于 OmniVLA 模型的机器人导航推理服务，提供 HTTP API 接口用于接收图像和语言指令，返回轨迹路径点和速度控制指令。

## 项目概述

本项目是毕业设计"基于多模态大语言模型的无人车轨迹预测方法"的核心推理模块，部署在云端服务器（vGPU-RTX4080）上，通过网络为边缘端（Jetson AGX Orin）提供推理服务。

### 核心功能

- **多模态推理**：支持语言指令、图像、GPS 位姿等多种输入模态
- **轨迹预测**：生成 8 个未来路径点，每个点包含 (dx, dy, cos θ, sin θ)
- **速度计算**：基于 PD 控制器为 8 个路径点各计算一对 (v, ω)，返回完整速度序列
- **API 服务**：FastAPI 框架提供 RESTful 接口

### 模型架构

```
输入层 → 推理层(OmniVLA) → 优化层 → 控制层
```

- **模型**：OmniVLA-7.5B（基于 OpenVLA-OFT）
- **输出**：8 个路径点 + 线速度/角速度

## 目录结构

```
OmniVLA_Interference/
├── omnivla_api_server.py      # FastAPI 推理服务器
├── inference/
│   ├── run_omnivla.py         # 本地推理脚本
│   ├── run_omnivla_edge.py    # Edge 版本推理
│   └── utils_policy.py        # 策略工具函数
├── prismatic/                 # 模型核心代码
│   ├── models/                # 模型定义
│   │   ├── action_heads.py    # 动作预测头
│   │   ├── projectors.py      # 位姿投影器
│   │   └── backbones/         # 视觉/语言骨干网络
│   ├── vla/
│   │   ├── constants.py       # 关键常量定义
│   │   └── datasets/          # 数据集加载器
│   └── extern/hf/             # HuggingFace 模型接口
├── vla-scripts/
│   ├── train_omnivla.py       # 训练脚本
│   └── train_omnivla_dataset.py  # 数据集训练脚本
├── config_nav/                # 导航配置文件
├── test_api.py                # API 测试脚本
└── pyproject.toml             # 项目依赖配置
```

## 环境配置

### 1. 创建 Conda 环境

```bash
conda create -n omnivla python=3.10 -y
conda activate omnivla
```

### 2. 安装依赖

```bash
# 安装 PyTorch
pip3 install numpy==1.26.4 torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0

# 安装项目
pip install -e .

# 安装 Flash Attention（训练需要）
pip install packaging ninja
pip install "flash-attn==2.5.5" --no-build-isolation
```

### 3. 下载模型权重

```bash
git clone https://huggingface.co/NHirose/omnivla-original
git clone https://huggingface.co/NHirose/omnivla-finetuned-cast
```

## 使用方法

### 启动 API 服务器

```bash
# 方式 1：直接运行
python omnivla_api_server.py --port 8000 --model-path ./omnivla-original --resume-step 120000

# 方式 2：使用 uvicorn
uvicorn omnivla_api_server:app --host 0.0.0.0 --port 8000
```

### API 接口

#### 健康检查

```bash
GET /api/health

Response:
{
  "ok": true,
  "model_loaded": true,
  "device": "cuda:0"
}
```

#### 推理接口

```bash
POST /api/inference

Request:
{
  "image_base64": "<JPEG 图像的 base64 编码>",
  "prompt": "go to the door",
  "uuid": "请求唯一标识",
  "goal_lat": 0.0,
  "goal_lon": 0.0,
  "goal_compass": 0.0
}

Response:
{
  "uuid": "请求唯一标识",
  "waypoints": [[dx, dy, hx, hy], ...],  // 8 个路径点
  "velocities": [[v, w], ...],            // 8 步速度序列 (新增)
  "linear_vel": 0.3,                      // 线速度 (m/s)，兼容旧接口，取第5步
  "angular_vel": 0.1,                     // 角速度 (rad/s)，兼容旧接口，取第5步
  "status": "success",
  "inference_time": 1.5
}
```

### 测试 API

```bash
python test_api.py --server http://localhost:8000 --prompt "go forward"
```

### 本地推理

```bash
python inference/run_omnivla.py
```

## 关键常量

定义在 `prismatic/vla/constants.py`：

| 常量                                  | 值         | 说明                            |
| ------------------------------------- | ---------- | ------------------------------- |
| `NUM_ACTIONS_CHUNK`                 | 8          | 预测路径点数量                  |
| `ACTION_DIM`                        | 4          | 动作维度 (x, y, cos θ, sin θ) |
| `POSE_DIM`                          | 4          | 位姿维度                        |
| `ACTION_PROPRIO_NORMALIZATION_TYPE` | BOUNDS_Q99 | 归一化方式                      |

## 坐标系约定

- **机器人坐标系**：X 轴向前，Y 轴向左
- **路径点归一化**：使用 `metric_waypoint_spacing`（默认 0.1m）进行归一化
- **速度限制**：线速度 [0, 0.5] m/s，角速度 [-1.0, 1.0] rad/s

## 模型检查点

| 检查点                       | resume_step | 说明              |
| ---------------------------- | ----------- | ----------------- |
| `omnivla-original`         | 120000      | 论文版本          |
| `omnivla-original-balance` | 285000      | 平衡 LeLaN 数据集 |
| `omnivla-finetuned-cast`   | 210000      | CAST 微调版本     |

## 依赖项

主要依赖（详见 `pyproject.toml`）：

- Python >= 3.8
- PyTorch 2.2.0
- Transformers（OpenVLA-OFT 分支）
- FastAPI + Uvicorn
- NumPy, PIL, requests

## 部署说明

### 环境变量

```bash
OMNIVLA_MODEL_PATH=/path/to/omnivla-original
OMNIVLA_RESUME_STEP=120000
OMNIVLA_DEVICE=cuda:0
```

## 相关项目

- [OmniVLA_ROS2](../OmniVLA_ROS2/) - ROS2 节点集成
- [OnmiVLA_ROS2_WebFronted](../OnmiVLA_ROS2_WebFronted/) - Web 控制台

## 参考文献

```bibtex
@misc{hirose2025omnivla,
      title={OmniVLA: An Omni-Modal Vision-Language-Action Model for Robot Navigation},
      author={Noriaki Hirose and Catherine Glossop and Dhruv Shah and Sergey Levine},
      year={2025},
      eprint={2509.19480},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2509.19480},
}
```

## 许可证

MIT License
