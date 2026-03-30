#!/usr/bin/env python3
"""
OmniVLA 服务器端 API (HuggingFace格式) - Finetuned Cast 版本
提供 HTTP 接口用于接收图像和语言指令，返回轨迹点

模型: omnivla-finetuned-cast + LoRA + omnivla-original action_head

部署方式:
1. 将此文件复制到服务器上的 OmniVLA 目录
2. 运行: python omnivla_api_server_finetuned.py --port 8001

或者使用 uvicorn:
   uvicorn omnivla_api_server_finetuned:app --host 0.0.0.0 --port 8001
"""

import os
import sys
import json
import math
import base64
import time
import argparse
import numpy as np
from typing import Optional, List, Dict, Any
from io import BytesIO
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from PIL import Image as PILImage

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Transformers
from transformers import AutoConfig, AutoProcessor, AutoModelForVision2Seq, AutoImageProcessor

# PEFT for LoRA
try:
    from peft import PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    print("警告: 无法导入 peft 模块，LoRA 将不可用")
    print("请安装: pip install peft")

# OmniVLA imports
try:
    from prismatic.vla.action_tokenizer import ActionTokenizer
    from prismatic.models.projectors import ProprioProjector
    from prismatic.models.action_heads import L1RegressionActionHead_idcat, L1RegressionDistHead
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction_MMNv1
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
    from prismatic.models.backbones.llm.prompting import PurePromptBuilder
    from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
    from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, POSE_DIM
except ImportError:
    print("警告: 无法导入 prismatic 模块")
    print("请在服务器上安装: pip install prismatic")
    ACTION_DIM = 4
    NUM_ACTIONS_CHUNK = 8
    POSE_DIM = 4


# ============== Pydantic 模型定义 ==============

class InferenceRequest(BaseModel):
    """推理请求"""
    image_base64: str
    prompt: str
    uuid: str
    goal_lat: Optional[float] = 0.0
    goal_lon: Optional[float] = 0.0
    goal_compass: Optional[float] = 0.0


class InferenceResponse(BaseModel):
    """推理响应"""
    uuid: str
    waypoints: List[List[float]]
    linear_vel: float
    angular_vel: float
    status: str
    message: Optional[str] = None
    inference_time: Optional[float] = None


class HealthResponse(BaseModel):
    """健康检查响应"""
    ok: bool
    model_loaded: bool
    device: str


# ============== 全局状态 ==============

class OmniVLAState:
    """OmniVLA 模型状态"""
    vla: Optional[nn.Module] = None
    action_head: Optional[nn.Module] = None  # 来自 omnivla-original
    proprio_projector: Optional[nn.Module] = None
    action_tokenizer: Optional[Any] = None
    processor: Optional[Any] = None
    device: torch.device = torch.device("cpu")
    model_loaded: bool = False
    num_patches: int = 0

    metric_waypoint_spacing: float = 0.2
    thres_dist: float = 30.0


state = OmniVLAState()


# ============== 辅助函数 ==============

def clip_angle(angle: float) -> float:
    """限制角度在 [-π, π] 范围内"""
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle


def remove_ddp_in_checkpoint(state_dict: dict) -> dict:
    """移除DDP模型的状态字典前缀"""
    return {k[7:] if k.startswith("module.") else k: v for k, v in state_dict.items()}


def load_checkpoint(module_name: str, path: str, step: int, device: str = "cpu") -> dict:
    """加载checkpoint"""
    checkpoint_names = [f"{module_name}--{step}_checkpoint.pt"]

    name_variants = {
        "proprio_projector": ["proprio_projector"],
        "pose_projector": ["proprio_projector", "pose_projector"],
        "action_head": ["action_head", "dist_head"],
    }

    if module_name in name_variants:
        checkpoint_names = [f"{name}--{step}_checkpoint.pt" for name in name_variants[module_name]]

    for checkpoint_name in checkpoint_names:
        checkpoint_path = os.path.join(path, checkpoint_name)
        if os.path.exists(checkpoint_path):
            print(f"加载 checkpoint: {checkpoint_path}")
            state_dict = torch.load(checkpoint_path, map_location=device)
            return remove_ddp_in_checkpoint(state_dict)

    raise FileNotFoundError(f"找不到 checkpoint for {module_name} in {path}")


def init_module(module_class, module_name: str, vla_path: str, step: int,
                device: torch.device, module_args: dict, to_bf16: bool = False) -> nn.Module:
    """初始化并加载模块"""
    module = module_class(**module_args)
    num_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
    print(f"# {module_name} 可训练参数: {num_params}")

    state_dict = load_checkpoint(module_name, vla_path, step, str(device))
    module.load_state_dict(state_dict)

    if to_bf16:
        module = module.to(torch.bfloat16)
    module = module.to(device)
    return module


def calculate_velocities(dx: float, dy: float, hx: float, hy: float,
                         metric_waypoint_spacing: float = 0.2) -> tuple:
    """PD 控制器计算线速度和角速度"""
    EPS = 1e-8
    DT = 1 / 3

    dx_real = dx * metric_waypoint_spacing
    dy_real = dy * metric_waypoint_spacing

    if np.abs(dx_real) < EPS and np.abs(dy_real) < EPS:
        linear_vel_value = 0
        angular_vel_value = 1.0 * clip_angle(np.arctan2(hy, hx)) / DT
    elif np.abs(dx_real) < EPS:
        linear_vel_value = 0
        angular_vel_value = 1.0 * np.sign(dy_real) * math.pi / (2 * DT)
    else:
        linear_vel_value = dx_real / DT
        angular_vel_value = np.arctan(dy_real / dx_real) / DT

    linear_vel_value = np.clip(linear_vel_value, 0, 0.5)
    angular_vel_value = np.clip(angular_vel_value, -1.0, 1.0)

    maxv, maxw = 0.3, 0.3
    if np.abs(linear_vel_value) <= maxv:
        if np.abs(angular_vel_value) <= maxw:
            pass
        else:
            rd = linear_vel_value / angular_vel_value
            linear_vel_value = maxw * np.sign(linear_vel_value) * np.abs(rd)
            angular_vel_value = maxw * np.sign(angular_vel_value)
    else:
        if np.abs(angular_vel_value) <= 0.001:
            linear_vel_value = maxv * np.sign(linear_vel_value)
            angular_vel_value = 0.0
        else:
            rd = linear_vel_value / angular_vel_value
            if np.abs(rd) >= maxv / maxw:
                linear_vel_value = maxv * np.sign(linear_vel_value)
                angular_vel_value = maxv * np.sign(angular_vel_value) / np.abs(rd)
            else:
                linear_vel_value = maxw * np.sign(linear_vel_value) * np.abs(rd)
                angular_vel_value = maxw * np.sign(angular_vel_value)

    return linear_vel_value, angular_vel_value


# ============== 模型加载 ==============

def load_omnivla_model(vla_path: str, original_path: str, resume_step: int = 210000,
                       original_step: int = 120000, device_str: str = "cuda:0"):
    """
    加载 OmniVLA 模型

    vla_path: omnivla-finetuned-cast 路径
    original_path: omnivla-original 路径 (用于 action_head)
    """
    global state

    state.device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {state.device}")

    vla_path = vla_path.rstrip("/")
    original_path = original_path.rstrip("/")
    print(f"加载 OpenVLA 模型: {vla_path}")
    print(f"使用 action_head 来自: {original_path}")

    try:
        # 加载 processor
        state.processor = AutoProcessor.from_pretrained(vla_path, trust_remote_code=True)

        # 加载 VLA 基础模型
        state.vla = AutoModelForVision2Seq.from_pretrained(
            vla_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )

        # 加载 LoRA adapter
        lora_path = os.path.join(vla_path, "lora_adapter")
        if os.path.exists(lora_path) and PEFT_AVAILABLE:
            print(f"加载 LoRA adapter: {lora_path}")
            state.vla = PeftModel.from_pretrained(state.vla, lora_path)
            print("LoRA adapter 加载成功")

        state.vla = state.vla.to(state.device)
        state.vla.to(dtype=torch.bfloat16)

        # 获取 base_model 并设置输入图像数量
        base_model = state.vla.base_model if hasattr(state.vla, 'base_model') else state.vla

        # 重要：设置输入图像数量为 2 (current + goal)
        num_images_in_input = 2
        if hasattr(base_model, 'vision_backbone'):
            base_model.vision_backbone.set_num_images_in_input(num_images_in_input)
            print(f"设置 num_images_in_input = {num_images_in_input}")

        llm_dim = base_model.llm_dim if hasattr(base_model, 'llm_dim') else 4096

        # 加载 proprio_projector (来自 finetuned-cast)
        state.proprio_projector = init_module(
            ProprioProjector,
            "proprio_projector",
            vla_path,
            resume_step,
            state.device,
            {"llm_dim": llm_dim, "proprio_dim": POSE_DIM},
        )
        state.proprio_projector = state.proprio_projector.to(torch.bfloat16)

        # 加载 action_head (来自 omnivla-original)
        state.action_head = init_module(
            L1RegressionActionHead_idcat,
            "action_head",
            original_path,
            original_step,
            state.device,
            {"input_dim": llm_dim, "hidden_dim": llm_dim, "action_dim": ACTION_DIM},
            to_bf16=True,
        )

        # 计算 patch 数量
        state.num_patches = (
            base_model.vision_backbone.get_num_patches() *
            base_model.vision_backbone.get_num_images_in_input()
        ) + 1

        # 创建 action tokenizer
        state.action_tokenizer = ActionTokenizer(state.processor.tokenizer)

        state.model_loaded = True
        print(f"OmniVLA 模型加载成功!")
        print(f"NUM_PATCHES: {state.num_patches}")
        return True

    except Exception as e:
        print(f"加载模型失败: {e}")
        import traceback
        traceback.print_exc()
        return False


# ============== 数据处理 ==============

def transform_datatype(inst_obj, actions, goal_pose_cos_sin,
                       current_image_PIL, goal_image_PIL,
                       action_tokenizer, processor):
    """转换数据为模型输入格式"""
    IGNORE_INDEX = -100

    current_action = actions[0]
    future_actions = actions[1:]
    future_actions_string = ''.join(action_tokenizer(future_actions))
    current_action_string = action_tokenizer(current_action)
    action_chunk_string = current_action_string + future_actions_string
    action_chunk_len = len(action_chunk_string)

    if inst_obj == "xxxx":
        conversation = [
            {"from": "human", "value": "No language instruction"},
            {"from": "gpt", "value": action_chunk_string},
        ]
    else:
        conversation = [
            {"from": "human", "value": f"What action should the robot take to {inst_obj}?"},
            {"from": "gpt", "value": action_chunk_string},
        ]

    prompt_builder = PurePromptBuilder("openvla")
    for turn in conversation:
        prompt_builder.add_turn(turn["from"], turn["value"])

    input_ids = torch.tensor(
        processor.tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids
    )
    labels = input_ids.clone()
    labels[:-(action_chunk_len + 1)] = IGNORE_INDEX

    pixel_values_current = processor.image_processor.apply_transform(current_image_PIL)
    pixel_values_goal = processor.image_processor.apply_transform(goal_image_PIL)

    return dict(
        pixel_values_current=pixel_values_current,
        pixel_values_goal=pixel_values_goal,
        input_ids=input_ids,
        labels=labels,
        actions=torch.as_tensor(actions),
        goal_pose=goal_pose_cos_sin,
    )


def collator_custom(instances, model_max_length, pad_token_id, padding_side="right"):
    """自定义collator"""
    IGNORE_INDEX = -100
    input_ids = pad_sequence(
        [inst["input_ids"] for inst in instances],
        batch_first=True,
        padding_value=pad_token_id
    )
    labels = pad_sequence(
        [inst["labels"] for inst in instances],
        batch_first=True,
        padding_value=IGNORE_INDEX
    )
    input_ids, labels = input_ids[:, :model_max_length], labels[:, :model_max_length]
    attention_mask = input_ids.ne(pad_token_id)

    pixel_values_current = [inst["pixel_values_current"] for inst in instances]
    pixel_values_goal = [inst["pixel_values_goal"] for inst in instances]
    pixel_values = torch.cat((torch.stack(pixel_values_current), torch.stack(pixel_values_goal)), dim=1)

    actions = torch.stack([torch.from_numpy(np.copy(inst["actions"])) for inst in instances])
    goal_pose = torch.stack([torch.from_numpy(np.copy(inst["goal_pose"])) for inst in instances])

    return dict(
        pixel_values=pixel_values,
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        actions=actions,
        goal_pose=goal_pose,
    )


def decode_image_from_base64(image_base64: str) -> PILImage.Image:
    """从 base64 解码图像"""
    if image_base64.startswith("data:image"):
        image_base64 = image_base64.split(",", 1)[1]
    image_data = base64.b64decode(image_base64)
    image = PILImage.open(BytesIO(image_data))
    return image.convert("RGB")


# ============== 推理逻辑 ==============

def run_inference(
    current_image_pil: PILImage.Image,
    language_prompt: str,
    goal_lat: float = 0.0,
    goal_lon: float = 0.0,
    goal_compass: float = 0.0
) -> tuple:
    """
    运行 OmniVLA 推理
    返回: (waypoints, linear_vel, angular_vel)
    """
    global state

    if not state.model_loaded:
        raise RuntimeError("模型未加载")

    # 创建黑色目标图像
    goal_image_PIL = PILImage.new("RGB", current_image_pil.size, color=(0, 0, 0))

    # 计算目标姿态
    goal_pose_loc_norm = np.array([
        1.0 / state.metric_waypoint_spacing,
        -10.0 / state.metric_waypoint_spacing,
        np.cos(-90.0 / 180.0 * math.pi),
        np.sin(-90.0 / 180.0 * math.pi)
    ])

    # dummy actions
    actions = np.random.rand(8, 4)

    # 准备 batch 数据
    batch_data = transform_datatype(
        language_prompt,
        actions,
        goal_pose_loc_norm,
        current_image_pil,
        goal_image_PIL,
        state.action_tokenizer,
        state.processor
    )

    batch = collator_custom(
        instances=[batch_data],
        model_max_length=state.processor.tokenizer.model_max_length,
        pad_token_id=state.processor.tokenizer.pad_token_id,
        padding_side="right"
    )

    # 任务 ID
    taskid = torch.as_tensor([0], dtype=torch.float32)

    # 获取 base_model
    base_model = state.vla.base_model if hasattr(state.vla, 'base_model') else state.vla

    # 运行前向传播
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        output = state.vla(
            input_ids=batch["input_ids"].to(state.device),
            attention_mask=batch["attention_mask"].to(state.device),
            pixel_values=batch["pixel_values"].to(torch.bfloat16).to(state.device),
            labels=batch["labels"].to(state.device),
            output_hidden_states=True,
            proprio=batch["goal_pose"].to(torch.bfloat16).to(state.device),
            proprio_projector=state.proprio_projector,
            use_film=False,
        )

        # 提取隐藏状态
        last_hidden_states = output.hidden_states[-1]
        text_hidden_states = last_hidden_states[:, state.num_patches:-1]

        ground_truth_token_ids = batch["labels"][:, 1:].to(state.device)
        current_action_mask = get_current_action_mask(ground_truth_token_ids)
        next_actions_mask = get_next_actions_mask(ground_truth_token_ids)

        batch_size = batch["input_ids"].shape[0]
        actions_hidden_states = (
            text_hidden_states[current_action_mask | next_actions_mask]
            .reshape(batch_size, NUM_ACTIONS_CHUNK * ACTION_DIM, -1)
            .to(torch.bfloat16)
        )

        # 使用 action_head 预测动作
        predicted_actions = state.action_head.predict_action(
            actions_hidden_states,
            taskid.to(torch.bfloat16).to(state.device)
        )

    # 提取路径点
    waypoints = predicted_actions.float().cpu().numpy()[0]

    # 计算速度
    waypoint_select = 4
    chosen_waypoint = waypoints[waypoint_select].copy()
    linear_vel, angular_vel = calculate_velocities(
        chosen_waypoint[0], chosen_waypoint[1],
        chosen_waypoint[2], chosen_waypoint[3],
        state.metric_waypoint_spacing
    )

    return waypoints.tolist(), linear_vel, angular_vel


# ============== FastAPI 应用 ==============

app = FastAPI(title="OmniVLA Inference API (Finetuned Cast)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """健康检查"""
    return HealthResponse(
        ok=True,
        model_loaded=state.model_loaded,
        device=str(state.device)
    )


@app.post("/api/inference", response_model=InferenceResponse)
async def inference(request: InferenceRequest):
    """推理接口"""
    start_time = time.time()

    try:
        current_image_pil = decode_image_from_base64(request.image_base64)

        waypoints, linear_vel, angular_vel = run_inference(
            current_image_pil,
            request.prompt,
            request.goal_lat,
            request.goal_lon,
            request.goal_compass
        )

        inference_time = time.time() - start_time

        return InferenceResponse(
            uuid=request.uuid,
            waypoints=waypoints,
            linear_vel=linear_vel,
            angular_vel=angular_vel,
            status="success",
            inference_time=inference_time
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        return InferenceResponse(
            uuid=request.uuid,
            waypoints=[],
            linear_vel=0.0,
            angular_vel=0.0,
            status="error",
            message=str(e)
        )


@app.on_event("startup")
async def startup_event():
    """启动时自动加载模型"""
    vla_path = os.environ.get("OMNIVLA_MODEL_PATH", "/root/autodl-tmp/OmniVLA/omnivla-finetuned-cast")
    original_path = os.environ.get("OMNIVLA_ORIGINAL_PATH", "/root/autodl-tmp/OmniVLA/omnivla-original")
    resume_step = int(os.environ.get("OMNIVLA_RESUME_STEP", "210000"))
    original_step = int(os.environ.get("OMNIVLA_ORIGINAL_STEP", "120000"))
    device = os.environ.get("OMNIVLA_DEVICE", "cuda:0")

    print(f"加载模型: {vla_path}")
    print(f"Action head 来自: {original_path}")
    load_omnivla_model(vla_path, original_path, resume_step, original_step, device)


# ============== 主入口 ==============

def main():
    parser = argparse.ArgumentParser(description="OmniVLA API Server (Finetuned Cast)")
    parser.add_argument("--port", type=int, default=8001, help="服务器端口")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="服务器主机")
    parser.add_argument("--model-path", type=str, default=None, help="Finetuned 模型路径")
    parser.add_argument("--original-path", type=str, default=None, help="Original 模型路径 (action_head)")
    parser.add_argument("--resume-step", type=int, default=210000, help="Finetuned checkpoint step")
    parser.add_argument("--original-step", type=int, default=120000, help="Original checkpoint step")
    parser.add_argument("--device", type=str, default="cuda:0", help="设备")
    args = parser.parse_args()

    if args.model_path:
        os.environ["OMNIVLA_MODEL_PATH"] = args.model_path
    if args.original_path:
        os.environ["OMNIVLA_ORIGINAL_PATH"] = args.original_path
    if args.resume_step:
        os.environ["OMNIVLA_RESUME_STEP"] = str(args.resume_step)
    if args.original_step:
        os.environ["OMNIVLA_ORIGINAL_STEP"] = str(args.original_step)
    if args.device:
        os.environ["OMNIVLA_DEVICE"] = args.device

    print(f"启动 OmniVLA API Server (Finetuned Cast): {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()