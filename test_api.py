#!/usr/bin/env python3
"""
OmniVLA API 测试脚本
用于测试服务器端 API 的连通性和功能
"""

import argparse
import base64
import json
import time
import requests
from PIL import Image
import io
import numpy as np


def create_test_image(width=320, height=240):
    """创建一个测试图像"""
    # 创建一个带有一些特征的图像
    img_array = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    img = Image.fromarray(img_array)
    return img


def image_to_base64(img: Image.Image):
    """将图像转换为 base64"""
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=75)
    img_bytes = buffer.getvalue()
    return base64.b64encode(img_bytes).decode("utf-8")


def test_health(server_url: str):
    """测试健康检查接口"""
    url = f"{server_url}/api/health"
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            print(f"[OK] 健康检查成功")
            print(f"     模型已加载: {data.get('model_loaded', False)}")
            print(f"     设备: {data.get('device', 'unknown')}")
            return True
        else:
            print(f"[FAIL] 健康检查失败: {response.status_code}")
            return False
    except Exception as e:
        print(f"[ERROR] 健康检查异常: {e}")
        return False


def test_inference(server_url: str, image_base64: str, prompt: str):
    """测试推理接口"""
    url = f"{server_url}/api/inference"
    uuid = str(time.time_ns() / 1e9)

    payload = {
        "image_base64": image_base64,
        "prompt": prompt,
        "uuid": uuid,
        "goal_lat": 0.0,
        "goal_lon": 0.0,
        "goal_compass": 0.0
    }

    try:
        start_time = time.time()
        response = requests.post(url, json=payload, timeout=30)
        elapsed = time.time() - start_time

        if response.status_code == 200:
            data = response.json()
            status = data.get("status", "unknown")

            if status == "success":
                waypoints = data.get("waypoints", [])
                linear_vel = data.get("linear_vel", 0)
                angular_vel = data.get("angular_vel", 0)
                inference_time = data.get("inference_time", 0)

                print(f"[OK] 推理成功")
                print(f"     UUID: {uuid}")
                print(f"     路径点数量: {len(waypoints)}")
                print(f"     线速度: {linear_vel:.3f} m/s")
                print(f"     角速度: {angular_vel:.3f} rad/s")
                print(f"     推理耗时: {inference_time:.3f}s (网络+总: {elapsed:.3f}s)")

                if waypoints:
                    print(f"     路径点:")
                    for i, wp in enumerate(waypoints[:4]):  # 只显示前4个
                        print(f"       [{i}]: dx={wp[0]:.3f}, dy={wp[1]:.3f}")

                return True
            else:
                print(f"[FAIL] 推理失败: {data.get('message', 'unknown error')}")
                return False
        else:
            print(f"[FAIL] 推理请求失败: {response.status_code}")
            print(f"       {response.text}")
            return False

    except Exception as e:
        print(f"[ERROR] 推理异常: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="测试 OmniVLA API")
    parser.add_argument("--server", type=str, default="http://localhost:8000",
                        help="服务器地址，如 http://connect.cqa1.seetacloud.com:8000")
    parser.add_argument("--prompt", type=str, default="go forward",
                        help="测试指令")
    parser.add_argument("--image", type=str, default=None,
                        help="测试图像路径（可选，不指定则使用随机图像）")
    args = parser.parse_args()

    print(f"测试服务器: {args.server}")
    print("-" * 50)

    # 创建测试图像
    if args.image:
        try:
            img = Image.open(args.image)
            print(f"使用图像: {args.image}")
        except Exception as e:
            print(f"[WARN] 无法加载图像 {args.image}: {e}")
            img = create_test_image()
            print(f"使用随机测试图像")
    else:
        img = create_test_image()
        print(f"使用随机测试图像 ({img.size})")

    image_base64 = image_to_base64(img)

    # 测试健康检查
    print("\n1. 健康检查测试:")
    health_ok = test_health(args.server)

    if not health_ok:
        print("\n服务器不可用，请检查网络连接和服务器状态")
        return

    # 测试推理
    print("\n2. 推理测试:")
    print(f"   指令: '{args.prompt}'")
    inference_ok = test_inference(args.server, image_base64, args.prompt)

    # 总结
    print("\n" + "-" * 50)
    print("测试总结:")
    print(f"  健康检查: {'✓' if health_ok else '✗'}")
    print(f"  推理测试: {'✓' if inference_ok else '✗'}")


if __name__ == "__main__":
    main()