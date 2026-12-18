"""
VLM API 连通性测试（智谱 GLM）

用法：
  set ZHIPU_KEY=你的key        （Windows cmd）
  $env:ZHIPU_KEY="你的key"     （PowerShell）
  python vlm_api_test.py

这个脚本做两件事：
  ① 纯文本调用（glm-4-flash）
  ② 多模态调用（glm-4v-flash + 一张图）
"""
import base64
import json
import os
import sys
from pathlib import Path

import requests

BASE = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
KEY = os.environ.get("ZHIPU_KEY", "").strip()

if not KEY:
    print("❌ 没有设置 ZHIPU_KEY 环境变量")
    print('  PowerShell: $env:ZHIPU_KEY="你的key"')
    sys.exit(1)

HEADERS = {
    "Authorization": f"Bearer {KEY}",
    "Content-Type": "application/json",
}


def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def call(model, messages, timeout=90):
    body = {"model": model, "messages": messages}
    r = requests.post(BASE, headers=HEADERS, json=body, timeout=timeout)
    print(f"  HTTP {r.status_code}")
    try:
        data = r.json()
    except Exception:
        print("  返回非 JSON:", r.text[:500])
        return None
    if "error" in data:
        print("  ❌ 错误:", json.dumps(data["error"], ensure_ascii=False)[:500])
        return None
    return data


# ============================================================
# ① 纯文本
# ============================================================
print("=" * 60)
print("① 纯文本调用（glm-4-flash）")
print("=" * 60)
data = call("glm-4-flash", [
    {"role": "user", "content": "用一句话解释什么是目标检测"}
])
if data:
    print("  ✅ 回答:", data["choices"][0]["message"]["content"][:300])

# ============================================================
# ② 多模态
# ============================================================
print("\n" + "=" * 60)
print("② 多模态调用（glm-4v-flash + 图片）")
print("=" * 60)

# 找一张测试图
candidates = [
    Path(r"C:\Users\HP\Documents\deepseek-harness\default-workspace\cv-13weeks\w4\screenshot_1.jpg"),
    Path(r"C:\Users\HP\Documents\deepseek-harness\default-workspace\cv-13weeks\w4\measure_result_1.jpg"),
    Path(r"C:\Users\HP\Documents\deepseek-harness\default-workspace\conveyor-defect-detection\figures\onnx_detect_result.jpg"),
]
img = next((p for p in candidates if p.exists()), None)
if img is None:
    print("  ❌ 找不到测试图片")
    sys.exit(1)
print(f"  图片: {img.name}  ({img.stat().st_size/1024:.0f} KB)")

b64 = encode_image(str(img))
data = call("glm-4v-flash", [{
    "role": "user",
    "content": [
        {"type": "text", "text": "这张图里有什么？用一句话描述。"},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ],
}])
if data:
    print("  ✅ 回答:", data["choices"][0]["message"]["content"][:500])
