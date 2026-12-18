"""
VLM 巡检报告生成实验（智谱 GLM）

三个对照：
  A. 只给检测结果（文本模型 glm-4-flash）      —— 基线
  B. 检测结果 + 原图（VLM glm-4v-flash）      —— 加图
  C. 只给原图（VLM glm-4v-flash）            —— 看 VLM 能否自己发现缺陷

用法：
  $env:ZHIPU_KEY="你的key"
  python vlm_report_demo.py

输出：
  vlm_reports/<image>_A.md / _B.md / _C.md
  vlm_reports/全部报告.md
"""
import base64
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import requests

BASE = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
KEY = os.environ.get("ZHIPU_KEY", "").strip()
if not KEY:
    print("❌ 未设置 ZHIPU_KEY")
    sys.exit(1)

HEADERS = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}

# ---------- 路径 ----------
HERE = Path(__file__).parent
REPORT_JSON = HERE.parent / "w4" / "measure_report.json"
VAL_DIR = Path(r"D:\BaiduNetdiskDownload\yolo检测皮带机\煤炭传送带异物破损检测系统10\datasets\煤炭传送带异物破损检测数据集\val\images")
OUT_DIR = HERE / "vlm_reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 类别中文名 ----------
CN = {"foreign": "异物", "block": "物料堆积", "crack": "裂纹", "hole": "孔洞"}


def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def call(model, messages, timeout=120):
    body = {"model": model, "messages": messages}
    r = requests.post(BASE, headers=HEADERS, json=body, timeout=timeout)
    if r.status_code != 200:
        print(f"  ⚠️ HTTP {r.status_code}: {r.text[:300]}")
        return None
    data = r.json()
    return data.get("choices", [{}])[0].get("message", {}).get("content", "")


def summarize_detections(dets):
    """把检测结果转成可读文本（只用可靠字段：类别/置信度/像素尺寸，不用假毫米）"""
    lines = []
    for i, d in enumerate(dets, 1):
        lines.append(
            f"{i}. {CN.get(d['class'], d['class'])}（{d['class']}），"
            f"置信度 {d['conf']:.2f}，像素尺寸 {d['size_px'][0]:.0f}×{d['size_px'][1]:.0f}"
        )
    return "\n".join(lines)


# ---------- 三段 prompt ----------
def prompt_A(dets):
    """A: 只给检测结果"""
    return f"""你是一名工业巡检助手，负责根据传送带缺陷检测系统的输出撰写巡检报告。

检测到的缺陷（共 {len(dets)} 处）：
{summarize_detections(dets)}

请写一份简洁的巡检报告，包含：
1. 缺陷概况（类型、数量）
2. 风险判断
3. 处理建议

注意：像素尺寸只是图像上的像素数，不能当作真实毫米尺寸。"""


def prompt_B(dets):
    """B: 检测结果 + 图片"""
    return f"""你是一名工业巡检助手，负责根据传送带缺陷检测系统的输出撰写巡检报告。

系统检测到的缺陷（共 {len(dets)} 处）：
{summarize_detections(dets)}

请结合【图片】和【检测结果】，写一份简洁的巡检报告，包含：
1. 缺陷概况（类型、数量）
2. 你在图上看到的实际情况是否与检测结果一致
3. 风险判断
4. 处理建议

注意：像素尺寸只是图像上的像素数，不能当作真实毫米尺寸。"""


def prompt_C():
    """C: 只看图片"""
    return """这是一张煤矿传送带现场照片。

请回答：
1. 你看到了什么？
2. 图中是否存在缺陷（异物、物料堆积、裂纹、孔洞）？如果有，分别有几处、大概多大、在什么位置？
3. 总体风险判断"""


def main():
    data = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    results = data["results"]

    # 选 2 张图做对比（目标数多的一张 + 一张中等的）
    picks = [results[0], results[4]]   # test-103 (4个) / test-11 (17个)

    all_md = []
    for r in picks:
        img_name = r["image"]
        dets = r["detections"]
        img_path = VAL_DIR / img_name
        if not img_path.exists():
            print(f"❌ 图片不存在: {img_path}")
            continue

        print("\n" + "=" * 70)
        print(f"图片: {img_name[:40]}  检测 {len(dets)} 个")
        print("=" * 70)

        b64 = encode_image(str(img_path))
        image_block = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}

        # ---- A: 文本模型 + 检测结果 ----
        print("\n[A] 只给检测结果（glm-4-flash）...")
        rep_A = call("glm-4-flash", [{"role": "user", "content": prompt_A(dets)}]) or ""
        print("  " + rep_A.replace("\n", "\n  ")[:800])

        # ---- B: VLM + 检测结果 + 图 ----
        print("\n[B] 检测结果 + 图片（glm-4v-flash）...")
        rep_B = call("glm-4v-flash", [{"role": "user", "content": [
            {"type": "text", "text": prompt_B(dets)},
            image_block,
        ]}]) or ""
        print("  " + rep_B.replace("\n", "\n  ")[:800])

        # ---- C: VLM + 只看图 ----
        print("\n[C] 只看图片（glm-4v-flash）...")
        rep_C = call("glm-4v-flash", [{"role": "user", "content": [
            {"type": "text", "text": prompt_C()},
            image_block,
        ]}]) or ""
        print("  " + rep_C.replace("\n", "\n  ")[:800])

        # 保存
        stem = img_name[:30].replace(".", "_")
        for tag, rep in [("A", rep_A), ("B", rep_B), ("C", rep_C)]:
            (OUT_DIR / f"{stem}_{tag}.md").write_text(rep, encoding="utf-8")

        all_md.append(f"# {img_name}\n\n检测到 {len(dets)} 个目标\n\n"
                      f"## A：只给检测结果（文本模型）\n\n{rep_A}\n\n"
                      f"## B：检测结果 + 图片（VLM）\n\n{rep_B}\n\n"
                      f"## C：只看图片（VLM）\n\n{rep_C}\n")

    (OUT_DIR / "全部报告.md").write_text("\n---\n\n".join(all_md), encoding="utf-8")
    print("\n" + "=" * 70)
    print(f"全部报告已保存: {OUT_DIR / '全部报告.md'}")


if __name__ == "__main__":
    main()
