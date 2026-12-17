"""
实验 4：YOLOE 零样本开放词汇检测对比

目的：验证 2025 年最新的开放词汇检测模型（YOLOE）能否"不标注、直接文字提示"
      在工业缺陷数据集上工作

背景：
  - YOLOE（ultralytics，arXiv:2503.07465）：开放词汇检测/分割，用文字指定类别
  - 官方只发布 seg 版 checkpoint（yoloe-11s-seg.pt 等）
  - 需要 ultralytics >= 8.4

做法：
  ① 把 val 集的"检测框标注"转成"4 点矩形多边形"（seg 格式，因为 YOLOE 只有 seg 版）
  ② set_classes(["foreign object", "block", "crack", "hole"]) —— 文字提示
  ③ model.val() 评估，与微调 YOLOv8s 对比

结果对比：
  微调 YOLOv8s（150 轮）：mAP50 = 0.7537, Recall = 0.688, Precision = 0.831
  YOLOE 零样本（0 标注）：mAP50 = 0.0038, Recall = 0.098, Precision = 0.017

结论：
  2025 最新开放词汇模型零样本在工业细粒度缺陷上完全不可用（差距约 200 倍）
  归因：① 领域鸿沟（灰度/低对比度/高噪声 vs CLIP 自然图像）
        ② 语义鸿沟（"block=堵塞"在自然语言无对应）
        ③ 小目标（hole 约 9×9 px）
  → 工业细粒度缺陷检测仍需领域标注微调

运行环境：Kaggle Notebook（T4 GPU）
  !pip install -U -q ultralytics
  python yoloe_zeroshot.py
"""
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml


def locate_dataset():
    hits = list(Path("/kaggle/input").rglob("train/images"))
    if not hits:
        raise FileNotFoundError("未找到 train/images —— 请先 Add Input 挂载数据集")
    return hits[0].parent.parent


def convert_to_seg_format(src, dst="/kaggle/working/val_seg"):
    """
    把 val 的检测框标注转成矩形多边形（seg 格式）。
    一个矩形框 (cx,cy,w,h) → 4 点多边形。
    """
    dst = Path(dst)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    (dst / "images").mkdir(parents=True, exist_ok=True)

    imgs = sorted((src / "val" / "images").glob("*.jpg"))
    for p in imgs:
        shutil.copy2(p, dst / "images" / p.name)

    n = 0
    for lbl in sorted((src / "val" / "labels").glob("*.txt")):
        lines = []
        for line in lbl.read_text().strip().splitlines():
            if not line.strip():
                continue
            parts = line.split()
            cls = parts[0]
            cx, cy, w, h = map(float, parts[1:5])
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            poly = (f"{x1:.6f} {y1:.6f} {x2:.6f} {y1:.6f} "
                    f"{x2:.6f} {y2:.6f} {x1:.6f} {y2:.6f}")
            lines.append(f"{cls} {poly}")
            n += 1
        (dst / "labels" / lbl.name).write_text("\n".join(lines))

    print(f"转换完成: {len(imgs)} 张图, {n} 个多边形")

    data = {
        "path": str(dst),
        "train": "images",
        "val": "images",
        "nc": 4,
        "names": {0: "foreign", 1: "block", 2: "crack", 3: "hole"},
    }
    yaml_path = Path("/kaggle/working/data_seg.yaml")
    yaml_path.write_text(yaml.dump(data, allow_unicode=True, sort_keys=False))
    print("data_seg.yaml 已生成")
    return yaml_path


def main():
    from ultralytics import YOLOE

    src = locate_dataset()
    yaml_path = convert_to_seg_format(src)

    model = YOLOE("yoloe-11s-seg.pt")

    # ★ 类别顺序必须和 data.yaml 一致
    #   用更自然的英文提示词（CLIP 更容易理解）
    model.set_classes(["foreign object", "block", "crack", "hole"])

    metrics = model.val(
        data=str(yaml_path),
        imgsz=640,
        conf=0.001,      # 评估 mAP 要用低阈值
        iou=0.6,
        device=0,
    )

    print("\n" + "=" * 60)
    print("YOLOE 零样本结果")
    print("=" * 60)
    print(f"  mAP50     : {metrics.box.map50:.4f}")
    print(f"  mAP50-95  : {metrics.box.map:.4f}")
    print(f"  Precision : {metrics.box.mp:.4f}")
    print(f"  Recall    : {metrics.box.mr:.4f}")

    print("\n分类别:")
    names = ["foreign", "block", "crack", "hole"]
    for i, n in enumerate(names):
        try:
            print(f"  {n:<8} mAP50={metrics.box.ap50[i]:.4f} "
                  f"P={metrics.box.p[i]:.4f} R={metrics.box.r[i]:.4f}")
        except Exception as e:
            print(f"  {n}: {e}")

    # 对照：对一张图直接 predict（看它到底检出了什么）
    imgs = sorted(Path("/kaggle/input").rglob("*.jpg"))
    if imgs:
        res = model.predict(str(imgs[0]), conf=0.05)
        print(f"\n单图 predict (conf=0.05): 检出 {len(res[0].boxes)} 个目标")


if __name__ == "__main__":
    main()
