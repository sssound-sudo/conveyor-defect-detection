"""
实验 2：YOLOv8s 优化训练（基线优化）

背景：原始基线（YOLOv8n, 50 epochs）mAP50 = 0.543，训练曲线仍在上升 → 欠拟合
改动：
  ① 模型 YOLOv8n → YOLOv8s
  ② epochs 50 → 150
  ③ batch 8 → 16
  ④ 设备 CPU → Kaggle T4 GPU

结果（val 452 张）：
  mAP50 = 0.7537（+21.1 点）
  Recall = 0.688（+16.4 点）
  Precision = 0.831（+16.6 点）
  mAP50-95 = 0.455（+16.9 点）
  推理 5.5ms/张（T4，约 182 FPS）

运行环境：Kaggle Notebook（T4 GPU）
  !pip install -q ultralytics
  python train_yolov8s.py
"""
from pathlib import Path

import yaml


def ensure_data_yaml(data_yaml="/kaggle/working/data.yaml"):
    """
    生成 data.yaml（用绝对路径）。

    Kaggle 的 /kaggle/input 是只读的，且数据集目录名随 slug 变化；
    这里用 rglob 自动定位数据集根目录。
    """
    p = Path(data_yaml)
    if p.exists():
        return p
    hits = list(Path("/kaggle/input").rglob("train/images"))
    if not hits:
        raise FileNotFoundError("未找到 train/images —— 请先 Add Input 挂载数据集")
    ds = hits[0].parent.parent
    data = {
        "path": str(ds),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 4,
        "names": {0: "foreign", 1: "block", 2: "crack", 3: "hole"},
    }
    p.write_text(yaml.dump(data, allow_unicode=True, sort_keys=False))
    print(p.read_text())
    return p


def main():
    from ultralytics import YOLO

    data_yaml = ensure_data_yaml()

    model = YOLO("yolov8s.pt")          # 预训练权重

    model.train(
        data=str(data_yaml),
        epochs=150,
        imgsz=640,
        batch=16,
        workers=4,
        device=0,                        # T4 GPU
        project="/kaggle/working/runs",
        name="yolov8s_e150",
        exist_ok=True,
        patience=40,                     # 40 轮无提升早停
        plots=True,
        save=True,
    )


if __name__ == "__main__":
    main()
