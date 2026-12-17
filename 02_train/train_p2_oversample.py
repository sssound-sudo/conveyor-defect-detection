"""
实验 3：P2 小目标检测头 + 少数类过采样

动机（来自数据诊断）：
  ① 类别极度不平衡：block 76.3% vs crack 3.2% / hole 3.0%
  ② hole 尺寸极小：中位 1.41%（640 图上约 9×9 像素）
  ③ 基线分析：hole 类 mAP50 仅 0.482、Recall 0.376

改动：
  ① 检测头：P3/P4/P5 → P2/P3/P4/P5（增加 160×160 尺度）
  ② 过采样：含 crack/hole 的训练图复制 3 份

结果（val 452 张）：
  mAP50 = 0.7616（+0.8）
  hole mAP50 = 0.551（+6.9）｜ hole Recall = 0.456（+8.0）
  但：mAP50-95 = 0.4429（-1.2）、推理 15.0ms（慢 2.7 倍）
  结论：对 rare 类有效，但整体性价比不高，交付版本仍选实验 2

运行环境：Kaggle Notebook（T4 GPU，batch=8，内存约 15GB）
  !pip install -q ultralytics
  python train_p2_oversample.py
"""
import shutil
from collections import Counter
from pathlib import Path

import yaml

RARE_CLS = {2, 3}      # 2=crack, 3=hole
COPIES = 3             # 每张含稀有类的图复制成 3 份


def locate_dataset():
    hits = list(Path("/kaggle/input").rglob("train/images"))
    if not hits:
        raise FileNotFoundError("未找到 train/images —— 请先 Add Input 挂载数据集")
    return hits[0].parent.parent


def make_oversampled(src, dst="/kaggle/working/ds_oversampled"):
    """生成过采样后的数据集（在 /kaggle/working，本地盘，速度快）"""
    dst = Path(dst)
    if dst.exists():
        shutil.rmtree(dst)

    # 1. 建目录 + 全量复制
    for split in ["train", "val", "test"]:
        (dst / split / "images").mkdir(parents=True)
        (dst / split / "labels").mkdir(parents=True)
        for f in (src / split / "images").iterdir():
            if f.is_file():
                shutil.copy2(f, dst / split / "images" / f.name)
        for f in (src / split / "labels").glob("*.txt"):
            shutil.copy2(f, dst / split / "labels" / f.name)
    print("全量复制完成")

    # 2. train 集：含稀有类的图额外复制
    img_ext = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    stem2img = {p.stem: p for p in (src / "train" / "images").iterdir()
                if p.is_file() and p.suffix in img_ext}

    extra = 0
    rare_imgs = 0
    for lbl in (src / "train" / "labels").glob("*.txt"):
        text = lbl.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        classes = set()
        for line in text.splitlines():
            parts = line.split()
            if parts:
                classes.add(int(float(parts[0])))
        if not (classes & RARE_CLS):
            continue
        rare_imgs += 1
        img = stem2img.get(lbl.stem)
        if img is None:
            continue
        for k in range(1, COPIES):
            new_stem = f"{lbl.stem}_ov{k}"
            shutil.copy2(img, dst / "train" / "images" / (new_stem + img.suffix))
            shutil.copy2(lbl, dst / "train" / "labels" / (new_stem + ".txt"))
            extra += 1

    print(f"含稀有类的图: {rare_imgs} 张, 额外复制 {extra} 张")
    print("train 图片总数:", len(list((dst / "train" / "images").iterdir())))

    # 3. 统计过采样后的类别分布
    cnt = Counter()
    for lbl in (dst / "train" / "labels").glob("*.txt"):
        for line in lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
            p = line.split()
            if p:
                cnt[int(float(p[0]))] += 1
    names = ["foreign", "block", "crack", "hole"]
    total = sum(cnt.values())
    print("\n过采样后 train 类别分布:")
    for i, n in enumerate(names):
        print(f"  {n:<8} {cnt[i]:>6}  ({cnt[i]/total*100:>5.1f}%)")

    return dst


def main():
    from ultralytics import YOLO

    src = locate_dataset()
    dst = make_oversampled(src)

    data = {
        "path": str(dst),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 4,
        "names": {0: "foreign", 1: "block", 2: "crack", 3: "hole"},
    }
    yaml_path = Path("/kaggle/working/data_p2.yaml")
    yaml_path.write_text(yaml.dump(data, allow_unicode=True, sort_keys=False))
    print(yaml_path.read_text())

    # P2 模型：结构用 yolov8s-p2.yaml（4 个检测头），加载 yolov8s 预训练权重
    model = YOLO("yolov8s-p2.yaml").load("yolov8s.pt")

    model.train(
        data=str(yaml_path),
        epochs=150,
        imgsz=640,
        batch=8,            # P2 更吃显存
        workers=4,
        device=0,
        project="/kaggle/working/runs",
        name="yolov8s_p2_oversample",
        exist_ok=True,
        patience=40,
        plots=True,
        save=True,
    )


if __name__ == "__main__":
    main()
