# 实验 3：P2 小目标头 + 少数类过采样

> 目标：解决诊断出的两个问题
>   ① hole/crack 类别样本太少（3% vs block 76%）
>   ② hole 尺寸极小（1.41%，640 图上约 9×9 像素）
>
> 做法：过采样（复制稀有类图 ×3） + 换 P2 检测头（多一个 160×160 尺度）
>
> 基线：yolov8s + 150 epochs，mAP50 = 0.7537

---

## 单元格 1：环境检查

```python
import torch, glob
from pathlib import Path

print("CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# 定位数据集
hits = list(Path("/kaggle/input").rglob("train/images"))
assert hits, "没找到数据！先 Add Input"
SRC = hits[0].parent.parent
print("\n原始数据集:", SRC)
for s in ["train", "val", "test"]:
    n = len(list((SRC/s/"images").iterdir()))
    print(f"  {s}: {n} 张")
```

---

## 单元格 2：少数类过采样（在本地盘操作，很快）

```python
import shutil
from pathlib import Path
from collections import Counter

RARE_CLS = {2, 3}      # 2=crack, 3=hole
COPIES = 3             # 每张含稀有类的图复制成 3 份（原 1 + 额外 2）

DST = Path("/kaggle/working/ds_oversampled")
if DST.exists():
    shutil.rmtree(DST)

# 1. 建目录 + 全量复制
for split in ["train", "val", "test"]:
    (DST/split/"images").mkdir(parents=True)
    (DST/split/"labels").mkdir(parents=True)
    for f in (SRC/split/"images").iterdir():
        if f.is_file(): shutil.copy2(f, DST/split/"images"/f.name)
    for f in (SRC/split/"labels").glob("*.txt"):
        shutil.copy2(f, DST/split/"labels"/f.name)

print("全量复制完成")

# 2. train 集：含稀有类的图，额外复制
IMG_EXT = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}

# 建立 stem → 图片路径 的映射
stem2img = {p.stem: p for p in (SRC/"train"/"images").iterdir()
            if p.is_file() and p.suffix in IMG_EXT}

extra = 0
rare_imgs = 0
for lbl in (SRC/"train"/"labels").glob("*.txt"):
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
        shutil.copy2(img, DST/"train"/"images"/(new_stem + img.suffix))
        shutil.copy2(lbl, DST/"train"/"labels"/(new_stem + ".txt"))
        extra += 1

print(f"\n含稀有类(crack/hole)的图: {rare_imgs} 张")
print(f"额外复制: {extra} 张")
print(f"train 图片总数: {len(list((DST/'train'/'images').iterdir()))}")

# 3. 统计过采样后的类别分布
cnt = Counter()
for lbl in (DST/"train"/"labels").glob("*.txt"):
    for line in lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = line.split()
        if p: cnt[int(float(p[0]))] += 1
names = ["foreign", "block", "crack", "hole"]
total = sum(cnt.values())
print("\n过采样后 train 类别分布:")
for i, n in enumerate(names):
    print(f"  {n:<8} {cnt[i]:>6}  ({cnt[i]/total*100:>5.1f}%)")
```

**预期结果**：crack/hole 的框数从 292/262 增加到约 876/786，占比从 3% 提到约 9%

---

## 单元格 3：生成 data.yaml

```python
import yaml
from pathlib import Path

DST = Path("/kaggle/working/ds_oversampled")
data = {
    "path": str(DST),
    "train": "train/images",
    "val": "val/images",
    "test": "test/images",
    "nc": 4,
    "names": {0: "foreign", 1: "block", 2: "crack", 3: "hole"},
}
YAML = Path("/kaggle/working/data_p2.yaml")
YAML.write_text(yaml.dump(data, allow_unicode=True, sort_keys=False))
print(YAML.read_text())
```

---

## 单元格 4：训练（**核心**）

```python
from ultralytics import YOLO

# ★ P2 模型：从头初始化结构，但加载 yolov8s 的预训练权重（匹配的层会被复用）
model = YOLO("yolov8s-p2.yaml").load("yolov8s.pt")

results = model.train(
    data="/kaggle/working/data_p2.yaml",
    epochs=150,
    imgsz=640,
    batch=8,                 # P2 更吃显存，用 8
    workers=4,
    device=0,
    project="/kaggle/working/runs",
    name="yolov8s_p2_oversample",
    exist_ok=True,
    patience=40,
    plots=True,
)
```

**预计时间：1.5-2 小时**（P2 多一个尺度，比昨天慢）

**⚠️ 如果报 `CUDA out of memory`**：把 `batch=8` 改成 `batch=4`

---

## 单元格 5：看结果

```python
import pandas as pd
df = pd.read_csv("/kaggle/working/runs/yolov8s_p2_oversample/results.csv")
cols = ["epoch", "metrics/precision(B)", "metrics/recall(B)",
        "metrics/mAP50(B)", "metrics/mAP50-95(B)"]
print("最后 5 轮:")
print(df[cols].tail(5).to_string(index=False))
print("\n最佳 mAP50:", round(df["metrics/mAP50(B)"].max(), 4))
print("最佳 mAP50-95:", round(df["metrics/mAP50-95(B)"].max(), 4))
```

---

## 单元格 6：分类别评估（看 hole 有没有改善）

```python
from ultralytics import YOLO
m = YOLO("/kaggle/working/runs/yolov8s_p2_oversample/weights/best.pt")
metrics = m.val(data="/kaggle/working/data_p2.yaml", split="val", device=0)

print("\n分类别结果：")
print("类别      P       R     mAP50  mAP50-95")
for i, name in m.names.items():
    print(f"{name:<8} {metrics.box.p[i]:.3f}  {metrics.box.r[i]:.3f}  "
          f"{metrics.box.ap50[i]:.3f}  {metrics.box.ap[i]:.3f}")
```

---

## 单元格 7：打包结果（⚠️ 训练完立刻做）

```python
!cd /kaggle/working && zip -r -q p2_result.zip runs/yolov8s_p2_oversample/weights runs/yolov8s_p2_oversample/results.csv runs/yolov8s_p2_oversample/*.png data_p2.yaml
import os
print("打包: %.1f MB" % (os.path.getsize("/kaggle/working/p2_result.zip")/1024/1024))
print("⚠️ 立刻去 Output 面板下载，别关 session！")
```

---

## ⚠️ 训练完成后必须做的事

1. **立刻去右侧 Output 面板**，展开 `/kaggle/working` → 下载 `p2_result.zip`（点文件右边 ⋮）
2. 或者点右上角 **"Save Version" → 选 "Save & Run All (Commit)"**（这样输出会永久保存）

**不要用 "Quick Save"**（昨天就是这样丢的）

---

## 结果对比表（跑完填）

| 实验 | 配置 | mAP50 | Recall | hole mAP50 |
|---|---|---|---|---|
| 基线 | yolov8n, 50轮 | 0.543 | 0.524 | ? |
| 实验2 | yolov8s, 150轮 | 0.7537 | 0.688 | **0.482** |
| **实验3** | **yolov8s-p2 + 过采样, 150轮** | **?** | **?** | **?** |

**预期**：整体 mAP50 → 0.78~0.80，hole mAP50 → 0.55~0.65
