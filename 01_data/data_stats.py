"""
阶段 1：数据统计 —— 搞清楚你的数据集到底长什么样

统计内容：
  1. 每个 split（train/val/test）有多少张图
  2. 每个类别有多少个标注框（不是多少张图！）
  3. 每个类别的框尺寸分布（归一化宽高）
  4. 每张图平均有几个目标

运行：python data_stats.py
"""
from pathlib import Path
from collections import Counter

# ==================== 配置 ====================
DATASET = Path(r"D:\BaiduNetdiskDownload\yolo检测皮带机\煤炭传送带异物破损检测系统10\datasets\煤炭传送带异物破损检测数据集")
CLASSES = ["foreign", "block", "crack", "hole"]
SPLITS = ["train", "val", "test"]


def parse_label_file(txt_path):
    """读一个标注 txt，返回 [(cls_id, w_norm, h_norm), ...]"""
    items = []
    try:
        text = txt_path.read_text(encoding="utf-8").strip()
    except Exception:
        return items
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        w_norm = float(parts[3])
        h_norm = float(parts[4])
        items.append((cls_id, w_norm, h_norm))
    return items


def analyze_split(split):
    label_dir = DATASET / split / "labels"
    image_dir = DATASET / split / "images"

    n_images = len(list(image_dir.glob("*"))) if image_dir.exists() else 0
    n_labels = 0
    box_counter = Counter()               # 每类框数量
    per_image_counts = []                 # 每张图的目标数
    size_w = {i: [] for i in range(len(CLASSES))}
    size_h = {i: [] for i in range(len(CLASSES))}

    for txt in label_dir.glob("*.txt"):
        items = parse_label_file(txt)
        n_labels += 1
        per_image_counts.append(len(items))
        for cls_id, w, h in items:
            if 0 <= cls_id < len(CLASSES):
                box_counter[cls_id] += 1
                size_w[cls_id].append(w)
                size_h[cls_id].append(h)

    return {
        "split": split,
        "n_images": n_images,
        "n_labels": n_labels,
        "box_counter": box_counter,
        "per_image": per_image_counts,
        "size_w": size_w,
        "size_h": size_h,
    }


def median(lst):
    if not lst:
        return 0.0
    s = sorted(lst)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


print("=" * 78)
print("数据集路径:", DATASET)
print("=" * 78)

results = [analyze_split(s) for s in SPLITS]

# ---------- 1. 图片/标签数量 ----------
print("\n【1】各 split 的图片数量")
print("-" * 78)
print(f"{'split':<8}{'图片数':>10}{'标签文件数':>12}{'标注框总数':>12}{'平均每图目标':>14}")
print("-" * 78)
for r in results:
    total_boxes = sum(r["box_counter"].values())
    avg = (total_boxes / r["n_images"]) if r["n_images"] else 0
    print(f"{r['split']:<8}{r['n_images']:>10}{r['n_labels']:>12}{total_boxes:>12}{avg:>14.2f}")

# ---------- 2. 类别分布 ----------
print("\n【2】各类别标注框数量（这是关键！）")
print("-" * 78)
header = f"{'类别':<10}"
for r in results:
    header += f"{r['split']:>10}"
header += f"{'总计':>10}{'占比':>10}"
print(header)
print("-" * 78)

grand_total = 0
per_class_total = {}
for i, name in enumerate(CLASSES):
    row = f"{name:<10}"
    cls_sum = 0
    for r in results:
        c = r["box_counter"][i]
        cls_sum += c
        row += f"{c:>10}"
    per_class_total[name] = cls_sum
    grand_total += cls_sum
    row += f"{cls_sum:>10}"
    print(row)

print("-" * 78)
row = f"{'总计':<10}"
for r in results:
    row += f"{sum(r['box_counter'].values()):>10}"
row += f"{grand_total:>10}"
print(row)

print(f"\n各类别占比：")
for name, c in per_class_total.items():
    pct = c / grand_total * 100 if grand_total else 0
    bar = "█" * int(pct / 2)
    print(f"  {name:<10} {c:>6} 个  ({pct:>5.1f}%)  {bar}")

# ---------- 3. 框尺寸分布 ----------
print("\n【3】各类别框的尺寸（归一化，×图片宽高 = 实际像素）")
print("-" * 78)
print(f"{'类别':<10}{'中位宽(%)':>12}{'中位高(%)':>12}{'最小宽(%)':>12}{'最大宽(%)':>12}")
print("-" * 78)

train_r = results[0]
for i, name in enumerate(CLASSES):
    ws = train_r["size_w"][i]
    hs = train_r["size_h"][i]
    if not ws:
        print(f"{name:<10}{'无数据':>12}")
        continue
    print(f"{name:<10}{median(ws)*100:>11.2f}%{median(hs)*100:>11.2f}%"
          f"{min(ws)*100:>11.2f}%{max(ws)*100:>11.2f}%")

print("\n提示：如果某类的中位宽/高 < 5%，说明它是【小目标】")
print("      小目标正是漏检（被判成 background）的主要原因")

# ---------- 4. 每张图目标数分布 ----------
print("\n【4】train 每张图的目标数分布")
print("-" * 78)
pic = results[0]["per_image"]
if pic:
    print(f"  最少 {min(pic)} 个 / 最多 {max(pic)} 个 / 中位数 {median(pic):.0f} 个")
    from collections import Counter as C2
    dist = C2(pic).most_common(8)
    print("  最常见：", ", ".join(f"{k}个目标×{v}张" for k, v in sorted(dist)))

print("\n" + "=" * 78)
print("统计完成。请把输出完整贴回去，我们逐项分析。")
print("=" * 78)
