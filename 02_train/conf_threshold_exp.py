"""
W3 实验 1：conf 阈值如何影响 Precision / Recall / mAP

目的：验证"降低 conf 能提高 Recall（减少漏检），但会降低 Precision（增加误报）"

运行：python conf_threshold_exp.py
"""
# ==================== 兼容性补丁 ====================
# numpy 2.0 把 np.trapz 改名为 np.trapezoid，但旧版 ultralytics 还在用 np.trapz
# 这里手动补一个别名，避免 AttributeError
import numpy as np
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

from ultralytics import YOLO

# ==================== 配置（你的项目路径）====================
PROJECT = r"D:\BaiduNetdiskDownload\yolo检测皮带机\煤炭传送带异物破损检测系统10"
MODEL_PATH = PROJECT + r"\models\best.pt"
DATA_YAML = PROJECT + r"\datasets\煤炭传送带异物破损检测数据集\data.yaml"

# 要测试的 conf 阈值
CONFS = [0.05, 0.10, 0.15, 0.25, 0.40, 0.50]

# ==================== 开始 ====================
print("=" * 76)
print("加载模型:", MODEL_PATH)
model = YOLO(MODEL_PATH)

print(f"\n类别: {model.names}")
print(f"数据集: {DATA_YAML}")
print(f"\n在验证集上测试 {len(CONFS)} 个 conf 阈值...\n")

print("=" * 76)
print(f"{'conf':>6} | {'Precision':>10} | {'Recall':>8} | {'mAP50':>7} | {'mAP50-95':>9} | 说明")
print("-" * 76)

rows = []
for conf in CONFS:
    m = model.val(
        data=DATA_YAML,
        conf=conf,
        iou=0.7,
        split='val',
        verbose=False,
        plots=False,
        device='cpu',
    )
    p = m.box.mp        # mean precision
    r = m.box.mr        # mean recall
    map50 = m.box.map50
    map5095 = m.box.map
    rows.append((conf, p, r, map50, map5095))

    note = ""
    if conf == 0.25:
        note = "← 你原来的设置"
    print(f"{conf:>6.2f} | {p:>10.3f} | {r:>8.3f} | {map50:>7.3f} | {map5095:>9.3f} | {note}")

print("=" * 76)

# ==================== 分析 ====================
base = next((row for row in rows if row[0] == 0.25), rows[len(rows) // 2])
print("\n【对比分析】（以 conf=0.25 为基准）")
print("-" * 76)
print(f"{'conf':>6} | {'Recall 变化':>14} | {'Precision 变化':>16} | {'mAP50 变化':>12}")
print("-" * 76)
for conf, p, r, map50, _ in rows:
    dr = (r - base[2]) * 100
    dp = (p - base[1]) * 100
    dm = (map50 - base[3]) * 100
    print(f"{conf:>6.2f} | {dr:>+13.1f}点 | {dp:>+15.1f}点 | {dm:>+11.1f}点")

print("\n" + "=" * 76)
print("怎么读这张表：")
print("  · Recall 上升 = 漏检减少（更多真实缺陷被发现）")
print("  · Precision 下降 = 误报增加（报的框里有更多假的）")
print("  · mAP50 综合了两者，通常在中低 conf 处最高")
print("=" * 76)
