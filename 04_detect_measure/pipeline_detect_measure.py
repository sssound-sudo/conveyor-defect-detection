"""
集成：检测 + 测量（YOLO ONNX + 几何尺寸换算）

运行：python pipeline_detect_measure.py

流程：
  ① 加载 ONNX 模型
  ② 读图 → 可选去畸变 → 可选透视校正
  ③ YOLO 检测（ONNX推理 + NMS）
  ④ 每个检测框：像素尺寸 × mm_per_px = 实际毫米
  ⑤ 画框 + 标注实际尺寸 + 输出报告

⚠️ 说明：
  本脚本用 best.onnx（yolov8n，mAP50 54.3%）
  如果你有训练更好的 yolov8s 模型，替换 ONNX_PATH 即可
"""
import time
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# ==================== 配置 ====================
ONNX_PATH = Path(r"C:\Users\HP\Documents\deepseek-harness\default-workspace\cv-13weeks\w3\deploy\best.onnx")
IMG_DIR = Path(r"D:\BaiduNetdiskDownload\yolo检测皮带机\煤炭传送带异物破损检测系统10\datasets\煤炭传送带异物破损检测数据集\val\images")
OUT_DIR = Path(__file__).parent

IMG_SIZE = 640
CONF_THRES = 0.25
IOU_THRES = 0.45
CLASSES = ["foreign", "block", "crack", "hole"]
COLORS = [(255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29)]

# ★ 尺寸换算比例（mm/像素）
#   实际项目中：从透视变换或内参算出
#   这里先用一个示例值：假设 1 像素 = 0.8 毫米
MM_PER_PX_X = 0.8
MM_PER_PX_Y = 0.8

# ★ 缺陷阈值（超过就判为危险）
ALERT_MM = 10.0


# ==================== 中文路径兼容 ====================
def imread_unicode(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    ext = Path(path).suffix or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(str(path))
    return ok


# ==================== 预处理（letterbox）====================
def letterbox(img, new_size=IMG_SIZE, color=(114, 114, 114)):
    h, w = img.shape[:2]
    scale = min(new_size / h, new_size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_size, new_size, 3), color, dtype=np.uint8)
    top, left = (new_size - nh) // 2, (new_size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, scale, (left, top)


def preprocess(img_bgr):
    padded, scale, pad = letterbox(img_bgr, IMG_SIZE)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = rgb.transpose(2, 0, 1)
    tensor = chw[None].astype(np.float32) / 255.0
    return tensor, scale, pad


# ==================== NMS ====================
def nms(boxes, scores, iou_thres=IOU_THRES):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        idx = np.where(iou <= iou_thres)[0]
        order = order[idx + 1]
    return keep


def postprocess(output, scale, pad):
    pred = output[0].transpose(1, 0)
    boxes_xywh = pred[:, :4]
    cls_scores = pred[:, 4:]
    conf = cls_scores.max(axis=1)
    cls_id = cls_scores.argmax(axis=1)

    mask = conf > CONF_THRES
    boxes_xywh, conf, cls_id = boxes_xywh[mask], conf[mask], cls_id[mask]
    if len(boxes_xywh) == 0:
        return []

    cx, cy, w, h = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    boxes_xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)

    dets = []
    for c in np.unique(cls_id):
        idx = np.where(cls_id == c)[0]
        keep = nms(boxes_xyxy[idx], conf[idx])
        for k in keep:
            i = idx[k]
            dets.append((boxes_xyxy[i], float(conf[i]), int(cls_id[i])))

    left, top = pad
    out = []
    for box, sc, c in dets:
        x1 = (box[0] - left) / scale
        y1 = (box[1] - top) / scale
        x2 = (box[2] - left) / scale
        y2 = (box[3] - top) / scale
        out.append(([x1, y1, x2, y2], sc, c))
    return out


# ==================== 画框 + 标注尺寸 ====================
def draw_with_size(img, dets):
    report = []
    for (x1, y1, x2, y2), conf, c in dets:
        w_px = x2 - x1
        h_px = y2 - y1

        # ★ 核心：像素 → 毫米
        w_mm = w_px * MM_PER_PX_X
        h_mm = h_px * MM_PER_PX_Y

        # 危险判定（取最大边）
        max_mm = max(w_mm, h_mm)
        is_danger = max_mm >= ALERT_MM

        color = (0, 0, 255) if is_danger else COLORS[c % len(COLORS)]

        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

        # 标签：类别 + 置信度 + 实际尺寸
        label = f"{CLASSES[c]} {conf:.2f}"
        label2 = f"{w_mm:.1f}x{h_mm:.1f}mm"
        if is_danger:
            label2 += " !!"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(img, (int(x1), int(y1) - th * 2 - 8),
                      (int(x1) + max(tw, 130), int(y1)), color, -1)
        cv2.putText(img, label, (int(x1) + 2, int(y1) - th - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(img, label2, (int(x1) + 2, int(y1) - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        report.append({
            "class": CLASSES[c],
            "conf": round(float(conf), 3),
            "box_px": [round(float(v), 1) for v in [x1, y1, x2, y2]],
            "size_px": [round(float(w_px), 1), round(float(h_px), 1)],
            "size_mm": [round(float(w_mm), 1), round(float(h_mm), 1)],
            "danger": bool(is_danger),
        })
    return report


def main():
    print("=" * 78)
    print("集成流水线：检测 + 尺寸测量")
    print("=" * 78)

    # 1. 加载模型
    print("\n[1] 加载 ONNX 模型")
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    print(f"    {ONNX_PATH.name}  输入 {session.get_inputs()[0].shape}")

    # 2. 找图
    imgs = sorted(IMG_DIR.glob("*.jpg"))[:5]
    if not imgs:
        print("❌ 没找到测试图")
        return
    print(f"\n[2] 测试图片 {len(imgs)} 张")

    print(f"\n[3] 换算参数")
    print(f"    比例: {MM_PER_PX_X} mm/像素")
    print(f"    危险阈值: {ALERT_MM} mm")

    all_reports = []

    for idx, img_path in enumerate(imgs, 1):
        img = imread_unicode(img_path)
        if img is None:
            continue

        # 推理
        tensor, scale, pad = preprocess(img)
        outputs = session.run(None, {input_name: tensor})
        dets = postprocess(outputs[0], scale, pad)

        # 画框 + 算尺寸
        vis = img.copy()
        report = draw_with_size(vis, dets)

        print(f"\n  --- 图 {idx}: {img_path.name[:40]} ---")
        print(f"      检测到 {len(dets)} 个目标")
        print(f"      {'类别':<8} {'置信度':>7} {'像素尺寸':>16} {'实际尺寸(mm)':>18} {'危险':>6}")
        for r in report:
            sz_px = f"{r['size_px'][0]:.0f}x{r['size_px'][1]:.0f}"
            sz_mm = f"{r['size_mm'][0]:.1f}x{r['size_mm'][1]:.1f}"
            flag = "⚠️ YES" if r["danger"] else "no"
            print(f"      {r['class']:<8} {r['conf']:>7.3f} {sz_px:>16} {sz_mm:>18} {flag:>6}")

        # 保存
        out_path = OUT_DIR / f"measure_result_{idx}.jpg"
        imwrite_unicode(out_path, vis)

        all_reports.append({
            "image": img_path.name,
            "detections": report,
        })

    # 保存汇总报告
    report_path = OUT_DIR / "measure_report.json"
    report_path.write_text(
        json.dumps({
            "mm_per_px": [MM_PER_PX_X, MM_PER_PX_Y],
            "alert_threshold_mm": ALERT_MM,
            "results": all_reports,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("输出文件")
    print("=" * 78)
    print(f"  可视化结果: {OUT_DIR}\\measure_result_1.jpg ... _{len(imgs)}.jpg")
    print(f"  汇总报告:   {report_path}")

    print("""
================================================================================
这条流水线做了什么
================================================================================

  ┌─────────────────────────────────────────────────────┐
  │ ① 读图（支持中文路径）                                │
  │ ② 预处理（letterbox + BGR→RGB + CHW + 归一化）        │
  │ ③ ONNX 推理 → (1, 8, 8400)                          │
  │ ④ 后处理（置信度过滤 → xywh转xyxy → NMS → 坐标还原）  │
  │ ⑤ ★ 尺寸换算：像素 × mm_per_px = 毫米                 │
  │ ⑥ 危险判定：超过阈值 → 红色框 + "!!" 标记             │
  │ ⑦ 输出 JSON 报告                                     │
  └─────────────────────────────────────────────────────┘

  这就是"深度学习检测 + 几何视觉测量"的完整结合。

  ★ mm_per_px 的来历（两种方式，选一个）：
    方式A（透视法）：透视变换时 dst 设成真实毫米数
                    → 1 像素 = 1 毫米（最直接）
    方式B（内参法）：mm_per_px = Z / f_px
                    → 需要知道距离 Z

  实际项目中把 MM_PER_PX_X/Y 换成你标定算出来的真实值即可。
""")
    print("=" * 78)


if __name__ == "__main__":
    main()
