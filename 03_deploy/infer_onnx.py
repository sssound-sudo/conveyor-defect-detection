"""
部署第 2 步：用 ONNX Runtime 做推理（脱离 ultralytics）+ 测速对比

运行：python deploy_02_infer.py

演示内容：
  1. ONNX 推理（预处理 → 推理 → 后处理/NMS → 画框）
  2. 速度对比：PyTorch vs ONNX
  3. 保存检测结果图
"""
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# ==================== 配置 ====================
ONNX_PATH = Path(r"C:\Users\HP\Documents\deepseek-harness\default-workspace\cv-13weeks\w3\deploy\best.onnx")
PT_PATH = Path(r"D:\BaiduNetdiskDownload\yolo检测皮带机\煤炭传送带异物破损检测系统10\models\best.pt")
TEST_IMG_DIR = Path(r"D:\BaiduNetdiskDownload\yolo检测皮带机\煤炭传送带异物破损检测系统10\datasets\煤炭传送带异物破损检测数据集\val\images")

IMG_SIZE = 640
CONF_THRES = 0.25
IOU_THRES = 0.45
CLASSES = ["foreign", "block", "crack", "hole"]
COLORS = [(255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29)]


# ==================== ★ 中文路径兼容的读写 ====================
# cv2.imread / cv2.imwrite 在 Windows 上不支持中文路径（用非 Unicode API）
# 解决：先用 numpy 读字节流，再让 cv2 从内存解码
def imread_unicode(path):
    """支持中文路径的图片读取"""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    """支持中文路径的图片保存"""
    ext = Path(path).suffix or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(str(path))
    return ok


# ==================== 预处理（letterbox）====================
def letterbox(img, new_size=640, color=(114, 114, 114)):
    """等比缩放 + 灰边填充到 new_size × new_size"""
    h, w = img.shape[:2]
    scale = min(new_size / h, new_size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((new_size, new_size, 3), color, dtype=np.uint8)
    top, left = (new_size - nh) // 2, (new_size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, scale, (left, top)


def preprocess(img_bgr):
    """BGR → letterbox → RGB → CHW → 归一化 → (1,3,H,W)"""
    padded, scale, pad = letterbox(img_bgr, IMG_SIZE)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = rgb.transpose(2, 0, 1)                       # HWC → CHW
    tensor = chw[None].astype(np.float32) / 255.0      # 加 batch 维 + 归一化
    return tensor, scale, pad


# ==================== 后处理（自己实现 NMS！）====================
def nms(boxes, scores, iou_thres=0.45):
    """标准 NMS：boxes (N,4) xyxy，scores (N,)"""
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


def postprocess(output, scale, pad, orig_shape):
    """
    ONNX 输出 (1, 4+nc, 8400) → 检测结果列表
      4+nc: 4个框(cx,cy,w,h) + nc个类别分数
      8400: 3个尺度候选框总数
    """
    pred = output[0]                    # (4+nc, 8400)
    pred = pred.transpose(1, 0)         # (8400, 4+nc)

    boxes_xywh = pred[:, :4]
    cls_scores = pred[:, 4:]

    conf = cls_scores.max(axis=1)       # 每个框的最大类别分数
    cls_id = cls_scores.argmax(axis=1)

    # 1. 置信度过滤
    mask = conf > CONF_THRES
    boxes_xywh, conf, cls_id = boxes_xywh[mask], conf[mask], cls_id[mask]
    if len(boxes_xywh) == 0:
        return []

    # 2. xywh(中心+宽高) → xyxy(左上+右下)
    cx, cy, w, h = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    boxes_xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)

    # 3. 按类别分别做 NMS
    results = []
    for c in np.unique(cls_id):
        idx = np.where(cls_id == c)[0]
        keep = nms(boxes_xyxy[idx], conf[idx], IOU_THRES)
        for k in keep:
            i = idx[k]
            results.append((boxes_xyxy[i], float(conf[i]), int(cls_id[i])))

    # 4. 坐标还原（减去 padding，再除以缩放比例）
    left, top = pad
    out = []
    for box, sc, c in results:
        x1 = (box[0] - left) / scale
        y1 = (box[1] - top) / scale
        x2 = (box[2] - left) / scale
        y2 = (box[3] - top) / scale
        out.append(([x1, y1, x2, y2], sc, c))
    return out


# ==================== 画框 ====================
def draw(img, detections):
    for (x1, y1, x2, y2), conf, c in detections:
        color = COLORS[c % len(COLORS)]
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        label = f"{CLASSES[c]} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (int(x1), int(y1) - th - 4), (int(x1) + tw, int(y1)), color, -1)
        cv2.putText(img, label, (int(x1), int(y1) - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


# ==================== 主流程 ====================
print("=" * 70)
print("部署演示：ONNX 推理 + 测速")
print("=" * 70)

# 1. 加载 ONNX
print("\n[1] 加载 ONNX 模型")
session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
print(f"    输入名: {input_name}")
print(f"    输入形状: {session.get_inputs()[0].shape}")
print(f"    输出形状: {session.get_outputs()[0].shape}")

# 2. 找测试图
imgs = sorted(TEST_IMG_DIR.glob("*.jpg"))[:5]
if not imgs:
    print("❌ 没找到测试图")
    exit()
print(f"\n[2] 测试图片: {len(imgs)} 张")

# 3. 推理一张图看看
img = imread_unicode(imgs[0])
if img is None:
    print(f"❌ 读取失败: {imgs[0]}")
    exit()
print(f"    图片尺寸: {img.shape}")
tensor, scale, pad = preprocess(img)
print(f"    预处理后: {tensor.shape}, scale={scale:.4f}, pad={pad}")

outputs = session.run(None, {input_name: tensor})
print(f"    ONNX 原始输出: {outputs[0].shape}   ← (1, 4+nc, 8400)")

dets = postprocess(outputs[0], scale, pad, img.shape[:2])
print(f"    NMS 后剩余: {len(dets)} 个框")
for box, conf, c in dets[:5]:
    print(f"      {CLASSES[c]:<8} conf={conf:.3f}  box=[{box[0]:.0f},{box[1]:.0f},{box[2]:.0f},{box[3]:.0f}]")

# 4. 保存可视化结果
vis = draw(img.copy(), dets)
out_img = Path(__file__).parent / "onnx_result.jpg"
imwrite_unicode(out_img, vis)
print(f"\n[3] 可视化结果已保存: {out_img}")

# 5. 测速对比
print("\n[4] 速度对比（先预热 10 次，再测 50 次）")

# ONNX 测速
for _ in range(10):
    session.run(None, {input_name: tensor})
t0 = time.time()
N = 50
for _ in range(N):
    session.run(None, {input_name: tensor})
onnx_ms = (time.time() - t0) / N * 1000

print(f"    ONNX Runtime : {onnx_ms:.2f} ms/张  →  {1000/onnx_ms:.0f} FPS")

# PyTorch 测速（对比）
try:
    from ultralytics import YOLO
    import torch
    pt_model = YOLO(str(PT_PATH))
    pt_model.predict(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)  # 预热
    t0 = time.time()
    N2 = 20
    for _ in range(N2):
        pt_model.predict(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)
    pt_ms = (time.time() - t0) / N2 * 1000
    print(f"    PyTorch      : {pt_ms:.2f} ms/张  →  {1000/pt_ms:.0f} FPS")
    print(f"\n    ★ ONNX 相比 PyTorch: 快 {pt_ms/onnx_ms:.2f} 倍")
except Exception as e:
    print(f"    PyTorch 测速失败: {e}")

print("\n" + "=" * 70)
print("✅ 部署演示完成")
print("=" * 70)
print("""
  你现在验证了：
    ① .pt → .onnx 转换成功
    ② 脱离 ultralytics，只用 onnxruntime 就能推理
    ③ 自己实现了 NMS 后处理（ONNX 不提供）
    ④ 量化了速度提升

  简历可以写：
    "将 YOLOv8 模型导出为 ONNX，使用 ONNX Runtime 部署，
     单张推理 X ms（Y ms→Z ms，提速 N 倍）"
""")
