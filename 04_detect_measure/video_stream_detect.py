"""
视频流实时检测（摄像头 / 视频文件 / RTSP 流）

运行：
  python video_stream_detect.py                    # 用电脑摄像头
  python video_stream_detect.py --src video.mp4    # 用视频文件
  python video_stream_detect.py --src rtsp://...   # 用 RTSP 流

按键：
  q      退出
  s      截图保存
  空格   暂停/继续

显示：
  左上角：实时 FPS
  右上角：检测目标数
"""
import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# ==================== 配置 ====================
ONNX_PATH = Path(r"C:\Users\HP\Documents\deepseek-harness\default-workspace\cv-13weeks\w3\deploy\best.onnx")
OUT_DIR = Path(__file__).parent
IMG_SIZE = 640
CONF_THRES = 0.30
IOU_THRES = 0.45
CLASSES = ["foreign", "block", "crack", "hole"]
COLORS = [(255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29)]
FPS_WINDOW = 30          # 滑动平均窗口


# ==================== 模型与后处理（复用之前的代码）====================
class Detector:
    def __init__(self, onnx_path):
        self.session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def _letterbox(self, img):
        h, w = img.shape[:2]
        scale = min(IMG_SIZE / h, IMG_SIZE / w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((IMG_SIZE, IMG_SIZE, 3), 114, dtype=np.uint8)
        top, left = (IMG_SIZE - nh) // 2, (IMG_SIZE - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, scale, (left, top)

    def _nms(self, boxes, scores):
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
            idx = np.where(iou <= IOU_THRES)[0]
            order = order[idx + 1]
        return keep

    def detect(self, img_bgr):
        padded, scale, pad = self._letterbox(img_bgr)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0

        output = self.session.run(None, {self.input_name: tensor})[0]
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
            keep = self._nms(boxes_xyxy[idx], conf[idx])
            for k in keep:
                i = idx[k]
                dets.append((boxes_xyxy[i], float(conf[i]), int(cls_id[i])))

        left, top = pad
        out = []
        for box, sc, c in dets:
            out.append((
                [(box[0] - left) / scale, (box[1] - top) / scale,
                 (box[2] - left) / scale, (box[3] - top) / scale],
                sc, c
            ))
        return out


def draw(img, dets, fps, frame_idx):
    for (x1, y1, x2, y2), conf, c in dets:
        color = COLORS[c % len(COLORS)]
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        label = f"{CLASSES[c]} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (int(x1), int(y1) - th - 4),
                      (int(x1) + tw, int(y1)), color, -1)
        cv2.putText(img, label, (int(x1), int(y1) - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # 左上角：FPS
    cv2.putText(img, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    # 右上角：目标数
    txt = f"Objects: {len(dets)}"
    (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.putText(img, txt, (img.shape[1] - tw - 10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    # 底部：帧号
    cv2.putText(img, f"frame {frame_idx}", (10, img.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=str, default="0",
                        help="视频源：0=摄像头, 文件路径, 或 rtsp://...")
    parser.add_argument("--skip", type=int, default=1,
                        help="跳帧：每 N 帧检测一次（1=每帧都检测）")
    args = parser.parse_args()

    # 解析视频源
    if args.src.isdigit():
        src = int(args.src)
        src_desc = f"摄像头 {src}"
    else:
        src = args.src
        src_desc = src

    print("=" * 72)
    print("视频流实时检测")
    print("=" * 72)
    print(f"  视频源  : {src_desc}")
    print(f"  模型    : {ONNX_PATH.name}")
    print(f"  跳帧    : 每 {args.skip} 帧检测一次")
    print(f"  置信度  : {CONF_THRES}")
    print("""
  按键：
    q      退出
    s      截图
    空格   暂停/继续
""")

    # 加载模型
    print("[1] 加载模型...")
    detector = Detector(ONNX_PATH)
    print("    OK")

    # 打开视频
    print("[2] 打开视频源...")
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"❌ 打不开: {src_desc}")
        print("   如果是摄像头，确认没有被其他程序占用")
        print("   如果是文件，确认路径正确")
        return
    print("    OK")

    # 减小缓冲（RTSP 用，降低延迟）
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    fps_buf = deque(maxlen=FPS_WINDOW)
    frame_idx = 0
    detections = []
    paused = False
    screenshot_idx = 0

    print("\n[3] 开始处理（按 q 退出）\n")

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("视频结束或读取失败")
                break
            frame_idx += 1

            t_start = time.time()

            # ★ 跳帧策略：只有满足条件才做检测
            if frame_idx % args.skip == 0:
                detections = detector.detect(frame)

            t_cost = time.time() - t_start
            if t_cost > 0:
                fps_buf.append(1.0 / t_cost)
            fps = sum(fps_buf) / len(fps_buf) if fps_buf else 0.0

            vis = draw(frame.copy(), detections, fps, frame_idx)
        else:
            vis = frame  # 暂停时显示静止画面

        cv2.imshow("Real-time Detection", vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n用户退出")
            break
        elif key == ord('s'):
            screenshot_idx += 1
            path = OUT_DIR / f"screenshot_{screenshot_idx}.jpg"
            ok, buf = cv2.imencode(".jpg", vis)
            if ok:
                buf.tofile(str(path))
            print(f"截图已保存: {path}")
        elif key == 32:      # 空格
            paused = not paused
            print("暂停" if paused else "继续")

    cap.release()
    cv2.destroyAllWindows()

    print("\n" + "=" * 72)
    print("总结")
    print("=" * 72)
    print(f"  处理帧数  : {frame_idx}")
    if fps_buf:
        print(f"  平均 FPS  : {sum(fps_buf)/len(fps_buf):.1f}")
    print("""
================================================================================
视频流的核心就 6 步
================================================================================

  cap = cv2.VideoCapture(src)      ← 打开视频源
  while True:
      ret, frame = cap.read()      ← 读一帧
      if not ret: break            ← 读完退出
      dets = detector.detect(frame)  ← 检测
      cv2.imshow("win", frame)     ← 显示
      if cv2.waitKey(1) & 0xFF == ord('q'): break   ← 按键
  cap.release()

================================================================================
三个性能优化点
================================================================================

  ① 跳帧（--skip N）
     模型慢于摄像头时，每 N 帧才检测一次
     显示流畅，检测频率降低

  ② 减小缓冲（cap.set(CAP_PROP_BUFFERSIZE, 1)）
     RTSP 流延迟大时用

  ③ waitKey(1) 而不是 waitKey(30)
     避免人为拖慢循环

================================================================================
""")
    print("=" * 72)


if __name__ == "__main__":
    main()
