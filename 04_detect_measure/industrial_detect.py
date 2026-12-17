"""
工业级检测 + 报警系统（视频流）

运行：
  python industrial_detect.py                      # 摄像头
  python industrial_detect.py --src video.mp4      # 视频文件
  python industrial_detect.py --src rtsp://...     # RTSP 流

核心新增（相比 video_stream_detect.py）：
  ① 简单 IOU 跟踪器（给每个目标一个 ID，跨帧关联）
  ② 报警防抖（连续 N 帧都检测到才确认，过滤误检）
  ③ 报警去重（同一个目标只报一次）
  ④ 报警截图 + CSV 日志
  ⑤ 画面显示报警状态

按键：
  q  退出    s  截图    空格 暂停
"""
import argparse
import csv
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# ==================== 配置 ====================
ONNX_PATH = Path(r"C:\Users\HP\Documents\deepseek-harness\default-workspace\cv-13weeks\w3\deploy\best.onnx")
BASE_DIR = Path(__file__).parent
ALARM_DIR = BASE_DIR / "alarms"
LOG_CSV = BASE_DIR / "alarm_log.csv"

IMG_SIZE = 640
CONF_THRES = 0.35          # 置信度阈值（比之前高，减少误检）
IOU_THRES = 0.45
CLASSES = ["foreign", "block", "crack", "hole"]
COLORS = [(255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29)]
COLOR_ALARM = (0, 0, 255)   # 已报警：红色
COLOR_PENDING = (0, 200, 255)  # 待确认：橙色

# ===== 报警参数 =====
CONFIRM_FRAMES = 5          # 同一个目标连续出现几帧才确认报警
TRACK_IOU_THRES = 0.3       # 跟踪匹配的 IOU 阈值
MAX_LOST = 15               # 目标消失多少帧后删除 track
FPS_WINDOW = 30


# ==================== IOU 工具 ====================
def box_iou(b1, b2):
    """两个框的 IoU，格式 [x1,y1,x2,y2]"""
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


# ==================== 极简跟踪器 ====================
class Track:
    def __init__(self, tid, box, cls, conf):
        self.tid = tid
        self.box = box
        self.cls = cls
        self.conf = conf
        self.hits = 1          # 连续命中次数
        self.lost = 0          # 连续丢失帧数
        self.alarmed = False   # 是否已报警过


class SimpleTracker:
    """
    极简 IOU 跟踪器：
      每帧把检测框和已有 track 做 IOU 匹配
      匹配上 → 更新 track（hits+1）
      没匹配上 → 新建 track
      连续 MAX_LOST 帧没匹配 → 删除 track
    """

    def __init__(self, iou_thres=TRACK_IOU_THRES, max_lost=MAX_LOST):
        self.tracks = []
        self.next_id = 1
        self.iou_thres = iou_thres
        self.max_lost = max_lost

    def update(self, dets):
        """dets: [(box, conf, cls), ...]  返回当前所有 track"""
        # 计算 IOU 矩阵
        n_t = len(self.tracks)
        n_d = len(dets)
        matched_tracks = set()
        matched_dets = set()

        if n_t > 0 and n_d > 0:
            iou_mat = np.zeros((n_t, n_d))
            for i, t in enumerate(self.tracks):
                for j, (box, conf, cls) in enumerate(dets):
                    # 只匹配同类
                    if t.cls == cls:
                        iou_mat[i, j] = box_iou(t.box, box)

            # 贪心匹配：每次取最大 IOU
            while True:
                idx = np.unravel_index(np.argmax(iou_mat), iou_mat.shape)
                best_iou = iou_mat[idx]
                if best_iou < self.iou_thres:
                    break
                ti, dj = idx
                # 更新 track
                box, conf, cls = dets[dj]
                self.tracks[ti].box = box
                self.tracks[ti].conf = conf
                self.tracks[ti].hits += 1
                self.tracks[ti].lost = 0
                matched_tracks.add(ti)
                matched_dets.add(dj)
                # 把这一行这一列置零，避免重复匹配
                iou_mat[ti, :] = 0
                iou_mat[:, dj] = 0

        # 未匹配的 track：lost+1
        for i, t in enumerate(self.tracks):
            if i not in matched_tracks:
                t.lost += 1

        # 未匹配的检测：新建 track
        for j, (box, conf, cls) in enumerate(dets):
            if j not in matched_dets:
                # ★ 注意参数顺序：Track(tid, box, cls, conf)
                self.tracks.append(Track(self.next_id, box, cls, conf))
                self.next_id += 1

        # 删除长时间丢失的 track
        self.tracks = [t for t in self.tracks if t.lost <= self.max_lost]

        return self.tracks


# ==================== 检测器（复用）====================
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

        res = []
        for c in np.unique(cls_id):
            idx = np.where(cls_id == c)[0]
            keep = self._nms(boxes_xyxy[idx], conf[idx])
            for k in keep:
                i = idx[k]
                res.append((boxes_xyxy[i], float(conf[i]), int(cls_id[i])))

        left, top = pad
        out = []
        for box, sc, c in res:
            out.append((
                [(box[0] - left) / scale, (box[1] - top) / scale,
                 (box[2] - left) / scale, (box[3] - top) / scale],
                sc, c
            ))
        return out


# ==================== 报警管理 ====================
class AlarmManager:
    """
    防抖 + 去重 + 记录

    防抖：同一个 track 的 hits >= CONFIRM_FRAMES 才算"确认"
    去重：每个 track 只报警一次（alarmed 标记）
    记录：报警时保存截图 + 写 CSV
    """

    def __init__(self, confirm_frames=CONFIRM_FRAMES):
        self.confirm_frames = confirm_frames
        self.alarm_count = 0
        self.csv_ready = False
        ALARM_DIR.mkdir(parents=True, exist_ok=True)

    def check(self, tracks, frame, frame_idx):
        """返回本帧新触发的报警列表"""
        new_alarms = []
        for t in tracks:
            # 已报警过 → 跳过（去重）
            if t.alarmed:
                continue
            # 命中次数不够 → 还没确认（防抖）
            if t.hits < self.confirm_frames:
                continue

            # ★ 确认报警
            t.alarmed = True
            self.alarm_count += 1
            ts = datetime.now()
            ts_str = ts.strftime("%Y%m%d_%H%M%S_%f")[:-3]

            # 保存截图（框出目标）
            snap = frame.copy()
            x1, y1, x2, y2 = [int(v) for v in t.box]
            cv2.rectangle(snap, (x1, y1), (x2, y2), COLOR_ALARM, 3)
            label = f"ALARM #{self.alarm_count} {CLASSES[t.cls]} {t.conf:.2f}"
            cv2.putText(snap, label, (max(0, x1), max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_ALARM, 2)
            snap_name = f"alarm_{ts_str}_id{t.tid}_{CLASSES[t.cls]}.jpg"
            snap_path = ALARM_DIR / snap_name
            ok, buf = cv2.imencode(".jpg", snap)
            if ok:
                buf.tofile(str(snap_path))

            # 写 CSV
            self._append_csv(
                ts_str,
                frame_idx,
                t.tid,
                CLASSES[t.cls],
                round(t.conf, 3),
                [round(float(v), 1) for v in t.box],
                snap_name,
            )

            new_alarms.append({
                "alarm_no": self.alarm_count,
                "track_id": t.tid,
                "class": CLASSES[t.cls],
                "conf": round(t.conf, 3),
                "snapshot": snap_name,
                "time": ts.strftime("%H:%M:%S"),
            })
        return new_alarms

    def _append_csv(self, ts, frame_idx, tid, cls_name, conf, box, snap_name):
        header = ["timestamp", "frame", "track_id", "class", "conf",
                  "x1", "y1", "x2", "y2", "snapshot"]
        need_header = not LOG_CSV.exists()
        with open(LOG_CSV, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            if need_header:
                w.writerow(header)
            w.writerow([ts, frame_idx, tid, cls_name, conf,
                        box[0], box[1], box[2], box[3], snap_name])


# ==================== 绘制 ====================
def draw_tracks(img, tracks, fps, alarm_count, new_alarms):
    for t in tracks:
        x1, y1, x2, y2 = [int(v) for v in t.box]
        if t.alarmed:
            color = COLOR_ALARM
            state = "ALARM"
        elif t.hits >= CONFIRM_FRAMES:
            color = (0, 255, 0)
            state = "OK"
        else:
            color = COLOR_PENDING
            state = f"check {t.hits}/{CONFIRM_FRAMES}"

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"#{t.tid} {CLASSES[t.cls]} {t.conf:.2f} [{state}]"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 4)),
                      (x1 + tw + 4, y1 + 2), color, -1)
        cv2.putText(img, label, (x1 + 2, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

    # 左上角：FPS + track 数
    cv2.putText(img, f"FPS: {fps:.1f}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(img, f"Tracks: {len(tracks)}", (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # 右上角：报警总数
    txt = f"ALARMS: {alarm_count}"
    (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.putText(img, txt, (img.shape[1] - tw - 12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    # 报警闪烁提示（画面中央上方）
    if new_alarms:
        cv2.putText(img, "!!! ALARM !!!", (img.shape[1] // 2 - 120, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)

    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=str, default="0")
    parser.add_argument("--skip", type=int, default=1)
    args = parser.parse_args()

    src = int(args.src) if args.src.isdigit() else args.src

    print("=" * 76)
    print("工业检测 + 报警系统")
    print("=" * 76)
    print(f"  视频源      : {src}")
    print(f"  模型        : {ONNX_PATH.name}")
    print(f"  置信度阈值  : {CONF_THRES}")
    print(f"  防抖帧数    : {CONFIRM_FRAMES}（连续出现几帧才报警）")
    print(f"  报警截图目录: {ALARM_DIR}")
    print(f"  日志文件    : {LOG_CSV}")
    print("""
  按键: q=退出  s=截图  空格=暂停

  报警逻辑：
    ① 每帧检测 → 用 IOU 跟踪器给目标分配 ID
    ② 同一个 ID 连续出现 CONFIRM_FRAMES 帧 → 确认（过滤偶发误检）
    ③ 确认后只报警一次（不会每帧都刷）
    ④ 报警时：保存截图 + 写 CSV 日志
""")

    print("[1] 加载模型...")
    detector = Detector(ONNX_PATH)
    print("    OK")

    print("[2] 打开视频源...")
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"❌ 打不开: {src}")
        return
    print("    OK")

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    tracker = SimpleTracker()
    alarm_mgr = AlarmManager()
    fps_buf = deque(maxlen=FPS_WINDOW)
    frame_idx = 0
    paused = False
    screenshot_idx = 0
    tracks = []

    print("\n[3] 开始运行（按 q 退出）\n")

    while True:
        new_alarms = []
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("视频结束")
                break
            frame_idx += 1

            t0 = time.time()
            if frame_idx % args.skip == 0:
                dets = detector.detect(frame)
                tracks = tracker.update(dets)
                new_alarms = alarm_mgr.check(tracks, frame, frame_idx)
                for a in new_alarms:
                    print(f"  🚨 报警#{a['alarm_no']}  帧{frame_idx}  "
                          f"track#{a['track_id']}  {a['class']}  conf={a['conf']}")
            t_cost = time.time() - t0
            if t_cost > 0:
                fps_buf.append(1.0 / t_cost)
            fps = sum(fps_buf) / len(fps_buf) if fps_buf else 0.0

            vis = draw_tracks(frame.copy(), tracks, fps,
                              alarm_mgr.alarm_count, new_alarms)
        else:
            vis = frame

        cv2.imshow("Industrial Detection + Alarm", vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            screenshot_idx += 1
            p = BASE_DIR / f"screenshot_{screenshot_idx}.jpg"
            ok, buf = cv2.imencode(".jpg", vis)
            if ok:
                buf.tofile(str(p))
            print(f"  截图: {p}")
        elif key == 32:
            paused = not paused
            print("  暂停" if paused else "  继续")

    cap.release()
    cv2.destroyAllWindows()

    print("\n" + "=" * 76)
    print("运行结束")
    print("=" * 76)
    print(f"  处理帧数  : {frame_idx}")
    if fps_buf:
        print(f"  平均 FPS  : {sum(fps_buf)/len(fps_buf):.1f}")
    print(f"  报警总数  : {alarm_mgr.alarm_count}")
    print(f"  报警截图  : {ALARM_DIR}")
    print(f"  报警日志  : {LOG_CSV}")
    print("""
================================================================================
这一版相比上一版多了什么
================================================================================

  ✅ IOU 跟踪器        → 给目标分配 ID，跨帧关联
  ✅ 防抖（连续N帧）    → 过滤偶发误检（单帧突然冒出来的假目标）
  ✅ 去重（只报一次）   → 同一个目标不会每帧刷屏
  ✅ 报警截图          → alarms/ 目录，带时间戳和类别
  ✅ CSV 日志          → 可导入 Excel 分析，含时间/帧号/ID/类别/置信度/框坐标
  ✅ 画面状态显示      → check 3/5（待确认）、OK（已确认）、ALARM（已报警）

================================================================================
这就是工业检测系统的"业务逻辑层"
================================================================================

  模型（YOLO）      → 只负责"看到什么、在哪"
  跟踪 + 防抖       → 负责"确认这不是误检"
  报警 + 记录       → 负责"通知人、留证据"

  三者缺一不可。只有模型，误报会让人崩溃。
""")
    print("=" * 76)


if __name__ == "__main__":
    main()
