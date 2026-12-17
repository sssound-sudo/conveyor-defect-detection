"""
工业缺陷检测 · 精细分割 · 几何测量 一体化流水线

流程：
  图片 → YOLO 检测 → SAM 2.1 分割 → 几何测量 → 可视化 + JSON 报告

环境要求：
  ultralytics >= 8.4（含 SAM 2.1 + YOLOE）
  有 GPU 更好（CPU 也能跑，慢）

用法（Kaggle / 本地均可）：
  python sam2_pipeline.py --images /kaggle/input/.../val/images --limit 10
  python sam2_pipeline.py --images ./my_images --out ./output

参数：
  --images   图片目录（或单张图片路径）
  --yolo     YOLO 权重路径（不传则自动在 /kaggle/input 里找 *.pt）
  --sam      SAM 模型名（默认 sam2.1_b.pt）
  --limit    最多处理几张图（默认 10）
  --conf     YOLO 置信度阈值（默认 0.30）
  --iou      YOLO NMS IoU 阈值（默认 0.30，抑制嵌套框）
  --out      输出目录（默认 ./sam2_output）
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

# ==================== 参数 ====================
DEFAULT_SAM = "sam2.1_b.pt"


# ==================== 工具 ====================
def imread_unicode(path):
    """支持中文路径的读图"""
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


def find_yolo_weights(explicit=None):
    """找 YOLO 权重"""
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        raise FileNotFoundError(explicit)

    # 在常见位置找（排除 sam / yoloe）
    for root in [Path("/kaggle/input"), Path(".")]:
        if root.exists():
            for p in root.rglob("*.pt"):
                if "sam" not in p.name.lower() and "yoloe" not in p.name.lower():
                    return p
    raise FileNotFoundError("没找到 YOLO 权重，请用 --yolo 指定")


def mask_iou(a, b):
    inter = (a & b).sum()
    union = (a | b).sum()
    return float(inter) / (float(union) + 1e-9)


def mask_ioa(a, b):
    """交集 / 较小面积（嵌套场景用）"""
    inter = (a & b).sum()
    return float(inter) / (float(min(a.sum(), b.sum())) + 1e-9)


def dedup_containment(masks, ioa_thres=0.8):
    """嵌套去重：如果 A 被 B 包含 > ioa_thres，删掉较小的那个"""
    n = len(masks)
    areas = [int(m.sum()) for m in masks]
    drop = set()
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if mask_ioa(masks[i], masks[j]) > ioa_thres:
                if areas[j] <= areas[i]:
                    drop.add(j)
                else:
                    drop.add(i)
    return [k for k in range(n) if k not in drop]


def measure_mask(mask):
    """对一个 bool mask 做几何测量"""
    m = mask.astype(np.uint8)
    area = int(m.sum())
    if area == 0:
        return None

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)

    # 最小外接旋转矩形 → 长边/短边/朝向
    (cx, cy), (rw, rh), angle = cv2.minAreaRect(cnt)
    length = float(max(rw, rh))
    width = float(min(rw, rh))

    # 最大内切圆直径 = 最大宽度（对细长/裂缝类目标最有意义）
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    max_width = float(dist.max()) * 2.0

    perim = float(cv2.arcLength(cnt, True))

    return dict(
        area_px=area,
        length_px=round(length, 1),
        width_px=round(width, 1),
        max_width_px=round(max_width, 1),
        aspect=round(length / (width + 1e-6), 2),
        perimeter_px=round(perim, 1),
        centroid=[round(float(cx), 1), round(float(cy), 1)],
        orientation_deg=round(float(angle), 1),
    )


# ==================== 主流程 ====================
def process_image(img_path, yolo, sam, conf, iou, dedup=True):
    """对单张图：检测 → 分割 → 测量 → 返回结果"""
    t0 = time.time()

    # ① YOLO 检测
    det = yolo(str(img_path), conf=conf, iou=iou, agnostic_nms=True, verbose=False)[0]
    boxes = det.boxes.xyxy.cpu().numpy() if det.boxes is not None else np.zeros((0, 4))
    cls_ids = det.boxes.cls.cpu().numpy().astype(int) if det.boxes is not None else []
    confs = det.boxes.conf.cpu().numpy() if det.boxes is not None else []
    names = det.names

    if len(boxes) == 0:
        return dict(image=str(img_path), detections=[], time_s=round(time.time()-t0, 2)), None

    # ② SAM 2.1 分割（用检测框当 prompt）
    res = sam(str(img_path), bboxes=boxes.tolist())[0]
    if res.masks is None or len(res.masks.data) == 0:
        return dict(image=str(img_path), detections=[], time_s=round(time.time()-t0, 2)), res

    masks = res.masks.data.cpu().numpy()   # (N, H, W) bool

    # ③ 可选：嵌套去重（IoA）
    if dedup and len(masks) > 1:
        keep = dedup_containment(masks)
        masks = masks[keep]
        boxes = boxes[keep]
        cls_ids = cls_ids[keep]
        confs = confs[keep]

    # ④ 测量
    dets = []
    for i in range(len(masks)):
        m = measure_mask(masks[i])
        if m is None:
            continue
        m.update(
            class_name=str(names[int(cls_ids[i])]),
            conf=round(float(confs[i]), 3),
            box=[round(float(v), 1) for v in boxes[i]],
        )
        dets.append(m)

    return dict(
        image=str(img_path),
        n_detections=len(dets),
        detections=dets,
        time_s=round(time.time() - t0, 2),
    ), res


def draw_measurements(res, dets):
    """在可视化图上加测量标注"""
    vis = res.plot()   # BGR
    for i, d in enumerate(dets):
        x1, y1 = int(d["centroid"][0]), int(d["centroid"][1])
        text = f"A={d['area_px']} L={d['length_px']:.0f} W={d['max_width_px']:.0f}"
        cv2.putText(vis, text, (max(5, x1 - 60), min(vis.shape[0] - 8, y1 + 25)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
        cv2.putText(vis, text, (max(5, x1 - 60), min(vis.shape[0] - 8, y1 + 25)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="图片目录 或 单张图片路径")
    ap.add_argument("--yolo", default=None, help="YOLO 权重路径")
    ap.add_argument("--sam", default=DEFAULT_SAM)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--iou", type=float, default=0.30)
    ap.add_argument("--out", default="./sam2_output")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("工业缺陷检测 · 分割 · 测量 一体化流水线")
    print("=" * 74)

    # 找图片
    p = Path(args.images)
    if p.is_file():
        imgs = [p]
    else:
        imgs = sorted(list(p.glob("*.jpg")) + list(p.glob("*.jpeg")) + list(p.glob("*.png")))
    imgs = imgs[: args.limit]
    print(f"图片: {len(imgs)} 张")

    # 找权重
    yolo_path = find_yolo_weights(args.yolo)
    print(f"YOLO 权重: {yolo_path.name}")
    print(f"SAM 模型 : {args.sam}")

    from ultralytics import YOLO, SAM

    yolo = YOLO(str(yolo_path))
    sam = SAM(args.sam)

    all_results = []
    for i, img in enumerate(imgs, 1):
        print(f"\n[{i}/{len(imgs)}] {img.name}")
        r, res = process_image(img, yolo, sam, args.conf, args.iou)

        if r.get("n_detections", 0) > 0 and res is not None:
            vis = draw_measurements(res, r["detections"])
            vis_path = out_dir / f"vis_{img.stem[:40]}.jpg"
            imwrite_unicode(vis_path, vis)
            print(f"  检测 {r['n_detections']} 个, 耗时 {r['time_s']}s -> {vis_path.name}")
            for d in r["detections"]:
                print(f"    {d['class_name']:<8} conf={d['conf']:.3f}  "
                      f"面积={d['area_px']} 长={d['length_px']:.0f} 宽={d['max_width_px']:.0f} "
                      f"长宽比={d['aspect']:.1f}")
        else:
            print(f"  无检测")

        all_results.append(r)

    # 保存报告
    report = {
        "config": dict(conf=args.conf, iou=args.iou, sam=args.sam,
                       yolo=str(yolo_path.name), limit=args.limit),
        "results": all_results,
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 汇总 CSV
    csv_rows = []
    for r in all_results:
        for d in r.get("detections", []):
            csv_rows.append(dict(
                image=Path(r["image"]).name,
                class_name=d["class_name"], conf=d["conf"],
                area_px=d["area_px"], length_px=d["length_px"],
                width_px=d["width_px"], max_width_px=d["max_width_px"],
                aspect=d["aspect"], orientation_deg=d["orientation_deg"],
            ))

    if csv_rows:
        with open(out_dir / "detections.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

    print("\n" + "=" * 74)
    print("完成")
    print("=" * 74)
    print(f"  结果目录: {out_dir}")
    print(f"  report.json: {out_dir/'report.json'}")
    if csv_rows:
        print(f"  detections.csv: {out_dir/'detections.csv'}  ({len(csv_rows)} 行)")
    total = sum(r.get("n_detections", 0) for r in all_results)
    print(f"  总计检测: {total} 个目标 / {len(all_results)} 张图")


if __name__ == "__main__":
    main()
