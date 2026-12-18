r"""
传送带缺陷巡检报告生成器

一条命令：图片目录 → 巡检报告（markdown）

  图片
   ↓ ① YOLOv8 检测（本地）
   ↓ ② 统计汇总 + 风险分级（规则）
   ↓ ③ GLM 写报告（API，只给文字数据 —— 避免看图幻觉）
   ↓ ④ 输出 report.md + facts.json + 标注图

用法：
  $env:ZHIPU_KEY="你的key"
  python inspect_report.py --images D:\...\val\images --limit 10 --out ./inspection_out

  没有 API key 也能用：自动降级为「模板报告」（不调用模型）
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# ---------- 类别中文名 ----------
CN = {"foreign": "异物", "block": "物料堆积", "crack": "裂纹", "hole": "孔洞"}
RISK_ORDER = {"高": 3, "中": 2, "低": 1, "无": 0}

ZHIPU_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
ZHIPU_KEY = os.environ.get("ZHIPU_KEY", "").strip()


# ============================================================
# 工具
# ============================================================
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


def measure_mask(mask):
    """
    对 bool mask (H,W) 做几何测量（SAM 2.1 分割结果）：
      面积 = 像素数
      长边/短边 = 最小外接旋转矩形（minAreaRect）
      最大宽度 = 距离变换最大值 × 2（最大内切圆直径）
    """
    m = mask.astype(np.uint8)
    area = int(m.sum())
    if area == 0:
        return None
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)

    (cx, cy), (rw, rh), ang = cv2.minAreaRect(cnt)
    length, width = float(max(rw, rh)), float(min(rw, rh))

    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)   # 每个像素到最近边界的距离
    max_width = float(dist.max()) * 2.0               # 最大内切圆直径

    return dict(
        area_px=area,
        length_px=round(length, 1),
        width_px=round(width, 1),
        max_width_px=round(max_width, 1),
        aspect=round(length / (width + 1e-6), 2),
    )


def _load_cn_font(size=15):
    """加载中文字体（Windows 自带）；找不到返回 None"""
    try:
        from PIL import ImageFont
    except Exception:
        return None
    for fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
               r"C:\Windows\Fonts\simsun.ttc", r"C:\Windows\Fonts\msyhbd.ttc"):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    return None


def draw_result(img_path, dets, masks=None):
    """画 mask 叠加（橙）+ 检测框（绿）+ 类别标签（中文用 PIL 画）"""
    img = imread_unicode(img_path)
    if img is None:
        return None

    # ---- ① mask 叠加 ----
    if masks is not None:
        for mm in masks:
            m = mm.astype(bool)
            color = img.copy()
            color[m] = (0, 165, 255)          # 橙色 mask
            img = cv2.addWeighted(color, 0.45, img, 0.55, 0)

    # ---- ② 框 ----
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # ---- ③ 标签（PIL 画中文；失败则退化为英文 + cv2）----
    labels = [(int(round(d["box"][0])), int(round(d["box"][1])),
               f'{d["class_cn"]} {d["conf"]:.2f}', d["class_name"])
              for d in dets]

    font = _load_cn_font(15)
    if font is not None:
        try:
            from PIL import Image, ImageDraw
            pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil)
            for (x1, y1, txt_cn, _en) in labels:
                bb = draw.textbbox((0, 0), txt_cn, font=font)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
                ytxt = max(0, y1 - th - 8)
                draw.rectangle([x1, ytxt, x1 + tw + 8, ytxt + th + 6], fill=(0, 255, 0))
                draw.text((x1 + 4, ytxt + 2), txt_cn, font=font, fill=(0, 0, 0))
            img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            return img
        except Exception:
            pass

    # 退化：英文 + cv2.putText
    for (x1, y1, _txt_cn, en) in labels:
        txt = f"{en} {[d for d in dets if int(round(d['box'][0])) == x1][0]['conf']:.2f}" \
            if any(int(round(d["box"][0])) == x1 for d in dets) else en
        cv2.putText(img, txt, (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return img


def grade_risk(n_defects, max_area_ratio):
    """风险分级规则（可调）"""
    if n_defects == 0:
        return "无"
    if n_defects >= 10 or max_area_ratio >= 0.05:
        return "高"
    if n_defects >= 3 or max_area_ratio >= 0.02:
        return "中"
    return "低"


# ============================================================
# ① 检测
# ============================================================
def detect_all(model, images, conf=0.30, sam=None):
    """
    逐张检测，返回 per-image 结果 + 标注图。

    sam: 传入 ultralytics SAM 模型时，用 YOLO 框作 prompt 做掩码分割，
         并补充 mask 几何测量（面积 / 长边 / 短边 / 最大宽度 / 长宽比）。
    """
    results = []
    for img_path in images:
        t0 = time.time()
        r = model(str(img_path), conf=conf, iou=0.3, agnostic_nms=True, verbose=False)[0]

        boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
        cls_ids = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else np.array([], int)
        confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.array([])

        h, w = r.orig_shape
        img_area = float(h * w)

        dets = []
        for b, c, cf in zip(boxes, cls_ids, confs):
            bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
            dets.append(dict(
                class_name=r.names[int(c)],
                class_cn=CN.get(r.names[int(c)], r.names[int(c)]),
                conf=round(float(cf), 3),
                box=[round(float(v), 1) for v in b],
                size_px=[round(bw, 1), round(bh, 1)],
                area_ratio=round(float(bw * bh / img_area), 4),
            ))

        # ---- SAM 2.1 掩码分割 + 几何测量 ----
        masks = None
        if sam is not None and len(dets) > 0:
            res = sam(str(img_path), bboxes=boxes.tolist())[0]
            if res.masks is not None and len(res.masks.data) > 0:
                masks = res.masks.data.cpu().numpy()      # (N, H, W) bool
                for i, mm in enumerate(masks):
                    if i >= len(dets):
                        break
                    info = measure_mask(mm)
                    if info:
                        dets[i].update(info)

        max_ratio = max((d["area_ratio"] for d in dets), default=0.0)
        risk = grade_risk(len(dets), max_ratio)

        vis = draw_result(img_path, dets, masks)

        results.append(dict(
            image=img_path.name,
            image_path=str(img_path),
            width=w, height=h,
            n_detections=len(dets),
            detections=dets,
            max_area_ratio=max_ratio,
            risk=risk,
            time_s=round(time.time() - t0, 2),
            _vis=vis,
        ))
    return results


# ============================================================
# ② 汇总统计
# ============================================================
def summarize(results):
    total_img = len(results)
    total_det = sum(r["n_detections"] for r in results)
    by_class = {}
    for r in results:
        for d in r["detections"]:
            by_class[d["class_cn"]] = by_class.get(d["class_cn"], 0) + 1

    risks = [r["risk"] for r in results]
    overall = max(risks, key=lambda x: RISK_ORDER[x]) if risks else "无"

    n_with = sum(1 for r in results if r["n_detections"] > 0)
    n_clean = total_img - n_with
    max_det = max((r["n_detections"] for r in results), default=0)

    # ---- 掩码测量汇总（有 SAM 时才有）----
    all_mask = [d for r in results for d in r["detections"] if "area_px" in d]
    mask_stats = None
    if all_mask:
        areas = [d["area_px"] for d in all_mask]
        widths = [d["max_width_px"] for d in all_mask]
        mask_stats = dict(
            n_masked=len(all_mask),
            max_area_px=max(areas),
            mean_area_px=round(sum(areas) / len(areas), 1),
            max_width_px=max(widths),
            mean_width_px=round(sum(widths) / len(widths), 1),
        )

    return dict(
        total_images=total_img,
        total_detections=total_det,
        images_with_defects=n_with,
        images_clean=n_clean,
        max_detections_in_one_image=max_det,
        by_class=by_class,
        overall_risk=overall,
        mask_stats=mask_stats,
    )


# ============================================================
# ③ VLM 写报告
# ============================================================
def build_facts(results, summary):
    """把统计结果整理成给模型看的"事实清单" """
    lines = []
    lines.append(f"巡检图片数：{summary['total_images']} 张")
    lines.append(f"发现缺陷总数：{summary['total_detections']} 个")
    lines.append(f"有缺陷图片：{summary['images_with_defects']} 张")
    lines.append(f"无缺陷图片：{summary['images_clean']} 张")
    lines.append(f"单图最多缺陷数：{summary['max_detections_in_one_image']} 个")
    lines.append(f"类别分布：{json.dumps(summary['by_class'], ensure_ascii=False)}")
    lines.append(f"总体风险等级：{summary['overall_risk']}")
    ms = summary.get("mask_stats")
    if ms:
        lines.append(f"掩码测量：最大单缺陷掩码面积 {ms['max_area_px']} 像素²，"
                     f"最大掩码宽度 {ms['max_width_px']} 像素，"
                     f"平均掩码面积 {ms['mean_area_px']} 像素²")
    lines.append("")
    lines.append("逐图明细：")
    for i, r in enumerate(results, 1):
        cls_count = {}
        for d in r["detections"]:
            cls_count[d["class_cn"]] = cls_count.get(d["class_cn"], 0) + 1
        cls_txt = "、".join(f"{k}×{v}" for k, v in cls_count.items()) or "无"
        mw = max((d.get("max_width_px", 0) for d in r["detections"]), default=0)
        mask_txt = f"｜最大掩码宽 {mw:.0f}px" if mw else ""
        lines.append(
            f"  {i}. {r['image'][:40]}｜缺陷 {r['n_detections']} 个（{cls_txt}）｜"
            f"最大占比 {r['max_area_ratio']*100:.1f}%{mask_txt}｜风险 {r['risk']}"
        )
    return "\n".join(lines)


SYSTEM_PROMPT = """你是一名工业巡检报告撰写员。
你会收到一份由「YOLO 缺陷检测系统」输出的检测数据。
你的任务：把这份数据写成一份简洁、专业、可直接交给巡检员的中文巡检报告。

严格要求：
1. 只能使用我提供的数据，绝对不能编造数据里没有的缺陷、数量、位置或尺寸。
2. 不要描述你在图片里看到什么（你没有看到图片）。
3. 数字必须与数据完全一致。
4. 不要给单位是"毫米/厘米"的尺寸（数据里只有像素数和占比）。
5. 报告结构：
   - 一、总体情况（图片数、缺陷总数、类别分布、风险等级）
   - 二、主要发现（哪些图缺陷最多，分别在什么数量级）
   - 三、处理建议（结合实际数据给出 2~4 条可执行建议）
6. 语气正式、简洁，控制在 300 字以内。"""


def call_vlm(facts_text, timeout=120):
    """调用 GLM 生成报告；失败返回 None（由调用方降级）"""
    if not ZHIPU_KEY:
        return None, "未设置 ZHIPU_KEY"

    import requests

    body = {
        "model": "glm-4-flash",     # 纯文本模型即可（不传图片）
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": facts_text},
        ],
    }
    try:
        r = requests.post(
            ZHIPU_URL,
            headers={"Authorization": f"Bearer {ZHIPU_KEY}", "Content-Type": "application/json"},
            json=body,
            timeout=timeout,
        )
        if r.status_code != 200:
            return None, f"HTTP {r.status_code}: {r.text[:200]}"
        data = r.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        if not content:
            return None, "空返回"
        return content, None
    except Exception as e:
        return None, str(e)


# ============================================================
# ④ 渲染报告
# ============================================================
def render_markdown(results, summary, ai_text, ai_error):
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    md = []
    md.append("# 传送带缺陷巡检报告")
    md.append("")
    md.append(f"**生成时间**：{now}　　**巡检图片**：{summary['total_images']} 张")
    md.append("")

    # 一、总览
    md.append("## 一、总体情况")
    md.append("")
    md.append("| 指标 | 数值 |")
    md.append("|---|---|")
    md.append(f"| 巡检图片数 | {summary['total_images']} 张 |")
    md.append(f"| 发现缺陷总数 | **{summary['total_detections']} 个** |")
    md.append(f"| 有缺陷图片 | {summary['images_with_defects']} 张 |")
    md.append(f"| 无缺陷图片 | {summary['images_clean']} 张 |")
    md.append(f"| 单图最多缺陷 | {summary['max_detections_in_one_image']} 个 |")
    md.append(f"| **总体风险等级** | **{summary['overall_risk']}** |")
    md.append("")

    if summary["by_class"]:
        md.append("**类别分布**：")
        md.append("")
        md.append("| 类别 | 数量 |")
        md.append("|---|---|")
        for k, v in sorted(summary["by_class"].items(), key=lambda x: -x[1]):
            md.append(f"| {k} | {v} |")
        md.append("")

    # 二、逐图明细
    md.append("## 二、逐图明细")
    md.append("")
    md.append("| # | 图片 | 缺陷数 | 最大占比 | 最大掩码宽(px) | 风险 |")
    md.append("|---|---|---|---|---|---|")
    for i, r in enumerate(results, 1):
        mw = max((d.get("max_width_px", 0) for d in r["detections"]), default=0)
        md.append(f"| {i} | {r['image'][:45]} | {r['n_detections']} | "
                  f"{r['max_area_ratio']*100:.1f}% | {mw:.0f} | {r['risk']} |")
    md.append("")

    # 二·补：掩码测量
    ms = summary.get("mask_stats")
    if ms:
        md.append("**掩码测量（SAM 2.1，单位：像素）**")
        md.append("")
        md.append("| 指标 | 数值 |")
        md.append("|---|---|")
        md.append(f"| 有掩码的缺陷 | {ms['n_masked']} 个 |")
        md.append(f"| 最大掩码面积 | {ms['max_area_px']} 像素² |")
        md.append(f"| 平均掩码面积 | {ms['mean_area_px']} 像素² |")
        md.append(f"| 最大掩码宽度 | {ms['max_width_px']} 像素 |")
        md.append(f"| 平均掩码宽度 | {ms['mean_width_px']} 像素 |")
        md.append("")

    # 三、AI 分析
    md.append("## 三、巡检分析（AI 生成）")
    md.append("")
    if ai_text:
        md.append(ai_text.strip())
    else:
        md.append(f"> ⚠️ AI 报告未生成（{ai_error}），以下为模板结论：")
        md.append("")
        md.append(f"- 本次巡检发现 {summary['total_detections']} 个缺陷，"
                  f"分布于 {summary['images_with_defects']} 张图片。")
        if summary["by_class"]:
            md.append("- 类别分布：" + "、".join(
                f"{k} {v} 个" for k, v in summary["by_class"].items()) + "。")
        md.append(f"- 总体风险等级：**{summary['overall_risk']}**。")
        md.append("- 建议：对高风险图片立即复核；定期清理传送带物料堆积。")
    md.append("")

    md.append("---")
    md.append("")
    md.append("## 附录")
    md.append("")
    md.append("- 检测模型：YOLOv8n（自建传送带缺陷数据集，mAP50 75.4%）")
    md.append("- 检测参数：conf=0.30, iou=0.30, agnostic_nms=True")
    md.append("- 分割模型：SAM 2.1（以检测框为 box prompt，仅提供掩码几何测量；不做检测）")
    md.append("- 风险规则：缺陷数 ≥10 或最大面积占比 ≥5% → 高；≥3 或 ≥2% → 中；其余 → 低")
    md.append("- 标注图：见 `annotated/` 目录（橙色 = SAM mask，绿色 = YOLO 框）")
    md.append("")

    return "\n".join(md)


# ============================================================
# 主流程
# ============================================================
def main():
    ap = argparse.ArgumentParser(description="传送带缺陷巡检报告生成器")
    ap.add_argument("--images", required=True, help="图片目录")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--weights", default=None, help="YOLO 权重路径（默认自动找）")
    ap.add_argument("--sam", default=None, help="SAM 权重路径（默认自动找 sam2.1_t.pt）")
    ap.add_argument("--no-mask", action="store_true", help="不做 SAM 掩码分割")
    ap.add_argument("--out", default="./inspection_out")
    ap.add_argument("--no-ai", action="store_true", help="不调用 API（纯模板报告）")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = out_dir / "annotated"
    ann_dir.mkdir(exist_ok=True)

    # 找图片
    img_dir = Path(args.images)
    images = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))[: args.limit]
    if not images:
        print(f"❌ 没找到图片: {img_dir}")
        sys.exit(1)
    print(f"巡检图片: {len(images)} 张")

    # 找权重
    weights = args.weights
    if not weights:
        cands = [
            r"D:\BaiduNetdiskDownload\yolo检测皮带机\煤炭传送带异物破损检测系统10\models\best.pt",
            "./best.pt",
        ]
        weights = next((c for c in cands if Path(c).exists()), None)
    if not weights:
        print("❌ 找不到 YOLO 权重，请用 --weights 指定")
        sys.exit(1)
    print(f"YOLO 权重: {weights}")

    from ultralytics import YOLO
    model = YOLO(weights)

    # SAM 2.1（可选：掩码分割 + 几何测量）
    sam_model = None
    sam_path = None
    if not args.no_mask:
        sam_cands = [args.sam] if args.sam else [
            str(Path(__file__).resolve().parent / "sam2.1_t.pt"),
            str(Path(__file__).resolve().parent / "sam2.1_b.pt"),
            "sam2.1_t.pt",
        ]
        sam_path = next((c for c in sam_cands if c and Path(c).exists()), None)
        if sam_path:
            from ultralytics import SAM
            print(f"SAM 权重: {sam_path}")
            sam_model = SAM(sam_path)
        else:
            print("⚠️ 未找到 SAM 权重 → 跳过分割（可用 --sam 指定）")

    print("\n[1/4] 逐张检测..." + ("（+ SAM 掩码分割）" if sam_model else ""))
    results = detect_all(model, images, conf=args.conf, sam=sam_model)

    # 保存标注图
    for r in results:
        if r["n_detections"] > 0:
            imwrite_unicode(ann_dir / r["image"], r["_vis"])
        r.pop("_vis", None)

    print(f"  完成: {sum(r['n_detections'] for r in results)} 个缺陷")

    print("\n[2/4] 统计汇总...")
    summary = summarize(results)

    print("\n[3/4] 生成报告...")
    facts_text = build_facts(results, summary)
    if args.no_ai:
        ai_text, ai_error = None, "已指定 --no-ai"
    else:
        ai_text, ai_error = call_vlm(facts_text)
        if ai_error:
            print(f"  ⚠️ AI 报告失败（{ai_error}）→ 用模板降级")
        else:
            print("  ✅ AI 报告生成成功")

    print("\n[4/4] 写出文件...")
    md = render_markdown(results, summary, ai_text, ai_error)
    (out_dir / "report.md").write_text(md, encoding="utf-8")

    facts = dict(
        generated_at=datetime.now().isoformat(timespec="seconds"),
        config=dict(conf=args.conf, iou=0.3, agnostic_nms=True, weights=str(weights),
                    sam=str(sam_path) if sam_path else None, mask=bool(sam_model)),
        summary=summary,
        results=[{k: v for k, v in r.items() if k != "_vis"} for r in results],
        ai_report=ai_text,
        ai_error=ai_error,
    )
    (out_dir / "facts.json").write_text(
        json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"✅ 巡检报告已生成: {out_dir / 'report.md'}")
    print(f"   结构化数据: {out_dir / 'facts.json'}")
    print(f"   标注图: {ann_dir}  ({sum(1 for r in results if r['n_detections']>0)} 张)")
    print(f"   总体风险: {summary['overall_risk']} | 缺陷总数: {summary['total_detections']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
