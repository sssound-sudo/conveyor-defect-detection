"""
传送带缺陷巡检系统 —— Streamlit Web 界面

启动：
  $env:ZHIPU_KEY="你的key"        （可选，不填也能用）
  streamlit run app.py

功能：
  · 上传多张巡检图片
  · YOLOv8 检测 → SAM 2.1 掩码分割 → 几何测量
  · 规则统计 + 风险分级
  · GLM 生成巡检报告
  · 下载 report.md / facts.json
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inspect_report as ir  # noqa: E402

# ============================================================
# 配置
# ============================================================
st.set_page_config(page_title="传送带缺陷巡检系统", page_icon="🏭", layout="wide")

HERE = Path(__file__).resolve().parent

WEIGHT_CANDIDATES = [
    r"D:\BaiduNetdiskDownload\yolo检测皮带机\煤炭传送带异物破损检测系统10\models\best.pt",
    "best.pt",
    "models/best.pt",
]

SAM_CANDIDATES = [
    str(HERE / "sam2.1_t.pt"),
    str(HERE / "sam2.1_b.pt"),
    "sam2.1_t.pt",
]


def find_weights():
    return next((c for c in WEIGHT_CANDIDATES if Path(c).exists()), None)


def find_sam():
    return next((c for c in SAM_CANDIDATES if Path(c).exists()), None)


@st.cache_resource
def load_model(weights):
    from ultralytics import YOLO
    return YOLO(weights)


@st.cache_resource
def load_sam(sam_path):
    from ultralytics import SAM
    return SAM(sam_path)


# ============================================================
# 侧边栏
# ============================================================
with st.sidebar:
    st.header("⚙️ 设置")
    api_key = st.text_input(
        "智谱 API Key（可选）", type="password",
        value=os.environ.get("ZHIPU_KEY", ""),
        help="不填也能用：自动降级为模板报告",
    )
    conf_th = st.slider("检测置信度阈值", 0.10, 0.90, 0.30, 0.05,
                        help="低 → 召回高但误报多；高 → 精准但漏检多")

    sam_path = find_sam()
    use_mask = st.checkbox("启用 SAM 掩码分割（面积/最大宽度）",
                           value=bool(sam_path),
                           help="CPU 上每张约 2 秒；需要 sam2.1_t.pt")
    use_ai = st.checkbox("用 AI 生成巡检报告", value=True)

    st.divider()
    st.caption("**检测**：YOLOv8n（自建传送带缺陷数据集，mAP50 75.4%）")
    st.caption("**分割**：SAM 2.1（框作 prompt，做掩码测量）")
    st.caption("**报告**：规则统计 + GLM-4-Flash（纯文本，不给图）")
    w = find_weights()
    st.caption("**YOLO 权重**：" + ("✅ " + Path(w).name if w else "❌ 未找到"))
    st.caption("**SAM 权重**：" + ("✅ " + Path(sam_path).name if sam_path else "❌ 未找到"))

# ============================================================
# 标题
# ============================================================
st.title("🏭 传送带缺陷巡检系统")
st.caption("YOLOv8 检测 → SAM 2.1 掩码测量 → 规则统计 → AI 巡检报告")

# ============================================================
# 上传
# ============================================================
uploaded = st.file_uploader(
    "上传巡检图片（可多张，jpg/png）",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
)

run = st.button("▶ 开始检测", type="primary", disabled=not uploaded)

if run and uploaded:
    weights = find_weights()
    if not weights:
        st.error("❌ 找不到 YOLO 权重（best.pt）")
        st.stop()

    model = load_model(weights)
    sam_model = None
    if use_mask and sam_path:
        sam_model = load_sam(sam_path)

    # 把上传的图片写到临时目录
    tmpdir = Path(tempfile.mkdtemp(prefix="inspect_"))
    paths = []
    with st.spinner("正在检测" + ("（含 SAM 分割）..." if sam_model else "...")):
        for i, f in enumerate(uploaded):
            arr = np.frombuffer(f.getvalue(), np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            p = tmpdir / f"{i:03d}.jpg"
            cv2.imencode(".jpg", img)[1].tofile(str(p))
            paths.append(p)

        results = ir.detect_all(model, paths, conf=conf_th, sam=sam_model)

    for r, f in zip(results, uploaded):
        r["image"] = f.name

    summary = ir.summarize(results)
    facts_text = ir.build_facts(results, summary)

    ai_text, ai_error = None, None
    if use_ai and api_key.strip():
        ir.ZHIPU_KEY = api_key.strip()
        with st.spinner("AI 正在撰写报告..."):
            ai_text, ai_error = ir.call_vlm(facts_text)
    else:
        ai_error = "未填 API Key" if use_ai else "已关闭 AI 报告"

    md = ir.render_markdown(results, summary, ai_text, ai_error)

    st.session_state["results"] = results
    st.session_state["summary"] = summary
    st.session_state["md"] = md
    st.session_state["ai_text"] = ai_text

# ============================================================
# 结果展示
# ============================================================
if "results" in st.session_state:
    results = st.session_state["results"]
    summary = st.session_state["summary"]

    # ---------- 指标卡 ----------
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("巡检图片", f"{summary['total_images']} 张")
    c2.metric("缺陷总数", f"{summary['total_detections']} 个")
    c3.metric("总体风险", summary["overall_risk"])
    c4.metric("有缺陷图片", f"{summary['images_with_defects']} 张")

    if summary["by_class"]:
        st.caption("类别分布：" + "　".join(
            f"**{k}** {v} 个" for k, v in summary["by_class"].items()))

    ms = summary.get("mask_stats")
    if ms:
        st.caption(
            f"SAM 掩码测量：最大面积 **{ms['max_area_px']} px²**　"
            f"平均面积 {ms['mean_area_px']} px²　"
            f"最大宽度 **{ms['max_width_px']} px**　"
            f"平均宽度 {ms['mean_width_px']} px"
        )

    st.divider()

    tab1, tab2, tab3 = st.tabs(["📷 检测结果", "📄 巡检报告", "📥 下载"])

    # ---------- Tab 1：检测结果 ----------
    with tab1:
        for r in results:
            with st.container(border=True):
                st.markdown(f"**{r['image']}**　·　缺陷 {r['n_detections']} 个　·　"
                            f"风险 {r['risk']}　·　最大占比 {r['max_area_ratio']*100:.1f}%")

                vis = r.get("_vis")
                if vis is not None:
                    st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
                             caption="检测结果（橙色 = SAM 掩码，绿色 = YOLO 框）",
                             width="stretch")

                if r["detections"]:
                    rows = []
                    for d in r["detections"]:
                        row = {
                            "类别": d["class_cn"],
                            "置信度": f"{d['conf']:.2f}",
                            "框(x1,y1,x2,y2)": ", ".join(f"{v:.0f}" for v in d["box"]),
                            "像素尺寸": f"{d['size_px'][0]:.0f}×{d['size_px'][1]:.0f}",
                            "面积占比": f"{d['area_ratio']*100:.1f}%",
                        }
                        if "area_px" in d:
                            row["掩码面积(px²)"] = d["area_px"]
                            row["最大宽度(px)"] = d["max_width_px"]
                        rows.append(row)
                    st.dataframe(rows, width="stretch", hide_index=True)
                else:
                    st.success("未检测到缺陷")

    # ---------- Tab 2：巡检报告 ----------
    with tab2:
        st.markdown(st.session_state["md"])

    # ---------- Tab 3：下载 ----------
    with tab3:
        st.download_button(
            "📄 下载 report.md",
            st.session_state["md"],
            file_name="report.md",
            mime="text/markdown",
        )
        facts = json.dumps(dict(
            summary=summary,
            results=[{k: v for k, v in r.items() if k != "_vis"} for r in results],
            ai_report=st.session_state.get("ai_text"),
        ), indent=2, ensure_ascii=False)
        st.download_button(
            "📊 下载 facts.json",
            facts,
            file_name="facts.json",
            mime="application/json",
        )

# ============================================================
# 空状态说明
# ============================================================
if not uploaded and "results" not in st.session_state:
    st.info("👆 请上传巡检图片，然后点「开始检测」")
    st.markdown("""
### 这个系统做什么

| 步骤 | 做什么 | 谁做的 |
|---|---|---|
| ① 检测 | 找传送带上的缺陷（物料堆积/异物/裂纹/孔洞） | YOLOv8 |
| ② 分割 | 每个缺陷的像素级 mask | SAM 2.1 |
| ③ 测量 | mask 面积 / 最大宽度 / 长宽比 | OpenCV |
| ④ 统计 | 数量、类别分布、最大面积占比、风险分级 | 规则 |
| ⑤ 报告 | 把统计结果写成巡检报告 | GLM |

**设计要点**：AI 只写文字、不看图 —— 避免"看图编造缺陷"（实验验证：VLM 看图会幻觉）。
AI 报告生成失败时自动降级为模板报告。
""")
