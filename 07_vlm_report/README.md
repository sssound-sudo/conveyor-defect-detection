# 07 · VLM 巡检报告生成系统

> YOLOv8 检测 → SAM 2.1 掩码测量 → 规则统计 → GLM 写巡检报告 → Streamlit Web 界面

**一句话**：把"检测结果"变成"可以直接交给巡检员的巡检报告"。

---

## 这个模块做什么

```
图片
 ↓ ① YOLOv8 检测 → 框 + 类别 + 置信度
 ↓ ② SAM 2.1 分割（框作 prompt）→ mask → 面积/最大宽度
 ↓ ③ 规则统计 → 数量/分布/最大占比 → 风险分级
 ↓ ④ GLM-4-Flash 写报告（只给文字数据，不给图）
 ↓ ⑤ 输出 report.md + facts.json + 标注图
```

**用法**：

```bash
# CLI
$env:ZHIPU_KEY="你的key"
python inspect_report.py --images D:\...\val\images --limit 10 --out ./inspection_out

# Web（Streamlit）
streamlit run app.py
```

**依赖**：
- YOLO 权重：`best.pt`（本仓库 02_train 训练出来的）
- SAM 权重：`sam2.1_t.pt`（约 74MB，ultralytics 资产）
- 智谱 API key（可选，不填自动降级为模板报告）

---

## 文件

| 文件 | 说明 |
|---|---|
| `inspect_report.py` | 核心引擎（检测→分割→统计→报告） |
| `app.py` | Streamlit Web 界面（上传→展示→下载） |
| `vlm_report_demo.py` | 三组对照实验（A 只给数据 / B 给数据+图 / C 只看图） |
| `vlm_api_test.py` | API 连通性测试 |
| `sample_output/report.md` | 实际生成的巡检报告样例 |

---

## 设计要点（面试可讲）

### 1. VLM 只写报告、**不看图**

三组对照实验的结论（见 `docs/vlm_report_experiment.md`）：

| 组 | 输入 | 结果 |
|---|---|---|
| A | 只给检测结果 | 报告结构完整、无错误（但偏模板化）|
| B | 检测结果 + 图 | **位置描述全错**（4 个位置都编错）、"与检测一致"式迎合 |
| C | 只看图 | **幻觉**：编造 GT 里不存在的类别（裂纹/孔洞/异物）|

→ **VLM 的强项是"语言组织"，不是"视觉判断"**
→ 所以最终方案：**A 路线**（数据给文字，不给图）+ 严格 prompt

### 2. 数字来自代码，不来自模型

- 统计 / 风险分级 / 面积测量：**Python 算**
- VLM 只负责把事实清单"写成通顺的中文"
- prompt 明确要求："只能使用我提供的数据，不能编造"

### 3. 风险分级用规则，不用模型

```python
def grade_risk(n_defects, max_area_ratio):
    if n_defects == 0: return "无"
    if n_defects >= 10 or max_area_ratio >= 0.05: return "高"
    if n_defects >= 3 or max_area_ratio >= 0.02: return "中"
    return "低"
```

**注意**：这组阈值是经验规则，**不是行业标准**，上线前需用业务数据校准。

### 4. 无 API key 也能用

```python
if not ZHIPU_KEY:
    return None, "未设置 ZHIPU_KEY"   # 上层自动降级成模板报告
```

### 5. SAM 2.1 接入

- `sam2.1_t.pt`（tiny，74MB）：CPU 上约 2s/张
- 用 YOLO 框作 box prompt → mask → `minAreaRect` 长宽 + `distanceTransform` 最大宽度
- 中文字体用 PIL 画（`cv2.putText` 不支持中文，会显示 `???`）

---

## 快速验证

```bash
# 1) API 是否通
$env:ZHIPU_KEY="你的key"
python vlm_api_test.py

# 2) 对照实验
python vlm_report_demo.py

# 3) 产品（CLI）
python inspect_report.py --images <图片目录> --limit 5 --out ./inspection_out

# 4) Web
streamlit run app.py
```

---

## 产物

| 文件 | 内容 |
|---|---|
| `report.md` | 巡检报告（总体情况 / 逐图明细 / 掩码测量 / AI 分析） |
| `facts.json` | 结构化数据 |
| `annotated/` | 标注图（橙色 = mask，绿色 = 框，中文标签） |

---

## 已知局限

| 局限 | 说明 |
|---|---|
| 风险规则未校准 | 阈值是经验值 |
| 报告模板化 | GLM-4-Flash 生成，建议人工复核后发布 |
| 只支持 4 类缺陷 | 由 YOLO 模型决定 |
| 尺寸单位是像素 | 无标定 → 无法给出毫米 |
| SAM 在 CPU 上慢 | ~2s/张（tiny 模型）|
