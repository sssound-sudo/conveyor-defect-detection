# 煤炭传送带异物破损检测系统

> YOLOv8 检测 · ONNX 部署 · SAM 2.1 分割 · 几何测量 · VLM 巡检报告 · 视频流实时报警

**4 类缺陷**（异物 foreign / 堵塞 block / 裂纹 crack / 孔洞 hole）｜ **2263 张自建数据**｜ **13,987 个标注框**
**mAP50 54.3% → 75.4%（+21.1 点）**｜ **ONNX CPU 26 FPS**｜ **像素级分割测量**｜ **AI 巡检报告 + Streamlit Web**

---

## 一、核心结果

### 1. 检测优化（YOLOv8）

| 实验 | 配置 | mAP50 | Recall | Precision |
|---|---|---|---|---|
| 基线 | YOLOv8n, 50 epochs | 54.3% | 52.4% | 66.5% |
| **优化** | **YOLOv8s, 150 epochs** | **75.4%** | **68.8%** | **83.1%** |
| P2 + 过采样 | YOLOv8s-P2 + oversample | 76.2% | 68.6% | 84.4% |
| YOLOE 零样本 | 2025 开放词汇模型, 0 标注 | 0.38% | 9.8% | 1.7% |

### 2. 部署与分割测量

| 能力 | 结果 |
|---|---|
| ONNX 导出 + onnxruntime 独立推理 | CPU 38.9ms → **26 FPS**（比 PyTorch 快 1.51×）|
| 视频流实时检测 + 报警 | IOU 跟踪 + 5 帧防抖 + 去重 + 截图 + CSV 日志 |
| SAM 2.1 分割 | 48 检测 → **48 mask**（val 5 张图，100% 对应）|
| 掩码几何测量 | 面积 / 长边 / 短边 / **最大宽度** / 长宽比 / 朝向 |

### 3. VLM 巡检报告（大模型落地）

| 能力 | 结果 |
|---|---|
| 检测 → 掩码测量 → 规则统计 → AI 写报告 | 一条命令产出 `report.md` |
| 三组对照（A 只给数据 / B 数据+图 / C 只看图）| **VLM 只适合写报告，不适合做视觉判断** |
| Web 界面 | Streamlit 上传→检测→标注图→明细表→报告→下载 |
| 幻觉防护 | 不给图 + 严格 prompt + 数字全部由代码算 |

---

## 二、技术路线

```
输入图片 / 视频流
      │
      ▼
┌──────────────────────────────────────────────┐
│ ① YOLOv8s 检测  → 框 + 类别 + 置信度           │
└──────────────────────────────────────────────┘
      │
      ▼
┌──────────────────────────────────────────────┐
│ ② SAM 2.1 分割（用检测框作 box prompt）→ mask  │
└──────────────────────────────────────────────┘
      │
      ▼
┌──────────────────────────────────────────────┐
│ ③ OpenCV 掩码几何测量                         │
│    面积 / 旋转矩形 / 最大内切圆直径 / 长宽比    │
└──────────────────────────────────────────────┘
      │
      ▼
┌──────────────────────────────────────────────┐
│ ④ 可视化 + JSON/CSV 报告 + 报警（防抖/去重）   │
└──────────────────────────────────────────────┘
```

**另有独立的 ONNX 部署链路**：`.pt → .onnx → onnxruntime`（预处理 / NMS / 坐标还原全部手写）。

---

## 三、目录结构

```
conveyor-defect-detection/
├── 01_data/                 数据统计、数据集打包
│   ├── data_stats.py        类别分布、尺寸分布、每图目标数
│   └── make_kaggle_zip.py   打包 Kaggle 数据集（正斜杠路径）
├── 02_train/                训练与对比实验
│   ├── train_yolov8s.py     实验 2：YOLOv8s 150 轮（主结果）
│   ├── train_p2_oversample.py 实验 3：P2 头 + 少数类过采样
│   ├── yoloe_zeroshot.py    实验 4：YOLOE 零样本开放词汇
│   └── conf_threshold_exp.py  实验 1：conf 阈值对 P/R 的影响
├── 03_deploy/               ONNX 部署（不依赖 ultralytics 推理）
│   ├── export_onnx.py       .pt → .onnx
│   └── infer_onnx.py        onnxruntime 推理 + 手写 NMS + 测速
├── 04_detect_measure/       检测 → 测量 → 报警
│   ├── pipeline_detect_measure.py  批量检测 + 尺寸换算 + JSON 报告
│   ├── video_stream_detect.py      视频流实时检测（FPS/跳帧/截图）
│   └── industrial_detect.py        工业级报警（IOU 跟踪+防抖+CSV日志）
├── 05_sam2/                 SAM 2.1 分割测量
│   └── sam2_pipeline.py     检测 → 分割 → 几何测量 → 报告
├── 06_geometry/             几何视觉（标定 / 单应 / 测距）
│   ├── geo_01_make_chessboard.py
│   ├── geo_02_calibrate.py
│   ├── geo_03_perspective.py
│   ├── geo_04_homography_math.py
│   ├── geo_05_affine_vs_perspective.py
│   └── geo_06_estimate_distance.py
├── 07_vlm_report/           VLM 巡检报告系统（大模型落地）
│   ├── inspect_report.py    检测→分割→统计→GLM 写报告（CLI）
│   ├── app.py               Streamlit Web 界面
│   ├── vlm_report_demo.py   三组对照实验
│   └── sample_output/       报告样例
├── docs/
│   ├── 实验记录.md           完整实验记录（0~6 号实验）
│   ├── vlm_report_experiment.md  VLM 三组对照实验
│   ├── vlm_experiment_raw.md 三组报告原文
│   └── p2_oversample_experiment.md
├── figures/                 结果可视化
├── requirements.txt
└── README.md
```

---

## 四、结果可视化

### ONNX 部署推理结果（CPU，26 FPS）

![ONNX 推理结果](figures/onnx_detect_result.jpg)

### 仿射 vs 透视：为什么必须用单应矩阵（4 点）

![仿射 vs 透视](figures/affine_vs_perspective.jpg)

> 左：原图（矩形）→ 斜拍（梯形）→ 仿射还原失败（右下角对不上）
> 右：透视还原成功（4 点单应矩阵）

### 视频流实时检测

![视频流截图](figures/video_stream_screenshot.jpg)

### SAM 2.1 掩码 + 中文标签（VLM 巡检系统的标注输出）

![SAM 掩码标注](figures/vlm_mask_annotated.jpg)

> 橙色 = SAM 2.1 mask，绿色 = YOLO 框，中文标签用 PIL 绘制
> （`cv2.putText` 不支持中文，会全是 `???`）

---

## 五、实验结论（要点）

### 实验 1：conf 阈值实验

- conf 0.25 → 0.15：Recall +2.6 点（0.524→0.550），Precision −3.0 点
- **mAP50 几乎不变（±2 点内）** → 验证"mAP 与阈值无关"
- **结论**：调阈值治不了根本漏检（模型没产生候选框）

### 实验 2：YOLOv8s 150 轮（主结果）

- mAP50 54.3% → **75.4%（+21.1）**，Recall +16.4，Precision +16.6
- 训练曲线：loss 与 mAP 仍在上升 → 原本是**欠拟合**（不是过拟合）

### 实验 3：P2 头 + 过采样

- hole 类 mAP50 0.482 → **0.551（+6.9）**，Recall 0.376 → **0.456（+8.0）**
- 但整体 mAP50 仅 +0.8，mAP50-95 反而 −1.2，推理 5.5ms → 15.0ms（慢 2.7 倍）
- 副作用：block 类 Recall −6.3（过采样改变类别分布，模型对多数类变保守）
- **结论**：对 rare 类有效，但整体性价比不高 → 交付版本选实验 2

### 实验 4：YOLOE 零样本（2025 开放词汇）

- **mAP50 = 0.0038**（vs 微调 75.4%）——差距约 200 倍
- 单图 predict 检出 0 个目标（不是检错，是检不出）
- **归因（三重鸿沟）**：
  1. **领域鸿沟**：工业现场为灰度/低对比度/高噪声图像，与 CLIP 自然图像分布差异巨大
  2. **语义鸿沟**：`block`（堵塞）、`foreign object`（异物）在自然语言中无对应概念
  3. **小目标**：hole 约 9×9 像素
- **结论**：工业细粒度缺陷检测仍需领域标注微调

### 实验 5：SAM 2.1 分割 + 掩码测量

- val 5 张图：**48 检测 → 48 mask**，单图 ~0.3s（T4）
- **发现**：YOLO 的 NMS（IoU 0.45）对**嵌套框**失效 → 改用 `iou=0.3 + agnostic_nms` + IoA 兜底
  - IoA（交集/较小面积）而非 IoU —— IoU 对嵌套会被大框稀释
- **细长目标例子**：框 61×96（长宽比 1.6）vs mask 旋转矩形 91×22（**4.1:1**）
  → SAM 纠正了"框说它是方形"的误判；框面积是 mask 的 4.3 倍（高估 334%）

### 实验 6：几何视觉（单应 / 测距）

- 仿射（3 点）**无法**把梯形还原成矩形；透视（4 点）可以
- 单目测距两法：① 相机高度 + 俯角 ② 已知参照物 `Z = f·X/w`
- 局限：**单目无法直接知道 Z**；越远越不准

### 实验 7：VLM 巡检报告（大模型落地）

三组对照 + GT 核对：

| 组 | 输入 | 结果 |
|---|---|---|
| A | 只给检测结果 | 结构完整、无错误（偏模板化）|
| B | 检测结果 + 图 | **4 个位置描述全错**（VLM 编位置）|
| C | 只看图 | **幻觉**：说存在裂纹/孔洞/异物（GT 全是 block）|

- **结论**：VLM 适合写报告（语言组织），不适合做视觉判断
- **最终方案**：数字由代码算（YOLO + SAM + OpenCV + 规则），VLM 只把"事实清单"写成中文（**不给图**）
- **幻觉防护**：严格 prompt（"只能用我提供的数据 / 不要描述你看到的 / 数字必须一致"）
- **产品化**：`inspect_report.py`（CLI）+ `app.py`（Streamlit）

---

## 六、工程踩坑记录（可复现）

| 坑 | 解决 |
|---|---|
| Windows 打包 zip 用反斜杠 → Kaggle/Linux 解压失败 | 用 Python `zipfile` 写正斜杠 |
| numpy 2.x 无 `np.trapz` | `np.trapz = np.trapezoid` 补丁 |
| ONNX 导出缺 `onnxscript` | `pip install onnxscript` |
| OpenCV 读不了中文路径 | `np.fromfile` + `cv2.imdecode` |
| ONNX 输出比 .pt 大（11.6MB vs 6MB） | PT 是 zip 压缩，ONNX 是 protobuf 明文 |
| torch 2.11 最低 opset 18 | 老设备部署需注意运行库版本 |
| SAM 手写框落在空白 → 0 mask | 必须用 YOLO 真实检测框当 prompt |
| YOLO 嵌套框 NMS 失效 | `iou=0.3 + agnostic_nms=True`；IoA 去重兜底 |
| Kaggle session 重启后 pip 包消失 | 重新 `pip install -U ultralytics` |
| float32 不能 JSON 序列化 | 转 `float()` |

---

## 七、局限

| 局限 | 说明 |
|---|---|
| 尺寸单位是**像素** | 换算毫米需相机标定（`06_geometry` 有方法但未做实拍标定）|
| 数据为自建小样本（2263 张） | 跨场景泛化未验证 |
| SAM 2.1 较慢 | ~0.3s/张（T4）|
| 依赖 YOLO 报框 | YOLO 漏检的，SAM 补不上 |
| 推理仅 CPU 版 | TensorRT / INT8 未做 |

---

## 八、快速开始

### 环境

```bash
pip install -r requirements.txt
```

### 训练（Kaggle T4 推荐）

```bash
# 1) 上传数据集为 Kaggle Dataset，挂载后运行
python 02_train/train_yolov8s.py        # 实验 2：主结果
python 02_train/train_p2_oversample.py  # 实验 3
python 02_train/yoloe_zeroshot.py       # 实验 4
```

### 导出 ONNX + 推理

```bash
python 03_deploy/export_onnx.py    # 需要先改路径
python 03_deploy/infer_onnx.py
```

### 分割测量

```bash
python 05_sam2/sam2_pipeline.py --images /path/to/images --yolo best.pt --limit 5
```

### 视频流 + 报警

```bash
python 04_detect_measure/video_stream_detect.py            # 摄像头
python 04_detect_measure/industrial_detect.py --src video.mp4
```

### VLM 巡检报告（大模型）

```bash
# 需要：best.pt + sam2.1_t.pt（74MB）+ 智谱 API key（可选）
$env:ZHIPU_KEY="你的key"        # Windows（不填则降级为模板报告）
python 07_vlm_report/inspect_report.py --images <图片目录> --limit 5 --out ./inspection_out
streamlit run 07_vlm_report/app.py     # Web 界面
```

---

## 九、数据

- 2263 张 640×640 图像，13,987 个标注框
- 4 类：foreign（异物）、block（堵塞）、crack（裂纹）、hole（孔洞）
- 类别极度不平衡：block 76.3% vs crack 3.2% / hole 3.0%
- 目标尺寸跨度：hole 中位 1.41%（约 9×9 px）～ foreign 15.47%
- 数据集来源：自建（毕设项目）—— 原始数据未公开，仅代码开源

> 数据划分：train 1584 / val 452 / test 227

---

## 十、体会

1. **先诊断再调参**：数据统计 + 训练曲线 → 找出"类别不平衡 + 极小目标 + 欠拟合"三个根因
2. **控制变量**：实验 2 同时改了模型/轮数/优化器，严格说不是单变量消融（已记录）
3. **坏结果也是结果**：YOLOE 零样本的 0.38% 比任何"跑通了"更有信息量
4. **工程细节决定成败**：嵌套框 NMS、中文路径、opset 版本…… 模型之外全是坑
