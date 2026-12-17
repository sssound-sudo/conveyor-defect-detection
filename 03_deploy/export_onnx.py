"""
部署第 1 步：把 PyTorch 模型 (.pt) 导出成 ONNX 格式

运行：python deploy_01_export.py

产出：
  best.onnx   ← 通用格式，任何语言都能加载
"""
import time
from pathlib import Path

MODEL = Path(r"D:\BaiduNetdiskDownload\yolo检测皮带机\煤炭传送带异物破损检测系统10\models\best.pt")
OUT_DIR = Path(r"C:\Users\HP\Documents\deepseek-harness\default-workspace\cv-13weeks\w3\deploy")

OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("步骤 1：加载 PyTorch 模型")
print("=" * 70)

from ultralytics import YOLO

model = YOLO(str(MODEL))
print(f"  模型: {MODEL.name}")
print(f"  类别: {model.names}")

print("\n" + "=" * 70)
print("步骤 2：导出 ONNX")
print("=" * 70)
print("""
  参数说明：
    format="onnx"   → 导出格式
    imgsz=640       → 输入尺寸（部署时也必须用 640）
    simplify=True   → 简化计算图（更快、更兼容）
    opset=12        → ONNX 版本（12 兼容性最好）
    dynamic=False   → 固定输入尺寸（部署更快）
""")

t0 = time.time()
onnx_path = model.export(
    format="onnx",
    imgsz=640,
    simplify=True,
    opset=12,
    dynamic=False,
)
print(f"\n  导出耗时: {time.time()-t0:.1f} 秒")
print(f"  产出文件: {onnx_path}")

# 复制到工作目录
import shutil
dst = OUT_DIR / "best.onnx"
shutil.copy2(onnx_path, dst)

pt_size = MODEL.stat().st_size / 1024 / 1024
onnx_size = dst.stat().st_size / 1024 / 1024
print("\n" + "=" * 70)
print("步骤 3：文件对比")
print("=" * 70)
print(f"  .pt    : {pt_size:.2f} MB")
print(f"  .onnx  : {onnx_size:.2f} MB")
print(f"  位置   : {dst}")

# 检查 ONNX 模型结构
try:
    import onnx
    m = onnx.load(str(dst))
    print("\n" + "=" * 70)
    print("步骤 4：ONNX 模型检查")
    print("=" * 70)
    print(f"  算子集版本: {m.opset_import[0].version}")
    print(f"  节点数量  : {len(m.graph.node)}")
    inp = m.graph.input[0]
    out = m.graph.output[0]
    def shape_of(t):
        return [d.dim_value if d.dim_value else d.dim_param for d in t.type.tensor_type.shape.dim]
    print(f"  输入      : {inp.name}  shape={shape_of(inp)}")
    print(f"  输出      : {out.name}  shape={shape_of(out)}")
    print("""
  ★ 注意输出的形状：
      (1, 4+nc, 8400)  = (batch, 4个框坐标+nc个类别, 8400个候选框)
      nc=4 时 → (1, 8, 8400)

  ★ ONNX 只输出【原始预测】，不含 NMS！
     部署时必须自己写后处理（下一步演示）
""")
except ImportError:
    print("\n  (onnx 库还没装好，跳过结构检查)")

print("=" * 70)
print("✅ 导出完成！下一步：运行 deploy_02_infer.py 做推理 + 测速")
print("=" * 70)
