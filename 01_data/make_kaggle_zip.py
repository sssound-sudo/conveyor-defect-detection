"""
把数据集打包成 Kaggle 可用的 zip（用正斜杠路径，Linux 兼容）

运行：python make_kaggle_zip.py
"""
import zipfile
from pathlib import Path

SRC = Path(r"D:\BaiduNetdiskDownload\yolo检测皮带机\煤炭传送带异物破损检测系统10\datasets\煤炭传送带异物破损检测数据集")
ZIP = Path(r"C:\Users\HP\Documents\deepseek-harness\default-workspace\cv-13weeks\w3\conveyor_dataset.zip")

ALLOWED = {".jpg", ".jpeg", ".png", ".txt", ".yaml"}

if ZIP.exists():
    ZIP.unlink()

n_images = 0
n_labels = 0

with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for split in ["train", "val", "test"]:
        for sub, counter in [("images", "img"), ("labels", "lbl")]:
            folder = SRC / split / sub
            if not folder.exists():
                print(f"⚠️  跳过不存在的目录: {folder}")
                continue
            for f in sorted(folder.iterdir()):
                if not f.is_file() or f.suffix.lower() not in ALLOWED:
                    continue
                # ★ 关键：用正斜杠拼路径
                arcname = f"{split}/{sub}/{f.name}"
                z.write(f, arcname)
                if counter == "img":
                    n_images += 1
                else:
                    n_labels += 1

    # data.yaml 放根目录
    z.write(SRC / "data.yaml", "data.yaml")

size_mb = ZIP.stat().st_size / 1024 / 1024
print("=" * 60)
print(f"打包完成: {ZIP}")
print(f"大小: {size_mb:.1f} MB")
print(f"图片: {n_images} 张")
print(f"标签: {n_labels} 个")
print("=" * 60)

# 验证路径格式
print("\n前 6 个条目（检查是否为正斜杠）:")
with zipfile.ZipFile(ZIP) as z:
    for name in z.namelist()[:6]:
        print("  ", name)
    has_backslash = any("\\" in n for n in z.namelist())
    print("\n是否含反斜杠:", "❌ 有" if has_backslash else "✅ 没有（Linux 兼容）")
