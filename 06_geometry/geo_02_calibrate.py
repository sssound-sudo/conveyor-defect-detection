"""
几何视觉 · 第 2 步：相机标定（棋盘格 → 内参 + 畸变系数）

拍完照片后运行：python geo_02_calibrate.py

产出：
  calibration_result.json    ← 内参、畸变系数（给后续检测/测量程序用）
  undistort_demo.jpg         ← 去畸变前后对比图
"""
import json
import glob
from pathlib import Path

import cv2
import numpy as np

# ==================== 配置 ====================
# ★ 改成你放棋盘格照片的文件夹
IMAGES_DIR = Path(__file__).parent / "calib_images"

# ★ 棋盘格内角点数（必须和生成的棋盘格一致）
INNER_COLS = 9
INNER_ROWS = 6

# ★ 每个格子的实际边长（毫米）—— 打印后用尺子实测！
SQUARE_SIZE = 25.0

OUT_DIR = Path(__file__).parent


# ==================== 中文路径兼容 ====================
def imread_unicode(path):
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


def main():
    print("=" * 68)
    print("相机标定")
    print("=" * 68)
    print(f"  图片目录  : {IMAGES_DIR}")
    print(f"  内角点    : {INNER_COLS} × {INNER_ROWS}")
    print(f"  格子边长  : {SQUARE_SIZE} mm")

    if not IMAGES_DIR.exists():
        print(f"\n❌ 目录不存在: {IMAGES_DIR}")
        print("   请先创建该目录，把拍摄的棋盘格照片放进去")
        return

    exts = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
    files = []
    for e in exts:
        files.extend(IMAGES_DIR.glob(e))
    files = sorted(files)

    if len(files) < 10:
        print(f"\n⚠️  只有 {len(files)} 张图，建议至少 15 张（10 张是最低要求）")

    if not files:
        print(f"\n❌ {IMAGES_DIR} 里没有图片")
        return

    print(f"\n  找到 {len(files)} 张图片")

    # ---------- 准备世界坐标 ----------
    # 假设棋盘格在 Z=0 平面上，格子间距 SQUARE_SIZE
    pattern = (INNER_COLS, INNER_ROWS)
    objp = np.zeros((INNER_COLS * INNER_ROWS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:INNER_COLS, 0:INNER_ROWS].T.reshape(-1, 2) * SQUARE_SIZE

    objpoints = []   # 3D 世界坐标
    imgpoints = []   # 2D 图像坐标
    used_files = []
    failed_files = []

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    print("\n" + "-" * 68)
    print("逐张检测棋盘格角点")
    print("-" * 68)

    for i, f in enumerate(files, 1):
        img = imread_unicode(f)
        if img is None:
            failed_files.append((f.name, "读图失败"))
            print(f"  [{i:2d}/{len(files)}] {f.name:<40} ❌ 读图失败")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 找角点
        found, corners = cv2.findChessboardCorners(gray, pattern, None)

        if not found:
            failed_files.append((f.name, "没找到棋盘格"))
            print(f"  [{i:2d}/{len(files)}] {f.name:<40} ❌ 没找到棋盘格")
            continue

        # 亚像素精化（提高精度）
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        objpoints.append(objp)
        imgpoints.append(corners)
        used_files.append(f.name)
        print(f"  [{i:2d}/{len(files)}] {f.name:<40} ✅ 找到 {len(corners)} 个角点")

    print("-" * 68)
    print(f"  成功: {len(used_files)} 张    失败: {len(failed_files)} 张")

    if len(used_files) < 6:
        print(f"\n❌ 有效图片只有 {len(used_files)} 张，太少了（至少 6 张才能标定）")
        if failed_files:
            print("\n  失败原因汇总:")
            for name, why in failed_files[:5]:
                print(f"    {name}: {why}")
        return

    # ---------- 标定 ----------
    print("\n" + "=" * 68)
    print("开始标定 calibrateCamera")
    print("=" * 68)

    h, w = gray.shape[:2]
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, (w, h), None, None
    )

    print(f"\n  重投影误差 (RMS): {ret:.4f} 像素")
    if ret < 0.5:
        print("   评价: ✅ 优秀")
    elif ret < 1.0:
        print("   评价: 🟡 可接受")
    else:
        print("   评价: ❌ 偏差较大（图片太少/角度单一/棋盘格不平）")

    print(f"\n  内参矩阵 K:")
    print(f"    fx = {K[0,0]:.3f}")
    print(f"    fy = {K[1,1]:.3f}")
    print(f"    cx = {K[0,2]:.3f}   (图像中心应为 {w/2:.1f})")
    print(f"    cy = {K[1,2]:.3f}   (图像中心应为 {h/2:.1f})")
    print(f"\n  完整矩阵:")
    for row in K:
        print("    " + "  ".join(f"{v:10.3f}" for v in row))

    d = dist.ravel()
    print(f"\n  畸变系数:")
    names = ["k1", "k2", "p1", "p2", "k3"]
    for i, name in enumerate(names):
        if i < len(d):
            print(f"    {name} = {d[i]:+.6f}")
    if d[0] < 0:
        print("    → k1 为负 = 桶形畸变（广角镜头常见）")
    elif d[0] > 0:
        print("    → k1 为正 = 枕形畸变（长焦镜头常见）")

    # ---------- 保存结果 ----------
    result = {
        "image_size": [int(w), int(h)],
        "rmse": float(ret),
        "num_images": len(used_files),
        "camera_matrix": K.tolist(),
        "dist_coeffs": d.tolist(),
        "fx": float(K[0,0]),
        "fy": float(K[1,1]),
        "cx": float(K[0,2]),
        "cy": float(K[1,2]),
        "square_size_mm": SQUARE_SIZE,
        "pattern": [INNER_COLS, INNER_ROWS],
        "used_files": used_files,
    }
    json_path = OUT_DIR / "calibration_result.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  结果已保存: {json_path}")

    # ---------- 去畸变演示 ----------
    demo_file = IMAGES_DIR / used_files[0]
    demo_img = imread_unicode(demo_file)
    if demo_img is not None:
        undistorted = cv2.undistort(demo_img, K, dist)

        # 拼成对比图（左：原图，右：去畸变）
        hh, ww = demo_img.shape[:2]
        canvas = np.zeros((hh, ww * 2 + 10, 3), dtype=np.uint8)
        canvas[:, :ww] = demo_img
        canvas[:, ww + 10:] = undistorted
        cv2.putText(canvas, "ORIGINAL", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.putText(canvas, "UNDISTORTED", (ww + 20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        demo_out = OUT_DIR / "undistort_demo.jpg"
        imwrite_unicode(demo_out, canvas)
        print(f"  去畸变对比图: {demo_out}")

    # ---------- 像素 → 毫米 演示 ----------
    print("\n" + "=" * 68)
    print("像素 ↔ 毫米 换算（用标定得到的 fx）")
    print("=" * 68)
    fx = K[0, 0]
    print(f"""
  公式: X_mm = x_pixel × Z_mm / fx

  已知 fx = {fx:.1f}

  举例（假设目标距离相机 Z = 2000 mm）:
""")
    for x_px in [5, 10, 20, 50]:
        X_mm = x_px * 2000 / fx
        print(f"    图上 {x_px:2d} 像素  →  实际 {X_mm:6.2f} mm")

    print(f"""
  这就是把"检测框的像素尺寸"转成"裂缝实际宽度"的核心公式。

  注意：Z（距离）需要另外确定：
    - 单目相机不知道 Z
    - 工业上靠"相机固定安装 + 已知高度/角度"推算
""")
    print("=" * 68)
    print("✅ 标定完成")
    print("=" * 68)


if __name__ == "__main__":
    main()
