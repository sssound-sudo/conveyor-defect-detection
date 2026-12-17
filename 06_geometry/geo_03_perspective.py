"""
几何视觉 · 第 3 步：透视变换（单应矩阵）交互演示

运行：python geo_03_perspective.py

操作：
  1. 程序显示一张传送带图片
  2. 用鼠标【依次点击 4 个点】（顺序：左上 → 右上 → 右下 → 左下）
     —— 这 4 个点应该是一个"实际是矩形"的 4 个角
  3. 按 Enter / 空格 确认
  4. 程序输出鸟瞰图（正视图）并保存

按 r 键重置选点，按 q 键退出
"""
from pathlib import Path

import cv2
import numpy as np

# ==================== 配置 ====================
IMG_PATH = Path(r"D:\BaiduNetdiskDownload\yolo检测皮带机\煤炭传送带异物破损检测系统10\datasets\煤炭传送带异物破损检测数据集\val\images")

OUT_DIR = Path(__file__).parent
# 输出俯视图的尺寸（像素）
OUT_W, OUT_H = 800, 600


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


# ==================== 鼠标交互 ====================
points = []
img_display = None
img_orig = None


def on_mouse(event, x, y, flags, param):
    global points, img_display
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append((x, y))
        cv2.circle(img_display, (x, y), 6, (0, 0, 255), -1)
        cv2.putText(img_display, str(len(points)), (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        # 已选的点之间连线
        if len(points) > 1:
            cv2.line(img_display, points[-2], points[-1], (0, 255, 0), 2)
        if len(points) == 4:
            cv2.line(img_display, points[3], points[0], (0, 255, 0), 2)
        cv2.imshow("Click 4 points (TL, TR, BR, BL)", img_display)


def main():
    global points, img_display, img_orig

    # 找一张图
    if IMG_PATH.is_file():
        img_file = IMG_PATH
    else:
        imgs = sorted(IMG_PATH.glob("*.jpg"))
        if not imgs:
            print(f"❌ 没找到图片: {IMG_PATH}")
            return
        img_file = imgs[0]

    img_orig = imread_unicode(img_file)
    if img_orig is None:
        print(f"❌ 读图失败: {img_file}")
        return

    print("=" * 68)
    print("透视变换（单应矩阵）交互演示")
    print("=" * 68)
    print(f"  图片: {img_file.name}   尺寸: {img_orig.shape[1]}×{img_orig.shape[0]}")
    print("""
操作说明：
  用鼠标依次点击 4 个点，顺序必须是：
     ① 左上  ② 右上  ③ 右下  ④ 左下
  （这 4 个点应该是"实际是矩形"的 4 个角）

  按 Enter 或 空格 → 执行变换
  按 r             → 重置选点
  按 q             → 退出
""")

    h, w = img_orig.shape[:2]
    # 如果图太大，缩小显示
    scale = 1.0
    if w > 1200:
        scale = 1200 / w
        img_display = cv2.resize(img_orig, None, fx=scale, fy=scale)
    else:
        img_display = img_orig.copy()

    cv2.namedWindow("Click 4 points (TL, TR, BR, BL)", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("Click 4 points (TL, TR, BR, BL)", on_mouse)
    cv2.imshow("Click 4 points (TL, TR, BR, BL)", img_display)

    while True:
        key = cv2.waitKey(30) & 0xFF
        if key == 13 or key == 32:      # Enter / Space
            if len(points) != 4:
                print(f"  ⚠️  需要 4 个点，当前只有 {len(points)} 个")
                continue
            break
        elif key == ord('r'):
            points = []
            img_display = cv2.resize(img_orig, None, fx=scale, fy=scale) if scale != 1.0 else img_orig.copy()
            cv2.imshow("Click 4 points (TL, TR, BR, BL)", img_display)
            print("  已重置，请重新点 4 个点")
        elif key == ord('q') or key == 27:
            cv2.destroyAllWindows()
            print("  已退出")
            return

    cv2.destroyAllWindows()

    # 还原到原图坐标（考虑到显示时可能缩放过）
    src_pts = np.float32([(x / scale, y / scale) for x, y in points])
    print(f"\n  选中的 4 个点（原图坐标）:")
    labels = ["左上", "右上", "右下", "左下"]
    for lab, p in zip(labels, src_pts):
        print(f"    {lab}: ({p[0]:.0f}, {p[1]:.0f})")

    # 目标：正矩形
    dst_pts = np.float32([
        [0, 0],
        [OUT_W, 0],
        [OUT_W, OUT_H],
        [0, OUT_H],
    ])

    # ① 算单应矩阵
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    print(f"\n  单应矩阵 H:")
    for row in H:
        print("    " + "  ".join(f"{v:9.4f}" for v in row))

    # ② 透视变换
    warped = cv2.warpPerspective(img_orig, H, (OUT_W, OUT_H))

    # 保存
    out1 = OUT_DIR / "perspective_source.jpg"
    out2 = OUT_DIR / "perspective_result.jpg"
    imwrite_unicode(out1, img_orig)
    imwrite_unicode(out2, warped)

    # ③ 拼接对比图
    src_draw = img_orig.copy()
    for i in range(4):
        cv2.circle(src_draw, tuple(src_pts[i].astype(int)), 8, (0, 0, 255), -1)
        cv2.line(src_draw, tuple(src_pts[i].astype(int)),
                 tuple(src_pts[(i + 1) % 4].astype(int)), (0, 255, 0), 2)

    # 缩放到同高拼接
    hh = 500
    def resize_keep(img):
        r = hh / img.shape[0]
        return cv2.resize(img, None, fx=r, fy=r)
    a = resize_keep(src_draw)
    b = resize_keep(warped)
    canvas = np.zeros((hh, a.shape[1] + b.shape[1] + 15, 3), dtype=np.uint8)
    canvas[:, :a.shape[1]] = a
    canvas[:, a.shape[1] + 15:] = b
    cv2.putText(canvas, "ORIGINAL (trapezoid)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.putText(canvas, "WARPED (rectangle)", (a.shape[1] + 25, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    out3 = OUT_DIR / "perspective_compare.jpg"
    imwrite_unicode(out3, canvas)

    print(f"\n  结果已保存:")
    print(f"    原图:   {out1}")
    print(f"    俯视图: {out2}")
    print(f"    对比图: {out3}")

    # ==================== 关键：变换后怎么测尺寸 ====================
    print(f"""
{"=" * 68}
★ 变换后为什么能准确测尺寸？
{"=" * 68}

  变换前（梯形）：图上不同位置的 10 像素 = 不同的实际长度  ❌
  变换后（矩形）：图上 1 像素 = 固定的实际长度              ✅

  如果这 4 个点在现实中围成的是一个【已知尺寸】的矩形，比如 1m × 0.75m：

    实际宽 1000 mm  →  图像宽 {OUT_W} 像素
    →  横向比例 = 1000 / {OUT_W} = {1000/OUT_W:.3f} mm/像素

    实际高  750 mm  →  图像高 {OUT_H} 像素
    →  纵向比例 =  750 / {OUT_H} = {750/OUT_H:.3f} mm/像素

  然后检测出的裂缝宽度 x 像素 →  x × {1000/OUT_W:.3f} mm  ✅

  这就是"像素 → 毫米"的另一种做法（不需要相机内参！）
  代价：需要画面里有一个【已知尺寸的参照物】
""")
    print("=" * 68)
    print("✅ 完成")


if __name__ == "__main__":
    main()
