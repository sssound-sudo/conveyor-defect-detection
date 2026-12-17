"""
几何视觉 · 第 1 步：生成可打印的棋盘格标定板

运行：python geo_01_make_chessboard.py

产出：
  chessboard_9x6.png   ← 打印用（A4 横向，300 DPI）
  
使用说明：
  1. 用打印机按【实际大小 100%】打印（不要选"适应页面"！）
  2. 贴在一张平整的硬纸板上（不平会影响标定精度）
  3. 用尺子量一下某个格子的实际边长，填到标定脚本的 SQUARE_SIZE
"""
from pathlib import Path

import cv2
import numpy as np

# ==================== 配置 ====================
INNER_COLS = 9      # 横向内角点数
INNER_ROWS = 6      # 纵向内角点数
# 注意：内角点数 = 格子数 - 1
#      所以实际格子是 10 × 7 个

SQUARE_MM = 25.0    # 每个格子的边长（毫米）—— 打印后用尺子实测确认
DPI = 300           # 打印分辨率

OUT = Path(__file__).parent / "chessboard_9x6.png"


def make_chessboard():
    # 1 毫米 = DPI / 25.4 像素
    px_per_mm = DPI / 25.4
    square_px = int(round(SQUARE_MM * px_per_mm))

    n_cols = INNER_COLS + 1     # 10
    n_rows = INNER_ROWS + 1     # 7

    # 白底
    img = np.ones((n_rows * square_px, n_cols * square_px), dtype=np.uint8) * 255

    # 画黑格（棋盘格: (i+j) 为奇数的格子涂黑）
    for i in range(n_rows):
        for j in range(n_cols):
            if (i + j) % 2 == 0:
                y0, y1 = i * square_px, (i + 1) * square_px
                x0, x1 = j * square_px, (j + 1) * square_px
                img[y0:y1, x0:x1] = 0

    # 加一圈白边（打印时避免贴边）
    margin = square_px // 2
    img = cv2.copyMakeBorder(img, margin, margin, margin, margin,
                             cv2.BORDER_CONSTANT, value=255)

    cv2.imwrite(str(OUT), img)

    w_mm = img.shape[1] / px_per_mm
    h_mm = img.shape[0] / px_per_mm

    print("=" * 68)
    print("棋盘格生成完成")
    print("=" * 68)
    print(f"  文件      : {OUT}")
    print(f"  图像尺寸  : {img.shape[1]} × {img.shape[0]} 像素 (300 DPI)")
    print(f"  打印尺寸  : {w_mm:.0f} × {h_mm:.0f} mm")
    print(f"  内角点    : {INNER_COLS} × {INNER_ROWS}")
    print(f"  格子数    : {INNER_COLS+1} × {INNER_ROWS+1}")
    print(f"  格子边长  : {SQUARE_MM} mm")
    print()
    print("=" * 68)
    print("打印与拍摄注意事项")
    print("=" * 68)
    print("""
  ① 打印时选【实际大小 100%】，不要用"适应页面"（否则尺寸不准）
  ② 贴在平整的硬纸板/亚克力板上（纸弯曲会让标定误差变大）
  ③ 打印后用尺子【实测】一个格子的边长，和 25mm 对比
     - 如果差得多，把实测值填到 geo_02_calibrate.py 的 SQUARE_SIZE
  ④ 拍摄要求：
     - 15~20 张
     - 不同角度（倾斜 15~45 度）
     - 不同位置（角落、中心都要有）
     - 不同距离
     - 棋盘格要完整出现在画面里
     - 画面不要糊（对焦清楚）
""")
    print(f"  如果 A4 放不下，把 SQUARE_MM 改成 20 再跑一次")


if __name__ == "__main__":
    make_chessboard()
