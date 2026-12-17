"""
几何视觉 · 第 5 步：仿射 vs 透视（亲眼看到区别）

运行：python geo_05_affine_vs_perspective.py

演示流程：
  ① 生成一张正面网格图（矩形）
  ② 用透视矩阵把它变成"斜拍效果"（梯形）
  ③ 尝试用【仿射变换】(3点) 还原 → 失败（还是歪的）
  ④ 尝试用【透视变换】(4点) 还原 → 成功（恢复矩形）

产出：
  demo_00_original.jpg      原图
  demo_01_skewed.jpg        模拟斜拍（梯形）
  demo_02_affine_fail.jpg   仿射还原（失败）
  demo_03_perspective_ok.jpg 透视还原（成功）
  demo_04_compare.jpg       四图对比
"""
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).parent
W, H = 600, 450          # 原图尺寸


def imwrite_unicode(path, img):
    ext = Path(path).suffix or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(str(path))
    return ok


def make_grid():
    """生成一张带网格和角标的图，方便观察形变"""
    img = np.full((H, W, 3), 245, dtype=np.uint8)

    # 画网格
    for x in range(0, W + 1, 50):
        cv2.line(img, (x, 0), (x, H), (200, 200, 200), 1)
    for y in range(0, H + 1, 50):
        cv2.line(img, (0, y), (W, y), (200, 200, 200), 1)

    # 画外框（粗）
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), (0, 0, 200), 3)

    # 四个角画圆 + 字母
    corners = [(0, 0, "A"), (W - 1, 0, "B"), (W - 1, H - 1, "C"), (0, H - 1, "D")]
    for (cx, cy, label) in corners:
        cv2.circle(img, (cx, cy), 18, (0, 140, 255), -1)
        cv2.putText(img, label, (cx - 8, cy + 9),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    # 中间画个 X（方便看形变）
    cv2.line(img, (0, 0), (W, H), (255, 0, 0), 2)
    cv2.line(img, (W, 0), (0, H), (255, 0, 0), 2)

    cv2.putText(img, "ORIGINAL (rectangle)", (20, H // 2 - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 120, 0), 2)
    return img


def main():
    print("=" * 74)
    print("仿射 vs 透视：亲眼看到区别")
    print("=" * 74)

    # ========== ① 生成原图 ==========
    original = make_grid()
    imwrite_unicode(OUT / "demo_00_original.jpg", original)
    print("\n① 原图已生成: demo_00_original.jpg  (%d×%d)" % (W, H))

    # 原图 4 个角（顺序：左上、右上、右下、左下）
    src_corners = np.float32([
        [0, 0],
        [W - 1, 0],
        [W - 1, H - 1],
        [0, H - 1],
    ])

    # ========== ② 模拟"斜拍"：用透视变换变成一个梯形 ==========
    # 把上面两个角往里收，下面两个角往外扩 → 典型的"近大远小"
    skew_dst = np.float32([
        [140, 60],        # 左上（往里收）
        [W - 140, 60],    # 右上（往里收）
        [W - 10, H - 10], # 右下（往外扩）
        [10, H - 10],     # 左下（往外扩）
    ])

    H_skew = cv2.getPerspectiveTransform(src_corners, skew_dst)
    skewed = cv2.warpPerspective(original, H_skew, (W, H),
                                 flags=cv2.INTER_LINEAR,
                                 borderValue=(30, 30, 30))
    imwrite_unicode(OUT / "demo_01_skewed.jpg", skewed)
    print("② 模拟斜拍（梯形）: demo_01_skewed.jpg")
    print("   用的透视矩阵 H_skew:")
    for row in H_skew:
        print("     " + "  ".join(f"{v:8.4f}" for v in row))

    # ========== ③ 尝试用【仿射】还原（只用 3 个点）==========
    print("\n" + "-" * 74)
    print("③ 尝试用【仿射变换】还原（3 个点）")
    print("-" * 74)

    # 仿射只能接受 3 个点。取 左上、右上、左下
    affine_src = np.float32([skew_dst[0], skew_dst[1], skew_dst[3]])
    affine_dst = np.float32([src_corners[0], src_corners[1], src_corners[3]])

    M_affine = cv2.getAffineTransform(affine_src, affine_dst)
    print("  仿射矩阵 M (2×3):")
    for row in M_affine:
        print("     " + "  ".join(f"{v:8.4f}" for v in row))

    affine_result = cv2.warpAffine(skewed, M_affine, (W, H),
                                   flags=cv2.INTER_LINEAR,
                                   borderValue=(30, 30, 30))
    imwrite_unicode(OUT / "demo_02_affine_fail.jpg", affine_result)
    print("  结果: demo_02_affine_fail.jpg")
    print("  ⚠️  观察：3 个角对上了，但第 4 个角（右下）一定对不上！")

    # 检查第 4 个角（右下）在仿射下的位置
    def apply_affine(M, pt):
        x, y = pt
        return (M[0, 0] * x + M[0, 1] * y + M[0, 2],
                M[1, 0] * x + M[1, 1] * y + M[1, 2])

    br_pred = apply_affine(M_affine, skew_dst[2])   # 右下角的预测位置
    br_true = (src_corners[2][0], src_corners[2][1])
    err = np.hypot(br_pred[0] - br_true[0], br_pred[1] - br_true[1])
    print(f"\n  右下角验证:")
    print(f"    仿射预测位置: ({br_pred[0]:.1f}, {br_pred[1]:.1f})")
    print(f"    真实应在位置: ({br_true[0]:.1f}, {br_true[1]:.1f})")
    print(f"    误差: {err:.1f} 像素  ← 仿射无法同时满足 4 个角")

    # ========== ④ 用【透视】还原（4 个点）==========
    print("\n" + "-" * 74)
    print("④ 用【透视变换】还原（4 个点）")
    print("-" * 74)

    H_restore = cv2.getPerspectiveTransform(skew_dst, src_corners)
    print("  透视矩阵 H_restore (3×3):")
    for row in H_restore:
        print("     " + "  ".join(f"{v:10.4f}" for v in row))

    persp_result = cv2.warpPerspective(skewed, H_restore, (W, H),
                                       flags=cv2.INTER_LINEAR,
                                       borderValue=(30, 30, 30))
    imwrite_unicode(OUT / "demo_03_perspective_ok.jpg", persp_result)
    print("  结果: demo_03_perspective_ok.jpg")
    print("  ✅ 观察：矩形完全恢复！")

    # 验证 4 个角
    print("\n  四个角验证:")
    for i, (s, t) in enumerate(zip(skew_dst, src_corners)):
        vec = H_restore @ np.array([s[0], s[1], 1.0])
        u, v = vec[0] / vec[2], vec[1] / vec[2]
        e = np.hypot(u - t[0], v - t[1])
        print(f"    角{i+1}: ({s[0]:6.1f},{s[1]:6.1f}) → ({u:7.2f},{v:7.2f})  "
              f"目标({t[0]:5.1f},{t[1]:5.1f})  误差 {e:.2e}")

    # ========== ⑤ 生成对比图 ==========
    def put_label(img, text, color):
        out = img.copy()
        cv2.rectangle(out, (0, 0), (out.shape[1], 42), (0, 0, 0), -1)
        cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.82, color, 2)
        return out

    imgs = [
        put_label(original, "1. ORIGINAL (rectangle)", (0, 255, 0)),
        put_label(skewed, "2. SKEWED (simulated photo)", (0, 200, 255)),
        put_label(affine_result, "3. AFFINE restore (3pts) - WRONG", (0, 0, 255)),
        put_label(persp_result, "4. PERSPECTIVE restore (4pts) - OK", (0, 255, 0)),
    ]

    hh = 300
    rs = [cv2.resize(im, (int(im.shape[1] * hh / im.shape[0]), hh)) for im in imgs]
    top = np.hstack(rs[:2])
    bot = np.hstack(rs[2:])
    compare = np.vstack([top, bot])
    imwrite_unicode(OUT / "demo_04_compare.jpg", compare)
    print("\n" + "-" * 74)
    print("⑤ 四图对比已生成: demo_04_compare.jpg")
    print("   （上面两张：原图 → 斜拍；  下面两张：仿射还原 vs 透视还原）")

    # ========== 总结 ==========
    print("\n" + "=" * 74)
    print("结论")
    print("=" * 74)
    print(f"""
  仿射（3 点）还原的右下角误差: {err:.1f} 像素  ❌
  透视（4 点）还原的角点误差:   约 1e-13      ✅

  原因:
    仿射  u = a·x + b·y + c              ← 线性，无除法
          → 平行线保持平行 → 只能处理"平行四边形"级别的形变

    透视  u = (a·x + b·y + c)/(g·x + h·y + 1)   ← 有除法
          → 能产生"近大远小" → 能把梯形还原成矩形

  ★ 相机斜拍产生的畸变是【透视畸变】，必须用 4 点的透视变换修正。
     3 点的仿射变换只能修正"旋转+缩放+错切"，修正不了透视。

  常用函数:
    cv2.getPerspectiveTransform(src4, dst4)   → H (3×3)     4 点精确解
    cv2.warpPerspective(img, H, (w, h))       → 变换图像
    cv2.perspectiveTransform(pts, H)          → 变换点集
    cv2.getAffineTransform(src3, dst3)        → M (2×3)     3 点精确解
    cv2.warpAffine(img, M, (w, h))            → 仿射变换图像
    cv2.findHomography(srcN, dstN, cv2.RANSAC)→ H, 多点+抗噪
""")
    print("=" * 74)


if __name__ == "__main__":
    main()
