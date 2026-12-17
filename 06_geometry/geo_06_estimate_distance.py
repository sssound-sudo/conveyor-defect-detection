"""
几何视觉 · 第 6 步：单目测距（确定距离 Z）

运行：python geo_06_estimate_distance.py

演示 3 种方法：
  方法1：已知相机高度 + 俯角 → 算 Z
  方法2：已知参照物尺寸 → 算 Z
  方法3：单应矩阵（图像点 → 地面坐标）
并展示"为什么越远越不准"
"""
import numpy as np
import cv2

np.set_printoptions(precision=4, suppress=True, linewidth=140)


# ============================================================
# 方法 1：相机高度 + 俯角
# ============================================================
def distance_from_height_angle(v_pixel, h_mm, theta_deg, fy, cy):
    """
    已知相机高度 h、俯角 θ、焦距 fy、主点 cy
    输入图像上目标点的 y 坐标 v，返回斜距 Z（毫米）

    推导：
      目标相对光轴的角度 α = arctan((v - cy) / fy)
      光轴相对水平面的角度 = θ
      所以目标相对水平面的角度 = θ + α
      斜距 Z = h / sin(θ + α)
    """
    alpha_rad = np.arctan((v_pixel - cy) / fy)
    theta_rad = np.deg2rad(theta_deg)
    Z = h_mm / np.sin(theta_rad + alpha_rad)
    return Z, np.rad2deg(alpha_rad), np.rad2deg(theta_rad + alpha_rad)


# ============================================================
# 方法 2：已知参照物尺寸
# ============================================================
def distance_from_reference(ref_width_px, ref_width_mm, f_px):
    """
    已知参照物真实宽度 X、图上像素宽度 w、焦距 f
    返回距离 Z = f * X / w
    """
    return f_px * ref_width_mm / ref_width_px


# ============================================================
# 方法 3：单应矩阵（图像 → 地面）
# ============================================================
def make_ground_homography(img_corners, ground_corners):
    """
    图像 4 点 → 地面 4 点 的单应矩阵
    img_corners   : 图像像素坐标 (4,2)
    ground_corners: 地面真实坐标 毫米 (4,2)
    """
    H_inv = cv2.getPerspectiveTransform(
        np.float32(img_corners), np.float32(ground_corners)
    )
    return H_inv


def image_to_ground(u, v, H_img2ground):
    vec = np.array([u, v, 1.0])
    g = H_img2ground @ vec
    return g[0] / g[2], g[1] / g[2]


def main():
    print("=" * 80)
    print("单目测距：怎么确定距离 Z")
    print("=" * 80)

    # ========================================================
    print("\n" + "=" * 80)
    print("方法 1：已知相机高度 + 俯角")
    print("=" * 80)

    h_mm = 3000.0          # 相机离地高度 3 米
    theta_deg = 30.0       # 相机俯角 30 度
    fy = 800.0             # 垂直焦距（像素）
    cy = 240.0             # 主点 y（图像高 480 → 中心 240）
    img_h = 480

    print(f"""
  相机安装参数：
    高度 h      = {h_mm:.0f} mm ({h_mm/1000:.1f} m)
    俯角 θ      = {theta_deg:.1f}°
    焦距 f_y    = {fy:.0f} 像素
    主点 c_y    = {cy:.0f}
    图像高度    = {img_h} 像素

  公式：
    α = arctan((v - c_y) / f_y)          ← 目标相对光轴的角度
    Z = h / sin(θ + α)                    ← 斜距

  思考：图像上 v 越大（越靠下），Z 应该越【小】（越近）
""")

    print("  " + "-" * 74)
    print(f"  {'图像v坐标':>10} {'相对角度α':>12} {'总角度':>10} {'斜距Z(mm)':>14} {'斜距Z(m)':>10} {'水平距离(mm)':>14}")
    print("  " + "-" * 74)

    for v in [0, 60, 120, 180, 240, 300, 360, 420, 479]:
        Z, alpha, total_angle = distance_from_height_angle(
            v, h_mm, theta_deg, fy, cy
        )
        # 水平距离 = Z * cos(θ+α)
        D = Z * np.cos(np.deg2rad(total_angle))
        print(f"  {v:>10} {alpha:>10.2f}° {total_angle:>8.2f}° "
              f"{Z:>14.0f} {Z/1000:>10.2f} {D:>14.0f}")

    print("  " + "-" * 74)
    print("""
  ★ 观察：v 越大（越靠下）→ α 越大 → sin(θ+α) 越大 → Z 越小（越近）
     v=0（图像顶）约 6.0m 远；v=479（图像底）约 3.2m 远
""")

    # ========================================================
    print("\n" + "=" * 80)
    print("方法 2：已知参照物（最简单）")
    print("=" * 80)

    f_px = 800.0
    ref_real_mm = 1000.0     # 传送带真实宽 1 米

    print(f"\n  已知：传送带真实宽度 = {ref_real_mm:.0f} mm，焦距 f = {f_px:.0f} 像素")
    print(f"  公式：Z = f × X / w\n")
    print("  " + "-" * 60)
    print(f"  {'图上宽度w(px)':>16} {'距离Z(mm)':>14} {'距离Z(m)':>12}")
    print("  " + "-" * 60)
    for w in [800, 600, 400, 300, 200, 160, 133]:
        Z = distance_from_reference(w, ref_real_mm, f_px)
        print(f"  {w:>16} {Z:>14.0f} {Z/1000:>12.2f}")
    print("  " + "-" * 60)
    print("""
  ★ 观察：物体在图上越小（w 越小）→ 距离越远（Z 越大）
     这是最直观的方法：只要画面里有一个"尺寸已知"的东西就行
""")

    # ========================================================
    print("\n" + "=" * 80)
    print("方法 3：单应矩阵（图像点 → 地面坐标）★ 推荐")
    print("=" * 80)

    # 假设地面放了一块 1000mm × 1000mm 的正方形标记
    # 图像上这 4 个角的位置（斜视 → 梯形）
    img_corners = np.float32([
        [300, 200],   # 左上（远）
        [500, 200],   # 右上（远）
        [620, 380],   # 右下（近）
        [180, 380],   # 左下（近）
    ])
    # 地面真实坐标（毫米），原点在标记的左上角
    ground_corners = np.float32([
        [0, 0],
        [1000, 0],
        [1000, 1000],
        [0, 1000],
    ])

    print(f"""
  场景：地面上放一块 1000mm × 1000mm 的正方形标记
        图像上它的 4 个角（斜视 → 梯形）:
""")
    for i, (p, g) in enumerate(zip(img_corners, ground_corners), 1):
        print(f"    角{i}: 图像({p[0]:6.0f},{p[1]:6.0f})  ↔  地面({g[0]:5.0f},{g[1]:5.0f}) mm")

    H_img2ground = make_ground_homography(img_corners, ground_corners)

    print("\n  单应矩阵（图像→地面）:")
    for row in H_img2ground:
        print("    " + "  ".join(f"{v:12.6f}" for v in row))

    # 验证 4 个角
    print("\n  验证：把图像 4 角映射回地面，看是否等于原始地面坐标")
    for i, p in enumerate(img_corners, 1):
        X, Y = image_to_ground(p[0], p[1], H_img2ground)
        g = ground_corners[i-1]
        err = np.hypot(X - g[0], Y - g[1])
        print(f"    角{i}: 图像({p[0]:5.0f},{p[1]:5.0f}) → 地面({X:8.1f},{Y:8.1f})  "
              f"应为({g[0]:5.0f},{g[1]:5.0f})  误差 {err:.2e}")

    # 用 H 映射图像中任意点 → 地面坐标
    print("\n  现在可以把图像上【任意点】映射到地面坐标：")
    print("  " + "-" * 70)
    print(f"  {'图像点(u,v)':>18} {'地面X(mm)':>14} {'地面Y(mm)':>14} {'离原点距离(mm)':>16}")
    print("  " + "-" * 70)
    test_pts = [
        (400, 200),
        (400, 250),
        (400, 290),
        (400, 330),
        (400, 380),
        (400, 430),
        (250, 300),
        (550, 350),
    ]
    for u, v in test_pts:
        X, Y = image_to_ground(u, v, H_img2ground)
        d = np.hypot(X, Y)
        print(f"  ({u:5d},{v:5d}) {X:>14.1f} {Y:>14.1f} {d:>16.1f}")
    print("  " + "-" * 70)

    print("""
  ★ 这就是最工程化的做法：
     - 不需要知道相机高度、俯角
     - 只需要地面 4 个已知点的图像坐标
     - 之后任意图像点都能映射到地面真实坐标（毫米）
     - 距离 = sqrt(X² + Y²)

  ⚠️ 前提：目标必须在地面上（同一平面）
""")

    # ========================================================
    print("\n" + "=" * 80)
    print("为什么越远越不准（误差分析）")
    print("=" * 80)

    # 用方法1分析：v 有 ±1 像素误差时，Z 的误差
    print(f"""
  用方法 1 分析：假设图像上点坐标有 ±1 像素误差

  {"图像v":>8} {"Z(mm)":>12} {"v+1时的Z":>12} {"绝对误差(mm)":>14} {"相对误差":>10}
  """ + "-" * 70)

    for v in [100, 200, 300, 400, 450]:
        Z1, _, _ = distance_from_height_angle(v, h_mm, theta_deg, fy, cy)
        Z2, _, _ = distance_from_height_angle(v + 1, h_mm, theta_deg, fy, cy)
        err = abs(Z2 - Z1)
        rel = err / Z1 * 100
        print(f"  {v:>8} {Z1:>12.0f} {Z2:>12.0f} {err:>14.0f} {rel:>9.2f}%")

    print("-" * 70)
    print("""
  ★ 观察：v 越大（越远）→ 1 像素误差引起的距离误差越大
     近处：1 像素 ≈ 20mm 误差（±1%）
     远处：1 像素 ≈ 100mm+ 误差（±2%+）

  这就是单目测距的固有局限：距离越远，精度越差。
  工业上通常限制"有效测距范围"（比如 3~8 米）。
""")

    print("=" * 80)
    print("总结")
    print("=" * 80)
    print("""
  三种方法对比：

  ┌──────────────┬─────────────────────┬────────────┬─────────────────┐
  │ 方法          │ 需要什么              │ 精度        │ 适用             │
  ├──────────────┼─────────────────────┼────────────┼─────────────────┤
  │ ① 高度+俯角   │ h、θ、f_y、c_y       │ 中          │ 相机固定安装      │
  │ ② 参照物      │ 参照物真实尺寸、f      │ 高          │ 画面有已知物体    │
  │ ③ 单应矩阵    │ 地面4点的图像+真实坐标 │ 高          │ 目标在地面（推荐）│
  └──────────────┴─────────────────────┴────────────┴─────────────────┘

  你的矿山项目推荐：方法 ③（单应矩阵）
    ① 地面放一块标定板（已知尺寸）
    ② 拍一张照片，标出 4 个角
    ③ 算出 H
    ④ 检测到裂缝后，用 H 把它映射到地面坐标
    ⑤ 得到"离相机多远"和"裂缝多宽"（地面坐标下直接量）
""")
    print("=" * 80)


if __name__ == "__main__":
    main()
