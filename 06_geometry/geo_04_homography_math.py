"""
几何视觉 · 第 4 步：手写单应矩阵（拆开 cv2.getPerspectiveTransform 的黑盒）

运行：python geo_04_homography_math.py

这个脚本做三件事：
  1. 从 4 个点对【手工构建 8×8 线性方程组】并求解 → 得到 H
  2. 用 cv2.getPerspectiveTransform 算 H → 对比两者是否一致
  3. 用 H 变换几个点，验证映射是否正确
"""
import numpy as np
import cv2

np.set_printoptions(precision=6, suppress=True, linewidth=140)


def my_get_perspective_transform(src, dst):
    """
    手写实现 cv2.getPerspectiveTransform

    参数:
        src: (4,2) 原图上的 4 个点
        dst: (4,2) 目标图上的 4 个点
    返回:
        H: (3,3) 单应矩阵
    """
    # 用 float64 保证精度
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)

    # ---------- 构建 8×8 矩阵 A ----------
    # 已知 h33 = 1，8 个未知数：
    #   h = [h11, h12, h13, h21, h22, h23, h31, h32]
    #
    # 每个点对 (x,y) -> (u,v) 给出 2 行：
    #   [x, y, 1, 0, 0, 0, -u*x, -u*y] · h = u
    #   [0, 0, 0, x, y, 1, -v*x, -v*y] · h = v
    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros((8, 1), dtype=np.float64)

    for i in range(4):
        x, y = src[i]
        u, v = dst[i]

        # 第 2i 行（对应 u 方程）
        A[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
        b[2 * i] = u

        # 第 2i+1 行（对应 v 方程）
        A[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y]
        b[2 * i + 1] = v

    # ---------- 解方程 A·h = b ----------
    h = np.linalg.solve(A, b).flatten()   # (8,)

    # ---------- 拼成 3×3 ----------
    H = np.array([
        [h[0], h[1], h[2]],
        [h[3], h[4], h[5]],
        [h[6], h[7], 1.0],
    ], dtype=np.float64)

    return H, A, b, h


def transform_point(H, pt):
    """用 H 变换单个点 (x, y) -> (u, v)，注意要除以 w"""
    x, y = pt
    vec = np.array([x, y, 1.0])
    out = H @ vec           # (u', v', w')
    w = out[2]
    return out[0] / w, out[1] / w, w


def main():
    print("=" * 78)
    print("手写单应矩阵（拆开 OpenCV 黑盒）")
    print("=" * 78)

    # ==================== 测试数据 1：简单平移（可以手算验证）====================
    print("\n" + "-" * 78)
    print("【测试 1】简单平移：每个点都 +50, +70")
    print("-" * 78)

    src1 = np.float32([[0, 0], [100, 0], [100, 100], [0, 100]])
    dst1 = np.float32([[50, 70], [150, 70], [150, 170], [50, 170]])

    H1, A1, b1, h1 = my_get_perspective_transform(src1, dst1)

    print("\n  原图 4 点 src:")
    for p in src1:
        print(f"    ({p[0]:6.1f}, {p[1]:6.1f})")
    print("\n  目标 4 点 dst:")
    for p in dst1:
        print(f"    ({p[0]:6.1f}, {p[1]:6.1f})")

    print("\n  ① 手写解出的 8×8 矩阵 A 的前 2 行：")
    print(f"     {A1[0]}")
    print(f"     {A1[1]}")
    print(f"  （这就是第 1 个点对给出的 2 个方程）")

    print("\n  ② 解出的 8 个未知数 h =", h1)
    print("\n  ③ 拼成 3×3 矩阵 H（手写）:")
    print(H1)
    print("\n  ★ 预期结果：平移矩阵 [[1,0,50],[0,1,70],[0,0,1]]")
    print(f"     实际结果：h11={H1[0,0]:.4f}, h22={H1[1,1]:.4f}, "
          f"h13={H1[0,2]:.4f}, h23={H1[1,2]:.4f}")
    print(f"     → {'✅ 正确' if abs(H1[0,0]-1)<1e-6 and abs(H1[0,2]-50)<1e-6 else '❌ 错误'}")

    # ==================== 测试数据 2：梯形 → 矩形 ====================
    print("\n" + "-" * 78)
    print("【测试 2】梯形 → 矩形（这就是透视变换的实际用途）")
    print("-" * 78)

    src2 = np.float32([[200, 100], [600, 50], [700, 500], [100, 450]])
    dst2 = np.float32([[0, 0], [800, 0], [800, 600], [0, 600]])

    print("\n  原图 4 点（梯形，非矩形）src:")
    for p in src2:
        print(f"    ({p[0]:6.1f}, {p[1]:6.1f})")
    print("\n  目标 4 点（矩形）dst:")
    for p in dst2:
        print(f"    ({p[0]:6.1f}, {p[1]:6.1f})")

    H2, A2, b2, h2 = my_get_perspective_transform(src2, dst2)
    print("\n  手写解出的 H:")
    print(H2)

    # 用 cv2 官方函数算一遍
    H_cv = cv2.getPerspectiveTransform(src2, dst2)
    print("\n  cv2.getPerspectiveTransform 算出的 H:")
    print(H_cv)

    diff = np.abs(H2 - H_cv).max()
    print(f"\n  两者最大差异: {diff:.2e}")
    print(f"  → {'✅ 完全一致（只差浮点误差）' if diff < 1e-6 else '❌ 不一致'}")

    # ==================== 验证：用 H 变换点 ====================
    print("\n" + "-" * 78)
    print("【测试 3】验证：用 H 把 src 的点变换过去，看是不是 dst")
    print("-" * 78)
    print(f"\n  {'原图点':>18}  →  {'变换后':>20}  {'目标点':>18}  {'误差':>8}")
    for i in range(4):
        x, y = src2[i]
        u, v, w = transform_point(H2, (x, y))
        tu, tv = dst2[i]
        err = np.hypot(u - tu, v - tv)
        print(f"  ({x:6.1f},{y:6.1f})  →  ({u:8.3f},{v:8.3f})  ({tu:6.1f},{tv:6.1f})  {err:8.2e}")

    print("\n  ★ 误差应该接近 0 → 说明 H 算对了")

    # ==================== 测试 4：变换图像中间的点 ====================
    print("\n" + "-" * 78)
    print("【测试 4】变换图像【中间】的点（不在 4 个角上，验证泛化）")
    print("-" * 78)

    # 原图梯形区域的中心
    center_src = src2.mean(axis=0)
    cu, cv_, cw = transform_point(H2, center_src)
    print(f"\n  原图梯形中心的平均位置: ({center_src[0]:.1f}, {center_src[1]:.1f})")
    print(f"  变换后位置:             ({cu:.1f}, {cv_:.1f})")
    print(f"  目标矩形中心应为:       (400.0, 300.0)")
    print(f"  → 说明: 中间点的变换不是简单的线性插值，是真正的透视投影")

    # ==================== 关键说明 ====================
    print("\n" + "=" * 78)
    print("总结：H 是怎么来的")
    print("=" * 78)
    print("""
  ① 单应矩阵有 9 个元素，但整体缩放不改变结果 → 约定 h33 = 1
     剩下 8 个未知数

  ② 每个点对 (x,y)→(u,v) 提供 2 个线性方程：
       u·(h31x + h32y + 1) = h11x + h12y + h13
       v·(h31x + h32y + 1) = h21x + h22y + h23

  ③ 4 个点对 → 8 个方程 → 恰好解出 8 个未知数
     这就是为什么【必须 4 个点，少一个都不行】

  ④ 求解方法：构建 8×8 矩阵 A，解 A·h = b
     cv2.getPerspectiveTransform 内部就是用 SVD/高斯消元解这个方程

  ⑤ 关键理解：
     - H 只对【平面】有效（因为透视投影的深度信息被"压平"了）
     - 4 个点不能共线（否则方程退化，解不出来）
     - 点选得越准，H 越准（1 像素误差会传导到整个变换）
""")
    print("=" * 78)


if __name__ == "__main__":
    main()
