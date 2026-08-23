"""mini_cv.edge —— 边缘检测（Sobel 算子 + 简化版 Canny）。"""
import numpy as np
from .filters import convolve2d, gaussian_kernel


def sobel(img):
    """Sobel 算子：用两个方向的卷积核算梯度（边缘强度）。

    返回 (幅值, gx, gy)：
      - gx：水平方向梯度 → 检测【竖直边缘】（左右灰度变化）
      - gy：垂直方向梯度 → 检测【水平边缘】（上下灰度变化）
      - 幅值 = sqrt(gx² + gy²)，表示"这个位置边缘有多强"
    """
    # 水平核（对左右变化敏感）
    gx_k = np.array([[-1, 0, 1],
                     [-2, 0, 2],
                     [-1, 0, 1]], dtype=np.float64)
    # 垂直核（对上下变化敏感）
    gy_k = np.array([[-1, -2, -1],
                     [0, 0, 0],
                     [1, 2, 1]], dtype=np.float64)

    gx = convolve2d(img.astype(np.float64), gx_k)
    gy = convolve2d(img.astype(np.float64), gy_k)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    return magnitude, gx, gy


def canny_simple(img, low=50, high=150):
    """简化版 Canny 边缘检测：高斯平滑 → Sobel 梯度 → 双阈值。

    （省略了非极大值抑制 NMS 和边缘连接，重点理解前两步。）

    返回：
      255 = 强边缘，128 = 弱边缘，0 = 非边缘
    """
    # 1. 高斯平滑去噪（否则噪声会被当成边缘）
    blurred = convolve2d(img.astype(np.float64), gaussian_kernel())
    # 2. Sobel 算梯度幅值
    magnitude, _, _ = sobel(blurred)
    # 3. 双阈值：> high 强边缘，> low 弱边缘，< low 丢弃
    edge = np.zeros_like(magnitude, dtype=np.uint8)
    edge[magnitude >= high] = 255
    edge[(magnitude >= low) & (magnitude < high)] = 128
    return edge
