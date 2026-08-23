"""mini_cv.color —— 颜色相关的图像处理（手写实现，用于学习）。

原则：每个函数先用 numpy 手写，再和 OpenCV 的 cv2 对照验证。
"""

import numpy as np


def to_gray_mean(img):
    """灰度化 · 方法一：三通道取平均。

    图像是 H×W×3 的数组，把 R、G、B 三个值平均。
    gray = (R + G + B) / 3
    """
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    gray = 0.333 * r + 0.333 * g + 0.333 * b
    return img.mean(axis=2).astype(np.uint8)


def to_gray_weighted(img):
    """灰度化 · 方法二：加权平均（人眼对不同颜色敏感度不同）。

    gray = 0.299*R + 0.587*G + 0.114*B
    这就是 OpenCV 默认的灰度化公式。
    """
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return gray.astype(np.uint8)


def binarize(gray, threshold=127):
    """二值化：像素 >= 阈值 变 255（白），否则变 0（黑）。

    gray: 单通道灰度图（H×W）
    """
    out = np.zeros_like(gray)
    out[gray >= threshold] = 255
    return out
