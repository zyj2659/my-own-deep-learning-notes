"""mini_cv.filters —— 卷积与模糊（手写实现，学习用）。

核心：卷积 = 一个小窗口（卷积核）在图上滑动，每次"对应相乘再求和"。
这个操作就是后面卷积神经网络（CNN）的基础。
"""
import numpy as np


def convolve2d(img, kernel):
    """手写二维卷积（valid 模式：不做 padding，输出比输入小一圈）。

    img:    灰度图 (H, W)
    kernel: 卷积核 (kh, kw)，通常 3×3
    """
    kh, kw = kernel.shape
    h, w = img.shape
    out_h, out_w = h - kh + 1, w - kw + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            out[i, j] = (img[i:i+kh, j:j+kw] * kernel).sum()
    return out


def box_kernel(size=3):
    """均值模糊核：size×size 全 1/size²，等于取邻居平均。"""
    return np.ones((size, size)) / (size * size)


def gaussian_kernel():
    """高斯模糊核（3×3 整数近似）：离中心越近权重越大。

        1 2 1
        2 4 2   ÷ 16
        1 2 1
    """
    k = np.array([[1, 2, 1],
                  [2, 4, 2],
                  [1, 2, 1]], dtype=np.float64)
    return k / k.sum()
