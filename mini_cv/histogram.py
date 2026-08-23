"""mini_cv.histogram —— 直方图与自动阈值（大津法 Otsu）。"""
import numpy as np


def histogram(gray):
    """计算灰度直方图。

    返回长度 256 的数组，hist[i] = 灰度值为 i 的像素个数。
    这就是"频率分布"——每个灰度值出现了多少次。
    """
    return np.bincount(gray.ravel(), minlength=256)


def otsu_threshold(gray):
    """大津法（Otsu）：根据灰度分布自动找最佳二值化阈值。

    思想：遍历每个可能的阈值 t（0~255），把像素分成
      - 暗类：灰度 < t
      - 亮类：灰度 >= t
    选一个 t，让两类之间的差异（类间方差）最大。

    类间方差 = w0 * w1 * (mu0 - mu1)^2
      w0, w1  = 两类各自的像素占比
      mu0, mu1 = 两类各自的平均灰度
    """
    hist = histogram(gray)
    total = gray.size
    p = hist / total                # 每个灰度值的概率（频率）
    print("灰度的频率")
    print(p)

    best_t, best_var = 0, -1.0
    for t in range(256):
        w0 = p[:t].sum()                       # 暗类像素占比
        w1 = p[t:].sum()                       # 亮类像素占比
        if w0 == 0 or w1 == 0:
            continue                           # 某一类为空，跳过这个 t

        mu0 = (np.arange(t) * p[:t]).sum() / w0          # 暗类平均灰度
        mu1 = (np.arange(t, 256) * p[t:]).sum() / w1     # 亮类平均灰度
        var = w0 * w1 * (mu0 - mu1) ** 2                 # 类间方差

        if var > best_var:
            best_var, best_t = var, t

    return best_t
