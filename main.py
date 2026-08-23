# 这是一个示例 Python 脚本。

# 按 Shift+F10 执行或将其替换为您的代码。
# 按 双击 Shift 在所有地方搜索类、文件、工具窗口、操作和设置。
import cv2
import numpy as np
import matplotlib.pyplot as plt
from mini_cv.color import to_gray_mean, to_gray_weighted, binarize
from mini_cv.histogram import histogram, otsu_threshold
from mini_cv.filters import convolve2d, box_kernel, gaussian_kernel


def print_hi(name):
    # 在下面的代码行中使用断点来调试脚本。
    print(f'Hi, {name}')  # 按 Ctrl+F8 切换断点。


def zuoye(lujing):
    img = cv2.imread(lujing)
    g_mean = to_gray_mean(img)
    g_weighted = to_gray_weighted(img)
    b = binarize(g_weighted, 128)
    print(g_mean)
    print(g_weighted)
    print(b)
    return img


# 按间距中的绿色按钮以运行脚本。
if __name__ == '__main__':
    img = cv2.imread(r'test_images/123.png')
    g_weighted = to_gray_weighted(img)   # 灰度化，得到灰度图

    # 缩小图：大核卷积在大图上手写 for 循环会非常慢，缩小后快、效果也看得清
    small = cv2.resize(g_weighted, (400, 300))

    # 1) 高斯模糊（小核 3×3，轻微）
    gk = gaussian_kernel()
    img_goh = convolve2d(small, gk)

    # 2) 均值模糊 · 小核 3×3
    bk_small = box_kernel(3)
    img_box3 = convolve2d(small, bk_small)

    # 3) 均值模糊 · 大核 15×15（明显更糊！）
    bk_big = box_kernel(15)
    img_box15 = convolve2d(small, bk_big)

    # 验证：核越大，输出小得越多（3×3 小 2，15×15 小 14）
    print("缩小后灰度图 shape:", small.shape)
    print("3×3 卷积后 shape  :", img_goh.shape, "  <- 每个维度小 2")
    print("15×15 卷积后 shape:", img_box15.shape, "  <- 每个维度小 14")

    # 显示结果
    plt.imshow(small, cmap="gray")
    plt.title("缩小后的灰度图")
    plt.show()

    plt.imshow(img_box3, cmap="gray")
    plt.title("均值模糊 3×3")
    plt.show()

    plt.imshow(img_box15, cmap="gray")
    plt.title("均值模糊 15×15（更糊）")
    plt.show()

# 访问 https://www.jetbrains.com/help/pycharm/ 获取 PyCharm 帮助
