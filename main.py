# 这是一个示例 Python 脚本。

# 按 Shift+F10 执行或将其替换为您的代码。
# 按 双击 Shift 在所有地方搜索类、文件、工具窗口、操作和设置。
import cv2
import numpy as np
import matplotlib.pyplot as plt
from mini_cv.color import to_gray_mean, to_gray_weighted, binarize
from mini_cv.histogram import histogram, otsu_threshold
from mini_cv.filters import convolve2d, box_kernel, gaussian_kernel
from mini_cv.edge import sobel, canny_simple


def print_hi(name):
    # 在下面的代码行中使用断点来调试脚本。
    print(f'Hi, {name}')  # 按 Ctrl+F8 切换断点。




# 按间距中的绿色按钮以运行脚本。
if __name__ == '__main__':
    img = cv2.imread(r'test_images/123.png')
    g_weighted = to_gray_weighted(img)   # 灰度化，得到灰度图
    edge_plot=sobel(g_weighted)
    edge_plot=canny_simple(edge_plot)
    # 1) 高斯模糊（小核 3×3，轻微）



    # 显示结果
    plt.imshow(edge_plot, cmap="gray")
    plt.show()



# 访问 https://www.jetbrains.com/help/pycharm/ 获取 PyCharm 帮助
