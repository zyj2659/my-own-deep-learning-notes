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

    # 1) 高斯模糊
    gk = gaussian_kernel()
    img_goh = convolve2d(g_weighted, gk)

    # 2) 均值模糊（换变量名 bk，别和函数 box_kernel 同名）
    bk = box_kernel()
    img_box = convolve2d(g_weighted, bk)

    # 3) 拉普拉斯锐化核：提取边缘（效果最明显！）
    #     中心是 4，四周是 -1，总和 = 0
    #     → 平坦区域算出来是 0（黑），边缘处算出来非 0（亮）
    lap = np.array([[0, -1, 0],
                    [-1, 4, -1],
                    [0, -1, 0]], dtype=np.float64)
    img_edge = convolve2d(g_weighted, lap)
    # 卷积结果有正有负，取绝对值并裁剪到 0~255 才好显示
    img_edge_show = np.clip(np.abs(img_edge), 0, 255).astype(np.uint8)

    # 验证：打印 shape，看卷积后是不是每个维度小 2
    print("灰度图 shape:", g_weighted.shape)
    print("卷积后 shape:", img_goh.shape, "  <- 每个维度少 2")

    # 显示结果
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("原图")
    plt.show()

    plt.imshow(g_weighted, cmap="gray")
    plt.title("灰度图")
    plt.show()

    plt.imshow(img_goh, cmap="gray")
    plt.title("高斯模糊")
    plt.show()

    plt.imshow(img_box, cmap="gray")
    plt.title("均值模糊")
    plt.show()

    plt.imshow(img_edge_show, cmap="gray")
    plt.title("拉普拉斯锐化（勾出边缘）")
    plt.show()

# 访问 https://www.jetbrains.com/help/pycharm/ 获取 PyCharm 帮助
