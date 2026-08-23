# 这是一个示例 Python 脚本。

# 按 Shift+F10 执行或将其替换为您的代码。
# 按 双击 Shift 在所有地方搜索类、文件、工具窗口、操作和设置。
import cv2
from mini_cv.color import to_gray_mean, to_gray_weighted, binarize
import matplotlib.pyplot as plt
from mini_cv.histogram import histogram, otsu_threshold



def print_hi(name):
    # 在下面的代码行中使用断点来调试脚本。
    print(f'Hi, {name}')  # 按 Ctrl+F8 切换断点。
def zuoye(lujing):
    img = cv2.imread(lujing)
    g_mean = to_gray_mean(img)

    g_weighted = to_gray_weighted(img)
    b = binarize(g_weighted, 128)

    print(g_mean)  # 大概率 False（公式不同）
    print(g_weighted)  # True（公式一致）
    print(b)  # True
    return img
# 按间距中的绿色按钮以运行脚本。
if __name__ == '__main__':
    img = cv2.imread(r'test_images/123.png')
    #g_mean = to_gray_mean(img)

    g_weighted = to_gray_weighted(img)#灰度化
    t=otsu_threshold(g_weighted)
    b = binarize(g_weighted, t)

    print("大津法阈值",t)


    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB));
    plt.title("原图");
    plt.show()
    plt.imshow(g_weighted, cmap="gray");
    plt.title("灰度图");
    plt.show()
    plt.imshow(b, cmap="gray");
    plt.title("二值化");
    plt.show()

# 访问 https://www.jetbrains.com/help/pycharm/ 获取 PyCharm 帮助
