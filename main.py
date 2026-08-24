# 这是一个示例 Python 脚本。

# 按 Shift+F10 执行或将其替换为您的代码。
# 按 双击 Shift 在所有地方搜索类、文件、工具窗口、操作和设置。
import numpy as np
import torch


def print_hi(name):
    # 在下面的代码行中使用断点来调试脚本。
    print(f'Hi, {name}')  # 按 Ctrl+F8 切换断点。




# 按间距中的绿色按钮以运行脚本。
if __name__ == '__main__':
    a = np.arange(12).reshape(3, 4)
    b = torch.arange(12).reshape(3, 4).float()
    print(a.sum(axis=0))  # 每列求和
    print(a.mean(axis=1))  # 每行平均
    print(a[a > 5])  # 布尔索引

    print(b.sum(dim=0))  # 每列求和
    print(b.mean(dim=1))  # 每行平均
    print(b[b > 5])  # 布尔索引

    a = np.array([1.0, 2.0, 3.0])
    t = torch.from_numpy(a)
    t[0] = 100
    print(a)  # 这里输出什么？



# 访问 https://www.jetbrains.com/help/pycharm/ 获取 PyCharm 帮助
