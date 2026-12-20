######################################################
# 演示基于类中心的最小距离法程序
# 功能：将未知样本与两类已知样本进行距离计算，绘制二维图像
# 使用的库：
# - NumPy (版本 >= 1.21.0)
# - Matplotlib (版本 >= 3.4.0)
# Python版本：3.7及以上
#
# 输入数据：
# 已知样本：
#   - 苹果类样本 (class_apple)
#   - 桔子类样本 (class_orange)
# 待识别样本 (X)
#
# 输出：
# 在图像中展示已知样本和待识别样本，并显示待识别样本的类别，以及判决线
######################################################


import numpy as np
import matplotlib.pyplot as plt


# 已知样本特征向量
class_apple = np.array([[220, 240, 220, 180, 140],
                        [90, 95, 95, 95, 90]])

class_orange = np.array([[80, 85, 85, 82, 78],
                         [85, 80, 85, 80, 80]])

# 在二维平面上绘制两类点
plt.plot(class_apple[0, :], class_apple[1, :], 'o', label='Apple')
plt.plot(class_orange[0, :], class_orange[1, :], '*', label='Orange')

# 计算两类代表点 (第一种方法：计算平均值)
R_apple = np.mean(class_apple, axis=1)  # 每行的平均值
R_orange = np.mean(class_orange, axis=1)

# 第二种选取办法：直接指定
# R_apple = np.array([[80], [150]])
# R_orange = np.array([[60], [100]])

# 绘制代表点
plt.plot(R_apple[0], R_apple[1], 'ro', label='Apple Center')
plt.plot(R_orange[0], R_orange[1], 'ro', label='Orange Center')

# 待识别样本特征向量
X = np.array([[180],
              [90]])
plt.plot(X[0, 0], X[1, 0], 'k^', label='Unknown Sample')

# 计算待识别样本与两类代表点之间的距离
d_apple = np.sum((X.flatten() - R_apple) ** 2)
d_orange = np.sum((X.flatten() - R_orange) ** 2)

# 根据距离判断类别
if d_apple < d_orange:
    X_class = 'Apple'
else:
    X_class = 'Orange'

# 计算判决线的斜率和截距
k_mid = -1 / ((R_apple[0] - R_orange[0]) / (R_apple[1] - R_orange[1]))
b_mid = (R_apple[0] + R_orange[0]) / 2 - k_mid * ((R_apple[1] + R_orange[1]) / 2)

k_mean = (R_apple[0] - R_orange[0]) / (R_apple[1] - R_orange[1])
b_mean = R_apple[0] - k_mean * R_apple[1]

# 画判决线
x_values = np.linspace(60, 260, 400)

# 判决线 (平均值)
y_mean = (x_values - b_mean) / k_mean

# 判决线 (中点)
y_mid = (x_values - b_mid) / k_mid

# 绘制判决线
plt.plot(x_values, y_mean, 'g--', label='Decision Line (Mean)')
plt.plot(x_values, y_mid, 'b--', label='Decision Line (Mid)')

# 设置图形属性
plt.grid()
plt.axis('equal')
plt.xlim(60, 260)  # 设置x轴范围
plt.ylim(75, 100)  # 设置y轴范围
plt.legend()
plt.title(f'The classified sample is: {X_class}')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()
