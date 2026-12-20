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
class_apple = np.array([[220, 210, 230,220,240],
                        [90, 95, 90,95,90],])

class_orange = np.array([[90, 85, 85,90,85],
                         [85, 80, 95,95,85]])

class_xing_zi = np.array([[120,140,130,120,130],
                          [95,90,95,90,90]])

class_you_zi =np.array([[260,250,270,270,260],
                          [60,60,60,55,55]])
X = np.array([[200,170,100,220],
                 [85,90,80,70]])
print(X)

# 在二维平面上绘制两类点
plt.plot(class_apple[0, :], class_apple[1, :], 'x', label='apple')
plt.plot(class_orange[0, :], class_orange[1, :], 'o', label='orange')
plt.plot(class_xing_zi[0, :], class_xing_zi[1, :], '+', label='xingzi')
plt.plot(class_you_zi[0, :], class_you_zi[1, :], '*', label='youzi')

# 计算两类代表点 (第一种方法：计算平均值)
R_sample = np.zeros((4,2))

R_sample[0] = np.mean(class_apple, axis=1)  # 每行的平均值
R_sample[1] = np.mean(class_orange, axis=1)
R_sample[2] = np.mean(class_xing_zi, axis=1)
R_sample[3] = np.mean(class_you_zi, axis=1)

print(R_sample)
# 第二种选取办法：直接指定
# R_apple = np.array([[80], [150]])
# R_orange = np.array([[60], [100]])

# 绘制代表点
plt.plot(R_sample[0,0], R_sample[0,1], 'rx', label='Apple Center')
plt.plot(R_sample[1,0], R_sample[1,1], 'ro', label='Orange Center')
plt.plot(R_sample[2,0], R_sample[2,1], 'r+', label='xingzi Center')
plt.plot(R_sample[3,0], R_sample[3,1], 'r*', label='youzi Center')

# 待识别样本特征向量

plt.plot(X[0, :], X[1, :], 'k^', label='Unknown Sample')


d = np.zeros((X.shape[1] , 4))


# 计算待识别样本与两类代表点之间的距离
for i in range(X.shape[1]):
    d[i,0] = np.sum((X[:,i] - R_sample[0]) ** 2)
    d[i,1] = np.sum((X[:,i] - R_sample[1]) ** 2)
    d[i,2] = np.sum((X[:,i] - R_sample[2]) ** 2)
    d[i,3] = np.sum((X[:,i] - R_sample[3]) ** 2)

print(d)
#根据距离判断类别
min_d = np.zeros(X.shape[1])
class_X = np.empty(X.shape[1], dtype='<U10')
for i in range(X.shape[1]):
    min_d[i] = np.argmin(d[i,:])
    if min_d[i] == 0:
        class_X[i] = 'apple'
    elif min_d[i] == 1:
        class_X[i] = 'orange'
    elif min_d[i] == 2:
        class_X[i] = 'xingzi'
    elif min_d[i] == 3:
        class_X[i] = 'youzi'
print(min_d)
print(class_X)

b_mid = np.zeros(6)
k_mid = np.zeros(6)

b_mean = np.zeros(6)
k_mean = np.zeros(6)


count = 0 ;

for i in range(3):
    for j in range(i+1,4):
        k_mid[count] = -1 / ((R_sample[i,0] - R_sample[j,0]) / (R_sample[i,1] - R_sample[j,1]))
        b_mid[count] = (R_sample[i,0] + R_sample[j,0]) / 2 - k_mid[count] * ((R_sample[i,1] + R_sample[j,1]) / 2)

        k_mean[count] = (R_sample[i,0] - R_sample[j,0]) / (R_sample[i,1] - R_sample[j,1])
        b_mean[count] = R_sample[i,0] - k_mean[count] * R_sample[i,1]
        count = count + 1

x_values = np.linspace(60, 300, 400)
y_mean =np.zeros((6,400))
y_mid =np.zeros((6,400))
for i in range(6):
    y_mean[i] = (x_values - b_mean[i]) / k_mean[i]
    y_mid[i] = (x_values - b_mid[i]) / k_mid[i]


# 计算判决线的斜率和截距
# k_mid1 = -1 / ((R_apple[0] - R_orange[0]) / (R_apple[1] - R_orange[1]))
# b_mid1 = (R_apple[0] + R_orange[0]) / 2 - k_mid1 * ((R_apple[1] + R_orange[1]) / 2)
#
# k_mean1 = (R_apple[0] - R_orange[0]) / (R_apple[1] - R_orange[1])
# b_mean1 = R_apple[0] - k_mean1 * R_apple[1]
#
# # 画判决线
# x_values = np.linspace(60, 260, 400)
#
# # 判决线 (平均值)
# y_mean = (x_values - b_mean1) / k_mean1
#
# # 判决线 (中点)
# y_mid = (x_values - b_mid1) / k_mid1

#绘制判决线
for i in range(6):
    c = f'C{i}'
    #plt.plot(x_values, y_mean[i], '-', color=c)
    plt.plot(x_values, y_mid[i], '--', color=c)

# 设置图形属性
plt.grid()
plt.axis('equal')
plt.xlim(60, 300)  # 设置x轴范围
plt.ylim(75, 100)  # 设置y轴范围
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left',framealpha=0.5)
plt.title(f'The classified sample is: {class_X}')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()
