######################################################
# 演示最近邻法程序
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
# 在图像中展示已知样本和待识别样本，并显示待识别样本的类别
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

#看看有错没
print("apple",class_apple)
print("orange",class_orange)
print("xingzi",class_xing_zi)
print("youzi",class_you_zi)
print("unknown",X)#看一眼

# 在二维平面上绘制两类点
plt.plot(class_apple[0, :], class_apple[1, :], 'x', label='apple')
plt.plot(class_orange[0, :], class_orange[1, :], 'o', label='orange')
plt.plot(class_xing_zi[0, :], class_xing_zi[1, :], '+', label='xingzi')
plt.plot(class_you_zi[0, :], class_you_zi[1, :], '*', label='youzi')

# 待识别样本特征向量
plt.plot(X[0, :], X[1, :], 'k^', label='Unknown Sample')

# 计算与所有样本的距离

d_apple = np.zeros((X.shape[1],class_apple.shape[1])) # 初始化苹果类样本的距离数组
d_orange = np.zeros((X.shape[1],class_orange.shape[1]))  # 初始化桔子类样本的距离数组
d_xing_zi = np.zeros((X.shape[1],class_xing_zi.shape[1]))  # 初始化桔子类样本的距离数组
d_you_zi = np.zeros((X.shape[1],class_you_zi.shape[1]))  # 初始化桔子类样本的距离数组

# 计算距离
for j in range(X.shape[1]):
    for i in range(class_apple.shape[1]):
        d_apple[j,i] = np.sum((X[:, j]- class_apple[:, i]) ** 2)

    for i in range(class_orange.shape[1]):
        d_orange[j,i] = np.sum((X[:,j] - class_orange[:, i]) ** 2)

    for i in range(class_xing_zi.shape[1]):
        d_xing_zi[j,i] = np.sum((X[:,j] - class_xing_zi[:, i]) ** 2)

    for i in range(class_you_zi.shape[1]):
        d_you_zi[j,i] = np.sum((X[:,j] - class_you_zi[:, i]) ** 2)

print(d_apple)
print(d_orange)
print(d_xing_zi)
print(d_you_zi)#打印看一眼


d = np.zeros((X.shape[1], class_apple.shape[1] + class_orange.shape[1]+class_xing_zi.shape[1]+class_you_zi.shape[1]))
# 合并距离并找到最小距离及其索引
for i in range(X.shape[1]):
    d[i,:] = np.concatenate((d_apple[i,:], d_orange[i,:],d_xing_zi[i,:],d_you_zi[i,:]))

min_distance_index = np.zeros(X.shape[1])
for i in range(X.shape[1]):
    min_distance_index[i] = np.argmin(d[i,:])
#
# # 根据最小点的类别给出待识别点的类别
X_class = np.empty(X.shape[1], dtype='<U10')

for i in range(X.shape[1]):
    if min_distance_index[i] < class_apple.shape[1]:
        X_class[i] = 'apple'
    elif min_distance_index[i] < class_apple.shape[1]+class_orange.shape[1]:
        X_class[i] = 'orange'
    elif min_distance_index[i] < class_apple.shape[1]+class_orange.shape[1]+class_xing_zi.shape[1]:
        X_class[i] = 'xingzi'
    elif min_distance_index[i] < class_apple.shape[1] + class_orange.shape[1]+class_xing_zi.shape[1]+class_you_zi.shape[1]:
        X_class[i] = 'youzi'
    # 在图中添加图例
plt.grid()
plt.legend()
print(X_class)
# 显示结果

plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()
