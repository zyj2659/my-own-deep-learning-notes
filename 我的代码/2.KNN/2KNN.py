######################################################
# 随机样本生成程序
# 功能：生成2000个随机样本，分为两类，并绘制样本的二维分布图
# 使用的库：
# - NumPy (版本 >= 1.21.0)
# - Matplotlib (版本 >= 3.4.0)
# Python版本：3.7及以上
#
# 输入数据：
# 无
#
# 输出：
# 在图像中展示两类样本的分布，分别标记为红色圆点和蓝色星号
# 并将生成的数据存储为 'NN_2000.npy'
######################################################

import numpy as np
import matplotlib.pyplot as plt
import time

def KNN(K,train,val):
    X_feature = train[:, :2]
    y_feature = val[:2]
    d = np.sum((X_feature - y_feature) ** 2, axis=1)
    #找K个距离最小的样本
    index = np.argsort(d)[:K]
    cls = train[index,2]
    values, counts = np.unique(cls, return_counts=True)
    predict = values[np.argmax(counts)]
    return predict


def error_rate(real , pre):
    a = real[:,2]
    rate = np.mean(a != pre)
    return rate


def sample(num):
    # 清理环境
    np.random.seed(123)  # 设置随机种子以保证可复现性
    train_num = int(0.8*num)
    X = np.vstack([
        np.random.randn(num, 2) + 1,  # 第一类样本
        np.random.randn(num, 2) - 1  # 第二类样本
    ])
    # 添加标签
    labels = np.array([1] * num + [2] * num).reshape(-1, 1)
    X = np.hstack((X, labels))  # 将标签添加到数据中
    X1 = X[:num, :]
    X2 = X[num:, :]
    x_train = np.vstack((
        X1[:train_num, :],
        X2[:train_num, :]
    ))
    # 划分测试集
    x_val = np.vstack((
        X1[train_num:, :],
        X2[train_num:, :]
    ))
    return x_train,x_val


train,val = sample(10000)
cls = np.zeros(val.shape[0])
rate = np.zeros(51)
time1 = np.zeros(51)

for i in range(1,102,2):
    start = time.perf_counter()
    for j in range(val.shape[0]):
        cls[j] = KNN(i, train, val[j])
    rate[(i-1)//2] = error_rate(val, cls)
    end = time.perf_counter()
    time1[(i-1)//2] = end - start


train2,val2 = sample(1000)
cls2 = np.zeros(val2.shape[0])
rate2 = np.zeros(51)
time2 = np.zeros(51)

for i in range(1,102,2):
    start = time.perf_counter()
    for j in range(val2.shape[0]):
        cls2[j] = KNN(i, train2, val2[j])
    rate2[(i-1)//2] = error_rate(val2, cls2)
    end = time.perf_counter()
    time2[(i - 1) // 2] = end - start

# K值
K_values = np.arange(1, 102, 2)

C1 = np.full(51, train.shape[0] * val.shape[0])
C2 = np.full(51, train2.shape[0] * val2.shape[0])

# 创建1行3列的子图
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# (a) 错误率
axes[0].plot(K_values, rate, marker='o', markersize=3,
             label='20000 samples')
axes[0].plot(K_values, rate2, marker='s', markersize=3,
             label='2000 samples')
axes[0].set_xlabel('K')
axes[0].set_ylabel('Error Rate')
axes[0].set_title('(a) Error Rate Comparison')
axes[0].legend()
axes[0].grid()

# (b) 运行时间
axes[1].plot(K_values, time1, marker='o', markersize=3,
             label='20000 samples')
axes[1].plot(K_values, time2, marker='s', markersize=3,
             label='2000 samples')

# 每隔10个K值标注一次运行时间
for j in range(0, 51, 10):
    axes[1].annotate(f'{time1[j]:.3f}',
                     (K_values[j], time1[j]),
                     textcoords='offset points',
                     xytext=(0, 8), ha='center', fontsize=8)

    axes[1].annotate(f'{time2[j]:.3f}',
                     (K_values[j], time2[j]),
                     textcoords='offset points',
                     xytext=(0, -12), ha='center', fontsize=8)

axes[1].set_xlabel('K')
axes[1].set_ylabel('Time (seconds)')
axes[1].set_title('(b) Running Time Comparison')
axes[1].legend()
axes[1].grid()

# (c) 距离计算次数
axes[2].plot(K_values, C1, marker='o', markersize=3,
             label='20000 samples')
axes[2].plot(K_values, C2, marker='s', markersize=3,
             label='2000 samples')

# 标注距离计算次数
axes[2].annotate(f'{C1[0]:,}',
                 (K_values[0], C1[0]),
                 textcoords='offset points',
                 xytext=(10, -15), ha='left', fontsize=9)

axes[2].annotate(f'{C2[0]:,}',
                 (K_values[-1], C2[0]),
                 textcoords='offset points',
                 xytext=(-10, 8), ha='right', fontsize=9)

axes[2].set_xlabel('K')
axes[2].set_ylabel('Distance Calculations')
axes[2].set_title('(c) Distance Calculation Comparison')
axes[2].ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
axes[2].legend()
axes[2].grid()

np.save('KNN_train_20000.npy', train)
np.save('KNN_val_20000.npy',   val)
np.save('KNN_train_2000.npy',  train2)
np.save('KNN_val_2000.npy',    val2)

print('数据已经存放')


plt.tight_layout()
plt.show()


