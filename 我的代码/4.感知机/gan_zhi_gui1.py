import numpy as np
import matplotlib.pyplot as plt
import numpy as np


def ganzhiqi(w,Train_Data,buchang):
    loop = 0
    while True:
        b = w.copy()  # 保存当前权值
        for i in range(Train_Data.shape[1]):  # 对每个样本进行训练
            a = np.dot(w.T, Train_Data[:, i])  # 计算加权和
            if a <= 0:  # 如果分类错误
                w = w + buchang * Train_Data[:, i].reshape(-1, 1)  # 更新权值
            # 显示当前权重和加权和
            print(f"Iteration {loop + 1}: a = {a}, w = {w.T}")
            loop += 1

            # 绘制当前分类边界
            # f = f"{w[0, 0]}*x1 + ({w[1, 0]})*x2 + ({w[2, 0]})"
            # x1_vals = np.linspace(50, 260, 100)
            # x2_vals = (-w[0, 0] * x1_vals - w[2, 0]) / w[1, 0]  # 计算对应的x2
            # plt.plot(x1_vals, x2_vals, color='r', linewidth=0.5, label='Decision Boundary' if loop == 1 else "")

        if np.array_equal(b, w):  # 如果权重没有变化，退出循环
            break
    return w

def classify(w, X):
    N = X.shape[1]
    X_aug = np.vstack((X, np.ones((1, N))))
    a = np.dot(w.T, X_aug)
    labels = np.where(a.ravel() > 0, 1, 2)
    for i in range(N):
        print(f'样本 {X[:, i].tolist()}  a = {a[0, i]:+.4f}  -> Class {labels[i]}')
    return labels

def guiyi(x):
    row_norms = np.linalg.norm(x, axis=0, keepdims=True)  # 形状: (2, 1)

    # 2. 直接相除，利用广播机制完成按行归一化
    x_norm = x / row_norms
    return x_norm

Class_1 = np.array([[220., 240., 220., 175., 150.],
                    [ 90.,  95.,  95.,  95.,  90.]])
Class_1 = guiyi(Class_1)


Class_2 = np.array([[80., 85., 85., 84., 76.],
                    [85., 80., 85., 80., 80.]])
Class_2 = guiyi(Class_2)

val = np.array([[180., 205., 145., 90., 80.],
                [ 90.,  95.,  90., 80., 80.]])
val = guiyi(val)
# 获取样本的尺寸
m_1, n_1 = Class_1.shape
m_2, n_2 = Class_2.shape

# 绘图程序
plt.figure()
plt.scatter(Class_1[0, :], Class_1[1, :], marker='*', c='b', s=100, label='Class 1')
plt.scatter(Class_2[0, :], Class_2[1, :], marker='o', c='r', s=100, label='Class 2')
plt.scatter(val[0, :], val[1, :], marker='+', c='g', s=100, label='val')

# 增广向量
att_1 = np.ones((1, n_1))
att_2 = np.ones((1, n_2))
Train_Data = np.hstack((Class_1, -Class_2))  # 结合Class_1和Class_2
Train_Data = np.vstack((Train_Data, np.hstack((att_1, -att_2))))  # 增加偏置项

w = np.array([[1], [1], [1]])  # 初始权重

w1 = ganzhiqi(w,Train_Data,1)

print('输出最终权值:')
print(w1)

labels = classify(w1, val)
print(labels)

# 绘制当前分类边界
f = f"{w1[0, 0]}*x1 + ({w1[1, 0]})*x2 + ({w1[2, 0]})"
x1_vals = np.linspace(0, 1, 100)
x2_vals = (-w1[0, 0] * x1_vals - w1[2, 0]) / w1[1, 0]  # 计算对应的x2
plt.plot(x1_vals, x2_vals, color='r', linewidth=0.5, label='Decision Boundary')

# 绘制最终分类线
plt.xlim(0.3, 1)
plt.ylim(0.3, 1)
plt.title('Fixed incremental algorithm classification')
plt.xlabel('x1')
plt.ylabel('x2')
plt.grid()
plt.legend()
plt.show()