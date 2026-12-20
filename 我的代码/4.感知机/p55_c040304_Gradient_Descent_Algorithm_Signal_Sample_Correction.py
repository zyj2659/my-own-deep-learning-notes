"""
代码名称：固定增量算法编程
功能：实现固定增量算法，训练线性可分或不可分的样本，绘制样本和分类边界。
使用数据：固定的训练样本（线性可分或不可分）
使用库：numpy (版本>=1.21.0), matplotlib (版本>=3.4.0)
Python版本：3.7及以上
输入：训练样本
输出：最终权值和分类边界图
"""

import numpy as np
import matplotlib.pyplot as plt

# 训练样本
# 线性可分的样本
Class_1 = np.array([[0., 0.],
                    [0., 1.]])

Class_2 = np.array([[1., 1.],
                    [0., 1.]])

# 获取样本的尺寸
m_1, n_1 = Class_1.shape
m_2, n_2 = Class_2.shape

# 绘图程序
plt.figure()
plt.scatter(Class_1[0, :], Class_1[1, :], marker='*', c='b', s=100, label='Class 1')
plt.scatter(Class_2[0, :], Class_2[1, :], marker='o', c='b', s=100, label='Class 2')

# 增广向量
att_1 = np.ones((1, n_1))
att_2 = np.ones((1, n_2))
Train_Data = np.hstack((Class_1, -Class_2))  # 结合Class_1和Class_2
Train_Data = np.vstack((Train_Data, np.hstack((att_1, -att_2))))  # 增加偏置项

# 初始权值
w = np.array([[1], [1], [1]])  # 初始权重
p = 0.01  # 步长

loop = 0
while True:
    b = w.copy()  # 保存当前权值
    for i in range(4):  # 对每个样本进行训练
        a = np.dot(w.T, Train_Data[:, i])  # 计算加权和
        if a <= 0:  # 如果分类错误
            w = w + p * Train_Data[:, i].reshape(-1, 1)  # 更新权值
        # 显示当前权重和加权和
        print(f"Iteration {loop + 1}: a = {a}, w = {w.T}")
        loop += 1
        
        # 绘制当前分类边界
        f = f"{w[0, 0]}*x1 + ({w[1, 0]})*x2 + ({w[2, 0]})"
        x1_vals = np.linspace(-4, 4, 100)
        x2_vals = (-w[0, 0] * x1_vals - w[2, 0]) / w[1, 0]  # 计算对应的x2
        plt.plot(x1_vals, x2_vals, color='r', linewidth=0.5, label='Decision Boundary' if loop == 1 else "")
    
    if np.array_equal(b, w):  # 如果权重没有变化，退出循环
        break

# 输出最终权值
print('输出最终权值:')
print(w)

# 绘制最终分类线
plt.xlim(-4, 4)
plt.ylim(-4, 4)
plt.title('Fixed incremental algorithm classification')
plt.xlabel('x1')
plt.ylabel('x2')
plt.grid()
plt.legend()
plt.show()
