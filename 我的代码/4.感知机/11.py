import numpy as np
import matplotlib.pyplot as plt


def ganzhiqi(w, Train_Data, buchang, order='normal'):
    loop = 0
    while True:
        b = w.copy()  # 保存当前权值
        # 根据 order 选择迭代顺序
        if order == 'normal':
            idx = list(range(Train_Data.shape[1]))
        elif order == 'reverse':
            idx = list(range(Train_Data.shape[1] - 1, -1, -1))
        elif order == 'random':
            idx = list(np.random.permutation(Train_Data.shape[1]))
        else:
            print('未知顺序，使用原顺序')
            idx = list(range(Train_Data.shape[1]))

        for i in idx:  # 对每个样本进行训练
            a = np.dot(w.T, Train_Data[:, i])  # 计算加权和
            if a <= 0:  # 如果分类错误
                w = w + buchang * Train_Data[:, i].reshape(-1, 1)  # 更新权值
            print(f"Iteration {loop + 1}: a = {a}, w = {w.T}")
            loop += 1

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


def huitu(w_1, color='r', label='Decision Boundary'):
    x1_vals = np.linspace(0, 1, 100)
    x2_vals = (-w_1[0, 0] * x1_vals - w_1[2, 0]) / w_1[1, 0]  # 计算对应的x2
    plt.plot(x1_vals, x2_vals, color=color, linewidth=0.8, label=label)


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

# 增广向量
att_1 = np.ones((1, n_1))
att_2 = np.ones((1, n_2))
Train_Data = np.hstack((Class_1, -Class_2))  # 结合Class_1和Class_2
Train_Data = np.vstack((Train_Data, np.hstack((att_1, -att_2))))  # 增加偏置项

w = np.array([[1], [1], [1]])  # 初始权重
w2 = np.array([[10], [10], [10]])
w3 = np.array([[0], [0], [0]])

# ==================== 实验一：只改变初值（步长0.5，原顺序） ====================
print('==================== 实验一：不同初值 ====================')
w_1 = ganzhiqi(w, Train_Data, 0.5)
w_2 = ganzhiqi(w2, Train_Data, 0.5)
w_3 = ganzhiqi(w3, Train_Data, 0.5)

print('--- w_1 最终权值 ---'); print(w_1.T)
print('--- w_2 最终权值 ---'); print(w_2.T)
print('--- w_3 最终权值 ---'); print(w_3.T)

print('--- w_1 验证集 ---'); labels1 = classify(w_1, val)
print('--- w_2 验证集 ---'); labels2 = classify(w_2, val)
print('--- w_3 验证集 ---'); labels3 = classify(w_3, val)

# ==================== 实验二：只改变步长（初值[1,1,1]，原顺序） ====================
print('==================== 实验二：不同步长 ====================')
w_4 = ganzhiqi(w, Train_Data, 0.1)
w_5 = ganzhiqi(w, Train_Data, 0.5)
w_6 = ganzhiqi(w, Train_Data, 1)
w_7 = ganzhiqi(w, Train_Data, 2)

print('--- rho=0.1 最终权值 ---'); print(w_4.T)
print('--- rho=0.5 最终权值 ---'); print(w_5.T)
print('--- rho=1   最终权值 ---'); print(w_6.T)
print('--- rho=2   最终权值 ---'); print(w_7.T)

print('--- rho=0.1 验证集 ---'); labels4 = classify(w_4, val)
print('--- rho=0.5 验证集 ---'); labels5 = classify(w_5, val)
print('--- rho=1   验证集 ---'); labels6 = classify(w_6, val)
print('--- rho=2   验证集 ---'); labels7 = classify(w_7, val)

# ==================== 实验三：只改变迭代顺序（初值[1,1,1]，步长0.5） ====================
print('==================== 实验三：不同迭代顺序 ====================')
np.random.seed(0)  # 固定随机种子，保证 random 顺序可复现
w_8 = ganzhiqi(w, Train_Data, 0.5, 'normal')
w_9 = ganzhiqi(w, Train_Data, 0.5, 'reverse')
w_10 = ganzhiqi(w, Train_Data, 0.5, 'random')

print('--- 原顺序  最终权值 ---'); print(w_8.T)
print('--- 逆序    最终权值 ---'); print(w_9.T)
print('--- 随机顺序最终权值 ---'); print(w_10.T)

print('--- 原顺序   验证集 ---'); labels8 = classify(w_8, val)
print('--- 逆序     验证集 ---'); labels9 = classify(w_9, val)
print('--- 随机顺序 验证集 ---'); labels10 = classify(w_10, val)

# ==================== 图1：不同初值对比 ====================
plt.figure()
plt.scatter(Class_1[0, :], Class_1[1, :], marker='*', c='b', s=100, label='Class 1')
plt.scatter(Class_2[0, :], Class_2[1, :], marker='o', c='r', s=100, label='Class 2')
plt.scatter(val[0, :], val[1, :], marker='+', c='g', s=100, label='val')
huitu(w_1, 'r', 'init=[1,1,1]')
huitu(w_2, 'b', 'init=[10,10,10]')
huitu(w_3, 'g', 'init=[0,0,0]')
plt.xlim(0.6, 1); plt.ylim(0.3, 0.8)
plt.title('Experiment 1: different initial weights (rho=0.5)')
plt.xlabel('x1'); plt.ylabel('x2'); plt.grid(); plt.legend()
plt.show()

# ==================== 图2：不同步长对比 ====================
plt.figure()
plt.scatter(Class_1[0, :], Class_1[1, :], marker='*', c='b', s=100, label='Class 1')
plt.scatter(Class_2[0, :], Class_2[1, :], marker='o', c='r', s=100, label='Class 2')
plt.scatter(val[0, :], val[1, :], marker='+', c='g', s=100, label='val')
huitu(w_4, 'r', 'rho=0.1')
huitu(w_5, 'b', 'rho=0.5')
huitu(w_6, 'g', 'rho=1')
huitu(w_7, 'm', 'rho=2')
plt.xlim(0.6, 1); plt.ylim(0.3, 0.8)
plt.title('Experiment 2: different step sizes (init=[1,1,1])')
plt.xlabel('x1'); plt.ylabel('x2'); plt.grid(); plt.legend()
plt.show()

# ==================== 图3：不同迭代顺序对比 ====================
plt.figure()
plt.scatter(Class_1[0, :], Class_1[1, :], marker='*', c='b', s=100, label='Class 1')
plt.scatter(Class_2[0, :], Class_2[1, :], marker='o', c='r', s=100, label='Class 2')
plt.scatter(val[0, :], val[1, :], marker='+', c='g', s=100, label='val')
huitu(w_8, 'r', 'normal')
huitu(w_9, 'b', 'reverse')
huitu(w_10, 'g', 'random')
plt.xlim(0.6, 1); plt.ylim(0.3, 0.8)
plt.title('Experiment 3: different iteration orders (init=[1,1,1], rho=0.5)')
plt.xlabel('x1'); plt.ylabel('x2'); plt.grid(); plt.legend()
plt.show()