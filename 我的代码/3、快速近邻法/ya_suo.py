import numpy as np
import matplotlib.pyplot as plt


def NNforCondense(Xr, x):
    """
    一般近邻算法
    输入:
    - Xr: 训练样本，形状为 (n_samples, n_features + 1)，
           最后一列为样本类别
    - x: 待分类样本，形状为 (n_features,)

    输出:
    - rClass: 返回值，x在Xr中最近邻的样本类别
    - xClass: 返回值，x的样本类别
    """
    # 获取训练样本的行数
    row, col = Xr.shape

    # 初始化距离数组
    Xdist = np.zeros(row)

    # 计算待分类样本与所有训练样本的距离
    for i in range(row):
        Xdist[i] = np.linalg.norm(x[:2] - Xr[i, :2]) ** 2  # 计算欧氏距离的平方

    # 按距离排序并获取索引
    ind = np.argsort(Xdist)

    # 找到最近邻样本和其类别
    Xnn = Xr[ind[0], :]
    rClass = Xnn[2]  # 最近邻的类别
    xClass = x[2]  # 待分类样本的真实类别

    return rClass, xClass

def yasuo(Xstore,Xgab):
    while True:
        Xoldstore = Xstore.copy()
        j = 0
        while j < Xgab.shape[0]:
            sClass, gClass = NNforCondense(Xstore, Xgab[j])  # 最近邻分类
            if sClass != gClass:
                Xstore = np.vstack((Xstore, Xgab[j]))  # 添加错误分类样本
                Xgab = np.delete(Xgab, j, axis=0)
            else:
                j += 1

        if Xoldstore.shape[0] == Xstore.shape[0] or Xgab.shape[0] == 0:
            break
    return Xstore

def error_num(val,X_N,X_NTE):#错误率计算
    num_e1 = 0
    num_e2 = 0
    for j in range(val.shape[0]):
        rClass, jClass = NNforCondense(X_N, val[j, :])  # 使用原始训练样本
        if rClass != jClass:  # 错误分类
            num_e1 += 1
        rClass, jClass = NNforCondense(X_NTE, val[j, :])  # 使用剪辑后的训练样本
        if rClass != jClass:  # 错误分类
            num_e2 += 1
    return num_e1,num_e2

#加载数据
trian = np.load('KNN_train_20000.npy')
val = np.load('KNN_val_20000.npy')

Xstore = trian[0, :].reshape(1, -1)
Xgab = trian[1:, :]#做准备

yasuo_train = yasuo(Xstore,Xgab)#压缩一下

e1,e2 = error_num(val,trian,yasuo_train)

print(e1,e2)

np.save('压缩训练集', yasuo_train)

Xcurstore1 = yasuo_train[yasuo_train[:, 2] == 1, :2]
Xcurstore2 = yasuo_train[yasuo_train[:, 2] == 2, :2]

plt.figure()
plt.scatter(Xcurstore1[:, 0], Xcurstore1[:, 1], color='red', marker='o', label='Class 1')
plt.scatter(Xcurstore2[:, 0], Xcurstore2[:, 1], color='blue', marker='*', label='Class 2')
plt.axis([-5, 5, -5, 5])
plt.title('Distribution map of compressed sample')
plt.legend()
plt.show()



