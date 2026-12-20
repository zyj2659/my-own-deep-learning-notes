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

def jian_ji(X_NT,X_NR):#考试样本，参考样本
    for k in range(1):  # 剪辑次数
        row, col = X_NT.shape
        j = 0
        while j < row:
            rClass, jClass = NNforCondense(X_NR, X_NT[j, :])  # 找到类别
            if rClass != jClass:  # 如果类别不同，去除错误样本
                X_NT = np.delete(X_NT, j, axis=0)
                row -= 1
            else:
                j += 1
    return X_NT #返回剪辑后样本

def jian_ji_gai(train):
    s = 3
    Xcur = train.copy()
    loop = 0
    Xold = train.copy()
    K = 2

    while loop < K:
        Xn = Xcur.copy()
        Xold = Xcur.copy()
        Xcur = np.empty((0, Xn.shape[1]))
        row1, col = Xn.shape
        uu = np.random.uniform(0, s, row1).astype(int)  # 产生0到s之间的随机数并取整

        for i in range(s):  # 样本随机划分为s个子集
            Xi = Xn[uu == i]  # test set
            r = (i + 1) % s  # 取余数
            Xr = Xn[uu == r]  # reference set

            j = 0
            while j < len(Xi):
                rClass, jClass = NNforCondense(Xr, Xi[j])  # 最近邻分类
                if rClass != jClass:  # 类别不同，去除错误样本
                    Xi = np.delete(Xi, j, axis=0)
                else:
                    j += 1
            Xcur = np.vstack((Xcur, Xi))

        if Xold.shape[0] == Xcur.shape[0]:
            loop += 1
        else:
            loop = 0
    return Xcur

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
#加载数据
trian = np.load('KNN_train_20000.npy')
val = np.load('KNN_val_20000.npy')

# # 设置考试样本和参考样本
# X_NT = np.vstack((trian[:5600, :], trian[8000:13600, :]))
# X_NR = np.vstack((trian[5600:8000, :], trian[13600:16000, :]))
#
# trian_NTE = jian_ji(X_NT,X_NR)#获得压缩后样本
#trian_NTE = np.load('剪辑训练集.npy')
trian_NTE = np.load('剪辑训练集-多次剪辑.npy')
Xstore = trian_NTE[0, :].reshape(1, -1)
Xgab = trian_NTE[1:, :]#做准备

yasuo_train = yasuo(Xstore,Xgab)#压缩一下

e1,e2 = error_num(val,trian,yasuo_train)

print(e1,e2)

np.save('剪辑+压缩训练集', yasuo_train)

Xcurstore1 = yasuo_train[yasuo_train[:, 2] == 1, :2]
Xcurstore2 = yasuo_train[yasuo_train[:, 2] == 2, :2]

plt.figure()
plt.scatter(Xcurstore1[:, 0], Xcurstore1[:, 1], color='red', marker='o', label='Class 1')
plt.scatter(Xcurstore2[:, 0], Xcurstore2[:, 1], color='blue', marker='*', label='Class 2')
plt.axis([-5, 5, -5, 5])
plt.title('Distribution map of compressed sample')
plt.legend()
plt.show()
