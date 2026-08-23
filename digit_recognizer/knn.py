"""digit_recognizer.knn —— 最近邻分类器（KNN）。"""
import numpy as np


def knn_predict(X_train, y_train, x_test, k=3):
    """预测一个测试样本的标签。

    思想：找训练集里离 x_test 最近的 k 个样本，投票（多数决定）。

    注意这里的向量化：一次算出 x_test 到所有训练样本的距离，
    而不是用 for 循环一个个算（呼应热身期的向量化思维）。
    """
    # 广播：X_train 是 (N, 64)，x_test 是 (64,)，
    # 相减时 x_test 自动复制到每一行，得到 (N, 64) 的差矩阵
    distances = np.sqrt(((X_train - x_test) ** 2).sum(axis=1))

    # 距离从小到大排序，取前 k 个的索引
    nearest = np.argsort(distances)[:k]
    labels = y_train[nearest]

    # 投票：出现次数最多的标签（np.bincount 统计每个标签出现几次）
    return np.bincount(labels).argmax()


def accuracy(X_train, y_train, X_test, y_test, k=3):
    """在测试集上评估 KNN 的准确率（0~1）。"""
    correct = 0
    for x, y in zip(X_test, y_test):
        if knn_predict(X_train, y_train, x, k) == y:
            correct += 1
    return correct / len(X_test)
