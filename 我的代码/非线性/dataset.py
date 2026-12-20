import numpy as np
import pandas as pd
import random

def data_load():
    df1 = pd.read_csv("data/data1.csv",header=None)
    df2 = pd.read_csv("data/data2.csv",header=None)
    df3 = pd.read_csv("data/data3.csv",header=None)
    df4 = pd.read_csv("data/data4.csv",header=None)


    arr1 = df1.to_numpy()
    arr2 = df2.to_numpy()
    arr3 = df3.to_numpy()
    arr4 = df4.to_numpy()

    # print(arr1.shape)
    # print(arr2.shape)
    # print(arr3.shape)
    # print(arr4.shape)
    return arr1,arr2,arr3,arr4

def data_load2(arr1,arr2,arr3,arr4):
    data = np.vstack((arr1,arr2,arr3,arr4))
    random.seed(42)
    idx = list(range(len(data)))
    random.shuffle(idx)
    data_shuffled = data[idx]

    return data_shuffled


def data_save(arr1,arr2,arr3,arr4):
    np.save('1', arr1)
    np.save('2', arr2)
    np.save('3', arr3)
    np.save('4', arr4)


