import zyj_nn
import numpy as np
import  dataset


arr1 = np.load("1.npy")
arr2 = np.load("2.npy")
arr3 = np.load("3.npy")
arr4 = np.load("4.npy")

data = dataset.data_load2(arr1,arr2,arr3,arr4)#得到打乱顺序的数据

labels = data[:, 0].astype(int)
features = data[:, 1:25].astype(float)
#
# norm = np.linalg.norm(data[:, 1:25], axis=0, keepdims=True)
#
# data_norm = np.hstack((data[:, 0:1],data[:, 1:25] / norm))


act_function = [zyj_nn.relu(),
                zyj_nn.linear()]

net = zyj_nn.net([24, 32, 4],act_function)

loss_fn = zyj_nn.softmax_cross_entropy()

epoch = 20
count = data.shape[0]*epoch

for i in range(count):

    j = i%data.shape[0]
    x = data[j, 1:25]
    label = int(data[j, 0])
    label -= 1
    y_true = np.zeros(4)
    y_true[label] = 1.0

    y = net.forward(x)#前向
    loss = loss_fn.function(y, y_true)
    d_logits = loss_fn.backward(y, y_true)
    net.backward(lr=0.001, next_layer_delta=d_logits)#更新
    if (i + 1) % 100 == 0:
        print(f"step {i + 1}/{count}, loss={loss:.4f}")


correct = 0
total = len(features)

for i in range(total):
    x = features[i]                # 或者 data_norm[i, 1:25]
    true_label = int(labels[i])    # 如果标签是1~4，要先减1

    if 1 <= true_label <= 4:
        true_label -= 1

    logits = net.forward(x)        # 前向
    pred_label = np.argmax(logits) # 取概率最大的类别

    if pred_label == true_label:
        correct += 1

acc = correct / total
print("准确率:", acc)