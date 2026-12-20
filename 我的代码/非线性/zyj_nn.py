import numpy as np
import pickle

class activation_function:#定义一个激活函数父类，额好像继承了个寂寞
    def function(self, x):
        raise NotImplementedError

    def grad(self, x):
        raise NotImplementedError

class loss_function:
    def function(self, y_pred, y_true):
        raise NotImplementedError

    def backward(self, y_pred, y_true):
        raise NotImplementedError

class softmax_cross_entropy(loss_function):
    def _softmax(self, logits):
        # 减最大值防止 exp 溢出
        shift = logits - np.max(logits)
        exp = np.exp(shift)
        return exp / np.sum(exp)

    def function(self, logits, y_true):
        probs = self._softmax(logits)
        return -np.sum(y_true * np.log(probs + 1e-12))

    def backward(self, logits, y_true):
        probs = self._softmax(logits)
        return probs - y_true

class linear(activation_function):
    def function(self, x):
        return x
    def grad(self, x):
        return np.ones_like(x)

class relu(activation_function):
    def function(self, input):
        return np.maximum(0, input)
    def grad(self, input):
        return np.where(input > 0, 1.0, 0.0)

class sigmoid(activation_function):
    def function(self, input):
        return 1 / (1 + np.exp(-input))
    def grad(self, input):
        s = self.function(input)
        return s * (1.0 - s)

class layer:#神经元组成的一层
    #神经元个数，输入个数，输出？
    def __init__(self,input_num,neurons_count,ac_function):
        self.w = np.random.randn(neurons_count, input_num) * 0.1
        self.b = np.zeros(neurons_count)
        self.act = ac_function
    #前向计算
    def forward(self,x):
        self.z = np.dot(self.w, x) + self.b
        self.input = x
        self.output = self.act.function(self.z)
        return self.output
    #反向计算
    def backward(self,next_layer_delta,lr):#计算误差信号 然后更新参数
        self.dZ =  next_layer_delta * self.act.grad(self.z)
        self.w_grad = np.outer(self.dZ, self.input)
        self.b_grad = self.dZ
        dX = np.dot(self.w.T, self.dZ)

        self.w -= lr * self.w_grad
        self.b -= lr * self.b_grad
        return dX

class net:#网络类别，给一个数组，数组长度是层数，每个数字是神经元个数,激活函数可以传入列表，决定每一层的激活函数
    def __init__(self,layer_sizes,ac_function):
        self.layers = []
        self.layer_size = layer_sizes
        for i in range(len(layer_sizes) - 1):
            input_num = layer_sizes[i]  # 上一层输出
            neurons_count = layer_sizes[i + 1]  # 这一层神经元个数

            if isinstance(ac_function, list):
                act = ac_function[i]
            else:
                act = ac_function

            self.layers.append(layer(input_num, neurons_count, act))

    def forward(self, x):
        current_data = x
        for layer in self.layers:
            current_data = layer.forward(current_data)
        return current_data

    def backward(self,lr,next_layer_delta):
        for lay in reversed(self.layers):
            next_layer_delta = lay.backward(next_layer_delta, lr)
        return next_layer_delta

    def save_net(self, path="model_params.pkl"):
        data = {
            "layer_sizes": self.layer_size,
            "params": [(lay.w, lay.b) for lay in self.layers],  # self.layers
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)

