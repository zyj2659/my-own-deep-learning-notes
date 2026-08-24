# 这是一个示例 Python 脚本。

# 按 Shift+F10 执行或将其替换为您的代码。
# 按 双击 Shift 在所有地方搜索类、文件、工具窗口、操作和设置。
import numpy as np
import torch


def print_hi(name):
    # 在下面的代码行中使用断点来调试脚本。
    print(f'Hi, {name}')  # 按 Ctrl+F8 切换断点。




# 按间距中的绿色按钮以运行脚本。
if __name__ == '__main__':
    torch.manual_seed(0)
    x = torch.linspace(-3, 3, 50)
    y_true = torch.abs(x)  # 目标：V 形（非线性）


    def train(params, forward, epochs=2000, lr=0.01):
        for _ in range(epochs):
            y_pred = forward()
            loss = ((y_pred - y_true) ** 2).mean()
            loss.backward()
            with torch.no_grad():
                for p in params:
                    p -= lr * p.grad
                    p.grad.zero_()
        return loss.item()




    # C：2 个 ReLU 单元（7 参数）
    p1 = torch.tensor(1.0, requires_grad=True);
    q1 = torch.tensor(0.0, requires_grad=True)
    u1 = torch.tensor(1.0, requires_grad=True)
    p2 = torch.tensor(1.0, requires_grad=True);
    q2 = torch.tensor(0.0, requires_grad=True)
    u2 = torch.tensor(1.0, requires_grad=True);
    c2 = torch.tensor(0.0, requires_grad=True)
    params = [p1, q1, u1, p2, q2, u2, c2]
    forward_C = lambda: u1 * torch.relu(p1 * x + q1) + u2 * torch.relu(p2 * x + q2) + c2
    print(f"C 2个ReLU单元(7参数)   loss = {train(params, forward_C):.4f}")
    print(p1,p2)


