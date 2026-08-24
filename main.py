# 这是一个示例 Python 脚本。

# 按 Shift+F10 执行或将其替换为您的代码。
# 按 双击 Shift 在所有地方搜索类、文件、工具窗口、操作和设置。
import torch
import torch.nn as nn


def print_hi(name):
    # 在下面的代码行中使用断点来调试脚本。
    print(f'Hi, {name}')  # 按 Ctrl+F8 切换断点。




# 按间距中的绿色按钮以运行脚本。
if __name__ == '__main__':

    torch.manual_seed(0)
    x = torch.linspace(-3, 3, 50).reshape(-1, 1)  # nn 需要二维输入 (N, 特征数)
    y_true = torch.abs(x)

    model = nn.Sequential(nn.Linear(1,4), nn.ReLU(), nn.Linear(4,4), nn.ReLU(), nn.Linear(4,1))

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

    for epoch in range(2000):
        y_pred = model(x)
        loss = loss_fn(y_pred, y_true)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 200 == 0:
            print(f"epoch {epoch:4d}: loss={loss.item():.4f}")

    print(f"\n最终 loss = {loss.item():.6f}")
    print("参数数量:", sum(p.numel() for p in model.parameters()))
    print(sum(p.numel() for p in model.parameters()))


