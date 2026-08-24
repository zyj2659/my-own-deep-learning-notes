# 这是一个示例 Python 脚本。

# 按 Shift+F10 执行或将其替换为您的代码。
# 按 双击 Shift 在所有地方搜索类、文件、工具窗口、操作和设置。
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# 1. 加载数据（主线①用过同一个数据集）
digits = load_digits()
X = torch.tensor(digits.data, dtype=torch.float32)   # (1797, 64) 已展平的像素
y = torch.tensor(digits.target, dtype=torch.long)    # 标签 0~9（分类标签用 long）

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"训练集 {X_train.shape[0]} 张 | 测试集 {X_test.shape[0]} 张")




model = nn.Sequential(
    nn.Linear(64, 300),   # 64 像素 → 128 神经元
    nn.ReLU(),
    nn.Linear(300, 10),   # 128 → 10 个类别分数
)

# 3. 分类用交叉熵 + Adam
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)




# 按间距中的绿色按钮以运行脚本。
if __name__ == '__main__':

    for epoch in range(300):
        y_pred = model(X_train)
        loss = loss_fn(y_pred, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 50 == 0:
            print(f"epoch {epoch:3d}: loss={loss.item():.4f}")

    with torch.no_grad():
        logits = model(X_test)  # 输出 10 个分数
        pred = logits.argmax(dim=1)  # 取每行最大分数的索引 = 预测的数字
        acc = (pred == y_test).float().mean()
    print(f"测试准确率: {acc * 100:.2f}%")
    print(f"对比：主线① KNN 的准确率是 99%")