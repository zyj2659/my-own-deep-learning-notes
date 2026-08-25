import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
X = torch.tensor(digits.images, dtype=torch.float32).unsqueeze(1)
y = torch.tensor(digits.target, dtype=torch.long)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128, 10),
        )
        self.p=333

    def forward(self, x):
        return self.backbone(x)





class Trainer:
    def __init__(self, model, **kwargs):
        self.model = model
        self.loss_fn = kwargs.get('loss_fn', nn.CrossEntropyLoss())
        lr = kwargs.get('lr', 0.001)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.tt=222

    def train(self, X, y, **kwargs):
        epochs = kwargs.get('epochs', 200)
        log_every = kwargs.get('log_every', 40)
        tt = kwargs.get('tt',111)
        print(tt)
        for epoch in range(epochs):
            y_pred = self.model(X)
            loss = self.loss_fn(y_pred, y)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            if epoch % log_every == 0:
                print(f"epoch {epoch:3d}: loss={loss.item():.4f}")


    def evaluate(self,X,y):
        with torch.no_grad():
            pred = self.model(X).argmax(dim=1)
            acc = (pred == y).float().mean()
            print(pred)
            print(X)
        return acc





# 按间距中的绿色按钮以运行脚本。
if __name__ == '__main__':
    model = Net()#神经网络层次
    trainer = Trainer(model)
    trainer.train(X_train,y_train,tt=10)
    print(trainer.evaluate(X_test,y_test))



