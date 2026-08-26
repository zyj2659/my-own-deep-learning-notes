# Python 读源码速查：类 / 继承 / 变量 / 方法

> 读 yolov8 源码（第 16 课）时反复踩的坑，整理成一张速查。以后读任何 Python 工程，卡在"这方法哪来的 / 这是变量还是函数 / 括号怎么调的"，回来翻这一张。
>
> **C++ 视角一句话**：Python 的 `class` ≈ C++ 的 `struct` + 绑在上面的成员函数。

---

## 0. 三条总规则（先记住这三条，后面全是展开）

1. **看 `()` 和 `=`**：跟 `()` 的是方法（`def` 定义的）；用 `=` 赋值的是变量。
2. **找方法沿继承链往上**：`对象.方法()` 用哪个实现，从对象的真实类型开始、沿父类一路往上找，第一个同名的就是它。
3. **对象加括号 = 调 `__call__`**：`model(x)` 不是魔法，是调 `model.__call__(x)`。

---

## 1. 变量（属性）vs 方法（函数）—— 今天最核心的坑

| | Python | 怎么判断 | C++ 对照 |
|---|---|---|---|
| 变量 / 属性 | `self.model` | 用 `=` 赋值来的，**没有 `def`** | 成员变量 `int model;` |
| 方法 / 函数 | `self.train()` | 用 `def` 定义，**带 `self`** | 成员函数 `void train();` |

```python
self.model = None        # model 是【变量】：= 赋值，别去找 def model
self.model.train()       # train 是【方法】：有 ()，是 def 定义的
```

- `self.model` → **变量**（存的是某个对象）
- `.train()` `.to()` `.forward()` → **方法**

> ⚠️ 坑：看到 `self.model.train()` 别去找 `def model`——`model` 是变量不是方法，根本没有 `def model`。

---

## 2. 继承 + 覆盖（override）

**子类写一个和父类同名的函数，子类的赢。** 调 `self.方法()` 时，从对象真实类型开始往上找，先找到谁用谁。

```python
class 父类:
    def get_model(self):
        raise NotImplementedError      # 占位：故意不干活

class 子类(父类):
    def get_model(self):               # 同名 → 覆盖父类
        return DetectionModel(...)     # 真干活

obj = 子类()
obj.get_model()   # 调子类的。父类那个没被删，还能 super().get_model() 调它
```

实战对应：
- `BaseTrainer.criterion` 抛 `NotImplementedError`，`DetectionTrainer.criterion` 覆盖它、真算损失。
- `BaseModel.forward` 单尺度，`DetectionModel.forward` 覆盖它、加 augment 岔路口。
- `train`：子类**没写** → 不覆盖 → 继承父类的。

> 判断：**有同名 = 覆盖；没同名 = 继承。**

---

## 3. 找"这个 train 到底是谁的" —— 两个命令

眼睛搜代码太慢，直接问 Python：

```python
type(obj).mro()                         # ① 打印继承链（就是"找方法的顺序"）
inspect.getsourcefile(type(obj).train)  # ② 直接输出"这个方法定义在哪个文件"
```

例子：`self.model` 是 `DetectionModel` 时：

```python
type(self.model).mro()
# [DetectionModel, BaseModel, nn.Module, object]   ← 从前往后找 train
# 前两个都没有 → nn.Module 有 → 是 nn.Module.train
# 定义在 torch/nn/modules/module.py（不是 YOLO 里！）
```

> **记死这条**：`对象.方法()` 用哪个 = 沿 `type(对象).mro()` 从前往后找，第一个定义了的就是它。
> 你之前找不到 `.train()` `.to()` `.forward()`，就是因为它们在 `torch/nn/modules/module.py`，不在 YOLO 项目里。

---

## 4. 括号到底发生了什么 —— `__call__`

Python 规矩：**对象加括号 = 调这个对象的 `__call__` 方法。**

```python
model(x)              # 你写的
  → model.__call__(x) # Python 自动
    → self.forward(x) # __call__ 里写死的一句（nn.Module 里）
```

- `nn.Module.__call__` 在 `torch/nn/modules/module.py`，里面就是 `self.forward(...)`（实际上 `__call__ = _call_impl`）。
- 所以 `forward` 是"名字约定"：你写个叫 `forward` 的方法，框架的 `__call__` 就调它。
- C++ 对照：`__call__` ≈ 运算符重载 `operator()`，`model(x)` ≈ `model.operator()(x)`。

---

## 5. 字典 vs 列表 —— 两个中括号

```python
TASK_MAP[self.task][0](cfg_dict, verbose=...)
```

| 写法 | 作用 | 操作的容器 |
|---|---|---|
| `[self.task]` | 用**键**查 | 字典 `{}`（键 → 值） |
| `[0]` | 用**下标**取 | 列表 `[]`（第几个） |
| `(...)` | 实例化类 = 调 `__init__` | — |

两个 `[]` 长得一样，但一个是"查字典（按名）"，一个是"取列表（按位）"。

---

## 6. `self.xxx = ...` 就是赋值，别找 def

Python 里你随时可以 `self.xxx = 值` 给对象挂一个变量，**不用提前声明**（C++ 要声明成员变量，Python 不用）。

```python
self.model = None                   # 占位
self.model = 'yolov8n.pt'           # 换成字符串
self.model = DetectionModel(...)    # 换成真模型
```

同一个 `self.model`，值一路变。所以"`self.model` 从哪传进来"→ 顺着 `__init__` 和赋值语句往上找，**而不是找 `def model`**。

字典写入同理：`self.overrides['model'] = self.cfg` 是"往字典存值"（键 `'model'`，值 `self.cfg`），**不是读取**。

---

## 7. 同名不同物 —— 看缩进

```python
class A:
    def train(self): ...   # 方法：缩进在 class 里，带 self

def train(...): ...        # 函数：顶格，不在 class 里
```

名字可以一样，但**完全不同**。`对象.train()` 调方法；`train()` 直接调函数。

---

## 8. 训练一条链（实战串讲）

```
图片 batch
  └─ self.model(batch['img'])    → __call__ → forward → _forward_once（跑 parse_model 搭的网络）
       └─ self.criterion(preds)  → 子类覆盖的 criterion → Loss.__call__ → 算 box/cls/dfl 损失
            └─ loss.backward()   → 反算每个权重的梯度
                 └─ optimizer.step() → 更新权重
```

- `.train()` **不是前向**，只是切训练模式（把 `self.training = True`）。
- `.to(device)` 是把参数搬到 GPU/CPU。

---

## 9. 三问法 + 主体 vs 胶水

读任何一段代码先问：
1. **这是网络还是训练？** 网络看 `forward`，训练看 `optimizer`/`backward`。
2. **这行对应五步哪一步？** `zero_grad` / `forward` / `loss` / `backward` / `step`。
3. **这个 `self.xxx` 从哪传进来？** 沿 `__init__` 往上找。

**主体 vs 胶水判断**：这段代码会让**权重变 / 数据流变**吗？
- 会 → **主体**（搭网络 / 前向 / 损失 / 更新），仔细看。
- 不会 → **胶水**（`if`/config/多卡/续训/画图），标黑盒、跳过。

---

## 10. 一表速查（今天踩的坑）

| 疑问 | 答案 |
|---|---|
| `self.model` 是啥 | 变量，不是方法，`=` 赋值来的 |
| `self.model.train()` 用哪个 train | `nn.Module.train`（在 torch 里），沿 mro 找到的 |
| `forward` 为啥嵌套 `_forward_once` | `forward` 是固定入口 + 岔路口；`_forward_once` 是可复用实现 |
| 子类父类同名函数 | 子类覆盖父类（override） |
| `TASK_MAP[a][0](...)` | 查字典 → 取列表 → 实例化（调 `__init__`） |
| `obj(x)` 发生了什么 | 调 `obj.__call__(x)` |
| 怎么找"方法定义在哪" | `type(obj).mro()` + `inspect.getsourcefile` |
| 为什么 `.to()`/`.train()` 能用 | 都是 `nn.Module` 的方法，继承来的 |
