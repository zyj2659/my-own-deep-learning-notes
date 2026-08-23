# numpy 函数速查（进 PyTorch 前必看）

> 核心：**向量化**——别用 for 遍历，直接对整数组运算。
> PyTorch 里把 `np` 换成 `torch`、`axis` 换成 `dim`，几乎一一对应。

## 一、创建数组

| 函数 | 数学含义 | 何时用 |
|---|---|---|
| `np.array([[..],[..]])` | 手写矩阵 | 造小例子 |
| `np.zeros((h,w))` | 全 0 | 初始化输出 |
| `np.ones((h,w))` | 全 1 | 造均值核 |
| `np.full((h,w), v)` | 全 v | 造背景图 |
| `np.arange(n)` | 0..n-1 | 生成序号 |
| `np.linspace(a,b,n)` | a 到 b 等分 n 个点 | 造渐变 |

## 二、形状操作

| 函数 | 用途 |
|---|---|
| `a.shape` | 查看形状 |
| `a.reshape(h, w)` | 改形状 |
| `a.reshape(n, -1)` | `-1` = 这一维自动算（展平常用） |
| `a.ravel()` / `a.flatten()` | 拍平成一维 |

## 三、索引和切片（左闭右开）

| 写法 | 含义 |
|---|---|
| `a[i]` | 第 i 个元素 |
| `a[i:j]` | 第 i 到 j-1（不含 j） |
| `a[:, 0]` | 第 0 列 |
| `a[0, :]` | 第 0 行 |
| `a[:, :, 0]` | 三维第 0 通道（R 通道） |
| `a[[1,2,3]]` | 花式索引：一次取多个 |
| `a[a > 5]` | 布尔索引：取满足条件的 |

## 四、广播（broadcasting）

形状不同时自动补。例：`(N,64) - (64,)` → 向量复制成 N 行再减。

## 五、聚合 + axis（最容易混）

| 函数 | 含义 |
|---|---|
| `a.sum()` | 全部求和 |
| `a.sum(axis=0)` | 每**列**求和 |
| `a.sum(axis=1)` | 每**行**求和 |
| `a.mean()` / `a.max()` / `a.min()` | 平均/最大/最小 |
| `a.argmax()` | 最大值的**索引** |

## 六、排序和统计

| 函数 | 含义 |
|---|---|
| `np.argsort(a)` | 排序后的**索引**（不是值） |
| `np.bincount(labels).argmax()` | 投票（出现最多的） |
| `np.random.permutation(n)` | 0~n-1 随机排列（打乱） |

## 七、逐元素运算

| 函数 | 数学 |
|---|---|
| `a ** 2` | $a^2$ |
| `np.sqrt(a)` | $\sqrt{a}$ |
| `np.abs(a)` | $\|a\|$ |
| `np.clip(a, lo, hi)` | 截断到 [lo, hi] |
| `np.where(cond, A, B)` | 条件真取 A，否则 B |

## 八、类型和判断

| 函数 | 含义 |
|---|---|
| `a.dtype` | 数据类型 |
| `a.astype(np.float64)` | 转类型（int→float） |
| `np.array_equal(a, b)` | 完全一致？ |
| `np.allclose(a, b)` | 近似一致？（允许浮点误差） |
| `np.inf` | 无穷大 |

## 九、速查表

| 场景 | 函数 |
|---|---|
| 造图/背景 | `np.zeros` `np.full` |
| 展平图像 | `a.reshape(n, -1)` |
| 取 R 通道 | `img[:, :, 0]` |
| 一次取多个 | `a[[0, 2, 5]]` |
| 按条件取 | `a[a > 5]` |
| 每行求和 | `a.sum(axis=1)` |
| 距离排序 | `np.argsort(d)` |
| 投票 | `np.bincount(labels).argmax()` |
| 二值化 | `np.where(a >= T, 255, 0)` |
| 限幅 | `np.clip(a, 0, 255)` |
| 转浮点 | `a.astype(np.float64)` |
| 对比结果 | `np.allclose(a, b)` |
