# CV 深度学习课程 · 使用说明（小白版）

> 从零开始，跟着做就能把环境配好、把 notebook 跑起来。全程不需要懂原理，照抄命令即可。
>
> 如果你更想「让 AI 帮你自动配」，请看 [`docs/环境配置指令_给智能体.md`](docs/环境配置指令_给智能体.md)，把那份文件直接丢给 AI 智能体（比如 Claude Code），它会自己按步骤执行。

---

## 0. 这个项目是什么

一套「图像基础 → 数字识别 → PyTorch → 检测项目」的视觉识别课程，代码都在 Jupyter notebook 里，一共 19 个笔记本（第 0 课到第 18 课），编号越大越靠后，**从 `notebooks/01_...` 开始按顺序学**。

```
test/
├── README.md              # 本文件（给人看的说明）
├── requirements.txt       # 依赖清单
├── docs/
│   ├── 学习路径.md         # 课程进度大纲
│   └── 环境配置指令_给智能体.md   # 给 AI 智能体看的环境配置指令
├── notebooks/             # 全部课程笔记本（.ipynb）
├── mini_cv/               # 手写的图像处理库（第 1~4 课产物）
├── digit_recognizer/      # 手写数字识别器（第 5~7 课产物）
├── test_images/           # 测试图片
└── 总结/                   # 每课的文字总结，随时回看
```

需要装的东西（就这些）：**Miniconda（conda）+ 一个 Python 环境 + 几个库 + Jupyter**。下面一步步来。

---

## 1. 第一步：装 Miniconda

conda 是「环境管理器」，作用是给每个项目一个**互不干扰的 Python 环境**。装它，后面的坑能少一半。
在进行多个项目管理时，可以避免环境冲突。

### 1.1 先看看自己装没装

打开终端（Windows 上叫「命令提示符」或 PowerShell，在开始菜单搜「cmd」或「终端」），输入：

```bash
conda --version
```

- 如果打印出类似 `conda 24.5.0` → **已经装好了，直接跳到第 2 步**。
- 如果提示「不是内部或外部命令」→ 继续下面安装。

### 1.2 安装（没装才做）

1. 打开 Miniconda 下载页（推荐 Miniconda，比 Anaconda 轻量）：
   <https://docs.conda.io/en/latest/miniconda.html>
2. 下载 **Windows 64-bit** 的安装包（`.exe`）。
3. 双击运行，一路点「Next」，**建议勾选 "Add Miniconda3 to my PATH"**（这样 `conda` 命令在任何终端都能用）。
4. 装完后，**关掉所有终端窗口，重新开一个新终端**，再执行 `conda --version` 验证。

> 如果刚才没勾「Add to PATH」，也没关系：以后都用开始菜单里的「Anaconda Prompt」或「Miniconda Prompt」打开终端，`conda` 一样能用。

---

## 2. 第二步：创建环境

在终端里依次执行（环境名 `learn` 可以随便改，这里统一叫 `learn`）：

```bash
conda create -n learn python=3.10 -y
```

等它跑完（要下载一些东西，几分钟），然后**激活**这个环境：

```bash
conda activate learn 
```
激活这个环境，后续的操作在环境里完成。
激活成功后，命令提示符前面会出现 `(learn)`，表示已经进入这个环境。以后每次要跑这个项目，都先执行这一句。

---

## 3. 第三步：装依赖

### 3.1 先进到项目目录

把下面路径换成你自己放这个项目的目录，例如：这里以我的项目路径举了一个例子，具体看你的项目程序放到了哪个文件夹下
记得替换！！一定要进入到你的路径中去

```bash
cd D:\ComVision\code\test
```

### 3.2 装基础库（快）

这一步输入命令后，可以完成所需依赖的安装

```bash
pip install -r requirements.txt
```

这一步装 `numpy`、`opencv-python`、`matplotlib`、`scikit-learn`、`jupyter`。

> 国内网络慢的话，先给 pip 换成清华源（一次设置，永久生效）：
> ```bash
> pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
> ```

### 3.3 装 PyTorch（重头戏）

PyTorch 分 **CPU 版**和 **GPU/CUDA 版**，这里根据你有没有 NVIDIA 显卡二选一。

#### 有 NVIDIA 显卡（推荐）

先看一下你的显卡驱动支持什么版本的 CUDA：我这里时12.x，根据你的显卡驱动进行更改，安装

```bash
nvidia-smi
```

看输出**右上角**那行 `CUDA Version: xx.x`：
- 显示 `12.x` → 执行：
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
  ```
- 显示 `11.x` → 执行：
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
  ```

> 这一步体积较大（1~2 GB），耐心等它下完。

#### 没有 NVIDIA 显卡

```bash
pip install torch torchvision
```

### 3.4 验证装好没

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

- 输出 `True` → GPU 版装成功，训练会很快。
- 输出 `False` → 没关系，能跑，只是慢一些（CPU 在算）。

---

## 4. 第四步：启动 Jupyter

在项目目录里（保持第 3.1 步的 `cd` 位置，且已 `conda activate cv`）执行：
也就是进入到你的目录下后，确保已经激活了你的环境，下面的bash是假的，如果按照步骤进行，环境名应该是learn

```bash
jupyter notebook
```

浏览器会自动打开一个文件列表。**双击进入 `notebooks` 文件夹**，从 `01_图像基础_灰度与二值化.ipynb` 开始学。

- 点一个代码单元格，按 **Shift + Enter** 执行，输出会显示在下方。
- 从上到下一个个 cell 执行，别跳着跑（后面的 cell 依赖前面的结果）。

> 想一键指定目录启动也行（把路径换成你的）：
> ```bash
> jupyter notebook --notebook-dir="D:\ComVision\code\test"
> ```

---

## 5. YOLOv8 阶段（第 16 课起）#还未完善

学到第 16 课「读 yolov8 真实源码」时，还需要装一个 `ultralytics` 包：

```bash
pip install ultralytics
```

（它只在这之后的课用到，前面 1~15 课不需要，可以先不装。）

---

## 6. 常见问题（FAQ）

| 现象 | 原因 / 解决 |
|---|---|
| `conda` 不是内部或外部命令 | 没装 Miniconda，或装了但没重启终端 / 没勾 Add to PATH。重开终端再试，或去「开始菜单」找 Anaconda Prompt |
| `conda activate cv` 报错 | 第一次用要先执行 `conda init` 然后重开终端，或者换 `source activate cv` |
| `pip install` 特别慢 / 超时 | 换清华源（见 3.2 节）再装 |
| `nvidia-smi` 不是内部或外部命令 | 没装 NVIDIA 显卡驱动，或没装驱动，直接走「没有 NVIDIA 显卡」分支 |
| `torch.cuda.is_available()` 是 `False` | 可能装了 CPU 版 torch；重新按 3.3 节用 `--index-url` 装 CUDA 版 |
| `No module named 'mini_cv'` | 因为没在**项目根目录**（`test/`）启动 Jupyter。回到第 4 步，用 `--notebook-dir` 指定项目根目录 |
| 关不掉 Jupyter | 回到启动它的终端，按 `Ctrl + C`，再输入 `y` 回车 |
