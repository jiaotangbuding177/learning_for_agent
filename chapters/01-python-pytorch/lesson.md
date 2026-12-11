# 第 1 天 · Python 与 PyTorch 基础

本章从几行表格数据出发，训练一个能根据输入预测数值的线性模型。下一章会把同一套训练流程用到前馈神经网络，并展开反向传播。

## 学习目标

完成本章后，你应能做到以下四件事。

- 用 Python 函数整理数据，用 Pandas 选取列，再转换为 NumPy 数组与 PyTorch 张量。
- 写出每批输入、目标和预测的形状，判断逐元素运算、矩阵乘法和广播分别在做什么。
- 手算简单线性模型的一次前向输出和均方误差，用自动求导核对梯度。
- 写出一段 CPU 训练循环，区分清除梯度、前向计算、反向传播和参数更新。

先备知识只需要能读懂一次函数和平均值。Python 中会用到列表、字典、函数、切片和 `for` 循环，下面都有对应例子。

## 1. 准备环境

本章可用 Windows PowerShell 和 Python 3.12，选择 CPU 版 PyTorch。下面的命令在仓库外的临时目录建一个独立环境。后续运行示例时沿用同一个 PowerShell 窗口。

```powershell
python -m venv "$env:TEMP/learning-agent-day01"
$learningPython = Join-Path $env:TEMP "learning-agent-day01/Scripts/python.exe"
& $learningPython -m pip install numpy pandas
& $learningPython -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $learningPython -c "import numpy, pandas, torch; print(numpy.__version__, pandas.__version__, torch.__version__)"
```

最后一行应打印三个版本号。安装命令可按自己的系统和计算平台查询。[PyTorch 官方安装页](https://pytorch.org/get-started/locally/)

## 2. 从 Python 列表到张量

这个例子中，每条记录有一个输入 `x` 和一个目标 `y`。`to_float` 接受一个字典并返回新字典，列表推导式把函数应用到每条记录。Pandas 的 `frame[["x"]]` 保留表格的二维结构，转换后每行对应一个样本。

```python
import numpy as np
import pandas as pd
import torch


def to_float(row):
    return {"x": float(row["x"]), "y": float(row["y"])}


rows = [{"x": "-1", "y": "1"}, {"x": "0", "y": "3"}, {"x": "1", "y": "5"}]
frame = pd.DataFrame([to_float(row) for row in rows])
features = frame[["x"]].to_numpy(dtype=np.float32, copy=True)
targets = frame[["y"]].to_numpy(dtype=np.float32, copy=True)
x = torch.from_numpy(features)
y = torch.from_numpy(targets)

print(tuple(x.shape), x.dtype)  # (3, 1) torch.float32
print(x[:2])                     # 前两个样本，形状为 (2, 1)
```

把这段和下一节的代码按顺序放入同一脚本运行。这里 `(3, 1)` 表示三个样本、每个样本一个数。`frame["x"]` 取出的是 Series，转换成数组后只有一个轴，形状是 `(3,)`。`torch.from_numpy` 会共享 NumPy 数组的内存，这里用 `copy=True` 从表格取出独立、可写的数组。

### 先预测，再验证

在代码末尾运行下列语句前，先写出各自的形状和含义。

```python
print((x * y).shape, (x.T @ y).shape, (x - y.squeeze(1)).shape)
```

- `x * y` 对应位置相乘，结果是 `(3, 1)`。
- `x.T @ y` 按矩阵乘法对三个位置的乘积求和，结果是 `(1, 1)`，本例中的值为 4。
- `x - y.squeeze(1)` 把 `(3, 1)` 和 `(3,)` 广播成 `(3, 3)`，每个预测样本会和三个目标分别相减。计算损失前可以用 `assert prediction.shape == y.shape` 捕获这种问题。

## 3. 前向、损失、梯度和更新

模型写成 $\hat y_i = w x_i + b$。前向计算得到每个预测。均方误差 $L = \frac{1}{n}\sum_i(\hat y_i-y_i)^2$ 将一批误差缩成一个数。反向传播根据前向计算记录的运算关系，求出损失对各参数的导数。以 SGD 为例，每个参数减去「学习率 × 梯度」。

先把 $w$ 和 $b$ 都设为 0。本例的预测是 `[0, 0, 0]`，误差是 `[-1, -3, -5]`，所以初始损失是 $35/3$。对每个误差的平方求导后，$\partial L/\partial w = 2\,\mathrm{mean}((\hat y-y)x)=-8/3$，$\partial L/\partial b = 2\,\mathrm{mean}(\hat y-y)=-6$。学习率为 0.1 时，首次更新把 $w$ 调到约 0.2667，把 $b$ 调到 0.6。

```python
from torch import nn

model = nn.Linear(1, 1)
with torch.no_grad():
    model.weight.zero_()
    model.bias.zero_()

loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

for step in range(60):
    optimizer.zero_grad()
    prediction = model(x)
    assert prediction.shape == y.shape
    loss = loss_fn(prediction, y)
    loss.backward()
    if step == 0:
        print("初始损失", loss.item())
        print("首次梯度", model.weight.grad.item(), model.bias.grad.item())
    optimizer.step()

with torch.no_grad():
    print("训练后参数", model.weight.item(), model.bias.item())
    print("训练后损失", loss_fn(model(x), y).item())
```

`loss.backward()` 会将梯度累加到参数的 `.grad`。每轮先调用 `optimizer.zero_grad()`，本轮更新就只用本轮计算产生的梯度。`optimizer.step()` 之后才得到新参数，所以上面在循环结束后重新前向计算一次。`torch.no_grad()` 适合参数初始化和本例的最终评估。

### 自测

1. 只把训练步数改成 1。比较最后打印的 $w$ 和 $b$ 与手算结果。
2. 临时去掉 `optimizer.zero_grad()`，在第 1 步和第 2 步打印梯度，再恢复该行重跑。观察第 2 步的梯度如何变化。你也可以暂时跳过参数更新，这时两次前向使用相同参数，更容易观察梯度累加。
3. 预估训练后的模型对 `x = 2` 的输出，再用形状为 `(1, 1)` 的张量推理，核对结果。

## 建议阅读

- 看 Pandas 如何选列和转换，再看 NumPy 的形状、索引和广播。[Pandas 入门 · 创建与选择数据](https://pandas.pydata.org/docs/user_guide/10min.html) · [NumPy 基础入门](https://numpy.org/doc/stable/user/absolute_beginners.html)
- 用中文教材补张量运算和自动微分。读「数据操作」的索引、按元素运算、广播，以及「自动微分」中的基础示例。[《动手学深度学习》数据操作](https://zh.d2l.ai/chapter_preliminaries/ndarray.html) · [自动微分](https://zh.d2l.ai/chapter_preliminaries/autograd.html)
- 对照 PyTorch 的 Quickstart 看模型定义与训练循环。再读自动求导教程的梯度计算部分。[PyTorch Quickstart](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html) · [PyTorch Autograd](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)

学完后做[第 1 天作业](assignment.md)。
