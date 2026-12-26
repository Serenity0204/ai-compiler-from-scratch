# 第 02 章　把 PyTorch 模型带进 C++

> **这一章你会得到**：一条从 PyTorch 到我们 IR 的路，之后所有章节都用真实训练好的模型。  
> **对应代码**：[`models.py`](models.py)、[`export.py`](export.py)、[`importer.h`](importer.h)、[`importer.cpp`](importer.cpp)、[`dataset.cpp`](dataset.cpp)  
> **Demo**：`./build/ch02_import`（源码 [`demo.cpp`](demo.cpp)）

---

## 1. 为什么需要这一步？

上一章我们用手写 `add_node` 建图。真实模型有几十层、几万个权重，当然不能手写。

训练是 PyTorch 的强项，编译是我们的工作。两边需要一个**交接文件**，这就是编译器的**前端（frontend）**要处理的事。

> **类比**：建筑师画好蓝图交给施工队。施工队不需要知道建筑师怎么想出来的，只要蓝图写得清楚。

业界常见的蓝图格式是 ONNX。它是二进制的 protobuf 格式，要读它就得带一个外部库。我们自己定义一个**打开就能看懂**的格式，几十行 C++ 就能解析，概念完全相同。

---

## 2. 两个文件

![导出流程](images/ch02_export.svg)

一个模型 = 一个文本文件 + 一个二进制文件：

- **`.tgraph`**：有哪些运算、谁接谁。人可以直接读。
- **`.bin`**：所有权重，一个接一个的 float32，没有任何分隔。

打开 `models/mlp.tgraph` 看看：

```
tgraph 1
name mlp
input x 1,1,28,28
const fc1.weight 128,784 0
const fc1.bias 128 401408
const fc2.weight 64,128 401920
...
node Flatten flatten x
node Gemm fc1 flatten,fc1.weight,fc1.bias
node Relu relu1 fc1
...
output softmax
```

一行一件事，第一个词说明这一行是什么：

| 开头 | 格式 | 意思 |
|---|---|---|
| `input` | 名字 形状 | 模型的输入 |
| `const` | 名字 形状 **字节偏移** | 权重；数据在 `.bin` 的哪里 |
| `node` | 运算 名字 输入 [设定] | 一个运算；结果和它同名 |
| `output` | 名字 | 模型的输出 |

**字节偏移（offset）** 就是「从第几个字节开始」。`fc1.weight` 有 128 × 784 = 100,352 个数字，每个 4 字节，共 401,408 字节。所以下一个 `fc1.bias` 从 401408 开始。

`Gemm`（General Matrix Multiply）就是全连接层：`y = W·x + b`，名字沿用 ONNX 的习惯。

---

## 3. Python 端：用 torch.fx 录下模型

PyTorch 模型是一段会执行的 Python 代码，怎么把它变成清单？用 `torch.fx`：

1. 它拿一个**假的**输入去跑 `forward()`。
2. 这个假输入不含数字，只会**记录**「有人对我做了什么」。
3. 跑完就得到一份操作清单。

```python
traced = fx.symbolic_trace(model)
for node in traced.graph.nodes:
    ...
    elif isinstance(m, nn.Linear):
        params = [add_const(f"{t}.weight", m.weight)]
        if m.bias is not None:
            params.append(add_const(f"{t}.bias", m.bias))
        # A sequence [1, tokens, features] stays a matrix: the layer is applied to every token.
        is_sequence = len(node.meta["tensor_meta"].shape) == 3
        assert is_sequence or m.bias is not None
        add_node("MatMul" if is_sequence else "Gemm", node, args + params)
```

先存权重，有 bias 的话也存起来，再写一个节点。现在只要看 `"Gemm"` 就好：`is_sequence` 是给进阶篇的，GPT 的输入是一整句话（每个词一行），这时改写成 `MatMul`（第 17 章）。

`add_const` 做两件事：把数字接到 `.bin` 的尾巴，并把当时的长度写进文本当作偏移。

遇到不认识的层，脚本会直接报错 `NotImplementedError`。**宁可拒绝，也不要悄悄漏掉一层。**

### 两个示范模型

| | 结构 | 为什么选它 |
|---|---|---|
| **MLP** | 三个全连接层 + ReLU + Dropout | 最简单；权重很多、计算很少 |
| **CNN** | 五个卷积 + BatchNorm + 残差 + 池化 | 迷你版 ResNet；权重很少、计算很多 |

它们的「体质」刚好相反。第 11、14 章会看到，同样的优化对它们的效果天差地别。

模型已经训练好放在 `models/`，所以**你不需要装 PyTorch**。想自己训练的话：

```bash
pip install torch numpy
python steps/ch02_import/train.py --mnist 放四个gz文件的目录
```

---

## 4. C++ 端：importer

读取的主体就是一个循环加一串 `if`：

```cpp
Graph g;
std::map<std::string, int> symbols;  // value name -> value id
...
while (std::getline(file, line)) {
  std::istringstream is(line);
  std::string keyword;
  is >> keyword;
  if (keyword.empty() || keyword[0] == '#') continue;
  ...
}
```

**两个新工具：**

- `std::istringstream`：把一行文字当成 `cin` 来读，`is >> x` 会自动按空格切开。
- `std::map<std::string, int>`：字典。文件里用**名字**，IR 里用**编号**，`symbols` 负责翻译。编译器里管这个叫**符号表（symbol table）**。

读到 `const` 时，从 `.bin` 复制权重：

```cpp
Tensor t = make_tensor(DType::F32, parse_ints(shape));
check(offset + t.bytes() <= blob.size(), where + "weight file is too small");
std::memcpy(t.f32.data(), blob.data() + offset, t.bytes());
symbols[name] = g.add_constant(name, t);
```

第二行很重要：文件是外面来的，**永远不要相信它**。如果文件被截断而我们没检查，`memcpy` 就会读到不属于我们的内存。

读到 `node` 时：

```cpp
for (const std::string& in : split(inputs_text, ',')) {
  check(symbols.count(in) > 0, where + "undefined value " + in);
  inputs.push_back(symbols[in]);
}
...
symbols[name] = g.add_node(op, name, inputs, attrs);
```

形状不用写在文件里，因为第 01 章的形状推导会自己算。

`where` 是 `"models/mlp.tgraph:12: "` 这样的前缀，任何错误都会告诉你**哪个文件第几行**。好的错误信息能省下大量时间，这也是专业工具与玩具的差别之一。

> **小细节：字节顺序。** 一个 float 是 4 个字节，哪个放前面？我们约定用 little-endian（低位在前），x86 与 ARM 电脑都是这样，所以可以直接 `memcpy`。MNIST 的 idx 文件用的是相反的 big-endian，因此 [`dataset.cpp`](dataset.cpp) 里的 `read_be32` 要手动把字节拼起来。

---

## 5. 跑起来

```bash
./build/ch02_import
```

```
== 1. What the files contain ==
mlp: 8 nodes, 109386 parameters (427.3 KB as f32)
  ops: Flatten x1 Gemm x3 Identity x1 Relu x2 Softmax x1
cnn: 22 nodes, 29162 parameters (113.9 KB as f32)
  ops: Add x1 AvgPool x1 BatchNorm x5 Conv2D x5 Flatten x1 Gemm x1 MaxPool x2 Relu x5 Softmax x1

== 2. The MLP as a graph ==
graph mlp {
  input  %x : f32[1, 1, 28, 28]
  %flatten = Flatten(%x) : f32[1, 784]
  %fc1 = Gemm(%flatten, @fc1.weight, @fc1.bias) : f32[1, 128]
  %relu1 = Relu(%fc1) : f32[1, 128]
  %drop = Identity(%relu1) : f32[1, 128]
  %fc2 = Gemm(%drop, @fc2.weight, @fc2.bias) : f32[1, 64]
  %relu2 = Relu(%fc2) : f32[1, 64]
  %fc3 = Gemm(%relu2, @fc3.weight, @fc3.bias) : f32[1, 10]
  %softmax = Softmax(%fc3) : f32[1, 10]
  return %softmax
}

== 3. One input image ==
. . . . . . . . . . . . . . . . . . . .
. . + ####+ + . . . . . . . . . . . . .
. . ##############################+ . .
. . + + + + ######################+ . .
. . . . . . . . + . + + + + . ####+ . .
. . . . . . . . . . . . . . + ####. . .
. . . . . . . . . . . . . . ####+ . . .
. . . . . . . . . . . . . + ####. . . .
. . . . . . . . . . . . + ####+ . . . .
. . . . . . . . . . . . + ####. . . . .
. . . . . . . . . . . . ####+ . . . . .
. . . . . . . . . . . + ####. . . . . .
. . . . . . . . . . + ####+ . . . . . .
. . . . . . . . . . ######. . . . . . .
. . . . . . . . . ######. . . . . . . .
. . . . . . . . . ####+ . . . . . . . .
. . . . . . . . ####+ . . . . . . . . .
. . . . . . . + ####+ . . . . . . . . .
. . . . . . + ######+ . . . . . . . . .
. . . . . . + ######. . . . . . . . . .
. . . . . . + ####. . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . .
shape [1, 1, 28, 28], label 7
```

看点：

- MLP 的参数是 CNN 的将近 4 倍，但 CNN 的计算量是 MLP 的 50 倍（第 03 章会算）。
- 图里有个 `Identity`，它是训练用的 Dropout，推理时什么都不做。第 04 章会把它删掉。

---

## 6. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 导出前忘了 `model.eval()` | BatchNorm、Dropout 用训练模式，答案不同 | `export_tgraph` 第一行就调用 |
| `nn.Linear` 的权重方向搞反 | 形状检查会报错，除非刚好是方阵 | 记住 PyTorch 是 `[输出, 输入]` |
| 偏移用「第几个数字」而不是「第几个字节」 | 读到别人的权重 | 统一用字节，并检查范围 |
| 用文字模式打开二进制文件 | Windows 上会偷偷改掉某些字节 | 打开时加上 `std::ios::binary` |

---

## 7. 练习

1. `fc2.weight` 的形状是 `[64, 128]`，偏移是 401920。请验证这个偏移，并算出 `fc2.bias` 的偏移。
2. 动手：把 `models/mlp.tgraph` 复制成 `build/broken.tgraph`（`.bin` 也复制一份），把某个 `Relu` 改成 `Rellu`，然后执行 `./build/tnc build/broken.tgraph`。错误信息说了什么？
3. 如果要支持 `nn.LeakyReLU`，Python 端和 C++ 端各要改哪里？

<details>
<summary>答案</summary>

1. `fc1.bias` 从 401408 开始，占 128 × 4 = 512 字节，所以下一个是 401920，正确。`fc2.weight` 占 64 × 128 × 4 = 32768 字节，因此 `fc2.bias` 在 434688。
2. 会看到类似 `tnc: error: build/broken.tgraph:12: unknown op Rellu`，直接指出行号。
3. Python：在 `export.py` 加一个 `elif isinstance(m, nn.LeakyReLU)`，并把 `negative_slope` 写成设定。C++：在 `OpKind` 与名字表加一项、`Attrs` 加一个字段、importer 认得这个设定、`infer_shape` 加一个 case，解释器再加计算（第 03 章）。新增一个运算会牵动每一层，这就是真实编译器维护者的日常。

</details>

---

## 本章小结

- 前端负责把外部格式翻译成 IR，并**挡住所有坏输入**。
- 结构用文本，数据用二进制，用字节偏移连起来。
- 符号表把名字对应到编号。

> **面试时可以这样说**：「我用 torch.fx 做 symbolic trace，把模型导出成自定义的文本图加二进制权重。C++ importer 没有任何依赖，对未定义的值、不认识的算子、截断的权重文件都会给出带行号的错误。」

上一章：[第 01 章](../ch01_graph/README.md)　｜　下一章：[第 03 章　参考解释器](../ch03_interpreter/README.md)
