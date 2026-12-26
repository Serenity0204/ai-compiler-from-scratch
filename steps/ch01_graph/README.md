# 第 01 章　Tensor 与计算图

> **这一章你会得到**：编译器的地基，也就是一套能描述神经网络的数据结构（IR）。  
> **对应代码**：[`tensor.h`](tensor.h)、[`tensor.cpp`](tensor.cpp)、[`graph.h`](graph.h)、[`graph.cpp`](graph.cpp)  
> **Demo**：`./build/ch01_graph`（源码 [`demo.cpp`](demo.cpp)）

---

## 1. 为什么需要这一步？

编译器要改写一个程序，就得先**把程序变成它能检查、能修改的数据**。

PyTorch 模型是一段 Python 代码。要让 C++ 程序去问「这个卷积后面接的是不是 ReLU？」很困难。但如果模型已经是一个 `vector<Node>`，这个问题就只是一次查找。

编译器内部的这种表示方式叫 **IR（Intermediate Representation，中间表示）**。

> **类比**：老师改作文时，不会对着录音改，而是先把它写成文字稿。IR 就是模型的「文字稿」：可以划掉一句、调换两段、检查语法。

我们的 IR 由两样东西组成：

- **数据**：Tensor（第 2、3 节）
- **运算之间的关系**：计算图（第 4 节之后）

---

## 2. Tensor：形状与 stride

**Tensor（张量）** 就是多维数组。它有三个要素：

- **shape（形状）**：每一维有多大，例如 `[2, 3]` 是 2 行 3 列
- **dtype（数据类型）**：每个元素是什么，例如 `f32`（32 位浮点数）、`i8`（8 位整数）
- **数据本身**

问题来了：shape 可以是二维、四维，但**内存永远是一维的**，就是一条长长的格子。怎么把多维放进一维？

![stride](images/ch01_strides.svg)

最常见的方法是**一行放完再放下一行**，叫做 **row-major（行优先）**。于是要找 `m[i][j]`：

- `i` 加 1，要跳过一整行，也就是 3 格
- `j` 加 1，只要跳 1 格

「某个下标加 1 要跳几格」就叫 **stride（步长）**。有了 stride，任何维度的数组都用同一个公式找位置：

```
位置 = 下标0 × stride[0] + 下标1 × stride[1] + 下标2 × stride[2] + ...
```

### 手算一次

shape = `[1, 3, 4, 4]`，stride 是多少？**从右往左乘**：

| 维度 | 大小 | stride | 怎么来的 |
|---|---|---|---|
| 3（最右） | 4 | 1 | 最右边永远是 1 |
| 2 | 4 | 4 | 1 × 4 |
| 1 | 3 | 16 | 4 × 4 |
| 0 | 1 | 48 | 16 × 3 |

规则：**我的 stride = 右边那一维的 stride × 右边那一维的大小。**

### 代码

[`tensor.cpp`](tensor.cpp) 里就是这条规则：

```cpp
std::vector<int64_t> row_major_strides(const Shape& shape) {
  std::vector<int64_t> strides(shape.size(), 1);
  for (int i = static_cast<int>(shape.size()) - 2; i >= 0; i--) {
    strides[i] = strides[i + 1] * shape[i + 1];
  }
  return strides;
}
```

- 第一行先把所有 stride 设成 1，所以最右边那一维已经是对的。
- 循环从倒数第二维开始往左走，每次用右边的邻居来算。
- `static_cast<int>` 是必要的：`shape.size()` 是**无符号**整数，如果 shape 是空的，`0 - 2` 会变成一个超级大的正数。这是 C++ 新手最常踩的坑之一。

Tensor 本身的定义：

```cpp
struct Tensor {
  DType dtype = DType::F32;
  Shape shape;
  std::vector<float> f32;
  std::vector<int8_t> i8;
  std::vector<int32_t> i32;
  ...
};
```

三个 `vector` 每次只会用到一个，由 `dtype` 决定。为什么不用一块通用的字节数组？工业级编译器确实那样做，但那需要指针转型，每个地方都会变难读。我们选择**清楚优先**。

---

## 3. 布局（layout）：NCHW 与 NHWC

图片在神经网络里是四维的，每个字母代表一维：

- **N**：一次处理几张图（batch），我们固定为 1
- **C**：通道（channel），例如红绿蓝就是 3 个通道
- **H**、**W**：高和宽

同样的数据可以用不同的顺序放进内存：

![NCHW 与 NHWC](images/ch01_layouts.svg)

数据一模一样，只是**排队的顺序不同**。那为什么要在意？

因为我们的 MXU 每个 cycle 要吃「同一个像素的 16 个通道」。在 NHWC 里，它们紧紧相邻，一口气就能读走。在 NCHW 里，它们分散在内存各处，要跳着读 16 次。

PyTorch 默认用 NCHW，我们的加速器用 NHWC。所以**编译器必须负责转换布局**，这是第 04 章的重头戏之一。

现在只需要会一个动作：`transpose`，把维度重新排列。

```cpp
// out.shape[i] = in.shape[perm[i]]
Tensor transpose(const Tensor& in, const std::vector<int>& perm);
```

`perm`（permutation，排列）的读法是：**新的第 i 维，来自旧的第 perm[i] 维**。

```
旧：[N, C, H, W]    编号 0  1  2  3
perm = {0, 2, 3, 1}
新：[N, H, W, C]    分别来自旧的 0, 2, 3, 1
```

实现里有个好用的小技巧，像汽车的里程表一样计数：

```cpp
for (int d = rank - 1; d >= 0; d--) {
  idx[d]++;                       // 最右边的数字加 1
  if (idx[d] < out_shape[d]) break;  // 没有进位，结束
  idx[d] = 0;                     // 进位：归零，继续往左
}
```

这样不管是二维还是五维，都不用写五层 `for`。

---

## 4. 计算图：Node 与 Value

现在描述运算之间的关系。下面是一个**残差块（residual block）**，ResNet 的基本零件：输入 `x` 先做卷积，再加上原本的 `x`，最后过 ReLU。

![计算图](images/ch01_graph.svg)

图里只有两种东西：

| | 是什么 | 例子 |
|---|---|---|
| **Value** | 一份数据 | 输入 `%x`、权重 `@w`、中间结果 `%conv` |
| **Node** | 一个运算 | Conv2D、Add、Relu |

规则很简单：**Node 读几个 Value，产生恰好一个新的 Value。**

打印出来时，我们用 `%` 标记运行时才知道的值，用 `@` 标记**常量**（编译时就知道的值，例如权重）。这个区别很重要：编译器可以提前对常量动手脚，对 `%x` 则不行。

### 代码

[`graph.h`](graph.h)：

```cpp
struct Value {
  std::string name;
  DType dtype = DType::F32;
  Shape shape;
  bool is_const = false;
  Tensor data;         // 只有常量才有数据
  float scale = 0.0f;  // 第 05 章量化才会用到
  ...                  // 第 19、20、22 章为了 GPT 再加的字段，现在都是默认值
};

struct Node {
  OpKind op = OpKind::Identity;
  std::string name;
  std::vector<int> inputs;  // Value 的编号
  int output = -1;          // Value 的编号
  Attrs attrs;              // stride、pad 之类的设定
};

struct Graph {
  std::string name;
  std::vector<Value> values;
  std::vector<Node> nodes;   // 永远保持拓扑顺序
  std::vector<int> inputs;
  std::vector<int> outputs;
  ...
};
```

**为什么用整数编号，不用指针？**

- `vector` 变大时会搬家，指向里面元素的指针就全部失效了。编号不会。
- 复制整张图只要 `Graph copy = g;`，编号照样有效。用指针的话，复制出来的图还指着旧图。

**什么是拓扑顺序（topological order）？** 就是「先做完的排前面」：任何 Node 用到的 Value，都必须在它之前就准备好。食谱一定是先切菜再下锅，道理相同。有了这个保证，照着 `nodes` 从头执行到尾就一定正确。

### 用起来像这样

```cpp
Graph g;
int x = g.add_input("x", {1, 8, 16, 16});
int w = g.add_constant("w", make_tensor(DType::F32, {8, 8, 3, 3}));
int b = g.add_constant("b", make_tensor(DType::F32, {8}));
Attrs conv;
conv.pad = 1;
int c = g.add_node(OpKind::Conv2D, "conv", {x, w, b}, conv);
int s = g.add_node(OpKind::Add, "sum", {c, x});
int y = g.add_node(OpKind::Relu, "y", {s});
g.outputs.push_back(y);
```

注意我们**从来没有告诉它输出的形状**。`add_node` 会自己算出来。

---

## 5. 形状推导（shape inference）

`infer_shape` 根据输入形状和设定，算出输出形状。大部分运算很简单，卷积和池化需要一条公式：

```
输出高度 = (输入高度 + 2 × pad − kernel) / stride + 1        （除法无条件舍去）
```

**手算**：输入 28，kernel 3，pad 1，stride 2：

```
(28 + 2×1 − 3) / 2 + 1 = 27 / 2 + 1 = 13 + 1 = 14
```

直觉是：窗口第一次放在最左边（+1 就是这一次），之后还能再滑动几步？

形状推导有两个作用：

1. **后面全靠它**。要规划内存，得先知道每份数据多大。
2. **尽早抓错**。通道数对不上时，在编译期就报错，而不是跑到一半读到垃圾数据。

---

## 6. SSA：每个值只定义一次

![SSA](images/ch01_ssa.svg)

**SSA（Static Single Assignment，静态单赋值）** 只有一条规则：**一个名字只能被赋值一次。**

看起来像是限制，其实是礼物。因为值永远不变，编译器问的问题都变得很好回答：

| 问题 | 我们的函数 |
|---|---|
| 这个值是谁算出来的？ | `producer_of(value)` |
| 谁在用这个值？ | `users_of(value)` |
| 是不是只有一个人用？ | `has_single_use(value)` |
| 把所有用 A 的地方改成用 B | `replace_all_uses(A, B)` |

**这四个函数就是第 04 章图优化的主要工具。** 例如「删掉 Dropout」只要：把用到 Dropout 输出的地方，全改成用它的输入，然后删掉这个 Node。

实现都是最朴素的循环：

```cpp
int Graph::producer_of(int value) const {
  for (size_t i = 0; i < nodes.size(); i++) {
    if (nodes[i].output == value) return static_cast<int>(i);
  }
  return -1;  // 图的输入和常量没有生产者
}
```

工业级编译器会把这些关系存起来，查询更快，但每次修改图都要同步更新，很容易出错。我们的图只有几十个 Node，每次重新扫描就够了。

---

## 7. Verifier：编译器的安全带

编译器最可怕的 bug 不是崩溃，而是**安静地算出错误答案**。所以每次改完图，我们都检查一遍它还合不合法：

```cpp
void verify(const Graph& g) {
  std::vector<bool> defined(g.values.size(), false);
  for (int id : g.inputs) defined[id] = true;
  ...
  for (const Node& n : g.nodes) {
    for (int in : n.inputs) {
      check(defined[in], ... "before it is defined");   // 顺序对吗？
    }
    check(!defined[n.output], ... "breaks SSA");         // 重复定义了吗？
    check(infer_shape(...) == g.values[n.output].shape,  // 形状还对吗？
          ... "stored output shape is stale");
    defined[n.output] = true;
  }
}
```

做法是模拟执行一遍，但不真的计算，只记录「哪些值已经准备好了」。遇到用了还没准备好的值，就是顺序错了。

`check(条件, 信息)` 是我们自己的小函数：条件不成立就抛出异常，并带上说明。

---

## 8. 跑起来

```bash
cmake --build build && ./build/ch01_graph
```

真实输出：

```
== 1. Tensor: shape and strides ==
matrix shape [2, 3]           strides [3, 1]
NCHW   shape [1, 3, 4, 4]     strides [48, 16, 4, 1]
NHWC   shape [1, 4, 4, 3]     strides [48, 12, 3, 1]
m[1][2] lives at 1*3 + 2*1 = 5, value 5

== 2. A residual block as a graph ==
graph residual_block {
  input  %x : f32[1, 8, 16, 16]
  %conv = Conv2D(%x, @w, @b) stride=1 pad=1 NCHW : f32[1, 8, 16, 16]
  %sum = Add(%conv, %x) : f32[1, 8, 16, 16]
  %y = Relu(%sum) : f32[1, 8, 16, 16]
  return %y
}

== 3. Asking the graph questions ==
%sum is produced by: Add
%x is used by: conv sum
%conv has a single use: yes
%x has a single use: no

== 4. The verifier catches mistakes ==
swapped nodes  -> node 'sum' (Add): uses 'conv' before it is defined
wrong shapes   -> Add with input [1, 8, 16, 16]: expects two equal shapes
```

对照检查：

- 第 1 段的 `[48, 16, 4, 1]` 和我们手算的一样。
- 第 3 段中 `%x` 有两个使用者（conv 和 sum），这就是残差连接。第 07 章会看到，它决定了哪些运算**不能**融合。
- 第 4 段故意把两个 Node 对调，verifier 立刻指出是谁、用了什么、为什么错。

---

## 9. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 拿着 `Node& n = g.nodes[i]`，又往 `g.nodes` 里插入 | `vector` 搬家，`n` 变成悬空引用，结果不可预测 | 插入之前先复制需要的东西，或改用编号 |
| `perm` 方向搞反 | 形状碰巧一样时不会报错，但数据全乱 | 记住「新的第 i 维来自旧的第 perm[i] 维」 |
| `has_single_use` 忘了图的输出 | 以为没人用而删掉，结果答案不见了 | 我们的实现第一行就检查 `is_output` |
| `Add(a, a)` 当成一次使用 | 误判为可以融合 | 数「次数」而不是数「有几个 Node」 |

---

## 10. 练习

1. shape = `[2, 5, 4]` 的 stride 是什么？元素 `[1, 3, 2]` 在第几格？
2. `{0, 2, 3, 1}` 把 NCHW 变成 NHWC。要变回去，`perm` 是什么？
3. 动手：在 [`demo.cpp`](demo.cpp) 里，在 `y` 后面再接一个 `MaxPool`（kernel 2，stride 2），打印出来看看形状。
4. 动手：给 `Graph` 加一个函数 `int count_ops(OpKind op) const`，数出图里有几个某种运算。

<details>
<summary>答案</summary>

1. stride 从右往左：1，4，4×5 = 20，所以是 `[20, 4, 1]`。位置 = 1×20 + 3×4 + 2×1 = **34**。
2. `{0, 3, 1, 2}`。验证：新的第 1 维（C）来自 NHWC 的第 3 维，正确。测试里的 `NCHW -> NHWC -> NCHW is the identity` 就是在检查这件事。
3. 在 `g.outputs.push_back(y)` 之前加：

   ```cpp
   Attrs pool;
   pool.kernel = 2;
   pool.stride = 2;
   y = g.add_node(OpKind::MaxPool, "pool", {y}, pool);
   ```

   形状应该变成 `[1, 8, 8, 8]`。
4. 记得在 `graph.h` 里加上声明：

   ```cpp
   int Graph::count_ops(OpKind op) const {
     int count = 0;
     for (const Node& n : nodes) {
       if (n.op == op) count++;
     }
     return count;
   }
   ```

</details>

---

## 本章小结

- **IR** 是编译器内部的程序表示。我们的 IR 就是两个 `vector`：`values` 和 `nodes`。
- **stride** 把多维下标变成内存位置；**layout** 决定谁跟谁相邻，进而影响硬件效率。
- **SSA** 让「谁算的、谁在用」变成简单的查找。
- **形状推导**和 **verifier** 让错误在编译期就被抓到。

> **面试时可以这样说**：「我的 IR 是一个 SSA 形式的计算图，用整数 id 表示 value，节点保持拓扑顺序。每个 pass 之后都会跑 verifier，检查 use-before-def、重复定义和形状一致性。」

上一章：[第 00 章](../ch00_overview/README.md)　｜　下一章：[第 02 章　导入 PyTorch 模型](../ch02_import/README.md)
