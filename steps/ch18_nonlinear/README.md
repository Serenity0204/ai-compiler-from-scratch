# 第 18 章　整数的非线性运算：softmax、GELU、LayerNorm

> **这一章你会得到**：三条新指令，只用整数就能算 softmax、GELU、LayerNorm；然后第一次把有 attention 的模型完整编译到芯片上。  
> **对应代码**：[`softmax_i8.cpp`](softmax_i8.cpp)、[`layer_norm_i8.cpp`](layer_norm_i8.cpp)、[`nonlinear_kernels.cpp`](nonlinear_kernels.cpp)  
> **Demo**：`./build/ch18_nonlinear`（源码 [`demo.cpp`](demo.cpp)）

上一章让芯片学会了 Transformer 里所有的矩阵乘法。还剩下三个运算：**softmax、GELU、LayerNorm**。它们里面有 exp、开根号、除法，没办法用「相乘再相加」算出来。这种运算叫**非线性运算（nonlinear）**。

---

## 1. 为什么不交给 CPU 算？

基础篇的模型也有 softmax，我们把它交给 CPU。那时候没有问题，因为它在模型的**最后**，只交接一次。

GPT 不一样，这三个运算出现在**每一层的中间**：

![来回](images/ch18_trip.svg)

每次交接，芯片要把数据写回内存、通知 CPU、等 CPU 算完、再把数据读回来。真实的系统里，光是通知对方就要几微秒，相当于芯片的几千个周期。GPT-2 有 12 层，每层 4 次，生成一个字就要交接将近 50 次。

> **类比**：做菜时，盐放在隔壁大楼。加一次盐没关系，但每炒一下就跑一趟，菜永远做不完。

所以我们给芯片加上三条新指令，由向量单元（VPU）执行：

| 指令 | 用来算 | 作法 |
|---|---|---|
| `softmax` | 注意力的比例 | 查表 + 每行一次除法 |
| `lookup` | GELU | 查表 |
| `norm` | LayerNorm | 每行一次开根号、一次除法 |

三条都**只用整数**。芯片里没有任何浮点电路。

---

## 2. Softmax：查表加一次除法

Softmax 的公式是 `exp(x) ÷ 所有 exp 的总和`。exp 用硬件算很贵，但有两个观察可以帮忙。

**观察一：每个数都减掉最大值，答案不变。** 第 03 章用过，因为上下会约掉。减完之后，最大的变成 0，其他都是负的，所以 exp 的结果都在 0 到 1 之间。

**观察二：两个 int8 相减，差只有 0 到 255，总共 256 种。** 那就在编译时，把 256 个 exp 全部算好，存成一张表。执行时查表就行。

### 表里存什么？

`exp(-0.5) = 0.6065` 不是整数。我们把它乘上 2²⁰ = 1,048,576，再四舍五入，存成 635,993。这种「约定好乘了多少」的整数，叫**定点数（fixed point）**。

```cpp
for (int d = 0; d < kExpTableSize; d++) {
  table[d] = static_cast<int32_t>(std::lround(std::exp(-double{scale} * d) * (1 << kExpBits)));
}
```

### 手算一次

四个分数是 `[40, 60, 20, 90]`，scale 是 0.05。第四个 token 是未来，要遮住，所以只看前三个：

![整数 softmax](images/ch18_softmax.svg)

验算第一个：和最大值差 60 − 40 = 20，真实的差是 20 × 0.05 = 1，`exp(-1) = 0.3679`，乘上 1,048,576 等于 385,750。✓

代码刚好是图里的三趟：

```cpp
// Pass 1: the largest input. Only the first `valid` entries take part, the rest are masked.
int biggest = -128;
for (int i = 0; i < valid; i++) biggest = std::max<int>(biggest, x[i]);

// Pass 2: the sum of exp(x - biggest). The biggest entry contributes exactly 1.0.
int64_t sum = 0;
for (int i = 0; i < valid; i++) sum += exp_table[biggest - x[i]];

// Pass 3: divide by the sum. Dividing is slow in hardware, so it is done once per row:
// mult / 2^40 = 127 / sum. The rest is the requantization we already know.
int32_t mult = static_cast<int32_t>((int64_t{127} << 40) / sum);
```

**除法很慢，所以每一行只除一次**，先算出「127 ÷ 总和」，后面全部变成乘法。

输出的 scale 固定是 1/127，因为比例一定在 0 到 1 之间，不用校准。Demo 的第 1 段：

```bash
./build/ch18_nonlinear
```

```
score   difference   table entry   int8 result   = real   exact softmax
   40           20        385750            31    0.244           0.245
   60            0       1048576            84    0.661           0.665
   20           40        141909            11    0.087           0.090
   90       (masked)                           0    0.000           0.000
```

---

## 3. 因果遮罩，与切块的陷阱

第 16 章说过，第 t 个 token 只能看第 0 到第 t 个。`softmax` 指令用一个字段 `valid` 表示：**第一行可以看几个**，之后每行多一个。

听起来很简单，但是编译器会把矩阵切块。第二块不是从第 0 行开始的：

![切块与遮罩](images/ch18_mask.svg)

所以 `valid` 要加上这一块的起点：

```cpp
if (n.op == OpKind::CausalSoftmax) i.valid = t.out.h0 + 1;  // row t sees the columns 0..t
```

还有一个限制：**softmax 需要完整的一行**。如果把一行切成左右两半，每一半各自加起来是 100%，就错了。所以只能切高度，不能切宽度：

```cpp
// Ops that mix all numbers of a row, so that the row must not be cut.
static bool needs_whole_rows(OpKind op) { return op == OpKind::CausalSoftmax || op == OpKind::LayerNorm; }
```

---

## 4. GELU：查表，而且不只是 GELU

第 15 章说过，GELU 是比较平滑的 ReLU，公式里有 `erf`。芯片完全不会算。

但是输入是一个 int8，**只有 256 种可能**。那就跟 exp 一样，编译时把 256 个答案全部算好：

![GELU 查表](images/ch18_gelu.svg)

比 softmax 还简单，因为每个数字各查各的，不用看邻居。整条指令只有一行：

```cpp
for (int64_t i = 0; i < n; i++) out[i] = table[int{a[i]} + 128];
```

`+ 128` 是因为 int8 从 −128 开始，而数组的下标从 0 开始。

表由编译器在量化时产生。它不自己写公式，而是**直接叫第 03 章的解释器，算出 256 个浮点答案**：

```cpp
Tensor all = make_tensor(DType::F32, {256}), table;
for (int i = 0; i < 256; i++) all.f32[i] = s_in * static_cast<float>(i - 128);
table = quantize_tensor(eval_node(g, n, {&all}), s_out);
```

这样有两个好处：公式只写在一个地方，不会两边不一致；而且这条指令叫 `lookup`，不叫 `gelu`，因为换一张表，就能算 sigmoid、tanh、SiLU。**硬件只做一次，函数随便换。**

Demo 的第 2 段：

```
input   = real   table entry   = real   exact Gelu
 -128    -6.40             0     0.00       -0.000
  -40    -2.00            -1    -0.05       -0.046
  -10    -0.50            -3    -0.15       -0.154
    0     0.00             0     0.00        0.000
   10     0.50             7     0.35        0.346
   40     2.00            39     1.95        1.954
  127     6.35           127     6.35        6.350
```

---

## 5. LayerNorm：最麻烦的一个

第 15 章手算过 LayerNorm。把一个 token 的所有特征，减掉平均、除以标准差，再乘 gain、加 shift：

```
y = (x − 平均) ÷ 标准差 × gain + shift
```

用整数算，马上遇到问题。例如 `[1, 3, 5, 8]` 的平均是 4.25，不是整数。四舍五入成 4，误差就会传给后面每一步。

### 不要先算平均

技巧是：**上下都乘 N，让除法消失。** 设 S1 是总和，S2 是平方的总和：

```
N × (x − 平均)  = N × x − S1               （因为 N × 平均 = S1）
N × 标准差      = √( N × S2 − S1 × S1 )
```

第二行是怎么来的？方差有一个常见的公式：「平方的平均 − 平均的平方」，也就是 `S2/N − (S1/N)²`。乘上 N² 就是 `N × S2 − S1 × S1`，再开根号。

两个相除，N 约掉了：

```
(x − 平均) ÷ 标准差 = ( N × x − S1 ) ÷ √( N × S2 − S1 × S1 )
```

根号里面**全部是整数，一点误差都没有**。

![整数 LayerNorm](images/ch18_norm.svg)

Demo 的第 3 段印出同样的数字：

```
x = [1 3 5 7]   N = 4   S1 = 16   S2 = 84
N x S2 - S1 x S1 = 80   root = 8.944
x   N x x - S1   / root   int8 result   = real   exact
1          -12   -1.342           -67    -1.34   -1.342
3           -4   -0.447           -22    -0.44   -0.447
5            4    0.447            22     0.44   0.447
7           12    1.342            67     1.34   1.342
```

### 整数怎么开根号？

一次猜一个 bit，从最大的开始。如果加上这个 bit，平方还没有超过，就留着：

```cpp
static int64_t integer_sqrt(int64_t v) {
  int64_t r = 0;
  for (int bit = 30; bit >= 0; bit--) {
    int64_t larger = r | (int64_t{1} << bit);
    if (larger * larger <= v) r = larger;
  }
  return r;
}
```

例如 √80，从 8 开始试：

```
试 8：8×8 = 64 ≤ 80   留下，r = 8
试 4：12×12 = 144 > 80  不要
试 2：10×10 = 100 > 80  不要
试 1：9×9 = 81 > 80     不要          答案 8
```

这只需要乘法和比较，硬件很容易做。

### 8 不够准，怎么办？

真正的答案是 8.944，只得到 8，差了 10%。所以开根号之前，先一直乘 4，乘到很大为止：

```cpp
int k = 0;
while (variance < (int64_t{1} << 60)) {
  variance *= 4;
  k++;
}
int64_t inverse = (int64_t{1} << 61) / integer_sqrt(variance);
```

里面乘 4，根号就乘 2。例如 √(80 × 4 × 4 × 4) = √5120 = 71，除以 2³ = 8.875，已经近很多了。真的程序会一直乘到根号有 31 个 bit，误差就小到看不见。最后除法也只做一次，算出**倒数**，后面全部用乘的。

### gain、shift 和 scale

它们全部是编译时就知道的常量，所以合并成一个倍率和一个加数，存在表里。每个特征有四个 int32：

```
{ weight, mult, shift, bias }
```

`weight` 让每个特征可以有不同的 scale，先乘上它再开始算。这一章每个特征都一样，到第 22 章的 GPT-2 才会真的需要它。

准不准？Demo 用 1,000 行随机数字测试：

```
1000 random rows of 64 numbers: at most 0.502 steps away from the exact result
```

四舍五入到最近的整数，本来就可能差 0.5 格。所以 0.502 的意思是：**除了最后一次四舍五入，几乎没有任何误差。**

> **全部一样的一行怎么办？** 例如 `[5, 5, 5, 5]`，标准差是 0，会除以 0。论文的公式里有一个很小的数 eps，加在根号里面，就是为了这件事。我们也把它换算成整数，加进去。

---

## 6. 新指令要多少时间？

三条指令都由 16 个 lane 的向量单元执行，每个周期处理 16 个数字：

```
lookup ：每个数字查一次                     = 个数 ÷ 16
softmax：每行 3 趟 + 一次除法（16 个周期）
norm   ：每行 3 趟 + 一次开根号 + 一次除法（各 16 个周期）
```

Demo 的第 4 段，32 个 token、128 个特征：

```
add        264 cycles
lookup     264 cycles
softmax   1288 cycles
norm      1800 cycles
conv      2080 cycles
```

验算 norm：每行 3 × (128 ÷ 16) + 16 + 16 = 56 个周期，32 行是 1,792，加上启动 8，就是 1,800。✓

> 这些是**公式**，不是量出来的。第 31 章做成电路以后，softmax 大约要 4 倍的时间，因为只有 4 条 lane，还要先载入表。

LayerNorm 只处理 4,096 个数字，花的时间却快要追上一次矩阵乘法（52 万次乘法）。原因是开根号和除法没办法平均分给 16 个 lane。真正的 LLM 芯片也要为这些「小运算」特别设计硬件，不然它们会变成瓶颈。

---

## 7. 编译器改了哪些地方？

| 文件 | 改动 |
|---|---|
| [`graph.h`](../ch01_graph/graph.h) | 新运算 `Gelu`、`LayerNorm`，以及形状推导 |
| [`quantize.cpp`](../ch05_quantize/quantize.cpp) | 产生三种表，当作第二个输入 |
| [`isa.h`](../ch06_simulator/isa.h)、[`simulator.cpp`](../ch06_simulator/simulator.cpp) | 三条新指令 |
| [`fusion.cpp`](../ch07_fusion/fusion.cpp) | softmax 和 GELU 可以接在 MatMul 后面 |
| [`tiling.cpp`](../ch09_tiling/tiling.cpp) | softmax 和 LayerNorm 需要完整的一行 |
| [`codegen.cpp`](../ch10_codegen/codegen.cpp) | 表放进常量区 |
| [`program.cpp`](../ch12_runtime/program.cpp) | 文件格式升到第 2 版 |

为什么 LayerNorm 不能融合到 MatMul 后面？技术上可以，但它需要完整的一行，所以前面的 MatMul 就不能切特征了。大的矩阵放不进片上内存时，这样反而更慢。**融合不是越多越好。**

内存规划、调度、依赖分析、竞态检查，还是一行都没改。

---

## 8. 第一次完整编译有 attention 的模型

现在，第 16 章的「查字典」模型里，每个运算芯片都会了。整个模型一次编译完成，不用 CPU 帮忙。Demo 的第 5 段印出每一组用了哪些指令：

```
embed                                conv
query                                conv
key                                  conv
attention_scores+attention_weights   conv softmax conv softmax conv softmax conv softmax conv softmax
attention_vt                         conv
attention                            conv
proj+add                             conv add
head                                 conv
```

比对分数和 softmax 融合成一组，还被切成 5 块。分数算出来马上就变成比例，从来没有离开过芯片。

第 6 段看每个问题在看哪里，现在是 **int8 的结果**：

```
             A3   D7   B?   B1   D?   A?   B?   answer
  B?         0%   0% 100%    -    -    -    -   not known yet
  D?         0%  99%   0%   0%   1%    -    -   7
  A?        98%   0%   0%   0%   0%   2%    -   3
  B?         0%   0%   4%  92%   0%   0%   4%   1

  200 new sequences: 4935 of 4935 questions right, 200 of 200 bit-exact
```

和第 16 章的浮点版本几乎一样。最后一行最重要：200 组全新的题目，4,935 个问题**全部答对**，而且和解释器逐位一致。

---

## 9. 快不快？

| 逐一打开优化 | 周期 | 加速 | DRAM 流量 | 中间结果占用 |
|---|---:|---:|---:|---:|
| 什么都不做 | 7,153 | 1.00× | 31,492 B | 10,240 B |
| + 融合 | 6,513 | 1.10× | 27,396 B | 8,192 B |
| + 内存规划 | 6,513 | 1.10× | 27,396 B | 4,096 B |
| + 引擎并行 | 6,193 | 1.16× | 27,396 B | 4,096 B |
| + 双缓冲与列表调度 | 4,865 | 1.47× | 27,396 B | 4,096 B |

基础篇写的优化，一行都没改，就全部对 attention 有效。再看一下 profile：

```
total 4865 cycles, 229376 MACs, DRAM read 19876 B, written 7520 B
  DMA busy    4769 cycles ( 98.0%)
  MXU busy    1344 cycles ( 27.6%)
  VPU busy     816 cycles ( 16.8%)
```

DMA 几乎一刻都没停，矩阵单元却有七成的时间在等。又是第 00 章那句话：**真正慢的是搬数据**。例如 `embed` 的结果，被 query、key、value 和残差用了四次，每次都要从 DRAM 再搬一遍。记住这个现象，第 23 章分析真正的 GPT-2 时，它会变成主角。

---

## 10. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 切块后，每块的遮罩都从第 0 行开始 | 只有第一块是对的 | `valid` 要加上这一块的起点 |
| Softmax 切了宽度 | 每一块各自加起来是 100% | 需要整行的运算，不能切通道 |
| 先把平均值四舍五入 | LayerNorm 误差很大 | 上下乘 N，用整数的总和来算 |
| 忘了 eps | 一整行都一样时，除以 0 | 根号里面加上 eps |
| 中间结果超过 64 bit | 数字突然变成负的 | 先算出最大可能值，再决定位数 |
| 查表时忘了 `+ 128` | 负数读到数组外面 | 用 int8 的全部 256 个值测试 |
| 改了指令格式，没有升版本 | 旧的 `.tnpu` 会读出垃圾 | 版本号加一 |

---

## 11. 练习

1. 手算：LayerNorm 处理 `[2, 2, 6, 6]`。S1、S2、根号、结果各是多少？
2. 想支持 `sigmoid(x) = 1 ÷ (1 + exp(-x))`，硬件要改什么？编译器呢？
3. 用 `integer_sqrt` 的方法，手算 √50。
4. 如果 token 有 1,024 个，而且每个都一样重要，int8 的 softmax 会输出什么？
5. Softmax 能不能也做成「一张 256 格的表」，像 GELU 一样？

<details>
<summary>答案</summary>

1. S1 = 16，S2 = 4 + 4 + 36 + 36 = 80。4 × 80 − 16 × 16 = 64，根号是 8。4 × 2 − 16 = −8，4 × 6 − 16 = 8，所以结果是 **[−1, −1, 1, 1]**。和第 15 章的练习答案一样。
2. **硬件完全不用改**，`lookup` 指令换一张表就好。编译器要加一个新的图运算，和它的浮点版本；表会自动产生。
3. 试 4：16 ≤ 50，留下。试 4+2 = 6：36 ≤ 50，留下。试 6+1 = 7：49 ≤ 50，留下。答案 **7**（真正的是 7.07）。
4. **全部是 0！** 每个应该是 1/1024，换成 int8 是 127 ÷ 1024 ≈ 0.12，四舍五入变成 0，所有信息都不见了。幸好真正的模型很少这么平均，第 22 章会实际测量它的影响。
5. 不行。GELU 的答案只看自己，softmax 的答案还要看**整行的总和**。总和有无限多种可能，没办法事先算好。所以查表只能算 exp，除法还是要在执行时做。

</details>

---

## 本章小结

- 每层都要用的运算，不能交给 CPU，来回太贵。
- 输入是 int8，就只有 256 种可能，任何一元函数都是一张表。
- Softmax = 查表 + 每行一次除法。LayerNorm = 两个总和 + 每行一次开根号和一次除法。
- 把式子上下乘 N，就能避开平均值的误差。
- 需要整行的运算，会限制切块的方向。

> **面试时可以这样说**：「我为 Transformer 的非线性运算设计了三条纯整数指令。GELU 是 256 字节的查找表；softmax 用 exp 查表，每行只做一次除法，并支持切块后的因果遮罩；LayerNorm 用 N·Σx² − (Σx)² 避开均值的舍入误差，再用逐位法求整数平方根，和浮点结果相比，误差只有最后一次舍入。这样整个 attention 模型都留在芯片上，不用每一层都和 CPU 来回。」

上一章：[第 17 章　矩阵乘法上芯片](../ch17_matmul/README.md)　｜　下一章：[第 19 章　完整的 mini GPT](../ch19_mini_gpt/README.md)
