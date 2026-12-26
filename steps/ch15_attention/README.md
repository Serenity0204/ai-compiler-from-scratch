# 第 15 章　Attention：GPT 的核心

> **这一章你会得到**：把 GPT 最核心的 attention 编译到我们的芯片上，并亲眼看到每个 token 在看哪里。  
> **对应代码**：[`attention_kernels.cpp`](attention_kernels.cpp)、[`softmax_i8.cpp`](softmax_i8.cpp)、[`lookup.h`](lookup.h)、[`train.py`](train.py)  
> **Demo**：`./build/ch15_attention`（源码 [`demo.cpp`](demo.cpp)）

**进阶篇从这里开始。** 第 00 到 14 章是基础篇，已经是一个完整的编译器。进阶篇要让**同一个**编译器学会编译 GPT。CNN 与 MLP 的结果完全不变：测试会锁住它们的周期数。

---

## 1. 为什么需要 attention？

看这一串 token，然后回答最后一个问题：

```
A3   D7   B?   B1   D?
```

`A3` 的意思是「A 是 3」，`D?` 的意思是「D 是多少？」。答案是 7。

你是怎么做的？你**回头找**，找到写着 D 的那一格，再读出 7。

全连接层做不到这件事，因为它一次只看一个 token。卷积也不行，因为它只看附近的邻居，而答案可能在很远的地方。语言也是一样：「小明把书放在桌上，然后**他**……」，要知道「他」是谁，就要回头找。

**Attention 就是让每个 token 回头找资料的方法。**

---

## 2. Query、Key、Value

每个 token 先把自己变成三个向量：

| 名称 | 意思 | 对 `D7` 来说 | 对 `D?` 来说 |
|---|---|---|---|
| **Query（Q）** | 我想找什么？ | （没有要找的） | 我想找 D |
| **Key（K）** | 我是谁？ | 我是 D | 我是一个问题 |
| **Value（V）** | 找到我的话，给你什么？ | 7 | （没有答案） |

![查字典](images/ch15_lookup.svg)

> **类比**：`std::map` 也是这样。Query 是你要查的键，Key 是表里的键，Value 是对应的值。  
> 差别是：`map` 只能完全相等才算找到，attention 则是算出「有多像」，再按比例混合。

怎么算「有多像」？用**点积**：对应的数字相乘，再全部加起来。两个向量方向越接近，点积越大。

```
Q(D?) = [2, 0]     K(A3) = [0, 1]   点积 = 2×0 + 0×1 = 0
                   K(D7) = [3, 0]   点积 = 2×3 + 0×0 = 6   ← 最像
```

整个 attention 只有一行公式。T 是 token 数量，d 是向量的长度：

```
Attention = softmax( Q · Kᵀ / √d ) · V
```

拆成三步：

1. `Q · Kᵀ / √d`：每个 token 和每个 token 比对，得到 T × T 个分数。
2. `softmax`：把每一行分数变成比例，加起来是 100%。
3. `· V`：照比例，把 Value 混合起来。

Q、K、V 从哪里来？都是全连接层：`Q = x · Wqᵀ`，K 和 V 也一样。W 是训练出来的，没有人告诉模型什么叫「我想找 D」，它自己学会了。

---

## 3. GPT 没有卷积，为什么能用 Conv 指令？

我们的芯片没有「矩阵乘法」指令，只有 `Conv`。但是 **1×1 的卷积，就是矩阵乘法**。

3×3 的卷积会看周围 9 个位置。窗口缩小到 1×1，就不看邻居了，每个位置只做一件事：把自己的所有通道，乘上权重，再加起来。所以只要换个角度看：

| 1×1 卷积 | GPT |
|---|---|
| 图片有 T 个像素 | 句子有 T 个 token |
| 每个像素有 d 个通道 | 每个 token 有 d 个特征 |
| 权重 `[输出通道, 输入通道]` | 矩阵 W |

其实第 09 章的全连接层，早就这样翻译了。Demo 的第 1 段直接在芯片上算一次：

```
MXU conv     in:0x0000 2x1x3 wgt:0x0010 prm:0x0020 -> 0x0040 2x1x2 k1 s1 pt0 pl0
token 0: 4 2
token 1: 10 5
```

`2x1x3` 就是 2 个 token、每个有 3 个特征；`k1` 是 1×1 的窗口。

---

## 4. 一个新运算：MatMul

GPT 到处都是矩阵乘法。我们只加**一个**运算，就全部够用：

```
MatMul(a, b) = alpha · a · bᵀ  (+ bias)
```

为什么定义成 `a · bᵀ`，而不是 `a · b`？因为这样「a 的一行」乘「b 的一行」，两边在内存里都是连续的。更好的是，三个地方刚好都长这样：

![同一条指令，三种用法](images/ch15_matmul.svg)

第二、三种用法的 b 不是常量，而是刚刚才算出来的。**这对硬件没有差别**，它只是从片上内存的某个地址读「权重」。所以硬件不用改，要改的是编译器，因为它以前假设权重一定是常量。

序列的形状是 `[1, token, 特征]`。在切块时，把它当成一张高度是 T、宽度是 1 的图片，第 09、10 章的代码就能直接用：

```cpp
if (s.size() == 3) return {s[1], 1, s[2]};  // a sequence: one row per token
```

### 除以 √d 是免费的

d 越大，点积的数字也越大，softmax 会变得很极端，所以要除以 √d。这要多一条指令吗？不用。第 05 章说过，int8 的结果本来就要乘一个倍率，把两个数先乘好就行：

```
倍率 = alpha × scale_a × scale_b / scale_out        其中 alpha = 1/√32 = 0.177
```

```cpp
// Multiplying by alpha costs nothing: it disappears into the requantization multiplier.
double s_scaled = static_cast<double>(s_in) * n.attrs.alpha;
```

---

## 5. 不搬数据的转置

第三步要算「比例 · V」。但我们的 MatMul 算的是 `a · bᵀ`，所以 b 必须是 **Vᵀ**，也就是转置过的 V。

转置在硬件上非常慢。DMA 一次可以搬 8 个字节，但转置时下一个字节在别的地方，只能一个一个搬。

幸好有一条数学规则：

```
(a · bᵀ)ᵀ = b · aᵀ
```

V 本身就是一个乘法的结果：`V = MatMul(x, W)`。所以 `Vᵀ = MatMul(W, x)`，**把两个输入对调**，算出来直接就是转置过的：

![不搬数据的转置](images/ch15_transpose.svg)

这是图优化的工作，加在第 04 章的 `simplify_transposes` 里，成为第 4 条规则：

```cpp
if (swappable) {
  n.op = OpKind::MatMul;
  n.inputs = {g.nodes[m].inputs[1], g.nodes[m].inputs[0]};  // swapped
  n.attrs = g.nodes[m].attrs;
  erase_node(g, m);
  return true;
}
```

有趣的是，现在 W 站在「输入」的位置，x 反而站在「权重」的位置。硬件一样不在乎。

> **限制**：V 的全连接层不能有 bias，因为对调之后，bias 就加到错的方向了。很多新的模型（例如 LLaMA）本来就没有 bias。练习 2 会告诉你，有 bias 时怎么办。

---

## 6. 新指令：整数 softmax

Softmax 不是「相乘再相加」，所以 Conv 做不了。基础篇的 softmax 在模型的最后，交给 CPU 就好。但 attention 的 softmax 在**中间**：如果每次都把数据送回 CPU 再送回来，会非常慢。

所以我们给芯片加上**第八条指令**：`softmax`，由向量单元（VPU）执行。

### 怎么用整数算 exp？

Softmax 的公式是 `exp(x) ÷ 所有 exp 的总和`。exp 很难用硬件算，但有两个观察：

1. 每个数都减掉最大值，答案不变（第 03 章用过）。
2. 两个 int8 相减，差只有 0 到 255，**总共 256 种**。

所以编译时把 256 个答案全部算好，存成一张表，执行时查表就行：

![整数 softmax](images/ch15_softmax.svg)

```cpp
int64_t sum = 0;
for (int i = 0; i < valid; i++) sum += exp_table[biggest - x[i]];

int32_t mult = static_cast<int32_t>((int64_t{127} << 40) / sum);  // one division per row
```

表里的 1.0 存成 2²⁰，这叫**定点数**。除法很慢，所以每一行只除一次，之后都是乘法，用的就是第 05 章的 `requantize`。

输出的 scale 固定是 1/127，因为比例一定在 0 到 1 之间。测试用 500 组随机数字确认：和真正的 softmax 相比，误差不超过四舍五入。

### 因果遮罩：不能偷看未来

GPT 一次生成一个字。读到第 3 个字时，第 4 个字还不存在，所以**第 t 个 token 只能看第 0 到第 t 个**。这叫**因果遮罩（causal mask）**。

指令里多了一个字段 `valid`，表示第一行可以看几个，之后每行多一个。被遮住的，比例直接是 0：

```cpp
if (n.op == OpKind::CausalSoftmax) i.valid = t.out.h0 + 1;  // row t sees the columns 0..t
```

为什么是 `h0 + 1`，而不是从 1 开始？因为切块之后，这一块可能是从第 8 行开始的。忘了这件事，切块以后答案就会错。

---

## 7. 编译器改了哪些地方？

| 文件 | 改动 |
|---|---|
| [`graph.h`](../ch01_graph/graph.h) | 两个新运算 `MatMul`、`CausalSoftmax`，以及形状推导 |
| [`export.py`](../ch02_import/export.py) | 把 PyTorch 的 `scaled_dot_product_attention` 拆成四个简单的运算 |
| [`passes.cpp`](../ch04_passes/passes.cpp) | 第 4 条转置规则 |
| [`quantize.cpp`](../ch05_quantize/quantize.cpp) | 两个输入都不是常量时的倍率；softmax 的表 |
| [`isa.h`](../ch06_simulator/isa.h) | 第八条指令，以及字段 `valid` |
| [`fusion.cpp`](../ch07_fusion/fusion.cpp) | softmax 可以接在 MatMul 后面，分数不用离开芯片 |
| [`tiling.cpp`](../ch09_tiling/tiling.cpp) | 三维的形状；softmax 需要完整的一行，所以不能切通道 |
| [`codegen.cpp`](../ch10_codegen/codegen.cpp) | 没有 bias 的参数表；softmax 的表也放进常量区 |
| [`program.cpp`](../ch12_runtime/program.cpp) | 文件格式升到第 2 版 |

**没有改的**：内存规划、调度、依赖分析、竞态检查、runtime。它们只看「哪条指令碰了哪些地址」，根本不需要知道什么是 attention。这就是把编译器分层的好处。

---

## 8. 跑起来

示范模型只有一层 attention，约 5,000 个参数，用 PyTorch 训练不到一分钟。训练数据是随机产生的「查字典」题目。

```bash
./build/ch15_attention
```

第 4 段是编译后的程序，每一行是一组：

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

**整个 attention，都是由 Conv 组成的，再加上 softmax。** 比对分数和 softmax 融合在一起，编译器还自动把它们切成了 5 块。

第 5 段最有趣，我们可以看到每个问题在看哪里：

![注意力](images/ch15_mask.svg)

```
             A3   D7   B?   B1   D?   A?   B?   answer
  B?         0%   0% 100%    -    -    -    -   not known yet
  D?         0%  99%   0%   0%   1%    -    -   7
  A?        98%   0%   0%   0%   0%   2%    -   3
  B?         0%   0%   4%  92%   0%   0%   4%   1

  200 new sequences: 4935 of 4935 questions right, 200 of 200 bit-exact
```

最后一行很重要：200 组全新的题目，共 4,935 个问题，**int8 的编译结果全部答对**，而且和解释器逐位一致。标准答案是用 `std::map` 算的。

---

## 9. 快不快？

| 逐一打开优化 | 周期 | 加速 | DRAM 流量 | 中间结果占用 |
|---|---:|---:|---:|---:|
| 什么都不做 | 7,153 | 1.00× | 31,492 B | 10,240 B |
| + 融合 | 6,513 | 1.10× | 27,396 B | 8,192 B |
| + 内存规划 | 6,513 | 1.10× | 27,396 B | 4,096 B |
| + 引擎并行 | 6,193 | 1.16× | 27,396 B | 4,096 B |
| + 双缓冲与列表调度 | 4,865 | 1.47× | 27,396 B | 4,096 B |

基础篇写的优化，一行都没改，就全部对 attention 有效。

但是看一下 profile：

```
total 4865 cycles
  DMA busy    4769 cycles ( 98.0%)
  MXU busy    1344 cycles ( 27.6%)
  VPU busy     816 cycles ( 16.8%)
```

DMA 几乎一刻都没停，矩阵单元却有七成的时间在等。又是第 00 章那句话：**真正慢的是搬数据**。例如 `embed` 的结果，被 query、key、value 和残差连接用了四次，每次都要从 DRAM 再搬一遍。这也是真正的 LLM 芯片，最在意内存带宽的原因。

---

## 10. 多头 attention 呢？

GPT 会同时做好几组 attention，叫做**多头（multi-head）**。每个头找不同的东西，例如一个找主语，一个找动词。最后把结果并排接起来，再乘一个矩阵 W。

「接起来」需要新的运算吗？不用。把 W 也照着头切开：

```
[h1, h2] · Wᵀ  =  h1 · W1ᵀ  +  h2 · W2ᵀ
```

用小数字验证：`h1 = 2`、`h2 = 3`、`W = [4, 5]`。接起来再乘是 `2×4 + 3×5 = 23`；分开乘再相加，是 `8 + 15 = 23`。

所以多头就是多做几次 attention，再用我们早就有的 `Add` 加起来。测试里的随机模型有 1 到 3 个头，100 个模型、400 种编译设定，全部逐位一致。下一章的 GPT 会用到它。

---

## 11. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 切块后，每块的遮罩都从第 0 行开始 | 只有第一块是对的 | `valid` 要加上这一块的起点 |
| Softmax 切了通道 | 每一块各自加起来是 100% | 需要整行的运算，不能切通道 |
| 忘了遮罩 | 训练很顺利，生成文字时却乱说话 | 用「答案在后面」的题目来测试 |
| 有 bias 也对调输入 | 答案悄悄地错 | 规则只在没有 bias 时成立 |
| 改了指令格式，没有升版本 | 旧的 `.tnpu` 会读出垃圾 | 版本号加一 |

---

## 12. 练习

1. 序列长度是 4。4 × 4 的比例表里，有几格被遮住？
2. 如果 V 的全连接层有 bias，可以把它移到 attention **之后**再加。为什么？（提示：每一行的比例，加起来是多少？）
3. 如果 token 有 1,024 个，而且每个都一样重要，int8 的 softmax 会输出什么？
4. 动手：在 `demo.cpp` 里找到 `ask(...)`，换成你自己的序列，例如 `{"C5", "C?", "E?", "E9", "E?"}`。先猜答案，再执行。

<details>
<summary>答案</summary>

1. **6 格**。第 0 行遮 3 格，第 1 行 2 格，第 2 行 1 格，第 3 行 0 格。
2. 因为每一行的比例加起来是 1。每个 token 的 V 都加上同一个 b，混合之后就是多出 `100% × b`，也就是刚好一个 b：`A · (V + b) = A · V + b`。所以可以先算没有 bias 的 V，最后再加回来。（在 int8 里会有很小的舍入误差。）
3. **全部是 0！** 每个应该是 1/1024，换成 int8 是 127 ÷ 1024 ≈ 0.12，四舍五入变成 0，所有信息都不见了。所以长序列需要更精细的输出，例如 16 位。这是第 18 章要处理的问题之一。
4. 答案是 5、还不知道、9。同一个 `E?`，问的时间不同，答案也不同。

</details>

---

## 本章小结

- Attention 就是查字典：Query 比对 Key，按比例取出 Value。
- 1×1 卷积就是矩阵乘法，所以不用改 Conv 指令，只要让「权重」可以是刚算出来的数据。
- 编译器能省掉很多事：`÷√d` 藏进倍率里，转置用对调输入来消除。
- Softmax 用查表与一次除法，就能只用整数算完。

> **面试时可以这样说**：「我让自己的编译器支持 attention。把 PyTorch 的 `scaled_dot_product_attention` 拆解成 MatMul 与因果 softmax，MatMul 对应到 1×1 卷积指令，并用 `(a·bᵀ)ᵀ = b·aᵀ` 在图优化阶段消掉 V 的转置。Softmax 是纯整数的查表实现，与分数计算融合，支持切块后的因果遮罩。随机产生 100 个多头模型、400 种设定，全部与解释器逐位一致。」

上一章：[第 14 章](../ch14_compiler/README.md)　｜　回到：[第 00 章](../ch00_overview/README.md)
