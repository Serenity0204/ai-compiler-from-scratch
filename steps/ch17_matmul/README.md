# 第 17 章　矩阵乘法上芯片

> **这一章你会得到**：不改硬件，就让芯片会算 Transformer 里所有的矩阵乘法，连「两边都是刚算出来的」也可以。  
> **对应代码**：没有新文件。`MatMul` 的改动分散在编译器的每一站，第 7 节有完整的表  
> **Demo**：`./build/ch17_matmul`（源码 [`demo.cpp`](demo.cpp)）

第 15、16 章我们用 CPU 和浮点数，把 GPT 看懂了。从这一章开始，回到编译器：**让芯片来算**。

Attention 的公式是：

```
Attention(Q, K, V) = softmax( Q · Kᵀ / √d ) · V
```

这一章处理里面所有的乘法、除法和转置。softmax 留给下一章。

---

## 1. 我们的芯片没有「矩阵乘法」指令

回想第 06 章，芯片的矩阵单元（MXU）只会一条指令：`conv`，卷积。但是 GPT 没有卷积，全部都是矩阵乘法。要加新指令吗？

不用。**1×1 的卷积，就是矩阵乘法。**

![1×1 卷积](images/ch17_conv.svg)

3×3 的卷积，会看自己和周围 8 个邻居。把窗口缩小到 1×1，邻居就不见了，每个像素只剩一件事：**把自己的所有通道，各自乘上权重，再加起来**。这就是第 16 章的点积。

用小数字算一次。两个 token，每个有 3 个特征；`W` 有两行，代表要算出 2 个新的特征：

```
x = [ 1 2 3 ]      W = [ 1 0 1 ]
    [ 4 5 6 ]          [ 0 1 0 ]

第 0 个 token：1×1 + 2×0 + 3×1 = 4      1×0 + 2×1 + 3×0 = 2
第 1 个 token：4×1 + 5×0 + 6×1 = 10     4×0 + 5×1 + 6×0 = 5
```

Demo 的第 1 段，直接写一条 `conv` 指令给芯片：

```bash
./build/ch17_matmul
```

```
MXU conv     in:0x0000 2x1x3 wgt:0x0100 prm:0x0200 -> 0x0300 2x1x2 k1 s1 pt0 pl0
  [    4    2 ]
  [   10    5 ]
```

`2x1x3` 是「高 2、宽 1、3 个通道」，意思是 2 个 token、每个 3 个特征。`k1` 就是 1×1 的窗口。芯片以为自己在处理一张很瘦的图片，但答案完全正确。

> 其实第 09 章的全连接层，早就这样翻译了。只是那时候只有一个 token。

### 要花多少时间？

MXU 每个周期处理 16 个输入通道 × 16 个输出通道（第 06 章）。所以 32 个 token，从 32 个特征变成 32 个特征，需要：

```
32 个 token × (32÷16) 批输入 × (32÷16) 批输出 = 128 个周期，加上启动 32 = 160 个周期
```

如果特征不是 16 的倍数，多出来的也要算一整批。33 个特征要 3 批，跟 48 个一样贵。所以真正的模型，宽度几乎都是 16、32、64 的倍数，例如 GPT-2 的 768 = 48 × 16。

---

## 2. 一个新的图运算：MatMul

第 15 章数过，GPT 里到处都是矩阵乘法。我们只在 IR 里加**一个**运算，就全部够用：

```
MatMul(a, b) = alpha · a · bᵀ  (+ bias)
```

`alpha` 是一个乘在前面的数字，等一下会用到。

### 为什么是 a · bᵀ，而不是 a · b？

因为内存。第 16 章说过，`Q · Kᵀ` 的第 t 行、第 s 列，是「Q 的第 t 行」和「K 的第 s 行」的点积。**两边都是一整行**，在内存里是连续的，读起来最快。

如果定义成 `a · b`，b 就要读「一整列」，每个数字都隔很远。所以 `a · bᵀ` 对硬件比较友善，定义运算时就应该迁就它。

更好的是，attention 里的三种乘法，刚好都长这样：

![同一条指令，三种用法](images/ch17_matmul.svg)

第一种，b 是训练好的权重，跟以前一样。第二、三种就不同了：**b 不是常量，而是刚刚才算出来的。**

---

## 3. 权重可以是「刚算出来的」吗？

对硬件来说，完全没有差别。看 `conv` 指令的字段：

```cpp
conv.src = 0;       // a: "the picture"
conv.src2 = 256;    // b: "the weights"
```

`src2` 只是一个**地址**。芯片从这个地址开始读，它不知道那里放的是训练好的权重，还是一毫秒前才算出来的 K。

所以硬件不用改。要改的是**编译器**，因为它以前到处假设「权重一定是常量」：

| 以前的假设 | 现在 |
|---|---|
| 权重放在常量区，编译时就写好 | b 可能住在中间结果的内存里，每次执行都不同 |
| 每个输出通道有自己的 scale | b 只有一把尺，整个张量共用 |
| 一组的输入只有「图片」 | b 也是输入，所以算它的那一组必须先执行 |

第三点很重要。如果编译器忘了 b 也是输入，就可能把 K 的计算排到后面，或者太早把 K 的内存让给别人。我们把「哪些输入不是常量」写成一个函数，融合、排序、内存规划全部用它：

```cpp
std::vector<int> activation_inputs(const Graph& g, const Node& n) {
  std::vector<int> result;
  for (int in : n.inputs) {
    if (!g.values[in].is_const) result.push_back(in);
  }
  return result;
}
```

---

## 4. 除以 √d 是免费的

分数要除以 √d。芯片没有除法指令，难道要多加一条？

想一下第 05 章的 int8 计算。每个 int8 数字都有一把尺（scale），真实的值 = int8 × scale。两个数相乘再加起来之后，结果是一个很大的 int32，要乘上一个**倍率**才能变回 int8：

```
倍率 = scale_a × scale_b ÷ scale_out
```

反正都要乘一个常量，**把 1/√d 先乘进去就好**：

```
倍率 = scale_a × scale_b ÷ scale_out ÷ √d
```

![免费的除法](images/ch17_scale.svg)

用第 16 章的 `D?` 比对 `D7` 来验算。Q 是 `[0, 2]`、K 是 `[0, 2]`、d = 2。设 Q 和 K 的 scale 是 0.5，所以 2 存成 4；分数的 scale 是 0.05：

```
int32 累加器：0×0 + 4×4 = 16
倍率：0.5 × 0.5 ÷ 0.05 ÷ 1.414 = 3.536
结果：16 × 3.536 = 56.6 → 57        真实的值：57 × 0.05 = 2.85
```

第 16 章手算的答案是 2.83，差距只来自四舍五入。Demo 的第 2 段把有除和没除的两种都跑一次：

```
multiplier without the division: 0.5 x 0.5 / 0.05         = 5.000
  [   80    0  -80 ]  = [  4.00  0.00 -4.00 ]
  [    0   80    0 ]  = [  0.00  4.00  0.00 ]
  [    0   80    0 ]  = [  0.00  4.00  0.00 ]
multiplier with / sqrt(2):       0.5 x 0.5 / 0.05 / 1.414 = 3.536
  [   57    0  -57 ]  = [  2.85  0.00 -2.85 ]
  [    0   57    0 ]  = [  0.00  2.85  0.00 ]
  [    0   57    0 ]  = [  0.00  2.85  0.00 ]
```

指令一模一样，周期一模一样，只有一个常量不同。在编译器里也只是一行：

```cpp
// Multiplying by alpha costs nothing: it disappears into the requantization multiplier.
double s_scaled = static_cast<double>(s_in) * n.attrs.alpha;
```

> 这个技巧很常用。任何「乘一个常量」都可以藏进倍率，第 05 章的平均池化就是这样除以 k² 的。

---

## 5. 不搬数据的转置

最后一步要算「比例 · V」。但我们的 MatMul 算的是 `a · bᵀ`，所以 b 必须是 **Vᵀ**，也就是转置过的 V。

### 转置有多贵？

转置要把「一行」变成「一列」。原本相邻的两个字节，搬过去之后隔了一整行。DMA 一次可以搬 8 个字节，但前提是它们连在一起。现在只能一个一个搬：

```
Moving a 32 x 32 matrix as it is:  160 cycles. Transposing it: 1056 cycles.
```

1024 个字节，每个 1 个周期，加上启动 32，共 1,056 个周期。而算一次 32 × 32 的矩阵乘法只要 160 个周期。**搬一次，比算一次贵 6 倍多。**

### 用数学消掉它

幸好有一条规则：

```
(a · bᵀ)ᵀ = b · aᵀ
```

为什么成立？左边转置之后，第 s 行第 t 列，是「a 的第 t 行」和「b 的第 s 行」的点积。右边的第 s 行第 t 列，是「b 的第 s 行」和「a 的第 t 行」的点积。点积左右交换，答案不变，所以两边相等。

V 本身就是乘法的结果：`V = MatMul(x, W)`。所以：

```
Vᵀ = MatMul(W, x)        把两个输入对调就好
```

![不搬数据的转置](images/ch17_transpose.svg)

Demo 的第 3 段，用同样的数字在芯片上各算一次：

```
MatMul(x, W) = V          one row per token
  [    4    2 ]
  [   10    5 ]
MatMul(W, x) = V^T        one row per feature
  [    4   10 ]
  [    2    5 ]
```

第二个结果刚好是第一个的转置，而且没有搬过任何东西。

有趣的是，现在训练好的 W 站在「图片」的位置，而 x 站在「权重」的位置。硬件一样不在乎。

### 写成图优化的规则

这个改写要由编译器自动完成。它属于第 04 章的 `simplify_transposes`，是第 4 条规则：

```cpp
int m = g.producer_of(n.inputs[0]);
bool swappable = m >= 0 && g.nodes[m].op == OpKind::MatMul && g.nodes[m].inputs.size() == 2 &&
                 n.attrs.perm == std::vector<int>{0, 2, 1} && g.has_single_use(n.inputs[0]);
if (swappable) {
  n.op = OpKind::MatMul;
  n.inputs = {g.nodes[m].inputs[1], g.nodes[m].inputs[0]};
  n.attrs = g.nodes[m].attrs;
  erase_node(g, m);
  return true;
}
```

条件一个一个看：

1. 这个 Transpose 的前面，必须是一个 MatMul。
2. 那个 MatMul 只能有 2 个输入，也就是**没有 bias**。bias 是「每个输出特征加一个数」，对调之后，加的方向就错了。
3. 转置必须是交换最后两个维度。`{0, 2, 1}` 就是这个意思。
4. MatMul 的结果只能有这一个使用者。如果别人也要没有转置过的 V，就不能把它改掉。

> **有 bias 怎么办？** GPT-2 的 V 就有 bias。第 19 章会用另一条数学规则，把 bias 搬到后面去。

---

## 6. 看编译器自己做一遍

用第 16 章训练好的「查字典」模型。Demo 的第 4 段印出优化前后的图（只留重点）：

```
优化前：
  %value             = MatMul(%embed, @value.weight)
  %attention_scores  = MatMul(%query, %key) alpha=0.176777
  %attention_weights = CausalSoftmax(%attention_scores)
  %attention_vt      = Transpose(%value) perm=[0, 2, 1]
  %attention         = MatMul(%attention_weights, %attention_vt)

  simplify-transposes: 11 -> 10 nodes

优化后：
  %attention_scores  = MatMul(%query, %key) alpha=0.176777
  %attention_weights = CausalSoftmax(%attention_scores)
  %attention_vt      = MatMul(@value.weight, %embed)
  %attention         = MatMul(%attention_weights, %attention_vt)
```

- `@` 开头的是常量，`%` 开头的是执行时才算出来的。优化后，`@value.weight` 跑到了第一个位置，就是刚才说的对调。
- `alpha=0.176777` 是 1 ÷ √32，因为这个模型的 d = 32。
- 这个模型在 PyTorch 里只写了一行 `scaled_dot_product_attention`。第 02 章的导出脚本 [`export.py`](../ch02_import/export.py) 看到它，就拆成上面这几个简单的运算。这叫**算子分解（decomposition）**：把一个复杂的运算，拆成几个编译器已经会的。

---

## 7. 把一个序列切成小块

片上内存只有 32 KB，矩阵太大就要切块（第 09 章）。序列的形状是 `[1, token, 特征]`，我们把它当成一张**高是 T、宽是 1** 的图片：

```cpp
if (s.size() == 3) return {s[1], 1, s[2]};  // a sequence: one row per token
```

就这一行，第 09、10 章的代码全部可以直接用。而且比图片还简单：窗口只有 1×1，不会看邻居，所以**没有 halo**。

可以切的方向还是两个：

- **切 token**：一次处理几个 token。
- **切输出特征**：一次只算几个新特征，W 也跟着只需要一部分。

输入特征不能切，因为点积需要完整的一行。

举个例子：64 个 token，从 128 个特征变成 512 个。x 是 8 KB，W 是 512 × 128 = **64 KB**，结果是 32 KB。W 自己就比片上内存大一倍。

![切块](images/ch17_tiling.svg)

循环的顺序差很多：

- **特征在外圈**：拿着一批 W，扫过所有 token，再换下一批。W 总共只载入一次。
- **token 在外圈**：每一批 token，都要把整个 W 重新载入。

Demo 的第 5 段：

```
tokens per tile  features per tile  outer loop  tiles  weights loaded  cycles
             64                512  features        1           64 KB   30624  does not fit!
             64                128  features        4           64 KB   31008  does not fit!
             16                128  features       16           64 KB   35328
             16                128  tokens         16          256 KB   59520
the compiler chooses:
             64                112  features        5           64 KB   31136
```

编译器自己找到了更好的切法：64 个 token 一起算，每次 112 个特征。为什么是 112，不是 128？因为 128 差一点点就放不下。112 = 7 × 16，还是 16 的倍数，所以 MXU 没有浪费。

### 改了哪些地方？

| 文件 | 改动 |
|---|---|
| [`graph.h`](../ch01_graph/graph.h)、[`graph.cpp`](../ch01_graph/graph.cpp) | 新运算 `MatMul`，以及形状推导 |
| [`export.py`](../ch02_import/export.py) | 拆开 `scaled_dot_product_attention` |
| [`passes.cpp`](../ch04_passes/passes.cpp) | 第 4 条转置规则 |
| [`quantize.cpp`](../ch05_quantize/quantize.cpp) | 两边都不是常量时的倍率；`alpha` 藏进倍率 |
| [`tiling.cpp`](../ch09_tiling/tiling.cpp) | 三维的形状；MatMul 就是 1×1 的 `conv` |
| [`codegen.cpp`](../ch10_codegen/codegen.cpp) | 「权重」可以来自中间结果的地址 |

**没有改的**：指令集、模拟器、内存规划、调度、依赖分析、竞态检查、runtime。它们只看「哪条指令碰了哪些地址」，不需要知道什么是 attention。这就是把编译器分层的好处。

---

## 8. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 忘了 b 也是输入 | K 还没算好，就拿去用 | 只用一个函数决定「谁是输入」 |
| 有 bias 也对调输入 | 答案悄悄地错 | 规则里检查 bias |
| V 还有别的使用者，也对调 | 别人拿到转置过的数据 | 规则里检查只有一个使用者 |
| 两边都是 int8，却用「每通道 scale」 | b 没有通道，只有一把尺 | 刚算出来的张量，整个用同一个 scale |
| 把 √d 的 d 写成整个宽度 | 分数太小，注意力太平均 | 多头时，d 是每个头的宽度 |

---

## 9. 练习

1. 100 个 token，从 64 个特征变成 40 个特征。MXU 要几个周期（含启动 32）？
2. Q 和 K 的 scale 都是 0.1，d = 64，分数的 scale 是 0.05。倍率是多少？累加器是 800 时，int8 结果是多少？代表的真实值呢？
3. 有人写了 `Transpose(Add(a, b))`。可以用类似的方法消掉这个转置吗？
4. 为什么 W 切成 4 批时，「token 在外圈」会载入 256 KB？如果 token 只切成 2 批呢？
5. 动手：把 `demo.cpp` 里 `scores_with_the_free_division` 的 `kOut` 从 0.05 改成 0.01，再执行。发生了什么事？

<details>
<summary>答案</summary>

1. 100 × (64÷16) × ⌈40÷16⌉ + 32 = 100 × 4 × 3 + 32 = **1,232**。40 个特征要 3 批，最后一批只用了一半。
2. 0.1 × 0.1 ÷ 0.05 ÷ 8 = **0.025**。800 × 0.025 = **20**，代表 20 × 0.05 = **1.0**。
3. 可以，但方法不同：`(a + b)ᵀ = aᵀ + bᵀ`。转置没有消失，而是搬到两个输入上。如果 a 和 b 都是 MatMul，就可以再用这一章的规则，把两个都消掉。
4. token 切成 64 ÷ 16 = 4 批，每一批都要完整的 W，所以 4 × 64 = 256 KB。切成 2 批就是 **128 KB**。
5. 倍率变成 5 倍，57 变成 283，超过 int8 的上限，被截成 **127**，代表 1.27。答案错得离谱。这叫**饱和（saturation）**，scale 选得太小就会这样，所以要用校准数据来决定 scale（第 05 章）。

</details>

---

## 本章小结

- 1×1 卷积就是矩阵乘法，所以不用加新指令。
- 「权重」只是一个地址，可以是刚算出来的数据。要改的是编译器的假设。
- `÷√d` 藏进 int8 的倍率里，不花任何时间。
- 用 `(a·bᵀ)ᵀ = b·aᵀ` 对调输入，转置就消失了。
- 序列就是一张宽度为 1 的图片，切块时没有 halo，但循环的顺序很重要。

> **面试时可以这样说**：「我没有为 attention 增加矩阵乘法指令，而是把 MatMul 映射到 1×1 卷积，并让『权重』操作数可以来自激活值。缩放因子 1/√d 合并进 requantization 的乘数；V 的转置在图优化阶段用 (a·bᵀ)ᵀ = b·aᵀ 消掉，省下每个头 1000 多个周期的逐字节搬运。切块时比较两种循环顺序，避免重复载入权重。」

上一章：[第 16 章　Attention 手算一遍](../ch16_attention/README.md)　｜　下一章：[第 18 章　整数的非线性运算](../ch18_nonlinear/README.md)
