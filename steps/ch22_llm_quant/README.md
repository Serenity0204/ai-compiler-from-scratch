# 第 22 章　LLM 量化

> **这一章你会得到**：把 int8 的 GPT-2 从完全乱码，修到和 float32 几乎一样好。你会知道为什么 LLM 特别难量化，以及三个真实世界也在用的办法。  
> **对应代码**：[`measure_ranges.cpp`](measure_ranges.cpp)、[`center_head.cpp`](center_head.cpp)、[`perplexity.cpp`](perplexity.cpp)、[`../ch05_quantize/quantize.cpp`](../ch05_quantize/quantize.cpp)  
> **Demo**：`./build/ch22_llm_quant`（源码 [`demo.cpp`](demo.cpp)）

上一章的最后，GPT-2 在芯片上写出了这种东西：

```text
The capital of France is satisfactorybulnessbi"s-"case**''"RELATED" birth--."
```

编译器没有错，错的是量化。这一章我们当一次侦探：先量测有多坏，再找出凶手，最后一个一个修好。

---

## 1. 怎么量「写得好不好」？

看几个句子不够客观。我们需要**一个数字**。语言模型常用的是**困惑度（perplexity）**。

想法是：拿一段真实的文章，每次给模型看前面的字，再看它给「真正的下一个 token」多少概率。概率越高越好。

- 每次都给 1/50 的概率，等于「在 50 个选择里乱猜」，困惑度就是 **50**。
- 三次分别给 1/2、1/4、1/8，等于平均在 **4** 个选择里猜，困惑度是 **4**。

第二个怎么算？把 2、4、8 相乘得到 64，再开三次方，因为 4 × 4 × 4 = 64。这叫**几何平均**。用几何平均，是因为连续发生的概率要相乘。

```bash
./build/ch22_llm_quant 12
```

```
probabilities 1/2, 1/4, 1/8 -> perplexity 4
probabilities 1/50, 1/50    -> perplexity 50
```

程序里用 log 来算，和第 19 章的 loss 是同一件事：`困惑度 = exp(loss)`。

> 上面命令的 12，是用 12 段文章来量，在 4 核心的机器上要好几分钟。不写数字的话只用 4 段，数字会不同，但结论一样。没有下载 GPT-2 的话，只会执行前五段。

我们用维基百科文章（WikiText-2）来量。**困惑度越小越好**：

| GPT-2 | 困惑度 |
|---|---:|
| float32 | 54 |
| 直接量化成 int8 | **102,752** |

词汇总共只有 50,257 个。102,752 表示它**比闭着眼睛乱猜还差**：它很有自信地选错。

---

## 2. 找凶手：巨人特征

第 05 章的方法，是找出一个张量的最大绝对值，用它决定 scale。这个方法有一个假设：**大家的大小差不多**。

我们把 GPT-2 每个特征的最大值印出来：

```
value       typical feature   largest feature       ratio
h0.add2                 3.2     107.4 (no. 138)        34
h5.add2                 6.1    2832.8 (no. 447)       466
h11.add2               17.1     409.1 (no. 496)        24
norm                    1.4     328.0 (no. 496)       233
```

第 6 层（`h5`）的输出，一般的特征最大只有 6，但第 447 个特征到了 **2,833**，是 466 倍！

![巨人](images/ch22_giant.svg)

如果共用一个 scale，一格就是 2833 ÷ 127 ≈ 22。一般的特征最大才 6，除以 22 之后**全部变成 0**。768 个特征，几乎全部消失。

Demo 的第 2 段，是可以手算的小例子：

```
feature      real   one scale 2.0       own scale
   0          0.5      0 ->    0.0     50 x 0.01 ->    0.5
   1         -0.3      0 ->    0.0    -30 x 0.01 ->   -0.3
   2          0.8      0 ->    0.0     80 x 0.01 ->    0.8
   3        254.0    127 ->  254.0    127 x 2.00 ->  254.0
```

> **类比**：用同一把磅秤称大象和蚂蚁。磅秤要称得动大象，就只能一格 20 公斤，蚂蚁永远是 0。

**为什么 LLM 会有巨人特征？** 残差连接让每一层都往同一条路上加东西，没有人负责把它缩小。训练时，模型还会利用少数几个特征当成「记号」。几乎所有的 LLM 都有这个现象，论文里叫做 *massive activations* 或 *outlier features*。我们的 mini GPT 太小，没有这个问题。

---

## 3. 修理一：每个特征自己的 scale

第 05 章的**权重**已经是每个通道一个 scale。现在对**激活值**也这么做：768 个特征，768 个 scale。

问题来了：芯片算 `sum(w × x)` 的时候，假设所有的 x 单位都相同。单位不同的数，怎么能相加？

![藏在哪里](images/ch22_where.svg)

### MatMul：权重先把 scale 吃掉

x 存成 `x ÷ s`。那只要权重先乘上同一个 `s`，就刚好抵消：

```
(w × s) × (x ÷ s) = w × x
```

手算上面的例子，权重是 `[2, 1, 3, 0.5]`：

- 正确答案：2×0.5 + 1×(−0.3) + 3×0.8 + 0.5×254 = 1 − 0.3 + 2.4 + 127 = **130.1**
- 新的权重：`[2×0.01, 1×0.01, 3×0.01, 0.5×2]` = `[0.02, 0.01, 0.03, 1.00]`
- 0.02×50 + 0.01×(−30) + 0.03×80 + 1×127 = 1 − 0.3 + 2.4 + 127 = **130.1** ✓

```
weights that absorb the scales: 0.02 0.01 0.03 1.00
dot product: real 130.1, one scale 127.0, own scales 130.1
```

乘法在**编译时**就做完了，芯片完全不用改。代码只有一行：

```cpp
for (int64_t i = 0; i < w.size(); i++) w.f32[i] *= scales[static_cast<size_t>(i % w.shape.back())];
```

### LayerNorm：表里本来就有位置

第 18 章的 LayerNorm 指令，会读一张表，每个特征四个整数。第一个整数 `weight` 就是为了今天准备的：先把每个特征乘上自己的 `weight`，换成同样的单位，再算平均。输出的 scale 则放进 `mult`。硬件也不用改。

### 加法：需要一点新硬件

残差的加法 `x + d`，原本整条指令只有一组倍率 `{mult_a, mult_b, shift}`。现在每个特征都要自己的一组，所以让 `VecAdd` 也能读表：

```cpp
const int32_t* p = &table[static_cast<size_t>(i % in.out_c) * 3];  // {mult_a, mult_b, shift}
int64_t sum = int64_t{a[i]} * p[0] + int64_t{b[i]} * p[1];
out[i] = clamp_i8(rounding_shift(sum, p[2]), in.clamp_min, in.clamp_max);
```

表和权重一样，由 DMA 搬进 SPM。切块、内存规划、调度都把它当成普通的数据，不用特别处理。

### 谁可以，谁不可以？

不是每个值都能用这个办法。例如 GELU 用一张 256 格的表，所有特征共用，所以输入只能有一个 scale。Q 和 K 相乘时，两边都是数据，没有权重可以帮忙吸收。

编译器用一条规则自动判断：**写它的运算会写、读它的每个运算也会读，才可以**。

```cpp
std::vector<int> users = g.users_of(value);
return !users.empty() && std::all_of(users.begin(), users.end(), [&](int u) { return can_read(g, g.nodes[u], value); });
```

结果：102,752 → **318**。好了很多，但还不能用。

---

## 4. 修理二：把分数移到中间

下一个有问题的地方是最后的输出层。上一章的 `The capital of France is`，分数最高的三个 token 是 −100.25、−100.82 和 −100.86。它们的差距不到 1，但**所有分数一起偏离了 0 大约 100**，而且每个位置偏离的程度都不同。整段文章的分数从 −217 到 52，一格就是 217 ÷ 127 ≈ 1.7，根本分不出前三名。

但是 softmax 只看**差距**：

![居中](images/ch22_center.svg)

```
scores 303 301 296 -> 0.880 0.119 0.001
scores   3   1  -4 -> 0.880 0.119 0.001
```

所以只要让每个分数都减去同一个数，概率完全不变。可是「同一个数」每次都不一样，难道要在芯片上算平均吗？

不用。分数是 `权重 · x`。把输出层的**权重**减去「所有单词的平均权重」，分数就会自动减去「所有分数的平均」：

```
(权重 − 平均权重) · x = 权重 · x − 平均权重 · x
```

右边的 `平均权重 · x` 对每个单词都相同。又是在编译时做一次，执行时免费。

小数字的例子：三个单词的权重是 5、7、6，平均是 6。x = 10 时，分数是 50、70、60。改成 −1、1、0，分数是 −10、10、0，刚好每个都少了 60。

结果：318 → **70**。

---

## 5. 修理三：剪掉最罕见的数

GELU 的输入不能用每个特征一个 scale。我们看看它的数字：

```
h2.up: 99.99% of all numbers are below 19.0, but the largest is 62.7
```

一万个数里，只有一个超过 19。为了它，其他 9,999 个数的精度都变成三分之一。那就**放弃它**：scale 用 19 来算，超过的全部当成 19。这叫**截断（clipping）**。

![截断](images/ch22_cut.svg)

Demo 的第 4 段用一万个数实验：

```
limit 25.4: scale 0.2000, average error 0.0500, and 25.4 becomes 25.4
limit  1.0: scale 0.0079, average error 0.0020, and 25.4 becomes 1.0
```

保留多少最好？我们试过几种：

- 剪得太多（99.9%）：重要的数也被剪掉，变差。
- 剪得太少（99.999%）：scale 还是太大。
- **99.99%** 最好。

这个数字没有公式，是在实验里找出来的。

结果：70 → **53.6**。

---

## 6. 全部放在一起

![困惑度](images/ch22_ladder.svg)

```
float32                          54.06
int8, one scale per value    102751.71
+ one scale per feature         318.46
+ centered output layer          70.06
+ cut around GELU                53.56
```

最后的 int8 甚至比 float32 低一点点。**这不代表 int8 比较聪明**：我们只量了大约 3,000 个 token，0.5 的差距在误差范围之内。正确的说法是「量不出差别」。

mini GPT 没有巨人特征，直接量化就很好，改善也很小：

```
float32                           4.04
int8, one scale per value         4.10
+ one scale per feature           4.06
```

### 在芯片上写字

```
prefill 2562960 cycles, decode 2168337 cycles
bit-exact with the interpreter: 5 of 5 positions
```

> The capital of France is Paris's largest city, and the other two cities are in the heart of the French metropolitan area, where the main highways are. There are also several metro networks that connect the cities. But the largest

**通顺的英文，而且全部是 int8！** 内容依然不可靠，但这是 GPT-2 原本的程度。

代价呢？decode 从 2,165,359 变成 2,168,337 个周期，只多了 **0.14%**，也就是读那些小表的时间。模型还是 126 MB，只有 float32 的四分之一。

---

## 7. 还有哪些不完美？

诚实地说，我们的 softmax 输出仍然是 int8，一格是 1/127。文章越长，每个 token 分到的注意力越少，小于半格就变成 0：

```
attention: 83% of the numbers become 0 in int8, together they are 6% of the attention
```

83% 的数字消失了，但它们加起来只占 6% 的注意力，所以影响不大。如果要处理几千个 token 的文章，就应该改用 16 位的输出。

真实世界的 LLM 量化，用的是类似的想法：

| 方法 | 想法 | 和我们的关系 |
|---|---|---|
| SmoothQuant | 把激活值的 scale 移到权重里 | 和第 3 节的 MatMul 相似 |
| LLM.int8() | 巨人特征另外用 float16 计算 | 我们全部用 int8 |
| GPTQ、AWQ | 权重压到 4 位，激活值保持浮点 | 适合内存不够的情况 |
| 截断校准（percentile、KL） | 放弃最罕见的数 | 和第 5 节相似 |

---

## 8. 改了哪些文件？

| 文件 | 改变 |
|---|---|
| `ch01_graph/graph.h` | `Value::channel_scales` |
| `ch05_quantize/quantize.cpp` | 权重吸收 scale；加法每个特征一组倍率 |
| `ch06_simulator` | `VecAdd` 可以读表（`per_channel`） |
| `ch09_tiling`、`ch10_codegen` | 把加法的表搬进 SPM |
| `ch12_runtime` | CPU 量化输入时，每个特征一个 scale；`.tnpu` 版本 4 |

没有打开新功能时，基础篇的程序和以前完全相同。

---

## 9. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 只看生成的句子判断好坏 | 有时候运气好，看起来没问题 | 用困惑度，量很多 token |
| 用测试文章来校准 | 数字漂亮，但不公平 | 校准用 valid，量测用 test |
| 权重先量化，再乘 scale | 误差很大 | 先乘 scale，再量化 |
| 交换加法的两个输入 | 倍率和数据对不上 | 有表的时候，固定输入的顺序 |
| 看到困惑度更低就说「更好」 | 可能只是误差 | 用更多文字，再说结论 |

---

## 10. 练习

1. 模型给四个正确 token 的概率都是 1/10，困惑度是多少？
2. 某个张量最大值是 254，一般的特征最大 1.0。共用一个 scale 时，1.0 会存成多少？自己一个 scale 呢？
3. 权重 `[4, 10]`，输入 `[0.2, 50]`，scale 是 `[0.01, 1]`。写出吸收之后的权重和 int8 的输入，验算点积。
4. 为什么 K 和 V 不能用每个特征一个 scale？
5. 动手：把 demo 里的 `all.keep` 改成 0.99，重新执行。困惑度怎么变？

<details>
<summary>答案</summary>

1. **10**。
2. scale 是 254 ÷ 127 = 2.0。1.0 ÷ 2.0 = 0.5，四舍五入变成 1，还原成 2.0，错了一倍。自己的 scale 是 1 ÷ 127，刚好存成 127，几乎没有误差。
3. 权重变成 `[0.04, 10]`，输入变成 `[20, 50]`。0.04 × 20 + 10 × 50 = 0.8 + 500 = **500.8**。原本 4 × 0.2 + 10 × 50 = 500.8 ✓
4. 它们和 Q、注意力比例相乘。两边都是执行时才知道的数据，没有常数权重可以在编译时吸收 scale。
5. 剪掉 1% 的数，太多了。用 4 段文章量，困惑度从 64 变成 445。

</details>

---

## 本章小结

- 困惑度是「平均在几个选择里乱猜」，越小越好。
- LLM 的少数特征特别大，共用一个 scale 会让其他特征全部变成 0。
- 每个特征自己的 scale，可以藏进权重和表里，几乎不花时间。
- Softmax 只看差距，所以输出层可以先居中。
- GELU 前后剪掉万分之一的数，其他的数就准很多。
- 三个办法一起用，int8 和 float32 量不出差别，周期只多 0.14%。

> **面试时可以这样说**：「我把 GPT-2 量化成纯 int8 时，困惑度从 54 爆到十万。我量测每个特征的范围，发现残差路径上有大 466 倍的 outlier。我在编译器里加入 per-channel 激活量化，把 scale 吸收到权重、LayerNorm 参数和加法的倍率表里，再加上输出层居中和 99.99% 截断校准，困惑度回到 53.6，和 float32 量不出差别，而周期只增加 0.14%。编译结果和整数解释器逐位一致。」

上一章：[第 21 章　载入真正的 GPT-2](../ch21_gpt2/README.md)　｜　下一章：[第 23 章　性能分析与总结](../ch23_llm_performance/README.md)
