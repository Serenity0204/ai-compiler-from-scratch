# 第 20 章　KV cache

> **这一章你会得到**：一个有记忆的 GPT。写每个字时只计算新的那一个 token，答案和以前逐位相同，乘加次数少 64 倍。  
> **对应代码**：[`append.cpp`](append.cpp)、[`cached_gpt.cpp`](cached_gpt.cpp)、[`cached_gpt.h`](cached_gpt.h)，以及 [`compiler.cpp`](../ch14_compiler/compiler.cpp) 的 `compile_int8_graphs`  
> **Demo**：`./build/ch20_kv_cache`（源码 [`demo.cpp`](demo.cpp)）

上一章的 GPT 很健忘。每写一个字，都要把前面的文字从头再算一次。

这一章让它记住算过的东西。这个技巧叫做 **KV cache**，今天每一个 ChatGPT 类的服务都在用。它也给编译器带来三个新问题：

1. 有些数据要**从这一次执行留到下一次**。
2. 文字一直变长，但我们的程序**形状是固定的**。
3. 「读提示」和「写回答」是很不一样的工作，需要**两个程序**。

---

## 1. 哪些东西不用重算？

先回想 attention（第 16 章）。写第 5 个字时：

- 新的 token 用自己的 **Q** 去问：「谁和我有关？」
- 前面每个 token 用 **K** 回答，再交出自己的 **V**。

那么，前面 4 个 token 的 K 和 V，和写第 4 个字时一样吗？

**一样。** 因为有因果遮罩，前面的 token 看不到后面的。后面多了一个字，不会改变前面任何一个数字。

![为什么需要 cache](images/ch20_why.svg)

所以把 K 和 V 存起来就好。**cache**（缓存）的意思，就是「算过的东西留着，下次直接拿」。

那 Q 呢？不用存。Q 是「提问」，每个 token 只在轮到自己时问一次，之后再也用不到。

> **类比**：开会时有人做会议记录。新来的人只要看记录（K 和 V），不需要请大家把说过的话全部重讲一次。

没有 cache 时，写第 n 个字要算 n 个 token。写 1,000 个字，总共要算 1 + 2 + … + 1000 = 500,500 个。有 cache 就只要 1,000 个，**少 500 倍**。文字越长，差距越大。

---

## 2. 一个新运算：Append

在图里，我们用一个新的运算表示「把新的一段接到 cache 后面」：

```
k_all = Append(k_cache, k)        position 之前：旧的　position 开始：新的
```

`position` 是「cache 里已经有几个 token」。Demo 的第 1 段，用 4 个 token 的空间、每个 token 2 个数字：

```bash
./build/ch20_kv_cache
```

```
position 2, before:    [1 2] [3 4] [0 0] [0 0]
after the 3rd token:   [1 2] [3 4] [5 6] [0 0]
after the 4th token:   [1 2] [3 4] [5 6] [7 8]
```

### 图里没有「修改」

第 01 章说过，我们的图遵守 SSA：**每个值只定义一次，之后不能修改**。但 cache 明明就是一块一直被修改的内存，怎么办？

答案是把它当成普通的输入和输出：

```
输入：新的 token、旧的 cache
输出：分数、新的 cache
```

`Append` 不会修改旧的 cache，而是产生一个**新的** cache。这样图还是很单纯，所有优化都不用改，解释器也不用知道什么是「记忆」。

真的要抄一整份 cache 吗？在解释器里，是的，反正它只求正确。在芯片上，编译器会发现旧的 cache 之后再也没有人用，于是**让新旧两个 cache 住在同一个地址**。新的 K 直接算进它最后的位置，`Append` 就跟上一章的 `Concat` 一样，一条指令都不用。

这个想法在真实的编译器里很常见，叫做 **buffer aliasing** 或 **in-place update**。写的人享受简单的语义，执行时又没有多余的复制。

---

## 3. 指令是固定的，地址却会移动

第一个 token 要写在第 0 行，第二个写在第 1 行……可是程序在编译时就固定了，地址写死在指令里。难道每个 position 编译一个程序？

更好的方法是让硬件帮一点忙。我们给芯片加一个小小的**寄存器**（芯片里存一个数字的地方），叫做 `position`。每次执行之前，CPU 把它设好。DMA 指令多了一个字段 `dram_step`：

```
真正的地址 = 指令里的地址 + position × dram_step
```

![cache 的布局](images/ch20_layout.svg)

K 的一个 token 是**一行**，所以每个 position 往后移一整行。V 在第 17 章已经转置过，一个 token 是**一列**，所以只移 1 个字节，但是要分成很多小段来写。

Demo 印出真正的指令：

```
DMA store    spm:0x5b40 -> dram:0x640d0  96x1B stride 64  +1B per position  wait(MXU>=2)
DMA store    spm:0x28e0 -> dram:0x628d0  1x96B stride 96  +96B per position  wait(MXU>=3)
6 of 351 instructions have a moving address
```

第一条写 V：96 段，每段 1 个字节。第二条写 K：1 段，96 个字节。3 层 × 2 = 6 条，其他 345 条完全不变。

softmax 也要看 `position`，因为它必须知道哪些格子已经有内容：

```cpp
softmax_row_i8(a + at, in.out_c, in.valid + position_ + row, table, out + at);
```

以前第 0 行只能看第 0 格。现在第 0 行是第 `position` 个 token，可以看第 0 到 `position` 格。**后面还没写的格子，永远不会被看到。** 所以开始一篇新的文章时，连清空 cache 都不用。

### 数据竞争检查怎么办？

第 10 章的编译器会检查「两条指令有没有碰到同一块内存」。现在地址会移动，编译时不知道它会碰到哪里。

我们用保守的做法：**假设它可能碰到任何一个 position**，也就是整个 cache。这样算出来的依赖可能太多，但绝对不会太少。宁可多等一下，也不能算错。

---

## 4. 两个程序，一块内存

用户按下 Enter 之后，模型其实做两件事：

- **Prefill（预填）**：读完整个提示。所有的字都已经知道，可以**很多个一起算**。
- **Decode（解码）**：写回答。下一个字要等上一个字出来，只能**一个一个算**。

所以我们编译两个程序：

![两个程序](images/ch20_programs.svg)

```
prefill  16 tokens in, no scores,  469 instructions, 66502 cycles =  4156 per token
decode    1 tokens in, scores out, 351 instructions, 66167 cycles = 66167 per token
DRAM: 403664 B of constants, 36864 B of cache, 9216 B of activations
cache = 3 layers x 2 (K and V) x 64 tokens x 96 features
```

很有意思：读 16 个 token，和写 1 个 token，花的时间几乎一样！平均下来，prefill 的每个 token 快 16 倍。第 6 节会解释原因。

### Prefill 不算分数

提示里的下一个字我们早就知道了，不需要模型猜。所以 prefill 的图没有输出层，只输出 cache。

我们在建图时只是少写了那一个输出，剩下的交给第 04 章的**死代码删除**：最后一层算完 K 和 V 之后，softmax、投影、FFN 都没有人用，全部自动消失。老 pass 不用改，就有新的价值。

### 一起编译

两个程序使用同样的权重。如果分开编译，权重会存两份。所以编译器新增一个入口，一次编译好几张图：

```cpp
std::vector<CompileResult> compile_int8_graphs(const std::vector<Graph>& graphs, const CompileOptions& options);
```

它做三件特别的事：

1. **相同的常量只存一次。** 每放一个常量之前，先看看池子里有没有内容完全相同的。
2. **同名的 cache，放在同一个地址。** prefill 写进去的，decode 才读得到。
3. **中间结果共用一块内存**，因为两个程序不会同时执行。

还有一个容易忽略的地方：两个程序的 **scale 必须相同**。如果 prefill 认为「1 格 = 0.02」，decode 却认为「1 格 = 0.03」，读出来的 K 全部会错。所以我们只校准一次，然后两张图用同样的结果。编译器会检查这件事，不一致就报错。

---

## 5. 固定形状，怎么处理任意长度的提示？

prefill 一次刚好读 16 个 token。如果提示有 40 个呢？

![时间线](images/ch20_timeline.svg)

```cpp
for (position_ = 0; position_ < count - 1; position_ += chunk_) {
  std::vector<int> part(ids.begin() + position_, ids.begin() + std::min(position_ + chunk_, count - 1));
  session_.run(0, embed_tokens(weights_, part, position_, chunk_), position_);
  prefill_cycles_ += session_.stats().total_cycles;
}
position_ = count - 1;  // the padding of the last chunk will be overwritten
return next(ids.back());
```

- **切成一段一段**，每段 16 个，不够就补 0。
- 补 0 的地方也会算出 K 和 V，写进 cache。没关系：softmax 看不到它们，之后 decode 会把它们盖掉。
- **最后一个 token 交给 decode**，因为我们需要它的分数，才能写出第一个字。

读旧的 K 时，decode 永远读完整的 64 格，即使目前只有 5 个 token。这有点浪费，但是程序只要一个，时间也永远固定。真实的系统常常准备几种长度（例如 64、256、1024），选刚好够大的那一个，叫做 **bucketing**。

---

## 6. 快了多少？

先确认答案没变。Demo 把 64 个字一个一个送进去，每个位置都和第 19 章的程序比较：

```
64 of 64 positions: scores are identical, bit for bit
```

**逐位相同**，不只是「很接近」。因为每个 token 的计算本来就和它后面的 token 无关，而整数计算没有误差累积的问题。

再看速度：

```
per new character          cycles         MACs   DRAM traffic
without cache              196879     23992320      1189788 B
with cache                  66167       374880       449313 B
improvement                  3.0x        64.0x           2.6x
```

![速度](images/ch20_speed.svg)

计算少了 64 倍，时间却只少 3 倍。为什么？

```
total 66167 cycles, 374880 MACs, DRAM read 444928 B, written 4385 B
  DMA busy   64611 cycles ( 97.6%)
  MXU busy    4898 cycles (  7.4%)
  VPU busy    1114 cycles (  1.7%)
reading all constants once takes 50458 cycles
```

MXU 只忙了 7.4% 的时间，几乎都在等 DMA。因为**不管算 1 个 token 还是 16 个，权重都要从 DRAM 完整读一遍**，光是这件事就要 50,458 个周期。

这也解释了 prefill 为什么快：权重搬进来一次，可以给 16 个 token 用。

> **类比**：煮一碗面和煮十六碗面，都要先等水烧开。水烧开的时间，就是读权重。

这不是我们这颗芯片的缺点。真正的 GPU 执行 LLM 时，decode 也是卡在内存带宽。所以大家才会把很多用户的请求凑在一起算（**batching**），也才会拼命把权重压小。第 23 章会再仔细分析。

---

## 7. 写出来的东西一样吗？

```
ROMEO:
Tyre is; and I may do him considered you.
Well, father, t
identical to the text of chapter 19: yes
prefill 66502 cycles, then 57 characters in 3771519 cycles
```

一模一样，只是快了 3 倍。

### cache 满了怎么办？

mini GPT 最多看 64 个 token。满了之后，我们保留最近的一半，重新 prefill，然后继续写。

为什么不能只丢掉最旧的一个，其他往前移？因为 GPT-2 的位置编码是**加在输入里**的。原本在位置 5 的 token 移到位置 4，它的 K 和 V 就全部变了，只能重算。LLaMA 用的 RoPE 比较有弹性，这是它受欢迎的原因之一。

---

## 8. 改了哪些文件？

| 文件 | 改变 |
|---|---|
| `ch01_graph/graph.h` | 新运算 `Append`；图多了 `position` |
| `ch05_quantize/quantize.cpp` | cache 永远是 int8，新旧部分用同一个 scale |
| `ch06_simulator/isa.h`、`simulator.cpp` | `position` 寄存器；DMA 的 `dram_step`、`dram_span` |
| `ch10_codegen/codegen.cpp` | `ConstantPool`：相同的常量只存一份 |
| `ch12_runtime/runtime.cpp` | 一个 `Session` 可以有多个程序，共用 DRAM |
| `ch14_compiler/compiler.cpp` | `compile_int8_graphs`：几张图一起编译 |

---

## 9. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 两个程序用不同的 scale | 读出来的 K 和 V 全部放大或缩小 | 只校准一次，编译时检查 |
| 位置编码永远从 0 开始 | 每个新字都以为自己是第一个 | 查表时加上 `position` |
| 遮罩没有加上 `position` | 只看得到第一个字，或看到补 0 的格子 | softmax 的有效长度 = position + 行号 + 1 |
| 依赖分析只看 position = 0 的地址 | 执行到后面才发生数据竞争 | 用所有 position 的范围 |
| 换一篇文章时，position 没有归零 | 新文章接在旧文章后面 | `start()` 一定从 0 开始 |

---

## 10. 练习

1. GPT-2 small 有 12 层、宽度 768。如果 cache 要放 1,024 个 token，用 int8 要几个字节？
2. 提示有 33 个 token，prefill 要执行几次？decode 从哪个 position 开始？
3. 为什么 V 的 cache 写进去比 K 慢？可以怎么改？代价是什么？
4. 如果 4 个用户同时使用，decode 可以一次算 4 个 token（每人一个）。权重要读几次？cache 需要几份？
5. 动手：把 demo 里的 `chunk` 改成 32。平均每个 token 的 prefill 周期会怎样？

<details>
<summary>答案</summary>

1. 12 × 2 × 1,024 × 768 = **18,874,368 字节**，大约 19 MB。
2. 前 32 个用 prefill，32 / 16 = **2 次**。最后一个 token 是第 32 号，decode 从 **position 32** 开始。
3. V 是转置过的，一个 token 是一列，要分成 96 小段写，每段都要占用一次总线。如果改成一行一个 token，写就变快，但是 `A·V` 需要转置，读的时候会更麻烦。每个数字只写一次，却会读很多次，所以现在这样比较划算。
4. 权重只读 **1 次**，4 个人分摊，这就是 batching 的好处。cache 要 **4 份**，因为每个人的文章不同。
5. 会再下降，因为一次读进来的权重给更多 token 用。但不会刚好减半，因为计算量变成 2 倍，MXU 开始变忙。

</details>

---

## 本章小结

- 因果遮罩保证旧的 K 和 V 不会变，所以可以存起来重复使用。
- 图里用纯粹的 `Append`，编译器再把它变成原地写入，两边都很干净。
- 一个 `position` 寄存器，让固定的程序可以处理一直变长的文字。
- prefill 和 decode 是两个程序，共用权重、cache 和 scale。
- 计算少了 64 倍，但 decode 卡在内存带宽，所以只快 3 倍。

> **面试时可以这样说**：「我为编译器加上 KV cache 支持。图里用 SSA 形式的 Append 表示更新，后端把它变成原地写入；ISA 增加一个 position 寄存器，让静态编译的程序处理增长的序列，依赖分析则保守地覆盖所有位置。prefill 和 decode 是两个一起编译的程序，常量去重、共用 cache 地址与量化参数。结果和没有 cache 时逐位相同，MAC 少 64 倍，但周期只少 3 倍，因为 decode 受限于内存带宽。」

上一章：[第 19 章　完整的 mini GPT](../ch19_mini_gpt/README.md)　｜　下一章：[第 21 章　载入真正的 GPT-2](../ch21_gpt2/README.md)
