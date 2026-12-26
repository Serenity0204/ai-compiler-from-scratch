# 第 10 章　代码生成

> **这一章你会得到**：把前面的所有计划翻译成真正的指令，并找出哪些指令必须互相等待。  
> **对应代码**：[`codegen.h`](codegen.h)、[`codegen.cpp`](codegen.cpp)、[`dependencies.h`](dependencies.h)、[`dependencies.cpp`](dependencies.cpp)  
> **Demo**：`./build/ch10_codegen`（源码 [`demo.cpp`](demo.cpp)）

---

## 1. 为什么需要这一步？

到目前为止，我们手上只有**计划**：哪些运算一组、数据放哪个地址、切成几块。芯片看不懂计划，它只认得第 06 章的那几种指令。

**代码生成（code generation，简称 codegen）** 就是照着计划，把指令一条条写出来。

> **类比**：前几章在讨论菜单与备料，现在要写出厨房里每个人照做的步骤单。

好消息：**难的决定都已经做完了。** 这一步几乎是填空题。好的编译器设计就是这样，把困难分散到各层，最后一步变得很单纯。

---

## 2. 先安排 DRAM

DRAM 分成两大区：

```
地址 0                                      
┌───────────────────────────┬──────────────────────────┐
│ 常量：权重、参数表           │ arena：输入、中间结果、输出  │
└───────────────────────────┴──────────────────────────┘
  内容写在 .tnpu 文件里           第 08 章规划的偏移
```

**参数表**是第 05 章 requantize 需要的东西，每个输出通道 12 字节：

```cpp
std::vector<int32_t> table;
for (size_t c = 0; c < n.attrs.mult.size(); c++) {
  table.push_back(n.inputs.size() > 2 ? g.values[n.inputs[2]].data.i32[c] : 0);
  table.push_back(n.attrs.mult[c]);
  table.push_back(n.attrs.shift[c]);
}
layout.params[id] = pool.add(table.data(), static_cast<int64_t>(table.size()) * 4);
```

全部通道都放进 `table` 之后，再一次放进常量区（`pool`），`layout.params` 记下它的位置。没有 bias 就放 0，那是进阶篇才有的情况。

权重的顺序是 `[输出通道, 高, 宽, 输入通道]`，所以**同一个输出通道的权重连续放在一起**。第 09 章切通道时，只要一次连续搬运就能拿到需要的部分，这是布局选择的回报。

---

## 3. 每个 tile 的模板

![codegen](images/ch10_codegen.svg)

```cpp
for (size_t t = 0; t < plan.tiles.size(); t++) {
  // 1. Load every buffer that starts its life at this tile.
  // 2. Compute, one op of the chain after the other.
  // 3. Store the final result.
}
```

第 1 步只载入**在这个 tile 出生**的缓冲区。权重的生命从 tile 0 延续到最后，所以只会载入一次，这就是为什么 tile 1 只有三条指令：

```cpp
if (from_dram && plan.buffers[b].first_tile == static_cast<int>(t)) emit_load(static_cast<int>(b));
```

第 2 步填地址。真正的指令形状（高、宽、通道、kernel……）由 `compute_shape` 产生，**第 09 章的成本模型用的是同一个函数**，所以估计和实际不会各说各话：

```cpp
Instr in = compute_shape(g, group, k, tile.nodes[k]);
in.src = spm_addr(chain_buffer);
in.dst = spm_addr(tile.output[k]);
```

被融合的 ReLU 直接跳过，因为它已经变成 `clamp_min = 0`。

DRAM 地址的计算又是第 01 章的公式。NHWC 布局里，第 h 行从这里开始：

```cpp
const Value& v = g.values[value];
int64_t row = v.view_stride != 0 ? v.view_stride : int64_t{full.w} * full.c;
return static_cast<int32_t>(layout.value.at(owner_of(g, value)) + v.view_offset + r.h0 * row + r.c0);
```

`row` 是一行有几个字节，也就是 stride：平常就是 `full.w * full.c`。名字里有 `view` 的，还有 `owner_of`，是给第 19 章的：多头 attention 会「只看别人的一部分」，所以要从主人的地址，再加上那一部分的起点。这里的 CNN 没有这种情况，`view_offset` 是 0，`owner_of` 就是自己。

---

## 4. 依赖分析：谁必须等谁？

三个引擎会同时执行，所以要找出「不能对调的指令」。规则只有一条：

> 两条指令碰到**同一块内存**，而且**至少一条会写入**，就必须维持先后。

依照先后与读写，分成三种：

| 名称 | 全名 | 例子 | 是真的需要吗？ |
|---|---|---|---|
| **RAW** | Read After Write | 先载入，才能计算 | 是，真的需要那份数据 |
| **WAR** | Write After Read | 上一块还在读，不能覆盖 | 否，换个地址就没事 |
| **WAW** | Write After Write | 两次写同一个地址 | 否，换个地址就没事 |

（两个都只是读，叫 RAR，不会冲突。）

后两种叫**假依赖（false dependency）**：不是需要对方的数据，只是刚好用了同一个地址。上一章的双缓冲就是用多一点空间，来消除大部分假依赖。

每条指令会碰哪些内存，由 `memory_accesses` 列出来（第 06 章的竞态检查用的也是它）。然后两两比较：

```cpp
for (size_t j = 0; j < program.size(); j++) {
  for (size_t i = 0; i < j; i++) {
    if (conflicts(access[i], access[j])) deps[j].push_back(static_cast<int>(i));
  }
}
```

这是 O(n²)，几百条指令完全没问题。真实编译器会用更快的数据结构，但概念一样。

> **一个设计决定**：我们看**最后的地址**来找依赖，而不是从计算图推导。好处是，不管前面哪个阶段用了什么花招（共用内存、原地计算、双缓冲），只要地址有冲突就一定会被发现。

---

## 5. 跑起来

```bash
./build/ch10_codegen
```

（为了容易读，demo 强制切成两块，并关闭双缓冲。）

```
== 1. Scratchpad buffers ==
  input   0x0000   6720 B  tiles 0..0
  weight  0x32c0   2304 B  tiles 0..1
  params  0x3bc0    192 B  tiles 0..1
  temp    0x1a40   6272 B  tiles 0..0
  input   0x0000   6720 B  tiles 1..1
  temp    0x1a40   6272 B  tiles 1..1

== 2. Instructions ==
 0  DMA load     dram:0x009c0 -> spm:0x0000  1x6720B stride 6720
 1  DMA load     dram:0x00000 -> spm:0x32c0  1x2304B stride 2304
 2  DMA load     dram:0x00900 -> spm:0x3bc0  1x192B stride 192
 3  MXU conv     in:0x0000 15x28x16 wgt:0x32c0 prm:0x3bc0 -> 0x1a40 14x28x16 k3 s1 pt1 pl1 +relu
 4  DMA store    spm:0x1a40 -> dram:0x03ac0  1x6272B stride 6272
 5  DMA load     dram:0x02080 -> spm:0x0000  1x6720B stride 6720
 6  MXU conv     in:0x0000 15x28x16 wgt:0x32c0 prm:0x3bc0 -> 0x1a40 14x28x16 k3 s1 pt0 pl1 +relu
 7  DMA store    spm:0x1a40 -> dram:0x05340  1x6272B stride 6272

== 3. Dependencies ==
 3 needs  0(RAW)  1(RAW)  2(RAW)
 4 needs  3(RAW)
 5 needs  0(WAW)  3(WAR)
 6 needs  0(RAW)  1(RAW)  2(RAW)  3(WAW)  4(WAR)  5(RAW)
 7 needs  3(RAW)  6(RAW)
```

读第 2 段：

- `15x28x16`：输入 15 行，其中 1 行是 halo。
- 第 3 条是 `pt1`（上面补一行零），第 6 条是 `pt0`：第二块不在图片上缘，不能补零。
- `+relu`：免费的 ReLU。

读第 3 段：

- `5 needs 3(WAR)`：第二块的输入要放在 0x0000，但第一块的卷积还在读那里。
- 如果第二块放在别的地址，指令 5 就能和指令 3 **同时**执行。下一章就要利用这一点。

想看完整 CNN 的反汇编，执行：

```bash
./build/tnc models/cnn.tgraph --dump-asm
```

---

## 6. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 只考虑 RAW | 偶尔出错，而且很难重现 | 三种都要处理 |
| 成本模型与 codegen 各写一份公式 | 估计与现实越差越远 | 共用 `compute_shape` |
| Add 的两个倍率对调 | 残差结果轻微错误，准确率略降 | 检查链条是第几个输入；逐位一致测试 |
| 比较地址时忘了 SPM 与 DRAM 是两个空间 | 产生一堆不存在的依赖 | 内存范围要带着「哪一种内存」 |

---

## 7. 练习

1. 指令 A 写 `[0, 100)`，指令 B 读 `[100, 200)`。需要等吗？
2. 第 6 条指令依赖第 3 条（WAW）。如果少了这个等待，在我们的硬件上会出错吗？
3. 动手：执行 `./build/tnc models/mlp.tgraph --dump-asm`，数一数 fc1 有几条载入权重的指令。

<details>
<summary>答案</summary>

1. 不用。范围是左闭右开，100 不属于 A。差一错误在这里特别常见。
2. 不会。第 3、6 条都在 MXU 上，而同一个引擎本来就会照顺序执行。所以下一章只需要为**不同引擎**之间的依赖加上等待。
3. fc1 有 128 个输出通道。成本模型选了每块 16 个通道，所以有 128 / 16 = **8 条** `1x12544B` 的载入（12544 = 16 × 784），再加上 8 条载入参数表。

</details>

---

## 本章小结

- codegen 是照模板填空，难的决定都在前面做完了。
- 依赖有三种：RAW 是真的，WAR 和 WAW 只是抢地址。
- 依赖从最终地址推导，最可靠。

> **面试时可以这样说**：「codegen 对每个 tile 产生 load、compute、store，与 cost model 共用同一套形状计算。依赖分析直接基于最终的 SPM 与 DRAM 地址区间，涵盖 RAW、WAR、WAW。」

上一章：[第 09 章](../ch09_tiling/README.md)　｜　下一章：[第 11 章　调度](../ch11_schedule/README.md)
