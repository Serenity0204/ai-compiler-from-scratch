# 第 09 章　切块（Tiling）

> **这一章你会得到**：把放不进 32 KB 的计算切成小块，并自动找出好的切法。  
> **对应代码**：[`tiling.h`](tiling.h)、[`tiling.cpp`](tiling.cpp)  
> **Demo**：`./build/ch09_tiling`（源码 [`demo.cpp`](demo.cpp)）

---

## 1. 为什么需要这一步？

`conv3+add+relu3+pool1` 这组，光是输入就有 28 × 28 × 16 = 12,544 字节，还要加上另一个残差输入、权重、输出……MLP 的权重更是有 100,352 字节。SPM 只有 32,768。

放不下就切小：**一次算一小块输出，算完写回去，再算下一块。** 每一小块叫一个 **tile**。

> **类比**：蛋糕太大放不进烤箱，就分几盘烤。

但切块不只是「切开」。每一块需要哪些输入？切多大最好？这一章回答这两个问题。

---

## 2. 从输出往回推

直觉会想「把输入切成几块」。但正确的做法是反过来：**先切输出，再推算需要什么输入。**

因为卷积的窗口会看到隔壁几行。如果先切输入，边界那几行输出就没人算得出来。

![halo](images/ch09_halo.svg)

用第 03 章的公式，已知要输出第 `[o0, o1)` 行：

```cpp
int first = o0 * stride - pad;                 // may be negative: that part is padding
int last = (o1 - 1) * stride - pad + kernel;   // one past the last row; may exceed the input
i0 = std::max(first, 0);
i1 = std::min(last, in_height);
pad_top = i0 - first;
```

`[a, b)` 表示包含 a、不包含 b，跟 C++ 的 `for (i = a; i < b; i++)` 一致。

**手算图中的第 2 块**，pool1 要输出 [4, 8)：

1. pool1（kernel 2，stride 2，pad 0）：first = 8，last = 7×2+2 = 16 → 需要 [8, 16)。
2. relu3、add 一对一 → 还是 [8, 16)。
3. conv3（kernel 3，stride 1，pad 1）：first = 8−1 = 7，last = 15−1+3 = 17 → 需要 [7, 17)。

多出来的第 7 行与第 16 行叫 **halo（光环）**，相邻的 tile 也会用到，所以会被重复载入。

如果是第一块，first = −1。第 −1 行不存在，于是 `i0 = 0`，`pad_top = 1`，告诉硬件「上面有一行是补零」。**只有真正在图片边缘的 tile 才有 padding**，这是最容易写错的地方。

对一整组融合的运算，就是从最后一个运算往前，一个个套用：

```cpp
for (int k = static_cast<int>(group.nodes.size()) - 1; k >= 0; k--) {
  const Node& n = g.nodes[group.nodes[k]];
  NodeTile& t = tiles[k];
  t.out = out;
  t.in = out;  // correct for element-wise ops
  ...
  out = t.in;  // what this op reads is what the previous op has to produce
}
```

---

## 3. 两个可以切的方向

**切高度（h）**：每块几行。权重每块都一样，载入一次就能重复使用，代价是 halo。

**切输出通道（c）**：每块算几个输出通道。每个通道只需要自己的权重，所以**权重也跟着被切小**。MLP 的 `fc1` 权重有 100 KB，只能靠这个。代价是输入要一直留着，或重新载入。

通道数以 16 为单位来切，因为矩阵阵列刚好 16 列，切成 10 会有 6 列闲着。

我们不切宽度，也不切输入通道，这样简单很多。代价是：如果全连接层的输入特征多到连一个输出通道都放不下，编译器会直接报错。

### 两层循环，谁在外面？

同时切 h 和 c 时，顺序有差别：

- **通道在外**：固定一批权重，扫过所有行。权重只载入一次。
- **高度在外**：固定一批输入，扫过所有通道。输入只载入一次。

哪个好取决于谁比较大，所以两种都试。

### 相同的东西不要重复载入

```cpp
auto it = loaded.find(key);
if (it != loaded.end() && it->second.second == tile_index - 1) {
  it->second.second = tile_index;
  plan.buffers[it->second.first].last_tile = tile_index + extra;
  return it->second.first;
}
```

如果上一个 tile 已经载入了**完全相同**的东西，就延长它的生命，不再载入一次。

---

## 4. SPM 地址：上一章的规划器再用一次

每个 tile 需要几个缓冲区：输入、权重、参数表、输出。每个缓冲区都有大小与生命周期（第几个 tile 到第几个 tile），这不就是上一章的问题吗？

```cpp
for (const SpmBuffer& b : plan.buffers) blocks.push_back({"", b.bytes, b.first_tile, b.last_tile, -1});
plan.spm_bytes = plan_memory(blocks, MemStrategy::GreedyBySize);
```

### 双缓冲的伏笔

如果打开 `double_buffer`，每个缓冲区的生命会**故意多延长一个 tile**：

```cpp
int extra = double_buffer ? 1 : 0;  // keep buffers one tile longer: see ch09_tiling/README.md
```

于是相邻两个 tile 的数据必定放在不同地址。这让 DMA 可以在计算第 1 块的同时，载入第 2 块而不会互相踩到。规划器完全不知道什么是双缓冲，我们只是改了输入，它就自动排出来了。真正的好处在第 11 章才会显现。

---

## 5. 切多大最好？

![取舍](images/ch09_tradeoff.svg)

- **太大**：块数少，引擎之间没办法重叠工作。
- **太小**：halo 变多，每次搬运和计算的 32 cycles 启动开销也变多。

最佳点在中间，而且每一层都不同。所以编译器**把所有合理的切法都试一遍**，用**成本模型（cost model）** 估计时间，挑最低的：

```cpp
TilingPlan plan = build_tiling(g, group, hw, h, c, channels_outer, double_buffer);
if (plan.spm_bytes > hw.spm_bytes) continue;
if (!found || plan.estimated_cycles < best.estimated_cycles) best = plan;
found = true;
```

成本估计很简单：把每个引擎的工作量加起来。

- 不重叠时：三个引擎的时间**相加**。
- 重叠时：由**最忙的引擎**决定，再加上启动流水线的一块。

它只是估计。例如 conv2 那组估计 8458 cycles，实际会受前后的组影响。成本模型不需要精确，只要能**排出正确的先后**就够用了。

---

## 6. 跑起来

```bash
./build/ch09_tiling
```

```
== 1. Which rows does each op of a tile need? ==
tile 0:  pool1 out [0,4)  relu3 out [0,8)  add out [0,8)  conv3 out [0,8)  <- input rows [0,9)
tile 1:  pool1 out [4,8)  relu3 out [8,16)  add out [8,16)  conv3 out [8,16)  <- input rows [7,17)
tile 2:  pool1 out [8,12)  relu3 out [16,24)  add out [16,24)  conv3 out [16,24)  <- input rows [15,25)
tile 3:  pool1 out [12,14)  relu3 out [24,28)  add out [24,28)  conv3 out [24,28)  <- input rows [23,28)

== 2. Tile height is a trade-off (conv2 + relu2, double buffering) ==
    rows  tiles   scratchpad estimated cycles
      28      1      27584 B            10664
      14      2      28480 B            10872
       7      4      19520 B            10006
       4      7      11456 B             8981
       2     14       8320 B             8458
       1     28       6080 B             8909

== 3. What the search picks ==
  conv1+relu1              14 tiles of 2 rows x 16 channels,  2352 B, estimated 8237 cycles
  conv2+relu2              14 tiles of 2 rows x 16 channels,  8320 B, estimated 8458 cycles
  conv3+add+relu3+pool1    14 tiles of 1 rows x 16 channels, 10560 B, estimated 8646 cycles
  conv4+relu4+pool2        14 tiles of 1 rows x 16 channels,  7456 B, estimated 4531 cycles
  conv5+relu5+gap           4 tiles of 1 rows x 16 channels, 12768 B, estimated 5382 cycles
  fc                        1 tiles of 1 rows x 10 channels,   848 B, estimated 269 cycles

== 4. Smaller scratchpads ==
  64 KB: 31891 cycles
  32 KB: 31891 cycles
  16 KB: 32122 cycles
   8 KB: 44464 cycles
   4 KB: 206005 cycles
```

- 第 1 段和手算一致。最后一块只有 2 行，因为 14 不能被 4 整除。
- 第 3 段：每一层自动选了不同的切法。
- 第 4 段很精彩：SPM 从 64 KB 砍到 16 KB，几乎没有变慢。8 KB 开始变慢，4 KB 时慢了 6.5 倍。

最后这个实验叫**设计空间探索（design space exploration）**：硬件团队就是用编译器加模拟器来决定芯片要放多少内存。对我们这个 CNN 来说，16 KB 就够了。

---

## 7. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 每个 tile 都加 padding | tile 交界处出现错误的行 | 只有碰到图片边缘才有 `pad_top` |
| 忘了最后一块比较小 | 写到输出范围外面 | `std::min(h + tile_h, full.h)` |
| 忘了 halo | 交界处的几行算错 | 从输出往回推 |
| 只用整除的切法测试 | 有余数的情况从没测到 | 随机模型测试 |

---

## 8. 练习

1. 一个 5×5 卷积（stride 1、pad 2），输入高 20，输出切成每块 5 行。第 2 块需要输入的哪几行？
2. 为什么切输出通道时，输入通道没有跟着变少？
3. 同一层切成每块 14 行或每块 1 行，各会重复载入几行输入？（3×3 卷积，pad 1，高 28）

<details>
<summary>答案</summary>

1. 输出 [5, 10)：first = 5−2 = 3，last = 9−2+5 = 12 → 输入 [3, 12)，共 9 行。
2. 卷积的每个输出通道都要看**所有**输入通道。
3. 14 行：两块各需要 15 行，共 30 行，重复 2 行。1 行：中间 26 块各需要 3 行，头尾各 2 行，共 82 行，重复 54 行，差不多是搬了三遍。

</details>

---

## 本章小结

- 先切输出，再往回推输入，多出来的边缘叫 halo。
- 可以切高度与输出通道，两种循环顺序都试。
- SPM 地址由同一个内存规划器安排。
- 用成本模型搜索最佳切法。

> **面试时可以这样说**：「tiling 从 output region 反向推导每个算子的 input region，处理 halo 和边界 padding。搜索 tile 高度、输出通道数和循环顺序，由 cost model 选择，并把 SPM 分配化为同一个内存规划问题。我还扫了 SPM 大小，发现 16 KB 只比 32 KB 慢不到 1%。」

上一章：[第 08 章](../ch08_memory/README.md)　｜　下一章：[第 10 章　代码生成](../ch10_codegen/README.md)
