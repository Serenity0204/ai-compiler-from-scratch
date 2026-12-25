# 第 08 章　内存规划

> **这一章你会得到**：决定每块数据住在哪个地址，把 112 KB 的需求降到 28 KB。  
> **对应代码**：[`memory_planner.h`](memory_planner.h)、[`memory_planner.cpp`](memory_planner.cpp)  
> **Demo**：`./build/ch08_memory`（源码 [`demo.cpp`](demo.cpp)）

---

## 1. 为什么需要这一步？

普通 C++ 程序用 `new` 或 `malloc` 跟系统要内存。AI 编译器通常不这样做：

- 模型的每个中间结果**多大、何时出现、何时没用**，编译时全部知道。
- 加速器上可能根本没有 `malloc`。
- 提前排好，就能找到比临时分配更好的方案，而且执行时零开销。

所以编译器只要一大块连续内存（叫 **arena**），然后为每块数据决定一个**偏移（offset）**。这叫**静态内存规划（static memory planning）**。

> **类比**：安排会议室。每个会议知道时间和人数，时间不冲突的会议可以共用同一间。

---

## 2. 生命周期分析（liveness analysis）

![生命周期](images/ch08_liveness.svg)

一个值「活着」的期间，是从**被写入**到**最后一次被读取**。

两块数据的时间没有重叠，就能共用地址。判断两个区间有没有重叠，只要一行：

```cpp
static bool alive_together(const MemBlock& a, const MemBlock& b) {
  return a.first <= b.last && b.first <= a.last;
}
```

意思是「a 开始时 b 还没结束，而且 b 开始时 a 还没结束」。

规划器只需要这五个信息：

```cpp
struct MemBlock {
  std::string name;
  int64_t size = 0;
  int first = 0;        // first time step at which the block is alive
  int last = 0;         // last time step at which it is alive (inclusive)
  int64_t offset = -1;  // result of planning
};
```

它完全不知道什么是神经网络，所以**同一个规划器可以用两次**：安排 DRAM 里的中间结果（时间单位是「第几组」），以及下一章安排 SPM（时间单位是「第几个 tile」）。

---

## 3. 三种策略

把时间画成横轴，地址画成纵轴，每块数据就是一个**宽度固定、只能上下移动的长方形**。目标是让整体高度最低，很像俄罗斯方块。

![三种摆法](images/ch08_toy_plans.svg)

这张图是程序自己画出来的。三种策略是：

**naive**：每块都用新地址，完全不重复利用。

**first-fit（按时间）**：按照出现的先后，一个个放进最低的空位。

**greedy-by-size（按大小）**：先放最大的，再放小的。

### 为什么先放大的比较好？

看图中间那张。A、B、C 先出现，占住了最下面。等到 A 离开，留下 80 的空位，但 D 需要 96，**差一点点塞不进去**，只能叠在最上面。

这种「总空间够，但被切碎了用不了」叫做**碎片化（fragmentation）**。

greedy-by-size 先放 D 和 E。A 在 D 出现之前就结束了，可以住同一个地址；C 和 E 也是。最后小小的 B 叠在上面。

> **类比**：装行李箱时，先放鞋子和大衣，袜子最后随便塞。

---

## 4. 代码：找最低的空位

所有策略的核心是同一个函数：

```cpp
int64_t candidate = 0;
for (const MemBlock* o : obstacles) {
  if (candidate + block.size <= o->offset) break;  // the gap before this obstacle is enough
  candidate = std::max(candidate, align_up(o->offset + o->size, alignment));
}
return candidate;
```

`obstacles` 是「时间上有重叠的、已经放好的块」，按地址从低到高排列。从地址 0 开始往上看：

- 如果在碰到下一个障碍物之前放得下，就放这里。
- 否则跳到障碍物的上面，继续看。

**手算**：障碍物在 [0, 96) 与 [160, 200)，想放大小 80 的块。

1. candidate = 0，0 + 80 ≤ 0？不行，跳到 96。
2. candidate = 96，96 + 80 = 176 ≤ 160？不行，跳到 200 → 对齐到 16 的倍数 → 208。
3. 没有障碍物了，答案是 208。

三种策略的差别**只在放置的顺序**：

```cpp
if (strategy == MemStrategy::GreedyBySize) {
  std::stable_sort(order.begin(), order.end(),
                   [](const MemBlock* a, const MemBlock* b) { return a->size > b->size; });
}
```

`stable_sort` 会让一样大的块保持原来的顺序，这样每次编译的结果都相同。编译器的输出必须是**可重现的**。

**对齐（alignment）**：起始地址都取 16 的倍数，因为硬件一次读 16 字节。`align_up(200, 16) = 208`。

---

## 5. 怎么知道已经够好？

寻找真正的最佳解是 **NP-hard** 问题：块一多，就没有已知的快速方法可以保证最佳。

但我们可以算一个**下界（lower bound）**：在每个时刻，把活着的块加起来，最大的那个数就是「无论如何都至少要这么多」。

```cpp
for (const MemBlock& at : blocks) {
  int64_t alive = 0;
  for (const MemBlock& b : blocks) {
    if (b.first <= at.first && at.first <= b.last) alive += align_up(b.size, alignment);
  }
  worst = std::max(worst, alive);
}
```

如果结果**等于下界**，就证明它是最佳解，不用再找了。「拿下界来评价自己」是一个很值得学的习惯。

---

## 6. 跑起来

```bash
./build/ch08_memory
```

```
== 1. Five blocks ==
  A  80 B |### .  .  . |
  B  16 B |######### . |
  C  80 B |###### .  . |
  D  96 B | . #########|
  E  96 B | .  . ### . |
  naive               368 B  offsets: A@0 B@80 C@96 D@176 E@272
  first-fit           368 B  offsets: A@0 B@80 C@96 D@176 E@272
  greedy-by-size      208 B  offsets: A@0 B@192 C@96 D@0 E@96
  lower bound         208 B

== 2. Activations of the CNN ==
without fusion:
  naive            112192 B  offsets: (16 blocks)
  first-fit         38416 B  offsets: (16 blocks)
  greedy-by-size    37632 B  offsets: (16 blocks)
  lower bound       37632 B
with fusion:
  naive             30656 B  offsets: (7 blocks)
  first-fit         29008 B  offsets: (7 blocks)
  greedy-by-size    28224 B  offsets: (7 blocks)
  lower bound       28224 B
```

加上目录参数，例如 `./build/ch08_memory steps/ch08_memory/images`，它会顺便画出 SVG。这是未融合的 CNN：

![CNN 的内存布局](images/ch08_cnn_plans.svg)

- 没有融合时，内存规划把 112 KB 压到 37.6 KB。
- 先融合再规划，只要 28.2 KB。两次都**等于下界**，也就是最佳解。
- `relu1` 是最长的那一条，因为残差连接让它活得特别久。

有趣的是，融合之后 naive 也只要 30.6 KB，规划能省的变少了。优化之间会互相影响，所以第 14 章要把它们一个个打开来测量。

---

## 7. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 生命周期少算一步 | 输出盖掉了还在读的输入 | 输入活到使用它的那一步为止（含） |
| 忘了模型的输出 | host 读结果之前就被覆盖 | 输出的 `last` 延长到最后 |
| 只看大小，不看时间 | 数据互相覆盖，结果随机错误 | 用 `verify_memory_plan` 逐对检查 |

内存规划错误很难从结果反推，所以我们写了独立的检查函数。**它不相信规划器，而是重新检查每一对。**

---

## 8. 练习

1. 用 greedy-by-size 手动放置：P（64，时刻 0–1）、Q（32，时刻 1–2）、R（64，时刻 2–3）。总共要多少？下界是多少？
2. 为什么 Relu 可以「原地」计算（输出直接写在输入的地址），Conv 却不行？
3. 找一个 greedy-by-size **达不到**下界的例子。（提示：可以写个小程序随机找。）

<details>
<summary>答案</summary>

1. 先放 P@0、R@0（时间不重叠），再放 Q：和两者都重叠，放在 64。总共 96。下界：时刻 1 是 64+32 = 96，时刻 2 是 32+64 = 96，所以是最佳解。
2. Relu 的第 i 个输出只需要第 i 个输入，写完就不再需要它。Conv 的每个输出需要附近一圈输入，提早覆盖会害到下一个输出。第 09 章的 tile 里，Relu 与 Add 就是原地计算的。
3. 随机产生 5–6 个块，比较 `plan_memory` 与 `memory_lower_bound`，几十次之内就会出现。注意：这不代表存在更好的摆法，因为下界本身有时也达不到。

</details>

---

## 本章小结

- 编译时就知道所有大小与时间，所以可以提前排好地址。
- 生命周期不重叠 → 可以共用地址。
- 先放大的，能减少碎片化。
- 用下界评价结果，用独立的检查函数保证正确。

> **面试时可以这样说**：「我实现了基于 liveness 的 arena 分配，比较 naive、first-fit 和 greedy-by-size。CNN 的 activation 内存从 112 KB 降到 28 KB，并且等于理论下界。」

上一章：[第 07 章](../ch07_fusion/README.md)　｜　下一章：[第 09 章　切块](../ch09_tiling/README.md)
