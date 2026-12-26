# 第 11 章　调度：让三个引擎同时忙

> **这一章你会得到**：图级排序、双缓冲、列表调度，让 MXU 的忙碌时间从 64% 提升到 95%。  
> **对应代码**：[`scheduler.h`](scheduler.h)、[`scheduler.cpp`](scheduler.cpp)  
> **Demo**：`./build/ch11_schedule`（源码 [`demo.cpp`](demo.cpp)）

---

## 1. 为什么需要这一步？

第 07 章之后，CNN 要 44,581 cycles，而 MXU 只有 64% 的时间在工作，其他时间都在等数据。

三个引擎本来可以同时工作。**调度（scheduling）** 就是决定「谁先谁后」，让它们尽量重叠。

它发生在两个层次：

| 层次 | 排什么 | 目标 |
|---|---|---|
| **图级** | 哪一组运算先做 | 少占内存 |
| **指令级** | 哪一条指令先发 | 少等待，缩短时间 |

---

## 2. 图级调度：换个顺序，就少占内存

![执行顺序](images/ch11_order.svg)

拓扑顺序通常不只一种。只要输入都准备好了，先做哪个都合法，但**同时活着的数据量**不同。

窍门是：**把一条支路做到底，让大块数据尽快死掉，再开始另一条。**

> **类比**：一次把一道菜做完再开始下一道，料理台上就不会堆满半成品。

### 怎么找到最好的顺序？

n 个任务最多有 n! 种顺序，10 个就有 360 万种。但有个关键观察：

> 接下来会怎样，只取决于「**哪些已经做完**」，跟它们是用什么顺序做完的无关。

所以只需要记住每个「已完成集合」的最低峰值，这就是**动态规划（dynamic programming）**。集合只有 2ⁿ 个，10 个任务是 1024 个，瞬间算完。

集合用一个整数表示：第 t 个 bit 是 1，代表任务 t 完成了。

```cpp
int64_t peak = std::max(best[s], alive + new_bytes(tasks, size, done, t));
size_t next = s | (size_t{1} << t);
if (peak < best[next]) {
  best[next] = peak;
  last[next] = t;
}
```

`new_bytes` 是「做 t 要多占几个字节」，通常就是 t 的输出大小 `size.at(tasks[t].output)`。只有一种例外：那块内存早就有了，就是 0。第 19 章的多头 attention，好几个 head 会一起写进同一块，才会碰到。

意思是「从状态 s 再做 t，峰值是『以前的峰值』与『现在活着的 + t 的输出』两者较大的那个」。`last` 记录怎么走到这里，最后倒着走回去，就得到整个顺序。

超过 16 组时 2ⁿ 会太大，改用贪心：每次选「做完后活着的数据最少」的那个。

> 诚实地说：我们的 CNN 几乎是一条直线，融合后只有一种合理的顺序，所以图级调度对它没有帮助。分支很多的模型才看得出效果，所以 demo 另外用了一张小图。

---

## 3. 指令级：先加上「等待」

第 10 章找出了所有依赖。同一引擎的指令会自动照顺序，所以**只有跨引擎的依赖**需要写成 `wait`。

但不需要每个依赖都写。例如：

- 指令 X 等「DMA 前 5 条」，就已经包含「前 3 条」。
- 我等了 MXU 的某条，而它等过 DMA 前 5 条，那我就不用再等那 5 条。

所以编译器为每条指令记住一个 **vector clock**：「我开始时，每个引擎**保证**完成了几条」。只有不够时才补上等待：

```cpp
if (need[k] <= clock.done[k]) continue;  // already guaranteed
```

CNN 的 2773 个跨引擎依赖，最后只需要 223 个等待。

---

## 4. 双缓冲（double buffering）

光是加上等待、让引擎并行，只从 44,581 进步到 42,949。为什么这么少？

因为第 1 块的输入和第 0 块**放在同一个地址**。第 0 块还在算，DMA 就不能载入第 1 块。这正是上一章说的假依赖。

解法是准备两份台面，轮流使用（也叫 **ping-pong buffer**）：

![双缓冲](images/ch11_pingpong.svg)

实现上，第 09 章已经埋好伏笔：让每个缓冲区多活一个 tile，内存规划器就会自动把相邻的 tile 放到不同地址。

相邻的两**组**也一样：奇数组的地址从 SPM 的另一端排起（codegen 的 `mirror`），这样前一组收尾时，下一组就能开始载入。

---

## 5. 列表调度（list scheduling）

有了双缓冲还不够！看这个反直觉的结果：

| 设定 | cycles |
|---|---|
| 没有双缓冲，照原顺序 | 42,949 |
| **有双缓冲，照原顺序** | **52,569**（更慢！） |
| 有双缓冲，重新排序 | 31,891 |

原因是 DMA 会照着顺序执行。原本的顺序是「载入 0、计算 0、存回 0、载入 1……」，DMA 会**卡在「存回 0」**，等计算 0 完成，即使「载入 1」根本不需要等。双缓冲切得更碎，开销变多，却没有得到重叠的好处。

所以要把「载入 1」**提前**到「存回 0」之前。

### 算法

列表调度是业界最经典的指令调度算法，每一步都问：

1. 哪些指令的依赖都已经排好了？（**ready list**）
2. 它们各自最早什么时候能开始？
3. 选最早能开始的。同时有几个的话，选**最重要**的。

「重要」的定义是**关键路径（critical path）**：从这条指令到程序结束，最长还有多少 cycles。路越长，越不能拖。

```cpp
for (int i = n - 1; i >= 0; i--) {
  for (int u : users[i]) priority[i] = std::max(priority[i], priority[u]);
  priority[i] += instr_cycles(hw, program[i]);
}
```

从后往前算一遍就好：我的长度 = 用到我的人之中最长的 + 我自己的时间。

选择的部分：

```cpp
int64_t start = std::max(ready_at[i], engine_free[engine_of(program[i].op)]);
bool better = start < best_start || (start == best_start && (priority[i] > priority[best] ||
                                                             (priority[i] == priority[best] && i < best)));
if (r == 0 || better) {
  pick = r;
  best_start = start;
}
```

`i` 是现在看的指令，`best` 是目前最好的那一条，两个都来自「已经准备好」的名单 `ready`，`r` 是名单里的位置。三层规则：先比开始时间，一样早就比优先级，再一样就照原本的顺序，所以每次编译的结果都相同。为什么要特别留一份名单？第 21 章的 GPT-2 有上万条指令，每次都从头看一遍会太慢。

### 手算一次

两个 tile，L = 10，C = 20，S = 10 cycles，已经有双缓冲。优先级：L 是 40（10+20+10），C 是 30，S 是 10。

| 步骤 | 可选的（最早开始时间） | 选择 | 执行时间 |
|---|---|---|---|
| 1 | L0(0)、L1(0) | L0 | DMA 0–10 |
| 2 | C0(10)、L1(10) | L1，优先级 40 > 30 | DMA 10–20 |
| 3 | C0(10)、C1(20) | C0 | MXU 10–30 |
| 4 | S0(30)、C1(30) | C1，优先级 30 > 10 | MXU 30–50 |
| 5 | S0(30) | S0 | DMA 30–40 |
| 6 | S1(50) | S1 | DMA 50–60 |

总共 60 cycles。照原顺序则是 80。

### 它不保证最佳

最佳的指令调度同样是 NP-hard。列表调度是**启发式（heuristic）**算法：通常很好，偶尔反而变差。所以我们最后比较一次，取较快的：

```cpp
bool better = simulate_timing(hw, reordered).total_cycles <= simulate_timing(hw, in_order).total_cycles;
return better ? reordered : in_order;
```

---

## 6. 跑起来

```bash
./build/ch11_schedule
```

```
== 1. Graph level: two branches ==
  A C B D E  peak 210
  A B C D E  peak 120

== 2. Instruction level: the CNN ==
  double buffer no   serial      41 instructions   44581 cycles  MXU busy 63.8%
  double buffer no   in-order    41 instructions   42949 cycles  MXU busy 66.2%
  double buffer yes  in-order   260 instructions   52569 cycles  MXU busy 57.4%
  double buffer yes  list       260 instructions   31891 cycles  MXU busy 94.6%

== 3. How many waits are really needed? ==
  dependencies between engines: 2773, waits emitted: 223
```

加上目录参数会画出真正的时间轴，深浅色交替代表不同的组：

![四种排法](images/ch11_cnn_timelines.svg)

第 1 种图里 MXU 有很多空隙。第 4 种几乎填满，MXU 忙碌 94.6%，已经很接近极限：不管怎么排，MXU 本身的工作量（约 30,180 cycles）都省不掉。

---

## 7. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 重排之后忘了重新计算 `wait` | 等到错误的指令，或死锁 | 先排序，再 `insert_waits` |
| 只做双缓冲，不重排指令 | 反而更慢 | 两者要一起用 |
| 重排时漏掉 WAR、WAW | 数据被提早覆盖 | 三种依赖都保留，最后通过竞态检查 |
| 只看引擎忙碌率 | 忙着做没必要的事也算忙 | 看总 cycles |

---

## 8. 练习

1. 在手算的例子里，把 C 改成 5 cycles（L、S 仍是 10），瓶颈换成谁？总时间的下限是多少？
2. 为什么 DP 的状态只需要「哪些做完了」？举一个会让这个性质失效的例子。
3. 动手：执行下面两个命令，比较最后的 cycles。

```bash
./build/tnc models/cnn.tgraph --sched in-order
./build/tnc models/cnn.tgraph --sched list
```

<details>
<summary>答案</summary>

1. DMA：L、S 总共要 4 × 10 = 40 cycles，所以怎么排都至少 40（实际上还要加上中间等 C 的时间）。这时再加快 MXU 也没用，得减少搬运或加快 DMA。
2. 活着的数据只由「谁做完了」决定。若内存会因为碎片化而浪费，那么之前的顺序就会影响现在的布局，状态就不够用了。
3. 分别是 52,569 与 31,891。

</details>

---

## 本章小结

- 图级调度换运算顺序，降低内存峰值；小规模用 DP 求最佳解。
- 双缓冲用空间消除假依赖，列表调度把载入提前，两者缺一不可。
- 只在必要时加等待，并用 vector clock 去掉多余的。

> **面试时可以这样说**：「我做了两级调度：图级用 bitmask DP 最小化峰值内存；指令级用 critical path 为优先级的 list scheduling，搭配 double buffering，让 MXU 利用率从 64% 提升到 95%。同步用计数器加 vector clock 化简，2773 个依赖只需 223 个 wait。」

上一章：[第 10 章](../ch10_codegen/README.md)　｜　下一章：[第 12 章　Runtime](../ch12_runtime/README.md)
