# 第 06 章　TinyNPU：我们的加速器与模拟器

> **这一章你会得到**：看懂一颗 AI 芯片，学会它的基本指令，并亲手写一段程序给它跑。  
> **对应代码**：[`isa.h`](isa.h)、[`isa.cpp`](isa.cpp)、[`simulator.h`](simulator.h)、[`simulator.cpp`](simulator.cpp)  
> **Demo**：`./build/ch06_simulator`（源码 [`demo.cpp`](demo.cpp)）

---

## 1. 为什么需要这一步？

前面的优化跟硬件无关。从下一章开始，每个决定都取决于硬件长什么样：能同时算多少？片上内存多大？搬数据多慢？

所以我们先停下来，把目标芯片彻底看懂。

![TinyNPU](images/ch06_chip.svg)

---

## 2. 五个部件

**DRAM**：又大又慢。模型权重、输入、输出都放在这里。

**SPM（Scratchpad Memory）**：32 KB，又小又快。它和 CPU 的 cache 有一个关键差别：

| | cache | scratchpad |
|---|---|---|
| 谁决定放什么？ | 硬件自动猜 | **软件明确指定** |
| 好处 | 程序员不用管 | 电路简单省电，速度可预测 |
| 坏处 | 猜错就慢 | 编译器要做很多功课 |

AI 的计算模式在编译期就完全知道，不需要猜。所以 AI 芯片偏爱 scratchpad，**把困难从硬件搬到编译器**。这正是 AI 编译器这份工作存在的原因。

**DMA**：唯一能碰 DRAM 的引擎。每 cycle 搬 8 字节，而且每次启动要先付 32 cycles。所以**搬一次 1000 字节，比搬十次 100 字节划算**。

**MXU**：算力担当，256 个乘加单元。

**VPU**：一次处理 16 个元素，负责相加、ReLU、池化。

---

## 3. 矩阵阵列怎么一次做 256 个乘加？

![systolic array](images/ch06_systolic.svg)

想象 16 行 16 列的小工人，每人手里拿一个权重：

- **一行**对应一个输入通道。输入从左边进来，沿路分给整行的人。
- **一列**对应一个输出通道。每个人把「输入 × 自己的权重」加到上面传下来的数字，再往下传。
- 从最下面流出来的，就是 16 个输出通道的部分和。（[第 25 章](../ch25_systolic/README.md)会一个周期一个周期看它怎么流，并且写成电路。）

妙处在于：**一份输入数据被 16 个工人重复使用**，只需从 SPM 读一次。读内存比算乘法耗电得多，所以这种「流动」的设计很省。

每个 cycle 处理「一个像素的 16 个输入通道 → 16 个输出通道」，于是卷积的时间是：

```
启动 32 + 输出高 × 输出宽 × K × K × ⌈输入通道/16⌉ × ⌈输出通道/16⌉
```

`⌈ ⌉` 是无条件进位。**手算**：28×28、3×3、16 → 16 通道：32 + 784 × 9 × 1 × 1 = 7088 cycles。

如果输入通道是 17，就要跑 2 趟，第二趟有 15 行在发呆，时间直接加倍。这就是为什么模型的通道数常常是 16、32、64。

（全连接层就是 1×1 图片上的 1×1 卷积，所以不需要另外的指令。）

---

## 4. 指令集（ISA）

**ISA（Instruction Set Architecture）** 是软件与硬件之间的合约。基础篇只需要七条指令（进阶篇的第 18 章会再加上三条）：

| 引擎 | 指令 | 做什么 |
|---|---|---|
| DMA | `DmaLoad` | DRAM → SPM |
| DMA | `DmaStore` | SPM → DRAM |
| MXU | `Conv` | 卷积 + bias + requantize + clamp |
| VPU | `VecAdd` | 两个 int8 相加（含 rescale） |
| VPU | `VecRelu` | 小于 0 的变 0 |
| VPU | `VecMaxPool` | 最大池化 |
| VPU | `VecAvgPool` | 平均池化 |

所有指令共用一个 `struct Instr`，用不到的字段就放 0：

```cpp
struct Instr {
  Opcode op = Opcode::DmaLoad;
  int32_t wait[kNumEngines] = {0, 0, 0};
  int32_t dram = 0;
  int32_t src = 0;     // first input
  ...
  int32_t clamp_min = -128, clamp_max = 127;  // clamp_min = 0 is a free Relu
  ...
};
```

**注意 `clamp_min`。** 每个输出反正都要夹到 [−128, 127]，把下限改成 0，就免费得到一个 ReLU！下一章的融合会用到它。

DMA 还支持 **strided copy（跳着搬）**：搬 `rows` 段，每段 `row_bytes`，在 DRAM 里相隔 `dram_stride`。只想要某几个通道时会用到。

---

## 5. 同步：三个引擎怎么互相等？

三个引擎**同时**工作，各自按顺序执行自己的指令。那 MXU 怎么知道权重搬到了没？

![同步](images/ch06_sync.svg)

每条指令带三个数字 `wait[DMA]`、`wait[MXU]`、`wait[VPU]`，意思是：

> 「等引擎 e 完成它的前 `wait[e]` 条指令，我才开始。」

每个引擎只要维护一个「我完成了几条」的计数器，硬件非常简单。

**硬件完全信任软件。** 忘了等，它不会报错，只会算出垃圾，而且可能今天对、明天错。所以同步由编译器全权负责（第 11 章）。

---

## 6. 模拟器：两个分开的问题

**问题一：算出什么？** `Simulator::run` 按程序顺序执行每条指令，真的搬动数据、真的计算。`exec_conv` 就是上一章的 int8 卷积，只是数据来自 SPM。

**问题二：花多久？** `simulate_timing` 完全不碰数据，只算时间：

```cpp
int64_t start = finish[e].empty() ? 0 : finish[e].back();  // the engine must be free...
for (int other = 0; other < kNumEngines; other++) {        // ...and all waits satisfied
  int count = in.wait[other];
  if (count == 0) continue;
  ...
  start = std::max(start, finish[other][count - 1]);
}
int64_t cycles = instr_cycles(hw, in);
finish[e].push_back(start + cycles);
```

一条指令的开始时间 =「自己的引擎有空」和「等的人都完成了」两者中较晚的那个。就这么简单。

> **诚实声明**：这是一个**简化的**周期模型。真实芯片还有内存争用、DRAM 换行延迟、指令读取等等。我们的数字适合比较「优化前后」，不代表任何真实产品的速度。
>
> 差多少？硬件篇（第 24 章起，选读）把这颗芯片做成了真的电路，再逐条指令比对：DMA 的公式几乎全对，整个程序慢 21% 到 33%。差最多的是 `Conv`：公式假设权重随时都在，可是电路换一组 16×16 的权重要 16 个周期。结果在[第 31 章](../ch31_rtl_gpt/README.md)。

### 竞态检查（race detection）

问题一是照顺序执行的，那如果忘了写 `wait`，模拟器不就还是算对？所以需要第三个工具 `check_races`。它不是「试跑看看」，而是**证明**：每一对会碰到同一块内存（且至少一个会写入）的指令，必定有先后顺序。

证明的方法叫 **vector clock（向量时钟）**：为每条指令记录「我开始之前，每个引擎至少完成了几条」。

```cpp
bool ordered = clocks[j].done[engine_of(program[i].op)] > position[i];
if (!ordered && conflicts(access[i], access[j])) {
```

它会传递：我等了 B，而 B 等过 A，那我就等于等过 A。

编译器每次产生程序，都必须先通过这个检查才能交货。

---

## 7. 跑起来

```bash
./build/ch06_simulator
```

这个 demo 不用编译器，直接手写五条指令，计算第 03 章那个 3×3 的卷积：

```
== 1. Forgetting to synchronize ==
data race between instructions 0 and 3:
  DMA load     dram:0x00000 -> spm:0x0000  1x9B stride 9
  MXU conv     in:0x0000 3x3x1 wgt:0x0010 prm:0x0020 -> 0x0040 2x2x1 k2 s1 pt0 pl0

== 2. With synchronization ==
cycle   0 -  34  DMA load     dram:0x00000 -> spm:0x0000  1x9B stride 9
cycle  34 -  67  DMA load     dram:0x00010 -> spm:0x0010  1x4B stride 4
cycle  67 - 101  DMA load     dram:0x00020 -> spm:0x0020  1x12B stride 12
cycle 101 - 149  MXU conv     in:0x0000 3x3x1 wgt:0x0010 prm:0x0020 -> 0x0040 2x2x1 k2 s1 pt0 pl0  wait(DMA>=3)
cycle 149 - 182  DMA store    spm:0x0040 -> dram:0x00080  1x4B stride 4  wait(MXU>=1)
result: 16 18 22 24

== 3. What does a big layer cost? ==
784 -> 128 fully connected: load weights 12576 cycles, compute 424 cycles
28x28 conv 16 -> 16:        load weights 320 cycles, compute 7088 cycles
```

看点：

- 第 1 段：没写 `wait`，竞态检查指出是哪两条指令打架。
- 第 2 段：结果又是 16、18、22、24，和解释器一样。
- 这个小例子里大部分时间都花在启动开销上，芯片讨厌零碎的小工作。
- 第 3 段：同一颗芯片，全连接层**被 DMA 卡住**（12576 比 424），卷积**被计算卡住**（320 比 7088）。两种情况需要完全不同的优化策略。

---

## 8. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 以为指令会照程序顺序执行 | 不同引擎之间没有顺序保证 | 写 `wait`，并通过竞态检查 |
| `wait` 写成「第几条」而不是「前几条」 | 差一错误 | `wait[e] = n` 表示前 n 条都完成 |
| 两条指令互相等 | 死锁 | 只能等程序里更早的指令，违反就报错 |
| 用平均速度估算小型搬运 | 忽略 32 cycles 的启动 | 总是用 `instr_cycles` |

---

## 9. 练习

1. 14×14 输出、3×3、输入 16 通道、输出 32 通道的卷积要几个 cycles？（含启动）
2. 搬 1 KB：一次搬完，或分 4 次各搬 256 字节，各要几个 cycles？
3. 动手：把 demo 里 `program[4].wait[MXU] = 1` 删掉会怎样？

<details>
<summary>答案</summary>

1. 32 + 196 × 9 × 1 × 2 = **3560**。
2. 一次：32 + 128 = 160。四次：4 × (32 + 32) = 256，多了 60%。
3. `check_races` 会抛出错误，指出 conv（写 0x40）和 store（读 0x40）之间没有先后顺序。

</details>

---

## 本章小结

- AI 芯片 = 大型乘加阵列 + 由软件管理的小内存 + DMA。
- 搬运有启动成本，计算有「凑满 16」的问题。
- 引擎并行执行，同步由编译器负责，并且要能证明正确。

> **面试时可以这样说**：「目标是一颗模拟的 NPU：16×16 int8 systolic array、32 KB scratchpad、DMA 与向量单元，引擎之间用完成计数器同步。模拟器同时做功能与周期模拟，并用 vector clock 静态证明程序没有 data race。」

上一章：[第 05 章](../ch05_quantize/README.md)　｜　下一章：[第 07 章　算子融合](../ch07_fusion/README.md)
