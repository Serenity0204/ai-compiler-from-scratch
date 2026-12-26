# 第 14 章　全部串起来

> **这一章你会得到**：完整的编译器与 runtime、每个优化的真实贡献，以及怎么把它写进简历。  
> **对应代码**：[`compiler.cpp`](compiler.cpp)、[`tnc.cpp`](tnc.cpp)、[`ch12_runtime/tnrun.cpp`](../ch12_runtime/tnrun.cpp)  
> **Demo**：`./build/ch14_compiler`（源码 [`demo.cpp`](demo.cpp)）

---

## 1. 一条命令，走完全程

```bash
# 编译：PyTorch 导出的模型 → 加速器程序
./build/tnc models/cnn.tgraph -o build/cnn.tnpu

# 执行：200 张测试图片
./build/tnrun build/cnn.tnpu --profile
```

`tnc`（TinyNPU Compiler）的输出，每一行都对应你读过的一章：

```
imported  cnn: 22 nodes
optimized 19 nodes left
          fold-conv-batchnorm: 22 -> 17 nodes
          convert-layout-nhwc: 17 -> 51 nodes
          simplify-transposes: 51 -> 37 nodes
          absorb-flatten: 37 -> 37 nodes
          constant-fold: 37 -> 32 nodes
          dce: 32 -> 18 nodes
          simplify-transposes: 18 -> 18 nodes
          dce: 18 -> 17 nodes
groups
  conv1+relu1                 14 tiles of  2 rows x  16 channels,   2352 B of scratchpad
  conv2+relu2                 14 tiles of  2 rows x  16 channels,   8320 B of scratchpad
  conv3+add+relu3+pool1       14 tiles of  1 rows x  16 channels,  10560 B of scratchpad
  conv4+relu4+pool2           14 tiles of  1 rows x  16 channels,   7456 B of scratchpad
  conv5+relu5+gap              4 tiles of  1 rows x  16 channels,  12768 B of scratchpad
  fc                           1 tiles of  1 rows x  10 channels,    848 B of scratchpad
memory    activations 28224 B (lower bound 28224 B), constants 30288 B
schedule  260 instructions, 31891 cycles
wrote     build/cnn.tnpu
```

`tnrun` 的输出：

```
image 0: predicted 7 (100.0%), label 7
image 1: predicted 2 (100.0%), label 2
image 2: predicted 1 (100.0%), label 1
image 3: predicted 0 (99.8%), label 0
image 4: predicted 4 (100.0%), label 4
accuracy: 200 / 200 = 100.00%
per image: total 31891 cycles, 5532544 MACs, DRAM read 106000 B, written 29866 B
  DMA busy   21881 cycles ( 68.6%)
  MXU busy   30180 cycles ( 94.6%)
  VPU busy    2524 cycles (  7.9%)
```

常用选项：

| 选项 | 作用 |
|---|---|
| `--dump-graph` | 印出优化与量化后的图（第 01、04、05 章） |
| `--dump-asm` | 印出全部指令（第 10 章） |
| `--no-fuse` | 关闭融合（第 07 章） |
| `--mem 策略` | 内存规划：`naive`、`first-fit` 或 `greedy`（第 08 章） |
| `--sched 方式` | 指令调度：`serial`、`in-order` 或 `list`（第 11 章） |
| `--no-double-buffer` | 关闭双缓冲（第 11 章） |
| `--spm 16` | 换成 16 KB 的 SPM（第 09 章） |
| `--emit-mlir 文件` | 输出 MLIR（第 13 章） |
| `--emit-svg 前缀` | 画出内存布局与时间轴 |

---

## 2. 整个编译器，一个函数

所有章节在 `compile_model` 汇合：

```cpp
std::vector<std::string> pass_log = optimize_graph(g);
if (log != nullptr) *log = pass_log;
Graph q = quantize_graph(g, calibrate(g, calibration));
return compile_int8_graph(q, options);
```

而 `compile_int8_graph` 依序做：

| 步骤 | 函数 | 章 |
|---|---|---|
| 1. 融合与切块 | `fuse_ops`、`choose_tiling` | 07、09 |
| 2. 决定组的顺序 | `order_for_memory` | 11 |
| 3. 规划 DRAM | `plan_memory` | 08 |
| 4. 安排常量 | `layout_constants` | 10 |
| 5. 产生并调度指令 | `generate_group`、`schedule_instructions` | 10、11 |
| 6. 最后检查 | `check_races` | 06 |

基础篇完成时大约 5000 行 C++，没有第三方依赖。

---

## 3. 每个优化贡献多少？（消融实验）

**消融实验（ablation study）** 就是把优化一个个打开，看各自的效果。这是评估编译器的标准做法。

```bash
./build/ch14_compiler
```

```
mlp
                                 cycles  speedup DRAM traffic  activations  MXU busy
  baseline                        15595    1.00x     113170 B       1184 B      4.0%
  + operator fusion               15391    1.01x     112786 B        992 B      4.0%
  + memory planning               15391    1.01x     112786 B        912 B      4.0%
  + parallel engines              15391    1.01x     112786 B        912 B      4.0%
  + double buffer, list sched     15374    1.01x     112786 B        912 B      4.9%
  correct: 198 / 200, bit-exact with the interpreter: 20 / 20

cnn
                                 cycles  speedup DRAM traffic  activations  MXU busy
  baseline                        68265    1.00x     266402 B     112192 B     41.6%
  + operator fusion               44581    1.53x     104226 B      30656 B     63.8%
  + memory planning               44581    1.53x     104226 B      28224 B     63.8%
  + parallel engines              42949    1.59x     104226 B      28224 B     66.2%
  + double buffer, list sched     31891    2.14x     135866 B      28224 B     94.6%
  correct: 200 / 200, bit-exact with the interpreter: 20 / 20
```

### CNN：快 2.14 倍

![消融实验](images/ch14_ablation.svg)

- **融合**贡献最大，因为它直接减少搬运。
- **内存规划**没有让它变快，但让内存变小。每个优化有自己的目标，不是都为了速度。
- **双缓冲 + 列表调度**是第二大功臣，虽然搬了更多数据。

### MLP：只快 1%，为什么？

同样的编译器，MLP 几乎没有改善。这不是 bug，而是这个项目最有价值的一课。

`fc1` 的权重有 100,352 字节，光搬它就要约 12,544 cycles。但计算只要 400 左右。看 `MXU busy` 只有 4.9%：**时间都花在搬权重，而每个权重只用一次，怎么排都得搬。**

融合没用（省下的中间结果很小），调度也没用（没有东西可以和它重叠）。真正有效的方法是：

- 更宽的 DRAM 总线（改硬件）
- 权重压缩、剪枝、int4 量化（减少要搬的量）
- 一次处理多张图片（batch），让同一份权重重复使用

> **先找出瓶颈，再选优化。** 面试官听到你能解释「为什么没有变快」，会比听到「快了两倍」更印象深刻。

### 准确率

用完整的 1 万张 MNIST 测试图片：

| 模型 | PyTorch float32 | TinyNPU int8 |
|---|---|---|
| MLP | 97.93% | 97.93% |
| CNN | 99.14% | 99.15% |

---

## 4. 诚实地说明限制

写进简历之前，先知道自己的项目**不能**做什么。面试官一定会问。

- 周期数来自**我们自己写的简化模型**，不是真实芯片。硬件篇（选读）会做出自己的电路来比对（慢 21% 到 33%），但那也只是仿真，没有跟真正做出来的芯片校准过。
- 基础篇只支持 11 种算子、固定形状、batch = 1、单一输入与输出。（进阶篇会加上 Transformer 需要的算子。）
- 比较的基准是「我们自己关掉优化的版本」，不是其他编译器。
- 全连接层不切输入特征，太大的层会报「放不下」。
- MNIST 是很简单的任务，不能代表量化在大模型上的表现。

---

## 5. 怎么写进简历

**中文版：**

> **TinyNPU：C++17 实现的端到端 AI 编译器与 runtime**
>
> - 设计 SSA 图 IR 与 pass manager，实现 Conv-BN 折叠、CSE、布局转换等 8 个优化 pass；支持 per-channel int8 训练后量化，MNIST CNN 准确率 99.15%（浮点为 99.14%）
> - 为自行设计的 NPU（16×16 systolic array、32 KB scratchpad、DMA）实现算子融合、tiling、内存规划与 list scheduling，在自建周期模型上使 CNN 延迟降低 53%，activation 内存减少 75%，矩阵单元利用率由 42% 提升到 95%
> - 建立功能与周期模拟器，用 vector clock 静态检查 data race；以 200 个随机模型做 differential fuzzing，与参考解释器逐位一致
> - 提供 MLIR（linalg）导出，经 LLVM 编译成原生代码并验证结果

**English version:**

> **TinyNPU: an end-to-end AI compiler and runtime in C++17**
>
> - Built an SSA graph IR and pass manager with 8 optimization passes (Conv-BN folding, CSE, layout conversion, ...) and per-channel int8 post-training quantization; MNIST CNN accuracy 99.15% vs. 99.14% in float
> - Implemented operator fusion, tiling, memory planning and list scheduling for a simulated NPU (16×16 systolic array, 32 KB scratchpad, DMA), cutting CNN latency by 53% and activation memory by 75% on its cycle model and raising matrix-unit utilization from 42% to 95%
> - Wrote a functional and cycle-level simulator with a vector-clock race detector; validated the back end by differential fuzzing on 200 random models, bit-exact against a reference interpreter
> - Added an MLIR (linalg) exporter, lowered through LLVM to native code and checked against the interpreter

**请只写你真的能解释的部分。** 如果某一条你讲不出原理，先回去重读那章，或亲手改动那段代码。最好完成至少一个下面的延伸题目，那才是你自己的贡献。

---

## 6. 面试常见问题

<details>
<summary>1. 图级优化和指令级优化有什么不同？</summary>

图级看到的是算子，可以做大改动，例如消掉整个 BatchNorm。指令级看到地址与引擎，适合处理重叠与同步。越早的阶段信息越抽象，改动空间越大；越晚的阶段越接近硬件，估计越准确。
</details>

<details>
<summary>2. 融合一定比较快吗？</summary>

不一定。融合的组越长，SPM 要同时放越多缓冲区，tile 被迫切小，halo 与启动开销就变多。中间结果有多个使用者时也省不到搬运。我的做法是乐观融合，放不下再切掉尾巴；更好的做法是用成本模型比较。
</details>

<details>
<summary>3. 为什么用 scratchpad 而不是 cache？</summary>

AI 的访问模式在编译期已知。软件管理省掉 tag 与替换逻辑，时间可预测；代价是编译器必须负责 tiling、地址分配与数据搬运。
</details>

<details>
<summary>4. RAW、WAR、WAW 有什么不同？怎么消除假依赖？</summary>

RAW 是真的数据流。WAR 和 WAW 只是重复使用了地址，给它们不同的地址就能消除。我的双缓冲就是这样，跟 CPU 的 register renaming 是同一个想法。
</details>

<details>
<summary>5. 内存规划为什么不用最佳解？</summary>

这是 NP-hard 问题。我用 greedy-by-size，并计算每个时刻活跃大小的最大值当下界。在我的 CNN 上结果等于下界，代表已经是最佳。
</details>

<details>
<summary>6. per-channel 量化为什么主要用在权重？</summary>

权重每个输出通道的范围差异很大，而 requantize 本来就是逐输出通道进行，所以没有额外成本。如果激活值也 per-channel，累加不同输入通道时 scale 不同，就不能直接相加。
</details>

<details>
<summary>7. 你怎么确定编译器是对的？</summary>

三个独立的证据：和 PyTorch 比对的参考解释器；要求模拟器与 int8 解释器逐位一致，涵盖所有选项组合与随机模型；还有每个 pass 后的 verifier 与最后的竞态检查。
</details>

<details>
<summary>8. 你遇过最有意思的 bug 或结果？</summary>

可以讲双缓冲单独打开反而更慢（第 11 章），或随机测试发现布局转换的盲点（第 04 章）。请用你自己亲手重现过的经验来回答。
</details>

---

## 7. 接下来可以做什么？

依难度排序，每一个都能让这个项目更像「你的」：

1. **新增一个算子**：LeakyReLU 或 Depthwise Conv，从 Python 导出一路做到指令。
2. **全连接层切输入特征**：分几次累加，解决「放不下」的限制。
3. **融合的成本模型**：比较融合与不融合，选较快的。
4. **更好的内存规划**：用 simulated annealing 或分支定界，和下界比较。
5. **改硬件参数**：做一张「SPM 大小 × DMA 带宽」的热力图，找出性价比最高的设计。
6. **Attention**：加入矩阵乘法（两边都不是常量）与 int8 softmax。进阶篇会带你做，从[第 15 章](../ch15_transformer/README.md)开始。
7. **自己的 MLIR dialect**：把后端改写成 `tnpu` dialect 与 conversion pass。
8. **真实硬件**：把 ISA 换成 Gemmini 的 RoCC 指令，或自己写 RTL。硬件篇（选读）会带你做，从[第 24 章](../ch24_rtl_basics/README.md)开始。

---

## 全书回顾

第 00 章说过一句话：**少搬数据，以及趁搬数据的时候同时做别的事。** 现在回头看：

| 章 | 贡献 |
|---|---|
| 04 图优化 | 少做一些运算 |
| 05 量化 | 每个数字小 4 倍，少搬 |
| 07 融合 | 中间结果不搬 |
| 08 内存规划 | 同一块地方重复用 |
| 09 切块 | 放得下，才能不搬 |
| 11 调度 | 一边搬，一边算 |

你已经从零写出一个完整的 AI 编译器。恭喜！

基础篇到这里结束。想继续的话，进阶篇会让这个编译器学会编译 GPT。

上一章：[第 13 章](../ch13_mlir/README.md)　｜　下一章：[第 15 章　Transformer 全景](../ch15_transformer/README.md)
