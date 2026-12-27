# 第 00 章　AI 编译器在做什么？

> **这一章你会得到**：整个项目的地图、一间「厨房」（帮你记住硬件），以及能编译代码的环境。  
> 这一章不写编译器代码，只要读懂两张图。

---

## 1. 为什么需要 AI 编译器？

你在 PyTorch 里写：

```python
x = relu(bn(conv(x)))
```

短短一行，背后是上百万次乘法和加法。芯片不认识 `conv`，它只认识「从地址 0x40 搬 64 个字节」「启动乘法阵列」这种**指令**。

中间需要一个翻译，这个翻译就是 **AI 编译器（AI compiler）**。它做两件事：

1. **翻译**：把神经网络变成芯片指令。
2. **优化**：让同样的答案算得更快、用更少内存。

第二件事才是重点。来看一个真实的数字，用的是我们这套教程的芯片规格：

| 任务：一个 784 → 128 的全连接层 | 需要的时间 |
|---|---|
| **计算**：10 万次乘加，乘法阵列每个 cycle 做 256 次 | 约 **392** cycles |
| **搬数据**：把 10 万字节的权重从内存搬进芯片，每个 cycle 搬 8 字节 | 约 **12,544** cycles |

（cycle = 时钟周期，芯片的「一个节拍」。）

搬数据花的时间是计算的 **32 倍**！所以 AI 编译器大部分的聪明才智都花在一件事上：**少搬数据，以及趁搬数据的时候同时做别的事**。

请记住这句话，后面每一章都会回到它。

---

## 2. 把加速器想成厨房

![加速器像一间厨房](images/ch00_kitchen.svg)

我们会自己设计一颗小芯片，叫 **TinyNPU**（NPU = Neural Processing Unit，神经网络处理器）。你不需要买任何硬件，我们用 C++ 写一个**模拟器**来扮演它。

| 厨房 | TinyNPU | 特点 |
|---|---|---|
| 仓库冰箱 | **DRAM**（主内存） | 很大，但很远 |
| 跑腿小弟 | **DMA**（Direct Memory Access，数据搬运工） | 负责在冰箱和料理台之间来回搬 |
| 料理台 | **SPM**（Scratchpad Memory，片上内存） | 就在手边，非常快，但只有 32 KB |
| 大炉灶 | **MXU**（Matrix Unit，矩阵单元） | 一次能做 16×16 = 256 个乘加 |
| 切菜板 | **VPU**（Vector Processing Unit，向量单元） | 处理相加、ReLU、池化等零碎工作 |

厨房里有三条规矩，对应硬件的三个限制：

- **只能煮料理台上的食材。** MXU 和 VPU 碰不到 DRAM，数据必须先由 DMA 搬进 SPM。
- **料理台放不下整桌菜。** 数据太大时，要切成小块一批一批做。
- **三个人可以同时工作。** 炉灶在煮第一批时，跑腿小弟可以先去拿第二批。

> **真实世界里有这种芯片吗？** 有，而且是主流思路。Google TPU 的核心也是矩阵阵列；Arm Ethos-U、Berkeley 的开源项目 Gemmini，都是「矩阵阵列 + 由软件管理的片上内存 + DMA」。我们把它缩小到一个人能完全看懂的程度。

---

## 3. 编译器的地图

![一个模型的旅程](images/ch00_journey.svg)

模型从左边进来，经过五站。每一站解决一个问题：

| 站 | 要回答的问题 | 厨房里的说法 |
|---|---|---|
| 前端 | 这个模型有哪些运算？谁的结果给谁用？ | 读懂食谱 |
| 图优化、量化 | 有没有白做的步骤？能不能用更小的数字？ | 删掉多余步骤 |
| 融合、内存规划、切块 | 哪些步骤一气呵成？数据放哪里？ | 安排料理台 |
| 指令、调度 | 每个引擎什么时候做什么？ | 安排每个人的工作顺序 |
| Runtime + 芯片 | 载入编译好的程序，真正执行 | 开火 |

图最下面那条区分非常重要，初学者常搞混：

- **编译期（compile time）**：在你的电脑上做**一次**，慢一点没关系，可以慢慢找最好的方案。
- **运行期（run time）**：每来一张图片就做一次，**必须快**。

AI 编译器的策略就是：**把所有能提前想好的事，都搬到编译期想完。**

---

## 4. 全部章节

| 章 | 主题 | 学完你能说出 |
|---|---|---|
| 00 | 地图与环境 | AI 编译器为什么存在 |
| 01 | [Tensor 与计算图](../ch01_graph/README.md) | IR 是什么，为什么要 SSA |
| 02 | [导入 PyTorch 模型](../ch02_import/README.md) | 模型文件里装了什么 |
| 03 | [参考解释器](../ch03_interpreter/README.md) | 怎么知道编译器没有算错 |
| 04 | [图优化](../ch04_passes/README.md) | 常量折叠、DCE、CSE、Conv+BN 折叠、布局转换 |
| 05 | [int8 量化](../ch05_quantize/README.md) | 小数怎么变成整数，误差从哪来 |
| 06 | [TinyNPU 与模拟器](../ch06_simulator/README.md) | 矩阵阵列怎么工作，周期数怎么算 |
| 07 | [算子融合](../ch07_fusion/README.md) | 什么时候能融合，什么时候不能 |
| 08 | [内存规划](../ch08_memory/README.md) | 生命周期分析，如何重复利用内存 |
| 09 | [切块（tiling）](../ch09_tiling/README.md) | 数据比片上内存大怎么办 |
| 10 | [代码生成](../ch10_codegen/README.md) | 怎么产生指令，怎么找出依赖 |
| 11 | [调度](../ch11_schedule/README.md) | 怎么让三个引擎同时忙 |
| 12 | [Runtime](../ch12_runtime/README.md) | 编译好的文件怎么跑起来 |
| 13 | [连接 MLIR](../ch13_mlir/README.md) | 业界的编译器框架长什么样 |
| 14 | [全部串起来](../ch14_compiler/README.md) | 完整项目、效果测量、怎么写进简历 |

到这里是**基础篇**，已经是一个完整的项目。接着是**进阶篇**，教同一个编译器编译 GPT：

| 章 | 主题 | 学完你能说出 |
|---|---|---|
| 15 | [Transformer 全景](../ch15_transformer/README.md) | GPT 由哪些零件组成 |
| 16 | [Attention 手算一遍](../ch16_attention/README.md) | Q、K、V 各在做什么 |
| 17 | [矩阵乘法上芯片](../ch17_matmul/README.md) | 为什么不用加新硬件就能算矩阵乘法 |
| 18 | [整数的非线性运算](../ch18_nonlinear/README.md) | 只用整数怎么算 softmax、GELU、LayerNorm |
| 19 | [完整的 mini GPT](../ch19_mini_gpt/README.md) | 多头 attention 怎么不搬数据就切开 |
| 20 | [KV cache](../ch20_kv_cache/README.md) | 为什么写下一个字不用全部重算 |
| 21 | [真正的 GPT-2](../ch21_gpt2/README.md) | 1.24 亿个参数怎么放上芯片 |
| 22 | [LLM 量化](../ch22_llm_quant/README.md) | 大模型的 int8 为什么会坏掉，怎么修好 |
| 23 | [性能分析与总结](../ch23_llm_performance/README.md) | 速度被什么限制，roofline 怎么看 |

最后是**硬件篇（选读）**。前面 24 章已经是完整的编译器和 runtime，对电路没有兴趣可以直接跳过。它用 SystemVerilog 把模拟器里的那颗芯片做成真的可以合成的电路，编译器产生的程序不用改就能在上面跑：

| 章 | 主题 | 学完你能说出 |
|---|---|---|
| 24 | [从 C++ 到硬件](../ch24_rtl_basics/README.md) | 时钟、寄存器、流水线、ready／valid |
| 25 | [Systolic array](../ch25_systolic/README.md) | 数据为什么要斜着送进阵列 |
| 26 | [SPM](../ch26_spm/README.md) | 很多人同时要用内存时怎么排队 |
| 27 | [完整的 MXU](../ch27_mxu/README.md) | 七层循环怎么变成电路 |
| 28 | [DMA 与 AXI4](../ch28_dma_axi/README.md) | 芯片怎么和 DRAM 说话 |
| 29 | [VPU](../ch29_vpu/README.md) | 四种指令怎么共用一条路 |
| 30 | [整颗芯片](../ch30_chip/README.md) | 三个引擎怎么一起工作 |
| 31 | [在电路上跑 GPT](../ch31_rtl_gpt/README.md) | 公式和真的电路差多少 |

每一章都有：概念、插图、代码讲解、一个可以跑的 demo、常见错误、练习与答案。

---

## 5. 需要先会什么？

**C++**：会用 `struct`、`std::vector`、`std::string`、`for`、函数、引用（`&`）就够了。偶尔会用 `std::map` 和 lambda，第一次出现时会解释。不会用到模板技巧、多重继承这类东西。

**神经网络**：听过卷积、ReLU、全连接层就行。不需要懂训练，编译器只管「推理」（用训练好的模型算答案）。

**编译器、硬件**：完全不需要。

---

## 6. 准备环境

需要一个支持 C++17 的编译器和 CMake：

```bash
# Ubuntu / Debian / WSL
sudo apt install g++ cmake

# macOS
xcode-select --install && brew install cmake
```

下载项目。`--single-branch` 只下载代码，不下载放在另一个分支的讲解影片（几百 MB）：

```bash
git clone --single-branch https://github.com/Serenity0204/ai-compiler-from-scratch.git
cd ai-compiler-from-scratch
```

在项目根目录编译并测试：

```bash
cmake -S . -B build        # 产生构建文件，放进 build/ 目录
cmake --build build        # 编译
ctest --test-dir build     # 跑所有测试，应该看到 100% tests passed
```

C++ 部分**没有任何第三方依赖**。PyTorch 只用来训练模型，MLIR 只在第 13 章出现，现在都不用装。

### 项目目录

**每一章就是一个文件夹**，教程、代码、demo、插图都放在一起：

```
steps/
  ch01_graph/
    README.md               这一章的教程
    tensor.h  tensor.cpp    这一章实现的模块
    graph.h   graph.cpp
    demo.cpp                这一章的 demo，编译后是 ./build/ch01_graph
    images/                 插图
  ch02_import/ ...
  common/                   几章 demo 共用的小工具、画图
tests/                      自动测试
models/                     训练好的模型与测试图片
project/                    第 01 到 23 章的成品：同样的代码，照一般项目的方式排
```

代码**不重复**：第 07 章要用第 01 章的图，就直接写 `#include "ch01_graph/graph.h"`。看到 include 的路径，就知道它来自哪一章。每一章的模块只会用到前面章节的东西，所以可以照顺序读，不会遇到还没学过的代码。

有两个小例外：

- 第 07 章以后的 demo 会调用第 14 章的完整编译器，因为要量出「打开这个优化之后快多少」。
- 第 03 章的解释器碰到 int8 时，会转交给第 05 章写的函数。读第 03 章时先忽略那一行就好。

**代码后来长大了。** 进阶篇在基础篇的同一批文件里加了功能，所以你打开源码，会看到一些第 15 章以后才讲到的行。它们大多有注释，例如 `// chapter 20`，第一次读可以跳过。文字和影片里的代码，都是现在的版本；碰到这种行，会说明它是哪一章加的。想看没有这些行的版本，可以打开[基础篇完成时的项目](https://github.com/Serenity0204/ai-compiler-from-scratch/tree/79c28a3)。

只想编译某一章：

```bash
cmake --build build --target ch01_graph
./build/ch01_graph
```

读代码时建议**先看头文件**。头文件说「能做什么」，`.cpp` 说「怎么做」。

---

## 7. 小练习

1. 如果 DMA 变快一倍（每 cycle 搬 16 字节），前面那个全连接层会快多少？如果是 MXU 变快一倍呢？
2. 「算出一张图片里卷积输出的大小」应该在编译期还是运行期做？为什么？

<details>
<summary>答案</summary>

1. 如果搬完再算，原本总共是 12544 + 392 = 12936 cycles。DMA 快一倍：6272 + 392 = 6664，快了约 1.94 倍。MXU 快一倍：12544 + 196 = 12740，只快了约 1.5%。**先找瓶颈，再优化**，这是整套教程的基本态度。
2. 编译期。输入图片的大小是固定的，所以每一层的输出大小都可以提前算好，运行时完全不用再想。

</details>

---

下一章：[第 01 章　Tensor 与计算图](../ch01_graph/README.md)
