# 第 30 章　整颗芯片：让三个引擎一起工作

> **选读**：硬件篇（第 24 到 31 章）写给对电路有兴趣的人。跳过它，不影响前面任何内容。  
> **这一章你会得到**：一颗完整的 TinyNPU。它自己从 DRAM 读指令、自己决定什么时候开始，跑完 MLP 和 CNN，每一个字节都和模拟器相同。  
> **对应代码**：[`tinynpu.sv`](tinynpu.sv)、[`registers.sv`](registers.sv)、[`fetch.sv`](fetch.sv)、[`dispatch.sv`](dispatch.sv)、[`chip_device.cpp`](chip_device.cpp)  
> **Demo**：`./build/ch30_chip`（源码 [`demo.cpp`](demo.cpp)）

前面做好了 SPM、MXU、DMA、VPU。它们都会做事，但是谁来告诉它们做什么？

之前的测试里，是 C++ 一条一条把指令塞给引擎。真正的芯片不能这样：CPU 离得很远，来回一次就要几千个周期。芯片必须**自己读程序、自己安排**，做完再通知 CPU。

---

## 1. 全貌

![整颗芯片](images/ch30_chip.svg)

新的部分有三个，都在最上面一排：

1. **寄存器**（[`registers.sv`](registers.sv)）：CPU 写几个数字，说「程序在哪里、有几条、开始」。
2. **取指令**（[`fetch.sv`](fetch.sv)）：从 DRAM 把指令读进来。
3. **派工**（[`dispatch.sv`](dispatch.sv)）：把指令分到三条队，时候到了才放行。

其余全部是前几章的模块，拿来直接用。[`tinynpu.sv`](tinynpu.sv) 只是把它们用线接起来。

---

## 2. CPU 只要写几个寄存器

CPU 和芯片之间用 **AXI4-Lite**。它是第 28 章 AXI4 的小弟弟：每次只读或写一个 32 位的数字，没有 burst。

![寄存器](images/ch30_registers.svg)

C++ 这一边（[`chip_device.cpp`](chip_device.cpp)）就是一个最小的**驱动程序**（driver，操作系统里负责和硬件说话的程序）：

```cpp
  c.write(Register::Program, static_cast<uint32_t>(at));
  c.write(Register::Count, static_cast<uint32_t>(program.size()));
  c.write(Register::Position, static_cast<uint32_t>(position));
  c.write(Register::Start, 1);
  while ((c.read(Register::Status) & 2) == 0) { ... }
```

写程序的位置、写条数、开始，然后一直问「做完了吗？」。这种一直问的方式叫**轮询**（polling）。真正的驱动通常改用**中断**：芯片做完时主动敲门。

---

## 3. 指令放在 DRAM 里

第 27 章把一条指令压成 64 个字节。整个程序就是一长串 64 字节，放在 DRAM 里：

```
  MXU conv     in:0x0850 4x28x1 wgt:0x07c0 prm:0x0700 -> 0x0380 2x28x16 k3 s1 pt0 pl1 +relu  wait(DMA>=3)
  01030002 00000003 00000000 07c00850 03800700 001c0004 00020001 0010001c
  7f000100 00000000 00000000 00000000 00010002 00000000 00000000 00000000
  the program of the CNN: 260 instructions = 16640 bytes
```

试着读第一个字 `01030002`：从右边开始，`02` 是 Conv，`00` 是 per_channel，`03` 是 kernel，`01` 是 stride。

DRAM 要等 24 个周期才回答，所以 `fetch` 会**提前**问 4 条指令。它用的还是第 28 章的老办法：先确定有地方放，才发出请求。

DMA 和 `fetch` 都要读 DRAM，但总线只有一条。怎么知道回来的数据是谁的？AXI 的答案是 **ID**：每个请求带一个号码，答案带着同样的号码回来。我们用 0 代表 DMA，1 代表取指令：

```systemverilog
  assign chosen         = keep ? kept : fetch_ar_valid;  // instructions first: they are short
  assign ar_id          = chosen;
```

`keep` 是为了遵守第 28 章的规则：请求发出去、还没被接受之前，不能改主意。

---

## 4. 为什么要三条队？

最简单的做法是一条队：前面的指令没有开始，后面的就等。但是这样会浪费很多时间：

![三条队](images/ch30_queues.svg)

所以每个引擎有自己的队。指令按程序的顺序进来，分到各自的队里；**同一个引擎的指令保持顺序，不同引擎的指令可以互相超车**。

每条队有 4 个位置。如果 DMA 的队满了，下一条又刚好是 DMA，派工就停下来等。

**会不会死锁**（大家互相等，永远不动）？不会。每条指令只会等程序里**比它早**的指令，而比它早的指令都已经在队里，或者已经完成了。最早的那条一定可以开始，所以永远有人能往前走。

---

## 5. 等待：三个计数器就够了

超车很快，但是加法不能在数据搬进来之前开始。第 10 章的编译器已经把这件事算好了：每条指令写着「要等 DMA、MXU、VPU 各完成几条」。

![等待](images/ch30_wait.svg)

硬件非常简单。每个引擎有一个计数器，完成一条就加 1。每条队的第一条指令，拿自己的三个数字和三个计数器比较：

```systemverilog
      assign fulfilled[other] = count[other] >= waits[16*other+:16];
    assign go_valid[e] = first_valid && (&fulfilled);
```

`&fulfilled` 的意思是「全部都是 1」。

demo 的第一段是只有 4 条指令的程序，可以看到每一条什么时候开始：

```
  waits     start   end   instruction
  0 0 0        37    74   DMA load     dram:0x00000 -> spm:0x0000  1x64B stride 0
  0 0 0        74   111   DMA load     dram:0x00040 -> spm:0x0040  1x64B stride 0
  2 0 0       111   131   VPU add      a:0x0000 b:0x0040 -> 0x0080 1x1x64  wait(DMA>=2)
  0 0 1       131   169   DMA store    spm:0x0080 -> dram:0x00080  1x64B stride 0  wait(VPU>=1)
  the result: 10 11 12 ... 73
```

第 111 个周期，第二个 load 完成，加法在同一个周期就开始，一点都没有浪费。前面的 37 个周期是在读第一条指令。

CPU 或 GPU 常常要在硬件里检查「这两条指令有没有用到同一个地址」，那需要很多比较器。我们让编译器先想好，硬件只要数数。这种分工叫 **decoupled access-execute**（搬数据和计算分开走，靠计数同步），很多真实的 AI 芯片都这样做。

`dispatch` 还多做一件小事：第 20 章的 `position` 寄存器。它在这里把 `position × dram_step` 加到地址上，引擎完全不知道 KV cache 的存在。

---

## 6. 软件一行都不用改

第 12 章的 `Session` 负责载入程序、执行、转换输入输出。它原来直接使用模拟器。现在把「一个加速器需要会什么」写成接口：

```cpp
class Device {
 public:
  virtual ~Device() = default;
  virtual void write_dram(int64_t addr, const void* data, int64_t bytes) = 0;
  virtual void read_dram(int64_t addr, void* data, int64_t bytes) const = 0;
  virtual SimStats run(const std::vector<Instr>& program, int position) = 0;
};
```

模拟器实现它，电路也实现它。换成真正的硬件只要多一个参数：

```cpp
  Session simulator(p), chip(p, make_chip);
```

编译器、程序文件、runtime 都不知道底下换了人。这就是接口的价值。

---

## 7. 跑起来

20 张图片，两个模型，每一张都比较最后的 int8 结果：

```
  mlp: 43 instructions, 20 of 20 images correct, 0 bytes different from the simulator
                simulator      circuit   ratio
      cycles        15374        20390    1.33
         DMA        15155        15565    1.03
         MXU          748         7770   10.39
  cnn: 260 instructions, 20 of 20 images correct, 0 bytes different from the simulator
                simulator      circuit   ratio
      cycles        31891        40080    1.26
         DMA        21881        24266    1.11
         MXU        30180        38426    1.27
         VPU         2524         4289    1.70
```

**一个字节都没有错**，但是比公式慢 26% 到 33%。慢在哪里？

- **MXU**：第 27 章已经看过，换权重的时间没有算进公式。
- **VPU**：单独测试时只慢 6% 到 12%，现在是 70%。因为 SPM 是大家一起用的：MXU 正在读写的时候，VPU 要排队。
- **DMA**：也一样，还要把总线让给取指令。

这就是「单独测」和「一起跑」的差别。

```
  the CNN on the circuit, all 40074 cycles:
  DMA |################################################################.#####.#|
  MXU |########################################################################|
  VPU |.......................##.#.##.#.##.#.##.#.##.#.##########.#####.#.#.#.#|
```

三个引擎几乎一直同时在工作。第 11 章的调度，在真正的电路上也有效。

---

## 8. 换一颗 DRAM

DRAM 是 C++ 写的，所以可以随便换。延迟从 1 个周期到 400 个周期：

```
  latency   cycles
        1    39886
       24    40074
      100    41786
      400    82327
```

延迟从 1 变成 24，几乎没有影响，因为 DMA 会同时发出好几个请求（第 28 章）。到了 400 就不行了：最多只能同时等 8 个请求，8 个都在路上时，DMA 只能发呆。

---

## 9. 一个真正的错

第一次跑随机模型时，24 个里面有一个是错的：

```text
[FAIL] random models
       expectation failed: seed 15: the bytes are different
```

MXU 在第 27 章测了好几百次，全部正确。为什么装到芯片上就错了？找法是这样：

1. **二分法找指令**。只跑前 15 条，比较整个 SPM；对就跑更多，错就跑更少。几次以后找到第 12 条：一个有 33 个输出通道的卷积。
2. **单独跑这一条**。在第 27 章的测试环境里是对的，在芯片上是错的。所以和「旁边有别人」有关。
3. **让每个端口分别变慢**。只有「结果的端口很忙，其他都不忙」的时候才会错。

原因：33 个通道分成 16 + 16 + 1 三组，每组有自己的倍率。电路用一个计数器记「载入了几组、还没用完」。第二组的结果正在排队写出去时，这个计数器还是 1，第三组以为「我的倍率到了」，就开始算。其实那个 1 是第二组的。第三组的前 4 个结果用了错误的倍率。

修正是再加一个计数器，只算「载入了、**还没开始用**」的组数：

```systemverilog
      sets_ready   <= sets_ready + 2'(set_loaded) - 2'(t_step && (&t_last[2:0]));
```

为什么第 27 章的随机测试没有抓到？因为测试让三个端口**一样忙**。结果慢的时候，输入也慢，第三组还来不及开始。现在的测试让每个端口有不同的忙碌程度，旧的电路马上就会失败。

> 教训：随机测试只会找到你「随机到」的情况。每一个可以独立变化的东西，都要让它独立地变。

---

## 10. 面积

```text
circuit                gates   register bits   memory bytes
registers                671             229
fetch                  6,027           2,636
dispatch               7,375           6,765
tinynpu              477,250          45,545         49,152
```

（`python tools/synth.py tinynpu NONLINEAR=0`。第 31 章会再加一个单元，这里先不算。）

整颗芯片大约 48 万个逻辑门，加上 48 KB 的内存（SPM 32 KB，累加器 16 KB）。

指挥的部分全部加起来是 14,000 个门，**不到 3%**。对比之下，现代 CPU 有很大一部分面积花在安排指令上（乱序执行、分支预测）。加速器把安排的工作交给编译器，省下来的面积拿去计算，这是它有效率的一个重要原因。

---

## 11. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 三个引擎共用一条队 | 全部变成串行，双缓冲没有意义 | 每个引擎一条队 |
| 开始时忘了把计数器清零 | 第二次执行时，等待全部「已经满足」，数据还没到就开始算 | `start` 时清零；测试要连续跑很多次 |
| 请求发出后换人 | AXI 不允许，DRAM 会看到两个不同的地址 | 被接受之前保持不变；`axi_rules` 会检查 |
| 用「还没用完」判断「已经准备好」 | 第 9 节的错 | 想清楚每个计数器到底在数什么 |
| 只比较最后的分类结果 | 错几个字节，常常还是猜对数字 | 比较 int8 的每一个字节 |

---

## 12. 练习

1. 指令 A（DMA）、B（MXU，等 DMA 完成 1 条）、C（DMA）、D（VPU，等 DMA 2 条、MXU 1 条）。假设每条都要 10 个周期，队伍都够长。D 什么时候开始？
2. CNN 的程序有 260 条。如果每条用 128 个字节而不是 64 个，要多读几个字节？在 64 位的总线上是几个周期？
3. 第 8 节的 DRAM，延迟 400，最多同时 8 个请求，每个请求 256 个字节。最高速度是每个周期几个字节？
4. 为什么 `finished` 要检查「完成的条数 = 总条数」，而不是「三条队都空了」？
5. 动手：把 `QUEUE` 改成 1，CNN 要几个周期？改成 16 呢？

<details>
<summary>答案</summary>

1. A：0～10。C 和 A 用同一个引擎，10～20。B 等 A：10～20。D 等 C 和 B，都在 20 完成，所以 **20** 开始。
2. 多 260 × 64 = **16,640 字节**，÷ 8 = **2,080 个周期**。所以值得把指令压小。
3. 8 × 256 ÷ 400 ≈ **5 个字节**，低于总线的 8 个。这就是变慢的原因。
4. 队空了，只代表最后几条指令**开始**了，不代表**做完**了。
5. 自己跑跑看。提示：编译器已经排好顺序，所以队伍不需要很长；但是只有 1 个位置时，一条在等的指令会挡住后面别的引擎的指令。

</details>

---

## 本章小结

- CPU 写几个寄存器，芯片自己从 DRAM 读指令。
- 每个引擎一条队：同一个引擎保持顺序，不同引擎可以超车。
- 编译器算好「等几条」，硬件只要三个计数器。
- `Device` 接口让 runtime 不用改，就能从模拟器换成电路。
- MLP 和 CNN 在电路上逐字节正确，比公式慢 26% 到 33%。
- 随机模型抓到一个单独测试抓不到的错。

> **面试时可以这样说**：「我把 DMA、systolic array、vector unit 接成一颗完整的 accelerator：AXI4-Lite 控制寄存器，从 DRAM 取指令，三个独立的 in-order queue，用 completion counter 做引擎之间的同步，依赖关系由编译器静态算好。runtime 透过同一个 Device 接口可以跑在 C++ 模拟器或 Verilated RTL 上，MLP、CNN 和随机生成的模型全部 bit-exact。整合时用二分法找到一个只有在写端口被抢占时才出现的 parameter buffer race，并且改进了单元测试的随机停顿，让它在模块级就能抓到。」

上一章：[第 29 章　VPU](../ch29_vpu/README.md)　｜　下一章：[第 31 章　在电路上跑 GPT](../ch31_rtl_gpt/README.md)
