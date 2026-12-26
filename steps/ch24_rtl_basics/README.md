# 第 24 章　从 C++ 到硬件：时钟、寄存器、流水线

> **选读**：硬件篇（第 24 到 31 章）写给对电路有兴趣的人。跳过它，不影响前面任何内容。  
> **这一章你会得到**：写出第一批真正的电路，用 C++ 程序按时钟、看波形；最后做出芯片里真的会用到的零件 `requantize`，和第 05 章的 C++ 一百万笔全部相同。  
> **对应代码**：[`relu.sv`](relu.sv)、[`counter.sv`](counter.sv)、[`swap.sv`](swap.sv)、[`stream_fifo.sv`](stream_fifo.sv)、[`requantize.sv`](requantize.sv)、[`clocked.h`](clocked.h)  
> **Demo**：`./build/ch24_rtl_basics`（源码 [`demo.cpp`](demo.cpp)）

到目前为止，我们的芯片是**假的**：第 06 章的模拟器是一支 C++ 程序，用一个公式算出「这条指令要几个周期」。真的有电路能做到吗？要几个周期？会不会卡住？公式不会告诉你。

从这一章开始，我们用 **SystemVerilog** 把 TinyNPU 真的刻出来。完全没学过硬件也没关系，这一章从零开始。

这一篇的路线：

| 章 | 做什么 |
|---|---|
| **24** | 基本功：时钟、寄存器、握手、流水线 |
| 25 | systolic array：芯片的心脏 |
| 26 | SPM：三个引擎抢同一块内存 |
| 27 | 完整的 MXU：执行一条 conv 指令 |
| 28 | DMA 和 AXI 总线 |
| 29 | VPU：加法、ReLU、池化 |
| 30 | 控制器：整颗芯片，跑 MLP 和 CNN |
| 31 | 跑 mini GPT，比较周期，估计面积 |

---

## 1. 准备工具

要多装一个免费的程序，叫 **Verilator**：

```bash
sudo apt install verilator      # Ubuntu / Debian
brew install verilator          # macOS
```

然后重新执行 `cmake -S . -B build && cmake --build build -j`。没有装的话，CMake 会跳过第 24 章以后的部分，前面的章节照常使用。

几个常听到的名词，先放在这里：

- **RTL**（register transfer level）：描述「数据在寄存器之间怎么流动」的写法。我们写的就是 RTL。
- **SystemVerilog**：写 RTL 的语言，文件结尾是 `.sv`。
- **ASIC / FPGA**：RTL 的两种归宿。ASIC 是真的去工厂做一颗芯片；FPGA 是一种可以反复重新接线的芯片。

![工具](images/ch24_verilator.svg)

Verilator 做的事情很单纯：把 `.sv` **翻译成 C++ 类**。电路的每一根输入、输出线，都变成类里的一个成员变量。所以你可以用熟悉的 C++ 来测试硬件。

---

## 2. 最大的不同：所有东西同时发生

C++ 是一张**工作清单**，一行做完才做下一行。硬件是一张**接线图**，所有零件一直都在工作。

![两种世界](images/ch24_worlds.svg)

所以看 `.sv` 的时候，不要问「先执行哪一行」，要问「**有哪些零件，线接到哪里**」。

---

## 3. 第一个电路：ReLU 只是一个开关

第 04 章的 ReLU：负的变成 0，正的不变。整个电路只有一行：

```systemverilog
module relu (
    input  logic signed [7:0] x,
    output logic signed [7:0] y
);
  assign y = x[7] ? 8'sd0 : x;  // bit 7 is the sign: 1 means negative
endmodule
```

一个一个看：

| 写法 | 意思 |
|---|---|
| `module relu` | 一个零件，像 C++ 的类。`input`、`output` 是它的接脚 |
| `logic signed [7:0] x` | 8 根线，编号 7 到 0，合起来是一个有正负号的 8 位数字，就是 `int8_t` |
| `x[7]` | 第 7 根线。有正负号的数字，最高位是 1 就代表负数 |
| `8'sd0` | 8 位、有正负号（s）、十进制（d）的 0 |
| `assign y = ...` | 把 y **永久接到**右边的结果。不是「赋值一次」，是「一直都等于」 |

用纸笔确认一下：−3 用 8 位写是 `1111 1101`，最左边是 1，所以 y = 0。5 是 `0000 0101`，最左边是 0，所以 y = 5。

```
  x =    5  ->  y =   5
  x =   -3  ->  y =   0
  x =  127  ->  y = 127
```

这种没有记忆、输出完全由现在的输入决定的电路，叫**组合逻辑（combinational logic）**。

在 C++ 这一边，使用它就像使用普通的对象：

```cpp
Vrelu relu;
relu.x = static_cast<uint8_t>(x);
relu.eval();  // there is no clock: the output simply follows the input
```

`Vrelu` 就是 Verilator 翻译出来的类，名字是 V 加上模块的名字。

---

## 4. 寄存器和时钟：让电路有记忆

只有组合逻辑，电路什么都记不住。要数到 4，就必须记得「现在数到 3」。

负责记住的零件叫**寄存器（register）**。它什么时候换新的值？不能随便换，否则大家会乱掉。所以全芯片听同一个铃声，叫**时钟（clock）**：铃响的那一刻，所有寄存器一起换新的值。两次铃声中间，就是一个**周期（cycle）**。

> 我们说芯片是 1 GHz，意思就是铃声每秒响 10 亿次。

![寄存器](images/ch24_register.svg)

```systemverilog
  logic [3:0] next;
  assign next = count + 4'd1;  // always calculated, even if nobody needs it

  always_ff @(posedge clk) begin
    if (rst) count <= 4'd0;
    else if (enable) count <= next;
  end
```

- `always_ff @(posedge clk)`：「每次时钟从 0 变成 1 的那一刻，做里面的事」。
- `count <= next`：把 next 存进寄存器。注意是 `<=`，不是 `=`，下一节会解释。
- `rst` 是**复位（reset）**。刚通电的时候，寄存器里是乱的，要先按一次复位，让它从 0 开始。
- `if` 没有写 `else` 的时候，寄存器就保持原来的值。

Demo 每个周期记录一次：

```
  cycle          0     1     2     3     4     5     6
  enable         1     1     0     0     1     1     1
  count          0     1     2     2     2     3     4
```

看周期 0：`enable` 已经是 1，`count` 却还是 0。因为要等这个周期**结束**的铃声，它才会变成 1。**结果总是晚一个周期才看得到**，这是写硬件最需要习惯的一件事。

`count` 只有 4 位，最大是 15。再加 1 会怎样？`1111 + 1 = 1 0000`，第 5 位没有地方放，直接消失，变回 0。

### C++ 怎么按时钟？

[`clocked.h`](clocked.h) 把按时钟的动作包装起来。每个周期都是固定的三步：

```cpp
counter->enable = enable;         // 1. write the inputs
counter.settle();                 // 2. let the wires settle, then read outputs
wave.add("count", counter->count);
counter.tick();                   // 3. one rising edge of the clock
```

如果给 demo 一个文件名，例如 `./build/ch24_rtl_basics counter.vcd`，它会把每一根线的变化都记录下来，叫**波形（waveform）**。用免费的 GTKWave 打开，就会看到像上图那样的画面。真正的硬件工程师每天都在看这个。

---

## 5. `<=` 和 `=`：交换两个数字不需要第三个变量

C++ 里交换 a 和 b，要一个临时变量：

```cpp
int t = a;  a = b;  b = t;
```

硬件不用：

```systemverilog
      a <= b;  // both lines read the OLD values, then all registers change together
      b <= a;
```

```
  cycle          0     1     2     3
  a              3     7     3     7
  b              7     3     7     3
```

`<=` 叫**非阻塞赋值（nonblocking assignment）**。它的规则是：先把右边全部看完（都是旧的值），铃声一响，左边**同时**换掉。就像两个人喊「一、二、三」，同时把手上的东西递给对方。

如果写成 `=`，就会像 C++ 一样一行一行来，a 先变成 b，b 再拿到新的 a，结果两个都一样。

记住一条规则就够了：

- `always_ff` 里面用 `<=`
- `assign`、`always_comb` 里面用 `=`

---

## 6. 握手：valid 和 ready

芯片里到处都是「一个零件把数据交给另一个零件」。两边的速度常常不一样，怎么保证不漏掉、也不重复？

全世界的芯片几乎都用同一个约定，叫**握手（handshake）**：

- 送的人举手说「我有东西」：`valid = 1`
- 收的人举手说「我有空」：`ready = 1`
- **同一个周期两只手都举着，东西才算交出去**

![握手](images/ch24_handshake.svg)

还有一条很重要的规定：一旦说了 `valid`，在对方收走之前，**东西不可以换、手也不可以放下**。第 28 章的 AXI 总线，就是五组这样的握手。

中间加一个小货架，两边就不用互相等。这个货架叫 **FIFO**（first in, first out，先进先出）：

```systemverilog
  assign in_ready  = used != (BITS + 1)'(DEPTH);
  assign out_valid = used != 0;
  assign out_data  = slots[first];

  logic put, take;
  assign put  = in_valid && in_ready;
  assign take = out_valid && out_ready;
```

- `used` 记住货架上有几件。没满就 `ready`，不是空的就 `valid`。
- `put` 和 `take` 就是「两只手都举着」。
- `(BITS + 1)'(DEPTH)` 是把数字转成指定的位数，像 C++ 的 `static_cast`。

模块开头的 `#(parameter int WIDTH = 8, parameter int DEPTH = 2)` 是**参数**，和 C++ 的模板参数一样：同一份代码，可以做出不同宽度、不同深度的货架。

Demo 里，寄件人很快，收件人三个周期才来一次：

```
  cycle          0     1     2     3     4     5     6     7     8
  in_data        1     2     3     3     4     4     4     5     5
  in_ready       1     1     0     1     0     0     1     0     0
  ...
  sent         yes   yes     .   yes     .     .   yes     .     .
  received       .     .     1     .     .     2     .     .     3
```

周期 2 的时候，寄件人想送 3，但是货架满了（`in_ready = 0`），所以它**拿着 3 不动**，周期 3 才送出去。收到的是 1、2、3，没有漏，也没有重复。

---

## 7. 第一个真正的零件：requantize

第 05 章的 requantization，把 32 位的总和缩回 int8：

```
clamp( (acc × mult + 半格) >> shift , lo, hi )
```

它在每一个输出数字都要做一次，所以芯片里一定要有。先手算一次，`mult = 93`、`shift = 10`，也就是乘以 93 ÷ 1024 ≈ 0.09：

```
  1000 × 93 = 93,000    + 512 = 93,512    ÷ 1024 = 91.3     → 91
  2000 × 93 = 186,000   + 512 = 186,512   ÷ 1024 = 182.1    → 182，超过 127   → 127
 -1000 × 93 = -93,000   + 512 = -92,488   ÷ 1024 = -90.3    → -91，有 ReLU    → 0
```

（右移是往**更小**的方向舍去，所以 −90.3 变成 −91，不是 −90。）

### 为什么不能一个周期做完？

一个周期之内，电要从寄存器出发，穿过所有的逻辑门，在下一次铃声之前到达另一个寄存器。路越长，需要的时间越久。全芯片里最长的那一条路，叫**关键路径（critical path）**，它决定了时钟最快能跑多快。

乘法、加法、移位、限制范围全部串在一起，路很长，时钟就被它拖慢，而且是**整颗芯片**都一起变慢。

### 流水线

解法和汽车工厂一样：切成几站，每站只做一点点，中间用寄存器隔开。这叫**流水线（pipeline）**。

![流水线](images/ch24_pipeline.svg)

| 名词 | 意思 | 这里 |
|---|---|---|
| **延迟（latency）** | 一笔数据从进去到出来，要几个周期 | 3 |
| **吞吐量（throughput）** | 每个周期能完成几笔 | 1 |

你可能会想：3 个周期不是比 1 个慢吗？对一笔来说是的。但是我们有几十万笔，它们可以**同时**在不同的站里。

### 代码

三站的计算，每一站就是一两行：

```systemverilog
    if (move) begin
      product <= acc * mult;
      {shift1, lo1, hi1} <= {shift, lo, hi};

      rounded <= product + (64'sd1 <<< (shift1 - 6'd1));
      {shift2, lo2, hi2} <= {shift1, lo1, hi1};

      if (shifted < 64'(lo2)) out <= lo2;
      else if (shifted > 64'(hi2)) out <= hi2;
      else out <= shifted[7:0];
    end
```

- `{a, b, c}` 是把几组线**并排接在一起**。
- 为什么 `shift` 要跟着走？因为第 2 站正在处理的，是**上一个**周期进来的那一笔。它的 `shift` 要和它一起往前，不能拿新来的那一笔的。忘记这件事，是写流水线最常见的错误。
- `shifted` 是 `rounded >>> shift2`。三个 `>` 会保留正负号，两个 `>` 会补 0。

每一站还有一个 `valid` 跟着走，告诉大家「这里面的东西是真的」：

```systemverilog
      valid1    <= in_valid;
      valid2    <= valid1;
      out_valid <= valid2;
```

最后是停车的规则。如果做好的成品没有人拿，整条线就停下来：

```systemverilog
  assign move     = out_ready || !out_valid;
  assign in_ready = move;
```

读作：「有人要拿，或者出口本来就是空的，就可以往前走」。

### 看结果

```
  cycle          0     1     2     3     4     5     6
  acc         1000  2000 -1000     .     .     .     .
  out            .     .     .    91   127     0     .
```

周期 0 进去，周期 3 出来，之后每个周期一笔。和手算完全一样。

---

## 8. 怎么知道电路是对的？

三笔手算不够。我们有一个很大的优势：**标准答案已经有了**，就是第 05 章的 `quant_math.h`。所以可以丢一百万笔随机数字，一笔一笔比对：

```cpp
expected.push_back(clamp_i8(requantize(j.acc, j.mult, j.shift), j.lo, j.hi));
```

```
  1000000 results, 0 different
  1000003 clock cycles: one result per cycle, and 3 cycles until the first one
```

拿来当标准答案的 C++，在业界叫 **golden model**。后面每一章都会用同样的方法：电路和模拟器跑同一件事，每个 byte 都要一样。

[`tests/test_rtl_basics.cpp`](../../tests/test_rtl_basics.cpp) 还多做了一件事：**随机暂停**。送的人有时候没东西，收的人有时候没空。硬件的错误，很多只在「刚好这个时候停了一下」才会出现，只用全速测试是找不到的。

---

## 9. 让工具帮你抓错

硬件不像 C++ 可以随便改。芯片做出来才发现错误，要重做一次，时间和钱都非常可观。所以要尽量早一点抓到。

`verilator --lint-only -Wall` 只检查、不模拟，叫 **lint**。例如，忘了 `else` 会怎样？

```systemverilog
  always_comb begin
    if (enable) y = x;
  end
```

```
%Warning-LATCH: latch.sv:2:3: Latch inferred for signal 'y' (not all control paths of combinational always assign a value)
```

`enable` 是 0 的时候，y 要等于什么？没有说。电路只好「记住旧的值」，偷偷多了一个叫 **latch** 的记忆零件，而且它不听时钟的话。这几乎一定是写错了。

再来一个：把 64 位塞进 32 位。C++ 默默帮你切掉，Verilator 会说出来：

```
%Warning-WIDTHTRUNC: narrow.sv:4:18: Operator ASSIGNW expects 32 bits on the Assign RHS, but Assign RHS's VARREF 'full' generates 64 bits.
```

这个项目的每一个 `.sv` 都要通过 `-Wall`，一个警告都不能有。`ctest` 里名字是 `lint_...` 的就是在检查这个。

---

## 10. 能模拟，不代表能做出来

最后一关：这些代码真的可以变成电路吗？把 RTL 翻译成逻辑门和寄存器，叫**合成（synthesis）**，可以想成硬件的「编译」。

SystemVerilog 里有很多写法，模拟器跑得很开心，但是**没有对应的电路**：

| 写法 | 为什么做不出来 |
|---|---|
| `#10`（等 10 个单位时间） | 逻辑门不会看手表 |
| `initial begin ... end` 给初始值 | 芯片通电时没有人帮你写数字，要用复位 |
| `$display`、`$random` | 芯片里没有屏幕，也没有骰子 |
| `a / b`、`a % b` | 可以合成，但是会变成又大又慢的一片电路。第 31 章会自己做一个一步一步除的 |

所以我们的规定是：**每一个 `.sv` 都必须能合成**。测试、随机数、标准答案全部放在 C++ 那一边，`.sv` 里只有真正的电路。

检查用的工具是免费的 **Yosys**：

```bash
pip install yowasp-yosys
python tools/synth.py
```

```text
circuit                gates   register bits
counter                    6               4
relu                       7               0
requantize             7,899             183
stream_fifo               22              21
swap                       0              16
```

这张表很值得看一下：

- `relu` 只要 7 个逻辑门：它真的只是一个开关。
- `swap` 一个门都没有，只有 16 个寄存器：交换就是把线交叉接起来。
- `requantize` 要将近 8,000 个。32 × 32 的乘法器非常贵，这就是大家想要 int8 的原因。

`tools/synth.py` 会拒绝 latch、没有接的线、两个人同时驱动的线，还有自己绕一圈回来的组合逻辑。

### 合成之后，还是对的吗？

合成工具也可能误会你的意思。所以要再测一次，这次测的**不是我们写的 `.sv`，而是合成出来的逻辑门**：

```bash
cmake -S . -B build-gates -DTNPU_GATES=ON
cmake --build build-gates -j && ctest --test-dir build-gates -R rtl
```

测试的程序一个字都没有改，只是把里面的电路换掉。这一步叫**门级模拟（gate-level simulation）**，真正的芯片公司在送去工厂之前也会做。

---

## 11. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 以为 `<=` 之后马上就能读到新的值 | 读到旧的值，差一个周期 | 新的值要到**下一个**周期才看得到 |
| `always_ff` 里面用 `=` | 结果和代码的顺序有关，两个寄存器变成一样 | `always_ff` 只用 `<=`，lint 会报 `BLKSEQ` |
| 组合逻辑少写 `else` | 偷偷产生 latch | 先给一个默认值，再写 `if` |
| 流水线里，数据往前走，参数没有一起走 | 用到隔壁那一笔的 `shift` | 每一站都存自己的参数 |
| 有正负号的数字用 `>>` | 负数补 0，变成很大的正数 | 用 `>>>`，而且信号要宣告成 `signed` |
| 只用全速测试 | 一遇到暂停就漏掉或重复 | 两边都随机暂停 |

---

## 12. 练习

1. `counter` 从 0 开始，`enable` 一直是 1，第 20 个周期看到的 `count` 是多少？
2. 手算 `acc = 700`、`mult = 93`、`shift = 10`，范围是 [−128, 127]。
3. 一条 5 站的流水线，每个周期收一笔。处理 1,000 笔，最后一笔在第几个周期可以读？（第一笔在周期 0 进去。）
4. `stream_fifo` 满的时候，就算收件人这个周期正要拿走一件，`in_ready` 还是 0。为什么不写成「满了但是有人要拿，就可以收」？
5. 动手：把 `swap.sv` 的 `<=` 改成 `=`，先跑 `verilator --lint-only -Wall steps/ch24_rtl_basics/swap.sv`，再猜 demo 会印出什么。

<details>
<summary>答案</summary>

1. 4 位的计数器每 16 次回到 0，20 − 16 = **4**。
2. 700 × 93 = 65,100，加 512 是 65,612，除以 1024 是 64.07 → **64**。
3. 最后一笔在周期 999 进去，再过 5 个周期，**周期 1004**。
4. 那样 `in_ready` 就要看 `out_ready`。很多个 FIFO 接在一起时，这条线会从最后一个一路穿到第一个，变成很长的关键路径。现在的写法浪费一点空位，但是时钟可以更快。需要两个都要的话，把货架加深一点就好。
5. lint 会报 `BLKSEQ`。a 先变成 b，b 再拿到已经换过的 a，所以两个都变成 7，之后永远都是 7。

</details>

---

## 本章小结

- 硬件是接线图：所有零件同时工作。
- **组合逻辑**没有记忆；**寄存器**在时钟响的时候才换新的值，结果晚一个周期看得到。
- `valid` 和 `ready` 同时是 1，数据才算交出去。
- **流水线**把长路切成几站：延迟变长，但是吞吐量仍然是每个周期一笔，时钟还可以更快。
- 用 C++ 当标准答案，加上随机数据、随机暂停和 lint，尽早抓到错误。
- 每个电路都要能**合成**，而且合成出来的逻辑门要通过同样的测试。

> **面试时可以这样说**：「我用 SystemVerilog 写了三级流水线的 requantizer：32×32 位乘法、四舍五入、算术右移与饱和，支持 valid/ready 反压，每周期一个结果。我用 Verilator 把它和编译器共用的 C++ 定点函数做随机比对，包含随机停顿，结果逐位一致；所有模块都可以用 Yosys 合成，合成后的门级网表也通过同一套测试。」

上一章：[第 23 章　性能分析与总结](../ch23_llm_performance/README.md)　｜　下一章：[第 25 章　Systolic array](../ch25_systolic/README.md)
