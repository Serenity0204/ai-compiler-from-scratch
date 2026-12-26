# 第 12 章　Runtime

> **这一章你会得到**：把编译结果存成文件，再用一个完全独立的程序载入并执行。另外还有整个项目的测试方法。  
> **对应代码**：[`program.h`](program.h)、[`program.cpp`](program.cpp)、[`runtime.h`](runtime.h)、[`runtime.cpp`](runtime.cpp)、[`tnrun.cpp`](tnrun.cpp)  
> **Demo**：`./build/ch12_runtime`（源码 [`demo.cpp`](demo.cpp)）

---

## 1. 为什么需要这一步？

编译在开发者的电脑上做一次；执行在用户的装置上做几百万次。这两件事应该是**两个程序**。

**Runtime（运行时）** 就是装置上的那一个。它负责载入程序、准备内存、启动加速器、把结果拿回来。

![runtime](images/ch12_runtime.svg)

> **类比**：编译器是食谱作者，runtime 是照着做的厨师。厨师不需要知道食谱是怎么研发出来的。

好的 runtime 应该**又小又笨**：所有聪明的决定都在编译期做完了。

---

## 2. 编译器与 runtime 之间的合约

唯一的连接点是 `struct Program`：

```cpp
struct Program {
  std::string name;
  HwConfig hw;  // the hardware this program was compiled for
  ...
  std::vector<int8_t> constants;
  int64_t dram_bytes = 0;

  Shape input_shape;           // what the user passes in, f32
  std::vector<HostStep> pre;   // ends with Quantize
  int64_t input_addr = 0;      // where the quantized input goes
  std::vector<Instr> instrs;   // the accelerator program
  int64_t output_addr = 0;     // where the int8 result appears
  Shape output_shape;          // its shape
  std::vector<HostStep> post;  // starts with Dequantize
  ...
  int max_position = 0;        // 第 20 章的 GPT 才会用到，这里永远是 0
};
```

注意里面**没有** Graph、Conv2D、BatchNorm。那些概念在编译时就消失了，只剩指令和数据。

`CMakeLists.txt` 会强制这个分离：`tnrun` 只连接 `tnpu_runtime`，如果 runtime 不小心用到编译器的函数，连接（link）就会失败。

---

## 3. Session：准备一次，执行很多次

```cpp
Session::Session(const std::vector<Program>& programs, const DeviceFactory& make)
    : programs_(programs), device_(make(programs.at(0).hw, checked_dram_size(programs.at(0)))) {
  const Program& first = programs_[0];
  for (const Program& p : programs_) {
    check(p.dram_bytes == first.dram_bytes && (&p == &first || p.constants.empty()),
          "these programs were not compiled together");
    check_races(p.instrs);
  }
  device_->write_dram(0, first.constants.data(), static_cast<int64_t>(first.constants.size()));
}
```

构造时做**只需要做一次**的事：分配 DRAM、检查程序、把权重复制进去。

比你想的多了两样东西，都是为后面准备的：

- `programs` 可以有**好几个** `Program`，共用同一块 DRAM。第 20 章的 GPT 需要两个；这里只有一个，写 `Session session(program);` 就好，循环只跑一次。
- `make` 负责**做出设备**，默认是第 06 章的模拟器。`Session` 只知道它会读写 DRAM、会执行指令，所以[第 30 章](../ch30_chip/README.md)可以直接换成真正的电路。

之后每次执行只要五步：

```cpp
for (const HostStep& s : program.pre) x = run_host_step(s, x);
...
device_->write_dram(program.input_addr, x.i8.data(), x.size());

stats_ = device_->run(program.instrs, position);
...
device_->read_dram(program.output_addr, raw_output_.i8.data(), raw_output_.size());
Tensor y = raw_output_;
for (const HostStep& s : program.post) y = run_host_step(s, y);
```

`position` 是「缓存里已经有几个词」，第 20 章的 GPT 才用得到，这里永远是 0。

「先建立 session，再反复 run」是 ONNX Runtime、TensorRT 等业界 runtime 共同的使用方式。

---

## 4. 文件格式

`.tnpu` 是二进制文件：开头四个字母 `TNPU`（叫 **magic number**，用来认出文件类型），然后是版本号，再依序写出每个字段。

**版本号**很重要：以后字段变了，旧 runtime 能清楚地说「我看不懂这个版本」，而不是读出一堆乱码。

读取时每一步都检查长度。`load_program` 有专门的测试：把文件从各种位置截断，每次都必须得到清楚的错误，不能崩溃。

---

## 5. 性能分析（profiling）

每条指令都带着 `tag`，记录它属于第几组。于是跑完之后，可以把时间归到每一组：

```bash
./build/ch12_runtime
```

```
== 1. What the runtime does ==
load:  30288 B of constants to DRAM address 0, 58512 B of DRAM in total
run:   host transpose quantize -> write input at 42832 -> 260 instructions -> read output at 30288 -> host dequantize softmax
answer: 7 (100.0%)

== 2. Profile ==
total 31891 cycles, 5532544 MACs, DRAM read 106000 B, written 29866 B
  DMA busy   21881 cycles ( 68.6%)
  MXU busy   30180 cycles ( 94.6%)
  VPU busy    2524 cycles (  7.9%)

== 3. Profile per group ==
  group                      start     end     DMA     MXU     VPU
  conv1+relu1                    0    8336    2760    7504       0
  conv2+relu2                  195   21100    5864    7504       0
  conv3+add+relu3+pool1        571   23704    6704    7504    1792
  conv4+relu4+pool2          19592   27806    3300    3976     504
  conv5+relu5+gap              627   31781    3020    3656     228
  fc                         27440   31891     233      36       0
```

怎么读这份报告：

- 三个引擎的忙碌率加起来是 171%，表示真的在同时工作。
- **MXU 94.6%** 是瓶颈，要更快就得减少计算量，或换大一点的阵列。
- 第 3 段的开始与结束时间互相重叠：conv2 在第 195 cycle 就先载入权重了，那时 conv1 还在计算。conv5 甚至在 627 就先把权重搬好。
- MACs = 5,532,544，和第 03 章的公式一致，可以当成正确性的侧面证据。

---

## 6. 我们怎么测试整个项目？

编译器的 bug 很可怕：程序不会崩溃，只是默默给出错误答案。所以测试分成四层：

| 层 | 做法 | 抓什么 |
|---|---|---|
| 单元测试 | 每个模块用能手算的小例子 | 公式错误 |
| 与 PyTorch 比对 | 同一张图片，差距小于 1e-5 | 导入与解释器 |
| **逐位一致** | 模拟器与 int8 解释器一个 bit 都不能差，36 种选项组合全试 | 后端的所有错误 |
| **随机模型** | 200 个随机结构，每个配 4 种设定（有的只给 6 KB SPM） | 没想到的组合 |

逐位一致的核心只有一行：

```cpp
expect(max_abs_diff(got, run_graph(q, {x})) == 0, what + ": result differs from the interpreter");
```

**随机测试（fuzzing）** 特别值得。[`tests/random_graph.h`](../../tests/random_graph.h) 会随机决定层数、种类、通道数、stride、padding。它帮我们抓到两个手写测试没发现的问题：

1. 某些 Relu 与 Add 的组合，会让 Transpose 卡在中间消不掉（第 04 章的故事）。
2. 某些大型全连接层，切成 16 个通道仍放不下 SPM。于是我们让 tiling 可以再切成 8、4、2、1。

随机种子是固定的，所以失败一定能重现。

你还可以打开 sanitizer，让编译器帮你抓越界与未定义行为：

```bash
cmake -S . -B build-asan -DTNPU_SANITIZE=ON
cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure
```

---

## 7. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 每次 run 都重新分配与复制权重 | 白白浪费时间 | 放在构造函数 |
| 相信文件里的数字 | 恶意或损坏的文件让程序崩溃 | 每个长度都检查 |
| 没有版本号 | 格式一改，旧文件读出垃圾 | magic + version |
| 只用准确率当测试 | 小 bug 被神经网络的容错能力盖住 | 用逐位一致 |

---

## 8. 练习

1. 为什么「准确率没有下降」不足以证明编译器正确？
2. 程序为 32 KB SPM 编译，能在 16 KB 的芯片上跑吗？为什么 `Program` 要带着 `HwConfig`？
3. 动手：自己写一个 20 行的程序，载入 `.tnpu`，跑一张图片，印出概率最高的三个数字。

<details>
<summary>答案</summary>

1. 神经网络对小误差很宽容，某个边界像素算错，答案多半还是对的。等换了模型才出事，就很难追查了。
2. 不行，地址可能超过 16 KB。带着 `HwConfig`，runtime 才能检查硬件是否相符，而不是默默地写到错误的位置。
3. 参考 [`demo.cpp`](demo.cpp)：`load_program` → `Session` → `run`，再用 `std::partial_sort` 找前三名。

</details>

---

## 本章小结

- 编译器与 runtime 通过一个简单的文件格式解耦。
- 载入做一次，执行做很多次。
- 编译器测试的关键：有标准答案、逐位比对、随机输入。

> **面试时可以这样说**：「runtime 只依赖序列化后的 program，不链接编译器。我用 differential fuzzing 测试整个后端：200 个随机模型，要求和 int8 reference interpreter bit-exact，并通过 ASan 与 UBSan。」

上一章：[第 11 章](../ch11_schedule/README.md)　｜　下一章：[第 13 章　连接 MLIR](../ch13_mlir/README.md)
