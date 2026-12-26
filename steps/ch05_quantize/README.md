# 第 05 章　int8 量化

> **这一章你会得到**：把模型从 32 位小数变成 8 位整数，体积变成约 1/4，准确率几乎不变。  
> **对应代码**：[`quant_math.h`](quant_math.h)、[`quantize.cpp`](quantize.cpp)、[`interpreter_int8.cpp`](interpreter_int8.cpp)、[`ch03_interpreter/host_kernels.cpp`](../ch03_interpreter/host_kernels.cpp)  
> **Demo**：`./build/ch05_quantize`（源码 [`demo.cpp`](demo.cpp)）

---

## 1. 为什么需要这一步？

我们的权重是 float32，每个 4 字节。如果改用 **int8**（−128 到 127 的整数，1 字节）：

- **搬运量变成 1/4。** 第 00 章说过，搬数据才是瓶颈。
- **电路更小更省电。** 整数乘法器比浮点乘法器简单得多，同样的面积可以放更多。

代价是精度。但神经网络很耐操：训练时本来就充满噪声，数字稍微歪一点，答案通常不变。

> **类比**：身高 173.482 公分，说成 173 公分，完全不影响你判断他是不是比 160 公分的人高。

---

## 2. scale：一把尺

![量化](images/ch05_scale.svg)

想法很简单：准备一把有 255 个刻度的尺，每个小数都对齐到最近的刻度。**scale** 就是一格的大小：

```
scale = 最大绝对值 / 127
q     = round(x / scale)      小数 → 整数
x     ≈ q × scale             整数 → 小数
```

**手算**：最大值 2.54，scale = 0.02。x = 0.5 → 25。x = 0.013 → round(0.65) = 1 → 变回来是 0.02，误差 0.007。

误差最多是半格。**scale 越小越精确，但能表示的范围也越小**，这是量化唯一的核心取舍。

（这种 0 对应到 0 的做法叫**对称量化**。另一种有 zero point 的非对称量化更精确一点，但计算更麻烦。）

---

## 3. 校准：最大值从哪来？

- **权重**：编译时就知道，直接找最大值。
- **中间结果**：要看输入图片，编译时不知道。

所以拿几十张样本图片跑一遍解释器，记录每个值出现过的最大绝对值：

```cpp
for (const Tensor& sample : samples) {
  std::map<int, Tensor> all = run_graph_all(g, {sample});
  for (const auto& entry : all) {
    float& m = max_abs[entry.first];  // starts at 0
    for (float v : entry.second.f32) m = std::max(m, std::fabs(v));
  }
}
```

> **源码现在多了几行**：第 20 章的模型不只一个输入，所以 `calibrate` 会先准备好其他输入。这里是[最初的版本](https://github.com/Serenity0204/ai-compiler-from-scratch/blob/79c28a3/steps/ch05_quantize/quantize.cpp)，道理一样。

这叫**校准（calibration）**。我们用 64 张训练图片，不需要标签，也不需要重新训练，所以这种方法叫 **post-training quantization（训练后量化）**。

**一个聪明的小细节。** 如果卷积后面接 ReLU，负数反正会被丢掉，就不该浪费刻度在负数上。所以 `choose_scales` 让卷积直接采用 **ReLU 之后**量到的范围。

---

## 4. 只用整数做乘法

真正的计算是 `y = w·x + b`。把每个小数换成「scale × 整数」：

```
sy·qy = Σ (sw·qw)·(sx·qx) + b
```

把 `sw·sx` 提出来，再除以 `sy`：

```
qy = (sw·sx / sy) × ( Σ qw·qx + qb )      其中 qb = b / (sw·sx)
     └── 倍率 M ──┘   └─── 全是整数 ───┘
```

括号里全是整数，用 int32 累加器装。最大可能是 784 × 128 × 127 ≈ 1270 万，离 int32 的 21 亿还很远，不会溢出。

只剩倍率 `M` 是小数，例如 0.0072。芯片不想为了它放一个浮点单元，于是用**定点数（fixed point）**：

![requantize](images/ch05_requant.svg)

```
M ≈ mult / 2^shift      mult 是一个很大的整数
```

除以 2^shift 在二进制里只是**右移**，对硬件来说几乎免费：

```cpp
inline int64_t rounding_shift(int64_t x, int shift) {
  return (x + (int64_t{1} << (shift - 1))) >> shift;
}

inline int64_t requantize(int32_t acc, int32_t mult, int shift) {
  return rounding_shift(static_cast<int64_t>(acc) * mult, shift);
}
```

为什么要先加 `1 << (shift - 1)`？右移会直接舍去小数，加上半格再舍去，就变成**四舍五入**。例如 72.6 舍去是 72，(72.6 + 0.5) 舍去是 73。

把累加结果缩回 int8 的这个步骤叫 **requantization（重量化）**，它几乎出现在每一颗 AI 芯片里。

这两个函数放在单独的头文件 `quant_math.h`，解释器和芯片模拟器**共用同一份**。只要舍入有一点点不同，就没办法「逐位一致」。

---

## 5. 每个通道一把尺

![per-channel](images/ch05_perchannel.svg)

同一层的 16 个输出通道，权重大小可能差很多。尤其是上一章把 BatchNorm 揉进来之后，每个通道都被乘了不同的 `k`。

解法是让**每个输出通道有自己的 scale**，叫 **per-channel quantization**。因为 requantize 本来就是对每个输出通道做一次，换成各自的 `mult` 与 `shift` 完全不会变慢：

```cpp
for (int c = 0; c < channels; c++) {
  ...
  double s_w = scale_for(biggest);
  double s_bias = static_cast<double>(s_in) * s_w;  // scale of the int32 accumulator
  ...
  to_fixed_point(s_bias / s_out, n.attrs.mult[c], n.attrs.shift[c]);
}
```

> **源码现在多了几行**：第 22 章让输出也可以每个特征有自己的 scale，所以 `s_out` 变成一张表。这里是[最初的版本](https://github.com/Serenity0204/ai-compiler-from-scratch/blob/79c28a3/steps/ch05_quantize/quantize.cpp)，道理一样。

---

## 6. 其他运算怎么办？

| 运算 | 做法 |
|---|---|
| Relu、MaxPool | 只是比大小，scale 不变，直接在整数上做 |
| AvgPool | 加总后要除以格数，把 1/格数 一起放进 `mult` |
| Add | 两边 scale 不同，**不能直接相加**！各乘各的倍率，再一起右移 |

Add 是初学者最常犯错的地方。25（scale 0.02，代表 0.5）加 25（scale 0.1，代表 2.5）不是 50，得先换成同一种单位，就像公分和英寸不能直接相加：

```cpp
int64_t sum = static_cast<int64_t>(in[0]->i8[i]) * a.mult[0] +
              static_cast<int64_t>(in[1]->i8[i]) * a.mult[1];
out.i8[i] = clamp_i8(rounding_shift(sum, a.shift[0]), -128, 127);
```

Softmax 需要 `exp`，用整数做很麻烦，而且只在最后出现一次。所以我们让它留在 CPU（host）上用浮点算。

于是图被分成三段，边界上自动插入转换运算：

```
f32（host） → Quantize → int8（加速器） → Dequantize → f32（host）
```

---

## 7. 跑起来

```bash
./build/ch05_quantize
```

```
== 1. Four numbers, largest absolute value 2.54 ==
   -1.000 ->  -50 ->  -1.000   error 0.000
    0.013 ->    1 ->   0.020   error 0.007
    0.500 ->   25 ->   0.500   error 0.000
    2.540 ->  127 ->   2.540   error 0.000

== 2. Multiplying by 0.0072 without floating point ==
  0.0072 = 1979120930 / 2^38
  requantize(10000) = 72   (10000 * 0.0072 = 72)

== 3. One scale per tensor or one per channel? ==
  conv1 average weight error: per tensor 0.00652, per channel 0.00346 (1.9x smaller)
  conv2 average weight error: per tensor 0.00109, per channel 0.00069 (1.6x smaller)
  conv3 average weight error: per tensor 0.00087, per channel 0.00065 (1.3x smaller)
  conv4 average weight error: per tensor 0.00054, per channel 0.00036 (1.5x smaller)
  conv5 average weight error: per tensor 0.00158, per channel 0.00107 (1.5x smaller)

== 4. Whole models ==
  mlp: correct f32 198 / 200, int8 198 / 200, largest change of a probability 0.022
  cnn: correct f32 200 / 200, int8 200 / 200, largest change of a probability 0.117

graph cnn_int8 {
  input  %x : f32[1, 1, 28, 28]
  %x.nhwc = Transpose(%x) perm=[0, 2, 3, 1] : f32[1, 28, 28, 1]
  %x.nhwc.i8 = Quantize(%x.nhwc) : i8[1, 28, 28, 1] scale=0.00787402
  %conv1 = Conv2D(%x.nhwc.i8, @conv1.qweight, @conv1.qbias) stride=1 pad=1 NHWC : i8[1, 28, 28, 16] scale=0.0441855
  %relu1 = Relu(%conv1) : i8[1, 28, 28, 16] scale=0.0441855
  %conv2 = Conv2D(%relu1, @conv2.qweight, @conv2.qbias) stride=1 pad=1 NHWC : i8[1, 28, 28, 16] scale=0.0430253
  %relu2 = Relu(%conv2) : i8[1, 28, 28, 16] scale=0.0430253
  %conv3 = Conv2D(%relu2, @conv3.qweight, @conv3.qbias) stride=1 pad=1 NHWC : i8[1, 28, 28, 16] scale=0.0853816
  %add = Add(%relu1, %conv3) : i8[1, 28, 28, 16] scale=0.0786464
  %relu3 = Relu(%add) : i8[1, 28, 28, 16] scale=0.0786464
  %pool1 = MaxPool(%relu3) kernel=2 stride=2 pad=0 NHWC : i8[1, 14, 14, 16] scale=0.0786464
  %conv4 = Conv2D(%pool1, @conv4.qweight, @conv4.qbias) stride=1 pad=1 NHWC : i8[1, 14, 14, 32] scale=0.0399476
  %relu4 = Relu(%conv4) : i8[1, 14, 14, 32] scale=0.0399476
  %pool2 = MaxPool(%relu4) kernel=2 stride=2 pad=0 NHWC : i8[1, 7, 7, 32] scale=0.0399476
  %conv5 = Conv2D(%pool2, @conv5.qweight, @conv5.qbias) stride=1 pad=1 NHWC : i8[1, 7, 7, 64] scale=0.105581
  %relu5 = Relu(%conv5) : i8[1, 7, 7, 64] scale=0.105581
  %gap = AvgPool(%relu5) kernel=7 stride=7 pad=0 NHWC : i8[1, 1, 1, 64] scale=0.0272393
  %fc = Gemm(%gap, @fc.qweight, @fc.qbias) : i8[1, 10] scale=0.119214
  %fc.f32 = Dequantize(%fc) : f32[1, 10]
  %softmax = Softmax(%fc.f32) : f32[1, 10]
  return %softmax
}
```

看点：

- 第 3 段：per-channel 让权重误差缩小到 1/1.3 到 1/1.9。
- 第 4 段：200 张测试图片，int8 与 f32 答对的数量完全相同。
- 个别概率会变动，CNN 最大的一次变了约 0.12，但没有改变排名第一的答案。
- 在图里，`%x.nhwc.i8` 到 `%fc` 这段全部是 `i8`，它们就是要交给加速器的部分。

用完整的 1 万张 MNIST 测试图片量到的准确率：

| | PyTorch float32 | 我们的 int8 |
|---|---|---|
| MLP | 97.93% | 97.93% |
| CNN | 99.14% | 99.15% |

CNN 的 int8 多答对一张，那是运气，不代表量化会变准。MNIST 也是很简单的任务，更难的模型通常会掉一点准确率。

---

## 8. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 累加器用 int8 或 int16 | 溢出，结果完全错乱 | 永远用 int32 |
| 两个 scale 不同的值直接相加 | 残差网络准确率暴跌 | 先 rescale |
| 校准图片太少或太特别 | 真实数据超出范围，被夹在 127 | 用有代表性的样本 |
| 解释器与芯片的舍入方式不同 | 永远差 1，查很久 | 共用同一个函数 |
| 浮点数太大时直接转成 `int8_t` | C++ 未定义行为 | 先夹到范围内再转 |

---

## 9. 练习

1. 某层输出最大绝对值是 6.35。scale 是多少？2.0 会变成哪个整数？变回来是多少？
2. 输入 scale = 0.02，权重 scale = 0.01，输出 scale = 0.05，累加器 = 5000。输出的 int8 是多少？代表的小数是多少？
3. 动手：在 [`demo.cpp`](demo.cpp) 里只用 1 张图片校准（`calib.resize(1)`），MLP 与 CNN 各答对几张？

<details>
<summary>答案</summary>

1. scale = 0.05，2.0 / 0.05 = 40，变回来正好 2.0。
2. M = 0.02 × 0.01 / 0.05 = 0.004，5000 × 0.004 = **20**，代表 20 × 0.05 = 1.0。验证：累加器代表 5000 × 0.0002 = 1.0 ✓。
3. 我们实测还是 198 和 200，一张都没掉！因为 MNIST 的图片都很像。换成内容差异很大的数据集，校准图片太少就会让很多值超出范围、被夹在 127。

</details>

---

## 本章小结

- int8 = 用 255 个刻度的尺去量小数，scale 是一格的大小。
- 计算全程用整数，倍率用「乘整数再右移」代替。
- per-channel 几乎免费地提高精度。
- scale 不同的值不能直接相加。

> **面试时可以这样说**：「我做了 post-training static quantization：对称 int8、per-channel 权重、int32 累加、31 位定点 requantization。MNIST 1 万张测试集上，CNN 从 99.14% 到 99.15%，没有准确率损失。」

上一章：[第 04 章](../ch04_passes/README.md)　｜　下一章：[第 06 章　TinyNPU 与模拟器](../ch06_simulator/README.md)
