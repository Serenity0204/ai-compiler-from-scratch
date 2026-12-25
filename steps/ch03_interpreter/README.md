# 第 03 章　参考解释器：先有标准答案

> **这一章你会得到**：一个能直接执行计算图的程序，以及和 PyTorch 对答案的方法。  
> **对应代码**：[`interpreter.h`](interpreter.h)、[`interpreter.cpp`](interpreter.cpp)  
> **Demo**：`./build/ch03_interpreter`（源码 [`demo.cpp`](demo.cpp)）

---

## 1. 为什么需要这一步？

接下来十章，我们会不断改写程序：删运算、换数字格式、切块、重新排序。每一次改写都可能改错。

怎么知道没有错？要有一个**标准答案**可以比对。

**解释器（interpreter）** 就是照着图，一个运算一个运算慢慢算。它不聪明、不快，但**简单到不容易写错**。

![解释器是标准答案](images/ch03_oracle.svg)

> **类比**：你发明了一种快速心算法，验证方法是用最笨的直式再算一次。直式很慢，但你信得过它。

这个做法在业界叫 **differential testing（差异测试）**，是编译器最重要的测试手段。

---

## 2. 执行一张图

因为 `nodes` 永远是拓扑顺序，执行就是从头走到尾：

```cpp
for (const Node& n : g.nodes) {
  std::vector<const Tensor*> args;
  for (int id : n.inputs) {
    args.push_back(g.values[id].is_const ? &g.values[id].data : &computed.at(id));
  }
  computed[n.output] = eval_node(g, n, args);
}
```

- `computed` 是 `std::map<int, Tensor>`：编号 → 算好的结果。
- 输入可能是常量（在 `values` 里），也可能是刚算出来的（在 `computed` 里）。
- 传指针是为了避免复制大块权重。

`eval_node` 只是一个 `switch`，决定要叫哪个计算函数（业界叫 **kernel**）。

`run_graph_all` 会把**每个中间结果**都留下来。现在看起来很浪费，但第 05 章量化时正好需要它们。

---

## 3. 卷积

![卷积](images/ch03_conv.svg)

卷积只有一个动作：**盖住、相乘、全部相加、加 bias**，然后移到下一格。真实的卷积多了一维通道：每个输出通道有自己的一套权重，会看**所有**输入通道。

写成代码是六层循环：

```cpp
for (int oc = 0; oc < ov.channels; oc++) {            // 每个输出通道
  for (int oh = 0; oh < ov.height; oh++) {            // 每个输出位置
    for (int ow = 0; ow < ov.width; ow++) {
      float sum = b.f32[oc];
      for (int kh = 0; kh < kernel; kh++) {           // 窗口里的每一格
        int ih = oh * a.stride + kh - a.pad;
        if (ih < 0 || ih >= in.height) continue;  // padding contributes zero
        for (int kw = 0; kw < kernel; kw++) {
          ...
          for (int ic = 0; ic < in.channels; ic++) {  // 每个输入通道
            ...
            sum += xv * wv;
```

最需要理解的是这一行：

```
输入行 = 输出行 × stride + 窗口内的行 − pad
```

**手算**：stride = 1，pad = 1，输出第 0 行，窗口内第 0 行 → 0 × 1 + 0 − 1 = **−1**。第 −1 行不存在，它就是补上去的 0，乘以任何权重都是 0，所以 `continue` 跳过。

请记住这条公式。第 09 章切块时，我们会**反过来**用它：已知要输出哪几行，倒推需要输入哪几行。

### 计算量有多大？

循环最里面那行叫一次 **MAC（Multiply-Accumulate，乘加）**。一个 28×28、16 → 16 通道、3×3 的卷积：

```
28 × 28 × 16 × 3 × 3 × 16 = 1,806,336 次 MAC
```

它的权重却只有 16 × 16 × 9 = 2,304 个。**同一份权重被用了 784 次**，这就是卷积「计算多、权重少」的原因。全连接层刚好相反：每个权重只用一次。

---

## 4. 一份代码，两种布局

第 04 章会把模型从 NCHW 转成 NHWC。难道每个 kernel 要写两份？不用，**stride 帮我们解决了**：

```cpp
struct ActivationView {
  int height, width, channels;
  int64_t stride_h, stride_w, stride_c;
};
```

计算时永远用同一条公式：

```cpp
x.f32[ih * in.stride_h + iw * in.stride_w + ic * in.stride_c]
```

NCHW 与 NHWC 只是 stride 数值不同。这是第 01 章那条公式第一次发挥威力。

---

## 5. 其他运算

都很短，直接读 [`interpreter.cpp`](interpreter.cpp) 即可。两个值得一提的细节：

**Softmax 要先减掉最大值。** 它把一排分数变成总和为 1 的概率：`exp(xi) / Σ exp(xj)`。但 `exp(100)` 就超过 float 的上限了。全部先减去最大值，结果在数学上不变，而最大的指数变成 `exp(0) = 1`，永远安全。

**BatchNorm 推理时只是一条直线：**

```
y = (x − mean) × γ / √(var + eps) + β
```

四个参数训练完就固定了。所以它其实只是「乘一个数，再加一个数」。下一章会利用这一点把它整个消灭掉。

---

## 6. 跑起来

```bash
./build/ch03_interpreter
```

```
== 1. A convolution small enough to check by hand ==
result [1, 1, 2, 2]: 16 18 22 24

== 2. The same answers as PyTorch? ==
mlp predictions: 7 2 1 0 4 1 4 9   largest difference to PyTorch: 1.2e-07
cnn predictions: 7 2 1 0 4 1 4 9   largest difference to PyTorch: 1.2e-07
labels:          7 2 1 0 4 1 4 9
```

第 1 段和插图里手算的 16、18、22、24 一样。第 2 段中，两个模型与 PyTorch 的最大差距都只有约 0.0000001。

**为什么不是 0？** 浮点数加法会四舍五入，而且**顺序不同，舍入就不同**：`(a + b) + c` 不一定等于 `a + (b + c)`。PyTorch 为了速度会用不同的顺序相加，所以最后几位不一样。因此比较浮点数要用「差距小于某个值」，不能用 `==`。

等到第 05 章换成整数，加法就没有舍入了。那时我们会要求**一个 bit 都不能差**。

---

## 7. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 用 `==` 比较浮点结果 | 正确的程序也会测试失败 | 用误差上限 |
| MaxPool 的初始值设为 0 | 全是负数的区域会得到 0 | 从负无穷开始 |
| padding 当成重复边缘的像素 | 只有图片边缘错，很难发现 | 和 PyTorch 对答案 |
| 在解释器里「顺手」做优化 | 标准答案自己变得不可信 | 解释器永远保持最笨的写法 |

---

## 8. 练习

1. 输入 5×5，kernel 3，stride 2，pad 0，输出多大？输出第 `[1, 1]` 格用到输入的哪些行？
2. MLP 总共有多少次 MAC？（三层分别是 784→128、128→64、64→10）
3. 动手：把 `eval_node` 里 Relu 的 `0.0f` 改成 `0.1f`，重新编译并执行 `ctest --test-dir build`。有几个测试发现了？改回来。

<details>
<summary>答案</summary>

1. (5 − 3) / 2 + 1 = 2，所以是 2×2。输出第 1 行：1 × 2 + 0 到 1 × 2 + 2，也就是输入第 2、3、4 行（列也一样）。
2. 100352 + 8192 + 640 = **109,184**。这个数字会在第 14 章的 profile 里再次出现。
3. 至少 `test_frontend` 会失败，因为它直接和 PyTorch 的答案比较。一个好的测试集，应该让你改错任何一行都会被发现。

</details>

---

## 本章小结

- 解释器又慢又简单，正因如此才能当标准答案。
- 卷积的核心公式：`输入行 = 输出行 × stride + 窗口行 − pad`。
- 浮点比较用误差，整数比较用完全相等。

> **面试时可以这样说**：「我先写了一个 reference interpreter 并和 PyTorch 对齐到 1e-7，之后每个 pass 和整个后端都用它做 differential testing，包含两百个随机生成的模型。」

上一章：[第 02 章](../ch02_import/README.md)　｜　下一章：[第 04 章　图优化](../ch04_passes/README.md)
