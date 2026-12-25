# 第 13 章　连接 MLIR

> **这一章你会得到**：看懂 MLIR，并把我们的计算图转成 MLIR，一路编译成真正的 CPU 机器码来执行。  
> **对应代码**：[`mlir_export.h`](mlir_export.h)、[`mlir_export.cpp`](mlir_export.cpp)、[`run.sh`](run.sh)、[`check_mlir.cpp`](check_mlir.cpp)  
> **Demo**：`./build/ch13_mlir`（源码 [`demo.cpp`](demo.cpp)）（不需要安装 MLIR）

---

## 1. MLIR 是什么？为什么要认识它？

我们写了自己的 IR、自己的 pass manager、自己的 verifier。每个编译器团队都在重复做这些事。

**MLIR（Multi-Level Intermediate Representation）** 是 LLVM 项目的一部分，它把这些**共用的基础建设**做成一套框架。许多 AI 编译器都建在它上面，例如 IREE、Torch-MLIR。很多 AI 编译器的职缺也会提到它。

那为什么我们不一开始就用？因为 MLIR 很庞大，光是编译它就要很久，而且会把概念藏在框架后面。**你已经亲手做过一遍，现在学 MLIR 只是认识新名字。**

| 我们的 | MLIR 的 |
|---|---|
| `Graph` | `module`、`func.func` |
| `Node` | operation |
| `Value`，SSA | value，SSA |
| `Shape`、`DType` | `tensor<1x28x28x16xf32>` |
| `Attrs` | attributes |
| `verify` | 每个 op 自己的 verifier |
| `PassManager` | `mlir::PassManager`、`mlir-opt` |

---

## 2. 核心概念：dialect（方言）

我们的 IR 只有一层：计算图。之后就直接跳到指令。

MLIR 的主张是：**一种 IR 不够，应该有很多层，每次只往下走一小步。** 每一层的词汇叫一个 **dialect**。同一个程序里可以混用很多 dialect。

![逐层下降](images/ch13_lowering.svg)

我们只用到这几个：

| dialect | 负责 | 例子 |
|---|---|---|
| `func` | 函数 | `func.func @model`、`return` |
| `arith` | 数字运算 | `arith.addf`（浮点加法）、`arith.constant` |
| `math` | 数学函数 | `math.exp`（softmax 用） |
| `tensor` | 不可变的张量 | `tensor.empty`、`tensor.pad` |
| `linalg` | 线性代数 | `linalg.matmul`、`linalg.conv_2d_nhwc_fhwc` |

从高层转成低层叫 **lowering（下降）**。

---

## 3. 读懂 MLIR 文字

![MLIR 解剖](images/ch13_anatomy.svg)

（为了放得下，图里把 `affine_map<…>` 简写了，完整文字见下面的 demo 输出。）

最特别的是 `linalg.generic`。它描述「一组循环」，但不写出循环，只说三件事：

1. **indexing_maps**：每个循环走到 `(d0, d1)` 时，要看每个张量的哪个位置。
2. **iterator_types**：每个循环是 `parallel`（可任意并行）还是 `reduction`（要累加）。
3. **region**：大括号里的代码，描述每个元素怎么算。

因为写得这么明确，编译器不需要猜，就能知道能不能融合、能不能切块、能不能并行。**这正是我们在第 07、09 章手动判断的事。**

加 bias 也是同一个 op，只要换一个 indexing map：

```
affine_map<(d0, d1) -> (d1)>      bias 只看第 1 维，所以每一行都用同一组 bias
```

### outs 是什么？

`linalg` 的每个 op 都要给 `outs`，也就是「结果从什么开始累加」。所以矩阵乘法之前，要先用 `linalg.fill` 做一个全是 0 的张量。

---

## 4. 我们怎么产生它？

MLIR 的文字格式是公开的，所以**直接印出文字**就好，不需要连接 MLIR 的库。每个运算对应一两个 linalg op：

```cpp
std::string m = def("linalg.matmul ins(" + x + ", " + wv + " : " + type(flat) + ", " + type(wt.shape) +
                    ") outs(" + init + " : " + type(out) + ") -> " + type(out));
```

`def` 会取一个新名字（`%0`、`%1`……），写下 `%N = ...`，再把名字传回来。

```cpp
std::string def(const std::string& text) {
  std::string name = fresh();
  body_ << "  " << name << " = " << text << "\n";
  return name;
}
```

因为两边都是 SSA，翻译几乎是一对一。要小心的是细节：

- `linalg.matmul` 算的是 `x · W`，我们存的是 `W · x`，所以权重要先转置。
- MaxPool 从负无穷开始，写成十六进制 `0xFF800000`。
- 权重用十六进制输出，才不会因为十进制转换丢掉精度。

（我们导出的是**图优化后、量化前**的浮点图。）

---

## 5. 跑起来

```bash
./build/ch13_mlir
```

```
graph tiny {
  input  %x : f32[1, 3]
  %fc = Gemm(%x, @w, @b) : f32[1, 2]
  %relu = Relu(%fc) : f32[1, 2]
  return %relu
}

module {
func.func @model(%arg0: tensor<1x3xf32>) -> tensor<1x2xf32> attributes {llvm.emit_c_interface} {
  %zero = arith.constant 0.0 : f32

  // fc
  %0 = arith.constant dense<0.0> : tensor<3x2xf32>
  %1 = tensor.empty() : tensor<1x2xf32>
  %2 = linalg.fill ins(%zero : f32) outs(%1 : tensor<1x2xf32>) -> tensor<1x2xf32>
  %3 = linalg.matmul ins(%arg0, %0 : tensor<1x3xf32>, tensor<3x2xf32>) outs(%2 : tensor<1x2xf32>) -> tensor<1x2xf32>
  %4 = arith.constant dense<0.0> : tensor<2xf32>
  %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
      ins(%4 : tensor<2xf32>) outs(%3 : tensor<1x2xf32>) {
    ^bb0(%in: f32, %out: f32):
      %s = arith.addf %in, %out : f32
      linalg.yield %s : f32
    } -> tensor<1x2xf32>

  // relu
  %6 = tensor.empty() : tensor<1x2xf32>
  %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
      ins(%5 : tensor<1x2xf32>) outs(%6 : tensor<1x2xf32>) {
    ^bb0(%in: f32, %out: f32):
      %m = arith.maximumf %in, %zero : f32
      linalg.yield %m : f32
    } -> tensor<1x2xf32>

  return %7 : tensor<1x2xf32>
}
}
```

（这里用 `dense<0.0>` 代替真正的权重，方便阅读。）

### 选做：真的编译成机器码

```bash
sudo apt install mlir-18-tools clang-18
steps/ch13_mlir/run.sh cnn
```

```
cnn: MLIR and our interpreter agree on 20 images, largest difference 5.1e-07
```

这个脚本用 MLIR 自带的工具 `mlir-opt`，一个接一个地套用 pass。重点是这几步：

| 参数 | 做什么 |
|---|---|
| `--one-shot-bufferize` | `tensor` → `memref`。决定每个值放在哪块内存，相当于我们的第 08 章 |
| `--convert-linalg-to-loops` | 矩阵乘法 → 三层循环 |
| `--convert-scf-to-cf` | 循环 → 跳转 |
| `--convert-*-to-llvm` | 全部变成 `llvm` dialect |

接着 `mlir-translate` 产生 LLVM IR，`clang` 产生机器码，最后和我们的解释器对答案。**又是同一套做法：有标准答案，才敢说自己是对的。**

`tensor` 与 `memref` 的差别值得记住：

- `tensor`：数学上的值，不可变，没有地址。适合做优化。
- `memref`：一块真正的内存，可以读写。适合产生代码。

从前者转到后者叫 **bufferization**，是面试的常见问题。

---

## 6. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 以为 MLIR 是一个 AI 编译器 | 它是用来**做**编译器的工具箱 | 区分 MLIR（框架）与 IREE（用它做的编译器） |
| 忘了初始化 `outs` | 读到没写过的数据 | matmul 前先 `linalg.fill` |
| 版本不同，语法不同 | `mlir-opt` 报语法错误 | 我们固定在 LLVM 18 |
| pass 顺序放错 | 有些 op 没被转换，最后翻译失败 | 从高层到低层，一层一层来 |

---

## 7. 练习

1. 如果要用 MLIR 重写 TinyNPU 的后端，你会定义什么样的 dialect？列出三个 op。
2. 为什么 `linalg.generic` 里 Relu 的两个循环都是 `parallel`，矩阵乘法却有一个 `reduction`？
3. 动手：执行 `./build/tnc models/mlp.tgraph --emit-mlir build/mlp.mlir`，再用 `grep "linalg\." build/mlp.mlir | cut -c1-80` 看看有哪些 op。

<details>
<summary>答案</summary>

1. 例如 `tnpu.conv`（带 `clamp_min` 属性）、`tnpu.dma_load`、`tnpu.dma_store`，操作对象是放在 SPM 的 `memref`。同步也可以做成 `tnpu.wait`。
2. Relu 每个元素各算各的。矩阵乘法的 `y[i][j] = Σk x[i][k]·w[k][j]`，沿着 k 要累加，不能随便拆开各做各的，必须把结果合起来。
3. 会看到 `linalg.fill`、`linalg.matmul`、`linalg.generic`、`linalg.reduce`。

</details>

---

## 本章小结

- MLIR 是编译器的框架，核心是「很多层 dialect，逐步 lowering」。
- 我们的 IR 概念都能一对一对应过去。
- 直接输出文字就能连接，不需要依赖 MLIR 的库。

> **面试时可以这样说**：「我先自己写了一套 IR 来理解原理，再写一个 exporter 输出 linalg-on-tensors，经过 bufferization 与 lowering 编译成原生代码，结果和我的解释器差距在 1e-6 以内。」

上一章：[第 12 章](../ch12_runtime/README.md)　｜　下一章：[第 14 章　全部串起来](../ch14_compiler/README.md)
