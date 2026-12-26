# 第 21 章　载入真正的 GPT-2

> **这一章你会得到**：OpenAI 公开的 GPT-2，1.24 亿个参数，在我们自己写的 C++ 程序里写出通顺的英文。还有一个快 14 倍的编译器。  
> **对应代码**：[`download.py`](download.py)、[`old_checkpoint.py`](old_checkpoint.py)、[`bpe.cpp`](bpe.cpp)、[`nearest_dependencies.cpp`](nearest_dependencies.cpp)、[`cached_interpreter.h`](cached_interpreter.h)、[`gpt2.h`](gpt2.h)  
> **Demo**：`./build/ch21_gpt2`（源码 [`demo.cpp`](demo.cpp)）

mini GPT 是我们自己训练的玩具。现在把它换成**真的**：2019 年 OpenAI 发表的 GPT-2 small。

模型的结构和 mini GPT 完全相同，所以**编译器一行都不用改就能编译它**。但是「能编译」和「好用」之间，还有三件事：

1. 真正的 LLM 不是用字符，而是用 **BPE token**。我们需要自己的 tokenizer。
2. 模型大了 357 倍，需要大一号的芯片。
3. 编译器原本有些写法，在大模型上会很慢。

![大小](images/ch21_size.svg)

---

## 1. 下载权重

权重有 548 MB，不适合放进 Git。用一个脚本下载：

```bash
pip install numpy
python3 steps/ch21_gpt2/download.py
```

它会：

1. 从 Hugging Face 的官方空间下载 `pytorch_model.bin`，并检查 **SHA-256 校验码**。只要有一个字节不同，校验码就完全不同，所以可以确定文件没有损坏或被换掉。
2. 读出每个矩阵，写成第 19 章的 `.tgpt` 格式。
3. 下载一些维基百科的文章，给校准和第 22 章的测试用。

没有下载也没关系，demo 的前三段和所有测试都能执行。

### 小心 pickle

PyTorch 的旧格式是用 Python 的 `pickle` 存的。pickle 文件里可以**藏程序代码**，打开时就会执行。所以从网络下载的 `.bin` 模型，不应该直接用 `pickle.load` 打开。

[`old_checkpoint.py`](old_checkpoint.py) 只有 40 行。它继承了 `pickle.Unpickler`，除了「建立张量」需要的几个名字之外，其他一律拒绝：

```python
raise pickle.UnpicklingError(f"refusing to load {module}.{name}")
```

这也是为什么现在大家改用 `safetensors`：它只存数字，根本没有地方藏代码。

### 一个容易错的细节

GPT-2 的矩阵存成 `[输入, 输出]`，我们的是 `[输出, 输入]`，所以要转置。如果忘了，`768 × 768` 的矩阵不会报错，只会悄悄地算错。

---

## 2. BPE：不多不少的切法

第 15 章说过，文字要先切成 token。怎么切？

| 切法 | 优点 | 缺点 |
|---|---|---|
| 一个字符一个 token | 词汇很小，什么都能写 | 一句话变成几百个 token，很慢 |
| 一个单词一个 token | 句子很短 | 词汇无限大，遇到新词就不会了 |
| **BPE** | 常见的词是一个 token，少见的词切成几段 | 要多写一点程序 |

**BPE（byte pair encoding）** 的想法很简单：从单个字节开始，**把最常一起出现的两个合并**，一直重复。

### 怎么学出来？

假设全部的训练文字只有 7 个单词：low 三次、lowest 两次、newest 两次。数一数每一对相邻的字母：

- `l o` 出现 3 + 2 = **5** 次，最多（`o w` 也是 5 次，但 `l o` 先出现），所以先合并成 `lo`。
- 接着 `lo w` 有 5 次，合并成 `low`。
- 接着 `e s` 有 2 + 2 = 4 次，合并成 `es`，然后 `es t` 合并成 `est`。

Demo 的第 1 段：

```bash
./build/ch21_gpt2
```

```
merge 1: l + o (5 times)
merge 2: lo + w (5 times)
merge 3: e + s (4 times)
merge 4: es + t (4 times)
lowest -> low est
```

没有人教它英文，它却自己发现了 `low` 和 `est` 这两个有意义的部分！

OpenAI 用大量的网页文字，做了 50,000 次这样的合并。结果就是一个有 50,000 行的文字文件，每行一对。它就是**整个 tokenizer**：

```
256 个单字节 + 50,000 个合并 + 1 个「文章结束」= 50,257 个 token
```

### 怎么使用？

拿到一个新单词时，照着学习时的顺序再合并一次。**编号越小的越早学到，要先做**：

![BPE](images/ch21_bpe.svg)

```
step 0  |_|l|o|w|e|s|t|     merge no. 19
step 1  |_|l|o|w|es|t|      merge no. 45
step 2  |_l|o|w|es|t|       merge no. 67
step 3  |_l|ow|es|t|        merge no. 140
step 4  |_l|ow|est|         merge no. 1622
step 5  |_low|est|          merge no. 8761
```

程序也很直接：

```cpp
for (size_t i = 0; i + 1 < ids.size(); i++) {
  auto it = merges_.find({ids[i], ids[i + 1]});
  if (it != merges_.end() && (best < 0 || it->second < best)) {
    best = it->second;
    place = i;
  }
}
if (best < 0) return ids;
ids[place] = best;
ids.erase(ids.begin() + static_cast<int64_t>(place) + 1);
```

### 先切成单词

合并之前，要先把句子切成单词。GPT-2 的规则是：

- **空格属于后面的单词**，所以 `world` 和 ` world` 是两个不同的 token。
- 字母、数字、标点分开。
- `'s`、`'t`、`'re` 这类英文缩写单独处理。

```
Hello, world!                   |Hello|,|_world|!|
  ids: 15496 11 995 0
It's 2024.                      |It|'s|_2024|.|
  ids: 1026 338 48609 13
unbelievable                    |un|bel|iev|able|
  ids: 403 6667 11203 540
```

中文呢？「你好」在 UTF-8 里是 6 个字节，GPT-2 把它切成 4 个 token，连一个完整的字都不到。因为训练文字几乎都是英文，中文的字节很少一起出现，没有机会合并。这也是 GPT-2 不会中文的原因之一。

> **怎么确定写对了？** 我们用 Hugging Face 的 `tokenizers` 当标准答案，比较了莎士比亚全集（338,025 个 token）、维基百科（295,877 个）、中文、日文、表情符号和各种奇怪的空格，结果**每一个 token 都相同**。测试里也留了几个例子。

---

## 3. 先用浮点执行

不要急着上芯片。先用第 03 章的解释器和 float32 确认模型是对的。

[`cached_interpreter.h`](cached_interpreter.h) 让解释器也能使用第 20 章的 KV cache：每次执行之后，把输出的 cache 当成下一次的输入。

```
12 layers, 12 heads, width 768, context 1024, vocabulary 50257
"The capital of France is" -> ' the' -100.25 ' now' -100.82 ' a' -100.86
```

> The capital of France is a sprawling metropolis, with a metropolitan area of more than 2 million people, with large-scale cities such as Paris, Lyon and Marseille. It was the birthplace of the French Enlightenment, where

**通顺的英文！** 语法正确，也知道巴黎、里昂、马赛都在法国。但内容不可靠：它没有直接回答 Paris，还把「首都」写得像一个国家。这是 GPT-2 本身的能力，不是我们的错误。它只学过「接下一个字」，没有学过「回答问题」。

怎么知道我们没有算错？拿 200 个 token、每个 50,257 个分数，和 PyTorch 逐一比较：最大的差距是 0.001，而分数本身有 −268 那么大。每一个位置，分数最高的 token 也都一样。

### 让解释器快一点

一个 token 要 1.6 亿次乘加，原本的解释器太慢了。改了两个地方：

- **SIMD**：现代 CPU 可以一条指令算好几个浮点数。但 C++ 编译器不能自己改变浮点加法的顺序，所以我们写成 8 个总和同时累加，它就能帮忙了。
- **多线程**：把输出分成几份，每个 CPU 核心算一份。每一份写在不同的地方，所以结果和线程数量无关。

---

## 4. 换一颗大一号的芯片

原本的芯片是给小 CNN 设计的。GPT-2 光是一个 FFN 的权重就有 2.4 MB，32 KB 的 SPM 太辛苦了。

![两颗芯片](images/ch21_chip.svg)

```cpp
HwConfig hw;
hw.mxu_rows = hw.mxu_cols = 64;
hw.vpu_lanes = 64;
hw.spm_bytes = 1024 * 1024;
hw.dram_bytes_per_cycle = 64;
```

**只改了五个数字。** 从第 06 章开始，我们就把硬件参数放在 `HwConfig` 里，编译器从来没有写死 16 或 32 KB。切块、调度、成本估计，全部会自动配合新的芯片。

这在真实世界很重要：芯片公司每一两年推出新一代，没有人想每次重写编译器。

```
64x64 MXU, 64 VPU lanes, 1024 KB scratchpad, 64 bytes of DRAM per cycle
prefill  16604 instructions, 2562080 cycles for 64 new token(s)
decode    3753 instructions, 2165359 cycles for  1 new token(s)
DRAM: 126.0 MB of constants, 4.7 MB of cache, 131.1 MB in total
```

498 MB 的 float32 权重，变成 126 MB 的 int8。中间结果只要 0.4 MB，因为 12 层轮流使用同一块内存。

---

## 5. 编译器自己也要快

第一次编译 GPT-2 的 prefill 程序，花了 15.3 秒。CNN 只有几百条指令，怎么写都很快。现在有 16,604 条，**平方级**的算法就撑不住了。

什么是平方级？指令变成 10 倍，时间变成 100 倍。例如「每两条指令比较一次」，16,604 条要比 16,604 × 16,603 / 2 ≈ **1.4 亿次**。

先**量测**，再动手：

![编译时间](images/ch21_compile_time.svg)

### 办法一：一样的层，只搜索一次

GPT-2 的 12 层形状完全相同，但我们为每一层都重新搜索最好的切法，做了 12 次一样的事。

现在先把一组运算的所有形状串成一个字符串（`tiling_key`）。如果以前看过同样的字符串，就直接用当时的答案。这种「记住算过的答案」叫做**记忆化（memoization）**，和 KV cache 是同一个想法。

### 办法二：明显不行的，不用细算

输出层有 50,257 个特征，光是「一次算几个特征」就有几百种选择。但很多选择一看就知道不行：

```cpp
if (int64_t{h} * full.w * c + weights_per_channel * c > hw.spm_bytes) continue;
int64_t tiles = int64_t{(full.h + h - 1) / h} * ((full.c + c - 1) / c);
if (found && transfers + tiles * hw.dma_startup >= best.estimated_cycles) continue;
```

- 一块的输出加上它的权重，就比 SPM 大：放不下。
- 权重和结果不管怎么切都要全部搬一次（`transfers`），再加上每一块至少启动一次 DMA。光是这些就超过目前最好的方案：不可能赢。

这叫做**剪枝（pruning）**。它不会改变答案，只是不浪费时间。

### 办法三：只记最近的依赖

![最近的依赖](images/ch21_nearest.svg)

A 写、B 读、C 写、D 读，全部是同一块内存。原本 D 会记下「我要等 A 和 C」。但是 C 已经要等 A 了，所以 D 只记 C 就够。

[`nearest_dependencies.cpp`](nearest_dependencies.cpp) 把内存分成小块，每一块记住最近的使用者。**有人把整块写过一次，更早的记录就可以全部丢掉。** 大部分的块永远只有几笔记录。

列表调度也有一个类似的问题：每排一条指令，就把全部 16,604 条看一遍，找出哪些已经准备好。改成维护一份**准备好的清单**，每次只看清单里的几条。

### 结果

| | 以前 | 现在 |
|---|---:|---:|
| 切块搜索 | 7.0 秒 | 0.2 秒 |
| 指令调度（含依赖分析） | 6.5 秒 | 0.1 秒 |
| 全部 | **15.3 秒** | **1.1 秒** |

最重要的是：**产生的程序和以前完全相同**，一样是 16,604 条指令、2,562,080 个周期。让编译器变快的时候，绝对不能让它变笨。旧的 `build_dependencies` 也还留着，测试会用随机程序确认两种算法代表的顺序完全一样。

（时间是在 4 核心的云端机器上量的，你的电脑会有不同的数字。）

---

## 6. 上芯片，然后……

一切就绪。用和 mini GPT 一样的方法量化成 int8，在芯片上写字：

```
The capital of France is satisfactorybulnessbi"s-"case**''"RELATED" birth--."...over​-
bit-exact with the interpreter: 5 of 5 positions
```

**完全是乱码。**

先别怀疑编译器。它和 int8 解释器逐位一致，所以程序忠实地执行了 int8 的图。问题在图本身：**我们的量化方法，对 GPT-2 不管用。**

同样的方法，在 mini GPT 上只让 loss 增加了 0.002。GPT-2 到底有什么不同？这是下一章的主题。

---

## 7. 改了哪些文件？

| 文件 | 改变 |
|---|---|
| `ch03_interpreter/parallel.h` | 新增：多线程与 SIMD 点积 |
| `ch06_simulator/simulator.cpp` | 大的矩阵乘法用多线程模拟 |
| `ch09_tiling/tiling.cpp` | `tiling_key`、剪枝 |
| `ch11_schedule/scheduler.cpp` | 准备好的清单；只更新改变的数值 |
| `ch14_compiler/compiler.cpp` | 相同形状的组，重复使用切法 |

---

## 8. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 忘了转置 GPT-2 的矩阵 | 正方形的矩阵不会报错，但写出乱码 | 和 PyTorch 比较分数 |
| 用错 GELU 的公式 | 结果很接近，但不完全相同 | GPT-2 用 tanh 近似，`approximate = 1` |
| 提示的最后多一个空格 | 模型写得很差 | 空格属于下一个单词，不要自己先加 |
| 直接打开来路不明的 pickle | 可能执行恶意代码 | 用 safetensors，或限制可以载入的类型 |
| 没有量测就开始优化 | 花很多时间，改到不重要的地方 | 先看每个阶段各花多久 |

---

## 9. 练习

1. 用第 2 节的 7 个单词，如果 newest 有 6 个而不是 2 个，第一次会合并哪一对？
2. GPT-2 的词汇有 50,257 个，宽度 768。用 float32，token 表要几 MB？
3. 指令从 16,604 条增加到 166,040 条，两两比较要几次？
4. 为什么剪枝不会漏掉最好的切法？
5. 动手：把 `large_chip()` 的 `spm_bytes` 改成 256 KB，decode 的周期会变多少？

<details>
<summary>答案</summary>

1. `w e` 出现 2 + 6 = 8 次，`e s` 出现 2 + 6 = 8 次，`s t` 也是 8 次。平手时选先出现的。单词按 low、lowest、newest 的顺序看，`w e` 在 lowest 里最先出现，所以合并 **`w e`**。
2. 50,257 × 768 × 4 = 154,389,504 字节，大约 **154 MB**，占整个模型的 31%。
3. 166,040 × 166,039 / 2 ≈ **138 亿次**，是原来的 100 倍。
4. 它只跳过「一定放不下」或「一定更慢」的选择。必要的 DMA 时间是周期数的**下限**，如果连下限都不比目前最好的少，真正的周期数更不可能。
5. 用 demo 的第 5 段看结果。decode 的时间主要花在读权重，权重不管 SPM 多大都要读一遍，所以影响不会太大。

</details>

---

## 本章小结

- 结构相同，编译器不用改就能编译大 357 倍的模型。
- BPE 从单字节开始，照编号合并。一个 50,000 行的文件就是整个 tokenizer。
- 浮点版的分数和 PyTorch 最多差 0.001。
- 硬件参数集中在 `HwConfig`，换芯片只要改五个数字。
- 先量测，再用记忆化、剪枝和更好的数据结构，编译快 14 倍，而且程序不变。
- 直接量化 GPT-2，会得到乱码。

> **面试时可以这样说**：「我把真正的 GPT-2 124M 载入自己的编译器，用 C++ 实现 BPE tokenizer，在 60 多万个 token 上和 Hugging Face 完全一致，浮点 logits 和 PyTorch 差距在 0.001 以内。大模型暴露了编译器里平方级的算法，我用 profiling 找出热点，以记忆化、分支剪枝，以及按地址分块、只保留最近依赖的分析，把编译时间从 15 秒降到 1.1 秒，而且生成的程序完全不变。」

上一章：[第 20 章　KV cache](../ch20_kv_cache/README.md)　｜　下一章：[第 22 章　LLM 量化](../ch22_llm_quant/README.md)
