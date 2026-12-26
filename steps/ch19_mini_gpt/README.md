# 第 19 章　完整的 mini GPT

> **这一章你会得到**：一个完整的多头 GPT，由我们的编译器编译成一个程序，在芯片上一个字一个字写出莎士比亚风格的剧本。  
> **对应代码**：[`gpt_graph.cpp`](gpt_graph.cpp)、[`views.cpp`](views.cpp)、[`move_value_bias.cpp`](move_value_bias.cpp)、[`text_generator.cpp`](text_generator.cpp)、[`gpt_weights.cpp`](gpt_weights.cpp)、[`characters.h`](characters.h)、[`train.py`](train.py)  
> **Demo**：`./build/ch19_mini_gpt`（源码 [`demo.cpp`](demo.cpp)）

零件都齐了。第 17 章让芯片会算矩阵乘法，第 18 章让它会算 softmax、GELU、LayerNorm。这一章把它们组成一个**真正会写字的 GPT**。

路上还有两个新问题：

1. **多头**要把矩阵切开，再接起来。切开和接起来都要搬数据，而搬数据很贵。
2. GPT-2 的 **V 有 bias**，第 17 章的转置技巧用不了。

这两个问题的答案，都是「**不用真的做**」。

---

## 1. 我们要编译的模型

| | mini GPT | GPT-2 small |
|---|---:|---:|
| 层数 | 3 | 12 |
| 头数 | 4 | 12 |
| 宽度（每个 token 几个数字） | 96 | 768 |
| 最多看几个 token | 64 | 1,024 |
| 词汇 | 65 个字符 | 50,257 个 token |
| 参数 | 348,096 | 124,439,808 |

结构完全相同，只是小很多。训练数据是莎士比亚的剧本，1.1 MB 的英文。我们用最简单的 tokenizer：**一个字符就是一个 token**，总共 65 种，包括大小写字母、标点和换行。

`train.py` 用 CPU 训练大约 5 分钟。权重已经放在 `models/` 里，不用自己训练。

---

## 2. 谁做什么？

![整体](images/ch19_overview.svg)

- **CPU 做头和尾**：把字符变成编号、查 embedding 表、最后抽出下一个字。
- **芯片做中间**：3 层 Block、最后的 LayerNorm、输出层。

为什么 embedding 不放在芯片上？第 15 章说过，它只是**查表**：编号 30，就拿出第 30 行。没有乘法，芯片帮不上忙，而且表可以很大（GPT-2 的有 3,800 万个数字）。CPU 拿出需要的几行，再送过去就好：

```cpp
for (int i = 0; i < w.width; i++) x.f32[int64_t{t} * w.width + i] = token[i] + position[i];
```

为什么抽签也在 CPU？因为它要用随机数，而且用户可能想换抽签的方法。这种「常常改变、计算很少」的工作，最适合留在软件里。

---

## 3. 多头：切开与接起来

第 16 章说过，实际的程序会用一个大矩阵，一次算出所有头的 Q，再切开来用。我们的图也这样写：

```
q        = MatMul(x, Wq)              [64, 96]
head0.q  = Slice(q, features 0..23)   [64, 24]
head1.q  = Slice(q, features 24..47)  [64, 24]
...
每个头各自算 attention
...
all      = Concat(head0, head1, head2, head3)    [64, 96]
```

`Slice` 是切一块出来，`Concat` 是并排接起来。如果老实地做，每个头要把自己的 24 列抄到新的地方，算完再抄回去。

### 数据其实已经在那里了

看一个可以画出来的例子。2 个 token、4 个特征、2 个头，每个数字 1 个字节：

![views](images/ch19_views.svg)

头 1 要的数字，在 Q 里面的 +2、+3、+6、+7。它们**已经在内存里了**，只是不连续。只要告诉 DMA：「从 +2 开始，每行拿 2 个字节，下一行往后跳 4」，就能直接读。

写也一样。头 1 的结果，直接写到最终位置的 +2、+3、+6、+7。四个头都写完，「接起来」就自动完成了。

所以 Slice 和 Concat **一条指令都不用**。这种没有自己的内存、只是别人家的一个窗口的张量，叫做 **view**。

> **类比**：老师发一张大表格，四个小组各负责几列。没有人需要把表格剪开再粘回去，大家直接在自己的那几列上写字。

Demo 的第 1 段印出每个张量住在哪里：

```bash
./build/ch19_mini_gpt
```

```
q             owns 8 bytes
head0.q       view of q    row 0 at +0, row 1 at +4
head0.result  view of all  row 0 at +0, row 1 at +4
head1.q       view of q    row 0 at +2, row 1 at +6
head1.result  view of all  row 0 at +2, row 1 at +6
all           owns 8 bytes
```

### 写成代码

一个 view 只需要三个数字，加在 `Value` 里：

```cpp
int view_of = -1;         // the value that owns the memory, -1: this one does
int64_t view_offset = 0;  // bytes from the start of the owner
int view_stride = 0;      // bytes from one row to the next, 0: rows are contiguous
```

`stride`（步幅）就是「下一行隔多远」。Slice 的计算很直接：

```cpp
part.view_of = whole.view_of >= 0 ? whole.view_of : n.inputs[0];
part.view_offset = whole.view_offset + n.attrs.begin * (n.attrs.axis == 1 ? stride : 1);
part.view_stride = static_cast<int>(stride);
```

切特征时，起点往右移 `begin` 个字节；切行时，往下移 `begin` 行。第一行处理「view 的 view」：主人的主人，才是真正的主人。

Concat 刚好相反。**不是结果指向输入，而是输入指向结果**：结果先占好一整块地，每个输入分到其中几列。

### 编译器的其他部分要改什么？

| 哪里 | 以前 | 现在 |
|---|---|---|
| 内存规划（第 08 章） | 每个张量占一块内存 | 只有主人占内存 |
| 排序（第 11 章） | 每个张量只有一个生产者 | 一块内存可能由 4 个头一起写 |
| 切块与代码生成 | 整行连续，一次搬完 | 有 stride 时，一行一行搬 |
| 量化（第 05 章） | 每个张量有自己的 scale | 接在一起的张量，**必须用同一个 scale** |

最后一点最容易忘。四个头写在同一块内存里，之后的全连接层把它当成一个矩阵来读，只有一个 scale。所以四个头要一起商量，用最大的那一个：

```cpp
// The inputs of a Concat will share one piece of memory, so they must share one scale.
for (const Node& n : g.nodes) {
  if (n.op != OpKind::Concat) continue;
  for (int in : n.inputs) scale[in] = scale[n.output];
}
```

### 什么时候不能用 view？

如果同一个张量，被两个不同的 Concat 使用，它就不可能同时住在两个地方。这时候一定要真的抄一份。GPT 不会发生这种事，所以我们的编译器只检查，遇到就报错：

```
'b' cannot be computed directly into 'd': it already has a place
```

**宁可清楚地报错，也不要悄悄算错。**

---

## 4. V 有 bias，怎么办？

第 17 章用 `(a·bᵀ)ᵀ = b·aᵀ` 消掉 V 的转置，条件是 V 没有 bias。但 GPT-2 的 V 是 `x · Wᵀ + b`。

第 16 章有一个事实可以帮忙：softmax 之后，**每一行的比例加起来是 1**。

![移动 bias](images/ch19_bias.svg)

每个 token 的 V 都多了同一个 b。按比例混合之后，b 总共被加了 100%，刚好是一个完整的 b。所以先加、后加都一样：

```
A · (V + b) = A · V + b
```

Demo 的第 2 段：

```
A * (V + b) = 0.25 x 12 + 0.75 x 16 = 15
A * V + b   = 0.25 x 2 + 0.75 x 6 + 10 = 15
```

后加要多一条指令吗？不用。「混合」本来就是一个 MatMul，而 MatMul 的参数表里，**每个输出特征本来就有一格 bias**，只是以前填 0。

这个改写叫 `move_value_bias`，是一个新的图优化。它的条件很严格：比例必须真的来自 softmax，而且 V 不能有其他读者。少检查一个，答案就会悄悄地错。

---

## 5. 12 个转置，怎么全部消失？

现在把所有规则放在一起。原本的图里，每个头各转置一次自己的 V，3 层 × 4 头 = 12 个 Transpose。编译器要走四步：

![转置消失](images/ch19_transpose.svg)

第 ② 步是一条新规则：**先切再转置，等于先转置再切**（切特征变成切行）。

这一步看起来没有好处，转置还是一样多。但是现在每个头都在转置**同一个** V，第 04 章的 CSE（消除重复计算）一看，全部一样，就合并成一个。接着 bias 移走，最后一个转置也消失了。

Demo 的第 3 段，印出编译器实际做的事：

```
before:  6 Add  12 CausalSoftmax  3 Concat  3 Gelu  7 LayerNorm  43 MatMul  36 Slice  12 Transpose
  simplify-transposes: 122 -> 134 nodes
  cse: 134 -> 125 nodes
  dce: 125 -> 113 nodes
  move-value-bias: 113 -> 113 nodes
  simplify-transposes: 113 -> 110 nodes
after:   6 Add  12 CausalSoftmax  3 Concat  3 Gelu  7 LayerNorm  43 MatMul  36 Slice
```

注意第一行：节点从 122 个**变多**成 134 个。有时候要先退一步，才能进两步。这就是第 04 章的 `PassManager` 要反复执行所有 pass，直到没有变化的原因。没有任何一个 pass 知道完整的计划，但是合作起来，12 个转置全部消失。

---

## 6. 浮点和 int8，差多少？

怎么知道一个 GPT 好不好？让它读**从来没看过的文字**，看它猜得准不准。

对每个位置，模型会给正确的下一个字一个概率 p。我们用 `-log(p)` 当分数，叫做**损失（loss）**：

| 给正确答案的概率 | loss |
|---:|---:|
| 100% | 0 |
| 50% | 0.69 |
| 10% | 2.30 |
| 1/65（完全用猜的） | 4.17 |

越低越好。Demo 的第 4 段，用 16 段、每段 64 个字的新文字测量：

```
average loss: float32 1.449, int8 1.451. A model that knows nothing: 4.174
16 of 16 windows are bit-exact with the interpreter
```

int8 只比浮点差一点点。而且 16 段全部和解释器逐位一致，所以这一点差距来自量化，不是编译器算错。

> **别高兴得太早。** mini GPT 的数字都很乖。第 22 章会看到，同样的方法用在真正的 GPT-2 上，结果会惨不忍睹。

---

## 7. 快不快？

| 逐一打开优化 | 周期 | 加速 | DRAM 流量 | 中间结果占用 |
|---|---:|---:|---:|---:|
| 什么都不做 | 330,676 | 1.00× | 1,361,820 B | 446,528 B |
| + 融合 | 298,972 | 1.11× | 1,116,060 B | 286,784 B |
| + 内存规划 | 298,972 | 1.11× | 1,116,060 B | **36,864 B** |
| + 引擎并行 | 291,580 | 1.13× | 1,116,060 B | 36,864 B |
| + 双缓冲与列表调度 | **196,879** | **1.68×** | 1,189,788 B | 36,864 B |

- **内存规划省了 12 倍**。因为 3 层长得一样，第 1 层用过的内存，第 2 层可以再用。层数越多，省得越多：GPT-2 有 12 层，中间结果的占用几乎不会增加。
- **双缓冲贡献最大**，虽然流量多了一点。它让 DMA 搬下一块的同时，MXU 可以算这一块。
- 如果 Slice 和 Concat 真的去抄，会多 48 次复制、21,504 个周期，慢 11%。用 view 就是 0。

```
total 196879 cycles, 23992320 MACs, DRAM read 909148 B, written 280640 B
  DMA busy  188660 cycles ( 95.8%)
  MXU busy  108352 cycles ( 55.0%)
  VPU busy   53992 cycles ( 27.4%)
  1995 instructions, 50 groups
```

---

## 8. 让它写字

写一个字，要这样做：

```cpp
std::vector<int> TextGenerator::generate(std::vector<int> ids, int count, const Sampling& s) {
  std::mt19937 rng(s.seed);
  for (int i = 0; i < count; i++) ids.push_back(pick_word(next_scores(ids), s.temperature, s.top_k, rng));
  return ids;
}
```

`next_scores` 把目前的文字整个送进模型，只拿最后一个字的那一行分数。有两个小问题要处理：

- **文字还不到 64 个字**：程序的形状是固定的，永远处理 64 个 token。后面的空位补 0 就好。因为因果遮罩，前面的 token 看不到后面，所以补什么都不影响答案。
- **文字超过 64 个字**：只保留最近的 64 个，更早的就忘了。

给它 `ROMEO:`，看看它写什么：

```
ROMEO:
Tyre is; and I may do him considered you.
Well, father, thou wilt should keep myself,
So sound not for use the toward with power.

CLARENCE:
Not like that he country the name!
Where do now I am for a 
```

意思不通，但是别忘了，它只有 35 万个参数，而且是**一个字母一个字母**写的。没有人教过它英文单词怎么拼、剧本要换行、角色的名字要大写加冒号。这些全部是它自己学会的。（在你的电脑上，浮点数的舍入可能有一点点不同，写出来的句子也就可能不一样。）

**而且从头到尾，都是我们自己的编译器、在我们自己的芯片上、只用 int8 算出来的。**

---

## 9. 一个很浪费的地方

```
200 characters, 196879 cycles per character
```

每写一个字，都要把前面 64 个字**全部重新算一次**。写第 51 个字时，前 50 个字的 K 和 V，跟上一次算的完全相同，但我们还是老实地重算。

这很浪费。下一章的 KV cache 就是要解决它。

---

## 10. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 接在一起的张量用不同的 scale | 某几个头的结果被放大或缩小 | 全部用 Concat 结果的 scale |
| 第一个头写完，就以为整块好了 | 读到还没算完的头 | 读者要等**所有**生产者 |
| 第一个头写完，就把内存让出去 | 后面的头盖到别人 | 生命周期从第一个生产者到最后一个读者 |
| 移动 bias 时，没检查比例来自 softmax | 每行加起来不是 1，答案错 | 规则要检查来源 |
| 补 0 之后，读最后一行 | 读到空位的分数 | 读「最后一个真正的 token」那一行 |

---

## 11. 练习

1. Q 的形状是 `[64, 96]`，有 4 个头。第 2 个头（从 0 开始数）的 view，offset 和 stride 是多少？它的第 10 行从哪个字节开始？
2. 把 12 层的模型换成 24 层，常量（权重）的大小会怎样？中间结果的内存呢？
3. 如果 softmax 换成别的函数，每行加起来不是 1 而是 2，`A · (V + b)` 等于什么？
4. 为什么不能让 Slice 之后的四个头，在内存里各自连续（像 `[4, 64, 24]`）？这样读起来不是更快吗？
5. 动手：把 `Sampling` 的 `temperature` 改成 0，再改成 2，各生成一次。结果有什么不同？

<details>
<summary>答案</summary>

1. offset = 2 × 24 = **48**，stride = **96**。第 10 行从 48 + 10 × 96 = **1,008** 开始。
2. 权重变成大约 2 倍，因为每一层都有自己的权重。中间结果几乎**不变**，因为每一层可以重复使用同一块内存。
3. `A · V + 2b`。所以规则不是完全不能用，只是 b 要乘上那个总和。
4. 算 Q 的全连接层一次算出 96 个特征，自然的结果就是 `[64, 96]`。要变成 `[4, 64, 24]`，写出去时就要一小段一小段写，代价只是从「读」移到「写」。有些芯片会这样做，因为 Q 只写一次，却可能被读很多次。
5. 0 的时候，永远选分数最高的字，很容易开始重复同样的句子。2 的时候几乎是乱选，会出现很多不存在的单词。

</details>

---

## 本章小结

- 查表和抽签留给 CPU，中间全部在芯片上，每个字只交接一次。
- Slice 和 Concat 可以是 view：不搬数据，只算地址。
- 接在一起的张量，要共用内存、共用 scale，还有多个生产者。
- 用「每行加起来是 1」，可以把 V 的 bias 往后移。
- 几个简单的 pass 反复合作，就能完成复杂的改写。

> **面试时可以这样说**：「我的编译器可以把一个 GPT-2 架构的模型，从图编译到 int8 指令。多头的 split 和 concat 用零拷贝的 view 实现，内存规划因此要支持多个生产者写入同一块 buffer，量化也要统一它们的 scale。我写了一个 pass，利用 softmax 每行和为 1，把 V 的 bias 移到 attention 之后，再配合 CSE 与转置规则，让所有 Transpose 消失。int8 的 loss 只比 float 高不到 0.01，并且逐位符合参考解释器。」

上一章：[第 18 章　整数的非线性运算](../ch18_nonlinear/README.md)　｜　下一章：[第 20 章　KV cache](../ch20_kv_cache/README.md)
