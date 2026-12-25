# 第 04 章　图优化

> **这一章你会得到**：八个优化 pass 和一个 pass manager，把 CNN 从 22 个运算缩减到 17 个。  
> **对应代码**：[`passes.h`](passes.h)、[`passes.cpp`](passes.cpp)  
> **Demo**：`./build/ch04_passes`（源码 [`demo.cpp`](demo.cpp)）

---

## 1. 为什么需要这一步？

训练框架产生的图，是为了「方便训练」而不是「方便执行」。里面有很多可以省掉的东西。

**图优化（graph-level optimization）** 就是改写这张图，让它更短更好，**但答案不变**。

它发生在最前面，这时程序还很「抽象」：我们看到的是 `Conv2D`、`BatchNorm`，而不是几百条指令。**越抽象的层次，越容易做大幅度的改动。** 到了指令层才想把 BatchNorm 消掉，就几乎不可能了。

### 什么是 pass？

一个 **pass** 就是一个「把图扫过一遍并改写」的函数：

```cpp
bool constant_fold(Graph& g);   // 有改动就返回 true
```

编译器不是一个巨大的函数，而是**很多个小 pass 排成一列**。每个只做一件事，容易写、容易测、容易重新组合。

---

## 2. 四个打扫房间的 pass

![四种清理](images/ch04_cleanup.svg)

### ① 删掉恒等运算（identity elimination）

```cpp
if (g.nodes[i].op == OpKind::Identity) {
  g.replace_all_uses(g.nodes[i].output, g.nodes[i].inputs[0]);
  erase_node(g, static_cast<int>(i));
  changed = true;
}
```

「用到我输出的人，都改用我的输入」，然后删掉自己。**这个「先改接线，再删节点」的动作，是几乎所有 pass 的基本招式。**

### ② 常量折叠（constant folding）

如果所有输入都是常量，结果在编译时就能算出来。怎么算？**直接请解释器帮忙**：

```cpp
Tensor result = eval_node(g, n, args);
Value& out = g.values[n.output];
out.is_const = true;
out.data = result;
erase_node(g, static_cast<int>(i));
```

运算消失了，它的输出变成一个常量。不必为每种运算写折叠规则，这是有解释器的额外好处。

### ③ 公共子表达式消除（CSE, Common Subexpression Elimination）

同样的计算做了两次，就留一次。怎么知道「同样」？为每个运算产生一个**指纹**：运算种类 + 输入编号 + 所有设定。

```cpp
std::map<std::string, int> seen;  // key -> value id of the first computation
...
std::string key = cse_key(g.nodes[i]);
auto it = seen.find(key);
if (it == seen.end()) {
  seen[key] = g.nodes[i].output;
```

指纹一样，后来的那个就改用第一个的结果。

**这里 SSA 帮了大忙**：输入编号相同，就保证内容相同，因为值永远不会被改掉。如果变量可以重复赋值，就还得检查两次计算之间 `x` 有没有被动过。

### ④ 死代码消除（DCE, Dead Code Elimination）

结果没人用的运算，不用算。注意是**从后往前**扫：

```cpp
for (int i = static_cast<int>(g.nodes.size()) - 1; i >= 0; i--) {
  int out = g.nodes[i].output;
  if (g.users_of(out).empty() && !g.is_output(out)) {
```

为什么？删掉最后一个没用的运算后，喂给它的那个也可能变得没用。从后往前走，一次就能清完整串。

---

## 3. 把 BatchNorm 揉进卷积

![Conv + BatchNorm](images/ch04_bn.svg)

上一章看到，推理时 BatchNorm 只是「乘一个数，再加一个数」。而卷积也是「乘上 w，再加 b」。两条直线接在一起，还是一条直线：

```
bn(conv(x)) = k·(w·x + b − mean) + β
            = (k·w)·x + (k·(b − mean) + β)
              └新权重┘   └──── 新 bias ────┘
```

代码就是这条公式，每个输出通道做一次：

```cpp
float k = gamma.f32[c] / std::sqrt(var.f32[c] + bn.attrs.eps);
for (int64_t j = 0; j < per_channel; j++) weight.f32[c * per_channel + j] *= k;
bias.f32[c] = k * (bias.f32[c] - mean.f32[c]) + beta.f32[c];
```

**手算**：w = 2，b = 1，k = 0.5，mean = 3，β = 4。新 w = 1，新 b = 0.5 × (1 − 3) + 4 = 3。用 x = 10 验证：原本 (2×10+1−3)×0.5+4 = 13；新的 1×10+3 = 13 ✓。

### 什么时候不能做？

如果卷积的结果**还有别人在用**，改掉权重就会害到那个人。所以条件里一定要有：

```cpp
g.has_single_use(bn.inputs[0])
```

每个优化都要回答两个问题：**合法吗（legality）？** 和 **划算吗（profitability）？** 忘了前者会算错，忘了后者会变慢。

---

## 4. 布局转换：NCHW → NHWC

PyTorch 给我们 NCHW，加速器想要 NHWC（第 01 章）。直接改全图很容易出错，编译器有个漂亮的套路：

![布局转换](images/ch04_layout.svg)

**第一步：先求正确，不管多笨。** 每个 4 维运算前面都插一个 Transpose 转成 NHWC，后面再插一个转回 NCHW。对外面的人来说，什么都没变，所以**一定是对的**。卷积的权重也一起转，从 `[O, I, H, W]` 变成 `[O, H, W, I]`。

**第二步：用几条小规则清理。**

| 规则 | 说明 |
|---|---|
| 排列等于「不变」的 Transpose | 删掉 |
| Transpose 接 Transpose | 合并成一个；转过去又转回来会变成「不变」，再被上一条删掉 |
| Transpose 接 Gemm | 改成提前打乱 Gemm 的权重 |
| 对常量的 Transpose | 被**常量折叠**吃掉，权重在编译时就转好了 |

合并的公式只有一行：

```cpp
for (int q : n.attrs.perm) merged.push_back(g.nodes[p].attrs.perm[q]);
```

最后一条规则值得想一下。全连接层把输入摊平成一条，Transpose 只是把这一条**打乱顺序**。既然如此，不如把权重的列用同样方式打乱，输入就不用动了。运行时的工作变成编译时的工作，又一次。

四条规则没有一条知道「布局转换」这件大事，但合起来就把所有多余的 Transpose 消光了，只剩输入端的一个。

---

## 5. Pass Manager：跑到不再变化为止

pass 之间会互相制造机会：

- 布局转换插入「常量的 Transpose」→ 常量折叠可以处理
- 合并 Transpose → 留下没人用的节点 → DCE 可以处理

谁先谁后？最简单的答案：**一直重复，直到没有人改动任何东西**。这叫跑到 **fixpoint（不动点）**。

```cpp
for (int round = 1; round <= kMaxRounds; round++) {
  bool changed = false;
  for (const Pass& pass : passes_) {
    size_t before = g.nodes.size();
    if (!pass.run(g)) continue;
    verify(g);  // catch a broken pass right where it happened
    changed = true;
    ...
  }
  if (!changed) return round;
}
```

两个细节：

- **每个 pass 之后都 `verify`。** 坏掉时立刻知道是哪个 pass，不用在最后面大海捞针。
- **有次数上限。** 如果两个 pass 互相取消对方的工作，就会无穷循环。上限会把它变成一条清楚的错误信息。

---

## 6. 跑起来

```bash
./build/ch04_passes
```

第 1 段用一张故意写得很笨的图，每次跑一个 pass：

```
== 1. A deliberately clumsy graph ==
graph clumsy {
  input  %x : f32[1, 4]
  %dropout = Identity(%x) : f32[1, 4]
  %c_sum = Add(@c1, @c2) : f32[1, 4]
  %a = Relu(%dropout) : f32[1, 4]
  %b = Relu(%x) : f32[1, 4]
  %forgotten = Softmax(%a) : f32[1, 4]
  %ab = Add(%a, %b) : f32[1, 4]
  %y = Add(%ab, %c_sum) : f32[1, 4]
  return %y
}

-- after eliminate_identity
graph clumsy {
  input  %x : f32[1, 4]
  %c_sum = Add(@c1, @c2) : f32[1, 4]
  %a = Relu(%x) : f32[1, 4]
  %b = Relu(%x) : f32[1, 4]
  %forgotten = Softmax(%a) : f32[1, 4]
  %ab = Add(%a, %b) : f32[1, 4]
  %y = Add(%ab, %c_sum) : f32[1, 4]
  return %y
}

-- after constant_fold
graph clumsy {
  input  %x : f32[1, 4]
  %a = Relu(%x) : f32[1, 4]
  %b = Relu(%x) : f32[1, 4]
  %forgotten = Softmax(%a) : f32[1, 4]
  %ab = Add(%a, %b) : f32[1, 4]
  %y = Add(%ab, @c_sum) : f32[1, 4]
  return %y
}

-- after common_subexpression
graph clumsy {
  input  %x : f32[1, 4]
  %a = Relu(%x) : f32[1, 4]
  %forgotten = Softmax(%a) : f32[1, 4]
  %ab = Add(%a, %a) : f32[1, 4]
  %y = Add(%ab, @c_sum) : f32[1, 4]
  return %y
}

-- after dead_code
graph clumsy {
  input  %x : f32[1, 4]
  %a = Relu(%x) : f32[1, 4]
  %ab = Add(%a, %a) : f32[1, 4]
  %y = Add(%ab, @c_sum) : f32[1, 4]
  return %y
}
```

7 个运算变成 3 个。注意 `%b` 被并入 `%a` 后，`Add(%a, %a)` 用了同一个值两次。

第 2 段是真正的 CNN：

```
== 2. The real CNN ==
  fold-conv-batchnorm: 22 -> 17 nodes
  convert-layout-nhwc: 17 -> 51 nodes
  simplify-transposes: 51 -> 37 nodes
  absorb-flatten: 37 -> 37 nodes
  constant-fold: 37 -> 32 nodes
  dce: 32 -> 18 nodes
  simplify-transposes: 18 -> 18 nodes
  dce: 18 -> 17 nodes
graph cnn {
  input  %x : f32[1, 1, 28, 28]
  %x.nhwc = Transpose(%x) perm=[0, 2, 3, 1] : f32[1, 28, 28, 1]
  %conv1 = Conv2D(%x.nhwc, @conv1.weight_bn.nhwc, @conv1.bias_bn) stride=1 pad=1 NHWC : f32[1, 28, 28, 16]
  %relu1 = Relu(%conv1) : f32[1, 28, 28, 16]
  %conv2 = Conv2D(%relu1, @conv2.weight_bn.nhwc, @conv2.bias_bn) stride=1 pad=1 NHWC : f32[1, 28, 28, 16]
  %relu2 = Relu(%conv2) : f32[1, 28, 28, 16]
  %conv3 = Conv2D(%relu2, @conv3.weight_bn.nhwc, @conv3.bias_bn) stride=1 pad=1 NHWC : f32[1, 28, 28, 16]
  %add = Add(%relu1, %conv3) : f32[1, 28, 28, 16]
  %relu3 = Relu(%add) : f32[1, 28, 28, 16]
  %pool1 = MaxPool(%relu3) kernel=2 stride=2 pad=0 NHWC : f32[1, 14, 14, 16]
  %conv4 = Conv2D(%pool1, @conv4.weight_bn.nhwc, @conv4.bias_bn) stride=1 pad=1 NHWC : f32[1, 14, 14, 32]
  %relu4 = Relu(%conv4) : f32[1, 14, 14, 32]
  %pool2 = MaxPool(%relu4) kernel=2 stride=2 pad=0 NHWC : f32[1, 7, 7, 32]
  %conv5 = Conv2D(%pool2, @conv5.weight_bn.nhwc, @conv5.bias_bn) stride=1 pad=1 NHWC : f32[1, 7, 7, 64]
  %relu5 = Relu(%conv5) : f32[1, 7, 7, 64]
  %gap = AvgPool(%relu5) kernel=7 stride=7 pad=0 NHWC : f32[1, 1, 1, 64]
  %fc = Gemm(%gap, @fc.weight_perm, @fc.bias) : f32[1, 10]
  %softmax = Softmax(%fc) : f32[1, 10]
  return %softmax
}
largest change of the output: 1.3e-09
```

读这份记录很有意思：

- BatchNorm 折叠：22 → 17，五个 BatchNorm 全部消失。
- 布局转换：17 → **51**，先变得更糟！
- 后面几个 pass 把 51 收回到 17。
- 权重名字留下了痕迹：`conv1.weight_bn.nhwc` = 融合过 BatchNorm、又转过布局的权重。
- 输出的变化只有 10⁻⁹ 左右，这是浮点舍入造成的。

### 一个真实的故事

这个项目的第一版里，Relu 和 Add 没有做布局转换，因为它们「在哪种布局都能算」。两个示范模型都正常。但用随机生成的模型测试时，有些图的 Transpose 会卡在中间消不掉。现在的版本统一转换所有 4 维运算，规则反而变少了。**随机测试会找到你想不到的组合**，第 12 章会介绍它怎么做。

---

## 7. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| CSE 的指纹漏掉某个设定 | kernel 2 和 kernel 3 的池化被当成同一个 | 指纹要含所有设定；有专门的测试 |
| 直接修改共用的权重 | 另一个使用者的答案跟着变 | 复制一份再改 |
| 边走边删时仍然 `i++` | 跳过被删节点的下一个 | 只有没删的时候才 `i++` |
| 两个 pass 互相抵消 | 无穷循环 | 次数上限 |

---

## 8. 练习

1. `Transpose(perm={0,2,3,1})` 接 `Transpose(perm={0,3,1,2})`，用合并公式算出结果。
2. 为什么 CSE 之后常常要再跑 DCE？本章的实现是哪一行让它们不必依赖彼此？
3. 动手：加一个 pass，把 `Relu(Relu(x))` 变成 `Relu(x)`，并写一个测试。
4. `Add(x, 0)` 可以变成 `x`。写这个 pass 时要检查什么？

<details>
<summary>答案</summary>

1. merged[i] = p[q[i]]，p = {0,2,3,1}，q = {0,3,1,2}：p[0]=0，p[3]=1，p[1]=2，p[2]=3 → {0,1,2,3}，就是「不变」。
2. 在一般编译器里，CSE 只改接线，被取代的运算会留在原地等 DCE。我们的 CSE 在 `replace_all_uses` 之后直接 `erase_node`，所以自己就清干净了。但喂给它的那些运算仍可能变成死代码。
3. 参考写法见最下面。
4. 其中一个输入必须是常量，而且**每个元素**都是 0。两个输入都可能是那个 0，所以两边都要检查。

第 3 题的写法：

```cpp
bool merge_relu(Graph& g) {
  bool changed = false;
  for (Node& n : g.nodes) {
    if (n.op != OpKind::Relu) continue;
    int p = g.producer_of(n.inputs[0]);
    if (p < 0 || g.nodes[p].op != OpKind::Relu) continue;
    n.inputs[0] = g.nodes[p].inputs[0];  // 前一个 Relu 若没人用了，交给 DCE
    changed = true;
  }
  return changed;
}
```

</details>

---

## 本章小结

- pass = 小型、专一、保持答案不变的改写。
- 核心招式：改接线（`replace_all_uses`）再删节点。
- 「先插入、再消除」让复杂的转换变成几条明显正确的规则。
- 跑到不动点，每一步都验证。

> **面试时可以这样说**：「我实现了 constant folding、CSE、DCE、Conv-BN folding 和 layout propagation，由 pass manager 跑到 fixpoint 并在每个 pass 后验证。布局转换采用先插入 transpose 再化简的做法，最后只剩输入端一个。」

上一章：[第 03 章](../ch03_interpreter/README.md)　｜　下一章：[第 05 章　int8 量化](../ch05_quantize/README.md)
