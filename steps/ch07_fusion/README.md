# 第 07 章　算子融合

> **这一章你会得到**：把 15 个各自为政的运算，合并成 6 组，DRAM 流量减少 61%。  
> **对应代码**：[`fusion.h`](fusion.h)、[`fusion.cpp`](fusion.cpp)  
> **Demo**：`./build/ch07_fusion`（源码 [`demo.cpp`](demo.cpp)）

---

## 1. 为什么需要这一步？

最直接的编译方式是一次做一个运算：从 DRAM 载入，计算，存回 DRAM，再做下一个。

问题是，Conv 刚把结果存回去，Relu 马上又把它读回来。这一来一回完全是浪费。

**算子融合（operator fusion）**：把连续的几个运算合成一组，中间结果留在 SPM 里，直接交给下一个。

> **类比**：切好的葱不需要先放回冰箱，再拿出来下锅。

![融合](images/ch07_fusion.svg)

> **小心名词**：第 04 章把 BatchNorm 并进卷积叫**折叠（folding）**，结果是运算变少了。这里的融合不会减少运算，只是改变**执行方式**。两者在业界都常被叫做 fusion。

---

## 2. 两种融合的好处

**第一种：省搬运。** 中间结果不进出 DRAM。Conv → Relu → Pool 从 6 次搬运变成 2 次。

**第二种：省指令。** 第 06 章说过，`Conv` 指令最后一定会把结果夹到 [min, max]。把 min 设成 0，ReLU 就免费完成了：

```cpp
if (k + 1 < group.nodes.size() && is_fused_relu(g, group, k + 1)) i.clamp_min = 0;
```

ReLU 连一条指令都不需要。这叫 **fused activation（融合激活）**，真实的 NPU 几乎都支持。

---

## 3. 什么时候不能融合？

![融合规则](images/ch07_rules.svg)

**规则 1：中间结果只能有一个使用者。** 残差网络里 `relu1` 同时给 `conv2` 和 `add` 使用。等 `add` 要用的时候，已经过了很久，SPM 早就放别的东西了，所以 `relu1` 反正要写回 DRAM，融合就没有意义了。

**规则 2：下一个运算要能「一小块一小块」地做。** Relu、Add、Pool 都在 VPU 上，只需要附近几行输入。而 Conv 与 Gemm 要带自己的权重，会占用更多 SPM，我们选择让它们永远当一组的开头。

规则 2 是**我们为了简单而做的选择**，不是定律。进阶的编译器会把多个 Conv 融合在一起。

---

## 4. 代码：从头往下长

算法是**贪心（greedy）**：从一个还没被分配的运算开始，能接就一直往下接。

```cpp
while (enable) {
  int out = g.nodes[group.nodes.back()].output;
  // Rule 1: the intermediate result must have exactly one user. Otherwise somebody
  // else needs it in DRAM as well, and nothing is saved.
  if (!g.has_single_use(out)) break;
  int next = g.users_of(out)[0];
  // Rule 2: the next op must be able to work tile by tile on the VPU.
  if (!can_follow(g.nodes[next].op) || taken[next]) break;
  group.nodes.push_back(next);
  taken[next] = true;
}
```

一个 `Group` 只是一串运算编号。SSA 再次让查询变得很简单：`users_of` 就能知道谁在用。

### 残差的 Add 有两个输入

`conv3 + add` 融合后，`add` 的一个输入来自链条里的 conv3，另一个是很早之前的 `relu1`，要另外从 DRAM 载入。所以这一组有**两个**外部输入，由 `group_inputs` 算出来。

这也带来一个顺序问题：这一组必须等 `relu1` 算完才能开始。代码最后用**最后一个运算的位置**来排序，就保证所有依赖都在前面。

### 装不下怎么办？

融合越长，SPM 里要同时放的东西越多。如果切到最小块还是放不下，编译器会把最后一个运算切下来自成一组，再试一次：

```cpp
while (!choose_tiling(g, groups[i], opt.hw, opt.double_buffer, plan)) {
  check(groups[i].nodes.size() > 1, "'" + group_name(g, groups[i]) +
                                        "' does not fit into the scratchpad, even with the smallest tile");
  split_group(groups, static_cast<int>(i));
}
```

「乐观地先融合，不行再退回来」比「一开始就精确判断能不能融合」简单很多。

---

## 5. 跑起来

```bash
./build/ch07_fusion
```

```
== 1. Groups ==
  conv1+relu1              reads %x.nhwc.i8, writes %relu1 (2 users)
  conv2+relu2              reads %relu1, writes %relu2 (1 users)
  conv3+add+relu3+pool1    reads %relu2 %relu1, writes %pool1 (1 users)
  conv4+relu4+pool2        reads %pool1, writes %pool2 (1 users)
  conv5+relu5+gap          reads %pool2, writes %gap (1 users)
  fc                       reads %gap, writes %fc (1 users)

== 2. Effect (no overlap between engines yet) ==
              groups     DRAM read  DRAM written    cycles
  separate        15      155000 B      111402 B     68265
  fused            6       74360 B       29866 B     44581
```

- `conv3+add+relu3+pool1` 四个运算合成一组。
- `relu1` 后面写着 `2 users`，所以第一组停在那里。
- DRAM 读取从 155,000 降到 74,360 字节，写入从 111,402 降到 29,866 字节。
- 光靠融合就快了 1.53 倍，而计算量一点都没少。

注意第 2 段的标题「no overlap」：这里三个引擎还是轮流工作，第 11 章才会让它们同时跑。

---

## 6. 常见错误

| 错误 | 会发生什么 | 怎么避免 |
|---|---|---|
| 没检查使用者数量 | 别的运算读到从未写入的 DRAM | 规则 1，加上逐位一致的测试 |
| 用第一个运算的位置排序 | 加法的另一个输入可能还没算好，这一组就开始了 | 用最后一个运算排序 |
| 以为融合越多越好 | SPM 塞满，只能切得很碎，反而变慢 | 用成本模型评估，或允许退回 |

---

## 7. 练习

1. 如果 `relu1` 的两个使用者都在同一组里，规则 1 还有必要吗？
2. 模型结构是 `Conv → Pool → Relu`，会怎么融合？ReLU 还是免费的吗？
3. 动手：在 `can_follow` 里拿掉 `OpKind::Add`，重新编译并执行 demo，会变成几组？

<details>
<summary>答案</summary>

1. 理论上可以留在 SPM 不写回去，前提是要能同时照顾到两条路径。这叫融合整个子图（subgraph fusion），比融合一条链复杂很多。
2. 三个仍然融合成一组。但 ReLU 前面是 Pool，不是 Conv，所以要用一条 `VecRelu` 指令，不是免费的。若在图优化阶段把 Relu 移到 MaxPool 前面就能免费（对 MaxPool 来说答案一样），可以当成一个新的 pass。
3. 会变成 7 组：`conv3` 自己一组，`add+relu3+pool1` 一组。

</details>

---

## 本章小结

- 融合让中间结果留在 SPM，少搬数据；还能让 ReLU 免费。
- 两条规则：单一使用者、下一个运算能逐块处理。
- 装不下就把尾巴切掉再试。

> **面试时可以这样说**：「我的 fusion 是 greedy chain fusion，合法性条件是中间值只有一个 consumer，激活函数融合到 MXU 的 output clamp。CNN 的 DRAM 流量少了 61%，在串行执行下快 1.53 倍。」

上一章：[第 06 章](../ch06_simulator/README.md)　｜　下一章：[第 08 章　内存规划](../ch08_memory/README.md)
