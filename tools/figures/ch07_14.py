from figlib import *


def note(f, y, text, h=46, size=15):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    f.text(f.w / 2, y + h / 2 + 5, text, size, INK)


def ch07_fusion():
    f = Fig(1200, 520, "融合：中间结果不回冰箱", "同样是 Conv → Relu → Pool。橙色箭头是 DMA 搬运，越少越好")

    def panel(x, title, pal, fused):
        f.rect(x, 92, 556, 346, "white", pal[0], r=14)
        f.text(x + 278, 122, title, 17, pal[0], bold=True)
        f.rect(x + 20, 142, 516, 70, DRAM[1], DRAM[0], r=8)
        f.text(x + 34, 160, "DRAM", 13, DRAM[0], anchor="start", bold=True)
        f.rect(x + 20, 300, 516, 112, SPM[1], SPM[0], r=8)
        f.text(x + 34, 402, "SPM", 13, SPM[0], anchor="start", bold=True)
        ops = [("Conv", MXU), ("Relu", VPU), ("Pool", VPU)]
        for i, (n, p) in enumerate(ops):
            cx = x + 110 + i * 168
            f.box(cx - 46, 330, 92, 44, n, p, 15, solid=True, r=8)
            if not fused:
                f.arrow([(cx - 34, 215), (cx - 34, 327)], DMA[0], 4)
                f.arrow([(cx + 34, 327), (cx + 34, 215)], DMA[0], 4)
        for i, n in enumerate(["输入", "a", "b", "输出"]):
            cx = x + 76 + [0, 118, 286, 402][i] if not fused else x + 76 + [0, 118, 286, 402][i]
            if fused and i in (1, 2):
                continue
            f.box(cx - 32, 168, 64, 32, n, GOLD if i in (1, 2) else DRAM, 13, r=6)
        if fused:
            f.arrow([(x + 76, 203), (x + 76, 327)], DMA[0], 4)
            f.arrow([(x + 478, 327), (x + 478, 203)], DMA[0], 4)
            f.arrow([(x + 159, 352), (x + 229, 352)], SPM[0], 4)
            f.arrow([(x + 327, 352), (x + 397, 352)], SPM[0], 4)
            f.text(x + 278, 262, "a、b 从来没有离开 SPM", 15, SPM[0], bold=True)
        else:
            f.text(x + 194, 246, "写回去", 12, DMA[0]); f.text(x + 194, 264, "再读回来", 12, DMA[0])
            f.text(x + 362, 246, "写回去", 12, DMA[0]); f.text(x + 362, 264, "再读回来", 12, DMA[0])

    panel(32, "不融合：6 次搬运", RED, False)
    panel(612, "融合：2 次搬运", SPM, True)
    note(f, 456, "真实 CNN 的测量：DRAM 流量从 266,402 B 降到 104,226 B，cycles 从 68,265 降到 44,581")
    f.save("ch07_fusion")


def ch07_rules():
    f = Fig(1200, 440, "什么时候可以把下一个运算接上来？", "两条规则都要成立")

    def nd(cx, y, t, pal):
        f.box(cx - 50, y, 100, 36, t, pal, 14, r=16, bold=False)

    x = 32
    f.rect(x, 92, 366, 268, "white", SPM[0], r=14)
    f.text(x + 183, 122, "✓ 可以", 17, SPM[0], bold=True)
    nd(x + 183, 146, "Conv", MXU); nd(x + 183, 212, "Relu", VPU); nd(x + 183, 278, "Pool", VPU)
    f.arrow([(x + 183, 183), (x + 183, 210)]); f.arrow([(x + 183, 249), (x + 183, 276)])
    f.rect(x + 112, 138, 142, 184, "none", SPM[0], r=18, sw=2.6, dash="7 5")
    f.text(x + 183, 346, "每个中间结果只有一个使用者", 14, INK)
    x = 417
    f.rect(x, 92, 366, 268, "white", RED[0], r=14)
    f.text(x + 183, 122, "✗ 规则 1：有两个使用者", 17, RED[0], bold=True)
    nd(x + 183, 146, "Relu", VPU); nd(x + 110, 232, "Conv", MXU); nd(x + 256, 278, "Add", VPU)
    f.arrow([(x + 166, 183), (x + 122, 230)]); f.arrow([(x + 200, 183), (x + 256, 276)], RED[0], 2.6)
    f.arrow([(x + 122, 269), (x + 204, 294)])
    f.text(x + 183, 346, "Add 之后还要用，反正得写回 DRAM", 14, INK)
    x = 802
    f.rect(x, 92, 366, 268, "white", RED[0], r=14)
    f.text(x + 183, 122, "✗ 规则 2：下一个是 Conv 或 Gemm", 17, RED[0], bold=True)
    nd(x + 183, 160, "Relu", VPU); nd(x + 183, 250, "Conv", MXU)
    f.arrow([(x + 183, 197), (x + 183, 248)], RED[0], 2.6)
    f.text(x + 183, 322, "需要新的权重和更多 SPM 空间", 14, INK)
    f.text(x + 183, 346, "（我们的简化；进阶编译器做得到）", 13, SOFT)
    note(f, 378, "融合过头也不行：如果整条链放不进 SPM，编译器会把最后一个运算切下来，自成一组")
    f.save("ch07_rules")


def ch08_liveness():
    f = Fig(1100, 440, "生命周期：从被算出来，到最后一次被使用", "时间不重叠的数据，可以住同一个地址")
    names = ["conv1", "relu1", "conv2", "add"]
    life = [("x", 0, 0, DRAM), ("a = conv1(x)", 0, 1, MXU), ("b = relu1(a)", 1, 3, VPU), ("c = conv2(b)", 2, 3, SPM), ("d = add(b, c)", 3, 4, DMA)]
    x0, w = 250, 150
    for i, n in enumerate(names + ["交给 host"]):
        f.text(x0 + i * w + w / 2, 108, f"时刻 {i}", 13, SOFT)
        f.text(x0 + i * w + w / 2, 128, n, 15, INK, bold=True, mono=(i < 4))
        f.line(x0 + i * w, 140, x0 + i * w, 350)
    f.line(x0 + 5 * w, 140, x0 + 5 * w, 350)
    for k, (n, a, b, pal) in enumerate(life):
        y = 150 + k * 40
        f.text(x0 - 16, y + 21, n, 15, INK, anchor="end", mono=True)
        f.rect(x0 + a * w + 5, y, (b - a + 1) * w - 10, 30, pal[0], r=6)
    f.text(x0 + 2 * w, 251, "b 要等 add 用完，所以比较长命", 13, "white", bold=True) if False else None
    f.text(x0 + 2.5 * w, 211 + 0, "", 12)
    f.text(x0 + 2.5 * w, 251, "", 12)
    f.text(x0 + 2.5 * w, 250, "", 12)
    note(f, 370, "a 在时刻 1 之后就没人用了，c 在时刻 2 才出生，所以 c 可以直接住进 a 的地址。b 因为残差连接，要活到时刻 3")
    f.save("ch08_liveness")


def ch09_halo():
    f = Fig(1200, 510, "从输出往回推：要算这一块，需要多少输入？", "以 conv3 + add + relu3 + pool1 为例，把 14 行输出切成每块 4 行。看第 2 块")
    cols = [("输入", 28, (7, 17), DRAM), ("conv3 输出", 28, (8, 16), MXU), ("add / relu3 输出", 28, (8, 16), VPU), ("pool1 输出", 14, (4, 8), SPM)]
    xs = [96, 380, 664, 948]
    for (n, rows, (a, b), pal), x in zip(cols, xs):
        rh = 10 if rows == 28 else 20
        f.text(x + 75, 112, n, 16, INK, bold=True)
        for r in range(rows):
            on = a <= r < b
            halo = n == "输入" and r in (7, 16)
            f.rect(x, 128 + r * rh, 150, rh - 1.5, RED[0] if halo else pal[0] if on else "#EEF2F7", r=2)
        f.text(x + 75, 430, f"第 {a} 到 {b - 1} 行（{b - a} 行）", 14, pal[0], bold=True)
    labels = [("3×3 窗口", "上下各多 1 行"), ("一对一", "行数不变"), ("2×2 池化", "行数 × 2")]
    for i, (a, b) in enumerate(labels):
        x = xs[i] + 162
        f.arrow([(xs[i + 1] - 10, 268), (x, 268)], INK, 3)
        f.text(x + 56, 240, a, 14, INK, bold=True)
        f.text(x + 56, 294, b, 13, SOFT)
    note(f, 448, "红色是 halo（光环）：隔壁 tile 也需要的行。切得越碎，重复搬运的 halo 就越多")
    f.save("ch09_halo")


def ch09_tradeoff():
    f = Fig(1100, 460, "切多大最好？conv2 + relu2 的估计 cycles", "每块的行数越少，tile 越多。数字来自 ch09 demo；纵轴从 0 开始")
    data = [(28, 1, 10664), (14, 2, 10872), (7, 4, 10006), (4, 7, 8981), (2, 14, 8458), (1, 28, 8909)]
    x0, y0, h = 110, 350, 230
    for t in (0, 4000, 8000, 12000):
        y = y0 - h * t / 12000
        f.line(x0 - 10, y, 1040, y, "#E2E8F0", 1.2)
        f.text(x0 - 20, y + 5, f"{t:,}", 13, SOFT, anchor="end")
    for i, (rows, tiles, c) in enumerate(data):
        x = x0 + 30 + i * 155
        bh = h * c / 12000
        best = rows == 2
        f.raw(f'<path d="M{x} {y0} V{y0 - bh + 4} q0 -4 4 -4 H{x + 86} q4 0 4 4 V{y0} Z" fill="{MXU[0] if best else "#B9A2EE"}"/>')
        f.text(x + 45, y0 - bh - 10, f"{c:,}", 15, INK, bold=best)
        f.text(x + 45, y0 + 22, f"{rows} 行", 14, INK, bold=best)
        f.text(x + 45, y0 + 42, f"{tiles} 块", 13, SOFT)
    f.line(x0 - 10, y0, 1040, y0, "#94A3B8", 1.6)
    note(f, 404, "太大：引擎无法重叠工作。太小：halo 与启动开销变多。编译器把所有选项都估一遍，挑最低的", 40)
    f.save("ch09_tradeoff")


def ch10_codegen():
    f = Fig(1200, 470, "一个 tile 变成五条指令", "照着「载入 → 计算 → 存回」的固定模板填空。权重在第 2 个 tile 不用重新载入")
    f.rect(32, 96, 330, 300, "white", LINE, r=14)
    f.text(197, 126, "Tile 计划（第 09 章）", 16, INK, bold=True)
    for i, (a, b, pal) in enumerate([("输入", "行 0–14，6720 B", VPU), ("权重", "2304 B", GOLD), ("参数表", "192 B", GOLD), ("输出", "行 0–13，6272 B", SPM)]):
        f.rect(52, 146 + i * 58, 290, 46, pal[1], pal[0], r=8)
        f.text(68, 174 + i * 58, a, 15, INK, anchor="start", bold=True)
        f.text(326, 174 + i * 58, b, 13, INK, anchor="end", mono=False)
    f.arrow([(368, 246), (416, 246)], INK, 3)
    rows = [("0", "DMA", "load  输入 0 → 0x0000", DMA), ("1", "DMA", "load  权重   → 0x32c0", DMA), ("2", "DMA", "load  参数表 → 0x3bc0", DMA), ("3", "MXU", "conv  → 0x1a40  +relu", MXU), ("4", "DMA", "store 0x1a40 → 输出 0", DMA),
            ("5", "DMA", "load  输入 1 → 0x0000", DMA), ("6", "MXU", "conv  → 0x1a40  +relu", MXU), ("7", "DMA", "store 0x1a40 → 输出 1", DMA)]
    f.text(590, 104, "指令", 16, INK, bold=True)
    for i, (n, e, t, pal) in enumerate(rows):
        y = 116 + i * 35 + (8 if i >= 5 else 0)
        f.rect(424, y, 380, 30, pal[1], pal[0], r=6)
        f.text(438, y + 20, n, 14, SOFT, anchor="start", mono=True)
        f.text(462, y + 20, e, 14, pal[0], anchor="start", bold=True, mono=True)
        f.text(508, y + 20, t, 14, INK, anchor="start", mono=True)
    f.text(816, 210, "tile 0", 14, SOFT, anchor="start"); f.text(816, 356, "tile 1", 14, SOFT, anchor="start")
    f.rect(880, 96, 288, 300, "white", RED[0], r=14)
    f.text(1024, 126, "谁必须等谁？", 16, RED[0], bold=True)
    for i, (k, a, b) in enumerate([("RAW", "写完才能读", "3 要等 0、1、2"), ("WAR", "读完才能覆盖", "5 要等 3（同一地址 0x0000）"), ("WAW", "先写的先完成", "6 要等 3（同一地址 0x1a40）")]):
        y = 150 + i * 78
        f.rect(898, y, 60, 28, RED[0], r=6)
        f.text(928, y + 19, k, 14, "white", bold=True, mono=True)
        f.text(970, y + 20, a, 15, INK, anchor="start", bold=True)
        f.text(898, y + 50, b, 13, SOFT, anchor="start")
    note(f, 410, "地址相同才会互相等。WAR 与 WAW 不是真的需要对方的数据，只是抢同一块台面，第 11 章会设法避开", 44)
    f.save("ch10_codegen")


def ch11_order():
    f = Fig(1100, 450, "执行顺序会改变内存峰值", "x 分成两条支路再合并。A 与 C 的结果很大（100），B 与 D 很小（10）")
    import itertools

    def panel(x, title, pal, order, alive, peak):
        f.rect(x, 92, 506, 288, "white", pal[0], r=14)
        f.text(x + 253, 122, title, 17, pal[0], bold=True)
        base, bw = 344, 84
        for i, (n, parts) in enumerate(zip(order, alive)):
            bx, y = x + 34 + i * 91, base
            for name, v in parts:
                h = v * 0.78
                y -= h
                c = MXU if name in "AC" else VPU if name in "BD" else SPM if name == "E" else DRAM
                f.rect(bx, y, bw, h - 1.5, c[0], r=2)
                if h > 20:
                    f.text(bx + bw / 2, y + h / 2 + 5, f"{name} {v}", 14, "white", bold=True)
            f.text(bx + bw / 2, y - 8, sum(v for _, v in parts), 14, INK, bold=True)
            f.text(bx + bw / 2, base + 22, f"执行 {n}", 13, INK)
        f.text(x + 480, 150, "", 12)
        return

    X, A, B, C, D, E = ("x", 10), ("A", 100), ("B", 10), ("C", 100), ("D", 10), ("E", 10)
    panel(32, "先把两条支路都展开：峰值 210", RED, "ACBDE", [[X, A], [X, A, C], [A, C, B], [C, B, D], [B, D, E]], 210)
    panel(562, "做完一条再做另一条：峰值 120", SPM, "ABCDE", [[X, A], [X, A, B], [X, B, C], [B, C, D], [B, D, E]], 120)
    note(f, 392, "每一根柱子是执行那一步时，同时存在的所有数据。运算一样多，只是换了顺序", 42)
    f.save("ch11_order")


def ch11_pingpong():
    f = Fig(1200, 520, "双缓冲：煮第一锅的时候，先备好第二锅", "L = 载入，C = 计算，S = 存回，数字是第几个 tile")

    def lanes(y, title, pal, dma, mxu, total):
        f.text(40, y + 4, title, 16, pal[0], anchor="start", bold=True)
        for k, (n, p, bars) in enumerate([("DMA", DMA, dma), ("MXU", MXU, mxu)]):
            yy = y + 18 + k * 42
            f.text(40, yy + 24, n, 14, p[0], anchor="start", bold=True)
            f.rect(90, yy, 1078, 36, "#F8FAFC", LINE, r=5, sw=1)
            for t, a, w in bars:
                f.rect(92 + a * 9, yy + 3, w * 9 - 2, 30, p[0], r=4)
                f.text(92 + a * 9 + w * 4.5 - 1, yy + 23, t, 14, "white", bold=True)
        f.line(92 + total * 9, y + 10, 92 + total * 9, y + 104, pal[0], 2.4, "5 4")
        f.text(92 + total * 9 + 8, y + 8, "完成", 13, pal[0], anchor="start", bold=True)

    lanes(110, "一份台面：每个 tile 都要等上一个完全结束", RED,
          [(f"{'LS'[k]}{i}", i * 28 + (0 if k == 0 else 22), 6) for i in range(4) for k in (0, 1)], [(f"C{i}", i * 28 + 6, 16) for i in range(4)], 112)
    lanes(250, "两份台面（A、B 轮流用）：下一锅的材料提前到位", SPM,
          [("L0", 0, 6), ("L1", 6, 6), ("S0", 22, 6), ("L2", 28, 6), ("S1", 38, 6), ("L3", 44, 6), ("S2", 54, 6), ("S3", 70, 6)],
          [(f"C{i}", 6 + i * 16, 16) for i in range(4)], 76)
    f.box(90, 374, 200, 44, "台面 A：tile 0、2", SPM, 15, r=8)
    f.box(306, 374, 200, 44, "台面 B：tile 1、3", GOLD, 15, r=8)
    f.text(530, 402, "L1 写进 B 的时候，C0 正在读 A，互不干扰，所以可以同时进行", 15, INK, anchor="start")
    note(f, 440, "光有双缓冲还不够：指令必须重新排队，让 L1 插到 S0 前面。如果 DMA 仍照原来的顺序，它会先卡在 S0，什么都没省到", 52)
    f.save("ch11_pingpong")


def ch12_runtime():
    f = Fig(1200, 510, "编译一次，执行很多次", ".tnpu 文件是编译器和 runtime 之间唯一的约定")
    f.rect(32, 92, 350, 340, "white", MXU[0], r=14, shadow=True)
    f.text(207, 122, "编译期：开发者的电脑", 16, MXU[0], bold=True)
    for i, t in enumerate(["导入、优化、量化", "融合、内存规划、切块", "生成指令、调度", "检查有没有竞态"]):
        f.box(56, 142 + i * 62, 302, 44, t, MXU, 15, bold=False)
        if i:
            f.arrow([(207, 142 + i * 62 - 17), (207, 142 + i * 62 - 2)], SOFT, 1.8)
    f.text(207, 416, "慢慢想，只做一次", 14, SOFT)
    f.arrow([(386, 260), (430, 260)], INK, 3)
    f.rect(436, 92, 280, 340, "#0F172A", r=12)
    f.text(576, 122, "cnn.tnpu", 17, "white", bold=True, mono=True)
    for i, (t, h, c) in enumerate([("TNPU，版本，硬件规格", 34, "#94A3B8"), ("常量（权重、参数表）", 66, GOLD[0]), ("前处理步骤", 34, VPU[0]), ("260 条指令", 66, DMA[0]), ("后处理步骤", 34, VPU[0])]):
        y = 140 + [0, 40, 112, 152, 224][i]
        f.rect(456, y, 240, h, c, r=5)
        f.text(576, y + h / 2 + 5, t, 14, "white", bold=True)
    f.text(576, 416, "里面没有图，也没有 Conv 这个词", 13, "#CBD5E1")
    f.arrow([(720, 260), (764, 260)], INK, 3)
    f.rect(770, 92, 398, 340, "white", SPM[0], r=14, shadow=True)
    f.text(969, 122, "运行期：装置上", 16, SPM[0], bold=True)
    f.rect(792, 138, 354, 54, GOLD[1], GOLD[0], r=8)
    f.text(969, 160, "载入（一次）：分配 DRAM，复制常量", 14, INK, bold=True)
    f.text(969, 180, "再验证一次文件内容与同步", 12, SOFT)
    for i, (t, pal) in enumerate([("Host：转置、量化输入", VPU), ("把输入写进 DRAM", DRAM), ("启动 NPU，跑完所有指令", MXU), ("Host：反量化、softmax", VPU)]):
        f.box(816, 212 + i * 47, 306, 36, t, pal, 14, bold=False)
    f.arrow([(1126, 380), (1144, 380), (1144, 230), (1126, 230)], SPM[0], 2.4)
    f.text(969, 416, "每张图片重复一次", 14, SOFT)
    note(f, 448, "tnrun 这个程序没有连接编译器的任何代码，就像手机上不需要装 PyTorch 也能跑模型", 42)
    f.save("ch12_runtime")


def ch13_lowering():
    f = Fig(1200, 500, "MLIR：同一个程序，一层一层往下降", "每一层是一种 dialect（方言）。左边最接近数学，右边最接近机器")
    steps = [("linalg + tensor", MXU, ["linalg.matmul", "  ins(%x, %w)", "  outs(%init)"], "「做矩阵乘法」", "值不可变，像我们的 Value"),
             ("linalg + memref", VPU, ["linalg.matmul", "  ins(%mx, %mw)", "  outs(%buf)"], "「结果写进这块内存」", "bufferization：决定内存"),
             ("scf + memref", SPM, ["scf.for %i ...", "  memref.load", "  arith.mulf"], "「用循环一个个算」", "结构化的循环"),
             ("cf + llvm", DMA, ["^bb1:", "  llvm.fmul", "  llvm.cond_br"], "「跳转与寄存器」", "几乎就是汇编"),
             ("LLVM IR → .o", RED, ["mulss xmm0", "addss xmm1", "jne .LBB0_1"], "真正的机器码", "交给 LLVM")]
    for i, (n, pal, code, d, e) in enumerate(steps):
        x, y = 32 + i * 230, 96 + i * 22
        f.rect(x, y, 212, 236, "white", pal[0], r=14, shadow=True)
        f.rect(x, y, 212, 38, pal[0], r=14)
        f.rect(x, y + 20, 212, 18, pal[0], r=0)
        f.text(x + 106, y + 26, n, 15, "white", bold=True, mono=True)
        f.rect(x + 12, y + 50, 188, 88, "#0F172A", r=6)
        f.lines(x + 22, y + 74, code, 13, 24, color="#E2E8F0", anchor="start", mono=True)
        f.text(x + 106, y + 170, d, 14, INK, bold=True)
        f.text(x + 106, y + 200, e, 12, SOFT)
    note(f, 440, "和我们的编译器思路相同：不要一步到位，而是每次只解决一个问题。MLIR 把「很多层 IR」变成了一套通用框架", 44)
    f.save("ch13_lowering")


def ch13_anatomy():
    f = Fig(1200, 420, "读懂一行 MLIR", "这是我们的编译器输出的 Relu，外加逐段注解")
    f.rect(32, 92, 1136, 176, "#0F172A", r=12)
    code = [[("%7", "#FCD34D"), (" = ", "#E2E8F0"), ("linalg.generic", "#C4B5FD"), (" {indexing_maps = [", "#94A3B8"), ("(d0,d1)->(d0,d1), (d0,d1)->(d0,d1)", "#6EE7B7"), ("], iterator_types = [", "#94A3B8"), ("\"parallel\", \"parallel\"", "#6EE7B7"), ("]}", "#94A3B8")],
            [("    ins(", "#94A3B8"), ("%5", "#FCD34D"), (" : tensor<1x2xf32>", "#7DD3FC"), (") outs(", "#94A3B8"), ("%6", "#FCD34D"), (" : tensor<1x2xf32>", "#7DD3FC"), (") {", "#94A3B8")],
            [("  ^bb0(%in: f32, %out: f32):", "#FDBA74")], [("    %m = arith.maximumf %in, %zero : f32", "#FDBA74")], [("    linalg.yield %m : f32", "#FDBA74")], [("  } -> ", "#94A3B8"), ("tensor<1x2xf32>", "#7DD3FC")]]
    for i, row in enumerate(code):
        spans = "".join(f'<tspan fill="{c}">{escape(t)}</tspan>' for t, c in row)
        f.raw(f'<text x="50" y="{120 + i * 26}" font-size="13.5" font-family="{MONO}" xml:space="preserve">{spans}</text>')
    items = [("#B7860B", "值（SSA）", "%7 只定义一次，|跟第 01 章一样"), ("#7C3AED", "操作 = 方言.名字", "linalg 方言里的|generic 操作"), ("#0E9F6E", "怎么走循环", "元素对元素，|每个循环都可并行"),
             ("#0284C7", "类型", "写清楚形状|与 dtype"), ("#EA8A0B", "region（区域）", "操作里面装的代码：|每个元素怎么算")]
    for i, (c, a, b) in enumerate(items):
        x = 32 + i * 229
        f.rect(x, 286, 220, 108, "white", c, r=10)
        f.rect(x, 286, 8, 108, c, r=3)
        f.text(x + 22, 316, a, 15, c, anchor="start", bold=True)
        words = b.split("|")
        f.lines(x + 22, 344, words, 13, 22, anchor="start")
    f.save("ch13_anatomy")


def ch14_ablation():
    f = Fig(1200, 480, "一个一个打开优化，CNN 变快多少？", "两张图用同一组设定。数字来自 ch14 demo，横轴都从 0 开始")
    rows = [("什么都不做", 68265, 266402), ("+ 算子融合", 44581, 104226), ("+ 内存规划", 44581, 104226), ("+ 引擎并行", 42949, 104226), ("+ 双缓冲与列表调度", 31891, 135866)]
    for p, (title, col, mx) in enumerate([("每张图片的 cycles", 1, 70000), ("DRAM 流量（bytes）", 2, 280000)]):
        x0 = 200 if p == 0 else 760
        w = 340 if p == 0 else 310
        f.text(x0, 110, title, 16, INK, anchor="start", bold=True)
        for i, row in enumerate(rows):
            y = 130 + i * 52
            if p == 0:
                f.text(x0 - 14, y + 20, row[0], 14, INK, anchor="end")
            v = row[col]
            bw = w * v / mx
            c = MXU[0] if p == 0 else DMA[0]
            f.raw(f'<path d="M{x0} {y} H{x0 + bw - 4:.1f} q4 0 4 4 V{y + 24} q0 4 -4 4 H{x0} Z" fill="{c}"/>')
            extra = f"  （{68265 / v:.2f}×）" if p == 0 else ""
            f.text(round(x0 + bw + 10), y + 20, f"{v:,}{extra}", 14, INK, anchor="start", bold=(i == 4))
        f.line(x0, 122, x0, 386, "#94A3B8", 1.6)
    note(f, 404, "最后一步多搬了 30% 的数据（切得更碎，halo 变多），却快了 26%：因为搬运和计算同时进行。流量少不等于一定快", 50)
    f.save("ch14_ablation")


for fn in (ch07_fusion, ch07_rules, ch08_liveness, ch09_halo, ch09_tradeoff, ch10_codegen, ch11_order, ch11_pingpong, ch12_runtime,
           ch13_lowering, ch13_anatomy, ch14_ablation):
    fn()
