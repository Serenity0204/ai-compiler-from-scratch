from figlib import *


def note(f, y, text, h=46, size=15):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    f.text(f.w / 2, y + h / 2 + 5, text, size, INK)


def ch02_export():
    f = Fig(1200, 500, "从 PyTorch 到 C++：两个文件", "一个文本文件写「怎么算」，一个二进制文件放「权重数字」")
    f.rect(32, 100, 300, 300, "white", RED[0], r=14, shadow=True)
    f.text(182, 130, "PyTorch 模型", 17, RED[0], bold=True)
    f.rect(48, 146, 268, 116, "#0F172A", r=8)
    f.lines(62, 172, ["def forward(self, x):", "  h = self.fc1(x)", "  h = self.relu1(h)", "  return self.fc2(h)"], 13, 24, color="#E2E8F0", anchor="start", mono=True)
    f.text(182, 292, "torch.fx 用一个「假的」x 跑一次", 13, INK)
    f.text(182, 313, "forward，边跑边记录每个运算", 13, INK)
    for i, t in enumerate(["fc1", "relu1", "fc2"]):
        f.box(62 + i * 82, 338, 66, 32, t, RED, 13, r=14, bold=False)
        if i:
            f.arrow([(62 + i * 82 - 15, 354), (62 + i * 82 - 2, 354)], SOFT, 1.8)
    f.arrow([(336, 190), (384, 190)], INK, 3)
    f.arrow([(336, 340), (384, 340)], INK, 3)
    f.rect(390, 100, 444, 180, "white", VPU[0], r=14, shadow=True)
    f.text(410, 128, "mlp.tgraph（文字，节选）", 15, VPU[0], bold=True, anchor="start")
    rows = [("input x 1,1,28,28", INK), ("const fc1.weight 128,784 0", GOLD[0]), ("const fc1.bias 128 401408", MXU[0]),
            ("node Gemm fc1 x,fc1.weight,fc1.bias", INK), ("node Relu relu1 fc1", INK)]
    for i, (t, c) in enumerate(rows):
        f.text(410, 158 + i * 24, t, 14, c, anchor="start", mono=True)
    f.rect(390, 304, 444, 96, "white", GOLD[0], r=14, shadow=True)
    f.text(410, 330, "mlp.bin（纯数字）", 15, GOLD[0], bold=True, anchor="start")
    f.rect(410, 344, 300, 32, GOLD[1], GOLD[0], r=4)
    f.text(560, 365, "fc1.weight", 13, INK, mono=True)
    f.rect(710, 344, 40, 32, MXU[1], MXU[0], r=4)
    f.rect(750, 344, 66, 32, DRAM[1], DRAM[0], r=4)
    f.text(783, 365, "...", 13, INK)
    f.text(412, 392, "0", 12, GOLD[0], anchor="start", mono=True)
    f.text(710, 392, "401408", 12, MXU[0], anchor="start", mono=True)
    f.arrow([(838, 190), (886, 190)], INK, 3)
    f.arrow([(838, 340), (886, 340)], INK, 3)
    f.rect(892, 100, 276, 300, "white", SPM[0], r=14, shadow=True)
    f.text(1030, 130, "C++ importer", 17, SPM[0], bold=True)
    for i, (a, b) in enumerate([("1", "读一行，按空格切开"), ("2", "名字 → 编号（std::map）"), ("3", "从 .bin 复制权重"), ("4", "add_node 推导形状"), ("5", "verify 检查整张图")]):
        f.badge(922, 170 + i * 44, a, SPM[0])
        f.text(944, 175 + i * 44, b, 14, INK, anchor="start")
    note(f, 428, "const 后面的数字是「在 .bin 里从第几个字节开始」：128 × 784 × 4 字节 = 401408，正好是 bias 的起点")
    f.save("ch02_export")


def ch03_conv():
    f = Fig(1100, 420, "卷积：拿一个小窗口，在图片上滑动", "窗口盖住的数字与权重相乘再全部相加，最后加上 bias")
    s = 62
    for r in range(3):
        for c in range(3):
            on = r < 2 and c < 2
            f.rect(60 + c * s, 120 + r * s, s - 4, s - 4, VPU[1] if on else "white", VPU[0] if on else LINE, r=6, sw=3 if on else 1.5)
            f.text(60 + c * s + 29, 120 + r * s + 37, r * 3 + c + 1, 22, bold=True)
    f.text(151, 334, "输入 3×3", 15, INK, bold=True)
    f.text(290, 220, "×", 30, SOFT)
    for i, v in enumerate([1, 0, 0, 1]):
        r, c = divmod(i, 2)
        f.rect(330 + c * s, 150 + r * s, s - 4, s - 4, MXU[1], MXU[0], r=6)
        f.text(330 + c * s + 29, 150 + r * s + 37, v, 22, bold=True)
    f.text(390, 334, "权重 2×2，bias = 10", 15, INK, bold=True)
    f.arrow([(470, 212), (530, 212)], INK, 3)
    f.rect(544, 130, 276, 164, "white", LINE, r=10)
    f.lines(562, 162, ["1×1 + 2×0", "+ 4×0 + 5×1", "+ 10（bias）", "= 16"], 18, 34, anchor="start", mono=True)
    f.arrow([(832, 212), (880, 212)], INK, 3)
    for i, v in enumerate([16, 18, 22, 24]):
        r, c = divmod(i, 2)
        f.rect(900 + c * 72, 142 + r * 72, 66, 66, SPM[0] if i == 0 else SPM[1], SPM[0], r=6)
        f.text(933 + c * 72, 183 + r * 72, v, 22, "white" if i == 0 else INK, bold=True)
    f.text(969, 334, "输出 2×2", 15, INK, bold=True)
    note(f, 356, "窗口能停在 2×2 个位置，所以输出是 2×2。这个例子在第 03 章的 demo 里会真的跑一次，第 06 章再用手写指令跑一次")
    f.save("ch03_conv")


def ch03_oracle():
    f = Fig(1100, 420, "解释器是「标准答案」", "编译器每改写一次程序，都拿同一张图片去对答案")
    f.box(40, 176, 120, 70, "同一张图片", DRAM, 15)
    rows = [("PyTorch", RED, "允许 1e-5 以内的误差"), ("解释器（本章）", SPM, "标准答案"), ("优化后的图（第 04 章）", MXU, "允许极小的浮点误差"), ("芯片模拟器（第 06 章起）", DMA, "与 int8 解释器：一个 bit 都不能差")]
    for i, (n, pal, d) in enumerate(rows):
        y = 100 + i * 60
        f.arrow([(163, 211), (200, 211), (200, y + 22), (236, y + 22)], SOFT, 1.8)
        f.box(240, y, 270, 44, n, pal, 15, solid=(i == 1))
        f.arrow([(514, y + 22), (566, y + 22)], SOFT, 1.8)
        f.box(570, y, 96, 44, "答案", pal, 14, bold=False)
        f.text(690, y + 28, d, 14, pal[0] if i != 1 else SPM[0], anchor="start", bold=(i in (1, 3)))
    note(f, 356, "只要有一个够简单、够可信的版本，后面再复杂的优化都不怕：不一样就是有 bug，而且马上知道是哪一步造成的")
    f.save("ch03_oracle")


def ch04_cleanup():
    f = Fig(1200, 530, "四种「打扫房间」的优化", "灰色虚线框是被删掉的运算")
    pw = 276
    titles = [("删掉恒等运算", "Dropout 在推理时什么都不做"), ("常量折叠", "两边都是常量，编译时就算好"), ("公共子表达式消除（CSE）", "同样的事不要做两次"), ("死代码消除（DCE）", "没人要的结果不用算")]

    def nd(cx, y, t, pal=VPU, gone=False):
        if gone:
            f.rect(cx - 52, y, 104, 34, "#F8FAFC", "#94A3B8", r=16, dash="5 4")
            f.text(cx, y + 22, t, 14, "#94A3B8")
        else:
            f.box(cx - 52, y, 104, 34, t, pal, 14, r=16, bold=False)

    for i, (t, d) in enumerate(titles):
        x = 32 + i * (pw + 11)
        f.rect(x, 92, pw, 352, "white", LINE, r=14, shadow=True)
        f.badge(x + 26, 120, i + 1, MXU[0])
        f.text(x + 46, 125, t, 15, INK, bold=True, anchor="start")
        f.text(x + pw / 2, 428, d, 13, SOFT)
    x = 170
    nd(x, 160, "Relu"); nd(x, 240, "Dropout", gone=True); nd(x, 320, "Gemm")
    f.arrow([(x, 195), (x, 238)], "#94A3B8", 1.6, "4 3"); f.arrow([(x, 275), (x, 318)], "#94A3B8", 1.6, "4 3")
    f.arrow([(x + 54, 177), (x + 92, 177), (x + 92, 337), (x + 55, 337)], SPM[0], 2.6)
    f.text(x + 98, 262, "", 12)
    x = 457
    f.box(x - 112, 156, 92, 34, "[1, 2]", GOLD, 14, r=6, mono=True); f.box(x + 20, 156, 92, 34, "[3, 4]", GOLD, 14, r=6, mono=True)
    nd(x, 228, "Add", gone=True)
    f.arrow([(x - 66, 192), (x - 24, 226)], "#94A3B8", 1.6, "4 3"); f.arrow([(x + 66, 192), (x + 24, 226)], "#94A3B8", 1.6, "4 3")
    f.arrow([(x, 266), (x, 308)], SPM[0], 2.6)
    f.box(x - 52, 312, 104, 38, "[4, 6]", SPM, 16, r=6, mono=True)
    f.text(x, 374, "变成一个新的常量", 13, SPM[0], bold=True)
    x = 744
    f.box(x - 26, 148, 52, 30, "x", DRAM, 14, r=15, mono=True)
    nd(x - 62, 214, "Relu a"); nd(x + 62, 214, "Relu b", gone=True); nd(x, 312, "Add")
    f.arrow([(x - 12, 180), (x - 52, 212)]); f.arrow([(x + 12, 180), (x + 52, 212)], "#94A3B8", 1.6, "4 3")
    f.arrow([(x - 72, 250), (x - 30, 310)]); f.arrow([(x - 44, 250), (x - 4, 310)], SPM[0], 2.6)
    f.arrow([(x + 62, 250), (x + 26, 310)], "#94A3B8", 1.6, "4 3")
    f.text(x, 376, "b 的使用者全部改用 a", 13, SPM[0], bold=True)
    x = 1031
    nd(x, 156, "Relu"); nd(x - 62, 236, "Gemm"); nd(x + 62, 236, "Softmax", gone=True)
    f.arrow([(x - 14, 192), (x - 52, 234)]); f.arrow([(x + 14, 192), (x + 52, 234)], "#94A3B8", 1.6, "4 3")
    f.arrow([(x - 62, 272), (x - 62, 312)]); f.box(x - 110, 316, 96, 34, "输出", SPM, 14, r=6)
    f.text(x + 62, 298, "没有使用者", 13, RED[0], bold=True)
    f.text(x, 376, "从后往前检查，一次删完整串", 13, SPM[0], bold=True)
    note(f, 464, "它们会互相帮忙：CSE 之后常会留下没人用的运算，交给 DCE 清掉。所以要反复执行，直到图不再改变")
    f.save("ch04_cleanup")


def ch04_bn():
    f = Fig(1100, 450, "把 BatchNorm 揉进卷积里", "卷积是「乘 w 再加 b」，BatchNorm 也是「乘一个数再加一个数」，两次可以合成一次")
    f.box(50, 176, 150, 60, "Conv2D", MXU, 17, sub="w · x + b", r=14)
    f.box(270, 176, 180, 60, "BatchNorm", GOLD, 17, sub="k · (y − mean) + β", r=14)
    f.arrow([(204, 206), (266, 206)], INK, 2.4)
    f.text(250, 140, "原本：两个运算", 16, INK, bold=True)
    f.arrow([(476, 206), (560, 206)], SPM[0], 4)
    f.text(518, 186, "编译时", 14, SPM[0], bold=True)
    f.box(590, 160, 450, 92, "一个新的 Conv2D", SPM, 19, r=14)
    f.rect(50, 276, 990, 96, "white", LINE, r=12)
    f.text(76, 312, "k · (w·x + b − mean) + β   =", 17, INK, anchor="start", mono=True)
    f.text(410, 312, "(k·w)", 17, MXU[0], anchor="start", mono=True, bold=True)
    f.text(470, 312, "· x  +", 17, INK, anchor="start", mono=True)
    f.text(555, 312, "( k·(b − mean) + β )", 17, SPM[0], anchor="start", mono=True, bold=True)
    f.text(410, 348, "新的权重", 14, MXU[0], anchor="start", bold=True)
    f.text(555, 348, "新的 bias", 14, SPM[0], anchor="start", bold=True)
    f.text(76, 348, "其中 k = γ / √(var + ε)", 14, SOFT, anchor="start")
    note(f, 388, "运行时少一个运算、少搬一次数据，而且答案不变。前提：BatchNorm 是这个卷积唯一的使用者", 42)
    f.save("ch04_bn")


def ch04_layout():
    f = Fig(1200, 460, "布局转换：先到处插入 Transpose，再把它们消掉", "→N 表示转成 NHWC，→C 表示转回 NCHW")

    def chain(y, items, w=94, gap=16, x0=150):
        x = x0
        for i, (t, pal, gone) in enumerate(items):
            ww = 56 if t in ("→N", "→C") else w
            if gone:
                f.rect(x, y, ww, 40, "#F8FAFC", "#94A3B8", r=8, dash="5 4")
                f.text(x + ww / 2, y + 26, t, 15, "#94A3B8", bold=True)
            else:
                f.box(x, y, ww, 40, t, pal, 15, r=8, solid=t in ("→N", "→C"), bold=False)
            if i < len(items) - 1:
                f.arrow([(x + ww + 1, y + 20), (x + ww + gap - 1, y + 20)], SOFT, 1.8)
            x += ww + gap
        return x

    T, B = DMA, RED
    f.text(40, 131, "① 原本", 15, INK, bold=True, anchor="start")
    chain(106, [("x", DRAM, 0), ("Conv", VPU, 0), ("Relu", VPU, 0), ("Pool", VPU, 0), ("Gemm", VPU, 0)])
    f.text(1168, 131, "全部是 NCHW", 14, SOFT, anchor="end")
    f.text(40, 205, "② 插入", 15, INK, bold=True, anchor="start")
    full = [("x", DRAM, 0), ("→N", T, 0), ("Conv", SPM, 0), ("→C", B, 0), ("→N", T, 0), ("Relu", SPM, 0), ("→C", B, 0), ("→N", T, 0), ("Pool", SPM, 0), ("→C", B, 0), ("Gemm", VPU, 0)]
    chain(180, full)
    f.text(40, 279, "③ 抵消", 15, INK, bold=True, anchor="start")
    x = chain(254, [(t, p, 1 if i in (3, 4, 6, 7) else 0) for i, (t, p, g) in enumerate(full)])
    f.text(40, 353, "④ 结果", 15, INK, bold=True, anchor="start")
    chain(328, [("x", DRAM, 0), ("→N", T, 0), ("Conv", SPM, 0), ("Relu", SPM, 0), ("Pool", SPM, 0), ("Gemm'", MXU, 0)])
    f.text(790, 353, "最后一个 →C 被吸收：提前打乱 Gemm 的权重", 14, MXU[0], anchor="start", bold=True)
    note(f, 392, "每一步都很笨，但每一步都明显正确。先做正确的事，再让简单规则去清理，是编译器常用的套路")
    f.save("ch04_layout")


def ch05_scale():
    f = Fig(1100, 420, "量化：把连续的小数，对齐到 255 个刻度", "scale = 最大绝对值 / 127。这里最大是 2.54，所以每一格代表 0.02")
    x0, x1, y = 90, 1010, 170
    mid = (x0 + x1) / 2
    f.line(x0, y, x1, y, VPU[0], 3)
    for v in (-2.54, -1.27, 0, 1.27, 2.54):
        px = mid + v / 2.54 * (x1 - x0) / 2
        f.line(px, y - 8, px, y + 8, VPU[0], 3)
        f.text(px, y - 18, f"{v:g}", 15, VPU[0], mono=True, bold=True)
    f.text(x0 - 54, y + 5, "f32", 15, VPU[0], bold=True, anchor="start")
    y2 = 270
    for i in range(61):
        px = x0 + i * (x1 - x0) / 60
        f.line(px, y2 - (9 if i % 15 == 0 else 5), px, y2 + (9 if i % 15 == 0 else 5), MXU[0], 1.6)
    for q in (-127, 0, 127):
        px = mid + q / 127 * (x1 - x0) / 2
        f.text(px, y2 + 32, q, 15, MXU[0], mono=True, bold=True)
    f.text(x0 - 54, y2 + 5, "i8", 15, MXU[0], bold=True, anchor="start")
    for v, lab in ((-1.0, "-50"), (0.5, "25")):
        px = mid + v / 2.54 * (x1 - x0) / 2
        f.circle(px, y, 7, RED[0])
        f.arrow([(px, y + 9), (px, y2 - 12)], RED[0], 2.2)
        f.text(px, y + 26 if False else y2 + 32, lab, 15, RED[0], mono=True, bold=True)
        f.text(px, y - 18, f"{v:g}", 15, RED[0], mono=True, bold=True)
    note(f, 332, "变整数：q = round(x / scale)        变回来：x ≈ q × scale        误差最多是半格，也就是 0.01", 52, 16)
    f.save("ch05_scale")


def ch05_requant():
    f = Fig(1200, 430, "一个 int8 输出是怎么算出来的", "全程只有整数。最后的 requantize 把 32 位的大数字缩回 8 位")
    steps = [("int8 输入", "x", "-50, 25, ...", VPU, 120), ("乘加", "acc += x · w", "int32，装得下", MXU, 160), ("加 bias", "acc += b", "bias 也是 int32", MXU, 140),
             ("乘 mult", "acc × mult", "int64", DMA, 150), ("右移", "(… + 半格) >> shift", "等于除以 2^shift", DMA, 190), ("夹住", "[-128, 127]", "ReLU 时是 [0, 127]", SPM, 160)]
    x = 32
    for i, (a, b, c, pal, w) in enumerate(steps):
        f.rect(x, 110, w, 128, pal[1], pal[0], r=12)
        f.text(x + w / 2, 142, a, 17, pal[0], bold=True)
        f.text(x + w / 2, 178, b, 14, INK, mono=True)
        f.text(x + w / 2, 212, c, 12, SOFT)
        if i < len(steps) - 1:
            f.arrow([(x + w + 3, 174), (x + w + 33, 174)], INK, 2.4)
        x += w + 36
    f.rect(560, 252, 376, 4, DMA[0], r=2)
    f.text(748, 280, "requantize：乘以一个小数，但不用小数", 15, DMA[0], bold=True)
    f.rect(32, 300, 1136, 100, "#F1F5F9", r=10)
    f.text(600, 334, "例：要乘以 0.0072，就先找到   0.0072 ≈ 1979120930 / 2^38", 16, INK, mono=False, bold=True)
    f.text(600, 370, "于是 10000 × 0.0072  =  (10000 × 1979120930) >> 38  =  72", 16, INK, mono=True)
    f.save("ch05_requant")


def ch05_perchannel():
    f = Fig(1100, 400, "每个通道用自己的刻度（per-channel）", "同一层里，有的通道权重很大，有的很小。共用一个 scale，小的那个会被压扁（示意图）")
    import random
    random.seed(4)
    for p, (title, pal) in enumerate([("整层共用一个 scale", RED), ("每个通道自己的 scale", SPM)]):
        x = 32 + p * 530
        f.rect(x, 92, 506, 226, "white", pal[0], r=14)
        f.text(x + 253, 122, title, 17, pal[0], bold=True)
        for c, (nm, rng) in enumerate([("通道 A：最大 2.0", 2.0), ("通道 B：最大 0.05", 0.05)]):
            y = 172 + c * 76
            f.text(x + 24, y - 16, nm, 14, INK, anchor="start")
            f.rect(x + 24, y - 4, 458, 26, "#F8FAFC", LINE, r=4, sw=1)
            span = 229 if (p == 1 or c == 0) else 6
            for k in range(26):
                v = random.uniform(-1, 1)
                f.circle(round(x + 253 + v * span * 0.96, 1), y + 9, 4, MXU[0] if c == 0 else VPU[0])
            if c == 1:
                f.text(x + 24, y + 46, "只用到 −3 到 3，几乎全部变成 0" if p == 0 else "用满 −127 到 127", 14, pal[0], anchor="start", bold=True)
    note(f, 336, "代价几乎为零：requantize 本来就是每个输出通道做一次，只要让每个通道带自己的 mult 和 shift 就好")
    f.save("ch05_perchannel")


def ch06_chip():
    f = Fig(1200, 540, "TinyNPU 的内部", "三个引擎共用一块 SPM，各自按顺序执行自己的指令，但彼此并行")
    f.box(32, 150, 170, 250, "DRAM", DRAM, 24, r=14)
    f.text(117, 310, "权重、输入、输出", 13, SOFT)
    f.rect(250, 96, 918, 372, "#F8FAFC", "#334155", r=18, sw=2.4)
    f.text(1144, 124, "芯片", 15, "#334155", anchor="end", bold=True)
    f.rect(280, 206, 120, 136, DMA[1], DMA[0], r=12)
    f.text(340, 258, "DMA", 22, DMA[0], bold=True)
    f.text(340, 300, "8 B / cycle", 13, INK)
    f.text(340, 320, "启动 32 cycles", 12, SOFT)
    f.arrow([(205, 274), (277, 274)], DMA[0], 5, both=True)
    f.rect(470, 130, 170, 300, SPM[1], SPM[0], r=12)
    f.text(555, 160, "SPM", 22, SPM[0], bold=True)
    f.text(555, 182, "32 KB", 13, INK)
    for i, t in enumerate(["输入 tile", "权重", "参数表", "输出 tile"]):
        f.rect(490, 200 + i * 54, 130, 44, "white", SPM[0], r=6)
        f.text(555, 227 + i * 54, t, 14, INK)
    f.arrow([(403, 274), (467, 274)], DMA[0], 5, both=True)
    f.rect(716, 120, 300, 206, MXU[1], MXU[0], r=12)
    f.text(736, 148, "MXU  16×16 乘加阵列", 16, MXU[0], anchor="start", bold=True)
    for r in range(6):
        for c in range(10):
            f.rect(738 + c * 26, 164 + r * 24, 21, 19, MXU[0], r=3, opacity=0.55 + 0.45 * ((r + c) % 2))
    f.arrow([(643, 222), (713, 222)], MXU[0], 5, both=True)
    f.box(1034, 164, 114, 118, "requant", GOLD, 15, sub="+ clamp", r=10)
    f.arrow([(1018, 222), (1032, 222)], GOLD[0], 3)
    f.rect(716, 350, 432, 86, VPU[1], VPU[0], r=12)
    f.text(736, 378, "VPU  16 条并行通道", 16, VPU[0], anchor="start", bold=True)
    for i, t in enumerate(["add", "relu", "maxpool", "avgpool"]):
        f.rect(736 + i * 100, 390, 90, 32, "white", VPU[0], r=6)
        f.text(781 + i * 100, 411, t, 14, INK, mono=True)
    f.arrow([(643, 393), (713, 393)], VPU[0], 5, both=True)
    note(f, 484, "MXU 与 VPU 都碰不到 DRAM。所有数据都要先经过 DMA 进 SPM，这就是编译器要解决的一切问题的来源", 40)
    f.save("ch06_chip")


def ch06_systolic():
    f = Fig(1200, 520, "矩阵阵列（systolic array）怎么工作", "一行负责一个输入通道，一列负责一个输出通道。示意图画成 4×4，真正的是 16×16")
    ox, oy, s = 250, 150, 74
    for r in range(4):
        f.box(70, oy + r * s, 110, 56, f"输入通道 {r}", VPU, 14, r=8, bold=False)
        f.arrow([(183, oy + r * s + 28), (ox - 4, oy + r * s + 28)], VPU[0], 3)
        for c in range(4):
            f.rect(ox + c * s, oy + r * s, 58, 56, MXU[1], MXU[0], r=8)
            f.text(ox + c * s + 29, oy + r * s + 25, "×", 20, MXU[0], bold=True)
            f.text(ox + c * s + 29, oy + r * s + 46, f"w{c}{r}", 12, INK, mono=True)
            if c < 3:
                f.arrow([(ox + c * s + 59, oy + r * s + 28), (ox + c * s + 73, oy + r * s + 28)], VPU[0], 1.8)
            if r < 3:
                f.arrow([(ox + c * s + 29, oy + r * s + 57), (ox + c * s + 29, oy + r * s + 73)], DMA[0], 1.8)
    for c in range(4):
        f.arrow([(ox + c * s + 29, oy + 3 * s + 57), (ox + c * s + 29, oy + 4 * s + 8)], DMA[0], 3)
        f.box(ox + c * s - 3, oy + 4 * s + 10, 64, 34, f"acc {c}", DMA, 13, r=6)
    f.rect(600, 130, 568, 232, "white", LINE, r=12)
    f.text(624, 162, "每个格子每个 cycle 只做一件小事", 17, INK, bold=True, anchor="start")
    for i, (a, b, pal) in enumerate([("→", "把输入往右传给邻居（一份数据，整行共用）", VPU), ("×", "乘上自己手里的权重", MXU), ("↓", "加上从上面来的部分和，往下传", DMA)]):
        f.badge(642, 198 + i * 40, a, pal[0])
        f.text(666, 204 + i * 40, b, 15, INK, anchor="start")
    f.text(624, 328, "数据像心跳一样一格一格流动，所以叫 systolic（心脏收缩）", 14, SOFT, anchor="start")
    f.text(624, 348, "", 14)
    f.rect(600, 380, 568, 110, "#F1F5F9", r=10)
    f.text(884, 412, "一次卷积需要的 cycles", 16, INK, bold=True)
    f.text(884, 442, "H × W × K × K × ⌈输入通道/16⌉ × ⌈输出通道/16⌉", 17, MXU[0], mono=False, bold=True)
    f.text(884, 470, "17 个输入通道要跑 2 趟，和 32 个一样慢：通道数最好是 16 的倍数", 14, SOFT)
    f.save("ch06_systolic")


def ch06_sync():
    f = Fig(1200, 430, "没有同步，就会读到还没准备好的数据", "每条指令带着「等某个引擎完成第 n 条指令」的计数")

    def lanes(x, title, pal, ok):
        f.rect(x, 92, 560, 240, "white", pal[0], r=14)
        f.text(x + 280, 122, title, 16, pal[0], bold=True)
        for i, (n, p) in enumerate([("DMA", DMA), ("MXU", MXU)]):
            y = 146 + i * 76
            f.text(x + 20, y + 32, n, 14, p[0], anchor="start", bold=True)
            f.rect(x + 66, y, 474, 52, "#F8FAFC", LINE, r=6, sw=1)
        for k in range(3):
            f.box(x + 72 + k * 76, 152, 70, 40, f"load {k + 1}", DMA, 13, solid=True, bold=False, r=5)
        if ok:
            f.box(x + 304, 228, 110, 40, "conv", MXU, 14, solid=True, r=5)
            f.arrow([(x + 298, 194), (x + 298, 248), (x + 302, 248)], SPM[0], 3)
            f.text(x + 196, 254, "wait(DMA ≥ 3)", 14, SPM[0], bold=True, mono=True)
            f.box(x + 420, 152, 70, 40, "store", DMA, 13, solid=True, bold=False, r=5)
            f.arrow([(x + 416, 246), (x + 455, 246), (x + 455, 195)], SPM[0], 3)
        else:
            f.box(x + 72, 228, 110, 40, "conv", MXU, 14, solid=True, r=5)
            f.text(x + 200, 254, "权重还在路上，算出来的是垃圾", 14, RED[0], anchor="start", bold=True)
        f.text(x + 280, 316, "时间 →", 13, SOFT)

    lanes(32, "忘了等待", RED, False)
    lanes(608, "有等待", SPM, True)
    note(f, 352, "真实硬件不会提醒你，只会安静地给错误答案。我们的模拟器会证明每一对有冲突的指令都有先后顺序，否则报错", 50)
    f.save("ch06_sync")


for fn in (ch02_export, ch03_conv, ch03_oracle, ch04_cleanup, ch04_bn, ch04_layout, ch05_scale, ch05_requant, ch05_perchannel,
           ch06_chip, ch06_systolic, ch06_sync):
    fn()
