from figlib import *

W = 1000


def note(f, y, text, h=46, size=16):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    rows = text.split("\n")
    for i, row in enumerate(rows):
        f.text(f.w / 2, y + h / 2 + 6 + (i - (len(rows) - 1) / 2) * 25, row, size, INK)


def grid(f, x, y, values, pal, cell=48, hot=None, label=None, size=16, h=None):
    h = h or cell
    for r, row in enumerate(values):
        for c, v in enumerate(row):
            on = hot and hot(r, c)
            f.rect(x + c * cell, y + r * h, cell, h, pal[0] if on else pal[1], "white", r=4, sw=3)
            if v != "":
                f.text(x + (c + 0.5) * cell, y + (r + 0.5) * h + 6, v, size, "white" if on else INK, mono=True)
    if label:
        f.text(x + len(values[0]) * cell / 2, y - 14, label, 16, pal[0], bold=True)


def ch17_conv():
    f = Fig(W, 560, "1×1 卷积 ＝ 矩阵乘法", "左边是第 03 章的卷积，窗口缩小到 1×1 之后，邻居就不见了")
    for i, (title, k) in enumerate([("3×3 的窗口", 3), ("1×1 的窗口", 1)]):
        x = 60 + i * 250
        f.text(x + 90, 116, title, 17, INK, bold=True)
        for r in range(5):
            for c in range(5):
                on = abs(r - 2) <= k // 2 and abs(c - 2) <= k // 2
                f.rect(x + c * 36, 134 + r * 36, 36, 36, VPU[0] if on else VPU[1], "white", r=3, sw=2)
        f.text(x + 90, 344, "看自己和 8 个邻居" if k == 3 else "只看自己", 15, SOFT)
    f.arrow([(256, 224), (296, 224)], SOFT)
    f.arrow([(506, 224), (556, 224)], SOFT)
    f.text(760, 116, "把每个像素排成一行，就是矩阵", 17, INK, bold=True)
    grid(f, 580, 176, [[1, 2, 3], [4, 5, 6]], VPU, 46, lambda r, c: r == 1, "x")
    f.text(738, 228, "·", 26, SOFT)
    grid(f, 760, 176, [[1, 0, 1], [0, 1, 0]], MXU, 46, lambda r, c: r == 0, "W")
    f.text(918, 226, "→", 24, SOFT)
    f.text(960, 206, "4  2", 18, SPM[0], bold=True, mono=True)
    f.text(960, 252, "10 5", 18, SPM[0], bold=True, mono=True)
    f.text(760, 306, "4×1 ＋ 5×0 ＋ 6×1 ＝ 10", 19, SPM[0], bold=True)
    f.text(760, 336, "x 的第 1 行，乘 W 的第 0 行", 15, SOFT)
    rows = [("图片有 T 个像素", "句子有 T 个 token"), ("每个像素有几个通道", "每个 token 有几个特征"), ("有几个输出通道", "有几个新的特征")]
    for i, (a, b) in enumerate(rows):
        x = 32 + i * 316
        f.rect(x, 372, 304, 96, "white", LINE, r=10)
        f.text(x + 152, 404, a, 16, VPU[0], bold=True)
        f.text(x + 152, 428, "＝", 15, SOFT)
        f.text(x + 152, 454, b, 16, MXU[0], bold=True)
    note(f, 492, "硬件不知道自己在处理图片还是句子，它只看到高度、宽度、通道三个数字")
    f.save("ch17_conv")


def ch17_matmul():
    f = Fig(W, 470, "同一条 Conv 指令，三种用法", "MXU 只会做一件事：a 的一行，乘上 b 的一行，再加起来")
    rows = [("全连接层", "x", "每个 token 的特征", "W", "训练好的权重", "新的特征", "编译时就知道 b"),
            ("比对分数", "Q", "我想找什么", "K", "我是谁", "T × T 个分数", "两边都是刚算出来的"),
            ("取出内容", "比例", "softmax 的结果", "Vᵀ", "转置过的内容", "混合后的特征", "两边都是刚算出来的")]
    xs = [32, 176, 424, 660]
    for x, t, c in zip([104, 288, 536, 754], ["用在哪里", "a（输入）", "b（权重的位置）", "结果"], [INK, VPU[0], MXU[0], SPM[0]]):
        f.text(x, 112, t, 16, c, bold=True)
    for i, (use, a, asub, b, bsub, out, diff) in enumerate(rows):
        y = 132 + i * 84
        f.text(104, y + 42, use, 18, INK, bold=True)
        f.box(xs[1], y, 224, 68, a, VPU, 19, sub=asub)
        f.text(412, y + 42, "·", 26, SOFT)
        f.box(xs[2], y, 224, 68, b, GOLD if i else MXU, 19, sub=bsub, solid=False)
        f.text(xs[3] - 2, y + 40, "→", 20, SOFT)
        f.text(754, y + 32, out, 17, SPM[0], bold=True)
        f.text(754, y + 56, diff, 14, SOFT)
        if i:
            f.rect(870, y + 12, 98, 44, GOLD[1], GOLD[0], r=22)
            f.text(919, y + 40, "新用法", 15, GOLD[0], bold=True)
    note(f, 396, "Conv 指令只是从片上内存的某个地址开始读「权重」。放 K 进去，也一样能算")
    f.save("ch17_matmul")


def ch17_scale():
    f = Fig(W, 460, "免费的除法：藏进倍率里", "int8 的结果本来就要乘一个倍率，多一个 1/√d，只是换一个常量")
    f.box(40, 150, 150, 72, "Q 的 int8", VPU, 17, sub="4 代表 4×0.5 = 2")
    f.box(40, 252, 150, 72, "K 的 int8", GOLD, 17, sub="4 代表 4×0.5 = 2")
    f.arrow([(190, 186), (232, 186), (232, 226), (262, 226)], SOFT)
    f.arrow([(190, 288), (232, 288), (232, 248), (262, 248)], SOFT)
    f.box(270, 200, 150, 74, "4 × 4 ＝ 16", MXU, 18, sub="int32 累加器", solid=True)
    f.arrow([(420, 222), (470, 222), (470, 176), (510, 176)], RED[0])
    f.arrow([(420, 252), (470, 252), (470, 300), (510, 300)], SPM[0])
    for y, pal, m, res, real in [(140, RED, "× 5.000", "80", "80 × 0.05 = 4.00"), (264, SPM, "× 3.536", "57", "57 × 0.05 = 2.85")]:
        f.box(518, y, 130, 72, m, pal, 19)
        f.arrow([(648, y + 36), (690, y + 36)], pal[0])
        f.box(698, y, 80, 72, res, pal, 22, solid=True)
        f.text(882, y + 34, real, 17, pal[0], bold=True)
    f.text(882, 200, "没有除以 √2", 15, SOFT)
    f.text(882, 324, "除以 √2（正确答案 2.83）", 15, SOFT)
    f.text(500, 370, "3.536 ＝ 0.5 × 0.5 ÷ 0.05 ÷ √2", 19, INK, bold=True, mono=False)
    note(f, 392, "编译时先算好 3.536，执行时一条指令都不会多")
    f.save("ch17_scale")


def ch17_transpose():
    f = Fig(W, 560, "不搬数据的转置", "我们需要 Vᵀ。V 是算出来的，所以换个方向算，直接就得到 Vᵀ")

    def panel(y, title, pal):
        f.rect(32, y, 936, 186, "white", pal[0], r=14)
        f.text(56, y + 32, title, 17, pal[0], bold=True, anchor="start")

    x, w = [[1, 2, 3], [4, 5, 6]], [[1, 0, 1], [0, 1, 0]]
    panel(92, "照字面做：先算 V，再转置", RED)
    grid(f, 70, 166, x, VPU, 38, label="x")
    f.text(200, 210, "·", 24, SOFT)
    grid(f, 218, 166, w, MXU, 38, label="W")
    f.text(352, 210, "→", 20, SOFT)
    grid(f, 372, 166, [[4, 2], [10, 5]], GOLD, 38, label="V")
    f.arrow([(456, 204), (580, 204)], RED[0], 2.6)
    f.text(516, 192, "转置", 16, RED[0], bold=True)
    f.text(516, 232, "一个一个字节搬", 14, SOFT)
    grid(f, 594, 166, [[4, 10], [2, 5]], SPM, 38, label="Vᵀ")
    f.text(824, 188, "多花 1,056 个周期", 20, RED[0], bold=True)
    f.text(824, 216, "（32 × 32 的矩阵）", 15, SOFT)
    panel(294, "编译时改写：把两个输入对调", SPM)
    grid(f, 70, 368, w, MXU, 38, label="W")
    f.text(200, 412, "·", 24, SOFT)
    grid(f, 218, 368, x, VPU, 38, label="x")
    f.arrow([(346, 406), (580, 406)], SPM[0], 2.6)
    f.text(462, 392, "(a · bᵀ)ᵀ ＝ b · aᵀ", 18, INK, bold=True)
    grid(f, 594, 368, [[4, 10], [2, 5]], SPM, 38, label="Vᵀ")
    f.text(824, 390, "0 个额外的周期", 20, SPM[0], bold=True)
    f.text(824, 418, "乘法的次数一样多", 15, SOFT)
    note(f, 498, "这是第 04 章「消除 Transpose」的延伸：最好的搬运，是不用搬")
    f.save("ch17_transpose")


def ch17_tiling():
    f = Fig(W, 610, "把一个序列切成小块", "x 有 64 个 token、128 个特征；W 有 64 KB，片上内存只有 32 KB")
    pals = [MXU, VPU, GOLD, SPM]
    f.text(120, 112, "x：8 KB", 16, INK, bold=True)
    f.rect(40, 126, 160, 128, DRAM[1], "white", r=4)
    f.text(120, 186, "64 个 token", 15, INK)
    f.text(120, 208, "每行都要完整", 14, SOFT)
    f.text(270, 186, "×", 26, SOFT)
    f.text(430, 112, "W：64 KB", 16, INK, bold=True)
    for i in range(4):
        f.rect(340, 126 + i * 48, 180, 44, pals[i][1], pals[i][0], r=4)
        f.text(430, 154 + i * 48, f"第 {i + 1} 批特征", 15, pals[i][0], bold=True)
    f.text(590, 186, "→", 26, SOFT)
    f.text(790, 112, "结果：64 × 512 ＝ 32 KB", 16, INK, bold=True)
    for i in range(4):
        for r in range(4):
            f.rect(650 + i * 70, 126 + r * 48, 66, 44, pals[i][1], pals[i][0], r=4)
            f.text(683 + i * 70, 154 + r * 48, r + i * 4 + 1, 15, pals[i][0], bold=True, mono=True)
    f.text(790, 340, "一批特征做完，再换下一批", 15, SOFT)
    for k, (title, pal, rows) in enumerate([
            ("特征在外圈", SPM, ["载入第 1 批 W，扫过所有 token", "载入第 2 批 W，扫过所有 token", "每批 W 只载入一次：64 KB"]),
            ("token 在外圈", RED, ["前 16 个 token：4 批 W 都要载入", "下 16 个 token：4 批 W 再载入一次", "总共载入 4 次：256 KB"])]):
        x = 32 + k * 474
        f.rect(x, 366, 462, 166, "white", pal[0], r=14)
        f.text(x + 231, 398, title, 18, pal[0], bold=True)
        for i, row in enumerate(rows):
            f.text(x + 231, 430 + i * 27, row, 16, INK, bold=i == 2)
        f.text(x + 231, 516, "35,328 个周期" if k == 0 else "59,520 个周期", 18, pal[0], bold=True)
    note(f, 548, "同样的切法、同样多的乘法，只差在循环的顺序。编译器会两种都估计，再挑便宜的")
    f.save("ch17_tiling")


ch17_conv()
ch17_matmul()
ch17_scale()
ch17_transpose()
ch17_tiling()
