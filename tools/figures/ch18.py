from figlib import *

W = 1000


def note(f, y, text, h=46, size=16):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    rows = text.split("\n")
    for i, row in enumerate(rows):
        f.text(f.w / 2, y + h / 2 + 6 + (i - (len(rows) - 1) / 2) * 25, row, size, INK)


def ch18_trip():
    f = Fig(W, 500, "为什么不交给 CPU 算？", "GPT-2 有 12 层。每一层的中间，都有芯片原本不会算的运算")
    steps = [("norm", 0), ("Q K V", 1), ("softmax", 0), ("混合", 1), ("norm", 0), ("变宽", 1), ("GELU", 0), ("变窄", 1)]
    for k, (title, pal) in enumerate([("交给 CPU：每一层要来回很多次", RED), ("芯片自己会算：全部留在芯片上", SPM)]):
        y = 92 + k * 172
        f.rect(32, y, 936, 158, "white", pal[0], r=14)
        f.text(54, y + 30, title, 17, pal[0], bold=True, anchor="start")
        if k == 0:
            f.text(54, y + 72, "芯片", 15, MXU[0], bold=True, anchor="start")
            f.text(54, y + 128, "CPU", 15, SOFT, bold=True, anchor="start")
        for i, (name, on) in enumerate(steps):
            x = 108 + i * 107
            down = k == 0 and not on
            by = y + (108 if down else 50) + (24 if k else 0)
            f.box(x, by, 92, 34, name, DRAM if down else MXU if on else VPU, 15, solid=not down)
            if i:
                was = k == 0 and not steps[i - 1][1]
                y0 = y + (125 if was else 67) + (24 if k else 0)
                f.arrow([(x - 15, y0), (x - 2, by + 17)], RED[0] if was != down else SOFT, 2.4 if was != down else 1.8)
    note(f, 436, "每次交接，双方都要停下来等对方。交接的次数越多，浪费的时间越多")
    f.save("ch18_trip")


def ch18_softmax():
    f = Fig(W, 610, "只用整数的 softmax", "四个 token，第 4 个是未来，所以被遮住。scale = 0.05")
    heads = ["分数（int8）", "① 和最大值的差", "② 查表：exp", "③ 乘同一个倍率", "代表的比例"]
    xs = [40, 232, 424, 616, 808]
    for x, h, c in zip(xs, heads, [VPU[0], SOFT, GOLD[0], MXU[0], SPM[0]]):
        f.text(x + 76, 118, h, 16, c, bold=True)
    rows = [(40, 20, "385,750", 31, "24.4%"), (60, 0, "1,048,576", 84, "66.1%"), (20, 40, "141,909", 11, "8.7%"), (90, None, "遮住", 0, "0%")]
    for i, row in enumerate(rows):
        y = 138 + i * 62
        masked = row[1] is None
        for x, v, p in zip(xs, row, [VPU, DRAM, GOLD, MXU, SPM]):
            if masked and p is DRAM:
                continue
            f.box(x, y, 152, 48, v, DRAM if masked else p, 18, bold=False, mono=not isinstance(v, str) or v[0].isdigit())
        if not masked:
            for a, b in zip(xs, xs[1:]):
                f.arrow([(a + 154, y + 24), (b - 4, y + 24)], SOFT, 2)
        else:
            f.line(xs[0] + 14, y + 24, xs[0] + 138, y + 24, RED[0], 2.5)
    f.rect(32, 398, 936, 116, "white", LINE, r=10)
    for i, (t, c, s) in enumerate([("第 1 趟", SOFT, "找最大值：60（被遮住的 90 不算）"), ("第 2 趟", GOLD[0], "查表并加总：385,750 ＋ 1,048,576 ＋ 141,909 ＝ 1,576,235"),
                                   ("第 3 趟", MXU[0], "只做一次除法：127 ÷ 总和。例如 1,048,576 × 127 ÷ 1,576,235 ≈ 84")]):
        f.text(56, 430 + i * 32, t, 16, c, anchor="start", bold=True)
        f.text(136, 430 + i * 32, s, 16, INK, anchor="start")
    note(f, 534, "差值只有 0 到 255 这 256 种，所以 exp 可以在编译时全部算好，做成一张表")
    f.save("ch18_softmax")


def ch18_mask():
    f = Fig(W, 480, "切块之后，遮罩也要跟着走", "8 个 token 的分数表。编译器切成两块，每块 4 行")
    for t in range(8):
        for s in range(8):
            on = s <= t
            pal = VPU if t < 4 else MXU
            f.rect(70 + s * 40, 104 + t * 34 + (10 if t > 3 else 0), 38, 32, pal[0] if on else "#E5E9EF", r=4)
        f.text(56, 126 + t * 34 + (10 if t > 3 else 0), t, 15, SOFT, anchor="end", mono=True)
    for k, (pal, y, a, b, rows) in enumerate([(VPU, 104, "第 1 块：第 0 到 3 行", "valid = 1", "每行可以看 1、2、3、4 个"), (MXU, 250, "第 2 块：第 4 到 7 行", "valid = 5", "每行可以看 5、6、7、8 个")]):
        f.arrow([(400, y + 66), (456, y + 66)], pal[0], 2.4)
        f.rect(464, y + 6, 504, 120, "white", pal[0], r=12)
        f.text(484, y + 38, a, 17, pal[0], bold=True, anchor="start")
        f.text(484, y + 72, b, 21, INK, bold=True, anchor="start", mono=True)
        f.text(484, y + 104, rows, 16, SOFT, anchor="start")
    note(f, 408, "如果第 2 块也从 valid = 1 开始，第 4 个 token 就只看得到第 0 个，答案会全部错掉")
    f.save("ch18_mask")


def ch18_gelu():
    import math
    f = Fig(W, 500, "GELU：把所有答案先算好", "输入是 int8，只有 256 种可能。scale = 0.05，所以真实的值从 -6.4 到 6.35")
    x0, y0, sx, sy = 270, 300, 34, 34
    f.rect(32, 92, 470, 310, "white", LINE, r=14)
    f.line(48, y0, 486, y0, LINE, 1.6)
    f.line(x0, 108, x0, 386, LINE, 1.6)
    g = lambda x: x * 0.5 * (1 + math.erf(x / math.sqrt(2)))
    for i in range(-128, 104, 4):
        x = i * 0.05
        f.circle(x0 + x * sx, y0 - g(x) * sy, 3.4, VPU[0])
    f.text(150, 126, "每一点就是表里的一格", 15, VPU[0], bold=True)
    f.text(150, 150, "（这里只画出四分之一）", 14, SOFT)
    for v in (-4, 4):
        f.text(x0 + v * sx, y0 + 22, v, 14, SOFT)
    f.text(748, 112, "编译时：算 256 次", 17, GOLD[0], bold=True)
    for i, (a, b, c) in enumerate([("-128", "0", "gelu(-6.40) = 0.00"), ("-10", "-3", "gelu(-0.50) = -0.15"), ("10", "7", "gelu(0.50) = 0.35"), ("40", "39", "gelu(2.00) = 1.95"), ("127", "127", "gelu(6.35) = 6.35")]):
        y = 128 + i * 44
        f.box(530, y, 90, 36, a, VPU, 16, mono=True, bold=False)
        f.arrow([(622, y + 18), (650, y + 18)], SOFT)
        f.box(656, y, 90, 36, b, GOLD, 16, mono=True, bold=False)
        f.text(764, y + 24, c, 16, SOFT, anchor="start")
    f.text(748, 376, "执行时：out = table[in]", 18, INK, bold=True)
    note(f, 424, "不管函数多复杂，只要输入是一个 int8，就是一张 256 字节的表")
    f.save("ch18_gelu")


def ch18_norm():
    f = Fig(W, 600, "只用整数的 LayerNorm", "一个 token 的 4 个特征：[1, 3, 5, 7]，N = 4")
    f.rect(32, 92, 936, 150, "white", GOLD[0], r=14)
    f.text(54, 122, "第 1 趟：只要两个总和", 17, GOLD[0], bold=True, anchor="start")
    f.text(54, 160, "S1 ＝ 1 ＋ 3 ＋ 5 ＋ 7 ＝ 16", 18, INK, anchor="start")
    f.text(54, 194, "S2 ＝ 1² ＋ 3² ＋ 5² ＋ 7² ＝ 1 ＋ 9 ＋ 25 ＋ 49 ＝ 84", 18, INK, anchor="start")
    f.text(54, 226, "全部是整数，一点误差都没有", 15, SOFT, anchor="start")
    f.rect(32, 256, 936, 90, "white", RED[0], r=14)
    f.text(54, 286, "整行只做一次：开根号、除法", 17, RED[0], bold=True, anchor="start")
    f.text(54, 322, "√( N × S2 − S1 × S1 ) ＝ √( 336 − 256 ) ＝ √80 ＝ 8.944", 18, INK, anchor="start")
    f.rect(32, 360, 936, 160, "white", SPM[0], r=14)
    f.text(54, 390, "第 2 趟：每个数字 ( N × x − S1 ) ÷ 8.944", 17, SPM[0], bold=True, anchor="start")
    for i, (x, d, r) in enumerate([(1, -12, "-1.342"), (3, -4, "-0.447"), (5, 4, "0.447"), (7, 12, "1.342")]):
        X = 54 + i * 226
        f.box(X, 408, 56, 40, x, VPU, 18, mono=True)
        f.arrow([(X + 58, 428), (X + 78, 428)], SOFT)
        f.box(X + 84, 408, 64, 40, d, DRAM, 18, mono=True)
        f.arrow([(X + 116, 450), (X + 116, 466)], SOFT)
        f.box(X + 66, 470, 100, 38, r, SPM, 18, mono=True, solid=True)
    note(f, 536, "上下都多乘了 N，所以不用先算平均值，也就没有四舍五入的误差")
    f.save("ch18_norm")


for draw in (ch18_trip, ch18_softmax, ch18_mask, ch18_gelu, ch18_norm):
    draw()
