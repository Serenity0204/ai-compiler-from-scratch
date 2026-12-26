from figlib import *

W = 1000


def note(f, y, text, h=46, size=16):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    f.text(f.w / 2, y + h / 2 + 6, text, size, INK)


def grid(f, x, y, cell, values, pals, size=20):
    n = len(values)
    for r in range(n):
        for c in range(n):
            pal = pals[r * 2 // n][c * 2 // n]
            f.rect(x + c * cell, y + r * cell, cell - 6, cell - 6, pal[1], pal[0], r=7)
            f.text(x + c * cell + (cell - 6) / 2, y + r * cell + cell / 2 + 4, values[r][c], size, INK, bold=True)


def ch29_parts():
    f = Fig(W, 440, "VPU 的四个部分", "16 个通道同时走，每个周期 16 个数字")
    f.rect(40, 100, 120, 250, SPM[1], SPM[0], r=14, sw=2.4)
    f.lines(100, 214, ["SPM", "三个端口"], 17, 28)
    f.box(210, 126, 170, 110, "循环", VPU, 19, sub="地址，读 a 和 b", solid=True)
    f.box(424, 126, 170, 110, "窗口", VPU, 19, sub="最大值，或总和", solid=True)
    f.box(638, 126, 300, 110, "16 条 lane", VPU, 19, sub="× 倍率，相加，移位，夹住", solid=True)
    f.arrow([(162, 160), (206, 160)], SPM[0], 2.6)
    f.arrow([(162, 202), (206, 202)], SPM[0], 2.6)
    f.arrow([(382, 181), (420, 181)], VPU[0], 2.6)
    f.arrow([(596, 181), (634, 181)], VPU[0], 2.6)
    f.arrow([(788, 238), (788, 310), (164, 310)], VPU[0], 2.6)
    f.text(476, 300, "结果，一次 16 个字节", 15, SOFT)
    note(f, 374, "加法、ReLU、最大池化、平均池化，走的都是同一条路")
    f.save("ch29_parts")


def ch29_lane():
    f = Fig(W, 520, "一条 lane，四种用法", "同一个电路，只是常数不同")
    f.text(W / 2, 112, "结果 = 夹住 ( ( a × mult_a + b × mult_b ) ÷ 2^shift )", 21, VPU[0], bold=True)
    cols = [40, 210, 360, 510, 640, 760]
    names = ["指令", "a", "mult_a", "mult_b", "shift", "夹在"]
    for x, n in zip(cols, names):
        f.text(x + 16, 160, n, 15, SOFT, anchor="start", bold=True)
    rows = [("加法", "int8", "倍率 a", "倍率 b", "31 左右", "−128 ～ 127"),
            ("ReLU", "int8", "2", "0", "1", "0 ～ 127"),
            ("最大池化", "窗口的最大值", "2", "0", "1", "−128 ～ 127"),
            ("平均池化", "窗口的总和", "倍率", "0", "31 左右", "−128 ～ 127")]
    for i, r in enumerate(rows):
        y = 176 + i * 62
        f.rect(32, y, W - 64, 54, [VPU, SPM, MXU, DMA][i][1], [VPU, SPM, MXU, DMA][i][0], r=10)
        for j, (x, t) in enumerate(zip(cols, r)):
            f.text(x + 16, y + 34, t, 16, INK, anchor="start", bold=j == 0)
    note(f, 442, "ReLU 不需要新的电路：a × 2 ÷ 2 = a，再把负数夹成 0", h=52)
    f.save("ch29_lane")


def ch29_pool():
    f = Fig(W, 470, "4 × 4 的图片，2 × 2 的窗口", "每个周期读窗口里的一个位置，记住目前的最大值或总和")
    img = [[1, 5, 2, 0], [3, 7, 4, 2], [0, 1, 9, 8], [2, 1, 7, 6]]
    pals = [[MXU, VPU], [SPM, DMA]]
    grid(f, 50, 110, 62, img, pals)
    f.text(174, 386, "输入", 16, SOFT)
    f.text(378, 118, "左上角的窗口", 16, MXU[0], anchor="start", bold=True)
    for i, (v, m, s) in enumerate(((1, 1, 1), (5, 5, 6), (3, 5, 9), (7, 7, 16))):
        y = 130 + i * 52
        f.box(378, y, 52, 42, v, MXU, 17)
        f.text(448, y + 27, "→", 18, SOFT)
        f.box(470, y, 100, 42, f"最大 {m}", MXU, 15, solid=i == 3)
        f.box(580, y, 100, 42, f"总和 {s}", GOLD, 15, solid=i == 3)
    for k, (title, vals) in enumerate((("最大", [[7, 4], [2, 9]]), ("平均", [[4, 2], [1, 8]]))):
        y = 112 + k * 140
        f.text(740, y + 66, title, 17, INK, bold=True)
        grid(f, 790, y, 56, vals, pals)
    note(f, 404, "左上角：最大 7；平均 16 ÷ 4 = 4。每个窗口 4 个周期，同时做 16 个通道")
    f.save("ch29_pool")


def ch29_constants():
    f = Fig(W, 480, "每个通道的常数都不同，怎么办？", "8 个像素、128 个通道。一次能读两个通道的常数，16 个通道要 8 个周期")
    x0 = 60
    f.text(x0, 116, "先走完一个像素的所有通道", 17, RED[0], anchor="start", bold=True)
    at = x0
    for i in range(6):
        f.box(at, 128, 108, 56, "读常数 × 8", GOLD, 14)
        f.box(at + 110, 128, 24, 56, "", VPU, solid=True)
        at += 142
    f.text(at + 6, 162, "……", 18, SOFT, anchor="start")
    f.text(x0, 214, "8 像素 × 8 组 × (8 + 1) = 576 个周期", 16, INK, anchor="start")
    f.text(x0, 272, "先走完 16 个通道的所有像素", 17, SPM[0], anchor="start", bold=True)
    at = x0
    for i in range(3):
        f.box(at, 284, 108, 56, "读常数 × 8", GOLD, 14)
        for k in range(8):
            f.box(at + 112 + k * 19, 284, 17, 56, "", VPU, solid=True)
        at += 274
    f.text(at + 6, 318, "……", 18, SOFT, anchor="start")
    f.text(x0, 370, "8 组 × (8 + 8) = 128 个周期", 16, INK, anchor="start")
    note(f, 404, "和第 27 章一样：好不容易读进来的东西，先用够再换下一组")
    f.save("ch29_constants")


def ch29_ask():
    f = Fig(W, 430, "问两个端口，答案不一定一起来", "一步要读 a 和 b。SPM 可能先答应其中一个")
    x0, c = 190, 124
    for t in range(6):
        f.text(x0 + t * c + 58, 108, f"周期 {t}", 15, SOFT)
    rows = [("端口 a", [("要求 1", SPM, 1), ("要求 2", SPM, 1), None, None, ("要求 3", SPM, 1), None]),
            ("端口 b", [("要求 1", SPM, 1), ("等", RED, 0), ("等", RED, 0), ("要求 2", SPM, 1), ("要求 3", SPM, 1), None]),
            ("送进窗口", [None, None, ("第 1 步", VPU, 1), None, None, ("第 2 步", VPU, 1)])]
    for r, (name, cells) in enumerate(rows):
        y = 122 + r * 68
        f.text(x0 - 16, y + 34, name, 16, INK, anchor="end", bold=True)
        for t, cell in enumerate(cells):
            f.rect(x0 + t * c, y, c - 8, 54, "#F8FAFC", LINE, r=7)
            if cell:
                f.box(x0 + t * c, y, c - 8, 54, cell[0], cell[1], 15, solid=bool(cell[2]))
    note(f, 344, "a 先拿到的答案放在队列里等。两个都到齐，这一步才往下走", h=52)
    f.save("ch29_ask")


for draw in (ch29_parts, ch29_lane, ch29_pool, ch29_constants, ch29_ask):
    draw()
