import math

from figlib import *

W = 1000


def note(f, y, text, h=46, size=16):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    rows = text.split("\n")
    for i, row in enumerate(rows):
        f.text(f.w / 2, y + h / 2 + 6 + (i - (len(rows) - 1) / 2) * 25, row, size, INK)


def ch23_kitchen():
    f = Fig(W, 400, "厨师很快，菜却送得很慢", "做 100 道菜要多久？看最慢的那一个")
    f.box(60, 110, 250, 120, "送菜", DMA, 26, solid=True, sub="每小时 10 道的材料")
    f.box(375, 110, 250, 120, "厨房冰箱", SPM, 24, sub="只放得下一点点")
    f.box(690, 110, 250, 120, "厨师", MXU, 26, solid=True, sub="每小时能做 100 道")
    f.arrow([(310, 170), (371, 170)], DMA[0], 3)
    f.arrow([(625, 170), (686, 170)], MXU[0], 3)
    f.text(185, 262, "100 ÷ 10 = 10 小时", 19, DMA[0], bold=True)
    f.text(815, 262, "100 ÷ 100 = 1 小时", 19, MXU[0], bold=True)
    f.text(185, 290, "DRAM 与 DMA", 15, SOFT)
    f.text(500, 262, "SPM", 15, SOFT)
    f.text(815, 290, "MXU", 15, SOFT)
    note(f, 316, "总共 10 小时。这时候再请一个更快的厨师，一分钟都不会省下来")
    f.save("ch23_kitchen")


def ch23_busy():
    f = Fig(W, 440, "读和写，忙的不是同一个人", "GPT-2 在 64×64 的芯片上，每个引擎忙碌的时间比例")
    data = [("prefill：一次读 64 个 token", (55.1, 75.8, 16.2)), ("decode：一次写 1 个 token", (7.6, 99.2, 0.4))]
    for k, (title, vals) in enumerate(data):
        y = 88 + k * 140
        f.text(40, y + 14, title, 18, INK, bold=True, anchor="start")
        for i, (name, pal, v) in enumerate(zip(("MXU 计算", "DMA 搬运", "VPU"), (MXU, DMA, VPU), vals)):
            yy = y + 28 + i * 30
            f.text(140, yy + 17, name, 15, INK, anchor="end")
            f.rect(152, yy, 700, 22, "#F1F5F9", r=3)
            f.rect(152, yy, 7 * v, 22, pal[0], r=3)
            f.text(864, yy + 17, f"{v}%", 16, INK, anchor="start", bold=True)
    note(f, 372, "写字的时候，4,096 个乘法器有 92% 的时间在等数据")
    f.save("ch23_busy")


def ch23_roofline():
    f = Fig(W, 600, "屋顶线：速度的天花板", "绿点是量到的速度。两个轴都是对数，每一格是四倍")
    x0, x1, y0, y1 = 110, 930, 500, 124
    X = lambda v: x0 + (math.log2(v) + 1) / 9 * (x1 - x0)          # 0.5 .. 256
    Y = lambda v: y0 - (math.log2(v) - 5) / 8 * (y0 - y1)          # 32 .. 8192
    for v in (1, 4, 16, 64, 256):
        f.line(X(v), y1, X(v), y0)
        f.text(X(v), y0 + 24, str(v), 15, SOFT)
    for v in (64, 256, 1024, 4096):
        f.line(x0, Y(v), x1, Y(v))
        f.text(x0 - 12, Y(v) + 5, f"{v:,}", 15, SOFT, anchor="end")
    f.text((x0 + x1) / 2, y0 + 48, "每搬 1 个字节，可以做几次乘加", 16, INK, bold=True)
    f.text(x0 - 60, y1 - 12, "每周期乘加次数", 15, INK, anchor="start", bold=True)
    f.line(X(0.5), Y(32), X(64), Y(4096), DMA[0], 4)
    f.line(X(64), Y(4096), X(256), Y(4096), MXU[0], 4)
    f.text(X(4.6), Y(1500), "被搬运限制", 18, DMA[0], bold=True)
    f.text(X(150), Y(4096) - 14, "被计算限制", 18, MXU[0], bold=True)
    for tokens, d, v in ((1, 1.0, 58), (4, 3.9, 226), (16, 14.8, 785), (64, 51.3, 2082), (256, 100.7, 2917)):
        f.circle(X(d), Y(v), 8, SPM[0])
        f.text(X(d) + 16, Y(v) + 16, f"{tokens} 个 token", 16, INK, anchor="start", bold=True)
    note(f, 556, "同一份权重搬进来以后，给越多 token 用，就越靠近右上角", 34)
    f.save("ch23_roofline")


def ch23_chips():
    f = Fig(W, 440, "该买什么样的芯片？", "和现在的芯片比较，快几倍")
    rows = [("乘法器 4 倍", 1.24, 1.01), ("DRAM 带宽 2 倍", 1.20, 1.85), ("DRAM 带宽 4 倍", 1.39, 3.12), ("SPM 4 倍", 0.91, 1.01)]
    f.rect(250, 84, 18, 18, VPU[0], r=3)
    f.text(276, 99, "prefill（读）", 16, INK, anchor="start")
    f.rect(400, 84, 18, 18, GOLD[0], r=3)
    f.text(426, 99, "decode（写）", 16, INK, anchor="start")
    x0, unit = 220, 210
    f.line(x0 + unit, 114, x0 + unit, 366, INK, 1.5, dash="5 5")
    for i, (name, a, b) in enumerate(rows):
        y = 122 + i * 62
        f.text(x0 - 14, y + 32, name, 17, INK, bold=True, anchor="end")
        for k, (v, pal) in enumerate(((a, VPU), (b, GOLD))):
            f.rect(x0, y + k * 25, unit * v, 23, pal[0], r=3)
            f.text(x0 + unit * max(v, 1) + 10, y + k * 25 + 17, f"{v:.2f}×", 15, INK, anchor="start", bold=v > 1.5)
    note(f, 380, "decode 只在乎带宽。这就是 AI 芯片要用昂贵的 HBM 内存的原因")
    f.save("ch23_chips")


def ch23_journey():
    f = Fig(W, 560, "从一个 MLP，到 GPT-2", "同一个编译器，一章加一个能力")
    rows = [("第 00–05 章", "看懂模型", ["计算图", "图优化", "int8 量化"], VPU),
            ("第 06–11 章", "变成指令", ["融合", "切块", "内存规划", "调度"], MXU),
            ("第 12–14 章", "跑起来", ["runtime", "MLIR", "CNN 99.15%"], SPM),
            ("第 15–18 章", "学会 Transformer", ["attention", "矩阵乘法", "整数 softmax"], DMA),
            ("第 19–20 章", "写出文字", ["mini GPT", "KV cache"], GOLD),
            ("第 21–23 章", "真正的 LLM", ["GPT-2 124M", "困惑度 53.6", "瓶颈分析"], RED)]
    for i, (ch, name, items, pal) in enumerate(rows):
        y = 88 + i * 76
        f.rect(32, y, 936, 62, "white", pal[0], r=10)
        f.rect(32, y, 230, 62, pal[0], r=10)
        f.text(147, y + 27, ch, 15, "white")
        f.text(147, y + 50, name, 18, "white", bold=True)
        n = len(items)
        w = (680 - (n - 1) * 14) / n
        for k, t in enumerate(items):
            f.box(276 + k * (w + 14), y + 11, w, 40, t, pal, 16)
    f.save("ch23_journey")


for draw in (ch23_kitchen, ch23_busy, ch23_roofline, ch23_chips, ch23_journey):
    draw()
