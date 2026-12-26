from figlib import *

W = 1000


def note(f, y, text, h=46, size=16):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    rows = text.split("\n")
    for i, row in enumerate(rows):
        f.text(f.w / 2, y + h / 2 + 6 + (i - (len(rows) - 1) / 2) * 25, row, size, INK)


def ch22_giant():
    f = Fig(W, 510, "一个巨人，毁掉所有人的精度", "四个特征，要存成 int8")
    real = ["0.5", "-0.3", "0.8", "254"]
    f.text(120, 128, "真实的数", 17, SOFT)
    for i, v in enumerate(real):
        f.box(220 + i * 130, 100, 116, 46, v, RED if i == 3 else DRAM, 19)
    f.rect(32, 170, 936, 130, "white", RED[0], r=12)
    f.text(120, 212, "共用一把尺", 17, RED[0], bold=True)
    f.text(120, 238, "一格 = 2.0", 15, SOFT)
    for i, (q, v) in enumerate(zip(["0", "0", "0", "127"], ["0", "0", "0", "254"])):
        f.box(220 + i * 130, 186, 116, 42, q, RED if i < 3 else SPM, 19)
        f.text(278 + i * 130, 268, "还原 " + v, 16, RED[0] if i < 3 else INK, bold=i < 3)
    f.text(850, 212, "三个特征", 17, RED[0], bold=True)
    f.text(850, 238, "全部消失", 17, RED[0], bold=True)
    f.rect(32, 314, 936, 130, "white", SPM[0], r=12)
    f.text(120, 356, "各用一把尺", 17, SPM[0], bold=True)
    for i, (q, v, s) in enumerate(zip(["50", "-30", "80", "127"], real, ["0.01", "0.01", "0.01", "2.0"])):
        f.box(220 + i * 130, 330, 116, 42, q, SPM, 19)
        f.text(278 + i * 130, 398, "一格 " + s, 14, SOFT)
        f.text(278 + i * 130, 426, "还原 " + v, 16, INK)
    f.text(850, 356, "每一个", 17, SPM[0], bold=True)
    f.text(850, 382, "都很准", 17, SPM[0], bold=True)
    note(f, 456, "GPT-2 第 6 层：一般特征最大约 6，第 447 个特征却到 2,833")
    f.save("ch22_giant")


def ch22_where():
    f = Fig(W, 540, "每个特征自己的 scale，藏在哪里？", "换算全部在编译时算好，放进本来就有的表")
    f.box(40, 210, 170, 70, "x", SPM, 22, sub="每个特征一个 scale")
    rows = [(96, "LayerNorm", VPU, "表里本来就有每个特征的数字", "多乘一个 scale 就行"),
            (216, "MatMul", MXU, "权重 w 先乘上 scale", "(w × s) × (x ÷ s) = w × x"),
            (336, "加法", VPU, "每个特征一组倍率", "{mult_a, mult_b, shift}")]
    for y, name, pal, a, b in rows:
        f.arrow([(210, 245), (270, 245), (270, y + 45), (322, y + 45)], SPM[0], 2.2)
        f.box(330, y, 190, 90, name, pal, 21, solid=True)
        f.rect(544, y, 416, 90, "white", pal[0], r=10)
        f.text(752, y + 38, a, 17, INK, bold=True)
        f.text(752, y + 66, b, 16, SOFT)
    note(f, 452, "只有加法需要新功能：读取一张表。MatMul 和 LayerNorm 的硬件完全不用改\nSoftmax、GELU、注意力的 Q K V 仍然使用一个 scale", 72)
    f.save("ch22_where")


def ch22_center():
    f = Fig(W, 440, "平移分数，概率不变", "softmax 只看彼此的差距")
    for k, (x0, title, vals, pal, step) in enumerate(((60, "原本的分数", (303, 301, 296), RED, "一格 = 303 ÷ 127 ≈ 2.4"),
                                                (540, "全部减 300", (3, 1, -4), SPM, "一格 = 4 ÷ 127 ≈ 0.03"))):
        f.rect(x0 - 28, 88, 456, 270, "white", pal[0], r=12)
        f.text(x0 + 200, 118, title, 18, pal[0], bold=True)
        base = 296
        if k == 0:
            for i, v in enumerate(vals):
                f.rect(x0 + 30 + i * 125, base - v * 0.46, 80, v * 0.46, pal[0], r=3)
                f.text(x0 + 70 + i * 125, base - v * 0.46 - 8, str(v), 17, INK, bold=True)
        else:
            base = 220
            for i, v in enumerate(vals):
                h = abs(v) * 14
                f.rect(x0 + 30 + i * 125, base - h if v > 0 else base, 80, h, pal[0], r=3)
                f.text(x0 + 70 + i * 125, base - h - 8 if v > 0 else base + h + 20, str(v), 17, INK, bold=True)
        f.line(x0 + 10, base, x0 + 390, base)
        f.text(x0 + 200, 340, step, 17, pal[0], bold=True)
    f.text(500, 226, "→", 26, INK, bold=True)
    note(f, 374, "两边的概率都是 0.880、0.119、0.001")
    f.save("ch22_center")


def ch22_cut():
    f = Fig(W, 430, "剪掉最罕见的数", "一万个数里，只有一个是 25.4")
    base = 300
    for i in range(41):
        h = 110
        f.rect(60 + i * 8, base - h, 7, h, VPU[0])
    f.line(40, base, 960, base, INK, 1.5)
    f.text(224, 328, "9,999 个数，都在 −1 到 1", 16, INK)
    f.rect(900, base - 12, 8, 12, RED[0])
    f.text(904, 328, "25.4", 17, RED[0], bold=True)
    f.line(392, 110, 392, base, SPM[0], 3)
    f.text(404, 128, "在 1.0 剪断：一格 0.008，平均误差 0.002", 17, SPM[0], anchor="start", bold=True)
    f.line(912, 170, 912, base, RED[0], 3)
    f.text(900, 190, "全部保留：一格 0.2，平均误差 0.05", 17, RED[0], anchor="end", bold=True)
    note(f, 362, "牺牲一个数，让另外 9,999 个数准 25 倍")
    f.save("ch22_cut")


def ch22_ladder():
    f = Fig(W, 440, "困惑度：越小越好", "GPT-2，12 段维基百科，每段 256 个 token。横轴是对数")
    import math
    rows = [("float32（标准答案）", 54.06, DRAM), ("直接 int8", 102752, RED), ("＋每个特征一个 scale", 318.5, DMA),
            ("＋输出层居中", 70.06, GOLD), ("＋剪掉罕见的数", 53.56, SPM)]
    x0, x1 = 270, 850
    pos = lambda v: x0 + (math.log10(v) - 1) / 4.2 * (x1 - x0)
    for t in (10, 100, 1000, 10000, 100000):
        f.line(pos(t), 92, pos(t), 350)
        f.text(pos(t), 372, f"{t:,}", 14, SOFT)
    for i, (name, v, pal) in enumerate(rows):
        y = 104 + i * 48
        f.text(x0 - 14, y + 23, name, 16, INK, bold=i in (0, 4), anchor="end")
        f.rect(x0, y, pos(v) - x0, 34, pal[0], r=3)
        f.rect(pos(v) + 5, y + 4, 60, 26, "#FFFDF5")
        f.text(pos(v) + 10, y + 23, f"{v:,.0f}" if v > 1000 else f"{v:.1f}", 17, INK, anchor="start", bold=True)
    note(f, 384, "每一步只修一个问题，最后和 float32 几乎一样", 42)
    f.save("ch22_ladder")


for draw in (ch22_giant, ch22_where, ch22_center, ch22_cut, ch22_ladder):
    draw()
