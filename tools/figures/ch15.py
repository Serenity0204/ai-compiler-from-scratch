import math

from figlib import *

W = 1000


def note(f, y, text, h=46, size=16):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    rows = text.split("\n")
    for i, row in enumerate(rows):
        f.text(f.w / 2, y + h / 2 + 6 + (i - (len(rows) - 1) / 2) * 25, row, size, INK)


def vector(f, x, y, values, pal, cell=52, h=34, size=14, solid=False):
    for i, v in enumerate(values):
        f.rect(x + i * cell, y, cell, h, pal[0] if solid else pal[1], "white", r=3, sw=2)
        f.text(x + (i + 0.5) * cell, y + h / 2 + 5, v, size, "white" if solid else INK, mono=True)


def ch15_next_word():
    f = Fig(W, 520, "GPT 只会做一件事：猜下一个词", "猜完，把它接到后面，再猜下一个。下面是本章模型的真实输出")
    steps = [("今天 天气 很", [("好", 59.0), ("热", 20.9), ("冷", 19.5)], "好"),
             ("今天 下雨 ， 天气 很", [("冷", 99.7), ("好", 0.1), ("热", 0.0)], "冷")]
    for i, (text, bars, pick) in enumerate(steps):
        y = 100 + i * 172
        f.rect(32, y, 936, 152, "white", LINE, r=12)
        words = text.split()
        x = 56
        for w in words:
            width = 26 + 19 * len(w)
            f.box(x, y + 54, width, 44, w, VPU, 18)
            x += width + 7
        f.arrow([(x + 4, y + 76), (424, y + 76)], SOFT)
        f.box(430, y + 44, 96, 64, "GPT", MXU, 20, solid=True)
        f.arrow([(526, y + 76), (566, y + 76)], SOFT)
        for j, (w, p) in enumerate(bars):
            by = y + 22 + j * 38
            f.text(590, by + 21, w, 18, INK, bold=j == 0)
            f.rect(612, by + 4, max(2, 1.7 * p), 24, GOLD[0] if j == 0 else LINE, r=3)
            f.text(622 + 1.7 * p, by + 22, f"{p}%", 15, GOLD[0] if j == 0 else SOFT, anchor="start", bold=j == 0)
        f.box(872, y + 54, 62, 44, pick, GOLD, 20, solid=True)
        f.text(903, y + 38, "选中", 15, GOLD[0])
    note(f, 452, "两句话的最后一个词都是「很」。答案不同，是因为 GPT 会回头看前面写了什么")
    f.save("ch15_next_word")


def ch15_map():
    f = Fig(W, 960, "GPT 的完整地图", "从下往上看。每一层的形状都写在右边，T 是词的数量")
    cx, w = 410, 330
    x = cx - w / 2

    def layer(y, label, sub, pal, shape, h=54, solid=False):
        f.box(x, y, w, h, label, pal, 17, sub=sub, solid=solid)
        if shape:
            f.text(730, y + h / 2 + 6, shape, 16, SOFT, anchor="start", mono=True)

    f.text(730, 112, "形状（本章 / GPT-2）", 15, INK, anchor="start", bold=True)
    layer(132, "Softmax", "分数 → 概率", GOLD, "16 / 50257")
    layer(212, "输出层", "和词汇表里的每个词比对", GOLD, "16 / 50257")
    layer(292, "LayerNorm", "把数字整理到固定范围", DRAM, "T×8 / T×768")
    # the block
    f.rect(150, 376, 540, 372, "#FBFAFF", MXU[0], r=16, dash="7 5")
    f.text(170, 404, "一个 Block", 17, MXU[0], anchor="start", bold=True)
    f.text(170, 428, "重复 2 次 / 12 次", 14, SOFT, anchor="start")
    plus = [(cx, 410), (cx, 574)]
    for px, py in plus:
        f.circle(px, py, 15, "white", INK, 2)
        f.text(px, py + 7, "+", 22, INK, bold=True)
    layer(446, "FFN", "每个词自己思考", MXU, "T×8 / T×768", h=50, solid=True)
    layer(510, "LayerNorm", None, DRAM, None, h=34)
    layer(608, "Attention", "词和词交换信息", SPM, "T×8 / T×768", h=50, solid=True)
    layer(674, "LayerNorm", None, DRAM, None, h=34)
    layer(784, "Embedding ＋ 位置", "编号 → 向量", VPU, "T×8 / T×768")
    layer(868, "Tokenizer", "文字 → 编号", VPU, "T")
    up = lambda a, b: f.arrow([(cx, a), (cx, b)], SOFT)
    up(868, 842); up(784, 712); up(674, 661); up(608, 592); up(559, 547); up(510, 499); up(446, 428); up(395, 350); up(292, 270); up(212, 190)
    f.arrow([(cx, 735), (620, 735), (620, 574), (430, 574)], RED[0], 2.6)
    f.arrow([(cx, 554), (620, 554), (620, 410), (430, 410)], RED[0], 2.6)
    f.text(632, 650, "残差", 15, RED[0], anchor="start", bold=True)
    f.text(632, 490, "残差", 15, RED[0], anchor="start", bold=True)
    f.save("ch15_map")


def ch15_embedding():
    f = Fig(W, 500, "Embedding：查表，把编号换成向量", "以「下雨」为例，它的编号是 7，在句子里排第 1 个（从 0 开始数）")
    f.box(44, 206, 110, 56, "下雨", VPU, 22, solid=True)
    f.arrow([(154, 234), (206, 234)], SOFT)
    f.box(212, 206, 84, 56, "7", VPU, 22, mono=True)
    f.text(254, 192, "编号", 15, SOFT)
    f.text(556, 108, "词向量表：每个词一行", 16, GOLD[0], bold=True)
    text = open(os.path.join(STEPS, "..", "models", "tiny_gpt.txt"), encoding="utf-8").read().split("\n")
    words = text[0].split()[2:]
    table = [[float(v) for v in line.split()] for line in text[3:19]]
    pos = [[float(v) for v in line.split()] for line in text[20:32]]
    for i, r in enumerate(range(5, 10)):
        y = 126 + i * 40
        hot = r == 7
        f.text(446, y + 24, f"{words[r]}  {r}", 15, INK if hot else SOFT, anchor="end", bold=hot)
        vector(f, 456, y, [f"{v:.2f}" for v in table[r][:4]] + ["…"], GOLD, 62, 36, 14, solid=hot)
    f.arrow([(296, 234), (352, 234)], GOLD[0], 2.6)
    f.text(870, 170, "加上位置向量", 16, SPM[0], bold=True)
    f.arrow([(766, 224), (812, 224)], GOLD[0], 2.6)
    f.box(818, 196, 140, 56, "＋ 位置 1", SPM, 17)
    f.rect(32, 346, 936, 72, "white", LINE, r=10)
    a, b = table[7][:4], pos[1][:4]
    f.text(56, 388, "词 ＋ 位置 ＝", 16, INK, anchor="start", bold=True)
    vector(f, 170, 364, [f"{v:.2f}" for v in a], GOLD, 58)
    f.text(420, 388, "＋", 18, SOFT)
    vector(f, 440, 364, [f"{v:.2f}" for v in b], SPM, 58)
    f.text(690, 388, "＝", 18, SOFT)
    vector(f, 710, 364, [f"{p + q:.2f}" for p, q in zip(a, b)], VPU, 58)
    note(f, 436, "表里的数字都是训练出来的。每个向量其实有 8 个数字，图里只画前 4 个")
    f.save("ch15_embedding")


def ch15_mix():
    f = Fig(W, 560, "Attention 横着看，FFN 竖着想", "一个 Block 里，只有 Attention 会让词和词交换信息")
    words = ["今天", "下雨", "，", "天气", "很"]
    share = [4, 80, 4, 11, 2]  # block 0, head 1, printed by the demo
    f.rect(32, 92, 936, 206, "white", SPM[0], r=14)
    f.text(56, 122, "Attention：「很」在看谁？", 17, SPM[0], anchor="start", bold=True)
    for i, (w, p) in enumerate(zip(words, share)):
        x = 90 + i * 172
        f.box(x, 228, 110, 48, w, VPU, 18, solid=i == 4)
        if i < 4:
            f.raw(f'<path d="M{x + 55} 222 C {x + 55} {160 + i * 10}, 833 {150 + i * 10}, 833 222" fill="none" '
                  f'stroke="{SPM[0]}" stroke-width="{1 + p / 9:.1f}" opacity="{0.25 + 0.75 * p / 80:.2f}"/>')
            f.text(x + 55, 206 if i != 1 else 200, f"{p}%", 17 if i == 1 else 15, SPM[0] if i == 1 else SOFT, bold=i == 1)
    f.text(912, 210, "自己 2%", 14, SOFT)
    f.rect(32, 312, 936, 172, "white", MXU[0], r=14)
    f.text(56, 342, "FFN：每个词各想各的，用的是同一组权重", 17, MXU[0], anchor="start", bold=True)
    for i, w in enumerate(words):
        x = 90 + i * 172
        f.box(x, 362, 110, 40, w, VPU, 17, solid=i == 4)
        f.arrow([(x + 55, 402), (x + 55, 424)], SOFT)
        f.box(x, 430, 110, 40, "FFN", MXU, 16, solid=True)
    note(f, 498, "可以这样理解：「很」先靠 Attention 知道今天下雨，再靠 FFN 想到「下雨就会冷」")
    f.save("ch15_mix")


def curve(f, fn, x0, y0, sx, sy, lo, hi, color, sw=3, dash=None):
    points = []
    v = lo
    while v <= hi + 1e-9:
        points.append(f"{x0 + v * sx:.1f} {y0 - fn(v) * sy:.1f}")
        v += 0.05
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    f.raw(f'<path d="M{" L".join(points)}" fill="none" stroke="{color}" stroke-width="{sw}"{extra}/>')


def ch15_ffn():
    f = Fig(W, 470, "FFN：变宽，弯一下，再变回来", "左边是手算的例子，右边是「弯一下」用的 GELU")
    f.text(100, 116, "输入", 15, SOFT)
    f.text(272, 116, "变宽", 15, SOFT)
    f.text(420, 116, "GELU", 15, SOFT)
    f.text(560, 116, "变回来", 15, SOFT)
    for i, v in enumerate(["1", "2"]):
        f.box(66, 172 + i * 72, 68, 46, v, VPU, 18, mono=True)
    for i, (a, b) in enumerate([("1", "0.84"), ("2", "1.95"), ("-1", "-0.16")]):
        y = 136 + i * 72
        f.box(238, y, 68, 46, a, MXU, 18, mono=True)
        f.box(384, y, 76, 46, b, GOLD, 18, mono=True)
        f.arrow([(306, y + 23), (378, y + 23)], GOLD[0])
    for i in range(2):
        for j in range(3):
            f.line(134, 195 + i * 72, 236, 159 + j * 72, MXU[0], 1.4)
            f.line(460, 159 + j * 72, 524, 195 + i * 72, MXU[0], 1.4)
    for i, v in enumerate(["2.80", "1.80"]):
        f.box(526, 172 + i * 72, 72, 46, v, SPM, 18, mono=True)
    f.text(330, 380, "真正的模型会变宽 4 倍：8 → 32 → 8", 15, SOFT)
    x0, y0, s = 800, 280, 52
    f.line(640, y0, 966, y0, LINE, 1.5)
    f.line(x0, 120, x0, 330, LINE, 1.5)
    for v in (-3, -2, -1, 1, 2, 3):
        f.text(x0 + v * s, y0 + 22, v, 13, SOFT)
    curve(f, lambda v: max(v, 0.0), x0, y0, s, s, -3, 3, DRAM[0], 2.4, "6 5")
    curve(f, lambda v: v * 0.5 * (1 + math.erf(v / math.sqrt(2))), x0, y0, s, s, -3, 3, GOLD[0], 3.4)
    f.text(690, 150, "GELU", 16, GOLD[0], bold=True)
    f.line(716, 145, 746, 145, GOLD[0], 3.4)
    f.text(690, 178, "ReLU", 16, DRAM[0], bold=True)
    f.line(716, 173, 746, 173, DRAM[0], 2.4, "6 5")
    f.text(x0, 356, "转角处是圆滑的，-1 会变成 -0.16 而不是 0", 15, INK)
    note(f, 404, "如果没有中间「弯一下」，两层矩阵乘法可以合并成一层，多做的就白费了")
    f.save("ch15_ffn")


def ch15_residual():
    f = Fig(W, 480, "两个让模型能叠很深的零件", "残差：保留原来的内容。LayerNorm：把数字整理到固定的范围")
    f.rect(32, 92, 456, 300, "white", RED[0], r=14)
    f.text(260, 122, "残差：答案 ＝ 原来的 ＋ 新学到的", 17, RED[0], bold=True)
    f.box(60, 226, 104, 52, "[1, 5]", VPU, 18, mono=True)
    f.text(112, 214, "原来的", 15, SOFT)
    f.arrow([(164, 252), (206, 252)], SOFT)
    f.box(212, 222, 104, 60, "某一层", MXU, 16, sub="[0.2, -1]", solid=True)
    f.arrow([(316, 252), (356, 252)], SOFT)
    f.circle(374, 252, 16, "white", INK, 2)
    f.text(374, 259, "+", 22, INK, bold=True)
    f.arrow([(182, 252), (182, 170), (374, 170), (374, 230)], RED[0], 2.8)
    f.text(278, 160, "原封不动地走捷径", 15, RED[0], bold=True)
    f.text(436, 238, "[1.2, 4]", 17, INK, bold=True, mono=True)
    f.arrow([(390, 252), (468, 252)], SOFT)
    f.lines(260, 330, ["就算这一层什么都没学到（输出 0），", "原来的内容也不会丢"], 15, 25, color=INK)
    f.rect(512, 92, 456, 300, "white", DRAM[0], r=14)
    f.text(740, 122, "LayerNorm：平均变 0，大小变 1", 17, DRAM[0], bold=True)
    for i, (a, scale) in enumerate([([1, 1, 3, 3], 1), ([100, 100, 300, 300], 100)]):
        y = 158 + i * 84
        vector(f, 536, y, a, VPU, 46, 40, 14)
        f.arrow([(724, y + 20), (756, y + 20)], SOFT)
        vector(f, 764, y, [-1, -1, 1, 1], SPM, 46, 40, 15)
        f.text(628, y + 62, f"平均 {2 * scale}，离平均 {scale}", 15, SOFT)
    f.text(740, 352, "放大 100 倍，结果还是一样", 15, INK)
    note(f, 410, "几十层叠起来，数字很容易越滚越大。有了 LayerNorm，每一层收到的数字都差不多大")
    f.save("ch15_residual")


def ch15_sampling():
    f = Fig(W, 500, "Temperature：要保守，还是要大胆？", "三个词的分数是 2、1、0。同样的分数，除以不同的温度，再做 softmax")
    data = [("温度 0.5", "分数差距变大，更保守", [87, 12, 2]), ("温度 1", "照原来的分数", [67, 24, 9]), ("温度 2", "差距变小，更大胆", [51, 31, 19])]
    for i, (title, sub, bars) in enumerate(data):
        x = 32 + i * 318
        f.rect(x, 92, 300, 300, "white", LINE, r=14)
        f.text(x + 150, 124, title, 19, GOLD[0], bold=True)
        f.text(x + 150, 150, sub, 15, SOFT)
        for j, p in enumerate(bars):
            bx = x + 42 + j * 78
            f.rect(bx, 350 - p * 1.8, 60, p * 1.8, GOLD[0] if j == 0 else "#D9B95B" if j == 1 else "#EBDCA8", r=4)
            f.text(bx + 30, 340 - p * 1.8, f"{p}%", 16, INK, bold=True)
            f.text(bx + 30, 376, f"词 {'ABC'[j]}", 15, SOFT)
    note(f, 412, "Top-k：只留下概率最高的 k 个词来抽签，避免偶尔抽到很离谱的词\n温度是 0 的时候不抽签，永远选第一名", 72)
    f.save("ch15_sampling")


def ch15_family():
    f = Fig(W, 560, "三个家族，差别在「谁看得到谁」", "深色表示看得到。每一行是一个词，每一列是被看的词")

    def table(x, y, rows, cols, seen, pal, cell=38):
        for r in range(rows):
            for c in range(cols):
                f.rect(x + c * cell, y + r * cell, cell, cell, pal[0] if seen(r, c) else "#E5E9EF", "white", r=4, sw=3)

    cards = [("只有编码器", "BERT", SPM, "每个词都看得到前后", "适合：分类、搜索"),
             ("编码器＋解码器", "T5、最早的 Transformer", VPU, "左边读原文，右边写译文", "适合：翻译、摘要"),
             ("只有解码器", "GPT、LLaMA", MXU, "只看得到自己和前面", "适合：生成文字")]
    for i, (title, names, pal, how, use) in enumerate(cards):
        x = 32 + i * 318
        f.rect(x, 92, 300, 380, "white", pal[0], r=14, sw=2.6 if i == 2 else 1.6)
        f.text(x + 150, 126, title, 19, pal[0], bold=True)
        f.text(x + 150, 152, names, 15, SOFT)
        f.text(x + 150, 418, how, 16, INK, bold=True)
        f.text(x + 150, 446, use, 15, SOFT)
    table(87, 190, 5, 5, lambda r, c: True, SPM)
    table(364, 218, 4, 4, lambda r, c: True, SPM, 30)
    table(500, 218, 4, 4, lambda r, c: c <= r, VPU, 30)
    f.text(424, 206, "原文", 15, SPM[0])
    f.text(560, 206, "译文", 15, VPU[0])
    f.arrow([(424, 342), (424, 370), (560, 370), (560, 344)], SOFT)
    f.text(492, 392, "译文也会去看原文", 14, SOFT)
    table(723, 190, 5, 5, lambda r, c: c <= r, MXU)
    note(f, 490, "GPT 一次写一个词，后面的词还不存在，所以右上角必须遮住。我们要编译的是这一种")
    f.save("ch15_family")


def ch15_parameters():
    f = Fig(W, 400, "GPT-2 的 1.24 亿个参数在哪里？", "124,439,808 个，和官方的数字一个不差")
    parts = [("词向量表", 38597376, GOLD), ("Attention", 28348416, SPM), ("FFN", 56669184, MXU)]
    total = 124439808
    x = 40
    for name, n, pal in parts:
        w = 912 * n / total
        f.rect(x, 104, w - 3, 86, pal[0], r=6)
        f.text(x + w / 2, 142, name, 18, "white", bold=True)
        f.text(x + w / 2, 170, f"{100 * n / total:.1f}%", 18, "white")
        f.text(x + w / 2, 218, f"{n:,}", 15, INK, mono=True)
        x += w
    f.rect(x, 104, 8, 86, DRAM[0], r=2)
    f.text(960, 244, "右边细线：位置 786,432 ＋ LayerNorm 38,400，不到 1%", 15, SOFT, anchor="end")
    f.rect(40, 264, 920, 58, "white", LINE, r=10)
    f.text(500, 299, "FFN 一层 ＝ 768×3072 ＋ 3072 ＋ 3072×768 ＋ 768 ＝ 4,722,432，共 12 层", 17, INK)
    note(f, 336, "几乎全部都是矩阵。所以会算矩阵乘法的芯片，就能承担 GPT 绝大部分的工作")
    f.save("ch15_parameters")


for figure in (ch15_next_word, ch15_map, ch15_embedding, ch15_mix, ch15_ffn, ch15_residual, ch15_sampling, ch15_family,
               ch15_parameters):
    figure()
