from figlib import *

W = 1000


def note(f, y, text, h=46, size=16):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    rows = text.split("\n")
    for i, row in enumerate(rows):
        f.text(f.w / 2, y + h / 2 + 6 + (i - (len(rows) - 1) / 2) * 25, row, size, INK)


def ch19_overview():
    f = Fig(W, 560, "一个字是怎么写出来的", "CPU 做查表和抽签，芯片做中间所有的矩阵计算")
    f.rect(32, 92, 936, 104, "white", DRAM[0], r=14)
    f.text(56, 122, "CPU", 18, DRAM[0], bold=True, anchor="start")
    f.rect(32, 270, 936, 206, "white", MXU[0], r=14)
    f.text(56, 300, "芯片", 18, MXU[0], bold=True, anchor="start")
    f.box(120, 114, 150, 60, "文字 → 编号", DRAM, 16, sub="R O M → 30 27 25")
    f.arrow([(270, 144), (306, 144)], SOFT)
    f.box(312, 114, 170, 60, "查 embedding 表", DRAM, 16, sub="加上位置")
    f.box(720, 114, 220, 60, "抽下一个字", DRAM, 16, sub="temperature、top-k")
    f.arrow([(397, 174), (397, 230), (148, 230), (148, 320)], DMA[0], 2.8)
    f.text(272, 222, "int8，64 × 96", 15, DMA[0], bold=True)
    for i in range(3):
        x = 80 + i * 220
        f.rect(x, 326, 200, 126, MXU[1], MXU[0], r=10)
        f.text(x + 100, 352, f"第 {i} 层", 16, MXU[0], bold=True)
        f.box(x + 12, 366, 176, 34, "norm → 4 个头 → 加", VPU, 14, bold=False)
        f.box(x + 12, 408, 176, 34, "norm → FFN → 加", VPU, 14, bold=False)
        f.arrow([(x + 200, 389), (x + 218, 389)], SOFT)
    f.box(742, 340, 90, 98, "norm", VPU, 16)
    f.arrow([(832, 389), (848, 389)], SOFT)
    f.box(852, 340, 96, 98, "输出层", MXU, 16, solid=True)
    f.arrow([(900, 340), (900, 180)], DMA[0], 2.8)
    f.text(812, 236, "65 个字的分数", 15, DMA[0], bold=True)
    f.arrow([(720, 134), (640, 134), (640, 100), (195, 100), (195, 112)], SPM[0], 2.2, dash="6 5")
    f.text(600, 162, "接上新的字，再来一次", 15, SPM[0], bold=True)
    note(f, 494, "整个中间都留在芯片上，每个字只和 CPU 交接一次")
    f.save("ch19_overview")


def ch19_views():
    f = Fig(W, 560, "切开与接起来，都不用搬", "两个 token、4 个特征、2 个头。每一格是一个字节，数字是它的地址")
    cols = [VPU, GOLD]
    for k, (title, x) in enumerate([("Q（自己有 8 个字节）", 70), ("接起来的结果（自己有 8 个字节）", 590)]):
        f.text(x + 160, 116, title, 16, INK, bold=True)
        for r in range(2):
            f.text(x - 10, 164 + r * 60, f"t{r}", 15, SOFT, anchor="end", mono=True)
            for c in range(4):
                pal = cols[c // 2]
                f.rect(x + c * 80, 132 + r * 60, 76, 54, pal[1], pal[0], r=6)
                f.text(x + c * 80 + 38, 166 + r * 60, f"+{r * 4 + c}", 18, INK, bold=True, mono=True)
    f.arrow([(400, 186), (574, 186)], SOFT, 2.6)
    f.text(487, 172, "每个头各自计算", 15, SOFT)
    for h, y in ((0, 276), (1, 366)):
        pal = cols[h]
        f.rect(32, y, 936, 78, "white", pal[0], r=12)
        f.text(54, y + 46, f"头 {h}", 19, pal[0], bold=True, anchor="start")
        f.text(120, y + 32, f"从 +{h * 2} 开始读，每行 2 个字节，下一行往后跳 4", 16, INK, anchor="start")
        f.text(120, y + 58, f"结果直接写到 +{h * 2}，每行 2 个字节，下一行往后跳 4", 16, INK, anchor="start")
        f.text(946, y + 46, f"第 0 行 +{h * 2}　第 1 行 +{h * 2 + 4}", 17, pal[0], anchor="end", bold=True)
    note(f, 466, "只要三个数字就能描述一个头：住在谁家、从哪里开始、每行隔多远\n这种「没有自己的内存，只是一个窗口」的张量，叫做 view", 74)
    f.save("ch19_views")


def ch19_transpose():
    f = Fig(W, 640, "12 个转置，怎么一步一步消失？", "只画一层、两个头。真正的模型一层有 4 个头")

    def row(y, title, sub, pal):
        f.rect(32, y, 936, 122, "white", LINE, r=12)
        f.text(52, y + 30, title, 16, pal[0], bold=True, anchor="start")
        f.text(52, y + 54, sub, 14, SOFT, anchor="start")

    def chain(x, y, boxes, end=True):
        for i, (t, p, w) in enumerate(boxes):
            f.box(x, y, w, 36, t, p, 15, solid=p in (RED, MXU))
            x += w
            if i + 1 < len(boxes) or end:
                f.arrow([(x, y + 18), (x + 26, y + 18)], SOFT)
                x += 28
        return x

    y = 92
    row(y, "① 原本", "每个头各转置一次", RED)
    f.box(270, y + 43, 110, 36, "V ＋ b", MXU, 15, solid=True)
    for h in (0, 1):
        f.arrow([(380, y + 61), (404, y + 61), (404, y + 32 + h * 58), (424, y + 32 + h * 58)], SOFT)
        chain(430, y + 14 + h * 58, [(f"切出头 {h}", GOLD, 110), ("转置", RED, 90), (f"头 {h} 混合", SPM, 110)], False)
    y = 226
    row(y, "② 先转置，再切", "两个转置变得一模一样", GOLD)
    f.box(270, y + 43, 110, 36, "V ＋ b", MXU, 15, solid=True)
    for h in (0, 1):
        f.arrow([(380, y + 61), (404, y + 61), (404, y + 32 + h * 58), (424, y + 32 + h * 58)], SOFT)
        chain(430, y + 14 + h * 58, [("转置", RED, 90), (f"切出头 {h}", GOLD, 110), (f"头 {h} 混合", SPM, 110)], False)
    f.text(944, y + 66, "CSE 合并", 16, GOLD[0], bold=True, anchor="end")
    y = 360
    row(y, "③ 把 b 往后移", "V 没有 bias 了", VPU)
    x = chain(270, y + 43, [("V", MXU, 110), ("转置", RED, 90)], False)
    for h in (0, 1):
        f.arrow([(x - 28 + 28, y + 61), (x + 20, y + 61), (x + 20, y + 32 + h * 58), (x + 40, y + 32 + h * 58)], SOFT)
        chain(x + 46, y + 14 + h * 58, [(f"切出头 {h}", GOLD, 110), (f"混合 ＋ b{h}", SPM, 120)], False)
    y = 494
    row(y, "④ 对调输入", "第 17 章的规则", SPM)
    f.box(270, y + 43, 110, 36, "Vᵀ", MXU, 15, solid=True)
    for h in (0, 1):
        f.arrow([(380, y + 61), (404, y + 61), (404, y + 32 + h * 58), (424, y + 32 + h * 58)], SOFT)
        chain(430, y + 14 + h * 58, [(f"切出头 {h}", GOLD, 110), (f"混合 ＋ b{h}", SPM, 120)], False)
    f.text(944, y + 66, "没有转置了", 16, SPM[0], bold=True, anchor="end")
    f.save("ch19_transpose")


def ch19_bias():
    f = Fig(W, 430, "A · (V ＋ b) ＝ A · V ＋ b", "每一行的比例加起来是 1，所以 b 先加、后加都一样")
    for k, (title, pal, vals, calc, last) in enumerate([
            ("先加：每个 token 的 V 都加上 10", RED, ["2 ＋ 10 ＝ 12", "6 ＋ 10 ＝ 16"], "0.25 × 12 ＋ 0.75 × 16", "＝ 3 ＋ 12 ＝ 15"),
            ("后加：混合完再加上 10", SPM, ["2", "6"], "0.25 × 2 ＋ 0.75 × 6 ＋ 10", "＝ 0.5 ＋ 4.5 ＋ 10 ＝ 15")]):
        x = 32 + k * 474
        f.rect(x, 92, 462, 250, "white", pal[0], r=14)
        f.text(x + 231, 124, title, 17, pal[0], bold=True)
        for i, v in enumerate(vals):
            f.box(x + 40, 148 + i * 54, 110, 42, f"{(25, 75)[i]}%", VPU, 17)
            f.text(x + 176, 175 + i * 54, "×", 18, SOFT)
            f.box(x + 200, 148 + i * 54, 222, 42, v, GOLD, 17)
        f.text(x + 231, 288, calc, 18, INK, bold=True)
        f.text(x + 231, 318, last, 18, pal[0], bold=True)
    note(f, 362, "b 总共被加了 25% ＋ 75% ＝ 100%，刚好是完整的一个 b")
    f.save("ch19_bias")


for draw in (ch19_overview, ch19_views, ch19_transpose, ch19_bias):
    draw()
