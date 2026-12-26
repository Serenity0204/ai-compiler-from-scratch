from figlib import *

W = 1000


def note(f, y, text, h=46, size=16):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    rows = text.split("\n")
    for i, row in enumerate(rows):
        f.text(f.w / 2, y + h / 2 + 6 + (i - (len(rows) - 1) / 2) * 25, row, size, INK)


def ch25_pe():
    f = Fig(W, 500, "一个 PE：一个乘法器、一个加法器、两个权重", "PE = processing element，阵列里的一格")
    f.rect(270, 110, 460, 290, "white", MXU[0], r=16, sw=2.4)
    f.box(286, 150, 170, 58, "等待的权重", GOLD, 16, sub="waiting：下一组")
    f.box(286, 262, 170, 58, "使用的权重", GOLD, 16, sub="working：现在是 5", solid=True)
    f.arrow([(371, 210), (371, 258)], GOLD[0]); f.text(384, 240, "换班", 14, GOLD[0], anchor="start")
    f.box(540, 150, 80, 58, "×", MXU, 26, solid=True)
    f.box(540, 292, 80, 58, "＋", MXU, 26, solid=True)
    f.arrow([(458, 291), (474, 291), (474, 192), (536, 192)], GOLD[0])
    f.arrow([(580, 210), (580, 288)], MXU[0]); f.text(566, 254, "3 × 5 = 15", 15, MXU[0], anchor="end", mono=True)
    f.arrow([(110, 132), (522, 132), (522, 166), (536, 166)], SPM[0], 2.6)
    f.arrow([(522, 132), (880, 132)], SPM[0], 2.6)
    f.box(40, 106, 100, 52, "x = 3", SPM, 17, mono=True, solid=True)
    f.text(90, 180, "从左边邻居来", 14, SOFT)
    f.box(860, 106, 100, 52, "x = 3", SPM, 17, mono=True)
    f.text(910, 180, "下个周期，给右边", 14, SOFT)
    f.arrow([(680, 84), (680, 321), (624, 321)], VPU[0], 2.6)
    f.text(694, 98, "上面来的总和：10", 15, VPU[0], anchor="start", bold=True)
    f.arrow([(580, 352), (580, 424)], VPU[0], 2.6)
    f.text(594, 424, "10 ＋ 15 = 25，下个周期给下面", 15, VPU[0], anchor="start", bold=True)
    note(f, 440, "每个 PE 只和邻居说话。线很短，所以时钟可以很快")
    f.save("ch25_pe")


def ch25_hand():
    f = Fig(W, 700, "2×2 的阵列，亲手走一遍", "权重 [[5, 7], [6, 8]]，输入 [1, 2] 和 [3, 4]。第 1 行的输入晚一个周期进来")
    weights = [[5, 7], [6, 8]]
    x = [[["1", ""], ["", ""]], [["3", "1"], ["2", ""]], [["", "3"], ["4", "2"]], [["", ""], ["", "4"]], [["", ""], ["", ""]]]
    # What every PE sends down at the end of the cycle.
    s = [[["5", ""], ["", ""]], [["15", "7"], ["5+12", ""]], [["", "21"], ["15+24", "7+16"]], [["", ""], ["", "21+32"]], [["", ""], ["", ""]]]
    outs = [("", ""), ("", ""), ("17", ""), ("39", "23"), ("", "53")]
    cell, gap = 118, 16
    for t in range(5):
        ox = 40 + (t % 3) * 318
        oy = 92 + (t // 3) * 268
        f.rect(ox - 8, oy, 304, 254, "white", LINE, r=14)
        f.text(ox + 6, oy + 27, f"周期 {t}", 17, INK, anchor="start", bold=True)
        for r in range(2):
            for c in range(2):
                bx, by = ox + 14 + c * (cell + gap), oy + 40 + r * 82
                on = x[t][r][c] != ""
                f.rect(bx, by, cell, 68, MXU[1] if on else "#F8FAFC", MXU[0] if on else LINE, r=10)
                f.text(bx + 10, by + 22, f"权重 {weights[r][c]}", 13, SOFT, anchor="start")
                if on:
                    f.rect(bx + cell - 38, by + 6, 32, 24, SPM[0], r=5)
                    f.text(bx + cell - 22, by + 24, x[t][r][c], 16, "white", bold=True, mono=True)
                    f.text(bx + cell / 2, by + 54, s[t][r][c], 18, MXU[0], bold=True, mono=True)
        for c in range(2):
            if outs[t][c]:
                f.box(ox + 34 + c * (cell + gap), oy + 208, 78, 34, outs[t][c], VPU, 18, solid=True, mono=True)
    ox, oy = 676, 360
    f.rect(ox - 8, oy, 304, 254, "#F1F5F9", r=14)
    f.lines(ox + 10, oy + 38, ["绿色：现在进来的 x", "紫色：这一格算出来、往下送的总和", "蓝色：从最下面出来的答案"], 15, 28, anchor="start")
    f.text(ox + 10, oy + 142, "[1, 2] → [17, 23]", 17, INK, anchor="start", bold=True, mono=True)
    f.text(ox + 10, oy + 172, "[3, 4] → [39, 53]", 17, INK, anchor="start", bold=True, mono=True)
    f.text(ox + 10, oy + 212, "答案也是斜斜地出来：", 15, SOFT, anchor="start")
    f.text(ox + 10, oy + 236, "第 1 列比第 0 列晚一个周期", 15, SOFT, anchor="start")
    note(f, 636, "以周期 1、左下角那一格为例：上面送来 5，自己算 2 × 6 = 12，往下送 17")
    f.save("ch25_hand")


def ch25_skew():
    f = Fig(W, 590, "阶梯：让每个数字刚好在对的时间相遇", "外面看到的是整齐的向量，斜的部分由阵列边缘的寄存器自动完成")
    n, cell = 4, 62
    ax, ay = 400, 130
    for r in range(n):
        for c in range(n):
            f.rect(ax + c * cell, ay + r * cell, cell - 6, cell - 6, MXU[1], MXU[0], r=8)
            f.text(ax + c * cell + 28, ay + r * cell + 34, f"{r + c}", 18, MXU[0], bold=True, mono=True)
        for k in range(r):
            f.rect(ax - 44 - k * 34, ay + r * cell + 14, 28, 28, GOLD[1], GOLD[0], r=5)
        f.arrow([(ax - 14, ay + r * cell + 28), (ax - 3, ay + r * cell + 28)], SPM[0], 2)
        f.box(156, ay + r * cell + 6, 70, 44, f"x[{r}]", SPM, 16, mono=True, solid=True)
        end = ax - 48 - (r - 1) * 34 if r else ax - 6
        f.line(228, ay + r * cell + 28, end if r else ax - 14, ay + r * cell + 28, SPM[0], 2)
    for c in range(n):
        for k in range(n - 1 - c):
            f.rect(ax + c * cell + 14, ay + n * cell + 6 + k * 32, 28, 26, GOLD[1], GOLD[0], r=5)
        f.text(ax + c * cell + 28, ay + n * cell + 124, f"out[{c}]", 14, VPU[0], bold=True, mono=True)
    f.text(191, 118, "同时进来", 15, SPM[0], bold=True)
    f.lines(690, 156, ["格子里的数字：", "第一个向量的 x", "第几个周期走到这里", "", "黄色小方块：", "一个寄存器，慢一个周期"], 16, 27, anchor="start")
    f.lines(690, 340, ["左边：第 r 行等 r 个周期", "下面：先算完的列等最后一列", "所以答案又同时出去"], 16, 27, anchor="start", color=SOFT)
    note(f, 526, "4×4：4 + 4 − 1 = 7 个周期后出来。16×16：16 + 16 − 1 = 31 个周期")
    f.save("ch25_skew")


def ch25_weights():
    f = Fig(W, 520, "一边算，一边换权重", "每个 PE 有两个权重：正在用的，和正在等的")
    x0, step = 150, 3.05
    f.text(x0 - 16, 142, "换权重", 16, INK, anchor="end", bold=True)
    f.text(x0 - 16, 212, "送向量", 16, INK, anchor="end", bold=True)
    names, pals = ["A", "B", "C", "D"], [MXU, VPU, SPM, DMA]
    for i, (n, pal) in enumerate(zip(names, pals)):
        start = 0 if i == 0 else 16 + (i - 1) * 64
        f.box(x0 + start * step, 112, 16 * step - 2, 48, n, pal, 16)
        if i < 3 or True:
            s = 16 + i * 64
            w = 64 if i < 3 else 60
            f.box(x0 + s * step, 182, w * step - 2, 48, f"用 {n} 组算 64 个向量", pal, 15, solid=True)
    for t in (0, 16, 80, 144, 208):
        f.line(x0 + t * step, 104, x0 + t * step, 246, LINE, 1.4, "4 4")
        f.text(x0 + t * step, 264, t, 14, SOFT)
    f.text(x0 + 268 * step, 264, "周期", 14, SOFT)
    f.text(32, 312, "权重怎么知道自己要住哪一格？带着门牌号码，每走一格就减 1，减到 0 就到家了", 17, INK, anchor="start", bold=True)
    for c in range(4):
        x = 230 + c * 160
        f.rect(x, 334, 108, 88, GOLD[1] if c == 2 else "#F8FAFC", GOLD[0] if c == 2 else LINE, r=10)
        f.text(x + 54, 360, f"第 {c} 列", 14, SOFT)
        f.text(x + 54, 394, ["还有 2 格", "还有 1 格", "0：住下！", ""][c], 16, GOLD[0] if c == 2 else INK, bold=c == 2)
    f.box(56, 354, 110, 48, "权重 → 2", GOLD, 16, solid=True)
    for c in range(3):
        f.arrow([(170 if c == 0 else 340 + (c - 1) * 160, 378), (226 + c * 160, 378)], GOLD[0])
    note(f, 448, "B 组进来的时候，A 组还在算。换班的那一刻一个周期都不浪费")
    f.save("ch25_weights")


def ch25_use():
    f = Fig(W, 460, "同一组权重，要用几次才划算？", "16×16 的阵列，20 组随机权重，Verilator 量到的利用率")
    data = [(1, 5.7, "全连接层：每个权重只用一次"), (4, 22.5, ""), (16, 87.2, "换权重的时间刚好藏起来"), (64, 96.5, ""), (196, 98.8, "14×14 的卷积输出")]
    x0, scale = 250, 5.0
    for i, (n, use, why) in enumerate(data):
        y = 100 + i * 56
        f.text(x0 - 16, y + 26, f"每组 {n} 个向量", 16, INK, anchor="end", bold=True)
        f.rect(x0, y, 100 * scale, 40, "#F1F5F9", r=6)
        f.rect(x0, y, use * scale, 40, RED[0] if use < 50 else MXU[0], r=6)
        f.text(x0 + 100 * scale + 16, y + 26, f"{use}%", 18, INK, anchor="start", bold=True)
        if why:
            inside = use > 60
            f.text(x0 + (14 if inside else use * scale + 14), y + 26, why, 14, "white" if inside else SOFT, anchor="start")
    note(f, 392, "一组权重至少要用 16 个向量，阵列才不会等权重")
    f.save("ch25_use")


for draw in (ch25_pe, ch25_hand, ch25_skew, ch25_weights, ch25_use):
    draw()
