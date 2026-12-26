from figlib import *


def note(f, y, text, h=46, size=15):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    f.text(f.w / 2, y + h / 2 + 5, text, size, INK)


def ch15_lookup():
    f = Fig(1200, 560, "Attention 就是查字典", "读到 D? 的时候：拿着「我想找 D」，去和前面每个 token 的「我是谁」比对")
    tokens = [("A3", "A", 0, 3), ("D7", "D", 99, 7), ("B?", "B?", 0, "?"), ("B1", "B", 0, 1)]
    f.box(60, 270, 170, 84, "Query", VPU, 20, sub="我想找 D", solid=True)
    f.text(145, 246, "D?", 22, VPU[0], bold=True, mono=True)
    for i, (name, key, w, v) in enumerate(tokens):
        x = 330 + i * 160
        hit = w > 50
        f.text(x + 60, 122, name, 22, INK, bold=True, mono=True)
        f.box(x, 140, 120, 60, "Key", SPM if hit else DRAM, 15, sub=f"我是 {key}", solid=hit)
        f.rect(x + 20, 330 - w * 0.9, 80, max(3, w * 0.9), GOLD[0] if hit else LINE, r=3)
        f.text(x + 60, 354, f"{w}%", 17, GOLD[0] if hit else SOFT, bold=hit)
        f.box(x, 380, 120, 60, "Value", MXU if hit else DRAM, 15, sub=f"内容：{v}", solid=hit)
    f.arrow([(230, 296), (285, 296), (285, 170), (322, 170)], VPU[0], 2.4)
    f.text(272, 112, "比对", 14, VPU[0], bold=True)
    f.text(285, 390, "取出内容，", 14, MXU[0], anchor="middle")
    f.text(285, 410, "照比例相加", 14, MXU[0], anchor="middle")
    f.arrow([(950, 410), (1020, 410), (1020, 340)], MXU[0], 2.4)
    f.circle(1070, 290, 46, MXU[0])
    f.text(1070, 304, "7", 40, "white", bold=True)
    f.text(1070, 226, "答案", 16, MXU[0], bold=True)
    note(f, 476, "比对得到分数，softmax 把分数变成比例（加起来 100%），再用这个比例把 Value 混合起来。比例是编译后模型的真实输出，剩下的 1% 在 D? 自己身上")
    f.save("ch15_lookup")


def grid(f, x, y, rows, cols, cell, pal, label=None, values=None, hot=None):
    for r in range(rows):
        for c in range(cols):
            on = hot and hot(r, c)
            f.rect(x + c * cell, y + r * cell, cell, cell, pal[0] if on else pal[1], "white", r=3, sw=2)
            if values:
                f.text(x + (c + 0.5) * cell, y + (r + 0.5) * cell + 6, values[r][c], 16, "white" if on else INK, mono=True)
    if label:
        f.text(x + cols * cell / 2, y - 14, label, 15, pal[0], bold=True)


def ch15_matmul():
    f = Fig(1200, 600, "同一条 Conv 指令，三种用法", "MXU 只会做一件事：左边的一行，乘上右边的一行，加起来")
    grid(f, 90, 150, 2, 3, 48, VPU, "a", [[1, 2, 3], [4, 5, 6]], lambda r, c: r == 1)
    f.text(265, 206, "×", 26, SOFT)
    grid(f, 300, 150, 2, 3, 48, GOLD, "b", [[1, 0, 1], [0, 1, 0]], lambda r, c: r == 0)
    f.text(475, 206, "→", 26, SOFT)
    grid(f, 510, 150, 2, 2, 48, SPM, "结果", [[4, 2], [10, 5]], lambda r, c: r == 1 and c == 0)
    f.text(860, 168, "结果[1][0] = a 的第 1 行 · b 的第 0 行", 16, INK, bold=True)
    f.text(860, 200, "4×1 + 5×0 + 6×1 = 10", 20, SPM[0], bold=True, mono=True)
    f.text(860, 232, "数学上写成 a · bᵀ", 15, SOFT)
    rows = [("全连接层", "x：每个 token 的特征", "W：训练好的权重", "新的特征", "b 是常量，编译时就知道"),
            ("比对分数", "Q：我想找什么", "K：我是谁", "分数 [T, T]", "两边都是刚算出来的"),
            ("取出内容", "比例（softmax 之后）", "Vᵀ：转置过的内容", "混合后的特征", "两边都是刚算出来的")]
    xs = [40, 190, 470, 740, 930]
    for x, t, c in zip(xs, ["用在哪里", "a（当作输入）", "b（放在权重的位置）", "结果", "差别"], [INK, VPU[0], GOLD[0], SPM[0], SOFT]):
        f.text(x + 8, 312, t, 14, c, anchor="start", bold=True)
    for i, row in enumerate(rows):
        y = 328 + i * 62
        f.rect(32, y, 1136, 52, "white", LINE, r=8)
        for x, t, c, b in zip(xs, row, [INK, VPU[0], GOLD[0], SPM[0], SOFT], [True, False, False, False, False]):
            f.text(x + 8, y + 32, t, 15, c, anchor="start", bold=b)
    note(f, 530, "硬件不知道「权重」是从哪里来的。它只是从片上内存的某个地址开始读，所以放 K 进去也一样能算")
    f.save("ch15_matmul")


def ch15_transpose():
    f = Fig(1200, 500, "不搬数据的转置", "取出内容时需要 Vᵀ。V 本身是 x · Wᵀ，所以把两个输入对调，直接就算出 Vᵀ")

    def panel(x, title, pal):
        f.rect(x, 92, 556, 326, "white", pal[0], r=14)
        f.text(x + 278, 124, title, 17, pal[0], bold=True)

    panel(32, "照字面做：先算 V，再转置", RED)
    f.box(62, 176, 130, 56, "MatMul(x, W)", MXU, 14, solid=True)
    f.arrow([(192, 204), (232, 204)], SOFT)
    f.box(240, 176, 90, 56, "V", GOLD, 16, sub="一行一个 token")
    f.arrow([(330, 204), (370, 204)], SOFT)
    f.box(378, 176, 92, 56, "Transpose", DMA, 14, solid=True)
    f.arrow([(470, 204), (506, 204)], SOFT)
    f.box(512, 176, 56, 56, "Vᵀ", SPM, 16)
    f.text(310, 284, "一次只能搬 1 个字节，共 32 × 32 = 1,024 次", 15, INK)
    f.text(310, 322, "1,056 个周期", 26, RED[0], bold=True)
    f.text(310, 356, "而且整个程序目前只要 4,865 个周期", 14, SOFT)
    panel(612, "编译时改写：把输入对调", SPM)
    f.box(692, 176, 150, 56, "MatMul(W, x)", MXU, 14, solid=True)
    f.arrow([(842, 204), (962, 204)], SOFT)
    f.box(970, 176, 100, 56, "Vᵀ", SPM, 16, sub="一行一个特征")
    f.text(890, 284, "(a · bᵀ)ᵀ = b · aᵀ", 22, INK, bold=True, mono=True)
    f.text(890, 322, "0 个额外的周期", 26, SPM[0], bold=True)
    f.text(890, 356, "同样多的乘法，只是输出的方向不同", 14, SOFT)
    note(f, 434, "这是第 04 章「消除 Transpose」的延伸：最好的搬运，是不用搬")
    f.save("ch15_transpose")


def ch15_softmax():
    f = Fig(1200, 610, "只用整数的 softmax", "四个 token，第 4 个是未来，所以被遮住。scale = 0.05")
    heads = ["分数（int8）", "① 和最大值的差", "② 查表：exp", "③ 乘上同一个倍率", "代表的比例"]
    xs = [70, 270, 480, 720, 960]
    for x, h, c in zip(xs, heads, [VPU[0], SOFT, GOLD[0], MXU[0], SPM[0]]):
        f.text(x + 80, 118, h, 15, c, bold=True)
    rows = [(40, 20, "385,750", 31, "24.4%"), (60, 0, "1,048,576", 84, "66.1%"), (20, 40, "141,909", 11, "8.7%"), (90, None, "遮住", 0, "0%")]
    for i, row in enumerate(rows):
        y = 138 + i * 62
        masked = row[1] is None
        pals = [VPU, DRAM, GOLD, MXU, SPM]
        for x, v, p in zip(xs, row, pals):
            if masked and p is DRAM:
                continue
            f.box(x, y, 160, 48, v, DRAM if masked else p, 17, bold=False, mono=not isinstance(v, str) or v[0].isdigit())
        if not masked:
            for a, b in zip(xs, xs[1:]):
                f.arrow([(a + 162, y + 24), (b - 4, y + 24)], LINE, 2)
        else:
            f.line(xs[0] + 14, y + 24, xs[0] + 146, y + 24, RED[0], 2.5)
    f.rect(60, 398, 1080, 110, "white", LINE, r=10)
    f.text(84, 426, "第 1 趟", 15, SOFT, anchor="start", bold=True); f.text(160, 426, "找最大值：60（被遮住的 90 不算）", 15, INK, anchor="start")
    f.text(84, 456, "第 2 趟", 15, GOLD[0], anchor="start", bold=True); f.text(160, 456, "查表并加总：385,750 + 1,048,576 + 141,909 = 1,576,235", 15, INK, anchor="start")
    f.text(84, 486, "第 3 趟", 15, MXU[0], anchor="start", bold=True); f.text(160, 486, "只做一次除法：127 ÷ 总和，再把每个数乘上它。例如 1,048,576 × 127 ÷ 1,576,235 ≈ 84", 15, INK, anchor="start")
    note(f, 536, "差值只有 0 到 255 这 256 种，所以 exp 可以在编译时全部算好，做成 256 格的表")
    f.save("ch15_softmax")


def ch15_mask():
    names = ["A3", "D7", "B?", "B1", "D?", "A?", "B?"]
    # The rows printed by ./build/ch15_attention
    rows = {2: [0, 0, 100], 4: [0, 99, 0, 0, 1], 5: [98, 0, 0, 0, 0, 2], 6: [0, 0, 4, 92, 0, 0, 4]}
    answers = {2: "还不知道", 4: "7", 5: "3", 6: "1"}
    f = Fig(1200, 610, "每个问题在看哪里？", "编译后的模型实际算出来的比例。灰色是未来，因果遮罩不让它看")
    cell, x0, y0 = 76, 250, 150
    f.text(x0 + 3.5 * cell, 108, "被看的 token（Key）", 14, SOFT)
    for c, n in enumerate(names):
        f.text(x0 + (c + 0.5) * cell, y0 - 14, n, 18, INK, bold=True, mono=True)
    f.text(850, y0 - 14, "答案", 15, MXU[0], bold=True)
    for i, (r, values) in enumerate(rows.items()):
        y = y0 + i * cell
        f.text(x0 - 26, y + cell / 2 + 6, names[r], 18, VPU[0], anchor="end", bold=True, mono=True)
        f.text(x0 - 80, y + cell / 2 + 6, f"第 {r + 1} 个", 14, SOFT, anchor="end")
        for c in range(7):
            if c >= len(values):
                f.rect(x0 + c * cell, y, cell, cell, "#E5E9EF", "white", r=4, sw=3)
                continue
            v = values[c]
            f.rect(x0 + c * cell, y, cell, cell, "white", "white", r=4, sw=3)
            f.rect(x0 + c * cell + 1.5, y + 1.5, cell - 3, cell - 3, MXU[0], r=4, opacity=round(0.06 + 0.94 * v / 100, 2))
            f.text(x0 + (c + 0.5) * cell, y + cell / 2 + 6, f"{v}%", 16, "white" if v > 50 else INK, bold=v > 50)
        f.box(810, y + 14, 80 if len(answers[r]) == 1 else 110, 48, answers[r], MXU, 18, solid=len(answers[r]) == 1)
    f.lines(950, 180, ["同样是 B?", "", "第 3 个：B1 还没出现，", "只能看自己", "", "第 7 个：B1 出现过了，", "92% 都看那里"], 15, 25, anchor="start")
    note(f, 500, "没有遮罩的话，第 3 个 token 会看到后面的 B1，抢先回答 1。但是一个字一个字生成的时候，未来还不存在", 60)
    f.save("ch15_mask")


for figure in (ch15_lookup, ch15_matmul, ch15_transpose, ch15_softmax, ch15_mask):
    figure()
