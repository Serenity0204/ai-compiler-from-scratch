from figlib import *

W = 1000


def note(f, y, text, h=46, size=16):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    rows = text.split("\n")
    for i, row in enumerate(rows):
        f.text(f.w / 2, y + h / 2 + 6 + (i - (len(rows) - 1) / 2) * 25, row, size, INK)


def grid(f, x, y, values, pal, cell=52, h=40, hot=None, label=None, names=None, off=None, size=15):
    """A table of numbers. hot(r, c): drawn strong. off(r, c): masked, drawn gray."""
    for r, row in enumerate(values):
        if names:
            f.text(x - 12, y + r * h + h / 2 + 6, names[r], 16, INK, anchor="end", bold=True, mono=True)
        for c, v in enumerate(row):
            gray, strong = off and off(r, c), hot and hot(r, c)
            f.rect(x + c * cell, y + r * h, cell, h, "#E5E9EF" if gray else pal[0] if strong else pal[1], "white", r=4, sw=3)
            f.text(x + (c + 0.5) * cell, y + (r + 0.5) * h + 6, "×" if gray else v, size,
                   "#94A3B8" if gray else "white" if strong else INK, mono=True)
    if label:
        f.text(x + len(values[0]) * cell / 2, y - 14, label, 16, pal[0], bold=True)


NAMES = ["A3", "D7", "D?"]


def ch16_lookup():
    f = Fig(W, 520, "Attention 就是查字典", "读到 D? 的时候：拿着「我想找 D」，去和每个 token 的「我是谁」比对")
    tokens = [("A3", "A", 0, 3), ("D7", "D", 100, 7), ("B?", "问题", 0, "无"), ("B1", "B", 0, 1)]
    f.box(44, 252, 150, 78, "Query", VPU, 19, sub="我想找 D", solid=True)
    f.text(119, 236, "D?", 22, VPU[0], bold=True, mono=True)
    for i, (name, key, w, v) in enumerate(tokens):
        x, hit = 282 + i * 134, w > 50
        f.text(x + 55, 118, name, 20, INK, bold=True, mono=True)
        f.box(x, 132, 110, 58, "Key", SPM if hit else DRAM, 15, sub=f"我是 {key}", solid=hit)
        f.rect(x + 17, 308 - w * 0.86, 76, max(3, w * 0.86), GOLD[0] if hit else LINE, r=3)
        f.text(x + 55, 332, f"{w}%", 17, GOLD[0] if hit else SOFT, bold=hit)
        f.box(x, 350, 110, 58, "Value", MXU if hit else DRAM, 15, sub=f"内容：{v}", solid=hit)
    f.arrow([(194, 290), (232, 290), (232, 160), (276, 160)], VPU[0], 2.4)
    f.text(222, 146, "比对", 15, VPU[0], bold=True)
    f.arrow([(796, 380), (886, 380), (886, 318)], MXU[0], 2.4)
    f.text(886, 406, "按比例混合", 15, MXU[0])
    f.circle(886, 268, 42, MXU[0])
    f.text(886, 282, "7", 38, "white", bold=True)
    f.text(886, 212, "答案", 16, MXU[0], bold=True)
    note(f, 432, "比对得到分数，softmax 把分数变成比例，再用这个比例混合 Value\n图里的比例是训练好的模型的真实输出", 72)
    f.save("ch16_lookup")


def ch16_dot():
    f = Fig(W, 440, "点积：两个向量有多合得来？", "对应的数字相乘，再加起来。D? 的 Query 是 [0, 2]")
    cases = [("K(D7) = [0, 2]", (0, 2), "0×0 ＋ 2×2 ＝ 4", "方向一样：分数高", SPM), ("K(A3) = [2, 0]", (2, 0), "0×2 ＋ 2×0 ＝ 0", "互相垂直：没有关系", DRAM),
             ("假如 K = [0, -2]", (0, -2), "0×0 ＋ 2×(-2) ＝ -4", "方向相反：分数是负的", RED)]
    for i, (title, k, calc, meaning, pal) in enumerate(cases):
        x = 32 + i * 318
        f.rect(x, 92, 300, 262, "white", pal[0], r=14)
        f.text(x + 150, 122, title, 16, pal[0], bold=True, mono=False)
        cx, cy, s = x + 150, 212, 32
        f.line(cx - 90, cy, cx + 90, cy, LINE)
        f.line(cx, cy - 74, cx, cy + 74, LINE)
        off = -5 if k == (0, 2) else 0
        f.arrow([(cx + off, cy), (cx + off, cy - 2 * s)], VPU[0], 4)
        f.text(cx - 20 + off, cy - 46, "Q", 17, VPU[0], bold=True)
        off = 5 if k == (0, 2) else 0
        f.arrow([(cx + off, cy), (cx + off + k[0] * s, cy - k[1] * s)], pal[0], 4)
        f.text(cx + 22 + (k[0] * s - 8 if k[0] else 0), cy - k[1] * s * 0.72 - (12 if k[0] else -6), "K", 17, pal[0], bold=True)
        f.text(cx, 314, calc, 17, INK, bold=True)
        f.text(cx, 340, meaning, 15, SOFT)
    note(f, 372, "真正的向量有几十个数字，画不出来，但是算法完全一样")
    f.save("ch16_dot")


def ch16_qkv():
    f = Fig(W, 540, "Q、K、V 从哪里来？", "同一个 x，乘上三个不同的矩阵。矩阵里的数字是训练出来的")
    x = [[1, 0, 3, 0], [0, 1, 7, 0], [0, 1, 0, 1]]
    grid(f, 90, 236, x, DRAM, 50, 44, names=NAMES)
    for i, h in enumerate(["A吗", "D吗", "数字", "问吗"]):
        f.text(90 + (i + 0.5) * 50, 222, h, 14, SOFT)
    f.text(190, 194, "x", 20, INK, bold=True)
    rows = [("Q", "我想找哪个字母？", [[2, 0], [0, 2], [0, 2]], VPU, "Wq"), ("K", "我能告诉你哪个字母？", [[2, 0], [0, 2], [-2, 0]], SPM, "Wk"),
            ("V", "我的内容：数字、是不是问题", [[3, 0], [7, 0], [0, 1]], MXU, "Wv")]
    for i, (name, meaning, values, pal, w) in enumerate(rows):
        y = 100 + i * 128
        f.arrow([(296, 302), (330, 302), (330, y + 52), (366, y + 52)], pal[0], 2.4)
        f.box(372, y + 28, 84, 48, f"× {w}", pal, 17, solid=True)
        f.arrow([(456, y + 52), (520, y + 52)], pal[0], 2.4)
        grid(f, 580, y - 2, values, pal, 54, 36, names=NAMES)
        f.text(712, y + 44, name, 26, pal[0], bold=True, anchor="start")
        f.text(744, y + 42, meaning, 15, INK, anchor="start")
    note(f, 478, "D? 的 K 是 [-2, 0]：它自己也在问，没有答案可以给别人，所以要避开 D 的方向")
    f.save("ch16_qkv")


def ch16_matmul():
    f = Fig(W, 420, "一次比对全部：矩阵乘法 Q · Kᵀ", "结果的第 t 行、第 s 列 ＝ Q 的第 t 行，和 K 的第 s 行的点积")
    grid(f, 80, 160, [[2, 0], [0, 2], [0, 2]], VPU, 58, 48, hot=lambda r, c: r == 2, label="Q", names=NAMES, size=17)
    f.text(222, 238, "·", 34, INK, bold=True)
    grid(f, 290, 160, [[2, 0], [0, 2], [-2, 0]], SPM, 58, 48, hot=lambda r, c: r == 1, label="K", names=NAMES, size=17)
    f.text(440, 238, "＝", 24, INK, bold=True)
    grid(f, 520, 160, [[4, 0, -4], [0, 4, 0], [0, 4, 0]], GOLD, 58, 48, hot=lambda r, c: (r, c) == (2, 1), names=NAMES, size=17)
    for i, n in enumerate(NAMES):
        f.text(520 + (i + 0.5) * 58, 148, n, 16, INK, bold=True, mono=True)
    f.text(607, 120, "分数（还没除以 √2）", 16, GOLD[0], bold=True)
    f.lines(840, 190, ["D? 问 D7：", "0×0 ＋ 2×2", "＝ 4"], 18, 32, color=GOLD[0], bold=True)
    note(f, 336, "3 个 token 就有 3×3 ＝ 9 个分数。每个分数互不相关，所以硬件可以同时算很多个")
    f.save("ch16_matmul")


def ch16_steps():
    f = Fig(W, 560, "从头算到尾：D? 找到了什么？", "只看 D? 这一行。每个数字都可以用计算器检查")
    heads = ["点积", "÷ √2", "exp", "softmax 比例", "Value（数字）", "比例 × Value"]
    xs = [100, 236, 372, 508, 660, 812]
    ws = [108, 108, 108, 124, 124, 148]
    pals = [VPU, VPU, GOLD, GOLD, MXU, MXU]
    data = [("A3", "0", "0.00", "1.00", "0.053", "3", "0.16"), ("D7", "4", "2.83", "16.92", "0.894", "7", "6.26"), ("D?", "0", "0.00", "1.00", "0.053", "0", "0.00")]
    for x, w, h, p in zip(xs, ws, heads, pals):
        f.text(x + w / 2, 118, h, 16, p[0], bold=True)
    for i, row in enumerate(data):
        y = 136 + i * 70
        f.text(64, y + 32, row[0], 20, INK, bold=True, mono=True)
        for x, w, v, p in zip(xs, ws, row[1:], pals):
            f.box(x, y, w, 50, v, p, 19, mono=True, solid=i == 1)
        for a, wa, b in zip(xs, ws, xs[1:]):
            f.line(a + wa + 4, y + 25, b - 4, y + 25, LINE, 2)
    f.text(426, 372, "加总 18.92", 16, GOLD[0], bold=True)
    f.text(570, 372, "加总 1", 16, GOLD[0], bold=True)
    f.text(886, 372, "加总 6.42", 18, MXU[0], bold=True)
    f.rect(100, 394, 860, 62, "white", LINE, r=10)
    f.text(530, 432, "0.894 ＝ 16.92 ÷ 18.92　　　　6.42 ＝ 0.16 ＋ 6.26 ＋ 0.00", 18, INK, bold=True)
    note(f, 474, "答案是 6.42，很接近 7。它不是 7，因为还有一点点比例分给了别人\n训练好的模型会用更大的权重，让比例更集中", 72)
    f.save("ch16_steps")


def ch16_sqrt():
    f = Fig(W, 500, "为什么要除以 √d？", "随机的 Query 和 Key，8 个 token。看最大的那个比例有多大（2000 次的平均）")
    data = [(4, "2.0", 57, 37), (64, "8.0", 88, 36), (1024, "32.2", 97, 36)]
    for i, (d, score, raw, scaled) in enumerate(data):
        x = 32 + i * 318
        f.rect(x, 92, 300, 316, "white", LINE, r=14)
        f.text(x + 150, 124, f"d ＝ {d}", 20, INK, bold=True)
        f.text(x + 150, 150, f"分数的典型大小：{score}", 15, SOFT)
        for j, (v, pal, label) in enumerate([(raw, RED, "直接算"), (scaled, SPM, "除以 √d")]):
            bx = x + 52 + j * 112
            f.rect(bx, 372 - v * 1.75, 84, v * 1.75, pal[0], r=4)
            f.text(bx + 42, 362 - v * 1.75, f"{v}%", 18, pal[0], bold=True)
            f.text(bx + 42, 395, label, 15, INK)
    note(f, 424, "d 越大，点积越大，softmax 就几乎只看一个 token，其他全部忽略，训练会学不动\n除以 √d 之后，不管 d 是多少，结果都差不多", 64)
    f.save("ch16_sqrt")


def ch16_causal():
    f = Fig(W, 460, "因果遮罩：不准看未来", "把右上角的分数遮住，再做 softmax")
    s = [["2.83", "0.00", "-2.83"], ["0.00", "2.83", "0.00"], ["0.00", "2.83", "0.00"]]
    p = [["1.00", "", ""], ["0.06", "0.94", ""], ["0.05", "0.89", "0.05"]]
    future = lambda r, c: c > r
    grid(f, 86, 160, s, VPU, 66, 54, names=NAMES, label="全部的分数", size=16)
    f.arrow([(296, 241), (344, 241)], SOFT)
    f.text(320, 226, "遮住", 15, RED[0], bold=True)
    grid(f, 400, 160, s, VPU, 66, 54, names=NAMES, off=future, label="遮住未来", size=16)
    f.arrow([(610, 241), (668, 241)], SOFT)
    f.text(638, 226, "softmax", 14, GOLD[0], bold=True)
    grid(f, 724, 160, p, GOLD, 66, 54, names=NAMES, off=future, label="比例", size=16)
    f.lines(823, 350, ["每一行加起来", "都是 1"], 15, 23, color=SOFT)
    f.text(500, 350, "第 1 行只剩自己，所以比例是 100%", 15, SOFT)
    note(f, 392, "第 t 个 token 只能看自己和前面。这样训练时，它才不会偷看答案")
    f.save("ch16_causal")


def ch16_heads():
    f = Fig(W, 560, "多头：同时问好几个问题", "D? 用两个头看同一句话。每个头有自己的 Q、K、V")
    heads = [("头 1：D 是多少？", SPM, [("A3", 5), ("D7", 89), ("D?", 5)], "6.42", "很接近 7", 100),
             ("头 2：大家的平均是多少？", VPU, [("A3", 49), ("D7", 49), ("D?", 3)], "4.86", "很接近 (3＋7)÷2 ＝ 5", 268)]
    for title, pal, bars, out, meaning, y in heads:
        f.rect(32, y, 580, 152, "white", pal[0], r=14)
        f.text(56, y + 32, title, 18, pal[0], anchor="start", bold=True)
        for i, (n, p) in enumerate(bars):
            by = y + 48 + i * 32
            f.text(98, by + 20, n, 17, INK, anchor="end", bold=True, mono=True)
            f.rect(112, by + 4, max(3, p * 2.4), 22, pal[0], r=3)
            f.text(122 + p * 2.4, by + 21, f"{p}%", 15, INK, anchor="start")
        f.box(484, y + 52, 100, 54, out, pal, 20, solid=True, mono=True)
        f.text(534, y + 134, meaning, 14, SOFT)
        f.arrow([(400, y + 79), (478, y + 79)], SOFT)
    f.arrow([(584, 179), (662, 179), (662, 236)], SPM[0], 2.4)
    f.arrow([(584, 347), (662, 347), (662, 292)], VPU[0], 2.4)
    f.rect(622, 240, 82, 46, SPM[1], SPM[0], r=4)
    f.rect(704, 240, 82, 46, VPU[1], VPU[0], r=4)
    f.text(663, 269, "6.42", 17, INK, mono=True)
    f.text(745, 269, "4.86", 17, INK, mono=True)
    f.text(745, 226, "并排接起来", 15, INK, bold=True)
    f.arrow([(786, 263), (826, 263)], SOFT)
    f.box(832, 236, 136, 54, "× 输出矩阵", MXU, 16, solid=True)
    f.arrow([(900, 290), (900, 334)], SOFT)
    f.box(850, 340, 100, 50, "1.56", MXU, 20, mono=True)
    f.text(900, 414, "6.42 − 4.86", 15, SOFT)
    note(f, 438, "输出矩阵把两个头的答案合起来用。这个例子里，它算出「D 比平均多多少」\n真正的模型不会先规定每个头要问什么，那是训练时自己学会的", 72)
    f.text(500, 536, "图里每个头只画出 Value 的第一个数字", 14, SOFT)
    f.save("ch16_heads")


def ch16_map():
    names = ["A3", "D7", "B?", "B1", "D?", "A?", "B?"]
    # The rows printed by ./build/ch16_attention
    rows = {2: [0, 0, 100], 4: [0, 100, 0, 0, 0], 5: [99, 0, 0, 0, 0, 1], 6: [0, 0, 4, 92, 0, 0, 4]}
    answers = {2: "还不知道", 4: "7", 5: "3", 6: "1"}
    f = Fig(W, 580, "训练好的模型，每个问题在看哪里？", "没有人告诉它规则，它自己学会了回头找。灰色是未来，不准看")
    cell, x0, y0 = 72, 170, 150
    f.text(x0 + 3.5 * cell, 108, "被看的 token（Key）", 15, SOFT)
    for c, n in enumerate(names):
        f.text(x0 + (c + 0.5) * cell, y0 - 14, n, 18, INK, bold=True, mono=True)
    f.text(738, y0 - 14, "答案", 16, MXU[0], bold=True)
    for i, (r, values) in enumerate(rows.items()):
        y = y0 + i * cell
        f.text(x0 - 18, y + cell / 2 + 6, names[r], 19, VPU[0], anchor="end", bold=True, mono=True)
        f.text(x0 - 58, y + cell / 2 + 6, f"第 {r + 1} 个", 15, SOFT, anchor="end")
        for c in range(7):
            if c >= len(values):
                f.rect(x0 + c * cell, y, cell, cell, "#E5E9EF", "white", r=4, sw=3)
                continue
            v = values[c]
            f.rect(x0 + c * cell + 1.5, y + 1.5, cell - 3, cell - 3, MXU[0], r=4, opacity=round(0.06 + 0.94 * v / 100, 2))
            f.text(x0 + (c + 0.5) * cell, y + cell / 2 + 6, f"{v}%", 16, "white" if v > 50 else INK, bold=v > 50)
        known = len(answers[r]) == 1
        f.box(700 if known else 690, y + 13, 76 if known else 96, 46, answers[r], MXU, 18, solid=known)
    f.lines(812, 184, ["同样是 B?", "", "第 3 个：B1 还", "没出现，只能看", "自己", "", "第 7 个：B1 已", "经出现，92% 都", "看那里"], 15, 25, anchor="start")
    note(f, 462, "没有遮罩的话，第 3 个 token 看得到后面的 B1，就可以偷看答案\n但是一个字一个字生成的时候，未来还不存在", 72)
    f.save("ch16_map")


for figure in (ch16_lookup, ch16_dot, ch16_qkv, ch16_matmul, ch16_steps, ch16_sqrt, ch16_causal, ch16_heads, ch16_map):
    figure()
