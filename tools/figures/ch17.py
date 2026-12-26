from figlib import *


def note(f, y, text, h=46, size=15):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    f.text(f.w / 2, y + h / 2 + 5, text, size, INK)


def grid(f, x, y, rows, cols, cell, pal, label=None, values=None, hot=None):
    for r in range(rows):
        for c in range(cols):
            on = hot and hot(r, c)
            f.rect(x + c * cell, y + r * cell, cell, cell, pal[0] if on else pal[1], "white", r=3, sw=2)
            if values:
                f.text(x + (c + 0.5) * cell, y + (r + 0.5) * cell + 6, values[r][c], 16, "white" if on else INK, mono=True)
    if label:
        f.text(x + cols * cell / 2, y - 14, label, 15, pal[0], bold=True)


def ch17_matmul():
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
    f.save("ch17_matmul")


def ch17_transpose():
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
    f.save("ch17_transpose")


ch17_matmul()
ch17_transpose()
