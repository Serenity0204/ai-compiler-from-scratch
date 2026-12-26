from figlib import *

W = 1000


def note(f, y, text, h=46, size=16):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    f.text(f.w / 2, y + h / 2 + 6, text, size, INK)


def ch31_unit():
    f = Fig(W, 470, "非线性单元", "三种指令，同一块表，同一条流水线")
    f.box(40, 170, 120, 120, "SPM", SPM, 20, solid=True)
    f.rect(230, 100, 500, 210, "#FFFFFF", VPU[0], r=14, sw=2.4)
    f.text(480, 132, "4 条 lane，每条都有：", 16, VPU[0], bold=True)
    f.box(256, 160, 190, 116, "表", GOLD, 22, sub="1 KB 内存")
    f.box(506, 160, 200, 116, "流水线", VPU, 22, sub="乘法、移位、夹住", solid=True)
    f.arrow([(162, 218), (252, 218)], SPM[0], 2.6)
    f.text(198, 206, "x", 17, INK)
    f.arrow([(448, 218), (502, 218)], GOLD[0], 2.6)
    f.box(790, 160, 170, 116, "除法与根号", RED, 19, sub="每行只做一次")
    f.arrow([(732, 192), (786, 192)], VPU[0], 2.4)
    f.text(760, 180, "总和", 14, SOFT)
    f.arrow([(786, 246), (732, 246)], RED[0], 2.4)
    f.text(760, 268, "倍率", 14, SOFT)
    f.arrow([(606, 312), (606, 344), (100, 344), (100, 294)], VPU[0], 2.4)
    f.text(350, 336, "结果，一次 16 个字节", 14, SOFT)
    note(f, 374, "算一行要走两趟：第一趟求总和，中间做一次除法，第二趟算出结果", h=52)
    f.save("ch31_unit")


def ch31_table():
    f = Fig(W, 420, "同一块内存，三种用法", "每条 lane 有 64 行，每行 16 个字节")
    rows = [("lookup（GELU）", "256 个 int8", 16, "每行 16 个答案，只用 16 行", VPU),
            ("softmax", "256 个 int32", 64, "每行 4 个 exp，刚好用满", MXU),
            ("LayerNorm", "每个通道 4 个 int32", 24, "96 个通道 ÷ 4 条 lane = 24 行", GOLD)]
    for i, (name, what, used, how, pal) in enumerate(rows):
        y = 100 + i * 84
        f.text(40, y + 28, name, 18, INK, anchor="start", bold=True)
        f.text(40, y + 54, what, 15, SOFT, anchor="start")
        f.rect(260, y + 6, 320, 50, "#F8FAFC", LINE, r=8)
        f.rect(260, y + 6, 320 * used / 64, 50, pal[1], pal[0], r=8)
        f.text(260 + 160 * used / 64, y + 38, f"{used} 行", 16, INK, bold=True)
        f.text(604, y + 38, how, 15, INK, anchor="start")
    note(f, 356, "前两种：每条 lane 都放一份完整的表。LayerNorm：每条 lane 放不同的通道", h=46)
    f.save("ch31_table")


def ch31_divide():
    f = Fig(W, 520, "二进制的长除法：29 ÷ 5", "每一步把下一位搬下来，够减就减，写 1；不够就写 0")
    heads = ["搬下来", "余数", "≥ 101 吗？", "剩下", "答案"]
    xs = [120, 290, 470, 660, 850]
    for x, h in zip(xs, heads):
        f.text(x, 112, h, 16, SOFT, bold=True)
    rest = result = 0
    for i, bit in enumerate((1, 1, 1, 0, 1)):
        y = 126 + i * 60
        rest = rest * 2 + bit
        fits = rest >= 5
        f.rect(40, y, 920, 52, SPM[1] if fits else "#F8FAFC", SPM[0] if fits else LINE, r=9)
        before = rest
        if fits:
            rest -= 5
        result = result * 2 + fits
        for x, t in zip(xs, (str(bit), f"{before:04b}", "够，减掉" if fits else "不够", f"{rest:04b}", f"{result:0{i + 1}b}")):
            f.text(x, y + 34, t, 19, INK, mono=t[0] in "01", bold=x == 850)
    note(f, 448, "00101 = 5，余数 0100 = 4。二进制只有 0 和 1 两种可能，所以不用试商", h=48)
    f.save("ch31_divide")


def ch31_row():
    f = Fig(W, 440, "一行 softmax，走四步", "64 个数字，4 条 lane")
    steps = [("找最大值", 6, "一次看 16 个", SPM), ("加总", 21, "每周期 4 个", VPU), ("除法", 19, "每周期 2 位", RED), ("乘倍率，写回", 30, "每周期 4 个", MXU)]
    total = sum(s[1] for s in steps)
    x = 40
    for name, n, how, pal in steps:
        w = 920 * n / total
        f.rect(x, 130, w - 6, 74, pal[0], pal[0], r=8)
        f.text(x + w / 2 - 3, 174, name if w > 100 else "①", 17, "white", bold=True)
        x += w
    f.text(40, 238, "① 找最大值。它决定要查表里的哪一格", 16, INK, anchor="start")
    y = 262
    for name, n, how, pal in steps:
        f.circle(56, y + 14, 8, pal[0], pal[0])
        f.text(78, y + 20, name, 16, INK, anchor="start", bold=True)
        f.text(250, y + 20, how, 16, SOFT, anchor="start")
        y += 30
    f.text(500, 282, "lane 变多，只有「加总」和「写回」会变快", 16, INK, anchor="start")
    f.text(500, 312, "除法的时间不变", 16, INK, anchor="start")
    note(f, 388, "这就是 Amdahl 定律：不能并行的部分，决定了最快能多快", h=40)
    f.save("ch31_row")


def ch31_loop():
    f = Fig(W, 400, "软硬件一起设计", "量出来的数字，送回编译器")
    items = [(40, "编译器", "按成本选切法、排顺序", MXU), (290, "程序", "64 字节的指令", GOLD), (540, "电路", "真的跑一次", SPM), (790, "测量", "每条指令几个周期", RED)]
    for x, n, sub, pal in items:
        f.box(x, 140, 170, 100, n, pal, 21, sub=sub)
    for x in (212, 462, 712):
        f.arrow([(x, 190), (x + 74, 190)], INK, 2.6)
    f.arrow([(875, 244), (875, 296), (125, 296), (125, 244)], RED[0], 3)
    f.text(500, 286, "更准的成本公式", 17, RED[0], bold=True)
    note(f, 332, "模拟器很快但是会猜错；电路很准但是很慢。两个都要", h=44)
    f.save("ch31_loop")


for draw in (ch31_unit, ch31_table, ch31_divide, ch31_row, ch31_loop):
    draw()
