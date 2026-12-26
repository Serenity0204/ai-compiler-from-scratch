from figlib import *

W = 1000


def note(f, y, text, h=46, size=16):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    f.text(f.w / 2, y + h / 2 + 6, text, size, INK)


def ch27_parts():
    f = Fig(W, 540, "完整的 MXU", "数字从 SPM 出发，绕一圈，再回到 SPM")
    f.rect(40, 100, 130, 350, SPM[1], SPM[0], r=14, sw=2.4)
    f.lines(105, 262, ["SPM", "三个端口"], 18, 28, bold=True)
    f.box(250, 104, 190, 74, "读权重", MXU, 18, sub="6 层循环", solid=True)
    f.box(250, 206, 190, 74, "读输入", MXU, 18, sub="7 层循环", solid=True)
    f.box(560, 126, 190, 134, "Systolic array", MXU, 19, sub="16 × 16（第 25 章）", solid=True)
    f.box(560, 330, 190, 90, "累加器", GOLD, 19, sub="两半，各 128 个像素", solid=True)
    f.box(250, 330, 190, 90, "requantize × 16", VPU, 18, sub="加 bias，变回 int8", solid=True)
    f.arrow([(172, 141), (246, 141)], SPM[0], 2.6)
    f.arrow([(172, 243), (246, 243)], SPM[0], 2.6)
    f.arrow([(442, 141), (500, 141), (500, 170), (556, 170)], MXU[0], 2.6)
    f.arrow([(442, 243), (500, 243), (500, 216), (556, 216)], MXU[0], 2.6)
    f.arrow([(655, 262), (655, 326)], MXU[0], 2.6)
    f.text(668, 300, "16 个部分的总和", 14, SOFT, anchor="start")
    f.arrow([(556, 375), (444, 375)], GOLD[0], 2.6)
    f.arrow([(246, 375), (174, 375)], VPU[0], 2.6)
    f.arrow([(105, 452), (105, 472), (345, 472), (345, 424)], SPM[0], 2.2, dash="6 4")
    f.text(225, 464, "bias、mult、shift", 14, SOFT)
    f.lines(782, 152, ["每个周期", "256 次乘法"], 16, 26, anchor="start", color=MXU[0], bold=True)
    f.lines(782, 356, ["一半在加，", "另一半在输出"], 16, 26, anchor="start", color=GOLD[0], bold=True)
    note(f, 482, "每个方块都是一个独立工作的电路，用「准备好了吗」互相等待")
    f.save("ch27_parts")


def ch27_order():
    f = Fig(W, 530, "把循环换个顺序", "C++：先选像素，再乘完整个卷积核。硬件：先选一个权重，再走过所有像素")
    for side, (x0, title, color) in enumerate(((50, "C++ 的顺序", SOFT), (530, "硬件的顺序", MXU[0]))):
        f.text(x0, 112, title, 18, color, anchor="start", bold=True)
        for r in range(4):
            for c in range(4):
                x, y = x0 + 74 + c * 84, 134 + r * 62
                n = (c * 4 + r if side == 0 else r * 4 + c)
                shade = (c if side == 0 else r) == 0
                f.rect(x, y, 78, 56, (DRAM[1] if side == 0 else MXU[1]) if shade else "#F8FAFC", color if shade else LINE, r=8)
                f.text(x + 39, y + 35, f"第 {n + 1}", 16, INK, bold=shade)
        for r in range(4):
            f.text(x0 + 64, 134 + r * 62 + 34, f"权重 {r + 1}", 14, SOFT, anchor="end")
        for c in range(4):
            f.text(x0 + 74 + c * 84 + 39, 404, f"像素 {c}", 14, SOFT)
    f.text(236, 436, "每一步都要换权重", 16, RED[0], bold=True)
    f.text(716, 436, "4 步才换一次权重", 16, SPM[0], bold=True)
    note(f, 462, "代价：像素还没算完就离开了，所以需要累加器帮每个像素记住目前的总和")
    f.save("ch27_order")


def ch27_halves():
    f = Fig(W, 450, "累加器有两半，轮流使用", "一半正在被阵列加，另一半同时输出。和第 11 章的双缓冲一样")
    x0, unit = 170, 84
    f.text(x0 - 18, 150, "左半", 17, INK, anchor="end", bold=True)
    f.text(x0 - 18, 230, "右半", 17, INK, anchor="end", bold=True)
    pals = [MXU, VPU, SPM, DMA]
    for i in range(4):
        y = 116 + (i % 2) * 80
        f.box(x0 + i * 2 * unit, y, 2 * unit - 6, 56, f"累加第 {i + 1} 段", pals[i], 15, solid=True)
        if i < 3 or True:
            f.box(x0 + (i * 2 + 2) * unit, y, unit - 6, 56, "输出", pals[i], 15)
    f.arrow([(x0, 296), (x0 + 9 * unit, 296)], SOFT)
    f.text(x0 + 9 * unit - 10, 320, "时间", 14, SOFT)
    f.lines(500, 336, ["阵列从第 1 段到第 4 段，中间没有停。"], 17, 26, bold=True)
    note(f, 368, "128 个像素 × 16 个通道 × 4 字节 × 2 = 16 KB，是 SPM 的一半大！")
    f.save("ch27_halves")


def ch27_hazard():
    f = Fig(W, 500, "同一个像素，连续来两次", "读出旧的总和、加上去、写回来，需要两个周期")
    x0, cell = 210, 150
    for t in range(4):
        f.text(x0 + t * cell + 68, 110, f"周期 {t}", 15, SOFT)
    for r, (name, val) in enumerate((("第一个：+5", 100), ("第二个：+3", 105))):
        y = 124 + r * 78
        f.text(x0 - 20, y + 36, name, 16, INK, anchor="end", bold=True)
        f.box(x0 + r * cell, y, 136, 58, "读旧的总和", SPM if r == 0 else RED, 15, solid=r == 1)
        f.box(x0 + (r + 1) * cell, y, 136, 58, ["100 + 5，写回", "? + 3，写回"][r], GOLD, 15)
    f.text(x0 + 2 * cell + 20, 160, "105 在这里才写进内存", 15, SOFT, anchor="start")
    f.text(32, 312, "第二个在周期 1 就去读，读到的还是 100", 17, RED[0], anchor="start", bold=True)
    f.box(60, 334, 400, 60, "100 + 3 = 103，正确答案是 108", RED, 18)
    f.box(540, 334, 400, 60, "中间隔一个周期，就读得到 105", SPM, 18)
    note(f, 420, "我们的 MXU 换权重至少隔一个周期，所以不会发生。放一个断言看守")
    f.save("ch27_hazard")


def ch27_ratio():
    f = Fig(W, 430, "电路比公式慢多少？", "三个模型全部的 Conv 指令，用真正的电路量出来的周期 ÷ 第 06 章的公式")
    data = [("CNN", 1.15, "每组权重用 28 到 56 次"), ("mini GPT", 1.76, "每组权重用 1 到 64 次"), ("MLP", 10.30, "每组权重只用 1 次")]
    f.line(230 + 60, 100, 230 + 60, 332, SOFT, 1.6, "5 5")
    f.text(290, 350, "1.00 = 和公式一样", 14, SOFT)
    for i, (name, ratio, why) in enumerate(data):
        y = 108 + i * 76
        f.text(212, y + 34, name, 18, INK, anchor="end", bold=True)
        f.rect(230, y, ratio * 60, 52, RED[0] if ratio > 5 else MXU[0], r=6)
        f.text(230 + ratio * 60 + 14, y + 34, f"{ratio:.2f} 倍", 18, INK, anchor="start", bold=True)
        if ratio < 5:
            f.text(230 + ratio * 60 + 130, y + 34, why, 15, SOFT, anchor="start")
        else:
            f.text(250, y + 33, why, 15, "white", anchor="start")
    note(f, 364, "公式忘了算：换一组权重至少要 16 个周期")
    f.save("ch27_ratio")


for draw in (ch27_parts, ch27_order, ch27_halves, ch27_hazard, ch27_ratio):
    draw()
