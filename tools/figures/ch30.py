from figlib import *

W = 1000


def note(f, y, text, h=46, size=16):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    f.text(f.w / 2, y + h / 2 + 6, text, size, INK)


def ch30_chip():
    f = Fig(W, 590, "整颗芯片", "框框里面是 SystemVerilog，外面是 C++")
    f.rect(40, 96, 180, 82, "#F8FAFC", LINE, r=12, sw=2)
    f.lines(130, 128, ["CPU（C++）", "驱动程序"], 16, 26)
    f.rect(40, 272, 180, 92, DRAM[1], DRAM[0], r=12, sw=2)
    f.lines(130, 310, ["DRAM（C++）", "程序、权重、数据"], 16, 26)
    f.rect(270, 88, 700, 424, "#FFFFFF", INK, r=18, sw=2.4)
    f.box(296, 112, 130, 56, "寄存器", GOLD, 17)
    f.box(476, 112, 130, 56, "取指令", GOLD, 17)
    f.box(656, 112, 290, 56, "派工：算地址，分到三条队", GOLD, 17)
    f.arrow([(222, 138), (292, 138)], INK, 2.4)
    f.text(257, 126, "AXI-Lite", 12, SOFT)
    f.arrow([(428, 140), (472, 140)], GOLD[0], 2.4)
    f.arrow([(608, 140), (652, 140)], GOLD[0], 2.4)
    xs = (296, 526, 756)
    for x, name, pal in zip(xs, ("DMA", "MXU", "VPU"), (DMA, MXU, VPU)):
        for k in range(4):
            f.rect(x + 28 + k * 34, 216, 28, 30, pal[1], pal[0], r=5)
        f.arrow([(x + 95, 172 if x > 600 else 200), (x + 95, 212)], GOLD[0], 2.2)
        f.box(x, 278, 190, 80, name, pal, 22, solid=True)
        f.arrow([(x + 95, 248), (x + 95, 274)], pal[0], 2.2)
        f.arrow([(x + 95, 360), (x + 95, 420)], SPM[0], 2.6, both=True)
    f.line(391, 200, 851, 200, GOLD[0], 2.2)
    f.text(272 + 14, 236, "队列", 13, SOFT, anchor="start")
    f.box(296, 424, 650, 62, "SPM：4 个 bank，7 个端口", SPM, 18, solid=True)
    f.arrow([(222, 326), (292, 326)], DRAM[0], 3, both=True)
    f.arrow([(130, 270), (130, 184), (541, 184), (541, 172)], DRAM[0], 2.2)
    f.text(200, 206, "指令", 14, SOFT)
    f.text(246, 312, "数据", 14, SOFT)
    note(f, 528, "DMA 和取指令共用一条 AXI4 总线，用 ID 分辨答案是谁的", h=42)
    f.save("ch30_chip")


def ch30_wait():
    f = Fig(W, 490, "等：比较三个计数器", "加法写着「等 DMA 完成 2 条」")
    f.text(40, 116, "指令", 16, SOFT, anchor="start")
    f.text(330, 116, "等 DMA / MXU / VPU", 16, SOFT, anchor="start")
    for i, (name, waits, pal) in enumerate((("读 a", "0 / 0 / 0", DMA), ("读 b", "0 / 0 / 0", DMA), ("加法", "2 / 0 / 0", VPU), ("写回", "0 / 0 / 1", DMA))):
        y = 130 + i * 54
        f.box(40, y, 240, 44, name, pal, 17)
        f.text(400, y + 29, waits, 18, INK)
    f.text(560, 116, "计数器（DMA / MXU / VPU）", 16, SOFT, anchor="start")
    steps = (("读 a 完成", "1 / 0 / 0", "加法：1 ≥ 2？还不行", RED), ("读 b 完成", "2 / 0 / 0", "加法：2 ≥ 2，开始", SPM), ("加法完成", "2 / 0 / 1", "写回：1 ≥ 1，开始", SPM))
    for i, (what, count, result, pal) in enumerate(steps):
        y = 130 + i * 74
        f.rect(560, y, 400, 62, pal[1], pal[0], r=10)
        f.text(576, y + 26, what, 15, INK, anchor="start")
        f.text(944, y + 26, count, 17, INK, anchor="end", bold=True)
        f.text(576, y + 50, result, 15, pal[0], anchor="start", bold=True)
    f.rect(32, 376, W - 64, 92, "#F1F5F9", r=10)
    f.lines(W / 2, 414, ["编译器已经把依赖关系算成「等几条」（第 10 章）", "所以硬件不用看地址，只要三个计数器和三个比较器"], 16, 28)
    f.save("ch30_wait")


def ch30_queues():
    f = Fig(W, 480, "为什么要三条队？", "指令按照程序的顺序进来，但是不同引擎可以互相超车")
    order = [("D1", DMA), ("M1", MXU), ("M2", MXU), ("D2", DMA), ("V1", VPU), ("D3", DMA)]
    f.text(60, 120, "程序", 16, SOFT, anchor="start")
    for i, (n, pal) in enumerate(order):
        f.box(130 + i * 82, 94, 70, 44, n, pal, 16)
    f.text(60, 192, "一条队", 17, RED[0], anchor="start", bold=True)
    lanes = [("DMA", DMA), ("MXU", MXU), ("VPU", VPU)]
    def lane(y, blocks):
        f.rect(130, y, 830, 26, "#F8FAFC", LINE, r=6)
        for x, w, n, pal in blocks:
            f.box(130 + x, y, w, 26, n, pal, 13, solid=True)
    for e, blocks in enumerate(([(0, 90, "D1", DMA), (410, 90, "D2", DMA), (570, 90, "D3", DMA)], [(90, 160, "M1", MXU), (250, 160, "M2", MXU)], [(500, 60, "V1", VPU)])):
        lane(172 + e * 32, blocks)
    f.text(960, 290, "M2 没有开始，后面的 D2 就出不来", 14, SOFT, anchor="end")
    f.text(60, 336, "三条队", 17, SPM[0], anchor="start", bold=True)
    for e, blocks in enumerate(([(0, 90, "D1", DMA), (92, 90, "D2", DMA), (184, 90, "D3", DMA)], [(90, 160, "M1", MXU), (252, 160, "M2", MXU)], [(184, 60, "V1", VPU)])):
        lane(316 + e * 32, blocks)
    note(f, 422, "D2 不用等 M1、M2 做完，就可以先把下一块数据搬进来")
    f.save("ch30_queues")


def ch30_registers():
    f = Fig(W, 500, "CPU 怎么指挥芯片：写几个寄存器", "每个寄存器有一个地址，32 位")
    rows = [("0x08", "PROGRAM", "程序在 DRAM 的哪里", "写"), ("0x0C", "COUNT", "有几条指令", "写"), ("0x10", "POSITION", "KV cache 里有几个 token", "写"),
            ("0x00", "START", "写 1，开始", "写"), ("0x04", "STATUS", "在跑吗？做完了吗？有错吗？", "读"), ("0x14", "CYCLES", "用了几个周期", "读"), ("0x18", "BUSY", "三个引擎各忙了多久", "读")]
    for i, (a, n, what, rw) in enumerate(rows):
        y = 96 + i * 46
        pal = GOLD if rw == "写" else VPU
        f.rect(32, y, W - 64, 40, pal[1], pal[0], r=8)
        f.text(56, y + 27, a, 16, INK, anchor="start", mono=True)
        f.text(170, y + 27, n, 16, INK, anchor="start", bold=True)
        f.text(360, y + 27, what, 16, INK, anchor="start")
        f.text(936, y + 27, "CPU " + rw, 15, pal[0], anchor="end", bold=True)
    note(f, 434, "和第 06 章的 run() 一样：给它程序，等它做完，拿走结果")
    f.save("ch30_registers")


for draw in (ch30_chip, ch30_wait, ch30_queues, ch30_registers):
    draw()
