from figlib import *

W = 1000
USERS = [("MXU 读输入", MXU), ("MXU 读权重", MXU), ("MXU 写结果", MXU), ("VPU 读 a", VPU), ("VPU 读 b", VPU), ("VPU 写结果", VPU), ("DMA", DMA)]


def note(f, y, text, h=46, size=16):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    f.text(f.w / 2, y + h / 2 + 6, text, size, INK)


def ch26_users():
    f = Fig(W, 520, "七个人，一个仓库", "每个周期，三个引擎最多同时提出 7 个要求")
    for i, (name, pal) in enumerate(USERS):
        y = 100 + i * 48
        f.box(40, y, 150, 38, name, pal, 15, solid=True)
        f.arrow([(192, y + 19), (296, y + 19)], pal[0], 2)
    f.rect(300, 100, 130, 326, "white", INK, r=14, sw=2.2)
    f.lines(365, 226, ["仲裁器", "arbiter"], 18, 28, bold=True)
    f.lines(365, 300, ["谁先？", "谁等一下？"], 15, 24, color=SOFT)
    for b in range(4):
        y = 106 + b * 82
        f.arrow([(432, y + 32), (516, y + 32)], SPM[0], 2.4)
        f.rect(520, y, 250, 66, SPM[1], SPM[0], r=10)
        f.text(536, y + 28, f"bank {b}", 17, INK, anchor="start", bold=True)
        f.text(536, y + 52, "512 行 × 16 字节 = 8 KB", 14, SOFT, anchor="start")
        f.rect(752, y + 18, 18, 30, SPM[0], r=3)
    f.lines(796, 150, ["每个 bank 只有一扇门：", "一个周期，", "只能读一行或写一行"], 16, 28, anchor="start")
    f.lines(796, 266, ["4 个 bank，", "最多 4 个人同时进去"], 16, 28, anchor="start", color=SPM[0], bold=True)
    note(f, 448, "4 × 8 KB = 32 KB，大小和以前一样，只是切成四块，各有各的门")
    f.save("ch26_users")


def ch26_address():
    f = Fig(W, 520, "地址怎么切？", "地址 53，用二进制写出来，切成三段")
    bits = f"{53:015b}"
    x0, w = 70, 44
    for i, b in enumerate(bits):
        pal = DMA if i < 9 else (SPM if i < 11 else VPU)
        f.rect(x0 + i * w, 100, w - 4, 52, pal[1], pal[0], r=6)
        f.text(x0 + i * w + 20, 134, b, 22, INK, bold=True, mono=True)
    for a, n, pal, name, value in ((0, 9, DMA, "bank 里的第几行", "0"), (9, 2, SPM, "哪个 bank", "3"), (11, 4, VPU, "行里的第几个字节", "5")):
        f.line(x0 + a * w, 164, x0 + (a + n) * w - 4, 164, pal[0], 3)
        cx = x0 + (a + n / 2) * w
        f.text(cx, 190, name, 15, INK, bold=True)
        f.text(cx, 220, value, 24, pal[0], bold=True, mono=True)
    f.lines(764, 122, ["53 ÷ 16 = 第 3 行，余 5", "3 ÷ 4 = 第 0 层，余 3"], 16, 30, anchor="start")
    f.text(32, 268, "每 16 个字节换一个 bank，像发牌一样轮流发", 18, INK, anchor="start", bold=True)
    for b in range(4):
        x = 60 + b * 226
        f.rect(x, 288, 206, 150, "white", SPM[0], r=10)
        f.text(x + 103, 312, f"bank {b}", 16, SPM[0], bold=True)
        for row in range(3):
            first = (row * 4 + b) * 16
            hit = first <= 53 < first + 16
            f.rect(x + 14, 324 + row * 36, 178, 30, SPM[0] if hit else SPM[1], r=5)
            f.text(x + 103, 345 + row * 36, f"{first} … {first + 15}", 15, "white" if hit else INK, mono=True, bold=hit)
    note(f, 456, "读一长串连续的数据时，自然会从一个 bank 走到下一个 bank")
    f.save("ch26_address")


def ch26_unaligned():
    f = Fig(W, 560, "从 53 开始读 16 个字节", "跨过两行。因为相邻的两行永远在不同的 bank，所以一个周期就读得到")
    cell, x0 = 48, 180
    for row, (name, first) in enumerate((("bank 3", 48), ("bank 0", 64))):
        y = 104 + row * 78
        f.text(x0 - 16, y + 32, name, 17, SPM[0], anchor="end", bold=True)
        for i in range(16):
            a = first + i
            use = 53 <= a < 69
            pal = (MXU if row == 0 else VPU)
            f.rect(x0 + i * cell, y, cell - 5, 50, pal[0] if use else "#F1F5F9", r=6)
            f.text(x0 + i * cell + 21, y + 32, a, 16, "white" if use else "#94A3B8", bold=use, mono=True)
    f.arrow([(560, 240), (560, 276)], SOFT, 2.4)
    f.text(580, 264, "每一列只从一个 bank 拿，合起来", 15, SOFT, anchor="start")
    y = 286
    f.text(x0 - 16, y + 32, "合并", 17, INK, anchor="end", bold=True)
    for i in range(16):
        a = 48 + i if i >= 5 else 64 + i
        pal = MXU if i >= 5 else VPU
        f.rect(x0 + i * cell, y, cell - 5, 50, pal[0], r=6)
        f.text(x0 + i * cell + 21, y + 32, a, 16, "white", bold=True, mono=True)
    f.arrow([(560, 344), (560, 380)], SOFT, 2.4)
    f.text(580, 368, "转 5 格，让 53 回到最前面", 15, SOFT, anchor="start")
    y = 390
    f.text(x0 - 16, y + 32, "答案", 17, INK, anchor="end", bold=True)
    for i in range(16):
        pal = MXU if 53 + i < 64 else VPU
        f.rect(x0 + i * cell, y, cell - 5, 50, pal[0], r=6)
        f.text(x0 + i * cell + 21, y + 32, 53 + i, 16, "white", bold=True, mono=True)
    note(f, 478, "写入刚好相反：先转到正确的位置，再写进两个 bank，只写需要的字节")
    f.save("ch26_unaligned")


def ch26_collision():
    f = Fig(W, 480, "撞到一次，以后就错开了", "A 和 B 各自读一串连续的数据，而且都从 bank 0 开始")
    x0, cell = 170, 110
    pals = [DMA, SPM, VPU, MXU]
    rows = {"A": [0, 1, 2, 3, 0, 1, None], "B": ["wait", 0, 1, 2, 3, 0, 1]}
    for t in range(7):
        f.text(x0 + t * cell + 50, 112, f"周期 {t}", 15, SOFT)
    for r, (name, banks) in enumerate(rows.items()):
        y = 128 + r * 92
        f.text(x0 - 24, y + 42, name, 24, INK, anchor="end", bold=True)
        for t, b in enumerate(banks):
            if b == "wait":
                f.rect(x0 + t * cell, y, 100, 66, RED[1], RED[0], r=10, dash="6 4", sw=2)
                f.text(x0 + t * cell + 50, y + 40, "等一下", 17, RED[0], bold=True)
            elif b is not None:
                f.box(x0 + t * cell, y, 100, 66, f"bank {b}", pals[b], 18, solid=True)
    f.lines(500, 336, ["周期 0：两个人都要 bank 0，A 先进去。", "周期 1：A 走到 bank 1，B 刚好可以用 bank 0。", "之后两个人永远差一步，再也不会撞到。"], 17, 28)
    note(f, 414, "4 个 bank 可以让 4 条这样的数据流同时全速前进")
    f.save("ch26_collision")


def ch26_banks():
    f = Fig(W, 470, "要切成几个 bank？", "7 个使用者全部同时工作。每个周期完成几个要求，要付出多少逻辑门")
    data = [(2, 1.99, 17937), (4, 3.94, 29303), (8, 4.61, 40903)]
    for x, title, unit in ((190, "每个周期完成的要求", "越多越好"), (640, "逻辑门", "越少越好")):
        f.text(x, 112, title, 17, INK, anchor="start", bold=True)
        f.text(x + (170 if x < 300 else 66), 112, unit, 14, SOFT, anchor="start")
    for i, (banks, speed, gates) in enumerate(data):
        y = 134 + i * 80
        pick = banks == 4
        f.text(160, y + 34, f"{banks} 个 bank", 18, SPM[0] if pick else INK, anchor="end", bold=True)
        f.rect(190, y, speed * 68, 52, SPM[0] if pick else "#94A3B8", r=6)
        f.text(190 + speed * 68 + 12, y + 33, f"{speed}", 18, INK, anchor="start", bold=True)
        f.rect(640, y, gates / 180, 52, SPM[0] if pick else "#94A3B8", r=6)
        f.text(640 + gates / 180 + 12, y + 33, f"{gates:,}", 18, INK, anchor="start", bold=True)
    note(f, 396, "从 2 到 4，速度快一倍。从 4 到 8，只快了 17%，却要多 40% 的逻辑门")
    f.save("ch26_banks")


for draw in (ch26_users, ch26_address, ch26_unaligned, ch26_collision, ch26_banks):
    draw()
