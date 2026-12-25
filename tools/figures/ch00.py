from figlib import *


def journey():
    f = Fig(1200, 500, "一个模型的旅程：从 PyTorch 到芯片", "每一站都把程序改写得更接近硬件，但「算出来的答案」始终不变")
    pw, gap, x0, y0, ph = 208, 24, 32, 100, 300
    stages = [
        ("前端", "读进来，变成一张图", VPU, "第 01–03 章"),
        ("图优化 + 量化", "删掉废操作，换成整数", MXU, "第 04–05 章"),
        ("融合 + 内存 + 切块", "决定谁一起算、放哪里", SPM, "第 07–09 章"),
        ("指令 + 调度", "让三个引擎同时忙起来", DMA, "第 10–11 章"),
        ("Runtime + 芯片", "载入程序，算出答案", RED, "第 06、12 章"),
    ]
    for i, (name, sub, pal, ch) in enumerate(stages):
        x = x0 + i * (pw + gap)
        f.rect(x, y0, pw, ph, "white", pal[0], r=14, shadow=True)
        f.rect(x, y0, pw, 44, pal[0], r=14)
        f.rect(x, y0 + 24, pw, 20, pal[0], r=0)
        f.text(x + pw / 2, y0 + 29, name, 16, "white", bold=True)
        f.text(x + pw / 2, y0 + 252, sub, 14, INK)
        f.text(x + pw / 2, y0 + 279, ch, 13, pal[0], bold=True)
        if i:
            f.arrow([(x - gap + 2, y0 + ph / 2), (x - 3, y0 + ph / 2)], INK, 2.6)

    # 1: raw graph
    x = x0 + pw / 2
    for k, (t, pal) in enumerate([("Conv", VPU), ("BatchNorm", GOLD), ("Relu", VPU), ("Dropout", DRAM), ("Gemm", VPU)]):
        y = y0 + 58 + k * 34
        f.box(x - 54, y, 108, 24, t, pal, 13, bold=False, r=12)
        if k:
            f.arrow([(x, y - 10), (x, y - 1)], SOFT, 1.6)
    # 2: optimized, int8
    x += pw + gap
    for k, t in enumerate(["Conv", "Relu", "Gemm"]):
        y = y0 + 64 + k * 40
        f.box(x - 54, y, 108, 26, t, MXU, 13, bold=False, r=12)
        if k:
            f.arrow([(x, y - 14), (x, y - 1)], SOFT, 1.6)
    f.text(x, y0 + 200, "0.4172  →  53", 14, MXU[0], bold=True, mono=True)
    f.text(x, y0 + 219, "float32 变成 int8", 12, SOFT)
    # 3: group cut into tiles, memory blocks
    x += pw + gap
    f.rect(x - 84, y0 + 62, 74, 72, SPM[1], SPM[0], r=6)
    for k in (1, 2):
        f.line(x - 84, y0 + 62 + 24 * k, x - 10, y0 + 62 + 24 * k, SPM[0], 1.6, "4 3")
    f.text(x - 47, y0 + 153, "切成 tile", 12, SOFT)
    for bx, by, bw, bh, pal in [(8, 62, 34, 42, VPU), (44, 62, 42, 20, GOLD), (44, 84, 42, 50, MXU), (8, 106, 34, 28, RED)]:
        f.rect(x + bx, y0 + by, bw, bh, pal[1], pal[0], r=3)
    f.text(x + 47, y0 + 153, "内存地图", 12, SOFT)
    f.box(x - 84, y0 + 172, 170, 30, "Conv + Relu 一起算", SPM, 13, bold=False)
    # 4: timeline
    x += pw + gap
    rows = [("DMA", DMA, [(0, 26), (30, 24), (70, 34)]), ("MXU", MXU, [(28, 40), (72, 48)]), ("VPU", VPU, [(68, 18), (120, 14)])]
    for k, (n, pal, bars) in enumerate(rows):
        y = y0 + 72 + k * 42
        f.text(x - 92, y + 18, n, 12, pal[0], anchor="start", bold=True)
        f.rect(x - 58, y, 150, 26, "#F8FAFC", LINE, r=4, sw=1)
        for bx, bw in bars:
            f.rect(x - 56 + bx, y + 3, bw, 20, pal[0], r=3)
    f.arrow([(x - 58, y0 + 212), (x + 92, y0 + 212)], SOFT, 1.6)
    f.text(x + 18, y0 + 230, "时间", 12, SOFT)
    # 5: chip
    x += pw + gap
    for k in range(5):
        for sx in (-68, 56):
            f.rect(x + sx, y0 + 78 + k * 24, 12, 8, DRAM[0], r=2)
        f.rect(x - 50 + k * 22, y0 + 60, 8, 12, DRAM[0], r=2)
        f.rect(x - 50 + k * 22, y0 + 192, 8, 12, DRAM[0], r=2)
    f.rect(x - 58, y0 + 70, 116, 124, "#334155", r=8)
    f.box(x - 48, y0 + 80, 60, 60, "MXU", MXU, 13)
    f.box(x + 16, y0 + 80, 32, 60, "VPU", VPU, 11)
    f.box(x - 48, y0 + 146, 96, 38, "SPM", SPM, 13)
    f.text(x, y0 + 229, "答案：7", 14, RED[0], bold=True)

    f.rect(32, 424, 1136, 50, "#F1F5F9", r=10)
    f.text(600, 455, "Compile time（编译期）：前四站在你的电脑上只做一次    |    Run time（运行期）：最后一站，每来一张图片就做一次", 15, INK)
    f.save("ch00_journey")


def kitchen():
    f = Fig(1200, 640, "把加速器想成一间厨房", "上排是厨房，下排是我们的 TinyNPU。同一种颜色就是同一个角色，整套教程都用这组颜色")
    cols = [(32, 220), (276, 170), (470, 220), (714, 220), (958, 210)]
    pals = [DRAM, DMA, SPM, MXU, VPU]
    top = [("仓库冰箱", "很大，但在走廊另一头"), ("跑腿小弟", "一趟只能搬一点"), ("料理台", "很近，但很小"),
           ("大炉灶", "一次煎 256 份"), ("切菜板", "处理零碎的活")]
    bottom = [("DRAM", "放得下整个模型"), ("DMA", "每 cycle 搬 8 字节"), ("SPM", "只有 32 KB"),
              ("MXU", "16×16 乘加阵列"), ("VPU", "Add / Relu / Pool")]
    for (x, w), pal, a, b in zip(cols, pals, top, bottom):
        f.rect(x, 100, w, 210, "white", pal[0], r=14, shadow=True)
        f.text(x + w / 2, 266, a[0], 18, pal[0], bold=True)
        f.text(x + w / 2, 291, a[1], 13, SOFT)
        f.rect(x, 372, w, 150, pal[1], pal[0], r=14, sw=2.2)
        f.text(x + w / 2, 484, b[1], 14, INK)
        f.text(x + w / 2, 506, "", 13, SOFT)
        f.line(x + w / 2, 314, x + w / 2, 368, pal[0], 2, "5 5")
        f.text(x + w / 2, 456, b[0], 22, pal[0], bold=True)

    # fridge
    f.rect(92, 116, 100, 126, DRAM[1], DRAM[0], r=8)
    f.line(92, 160, 192, 160, DRAM[0], 2)
    f.rect(178, 130, 5, 20, DRAM[0], r=2)
    f.rect(178, 172, 5, 34, DRAM[0], r=2)
    for i, c in enumerate([RED[0], SPM[0], GOLD[0], VPU[0], MXU[0], DMA[0]]):
        f.circle(110 + (i % 3) * 24, 188 + (i // 3) * 30, 9, c)
    # runner
    f.circle(361, 138, 14, "#F7C9A0", DMA[0])
    f.raw(f'<path d="M361 152 L358 192 M358 192 L338 226 M358 192 L382 222 M360 164 L334 180 M360 164 L386 172" '
          f'stroke="{DMA[0]}" stroke-width="7" stroke-linecap="round" fill="none"/>')
    f.rect(382, 156, 34, 26, DMA[1], DMA[0], r=4)
    for k in range(3):
        f.line(296, 160 + k * 18, 322 - k * 6, 160 + k * 18, DMA[0], 2.5)
    # counter
    f.rect(490, 196, 180, 16, SPM[0], r=4)
    f.rect(504, 212, 12, 34, SPM[0], r=2)
    f.rect(644, 212, 12, 34, SPM[0], r=2)
    for i, c in enumerate([RED[0], GOLD[0], VPU[0]]):
        f.rect(506 + i * 52, 160, 42, 34, "white", c, r=6)
        f.circle(527 + i * 52, 177, 9, c)
    # stove
    f.rect(744, 126, 160, 116, "#312E81", r=10)
    for r in range(4):
        for c in range(5):
            f.circle(768 + c * 28, 146 + r * 25, 8.5, "#C4B5FD" if (r + c) % 2 else "#FBBF24")
    # board
    f.rect(986, 162, 154, 72, "#E9C89B", "#B98545", r=12)
    for i in range(6):
        f.rect(1004 + i * 13, 184, 9, 30, "#7CC47F", r=3)
    f.raw('<path d="M1094 134 L1106 134 L1106 206 L1088 206 Z" fill="#94A3B8" stroke="#475569"/>')
    f.rect(1093, 108, 14, 28, "#475569", r=3)

    # bottom: icons on top of the hardware boxes
    for i in range(12):
        f.rect(64 + i * 13, 392, 10, 30, DRAM[0], r=2, opacity=0.35 + 0.05 * i)
    f.arrow([(308, 407), (414, 407)], DMA[0], 5, both=True)
    for i in range(4):
        f.rect(522 + i * 30, 392, 26, 30, SPM[0], r=3)
    for r in range(3):
        for c in range(8):
            f.rect(774 + c * 13, 390 + r * 13, 10, 10, MXU[0], r=2)
    for i in range(8):
        f.rect(1012 + i * 13, 392, 9, 30, VPU[0], r=2)

    f.rect(32, 548, 1136, 66, "#F1F5F9", r=10)
    f.text(600, 575, "炉灶火力再大，食材没送到也只能空等。所以 AI 编译器的核心问题不是「怎么算」，而是：", 15, INK)
    f.text(600, 600, "什么时候搬哪些数据、放在台面哪个位置、让谁和谁同时工作。", 16, RED[0], bold=True)
    f.save("ch00_kitchen")


journey()
kitchen()
