from figlib import *

W = 1000


def note(f, y, text, h=46, size=16):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    f.text(f.w / 2, y + h / 2 + 6, text, size, INK)


def ch28_channels():
    f = Fig(W, 500, "AXI4 有五条独立的通道", "每条都有自己的 valid 和 ready，可以同时传东西")
    f.rect(40, 100, 190, 300, DMA[1], DMA[0], r=14, sw=2.4)
    f.lines(135, 238, ["DMA", "（master，", "提出要求的人）"], 17, 28, bold=False)
    f.rect(770, 100, 190, 300, DRAM[1], DRAM[0], r=14, sw=2.4)
    f.lines(865, 238, ["DRAM", "（slave，", "回答的人）"], 17, 28)
    rows = [("ar", "我要读：从哪里开始，几拍", 1, SPM), ("r", "数据，一次 8 个字节", 0, SPM),
            ("aw", "我要写：从哪里开始，几拍", 1, RED), ("w", "数据，还有哪些字节有效", 1, RED), ("b", "写好了", 0, RED)]
    for i, (name, what, out, pal) in enumerate(rows):
        y = 132 + i * 56
        pts = [(236, y), (764, y)] if out else [(764, y), (236, y)]
        f.arrow(pts, pal[0], 3)
        f.text(262, y - 9, name, 18, pal[0], anchor="start", bold=True, mono=True)
        f.text(520, y - 9, what, 16, INK)
    f.text(135, 432, "读用两条", 16, SPM[0], bold=True)
    f.text(865, 432, "写用三条", 16, RED[0], bold=True)
    note(f, 446, "地址和数据分开走，所以可以先送出好几个地址，再慢慢收数据")
    f.save("ch28_channels")


def ch28_burst():
    f = Fig(W, 430, "5000 个字节，切成三个 burst", "从地址 3000 开始。碰到 2048 的倍数就切开")
    x = lambda a: 60 + (a - 2048) / (8192 - 2048) * 880
    for a in (2048, 4096, 6144, 8192):
        f.line(x(a), 106, x(a), 250, RED[0] if a % 4096 == 0 else SOFT, 2.4 if a % 4096 == 0 else 1.6, "6 5")
        f.text(x(a), 98, f"{a:,}", 15, RED[0] if a % 4096 == 0 else SOFT, bold=a % 4096 == 0)
    parts = [(3000, 4096, 137), (4096, 6144, 256), (6144, 8000, 232)]
    for i, (a, b, n) in enumerate(parts):
        f.box(x(a) + 3, 132, x(b) - x(a) - 6, 82, f"第 {i + 1} 个", [SPM, MXU, VPU][i], 18, sub=f"{n} 拍", solid=True)
    f.text(x(3000), 238, "3,000", 15, INK, bold=True)
    f.text(x(8000), 238, "8,000", 15, INK, bold=True)
    f.box(60, 278, 420, 62, "规则 1：一个 burst 最多 256 拍", SPM, 17)
    f.box(520, 278, 420, 62, "规则 2：不能跨过 4,096 的倍数", RED, 17)
    note(f, 362, "256 × 8 = 2,048，而 4,096 也是 2,048 的倍数。切一次，两条规则都满足")
    f.save("ch28_burst")


def ch28_unaligned():
    f = Fig(W, 520, "从地址 1005 读 20 个字节", "总线一次给 8 个字节，而且只从 8 的倍数开始")
    x0, c = 180, 96
    for col in range(8):
        f.text(x0 + col * c + 45, 108, f"+{col}", 14, SOFT)
    for row in range(4):
        y = 120 + row * 58
        f.text(x0 - 20, y + 32, f"地址 {1000 + row * 8}", 15, SOFT, anchor="end")
        for col in range(8):
            n = row * 8 + col
            used = 5 <= n < 25
            pal = [SPM, MXU, VPU, DMA][row]
            f.rect(x0 + col * c, y, 90, 50, pal[1] if used else "#F8FAFC", pal[0] if used else LINE, r=7)
            f.text(x0 + col * c + 45, y + 32, n, 17, INK if used else "#CBD5E1", bold=used)
    f.text(32, 392, "SPM，从 200 开始", 16, INK, anchor="start", bold=True)
    at = 60
    for row, n in enumerate((3, 8, 8, 1)):
        w = max(n * 44, 76) - 6
        f.box(at, 404, w, 48, f"{n} 个", [SPM, MXU, VPU, DMA][row], 16, solid=True)
        at += w + 6
    note(f, 466, "4 拍，写 4 次 SPM：3 + 8 + 8 + 1 = 20 个字节")
    f.save("ch28_unaligned")


def ch28_waiting():
    f = Fig(W, 540, "先送出好几个要求，再慢慢等", "读 3 行，每行 3 拍。DRAM 要想一下才能回答")
    for k, (y0, title, gap) in enumerate(((104, "一次只问一个", 1), (300, "一次问三个", 0))):
        f.text(32, y0 + 8, title, 17, RED[0] if gap else SPM[0], anchor="start", bold=True)
        for i in range(3):
            y = y0 + 22 + i * 44
            s = 60 + (i * 276 if gap else i * 24)
            pal = [MXU, VPU, DMA][i]
            f.box(s, y, 22, 36, "", pal, solid=True)
            data = 60 + 24 + 160 + (i * 276 if gap else i * 88)
            f.rect(s + 24, y, data - s - 26, 36, "#F1F5F9", LINE, r=6)
            f.text((s + 24 + data) / 2, y + 24, "等待", 14, SOFT)
            for b in range(3):
                f.box(data + b * 29, y, 27, 36, "", pal, solid=True)
        end = 60 + 24 + 160 + (2 * 276 if gap else 2 * 88) + 88
        f.line(end, y0 + 14, end, y0 + 160, INK, 1.6, "4 4")
        f.text(end + 12 if not gap else end - 10, y0 + 6, "完成", 15, INK, anchor="start" if not gap else "end", bold=True)
    f.arrow([(60, 474), (940, 474)], SOFT)
    f.text(930, 462, "时间", 14, SOFT, anchor="end")
    note(f, 484, "等待的时间重叠在一起。64 行、每行 24 字节：1,733 个周期 → 242 个周期")
    f.save("ch28_waiting")


def ch28_split():
    f = Fig(W, 440, "哪些用 SystemVerilog，哪些用 C++？", "会变成芯片的用 SystemVerilog，芯片外面的用 C++")
    f.rect(40, 96, 560, 240, "#FFFFFF", MXU[0], r=14, sw=2.4)
    f.text(60, 124, "芯片（SystemVerilog，可以合成）", 16, MXU[0], anchor="start", bold=True)
    f.box(70, 150, 150, 70, "MXU", MXU, 18)
    f.box(70, 240, 150, 70, "VPU", VPU, 18)
    f.box(260, 150, 130, 160, "SPM", SPM, 19)
    f.box(430, 150, 140, 160, "DMA", DMA, 19, solid=True, sub="AXI4 master")
    f.box(740, 150, 210, 160, "DRAM", DRAM, 19, sub="C++，AXI4 slave")
    f.arrow([(574, 210), (736, 210)], INK, 2.6)
    f.arrow([(736, 250), (574, 250)], INK, 2.6)
    f.text(655, 198, "AXI4", 17, INK, bold=True)
    f.text(845, 336, "延迟、停顿都可以随意调", 15, SOFT)
    note(f, 370, "真正的 DRAM 是另外买来的芯片，我们本来就不会去做它")
    f.save("ch28_split")


for draw in (ch28_channels, ch28_burst, ch28_unaligned, ch28_waiting, ch28_split):
    draw()
