from figlib import *

W = 1000


def note(f, y, text, h=46, size=16):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    rows = text.split("\n")
    for i, row in enumerate(rows):
        f.text(f.w / 2, y + h / 2 + 6 + (i - (len(rows) - 1) / 2) * 25, row, size, INK)


def ch21_size():
    f = Fig(W, 470, "放大 357 倍", "同一种结构，同一个编译器。正方形的面积就是参数量")
    side = 300
    f.rect(60, 96, side, side, MXU[1], MXU[0], r=6)
    f.text(210, 236, "GPT-2 small", 22, MXU[0], bold=True)
    f.text(210, 268, "124,439,808 个参数", 17, INK)
    small = side / (357 ** 0.5)
    f.rect(400, 96 + side - small, small, small, SPM[0], r=2)
    f.text(400 + small / 2, 96 + side + 28, "mini GPT", 16, SPM[0], bold=True)
    rows = [("", "mini GPT", "GPT-2"), ("层", "3", "12"), ("头", "4", "12"), ("宽度", "96", "768"),
            ("词汇", "65", "50,257"), ("最长文字", "64", "1,024"), ("文件大小", "1.4 MB", "498 MB")]
    for i, (a, b, c) in enumerate(rows):
        y = 120 + i * 42
        head = i == 0
        f.text(520, y, a, 17, SOFT, anchor="start")
        f.text(760, y, b, 17, SPM[0] if head else INK, bold=head, anchor="end")
        f.text(940, y, c, 17, MXU[0] if head else INK, bold=head, anchor="end")
        if i:
            f.line(520, y - 28, 940, y - 28)
    f.save("ch21_size")


def ch21_bpe():
    f = Fig(W, 560, "BPE：从字母开始，一步一步合并", "每次选「编号最小」的那一对，因为编号小的比较常见")
    steps = [(["␣", "l", "o", "w", "e", "s", "t"], (4, 5), "e ＋ s 是第 19 号"),
             (["␣", "l", "o", "w", "es", "t"], (0, 1), "␣ ＋ l 是第 45 号"),
             (["␣l", "o", "w", "es", "t"], (1, 2), "o ＋ w 是第 67 号"),
             (["␣l", "ow", "es", "t"], (2, 3), "es ＋ t 是第 140 号"),
             (["␣l", "ow", "est"], (0, 1), "␣l ＋ ow 是第 1622 号"),
             (["␣low", "est"], (0, 1), "␣low ＋ est 是第 8761 号"),
             (["␣lowest"], None, "一个 token")]
    for r, (parts, pair, text) in enumerate(steps):
        y = 92 + r * 58
        x = 60
        for i, p in enumerate(parts):
            w = 62 * len(p) + 8 * (len(p) - 1)
            hot = pair is not None and i in pair
            pal = RED if hot else (SPM if pair is None else VPU)
            f.box(x, y, w, 44, p, pal, 21, solid=pair is None)
            x += w + 8
        f.text(600, y + 29, text, 17, SPM[0] if pair is None else INK, anchor="start", bold=pair is None)
    note(f, 502, "␣ 代表空格。英文单词前面的空格，也是 token 的一部分")
    f.save("ch21_bpe")


def ch21_chip():
    f = Fig(W, 470, "同一种芯片，换大一号", "指令集不变，编译器不变，只改 HwConfig 里的数字")
    f.rect(40, 96, 300, 270, "white", DRAM[0], r=14)
    f.text(190, 126, "以前的芯片", 18, DRAM[0], bold=True)
    f.box(150, 150, 80, 80, "16×16", MXU, 16, solid=True)
    f.box(110, 244, 160, 40, "SPM 32 KB", SPM, 15)
    f.box(130, 296, 120, 40, "VPU 16", VPU, 15)
    f.rect(340, 260, 32, 7, DMA[0])
    f.text(356, 296, "8 B", 15, DMA[0], bold=True)
    f.rect(420, 96, 470, 270, "white", MXU[0], r=14)
    f.text(655, 126, "这一章的芯片", 18, MXU[0], bold=True)
    f.box(446, 144, 200, 200, "MXU 64×64", MXU, 20, solid=True, sub="每周期 4,096 次乘加")
    f.box(664, 144, 200, 118, "SPM 1 MB", SPM, 19)
    f.box(664, 274, 200, 70, "VPU 64", VPU, 18)
    f.rect(890, 200, 76, 56, DMA[0])
    f.text(928, 234, "DRAM", 16, "white", bold=True)
    f.text(928, 280, "64 B", 17, DMA[0], bold=True)
    f.text(928, 304, "每周期", 14, SOFT)
    note(f, 388, "乘加能力 16 倍，SPM 32 倍，DRAM 带宽 8 倍")
    f.save("ch21_chip")


def ch21_nearest():
    f = Fig(W, 460, "D 需要等 A 吗？", "四条指令先后使用同一块内存")
    pos = {"A": (110, 200), "B": (350, 200), "C": (590, 200), "D": (830, 200)}
    f.arrow([(200, 180), (200, 116), (870, 116), (870, 176)], RED[0], 2.2, dash="7 6")
    f.text(535, 106, "D 等 A：不用记，已经保证了", 16, RED[0], bold=True)
    names = [("A", "写入", DMA), ("B", "读取", MXU), ("C", "写入", DMA), ("D", "读取", MXU)]
    for (n, act, pal) in names:
        x, y = pos[n]
        f.box(x - 60, y - 24, 140, 78, n, pal, 24, sub=act + "　0x100–0x1FF")
    for a, b in (("A", "B"), ("B", "C"), ("C", "D")):
        f.arrow([(pos[a][0] + 80, 214), (pos[b][0] - 64, 214)], SPM[0], 2.8)
    f.rect(32, 290, 936, 64, SPM[1], SPM[0], r=10)
    f.text(500, 329, "D 等 C，C 等 B，B 等 A。C 写过整块之后，A 和 B 的记录就可以丢掉", 18, INK, bold=True)
    note(f, 374, "以前：16,604 条指令两两比较，大约 1.4 亿次\n现在：每块内存只记得最近的几个使用者", 70)
    f.save("ch21_nearest")


def ch21_compile_time():
    f = Fig(W, 420, "编译时间：15.3 秒 → 1.3 秒", "GPT-2 的 prefill 程序，16,604 条指令。产生的程序完全相同")
    rows = [("切块搜索", 7.0, 0.5), ("指令调度", 6.5, 0.1), ("其他", 1.8, 0.7)]
    f.rect(250, 86, 18, 18, RED[0], r=3)
    f.text(276, 101, "以前", 16, INK, anchor="start")
    f.rect(350, 86, 18, 18, SPM[0], r=3)
    f.text(376, 101, "现在", 16, INK, anchor="start")
    for i, (name, a, b) in enumerate(rows):
        y = 128 + i * 74
        f.text(226, y + 34, name, 18, INK, bold=True, anchor="end")
        f.rect(244, y, 84 * a, 25, RED[0], r=3)
        f.rect(244, y + 27, max(84 * b, 3), 25, SPM[0], r=3)
        f.text(244 + 84 * a + 12, y + 19, f"{a:g} 秒", 16, INK, anchor="start")
        f.text(244 + 84 * b + 12, y + 46, f"{b:g} 秒", 16, INK, anchor="start")
    note(f, 356, "三个办法：相同的层只搜索一次、明显不可能的先跳过、只记最近的依赖")
    f.save("ch21_compile_time")


for draw in (ch21_size, ch21_bpe, ch21_chip, ch21_nearest, ch21_compile_time):
    draw()
