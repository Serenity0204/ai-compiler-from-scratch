from figlib import *


def note(f, y, text, h=46, size=15):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    f.text(f.w / 2, y + h / 2 + 5, text, size, INK)


def ch18_softmax():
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
    f.save("ch18_softmax")


ch18_softmax()
