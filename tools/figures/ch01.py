from figlib import *


def strides():
    f = Fig(1100, 440, "二维的表格，一维的内存", "stride = 某个下标加 1 时，要在内存里跳过几格")
    pals = [VPU, DMA]
    cx, cy, s = 90, 150, 74
    for r in range(2):
        f.text(cx - 24, cy + r * s + 44, f"i={r}", 14, SOFT, mono=True)
        for c in range(3):
            hot = (r, c) == (1, 2)
            f.rect(cx + c * s, cy + r * s, s - 6, s - 6, pals[r][0] if hot else pals[r][1], pals[r][0], r=6, sw=3 if hot else 1.6)
            f.text(cx + c * s + 34, cy + r * s + 43, r * 3 + c, 24, "white" if hot else INK, bold=True)
            if r == 0:
                f.text(cx + c * s + 34, cy - 14, f"j={c}", 14, SOFT, mono=True)
    f.text(cx + 108, 330, "我们脑中的样子：shape = [2, 3]", 15, INK, bold=True)
    f.arrow([(336, 222), (404, 222)], INK, 3)
    mx, my, m = 440, 180, 100
    for k in range(6):
        r = k // 3
        hot = k == 5
        f.rect(mx + k * m, my, m - 6, 78, pals[r][0] if hot else pals[r][1], pals[r][0], r=6, sw=3 if hot else 1.6)
        f.text(mx + k * m + 47, my + 48, k, 24, "white" if hot else INK, bold=True)
        f.text(mx + k * m + 47, my + 98, f"[{k}]", 13, SOFT, mono=True)
    # stride 3 and stride 1 jumps
    f.arrow([(mx + 47, my - 4), (mx + 47, my - 42), (mx + 3 * m + 47, my - 42), (mx + 3 * m + 47, my - 5)], DMA[0], 2.6)
    f.text(mx + 1.5 * m + 47, my - 52, "i 加 1：跳 3 格（stride[0] = 3）", 15, DMA[0], bold=True)
    f.arrow([(mx + 3 * m + 60, my - 4), (mx + 3 * m + 60, my - 22), (mx + 4 * m + 47, my - 22), (mx + 4 * m + 47, my - 5)], VPU[0], 2.2)
    f.text(mx + 4 * m + 66, my - 16, "j 加 1：跳 1 格", 14, VPU[0], bold=True, anchor="start")
    f.text(mx + 297, 330, "内存真正的样子：一条长长的格子", 15, INK, bold=True)
    f.rect(90, 362, 950, 50, "#F1F5F9", r=10)
    f.text(565, 393, "m[1][2]  →  1 × stride[0] + 2 × stride[1]  =  1×3 + 2×1  =  5", 17, INK, mono=True, bold=True)
    f.save("ch01_strides")


def layouts():
    f = Fig(1100, 560, "同一张图片，两种排法：NCHW 与 NHWC", "2×3 像素、3 个通道（红、绿、蓝）。数字是像素编号")
    rgb = [("#DC2F45", "R"), ("#0E9F6E", "G"), ("#0284C7", "B")]
    for ch in (2, 1, 0):
        ox, oy = 70 + ch * 34, 128 + ch * 34
        for p in range(6):
            f.rect(ox + (p % 3) * 54, oy + (p // 3) * 54, 52, 52, rgb[ch][0], "white", r=4)
            if ch == 0:
                f.text(ox + (p % 3) * 54 + 26, oy + (p // 3) * 54 + 34, p, 19, "white", bold=True)
        if ch > 0:  # only the lower right corner of this layer is visible
            f.text(ox + 146, oy + 100, rgb[ch][1], 14, "white", bold=True)
        else:
            f.text(ox + 9, oy + 16, "R", 14, "white", bold=True)
    f.text(186, 336, "3 层叠在一起", 15, INK, bold=True)
    f.text(186, 358, "H=2, W=3, C=3", 13, SOFT, mono=True)

    def tape(y, order, name, desc):
        f.text(370, y - 16, name, 18, INK, anchor="start", bold=True)
        f.text(440, y - 16, desc, 14, SOFT, anchor="start")
        for k, (ch, p) in enumerate(order):
            f.rect(370 + k * 38, y, 35, 48, rgb[ch][0], r=4)
            f.text(370 + k * 38 + 17.5, y + 31, p, 17, "white", bold=True)

    tape(150, [(c, p) for c in range(3) for p in range(6)], "NCHW", "PyTorch 默认：先放完整层红，再放整层绿，再放蓝")
    tape(290, [(c, p) for p in range(6) for c in range(3)], "NHWC", "加速器喜欢：同一个像素的所有通道放在一起")
    f.rect(366, 286, 118, 56, "none", INK, r=6, sw=3)
    f.arrow([(425, 382), (425, 346)], INK, 2.4)
    f.text(370, 404, "MXU 每个 cycle 要「一个像素的 16 个通道」：在 NHWC 里正好是连续的一段，一次就能取走", 14, INK, anchor="start")
    f.rect(70, 440, 970, 92, "#F1F5F9", r=10)
    f.text(96, 474, "index(h, w, c) = h × stride_h + w × stride_w + c × stride_c", 16, INK, anchor="start", bold=True, mono=True)
    f.text(96, 508, "NCHW：stride_h=3, stride_w=1, stride_c=6        NHWC：stride_h=9, stride_w=3, stride_c=1", 14, SOFT, anchor="start", mono=True)
    f.save("ch01_layouts")


def graph():
    f = Fig(1100, 560, "计算图：圆角框是操作，椭圆是数据", "左边是图，右边是编译器打印出来的 IR（略作简化）。相同颜色就是同一个 Node")

    def value(x, y, name, shape, const=False):
        pal = GOLD if const else DRAM
        f.raw(f'<ellipse cx="{x}" cy="{y}" rx="62" ry="24" fill="{pal[1]}" stroke="{pal[0]}" stroke-width="1.6"/>')
        f.text(x, y + 1, name, 15, INK, bold=True, mono=True)
        f.text(x, y + 16, shape, 10, SOFT, mono=True)

    value(230, 122, "%x", "1,8,16,16")
    value(86, 212, "@w", "8,8,3,3", True)
    value(86, 268, "@b", "8", True)
    f.box(166, 208, 128, 50, "Conv2D", MXU, 16, r=14, solid=True)
    f.arrow([(230, 147), (230, 205)])
    f.arrow([(149, 218), (163, 224)])
    f.arrow([(148, 262), (163, 248)])
    value(230, 308, "%conv", "1,8,16,16")
    f.arrow([(230, 259), (230, 281)])
    f.box(166, 360, 128, 44, "Add", VPU, 16, r=14, solid=True)
    f.arrow([(230, 333), (230, 357)])
    f.arrow([(293, 122), (372, 122), (372, 382), (297, 382)], RED[0], 2.6)
    f.text(384, 250, "残差：", 14, RED[0], anchor="start", bold=True)
    f.text(384, 272, "%x 有两个", 14, RED[0], anchor="start", bold=True)
    f.text(384, 294, "使用者", 14, RED[0], anchor="start", bold=True)
    value(230, 446, "%sum", "1,8,16,16")
    f.arrow([(230, 405), (230, 419)])
    f.box(166, 490, 128, 40, "Relu", SPM, 16, r=14, solid=True)
    f.arrow([(230, 471), (230, 487)])
    f.arrow([(297, 510), (346, 510)])
    value(410, 510, "%y", "1,8,16,16")

    f.rect(506, 100, 562, 236, "#0F172A", r=12)
    rows = [("graph residual_block {", "#CBD5E1"), ("  input  %x : f32[1, 8, 16, 16]", "#CBD5E1"),
            ("  %conv = Conv2D(%x, @w, @b) stride=1 pad=1", "#C4B5FD"), ("  %sum  = Add(%conv, %x)", "#7DD3FC"),
            ("  %y    = Relu(%sum)", "#6EE7B7"), ("  return %y", "#CBD5E1"), ("}", "#CBD5E1")]
    for i, (t, c) in enumerate(rows):
        f.text(530, 136 + i * 29, t, 16, c, anchor="start", mono=True)

    f.rect(506, 356, 562, 174, "white", LINE, r=12)
    f.text(530, 386, "在 C++ 里就是两个 vector，用整数编号互相指", 15, INK, anchor="start", bold=True)
    names = ["%x", "@w", "@b", "%conv", "%sum", "%y"]
    f.text(530, 424, "values", 14, SOFT, anchor="start", mono=True)
    for i, n in enumerate(names):
        pal = GOLD if n[0] == "@" else DRAM
        f.box(600 + i * 74, 402, 70, 34, n, pal, 13, mono=True, r=4)
        f.text(635 + i * 74, 452, i, 12, SOFT, mono=True)
    f.text(530, 492, "nodes", 14, SOFT, anchor="start", mono=True)
    for i, (n, sub, pal) in enumerate([("Conv2D", "{0,1,2} → 3", MXU), ("Add", "{3,0} → 4", VPU), ("Relu", "{4} → 5", SPM)]):
        f.rect(600 + i * 148, 466, 144, 46, pal[1], pal[0], r=6)
        f.text(672 + i * 148, 485, n, 13, pal[0], bold=True)
        f.text(672 + i * 148, 503, sub, 13, INK, mono=True)
    f.save("ch01_graph")


def ssa():
    f = Fig(1100, 400, "为什么每个值只能定义一次（SSA）", "Static Single Assignment，静态单赋值：几乎所有现代编译器的共同约定")
    f.rect(32, 96, 500, 276, "white", RED[0], r=14)
    f.text(282, 128, "变量可以重复赋值", 17, RED[0], bold=True)
    for i, t in enumerate(["x = Conv(x)", "x = Relu(x)", "z = Add(x, x)"]):
        f.rect(66, 150 + i * 48, 210, 36, RED[1], r=6)
        f.text(82, 174 + i * 48, t, 16, INK, anchor="start", mono=True)
    f.lines(300, 172, ["这里的 x 是哪一个 x？", "", "要从头追踪每次赋值才知道。", "想移动或删除一行？", "得先证明中间没人改过 x。"], 14, 26, anchor="start", color=INK)
    f.text(282, 348, "每个优化都要先当侦探", 15, RED[0], bold=True)
    f.rect(568, 96, 500, 276, "white", SPM[0], r=14)
    f.text(818, 128, "每个值只定义一次", 17, SPM[0], bold=True)
    for i, t in enumerate(["%1 = Conv(%0)", "%2 = Relu(%1)", "%3 = Add(%2, %2)"]):
        f.rect(602, 150 + i * 48, 210, 36, SPM[1], r=6)
        f.text(618, 174 + i * 48, t, 16, INK, anchor="start", mono=True)
    f.lines(836, 172, ["名字就是身份，永不改变。", "", "「%2 是谁算的？」查一次就好。", "「%1 还有人用吗？」数一数。", "没人用，就能放心删掉。"], 14, 26, anchor="start", color=INK)
    f.text(818, 348, "第 04 章的优化都会变得很短", 15, SPM[0], bold=True)
    f.save("ch01_ssa")


strides()
layouts()
graph()
ssa()
