from figlib import *

W = 1000
FAINT = "#94A3B8"


def note(f, y, text, h=46, size=16):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    rows = text.split("\n")
    for i, row in enumerate(rows):
        f.text(f.w / 2, y + h / 2 + 6 + (i - (len(rows) - 1) / 2) * 25, row, size, INK)


def ch20_why():
    f = Fig(W, 500, "写第 5 个字，要算多少？", "每一格是一个 token 的 K 和 V。红色：现在计算。灰色：以前算过，直接拿来用")
    words = ["今", "天", "天", "气", "很"]
    for k, (title, pal) in enumerate([("没有 cache：每次全部重算", RED), ("有 cache：只算新的那一个", SPM)]):
        x = 32 + k * 474
        f.rect(x, 92, 462, 318, "white", pal[0], r=14)
        f.text(x + 231, 124, title, 18, pal[0], bold=True)
        for step in range(3):
            n = step + 3
            y = 152 + step * 66
            f.text(x + 24, y + 30, f"第 {step + 1} 次", 15, SOFT, anchor="start")
            for i in range(n):
                new = k == 0 or i == n - 1
                p = RED if new else DRAM
                f.box(x + 92 + i * 56, y, 50, 48, words[i], p, 19, solid=new)
            f.text(x + 440, y + 30, f"算 {n if k == 0 else 1} 个", 16, RED[0] if k == 0 else SPM[0], bold=True, anchor="end")
        total = "3 ＋ 4 ＋ 5 ＝ 12 个" if k == 0 else "1 ＋ 1 ＋ 1 ＝ 3 个"
        f.text(x + 231, 388, total, 18, INK, bold=True)
    note(f, 428, "前面的 token 看不到后面，所以新的字不会改变旧的 K 和 V")
    f.save("ch20_why")


def ch20_layout():
    f = Fig(W, 560, "新的一格写在哪里？", "4 个 token 的空间、每个 token 2 个特征。现在 position ＝ 2，前两个 token 已经在里面")
    f.text(250, 112, "K 的 cache：一个 token 是一行", 17, VPU[0], bold=True)
    f.text(750, 112, "Vᵀ 的 cache：一个 token 是一列", 17, GOLD[0], bold=True)
    for r in range(4):
        f.text(118, 164 + r * 60, f"t{r}", 16, RED[0] if r == 2 else SOFT, bold=r == 2, anchor="end", mono=True)
        for c in range(2):
            fill, line = (VPU[1], VPU[0]) if r < 2 else ((RED[1], RED[0]) if r == 2 else ("white", LINE))
            f.rect(134 + c * 116, 132 + r * 60, 110, 54, fill, line, r=6)
            f.text(189 + c * 116, 166 + r * 60, f"+{r * 2 + c}", 18, INK if r < 3 else FAINT, bold=r == 2, mono=True)
    for t in range(4):
        f.text(590 + t * 106, 146, f"t{t}", 16, RED[0] if t == 2 else SOFT, bold=t == 2, mono=True)
        for d in range(2):
            fill, line = (GOLD[1], GOLD[0]) if t < 2 else ((RED[1], RED[0]) if t == 2 else ("white", LINE))
            f.rect(540 + t * 106, 162 + d * 60, 100, 54, fill, line, r=6)
            f.text(590 + t * 106, 196 + d * 60, f"+{d * 4 + t}", 18, INK if t < 3 else FAINT, bold=t == 2, mono=True)
    f.text(750, 318, "第 0 个特征在上排，第 1 个特征在下排", 15, SOFT)
    f.rect(32, 392, 462, 92, "white", VPU[0], r=12)
    f.text(263, 426, "地址 ＝ 开头 ＋ position × 2", 18, VPU[0], bold=True)
    f.text(263, 460, "2 × 2 ＝ 4，写到 +4、+5（一段）", 16, INK)
    f.rect(506, 392, 462, 92, "white", GOLD[0], r=12)
    f.text(737, 426, "地址 ＝ 开头 ＋ position × 1", 18, GOLD[0], bold=True)
    f.text(737, 460, "2 × 1 ＝ 2，写到 +2、+6（两段）", 16, INK)
    f.text(500, 526, "指令永远一样，只有 position 每次加 1", 17, INK, bold=True)
    f.save("ch20_layout")


def ch20_programs():
    f = Fig(W, 560, "两个程序，共用一块 DRAM", "prefill 负责读，decode 负责写")
    f.rect(32, 92, 330, 190, VPU[1], VPU[0], r=14)
    f.text(197, 126, "prefill", 22, VPU[0], bold=True)
    for i, s in enumerate(["一次读 16 个 token", "只把 cache 填满，不算分数", "平均一个 token：4,156 周期"]):
        f.text(197, 164 + i * 32, s, 16, INK)
    f.rect(32, 306, 330, 190, MXU[1], MXU[0], r=14)
    f.text(197, 340, "decode", 22, MXU[0], bold=True)
    for i, s in enumerate(["一次一个 token", "输出下一个字的分数", "一个 token：66,167 周期"]):
        f.text(197, 378 + i * 32, s, 16, INK)
    f.rect(560, 92, 408, 404, "white", DRAM[0], r=14)
    f.text(764, 124, "DRAM", 19, DRAM[0], bold=True)
    f.box(584, 142, 360, 116, "权重与表格", DRAM, 18, sub="403,664 字节，只存一份")
    f.box(584, 270, 360, 104, "KV cache", GOLD, 18, sub="36,864 字节，每次执行之后都留着")
    f.box(584, 386, 360, 92, "中间结果", SPM, 18, sub="9,216 字节，用完就可以盖掉")
    f.arrow([(560, 190), (366, 190)], DRAM[0], 2.4)
    f.text(462, 180, "读权重", 15, SOFT)
    f.arrow([(362, 250), (440, 250), (440, 310), (580, 310)], GOLD[0], 2.8)
    f.text(505, 300, "写 K、V", 15, GOLD[0], bold=True)
    f.arrow([(584, 346), (470, 346), (470, 380), (366, 380)], GOLD[0], 2.8, both=True)
    f.text(462, 404, "读全部", 15, GOLD[0], bold=True)
    f.text(462, 426, "写一格", 15, GOLD[0], bold=True)
    f.text(500, 532, "权重存两份会多 40 万字节。编译器一起编译这两张图，相同的内容只放一次", 16, INK)
    f.save("ch20_programs")


def ch20_timeline():
    f = Fig(W, 440, "从提示到回答", "提示有 40 个 token。前 39 个用 prefill，最后一个交给 decode")
    x = 40
    for i, (t, p) in enumerate([("0–15", "0"), ("16–31", "16"), ("32–38", "32")]):
        f.box(x, 130, 150, 78, f"token {t}", VPU, 17, sub=f"position ＝ {p}")
        x += 158
    f.rect(356 + 72, 214, 78, 8, RED[1], RED[0], r=3)
    f.text(431, 246, "9 个空位，补 0", 15, RED[0], bold=True)
    for i, t in enumerate(["39", "40", "41", "42"]):
        f.box(x + 10 + i * 112, 130, 104, 78, f"token {t}", MXU, 17, solid=i == 0, sub=f"position ＝ {t}")
        f.arrow([(x + 63 + i * 112, 208), (x + 63 + i * 112, 262)], SPM[0], 2.4)
        f.box(x + 22 + i * 112, 266, 82, 42, ["第 1 字", "第 2 字", "第 3 字", "第 4 字"][i], SPM, 15)
    f.text(272, 116, "prefill", 18, VPU[0], bold=True)
    f.text(x + 233, 116, "decode", 18, MXU[0], bold=True)
    note(f, 340, "补 0 的地方也会写进 cache（position 39 到 47），但 softmax 不会看到它们\n之后 decode 会用真正的 K 和 V 盖过去", 74)
    f.save("ch20_timeline")


def ch20_speed():
    f = Fig(W, 400, "计算少了 64 倍，却只快 3 倍", "每写一个字，和没有 cache 相比改善了几倍")
    for i, (name, v, pal) in enumerate([("乘加次数", 64.0, MXU), ("DRAM 流量", 2.6, DMA), ("周期", 3.0, SPM)]):
        y = 104 + i * 66
        f.text(190, y + 30, name, 18, INK, bold=True, anchor="end")
        f.rect(206, y, 640 * v / 64, 44, pal[0], r=4)
        f.text(206 + 640 * v / 64 + 14, y + 30, f"{v:g} 倍", 19, INK, bold=True, anchor="start")
    note(f, 312, "权重不会因为只算一个 token 就变少：每次都要把 40 万字节全部读一遍\n周期跟着 DRAM 流量走，而不是跟着计算量走", 74)
    f.save("ch20_speed")


for draw in (ch20_why, ch20_layout, ch20_programs, ch20_timeline, ch20_speed):
    draw()
