from figlib import *

W = 1000


def note(f, y, text, h=46, size=16):
    f.rect(32, y, f.w - 64, h, "#F1F5F9", r=10)
    rows = text.split("\n")
    for i, row in enumerate(rows):
        f.text(f.w / 2, y + h / 2 + 6 + (i - (len(rows) - 1) / 2) * 25, row, size, INK)


def wave_bit(f, x, y, bits, step, color, h=26):
    """A signal that is 0 or 1, drawn as a line. bits: one value per cycle."""
    points, last = [], None
    for i, b in enumerate(bits):
        level = y - h if b else y
        if last is not None and last != level:
            points.append((x + i * step, last))
        points.append((x + i * step, level))
        last = level
    points.append((x + len(bits) * step, last))
    d = " ".join(f"{'M' if i == 0 else 'L'}{a} {b}" for i, (a, b) in enumerate(points))
    f.raw(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.6"/>')


def clock(f, x, y, cycles, step, h=26):
    # The rising edge is at the end of a cycle: that is when the registers change.
    points = [(x, y - h)]
    for i in range(cycles):
        a = x + i * step
        points += [(a + step / 2, y - h), (a + step / 2, y), (a + step, y), (a + step, y - h)]
    d = " ".join(f"{'M' if i == 0 else 'L'}{a} {b}" for i, (a, b) in enumerate(points))
    f.raw(f'<path d="{d}" fill="none" stroke="{SOFT}" stroke-width="2.2"/>')


def wave_words(f, x, y, words, step, pal, h=30, size=15):
    for i, w in enumerate(words):
        f.rect(x + i * step + 2, y - h, step - 4, h, pal[1] if w != "" else "#F1F5F9", pal[0] if w != "" else LINE, r=6)
        f.text(x + (i + 0.5) * step, y - h / 2 + 5, w, size, mono=True)


def ch24_worlds():
    f = Fig(W, 470, "同一件事，两种世界", "把四个数字各自乘以 2")
    f.rect(32, 92, 452, 300, "white", DRAM[0], r=14)
    f.text(258, 124, "C++：一个工人，照清单做", 18, DRAM[0], bold=True)
    for i in range(4):
        x = 64 + i * 98
        f.box(x, 152 + i * 44, 92, 36, f"a[{i}] × 2", DRAM, 14, mono=True)
        f.text(x + 46, 372, f"第 {i} 步", 14, SOFT)
    f.arrow([(60, 346), (464, 346)], SOFT)
    f.rect(516, 92, 452, 300, "white", MXU[0], r=14)
    f.text(742, 124, "硬件：四个工人，同时做", 18, MXU[0], bold=True)
    for i in range(4):
        f.box(552, 146 + i * 48, 110, 38, f"a[{i}]", SPM, 14, mono=True)
        f.box(712, 146 + i * 48, 70, 38, "× 2", MXU, 15, solid=True)
        f.box(832, 146 + i * 48, 110, 38, f"b[{i}]", SPM, 14, mono=True)
        f.arrow([(664, 165 + i * 48), (708, 165 + i * 48)], SOFT)
        f.arrow([(784, 165 + i * 48), (828, 165 + i * 48)], SOFT)
    f.text(742, 372, "全部在第 0 个周期完成", 14, SOFT)
    note(f, 408, "写 C++ 是写「先做什么，再做什么」。写硬件是画「有哪些零件，线怎么接」。")
    f.save("ch24_worlds")


def ch24_register():
    f = Fig(W, 540, "寄存器：时钟响的那一刻，才换新的值", "计数器 counter.sv 的真实输出")
    f.box(60, 104, 150, 62, "加 1", VPU, 17, sub="组合逻辑，随时在算")
    f.box(330, 104, 150, 62, "count", GOLD, 17, sub="寄存器，记住数字", mono=True)
    f.arrow([(212, 128), (326, 128)], VPU[0]); f.text(269, 118, "next", 14, VPU[0], mono=True)
    f.arrow([(405, 168), (405, 196), (135, 196), (135, 170)], GOLD[0])
    f.box(600, 104, 330, 62, "时钟（clock）", DRAM, 17, sub="全公司一起听的铃声，每响一次是一个周期")
    f.arrow([(596, 135), (484, 135)], DRAM[0])
    x, step = 190, 108
    enable, count = [1, 1, 0, 0, 1, 1, 1], [0, 1, 2, 2, 2, 3, 4]
    rows = [("时钟", 266), ("enable", 316), ("next", 372), ("count", 424)]
    for name, y in rows:
        f.text(x - 22, y - 8, name, 16, INK, anchor="end", bold=True)
    for i in range(8):
        f.line(x + i * step, 232, x + i * step, 436, LINE, 1.4, "5 5")
    for i in range(7):
        f.text(x + (i + 0.5) * step, 226, f"周期 {i}", 14, SOFT)
    clock(f, x, 266, 7, step)
    wave_bit(f, x, 316, enable, step, DMA[0])
    wave_words(f, x, 372, [c + 1 for c in count], step, VPU)
    wave_words(f, x, 424, count, step, GOLD)
    note(f, 454, "周期 0：enable 是 1，next 已经算好是 1；铃声一响，count 才从 0 变成 1\n周期 2、3：enable 是 0，铃声响了也不换，count 停在 2", 70)
    f.save("ch24_register")


def ch24_handshake():
    f = Fig(W, 560, "valid 和 ready：两个人都点头，东西才算交出去", "寄件人说「我有东西」（valid），收件人说「我有空」（ready）")
    cases = [("0", "0", "没有东西，也没有空", "什么都不发生", DRAM), ("1", "0", "有东西，但是对方没空", "等，东西不能变", RED),
             ("0", "1", "有空，但是没有东西", "等", DRAM), ("1", "1", "有东西，也有空", "成交！", SPM)]
    for i, (v, r, why, what, pal) in enumerate(cases):
        x = 32 + i * 238
        f.rect(x, 92, 222, 128, pal[1] if v + r == "11" else "white", pal[0], r=12)
        f.text(x + 111, 122, f"valid={v}  ready={r}", 16, pal[0], bold=True, mono=True)
        f.text(x + 111, 158, why, 15)
        f.text(x + 111, 194, what, 18, pal[0], bold=True)
    f.text(32, 262, "中间放一个小货架（stream_fifo，两格）：寄件人很快，收件人三个周期才来一次", 17, INK, anchor="start", bold=True)
    x, step = 178, 86
    sent, stock = ["1", "2", "", "3", "", "", "4", "", ""], ["空", "1", "1 2", "2", "2 3", "2 3", "3", "3 4", "3 4"]
    got = ["", "", "1", "", "", "2", "", "", "3"]
    for i in range(9):
        f.text(x + (i + 0.5) * step, 292, f"周期 {i}", 14, SOFT)
    for name, y, words, pal in [("放进货架", 334, sent, DMA), ("货架上", 382, stock, SPM), ("拿走", 430, got, VPU)]:
        f.text(x - 18, y - 9, name, 16, INK, anchor="end", bold=True)
        wave_words(f, x, y, words, step, pal)
    note(f, 456, "周期 2：货架满了，in_ready 变成 0，寄件人手上的 3 只好再等一个周期\n没有任何东西丢掉，也没有任何东西送两次", 74)
    f.save("ch24_handshake")


def ch24_pipeline():
    f = Fig(W, 560, "流水线：像工厂一样，三站同时工作", "requantize.sv 手算的三笔数字，mult = 93，shift = 10")
    names = [("第 1 站", "乘以 mult"), ("第 2 站", "加上半格"), ("第 3 站", "右移、限制范围")]
    x, step = 196, 158
    for i in range(5):
        f.text(x + (i + 0.5) * step, 108, f"周期 {i}", 15, SOFT, bold=True)
    jobs = [("1000", ["93,000", "93,512", "91"], MXU), ("2000", ["186,000", "186,512", "127"], VPU), ("-1000", ["-93,000", "-92,488", "0"], DMA)]
    for s, (a, b) in enumerate(names):
        y = 124 + s * 84
        f.rect(x, y, 5 * step, 70, "#F8FAFC", LINE, r=10)
        f.text(x - 16, y + 30, a, 17, INK, anchor="end", bold=True)
        f.text(x - 16, y + 53, b, 14, SOFT, anchor="end")
    for j, (acc, values, pal) in enumerate(jobs):
        for s in range(3):
            f.box(x + (j + s) * step + 6, 130 + s * 84, step - 12, 58, values[s], pal, 18, sub=f"acc = {acc}", solid=s == 2, mono=True)
    f.text(x - 16, 408, "答案出来", 16, INK, anchor="end", bold=True)
    for j, (_, values, pal) in enumerate(jobs):
        f.arrow([(x + (j + 2.5) * step, 360), (x + (j + 2.5) * step, 384)], pal[0])
        f.text(x + (j + 2.5) * step, 408, f"周期 {j + 3} 可以读", 15, pal[0], bold=True)
    note(f, 436, "每一笔都要走 3 站，这叫延迟（latency）\n但是每个周期都能收一笔新的、交出一笔做好的，这叫吞吐量（throughput）\n一百万笔只要 1,000,003 个周期，不是三百万个", 104)
    f.save("ch24_pipeline")


def ch24_verilator():
    f = Fig(W, 400, "没有芯片，怎么跑硬件？", "Verilator 把电路翻译成 C++ 类，我们的 C++ 程序负责按时钟")
    f.box(40, 130, 180, 84, "requantize.sv", MXU, 17, sub="我们写的电路", mono=True, solid=True)
    f.box(296, 130, 160, 84, "Verilator", DMA, 18, sub="翻译")
    f.box(532, 130, 190, 84, "Vrequantize.h", VPU, 17, sub="普通的 C++ 类", mono=True)
    f.box(800, 96, 164, 64, "demo / 测试", SPM, 16, sub="和 C++ 的答案比对")
    f.box(800, 184, 164, 64, "波形文件", GOLD, 16, sub="GTKWave 可以看")
    f.arrow([(222, 172), (292, 172)]); f.arrow([(458, 172), (528, 172)])
    f.arrow([(724, 160), (796, 130)]); f.arrow([(724, 184), (796, 214)])
    f.box(296, 256, 160, 52, "Yosys", DRAM, 17, sub="翻译成逻辑门")
    f.arrow([(130, 216), (130, 282), (292, 282)], SOFT, dash="6 5")
    f.box(532, 256, 190, 52, "8,000 多个逻辑门", DRAM, 15)
    f.arrow([(458, 282), (528, 282)], SOFT, dash="6 5")
    note(f, 332, "同一份 .sv 有两条路：上面是模拟，这一篇的重点；下面是合成，变成真正的电路")
    f.save("ch24_verilator")


for draw in (ch24_worlds, ch24_register, ch24_handshake, ch24_pipeline, ch24_verilator):
    draw()
