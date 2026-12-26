// Chapter 06: the accelerator and its simulator.
// uses: steps/ch06_simulator/images/ch06_chip.svg, steps/ch06_simulator/isa.h, steps/ch06_simulator/simulator.cpp, steps/ch06_simulator/demo.cpp, ./build/ch06_simulator
'use strict';
window.CHAPTER = 'TinyNPU · 第 06 章 TinyNPU 与模拟器';
const DIR = 'steps/ch06_simulator/', OUT = './build/ch06_simulator', CHIP = DIR + 'images/ch06_chip.svg';

opening(6, 'TinyNPU 与模拟器', '看懂一颗 AI 芯片', '大家好，这是第 06 章。今天我们要看懂一颗 AI 芯片，学会它的基本指令，并且亲手写一段程序，给它跑。');

scene('为什么先看硬件？', () => {
  heading('从下一章开始，每个决定都取决于硬件', { on: true });
  const q = ['能同时算多少？', '片上内存多大？', '搬数据多慢？'].map((s, i) => box(400 + i * 560, 380, 480, 180, s, [MXU, SPM, DMA][i], { size: 46 }));
  say('前面的优化，跟硬件都没有关系。但是从下一章开始，每一个决定，都取决于硬件长什么样子。');
  say('它能同时算多少？片上的内存有多大？搬数据有多慢？', { '同时': () => q[0].show(), '内存': () => q[1].show(), '搬数据': () => q[2].show() });
  say('所以我们先停下来，把目标芯片彻底看懂。');
});

scene('芯片的五个部件', () => {
  const f = figure(CHIP, { w: 1450 });
  f.show();
  say('这就是 TinyNPU 的内部。我们一个一个来看。');
  say('左边是 DRAM，主内存，又大又慢。权重、输入和输出，都放在这里。', { 'DRAM': () => f.spot('权重、输入、输出') });
  say('DMA 是搬运工，也是唯一能碰到主内存的引擎。一个周期搬 8 个字节，每次启动，要先付 32 个周期。', { 'DMA': () => f.spot('8 B / cycle', '启动 32 cycles') });
  say('中间是 SPM，片上的内存。又小又快，只有 32 KB。', { 'SPM': () => f.spot('32 KB', '输出 tile') });
  say('MXU 是算力的担当，有 256 个乘加单元。', { 'MXU': () => f.spot('MXU  16×16') });
  say('VPU 一次处理 16 个元素，负责相加、ReLU 和池化。', { 'VPU': () => f.spot('VPU  16 条') });
});

scene('SPM 和 cache 有什么不同？', () => {
  const t = table(200, 170, [360, 580, 580], [['', 'cache', 'scratchpad'], ['谁决定放什么？', '硬件自动猜', '软件明确指定'], ['好处', '程序员不用管', '省电，速度可以预测'], ['坏处', '猜错就慢', '编译器要做很多功课']], { size: 38, h: 110 });
  t.on(0)();
  say('你可能听过 CPU 的 cache，也是又小又快的内存。SPM 和它，有一个关键的差别。');
  say('Cache 里面要放什么，是硬件自动猜的。而 SPM 里面要放什么，是软件明确指定的。', { '自动猜': t.on(1), '明确': t.mark(1) });
  say('Cache 的好处，是程序员不用管，坏处是猜错就变慢。SPM 的电路简单又省电，速度可以预测，但是编译器要做很多功课。', { '好处': t.on(2), '坏处': t.on(3), '功课': t.mark(3) });
  const s = text(960, 770, '把困难，从硬件搬到编译器', { size: 56, weight: 700, color: MXU[0] });
  say('AI 的计算模式，在编译的时候就完全知道了，根本不需要猜。所以 AI 芯片偏爱这种做法，把困难从硬件，搬到了编译器。', { '把困难': () => s.show() });
  say('这也正是 AI 编译器这份工作，存在的原因。');
});

const N = 5, CELL = 104, GX = 560, GY = 250;
scene('矩阵阵列：256 个小工人', () => {
  const w = []; for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) w.push(box(GX + c * CELL, GY + r * CELL, CELL - 14, CELL - 14, '×', MXU, { size: 40, r: 8 }));
  const inl = Array.from({ length: N }, (_, r) => text(GX - 200, GY + r * CELL, '输入 ' + r, { size: 32, anchor: 'end', color: DMA[0], weight: 600 })), out = Array.from({ length: N }, (_, c) => text(GX + c * CELL, GY + N * CELL + 40, '输出 ' + c, { size: 28, color: SPM[0], weight: 600 }));
  say('现在来看最厉害的部分。矩阵阵列，怎么一口气做 256 个乘加？');
  say('想象有 16 行、16 列的小工人，每个人的手里，都拿着一个权重。画面上，我们只画出其中一小部分。', { '小工人': () => showAll(w, 0.03) });
  const flow = Array.from({ length: N }, (_, r) => arrow([[GX - 180, GY + r * CELL], [GX + (N - 1) * CELL + 80, GY + r * CELL]], { color: DMA[0], width: 5 }));
  say('一行，对应一个输入通道。输入从左边进来，沿路分给整行的人。', { '输入从': () => { inl.forEach(e => e.show()); flow.forEach((e, i) => e.to({ p: 1 }, 1.2, i * 0.15)); } });
  const down = Array.from({ length: N }, (_, c) => arrow([[GX + c * CELL + 28, GY - 60], [GX + c * CELL + 28, GY + (N - 1) * CELL + 80]], { color: SPM[0], width: 5 }));
  say('一列，对应一个输出通道。每个人把输入乘上自己的权重，加到上面传下来的数字，再往下传。', { '乘上': () => w.forEach((e, i) => e.pop((i % N + Math.floor(i / N)) * 0.08)), '往下传': () => down.forEach((e, i) => e.to({ p: 1 }, 1.2, i * 0.15)) });
  say('从最下面流出来的，就是每一个输出通道的结果。', { '最下面': () => showAll(out) });
  const note = bullets([['一份输入，16 个人共用', '只需要从内存读一次'], ['读内存，比算乘法更耗电', '所以这种设计很省'], ['systolic：心脏的收缩', '数据像心跳一样，一格一格流动']], { x: 1190, y: 300, gap: 180, size: 40, color: DMA });
  say('妙就妙在，一份输入，被 16 个工人重复使用，只要从内存读一次。', { '重复': note.on(0) });
  say('读内存，比算一次乘法，更加耗电，所以这种设计非常省。', { '耗电': note.on(1) });
  say('数据像心跳一样，一格一格地流动。所以它的英文名字，就叫做心脏的收缩。', { '心跳': note.on(2) });
});

scene('一个卷积要多久？', () => {
  heading('启动 32 + 高 × 宽 × K × K × ⌈输入通道 ÷ 16⌉ × ⌈输出通道 ÷ 16⌉', { on: true, size: 42 });
  say('知道了怎么算，就能算出要花多久。每个周期，处理一个像素的 16 个输入通道，得到 16 个输出通道。');
  const a = text(960, 290, '28×28 输出，3×3，16 → 16 通道', { size: 44 }), b = text(960, 380, '32 + 784 × 9 × 1 × 1 = 7,088 周期', { size: 54, mono: true, weight: 700, color: MXU[0] });
  say('手算一次。28 乘 28 的输出，3 乘 3 的窗口，16 个通道进，16 个通道出。', { '手算': () => a.show() });
  say('784 乘 9，加上启动的 32，等于 7088 个周期。', { '784#1': () => b.show() });
  const mk = (y, n) => cells(300, y, Array.from({ length: 16 }, () => ''), { w: 80, h: 80, pal: GRAY, r: 4 }), g1 = mk(570), g2 = mk(680);
  const l1 = text(270, 570, '第 1 趟', { size: 34, anchor: 'end' }), l2 = text(270, 680, '第 2 趟', { size: 34, anchor: 'end' });
  say('如果输入的通道是 17 个，会怎么样？第一趟，16 行都有事做。', { '第一趟': () => { l1.show(); showAll(g1, 0.02); g1.forEach(e => paint(e, SPM)); } });
  const z = text(960, 790, '15 行在发呆，时间直接加倍', { size: 46, weight: 700, color: RED[0] });
  say('第二趟，只有 1 行有事做，剩下 15 行，都在发呆。时间却直接加倍。', { '第二趟': () => { l2.show(); showAll(g2, 0.02); paint(g2[0], SPM); }, '发呆': () => { z.show(); g2.slice(1).forEach(e => paint(e, RED)); } });
  say('这就是为什么，模型的通道数，常常是 16、32 或者 64。');
});

scene('七条指令', () => {
  heading('ISA：软件与硬件之间的合约', { on: true });
  say('软件要怎么命令芯片？靠指令集，英文是 ISA。它是软件和硬件之间的合约。基础篇只需要七条指令，以后跑 GPT 的时候，会再加三条。');
  const I = [['DmaLoad', 'DRAM → SPM', DMA], ['DmaStore', 'SPM → DRAM', DMA], ['Conv', '卷积 + bias + 重量化 + 夹住', MXU], ['VecAdd', '两份数据相加', VPU], ['VecRelu', '负数变成 0', VPU], ['VecMaxPool', '最大池化', VPU], ['VecAvgPool', '平均池化', VPU]];
  const r = I.map(([n, d, p], i) => [box(560, 260 + i * 94, 400, 76, n, p, { size: 36, mono: true, solid: true }), text(810, 260 + i * 94, d, { size: 38, anchor: 'start' })]), on = i => () => showAll(r[i]);
  say('搬运工有两条。搬进来，和搬出去。', { '搬进来': on(0), '搬出去': on(1) });
  say('矩阵单元只有一条，卷积。全连接层，其实就是 1 乘 1 图片上的卷积，所以不需要另外的指令。', { '卷积': on(2) });
  say('向量单元有四条。加法、ReLU，还有两种池化。', { '加法': on(3), 'ReLU': on(4), '两种': () => { on(5)(); on(6)(); } });
});

scene('一条指令长什么样？', () => {
  const a = code(DIR + 'isa.h', 'struct Instr {', 'int32_t dram_span', 60, 90, { size: 21, width: 1800, lead: 1.45 }), c = code(DIR + 'isa.h', '// Compute: tile shapes', '^};', 60, 90, { size: 24, width: 1800, lead: 1.5 });
  a.show();
  say('在 C++ 里面，所有的指令，共用同一个 struct。用不到的字段，就放 0。');
  say('前半段，先写清楚要等谁，再写数据放在哪些地址。搬运工，还要知道搬几段，每段多长。', { '等谁': () => a.focus('int32_t wait['), '哪些地址': () => a.focus('int32_t dram = 0', 'int32_t dst = 0'), '搬几段': () => a.focus('int32_t rows = 0', 'int32_t dram_stride = 0') });
  say('标着第 18、20、22 章的字段，是进阶篇跑 GPT 才需要的，现在都用不到。', { '20': () => a.focus('// Chapter 20', 'dram_span = 0') });
  a.hide();
  c.show(0.4, 0.3);
  say('后半段，是计算的部分。输入和输出有多大，窗口有多大，步长是多少，还有补边。', { '输入和输出': () => c.focus('int32_t in_h', 'int32_t out_h'), '窗口': () => c.focus('int32_t kernel'), '补边': () => c.focus('int32_t pad_top') });
  say('这里有一个特别的字段，叫 clamp min。每一个输出，反正都要夹在负 128 到 127 之间。', { 'clamp': () => c.focus('clamp_min') });
  say('如果把下限改成 0，负数就全部变成 0。等于免费得到一个 ReLU！', { '改成 0': () => c.focus('clamp_min') });
  say('请记住这一招，下一章的融合，就会用到它。');
});

scene('跳着搬', () => {
  heading('strided copy：只搬需要的部分', { on: true });
  const X = 330, Y = 250, S = 74, g = Array.from({ length: 5 * 8 }, (_, i) => box(X + (i % 8) * S, Y + Math.floor(i / 8) * S, S - 4, S - 4, '', GRAY, { r: 4, on: true })), pick = i => i % 8 >= 2 && i % 8 < 5;
  text(X + 3.5 * S, Y + 5 * S + 20, 'DRAM', { size: 36, weight: 700, on: true });
  say('搬运工还有一个技能，叫做跳着搬。有时候，我们只想要数据的一部分，例如某几个通道。');
  const sp = Array.from({ length: 15 }, (_, i) => box(1290 + (i % 3) * S, Y + Math.floor(i / 3) * S, S - 4, S - 4, '', SPM, { r: 4, solid: true })), ar = arrow([[X + 8 * S, Y + 2 * S], [1210, Y + 2 * S]], { color: DMA[0], width: 8 }), st = text(1290 + S, Y + 5 * S + 20, 'SPM', { size: 36, weight: 700 });
  say('这时候可以告诉它，搬几段，每一段多长，两段之间相隔多远。', { '搬几段': () => g.forEach((e, i) => { if (pick(i)) paint(e, DMA); }) });
  say('搬进来以后，会紧紧地排在一起，一点空间都不浪费。', { '紧紧': () => { ar.to({ p: 1 }); st.show(); showAll(sp, 0.05); } });
  const t = text(960, 770, 'rows = 5　　row_bytes = 3　　dram_stride = 8', { size: 46, mono: true, weight: 700, color: DMA[0] });
  say('画面上这个例子，就是搬 5 段，每段 3 个字节，相隔 8 个字节。', { '5 段#1': () => t.show() });
  say('所以一条指令，就可以搬完，只要付一次启动的时间。第 09 章切块的时候，会一直用到它。');
});

scene('三个引擎怎么互相等？', () => {
  heading('三个引擎同时工作，各做各的', { on: true });
  const E = [['DMA', DMA], ['MXU', MXU], ['VPU', VPU]].map(([n, p], i) => text(200, 300 + i * 120, n, { size: 42, weight: 700, color: p[0], on: true }));
  const B = (x, w, row, s, p) => box(x + w / 2, 300 + row * 120, w - 8, 90, s, p, { size: 32, solid: true, r: 8 });
  const d = [0, 1, 2].map(i => B(300 + i * 230, 230, 0, 'load ' + (i + 1), DMA)), bad = B(300, 300, 1, 'conv', RED), good = B(990, 300, 1, 'conv', MXU);
  say('这三个引擎，是同时工作的。各自按照顺序，执行自己的指令。那么问题来了，矩阵单元怎么知道，权重搬到了没有？');
  say('搬运工要搬三次。如果矩阵单元不等，一开始就算，权重还在路上，算出来的，就是垃圾。', { '搬三次': () => showAll(d, 0.3), '一开始': () => bad.show(), '垃圾': () => bad.pop() });
  const w = text(960, 700, 'wait[DMA] = 3', { size: 60, mono: true, weight: 700 }), w2 = text(960, 780, '等 DMA 完成它的前 3 条指令，我才开始', { size: 42, color: SOFT });
  say('解法是，每条指令都带着一个数字。意思是，等搬运工，完成前面三条指令，我才开始。', { '数字': () => w.show(), '等搬运工': () => { w2.show(); bad.hide(); good.show(); } });
  say('每个引擎，只要记住自己完成了几条，所以硬件非常简单。');
  const t = text(960, 880, '硬件完全信任软件：忘了等，不会报错，只会算错', { size: 42, weight: 700, color: RED[0] });
  say('但是要小心，硬件完全信任软件。忘了等，它不会报错，只会安静地算出错误的答案。所以，同步是编译器的责任。', { '不会报错': () => t.show() });
});

scene('模拟器：两个分开的问题', () => {
  const a = box(500, 290, 700, 200, '算出什么？', SPM, { size: 54, sub: '真的搬数据，真的计算' }), b = box(1420, 290, 700, 200, '花多久？', DMA, { size: 54, sub: '完全不碰数据，只算时间' });
  say('芯片看懂了，接着用 C++ 来扮演它。模拟器要回答两个问题，而且是分开回答。');
  say('第一个，算出什么。它真的搬动数据，真的做计算。', { '算出什么': () => a.show() });
  say('第二个，花多久。它完全不碰数据，只计算时间。', { '花多久': () => b.show() });
  const c = code(DIR + 'simulator.cpp', 'int64_t start = finish[e].empty()', 'finish[e].push_back(start + cycles)', 110, 440, { size: 24, width: 1700, lead: 1.5 });
  c.show();
  say('一条指令，什么时候可以开始？第一，自己的引擎要有空。', { '有空': () => c.focus('int64_t start') });
  say('第二，要等的人，都已经完成了。两个时间，取比较晚的那一个。', { '要等': () => c.focus('for (int other', 'int count'), '比较晚': () => c.focus('start = std::max') });
  say('再加上这条指令要花的时间，就是它完成的时间。就这么简单。', { '再加上': () => c.focus('instr_cycles', 'finish[e].push_back') });
});

scene('简化的模型', () => {
  heading('诚实声明', { on: true });
  const l = bullets([['没有模拟：内存争用、DRAM 换行延迟、指令读取……'], ['适合：比较优化前和优化后'], ['不代表：任何真实产品的速度']], { y: 320, gap: 160, size: 46, color: GRAY });
  say('要老实说，这是一个简化的模型。真实的芯片，还有很多复杂的延迟，我们没有模拟。', { '很多复杂': l.on(0) });
  say('这些数字，适合用来比较优化前和优化后。', { '比较': l.on(1) });
  say('但是不代表任何真实产品的速度。', { '不代表': l.on(2) });
});

scene('竞态检查', () => {
  heading('每一对会打架的指令，都要有先后顺序', { on: true });
  say('还有一个麻烦。模拟器是照着顺序执行的。如果忘了写等待，它还是会算对，我们就发现不了错误。');
  say('所以需要第三个工具，竞态检查。它不是试跑看看，而是去证明。');
  const A = box(440, 370, 360, 120, 'A　写入 0x40', DMA, { size: 38 }), C = box(1480, 370, 360, 120, 'C　读取 0x40', MXU, { size: 38 }), B = box(960, 560, 360, 120, 'B', VPU, { size: 44 });
  say('只要两条指令，会碰到同一块内存，而且至少有一个会写入，它们就一定要有先后顺序。', { '两条': () => { A.show(); C.show(); } });
  const l = [arrow([[560, 435], [775, 545]], { width: 7 }), arrow([[1145, 545], [1360, 435]], { width: 7 })], d = arrow([[625, 355], [1295, 355]], { width: 7, color: SPM[0], dash: '16 12' }), t = text(960, 310, '所以 C 也等过 A', { size: 40, weight: 600, color: SPM[0] });
  say('先后顺序是会传递的。B 等过 A，C 又等过 B，那就等于，C 也等过 A。', { 'B 等过': () => { B.show(); l[0].to({ p: 1 }); }, 'C 又等': () => l[1].to({ p: 1 }), '等于': () => { d.to({ p: 1 }); t.show(); } });
  const v = text(960, 760, '方法：vector clock（向量时钟）', { size: 44, weight: 600, color: MXU[0] });
  say('这个方法，叫做向量时钟。编译器每次产生程序，都必须先通过这个检查，才能交货。', { '向量时钟': () => v.show() });
});

scene('跑起来：手写五条指令', () => {
  const t = terminal(OUT, '== 1.', 'result: 16', { x: 60, y: 90, size: 21.5, lead: 1.75 });
  t.show();
  say('来看真实的输出。这里没有用编译器，我们直接手写五条指令，计算第 03 章那个，3 乘 3 的卷积。');
  say('第一段，故意不写等待。竞态检查立刻指出，是哪两条指令在打架。', { '第一段': () => t.reveal('== 1.', '  MXU conv'), '指出': () => t.focus('  DMA load', '  MXU conv') });
  say('第二段，加上同步。先搬输入，再搬权重，再搬参数。', { '第二段': () => t.unfocus().reveal('== 2.'), '搬输入': () => t.reveal('cycle   0').focus('cycle   0'), '搬权重': () => t.reveal('cycle  34').focus('cycle  34'), '搬参数': () => t.reveal('cycle  67').focus('cycle  67') });
  say('等三次都搬完了，才开始做卷积。最后，把结果搬回去。', { '卷积': () => t.reveal('cycle 101').focus('cycle 101'), '搬回去': () => t.reveal('cycle 149').focus('cycle 149') });
  say('结果又是 16、18、22、24，和解释器一模一样。', { '16#1': () => t.reveal('result: 16').focus('result: 16') });
  say('大部分的时间，其实都花在启动上。芯片，很讨厌零碎的小工作。');
});

scene('谁是瓶颈？', () => {
  heading('同一颗芯片，两种完全不同的瓶颈', { on: true });
  const a = text(230, 260, '全连接层 784 → 128', { size: 42, weight: 700, anchor: 'start' }), a1 = bar(520, 350, 1100, 12576, 12576, DMA, { label: '搬权重', h: 70, size: 34 }), a2 = bar(520, 440, 1100, 424, 12576, MXU, { label: '计算', h: 70, size: 34 });
  say('最后来看两个大的运算。第一个，全连接层。搬权重要 12576 个周期，计算只要 424。', { '全连接层': () => a.show(), '12576#1': () => a1.grow(), '424#1': () => a2.grow() });
  const ta = text(1690, 440, '卡在搬运', { size: 40, weight: 700, color: DMA[0], anchor: 'end' });
  say('它是被搬运卡住的。', { '卡住': () => ta.show() });
  const b = text(230, 580, '卷积 28×28，16 → 16', { size: 42, weight: 700, anchor: 'start' }), b1 = bar(520, 670, 1100, 320, 12576, DMA, { label: '搬权重', h: 70, size: 34 }), b2 = bar(520, 760, 1100, 7088, 12576, MXU, { label: '计算', h: 70, size: 34 });
  say('第二个，卷积。搬权重只要 320，计算却要 7088。', { '卷积': () => b.show(), '320#1': () => b1.grow(), '7088#1': () => b2.grow() });
  const tb = text(1690, 670, '卡在计算', { size: 40, weight: 700, color: MXU[0], anchor: 'end' });
  say('它是被计算卡住的。这两种情况，需要完全不同的优化策略。', { '卡住': () => tb.show() });
});

mistakesScene('接着看四个常见的错误。', [
  ['以为指令会照程序的顺序执行', '不同引擎之间，没有任何顺序保证', '第一个，以为指令会照着程序的顺序执行。其实不同的引擎之间，没有任何顺序的保证。', '没有任何'],
  ['wait 写成「第几条」', '它的意思是「前几条都完成」，否则差 1', '第二个，把等待的数字，写成第几条。它的意思是，前面几条全部完成，写错就会差 1。', '前面几条'],
  ['用平均速度估算小型搬运', '忽略了每次启动的 32 个周期', '第三个，用平均速度，去估算很小的搬运，忽略了每次启动，都要 32 个周期。', '忽略'],
  ['两条指令互相等', '死锁；只能等程序里更早的指令', '第四个，两条指令互相等待，谁都没办法开始，这叫做死锁。规则是，只能等程序里更早的指令，违反了就报错。', '死锁'],
]);

files['五条指令'] = 'std::vector<Instr> program = {\n    dma(Opcode::DmaLoad, 0, 0, 9),\n    dma(Opcode::DmaLoad, 16, 16, 4),\n    dma(Opcode::DmaLoad, 32, 32, 12),\n    conv,\n    dma(Opcode::DmaStore, 128, 64, 4)};';
scene('手写的程序长什么样？', () => {
  const c = code(DIR + 'demo.cpp', 'Instr conv;', 'conv.kernel = 2;', 60, 100, { size: 26, width: 760 }), d = code('五条指令', 'std::vector', 'DmaStore', 860, 100, { size: 26, width: 1000, title: DIR + 'demo.cpp' }), w = code(DIR + 'demo.cpp', 'program[3].wait[DMA] = 3;', 'check_races(program);', 860, 480, { size: 26, width: 1000 });
  c.show();
  say('我们回头看看，刚才那五条指令，在代码里长什么样子。');
  say('一条卷积指令，要说明输入、权重、参数和输出，各放在哪个地址。', { '输入': () => c.focus('conv.src = 0', 'conv.dst') });
  say('还有输入和输出的大小，以及窗口的大小。', { '大小': () => c.focus('conv.in_h', 'conv.kernel') });
  say('整个程序，就是一个 vector，里面放五条指令。', { 'vector': () => d.show() });
  say('最后加上等待。卷积，要等三次搬运。搬回去，要等一次卷积。', { '等三次': () => w.show().focus('program[3].wait'), '搬回去': () => w.focus('program[4].wait') });
  const t = text(1360, 800, '5 条已经这么麻烦，真正的模型呢？', { size: 40, weight: 700, color: MXU[0] });
  say('只有五条指令，就已经这么麻烦了。真正的模型，有几十条，甚至几百条。所以，我们才需要编译器。', { '编译器': () => t.show() });
});

quizScene(() => {
  heading('搬 1 KB：一次搬完，还是分 4 次？', { on: true });
  const a = box(560, 330, 760, 120, '1024 字节', DMA, { size: 42 }), b = [0, 1, 2, 3].map(i => box(1130 + i * 190, 330, 175, 120, '256', DMA, { size: 42 }));
  a.show(); showAll(b);
  say('来做一题。要搬 1024 个字节。一次搬完，和分成四次搬，每次 256 个字节，各要几个周期？');
}, () => {
  const x = text(560, 520, '32 + 1024 ÷ 8 = 160', { size: 46, mono: true, weight: 700, color: SPM[0] }), y = text(1400, 520, '4 × (32 + 256 ÷ 8) = 256', { size: 46, mono: true, weight: 700, color: RED[0] });
  say('一次搬完，启动 32，加上搬运 128，总共 160。', { '一次': () => x.show() });
  say('分成四次，每次都要启动，总共 256。', { '分成': () => y.show() });
  const z = text(960, 690, '同样的数据，多花 60% 的时间', { size: 56, weight: 700 });
  say('同样的数据，却多花了 60% 的时间。所以，能一次搬完，就不要分成很多次。', { '多花': () => z.show() });
});

quizScene(() => {
  heading('14×14 输出，3×3，16 → 32 通道：几个周期？', { on: true });
  say('再来一题。输出是 14 乘 14，窗口是 3 乘 3，输入 16 个通道，输出 32 个通道。这个卷积，要几个周期？');
}, () => {
  const a = text(960, 330, '⌈16 ÷ 16⌉ × ⌈32 ÷ 16⌉ = 1 × 2', { size: 50, mono: true }), b = text(960, 450, '14 × 14 × 9 × 2 = 3,528', { size: 50, mono: true }), c = text(960, 580, '3,528 + 32 = 3,560 周期', { size: 60, mono: true, weight: 700, color: MXU[0] });
  say('输入通道刚好一趟，输出通道要两趟。', { '一趟': () => a.show() });
  say('196 个位置，乘 9，再乘 2，是 3528。', { '196#1': () => b.show() });
  say('加上启动的 32，答案是 3560。', { '答案': () => c.show() });
});

summaryScene([
  ['AI 芯片 = 乘加阵列 + 软件管理的小内存 + DMA', '总结一下。AI 芯片，就是大型的乘加阵列，加上由软件管理的小内存，再加上搬运工。'],
  ['搬运有启动成本，计算要凑满 16', '搬运有启动的成本，计算有凑满 16 的问题。'],
  ['引擎并行，同步由编译器负责', '引擎同时工作，同步由编译器负责，而且要能证明是正确的。'],
  ['模拟器：算出什么 + 花多久', '模拟器分开回答两个问题，算出什么，还有花多久。'],
], ['下一章：算子融合', '下一章，我们要用今天学到的免费 ReLU，来做第一个真正为硬件设计的优化。']);
