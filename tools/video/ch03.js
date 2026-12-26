// Chapter 03: the reference interpreter.
// uses: steps/ch03_interpreter/images/ch03_oracle.svg, steps/ch03_interpreter/interpreter.cpp, steps/ch03_interpreter/interpreter.h, ./build/ch03_interpreter
// code of: 79c28a3
'use strict';
window.CHAPTER = 'TinyNPU · 第 03 章 参考解释器';
const DIR = 'steps/ch03_interpreter/', SRC = DIR + 'interpreter.cpp';

opening(3, '参考解释器', '先有标准答案', '大家好，这是第 03 章。今天我们要写一个最笨，但是最可靠的程序，让模型真的算出答案。');

scene('为什么需要标准答案？', () => {
  heading('接下来，我们会不断改写程序', { on: true });
  const b = ['删掉运算', '换数字格式', '切成小块', '重新排序'].map((s, i) => box(330 + i * 420, 330, 360, 130, s, [MXU, SPM, DMA, VPU][i], { size: 44 }));
  say('接下来的十章，我们会不断地改写程序。删掉运算，换数字格式，切成小块，重新排序。', { '删掉': () => b[0].show(), '换数字': () => b[1].show(), '切成': () => b[2].show(), '重新排序': () => b[3].show() });
  const q = text(960, 510, '每一次改写，都可能改错。怎么知道没有错？', { size: 48, weight: 700, color: RED[0] });
  say('每一次改写，都有可能改错。那要怎么知道，我们没有改错呢？', { '每一次': () => q.show() });
  const a = box(960, 700, 900, 150, '标准答案', SPM, { size: 60, solid: true });
  say('答案是，要有一个标准答案，可以比对。', { '标准答案': () => a.show() });
});

scene('解释器就是标准答案', () => {
  const f = figure(DIR + 'images/ch03_oracle.svg', { w: 1500 });
  f.show();
  say('解释器，就是照着图，一个运算一个运算，慢慢地算。它不聪明，也不快，但是简单到不容易写错。');
  say('首先，用同一张图片，让它和 PyTorch 对答案，确定它是对的。', { 'PyTorch': () => f.spot('PyTorch') });
  say('从此以后，它就是我们的标准答案。', { '标准答案': () => f.region(228, 149, 770, 213) });
  say('下一章，优化后的图，要和它对答案。', { '优化': () => f.spot('优化后的图') });
  say('后面写的芯片模拟器，也要和它对答案，而且一个 bit 都不能差。', { '模拟器': () => f.spot('芯片模拟器') });
  f.clear();
  say('这就好像你发明了一种快速心算法。要验证它，就用最笨的直式再算一次。直式很慢，但是你信得过它。');
  f.hide();
  const t = text(960, 420, '差异测试', { size: 90, weight: 700, color: MXU[0] }), e = text(960, 540, 'differential testing', { size: 46, color: SOFT });
  say('这个做法，在业界叫做差异测试，是编译器最重要的测试手段。', { '差异测试': () => { t.show(); e.show(); } });
});

scene('执行一张图', () => {
  const c = code(SRC, 'for (const Node& n : g.nodes) {', 'computed[n.output] =', 60, 100, { size: 25, width: 1800 });
  c.show();
  say('怎么执行一张图？第 01 章说过，Node 永远是拓扑顺序。所以，从头走到尾就可以了。', { '从头': () => c.focus('for (const Node& n') });
  const ch = chain(['Flatten', 'Gemm', 'Relu', 'Gemm', 'Softmax'], 300, 330, 560, { w: 240, h: 100, size: 36 }), out = [0, 1, 2, 3, 4].map(i => box(300 + i * 330, 720, 240, 90, '结果 ' + (i + 1), SPM, { size: 34 })), dn = [0, 1, 2, 3, 4].map(i => arrow([[300 + i * 330, 612], [300 + i * 330, 672]], { width: 5 }));
  ch.show();
  say('对每一个 Node，先收集它的输入。', { '收集': () => c.focus('std::vector<const Tensor*> args', 'args.push_back') });
  say('输入有两种可能。一种是常量，比如权重。另一种，是前面刚刚算好的结果。', { '常量': () => c.focus('is_const'), '前面': () => c.focus('computed.at(id)') });
  say('然后呼叫对应的函数，把结果存起来，给后面的人用。', { '呼叫': () => c.focus('eval_node(g, n, args)'), '存起来': () => { out.forEach((e, i) => { dn[i].to({ p: 1 }, 0.3, i * 0.3); e.show(0.3, i * 0.3); }); } });
  const n = text(960, 840, '每个中间结果都留着：第 05 章量化时正好需要', { size: 36, color: SOFT });
  say('我们把每一个中间结果，都留下来。现在看起来很浪费，但是第 05 章量化的时候，刚好会用到。', { '每一个': () => n.show() });
});

// The 3x3 example of the chapter: input 1..9, weight [1 0; 0 1], bias 10.
scene('eval_node：一个 switch', () => {
  const c = code(SRC, 'switch (n.op) {', 'case OpKind::Relu: {', 60, 110, { size: 27, width: 1800 });
  c.show();
  say('那么，执行一个 Node 的函数，长什么样子呢？其实就只是一个 switch。');
  say('如果是卷积，就叫卷积的函数。如果是全连接层，就叫全连接层的函数。', { '是卷积': () => c.focus('OpKind::Conv2D'), '是全连接层': () => c.focus('OpKind::Gemm') });
  c.unfocus();
  const t = text(960, 640, '不认识的运算 → 直接报错', { size: 46, weight: 700, color: RED[0] }), u = text(960, 740, 'args 传的是指针，不是复制：权重可能有几十万字节', { size: 40, color: SOFT });
  say('遇到不认识的运算，就直接报错，绝对不要假装没事。', { '直接报错': () => t.show() });
  say('还有一个小细节。输入是用指针传进去的。因为权重可能很大，每次都复制一份，就太浪费了。', { '指针': () => u.show() });
});

scene('卷积：滑动的窗口', () => {
  const S = 130, X = 250, Y = 330, IN = [1, 2, 3, 4, 5, 6, 7, 8, 9], inp = IN.map((v, i) => box(X + (i % 3) * S, Y + Math.floor(i / 3) * S, S, S, v, DMA, { size: 50, r: 4, on: true }));
  text(X + S, 220, '输入 3×3', { size: 36, color: SOFT, on: true });
  say('最重要的运算是卷积。很多人觉得它很难，其实它只有一个动作。');
  const W = [1, 0, 0, 1], wt = W.map((v, i) => box(800 + (i % 2) * S, 395 + Math.floor(i / 2) * S, S, S, v, MXU, { size: 50, r: 4 })), wl = text(865, 285, '权重 2×2', { size: 36, color: SOFT }), bl = text(865, 620, 'bias = 10', { size: 38, weight: 600, color: MXU[0] });
  say('拿一个小窗口，盖在图片上。这个小窗口里面，放的是权重。', { '小窗口': () => { showAll(wt); wl.show(); bl.show(); } });
  const OUT = [16, 18, 22, 24], out = OUT.map((v, i) => box(1330 + (i % 2) * 170, 395 + Math.floor(i / 2) * S, 170, S, v, SPM, { size: 50, r: 4 })), ol = text(1415, 285, '输出 2×2', { size: 36, color: SOFT });
  const win = box(X + S / 2, Y + S / 2, 2 * S + 14, 2 * S + 14, '', RED, { r: 10, sw: 9 }); win.node.firstChild.setAttribute('fill-opacity', 0);
  const F = [[1, 2, 4, 5], [2, 3, 5, 6], [4, 5, 7, 8], [5, 6, 8, 9]].map(([a, b, c, d]) => `${a}×1 + ${b}×0 + ${c}×0 + ${d}×1 + 10`);
  const eq = F.map((s, i) => text(960, 780, `${s} = ${OUT[i]}`, { size: 52, mono: true, weight: 600 }));
  say('盖住的数字，和权重相乘，全部加起来，最后加上 bias。这样就得到一个输出。', { '盖住': () => win.show() });
  const go = i => { win.to({ x: X + S / 2 + (i % 2) * S, y: Y + S / 2 + Math.floor(i / 2) * S }, 0.5); eq.forEach((e, k) => { if (k === i - 1) e.hide(0.2); }); eq[i].show(0.3, 0.3); out[i].show(0.3, 0.7); };
  say('我们来算第一格。1 乘 1，加 5 乘 1，另外两个都乘 0。再加上 10，等于 16。', { '1 乘#1': () => { eq[0].show(); ol.show(); }, '等于 16': () => out[0].show() });
  say('然后窗口往右边移一格，2 加 6，加 10，等于 18。', { '往右': () => go(1) });
  say('再移到下面一排，得到 22 和 24。', { '下面': () => go(2), '24#1': () => go(3) });
  say('窗口能停在四个位置，所以输出就是两行两列。');
});

scene('多了一维：通道', () => {
  const IN = [0, 1, 2].map(i => box(330 + i * 34, 330 + i * 34, 260, 260, i === 2 ? '输入通道' : '', [RED, SPM, VPU][i], { size: 36, r: 6, on: true }));
  say('刚才的例子，只有一个通道。真实的图片，像红、绿、蓝，就是三个输入通道。');
  const W = [0, 1].map(o => [0, 1, 2].map(i => box(850 + i * 22, 270 + o * 300 + i * 22, 130, 130, '', MXU, { r: 6 }))), wt = [0, 1].map(o => text(872, 400 + o * 300, `第 ${o} 套权重`, { size: 32 })), OUT = [0, 1].map(o => box(1450, 290 + o * 300, 220, 200, `输出 ${o}`, SPM, { size: 38, r: 6 })), l = [0, 1].map(o => [arrow([[540, 360 + o * 40], [765, 290 + o * 300]]), arrow([[980, 290 + o * 300], [1330, 290 + o * 300]])]);
  const on = o => () => { showAll(W[o], 0.1); wt[o].show(); l[o].forEach((a, i) => a.to({ p: 1 }, 0.5, i * 0.4)); OUT[o].show(0.3, 0.7); };
  say('每一个输出通道，都有自己的一套权重。', { '自己的': on(0) });
  say('而且，它会看所有的输入通道，全部乘起来，加在一起，才得到一个输出。', { '所有的': () => IN.forEach((e, i) => e.pop(i * 0.15)) });
  say('想要第二个输出通道，就要再多一套权重。', { '再多': on(1) });
  const t = text(960, 850, '权重的形状：[输出通道, 输入通道, K, K]', { size: 46, weight: 700, mono: true, color: MXU[0] });
  say('所以权重的形状，是四维的。输出通道，输入通道，再加上窗口的高和宽。', { '四维': () => t.show() });
});

scene('六层循环', () => {
  const c = code(SRC, 'for (int oc = 0; oc < ov.channels; oc++)', 'sum +=', 60, 90, { size: 21, width: 1800, lead: 1.55 });
  c.show();
  say('真实的卷积，还多了一维通道。写成代码，就是六层循环。看起来很多，但每一层的意思都很单纯。');
  say('最外面三层，决定要算哪一个输出。哪个通道，哪一行，哪一列。', { '最外面': () => c.focus('for (int oc', 'for (int ow') });
  say('先从 bias 开始累加。', { 'bias': () => c.focus('float sum') });
  say('接下来两层，走过窗口里的每一格。', { '两层': () => c.focus('for (int kh', 'for (int kw') });
  say('最里面一层，走过所有的输入通道。然后，乘起来，加上去。', { '最里面': () => c.focus('for (int ic'), '乘起来': () => c.focus('sum +=') });
  const t = text(960, 850, '一次「乘起来，加上去」= 1 MAC（Multiply-Accumulate）', { size: 40, weight: 700, color: MXU[0] });
  say('这样乘一次、加一次，就叫做一个 MAC，中文是乘加。', { 'MAC': () => t.show() });
});

scene('最重要的公式', () => {
  heading('输入行 = 输出行 × stride + 窗口行 − pad', { on: true });
  say('这六层循环里，最需要理解的，是这一条公式。它告诉我们，要算某一个输出的时候，应该去读输入的哪一行。');
  const Y = r => 340 + r * 84, inp = [-1, 0, 1, 2, 3].map((r, i) => box(480, Y(i), 380, 76, r < 0 ? '补上的 0' : `输入第 ${r} 行`, r < 0 ? GRAY : DMA, { size: 34, r: 6, dash: r < 0 ? '10 8' : undefined, on: true })), o = [0, 1, 2, 3].map(i => box(1440, Y(i + 1) , 380, 76, `输出第 ${i} 行`, SPM, { size: 34, r: 6, on: true }));
  const win = box(480, Y(1), 410, 3 * 84 + 6, '', RED, { r: 10, sw: 8 }); win.node.firstChild.setAttribute('fill-opacity', 0);
  const l = arrow([[1250, Y(1)], [690, Y(1)]], { color: RED[0], width: 6 });
  const f = text(960, 800, '0 × 1 + 0 − 1 = −1', { size: 52, mono: true, weight: 700 });
  say('手算一次。步长是 1，四周补一圈 0。要算输出的第 0 行，窗口的第 0 行。', { '第 0 行': () => { win.show(); l.to({ p: 1 }); } });
  say('0 乘 1，加 0，减 1，等于负 1。', { '0 乘 1#1': () => f.show() });
  say('可是，第负 1 行并不存在。它就是我们补上去的 0。', { '第负': () => inp[0].pop() });
  const k = text(960, 880, '0 乘以任何权重都是 0，所以直接 continue 跳过', { size: 36, color: SOFT });
  say('0 乘以任何权重，都还是 0。所以代码里，直接跳过去就好。', { '跳过去': () => k.show() });
  say('请记住这条公式。第 09 章切块的时候，我们会反过来用它。已经知道要输出哪几行，倒推需要读哪几行。');
});

scene('计算量有多大？', () => {
  heading('一个 28×28、16 → 16 通道、3×3 的卷积', { on: true });
  const p = [['28 × 28', '每个输出位置'], ['× 16', '每个输出通道'], ['× 3 × 3', '窗口的每一格'], ['× 16', '每个输入通道']].map(([a, b], i) => [box(330 + i * 420, 320, 370, 130, a, [SPM, SPM, MXU, DMA][i], { size: 50, mono: true }), text(330 + i * 420, 425, b, { size: 32, color: SOFT })]);
  say('来算算看，一个卷积要做多少次乘加。');
  const on = i => () => showAll(p[i]);
  say('输出有 28 乘 28 个位置，16 个通道。每一个输出，要看 3 乘 3 的窗口，和 16 个输入通道。', { '28#1': on(0), '16 个通道': on(1), '3 乘 3#1': on(2), '16 个输入': on(3) });
  const r = text(960, 540, '= 1,806,336 次乘加', { size: 70, weight: 700, mono: true, color: MXU[0] });
  say('全部乘起来，是一百八十万次。', { '一百八十万': () => r.show().pop() });
  const w = text(960, 660, '权重只有 16 × 16 × 9 = 2,304 个', { size: 46, mono: true });
  say('可是它的权重，只有 2304 个。', { '2304#1': () => w.show() });
  const u = text(960, 770, '同一份权重，被用了 28 × 28 = 784 次', { size: 46, weight: 600, color: DMA[0] });
  say('也就是说，同一份权重，被重复用了 784 次。这就是为什么，卷积的计算多，权重少。', { '重复': () => u.show() });
  const g = text(960, 860, '全连接层相反：每个权重只用一次', { size: 40, color: SOFT });
  say('全连接层刚好相反。每一个权重，只用一次就没用了。', { '全连接层': () => g.show() });
});

scene('一份代码，两种布局', () => {
  const c = code(DIR + 'interpreter.h', 'struct ActivationView {', '^};', 60, 110, { size: 30, width: 860 });
  c.show();
  say('还有一个问题。下一章，我们会把布局从 NCHW，转成 NHWC。难道每个函数，都要写两份吗？');
  const e = box(1420, 200, 860, 110, 'h × stride_h + w × stride_w + c × stride_c', MXU, { size: 32, mono: true });
  say('不用。第 01 章的 stride，可以帮我们解决。不管哪一种布局，位置都用同一条公式来算。', { '同一条': () => e.show() });
  const t = table(620, 560, [260, 260, 260, 260], [['', 'stride_h', 'stride_w', 'stride_c'], ['NCHW', 'W', '1', 'H × W'], ['NHWC', 'W × C', 'C', '1']], { size: 34, h: 90, mono: [1, 2, 3] });
  say('不一样的，只有这三个数字而已。', { '三个数字': () => t.show() });
  say('一份代码，两种布局都能跑。这就是第 01 章那条公式，第一次发挥威力。');
});

scene('其他的运算', () => {
  heading('每个运算，就是一个小函数（kernel）', { on: true });
  const show = (y, name, pal, inp, out, note) => [box(330, y, 300, 100, name, pal, { solid: true, size: 40, mono: true }), text(560, y, inp, { size: 44, mono: true, anchor: 'start' }), text(1130, y, '→　' + out, { size: 44, mono: true, anchor: 'start', weight: 700 }), text(1780, y, note, { size: 32, anchor: 'end', color: SOFT })];
  const r = [show(290, 'Relu', VPU, '-3  5  -1  8', '0  5  0  8', '负数变成 0'), show(430, 'MaxPool', VPU, '1  7  3  4', '7', '取最大'), show(570, 'AvgPool', VPU, '1  7  3  5', '4', '取平均'), show(710, 'Add', VPU, '2  3 + 10  20', '12  23', '逐个相加')], on = i => () => showAll(r[i]);
  say('除了卷积和全连接层，其他的运算都很短。每一个运算，就是一个小小的函数，业界把它叫做 kernel。');
  say('ReLU，把负数变成 0，正数保持不变。', { 'ReLU': on(0) });
  say('最大池化，在窗口里面挑出最大的那一个。平均池化，就是取平均。', { '最大池化': on(1), '平均池化': on(2) });
  say('加法，把两份数据，一个对一个地加起来。残差连接用的就是它。', { '加法': on(3) });
  const t = text(960, 850, 'eval_node：看运算的种类，决定要叫哪一个函数', { size: 40, weight: 600, color: MXU[0] });
  say('而解释器要做的，只是看看运算的种类，决定要叫哪一个函数。', { '种类': () => t.show() });
});

scene('Softmax 的小陷阱', () => {
  heading('Softmax：把分数变成概率', { on: true });
  const X = i => 480 + i * 320, a = [101, 102, 103, 100].map((v, i) => box(X(i), 290, 240, 110, v, GRAY, { size: 48 })), b = ['溢出', '溢出', '溢出', '溢出'].map((v, i) => box(X(i), 460, 240, 110, v, RED, { size: 44 })), c = [-2, -1, 0, -3].map((v, i) => box(X(i), 640, 240, 110, v, SPM, { size: 48 })), d = ['0.087', '0.237', '0.644', '0.032'].map((v, i) => box(X(i), 810, 240, 110, v, VPU, { size: 44, mono: true }));
  const T = (y, s) => text(300, y, s, { size: 34, anchor: 'end', weight: 600 }), l = [T(290, '分数'), T(460, 'exp(x)'), T(640, '减掉最大值'), T(810, '概率')];
  say('其他的运算，都很短。这里只提两个有趣的细节。第一个是 Softmax。它要把一排分数，变成加起来等于 1 的概率。', { '一排分数': () => { showAll(a); l[0].show(); } });
  say('计算的时候，要用到指数。可是指数长得太快了，大约到 100，就已经超过 float 能表示的上限。', { '超过': () => { showAll(b); l[1].show(); } });
  say('解法很简单。全部先减掉最大值。数学上，结果完全不变，而最大的那一个，变成 0，永远都安全。', { '减掉': () => { showAll(c); l[2].show(); }, '安全': () => { showAll(d); l[3].show(); } });
});

scene('BatchNorm 只是一条直线', () => {
  heading('y = (x − mean) × γ ÷ √(var + eps) + β', { on: true });
  say('第二个细节，是 BatchNorm。公式看起来很复杂，有平均值，有方差，还有两个参数。');
  const n = text(960, 330, 'mean、var、γ、β：训练完就固定了', { size: 44 });
  say('但是在推理的时候，这四个东西都已经固定了。', { '固定': () => n.show() });
  const y = text(960, 480, 'y = a × x + b', { size: 90, mono: true, weight: 700, color: MXU[0] });
  say('所以整理一下，它其实就只是，乘上一个数字，再加上一个数字。', { '乘上': () => y.show() });
  const g = text(960, 650, '下一章：把它整个消灭', { size: 46, weight: 600, color: RED[0] });
  say('请记住这件事。下一章，我们会利用这一点，把 BatchNorm 整个消灭掉。', { '消灭': () => g.show() });
});

scene('跑起来', () => {
  const t = terminal('./build/ch03_interpreter', '== 1.', 'labels:', { y: 110, size: 29 });
  t.show();
  say('来看真实的输出。第一段，就是刚才手算的卷积。16、18、22、24，完全正确。', { '第一段': () => t.reveal('== 1.', 'result [1'), '16#1': () => t.focus('result [1') });
  say('第二段，用真正的模型，辨认八张图片，再和 PyTorch 比较。', { '第二段': () => t.unfocus().reveal('== 2.', 'labels:') });
  say('预测的数字，和正确的标签一模一样。', { '预测': () => t.focus('mlp predictions', 'labels:') });
  const b = text(960, 640, '最大差距 1.2e-07 = 0.00000012', { size: 54, weight: 700, mono: true, color: SPM[0] });
  say('而且和 PyTorch 的最大差距，只有大约一千万分之一。', { '最大差距': () => b.show() });
});

scene('为什么差距不是 0？', () => {
  heading('浮点数的加法，每一次都会四舍五入', { on: true });
  const a = text(960, 330, '(0.1 + 0.2) + 0.3 = 0.6000000000000001', { size: 50, mono: true }), b = text(960, 440, '0.1 + (0.2 + 0.3) = 0.6', { size: 50, mono: true });
  say('你可能会问，为什么差距不是 0？因为浮点数的加法，每一次都会四舍五入。');
  say('而且顺序不同，舍入的结果就不同。', { '顺序不同': () => { a.show(); b.show(0.3, 0.5); } });
  say('PyTorch 为了速度，会用不同的顺序相加，所以最后几位数会不一样。');
  const w = text(960, 610, '✗  a == b', { size: 54, mono: true, color: RED[0], weight: 700 }), r = text(960, 720, '✓  abs(a − b) < 0.00001', { size: 54, mono: true, color: SPM[0], weight: 700 });
  say('因此比较浮点数，不能用等于，要看差距是不是够小。', { '不能用': () => w.show(), '差距': () => r.show() });
  const n = text(960, 860, '第 05 章换成整数以后：一个 bit 都不能差', { size: 40, weight: 600, color: MXU[0] });
  say('等到第 05 章，换成整数，加法就没有舍入的问题了。那个时候，我们会要求，一个 bit 都不能差。', { '一个 bit': () => n.show() });
});

mistakesScene('接着看四个常见的错误。', [
  ['用 == 比较浮点数的结果', '正确的程序，也会测试失败', '第一个，用等于，去比较浮点数的结果。明明程序是对的，测试却会失败。要用误差的上限。', '测试却'],
  ['MaxPool 的初始值设成 0', '全是负数的区域会得到 0；要从负无穷开始', '第二个，做最大池化的时候，初始值设成 0。如果整个区域都是负数，就会错误地得到 0。应该从负无穷大开始。', '应该'],
  ['补边当成重复边缘的像素', '只有图片边缘会错，很难发现', '第三个，把补 0，误会成重复边缘的像素。这样只有图片的边缘会错，非常难发现。', '边缘会错'],
  ['在解释器里「顺手」做优化', '标准答案自己变得不可信', '第四个，在解释器里面，顺手做优化。标准答案一旦变得复杂，自己就不可信了。请让它永远保持最笨的写法。', '不可信'],
]);

scene('故意改错一行', () => {
  heading('你的测试，抓得到错误吗？', { on: true });
  const a = box(960, 290, 1300, 110, 'v = std::max(v, 0.0f);', SPM, { size: 44, mono: true }), b = box(960, 460, 1300, 110, 'v = std::max(v, 0.1f);', RED, { size: 44, mono: true }), l = arrow([[960, 350], [960, 400]]);
  a.show();
  say('这里有一个很有用的练习。把 ReLU 里面的 0，故意改成 0.1，然后重新编译，再跑一次测试。', { '0.1#1': () => { l.to({ p: 1 }); b.show(); } });
  files['测试'] = 'ctest --test-dir build\n...\ntest_frontend ...... ***Failed';
  const t = terminal('测试', 'ctest', 'test_frontend', { x: 460, y: 570, width: 1000, size: 32, title: '终端（示意）' });
  say('你会看到，至少有一个测试失败了。因为它会直接和 PyTorch 的答案比较。', { '失败': () => { t.show(); t.reveal('ctest', 'test_frontend', 0.2); } });
  say('一个好的测试集，应该要做到，不管你改错哪一行，都会被发现。做完以后，别忘了改回来。');
});

quizScene(() => {
  heading('MLP 总共要做几次乘加？', { on: true });
  const c = chain(['784→128', '128→64', '64→10'], 460, 500, 320, { w: 340, h: 120, size: 44, pal: () => MXU });
  c.show();
  say('最后来做一题。我们的 MLP 有三层。784 到 128，128 到 64，64 到 10。请问总共要做几次乘加？');
}, () => {
  const v = ['100,352', '8,192', '640'].map((s, i) => text(460 + i * 500, 460, s, { size: 56, mono: true, weight: 600 }));
  say('全连接层，每个权重只用一次，所以输入乘输出就可以了。第一层十万，第二层八千，第三层 640。', { '第一层': () => v[0].show(), '第二层': () => v[1].show(), '第三层': () => v[2].show() });
  const r = text(960, 640, '= 109,184 次', { size: 84, weight: 700, mono: true, color: MXU[0] });
  say('加起来，是 109184 次。这个数字，在第 14 章还会再出现一次。', { '109184#1': () => r.show().pop() });
});

scene('再来一题', () => {
  heading('输入 5×5，kernel 3，stride 2，不补边', { on: true });
  const S = 92, X = 420, Y = 270, g = Array.from({ length: 25 }, (_, i) => box(X + (i % 5) * S, Y + Math.floor(i / 5) * S, S, S, '', DMA, { r: 3, on: true }));
  const win = box(X + S, Y + S, 3 * S + 10, 3 * S + 10, '', RED, { r: 8, sw: 9, on: true }); win.node.firstChild.setAttribute('fill-opacity', 0);
  const o = [0, 1, 2, 3].map(i => box(1300 + (i % 2) * 150, 380 + Math.floor(i / 2) * 150, 150, 150, `[${Math.floor(i / 2)}, ${i % 2}]`, SPM, { size: 38, mono: true, r: 4 }));
  say('再来看一个步长是 2 的例子。输入 5 乘 5，卷积核是 3，不补边。输出会有多大？');
  const f = text(960, 800, '(5 − 3) ÷ 2 + 1 = 2', { size: 54, mono: true, weight: 700 });
  say('用上一堂的公式。5 减 3，除以 2，再加 1，等于 2。所以输出是两行两列。', { '5 减': () => f.show(), '两行': () => showAll(o) });
  say('窗口每次不是走一格，而是跳两格。', { '跳两格': () => win.to({ x: X + 3 * S }, 0.7) });
  const h = text(960, 885, '输出第 1 行：1 × 2 + 0 … 1 × 2 + 2 = 输入第 2、3、4 行', { size: 40, mono: true, color: MXU[0], weight: 600 });
  say('那么，输出的第 1 行，会用到输入的哪几行？套用公式，是第 2、第 3 和第 4 行。', { '第 1 行': () => { win.to({ x: X + 3 * S, y: Y + 3 * S }, 0.7); o[3].pop(); }, '套用': () => h.show() });
});

summaryScene([
  ['解释器又慢又简单，才能当标准答案', '总结一下。解释器又慢又简单，正因为这样，才能当标准答案。'],
  ['卷积 = 盖住、相乘、相加、移动', '卷积就是盖住，相乘，相加，然后移动。'],
  ['输入行 = 输出行 × stride + 窗口行 − pad', '最重要的公式，是从输出的位置，找到输入的位置。'],
  ['浮点比差距，整数要完全相等', '浮点数比较差距，整数要完全相等。'],
], ['下一章：图优化', '有了标准答案，我们就可以放心地动手改写了。下一章，开始优化。']);
