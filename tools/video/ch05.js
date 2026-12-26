// Chapter 05: int8 quantization.
// uses: steps/ch05_quantize/images/ch05_perchannel.svg, steps/ch05_quantize/quant_math.h, steps/ch05_quantize/quantize.cpp, steps/ch05_quantize/interpreter_int8.cpp, ./build/ch05_quantize
'use strict';
window.CHAPTER = 'TinyNPU · 第 05 章 int8 量化';
const DIR = 'steps/ch05_quantize/', OUT = './build/ch05_quantize';

opening(5, 'int8 量化', '用 255 个刻度，量所有的小数', '大家好，这是第 05 章，量化。今天我们要把模型里的小数，变成 8 位的整数。体积缩小到四分之一，准确率几乎不变。');

scene('为什么要量化？', () => {
  const a = Array.from({ length: 4 }, (_, i) => box(520 + i * 150, 260, 150, 110, '', DMA, { r: 4 })), at = text(400, 260, 'float32', { size: 42, mono: true, anchor: 'end', weight: 600 }), an = text(1150, 260, '4 个字节', { size: 38, anchor: 'start', color: SOFT }), b = box(520, 420, 150, 110, '', SPM, { r: 4 }), bt = text(400, 420, 'int8', { size: 42, mono: true, anchor: 'end', weight: 600 }), bn = text(1150, 420, '1 个字节：−128 到 127 的整数', { size: 38, anchor: 'start', color: SOFT });
  say('我们的权重，现在是 32 位的浮点数，每一个占 4 个字节。', { '4 个#1': () => { showAll(a); at.show(); an.show(); } });
  say('如果改成 int8，也就是负 128 到 127 的整数，每一个只要 1 个字节。', { 'int8': () => { b.show(); bt.show(); bn.show(); } });
  const l = bullets([['搬运量变成 1/4', '第 00 章：搬数据才是瓶颈'], ['电路更小、更省电', '同样的面积，可以放更多乘法器']], { x: 330, y: 600, gap: 140, size: 44, color: SPM });
  say('这样有两个好处。第一，要搬的数据，变成四分之一。还记得吗？搬数据，才是真正的瓶颈。', { '第一': l.on(0) });
  say('第二，整数的乘法器，比浮点的简单很多。同样大小的芯片，可以放得更多。', { '第二': l.on(1) });
});

scene('精度的代价', () => {
  const cost = heading('代价：精度');
  const a = text(960, 330, '173.482 公分', { size: 90, weight: 700, mono: true }), b = text(960, 520, '173 公分', { size: 90, weight: 700, mono: true, color: SPM[0] }), l = arrow([[960, 390], [960, 460]]);
  say('代价是什么呢？是精度。但是神经网络很耐操。数字稍微歪一点，答案通常不会变。', { '是精度': () => cost.show() });
  say('就好像，身高 173.482 公分，说成 173 公分，完全不影响你判断，他比 160 公分的人高。', { '身高': () => a.show(), '说成': () => { l.to({ p: 1 }); b.show(); } });
  const t = text(960, 720, '训练时本来就充满噪声，模型早就习惯了', { size: 42, color: SOFT });
  say('训练的时候，本来就充满了噪声，模型早就习惯了。', { '噪声': () => t.show() });
});

const TICK = (v, max = 2.54) => 960 + v / max * 780;
scene('scale：一把尺', () => {
  heading('准备一把有 255 个刻度的尺', { on: true });
  const line = svg('line', { x1: TICK(-2.54), x2: TICK(2.54), y1: 420, y2: 420, stroke: INK, 'stroke-width': 5 });
  for (let i = -127; i <= 127; i += 5) svg('line', { x1: TICK(i * 0.02), x2: TICK(i * 0.02), y1: 420, y2: 440, stroke: SOFT, 'stroke-width': 2 });
  const F = [[-2.54, '−2.54'], [0, '0'], [2.54, '2.54']].map(([v, s]) => text(TICK(v), 360, s, { size: 38, mono: true, color: DMA[0], weight: 600 })), I = [[-2.54, '−127'], [0, '0'], [2.54, '127']].map(([v, s]) => text(TICK(v), 485, s, { size: 38, mono: true, color: SPM[0], weight: 600 }));
  say('想法很简单。准备一把有 255 个刻度的尺，把每一个小数，都对齐到最近的刻度。');
  say('尺的上面是原本的小数，下面是整数。最大的小数，对应到 127。0 对应到 0。', { '小数': () => F.forEach(e => e.show()), '整数': () => I.forEach(e => e.show()) });
  const s = box(960, 610, 900, 110, 'scale = 最大绝对值 ÷ 127', MXU, { size: 48, solid: true });
  say('一格代表多少，就叫做 scale。它等于最大的绝对值，除以 127。', { 'scale': () => s.show() });
  const u = text(560, 750, '变整数：q = round(x ÷ scale)', { size: 40, mono: true }), d = text(1400, 750, '变回来：x ≈ q × scale', { size: 40, mono: true });
  say('要变成整数，就除以 scale，再四舍五入。要变回来，就乘上 scale。', { '变成': () => u.show(), '变回来': () => d.show() });
  const c = text(960, 860, 'scale 越小越精确，但能表示的范围也越小', { size: 42, weight: 600, color: RED[0] });
  say('scale 越小，就越精确，但是能表示的范围也越小。这是量化唯一的核心取舍。', { '越小': () => c.show() });
});

scene('手算四个数字', () => {
  heading('最大值 2.54 → scale = 2.54 ÷ 127 = 0.02', { on: true });
  const t = table(260, 240, [350, 350, 350, 350], [['原本', '整数', '变回来', '误差'], ['0.500', '25', '0.500', '0.000'], ['0.013', '1', '0.020', '0.007'], ['−1.000', '−50', '−1.000', '0.000']], { size: 40, h: 110, mono: [0, 1, 2, 3], align: ['end', 'end', 'end', 'end'] });
  t.on(0)();
  say('用真实的数字算一次。如果最大值是 2.54，那么 scale 就是 0.02。');
  say('0.5，除以 0.02，等于 25。变回来，还是 0.5，没有误差。', { '0.5#1': t.on(1) });
  say('0.013 呢？除完是 0.65，四舍五入变成 1。变回来是 0.02，误差是 0.007。', { '0.013#1': t.on(2), '误差': t.mark(2) });
  say('负数也一样。负 1，变成负 50。', { '负 1#1': () => { t.on(3)(); t.unmark(); } });
  const e = text(960, 780, '误差最多是半格 = 0.01', { size: 48, weight: 700, color: SPM[0] });
  say('不管是哪一个数字，误差最多就是半格，在这里是 0.01。', { '半格': () => e.show() });
});

scene('校准：最大值从哪里来？', () => {
  const a = box(500, 260, 640, 180, '权重', DMA, { size: 50, sub: '编译时就知道，直接找最大值' }), b = box(1420, 260, 640, 180, '中间结果', MXU, { size: 50, sub: '要看输入图片，编译时不知道' });
  say('那么，最大值要从哪里来？权重很简单，编译的时候就知道了，直接找就好。', { '权重': () => a.show() });
  say('但是中间结果，要看输入的是什么图片，编译的时候不知道。', { '中间结果': () => b.show() });
  const im = Array.from({ length: 16 }, (_, i) => box(360 + (i % 8) * 80, 490 + Math.floor(i / 8) * 80, 70, 70, [7, 2, 1, 0, 4, 1, 4, 9, 5, 9, 0, 6, 9, 0, 1, 5][i], GRAY, { size: 34, r: 6 })), r = box(1180, 530, 300, 130, '解释器', SPM, { size: 44, solid: true }), m = box(1620, 530, 300, 130, '记录最大值', MXU, { size: 40 }), l = [arrow([[965, 530], [1022, 530]]), arrow([[1332, 530], [1462, 530]])];
  say('所以，我们拿几十张样本图片，用解释器跑一遍，把每个地方出现过的最大值，记录下来。', { '样本': () => showAll(im, 0.04), '解释器': () => { l[0].to({ p: 1 }); r.show(); }, '记录': () => { l[1].to({ p: 1 }); m.show(); } });
  const t = text(960, 730, '校准（calibration）：64 张图片，不用标签，不用重新训练', { size: 42, weight: 700, color: MXU[0] });
  say('这个步骤，叫做校准。我们只用了 64 张图片，不需要标签，也不需要重新训练。', { '校准': () => t.show() });
  const n = text(960, 840, '卷积后面接 ReLU → 用 ReLU 之后的范围，不浪费刻度在负数上', { size: 38, color: SOFT });
  say('还有一个聪明的小细节。如果卷积后面接 ReLU，负数反正会被丢掉，就不要浪费刻度在负数上。所以直接用 ReLU 之后的范围。', { '负数': () => n.show() });
});

scene('代码：calibrate', () => {
  const c = code(DIR + 'quantize.cpp', 'for (const Tensor& sample : samples) {', 'm = std::max(m', 60, 100, { size: 26, width: 1800 });
  c.show();
  say('校准的代码，只有几行。每一张样本图片，都用解释器跑一遍。', { '每一张': () => c.focus('for (const Tensor& sample'), '解释器': () => c.focus('run_graph_all') });
  say('中间这两行，是为了进阶篇准备的。有的模型不只一个输入，多出来的，就先填 0。我们的模型只有一个输入，所以这里什么都不会发生。', { '中间': () => c.focus('std::vector<Tensor> inputs', 'for (size_t i = 1'), '填 0': () => c.focus('for (size_t i = 1') });
  say('还记得吗？第 03 章，我们把每一个中间结果，都留了下来。现在就派上用场了。');
  say('走过每一个结果里的每一个数字，取绝对值，留下最大的。', { '走过': () => c.focus('for (const auto& entry'), '最大的': () => c.focus('m = std::max(m') });
  c.unfocus();
  const t = text(960, 640, '对称量化：0 对应到 0', { size: 46, weight: 700, color: MXU[0] }), u = text(960, 730, '非对称量化（有 zero point）：更精确一点，但计算更麻烦', { size: 40, color: SOFT });
  say('顺便说明一下，像这样 0 对应到 0 的做法，叫做对称量化。', { '对称量化': () => t.show() });
  say('还有另外一种，叫非对称量化，会更精确一点点，但是计算比较麻烦，所以我们不用。', { '非对称': () => u.show() });
  const w = text(960, 830, '不用重新训练 = 训练后量化（post-training quantization）', { size: 40, color: SOFT });
  say('而不需要重新训练的这种方法，就叫做训练后量化。', { '训练后': () => w.show() });
});

scene('只用整数做乘法', () => {
  heading('y = w · x + b，怎么用整数来算？', { on: true });
  const M = (y, s, o) => text(960, y, s, Object.assign({ size: 48, mono: true }, o));
  const a = M(280, 'sy·qy = Σ (sw·qw) · (sx·qx) + b'), b = M(420, 'qy = (sw·sx ÷ sy) × ( Σ qw·qx + qb )', { weight: 700 });
  say('接着是最关键的部分。真正的计算，是权重乘输入，再全部加起来。我们把每一个小数，都换成 scale 乘上整数。', { '换成': () => a.show() });
  say('scale 是常量，可以全部提到括号外面，变成一个倍率。', { '提到': () => b.show() });
  const c = box(740, 560, 620, 110, '倍率 M：唯一的小数', RED, { size: 40 }), d = box(1400, 560, 580, 110, '括号里：全部是整数', SPM, { size: 40 });
  say('括号里面，全部都是整数。只剩下外面这个倍率，是小数。', { '括号': () => d.show(), '外面': () => c.show() });
  const e = text(960, 720, '784 × 128 × 127 ≈ 1,270 万　<　int32 的 21 亿', { size: 42, mono: true });
  say('累加的时候，要用 32 位的整数来装。最大可能是一千两百多万，离 32 位的上限 21 亿，还很远，所以不会溢出。', { '一千两百': () => e.show() });
  say('那么，这个讨厌的小数倍率，要怎么办呢？');
});

scene('乘小数，但是不用小数', () => {
  heading('定点数：乘整数，再右移', { on: true });
  const a = text(960, 270, 'M = 0.0072 ≈ 1979120930 ÷ 2³⁸', { size: 56, mono: true, weight: 700 });
  say('芯片不想为了它，多放一个浮点单元。所以我们用一个小技巧，叫做定点数。');
  say('例如 0.0072，可以写成一个很大的整数，除以 2 的 38 次方。', { '0.0072#1': () => a.show() });
  const b = text(960, 380, '除以 2 的次方 = 二进制右移，几乎免费', { size: 42, color: SPM[0], weight: 600 });
  say('而除以 2 的次方，在二进制里面，就只是往右移。对硬件来说，几乎是免费的。', { '往右移': () => b.show() });
  const c = code(DIR + 'quant_math.h', 'inline int64_t rounding_shift', '^}', 210, 460, { size: 32, width: 1500 });
  say('代码只有一行。先乘上去，然后右移。', { '代码': () => c.show(), '右移': () => c.focus('return') });
  const d = text(960, 745, '72.6 舍去 → 72　　　72.6 + 0.5 舍去 → 73', { size: 46, mono: true });
  say('为什么要先加上一个东西呢？因为右移会直接舍去小数。先加半格，再舍去，就变成四舍五入了。', { '先加上': () => c.focus('return'), '半格': () => d.show() });
  const e = text(960, 850, 'requantize(10000) = 72　　　10000 × 0.0072 = 72', { size: 44, mono: true, weight: 700, color: MXU[0] });
  say('试试看，10000 乘 0.0072，答案是 72，完全正确。', { '10000#1': () => e.show() });
});

scene('一个输出是怎么算出来的', () => {
  heading('全程只有整数', { on: true });
  const S = [['int8 输入', DMA, '8 位'], ['乘加', MXU, '32 位'], ['加 bias', MXU, '32 位'], ['乘 mult', VPU, '64 位'], ['右移', VPU, ''], ['夹住', SPM, '8 位']], b = S.map(([n, p, s], i) => box(210 + i * 300, 400, 230, 150, n, p, { size: 40, sub: s })), l = S.slice(1).map((_, i) => arrow([[210 + i * 300 + 118, 400], [210 + i * 300 + 180, 400]], { width: 5, head: 16 }));
  const on = i => () => { b[i].show(); if (i) l[i - 1].to({ p: 1 }, 0.3); };
  say('我们把整个流程串起来。int8 的输入，先做乘加，放进 32 位的累加器。', { 'int8': on(0), '乘加': on(1) });
  say('加上 bias，然后乘上那个大整数，再右移。', { '加上': on(2), '乘上': on(3), '右移': on(4) });
  say('最后夹在负 128 到 127 之间，就得到 int8 的输出。', { '夹在': on(5) });
  const t = text(960, 600, '重量化 requantization', { size: 56, weight: 700, color: MXU[0] });
  say('把 32 位的大数字，缩回 8 位的这个步骤，叫做重量化。它几乎出现在每一颗 AI 芯片里。', { '重量化': () => t.show() });
  const n = text(960, 740, '解释器和芯片模拟器，共用 quant_math.h 里的同一个函数', { size: 40 });
  say('还有一个重要的安排。解释器，和下一章的芯片模拟器，会共用同一个函数。只要舍入有一点点不同，就没有办法做到一个 bit 都不差。', { '共用': () => n.show() });
});

scene('每个通道一把尺', () => {
  const f = figure(DIR + 'images/ch05_perchannel.svg', { w: 1450 });
  f.show();
  say('还可以做得更好。同一层里面，有的通道权重很大，有的通道权重很小。');
  say('如果整层共用一把尺，小的那个通道，只能用到几个刻度，几乎全部变成 0。', { '共用': () => f.spot('整层共用一个 scale', '只用到') });
  say('解法很直接，让每一个通道，都有自己的尺。小的通道，也能用满所有的刻度。', { '自己的': () => f.spot('每个通道自己的 scale', '用满') });
  f.clear();
  say('而且代价几乎是零。因为重量化，本来就是每个输出通道做一次，只要换成各自的倍率就好了。');
});

scene('代码：每个通道', () => {
  const c = code(DIR + 'quantize.cpp', 'for (int c = 0; c < channels; c++) {', 'to_fixed_point(s_bias', 60, 90, { size: 24, width: 1800, lead: 1.5 });
  c.show();
  say('来看代码。每一个输出通道，走一次循环。', { '每一个': () => c.focus('for (int c = 0') });
  say('先找出这个通道最大的权重，得到它自己的 scale。', { '最大的': () => c.focus('biggest = std::max'), '自己的': () => c.focus('double s_w') });
  say('接着，把每一个权重，变成整数。', { '变成整数': () => c.focus('std::llround', 'clamp_i8') });
  say('Bias 也要变成整数。它的 scale，是输入的 scale，乘上权重的 scale。', { 'Bias': () => c.focus('qb.i32[c]'), '输入的': () => c.focus('double s_bias') });
  say('最后，算出这个通道的倍率，换成一个整数，和一个右移的位数。', { '倍率': () => c.focus('to_fixed_point(s_bias') });
  say('这里的 s out，就是输出的 scale。整层通常只有一个，所以永远取第 0 个。到了进阶篇，才会每个特征，都有自己的一个。', { '第 0': () => c.focus('to_fixed_point(s_bias') });
  const t = text(960, 860, '太大的浮点数，要先夹住，再转型：否则是 C++ 的未定义行为', { size: 38, weight: 600, color: RED[0] });
  say('这里还有一个小陷阱。太大的浮点数，如果直接转成整数，在 C++ 里是未定义的行为。所以要先夹住，再转型。', { '先夹住': () => { c.focus('std::min(1e9'); t.show(); } });
});

scene('加法的陷阱', () => {
  heading('scale 不同，不能直接相加', { on: true });
  const A = box(420, 320, 460, 150, '25', DMA, { size: 60, sub: 'scale 0.02 → 代表 0.5' }), B = box(1500, 320, 460, 150, '25', MXU, { size: 60, sub: 'scale 0.1 → 代表 2.5' }), p = text(960, 320, '+', { size: 90 });
  say('其他的运算呢？ReLU 和最大池化，只是比大小，可以直接在整数上做。但是加法，是初学者最常犯错的地方。');
  say('这里有两个 25。左边的 scale 是 0.02，代表 0.5。右边的 scale 是 0.1，代表 2.5。', { '左边': () => A.show(), '右边': () => { B.show(); p.show(); } });
  const x = text(960, 520, '25 + 25 = 50　✗', { size: 60, mono: true, color: RED[0], weight: 700 });
  say('它们可以加起来，等于 50 吗？当然不行。', { '50#1': () => x.show() });
  const y = text(960, 630, '就像公分和英寸，要先换成同一种单位', { size: 44, color: SOFT });
  say('这就像公分和英寸，不能直接相加，一定要先换成同一种单位。', { '公分': () => y.show() });
  const c = code(DIR + 'interpreter_int8.cpp', 'int64_t sum = static_cast<int64_t>(in[0]', 'rounding_shift(sum', 210, 700, { size: 28, width: 1500 });
  say('所以代码里，两边先各自乘上自己的倍率，加起来，最后再一起右移。', { '代码': () => c.show(), '各自': () => c.focus('int64_t sum', 'a.mult[1]'), '一起': () => c.focus('rounding_shift') });
});

scene('手算一次加法', () => {
  heading('0.5 + 2.5，用整数算一次', { on: true });
  const T = (y, s, o) => text(960, y, s, Object.assign({ size: 46, mono: true }, o));
  const a = T(270, '输出 scale = 0.1'), b = T(380, '左边的倍率 = 0.02 ÷ 0.1 = 0.2'), c = T(470, '右边的倍率 = 0.1 ÷ 0.1 = 1'), d = T(600, '25 × 0.2 + 25 × 1 = 30', { size: 60, weight: 700, color: MXU[0] }), e = T(720, '30 × 0.1 = 3.0　=　0.5 + 2.5　✓', { color: SPM[0], weight: 600 });
  say('我们来手算一次。假设输出的 scale 是 0.1。', { '0.1#1': () => a.show() });
  say('左边的倍率，是 0.02 除以 0.1，等于 0.2。右边的倍率，刚好是 1。', { '左边': () => b.show(), '右边': () => c.show() });
  say('25 乘 0.2，加上 25 乘 1，等于 30。', { '25 乘#1': () => d.show() });
  say('30 代表多少呢？乘上 0.1，是 3。正好就是 0.5 加 2.5。', { '30 代表#1': () => e.show() });
  const f = text(960, 840, 'AvgPool 也一样：把「除以格数」一起放进倍率里', { size: 40, color: SOFT });
  say('平均池化也很类似。加总以后，要除以格子的数量，我们就把这个除法，一起放进倍率里面。', { '一起': () => f.show() });
});

scene('图被分成三段', () => {
  heading('Softmax 留在 CPU 上，用浮点数算', { on: true });
  const S = [['f32', '在 CPU 上算', DMA, 300, 260], ['Quantize', '', GRAY, 570, 210], ['int8', '交给加速器', MXU, 960, 480], ['Dequantize', '', GRAY, 1350, 210], ['f32', 'Softmax', DMA, 1620, 260]].map(([n, s, p, x, w]) => box(x, 400, w, 170, n, p, { size: n.length > 6 ? 32 : 50, subsize: 32, mono: true, sub: s, solid: p === MXU }));
  say('Softmax 需要指数，用整数来算很麻烦，而且它只在最后出现一次。所以，我们让它留在 CPU 上，用浮点数来算。');
  say('于是整张图，被分成三段。前后是浮点数，中间是 int8，交给加速器。边界上，会自动插入转换的运算。', { '前后': () => { S[0].show(); S[4].show(); }, '中间': () => S[2].show(), '边界': () => { S[1].show(); S[3].show(); } });
  const t = text(960, 600, '中间这一大段，就是后面几章要编译的部分', { size: 44, weight: 600, color: MXU[0] });
  say('中间这一大段，就是后面几章，我们要编译的部分。', { '这一大段': () => { t.show(); S[2].pop(); } });
});

scene('跑起来', () => {
  const t = terminal(OUT, '== 1.', 'cnn: correct', { y: 90, size: 26, lead: 1.5 });
  t.show();
  say('来看真实的输出。前两段，就是我们手算过的例子，全部对得上。', { '前两段': () => t.reveal('== 1.', '  requantize(10000)') });
  say('第三段，比较整层一把尺，和每个通道一把尺。权重的平均误差，缩小了 1.3 到 1.9 倍。', { '第三段': () => t.reveal('== 3.', 'conv5 average'), '误差': () => t.focus('conv1 average', 'conv5 average') });
  say('第四段最重要。200 张测试图片，int8 答对的数量，和浮点数完全相同。', { '第四段': () => t.unfocus().reveal('== 4.', 'cnn: correct'), 'int8': () => t.focus('mlp: correct', 'cnn: correct') });
});

scene('准确率', () => {
  heading('完整的 1 万张 MNIST 测试图片', { on: true });
  const t = table(360, 260, [400, 400, 400], [['', 'float32', 'int8'], ['MLP', '97.93%', '97.93%'], ['CNN', '99.14%', '99.15%']], { size: 50, h: 130, mono: [1, 2], align: [null, 'end', 'end'] });
  say('再用完整的一万张测试图片来量。', { '一万张': t.on(0) });
  say('MLP，两边都是 97.93%。', { 'MLP': t.on(1) });
  say('CNN，从 99.14%，变成 99.15%。多答对了一张。', { 'CNN': t.on(2) });
  const n = text(960, 770, '多答对一张是运气，不代表量化会变准', { size: 42, color: SOFT });
  say('不要误会，那只是运气，不代表量化会让模型变准。而且这个任务很简单，更难的模型，通常会掉一点点准确率。', { '运气': () => n.show() });
});

mistakesScene('接着看三个常见的错误。', [
  ['累加器用了 int8 或 int16', '溢出，结果完全错乱；永远用 int32', '第一个，累加的时候，用了太小的整数。一溢出，结果就完全错乱了。永远要用 32 位。', '溢出'],
  ['校准的图片太少，或者太特别', '真实数据超出范围，全部被夹在 127', '第二个，校准的图片太少，或者太特别。真正的数据超出了范围，就会全部被夹在 127。', '超出'],
  ['解释器和芯片，舍入的方式不同', '永远差 1，要查很久；共用同一个函数', '第三个，解释器和芯片的舍入方式不同。结果永远都差 1，会让你查很久。所以要共用同一个函数。', '永远'],
]);

quizScene(() => {
  heading('累加器 = 5000，输出的 int8 是多少？', { on: true });
  const b = [['输入 scale', '0.02', DMA], ['权重 scale', '0.01', MXU], ['输出 scale', '0.05', SPM]].map(([n, v, p], i) => box(460 + i * 500, 320, 400, 160, v, p, { size: 56, mono: true, sub: n }));
  b.forEach(e => e.show());
  say('来做一题。输入的 scale 是 0.02，权重是 0.01，输出是 0.05。累加器里的数字是 5000。请问输出的 int8 是多少？', { '输入': () => b[0].pop(), '权重': () => b[1].pop(), '输出': () => b[2].pop() });
}, () => {
  const a = text(960, 520, 'M = 0.02 × 0.01 ÷ 0.05 = 0.004', { size: 54, mono: true }), c = text(960, 640, '5000 × 0.004 = 20', { size: 60, mono: true, weight: 700, color: MXU[0] }), d = text(960, 770, '验证：20 × 0.05 = 1.0　=　5000 × 0.0002', { size: 44, mono: true, color: SPM[0] });
  say('先算倍率。0.02 乘 0.01，除以 0.05，等于 0.004。', { '0.02#1': () => a.show() });
  say('5000 乘 0.004，答案是 20。', { '5000#1': () => c.show() });
  say('验证一下。20 乘 0.05，代表 1。累加器代表的，也正好是 1。', { '20#1': () => d.show() });
});

quizScene(() => {
  heading('最大绝对值是 6.35。2.0 会变成哪个整数？', { on: true });
  say('再来一题。某一层的输出，最大的绝对值是 6.35。请问 scale 是多少？2 会变成哪个整数？');
}, () => {
  const a = text(960, 320, 'scale = 6.35 ÷ 127 = 0.05', { size: 56, mono: true }), b = text(960, 450, '2.0 ÷ 0.05 = 40', { size: 56, mono: true, weight: 700, color: MXU[0] }), c = text(960, 580, '40 × 0.05 = 2.0，没有误差', { size: 50, mono: true, color: SPM[0] });
  say('6.35 除以 127，等于 0.05。', { '6.35#1': () => a.show() });
  say('2 除以 0.05，等于 40。变回来，正好是 2，没有误差。', { '2 除以#1': () => b.show(), '变回来': () => c.show() });
  const d = text(960, 760, '只用 1 张图片校准：MLP 198 / 200，CNN 200 / 200', { size: 44, weight: 600 }), e = text(960, 840, 'MNIST 的图片都很像；换成差异大的数据集，就不能这样做', { size: 38, color: SOFT });
  say('另外，你可以自己试试看，只用一张图片来校准。我们实际测试过，结果居然一张都没有掉。', { '一张都': () => d.show() });
  say('因为这些数字图片，长得都很像。如果换成内容差异很大的数据集，校准的图片太少，就会出问题。', { '很像': () => e.show() });
});

summaryScene([
  ['int8：用 255 个刻度的尺，量所有小数', '总结一下。量化，就是用一把 255 个刻度的尺，去量所有的小数。'],
  ['计算全程用整数，倍率 = 乘整数再右移', '计算全程用整数，小数的倍率，用乘整数再右移来代替。'],
  ['每个通道一把尺，几乎免费地提高精度', '每个通道用自己的尺，几乎免费地提高了精度。'],
  ['scale 不同，不能直接相加', 'scale 不同的数字，不能直接相加。'],
], ['下一章：TinyNPU 与模拟器', '下一章，我们要来认识，并且亲手写出，我们自己的芯片。']);
