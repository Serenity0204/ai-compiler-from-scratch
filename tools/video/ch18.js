// Chapter 18: softmax, GELU and LayerNorm with integers only.
// uses: steps/ch18_nonlinear/softmax_i8.cpp, steps/ch18_nonlinear/layer_norm_i8.cpp, steps/ch05_quantize/quantize.cpp, steps/ch09_tiling/tiling.cpp, ./build/ch18_nonlinear
'use strict';
window.CHAPTER = 'TinyNPU · 第 18 章 整数的非线性运算';

const DIR = 'steps/ch18_nonlinear/', SOFTMAX = DIR + 'softmax_i8.cpp', NORM = DIR + 'layer_norm_i8.cpp', OUT = './build/ch18_nonlinear';
const QUANT = 'steps/ch05_quantize/quantize.cpp', TILING = 'steps/ch09_tiling/tiling.cpp';

const rule = (x1, x2, y, color = LINE, width = 3) => new El(svg('line', { x1, x2, y1: y, y2: y, stroke: color, 'stroke-width': width }), { o: 0 });
// The strip of the exp table: a few of the 256 entries.
const TABLE = [[0, '1,048,576'], [1, '997,436'], [2, '948,791'], null, [20, '385,750'], null, [40, '141,909'], null, [255, '3']];
function expStrip(y, { on = false, filled = false } = {}) {
  const X = i => 330 + i * 170;
  const index = TABLE.map((e, i) => text(X(i), y - 62, e ? e[0] : '…', { size: 30, color: SOFT, on }));
  const cell = TABLE.map((e, i) => box(X(i), y, 160, 80, e ? (filled ? e[1] : '') : '…', e ? VPU : GRAY, { size: 30, on }));
  const names = [text(150, y - 62, '下标（差）', { size: 26, color: SOFT, on }), text(150, y + 10, '表', { size: 40, weight: 700, color: VPU[0], on })];
  return { index, cell, X, names, show: () => { showAll(names); showAll(index, 0.06); showAll(cell, 0.06); }, fill: i => cell[i].to({ label: TABLE[i][1] }, 0.2).pop() };
}

// ------------------------------------------------------------------ 1
scene('开场', () => {
  const big = text(960, 390, '整数的非线性运算', { size: 112, weight: 700, on: true });
  const small = text(960, 520, 'softmax、GELU、LayerNorm', { size: 50, color: SOFT, on: true });
  say('大家好。这一章要教一颗只会整数的芯片，算三个它原本不会的运算。');
  big.hide(); small.hide();
  const ops = [['softmax', '要算 exp，还要做除法'], ['GELU', '公式里有 erf'], ['LayerNorm', '要开根号，还要做除法']];
  const cards = ops.map(([n], i) => box(400 + i * 560, 320, 420, 140, n, VPU, { solid: true, size: 56, mono: true, r: 20 }));
  const why = ops.map(([, s], i) => text(400 + i * 560, 450, s, { size: 34, color: RED[0] }));
  say('它们是 softmax，GELU，还有 LayerNorm。', {
    'softmax': () => cards[0].show().pop(), 'GELU': () => cards[1].show().pop(), 'LayerNorm': () => cards[2].show().pop(),
  });
  say('里面有指数、除法和开根号，光靠相乘再相加，是算不出来的。', {
    '指数': () => why[0].show(), '除法': () => why[2].show(), '开根号': () => why[2].pop(), '光靠': () => why[1].show(),
  });
  const chip = box(960, 690, 900, 150, '芯片：只会整数', MXU, { size: 48, sub: '三条新指令' });
  say('我们会给芯片加三条新指令，全部只用整数，一个浮点电路都不需要。', {
    '三条': () => { chip.show(); cards.forEach((c, i) => c.to({ y: 690, x: 700 + i * 260, s: 0.001, o: 0 }, 1.2, 0.2 + i * 0.15)); why.forEach(e => e.hide()); },
    '浮点电路': () => chip.to({ label: '芯片：没有浮点电路', fill: SPM[1], stroke: SPM[0] }, 0.3).pop(),
  });
  const score = number(960, 360, 0, { size: 150, color: SPM[0] });
  const st = text(960, 510, '个问题全部答对，和解释器逐位一致', { size: 40, weight: 600 });
  say('最后，整个 attention 模型在芯片上跑完，题目全部答对。', {
    '整个': () => { chip.pop(); score.show().to({ value: 4935 }, 1.2); st.show(0.4, 0.8); }, '全部答对': () => score.pop(),
  });
});

// ------------------------------------------------------------------ 2
scene('整数芯片，怕什么？', () => {
  heading('为什么指数、除法、开根号很麻烦？', { on: true });
  const have = [['乘法', '3 × 4'], ['加法', '12 + 5'], ['比较', '17 > 9 ?']].map(([a, b], i) => box(520 + i * 440, 290, 360, 130, a, SPM, { size: 46, sub: b }));
  say('先看芯片手上有什么工具。整数的乘法、加法和比较，它做得又快又便宜。', {
    '乘法': () => have[0].show().pop(), '加法': () => have[1].show().pop(), '比较': () => have[2].show().pop(),
  });
  const q = text(960, 470, 'exp(−0.5) = 0.6065…', { size: 66, weight: 700, mono: true });
  const round = text(960, 580, '存成整数：只能是 0 或 1', { size: 40, color: RED[0], weight: 600 });
  say('第一个麻烦是指数函数。比如 e 的负 0.5 次方，大约是 0.6065。', { '指数函数': () => q.show(), '0.6065': () => q.pop() });
  say('这不是整数。硬塞进整数里，不是 0 就是 1，信息全丢了。', { '不是 0': () => round.show() });
  const series = ['1', '+ x', '+ x²/2', '+ x³/6', '+ x⁴/24', '+ …'].map((s, i) => box(360 + i * 240, 720, 210, 90, s, RED, { size: 36, mono: true }));
  const st = text(960, 840, 'exp(x) 是一串加不完的式子，每一项还带除法', { size: 34, color: SOFT });
  say('而且指数函数是一串加不完的式子，照着算又慢。', {
    '一串': () => series.forEach((b, i) => b.show(0.3, i * 0.22)), '又慢': () => st.show(),
  });
  [q, round, st, ...series].forEach(e => e.hide());
  const dv = box(560, 620, 620, 130, '除法', RED, { size: 52, sub: '要一位一位地试' });
  const rt = box(1360, 620, 620, 130, '开根号', RED, { size: 52, sub: '也要一位一位地试' });
  const bits = (x, n) => Array.from({ length: 8 }, (_, i) => box(x - 245 + i * 70, 760, 62, 62, '', GRAY, { r: 8 }));
  const b1 = bits(560), b2 = bits(1360);
  const name = text(960, 900, '非线性运算 nonlinear', { size: 50, weight: 700, color: RED[0] });
  say('第二个麻烦是除法。它要一位一位地试，比乘法慢得多。', {
    '除法': () => { dv.show(); showAll(b1, 0.03); }, '一位一位': () => b1.forEach((b, i) => b.to({ fill: DMA[1], stroke: DMA[0] }, 0.2, i * 0.22)),
  });
  say('开根号也一样。模拟器里两个各要 16 个周期。', {
    '开根号': () => { rt.show(); showAll(b2, 0.03); }, '也一样': () => b2.forEach((b, i) => b.to({ fill: DMA[1], stroke: DMA[0] }, 0.2, i * 0.12)),
    '16 个': () => { name.show(0.4, 1.2); dv.to({ label: '除法：16 周期' }, 0.2).pop(); rt.to({ label: '开根号：16 周期' }, 0.2).pop(); },
  });
});

// ------------------------------------------------------------------ 3
scene('交给 CPU 行不行？', () => {
  heading('那就交给 CPU 算？', { on: true });
  const chip = box(520, 420, 560, 250, '芯片', MXU, { size: 52, on: true }), cpu = box(1420, 420, 460, 250, 'CPU', DRAM, { size: 52, on: true });
  const data = box(520, 500, 150, 60, '数据', GOLD, { size: 30 });
  say('有人会说，芯片不会，那交给 CPU 不就好了？', { 'CPU': () => cpu.pop() });
  say('基础篇的模型就是这么做的。softmax 在模型的最后，只要交接一次。', {
    'softmax': () => data.show(), '交接一次': () => data.to({ x: 1420 }, 1.0),
  });
  data.hide();
  const count = number(960, 750, 0, { size: 110, color: RED[0] });
  const unit = text(960, 865, '生成一个字，要交接的次数', { size: 36, color: SOFT });
  const names = ['norm', 'softmax', 'norm', 'GELU'];
  const slot = names.map((n, i) => box(330 + i * 135, 620, 125, 64, n, VPU, { size: 26, mono: true }));
  const trip = box(520, 340, 150, 60, '数据', GOLD, { size: 30 });
  say('GPT 就不一样了。这几个运算，出现在每一层的中间。', { 'GPT': () => trip.show(), '每一层': () => showAll(slot, 0.2) });
  say('每算一个，芯片都要写回内存，通知 CPU，等它算完，再读回来。', {
    '写回': () => { slot[0].pop(); trip.to({ y: 500 }, 0.5); }, '通知': () => trip.to({ x: 1420 }, 0.9), '等它': () => cpu.pop(), '读回来': () => trip.to({ x: 520 }, 0.9),
  });
  say('GPT-2 有 12 层，每层 4 次，生成一个字，就要交接将近 50 次。', {
    '12 层': () => { count.show(); unit.show(); }, '每层': () => { count.to({ value: 4 }, 0.6); slot.forEach((s, i) => s.pop(i * 0.15)); }, '将近': () => count.to({ value: 48 }, 1.0),
  });
  const cost = box(1420, 700, 760, 96, '通知一次：几微秒 ≈ 几千个周期', RED, { size: 36 });
  say('光是通知对方一次，就要几微秒，相当于芯片的几千个周期。', { '几微秒': () => cost.show(), '几千个': () => cost.pop() });
  const salt = text(1420, 830, '像做菜时，盐放在隔壁大楼', { size: 38, weight: 600 });
  say('就像盐放在隔壁大楼，每炒一下跑一趟。', { '隔壁': () => salt.show(), '跑一趟': () => trip.to({ x: 1420 }, 0.5).to({ x: 520 }, 0.5, 0.6) });
});

// ------------------------------------------------------------------ 4
scene('三条新指令', () => {
  heading('三条新指令，由向量单元 VPU 执行', { on: true });
  const t = table(300, 260, [280, 420, 620], [['指令', '用来算', '作法'], ['softmax', '注意力的比例', '查表 + 每行一次除法'], ['lookup', 'GELU', '查表'], ['norm', 'LayerNorm', '每行一次开根号、一次除法']], { size: 42, h: 120, mono: [0] });
  t.lines[0].show();
  const key = text(960, 800, '关键工具：查表', { size: 60, weight: 700, color: VPU[0] });
  say('给向量单元加三条指令。softmax 指令，查表，每行再做一次除法。', { 'softmax': t.on(1), '查表': t.mark(1) });
  say('lookup 指令，只查表，用来算 GELU。', { 'lookup': () => { t.on(2)(); t.mark(2)(); } });
  say('norm 指令，每一行开一次根号，做一次除法，用来算 LayerNorm。', { 'norm': () => { t.on(3)(); t.mark(3)(); }, 'LayerNorm': () => key.show().pop() });
});

// ------------------------------------------------------------------ 5
scene('softmax：先减最大值', () => {
  heading('softmax = exp(x) ÷ 所有 exp 的总和', { on: true });
  const real = [2, 3, 1], xs = [700, 960, 1220];
  const l1 = text(360, 300, '分数', { size: 36, color: SOFT }), top = xs.map((x, i) => box(x, 290, 200, 90, [40, 60, 20][i], GRAY, { size: 44 }));
  say('softmax 把一排分数，变成加起来等于 100% 的比例。', { '一排分数': () => { l1.show(); showAll(top, 0.2); }, '比例': () => {} });
  const how = text(960, 420, '每个分数取 exp，再除以总和', { size: 40 });
  say('做法是每个分数先取指数，再除以总和。指数很贵，但有两个观察能帮忙。', { '取指数': () => how.show(), '两个观察': () => how.pop() });
  how.hide();
  const l2 = text(360, 480, '都减掉最大值 60', { size: 36, color: SOFT });
  const sub = xs.map((x, i) => box(x, 470, 200, 90, ['−20', '0', '−40'][i], SPM, { size: 44 }));
  const why = text(960, 610, 'exp(x − m) = exp(x) ÷ exp(m)　上下都除以同一个数', { size: 38, weight: 600 });
  say('第一个观察：每个数都减掉最大值，答案不变。', { '减掉最大值': () => { why.show(0.4, 1.0); l2.show(); top[1].pop(); sub.forEach((b, i) => b.show(0.4, 0.3 + i * 0.2)); } });
  const l3 = text(360, 760, 'exp 的结果', { size: 36, color: SOFT });
  const out = xs.map((x, i) => box(x, 750, 200, 90, ['0.368', '1', '0.135'][i], VPU, { size: 44 }));
  const sc = text(1620, 470, 'scale = 0.05', { size: 34, color: SOFT });
  say('减完以后，最大的变成 0，其他都是负数，所以指数的结果，都在 0 到 1 之间。', {
    '变成 0': () => sub[1].pop(), '负数': () => { sub[0].pop(); sub[2].pop(); }, '结果': () => { l3.show(); sc.show(); showAll(out, 0.2); },
  });
});

// ------------------------------------------------------------------ 6
scene('用表代替 exp', () => {
  heading('第二个观察：差只有 256 种', { on: true });
  const a = box(560, 280, 220, 90, '127', GRAY, { size: 44 }), b = box(960, 280, 220, 90, '−128', GRAY, { size: 44 });
  const minus = text(760, 295, '−', { size: 56 }), eq = text(1140, 295, '=', { size: 56 }), d = box(1360, 280, 220, 90, '255', DMA, { size: 44 });
  const kinds = text(960, 410, '差 = 0, 1, 2, …, 255　一共 256 种', { size: 42, weight: 600 });
  say('第二个观察：两个 int8 相减，差只有 256 种可能。', { 'int8': () => { a.show(); minus.show(); b.show(); }, '256 种': () => { eq.show(); d.show().pop(); kinds.show(0.4, 0.8); } });
  [a, b, minus, eq, d].forEach(e => e.hide());
  kinds.to({ y: 270 }, 0.6);
  const s = expStrip(560);
  say('那就在编译的时候，把 256 个指数全部算好，排成一张表。', {
    '编译': () => s.show(), '全部算好': () => [0, 1, 2, 4, 6, 8].forEach((i, k) => s.cell[i].to({ label: TABLE[i][1] }, 0.2, k * 0.25)),
  });
  const fp = text(960, 710, '0.6065 × 1,048,576 ≈ 635,993', { size: 56, weight: 700, color: VPU[0] });
  const fp2 = text(960, 800, '定点数：约定好乘了多少（这里是 2²⁰）', { size: 40, color: SOFT });
  say('小数要先乘一个大数。0.6065 乘上 2 的 20 次方，得到 635993。', { '0.6065': () => fp.show(), '635993#1': () => fp.pop() });
  say('这种约定好乘了多少的整数，叫做定点数。', { '定点数': () => fp2.show() });
});

// ------------------------------------------------------------------ 7
scene('手算 softmax（一）', () => {
  heading('手算一次：分数 [40, 60, 20, 90]', { on: true });
  const X = i => 560 + i * 300;
  const l1 = text(300, 280, '分数', { size: 36, color: SOFT, on: true });
  const sc = [40, 60, 20, 90].map((v, i) => box(X(i), 270, 220, 90, v, GRAY, { size: 46 }));
  say('现在手算一次。四个分数是 40，60，20，90。', {
    '40#1': () => sc[0].show(), '60#1': () => sc[1].show(), '20#1': () => sc[2].show(), '90#1': () => sc[3].show(),
  });
  const future = text(X(3), 355, '未来，遮住', { size: 34, color: RED[0], weight: 600 });
  say('第四个 token 是未来的字，不能偷看，所以要遮住，只算前三个。', { '遮住': () => { future.show(); paint(sc[3], RED); sc[3].to({ o: 0.45 }, 0.4); } });
  const big = box(1700, 270, 230, 90, '最大 = ?', GOLD, { size: 32 });
  say('第一趟，找最大值。在前三个里，最大的是 60。', {
    '第一趟': () => big.show(), '前三个': () => [0, 1, 2].forEach(i => sc[i].pop(i * 0.3)), '是 60': () => { paint(sc[1], GOLD); big.to({ label: '最大 = 60' }, 0.3).pop(); },
  });
  const l2 = text(300, 430, '和最大值的差', { size: 36, color: SOFT });
  const diff = [20, 0, 40].map((v, i) => box(X(i), 420, 220, 90, v, DMA, { size: 46 }));
  const eq = ['60 − 40', '60 − 60', '60 − 20'].map((s, i) => text(X(i), 510, s, { size: 30, color: SOFT }));
  say('第二趟，先算差。60 减 40 是 20，60 减自己是 0，60 减 20 是 40。', {
    '第二趟': () => l2.show(), '减 40': () => { eq[0].show(); diff[0].show(); }, '减自己': () => { eq[1].show(); diff[1].show(); }, '减 20': () => { eq[2].show(); diff[2].show(); },
  });
  const s = expStrip(700, { filled: true });
  say('然后拿这个差，当作下标去查表。', { '查表': () => s.show() });
  const l3 = text(300, 870, '查到的值', { size: 36, color: SOFT });
  const got = ['385,750', '1,048,576', '141,909'].map((v, i) => box(X(i), 860, 240, 80, v, VPU, { size: 40 }));
  // A marker jumps to the index, then the value flies down to its column.
  const look = (i, cellNo) => {
    diff[i].pop();
    s.cell[cellNo].to({ fill: GOLD[1], stroke: GOLD[0] }, 0.3, 0.3).pop(0.3);
    const probe = box(X(i), 420, 90, 60, diff[i].target.label, DMA, { size: 34, solid: true });
    probe.to({ o: 1 }, 0.1).to({ x: s.X(cellNo), y: 592 }, 0.7).to({ o: 0 }, 0.2, 0.9);
    const fly = box(s.X(cellNo), 700, 160, 70, got[i].target.label, VPU, { size: 30 });
    fly.to({ o: 1 }, 0.1, 1.0).to({ x: X(i), y: 860 }, 0.8, 1.0).to({ o: 0 }, 0.1, 1.85);
    got[i].show(0.2, 1.8);
  };
  say('差是 20，就去第 20 格，拿出 385750。', { '差是 20': () => { l3.show(); look(0, 4); } }, 1.0);
  say('差是 0，去第 0 格，拿出 1048576，也就是定点数的 1。', { '差是 0': () => look(1, 0) }, 1.0);
  say('差是 40，去第 40 格，拿出 141909。', { '差是 40': () => look(2, 6) }, 1.0);
});

// ------------------------------------------------------------------ 8
scene('手算 softmax（二）', () => {
  heading('加总，然后只除一次', { on: true });
  const vals = ['385,750', '1,048,576', '141,909'], X = i => 520 + i * 440;
  const got = vals.map((v, i) => box(X(i), 270, 300, 90, v, VPU, { size: 44, on: true }));
  const plus = [1, 2].map(i => text(X(i) - 220, 284, '+', { size: 48, on: true }));
  const sum = number(960, 440, 0, { size: 76, color: VPU[0], format: v => '总和 = ' + Math.round(v).toLocaleString('en-US') });
  say('把三个值加起来，总和是 1576235。', {
    '加起来': () => { got.forEach((g, k) => g.pop(k * 0.3)); sum.show().to({ value: 1576235 }, 1.8); }, '1576235#1': () => sum.pop(),
  });
  const goal = text(960, 540, '输出 int8 = 127 × 表里的值 ÷ 总和', { size: 42, weight: 600 });
  say('int8 最大是 127，所以每个值要乘 127，再除以总和。', { '127#1': () => goal.show(), '除以总和': () => goal.pop() });
  const once = box(960, 650, 920, 90, '只除一次：倍率 = 127 ÷ 总和', RED, { size: 40 });
  say('可是除法很慢。所以整行只除一次，先算好 127 除以总和这个倍率。', { '只除一次': () => once.show(), '倍率': () => once.pop() });
  const res = [31, 84, 11].map((v, i) => number(X(i), 800, 0, { size: 90, color: SPM[0] }));
  const arrows = [0, 1, 2].map(i => arrow([[X(i), 705], [X(i), 725]], { color: SPM[0], width: 8, head: 18 }));
  const names = [0, 1, 2].map(i => arrow([[X(i), 322], [X(i), 370]], { color: VPU[0], width: 6, head: 18 }));
  say('之后全部用乘法。三个结果是 31，84，还有 11。', {
    '乘法': () => { once.to({ label: '每个值 × 同一个倍率', fill: SPM[1], stroke: SPM[0] }, 0.3); arrows.forEach(a => a.to({ p: 1 }, 0.3)); },
    '31#1': () => res[0].show().to({ value: 31 }, 0.5), '84#1': () => res[1].show().to({ value: 84 }, 0.5), '11#1': () => res[2].show().to({ value: 11 }, 0.5),
  });
});

// ------------------------------------------------------------------ 9
scene('和真正的 softmax 比一比', () => {
  heading('整数版 和 浮点版', { on: true });
  const head = [text(620, 250, '整数版：int8 ÷ 127', { size: 38, weight: 700, color: SPM[0] }), text(1420, 250, '浮点的标准答案', { size: 38, weight: 700, color: SOFT })];
  const rows = [['40', 31, '0.244', '0.245'], ['60', 84, '0.661', '0.665'], ['20', 11, '0.087', '0.090'], ['90（遮住）', 0, '0.000', '0.000']];
  const parts = rows.map(([s, v, a, b], i) => {
    const y = 350 + i * 100;
    const bg = rule(480, 1600, y + 46);
    return [text(330, y + 12, s, { size: 36 }), bar(480, y, 560, v, 100, i === 3 ? GRAY : SPM, { h: 44, inside: 9999 }), text(1150, y + 12, a, { size: 44, weight: 700, color: SPM[0] }), text(1420, y + 12, b, { size: 44 }), bg];
  });
  const run = i => { const [s, br, a, b] = parts[i]; s.show(); br.grow(); a.show(0.3, 0.3); b.show(0.3, 0.6); };
  say('输出的 scale 固定是 1/127，不用校准。', { 'scale': () => head[0].show() });
  say('31 除以 127，是 0.244。浮点算出来是 0.245。', { '31#1': () => { head[1].show(); run(0); } });
  say('第二个是 0.661 对 0.665，第三个是 0.087 对 0.090。', { '第二个': () => run(1), '第三个': () => { run(2); run(3); } });
  const close = text(960, 850, '只用整数和一张表，误差不到 0.005', { size: 46, weight: 700, color: SPM[0] });
  say('只用整数和一张表，和浮点的差距，不到 0.005。', { '0.005': () => close.show().pop() });
});

// ------------------------------------------------------------------ 10
scene('代码：三趟扫描', () => {
  const c = code(SOFTMAX, '// Pass 1: the largest', "out[i] = i < valid ?", 60, 150, { size: 30, width: 1800, lead: 2.2 });
  c.show();
  say('第一趟，扫一遍没被遮住的数字，找出最大值。', { '第一趟': () => c.focus('// Pass 1', 'for (int i = 0; i < valid; i++) biggest') });
  say('第二趟，查表并且累加，得到总和。', { '第二趟': () => c.focus('// Pass 2', 'sum += exp_table') });
  say('第三趟，除一次，再逐个查表、乘倍率。遮住的直接填零。', { '除一次': () => c.focus('// Pass 3', 'int32_t mult'), '查表': () => c.focus('for (int i = 0; i < n; i++)', 'out[i] = i < valid'), '遮住': () => c.focus('out[i] = i < valid') });
});

// ------------------------------------------------------------------ 11
scene('因果遮罩和切块的陷阱', () => {
  heading('因果遮罩：第 t 个 token 只能看第 0 到第 t 个', { on: true });
  const cell = (r, c) => box(520 + c * 68, 250 + r * 68, 60, 60, '', GRAY, { r: 8, sw: 2 });
  const grid = Array.from({ length: 8 }, (_, r) => Array.from({ length: 8 }, (_, c) => cell(r, c)));
  const rowNo = grid.map((_, r) => text(440, 260 + r * 68, r, { size: 30, color: SOFT }));
  const see = (r, upto, pal, delay = 0) => grid[r].forEach((b, c) => b.to(c < upto ? { fill: pal[1], stroke: pal[0] } : { fill: GRAY[1], stroke: GRAY[0] }, 0.25, delay + c * 0.02));
  say('遮罩是一个三角形。第一行只看 1 个，之后每一行多看 1 个。', {
    '三角形': () => { grid.flat().forEach((b, i) => b.show(0.2, i * 0.01)); showAll(rowNo, 0.05); }, '第一行': () => see(0, 1, SPM), '多看': () => { for (let r = 1; r < 8; r++) see(r, r + 1, SPM, r * 0.18); },
  });
  const valid = text(1500, 300, 'valid = 第一行能看几个', { size: 38, weight: 600 });
  say('指令里用一个字段 valid，记住这一块的第一行，可以看几个。', { 'valid': () => valid.show() });
  const cut = rule(410, 1060, 250 + 3.5 * 68, DMA[0], 8);
  const t1 = text(1500, 410, '第 1 块：第 0 到 3 行　valid = 1', { size: 34, color: SPM[0], weight: 600 });
  say('问题是，编译器会把大矩阵切块。第一块是第 0 到 3 行，这个字段填 1。', { '切块': () => cut.show(), '第一块': () => { t1.show(); for (let r = 0; r < 4; r++) grid[r].forEach(b => b.pop(r * 0.12)); } });
  const t2 = text(1500, 620, '错：第 2 块也用 valid = 1', { size: 36, color: RED[0], weight: 700 });
  say('第二块从第 4 行开始。如果它也从 1 开始数，第 4 个 token 就只看得到第 0 个。', {
    '第二块': () => { for (let r = 4; r < 8; r++) grid[r].forEach(b => b.pop()); }, '从 1 开始': () => { t2.show(); for (let r = 4; r < 8; r++) see(r, r - 3, RED); }, '只看得到': () => grid[4][0].pop(),
  });
  const t3 = text(1500, 620, '对：第 2 块 valid = 5', { size: 38, color: SPM[0], weight: 700 });
  say('正确的做法是这个字段填 5，这样能看 5，6，7，8 个。', { '正确': () => t2.hide(), '填 5': () => t3.show(), '能看': () => { for (let r = 4; r < 8; r++) see(r, r + 1, SPM, (r - 4) * 0.3); } });
  const c = code(TILING, 'i.valid = t.out.h0 + 1', 'i.valid = t.out.h0 + 1', 80, 810, { size: 24, width: 1760, title: 'tiling.cpp' });
  say('在代码里就是一行：它等于这一块的起点加 1。', { '一行': () => c.show() });
});

// ------------------------------------------------------------------ 12
scene('softmax 要完整的一行', () => {
  heading('只能切高度，不能切宽度', { on: true });
  const vals = [31, 84, 11, 1];
  const row = Array.from({ length: 8 }, (_, i) => box(540 + i * 120, 330, 110, 100, '', VPU, { size: 34 }));
  const label = text(300, 340, '一行分数', { size: 36, color: SOFT });
  say('切块还有一个限制。softmax 需要完整的一行。', { '限制': () => { label.show(); showAll(row, 0.05); }, '完整': () => row.forEach((r, i) => r.pop(i * 0.06)) });
  const a = text(720, 500, '左半：加起来 100%', { size: 40, weight: 700, color: RED[0] }), b = text(1200, 500, '右半：也是 100%', { size: 40, weight: 700, color: RED[0] });
  say('假如把一行切成左右两半，每一半各自加起来，都是 100%。', {
    '两半': () => row.forEach((r, i) => r.to({ x: 540 + i * 120 + (i < 4 ? -50 : 50) }, 0.6)), '各自': () => { a.show(); b.show(0.4, 0.3); },
  });
  const bad = text(960, 620, '整行加起来变成 200%，错了', { size: 48, weight: 700, color: RED[0] });
  say('合起来就是 200%，整行全错。', { '200%': () => { bad.show().pop(); row.forEach(r => paint(r, RED)); } });
  const c = code(TILING, '// Ops that mix all numbers', 'static bool needs_whole_rows', 80, 720, { size: 24, width: 1760, title: 'tiling.cpp' });
  say('所以编译器里有个名单：softmax 和 LayerNorm 要整行，只能切高度。', {
    '名单': () => c.show(), '整行': () => { a.hide(); b.hide(); bad.hide(); row.forEach((r, i) => { paint(r, VPU); r.to({ x: 540 + i * 120 }, 0.5); }); c.focus('static bool'); },
  });
});

// ------------------------------------------------------------------ 13
scene('GELU：也是查表', () => {
  heading('GELU：输入只有 256 种，答案全部先算好', { on: true });
  const ax = group(() => {
    svg('line', { x1: -380, x2: 380, y1: 0, y2: 0, stroke: SOFT, 'stroke-width': 3 });
    svg('line', { x1: 0, x2: 0, y1: 60, y2: -340, stroke: SOFT, 'stroke-width': 3 });
  }, { x: 520, y: 640 });
  const K = Math.sqrt(2 / Math.PI), gelu = x => 0.5 * x * (1 + Math.tanh(K * (x + 0.044715 * x * x * x)));
  const P = v => [520 + v * 62, 640 - gelu(v) * 60];
  const curve = arrow(Array.from({ length: 81 }, (_, i) => P(-6 + i * 0.15)), { color: VPU[0], width: 8, head: 1 });
  const cT = text(520, 760, 'GELU：比较平滑的 ReLU', { size: 36, weight: 600 }), cE = text(520, 820, '公式里有 erf', { size: 34, color: RED[0] });
  say('接下来是 GELU。第 15 章讲过，它是一个比较平滑的 ReLU。', { 'GELU': () => ax.show(), '平滑': () => { curve.to({ p: 1 }, 1.4); cT.show(); } });
  say('它的公式里有一个误差函数，芯片完全不会算。', { '误差函数': () => cE.show() });
  const dots = Array.from({ length: 25 }, (_, i) => { const [x, y] = P(-6 + i * 0.5); return box(x, y, 16, 16, '', GOLD, { solid: true, r: 8, sw: 2 }); });
  const n = text(520, 880, '一点 = 表里的一格', { size: 34, color: SOFT });
  say('但是输入是 int8，一样只有 256 种可能。把曲线上这 256 个点，先记下来就好。', { '256 种': () => {}, '曲线': () => { showAll(dots, 0.05); n.show(); } });
  // The table: index = x + 128.
  const rows = [[-128, 0, 0], [-40, 88, -1], [-10, 118, -3], [0, 128, 0], [10, 138, 7], [40, 168, 39], [127, 255, 127]];
  const head = [text(1180, 260, '输入 x', { size: 32, color: SOFT }), text(1420, 260, '下标 x + 128', { size: 32, color: SOFT }), text(1690, 260, '表里的值', { size: 32, color: SOFT })];
  const line = rows.map(([x, k, v], i) => { const y = 335 + i * 80; return [box(1180, y, 150, 66, x, GRAY, { size: 32 }), box(1420, y, 150, 66, k, DMA, { size: 32 }), box(1690, y, 150, 66, v, VPU, { size: 32 }), arrow([[1262, y], [1338, y]], { width: 4, head: 14 }), arrow([[1502, y], [1608, y]], { width: 4, head: 14 })]; });
  const look = i => { const [a, b, c, p, q] = line[i]; a.show(); p.to({ p: 1 }, 0.3, 0.2); b.show(0.3, 0.4); q.to({ p: 1 }, 0.3, 0.6); c.show(0.3, 0.8); c.pop(1.1); };
  say('查表时输入要加 128，因为 int8 从负 128 开始。', { '加 128': () => showAll(head, 0.2), '负 128': () => look(0) });
  say('输入 40，下标是 168，那一格写着 39。', { '输入 40': () => look(5) }, 1.0);
  say('39 代表 1.95，精确值是 1.954。', { '39#1': () => line[5][2].pop(), '1.954': () => dots[16].pop().to({ s: 2 }, 0.3, 0.5) });
  const one = text(960, 935, 'out[i] = table[a[i] + 128]　整条指令就这一行', { size: 40, weight: 700, color: VPU[0], mono: true });
  say('每个数字各查各的，不用看邻居，整条指令只有一行代码。', { '各查各的': () => [1, 3, 6].forEach((i, k) => { const [a, b, c, p, q] = line[i]; [a, b, c].forEach(e => e.show(0.3, k * 0.3)); p.to({ p: 1 }, 0.3, k * 0.3); q.to({ p: 1 }, 0.3, k * 0.3); }), '一行代码': () => one.show() });
});

// ------------------------------------------------------------------ 14
scene('表从哪里来', () => {
  const c = code(QUANT, 'if (n.op == OpKind::Gelu) {', 'qn.inputs.push_back(q.add_constant(n.name + ".table"', 60, 130, { size: 30, width: 1800, lead: 2 });
  c.show();
  say('这张表从哪里来？编译器做量化的时候产生。', { '量化': () => c.focus('if (n.op == OpKind::Gelu)') });
  say('先列出 256 个输入的真实数值。', { '256 个': () => c.focus('Tensor all = make_tensor', 'for (int i = 0') });
  say('然后直接叫第 03 章的解释器算出答案，公式只写一处。', { '解释器': () => c.focus('table = quantize_tensor') });
  c.unfocus();
  const chip = box(520, 800, 520, 180, 'lookup 指令', MXU, { size: 46, solid: true, sub: '硬件只做一次' });
  const card = box(1330, 800, 440, 130, 'GELU 的表', VPU, { size: 44 });
  const link = arrow([[1105, 800], [790, 800]], { color: VPU[0], width: 9, head: 30 });
  say('而且指令叫 lookup，不叫 GELU。因为换一张表，就换了一个函数。', { 'lookup': () => chip.show(), '一张表': () => { card.show(); link.to({ p: 1 }); } });
  const swap = name => { card.to({ x: 1760, o: 0 }, 0.2).to({ x: 900 + 430 }, 0.01, 0.22).to({ o: 1 }, 0.2, 0.25); card.to({ label: name + ' 的表' }, 0.01, 0.22); };
  say('换成 sigmoid、tanh、SiLU 的表，硬件一个电路都不用改。', { 'sigmoid': () => swap('sigmoid'), 'tanh': () => swap('tanh'), 'SiLU': () => swap('SiLU') });
});

// ------------------------------------------------------------------ 15
scene('LayerNorm：最麻烦的一个', () => {
  heading('y = (x − 平均) ÷ 标准差 × gain + shift', { on: true });
  const xs = i => 660 + i * 200;
  const v = [1, 3, 5, 8].map((n, i) => box(xs(i), 290, 160, 100, n, GRAY, { size: 48 }));
  const lv = text(360, 300, '一个 token 的特征', { size: 34, color: SOFT });
  say('最后是 LayerNorm。它把一个 token 的所有特征，减掉平均，再除以标准差。', { 'LayerNorm': () => { lv.show(); showAll(v, 0.15); }, '平均': () => v.forEach(b => b.pop()) });
  const gs = text(960, 440, '标准差：数字离平均有多散　gain、shift：训练出来的常数', { size: 36, color: SOFT });
  say('标准差是数字的分散程度。算完再乘 gain、加 shift。', { '分散': () => gs.show(), 'gain': () => gs.pop() });
  const mean = text(960, 560, '平均 = 17 ÷ 4 = 4.25', { size: 60, weight: 700 });
  say('用整数算，马上出问题。比如 1，3，5，8，平均是 4.25。', { '出问题': () => gs.hide(), '4.25': () => mean.show() });
  const bad = text(960, 670, '存成整数 → 4，少掉的 0.25 会传给后面每一步', { size: 44, weight: 700, color: RED[0] });
  say('这不是整数。四舍五入成 4，这个误差就会传给后面每一步。', { '成 4': () => { bad.show(); mean.to({ color: RED[0] }, 0.4); }, '每一步': () => v.forEach((b, i) => { b.to({ fill: RED[1], stroke: RED[0] }, 0.3, i * 0.25); }) });
});

// ------------------------------------------------------------------ 16
scene('技巧：不要先算平均', () => {
  heading('技巧：上下都乘 N，让除法消失', { on: true });
  const s1 = box(560, 270, 640, 90, 'S1 = 所有数的总和', SPM, { size: 38 }), s2 = box(1360, 270, 640, 90, 'S2 = 所有数平方的总和', SPM, { size: 38 });
  say('技巧是不算平均，只记总和 S1，和平方的总和 S2。', { 'S1': () => s1.show(), 'S2': () => s2.show() });
  const a = text(960, 420, 'N × (x − 平均) = N × x − S1', { size: 50, weight: 700, mono: true });
  const an = text(960, 485, '因为 N × 平均 = S1', { size: 34, color: SOFT });
  say('把分子乘上 N。N 乘平均，刚好就是 S1，所以分子变成 N 乘 x 减 S1。', { '分子乘上': () => a.show(), '刚好': () => an.show(), '变成': () => a.pop() });
  const b = text(960, 590, 'N × 标准差 = √( N × S2 − S1 × S1 )', { size: 50, weight: 700, mono: true });
  const bn = text(960, 660, '方差 = S2/N − (S1/N)²　乘上 N² 就是 N×S2 − S1×S1', { size: 34, color: SOFT });
  say('分母也乘 N。方差等于平方的平均，减掉平均的平方。', { '分母': () => {}, '方差': () => bn.show() });
  say('乘上 N 的平方，再开根号，就是根号里的 N 乘 S2 减 S1 乘 S1。', { '开根号': () => b.show(), '根号里': () => b.pop() });
  const c = box(960, 800, 1400, 110, '( N × x − S1 ) ÷ √( N × S2 − S1 × S1 )', MXU, { size: 48, mono: true });
  const ok = text(960, 920, '根号里面全是整数，一点误差都没有', { size: 40, weight: 700, color: SPM[0] });
  say('两个一除，乘上去的 N 就约掉了，答案和原来一样。', { '一除': () => c.show(), '约掉': () => c.pop(), '一样': () => ok.show() });
});

// ------------------------------------------------------------------ 17
scene('手算 LayerNorm', () => {
  heading('手算：x = [1, 3, 5, 7]，N = 4', { on: true });
  const X = i => 660 + i * 260;
  const row = (y, label, values, pal) => [text(330, y + 13, label, { size: 34, color: SOFT }), ...values.map((v, i) => box(X(i), y, 200, 74, v, pal, { size: 40 }))];
  const x = row(240, 'x', [1, 3, 5, 7], GRAY);
  say('手算一次。四个特征是 1，3，5，7。', { '1，': () => showAll(x, 0.3) });
  const s1 = text(520, 350, 'S1 = 1 + 3 + 5 + 7 = 16', { size: 40, mono: true });
  const s2 = text(1340, 350, 'S2 = 1 + 9 + 25 + 49 = 84', { size: 40, mono: true });
  say('第一趟，S1 是 1 加 3 加 5 加 7，等于 16。', { 'S1': () => s1.show(), '16#1': () => s1.pop() });
  const sq = row(440, '平方', [1, 9, 25, 49], VPU);
  say('S2 是平方：1，9，25，49，加起来等于 84。', { '1，9': () => showAll(sq, 0.3), '84#1': () => s2.show().pop() });
  const r = text(960, 560, '√( 4 × 84 − 16 × 16 ) = √( 336 − 256 ) = √80 ≈ 8.944', { size: 46, weight: 700, color: MXU[0] });
  say('根号里面：4 乘 84 是 336，减掉 16 乘 16，也就是 256，剩下 80。', { '根号': () => r.show(), '80#1': () => r.pop() });
  say('整行只开这一次根号，80 开根号大约是 8.944。', { '8.944': () => r.pop() });
  const n = row(660, '4 × x − 16', ['−12', '−4', '4', '12'], DMA);
  say('第二趟，每个数算 4 乘 x 减 16。得到负 12，负 4，4，12。', { '第二趟': () => n[0].show(), '负 12': () => n[1].show(), '负 4': () => n[2].show(), '4，12': () => { n[3].show(); n[4].show(0.3, 0.3); } });
  const q = row(765, '÷ 8.944', ['−1.342', '−0.447', '0.447', '1.342'], SPM);
  say('再除以 8.944。结果是负 1.342，负 0.447，0.447，1.342。', { '除以': () => q[0].show(), '负 1.342': () => q[1].show(), '负 0.447': () => q[2].show(), '0.447，': () => { q[3].show(); q[4].show(0.3, 0.6); } });
  const o = row(870, 'int8（scale 0.02）', ['−67', '−22', '22', '67'], GOLD);
  say('输出的 scale 是 0.02，所以存成 int8 就是负 67，负 22，22，67。', { 'scale': () => o[0].show(), '负 67': () => showAll(o.slice(1), 0.45) });
});

// ------------------------------------------------------------------ 18
scene('整数怎么开根号？', () => {
  heading('整数开根号：一次猜一个 bit', { on: true });
  const goal = text(960, 250, '要找最大的 r，使 r × r ≤ 80', { size: 46, weight: 600 });
  say('可是整数芯片，怎么开根号？办法是猜，从大的猜起。', { '猜': () => goal.show() });
  const rows = [['试 8', '8 × 8 = 64 ≤ 80', '留下，r = 8', SPM], ['试 8 + 4', '12 × 12 = 144 > 80', '不要', RED], ['试 8 + 2', '10 × 10 = 100 > 80', '不要', RED], ['试 8 + 1', '9 × 9 = 81 > 80', '不要', RED]];
  const lines = rows.map(([a, b, c, pal], i) => { const y = 370 + i * 100; return [box(430, y, 260, 76, a, DMA, { size: 36 }), box(880, y, 520, 76, b, GRAY, { size: 36, mono: true }), box(1420, y, 380, 76, c, pal, { size: 36 })]; });
  const t = i => { const [a, b, c] = lines[i]; a.show(); b.show(0.3, 0.4); c.show(0.3, 0.9); c.pop(1.1); };
  say('先试 8，8 乘 8 是 64，没超过 80，留下。', { '试 8': () => t(0) }, 0.7);
  say('再加 4，12 乘 12 是 144，超过了，不要。', { '加 4': () => t(1) }, 0.7);
  say('加 2 得 10，平方是 100，也超过。加 1 得 9，81 还是超过。', { '加 2': () => t(2), '加 1': () => t(3) }, 0.7);
  const ans = text(960, 790, '答案：8', { size: 60, weight: 700, color: SPM[0] });
  say('所以答案是 8。整个过程只用乘法和比较，硬件很容易做。', { '8#1': () => ans.show().pop(), '乘法和比较': () => lines.forEach((l, i) => l[1].pop(i * 0.1)) });
});

// ------------------------------------------------------------------ 19
scene('8 不够准怎么办？', () => {
  heading('8 和 8.944，差了大约 10%', { on: true });
  const head = [text(500, 260, '根号里面', { size: 36, color: SOFT }), text(960, 260, '整数根号', { size: 36, color: SOFT }), text(1420, 260, '除回来', { size: 36, color: SOFT })];
  const rows = [['80', '8', '8'], ['320', '17', '17 ÷ 2 = 8.5'], ['1,280', '35', '35 ÷ 4 = 8.75'], ['5,120', '71', '71 ÷ 8 = 8.875']];
  const lines = rows.map(([a, b, c], i) => { const y = 350 + i * 105; return [box(500, y, 280, 80, a, DMA, { size: 40 }), box(960, y, 280, 80, b, VPU, { size: 40 }), box(1420, y, 420, 80, c, SPM, { size: 40 })]; });
  const t = i => showAll(lines[i], 0.25);
  say('等一下，真正的答案是 8.944，只得到 8，误差太大了。', { '8.944': () => {}, '只得到': () => { showAll(head); t(0); } });
  const tip = text(960, 790, '里面乘 4，根号就乘 2', { size: 44, weight: 700, color: MXU[0] });
  say('解决办法：开根号之前，先乘 4。里面乘 4，根号只乘 2，最后除回来就好。', { '先乘 4': () => tip.show(), '根号只': () => tip.pop() });
  say('乘一次，320 开根号得 17，除以 2 是 8.5。', { '320#1': () => t(1) });
  say('乘两次得 8.75，乘三次，5120 开根号得 71，除以 8 是 8.875。', { '8.75': () => t(2), '5120#1': () => t(3) });
  const real = text(960, 880, '真的程序：一直乘 4，直到超过 2⁶⁰，根号有 31 个 bit', { size: 38, color: SOFT });
  say('真正的程序会一直乘，直到根号有 31 位，误差小到看不见。', { '一直乘': () => real.show(), '看不见': () => lines[3][2].pop() });
});

// ------------------------------------------------------------------ 20
scene('代码和每个特征的常数', () => {
  const c = code(NORM, 'int64_t small = ', 'int64_t inverse', 60, 110, { size: 28, width: 1800, lead: 1.6 });
  c.show();
  say('对应的代码在这里。先算出根号里面的值。', { '根号里面': () => c.focus('int64_t variance = n * s2') });
  say('不停乘 4 之后，除法只做一次，算出倒数。', { '乘 4': () => c.focus('int k = 0;', '  }'), '倒数': () => c.focus('int64_t inverse') });
  const eps = box(960, 750, 1500, 90, '[5, 5, 5, 5]：标准差 = 0，会除以 0', RED, { size: 40 });
  say('如果一整行都是 5 呢？标准差是 0，会除以 0。', { '都是 5': () => eps.show(), '除以 0': () => eps.pop() });
  say('所以在根号里加一个很小的数 eps，同样换算成整数。', { 'eps': () => { c.focus('int64_t small'); eps.to({ label: '根号里面 + eps（很小的整数）', fill: SPM[1], stroke: SPM[0] }, 0.3).pop(); } });
  eps.hide();
  const four = ['weight', 'mult', 'shift', 'bias'].map((n, i) => box(540 + i * 280, 760, 260, 90, n, VPU, { size: 40, mono: true }));
  const ft = text(960, 890, '每个特征四个 int32：gain、shift、scale 编译时合并好', { size: 36, color: SOFT });
  say('gain、shift、scale 则合并成每个特征四个整数。', { 'gain': () => { ft.show(); showAll(four, 0.25); }, '四个整数': () => four.forEach((b, i) => b.pop(i * 0.1)) });
});

// ------------------------------------------------------------------ 21
scene('准不准？', () => {
  const t = terminal(OUT, '== 3. LayerNorm', '1000 random rows', { size: 30, width: 1700, x: 110, y: 100 });
  t.show(); t.reveal('== 3. LayerNorm', 'N x S2 - S1');
  say('看看 demo 的第 3 段。S1、S2、根号，和刚才手算的一样。', { 'S1': () => { t.reveal('x   N x x', '7           12', 0.12); t.focus('x = [1 3 5 7]'); }, '根号': () => t.focus('root = 8.944'), '一样': () => t.focus('1          -12', '7           12') });
  const big = text(960, 760, '最多差 0.502 格', { size: 80, weight: 700, color: SPM[0] });
  say('demo 又用 1000 行随机数测试，最多只差 0.502 格。', { '1000#1': () => { t.reveal('1000 random rows'); t.focus('1000 random rows'); }, '0.502': () => big.show().pop() });
  const why = text(960, 870, '最后一次四舍五入本来就可能差 0.5 格', { size: 40, color: SOFT });
  say('四舍五入本来就可能差 0.5 格，所以除了最后一步，几乎没有误差。', { '0.5 格': () => why.show(), '几乎': () => big.pop() });
});

// ------------------------------------------------------------------ 22
scene('新指令要多少时间？', () => {
  heading('32 个 token × 128 个特征，向量单元 16 个 lane', { on: true });
  const data = [['add', 264, GRAY], ['lookup', 264, VPU], ['softmax', 1288, VPU], ['norm', 1800, VPU], ['conv', 2080, MXU]];
  const bars = data.map(([n, v, pal], i) => bar(480, 260 + i * 92, 1150, v, 2080, pal, { h: 62, unit: ' 周期', size: 34, label: n }));
  say('这些指令要花多少时间？向量单元一个周期处理 16 个数字。', { '16#1': () => {} });
  say('lookup 和加法一样快，softmax 要 1288，norm 要 1800 个周期。', { 'lookup': () => bars[1].grow(), '加法': () => bars[0].grow(), 'softmax': () => bars[2].grow(), 'norm': () => bars[3].grow() });
  const calc = text(960, 780, '每行 3 × (128 ÷ 16) + 16 + 16 = 56　　32 行 × 56 + 8 = 1,800', { size: 40, weight: 600, mono: true });
  say('验算 norm：每行扫 3 趟共 24 周期，加开根号 16，除法 16，是 56。', { '验算': () => calc.show(), '56#1': () => calc.pop() });
  say('32 行，再加启动的 8 个周期，刚好 1800。', { '1800#1': () => calc.pop() });
  const cmp = text(960, 880, 'norm 只处理 4,096 个数；conv 做了 524,288 次乘法', { size: 40, weight: 700, color: RED[0] });
  say('norm 只处理 4096 个数，时间却快追上做了 52 万次乘法的矩阵乘法。', { '4096#1': () => cmp.show(), '矩阵乘法': () => bars[4].grow() });
  say('开根号和除法没办法分给 16 个 lane，容易变成瓶颈。', { '没办法': () => cmp.to({ str: '开根号、除法不能分给 16 个 lane → 容易变成瓶颈' }, 0.3) });
});

// ------------------------------------------------------------------ 23
scene('第一次完整编译 attention 模型', () => {
  const t = terminal(OUT, '== 5. The compiled', 'head   ', { size: 34, width: 1800, x: 60, y: 110, lead: 1.55 });
  t.show(); t.reveal('== 5. The compiled');
  say('现在，第 16 章那个查字典的模型，每一个运算芯片都会了。', { '查字典': () => {}, '都会': () => t.reveal('embed', 'head   ', 0.15) });
  say('看中间这一行。比对分数和 softmax 融合成一组。', { '中间': () => t.focus('attention_scores') });
  say('它被切成 5 块，分数刚算出来就变成比例，从来没有离开芯片。', { '5 块': () => t.pop(), '离开': () => {} });
  const note = text(960, 800, '整个模型一次编译完成，不用 CPU 帮忙', { size: 44, weight: 700, color: SPM[0] });
  say('整个模型一次编译完成，不需要 CPU 帮忙。', { 'CPU': () => note.show() });
});

// ------------------------------------------------------------------ 24
scene('结果对不对？', () => {
  const t = terminal(OUT, '== 6. Where', 'new sequences', { size: 34, width: 1700, x: 110, y: 120, lead: 1.7 });
  t.show(); t.reveal('== 6. Where', 'A3   D7');
  say('每个问题在看哪里？这次是 int8 算出来的结果。', { 'int8': () => t.reveal('  B?         0%   0% 100%', '  B?         0%   0%   4%', 0.3) });
  say('D 问号，把 99% 放在 D7 身上，回答 7。', { 'D 问号': () => t.focus('  D?         0%  99%') });
  say('A 问号，把 98% 放在 A3 身上，回答 3。', { 'A 问号': () => t.focus('  A?        98%') });
  const big = text(960, 800, '4935 / 4935 题答对　200 / 200 逐位一致', { size: 56, weight: 700, color: SPM[0] });
  say('200 组新题目全部答对，和解释器一个 bit 都不差。', {
    '200 组': () => { t.reveal('new sequences'); t.focus('new sequences'); }, '全部答对': () => big.show(), '一个 bit': () => big.pop(),
  });
});

// ------------------------------------------------------------------ 25
scene('快不快？', () => {
  heading('基础篇的优化，逐一打开（周期数）', { on: true });
  const data = [['什么都不做', 7153], ['+ 融合', 6513], ['+ 内存规划', 6513], ['+ 引擎并行', 6193], ['+ 双缓冲与列表调度', 4865]];
  const bars = data.map(([n, v], i) => bar(620, 250 + i * 88, 1040, v, 7153, i === 4 ? SPM : GRAY, { h: 58, size: 34, label: n }));
  say('基础篇的优化一行都没改，直接对 attention 有效。从 7153 个周期开始。', { '7153#1': () => bars[0].grow() });
  say('融合、内存规划、引擎并行，一步步降到 6193。', { '融合': () => bars[1].grow(), '内存规划': () => bars[2].grow(), '引擎并行': () => bars[3].grow() });
  say('最后加上双缓冲和列表调度，降到 4865，快了 1.47 倍。', { '双缓冲': () => bars[4].grow() });
  const busy = [['DMA', 98.0, DMA], ['MXU', 27.6, MXU], ['VPU', 16.8, VPU]];
  const bb = busy.map(([n, v, pal], i) => bar(620, 730 + i * 82, 1040, v, 100, pal, { h: 54, size: 34, unit: '%', label: n }));
  const bl = text(200, 740, '忙碌时间', { size: 34, weight: 700 });
  say('再看忙碌时间。DMA 忙了 98%，矩阵单元只忙了 27.6%。', { '忙碌': () => bl.show(), 'DMA': () => bb[0].grow(), '矩阵单元': () => { bb[1].grow(); bb[2].grow(); } });
  say('真正慢的还是搬数据，第 23 章会再遇到它。', { '搬数据': () => {}, '23#1': () => {} });
});

// ------------------------------------------------------------------ 26
mistakesScene('这一章有几个很容易踩的坑。', [
  ['切块后，遮罩都从第 0 行开始', '只有第一块是对的', '第一，切块后忘了加起点，结果只有第一块是对的。', '结果'],
  ['先把平均值四舍五入', 'LayerNorm 的误差很大', '第二，先把平均值取整，LayerNorm 的误差就很大。', '误差'],
  ['中间结果超过 64 bit', '数字突然变成负的', '第三，中间结果超过 64 个 bit，数字会突然变成负的。', '突然'],
  ['查表忘了 + 128', '负数会读到数组外面', '第四，查表忘了加 128，负的输入就读到数组外面了。', '读到'],
]);

// ------------------------------------------------------------------ 27
quizScene(() => {
  heading('LayerNorm 处理 [2, 2, 6, 6]，结果是多少？', { on: true });
  const x = [2, 2, 6, 6].map((v, i) => box(660 + i * 200, 280, 160, 100, v, GRAY, { size: 48, on: true }));
  say('考考你。一行是 2，2，6，6，做完 LayerNorm 是多少？算一算 S1、S2 和根号。');
  return { x };
}, () => {
  const a = text(960, 450, 'S1 = 16　　S2 = 4 + 4 + 36 + 36 = 80', { size: 46, mono: true });
  const b = text(960, 560, '√( 4 × 80 − 16 × 16 ) = √64 = 8', { size: 50, weight: 700, color: MXU[0] });
  const c = text(960, 660, '4 × 2 − 16 = −8　　4 × 6 − 16 = 8', { size: 46, mono: true });
  const d = [-1, -1, 1, 1].map((v, i) => box(660 + i * 200, 790, 160, 100, v < 0 ? '−1' : '1', SPM, { size: 52 }));
  say('S1 是 16，S2 是 80。', { 'S1': () => a.show() });
  say('根号里面是 320 减 256，等于 64，开根号刚好是 8。', { '320#1': () => b.show(), '是 8': () => b.pop() });
  say('分子是负 8 和 8，除以根号，结果是两个负 1，两个正 1。', { '分子': () => c.show(), '结果': () => showAll(d, 0.3) });
});

// ------------------------------------------------------------------ 28
summaryScene([
  ['每层都要用的运算不能交给 CPU', '第一，每一层都要用的运算，不能交给 CPU，来回太贵。'],
  ['int8 只有 256 种：一元函数就是一张表', '第二，输入是 int8，任何只看一个数的函数，都能变成一张表。'],
  ['softmax = 查表 + 每行一次除法', '第三，softmax 是查表，加上每行一次除法。'],
  ['LayerNorm = 两个总和 + 开根号和除法', '第四，LayerNorm 记两个总和，上下乘 N，避开平均值的误差。'],
  ['需要整行的运算，限制了切块方向', '第五，需要整行的运算，会限制切块的方向。'],
], ['下一章：完整的 mini GPT', '下一章，我们把零件全部装起来，做出完整的 mini GPT。']);
