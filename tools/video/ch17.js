// Chapter 17: matrix products on the convolution engine.
// uses: steps/ch17_matmul/demo.cpp, ./build/ch17_matmul, steps/ch07_fusion/fusion.cpp, steps/ch04_passes/passes.cpp, steps/ch09_tiling/tiling.cpp, steps/ch17_matmul/images/ch17_matmul.svg
'use strict';
window.CHAPTER = 'TinyNPU · 第 17 章 矩阵乘法上芯片';

const DIR = 'steps/ch17_matmul/', DEMO = DIR + 'demo.cpp', OUT = './build/ch17_matmul';
// a (the input) blue, b (the "weights") green, results gold.
const AC = VPU, BC = SPM, RC = GOLD;
const label = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 32, color: SOFT }, o));
const big = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 42, weight: 700 }, o));
const matrix = (x, y, rows, pal, { w = 100, h = 70, size = 34, gx = 10, gy = 10, on = false } = {}) =>
  rows.map((r, i) => r.map((v, j) => box(x + j * (w + gx), y + i * (h + gy), w, h, v, pal, { size, r: 8, sw: 2.5, weight: 600, on })));
const flat = m => m.reduce((a, b) => a.concat(b), []);
const frame = (x, y, w, h, pal = DMA, o = {}) => { const b = box(x, y, w, h, '', pal, Object.assign({ sw: 7 }, o)); b.node.firstChild.setAttribute('fill-opacity', 0); return b; };
const fly = (str, from, to, pal, delay = 0, o = {}) => {
  const b = box(from[0], from[1], o.w || 80, o.h || 60, str, pal, { size: o.size || 32, r: 8 });
  b.to({ o: 1 }, 0.1, delay).to({ x: to[0], y: to[1] }, 0.7, delay + 0.05).to({ o: 0 }, 0.15, delay + 0.75);
  return b;
};
const X = [[1, 2, 3], [4, 5, 6]], W = [[1, 0, 1], [0, 1, 0]], Y = [[4, 2], [10, 5]];

// ------------------------------------------------------------------ 1
scene('开场', () => {
  const t = text(960, 420, '矩阵乘法上芯片', { size: 116, weight: 700, on: true });
  const s = text(960, 560, 'MatMul on a convolution engine', { size: 46, color: SOFT, on: true });
  say('大家好，这是第 17 章：让芯片来算矩阵乘法。');
  t.hide(); s.hide();
  const gpt = box(500, 330, 620, 230, 'GPT', VPU, { size: 70, sub: '全是矩阵乘法' });
  const chip = box(1420, 330, 620, 230, 'MXU', MXU, { size: 70, solid: true, sub: '只有一条 conv 指令' });
  const q = big(960, 345, '？', { size: 110, color: RED[0] });
  say('很多人会问：GPT 里根本没有卷积，可芯片的矩阵单元只会卷积，怎么办？', { 'GPT': () => gpt.show(), '芯片': () => chip.show(), '怎么办': () => q.show().pop() });
  const a = big(960, 640, '1×1 的卷积 ＝ 矩阵乘法', { size: 76, color: MXU[0] });
  say('答案只有一句话：1 乘 1 的卷积，就是矩阵乘法。', { '1 乘 1': () => { a.show(); q.to({ str: '→', color: SPM[0] }, 0.01).pop(); } });
  const goals = ['不改硬件', '不加指令', '只改编译器'].map((g, i) => box(560 + i * 400, 820, 340, 100, g, SPM, { size: 40 }));
  say('所以硬件一点不改，指令一条不加，只改编译器。', { '硬件': () => goals[0].show(), '指令一条': () => goals[1].show(), '只改': () => goals[2].show().pop() });
});

// ------------------------------------------------------------------ 2
scene('要算的公式', () => {
  heading('Attention 里有哪些运算？', { on: true });
  const f = text(960, 290, 'Attention(Q, K, V) = softmax( Q · Kᵀ / √d ) · V', { size: 58, weight: 700 });
  const items = [['乘法', 'Q · Kᵀ，比例 · V', MXU], ['除法', '÷ √d', DMA], ['转置', 'Kᵀ，Vᵀ', RED], ['softmax', '下一章', GRAY]];
  const b = items.map(([n, s, p], i) => box(330 + i * 420, 520, 360, 160, n, p, { size: 50, sub: s }));
  say('回忆第 16 章的公式：Q 乘 K 的转置，除以根号 d，做 softmax，再乘 V。', { '公式': () => f.show(), 'softmax': () => b[3].show() });
  say('里面的乘法、除法和转置，这一章全部搞定。', { '乘法': () => b[0].show(), '除法': () => b[1].show(), '转置': () => b[2].show().pop() });
  const n = big(960, 760, 'MXU 只会一件事：conv（第 06 章）', { size: 46, color: MXU[0] });
  const q = big(960, 870, '要不要给芯片加一条「矩阵乘法」指令？', { size: 44 });
  const no = big(960, 870, '不用。', { size: 70, color: SPM[0] });
  say('那要不要给芯片，加一条矩阵乘法的指令呢？', { '芯片': () => n.show(), '加一条': () => q.show() });
  say('不用。要明白为什么，得先看清楚卷积在做什么。', { '不用': () => { q.hide(); no.show().pop(); }, '看清楚': () => n.pop() });
});

// ------------------------------------------------------------------ 3
scene('先看 3×3 卷积', () => {
  heading('卷积在做什么？', { on: true });
  const px = (i, j) => [300 + j * 100, 280 + i * 100];
  const cell = [0, 1, 2, 3, 4, 5].map(i => [0, 1, 2, 3, 4].map(j => box(...px(i, j), 92, 92, '', GRAY, { r: 8, sw: 2, on: true })));
  label(500, 900, '一张图片，一格是一个像素', { on: true });
  const win = frame(...px(2, 2), 300, 300, MXU);
  const head = big(1340, 330, '', { size: 52, color: MXU[0] }), s1 = label(1340, 440, '', { size: 38 }), s2 = label(1340, 510, '', { size: 38 });
  say('卷积本来是用来处理图片的。图片上的每一个小格，叫做像素。', { '图片': () => cell.forEach((r, i) => r.forEach((c, j) => c.pop((i + j) * 0.06))), '像素': () => paint(cell[2][2], GOLD) });
  say('3 乘 3 的卷积，有一个小窗口，像放大镜一样在图片上移动。', {
    '3 乘 3': () => { win.show(); head.to({ str: '3×3 的窗口' }, 0.01).show(); },
    '移动': () => { win.to({ x: px(2, 3)[0] }, 0.5).to({ y: px(3, 3)[1] }, 0.5, 0.5).to({ x: px(2, 2)[0], y: px(2, 2)[1] }, 0.5, 1); },
  });
  const around = [];
  for (let i = 1; i <= 3; i++) for (let j = 1; j <= 3; j++) if (i !== 2 || j !== 2) around.push(cell[i][j]);
  say('算一个位置时，它看自己，也看周围 8 个邻居。', { '看自己': () => { s1.to({ str: '看自己和周围 8 个邻居' }, 0.01).show(); cell[2][2].pop(); }, '8 个邻居': () => around.forEach((c, i) => { paint(c, AC); c.pop(i * 0.08); }) });
  say('现在把窗口缩小，缩到只有 1 乘 1。', { '缩小': () => { win.to({ w: 100, h: 100 }, 1.2); head.to({ str: '1×1 的窗口' }, 0.01, 0.8); } });
  say('邻居全都不见了，每个像素只看自己。秘密藏在通道里。', { '不见了': () => { around.forEach(c => { paint(c, GRAY); c.to({ o: 0.4 }); }); s1.to({ str: '邻居没有了，只看自己' }, 0.01); }, '只看自己': () => { cell[2][2].pop(); win.pop(); }, '通道': () => s2.to({ str: '秘密在「通道」里', color: DMA[0] }, 0.01).show() });
});

// ------------------------------------------------------------------ 4
scene('很瘦的图片', () => {
  heading('一张很瘦的图片：高 2，宽 1，通道 3', { on: true });
  // Two pixels; the three channels of each are first drawn behind one another.
  const deep = (i, j) => ({ x: 420 + j * 55, y: 420 + i * 260 - j * 40 });
  const wide = (i, j) => ({ x: 800 + j * 160, y: 420 + i * 150 });
  const c = [];
  for (let i = 0; i < 2; i++) for (let j = 2; j >= 0; j--) c.push({ i, j, b: box(deep(i, j).x, deep(i, j).y, 140, 110, X[i][j], AC, { size: 46 }) });
  const at = (i, j) => c.find(e => e.i === i && e.j === j).b;
  const names = [0, 1].map(i => label(230, 420 + i * 260, '像素 ' + i, { size: 36 }));
  say('彩色图片的每个像素，带着红绿蓝 3 个数字。这就叫 3 个通道。', { '像素': () => { names[0].show(); at(0, 0).show(); }, '3 个数字': () => [1, 2].forEach(j => at(0, j).show(0.4, j * 0.25)), '通道': () => [0, 1, 2].forEach(j => at(0, j).pop(j * 0.15)) });
  say('现在想象一张很瘦的图片：只有 1 列，高 2 个像素。', { '很瘦': () => { names[1].show(); [0, 1, 2].forEach(j => at(1, j).show(0.4, j * 0.1)); } });
  say('把藏在后面的通道，横着摊开来。', { '摊开': () => { c.forEach(e => e.b.to(wide(e.i, e.j), 1.2)); names.forEach((n, i) => n.to({ x: 620, y: 420 + i * 150 }, 1.2)); } });
  const br = big(960, 700, '这不就是一个 2 行 3 列的矩阵吗？', { size: 50, color: MXU[0] });
  say('你看，这不就是一个 2 行 3 列的矩阵吗？', { '矩阵': () => { br.show(); c.forEach(e => e.b.pop((e.i + e.j) * 0.1)); } });
  const tok = [0, 1].map(i => label(1330, 420 + i * 150, '← token ' + i, { size: 40, color: AC[0], weight: 700, anchor: 'start' }));
  const feat = label(960, 300, '3 个特征', { size: 40, color: AC[0], weight: 700 });
  say('换个名字：一行是一个 token，3 个数字是它的 3 个特征。', { '一行': () => { names.forEach(n => n.hide()); tok.forEach((t, i) => t.show(0.4, i * 0.3)); }, '特征': () => feat.show().pop() });
  const eq = big(960, 830, '像素 ＝ token　　通道 ＝ 特征', { size: 56, color: SPM[0] });
  say('所以，像素对应 token，通道对应特征。', { '像素对应': () => eq.show(), '通道对应': () => eq.pop() });
});

// ------------------------------------------------------------------ 5
scene('并排看：矩阵乘法 vs 1×1 卷积', () => {
  svg('line', { x1: 960, x2: 960, y1: 110, y2: 715, stroke: LINE, 'stroke-width': 4 });
  const YX = i => 285 + i * 100, YW = i => 565 + i * 100;
  const CX = (ox, k) => ox + 130 + k * 126;
  const side = (ox, title, xs, ws, ys, rn) => {
    const s = { t: big(ox + 450, 140, title, { size: 46, color: MXU[0] }), xl: label(CX(ox, 1), 206, xs, { color: AC[0], weight: 600 }), wl: label(CX(ox, 1), 484, ws, { color: BC[0], weight: 600 }), yl: label(ox + 730, 206, ys, { color: RC[0], weight: 600 }) };
    s.x = matrix(CX(ox, 0), YX(0), X, AC, { w: 116, h: 90, size: 46 });
    s.w = matrix(CX(ox, 0), YW(0), W, BC, { w: 116, h: 90, size: 46 });
    s.y = matrix(ox + 670, YX(0), Y.map(r => r.map(() => '')), RC, { w: 116, h: 90, size: 46 });
    s.rn = [0, 1].map(j => label(ox + 530, YW(j), rn + j, { size: 32 }));
    s.a = arrow([[ox + 468, 335], [ox + 590, 335]], { color: SOFT });
    return s;
  };
  const L = side(0, '矩阵乘法', 'x：2 个 token，3 个特征', 'W：2 行权重', '结果：2×2', '第 ');
  const R = side(960, '1×1 卷积', '图片：2 个像素，3 个通道', '2 个 1×1 卷积核', '输出图片：2 通道', '核 ');
  L.rn.forEach((e, j) => e.to({ str: '行 ' + j }, 0.01));
  const rows = (s, f) => flat(s[f]);
  say('现在是最重要的一步。左边写矩阵乘法，右边写 1 乘 1 卷积，用同一批数字。', { '左边': () => L.t.show(), '右边': () => R.t.show() });
  say('左边的 x，是 2 个 token。右边，它是那张瘦图片的 2 个像素。', { '左边的': () => { L.xl.show(); showAll(rows(L, 'x')); }, '右边': () => { R.xl.show(); showAll(rows(R, 'x')); } });
  say('左边的 W，是一个 2 行的权重矩阵。2 行，代表要算出 2 个新特征。', { 'W': () => { L.wl.show(); showAll(rows(L, 'w')); L.rn.forEach(e => e.show()); }, '新特征': () => { L.a.to({ p: 1 }); L.yl.show(); showAll(rows(L, 'y')); } });
  say('右边，它是 2 个卷积核，每个大小 1 乘 1，带着 3 个权重。', { '2 个卷积核': () => { R.wl.show(); showAll(rows(R, 'w')); R.rn.forEach(e => e.show()); }, '带着': () => { R.a.to({ p: 1 }); R.yl.show(); showAll(rows(R, 'y')); } });
  const fx = [0, 1].map(() => [frame(256, YX(0), 386, 100), frame(1216, YX(0), 386, 100)])[0];
  const fw = [frame(256, YW(0), 386, 100), frame(1216, YW(0), 386, 100)];
  const calc = big(960, 830, '', { size: 58 });
  const aim = (i, j) => { fx.forEach(f => f.show(0.2).to({ y: YX(i) }, 0.4)); fw.forEach(f => f.show(0.2).to({ y: YW(j) }, 0.4)); };
  const send = (i, k, j) => { [0, 960].forEach((ox, n) => { fly(X[i][k], [CX(ox, k), YX(i)], [790 + n * 260, 752], AC); fly(W[j][k], [CX(ox, k), YW(j)], [870 + n * 260, 752], BC); }); };
  const put = (i, j, delay = 0) => () => [L, R].forEach(s => s.y[i][j].to({ label: String(Y[i][j]) }, 0.01, delay).pop(delay));
  say('算第一个结果。左边：拿 x 的第 0 行，对上 W 的第 0 行。', { '第 0 行': () => aim(0, 0), '对上': () => fw.forEach(f => f.pop()) });
  say('右边：卷积核 0 盖在像素 0 上。盖住的，正是同样这 6 个数字。', { '盖在': () => fx.concat(fw).forEach(f => f.pop()), '6 个数字': () => [L, R].forEach(s => s.x[0].concat(s.w[0]).forEach(c => c.pop())) });
  say('对应相乘：1 乘 1，2 乘 0，3 乘 1。', {
    '1 乘 1': () => { send(0, 0, 0); calc.to({ str: '1×1' }, 0.01, 0.7).show(0.2, 0.7); },
    '2 乘 0': () => { send(0, 1, 0); calc.to({ str: '1×1 ＋ 2×0' }, 0.01, 0.7); },
    '3 乘 1': () => { send(0, 2, 0); calc.to({ str: '1×1 ＋ 2×0 ＋ 3×1' }, 0.01, 0.7); },
  });
  say('加起来等于 4。左边填 4，右边也填 4。', { '等于 4': () => calc.to({ str: '1×1 ＋ 2×0 ＋ 3×1 ＝ 4' }, 0.01), '左边填': put(0, 0) });
  const next = (i, j, str) => () => { aim(i, j); calc.to({ str }, 0.01, 0.4); [0, 960].forEach(ox => fly(X[i].join(' '), [CX(ox, 1), YX(i)], [ox + 670 + j * 126, YX(i)], AC, 0, { w: 160 })); };
  say('换成第二个卷积核，也就是 W 的第 1 行：得到 2。', { '第二个': next(0, 1, '1×0 ＋ 2×1 ＋ 3×0 ＝ 2'), '得到 2': put(0, 1) });
  say('挪到下一个像素，也就是下一个 token：4 乘 1，加 6 乘 1，得 10。', { '下一个像素': next(1, 0, '4×1 ＋ 5×0 ＋ 6×1 ＝ 10'), '得 10': put(1, 0) });
  say('最后一个，只有中间的 5 乘 1，得 5。', { '最后一个': next(1, 1, '4×0 ＋ 5×1 ＋ 6×0 ＝ 5'), '得 5': put(1, 1) });
  const same = big(960, 920, '两边：同样的数字，同样的乘法，同样的结果', { size: 46, color: SPM[0] });
  say('两边的 4 个结果，一模一样。不是差不多，是完全相同的计算。', { '一模一样': () => { fx.concat(fw).forEach(f => f.hide()); [L, R].forEach(s => flat(s.y).forEach((c, i) => c.pop(i * 0.15))); }, '完全相同': () => same.show() });
});

// ------------------------------------------------------------------ 6
scene('对照表', () => {
  heading('只是换了一套名字', { on: true });
  const t = table(360, 230, [600, 600], [['图片和卷积的说法', '句子和矩阵的说法'], ['像素', 'token'], ['通道', '特征'], ['一个 1×1 卷积核', 'W 的一行'], ['输出通道数', '新特征的个数'], ['高 × 1', 'token 数']], { size: 38, h: 92 });
  t.lines[0].show();
  say('我们做一张对照表。像素就是 token，通道就是特征。', { '像素': t.on(1), '通道': t.on(2) });
  say('一个卷积核，就是 W 的一行。有几个输出通道，就有几个新特征。', { '一个卷积核': t.on(3), '几个输出': t.on(4) });
  say('图片的高就是 token 的个数，宽固定是 1。', { '图片的高': t.on(5), '宽固定': t.mark(5) });
  const n = big(960, 860, '硬件只看到三个数字：高、宽、通道', { size: 48, color: MXU[0] });
  say('硬件不知道这是图片还是句子，它只看高、宽、通道三个数字。', { '硬件': () => t.unmark(), '只看': () => n.show() });
});

// ------------------------------------------------------------------ 7
scene('内存里：一个字节都不用动', () => {
  heading('内存里的数据，本来就长这样', { on: true });
  const at = i => 690 + i * 110;
  label(330, 330, '输入', { size: 40, color: AC[0], weight: 700, on: true });
  label(330, 650, '权重', { size: 40, color: BC[0], weight: 700, on: true });
  const x = cells(640, 330, [1, 2, 3, 4, 5, 6], { w: 100, h: 90, pal: AC, size: 40, gap: 10 });
  const w = cells(640, 650, [1, 0, 1, 0, 1, 0], { w: 100, h: 90, pal: BC, size: 40, gap: 10 });
  say('那要不要先搬一搬数据，把矩阵改成图片的样子？也不用。', { '搬一搬': () => showAll(x), '也不用': () => showAll(w) });
  const br = (y, k, s, pal) => group(() => { svg('path', { d: `M ${at(3 * k) - 48} ${y} v 18 h 316 v -18`, fill: 'none', stroke: pal[0], 'stroke-width': 4 }); text(at(3 * k + 1), y + 62, s, { size: 34, color: pal[0], weight: 600, on: true }); });
  const a = [br(385, 0, '像素 0', AC), br(385, 1, '像素 1', AC)];
  say('内存是一长条。每 3 个字节，是一个像素，也是一个 token。', { '内存': () => x.forEach((c, i) => c.pop(i * 0.1)), '像素': () => showAll(a, 0.5), 'token': () => a.forEach((g, i) => { g.hide(); br(385, i, 'token ' + i, RC).show(0.4, 0.4); }) });
  const b = [br(705, 0, '卷积核 0', BC), br(705, 1, '卷积核 1', BC)];
  const shape = big(960, 850, '权重的排列：[输出通道, k, k, 输入通道]', { size: 40, mono: true });
  say('权重按输出通道排。窗口是 1 时，它就是 2 行 3 列的矩阵 W。', { '按输出通道': () => { showAll(b, 0.5); shape.show(); }, '窗口是': () => shape.to({ str: '[2, 1, 1, 3]　＝　2 行 3 列的矩阵' }, 0.01).pop(), '矩阵 W': () => w.forEach((c, i) => c.pop(i * 0.08)) });
});

// ------------------------------------------------------------------ 8
scene('让芯片真的算一次', () => {
  const c = code(DEMO, 'Instr conv;', 'conv.out_c = cols;', 210, 120, { width: 1500, size: 30 });
  c.show();
  say('Demo 的第 1 段，直接给芯片写一条 conv 指令。', { 'conv 指令': () => c.focus('conv.op = Opcode::Conv;') });
  say('src 是输入 a，放在地址 0。src2 是权重 b，放在地址 256。', { 'src 是': () => c.focus('conv.src = 0;'), 'src2': () => c.focus('conv.src2 = 256;') });
  say('高度填 token 数，宽度填 1，通道数填特征数。', { '高度': () => c.focus('conv.in_h = conv.out_h = rows;'), '宽度': () => c.focus('conv.in_w = conv.out_w = 1;'), '通道数': () => c.focus('conv.in_c = depth;', 'conv.out_c = cols;') });
  c.hide();
  const t = terminal(OUT, '== 1. A matrix', '[   10    5 ]', { x: 110, y: 230, width: 1700, size: 34, title: '$ ./build/ch17_matmul（第 1 段）' });
  const m = frame(960, 437, 1, 1);
  m.to({ x: 560, y: 0, w: 10, h: 10 }, 0.01);
  const note = big(960, 720, '2x1x3：高 2、宽 1、3 个通道　　k1：窗口是 1×1', { size: 40 });
  say('运行一下。2x1x3，就是高 2，宽 1，3 个通道。k1 就是 1 乘 1 的窗口。', { '运行': () => t.show().reveal('== 1.', 'MXU conv'), '高 2': () => note.show(), 'k1': () => note.pop() });
  say('结果是 4，2，10，5，和我们手算的完全一样。', { '4，': () => t.reveal('[    4    2 ]', '[   10    5 ]', 0.6), '手算': () => t.focus('[    4    2 ]', '[   10    5 ]') });
});

// ------------------------------------------------------------------ 10
scene('要花多少时间', () => {
  heading('MXU 每个周期：16 个输入通道 × 16 个输出通道', { on: true });
  const blocks = (x, y, n, m, pal) => Array.from({ length: n }, (_, i) => Array.from({ length: m }, (_, j) => box(x + j * 190, y + i * 110, 180, 100, '16×16', pal, { size: 32 })));
  const g = blocks(330, 340, 2, 2, MXU);
  const il = label(425, 250, '输入 32 个特征 → 2 批（横）', { anchor: 'middle' }), ol = label(425, 540, '输出 32 个特征 → 2 批（竖）');
  const calc = big(1310, 330, '', { size: 46 }), c2 = big(1310, 440, '', { size: 46 });
  const res = number(1310, 570, 0, { size: 110, color: MXU[0], format: v => Math.round(v) + ' 周期' });
  say('要花多少时间？MXU 每个周期处理 16 乘 16 这么大一块。', { '16 乘 16': () => { g[0][0].show().pop(); } });
  say('32 个 token，32 个特征变 32 个，输入和输出都要分 2 批。', { '输入和': () => { g[0][1].show(); il.show(); }, '输出都': () => { g[1].forEach(b => b.show()); ol.show(); } });
  say('32 乘 2 再乘 2 是 128，加上启动的 32，一共 160 个周期。', { '32 乘': () => calc.to({ str: '32 × 2 × 2 ＝ 128' }, 0.01).show(), '是 128': () => res.show().to({ value: 128 }, 0.6), '启动': () => c2.to({ str: '128 ＋ 启动 32 ＝ 160' }, 0.01).show(), '一共': () => res.to({ value: 160 }, 0.6) });
  [calc, c2, res, il, ol, ...flat(g)].forEach(e => e.hide());
  const bar33 = cells(300, 420, Array(33).fill(''), { w: 24, h: 90, pal: AC });
  const slots = [0, 1, 2].map(k => frame(300 + k * 384 + 192, 420, 380, 120, k < 2 ? MXU : RED));
  const l33 = big(960, 280, '33 个特征：要 3 批', { size: 48 });
  const l48 = big(960, 600, '和 48 个特征一样贵', { size: 48, color: RED[0] });
  const gpt = big(960, 800, 'GPT-2 的宽度：768 ＝ 48 × 16', { size: 48, color: SPM[0] });
  say('如果是 33 个特征，多出来的 1 个，也要占一整批，和 48 个一样贵。', { '如果是': () => { showAll(bar33, 0.02); l33.show(); slots[0].show(0.3, 0.6); slots[1].show(0.3, 0.8); }, '多出来': () => { paint(bar33[32], RED); bar33[32].pop(); slots[2].show(); }, '一样贵': () => l48.show() });
  say('所以真实模型的宽度，几乎都是 16 的倍数，比如 GPT-2 的 768。', { '比如': () => gpt.show().pop() });
});

// ------------------------------------------------------------------ 11
scene('一个新的图运算：MatMul', () => {
  heading('IR 里只加一个运算', { on: true });
  const f = text(960, 250, 'MatMul(a, b) = alpha · a · bᵀ  (+ bias)', { size: 54, weight: 700 });
  say('编译器这边，我们在 IR，也就是中间表示里，只加一个运算，叫 MatMul。', { 'MatMul': () => f.show() });
  const al = label(960, 340, 'alpha：乘在前面的一个数字，等一下有大用', { size: 36 });
  say('它算 a 乘 b 的转置。前面的 alpha 是一个数字，等一下有大用。', { 'alpha': () => al.show() });
  const q = big(960, 440, '为什么是 a · bᵀ，不是 a · b？', { size: 46, color: MXU[0] });
  say('为什么要带转置呢？为了内存。', { '为什么': () => q.show(), '内存': () => q.pop() });
  const m = matrix(230, 560, [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], BC, { w: 90, h: 76, size: 32, gx: 8, gy: 8 });
  const ml = label(377, 850, 'b 矩阵（格子里是地址）', { size: 30 });
  const strip = cells(690, 640, Array.from({ length: 12 }, (_, i) => i), { w: 90, h: 80, pal: GRAY, size: 32 });
  const sl = label(1230, 550, '内存：一行接一行地放', { size: 34 });
    const pick = (list, pal) => () => { strip.forEach(c => paint(c, GRAY)); flat(m).forEach(c => paint(c, BC)); list.forEach((k, n) => { paint(strip[k], pal); strip[k].pop(n * 0.25); paint(m[Math.floor(k / 4)][k % 4], pal); }); };
  const r = big(1230, 760, '', { size: 40 });
  say('矩阵在内存里一行接一行放。读一整行，数字紧挨着。', { '内存里': () => { showAll(flat(m), 0.03); ml.show(); sl.show(); showAll(strip, 0.04); }, '一整行': pick([4, 5, 6, 7], SPM), '紧挨着': () => r.to({ str: '读一行：连续，快', color: SPM[0] }, 0.01).show() });
  say('读一整列，就得跳着读，每个数字隔得很远。', { '一整列': pick([1, 5, 9], RED), '跳着': () => r.to({ str: '读一列：跳着读，慢', color: RED[0] }, 0.01) });
  say('定义成 b 的转置，两边读的都是整行，硬件最舒服。', { '转置': () => q.to({ str: 'a 的一行 · b 的一行：两边都连续', color: SPM[0] }, 0.01).pop(), '整行': pick([4, 5, 6, 7], SPM) });
});

// ------------------------------------------------------------------ 12
scene('同一条指令，三种用法', () => {
  const f = figure(DIR + 'images/ch17_matmul.svg', { w: 1700, y: 505, maxH: 800 });
  f.show();
  say('第一种，全连接层。b 是训练好的权重 W，编译时就知道。', { '全连接层': () => f.spot('全连接层', '编译时就知道'), '训练好': () => f.spot('训练好的权重') });
  say('第二种，比对分数。Q 乘 K 的转置。', { '比对': () => f.spot('比对分数', '我是谁', '两边都是刚算出来的') });
  say('第三种，取出内容：softmax 算出的比例，乘上 V 的转置。', { '取出': () => f.spot('取出内容', '转置过的内容', '两边都是刚算出来的#2') });
  say('后两种很特别：b 不是常量，是芯片刚刚才算出来的。', { '后两种': () => f.spot('我是谁', '转置过的内容'), '刚刚才': () => f.outline('我是谁', '转置过的内容') });
});

// ------------------------------------------------------------------ 13
scene('权重可以是刚算出来的吗？', () => {
  heading('对硬件来说，「权重」是什么？', { on: true });
  const c = code(DEMO, 'conv.src = 0;', 'conv.src2 = 256;', 260, 210, { width: 1400, size: 34 });
  const ins = box(440, 650, 380, 180, 'conv 指令', MXU, { solid: true, size: 46, sub: 'src2 = 256' });
  const a = arrow([[640, 650], [1010, 650]], { width: 9, head: 30, color: BC[0] });
  const mem = box(1330, 650, 620, 200, '训练好的 W', BC, { size: 48, sub: '地址 256 开始' });
  say('那刚算出来的数据，能当权重用吗？看指令，src2 只是一个地址。', { '看指令': () => c.show(), 'src2': () => c.focus('conv.src2 = 256;') });
  say('芯片从这个地址开始读，读到什么，就拿什么去乘。', { '这个地址': () => { ins.show(); a.to({ p: 1 }, 0.6, 0.4); mem.show(0.4, 0.8); }, '拿什么': () => fly('数', [1100, 650], [440, 650], BC) });
  say('放的是训练好的权重，还是刚算出来的 K，它完全不知道。', { '训练好': () => mem.pop(), '刚算出来': () => mem.to({ label: '刚算出来的 K', fill: RC[1], stroke: RC[0] }, 0.3).pop() });
  const n = big(960, 870, '硬件不用改。要改的是编译器的假设。', { size: 50, color: SPM[0] });
  say('所以硬件不用改。要改的是编译器，因为它以前到处假设：权重一定是常量。', { '硬件': () => n.show(), '假设': () => n.pop() });
});

// ------------------------------------------------------------------ 14
scene('编译器要改掉的假设', () => {
  heading('以前到处假设：权重一定是常量', { on: true });
  const t = table(200, 230, [720, 800], [['以前的假设', '现在'], ['权重放在常量区，编译时写好', 'b 在中间结果里，每次都不同'], ['每个输出通道一个 scale', '整个 b 只有一把尺'], ['一组的输入只有「图片」', 'b 也是输入，要先算好']], { size: 36, h: 100 });
  t.lines[0].show();
  say('有三个假设要改。第一，权重是编译时写好的。现在 b 住在中间结果的内存里。', { '第一': t.on(1), '现在': t.mark(1) });
  say('第二，以前每个输出通道有自己的尺，也就是 scale。刚算出来的 b，只能整个共用一把。', { '第二': () => { t.on(2)(); t.mark(2)(); } });
  say('第三，也是最危险的一点：b 现在也是一个输入了。', { '第三': () => { t.on(3)(); t.mark(3)(); } });
});

// ------------------------------------------------------------------ 15
scene('忘了 b 也是输入', () => {
  heading('b 也是输入：它必须先算好', { on: true });
  const q = box(330, 270, 280, 90, '算 Q', AC, { size: 40 }), k = box(330, 440, 280, 90, '算 K', BC, { size: 40 });
  const m = box(960, 355, 380, 110, 'MatMul(Q, K)', MXU, { solid: true, size: 40, mono: true });
  const a1 = arrow([[475, 270], [765, 335]]), a2 = arrow([[475, 440], [765, 375]], { color: BC[0] });
  say('想象编译器忘了这件事。它以为这个乘法，只需要等 Q。', { '忘了': () => { q.show(); k.show(); m.show(); }, '只需要': () => a1.to({ p: 1 }) });
  const bad = big(1500, 355, 'K 还没算好！', { size: 44, color: RED[0] });
  say('它可能把 K 排到后面，或者太早把 K 的内存让给别人。', { '排到后面': () => { k.to({ x: 1500, y: 470 }, 0.9); paint(k, RED); bad.to({ y: 310 }, 0.01).show(0.4, 0.8); }, '让给别人': () => bad.to({ str: 'K 的内存被覆盖！' }, 0.01).pop() });
  const c = code('steps/ch07_fusion/fusion.cpp', 'std::vector<int> activation_inputs', '^}', 260, 570, { width: 1400, size: 28 });
  say('解决办法：用一个函数回答，哪些输入不是常量。', { '一个函数': () => { c.show(); k.to({ x: 330, y: 440 }, 0.8); paint(k, BC); bad.hide(); a2.to({ p: 1 }, 0.5, 0.8); } });
  say('融合、排序、内存规划，全部用这个函数，就不会漏掉 b。', { '融合': () => c.focus('if (!g.values[in].is_const)'), '漏掉': () => c.focus('return result;') });
});

// ------------------------------------------------------------------ 16
scene('除以 √d 是免费的', () => {
  heading('分数要除以 √d，芯片没有除法指令', { on: true });
  const f = text(960, 270, '倍率 ＝ scale_a × scale_b ÷ scale_out', { size: 48, weight: 700 });
  say('接下来是除以根号 d。芯片没有除法指令，难道要加一条？', { '根号 d': () => f.show() });
  const why = label(960, 360, 'int8 × scale ＝ 真实的值', { size: 40 });
  say('回忆第 05 章：每个 int8 配一把尺，叫 scale。', { 'int8': () => why.show() });
  say('两个数相乘累加，得到很大的 int32。再乘一个倍率，才变回 int8。', { 'int32': () => why.to({ str: 'int8 × int8 累加 → int32 → × 倍率 → int8' }, 0.01).pop(), '倍率': () => f.pop() });
  say('反正本来就要乘一个常量，那就把根号 d 分之 1，提前乘进去！', { '提前乘': () => f.to({ str: '倍率 ＝ scale_a × scale_b ÷ scale_out ÷ √d' }, 0.01).to({ color: MXU[0] }).pop() });
  const q = [0, 4].map((v, i) => box(350 + i * 110, 500, 100, 80, v, AC, { size: 44 })), k = [0, 4].map((v, i) => box(350 + i * 110, 620, 100, 80, v, BC, { size: 44 }));
  const ql = label(180, 500, 'Q', { size: 42, color: AC[0], weight: 700 }), kl = label(180, 620, 'K', { size: 42, color: BC[0], weight: 700 });
  const sn = label(405, 710, 'scale 0.5：4 代表 2', { size: 34 });
  say('用第 16 章的 D 问号和 D7 来算。Q 和 K 都是 0，2。尺是 0.5，所以 2 存成 4。', { 'Q 和 K': () => { ql.show(); kl.show(); showAll(q.concat(k)); }, '存成 4': () => { sn.show(); [q[1], k[1]].forEach(e => e.pop()); } });
  const acc = big(880, 560, '0×0 + 4×4 = 16', { size: 48 });
  say('点积：0 乘 0，加 4 乘 4，累加器里是 16。', { '0 乘 0': () => { fly(0, [350, 500], [760, 560], AC); fly(0, [350, 620], [760, 560], BC); }, '4 乘 4': () => { fly(4, [460, 500], [950, 560], AC); fly(4, [460, 620], [950, 560], BC); }, '是 16': () => acc.show() });
  const mul = big(1510, 500, '0.5×0.5 ÷ 0.05 ÷ 1.414', { size: 40 }), mv = number(1510, 600, 0, { size: 76, color: MXU[0], format: v => '× ' + v.toFixed(3) });
  say('分数的尺是 0.05，根号 2 约是 1.414。倍率等于 3.536。', { '0.05': () => mul.show(), '3.536': () => mv.show().to({ value: 3.536 }, 0.8) });
  const r = big(960, 800, '16 × 3.536 ＝ 56.6 → 57', { size: 56 }), real = big(960, 890, '57 × 0.05 ＝ 2.85　（手算是 2.83）', { size: 44, color: SPM[0] });
  say('16 乘 3.536，是 56.6，四舍五入得 57。', { '16 乘': () => fly(16, [990, 560], [960, 800], RC), '57#1': () => r.show() });
  say('57 乘上尺 0.05，代表 2.85。手算是 2.83，差别只来自四舍五入。', { '2.85': () => real.show(), '手算': () => real.pop() });
});

// ------------------------------------------------------------------ 17
scene('两种都跑一次', () => {
  const t = terminal(OUT, '== 2. Attention', 'Same instruction', { x: 160, y: 100, width: 1600, size: 28, title: '$ ./build/ch17_matmul（第 2 段）' });
  say('Demo 的第 2 段，有除和没除，各跑一次。', { '第 2 段': () => t.show().reveal('== 2.') });
  say('没有除的，倍率是 5，分数是 80，代表 4。', { '没有除': () => { t.reveal('without the division', '[    0   80    0 ]  = [  0.00  4.00  0.00 ]'); t.focus('without the division'); }, '是 80': () => t.focus('[   80    0  -80 ]') });
  say('除了根号 2 的，倍率是 3.536，分数变成 57，代表 2.85。', { '除了': () => { t.reveal('with / sqrt(2)', '[    0   57    0 ]  = [  0.00  2.85  0.00 ]'); t.focus('with / sqrt(2)'); }, '57#1': () => t.focus('[   57    0  -57 ]') });
  say('指令和周期一模一样，只有一个常量不同，所以除法是免费的。', { '指令': () => { t.reveal('Same instruction'); t.focus('Same instruction'); } });
});

// ------------------------------------------------------------------ 18
scene('转置很贵', () => {
  heading('麻烦的是最后一步：要的是 Vᵀ', { on: true });
  const n = big(960, 230, '比例 · V　＝　MatMul(比例, Vᵀ)', { size: 44 });
  say('最后要算比例乘 V。MatMul 自带转置，所以要给它 V 的转置。', { 'MatMul': () => n.show() });
  const x = i => 210 + i * 100;
  const from = label(960, 330, '原来：一行接一行（4×4 的小例子）', { size: 34 }), to = label(960, 640, '转置后', { size: 34 });
  const vals = Array.from({ length: 16 }, (_, i) => i);
  const rowPal = i => [AC, BC, RC, MXU][Math.floor(i / 4)];
  const src = vals.map(i => box(x(i), 420, 92, 80, i, rowPal(i), { size: 34 }));
  const slots = vals.map(i => box(x(i), 730, 92, 80, '', GRAY, { size: 34, dash: '8 6' }));
  const mv = vals.map(i => box(x(i), 420, 92, 80, i, rowPal(i), { size: 34 }));
  say('转置就是行变成列。原本相邻的两个字节，搬过去以后隔得很远。', { '行变成列': () => { from.show(); showAll(src, 0.04); to.show(); showAll(slots, 0.02); }, '相邻': () => { src[0].pop(); src[1].pop(); }, '隔得很远': () => [0, 1].forEach(i => { src[i].to({ o: 0.3 }, 0.1); mv[i].show(0.1).to({ x: x(i * 4), y: 730 }, 0.9); }) });
  say('搬运工 DMA，一次能搬 8 个字节，前提是它们连在一起。现在只能一个一个搬。', { 'DMA': () => src.slice(0, 8).forEach(c => c.pop()), '前提': () => vals.slice(2).forEach((i, k) => { src[i].to({ o: 0.3 }, 0.1, k * 0.14); mv[i].show(0.1, k * 0.14).to({ x: x((i % 4) * 4 + Math.floor(i / 4)), y: 730 }, 0.6, k * 0.14); }) });
  [n, from, to, ...src, ...slots, ...mv].forEach(e => e.hide());
  const b1 = bar(560, 400, 1100, 160, 1056, MXU, { h: 90, size: 40, label: '算一次 32×32 乘法', unit: ' 周期' });
  const b2 = bar(560, 540, 1100, 1056, 1056, RED, { h: 90, size: 40, label: '转置 32×32 矩阵', unit: ' 周期' });
  const f = big(960, 690, '1,024 字节 × 1 周期 ＋ 启动 32 ＝ 1,056', { size: 44 });
  const k = big(960, 830, '搬一次，比算一次贵 6 倍多', { size: 56, color: RED[0] });
  say('32 乘 32 的矩阵有 1024 个字节，一个字节一个周期，加上启动，要 1056 个周期。', { '1024#1': () => f.show(), '1056#1': () => b2.grow() });
  say('而算一次 32 乘 32 的矩阵乘法，才 160 个周期。搬一次，比算一次贵 6 倍多！', { '160#1': () => b1.grow(), '6 倍': () => k.show().pop() });
});

// ------------------------------------------------------------------ 19
scene('用数学消掉转置', () => {
  heading('(a · bᵀ)ᵀ ＝ b · aᵀ', { on: true });
  const why = label(960, 230, '第 s 行第 t 列：「b 的第 s 行」和「a 的第 t 行」的点积', { size: 40 });
  say('幸好数学帮忙。a 乘 b 转置，整个再转置，等于 b 乘 a 的转置。', { '整个': () => heading });
  say('道理很简单：每一格都是两行的点积，左右交换，答案不变。', { '每一格': () => why.show(), '交换': () => why.pop() });
  const v = big(960, 340, 'V = MatMul(x, W)　　→　　Vᵀ = MatMul(W, x)', { size: 44, color: MXU[0] });
  say('V 本身就是一个乘法：x 乘 W。要 V 的转置，把两个输入对调就好！', { 'V 本身': () => v.show(), '对调': () => v.pop() });
  const xl = label(470, 440, '当「图片」', { size: 36, weight: 600 }), wl = label(1010, 440, '当「权重」', { size: 36, weight: 600 }), yl = label(1560, 440, '结果', { size: 36, weight: 600 });
  const xm = X.map((r, i) => r.map((q, j) => box(370 + j * 100, 530 + i * 85, 92, 76, q, AC, { size: 36 })));
  const wm = W.map((r, i) => r.map((q, j) => box(910 + j * 100, 530 + i * 85, 92, 76, q, BC, { size: 36 })));
  const ym = matrix(1510, 530, [[4, 2], [10, 5]], RC, { w: 100, h: 76, size: 36, gy: 9 });
  const ar = arrow([[1260, 572], [1420, 572]]);
  const tag = big(960, 760, '', { size: 44 });
  say('正着算：x 当图片，W 当权重，得到 V，每个 token 一行。', { 'x 当': () => { xl.show(); showAll(flat(xm)); }, 'W 当': () => { wl.show(); showAll(flat(wm)); }, '得到 V': () => { ar.to({ p: 1 }); yl.show(); showAll(flat(ym)); tag.to({ str: 'MatMul(x, W) ＝ V：一行是一个 token' }, 0.01).show(); } });
  say('现在对调：W 站到图片的位置，x 站到权重的位置。', { '对调': () => flat(ym).forEach(e => e.hide()), 'W 站': () => wm.forEach(r => r.forEach(e => e.to({ x: e.target.x - 540 }, 1))), 'x 站': () => xm.forEach(r => r.forEach(e => e.to({ x: e.target.x + 540 }, 1))) });
  const zm = matrix(1510, 530, [[4, 10], [2, 5]], RC, { w: 100, h: 76, size: 36, gy: 9 });
  say('算出来是 4，10 和 2，5。', { '4，10': () => { showAll(zm[0], 0.3); tag.to({ str: 'MatMul(W, x) ＝ Vᵀ：一行是一个特征' }, 0.01); }, '2，5': () => showAll(zm[1], 0.3) });
  const win = big(960, 870, '没有搬任何数据：多花 0 个周期', { size: 48, color: SPM[0] });
  say('正好是 V 的转置。没有搬任何东西，一个多余的周期都没花。', { '正好': () => zm.forEach((r, i) => r.forEach((e, j) => e.pop((i + j) * 0.2))), '没有搬': () => win.show() });
});

// ------------------------------------------------------------------ 20
scene('写成图优化规则', () => {
  const c = code('steps/ch04_passes/passes.cpp', 'int m = g.producer_of(n.inputs[0]);', 'return true;', 100, 100, { width: 1720, size: 28 });
  c.show();
  say('这个改写由编译器自动做，是第 04 章消除转置的第 4 条规则。', { '第 4 条': () => c.focus('int m = g.producer_of') });
  say('条件一：这个转置的前面，必须是一个 MatMul。', { '条件一': () => c.focus('bool swappable') });
  say('条件二：它只有 2 个输入，也就是没有 bias，偏置。', { '条件二': () => c.focus('g.nodes[m].inputs.size() == 2') });
  say('因为 bias 按输出特征相加，对调以后，方向就错了。', { '方向': () => c.focus('g.nodes[m].inputs.size() == 2') });
  say('条件三：转置的正是最后两个维度。条件四：结果只有这一个使用者。', { '条件三': () => c.focus('n.attrs.perm == std::vector'), '条件四': () => c.focus('g.has_single_use') });
  say('条件都满足，就把转置变成 MatMul，两个输入交换，再删掉原来那个。', { '变成': () => c.focus('n.op = OpKind::MatMul;'), '交换': () => c.focus('n.inputs = {'), '删掉': () => c.focus('erase_node') });

});

// ------------------------------------------------------------------ 21
scene('看编译器自己做', () => {
  heading('第 16 章的「查字典」模型', { on: true });
  const sc = box(960, 250, 900, 90, 'scaled_dot_product_attention', GRAY, { size: 38, mono: true });
  const parts = ['MatMul', 'CausalSoftmax', 'Transpose', 'MatMul'].map((s, i) => box(360 + i * 400, 400, 340, 90, s, i === 1 ? VPU : i === 2 ? RED : MXU, { size: 34, solid: true, mono: true }));
  say('来看真实模型。PyTorch 里的一行 attention，导入时拆成 4 个简单运算。', { '一行': () => sc.show(), '拆成': () => { parts.forEach((p, i) => p.show(0.4, i * 0.2)); sc.to({ o: 0.4 }, 0.5, 0.8); } });
  [sc, ...parts].forEach(e => e.hide());
  const emb = box(260, 420, 340, 90, '%embed', AC, { size: 36, mono: true }), wv = box(260, 580, 340, 90, '@value.weight', BC, { size: 34, mono: true });
  const mm = box(820, 500, 260, 110, 'MatMul', MXU, { size: 38, solid: true, mono: true }), tr = box(1220, 500, 300, 110, 'Transpose', RED, { size: 38, solid: true, mono: true });
  const out = box(1660, 500, 260, 110, 'MatMul', MXU, { size: 38, solid: true, mono: true });
  const a1 = arrow([[435, 420], [685, 485]]), a2 = arrow([[435, 580], [685, 515]]), a3 = arrow([[955, 500], [1065, 500]]), a4 = arrow([[1375, 500], [1525, 500]]);
  const lv = label(820, 600, '%value', { mono: true }), lt = label(1220, 600, '%attention_vt', { mono: true });
  const legend = label(960, 250, '@ 开头：常量（权重）　　% 开头：运行时才算出来', { size: 36 });
  say('图里有两种名字：带百分号的是运行时算的，另一种是常量。', { '运行时': () => { legend.show(); emb.show(); }, '常量': () => wv.show() });
  say('优化前：先算 value，再转置，最后相乘。', { '先算': () => { a1.to({ p: 1 }); a2.to({ p: 1 }); mm.show(); lv.show(); }, '再转置': () => { a3.to({ p: 1 }); tr.show(); lt.show(); }, '相乘': () => { a4.to({ p: 1 }); out.show(); } });
  say('规则一用上，Transpose 消失了，两个输入换了位置。', {
    'Transpose 消失': () => { tr.to({ o: 0, s: 0.5 }, 0.6); lv.hide(); a4.hide(); a3.hide(); arrow([[955, 500], [1525, 500]]).to({ p: 1 }, 0.6, 0.6); lt.to({ x: 820 }, 0.6); },
    '换了位置': () => { emb.to({ y: 580 }, 0.9); wv.to({ y: 420 }, 0.9); },
  });
  files.after = files[OUT].split('simplify-transposes: 11 -> 10 nodes')[1];
  const t = terminal('after', '%attention_scores = MatMul', '%attention = MatMul(%attention_weights', { x: 210, y: 680, width: 1500, size: 28, title: '$ ./build/ch17_matmul（第 4 段，优化后的图，节选）' });
  say('demo 打印的图也一样：节点从 11 个变成 10 个。', { 'demo': () => { legend.to({ str: 'simplify-transposes：11 → 10 个节点' }, 0.01); t.show().reveal('%attention_scores = MatMul', '%attention = MatMul(%attention_weights', 0.2); } });
  say('权重跑到了第一个位置。分数的 alpha 是 0.176777，就是根号 32 分之 1。', { '第一个位置': () => t.focus('%attention_vt = MatMul'), 'alpha': () => t.focus('alpha=0.176777') });
});

// ------------------------------------------------------------------ 22
scene('序列也是图片', () => {
  heading('放不下就要切块（第 09 章）', { on: true });
  const c = code('steps/ch09_tiling/tiling.cpp', 'Hwc hwc_of', '^}', 260, 230, { width: 1400, size: 32 });
  say('矩阵太大还是要切块。序列就当成高是 token 数、宽是 1 的图片。', { '矩阵': () => c.show(), '序列': () => c.focus('a sequence') });
  const n = big(960, 720, '就这一行，第 09、10 章的切块和代码生成直接能用', { size: 42, color: SPM[0] });
  const h = big(960, 840, '窗口只有 1×1，不看邻居 → 没有 halo', { size: 42 });
  say('这一行之后，以前的代码直接能用，而且没有 halo，不用重叠的边。', { '这一行': () => n.show(), 'halo': () => h.show() });
});

// ------------------------------------------------------------------ 23
scene('一个放不下的例子', () => {
  heading('64 个 token，128 个特征 → 512 个特征', { on: true });
  const sizes = [['x（输入）', 8, AC], ['W（权重）', 64, RED], ['结果', 32, RC], ['片上内存 SPM', 32, SPM]];
  const b = sizes.map(([s, v, p], i) => bar(520, 290 + i * 125, 1150, v, 64, p, { h: 84, size: 40, label: s, unit: ' KB' }));
  say('举个例子：64 个 token，128 个特征变成 512 个。输入是 8 KB。', { '8 KB': () => b[0].grow() });
  say('结果是 32 KB，权重 W 是 64 KB，比整个片上内存大一倍。', { '32 KB': () => b[2].grow(), '64 KB': () => b[1].grow(), '整个': () => b[3].grow() });
  b.forEach(e => e.hide());
  const d1 = box(560, 450, 620, 130, '切 token', AC, { size: 46, sub: '一次处理几个 token' }), d2 = box(1360, 450, 620, 130, '切输出特征', BC, { size: 46, sub: 'W 也只要一部分' });
  const d3 = box(960, 680, 800, 130, '输入特征：不能切', RED, { size: 46, sub: '点积需要完整的一行' });
  say('可以切两个方向。切 token，一次处理几个；或者切输出特征，W 也只要一部分。', { '切 token': () => d1.show(), '切输出': () => d2.show() });
  say('但输入特征不能切，因为点积需要完整的一行。', { '不能切': () => d3.show().pop() });
});

// ------------------------------------------------------------------ 24
scene('循环顺序：差很多', () => {
  heading('各切 4 份：16 块。先走哪个方向？', { on: true });
  const pos = (ox, t, f) => [ox + f * 150, 420 + t * 110];
  const grid = ox => [0, 1, 2, 3].map(t => [0, 1, 2, 3].map(f => box(...pos(ox, t, f), 140, 100, '', GRAY, { size: 40 })));
  const L = grid(210), R = grid(1260);
  const heads = [[435, '特征在外圈'], [1485, 'token 在外圈']].map(([x, s]) => big(x, 250, s, { size: 44 }));
  const axis = [435, 1485].map(x => label(x, 330, '← 4 批特征（W 各 16 KB）→', { size: 28 }));
  const tl = [90, 1140].map(x => label(x, 585, 'token', { size: 28 }));
  const loads = [435, 1485].map(x => number(x, 900, 0, { size: 60, color: DMA[0], format: v => 'W 载入 ' + Math.round(v) + ' KB' }));
  say('两个方向各切 4 份，一共 16 块。每批 W 是 16 KB。', { '16 块': () => { showAll(flat(L), 0.03); showAll(flat(R), 0.03); axis.forEach(a => a.show()); tl.forEach(a => a.show()); }, '16 KB': () => axis.forEach(a => a.pop()) });
  const run = (g, col, f, load, gap) => () => { let n = 0; for (let t = 0; t < 4; t++) { const d = t * gap; g[t][f].to({ fill: col[1], stroke: col[0], label: String(n + 1) }, 0.2, d).pop(d); n++; } load(); };
  const COL = [AC, BC, RC, MXU];
  const colRun = f => () => { [0, 1, 2, 3].forEach(t => L[t][f].to({ fill: COL[f][1], stroke: COL[f][0], label: String(f * 4 + t + 1) }, 0.2, t * 0.25).pop(t * 0.25)); loads[0].show().to({ value: 16 * (f + 1) }, 0.3); };
  say('第一种：拿着第 1 批 W，把所有 token 扫一遍。W 只载入一次。', { '第一种': () => heads[0].show(), '第 1 批': colRun(0) });
  say('然后换第 2 批，第 3 批，第 4 批。一共只载入 64 KB。', { '第 2 批': colRun(1), '第 3 批': colRun(2), '第 4 批': colRun(3) });
  const rowRun = t => () => { [0, 1, 2, 3].forEach(f => R[t][f].to({ fill: COL[f][1], stroke: COL[f][0], label: String(t * 4 + f + 1) }, 0.2, f * 0.25).pop(f * 0.25)); loads[1].show().to({ value: 64 * (t + 1) }, 0.8); };
  say('第二种：先固定前 16 个 token，把 4 批 W 轮流载入一遍。', { '第二种': () => heads[1].show(), '4 批 W': rowRun(0) });
  say('下一组 token，整个 W 又要重新载入。', { '下一组': rowRun(1), '重新': () => loads[1].pop() });
  say('4 组 token 载入 4 遍，一共 256 KB。', { '4 组': () => { rowRun(2)(); rowRun(3)(); }, '一共': () => loads[1].pop() });
});

// ------------------------------------------------------------------ 25
scene('实际跑出来的数字', () => {
  const t = terminal(OUT, '== 5. Cutting', '64                112', { x: 110, y: 100, width: 1700, size: 30, title: '$ ./build/ch17_matmul（第 5 段）' });
  say('Demo 的第 5 段，给出了真实的周期数。', { '第 5 段': () => t.show().reveal('== 5.', 'tokens per tile') });
  say('同样 16 块：特征在外圈，35328 个周期；token 在外圈，59520 个周期。', { '35328#1': () => { t.reveal('16                128  features'); t.focus('16                128  features'); }, '59520#1': () => { t.reveal('16                128  tokens'); t.focus('16                128  tokens'); } });

  say('编译器两种都估计，挑便宜的。它最后选的是：64 个 token 一起算，每次 112 个特征。', { '两种': () => t.reveal('64                512', '64                128'), '最后选': () => { t.reveal('the compiler chooses', '64                112'); t.focus('the compiler chooses', '64                112'); }, '112#1': () => t.focus('64                112') });

  t.hide();
  const h = big(960, 180, '为什么是 112，不是 128？', { size: 50, color: MXU[0] });
  // Scratchpad use of one tile in KB: weights, input, result, parameters (12 bytes per feature).
  const K = 40, x0 = 360;
  const stack = (y, parts, name, total, bad) => {
    let x = x0;
    const list = parts.map(([s, v, p]) => { const b = box(x + v * K / 2, y, v * K - 4, 100, s, p, { size: 30, r: 6 }); x += v * K; return b; });
    return { parts: list, name: label(x0 - 30, y, name, { size: 38, anchor: 'end', weight: 600 }), total: big(x0 + 34 * K + 20, y, total, { size: 34, anchor: 'start', color: bad ? RED[0] : SPM[0] }) };
  };
  const a = stack(400, [['W 16', 16, BC], ['x 8', 8, AC], ['结果 8', 8, RC], ['', 1.5, RED]], '128 个特征', '33.5 KB', true);
  const b = stack(600, [['W 14', 14, BC], ['x 8', 8, AC], ['结果 7', 7, RC], ['', 1.31, GRAY]], '112 个特征', '30.3 KB', false);
  const lim = group(() => { svg('line', { x1: x0 + 32 * K, x2: x0 + 32 * K, y1: 320, y2: 680, stroke: RED[0], 'stroke-width': 5, 'stroke-dasharray': '12 8' }); text(x0 + 32 * K, 290, '上限 32 KB', { size: 32, color: RED[0], on: true }); });
  say('128 为什么不行？W 16 KB，输入 8 KB，结果 8 KB，加起来正好 32。', { '128#1': () => { h.show(); a.name.show(); }, 'W 16': () => { a.parts[0].show(); lim.show(); }, '输入 8': () => a.parts[1].show(), '结果 8': () => a.parts[2].show() });
  say('可是每个输出特征，还要 12 个字节的参数。这样就超了。', { '参数': () => { a.parts[3].show(); a.total.show(); }, '超了': () => a.total.pop() });
  const n = big(960, 820, '112 ＝ 7 × 16，MXU 没有浪费', { size: 48, color: SPM[0] });
  say('换成 112，大约 30 KB，放得下，而且还是 16 的倍数。', { '换成': () => { b.name.show(); showAll(b.parts, 0.15); }, '放得下': () => b.total.show().pop(), '倍数': () => n.show() });
});

// ------------------------------------------------------------------ 27
mistakesScene('做这一章，有四个容易踩的坑。', [
  ['忘了 b 也是输入', 'K 还没算好，就拿去用了', '第一，忘了 b 也是输入。K 还没算好就被用了。', 'K 还'],
  ['有 bias 也对调输入', '程序不报错，答案悄悄地错', '第二，有 bias 还对调输入。答案会悄悄地错。', '答案'],
  ['V 还有别的使用者，也对调', '别人拿到的是转置过的数据', '第三，V 还有别人要用，却改掉了它。别人就拿到转置过的数据。', '别人就'],
  ['√d 的 d 用了整个宽度', '分数太小，注意力太平均', '第四，多头时，d 应该是每个头的宽度。用错了，注意力就太平均。', '太平均'],
]);

// ------------------------------------------------------------------ 28
quizScene(() => {
  heading('算一算', { on: true });
  const a = big(960, 300, 'Q 和 K 的 scale 都是 0.1，d ＝ 64', { size: 48 }), b = big(960, 400, '分数的 scale 是 0.05，累加器里是 800', { size: 48 });
  const c = big(960, 510, '倍率？int8 结果？真实值？', { size: 50, color: MXU[0] });
  say('动动脑。Q 和 K 的 scale 都是 0.1，d 等于 64。', { '0.1': () => a.show() });
  say('分数的 scale 是 0.05，累加器是 800。倍率和结果各是多少？', { '0.05': () => b.show(), '倍率': () => c.show() });
  return { c };
}, () => {
  const r = [big(960, 660, '倍率 ＝ 0.1 × 0.1 ÷ 0.05 ÷ 8 ＝ 0.025', { size: 50 }), big(960, 760, 'int8 结果 ＝ 800 × 0.025 ＝ 20', { size: 50 }), big(960, 860, '真实值 ＝ 20 × 0.05 ＝ 1.0', { size: 50, color: SPM[0] })];
  say('根号 64 是 8。0.1 乘 0.1，除以 0.05，再除以 8，倍率是 0.025。', { '根号': () => r[0].show() });
  say('800 乘 0.025 是 20。20 乘 0.05，真实值就是 1.0。', { '800#1': () => r[1].show(), '真实值': () => r[2].show() });
});

// ------------------------------------------------------------------ 29
summaryScene([
  ['1×1 卷积就是矩阵乘法：像素＝token，通道＝特征', '总结。第一，1 乘 1 卷积就是矩阵乘法，不用加新指令。'],
  ['「权重」只是一个地址，可以是刚算出来的数据', '第二，权重只是一个地址，要改的是编译器的假设。'],
  ['÷√d 藏进倍率里，不花任何时间', '第三，除以根号 d，藏进倍率里，完全免费。'],
  ['(a·bᵀ)ᵀ = b·aᵀ：对调输入，转置消失', '第四，对调两个输入，转置就消失了。'],
  ['序列是宽 1 的图片：没有 halo，但循环顺序很重要', '第五，序列是宽度 1 的图片，切块时要挑对循环顺序。'],
], ['下一章：整数的非线性运算', '下一章，我们用整数来算 softmax 这些非线性运算。']);
