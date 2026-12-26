// Chapter 23: performance analysis of an LLM: two limits, the roofline, better chips, ablation.
// uses: steps/ch23_llm_performance/demo.cpp, steps/ch23_llm_performance/model_shape.cpp, steps/ch09_tiling/tiling.cpp, steps/ch23_llm_performance/images/ch23_journey.svg, tools/video/outputs/ch23_llm_performance.txt
'use strict';
window.CHAPTER = 'TinyNPU · 第 23 章 性能分析与总结';

const DIR = 'steps/ch23_llm_performance/', DEMO = DIR + 'demo.cpp', SHAPE = DIR + 'model_shape.cpp';
const OUT = 'tools/video/outputs/ch23_llm_performance.txt', RUN = '$ ./build/ch23_llm_performance';
const label = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 32, color: SOFT }, o));
const big = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 42, weight: 700 }, o));
const mono = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 36, mono: true }, o));
const term = (from, to, y, w, size) => narrow(terminal(OUT, from, to, { x: 960 - w / 2, y, width: 4000, title: RUN, size }), w);
const clearScene = () => { const s = scenes[scenes.length - 1]; elements.filter(e => e.scene === s && e !== s.fade && e.target.o > 0).forEach(e => e.hide(0.3)); };
// code() assumes letters as wide as they are high; monospace letters are narrower, so the panel can be cut to size.
function narrow(c, w) {
  const rects = c.node.querySelectorAll('rect');
  rects[0].setAttribute('width', w); rects[1].setAttribute('width', w - 16);
  return c;
}
const wide = (file, from, to, y, size, w) => narrow(code(file, from, to, 960 - w / 2, y, { size, width: 4000 }), w);
// A plain bar that can be resized later.
function strip(x, y, w, h, pal, r = 6) {
  const node = svg('rect', { x, y: y - h / 2, height: h, rx: r, fill: pal[0] });
  return new El(node, { w, o: 0 }, (n, s) => n.setAttribute('width', Math.max(0, s.w)));
}
const growTo = (e, w, d = 0.8) => e.to({ o: 1 }, 0.05).to({ w }, d);

// ------------------------------------------------------------------ 1
scene('开场', () => {
  const t1 = text(960, 360, '性能分析与总结', { size: 118, weight: 700, on: true });
  const t2 = text(960, 490, '一个大语言模型，为什么慢？该改哪里？', { size: 46, color: SOFT, on: true });
  say('大家好，这是第 23 章，进阶篇的最后一章。', { '最后一章': () => t2.pop() });
  t1.hide(); t2.hide();
  const head = big(960, 190, 'GPT-2 在我们的芯片上写字', { color: MXU[0] });
  const words = ['The', ' capital', ' of', ' France', ' is', ' …'].map((s, i) => box(360 + i * 240, 330, 220, 90, s.trim(), i < 5 ? VPU : GOLD, { size: 36, mono: true }));
  say('GPT-2 已经能在我们的芯片上写字了。', { 'GPT-2': () => { head.show(); words.forEach((w, i) => w.show(0.3, i * 0.3)); } });
  const q1 = big(960, 500, '写得多快？为什么不能更快？');
  say('那么，它写得多快？为什么不能更快呢？', { '多快': () => q1.show(), '为什么': () => q1.pop() });
  const a = box(560, 710, 560, 160, '更多乘法器？', MXU, { size: 50 }), b = box(1360, 710, 560, 160, '更快的内存？', DMA, { size: 50 });
  const money = big(960, 860, '预算只够买一样', { color: GOLD[0] });
  say('老板给你一笔预算，该买更多乘法器，还是更快的内存？这一章用数字回答。', { '预算': () => money.show(), '乘法器': () => a.show().pop(), '内存': () => b.show().pop(), '数字': () => { a.pop(); b.pop(0.3); } });
});

// ------------------------------------------------------------------ 2
scene('两个天花板', () => {
  heading('搬进来，拿来算', { on: true });
  const fridge = box(330, 330, 340, 170, '送菜', DMA, { size: 46, sub: '每小时 10 道的材料' });
  const cook = box(1590, 330, 340, 170, '厨师', MXU, { size: 46, sub: '每小时能做 100 道' });
  const belt = arrow([[510, 330], [1410, 330]], { color: DMA[0], width: 9, head: 30 });
  say('任何计算，都要做两件事：把数据搬进来，再拿来算。', { '搬进来': () => { fridge.show(); belt.to({ p: 1 }, 0.8); }, '拿来算': () => cook.show() });
  say('打个比方。一位厨师，每小时能做 100 道菜。', { '厨师': () => cook.pop() });
  const dishes = [0, 1, 2, 3, 4].map(() => box(530, 265, 60, 50, '菜', GOLD, { size: 26 }));
  say('但是送菜的人，每小时只送来 10 道菜的材料。', {
    '送菜': () => fridge.pop(), '只送来': () => dishes.forEach((d, i) => d.show(0.2, i * 0.45).to({ x: 1350 }, 2.2, i * 0.45).hide(0.2, i * 0.45 + 2.2)),
  });
  const q = big(960, 470, '要做 100 道菜，需要多久？', { color: MXU[0] });
  const l1 = label(470, 570, '做菜', { anchor: 'end', size: 36 }), l2 = label(470, 660, '送菜', { anchor: 'end', size: 36 });
  const b1 = strip(500, 570, 100, 56, MXU), b2 = strip(500, 660, 1000, 56, DMA);
  const n1 = big(620, 570, '1 小时', { anchor: 'start', size: 36 }), n2 = big(1520, 660, '10 小时', { anchor: 'start', size: 36 });
  say('做 100 道菜，炒菜只要 1 小时，送材料却要 10 小时。', { '做 100': () => q.show(), '只要': () => { l1.show(); growTo(b1, 100); n1.show(0.3, 0.5); }, '送材料': () => { l2.show(); growTo(b2, 1000, 1.6); n2.show(0.3, 1.3); } });
  const f = mono(960, 780, 'max(100 ÷ 100, 100 ÷ 10) = 10 小时', { size: 46, weight: 700 });
  say('两件事可以同时进行，所以总时间，由比较慢的那一个决定。', { '同时进行': () => f.show(), '比较慢': () => { n2.pop(); f.pop(); } });
  const note = big(960, 880, '换一个快 10 倍的厨师，还是 10 小时', { color: RED[0] });
  say('就算换一个快 10 倍的厨师，还是要 10 小时。', { '快 10 倍': () => { b1.to({ w: 10 }, 0.8); n1.to({ str: '0.1 小时', x: 530 }, 0.4); cook.pop(); }, '还是要': () => note.show() });
  clearScene();
  {
  const a = box(530, 290, 640, 200, '计算受限', MXU, { size: 64, sub: 'compute-bound' });
  const b = box(1390, 290, 640, 200, '带宽受限', DMA, { size: 64, sub: 'bandwidth-bound' });
    say('被厨师限制住，叫计算受限。被送菜限制住，叫带宽受限。带宽，就是每单位时间能搬多少数据。', { '计算受限': () => a.show().pop(), '带宽受限': () => b.show().pop(), '每单位时间': () => b.pop() });
  const chip = box(960, 640, 1500, 290, '', GRAY, { r: 24, dash: '14 10' });
  const ct = big(960, 540, '我们的大芯片（第 21 章）', { size: 36 });
  const mxu = box(560, 680, 560, 140, 'MXU  64 × 64', MXU, { size: 44, solid: true });
  const dma = box(1360, 680, 560, 140, 'DMA', DMA, { size: 44, solid: true });
  say('我们看第 21 章那颗大芯片。它的厨师，是一个 64 乘 64 的乘法器阵列。', { '大芯片': () => { chip.show(); ct.show(); }, '64 乘 64': () => mxu.show().pop() });
  const n1 = big(560, 870, '每周期 4,096 次乘加', { color: MXU[0] }), n2 = big(1360, 870, '每周期搬 64 字节', { color: DMA[0] });
  say('每个周期，能做 4096 次乘加。送菜的 DMA，每个周期能搬 64 个字节。', { '4096#1': () => n1.show().pop(), 'DMA': () => dma.show(), '64 个字节': () => n2.show().pop() });
  }
});

// ------------------------------------------------------------------ 3
scene('先手算 decode', () => {
  heading('写 1 个 token，最少要多久？', { on: true });
  const all = box(960, 270, 800, 90, 'GPT-2 的权重：1.24 亿个', MXU, { size: 38 });
  say('开跑之前先手算。写一个 token，GPT-2 的 1.24 亿个权重，差不多每个都要用一次。', { '1.24': () => all.show().pop() });
  const hx = [240, 610, 1070, 1530];
  const head = ['', '工作量', '芯片每周期', '最少要'].map((s, i) => label(hx[i], 390, s, { size: 34, weight: 600 }));
  const line = new El(svg('line', { x1: 140, x2: 1780, y1: 425, y2: 425, stroke: LINE, 'stroke-width': 3 }), { o: 0 });
  const r1 = [big(hx[0], 500, '计算', { color: MXU[0] }), big(hx[1], 500, '1.28 亿次乘加'), big(hx[2], 500, '÷ 4,096'), big(hx[3], 500, '约 3 万周期', { color: MXU[0] })];
  const r2 = [big(hx[0], 620, '搬运', { color: DMA[0] }), big(hx[1], 620, '1.31 亿字节'), big(hx[2], 620, '÷ 64'), big(hx[3], 620, '约 205 万周期', { color: DMA[0] })];
  say('计算这边，大约是 1.28 亿次乘加。除以每周期的 4096，只要 3 万个周期左右。', { '计算这边': () => { showAll(head, 0); line.show(); r1[0].show(); }, '1.28': () => r1[1].show(), '4096#1': () => r1[2].show(), '3 万': () => r1[3].show().pop() });
  say('搬运这边，权重加上 KV cache，大约是 1.31 亿个字节。', { '搬运这边': () => r2[0].show(), '1.31': () => r2[1].show().pop() });
  say('除以每周期的 64，要大约 205 万个周期。', { '64#1': () => r2[2].show(), '205#1': () => r2[3].show().pop() });
  const b1 = strip(360, 760, 18, 44, MXU), b2 = strip(360, 830, 1180, 44, DMA);
  const t1 = big(335, 760, '计算', { size: 36, color: MXU[0], anchor: 'end' }), t2 = big(335, 830, '搬运', { size: 36, color: DMA[0], anchor: 'end' });
  const x = big(960, 920, '搬运比计算慢大约 65 倍！', { color: RED[0], size: 48 });
  say('搬运比计算慢了大约 65 倍！还没执行，就知道 decode 一定是带宽受限。', { '搬运': () => { t1.show(); t2.show(); growTo(b1, 18, 0.3); growTo(b2, 1180, 1.1); }, '65#1': () => x.show().pop(), '带宽受限': () => r2[3].pop() });
});

// ------------------------------------------------------------------ 4
scene('不用下载权重', () => {
  heading('时间只和形状有关', { on: true });
  const g1 = box(520, 270, 520, 110, '矩阵 768 × 768', GOLD, { size: 40, sub: '里面是真的权重' });
  const g2 = box(1400, 270, 520, 110, '矩阵 768 × 768', GRAY, { size: 40, sub: '里面是随便的数字' });
  const eq = big(960, 270, '一样快', { color: SPM[0] });
  say('手算完了，再做实验。要先下载五百多兆的权重吗？', { '实验': () => g1.show(), '五百多兆': () => g1.pop() });
  say('不需要。程序花多少时间，只和形状有关，和权重里的数值无关。', { '形状': () => g1.pop(), '数值无关': () => { g2.show(); eq.show().pop(); } });
  [g1, g2, eq].forEach(e => e.hide());
  const c = wide(SHAPE, '// Any numbers will do', 'return t;', 290, 30, 1720);
  say('所以代码里有一个函数，名字就叫 nonsense，意思是胡说八道。它用随机的数字，把权重填满。', { '函数': () => c.show(), '胡说八道': () => c.focus('static Tensor nonsense'), '随机': () => c.focus('for (float&', 'v = static_cast') });
  c.hide();
  const c2 = wide(SHAPE, 'Graph graph_for_timing(Graph g) {', 'return quantize_graph(g, ranges);', 290, 27, 1780);
  say('量化的范围也全部填 1。量出来的周期数，和第 22 章用真权重时完全相同。', { '量化': () => c2.show(), '全部填 1': () => c2.focus('for (int id = 0', 'std::vector<float>(static_cast'), '完全相同': () => c2.focus('return quantize_graph') });
});

// ------------------------------------------------------------------ 5
scene('量出来看看', () => {
  const c = term('== 2.', 'at 1 GHz', 110, 1800, 28);
  say('看实际结果。prefill 一次读 64 个 token，花了 256 万个周期。', { '实际': () => { c.show(); c.reveal('== 2.', 'tokens     cycles', 0.2); }, 'prefill': () => { c.reveal('^  prefill'); c.focus('^  prefill'); }, '256#1': () => c.focus('^  prefill') });
  say('decode 只写 1 个 token，也花了 217 万个周期。', { 'decode': () => { c.reveal('^  decode'); c.focus('^  decode'); } });
  const a = box(560, 560, 640, 150, '读 64 个 token', VPU, { size: 46, sub: '2,562,960 周期' });
  const b = box(1360, 560, 640, 150, '写 1 个 token', GOLD, { size: 46, sub: '2,168,337 周期' });
  const s = big(960, 690, '时间差不多！因为都要把全部权重搬进来一次', { color: RED[0] });
  say('读 64 个和写 1 个，时间居然差不多！因为两件事都要把全部权重搬进来一次。', { '读 64': () => a.show(), '写 1': () => b.show(), '全部权重': () => s.show() });
  const low = big(960, 810, '手算下限 205 万，实际 217 万：只差 6%', { color: SPM[0], size: 46 });
  say('再对一下手算：下限是 205 万，实际是 217 万，只差 6%。', { '205#1': () => { low.show(); c.focus('^  decode'); }, '6%': () => low.pop() });
});

// ------------------------------------------------------------------ 6
scene('谁在忙，谁在等', () => {
  heading('三个引擎的忙碌程度', { on: true });
  const names = ['DMA', 'MXU', 'VPU'], pals = [DMA, MXU, VPU];
  const data = { prefill: [75.8, 55.1, 16.2], decode: [99.2, 7.6, 0.4] };
  const rows = (key, title, y0) => {
    const t = big(110, y0 - 70, title, { anchor: 'start', size: 40 });
    const list = names.map((n, i) => {
      const y = y0 + i * 80, l = label(280, y, n, { size: 36, weight: 700, color: pals[i][0], anchor: 'end' });
      const back = box(960, y, 1300, 54, '', GRAY, { r: 6, sw: 1 });
      const v = data[key][i], bar1 = strip(310, y, 0, 54, pals[i]);
      const num = number(1760, y, 0, { size: 36, color: INK, anchor: 'middle', format: x => x.toFixed(1) + '%' });
      return { l, back, bar1, num, v };
    });
    return { t, list, show: () => { t.show(); list.forEach(r => { r.l.show(); r.back.show(); }); }, grow: i => () => { const r = list[i]; growTo(r.bar1, 1300 * r.v / 100, 1); r.num.show(0.2).to({ value: r.v }, 1); } };
  };
  const p = rows('prefill', 'prefill：读 64 个 token', 300), d = rows('decode', 'decode：写 1 个 token', 660);
  say('再看引擎。prefill 里，DMA 忙了 76%，MXU 忙了 55%，两边都在干活。', { 'prefill': () => p.show(), 'DMA': p.grow(0), 'MXU': p.grow(1), '两边': p.grow(2) });
  say('再看 decode。DMA 有 99% 的时间在工作。', { 'decode': () => d.show(), '99%': d.grow(0) });
  say('而 4096 个乘法器只忙了 7.6%，大部分时间在发呆。', { '4096#1': () => d.list[1].l.pop(), '7.6%': () => { d.grow(1)(); d.grow(2)(); }, '发呆': () => d.list[1].num.pop() });
  const v = big(960, 920, 'decode：瓶颈是搬运，不是计算', { color: RED[0], size: 46 });
  say('所以结论很清楚：decode 的瓶颈是搬运，不是计算。', { '瓶颈': () => v.show().pop() });
});

// ------------------------------------------------------------------ 7
scene('每秒几个 token？', () => {
  heading('假设时钟是 1 GHz', { on: true });
  const h = big(960, 260, '1 GHz = 每秒 10 亿个周期', { size: 44 });
  say('想换算成秒，先要假设芯片一秒钟能跑 10 亿个周期。', { '10 亿': () => h.show() });
  const r = mono(960, 420, '读：64 × 10 亿 ÷ 2,562,960', { size: 44 });
  const rn = number(960, 520, 0, { size: 90, color: VPU[0], format: v => '每秒 ' + Math.round(v).toLocaleString('en-US') + ' 个 token' });
  say('读的速度，是 64 乘 10 亿，除以周期数，每秒大约 24971 个 token。', { '读的速度': () => r.show(), '24971#1': () => rn.show(0.2).to({ value: 24971 }, 1.2) });
  const w = mono(960, 670, '写：10 亿 ÷ 2,168,337', { size: 44 });
  const wn = number(960, 770, 0, { size: 90, color: GOLD[0], format: v => '每秒 ' + Math.round(v) + ' 个 token' });
  say('写的速度，是 10 亿除以 2168337，每秒只有大约 461 个。', { '写的速度': () => w.show(), '461#1': () => wn.show(0.2).to({ value: 461 }, 1) });
  const warn = big(960, 900, '依照假设换算，不是真实芯片的速度！', { color: RED[0], size: 46 });
  say('注意，这是按假设换算的数字，不是真实芯片的速度。写进简历的时候，一定要说清楚。', { '注意': () => warn.show(), '一定要': () => warn.pop() });
});

// ------------------------------------------------------------------ 8
scene('计算密度', () => {
  heading('搬 1 个字节，能做几次乘加？', { on: true });
  const dram = box(300, 420, 320, 280, '', DRAM, { on: true }), dt = big(300, 310, 'DRAM', { color: DRAM[0], on: true });
  const chip = box(1330, 430, 960, 400, '', GRAY, { dash: '14 10', on: true }), ct = big(885, 268, '芯片', { color: SOFT, on: true, anchor: 'start', size: 34 });
  const w = box(300, 440, 120, 90, '权重', MXU, { size: 34, solid: true });
  const cnt = number(1700, 270, 0, { size: 70, color: MXU[0], format: v => '用了 ' + Math.round(v) + ' 次', anchor: 'end' });
  say('prefill 为什么划算？关键是搬一个字节进来，能用它算几次。', { '搬一个字节': () => w.show().pop() });
  const one = box(1022, 475, 90, 90, '1', GOLD, { size: 34 });
  say('一次只处理 1 个 token：权重千辛万苦搬进来，只用 1 次。', { '1 个 token': () => one.show(), '搬进来': () => w.to({ x: 1022, y: 368 }, 1), '只用 1 次': () => { one.pop(); cnt.show(0.2).to({ value: 1 }, 0.3); } });
  const many = Array.from({ length: 64 }, (_, i) => box(1000 + (i % 16) * 44, 462 + Math.floor(i / 16) * 44, 36, 36, '', GOLD, { r: 6, sw: 2 }));
  say('一次处理 64 个 token：同一个权重，可以连着用 64 次。', { '64 个 token': () => { one.hide(); many.forEach((m, i) => m.show(0.2, i * 0.015)); }, '同一个权重': () => { w.pop(); many.forEach((m, i) => paint(m, MXU, 0.1).to({ fill: MXU[0] }, 0.15, i * 0.025)); cnt.to({ value: 64 }, 1.7); } });
  const def = big(960, 700, '计算密度 = 乘加次数 ÷ 搬运字节数', { size: 46 });
  say('每搬 1 个字节，能做几次乘加，这个比例，叫做计算密度。', { '比例': () => def.show(), '计算密度': () => def.pop() });
  const a = box(560, 830, 640, 110, '1 个 token：密度约 1.0', GRAY, { size: 36 }), b = box(1360, 830, 640, 110, '64 个 token：密度约 51', SPM, { size: 36 });
  const why = label(960, 930, '没有到 64：还要搬 KV cache 和中间结果', { size: 32 });
  say('一次 1 个 token，密度差不多等于 1。换成 64 个，密度是 51 左右，因为还要搬 cache 和中间结果。', { '等于 1': () => a.show(), '51#1': () => b.show(), '还要搬': () => why.show() });
});

// ------------------------------------------------------------------ 9
scene('速度的上限', () => {
  const f = box(960, 220, 1100, 130, '速度上限 = min(4096, 密度 × 64)', MXU, { size: 50, mono: true });
  const a = box(480, 420, 620, 120, '搬运允许：密度 × 64', DMA, { size: 38 }), b = box(1440, 420, 620, 120, '计算允许：4096', MXU, { size: 38 });
  say('速度的上限有两个：搬运允许的，是密度乘以带宽 64。计算允许的速度，最多 4096。取比较小的那个。', { '速度的上限': () => f.show(), '搬运允许': () => a.show(), '计算允许': () => b.show(), '取比较小': () => f.pop() });
  const rows = [['密度 1', 'min(4096, 64)', '64', DMA], ['密度 100', 'min(4096, 6400)', '4096', MXU], ['密度 64', 'min(4096, 4096)', '4096', SPM]].map(([d, m, r, p], i) => {
    const y = 590 + i * 110;
    return [big(400, y, d), mono(960, y, m, { size: 42 }), box(1520, y, 280, 80, r, p, { size: 46, solid: true })];
  });
  say('手算一下。密度是 1，上限是 64，每周期只能做 64 次乘加。', { '密度是 1': () => { rows[0][0].show(); rows[0][1].show(); }, '上限是 64': () => rows[0][2].show().pop() });
  say('密度是 100，搬运允许 6400，超过了 4096，所以上限是 4096。', { '密度是 100': () => rows[1][0].show(), '6400#1': () => rows[1][1].show(), '所以上限': () => rows[1][2].show().pop() });
  say('两者刚好相等的地方，密度是 4096 除以 64，也就是 64。这是一个转角。', { '相等': () => { rows[2][0].show(); rows[2][1].show(); }, '转角': () => rows[2][2].show().pop() });
});

// ------------------------------------------------------------------ 10
scene('画出屋顶线', () => {
  const X = d => 260 + Math.log2(d / 0.5) / 9 * 1100, Y = v => 850 - Math.log2(v / 32) / 8 * 660;
  const axes = group(() => {
    svg('line', { x1: 260, x2: 1380, y1: 850, y2: 850, stroke: SOFT, 'stroke-width': 4 });
    svg('line', { x1: 260, x2: 260, y1: 850, y2: 180, stroke: SOFT, 'stroke-width': 4 });
  });
  const xt = [1, 4, 16, 64, 256].map(d => label(X(d), 882, d, { size: 30 })), yt = [64, 256, 1024, 4096].map(v => label(240, Y(v), v.toLocaleString('en-US'), { size: 30, anchor: 'end' }));
  const xl = label(810, 934, '密度：每搬 1 个字节，做几次乘加', { size: 34 }), yl = label(130, 140, '每周期乘加次数', { size: 34, anchor: 'start' });
  say('把这个公式画成图。横轴是密度，纵轴是每周期做几次乘加。两个轴每一格都是 4 倍。', { '画成图': () => axes.show(), '横轴': () => { showAll(xt); xl.show(); }, '纵轴': () => { showAll(yt); yl.show(); }, '4 倍': () => xt.forEach((t, i) => t.pop(i * 0.1)) });
  const slope = arrow([[X(0.5), Y(32)], [X(64), Y(4096)]], { color: DMA[0], width: 9, head: 2 });
  const flat = arrow([[X(64), Y(4096)], [X(256) + 30, Y(4096)]], { color: MXU[0], width: 9, head: 2 });
  const sl = big(520, 390, '斜坡：被搬运限制', { size: 40, color: DMA[0] }), fl = big(1350, 180, '平顶：被计算限制', { size: 40, color: MXU[0], anchor: 'end' });
  say('左边是一个斜坡：密度越高，能做得越多。这一段被搬运限制。', { '斜坡': () => slope.to({ p: 1 }, 1.4), '搬运限制': () => sl.show() });
  say('右边是平的，被计算限制。整个形状像屋顶，所以叫屋顶线。', { '右边': () => flat.to({ p: 1 }, 0.8), '计算限制': () => fl.show(), '屋顶线': () => { sl.pop(); fl.pop(); } });
  const pts = [[1.0, 58, 62, 1, -20, -46, 'start'], [3.9, 226, 247, 4, 24, 22, 'start'], [14.8, 785, 949, 16, 24, 22, 'start'], [51.3, 2082, 3283, 64, 0, 52, 'middle'], [100.7, 2917, 4096, 256, 26, 16, 'start']];
  const dots = pts.map(([d, v, , n, dx, dy, anchor]) => [box(X(d), Y(v), 30, 30, '', SPM, { solid: true, r: 15 }), text(X(d) + (n === 1 ? 20 : dx), Y(v) + (n === 1 ? 4 : dy), n + ' 个', { size: 32, weight: 700, anchor })]);
  const head = ['token', '密度', '上限', '量到'].map((s, i) => label([1465, 1590, 1710, 1820][i], 300, s, { size: 34, weight: 600 }));
  const tab = pts.map(([d, v, lim, n], r) => [n, d.toFixed(1), lim, v].map((s, i) => text([1465, 1590, 1710, 1820][i], 380 + r * 75, s.toLocaleString('en-US'), { size: 36, weight: i === 3 ? 700 : 400, color: i === 3 ? SPM[0] : INK })));
  const dot = i => () => { dots[i][0].show().pop(); dots[i][1].show(); showAll(tab[i], 0.08); };
  say('现在把实际量到的点放上去。一次 1 个 token，上限是 62，量到 58。', { '实际量到': () => showAll(head, 0), '1 个 token': () => { tab[0][0].show(); tab[0][1].show(); dots[0][1].show(); }, '62#1': () => tab[0][2].show(), '58#1': () => { dots[0][0].show().pop(); tab[0][3].show(); } });
  say('4 个和 16 个 token，沿着斜坡往上爬，量到 226 和 785。', { '4 个': dot(1), '16 个': dot(2) });
  say('64 个 token，上限 3283，量到 2082。', { '64 个': dot(3), '2082#1': () => dots[3][0].pop() });
  const note = label(1650, 800, '这张表里没有算输出层', { size: 32 });
  say('256 个 token，已经到了平顶下面，量到 2917。', { '256#1': dot(4), '已经': () => note.show(), '平顶': () => flat.to({ o: 0.3 }, 0.3).to({ o: 1 }, 0.3, 0.4) });
});

// ------------------------------------------------------------------ 11
scene('这张图怎么读', () => {
  heading('看点在哪里', { on: true });
  const rows = [['点在斜坡上', '减少搬运，或者提高密度', DMA], ['点在平顶下', '要更多乘法器', MXU], ['点离屋顶很远', '编译器还有进步空间', RED]].map(([a, b, p], i) => {
    const y = 270 + i * 140;
    return [box(520, y, 520, 100, a, p, { size: 40 }), arrow([[800, y], [930, y]], { color: p[0] }), big(970, y, b, { anchor: 'start' })];
  });
  say('点落在斜坡上，说明被带宽限制，要减少搬运，或者提高密度。', { '斜坡上': () => rows[0][0].show(), '减少搬运': () => { rows[0][1].to({ p: 1 }, 0.4); rows[0][2].show(); } });
  say('点在平顶下面，说明被计算限制，要更多乘法器。', { '平顶下面': () => rows[1][0].show(), '要更多': () => { rows[1][1].to({ p: 1 }, 0.4); rows[1][2].show(); } });
  say('点离屋顶很远，说明编译器还有进步空间，比如切块不好，或者引擎在互相等待。', { '很远': () => rows[2][0].show(), '进步空间': () => { rows[2][1].to({ p: 1 }, 0.4); rows[2][2].show(); } });
  const cmp = (y, name, got, lim, pct) => {
    const l = big(330, y, name, { size: 34, anchor: 'end' }), back = box(360 + 500, y, 1000, 50, '', GRAY, { r: 6, sw: 2 }), s = strip(360, y, 0, 50, SPM), n = big(1390, y, `${got} ÷ ${lim} = ${pct}%`, { size: 34, anchor: 'start' });
    return () => { l.show(); back.show(); growTo(s, 1000 * pct / 100, 1); n.show(0.3, 0.6); };
  };
  const a = cmp(720, '1 个 token', 58, 62, 94), b = cmp(820, '64 个 token', 2082, 3283, 63);
  say('1 个 token 的点，几乎贴着屋顶，达到了 94%。编译器已经做得很好，剩下的是硬件和算法的问题。', { '贴着': a, '剩下': () => rows[0][2].pop() });
  say('64 个 token 只有 63%。它刚好在转角附近，搬运和计算都很忙，容易互相等待。', { '63%': b, '转角': () => { rows[2][0].pop(); rows[2][2].pop(); } });
});

// ------------------------------------------------------------------ 12
scene('该买什么芯片？', () => {
  heading('改 HwConfig，重新编译，再量一次', { on: true });
  const c = wide(DEMO, 'HwConfig hw = best.hw;', 'chip("4x the scratchpad", hw);', 210, 31, 1100);
  say('回到预算问题。在模拟器上试芯片，改个数字就行。', { '模拟器': () => c.show() });
  say('第一种改法，把阵列改成 128 乘 128，乘法器变成 4 倍。', { '128 乘 128': () => c.focus('hw.mxu_rows = hw.mxu_cols = 128;', 'chip("4x the multipliers"') });
  say('另外几种，是带宽 2 倍、4 倍，还有 SPM 4 倍。', { '带宽': () => c.focus('hw.dram_bytes_per_cycle *= 2;', 'chip("4x the DRAM bandwidth"'), 'SPM': () => c.focus('hw.spm_bytes *= 4;', 'chip("4x the scratchpad"') });
  clearScene();
  {
  heading('decode 快了多少倍？', { y: 150 }).show(0.4, 0.3);
  const rows = [['4 倍乘法器', 1.01, MXU], ['2 倍带宽', 1.85, DMA], ['4 倍带宽', 3.12, DMA]].map(([n, v, p], i) => {
    const y = 280 + i * 130, l = big(460, y, n, { anchor: 'end' }), s = strip(490, y, 0, 76, p), num = number(520, y, 1, { size: 46, anchor: 'start', format: x => x.toFixed(2) + ' 倍' });
    return () => { l.show(); growTo(s, v * 330, 1); num.show(0.2).to({ value: v, x: 510 + v * 330 }, 1); };
  });
  const base = new El(svg('line', { x1: 820, x2: 820, y1: 220, y2: 600, stroke: RED[0], 'stroke-width': 4, 'stroke-dasharray': '12 10' }), { o: 0 }), bl = label(820, 630, '原来 = 1.00', { size: 28, color: RED[0] });
    say('先看 decode。乘法器变成 4 倍，只快了 1.01 倍，钱几乎全浪费了。', { 'decode': () => { base.show(); bl.show(); }, '乘法器': rows[0] });
  say('带宽变成 2 倍，快了 1.85 倍。变成 4 倍，快 3.12 倍。', { '带宽变成': rows[1], '变成 4 倍': rows[2] });
  const hbm = box(960, 760, 1300, 110, 'AI 芯片为什么用又贵又难做的 HBM 内存？为了带宽', DMA, { size: 40 });
  say('所以 AI 芯片，才要用又贵又难做的 HBM 内存。它买的就是带宽。', { 'HBM': () => hbm.show(), '带宽': () => hbm.pop() });
  const pre = big(960, 900, 'prefill：4 倍乘法器 1.24 倍，2 倍带宽 1.20 倍', { size: 38, color: VPU[0] });
  say('prefill 就不一样了。4 倍乘法器快 1.24 倍，2 倍带宽快 1.20 倍，两边都有用。', { '1.24': () => pre.show(), '两边': () => pre.pop() });
  }
});

// ------------------------------------------------------------------ 13
scene('SPM 变大，反而变慢？', () => {
  heading('4 倍 SPM：prefill 反而变慢', { on: true });
  const small = box(520, 300, 300, 130, 'SPM', SPM, { size: 40, sub: '1 MB' }), bigger = box(1330, 300, 640, 190, 'SPM', SPM, { size: 48, sub: '4 MB' });
  const c1 = big(520, 470, '2,562,960 周期'), c2 = big(1330, 470, '2,823,565 周期', { color: RED[0] });
  say('等一下，有一个奇怪的结果。SPM 变成 4 倍，prefill 居然变慢了。', { 'SPM': () => { small.show(); bigger.show(0.5, 0.4); }, '变慢': () => { c1.show(); c2.show().pop(); } });
  const why = big(960, 660, '所以问题出在编译器', { size: 48, color: MXU[0] });
  const v = big(960, 550, '速度只剩原来的 0.91 倍', { color: RED[0] });
  say('速度只剩原来的 0.91 倍。原来的切法明明还放得下，所以问题出在编译器。', { '0.91': () => v.show(), '放得下': () => bigger.pop(), '编译器': () => why.show().pop() });
  [small, bigger, c1, c2, v, why].forEach(e => e.hide());
  const c = wide('steps/ch09_tiling/tiling.cpp', 'int64_t sum = work[DMA]', 'return plan;', 230, 28, 1800);
  say('第 09 章的切块搜索，用一个简单的公式来估计时间，而且每次只看一组运算。', { '简单的公式': () => { c.show(); c.focus('int64_t sum', 'int64_t longest'); }, '估计时间': () => c.focus('// Overlapped', 'double_buffer ?') });
  say('空间变大以后，它挑中了一个估计起来好看，实际上更差的切法。', { '估计起来': () => c.focus('plan.estimated_cycles'), '更差': () => c.focus('return plan;') });
  const h = box(960, 700, 1400, 110, '启发式方法：凭经验做决定，快，但不保证最好', GOLD, { size: 40 });
  say('这叫启发式，就像看地图挑近路：看着最近，走起来可能堵车。', { '启发式': () => h.show() });
  const fix = big(960, 850, '一个改法：多准备几种切法，用模拟器量过再选', { color: SPM[0], size: 38 });
  say('真实的编译器也有同样的烦恼。一个改法是，多准备几种切法，实际量过再选。', { '多准备': () => fix.show() });
});

// ------------------------------------------------------------------ 14
scene('消融实验', () => {
  heading('读 64 个 token，再写 64 个 token', { on: true });
  const ex = big(960, 225, '消融实验：一次加一个优化，看它贡献多少', { size: 36, color: SOFT });
  say('接下来做消融实验：一次加一个优化，看每个贡献多少。', { '消融实验': () => ex.show() });
  const t = table(110, 280, [560, 230, 230, 270, 160, 250], [
    ['优化（逐个累加）', 'prefill', 'decode', '总周期', '快了', '缓冲区'],
    ['什么都没有', '—', '10.03 M', '641.9 M', '1.0 倍', '52.3 MB'],
    ['+ KV cache', '3.56 M', '2.30 M', '150.9 M', '4.3 倍', '13.1 MB'],
    ['+ 融合', '3.39 M', '2.29 M', '149.9 M', '4.3 倍', '7.7 MB'],
    ['+ 内存规划', '3.39 M', '2.29 M', '149.9 M', '4.3 倍', '0.3 MB'],
    ['+ 引擎并行', '3.36 M', '2.28 M', '149.1 M', '4.3 倍', '0.3 MB'],
    ['+ 双缓冲、调度', '2.56 M', '2.17 M', '141.3 M', '4.5 倍', '0.3 MB'],
  ], { size: 34, h: 78, align: ['', 'end', 'end', 'end', 'end', 'end'] });
  say('起点是什么都没有：没有 KV cache，每写一个字，都把 256 个位置重新读一遍。', { '起点': () => { t.lines[0].show(); t.lines[1].show(); }, '256#1': () => t.mark(1)() });
  say('它每写一个 token，要 1003 万周期，一共 6.4 亿。表里的 M 是百万。', { '1003#1': () => t.mark(1)(), '表里': () => t.lines[1].pop() });
  say('加上第 20 章的 KV cache，总周期降到 1.5 亿，快了 4.3 倍。这是贡献最大的一项。', { 'KV cache': () => { t.on(2)(); t.mark(2)(); } });
  say('加上融合，缓冲区从 13.1 降到 7.7 MB，速度几乎没变。', { '融合': () => { t.on(3)(); t.mark(3)(); } });
  say('加上内存规划，缓冲区只剩 0.3 MB。它省的是内存，不是时间。', { '内存规划': () => { t.on(4)(); t.mark(4)(); } });
  say('引擎并行，省了一点点。再加上双缓冲和调度，总周期到了 1.41 亿，一共快了 4.5 倍。', { '引擎并行': () => { t.on(5)(); t.mark(5)(); }, '双缓冲': () => { t.on(6)(); t.mark(6)(); } });
});

// ------------------------------------------------------------------ 15
scene('为什么调度救不了 decode', () => {
  heading('融合、双缓冲、调度，一共省了多少？', { on: true });
  const mk = (y, name, a, b, pct, p) => {
    const n = big(130, y - 50, name, { anchor: 'start', size: 38 });
    const s1 = strip(130, y + 10, 0, 46, GRAY), t1 = label(150 + a * 300, y + 10, a.toFixed(2) + ' M', { anchor: 'start', size: 32 });
    const s2 = strip(130, y + 68, 0, 46, p), t2 = big(150 + b * 300, y + 68, b.toFixed(2) + ' M', { anchor: 'start', size: 32 });
    const pc = big(1650, y + 40, '少 ' + pct + '%', { size: 64, color: p[0] });
    return { before: () => { n.show(); growTo(s1, a * 300); t1.show(0.3, 0.6); }, after: () => { growTo(s2, b * 300); t2.show(0.3, 0.6); pc.show(0.3, 0.8).pop(1.1); } };
  };
  const p = mk(280, 'prefill（加 KV cache 之后 → 全部打开）', 3.56, 2.56, 28, VPU), d = mk(510, 'decode', 2.30, 2.17, 6, GOLD);
  say('只看编译器的优化。prefill 从 356 万降到 256 万，少了 28%。', { '356#1': p.before, '256#1': p.after });
  say('可是 decode，从 230 万降到 217 万，只少了 6%。', { '230#1': d.before, '217#1': d.after });
  const why = box(960, 700, 1400, 100, 'decode 的时间都在搬权重，调度再好，权重也不会变少', RED, { size: 40 });
  say('因为 decode 的时间都在搬权重，调度再好，权重也不会变少。', { '搬权重': () => why.show(), '变少': () => why.pop() });
  const a = box(560, 850, 720, 110, '第 14 章 CNN：快 2.14 倍', SPM, { size: 38 }), b = box(1360, 850, 720, 110, '第 14 章 MLP：快 1.01 倍', GRAY, { size: 38 });
    say('它就像第 14 章那个几乎快不了的 MLP。要先找出瓶颈，再选优化。', { '第 14 章': () => a.show(), 'MLP': () => b.show(), '先找出瓶颈': () => { why.to({ label: '先找出瓶颈，再选优化', fill: SPM[1], stroke: SPM[0] }, 0.3).pop(); } });
});

// ------------------------------------------------------------------ 16
scene('办法一：权重变小', () => {
  heading('瓶颈是搬权重：两条路', { on: true });
  const note = label(960, 220, '下面是用公式算的，没有模拟', { size: 32, color: RED[0] });
  say('要更快，有两条路。下面的数字是用公式算的，没有经过模拟。', { '两条路': () => note.show(), '公式': () => note.pop() });
  const W = 8;
  const bars = y => [strip(200, y, 0, 80, MXU), strip(200 + 126.6 * W + 6, y, 0, 80, GOLD)];
  const l0 = label(200, 320, '现在写 1 个 token：权重 126.6 MB + cache 4.7 MB', { anchor: 'start', size: 34, color: INK });
  const [w0, k0] = bars(400), r0 = big(1700, 400, '487 / 秒', { size: 48 });
  say('现在写一个 token，要搬 126.6 MB 的权重，和 4.7 MB 的 cache。', { '126.6': () => { l0.show(); growTo(w0, 126.6 * W, 1); }, '4.7': () => growTo(k0, 4.7 * W, 0.4) });
  const f = mono(960, 500, '131.3 MB ÷ (64 字节 × 10 亿/秒) ≈ 2.05 毫秒', { size: 34 });
  say('按每周期 64 个字节来算，大约 2 毫秒一个，也就是每秒 487 个。', { '64#1': () => f.show(), '487#1': () => r0.show().pop() });
  f.hide();
  const l1 = label(200, 560, '第一条路：权重只用 4 位（权重减半：63.3 MB）', { anchor: 'start', size: 34, color: INK });
  const [w1, k1] = bars(640), r1 = big(1700, 640, '941 / 秒', { size: 48, color: SPM[0] });
  say('第一条路，让权重变小。int8 换成 4 位，权重减半，变成 63.3 MB。', { '第一条路': () => { l1.show(); growTo(w1, 126.6 * W, 0.4); growTo(k1, 4.7 * W, 0.4); }, '减半': () => { w1.to({ w: 63.3 * W }, 1); k1.to({ x: -63.3 * W }, 1); }, '63.3': () => l1.pop() });
  const c = box(960, 830, 1400, 110, '4 位量化：主要不是为了省空间，而是省带宽', GOLD, { size: 40 });
  say('速度变成每秒 941 个，快了将近一倍。所以大家热衷 4 位量化。', { '941#1': () => r1.show().pop(), '所以': () => c.show() });
});

// ------------------------------------------------------------------ 17
scene('办法二：批处理', () => {
  heading('第二条路：一份权重，给更多人用', { on: true });
  const w = box(960, 290, 1000, 120, '权重 126.6 MB：只搬 1 次', MXU, { size: 40, solid: true });
  say('第二条路：搬一次权重，给更多人用。', { '搬一次': () => w.show() });
  const users = Array.from({ length: 8 }, (_, i) => box(225 + i * 210, 540, 170, 110, '用户 ' + (i + 1), VPU, { size: 32 }));
  const links = users.map((_, i) => arrow([[960, 355], [225 + i * 210, 478]], { color: MXU[0], width: 4, head: 16 }));
  say('同时服务 8 个用户。权重只搬一次，大家一起用。', { '8 个用户': () => users.forEach((u, i) => u.show(0.3, i * 0.08)), '一起用': () => links.forEach((l, i) => l.to({ p: 1 }, 0.5, i * 0.05)) });
  const cache = users.map((_, i) => box(225 + i * 210, 660, 170, 70, '4.7 MB', GOLD, { size: 28 }));
  const sum = label(960, 750, '只有 cache 要搬 8 份：8 × 4.7 = 37.7 MB', { size: 36, color: INK });
  say('只有 cache，每个人要搬自己的一份，8 份一共 37.7 MB。', { 'cache': () => cache.forEach((c, i) => c.show(0.3, i * 0.08)), '37.7': () => sum.show() });
  const r = big(960, 840, '8 个人加起来：每秒 3115 个 token', { color: SPM[0], size: 52 });
  say('总共每秒 3115 个，是原来的 6 倍多，每个人只慢一些。这叫批处理。', { '3115#1': () => r.show().pop(), '批处理': () => w.pop() });
});

// ------------------------------------------------------------------ 18
scene('推测解码与快速估算', () => {
  heading('推测解码（speculative decoding）', { on: true });
  const s = box(380, 280, 440, 130, '小模型', SPM, { size: 42, sub: '先猜 4 个 token' }), b = box(1500, 280, 440, 130, '大模型', MXU, { size: 42, sub: '一次检查 4 个' });
  const g = [0, 1, 2, 3].map(i => box(660 + i * 90, 280, 70, 70, '?', GOLD, { size: 36 }));
  say('真实的系统还有一招，叫推测解码。先让小模型猜 4 个 token，再让大模型一次检查。', { '小模型': () => { s.show(); g.forEach((x, i) => x.show(0.3, 0.3 + i * 0.2)); }, '大模型': () => { b.show(); g.forEach((x, i) => x.to({ x: 930 + i * 90 }, 0.8, i * 0.1)); } });
  const l1 = big(440, 430, '写 1 个', { anchor: 'end', size: 34 }), l2 = big(440, 510, '读 4 个', { anchor: 'end', size: 34 });
  const b1 = strip(470, 430, 0, 56, GOLD), b2 = strip(470, 510, 0, 56, VPU);
  const n1 = label(1420, 430, '144 万周期', { anchor: 'start', color: INK }), n2 = label(1445, 510, '148 万周期', { anchor: 'start', color: INK });
  const no = label(960, 578, '这里没有算输出层，所以比 217 万少', { size: 32 });
  say('回头看屋顶线的数据，那里没算输出层：读 4 个 token 和写 1 个，时间几乎一样。猜对了，就赚到了。', { '没算': () => no.show(), '读 4 个': () => { l1.show(); l2.show(); growTo(b1, 900, 1); growTo(b2, 921, 1); n1.show(0.3, 0.7); n2.show(0.3, 0.7); }, '赚到': () => g.forEach((x, i) => paint(x, SPM).pop(i * 0.1)) });
  const f = box(960, 660, 1500, 100, 'decode 每秒 token 数上限 ≈ 内存带宽 ÷ 模型大小', DMA, { size: 42 });
  say('最后送你一个很好用的估算。decode 的速度上限，约等于内存带宽，除以模型大小。', { '估算': () => f.show(), '除以': () => f.pop() });
  const ex = mono(960, 790, '700 亿参数，int8 → 70 GB', { size: 40 }), ex2 = mono(960, 870, '3,350 GB/s ÷ 70 GB ≈ 每秒 48 个 token', { size: 40, weight: 700 });
  say('比如 700 亿参数的模型，用 int8 存，是 70 GB。', { '700 亿': () => ex.show() });
  say('内存带宽每秒 3350 GB 的话，单个用户最多大约每秒 48 个。', { '3350#1': () => ex2.show(), '48#1': () => ex2.pop() });
});

// ------------------------------------------------------------------ 19
scene('和真实系统比一比', () => {
  heading('TinyNPU 和真实的系统', { on: true });
  const t = table(160, 210, [300, 500, 800], [
    ['', 'TinyNPU', '真实的系统'],
    ['KV cache', '固定长度', '分页管理，可以共用相同的开头'],
    ['形状', '编译时固定', '支持动态形状'],
    ['批处理', '一次一个人', '连续批处理，随时加入新用户'],
    ['量化', 'int8', 'int8、FP8、4 位权重等'],
    ['硬件', '自己的模拟器', '真实的 GPU 与 NPU，多张卡分工'],
  ], { size: 34, h: 74 });
  say('和真实的系统比，计算图和融合大家都有。他们的 KV cache 分页管理，形状可以动态变化。', { '计算图': () => t.lines[0].show(), 'KV cache': () => { t.on(1)(); t.mark(1)(); }, '形状': () => { t.on(2)(); t.mark(2)(); } });
  say('批处理可以随时加入新用户，量化格式更多，还能多张卡分工。', { '批处理': () => { t.on(3)(); t.mark(3)(); }, '量化': () => { t.on(4)(); t.mark(4)(); }, '多张卡': () => { t.on(5)(); t.mark(5)(); } });
  const lim = ['周期数来自简化模型，没和真实芯片比对过', '一次服务一个人，长度最多 256', 'GPT-2 是 2019 年的模型，内容不可靠'].map((s, i) => big(960, 720 + i * 80, s, { size: 36, color: RED[0] }));
  say('项目的局限也要知道。周期数没和真实芯片对过，只能互相比较。', { '局限': () => t.unmark(), '周期数': () => lim[0].show() });
  say('后面的硬件篇，会把这颗芯片写成真正的电路，再来比对。跑迷你 GPT 的时候，电路比模拟器慢了两到三成。', { '电路': () => { t.on(5)(); lim[0].to({ str: '周期数来自简化模型；硬件篇做成电路后，慢 21%～30%' }, 0.3); } });
  say('一次只能服务一个人，长度最多 256。GPT-2 写的句子通顺，内容却不可靠。', { '256#1': () => lim[1].show(), 'GPT-2': () => lim[2].show() });
});

// ------------------------------------------------------------------ 20
scene('全书回顾：一路走来', () => {
  const f = figure('steps/ch23_llm_performance/images/ch23_journey.svg', { y: 525, w: 1500, maxH: 840 });
  f.show();
  const row = k => f.region(32, 88 + k * 76, 968, 150 + k * 76);
  say('回头看整本书：从认数字的小网络出发，同一个编译器，一章加一个能力。', { '出发': () => row(0), '同一个编译器': () => f.clear() });
  say('先看懂模型，再变成指令，然后真正跑起来。', { '看懂': () => row(0), '变成指令': () => row(1), '跑起来': () => row(2) });
  say('进阶篇从第 15 章开始：先学会 Transformer，再写出文字。', { '第 15 章': () => row(3), '写出文字': () => row(4) });
  say('最后三章，换上 1.24 亿参数的 GPT-2，解决量化，再分析瓶颈。', { '最后三章': () => row(5), '分析瓶颈': () => f.clear() });
});

// ------------------------------------------------------------------ 21
scene('新问题，旧想法', () => {
  heading('新的想法其实不多', { on: true });
  const rows = [['矩阵乘法', '就是 1×1 的卷积', '第 06、17 章'], ['多头的切开与合并', '内存规划：共用同一块内存', '第 08、19 章'], ['KV cache', '不要重复计算', '第 04、20 章'], ['编译太慢', '不要重复计算，这次是编译器自己', '第 21 章'], ['巨人特征', '每个通道一个 scale', '第 05、22 章'], ['decode 太慢', '先找瓶颈，再选优化', '第 14、23 章']].map(([a, b, c], i) => {
    const y = 240 + i * 115;
    return [box(400, y, 500, 86, a, MXU, { size: 36 }), arrow([[670, y], [760, y]], { color: SPM[0] }), big(790, y, b, { anchor: 'start', size: 36 }), label(1770, y, c, { anchor: 'end', size: 28 })];
  });
  const on = i => () => { rows[i][0].show(); rows[i][1].to({ p: 1 }, 0.4, 0.2); rows[i][2].show(0.4, 0.4); rows[i][3].show(0.4, 0.4); };
  say('回头看，进阶篇的新想法其实不多。', { '新想法': () => rows.forEach((r, i) => r[0].show(0.3, i * 0.12)) });
  say('矩阵乘法，就是 1 乘 1 的卷积。多头的切开和合并，靠的是内存规划。', { '矩阵乘法': on(0), '多头': on(1) });
  say('KV cache 是不要重复计算。编译太慢，还是不要重复计算，这次轮到编译器自己。', { 'KV cache': on(2), '编译太慢': on(3) });
  say('巨人特征，就给每个通道一个 scale。decode 太慢，就先找瓶颈，再选优化。', { '巨人特征': on(4), 'decode': on(5) });
});

// ------------------------------------------------------------------ 22
mistakesScene('接下来是几个常见错误。', [
  ['只看乘加次数估计时间', 'decode 的估计差了大约 65 倍', '第一，只看乘加次数来估计时间。在 decode 上，会差大约 65 倍。要同时算搬运，取比较大的。', '会差'],
  ['混用 prefill 和 decode 的速度', '“每秒两万个 token”会误导别人', '第二，把两种速度混着说。只说每秒两万个 token，别人会以为写得这么快。要分开报告。', '别人'],
  ['报告模拟器的速度，却不说明', '面试时被问倒', '第三，报告模拟器的速度却不说明。要写清楚假设的时钟和模型。', '要写清楚'],
  ['优化全部打开，只量一次', '不知道是谁的贡献', '第四，只量全部打开的结果，就不知道谁有贡献。要做消融实验。', '不知道'],
]);

// ------------------------------------------------------------------ 23
quizScene(() => {
  heading('一台笔记本电脑，能写多快？', { on: true });
  const q = [big(960, 340, '7B 的模型（70 亿个参数），权重用 4 位'), big(960, 440, '内存带宽：每秒 100 GB'), big(960, 580, '每秒最多写几个 token？', { color: MXU[0], size: 56 })];
  say('来做一道题。70 亿个参数的模型，权重用 4 位。笔记本带宽每秒 100 GB，最多每秒写几个 token？', { '70 亿': () => q[0].show(), '100#1': () => q[1].show(), '最多': () => q[2].show() });
    return q;
}, q => {
  q[2].hide();
  const a = mono(960, 590, '模型大小：70 亿 × 0.5 字节 = 3.5 GB', { size: 44 }), b = mono(960, 690, '100 GB/s ÷ 3.5 GB ≈ 每秒 28 个', { size: 48, weight: 700 });
  const c = big(960, 830, '决定速度的是带宽和模型大小', { color: SPM[0], size: 44 });
  say('先算模型大小。4 位就是半个字节，70 亿乘 0.5，是 3.5 GB。', { '半个字节': () => a.show() });
  say('再用带宽去除：100 除以 3.5，大约每秒 28 个 token。', { '100 除以': () => b.show(), '28#1': () => { b.pop(); c.show(); } });
});

// ------------------------------------------------------------------ 24
scene('小结', () => {
  text(232, 140, '小结', { size: 56, weight: 700, color: MXU[0], anchor: 'start', on: true });
  const list = bullets(['总时间由比较慢的决定：计算，或搬运', 'decode 要搬全部权重，是带宽受限', '屋顶线图看出瓶颈，和编译器的进步空间', 'KV cache 贡献 4.3 倍，prefill 再省 28% 周期', '要更快：权重变小，或更多 token 共用一次搬运'], { y: 250, gap: 100, size: 42 });
  say('总结一下。第一，总时间由比较慢的那个决定：计算，或者搬运。', { '总时间': list.on(0) });
  say('第二，decode 每写一个 token，都要搬全部权重，所以是带宽受限。', { 'decode': list.on(1) });
  say('第三，屋顶线图能看出瓶颈，也能看出编译器还有多少进步空间。', { '屋顶线': list.on(2) });
  say('第四，KV cache 贡献了 4.3 倍，编译器优化让 prefill 再省 28% 的周期。', { 'KV cache': list.on(3) });
  say('第五，想让 decode 更快，就让权重变小，或者让更多 token 共用一次搬运。', { '权重变小': list.on(4) });
  const end = box(960, 830, 1400, 110, '从认数字的 MLP 到 GPT-2：你写出了自己的 AI 编译器', MXU, { size: 40, solid: true });
  say('进阶篇到这里结束了。恭喜你，写出了一个能编译真正大语言模型的编译器！', { '恭喜': () => end.show().pop() });
  say('想知道这颗芯片，怎么变成真正的电路，网页上还有硬件篇，从第 24 章开始。');
  say('文字、代码和练习都在网页上。谢谢你看到这里。', {}, 1.5);
});
