// Chapter 22: LLM quantization - measure the damage, find the giants, three repairs.
// uses: tools/video/outputs/ch22_llm_quant.txt, steps/ch22_llm_quant/images/ch22_where.svg, steps/ch05_quantize/quantize.cpp, steps/ch22_llm_quant/measure_ranges.cpp, steps/ch22_llm_quant/center_head.cpp, steps/ch06_simulator/simulator.cpp
'use strict';
window.CHAPTER = 'TinyNPU · 第 22 章 LLM 量化';

const OUT = 'tools/video/outputs/ch22_llm_quant.txt', QUANT = 'steps/ch05_quantize/quantize.cpp';
const RANGES = 'steps/ch22_llm_quant/measure_ranges.cpp', CENTER = 'steps/ch22_llm_quant/center_head.cpp';
const SIM = 'steps/ch06_simulator/simulator.cpp', FIG = 'steps/ch22_llm_quant/images/ch22_where.svg';
const RUN = '$ ./build/ch22_llm_quant';
const label = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 32, color: SOFT }, o));
const big = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 42, weight: 700 }, o));
const hide = (...l) => hideAll(l.flat(3));
const show = (...l) => () => showAll(l.flat(3), 0.1);
const cell = (x, y, s, pal = GRAY, o = {}) => box(x, y, o.w || 190, o.h || 90, s, pal, Object.assign({ size: 40, r: 8 }, o));
const fly = (str, from, to, pal, delay = 0, o = {}) => {
  const b = box(from[0], from[1], o.w || 110, o.h || 64, str, pal, { size: o.size || 32, r: 8 });
  b.to({ o: 1 }, 0.1, delay).to({ x: to[0], y: to[1] }, 0.7, delay + 0.05).to({ o: 0 }, 0.15, delay + 0.75);
  return b;
};
// A plain rectangle that grows to the right from x.
const grower = (x, y, h, pal) => {
  const b = box(x, y, 1, h, '', pal, { solid: true, r: 6 });
  return { b, to: (w, d = 0.9) => { b.show(0.1); b.to({ w, x: x + w / 2 }, d); }, hide: () => b.hide() };
};

// One part of a scene, so that it can be hidden as a whole before the next part.
const part = build => group(() => { build(); }, { on: true });

// ------------------------------------------------------------------ 1
scene('开场：满屏乱码', () => {
  const title = big(960, 420, 'LLM 量化', { size: 124, on: true });
  const sub = label(960, 560, '把 int8 的 GPT-2，从乱码修回来', { size: 46, on: true });
  say('大家好，这是第 22 章：大语言模型的量化。');
  title.hide(); sub.hide();
  const l1 = label(150, 200, '上一章：int8 的 GPT-2 在芯片上写出来的', { anchor: 'start', size: 34 });
  const p1 = box(960, 310, 1660, 130, `The capital of France is satisfactorybulnessbi"s-"case**''"RELATED" birth--."`, RED, { size: 32, mono: true, weight: 400 });
  say('上一章的最后，GPT-2 跑起来了，写出来的却是一堆乱码。', { '上一章': () => l1.show(), '乱码': () => p1.show() });
  const l2 = label(150, 500, '这一章修好以后（同样全部是 int8）', { anchor: 'start', size: 34 });
  const good = ["The capital of France is Paris's largest city, and the other two cities", 'are in the heart of the French metropolitan area, where the main highways', 'are. There are also several metro networks that connect the cities.'];
  const p2 = box(960, 640, 1660, 210, '', SPM);
  const g = good.map((s, i) => text(960, 590 + i * 60, s, { size: 30, mono: true }));
  say('学完这一章，同样只用 int8，它能写出通顺的英文。', { '同样': () => { l2.show(); p2.show(); }, '通顺': () => showAll(g, 0.4) });
  const steps = ['① 量：有多坏', '② 找凶手', '③ 一个个修好'].map((s, i) => box(480 + i * 480, 870, 400, 100, s, GOLD, { size: 40 }));
  say('编译器没错，错在量化。我们当一次侦探：先量，再找凶手，最后修好。', {
    '编译器': () => p1.pop(), '量化': () => l1.to({ str: '编译器没有错，错的是量化', color: RED[0] }, 0.01), '先量': () => steps[0].show(), '再找': () => steps[1].show(), '最后': () => steps[2].show(),
  });
});

// ------------------------------------------------------------------ 2
scene('怎么量「写得好不好」？', () => {
  heading('怎么量「写得好不好」？', { on: true });
  const words = ['The', 'capital', 'of', 'France', 'is'].map((w, i) => cell(300 + i * 220, 320, w, GRAY, { mono: true }));
  const next = cell(1500, 320, '?', DMA, { mono: true, w: 240 });
  say('看几个句子，不够客观。我们需要一个数字。', { '句子': () => showAll(words, 0.12), '数字': () => next.show() });
  const nl = label(1500, 415, '真正的下一个 token', { color: DMA[0] });
  say('办法是考它：拿一篇真实的文章，每次只给它看前面的字。', { '考它': () => words.forEach((w, i) => w.pop(i * 0.1)), '前面的字': () => { nl.show(); next.pop(); } });
  const model = box(900, 560, 420, 110, 'GPT-2', MXU, { size: 46, solid: true });
  const a = arrow([[900, 380], [900, 498]]), b = arrow([[1112, 560], [1280, 560]]);
  const p = cell(1500, 560, 'p', GOLD, { w: 240, h: 110, size: 56 });
  const pl = label(1500, 655, '给正确答案的概率');
  say('再看它给真正的下一个 token 多少概率，越高越好。', { '再看': () => { model.show(); a.to({ p: 1 }); }, '多少概率': () => { b.to({ p: 1 }); p.show(); pl.show(); }, '越高': () => p.to({ fill: SPM[1], stroke: SPM[0] }).pop() });
  hide(model, a, b, p, pl);
  const chips = Array.from({ length: 50 }, (_, i) => box(393 + (i % 25) * 47, 610 + Math.floor(i / 25) * 60, 40, 50, '', GRAY, { r: 6, sw: 2 }));
  const c = big(960, 790, '每次都给 1/50 = 在 50 个选择里乱猜', { size: 44 });
  say('比如它每次只给正确答案五十分之一，就好像在 50 个选择里乱猜。', { '五十分之一': () => c.show(), '50 个': () => { chips.forEach((e, i) => e.show(0.2, i * 0.02)); paint(chips[31], SPM, 0.6); } });
  const d = big(960, 890, '困惑度（perplexity）= 50', { size: 54, color: MXU[0] });
  say('这个「在几个里面猜」的数字，就叫困惑度。越小越好。', { '困惑度': () => d.show().pop(), '越小': () => d.to({ str: '困惑度（perplexity）= 50，越小越好' }, 0.01) });
});

// ------------------------------------------------------------------ 3
scene('手算困惑度', () => {
  const first = part(() => {
  heading('手算一次：三次猜测', { on: true });
  const X = [520, 960, 1400];
  const n = X.map((x, i) => label(x, 240, `第 ${i + 1} 次`, { size: 34 }));
  const p = ['1/2', '1/4', '1/8'].map((s, i) => cell(X[i], 320, s, GOLD, { w: 260, h: 110, size: 56 }));
  say('手算一次。三次猜测，正确答案分到的概率是二分之一，四分之一，八分之一。', {
    '二分之一': () => { n[0].show(); p[0].show(); }, '四分之一': () => { n[1].show(); p[1].show(); }, '八分之一': () => { n[2].show(); p[2].show(); },
  });
  const k = ['2 选 1', '4 选 1', '8 选 1'].map((s, i) => big(X[i], 440, s, { color: VPU[0] }));
  const m = big(960, 560, '2 × 4 × 8 = 64', { size: 60 });
  const why = label(960, 625, '连续发生的概率要相乘，所以这里也相乘');
  say('也就是在 2 个，4 个，8 个里猜。概率连续发生要相乘，得到 64。', { '2 个': () => k[0].show(), '4 个': () => k[1].show(), '8 个': () => k[2].show(), '相乘': () => why.show(), '得到': () => { k.forEach((e, i) => fly(['2', '4', '8'][i], [X[i], 440], [960, 545], VPU, i * 0.1)); m.show(0.3, 0.8).pop(0.8); } });
  const q = big(960, 720, '哪个数连乘 3 次是 64？', { size: 46 });
  const r = big(960, 810, '4 × 4 × 4 = 64', { size: 60, color: SPM[0] });
  say('猜了三次，就问哪个数连乘 3 次是 64：4 乘 4 乘 4。', { '哪个数': () => q.show(), '4 乘 4': () => r.show().pop() });
  const res = big(960, 905, '困惑度 = 4：平均在 4 个里面猜（几何平均）', { size: 46, color: MXU[0] });
  say('所以困惑度是 4。这种先连乘、再开方的平均，叫几何平均。', { '困惑度': () => res.show(), '几何平均': () => res.pop() });
});
  first.hide();

  // 和 loss 是同一件事
  heading('程序里：用 log 来算').show();
  const t = terminal(OUT, '== 1. Perplexity by hand', 'probabilities 1/50, 1/50', { x: 260, y: 230, width: 1400, size: 36, title: RUN });
  t.show();
  const f = big(960, 640, '困惑度 = exp( loss )', { size: 76, color: MXU[0] });
  const l = label(960, 750, 'loss：每次取 −log(p)，再求平均（第 19 章）', { size: 38 });
  say('程序算出来也是 4 和 50。它用第 19 章的 loss，再取一次 exp。', { '4 和': () => { t.reveal('== 1.', 'probabilities 1/50, 1/50', 0.2); t.focus('1/2, 1/4, 1/8', 'probabilities 1/50, 1/50'); }, 'loss': () => l.show(), 'exp': () => f.show().pop() });
});

// ------------------------------------------------------------------ 5
scene('直接量化有多坏？', () => {
  heading('GPT-2 在维基百科文章上的困惑度', { on: true });
  const info = label(960, 215, 'WikiText-2，12 段 × 256 个 token，约 3,000 个');
  say('现在量 GPT-2。文章用的是维基百科，大约 3000 个 token。', { '维基百科': () => info.show() });
  const X = 520, W = 1100;
  const names = ['float32', 'int8 直接量化', '闭着眼乱猜'].map((s, i) => big(X - 30, [350, 500, 680][i], s, { anchor: 'end', size: 40 }));
  const a = grower(X, 350, 80, SPM), b = grower(X, 500, 80, RED), c = grower(X, 680, 80, GRAY);
  const va = number(X + 30, 350, 0, { size: 52, anchor: 'start', color: SPM[0] });
  say('float32 的原版，困惑度是 54。这是很正常的成绩。', { 'float32': () => { names[0].show(); a.to(3); }, '54#1': () => va.show().to({ value: 54 }, 0.8) });
  const vb = number(X + W - 30, 500, 0, { size: 52, anchor: 'end', color: '#FFFFFF' });
  say('直接量化成 int8 呢？102752。', { '直接': () => names[1].show(), '102752#1': () => { b.to(W, 1.0); vb.show().to({ value: 102752 }, 1.0); } });
  const vc = number(X + W * 50257 / 102752 + 30, 680, 0, { size: 52, anchor: 'start' });
  say('可是 GPT-2 的词汇，总共只有 50257 个。', { '词汇': () => { names[2].show(); c.to(W * 50257 / 102752); }, '50257#1': () => vc.show().to({ value: 50257 }, 0.8) });
  const n = big(960, 850, '比乱猜还差：它很有自信地选错', { size: 52, color: RED[0] });
  say('它比乱猜还差：很有自信地选错。', { '乱猜': () => n.show(), '有自信': () => n.pop() });
});

// ------------------------------------------------------------------ 6
scene('回忆：一个张量一个 scale', () => {
  heading('第 05 章的做法：看最大值，定 scale', { on: true });
  const f = big(960, 260, 'scale = 最大绝对值 ÷ 127', { size: 56, color: MXU[0] });
  say('凶手是谁？先回忆第 05 章：量化成 int8，只用负 127 到 127 这些整数。', { '127 到': () => f.show() });
  const base = 780;
  svg('line', { x1: 200, x2: 1720, y1: base, y2: base, stroke: LINE, 'stroke-width': 4 });
  const H = [250, 210, 290, 230, 260, 200, 280, 240];
  const bars = H.map((h, i) => box(340 + i * 170, base - h / 2, 100, h, '', VPU, { solid: true, r: 6 }));
  const top = arrow([[200, base - 290], [1720, base - 290]], { color: SPM[0], width: 4, head: 1, dash: '14 10' });
  const tl = label(1720, base - 326, '最大值 = 127 格', { anchor: 'end', color: SPM[0] });
  say('我们找出一组数里最大的那个，让它正好占 127 格。', { '最大': () => showAll(bars, 0.08), '127 格': () => { top.to({ p: 1 }); tl.show(); } });
  const a = big(960, 850, '隐含的假设：大家的大小差不多', { size: 44 });
  say('这个办法有一个假设：大家的大小差不多。', { '假设': () => a.show(), '差不多': () => bars.forEach((b, i) => b.pop(i * 0.06)) });
  const z = big(960, 860, '刻度被巨人拉大，其他数都缩成 0', { size: 44, color: RED[0] });
  say('如果混进一个巨人，刻度被它拉大，其他的数就缩到 0 附近。', { '巨人': () => {
    tl.hide(); a.hide(); top.hide();
    bars[5].to({ h: 440, y: base - 220, fill: RED[0], stroke: RED[0] }, 0.6);
  }, '刻度': () => bars.forEach((b, i) => { if (i !== 5) b.to({ h: 14, y: base - 7 }, 0.8); }), '缩到': () => z.show() });
});

// ------------------------------------------------------------------ 7
scene('找凶手：巨人特征', () => {
  const first = part(() => {
  heading('GPT-2 里，真的有巨人', { on: true });
  const t = terminal(OUT, 'value       typical', '  norm ', { x: 210, y: 210, width: 1500, size: 34, title: RUN + '   （第 6 段）' });
  t.show();
  say('我们把 GPT-2 每个特征的最大值打印出来。一个特征，就是 768 列里的一列。', { '打印': () => t.reveal('value', '  norm', 0.2), '768 列': () => t.focus('value') });
  say('看第二行，第 6 层的输出：一般的特征，最大只有 6.1。', { '第二行': () => t.focus('h5.add2') });
  const X = 560;
  const l1 = big(X - 30, 640, '一般的特征', { anchor: 'end', size: 36 }), l2 = big(X - 30, 750, '第 447 个特征', { anchor: 'end', size: 36, color: RED[0] });
  const a = grower(X, 640, 66, VPU), b = grower(X, 750, 66, RED);
  const va = label(X + 30, 640, '6.1', { anchor: 'start', size: 38, color: INK, weight: 700 });
  const vb = number(X + 1100, 750, 0, { size: 40, anchor: 'start', color: RED[0] });
  say('可是第 447 个特征，到了 2833，是一般的 466 倍！', { '447#1': () => { l1.show(); a.to(1080 * 6.1 / 2832.8 + 1); va.show(); l2.show(); }, '2833#1': () => { b.to(1080); vb.show().to({ value: 2833 }, 0.9); } });
  const r = big(960, 880, '2832.8 ÷ 6.1 ≈ 466', { size: 52, color: RED[0] });
  say('别的层也有：倍数是 34，24，还有 233。', { '34#1': () => { r.show(); t.focus('h0.add2'); }, '24#1': () => t.focus('h11.add2'), '233#1': () => t.focus('  norm') });
});
  first.hide();

  // 768 个特征，几乎全部消失
  heading('如果共用一个 scale').show();
  const a = big(960, 250, '一格 = 2833 ÷ 127 ≈ 22', { size: 56 });
  say('如果整个张量共用一个 scale，一格就是 2833 除以 127，大约 22。', { '2833#1': () => a.show(), '22#1': () => a.pop() });
  const b = big(960, 350, '6 ÷ 22 ≈ 0.27  →  四舍五入 = 0', { size: 52, color: RED[0] });
  say('一般特征最大才 6，除以 22 只有零点几，四舍五入就是 0。', { '最大才 6': () => b.show(), '就是 0': () => b.pop() });
  const g = Array.from({ length: 768 }, (_, i) => box(405 + (i % 48) * 23.6, 450 + Math.floor(i / 48) * 24, 19, 19, '', VPU, { r: 3, sw: 1.5 }));
  const n = big(960, 920, '活下来的只有巨人，其他特征的信息没了', { size: 46, color: RED[0] });
  say('这里一个小格是一个特征。除完再舍入，768 个几乎全变成 0。', { '小格': () => g.forEach((e, i) => e.show(0.2, i * 0.001)), '变成': () => { g.forEach((e, i) => { if (i !== 447) e.to({ fill: GRAY[1], stroke: LINE }, 0.3, i * 0.0015); }); n.show(); g[447].to({ fill: RED[0], stroke: RED[0] }, 0.4).pop(0.4).pop(1.1); label(960, 845, '红色小格：第 447 个特征（巨人）', { color: RED[0] }).show(); } });
});

// ------------------------------------------------------------------ 9
scene('小例子：手算一个巨人', () => {
  heading('4 个特征，其中一个是巨人', { on: true });
  const X = [620, 920, 1220, 1520], V = ['0.5', '−0.3', '0.8', '254'];
  const rl = label(440, 250, '真实的数', { anchor: 'end' });
  const real = V.map((v, i) => cell(X[i], 250, v, i === 3 ? RED : DRAM));
  say('换个手算得动的小例子。四个特征：0.5，负 0.3，0.8，还有一个 254。', {
    '四个': () => rl.show(), '0.5': () => real[0].show(), '负 0.3': () => real[1].show(), '0.8': () => real[2].show(), '254#1': () => real[3].show(),
  });
  const l1 = label(440, 400, '共用：一格 2.0', { anchor: 'end', color: RED[0] });
  const q1 = ['0', '0', '0', '127'].map((v, i) => cell(X[i], 400, v, i < 3 ? RED : SPM));
  const b1 = ['还原 0', '还原 0', '还原 0', '还原 254'].map((s, i) => label(X[i], 490, s));
  say('共用一个 scale：254 除以 127，一格是 2。', { '254 除以': () => real[3].pop(), '一格是 2': () => l1.show() });
  say('前三个数除以 2，四舍五入全是 0。', { '前三个': () => [0, 1, 2].forEach(i => { fly(V[i], [X[i], 250], [X[i], 400], DRAM, i * 0.1); q1[i].show(0.2, 0.8 + i * 0.1); }) });
  say('只有 254 存成 127 还原得回来，另外三个永远消失了。', { '127#1': () => { q1[3].show(); b1[3].show(); }, '三个': () => showAll(b1.slice(0, 3), 0.15) });
  const l2 = label(440, 630, '每个自己一把尺', { anchor: 'end', color: SPM[0] });
  const s2 = ['一格 0.01', '一格 0.01', '一格 0.01', '一格 2.00'].map((s, i) => label(X[i], 558, s, { color: SPM[0] }));
  const q2 = ['50', '−30', '80', '127'].map((v, i) => cell(X[i], 630, v, SPM));
  const b2 = ['还原 0.5', '还原 −0.3', '还原 0.8', '还原 254'].map((s, i) => label(X[i], 720, s, { color: INK }));
  say('换一个办法：每个特征用自己的 scale。小的特征，一格是 0.01。', { '自己的': () => { l2.show(); showAll(s2, 0.15); } });
  const n = big(960, 850, '像称重：能称大象的磅秤，一格 20 公斤，蚂蚁永远是 0', { size: 40 });
  say('0.5 存成 50，负 0.3 存成负 30，0.8 存成 80，巨人照样是 127。', { '50#1': () => q2[0].show(), '负 30': () => q2[1].show(), '80#1': () => q2[2].show(), '127#1': () => { q2[3].show(); showAll(b2, 0.2); } });
  say('就像用称大象的磅秤称蚂蚁，一格 20 公斤，蚂蚁永远是 0。', { '磅秤': () => n.show(), '永远是 0': () => q1.slice(0, 3).forEach((e, i) => e.pop(i * 0.1)) });
});

// ------------------------------------------------------------------ 10
scene('为什么 LLM 会有巨人？', () => {
  heading('残差那条路：只加，不缩小', { on: true });
  const road = arrow([[180, 520], [1740, 520]], { color: VPU[0], width: 12, head: 34 });
  const blocks = Array.from({ length: 6 }, (_, i) => box(400 + i * 224, 340, 180, 100, '第 ' + i + ' 层', MXU, { size: 36 }));
  const plus = blocks.map((b, i) => [arrow([[400 + i * 224, 392], [400 + i * 224, 488]], { width: 6 }), box(400 + i * 224, 520, 58, 58, '+', VPU, { size: 40, solid: true, r: 29 })]);
  say('为什么语言模型会长出巨人？回想残差连接：有一条主路，从头走到尾。', { '残差': () => road.to({ p: 1 }, 1.2) });
  say('每一层都往这条路上加东西，却没有人负责把它缩小。', { '每一层': () => blocks.forEach((b, i) => { b.show(0.3, i * 0.15); plus[i][0].to({ p: 1 }, 0.3, 0.2 + i * 0.15); plus[i][1].show(0.3, 0.3 + i * 0.15); }), '缩小': () => plus.forEach((p, i) => p[1].pop(i * 0.08)) });
  const m = box(960, 690, 900, 100, '训练中，模型还把少数特征当「记号」用', GOLD, { size: 40 });
  say('训练的时候，模型还喜欢拿少数几个特征，当作特别的记号。', { '记号': () => m.show() });
  const en = label(960, 810, '论文里的名字：massive activations / outlier features', { size: 38, color: INK });
  say('几乎所有大语言模型都有这个现象，论文叫它异常特征，outlier。', { 'outlier': () => en.show() });
  const mini = label(960, 890, '我们的 mini GPT 太小，没有这个问题', { size: 36 });
});

// ------------------------------------------------------------------ 11
scene('修理一：每个特征一个 scale', () => {
  const first = part(() => {
  heading('修理一：激活值也按特征分 scale', { on: true });
  const a = box(560, 270, 640, 100, '权重：每个通道一个（第 05 章）', SPM, { size: 36 });
  const b = box(1360, 270, 640, 100, '激活值：整个张量一个', RED, { size: 36 });
  say('第一个修理。第 05 章里，权重早就是每个通道一个 scale 了。', { '权重': () => a.show() });
  say('现在激活值也这么做：768 个特征，768 个 scale。', { '激活值': () => b.show(), '768 个 scale': () => b.to({ label: '激活值：768 个特征，768 个', fill: SPM[1], stroke: SPM[0] }, 0.3).pop() });
  const f = big(960, 460, 'sum( w × x )', { size: 64 });
  const x = ['x0', 'x1', 'x2', 'x3'].map((s, i) => cell(570 + i * 260, 600, s, GRAY));
  say('可是问题来了。芯片算权重乘激活、再求和的时候，默认所有的 x 单位相同。', { '权重': () => f.show(), 'x 单位': () => showAll(x, 0.1) });
  const u = ['单位 0.01', '单位 0.01', '单位 0.01', '单位 2.00'].map((s, i) => label(570 + i * 260, 700, s, { size: 36, color: i === 3 ? RED[0] : VPU[0] }));
  const q = big(960, 850, '换算要在哪里做？最好：编译时就做完', { size: 46, color: MXU[0] });
  say('单位不同，不能直接相加。所以要换算，最好在编译时做完。', { '单位': () => showAll(u, 0.15), '不能': () => { paint(x[3], RED); x[3].pop(); }, '编译时': () => q.show().pop() });
});
  first.hide();

  // 换算藏在哪里？
  const f = figure(FIG, { y: 510, w: 1600, maxH: 830 });
  f.show();
  say('读这种值的运算有三种：矩阵乘法，LayerNorm，和加法。', { '三种': () => f.outline('LayerNorm', 'MatMul', '加法'), '矩阵': () => f.spot('MatMul', '权重 w 先乘上 scale'), 'LayerNorm': () => f.spot('LayerNorm', '表里本来就有每个特征的数字'), '加法': () => f.spot('加法', '每个特征一组倍率') });
});

// ------------------------------------------------------------------ 13
scene('MatMul：权重先把 scale 吃掉', () => {
  const first = part(() => {
  heading('(w × s) × (x ÷ s) = w × x', { on: true });
  const X = [640, 920, 1200, 1480];
  const lw = label(460, 250, '权重 w', { anchor: 'end' }), lx = label(460, 360, '激活 x', { anchor: 'end' });
  const w = ['2', '1', '3', '0.5'].map((v, i) => cell(X[i], 250, v, MXU));
  const x = ['0.5', '−0.3', '0.8', '254'].map((v, i) => cell(X[i], 360, v, DRAM));
  const r = big(960, 455, '1 − 0.3 + 2.4 + 127 = 130.1', { size: 46 });
  say('x 存成 x 除以 s。那只要权重先乘上同一个 s，就刚好抵消。', { '除以': () => { lx.show(); showAll(x); }, '权重先乘': () => { lw.show(); showAll(w); } });
  say('手算一下。正确的点积是：1 减 0.3 加 2.4 加 127，等于 130.1。', { '1 减': () => w.forEach((e, i) => { e.pop(i * 0.3); x[i].pop(i * 0.3); }), '130.1': () => r.show() });
  const s = ['× 0.01', '× 0.01', '× 0.01', '× 2.00'].map((v, i) => big(X[i], 535, v, { size: 40, color: SPM[0] }));
  const ln = label(460, 630, '新的权重', { anchor: 'end', color: SPM[0] });
  const nw = ['0.02', '0.01', '0.03', '1.00'].map((v, i) => cell(X[i], 630, v, SPM));
  say('每个权重乘上对应的 scale，得到 0.02，0.01，0.03，1.00。', {
    '乘上': () => showAll(s, 0.15),
    '0.02': () => { ln.show(); fly('2', [X[0], 250], [X[0], 630], MXU); nw[0].show(0.2, 0.7); },
    '0.01': () => { fly('1', [X[1], 250], [X[1], 630], MXU); nw[1].show(0.2, 0.7); },
    '0.03': () => { fly('3', [X[2], 250], [X[2], 630], MXU); nw[2].show(0.2, 0.7); },
    '1.00': () => { fly('0.5', [X[3], 250], [X[3], 630], MXU); nw[3].show(0.2, 0.7); },
  });
  const lq = label(460, 740, 'int8 的 x', { anchor: 'end' });
  const qx = ['50', '−30', '80', '127'].map((v, i) => cell(X[i], 740, v, VPU));
  say('对着它们的，是刚才存好的整数：50，负 30，80，127。', { '50#1': () => { lq.show(); qx[0].show(); }, '负 30': () => qx[1].show(), '80#1': () => qx[2].show(), '127#1': () => qx[3].show() });
  const res = big(960, 845, '0.02×50 + 0.01×(−30) + 0.03×80 + 1×127 = 130.1', { size: 46, color: SPM[0] });
  say('再算点积：1 减 0.3 加 2.4 加 127，还是 130.1，一点不差。', { '1 减': () => { res.show(); nw.forEach((e, i) => { e.pop(i * 0.3); qx[i].pop(i * 0.3); }); }, '130.1': () => r.pop() });
  const bad = big(960, 920, '如果共用一个 scale：只得到 127.0', { size: 40, color: RED[0] });
  say('而共用一个 scale 的话，只能得到 127，小特征的贡献全丢了。', { '127#1': () => bad.show().pop() });
});
  first.hide();

  // 看代码：一行就够
  const c = code(QUANT, '// Chapter 22: an input with one scale per feature.', '^}', 60, 140, { size: 30, width: 1800 });
  c.show();
  say('代码里，这件事只要一个小函数。注释写的就是刚才那个公式。', { '注释': () => c.focus('// Chapter 22', 'and the scales can be hidden') });
  say('循环里只有一行：每个权重，乘上它那个特征的 scale。', { '一行': () => c.focus('for (int64_t i = 0; i < w.size()') });
  const n = big(960, 700, '先乘 scale，再量化成 int8', { size: 52, color: MXU[0] });
  const m = label(960, 800, '编译时做一次；执行时，芯片完全不用改', { size: 40 });
  say('这些都在编译时做完，乘完才量化成 int8，芯片不用改。', { '编译时': () => m.show(), '量化': () => n.show().pop() });
});

// ------------------------------------------------------------------ 15
scene('LayerNorm：表里本来就有位置', () => {
  heading('LayerNorm：每个特征本来就有 4 个整数', { on: true });
  const H = ['weight', 'mult', 'shift', 'bias'].map((s, i) => cell(690 + i * 250, 290, s, VPU, { mono: true, w: 230 }));
  const rl = [0, 3].map((f, k) => label(520, 410 + k * 120, '特征 ' + f, { anchor: 'end', size: 36 }));
  const R = [0, 1].map(k => [0, 1, 2, 3].map(i => cell(690 + i * 250, 410 + k * 120, '', GRAY, { w: 230 })));
  say('第二个是 LayerNorm。第 18 章的这条指令会读一张表，每个特征四个整数。', { '读一张表': () => { showAll(rl); R.forEach(r => showAll(r, 0.08)); }, '四个': () => showAll(H, 0.15) });
  say('第一个整数叫 weight，当时就是为今天准备的。', { 'weight': () => { H[0].pop(); R.forEach(r => paint(r[0], SPM)); } });
  const u = [big(690, 410, '按 0.01', { size: 36 }), big(690, 530, '按 2.00', { size: 36 })];
  const e = big(960, 690, 'weight 和这个特征的 scale 成正比', { size: 44 });
  say('每个特征先乘上自己的 weight，换成同样的单位；scale 大，weight 就大。', { '自己的': () => showAll(u, 0.3), '同样的单位': () => R.forEach(r => r[0].pop()), 'weight 就大': () => e.show() });
  const o = big(960, 800, '输出各特征不同的 scale？放进 mult', { size: 44, color: MXU[0] });
  say('输出的 scale，则放进 mult 里。硬件同样不用改。', { 'mult': () => { o.show(); H[1].pop(); R.forEach(r => paint(r[1], MXU)); } });
});

// ------------------------------------------------------------------ 16
scene('加法：需要一点新硬件', () => {
  heading('残差加法 x + d：每个特征一组倍率', { on: true });
  const old = box(960, 240, 900, 90, '原来：整条指令一组 {mult_a, mult_b, shift}', GRAY, { size: 36 });
  say('第三个是残差加法。原来整条指令，只有一组倍率。', { '一组倍率': () => old.show() });
  const c = code(SIM, 'const int32_t* p = &table', 'out[i] = clamp_i8(rounding_shift(sum, p[2])', 60, 330, { size: 30, width: 1800 });
  say('现在每个特征要有自己的一组，所以让向量单元 VPU 也能读表。', { '自己的一组': () => old.to({ label: '现在：每个特征一组，从表里读', fill: VPU[1], stroke: VPU[0] }, 0.3).pop(), '读表': () => c.show() });
  say('模拟器里：按特征的编号，从表里取出这一组三个整数。', { '取出': () => c.focus('const int32_t* p') });
  say('两个输入各乘自己的倍率，相加，再移位、夹到 int8 的范围。', { '两个输入': () => c.focus('int64_t sum'), '移位': () => c.focus('out[i] = clamp_i8') });
  const d = box(400, 800, 420, 110, 'DRAM：倍率表', DRAM, { size: 38 }), s = box(1520, 800, 420, 110, 'SPM', SPM, { size: 46 });
  const a = arrow([[614, 800], [1306, 800]], { color: DMA[0], width: 8, head: 28 });
  const al = label(960, 770, 'DMA 搬运，和权重一样', { color: DMA[0], weight: 700 });
  const n = label(960, 900, '切块、内存规划、调度，都把它当普通数据', { size: 36 });
  say('这张表和权重一样，由 DMA 搬进 SPM，编译器当它是普通数据。', { '权重': () => d.show(), 'DMA': () => { s.show(); a.to({ p: 1 }); al.show(); fly('表', [400, 800], [1520, 800], DMA, 0.4, { w: 130 }); }, '普通数据': () => n.show() });
});

// ------------------------------------------------------------------ 17
scene('谁可以，谁不可以？', () => {
  heading('不是每个值都能分特征', { on: true });
  const g = box(560, 300, 700, 180, 'GELU', RED, { size: 56, sub: '一张 256 格的表，所有特征共用' });
  const q = box(1360, 300, 700, 180, 'Q × K', RED, { size: 56, sub: '两边都是执行时才有的数据' });
  say('不过，不是谁都能这样做。比如 GELU 用一张 256 格的表，所有特征共用。', { 'GELU': () => g.show(), '共用': () => g.pop() });
  say('Q 和 K 相乘也不行：两边都是数据，没有常数权重来吸收 scale。', { 'Q 和': () => q.show(), '吸收': () => q.pop() });
  const rule = big(960, 480, '规则：写它的运算会写，读它的每个运算都会读，才可以', { size: 42, color: MXU[0] });
  say('编译器用一条规则自动判断：写它的运算会写，读它的每个运算都会读。', { '规则': () => rule.show(), '读它': () => rule.pop() });
  hide(g, q);
  rule.to({ y: 230 }, 0.6);
  const c = code(RANGES, 'static bool can_read', '^}', 260, 280, { size: 28, width: 1400, lead: 1.45 });
  say('代码里按运算来问：这个运算，能不能读不同的 scale？', { '代码里': () => c.show(), 'scale': () => c.focus('static bool can_read') });
  say('LayerNorm 可以；矩阵乘法要另一边是常数权重；其他都不行。', { 'LayerNorm': () => c.focus('OpKind::LayerNorm'), '矩阵乘法': () => c.focus('int other', 'return g.values[other].is_const'), '其他': () => c.focus('n.op != OpKind::MatMul') });
  const a = big(530, 820, '102,752', { size: 100, color: RED[0] }), b = big(1390, 820, '318', { size: 110, color: GOLD[0] });
  const ar = arrow([[800, 788], [1150, 788]], { width: 10, head: 36 });
  const n = label(960, 920, '好了很多，但离 54 还很远', { size: 44, color: INK });
  say('修完第一个问题，困惑度从 102752 掉到 318，但离 54 还很远。', { '102752#1': () => a.show(), '318#1': () => { ar.to({ p: 1 }, 0.6); b.show(0.4, 0.3).pop(0.3); }, '54#1': () => n.show() });
});

// ------------------------------------------------------------------ 18
scene('下一个问题：最后的输出层', () => {
  heading('最高的三个分数，挤在一起', { on: true });
  const t = ['−100.25', '−100.82', '−100.86'].map((s, i) => cell(560 + i * 400, 270, s, GOLD, { w: 320, h: 110, size: 56 }));
  say('下一个问题在最后的输出层。它给每个词打一个分数。', { '分数': () => label(960, 375, '提示词 The capital of France is：分数最高的三个 token').show() });
  say('分数最高的三个，是负 100.25，负 100.82，负 100.86，差距不到 1。', { '负 100.25': () => t[0].show(), '负 100.82': () => t[1].show(), '负 100.86': () => t[2].show() });
  const X = v => 200 + (v + 217) / (52 + 217) * 1520, Y = 620;
  const line = arrow([[200, Y], [1740, Y]], { width: 6, head: 24 });
  const ends = [[-217, '−217'], [0, '0'], [52, '52']].map(([v, s]) => [box(X(v), Y, 6, 36, '', GRAY, { r: 2 }), label(X(v), Y + 60, s, { size: 36 })]);
  const top = box(X(-100.5), Y, 20, 70, '', RED, { solid: true, r: 4 });
  const tl = label(X(-100.5), Y - 60, '前三名都在这里', { color: RED[0], weight: 700 });
  say('可是整段文章的分数，从负 217 一直到 52。', { '分数': () => { line.to({ p: 1 }); showAll(ends.flat()); } });
  say('要全部装进 int8，一格大约是 1.7。', { '一格': () => big(960, 790, '一格 ≈ 217 ÷ 127 ≈ 1.7', { size: 54 }).show() });
  say('前三名的差距还不到一格，根本分不出谁第一。', { '前三名': () => { top.show(); tl.show(); }, '分不出': () => { top.pop(); t.forEach((b, i) => { paint(b, RED); b.pop(i * 0.15); }); } });
  const n = big(960, 900, '问题：所有分数一起偏离了 0 大约 100', { size: 46, color: RED[0] });
  say('问题是所有分数一起偏离了 0 大约 100，偏得还各不相同。', { '偏离': () => n.show() });
});

// ------------------------------------------------------------------ 19
scene('Softmax 只看差距', () => {
  heading('softmax 只看差距', { on: true });
  const X = [480, 700, 920], Y = [330, 530];
  const a = ['303', '301', '296'].map((s, i) => cell(X[i], Y[0], s, GOLD));
  const b = ['?', '?', '?'].map((s, i) => cell(X[i], Y[1], s, GOLD));
  const p = Y.map(y => ['0.880', '0.119', '0.001'].map((s, i) => cell(1280 + i * 210, y, s, SPM)));
  const ar = Y.map(y => arrow([[1030, y], [1170, y]], { width: 7 }));
  label(1100, 260, 'softmax', { on: true });
  say('好在第 03 章的 softmax 有个性质：它只看差距。', { 'softmax': () => { showAll(a, 0.1); showAll(b, 0.1); }, '差距': () => a.concat(b).forEach((e, i) => e.pop((i % 3) * 0.2)) });
  say('分数是 303，301，296，算出来是 0.880，0.119，0.001。', { '303#1': () => a.forEach((e, i) => e.pop(i * 0.3)), '0.880': () => { ar[0].to({ p: 1 }, 0.4); showAll(p[0], 0.5); } });
  const m = big(700, 438, '每个都减 300', { size: 36, color: VPU[0] });
  say('每个都减掉 300，变成 3，1，负 4。', { '减掉': () => m.show(), '变成': () => a.forEach((e, i) => { fly(e.target.label, [X[i], Y[0]], [X[i], Y[1]], GOLD, i * 0.1); b[i].to({ label: e.target.label === '303' ? '3' : e.target.label === '301' ? '1' : '−4' }, 0.01, 0.8 + i * 0.1); }) });
  say('再算一次 softmax，结果一模一样。', { 'softmax': () => { ar[1].to({ p: 1 }, 0.4); showAll(p[1], 0.3); }, '一模一样': () => p.flat().forEach((e, i) => e.pop((i % 3) * 0.1)) });
  const n = big(960, 700, '每个分数减去同一个数，概率完全不变', { size: 46, color: MXU[0] });
  const q = big(960, 830, '可是这个数每次都不同：难道在芯片上算平均？', { size: 42, color: RED[0] });
  say('减同一个数不影响概率。可是这个数每次不同，要在芯片上算平均吗？', { '同一个数': () => n.show(), '每次不同': () => q.show(), '平均': () => q.pop() });
});

// ------------------------------------------------------------------ 20
scene('修理二：把分数移到中间', () => {
  const first = part(() => {
  heading('修理二：改权重，不改硬件', { on: true });
  const f = big(960, 230, '(权重 − 平均权重) · x = 权重 · x − 平均权重 · x', { size: 42 });
  say('不用。分数本来就是权重点乘 x。', { '权重': () => f.to({ str: '分数 = 权重 · x' }, 0.01).show() });
  const L = i => 370 + i * 130;
  const nm = ['单词 1', '单词 2', '单词 3'].map((s, i) => label(330, L(i), s, { size: 36 }));
  const H = [['权重', 520], ['x = 10 时的分数', 800], ['权重 − 6', 1150], ['新的分数', 1450]].map(([s, x]) => label(x, 300, s, { size: 34, weight: 600 }));
  const w = ['5', '7', '6'].map((v, i) => cell(520, L(i), v, MXU));
  const s1 = ['50', '70', '60'].map((v, i) => cell(800, L(i), v, GOLD));
  say('小例子：三个单词的权重是 5，7，6。', { '5#1': () => { nm[0].show(); w[0].show(); H[0].show(); }, '7#1': () => { nm[1].show(); w[1].show(); }, '6#1': () => { nm[2].show(); w[2].show(); } });
  say('x 等于 10 时，分数是 50，70，60。', { '等于 10': () => H[1].show(), '50#1': () => s1[0].show(), '70#1': () => s1[1].show(), '60#1': () => s1[2].show() });
  const w2 = ['−1', '1', '0'].map((v, i) => cell(1150, L(i), v, SPM));
  const s2 = ['−10', '10', '0'].map((v, i) => cell(1450, L(i), v, SPM));
  say('权重的平均是 6。每个权重减掉 6，变成负 1，1，0。', { '减掉': () => { H[2].show(); w.forEach((e, i) => { fly(e.target.label, [520, L(i)], [1150, L(i)], MXU, i * 0.1); w2[i].show(0.2, 0.8 + i * 0.1); }); } });
  say('新的分数是负 10，10，0。', { '分数': () => H[3].show(), '负 10': () => s2[0].show(), '10，0': () => { s2[1].show(); s2[2].show(0.4, 0.4); } });
  const d = big(960, 790, '每个分数都刚好少了 60，差距一点没变', { size: 46, color: SPM[0] });
  say('每个分数都刚好少了 60，彼此的差距一点没变。', { '60#1': () => { d.show(); s1.forEach((e, i) => e.pop(i * 0.1)); }, '差距': () => s2.forEach((e, i) => e.pop(i * 0.1)) });
  const g = big(960, 890, '「减掉平均分数」在编译时做一次，执行时免费', { size: 42, color: MXU[0] });
  say('只要改一次权重，平均分数就自动减掉了。', { '自动': () => { f.to({ str: '(权重 − 平均权重) · x = 权重 · x − 平均权重 · x' }, 0.01).show().pop(); g.show(); } });
});
  first.hide();

  // 看代码：center_head
  const c = code(CENTER, 'for (int i = 0; i < width; i++) {', 'for (int v = 0; v < words; v++) head.f32', 60, 140, { size: 30, width: 1800 });
  c.show();
  say('代码也很短。对每一列：先算所有单词的平均权重，再让每个单词减掉它。', { '先算': () => c.focus('double mean = 0;', 'mean /= words;'), '减掉': () => c.focus('-= static_cast<float>(mean)') });
  const a = big(560, 700, '318', { size: 100, color: GOLD[0] }), b = big(1360, 700, '70', { size: 120, color: SPM[0] });
  const ar = arrow([[760, 668], [1160, 668]], { width: 10, head: 36 });
  const n = label(960, 850, '编译时做一次，执行时一个周期也不多花', { size: 40, color: INK });
  say('效果呢？困惑度从 318 降到 70，执行时间一点没多。', { '318#1': () => a.show(), '70#1': () => { ar.to({ p: 1 }, 0.5); b.show(0.4, 0.3).pop(0.3); }, '执行时间': () => n.show() });
});

// ------------------------------------------------------------------ 22
scene('修理三：剪掉最罕见的数', () => {
  const first = part(() => {
  const hd = heading('修理三：GELU 的输入', { on: true });
  const t = terminal(OUT, 'h2.up: 99.99%', 'h2.up: 99.99%', { x: 210, y: 195, width: 1500, size: 30, title: RUN });
  say('第三个问题是 GELU 的输入。它只能用一个 scale。', { 'GELU': () => hd.pop() });
  say('看它的数字：99.99% 的数不到 19，最大的那个却是 62.7。', { '99.99%': () => t.show().reveal('h2.up'), '62.7': () => t.focus('h2.up') });
  const X = v => 230 + v / 62.7 * 1440, Y = 610;
  svg('line', { x1: 230, x2: 1690, y1: Y, y2: Y, stroke: INK, 'stroke-width': 3 });
  const dots = Array.from({ length: 70 }, (_, i) => box(X(0.3 + i * 0.265), Y - 40, 5, 76, '', VPU, { solid: true, r: 2, sw: 1 }));
  const far = box(X(62.7), Y - 40, 12, 76, '', RED, { solid: true, r: 3 });
  const l19 = label(X(19), Y + 50, '19', { size: 36 }), l62 = label(X(62.7), Y + 50, '62.7', { size: 36, color: RED[0], weight: 700 }), l0 = label(230, Y + 50, '0', { size: 36, on: true });
  say('一万个数里，只有一个超过 19。', { '一万': () => { dots.forEach((d, i) => d.show(0.2, i * 0.015)); l19.show(); }, '只有一个': () => { far.show(); l62.show(); far.pop(); } });
  const s1 = big(960, 760, '按 62.7 定：一格 ≈ 0.49', { size: 46, color: RED[0] });
  const s2 = big(960, 850, '按 19 定：一格 ≈ 0.15，精细 3 倍多', { size: 46, color: SPM[0] });
  say('为了照顾它，其他数的精度差了三倍多。', { '照顾': () => s1.show() });
  const cut = arrow([[X(19), 370], [X(19), Y]], { color: SPM[0], width: 8, head: 1 });
  const cl = label(X(19) + 20, 410, '在 19 处剪断', { anchor: 'start', color: SPM[0], weight: 700, size: 36 });
  const n = label(960, 920, '这叫截断（clipping）', { size: 38, color: INK, weight: 700 });
  say('那就放弃它：超过 19 的全部当成 19，这叫截断。', { '放弃': () => { cut.to({ p: 1 }, 0.5); cl.show(); }, '超过': () => s2.show(), '当成': () => { far.to({ x: X(19) }, 0.9); l62.hide(); }, '截断': () => n.show().pop() });
});
  first.hide();

  // 实验：剪掉值不值？
  heading('demo：9,999 个数在 −1 到 1，还有一个 25.4').show();
  const t = terminal(OUT, '== 4. Cutting off', 'limit  1.0', { x: 160, y: 200, width: 1600, size: 32, title: RUN });
  t.show();
  say('用一万个数做实验。9999 个在负 1 到 1 之间，另一个是 25.4。', { '实验': () => t.reveal('== 4.', 'limit  1.0', 0.2) });
  const H = [['', 420], ['一格', 800], ['普通数的平均误差', 1160], ['25.4 变成', 1520]].map(([s, x]) => label(x, 500, s, { size: 36, weight: 600 }));
  const row = (y, vals, pal) => vals.map((v, i) => cell([420, 800, 1160, 1520][i], y, v, pal, { w: 320, size: i ? 46 : 36 }));
  const a = row(590, ['全部保留', '0.2000', '0.0500', '25.4'], RED), b = row(710, ['在 1.0 剪断', '0.0079', '0.0020', '1.0'], SPM);
  say('全部保留：一格是 0.2，普通数的平均误差是 0.05。', { '全部保留': () => { t.focus('limit 25.4'); H[1].show(); a[0].show(); }, '0.2': () => a[1].show(), '0.05': () => { H[2].show(); a[2].show(); } });
  say('在 1 那里剪断：平均误差只剩 0.002，准了 25 倍。', { '剪断': () => { t.focus('limit  1.0'); b[0].show(); b[1].show(); }, '0.002': () => b[2].show(), '25 倍': () => b[2].pop() });
  say('代价是 25.4 变成了 1：牺牲一个，换来 9999 个。', { '变成': () => { H[3].show(); a[3].show(); b[3].show(); }, '牺牲': () => b[3].to({ fill: RED[1], stroke: RED[0] }).pop() });
  const P = [['99.9%', '剪得太多：重要的数也没了', RED], ['99.99%', '最好', SPM], ['99.999%', '剪得太少：一格还是太大', RED]];
  const k = P.map(([p, s, pal], i) => box(430 + i * 530, 850, 500, 110, p, pal, { size: 42, sub: s }));
  say('那保留多少最好？99.9% 剪得太多，重要的数也没了。', { '99.9%': () => k[0].show() });
  say('99.999% 又剪得太少。试下来，99.99% 最好。', { '99.999%': () => k[2].show(), '99.99%': () => k[1].show().pop(0.3) });
  say('这个数是实验试出来的。结果，困惑度降到 53.6。', { '试出来': () => k[1].pop(), '53.6': () => { hide(H, a, b); big(960, 650, '困惑度：70 → 53.6', { size: 90, color: SPM[0] }).show().pop(); } });
});

// ------------------------------------------------------------------ 24
scene('全部放在一起', () => {
  heading('GPT-2 的困惑度（柱子长度按对数画）', { on: true });
  const R = [['float32', 54.06, SPM], ['int8：每个值一个 scale', 102751.71, RED], ['+ 每个特征一个 scale', 318.46, GOLD], ['+ 输出层居中', 70.06, VPU], ['+ GELU 前后截断', 53.56, SPM]];
  const X = 600, Y = i => 250 + i * 110;
  const rows = R.map(([s, v, pal], i) => {
    const w = 1000 * Math.log10(v) / Math.log10(102751.71);
    const n = label(X - 30, Y(i), s, { anchor: 'end', size: 34, color: INK });
    const g = grower(X, Y(i), 70, pal);
    const t = label(X + w + 24, Y(i), v.toLocaleString('en-US', { minimumFractionDigits: 2 }), { anchor: 'start', size: 40, color: INK, weight: 700 });
    return { on: () => { n.show(); g.to(w, 0.8); t.show(0.3, 0.6); }, t, g };
  });
  say('三个办法放在一起看。原版 float32 是 54.06。', { '54.06': () => rows[0].on() });
  say('直接量化，是十万多。', { '十万': () => rows[1].on() });
  say('每个特征一个 scale，318。输出层居中，70。GELU 截断，53.56。', { '318#1': () => rows[2].on(), '70#1': () => rows[3].on(), '53.56': () => rows[4].on() });
  const q = big(960, 830, 'int8 比 float32 还低？差 0.5，在误差范围内', { size: 44 });
  const a = big(960, 910, '正确的说法：量不出差别', { size: 50, color: MXU[0] });
  say('最后的 int8 甚至比 float32 低一点。难道 int8 更聪明？', { '低一点': () => { rows[0].t.pop(); rows[4].t.pop(); } });
  say('不是。只量了约 3000 个 token，这点差距是误差，应该说量不出差别。', { '3000#1': () => q.show(), '量不出': () => a.show().pop() });
  hide(q, a);
  const m = table(510, 790, [600, 300], [['mini GPT', '困惑度'], ['float32 / 直接 int8', '4.04 / 4.10'], ['每个特征一个 scale', '4.06']], { size: 34, h: 56 });
  say('mini GPT 没有巨人：直接量化是 4.10，原版 4.04，本来就很好。', { '没有巨人': () => m.lines[0].show(), '4.10': () => m.lines[1].show(), '本来': () => m.lines[2].show() });
});

// ------------------------------------------------------------------ 25
scene('在芯片上写字', () => {
  const first = part(() => {
  heading('三个修理都打开，编译到芯片', { on: true });
  const t = terminal(OUT, 'prefill 2562960', 'prefill 2562960', { x: 180, y: 200, width: 1560, size: 34, title: RUN + '   （第 8 段）' });
  const t2 = terminal(OUT, 'bit-exact with the interpreter', 'bit-exact with the interpreter', { x: 180, y: 730, width: 1560, size: 34, title: '同一段输出的最后一行' });
  say('现在上芯片。第 20 章的两个程序，prefill 读提示词，decode 一次写一个。', { 'prefill': () => { t.show(); t.reveal('prefill 2562960'); } });
  const good = ["The capital of France is Paris's largest city, and the other two cities", 'are in the heart of the French metropolitan area, where the main highways', 'are. There are also several metro networks that connect the cities.', 'But the largest'];
  const panel = box(960, 565, 1560, 290, '', SPM);
  const g = good.map((s, i) => text(220, 465 + i * 66, s, { size: 32, mono: true, anchor: 'start' }));
  say('它写出了通顺的英文。内容不一定可靠，但 GPT-2 本来就是这个水平。', { '通顺': () => { panel.show(); showAll(g, 0.5); }, '可靠': () => panel.pop() });
  const c = big(960, 915, '和整数解释器逐位一致：5 / 5', { size: 40, color: SPM[0] });
  say('而且和整数解释器逐位比较，5 个位置全部一致。', { '逐位': () => { t2.show(); t2.reveal('bit-exact'); }, '全部一致': () => c.show() });
});
  first.hide();

  // 代价是多少？
  heading('代价：几乎为零').show();
  const l = [big(520, 300, 'decode 修理前', { anchor: 'end', size: 38 }), big(520, 430, 'decode 修理后', { anchor: 'end', size: 38 })];
  const a = grower(560, 300, 80, GRAY), b = grower(560, 430, 80, SPM);
  const va = number(1700, 300, 0, { size: 40, anchor: 'start' }), vb = number(1700, 430, 0, { size: 40, anchor: 'start' });
  say('代价呢？decode 从 2165359 个周期，变成 2168337 个。', { '2165359#1': () => { l[0].show(); a.to(1100); va.show().to({ value: 2165359 }, 0.8); }, '2168337#1': () => { l[1].show(); b.to(1100 * 2168337 / 2165359); vb.show().to({ value: 2168337 }, 0.8); } });
  const p = big(960, 610, '+0.14%', { size: 130, color: SPM[0] });
  const why = label(960, 725, '多出来的，就是读那几张小表的时间', { size: 38 });
  say('只多了 0.14%，就是读那几张小表的时间。', { '0.14%': () => p.show().pop(), '小表': () => why.show() });
  const m = box(960, 830, 1200, 100, '模型 126 MB，只有 float32 的四分之一', DRAM, { size: 44 });
  say('模型大小是 126 MB，只有 float32 版本的四分之一。', { '126#1': () => m.show(), '四分之一': () => m.pop() });
});

// ------------------------------------------------------------------ 27
scene('还有哪些不完美？', () => {
  const first = part(() => {
  heading('诚实地说：注意力仍然是 int8', { on: true });
  const g = Array.from({ length: 100 }, (_, i) => box(300 + (i % 10) * 46, 260 + Math.floor(i / 10) * 46, 40, 40, '', GOLD, { r: 5, sw: 2 }));
  const l = label(507, 760, '100 个注意力比例', { size: 34 });
  const a = big(1320, 300, 'softmax 的输出：一格 = 1/127', { size: 44 });
  say('还有一个不完美的地方。softmax 的输出还是 int8，一格是 127 分之一。', { 'softmax': () => { showAll(g, 0.008); l.show(); }, '一格': () => a.show() });
  const b = label(1320, 390, '文章越长，每个 token 分到的越少；不到半格就变成 0', { size: 34, color: INK });
  say('文章越长，每个 token 分到的越少，不到半格就变成 0。', { '半格': () => b.show() });
  const c = big(1320, 520, '83% 的数变成 0', { size: 56, color: RED[0] });
  const d = big(1320, 620, '它们加起来只占 6% 的注意力', { size: 44, color: SPM[0] });
  say('实测 83% 的数变成 0，可是它们加起来只占 6% 的注意力。', { '83%': () => { c.show(); g.forEach((e, i) => { if ((i * 37) % 100 < 83) e.to({ fill: GRAY[1], stroke: LINE }, 0.3, i * 0.008); }); }, '6%': () => d.show().pop() });
  const e = label(1320, 760, '要处理几千个 token，就该改用 16 位输出', { size: 36, color: INK });
  say('但如果要处理几千个 token 的长文章，就应该改用 16 位。', { '16 位': () => e.show() });
});
  first.hide();

  // 真实世界的做法
  heading('大家用的办法，想法很像').show();
  const tb = table(150, 230, [460, 620, 540], [['方法', '想法', '和我们的关系'], ['SmoothQuant', '把激活值的 scale 移到权重里', '像 MatMul 的做法'], ['LLM.int8()', '巨人特征另用 float16 计算', '我们全部用 int8'], ['GPTQ、AWQ', '权重压到 4 位，激活保持浮点', '适合内存不够时'], ['截断校准（percentile、KL）', '放弃最罕见的数', '像修理三']], { size: 34, h: 106 });
  tb.lines[0].show();
  say('这些想法，业界也在用。SmoothQuant 把 scale 移到权重里，和我们很像。', { 'SmoothQuant': () => { tb.lines[1].show(); tb.mark(1)(); } });
  say('LLM.int8 把巨人单独用浮点算；GPTQ 和 AWQ 把权重压到 4 位。', { '巨人': () => { tb.lines[2].show(); tb.mark(2)(); }, '压到': () => { tb.lines[3].show(); tb.mark(3)(); } });
  say('截断校准，就是我们的第三个修理。', { '截断': () => { tb.lines[4].show(); tb.mark(4)(); } });
});

// ------------------------------------------------------------------ 29
mistakesScene('做量化实验，这几个错误很常见。', [
  ['只看生成的句子判断好坏', '运气好时看起来没问题 → 用困惑度，量很多 token', '第一，只看生成的句子。运气好时看不出问题，要量很多 token。', '运气'],
  ['用测试文章来校准', '数字漂亮但不公平 → 校准用 valid，量测用 test', '第二，拿测试的文章来校准。数字好看，但是不公平。', '数字好看'],
  ['权重先量化，再乘 scale', '误差很大 → 先乘 scale，再量化', '第三，权重先量化再乘 scale。误差会很大，顺序要反过来。', '误差'],
  ['困惑度低了一点就说「更好」', '可能只是误差 → 多量一些文字再下结论', '第四，困惑度低了一点点就说更好。那可能只是误差。', '可能'],
]);

// ------------------------------------------------------------------ 30
quizScene(() => {
  heading('权重 [4, 10]，输入 [0.2, 50]，scale [0.01, 1]', { on: true });
  const w = ['4', '10'].map((v, i) => cell(860 + i * 220, 290, v, MXU, { on: true }));
  const x = ['0.2', '50'].map((v, i) => cell(860 + i * 220, 420, v, DRAM, { on: true }));
  label(700, 290, '权重', { anchor: 'end', on: true }); label(700, 420, '输入', { anchor: 'end', on: true });
  const q = big(960, 560, '吸收 scale 以后的权重和 int8 输入是什么？点积对吗？', { size: 40 });
  say('动动脑。权重是 4 和 10，输入是 0.2 和 50。', { '权重': () => w.forEach((e, i) => e.pop(i * 0.2)), '输入': () => x.forEach((e, i) => e.pop(i * 0.2)) });
  say('两个特征的 scale 是 0.01 和 1。新的权重和整数输入是什么？', { '新的': () => q.show() });
  return q;
}, q => {
  q.hide();
  const w = big(960, 600, '新权重：4 × 0.01 = 0.04，10 × 1 = 10', { size: 46, color: MXU[0] });
  const x = big(960, 690, 'int8 输入：0.2 ÷ 0.01 = 20，50 ÷ 1 = 50', { size: 46, color: VPU[0] });
  const a = big(960, 800, '0.04 × 20 + 10 × 50 = 500.8', { size: 56 });
  const b = big(960, 895, '原来：4 × 0.2 + 10 × 50 = 500.8，一致', { size: 46, color: SPM[0] });
  say('权重乘上 scale，变成 0.04 和 10。', { '0.04': () => w.show() });
  say('输入除以 scale，变成 20 和 50。', { '20#1': () => x.show() });
  say('点积是 0.8 加 500，等于 500.8。和原来一模一样。', { '0.8': () => a.show(), '一模一样': () => b.show() });
});

// ------------------------------------------------------------------ 31
summaryScene([
  ['困惑度：平均在几个里面乱猜，越小越好', '总结。第一，困惑度是平均在几个选择里乱猜，越小越好。'],
  ['少数特征特别大，共用一个 scale 会毁掉其他特征', '第二，语言模型有巨人特征，共用一个 scale，其他数就全没了。'],
  ['每个特征一个 scale：藏进权重和表里', '第三，每个特征自己的 scale，可以藏进权重和表里。'],
  ['输出层先居中；GELU 前后剪掉万分之一', '第四，输出层先居中，GELU 前后剪掉万分之一。'],
  ['结果：和 float32 量不出差别，周期只多 0.14%', '第五，结果和 float32 量不出差别，周期只多 0.14%。'],
], ['下一章：性能分析与总结', '下一章，也是这一部分的总结：看看性能花在哪里。']);
