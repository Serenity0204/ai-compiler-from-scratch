// Chapter 15: the parts of a GPT.
// uses: steps/ch15_transformer/tiny_gpt.cpp, steps/ch15_transformer/images/ch15_family.svg, ./build/ch15_transformer
'use strict';
window.CHAPTER = 'TinyNPU · 第 15 章 Transformer 全景';

const DIR = 'steps/ch15_transformer/', SRC = DIR + 'tiny_gpt.cpp', OUT = './build/ch15_transformer';
const WORDS = ['今天', '下雨', '，', '天气', '很'], IDS = [0, 7, 14, 2, 3];
const label = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 32, color: SOFT }, o));
const big = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 42, weight: 700 }, o));
const tok = (x, y, s, o = {}) => box(x, y, o.w || 150, o.h || 90, s, o.pal || GRAY, Object.assign({ size: 40 }, o));
const vec = (x, y, values, { w = 100, h = 70, size = 32, pal = GRAY, gap = 10, on = false } = {}) =>
  values.map((v, i) => box(x + i * (w + gap), y, w, h, v, pal, { size, r: 8, sw: 2.5, on }));
const fly = (str, from, to, pal, delay = 0, o = {}) => {
  const b = box(from[0], from[1], o.w || 90, o.h || 60, str, pal, { size: o.size || 30, r: 8 });
  b.to({ o: 1 }, 0.1, delay).to({ x: to[0], y: to[1] }, 0.7, delay + 0.05).to({ o: 0 }, 0.15, delay + 0.75);
  return b;
};
const show = (...list) => () => showAll(list.flat(2), 0.1);
const hide = (...list) => hideAll(list.flat(3));
const frame = (x, y, w, h, pal = DMA) => { const b = box(x, y, w, h, '', pal, { sw: 7 }); b.node.firstChild.setAttribute('fill-opacity', 0); return b; };
const heat = v => v > 0 ? GOLD : VPU;

// The map at the top of the screen. It grows while the chapter goes on: unknown parts are question marks.
const PARTS = [['Token', 200, DRAM], ['Embedding', 440, GOLD], ['+ 位置', 680, GOLD], ['Attention', 985, MXU], ['FFN', 1190, VPU], ['打分', 1520, SPM], ['选词', 1740, SPM]];
function road(known, current = -1) {
  box(1125, 125, 510, 74, '', GRAY, { dash: '10 8', on: true }).node.firstChild.setAttribute('fill-opacity', 0);
  label(1330, 135, '×N', { size: 28, on: true });
  const b = PARTS.map(([name, x, pal], i) => box(x, 125, 180, 54, i < known ? name : '？', i < known ? pal : GRAY, { size: 28, solid: i === current, on: true }));
  [[292, 346], [532, 588], [772, 866], [1384, 1426], [1612, 1646]].forEach(([a, c]) => arrow([[a, 125], [c, 125]], { p: 1, width: 4, head: 14 }));
  return { boxes: b, learn: i => { b[i].to({ label: PARTS[i][0], fill: PARTS[i][2][0], stroke: PARTS[i][2][0], ink: '#FFFFFF' }, 0.3).pop(); } };
}
const title = s => heading(s, { y: 230, on: true, size: 46 });

// ------------------------------------------------------------------ 1
scene('开场', () => {
  const t = text(960, 250, 'Transformer 全景', { size: 112, weight: 700, on: true });
  const sub = text(960, 350, 'GPT 是由什么组成的？', { size: 46, color: SOFT, on: true });
  const out = ['今天', '下雨', '，', '天气', '很', '冷', '，', '我', '想', '喝', '热汤', '。'].map((w, i) => box(245 + i * 130, 540, 120, 90, w, i ? GRAY : DMA, { size: 36 }));
  const no = ['不碰编译器', '不碰芯片'].map((s, i) => box(660 + i * 600, 600, 460, 120, s, GRAY, { size: 44 }));
  const yes = box(960, 790, 700, 120, '只用最普通的 C++', MXU, { size: 46, solid: true });
  say('大家好，这是第 15 章，进阶篇从这里开始。先看一段话。', { '进阶篇': () => sub.pop() });
  say('给它一个开头：今天。后面的词，全是一个小 GPT 自己写的。', {
    '今天': () => out[0].show(), '后面': () => out.slice(1).forEach((b, i) => b.show(0.2, i * 0.22)),
  });
  say('下雨，所以冷，冷就想喝热汤。前后对得上。', { '下雨': () => paint(out[1], VPU), '所以冷': () => paint(out[5], VPU).pop(), '热汤': () => paint(out[10], VPU).pop() });
  const have = [box(520, 750, 440, 110, 'MLP、CNN：能编译', SPM, { size: 38 }), box(1400, 750, 440, 110, 'GPT：还不会', RED, { size: 38 })];
  const ar = arrow([[750, 750], [1170, 750]]);
  say('前面的编译器，能编译 MLP 和 CNN。', { '编译器': () => have[0].show() });
  say('进阶篇的目标，是让同一个编译器学会 GPT。', { '同一个': () => ar.to({ p: 1 }, 0.8), 'GPT': () => have[1].show() });
  say('可是编译一个模型之前，得先知道里面有什么。所以今天只用普通的 C++。', { '里面': () => have[1].to({ label: 'GPT：里面有什么？' }, 0.01).pop(), '所以': () => { hide(out, have, ar); no.forEach((b, i) => b.show(0.4, i * 0.2)); yes.show(0.4, 0.6); } });
});

// ------------------------------------------------------------------ 2
scene('GPT 只做一件事', () => {
  heading('GPT 只会做一件事：猜下一个词', { on: true });
  const xs = i => 180 + i * 180, Y = 300;
  const t = ['今天', '天气', '很', '好', '。'].map((w, i) => tok(xs(i), Y, w, { w: 160, on: i === 0 }));
  const model = box(480, 640, 360, 190, 'GPT', MXU, { size: 72, solid: true });
  const P = [['好', 59], ['热', 21], ['冷', 20]];
  const names = P.map(([w], i) => big(930, 550 + i * 100, w, { size: 44 }));
  const bars = P.map(([, p], i) => bar(990, 550 + i * 100, 620, p, 59, i ? GRAY : SPM, { unit: '%', size: 36 }));
  const a1 = arrow([[480, 370], [480, 535]]), a2 = arrow([[670, 640], [860, 640]]);
  say('GPT 只做一件事：猜下一个词。', { '只做': () => model.show().pop() });
  t.slice(1, 3).forEach(e => e.hide(0));
  say('比如给它这三个词：今天，天气，很。', { '今天': () => t[0].pop(), '天气': () => t[1].show(), '很': () => { t[2].show(); a1.to({ p: 1 }); } });
  say('它给出的是一张概率表：每个词接在后面的可能性。', { '概率表': () => { a2.to({ p: 1 }); names.forEach(e => e.show()); } });
  say('好，59%。热，21%。冷，20%。', { '好': () => bars[0].grow(0.6), '热': () => bars[1].grow(0.6), '冷': () => bars[2].grow(0.6) });
  say('我们选一个词，比如好，把它接到句子后面。', { '选一个': () => names[0].pop(), '接到': () => { fly('好', [930, 550], [xs(3), Y], SPM, 0, { w: 160, h: 90, size: 40 }); t[3].show(0.2, 0.8); } });
  const loop = arrow([[xs(3), 355], [xs(3), 440], [480, 440], [480, 535]], { color: DMA[0], width: 8, head: 26 });
  say('然后把变长的句子，重新送进去，再猜一次。', { '重新': () => { a1.hide(); loop.to({ p: 1 }, 1); }, '再猜': () => { model.pop(); hide(names); bars.forEach(b => b.hide()); } });
  const dot = big(990, 640, '下一个：。', { size: 52, color: SPM[0] });
  say('这次猜出来的是句号，一句话就写完了。', { '句号': () => { dot.show(); t[4].show(0.3, 0.5); } });
  hide(model, a2, loop, dot);
  const rows = [1, 2, 3, 4].map(n => ({ in: ['今天', '天气', '很', '好'].slice(0, n).map((w, i) => box(460 + i * 170, 420 + n * 100, 150, 76, w, GRAY, { size: 34 })), ar: arrow([[1180, 420 + n * 100], [1300, 420 + n * 100]]), out: box(1420, 420 + n * 100, 150, 76, ['天气', '很', '好', '。'][n - 1], SPM, { size: 34, solid: true }) }));
  say('它就这样一个词一个词往外写，自己的输出又变成输入，这叫自回归。', { '一个词': () => rows.forEach((r, i) => { showAll(r.in); r.ar.to({ p: 1 }, 0.3, i * 0.5 + 0.3); r.out.show(0.3, i * 0.5 + 0.6); }), '又变成': () => rows.slice(1).forEach((r, i) => r.in[i + 1].to({ fill: SPM[1], stroke: SPM[0] }).pop()), '自回归': () => big(960, 920, '自回归（autoregressive）', { size: 40, color: MXU[0] }).show() });
});

// ------------------------------------------------------------------ 3
scene('我们的小模型', () => {
  heading('tiny GPT：很小，但结构和 GPT-2 一样', { on: true });
  const t = table(380, 220, [520, 300, 340], [['', 'tiny GPT', 'GPT-2（最小版）'], ['认得几个词', '16', '50,257'], ['一次最多读几个词', '12', '1,024'], ['每个词用几个数字表示', '8', '768'], ['几个头', '2', '12'], ['叠几层 Block', '2', '12'], ['参数', '1,984', '124,439,808']], { size: 36, h: 86, align: ['', 'end', 'end'] });
  t.lines[0].show();
  say('我们用的小模型，叫 tiny GPT，是真的训练过的。', { 'tiny': () => t.lines[0].pop() });
  say('它只学过关于天气的句子，只认得 16 个词，一次最多读 12 个词。', { '16 个': () => { t.lines[1].show(); t.mark(1)(); }, '12 个': () => { t.lines[2].show(); t.mark(2)(); } });
  say('每个词用 8 个数字表示，参数只有 1984 个。参数就是训练学出来的数。', { '8': () => { t.lines[3].show(); t.mark(3)(); showAll(t.lines.slice(4, 6)); }, '参数': () => { t.lines[6].show(); t.mark(6)(); } });
  const same = big(960, 900, '架构相同，只是每个尺寸都小', { size: 44, color: SPM[0] });
  say('GPT-2 有 1 亿多个，但结构一样。', { '1 亿': () => t.lines[6].pop(), '一样': () => { t.unmark(); same.show().pop(); } });
});

// ------------------------------------------------------------------ 4
scene('完整的地图', () => {
  heading('整个 GPT，分成三段', { on: true });
  const zone = (x, w, name, pal) => { const b = box(x, 560, w, 460, '', pal, { dash: '12 8' }); return [b, big(x, 290, name, { color: pal[0] })]; };
  const z = [zone(350, 520, '进去', GOLD), zone(970, 640, '中间', MXU), zone(1585, 500, '出来', SPM)];
  const i1 = ['Token', 'Embedding', '位置'].map((s, i) => box(350, 420 + i * 140, 360, 90, s, i ? GOLD : DRAM, { size: 40 }));
  const stack = [2, 1, 0].map(k => box(970 + k * 22, 560 - k * 22, 500, 330, '', MXU, {}));
  const i2 = [box(970, 480, 380, 100, 'Attention', MXU, { size: 44, solid: true }), box(970, 630, 380, 100, 'FFN', VPU, { size: 44, solid: true })];
  const i3 = ['打分', '选一个词'].map((s, i) => box(1585, 480 + i * 160, 340, 100, s, SPM, { size: 42 }));
  say('先看一眼地图。看不懂没关系，等一下逐个拆开。', { '地图': () => z.forEach((c, i) => showAll(c, 0.1)) });
  say('第一段，进去：把文字变成数字。要用到切词，向量，还有位置。', { '进去': () => z[0][1].pop(), '切词': () => i1[0].show(), '向量': () => i1[1].show(), '位置': () => i1[2].show() });
  say('第二段，中间：叠很多层 Block，里面是 attention 和 FFN。', { '中间': () => z[1][1].pop(), '很多层': () => showAll(stack, 0.25), 'attention': () => i2[0].show(), 'FFN': () => i2[1].show() });
  say('第三段，出来：给每个词打分，再选一个词。', { '出来': () => z[2][1].pop(), '打分': () => i3[0].show(), '选一个': () => i3[1].show() });
  const s = WORDS.map((w, i) => tok(530 + i * 215, 890, w, { w: 190, h: 80 }));
  say('我们请一句话当向导：今天下雨，天气很。让它走完全程。', { '今天下雨': () => s.forEach((b, i) => b.show(0.3, i * 0.2)), '走完': () => s.forEach(b => b.to({ fill: DMA[1], stroke: DMA[0] })) });
});

// ------------------------------------------------------------------ 5
scene('Token：切成小块', () => {
  const m = road(0);
  title('第一步：把文字切成小块');
  const whole = box(960, 390, 620, 110, '今天下雨，天气很', DMA, { size: 52 });
  const xs = i => 520 + i * 220;
  const t = WORDS.map((w, i) => tok(960, 390, w, { w: 180, h: 100, size: 46, pal: DMA }));
  const id = IDS.map((v, i) => box(xs(i), 560, 140, 90, v, DRAM, { size: 46, solid: true }));
  const ar = IDS.map((v, i) => arrow([[xs(i), 448], [xs(i), 508]]));
  say('电脑只认得数字，所以先把文字切成小块，每一块叫一个 token。', { '文字': () => whole.show(), '切成': () => { whole.hide(); t.forEach((b, i) => b.show(0.1).to({ x: xs(i) }, 0.7)); }, 'token': () => { m.learn(0); t.forEach((b, i) => b.pop(i * 0.1)); } });
  say('我们这句话切成 5 块，编号是 0，7，14，2，3。标点也算一个 token。', {
    '编号': () => id.forEach((b, i) => { ar[i].to({ p: 1 }, 0.3, i * 0.3); b.show(0.3, i * 0.3 + 0.2); }), '标点': () => { paint(t[2], GOLD); t[2].pop(); },
  });
  const V = ['今天', '明天', '天气', '很', '好', '冷', '热', '下雨', '出太阳', '我', '想', '喝', '热汤', '冰水', '，', '。'];
  const vl = label(960, 680, '词汇表（vocabulary）：全部认得的 token', { size: 34 });
  const voc = V.map((w, i) => box(230 + (i % 8) * 208, 760 + Math.floor(i / 8) * 130, 190, 76, w, GRAY, { size: 34 }));
  const num = V.map((w, i) => label(230 + (i % 8) * 208, 825 + Math.floor(i / 8) * 130, i, { size: 26 }));
  say('全部认得的 token 叫词汇表，我们只有 16 个。编号只是名字。', { '词汇表': () => { vl.show(); showAll(voc, 0.04); showAll(num, 0.04); }, '名字': () => IDS.forEach((v, i) => { paint(voc[v], DMA, 0.3); voc[v].pop(i * 0.15); }) });
  hide(vl, voc, num, t, id, ar);
  const h = ['切法', '切 lowest', '好处和坏处'];
  const rows = [['一个字母一块', 'l o w e s t', '词汇表小，句子很长'], ['一个词一块', 'lowest', '句子短，新词不认得'], ['子词（BPE）', 'low est', '居中，什么词都拼得出']];
  const tb = table(240, 320, [400, 360, 680], [h, ...rows], { size: 36, h: 92 });
  say('怎么切呢？常见的有三种。', { '三种': () => tb.lines[0].show() });
  say('一个字母一块，词汇表小，可是句子太长。', { '一个字母': () => { tb.lines[1].show(); tb.mark(1)(); } });
  say('一个词一块，句子短，可是新词不认得。', { '一个词': () => { tb.lines[2].show(); tb.mark(2)(); } });
  say('第三种叫子词，也叫 BPE，真正的 GPT 用它。', { '子词': () => { tb.lines[3].show(); tb.mark(3)(); } });
  const note = big(960, 800, '本章：一个词一块（最容易看懂）　　BPE：第 21 章自己写', { size: 38, color: MXU[0] });
  say('本章用一个词一块，BPE 到第 21 章再写。', { '一个词': () => { tb.mark(2)(); note.show(); }, '21 章': () => note.pop() });
});

// ------------------------------------------------------------------ 6
scene('Embedding：编号换成向量', () => {
  const m = road(1);
  title('第二步：把编号换成向量');
  const a = tok(560, 400, '很 = 3', { w: 260, h: 110, size: 48 }), b = tok(1360, 400, '冷 = 5', { w: 260, h: 110, size: 48 });
  const q = big(960, 400, '像不像？', { size: 48, color: RED[0] });
  say('可是编号没法比较：3 号和 5 号像不像？', { '3 号': () => a.show(), '5 号': () => b.show(), '像不像': () => q.show() });
  const who = ['身高 170', '体重 60', '年龄 20'].map((s, i) => box(620 + i * 340, 590, 300, 100, s, GOLD, { size: 42 }));
  const wl = label(960, 710, '描述一个人：几个数字放在一起（示意）', { size: 34 });
  say('办法是：用一串数字来描述一个词，这串数字叫向量。', { '一串数字': () => q.to({ str: '用一串数字来描述', color: SPM[0] }, 0.2), '向量': () => q.pop() });
  say('就像描述一个人：身高，体重，年龄。数字越接近，人越像。', { '身高': () => { who[0].show(); wl.show(); }, '体重': () => who[1].show(), '年龄': () => who[2].show(), '越接近': () => who.forEach(e => e.pop()) });
  hide(a, b, q, who, wl);
  const R = [['0 今天', ['-0.50', '-0.95', '-0.53', '0.05', '0.30', '0.52', '-0.39', '-1.76']], ['1 明天', ['-0.16', '-0.95', '0.10', '0.59', '-0.07', '1.03', '0.85', '-0.34']], ['2 天气', ['-1.52', '-1.32', '0.26', '1.61', '0.22', '-1.41', '-0.13', '1.66']], ['3 很', ['1.17', '-0.70', '-0.52', '-0.49', '1.50', '1.68', '1.54', '-0.75']]];
  const names = R.map(([n], i) => label(330, 370 + i * 82, n, { size: 36, anchor: 'end' }));
  const rows = R.map(([, v], i) => vec(430, 370 + i * 82, v, { w: 140, h: 70, gap: 14 }));
  const more = label(960, 700, '……一共 16 行，每行 8 个数字', { size: 32 });
  say('做法很简单：一张大表，每个词占一行，一行 8 个数字。', { '大表': () => names.forEach(e => e.show()), '一行#2': () => { rows.forEach((r, i) => showAll(r, 0.03)); more.show(); } });
  const mark = frame(960, 370, 1420, 80);
  say('很这个词编号是 3，就去拿第 3 行。编号从 0 开始数。', { '编号': () => mark.show(), '第 3': () => mark.to({ y: 370 + 3 * 82 }, 0.6), '从 0': () => names[0].to({ color: RED[0] }).pop() });
  const out = vec(430, 870, R[3][1], { w: 140, h: 80, gap: 14, pal: GOLD });
  const ol = label(330, 870, '很 的向量', { size: 36, anchor: 'end' });
  say('拿出来就是它的向量：只查表，不做乘法。这叫 embedding，表里的数靠训练。', { '拿出来': () => { out.forEach(c => { c.to({ y: 370 + 3 * 82 }, 0.01).show(0.1).to({ y: 870 }, 0.9, 0.1); }); ol.show(0.3, 0.8); }, '查表': () => m.learn(1), 'embedding': () => m.boxes[1].pop(), '训练': () => rows.forEach(r => r.forEach((c, i) => c.pop(i * 0.05))) });
});

// ------------------------------------------------------------------ 7
scene('位置：谁在前，谁在后', () => {
  const m = road(2);
  title('第三步：还要知道谁在前面');
  const row = (y, w) => w.map((s, i) => tok(720 + i * 240, y, s, { w: 200, h: 100, size: 52, pal: s === '狗' ? DMA : s === '人' ? VPU : GRAY }));
  const a = row(400, ['狗', '咬', '人']), b = row(560, ['狗', '咬', '人']);
  const ne = big(960, 700, '三个词一样，意思完全不同', { color: RED[0] });
  say('还差一件事。狗咬人和人咬狗，用的是同样三个词。', { '狗咬人': () => showAll(a, 0.15), '人咬狗': () => { b.forEach(e => e.show()); b[0].to({ x: 1200 }, 0.9, 0.3); b[2].to({ x: 720 }, 0.9, 0.3); } });
  say('意思完全不同。可是 attention 只比较内容，分不出先后。', { '完全不同': () => ne.show(), '分不出': () => ne.to({ str: '只比较内容的话，分不出先后' }, 0.01).pop() });
  hide(a, b, ne);
  const L = ['词的意思', '第 4 个位置', '相加'], Y = i => 390 + i * 140;
  const lab = L.map((s, i) => label(640, Y(i), s, { size: 40, anchor: 'end' }));
  const v = [['0.5', '2.0'], ['0.1', '-0.2'], ['0.6', '1.8']].map((r, i) => vec(820, Y(i), r, { w: 200, h: 100, size: 50, gap: 30, pal: [GOLD, VPU, SPM][i] }));
  const ln = arrow([[690, 600], [1150, 600]], { width: 4, head: 2 });
  say('所以再准备第二张表，每个位置一行，把它加到词向量上。', { '第二张表': () => { lab[1].show(); showAll(v[1]); } });
  say('用小数字算一下。词的意思是 0.5 和 2.0，位置是 0.1 和负 0.2。', { '0.5': () => { lab[0].show(); showAll(v[0], 0.4); }, '位置是': () => v[1].forEach((c, i) => c.pop(i * 0.6)) });
  const both = big(1540, Y(2), '是什么 + 在哪里', { size: 40, color: SPM[0] });
  say('对应相加，得到 0.6 和 1.8：是什么词、在哪里，都记住了。', { '对应': () => { lab[2].show(); ln.to({ p: 1 }, 0.4); }, '0.6': () => { fly('0.5', [820, Y(0)], [820, Y(2)], GOLD); fly('0.1', [820, Y(1)], [820, Y(2)], VPU); v[2][0].show(0.2, 0.7); }, '1.8': () => { fly('2.0', [1050, Y(0)], [1050, Y(2)], GOLD); fly('-0.2', [1050, Y(1)], [1050, Y(2)], VPU); v[2][1].show(0.2, 0.7); }, '是什么': () => both.show() });
  hide(lab, v, ln, both);
  const POS4 = ['1.78', '-1.31', '-0.13', '-0.69', '2.54', '1.04', '2.16', '-0.32'];
  const W = ['1.17', '-0.70', '-0.52', '-0.49', '1.50', '1.68', '1.54', '-0.75'];
  const p = vec(430, 420, W, { w: 140, h: 80, gap: 14, pal: GOLD });
  const pl = label(330, 420, '很', { size: 40, anchor: 'end' });
  say('真实模型里，很加上位置 4，8 个数字就变成了这样。', { '真实': () => { showAll(p, 0.05); pl.show(); }, '位置 4': () => pl.to({ str: '很 + 位置 4' }, 0.01).pop(), '变成': () => p.forEach((c, i) => c.to({ label: POS4[i], fill: SPM[1], stroke: SPM[0] }, 0.01, i * 0.12).pop(i * 0.12)) });
  hide(p, pl);
  const grid = WORDS.map((w, i) => ({ t: label(520, 350 + i * 84, w, { size: 38, anchor: 'end' }), c: Array.from({ length: 8 }, (_, j) => box(600 + j * 110, 350 + i * 84, 96, 70, '', GOLD, { r: 6 })) }));
  const shape = big(960, 830, '5 个词 × 每个词 8 个数字', { size: 44, color: MXU[0] });
  say('5 个词都这样做，就得到一张表：5 行，每行 8 个数字。', { '5 个词': () => grid.forEach((g, i) => { g.t.show(0.3, i * 0.2); g.c.forEach((c, j) => c.show(0.2, i * 0.2 + j * 0.03)); }), '5 行': () => shape.show() });
  say('之后每一层，形状都不变，变的只是数字。', { '形状': () => shape.pop(), '数字': () => grid.forEach((g, i) => g.c.forEach((c, j) => c.to({ fill: (i + j) % 2 ? SPM[1] : MXU[1], stroke: (i + j) % 2 ? SPM[0] : MXU[0] }, 0.4, (i + j) * 0.08))) });
  const ctx = big(960, 920, '位置表有 12 行 → 上下文长度 12（GPT-2：1,024）', { size: 36 });
  say('位置表有 12 行，所以一次最多读 12 个词，这叫上下文长度。', { '12 行': () => { ctx.show(); m.learn(2); }, '上下文': () => ctx.pop() });
});

// ------------------------------------------------------------------ 8
scene('Attention：回头看', () => {
  const m = road(3, 3);
  title('Block 的第一个零件：Attention');
  const xs = i => 400 + i * 280;
  const t = WORDS.map((w, i) => tok(xs(i), 760, w, { w: 200, h: 100, size: 48, on: true }));
  const q = big(xs(4) + 190, 760, '＿？', { size: 52, color: RED[0] });
  say('现在进入 Block。最重要的零件是 attention。', { 'attention': () => m.learn(3) });
  say('看我们的句子。如果只看很这一个字，根本不知道后面该接什么。', { '很': () => { t.slice(0, 4).forEach(e => e.to({ o: 0.2 })); paint(t[4], DMA); }, '不知道': () => q.show() });
  say('要回头看到下雨，才知道该接冷。', { '下雨': () => { t[1].to({ o: 1 }); paint(t[1], VPU); t[1].pop(); }, '接冷': () => q.to({ str: '冷', color: VPU[0] }, 0.01).pop() });
  t.forEach(e => e.to({ o: 1 }));
  const P = [4, 80, 4, 11, 2];
  const arcs = P.map((p, i) => arrow(i < 4 ? [[xs(4) - 40 + i * 12, 708], [xs(4) - 40 + i * 12, 640 - (3 - i) * 36], [xs(i), 640 - (3 - i) * 36], [xs(i), 706]] : [[xs(4) + 20, 708], [xs(4) + 20, 660], [xs(4) + 80, 660], [xs(4) + 80, 706]], { color: MXU[0], width: 3 + p / 6, head: 18 + p / 6 }));
  say('attention 让每个词回头看别的词，挑出重要的内容拿过来。', { '回头看': () => arcs.forEach((a, i) => a.to({ p: 1 }, 0.8, i * 0.1)), '重要': () => t.forEach((b, i) => b.pop(i * 0.1)), '拿过来': () => fly('内容', [xs(1), 760], [xs(4), 760], VPU, 0, { w: 140 }) });
  const bars = P.map((p, i) => { const h = p * 3; const b = box(xs(i), 930, 110, 1, '', MXU, { solid: true, r: 4 }); return { b, h, v: big(xs(i), 850, p + '%', { size: 40, color: i === 1 ? MXU[0] : INK }) }; });
  say('这是我们模型里真实的数字，来自其中一个头。', { '真实': () => { q.hide(); bars.forEach(b => b.v.show()); } });
  say('很把 80% 的注意力，放在了下雨身上。', { '80%': () => { bars[1].v.pop(); paint(t[1], MXU); }, '下雨': () => t[1].pop() });
  const head = box(960, 340, 1300, 80, '头（head）：几组 attention 同时看，各看各的（我们每层有 2 个）', GRAY, { size: 34 });
  say('所谓头，就是几组 attention 同时看，各看各的。我们每层有 2 个。', { '头': () => head.show(), '2 个': () => head.pop() });
  say('怎么算出 80%，下一章手算。今天只记住：词和词交换信息。', { '80%': () => bars[1].v.pop(), '交换': () => head.to({ label: 'Attention 的任务：词和词之间交换信息', fill: MXU[1], stroke: MXU[0] }, 0.2).pop() });
});

// ------------------------------------------------------------------ 9
scene('FFN：自己想一想', () => {
  const m = road(4, 4);
  title('第二个零件：FFN，每个词自己想');
  const split = [box(480, 420, 660, 150, 'Attention', MXU, { size: 48, solid: true, sub: '词和词交换信息' }), box(1440, 420, 660, 150, 'FFN', VPU, { size: 48, solid: true, sub: '每个词自己计算，互不影响' })];
  const ws = WORDS.map((w, i) => tok(330 + i * 315, 720, w, { w: 170 }));
  const own = WORDS.map((w, i) => box(330 + i * 315, 600, 170, 66, 'FFN', VPU, { size: 34 }));
  say('信息拿过来了，每个词还要自己想一想。这就是前馈网络，简称 FFN。', { '自己想': () => showAll(ws), 'FFN': () => { split[1].show(); m.learn(4); } });
  say('分工很清楚：attention 让词交流，FFN 让每个词各算各的。', { 'attention': () => { split[0].show(); ws.slice(0, 4).forEach((w, i) => fly('·', [330 + i * 315, 720], [330 + 4 * 315, 720], MXU, i * 0.15, { w: 50, h: 50 })); }, '各算': () => own.forEach((e, i) => e.show(0.3, i * 0.1)) });
  say('它其实就是第 01 章的 MLP：变宽，过一个激活函数，再变回来。', { '变宽': () => own.forEach(e => e.to({ label: '变宽' }, 0.01)), '激活': () => own.forEach(e => e.to({ label: 'GELU' }, 0.01)), '变回来': () => own.forEach(e => e.to({ label: '变回' }, 0.01)) });
  hide(split, ws, own);
  const node = (x, y, s, pal) => box(x, y, 190, 90, s, pal, { size: 44 });
  const Xs = [280, 960, 1500];
  const cap = ['输入', '变宽', '变回'].map((s, i) => label([280, 640, 1600][i], 300, s, { size: 36 }));
  const x = ['1', '2'].map((s, i) => node(280, 470 + i * 200, s, GOLD));
  const wide = ['1', '2', '-1'].map((s, i) => node(640, 420 + i * 150, s, VPU));
  const g = ['0.84', '1.95', '-0.16'].map((s, i) => node(1060, 420 + i * 150, s, SPM));
  const down = ['2.80', '1.80'].map((s, i) => node(1600, 470 + i * 200, s, MXU));
  const l1 = [[0, 0], [1, 1], [0, 2], [1, 2]].map(([a, b]) => arrow([[378, 470 + a * 200], [542, 420 + b * 150]], { width: 4, head: 16 }));
  const gl = [0, 1, 2].map(i => arrow([[738, 420 + i * 150], [962, 420 + i * 150]], { width: 4, head: 16, color: SPM[0] }));
  const l2 = [[0, 0], [1, 0], [1, 1], [2, 1]].map(([a, b]) => arrow([[1158, 420 + a * 150], [1502, 470 + b * 200]], { width: 4, head: 16 }));
  const gt = label(850, 355, 'GELU', { size: 36, color: SPM[0], weight: 700 });
  const calc = big(960, 870, '', { size: 46 });
  const c = s => calc.to({ str: s }, 0.01).show(0.2);
  say('我们手算一次。输入是两个数字，1 和 2。', { '1 和 2': () => { cap[0].show(); showAll(x, 0.3); } });
  say('第一步，变成 3 个数字。第一个就是 1，第二个就是 2。', { '3 个': () => cap[1].show(), '第一个': () => { l1[0].to({ p: 1 }, 0.4); wide[0].show(0.3, 0.3); c('1×1 + 0×2 = 1'); }, '第二个': () => { l1[1].to({ p: 1 }, 0.4); wide[1].show(0.3, 0.3); c('0×1 + 1×2 = 2'); } });
  say('第三个呢，用 1 减去 2，结果是负 1。', { '1 减去': () => { l1[2].to({ p: 1 }, 0.4); l1[3].to({ p: 1 }, 0.4); c('1×1 + (-1)×2 = -1'); }, '负 1': () => wide[2].show().pop() });
  say('第二步，过 GELU。1 变成 0.84，2 变成 1.95，而负 1 变成负 0.16。', {
    'GELU': () => { gt.show(); calc.hide(); }, '0.84': () => { gl[0].to({ p: 1 }, 0.4); g[0].show(0.3, 0.3); }, '1.95': () => { gl[1].to({ p: 1 }, 0.4); g[1].show(0.3, 0.3); }, '负 0.16': () => { gl[2].to({ p: 1 }, 0.4); g[2].show(0.3, 0.3); },
  });
  say('第三步，变回 2 个。第一个是前两个数相加，约等于 2.80。', { '变回': () => cap[2].show(), '前两个': () => { l2[0].to({ p: 1 }, 0.5); l2[1].to({ p: 1 }, 0.5); c('0.84 + 1.95 ≈ 2.80'); }, '2.80': () => down[0].show().pop() });
  const rn = label(960, 935, '末位差 0.01，是因为屏幕上的数字四舍五入过', { size: 30 });
  say('第二个是后两个相加，约 1.80。末位的小差别来自四舍五入。', { '后两个': () => { l2[2].to({ p: 1 }, 0.5); l2[3].to({ p: 1 }, 0.5); c('1.95 + (-0.16) ≈ 1.80'); }, '1.80': () => down[1].show().pop(), '四舍五入': () => rn.show() });
});

// ------------------------------------------------------------------ 10
scene('GELU：圆角的 ReLU', () => {
  road(5);
  title('GELU 是什么？');
  const X = v => 620 + v * 160, Y = v => 800 - v * 160;
  const erf = z => { const t = 1 / (1 + 0.3275911 * Math.abs(z)); const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z); return z < 0 ? -y : y; };
  arrow([[X(-3.3), Y(0)], [X(3.3), Y(0)]], { p: 1, width: 3, head: 16 }); arrow([[X(0), Y(-0.4)], [X(0), Y(3.3)]], { p: 1, width: 3, head: 16 });
  [-3, -2, -1, 1, 2, 3].forEach(v => label(X(v), Y(-0.4) + 40, v, { size: 26, on: true }));
  const relu = arrow([[X(-3), Y(0)], [X(0), Y(0)], [X(3), Y(3)]], { color: GRAY[0], width: 8, head: 1 });
  const pts = Array.from({ length: 121 }, (_, i) => { const v = -3 + i * 0.05; return [X(v), Y(v * 0.5 * (1 + erf(v / Math.SQRT2)))]; });
  const gelu = arrow(pts, { color: SPM[0], width: 8, head: 1 });
  const lr = big(1420, 340, 'ReLU：负数变 0，正数不变', { size: 40, color: SOFT }), lg = big(1360, 430, 'GELU：转角是圆滑的', { size: 40, color: SPM[0] });
  const dots = [[-1, -0.16], [1, 0.84], [2, 1.95]].map(([a, b]) => [box(X(a), Y(b), 20, 20, '', DMA, { solid: true, r: 10 }), big(X(a) + (a < 0 ? -20 : -80), Y(b) + (a < 0 ? 46 : -40), b, { size: 34, color: DMA[0] })]);
  say('刚才的 GELU 是什么？第 01 章我们用的是 ReLU：负数变 0，正数不变。', { 'ReLU': () => { relu.to({ p: 1 }, 1.5); lr.show(); } });
  say('GELU 几乎一样，只是转角是圆的。刚才的三个值都在这条线上。', { 'GELU': () => { gelu.to({ p: 1 }, 1.8); lg.show(); }, '三个值': () => dots.forEach(d => showAll(d)) });
  const formula = box(1510, 580, 690, 100, 'x * 0.5f * (1 + std::erf(x / std::sqrt(2)))', GRAY, { size: 24, mono: true });
  const bad = box(1510, 760, 640, 130, '我们的芯片不会算 erf', RED, { size: 42, sub: '第 18 章解决' });
  say('代码要用现成的函数 erf，可是我们的芯片不会算，第 18 章解决。', { '代码': () => formula.show(), '不会算': () => bad.show() });
});

// ------------------------------------------------------------------ 11
scene('残差连接', () => {
  road(5);
  title('第三个零件：残差连接');
  const Y = i => 380 + i * 150;
  const lab = ['原来的', '这一层想补充的', '相加'].map((s, i) => label(760, Y(i), s, { size: 40, anchor: 'end' }));
  const v = [['1.0', '5.0'], ['0.2', '-1.0'], ['1.2', '4.0']].map((r, i) => vec(940, Y(i), r, { w: 200, h: 100, size: 50, gap: 30, pal: [GOLD, MXU, SPM][i] }));
  say('第三个零件你见过，第 04 章和第 07 章的 CNN 里就有：残差连接。', { '残差': () => { lab[0].show(); showAll(v[0]); } });
  say('每一层的输出，不是换掉原来的内容，而是加到原来的内容上。', { '不是': () => { lab[1].show(); showAll(v[1]); }, '加到': () => lab[2].show() });
  const an = big(960, 830, '像在原稿上加批注，而不是从白纸重写', { size: 44 });
  say('比如 1.0 和 5.0，补上 0.2 和负 1.0，得到 1.2 和 4.0。', { '1.0': () => v[0].forEach(c => c.pop()), '0.2': () => v[1].forEach(c => c.pop()), '1.2': () => { fly('1.0', [940, Y(0)], [940, Y(2)], GOLD); fly('0.2', [940, Y(1)], [940, Y(2)], MXU); v[2][0].show(0.2, 0.7); fly('5.0', [1170, Y(0)], [1170, Y(2)], GOLD); fly('-1.0', [1170, Y(1)], [1170, Y(2)], MXU); v[2][1].show(0.2, 0.7); an.show(0.4, 1); } });
  say('就算某一层什么都没学到，原来的内容也能传下去。', { '什么都没': () => { v[1].forEach(c => c.to({ label: '0' }, 0.01).pop()); v[2][0].to({ label: '1.0' }, 0.3, 1); v[2][1].to({ label: '5.0' }, 0.3, 1); }, '传下去': () => v[2].forEach(c => c.pop()) });
  say('没有残差，叠上十几层，就几乎训练不起来。', { '训练不': () => an.to({ str: '没有残差：层数一多，几乎训练不动', color: RED[0] }, 0.2).pop() });
});

// ------------------------------------------------------------------ 12
scene('LayerNorm：整理数字', () => {
  road(5);
  title('第四个零件：LayerNorm');
  const base = 590, K = 70, xs = i => 330 + i * 150;
  const zero = arrow([[250, base], [860, base]], { p: 1, width: 3, head: 2 });
  const bars = [1, 1, 3, 3].map((v, i) => box(xs(i), base - v * K / 2, 100, v * K, '', GOLD, { solid: true, r: 4 }));
  const vals = [1, 1, 3, 3].map((v, i) => big(xs(i), 850, v, { size: 48 }));
  const set = list => () => list.forEach((v, i) => { bars[i].to({ h: Math.abs(v) * K, y: base - v * K / 2 }, 0.8); vals[i].to({ str: String(v) }, 0.01, 0.4); });
  const steps = ['平均 = (1+1+3+3) ÷ 4 = 2', '减平均：[-1, -1, 1, 1]', '方差 = (1+1+1+1) ÷ 4 = 1', '除以 √1 = 1：[-1, -1, 1, 1]'].map((s, i) => text(1010, 350 + i * 120, s, { size: 42, weight: 600, anchor: 'start' }));
  say('一直加，一直乘，数字会越滚越大。所以需要第四个零件：LayerNorm。', { '越滚越大': () => showAll(bars), 'LayerNorm': () => bars.forEach((b, i) => b.pop(i * 0.1)) });
  say('它把每个词自己的一排数字，调成平均 0，大小 1。', { '一排': () => showAll(vals), '平均': () => zero.to({ o: 1 }) });
  say('手算 1，1，3，3。先求平均，是 2。', { '1，1': () => vals.forEach((v, i) => v.pop(i * 0.25)), '平均': () => steps[0].show() });
  say('每个数减掉平均，变成两个负 1 和两个 1。', { '减掉': () => { steps[1].show(); set([-1, -1, 1, 1])(); } });
  say('再平方求平均，看散得多开，这叫方差，是 1。', { '方差': () => steps[2].show() });
  say('开根号还是 1，除完还是两个负 1 和两个 1。', { '除完': () => { steps[3].show(); bars.forEach(b => b.to({ fill: SPM[0], stroke: SPM[0] })); } });
  say('换成 100，100，300，300，结果一样，它只看相对高低。', { '换成 100': () => { steps.forEach(e => e.to({ o: 0.25 })); vals.forEach((v, i) => v.to({ str: ['100', '100', '300', '300'][i] }, 0.01)); }, '结果一样': () => vals.forEach((v, i) => v.to({ str: ['-1', '-1', '1', '1'][i] }, 0.01, 0.3).pop(0.3)) });
  hide(bars, vals, steps, zero);
  const chain1 = [box(440, 450, 300, 110, '整理好的数', SPM, { size: 38 }), box(960, 450, 300, 110, '× gain', GOLD, { size: 44 }), box(1480, 450, 300, 110, '+ shift', GOLD, { size: 44 })];
  const ars = [arrow([[595, 450], [805, 450]]), arrow([[1115, 450], [1325, 450]])];
  say('最后再乘一个学来的倍率，加一个学来的数。', { '最后': () => chain1[0].show(), '倍率': () => { ars[0].to({ p: 1 }); chain1[1].show(); }, '加一个': () => { ars[1].to({ p: 1 }); chain1[2].show(); } });
  const cmp = [box(520, 720, 720, 150, 'BatchNorm（第 04 章）', SPM, { size: 40, sub: '平均值训练完就固定，编译时合并掉' }), box(1400, 720, 720, 150, 'LayerNorm', RED, { size: 40, sub: '平均值看当下的输入，芯片上要真算' })];
  say('BatchNorm 的平均值训练完就固定，编译时能合并掉。', { 'BatchNorm': () => cmp[0].show(), '合并': () => cmp[0].pop() });
  say('LayerNorm 要看当下的输入，只能在芯片上现算。', { 'LayerNorm': () => cmp[1].show(), '现算': () => cmp[1].pop() });
});

// ------------------------------------------------------------------ 13
scene('组成一个 Block', () => {
  road(5);
  title('四个零件，接成一个 Block');
  const Y = 560;
  const node = (x, s, pal, w = 210) => box(x, Y, w, 110, s, pal, { size: 34, solid: true });
  const inp = node(140, '输入', GRAY, 140), n1 = node(380, 'LayerNorm', GOLD), at = node(650, 'Attention', MXU), p1 = node(850, '+', SPM, 90), n2 = node(1090, 'LayerNorm', GOLD), ff = node(1360, 'FFN', VPU), p2 = node(1560, '+', SPM, 90), out = node(1760, '输出', GRAY, 140);
  const link = (a, b) => arrow([[a, Y], [b, Y]], { width: 5, head: 18 });
  const l = [link(212, 273), link(487, 543), link(757, 803), link(897, 983), link(1197, 1253), link(1467, 1513), link(1607, 1688)];
  const r1 = arrow([[242, Y], [242, 420], [850, 420], [850, 501]], { color: SPM[0], width: 7 });
  const r2 = arrow([[940, Y], [940, 420], [1560, 420], [1560, 501]], { color: SPM[0], width: 7 });
  const dot = box(140, Y - 110, 120, 56, '数据', DMA, { size: 30, solid: true });
  const go = (x, y = Y - 110) => dot.to({ x, y }, 0.5);
  const words = ['整理', '问别人', '加回来', '整理', '自己想', '加回来'].map((s, i) => big([380, 650, 850, 1090, 1360, 1560][i], 700, s, { size: 38, color: MXU[0] }));
  const step = (b, k, i) => () => { l[k].to({ p: 1 }, 0.3); b.show(); words[i].show(); go(b.target.x, b.target.x === 850 || b.target.x === 1560 ? 350 : Y - 110); };
  say('四个零件齐了，接起来。数据从左边进。', { '接起来': () => inp.show(), '数据': () => dot.show() });
  say('先整理，再问别人，然后把结果加回原来的数据上。', { '整理': () => step(n1, 0, 0)(), '问别人': () => step(at, 1, 1)(), '加回': () => { step(p1, 2, 2)(); r1.to({ p: 1 }, 0.8); } });
  say('接着再整理，各自想，再加回来。绕过去的绿线就是残差。', { '整理': () => step(n2, 3, 3)(), '各自想': () => step(ff, 4, 4)(), '加回': () => { step(p2, 5, 5)(); r2.to({ p: 1 }, 0.8); l[6].to({ p: 1 }, 0.3, 0.6); out.show(0.3, 0.8); }, '绿线': () => [r1, r2].forEach(r => r.to({ o: 0.2 }, 0.3).to({ o: 1 }, 0.3, 0.3)) });
  const one = big(960, 860, '整理 → 问别人 → 加回来 → 整理 → 自己想 → 加回来', { size: 46 });
  say('读成一句话：整理，问别人，加回来，整理，自己想，加回来。', { '整理': () => { one.show(); words[0].pop(); }, '问别人': () => words[1].pop(), '加回来': () => words[2].pop(), '整理#1': () => words[3].pop(), '自己想': () => words[4].pop(), '加回来#1': () => words[5].pop() });
  hide(inp, n1, at, p1, n2, ff, p2, out, l, r1, r2, dot, words, one);
  files.block = files[SRC].replace(/ {2,}\/\//g, '  //');  // less space before the comments: larger text
  const c = code('block', 'Matrix run_block', 'return out;', 60, 290, { width: 1800, size: 28, title: SRC });
  c.show();
  say('代码也一样：先整理、做 attention，再循环加残差、过 FFN。', { '整理': () => c.focus('Matrix normed;', 'Matrix found'), 'attention': () => c.focus('Matrix found'), '循环': () => c.focus('for (size_t t', 'out.push_back(add'), 'FFN': () => c.focus('each alone') });
});

// ------------------------------------------------------------------ 14
scene('叠很多层', () => {
  const m = road(5);
  title('进出形状相同，所以能一直叠');
  const B = (x, y, i) => box(x, y, 330, 200, 'Block ' + i, MXU, { size: 48, solid: true, sub: 'Attention + FFN' });
  const b = [B(680, 530, 0), B(1240, 530, 1)];
  const sh = [[320, 220, 48], [960, 160, 40], [1600, 220, 48]].map(([x, w, size]) => box(x, 530, w, 200, '5 × 8', GOLD, { size }));
  const l = [arrow([[433, 530], [512, 530]]), arrow([[1408, 530], [1488, 530]])];
  say('Block 进去是 5 乘 8，出来还是 5 乘 8。', { '进去': () => { sh[0].show(); l[0].to({ p: 1 }); b[0].show(); }, '出来': () => { sh[1].show(); } });
  say('所以它能像积木一样往上叠。我们叠 2 层，GPT-2 叠 12 层。', { '叠 2': () => { b[1].show(); l[1].to({ p: 1 }); sh[2].show(0.4, 0.4); }, '12 层': () => label(960, 720, 'tiny GPT：2 层　　GPT-2：12 层', { size: 40 }).show() });
  const good = big(960, 840, '结构全一样，只有权重不同 → 编译器学会一个，就学会全部', { size: 40, color: SPM[0] });
  say('各层结构相同，只有权重不同。编译器学会一个，就学会全部。', { '结构': () => b.forEach(e => e.pop()), '编译器': () => good.show() });
});

// ------------------------------------------------------------------ 15
scene('很 走过整个模型', () => {
  road(5);
  title('跟着「很」走一遍（真实输出）');
  const D = [['词向量', '1.17 -0.70 -0.52 -0.49 1.50 1.68 1.54 -0.75'], ['+ 位置 4', '1.78 -1.31 -0.13 -0.69 2.54 1.04 2.16 -0.32'], ['Block 0 之后', '1.02 1.95 -0.07 -0.41 0.54 1.57 1.62 0.14'], ['Block 1 之后', '1.03 1.56 0.94 0.71 1.02 1.61 0.40 0.52'], ['最后的 LayerNorm', '0.13 1.50 -0.07 -1.14 0.57 1.80 -1.75 -0.94']].map(([n, v]) => [n, v.split(' ')]);
  const Y = i => 330 + i * 125;
  const rows = D.map(([n, v], i) => ({ n: big(440, Y(i), n, { size: 34, anchor: 'end' }), c: v.map((s, j) => box(560 + j * 165, Y(i), 148, 84, s, heat(Number(s)), { size: 34 })) }));
  const down = i => () => { rows[i].n.show(); if (i) rows[i - 1].c.forEach((c, j) => fly(D[i - 1][1][j], [c.target.x, Y(i - 1)], [c.target.x, Y(i)], heat(Number(D[i - 1][1][j])), j * 0.04, { w: 148, h: 84, size: 34 })); rows[i].c.forEach((c, j) => c.show(0.25, (i ? 0.75 : 0) + j * 0.04)); };
  say('现在让很这个词，走一遍真实的模型。每一行都是 8 个数。', { '很': () => down(0)() });
  say('先查到词向量，再加上位置 4。', { '词向量': () => rows[0].n.pop(), '位置': down(1) });
  say('过第 0 个 Block，再过第 1 个，最后做一次 LayerNorm。', { '第 0 个': down(2), '第 1 个': down(3), '最后': down(4) });
  const mean = big(960, 930, '这 8 个数现在表示的是：下一个词应该长什么样', { size: 40, color: MXU[0] });
  say('这 8 个数代表的不再是很，而是下一个词该长什么样。', { '不再': () => rows[4].c.forEach((c, i) => c.pop(i * 0.05)), '下一个': () => mean.show() });
});

// ------------------------------------------------------------------ 16
scene('输出：给每个词打分', () => {
  const m = road(5);
  title('和词汇表里的每个词比一比');
  const H = ['0.13', '1.50', '-0.07', '-1.14', '0.57', '1.80', '-1.75', '-0.94'], C = ['-0.54', '0.80', '-0.11', '-0.25', '0.53', '2.13', '-1.23', '-1.49'];
  const P = ['-0.07', '1.20', '0.01', '0.29', '0.30', '3.83', '2.15', '1.40'];
  const xs = j => 520 + j * 165;
  const lh = big(400, 350, '很（最后）', { size: 36, anchor: 'end' }), lc = big(400, 480, '冷（表第 5 行）', { size: 36, anchor: 'end' });
  const h = H.map((v, j) => box(xs(j), 350, 148, 84, v, SPM, { size: 36 }));
  const c = C.map((v, j) => box(xs(j), 480, 148, 84, v, GOLD, { size: 36 }));
  const p = P.map((v, j) => big(xs(j), 610, v, { size: 38 }));
  const lp = big(400, 610, '对应相乘', { size: 36, anchor: 'end' });
  const sum = big(960, 760, '全部加起来 ≈ 9.12', { size: 60, color: MXU[0] });
  say('那是哪个词呢？拿这 8 个数，和词汇表里每个词的向量比一比。', { '8 个数': () => { lh.show(); showAll(h, 0.05); }, '向量': () => { lc.show(); showAll(c, 0.05); } });
  say('用点积：对应相乘再相加，越像分数越高。冷大约得 9.12。', { '相乘': () => { lp.show(); p.forEach((e, j) => { fly(H[j], [xs(j), 350], [xs(j), 610], SPM, j * 0.12, { w: 140 }); e.show(0.2, j * 0.12 + 0.75); }); }, '越像': () => sum.show(), '9.12': () => { m.learn(5); sum.pop(); } });
  const note = label(960, 850, '屏幕上的数四舍五入过；9.12 是程序算出的精确值', { size: 30 });
  say('用的还是开头那张词向量表，一表两用，省参数。', { '词向量表': () => { note.show(); c.forEach(e => e.pop()); lc.pop(); } });
  hide(lh, lc, h, c, p, lp, sum, note);
  const W = ['冷', '好', '热'];
  const nm = W.map((w, i) => big(300, 400 + i * 150, w, { size: 52 }));
  const sc = [9.12, 1.64, 0.97].map((v, i) => bar(370, 400 + i * 150, 560, v, 9.12, i ? GRAY : VPU, { size: 36 }));
  const pc = [99.7, 0.1, 0.0].map((v, i) => number(1620, 415 + i * 150, 0, { size: 52, color: i ? INK : SPM[0], format: x => x.toFixed(1) + '%' }));
  const hs = label(640, 310, '分数', { size: 36 }), hp = label(1620, 310, '概率', { size: 36 });
  const soft = box(1270, 550, 260, 100, 'softmax', GOLD, { size: 42 });
  const a1 = arrow([[1070, 550], [1132, 550]]), a2 = arrow([[1408, 550], [1500, 550]]);
  say('冷得 9.12 分，好只有 1.64，热是 0.97。', { '9.12': () => { nm[0].show(); hs.show(); sc[0].grow(0.6); }, '1.64': () => { nm[1].show(); sc[1].grow(0.6); }, '0.97': () => { nm[2].show(); sc[2].grow(0.6); } });
  say('再过一遍 softmax，变成加起来等于 1 的概率。', { 'softmax': () => { a1.to({ p: 1 }, 0.3); soft.show(); a2.to({ p: 1 }, 0.3, 0.4); hp.show(); } });
  say('结果是：冷，99.7%。模型很有把握。', { '99.7': () => pc[0].show().to({ value: 99.7 }, 1), '把握': () => { pc[1].show().to({ value: 0.1 }, 0.3); pc[2].show(); } });
});

// ------------------------------------------------------------------ 17
scene('选词：温度和 top-k', () => {
  const m = road(6, 6);
  title('最后一步：选一个词');
  const xs = [520, 960, 1400], base = 800, K = 430;
  const P = { '0.5': [0.87, 0.12, 0.02], '1': [0.67, 0.24, 0.09], '2': [0.51, 0.31, 0.19] };
  const nm = [2, 1, 0].map((s, i) => big(xs[i], 850, '分数 ' + s, { size: 40 }));
  const b = P['1'].map((p, i) => box(xs[i], base - p * K / 2, 200, p * K, '', SPM, { solid: true, r: 6 }));
  const v = P['1'].map((p, i) => big(xs[i], base - p * K - 40, p.toFixed(2), { size: 44 }));
  const tl = big(1700, 420, 'T = 1', { size: 56, color: DMA[0] });
  const set = t => () => { tl.to({ str: 'T = ' + t }, 0.01).pop(); P[t].forEach((p, i) => { b[i].to({ h: p * K, y: base - p * K / 2 }, 0.8); v[i].to({ y: base - p * K - 40 }, 0.8).to({ str: p.toFixed(2) }, 0.01, 0.4); }); };
  say('怎么选？永远选第一名，句子次次一样，所以通常按概率抽签。', { '怎么选': () => { showAll(nm); showAll(b); showAll(v); }, '第一名': () => b[0].pop(), '抽签': () => m.learn(6) });
  say('有个旋钮叫温度：softmax 之前，先把分数除以它。', { '温度': () => tl.show(), '除以': () => tl.pop() });
  say('分数 2，1，0，温度 1 时，概率是 0.67，0.24，0.09。', { '2，1': () => nm.forEach((e, i) => e.pop(i * 0.3)), '0.67': () => v.forEach((e, i) => e.pop(i * 0.7)) });
  say('温度降到 0.5，第一名升到 0.87，比较保守。', { '0.5': set('0.5'), '保守': () => b[0].pop() });
  say('温度升到 2，三个就靠近了：0.51，0.31，0.19，比较大胆。', { '升到': set('2'), '大胆': () => b[2].pop() });
  const topk = box(1700, 600, 280, 110, 'top-k', VPU, { size: 46, sub: '只留前 k 名' });
  say('另一个旋钮叫 top k：只留前 k 名抽签，挡掉离谱的词。', { 'top': () => topk.show(), '前 k': () => { b[2].to({ o: 0.15 }); v[2].to({ o: 0.15 }); label(xs[2], 900, '例如 k = 2：出局', { size: 30, color: RED[0] }).show(); }, '离谱': () => topk.pop() });
});

// ------------------------------------------------------------------ 18
scene('一个词一个词写出来', () => {
  road(7);
  title('串起来：打分 → 选词 → 接上 → 再来');
  const c = code(SRC, 'int end = m.id_of', 'return ids;', 160, 330, { width: 1600, size: 32, title: SRC + '  （generate 函数）' });
  c.show();
  say('写作只要几行代码：没到句号，上下文没满，就循环。', { '几行': () => c.focus('int end', 'while'), '循环': () => c.focus('while') });
  say('每一圈整个模型跑一遍，写 100 个词就跑 100 遍。', { '跑一遍': () => c.focus('ids.push_back'), '写 100': () => c.focus('while', '  }') });
  c.hide();
  const all = files[OUT];
  files.writing = all.slice(all.indexOf('\ntemperature 0') + 1, all.indexOf('== 5.')).trimEnd() + '\n\u200b';
  const t = terminal('writing', '^temperature 0', '\u200b', { x: 360, y: 280, width: 1200, size: 32, title: '$ ./build/ch15_transformer   （从「今天」开始写 4 次）' });
  say('来看真实输出。从今天开始写四次，温度 0 的时候，四次一模一样。', { '从今天': () => t.show(), '温度 0': () => t.reveal('^temperature 0', '^temperature 1', 0.25), '一模一样': () => t.focus('^temperature 0', '^temperature 1') });
  say('温度 1 的时候，就有变化了。下雨的那句喝热汤，出太阳的喝冰水。', { '温度 1': () => { t.unfocus(); t.reveal('^temperature 1', '\u200b', 0.3); }, '热汤': () => t.focus('下雨'), '冰水': () => t.focus('出太阳') });
});

// ------------------------------------------------------------------ 19
scene('它真的会看上文吗', () => {
  road(7);
  title('最后一个词都是「很」，前文不同');
  const rows = ['今天天气很＿', '今天下雨，天气很＿', '今天出太阳，天气很＿'], P = [[59.0, 19.5, 20.9], [0.1, 99.7, 0.0], [0.3, 0.1, 99.3]];
  const head = ['好', '冷', '热'].map((s, i) => big(960 + i * 300, 340, s, { size: 48 }));
  const names = rows.map((s, i) => big(720, 460 + i * 150, s, { size: 40, anchor: 'end' }));
  const cell = P.map((r, i) => r.map((p, j) => box(960 + j * 300, 460 + i * 150, 250, 110, p.toFixed(1) + '%', p > 50 ? SPM : GRAY, { size: 46 })));
  say('最后考它一下。三句话，最后一个词都是很。', { '三句': () => { showAll(head); names.forEach((n, i) => n.show(0.3, i * 0.3)); } });
  say('没有线索时，好 59%，和训练数据里的 60% 很接近。', { '好': () => cell[0][0].show(), '训练数据': () => showAll(cell[0].slice(1)) });
  say('前面说下雨，冷就是 99.7%。说出太阳，热是 99.3%。', { '下雨': () => names[1].pop(), '99.7': () => showAll(cell[1]), '出太阳': () => names[2].pop(), '99.3': () => showAll(cell[2]) });
});

// ------------------------------------------------------------------ 20
scene('参数都在哪里', () => {
  heading('GPT-2 的 1 亿 2 千多万个参数', { on: true });
  const R = [['词向量表', 38597376, GOLD], ['位置表', 786432, GOLD], ['Attention', 28348416, MXU], ['FFN', 56669184, VPU], ['LayerNorm', 38400, GRAY]];
  const bars = R.map(([n, v, p], i) => bar(420, 270 + i * 92, 960, v, 56669184, p, { h: 62, label: n, size: 34 }));
  const pct = ['31%', '0.6%', '23%', '46%', ''].map((s, i) => big(1700, 270 + i * 92, s, { size: 40 }));
  say('GPT-2 最小版有 124439808 个参数，放在哪？', { '参数': () => heading('总共 124,439,808', { y: 760 }).show() });
  say('词向量表 50257 行，占 31%。', { '词向量': () => bars[0].grow(), '31%': () => pct[0].show() });
  say('attention 占 23%，FFN 占 46%，其余只是零头。', { 'attention': () => bars[2].grow(), '23%': () => pct[2].show(), 'FFN': () => bars[3].grow(), '46%': () => pct[3].show(), '零头': () => { bars[1].grow(); pct[1].show(); bars[4].grow(); } });
  const why = [big(520, 850, 'Attention ≈ 4d²：Q、K、V、输出', { size: 38, color: MXU[0] }), big(1400, 850, 'FFN ≈ 8d²：d×4d 和 4d×d', { size: 38, color: VPU[0] })];
  say('设宽度是 d。attention 有四个 d 乘 d 的矩阵。', { '四个': () => why[0].show() });
  say('FFN 有两个大矩阵，合起来大约 8 乘 d 的平方。', { '两个': () => why[1].show() });
  const all99 = big(960, 930, '99% 以上的参数都在矩阵里 → 先把矩阵乘法做好', { size: 40, color: SPM[0] });
  say('99% 以上的参数都在矩阵里，所以先做好矩阵乘法。', { '99%': () => all99.show(), '矩阵乘法': () => all99.pop() });
});

// ------------------------------------------------------------------ 21
scene('Transformer 家族', () => {
  const f = figure(DIR + 'images/ch15_family.svg', { y: 440, w: 1700, maxH: 710 });
  f.show();
  say('Transformer 不只有 GPT。最早是为翻译设计的。');
  say('编码器负责读，解码器负责写，GPT 只用解码器。', { '编码器': () => f.spot('BERT'), '解码器负责': () => f.spot('GPT') });
  const tb = table(330, 825, [420, 420, 420], [['零件', 'GPT-2', 'LLaMA 类'], ['整理数字', 'LayerNorm', 'RMSNorm']], { h: 56, size: 30 });
  say('LLaMA 这类新模型地图一样，比如 LayerNorm 换成 RMSNorm。', { 'LLaMA': () => { f.clear(); tb.show(); }, 'RMSNorm': () => tb.mark(1)() });
});

// ------------------------------------------------------------------ 22
scene('编译器还缺什么', () => {
  heading('对照一下：我们的编译器会什么？', { on: true });
  const R = [['零件', '现在', '在哪一章补'], ['残差的 Add', '已经会', '第 05、07 章'], ['两边都是现算的矩阵乘法', '还不会', '第 17 章'], ['softmax、GELU、LayerNorm', '还不会', '第 18 章'], ['查词向量、选词、多头切分', '还不会', '第 19 章'], ['一次写一个词（不重复算）', '每次全部重算', '第 20 章'], ['BPE、五万个词、12 层', '太大', '第 21 章'], ['用 int8 还不变笨', '还不会', '第 22 章']];
  const tb = table(300, 215, [620, 360, 340], R, { h: 76, size: 34 });
  tb.lines[0].show();
  const on = (i) => () => { tb.lines[i].show(); tb.mark(i)(); };
  say('编译器还缺什么？残差的加法，早就会了。', { '加法': on(1) });
  say('矩阵乘法只会权重固定的，attention 两边都是现算的。', { '固定': on(2) });
  say('softmax，GELU，LayerNorm，要加只用整数的新指令。', { 'softmax': on(3) });
  say('查表和选词交给 CPU，多头的拼接要少搬数据。', { '查表': on(4) });
  say('写长文章不能每次重算，要靠 KV cache。', { '每次': on(5) });
  say('最后要装得下 GPT-2，还要量化成 int8。', { '装得下': on(6), '量化': on(7) });
  const keep = big(960, 890, '融合、切块、内存规划、调度：全部继续用', { size: 42, color: SPM[0] });
  say('融合、切块、内存规划、调度，全都继续用得上。', { '融合': () => { tb.unmark(); keep.show(); } });
});

// ------------------------------------------------------------------ 23
mistakesScene('讲完了零件，看几个常见的误会。', [
  ['以为 GPT 一次写出整段话', '一次只写一个 token，写 100 个就跑 100 次', '第一，GPT 不是一次写出整段话，它一次只写一个 token。', '一次只写'],
  ['以为模型记住了上次对话', '每次都重读前面的文字，权重不会改变', '第二，模型没记住对话，它每次都重读前面的文字。', '重读'],
  ['以为参数大多在 attention', 'GPT-2 里，FFN 是 attention 的两倍', '第三，参数最多的不是 attention，而是 FFN。', 'FFN'],
]);

// ------------------------------------------------------------------ 24
quizScene(() => {
  heading('LayerNorm 处理 [2, 2, 6, 6]，结果是什么？', { on: true });
  label(960, 230, 'gain = 1，shift = 0', { size: 36, on: true });
  const v = vec(630, 380, ['2', '2', '6', '6'], { w: 200, h: 110, size: 56, gap: 20, pal: GOLD, on: true });
  say('动动脑。对 2，2，6，6 做 LayerNorm，倍率是 1，加的数是 0，结果是多少？', { '2，2': () => v.forEach((c, i) => c.pop(i * 0.2)) });
  return v;
}, v => {
  const s = ['平均 = 4', '减平均：[-2, -2, 2, 2]', '方差 = 4，开根号 = 2'].map((t, i) => big(960, 520 + i * 90, t, { size: 44 }));
  say('平均是 4。减掉之后，是两个负 2 和两个 2。', { '平均': () => s[0].show(), '减掉': () => { s[1].show(); v.forEach((c, i) => c.to({ label: ['-2', '-2', '2', '2'][i] }, 0.01).pop()); } });
  say('方差是 4，开根号是 2。全部除以 2。', { '方差': () => s[2].show() });
  const res = big(960, 830, '答案：[-1, -1, 1, 1]', { size: 60, color: SPM[0] });
  say('答案是两个负 1 和两个 1，和刚才那组一样。', { '答案': () => { res.show(); v.forEach((c, i) => c.to({ label: ['-1', '-1', '1', '1'][i], fill: SPM[1], stroke: SPM[0] }, 0.01).pop()); } });
});

// ------------------------------------------------------------------ 25
summaryScene([
  ['GPT 只做一件事：猜下一个词，接上去，再猜', '第一，GPT 只做一件事：猜下一个词，接上去，再猜。'],
  ['进去：token → 编号 → 词向量 + 位置向量', '第二，进去的时候，切成 token，查到向量，加上位置。'],
  ['中间：Block = Attention + FFN，配 LayerNorm 和残差', '第三，中间叠 Block：attention 交流，FFN 思考。'],
  ['出来：和每个词比对 → softmax → 抽签', '第四，出来的时候，和每个词比对，做 softmax，再抽签。'],
  ['绝大部分参数和计算，都是矩阵乘法', '第五，绝大部分的参数和计算，都是矩阵乘法。'],
], ['下一章：Attention 手算一遍', '下一章，我们拿起纸笔，把 attention 从头算一遍。']);
