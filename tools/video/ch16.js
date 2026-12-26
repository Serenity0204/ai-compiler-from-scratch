// Chapter 16: attention worked out by hand.
// uses: steps/ch16_attention/attention.cpp, steps/ch16_attention/images/ch16_steps.svg, ./build/ch16_attention
'use strict';
window.CHAPTER = 'TinyNPU · 第 16 章 Attention 手算一遍';

const DIR = 'steps/ch16_attention/', SRC = DIR + 'attention.cpp', OUT = './build/ch16_attention';
// The colors of the chapter's figures: Q blue, K green, V purple; scores gold, shares orange.
const QC = VPU, KC = SPM, VC = MXU;
const NAMES = ['A3', 'D7', 'D?'];
const tok = (x, y, name, o = {}) => box(x, y, o.w || 140, o.h || 80, name, o.pal || GRAY, Object.assign({ size: 40, mono: true }, o));
const label = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 32, color: SOFT }, o));
const big = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 42, weight: 700 }, o));
// A matrix of cells; (x, y) is the center of the first one.
const matrix = (x, y, rows, pal, { w = 100, h = 70, size = 34, gx = 10, gy = 10, on = false } = {}) =>
  rows.map((r, i) => r.map((v, j) => box(x + j * (w + gx), y + i * (h + gy), w, h, v, pal, { size, r: 8, sw: 2.5, weight: 600, on })));
const flat = m => m.reduce((a, b) => a.concat(b), []);
// A copy of a value that travels from one place to another and disappears there.
const fly = (str, from, to, pal, delay = 0, o = {}) => {
  const b = box(from[0], from[1], o.w || 90, o.h || 60, str, pal, { size: o.size || 30, r: 8 });
  b.to({ o: 1 }, 0.1, delay).to({ x: to[0], y: to[1] }, 0.7, delay + 0.05).to({ o: 0 }, 0.15, delay + 0.75);
  return b;
};
const show = (...list) => () => showAll(list.flat(2), 0.08);

// ------------------------------------------------------------------ 1
scene('开场', () => {
  const title = text(960, 420, 'Attention 手算一遍', { size: 112, weight: 700, on: true });
  const sub = text(960, 560, '一支笔，一个计算器，就够了', { size: 46, color: SOFT, on: true });
  say('大家好，这是第 16 章。今天拿起纸笔，把 attention 亲手算一遍。');
  title.hide(); sub.hide();
  const t = NAMES.map((n, i) => tok(560 + i * 400, 330, n, { w: 240, h: 150, size: 76 }));
  say('题目只有三个小东西。A3，D7，还有 D 问号。', { 'A3': () => t[0].show(), 'D7': () => t[1].show(), '还有': () => t[2].show() });
  const q = big(1360, 480, 'D 是多少？', { size: 48, color: VPU[0] });
  const a = big(960, 480, 'D 是 7', { size: 48, color: SPM[0] });
  say('最后这个在问：D 是多少？你一眼就看得出来，是 7。', { '在问': () => { q.show(); t[2].to({ stroke: VPU[0], fill: VPU[1] }); }, '是 7': () => { a.show(); t[1].to({ stroke: SPM[0], fill: SPM[1] }); } });
  const steps = ['点积', '除以 √d', 'softmax', '混合 Value'].map((s, i) => box(375 + i * 390, 660, 300, 90, s, GOLD, { size: 36 }));
  const links = [0, 1, 2].map(i => arrow([[530 + i * 390, 660], [610 + i * 390, 660]]));
  say('计算机要怎么做到？靠四步：点积，缩放，softmax，混合。', {
    '点积': () => steps[0].show(), '缩放': () => { links[0].to({ p: 1 }, 0.3); steps[1].show(); },
    'softmax': () => { links[1].to({ p: 1 }, 0.3); steps[2].show(); }, '混合': () => { links[2].to({ p: 1 }, 0.3); steps[3].show(); },
  });
  const res = number(960, 850, 0, { size: 110, color: VC[0], format: v => v.toFixed(2) });
  say('算到最后，你会亲手得到 6.42，很接近 7。', { '6.42': () => res.show().to({ value: 6.42 }, 1.2), '很接近': () => a.pop() });
});

// ------------------------------------------------------------------ 2
scene('一个需要回头找的问题', () => {
  heading('要回答，就得回头找', { on: true });
  const xs = [560, 960, 1360], t = NAMES.map((n, i) => tok(xs[i], 420, n, { w: 210, h: 130, size: 64, on: true }));
  const m = ['A 是 3', 'D 是 7', 'D 是多少？'].map((s, i) => label(xs[i], 540, s, { size: 40 }));
  say('每一个小格子叫一个 token。A3 是说 A 是 3，D7 是说 D 是 7，D 问号在问 D 是多少。', {
    'token': () => t.forEach((b, i) => b.pop(i * 0.15)), 'A3': () => { t[0].pop(); m[0].show(); }, 'D7': () => { t[1].pop(); m[1].show(); }, 'D 问号': () => { m[2].show(); paint(t[2], QC); },
  });
  const back = arrow([[1360, 350], [1360, 250], [960, 250], [960, 345]], { color: QC[0], width: 9, head: 30 });
  say('你是怎么做的？你回头看，找到写着 D 的那一格，再把 7 读出来。', {
    '回头看': () => back.to({ p: 1 }, 1), '找到': () => paint(t[1], KC), '7 读': () => fly('7', [960, 420], [1600, 420], VC, 0, { w: 100, h: 80, size: 46 }),
  });
  back.hide(); m.forEach(e => e.hide());
  const ff = box(1360, 420, 250, 170, '', RED, { sw: 7 }); ff.node.firstChild.setAttribute('fill-opacity', 0);
  const why = big(960, 700, '', { size: 44 });
  say('前面学过的零件做得到吗？全连接层一次只看一个 token，光看 D 问号，不可能知道答案。', {
    '全连接层': () => { why.to({ str: '全连接层 / FFN：一次只看一个 token' }, 0.01).show(); ff.show(); },
    '光看': () => { t[0].to({ o: 0.2 }); t[1].to({ o: 0.2 }); },
  });
  say('3 乘 3 的卷积，只看旁边的邻居。', { '3 乘 3': () => { why.to({ str: '3×3 卷积：只看附近的邻居' }, 0.01); t[1].to({ o: 1 }); ff.to({ x: 1160, w: 650 }, 0.6); } });
  const gap = box(1060, 420, 330, 100, '…… 100 个 token ……', GRAY, { size: 30, dash: '10 8' });
  say('如果答案在 100 个 token 之前，它就看不到了。', {
    '100 个': () => { t[0].to({ o: 0, x: 200 }); t[1].to({ x: 640 }, 0.8); gap.show(0.4, 0.4); ff.to({ x: 1330, w: 250 }, 0.6); },
    '看不到': () => { paint(t[1], RED); why.to({ str: '离得太远，卷积看不到' }, 0.01).to({ color: RED[0] }, 0.3); },
  });
});

// ------------------------------------------------------------------ 3
scene('C++ 里的做法：std::map', () => {
  heading('C++ 程序员会怎么写？', { on: true });
  const code1 = text(960, 260, "std::map<char, int> known = {{'A', 3}, {'D', 7}};", { size: 40, mono: true });
  const hk = label(560, 370, '钥匙（key）', { weight: 600 }), hv = label(880, 370, '内容（value）', { weight: 600 });
  const keys = ["'A'", "'D'"].map((s, i) => box(560, 450 + i * 130, 240, 100, s, KC, { size: 48, mono: true }));
  const vals = ['3', '7'].map((s, i) => box(880, 450 + i * 130, 240, 100, s, VC, { size: 48, mono: true }));
  say('如果让你用 C++ 写，你大概会用一个 map。A 对应 3，D 对应 7。', {
    'map': () => { code1.show(); hk.show(); hv.show(); }, 'A 对应': () => { keys[0].show(); vals[0].show(); }, 'D 对应': () => { keys[1].show(); vals[1].show(); },
  });
  const code2 = text(960, 740, "int answer = known['D'];", { size: 40, mono: true });
  const ql = label(1500, 370, '你拿来查的', { weight: 600 });
  const q = box(1500, 515, 200, 100, "'D'", QC, { size: 48, mono: true });
  const verdict = big(560, 850, '', { size: 36, color: RED[0] });
  say('要查 D 的时候，就拿着 D 去比。先比 A，不一样。再比 D，一样！', {
    '要查': () => { code2.show(); ql.show(); q.show(); },
    '先比': () => q.to({ x: 300, y: 450 }, 0.7), '不一样': () => verdict.to({ str: "'D' ≠ 'A'" }, 0.01).show(),
    '再比': () => q.to({ y: 580 }, 0.6), '一样！': () => { verdict.to({ str: "'D' = 'D'", color: SPM[0] }, 0.01); keys[1].pop(); },
  });
  const out = box(880, 580, 120, 80, '7', VC, { solid: true, size: 48 });
  say('找到了，就把它旁边的 7 拿出来。', { '7': () => { out.show(0.1); out.to({ x: 1300 }, 0.9); code2.to({ str: "int answer = known['D'];  // 7" }, 0.01); } });
  [code1, code2, hk, hv, ql, q, out, verdict, ...keys, ...vals].forEach(e => e.hide());
  const one = big(960, 440, 'Attention 就是可以训练的 std::map', { size: 72, color: MXU[0] });
  const two = label(960, 580, '找什么、怎么认、给什么，全都由训练决定', { size: 42 });
  say('记住一句话：attention，就是一个可以训练的 map。找什么，给什么，都由训练决定。', { 'attention': () => one.show().pop(), '找什么': () => two.show() });
});

// ------------------------------------------------------------------ 4
scene('Query、Key、Value', () => {
  heading('每个 token 准备三个向量', { on: true });
  const card = (x, name, pal, what, lib, map) => [box(x, 360, 520, 150, name, pal, { size: 60, solid: true }), big(x, 520, what, { size: 40 }), label(x, 620, lib, { size: 36 }), label(x, 700, map, { size: 36 })];
  const c = [card(390, 'Query（Q）', QC, '我想找什么？', '图书馆里：你要借的题目', "map 里：你拿来查的 'D'"),
    card(960, 'Key（K）', KC, '我是谁？怎么找到我？', '图书馆里：书脊上的标签', "map 里：表里的 'A'、'D'"),
    card(1530, 'Value（V）', VC, '找到我，我给你什么？', '图书馆里：书里面的内容', 'map 里：表里的 3、7')];
  say('查资料有三个角色。在 attention 里，它们是三个向量，也就是三小串数字。', { '三个向量': () => c.forEach((r, i) => r[0].show(0.35, i * 0.15)) });
  say('Query 是我想找什么，就像你去图书馆想借的题目。', { 'Query': () => { c[0][0].pop(); c[0][1].show(); }, '图书馆': () => { c[0][2].show(); c[0][3].show(0.4, 0.5); } });
  say('Key 是别人怎么找到我，就像书脊上的标签。', { 'Key': () => { c[1][0].pop(); c[1][1].show(); }, '书脊': () => { c[1][2].show(); c[1][3].show(0.4, 0.5); } });
  say('Value 是找到我以后给你什么，就是书里的内容。', { 'Value': () => { c[2][0].pop(); c[2][1].show(); }, '内容': () => { c[2][2].show(); c[2][3].show(0.4, 0.5); } });
  c.forEach(r => r.slice(1).forEach(e => e.hide()));
  const xs = [390, 960, 1530];
  const t = NAMES.map((n, i) => tok(xs[i], 650, n, { w: 200, h: 90, size: 48 }));
  const v = xs.map(x => [['Q', QC], ['K', KC], ['V', VC]].map(([s, p], j) => box(x + (j - 1) * 130, 810, 110, 80, s, p, { size: 40 })));
  say('每一个 token 都身兼三职，各准备一份 Q、一份 K、一份 V。', {
    '每一个': () => t.forEach((b, i) => b.show(0.4, i * 0.15)),
    'Q': () => v.forEach(r => r[0].show()), 'K': () => v.forEach(r => r[1].show()), 'V': () => v.forEach(r => r[2].show()),
  });
});

// ------------------------------------------------------------------ 5
scene('不是只选一个', () => {
  heading('和 map 有一个重要的差别', { on: true });
  svg('line', { x1: 960, x2: 960, y1: 210, y2: 710, stroke: LINE, 'stroke-width': 3 });
  const hl = big(480, 250, 'map：选一个'), hr = big(1440, 250, 'attention：按比例混合');
  const rows = (x0, values) => NAMES.slice(0, 2).map((n, i) => { const y = 390 + i * 130; return { t: tok(x0, y, n, { w: 130 }), b: bar(x0 + 90, y, 420, values[i], 1, i ? SPM : GRAY, { inside: 999 }), v: values[i], y, x: x0 }; });
  const L = [0, 1].map(i => tok(200, 390 + i * 130, NAMES[i], { w: 130 })), R = [0, 1].map(i => tok(1080, 390 + i * 130, NAMES[i], { w: 130 }));
  const barE = (x, y, pal) => { const b = box(x, y, 1, 56, '', pal, { solid: true, r: 6 }); return { to: (w, d = 0.8) => { b.show(0.1); b.to({ w, x: x + w / 2 }, d); }, hide: () => b.hide() }; };
  const l1 = barE(290, 520, SPM), r0 = barE(1170, 390, GRAY), r1 = barE(1170, 520, SPM);
  const n0 = label(330, 390, '0%', { size: 36 }), n1 = big(830, 520, '100%', { size: 36 });
  const m0 = big(1300, 390, '10%', { size: 36 }), m1 = big(1745, 520, '90%', { size: 36 });
  say('map 只有完全相等，才算找到，而且只拿一个。', {
    'map': () => { hl.show(); L.forEach(e => e.show()); }, '只拿一个': () => { l1.to(440); n0.show(); n1.show(0.4, 0.5); },
  });
  say('Attention 不一样。它先算出有多像，再把所有的 Value，按比例混合。', {
    'Attention': () => { hr.show(); R.forEach(e => e.show()); }, '有多像': () => { r0.to(50); r1.to(450); },
  });
  const ex = big(1440, 670, '0.9 × 7 = 6.3', { size: 46, color: VC[0] });
  say('比如 90% 像 D7，就拿走 90% 的 7。', { '90% 像': () => { m0.show(); m1.show(); }, '90% 的': () => ex.show() });
  const q = big(960, 760, '为什么不直接选最像的那个？');
  // Where the result lies; it has no scale, it only shows whether it moves.
  const gauge = (x, pal) => {
    const parts = [label(x - 20, 670, '结果', { size: 34, anchor: 'end' }), box(x + 230, 670, 460, 10, '', GRAY, { r: 5 }), box(x + 380, 670, 44, 44, '', pal, { solid: true, r: 22 })];
    return { show: () => showAll(parts, 0), dot: parts[2], x: x + 380 };
  };
  const still = gauge(290, GRAY), moves = gauge(1170, VC);
  say('为什么不直接选最像的那个？因为那样没办法训练。', { '为什么不': () => q.show(), '没办法': () => q.to({ color: RED[0] }) });
  const a = label(480, 860, '权重改一点点 → 选到的还是它，结果不动', { size: 36, color: RED[0] });
  const b = label(1440, 860, '权重改一点点 → 比例跟着变一点', { size: 36, color: SPM[0] });
  say('训练要一点点改权重。只选一个的话，怎么改都看不出进步。', { '改权重': () => q.pop(), '只选一个': () => { a.show(); still.show(); }, '看不出': () => still.dot.pop() });
  say('按比例混合，权重动一点，结果也跟着动一点。', {
    '按比例': () => { b.show(); ex.hide(); moves.show(); }, '权重动': () => { m0.hide(); m1.hide(); r1.to(478, 0.8); r0.to(24, 0.8); }, '结果也': () => moves.dot.to({ x: moves.x + 45 }, 0.8),
  });
});

// ------------------------------------------------------------------ 6
scene('先把 token 变成数字', () => {
  heading('每个 token：4 个数字', { on: true });
  const xs = [620, 870, 1120, 1370], Y = i => 420 + i * 140;
  const head = ['是 A 吗', '是 D 吗', '数字', '是问题吗'].map((s, i) => big(xs[i], 290, s, { size: 36 }));
  const t = NAMES.map((n, i) => tok(340, Y(i), n, { w: 180, h: 100, size: 52 }));
  const data = [[1, 0, 3, 0], [0, 1, 7, 0], [0, 1, 0, 1]];
  const m = data.map((r, i) => r.map((v, j) => box(xs[j], Y(i), 190, 100, v, GRAY, { size: 52 })));
  const name = big(1640, Y(1), 'x', { size: 80, color: GOLD[0] });
  say('计算机只认识数字。为了能手算，我们直接给每个 token 规定四个数字。', { '四个数字': () => t.forEach((b, i) => b.show(0.4, i * 0.12)) });
  say('依次是：是不是 A，是不是 D，数字是几，是不是问题。', {
    '是不是 A': () => head[0].show(), '是不是 D': () => head[1].show(), '数字是几': () => head[2].show(), '是不是问题': () => head[3].show(),
  });
  say('A3 就是 1，0，3，0。D7 是 0，1，7，0。', { '1，0': () => m[0].forEach((c, j) => c.show(0.3, j * 0.35)), '0，1': () => m[1].forEach((c, j) => c.show(0.3, j * 0.35)) });
  say('D 问号是 0，1，0，1。它是 D，没有数字，而且是个问题。', {
    '0，1': () => m[2].forEach((c, j) => c.show(0.3, j * 0.35)), '它是 D': () => paint(m[2][1], GOLD), '没有数字': () => m[2][2].pop(), '是个问题': () => paint(m[2][3], GOLD),
  });
  say('这张表就叫做 x。', { '叫做 x': () => { name.show().pop(); m.forEach(r => r.forEach(c => paint(c, GOLD))); } });
});

// ------------------------------------------------------------------ 7
scene('亲手算一个 Key', () => {
  heading('x 经过一个全连接层，就得到 Key', { on: true });
  const xs = [560, 800, 1040, 1280], H = ['是 A', '是 D', '数字', '问题'];
  H.forEach((s, i) => label(xs[i], 225, s, { on: true }));
  const lx = big(280, 300, 'x（D?）', { size: 38, on: true });
  const x = [0, 1, 0, 1].map((v, i) => box(xs[i], 300, 170, 80, v, GOLD, { size: 42, on: true }));
  const lw = big(280, 430, 'Wk 第 0 行', { size: 36, color: KC[0] });
  const w = [2, 0, 0, -2].map((v, i) => box(xs[i], 430, 170, 80, v, KC, { size: 42 }));
  const prod = ['0×2', '1×0', '0×0', '1×(−2)'].map((s, i) => big(xs[i], 540, s, { size: 40 }));
  const sum = big(1520, 540, '= −2', { size: 52, color: KC[0] });
  say('x 乘上一个矩阵 Wk，就得到 Key。这一步就是全连接层。', { 'x': () => x.forEach((c, i) => c.pop(i * 0.1)), 'Wk': () => { lw.show(); w.forEach((c, i) => c.show(0.3, i * 0.1)); } });
  const step = i => () => { fly(String([0, 1, 0, 1][i]), [xs[i], 300], [xs[i], 540], GOLD); fly(w[i].target.label, [xs[i], 430], [xs[i], 540], KC); prod[i].show(0.3, 0.7); };
  say('算 D 问号的 Key，上下对应相乘：0 乘 2，1 乘 0，0 乘 0，1 乘负 2。', { '0 乘 2': step(0), '1 乘 0': step(1), '0 乘 0': step(2), '1 乘负': step(3) });
  say('四个加起来，等于负 2。', { '加起来': () => sum.show().pop() });
  const lw2 = big(280, 680, 'Wk 第 1 行', { size: 36, color: KC[0] });
  const w2 = [0, 2, 0, -2].map((v, i) => box(xs[i], 680, 170, 80, v, KC, { size: 42 }));
  const prod2 = ['0×0', '1×2', '0×0', '1×(−2)'].map((s, i) => big(xs[i], 790, s, { size: 40 }));
  const sum2 = big(1520, 790, '= 0', { size: 52, color: KC[0] });
  say('第二个数，用第二行权重：0，2，0，负 2。', { '第二行': () => lw2.show(), '0，2': () => w2.forEach((c, i) => c.show(0.3, i * 0.25)) });
  say('1 乘 2，加上 1 乘负 2，刚好抵消，等于 0。', { '1 乘 2': () => { prod2[0].show(); prod2[1].show(); }, '1 乘负': () => { prod2[2].show(); prod2[3].show(); }, '等于 0': () => sum2.show().pop() });
  const res = box(1710, 665, 270, 100, 'K = [−2, 0]', KC, { size: 40, solid: true, mono: true });
  say('所以 D 问号的 Key，是负 2 和 0。', { '负 2': () => res.show().pop() });
  [prod, prod2].flat().concat(sum, sum2).forEach(e => e.to({ o: 0.3 }));
  say('Wk 在做什么？我是 A，第一个数放 2；我是 D，第二个数放 2。', {
    '我是 A': () => { paint(w[0], GOLD); w[0].pop(); }, '我是 D': () => { paint(w2[1], GOLD); w2[1].pop(); },
  });
  say('但是，如果我是一个问题，两个数都减 2。', { '两个数': () => { [w[3], w2[3]].forEach(c => { paint(c, RED); c.pop(); }); } });
  say('为什么要减？D 问号自己也在找答案。不减的话，它会觉得自己最像自己，对着自己发呆。', { '自己也在': () => x[3].pop(), '发呆': () => res.pop() });
  const note = label(960, 915, '这里的数字是为了好懂而挑的；真正的模型里，全部由训练决定', { size: 34 });
  say('这些数字是我们挑的。真正的模型里，全部由训练决定。', { '全部由': () => note.show() });
});

// ------------------------------------------------------------------ 8
scene('Q、K、V 三张表', () => {
  heading('同一个 x，三个不同的矩阵', { on: true });
  const cols = [['Q = x · Wq', '我想找哪个字母', QC, [[2, 0], [0, 2], [0, 2]], 420], ['K = x · Wk', '我能告诉你哪个字母', KC, [[2, 0], [0, 2], [-2, 0]], 960], ['V = x · Wv', '我给你：数字、是否问题', VC, [[3, 0], [7, 0], [0, 1]], 1500]];
  const names = NAMES.map((n, i) => tok(150, 460 + i * 165, n, { on: true }));
  const T = cols.map(([title, sub, pal, data, x]) => ({ h: big(x, 250, title, { size: 46, color: pal[0] }), s: label(x, 320, sub, { size: 34 }), m: matrix(x - 75, 460, data, pal, { w: 140, h: 130, size: 58, gy: 35 }) }));
  const fill = (k, i) => () => showAll(T[k].m[i], 0.15);
  say('用同样的办法，三个矩阵，算出三张表。', { '三个矩阵': () => T.forEach((c, i) => c.h.show(0.4, i * 0.2)) });
  say('Q 是我想找哪个字母。A3 是 2 和 0，D7 是 0 和 2。', { 'Q ': () => T[0].h.pop(), '哪个字母': () => T[0].s.show(), 'A3': fill(0, 0), 'D7': fill(0, 1) });
  say('D 问号是 0 和 2，意思是我想找 D。', { 'D 问号': fill(0, 2), '找 D': () => T[0].m[2][1].to({ fill: GOLD[1], stroke: GOLD[0] }).pop() });
  say('K 是我能告诉你哪个字母：牌子上分别写着 A 和 D。', { 'K 是': () => T[1].s.show(), '牌子': fill(1, 0), 'A 和': fill(1, 1) });
  say('D 问号就是刚算的，负 2 和 0。', { '负 2': fill(1, 2) });
  say('V 是我给出的内容：第一个数是数字，第二个记录是不是问题。', {
    'V 是': () => T[2].s.show(), '第一个数': () => [0, 1, 2].forEach(i => T[2].m[i][0].show(0.3, i * 0.35)), '第二个': () => [0, 1, 2].forEach(i => T[2].m[i][1].show(0.3, i * 0.2)),
  });
});

// ------------------------------------------------------------------ 9
scene('点积：有多像', () => {
  heading('怎么算「有多像」？用点积', { on: true });
  const O = [560, 560], U = 150;
  svg('line', { x1: 200, x2: 920, y1: O[1], y2: O[1], stroke: LINE, 'stroke-width': 3 });
  svg('line', { x1: O[0], x2: O[0], y1: 230, y2: 890, stroke: LINE, 'stroke-width': 3 });
  // An arrow from the origin that can be turned: 0 degrees points up.
  const needle = (pal, width, dx) => {
    const node = svg('g', {});
    svg('line', { x1: dx, x2: dx, y1: 0, y2: -2 * U + 26, stroke: pal[0], 'stroke-width': width }, node);
    svg('polygon', { points: `${dx},${-2 * U} ${dx - width * 1.5},${-2 * U + 34} ${dx + width * 1.5},${-2 * U + 34}`, fill: pal[0] }, node);
    return new El(node, { angle: 0, o: 0 }, (n, v) => n.setAttribute('transform', `translate(${O[0]} ${O[1]}) rotate(${v.angle})`));
  };
  const k = needle(KC, 20, 0), q = needle(QC, 8, 0);
  const lq = big(1280, 280, 'Q = [0, 2]', { size: 50, color: QC[0] }), lk = big(1280, 370, 'K = [0, 2]', { size: 50, color: KC[0] });
  const f = big(1280, 530, '0×0 + 2×2', { size: 56 });
  const eq = big(1180, 660, '=', { size: 80 });
  const val = number(1330, 670, 4, { size: 130, color: GOLD[0] });
  const word = big(1280, 820, '方向一样：分数高', { size: 46, color: SPM[0] });
  say('现在有了 Q 和 K，怎么知道它们有多像？用点积。', { 'Q': () => q.show(), 'K': () => k.show(), '点积': () => { lq.show(); lk.show(); } });
  say('点积的算法很简单：对应的数字相乘，再全部加起来。', { '相乘': () => f.show(), '加起来': () => { eq.show(); val.show(); } });
  say('把它们想成两个箭头。方向一样，点积就大，这里是 4。', { '两个箭头': () => { q.pop(); }, '是 4': () => { word.show(); val.pop(); } });
  const turn = (deg, ks, fs, v, w, color) => () => { k.to({ angle: deg }, 1); lk.to({ str: ks }, 0.01, 0.5); f.to({ str: fs }, 0.01, 0.5); val.to({ value: v }, 1); word.to({ str: w, color }, 0.01, 0.8); };
  say('把 K 转到垂直，点积是 0：两个没什么关系。', { '垂直': turn(90, 'K = [2, 0]', '0×2 + 2×0', 0, '互相垂直：没有关系', SOFT) });
  say('转到反方向，点积是负 4：正好对着干。', { '反方向': turn(180, 'K = [0, −2]', '0×0 + 2×(−2)', -4, '方向相反：分数是负的', RED[0]) });
  say('所以点积正好当分数用，分数越高，越值得看。', { '当分数': turn(0, 'K = [0, 2]', '0×0 + 2×2', 4, '点积 = 「有多像」的分数', GOLD[0]) });
});

// ------------------------------------------------------------------ 10
scene('D? 去比对每一个 Key', () => {
  heading('D? 的 Query，比对三个 Key', { on: true });
  const ql = label(230, 280, 'Q（D?）', { color: QC[0], weight: 600 });
  const q = [0, 2].map((v, i) => box(180 + i * 100, 370, 90, 90, v, QC, { size: 50, on: true }));
  ql.show();
  const Y = i => 370 + i * 190;
  const K = [[2, 0], [0, 2], [-2, 0]];
  const t = NAMES.map((n, i) => tok(490, Y(i), n, { on: true }));
  label(700, 260, 'K', { color: KC[0], weight: 600, on: true });
  const k = K.map((r, i) => r.map((v, j) => box(650 + j * 100, Y(i), 90, 90, v, KC, { size: 46, on: true })));
  const terms = [['0×2', '2×0'], ['0×0', '2×2'], ['0×(−2)', '2×0']];
  const f = terms.map((r, i) => [big(1040, Y(i), r[0], { size: 48 }), big(1180, Y(i), '+', { size: 48 }), big(1320, Y(i), r[1], { size: 48 })]);
  const res = [0, 4, 0].map((v, i) => box(1590, Y(i), 190, 100, '= ' + v, GOLD, { size: 52 }));
  const pair = (i, j) => () => { fly(String([0, 2][j]), [180 + j * 100, 370], [1040 + j * 280, Y(i)], QC); fly(String(K[i][j]), [650 + j * 100, Y(i)], [1040 + j * 280, Y(i)], KC); f[i][j * 2].show(0.3, 0.75); if (j) f[i][1].show(0.3, 0.6); };
  say('现在轮到主角了。D 问号的 Query 是 0 和 2，我们拿它和每一个 Key 做点积。', { '主角': () => t[2].to({ stroke: QC[0], fill: QC[1] }).pop(), '0 和 2': () => q.forEach(e => e.pop()) });
  say('和 A3 比：0 乘 2，加 2 乘 0，等于 0。', { '0 乘 2': pair(0, 0), '2 乘 0': pair(0, 1), '等于 0': () => res[0].show() });
  say('和 D7 比：0 乘 0，加 2 乘 2，等于 4。', { '0 乘 0': pair(1, 0), '2 乘 2': pair(1, 1), '等于 4': () => res[1].show() });
  say('和它自己比：0 乘负 2，加 2 乘 0，还是 0。', { '0 乘负': pair(2, 0), '2 乘 0': pair(2, 1), '还是 0': () => res[2].show() });
  const found = big(960, 900, '4 分最高：它自己找到了 D7！', { size: 46, color: SPM[0] });
  say('D7 分数最高。没写一个 if，它自己就找到了 D7。', { 'D7 分数': () => { res[1].to({ w: 230 }).pop(); paint(t[1], SPM); }, '找到了': () => found.show() });
});

// ------------------------------------------------------------------ 11
scene('全部一起算：矩阵乘法', () => {
  heading('每个 token 问每个 token：Q · Kᵀ', { on: true });
  const gx = [1000, 1150, 1300], gy = [560, 690, 820];
  const Q = [[2, 0], [0, 2], [0, 2]], KT = [[2, 0, -2], [0, 2, 0]], S = [[4, 0, -4], [0, 4, 0], [0, 4, 0]];
  const ql = big(510, 450, 'Q', { color: QC[0] }), kl = big(690, 285, 'Kᵀ', { color: KC[0] });
  const qm = matrix(455, gy[0], Q, QC, { w: 100, h: 100, size: 46, gy: 30 });
  const qn = NAMES.map((n, i) => label(340, gy[i], n, { mono: true, size: 38 }));
  const km = matrix(gx[0], 240, KT, KC, { w: 120, h: 80, size: 42, gx: 30 });
  const kn = NAMES.map((n, i) => label(gx[i], 420, n, { mono: true, size: 38 }));
  const cell = S.map((r, i) => r.map((v, j) => box(gx[j], gy[i], 130, 100, '', GOLD, { size: 52 })));
  say('其实每个 token 都要问一遍，一共 3 乘 3，9 个分数。', {
    '每个': () => { ql.show(); showAll(qm.flat().concat(qn)); }, '9 个': () => flat(cell).forEach((c, i) => c.show(0.3, i * 0.08)),
  });
  say('写成矩阵，就是 Q 乘 K 的转置。', { 'Q 乘': () => ql.pop(), 'K 的转置': () => { kl.show(); showAll(km.flat().concat(kn), 0.08); } });
  say('转置就是行列互换，横着的 Key 现在竖起来了。', { '行列': () => kl.pop(), '竖起来': () => [0, 1, 2].forEach(j => [0, 1].forEach(i => km[i][j].pop(j * 0.35))) });
  const rowMark = box(510, gy[2], 240, 118, '', DMA, { sw: 7 }), colMark = box(gx[1], 285, 136, 190, '', DMA, { sw: 7 });
  [rowMark, colMark].forEach(b => b.node.firstChild.setAttribute('fill-opacity', 0));
  const calc = big(1640, 560, '', { size: 40 });
  const put = (i, j, delay = 0) => { cell[i][j].to({ label: String(S[i][j]) }, 0.01, delay + 0.25).pop(delay + 0.25); };
  const aim = (i, j, delay = 0) => { rowMark.show(0.2, delay).to({ y: gy[i] }, 0.3, delay); colMark.show(0.2, delay).to({ x: gx[j] }, 0.3, delay); };
  say('每一格，就是 Q 的一行，和上面一列做点积。', { 'Q 的一行': () => aim(2, 1), '一列': () => colMark.pop() });
  say('比如这一格：0 乘 0，加 2 乘 2，是 4，正是刚才的答案。', { '0 乘 0': () => calc.to({ str: '0×0 + 2×2' }, 0.01).show(), '是 4': () => { calc.to({ str: '0×0 + 2×2 = 4' }, 0.01); put(2, 1); } });
  say('D 问号这一行和 D7 那一行，都是 0，4，0。', {
    'D 问号': () => { calc.hide(); [0, 2].forEach((j, n) => { aim(2, j, n * 0.4); put(2, j, n * 0.4); }); }, 'D7': () => [0, 1, 2].forEach(j => { aim(1, j, j * 0.35); put(1, j, j * 0.35); }),
  });
  const hw = label(1640, 690, '每一格互不相关', { size: 34 }), hw2 = label(1640, 750, '硬件可以同时算', { size: 34 });
  say('A3 那一行是 4，0，负 4。9 个分数，全部到齐。', { 'A3': () => aim(0, 0), '4，': () => [0, 1, 2].forEach(j => { aim(0, j, j * 0.4); put(0, j, j * 0.4); }), '到齐': () => { hw.show(0.4, 0.6); hw2.show(0.4, 0.9); rowMark.hide(); colMark.hide(); flat(cell).forEach((c, i) => c.pop(i * 0.05)); } });
});

// ------------------------------------------------------------------ 12
scene('除以 √d', () => {
  heading('分数还要除以 √d', { on: true });
  const gx = i => 420 + i * 190, gy = i => 420 + i * 130;
  NAMES.forEach((n, i) => { label(250, gy(i), n, { mono: true, size: 38, on: true }); label(gx(i), 320, n, { mono: true, size: 38, on: true }); });
  const S = [['4', '0', '-4'], ['0', '4', '0'], ['0', '4', '0']], D = [['2.83', '0.00', '-2.83'], ['0.00', '2.83', '0.00'], ['0.00', '2.83', '0.00']];
  const m = S.map((r, i) => r.map((v, j) => box(gx(j), gy(i), 170, 110, v, GOLD, { size: 48, on: true })));
  const d = big(1400, 330, 'd = Key 里有几个数字 = 2', { size: 40 }), r = big(1400, 440, '√2 ≈ 1.414', { size: 60, color: MXU[0] });
  const ex = big(1400, 600, '4 ÷ 1.414 = 2.83', { size: 56 }), ex2 = label(1400, 700, '0 ÷ 1.414 = 0', { size: 44 });
  say('公式里还有一步：分数要除以根号 d。', { '除以': () => r.show() });
  say('d 是 Key 里有几个数字，这里是 2。根号 2 约等于 1.414。', { '几个数字': () => d.show(), '1.414': () => r.to({ str: '√d = √2 ≈ 1.414' }, 0.01).pop() });
  say('4 除以它是 2.83，0 还是 0。整张表都除一遍。', { '4 除以': () => { ex.show(); m[1][1].pop(); }, '0 还是': () => ex2.show(), '整张': () => D.forEach((row, i) => row.forEach((v, j) => m[i][j].to({ label: v }, 0.01, (i + j) * 0.15).pop((i + j) * 0.15))) });
  const why = big(960, 870, '为什么偏偏是根号 d？', { size: 50, color: RED[0] });
  say('可是为什么偏偏是根号 d？做个实验就知道了。', { '为什么': () => why.show(), '做个实验': () => why.pop() });
});

// ------------------------------------------------------------------ 13
scene('实验：d 越大，分数越大', () => {
  const h = heading('点积是 d 个乘积加起来', { on: true });
  const many = [4, 64].map((n, k) => Array.from({ length: n }, (_, i) => box(k ? 330 + (i % 32) * 40 : 330 + i * 40, (k ? 420 : 280) + Math.floor(i / 32) * 46, 34, 38, '', GOLD, { r: 5, sw: 2 })));
  const l1 = big(200, 280, 'd = 4', { size: 36 }), l2 = big(200, 443, 'd = 64', { size: 36 });
  const note = big(960, 640, '加的项越多，总和摆动得越大', { size: 46 });
  say('点积是 d 个乘积加起来。d 越大，项越多，分数就可能越大。', { 'd 个': () => { l1.show(); showAll(many[0]); }, '越大，项': () => { l2.show(); many[1].forEach((c, i) => c.show(0.2, i * 0.015)); }, '可能越大': () => note.show() });
  [l1, l2, note, ...many.flat()].forEach(e => e.hide());
  h.to({ str: '随机的 Query 和 Key，8 个 token，平均 2000 次' }, 0.01);
  const D = [4, 64, 1024], Y = i => 300 + i * 120;
  const bars = [2.0, 8.0, 32.2].map((v, i) => { label(380, Y(i), 'd = ' + D[i], { anchor: 'end', size: 40 }).show(); return bar(420, Y(i), 1100, v, 32.2, GOLD, { h: 64, size: 36 }); });
  const t1 = label(960, 690, '分数的典型大小', { size: 36 });
  const roots = ['√4 = 2', '√64 = 8', '√1024 = 32'].map((s, i) => big(1720, Y(i), s, { size: 36, color: MXU[0] }));
  say('用随机向量量一量。d 是 4，分数的典型大小是 2；64 是 8；1024 是 32。', {
    '随机': () => t1.show(), '是 2': () => bars[0].grow(), '是 8': () => bars[1].grow(), '是 32': () => bars[2].grow(),
  });
  say('正好就是根号 d。除以它，大小就拉回来了。', { '正好': () => roots.forEach((r, i) => r.show(0.4, i * 0.3)), '拉回来': () => roots.forEach((r, i) => r.pop(i * 0.1)) });
  bars.forEach(b => b.hide()); roots.forEach(r => r.hide()); t1.hide();
  const h1 = big(760, 215, '直接 softmax', { size: 36, color: RED[0] }), h2 = big(1440, 215, '除以 √d 之后', { size: 36, color: SPM[0] });
  const raw = [57, 88, 97].map((v, i) => bar(420, Y(i), 540, v, 100, RED, { h: 64, size: 36, unit: '%' }));
  const fix = [37, 36, 36].map((v, i) => bar(1190, Y(i), 540, v, 100, SPM, { h: 64, size: 36, unit: '%', inside: 150 }));
  const t2 = label(960, 690, '最大的那个比例：8 个 token 里，一个就拿走多少', { size: 36 });
  say('不除的话，softmax 后最大的比例是 57%，88%，97%。', {
    'softmax': () => { h1.show(); t2.show(); }, '57%': () => raw[0].grow(), '88%': () => raw[1].grow(), '97%': () => raw[2].grow(),
  });
  say('注意力几乎全挤在一个 token 上。权重改一点，结果不动，就学不动了。', { '全挤': () => t2.to({ color: RED[0] }), '学不动': () => h1.pop() });
  say('除以根号 d 以后，不管 d 是多少，都在 36% 左右。', { '除以': () => { h2.show(); t2.to({ color: SOFT }); }, '36%': () => fix.forEach((b, i) => b.grow(0.6)) });
});

// ------------------------------------------------------------------ 14
scene('Softmax：把分数变成比例', () => {
  heading('D? 这一行：softmax', { on: true });
  const Y = i => 370 + i * 150;
  NAMES.forEach((n, i) => tok(230, Y(i), n, { on: true }));
  const H = [['分数', 470], ['取 exp', 760], ['÷ 总和', 1130], ['比例', 1500]].map(([s, x]) => label(x, 260, s, { size: 36, weight: 600 }));
  H[0].show();
  const sc = ['0.00', '2.83', '0.00'].map((v, i) => box(470, Y(i), 170, 90, v, GOLD, { size: 42, on: true }));
  const ex = ['1.00', '16.92', '1.00'].map((v, i) => box(760, Y(i), 190, 90, v, GOLD, { size: 42 }));
  const a1 = [0, 1, 2].map(i => arrow([[565, Y(i)], [655, Y(i)]], { width: 5 }));
  const div = ['1.00 ÷ 18.92', '16.92 ÷ 18.92', '1.00 ÷ 18.92'].map((v, i) => big(1130, Y(i), v, { size: 40 }));
  const p = ['0.053', '0.894', '0.053'].map((v, i) => box(1500, Y(i), 190, 90, v, DMA, { size: 42 }));
  say('接着要把分数变成比例，用第 03 章的 softmax。', { '比例': () => H[3].show(), 'softmax': () => H[1].show() });
  say('第一步，每个分数取 exp：全部变正数，大的更大。', { '取 exp': () => a1.forEach((a, i) => a.to({ p: 1 }, 0.4, i * 0.1)) });
  const go = i => () => { fly(sc[i].target.label, [470, Y(i)], [760, Y(i)], GOLD, 0, { w: 150, h: 80, size: 40 }); ex[i].show(0.3, 0.7); };
  say('0 的 exp 是 1。2.83 的 exp 是 16.92。最后一个也是 1。', { '0 的': go(0), '2.83': go(1), '最后一个': go(2) });
  const sl = big(760, 800, '总和 18.92', { size: 48, color: GOLD[0] });
  const line = arrow([[640, 738], [880, 738]], { head: 1, width: 4 });
  say('第二步，三个数加起来，总和是 18.92。', { '加起来': () => line.to({ p: 1 }), '18.92': () => { ex.forEach((e, i) => fly(e.target.label, [760, Y(i)], [760, 800], GOLD, i * 0.1)); sl.show(0.3, 0.9); } });
  say('每个再除以总和，得到 0.053，0.894，0.053，加起来刚好是 1。', {
    '除以': () => { H[2].show(); div.forEach((d, i) => d.show(0.4, i * 0.15)); }, '0.053': () => p[0].show(), '0.894': () => p[1].show(), '0.053#1': () => p[2].show(), '刚好': () => p.forEach((e, i) => e.pop(i * 0.1)),
  });
  [sl, line, ...div, ...ex, ...a1, ...sc, H[0], H[1], H[2]].forEach(e => e.hide());
  p.forEach((e, i) => e.to({ x: 430 }, 0.7));
  H[3].to({ x: 430 }, 0.7);
  const bars = [5.3, 89.4, 5.3].map((v, i) => bar(560, Y(i), 1100, v, 100, i === 1 ? SPM : GRAY, { h: 80, size: 40, unit: '%' }));
  const note = big(960, 850, 'D? 把 89.4% 的注意力放在 D7 上', { size: 48 });
  say('换成百分比：D 问号把 89.4% 的注意力，放在 D7 身上。', { '百分比': () => bars.forEach(b => b.grow()), '89.4%': () => { note.show(); p[1].pop(); } });
});

// ------------------------------------------------------------------ 15
scene('因果遮罩：不准看未来', () => {
  heading('因果遮罩：第 t 个 token，只能看自己和前面', { on: true });
  const words = ['今天', '天气', '很', '好'].map((w, i) => box(600 + i * 240, 420, 200, 110, w, GRAY, { size: 52 }));
  const guess = arrow([[1080, 355], [1080, 290], [1320, 290], [1320, 355]], { color: QC[0], width: 8, head: 26 });
  const peek = big(960, 600, '偷看到答案，直接抄', { color: RED[0] });
  say('GPT 一个字一个字往后写。写第 1 个时，第 2 个还不存在。', { 'GPT': () => words[0].show(), '第 2 个': () => words[1].show() });
  say('可是训练时，整句话已经摆在那里。', { '整句话': () => { words[2].show(); words[3].show(0.4, 0.3); } });
  say('让模型看着「很」猜下一个字，如果能偷看「好」，直接抄就行了，什么都学不到。', { '看着': () => paint(words[2], QC), '猜下一个': () => guess.to({ p: 1 }), '偷看': () => { paint(words[3], RED); peek.show(); }, '学不到': () => peek.pop() });
  [guess, peek, ...words].forEach(e => e.hide());
  const gx = i => 640 + i * 200, gy = i => 400 + i * 130;
  const ax = [...NAMES.map((n, i) => label(440, gy(i), n, { mono: true, size: 38 })), ...NAMES.map((n, i) => label(gx(i), 290, n, { mono: true, size: 38 }))];
  const D = [['2.83', '0.00', '-2.83'], ['0.00', '2.83', '0.00'], ['0.00', '2.83', '0.00']];
  const m = D.map((r, i) => r.map((v, j) => box(gx(j), gy(i), 180, 110, v, GOLD, { size: 46 })));
  const fut = big(1490, 400, 'A3 后面的，都是「未来」', { size: 40, color: RED[0] });
  say('回到分数表。对第一个 token A3 来说，后面两个都是未来。', {
    '分数表': () => { showAll(ax); showAll(flat(m), 0.05); }, 'A3': () => paint(m[0][0], SPM), '后面': () => { [1, 2].forEach(j => paint(m[0][j], RED)); fut.show(); },
  });
  say('所以右上角这三格，全部遮住。', { '右上角': () => [[0, 1], [0, 2], [1, 2]].forEach(([i, j], k) => { paint(m[i][j], RED); m[i][j].to({ label: '×' }, 0.01, k * 0.3).pop(k * 0.3); }) });
  const c = text(960, 830, 'size_t visible = causal ? t + 1 : tokens;', { size: 40, mono: true, weight: 600 });
  const inf = label(960, 905, '很多教科书：把分数设成负无穷大，exp(−∞) = 0，效果一样', { size: 34 });
  say('遮住的格子不参加 softmax。代码里只是让循环少走几步。', { '不参加': () => fut.to({ str: '遮住的格子：比例是 0' }, 0.01), '代码里': () => { c.show(); inf.show(0.4, 1); } });
});

// ------------------------------------------------------------------ 16
scene('遮罩以后的比例', () => {
  heading('每一行单独做 softmax', { on: true });
  const gx = i => 640 + i * 220, gy = i => 390 + i * 140;
  NAMES.forEach((n, i) => { label(430, gy(i), n, { mono: true, size: 40, on: true }); label(gx(i), 280, n, { mono: true, size: 40, on: true }); });
  const D = [['2.83', '×', '×'], ['0.00', '2.83', '×'], ['0.00', '2.83', '0.00']];
  const W = [['1.00', '0', '0'], ['0.06', '0.94', '0'], ['0.05', '0.89', '0.05']];
  const m = D.map((r, i) => r.map((v, j) => box(gx(j), gy(i), 200, 120, v, v === '×' ? RED : GOLD, { size: 48, on: true })));
  const sum = [0, 1, 2].map(i => label(1420, gy(i), '加起来 = 1', { size: 38, color: SPM[0] }));
  const row = (i) => () => W[i].forEach((v, j) => { m[i][j].to({ label: v }, 0.01, j * 0.2).pop(j * 0.2); if (j <= i) { const hex = mix('#FFFFFF', DMA[0], Number(v) * 0.85); m[i][j].to({ fill: hex, stroke: DMA[0] }, 0.4, j * 0.2); } else m[i][j].to({ fill: GRAY[1], stroke: GRAY[0] }); });
  say('然后每一行单独做 softmax。', { '每一行': () => [0, 1, 2].forEach(i => m[i].forEach(c => c.pop(i * 0.3))) });
  say('第一行只剩自己，比例是 100%。', { '只剩': row(0), '100%': () => sum[0].show() });
  say('第二行，D7 看自己占 0.94，看 A3 占 0.06。', { '第二行': row(1), '0.06': () => sum[1].show() });
  say('第三行就是刚才手算的，0.05，0.89，0.05。', { '第三行': row(2), '0.89': () => sum[2].show() });
  const note = big(960, 850, '顺序不能反：先遮住，再 softmax', { size: 46, color: RED[0] });
  say('顺序不能反：先遮住，再 softmax，每一行加起来才是 1。', { '先遮住': () => note.show(), '才是 1': () => sum.forEach((s, i) => s.pop(i * 0.15)) });
});

// ------------------------------------------------------------------ 17
scene('最后一步：混合 Value', () => {
  heading('用比例去混合 Value', { on: true });
  const Y = i => 360 + i * 135;
  NAMES.forEach((n, i) => tok(210, Y(i), n, { on: true }));
  label(450, 245, '比例', { color: DMA[0], weight: 600, on: true }); label(720, 245, 'Value', { color: VC[0], weight: 600, on: true });
  const p = ['0.053', '0.894', '0.053'].map((v, i) => box(450, Y(i), 190, 86, v, DMA, { size: 42, on: true }));
  const v = [['3', '0'], ['7', '0'], ['0', '1']].map((r, i) => r.map((x, j) => box(665 + j * 110, Y(i), 100, 86, x, VC, { size: 42 })));
  const times = [0, 1, 2].map(i => big(580, Y(i), '×', { size: 40 }));
  const prod = ['0.16', '6.26', '0.00'].map((s, i) => box(1150, Y(i), 190, 86, s, GOLD, { size: 42 }));
  const eq = [0, 1, 2].map(i => big(970, Y(i), '=', { size: 44 }));
  say('最后一步，用比例去混合 Value。', { 'Value': () => { v.forEach((r, i) => r.forEach(e => e.show(0.3, i * 0.15))); times.forEach(e => e.show()); } });
  const mul = i => () => { fly(p[i].target.label, [450, Y(i)], [1150, Y(i)], DMA, 0, { w: 150, h: 76, size: 38 }); fly(v[i][0].target.label, [665, Y(i)], [1150, Y(i)], VC); eq[i].show(); prod[i].show(0.3, 0.75); v[i][0].pop(); };
  say('先看第一个数字。0.053 乘 3，大约是 0.16。', { '0.053 乘': mul(0) });
  say('0.894 乘 7 是 6.26，最大的一份。', { '0.894': mul(1), '最大': () => prod[1].to({ w: 220 }).pop() });
  say('D 问号自己的数字是 0。', { '自己的': mul(2) });
  const line = arrow([[1045, 700], [1255, 700]], { head: 1, width: 4 });
  const res = number(1150, 785, 0, { size: 84, color: VC[0], format: x => x.toFixed(2) });
  say('三份加起来：6.42。', { '加起来': () => { line.to({ p: 1 }, 0.3); prod.forEach((e, i) => fly(e.target.label, [1150, Y(i)], [1150, 785], GOLD, i * 0.05)); res.show(0.2, 0.3).to({ value: 6.42 }, 0.6, 0.3); }, '6.42': () => res.pop(0.3) });
  const f2 = label(960, 895, '第二个数字：0.053×0 + 0.894×0 + 0.053×1 = 0.05', { size: 38 });
  say('第二个数字同样算，得 0.05。', { '第二个': () => [0, 1, 2].forEach(i => v[i][1].pop(i * 0.1)), '0.05': () => f2.show() });
  const ans = box(1620, 495, 380, 200, '[6.42, 0.05]', VC, { size: 42, mono: true, sub: '正确答案是 7' });
  say('不是正好 7，因为还有一点比例分给了别人。', { '正好': () => ans.show().pop(), '分给了': () => { p[0].pop(); p[2].pop(); } });
  const res2 = big(1620, 660, '＋ D? 自己的向量', { size: 36, color: SPM[0] }), res3 = label(1620, 720, '（残差连接）', { size: 34 });
  say('这个结果通过残差，加回 D 问号的向量。从此，它就知道 D 大约是 7 了。', { '残差': () => { res2.show(); res3.show(); }, '就知道': () => ans.pop() });
});

// ------------------------------------------------------------------ 18
scene('从头到尾', () => {
  const f = figure(DIR + 'images/ch16_steps.svg', { w: 1600, y: 465, maxH: 730 });
  f.show();
  const formula = text(960, 900, 'Attention(Q, K, V) = softmax( Q · Kᵀ / √d ) · V', { size: 52, weight: 700, color: MXU[0] });
  const column = (a, b) => () => f.region(a, 75, b, 360);
  const at = s => { const t = [...f.node.querySelectorAll('text')].find(n => n.textContent === s); return +t.getAttribute('x'); };
  const col = (...names) => () => { const xs = names.map(at); f.region(Math.min(...xs) - 70, 75, Math.max(...xs) + 70, 410); };
  say('连起来就是四步：点积，除以根号 d，softmax，混合。', {
    '点积': col('点积'), '除以': col('÷ √2'), 'softmax': col('exp', 'softmax 比例'), '混合': col('Value（数字）', '比例 × Value'),
  });
  say('写成公式，就是论文里最有名的那一行。里面每个符号，你都亲手算过了。', { '公式': () => { f.clear(); formula.show(); }, '每个符号': () => formula.pop() });
});

// ------------------------------------------------------------------ 19
scene('看代码', () => {
  const c = code(SRC, 'for (size_t t = 0; t < tokens; t++) {', 'weights.resize(tokens, 0.0f);', 60, 130, { size: 30, width: 1800 });
  c.show();
  const chips = ['① 点积 ÷ √d', '② softmax', '③ 混合 Value'].map((s, i) => box(480 + i * 480, 790, 400, 110, s, GRAY, { size: 42, on: true }));
  const chip = k => chips.forEach((b, i) => paint(b, i === k ? DMA : GRAY));
  const sumline = text(960, 920, '0.053×[3, 0] + 0.894×[7, 0] + 0.053×[0, 1] = [6.42, 0.05]', { size: 40, weight: 700, color: VC[0] });
  say('代码非常短。外层循环，一个 token 一个 token 地处理。', { '外层': () => c.focus('for (size_t t') });
  say('有遮罩的话，只能看到 t 加 1 个。', { '只能': () => { c.focus('size_t visible'); } });
  say('第一步，我的 q 和每个看得到的 k 做点积，除以根号 d。', { '第一步': () => { c.focus('Vector scores;', 'for (size_t s = 0; s < visible'); chip(0); } });
  say('第二步 softmax，看不到的未来补 0。', { 'softmax': () => { c.focus('Vector weights = softmax'); chip(1); }, '补 0': () => c.focus('weights.resize') });
  c.hide();
  const c2 = code(SRC, '// Step 3: mix the values.', 'for (size_t i = 0; i < mixed.size', 60, 130, { size: 30, width: 1800 });
  c2.show(0.4, 0.3);
  say('第三步，按比例把 Value 混起来。', { '第三步': () => chip(2), '混起来': () => { c2.focus('for (size_t s', 'for (size_t i'); sumline.show(); } });
  [c2, sumline, ...chips].forEach(e => e.hide());
  const t = terminal(OUT, 'scores with the causal mask', '  D? [  6.42  0.05 ]', { x: 260, y: 110, width: 1400, size: 30, title: '$ ./build/ch16_attention' });
  t.show(0.4, 0.3).reveal('scores with', '  D? [  6.42', 0.04);
  say('跑一下。最上面是遮罩后的分数。', { '分数': () => t.focus('scores with', '  D? [  0.00  2.83  0.00 ]') });
  say('中间是比例，和手算的一样。', { '比例': () => t.focus('weights:', '  D? [  0.05') });
  say('最下面是输出：6.42 和 0.05，一个不差。', { '最下面': () => t.focus('output:', '  D? [  6.42'), '6.42': () => t.focus('  D? [  6.42') });
});

// ------------------------------------------------------------------ 20
scene('多头：第二个问题', () => {
  const h = heading('一个头，只能问一个问题', { on: true });
  const q1 = box(560, 420, 620, 200, '「他」是谁？', GRAY, { size: 50 }), q2 = box(1360, 420, 620, 200, '动词是什么？', GRAY, { size: 50 }), q3 = box(960, 660, 620, 200, '前一个词是什么？', GRAY, { size: 50 });
  say('读一句话，常要同时知道很多事：他是谁？动词是什么？前一个词是什么？', { '他是谁': () => q1.show(), '动词': () => q2.show(), '前一个': () => q3.show() });
  const head = big(960, 870, '每一组 attention 叫一个头（head）', { size: 46, color: MXU[0] });
  say('所以 GPT 同时做好几组 attention，每一组叫一个头。', { '好几组': () => [q1, q2, q3].forEach((b, i) => b.pop(i * 0.15)), '一个头': () => head.show() });
  [q1, q2, q3, head].forEach(e => e.hide());
  h.to({ str: '头 2 问的是：谁有数字可以给我？' }, 0.01, 0.3);
  const Y = i => 360 + i * 145;
  NAMES.forEach((n, i) => tok(230, Y(i), n).show());
  const H = [['分数', 500], ['exp', 800], ['比例', 1100], ['Value', 1400]].map(([s, x]) => label(x, 240, s, { size: 36, weight: 600 }));
  const col = (x, vals, pal) => vals.map((v, i) => box(x, Y(i), 190, 90, v, pal, { size: 42 }));
  const sc = col(500, ['2.83', '2.83', '0.00'], GOLD), ex = col(800, ['16.92', '16.92', '1.00'], GOLD), p = col(1100, ['0.486', '0.486', '0.029'], DMA), v = col(1400, ['3', '7', '0'], VC);
  say('我们加第二个头，它问的是：谁有数字可以给我？', { '第二个头': () => h.pop(), '谁有': () => { H[0].show(); } });
  say('A3 和 D7 有数字，分数是 2.83；D 问号是 0。', { 'A3': () => sc[0].show(), 'D7': () => sc[1].show(), '是 0': () => sc[2].show() });
  const s = big(800, 775, '总和 34.84', { size: 42, color: GOLD[0] });
  say('老办法：取 exp，总和是 34.84。', { 'exp': () => { H[1].show(); showAll(ex, 0.15); }, '34.84': () => s.show() });
  say('比例是 0.486，0.486，和 0.029。两个有数字的，一人一半。', { '比例': () => { H[2].show(); showAll(p, 0.25); }, '一人一半': () => { p[0].pop(); p[1].pop(); } });
  const r = big(960, 890, '0.486×3 + 0.486×7 + 0.029×0 = 4.86', { size: 48, color: VC[0] });
  say('混合以后是 4.86，大约是 3 和 7 的平均。', { '混合': () => { H[3].show(); showAll(v, 0.15); }, '4.86': () => r.show(), '平均': () => { v[0].pop(); v[1].pop(); r.pop(); } });
});

// ------------------------------------------------------------------ 21
scene('把两个头接起来', () => {
  heading('接起来（concat），再乘一个输出矩阵', { on: true });
  label(520, 260, '头 1 的结果', { size: 36, on: true }); label(1400, 260, '头 2 的结果', { size: 36, on: true });
  const vals = ['6.42', '0.05', '4.86', '0.03'];
  const c = vals.map((v, i) => box((i < 2 ? 420 : 1300) + (i % 2) * 200, 350, 180, 100, v, i < 2 ? VC : DMA, { size: 48, on: true }));
  const x = i => 600 + i * 240;
  say('两个头的结果并排接起来，这叫 concat。', { '两个头': () => c.forEach((b, i) => b.pop(i * 0.1)), '并排': () => c.forEach((b, i) => b.to({ x: x(i) }, 1)) });
  const lw = label(380, 500, '输出矩阵', { size: 36 });
  const w = ['1', '0', '−1', '0'].map((v, i) => box(x(i), 500, 180, 100, v, GRAY, { size: 48 }));
  say('再乘一个输出矩阵，让两个头的发现互相配合。', { '输出矩阵': () => { lw.show(); showAll(w, 0.15); } });
  const f = big(960, 660, '6.42×1 + 0.05×0 + 4.86×(−1) + 0.03×0', { size: 48 });
  const res = big(960, 770, '= 6.42 − 4.86 = 1.56', { size: 64, color: SPM[0] });
  say('这里矩阵做的是相减：6.42 减掉 4.86，得到 1.56。', { '相减': () => { paint(w[0], SPM); paint(w[2], RED); }, '6.42': () => { f.show(); c[0].pop(); }, '4.86': () => c[2].pop(), '1.56': () => res.show().pop() });
  const m = label(960, 880, '意思是：D 比平均值多了大约 1.56', { size: 42, color: INK });
  say('意思是 D 比平均值多了大约 1.56。一个头问不出这种问题。', { '多了': () => m.show(), '一个头': () => res.pop() });
  say('真正的模型里，每个头问什么，是训练时自己学会的。', { '自己学会': () => { c.forEach((b, i) => b.pop(i * 0.1)); } });
});

// ------------------------------------------------------------------ 22
scene('多头会比较慢吗？', () => {
  heading('多头会比较慢吗？几乎不会', { on: true });
  const W = 1536, X0 = 960 - W / 2;
  const whole = box(960, 300, W, 110, '宽度 768', MXU, { size: 48, on: true });
  const parts = Array.from({ length: 12 }, (_, i) => box(X0 + (i + 0.5) * W / 12, 300, W / 12 - 10, 110, '64', MXU, { size: 40 }));
  const t = big(960, 430, '768 ÷ 12 = 64', { size: 52 });
  say('头变多会慢很多吗？几乎不会，因为宽度是分着用的。', { '分着': () => whole.pop() });
  say('768 个数字分给 12 个头，每个头只拿 64 个，总计算量差不多。', { '12 个': () => { whole.hide(); parts.forEach((b, i) => b.show(0.3, i * 0.05)); }, '64 个': () => t.show(), '差不多': () => parts.forEach((b, i) => b.pop(i * 0.05)) });
  const c = code(SRC, 'Matrix q = columns(qkv, h * depth, depth);', 'Matrix v = columns(qkv', 260, 500, { size: 30, width: 1400, title: SRC + '（multi_head_attention）' });
  say('实际的程序用一个大矩阵，一次算出所有的 Q、K、V，再切开。', { '一个大矩阵': () => c.show(), '切开': () => c.focus('Matrix q', 'Matrix v') });
  const move = big(960, 830, '切开、接起来 = 搬数据', { size: 46, color: DMA[0] });
  say('可是切开、接起来都要搬数据，在芯片上很贵。', { '搬数据': () => { move.show(); parts.forEach((b, i) => b.to({ x: X0 + (i + 0.5) * W / 12 + (i - 5.5) * 12 }, 0.5)); }, '很贵': () => move.to({ color: RED[0] }).pop() });
  say('第 19 章会解决它。', { '解决': () => move.to({ str: '第 19 章：让它们免费', color: SPM[0] }, 0.01).pop() }, 0.2);
});

// ------------------------------------------------------------------ 23
scene('代价：T 乘 T', () => {
  heading('每个 token 看每个 token：T × T 个分数', { on: true });
  const grid = (x, y, n, cell) => Array.from({ length: n * n }, (_, i) => box(x + (i % n) * cell + cell / 2, y + Math.floor(i / n) * cell + cell / 2, cell - 6, cell - 6, '', GOLD, { r: 5, sw: 2 }));
  const g = [grid(220, 330, 3, 140), grid(780, 330, 6, 90)];
  const l = [big(430, 270, 'T = 3：9 格'), big(1050, 270, 'T = 6：36 格')];
  const four = big(1600, 600, '长度 2 倍 → 代价 4 倍', { size: 40, color: RED[0] });
  say('最后说说代价。3 个 token，是 9 个分数。', { '9 个': () => { showAll(g[0], 0.05); l[0].show(); } });
  say('长度翻一倍，分数是 36 个，整整 4 倍。', { '翻一倍': () => { l[1].show(); g[1].forEach((c, i) => c.show(0.2, i * 0.02)); }, '4 倍': () => four.show() });
  [...g.flat(), ...l, four].forEach(e => e.hide());
  const tb = table(560, 240, [400, 400], [['长度 T', '每个头的分数'], ['10', '100'], ['100', '10,000'], ['1,000', '1,000,000'], ['10,000', '100,000,000']], { size: 40, h: 90, align: ['end', 'end'] });
  say('10 个 token 是 100 个分数，100 个是 1 万，1000 个是 100 万。', { '10 个': () => { tb.lines[0].show(); tb.lines[1].show(); }, '100 个是': () => tb.lines[2].show(), '1000 个': () => tb.lines[3].show() });
  say('1 万个 token，就是 1 亿个分数。', { '1 万个': () => tb.lines[4].show(), '1 亿': () => tb.mark(4)() });
  const n = big(960, 790, '长度 10 倍 → 分数 100 倍', { size: 56, color: RED[0] });
  say('长度 10 倍，分数 100 倍，长文章贵就贵在这里。', { '100 倍': () => n.show(), '贵': () => n.pop() });
  const kv = label(960, 880, '所以才需要第 20 章的 KV cache', { size: 40 });
  say('第 20 章的 KV cache 就是来对付它的。', { 'KV': () => kv.show() });
});

// ------------------------------------------------------------------ 24
scene('训练好的模型', () => {
  const h = heading('只给题目和答案，它会自己学会「回头找」吗？', { on: true });
  const info = [box(520, 420, 560, 200, '一层 attention', MXU, { size: 48, sub: '约 5,000 个参数' }), box(1400, 420, 560, 200, '随机的查字典题目', GOLD, { size: 44, sub: 'A3 D7 B? B1 D? ...' })];
  const go = arrow([[1110, 420], [815, 420]], { width: 8, head: 28 });
  say('刚才的矩阵是我们挑的。只给题目和答案，模型学得会吗？', { '挑的': () => h.pop() });
  say('我们用 PyTorch 训练了一个只有一层 attention 的小模型，约 5000 个参数。', { 'PyTorch': () => info[1].show(), '一层': () => { info[0].show(); go.to({ p: 1 }); }, '5000 个': () => info[0].pop() });
  info.concat(go).forEach(e => e.hide());
  h.to({ str: '训练好的模型，每个问题在看哪里？' }, 0.01, 0.4);
  // The weights printed by the demo.
  const rows = files[OUT].split('== 5.')[1].split('\n').slice(2, 6).map(l => {
    const p = l.trim().split(/\s+/);
    return { name: p[0], w: p.slice(1, 8).map(s => s === '-' ? null : parseInt(s, 10)), answer: p.slice(8).join(' ') };
  });
  const toks = ['A3', 'D7', 'B?', 'B1', 'D?', 'A?', 'B?'], gx = j => 420 + j * 170, gy = i => 390 + i * 120;
  const top = toks.map((n, j) => box(gx(j), 270, 150, 80, n, GRAY, { size: 40, mono: true }));
  const side = rows.map((r, i) => box(230, gy(i), 140, 90, r.name, QC, { size: 40, mono: true }));
  const cell = rows.map((r, i) => r.w.map((v, j) => box(gx(j), gy(i), 160, 100, v === null ? '' : v + '%', v === null ? GRAY : ['#CBD5E1', '#FFFFFF'], { size: 40 })));
  const ans = rows.map((r, i) => big(1710, gy(i), r.answer === 'not known yet' ? '还不知道' : r.answer, { size: r.answer.length > 3 ? 36 : 56, color: SPM[0] }));
  const al = label(1710, 270, '回答', { size: 36, weight: 600 });
  const paintRow = i => () => { side[i].show(); cell[i].forEach((c, j) => { c.show(0.25, j * 0.08); const v = rows[i].w[j]; if (v !== null) c.to({ fill: mix('#FFFFFF', DMA[0], v / 100), stroke: v > 50 ? DMA[0] : LINE }, 0.5, 0.3 + j * 0.08); }); ans[i].show(0.4, 0.8); };
  say('这是它的注意力表：每一行是一个问题，颜色越深，看得越多。', { '注意力表': () => { showAll(top); al.show(); }, '每一行': () => { showAll(side); flat(cell).forEach((c, i) => c.show(0.3, i * 0.02)); } });
  say('看 D 问号这一行：它把 100% 放在 D7 身上，回答 7。', { 'D 问号': () => { side[1].pop(); paintRow(1)(); }, '100%': () => cell[1][1].pop(), '回答 7': () => ans[1].pop() });
  say('再看 A 问号：它把 99% 放在 A3 身上，回答 3。', { 'A 问号': paintRow(2), '99%': () => cell[2][0].pop(), '回答 3': () => ans[2].pop() });
  say('最有意思的是两个 B 问号。第一个出现的时候，B1 还没出现。', { '两个': () => { side[0].pop(); side[3].pop(); }, 'B1': () => top[3].pop() });
  say('它只能看自己，回答：还不知道。', { '看自己': () => { paintRow(0)(); cell[0][2].pop(0.8); } });
  say('第二个看得到 B1 了，92% 放在那里，答 1，完全正确。', { 'B1': () => { paintRow(3)(); top[3].pop(); }, '92%': () => cell[3][3].pop(0.5), '答 1': () => ans[3].pop() });
  const same = big(960, 880, '和我们手工设计的办法一样，没有人教它', { size: 46, color: MXU[0] });
  say('没人教它，它自己学会了找相同的字母，而且比例更集中。', { '没人教': () => same.show(), '相同的字母': () => { cell[1][1].pop(); cell[2][0].pop(0.2); cell[3][3].pop(0.4); }, '更集中': () => same.pop() });
  same.to({ o: 0 });
  const ops = [box(620, 880, 420, 90, 'MatMul 矩阵乘法', MXU, { size: 36 }), box(1300, 880, 620, 90, 'CausalSoftmax 有遮罩的 softmax', VPU, { size: 36 })];
  say('运行它只需要两个新运算：矩阵乘法，和带遮罩的 softmax。', { '矩阵乘法': () => ops[0].show(0.4, 0.2), '带遮罩': () => ops[1].show() });
});

// ------------------------------------------------------------------ 25
mistakesScene('动手写的时候，这几个地方最容易错。', [
  ['softmax 做在列上', '每一行加起来不是 1，答案乱掉', '第一，softmax 做到列上了。要做在行上，检查每行总和。', '总和'],
  ['遮罩遮错边', '只看得到未来：训练分数超好，生成时乱说', '第二，遮罩遮反了，偷看未来。训练分数超好，生成时胡说。', '训练分数'],
  ['先 softmax，再把未来改成 0', '剩下的比例加起来不到 1', '第三，先 softmax 再把未来改成 0，剩下的不到 1。', '不到 1'],
  ['√d 里的 d 用了整个宽度', '多头时，d 是每个头的宽度', '第四，d 要用每个头的宽度，不然注意力太平均。', '每个头的'],
]);

// ------------------------------------------------------------------ 26
quizScene(() => {
  heading('把 D7 改成 D9，D? 的输出是多少？', { on: true });
  const t = ['A3', 'D7', 'D?'].map((n, i) => tok(600 + i * 360, 290, n, { w: 210, h: 110, size: 56, on: true }));
  say('动动脑。如果把 D7 改成 D9，D 问号的输出会变成多少？', { 'D9': () => { t[1].to({ label: 'D9' }, 0.01).pop(); paint(t[1], GOLD); } });
  label(960, 660, '刚才 D7：0.053 × 3 + 0.894 × 7 + 0.053 × 0 = 6.42', { size: 44 }).show();
  return t;
}, () => {
  const k = big(960, 450, 'Q 和 K 只看字母、是否问题 → 分数和比例不变', { size: 42, color: KC[0] });
  const v = big(960, 540, '变的只有 D9 的 Value：7 → 9', { size: 42, color: VC[0] });
  say('想一想什么变了。Key 和数字无关，所以比例完全不变。', { 'Key': () => k.show() });
  say('变的只有那个 Value，从 7 变成 9。', { '从 7': () => v.show() });
  const r = big(960, 780, '0.053 × 3 + 0.894 × 9 + 0.053 × 0 = 8.21', { size: 54 });
  const n = big(960, 890, '很接近 9', { size: 52, color: SPM[0] });
  say('0.053 乘 3，加 0.894 乘 9，等于 8.21。很接近 9。', { '0.053': () => r.show(), '很接近': () => n.show().pop() });
});

// ------------------------------------------------------------------ 27
summaryScene([
  ['attention 是可以训练的查字典：比对 Key，混合 Value', '总结。第一，attention 是可以训练的查字典。'],
  ['点积 → 除以 √d → softmax（先遮住未来）→ 混合', '第二，四步：点积，缩放，遮罩 softmax，混合。'],
  ['多头：同时问几个问题，接起来，再乘一个矩阵', '第三，多头是同时问几个问题，再合起来。'],
  ['分数有 T × T 个：长度加倍，代价 4 倍', '第四，分数有 T 乘 T 个。长度加倍，代价变成 4 倍。'],
  ['对编译器：两个现算的矩阵相乘，中间夹一个 softmax', '第五，对编译器来说，新东西是两个现算的矩阵相乘，和中间的 softmax。'],
], ['下一章：矩阵乘法上芯片', '下一章，我们就让芯片学会矩阵乘法。']);
