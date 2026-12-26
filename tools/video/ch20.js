// Chapter 20: the KV cache.
// uses: steps/ch20_kv_cache/cached_gpt.cpp, steps/ch20_kv_cache/append.cpp, steps/ch06_simulator/simulator.cpp, steps/ch10_codegen/codegen.cpp, steps/ch14_compiler/compiler.cpp, steps/ch20_kv_cache/images/ch20_programs.svg, ./build/ch20_kv_cache
'use strict';
window.CHAPTER = 'TinyNPU · 第 20 章 KV cache';

const DIR = 'steps/ch20_kv_cache/', CACHED = DIR + 'cached_gpt.cpp', APP = DIR + 'append.cpp', OUT = './build/ch20_kv_cache';
const SIM = 'steps/ch06_simulator/simulator.cpp', CG = 'steps/ch10_codegen/codegen.cpp', COMP = 'steps/ch14_compiler/compiler.cpp';
// K green and V purple, as in chapter 16; new work gold, repeated work red.
const QC = VPU, KC = SPM, VC = MXU;
const WORDS = ['今', '天', '天', '气', '很'];
const label = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 32, color: SOFT }, o));
const big = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 44, weight: 700 }, o));
const frame = (x, y, w, h, pal = DMA, o = {}) => { const b = box(x, y, w, h, '', pal, Object.assign({ sw: 7 }, o)); b.node.firstChild.setAttribute('fill-opacity', 0); return b; };

// ------------------------------------------------------------------ 1
scene('开场', () => {
  const t = text(960, 400, 'KV cache', { size: 140, weight: 700, on: true });
  const s = text(960, 550, '让 GPT 记住算过的东西', { size: 56, color: SOFT, on: true });
  say('大家好，这是第 20 章：KV cache，让 GPT 记住算过的东西。', { 'KV': () => t.pop() });
  t.to({ y: 270 }, 0.7); s.to({ y: 400 }, 0.7);
  const who = box(960, 510, 760, 90, '每一个聊天机器人都在用', MXU, { size: 40 });
  say('今天每一个像 ChatGPT 这样的聊天服务，都在用这个技巧。', { '聊天': () => who.show().pop() });
  const a = box(620, 720, 560, 230, '64 倍', SPM, { size: 100, sub: '乘加次数少了' });
  const b = box(1300, 720, 560, 230, '3 倍', DMA, { size: 100, sub: '时间只快了' });
  say('用上它以后，写一个字的计算量少了 64 倍。', { '64 倍': () => a.show().pop() });
  say('可是速度呢？只快了 3 倍。为什么？这就是今天的故事。', { '3 倍': () => b.show().pop(), '为什么': () => b.pop() });
});

// ------------------------------------------------------------------ 2
scene('问题：健忘的 GPT', () => {
  heading('第 19 章的 GPT 很健忘', { on: true });
  const at = i => 460 + i * 170;
  const cell = WORDS.concat('好').map((w, i) => box(at(i), 420, 140, 130, w, i < 5 ? GRAY : GOLD, { size: 64 }));
  const gpt = box(960, 690, 760, 190, 'GPT', VPU, { size: 60, solid: true, sub: '把整段文字从头算一遍' });
  const note = big(960, 870, '每写一个字，前面的工作全部重做', { color: RED[0] });
  say('上一章的 GPT 已经会写文章了，但是它很健忘。', { '写文章': () => showAll(cell.slice(0, 3), 0.25), '健忘': () => gpt.show() });
  say('它每写一个新字，都要把前面的文字从头再算一次。', { '新字': () => cell[3].show().pop(), '从头': () => cell.slice(0, 4).forEach((c, i) => { paint(c, RED); c.pop(i * 0.25); }) });
  say('写下一个字，又从头来。再下一个字，还是从头来。', {
    '写下一个字': () => { cell.slice(0, 4).forEach(c => paint(c, GRAY)); cell[4].show().pop(); }, '又从头': () => cell.slice(0, 5).forEach((c, i) => { paint(c, RED); c.pop(i * 0.15); }),
    '再下一个': () => { cell.slice(0, 5).forEach(c => paint(c, GRAY)); cell[5].show().pop(); }, '还是': () => { cell.forEach((c, i) => { paint(c, RED); c.pop(i * 0.12); }); },
  });
  say('就像你每写一句话，都要把整本书重新读一遍。', { '整本书': () => { note.show(); gpt.pop(); } });
});

// ------------------------------------------------------------------ 3
scene('哪些东西不用重算', () => {
  heading('先回想第 16 章的 attention', { on: true });
  const at = i => 520 + i * 220;
  const tok = WORDS.map((w, i) => box(at(i), 300, 160, 100, w, i < 4 ? GRAY : GOLD, { size: 50 }));
  const q = box(at(4), 440, 120, 80, 'Q', QC, { size: 40, solid: true });
  const k = [0, 1, 2, 3].map(i => box(at(i) - 42, 440, 76, 80, 'K', KC, { size: 36 }));
  const v = [0, 1, 2, 3].map(i => box(at(i) + 42, 440, 76, 80, 'V', VC, { size: 36 }));
  const asks = [0, 1, 2, 3].map(i => arrow([[at(4), 398], [at(4), 374], [at(i), 374], [at(i), 352]], { color: QC[0], width: 4, head: 16 }));
  say('写第 5 个字的时候，新的 token 用自己的 Q 去问：谁和我有关？', { '第 5 个': () => showAll(tok, 0.15), 'Q': () => q.show().pop(), '谁和我': () => asks.forEach((a, i) => a.to({ p: 1 }, 0.5, (3 - i) * 0.15)) });
  say('前面每个 token 用 K 回答，再交出自己的 V。', { 'K': () => { asks.forEach(a => a.hide()); showAll(k, 0.15); }, 'V': () => showAll(v, 0.15) });
  const ques = big(960, 560, '这 4 组 K 和 V，和写第 4 个字时一样吗？', { size: 46, color: RED[0] });
  say('问题来了：前面这 4 组 K 和 V，和上一次算出来的一样吗？', { '4 组': () => k.concat(v).forEach((e, i) => e.pop(i * 0.06)), '一样吗': () => ques.show() });
  // The causal mask: row = who looks, column = who is looked at.
  const g = [0, 1, 2, 3, 4].map(i => [0, 1, 2, 3, 4].map(j => box(770 + j * 66, 650 + i * 62, 60, 56, '', j <= i ? KC : GRAY, { r: 6, sw: 2 })));
  const ml = label(700, 774, '因果遮罩', { anchor: 'end', size: 36 });
  const yes = big(1500, 774, '一样！', { size: 70, color: SPM[0] });
  say('答案是一样。原因是第 16 章的因果遮罩。', { '一样': () => { ques.hide(); yes.show().pop(); }, '因果遮罩': () => { ml.show(); g.forEach((r, i) => showAll(r, 0.05)); } });
  say('前面的 token 看不到后面的字。后面多一个字，前面的数字完全不变。', {
    '看不到': () => g.forEach((r, i) => r.forEach((c, j) => { if (j > i) { paint(c, RED); c.pop(); } })),
    '多一个字': () => { tok[4].pop(); g[4].forEach(c => paint(c, GOLD)); },
    '完全不变': () => k.concat(v).forEach((e, i) => e.pop(i * 0.06)),
  });
});

// ------------------------------------------------------------------ 4
scene('重算 vs 记住', () => {
  svg('line', { x1: 960, x2: 960, y1: 100, y2: 955, stroke: LINE, 'stroke-width': 4 });
  const L = big(490, 135, '没有 cache', { size: 50, color: RED[0] }), R = big(1430, 135, '有 cache', { size: 50, color: SPM[0] });
  const X = (side, j) => side * 940 + 235 + j * 140, Y = i => 290 + i * 112;
  const heads = [0, 1].map(s => WORDS.map((w, j) => box(X(s, j), 205, 120, 56, w, GRAY, { size: 32 })));
  const rows = [0, 1].map(s => WORDS.map((w, i) => label(X(s, 0) - 110, Y(i) + 10, '第 ' + (i + 1) + ' 次', { size: 28 })));
  const grid = [0, 1].map(s => WORDS.map((w, i) => WORDS.slice(0, i + 1).map((u, j) => box(X(s, j), Y(i), 120, 90, 'K  V', GOLD, { size: 34, sw: 3 }))));
  const count = [0, 1].map(s => number(X(s, 2) + 60, 890, 0, { size: 64, color: s ? SPM[0] : RED[0], format: v => '一共算了 ' + Math.round(v) + ' 组' }));
  say('我们画一张图，看清楚到底重复了什么。', { '画一张图': () => { L.show(); showAll(heads[0]); } });
  say('左边没有 cache。每一格，代表为一个 token 算一次 K 和 V。', { '左边': () => L.pop(), '每一格': () => { rows[0][0].show(); grid[0][0][0].show().pop(); count[0].show().to({ value: 1 }, 0.5); } });
  const step = i => {
    rows[0][i].show();
    grid[0][i].forEach((c, j) => {
      if (j < i) { c.to({ fill: RED[1], stroke: RED[0] }, 0.01); c.show(0.3, j * 0.18); } else c.show(0.3, j * 0.18).pop(j * 0.18);
    });
  };
  const sum = [1, 3, 6, 10, 15];
  say('第 2 次，要算 2 组。其中第 1 组，刚才明明算过了。', { '第 2 次': () => { step(1); count[0].to({ value: sum[1] }, 0.6); }, '明明': () => grid[0][1][0].pop() });
  say('红色，就代表这一次是白算的。', { '红色': () => grid[0][1][0].pop(), '白算': () => grid[0][1][0].pop(0.3) });
  say('第 3 次算 3 组，第 4 次算 4 组，第 5 次算 5 组。', { '第 3 次': () => { step(2); count[0].to({ value: 6 }, 0.5); }, '第 4 次': () => { step(3); count[0].to({ value: 10 }, 0.5); }, '第 5 次': () => { step(4); count[0].to({ value: 15 }, 0.5); } });
  const red = () => grid[0].forEach((r, i) => r.forEach((c, j) => { if (j < i) c.pop((i + j) * 0.08); }));
  say('一共 15 组，其中 10 组是红色的。全是重复劳动。', { '15 组': () => count[0].pop(), '10 组': red });
  // Right side: each row takes the earlier results from the row above.
  const keep = i => {
    rows[1][i].show();
    for (let j = 0; j < i; j++) {
      const c = grid[1][i][j];
      c.to({ y: Y(i - 1), fill: GRAY[1], stroke: GRAY[0] }, 0.01).to({ o: 1 }, 0.1, 0.02).to({ y: Y(i) }, 0.6, 0.1 + j * 0.08);
    }
    grid[1][i][i].show(0.3, 0.7).pop(0.7);
  };
  say('再看右边。第 1 次，同样算 1 组，算完存起来。', { '右边': () => { R.show(); showAll(heads[1]); }, '第 1 次': () => { rows[1][0].show(); grid[1][0][0].show().pop(); count[1].show().to({ value: 1 }, 0.5); }, '存起来': () => grid[1][0][0].to({ fill: KC[1], stroke: KC[0] }) });
  say('第 2 次，旧的那一组直接拿下来用，只有新的一组要算。', { '第 2 次': () => rows[1][1].show(), '直接拿': () => keep(1), '新的一组': () => count[1].to({ value: 2 }, 0.5) });
  say('第 3 次、第 4 次、第 5 次，每一次都只多算一组。', { '第 3 次': () => { keep(2); count[1].to({ value: 3 }, 0.4); }, '第 4 次': () => { keep(3); count[1].to({ value: 4 }, 0.4); }, '第 5 次': () => { keep(4); count[1].to({ value: 5 }, 0.4); } });
  const diag = () => grid[1].forEach((r, i) => r[i].pop(i * 0.18));
  say('右边真正计算的，只有金色的这一条斜线。一共 5 组。', { '斜线': diag, '5 组': () => count[1].pop() });
});

// ------------------------------------------------------------------ 5
scene('文字越长差越大', () => {
  heading('写 1,000 个字呢？', { on: true });
  const f1 = big(960, 270, '没有 cache：1 ＋ 2 ＋ 3 ＋ … ＋ 1000', { size: 50, color: RED[0] });
  const n1 = number(960, 400, 0, { size: 110, color: RED[0], format: v => Math.round(v).toLocaleString('en-US') + ' 组' });
  const f2 = big(960, 520, '有 cache：1 ＋ 1 ＋ 1 ＋ … ＋ 1', { size: 50, color: SPM[0] });
  const n2 = number(960, 650, 0, { size: 110, color: SPM[0], format: v => Math.round(v).toLocaleString('en-US') + ' 组' });
  say('刚才只写了 5 个字。如果写 1000 个字呢？', { '1000': () => f1.show() });
  say('没有 cache，从 1 一直加到 1000，一共是 500500 组。', { '从 1': () => n1.show().to({ value: 500500 }, 2.2), '500500 组': () => n1.pop() });
  say('有 cache，每个字算一组，只要 1000 组。', { '有 cache': () => f2.show(), '只要': () => n2.show().to({ value: 1000 }, 1.0) });
  const less = big(960, 800, '少 500 倍，文章越长差距越大', { size: 56, color: MXU[0] });
  say('少了大约 500 倍。而且文章越长，差距就越大。', { '500 倍': () => less.show().pop(), '差距': () => less.pop() });
});

// ------------------------------------------------------------------ 6
scene('什么是 cache', () => {
  heading('cache（缓存）＝ 算过的东西留着，下次直接拿', { on: true });
  const meet = box(520, 340, 620, 190, '开会的会议记录', GOLD, { size: 48, sub: '新来的人看记录就好' });
  const kv = box(1400, 340, 620, 190, 'K 和 V 的 cache', KC, { size: 48, sub: '新的 token 直接读' });
  const a = arrow([[840, 340], [1080, 340]], { color: SOFT });
  say('cache 就是缓存。算过的东西留着，下次直接拿。', { 'cache': () => kv.show() });
  say('像开会时的会议记录：新来的人看记录就好，不用大家再讲一遍。', { '会议记录': () => meet.show(), '再讲': () => a.to({ p: 1 }) });
  const rows = [['K', '别的 token 以后还要拿它比对', '要存', KC], ['V', '别的 token 以后还要拿它混合', '要存', VC], ['Q', '只在轮到自己时问一次', '不用存', QC]];
  const r = rows.map(([n, why, yes, pal], i) => { const y = 530 + i * 140; return [box(440, y, 130, 100, n, pal, { size: 56, solid: true }), label(560, y + 12, why, { anchor: 'start', size: 38, color: INK }), big(1480, y + 14, yes, { size: 46, color: i < 2 ? SPM[0] : RED[0] })]; });
  say('要存的是 K 和 V，因为后面的 token 还会用到它们。', { 'K 和 V': () => { showAll(r[0]); showAll(r[1]); } });
  say('那 Q 呢？不用存。Q 是提问，问完就再也用不到了。', { 'Q': () => { r[2][0].show(); r[2][1].show(); }, '不用存': () => r[2][2].show().pop() });
});

// ------------------------------------------------------------------ 7
scene('新运算 Append', () => {
  heading('k_all = Append(k_cache, k)', { on: true });
  const X = i => 480 + i * 320;
  const slot = [0, 1, 2, 3].map(i => [0, 1].map(f => box(X(i) - 62 + f * 124, 450, 116, 120, i < 2 ? String(2 * i + f + 1) : '0', i < 2 ? KC : GRAY, { size: 54 })));
  const names = [0, 1, 2, 3].map(i => label(X(i), 570, '第 ' + i + ' 格', { size: 30 }));
  const pos = big(960, 270, 'position ＝ 2', { size: 52, color: DMA[0] });
  const mark = arrow([[X(2), 650], [X(2), 600]], { color: DMA[0], width: 8, head: 22 });
  say('图里需要一个新运算：Append，意思是接到后面。', { 'Append': () => slot.forEach((s, i) => showAll(s, 0.1)) });
  say('这里手算一下：cache 有 4 格，每个 token 2 个数字。', { '4 格': () => showAll(names, 0.15), '2 个数字': () => slot[0].forEach((c, i) => c.pop(i * 0.2)) });
  say('前面 2 个 token 已经在里面。position 就是 2，代表已经有几个。', { '前面': () => [0, 1].forEach(i => slot[i].forEach(c => c.pop())), 'position': () => { pos.show(); mark.to({ p: 1 }); } });
  const put = (i, a, b) => () => [a, b].forEach((v, f) => {
    const m = box(X(i) - 62 + f * 124, 760, 116, 100, v, GOLD, { size: 54 });
    m.show(0.2).to({ y: 450 }, 0.8, 0.3).to({ o: 0 }, 0.2, 1.1);
    slot[i][f].to({ label: String(v), fill: GOLD[1], stroke: GOLD[0] }, 0.01, 1.1);
  });
  say('第 3 个 token 带来 5 和 6，就写进第 2 格。', { '5 和 6': put(2, 5, 6) });
  say('第 4 个 token 带来 7 和 8。position 变成 3，写进第 3 格。', { '7 和 8': put(3, 7, 8), 'position': () => { pos.to({ str: 'position ＝ 3' }, 0.01).pop(); mark.to({ x: 320 }, 0.6); } });
  const out = terminal(OUT, '== 1. Append by hand', 'after the 4th token', { x: 260, y: 660, width: 1400, size: 30 });
  say('demo 印出来的，正是这几步。前面旧的数字，一个都没动。', { '印出来': () => { mark.hide(); out.show().reveal('== 1', 'after the 4th', 0.35); }, '没动': () => [0, 1].forEach(i => slot[i].forEach(c => c.pop())) });
});

// ------------------------------------------------------------------ 8
scene('图里没有修改', () => {
  heading('第 01 章的规定：每个值只定义一次（SSA）', { on: true });
  const rule = big(960, 250, '可是 cache 明明一直在被修改', { color: RED[0] });
  const ssa = ['a ＝ MatMul(x, w)', 'b ＝ Add(a, bias)', 'c ＝ Relu(b)'].map((t, i) => box(960, 430 + i * 150, 700, 110, t, GRAY, { size: 44, mono: true }));
  say('等一下。第 01 章说过，我们的图遵守 SSA：值定义之后不能修改。', { 'SSA': () => showAll(ssa, 0.3), '不能修改': () => ssa.forEach((e, i) => e.pop(i * 0.15)) });
  say('可是 cache 明明是一块一直在改的内存，怎么办？', { '一直在改': () => rule.show().pop() });
  const i1 = box(420, 440, 340, 110, '新的 token', GOLD, { size: 40 }), i2 = box(420, 640, 340, 110, '旧的 cache', GRAY, { size: 40 });
  const g = box(960, 540, 300, 220, 'GPT 的图', MXU, { size: 44, solid: true });
  const o1 = box(1500, 440, 340, 110, '分数', VPU, { size: 40 }), o2 = box(1500, 640, 340, 110, '新的 cache', KC, { size: 40 });
  const a = [[[595, 440], [800, 500]], [[595, 640], [800, 580]], [[1115, 500], [1325, 440]], [[1115, 580], [1325, 640]]].map(p => arrow(p));
  say('办法很简单：把 cache 当成普通的输入和输出。', { '输入': () => { rule.hide(); hideAll(ssa); g.show(); i1.show(); i2.show(); a[0].to({ p: 1 }); a[1].to({ p: 1 }); }, '输出': () => { o1.show(); o2.show(); a[2].to({ p: 1 }); a[3].to({ p: 1 }); } });
  say('进去的是新 token 和旧 cache，出来的是分数和新 cache。', { '新 token': () => i1.pop(), '旧 cache': () => i2.pop(), '分数': () => o1.pop(), '新 cache': () => o2.pop() });
  const note = big(960, 830, '优化 pass 不用改，解释器也不需要懂什么是「记忆」', { size: 42, color: SPM[0] });
  say('Append 不改旧的，而是产生一个新的。图还是很单纯。', { 'Append': () => g.pop(), '新的': () => o2.pop(), '单纯': () => note.show() });
});

// ------------------------------------------------------------------ 9
scene('原地写入', () => {
  heading('芯片上真的要抄一整份吗？', { on: true });
  const q = big(960, 240, '一个是旧 cache，一个是新 cache', { size: 40, color: SOFT });
  const row = (y, pal) => [0, 1, 2, 3].map(i => box(640 + i * 210, y, 190, 110, i < 2 ? 't' + i : '', i < 2 ? pal : GRAY, { size: 44 }));
  const a = row(380, KC), b = row(600, KC);
  const la = label(500, 392, '旧的', { anchor: 'end', size: 40 }), lb = label(500, 612, '新的', { anchor: 'end', size: 40 });
  const nk = box(1060, 840, 190, 100, '新的 K', GOLD, { size: 38 });
  say('解释器里是真的整份抄一遍，因为它只求正确。', { '整份': () => { showAll(a); la.show(); lb.show(); b.forEach(c => c.show()); }, '正确': () => q.show() });
  say('编译器更聪明：旧的 cache 之后再也没有人用了。', { '旧的': () => { a.forEach(c => c.to({ o: 0.45 })); la.to({ o: 0.45 }); } });
  say('那就让新旧两个 cache，住在同一个地址。', { '同一个地址': () => { q.to({ str: '两个名字，同一个地址' }, 0.01).pop(); a.forEach(c => c.to({ y: 600, o: 0 }, 0.9)); la.to({ y: 612, o: 0 }, 0.9); lb.to({ str: 'cache' }, 0.01, 0.9); } });
  const free = big(960, 760, 'Append ＝ 0 条指令', { size: 60, color: SPM[0] });
  say('新的 K 直接算进它最后的位置。', { '新的 K': () => nk.show(), '最后的位置': () => { nk.to({ x: 1060, y: 600 }, 0.9).to({ o: 0 }, 0.15, 0.85); b[2].to({ label: 't2', fill: GOLD[1], stroke: GOLD[0] }, 0.01, 1.05).pop(1.1); } });
  say('所以 Append 和上一章的 Concat 一样，一条指令都不用。', { '一条指令': () => free.show().pop() });
  say('这招在真实的编译器里很常见，叫做 buffer aliasing，也就是原地更新。', { 'aliasing': () => free.to({ str: 'buffer aliasing ／ in-place update' }, 0.01).pop() });
});

// ------------------------------------------------------------------ 10
scene('看代码：建图和放置', () => {
  const c1 = code(CACHED, '// K and V of all tokens so far.', 'caches.push_back(all_v);', 60, 100, { width: 1800, size: 28 });
  c1.show();
  say('看真实代码。建图时，每一层接两次：一次接 K，一次接 V。', { '接 K': () => c1.focus('int all_k'), '接 V': () => c1.focus('int all_v') });
  say('K 沿着行接，V 早在第 17 章就转置过，所以沿着列接。', { '沿着行': () => c1.focus('int all_k'), '沿着列': () => c1.focus('int all_v') });
  say('两个新的 cache，记下来当作图的输出。', { '记下来': () => c1.focus('caches.push_back(all_k)', 'caches.push_back(all_v)') });
  const chk = box(960, 620, 1500, 150, 'g.has_single_use(cache)', RED, { size: 46, mono: true, sub: '先检查：旧的 cache 除了 Append，没有别人用' });
  say('放置内存时，先检查旧 cache 只有这一个使用者。', { '检查': () => { c1.unfocus(); chk.show(); }, '使用者': () => chk.pop() });
  const c2 = code(APP, 'int width = g.values[cache]', 'g.values[part].view_step', 60, 520, { width: 1800, size: 28, title: DIR + 'append.cpp  place_appends()' });
  say('然后让新部分，直接变成 cache 里面的一个窗口。', { '新部分': () => { chk.hide(); c2.show().focus('g.values[part].view_of = cache'); }, '窗口': () => c2.focus('g.values[part].view_of = cache', 'g.values[part].view_step') });
});

// ------------------------------------------------------------------ 11
scene('地址会移动', () => {
  heading('指令是固定的，写的地方却每次不同', { on: true });
  const prog = box(420, 330, 520, 150, '编译好的指令', MXU, { size: 44, sub: '地址写死在里面' });
  const many = [0, 1, 2].map(i => box(1030 + i * 260, 330, 230, 120, '程序 ' + i, GRAY, { size: 36, sub: 'position ' + i }));
  const no = big(1290, 450, '每个位置编译一个？太浪费', { color: RED[0], size: 36 });
  say('接下来是第二个难题。第 1 个 token 写第 0 行，第 2 个写第 1 行。', { '第二个难题': () => prog.show(), '第 0 行': () => prog.pop() });
  say('可是指令在编译时就定好了。难道每个位置编译一个程序？', { '定好了': () => prog.pop(), '每个位置': () => { showAll(many, 0.25); no.show(); } });
  const reg = box(420, 600, 520, 150, 'position', DMA, { size: 56, solid: true, sub: '芯片里的一个寄存器' });
  const cpu = box(1420, 600, 300, 150, 'CPU', GRAY, { size: 56 });
  const set = arrow([[1265, 600], [690, 600]], { color: DMA[0] });
  const val = big(980, 570, '', { size: 46, color: DMA[0] });
  say('更好的办法是让硬件帮一点忙：加一个小小的寄存器。', { '硬件': () => { hideAll(many); no.hide(); }, '寄存器': () => reg.show().pop() });
  say('寄存器就是芯片里存一个数字的地方。它的名字叫 position。', { '一个数字': () => reg.pop(), 'position': () => reg.pop() });
  say('每次执行之前，CPU 先把它设好。', { 'CPU': () => { cpu.show(); set.to({ p: 1 }); val.to({ str: '设为 2' }, 0.01).show(); }, '设好': () => reg.to({ label: 'position ＝ 2' }, 0.01).pop() });
  const eq = big(960, 830, '真正的地址 ＝ 指令里的地址 ＋ position × dram_step', { size: 52, color: MXU[0] });
  say('DMA 指令多了一个字段，叫 dram step，意思是每一步移多少。', { '字段': () => { eq.show(); [cpu, set, val].forEach(e => e.hide()); }, '移多少': () => eq.pop() });
  const c = code(SIM, 'int64_t moved =', 'int64_t dram_at', 60, 560, { width: 1800, size: 30, title: 'simulator.cpp  exec_dma()' });
  say('模拟器里就是一个乘法、一个加法，加在原来的地址上。', { '乘法': () => { prog.hide(); reg.hide(); eq.to({ y: 420 }, 0.5); c.show().focus('int64_t moved ='); }, '原来的地址': () => c.focus('int64_t dram_at') });
});

// ------------------------------------------------------------------ 12
scene('K 一行，V 一列', () => {
  heading('4 个 token 的空间，每个 token 2 个特征', { on: true });
  // Cell [t][f] of each cache with its byte offset. K: a token is a row. V transposed: a column.
  const kx = f => 280 + f * 200, ky = t => 340 + t * 130, vx = t => 1090 + t * 180, vy = f => 420 + f * 165;
  const K = [0, 1, 2, 3].map(t => [0, 1].map(f => box(kx(f), ky(t), 190, 118, '+' + (2 * t + f), t < 2 ? KC : GRAY, { size: 48, sub: 't' + t + ' 特征 ' + f })));
  const V = [0, 1, 2, 3].map(t => [0, 1].map(f => box(vx(t), vy(f), 170, 155, '+' + (f * 4 + t), t < 2 ? VC : GRAY, { size: 48, sub: 't' + t + ' 特征 ' + f })));
  const lk = big(380, 240, 'K：一个 token 是一行', { size: 40, color: KC[0] }), lv = big(1360, 240, 'Vᵀ：一个 token 是一列', { size: 40, color: VC[0] });
  const kf = frame(380, ky(2), 408, 126), vf = frame(vx(2), 502, 186, 340);
  say('用小例子看 K 和 V 放在哪里。格子里的数字是字节地址。', { 'K': () => { lk.show(); K.forEach((r, i) => showAll(r, 0.05)); }, 'V': () => { lv.show(); V.forEach(r => showAll(r, 0.05)); } });
  say('K 的一个 token 是一行。第 2 个位置，是 +4 和 +5。', { '一行': () => K[0].forEach(c => c.pop()), '+4': () => { kf.show(); K[2].forEach(c => { paint(c, GOLD); c.pop(); }); } });
  const a1 = big(380, 870, '开头 ＋ position × 2', { size: 42 }), a2 = big(380, 940, '写 1 段，2 个字节', { size: 36, color: SOFT });
  say('所以每过一个 position，往后移一整行，也就是 2 个字节。', { '一整行': () => { a1.show(); kf.to({ y: ky(3) }, 0.8).to({ y: ky(2) }, 0.6, 1.4); }, '2 个字节': () => a2.show() });
  say('V 不一样。它是转置过的，一个 token 是一列。', { 'V': () => lv.pop(), '一列': () => { vf.show(); V[2].forEach(c => { paint(c, GOLD); c.pop(); }); } });
  const b1 = big(1360, 780, '开头 ＋ position × 1', { size: 42 }), b2 = big(1360, 860, '写 2 段，每段 1 个字节', { size: 36, color: SOFT });
  say('每过一个 position，只移 1 个字节。', { '只移': () => { b1.show(); vf.to({ x: vx(3) }, 0.8).to({ x: vx(2) }, 0.6, 1.4); } });
  say('但是这一列的 2 个数字不挨着，在 +2 和 +6，要分 2 段写。', { '+2': () => V[2][0].pop(), '+6': () => V[2][1].pop(), '2 段': () => b2.show() });
});

// ------------------------------------------------------------------ 13
scene('真正的指令', () => {
  const t = terminal(OUT, '== 3. The moving instructions', 'have a moving address', { x: 60, y: 110, width: 1800, size: 28 });
  t.show();
  say('demo 印出了真正的指令。', { '印出': () => t.reveal('== 3', 'have a moving', 0.25) });
  const v = box(520, 520, 800, 170, '写 V：96 段 × 1 字节', VC, { size: 46, sub: '每个 position 移 1 字节' });
  const k = box(1400, 520, 800, 170, '写 K：1 段 × 96 字节', KC, { size: 46, sub: '每个 position 移 96 字节' });
  say('第一条写 V：96 段，每段 1 个字节，position 加 1 就移 1 字节。', { '第一条': () => t.focus('96x1B'), '96 段': () => v.show(), '移 1 字节': () => v.pop() });
  say('第二条写 K：1 段 96 个字节，position 加 1 就移 96 字节。', { '第二条': () => t.focus('1x96B'), '1 段': () => k.show(), '移 96': () => k.pop() });
  const six = [0, 1, 2].map(i => [box(560 + i * 400, 730, 180, 90, 'K 层 ' + i, KC, { size: 34 }), box(560 + i * 400, 835, 180, 90, 'V 层 ' + i, VC, { size: 34 })]);
  const rest = big(960, 935, '351 条指令里只有 6 条会移动', { size: 42, color: MXU[0] });
  say('3 层，每层写 K 和 V，一共 6 条指令会移动。', { '3 层': () => six.forEach((p, i) => showAll(p, 0.15)), '6 条': () => { t.focus('6 of 351'); six.flat().forEach((e, i) => e.pop(i * 0.1)); } });
  say('其他 345 条指令，完全不用变。', { '345': () => rest.show().pop() });
});

// ------------------------------------------------------------------ 14
scene('softmax 也要知道 position', () => {
  heading('softmax 只看已经写好的格子', { on: true });
  const X = i => 420 + i * 155;
  const c = [0, 1, 2, 3, 4, 5, 6, 7].map(i => box(X(i), 330, 140, 110, i < 5 ? 't' + i : '?', i < 5 ? KC : GRAY, { size: 44 }));
  const num = [0, 1, 2, 3, 4, 5, 6, 7].map(i => label(X(i), 430, i, { size: 30 }));
  const me = frame(X(4), 330, 150, 120, DMA);
  const see = frame(X(0), 330, 150, 130, SPM);
  const what = big(960, 540, '', { size: 48, color: SPM[0] });
  say('还有一个地方要知道 position：就是 softmax。', { 'softmax': () => { showAll(c, 0.08); showAll(num, 0.08); } });
  say('以前第 0 行只能看第 0 格。', { '第 0 格': () => { see.show(); what.to({ str: '以前：第 0 行看 1 格' }, 0.01).show(); } });
  say('现在 decode 的第 0 行，是第 4 个位置上的新 token。', { '第 4 个': () => me.show().pop() });
  say('它可以看第 0 到第 4 格，一共是 position 加 1 格。', { '第 0 到': () => { see.to({ w: 770, x: (X(0) + X(4)) / 2 }, 0.9); what.to({ str: '现在：看 position ＋ 行号 ＋ 1 ＝ 5 格' }, 0.01); }, '加 1': () => what.pop() });
  say('后面还没写的格子，永远看不到。', { '没写': () => [5, 6, 7].forEach(i => { paint(c[i], RED); c[i].pop(); }) });
  const free = big(960, 640, '所以开始新文章时，不用清空 cache', { size: 44, color: MXU[0] });
  say('所以开始一篇新文章时，连清空 cache 都不用。', { '清空': () => free.show() });
  const code1 = code(SIM, 'for (int row = 0; row < in.out_h', 'softmax_row_i8(a + at', 60, 700, { width: 1800, size: 30, title: 'simulator.cpp  VecSoftmax' });
  say('代码里只多了一项：有效长度，加上 position，再加行号。', { '多了': () => code1.show(), 'position': () => code1.focus('softmax_row_i8') });
});

// ------------------------------------------------------------------ 15
scene('数据竞争检查', () => {
  heading('第 10 章：两条指令有没有碰到同一块内存？', { on: true });
  const mem = [0, 1, 2, 3, 4, 5, 6, 7].map(i => box(445 + i * 147, 450, 137, 120, i < 8 ? 'pos ' + (i < 7 ? i : '…') : '', GRAY, { size: 32 }));
  const bar1 = frame(445, 450, 147, 140, DMA);
  const q = big(960, 280, '编译时不知道 position 是多少', { size: 44, color: RED[0] });
  say('第 10 章的编译器会检查，指令之间有没有数据竞争。', { '检查': () => showAll(mem, 0.08) });
  say('现在地址会移动，编译时不知道它会碰到哪一行。', { '移动': () => { bar1.show(); bar1.to({ x: 445 + 3 * 147 }, 0.7).to({ x: 445 + 147 }, 0.6, 0.8).to({ x: 445 + 5 * 147 }, 0.6, 1.5); }, '不知道': () => q.show() });
  const all1 = big(960, 620, '假设它可能碰到任何一个 position：整个 cache', { size: 46, color: MXU[0] });
  say('做法很保守：假设它可能碰到整个 cache。', { '整个': () => { q.hide(); bar1.to({ x: (445 + 445 + 7 * 147) / 2, w: 7 * 147 + 147 }, 0.8); mem.forEach(m => paint(m, DMA, 0.8)); all1.show(); } });
  const a = box(600, 790, 600, 130, '依赖可能太多', GOLD, { size: 44, sub: '多等一下，没关系' }), b = box(1320, 790, 600, 130, '绝对不会太少', SPM, { size: 44, sub: '答案一定正确' });
  say('这样算出来的依赖可能太多，但绝对不会太少。', { '太多': () => a.show(), '太少': () => b.show().pop() });
  say('宁可多等一下，也不能算错。', { '多等': () => a.pop(), '算错': () => b.pop() });
});

// ------------------------------------------------------------------ 16
scene('两个程序', () => {
  const first = group(() => {
    heading('回答一个问题，要做两种工作', { on: true });
    const tk = (x, y, pal) => box(x, y, 50, 60, '', pal, { r: 8 });
    const lp = big(160, 300, 'Prefill', { size: 52, color: VPU[0], anchor: 'start' }), ld = big(160, 580, 'Decode', { size: 52, color: MXU[0], anchor: 'start' });
    const sp = label(160, 360, '预填：读提示', { anchor: 'start' }), sd = label(160, 640, '解码：写回答', { anchor: 'start' });
    const p = Array.from({ length: 16 }, (_, i) => tk(560 + i * 62, 310, VPU));
    const d = Array.from({ length: 6 }, (_, i) => tk(560 + i * 140, 590, GOLD));
    const da = Array.from({ length: 5 }, (_, i) => arrow([[595 + i * 140, 590], [665 + i * 140, 590]], { color: MXU[0], width: 5, head: 18 }));
    const np = label(1025, 420, '全部已经知道 → 一起算', { size: 38, color: INK }), nd = label(910, 700, '下一个要等上一个 → 一个一个算', { size: 38, color: INK });
    say('用户按下回车之后，模型其实在做两件很不一样的事。', { '两件': () => { lp.show(); ld.show(); } });
    say('第一件叫 prefill，也就是预填：把整个提示读完。', { 'prefill': () => { lp.pop(); sp.show(); }, '整个提示': () => showAll(p, 0.04) });
    say('提示里的字全都知道了，可以很多个一起算。', { '一起算': () => { np.show(); p.forEach(c => c.pop()); } });
    say('第二件叫 decode，也就是解码：写回答。', { 'decode': () => { ld.pop(); sd.show(); d[0].show(); } });
    say('下一个字要等上一个出来，只能一个一个算。', { '下一个字': () => d.slice(1).forEach((c, i) => { da[i].to({ p: 1 }, 0.3, i * 0.45); c.show(0.3, i * 0.45 + 0.25); }), '只能': () => nd.show() });
    const both = big(960, 850, '所以编译两个程序：prefill 一次 16 个，decode 一次 1 个', { size: 44, color: SPM[0] });
    say('所以我们编译两个程序：一个一次读 16 个，一个一次读 1 个。', { '两个程序': () => both.show(), '读 16': () => p.forEach(c => c.pop()), '1 个': () => d[0].pop() });
  }, { on: true });
  first.hide();
  const t = terminal(OUT, '== 2. Two programs', 'cache = 3 layers', { x: 60, y: 100, width: 1800, size: 25 });
  t.show();
  const n1 = box(520, 620, 800, 200, '4,156', VPU, { size: 62, sub: 'prefill：平均每个 token 的周期' });
  const n2 = box(1400, 620, 800, 200, '66,167', MXU, { size: 62, sub: 'decode：每个 token 的周期' });
  say('看真实结果。', { '结果': () => t.reveal('== 2', 'cache = 3', 0.15) });
  say('prefill 读 16 个 token，花了 66502 个周期。', { 'prefill': () => t.focus('prefill'), '66502 个': () => t.pop() });
  say('decode 写 1 个 token，花了 66167 个周期。居然几乎一样！', { 'decode': () => t.focus('decode'), '几乎一样': () => t.focus('prefill', 'decode') });
  say('平均下来，prefill 的每个 token 快了大约 16 倍。原因等一下解释。', { '平均': () => { n1.show(); n2.show(); }, '16 倍': () => n1.pop() });
  const c = code(CACHED, 'if (with_scores) b.g.outputs', 'b.g.outputs.insert', 260, 780, { width: 1400, size: 26, title: 'cached_gpt.cpp  build_cached_gpt_graph()' });
  say('还有，prefill 不算分数，因为提示的下一个字早就知道了。', { '不算分数': () => { n1.hide(); n2.hide(); t.focus('no scores'); c.show().focus('if (with_scores)'); } });
  const dce = box(960, 620, 1500, 150, '第 04 章的死代码删除', SPM, { size: 46, sub: '最后一层的 softmax、投影、FFN 没人用 → 自动消失' });
  say('建图时只是少写一个输出，第 04 章的死代码删除就接手了。', { '少写': () => c.focus('if (with_scores)'), '死代码': () => dce.show() });
  say('没人用的 softmax、投影和 FFN，全部自动消失。老 pass 不用改。', { '没人用': () => dce.pop(), '全部': () => c.focus('b.g.outputs.insert') });
});

// ------------------------------------------------------------------ 17
scene('一起编译', () => {
  const first = group(() => {
    const f = figure(DIR + 'images/ch20_programs.svg', { x: 960, y: 500, w: 1600, maxH: 840 });
    f.show();
    say('两个程序用的是同一套权重，所以要一起编译。', { '同一套': () => f.spot('权重与表格'), '一起编译': () => f.spot('^权重与表格') });
    say('第一，相同的常量只存一次，权重是 403664 个字节。', { '相同': () => f.spot('权重与表格'), '403664 个': () => f.spot('403,664 字节') });
    say('第二，同名的 cache 放在同一个地址，一边写的，另一边才读得到。', { '同名': () => f.spot('KV cache'), '一边写': () => f.spot('一次读 16 个 token'), '读得到': () => f.spot('一次一个 token') });
    say('第三，两个程序不会同时执行，所以中间结果共用一块内存。', { '中间结果': () => f.spot('中间结果') });
  }, { on: true });
  first.hide();
  const sh = heading('两个程序的 scale 必须一样');
  const p = box(480, 330, 520, 150, 'prefill 写', VPU, { size: 44, sub: '1 格 ＝ 0.02' });
  const c = box(960, 560, 420, 130, 'K 的 cache', KC, { size: 44 });
  const d = box(1440, 330, 520, 150, 'decode 读', RED, { size: 44, sub: '1 格 ＝ 0.03' });
  const a1 = arrow([[560, 410], [770, 530]], { color: VPU[0] }), a2 = arrow([[1150, 530], [1360, 410]], { color: RED[0] });
  
  const wrong = big(1440, 500, '读出来全部错', { color: RED[0], size: 40 });
  say('还有一个容易忽略的地方：量化的 scale。', { 'scale': () => { sh.show(); p.show(); c.show(); d.show(); } });
  say('如果 prefill 认为 1 格是 0.02，decode 却认为是 0.03。', { 'prefill': () => { p.pop(); a1.to({ p: 1 }); }, 'decode': () => { a2.to({ p: 1 }); d.pop(); } });
  say('那读出来的 K，全部都会错。', { '全部': () => { wrong.show().pop(); c.to({ fill: RED[1], stroke: RED[0] }); } });
  const code1 = code(COMP, 'const Value& other = *first_user', 'u.layout.value[id] = cache_address', 60, 640, { width: 1800, size: 30, title: 'compiler.cpp  compile_int8_graphs()' });
  say('所以只校准一次，两张图用同样的结果。', { '校准一次': () => { wrong.hide(); d.to({ label: 'decode 读', fill: MXU[1], stroke: MXU[0] }); c.to({ fill: KC[1], stroke: KC[0] }); a2.hide(); p.pop(); }, '同样': () => { d.hide(); a1.hide(); p.hide(); c.hide(); box(960, 290, 700, 150, '只校准一次', SPM, { size: 50, sub: '两个程序共用同一组 scale' }).show(); [['prefill', VPU, 560], ['decode', MXU, 1360]].forEach(([n, pal, x]) => { box(x, 510, 460, 110, n + '：1 格 ＝ 同一个数', pal, { size: 36 }).show(0.4, 0.4); arrow([[960 + (x - 960) * 0.3, 370], [x, 450]], { color: SPM[0] }).to({ p: 1 }, 0.5, 0.2); }); } });
  say('编译器还会检查，形状或 scale 不一致就报错。', { '检查': () => code1.show().focus('check(v.shape'), '报错': () => code1.pop() });
});

// ------------------------------------------------------------------ 18
scene('40 个 token 的提示', () => {
  heading('提示有 40 个 token，可是 prefill 一次固定读 16 个', { size: 44, on: true });
  const X = i => 150 + i * 34;
  const c = Array.from({ length: 48 }, (_, i) => box(X(i), 420, 30, 90, '', GRAY, { r: 5, sw: 2 }));
  const num = [0, 16, 32, 39, 47].map(i => label(X(i), 340, i, { size: 30 }));
  const br = [0, 1, 2].map(k => frame(X(16 * k) + 255, 420, 16 * 34 + 2, 110, VPU));
  const names = [['第 1 次 prefill', 'position ＝ 0'], ['第 2 次 prefill', 'position ＝ 16'], ['第 3 次 prefill', 'position ＝ 32']].map(([a, b], k) => [big(X(16 * k) + 255, 530, a, { size: 34, color: VPU[0] }), label(X(16 * k) + 255, 580, b, { size: 28 })]);
  say('第三个问题：程序的形状是固定的，提示却有长有短。', { '固定': () => showAll(c.slice(0, 40), 0.02), '有长有短': () => { num[0].show(); num[3].show(); } });
  say('比如提示有 40 个 token。前 39 个交给 prefill。', { '39': () => c.slice(0, 39).forEach((e, i) => paint(e, KC, 0.4 + i * 0.01)) });
  const run = k => () => { br[k].show(); showAll(names[k]); if (k) br[k - 1].to({ o: 0.35 }); c.slice(16 * k, Math.min(16 * k + 16, 39)).forEach((e, i) => e.pop(i * 0.04)); };
  say('切成一段一段，每段 16 个。第 1 段从 0 开始，第 2 段从 16 开始。', { '第 1 段': run(0), '第 2 段': () => { num[1].show(); run(1)(); } });
  say('第 3 段只剩 7 个，后面 9 个空位补 0。', { '第 3 段': () => { num[2].show(); run(2)(); }, '补 0': () => { num[4].show(); c.slice(39).forEach((e, i) => { e.show(0.2, i * 0.08); paint(e, RED); }); } });
  const last = big(960, 690, '第 39 号 token → decode（position 39），算出第一个字', { size: 42, color: MXU[0] });
  say('最后一个 token 交给 decode，因为我们需要它的分数。', { 'decode': () => { br[2].to({ o: 0.35 }); last.show(); paint(c[39], GOLD); c[39].show().pop(); } });
  say('补 0 的地方也写进了 cache。没关系，softmax 看不到它们。', { '补 0': () => c.slice(40).forEach((e, i) => e.pop(i * 0.05)), '看不到': () => c.slice(40).forEach(e => e.to({ o: 0.4 })) });
  say('之后 decode 会用真正的 K 和 V，把它们盖掉。', { '盖掉': () => c.slice(40, 44).forEach((e, i) => { e.to({ o: 1, fill: GOLD[1], stroke: GOLD[0] }, 0.3, i * 0.3).pop(i * 0.3); }) });
  const code1 = code(CACHED, 'session_.run(0, embed_tokens', 'return next(ids.back());', 60, 610, { width: 1800, size: 28, title: 'cached_gpt.cpp  CachedGenerator::start()' });
  const loop = big(960, 550, 'for：position_ ＝ 0、16、32，每次跑一遍 prefill', { size: 40, color: VPU[0] });
  say('对应的代码就这几行：一个循环跑 prefill，最后调用一次 next。', { '代码': () => { last.hide(); names.flat().forEach(e => e.hide()); code1.show(); }, '循环': () => { loop.show(); code1.focus('session_.run(0', 'prefill_cycles_ +='); }, 'next': () => code1.focus('return next') });
});

// ------------------------------------------------------------------ 19
scene('答案一样吗，快了多少', () => {
  const h = heading('先确认答案没变', { on: true });
  const t = terminal(OUT, '== 4. Is it still', 'positions: scores are identical', { x: 260, y: 220, width: 1400, size: 34 });
  const bit = big(960, 560, '逐位相同', { size: 120, color: SPM[0] });
  const why = label(960, 680, '每个 token 本来就和后面的无关，整数计算也没有误差累积', { size: 38 });
  say('快之前要先问：答案有没有变？', { '有没有变': () => t.show().reveal('== 4') });
  say('demo 把 64 个字一个一个送进去，和第 19 章的程序比较。', { '64 个': () => t.pop(), '比较': () => t.pop() });
  say('64 个位置的分数全部相同，一个比特都不差。', { '全部相同': () => t.reveal('positions: scores'), '比特': () => bit.show().pop() });
  say('不是很接近，是完全相同。因为整数计算没有误差累积。', { '完全相同': () => bit.pop(), '整数': () => why.show() });
  [t, bit, why].forEach(e => e.hide());
  const t2 = terminal(OUT, '== 5. How much faster', '  improvement', { x: 160, y: 200, width: 1600, size: 32 });
  say('答案一样了，再看速度。', { '速度': () => { h.to({ str: '再看速度：写一个新字' }, 0.01); t2.show().reveal('== 5', '  improvement', 0.2); } });
  const rows = [['乘加次数', 64, SPM, '64 倍'], ['DRAM 流量', 2.6, DMA, '2.6 倍'], ['周期', 3, MXU, '3 倍']];
  const bars = rows.map(([n, v, pal], i) => bar(560, 590 + i * 110, 1150, v, 64, pal, { h: 70, size: 40, label: n, unit: ' 倍' }));
  say('乘加次数从 23992320 降到 374880，少了 64 倍。', { '乘加': () => t2.focus('without cache', 'with cache'), '64 倍': () => { t2.focus('improvement'); bars[0].grow(); } });
  say('DRAM 的流量只少了 2.6 倍，周期只少了 3 倍。', { '2.6': () => bars[1].grow(), '3 倍': () => bars[2].grow() });
  const q = big(960, 920, '计算少了 64 倍，时间为什么只少 3 倍？', { size: 46, color: RED[0] });
  say('计算少了 64 倍，时间却只少 3 倍。为什么？', { '为什么': () => q.show().pop() });
});

// ------------------------------------------------------------------ 20
scene('瓶颈在内存带宽', () => {
  heading('decode 一个 token：66,167 个周期，谁在忙？', { on: true });
  const rows = [['DMA', 97.6, DMA], ['MXU', 7.4, MXU], ['VPU', 1.7, VPU]];
  const bars = rows.map(([n, v, pal], i) => bar(420, 280 + i * 110, 1250, v, 100, pal, { h: 70, size: 40, label: n, unit: '%', inside: 200 }));
  say('看看三个部件忙碌的时间。', { '部件': () => bars.forEach(b => b.grow(0.01)) });
  say('搬数据的 DMA 忙了 97.6% 的时间。', { 'DMA': () => text(960, 610, 'DMA 几乎没停过', { size: 40, weight: 700, color: DMA[0] }).show().hide(0.3, 3.5) });
  say('做乘法的 MXU 只忙了 7.4%，几乎都在等数据。', { 'MXU': () => text(960, 610, 'MXU 在发呆', { size: 40, weight: 700, color: MXU[0] }).show(0.3, 1).hide(0.3, 3.2) });
  const w = box(420, 700, 400, 150, '权重', DRAM, { size: 50, sub: '403,664 字节' });
  const spm = box(1500, 700, 400, 150, '芯片', SPM, { size: 50 });
  const a = arrow([[640, 700], [1280, 700]], { color: DMA[0], width: 14, head: 34 });
  const n = number(960, 655, 0, { size: 52, color: DMA[0], format: v => Math.round(v).toLocaleString('en-US') + ' 周期' });
  say('因为不管算几个 token，权重都要从 DRAM 完整读一遍。', { '权重': () => { w.show(); spm.show(); }, '完整读': () => a.to({ p: 1 }, 1.2) });
  say('光是这一件事，就要 50458 个周期。', { '50458': () => n.show().to({ value: 50458 }, 1.2) });
  const toks = Array.from({ length: 16 }, (_, i) => box(590 + i * 50, 860, 40, 50, '', VPU, { r: 6 }));
  say('这就是 prefill 快的原因：权重搬一次，给 16 个 token 用。', { '搬一次': () => a.to({ p: 0 }, 0.01).to({ p: 1 }, 1, 0.05), '16 个': () => showAll(toks, 0.05) });
  const noodle = big(960, 940, '煮 1 碗面还是 16 碗面，都要先等水烧开', { size: 40, color: MXU[0] });
  say('就像煮面：煮 1 碗还是 16 碗，都要先等一锅水烧开。', { '煮面': () => noodle.show(), '烧开': () => noodle.pop() });
  say('真正的 GPU 跑大模型时，decode 也常常卡在内存带宽上。', { '内存带宽': () => noodle.to({ str: '瓶颈是内存带宽，不是计算' }, 0.01).pop() });
  say('所以服务商要把很多用户的请求凑在一起算，这叫 batching。第 23 章再细讲。', { '很多用户': () => toks.forEach((t, i) => { paint(t, [GOLD, KC, VC, DMA][i % 4]); t.pop(i * 0.05); }), 'batching': () => noodle.to({ str: 'batching：多个请求分摊一次读权重' }, 0.01).pop() });
});

// ------------------------------------------------------------------ 21
scene('写出来的字，和满了怎么办', () => {
  const t = terminal(OUT, '== 6. The same text', 'prefill 66502', { x: 260, y: 100, width: 1400, size: 28 });
  t.show();
  say('最后让它写一段文字。提示是 ROMEO 冒号，接着写 57 个字符。', { '文字': () => t.reveal('== 6', 'ROMEO', 0.2), '57 个': () => t.reveal('Tyre is', 'Well, father', 0.4) });
  say('和上一章写出来的一模一样，只是快了大约 3 倍。', { '一模一样': () => { t.reveal('identical', 'prefill 66502'); t.focus('identical'); }, '3 倍': () => t.focus('prefill 66502') });
  const full = big(960, 610, '这个小 GPT 最多记 64 个 token。满了怎么办？', { size: 42 });
  const X = i => 420 + i * 72;
  const c = Array.from({ length: 16 }, (_, i) => box(X(i), 700, 66, 80, '', KC, { r: 6 }));
  const cn = label(960, 790, '每一格代表 4 个 token', { size: 28 });
  say('可是 cache 只有 64 格，写满了怎么办？', { '64 格': () => { full.show(); cn.show(); showAll(c, 0.05); }, '写满': () => c.forEach(e => e.pop()) });
  say('做法是：保留最近的一半，重新 prefill，然后继续写。', { '一半': () => { c.slice(0, 8).forEach(e => e.to({ o: 0 }, 0.5)); c.slice(8).forEach((e, i) => e.to({ x: X(i) }, 0.8, 0.5)); }, '重新': () => c.slice(8).forEach((e, i) => { paint(e, GOLD); e.pop(i * 0.1); }) });
  const why = big(960, 870, '位置编码加在输入里：换了位置，K 和 V 就全变了', { size: 40, color: RED[0] });
  say('为什么不能只丢最旧的一个？因为 GPT-2 把位置编码加在输入里。', { '最旧': () => c[8].pop(), '位置编码': () => why.show() });
  say('token 一换位置，K 和 V 就全部变了，只能重新算过。', { '全部变了': () => c.slice(8).forEach((e, i) => { paint(e, RED); e.pop(i * 0.05); }) });
  say('LLaMA 用的 RoPE 在这方面比较有弹性，这是它受欢迎的原因之一。', { 'RoPE': () => why.to({ str: 'LLaMA 的 RoPE 比较有弹性', color: SPM[0] }, 0.01).pop() });
});

// ------------------------------------------------------------------ 22
mistakesScene('总结几个常见错误。', [
  ['两个程序用了不同的 scale', '读出来的 K 和 V 全部放大或缩小', '第一，两个程序用不同的 scale，读出来的 K 和 V 全部走样。', '全部走样'],
  ['遮罩没有加上 position', '只看得到第一个字，或看到补 0 的格子', '第二，遮罩忘了加 position，就只看得到第一个字，或看到空格子。', '就只看得到'],
  ['依赖分析只看 position ＝ 0', '运行到后面才发生数据竞争', '第三，依赖分析只看位置 0 的地址，运行到后面才出现数据竞争。', '运行到后面'],
  ['换新文章时 position 没归零', '新文章接在旧文章后面', '第四，换新文章时忘了归零，新文章就接在旧文章后面了。', '接在'],
]);

// ------------------------------------------------------------------ 23
quizScene(() => {
  heading('提示有 33 个 token', { on: true });
  const X = i => 240 + i * 45;
  const c = Array.from({ length: 33 }, (_, i) => box(X(i), 370, 40, 90, '', GRAY, { r: 6, sw: 2 }));
  const qs = [big(960, 560, 'prefill 要执行几次？（每次 16 个）'), big(960, 650, 'decode 从哪个 position 开始？')];
  say('考考你：提示有 33 个 token，prefill 要执行几次？', { '33 个': () => showAll(c, 0.03), '几次': () => qs[0].show() });
  say('decode 又从哪个 position 开始？', { 'position': () => qs[1].show() });
  return { c, qs, X };
}, ({ c, qs, X }) => {
  const f = [0, 1].map(k => frame(X(16 * k) + 337.5, 370, 16 * 45 + 2, 110, VPU));
  const a1 = big(960, 760, '32 ÷ 16 ＝ 2 次 prefill', { size: 56, color: VPU[0] }), a2 = big(960, 860, 'decode 从 position 32 开始（第 32 号 token）', { size: 50, color: MXU[0] });
  say('答案：最后一个留给 decode，前 32 个交给 prefill。', { '最后一个': () => { qs.forEach(q => q.to({ o: 0.4 })); paint(c[32], GOLD); c[32].pop(); }, '前 32': () => c.slice(0, 32).forEach(e => paint(e, KC)) });
  say('32 除以 16，要执行 2 次。', { '除以': () => f.forEach(e => e.show()), '2 次': () => a1.show().pop() });
  say('最后一个是第 32 号，所以 decode 从 position 32 开始。', { '第 32 号': () => c[32].pop(), '开始': () => a2.show().pop() });
});

// ------------------------------------------------------------------ 24
summaryScene([
  ['因果遮罩保证旧的 K 和 V 不变，可以存起来重用', '总结一下。第一，因果遮罩保证旧的 K 和 V 不变，可以存起来。'],
  ['图里用纯粹的 Append，编译器变成原地写入', '第二，图里用单纯的 Append，编译器把它变成原地写入。'],
  ['一个 position 寄存器，让固定程序处理变长文字', '第三，一个 position 寄存器，让固定的程序处理越来越长的文字。'],
  ['prefill 和 decode 共用权重、cache 和 scale', '第四，prefill 和 decode 共用权重、cache 和 scale。'],
  ['计算少 64 倍，但卡在内存带宽，只快 3 倍', '第五，计算少了 64 倍，但卡在内存带宽，只快 3 倍。'],
], ['下一章：载入真正的 GPT-2', '下一章，我们载入真正的 GPT-2。']);
