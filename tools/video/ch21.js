// Chapter 21: the real GPT-2: weights, BPE tokenizer, a larger chip and a faster compiler.
// uses: steps/ch21_gpt2/bpe.cpp, steps/ch21_gpt2/old_checkpoint.py, steps/ch21_gpt2/gpt2.h, steps/ch09_tiling/tiling.cpp, steps/ch14_compiler/compiler.cpp, steps/ch21_gpt2/nearest_dependencies.cpp, tools/video/outputs/ch21_gpt2.txt
'use strict';
window.CHAPTER = 'TinyNPU · 第 21 章 真正的 GPT-2';

const DIR = 'steps/ch21_gpt2/', BPE = DIR + 'bpe.cpp', OUT = 'tools/video/outputs/ch21_gpt2.txt', RUN = '$ ./build/ch21_gpt2';
const label = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 32, color: SOFT }, o));
const big = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 42, weight: 700 }, o));
const mono = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 38, mono: true }, o));
const term = (from, to, y, width, o = {}) => terminal(OUT, from, to, Object.assign({ x: 960 - width / 2, y, width, title: RUN, size: 30 }, o));
const hollow = e => { e.node.firstChild.setAttribute('fill-opacity', 0); return e; };

// Hides everything the current scene has drawn so far, to make room for its second part.
const clearScene = () => { const s = scenes[scenes.length - 1]; elements.filter(e => e.scene === s && e !== s.fade && e.target.o > 0).forEach(e => e.hide(0.3)); };

// A word as touching tiles. Every byte is one unit wide, so merging two tiles moves nothing else.
function word(cx, y, letters, { unit = 120, h = 96, size = 46, pal = VPU, on = false } = {}) {
  const left = cx - letters.length * unit / 2;
  const parts = letters.map((c, i) => ({ from: i, len: 1, str: c, e: box(left + (i + 0.5) * unit, y, unit - 10, h, c, pal, { size, mono: true, on, r: 12 }) }));
  const live = parts.slice();
  return {
    tiles: live,
    show: (gap = 0.1) => live.forEach((p, i) => p.e.show(0.3, i * gap)),
    hide: () => parts.forEach(p => p.e.hide()),
    mark: (i, c = DMA) => { paint(live[i].e, c); paint(live[i + 1].e, c); },
    merge: (i, c = SPM, delay = 0) => {
      const a = live[i], b = live[i + 1];
      a.str += b.str; a.len += b.len;
      const x = left + (a.from + a.len / 2) * unit;
      a.e.to({ x, w: a.len * unit - 10, label: a.str, fill: c[1], stroke: c[0] }, 0.45, delay).pop(delay + 0.45);
      b.e.to({ x, o: 0 }, 0.45, delay);
      live.splice(i + 1, 1);
    },
  };
}
// A row of finished tokens, each as wide as its text.
function tokens(x, y, list, { size = 40, h = 80, pal = VPU, gap = 8, cw = 0.62 } = {}) {
  const widths = list.map(s => Math.max(64, [...s].length * size * cw + 32));
  let left = x === null ? 960 - (widths.reduce((a, b) => a + b, 0) + gap * (list.length - 1)) / 2 : x;
  return list.map((s, i) => { const b = box(left + widths[i] / 2, y, widths[i], h, s, Array.isArray(pal[0]) ? pal[i % pal.length] : pal, { size, mono: true, r: 10 }); left += widths[i] + gap; return b; });
}

// ------------------------------------------------------------------ 1
scene('开场', () => {
  const t1 = text(960, 370, '载入真正的 GPT-2', { size: 112, weight: 700, on: true });
  const t2 = text(960, 500, '权重、BPE tokenizer、更快的编译器', { size: 46, color: SOFT, on: true });
  const n = number(960, 700, 0, { size: 100, color: MXU[0] });
  const nl = label(960, 800, '个参数，OpenAI 2019 年发表', { size: 36 });
  say('大家好，这是第 21 章。前面的 mini GPT，是我们自己训练的玩具。', { '玩具': () => t2.pop() });
  say('今天换成真的：OpenAI 的 GPT-2，有 1.24 亿个参数。', { 'OpenAI': () => nl.show(), '1.24': () => n.show(0.2).to({ value: 124439808 }, 1.6) });
  [t1, t2, n, nl].forEach(e => e.hide());
  const head = big(960, 200, '我们自己的 C++ 程序写出来的：', { color: MXU[0] });
  const rows = ['The capital of France is a sprawling metropolis,', 'with a metropolitan area of more than 2 million people, ...'].map((s, i) => mono(960, 330 + i * 80, s, { size: 38 }));
  say('它能在我们自己写的 C++ 程序里，写出通顺的英文。', { '我们自己': () => head.show(), '通顺': () => rows.forEach((r, i) => r.show(0.5, i * 0.6)) });
  const fast = number(960, 660, 1, { size: 130, color: SPM[0], format: v => Math.round(v) + ' 倍' });
  const fl = label(960, 770, '编译器变快，产生的程序完全不变', { size: 38 });
  say('为了装下它，编译器还得快 14 倍。', { '编译器': () => fl.show(), '还得': () => fast.show(0.2).to({ value: 14 }, 0.6) });
});

// ------------------------------------------------------------------ 2
scene('从玩具到真的', () => {
  const small = box(330, 420, 60, 60, '', MXU, { solid: true, r: 8 });
  const sl = label(330, 510, 'mini GPT', { size: 36, color: INK });
  const h1 = text(960, 145, '结构一样，大小差很多', { size: 50, weight: 700, color: MXU[0], on: true });
  const giant = box(1320, 430, 440, 440, 'GPT-2', MXU, { size: 80, solid: true });
  const x357 = number(660, 440, 1, { size: 96, color: RED[0], format: v => Math.round(v) + ' 倍' });
  say('GPT-2 的结构，和 mini GPT 完全相同，只是大了 357 倍。', { 'GPT-2': () => giant.show().pop(), 'mini': () => { small.show(); sl.show(); }, '357#1': () => x357.show(0.2).to({ value: 357 }, 1) });
  const ok = big(960, 750, '编译器一行都不用改，就能编译它', { color: SPM[0], size: 48 });
  say('所以编译器一行都不用改，就能编译它。', { '一行': () => ok.show().pop() });
  const h2 = heading('能编译，不等于好用：还差三件事', { y: 280, color: INK });
  const items = [['BPE tokenizer', '真正的切词方法', VPU], ['大一号的芯片', '装得下大模型', MXU], ['更快的编译器', '原来的写法太慢', SPM]]
    .map(([a, b, p], i) => box(400 + i * 560, 530, 480, 200, a, p, { size: 46, sub: b }));
  say('可是能编译，不等于好用。还差三件事。', { '能编译': () => { [small, sl, giant, x357, ok, h1].forEach(e => e.hide()); h2.show(); }, '不等于': () => items.forEach(e => e.show(0.3).to({ o: 0.3 }, 0.3, 0.4)) });
  say('第一，要会切词。第二，要大一号的芯片。第三，编译器要快。', { '第一': () => items[0].show().pop(), '第二': () => items[1].show().pop(), '第三': () => items[2].show().pop() });
});

// ------------------------------------------------------------------ 3
scene('下载权重', () => {
  heading('第零步：把权重拿到手', { on: true });
  const a = box(330, 360, 360, 150, 'Hugging Face', GRAY, { size: 40, sub: '公开的模型仓库' });
  const b = box(960, 360, 360, 150, 'pytorch_model.bin', DRAM, { size: 32, sub: '548 MB', mono: true });
  const c = box(1590, 360, 360, 150, 'gpt2.tgpt', SPM, { size: 40, sub: '第 19 章的格式', mono: true });
  const l1 = arrow([[515, 360], [775, 360]]), l2 = arrow([[1145, 360], [1405, 360]]);
  say('权重有 548 MB，太大了，不能放进仓库，所以写了下载脚本。', { '548#1': () => { a.show(); l1.to({ p: 1 }, 0.8); b.show(0.4, 0.6); }, '脚本': () => mono(960, 230, 'python3 steps/ch21_gpt2/download.py', { size: 34 }).show() });
  const file = mono(560, 560, 'SHA-256( 文件 )', { size: 38 }), want = mono(1360, 560, '脚本里记下的值', { size: 38 });
  const h1 = box(560, 650, 460, 80, '7c5d3f4b…de1421', GOLD, { size: 34, mono: true }), h2 = box(1360, 650, 460, 80, '7c5d3f4b…de1421', GOLD, { size: 34, mono: true });
  const eq = big(960, 650, '=', { size: 64, color: SPM[0] });
  say('下载完，先检查 SHA 256 校验码，它像文件的指纹。', { 'SHA': () => { file.show(); h1.show(); }, '指纹': () => { want.show(); h2.show(); eq.show().pop(); } });
  const bad = label(960, 760, '文件损坏，或者被换掉 → 停下来', { size: 38, color: RED[0] });
  say('只要有一个字节不同，指纹就完全不一样。', { '一个字节': () => { h1.to({ label: '完全不同的值', fill: RED[1], stroke: RED[0] }, 0.3); eq.to({ str: '≠', color: RED[0] }, 0.2); }, '完全不一样': () => bad.show() });
  say('指纹对上了，再把每个矩阵写成我们自己的格式。', { '对上': () => { h1.to({ label: '7c5d3f4b…de1421', fill: GOLD[1], stroke: GOLD[0] }, 0.3); eq.to({ str: '=', color: SPM[0] }, 0.2); bad.hide(); }, '写成': () => { l2.to({ p: 1 }, 0.6); c.show(0.4, 0.4); } });

  clearScene();
  heading('网上下载的 .bin 文件，可能藏着代码', { color: RED[0] }).show();
  const f = box(560, 500, 520, 460, '', GRAY, { r: 24 }), fl = label(560, 310, 'PyTorch 旧格式（pickle）', { color: INK, size: 34 });
  const nums = [0, 1, 2].map(i => box(560, 400 + i * 90, 380, 70, '权重数字', VPU, { size: 34 }));
  const evil = box(560, 670, 380, 70, '一段程序代码', RED, { size: 34, solid: true });
  say('PyTorch 的旧格式，是用 Python 的 pickle 存的。', { 'PyTorch': () => { f.show(); nums.forEach((n, i) => n.show(0.3, i * 0.2)); }, 'pickle': () => fl.show() });
  const pc = box(1400, 500, 420, 180, '你的电脑', DRAM, { size: 46 });
  say('它不只能存数字，还能藏代码，一打开就执行。', { '藏代码': () => evil.show().pop(), '执行': () => { pc.show(); evil.to({ x: 1400, y: 660 }, 0.9, 0.3); paint(pc, RED, 1.4); } });
  const unwrapped = label(1400, 770, '就像收到一个陌生包裹，一拆就启动', { size: 34, color: RED[0] });
  say('就像一个陌生包裹，一拆开就自己启动了。', { '包裹': () => unwrapped.show() });
  [f, fl, evil, pc, unwrapped, ...nums].forEach(e => e.hide());
  const src = code(DIR + 'old_checkpoint.py', 'class _Reader', 'raise pickle.Unpickling', 60, 220, { width: 1800, size: 30 });
  say('我们的读取器只有几十行，只认得建立张量需要的几个名字。', { '读取器': () => src.show(), '几个名字': () => src.focus('if (module, name) == ("collections"', 'return name') });
  say('其他的东西，一律拒绝。', { '拒绝': () => src.focus('raise pickle') });
  const st = box(960, 830, 1200, 100, 'safetensors：只存数字，没有地方藏代码', SPM, { size: 40 });
  say('所以现在大家改用 safetensors：它只存数字。', { 'safetensors': () => st.show().pop() });
});

// ------------------------------------------------------------------ 4
scene('怎么切词', () => {
  heading('文字要先切成 token：怎么切？', { on: true });
  const rows = [['一个字符一块', 300], ['一个单词一块', 500], ['BPE', 700]].map(([s, y]) => big(150, y, s, { anchor: 'start', size: 40 }));
  const chars = tokens(520, 300, [...'unbelievable'], { gap: 8, pal: GRAY });
  say('第 15 章说过，模型读的是 token。那一个 token 应该多大？', { '15#1': () => mono(960, 830, 'unbelievable', { size: 64 }).show().hide(0.3, 2.6), '多大': () => rows.forEach((r, i) => r.show(0.3, i * 0.2)) });
  say('一个字符一块，什么都写得出来，可是一句话要几百块，实在太慢了。', { '一个字符': () => chars.forEach((c, i) => c.show(0.2, i * 0.08)), '太慢': () => chars.forEach(c => paint(c, RED)) });
  const whole = tokens(520, 500, ['unbelievable'], { pal: GRAY });
  const dict = label(1010, 500, '新词呢？不认得', { anchor: 'start', color: RED[0], size: 38 });
  say('一个单词一块，句子短了，可是单词数不完，新词就不会了。', { '单词一块': () => whole[0].show(), '新词': () => { dict.show(); paint(whole[0], RED); } });
  const sub = tokens(520, 700, ['un', 'bel', 'iev', 'able'], { pal: [SPM, VPU, GOLD, MXU] });
  const note = label(1100, 700, '常见的整块，少见的切几段', { anchor: 'start', color: SPM[0], size: 36 });
  say('BPE 在中间：常见的词是一整块，少见的词切成几段。', { 'BPE': () => sub.forEach((c, i) => c.show(0.3, i * 0.2)), '常见': () => note.show() });
  const idea = box(960, 850, 1180, 96, '从单个字节开始，把最常相邻的两个合并，一直重复', MXU, { size: 38, solid: true });
  say('做法很简单：从单个字节开始，把最常挨在一起的两个合并。', { '单个字节': () => idea.show(), '合并': () => idea.pop() });
  say('然后一直重复。它的全名就叫 byte pair encoding。', { '重复': () => idea.pop(), 'byte': () => mono(150, 760, 'byte pair encoding', { size: 30, anchor: 'start', color: MXU[0] }).show() });
});

// ------------------------------------------------------------------ 5
scene('学合并：第一步', () => {
  heading('假设全部训练文字，只有 7 个单词', { on: true });
  const spec = [['low', 3, 230], ['lowest', 2, 390], ['newest', 2, 550]];
  const ws = spec.map(([s, n, y]) => word(160 + s.length * 40, y, [...s], { unit: 80, h: 90, size: 44 }));
  const times = spec.map(([, n, y]) => big(720, y, `× ${n}`, { size: 46, color: DMA[0] }));
  say('来看一个小例子。low 出现 3 次，lowest 和 newest 各 2 次。', { 'low': () => { ws[0].show(); times[0].show(); }, 'lowest': () => { ws[1].show(); times[1].show(); }, 'newest': () => { ws[2].show(); times[2].show(); } });
  const tb = table(960, 210, [250, 420, 150], [['相邻两个', '怎么来的', '次数'], ['l o', '3 + 2', '5'], ['o w', '3 + 2', '5'], ['w e', '2 + 2', '4'], ['e s', '2 + 2', '4'], ['s t', '2 + 2', '4'], ['n e', '2', '2'], ['e w', '2', '2']], { size: 34, h: 66, mono: [0, 1] });
  say('现在数一数：每一对挨着的字母，一共出现几次。', { '数一数': () => tb.lines[0].show() });
  say('l 和 o 这一对，low 里有 3 次，lowest 里有 2 次，一共 5 次。', { 'l 和': () => { tb.on(1)(); ws[0].mark(0); ws[1].mark(0); }, '3 次': () => times[0].pop(), '2 次': () => times[1].pop(), '5 次': () => tb.mark(1)() });
  say('o 和 w 也是 5 次。后面几对，只有 4 次或 2 次。', { 'o 和': () => tb.on(2)(), '4 次': () => [3, 4, 5].forEach(i => tb.on(i)()), '2 次': () => { tb.on(6)(); tb.on(7)(); } });
  const win = box(440, 750, 600, 120, '第 1 次合并：l + o → lo', SPM, { size: 40, sub: '平手时，先出现的那一对赢' });
  say('两个 5 次打平了，规定是先出现的赢。所以先合并 l 和 o。', {
    '打平': () => { tb.mark(1)(); tb.lines[2].pop(); }, '先出现': () => win.show(), '合并': () => { ws[0].merge(0); ws[1].merge(0); },
  });
});

// ------------------------------------------------------------------ 6
scene('学合并：继续', () => {
  heading('合并完，重新数，再合并', { on: true });
  const spec = [['low', 3, 240], ['lowest', 2, 400], ['newest', 2, 560]];
  const ws = spec.map(([s, n, y]) => word(180 + s.length * 45, y, [...s], { unit: 90, h: 100, size: 46, on: true }));
  spec.forEach(([, n, y]) => big(830, y, `× ${n}`, { size: 46, color: DMA[0], on: true }));
  ws[0].merge(0); ws[1].merge(0);
  const rules = ['第 1 次：l + o → lo（5 次）', '第 2 次：lo + w → low（5 次）', '第 3 次：e + s → es（4 次）', '第 4 次：es + t → est（4 次）']
    .map((s, i) => box(1380, 250 + i * 130, 700, 96, s, i < 1 ? SPM : GOLD, { size: 38 }));
  rules[0].show();
  say('接着再数一次。lo 和 w 有 5 次，合并成 low。', { '5 次': () => { ws[0].mark(0); ws[1].mark(0); }, '合并成': () => { ws[0].merge(0); ws[1].merge(0); rules[1].show(); } });
  say('然后 e 和 s 最多，有 4 次，合并成 es。', { 'e 和': () => { ws[1].mark(1); ws[2].mark(3); }, '合并成': () => { ws[1].merge(1); ws[2].merge(3); rules[2].show(); } });
  say('再下一轮，es 和后面的 t 也是 4 次，变成 est。', { '4 次': () => { ws[1].mark(1); ws[2].mark(3); }, '变成': () => { ws[1].merge(1, GOLD); ws[2].merge(3, GOLD); rules[3].show(); } });
  const res = box(960, 780, 640, 110, 'lowest  →  low | est', MXU, { size: 52, mono: true, solid: true });
  say('看，现在 lowest 只剩两块了：low 和 est。', { '两块': () => res.show().pop(), 'est': () => { ws[1].tiles[0].e.pop(); ws[1].tiles[1].e.pop(0.3); } });
  const wow = label(960, 880, '没有人教它英文，它自己发现了词根和最高级的词尾', { size: 38, color: SPM[0] });
  say('没人教它英文，它却自己找到了有意义的部分。', { '没人': () => wow.show(), '有意义': () => res.pop() });
});

// ------------------------------------------------------------------ 7
scene('50,000 次合并', () => {
  heading('OpenAI：用大量网页文字，做了 50,000 次', { on: true });
  const file = box(520, 540, 620, 640, '', GRAY, { r: 20 }), title = mono(520, 260, 'gpt2_merges.txt', { size: 32, color: SOFT });
  const list = [['19', 'e + s'], ['45', '␣ + l'], ['67', 'o + w'], ['140', 'es + t'], ['1622', '␣l + ow'], ['8761', '␣low + est']]
    .map(([n, s], i) => [mono(300, 340 + i * 82, `第 ${n} 行`, { size: 32, anchor: 'start', color: DMA[0] }), mono(580, 340 + i * 82, s, { size: 36, anchor: 'start' })]);
  const dots = mono(520, 825, '…… 一共 50,000 行 ……', { size: 32, color: SOFT });
  say('OpenAI 用大量的网页文字，把同样的事做了 50,000 次。', { '网页': () => { file.show(); title.show(); }, '50,000': () => dots.show().pop() });
  say('结果就是一个文本文件，每一行写着一对。行号越小，学得越早。', { '每一行': () => list.forEach((r, i) => showAll(r, i * 0.2)), '行号': () => list.forEach((r, i) => r[0].pop(i * 0.15)) });
  const parts = [['256 个单字节', VPU], ['50,000 个合并', SPM], ['1 个「文章结束」', GOLD]].map(([s, p], i) => box(1360, 300 + i * 130, 620, 96, s, p, { size: 40 }));
  const line = arrow([[1360, 610], [1360, 680]]);
  const sum = number(1360, 780, 0, { size: 90, color: MXU[0] }), suffix = label(1360, 868, '个 token，这个文件就是整个 tokenizer', { size: 34 });
  say('再加上 256 个单字节，和 1 个文章结束符号。', { '256#1': () => { parts[0].show(); parts[1].show(0.4, 0.3); }, '结束': () => parts[2].show() });
  say('一共 50257 个 token。这个文件，就是整个 tokenizer。', { '50257#1': () => { line.to({ p: 1 }); sum.show(0.2).to({ value: 50257 }, 1); }, '整个': () => { suffix.show(); title.pop(); } });
});

// ------------------------------------------------------------------ 8
scene('一步一步合并', () => {
  heading('使用：拿到 " lowest"，照编号从小到大合并', { y: 130, size: 46, on: true });
  const letters = ['␣', 'l', 'o', 'w', 'e', 's', 't'];
  const main = word(720, 260, letters, { unit: 150, h: 110, size: 54 });
  const count = number(1640, 270, 7, { size: 90, color: MXU[0] }), cl = label(1640, 350, '块', { size: 32 });
  say('使用的时候反过来：拿到一个新单词，先拆成单个字节。', { '拆成': () => { main.show(0.15); count.show(); cl.show(); } });
  say('前面的符号代表空格，因为空格属于后面这个单词。', { '空格': () => { paint(main.tiles[0].e, DRAM); main.tiles[0].e.pop(); } });
  let now_ = letters.slice();
  const history = (row, no, i) => {
    now_.splice(i, 2, now_[i] + now_[i + 1]);
    const y = 400 + row * 82;
    let left = 720 - 7 * 150 / 2;
    const cells_ = now_.map((s, k) => { const w = [...s].length * 150, b = box(left + w / 2, y, w - 10, 66, s, k === i ? SPM : GRAY, { size: 34, mono: true, r: 8 }); left += w; return b; });
    showAll(cells_, 0.04);
    mono(1330, y, `第 ${no} 号`, { size: 36, anchor: 'start', color: DMA[0] }).show(0.3, 0.3);
  };
  const step = (row, no, i) => () => { main.merge(i); history(row, no, i); count.to({ value: 6 - row }, 0.3); };
  say('然后看哪一对在文件里，挑编号最小的那一对。', { '哪一对': () => [0, 1, 2, 3, 4, 5].forEach(i => main.tiles[i].e.pop(i * 0.12)), '最小': () => { main.mark(4); } });
  say('第一步，e 和 s 是第 19 号，最小，合并。', { '合并': step(0, 19, 4) });
  say('第二步，空格和 l，第 45 号。', { '空格': () => main.mark(0), '45#1': step(1, 45, 0) });
  say('第三步，o 和 w，第 67 号。', { 'o 和': () => main.mark(1), '67#1': step(2, 67, 1) });
  say('第四步，es 再接上 t，是第 140 号。', { 'es': () => main.mark(2), '140#1': step(3, 140, 2) });
  say('第五步，带空格的 l，接上 ow，第 1622 号。', { '带空格': () => main.mark(0), '1622#1': step(4, 1622, 0) });
  say('最后第 8761 号，整个单词合成了一个 token。', { '8761#1': step(5, 8761, 0), '一个 token': () => main.tiles[0].e.pop(0.3) });
  const why = box(960, 905, 1260, 76, '编号小 = 学得早 = 更常见，所以要先做', MXU, { size: 38 });
  say('为什么编号小的先做？因为它学得早，也就更常见。', { '学得早': () => why.show(), '常见': () => why.pop() });
});

// ------------------------------------------------------------------ 9
scene('代码：encode_word', () => {
  const c = code(BPE, 'std::vector<int> ids;', 'ids.erase(', 60, 110, { width: 1240, size: 28 });
  c.show();
  const side = [['拆成单个字节', VPU], ['找编号最小的一对', DMA], ['没有了就结束', GRAY], ['两块换成一块', SPM]].map(([s, p], i) => box(1600, 260 + i * 160, 480, 100, s, p, { size: 36 }));
  say('代码很短。先把单词拆成一个个字节。', { '拆成': () => { c.focus('std::vector<int> ids;', 'for (char c : word)'); side[0].show(); } });
  say('然后扫一遍所有相邻的两个，到合并表里查一查。', { '扫一遍': () => c.focus('for (size_t i = 0; i + 1', 'auto it = merges_'), '查一查': () => side[1].show() });
  say('记下编号最小的那一个，以及它的位置。', { '最小': () => { c.focus('if (it != merges_.end()', 'place = i;'); side[1].pop(); } });
  say('一对都查不到，就结束了。', { '查不到': () => { c.focus('if (best < 0) return ids;'); side[2].show(); } });
  say('查到了，就把两块换成一块，回头再扫。', { '换成': () => { c.focus('ids[place] = best;', 'ids.erase('); side[3].show(); }, '再扫': () => c.focus('while (true)') });
});

// ------------------------------------------------------------------ 10
scene('整个句子', () => {
  heading('合并之前，先把句子切成单词', { on: true });
  const ask = mono(960, 240, 'Hello, world!', { size: 56 });
  const hw = tokens(null, 370, ['Hello', ',', '␣world', '!'], { pal: [VPU, GRAY, SPM, GRAY], size: 48, h: 90 });
  const ids = (list, ns) => list.map((b, i) => mono(b.start.x, b.start.y + 80, ns[i], { size: 34, color: DMA[0] }));
  const hi = ids(hw, ['15496', '11', '995', '0']);
  say('真正的句子，要先切成单词，再对每个单词做合并。', { '句子': () => ask.show(), '单词': () => hw.forEach((b, i) => b.show(0.3, i * 0.2)) });
  say('规则有三条。第一，空格属于后面的单词。', { '空格': () => hw[2].pop() });
  say('所以 world 带不带空格，是两个不同的 token。', { '带不带': () => hw[2].pop(), '不同': () => hi[2].show().pop() });
  say('第二，字母、数字和标点分开切。', { '标点': () => { paint(hw[1], GOLD); paint(hw[3], GOLD); hw[1].pop(); hw[3].pop(); showAll(hi, 0.2); } });
  const its = tokens(null, 600, ['It', '\'s', '␣2024', '.'], { pal: [VPU, GOLD, SPM, GRAY], size: 48, h: 90 });
  const ii = ids(its, ['1026', '338', '48609', '13']);
  say('第三，英文缩写里的撇号和 s，要单独切出来。', { '缩写里': () => its.forEach((b, i) => b.show(0.3, i * 0.15)), '单独': () => { its[1].pop(); showAll(ii, 0.15); } });
  [ask, ...hw, ...hi, ...its, ...ii].forEach(e => e.hide());
  const w1 = label(960, 250, 'unbelievable', { size: 40, mono: true });
  const u = tokens(null, 340, ['un', 'bel', 'iev', 'able'], { pal: [SPM, VPU, GOLD, MXU], size: 48, h: 90 });
  const ui = ids(u, ['403', '6667', '11203', '540']);
  say('少见一点的词，比如 unbelievable，切成了 4 块。', { '比如': () => w1.show(), '4 块': () => { u.forEach((b, i) => b.show(0.3, i * 0.2)); showAll(ui, 0.2); } });
  const w2 = label(960, 580, '␣antidisestablishmentarianism', { size: 40, mono: true });
  const a = tokens(null, 670, ['␣ant', 'idis', 'establishment', 'arian', 'ism'], { pal: [SPM, VPU, GOLD, MXU, DMA], size: 44, h: 90 });
  const ai = ids(a, ['1885', '29207', '44390', '3699', '1042']);
  say('就连超长的怪词，也能切成 5 块，其中 establishment 是整块。', { '超长': () => w2.show(), '5 块': () => { a.forEach((b, i) => b.show(0.3, i * 0.2)); showAll(ai, 0.2); }, 'establishment': () => a[2].pop() });
  const any = box(960, 870, 900, 90, '任何文字都切得出来：最差就是一个字节一块', SPM, { size: 36 });
  say('不管多怪的词都切得出来，这就是 BPE 的好处。', { '切得出来': () => any.show() });
});

// ------------------------------------------------------------------ 11
scene('中文呢？', () => {
  const h1 = heading('GPT-2 眼里的「你好」', { on: true });
  const hz = ['你', '好'].map((s, i) => box(600 + i * 720, 260, 390, 110, s, GOLD, { size: 70 }));
  const bytes = word(960, 430, ['e4', 'bd', 'a0', 'e5', 'a5', 'bd'], { unit: 240, h: 100, size: 46, pal: GRAY });
  say('那中文呢？在 UTF-8 里，你好这两个字，占 6 个字节。', { '你好': () => hz.forEach(b => b.show()), '6 个': () => bytes.show(0.15) });
  const tk = [['19526', 0], ['254', 1], ['25001', 2], ['121', 3]].map(([s, i]) => mono([480, 840, 1200, 1560][i], 540, s, { size: 36, color: DMA[0] }));
  const ring = hollow(box(600, 430, 730, 130, '', RED, { sw: 6 }));
  say('GPT-2 只合并出 4 个 token，连一个完整的字都不到。', { '4 个': () => { bytes.merge(0, VPU); bytes.merge(2, VPU, 0.2); tk.forEach((t, i) => t.show(0.3, 0.6 + i * 0.15)); }, '完整': () => { ring.show(); hz[0].pop(); } });
  const why = big(960, 690, '训练文字几乎都是英文', { size: 48 });
  const why2 = label(960, 780, '中文的字节很少一起出现，没有机会合并', { size: 38 });
  say('原因很简单：它的训练文字几乎都是英文。', { '英文': () => why.show().pop() });
  say('中文字节很少挨在一起，没机会合并，这也是它不会中文的原因之一。', { '中文': () => why2.show(), '不会': () => hz.forEach(b => paint(b, RED)) });
  const h2 = heading('怎么知道写对了？和 Hugging Face 逐个对比', { y: 300, color: INK });
  const t = table(410, 390, [600, 500], [['测试文字', '结果'], ['莎士比亚全集', '338,025 个 token 全部相同'], ['维基百科', '295,877 个 token 全部相同'], ['中文、日文、表情、奇怪的空格', '全部相同']], { size: 36, h: 90 });
  say('怎么知道写对了？拿 Hugging Face 的实现当标准答案。', { '怎么知道': () => { [...hz, why, why2, ring, h1, ...tk].forEach(e => e.hide()); bytes.hide(); h2.show(); }, '标准答案': () => t.lines[0].show() });
  say('60 多万个 token，加上中文、日文和表情，全部相同。', { '60#1': () => { t.on(1)(); t.lines[2].show(0.5, 0.4); }, '中文': () => t.on(3)(), '全部': () => t.mark(3)() });
});

// ------------------------------------------------------------------ 12
scene('先用浮点执行', () => {
  heading('别急着上芯片：先确认模型是对的', { on: true });
  const a = box(330, 340, 400, 130, 'GPT-2 的权重', DRAM, { size: 40 });
  const b = box(960, 340, 460, 130, '第 03 章的解释器', VPU, { size: 40, sub: 'float32 + KV cache' });
  const c = box(1590, 340, 400, 130, '50,257 个分数', GOLD, { size: 40 });
  const l1 = arrow([[535, 340], [725, 340]]), l2 = arrow([[1195, 340], [1385, 340]]);
  say('先不上芯片。用第 03 章的解释器，加上 KV cache，做浮点计算。', { '解释器': () => { a.show(); l1.to({ p: 1 }); b.show(); }, '浮点': () => { l2.to({ p: 1 }); c.show(); } });
  const h = big(960, 500, '但是一个 token 要 1.6 亿次乘加', { color: RED[0] });
  say('可是一个 token 要 1.6 亿次乘加，原来的解释器太慢了。', { '1.6': () => h.show().pop(), '太慢': () => paint(b, RED) });
  const sl = label(330, 620, 'SIMD', { size: 44, weight: 700, color: SPM[0] });
  const sums = Array.from({ length: 8 }, (_, i) => box(600 + i * 130, 620, 110, 70, '+', SPM, { size: 40 }));
  say('改两个地方。第一，SIMD：让 CPU 一条指令算好几个数。', { 'SIMD': () => { sl.show(); paint(b, VPU); }, '好几个': () => sums.forEach(s => s.show()) });
  say('代码里写成 8 个总和一起累加，C++ 编译器就能帮忙了。', { '8 个': () => sums.forEach((s, i) => s.pop(i * 0.08)), '帮忙': () => sums.forEach(s => s.to({ fill: SPM[0], ink: '#FFFFFF' })) });
  const tl = label(330, 760, '多线程', { size: 40, weight: 700, color: MXU[0] });
  const cores = Array.from({ length: 4 }, (_, i) => box(715 + i * 260, 760, 240, 90, `核心 ${i}`, MXU, { size: 36 }));
  say('第二，多线程：每个核心算一份输出，写在不同的地方。', { '多线程': () => tl.show(), '每个核心': () => cores.forEach((s, i) => s.show(0.3, i * 0.2)) });
  say('所以不管开几个线程，结果都一模一样。', { '一模一样': () => cores.forEach(s => s.pop()) });
});

// ------------------------------------------------------------------ 13
scene('真正的 GPT-2 开口了', () => {
  const h1 = heading('提示：The capital of France is', { y: 140, on: true });
  const cand = [['" the"', -100.25], ['" now"', -100.82], ['" a"', -100.86]].map(([s, v], i) => [mono(600, 270 + i * 90, s, { anchor: 'end', size: 44 }), box(640 + (500 - i * 90) / 2, 270 + i * 90, 500 - i * 90, 60, '', i ? GRAY : SPM, { solid: true, r: 8 }), mono(1220, 270 + i * 90, v.toFixed(2), { anchor: 'start', size: 40 })]);
  say('来问它：法国的首都是什么？分数最高的下一个词是 the，接得很顺。', { '分数': () => cand.forEach((r, i) => showAll(r, i * 0.2)), 'the': () => cand[0].forEach(e => e.pop()) });
  const note = label(960, 560, '然后每次按分数抽一个词（top-k 40），接上去，再猜', { size: 36 });
  say('然后和第 15 章一样，抽一个词接上去，再猜下一个。', { '抽一个': () => note.show() });
  cand.flat().forEach(e => e.hide()); note.hide();
  const pieces = ['The capital of France is a sprawling metropolis,', 'with a metropolitan area of more than 2 million people,', 'with large-scale cities such as Paris, Lyon and Marseille.', 'It was the birthplace of the French Enlightenment, where'];
  const panel = box(960, 500, 1600, 480, '', GRAY, { r: 24 });
  const rows = pieces.map((s, i) => mono(960, 345 + i * 100, s, { size: 40 }));
  say('下面是真实输出。它说，法国的首都是一座不断扩张的大都市。', { '真实': () => panel.show(), '首都': () => rows[0].show(0.6), '大都市': () => rows[0].pop() });
  say('都会区人口超过 200 万。', { '200#1': () => rows[1].show(0.8) });
  say('还提到了巴黎、里昂和马赛，都在法国。', { '巴黎': () => rows[2].show(0.8) });
  say('最后说它是法国启蒙运动的诞生地。语法完全通顺！', { '启蒙': () => rows[3].show(0.8), '通顺': () => paint(panel, SPM) });
  const no = box(960, 830, 1300, 96, '但没有直接回答 Paris：它只学过「接下一个词」', RED, { size: 38 });
  say('可是内容靠不住：它没直接回答 Paris，还把首都写得像一个国家。', { '靠不住': () => paint(panel, GRAY), 'Paris': () => no.show(), '国家': () => rows[2].pop() });
  say('这是 GPT-2 本身的能力。它只学过接话，没学过回答问题。', { '接话': () => no.pop() });
  const h2 = heading('会不会只是碰巧？和 PyTorch 逐个比分数', { y: 300, color: INK });
  const n1 = big(960, 440, '200 个 token × 每个 50,257 个分数', { size: 56 });
  const d = big(960, 600, '最大差距 0.001', { size: 90, color: SPM[0] });
  const scale = label(960, 710, '分数本身可以大到 −268；每个位置第一名也都一样', { size: 38 });
  say('怎么证明没算错？拿 200 个 token 的全部分数，和 PyTorch 比。', { '怎么证明': () => { [panel, no, h1, ...rows].forEach(e => e.hide()); h2.show(); }, '200#1': () => n1.show() });
  say('最大只差 0.001，每个位置的第一名也完全相同。', { '0.001': () => d.show().pop(), '第一名': () => scale.show() });
});

// ------------------------------------------------------------------ 14
scene('换一颗大一号的芯片', () => {
  const h1 = heading('原来的芯片是给小 CNN 设计的', { on: true });
  const ffn = box(960, 260, 760, 90, 'GPT-2 一个 FFN 的权重：2.4 MB', RED, { size: 38 });
  const spm = box(960, 380, 200, 70, 'SPM 32 KB', SPM, { size: 30 });
  say('光是一个 FFN 的权重就有 2.4 MB，32 KB 的 SPM 太辛苦了。', { '2.4': () => ffn.show(), '32#1': () => spm.show(), '辛苦': () => paint(spm, RED) });
  ffn.hide(); spm.hide();
  const t = table(330, 220, [520, 370, 370], [['HwConfig 里的数字', '原来', '现在'], ['MXU 行数 mxu_rows', '16', '64'], ['MXU 列数 mxu_cols', '16', '64'], ['VPU 通道 vpu_lanes', '16', '64'], ['SPM spm_bytes', '32 KB', '1 MB'], ['每周期 DRAM 字节', '8', '64']], { size: 36, h: 84 });
  say('解决办法是换芯片，改这几个数字就行。', { '换芯片': () => h1.to({ str: '换一颗大一号的芯片' }, 0.01), '改': () => t.lines[0].show() });
  say('矩阵单元从 16 乘 16 变成 64 乘 64，乘加能力是 16 倍。', { '16 乘': () => { t.on(1)(); t.on(2)(); t.mark(1)(); }, '16 倍': () => t.mark(2)() });
  say('向量单元从 16 个通道变成 64 个。', { '64#1': () => { t.on(3)(); t.mark(3)(); } });
  say('SPM 从 32 KB 变成 1 MB，DRAM 每周期从 8 字节变成 64 字节。', { '1 MB': () => { t.on(4)(); t.mark(4)(); }, '64 字节': () => { t.on(5)(); t.mark(5)(); } });
  t.hide();
  const c = code(DIR + 'gpt2.h', 'inline HwConfig large_chip()', '^}', 380, 230, { width: 1160, size: 32 });
  say('代码里，一共只改了五个数字。', { '五个': () => { c.show(); c.focus('hw.mxu_rows', 'hw.dram_bytes'); } });
  const keep = box(960, 840, 1320, 96, '切块、调度、成本估计：全部自动配合新芯片', SPM, { size: 38 });
  say('从第 06 章起，硬件参数就集中放着，编译器从没写死过大小。', { '集中': () => c.focus('HwConfig hw;'), '写死': () => keep.show() });
  say('真实世界里，芯片一两年换一代，没人想每次重写编译器。', { '换一代': () => keep.pop() });
});

// ------------------------------------------------------------------ 15
scene('编译结果', () => {
  const t = term('== 5.', 'DRAM:', 100, 1500);
  t.show();
  say('用这颗芯片编译 GPT-2，得到两份程序。', { '两份': () => t.reveal('== 5.', '64x64') });
  say('prefill 一次读 64 个 token，有 16604 条指令。', { 'prefill': () => { t.reveal('prefill'); t.focus('prefill'); }, '16604#1': () => t.focus('prefill') });
  say('decode 每次生成 1 个，有 3753 条。', { 'decode': () => { t.reveal('decode'); t.focus('decode'); } });
  const a = box(400, 640, 420, 130, '498 MB', DRAM, { size: 52, sub: 'float32 权重' }), b = box(1040, 640, 260, 130, '126 MB', SPM, { size: 46, sub: 'int8 常数' });
  const ar = arrow([[625, 640], [895, 640]]);
  const mid = box(1550, 640, 420, 130, '0.4 MB', GOLD, { size: 52, sub: '中间结果' });
  say('498 MB 的浮点权重，变成了 126 MB 的 int8。', { '498#1': () => { t.reveal('DRAM:'); t.focus('DRAM:'); a.show(); }, '126#1': () => { ar.to({ p: 1 }); b.show(0.4, 0.4); } });
  const layers = Array.from({ length: 12 }, (_, i) => box(325 + i * 116, 850, 100, 70, `层 ${i}`, MXU, { size: 30 }));
  const hl = hollow(box(325, 850, 112, 84, '', GOLD, { sw: 7 }));
  say('中间结果只要 0.4 MB，因为 12 层轮流用同一块内存。', { '0.4': () => mid.show(), '12#1': () => layers.forEach((l, i) => l.show(0.2, i * 0.04)), '轮流': () => { hl.show(0.2); for (let i = 1; i < 12; i++) hl.to({ x: 325 + i * 116 }, 0.12, i * 0.14); } });
});

// ------------------------------------------------------------------ 16
scene('编译器太慢了', () => {
  heading('第一次编译 prefill：15.3 秒', { on: true, color: RED[0] });
  const boxes = Array.from({ length: 12 }, (_, i) => box(300 + i * 120, 440, 90, 70, '', MXU, { solid: true, r: 8 }));
  const arcs = boxes.slice(0, 11).map((_, i) => { const x0 = 300 + i * 120, h = 180 + i * 6; return arrow([[1620 - 8, 402], [1620 - 8, h + 30], [x0, h + 30], [x0, 400]], { color: RED[0], width: 3, head: 14 }); });
  say('CNN 只有几百条指令，怎么写都很快。', { 'CNN': () => boxes.slice(0, 4).forEach((b, i) => b.show(0.3, i * 0.1)) });
  say('现在有 16604 条，平方级的算法就撑不住了。', { '16604#1': () => boxes.forEach((b, i) => b.show(0.2, i * 0.05)), '平方级': () => label(960, 520, '每一条指令（示意图只画 12 条）', { size: 28 }).show() });
  say('什么叫平方级？比如每两条指令都要比较一次。', { '每两条': () => arcs.slice().reverse().forEach((a, i) => a.to({ p: 1 }, 0.3, i * 0.12)) });
  const f = mono(960, 640, '16,604 × 16,603 ÷ 2  =', { size: 50 });
  const n = number(960, 750, 0, { size: 90, color: RED[0] });
  say('16604 条两两比较，大约要 1.4 亿次。', { '16604#1': () => f.show(), '1.4': () => n.show(0.2).to({ value: 137838106 }, 0.7) });
  const ten = box(960, 865, 1100, 84, '指令变 10 倍，时间变 100 倍', RED, { size: 40 });
  say('指令变成 10 倍，时间就变成 100 倍。像全班每个人都要握一次手。', { '100 倍': () => ten.show().pop(), '握': () => arcs.forEach(a => a.to({ p: 0 }, 0.01).to({ p: 1 }, 0.8, 0.1)) });

  clearScene();
  heading('先量一量：时间花在哪？').show();
  const rows = [['切块搜索', 7.0], ['指令调度（含依赖分析）', 6.5], ['其他', 1.8]];
  const bars = rows.map(([s, v], i) => bar(620, 320 + i * 150, 1000, v, 7, i < 2 ? RED : GRAY, { h: 80, unit: ' 秒', size: 40, label: s, inside: 2000 }));
  say('动手之前先量测，不然很容易改到不重要的地方。', { '量测': () => label(960, 220, '15.3 秒，拆开来看', { size: 36 }).show() });
  say('量出来，切块搜索花了 7 秒。', { '切块': () => bars[0].grow() });
  say('指令调度花了 6.5 秒，其他加起来才 1.8 秒。', { '调度': () => bars[1].grow(), '其他': () => bars[2].grow() });
  const fix = ['一样的层只搜一次', '明显不行的不细算', '只记最近的依赖'].map((s, i) => box(400 + i * 560, 820, 500, 110, s, SPM, { size: 38 }));
  say('目标很清楚了。下面是三个办法。', { '三个': () => fix.forEach((f, i) => f.show(0.3, i * 0.25)) });
});

// ------------------------------------------------------------------ 17
scene('办法一：记忆化', () => {
  heading('办法一：一样的层，只搜索一次', { on: true });
  const layers = Array.from({ length: 12 }, (_, i) => box(215 + i * 135, 280, 115, 100, `层 ${i}`, MXU, { size: 32 }));
  const eyes = layers.map((_, i) => label(215 + i * 135, 370, '搜索', { size: 28, color: RED[0] }));
  say('GPT-2 的 12 层，形状完全一样。', { '12#1': () => layers.forEach((l, i) => l.show(0.2, i * 0.06)) });
  say('可是原来每一层都重新搜索最好的切法，白做了 12 次。', { '每一层': () => eyes.forEach((e, i) => e.show(0.2, i * 0.12)), '12#1': () => eyes.forEach(e => e.pop()) });
  eyes.slice(1).forEach(e => e.hide());
  const note = box(960, 500, 900, 100, '笔记本：形状字符串 → 切法', GOLD, { size: 40 });
  say('现在把一组运算的所有形状，串成一个字符串。', { '串成': () => { note.show(); arrow([[215, 390], [215, 500], [500, 500]], { color: GOLD[0] }).to({ p: 1 }, 0.8); } });
  say('第 0 层搜一次，把答案记下来。', { '记下来': () => note.pop() });
  say('后面的层查到同样的字符串，直接抄答案。', { '直接抄': () => layers.slice(1).forEach((l, i) => { l.to({ fill: SPM[1], stroke: SPM[0] }, 0.3, i * 0.08); eyes[i + 1].to({ str: '查表', color: SPM[0] }, 0.01).show(0.3, i * 0.08); }) });
  const c = code('steps/ch14_compiler/compiler.cpp', 'std::map<std::string, TilingPlan> known;', 'continue;', 60, 575, { width: 1800, size: 26 });
  say('代码就是一个 map：找到了就照用，跳过搜索。', { 'map': () => { c.show(); c.focus('known;'); }, '照用': () => c.focus('if (same != known.end())', 'continue;') });
  say('这叫记忆化，和 KV cache 是同一个想法。', { '记忆化': () => note.to({ label: '记忆化 memoization' }, 0.01).pop(), 'KV': () => note.to({ label: '记忆化：和 KV cache 同一个想法' }, 0.01).pop() });
});

// ------------------------------------------------------------------ 18
scene('办法二：剪枝', () => {
  heading('办法二：明显不行的，不用细算', { on: true });
  const cand = Array.from({ length: 60 }, (_, i) => box(345 + (i % 20) * 65, 240 + Math.floor(i / 20) * 60, 52, 46, '', GRAY, { r: 6, sw: 2 }));
  say('输出层有 50257 个特征，光是一次算几个，就有几百种切法。', { '50257#1': () => cand.forEach((c, i) => c.show(0.15, i * 0.02)), '几百种': () => cand.forEach((c, i) => c.pop(i * 0.01)) });
  const c = code('steps/ch09_tiling/tiling.cpp', 'if (int64_t{h} * full.w * c + weights', 'if (found && transfers', 120, 440, { width: 1680, size: 28 });
  say('很多切法，不用细算就知道不行。', { '不用细算': () => c.show() });
  say('第一种：一块的输出，加上它的权重，比 SPM 还大，放不下。', { '第一种': () => c.focus('if (int64_t{h}'), '放不下': () => cand.forEach((b, i) => { if (i % 20 > 12) paint(b, RED); }) });
  say('第二种：权重和结果反正要全部搬一次。', { '全部搬': () => c.focus('if (found && transfers') });
  say('再加上每一块至少启动一次 DMA。这是时间的下限。', { 'DMA': () => c.focus('int64_t tiles', 'if (found && transfers'), '下限': () => label(960, 800, '下限 = 必须的搬运时间 + 块数 × DMA 启动时间', { size: 38, color: INK }).show() });
  say('下限都不比目前最好的方案小，它就不可能赢，直接跳过。', { '不可能赢': () => cand.forEach((b, i) => { if (i % 20 <= 12 && i % 7 !== 3) b.to({ o: 0.2 }, 0.4); }), '跳过': () => cand.forEach((b, i) => { if (i % 20 > 12) b.to({ o: 0.2 }, 0.4); }) });
  const name = box(960, 890, 1200, 84, '剪枝 pruning：答案不变，只是不浪费时间', SPM, { size: 38 });
  say('这叫剪枝。答案不会变，只是不浪费时间。', { '剪枝': () => name.show().pop() });
});

// ------------------------------------------------------------------ 19
scene('办法三：只记最近的依赖', () => {
  heading('办法三：D 需要等 A 吗？', { on: true });
  const xs = [330, 750, 1170, 1590], spec = [['A', '写', DMA], ['B', '读', MXU], ['C', '写', DMA], ['D', '读', MXU]];
  const t = spec.map(([n, a, p], i) => box(xs[i], 440, 270, 160, n, p, { size: 56, sub: a }));
  const link = i => arrow([[xs[i] + 135, 440], [xs[i + 1] - 135, 440]], { color: SPM[0], width: 8, head: 26 });
  const l = [link(0), link(1), link(2)];
  say('依赖就是谁要等谁。这里四条指令，用同一块内存。', { '四条': () => t.forEach((b, i) => b.show(0.3, i * 0.25)) });
  say('A 写，B 读，C 写，D 读。', { 'A 写': () => t[0].pop(), 'B 读': () => t[1].pop(), 'C 写': () => t[2].pop(), 'D 读': () => t[3].pop() });
  const ac = arrow([[330, 360], [330, 290], [1150, 290], [1150, 368]], { color: RED[0], dash: '12 9' });
  const ad = arrow([[310, 360], [310, 220], [1590, 220], [1590, 368]], { color: RED[0], dash: '12 9' });
  say('原来的做法，D 会记下：我要等 A，也要等 C。', { '等 A': () => ad.to({ p: 1 }, 0.9), '等 C': () => l[2].to({ p: 1 }) });
  say('可是 C 已经要等 A 了。所以 D 只记 C 就够了。', { '已经要等': () => { l[0].to({ p: 1 }, 0.4); l[1].to({ p: 1 }, 0.4, 0.4); ac.to({ p: 1 }); }, '只记': () => { ad.hide(); ac.hide(); t[2].pop(); } });
  say('像排队：你只要盯着前面那个人，不用盯着整队。', { '前面': () => l.forEach((a, i) => t[i + 1].pop(i * 0.3)) });
  [...t, ...l].forEach(e => e.hide());
  const bl = [0, 1, 2, 3, 4, 5].map(i => box(360 + i * 240, 360, 220, 100, `块 ${i}`, SPM, { size: 36 }));
  const who = bl.map((b, i) => box(360 + i * 240, 490, 220, 80, ['A', 'B'].join('  '), GRAY, { size: 36, mono: true }));
  say('做法是把内存分成小块，每一块只记最近用过它的指令。', { '小块': () => bl.forEach((b, i) => b.show(0.3, i * 0.1)), '最近': () => who.forEach((b, i) => b.show(0.3, i * 0.1)) });
  say('有人把整块重写一次，更早的记录就全部丢掉。', { '重写': () => who.forEach(b => b.to({ fill: RED[1], stroke: RED[0] })), '全部': () => who.forEach((b, i) => b.to({ label: 'C', fill: DMA[1], stroke: DMA[0] }, 0.3, i * 0.08)) });
  const c = code(DIR + 'nearest_dependencies.cpp', 'int64_t first = std::max(', 'users.push_back(', 60, 590, { width: 1800, size: 24, lead: 1.4 });
  say('大部分的块，永远只有几笔记录，要看的东西就很少。', { '大部分': () => c.show(), '很少': () => c.focus('users.erase') });
});

// ------------------------------------------------------------------ 20
scene('结果：快 14 倍', () => {
  heading('调度器也改了，再看编译时间', { on: true });
  const list = box(960, 250, 1300, 90, '列表调度：原来每排一条看全部指令，现在只看「准备好的清单」', GOLD, { size: 34 });
  say('调度器也有同样的毛病：每排一条，就把全部指令看一遍。', { '每排': () => list.show() });
  say('改成维护一份准备好的清单，每次只看那几条。', { '清单': () => list.pop() });
  const data = [['切块搜索', 7.0, 0.2], ['调度与依赖', 6.5, 0.1], ['全部', 15.3, 1.1]];
  const pairs = data.map(([s, a, b], i) => {
    const y = 390 + i * 160;
    return { l: label(420, y + 30, s, { anchor: 'end', size: 40, color: INK }), a: bar(460, y, 1200, a, 15.3, RED, { h: 56, unit: ' 秒', size: 34, inside: 2000 }), b: bar(460, y + 62, 1200, b, 15.3, SPM, { h: 56, unit: ' 秒', size: 34, inside: 2000 }) };
  });
  const row = i => () => { pairs[i].l.show(); pairs[i].a.grow(0.6); pairs[i].b.grow(0.6); };
  say('切块搜索，从 7 秒降到 0.2 秒。', { '切块': row(0) });
  say('调度，从 6.5 秒降到 0.1 秒。', { '调度': row(1) });
  say('全部加起来，从 15.3 秒降到 1.1 秒，快了 14 倍。', { '全部': row(2) });
  const same = box(960, 900, 1400, 80, '程序完全相同：16,604 条指令，2,562,080 个周期', SPM, { size: 36 });
  say('最重要的是：产生的程序和以前一模一样。', { '一模一样': () => same.show().pop() });
  say('让编译器变快，绝对不能让它变笨。旧算法还留着，用来对答案。', { '变笨': () => same.pop(), '对答案': () => { list.hide(0.3); heading('旧的 build_dependencies 留给测试：用随机程序对比', { y: 250, size: 40, color: INK }).show(0.4, 0.3); } });
});

// ------------------------------------------------------------------ 21
scene('上芯片，然后……', () => {
  const t = term('== 6.', 'bit-exact', 110, 1700, { size: 34 });
  say('一切就绪。量化成 int8，在芯片上写字。', { 'int8': () => { t.show(); t.reveal('== 6.'); } });
  say('结果是这样的。', { '这样': () => t.reveal('The capital') });
  const junk = big(960, 500, '完全是乱码', { size: 90, color: RED[0] });
  say('完全是乱码！', { '乱码': () => { junk.show().pop(); t.focus('The capital'); } });
  say('先别怪编译器。看下一行：和 int8 解释器逐位一致，5 个位置全对。', { '下一行': () => { t.reveal('bit-exact'); t.focus('bit-exact'); }, '全对': () => junk.hide() });
  const a = box(420, 600, 440, 140, 'float32 的图', SPM, { size: 40, sub: '英文通顺' });
  const b = box(960, 600, 440, 140, 'int8 的图', RED, { size: 40, sub: '量化之后就坏了' });
  const c = box(1500, 600, 440, 140, '芯片上的程序', MXU, { size: 40, sub: '忠实地执行' });
  const l1 = arrow([[645, 600], [735, 600]]), l2 = arrow([[1185, 600], [1275, 600]]);
  say('意思是，程序忠实地执行了 int8 的图。问题出在图本身。', { '忠实': () => { c.show(); b.show(); l2.to({ p: 1 }); }, '图本身': () => { a.show(); l1.to({ p: 1 }); b.pop(); } });
  const q = box(960, 820, 1400, 96, 'mini GPT 量化后 loss 只增加 0.002，GPT-2 哪里不同？', GOLD, { size: 38 });
  say('同样的量化方法，mini GPT 的 loss 只增加 0.002。', { '0.002': () => q.show() });
  say('GPT-2 到底哪里不同？这就是下一章的主题。', { '不同': () => q.pop() });
});

// ------------------------------------------------------------------ 22
mistakesScene('最后看几个容易踩的坑。', [
  ['忘了把矩阵转置', 'GPT-2 存成 [输入, 输出]，768×768 的方阵不会报错，只会算错', '第一，GPT-2 的矩阵要转置。方阵忘了转，不报错，只会悄悄算错。', '不报错'],
  ['提示的最后多一个空格', '空格属于下一个单词，不要自己先加', '第二，提示最后别加空格，空格属于下一个单词。', '属于'],
  ['直接打开来路不明的 pickle', '可能执行恶意代码：用 safetensors，或限制类型', '第三，别直接打开来路不明的 pickle 文件。', 'pickle'],
  ['没有量测就开始优化', '花很多时间，却改到不重要的地方', '第四，没量测就优化，多半改错地方。', '改错'],
]);

// ------------------------------------------------------------------ 23
quizScene(() => {
  heading('如果 newest 出现 6 次，先合并哪一对？', { on: true });
  const ws = ['low', 'lowest', 'newest'].map((s, i) => word(300 + s.length * 45, 290 + i * 160, [...s], { unit: 90, h: 100, size: 46, on: true }));
  const ns = [3, 2, 6].map((n, i) => big(960, 290 + i * 160, `× ${n}`, { size: 46, color: DMA[0] }));
  say('动动脑。如果 newest 不是 2 次，而是 6 次，第一次合并哪一对？', { '6 次': () => { showAll(ns); ns[2].pop(0.5); } });
  return { ws, ns };
}, ({ ws, ns }) => {
  const tb = table(1150, 250, [220, 260, 180], [['相邻两个', '怎么来的', '次数'], ['w e', '2 + 6', '8'], ['e s', '2 + 6', '8'], ['s t', '2 + 6', '8'], ['l o', '3 + 2', '5']], { size: 36, h: 80, mono: [0, 1] });
  say('w 和 e，2 加 6，是 8 次。e 和 s，s 和 t，也都是 8 次。', { 'w 和': () => { tb.lines[0].show(); tb.on(1)(); }, 'e 和': () => tb.on(2)(), 's 和': () => tb.on(3)() });
  say('三对打平，选先出现的。按单词顺序看，lowest 里的 w e 最早。', { '打平': () => tb.on(4)(), 'lowest': () => { tb.mark(1)(); ws[1].mark(2); } });
  const res = box(960, 820, 700, 100, '答案：先合并 w e', SPM, { size: 46, solid: true });
  say('所以答案是，先合并 w 和 e。', { '答案': () => { res.show().pop(); ws[1].merge(2); ws[2].merge(2); } });
});

// ------------------------------------------------------------------ 24
summaryScene([
  ['结构相同：编译器不用改，就能编译大 357 倍的模型', '第一，结构相同，编译器不用改，就能编译大 357 倍的模型。'],
  ['BPE：从字节开始，照编号合并', '第二，BPE 从字节开始，照编号合并，一个文件就是整个切词器。'],
  ['换芯片：只改 HwConfig 里的五个数字', '第三，硬件参数放在一处，换芯片只改五个数字。'],
  ['先量测：记忆化、剪枝、最近依赖，快 14 倍', '第四，先量测再优化，编译快了 14 倍，程序不变。'],
  ['浮点版写出通顺英文，直接量化却是乱码', '第五，浮点版写得通顺，可是直接量化，就成了乱码。'],
], ['下一章：LLM 量化', '下一章，我们来解决乱码：大语言模型的量化。']);
