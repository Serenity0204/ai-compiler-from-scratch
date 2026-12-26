// Chapter 19: a complete mini GPT, compiled into one program.
// uses: ./build/ch19_mini_gpt, steps/ch19_mini_gpt/images/ch19_overview.svg, steps/ch19_mini_gpt/views.cpp, steps/ch05_quantize/quantize.cpp, steps/ch19_mini_gpt/move_value_bias.cpp, steps/ch19_mini_gpt/text_generator.cpp
'use strict';
window.CHAPTER = 'TinyNPU · 第 19 章 完整的 mini GPT';

const OUT = './build/ch19_mini_gpt', VIEWS = 'steps/ch19_mini_gpt/views.cpp', QUANT = 'steps/ch05_quantize/quantize.cpp';
const BIAS = 'steps/ch19_mini_gpt/move_value_bias.cpp', GEN = 'steps/ch19_mini_gpt/text_generator.cpp';
const FIG = 'steps/ch19_mini_gpt/images/ch19_overview.svg';
const HC = [VPU, SPM, GOLD, MXU];  // one color per head
const label = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 32, color: SOFT }, o));
const big = (x, y, s, o = {}) => text(x, y, s, Object.assign({ size: 42, weight: 700 }, o));
const hide = (...l) => hideAll(l.flat(3));
const fly = (str, from, to, pal, delay = 0, o = {}) => {
  const b = box(from[0], from[1], o.w || 80, o.h || 60, str, pal, { size: o.size || 30, r: 8 });
  b.to({ o: 1 }, 0.1, delay).to({ x: to[0], y: to[1] }, 0.7, delay + 0.05).to({ o: 0 }, 0.15, delay + 0.75);
  return b;
};
const frame = (x, y, w, h, pal = DMA) => { const b = box(x, y, w, h, '', pal, { sw: 7 }); b.node.firstChild.setAttribute('fill-opacity', 0); return b; };

// The text that the compiled model really wrote, taken from the demo's output, typed letter by letter.
const written = () => files[OUT].split('== 7. The compiled model writes ==\n')[1].split('\n\n  200 characters')[0];
function typewriter(x, y, { size = 38, lead = 60, width = 1200 } = {}) {
  const rows = written().split('\n');
  const panel = box(x + width / 2 - 40, y + (rows.length - 1) * lead / 2, width, rows.length * lead + 50, '', ['#1E293B', '#1E293B']);
  const els = rows.map((r, i) => { const t = text(x, y + i * lead + size * 0.35, '', { size, anchor: 'start', mono: true, color: i === 0 ? '#FBBF24' : '#E2E8F0' }); t.node.setAttribute('xml:space', 'preserve'); t.show(0.01); return t; });
  const total = rows.reduce((n, r) => n + r.length, 0);
  let done = 0;
  return {
    panel, total,
    // Types up to character `upto` in `duration` seconds.
    type: (upto, duration) => {
      const n = Math.min(upto, total) - done;
      let before = 0, k = 0;
      rows.forEach((r, i) => {
        for (let c = 1; c <= r.length; c++) if (before + c > done && before + c <= done + n) els[i].to({ str: r.slice(0, c) }, 0.001, duration * k++ / n);
        before += r.length;
      });
      done += n;
    },
    hide: () => { panel.hide(); hideAll(els); },
  };
}

// ------------------------------------------------------------------ 1
scene('开场', () => {
  const t = text(960, 400, '完整的 mini GPT', { size: 116, weight: 700, on: true });
  const s = text(960, 540, '一个编译好的程序，一个字一个字写剧本', { size: 46, color: SOFT, on: true });
  say('大家好。这是第 19 章，零件终于全部凑齐了。');
  t.hide(); s.hide();
  const w = typewriter(410, 230, { width: 1180 });
  w.panel.show();
  const cap = big(960, 790, '上面是它真的写出来的字', { color: MXU[0] });
  say('先看结果。给它一个开头：ROMEO 冒号，它就接着往下写。', { '开头': () => w.type(7, 0.6), '接着': () => w.type(70, 2.6) });
  say('句子意思不太通，可是看上去很像莎士比亚的剧本。', { '句子': () => w.type(140, 2.4), '剧本': () => cap.show() });
  say('这些字，是我们自己的编译器，在我们自己的芯片上，只用 int8 算出来的。', { '这些字': () => w.type(w.total, 2.5), 'int8': () => cap.to({ str: '自己的编译器 · 自己的芯片 · 只用 int8', color: SPM[0] }, 0.2).pop() });
  const prob = [box(560, 885, 660, 90, '多头：切开再接起来', RED, { size: 38 }), box(1360, 885, 660, 90, 'V 有 bias：转置消不掉', RED, { size: 38 })];
  cap.hide();
  say('路上还有两个难题：多头要搬数据，V 又带着 bias。', { '多头': () => prob[0].show(), 'bias': () => prob[1].show() });
  say('答案很有意思：这两件事，都可以不用真的做。', { '不用': () => prob.forEach((b, i) => { b.to({ fill: SPM[1], stroke: SPM[0] }, 0.3, i * 0.2).pop(i * 0.2); }) });
});

// ------------------------------------------------------------------ 2
scene('要编译的模型', () => {
  const hd = heading('mini GPT 和 GPT-2 small', { on: true });
  const t = table(330, 225, [520, 360, 380], [['', 'mini GPT', 'GPT-2 small'], ['层数', '3', '12'], ['头数', '4', '12'], ['宽度（每个 token 几个数字）', '96', '768'], ['最多看几个 token', '64', '1,024'], ['词汇', '65 个字符', '50,257 个 token'], ['参数', '348,096', '124,439,808']], { size: 36, h: 80, align: ['', 'end', 'end'] });
  t.lines[0].show();
  say('我们要编译的模型，结构和 GPT-2 完全一样，只是小很多。', { '结构': () => t.lines[0].pop() });
  say('3 层，每层 4 个头，每个 token 用 96 个数字表示。', { '3 层': () => { t.lines[1].show(); t.mark(1)(); }, '4 个头': () => { t.lines[2].show(); t.mark(2)(); }, '96#1': () => { t.lines[3].show(); t.mark(3)(); } });
  say('最多看 64 个 token，参数大约 35 万个。', { '64#1': () => { t.lines[4].show(); t.mark(4)(); }, '35 万': () => { showAll(t.lines.slice(5)); t.mark(6)(); } });
  t.hide(); hd.to({ str: 'tokenizer：把文字变成编号' }, 0.01, 0.3);
  const chars = ['R', 'O', 'M', 'E', 'O', ':', '换行'].map((c, i) => box(420 + i * 180, 400, 150, 120, c, DRAM, { size: c.length > 1 ? 42 : 60 }));
  const ids = [30, 27, 25, 17, 27, 10, 0].map((v, i) => number(420 + i * 180, 560, v, { size: 56, color: MXU[0] }));
  const note = big(960, 720, '一个字符 = 一个 token，一共 65 种', { size: 46 });
  const data = label(960, 830, '训练数据：莎士比亚的剧本，1.1 MB 英文。用 CPU 训练约 5 分钟', { size: 36 });
  say('它用最简单的切词办法：一个字符就是一个 token。', { '一个字符': () => showAll(chars, 0.12), 'token': () => note.show() });
  say('大小写字母、标点和换行，加起来一共 65 种。', { '大小写': () => chars.forEach((b, i) => b.pop(i * 0.08)), '换行': () => chars[6].pop(), '65#1': () => note.pop() });
  say('每个字符有一个编号，比如 R 是 30，O 是 27。', { '编号': () => ids.forEach((n, i) => n.show(0.3, i * 0.1)), '30#1': () => { paint(chars[0], GOLD); ids[0].pop(); }, '27#1': () => { paint(chars[1], GOLD); ids[1].pop(); } });
  say('它读的是莎士比亚的剧本，在普通电脑上训练大约 5 分钟。', { '剧本': () => data.show(), '5 分钟': () => data.pop() });
});

// ------------------------------------------------------------------ 3
scene('谁做什么？', () => {
  const f = figure(FIG, { y: 510, w: 1700, maxH: 830 });
  f.show();
  say('一个字是怎么写出来的？分工很清楚。', { '分工': () => f.outline('一个字是怎么写出来的') });
  say('开头和结尾交给 CPU：文字变编号，查 embedding 表，再加上位置。', { 'CPU': () => f.outline('CPU'), '编号': () => f.spot('文字 → 编号'), 'embedding': () => f.spot('查 embedding 表'), '位置': () => f.spot('加上位置') });
  say('中间交给芯片：3 层 Block，最后的 LayerNorm，还有输出层。', { '中间': () => f.spot('第 0 层', '第 2 层'), 'Block': () => f.spot('第 1 层'), 'LayerNorm': () => f.spot('^norm', '输出层'), '输出层': () => f.spot('输出层') });
  say('芯片算出 65 个分数，CPU 从里面抽出下一个字。', { '65#1': () => f.spot('65 个字的分数'), '抽出': () => f.spot('抽下一个字') });
  say('把新字接到后面，再来一次。每个字，两边只交接一次。', { '接到': () => f.spot('接上新的字'), '一次。': () => f.clear() });
});

// ------------------------------------------------------------------ 4
scene('为什么这样分？', () => {
  heading('为什么查表和抽签留给 CPU？', { on: true });
  const rows = Array.from({ length: 6 }, (_, i) => box(560, 300 + i * 82, 520, 72, ['第 0 行', '…', '第 25 行', '…', '第 27 行', '第 30 行'][i], GOLD, { size: 32 }));
  const tl = label(560, 860, 'embedding 表：编号几，就拿第几行', { size: 32 });
  say('embedding 只是查表：编号是 30，就拿出第 30 行。', { '查表': () => { showAll(rows, 0.08); tl.show(); }, '30 行': () => { paint(rows[5], DMA); rows[5].pop(); fly('第 30 行', [560, 710], [1330, 330], DMA, 0, { w: 240 }); } });
  const no = big(1350, 450, '没有乘法，芯片帮不上忙', { size: 40 });
  const sz = big(1350, 560, 'GPT-2 的表：约 3,800 万个数字', { size: 40, color: RED[0] });
  say('这里没有乘法，芯片帮不上忙。', { '没有乘法': () => no.show() });
  say('而且表可以很大，GPT-2 的表有 3800 万个数字。CPU 拿几行送过去就好。', { '3800#1': () => sz.show(), '拿几行': () => [2, 4, 5].forEach((i, k) => fly(rows[i].target.label, [560, 300 + i * 82], [1330, 700 + k * 80], GOLD, k * 0.2, { w: 240 })) });
  hide(rows, tl, no, sz);
  const dice = box(960, 430, 760, 150, '抽签：temperature、top-k', DRAM, { size: 50, sub: '第 15 章讲过' });
  const why = [box(560, 700, 620, 110, '计算很少', SPM, { size: 44 }), box(1360, 700, 620, 110, '方法常常想改', SPM, { size: 44 })];
  say('抽签也在 CPU：它要用随机数，计算很少。', { '抽签': () => dice.show(), '很少': () => why[0].show() });
  say('用户又常常想换抽法，这种工作最适合留在软件里。', { '换抽法': () => why[1].show(), '软件': () => dice.pop() });
});

// ------------------------------------------------------------------ 5
scene('多头：切开与接起来', () => {
  heading('第一个难题：多头要切开，再接起来', { on: true });
  const q = Array.from({ length: 4 }, (_, i) => box(690 + i * 180, 280, 180, 110, '24 列', HC[i], { size: 36, r: 4 }));
  const ql = label(420, 290, 'q = MatMul(x, Wq)', { size: 34, mono: true });
  say('第 16 章说过，实际的程序用一个大矩阵，一次算出所有头的 Q。', { '大矩阵': () => { showAll(q, 0); ql.show(); } });
  const sl = label(330, 480, 'Slice：切出一块', { size: 36, color: DMA[0], weight: 700 });
  say('然后切开，每个头拿 24 列。这一步叫 Slice。', { '切开': () => q.forEach((b, i) => b.to({ x: 600 + i * 240, y: 470 }, 0.8)), 'Slice': () => sl.show() });
  const att = [0, 1, 2, 3].map(i => box(600 + i * 240, 620, 200, 80, '头 ' + i, HC[i], { size: 38, solid: true }));
  say('四个头各算各的 attention。', { '各算': () => showAll(att, 0.2) });
  const all = [0, 1, 2, 3].map(i => box(690 + i * 180, 780, 180, 110, '头 ' + i, HC[i], { size: 34, r: 4 }));
  const cl = label(330, 790, 'Concat：并排接起来', { size: 36, color: DMA[0], weight: 700 });
  say('算完以后并排接起来，这一步叫 Concat。', { '接起来': () => all.forEach((b, i) => fly('', [600 + i * 240, 620], [690 + i * 180, 780], HC[i], i * 0.1, { w: 180, h: 110 })), 'Concat': () => { showAll(all, 0.1); cl.show(); } });
  const cost = big(960, 900, '老实做 = 抄出去，再抄回来，搬数据很贵', { color: RED[0] });
  say('老实去做，就要把每一块抄出去，算完再抄回来。搬数据很贵。', { '抄出去': () => { cost.show(); q.forEach((b, i) => fly('抄', [600 + i * 240, 280], [600 + i * 240, 470], DMA, i * 0.1, { w: 120 })); }, '很贵': () => cost.pop() });
});

// ------------------------------------------------------------------ 6
scene('数据其实已经在那里', () => {
  heading('小例子：2 个 token，4 个特征，2 个头', { on: true });
  const X = i => 520 + i * 125;
  const head = i => HC[(i % 4) < 2 ? 0 : 1];
  const q = Array.from({ length: 8 }, (_, i) => box(X(i), 300, 115, 90, i, GRAY, { size: 44, r: 6 }));
  const ql = label(300, 312, 'Q 的内存', { size: 34 });
  const rowl = [label(X(1.5), 230, '第 0 个 token', { size: 30 }), label(X(5.5), 230, '第 1 个 token', { size: 30 })];
  say('来看一个画得出来的小例子。Q 一共 8 个字节，格子里是地址。', { '8 个字节': () => { showAll(q, 0.1); ql.show(); showAll(rowl, 0.3); } });
  say('地址 0，1，4，5 是头 0 的数字。', { '头 0': () => [0, 1, 4, 5].forEach((i, k) => { paint(q[i], HC[0]); q[i].pop(k * 0.15); }) });
  say('再看头 1，它需要的数字放在地址 2，3，6，7。', { '地址': () => [2, 3, 6, 7].forEach((i, k) => { paint(q[i], HC[1]); q[i].pop(k * 0.15); }) });
  const there = big(960, 440, '已经在内存里了，只是不连续', { color: SPM[0] });
  say('看，它们早就在内存里了，只是不连续。', { '内存里': () => there.show() });
  const d = box(960, 680, 1300, 120, '告诉 DMA：从 2 开始，每行拿 2 个，下一行往后跳 4', DMA, { size: 40 });
  say('只要告诉 DMA：从 2 开始，每行拿 2 个，下一行往后跳 4。', { 'DMA': () => d.show() });
  const win = frame(X(2.5), 300, 260, 118), jump = arrow([[X(2.5), 370], [X(2.5), 410], [X(6.5), 410], [X(6.5), 370]], { color: DMA[0], width: 7 });
  const got = [0, 1, 2, 3].map(k => box(760 + k * 125, 870, 115, 80, [2, 3, 6, 7][k], HC[1], { size: 40 }));
  const gl = label(520, 882, '读到的', { size: 34 });
  there.hide();
  say('DMA 先读地址 2 和 3 里面的两个数字。', { '先读': () => { win.show(); gl.show(); [0, 1].forEach(k => { fly([2, 3][k], [X(2 + k), 300], [760 + k * 125, 870], HC[1], k * 0.15, { w: 115, h: 80 }); got[k].show(0.1, 0.8 + k * 0.15); }); } });
  say('往后跳 4 个字节，再拿 6 和 7，不用搬任何东西。', { '往后跳': () => { jump.to({ p: 1 }, 0.6); win.to({ x: X(6.5) }, 0.7); }, '再拿': () => [2, 3].forEach(k => { fly([2, 3, 6, 7][k], [X(4 + k), 300], [760 + k * 125, 870], HC[1], (k - 2) * 0.15, { w: 115, h: 80 }); got[k].show(0.1, 0.8 + (k - 2) * 0.15); }) });
});

// ------------------------------------------------------------------ 7
scene('写也一样：view', () => {
  heading('结果直接写到最后该在的位置', { on: true });
  const X = i => 520 + i * 125;
  const all = Array.from({ length: 8 }, (_, i) => box(X(i), 560, 115, 90, i, GRAY, { size: 44, r: 6 }));
  const al = label(290, 572, '接起来的结果', { size: 34 });
  const h = [0, 1].map(k => box(560 + k * 800, 300, 420, 110, '头 ' + k + ' 算出的结果', HC[k], { size: 38 }));
  say('写出去也一样。先给接起来的结果占好 8 个字节。', { '占好': () => { showAll(all, 0.07); al.show(); } });
  say('头 0 算完，直接写到 0，1，4，5。', { '头 0': () => h[0].show(), '写到': () => [0, 1, 4, 5].forEach((i, k) => { fly('', [560, 300], [X(i), 560], HC[0], k * 0.2, { w: 115, h: 90 }); all[i].to({ fill: HC[0][1], stroke: HC[0][0] }, 0.2, 0.8 + k * 0.2); }) });
  say('头 1 直接写到 2，3，6，7。', { '头 1': () => h[1].show(), '写到': () => [2, 3, 6, 7].forEach((i, k) => { fly('', [1360, 300], [X(i), 560], HC[1], k * 0.2, { w: 115, h: 90 }); all[i].to({ fill: HC[1][1], stroke: HC[1][0] }, 0.2, 0.8 + k * 0.2); }) });
  const done = big(960, 690, '都写完了，「接起来」自动完成', { color: SPM[0] });
  say('两个头都写完，接起来就自动做好了。', { '自动': () => { done.show(); all.forEach((b, i) => b.pop(i * 0.07)); } });
  const v = box(960, 810, 1500, 100, 'view：没有自己的内存，只是别人内存上的一个窗口', MXU, { size: 40 });
  say('这种没有自己的内存，只是一个窗口的张量，叫做 view。', { '窗口': () => v.show(), 'view': () => v.pop() });
  const an = label(960, 915, '像一张大表格：每个小组直接在自己那几列上写字，不用剪开再贴回去', { size: 32 });
  say('就像老师发一张大表格，每组直接在自己那几列上写，不用剪开再贴回去。', { '大表格': () => an.show(), '自己那几列': () => all.forEach((b, i) => b.pop((i % 4) * 0.1)) });
});

// ------------------------------------------------------------------ 8
scene('看 demo：谁住在哪里', () => {
  const t = terminal(OUT, '== 1. Two heads', '  all ', { size: 36, width: 1700, x: 110, y: 110, lead: 1.7 });
  t.show(); t.reveal('== 1. Two heads', '  q ');
  say('demo 的第 1 段，把每个张量住在哪里印了出来。', { '住在哪里': () => t.reveal('head0.q', '  all ', 0.2) });
  say('q 和 all，是真正占内存的主人。', { 'q 和': () => t.focus('  q '), 'all': () => t.focus('  all ') });
  say('头 1 的 Q，只是大 Q 上的一个窗口，两行分别从 2 和 6 开始。', { '头 1': () => t.focus('head1.q'), '从 2': () => t.pop() });
  say('头 1 算出的结果，也是 all 上面的一个窗口。', { '头 1': () => t.focus('head1.result') });
  const z = big(960, 870, 'Slice 和 Concat：一条指令都不用', { size: 52, color: SPM[0] });
  say('所以 Slice 和 Concat，一条指令都不用。', { '一条指令': () => { t.unfocus(); z.show().pop(); } });
});

// ------------------------------------------------------------------ 9
scene('代码：三个数字', () => {
  heading('描述一个 view，只要三个数字', { on: true });
  const three = [['住在谁家', 'view_of'], ['从哪里开始', 'view_offset'], ['下一行隔多远', 'view_stride']].map(([a, b], i) => box(400 + i * 560, 270, 500, 130, a, MXU, { size: 46, sub: b }));
  say('描述一个 view 只要三个数字：住在谁家，从哪里开始，下一行隔多远。', { '住在': () => three[0].show(), '从哪里': () => three[1].show(), '下一行': () => three[2].show() });
  const c = code(VIEWS, 'const Value& whole = g.values[n.inputs[0]];', 'part.view_stride = static_cast<int>(stride);', 60, 370, { size: 28, width: 1800 });
  say('最后一个叫 stride，中文叫步幅。', { '最后': () => c.show(), 'stride': () => three[2].pop() });
  say('代码很短。主人如果本身也是窗口，就找到主人的主人。', { '主人的主人': () => c.focus('part.view_of =') });
  say('切特征，起点往右移；切行，起点就往下移整整几行。', { '往右': () => c.focus('part.view_offset'), '往下': () => c.pop() });
  c.hide(); three.forEach(b => b.hide());
  const ex = big(960, 300, '真的模型：宽 96，4 个头，每个头 24 列。第 2 个头（从 0 数）', { size: 38 });
  const bars = [0, 1, 2, 3].map(i => box(444 + i * 344, 450, 344, 100, '头 ' + i, HC[i], { size: 40, r: 4 }));
  const at = [0, 24, 48, 72, 96].map((v, i) => label(272 + i * 344, 550, v, { size: 34 }));
  const off = big(560, 700, 'offset = 2 × 24 = 48', { size: 50, color: GOLD[0] }), st = big(1360, 700, 'stride = 96', { size: 50, color: MXU[0] });
  say('放到真的模型里：一行宽 96，每个头 24 列。', { '96#1': () => { ex.show(); showAll(bars, 0.1); showAll(at, 0.1); } });
  say('第 2 个头，从 0 开始数，起点是 2 乘 24，也就是 48。', { '第 2 个头': () => { bars.forEach((b, i) => { if (i !== 2) b.to({ o: 0.35 }, 0.3); }); bars[2].pop(); }, '48#1': () => off.show() });
  say('所以步幅就等于整行的宽度，也就是 96 个字节。', { '96#1': () => st.show().pop() });
});

// ------------------------------------------------------------------ 10
scene('编译器其他地方要改什么', () => {
  heading('Concat 反过来：输入指向结果', { on: true });
  const res = box(960, 440, 960, 100, '', MXU, { dash: '10 8' });
  const rl = label(960, 350, 'Concat 的结果：先占好一整块', { size: 34 });
  const parts = [0, 1, 2, 3].map(i => box(330 + i * 420, 240, 230, 90, '头 ' + i, HC[i], { size: 40 }));
  say('Concat 的方向刚好反过来：不是结果指向输入。', { 'Concat': () => { res.show(); rl.show(); showAll(parts, 0.1); } });
  say('而是结果先占好一整块，四个输入各分到其中几列。', { '占好': () => res.pop(), '分到': () => parts.forEach((b, i) => b.to({ x: 600 + i * 240, y: 440 }, 0.8, i * 0.15)) });
  rl.hide();
  const t = table(280, 560, [400, 440, 520], [['哪里', '以前', '现在'], ['内存规划', '每个张量占一块', '只有主人占内存'], ['排序', '每个张量一个生产者', '一块内存，4 个头一起写'], ['代码生成', '整行连续，一次搬完', '有步幅时，一行一行搬']], { size: 34, h: 78 });
  t.lines[0].show();
  say('编译器别的部分也要跟着改。内存规划时，只有主人占内存。', { '别的部分': () => t.show(), '内存规划': () => { t.lines[1].show(); t.mark(1)(); } });
  say('一块内存现在有 4 个生产者，读的人要等它们全部写完。', { '4 个': () => t.mark(2)(), '全部写完': () => parts.forEach((b, i) => b.pop(i * 0.2)) });
  say('有步幅的数据，切块搬运时要一行一行搬。', { '步幅': () => t.mark(3)() });
});

// ------------------------------------------------------------------ 11
scene('最容易忘的：同一个 scale', () => {
  heading('接在一起的张量，必须用同一个 scale', { on: true });
  const heads = [0, 1, 2, 3].map(i => box(420 + i * 360, 300, 320, 130, '头 ' + i, HC[i], { size: 46 }));
  const sc = [0, 1, 2, 3].map(i => label(420 + i * 360, 420, '自己的 scale ' + 'ABCD'[i], { size: 32, color: RED[0] }));
  say('还有一处最容易忘。第 05 章里，每个张量有自己的 scale。', { '最容易忘': () => showAll(heads, 0.1), '自己的': () => showAll(sc, 0.15) });
  const fc = box(960, 580, 760, 100, '后面的全连接层：当成一个矩阵读', MXU, { size: 38, solid: true });
  const one = label(960, 690, '一个矩阵，只能有一个 scale', { size: 40, color: INK, weight: 700 });
  say('可是四个头写在同一块内存，下一层把它当成一个矩阵来读。', { '同一块': () => heads.forEach((b, i) => b.to({ x: 480 + i * 320 }, 0.8)), '下一层': () => fc.show() });
  hide(sc[0], sc[1], sc[2], sc[3]);
  const same = label(960, 420, '大家都用同一个 scale', { size: 38, color: SPM[0], weight: 700 });
  say('一个矩阵只有一个 scale，所以四个头要用同一个。', { '只有一个': () => one.show(), '同一个。': () => same.show().pop() });
  const c = code(QUANT, '// The inputs of a Concat', 'for (int in : n.inputs) scale[in]', 160, 750, { size: 28, width: 1600 });
  say('量化的代码，把结果的 scale 分给每一个输入。', { '代码': () => { one.hide(); c.show(); }, '分给': () => c.focus('for (int in') });
  hide(heads, fc, same); c.hide();
  const two = [box(560, 320, 420, 100, 'Concat A', VPU, { size: 40, mono: true }), box(1360, 320, 420, 100, 'Concat B', VPU, { size: 40, mono: true })];
  const b = box(960, 540, 300, 100, 'b', GOLD, { size: 48, mono: true });
  const ar = [arrow([[860, 500], [620, 380]], { color: RED[0] }), arrow([[1060, 500], [1300, 380]], { color: RED[0] })];
  const err = box(960, 740, 1560, 100, "'b' cannot be computed directly into 'd': it already has a place", RED, { size: 34, mono: true });
  say('还有一种情况，view 帮不了：一个张量被两个 Concat 用到。', { '一个张量': () => { b.show(); two.forEach(e => e.show()); }, '两个': () => ar.forEach(a => a.to({ p: 1 }, 0.5)) });
  const mot = big(960, 880, '宁可清楚地报错，也不要悄悄算错', { size: 44 });
  say('它没办法同时住两个地方，我们的编译器就直接报错。', { '没办法': () => b.pop(), '报错': () => err.show() });
  say('GPT 不会遇到这事。但宁可清楚地报错，也不要悄悄算错。', { '宁可': () => mot.show() });
});

// ------------------------------------------------------------------ 12
scene('第二个难题：V 有 bias', () => {
  heading('第二个难题：V = x · Wᵀ + b', { on: true });
  const f = big(960, 260, '第 17 章：(a · bᵀ)ᵀ = b · aᵀ，对调输入就消掉转置', { size: 40 });
  const cond = box(960, 370, 900, 90, '条件：V 不能有 bias', RED, { size: 40 });
  say('第 17 章把两个输入对调，免费消掉了 V 的转置。', { '对调': () => f.show() });
  say('条件是 V 没有 bias。偏偏 GPT-2 的 V 带着一个 b。', { '条件': () => cond.show(), 'b。': () => cond.pop() });
  say('别急，第 16 章有个事实能帮忙：每一行的比例，加起来是 1。', { '事实': () => { f.hide(); cond.to({ label: '每一行注意力比例加起来 = 1', fill: SPM[1], stroke: SPM[0] }, 0.2); } });
  const share = [box(520, 540, 200, 100, '25%', DMA, { size: 48 }), box(520, 680, 200, 100, '75%', DMA, { size: 48 })];
  const v = [box(820, 540, 200, 100, '2', VPU, { size: 48 }), box(820, 680, 200, 100, '6', VPU, { size: 48 })];
  const hd = [label(520, 465, '比例 A'), label(820, 465, 'V'), label(1080, 465, 'bias')];
  const b = [540, 680].map(y => box(1080, y, 140, 100, '10', GOLD, { size: 44 }));
  say('来手算。比例是 25% 和 75%，两个 V 是 2 和 6，bias 是 10。', { '25%': () => { hd[0].show(); showAll(share, 0.3); }, '2 和': () => { hd[1].show(); showAll(v, 0.3); }, 'bias': () => { hd[2].show(); showAll(b, 0.2); } });
  const c1 = big(1520, 555, '2 + 10 = 12', { size: 46 }), c2 = big(1520, 695, '6 + 10 = 16', { size: 46 });
  say('如果先加，上面的 2 就变成 12，下面的 6 就变成 16。', { '12#1': () => { b[0].to({ x: 820, o: 0 }, 0.6); v[0].to({ label: '12' }, 0.01, 0.6).pop(0.6); c1.show(); }, '16#1': () => { b[1].to({ x: 820, o: 0 }, 0.6); v[1].to({ label: '16' }, 0.01, 0.6).pop(0.6); c2.show(); } });
  const r1 = big(960, 850, '0.25 × 12 + 0.75 × 16 = 3 + 12 = 15', { size: 50, color: MXU[0] });
  say('按比例混合：0.25 乘 12 是 3，0.75 乘 16 是 12，一共 15。', { '0.25': () => r1.show(), '一共': () => r1.pop() });
  hide(c1, c2, hd[2]);
  say('换成后加：先只混合 2 和 6。', { '后加': () => { v[0].to({ label: '2' }, 0.2).pop(); v[1].to({ label: '6' }, 0.2).pop(); r1.to({ y: 800, color: SOFT }, 0.5); } });
  const r2 = big(960, 910, '0.25 × 2 + 0.75 × 6 + 10 = 0.5 + 4.5 + 10 = 15', { size: 50, color: SPM[0] });
  say('是 0.5 加 4.5 等于 5，最后再加 10，还是 15。', { '0.5': () => r2.show(), '加 10': () => { const g = box(1480, 610, 140, 100, '10', GOLD, { size: 44 }); g.show(); g.pop(0.2); }, '15#1': () => r2.pop() });
});

// ------------------------------------------------------------------ 13
scene('为什么一定相等', () => {
  heading('A · (V + b) = A · V + b', { on: true });
  const a = box(400, 320, 0, 90, '', VPU, { r: 6 }), c = box(400, 320, 0, 90, '', MXU, { r: 6 });
  const l = label(960, 420, 'b 被加了 25% + 75% = 100%，刚好是完整的一个', { size: 40, color: INK, weight: 700 });
  say('原因很简单：每个 V 都多了同一个 b。', { '同一个': () => { a.show(); c.show(); a.to({ w: 280, x: 540 }, 0.6); c.to({ w: 840, x: 1100 }, 0.6); a.to({ label: '25% 的 b' }, 0.01); c.to({ label: '75% 的 b' }, 0.01); } });
  say('混合的时候，b 总共被加了 25% 加 75%，刚好一整个。', { '25%': () => a.pop(), '75%': () => c.pop(), '一整个': () => { c.to({ x: 1100 - 0 }, 0.3); l.show(); } });
  const mm = box(960, 590, 1100, 120, 'MatMul 的参数：每个输出特征本来就有一格 bias', MXU, { size: 40 });
  const zero = [0, 1, 2, 3, 4, 5].map(i => box(660 + i * 120, 720, 100, 80, '0', GRAY, { size: 40 }));
  say('那后加是不是多一条指令？不用。混合本身就是一个 MatMul。', { '多一条': () => mm.show(), 'MatMul': () => mm.pop() });
  say('它本来就给每个输出留了一格 bias，以前填 0。', { '留了': () => showAll(zero, 0.1) });
  say('现在把 b 填进去就行，完全免费。', { '填进去': () => zero.forEach((z, i) => z.to({ label: 'b' + i, fill: GOLD[1], stroke: GOLD[0] }, 0.2, i * 0.12).pop(i * 0.12)), '免费': () => mm.to({ fill: SPM[1], stroke: SPM[0] }, 0.3) });
});

// ------------------------------------------------------------------ 14
scene('新的图优化：move_value_bias', () => {
  const c = code(BIAS, 'auto add_mix = ', 'return true;', 60, 120, { size: 30, width: 1800, lead: 1.7 });
  c.show();
  const n = big(960, 900, '少检查一个条件，答案就会悄悄地错', { color: RED[0] });
  const ok = ['① MatMul，两个输入', '② 比例来自 softmax', '③ V 没有别的读者'].map((s, i) => box(360 + i * 600, 660, 540, 120, s, GRAY, { size: 38 }));
  const pass = i => { paint(ok[i], SPM); ok[i].pop(); };
  say('这个改写是一个新的图优化，叫 move value bias。', { '改写': () => c.focus('auto add_mix'), 'move': () => showAll(ok, 0.2) });
  say('条件很严格。用到 V 的，必须是只有两个输入的 MatMul。', { 'MatMul': () => { c.focus('if (n.op != OpKind::MatMul'); pass(0); } });
  say('比例必须真的来自 softmax，这样每行加起来才是 1。', { 'softmax': () => { c.focus('if (!from_softmax'); pass(1); } });
  say('另外，V 不能有别的读者。少检查一个，答案就会悄悄出错。', { '别的读者': () => { c.focus('auto add_mix', 'heads.push_back'); pass(2); }, '少检查': () => n.show() });
});

// ------------------------------------------------------------------ 15
scene('12 个转置，怎么消失？', () => {
  heading('画一层、两个头（真正的模型：每层 4 个头）', { on: true });
  const stage = label(960, 230, '① 原本：每个头各转置一次', { size: 42, color: MXU[0], weight: 700 });
  const v = box(330, 560, 200, 100, 'V + b', VPU, { size: 44 });
  const Y = [430, 690];
  const sl = Y.map((y, i) => box(700, y, 260, 90, '切出头 ' + i, HC[i], { size: 36 }));
  const tr = Y.map(y => box(1100, y, 240, 90, '转置', RED, { size: 40, solid: true }));
  const mx = Y.map((y, i) => box(1540, y, 320, 90, '头 ' + i + ' 混合', MXU, { size: 36 }));
  const wires = Y.map(y => [arrow([[435, 560], [565, y]], { width: 4 }), arrow([[832, y], [967, y]], { width: 4 }), arrow([[1233, y], [1375, y]], { width: 4 })]);
  say('现在把规则放在一起。原来的图里，每个头各转置一次自己的 V。', { '原来': () => { v.show(); showAll(sl); showAll(mx); wires.forEach(w => w.forEach(a => a.to({ p: 1 }, 0.4))); }, '各转置': () => showAll(tr, 0.3) });
  const count = number(960, 870, 0, { size: 90, color: RED[0] }), cl = label(1110, 880, '个转置', { size: 36, anchor: 'start' });
  say('3 层乘 4 个头，一共 12 个转置。', { '3 层': () => { count.show(); cl.show(); count.to({ value: 12 }, 1.2); } });
  say('第二步用一条新规则：先切再转置，等于先转置再切。', { '第二步': () => stage.to({ str: '② 先转置，再切' }, 0.01), '等于': () => { sl.forEach(b => b.to({ x: 1100 }, 0.9)); tr.forEach(b => b.to({ x: 700 }, 0.9)); } });
  say('转置个数没变，好像白忙。但现在每个头转置的是同一个 V。', { '白忙': () => cl.pop(), '同一个': () => { v.pop(); tr.forEach(b => b.pop()); } });
  say('第 04 章的 CSE 一看，算的东西一样，就合并成一个。', { 'CSE': () => stage.to({ str: '② CSE：重复的计算合并' }, 0.01), '合并': () => { tr[0].to({ y: 560 }, 0.8); tr[1].to({ y: 560 }, 0.8).to({ o: 0 }, 0.2, 0.8); wires.forEach(w => { w[0].hide(); w[1].hide(); }); const a = arrow([[435, 560], [575, 560]], { width: 4 }); a.to({ p: 1 }, 0.3, 0.8); Y.forEach(y => arrow([[825, 560], [967, y]], { width: 4 }).to({ p: 1 }, 0.3, 1.0)); count.to({ value: 3 }, 1.0); } });
  say('整个模型从 12 个变成 3 个，每层一个。', { '每层': () => count.pop() });
  say('第三步，把 b 移到混合后面，V 就没有 bias 了。', { '第三步': () => stage.to({ str: '③ 把 b 往后移' }, 0.01), '移到': () => { v.to({ label: 'V' }, 0.01); Y.forEach((y, i) => fly('b' + i, [330, 560], [1540, y], GOLD)); mx.forEach((b, i) => b.to({ label: '混合 + b' + i }, 0.01, 0.8).pop(0.8)); } });
  say('最后一步，第 17 章的对调输入上场，最后一个转置也没了。', { '对调': () => { stage.to({ str: '④ 对调输入（第 17 章）' }, 0.01); v.to({ label: 'Vᵀ' }, 0.2).pop(); tr[0].to({ s: 0.01, o: 0 }, 0.6, 0.5); count.to({ value: 0 }, 0.8, 0.5); } });
});

// ------------------------------------------------------------------ 16
scene('看编译器真的这么做', () => {
  const t = terminal(OUT, '== 3. The graph passes', '  after:', { size: 24, width: 1800, x: 60, y: 120, lead: 1.9 });
  t.show(); t.reveal('== 3. The graph passes', '  before:');
  say('再看打印出来的第 3 段，这是编译器实际做的事。开始有 12 个转置。', { '开始': () => t.focus('before:') });
  say('注意第一行，节点从 122 个变多了，变成 134 个。', { '第一行': () => { t.reveal('simplify-transposes: 122'); t.focus('simplify-transposes: 122'); } });
  say('接着 CSE 和死代码删除，减到 113 个。', { 'CSE': () => { t.reveal('cse:'); t.focus('cse:'); }, '删除': () => { t.reveal('dce:'); t.focus('cse:', 'dce:'); } });
  say('然后移走 bias，转置规则再跑一次，剩 110 个。', { '移走': () => { t.reveal('move-value-bias'); t.focus('move-value-bias'); }, '再跑': () => { t.reveal('simplify-transposes: 113 -> 110'); t.focus('simplify-transposes: 113 -> 110'); } });
  say('最后那一行里，已经完全看不到 Transpose 了。', { '最后': () => { t.reveal('  after:'); t.focus('  after:'); } });
  const a = big(960, 750, '先退一步，才能进两步', { size: 56, color: MXU[0] });
  const b = label(960, 850, '没有任何一个 pass 知道完整计划，反复执行直到没有变化', { size: 36 });
  say('有时候要先退一步，才能进两步。', { '退一步': () => a.show() });
  say('没有哪个优化知道全部计划，反复跑、一起合作，就做到了。', { '反复': () => b.show() });
});

// ------------------------------------------------------------------ 17
scene('浮点和 int8 差多少', () => {
  heading('让它读没见过的文字，看它猜得准不准', { on: true });
  const f = big(960, 260, 'loss = −log(给正确答案的概率 p)，越低越好', { size: 42, color: MXU[0] });
  say('怎么知道模型好不好？让它读从来没看过的文字，猜下一个字。', { '没看过': () => {} });
  say('每个位置，看它给正确答案多少概率，换成一个分数，叫损失。', { '换成': () => f.show(), '损失': () => f.pop() });
  const data = [['100%', 0], ['50%', 0.69], ['10%', 2.30], ['1/65（瞎猜）', 4.17]];
  const bars = data.map(([n, v], i) => bar(620, 370 + i * 90, 900, v, 4.17, i === 3 ? RED : GOLD, { h: 62, size: 36, label: '概率 ' + n, inside: 9999, unit: i === 2 ? '0' : '' }));
  say('给 100% 的话，loss 是 0。给 50%，是 0.69。给 10%，是 2.30。', { '100%': () => bars[0].grow(0.4), '50%': () => bars[1].grow(), '10%': () => bars[2].grow() });
  say('要是完全瞎猜，65 个字里随便蒙，loss 是 4.17。', { '瞎猜': () => bars[3].grow() });
  bars.forEach(b => b.hide()); f.hide();
  const t = terminal(OUT, '== 4. float32', '16 of 16 windows', { size: 30, width: 1700, x: 110, y: 230, lead: 2 });
  t.show(); t.reveal('== 4. float32');
  const r = [bar(560, 620, 1100, 1.449, 4.174, GRAY, { h: 66, size: 40, label: 'float32' }), bar(560, 710, 1100, 1.451, 4.174, SPM, { h: 66, size: 40, label: 'int8' }), bar(560, 800, 1100, 4.174, 4.174, RED, { h: 66, size: 40, label: '什么都不会' })];
  say('实测 16 段新文字：浮点是 1.449，int8 是 1.451，只差一点点。', { '浮点': () => { t.reveal('average loss'); r[0].grow(); }, 'int8 是': () => r[1].grow(), '一点点': () => r[2].grow() });
  const big2 = big(960, 910, '16 / 16 段和解释器逐位一致：差距来自量化，不是编译错', { size: 40, color: SPM[0] });
  say('而且 16 段的结果，都和解释器逐位一致，一个 bit 都不差。', { '解释器': () => { t.reveal('16 of 16'); t.focus('16 of 16'); }, '一个 bit': () => big2.show() });
  say('所以那一点差距来自量化，不是编译器算错了。', { '量化': () => big2.pop() });
  say('不过别高兴太早，第 22 章换成真的 GPT-2，会很惨。', { '别高兴': () => big2.to({ str: '别高兴得太早：第 22 章换成 GPT-2 会很惨', color: RED[0] }, 0.2) });
});

// ------------------------------------------------------------------ 18
scene('快不快？', () => {
  heading('优化逐一打开：生成一个字要多少周期', { on: true });
  const data = [['什么都不做', 330676], ['+ 融合', 298972], ['+ 内存规划', 298972], ['+ 引擎并行', 291580], ['+ 双缓冲与列表调度', 196879]];
  const bars = data.map(([n, v], i) => bar(620, 250 + i * 88, 1100, v, 330676, i === 4 ? SPM : GRAY, { h: 60, size: 36, label: n }));
  say('再看速度。什么优化都不做，跑一次模型要 330676 个周期。', { '330676#1': () => bars[0].grow() });
  say('加上融合，降到 298972。', { '融合': () => bars[1].grow() });
  const ml = [bar(620, 750, 1100, 446528, 446528, RED, { h: 60, size: 36, label: '中间结果：之前', unit: ' 字节' }), bar(620, 840, 1100, 36864, 446528, SPM, { h: 60, size: 36, label: '内存规划之后', unit: ' 字节' })];
  say('内存规划不改周期，但中间结果从 446528 字节降到 36864。', { '内存规划': () => bars[2].grow(), '446528#1': () => { ml[0].grow(); }, '36864#1': () => ml[1].grow() });
  const note = big(960, 930, '3 层长得一样，用过的内存下一层再用', { size: 36, color: SPM[0] });
  say('省了大约 12 倍，因为 3 层长得一样，内存可以反复用。', { '12 倍': () => { big(1100, 840, '约 12 倍', { size: 50, color: SPM[0] }).show().hide(0.3, 3.2); }, '反复用': () => note.show() });
  say('再打开引擎并行，也只快了一点点而已。', { '引擎': () => bars[3].grow() });
  hide(note); ml.forEach(b => b.hide());
  const fin = big(960, 780, '330,676 → 196,879：快了 1.68 倍', { size: 56, color: SPM[0] });
  say('最大的功臣是双缓冲和列表调度：196879 个周期。', { '双缓冲': () => bars[4].grow() });
  say('总共快了 1.68 倍。MXU 算这一块时，DMA 已经在搬下一块。', { '1.68': () => fin.show(), 'MXU': () => fin.pop() });
});

// ------------------------------------------------------------------ 19
scene('时间花在哪里', () => {
  heading('一个字：196,879 周期，约 2,399 万次乘加', { on: true });
  const busy = [['DMA', 95.8, DMA], ['MXU', 55.0, MXU], ['VPU', 27.4, VPU]];
  const bars = busy.map(([n, v, pal], i) => bar(520, 280 + i * 110, 1200, v, 100, pal, { h: 76, size: 40, unit: '%', label: n }));
  say('一次跑完模型，要做大约 2399 万次乘加。', { '2399#1': () => {} });
  say('DMA 忙了 95.8%，矩阵单元忙了 55%。', { 'DMA': () => bars[0].grow(), '矩阵单元': () => { bars[1].grow(); bars[2].grow(); } });
  say('瓶颈还是搬数据。', { '搬数据': () => paint(box(960, 610, 700, 90, '瓶颈：DMA 搬数据', DMA, { size: 42 }).show(), DMA) });
  const a = box(560, 790, 720, 160, '用 view：0 次复制', SPM, { size: 46, sub: 'Slice、Concat 不花周期' });
  const b = box(1360, 790, 720, 160, '真的抄：多 48 次复制', RED, { size: 46, sub: '多 21,504 周期，慢 11%' });
  say('这时候就看出 view 的价值了。', { 'view': () => a.show() });
  say('要是老实抄，3 层、4 个头、每头 4 次，就是 48 次复制。', { '3 层': () => b.show(), '48#1': () => b.pop() });
  say('要多花 21504 个周期，慢 11%。用 view，一个都不花。', { '21504#1': () => b.pop(), '一个都不花': () => a.pop() });
});

// ------------------------------------------------------------------ 20
scene('让它写字', () => {
  heading('写一个字的循环', { on: true });
  const c = code(GEN, 'std::vector<int> TextGenerator::generate', 'return ids;', 60, 210, { size: 28, width: 1800 });
  c.show();
  say('现在，我们就让它开始写字吧。', { '写字': () => c.focus('std::vector<int> TextGenerator::generate') });
  say('循环里，先把目前的文字整个送进模型，得到分数。', { '整个送进': () => c.focus('for (int i = 0') });
  say('再抽一个字，接到后面。这里温度是 0.8，只在前 20 名里抽。', { '抽一个': () => c.pop(), '0.8': () => label(960, 600, 'temperature = 0.8　　top-k = 20　　seed = 1', { size: 40, color: INK, mono: true }).show() });
  const steps = ['ROMEO:', '模型', '65 个分数', '抽一个字'].map((s, i) => box(400 + i * 380, 750, 300, 110, s, [GRAY, MXU, GOLD, DMA][i], { size: 40 }));
  const ar = [0, 1, 2].map(i => arrow([[555 + i * 380, 750], [625 + i * 380, 750]]));
  const back = arrow([[1540, 810], [1540, 900], [400, 900], [400, 812]], { color: DMA[0] });
  say('文字进模型，出来 65 个分数，抽一个字，再绕回开头。', { '进模型': () => { steps[0].show(); ar[0].to({ p: 1 }, 0.3, 0.2); steps[1].show(0.3, 0.4); }, '65#1': () => { ar[1].to({ p: 1 }, 0.3); steps[2].show(0.3, 0.3); }, '抽一个': () => { ar[2].to({ p: 1 }, 0.3); steps[3].show(0.3, 0.3); }, '绕回': () => back.to({ p: 1 }, 0.9) });
});

// ------------------------------------------------------------------ 21
scene('窗口固定是 64', () => {
  heading('程序的形状固定：永远处理 64 个 token', { on: true });
  const X = i => 180 + i * 100;
  const win = Array.from({ length: 16 }, (_, i) => box(X(i) + 30, 420, 90, 110, '', GRAY, { size: 40, r: 6 }));
  const wl = label(960, 310, '一格代表 4 个位置，一共 64 个', { size: 34 });
  say('编译出来的程序，形状是固定的，每次都处理 64 个 token。', { '固定': () => { showAll(win, 0.05); wl.show(); } });
  const zl = big(960, 560, '不够 64 个：后面补 0', { color: MXU[0] });
  say('文字还很短怎么办？后面的空位补 0。', { '很短': () => [0, 1].forEach(i => { win[i].to({ label: '字', fill: VPU[1], stroke: VPU[0] }, 0.3, i * 0.2); }), '补 0': () => { zl.show(); win.slice(2).forEach((b, i) => b.to({ label: '0' }, 0.01, i * 0.07).pop(i * 0.07)); } });
  const look = arrow([[X(1) + 30, 350], [X(0) + 30, 350]], { color: SPM[0] });
  say('有因果遮罩，前面的字看不到后面，补什么都不影响答案。', { '看不到': () => look.to({ p: 1 }, 0.5), '不影响': () => win.slice(2).forEach(b => b.to({ o: 0.35 }, 0.3)) });
  const row = frame(X(1) + 30, 420, 104, 126);
  const rl = big(960, 680, '读「最后一个真正的字」那一行的分数，不是最后一行', { size: 38 });
  say('但要读对地方：取最后一个真正的字那一行，不是最后一行。', { '真正的字': () => { row.show(); rl.show(); }, '不是': () => { win[15].to({ fill: RED[1], stroke: RED[0], o: 1 }, 0.3).pop(); } });
  hide(look, row, rl, zl);
  const old = box(960, 850, 1100, 100, '超过 64 个：只留最近的 64 个', DMA, { size: 40 });
  say('文字超过 64 个怎么办？只留最近的 64 个，更早的就忘了。', { '超过': () => { win.forEach((b, i) => b.to({ label: '字', fill: VPU[1], stroke: VPU[0], o: 1 }, 0.3, i * 0.04)); }, '只留': () => { old.show(); win[0].to({ y: 720, o: 0 }, 0.8); win.slice(1).forEach((b, i) => b.to({ x: X(i) + 30 }, 0.6, 0.3)); const n = box(X(15) + 30, 420, 90, 110, '新', DMA, { size: 40, r: 6 }); n.show(0.3, 0.9); } });
});

// ------------------------------------------------------------------ 22
scene('看它写字', () => {
  const w = typewriter(410, 165, { width: 1180 });
  w.panel.show();
  const n = number(1760, 420, 0, { size: 90, color: MXU[0] }), nl = label(1760, 500, '个新字', { size: 34, on: true });
  n.show();
  const go = (upto, d) => { w.type(upto, d); n.to({ value: Math.min(upto, w.total) - 7 > 0 ? Math.round((Math.min(upto, w.total) - 7) * 200 / (w.total - 7)) : 0 }, d); };
  say('现在完整看一遍。开头是 ROMEO 冒号。', { '开头': () => go(7, 0.8) });
  say('之后每一个字，都是整个模型跑一遍，抽出来的。', { '之后': () => go(50, 3.2) });
  say('它写出了带逗号和分号的句子，每一行一个换行。', { '句子': () => go(90, 3.0) });
  say('又自己换了一个角色，名字大写，后面加冒号。', { '又自己': () => go(160, 3.4) });
  say('没人教过它英文拼写和剧本格式，这些都是它自己学会的。', { '没人': () => go(w.total, 3.0) });
  const p = big(960, 750, '只有约 35 万个参数，而且一个字母一个字母地写', { size: 38 });
  const q = label(960, 830, '浮点舍入可能略有不同，你的电脑写出的句子可能不一样', { size: 34 });
  say('别忘了，它只有大约 35 万个参数，还是一个字母一个字母写的。', { '35 万': () => p.show() });
  say('在你的电脑上，浮点舍入可能略有不同，写出的句子也可能不一样。', { '舍入': () => q.show() });
});

// ------------------------------------------------------------------ 23
scene('一个很浪费的地方', () => {
  heading('每写一个字，前面全部重新算', { on: true });
  const c = number(960, 270, 196879, { size: 80, color: RED[0] }), cl = label(960, 340, '周期 / 字（200 个字都一样）', { size: 34 });
  say('最后看一个数字：每写一个字，都要 196879 个周期。', { '196879#1': () => { c.show(); cl.show(); } });
  const X = i => 390 + i * 100;
  const k = Array.from({ length: 12 }, (_, i) => box(X(i), 540, 90, 90, i < 10 ? 'K V' : '', GRAY, { size: 30, r: 6 }));
  const kl = label(960, 450, '示意：每一格是一个字的 K 和 V', { size: 32 });
  say('写第 51 个字时，前 50 个字的 K 和 V，和上一次完全相同。', { '前 50': () => { kl.show(); showAll(k.slice(0, 10), 0.08); }, '完全相同': () => k.slice(0, 10).forEach((b, i) => { paint(b, GOLD); b.pop(i * 0.06); }) });
  say('可是我们还是老老实实，全部重算。', { '全部重算': () => k.slice(0, 10).forEach((b, i) => { b.to({ fill: RED[1], stroke: RED[0] }, 0.2, i * 0.1).pop(i * 0.1); }) });
  const nx = box(960, 760, 800, 120, '第 20 章：KV cache', SPM, { size: 50, solid: true });
  say('下一章的 KV cache，就是来解决它的。', { 'KV': () => nx.show().pop() });
});

// ------------------------------------------------------------------ 24
mistakesScene('做这一章，有几个坑很容易踩。', [
  ['接在一起的张量用不同的 scale', '某几个头被放大或缩小', '第一，接在一起的张量用了不同的 scale，有些头会被放大或缩小。', '放大'],
  ['第一个头写完，就当整块好了', '读到还没算完的头；内存被提早让出', '第二，以为第一个头写完就好了，结果读到还没算完的数据。', '读到'],
  ['移动 bias 时，没检查来自 softmax', '每行加起来不是 1，答案错', '第三，移 bias 时没检查 softmax，每行不是 1，答案就错。', '每行'],
  ['补 0 之后，读最后一行', '读到空位的分数', '第四，补了 0 之后读最后一行，读到的是空位的分数。', '读到'],
]);

// ------------------------------------------------------------------ 25
quizScene(() => {
  heading('考考你', { on: true });
  const q = big(960, 280, 'Q 是 [64, 96]，4 个头，头 2 的 view', { size: 44, on: true });
  const q2 = big(960, 370, '它的第 10 行，从第几个字节开始？', { size: 44, on: true, color: MXU[0] });
  const bars = [0, 1, 2, 3].map(i => box(444 + i * 344, 500, 344, 90, '头 ' + i, HC[i], { size: 40, r: 4, on: true }));
  say('考考你。头 2 的 view，第 10 行从第几个字节开始？行和头都从 0 数。');
  return { bars };
}, ({ bars }) => {
  bars.forEach((b, i) => { if (i !== 2) b.to({ o: 0.35 }, 0.3); });
  const a = big(960, 640, 'offset = 2 × 24 = 48　　stride = 96', { size: 46 });
  const b = big(960, 760, '48 + 10 × 96 = 1,008', { size: 64, color: SPM[0] });
  say('起点是 2 乘 24，等于 48，步幅是 96。', { '48#1': () => a.show() });
  say('第 10 行就是 48 加 10 乘 96，答案是 1008。', { '48 加': () => b.show(), '1008#1': () => b.pop() });
});

// ------------------------------------------------------------------ 26
summaryScene([
  ['查表和抽签留给 CPU，中间全在芯片上', '第一，查表和抽签留给 CPU，中间全部在芯片上。'],
  ['Slice 和 Concat 可以是 view：只算地址', '第二，切开和接起来可以是 view，只算地址，不搬数据。'],
  ['接在一起：共用内存、共用 scale', '第三，接在一起的张量，要共用内存，也共用 scale。'],
  ['每行比例和为 1：V 的 bias 可以后移', '第四，每行比例加起来是 1，所以 bias 能往后移。'],
  ['几个简单的 pass 反复合作，完成复杂改写', '第五，几个简单的优化反复合作，能完成复杂的改写。'],
], ['下一章：KV cache', '下一章，我们用 KV cache，让它不再重复劳动。']);
