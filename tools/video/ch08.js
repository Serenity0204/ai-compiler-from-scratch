// Chapter 08: memory planning.
// uses: steps/ch08_memory/memory_planner.h, steps/ch08_memory/memory_planner.cpp, steps/ch08_memory/images/ch08_cnn_plans.svg, ./build/ch08_memory
// code of: 79c28a3
'use strict';
window.CHAPTER = 'TinyNPU · 第 08 章 内存规划';
const DIR = 'steps/ch08_memory/', SRC = DIR + 'memory_planner.cpp', OUT = './build/ch08_memory';
const TOY = { A: [80, 0, 0, DMA], B: [16, 0, 2, GRAY], C: [80, 0, 1, SPM], D: [96, 1, 3, MXU], E: [96, 2, 2, VPU] };

opening(8, '内存规划', '决定每块数据，住在哪个地址', '大家好，这是第 08 章，内存规划。今天我们要决定，每一块数据住在哪个地址，把 112 KB 的需求，降到 28 KB。');

scene('为什么不用 malloc？', () => {
  heading('大小、出现的时间、消失的时间：编译时全部知道', { on: true });
  const a = box(480, 380, 640, 190, 'malloc / new', RED, { size: 52, mono: true, sub: '要用的时候，才跟系统要' }), b = box(1440, 380, 640, 190, '一整块 arena', SPM, { size: 52, sub: '编译时就排好每个位置', solid: true });
  say('一般的 C++ 程序，需要内存的时候，就用 new 或者 malloc，跟系统要。', { 'malloc': () => a.show() });
  say('AI 编译器通常不这样做。因为模型的每一个中间结果，有多大，什么时候出现，什么时候没用，编译的时候就全部知道了。');
  say('所以，只要一大块连续的内存，然后提前替每一块数据，决定一个位置，叫做偏移。', { '一大块': () => b.show() });
  const l = bullets(['执行的时候，零开销', '能找到比临时分配更好的方案', '加速器上，可能根本没有 malloc'], { x: 520, y: 590, gap: 100, size: 42, color: SPM });
  say('这样做，执行的时候零开销，还能找到更好的方案。而且加速器上面，可能根本就没有 malloc。', { '零开销': l.on(0), '更好的': l.on(1), '根本': l.on(2) });
});

scene('像安排会议室', () => {
  heading('时间不冲突，就可以共用同一间', { on: true });
  const R = (x, w, y, s, p) => box(x + w / 2, y, w - 8, 110, s, p, { size: 36, solid: true });
  text(260, 320, '会议室 1', { size: 40, weight: 600, on: true }); text(260, 480, '会议室 2', { size: 40, weight: 600, on: true });
  const h = ['9 点', '10 点', '11 点', '12 点', '13 点'].map((s, i) => text(420 + i * 320, 215, s, { size: 30, color: SOFT, on: true }));
  const m = [R(420, 320, 320, '甲组', DMA), R(740, 640, 320, '乙组', MXU), R(420, 640, 480, '丙组', SPM), R(1060, 640, 480, '丁组', VPU)];
  say('这就像安排会议室。每个会议，都知道时间和人数。时间不冲突的会议，就可以共用同一间。', { '每个会议': () => showAll(m, 0.35) });
  const t = text(960, 690, '4 场会议，只要 2 间会议室', { size: 52, weight: 700, color: MXU[0] });
  say('四场会议，只要两间会议室就够了。内存也是一样的道理。', { '两间': () => t.show() });
});

scene('生命周期', () => {
  heading('从被写入，到最后一次被读取', { on: true });
  const X = i => 400 + i * 330, S = ['conv1', 'relu1', 'conv2', 'add'].map((s, i) => box(X(i) + 165, 250, 310, 80, s, opPalette(s), { size: 34, solid: true, mono: true, on: true }));
  const life = (row, a, b, n, p) => [text(340, 390 + row * 110, n, { size: 40, mono: true, weight: 700, anchor: 'end' }), box((X(a) + X(b) + 330) / 2, 390 + row * 110, (b - a + 1) * 330 - 16, 76, n, p, { size: 34, r: 38 })];
  const A = life(0, 0, 1, 'a', DMA), B = life(1, 1, 3, 'b', MXU), C = life(2, 2, 3, 'c', SPM);
  say('第一步，叫做生命周期分析。一块数据活着的期间，是从被写入开始，到最后一次被读取为止。');
  say('a 是第一个卷积的结果。在下一步被 ReLU 读完，就没有用了。', { 'a 是': () => showAll(A) });
  say('b 是 ReLU 的结果。因为残差连接，它要一直活到最后的加法。', { 'b 是': () => showAll(B), '残差': () => B[1].pop() });
  say('c 是第二个卷积的结果，这时候 a 已经结束了。', { 'c 是': () => showAll(C) });
  const ar = arrow([[X(2) + 160, 645], [X(2) + 160, 700], [X(1) - 0, 700], [X(1), 435]], { color: RED[0], width: 6 }), t = text(960, 780, 'a 和 c 的时间不重叠 → 可以住同一个地址', { size: 48, weight: 700, color: SPM[0] });
  say('a 和 c 的时间没有重叠，所以，它们可以住在同一个地址。', { '重叠': () => { ar.to({ p: 1 }); t.show(); } });
});

scene('一行判断重叠', () => {
  const c = code(SRC, 'static bool alive_together', '^}', 160, 130, { size: 34, width: 1600 });
  c.show();
  say('要判断两块数据的时间，有没有重叠，只要一行代码。');
  say('意思是，a 开始的时候，b 还没结束。而且，b 开始的时候，a 也还没结束。', { 'a 开始': () => c.focus('return') });
  const d = code(DIR + 'memory_planner.h', 'struct MemBlock {', '^};', 160, 430, { size: 30, width: 1600 });
  say('规划器需要的信息，只有这么多。名字，大小，什么时候出生，什么时候结束，还有最后决定的位置。', { '名字': () => d.show().focus('name'), '大小': () => d.focus('int64_t size'), '出生': () => d.focus('int first'), '结束': () => d.focus('int last'), '位置': () => d.focus('offset') });
  d.unfocus();
  const t = text(960, 880, '它完全不知道什么是神经网络 → 同一个规划器，可以用两次', { size: 42, weight: 600, color: MXU[0] });
  say('发现了吗？它完全不知道什么是神经网络。所以同一个规划器，可以用两次。这一章安排主内存，下一章，安排片上的 SPM。', { '用两次': () => t.show() });
});

scene('像俄罗斯方块', () => {
  const m = memoryChart(560, 190, 800, 600, 4, 368, TOY, { title: '横轴是时间，纵轴是地址' });
  say('我们把它画成一张图。横轴是时间，纵轴是地址。');
  say('每一块数据，就是一个长方形。它的左右不能动，因为时间是固定的。只能上下移动，决定住在哪里。', { '长方形': () => { m.drop('D', 100); }, '上下': () => { m.boxes.D.to({ y: 420 }, 0.5).to({ y: 640 }, 0.7).to({ y: 500 }, 0.6); } });
  say('目标是，让整体的高度越低越好。是不是很像俄罗斯方块？', { '越低': () => { m.boxes.D.hide(); m.drop('D', 0, 0.1); m.drop('E', 96, 0.4); m.drop('A', 0, 0.7); m.drop('C', 96, 1.0); m.drop('B', 192, 1.3); } });
});

scene('策略一：完全不重复利用', () => {
  const m = memoryChart(160, 190, 760, 640, 4, 368, TOY, { title: 'naive' });
  say('我们来比较三种策略。这里有五块数据，A、B、C、D、E。');
  say('第一种最天真，每一块，都用新的地址，一个一个往上叠。', { '一个一个': () => ['A', 'B', 'C', 'D', 'E'].forEach((n, i) => m.drop(n, [0, 80, 96, 176, 272][i], i * 0.45)) });
  const t = text(1420, 400, '368', { size: 150, weight: 700, color: RED[0] }), u = text(1420, 520, '字节，全部加起来', { size: 42, color: SOFT });
  say('总共需要 368 个字节，也就是全部加起来。', { '368#1': () => { m.line(368); t.show(); u.show(); } });
});

scene('策略二：按照时间，先来先放', () => {
  const m = memoryChart(160, 190, 760, 640, 4, 368, TOY, { title: 'first-fit' });
  say('第二种，按照出现的先后，一个一个放进最低的空位。');
  say('A、B、C 先出现，占住了最下面。', { 'A': () => { m.drop('A', 0); m.drop('B', 80, 0.4); m.drop('C', 96, 0.8); } });
  const g = box(160 + 285, 190 + 640 - 80 * 640 / 368 / 2, 186, 80 * 640 / 368 - 6, '80', RED, { size: 34, dash: '12 8' }), t1 = text(1000, 330, 'A 结束后，留下 80 的空位', { size: 42, anchor: 'start' }), t2 = text(1000, 420, '但是 D 需要 96，差一点点', { size: 42, anchor: 'start', color: RED[0], weight: 600 });
  say('等到 A 结束，留下 80 的空位。可是 D 需要 96，差一点点，塞不进去。', { '留下': () => { g.show(); t1.show(); }, 'D 需要': () => t2.show() });
  say('所以 D 和 E，只能叠到最上面。结果还是 368，一点都没省到。', { 'D 和': () => { g.hide(); m.drop('D', 176); m.drop('E', 272, 0.4); }, '368#1': () => m.line(368) });
  const f = text(1000, 580, '碎片化 fragmentation', { size: 54, weight: 700, anchor: 'start', color: MXU[0] }), f2 = text(1000, 660, '总空间够，但是被切碎了，用不了', { size: 40, anchor: 'start', color: SOFT });
  say('总空间其实是够的，但是被切碎了，用不了。这种情况，叫做碎片化。', { '碎片化': () => { f.show(); f2.show(); } });
});

scene('策略三：先放大的', () => {
  const m = memoryChart(160, 190, 760, 640, 4, 368, TOY, { title: 'greedy-by-size' });
  say('第三种，先放最大的，再放小的。');
  say('最大的是 D 和 E，先放。', { 'D 和': () => { m.drop('D', 0); m.drop('E', 96, 0.4); } });
  say('然后是 A。它在 D 出现之前就结束了，所以可以住在同一个地址。', { 'A': () => m.drop('A', 0) });
  say('C 也一样，和 E 共用。最后，小小的 B，叠在最上面。', { 'C': () => m.drop('C', 96), 'B': () => m.drop('B', 192) });
  const t = text(1420, 340, '208', { size: 150, weight: 700, color: SPM[0] }), u = text(1420, 460, '字节，少了 43%', { size: 42, color: SOFT });
  say('总共只要 208 个字节，少了 43%。', { '208#1': () => { m.line(208); t.show(); u.show(); } });
  const s = text(1420, 640, '装行李箱：先放鞋子和大衣', { size: 42, weight: 600 }), s2 = text(1420, 710, '袜子最后随便塞', { size: 42, weight: 600 });
  say('就像装行李箱。先放鞋子和大衣，小小的袜子，最后随便塞就好。', { '鞋子': () => s.show(), '袜子': () => s2.show() });
});

scene('代码：找最低的空位', () => {
  const c = code(SRC, 'int64_t candidate = 0;', 'return candidate;', 60, 100, { size: 26, width: 1800 });
  c.show();
  say('三种策略的核心，是同一个函数，找出最低的空位。');
  say('从地址 0 开始，往上看。', { '从地址': () => c.focus('int64_t candidate') });
  say('在碰到下一个障碍物之前，放得下吗？放得下，就是这里。', { '放得下': () => c.focus('break;') });
  say('放不下，就跳到障碍物的上面，继续看。', { '跳到': () => c.focus('candidate = std::max') });
  const X = v => 200 + v * 5.4, o = [[0, 96], [160, 200]].map(([a, b]) => box((X(a) + X(b)) / 2, 590, X(b) - X(a), 90, `${a}–${b}`, GRAY, { size: 32, r: 4, mono: true })), n = box(X(40), 720, 80 * 5.4, 80, '80', MXU, { size: 36, r: 4, solid: true });
  svg('line', { x1: 200, x2: 1760, y1: 640, y2: 640, stroke: LINE, 'stroke-width': 4 });
  say('手算一次。障碍物有两个，我们想放大小是 80 的一块。', { '障碍物': () => showAll(o), '想放': () => n.show() });
  say('从 0 开始，撞到第一个，跳到 96。', { '撞到': () => n.to({ x: X(136) }, 0.6) });
  say('96 加 80，等于 176，又撞到第二个，再跳到 200。', { '又撞到': () => n.to({ x: X(240) }, 0.6) });
  const t = text(960, 850, '200 → 对齐到 16 的倍数 → 208', { size: 46, mono: true, weight: 700, color: SPM[0] });
  say('最后，对齐到 16 的倍数，答案是 208。因为硬件一次读 16 个字节，起点要对齐。', { '对齐': () => { t.show(); n.to({ x: X(248) }, 0.3); } });
});

scene('差别只在顺序', () => {
  const c = code(SRC, 'if (strategy == MemStrategy::GreedyBySize) {', '^  }', 110, 180, { size: 31, width: 1700 });
  c.show();
  say('那三种策略，差别在哪里呢？只在放置的顺序。先放大的，就是多做一次排序。', { '排序': () => c.focus('std::stable_sort') });
  const t = text(960, 560, 'stable_sort：一样大的，保持原来的顺序', { size: 46, weight: 600 });
  say('这里特别用了 stable sort。一样大的，会保持原来的顺序。', { 'stable': () => t.show() });
  const u = text(960, 680, '同样的输入，每次编译都得到同样的结果', { size: 46, weight: 700, color: SPM[0] });
  say('这样每一次编译，结果都相同。编译器的输出，必须是可以重现的，不然出了问题，根本没有办法查。', { '相同': () => u.show() });
});

scene('怎么知道已经够好？', () => {
  heading('下界：无论如何，至少要这么多', { on: true });
  say('208，已经是最好的吗？要找到真正的最佳解，是非常困难的问题。块一多，就没有已知的快速方法。');
  say('但是，我们可以算出一个下界。');
  const B = [['时刻 0', 'A + B + C', 176], ['时刻 1', 'B + C + D', 192], ['时刻 2', 'B + D + E', 208], ['时刻 3', 'D', 96]], b = B.map(([n, s, v], i) => [bar(500, 290 + i * 100, 1000, v, 208, i === 2 ? RED : GRAY.map((c, k) => k ? c : '#94A3B8'), { label: n, h: 70, size: 36 }), text(1530, 290 + i * 100, s, { size: 36, mono: true, anchor: 'start' })]);
  say('看每一个时刻，把活着的数据全部加起来。', { '每一个': () => b.forEach(([x, y], i) => { x.grow(0.6); y.show(0.3, i * 0.2); }) });
  say('最大的那个数，就是无论如何，都至少要这么多。在这里，是 208。', { '最大': () => b[2][1].pop(), });
  const t = text(960, 760, '我们的结果 208 = 下界 208 → 就是最佳解', { size: 52, weight: 700, color: SPM[0] });
  say('我们的结果，刚好等于下界。这就证明了，它是最佳解，不用再找了。', { '刚好': () => t.show() });
  say('用下界来评价自己，是一个很值得学的习惯。');
});

scene('代码：下界', () => {
  const c = code(SRC, 'for (const MemBlock& at : blocks) {', '^  }', 60, 120, { size: 28, width: 1800 });
  c.show();
  say('下界的代码，也很短。');
  say('最高的地方，只可能出现在，某一块数据刚刚出生的时候。所以只要检查这些时刻。', { '刚刚出生': () => c.focus('for (const MemBlock& at') });
  say('在那个时刻，把所有活着的数据加起来。', { '活着的': () => c.focus('if (b.first <= at.first') });
  say('最后留下最大的。', { '最大的': () => c.focus('worst = std::max') });
  c.unfocus();
  const t = text(960, 720, '下界本身，有时候也达不到', { size: 48, weight: 700, color: DMA[0] });
  say('要注意的是，下界本身，有时候也达不到。所以如果结果比下界大，不一定代表还有更好的摆法。', { '达不到': () => t.show() });
  const u = text(960, 820, '等于下界 → 一定最佳　　　大于下界 → 不知道', { size: 42, weight: 600 });
  say('等于下界，就一定是最佳。大于下界，那就不知道了。', { '等于': () => u.show() });
});

scene('跑起来：真正的 CNN', () => {
  heading('CNN 的中间结果，需要多少内存？', { on: true });
  const g = (y, n) => text(230, y, n, { size: 42, weight: 700, anchor: 'start' });
  const a = g(250, '没有融合'), a1 = bar(560, 330, 1100, 112192, 112192, RED, { label: '不重复利用', unit: ' 字节', h: 72, size: 34 }), a2 = bar(560, 420, 1100, 37632, 112192, SPM, { label: '先放大的', unit: ' 字节', h: 72, size: 34 });
  say('来看真正的 CNN。没有融合的时候，完全不重复利用，需要 112 KB。', { '没有融合': () => a.show(), '112#1': () => a1.grow() });
  say('用先放大的策略，只要 37 KB 多一点。', { '37#1': () => a2.grow() });
  const b = g(560, '先融合'), b1 = bar(560, 640, 1100, 30656, 112192, RED, { label: '不重复利用', unit: ' 字节', h: 72, size: 34 }), b2 = bar(560, 730, 1100, 28224, 112192, SPM, { label: '先放大的', unit: ' 字节', h: 72, size: 34 });
  say('如果先做上一章的融合，再来规划，只要 28 KB。', { '融合': () => { b.show(); b1.grow(); }, '28#1': () => b2.grow() });
  const t = text(960, 860, '两次都等于下界：最佳解', { size: 46, weight: 700, color: SPM[0] });
  say('两次都等于下界，也就是最佳解。', { '下界': () => t.show() });
  say('有趣的是，融合之后，就算不重复利用，也只要 30 KB。优化之间会互相影响，所以第 14 章，我们会把它们一个一个打开来测量。', { '30#1': () => {} });
});

scene('编译器画出来的图', () => {
  const f = figure(DIR + 'images/ch08_cnn_plans.svg', { w: 1650 });
  f.show();
  say('这张图，是编译器自己画出来的。每一个长方形，就是一份中间结果。');
  say('左边完全不重复利用，叠得非常高。右边先放大的，压得又低又紧。', { '左边': () => f.spot('naive    112,192 B'), '右边': () => f.clear() });
  say('你可以看到，有一块特别长，那是第一个 ReLU。因为残差连接，它活得特别久。');
});

scene('对齐是什么？', () => {
  heading('起点都取 16 的倍数', { on: true });
  const X = i => 180 + i * 40, c = Array.from({ length: 39 }, (_, i) => box(X(i), 330, 38, 90, '', GRAY, { r: 2, sw: 1.5, on: true })), m = [0, 16, 32].map(i => text(X(i), 250, i, { size: 34, mono: true, weight: 700, on: true, color: MXU[0] }));
  say('刚才提到了对齐，这里再说清楚一点。我们的硬件，一次会读 16 个字节，而且是从 16 的倍数开始读。');
  say('如果一块数据，从第 10 个字节开始放，就会跨过两段，要读两次。', { '第 10': () => c.slice(10, 26).forEach(e => paint(e, RED)), '两次': () => m[1].pop() });
  say('如果从 16 开始放，刚好读一次就够了。', { '16 开始': () => { c.slice(10, 16).forEach(e => paint(e, GRAY)); c.slice(16, 32).forEach(e => paint(e, SPM)); } });
  const t = text(960, 540, 'align_up(200, 16) = 208', { size: 56, mono: true, weight: 700 }), u = text(960, 660, '代价：中间会浪费几个字节', { size: 42, color: SOFT });
  say('所以，我们把每一个起点，都往上取到 16 的倍数。例如 200，就变成 208。', { '200#1': () => t.show() });
  say('代价是，中间会浪费几个字节。但是和多读一次相比，非常划算。', { '浪费': () => u.show() });
});

scene('不相信任何人的检查', () => {
  const c = code(SRC, 'void verify_memory_plan', '^}', 60, 110, { size: 25, width: 1800 });
  c.show();
  say('最后还有一个检查函数。它完全不管规划器是怎么想的，只看结果。');
  say('它走过每一对数据，问两个问题。', { '每一对': () => c.focus('for (size_t i', 'for (size_t j') });
  say('地址有没有重叠？', { '地址': () => c.focus('bool share_space') });
  say('时间也重叠吗？如果两个都是，就一定有错，立刻停下来报告。', { '时间': () => c.focus('check(!(alive', 'overlap') });
  const t = text(960, 780, '只要 5 行，却能抓到最难查的错误', { size: 48, weight: 700, color: SPM[0] });
  say('这个函数非常短，但是可以抓到最难查的那种错误。写检查，永远比写规划器简单。', { '最难查': () => t.show() });
});

scene('原地计算', () => {
  heading('输出，可以直接写在输入的位置上吗？', { on: true });
  const A = cells(330, 300, ['-3', '5', '-1', '8', '2', '-6'], { w: 210, h: 110, pal: DMA, size: 48, mono: true }), B = [0, 5, 0, 8, 2, 0].map((v, i) => box(330 + i * 210 + 105, 300, 210, 110, v, VPU, { size: 48, mono: true, r: 6, solid: true })), n = text(300, 300, 'Relu', { size: 44, weight: 700, anchor: 'end', mono: true });
  say('再想一个有趣的问题。有没有可能，输出直接写在输入的位置上，连一格新的内存都不用？');
  say('ReLU 可以。第几个输出，只需要第几个输入。写完以后，就再也不需要它了。', { 'ReLU': () => { n.show(); showAll(A, 0.05); }, '写完': () => showAll(B, 0.25) });
  const C = cells(330, 560, ['1', '2', '3', '4', '5', '6'], { w: 210, h: 110, pal: DMA, size: 48, mono: true }), m = text(300, 560, 'Conv', { size: 44, weight: 700, anchor: 'end', mono: true }), w = box(330 + 210 * 1.5, 560, 640, 126, '', RED, { r: 10, sw: 8 }); w.node.firstChild.setAttribute('fill-opacity', 0);
  say('卷积就不行。每一个输出，都需要附近一圈的输入。', { '卷积': () => { m.show(); showAll(C, 0.05); }, '附近': () => w.show() });
  const x = text(960, 720, '写掉第 2 格，算第 3 个输出时就读到错的数字', { size: 42, weight: 600, color: RED[0] });
  say('如果提早盖掉，就会害到下一个输出。', { '盖掉': () => { paint(C[1], RED); w.to({ x: 330 + 210 * 2.5 }, 0.6); x.show(); } });
  const y = text(960, 830, '下一章的 tile 里，Relu 与 Add 都是原地计算', { size: 38, color: SOFT });
  say('下一章，在片上的内存里面，ReLU 和加法，就都是原地计算的。', { '原地': () => y.show() });
});

scene('同一个想法，用在很多地方', () => {
  heading('大小 + 开始 + 结束 → 位置', { on: true });
  const r = [['DRAM 的中间结果', '时间 = 第几组运算', '这一章', DMA], ['SPM 的缓冲区', '时间 = 第几个 tile', '下一章', SPM], ['CPU 的寄存器分配', '时间 = 第几条指令', '一般的编译器', MXU]].map(([a, b, c, p], i) => [box(480, 320 + i * 170, 560, 120, a, p, { size: 42, solid: true }), text(820, 320 + i * 170, b, { size: 42, anchor: 'start' }), text(1720, 320 + i * 170, c, { size: 36, anchor: 'end', color: SOFT })]), on = i => () => showAll(r[i]);
  say('这个想法，可以用在很多地方。只要知道大小、开始和结束，就能决定位置。');
  say('这一章，安排的是主内存里的中间结果，时间的单位，是第几组运算。', { '主内存': on(0) });
  say('下一章，安排片上内存的缓冲区，时间的单位，是第几块。', { '片上': on(1) });
  say('就连一般的 C++ 编译器，在分配寄存器的时候，用的也是同样的生命周期分析。', { '寄存器': on(2) });
  say('所以学会这一个想法，你就看懂了编译器里，很大的一块。');
});

mistakesScene('接着看四个常见的错误。', [
  ['生命周期少算了一步', '输出盖掉了还在读的输入', '第一个，生命周期少算了一步。结果，输出盖掉了还在读的输入。', '输出盖掉'],
  ['忘了模型的输出', '还没读结果，就被别人覆盖；要活到最后', '第二个，忘了模型的输出。它必须活到最后，否则还没读到结果，就被别人覆盖了。', '还没读到'],
  ['相信规划器，不做检查', '用独立的函数，逐对检查时间和地址', '第三个，太相信规划器。内存的错误，很难从结果反推。所以我们写了一个独立的检查函数，不相信任何人，重新检查每一对。', '独立'],
  ['只看大小，不看时间', '数据互相覆盖，结果随机错误', '第四个，只看大小，不看时间。数据会互相覆盖，结果是随机的错误，今天对，明天错。', '互相覆盖'],
]);

quizScene(() => {
  heading('用「先放大的」来放：总共要多少？下界是多少？', { on: true });
  const m = memoryChart(200, 260, 700, 520, 4, 160, { P: [64, 0, 1, DMA], Q: [32, 1, 2, SPM], R: [64, 2, 3, MXU] });
  const l = [['P　64', '时刻 0–1', DMA], ['Q　32', '时刻 1–2', SPM], ['R　64', '时刻 2–3', MXU]].map(([a, b, p], i) => box(1400, 330 + i * 150, 560, 120, a, p, { size: 44, sub: b }));
  showAll(l);
  say('来做一题。P 是 64，活在时刻 0 到 1。Q 是 32，时刻 1 到 2。R 是 64，时刻 2 到 3。用先放大的策略，总共要多少？');
  return m;
}, m => {
  say('先放 P 和 R。它们的时间不重叠，所以都住在地址 0。', { 'P 和': () => { m.drop('P', 0); m.drop('R', 0, 0.4); } });
  say('再放 Q。它和两个都重叠，只好放在 64。总共 96。', { 'Q': () => m.drop('Q', 64), '96#1': () => m.line(96) });
  const t = text(1400, 800, '下界：64 + 32 = 96 → 最佳解', { size: 42, weight: 700, color: SPM[0] });
  say('下界呢？时刻 1，是 64 加 32，也是 96。所以，这就是最佳解。', { '64 加': () => t.show() });
});

summaryScene([
  ['大小和时间，编译时都知道 → 提前排好', '总结一下。编译的时候，就知道所有的大小和时间，所以可以提前排好地址。'],
  ['生命周期不重叠 → 共用地址', '生命周期不重叠，就可以共用地址。'],
  ['先放大的，减少碎片化', '先放大的，再放小的，可以减少碎片化。'],
  ['用下界评价结果，用独立的检查保证正确', '用下界评价结果，用独立的检查，保证正确。'],
], ['下一章：切块（tiling）', '下一章，我们要面对另一个问题。如果数据，比整个片上内存还要大，该怎么办？']);
