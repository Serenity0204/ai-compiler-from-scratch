// Chapter 04: graph optimizations.
// uses: steps/ch04_passes/images/ch04_layout.svg, steps/ch04_passes/passes.cpp, ./build/ch04_passes
'use strict';
window.CHAPTER = 'TinyNPU · 第 04 章 图优化';
const DIR = 'steps/ch04_passes/', SRC = DIR + 'passes.cpp';

opening(4, '图优化', '让图更短，答案不变', '大家好，这是第 04 章，图优化。今天我们要动手改写这张图，把 CNN 从 22 个运算，缩减到 17 个，而且答案不变。');

scene('为什么要改写图？', () => {
  heading('训练框架的图，是为了「方便训练」', { on: true });
  const a = chain(['Conv', 'BatchNorm', 'Relu', 'Dropout', 'Gemm'], 290, 335, 330, { w: 260, h: 100, size: 36, pal: n => n[0] === 'B' || n[0] === 'D' ? RED : opPalette(n) });
  a.show();
  say('训练框架产生的图，是为了方便训练，而不是方便执行。里面有很多东西，可以省掉。', { '省掉': () => { a.boxes[1].pop(); a.boxes[3].pop(0.2); } });
  const b = chain(['Conv', 'Relu', 'Gemm'], 625, 335, 560, { w: 260, h: 100, size: 36 });
  say('图优化，就是把它改写得更短、更好，但是答案不能变。', { '更短': () => b.show() });
  const t = text(960, 730, '越抽象的层次，越容易做大幅度的改动', { size: 46, weight: 700, color: MXU[0] });
  say('为什么要在这么前面做？因为这个时候，我们看到的还是卷积和 BatchNorm，而不是几百条指令。越抽象的层次，越容易做大幅度的改动。', { '越抽象': () => t.show() });
  say('如果等到变成指令以后，才想把 BatchNorm 消掉，就几乎不可能了。');
});

scene('什么是 pass？', () => {
  const c = box(960, 230, 1200, 110, 'bool constant_fold(Graph& g);　// 有改动就返回 true', MXU, { size: 36, mono: true });
  say('编译器里，每一个改写图的函数，叫做一个 pass。它把整张图扫过一遍，有改动，就返回 true。', { 'pass': () => c.show() });
  const n = ['删恒等', '常量折叠', 'CSE', 'DCE', 'BatchNorm', '布局转换'], b = n.map((s, i) => box(230 + i * 292, 500, 230, 120, s, [GRAY, SPM, VPU, DMA, MXU, GOLD][i], { size: 36 })), l = n.slice(1).map((_, i) => arrow([[230 + i * 292 + 118, 500], [230 + i * 292 + 172, 500]], { width: 5, head: 16 }));
  say('编译器不是一个巨大的函数，而是很多个小小的 pass，排成一列。', { '很多个': () => { showAll(b, 0.15); l.forEach((x, i) => x.to({ p: 1 }, 0.2, 0.2 + i * 0.15)); } });
  const t = text(960, 720, '每个只做一件事：容易写、容易测、容易重新组合', { size: 44, weight: 600 });
  say('每一个只做一件事。这样容易写，容易测试，也容易重新组合。', { '只做一件事': () => t.show() });
});

scene('① 删掉恒等运算', () => {
  heading('先改接线，再删节点', { on: true });
  const c = chain(['Relu', 'Dropout', 'Gemm'], 520, 440, 330, { w: 280, h: 110, size: 42, pal: n => n[0] === 'D' ? GRAY : opPalette(n) }); c.show();
  say('先来看四个打扫房间的 pass。第一个，删掉什么都不做的运算。比如 Dropout，它在推理的时候，就是原封不动。', { 'Dropout': () => c.boxes[1].pop() });
  const by = arrow([[520, 270], [520, 225], [1400, 225], [1400, 270]], { color: MXU[0], width: 7 });
  say('做法是，凡是用到它输出的人，都改用它的输入。', { '改用': () => { c.links.forEach(l => l.hide()); by.to({ p: 1 }, 0.8); } });
  say('然后，把它删掉。', { '删掉': () => c.boxes[1].hide() });
  const k = code(SRC, 'if (g.nodes[i].op == OpKind::Identity) {', 'erase_node(g', 260, 480, { size: 28, width: 1400 });
  k.show();
  say('代码只有两行。先改接线，再删节点。', { '改接线': () => k.focus('replace_all_uses'), '删节点': () => k.focus('erase_node') });
  say('请记住这个动作，几乎所有的 pass，都是用这个基本招式。');
});

scene('② 常量折叠', () => {
  heading('输入都是常量，就在编译时算好', { on: true });
  const a = box(480, 290, 260, 100, '[1, 2]', DMA, { size: 44, mono: true }), b = box(480, 450, 260, 100, '[3, 4]', DMA, { size: 44, mono: true }), p = box(960, 370, 260, 110, 'Add', VPU, { size: 44, solid: true, mono: true }), r = box(1440, 370, 260, 100, '[4, 6]', SPM, { size: 44, mono: true }), l = [arrow([[612, 290], [826, 350]]), arrow([[612, 450], [826, 390]]), arrow([[1092, 370], [1306, 370]])];
  say('第二个，常量折叠。如果一个运算的输入，全部都是常量，那结果在编译的时候，就能算出来。', { '全部': () => { a.show(); b.show(); p.show(); l[0].to({ p: 1 }); l[1].to({ p: 1 }); }, '算出来': () => { l[2].to({ p: 1 }); r.show(); } });
  say('运算消失了，只留下一个新的常量。', { '消失': () => { [a, b, p].forEach(e => e.hide()); l.forEach(e => e.hide()); r.to({ x: 960 }, 0.7); } });
  const k = code(SRC, 'Tensor result = eval_node(g, n, args);', 'erase_node(g', 260, 540, { size: 30, width: 1400 });
  k.show();
  say('要怎么算呢？直接请上一章的解释器帮忙。', { '解释器': () => k.focus('eval_node') });
  say('所以，我们不必为每一种运算，都写一套折叠的规则。这是有解释器的额外好处。');
});

scene('③ 公共子表达式', () => {
  heading('CSE：同样的事，不要做两次', { on: true });
  const x = box(300, 340, 160, 90, 'x', GRAY, { size: 42, mono: true, r: 45 }), a = box(740, 260, 280, 100, 'Relu a', VPU, { size: 40, solid: true, mono: true }), b = box(740, 430, 280, 100, 'Relu b', VPU, { size: 40, solid: true, mono: true }), d = box(1260, 340, 280, 100, 'Add', VPU, { size: 40, solid: true, mono: true });
  const l = [arrow([[382, 330], [596, 265]]), arrow([[382, 350], [596, 425]]), arrow([[882, 265], [1116, 325]]), arrow([[882, 425], [1116, 355]])];
  [x, a, b, d].forEach(e => e.show()); l.forEach(e => e.to({ p: 1 }));
  say('第三个，叫做公共子表达式消除，简称 CSE。意思是，同样的计算做了两次，就只留一次。');
  const n = arrow([[882, 285], [1116, 352]], { color: MXU[0], width: 6 });
  say('这里两个 ReLU，都在算同一个 x。所以把 b 删掉，用到 b 的人，全部改用 a。', { 'b 删掉': () => { b.hide(); l[1].hide(); l[3].hide(); }, '改用': () => n.to({ p: 1 }) });
  const f = box(960, 600, 1200, 110, '指纹 = 运算种类 + 输入编号 + 所有设定', MXU, { size: 44 });
  say('怎么知道两个计算是同样的？为每个运算，产生一个指纹。运算的种类，输入的编号，再加上所有的设定。', { '指纹': () => f.show() });
  say('指纹一样，就是同一件事。');
  const s = text(960, 760, 'SSA：编号相同，内容就一定相同', { size: 46, weight: 700, color: SPM[0] });
  say('这里 SSA 帮了大忙。因为值永远不会被改掉，所以编号相同，内容就一定相同，不需要再检查别的。', { 'SSA': () => s.show() });
});

scene('代码：指纹', () => {
  const c = code(SRC, 'static std::string cse_key', '^}', 60, 80, { size: 24, width: 1800, lead: 1.42 });
  c.show();
  say('来看代码。指纹，就是把所有的东西，接成一个字符串。');
  say('先放运算的种类，再放每个输入的编号。', { '种类': () => c.focus('op_name'), '编号': () => c.focus('n.inputs') });
  say('然后是所有的设定。窗口大小，步长，补边，还有布局。', { '所有的设定': () => c.focus('n.attrs.kernel', 'n.attrs.eps') });
  say('像 alpha 和 axis，是进阶篇的运算才有的设定。每增加一种设定，就一定要加进指纹里，不然两个不同的运算，会被当成同一个。', { 'alpha': () => c.focus('n.attrs.alpha'), 'axis': () => c.focus('n.attrs.axis'), '不然': () => c.unfocus() });
  const d = code(SRC, 'if (it == seen.end()) {', 'erase_node(g', 60, 540, { size: 24, width: 1800, lead: 1.5 });
  d.show();
  say('接着用一本字典，记住看过的指纹。第一次看到，就记下来。', { '记下来': () => d.focus('seen[key]') });
  say('第二次看到，就改接线，再删节点。又是那个基本招式。', { '改接线': () => d.focus('replace_all_uses', 'erase_node') });
});

scene('④ 死代码消除', () => {
  heading('DCE：没人要的结果，不用算', { on: true });
  const c = chain(['Relu', 'Gemm', 'Softmax'], 420, 420, 300, { w: 280, h: 100, size: 40 }), o = box(1640, 300, 260, 100, '没有人用', GRAY, { size: 36, dash: '10 8' }), out = box(840, 480, 280, 90, '输出', SPM, { size: 40 }), l = arrow([[420, 355], [420, 480], [694, 480]]);
  c.show(); o.show(0.3, 0.4); out.show(); l.to({ p: 1 });
  say('第四个，死代码消除，简称 DCE。结果没有人用的运算，就不用算。');
  say('这里的 Softmax，没有人用它的结果，所以删掉。', { '删掉': () => { c.boxes[2].hide(); c.links[1].hide(); o.to({ x: 1260 }, 0.5); } });
  say('删掉以后，前面的 Gemm，也变得没有人用了。所以继续删。', { '继续删': () => { c.boxes[1].hide(); c.links[0].hide(); o.hide(); } });
  const k = code(SRC, 'for (int i = static_cast<int>(g.nodes.size()) - 1', 'if (g.users_of(out).empty()', 160, 600, { size: 30, width: 1600 });
  say('发现了吗？要从后面往前面扫，这样走一遍，就能把一整串都清干净。', { '从后面': () => k.show().focus('for (int i') });
});

scene('把 BatchNorm 揉进卷积', () => {
  heading('两条直线接在一起，还是一条直线', { on: true });
  const a = box(560, 280, 480, 130, 'Conv2D', MXU, { size: 44, solid: true, mono: true, sub: 'w · x + b' }), b = box(1360, 280, 480, 130, 'BatchNorm', GOLD, { size: 44, mono: true, sub: 'k · (y − mean) + β' }), l = arrow([[805, 280], [1115, 280]]);
  a.show(); b.show(); l.to({ p: 1 });
  say('接下来是最漂亮的一个。上一章说过，推理的时候，BatchNorm 只是乘一个数，再加一个数。');
  say('而卷积呢？也是乘上权重，再加上 bias。两条直线接在一起，还是一条直线。', { '卷积': () => a.pop(), '两条': () => b.pop() });
  const f1 = text(960, 450, 'k · (w·x + b − mean) + β', { size: 50, mono: true }), f2 = text(960, 560, '= (k·w) · x  +  ( k·(b − mean) + β )', { size: 50, mono: true, weight: 700, color: MXU[0] });
  say('我们把式子写出来，再展开。x 前面的部分，就是新的权重。后面剩下的，就是新的 bias。', { '写出来': () => f1.show(), '展开': () => f2.show() });
  const c = box(960, 720, 820, 130, '一个新的 Conv2D', MXU, { size: 48, solid: true });
  say('这些全部都是常量，所以编译的时候就能算好。两个运算，变成一个。', { '变成一个': () => c.show() });
  say('运行的时候，少一个运算，少搬一次数据，答案却完全一样。');
});

scene('手算一次', () => {
  heading('w = 2，b = 1，k = 0.5，mean = 3，β = 4', { on: true });
  const T = (x, y, s, o) => text(x, y, s, Object.assign({ size: 46, mono: true }, o));
  const a = T(960, 280, '新 w = 0.5 × 2 = 1'), b = T(960, 370, '新 b = 0.5 × (1 − 3) + 4 = 3');
  say('用真实的数字来验证。新的权重，是 0.5 乘 2，等于 1。', { '0.5#1': () => a.show() });
  say('新的 bias，是 1 减 3，乘 0.5，再加 4，等于 3。', { '1 减#1': () => b.show() });
  const h = T(960, 510, '拿 x = 10 来试', { weight: 600 }), o = T(960, 610, '原本：(2×10 + 1 − 3) × 0.5 + 4 = 13', { color: SOFT }), n = T(960, 710, '新的：1×10 + 3 = 13', { weight: 700, color: SPM[0] });
  say('拿 x 等于 10 来试试看。原本要算两步，得到 13。', { '试试看': () => h.show(), '原本': () => o.show() });
  say('新的卷积，10 加 3，也是 13。完全一样。', { '10 加#1': () => n.show().pop(0.6) });
});

scene('什么时候不能做？', () => {
  heading('合法吗？划算吗？', { on: true });
  const c = box(480, 330, 300, 110, 'Conv', MXU, { size: 44, solid: true, mono: true }), b = box(1040, 250, 320, 110, 'BatchNorm', GOLD, { size: 40, mono: true }), o = box(1040, 430, 320, 110, '别人', RED, { size: 44 }), l = [arrow([[634, 320], [876, 260]]), arrow([[634, 345], [876, 420]], { color: RED[0], width: 7 })];
  c.show(); b.show(); l[0].to({ p: 1 });
  say('但是，有一种情况不能这样做。如果卷积的结果，还有别人在用，改掉权重，就会害到那个人。', { '别人': () => { o.show(); l[1].to({ p: 1 }); }, '害到': () => o.pop() });
  const k = box(960, 580, 1000, 100, 'g.has_single_use(bn.inputs[0])', MXU, { size: 40, mono: true });
  say('所以条件里面，一定要检查，BatchNorm 是不是唯一的使用者。', { '唯一': () => k.show() });
  const q1 = text(560, 740, '① 合法吗？　忘了会算错', { size: 44, weight: 700, color: RED[0] }), q2 = text(1360, 740, '② 划算吗？　忘了会变慢', { size: 44, weight: 700, color: DMA[0] });
  say('每一个优化，都要回答两个问题。第一，这样做合法吗？忘了会算错。第二，这样做划算吗？忘了会变慢。', { '合法': () => q1.show(), '划算': () => q2.show() });
});

scene('布局转换：先求正确', () => {
  const f = figure(DIR + 'images/ch04_layout.svg', { w: 1500 });
  f.show();
  say('下一个是布局转换。PyTorch 给我们 NCHW，加速器想要 NHWC。直接改整张图，很容易出错。编译器有一个漂亮的套路。');
  say('第一步，先求正确，不管多笨。每个运算的前面，插一个 Transpose，转过去。后面再插一个，转回来。', { '第一步': () => f.region(28, 178, 1130, 224) });
  f.clear();
  say('对外面的人来说，什么都没有变，所以一定是对的。只是现在，图变得又长又笨。');
  say('第二步，用几条很小的规则，来做清理。相邻的两个 Transpose，转过去又转回来，等于没有转，所以抵消。', { '抵消': () => f.region(28, 252, 1130, 298) });
  say('最后只剩下最前面的那一个。', { '最后': () => f.region(28, 326, 780, 372) });
  f.clear();
  say('先做正确的事，再让简单的规则去清理。这是编译器非常常用的套路。');
});

scene('连权重也一起转', () => {
  heading('卷积的权重：[O, I, H, W] → [O, H, W, I]', { on: true });
  const L = (y, s, p) => s.map((v, i) => box(660 + i * 210, y, 160, 110, v, p, { size: 50 })), a = L(320, ['O', 'I', 'H', 'W'], DMA), b = L(560, ['O', 'H', 'W', 'I'], SPM), ar = arrow([[960, 385], [960, 495]]);
  a.forEach(e => e.show());
  say('这里还有一个细节。卷积的权重，也要一起转换。原本是输出通道、输入通道、高度、宽度。');
  say('转换以后，输入通道放到最后面。这样，矩阵单元读权重的时候，也是连续的一整段。', { '最后面': () => { ar.to({ p: 1 }); showAll(b); } });
  const t = text(960, 760, '权重是常量 → 编译时就转好，运行时零成本', { size: 46, weight: 700, color: MXU[0] });
  say('而权重是常量，所以这个转换，在编译的时候就做完了，运行的时候，完全没有成本。', { '编译的': () => t.show() });
});

scene('四条清理规则', () => {
  const t = table(160, 170, [560, 1040], [['看到什么', '怎么做'], ['排列等于「不变」', '直接删掉'], ['Transpose 接 Transpose', '合并成一个'], ['Transpose 接 Gemm', '改成提前打乱 Gemm 的权重'], ['对常量做 Transpose', '交给常量折叠，编译时就转好']], { size: 38, h: 110 });
  t.on(0)();
  say('一共有四条规则。第一，如果排列等于不变，就直接删掉。', { '第一': t.on(1) });
  say('第二，两个 Transpose 相接，就合并成一个。', { '第二': t.on(2) });
  say('第三比较有趣。全连接层会把输入摊平成一条，Transpose 只是把这一条打乱顺序。那么，不如把权重用同样的方式打乱，输入就不用动了。', { '第三': t.on(3), '不如': t.mark(3) });
  say('第四，对常量做的转换，交给常量折叠，在编译的时候就转好了。', { '第四': () => { t.on(4)(); t.unmark(); } });
  const s = text(960, 830, '运行时的工作 → 编译时的工作', { size: 48, weight: 700, color: MXU[0] });
  say('你看，又一次，我们把运行时的工作，搬到了编译的时候。', { '搬到': () => s.show() });
});

scene('手算：合并两个 Transpose', () => {
  heading('merged[i] = p[ q[i] ]', { on: true });
  const p = [0, 2, 3, 1], q = [0, 3, 1, 2], X = i => 760 + i * 200, row = (y, n, v, pal) => [text(620, y, n, { size: 46, mono: true, anchor: 'end', weight: 600 }), ...v.map((e, i) => box(X(i), y, 150, 100, e, pal, { size: 46, mono: true }))];
  const P = row(270, 'p =', p, DMA), Q = row(410, 'q =', q, VPU), M = row(620, 'merged =', q.map(i => p[i]), SPM);
  say('两个 Transpose 要怎么合并呢？公式只有一行。我们来手算一次。');
  say('第一个的排列，是 0、2、3、1。第二个，是 0、3、1、2。', { '第一个': () => showAll(P, 0.08), '第二个': () => showAll(Q, 0.08) });
  say('先看 q 是多少，再去 p 里面查。q 的第 1 个是 3，p 的第 3 个是 1，所以得到 1。', { '先看': () => { M[0].show(); M[1].show(); }, '第 1 个#1': () => Q[2].pop(), '第 3 个#1': () => P[4].pop(), '得到': () => M[2].show() });
  say('剩下的，用同样的方法，得到 0、1、2、3。', { '同样': () => { M[3].show(); M[4].show(0.3, 0.3); } });
  const t = text(960, 780, '{0, 1, 2, 3} = 完全不变 → 直接删掉', { size: 48, weight: 700, color: SPM[0] });
  say('这代表什么呢？完全没有变。所以，可以直接删掉。', { '完全': () => t.show() });
});

scene('Pass Manager', () => {
  const c = code(SRC, 'for (int round = 1; round <= kMaxRounds; round++) {', 'if (!changed) return round;', 60, 100, { size: 24, width: 1150, lead: 1.55 });
  c.show();
  say('这么多个 pass，谁先谁后呢？它们常常会互相制造机会。一个做完，另一个就有事可做。');
  const r = box(1560, 260, 560, 120, '跑到没有人再改动', SPM, { size: 42 }), r2 = text(1560, 360, 'fixpoint，不动点', { size: 34, color: SOFT });
  say('最简单的答案是，一直重复，直到没有人改动任何东西。这叫做跑到不动点。', { '一直重复': () => c.focus('for (int round'), '没有人': () => { c.focus('if (!changed)'); r.show(); }, '不动点': () => r2.show() });
  const v = box(1560, 520, 560, 120, '每个 pass 之后都 verify', MXU, { size: 38 });
  say('有两个细节。第一，每一个 pass 之后，都检查一次。坏掉的时候，立刻就知道是谁弄坏的。', { '都检查': () => { c.focus('verify(g)'); v.show(); } });
  const m = box(1560, 720, 560, 120, '有次数上限', RED, { size: 42 });
  say('第二，有次数的上限。万一两个 pass，互相取消对方的工作，就不会变成无穷循环。', { '次数': () => { c.focus('for (int round'); m.show(); } });
});

scene('跑起来：一张很笨的图', () => {
  const o = './build/ch04_passes', t = terminal(o, '== 1.', 'return %y', { x: 60, y: 100, width: 880, size: 24, title: '优化前：7 个运算' });
  t.show(); t.reveal('== 1.', 'return %y', 0.04);
  say('来看真实的输出。第一段，是一张故意写得很笨的图，有 7 个运算。');
  say('Dropout 什么都不做。两个常量相加，编译时就能算。a 和 b 是一样的计算。还有一个，算完就被忘记了。', { 'Dropout': () => t.focus('%dropout ='), '两个常量': () => t.focus('%c_sum ='), 'a 和': () => t.focus('%a =', '%b ='), '还有': () => t.focus('%forgotten =') });
  files['优化后'] = files[o].slice(files[o].indexOf('-- after dead_code'), files[o].indexOf('== 2.'));
  const u = terminal('优化后', '-- after dead_code', 'return %y', { x: 980, y: 100, width: 880, size: 24, title: '四个 pass 之后：3 个运算' });
  say('四个 pass 跑完以后，只剩下 3 个。', { '只剩下': () => { u.show(); u.reveal('-- after', 'return %y', 0.04); } });
  say('注意这一行，加法用了同一个值两次。因为 b 已经被并进 a 了。', { '加法': () => u.focus('Add(%a, %a)') });
});

scene('跑起来：真正的 CNN', () => {
  heading('CNN 的运算个数', { on: true });
  const V = [['一开始', 22, GRAY], ['折叠 BatchNorm', 17, SPM], ['插入 Transpose', 51, RED], ['合并 Transpose', 37, DMA], ['常量折叠', 32, DMA], ['删掉死代码', 18, VPU], ['再清理一轮', 17, SPM]];
  const b = V.map(([n, v, p], i) => bar(560, 245 + i * 86, 1100, v, 51, p, { label: n, h: 62, size: 34, inside: 120 }));
  say('第二段，是真正的 CNN。一开始有 22 个运算。', { '22#1': () => b[0].grow() });
  say('折叠完 BatchNorm，五个全部消失，剩下 17 个。', { '17#1': () => b[1].grow() });
  say('然后是布局转换。你看，先变成 51 个，变得更糟了！', { '51#1': () => b[2].grow() });
  say('别担心，后面的几个 pass，会把它慢慢收回来。', { '慢慢': () => { b[3].grow(); } });
  say('最后，回到 17 个，而且布局已经全部转好了。', { '最后': () => { b[4].grow(0.5); b[5].grow(0.7); b[6].grow(0.9); } });
  const t = text(960, 880, '输出最大的变化：1.3e-09', { size: 44, weight: 700, mono: true, color: SPM[0] });
  say('输出的变化，只有十亿分之一左右，那只是浮点数的舍入。', { '变化': () => t.show() });
});

scene('一个真实的故事', () => {
  heading('两个示范模型都正常，不代表没有问题', { on: true });
  const a = box(500, 330, 620, 170, '第一版', RED, { size: 50, sub: 'Relu、Add 不转换布局' }), b = box(1420, 330, 620, 170, '现在的版本', SPM, { size: 50, sub: '所有 4 维运算，统一转换' }), l = arrow([[815, 330], [1105, 330]]);
  say('讲一个这个项目里，真实发生的故事。第一版里，ReLU 和加法，没有做布局转换。因为它们在哪一种布局，都可以算。', { '第一版': () => a.show() });
  const t = text(960, 520, '两个示范模型：✓　　　随机产生的模型：Transpose 卡在中间，消不掉', { size: 40, weight: 600 });
  say('两个示范的模型，都很正常。但是用随机产生的模型来测试，就发现，有些 Transpose 会卡在中间，消不掉。', { '随机': () => t.show() });
  say('现在的版本，统一转换所有的运算。规则反而变少了。', { '统一': () => { l.to({ p: 1 }); b.show(); } });
  const u = text(960, 700, '随机测试，会找到你想不到的组合', { size: 52, weight: 700, color: MXU[0] });
  say('随机测试，会找到你想不到的组合。第 12 章，会介绍它是怎么做的。', { '想不到': () => u.show() });
});

mistakesScene('接着看四个常见的错误。', [
  ['CSE 的指纹，漏掉某个设定', 'kernel 2 和 kernel 3 的池化，被当成同一个', '第一个，指纹漏掉了某个设定。结果窗口是 2 和窗口是 3 的池化，被当成同一个运算。', '结果'],
  ['边走边删的时候，仍然 i++', '跳过了被删节点的下一个', '第二个，一边走一边删，可是删完以后，编号还是加 1。这样会跳过下一个。只有没删的时候，才能往前走。', '跳过'],
  ['直接修改共用的权重', '另一个使用者的答案跟着变；要复制一份再改', '第三个，直接修改大家共用的权重。另一个使用者的答案，也会跟着变。应该先复制一份，再来修改。', '另一个'],
  ['两个 pass，互相取消对方的工作', '无穷循环；要有次数上限', '第四个，两个 pass 互相取消对方的工作，就会变成无穷循环。所以一定要有次数的上限。', '无穷'],
]);

quizScene(() => {
  heading('Add(x, 0) 可以变成 x。要检查什么？', { on: true });
  const c = box(700, 330, 300, 110, 'Add', VPU, { size: 44, solid: true, mono: true }), x = box(300, 270, 180, 90, 'x', GRAY, { size: 42, mono: true, r: 45 }), z = box(300, 400, 180, 90, '0', DMA, { size: 42, mono: true, r: 45 }), y = box(1240, 330, 180, 90, 'x', GRAY, { size: 42, mono: true, r: 45 }), l = [arrow([[392, 275], [546, 315]]), arrow([[392, 395], [546, 345]])], q = text(985, 330, '=', { size: 70 });
  [c, x, z, y, q].forEach(e => e.show()); l.forEach(e => e.to({ p: 1 }));
  say('来做一题。x 加 0，显然就等于 x。如果要写一个 pass，把这种加法删掉，必须检查什么？');
}, () => {
  const l = bullets(['那个输入必须是常量', '里面每一个元素都是 0，不能只看第一个', '左边或右边都可能是 0，两边都要检查'], { y: 540, gap: 110, size: 42 });
  say('第一，它必须是常量，编译的时候才知道内容。', { '常量': l.on(0) });
  say('第二，里面的每一个元素，都必须是 0。只看第一个是不够的。', { '每一个': l.on(1) });
  say('第三，0 可能在左边，也可能在右边，所以两边都要检查。', { '左边': l.on(2) });
});

quizScene(() => {
  heading('Relu(Relu(x)) = Relu(x)。这个 pass 怎么写？', { on: true });
  const c = chain(['Relu', 'Relu', 'Gemm'], 520, 440, 300, { w: 280, h: 110, size: 44 }); c.show();
  c.x = box(210, 300, 130, 90, 'x', GRAY, { size: 44, mono: true, r: 45, on: true }); c.first = arrow([[280, 300], [374, 300]], { width: 6, p: 1 });
  say('再来一题。连续两个 ReLU，和一个 ReLU，结果完全一样。如果要写一个 pass，把它们合并，应该怎么做？');
  return c;
}, c => {
  const by = arrow([[210, 250], [210, 205], [960, 205], [960, 240]], { color: MXU[0], width: 7 }), l = bullets(['找到一个 Relu，看看它的输入是谁算的', '如果也是 Relu，就改用更前面的那个输入', '前一个没人用了？交给 DCE'], { y: 480, gap: 115, size: 42 });
  say('先找到一个 ReLU，用 producer of，看看它的输入，是谁算出来的。', { '先找到': l.on(0) });
  say('如果也是 ReLU，就跳过它，直接改用更前面的输入。', { '跳过': () => { l.on(1)(); c.links[0].hide(); by.to({ p: 1 }); } });
  say('那前一个 ReLU 呢？如果没有人用了，就交给死代码消除，去清掉它。', { '交给': () => { l.on(2)(); c.boxes[0].hide(); c.first.hide(); } });
  say('每个 pass 只做好自己的一件事，就可以互相合作。');
});

summaryScene([
  ['pass：小、专一、答案不变', '总结一下。pass 就是小的、专一的、答案不变的改写。'],
  ['基本招式：先改接线，再删节点', '基本的招式，是先改接线，再删节点。'],
  ['先插入、再消除：复杂的转换变简单', '先插入，再消除，让复杂的转换，变成几条明显正确的规则。'],
  ['跑到不动点，每一步都验证', '一直跑到不动点，而且每一步都验证。'],
], ['下一章：int8 量化', '下一章，我们要把小数变成 8 位的整数，让数据再缩小四倍。']);
