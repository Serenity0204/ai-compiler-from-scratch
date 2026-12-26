// Chapter 01: tensors and the computation graph.
// uses: steps/ch01_graph/tensor.h, steps/ch01_graph/tensor.cpp, steps/ch01_graph/graph.h, steps/ch01_graph/graph.cpp, steps/ch01_graph/demo.cpp, steps/ch01_graph/images/ch01_layouts.svg, steps/ch01_graph/images/ch01_graph.svg, steps/ch01_graph/images/ch01_ssa.svg, ./build/ch01_graph
'use strict';
window.CHAPTER = 'TinyNPU · 第 01 章 Tensor 与计算图';
const DIR = 'steps/ch01_graph/', IMG = DIR + 'images/';

opening(1, 'Tensor 与计算图', '用 C++ 表示一个神经网络', '大家好，这是第 01 章。今天我们要用 C++，把一个神经网络，表示成程序可以检查、也可以修改的数据。');

scene('为什么需要 IR？', () => {
  const a = box(450, 330, 640, 200, 'model.py', GOLD, { size: 46, mono: true, sub: '一段 Python 代码' }), q = text(450, 500, '「卷积后面接的是 ReLU 吗？」', { size: 38, color: SOFT });
  say('先想一个问题。PyTorch 的模型，是一段 Python 代码。如果你的 C++ 程序想问它，这个卷积后面，接的是不是 ReLU？', { 'PyTorch': () => a.show(), '想问它': () => q.show() });
  const b = box(1470, 330, 640, 200, 'vector<Node>', MXU, { size: 46, mono: true, sub: '一串整齐的数据', solid: true }), l = arrow([[780, 330], [1140, 330]]), q2 = text(1470, 500, '看下一个元素就知道', { size: 38, weight: 600, color: SPM[0] });
  say('对着代码问，很困难。但如果模型已经是一个 vector，里面放着一个一个的运算，那么往后看一格，就知道答案。', { 'vector': () => { l.to({ p: 1 }); b.show(); }, '往后看': () => q2.show() });
  const t = text(960, 650, 'IR = Intermediate Representation，中间表示', { size: 50, weight: 700, color: MXU[0] });
  say('编译器内部的这种表示方式，就叫做 IR，中文是中间表示。', { 'IR': () => t.show() });
  const s = text(960, 760, '像作文的「文字稿」：可以划掉一句，调换两段，检查语法', { size: 38, color: SOFT });
  say('打个比方。老师改作文，不会对着录音改，而是先把它写成文字稿。有了文字稿，就可以划掉一句，调换两段，检查语法。', { '文字稿': () => s.show() });
  say('我们的 IR 由两样东西组成。一个是数据，叫做 Tensor。另一个是运算之间的关系，叫做计算图。');
});

const STR_X = 640;
scene('Tensor 与 stride', () => {
  heading('Tensor = 形状 + 数据类型 + 数据', { on: true });
  say('先看 Tensor。它就是多维的数组，有三个要素。形状，数据类型，还有数据本身。');
  const grid = [0, 1, 2, 3, 4, 5].map(i => box(760 + (i % 3) * 130, 300 + Math.floor(i / 3) * 110, 130, 110, i, i < 3 ? DMA : SPM, { size: 46, r: 6 })), sh = text(560, 355, '[2, 3]', { size: 54, weight: 700, mono: true });
  say('比如这个 Tensor，形状是两行三列，里面有六个数字。', { '两行': () => { sh.show(); showAll(grid); } });
  const line = [0, 1, 2, 3, 4, 5].map(i => box(STR_X + i * 130, 620, 130, 110, i, i < 3 ? DMA : SPM, { size: 46, r: 6 })), idx = [0, 1, 2, 3, 4, 5].map(i => text(STR_X + i * 130, 705, `第 ${i} 格`, { size: 26, color: SOFT }));
  say('问题来了。形状可以是二维、四维，但是内存永远是一维的，就是一条长长的格子。要怎么把二维，放进一维？', { '一条长长': () => { showAll(line, 0.05); showAll(idx, 0.05); } });
  say('最常见的方法是，一行放完，再放下一行。这叫做行优先。', { '一行放完': () => line.slice(0, 3).forEach(e => e.pop()), '再放': () => line.slice(3).forEach(e => e.pop()) });
  const j = arrow([[STR_X, 550], [STR_X, 520], [STR_X + 130, 520], [STR_X + 130, 555]], { color: VPU[0], width: 6 }), jt = text(STR_X - 40, 520, 'j 加 1：跳 1 格', { size: 32, anchor: 'end', weight: 600, color: VPU[0] });
  const i3 = arrow([[STR_X, 735], [STR_X, 790], [STR_X + 390, 790], [STR_X + 390, 735]], { color: MXU[0], width: 6 }), it = text(STR_X - 40, 790, 'i 加 1：跳 3 格', { size: 32, anchor: 'end', weight: 600, color: MXU[0] });
  say('这样一来，往右走一步，只要跳一格。往下走一步，就要跳过一整行，也就是三格。', { '往右': () => { j.to({ p: 1 }); jt.show(); }, '往下': () => { i3.to({ p: 1 }); it.show(); } });
  const st = text(960, 880, 'stride = [3, 1]', { size: 50, weight: 700, mono: true });
  say('某一个下标加 1，要跳几格，就叫做 stride，中文是步长。这里的 stride，就是 3 和 1。', { 'stride': () => st.show() });
});

scene('一个公式找到位置', () => {
  heading('位置 = 下标 × stride，全部加起来', { on: true });
  const line = [0, 1, 2, 3, 4, 5].map(i => box(STR_X + i * 130, 660, 130, 110, i, GRAY, { size: 46, r: 6, on: true }));
  const f = text(960, 330, 'm[1][2]', { size: 60, mono: true, weight: 700 }), g = text(960, 450, '1 × 3  +  2 × 1  =  5', { size: 60, mono: true });
  say('有了 stride，不管几维的数组，都用同一个公式找位置。下标乘上 stride，然后全部加起来。');
  say('例如第一行、第二列，都从 0 开始算。1 乘 3，加上 2 乘 1，等于 5。就是第五格。', { '第一行': () => f.show(), '1 乘 3#1': () => g.show(), '第五格': () => { paint(line[5], DMA); line[5].pop(); } });
});

scene('手算一次 stride', () => {
  heading('shape = [1, 3, 4, 4]，stride 是多少？', { on: true });
  const S = [1, 3, 4, 4], R = [48, 16, 4, 1], X = i => 480 + i * 320;
  const top = S.map((v, i) => box(X(i), 330, 180, 120, v, DMA, { size: 56, on: true })), bot = R.map((v, i) => box(X(i), 640, 180, 120, v, MXU, { size: 56, solid: true }));
  text(230, 330, '形状', { size: 40, on: true }); text(230, 640, 'stride', { size: 40, on: true });
  const mul = ['4 × 4 × 3 = 48', '4 × 4 = 16', '1 × 4 = 4', '最右边是 1'].map((s, i) => text(X(i), 760, s, { size: 30, color: SOFT }));
  const ar = [0, 1, 2].map(i => [arrow([[X(i + 1), 395], [X(i) + 30, 575]], { color: DMA[0], width: 5 }), arrow([[X(i + 1) - 92, 640], [X(i) + 94, 640]], { color: MXU[0], width: 5 })]);
  say('我们来手算一次。形状是 1、3、4、4，stride 要从右往左算。');
  say('最右边，永远是 1。', { '永远': () => { bot[3].show(); mul[3].show(); } });
  const k = i => () => { ar[i].forEach(a => a.to({ p: 1 }, 0.5)); bot[i].show(0.3, 0.4); mul[i].show(0.3, 0.4); };
  say('往左一格，用右边的 stride，乘上右边的大小。1 乘 4，等于 4。', { '用右边': k(2) });
  say('再往左，4 乘 4，等于 16。', { '再往左': k(1) });
  say('最后，16 乘 3，等于 48。', { '16 乘#1': k(0) });
  const r = text(960, 870, '我的 stride = 右边的 stride × 右边的大小', { size: 42, weight: 600, color: MXU[0] });
  say('规则只有一句话。我的 stride，等于右边的 stride，乘上右边的大小。', { '我的': () => r.show() });
});

scene('代码：row_major_strides', () => {
  const c = code(DIR + 'tensor.cpp', 'row_major_strides(const Shape', '^}', 160, 170, { size: 34, width: 1600 });
  c.show();
  say('写成 C++，只有几行。');
  say('先把所有的 stride 都设成 1，所以最右边那一维，已经是对的。', { '先把': () => c.focus('strides(shape.size(), 1)') });
  say('循环从倒数第二维开始，往左边走。', { '循环': () => c.focus('for (int i') });
  say('每一次，都用右边邻居的 stride，乘上右边邻居的大小。', { '每一次': () => c.focus('strides[i] =') });
  c.focus('for (int i');
  const w = text(960, 700, 'shape.size() 是无符号整数：0 − 2 = 18446744073709551614', { size: 38, weight: 600, color: RED[0] });
  say('这里有一个 C++ 新手最常踩的坑。size 回传的是无符号整数。如果形状是空的，0 减 2，不会变成负数，而是变成一个超级大的正数。', { '无符号': () => w.show() });
  const ok = text(960, 780, '先用 static_cast<int> 转成有符号的 int，再减', { size: 36, color: SPM[0], weight: 600 });
  say('所以要先转成一般的 int，再来做减法。', { '转成': () => ok.show() });
});

scene('代码：Tensor', () => {
  const c = code(DIR + 'tensor.h', 'struct Tensor {', '^};', 160, 120, { size: 32, width: 1600 });
  c.show();
  say('Tensor 本身的定义，也很简单。数据类型，形状，然后是数据。', { '数据类型': () => c.focus('DType dtype'), '形状': () => c.focus('Shape shape'), '然后': () => c.focus('f32;', 'i32;') });
  say('这里有三个 vector。每次只会用到其中一个，由数据类型来决定。', { '三个': () => c.focus('f32;', 'i32;') });
  const t = text(960, 750, '工业级编译器：一块通用的字节数组', { size: 40, color: SOFT }), u = text(960, 830, '我们：清楚优先', { size: 46, weight: 700, color: SPM[0] });
  say('为什么不用一块通用的内存呢？工业级的编译器，确实是那样做的。但是那需要指针转型，每一个地方，都会变得很难读。', { '工业级': () => t.show() });
  say('所以，我们选择清楚优先。', { '清楚': () => u.show() });
});

scene('布局：NCHW 与 NHWC', () => {
  const f = figure(IMG + 'ch01_layouts.svg', { w: 1500 });
  f.show();
  say('接着看一个对硬件很重要的概念，叫做布局。图片在神经网络里是四维的。N 是几张图，C 是通道，H 和 W 是高度和宽度。');
  say('同一张图片，可以用不同的顺序，放进内存。');
  say('第一种，先放完整层的红色，再放整层绿色，最后放蓝色。这是 NCHW，也是 PyTorch 的默认。', { '第一种': () => f.region(362, 110, 1060, 210) });
  say('第二种，把同一个像素的所有通道，放在一起。这是 NHWC。', { '第二种': () => f.region(362, 250, 1060, 350) });
  f.clear();
  say('数据一模一样，只是排队的顺序不同。那么，为什么要在意呢？');
});

scene('为什么布局很重要', () => {
  const N = 16, w = 100, C = k => [RED, SPM, VPU][k % 3];
  const t1 = text(120, 210, 'NHWC', { size: 44, weight: 700, anchor: 'start', on: true }), a = Array.from({ length: N }, (_, i) => box(170 + i * w, 310, w, 90, 'c' + i, MXU, { size: 28, mono: true, r: 4, on: true }));
  say('因为我们的矩阵单元，每一个周期，都要吃同一个像素的 16 个通道。');
  const m = box(960, 480, 420, 100, 'MXU', MXU, { size: 44, solid: true }), ok = text(1220, 480, '一次读完', { size: 40, weight: 700, color: SPM[0], anchor: 'start' });
  const br = box(120 + 8 * w, 310, 1620, 116, '', DMA, { r: 8, sw: 7 }); br.node.firstChild.setAttribute('fill-opacity', 0);
  say('在 NHWC 里，这 16 个通道紧紧相邻，一口气就能读走。', { '紧紧': () => br.show(), '一口气': () => { m.show(); ok.show(); } });
  const t2 = text(120, 610, 'NCHW', { size: 44, weight: 700, anchor: 'start' }), b = Array.from({ length: N }, (_, i) => box(170 + i * w, 710, w, 90, i % 5 ? '' : 'c' + i / 5, i % 5 ? GRAY : MXU, { size: 28, mono: true, r: 4 })), jump = [0, 1, 2].map(i => arrow([[170 + i * 500, 765], [170 + i * 500, 810], [670 + i * 500, 810], [670 + i * 500, 765]], { color: DMA[0], width: 5 })), no = text(960, 875, '每次跳过一整层，要跳着读 16 次', { size: 38, weight: 600, color: RED[0] });
  say('在 NCHW 里，它们分散在内存各处，要跳着读 16 次。', { 'NCHW': () => { t2.show(); showAll(b, 0.02); }, '跳着读': () => { jump.forEach((x, i) => x.to({ p: 1 }, 0.4, i * 0.3)); no.show(); } });
  say('PyTorch 用第一种，加速器用第二种。所以，编译器必须负责转换。这是第 04 章的重头戏。');
});

scene('transpose：把维度重新排列', () => {
  const old = ['N', 'C', 'H', 'W'], P = [0, 2, 3, 1], X = i => 660 + i * 210;
  heading('perm = {0, 2, 3, 1}', { on: true });
  text(400, 330, '旧', { size: 48, weight: 700, on: true }); old.forEach((s, i) => { box(X(i), 330, 150, 110, s, DMA, { size: 52, on: true }); text(X(i), 245, i, { size: 32, color: SOFT, mono: true, on: true }); });
  const nt = text(400, 700, '新', { size: 48, weight: 700 }), nb = P.map((p, i) => box(X(i), 700, 150, 110, old[p], SPM, { size: 52 })), l = P.map((p, i) => arrow([[X(p), 390], [X(i), 638]], { color: MXU[0], width: 5 })), pn = P.map((p, i) => text(X(i), 795, p, { size: 36, mono: true, weight: 700, color: MXU[0] }));
  say('转换用到的动作，叫做 transpose，也就是把维度重新排列。它需要一个排列表，叫 perm。');
  const rule = text(960, 875, '新的第 i 维，来自旧的第 perm[i] 维', { size: 42, weight: 600 });
  say('它的读法是，新的第几维，来自旧的第几维。', { '新的': () => { nt.show(); rule.show(); } });
  const k = i => () => { l[i].to({ p: 1 }, 0.4); nb[i].show(0.3, 0.3); pn[i].show(0.3, 0.3); };
  say('新的第零维，来自旧的 0，还是 N。第一维，来自旧的 2，是 H。第二维来自 3，是 W。最后一维来自 1，就是通道。', { '新的': k(0), '第一维': k(1), '第二维': k(2), '最后': k(3) });
  say('这个方向非常容易搞反。记不清楚的时候，就回来看这句话。', { '这句话': () => rule.pop() });
});

scene('像里程表一样计数', () => {
  const c = code(DIR + 'tensor.cpp', 'for (int d = rank - 1; d >= 0; d--) {', 'idx[d] = 0;', 60, 110, { size: 28, width: 1000 });
  c.show();
  say('Transpose 的实现里，有一个很好用的小技巧。要走过一个四维的数组，难道要写四层循环吗？');
  const D = [0, 0, 0].map((_, i) => ({ b: box(1330 + i * 160, 220, 140, 150, '', DMA, { r: 10, on: true }), n: number(1330 + i * 160, 220, 0, { size: 80, weight: 700, on: true, mono: true }) }));
  text(1490, 340, '形状 [2, 3, 4]', { size: 34, color: SOFT, on: true });
  say('不用。它就像汽车的里程表一样。最右边的数字，先加 1。', { '最右边': () => { c.focus('idx[d]++'); D[2].n.to({ value: 1 }, 0.2); } });
  say('没有超过范围，就结束。', { '没有超过': () => { c.focus('break;'); D[2].n.to({ value: 2 }, 0.2, 0.3).to({ value: 3 }, 0.2, 0.9); } });
  say('如果超过了，就归零，然后往左边进位。', { '归零': () => { c.focus('idx[d] = 0'); D[2].n.to({ value: 0 }, 0.2); D[1].n.to({ value: 1 }, 0.2, 0.5); } });
  const t = text(960, 600, '不管二维，还是五维，都是同一段代码', { size: 48, weight: 700, color: SPM[0] });
  say('这样，不管是二维，还是五维，都可以用同一段代码，不用写很多层的循环。', { '同一段': () => t.show() });
});

scene('计算图：Node 与 Value', () => {
  const V = (x, y, s, o) => box(x, y, 170, 76, s, GRAY, Object.assign({ r: 38, mono: true, size: 34 }, o));
  const N = (x, y, s, pal, o) => box(x, y, 230, 90, s, pal, Object.assign({ solid: true, size: 38, mono: true, r: 14 }, o));
  const x = V(260, 330, '%x'), w = V(500, 180, '@w'), b = V(700, 180, '@b'), c = N(600, 330, 'Conv2D', MXU), cv = V(900, 330, '%conv'), a = N(1180, 330, 'Add', VPU), sv = V(1180, 490, '%sum'), r = N(1180, 640, 'Relu', VPU), y = V(1180, 790, '%y');
  const l = [arrow([[348, 330], [480, 330]]), arrow([[500, 220], [540, 282]]), arrow([[700, 220], [660, 282]]), arrow([[718, 330], [812, 330]]), arrow([[988, 330], [1062, 330]]), arrow([[1180, 377], [1180, 450]]), arrow([[1180, 530], [1180, 592]]), arrow([[1180, 687], [1180, 750]])];
  const skip = arrow([[260, 370], [260, 440], [1090, 440], [1130, 380]], { color: DMA[0], width: 7 });
  say('现在来描述运算之间的关系。用一个残差块当例子，它是 ResNet 的基本零件。', { '残差块': () => { x.show(); } });
  say('输入先做卷积，再加上原本的输入，最后经过 ReLU。', { '卷积': () => { [w, b, c, cv].forEach(e => e.show()); l.slice(0, 4).forEach(e => e.to({ p: 1 })); }, '加上': () => { a.show(); l[4].to({ p: 1 }); skip.to({ p: 1 }, 1); sv.show(0.3, 0.6); l[5].to({ p: 1 }, 0.4, 0.4); }, 'ReLU': () => { r.show(); y.show(0.3, 0.4); l[6].to({ p: 1 }); l[7].to({ p: 1 }, 0.4, 0.3); } });
  const t1 = box(1640, 250, 440, 150, 'Value', GRAY, { size: 44, mono: true, sub: '一份数据' }), t2 = box(1640, 440, 440, 150, 'Node', MXU, { size: 44, mono: true, sub: '一个运算', solid: true });
  say('图里面只有两种东西。Value，是一份数据。Node，是一个运算。', { 'Value': () => { t1.show(); [x, w, b, cv, sv, y].forEach(e => e.pop()); }, 'Node': () => { t2.show(); [c, a, r].forEach(e => e.pop()); } });
  const rule = text(560, 640, 'Node：读几个 Value，产生一个新的 Value', { size: 36, weight: 600 });
  say('规则很简单。一个 Node，会读几个 Value，然后产生刚好一个新的 Value。', { '一个 Node': () => rule.show() });
  const p1 = text(560, 720, '%　运行时才知道', { size: 34, color: SOFT }), p2 = text(560, 780, '@　常量，编译时就知道，例如权重', { size: 34, color: DMA[0] });
  say('打印的时候，我们用百分号，标记运行时才知道的值。用小老鼠的符号，标记常量，比如权重。', { '百分号': () => p1.show(), '小老鼠': () => { p2.show(); [w, b].forEach(e => paint(e, DMA)); } });
  say('这个区别很重要。常量在编译的时候就知道了，所以编译器可以提前对它动手脚。');
});

scene('代码：Value、Node、Graph', () => {
  const v = code(DIR + 'graph.h', 'struct Value {', '^};', 60, 110, { size: 25, width: 1800 }), n = code(DIR + 'graph.h', 'struct Node {', '^};', 60, 110, { size: 32, width: 1800 });
  v.show();
  say('写成 C++，就是几个简单的 struct。Value 有名字、类型、形状。如果是常量，还会带着数据。', { '名字': () => v.focus('name;'), '形状': () => v.focus('Shape shape'), '常量': () => v.focus('is_const'), '数据': () => v.focus('Tensor data') });
  say('下面的 scale，第 05 章量化的时候才会用到。再往下，标着第 19、20、22 章的字段，是为了进阶篇的 GPT 加上的。现在全部都是默认值，先跳过就好。', { 'scale': () => v.focus('float scale'), '再往下': () => v.focus('channel_scales', 'view_step'), '先跳过': () => v.unfocus() });
  v.hide();
  n.show(0.4, 0.3);
  say('Node 有运算的种类，几个输入，一个输出，还有卷积的步长这一类的设定。', { '种类': () => n.focus('OpKind op'), '输入': () => n.focus('inputs;'), '输出': () => n.focus('int output'), '设定': () => n.focus('attrs;') });
  const g = text(960, 640, 'Graph = vector<Value> + vector<Node>', { size: 46, weight: 700, mono: true, color: MXU[0] });
  say('整张图，就是两个 vector，一个放 Value，一个放 Node。', { '两个': () => g.show() });
  n.focus('inputs;', 'int output');
  const q = text(960, 760, '用整数编号，不用指针', { size: 44, weight: 600, color: DMA[0] });
  say('注意，输入和输出都是整数编号，不是指针。为什么呢？', { '整数编号': () => q.show() });
});

scene('为什么用编号，不用指针？', () => {
  const X = i => 380 + i * 170, a = [0, 1, 2].map(i => box(X(i), 260, 160, 100, 'node ' + i, MXU, { size: 30, mono: true, on: true })), p = box(1500, 260, 260, 90, '指针', RED, { size: 36, on: true }), pa = arrow([[1500, 310], [1500, 380], [X(1), 380], [X(1), 318]], { color: RED[0], width: 6, p: 1 });
  say('因为 vector 变大的时候，会搬家。');
  const b = [0, 1, 2, 3, 4, 5].map(i => box(X(i), 560, 160, 100, 'node ' + i, i < 3 ? MXU : GRAY, { size: 30, mono: true })), gone = text(X(1), 440, '这里已经没有东西了', { size: 32, weight: 600, color: RED[0] });
  say('旧的位置会被丢掉，全部搬到一块更大的内存。原本指向旧位置的指针，就全部失效了。', { '丢掉': () => { a.forEach(e => e.to({ o: 0.2 })); }, '搬到': () => showAll(b), '失效': () => gone.show().pop() });
  const id = box(1500, 560, 260, 90, '编号 1', SPM, { size: 36 }), ia = arrow([[1500, 610], [1500, 690], [X(1), 690], [X(1), 618]], { color: SPM[0], width: 6 });
  say('编号就没有这个问题。不管搬到哪里，1 号还是 1 号。', { '编号': () => { id.show(); ia.to({ p: 1 }); } });
  const cp = text(960, 810, 'Graph copy = g;　　// 复制出来的图，编号照样有效', { size: 38, mono: true });
  say('而且，复制整张图只要一行，编号照样有效。', { '复制': () => cp.show() });
});

scene('用起来像这样', () => {
  const c = code(DIR + 'demo.cpp', 'int x = g.add_input("x"', 'g.outputs.push_back(y);', 60, 110, { size: 27, width: 1800 });
  c.show();
  say('来看看，用起来是什么样子。这就是刚才的残差块。');
  say('先加上输入，再加上两个常量，权重和 bias。', { '输入': () => c.focus('add_input'), '两个常量': () => c.focus('add_constant("w"', 'add_constant("b"') });
  say('接着加上卷积，加法，还有 ReLU。每一次，都会拿到一个编号，下一个运算，就用这个编号当输入。', { '卷积': () => c.focus('OpKind::Conv2D'), '加法': () => c.focus('OpKind::Add'), 'ReLU': () => c.focus('OpKind::Relu') });
  say('最后，说明谁是整张图的输出。', { '输出': () => c.focus('outputs.push_back') });
  c.unfocus();
  const t = text(960, 720, '有没有发现？我们从来没有告诉它，输出的形状', { size: 44, weight: 600, color: MXU[0] });
  say('有没有发现？我们从头到尾，都没有告诉它，每个输出的形状是什么。', { '从头到尾': () => t.show() });
});

scene('拓扑顺序', () => {
  heading('拓扑顺序：先做完的，排前面', { on: true });
  const c = chain(['Conv2D', 'Add', 'Relu'], 460, 500, 380, { w: 300, h: 110, size: 42 });
  c.show();
  say('图里的 Node，永远保持拓扑顺序。听起来很难，其实就是，先做完的，排前面。');
  say('任何一个 Node 要用到的数据，都必须在它之前，就准备好。就像食谱，一定是先切菜，再下锅。');
  const g = text(960, 620, '从头执行到尾，就一定正确', { size: 50, weight: 700, color: SPM[0] });
  say('有了这个保证，后面所有的程序，只要从头执行到尾，就一定正确。', { '从头': () => g.show() });
});

scene('形状推导', () => {
  heading('输出 = (输入 + 2 × pad − kernel) ÷ stride + 1', { on: true, size: 46 });
  say('建图的时候，我们从来不告诉它，输出的形状是什么。它会自己算，这叫做形状推导。');
  say('大部分的运算都很简单，只有卷积和池化，需要一条公式。');
  const f1 = text(960, 320, '输入 28，kernel 3，pad 1，stride 2', { size: 44 }), f2 = text(960, 440, '(28 + 2 × 1 − 3) ÷ 2 + 1', { size: 54, mono: true }), f3 = text(960, 550, '= 27 ÷ 2 + 1', { size: 54, mono: true }), f4 = text(960, 660, '= 13 + 1 = 14', { size: 54, mono: true, weight: 700, color: MXU[0] });
  say('手算一次。输入 28，卷积核 3，补边 1，步长 2。', { '输入': () => f1.show() });
  say('28 加 2，减 3，等于 27。除以 2，舍去小数，是 13。再加 1，等于 14。', { '28#1': () => f2.show(), '等于 27': () => f3.show(), '是 13': () => f4.show() });
  const tip = text(960, 800, '+1 是窗口第一次放下的位置，其余是还能滑动几步', { size: 38, color: SOFT });
  say('为什么要加 1？因为窗口第一次放在最左边，那就是一次。前面算的，是之后还能再滑动几步。', { '加 1': () => tip.show() });
  say('形状推导还有一个好处。通道数对不上的时候，编译的当下就会报错，不会等到跑到一半，才读到垃圾数据。');
});

scene('SSA：每个值只定义一次', () => {
  const f = figure(IMG + 'ch01_ssa.svg', { w: 1500 });
  f.show();
  say('再来是一个所有现代编译器都在用的约定，叫做 SSA。规则只有一条。一个名字，只能被赋值一次。');
  say('如果可以重复赋值，看到一个 x，你就要问，这是哪一个 x？每次优化之前，都要先当侦探。', { '如果': () => f.spot('变量可以重复赋值') });
  say('如果每个值只定义一次，名字就是身份，永远不会变。', { '每个值': () => f.spot('每个值只定义一次') });
  f.hide();
  const t = table(260, 230, [820, 580], [['问题', '我们的函数'], ['这个值是谁算出来的？', 'producer_of(value)'], ['谁在用这个值？', 'users_of(value)'], ['是不是只有一个人用？', 'has_single_use(value)'], ['把用 A 的地方，全改成用 B', 'replace_all_uses(A, B)']], { size: 36, h: 100, mono: [1] });
  t.on(0)();
  say('于是，编译器要问的问题，都变得很好回答。这个值是谁算出来的？谁在用它？是不是只有一个人用？还有，把用到 A 的地方，全部改成 B。', { '谁算出来': t.on(1), '谁在用': t.on(2), '是不是': t.on(3), '把用到': t.on(4) });
  const k = text(960, 830, '第 04 章的图优化，主要就靠这四个函数', { size: 40, weight: 600, color: MXU[0] });
  say('这四个函数，就是第 04 章图优化的主要工具。', { '第 04 章': () => k.show() });
});

files['verify（节选）'] = `void verify(const Graph& g) {
  std::vector<bool> defined(g.values.size(), false);
  for (int id : g.inputs) defined[id] = true;
  ...
  for (const Node& n : g.nodes) {
    for (int in : n.inputs) {
      check(defined[in], ... "before it is defined");
    }
    check(!defined[n.output], ... "breaks SSA");
    check(infer_shape(...) == g.values[n.output].shape,
          ... "stored output shape is stale");
    defined[n.output] = true;
  }
}`;
scene('Verifier：编译器的安全带', () => {
  const c = code('verify（节选）', 'void verify', '^}', 110, 140, { size: 31, width: 1700 });
  c.show();
  say('最后一个零件，是 verifier。编译器最可怕的错误，不是崩溃，而是安静地算出错误的答案。所以每次改完图，我们都检查一遍，它还合不合法。');
  say('做法是，假装执行一遍，只记录哪些值已经准备好了。', { '记录': () => c.focus('std::vector<bool>', 'for (int id') });
  say('用到的输入，准备好了吗？还没有的话，就是顺序错了。', { '用到': () => c.focus('for (int in', 'before it is') });
  say('输出是不是被定义了两次？那就违反了 SSA。', { '输出': () => c.focus('breaks SSA') });
  say('记录的形状，和重新推导的一样吗？都没问题，就把输出标记成准备好。', { '记录': () => c.focus('infer_shape', 'stale'), '标记': () => c.focus('defined[n.output] = true') });
});

scene('跑起来', () => {
  const t = terminal('./build/ch01_graph', '== 1.', 'wrong shapes', { y: 90, size: 25, lead: 1.42 });
  t.show();
  say('来看真实的输出。', { '输出': () => t.reveal('== 1.', 'm[1][2]') });
  say('第一段，形状 1、3、4、4 的 stride，是 48、16、4、1，和我们手算的一样。第五格的值，也对了。', { '形状': () => t.focus('NCHW   shape'), '第五格': () => t.focus('m[1][2]') });
  say('第二段，把残差块打印出来。每一行，就是一个 Node。', { '第二段': () => t.reveal('== 2.', '^}').focus('%conv = Conv2D', '%y = Relu') });
  say('第三段，向这张图提问。输入 x 有两个使用者，卷积和加法。这就是残差连接。第 07 章会看到，它决定了哪些运算不能融合。', { '第三段': () => t.reveal('== 3.', '%x has a single').unfocus(), '两个': () => t.focus('%x is used by') });
  say('第四段，我们故意把两个 Node 对调。verifier 立刻指出，是谁，用了什么，为什么错。', { '第四段': () => t.reveal('== 4.', 'wrong shapes').unfocus(), 'verifier': () => t.focus('swapped nodes') });
});

mistakesScene('接着看四个常见的错误。', [
  ['拿着引用，又往 vector 里插入', 'vector 搬家，引用悬空，结果不可预测', '第一个，拿着某个 Node 的引用，又往 vector 里面插入新的东西。vector 一搬家，引用就悬空了。', '搬家'],
  ['perm 的方向搞反', '形状碰巧一样时不会报错，但数据全乱', '第二个，perm 的方向搞反。如果形状碰巧一样，它不会报错，但是数据全乱了。', '碰巧'],
  ['Add(a, a) 当成只用了一次', '要数「用了几次」，不是「有几个 Node」', '第三个，同一个值，在加法里用了两次，却只算一次。要数的是用了几次，而不是有几个 Node。', '要数'],
  ['判断「没人用」时，忘了图的输出', '以为没人用而删掉，结果答案不见了', '第四个，判断有没有人用的时候，忘了它是整张图的输出。以为没有人用就删掉，结果答案不见了。', '以为'],
]);

quizScene(() => {
  heading('shape = [2, 5, 4]，元素 [1, 3, 2] 在第几格？', { on: true });
  say('最后来做一题。形状是 2、5、4。请问 stride 是多少？元素 1、3、2，又在第几格？');
}, () => {
  const S = [2, 5, 4], R = [20, 4, 1], b = R.map((v, i) => box(640 + i * 320, 430, 200, 120, v, MXU, { solid: true, size: 56 }));
  S.map((v, i) => box(640 + i * 320, 280, 200, 100, v, DMA, { size: 48 })).forEach(e => e.show());
  say('从右往左算。最右边是 1，再来是 4，再来是 4 乘 5，等于 20。', { '是 1': () => b[2].show(), '是 4': () => b[1].show(), '等于 20': () => b[0].show() });
  const f = text(960, 640, '1 × 20 + 3 × 4 + 2 × 1 = 34', { size: 60, mono: true, weight: 700 });
  say('位置就是，1 乘 20，加上 3 乘 4，再加上 2 乘 1，答案是第 34 格。', { '1 乘 20#1': () => f.show(), '34#1': () => f.pop() });
});

quizScene(() => {
  heading('{0, 2, 3, 1} 把 NCHW 变成 NHWC。要变回去呢？', { on: true, size: 46 });
  ['N', 'H', 'W', 'C'].forEach((s, i) => { box(660 + i * 210, 320, 150, 110, s, SPM, { size: 52, on: true }); text(660 + i * 210, 235, i, { size: 32, color: SOFT, mono: true, on: true }); });
  say('再来一题。0、2、3、1，可以把 NCHW，变成 NHWC。如果要变回去，perm 应该是什么？');
}, () => {
  const P = [0, 3, 1, 2], b = P.map((p, i) => box(660 + i * 210, 660, 150, 110, 'NHWC'[p], DMA, { size: 52 })), n = P.map((p, i) => text(660 + i * 210, 755, p, { size: 40, mono: true, weight: 700, color: MXU[0] })), l = P.map((p, i) => arrow([[660 + p * 210, 380], [660 + i * 210, 600]], { color: MXU[0], width: 5 })), k = i => () => { l[i].to({ p: 1 }, 0.4); b[i].show(0.3, 0.2); n[i].show(0.3, 0.2); };
  say('想要的顺序，是 N、C、H、W。N 在旧的第 0 维。', { 'N 在': k(0) });
  say('通道在旧的第 3 维，高度在第 1 维，宽度在第 2 维。所以答案是，0、3、1、2。', { '通道': k(1), '高度': k(2), '宽度': k(3) });
  const t = text(960, 860, 'NCHW → NHWC → NCHW，要和原本一模一样：测试里就是这样检查的', { size: 36, color: SOFT });
  say('转过去再转回来，应该和原本一模一样。我们的测试，就是这样检查的。', { '一模一样': () => t.show() });
});

summaryScene([
  ['IR 是编译器的「文字稿」：values + nodes', '总结一下。IR 是编译器内部的程序表示，我们的 IR，就是两个 vector。'],
  ['stride 找位置，layout 决定谁跟谁相邻', 'stride 把多维的下标，变成内存的位置。布局，决定谁跟谁相邻。'],
  ['SSA：谁算的、谁在用，一查就知道', 'SSA 让谁算的、谁在用，变成简单的查找。'],
  ['形状推导 + verifier：错误在编译期就抓到', '形状推导和 verifier，让错误在编译期就被抓到。'],
], ['下一章：导入 PyTorch 模型', '下一章，我们要把真正的 PyTorch 模型，变成这样的一张图。']);
