// Chapter 13: MLIR.
// uses: steps/ch13_mlir/images/ch13_lowering.svg, steps/ch13_mlir/images/ch13_anatomy.svg, steps/ch13_mlir/mlir_export.cpp, ./build/ch13_mlir
// code of: 79c28a3
'use strict';
window.CHAPTER = 'TinyNPU · 第 13 章 连接 MLIR';
const DIR = 'steps/ch13_mlir/', SRC = DIR + 'mlir_export.cpp', OUT = './build/ch13_mlir';

opening(13, '连接 MLIR', '业界最常用的编译器框架', '大家好，这是第 13 章，连接 MLIR。今天我们要认识，业界最常用的编译器框架，并且把我们的计算图，变成真正的机器码。');

scene('MLIR 是什么？', () => {
  heading('每个编译器团队，都在重复做同样的事', { on: true });
  const b = ['自己的 IR', '自己的 pass manager', '自己的 verifier'].map((s, i) => box(400 + i * 560, 290, 500, 120, s, [MXU, SPM, DMA][i], { size: 42 }));
  say('在这个项目里，我们写了自己的 IR，自己的 pass manager，还有自己的检查函数。', { 'IR': () => b[0].show(), 'pass': () => b[1].show(), '检查': () => b[2].show() });
  say('其实，每一个编译器团队，都在重复做这些事情。');
  const m = box(960, 490, 1620, 176, 'MLIR', GOLD, { size: 60, solid: true, sub: 'Multi-Level Intermediate Representation' });
  say('MLIR，把这些共用的基础建设，做成了一套框架。它是 LLVM 项目的一部分。', { 'MLIR': () => m.show() });
  const u = ['IREE', 'Torch-MLIR', '……'].map((s, i) => box(400 + i * 560, 680, 500, 100, s, GRAY, { size: 42 }));
  say('许多 AI 编译器，都建立在它上面，例如 IREE，还有 Torch MLIR。很多 AI 编译器的工作，也会提到它。', { '许多': () => showAll(u, 0.2) });
  const t = text(960, 830, '你已经亲手做过一遍，现在只是认识新名字', { size: 46, weight: 700, color: MXU[0] });
  say('那为什么我们不一开始就用它呢？因为它非常庞大，光是编译就要很久，而且会把概念藏在框架后面。');
  say('现在，你已经亲手做过一遍了。学 MLIR，就只是认识新的名字而已。', { '新的名字': () => t.show() });
});

scene('新名字对照表', () => {
  const T = table(230, 110, [640, 820], [['我们的', 'MLIR 的'], ['Graph', 'module、func.func'], ['Node', 'operation'], ['Value，SSA', 'value，SSA'], ['Shape、DType', 'tensor<1x28x28x16xf32>'], ['Attrs', 'attributes'], ['verify', '每个 op 自己的 verifier'], ['PassManager', 'mlir::PassManager、mlir-opt']], { size: 38, h: 92, mono: [0, 1] });
  say('来看对照表。我们的 Graph，在 MLIR 里，是 module，还有函数。', { '对照表': T.on(0), 'Graph': T.on(1) });
  say('Node 叫做 operation，简称 op。Value 还是叫 value，而且一样是 SSA。', { 'Node': T.on(2), 'Value': T.on(3) });
  say('形状和数据类型，合在一起写成一个类型。最后面的 f32，就是数据类型。', { '形状': T.on(4) });
  say('设定叫做 attributes。检查函数，每一种运算都有自己的。', { '设定': T.on(5), '检查': T.on(6) });
  say('就连 pass manager，名字也一样。你看，全部都可以一对一，对应起来。', { 'pass': T.on(7) });
});

scene('方言：dialect', () => {
  heading('一种 IR 不够：每次只往下走一小步', { on: true });
  say('MLIR 最核心的概念，叫做 dialect，中文是方言。');
  const a = box(360, 330, 380, 120, '计算图', MXU, { size: 44 }), z = box(1560, 330, 380, 120, '指令', DMA, { size: 44 }), l = arrow([[560, 330], [1360, 330]], { width: 8 }), t = text(960, 290, '一大步', { size: 36, color: SOFT });
  say('我们的编译器，从计算图，直接跳到指令，只有两层。', { '计算图': () => a.show(), '直接': () => { l.to({ p: 1 }); t.show(); z.show(0.3, 0.4); } });
  const s = [0, 1, 2, 3, 4].map(i => box(320 + i * 320, 560 + i * 45, 270, 100, ['高层', '……', '……', '……', '低层'][i], [MXU, VPU, SPM, GOLD, DMA][i], { size: 38, solid: true }));
  say('MLIR 的主张是，两层不够，应该有很多层，每一次，都只往下走一小步。', { '很多层': () => showAll(s, 0.2) });
  say('每一层，都有自己的词汇。这一套词汇，就叫做一个方言。同一个程序里，可以混用很多个方言。');
  const e = text(960, 860, '从高层转成低层 = lowering（下降）', { size: 46, weight: 700, color: MXU[0] });
  say('而从高层转成低层的这个动作，叫做 lowering，就是下降的意思。', { 'lowering': () => e.show() });
});

scene('我们会用到的方言', () => {
  const T = table(150, 130, [300, 520, 800], [['方言', '负责', '例子'], ['func', '函数', 'func.func @model'], ['arith', '数字运算', 'arith.addf、arith.constant'], ['math', '数学函数', 'math.exp'], ['tensor', '不可变的张量', 'tensor.empty、tensor.pad'], ['linalg', '线性代数', 'linalg.matmul']], { size: 40, h: 110, mono: [0, 2] });
  say('我们只会用到五个方言。func，负责函数。', { '五个': T.on(0), 'func': T.on(1) });
  say('arith，负责数字的加减乘除。math，负责比较复杂的数学函数，例如 softmax 要用的指数。', { 'arith': T.on(2), 'math': T.on(3) });
  say('tensor，负责不可变的张量。', { 'tensor': T.on(4) });
  say('还有最重要的 linalg，也就是线性代数。矩阵乘法和卷积，都在这里。', { 'linalg': T.on(5) });
  const t = text(960, 850, '看到「点」就知道：前面是方言，后面是运算', { size: 42, weight: 600, color: MXU[0] });
  say('名字中间都有一个点。点的前面是方言，后面是运算。看到它，你就知道是哪一家的。', { '前面是': () => t.show() });
});

scene('一层一层往下降', () => {
  const f = figure(DIR + 'images/ch13_lowering.svg', { w: 1700 });
  f.show();
  say('这张图，就是同一个矩阵乘法，一层一层往下降的样子。');
  say('最左边，只说要做矩阵乘法。数据是不可变的值，就像我们的 Value。', { '最左边': () => f.spot('linalg + tensor', '值不可变') });
  say('第二层，决定结果要写进哪一块内存。', { '第二层': () => f.spot('linalg + memref', 'bufferization') });
  say('第三层，变成真正的循环，一个一个算。', { '第三层': () => f.spot('scf + memref', '结构化的循环') });
  say('第四层，循环变成跳转，几乎就是汇编了。', { '第四层': () => f.spot('cf + llvm', '几乎就是汇编') });
  say('最后，交给 LLVM，变成真正的机器码。', { '最后': () => f.spot('LLVM IR', '交给 LLVM') });
  f.clear();
  say('和我们的想法一样。不要一步到位，每一次，只解决一个问题。');
});

scene('读懂一行 MLIR', () => {
  const f = figure(DIR + 'images/ch13_anatomy.svg', { w: 1740 });
  f.show();
  say('第一次看 MLIR 的文字，很容易被吓到。我们来拆开看看。这一段，就是我们的编译器，输出的 ReLU。');
  say('最前面的百分之 7，是一个值，只会定义一次。', { '百分之': () => f.outline('值（SSA）', '跟第 01 章一样') });
  say('接着是运算的名字。linalg 方言里面的 generic。', { 'linalg': () => f.outline('操作 = 方言.名字', 'generic 操作') });
  say('再来，说明怎么走循环。每一个循环，都可以并行。', { '怎么走': () => f.outline('怎么走循环', '每个循环都可并行') });
  say('这里是类型，清楚地写出形状和数据类型。', { '类型': () => f.outline('类型', '与 dtype') });
  say('最后，大括号里面，装着一小段代码，描述每一个元素要怎么算。', { '大括号': () => f.outline('region（区域）', '每个元素怎么算') });
});

scene('linalg.generic：只说三件事', () => {
  heading('描述一组循环，但是不写出循环', { on: true });
  const l = bullets([['indexing_maps', '循环走到 (d0, d1) 时，要看每个张量的哪个位置'], ['iterator_types', 'parallel：可以任意并行　　reduction：要累加'], ['region', '每个元素怎么算']], { y: 280, gap: 170, size: 48 });
  say('这个 generic，是最特别的一个。它描述一组循环，但是不写出循环，只说三件事情。');
  say('第一，循环走到某个位置的时候，要看每个张量的哪一格。', { '第一': l.on(0) });
  say('第二，每一个循环，是可以任意并行，还是需要累加。', { '第二': l.on(1) });
  say('第三，每一个元素，要怎么算。', { '第三': l.on(2) });
  const t = text(960, 800, '写得这么明确 → 不用猜，就知道能不能融合、切块、并行', { size: 44, weight: 700, color: SPM[0] });
  say('因为写得这么明确，编译器不需要猜，就能知道，能不能融合，能不能切块，能不能并行。', { '不需要猜': () => t.show() });
  say('这正是我们在第 07 章和第 09 章，手动判断的事情。');
});

scene('加 bias，也是同一个 op', () => {
  heading('只要换一个 indexing map', { on: true });
  const x = Array.from({ length: 3 * 4 }, (_, i) => box(400 + (i % 4) * 130, 290 + Math.floor(i / 4) * 110, 122, 102, `${Math.floor(i / 4)},${i % 4}`, MXU, { size: 34, mono: true, r: 4 })), b = [0, 1, 2, 3].map(i => box(1220 + i * 130, 400, 122, 102, i, SPM, { size: 38, mono: true, r: 4 })), tt = [text(595, 640, '输出 (d0, d1)', { size: 38, weight: 600, on: true }), text(1415, 500, 'bias (d1)', { size: 38, weight: 600, on: true })];
  showAll(x, 0); showAll(b, 0);
  say('加上 bias，也是同一个运算，只要换一种对应的方式。');
  say('左边是输出，有两个维度。右边是 bias，只有一个维度。', { '左边': () => tt[0].pop(), '右边': () => tt[1].pop() });
  const m = text(960, 760, 'affine_map<(d0, d1) -> (d1)>', { size: 50, mono: true, weight: 700, color: MXU[0] });
  say('这个对应的意思是，不管在第几行，都只看第几列。', { '对应': () => m.show() });
  const hl = r => () => { x.forEach((e, i) => paint(e, Math.floor(i / 4) === r ? DMA : MXU)); b.forEach(e => e.pop()); };
  say('所以第 0 行，用这一组 bias。第 1 行，第 2 行，也都用同一组。', { '第 0 行': hl(0), '第 1 行': hl(1), '第 2 行': hl(2) });
  const u = text(960, 850, 'PyTorch 里的 broadcasting，就是这样表达的', { size: 38, color: SOFT });
  say('你在 PyTorch 里，常常用到的自动广播，在这里，就是这样表达的。', { '自动广播': () => u.show() });
});

scene('outs 是什么？', () => {
  const c = code(OUT, '  %1 = tensor.empty() : tensor<1x2xf32>', '  %3 = linalg.matmul', 60, 130, { size: 26, width: 1800 });
  c.show();
  say('还有一个常常让人疑惑的地方，就是 outs。');
  say('linalg 的每一个运算，都要说明，结果要从什么东西开始累加。', { '开始累加': () => c.focus('  %3 = linalg.matmul') });
  const s = ['0', '+ x·w', '+ x·w', '+ x·w', '= y'].map((v, i) => box(400 + i * 280, 480, 240, 110, v, i === 0 ? RED : i === 4 ? SPM : GRAY, { size: 40, mono: true }));
  say('矩阵乘法是一直加、一直加，所以一开始，必须是 0。', { '一直加': () => showAll(s, 0.2), '必须是': () => s[0].pop() });
  say('所以，要先做一个空的张量，用 fill，把它全部填成 0，再交给矩阵乘法。', { '空的': () => c.focus('tensor.empty'), 'fill': () => c.focus('linalg.fill'), '再交给': () => c.focus('  %3 = linalg.matmul') });
  const t = text(960, 720, '忘了填 0 → 从垃圾数字开始加', { size: 46, weight: 700, color: RED[0] });
  say('如果忘记填 0，就会从一堆垃圾数字开始加，答案当然是错的。', { '垃圾': () => t.show() });
});

scene('我们怎么产生它？', () => {
  const c = code(SRC, 'std::string def(const std::string& text) {', '^  }', 60, 160, { size: 28, width: 1800 });
  heading('直接印出文字，不需要连接 MLIR 的库', { on: true, y: 105, size: 46 });
  c.show();
  say('那我们要怎么产生 MLIR 呢？它的文字格式是公开的，所以直接印出文字就好，完全不需要连接它的库。');
  say('核心就是这个小函数。先取一个新的名字，百分之 0，百分之 1，这样一直往下。', { '新的名字': () => c.focus('fresh()') });
  say('写下一行，名字，等于，后面的内容。最后把名字传回去，给下一个运算使用。', { '写下': () => c.focus('body_ <<'), '传回去': () => c.focus('return name') });
  const d = code(SRC, 'std::string m = def("linalg.matmul ins(', 'outs(" + init', 60, 560, { size: 26, width: 1800 });
  say('例如矩阵乘法，就是把输入、权重，还有初始值的名字，填进这一行文字里。', { '矩阵': () => d.show() });
  const t = text(960, 830, '两边都是 SSA → 翻译几乎是一对一', { size: 44, weight: 700, color: SPM[0] });
  say('因为两边都是 SSA，所以翻译，几乎是一对一的。', { '一对一': () => t.show() });
});

scene('要小心的细节', () => {
  heading('细节，才是最容易出错的地方', { on: true });
  const l = bullets([['矩阵乘法的方向', 'MLIR 算 x · W，我们存的是 W · x → 权重要先转置'], ['最大池化，从负无穷开始', '写成十六进制 0xFF800000'], ['权重用十六进制输出', '十进制转来转去，会丢掉精度']], { y: 270, gap: 180, size: 46, color: DMA });
  say('但是，有几个细节要小心。第一，矩阵乘法的方向。', { '第一': l.on(0) });
  say('MLIR 算的是 x 乘 W，我们存的是 W 乘 x。所以权重，要先转置。');
  say('第二，最大池化，要从负无穷开始，不能从 0 开始。', { '第二': l.on(1) });
  say('第三，权重要用十六进制来输出。因为转成十进制，再转回来，可能会丢掉一点点精度。', { '第三': l.on(2) });
  const t = text(960, 850, '导出的是：图优化之后、量化之前的浮点图', { size: 40, color: SOFT });
  say('另外说明一下，我们导出的，是图优化以后，量化之前的浮点图。', { '量化之前': () => t.show() });
});

scene('跑起来', () => {
  const t = terminal(OUT, 'graph tiny {', '^}', { x: 60, y: 90, width: 1800, size: 28, lead: 1.4 });
  t.show(); t.reveal('graph tiny {', '^}');
  say('来看真实的输出。这是一张很小的图，只有一个全连接层，和一个 ReLU。');
  const u = terminal(OUT, 'func.func @model', '  %3 = linalg.matmul', { x: 60, y: 420, width: 1800, size: 22, lead: 1.55 });
  say('变成 MLIR 以后，全连接层，先是一个矩阵乘法。', { '变成': () => { u.show(); u.reveal('func.func @model', '  %3 = linalg'); }, '矩阵': () => u.focus('  %3 = linalg') });
  t.hide(); u.hide();
  const v = terminal(OUT, '  %4 = arith.constant', '    } -> tensor<1x2xf32>', { x: 60, y: 90, width: 1800, size: 24, lead: 1.6 });
  v.show(0.3, 0.3); v.reveal('  %4 = arith', '    } -> tensor');
  say('接着加上 bias。你看这一行，加法，就写在大括号里面。', { '加法': () => v.focus('arith.addf') });
  files['relu'] = window.reluText = files[OUT].split('\n').slice(files[OUT].split('\n').findIndex(l => l.startsWith('  // relu'))).slice(0, 8).join('\n');
  const w = terminal('relu', '  // relu', '    } -> tensor', { x: 60, y: 500, width: 1800, size: 24, lead: 1.6, title: '$ ' + OUT });
  say('ReLU 也一样，只是把加法，换成和 0 取最大值。', { 'ReLU': () => { w.show(); w.reveal('  // relu', '    } -> tensor'); }, '最大值': () => w.focus('arith.maximumf') });
});

scene('真的编译成机器码', () => {
  heading('四个关键的 pass', { on: true, y: 105 });
  const T = table(130, 165, [680, 980], [['参数', '做什么'], ['--one-shot-bufferize', 'tensor → memref：决定放在哪块内存'], ['--convert-linalg-to-loops', '矩阵乘法 → 三层循环'], ['--convert-scf-to-cf', '循环 → 跳转'], ['--convert-*-to-llvm', '全部变成 llvm 方言']], { size: 36, h: 96, mono: [0] });
  say('如果你想，还可以真的把它，编译成机器码。MLIR 自带一个工具，可以一个接一个地，套用 pass。', { '工具': T.on(0) });
  say('先决定，每一个值放在哪一块内存。这就相当于，我们的第 08 章。', { '先决定': T.on(1) });
  say('再把矩阵乘法，变成三层循环。循环，变成跳转。最后，全部变成 LLVM 的方言。', { '三层': T.on(2), '跳转': T.on(3), '最后': T.on(4) });
  files['mlir'] = '$ steps/ch13_mlir/run.sh cnn\ncnn: MLIR and our interpreter agree on 20 images, largest difference 5.1e-07';
  const t = terminal('mlir', '$ steps', 'cnn: MLIR', { x: 160, y: 700, width: 1600, size: 30, title: '终端' });
  say('最后和我们的解释器，对一下答案。20 张图片，最大的差距，只有千万分之五。', { '对一下': () => { t.show(); t.reveal('$ steps'); }, '最大的': () => t.reveal('cnn: MLIR') });
  say('又是同一套做法。有标准答案，才敢说自己是对的。');
});

scene('tensor 和 memref', () => {
  const a = box(510, 250, 760, 150, 'tensor', MXU, { size: 54, mono: true, solid: true }), b = box(1410, 250, 760, 150, 'memref', DMA, { size: 54, mono: true, solid: true });
  a.show(); b.show();
  say('有一个面试常常会问的问题，就是 tensor 和 memref，有什么差别。');
  const L = (x, s, o) => s.map((v, i) => text(x, 390 + i * 76, v, Object.assign({ size: 42 }, o))), p = L(510, ['数学上的值', '不可变，没有地址', '适合做优化']), q = L(1410, ['一块真正的内存', '可以读，可以写', '适合产生代码']);
  say('tensor 是数学上的值，不可变，也没有地址。所以很适合做优化。', { '数学': () => p[0].show(), '不可变': () => p[1].show(), '适合': () => p[2].show() });
  say('memref 是一块真正的内存，可以读，可以写。所以适合用来产生代码。', { '真正': () => q[0].show(), '可以读': () => q[1].show(), '适合': () => q[2].show() });
  const l = arrow([[560, 700], [1360, 700]], { width: 9, head: 28, color: SPM[0] }), t = text(960, 650, 'bufferization', { size: 46, weight: 700, color: SPM[0], mono: true }), u = text(960, 800, '数学上的值　→　真正的内存', { size: 42, color: SOFT });
  say('从前面变成后面，这个动作，叫做 bufferization。把这个词记起来。', { '动作': () => { l.to({ p: 1 }); t.show(); u.show(0.3, 0.4); } });
});

mistakesScene('接着看四个常见的错误。', [
  ['以为 MLIR 是一个 AI 编译器', '它是用来「做」编译器的工具箱', '第一个，以为 MLIR 是一个 AI 编译器。其实，它是用来做编译器的工具箱。', '工具箱'],
  ['忘了初始化 outs', '读到没写过的数据；先用 linalg.fill', '第二个，忘了初始化 outs，就会读到没有写过的数据。', '没有写过'],
  ['版本不同，语法不同', 'mlir-opt 报语法错误；我们固定在 LLVM 18', '第三个，版本不同，语法也会不同。所以我们固定使用第 18 版。', '固定'],
  ['pass 的顺序放错', '有些 op 没被转换，最后翻译失败；从高到低，一层一层来', '第四个，pass 的顺序放错了，有些运算没有被转换，最后就会翻译失败。要从高层到低层，一层一层来。', '失败'],
]);

quizScene(() => {
  heading('ReLU 全部都是 parallel，矩阵乘法却有 reduction。为什么？', { on: true, size: 44 });
  const a = box(500, 340, 760, 150, 'ReLU', VPU, { size: 48, sub: '["parallel", "parallel"]' }), b = box(1400, 340, 800, 150, 'matmul', MXU, { size: 48, sub: '["parallel", "parallel", "reduction"]' }); a.show(); b.show();
  say('来做一题。ReLU 的两个循环，都可以并行。但是矩阵乘法有三个循环，其中一个，却是累加。请问为什么？');
}, () => {
  const a = text(960, 510, 'ReLU：每个元素，各算各的', { size: 44 }), b = text(960, 620, 'y[i][j] = Σₖ x[i][k] · w[k][j]', { size: 54, mono: true, weight: 700, color: MXU[0] }), c = text(960, 740, '沿着 k 要累加 → 不能随便拆开，必须把结果合起来', { size: 44, weight: 600, color: SPM[0] });
  say('ReLU 的每一个元素，都是各算各的，彼此没有关系。', { '各算各的': () => a.show() });
  say('但是矩阵乘法的每一个输出，都是一整排的乘积，加起来的。', { '一整排': () => b.show() });
  say('沿着 k 这个方向，要累加。所以不能随便拆开，最后必须把结果合起来。', { '沿着': () => c.show() });
});

quizScene(() => {
  heading('如果要用 MLIR 重写我们的后端，你会定义哪些 op？', { on: true, size: 46 });
  const b = box(960, 330, 640, 130, 'tnpu 方言', GOLD, { size: 52, solid: true }); b.show();
  say('再想一题。如果要用 MLIR，重写我们的后端，你会定义一个什么样的方言？里面有哪些运算？');
}, () => {
  const n = [['tnpu.conv', '带 clamp_min 属性', MXU], ['tnpu.dma_load', 'DRAM → SPM', DMA], ['tnpu.dma_store', 'SPM → DRAM', DMA], ['tnpu.wait', '同步', RED]].map(([a, s, p], i) => box(360 + i * 400, 550, 380, 150, a, p, { size: 38, mono: true, sub: s }));
  say('例如，可以有一个卷积，带着夹住的设定。还有载入，存回，以及等待。', { '卷积': () => n[0].show(), '载入': () => n[1].show(), '存回': () => n[2].show(), '等待': () => n[3].show() });
  const t = text(960, 730, '操作对象：放在 SPM 的 memref', { size: 44, weight: 600 }), u = text(960, 820, '真实的芯片公司，就是这样做的', { size: 42, color: SOFT });
  say('它们操作的对象，就是放在片上内存的 memref。', { '对象': () => t.show() });
  say('真实的芯片公司，就是这样做的。替自己的芯片，定义一个专属的方言。', { '芯片公司': () => u.show() });
});

summaryScene([
  ['MLIR 是做编译器的框架', '总结一下。MLIR，是用来做编译器的框架。'],
  ['很多层方言，一步一步往下降', '它的核心，是有很多层的方言，一步一步往下降。'],
  ['我们的 IR，都能一对一对应过去', '我们自己写的 IR，每一个概念，都能一对一对应过去。'],
  ['直接输出文字，就能连接', '而且，只要直接输出文字，就能连接，不需要依赖它的库。'],
], ['下一章：全部串起来', '下一章，也是基础篇的最后一章。我们要把所有的东西，全部串起来。']);
