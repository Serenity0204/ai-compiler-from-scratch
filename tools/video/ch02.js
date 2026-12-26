// Chapter 02: from PyTorch to the IR.
// uses: steps/ch02_import/images/ch02_export.svg, steps/ch02_import/export.py, steps/ch02_import/importer.cpp, steps/ch02_import/dataset.cpp, models/mlp.tgraph, ./build/ch02_import
'use strict';
window.CHAPTER = 'TinyNPU · 第 02 章 导入 PyTorch 模型';
const DIR = 'steps/ch02_import/';

opening(2, '导入 PyTorch 模型', '编译器的前端', '大家好，这是第 02 章。今天我们要把一个真正训练好的 PyTorch 模型，带进我们的 C++ 程序。');

scene('训练和编译之间', () => {
  const a = box(330, 380, 440, 220, 'PyTorch', GOLD, { size: 54, sub: '负责训练' }), b = box(1590, 380, 440, 220, 'C++ 编译器', MXU, { size: 54, solid: true, sub: '负责编译' });
  a.show(); b.show();
  say('上一章，我们手写 add node，建了一张小图。可是真实的模型，有几十层，几万个权重，当然不可能手写。');
  const f = box(960, 380, 360, 180, '交接文件', DMA, { size: 46 }), l = [arrow([[560, 380], [770, 380]]), arrow([[1150, 380], [1360, 380]])];
  say('训练是 PyTorch 的强项，编译是我们的工作。两边需要一个交接的文件。', { '交接': () => { f.show(); l[0].to({ p: 1 }); l[1].to({ p: 1 }, 0.6, 0.4); } });
  const t = text(960, 620, '读取这个文件的部分，叫做「前端」frontend', { size: 46, weight: 700, color: MXU[0] });
  say('负责读这个文件的部分，就叫做编译器的前端。', { '前端': () => t.show() });
  const s = text(960, 730, '建筑师画好蓝图，施工队照着蓝图盖房子', { size: 40, color: SOFT });
  say('就像建筑师画好蓝图，交给施工队。施工队不需要知道，建筑师是怎么想出来的，只要蓝图写得够清楚。', { '蓝图': () => s.show() });
  const o = text(960, 840, '业界常见的蓝图：ONNX。我们的蓝图：打开就能看懂的文字', { size: 36, color: SOFT });
  say('业界常见的蓝图格式，叫做 ONNX。但是要读它，得带一个外部的库。所以我们自己定义一个，打开就能看懂的格式。概念是完全相同的。', { 'ONNX': () => o.show() });
});

scene('两个文件', () => {
  const f = figure(DIR + 'images/ch02_export.svg', { w: 1560 });
  f.show();
  say('一个模型，会变成两个文件。');
  say('第一个是文字文件。它写的是，有哪些运算，谁接着谁。人可以直接读。', { '文字文件': () => f.spot('mlp.tgraph', 'input x 1,1,28,28', 'node Relu relu1 fc1') });
  say('第二个是二进制文件，放所有的权重。一个浮点数接着一个浮点数，中间没有任何分隔。', { '二进制': () => f.spot('mlp.bin', '401408') });
  f.clear();
  say('为什么要分开？因为结构很小，适合用文字，方便检查。权重很多，用二进制，才不会浪费空间。');
});

scene('读懂 .tgraph', () => {
  const c = code('models/mlp.tgraph', 'tgraph 1', 'output softmax', 60, 100, { size: 27, width: 940, lead: 1.72 });
  c.show();
  say('我们打开真正的文件，来看一看。一行一件事，第一个词，说明这一行是什么。');
  const R = (y, a, b, pal) => [box(1220, y, 260, 84, a, pal, { size: 38, mono: true }), text(1380, y, b, { size: 32, anchor: 'start' })];
  const r = [R(200, 'input', '名字、形状', GRAY), R(330, 'const', '名字、形状、偏移', DMA), R(460, 'node', '运算、名字、输入', MXU), R(590, 'output', '名字', GRAY)], on = i => () => showAll(r[i]);
  say('input，是模型的输入。这里是一张 28 乘 28 的图片。', { 'input': () => { on(0)(); c.focus('input x'); } });
  say('const，是权重。后面有名字，形状，还有一个数字，说明数据放在哪里。', { 'const': () => { on(1)(); c.focus('const fc1.weight', 'const fc3.bias'); } });
  say('node，是一个运算。先写运算的种类，再写名字，最后写它的输入。它的结果，就和它同名。', { 'node': () => { on(2)(); c.focus('node Flatten', 'node Softmax'); }, '输入': () => c.focus('node Gemm fc1') });
  say('最后，output 是模型的输出。', { 'output': () => { on(3)(); c.focus('output softmax'); } });
  c.focus('node Gemm fc1');
  const g = text(1090, 730, 'Gemm：y = W · x + b', { size: 44, weight: 700, mono: true, anchor: 'start', color: MXU[0] });
  say('这里的 Gemm，就是全连接层。权重乘上输入，再加上 bias。这个名字，是沿用 ONNX 的习惯。', { 'Gemm': () => g.show() });
});

scene('字节偏移', () => {
  heading('const fc1.bias 128 401408', { on: true });
  say('刚才 const 后面那个数字，叫做字节偏移。意思是，从第几个字节开始。');
  const x0 = 160, b = [box(x0 + 560, 380, 1120, 130, 'fc1.weight', DMA, { size: 42, mono: true, r: 4 }), box(x0 + 1170, 380, 100, 130, 'fc1.bias', MXU, { size: 18, mono: true, r: 4 }), box(x0 + 1410, 380, 380, 130, 'fc2.weight ...', SPM, { size: 34, mono: true, r: 4 })];
  const o = [text(x0, 480, '0', { size: 34, mono: true, weight: 700 }), text(x0 + 1100, 480, '401408', { size: 34, mono: true, weight: 700, color: MXU[0], anchor: 'end' }), text(x0 + 1230, 480, '401920', { size: 34, mono: true, weight: 700, color: SPM[0], anchor: 'start' })];
  say('二进制文件，就是一条很长的格子。第一个权重，从 0 开始放。', { '一条': () => { b[0].show(); o[0].show(); } });
  const f1 = text(960, 610, '128 × 784 = 100,352 个数字', { size: 46, mono: true }), f2 = text(960, 700, '100,352 × 4 字节 = 401,408', { size: 46, mono: true, weight: 700, color: MXU[0] });
  say('它的形状是 128 乘 784，一共有 100352 个数字。', { '128#1': () => f1.show() });
  say('每个浮点数占 4 个字节，乘起来，就是 401408。', { '乘起来': () => f2.show() });
  say('所以下一个 bias，就从 401408 开始。和文件里写的一模一样。', { '下一个': () => { b[1].show(); o[1].show(); } });
  const f3 = text(960, 800, '401,408 + 128 × 4 = 401,920', { size: 46, mono: true, weight: 700, color: SPM[0] });
  say('bias 有 128 个数字，占 512 个字节。再往后，就是第二层的权重，从 401920 开始。', { '512#1': () => f3.show(), '第二层': () => { b[2].show(); o[2].show(); } });
});

scene('torch.fx：把模型录下来', () => {
  heading('用一个「假的」输入，跑一次 forward()', { on: true });
  say('那么，要怎么从 PyTorch 产生这两个文件呢？PyTorch 的模型，是一段会执行的代码。我们需要把它，变成一份清单。');
  const fake = box(260, 420, 260, 140, '假的 x', DMA, { size: 42, sub: '里面没有数字' }), lay = ['fc1', 'relu1', 'drop', 'fc2'].map((s, i) => box(660 + i * 290, 420, 200, 110, s, s[0] === 'f' ? MXU : s[0] === 'r' ? VPU : GRAY, { size: 38, solid: true, mono: true })), l = [0, 1, 2, 3].map(i => arrow([[i ? 662 + (i - 1) * 290 + 100 : 392, 420], [556 + i * 290, 420]]));
  say('PyTorch 有一个工具叫 torch fx。它会拿一个假的输入，去跑一次模型。', { '假的': () => fake.show() });
  const rec = ['Gemm　fc1', 'Relu　relu1', 'Identity　drop', 'Gemm　fc2'].map((s, i) => text(960, 620 + i * 68, `${i + 1}.  ${s}`, { size: 38, mono: true }));
  say('这个假的输入，里面没有数字。它只会做一件事，就是记录，有人对我做了什么。', { '记录': () => { lay.forEach((e, i) => { e.show(0.3, i * 0.7); l[i].to({ p: 1 }, 0.3, i * 0.7); rec[i].show(0.3, 0.3 + i * 0.7); }); } });
  say('等到跑完一次，就得到了一份完整的操作清单。这个过程，叫做追踪，英文是 trace。');
});

scene('代码：export.py', () => {
  const c = code(DIR + 'export.py', 'elif isinstance(m, nn.Linear)', 'raise NotImplementedError(f"module', 60, 100, { size: 21, width: 1800, lead: 1.45 });
  c.show();
  say('Python 这边的代码，就是看着清单，一个一个写出来。这里是其中一段。');
  say('如果是全连接层，就先把权重存起来。有 bias 的话，也一起存起来，再写一个 Gemm。', { '全连接层': () => c.focus('nn.Linear'), '权重存': () => c.focus('params = [add_const'), 'bias': () => c.focus('if m.bias is not None', 'params.append'), 'Gemm': () => c.focus('"Gemm"') });
  say('这里还有一个 MatMul。如果输入是一整句话，就改写成它。下面的 GELU 和 LayerNorm 也一样，都是给进阶篇的 GPT 用的，现在可以先跳过。', { 'MatMul': () => c.focus('# A sequence', '"Gemm"'), 'GELU': () => c.focus('nn.GELU', 'add_node("LayerNorm"') });
  say('遇到 Dropout 呢？它只有训练的时候才有用，推理的时候什么都不做，所以写成 Identity，意思是原封不动。', { 'Dropout': () => c.focus('nn.Dropout', 'add_node("Identity"') });
  say('如果是不认识的层，就直接报错。', { '直接报错': () => c.focus('raise NotImplementedError') });
  const t = text(1420, 800, '宁可拒绝，也不要悄悄漏掉一层', { size: 48, weight: 700, color: RED[0] });
  say('这是一个很重要的态度。宁可拒绝，也不要悄悄漏掉一层。', { '宁可': () => t.show() });
});

scene('存权重：add_const', () => {
  const c = code(DIR + 'export.py', 'def add_const(const_name', 'return const_name', 160, 130, { size: 30, width: 1600 });
  c.show();
  say('存权重的函数，做两件事。');
  say('先把目前文件的长度写下来，当作偏移。', { '长度': () => c.focus('len(blob)') });
  say('再把数字，接到二进制文件的尾巴。', { '接到': () => c.focus('blob.extend') });
  const cells2 = ['fc1.weight', 'fc1.bias', 'fc2.weight', '…'].map((s, i) => box(420 + i * 360, 700, 340, 110, s, [DMA, MXU, SPM, GRAY][i], { size: 34, mono: true }));
  say('就这么一直接下去，所有的权重，就整整齐齐地排好了。', { '一直': () => showAll(cells2, 0.4) });
});

scene('想自己训练的话', () => {
  heading('模型已经训练好，放在 models/ 里', { on: true });
  say('这里要先说明一下。模型已经训练好，放在项目里面了，所以你不需要安装 PyTorch，也能继续往下学。');
  files['训练'] = 'pip install torch numpy\npython steps/ch02_import/train.py --mnist 放四个gz文件的目录';
  const c = terminal('训练', 'pip', 'python', { x: 160, y: 270, width: 1600, size: 34, title: '终端' });
  say('如果想自己训练一次，只要两个命令。先安装 PyTorch，再执行训练的脚本，告诉它 MNIST 的图片放在哪里。', { '两个命令': () => c.show(), '安装': () => c.reveal('pip'), '脚本': () => c.reveal('python') });
  const t = chain(['训练', '导出', '.tgraph + .bin'], 420, 520, 640, { w: 380, h: 110, size: 40, pal: (n) => n === '训练' ? GOLD : n === '导出' ? MXU : DMA, mono: false });
  say('训练完成以后，脚本会自动导出刚才那两个文件。', { '导出': () => t.show() });
  const m = text(960, 830, 'MNIST：手写数字 0 到 9，每张 28 × 28 的灰阶图片', { size: 38, color: SOFT });
  say('MNIST 是一个很有名的数据集，里面全部都是手写的数字，每一张，都是 28 乘 28 的灰阶图片。', { 'MNIST': () => m.show() });
});

scene('两个示范模型', () => {
  const a = box(500, 210, 700, 110, 'MLP', DMA, { size: 52, solid: true }), b = box(1420, 210, 700, 110, 'CNN', MXU, { size: 52, solid: true });
  a.show(); b.show();
  const L = (x, y, s, o) => text(x, y, s, Object.assign({ size: 36 }, o));
  const a1 = L(500, 330, '3 个全连接层 + ReLU + Dropout'), b1 = L(1420, 330, '5 个卷积 + BatchNorm + 残差 + 池化');
  say('基础篇，会使用两个示范的模型，都是用来辨认手写数字的。进阶篇，才会换成 GPT。');
  say('第一个是 MLP，只有三个全连接层，最简单。', { 'MLP': () => { a.pop(); a1.show(); } });
  say('第二个是小型的 CNN，有五个卷积，还有残差连接，就像迷你版的 ResNet。', { 'CNN': () => { b.pop(); b1.show(); } });
  const P1 = bar(160, 500, 700, 109386, 109386, DMA, { unit: ' 个权重', h: 70, size: 32 }), P2 = bar(1080, 500, 700, 29162, 109386, MXU, { unit: ' 个权重', h: 70, size: 32 });
  say('它们的体质刚好相反。MLP 有十万个权重，CNN 只有不到三万个。', { '十万': () => P1.grow(), '不到三万': () => P2.grow() });
  const M1 = bar(160, 650, 700, 109184, 5532544, DMA, { unit: ' 次乘加', h: 70, size: 32 }), M2 = bar(1080, 650, 700, 5532544, 5532544, MXU, { unit: ' 次乘加', h: 70, size: 32 });
  say('可是说到计算量，CNN 却是 MLP 的 50 倍。', { '计算量': () => M1.grow(), '50 倍': () => M2.grow() });
  const t = text(960, 810, '一个忙着搬数据，一个忙着计算', { size: 46, weight: 700 });
  say('一个忙着搬数据，一个忙着计算。所以同样的优化，对它们的效果会差非常多。后面你会亲眼看到。', { '一个': () => t.show() });
});

scene('C++ 端：读取文件', () => {
  const c = code(DIR + 'importer.cpp', 'while (std::getline(file, line)) {', "keyword[0] == '#'", 110, 120, { size: 32, width: 1700 });
  c.show();
  say('现在换到 C++ 这一边。读取的主体，就是一个循环，一次读一行。', { '循环': () => c.focus('while (std::getline') });
  const line = box(960, 620, 1500, 90, 'const fc1.bias 128 401408', DMA, { size: 40, mono: true }), parts = ['const', 'fc1.bias', '128', '401408'].map((s, i) => box(400 + i * 373, 780, 330, 90, s, MXU, { size: 36, mono: true }));
  say('这里用到一个工具，叫 istringstream。它可以把一行文字，当成键盘输入来读，自动按照空格切开。', { 'istringstream': () => c.focus('istringstream is(line)'), '一行文字': () => line.show(), '切开': () => showAll(parts, 0.15) });
  say('先读出第一个词，再看看它是什么，决定要怎么处理。', { '第一个词': () => { c.focus('is >> keyword'); parts[0].pop(); } });
});

scene('importer 的五个步骤', () => {
  heading('从一行文字，到一张图', { on: true });
  const S = [['1', '读一行，按空格切开'], ['2', '名字 → 编号'], ['3', '从 .bin 复制权重'], ['4', 'add_node 推导形状'], ['5', 'verify 检查整张图']], P = [GRAY, VPU, DMA, MXU, SPM], r = S.map(([n, s], i) => [box(520, 270 + i * 125, 90, 90, n, P[i], { size: 44, solid: true, r: 45 }), text(610, 270 + i * 125, s, { size: 46, anchor: 'start', weight: 600 })]), on = i => () => showAll(r[i]);
  say('在看细节之前，先看清楚全部的步骤。一共有五步。');
  say('第一步，读一行，按照空格切开。第二步，把名字，换成编号。', { '第一步': on(0), '第二步': on(1) });
  say('第三步，如果是权重，就从二进制文件里复制过来。', { '第三步': on(2) });
  say('第四步，如果是运算，就加进图里，顺便把形状推导出来。', { '第四步': on(3) });
  say('第五步，全部读完以后，用上一章的 verifier，检查整张图。', { '第五步': on(4) });
});

scene('符号表：名字变编号', () => {
  heading('std::map<std::string, int> symbols', { on: true });
  say('第二个工具是 map，也就是字典。为什么需要字典？因为文件里用的是名字，而我们的 IR，用的是编号。');
  const t = table(260, 240, [460, 220], [['名字', '编号'], ['x', '0'], ['fc1.weight', '1'], ['fc1.bias', '2'], ['flatten', '7'], ['fc1', '8']], { size: 36, h: 84, mono: [0, 1] });
  t.show();
  const a = box(1420, 330, 780, 100, 'node Gemm fc1 flatten,fc1.weight,fc1.bias', GRAY, { size: 28, mono: true }), b = box(1420, 600, 780, 100, 'inputs = {7, 1, 2}', MXU, { size: 40, mono: true, solid: true }), l = arrow([[1420, 385], [1420, 545]]), n = text(1450, 465, '查字典', { size: 34, anchor: 'start', color: SOFT });
  say('例如读到第一个全连接层。它的输入，写的是三个名字。查一下字典，就变成三个编号，7、1、2。', { '三个名字': () => a.show(), '查一下': () => { l.to({ p: 1 }); n.show(); }, '三个编号': () => b.show() });
  const s = text(960, 860, '编译器里，这叫做「符号表」symbol table', { size: 42, weight: 700, color: MXU[0] });
  say('在编译器里，这种字典有一个专门的名字，叫做符号表。', { '符号表': () => s.show() });
});

scene('读权重，读运算', () => {
  const c = code(DIR + 'importer.cpp', 'std::string name, shape;\n'.trim(), 'symbols[name] = g.add_constant', 60, 100, { size: 24, width: 1800, lead: 1.5 });
  c.show();
  say('读到 const 的时候，就从二进制文件里，把权重复制过来。', { '复制': () => c.focus('std::memcpy') });
  say('不过在复制之前，有一行很重要的检查。文件够不够长？', { '检查': () => c.focus('weight file is too small') });
  const t = text(960, 690, '文件是外面来的，永远不要相信它', { size: 50, weight: 700, color: RED[0] });
  say('文件是外面来的，永远不要相信它。如果文件被截断了，而我们没有检查，就会读到不属于我们的内存。', { '永远': () => t.show() });
  c.hide(); t.hide();
  const d = code(DIR + 'importer.cpp', 'std::vector<int> inputs;', 'inputs.push_back(symbols[in]);', 110, 160, { size: 30, width: 1700 });
  d.show();
  say('读到 node 的时候，先检查每个输入，是不是都已经定义过，再查符号表。', { '检查': () => d.focus('symbols.count(in) > 0'), '查符号表': () => d.focus('inputs.push_back') });
  const n = text(960, 620, '形状不用写在文件里：第 01 章的形状推导会自己算', { size: 40, weight: 600, color: SPM[0] });
  say('最后呼叫 add node，把运算加进图里。注意，形状不用写在文件里，因为上一章的形状推导，会自己算出来。', { '形状': () => n.show() });
});

files['错误信息'] = "$ ./build/tnc build/broken.tgraph\ntnc: error: build/broken.tgraph:12: unknown op Rellu";
scene('好的错误信息', () => {
  const t = terminal('错误信息', '$ ./build', 'unknown op', { x: 160, y: 220, width: 1600, size: 36, title: '终端' });
  t.show();
  say('还有一个小细节。如果文件写错了，会怎么样？我们故意把一个 Relu，多打了一个字母。', { '故意': () => t.reveal('$ ./build') });
  say('程序会直接告诉你，哪一个文件，第几行，错在哪里。', { '哪一个文件': () => t.reveal('unknown op').focus('unknown op') });
  const m = text(960, 600, '好的错误信息，是专业工具和玩具的差别之一', { size: 44, weight: 600, color: MXU[0] });
  say('好的错误信息，可以省下大量的时间。这也是专业工具和玩具的差别之一。', { '专业工具': () => m.show() });
});

scene('字节顺序', () => {
  heading('同一个数字，两种放法：0x01020304', { on: true });
  const row = (y, name, v, pal, note) => [text(420, y, name, { size: 40, weight: 700, anchor: 'end' }), ...cells(480, y, v, { w: 160, h: 110, pal, size: 44, mono: true }), text(1170, y, note, { size: 34, anchor: 'start', color: SOFT })];
  const a = row(350, 'little-endian', ['04', '03', '02', '01'], SPM, '低位在前：x86、ARM 电脑'), b = row(570, 'big-endian', ['01', '02', '03', '04'], DMA, '高位在前：MNIST 的图片文件');
  say('再讲一个读二进制文件时，会遇到的问题，叫做字节顺序。一个整数有 4 个字节，哪一个放前面呢？');
  say('我们的电脑，都是低位在前。权重文件也用同样的顺序，所以可以直接复制。', { '低位': () => showAll(a, 0.06) });
  say('但是 MNIST 的图片文件，刚好相反，是高位在前。所以读它的时候，要自己动手，把四个字节拼起来。', { '高位': () => showAll(b, 0.06) });
  const c = text(960, 780, '(p[0] << 24) | (p[1] << 16) | (p[2] << 8) | p[3]', { size: 40, mono: true, color: MXU[0] });
  say('方法就是，把每个字节移到正确的位置，再合起来。', { '移到': () => c.show() });
});

scene('跑起来：两个模型', () => {
  const t = terminal('./build/ch02_import', '== 1.', 'return %softmax', { y: 100, size: 26, lead: 1.55 });
  t.show();
  say('来看真实的输出。', { '输出': () => t.reveal('== 1.', '  ops: Add') });
  say('MLP 有 8 个 Node，十万个参数。CNN 有 22 个 Node，参数只有两万九千个。', { 'MLP': () => t.focus('mlp: 8 nodes', '  ops: Flatten'), 'CNN': () => t.focus('cnn: 22 nodes', '  ops: Add') });
  say('这是 MLP 变成 IR 之后的样子。', { 'IR': () => t.unfocus().reveal('== 2.', 'return %softmax') });
  say('你看，形状全部都推导出来了。从 784，到 128，再到 64，最后是 10 个分数。', { '784#1': () => t.focus('%flatten = '), '128#1': () => t.focus('%fc1 = '), '64#1': () => t.focus('%fc2 = '), '10 个#1': () => t.focus('%fc3 = ') });
  say('中间有一个 Identity，就是训练用的 Dropout。第 04 章，我们会把它删掉。', { 'Identity': () => t.focus('%drop = ') });
});

scene('跑起来：一张图片', () => {
  const t = terminal('./build/ch02_import', '== 3.', 'label 7', { x: 460, y: 80, width: 1000, size: 24, lead: 1.36 });
  t.show(); t.reveal('== 3.', 'label 7', 0.05);
  say('最后把一张图片印出来。这是用字符画的，看得出来，是一个 7。', { '是一个': () => t.focus('label 7') });
  say('到这里，真正的模型，真正的图片，都已经进到我们的 C++ 程序里了。');
});

mistakesScene('接着看四个常见的错误。', [
  ['导出之前，忘了 model.eval()', 'BatchNorm 和 Dropout 用训练模式，答案不同', '第一个，导出之前，忘了切换到推理模式。BatchNorm 和 Dropout 会用训练时的行为，答案就不一样。', '答案'],
  ['nn.Linear 的权重方向搞反', 'PyTorch 是 [输出, 输入]；刚好是方阵时不会报错', '第二个，把权重的方向搞反。PyTorch 是输出在前，输入在后。如果刚好是方阵，形状检查也发现不了。', '输出在前'],
  ['偏移用「第几个数字」', '要用「第几个字节」，否则会读到别人的权重', '第三个，偏移写成了第几个数字，而不是第几个字节。这样会读到别人的权重。', '第几个字节'],
  ['用文字模式，打开二进制文件', 'Windows 上会偷偷改掉某些字节；要加 std::ios::binary', '第四个，用文字模式，去打开二进制的文件。在 Windows 上，某些字节会被偷偷改掉。打开的时候，要说明这是二进制。', '偷偷'],
]);

quizScene(() => {
  heading('const fc2.weight 64,128 401920　　fc2.bias 从哪里开始？', { on: true, size: 44 });
  say('来做一题。第二层的权重，形状是 64 乘 128，从 401920 开始。请问，它的 bias，从第几个字节开始？');
}, () => {
  const a = text(960, 360, '64 × 128 × 4 = 32,768 字节', { size: 56, mono: true }), b = text(960, 500, '401,920 + 32,768 = 434,688', { size: 56, mono: true, weight: 700, color: MXU[0] });
  say('64 乘 128，再乘 4 个字节，是 32768。', { '64#1': () => a.show() });
  say('加上起点，答案是 434688。', { '答案': () => b.show() });
  const c = code('models/mlp.tgraph', 'const fc2.weight', 'const fc2.bias', 460, 620, { size: 36, width: 1000 });
  say('对照一下文件，完全正确。', { '对照': () => c.show().focus('const fc2.bias') });
});

quizScene(() => {
  heading('如果要支持 LeakyReLU，哪些地方要改？', { on: true });
  const t = text(960, 260, 'LeakyReLU(x) = x > 0 ? x : 0.01 × x', { size: 44, mono: true });
  say('再来一题，这题很实际。如果想要支持一个新的运算，叫做 Leaky ReLU，负数不是变成 0，而是乘上一个很小的数字。', { '负数': () => t.show() });
  say('那么，Python 和 C++ 两边，各要改哪些地方？');
}, () => {
  const l = [['export.py', '多认一种层，把那个小数字写成设定', GOLD], ['graph.h', 'OpKind 和名字表，加一项；Attrs 加一个字段', MXU], ['importer.cpp', '认得这个新的设定', DMA], ['infer_shape', '加一个 case：形状不变', SPM], ['interpreter.cpp', '加上真正的计算（第 03 章）', VPU]].map(([a, b, p], i) => [box(500, 380 + i * 105, 460, 84, a, p, { size: 34, mono: true, solid: true }), text(770, 380 + i * 105, b, { size: 38, anchor: 'start' })]), on = i => () => showAll(l[i]);
  say('Python 那边，要多认识一种层，并且把那个小数字，写成设定。', { 'Python': on(0) });
  say('C++ 这边，图的定义要多一种运算，importer 要认得新的设定。', { '定义': on(1), 'importer': on(2) });
  say('形状推导要加一个情况。最后，解释器要加上真正的计算。', { '形状': on(3), '解释器': on(4) });
  say('新增一个运算，会牵动每一层。这就是真实的编译器维护者，每天在做的事。');
});

summaryScene([
  ['前端：把外部格式翻译成 IR，挡住坏输入', '总结一下。前端负责把外部的格式，翻译成 IR，并且挡住所有的坏输入。'],
  ['结构用文字，数据用二进制，用偏移连起来', '结构用文字，数据用二进制，两边用字节偏移连起来。'],
  ['torch.fx 用假的输入，录下整个模型', 'torch fx 用一个假的输入，把整个模型录下来。'],
  ['符号表：名字 → 编号', '符号表，把名字对应到编号。'],
], ['下一章：参考解释器', '下一章，我们要写一个最笨、但是最可靠的解释器，让这个模型真的算出答案。']);
