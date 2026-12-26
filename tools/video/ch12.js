// Chapter 12: the runtime.
// uses: steps/ch12_runtime/program.h, steps/ch12_runtime/runtime.cpp, steps/ch12_runtime/images/ch12_runtime.svg, ./build/ch12_runtime
'use strict';
window.CHAPTER = 'TinyNPU · 第 12 章 Runtime';
const DIR = 'steps/ch12_runtime/', SRC = DIR + 'runtime.cpp', OUT = './build/ch12_runtime';

opening(12, 'Runtime', '编译一次，执行很多次', '大家好，这是第 12 章，runtime。今天我们要把编译的结果，存成一个文件，再用一个完全独立的程序，把它载入，并且真的跑起来。');

scene('两个程序', () => {
  heading('编译和执行，是两件事', { on: true });
  const a = box(480, 330, 680, 260, '编译器', MXU, { size: 56, sub: '开发者的电脑，做一次' }), b = box(1440, 330, 680, 260, 'Runtime', SPM, { size: 56, sub: '用户的装置，做几百万次' }), l = arrow([[840, 330], [1080, 330]], { width: 9, head: 28 }), f = text(960, 285, '.tnpu 文件', { size: 32, weight: 700 });
  say('编译，在开发者的电脑上，只做一次。执行，在用户的装置上，可能要做几百万次。', { '开发者': () => a.show(), '用户': () => { b.show(); l.to({ p: 1 }); f.show(0.3, 0.4); } });
  say('所以，这两件事，应该是两个不同的程序。装置上的那一个，就叫做 runtime，中文叫运行时。', { '装置上的': () => b.pop() });
  const r = bullets(['载入程序', '准备内存', '启动加速器', '把结果拿回来'], { x: 470, y: 560, gap: 72, size: 40, color: SPM });
  say('它负责载入程序，准备内存，启动加速器，最后把结果拿回来。', { '载入': r.on(0), '准备': r.on(1), '启动': r.on(2), '结果': r.on(3) });
  const t = text(1400, 620, '编译器 = 食谱作者', { size: 42 }), u = text(1400, 700, 'runtime = 照着做的厨师', { size: 42 }), v = text(1400, 800, '又小又笨，才是好的 runtime', { size: 44, weight: 700, color: SPM[0] });
  say('打个比方，编译器是写食谱的人，runtime 是照着做的厨师。厨师不需要知道，食谱是怎么研发出来的。', { '写食谱': () => t.show(), '厨师': () => u.show() });
  say('所以，一个好的 runtime，应该又小又笨。所有聪明的决定，都在编译的时候，做完了。', { '又小': () => v.show() });
});

scene('一张图看懂', () => {
  const f = figure(DIR + 'images/ch12_runtime.svg', { w: 1640 });
  f.show();
  say('左边是编译期。导入，优化，融合，规划内存，产生指令，全部都在这里，慢慢地想。', { '左边': () => f.spot('编译期', '慢慢想') });
  say('中间就是编译好的文件。有常量，前处理的步骤，260 条指令，还有后处理的步骤。', { '中间': () => f.spot('cnn.tnpu', '后处理步骤') });
  say('右边是运行期。先载入一次，然后每一张图片，都重复下面这几个步骤。', { '右边': () => f.spot('运行期', '每张图片') });
  f.clear();
  say('就像你的手机里，不需要安装 PyTorch，也能跑人脸识别的模型。');
});

scene('中间的合约', () => {
  const c = code(DIR + 'program.h', 'struct Program {', '^};', 60, 90, { size: 25, width: 1800, lead: 1.45 });
  c.show();
  say('两边唯一的连接，就是这个结构，Program。', { '这个结构': () => c.focus('struct Program') });
  say('先记住，这个程序，是为哪一种硬件编译的。', { '哪一种': () => c.focus('HwConfig hw') });
  say('常量，就是权重和参数表。还有总共需要多少主内存。', { '常量': () => c.focus('constants;'), '总共': () => c.focus('dram_bytes') });
  say('接着是执行的顺序。先在 CPU 上做前处理，再把输入，放到指定的地址。', { '前处理': () => c.focus('pre;'), '指定的': () => c.focus('input_addr') });
  say('跑完加速器的指令，从指定的地址拿出结果，最后做后处理。', { '加速器': () => c.focus('instrs;'), '拿出': () => c.focus('output_addr'), '后处理': () => c.focus('post;') });
  say('最后面的 max position，是进阶篇的 GPT 才会用到的。我们的图片模型，永远是 0。', { 'max': () => c.focus('// Chapter 20', 'int max_position') });
});

scene('消失的概念', () => {
  heading('Program 里面，没有这些词', { on: true });
  const b = ['Graph', 'Conv2D', 'BatchNorm', 'Tensor 名字'].map((s, i) => box(330 + i * 420, 320, 380, 130, s, GRAY, { size: 42, mono: true }));
  showAll(b, 0.1);
  say('你注意到了吗？里面没有图，没有卷积，也没有 BatchNorm。', { '没有图': () => b[0].to({ o: 0.25 }), '卷积': () => b[1].to({ o: 0.25 }), 'BatchNorm': () => { b[2].to({ o: 0.25 }); b[3].to({ o: 0.25 }); } });
  const t = text(960, 480, '编译完之后，只剩下：指令 + 数据', { size: 54, weight: 700, color: MXU[0] });
  say('这些概念，在编译的时候，就全部消失了。只剩下指令，和数据。', { '只剩下': () => t.show() });
  const c = chain(['tnrun', 'tnpu_runtime'], 560, 700, 640, { w: 480, h: 110, size: 42, mono: true, pal: () => SPM }), x = box(960, 820, 480, 100, '编译器的代码', RED, { size: 38 });
  say('而且，我们用 CMake 来强制这个分离。执行的程序，只连接 runtime 的部分。', { '只连接': () => c.show() });
  say('如果 runtime，不小心用到了编译器的函数，程序在连接的时候，就会直接失败。', { '不小心': () => x.show(), '失败': () => x.pop() });
  say('靠工具来保证规则，永远比靠人记得，更可靠。');
});

scene('Session：准备一次', () => {
  const c = code(SRC, 'Session::Session(const std::vector<Program>& programs', '^}', 60, 90, { size: 25, width: 1800, lead: 1.5 });
  c.show();
  say('Runtime 的核心，是一个类，叫做 Session。先看它的构造函数。', { '构造': () => c.focus('Session::Session') });
  say('它可以收下好几个程序，那是进阶篇才需要的。我们现在，只会给它一个。', { '好几个': () => c.focus('std::vector<Program>& programs') });
  say('它只做一次的事情，都放在这里。先准备好设备，分配主内存。', { '设备': () => c.focus('device_(make(') });
  say('这个设备，现在是第 06 章的模拟器。但是 Session 并不知道，所以到了硬件篇，可以直接换成真正的电路。', { '模拟器': () => c.focus('device_(make(') });
  say('再检查一次，指令有没有竞态。', { '检查': () => c.focus('check_races') });
  say('最后，把权重复制进去。', { '权重': () => c.focus('write_dram(0') });
  c.unfocus();
  const t = text(960, 640, '权重有 30,288 字节，每张图片都重新复制？浪费！', { size: 44, weight: 600 });
  say('如果每一张图片，都重新复制一次权重，就白白浪费了时间。', { '重新': () => t.show() });
  const u = ['ONNX Runtime', 'TensorRT', '我们的 TinyNPU'].map((s, i) => box(450 + i * 510, 750, 460, 100, s, i === 2 ? SPM : GRAY, { size: 40, solid: i === 2 })), v = text(960, 860, 'Session session(program);　然后一直 session.run(image)', { size: 40, mono: true });
  say('先建立 session，再反复地执行。业界的 ONNX Runtime、TensorRT，也都是这样用的。', { '业界': () => showAll(u, 0.15), '这样用': () => v.show() });
});

scene('每次执行，只要五步', () => {
  heading('session.run(image)', { on: true });
  const s = [['前处理', 'CPU：转置、量化', GRAY], ['写入输入', '→ DRAM 的 42832', DMA], ['启动加速器', '260 条指令', MXU], ['读出结果', '← DRAM 的 30288', DMA], ['后处理', 'CPU：反量化、softmax', GRAY]].map(([a, b, c], i) => box(230 + i * 365, 330, 330, 170, a, c, { size: 38, sub: b }));
  say('准备好以后，每一次执行，只要五个步骤。');
  say('第一，在 CPU 上做前处理，把图片转成整数。', { '前处理': () => s[0].show() });
  say('第二，把输入写进主内存。第三，启动加速器，跑完所有的指令。', { '写进': () => s[1].show(), '启动': () => s[2].show() });
  say('第四，把结果读出来。第五，做后处理，得到每个数字的概率。', { '读出来': () => s[3].show(), '后处理': () => s[4].show() });
  const c = code(SRC, 'stats_ = device_->run(program.instrs', 'stats_ = device_->run(program.instrs', 60, 520, { size: 32, width: 1800 });
  say('而启动加速器，在代码里只有一行。因为所有困难的事，编译器都已经做完了。', { '一行': () => c.show() });
  say('后面的 position，也是留给 GPT 的。图片模型不用管它，永远是 0。', { 'position': () => c.focus('position') });
  const t = text(960, 760, '真实的 NPU：写几个寄存器，按下「开始」，等中断', { size: 42, color: SOFT });
  say('如果是真实的芯片，这一行会变成，写几个寄存器，按下开始，然后等它通知你做完了。', { '寄存器': () => t.show() });
});

scene('文件格式', () => {
  heading('.tnpu：二进制文件', { on: true });
  const L = [['TNPU', 4, MXU], ['版本', 3, VPU], ['硬件', 3, GRAY], ['常量', 8, DMA], ['前处理', 3, SPM], ['260 条指令', 6, MXU], ['后处理', 3, SPM]], W = 1680 / 30;
  let x = 120; const b = L.map(([n, w, p]) => { const e = box(x + w * W / 2, 310, w * W - 6, 130, n, p, { size: 34, r: 4, solid: true }); x += w * W; return e; });
  say('接着看文件的格式。它是一个二进制文件。', { '二进制': () => showAll(b, 0.1) });
  say('最开头，是四个字母，T N P U。这叫做魔术数字，用来认出，这是什么类型的文件。', { '四个字母': () => b[0].pop() });
  const t = text(960, 480, '魔术数字（magic number）：打开错的文件，马上就知道', { size: 40, weight: 600, color: MXU[0] });
  say('如果你不小心，打开了一张照片，它马上就会知道不对。', { '不对': () => t.show() });
  say('接着是版本号。这个很重要。以后格式改变了，旧的 runtime，可以清楚地说，我看不懂这个版本。', { '版本号': () => b[1].pop() });
  const u = text(960, 570, '版本号：清楚地说「看不懂」，而不是读出一堆乱码', { size: 40, weight: 600, color: VPU[0] });
  say('而不是读出一堆乱码，然后算出奇怪的答案。', { '乱码': () => u.show() });
  const v = text(960, 720, '每一个长度，都要检查', { size: 50, weight: 700, color: RED[0] }), w = text(960, 800, '测试：把文件从各种位置截断 → 每次都要得到清楚的错误', { size: 38, color: SOFT });
  say('还有，读取的时候，每一个长度都要检查。文件可能坏掉，也可能是有人故意改的。', { '检查': () => v.show() });
  say('所以我们有一个测试，把文件从各种位置切断，每一次，都必须得到清楚的错误，不可以崩溃。', { '切断': () => w.show() });
});

scene('跑起来：做了什么', () => {
  const t = terminal(OUT, '== 1.', 'answer:', { y: 130, size: 25, lead: 1.9 });
  t.show();
  say('来看实际的输出。载入的时候，把三万多个字节的常量，放到地址 0。', { '载入': () => t.reveal('== 1.', 'load:'), '常量': () => t.focus('load:') });
  say('执行的时候，写入输入，跑 260 条指令，再读出结果。', { '执行': () => { t.reveal('run:'); t.focus('run:'); } });
  say('答案是 7，几乎百分之百确定。', { '答案': () => { t.reveal('answer:'); t.focus('answer:'); } });
  const lit = (r, c) => (r >= 6 && r <= 8 && c >= 7 && c <= 20) || (r > 8 && r < 23 && Math.abs(c - (19.5 - (r - 8) * 0.55)) < 1.6);
  const g = group(() => Array.from({ length: 28 * 28 }, (_, i) => svg('rect', { x: (i % 28 - 14) * 12, y: (Math.floor(i / 28) - 14) * 12, width: 11, height: 11, fill: lit(Math.floor(i / 28), i % 28) ? MXU[0] : LINE })), { x: 960, y: 640 });
  say('这就是整个项目，从训练好的模型，到加速器算出答案，第一次完整地走完。', { '第一次': () => g.show() });
});

scene('性能分析', () => {
  const t = terminal(OUT, '== 2.', '  VPU busy', { y: 110, size: 32, lead: 1.7 });
  t.show();
  say('Runtime 还可以帮我们做性能分析，也就是 profiling。', { '性能分析': () => t.reveal('== 2.', '  VPU busy') });
  say('总共 31891 个周期。五百五十万次乘加，和第 03 章用公式算的，完全一样。', { '31891#1': () => t.focus('total'), });
  say('搬运工，68.6%。矩阵单元，94.6%。向量单元，7.9%。', { '68.6%': () => t.focus('  DMA'), '94.6%': () => t.focus('  MXU'), '7.9%': () => t.focus('  VPU') });
  const a = text(960, 590, '68.6 + 94.6 + 7.9 = 171.1%', { size: 50, mono: true, weight: 700, color: SPM[0] }), b = text(960, 680, '超过 100%：真的在同时工作', { size: 42, weight: 600 }), c = text(960, 800, '瓶颈是 MXU → 减少计算量，或者换大一点的阵列', { size: 42, color: MXU[0], weight: 600 });
  say('三个加起来，是 171%。超过一百，就代表它们，真的在同时工作。', { '171%': () => a.show(), '同时': () => b.show() });
  say('瓶颈是矩阵单元。如果还要更快，就要减少计算量，或者换一个大一点的阵列。', { '瓶颈': () => c.show() });
});

scene('每一组花了多少时间', () => {
  const t = terminal(OUT, '== 3.', '  fc  ', { y: 100, size: 26, lead: 1.55 });
  t.show();
  say('还可以看得更细。每一条指令，都带着一个标签，记录它属于第几组。所以可以把时间，算到每一组的头上。', { '更细': () => t.reveal('== 3.', '  fc  ') });
  const R = [['conv1', 0, 8336], ['conv2', 195, 21100], ['conv3 …', 571, 23704], ['conv4', 19592, 27806], ['conv5', 627, 31781], ['fc', 27440, 31891]], X = v => 420 + v / 31891 * 1350, b = R.map(([n, s, e], i) => [text(390, 575 + i * 58, n, { size: 30, mono: true, anchor: 'end' }), box((X(s) + X(e)) / 2, 575 + i * 58, X(e) - X(s), 42, '', [MXU, SPM, DMA, VPU, GOLD, RED][i], { r: 5, solid: true })]);
  say('把开始和结束的时间，画出来看看。每一组，都互相重叠。', { '画出来': () => b.forEach((e, i) => showAll(e, 0)) });
  say('第二个卷积，在第 195 个周期，就先载入权重了。那个时候，第一个卷积，还在计算。', { '195#1': () => { t.focus('  conv2'); b[1][1].pop(); } });
  say('第五个卷积更夸张，在 627，就已经先把权重搬好了。这就是调度器的功劳。', { '627#1': () => { t.focus('  conv5'); b[4][1].pop(); } });
});

scene('怎么测试编译器？', () => {
  heading('编译器的 bug，不会崩溃，只会默默地算错', { on: true, size: 46 });
  say('接下来，是整个项目里，我最想告诉你的一件事，就是怎么测试。');
  say('编译器的 bug 很可怕。程序不会崩溃，只是默默地，给出错误的答案。');
  const T = table(130, 230, [330, 860, 470], [['层', '做法', '抓什么'], ['单元测试', '每个模块，用能手算的小例子', '公式错误'], ['与 PyTorch 比对', '同一张图片，差距小于 1e-5', '导入、解释器'], ['逐位一致', '模拟器和 int8 解释器，一个 bit 都不能差', '后端的错误'], ['随机模型', '200 个随机的结构，每个配 4 种设定', '没想到的组合']], { size: 36, h: 100 });
  say('所以我们有四层测试。第一层，单元测试。每个模块，都用可以手算的小例子。', { '第一层': () => { T.on(0)(); T.on(1)(); } });
  say('第二层，和 PyTorch 比对。确保我们的解释器是对的。', { '第二层': T.on(2) });
  say('第三层，逐位一致。模拟器的结果，和解释器比较，一个位元都不能差。', { '第三层': T.on(3) });
  say('第四层，随机的模型。让电脑自己想出，我们没想到的组合。', { '第四层': T.on(4) });
});

scene('逐位一致', () => {
  files['比较'] = 'expect(max_abs_diff(got, run_graph(q, {x})) == 0,\n       what + ": result differs from the interpreter");';
  const c = code('比较', 'expect', 'differs', 60, 120, { size: 32, width: 1800, title: 'tests' });
  c.show();
  say('逐位一致的检查，核心只有一行。差距必须刚好等于 0。', { '等于 0': () => c.focus('== 0') });
  const a = box(520, 430, 680, 150, 'int8 解释器', SPM, { size: 46, sub: '慢，但是很简单，容易写对' }), b = box(1400, 430, 680, 150, '编译 + 模拟器', MXU, { size: 46, sub: '快，但是很复杂' }), e = text(960, 430, '=', { size: 80, weight: 700 });
  say('一边是解释器。它很慢，但是非常简单，容易写对。另外一边，是编译加上模拟器，很复杂。', { '解释器': () => a.show(), '另外一边': () => b.show() });
  say('用简单的来检查复杂的。只要有一个数字不一样，后端就一定有错。', { '检查': () => e.show() });
  const t = text(960, 620, '36 种选项组合，全部都试一遍', { size: 46, weight: 700, color: MXU[0] }), u = text(960, 720, '融合 2 种　×　内存规划 3 种　×　调度 3 种　×　双缓冲 2 种', { size: 38, color: SOFT });
  say('我们还把编译器的选项，全部排列组合，一共 36 种，每一种都要得到完全一样的答案。', { '36#1': () => { t.show(); u.show(0.3, 0.3); } });
});

scene('随机测试', () => {
  heading('fuzzing：让随机的模型来找 bug', { on: true });
  const N = ['conv', 'relu', 'pool', 'add', 'gemm'], P = [MXU, VPU, SPM, DMA, GOLD], seq = [[0, 1, 0, 1, 4], [0, 0, 3, 1, 2, 4], [4, 1, 4, 1, 4], [0, 2, 0, 1, 0, 3, 4]], b = seq.map((s, r) => s.map((k, i) => box(300 + i * 220, 260 + r * 105, 200, 76, N[k], P[k], { size: 34, mono: true, solid: true })));
  say('随机测试，英文叫 fuzzing，特别值得做。随机决定有几层，是什么种类，多少通道，步长和补边是多少。', { '随机决定': () => b.forEach(r => showAll(r, 0.12)) });
  say('它真的帮我们抓到了两个，手写的测试没有发现的问题。');
  const l = bullets([['Relu 与 Add 的某些组合，Transpose 卡在中间消不掉', '第 04 章的故事'], ['有些大的全连接层，切成 16 个通道还是放不下', '现在可以再切成 8、4、2、1']], { x: 200, y: 720, gap: 110, size: 38, color: RED });
  say('第一个，是第 04 章的转置，某些组合会卡在中间，消不掉。', { '第一个': l.on(0) });
  say('第二个，有些大的全连接层，切成 16 个通道，还是放不下。所以后来，我们让它可以切得更小。', { '第二个': l.on(1) });
  say('还有一个小技巧。随机的种子要固定，这样失败的时候，才能重新再现。');
});

scene('让工具帮你抓错', () => {
  files['sanitizer'] = '$ cmake -S . -B build-asan -DTNPU_SANITIZE=ON\n$ cmake --build build-asan -j\n$ ctest --test-dir build-asan --output-on-failure';
  heading('Sanitizer', { on: true });
  const t = terminal('sanitizer', '$ cmake -S', '$ ctest', { x: 160, y: 200, width: 1600, size: 36, title: '终端' });
  say('最后一个工具，叫做 sanitizer。打开这个选项，重新编译，再跑一次所有的测试。', { '选项': () => { t.show(); t.reveal('$ cmake -S', '$ ctest'); } });
  const l = bullets([['读写超出数组的范围', 'AddressSanitizer'], ['未定义的行为，例如整数溢出', 'UndefinedBehaviorSanitizer']], { y: 600, gap: 130, size: 44, color: SPM });
  say('它会帮你抓出，读写超出范围的错误，还有各种未定义的行为。', { '超出范围': l.on(0), '未定义': l.on(1) });
  say('写 C++ 的时候，请一定要养成这个习惯。它可以帮你省下，好几个晚上。');
});

mistakesScene('接着看四个常见的错误。', [
  ['每次执行，都重新复制权重', '白白浪费时间；放在构造函数里，只做一次', '第一个，每次执行，都重新分配内存，重新复制权重。这会白白浪费时间，应该放在构造函数里。', '白白'],
  ['相信文件里的数字', '损坏的文件，会让程序崩溃；每个长度都要检查', '第二个，相信文件里的数字。一个损坏的文件，就会让整个程序崩溃。', '崩溃'],
  ['没有版本号', '格式一改，旧的文件就读出垃圾', '第三个，没有版本号。格式一改，旧的文件，就会读出垃圾。', '垃圾'],
  ['只用准确率当测试', '小的 bug，会被神经网络的容错能力盖住', '第四个，只用准确率来测试。小的 bug，会被神经网络的容错能力，悄悄地盖住。', '盖住'],
]);

quizScene(() => {
  heading('「准确率没有下降」，能证明编译器正确吗？', { on: true });
  const b = box(960, 360, 900, 170, '99.15% → 99.15%', SPM, { size: 64, mono: true }); b.show();
  say('来做一题。假设你改了编译器，跑完一万张图片，准确率完全没有下降。这样可以证明，编译器是正确的吗？');
}, () => {
  const a = text(960, 540, '不能。神经网络对小误差很宽容', { size: 52, weight: 700, color: RED[0] }), c = text(960, 650, '边界的像素算错了 → 答案多半还是对的', { size: 42 }), d = text(960, 760, '等到换了模型才出事，就很难追查了', { size: 42, color: SOFT });
  say('答案是，不能。神经网络，对小的误差非常宽容。', { '不能': () => a.show() });
  say('就算边界的像素算错了，答案多半还是对的。', { '边界': () => c.show() });
  say('等到哪一天换了模型，才突然出问题，那时候就很难追查了。所以，我们才要求逐位一致。', { '很难': () => d.show() });
});

quizScene(() => {
  heading('为 32 KB 编译的程序，能在 16 KB 的芯片上跑吗？', { on: true, size: 46 });
  const a = box(560, 370, 640, 170, '程序', MXU, { size: 50, sub: '为 32 KB 的 SPM 编译' }), b = box(1360, 370, 640, 170, '芯片', SPM, { size: 50, sub: '只有 16 KB 的 SPM' }); a.show(); b.show();
  say('再来一题。有一个程序，是为 32 KB 的片上内存编译的。它能在只有 16 KB 的芯片上跑吗？');
}, () => {
  const a = text(960, 560, '不行：地址可能超过 16 KB', { size: 52, weight: 700, color: RED[0] }), c = text(960, 680, '所以 Program 里带着 HwConfig，runtime 可以检查', { size: 44, weight: 600, color: SPM[0] });
  say('不行。因为指令里面的地址，可能会超过 16 KB。', { '不行': () => a.show() });
  say('这就是为什么，程序里面要带着硬件的规格。这样 runtime 才能检查是不是相符，而不是默默地，写到错误的位置。', { '硬件的': () => c.show() });
});

summaryScene([
  ['编译器和 runtime，只靠一个文件连接', '总结一下。编译器和 runtime，只靠一个简单的文件来连接。'],
  ['载入做一次，执行做很多次', '载入只做一次，执行可以做很多次。'],
  ['性能分析：找出瓶颈在哪里', '性能分析，告诉我们瓶颈在哪里。'],
  ['测试编译器：标准答案、逐位比对、随机输入', '而测试编译器的关键，是标准答案，逐位比对，还有随机的输入。'],
], ['下一章：连接 MLIR', '下一章，我们来认识业界最常用的编译器框架，MLIR。']);
