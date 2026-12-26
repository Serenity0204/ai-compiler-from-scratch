// Chapter 07: operator fusion.
// uses: steps/ch07_fusion/fusion.cpp, steps/ch09_tiling/tiling.cpp, steps/ch14_compiler/compiler.cpp, ./build/ch07_fusion
'use strict';
window.CHAPTER = 'TinyNPU · 第 07 章 算子融合';

const FUSION = 'steps/ch07_fusion/fusion.cpp';
const OPS = ['conv1', 'relu1', 'conv2', 'relu2', 'conv3', 'add', 'relu3', 'pool1', 'conv4', 'relu4', 'pool2', 'conv5', 'relu5', 'gap', 'fc'];
const GROUPS = [['conv1', 'relu1'], ['conv2', 'relu2'], ['conv3', 'add', 'relu3', 'pool1'], ['conv4', 'relu4', 'pool2'], ['conv5', 'relu5', 'gap'], ['fc']];
const palette = op => /^(conv|fc)/.test(op) ? MXU : VPU;
const op = (x, y, name, o = {}) => box(x, y, o.w || 106, o.h || 64, name, palette(name), Object.assign({ size: 25, solid: true, mono: true, r: 10 }, o));

// ------------------------------------------------------------------ 1
scene('开场', () => {
  const big = text(960, 430, '算子融合', { size: 130, weight: 700, on: true });
  const small = text(960, 560, 'operator fusion', { size: 46, color: SOFT, on: true });
  say('大家好。这一章，我们来讲算子融合。');
  big.hide(); small.hide();

  const boxes = OPS.map((n, i) => op(128 + i * 119, 330, n));
  const count = number(960, 190, 15, { size: 76, color: MXU[0] });
  const unit = text(1020, 196, '个运算', { size: 38, color: SOFT, anchor: 'start' });
  say('这是我们一直在用的小型卷积网络。经过图优化和量化以后，还剩下 15 个运算。', {
    '小型卷积网络': () => boxes.forEach((b, i) => b.show(0.3, i * 0.12)),
    '15 个': () => { count.show(); unit.show(); },
  });
  say('最直接的做法，就是一个接一个，分开执行。但是这样很慢。', {
    '一个接一个': () => boxes.forEach((b, i) => b.pop(i * 0.09)),
  });
  const frames = [];
  say('这一章要做的，就是把这 15 个运算，合并成 6 组。', {
    '合并成': () => {
      let x = 70, k = 0;
      GROUPS.forEach((g) => {
        const w = g.length * 110 + 14;
        frames.push(box(x + w / 2, 330, w, 100, '', SPM, { r: 18 }));
        stage.lastChild.insertBefore(frames[frames.length - 1].node, boxes[0].node);
        frames[frames.length - 1].show(0.6, 0.5);
        g.forEach((n, i) => boxes[k++].to({ x: x + 62 + i * 110 }, 0.9));
        x += w + 9;
      });
    },
    '6 组': () => { count.to({ value: 6 }, 0.6); unit.to({ str: '组' }, 0.2); },
  });
  const a = number(560, 610, 0, { size: 120, color: SPM[0], format: v => '−' + Math.round(v) + '%' });
  const at = text(560, 720, 'DRAM 流量', { size: 38, color: SOFT });
  const b = number(1360, 610, 1, { size: 120, color: DMA[0], format: v => v.toFixed(2) + '×' });
  const bt = text(1360, 720, '速度', { size: 38, color: SOFT });
  const same = text(960, 850, '运算数量不变　答案不变', { size: 38, weight: 600 });
  say('运算一个都没有少，答案也一个数字都不会变。但是，内存的流量少了 61%，速度快了 1.53 倍。', {
    '运算一个': () => same.show(),
    '内存的流量': () => { a.show().to({ value: 61 }, 1.4); at.show(); },
    '速度快了': () => { b.show().to({ value: 1.53 }, 1.2); bt.show(); },
  });
  say('它是怎么做到的？我们先从硬件说起。');
});

// ------------------------------------------------------------------ 2
scene('复习：我们的芯片', () => {
  const dram = box(960, 200, 1500, 150, '', DRAM);
  const dramT = text(250, 160, 'DRAM', { size: 34, weight: 700, color: DRAM[0], anchor: 'start' });
  const dramS = text(250, 220, '又大又慢', { size: 28, color: SOFT, anchor: 'start' });
  const chip = box(960, 660, 1500, 420, '', GRAY, { r: 24, dash: '14 10' });
  const chipT = text(250, 490, '芯片', { size: 32, weight: 700, color: SOFT, anchor: 'start' });
  const spm = box(620, 680, 560, 230, '', SPM);
  const spmT = text(370, 605, 'SPM', { size: 34, weight: 700, color: SPM[0], anchor: 'start' });
  const spmS = text(370, 655, '32 KB，非常快', { size: 28, color: SOFT, anchor: 'start' });
  const mxu = box(1370, 590, 400, 120, 'MXU', MXU, { solid: true, size: 38, sub: '卷积、全连接' });
  const vpu = box(1370, 760, 400, 120, 'VPU', VPU, { solid: true, size: 38, sub: '激活、加法、池化' });
  const data = box(760, 200, 170, 74, '数据', GOLD, { size: 30 });

  const intro = text(960, 480, 'TinyNPU', { size: 120, weight: 700, color: MXU[0], on: true });
  say('先快速复习一下，第 06 章讲过的芯片。');
  intro.hide();
  say('最上面是 DRAM，也就是主内存。它又大又慢，模型所有的数据，都住在这里。', {
    'DRAM': () => { dram.show(); dramT.show(); },
    '又大又慢': () => dramS.show(),
    '模型所有': () => data.show(),
  });
  say('下面是芯片。芯片里有一小块内存，叫做 SPM。它只有 32 KB，但是非常快。', {
    '芯片': () => { chip.show(); chipT.show(); },
    'SPM': () => { spm.show(); spmT.show(); },
    '32 KB': () => spmS.show(),
  });
  say('旁边有两个计算单元。MXU 负责矩阵乘法，也就是卷积和全连接层。VPU 负责比较简单的运算，比如激活、加法和池化。', {
    'MXU': () => mxu.show(),
    'VPU': () => vpu.show(),
  });
  const down = arrow([[760, 285], [760, 640]], { color: DMA[0], width: 9, head: 30 });
  const up = arrow([[600, 640], [600, 285]], { color: DMA[0], width: 9, head: 30 });
  const dma = box(900, 365, 200, 70, 'DMA', DMA, { solid: true, size: 32 });
  const toUnit = arrow([[910, 690], [1160, 600]], { color: SPM[0], width: 7 });
  const back = arrow([[1160, 640], [910, 730]], { color: SPM[0], width: 7 });
  say('关键是，这两个计算单元，只能读写 SPM。所以每次计算之前，DMA 要先把数据，从 DRAM 搬进来。算完之后，再搬回去。', {
    '只能读写': () => { toUnit.to({ p: 1 }); back.to({ p: 1 }); },
    'DMA': () => dma.show(),
    '搬进来': () => { down.to({ p: 1 }); data.to({ y: 710 }, 0.9); },
    '再搬回去': () => { data.to({ x: 600 }, 0.3); up.to({ p: 1 }, 0.6, 0.3); data.to({ y: 200 }, 0.9, 0.3); },
  });
  const s1 = box(1110, 200, 370, 96, 'DMA：8 字节 / 周期', DMA, { size: 28 });
  const s2 = box(1495, 200, 360, 96, 'MXU：256 次 / 周期', MXU, { size: 28 });
  say('DMA 每个周期，只能搬 8 个字节。可是 MXU 一个周期，就能做 256 次乘法。', {
    '8 个字节': () => s1.show(),
    '256#1': () => s2.show(),
  });
  say('所以很多时候，芯片并不是在算，而是在等数据。记住这一点，后面全部的优化，都是从这里来的。', {
    '等数据': () => { dma.pop(); down.pop(); },
  });
});

// ------------------------------------------------------------------ 3
scene('不融合，会发生什么？', () => {
  text(110, 160, 'DRAM', { size: 32, weight: 700, color: DRAM[0], anchor: 'start', on: true });
  const dram = box(740, 260, 1300, 130, '', DRAM, { on: true });
  const spm = box(740, 700, 1300, 230, '', SPM, { on: true });
  text(110, 860, 'SPM', { size: 32, weight: 700, color: SPM[0], anchor: 'start', on: true });
  const xs = [340, 740, 1140];
  const units = [box(xs[0], 700, 210, 110, 'Conv', MXU, { solid: true, size: 38, on: true }), box(xs[1], 700, 210, 110, 'ReLU', VPU, { solid: true, size: 38, on: true }), box(xs[2], 700, 210, 110, 'Pool', VPU, { solid: true, size: 38, on: true })];
  const count = number(1640, 330, 0, { size: 150, color: DMA[0], on: true });
  text(1640, 210, '搬运次数', { size: 36, color: SOFT, on: true });
  const slots = [220, 540, 940, 1260], names = ['输入', '中间 a', '中间 b', '输出'];
  const blocks = slots.map((x, i) => box(x, 260, 140, 72, names[i], i === 1 || i === 2 ? GOLD : GRAY, { size: 28 }));
  const arrows = [];
  let moves = 0;
  // One transfer: an orange arrow and a block that travels along it.
  const move = (from, to, label, pal, delay = 0) => {
    const a = arrow([from, to], { color: DMA[0], width: 8, head: 28 }).to({ p: 1 }, 0.8, delay);
    arrows.push(a);
    const b = box(from[0], from[1], 110, 56, label, pal, { size: 24 });
    b.to({ o: 1 }, 0.1, delay).to({ x: to[0], y: to[1] }, 0.8, delay).to({ o: 0 }, 0.2, delay + 0.85);
    count.to({ value: ++moves }, 0.2, delay + 0.6);
  };
  const input = i => move([slots[i] + 20, 335], [xs[i] - 50, 635], ['输入', 'a', 'b'][i], i ? GOLD : GRAY);
  const output = i => { move([xs[i] + 50, 635], [slots[i + 1] - 20, 335], ['a', 'b', '输出'][i], i < 2 ? GOLD : GRAY); blocks[i + 1].show(0.4, 0.7); };

  say('假设有三个连续的运算，卷积、激活、池化。先看看不融合的话，会发生什么。', {
    '卷积': () => units[0].pop(), '激活': () => units[1].pop(), '池化': () => units[2].pop(),
  });
  blocks[0].show();
  say('第一步，做卷积。数据搬进来，算完，搬回去。', {
    '数据搬进来': () => input(0), '算完': () => units[0].pop(), '搬回去': () => output(0),
  }, 0.9);
  say('第二步，做激活。把刚刚才写出去的结果，原封不动，再搬进来。算完，又搬回去。', {
    '再搬进来': () => input(1), '算完': () => units[1].pop(), '又搬回去': () => output(1),
  }, 0.9);
  say('第三步，做池化。再搬进来，算完，再搬回去。', {
    '再搬进来': () => input(2), '算完': () => units[2].pop(), '再搬回去': () => output(2),
  }, 0.9);
  const waste = [box(slots[1], 260, 168, 100, '', RED, { sw: 6 }), box(slots[2], 260, 168, 100, '', RED, { sw: 6 })];
  waste.forEach((w, i) => { stage.lastChild.insertBefore(w.node, blocks[i + 1].node); });
  say('三个运算，一共搬了 6 次。问题出在中间这两块数据。它们刚刚写出去，马上又被读回来，完全是白跑一趟。', {
    '6 次': () => count.pop(),
    '中间这两块': () => waste.forEach(w => w.show()),
  });
});

// ------------------------------------------------------------------ 4
scene('打个比方', () => {
  const fridge = group(() => {
    svg('rect', { x: -130, y: -230, width: 260, height: 460, rx: 24, fill: DRAM[1], stroke: DRAM[0], 'stroke-width': 5 });
    svg('line', { x1: -130, x2: 130, y1: -70, y2: -70, stroke: DRAM[0], 'stroke-width': 5 });
    svg('rect', { x: 84, y: -180, width: 14, height: 80, rx: 7, fill: DRAM[0] });
    svg('rect', { x: 84, y: -40, width: 14, height: 110, rx: 7, fill: DRAM[0] });
  }, { x: 420, y: 430, on: true });
  text(420, 710, '冰箱 = DRAM', { size: 34, weight: 600, on: true });
  group(() => {
    svg('rect', { x: -170, y: -24, width: 340, height: 48, rx: 14, fill: '#E7C79B', stroke: '#A97B3F', 'stroke-width': 5 });
  }, { x: 960, y: 560, on: true });
  text(960, 710, '砧板 = SPM', { size: 34, weight: 600, on: true });
  group(() => {
    svg('path', { d: 'M -170 -40 L 170 -40 L 140 60 Q 0 90 -140 60 Z', fill: '#475569', stroke: INK, 'stroke-width': 5 });
    svg('rect', { x: 165, y: -40, width: 150, height: 24, rx: 10, fill: INK });
  }, { x: 1470, y: 540, on: true });
  text(1470, 710, '锅 = 下一个运算', { size: 34, weight: 600, on: true });
  const onion = group(() => {
    for (let i = 0; i < 7; i++) svg('rect', { x: -78 + i * 23, y: -18 - (i % 2) * 14, width: 18, height: 36, rx: 7, fill: i % 2 ? '#86C46B' : '#4E9A4A' });
  }, { x: 960, y: 510 });
  onion.show();
  say('这就好像做菜。葱已经切好了，你却先把它放回冰箱，关上门。然后再打开冰箱，把它拿出来，才下锅。', {
    '先把它放回': () => onion.to({ x: 420, y: 330 }, 1),
    '关上门': () => onion.hide(),
    '再打开': () => onion.show(),
    '拿出来': () => onion.to({ x: 960, y: 510 }, 0.9),
    '才下锅': () => onion.to({ x: 1470, y: 480 }, 0.8),
  }, 0.7);
  const ok = arrow([[1120, 480], [1270, 480]], { color: SPM[0], width: 9, head: 30 });
  onion.hide(0.2).to({ x: 960, y: 510 }, 0, 0.25).show(0.2, 0.3);
  say('正常人都会直接下锅，对吧？融合，就是让编译器也懂得这个道理。', {
    '直接下锅': () => { ok.to({ p: 1 }, 0.6); onion.to({ x: 1470, y: 480 }, 0.9); },
  });
});

// ------------------------------------------------------------------ 5
scene('融合以后', () => {
  text(110, 160, 'DRAM', { size: 32, weight: 700, color: DRAM[0], anchor: 'start', on: true });
  box(740, 260, 1300, 130, '', DRAM, { on: true });
  box(740, 700, 1300, 230, '', SPM, { on: true });
  text(110, 860, 'SPM', { size: 32, weight: 700, color: SPM[0], anchor: 'start', on: true });
  const xs = [340, 740, 1140];
  const units = [box(xs[0], 700, 210, 110, 'Conv', MXU, { solid: true, size: 38, on: true }), box(xs[1], 700, 210, 110, 'ReLU', VPU, { solid: true, size: 38, on: true }), box(xs[2], 700, 210, 110, 'Pool', VPU, { solid: true, size: 38, on: true })];
  text(1640, 210, '搬运次数', { size: 36, color: SOFT, on: true });
  const count = number(1640, 330, 0, { size: 150, color: DMA[0], on: true });
  const before = text(1640, 460, '融合前：6 次', { size: 34, color: SOFT, on: true });
  const inp = box(220, 260, 140, 72, '输入', GRAY, { size: 28, on: true }), out = box(1260, 260, 140, 72, '输出', GRAY, { size: 28 });

  say('现在换成融合。同样的三个运算，数据只搬进来一次。', {
    '数据只搬进来': () => { arrow([[240, 335], [290, 635]], { color: DMA[0], width: 8, head: 28 }).to({ p: 1 }, 0.8); count.to({ value: 1 }, 0.2, 0.7); },
  });
  const ab = [arrow([[455, 700], [625, 700]], { color: SPM[0], width: 9, head: 28 }), arrow([[855, 700], [1025, 700]], { color: SPM[0], width: 9, head: 28 })];
  const la = text(540, 655, 'a', { size: 34, weight: 700, color: GOLD[0] }), lb = text(940, 655, 'b', { size: 34, weight: 700, color: GOLD[0] });
  say('卷积算完，结果就留在 SPM 里。激活直接拿去用，池化也直接拿去用。', {
    '卷积算完': () => units[0].pop(),
    '激活直接': () => { ab[0].to({ p: 1 }); la.show(); units[1].pop(0.5); },
    '池化也': () => { ab[1].to({ p: 1 }); lb.show(); units[2].pop(0.5); },
  });
  say('最后，只把池化的结果搬回去。从头到尾，只搬了 2 次。', {
    '搬回去': () => { arrow([[1190, 635], [1240, 335]], { color: DMA[0], width: 8, head: 28 }).to({ p: 1 }, 0.8); out.show(0.4, 0.7); count.to({ value: 2 }, 0.2, 0.7); },
    '2 次': () => count.pop(),
  });
  const note = text(740, 480, '中间结果 a、b 从来没有离开芯片', { size: 40, weight: 700, color: SPM[0] });
  say('6 次变成 2 次。这就是算子融合最大的好处。中间结果，不用离开芯片。', {
    '6 次': () => before.pop(), '中间结果': () => note.show(),
  });
});

// ------------------------------------------------------------------ 6
scene('用真实的尺寸算一次', () => {
  text(960, 140, 'conv4 → relu4 → pool2', { size: 46, weight: 600, mono: true, on: true });
  const cells = [['14×14×16', '3,136'], ['14×14×32', '6,272'], ['14×14×32', '6,272'], ['7×7×32', '1,568']];
  const xs = [250, 720, 1190, 1660];
  const blocks = xs.map((x, i) => box(x, 270, 250, 110, cells[i][0], i === 1 || i === 2 ? GOLD : GRAY, { size: 34, sub: cells[i][1] + ' 字节' }));
  const ops = ['conv4', 'relu4', 'pool2'].map((n, i) => op((xs[i] + xs[i + 1]) / 2, 270, n, { w: 130, h: 70, on: true }));
  say('我们拿网络里真实的一段，来算算看。conv4、relu4、pool2。', {
    'conv4': () => ops[0].pop(), 'relu4': () => ops[1].pop(), 'pool2': () => ops[2].pop(),
  });
  say('输入是 14 乘 14，16 个通道。因为是 int8，一个数字就是一个字节，所以一共 3136 个字节。', {
    '输入是': () => blocks[0].show(), '3136#1': () => blocks[0].pop(),
  });
  say('卷积之后，变成 32 个通道，6272 个字节。激活不改变大小。最后池化，长度和宽度，各缩小一半，剩下 1568。', {
    '变成 32': () => blocks[1].show(), '激活不改变': () => blocks[2].show(), '池化': () => blocks[3].show(),
  });
  const L = 500, R = 1450;
  const headA = text(L, 420, '分开执行', { size: 38, weight: 700, color: RED[0] });
  const rows = [['conv4', '3,136 + 6,272'], ['relu4', '6,272 + 6,272'], ['pool2', '6,272 + 1,568']].map(([n, s], i) => [
    text(L - 270, 500 + i * 70, n, { size: 32, mono: true, anchor: 'start' }), text(L + 270, 500 + i * 70, s, { size: 34, anchor: 'end' })]);
  const lineA = new El(svg('line', { x1: L - 270, x2: L + 270, y1: 706, y2: 706, stroke: LINE, 'stroke-width': 3 }), { o: 0 });
  const sumA = number(L + 270, 760, 0, { size: 52, color: RED[0], anchor: 'end' });
  say('分开执行的时候，每个运算，都要读一次，写一次。三个运算全部加起来，是 29792 个字节。', {
    '分开执行': () => headA.show(),
    '每个运算': () => rows.forEach((r, i) => r.forEach(e => e.show(0.4, i * 0.5))),
    '29792#1': () => { lineA.show(); sumA.show().to({ value: 29792 }, 0.8); },
  });
  const headB = text(R, 420, '融合', { size: 38, weight: 700, color: SPM[0] });
  const row = [text(R - 270, 500, '整组', { size: 32, anchor: 'start' }), text(R + 270, 500, '3,136 + 1,568', { size: 34, anchor: 'end' })];
  const lineB = new El(svg('line', { x1: R - 270, x2: R + 270, y1: 706, y2: 706, stroke: LINE, 'stroke-width': 3 }), { o: 0 });
  const sumB = number(R + 270, 760, 0, { size: 52, color: SPM[0], anchor: 'end' });
  say('融合之后，只要读最前面的输入，再写最后面的输出。3136 加上 1568，只有 4704 个字节。', {
    '融合': () => headB.show(),
    '读最前面': () => { blocks[0].pop(); row[0].show(); row[1].show(); }, '写最后面': () => blocks[3].pop(),
    '4704#1': () => { lineB.show(); sumB.show().to({ value: 4704 }, 0.6); },
  });
  const less = text(960, 870, '少了 84%', { size: 56, weight: 700, color: SPM[0] });
  say('少了 84%。而且计算的结果，完全一样。', { '84%': () => less.show().pop() });
});

// ------------------------------------------------------------------ 7
scene('小心名词', () => {
  text(520, 200, '折叠 folding（第 04 章）', { size: 40, weight: 700, on: true });
  text(1400, 200, '融合 fusion（这一章）', { size: 40, weight: 700, on: true });
  svg('line', { x1: 960, x2: 960, y1: 160, y2: 800, stroke: LINE, 'stroke-width': 3 });
  const c = box(400, 400, 200, 100, 'Conv', MXU, { solid: true, size: 36, on: true }), b = box(650, 400, 220, 100, 'BatchNorm', DRAM, { solid: true, size: 32, on: true });
  const c2 = box(520, 620, 260, 100, 'Conv', MXU, { solid: true, size: 36 }), t1 = text(520, 740, '2 个运算变成 1 个', { size: 34, color: SOFT });
  const frame = box(1400, 400, 660, 160, '', SPM, { r: 22 });
  const f = ['Conv', 'ReLU', 'Pool'].map((n, i) => box(1190 + i * 210, 400, 180, 100, n, i ? VPU : MXU, { solid: true, size: 34, on: true }));
  const t2 = text(1400, 620, '还是 3 个运算', { size: 38, weight: 600 }), t3 = text(1400, 690, '只是连在一起执行', { size: 34, color: SOFT });
  say('这里顺便提醒一个很容易混淆的名词。', {});
  say('第 04 章，我们把 BatchNorm 并进卷积，那个叫做折叠。折叠之后，运算真的变少了。', {
    '并进卷积': () => { b.to({ x: 520, o: 0 }, 0.8); c.to({ x: 520 }, 0.8); arrow([[520, 465], [520, 555]], {}).to({ p: 1 }, 0.5, 0.6); c2.show(0.4, 0.9); }, '运算真的': () => t1.show(),
  });
  say('而这一章的融合，运算的数量不变，只是改变了执行的方式。在业界，这两个常常都叫做 fusion，看文章的时候要留意一下。', {
    '融合': () => frame.show(), '数量不变': () => t2.show(), '执行的方式': () => t3.show(),
  });
});

// ------------------------------------------------------------------ 8
scene('第二个好处：免费的 ReLU', () => {
  const values = [-50, 30, -7, 200], xs = [560, 840, 1120, 1400];
  const label = text(210, 260, '卷积算出', { size: 34, color: SOFT, anchor: 'start' });
  const top = xs.map((x, i) => box(x, 260, 180, 96, values[i], GRAY, { size: 42 }));
  const curve = group(() => {
    svg('line', { x1: -260, x2: 260, y1: 0, y2: 0, stroke: SOFT, 'stroke-width': 3 });
    svg('line', { x1: 0, x2: 0, y1: 60, y2: -260, stroke: SOFT, 'stroke-width': 3 });
    svg('polyline', { points: '-240,0 0,0 220,-220', fill: 'none', stroke: VPU[0], 'stroke-width': 10, 'stroke-linejoin': 'round' });
  }, { x: 960, y: 640 });
  const cT = text(700, 700, '负数变成 0', { size: 36, weight: 600 }), cP = text(1280, 480, '正数不变', { size: 36, weight: 600 });
  const first = box(960, 420, 420, 170, 'ReLU', VPU, { solid: true, size: 80, r: 24 }), free = text(960, 610, '免费？', { size: 60, weight: 700, color: SPM[0] });
  say('融合还有第二个好处。激活函数，几乎可以免费完成。', { '融合': () => first.show(), '免费': () => free.show().pop() });
  first.hide(); free.hide();
  say('ReLU 做的事情非常简单。负数变成 0，正数不变。', {
    'ReLU': () => curve.show(), '负数': () => cT.show(), '正数': () => cP.show(),
  });
  curve.hide(); cT.hide(); cP.hide();
  const range = box(960, 420, 860, 100, '卷积指令的最后一步', MXU, { size: 38 });
  say('而第 06 章说过，卷积指令的最后一步，本来就要把结果，夹在一个范围里。因为 int8 最小只能到 -128，最大只能到 127。', {
    '卷积指令': () => range.show(), '夹在': () => range.to({ label: '夹在 −128 到 127 之间' }, 0.3).pop(),
  });
  say('举个例子。假设卷积算出了四个数字，-50，30，-7，还有 200。', {
    '-50': () => { label.show(); top[0].show(); }, '30，': () => top[1].show(), '-7': () => top[2].show(), '还有': () => top[3].show(0.4, 0.2),
  });
  const l2 = text(210, 580, '夹完以后', { size: 34, color: SOFT, anchor: 'start' });
  const mid = xs.map((x, i) => box(x, 580, 180, 96, [-50, 30, -7, 127][i], GRAY, { size: 42 }));
  say('下限是 -128 的时候，只有 200 超过了范围，被改成 127。', {
    '只有 200': () => { l2.show(); mid.forEach((m, i) => m.show(0.4, i * 0.08)); }, '127#1': () => mid[3].to({ fill: GOLD[1], stroke: GOLD[0] }).pop(),
  });
  const l3 = text(210, 800, 'VecRelu 之后', { size: 34, color: SOFT, anchor: 'start' });
  const low = xs.map((x, i) => box(x, 800, 180, 96, [0, 30, 0, 127][i], GRAY, { size: 42 }));
  const instr = box(960, 690, 420, 66, '多一条 VecRelu 指令', VPU, { solid: true, size: 30 });
  say('接下来，还要再用一条激活指令，把负数变成 0。', {
    '再用一条': () => instr.show(), '负数变成': () => { l3.show(); low.forEach((m, i) => m.show(0.4, i * 0.08)); [0, 2].forEach(i => low[i].to({ fill: VPU[1], stroke: VPU[0] })); },
  });
  say('但是，如果我们直接把下限，从 -128 改成 0 呢？', {
    '直接把': () => { [l2, l3, instr].concat(mid, low).forEach(e => e.hide()); }, '改成': () => range.to({ label: '夹在 0 到 127 之间', fill: SPM[1], stroke: SPM[0] }, 0.3).pop(),
  });
  const one = xs.map((x, i) => box(x, 580, 180, 96, [0, 30, 0, 127][i], SPM, { size: 42 }));
  say('夹一次，负数就变成 0 了，太大的数也处理好了。两件事情，一次做完。', {
    '夹一次': () => { l2.show(); one.forEach((m, i) => m.show(0.4, i * 0.1)); }, '两件事情': () => one.forEach((m, i) => m.pop(i * 0.08)),
  });
  const res = text(960, 720, '激活指令：5 条 → 0 条　　全部指令：58 条 → 41 条', { size: 38, weight: 600, color: SPM[0] });
  say('答案一模一样，却少了一条指令。在我们的网络里，5 条激活指令全部消失，指令总数从 58 条变成 41 条。', { '5 条': () => res.show() });
  const c = code('steps/ch09_tiling/tiling.cpp', 'is_fused_relu(g, group, k + 1)) i.clamp_min = 0', 'clamp_min = 0', 300, 790, { size: 24, width: 1320 });
  say('这个技巧，叫做融合激活，真实的芯片几乎都有。而在我们的代码里，它就只是这一行，把 clamp_min 设成 0。', {
    '只是这一行': () => c.show(),
  });
});

// ------------------------------------------------------------------ 9
scene('规则一：只能有一个使用者', () => {
  const all = box(960, 480, 1810, 130, '', SPM, { r: 20 }), every = OPS.map((n, i) => op(128 + i * 119, 480, n)), why = text(960, 650, '为什么不全部融合成一组？', { size: 52, weight: 700 });
  every.forEach((e, i) => e.show(0.3, i * 0.05));
  say('既然融合这么好，为什么不干脆把 15 个运算，全部融合成一组呢？因为有两条规则。', { '全部融合': () => { all.show(); why.show(); } });
  [all, why, ...every].forEach(e => e.hide());
  const rule = text(960, 150, '中间结果只能有一个使用者', { size: 52, weight: 700, color: MXU[0] });
  say('规则一。中间结果，只能有一个使用者。', { '中间结果': () => rule.show() });
  const names = ['conv1', 'relu1', 'conv2', 'relu2', 'conv3', 'add'], xs = [200, 500, 800, 1100, 1400, 1700], y = 560;
  const b = names.map((n, i) => op(xs[i], y, n, { w: 170, h: 90, size: 34 }));
  const links = xs.slice(1).map((x, i) => arrow([[xs[i] + 88, y], [x - 88, y]]));
  const skip = arrow([[500, y - 48], [500, 380], [1700, 380], [1700, y - 50]], { color: RED[0], width: 8, head: 26 });
  say('我们来看网络的开头，这是一个残差结构。relu1 的结果，有两个运算要用。', {
    '网络的开头': () => { b.forEach((e, i) => e.show(0.3, i * 0.12)); links.forEach((l, i) => l.to({ p: 1 }, 0.3, 0.3 + i * 0.12)); }, 'relu1': () => b[1].pop(),
  });
  const u1 = text(650, 640, '使用者 1', { size: 30, weight: 600, color: SOFT }), u2 = text(1100, 340, '使用者 2', { size: 30, weight: 600, color: RED[0] });
  say('一个是紧接着的 conv2，另一个，是很后面的 add。', {
    'conv2': () => { u1.show(); b[2].pop(); }, '另一个': () => { skip.to({ p: 1 }, 1.2); u2.show(0.4, 0.6); }, 'add': () => b[5].pop(),
  });
  const spm = box(960, 790, 700, 100, 'SPM：relu1 的结果', SPM, { size: 34 });
  say('等到 add 要用的时候，中间已经经过了 conv2、relu2、conv3。SPM 只有 32 KB，早就被别的数据盖过去了。', {
    'conv2': () => { spm.show(); b[2].pop(); }, 'relu2': () => b[3].pop(), 'conv3': () => b[4].pop(), '早就': () => spm.to({ label: 'SPM：别的数据', fill: RED[1], stroke: RED[0] }, 0.4),
  });
  const cut = svg('line', { x1: 650, x2: 650, y1: 470, y2: 610, stroke: RED[0], 'stroke-width': 9, 'stroke-dasharray': '18 12' }), cutE = new El(cut, { o: 0 });
  say('所以 relu1 的结果，不管怎样，都必须写回 DRAM。既然省不掉这次搬运，链条就停在这里。', {
    '写回': () => spm.to({ label: 'DRAM：relu1 的结果', fill: DRAM[1], stroke: DRAM[0] }, 0.4), '停在这里': () => { cutE.show(); u1.hide(); },
  });
});

// ------------------------------------------------------------------ 10
scene('规则二：要能一小块一小块地做', () => {
  const rule = text(960, 150, '下一个运算，要能一小块一小块地做', { size: 52, weight: 700, color: MXU[0] });
  say('规则二。下一个运算，要能够一小块一小块地做。', { '下一个': () => rule.show() });
  // A picture made of rows; a window moves over it.
  const grid = (x, y, w, rows, color) => { for (let i = 0; i < rows; i++) svg('rect', { x, y: y + i * 46, width: w, height: 40, rx: 6, fill: color[1], stroke: color[0], 'stroke-width': 2 }); };
  const left = group(() => {
    grid(0, 0, 240, 8, GOLD); grid(420, 0, 240, 4, SPM);
    const t = svg('text', { x: 120, y: -40, 'font-size': 32, 'text-anchor': 'middle', fill: INK }); t.textContent = '输入';
    const u = svg('text', { x: 540, y: -40, 'font-size': 32, 'text-anchor': 'middle', fill: INK }); u.textContent = '池化的输出';
  }, { x: 160, y: 330 });
  const win = box(280, 373, 256, 96, '', DMA, { sw: 7 }), wout = box(700, 350, 256, 50, '', DMA, { sw: 7 });
  win.to({ fill: GOLD[1] }, 0); wout.to({ fill: SPM[1] }, 0);
  const a1 = arrow([[415, 373], [565, 350]], { color: DMA[0] });
  say('激活、加法、池化，要算一小块输出，只需要附近的几行输入。所以它们很适合接在别人后面，来一点，就算一点。', {
    '激活': () => left.show(),
    '一小块输出': () => { wout.show(); win.show(0.4, 0.5); a1.to({ p: 1 }, 0.4, 0.5); },
    '来一点': () => { a1.hide(0.2); [1, 2, 3].forEach(i => { win.to({ y: 373 + i * 92 }, 0.4, i * 0.55); wout.to({ y: 350 + i * 46 }, 0.4, i * 0.55); }); },
  });
  const conv = box(1420, 370, 260, 100, 'Conv', MXU, { solid: true, size: 38 });
  const w = box(1300, 590, 330, 130, '权重', MXU, { size: 36, sub: '自己要带进来' }), sp = box(1420, 660, 660, 330, '', SPM), spT = text(1120, 860, 'SPM', { size: 32, weight: 700, color: SPM[0], anchor: 'start' });
  stage.lastChild.insertBefore(sp.node, w.node);
  const rest = box(1620, 590, 200, 130, '数据', GOLD, { size: 32 });
  say('但是卷积和全连接层不一样。它们要带着自己的权重进来，会占掉很多 SPM 的空间。', {
    '卷积': () => conv.show(), '权重': () => { sp.show(); spT.show(); rest.show(); w.show(0.4, 0.2); }, '占掉很多': () => w.to({ w: 390, x: 1310 }, 0.6),
  });
  const say2 = text(1420, 770, '永远当一组的开头', { size: 38, weight: 700, color: MXU[0] });
  say('所以我们规定，它们永远当一组的开头，不接在别人的后面。', { '永远当': () => say2.show() });
  say('要说清楚的是，规则二，是我们为了简单而做的选择，并不是定律。更进阶的编译器，可以把好几个卷积，都融合在一起。');
  const no = box(960, 926, 1100, 72, '规则一：来自硬件的限制　　规则二：我们的选择', GRAY, { size: 34 });
  say('面试的时候，如果能分清楚哪些是硬件的限制，哪些是自己的取舍，会很加分。', { '哪些是硬件': () => no.show() });
});

// ------------------------------------------------------------------ 11
scene('代码：从头往下长', () => {
  const c = code(FUSION, 'for (size_t i = 0; i < g.nodes.size(); i++) {', 'groups.push_back(group);', 40, 105, { size: 20.5, width: 1170, lead: 1.66 });
  c.show();
  const X = 1550;
  const say1 = text(X, 150, '贪心：能接就接', { size: 40, weight: 700, color: MXU[0] });
  say('现在来看代码。函数叫做 fuse_ops。它用的方法叫做贪心，也就是从一个运算开始，能接就一直往下接。', { '贪心': () => say1.show() });
  say('最外面这个循环，按照顺序，看每一个运算。如果不是芯片能做的，或者已经被别人接走了，就跳过。', {
    '最外面': () => c.focus('for (size_t'), '如果不是': () => c.focus('const Node& first', 'continue;'),
  });
  say('最后那个 is view op，是进阶篇加上的。有些运算，只是说明数据在哪里，根本不用算，所以也跳过。我们的小网络里，没有这种运算。', { 'is': () => c.focus('is_view_op(first.op)') });
  say('不然的话，就用它来开一个新的组，并且在 taken 里面记下来，这个运算已经有主人了。', { '开一个': () => c.focus('Group group;', 'taken[i] = true;') });
  say('重点是下面这个 while 循环。首先，拿到目前这一组，最后一个运算的输出。', { 'while': () => c.focus('while (enable) {'), '首先': () => c.focus('int out =') });
  say('然后检查规则一。这个输出，只有一个使用者吗？不是的话，就 break，停下来。', { '规则一': () => c.focus('// Rule 1', 'break;') });
  say('如果是，就找出那个唯一的使用者，再检查规则二。它是可以接在后面的运算吗？', { '找出': () => c.focus('int next ='), '规则二': () => c.focus('// Rule 2', 'break;') });
  say('两关都通过，就把它加进来，然后回到循环的开头，继续往下找。', { '把它加进来': () => c.focus('group.nodes.push_back(next);', 'taken[next] = true;'), '回到': () => c.focus('while (enable) {') });

  // Walk through the network.
  say1.to({ str: '实际走一次' }, 0.2);
  const y = 345, step = 100;
  const x0 = 1312, dx = 142;
  const row = (g, k) => ({ y: y + k * step, frame: box(x0 - 62 + (g.length * dx - 12) / 2 + 0, y + k * step, g.length * dx + 2, 84, '', SPM, { r: 14 }), ops: g.map((n, i) => op(x0 + i * dx, y + k * step, n, { w: 126, h: 58, size: 27 })) });
  const check1 = box(X, 238, 600, 66, '', GRAY, { size: 29 });
  const verdict = (str, ok) => { check1.show(0.2).to({ label: str, fill: ok ? SPM[1] : RED[1], stroke: ok ? SPM[0] : RED[0] }, 0.2); };
  const rows = GROUPS.map(row);
  say('我们实际走一次。conv1 开一个新的组，relu1 接上去。', {
    'conv1': () => { c.focus('Group group;', 'taken[i] = true;'); rows[0].ops[0].show().pop(); }, 'relu1': () => { c.focus('group.nodes.push_back(next);', 'taken[next] = true;'); rows[0].ops[1].show().pop(); },
  });
  say('接下来，relu1 有两个使用者。规则一不通过，第一组结束。', { '两个使用者': () => { c.focus('// Rule 1', 'break;'); verdict('relu1 有 2 个使用者：停', false); }, '第一组': () => rows[0].frame.show() });
  say('conv2 开第二组，relu2 接上去。再下一个是 conv3，它是卷积，规则二不通过，第二组也结束。', {
    'conv2': () => { check1.hide(); c.focus('Group group;', 'taken[i] = true;'); rows[1].ops[0].show().pop(); }, 'relu2': () => rows[1].ops[1].show().pop(),
    'conv3': () => { c.focus('// Rule 2', 'break;'); verdict('conv3 不能接在后面：停', false); }, '第二组也': () => rows[1].frame.show(),
  });
  say('conv3 开第三组。这一次，add、relu3、pool1，一个一个，全部都接上去了。直到碰到 conv4，又是卷积，停。', {
    'conv3': () => { check1.hide(); c.focus('Group group;', 'taken[i] = true;'); rows[2].ops[0].show().pop(); }, 'add': () => { c.focus('group.nodes.push_back(next);', 'taken[next] = true;'); rows[2].ops[1].show().pop(); }, 'relu3': () => rows[2].ops[2].show().pop(), 'pool1': () => rows[2].ops[3].show().pop(),
    'conv4': () => { c.focus('// Rule 2', 'break;'); verdict('conv4 不能接在后面：停', false); rows[2].frame.show(0.4, 0.6); },
  });
  say('后面也是一样。conv4 这一组有三个，conv5 这一组也有三个。最后的 fc，自己一组。', {
    'conv4': () => { check1.hide(); c.unfocus(); rows[3].frame.show(); rows[3].ops.forEach((o, i) => o.show(0.3, i * 0.2)); }, 'conv5': () => { rows[4].frame.show(); rows[4].ops.forEach((o, i) => o.show(0.3, i * 0.2)); }, 'fc': () => { rows[5].frame.show(); rows[5].ops[0].show(); },
  });
  say('算一算，刚好 6 组。', { '6 组': () => { verdict('15 个运算 → 6 组', true); check1.pop(); } });
});
// The frames have to be behind the boxes they surround.
for (const e of elements) if (e.scene === scenes[scenes.length - 1] && e.start.fill === SPM[1] && e.start.label === '') e.node.parentNode.insertBefore(e.node, e.node.parentNode.children[1]);

// ------------------------------------------------------------------ 12
scene('细节：两个输入，与顺序', () => {
  say('还有两个细节要注意。第一个，是残差的加法。');
  const y = 640, xs = [820, 1080, 1340, 1600];
  const frame = box(1210, y, 1060, 150, '', SPM, { r: 22, on: true });
  const b = GROUPS[2].map((n, i) => op(xs[i], y, n, { w: 190, h: 90, size: 34, on: true }));
  xs.slice(1).forEach((x, i) => arrow([[xs[i] + 98, y], [x - 98, y]], { color: SPM[0], p: 1 }));
  box(960, 260, 1500, 150, '', DRAM, { on: true }); text(240, 260, 'DRAM', { size: 34, weight: 700, color: DRAM[0], anchor: 'start', on: true });
  const r2 = box(780, 260, 220, 90, 'relu2', GOLD, { size: 34, mono: true, on: true }), r1 = box(1120, 260, 220, 90, 'relu1', GOLD, { size: 34, mono: true, on: true });
  const a2 = arrow([[790, 315], [815, 590]], { color: DMA[0], width: 8, head: 26 }), a1 = arrow([[1115, 315], [1085, 590]], { color: DMA[0], width: 8, head: 26 });
  say('第三组里面，有 conv3 和 add。add 有两个输入。一个来自链条里的 conv3，另一个，是很早以前算好的 relu1。', {
    'add': () => b[1].pop(), 'conv3': () => b[0].pop(), 'relu1': () => { r1.pop(); a1.to({ p: 1 }, 0.8); },
  });
  const t = text(960, 800, 'reads %relu2 %relu1', { size: 40, mono: true, weight: 600 });
  say('所以这一组，要从 DRAM 读两份数据，relu2 和 relu1。这两份都准备好，这一组才能开始。', { '读两份': () => { a2.to({ p: 1 }, 0.8); t.show(); } });
  t.hide();
  const c = code(FUSION, 'std::sort(groups.begin(), groups.end(),', 'return a.nodes.back()', 300, 770, { size: 22, width: 1320 });
  say('怎么保证呢？代码最后会做一次排序，用的是每一组最后一个运算的位置。这样一来，每一组需要的东西，一定都排在它的前面。', {
    '排序': () => c.show(), '最后一个运算': () => b[3].pop(),
  });
});

// ------------------------------------------------------------------ 13
scene('细节：装不下怎么办', () => {
  say('第二个细节。融合得越长，SPM 里要同时放的东西就越多。万一装不下，怎么办？');
  const Y = 270, xs = [330, 610, 890, 1170];
  const frame = box(750, Y, 1130, 140, '', SPM, { r: 22, on: true });
  const b = ['conv', 'add', 'relu', 'pool'].map((n, i) => op(xs[i], Y, n, { w: 210, h: 84, size: 34, on: true }));
  const spm = box(1640, 540, 370, 330, '', SPM, { on: true }); text(1640, 750, 'SPM　32 KB', { size: 34, weight: 700, color: SPM[0], on: true });
  const parts = [[648, 'conv', MXU], [544, 'add', VPU], [440, 'relu', VPU], [316, 'pool', VPU]].map(([y, n, p]) => box(1640, y, 330, 92, n + ' 的数据', p, { size: 28 }));
  const over = text(1640, 230, '放不下！', { size: 40, weight: 700, color: RED[0] });
  const c = code('steps/ch14_compiler/compiler.cpp', 'while (!choose_tiling(g, groups[i]', 'split_group(groups', 80, 520, { size: 19.5, width: 1330 });
  say('编译器会先试着，把数据切得更小。如果切到最小还是放不下，就把链条的最后一个运算切下来，让它自己成为一组，然后再试一次。', {
    '把数据切得': () => { parts.forEach((p, i) => p.show(0.3, i * 0.2)); c.show(); }, '还是放不下': () => { over.show().pop(); parts[3].to({ fill: RED[1], stroke: RED[0] }, 0.3); c.focus('while (!choose'); },
    '切下来': () => { c.focus('split_group'); b[3].to({ y: 410, x: 1170 }, 0.7); frame.to({ w: 850, x: 610 }, 0.7); parts[3].hide(); over.hide(); }, '再试一次': () => c.focus('while (!choose'),
  });
  say('先乐观地融合，不行，再退一步。这样比一开始就精确地判断能不能融合，要简单得多。', { '先乐观': () => c.unfocus() });
});

// ------------------------------------------------------------------ 14
scene('跑起来看看', () => {
  const c = code('./build/ch07_fusion', '== 1. Groups', 'fused ', 60, 110, { size: 24, width: 1300, title: '$ ./build/ch07_fusion', plain: true, lead: 1.6 });
  say('来看实际跑出来的结果。', { '实际': () => c.show() });
  say('上半部，就是编译器分出来的 6 组，和我们刚刚自己推导的，一模一样。', { '上半部': () => c.reveal('== 1.', 'fc  ', 0.2) });
  say('第一行写着 2 users，表示 relu1 有两个使用者，所以停在那里。第三行读了两份数据，就是残差的两个输入。', {
    '第一行': () => c.focus('conv1+relu1'), '第三行': () => c.focus('conv3+add'),
  });
  say('下半部是效果。', { '下半部': () => { c.unfocus(); c.reveal('== 2.', 'fused ', 0.2); } });
  // Bars: gray before, green after.
  const X = 1420, W = 420, data = [['DRAM 读取', 155000, 74360, ' B'], ['DRAM 写入', 111402, 29866, ' B'], ['总周期数', 68265, 44581, '']];
  const bars = data.map(([name, a, b, unit], i) => {
    const y = 190 + i * 235, t = text(X, y - 50, name, { size: 32, weight: 700, anchor: 'start' });
    const mk = (v, dy, pal) => { const w = W * v / a, r = svg('rect', { x: X, y: y + dy - 24, height: 48, rx: 6, fill: pal[0] }); const e = new El(r, { w: 0, o: 0 }, (n, s) => n.setAttribute('width', s.w)); const inside = w > 180, n = text(inside ? X + 14 : X + w + 12, y + dy, v.toLocaleString('en-US') + unit, { size: 27, weight: 600, anchor: 'start', color: inside ? '#FFFFFF' : INK }); return [e, n, w]; };
    return { t, a: mk(a, 10, GRAY.map(() => '#64748B')), b: mk(b, 66, SPM) };
  });
  const grow = p => { p[0].to({ o: 1 }, 0.05).to({ w: p[2] }, 0.8); p[1].show(0.3, 0.5); };
  say('DRAM 读取，从 155000 个字节，降到 74360。写入，从 111402，降到 29866。', {
    'DRAM': () => { c.focus('separate', 'fused '); bars[0].t.show(); grow(bars[0].a); }, '74360#1': () => grow(bars[0].b), '写入': () => { bars[1].t.show(); grow(bars[1].a); }, '29866#1': () => grow(bars[1].b),
  });
  const fast = text(1630, 820, '快 1.53 倍', { size: 58, weight: 700, color: SPM[0] });
  say('总周期数，从 68265，降到 44581。快了 1.53 倍，而计算量，一点都没有少。', {
    '总周期数': () => { bars[2].t.show(); grow(bars[2].a); }, '44581#1': () => grow(bars[2].b), '1.53': () => fast.show().pop(),
  });
  say('而且注意，这里的三个引擎，还是轮流工作的。等到第 11 章，让它们同时工作，还会更快。', { '轮流工作': () => c.focus('== 2.') });
});

// ------------------------------------------------------------------ 15
scene('三个常见错误', () => {
  const items = [['忘了检查使用者的数量', '另一个使用者读到从来没写过的 DRAM'], ['用第一个运算的位置来排序', '另一个输入还没算好，这一组就开始了'], ['以为融合越多越好', 'SPM 塞满，数据切得很碎，反而变慢']];
  const rows = items.map(([a, b], i) => { const y = 290 + i * 200; return [box(230, y, 90, 90, i + 1, RED, { solid: true, size: 44, r: 45 }), text(330, y - 28, a, { size: 46, weight: 700, anchor: 'start' }), text(330, y + 40, b, { size: 36, color: SOFT, anchor: 'start' })]; });
  const head = i => { rows[i][0].show(); rows[i][1].show(); }, body = i => () => rows[i][2].show();
  text(230, 140, '三个常见错误', { size: 52, weight: 700, color: RED[0], anchor: 'start', on: true });
  say('最后，来看三个常见的错误。');
  say('第一，忘了检查使用者的数量。这样结果只留在 SPM 里，另一个使用者，就会从 DRAM 读到一块从来没有写过的数据。', { '第一': () => head(0), '另一个使用者': body(0) });
  say('第二，用每一组第一个运算的位置来排序。这样加法的另一个输入，可能还没有算好，这一组就开始了。', { '第二': () => head(1), '可能还没有': body(1) });
  say('第三，以为融合越多越好。链条太长，SPM 会塞满，数据只能切得很碎，反而变慢。', { '第三': () => head(2), 'SPM': body(2) });
});

// ------------------------------------------------------------------ 16
scene('动动脑', () => {
  const b = ['Conv', 'Pool', 'ReLU'].map((n, i) => box(560 + i * 400, 330, 260, 120, n, i ? VPU : MXU, { solid: true, size: 44, on: true }));
  [0, 1].forEach(i => arrow([[700 + i * 400, 330], [820 + i * 400, 330]], { p: 1 }));
  const q = text(960, 540, '会怎么融合？ReLU 还是免费的吗？', { size: 48, weight: 700 });
  say('来做一道练习题。如果模型的顺序，是卷积、池化，最后才是激活，会怎么融合？激活还是免费的吗？', { '卷积': () => b[0].pop(), '池化': () => b[1].pop(), '激活': () => b[2].pop(), '会怎么融合': () => q.show() });
  const n = [3, 2, 1].map(k => text(960, 730, k, { size: 120, weight: 700, color: MXU[0] }));
  say('可以先按暂停，想一想。', {}, 0.3);
  n.forEach((e, i) => { e.show(0.2).hide(0.2, 0.8); wait(1); });
  const frame = box(960, 330, 1130, 190, '', SPM, { r: 26 });
  scenes[scenes.length - 1].node.insertBefore(frame.node, b[0].node);
  const a1 = text(960, 700, '还是一组', { size: 46, weight: 700, color: SPM[0] }), a2 = text(960, 790, 'ReLU 前面是 Pool，要多用一条 VecRelu 指令', { size: 42, weight: 600, color: RED[0] });
  say('答案是，三个还是融合成一组。', { '融合成一组': () => { frame.show(); a1.show(); } });
  say('但是激活的前面是池化，不是卷积，没有办法搭卷积的便车。所以要多用一条激活指令，就不是免费的了。', { '激活的前面': () => b[1].pop(), '多用一条': () => a2.show() });
});

// ------------------------------------------------------------------ 17
scene('小结', () => {
  const rows = ['融合让中间结果留在芯片上，还能让 ReLU 免费', '规则一：中间结果只有一个使用者', '规则二：下一个运算能一小块一小块地做', '装不下，就把尾巴切掉再试'].map((s, i) => [box(250, 270 + i * 125, 36, 36, '', i ? MXU : SPM, { solid: true, r: 18 }), text(320, 270 + i * 125, s, { size: 46, weight: 600, anchor: 'start' })]);
  const on = i => () => rows[i].forEach(e => e.show());
  text(232, 140, '小结', { size: 56, weight: 700, color: MXU[0], anchor: 'start', on: true });
  say('最后总结一下。融合，让中间结果留在芯片上，少搬数据，还能让激活函数免费。', { '让中间结果': on(0) });
  say('规则有两条。中间结果只有一个使用者，而且下一个运算，可以一小块一小块地做。', { '中间结果': on(1), '下一个运算': on(2) });
  say('如果装不下，就把尾巴切掉，再试一次。', { '尾巴': on(3) });
  const next = box(960, 820, 1240, 110, '下一章：内存规划', MXU, { size: 46, solid: true });
  say('不过，每一组的结果，还是要写回 DRAM。那么这些数据，应该放在哪个地址，才最省空间呢？这就是下一章的主题，内存规划。', { '内存规划': () => next.show() });
  say('完整的文字、代码和更多练习，都在网页上。我们下一章见。', {}, 1.5);
});
