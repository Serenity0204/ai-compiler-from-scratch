// Building blocks shared by the chapters.
'use strict';

const opPalette = name => /^(conv|fc|gemm|matmul)/i.test(name) ? MXU : /^(relu|add|sum|pool|gap|max|avg|vec|softmax)/i.test(name) ? VPU : GRAY;
const all = (list, f) => list.forEach(f);
const showAll = (list, gap = 0.1) => all(list, (e, i) => e.show(0.35, i * gap));
const hideAll = list => all(list, e => e.hide(0.3));

function opening(chapter, title, english, sentence) {
  scene('开场', () => {
    text(960, 430, title, { size: title.length > 9 ? 96 : 124, weight: 700, on: true });
    text(960, 560, english, { size: 46, color: SOFT, on: true });
    say(sentence);
  });
}

const heading = (str, o = {}) => text(960, o.y || 145, str, Object.assign({ size: 50, weight: 700, color: MXU[0] }, o));

// Lines of text that appear one by one: list.on(0)
function bullets(rows, { x = 250, y = 270, gap = 118, size = 42, color = MXU } = {}) {
  const items = rows.map((r, i) => {
    const [a, b] = Array.isArray(r) ? r : [r];
    const parts = [box(x, y + i * gap, 30, 30, '', color, { solid: true, r: 15 }), text(x + 56, y + i * gap - (b ? 18 : 0), a, { size, weight: 600, anchor: 'start' })];
    if (b) parts.push(text(x + 56, y + i * gap + 34, b, { size: size * 0.74, color: SOFT, anchor: 'start' }));
    return parts;
  });
  return { items, on: i => () => showAll(items[i]), hide: () => hideAll(items.flat()) };
}

// A table whose rows appear one by one. widths in pixels; the first row is the header.
function table(x, y, widths, rows, { size = 30, h = 66, mono = [], on = false, align = [] } = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const lines = rows.map((row, r) => group(() => {
    svg('rect', { x: 0, y: 0, width: total, height: h, fill: r ? '#FFFFFF' : '#EEF2F6', stroke: LINE, 'stroke-width': 2 });
    let left = 0;
    row.forEach((cell, c) => {
      const end = align[c] === 'end', t = svg('text', { x: end ? left + widths[c] - 22 : left + 22, y: h / 2, 'font-size': size, 'font-weight': r ? 400 : 600, fill: INK, 'text-anchor': end ? 'end' : 'start', class: mono.includes(c) && r ? 'mono' : '' });
      t.textContent = cell; left += widths[c];
    });
  }, { x, y: y + r * h, on: on || r === 0 && on }));
  const mark = box(x + total / 2, y, total + 8, h + 6, '', DMA, { r: 8, sw: 6 });
  mark.node.firstChild.setAttribute('fill-opacity', 0);
  return { lines, show: () => showAll(lines, 0.08), on: i => () => lines[i].show(), mark: i => () => mark.show(0.2).to({ y: y + (i + 0.5) * h }, 0.35), unmark: () => mark.hide(), hide: () => { hideAll(lines); mark.hide(); } };
}

// A row of memory cells.
function cells(x, y, values, { w = 84, h = 72, pal = GRAY, size = 30, gap = 0, on = false, mono = false, r = 6 } = {}) {
  return values.map((v, i) => box(x + i * (w + gap) + w / 2, y, w, h, v, Array.isArray(pal[0]) ? pal[i % pal.length] : pal, { size, r, on, mono, sw: 2.5, weight: 500 }));
}
const paint = (e, pal, d = 0.3) => e.to({ fill: pal[1], stroke: pal[0] }, d);

// Boxes connected by arrows.
function chain(names, x0, dx, y, { w = 170, h = 80, size = 30, on = false, pal = opPalette, mono = true } = {}) {
  const boxes = names.map((n, i) => box(x0 + i * dx, y, w, h, n, pal(n), { solid: true, mono, size, r: 12, on }));
  const links = names.slice(1).map((_, i) => arrow([[x0 + i * dx + w / 2 + 3, y], [x0 + (i + 1) * dx - w / 2 - 3, y]], { p: on ? 1 : 0, width: 5, head: 18 }));
  return { boxes, links, show: () => { showAll(boxes, 0.12); all(links, (l, i) => l.to({ p: 1 }, 0.3, 0.2 + i * 0.12)); }, hide: () => { hideAll(boxes); hideAll(links); } };
}

// Program output, line by line.
const terminal = (file, from, to, o = {}) => code(file, from, to, o.x === undefined ? 60 : o.x, o.y || 110, Object.assign({ size: 24, width: 1800, plain: true, title: '$ ' + file, lead: 1.6 }, o));

// Horizontal bars with their value: bar.grow()
function bar(x, y, width, value, max, pal, { h = 56, unit = '', size = 30, label = '', inside = 200 } = {}) {
  const w = width * value / max, node = svg('rect', { x, y: y - h / 2, height: h, rx: 6, fill: pal[0] });
  const e = new El(node, { w: 0, o: 0 }, (n, s) => n.setAttribute('width', s.w));
  const t = text(w > inside ? x + w - 16 : x + w + 14, y, value.toLocaleString('en-US') + unit, { size, weight: 600, anchor: w > inside ? 'end' : 'start', color: w > inside ? '#FFFFFF' : INK });
  const l = label ? text(x - 20, y, label, { size, anchor: 'end' }) : null;
  return { grow: (d = 0.9) => { if (l) l.show(0.3); e.to({ o: 1 }, 0.05).to({ w }, d); t.show(0.3, d * 0.7); }, hide: () => { e.hide(); t.hide(); if (l) l.hide(); } };
}

// One of the tutorial's illustrations. spot('MXU') dims everything except the box with that text.
function figure(file, { x = 960, y = 505, w = 1500, maxH = 790 } = {}) {
  const doc = new DOMParser().parseFromString(files[file].replace(/\bid="/g, `id="f${elements.length}-`).replace(/url\(#/g, `url(#f${elements.length}-`), 'image/svg+xml').documentElement;
  const [, , W, H] = doc.getAttribute('viewBox').split(' ').map(Number), k = Math.min(w / W, maxH / H);
  let inner, outline;
  const shades = [], g = group(() => {
    inner = document.importNode(doc, true);
    inner.setAttribute('width', W); inner.setAttribute('height', H);
    // The page's style must not change the figure's text.
    inner.querySelectorAll('text').forEach(t => {
      const mono = /Mono/.test(t.getAttribute('font-family') || ''); t.style.dominantBaseline = 'auto';
      t.style.fontFamily = mono ? '"JetBrains Mono Variable", "Noto Sans SC Variable"' : '"Noto Sans SC Variable"';
    });
    const scaled = svg('g', { transform: `translate(${x - W * k / 2} ${y - H * k / 2}) scale(${k})` });
    scaled.appendChild(inner);
    const saved = layer; layer = scaled;
    for (let i = 0; i < 4; i++) shades.push(new El(svg('rect', { fill: PAPER }), { rx: 0, ry: 0, rw: W, rh: H, o: 0 }, (n, v) => { n.setAttribute('x', v.rx); n.setAttribute('y', v.ry); n.setAttribute('width', Math.max(0, v.rw)); n.setAttribute('height', Math.max(0, v.rh)); }));
    outline = new El(svg('rect', { fill: 'none', stroke: DMA[0], 'stroke-width': 4, rx: 10 }), { rx: 0, ry: 0, rw: W, rh: H, o: 0 }, (n, v) => { n.setAttribute('x', v.rx); n.setAttribute('y', v.ry); n.setAttribute('width', v.rw); n.setAttribute('height', v.rh); });
    layer = saved;
  });
  const place = ([a, b, c, d], dim = 0.72) => {
    const e = 5; a -= e; b -= e; c += e; d += e;
    const rects = [[0, 0, W, b], [0, d, W, H - d], [0, b, a, d - b], [c, b, W - c, d - b]];
    shades.forEach((s, i) => s.to({ rx: rects[i][0], ry: rects[i][1], rw: rects[i][2], rh: rects[i][3], o: dim }, 0.45));
    outline.to({ rx: a, ry: b, rw: c - a, rh: d - b, o: 1 }, 0.45);
    return g;
  };
  // The smallest rectangle around the text; '^' in front takes the next larger one.
  const area = key => {
    const up = key.match(/^\^*/)[0].length, str = key.slice(up);
    const [, words, nth] = str.match(/^(.*?)(?:#(\d))?$/);  // 'text#2': the second one with this text
    const t = [...inner.querySelectorAll('text')].filter(n => n.textContent.includes(words))[(nth || 1) - 1];
    if (!t) throw new Error(`"${str}" is not in ${file}: ` + [...inner.querySelectorAll('text')].map(n => n.textContent).join(' | '));
    const b = t.getBBox(), cx = b.x + b.width / 2, cy = b.y + b.height / 2;
    const around = [...inner.querySelectorAll('rect')].map(r => r.getBBox()).filter(r => r.x <= cx && r.x + r.width >= cx && r.y <= cy && r.y + r.height >= cy && r.width * r.height > b.width * b.height * 0.9).sort((p, q) => p.width * p.height - q.width * q.height);
    const r = around[up] || b;
    return r.width * r.height > W * H * 0.9 ? b : r;
  };
  const around = keys => { const r = keys.map(area); return [Math.min(...r.map(q => q.x)), Math.min(...r.map(q => q.y)), Math.max(...r.map(q => q.x + q.width)), Math.max(...r.map(q => q.y + q.height))]; };
  g.spot = (...keys) => place(around(keys));
  g.outline = (...keys) => place(around(keys), 0);  // the rest stays visible
  g.region = (a, b, c, d) => place([a, b, c, d]);  // in the figure's own coordinates
  g.clear = () => { shades.forEach(s => s.hide()); outline.hide(); return g; };
  return g;
}

// ---------- scenes every chapter has ----------

// mistakes: [title, consequence, sentence, word at which the consequence appears]
function mistakesScene(intro, items) {
  scene('常见错误', () => {
    text(230, 140, '常见错误', { size: 52, weight: 700, color: RED[0], anchor: 'start', on: true });
    const gap = items.length > 3 ? 165 : 200;
    const rows = items.map(([a, b], i) => { const y = 280 + i * gap; return [box(230, y, 84, 84, i + 1, RED, { solid: true, size: 42, r: 42 }), text(320, y - 26, a, { size: 44, weight: 700, anchor: 'start' }), text(320, y + 36, b, { size: 34, color: SOFT, anchor: 'start' })]; });
    say(intro);
    items.forEach(([, , sentence, word], i) => {
      rows[i][0].show(); rows[i][1].show();
      say(sentence, { [word]: () => rows[i][2].show() });
    });
  });
}

// The viewer gets three seconds to think. question and answer draw and speak.
function quizScene(question, answer) {
  scene('动动脑', () => {
    const q = question();
    say('可以先按暂停，想一想。', {}, 0.3);
    [3, 2, 1].forEach(k => { text(1740, 860, k, { size: 110, weight: 700, color: MXU[0] }).show(0.2).hide(0.2, 0.8); wait(1); });
    answer(q);
  });
}

// rows: [text, sentence]; next: [box text, sentence]
function summaryScene(rows, next) {
  scene('小结', () => {
    text(232, 140, '小结', { size: 56, weight: 700, color: MXU[0], anchor: 'start', on: true });
    const list = bullets(rows.map(r => r[0]), { y: 265, gap: Math.min(125, 480 / rows.length), size: 44 });
    rows.forEach(([, sentence], i) => { if (sentence) { list.on(i)(); say(sentence); } });
    if (next) {
      const b = box(960, 830, 1240, 104, next[0], MXU, { size: 44, solid: true });
      b.show();
      say(next[1]);
    }
    say('完整的文字、代码和练习，都在网页上。我们下一章见。', {}, 1.5);
  });
}

// Time from left to right, addresses from bottom to top. blocks: { name: [size, first, last, palette] }
function memoryChart(x, y, w, h, steps, bytes, blocks, { size = 30, title = '' } = {}) {
  const col = w / steps, k = h / bytes;
  svg('rect', { x, y, width: w, height: h, fill: '#FFFFFF', stroke: LINE, 'stroke-width': 3 });
  for (let i = 1; i < steps; i++) svg('line', { x1: x + i * col, x2: x + i * col, y1: y, y2: y + h, stroke: LINE, 'stroke-width': 2, 'stroke-dasharray': '6 8' });
  for (let i = 0; i < steps; i++) text(x + (i + 0.5) * col, y + h + 28, i, { size: 24, color: SOFT, on: true });
  if (title) text(x + w / 2, y - 34, title, { size: 34, weight: 700, on: true });
  const at = (name, offset) => { const [s, a, b] = blocks[name]; return { x: x + (a + b + 1) * col / 2, y: y + h - (offset + s / 2) * k }; };
  const boxes = {};
  for (const name in blocks) { const [s, a, b, pal] = blocks[name], p = at(name, bytes - s); boxes[name] = box(p.x, p.y, (b - a + 1) * col - 6, Math.max(20, s * k - 4), s * k > 24 ? name : '', pal, { size: Math.min(size, s * k * 0.75), r: 6, solid: true }); }
  const top = new El(svg('line', { x1: x - 14, x2: x + w + 14, stroke: RED[0], 'stroke-width': 7 }), { y: 0, o: 0 }, (n, s) => { n.setAttribute('y1', 0); n.setAttribute('y2', 0); });
  return {
    boxes,
    drop: (name, offset, delay = 0) => { boxes[name].to({ o: 1 }, 0.2, delay).to({ y: at(name, offset).y }, 0.6, delay + 0.15); },
    line: used => { top.to({ y: y + h - used * k }, 0.01).show(0.4); },
  };
}

// Work of the three engines over time. add('DMA', start, length, 'L0') returns a hidden bar.
function timeline(x, y, w, total, { rows = ['DMA', 'MXU'], h = 84, gap = 24, size = 30, tick = 10 } = {}) {
  const PAL = { DMA, MXU, VPU }, Y = r => y + rows.indexOf(r) * (h + gap) + h / 2, k = w / total;
  const frame = rows.map(r => [text(x - 24, Y(r), r, { size: 38, weight: 700, color: PAL[r][0], anchor: 'end', on: true }), svg('line', { x1: x, x2: x + w, y1: Y(r) + h / 2 + 6, y2: Y(r) + h / 2 + 6, stroke: LINE, 'stroke-width': 3 })]);
  const bottom = y + rows.length * (h + gap) + 14;
  if (tick) for (let t = 0; t <= total; t += tick) text(x + t * k, bottom, t, { size: 24, color: SOFT, on: true });
  return { frame, bottom, X: t => x + t * k, add: (r, start, len, label, pal = PAL[r]) => box(x + (start + len / 2) * k, Y(r), len * k - 6, h, label, pal, { size, solid: true, r: 8 }) };
}

// A waveform: one column per clock cycle. rows: {name, clock: true} | {name, bits: [0, 1, ...]} | {name, bus: [5, '', 7], pal}
// An empty bus value means "nothing useful here". step(c) shows cycle c and moves the marker to it; upto(a, b) shows several.
function wave(x, y, rows, { cw = 130, h = 62, gap = 22, names = 230, size = 28, cycles = 0, numbers = true } = {}) {
  const n = cycles || Math.max(...rows.map(r => (r.bits || r.bus || []).length)), pitch = h + gap, top = numbers ? 44 : 0;
  const height = top + rows.length * pitch - gap;
  const band = new El(svg('rect', { x: x + names, y: y - 6, width: cw, height: height + 18, rx: 8, fill: '#FEF3C7' }), { o: 0 });
  const line = (points, color) => svg('polyline', { points: points.map(p => p.join()).join(' '), fill: 'none', stroke: color, 'stroke-width': 5, 'stroke-linejoin': 'round' });
  const put = (cx, cy, s, o = {}) => { svg('text', Object.assign({ x: cx, y: cy, 'font-size': size, 'text-anchor': 'middle', fill: INK }, o)).textContent = s; };
  const labels = rows.map((r, i) => group(() => put(x + names - 24, y + top + i * pitch + h / 2, r.name, { 'text-anchor': 'end', class: 'mono' })));
  const columns = Array.from({ length: n }, (_, c) => group(() => {
    const left = x + names + c * cw, right = left + cw;
    if (numbers) put(left + cw / 2, y + 14, c, { fill: SOFT, 'font-size': size * 0.9 });
    rows.forEach((r, i) => {
      const hi = y + top + i * pitch + 4, lo = hi + h - 8, color = (r.pal || DMA)[0];
      if (r.clock) line([[left, lo], [left, hi], [left + cw / 2, hi], [left + cw / 2, lo], [right, lo]], INK);
      else if (r.bits) { if (r.bits[c] !== undefined) line([[left, (c ? r.bits[c - 1] : r.bits[0]) ? hi : lo], [left, r.bits[c] ? hi : lo], [right, r.bits[c] ? hi : lo]], color); }
      else if (r.bus[c] !== undefined && r.bus[c] !== '') {
        const p = r.pal || MXU, k = 12, m = (hi + lo) / 2;
        svg('polygon', { points: [[left + 2, m], [left + k, hi], [right - k, hi], [right - 2, m], [right - k, lo], [left + k, lo]].map(q => q.join()).join(' '), fill: p[1], stroke: p[0], 'stroke-width': 3 });
        put(left + cw / 2, m, r.bus[c], { 'font-weight': 600 });
      } else line([[left, (hi + lo) / 2], [right, (hi + lo) / 2]], LINE);
    });
  }));
  const api = {
    height, columns, labels, band,
    names: () => { showAll(labels, 0.08); return api; },
    mark: c => { band.to({ x: c * cw }, band.target.o ? 0.35 : 0).show(0.2); return api; },
    step: c => { columns[c].show(0.3); return api.mark(c); },
    upto: (a, b, gapTime = 0.25) => { for (let c = a; c <= b; c++) columns[c].show(0.3, (c - a) * gapTime); return api; },
    unmark: () => { band.hide(); return api; },
    hide: () => { hideAll(labels); hideAll(columns); band.hide(); },
  };
  return api;
}
