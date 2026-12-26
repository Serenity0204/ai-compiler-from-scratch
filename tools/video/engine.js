// A small animation engine. The picture depends only on the time t, so every render is identical.
//
// A chapter calls scene() and say(). say() speaks one sentence; its cues run at the moment a word
// is spoken. Everything a cue animates starts at that moment.
'use strict';

const NS = 'http://www.w3.org/2000/svg';
const stage = document.getElementById('stage');

// The colors of tools/figures/figlib.py: [strong, light]
const DRAM = ['#64748B', '#E2E8F0'], DMA = ['#EA8A0B', '#FEE9C7'], SPM = ['#0E9F6E', '#CFF3E3'];
const MXU = ['#7C3AED', '#E9DDFE'], VPU = ['#0284C7', '#D3EEFC'], RED = ['#DC2F45', '#FFE0E3'];
const GOLD = ['#B7860B', '#FBF0C9'], GRAY = ['#94A3B8', '#F1F5F9'];
const INK = '#1E293B', SOFT = '#5B6B82', LINE = '#CBD5E1', PAPER = '#FFFDF8';

let now = 0;                 // the time at which the script currently schedules things
let layer = null;            // the parent of new elements
let timing = {};             // sentence number -> {duration, chars: [time of each character]}
const files = {};            // source files and program output, shown as they are
const elements = [], scenes = [], lines = [], captions = [];

// ---------- elements ----------

function svg(tag, attrs, parent) {
  const node = document.createElementNS(NS, tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  (parent || layer).appendChild(node);
  return node;
}

function mix(a, b, p) {
  if (typeof a === 'number') return a + (b - a) * p;
  if (a[0] === '#' && b[0] === '#' && a !== b) {
    const v = [1, 3, 5].map(i => Math.round(parseInt(a.substr(i, 2), 16) * (1 - p) + parseInt(b.substr(i, 2), 16) * p));
    return '#' + v.map(x => x.toString(16).padStart(2, '0')).join('');
  }
  return p < 0.5 ? a : b;
}

const ease = p => p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2;

class El {
  // draw(node, state) copies the animated values to the SVG node.
  constructor(node, state, draw) {
    this.node = node;
    this.start = Object.assign({ x: 0, y: 0, s: 1, o: 1 }, state);
    this.target = Object.assign({}, this.start);
    this.keys = {};
    this.draw = draw;
    this.last = '';
    this.scene = scenes[scenes.length - 1];
    elements.push(this);
  }
  to(values, duration = 0.6, delay = 0) {
    for (const k in values) {
      if (this.target[k] === undefined) throw new Error('unknown property ' + k);
      (this.keys[k] = this.keys[k] || []).push({ t: now + delay, d: duration, from: this.target[k], to: values[k] });
      this.target[k] = values[k];
    }
    return this;
  }
  show(duration = 0.5, delay = 0) { return this.to({ o: 1 }, duration, delay); }
  hide(duration = 0.4, delay = 0) { return this.to({ o: 0 }, duration, delay); }
  pop(delay = 0) { return this.to({ s: 1.12 }, 0.2, delay).to({ s: 1 }, 0.3, delay + 0.2); }
  at(t) {
    const v = Object.assign({}, this.start);
    for (const k in this.keys) {
      for (const key of this.keys[k]) {
        if (key.t > t) break;
        const p = key.d <= 0 ? 1 : Math.min(1, (t - key.t) / key.d);
        v[k] = mix(key.from, key.to, ease(p));
      }
    }
    return v;
  }
  apply(t) {
    const v = this.at(t);
    const signature = JSON.stringify(v, (k, x) => typeof x === 'number' ? Math.round(x * 100) / 100 : x);
    if (signature === this.last) return false;
    this.last = signature;
    this.node.setAttribute('transform', `translate(${v.x} ${v.y}) scale(${v.s})`);
    this.node.setAttribute('opacity', v.o);
    this.node.style.display = v.o <= 0.001 ? 'none' : '';
    if (this.draw) this.draw(this.node, v);
    return true;
  }
}

// Elements start hidden unless {on: true} is given.
function text(x, y, str, { size = 32, color = INK, weight = 400, anchor = 'middle', mono = false, on = false } = {}) {
  const node = svg('text', { 'font-size': size, 'font-weight': weight, 'text-anchor': anchor, class: mono ? 'mono' : '' });
  return new El(node, { x, y, o: on ? 1 : 0, str: String(str), color }, (n, v) => {
    n.textContent = v.str;
    n.setAttribute('fill', v.color);
  });
}

// A number that counts up or down: number.to({value: 41})
function number(x, y, value, { size = 32, color = INK, weight = 700, anchor = 'middle', format = v => Math.round(v).toLocaleString('en-US'), on = false } = {}) {
  const node = svg('text', { 'font-size': size, 'font-weight': weight, 'text-anchor': anchor, fill: color });
  return new El(node, { x, y, o: on ? 1 : 0, value }, (n, v) => { n.textContent = format(v.value); });
}

// A rounded box around its center (x, y).
function box(x, y, w, h, label, pal, { size = 30, solid = false, r = 14, sub = '', mono = false, weight = 600, on = false, sw = 3, dash = '' } = {}) {
  const node = svg('g', {});
  const rect = svg('rect', { rx: r, 'stroke-width': sw, 'stroke-dasharray': dash }, node);
  const a = svg('text', { 'font-size': size, 'font-weight': weight, 'text-anchor': 'middle', class: mono ? 'mono' : '', y: sub ? -size * 0.42 : 0 }, node);
  const b = svg('text', { 'font-size': size * 0.68, 'text-anchor': 'middle', y: size * 0.72 }, node);
  b.textContent = sub;
  return new El(node, { x, y, w, h, o: on ? 1 : 0, label: String(label), fill: solid ? pal[0] : pal[1], stroke: pal[0], ink: solid ? '#FFFFFF' : INK }, (n, v) => {
    rect.setAttribute('x', -v.w / 2); rect.setAttribute('y', -v.h / 2);
    rect.setAttribute('width', v.w); rect.setAttribute('height', v.h);
    rect.setAttribute('fill', v.fill); rect.setAttribute('stroke', v.stroke);
    a.textContent = v.label; a.setAttribute('fill', v.ink); b.setAttribute('fill', v.ink);
  });
}

// A line with an arrow head that draws itself: arrow([[x, y], ...]).to({p: 1})
function arrow(points, { color = SOFT, width = 6, head = 20, dash = '', p = 0 } = {}) {
  const node = svg('g', {});
  const path = svg('polyline', { fill: 'none', stroke: color, 'stroke-width': width, 'stroke-linejoin': 'round', 'stroke-dasharray': dash }, node);
  const tip = svg('polygon', { fill: color }, node);
  const lengths = points.slice(1).map((q, i) => Math.hypot(q[0] - points[i][0], q[1] - points[i][1]));
  const total = lengths.reduce((a, b) => a + b, 0);
  return new El(node, { p }, (n, v) => {
    let left = v.p * total, i = 0;
    const out = [points[0]];
    while (i < lengths.length - 1 && left > lengths[i]) { left -= lengths[i]; out.push(points[++i]); }
    const [x0, y0] = points[i], [x1, y1] = points[i + 1], f = Math.min(1, left / lengths[i]);
    const x = x0 + (x1 - x0) * f, y = y0 + (y1 - y0) * f, ux = (x1 - x0) / lengths[i], uy = (y1 - y0) / lengths[i];
    out.push([x - ux * head * 0.8, y - uy * head * 0.8]);
    n.style.visibility = v.p * total < head ? 'hidden' : '';
    path.setAttribute('points', out.map(q => q.join()).join(' '));
    tip.setAttribute('points', [[x, y], [x - ux * head - uy * head * 0.55, y - uy * head + ux * head * 0.55],
      [x - ux * head + uy * head * 0.55, y - uy * head - ux * head * 0.55]].map(q => q.join()).join(' '));
  });
}

// Everything created by build() belongs to one element that can be moved or hidden as a whole.
function group(build, { x = 0, y = 0, on = false } = {}) {
  const node = svg('g', {}), saved = layer;
  layer = node;
  const parts = build();
  layer = saved;
  return Object.assign(new El(node, { x, y, o: on ? 1 : 0 }), { parts });
}

// ---------- code and program output ----------

const CPP = /(\/\/.*$)|("(?:[^"\\]|\\.)*")|\b(if|for|while|return|break|continue|const|static|bool|int|true|false|size_t|auto)\b|\b(std|vector|Graph|Node|Group|OpKind|DType|TilingPlan|Instr)\b|\b(\d+)\b/g;
const VERILOG = /(\/\/.*$)|("(?:[^"\\]|\\.)*")|\b(module|endmodule|input|output|logic|signed|unsigned|always_ff|always_comb|posedge|negedge|assign|begin|end|if|else|for|generate|endgenerate|genvar|parameter|localparam|int|typedef|enum|struct|packed|case|endcase|default|function|endfunction|automatic|return|assert|property|endproperty|disable|iff)\b|(\$\w+)|\b(\d*'s?[bdh][0-9a-fA-F_]+|'[01]|\d+)\b/g;
const CODE_COLORS = [null, '#5F7A4E', '#A8501C', '#7C3AED', '#0369A1', '#B45309'];

function codeLine(node, line, words = CPP) {
  let end = 0;
  const add = (s, color) => { if (s) { const t = svg('tspan', { fill: color }, node); t.textContent = s; } };
  for (const m of line.matchAll(words)) {
    add(line.slice(end, m.index), INK);
    add(m[0], CODE_COLORS[[1, 2, 3, 4, 5].find(i => m[i] !== undefined)]);
    end = m.index + m[0].length;
  }
  add(line.slice(end), INK);
}

// Lines `from`..`to` of a file, found by their text. focus(a, b) highlights lines by text.
// '^text' only matches at the start of a line.
const hit = (line, s) => s[0] === '^' ? line.startsWith(s.slice(1)) : line.includes(s);
function code(file, from, to, x, y, { size = 22, width = 1200, title = file, lead = 1.62, plain = false } = {}) {
  const all = files[file].split('\n');
  const a = all.findIndex(l => hit(l, from));
  const b = all.findIndex((l, i) => i >= a && hit(l, to));
  if (a < 0 || b < 0) throw new Error(`${file}: cannot find "${a < 0 ? from : to}"`);
  const rows = all.slice(a, b + 1), indent = Math.min(...rows.filter(l => l.trim()).map(l => l.search(/\S/)));
  // Make the panel fit between y and the captions, and every line fit into it.
  const cols = Math.max(...rows.map(l => [...l.slice(indent)].reduce((n, c) => n + (c.charCodeAt(0) < 0x2E80 ? 0.6 : 1), 0)));
  size = Math.min(size, (width - 52) / cols);
  lead = Math.max(1.32, Math.min(lead, (965 - y - 80) / rows.length / size));
  size = Math.min(size, (965 - y - 80) / rows.length / lead);
  if (size < 17) console.error(`small text (${size.toFixed(1)}): ${file} "${from}"`);
  const step = size * lead, top = 62, height = top + rows.length * step + 18;
  const lineEls = [];
  let band;
  const panel = group(() => {
    svg('rect', { x: 0, y: 0, width, height, rx: 16, fill: plain ? '#1E293B' : '#FFFFFF', stroke: plain ? '#1E293B' : LINE, 'stroke-width': 2 });
    const t = svg('text', { x: 26, y: 32, 'font-size': 20, fill: plain ? '#94A3B8' : SOFT, class: 'mono' });
    t.textContent = title;
    band = new El(svg('rect', { x: 8, width: width - 16, rx: 8, fill: plain ? '#334155' : '#FEF3C7' }), { h: step, o: 0 }, (n, v) => n.setAttribute('height', v.h));
    rows.forEach((row, i) => {
      const node = svg('text', { 'font-size': size, class: 'mono', 'xml:space': 'preserve' });
      if (plain) { node.textContent = row.slice(indent); node.setAttribute('fill', '#E2E8F0'); } else codeLine(node, row.slice(indent), /\.sv$/.test(file) ? VERILOG : CPP);
      lineEls.push(new El(node, { x: 26, y: top + (i + 0.5) * step, o: plain ? 0 : 1 }));
    });
  }, { x, y });
  const find = (s, start = 0) => {
    const i = rows.findIndex((l, k) => k >= start && hit(l, s));
    if (i < 0) throw new Error(`cannot find "${s}" in the shown part of ${file}`);
    return i;
  };
  panel.focus = (s, e = s) => {
    const i = find(s), j = find(e, i);
    band.to({ y: top + i * step, h: (j - i + 1) * step, o: 1 }, 0.45);
    if (!plain) lineEls.forEach((l, k) => l.to({ o: k >= i && k <= j ? 1 : 0.5 }, 0.45));
    return panel;
  };
  panel.unfocus = () => { band.hide(); if (!plain) lineEls.forEach(l => l.to({ o: 1 })); return panel; };
  panel.reveal = (s, e = s, gap = 0.12) => {
    const i = find(s), j = find(e, i);
    for (let k = i; k <= j; k++) lineEls[k].show(0.25, (k - i) * gap);
    return panel;
  };
  panel.height = height;
  return panel;
}

// ---------- script ----------

function scene(title, build) {
  const node = svg('g', {}, stage);
  const s = { title, start: now, node };
  scenes.push(s);
  layer = node;
  s.fade = new El(node, { o: 0 });
  s.fade.to({ o: 1 }, 0.5);
  now += 0.5;
  build();
  now += 0.3;
  s.fade.to({ o: 0 }, 0.4);
  now += 0.45;
  s.end = now;
}

const wait = seconds => { now += seconds; };

// Speaks one sentence. cues: {word: function}. '' means the beginning. The order must be the order spoken.
function say(sentence, cues = {}, pause = 0.45) {
  const id = lines.length, start = now;
  const t = timing[id] || { duration: sentence.length * 0.2, chars: null };
  lines.push(sentence);
  const when = i => start + (t.chars ? t.chars[i] : t.duration * i / sentence.length);
  let from = 0;
  for (const word in cues) {
    // A cue written "word#2" is the second occurrence after the previous cue.
    const [w, nth] = word.split('#');
    for (let k = 0; k < Number(nth || 1); k++) {
      const i = sentence.indexOf(w, k ? from + 1 : from);
      if (i < 0) throw new Error(`"${w}" is not in "${sentence}"`);
      from = i;
    }
    now = when(from);
    cues[word]();
  }
  // Captions: one sentence at a time, cut at punctuation if it is longer than 27 characters.
  let piece = 0;
  const cuts = [];
  const width = s => [...s].reduce((n, c) => n + (c.charCodeAt(0) < 128 ? 0.55 : 1), 0);
  for (const m of sentence.matchAll(/[^，。？！；：]+[，。？！；：]*/g)) {
    const ended = '。？！'.includes(sentence[m.index - 1]) && width(sentence.slice(piece, m.index)) > 8;
    if (m.index > piece && (ended || width(sentence.slice(piece, m.index + m[0].length)) > 27)) { cuts.push([piece, m.index]); piece = m.index; }
  }
  cuts.push([piece, sentence.length]);
  cuts.forEach(([a, b], k) => captions.push({
    start: when(a), end: k + 1 < cuts.length ? when(b) : start + t.duration + 0.25,
    text: sentence.slice(a, b).replace(/[，。；：]$/, ''),
  }));
  now = start + t.duration + pause;
  t.start = start;
  timing[id] = t;
}

// ---------- playing ----------

let captionNode, titleNode, barNode, lastCaption, lastTitle, lastBar;

function finish(chapter) {
  layer = stage;
  titleNode = svg('text', { x: 60, y: 48, 'font-size': 26, fill: SOFT, 'font-weight': 500 });
  const brand = svg('text', { x: 1860, y: 48, 'font-size': 24, fill: GRAY[0], 'text-anchor': 'end' });
  brand.textContent = chapter;
  svg('rect', { x: 0, y: 1074, width: 1920, height: 6, fill: '#E8EDF3' });
  barNode = svg('rect', { x: 0, y: 1074, width: 0, height: 6, fill: MXU[0] });
  captionNode = svg('text', { x: 960, y: 1014, 'font-size': 42, 'font-weight': 600, fill: INK, 'text-anchor': 'middle' });
}

// Draws the picture at time t. Returns false if it equals the previous one.
function seek(t) {
  let changed = false;
  for (const s of scenes) {
    const on = t >= s.start && t < s.end;
    if (s.on !== on) { s.node.style.display = on ? '' : 'none'; s.on = on; changed = true; }
  }
  for (const e of elements) {
    if (e.scene.on && e !== e.scene.fade && e.apply(t)) changed = true;
  }
  const current = scenes.find(s => s.on);
  if (current && current.fade.apply(t)) changed = true;
  const title = current ? current.title : '';
  if (title !== lastTitle) { titleNode.textContent = lastTitle = title; changed = true; }
  const caption = window.showCaptions === false ? null : captions.find(c => t >= c.start && t < c.end);
  const words = caption ? caption.text : '';
  if (words !== lastCaption) { captionNode.textContent = lastCaption = words; changed = true; }
  const bar = Math.round(1920 * t / now / 4) * 4;
  if (bar !== lastBar) { barNode.setAttribute('width', lastBar = bar); changed = true; }
  return changed;
}

// Finds layout mistakes at time t: text outside the stage, on top of other text, or wider than its box.
function audit(t) {
  seek(t);
  const out = [], seen = [];
  const strength = n => { let o = 1; for (; n && n !== stage; n = n.parentNode) { if (n.style && (n.style.display === 'none' || n.style.visibility === 'hidden')) return 0; o *= Number(n.getAttribute('opacity') || 1); } return o; };
  for (const n of stage.querySelectorAll('text')) {
    if (!n.textContent.trim() || strength(n) < 0.35 || n === barNode) continue;
    const r = n.getBoundingClientRect(), name = n.textContent.trim().slice(0, 40);
    const own = n.closest('svg') !== stage;  // inside one of the tutorial's figures
    if (r.left < 20 || r.right > 1900 || r.top < 8 || (n !== captionNode && r.bottom > 985)) out.push(`outside: ${name}`);
    const box = !own && n.previousElementSibling && n.parentNode.firstChild.tagName === 'rect' && n.parentNode.childNodes.length === 3 ? n.parentNode.firstChild.getBoundingClientRect() : null;
    if (box && r.width > box.width - 6) out.push(`wider than its box: ${name}`);
    if (own) continue;
    for (const [q, other] of seen) {
      const w = Math.min(q.right, r.right) - Math.max(q.left, r.left), h = Math.min(q.bottom, r.bottom) - Math.max(q.top, r.top);
      if (w > 4 && h > 0.3 * Math.min(q.height, r.height)) out.push(`overlap: ${other} / ${name}`);
    }
    seen.push([r, name]);
  }
  if (seen.length <= 3 && !stage.querySelector('svg')) out.push(`empty picture: ${captionNode.textContent}`);
  return out;
}

// Called by render.js.
async function start(name, input) {
  Object.assign(files, input.files);
  timing = input.timing || {};
  await new Promise((ok, fail) => {
    const s = document.createElement('script');
    s.src = name + '.js'; s.onload = ok; s.onerror = fail;
    document.body.appendChild(s);
  });
  finish(window.CHAPTER);
  // Load every font piece the texts need before the first picture.
  const all = lines.join('') + captions.map(c => c.text).join('') + stage.textContent + JSON.stringify(elements.map(e => [e.start, e.keys]));
  await Promise.all(['400', '500', '600', '700'].map(w => document.fonts.load(`${w} 30px "Noto Sans SC Variable"`, all)));
  await document.fonts.load('400 30px "JetBrains Mono Variable"', all);
  await document.fonts.load('600 30px "JetBrains Mono Variable"', all);
  return { lines, captions, duration: now, starts: lines.map((_, i) => timing[i].start), ends: lines.map((_, i) => timing[i].duration), scenes: scenes.map(s => ({ title: s.title, start: s.start })) };
}
