// Turns a chapter script into a video.
//
//   node render.js ch07 lines            writes out/ch07/lines.json (what has to be spoken)
//   python tts.py out/ch07 <models>      speaks it
//   node render.js ch07 frames 12.5 40   writes single pictures at these seconds
//   node render.js ch07 check            looks for layout mistakes, writes one picture per sentence
//   node render.js ch07 video            writes out/ch07/ch07.mp4 and ch07.vtt
//   node render.js ch07 video 2          the same, but draws only the third quarter again
//   node render.js ch07 sound            the same, but keeps the pictures of the last run
//
// Needs Playwright, ffmpeg and a compiled project (the demo output is real).
const { chromium } = require('playwright');
const { spawn, execFileSync } = require('child_process');
const fs = require('fs'), http = require('http'), path = require('path');

const ROOT = path.join(__dirname, '..', '..');
const [name, mode, ...rest] = process.argv.slice(2);
const OUT = path.join(process.env.VIDEO_OUT || path.join(__dirname, 'out'), name);
const FPS = 30, WORKERS = 4;
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.woff2': 'font/woff2' };

function serve() {
  const server = http.createServer((q, r) => {
    const file = path.join(__dirname, decodeURIComponent(q.url.split('?')[0]));
    if (!file.startsWith(__dirname) || !fs.existsSync(file)) { r.writeHead(404); return r.end(); }
    r.writeHead(200, { 'content-type': TYPES[path.extname(file)] || 'application/octet-stream' });
    r.end(fs.readFileSync(file));
  });
  return new Promise(ok => server.listen(0, '127.0.0.1', () => ok(server)));
}

// Files named in the chapter script by a comment such as "// uses: steps/a.cpp, ./build/ch07_fusion".
// With "// code of: <commit>" the source files are taken from that commit: chapters 0 to 14 explain the
// code as it was when the basic part was finished, before later chapters added to it.
function inputs() {
  const script = fs.readFileSync(path.join(__dirname, name + '.js'), 'utf8');
  const list = script.match(/^\/\/ uses: (.*)$/m), commit = script.match(/^\/\/ code of: (\w+)$/m);
  const source = f => commit && /\.(cpp|h|py)$/.test(f) ? execFileSync('git', ['show', `${commit[1]}:${f}`], { cwd: ROOT, encoding: 'utf8' })
    : fs.readFileSync(path.join(ROOT, f), 'utf8');
  const files = {};
  for (const f of list ? list[1].split(', ') : []) {
    const [cmd, ...args] = f.split(' ');
    files[f] = f.startsWith('./build/') ? execFileSync(path.join(ROOT, cmd), args, { cwd: ROOT, encoding: 'utf8' }) : source(f);
  }
  const timing = path.join(OUT, 'timing.json');
  return { files, timing: mode !== 'lines' && fs.existsSync(timing) ? JSON.parse(fs.readFileSync(timing)) : null };
}

async function open(browser, port) {
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  page.on('pageerror', e => { console.error(e.message); process.exit(1); });
  page.on('console', m => { if (m.type() === 'error') console.log(m.text()); });
  await page.goto(`http://127.0.0.1:${port}/player.html`);
  const info = await page.evaluate(([n, i]) => start(n, i), [name, inputs()]);
  return { page, info };
}

const run = (args) => new Promise((ok, fail) => {
  const p = spawn('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-y', ...args], { stdio: ['pipe', 'inherit', 'inherit'] });
  p.done = new Promise((a, b) => p.on('close', c => c ? b(new Error('ffmpeg failed')) : a()));
  ok(p);
});

const stamp = t => new Date(Math.round(t * 1000)).toISOString().slice(11, 23);

async function main() {
  fs.mkdirSync(OUT, { recursive: true });
  const server = await serve(), port = server.address().port;
  const launch = () => chromium.launch();
  const first = await launch(), { page, info } = await open(first, port);

  if (mode !== 'lines') {
    fs.writeFileSync(path.join(OUT, name + '.vtt'), 'WEBVTT\n\n' + info.captions.map(c => `${stamp(c.start)} --> ${stamp(c.end)}\n${c.text}\n`).join('\n'));
    fs.writeFileSync(path.join(OUT, 'sections.json'), JSON.stringify(info.scenes, null, 1));
    for (const c of info.captions) if (c.end - c.start < c.text.length / 13 || c.end - c.start < 0.9) console.log(`caption outside the readable range: ${stamp(c.start)} ${c.text}`);
  }
  if (mode === 'lines') {
    fs.writeFileSync(path.join(OUT, 'lines.json'), JSON.stringify(info, null, 1));
    console.log(`${info.lines.length} sentences`);
  } else if (mode === 'frames') {
    for (const t of rest.map(Number)) {
      await page.evaluate(x => { seek(x); }, t);
      await page.screenshot({ path: path.join(OUT, `frame-${t.toFixed(1).padStart(6, '0')}.png`) });
    }
    console.log(`${info.duration.toFixed(1)} s`, info.scenes.map(s => `${s.start.toFixed(0)} ${s.title}`).join(' | '));
  } else if (mode === 'check') {
    // One small picture per sentence, taken when it ends, and a list of layout mistakes.
    const known = new Set(), shots = [];
    for (let i = 0; i < info.lines.length; i++) {
      const next = i + 1 < info.starts.length ? info.starts[i + 1] : info.duration, t = Math.min(next, info.starts[i] + info.ends[i]) - 0.05;
      for (const m of await page.evaluate(x => audit(x), t)) if (!known.has(m)) { known.add(m); console.log(`${t.toFixed(1)} s, sentence ${i}: ${m}`); }
      shots.push(await page.screenshot({ type: 'jpeg', quality: 80, scale: 'css' }));
    }
    const PER = 20;
    for (let k = 0; k * PER < shots.length; k++) {
      const sheet = await first.newPage({ viewport: { width: 1920, height: 5 * 274 } });
      await sheet.setContent('<body style="margin:0;background:#888">' + shots.slice(k * PER, (k + 1) * PER).map((s, i) => `<div style="float:left;width:480px;height:274px;position:relative"><img width=476 src="data:image/jpeg;base64,${s.toString('base64')}"><b style="position:absolute;left:220px;top:2px;color:#c00;font:14px sans-serif">${k * PER + i}</b></div>`).join(''));
      await sheet.screenshot({ path: path.join(OUT, `check${k}.png`) });
      await sheet.close();
    }
    console.log(`${name}: ${info.duration.toFixed(1)} s, ${info.lines.length} sentences, ${Math.ceil(shots.length / PER)} sheets`);
  } else {
    const total = Math.ceil(info.duration * FPS);
    let done = 0, drawn = 0;
    const work = async (w) => {
      const browser = w ? await launch() : first;
      const p = w ? (await open(browser, port)).page : page;
      const a = Math.floor(total * w / WORKERS), b = Math.floor(total * (w + 1) / WORKERS);
      const enc = await run(['-f', 'image2pipe', '-framerate', FPS, '-c:v', 'mjpeg', '-i', '-', '-c:v', 'libx264', '-preset', 'fast', '-crf', '21',
        '-tune', 'animation', '-pix_fmt', 'yuv420p', '-color_range', 'tv', '-g', FPS * 4, '-threads', '1', path.join(OUT, `part${w}.mp4`)]);
      let shot = null;
      for (let f = a; f < b; f++) {
        if (await p.evaluate(x => seek(x), f / FPS) || !shot) { shot = await p.screenshot({ type: 'jpeg', quality: 95 }); drawn++; }
        if (!enc.stdin.write(shot)) await new Promise(ok => enc.stdin.once('drain', ok));
        if (++done % 3000 === 0) console.log(`${done}/${total} frames, ${drawn} drawn`);
      }
      enc.stdin.end();
      await enc.done;
      await browser.close();
    };
    if (mode !== 'sound') await Promise.all((rest.length ? rest.map(Number) : [...Array(WORKERS).keys()]).map(work));

    // The sound track: every sentence at its start time.
    const timing = inputs().timing, rate = 24000, sound = new Float32Array(Math.ceil(info.duration * rate));
    info.starts.forEach((s, i) => {
      const pcm = execFileSync('ffmpeg', ['-loglevel', 'error', '-i', path.join(OUT, timing[i].file), '-f', 'f32le', '-ac', '1', '-ar', String(rate), '-'], { maxBuffer: 1 << 28 });
      sound.set(new Float32Array(new Uint8Array(pcm).buffer), Math.round(s * rate));
    });
    fs.writeFileSync(path.join(OUT, 'sound.f32'), Buffer.from(sound.buffer));
    fs.writeFileSync(path.join(OUT, 'parts.txt'), [...Array(WORKERS).keys()].map(w => `file part${w}.mp4\n`).join(''));
    const mux = await run(['-f', 'concat', '-i', path.join(OUT, 'parts.txt'), '-f', 'f32le', '-ar', rate, '-ac', '1', '-i', path.join(OUT, 'sound.f32'),
      '-c:v', 'copy', '-af', 'loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000', '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', path.join(OUT, name + '.mp4')]);
    await mux.done;
    fs.rmSync(path.join(OUT, 'sound.f32')); fs.rmSync(path.join(OUT, 'parts.txt'));
    console.log(`${name}.mp4: ${info.duration.toFixed(1)} s, ${drawn} new pictures`);
  }
  if (first.isConnected()) await first.close();
  server.close();
}
main().catch(e => { console.error(e); process.exit(1); });
