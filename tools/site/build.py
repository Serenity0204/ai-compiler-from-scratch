"""Builds the tutorial website from the README.md files and sources in steps/.

Usage: pip install markdown pygments && python tools/site/build.py [output folder]
"""
import html
import json
import os
import re
import shutil
import sys

import markdown
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_for_filename

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
STEPS = os.path.join(ROOT, "steps")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "_site")
REPO = "https://github.com/Serenity0204/ai-compiler-from-scratch"
BLOB = REPO + "/blob/master/"
CODE = (".sv", ".h", ".cpp", ".py", ".sh")

# Length and sections of each video, written by tools/video/publish.py. The videos themselves
# are on the branch "videos"; pages.yml copies them into the site.
VIDEOS = json.load(open(os.path.join(ROOT, "tools", "video", "videos.json"), encoding="utf-8"))

PARTS = [("开始", ["ch00", "ch01", "ch02", "ch03"]), ("让模型变小", ["ch04", "ch05"]),
         ("认识硬件", ["ch06"]), ("为硬件编译", ["ch07", "ch08", "ch09", "ch10", "ch11"]),
         ("跑起来", ["ch12", "ch13", "ch14"]), ("进阶篇：编译 GPT", ["ch15", "ch16", "ch17", "ch18", "ch19", "ch20", "ch21", "ch22", "ch23"]),
         ("硬件篇（选读）：把芯片刻出来", ["ch24", "ch25", "ch26", "ch27", "ch28", "ch29", "ch30", "ch31"])]


def read(*path):
    with open(os.path.join(*path), encoding="utf-8") as f:
        return f.read()


def code_files(step):
    """Circuits first, then headers, implementations, the demo and scripts."""
    def order(name):
        stem, ext = os.path.splitext(name)
        return (ext != ".sv", name == "demo.cpp", ext in (".py", ".sh"), stem, ext != ".h")
    return sorted((f for f in os.listdir(os.path.join(STEPS, step)) if f.endswith(CODE)), key=order)


def title_of(step):
    """'# 第 07 章　算子融合' -> ('07', '算子融合')"""
    line = read(STEPS, step, "README.md").split("\n", 1)[0]
    m = re.match(r"# 第 (\d\d) 章\s*(.*)", line)
    return m.group(1), m.group(2)


def fix_link(step, url):
    """Links work on GitHub as written; here they point to pages and embedded sources."""
    if "://" in url or url.startswith("#"):
        return url
    path = os.path.normpath(os.path.join("steps", step, url)).replace(os.sep, "/")
    parts = path.split("/")
    if parts[0] == "steps" and len(parts) == 3:
        target = "" if parts[1] == step else f"../{parts[1]}/"
        if parts[2] == "README.md":
            return target or "./"
        if parts[2].endswith(CODE) and parts[1].startswith("ch"):
            return f"{target}#code-{parts[2]}"
    return BLOB + path


def render_text(step):
    text = read(STEPS, step, "README.md").replace("<details>", '<details markdown="1">')
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "codehilite", "md_in_html", "sane_lists", "toc"],
                             extension_configs={"codehilite": {"guess_lang": False},
                                                "toc": {"slugify": lambda value, sep: re.sub(r"\s+", sep, value.strip())}})
    body = re.sub(r'<a href="([^"]+)"', lambda m: f'<a href="{fix_link(step, m.group(1))}"', body)
    body = re.sub(r'<p><img alt="([^"]*)" src="([^"]+)" ?/?></p>',
                  r'<a class="figure" href="\2"><img alt="\1" src="\2"></a>', body)
    # Wide tables scroll inside their own box.
    return body.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")


def render_code(step):
    files = code_files(step)
    if not files:
        return ""
    tabs, panels = [], []
    for name in files:
        source = read(STEPS, step, name)
        pretty = highlight(source, get_lexer_for_filename(name), HtmlFormatter(cssclass="codehilite", linenos=False))
        lines = source.count("\n")
        tabs.append(f'<a href="#code-{name}" data-file="{name}">{name}</a>')
        panels.append(f'<section class="file" id="code-{name}" data-file="{name}"><header><strong>{name}</strong>'
                      f'<span>{lines} 行</span><a href="{BLOB}steps/{step}/{name}">在 GitHub 上打开</a></header>{pretty}</section>')
    return (f'<section class="sources"><h2 id="code">本章全部代码</h2><p>都在 <a href="{REPO}/tree/master/steps/{step}">'
            f'<code>steps/{step}</code></a> 文件夹里。</p><nav class="tabs" aria-label="文件">{"".join(tabs)}</nav>'
            f'{"".join(panels)}</section>')


def clock(seconds):
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def render_video(step, title):
    video = VIDEOS.get(step[:4])
    if not video:
        return ""
    src = f"../videos/{step[:4]}"
    sections = "".join(f'<li><a href="{src}.mp4#t={int(s["start"])}" data-time="{s["start"]}"><b>{clock(s["start"])}</b>{html.escape(s["title"])}</a></li>'
                       for s in video["sections"])
    return (f'<section class="video" aria-label="讲解影片"><video controls playsinline preload="none" width="1920" height="1080" '
            f'poster="{src}.jpg" src="{src}.mp4" aria-label="{html.escape(title)}：讲解影片"></video>'
            f'<details><summary>影片段落（{clock(video["duration"])}）</summary><ol>{sections}</ol></details>'
            f'<p>影片和下面的文字内容相同，可以先看影片，再读代码。配音由电脑合成。</p></section>')


def sidebar(steps, current, prefix):
    out = [f'<a class="brand" href="{prefix}">TinyNPU</a><p class="tagline">从零用 C++ 写一个 AI 编译器</p>']
    for part, keys in PARTS:
        out.append(f"<h2>{part}</h2><ol>")
        for step in steps:
            if step[:4] in keys:
                number, title = title_of(step)
                here = ' aria-current="page"' if step == current else ""
                out.append(f'<li><a href="{prefix}{step}/"{here}><b>{number}</b>{html.escape(title)}</a></li>')
        out.append("</ol>")
    out.append(f'<a class="repo" href="{REPO}">GitHub 上的源代码</a>')
    return "".join(out)


def page(title, side, main, prefix):
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<meta name="description" content="从零用 C++ 写一个 AI 编译器与 runtime：图优化、量化、融合、内存规划、切块、调度，每一步都有插图和代码。">
<link rel="stylesheet" href="{prefix}style.css">
<script src="{prefix}site.js" defer></script>
</head>
<body>
<a class="skip" href="#main">跳到正文</a>
<details class="menu"><summary>目录</summary><nav aria-label="章节">{side}</nav></details>
<aside><nav aria-label="章节">{side}</nav></aside>
<main id="main">{main}</main>
</body>
</html>
"""


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    # A chapter appears on the site as soon as it has a text.
    steps = sorted(d for d in os.listdir(STEPS)
                   if d.startswith("ch") and os.path.exists(os.path.join(STEPS, d, "README.md")))
    shutil.rmtree(OUT, ignore_errors=True)

    for i, step in enumerate(steps):
        number, title = title_of(step)
        text = render_text(step)
        # The last paragraph holds the previous / next links for GitHub. The site has its own.
        text = re.sub(r"(<hr ?/?>\s*)?<p>(上一章|下一章)：(?:(?!</p>).)*</p>\s*$", "", text, flags=re.S)
        text = text.replace("</h1>", "</h1>" + render_video(step, title), 1)
        links = []
        for j, label in ((i - 1, "上一章"), (i + 1, "下一章")):
            if 0 <= j < len(steps):
                n, t = title_of(steps[j])
                links.append(f'<a class="{"prev" if j < i else "next"}" href="../{steps[j]}/"><small>{label}</small>{n}　{html.escape(t)}</a>')
        pager = f'<nav class="pager" aria-label="前后章">{"".join(links)}</nav>'
        main_html = f"<article>{text}</article>{pager}{render_code(step)}"
        write(os.path.join(OUT, step, "index.html"), page(f"{number} {title} - TinyNPU", sidebar(steps, step, "../"), main_html, "../"))
        images = os.path.join(STEPS, step, "images")
        if os.path.isdir(images):
            shutil.copytree(images, os.path.join(OUT, step, "images"))

    cards = []
    for part, keys in PARTS:
        rows = ""
        for step in steps:
            if step[:4] in keys:
                number, title = title_of(step)
                got = re.search(r"\*\*这一章你会得到\*\*：(.*)", read(STEPS, step, "README.md")).group(1).strip()
                got = re.sub(r"[*`]", "", got)
                video = VIDEOS.get(step[:4])
                length = f'<small>影片 {clock(video["duration"])}</small>' if video else "<small>选读</small>" if "选读" in part else ""
                rows += f'<li><a href="{step}/"><b>{number}</b><span><strong>{html.escape(title)}{length}</strong>{html.escape(got)}</span></a></li>'
        cards.append(f'<section><h2>{part}</h2><ol class="chapters">{rows}</ol></section>')
    home = f"""<div class="home"><h1>从零用 C++ 写一个 AI 编译器</h1>
<p class="lead">把 PyTorch 模型一步步变成加速器指令，再真正跑起来。只用基础 C++ 语法与 STL。每一步都有插图、手算例子和可以执行的代码，第 00 到 23 章还有讲解影片。有兴趣的话，还可以选读硬件篇：用 SystemVerilog 把芯片也做出来。</p>
<p class="actions"><a class="button" href="ch00_overview/">从第 00 章开始</a><a href="{REPO}/tree/master/project">整合好的完整项目</a><a href="{REPO}">GitHub 上的源代码</a></p>
<a class="figure" href="ch00_overview/images/ch00_journey.svg"><img alt="一个模型从 PyTorch 到芯片的旅程" src="ch00_overview/images/ch00_journey.svg"></a>
{"".join(cards)}</div>"""
    write(os.path.join(OUT, "index.html"), page("TinyNPU：从零用 C++ 写一个 AI 编译器", sidebar(steps, None, "./"), home, "./"))
    css = read(HERE, "style.css") + HtmlFormatter(style="default").get_style_defs(".codehilite").replace("background: #f8f8f8;", "")
    write(os.path.join(OUT, "style.css"), css)
    shutil.copy(os.path.join(HERE, "site.js"), OUT)
    write(os.path.join(OUT, ".nojekyll"), "")
    print(f"wrote {len(steps) + 1} pages to {OUT}")


main()
