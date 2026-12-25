"""A few helpers to draw the tutorial's SVG illustrations. No dependencies."""
import os
from xml.sax.saxutils import escape

# One color per hardware unit, used consistently in every figure: (strong, light)
DRAM = ("#64748B", "#E2E8F0")
DMA = ("#EA8A0B", "#FEE9C7")
SPM = ("#0E9F6E", "#CFF3E3")
MXU = ("#7C3AED", "#E9DDFE")
VPU = ("#0284C7", "#D3EEFC")
RED = ("#DC2F45", "#FFE0E3")
GOLD = ("#B7860B", "#FBF0C9")
INK = "#1E293B"
SOFT = "#5B6B82"
LINE = "#CBD5E1"
PAPER = "#FFFDF8"

FONT = "'PingFang SC','Microsoft YaHei','Noto Sans SC','Noto Sans CJK SC','WenQuanYi Zen Hei',sans-serif"
MONO = "'SF Mono',Menlo,Consolas,'DejaVu Sans Mono',monospace"
STEPS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "steps")


class Fig:
    def __init__(self, width, height, title=None, subtitle=None):
        self.w, self.h = width, height
        self.items, self.markers = [], set()
        if title:
            self.text(32, 44, title, size=22, bold=True, anchor="start")
        if subtitle:
            self.text(32, 70, subtitle, size=14, color=SOFT, anchor="start")

    def raw(self, s):
        self.items.append(s)

    def rect(self, x, y, w, h, fill="white", stroke=None, r=8, sw=1.6, dash=None, shadow=False, opacity=1):
        extra = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        extra += f' stroke-dasharray="{dash}"' if dash else ""
        extra += ' filter="url(#shadow)"' if shadow else ""
        extra += f' opacity="{opacity}"' if opacity != 1 else ""
        self.raw(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"{extra}/>')

    def circle(self, x, y, r, fill="white", stroke=None, sw=1.6):
        extra = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.raw(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}"{extra}/>')

    def text(self, x, y, s, size=15, color=INK, anchor="middle", bold=False, mono=False):
        weight = ' font-weight="700"' if bold else ""
        fam = f' font-family="{MONO}"' if mono else ""
        self.raw(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}"'
                 f'{weight}{fam} xml:space="preserve">{escape(str(s))}</text>')

    def lines(self, x, y, rows, size=14, gap=21, **kw):
        for i, row in enumerate(rows):
            self.text(x, y + i * gap, row, size=size, **kw)

    def box(self, x, y, w, h, label, pal, size=15, sub=None, solid=False, bold=True, r=8, mono=False, shadow=False):
        strong, light = pal
        self.rect(x, y, w, h, strong if solid else light, strong, r=r, shadow=shadow)
        color = "white" if solid else INK
        cy = y + h / 2 + size * 0.36
        if sub:
            self.text(x + w / 2, cy - 9, label, size, color, bold=bold, mono=mono)
            self.text(x + w / 2, cy + 11, sub, 12, "white" if solid else SOFT)
        else:
            self.text(x + w / 2, cy, label, size, color, bold=bold, mono=mono)

    def arrow(self, points, color=SOFT, sw=2.2, dash=None, both=False):
        """points: [(x, y), ...]; drawn as a polyline ending in an arrow head."""
        mid = "m" + color.strip("#")
        self.markers.add((mid, color))
        d = " ".join(f"{'M' if i == 0 else 'L'}{x} {y}" for i, (x, y) in enumerate(points))
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        extra += f' marker-start="url(#{mid})"' if both else ""
        self.raw(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round"'
                 f'{extra} marker-end="url(#{mid})"/>')

    def line(self, x1, y1, x2, y2, color=LINE, sw=1.5, dash=None):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.raw(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{extra}/>')

    def badge(self, x, y, n, color=INK, r=13):
        self.circle(x, y, r, color)
        self.text(x, y + 5, n, 14, "white", bold=True)

    def save(self, name):
        markers = "".join(
            f'<marker id="{i}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" '
            f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{c}"/></marker>'
            for i, c in sorted(self.markers))
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
               f'height="{self.h}" font-family="{FONT}">\n<defs>{markers}<filter id="shadow" x="-10%" y="-10%" '
               f'width="120%" height="130%"><feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#334155" '
               f'flood-opacity="0.16"/></filter></defs>\n'
               f'<rect x="1" y="1" width="{self.w - 2}" height="{self.h - 2}" rx="16" fill="{PAPER}" stroke="{LINE}"/>\n'
               + "\n".join(self.items) + "\n</svg>\n")
        # "ch04_bn" belongs to the folder steps/ch04_*
        step = next(d for d in sorted(os.listdir(STEPS)) if d.startswith(name[:4]))
        out = os.path.join(STEPS, step, "images")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, name + ".svg"), "w", encoding="utf-8") as f:
            f.write(svg)
