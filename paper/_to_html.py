"""Render paper/paper.md to a self-contained paper.html with figures inlined
as base64 (portable single file). Uses the `markdown` package."""
import base64, os, re, markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper", "paper.md")
OUT = os.path.join(ROOT, "paper", "paper.html")
FIGS = os.path.join(ROOT, "figures")

md = open(PAPER, encoding="utf-8").read()


def inline_img(m):
    alt, path = m.group(1), m.group(2)
    fname = os.path.basename(path)
    fpath = os.path.join(FIGS, fname)
    if os.path.exists(fpath):
        b64 = base64.b64encode(open(fpath, "rb").read()).decode()
        return f'![{alt}](data:image/png;base64,{b64})'
    return m.group(0)


md = re.sub(r'!\[([^\]]*)\]\((\.\./figures/[^)]+)\)', inline_img, md)
body = markdown.markdown(md, extensions=["tables", "fenced_code", "toc", "sane_lists"])

CSS = """
@page{margin:1.6cm}
body{font-family:Georgia,'Times New Roman',serif;max-width:850px;margin:1.5rem auto;padding:0 1.2rem;line-height:1.5;color:#1a1a1a}
h1{font-size:1.8rem;border-bottom:2px solid #2c3e50;padding-bottom:.3rem}
h2{font-size:1.3rem;margin-top:1.8rem;color:#2c3e50;border-bottom:1px solid #ddd;padding-bottom:.2rem;page-break-after:avoid}
table{border-collapse:collapse;margin:1rem 0;font-size:.8rem;font-family:Arial,sans-serif;page-break-inside:avoid}
th,td{border:1px solid #bbb;padding:3px 8px;text-align:right}
th{background:#2c3e50;color:#fff}td:first-child,th:first-child{text-align:left}
img{max-width:84%;display:block;margin:1rem auto;border:1px solid #eee;page-break-inside:avoid}
code{background:#f4f4f4;padding:1px 4px;border-radius:3px;font-size:.85em}
pre{background:#f4f4f4;padding:.7rem;border-radius:5px;overflow-x:auto;page-break-inside:avoid}
strong{color:#1a1a1a}
p{orphans:3;widows:3}
@media print{a{color:#1a1a1a;text-decoration:none}}
"""
html = f"<!doctype html><html><head><meta charset='utf-8'><title>Beyond Accuracy</title><style>{CSS}</style></head><body>{body}</body></html>"
open(OUT, "w", encoding="utf-8").write(html)
print("wrote", OUT, len(html), "chars")
