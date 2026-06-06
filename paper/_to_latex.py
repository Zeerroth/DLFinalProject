"""paper/paper.md -> paper/paper.tex (standalone, Overleaf-ready) via pandoc.

- Title/abstract/author taken into LaTeX metadata (proper \\maketitle + abstract).
- "## N. Title" -> auto-numbered \\section{Title} (manual numbers stripped).
- Markdown tables -> booktabs/longtable; images -> \\includegraphics.
- \\graphicspath added so it compiles from paper/ (../figures) or project root (figures).
"""
import os, re, pypandoc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_MD = os.path.join(ROOT, "paper", "paper.md")
OUT_TEX = os.path.join(ROOT, "paper", "paper.tex")

text = open(PAPER_MD, encoding="utf-8").read()

# --- title ---
title = re.search(r"^# (.+)$", text, re.M).group(1).strip()

# --- abstract (between '## Abstract' and the next '---') ---
abstract = re.search(r"## Abstract\s*(.+?)\n---\n", text, re.S).group(1).strip()
abstract_yaml = "\n".join("  " + ln for ln in abstract.splitlines())

# --- body from first numbered section onward ---
body = text[text.index("## 1. Introduction"):]
# strip "N. " from headings so LaTeX auto-numbers
body = re.sub(r"^(#{2,3})\s+\d+\.\s+", r"\1 ", body, flags=re.M)

front = (
    "---\n"
    f'title: "{title}"\n'
    'author: "[İsim 1], [İsim 2], [İsim 3], [İsim 4]"\n'
    'date: "Haziran 2026"\n'
    "abstract: |\n"
    f"{abstract_yaml}\n"
    "---\n\n"
)
combined = front + body

tex = pypandoc.convert_text(
    combined, "latex", format="markdown",
    extra_args=[
        "--standalone",
        "--shift-heading-level-by=-1",   # ## -> \section (title is metadata)
        "-V", "documentclass=article",
        "-V", "fontsize=11pt",
        "-V", "geometry:margin=1in",
        "-V", "colorlinks=true",
        "-V", "linkcolor=MidnightBlue",
        "-V", "urlcolor=MidnightBlue",
        "--highlight-style=tango",
    ],
)

# sanitise math/punctuation Unicode that breaks pdfLaTeX (letters kept; use XeLaTeX for those)
tex = (tex.replace("−", "-")        # MINUS SIGN -> hyphen
          .replace("·", "$\\cdot$")  # MIDDLE DOT -> \cdot  (cost formula)
          .replace("–", "--"))       # EN DASH -> --

# images compile from paper/ (../figures) or root (figures)
tex = tex.replace("\\begin{document}",
                  "\\graphicspath{{../figures/}{figures/}{./}}\n\\begin{document}")

open(OUT_TEX, "w", encoding="utf-8").write(tex)
print("yazıldı:", OUT_TEX, "|", len(tex), "karakter")
print("pandoc:", pypandoc.get_pandoc_version())
# hızlı yapısal kontrol
for marker in ["\\documentclass", "\\begin{document}", "\\maketitle", "\\begin{abstract}",
               "\\section{Introduction}", "includegraphics", "longtable", "\\end{document}"]:
    print(f"  {marker:28s} ->", "VAR" if marker in tex else "YOK", "(" + str(tex.count(marker)) + ")")
