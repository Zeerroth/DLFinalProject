"""paper.tex + figures/ -> paper_latex.zip (Overleaf'e tek dosya yukle)."""
import os, glob, zipfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tex = os.path.join(ROOT, "paper", "paper.tex")
figs = sorted(glob.glob(os.path.join(ROOT, "figures", "*.png")))
zp = os.path.join(ROOT, "paper", "paper_latex.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(tex, "paper.tex")
    for f in figs:
        z.write(f, "figures/" + os.path.basename(f))
print("zip:", zp)
print("boyut KB:", round(os.path.getsize(zp) / 1024, 1))
print("icerik:", 1 + len(figs), "dosya (paper.tex + %d figur)" % len(figs))
