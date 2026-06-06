import re, collections, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
t = open(os.path.join(ROOT, "paper", "paper.tex"), encoding="utf-8").read()

begins = collections.Counter(re.findall(r"\\begin\{([^}]+)\}", t))
ends = collections.Counter(re.findall(r"\\end\{([^}]+)\}", t))
envs = sorted(set(begins) | set(ends))
print("=== environment dengesi ===")
bad = 0
for e in envs:
    b, en = begins[e], ends[e]
    flag = "OK" if b == en else "!!! DENGESIZ"
    if b != en:
        bad += 1
    print(f"  {e:16s} begin={b} end={en}  {flag}")

# brace balance
op, cl = t.count("{"), t.count("}")
print(f"\nsusluy parantez: {{ = {op}  }} = {cl}  {'OK' if op == cl else 'FARK=' + str(op-cl)}")
print("\\documentclass:", t.count("\\documentclass"))
print("\\begin{document}/\\end{document}:", t.count("\\begin{document}"), t.count("\\end{document}"))
print("\\maketitle:", t.count("\\maketitle"), "| abstract:", t.count("\\begin{abstract}"))
print("\\section:", len(re.findall(r"\\section\{", t)), "| includegraphics:", t.count("includegraphics"))
print("\nSONUC:", "TUM ORTAMLAR DENGELI ✔" if bad == 0 else f"{bad} dengesiz ortam !!!")
