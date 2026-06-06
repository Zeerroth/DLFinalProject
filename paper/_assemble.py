"""Assemble paper/paper.md from the drafted sections + frontmatter + references."""
import json, os, sys

PAPER = os.path.dirname(os.path.abspath(__file__))
WF_OUT = sys.argv[1] if len(sys.argv) > 1 else None

with open(WF_OUT, encoding="utf-8") as fh:
    raw = fh.read()
# the file is a JSON object whose "result" field is the sections array
obj = json.loads(raw)
sections = obj["result"] if isinstance(obj, dict) else obj
sections = sorted(sections, key=lambda s: s["id"])
print("sections:", [(s["id"], s["title"]) for s in sections])

with open(os.path.join(PAPER, "_frontmatter.md"), encoding="utf-8") as fh:
    front = fh.read().strip()
with open(os.path.join(PAPER, "_references.md"), encoding="utf-8") as fh:
    refs = fh.read().strip()

parts = [front, "\n---\n"]
for s in sections:
    parts.append(s["markdown"].strip())
    parts.append("")          # blank line between sections
parts.append("\n---\n")
parts.append(refs)

out = "\n\n".join(parts) + "\n"
with open(os.path.join(PAPER, "paper.md"), "w", encoding="utf-8") as fh:
    fh.write(out)
print("wrote paper.md:", len(out), "chars;", len(sections), "sections")
