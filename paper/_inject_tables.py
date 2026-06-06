"""Finalize paper.md: fix two prose leaks, embed confusion-matrix figures, and
inject the real result tables (read from results/tables/*.md) at anchor points.
Idempotent-ish: run once on the freshly assembled paper.md."""
import os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper", "paper.md")
TABLES = os.path.join(ROOT, "results", "tables")


def table_md(name: str) -> str:
    """Return the markdown table body (drop the leading '# name' heading line)."""
    with open(os.path.join(TABLES, f"{name}.md"), encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    body = [l for l in lines if not l.startswith("# ")]
    return "\n".join(body).strip()


def block(caption: str, name: str) -> str:
    return f"\n\n**{caption}**\n\n{table_md(name)}\n"


with open(PAPER, encoding="utf-8") as fh:
    txt = fh.read()

# ---- 1. prose fixes (remove code-variable leakage) ----
txt = txt.replace(
    "depends on the evaluation lens, and that `ranking_changes_across_lenses` is true on this dataset.",
    "depends on the evaluation lens: the model ranking genuinely changes as the evaluation criterion changes.")
txt = txt.replace(
    "Practical evaluation lenses therefore change the conclusions, and `ranking_changes_across_lenses` is confirmed true.",
    "Practical evaluation lenses therefore change the conclusions: the model ranking genuinely shifts as the criterion changes.")

# ---- 2. confusion matrices: rephrase + embed ----
txt = txt.replace(
    "The confusion matrices in Figures fig_cm_majority and fig_cm_logreg make this visible:",
    "The confusion matrices for these two models (below) make this visible:")
anchor_cm = "whereas base Logistic Regression recovers 0.6259 recall at the cost of more false alarms."
cm_imgs = ("\n\n![Confusion matrix: Majority baseline (threshold 0.5)](../figures/fig_cm_majority.png)\n"
           "\n![Confusion matrix: Logistic Regression (threshold 0.5)](../figures/fig_cm_logreg.png)\n")
txt = txt.replace(anchor_cm, anchor_cm + cm_imgs, 1)

# ---- 3. inject result tables after exact anchor lines ----
INJECT = [
    ("![Figure 1: Class distribution](../figures/fig01_class_distribution.png)",
     [("Table 1. Dataset and split summary.", "table01_split_summary"),
      ("Table 2. Feature groups.", "table02_feature_groups")]),
    ("The resulting comparison and the relative importance of the engineered features are reported later in the results and interpretability sections.",
     [("Table 3. Engineered feature definitions.", "table03_engineered_definitions")]),
    ("**Table 5 — Standard model comparison (test set, threshold 0.5).**",
     [("Table 5. Standard model comparison (base feature set, test).", "table05_standard_comparison")]),
    ("The MLP neither benefits nor is meaningfully harmed.",
     [("Table 4. Base vs. base+engineered features (test).", "table04_base_vs_engineered")]),
    ("![Figure 7. Expected cost by model across cost ratios 2:1, 5:1, 10:1.](../figures/fig07_cost_ratio.png)",
     [("Table 7. Cost-ratio sensitivity (validation-selected threshold, test).", "table07_cost_sensitivity")]),
    ("Table 9 aggregates the resulting evidence.",
     [("Table 9. Interpretability summary.", "table09_interpretability_summary")]),
    ("TabNet is therefore retained as a documented extension, not as a recommended model.",
     [("Table 10. Extension results: TabNet vs. core models (test).", "table10_extension_results")]),
]

for anchor, tables in INJECT:
    assert anchor in txt, f"ANCHOR NOT FOUND: {anchor[:60]!r}"
    insertion = "".join(block(cap, name) for cap, name in tables)
    txt = txt.replace(anchor, anchor + insertion, 1)

with open(PAPER, "w", encoding="utf-8") as fh:
    fh.write(txt)
print("paper.md finalized:", len(txt), "chars")
print("tables embedded:", sum(len(t) for _, t in INJECT) + 2, "(incl. Tables 6 & 8 already inline)")
