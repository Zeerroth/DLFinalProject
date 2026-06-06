"""Figure helpers.  All functions save a PNG into ``figures/`` and return the
path.  Uses a non-interactive backend so scripts run headless."""
from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score
from sklearn.calibration import calibration_curve

from . import config as C

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 150, "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.3, "figure.autolayout": True,
})

_PALETTE = ["#2c3e50", "#e74c3c", "#27ae60", "#2980b9", "#8e44ad",
            "#f39c12", "#16a085", "#c0392b"]


def _save(fig, name: str) -> str:
    path = os.path.join(C.FIGURES, f"{name}.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_class_distribution(y, name="fig01_class_distribution") -> str:
    vals, counts = np.unique(y, return_counts=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["Non-default (0)", "Default (1)"], counts,
                  color=[_PALETTE[3], _PALETTE[1]])
    total = counts.sum()
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c, f"{c}\n({c/total:.1%})",
                ha="center", va="bottom")
    ax.set_ylabel("Number of clients")
    ax.set_title("Class distribution (default vs non-default)")
    ax.set_ylim(0, counts.max() * 1.15)
    return _save(fig, name)


def plot_default_rate_by_category(df, col, target, name, order=None,
                                   title=None, xlabel=None) -> str:
    g = df.groupby(col)[target].agg(["mean", "count"]).reset_index()
    if order is not None:
        g = g.set_index(col).reindex(order).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(g[col].astype(str), g["mean"], color=_PALETTE[0])
    base = df[target].mean()
    ax.axhline(base, color=_PALETTE[1], ls="--", label=f"overall = {base:.2%}")
    for b, m, n in zip(bars, g["mean"], g["count"]):
        ax.text(b.get_x() + b.get_width()/2, m, f"{m:.0%}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Default rate")
    ax.set_xlabel(xlabel or col)
    ax.set_title(title or f"Default rate by {col}")
    ax.legend()
    return _save(fig, name)


def plot_roc(curves: dict, name="fig04_roc_curves") -> str:
    """curves: {label: (y_true, proba)}"""
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, (label, (y, p)) in enumerate(curves.items()):
        fpr, tpr, _ = roc_curve(y, p)
        from sklearn.metrics import roc_auc_score
        ax.plot(fpr, tpr, color=_PALETTE[i % len(_PALETTE)],
                label=f"{label} (AUC={roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (test set)"); ax.legend(fontsize=8, loc="lower right")
    return _save(fig, name)


def plot_pr(curves: dict, baseline: float, name="fig05_pr_curves") -> str:
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, (label, (y, p)) in enumerate(curves.items()):
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, color=_PALETTE[i % len(_PALETTE)],
                label=f"{label} (AP={average_precision_score(y, p):.3f})")
    ax.axhline(baseline, color="k", ls="--", alpha=0.4, label=f"baseline = {baseline:.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves (test set)"); ax.legend(fontsize=8, loc="upper right")
    return _save(fig, name)


def plot_threshold_cost(sweeps: dict, selected: dict, name="fig06_threshold_cost") -> str:
    """sweeps: {label: DataFrame(threshold, expected_cost)}; selected: {label: thr}"""
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (label, sw) in enumerate(sweeps.items()):
        c = _PALETTE[i % len(_PALETTE)]
        ax.plot(sw["threshold"], sw["expected_cost"], color=c, label=label)
        if label in selected:
            t = selected[label]
            row = sw.iloc[(sw["threshold"] - t).abs().argmin()]
            ax.scatter([t], [row["expected_cost"]], color=c, zorder=5, s=40)
    ax.axvline(0.5, color="gray", ls=":", alpha=0.7, label="threshold = 0.5")
    ax.set_xlabel("Decision threshold"); ax.set_ylabel("Expected cost (C_FN:C_FP = 5:1)")
    ax.set_title("Expected cost vs threshold (validation)"); ax.legend(fontsize=8)
    return _save(fig, name)


def plot_cost_ratio_sensitivity(table, name="fig07_cost_ratio") -> str:
    """table: DataFrame with columns model, cost_ratio, expected_cost (test)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    models = list(dict.fromkeys(table["model"]))
    for i, m in enumerate(models):
        sub = table[table["model"] == m].sort_values("cost_ratio")
        ax.plot(sub["cost_ratio"], sub["expected_cost"], marker="o",
                color=_PALETTE[i % len(_PALETTE)], label=m)
    ax.set_xlabel("Cost ratio C_FN : C_FP"); ax.set_ylabel("Test expected cost")
    ax.set_title("Cost-ratio sensitivity of expected cost"); ax.legend(fontsize=8)
    ax.set_xticks(sorted(table["cost_ratio"].unique()))
    return _save(fig, name)


def plot_calibration(curves: dict, n_bins=10, name="fig08_calibration") -> str:
    fig, ax = plt.subplots(figsize=(6, 6))
    for i, (label, (y, p)) in enumerate(curves.items()):
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", color=_PALETTE[i % len(_PALETTE)], label=label)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="perfectly calibrated")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration curves (test set)"); ax.legend(fontsize=8, loc="upper left")
    return _save(fig, name)


def plot_feature_importance(names, values, title, name, top=20) -> str:
    order = np.argsort(np.abs(values))[::-1][:top]
    names = np.asarray(names)[order][::-1]
    values = np.asarray(values)[order][::-1]
    fig, ax = plt.subplots(figsize=(7, max(4, 0.32 * len(names))))
    colors = [_PALETTE[1] if v < 0 else _PALETTE[2] for v in values]
    ax.barh(range(len(names)), values, color=colors)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
    ax.set_title(title); ax.set_xlabel("importance / coefficient")
    return _save(fig, name)


def plot_confusion(cm, title, name, labels=("Non-default", "Default")) -> str:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=12)
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    return _save(fig, name)
