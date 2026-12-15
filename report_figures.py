#!/usr/bin/env python3
"""
report_figures.py - compact, report-sized figures (6.3 in wide, 300 dpi) drawn
only from the verified outputs of diabetes_pipeline.py. No model is refitted.

Usage:  python report_figures.py --output-dir outputs
Writes outputs/report_figures/report_fig{1,2,3}.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

FEATURES = ["pregnancies", "glucose", "blood_pressure", "skin_thickness", "insulin",
            "bmi", "diabetes_pedigree", "age"]
LABELS = {"pregnancies": "Pregnancies", "glucose": "Glucose", "blood_pressure": "Blood pressure",
          "skin_thickness": "Skin thickness", "insulin": "Insulin", "bmi": "BMI",
          "diabetes_pedigree": "Pedigree", "age": "Age"}
MODEL_COLORS = {"Logistic regression": "#00b894", "Random Forest": "#257de0", "XGBoost": "#f47230"}
TRAIN, VAL = "#257de0", "#f47230"


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif",
                                               "DejaVu Serif"],
        "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def fig1_missingness(out: Path, dest: Path) -> None:
    cleaned = pd.read_csv(out / "diabetes_cleaned.csv")
    log = pd.read_csv(out / "tables" / "cleaning_eda" / "change_log_cells.csv")
    log = log[log.new_value.isna() & log.column.isin(FEATURES)]
    explicit = log[log.issue.str.startswith("missing token") | (log.issue == "blank cell")]
    recoded = log.drop(explicit.index)
    n_raw = 776
    exp_pct = explicit.groupby("column").size().reindex(FEATURES, fill_value=0) / n_raw * 100
    rec_pct = recoded.groupby("column").size().reindex(FEATURES, fill_value=0) / n_raw * 100
    order = (exp_pct + rec_pct).sort_values().index

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.5), gridspec_kw=dict(width_ratios=[1.05, 1]))
    y = np.arange(len(order))
    a.barh(y, exp_pct[order], color="#1757ac", height=0.7, label="Explicitly missing")
    a.barh(y, rec_pct[order], left=exp_pct[order], color="#84b9f3", height=0.7,
           edgecolor="white", linewidth=0.8, label="Impossible value recoded")
    for yy, c in zip(y, order):
        a.text(exp_pct[c] + rec_pct[c] + 0.8, yy, f"{exp_pct[c] + rec_pct[c]:.1f}%",
               va="center", fontsize=7.5)
    a.set_yticks(y, [LABELS[c] for c in order])
    a.set_xlim(0, 66)
    a.set_xlabel("Missing (% of 776 raw records)")
    a.set_title("(a) Missing values by origin")
    a.grid(axis="y", visible=False)
    a.legend(loc="lower right")

    miss = cleaned[FEATURES].isna()
    cols = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
    mat = np.array([[100 * (miss[c] & miss[r]).sum() / miss[r].sum() for c in cols] for r in cols])
    im = b.imshow(mat, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(cols)):
        for j in range(len(cols)):
            b.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=7.5,
                   color="white" if mat[i, j] > 60 else "#191919")
    b.set_xticks(range(len(cols)), [LABELS[c] for c in cols], rotation=35, ha="right")
    b.set_yticks(range(len(cols)), [LABELS[c] for c in cols])
    b.grid(False)
    b.set_title("(b) % of row-missing that also lack column")
    fig.colorbar(im, ax=b, fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig(dest / "report_fig1.png", facecolor="white")
    plt.close(fig)


def fig2_convergence(out: Path, dest: Path) -> None:
    ev = out / "tables" / "evaluation"
    rf, xgb = pd.read_csv(ev / "convergence_rf.csv"), pd.read_csv(ev / "convergence_xgb.csv")
    tuned = {("rf", "80:20"): 513, ("rf", "70:30"): 208, ("xgb", "80:20"): 121, ("xgb", "70:30"): 108}
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4))
    for ax, frame, x, key, title, xlabel in (
            (axes[0], rf, "n_trees", "rf", "(a) Random Forest", "Number of trees (log scale)"),
            (axes[1], xgb, "iteration", "xgb", "(b) XGBoost", "Boosting iteration")):
        for split, ls in (("80:20", "-"), ("70:30", "--")):
            g = frame[frame.split == split].groupby(x)
            ax.plot(g.train_auc.mean().index, g.train_auc.mean(), color=TRAIN, ls=ls, lw=1.4,
                    label=f"Training folds {split}")
            ax.plot(g.val_auc.mean().index, g.val_auc.mean(), color=VAL, ls=ls, lw=1.4,
                    label=f"Validation folds {split}")
            ax.axvline(tuned[(key, split)], color="#666666", ls=ls, lw=0.8)
        if x == "n_trees":
            ax.set_xscale("log")
        ax.set_ylim(0.78, 0.96)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean ROC-AUC (5-fold CV)")
        ax.set_title(title)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(dest / "report_fig2.png", facecolor="white")
    plt.close(fig)


def fig3_roc_pr(out: Path, dest: Path) -> None:
    preds = pd.read_csv(out / "tables" / "evaluation" / "test_predictions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6))
    sub = preds[preds.split == "70:30"]
    for model, color in MODEL_COLORS.items():
        g = sub[sub.model == model]
        fpr, tpr, _ = roc_curve(g.y_true, g.probability)
        prec, rec, _ = precision_recall_curve(g.y_true, g.probability)
        axes[0].plot(fpr, tpr, color=color, lw=1.4,
                     label=f"{model} ({roc_auc_score(g.y_true, g.probability):.3f})")
        axes[1].plot(rec, prec, color=color, lw=1.4,
                     label=f"{model} ({average_precision_score(g.y_true, g.probability):.3f})")
    prevalence = sub[sub.model == "XGBoost"].y_true.mean()
    axes[0].plot([0, 1], [0, 1], color="#9c9c9c", ls="--", lw=0.8, label="Chance (0.500)")
    axes[1].axhline(prevalence, color="#9c9c9c", ls="--", lw=0.8, label=f"Prevalence ({prevalence:.3f})")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="(a) ROC, 70:30 holdout (n = 231)")
    axes[1].set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02), title="(b) Precision–recall, 70:30 holdout")
    axes[0].legend(loc="lower right", title="ROC-AUC", title_fontsize=7.5)
    axes[1].legend(loc="lower left", title="AP", title_fontsize=7.5, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    fig.tight_layout()
    fig.savefig(dest / "report_fig3.png", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    out = parser.parse_args().output_dir
    dest = out / "report_figures"
    dest.mkdir(parents=True, exist_ok=True)
    style()
    fig1_missingness(out, dest)
    fig2_convergence(out, dest)
    fig3_roc_pr(out, dest)
    print(f"Report figures written to {dest}")


if __name__ == "__main__":
    main()
