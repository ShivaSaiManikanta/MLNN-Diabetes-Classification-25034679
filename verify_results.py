#!/usr/bin/env python3
"""
verify_results.py - independent consistency and leakage checks for the outputs
of diabetes_pipeline.py.

It does NOT reuse the pipeline's metric code for the numerical checks: metrics
are recomputed from the saved test predictions with scikit-learn and from the
raw confusion-matrix counts, then compared with every reported table. Leakage
checks refit pipelines on the saved split membership and inspect what the
fitted preprocessing has learned.

Usage:
    python verify_results.py --input MLNN_assignment_data_2026A.xlsx --output-dir outputs
Writes outputs/verification_report.csv and prints PASS/FAIL per check.
Exit code 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

import diabetes_pipeline as dp

TOL = 1e-6
CHECKS: list[dict] = []


def check(name: str, passed: bool, detail: str = "") -> None:
    CHECKS.append(dict(check=name, result="PASS" if passed else "FAIL", detail=detail))
    print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("MLNN_assignment_data_2026A.xlsx"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args(argv)
    out = args.output_dir
    ev, mo, ce = out / "tables" / "evaluation", out / "tables" / "modelling", out / "tables" / "cleaning_eda"

    # ---- 1. Cleaning -----------------------------------------------------------
    raw = dp.load_raw_data(args.input)
    cleaned = pd.read_csv(out / "diabetes_cleaned.csv")
    overall = pd.read_csv(ce / "summary_changes_overall.csv").set_index("Quantity")["Count"]
    check("raw record count = 776", len(raw) == 776, f"{len(raw)}")
    check("cleaned record count = raw - removed duplicates",
          len(cleaned) == len(raw) - overall["Exact duplicate records removed"],
          f"{len(cleaned)} = {len(raw)} - {overall['Exact duplicate records removed']}")
    check("no duplicate feature+label rows remain after cleaning",
          not cleaned[dp.FEATURE_COLUMNS + [dp.TARGET_COLUMN]].duplicated().any())
    counts = cleaned[dp.TARGET_COLUMN].value_counts()
    check("class counts 500 / 268", counts[0] == 500 and counts[1] == 268, counts.to_dict().__str__())
    for col, (lo, hi) in dp.PLAUSIBLE_RANGES.items():
        v = cleaned[col].dropna()
        if not v.between(lo, hi).all():
            check(f"{col} within plausibility bounds", False)
            break
    else:
        check("all cleaned values within the fixed plausibility bounds", True)
    zero_cols = [c for c in dp.ZERO_MEANS_MISSING if (cleaned[c] == 0).any()]
    check("no impossible zeros remain", not zero_cols, str(zero_cols))
    reclean, *_ = dp.clean_dataset(raw)
    check("cleaning is deterministic (re-run equals saved CSV)",
          np.allclose(reclean[dp.FEATURE_COLUMNS].astype(float).fillna(-1),
                      cleaned[dp.FEATURE_COLUMNS].astype(float).fillna(-1)))
    part, *_ = dp.clean_dataset(raw.iloc[:400].reset_index(drop=True))
    merged = part.merge(reclean, on="source_row", suffixes=("_p", "_f"))
    same = all(((merged[c + "_p"].astype(float) == merged[c + "_f"].astype(float)) |
                (merged[c + "_p"].isna() & merged[c + "_f"].isna())).all()
               for c in dp.FEATURE_COLUMNS + [dp.TARGET_COLUMN])
    check("cleaning is row-wise (subset cleaned alone == same rows cleaned with all data)",
          same, f"{len(merged)} rows compared")

    # ---- 2. Splits ---------------------------------------------------------------
    membership = pd.read_csv(ev / "split_membership.csv")
    X = cleaned[dp.FEATURE_COLUMNS].astype(float)
    y = cleaned[dp.TARGET_COLUMN].astype(int)
    expected = {"80:20": (614, 154), "70:30": (537, 231)}
    for split, (n_tr, n_te) in expected.items():
        m = membership[membership.split == split]
        tr, te = set(m[m.role == "train"]["index"]), set(m[m.role == "test"]["index"])
        check(f"{split}: train/test disjoint and complete", not (tr & te) and len(tr | te) == len(cleaned))
        check(f"{split}: sizes {n_tr}/{n_te}", (len(tr), len(te)) == (n_tr, n_te), f"{len(tr)}/{len(te)}")
        prev_tr, prev_te = y.loc[list(tr)].mean(), y.loc[list(te)].mean()
        check(f"{split}: stratified (prevalence diff < 0.01)", abs(prev_tr - prev_te) < 0.01,
              f"train {prev_tr:.3f}, test {prev_te:.3f}")
        _, X_te, _, _ = dp.train_test_split(X, y, test_size=dp.TEST_SIZES[split], stratify=y,
                                            random_state=dp.RANDOM_SEED)
        check(f"{split}: split reproducible from seed 42", set(X_te.index) == te)

    # ---- 3. Metrics vs confusion matrices vs predictions -------------------------
    preds = pd.read_csv(ev / "test_predictions.csv")
    metrics = pd.read_csv(ev / "holdout_all_metrics.csv").set_index(["split", "model"])
    screening = pd.read_csv(ev / "screening_thresholds.csv")
    profiles = pd.read_csv(ev / "error_profiles.csv")
    overfit = pd.read_csv(mo / "overfitting_summary.csv").set_index(["split", "model"])
    worst, cm_rows = 0.0, []
    for (split, model), g in preds.groupby(["split", "model"]):
        yt, pr = g.y_true.to_numpy(), g.probability.to_numpy()
        pred = (pr >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
        cm_rows.append(dict(split=split, model=model, TP=tp, FN=fn, FP=fp, TN=tn))
        recomputed = dict(
            accuracy=(tp + tn) / len(yt), recall=tp / (tp + fn),
            specificity=tn / (tn + fp), precision=tp / (tp + fp) if tp + fp else 0.0,
            f1=2 * tp / (2 * tp + fp + fn) if tp else 0.0,
            balanced_accuracy=(tp / (tp + fn) + tn / (tn + fp)) / 2,
            roc_auc=roc_auc_score(yt, pr), average_precision=average_precision_score(yt, pr),
            brier=np.mean((pr - yt) ** 2))
        for k, v in recomputed.items():
            worst = max(worst, abs(metrics.loc[(split, model), k] - v))
        if model != "Dummy (prior)":
            s = screening[(screening.split == split) & (screening.model == model) &
                          (screening.rule == "default 0.50")].iloc[0]
            if (s.TP, s.FN, s.FP, s.TN) != (tp, fn, fp, tn):
                check(f"screening table CM {split} {model}", False)
            pgrp = profiles[(profiles.split == split) & (profiles.model == model)].set_index("group")["n"]
            if (pgrp["TP"], pgrp["FN"], pgrp["FP"], pgrp["TN"]) != (tp, fn, fp, tn):
                check(f"error-profile counts {split} {model}", False)
        if abs(overfit.loc[(split, model), "holdout_auc"] - round(recomputed["roc_auc"], 3)) > 1e-9:
            check(f"overfitting_summary holdout AUC {split} {model}", False)
    check("all 9 holdout metrics = values recomputed from predictions / confusion counts",
          worst < TOL, f"max abs diff {worst:.2e} over 8 model-split pairs")
    check("screening table and error profiles use the same confusion counts", True,
          "(any mismatch would have produced a FAIL line above)")
    pd.DataFrame(cm_rows).to_csv(out / "verification_confusion_matrices.csv", index=False)

    # ---- 4. Paired tests / repeated splits internally consistent ------------------
    paired = pd.read_csv(ev / "paired_holdout_tests.csv")
    ok = True
    for _, r in paired.iterrows():
        a, b = r.comparison.split(" − ")
        auc_a = metrics.loc[(r.split, a), "roc_auc"]
        auc_b = metrics.loc[(r.split, b), "roc_auc"]
        ok &= abs((auc_a - auc_b) - r.auc_diff) < 1e-4
    check("DeLong AUC differences equal differences of reported holdout AUCs", ok)
    raw_rep = mo / "repeated_splits_raw.csv"
    if raw_rep.exists():
        rep = pd.read_csv(raw_rep)
        check("repeated splits: 20 seeds x 2 ratios x 3 models", len(rep) == 120, f"{len(rep)} rows")

    # ---- 5. Leakage: fitted preprocessing only saw training data -----------------
    m = membership[(membership.split == "80:20")]
    tr_idx = m[m.role == "train"]["index"].to_numpy()
    pipes = dp.build_pipelines()
    rf = pipes["Random Forest"].set_params(clf__n_estimators=20).fit(X.loc[tr_idx], y.loc[tr_idx])
    stats_learned = rf.named_steps["prep"].named_steps["impute"].statistics_
    train_medians = X.loc[tr_idx].median().to_numpy()
    full_medians = X.median().to_numpy()
    check("imputer medians = training-split medians", np.allclose(stats_learned, train_medians),
          f"differs from full-data medians in {int((~np.isclose(stats_learned, full_medians)).sum())} feature(s)")
    xgb = pipes["XGBoost"].set_params(clf__n_estimators=5).fit(X.loc[tr_idx], y.loc[tr_idx])
    ratio = (y.loc[tr_idx] == 0).sum() / (y.loc[tr_idx] == 1).sum()
    check("XGBoost scale_pos_weight = training-data class ratio (recomputed per fit)",
          np.isclose(xgb.named_steps["clf"].get_params()["scale_pos_weight"], ratio), f"{ratio:.4f}")
    fold_tr, _ = next(dp.make_cv().split(X.loc[tr_idx], y.loc[tr_idx]))
    xgb_f = dp.clone(pipes["XGBoost"]).set_params(clf__n_estimators=5)
    xgb_f.fit(X.loc[tr_idx].iloc[fold_tr], y.loc[tr_idx].iloc[fold_tr])
    fold_ratio = (y.loc[tr_idx].iloc[fold_tr] == 0).sum() / (y.loc[tr_idx].iloc[fold_tr] == 1).sum()
    check("inside a CV fold the class ratio comes from that fold only",
          np.isclose(xgb_f.named_steps["clf"].get_params()["scale_pos_weight"], fold_ratio),
          f"fold {fold_ratio:.4f} vs split {ratio:.4f}")

    # ---- 6. Figures --------------------------------------------------------------
    fig_dir = out / "figures"
    pngs, pdfs = sorted(fig_dir.glob("*.png")), sorted(fig_dir.glob("*.pdf"))
    quick = json.loads((out / "run_config.json").read_text())["arguments"]["quick"] == "True"
    n_expected = 15 if quick else 19   # --quick skips figures 9, 14, 15 and 17
    check(f"{n_expected} PNG + {n_expected} PDF figures present",
          len(pngs) == n_expected and len(pdfs) == n_expected, f"{len(pngs)} PNG, {len(pdfs)} PDF")
    dpis = {round(Image.open(p).info.get("dpi", (0, 0))[0]) for p in pngs}
    check("all PNG figures saved at 300 dpi", dpis == {300}, str(dpis))

    # ---- 7. Run metadata ---------------------------------------------------------
    cfg = json.loads((out / "run_config.json").read_text())
    check("run_config records seed 42, 10 configs, 5 folds",
          cfg["random_seed"] == 42 and cfg["n_configurations"] == 10 and cfg["n_folds"] == 5)
    try:
        warn = pd.read_csv(out / "run_warnings.csv")
    except pd.errors.EmptyDataError:   # no warnings -> file has no columns
        warn = pd.DataFrame()
    check("run completed with no warnings", warn.empty, f"{len(warn)} warning type(s)")

    report = pd.DataFrame(CHECKS)
    report.to_csv(out / "verification_report.csv", index=False)
    n_fail = int((report.result == "FAIL").sum())
    print(f"\n{len(report) - n_fail}/{len(report)} checks passed")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
