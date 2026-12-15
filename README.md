# MLNN 2026A – Diabetes classification: reproducible pipeline

A single script, `diabetes_pipeline.py`, reproduces the full analysis from the
**original Excel file**:

1. Data-quality audit and rule-based cleaning, with a numerical change summary.
2. Exploratory analysis: class balance, distributions, missingness, correlations.
3. Training of Random Forest and XGBoost, tuned by randomised search on
   stratified 80:20 and 70:30 splits, plus two baselines.
4. Holdout evaluation, statistical comparison, convergence and overfitting
   diagnostics, error and missing-data analysis.
5. All 19 figures and every result table.

`verify_results.py` independently re-checks the outputs: metrics against
predictions and confusion matrices, split integrity, leakage and figure
properties.

---

## 1. Installation

Tested with **Python 3.13.18** on Linux x86_64. Any Python ≥ 3.10 should work
with the pinned packages, but only 3.13.18 has been tested.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions of the verified run: numpy 2.5.3,
pandas 3.0.5, scipy 1.18.1, matplotlib 3.11.2, openpyxl 3.1.5, scikit-learn
1.9.1, xgboost 3.4.1 and joblib 1.6.0. These pins were installed successfully
in a fresh virtual environment.

## 2. Running

Put `MLNN_assignment_data_2026A.xlsx` next to the scripts, then run:

| Command | What it does | Measured runtime* |
|---|---|---|
| `python diabetes_pipeline.py --input MLNN_assignment_data_2026A.xlsx --output-dir outputs` | Full analysis (default) | **162–193 s** |
| `python diabetes_pipeline.py --input ... --output-dir outputs_quick --quick` | Smoke test. Skips validation curves, the 20-seed re-splits, convergence curves and the imputation comparison (figures 9, 14, 15, 17) | **61–74 s** |
| `python diabetes_pipeline.py --input ... --output-dir outputs_retuned --retune-repeated-splits` | Full analysis, but repeats the hyperparameter search on each of the 40 re-splits (unbiased variant, see §6) | **725 s** |
| `python verify_results.py --input MLNN_assignment_data_2026A.xlsx --output-dir outputs` | Consistency and leakage checks; exits with code 1 if any check fails | ~20 s |
| `python report_figures.py --output-dir outputs` | Compact report figures (6.3 in wide, 300 dpi) drawn only from saved, verified outputs; nothing is refitted | ~5 s |
| `python format_submission.py export.docx submission.docx` | Reformats a Claude Docs export to A4, Times New Roman 12 pt body (tables and captions 10 pt) | ~1 s |

\*Measured on a 2-core cloud VM without a GPU.

Optional arguments:
- `--sheet NAME_OR_INDEX` picks the sheet (default: the first).
- `python diabetes_pipeline.py -h` lists all options.

The script stops with a clear error message, without a traceback, when the
file is missing, unreadable, or lacks the expected columns.

## 3. Experimental settings

| Setting | Value |
|---|---|
| Random seed | 42, used for splits, CV shuffling, search sampling, models, bootstrap and permutation |
| Splits | Stratified 80:20 (614 train / 154 test) and 70:30 (537 / 231) |
| Baselines | `DummyClassifier(strategy="prior")`; untuned class-weighted logistic regression |
| Tuned models | Random Forest; XGBoost (`hist` tree method) |
| Search | `RandomizedSearchCV`, **10 configurations** per model per split; the same 10 configurations for both splits (checked) |
| Cross-validation | Stratified 5-fold, shuffled with seed 42, training split only |
| Refit / optimisation metric | ROC-AUC. Also recorded: AP, balanced accuracy, F1, recall, precision, Brier |
| Class imbalance (1.87:1) | RF `class_weight` ∈ {balanced, balanced_subsample}; XGBoost `scale_pos_weight` = n_neg / n_pos, recomputed on every fit |
| Preprocessing (in Pipeline) | Median imputation plus missing-value indicator columns; standard scaling for logistic regression only |
| RF search space | n_estimators 150–600; max_depth {3, 4, 5, 6, 8, 10, 12, None}; min_samples_leaf 1–20; max_features {sqrt, 0.33, 0.5, 0.7} |
| XGBoost search space | n_estimators 100–600; learning_rate 0.01–0.2 (log scale); max_depth 2–6; min_child_weight 1–10; subsample 0.6–1.0; colsample_bytree 0.5–1.0; reg_lambda 0.1–20 (log scale); gamma 0–1 |
| Decision threshold | 0.5; plus a screening threshold chosen on training out-of-fold predictions so that training sensitivity is ≥ 0.85 |
| Holdout uncertainty | 1,000 stratified bootstrap resamples (95% percentile CIs); 2,000 for paired differences |
| Model comparison | DeLong (paired ROC-AUC), exact McNemar, paired bootstrap; Nadeau–Bengio corrected t-test over 20 re-splits per ratio |
| Convergence | RF: 1–1,000 trees; XGBoost: 1–1,000 boosting rounds; 5-fold CV on training data only |

Every chosen setting is written to `outputs/run_config.json`, together with
the package versions, the runtime and the number of warnings.

## 4. Outputs

```
outputs/
├── diabetes_cleaned.csv            cleaned data (768 rows, NaN = missing; source_row = Excel row)
├── run_config.json                 settings, package versions, runtime
├── run_warnings.csv                every Python warning raised during the run (empty if none)
├── verification_report.csv         written by verify_results.py
├── verification_confusion_matrices.csv
├── figures/                        19 figures, each as 300-dpi PNG and vector PDF
└── tables/
    ├── cleaning_eda/               stage 1
    ├── modelling/                  stage 2
    └── evaluation/                 stage 3
```

**Figures**

| # | File | Content |
|---|---|---|
| 1 | fig1_class_distribution | Raw label spellings and the class each maps to; final class balance |
| 2 | fig2_missingness | % missing per feature (explicit vs recoded); record-level missingness map |
| 3 | fig3_missingness_structure | Co-missingness matrix; missingness by class with χ² / Fisher p-values |
| 4 | fig4_feature_distributions | Histogram and KDE of each feature by class |
| 5 | fig5_boxplots_by_class | Box plots, Mann–Whitney p-values, rank-biserial effect sizes |
| 6 | fig6_correlations | Spearman matrix; correlation with outcome (95% CI) |
| 7 | fig7_key_relationships | Glucose–insulin, BMI–skin thickness, age–pregnancies |
| 8 | fig8_search_train_vs_cv | Training vs CV ROC-AUC for every configuration searched |
| 9 | fig9_validation_curves | ROC-AUC vs max_depth / min_samples_leaf (RF) and max_depth / n_estimators (XGBoost) |
| 10 | fig10_holdout_roc_pr | ROC and precision–recall curves on each holdout set |
| 11 | fig11_holdout_metric_comparison | Threshold metrics with bootstrap CIs |
| 12 | fig12_confusion_matrices | Holdout confusion matrices (counts and row %) |
| 13 | fig13_permutation_importance_{80_20,70_30} | Permutation importance on the holdout sets |
| 14 | fig14_split_ratio_sensitivity | 20 re-splits per ratio, tuned models refitted |
| 15 | fig15_convergence | RF ROC-AUC / log-loss vs number of trees; XGBoost vs boosting iteration |
| 16 | fig16_all_metrics_holdout | All seven requested metrics with CIs, including the Dummy |
| 17 | fig17_repeated_split_differences | Paired per-split model differences |
| 18 | fig18_probability_distributions | Predicted probabilities by true class; 0.5 and screening thresholds |

**Key tables**

- `cleaning_eda/`
  - `summary_changes_overall.csv`: the overall cleaning summary.
  - `summary_changes_by_column.csv`: changes by column and issue type.
  - `change_log_cells.csv`: every edited cell, with its Excel row.
  - `change_log_rows.csv`: duplicate handling.
  - Also: descriptive statistics, missingness tests and correlations.
- `modelling/`
  - `selected_hyperparameters.csv/json`: the chosen settings.
  - `cv_scores.csv`: CV mean ± SD for all metrics.
  - `holdout_results.csv`: holdout metrics with CIs.
  - `overfitting_summary.csv`: training vs CV vs holdout AUC.
  - `search_*.csv`: all 10 searched configurations.
  - `validation_curves.csv` and `repeated_splits_raw.csv`.
- `evaluation/`
  - `holdout_all_metrics.csv`: the main results table.
  - `paired_holdout_tests.csv`: DeLong, McNemar and paired bootstrap tests.
  - `repeated_split_tests.csv`: corrected t-tests between models and ratios.
  - `convergence_summary.csv`, plus the full `convergence_rf.csv` and `convergence_xgb.csv`.
  - `screening_thresholds.csv`.
  - `error_profiles.csv` and `error_overlap.csv`.
  - `missing_subgroup_performance.csv` and `imputation_sensitivity_cv.csv`.
  - `permutation_importance.csv`.
  - `test_predictions.csv`: every model's test probability, so any metric or figure can be re-derived.
  - `split_membership.csv`.

## 5. Verification status

### Executed and verified
These results come from the final code, run end-to-end on the original file.

**`verify_results.py`: 27/27 checks passed on the default run and on the `--retune-repeated-splits` run:**
- 776 raw → 768 cleaned records; no duplicates remain; 500 / 268 classes.
- Every value lies within the fixed plausibility bounds, and no impossible zeros remain.
- Cleaning is deterministic and row-wise: rows cleaned on their own give the same values as when cleaned with the full sheet.
- Splits are disjoint, complete, stratified and reproducible from seed 42.
- All 9 holdout metrics for all 8 model–split pairs, recomputed from `test_predictions.csv` and the raw confusion counts, match `holdout_all_metrics.csv` (maximum difference 1.1 × 10⁻⁸, from CSV rounding).
- The screening table, error profiles and DeLong differences agree with the same confusion counts and AUCs.
- The fitted imputer's medians equal the training-split medians, not the full-data medians (2 of 8 features differ).
- XGBoost's class weight equals the training ratio, and inside a CV fold it equals that fold's ratio (1.8713 vs 1.8692 for the whole split).
- 19 PNG and 19 PDF figures exist, all at 300 dpi.
- The run raised **no Python warnings**.

**Other checks run during the review:**
- *Determinism:* stages 2 and 3 were run separately and then as the consolidated pipeline. Holdout metrics, CIs, paired tests, repeated-split tests, convergence summaries and permutation importance were identical across runs, apart from the intended effect of correction C1 below.
- *Fast bootstrap metrics:* the NumPy bootstrap metrics match scikit-learn to 4.4 × 10⁻¹⁶ on 200 random datasets with tied scores (self-check at every start-up). They reproduced the earlier bootstrap CIs exactly.
- *Algorithm checks:* averaging the first *k* trees of a 1,000-tree forest exactly equals a k-tree forest with the same seed, which justifies the convergence method. The DeLong AUC difference equals the difference of the sklearn AUCs.
- *Figures:* fig12's confusion-matrix counts were checked by eye against the independently computed counts in `verification_confusion_matrices.csv`; all 6 panels match. fig18's FN/FP counts in the titles also match. fig10 legends and fig16 values come from the same arrays saved in `test_predictions.csv`.
- *Requirements:* the pinned versions installed cleanly in a new virtual environment. A `--quick` run there passed 26/26 checks, and its holdout table was identical to the main run's.
- *Retuned re-splits:* `--retune-repeated-splits` (§6, W1) was run on the final code; its results are summarised in the section "Retuned re-splits" below.

### Not tested
- Other operating systems (Windows, macOS), Python versions other than 3.13.18, and package versions other than the pins. Different scikit-learn or XGBoost versions may change results slightly through changed defaults or random-number streams.
- Spreadsheets with a different layout. The loader finds the header row by looking for a `BMI` column and requires all nine original column names.
- Running with more than 2 CPU cores. Results should be identical, because all models use fixed seeds and the CV parallelism is deterministic, but this was not tested.

## 6. Review findings, corrections and remaining limitations

### Corrections made in the final review
| ID | Issue found | Fix | Effect on results |
|---|---|---|---|
| C1 | **Minor leakage inside CV.** XGBoost's `scale_pos_weight` was computed once from the whole training split and reused in every CV fold, so each fold's weight depended slightly on its validation fold's labels. | `BalancedXGBClassifier` recomputes the ratio on every `fit`. | Holdout results unchanged, because the final model is fitted on the whole training split either way. XGBoost CV scores changed by ≤ 0.003; for example, 80:20 AP went from 0.744 ± 0.041 to 0.741 ± 0.043 and balanced accuracy from 0.760 to 0.762. Selected hyperparameters unchanged. |
| C2 | Tuning ran twice (the stage-3 script repeated stage 2), and the three scripts depended on each other through imports. | Merged into one script; every model is tuned once and reused. | Runtime fell from ~8.5 min to under 3.5 min. |
| C3 | Bootstrap loops called scikit-learn metrics 24,000+ times (~3 min). | Exact NumPy version, checked against scikit-learn at start-up. | Identical CIs. |
| C4 | Stage 3 silenced all `UserWarning`s globally. | Warnings are now recorded in `run_warnings.csv`. | 0 warnings in the final run. |
| C5 | `--sheet 0` was read as the sheet name "0". | Numeric strings are converted to an index. | — |
| C6 | Test-set size in a figure title and the corrected t-test used 230 instead of 231 for the 70:30 split (rounding). | Uses scikit-learn's rounding up. | Corrected p-values changed by ≤ 0.001. |
| C7 | Screening threshold saved as an unrounded float32 (e.g. 0.41999998688697815). | Rounded to 3 decimals. | Cosmetic only. |

### Retuned re-splits (W1 resolved)
Earlier stages refitted the seed-42 hyperparameters on 20 other re-splits, so
the tuning had seen part of each new test set (W1). The final code was run with
`--retune-repeated-splits`, which repeats the full 10-configuration search on
every one of the 40 re-splits (725 s, 0 warnings). Results, as mean ROC-AUC
over 20 re-splits:

| Model | Ratio | Fixed hyperparameters | Retuned per split |
|---|---|---|---|
| Random Forest | 80:20 | 0.838 ± 0.033 | 0.837 ± 0.033 |
| Random Forest | 70:30 | 0.837 ± 0.026 | 0.838 ± 0.025 |
| XGBoost | 80:20 | 0.839 ± 0.031 | 0.838 ± 0.032 |
| XGBoost | 70:30 | 0.838 ± 0.027 | 0.837 ± 0.027 |

- **The optimistic bias is negligible** (≤ 0.002 AUC), and every conclusion holds.
- **No model difference is significant after the Holm correction:** the smallest corrected p is 0.036 (XGBoost − logistic regression recall at 80:20), against a Holm threshold of 0.0021.
- **XGBoost vs Random Forest is a tie:** ROC-AUC differences of +0.0005 and −0.0007, with XGBoost ahead in 10/20 re-splits at both ratios.
- **80:20 vs 70:30 makes no difference** for any model or metric (Welch p ≥ 0.31).

The retuned outputs are in `outputs_retuned/`. The default run keeps the
faster fixed-hyperparameter version.

### Remaining methodological weaknesses (unresolved)
- **W2: Exploratory analysis uses all 768 records.**
  - The stage-1 statistics and figures include the records later used as test sets.
  - No transformation is fitted from them. However, analysis choices (median imputation, missing indicators, 0.5/plausibility rules) were made after viewing the full data, a mild "researcher degrees of freedom" effect.
  - A strictly blind design would split first and explore only the training data.
- **W3: Tuning metric differs from the emphasised metric.**
  - Models are tuned on ROC-AUC, while the report argues that recall and AP matter most clinically.
  - Recall is handled afterwards through the training-only screening threshold. Tuning directly on AP or recall-at-fixed-specificity was not tested.
- **W4: Small search.** Ten random configurations per model is a small budget. The flat validation curves (fig9) suggest little is lost, but a better configuration cannot be ruled out.
- **W5: Small test sets.** 54 / 81 diabetic test cases give wide holdout CIs (ROC-AUC roughly ±0.05–0.07).
- **W6: Untested missing-data assumption.**
  - Median imputation assumes values are missing at random.
  - Missingness is unrelated to the outcome (χ² or Fisher p ≥ 0.169), and performance on incomplete records is no worse. However, insulin and skin-thickness values are missing together in a pattern that points to clinical selection of who was tested, which these data cannot test.
- **W7: Calibration not assessed.** Predicted probabilities, especially XGBoost's, should not be read as risks without a calibration analysis.
- **W8: Single population.** The data cover one cohort of adult women, and no external validation was done.
- **W9: Cleaning rules.** Out-of-range ages (−25, 500) and impossible zeros were set to missing rather than corrected. That is conservative and documented, but each rule is a judgement call.
- **W10: Multiple testing.** Many tests are reported. The conclusions use a Holm correction across the 24 between-model tests on re-splits, but the paired holdout tests are not corrected. None of them is significant anyway.
