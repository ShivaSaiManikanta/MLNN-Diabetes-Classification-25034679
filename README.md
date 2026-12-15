# MLNN 2026A – Diabetes classification: ChatGPT vs Claude

**Student:** Shiva Sai Manikanta Mogili · **Student ID:** 25034679

This repository contains the two complete implementations compared in the report
*Comparative evaluation of AI-assisted diabetes classification*. Each notebook was
generated with one genAI tool and trains Random Forest and XGBoost classifiers on
the assignment dataset, using stratified 80:20 and 70:30 train–test splits (seed 42).

| File | Generated with | What it does |
|---|---|---|
| `ChatGPT_Notebook_25034679.ipynb` | ChatGPT | Data audit and cleaning, EDA plots, Random Forest and XGBoost tuning (10 configurations, stratified 5-fold CV), holdout evaluation, confusion matrices, ROC/PR curves, convergence and permutation-importance plots |
| `Claude_Notebook_25034679.ipynb` | Claude | Same tasks, plus a logistic-regression baseline, bootstrap confidence intervals, DeLong/McNemar tests, 20 repeated splits per ratio, RF-trees and XGBoost-iteration convergence, an automatic verification step (27 checks) and the compact report figures |
| `MLNN_assignment_data_2026A.xlsx` | – | The original assignment dataset (776 records), read directly by both notebooks |

Both notebooks start from the original Excel file and regenerate every table and
plot. No results are loaded from earlier runs.

---

## How to run (Google Colab – recommended)

Run each notebook in its **own fresh Colab session**. The two notebooks pin
different library versions, so don't run them one after the other in the same
session.

### ChatGPT notebook
1. Open `ChatGPT_Notebook_25034679.ipynb` in Colab (File → Open notebook → GitHub, then paste this repository's URL).
2. Choose **Runtime → Run all**.
3. When the upload prompt appears, select `MLNN_assignment_data_2026A.xlsx` (download it from this repository first).

The first cell installs the pinned packages. The pipeline then runs in a separate
Python process, so no restart is needed. Outputs are written to `results_chatgpt/`
and displayed at the end of the notebook.

### Claude notebook
1. Open `Claude_Notebook_25034679.ipynb` in Colab.
2. Upload `MLNN_assignment_data_2026A.xlsx` through the **Files** panel on the left, into the default `/content` folder. The notebook expects the file there and has no upload prompt.
3. Run the **first cell** only. It installs the pinned versions and prints *"Restart session before continuing"*.
4. Choose **Runtime → Restart session**, then **Runtime → Run all**. The install cell reports that the packages are already installed, and the full analysis runs.

Outputs are written to `outputs/` and displayed in the notebook. A full run takes
about 3–4 minutes on Colab's CPU runtime. The final cells run the verification
step and print the number of checks passed.


## Pinned library versions

| Library | ChatGPT notebook | Claude notebook |
|---|---|---|
| numpy | 2.3.5 | 2.5.3 |
| pandas | 2.2.3 | 3.0.5 |
| scipy | 1.17.0 | 1.18.1 |
| matplotlib | 3.10.8 | 3.11.2 |
| scikit-learn | 1.8.0 | 1.9.1 |
| xgboost | 3.1.3 | 3.4.1 |
| openpyxl | 3.1.5 | 3.1.5 |
| joblib | 1.5.3 | 1.6.0 |

The pinned versions are needed to reproduce the reported numbers exactly. With
Colab's default (older) libraries, the Claude notebook's holdout metrics change by
up to 0.019.

## Where each report figure comes from

| Report figure | Notebook | Output file |
|---|---|---|
| Figure 1(a) – class counts | ChatGPT | `results_chatgpt/eda/01_class_distribution.png` |
| Figure 1(b) – Spearman correlations | Claude | `outputs/figures/fig6_correlations.png` |
| Figure 2 – missingness | Claude | `outputs/report_figures/report_fig1.png` |
| Figure 3 – convergence (trees / boosting iterations) | Claude | `outputs/report_figures/report_fig2.png` |
| Figure 4 – confusion matrices | ChatGPT and Claude | `results_chatgpt/evaluation/confusion_80_20.png`, `confusion_70_30.png`; `outputs/figures/fig12_confusion_matrices.png` |
| Figure 5 – ROC and precision–recall curves | Claude | `outputs/report_figures/report_fig3.png` |

Every number in the report's Table 3 is reproduced by these notebooks:
`results_chatgpt/evaluation/metrics.csv` (ChatGPT) and
`outputs/tables/evaluation/holdout_all_metrics.csv` (Claude).

## Known notes
- The Claude notebook's verification printed **26/27 checks passed** in Colab: one Colab-specific warning type triggered the "no warnings" check. In a clean local environment it passes 27/27. All results are identical either way.
- Both notebooks were checked by running them from scratch, in fresh environments, with only the Excel file present.
