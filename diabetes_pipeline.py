#!/usr/bin/env python3
"""
diabetes_pipeline.py - end-to-end, reproducible analysis for the MLNN 2026A
diabetes classification assignment.

One command takes the ORIGINAL Excel file and reproduces:

  Stage 1  data-quality audit and rule-based cleaning, numerical change summary,
           exploratory analysis (class balance, distributions, missingness,
           correlations) -> figures 1-7
  Stage 2  Random Forest and XGBoost tuned with RandomizedSearchCV
           (10 configurations, stratified 5-fold CV, ROC-AUC) on stratified
           80:20 and 70:30 splits (seed 42), plus Dummy and logistic-regression
           baselines, validation curves, split-ratio sensitivity -> figures 8-14
  Stage 3  holdout metrics with bootstrap CIs, paired DeLong / McNemar tests,
           corrected resampled t-tests over 20 re-splits, RF trees / XGBoost
           iteration convergence, screening-threshold analysis, error and
           missing-data analyses, permutation importance -> figures 15-18

Leakage policy
--------------
* Cleaning uses fixed, row-wise rules only (format parsing, physiological
  bounds, label mapping, de-duplication) - no statistic is estimated from data.
* Every learned step (median imputation + missing indicators, scaling, the
  XGBoost class-weight ratio) sits inside a scikit-learn Pipeline and is fitted
  on training folds only. The XGBoost ratio is recomputed on every fit
  (`BalancedXGBClassifier`), so it never sees a validation fold's labels.
* Tuning, validation curves, convergence diagnostics, imputation comparison and
  threshold selection use the training split only. The test split is used once
  per model for final evaluation, significance tests, error analysis and
  permutation importance.
* Known, documented exception: the stage-1 exploratory analysis is descriptive
  and uses all 768 records (see README, "Limitations").

Usage
-----
    python diabetes_pipeline.py --input MLNN_assignment_data_2026A.xlsx --output-dir outputs
    python diabetes_pipeline.py --input ... --quick            # ~1.5 min smoke run
    python diabetes_pipeline.py --input ... --retune-repeated-splits   # slow, unbiased re-splits

See README.md for settings and a description of every output file.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import re
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")  # headless backend: reproducible on servers / CI
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from scipy import stats
from scipy.stats import loguniform, randint, uniform

try:
    import sklearn
    import xgboost
    from sklearn.base import clone
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (side-effect import)
    from sklearn.impute import IterativeImputer, SimpleImputer
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 balanced_accuracy_score, brier_score_loss,
                                 confusion_matrix, f1_score, log_loss, make_scorer,
                                 precision_recall_curve, precision_score, recall_score,
                                 roc_auc_score, roc_curve)
    from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                         cross_val_predict, cross_validate,
                                         train_test_split, validation_curve)
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier
except ImportError as exc:  # actionable message instead of a traceback
    sys.exit(f"Missing dependency: {exc}. Install with: pip install -r requirements.txt")


# =========================================================================== #
# STAGE 1 - DATA QUALITY, CLEANING AND EXPLORATORY ANALYSIS
# =========================================================================== #
LOGGER = logging.getLogger("diabetes_pipeline")

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
RANDOM_SEED = 42

# Raw header (stripped of whitespace) -> clean, code-friendly name.
COLUMN_NAME_MAP = {
    "Pregnancies": "pregnancies",
    "glucose_level (mg/dL)": "glucose",
    "Blood Pressure": "blood_pressure",
    "SKIN_THICKNESS": "skin_thickness",
    "Insulin (mu U/ml)": "insulin",
    "BMI": "bmi",
    "Diabetes_Pedigree_Func": "diabetes_pedigree",
    "Age": "age",
    "Outcome / Target": "outcome",
}
FEATURE_COLUMNS = [
    "pregnancies", "glucose", "blood_pressure", "skin_thickness",
    "insulin", "bmi", "diabetes_pedigree", "age",
]
TARGET_COLUMN = "outcome"

# Axis labels with units, used in every figure.
FEATURE_LABELS = {
    "pregnancies": "Pregnancies (count)",
    "glucose": "Plasma glucose (mg/dL)",
    "blood_pressure": "Diastolic blood pressure (mmHg)",
    "skin_thickness": "Triceps skinfold thickness (mm)",
    "insulin": "2-h serum insulin (µU/mL)",
    "bmi": "BMI (kg/m²)",
    "diabetes_pedigree": "Diabetes pedigree function",
    "age": "Age (years)",
}
SHORT_LABELS = {
    "pregnancies": "Pregnancies", "glucose": "Glucose",
    "blood_pressure": "Blood pressure", "skin_thickness": "Skin thickness",
    "insulin": "Insulin", "bmi": "BMI", "diabetes_pedigree": "Pedigree",
    "age": "Age",
}

# Strings that explicitly denote a missing measurement.
MISSING_TOKENS = {"", "?", "missing", "na", "n/a", "nan", "none", "null", "-"}
# Textual numbers found in the sheet.
WORD_NUMBERS = {"zero": 0.0}
# Unit suffixes that were typed into numeric cells.
UNIT_PATTERN = re.compile(r"\s*(mg/dl|mmhg|kg/m2|kg/m²|mu ?u/ml|µu/ml|mm|years?)\s*$",
                          re.IGNORECASE)

# Features for which a value of exactly 0 is physiologically impossible and is
# the well-documented missing-value code of this dataset (Pima Indians data).
ZERO_MEANS_MISSING = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]

# Fixed, literature-based plausibility bounds (inclusive). These are domain
# constants, NOT estimated from the data, so applying them cannot cause leakage.
# Values outside the bounds are treated as recording errors -> NaN.
PLAUSIBLE_RANGES = {
    "pregnancies": (0, 20),
    "glucose": (20, 600),          # mg/dL
    "blood_pressure": (20, 200),   # diastolic mmHg
    "skin_thickness": (2, 100),    # mm (calliper upper limit)
    "insulin": (1, 1500),          # µU/mL, 2-h post-load
    "bmi": (10, 80),               # kg/m²
    "diabetes_pedigree": (0, 3),
    "age": (21, 100),              # study inclusion criterion: women aged >= 21
}

# Every target spelling observed in the sheet, mapped to 1 = diabetic, 0 = not.
TARGET_LABEL_MAP = {
    "1": 1, "1.0": 1, "yes": 1, "y": 1, "pos": 1, "positive": 1, "true": 1,
    "0": 0, "0.0": 0, "no": 0, "n": 0, "neg": 0, "negative": 0, "false": 0,
}

# Colours (validated categorical slots 1 and 2; colour-blind safe pair).
COLOR_NEGATIVE = "#257de0"   # non-diabetic
COLOR_POSITIVE = "#f47230"   # diabetic
CLASS_COLORS = {0: COLOR_NEGATIVE, 1: COLOR_POSITIVE}
CLASS_NAMES = {0: "Non-diabetic (0)", 1: "Diabetic (1)"}
COLOR_EXPLICIT_MISSING = "#1757ac"   # sequential blue, dark step
COLOR_RECODED_MISSING = "#84b9f3"    # sequential blue, light step
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0e3d7e", "#519ced", "#efefef", "#f08a8a", "#b22a2b"])

FIGURE_DPI = 300


# --------------------------------------------------------------------------- #
# Change log
# --------------------------------------------------------------------------- #
@dataclass
class ChangeLog:
    """Collects cell-level and row-level changes for the numerical summary."""

    cell_events: list = field(default_factory=list)
    row_events: list = field(default_factory=list)

    def add_cell(self, row_id: int, column: str, raw_value, new_value,
                 issue: str, action: str) -> None:
        self.cell_events.append(dict(row_id=row_id, column=column,
                                     raw_value=repr(raw_value), new_value=new_value,
                                     issue=issue, action=action))

    def add_row(self, row_ids, issue: str, action: str, detail: str = "") -> None:
        self.row_events.append(dict(row_ids=str(list(row_ids)), issue=issue,
                                    action=action, detail=detail))

    def cell_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.cell_events,
                            columns=["row_id", "column", "raw_value", "new_value",
                                     "issue", "action"])

    def row_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.row_events,
                            columns=["row_ids", "issue", "action", "detail"])


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_raw_data(excel_path: Path, sheet_name: str | int = 0) -> pd.DataFrame:
    """Read the sheet as raw objects so no value is silently coerced by pandas.

    The header row is located automatically (first row containing 'BMI'), which
    makes the loader robust to leading blank rows.
    """
    if not excel_path.exists():
        raise FileNotFoundError(f"Input file not found: {excel_path}")
    try:
        preview = pd.read_excel(excel_path, sheet_name=sheet_name, header=None,
                                dtype=object, nrows=20)
    except Exception as exc:  # corrupt file, wrong format, missing engine...
        raise RuntimeError(f"Could not read Excel file {excel_path}: {exc}") from exc

    header_rows = [i for i, row in preview.iterrows()
                   if any(str(v).strip().upper() == "BMI" for v in row.values)]
    if not header_rows:
        raise ValueError("Could not locate the header row (no 'BMI' column found).")
    header_row = header_rows[0]

    raw = pd.read_excel(excel_path, sheet_name=sheet_name, header=header_row,
                        dtype=object)
    raw.columns = [str(c).strip() for c in raw.columns]
    raw = raw.dropna(how="all")  # fully blank spreadsheet rows carry no information

    missing_cols = set(COLUMN_NAME_MAP) - set(raw.columns)
    if missing_cols:
        raise ValueError(f"Expected columns not found in sheet: {sorted(missing_cols)}")

    raw = raw.rename(columns=COLUMN_NAME_MAP)[FEATURE_COLUMNS + [TARGET_COLUMN]]
    # Keep the original spreadsheet row number (1-based, as seen in Excel) for traceability.
    raw.insert(0, "source_row", raw.index + header_row + 2)
    raw = raw.reset_index(drop=True)
    LOGGER.info("Loaded %d records x %d columns (header on Excel row %d)",
                len(raw), raw.shape[1] - 1, header_row + 1)
    return raw


# --------------------------------------------------------------------------- #
# Cell parsing
# --------------------------------------------------------------------------- #
def parse_numeric_cell(value) -> tuple[float, str | None]:
    """Convert one raw cell to float.

    Returns (parsed_value, issue) where `issue` names the formatting problem that
    was repaired (None if the cell was already a clean number). NaN is returned
    for explicit missing tokens or for text that cannot be interpreted.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan, "blank cell"
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return float(value), None

    text = str(value).strip()
    issues = []
    if text != str(value):
        issues.append("surrounding whitespace")

    # Quoted numbers, e.g. "\"0.627\"" stored as text.
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = text[1:-1].strip()
        issues.append("quoted number")

    lowered = text.lower()
    if lowered in MISSING_TOKENS:
        return np.nan, f"missing token '{text}'"
    if lowered in WORD_NUMBERS:
        return WORD_NUMBERS[lowered], f"number written as word '{text}'"

    # Embedded units, e.g. "116 mg/dL", "74 mmHg", "28.1 kg/m2".
    stripped = UNIT_PATTERN.sub("", text)
    if stripped != text:
        issues.append("embedded unit")
        text = stripped.strip()

    # Decimal comma, e.g. "0,351" or "43,1". A comma followed by exactly three
    # digits could be a thousands separator, but no feature in this dataset
    # reaches 1,000 except insulin, which never contains a comma, so in this
    # sheet a single comma is always a decimal separator.
    if re.fullmatch(r"-?\d+,\d+", text):
        text = text.replace(",", ".")
        issues.append("decimal comma")

    try:
        return float(text), "; ".join(issues) if issues else "numeric stored as text"
    except ValueError:
        return np.nan, f"unparseable text '{value}'"


def parse_target_cell(value) -> tuple[float, str | None]:
    """Map any observed label spelling to 0/1; NaN if unrecognised."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan, "blank label"
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return float(value), None
    key = str(value).strip().strip('"').lower()
    if key in TARGET_LABEL_MAP:
        return float(TARGET_LABEL_MAP[key]), f"label variant '{str(value).strip()}'"
    return np.nan, f"unrecognised label '{value}'"


def parse_all_cells(raw: pd.DataFrame, log: ChangeLog) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse every feature and the target.

    Returns the numeric frame and a boolean mask marking cells that were
    *explicitly* missing in the source (blank, '?', 'missing').
    """
    parsed = raw[["source_row"]].copy()
    explicit_missing = pd.DataFrame(False, index=raw.index, columns=FEATURE_COLUMNS)

    for column in FEATURE_COLUMNS:
        values = []
        for idx, cell in raw[column].items():
            number, issue = parse_numeric_cell(cell)
            values.append(number)
            if issue is None:
                continue
            if np.isnan(number):
                explicit_missing.at[idx, column] = True
                action = "set to NaN (missing)"
            else:
                action = "converted to number"
            log.add_cell(raw.at[idx, "source_row"], column, cell, number, issue, action)
        parsed[column] = values

    labels = []
    for idx, cell in raw[TARGET_COLUMN].items():
        label, issue = parse_target_cell(cell)
        labels.append(label)
        if issue is not None:
            log.add_cell(raw.at[idx, "source_row"], TARGET_COLUMN, cell, label, issue,
                         "mapped to 0/1" if not np.isnan(label) else "set to NaN")
    parsed[TARGET_COLUMN] = labels
    return parsed, explicit_missing


# --------------------------------------------------------------------------- #
# Plausibility checks
# --------------------------------------------------------------------------- #
def recode_implausible_values(data: pd.DataFrame, log: ChangeLog) -> pd.DataFrame:
    """Replace impossible values by NaN using fixed domain rules (no fitting)."""
    data = data.copy()
    recoded_mask = pd.DataFrame(False, index=data.index, columns=FEATURE_COLUMNS)

    for column in FEATURE_COLUMNS:
        low, high = PLAUSIBLE_RANGES[column]
        series = data[column]
        if column in ZERO_MEANS_MISSING:
            zero_mask = series.eq(0)
            for idx in series[zero_mask].index:
                log.add_cell(data.at[idx, "source_row"], column, 0.0, np.nan,
                             "zero = disguised missing value", "set to NaN (missing)")
            recoded_mask[column] = zero_mask
            series = series.mask(zero_mask)
        out_of_range = series.notna() & ~series.between(low, high)
        for idx in series[out_of_range].index:
            value = series.at[idx]
            issue = ("sentinel code -999" if value == -999
                     else f"outside plausible range [{low}, {high}]")
            log.add_cell(data.at[idx, "source_row"], column, value, np.nan, issue,
                         "set to NaN (missing)")
        recoded_mask[column] |= out_of_range
        data[column] = series.mask(out_of_range)

    data.attrs["recoded_mask"] = recoded_mask
    return data


# --------------------------------------------------------------------------- #
# Duplicates
# --------------------------------------------------------------------------- #
def resolve_duplicates(data: pd.DataFrame, log: ChangeLog,
                       min_shared_features: int = 6) -> tuple[pd.DataFrame, dict]:
    """Remove exact duplicates and merge compatible (partial) duplicates.

    Matching is done on the *cleaned* values, so copies that differ only in
    formatting (e.g. '0,37' vs 0.37) are recognised as the same observation.
    Merging takes, for each field, the value observed in either copy, which
    recovers measurements that were missing in one copy only. Pairs whose
    features match but whose labels disagree are dropped, because the true
    label cannot be determined.
    """
    summary = dict(exact_duplicates_removed=0, partial_duplicates_merged=0,
                   values_recovered_by_merge=0, conflicting_label_groups=0,
                   rows_removed_for_label_conflict=0)
    data = data.copy()

    # 1) exact duplicates (all features + label, NaN treated as equal)
    exact_mask = data.duplicated(subset=FEATURE_COLUMNS + [TARGET_COLUMN], keep="first")
    for idx in data[exact_mask].index:
        twin = data[(data[FEATURE_COLUMNS + [TARGET_COLUMN]].fillna(-1e9) ==
                     data.loc[idx, FEATURE_COLUMNS + [TARGET_COLUMN]].fillna(-1e9)).all(axis=1)]
        log.add_row(twin["source_row"].tolist(), "exact duplicate",
                    "kept first occurrence", f"removed Excel row {data.at[idx, 'source_row']}")
    summary["exact_duplicates_removed"] = int(exact_mask.sum())
    data = data[~exact_mask]

    # 2) compatible duplicates, vectorised: for each record, compare its features
    #    with all later records; two records are "compatible" if every feature
    #    observed in both is equal and they share >= min_shared_features
    #    observed features (guards against chance matches between sparse rows).
    features = data[FEATURE_COLUMNS].to_numpy(dtype=float)
    labels = data[TARGET_COLUMN].to_numpy(dtype=float)
    observed = ~np.isnan(features)
    positions = list(range(len(data)))
    index_values = data.index.to_numpy()
    to_drop: set = set()
    for i in positions:
        if index_values[i] in to_drop:
            continue
        later = np.arange(i + 1, len(data))
        if later.size == 0:
            break
        both = observed[i] & observed[later]
        equal = np.isclose(features[later], features[i], atol=1e-9) | ~both
        candidates = later[equal.all(axis=1) & (both.sum(axis=1) >= min_shared_features)]
        for j in candidates:
            idx_i, idx_j = index_values[i], index_values[j]
            if idx_j in to_drop or idx_i in to_drop:
                continue
            rows_ij = [data.at[idx_i, "source_row"], data.at[idx_j, "source_row"]]
            if not np.isnan(labels[i]) and not np.isnan(labels[j]) and labels[i] != labels[j]:
                summary["conflicting_label_groups"] += 1
                summary["rows_removed_for_label_conflict"] += 2
                to_drop.update({idx_i, idx_j})
                log.add_row(rows_ij, "same features, conflicting labels", "both removed")
                continue
            recovered = int((np.isnan(features[i]) & ~np.isnan(features[j])).sum())
            merged = np.where(np.isnan(features[i]), features[j], features[i])
            features[i] = merged
            observed[i] = ~np.isnan(merged)
            data.loc[idx_i, FEATURE_COLUMNS] = merged
            to_drop.add(idx_j)
            summary["partial_duplicates_merged"] += 1
            summary["values_recovered_by_merge"] += recovered
            log.add_row(rows_ij, "duplicate differing only by missing values / formatting",
                        "merged into one record",
                        f"{recovered} missing value(s) recovered from the second copy")
    data = data.drop(index=list(to_drop))
    return data.reset_index(drop=True), summary


# --------------------------------------------------------------------------- #
# Full cleaning pipeline (rule-based only)
# --------------------------------------------------------------------------- #
def clean_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, ChangeLog, dict, pd.DataFrame]:
    log = ChangeLog()
    parsed, explicit_missing = parse_all_cells(raw, log)
    checked = recode_implausible_values(parsed, log)
    recoded_mask = checked.attrs.pop("recoded_mask")

    # Missingness origin per cell (computed before de-duplication, for the audit).
    origin = pd.DataFrame("observed", index=raw.index, columns=FEATURE_COLUMNS)
    origin[explicit_missing] = "explicit"
    origin[recoded_mask] = "recoded"

    # Records without a usable label cannot be used for supervised learning.
    no_label = checked[TARGET_COLUMN].isna()
    if no_label.any():
        log.add_row(checked.loc[no_label, "source_row"], "missing/unrecognised label",
                    "row removed")
    checked = checked[~no_label]

    cleaned, dup_summary = resolve_duplicates(checked, log)
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)
    cleaned["pregnancies"] = cleaned["pregnancies"].astype("Int64")
    cleaned["age"] = cleaned["age"].astype("Int64")
    dup_summary["rows_removed_missing_label"] = int(no_label.sum())
    origin["source_row"] = raw["source_row"]
    return cleaned, log, dup_summary, origin


def build_change_summary(raw: pd.DataFrame, cleaned: pd.DataFrame, log: ChangeLog,
                         dup_summary: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Numerical summary of changes: (by column x issue category, overall)."""
    cells = log.cell_frame()

    def categorise(issue: str) -> str:
        if issue.startswith("missing token") or issue == "blank cell":
            return "Explicit missing (blank / '?' / 'missing')"
        if "zero = disguised" in issue:
            return "Impossible zero -> NaN"
        if "sentinel" in issue:
            return "Sentinel -999 -> NaN"
        if "outside plausible" in issue:
            return "Out-of-range value -> NaN"
        if issue.startswith("number written as word"):
            return "Word 'zero' -> 0 (then treated as missing)"
        if issue.startswith("label variant"):
            return "Text label harmonised to 0/1"
        if "unrecognised" in issue or "unparseable" in issue:
            return "Unparseable -> NaN"
        return "Format repaired (units / quotes / comma)"

    cells["category"] = cells["issue"].map(categorise)
    by_column = (cells.pivot_table(index="column", columns="category", values="row_id",
                                   aggfunc="count", fill_value=0)
                 .reindex(FEATURE_COLUMNS + [TARGET_COLUMN]).fillna(0).astype(int))
    by_column.loc["TOTAL"] = by_column.sum()

    # A repaired format only counts as "recovered" if the value survived the
    # plausibility checks (e.g. "-999" stored as text is repaired, then recoded).
    format_cells = cells[cells["category"] == "Format repaired (units / quotes / comma)"]
    later_nan = set(map(tuple, cells.loc[cells["new_value"].isna(), ["row_id", "column"]].values))
    formats_recovered = int(sum((r, c) not in later_nan
                                for r, c in format_cells[["row_id", "column"]].values))
    overall = pd.DataFrame([
        ("Records in raw sheet", len(raw)),
        ("Cells with a repaired number format (value recovered)", formats_recovered),
        ("Target labels harmonised from text", int((cells["category"] ==
                                                     "Text label harmonised to 0/1").sum())),
        ("Exact duplicate records removed", dup_summary["exact_duplicates_removed"]),
        ("Partial duplicates merged", dup_summary["partial_duplicates_merged"]),
        ("Values recovered through duplicate merging", dup_summary["values_recovered_by_merge"]),
        ("Duplicate groups with conflicting labels (removed)",
         dup_summary["conflicting_label_groups"]),
        ("Records removed for missing label", dup_summary["rows_removed_missing_label"]),
        ("Records in cleaned dataset", len(cleaned)),
        ("Records with >=1 missing feature (retained)",
         int(cleaned[FEATURE_COLUMNS].isna().any(axis=1).sum())),
        ("Complete-case records", int(cleaned[FEATURE_COLUMNS].notna().all(axis=1).sum())),
        ("Missing feature cells in cleaned dataset", int(cleaned[FEATURE_COLUMNS].isna().sum().sum())),
    ], columns=["Quantity", "Count"])
    return by_column, overall


# --------------------------------------------------------------------------- #
# Model-time preprocessing (UNFITTED - fit inside CV folds only)
# --------------------------------------------------------------------------- #
def build_model_preprocessor(scale: bool = True):
    """Return an unfitted pipeline for model development.

    `scale=False` omits standardisation, which tree ensembles (Random Forest,
    XGBoost) do not need because their splits are invariant to monotone rescaling.

    Median imputation with missing-indicator columns (missingness itself may be
    informative, e.g. insulin was not measured for many patients), followed by
    standardisation. Fit it on training folds only, e.g. inside
    `sklearn.pipeline.Pipeline([("prep", build_model_preprocessor()), ("clf", model)])`
    passed to `cross_val_score`, so that medians, means and SDs never see test data.
    """
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


# --------------------------------------------------------------------------- #
# Descriptive statistics
# --------------------------------------------------------------------------- #
def describe_by_class(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Median [IQR] per class, n observed, Mann-Whitney U p-value and
    rank-biserial effect size (robust to the skewed, non-normal features)."""
    rows = []
    for column in FEATURE_COLUMNS:
        neg = cleaned.loc[cleaned[TARGET_COLUMN] == 0, column].dropna().astype(float)
        pos = cleaned.loc[cleaned[TARGET_COLUMN] == 1, column].dropna().astype(float)
        u_stat, p_value = stats.mannwhitneyu(pos, neg, alternative="two-sided")
        rank_biserial = 2 * u_stat / (len(pos) * len(neg)) - 1
        all_vals = cleaned[column].dropna().astype(float)
        rows.append(dict(
            feature=column,
            n_observed=len(all_vals),
            pct_missing=round(100 * cleaned[column].isna().mean(), 1),
            mean=round(all_vals.mean(), 2), sd=round(all_vals.std(), 2),
            skewness=round(stats.skew(all_vals), 2),
            median_non_diabetic=f"{neg.median():.2f} [{neg.quantile(.25):.2f}-{neg.quantile(.75):.2f}]",
            median_diabetic=f"{pos.median():.2f} [{pos.quantile(.25):.2f}-{pos.quantile(.75):.2f}]",
            mann_whitney_p=f"{p_value:.2e}",
            rank_biserial_r=round(rank_biserial, 3),
            iqr_outliers=int(((all_vals < all_vals.quantile(.25) - 1.5 * stats.iqr(all_vals)) |
                              (all_vals > all_vals.quantile(.75) + 1.5 * stats.iqr(all_vals))).sum()),
        ))
    return pd.DataFrame(rows)


def missingness_vs_outcome(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Is a feature more often missing for one class? (chi-square / Fisher test)."""
    rows = []
    for column in FEATURE_COLUMNS:
        missing = cleaned[column].isna()
        if missing.sum() == 0:
            continue
        table = pd.crosstab(missing, cleaned[TARGET_COLUMN])
        if table.shape == (2, 2) and (table.values < 5).any():
            _, p_value = stats.fisher_exact(table.values)
            test = "Fisher exact"
        else:
            _, p_value, _, _ = stats.chi2_contingency(table.values)
            test = "Chi-square"
        rows.append(dict(
            feature=column, n_missing=int(missing.sum()),
            pct_missing_non_diabetic=round(100 * missing[cleaned[TARGET_COLUMN] == 0].mean(), 1),
            pct_missing_diabetic=round(100 * missing[cleaned[TARGET_COLUMN] == 1].mean(), 1),
            test=test, p_value=f"{p_value:.3g}"))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def set_plot_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": FIGURE_DPI, "savefig.bbox": "tight",
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.edgecolor": "#b3b3b3", "axes.labelcolor": TEXT_PRIMARY,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID_COLOR, "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "legend.frameon": False, "figure.titlesize": 13, "figure.titleweight": "bold",
    })


def save_figure(fig: plt.Figure, output_dir: Path, name: str) -> None:
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"{name}.{ext}", facecolor="white")
    plt.close(fig)
    LOGGER.info("Saved figure %s", name)


def plot_class_distribution(raw: pd.DataFrame, cleaned: pd.DataFrame, output_dir: Path) -> None:
    """(a) raw label spellings and the class they map to; (b) final class balance."""
    fig, (ax_raw, ax_final) = plt.subplots(1, 2, figsize=(11, 4.2),
                                           gridspec_kw=dict(width_ratios=[1.5, 1]))

    raw_labels = raw[TARGET_COLUMN].map(lambda v: str(v).strip())
    counts = raw_labels.value_counts()
    mapped = counts.index.map(lambda s: TARGET_LABEL_MAP.get(s.strip('"').lower(), -1))
    order = np.lexsort((-counts.values, mapped))  # group by class, then by frequency
    labels, values, classes = counts.index[order], counts.values[order], mapped[order]
    y_pos = np.arange(len(labels))
    ax_raw.barh(y_pos, values, color=[CLASS_COLORS.get(c, "#999999") for c in classes],
                height=0.7, edgecolor="white", linewidth=1)
    ax_raw.set_yticks(y_pos, [f"'{lab}'" for lab in labels])
    ax_raw.invert_yaxis()
    for y, v in zip(y_pos, values):
        ax_raw.text(v + 4, y, str(v), va="center", fontsize=9, color=TEXT_PRIMARY)
    ax_raw.set_xlabel("Number of records (raw sheet)")
    ax_raw.set_title("(a) Target label spellings in the raw sheet")
    ax_raw.grid(axis="y", visible=False)
    ax_raw.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[k]) for k in (0, 1)],
                  labels=["maps to 0 (non-diabetic)", "maps to 1 (diabetic)"],
                  loc="lower right")
    ax_raw.set_xlim(0, values.max() * 1.15)

    class_counts = cleaned[TARGET_COLUMN].value_counts().sort_index()
    total = class_counts.sum()
    ax_final.bar([CLASS_NAMES[k] for k in class_counts.index], class_counts.values,
                 color=[CLASS_COLORS[k] for k in class_counts.index], width=0.6)
    for x, v in enumerate(class_counts.values):
        ax_final.text(x, v + 8, f"{v}\n({100 * v / total:.1f}%)", ha="center",
                      va="bottom", fontsize=10, color=TEXT_PRIMARY)
    ax_final.set_ylim(0, class_counts.max() * 1.25)
    ax_final.set_ylabel("Number of records")
    ax_final.set_title(f"(b) Class balance after cleaning (n = {total})")
    ax_final.grid(axis="x", visible=False)
    ratio = class_counts[0] / class_counts[1]
    ax_final.text(0.5, 0.97, f"Imbalance ratio {ratio:.2f} : 1", transform=ax_final.transAxes,
                  ha="center", va="top", fontsize=9, color=TEXT_SECONDARY)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig1_class_distribution")


def plot_missingness(cleaned: pd.DataFrame, origin: pd.DataFrame, output_dir: Path) -> None:
    """(a) % missing per feature split by origin; (b) record-level missingness map."""
    fig = plt.figure(figsize=(12, 5.2))
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 1.25], wspace=0.35)
    ax_bar, ax_map = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])

    n_raw = len(origin)
    explicit_pct = 100 * (origin[FEATURE_COLUMNS] == "explicit").sum() / n_raw
    recoded_pct = 100 * (origin[FEATURE_COLUMNS] == "recoded").sum() / n_raw
    order = (explicit_pct + recoded_pct).sort_values().index
    y_pos = np.arange(len(order))
    ax_bar.barh(y_pos, explicit_pct[order], color=COLOR_EXPLICIT_MISSING, height=0.7,
                label="Explicitly missing (blank, '?', 'missing')")
    ax_bar.barh(y_pos, recoded_pct[order], left=explicit_pct[order], height=0.7,
                color=COLOR_RECODED_MISSING, edgecolor="white", linewidth=1,
                label="Impossible value recoded (0, −999, out of range)")
    for y, col in zip(y_pos, order):
        total = explicit_pct[col] + recoded_pct[col]
        ax_bar.text(total + 0.8, y, f"{total:.1f}%", va="center", fontsize=9)
    ax_bar.set_yticks(y_pos, [SHORT_LABELS[c] for c in order])
    ax_bar.set_xlabel(f"Missing values (% of {n_raw} raw records)")
    ax_bar.set_title("(a) Missing values by feature and origin")
    ax_bar.set_xlim(0, (explicit_pct + recoded_pct).max() * 1.18)
    ax_bar.grid(axis="y", visible=False)
    ax_bar.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.12), fontsize=8.5)

    # Missingness map of the cleaned data, rows sorted by outcome then by number missing.
    missing_matrix = cleaned[FEATURE_COLUMNS].isna()
    sort_key = pd.DataFrame({"y": cleaned[TARGET_COLUMN],
                             "n": missing_matrix.sum(axis=1)})
    ordered_idx = sort_key.sort_values(["y", "n"], ascending=[True, False]).index
    matrix = missing_matrix.loc[ordered_idx].to_numpy().astype(int)
    ax_map.imshow(matrix, aspect="auto", interpolation="nearest",
                  cmap=ListedColormap(["#f2f2f2", COLOR_EXPLICIT_MISSING]))
    ax_map.set_xticks(range(len(FEATURE_COLUMNS)),
                      [SHORT_LABELS[c] for c in FEATURE_COLUMNS], rotation=40, ha="right")
    ax_map.grid(False)
    boundary = int((cleaned[TARGET_COLUMN] == 0).sum())
    ax_map.axhline(boundary - 0.5, color=COLOR_POSITIVE, linewidth=1.8)
    ax_map.set_yticks([boundary / 2, boundary + (len(cleaned) - boundary) / 2],
                      ["Non-diabetic", "Diabetic"], rotation=90, va="center")
    ax_map.set_ylabel("Records (cleaned data), sorted by class and missing count")
    ax_map.set_title("(b) Record-level missingness pattern (dark = missing)")
    fig.suptitle("Missing-value audit", x=0.06, ha="left", y=1.02)
    save_figure(fig, output_dir, "fig2_missingness")


def plot_missingness_cooccurrence_and_by_class(cleaned: pd.DataFrame, output_dir: Path) -> None:
    """(a) conditional co-missingness P(col missing | row missing); (b) % missing by class."""
    missing = cleaned[FEATURE_COLUMNS].isna()
    cols = [c for c in FEATURE_COLUMNS if missing[c].any()]
    co = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for r in cols:
        for c in cols:
            co.loc[r, c] = 100 * (missing[c] & missing[r]).sum() / missing[r].sum()

    fig, (ax_co, ax_cls) = plt.subplots(1, 2, figsize=(12.5, 5),
                                        gridspec_kw=dict(width_ratios=[1.1, 1]))
    blues = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1",
                                                        "#2370cd", "#0e3d7e"])
    im = ax_co.imshow(co.values, cmap=blues, vmin=0, vmax=100)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = co.values[i, j]
            ax_co.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.5,
                       color="white" if v > 60 else TEXT_PRIMARY)
    ax_co.set_xticks(range(len(cols)), [SHORT_LABELS[c] for c in cols], rotation=40, ha="right")
    ax_co.set_yticks(range(len(cols)), [SHORT_LABELS[c] for c in cols])
    ax_co.set_xlabel("... is also missing (column)")
    ax_co.set_ylabel("Given this feature is missing (row)")
    ax_co.grid(False)
    ax_co.set_title("(a) Co-missingness (% of row-feature gaps that\nalso lack the column feature)")
    cbar = fig.colorbar(im, ax=ax_co, fraction=0.046, pad=0.04)
    cbar.set_label("Conditional missingness (%)")

    test_table = missingness_vs_outcome(cleaned).set_index("feature")
    y_pos = np.arange(len(test_table))
    h = 0.38
    ax_cls.barh(y_pos - h / 2, test_table["pct_missing_non_diabetic"], height=h,
                color=COLOR_NEGATIVE, label=CLASS_NAMES[0])
    ax_cls.barh(y_pos + h / 2, test_table["pct_missing_diabetic"], height=h,
                color=COLOR_POSITIVE, label=CLASS_NAMES[1])
    labels = [f"{SHORT_LABELS[f]}\n(p = {float(p):.2g})" for f, p in
              zip(test_table.index, test_table["p_value"])]
    ax_cls.set_yticks(y_pos, labels, fontsize=9)
    ax_cls.invert_yaxis()
    ax_cls.set_xlabel("Missing (% of class)")
    ax_cls.set_title("(b) Missingness by outcome class")
    ax_cls.grid(axis="y", visible=False)
    ax_cls.legend(loc="lower right")
    ax_cls.text(1.0, -0.16, "p: chi-square / Fisher exact test of missingness vs outcome",
                transform=ax_cls.transAxes, ha="right", fontsize=8, color=TEXT_SECONDARY)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig3_missingness_structure")


def plot_feature_distributions(cleaned: pd.DataFrame, output_dir: Path) -> None:
    """Histogram + KDE of each feature by class (observed values only)."""
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2))
    for ax, column in zip(axes.ravel(), FEATURE_COLUMNS):
        observed = cleaned[[column, TARGET_COLUMN]].dropna()
        values_all = observed[column].astype(float)
        bins = (np.arange(-0.5, values_all.max() + 1.5, 1) if column == "pregnancies"
                else np.histogram_bin_edges(values_all, bins=25))
        for cls in (0, 1):
            vals = observed.loc[observed[TARGET_COLUMN] == cls, column].astype(float)
            ax.hist(vals, bins=bins, density=True, alpha=0.35, color=CLASS_COLORS[cls],
                    edgecolor="white", linewidth=0.4)
            if column != "pregnancies" and vals.nunique() > 5:
                grid = np.linspace(bins[0], bins[-1], 300)
                ax.plot(grid, stats.gaussian_kde(vals)(grid), color=CLASS_COLORS[cls],
                        linewidth=2, label=f"{CLASS_NAMES[cls]}, n={len(vals)}")
            else:
                ax.plot([], [], color=CLASS_COLORS[cls], linewidth=2,
                        label=f"{CLASS_NAMES[cls]}, n={len(vals)}")
            ax.axvline(vals.median(), color=CLASS_COLORS[cls], linestyle="--", linewidth=1)
        ax.set_xlabel(FEATURE_LABELS[column])
        ax.set_ylabel("Density")
        ax.set_title(f"{SHORT_LABELS[column]}  (skew = {stats.skew(values_all):.2f})")
        ax.legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Feature distributions by outcome class (observed values; dashed = class median)",
                 x=0.01, ha="left")
    fig.tight_layout()
    save_figure(fig, output_dir, "fig4_feature_distributions")


def plot_boxplots(cleaned: pd.DataFrame, output_dir: Path, effects: pd.DataFrame) -> None:
    """Box plots by class with rank-biserial effect sizes; shows outliers."""
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    effect_lookup = effects.set_index("feature")
    for ax, column in zip(axes.ravel(), FEATURE_COLUMNS):
        groups = [cleaned.loc[cleaned[TARGET_COLUMN] == c, column].dropna().astype(float)
                  for c in (0, 1)]
        bp = ax.boxplot(groups, widths=0.55, patch_artist=True,
                        medianprops=dict(color=TEXT_PRIMARY, linewidth=1.5),
                        flierprops=dict(marker="o", markersize=3, alpha=0.5,
                                        markeredgecolor="none"))
        for patch, flier, cls in zip(bp["boxes"], bp["fliers"], (0, 1)):
            patch.set_facecolor(CLASS_COLORS[cls]); patch.set_alpha(0.75)
            patch.set_edgecolor(CLASS_COLORS[cls])
            flier.set_markerfacecolor(CLASS_COLORS[cls])
        ax.set_xticks([1, 2], ["Non-diabetic", "Diabetic"])
        ax.set_ylabel(FEATURE_LABELS[column], fontsize=9)
        row = effect_lookup.loc[column]
        ax.set_title(f"{SHORT_LABELS[column]}\nr_rb = {row.rank_biserial_r:.2f}, "
                     f"p = {float(row.mann_whitney_p):.1e}", fontsize=10)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Class-wise comparison (Mann–Whitney U; r_rb = rank-biserial effect size)",
                 x=0.01, ha="left")
    fig.tight_layout()
    save_figure(fig, output_dir, "fig5_boxplots_by_class")


def plot_correlations(cleaned: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """(a) Spearman correlation matrix (pairwise complete); (b) association with outcome."""
    variables = FEATURE_COLUMNS + [TARGET_COLUMN]
    numeric = cleaned[variables].astype(float)
    corr = numeric.corr(method="spearman", min_periods=30)

    fig, (ax_hm, ax_t) = plt.subplots(1, 2, figsize=(14, 6),
                                      gridspec_kw=dict(width_ratios=[1.35, 1]))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    shown = corr.mask(mask)
    im = ax_hm.imshow(shown, cmap=DIVERGING_CMAP, vmin=-1, vmax=1)
    labels = [SHORT_LABELS.get(v, "Outcome") for v in variables]
    for i in range(len(variables)):
        for j in range(i + 1):
            v = corr.iloc[i, j]
            ax_hm.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                       color="white" if abs(v) > 0.6 else TEXT_PRIMARY)
    ax_hm.set_xticks(range(len(variables)), labels, rotation=40, ha="right")
    ax_hm.set_yticks(range(len(variables)), labels)
    ax_hm.grid(False)
    for spine in ax_hm.spines.values():
        spine.set_visible(False)
    ax_hm.set_title("(a) Spearman rank correlation (pairwise-complete)")
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman ρ")

    # Spearman correlation with the binary outcome and a 95% Fisher-z confidence
    # interval, computed on pairwise-complete cases.
    rows = []
    for column in FEATURE_COLUMNS:
        pair = numeric[[column, TARGET_COLUMN]].dropna()
        rho, p_value = stats.spearmanr(pair[column], pair[TARGET_COLUMN])
        z, se = np.arctanh(rho), 1 / np.sqrt(len(pair) - 3)
        rows.append(dict(feature=column, n=len(pair), spearman_rho=rho,
                         ci_low=np.tanh(z - 1.96 * se), ci_high=np.tanh(z + 1.96 * se),
                         p_value=p_value))
    assoc = pd.DataFrame(rows).sort_values("spearman_rho")
    y_pos = np.arange(len(assoc))
    ax_t.hlines(y_pos, assoc["ci_low"], assoc["ci_high"], color="#9c9c9c", linewidth=2)
    ax_t.scatter(assoc["spearman_rho"], y_pos, s=60, color=COLOR_POSITIVE, zorder=3,
                 edgecolor="white", linewidth=1.5)
    for y, (_, r) in zip(y_pos, assoc.iterrows()):
        ax_t.text(r.ci_high + 0.015, y, f"{r.spearman_rho:.2f}", va="center", fontsize=9)
    ax_t.set_yticks(y_pos, [f"{SHORT_LABELS[f]} (n={n})" for f, n in
                            zip(assoc["feature"], assoc["n"])])
    ax_t.axvline(0, color="#9c9c9c", linewidth=1)
    ax_t.set_xlim(-0.05, max(0.6, assoc["ci_high"].max() + 0.1))
    ax_t.set_xlabel("Spearman ρ with outcome (95% CI, Fisher z)")
    ax_t.set_title("(b) Univariate association with diabetes")
    ax_t.grid(axis="y", visible=False)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig6_correlations")
    return assoc


def plot_key_relationships(cleaned: pd.DataFrame, output_dir: Path) -> None:
    """Scatter plots of the most strongly related feature pairs."""
    pairs = [("glucose", "insulin"), ("bmi", "skin_thickness"), ("age", "pregnancies")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (x_col, y_col) in zip(axes, pairs):
        pair = cleaned[[x_col, y_col, TARGET_COLUMN]].dropna()
        for cls in (0, 1):
            sub = pair[pair[TARGET_COLUMN] == cls]
            ax.scatter(sub[x_col], sub[y_col], s=16, alpha=0.6, color=CLASS_COLORS[cls],
                       edgecolor="white", linewidth=0.4, label=CLASS_NAMES[cls])
        rho = stats.spearmanr(pair[x_col], pair[y_col])[0]
        ax.set_xlabel(FEATURE_LABELS[x_col]); ax.set_ylabel(FEATURE_LABELS[y_col])
        ax.set_title(f"{SHORT_LABELS[x_col]} vs {SHORT_LABELS[y_col]} "
                     f"(ρ = {rho:.2f}, n = {len(pair)})")
    axes[0].legend(loc="upper left")
    fig.suptitle("Strongest pairwise feature relationships (complete pairs only)",
                 x=0.01, ha="left")
    fig.tight_layout()
    save_figure(fig, output_dir, "fig7_key_relationships")




# =========================================================================== #
# STAGE 2 - MODEL TRAINING AND HYPERPARAMETER OPTIMISATION
# =========================================================================== #
TEST_SIZES = {"80:20": 0.20, "70:30": 0.30}
N_CONFIGURATIONS = 10
N_FOLDS = 5
N_BOOTSTRAP = 1000
REPEATED_SPLIT_SEEDS = range(20)   # sensitivity analysis of the split ratio
N_JOBS = 2                      # parallelism across CV fits (2-core machine)
DECISION_THRESHOLD = 0.5        # class weighting already re-centres the scores

PRIMARY_METRIC = "roc_auc"
SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "balanced_accuracy": "balanced_accuracy",
    "f1": "f1",
    "recall": "recall",
    # zero_division=0: the prior-only Dummy never predicts the positive class.
    "precision": make_scorer(precision_score, zero_division=0),
    "neg_brier": "neg_brier_score",
}

# Model colours: validated categorical slots 1-3 (CVD-safe all-pairs set).
MODEL_COLORS = {"Logistic regression": "#00b894", "Random Forest": "#257de0",
                "XGBoost": "#f47230", "Dummy (prior)": "#9c9c9c"}
TRAIN_COLOR, CV_COLOR = "#257de0", "#f47230"

# --------------------------------------------------------------------------- #
# Search spaces (rationale in the accompanying report / README)
# --------------------------------------------------------------------------- #
# Random Forest: ~600 training rows and 8 features (+ up to 7 missing indicators).
#  * n_estimators 150-600: AUC plateaus well before 600 trees on data this size;
#    fewer than ~150 gives noisy probability estimates.
#  * max_depth 3-12 or None: shallow trees regularise strongly; None lets the
#    forest reach the classic fully-grown setting so overfitting can be observed.
#  * min_samples_leaf 1-20: leaf size is the most effective RF regulariser on
#    small tabular data; 20 is ~3% of the training set.
#  * max_features: sqrt (default) up to 0.7 controls tree decorrelation.
#  * class_weight: balanced vs balanced_subsample (both handle the 1.87:1 imbalance).
RF_SEARCH_SPACE = {
    "clf__n_estimators": randint(150, 601),
    "clf__max_depth": [3, 4, 5, 6, 8, 10, 12, None],
    "clf__min_samples_leaf": randint(1, 21),
    "clf__max_features": ["sqrt", 0.33, 0.5, 0.7],
    "clf__class_weight": ["balanced", "balanced_subsample"],
}
# XGBoost:
#  * learning_rate 0.01-0.2 (log scale) paired with n_estimators 100-600 keeps
#    the total amount of boosting (lr x rounds) in a sensible range.
#  * max_depth 2-6: boosted trees are weak learners; >6 overfits small data.
#  * min_child_weight 1-10, gamma 0-1, reg_lambda 0.1-20 (log): split-level
#    regularisation.
#  * subsample 0.6-1.0, colsample_bytree 0.5-1.0: stochastic boosting reduces
#    variance (values below 0.5 discard too many of only ~15 columns).
XGB_SEARCH_SPACE = {
    "clf__n_estimators": randint(100, 601),
    "clf__learning_rate": loguniform(0.01, 0.2),
    "clf__max_depth": randint(2, 7),
    "clf__min_child_weight": randint(1, 11),
    "clf__subsample": uniform(0.6, 0.4),
    "clf__colsample_bytree": uniform(0.5, 0.5),
    "clf__reg_lambda": loguniform(0.1, 20),
    "clf__gamma": uniform(0.0, 1.0),
}

# Complexity parameters swept in validation curves (others fixed at the tuned values).
VALIDATION_CURVES = {
    "Random Forest": {
        "clf__max_depth": [2, 3, 4, 6, 8, 12, None],
        "clf__min_samples_leaf": [1, 2, 5, 10, 20, 40],
    },
    "XGBoost": {
        "clf__max_depth": [1, 2, 3, 4, 6, 8, 10],
        "clf__n_estimators": [25, 50, 100, 200, 400, 800, 1600],
    },
}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Model definitions (every learned step inside the Pipeline)
# --------------------------------------------------------------------------- #
class BalancedXGBClassifier(XGBClassifier):
    """XGBClassifier whose `scale_pos_weight` is set to n_negative / n_positive of
    the data passed to *each* `fit` call.

    Correction (final review): the ratio was previously computed once from the
    whole training split and reused inside every CV fold, so each fold's weight
    was influenced by the labels of its own validation fold. The effect on the
    results is tiny (ratio 1.86-1.87 either way) but it was a genuine leak.
    """

    def fit(self, X, y, **kwargs):
        y_array = np.asarray(y)
        n_pos = int((y_array == 1).sum())
        if n_pos == 0:
            raise ValueError("Training data contains no positive cases.")
        self.set_params(scale_pos_weight=float((y_array == 0).sum() / n_pos))
        return super().fit(X, y, **kwargs)


def build_pipelines() -> dict[str, Pipeline]:
    """Return unfitted pipelines; every learned step is inside the Pipeline."""
    return {
        "Dummy (prior)": Pipeline([
            ("prep", build_model_preprocessor(scale=False)),
            ("clf", DummyClassifier(strategy="prior")),
        ]),
        "Logistic regression": Pipeline([
            ("prep", build_model_preprocessor(scale=True)),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2000,
                                       random_state=RANDOM_SEED)),
        ]),
        "Random Forest": Pipeline([
            ("prep", build_model_preprocessor(scale=False)),
            ("clf", RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=1)),
        ]),
        "XGBoost": Pipeline([
            ("prep", build_model_preprocessor(scale=False)),
            ("clf", BalancedXGBClassifier(objective="binary:logistic", eval_metric="logloss",
                                          tree_method="hist", random_state=RANDOM_SEED,
                                          n_jobs=1, verbosity=0)),
        ]),
    }


SEARCH_SPACES = {"Random Forest": RF_SEARCH_SPACE, "XGBoost": XGB_SEARCH_SPACE}


def make_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)


# --------------------------------------------------------------------------- #
# Evaluation helpers
# --------------------------------------------------------------------------- #
def threshold_metrics(y_true, probabilities, threshold=DECISION_THRESHOLD) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    return dict(
        roc_auc=roc_auc_score(y_true, probabilities),
        average_precision=average_precision_score(y_true, probabilities),
        balanced_accuracy=balanced_accuracy_score(y_true, predictions),
        accuracy=accuracy_score(y_true, predictions),
        f1=f1_score(y_true, predictions, zero_division=0),
        recall=recall_score(y_true, predictions, zero_division=0),
        precision=precision_score(y_true, predictions, zero_division=0),
        specificity=recall_score(1 - np.asarray(y_true), 1 - predictions, zero_division=0),
        brier=brier_score_loss(y_true, probabilities),
    )


def fast_threshold_metrics(y_true, probabilities, threshold=DECISION_THRESHOLD) -> dict:
    """NumPy re-implementation of `threshold_metrics` for the bootstrap loops.

    Gives the same values as the scikit-learn functions (checked in
    `verify_fast_metrics`, including tied scores) but ~50x faster, which cuts
    ~3 minutes from the run. ROC-AUC uses the Mann-Whitney rank formula with
    mid-ranks; average precision follows scikit-learn's step-wise definition.
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(probabilities, dtype=float)
    pred = p >= threshold
    pos, neg = y == 1, y == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    tp, fp = int((pred & pos).sum()), int((pred & neg).sum())
    fn, tn = n_pos - tp, n_neg - fp
    recall = tp / n_pos if n_pos else 0.0
    specificity = tn / n_neg if n_neg else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    ranks = stats.rankdata(p)
    auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    order = np.argsort(-p, kind="mergesort")
    p_sorted, y_sorted = p[order], y[order]
    last_of_tie = np.r_[np.diff(p_sorted) != 0, True]
    cum_tp = np.cumsum(y_sorted)[last_of_tie]
    cum_all = np.arange(1, len(y) + 1)[last_of_tie]
    prec_curve, rec_curve = cum_tp / cum_all, cum_tp / n_pos
    ap = float(np.sum(np.diff(np.r_[0.0, rec_curve]) * prec_curve))
    return dict(roc_auc=auc, average_precision=ap,
                balanced_accuracy=(recall + specificity) / 2, accuracy=(tp + tn) / len(y),
                f1=f1, recall=recall, precision=precision, specificity=specificity,
                brier=float(np.mean((p - y) ** 2)))


def verify_fast_metrics(n_trials: int = 200, seed: int = RANDOM_SEED) -> float:
    """Return the largest absolute difference between fast and sklearn metrics
    over random data with heavy ties; raises if they disagree."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_trials):
        n = int(rng.integers(20, 200))
        y = rng.integers(0, 2, n)
        y[:2] = [0, 1]
        p = np.round(rng.random(n) * 0.6 + 0.4 * y * rng.random(n), int(rng.integers(1, 4)))
        a, b = threshold_metrics(y, p), fast_threshold_metrics(y, p)
        worst = max(worst, max(abs(a[k] - b[k]) for k in a))
    if worst > 1e-10:
        raise AssertionError(f"fast metrics disagree with scikit-learn (max diff {worst})")
    return worst


def bootstrap_confidence_intervals(y_true, probabilities, n_boot=N_BOOTSTRAP,
                                   seed=RANDOM_SEED) -> dict:
    """Stratified bootstrap 95% percentile CIs for the holdout metrics."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    pos_idx, neg_idx = np.where(y_true == 1)[0], np.where(y_true == 0)[0]
    samples = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos_idx, len(pos_idx)),
                              rng.choice(neg_idx, len(neg_idx))])
        samples.append(fast_threshold_metrics(y_true[idx], probabilities[idx]))
    frame = pd.DataFrame(samples)
    return {m: (frame[m].quantile(0.025), frame[m].quantile(0.975)) for m in frame}


def cv_summary(cv_results: dict, index: int | None = None) -> dict:
    """Mean and SD of every CV metric (train and test folds) for one configuration."""
    out = {}
    for name in SCORING:
        for part in ("test", "train"):
            key_mean, key_sd = f"mean_{part}_{name}", f"std_{part}_{name}"
            if key_mean in cv_results:   # RandomizedSearchCV layout
                mean, sd = cv_results[key_mean][index], cv_results[key_sd][index]
            else:                        # cross_validate layout
                values = cv_results[f"{part}_{name}"]
                mean, sd = np.mean(values), np.std(values)
            sign = -1 if name.startswith("neg_") else 1
            label = name.replace("neg_", "")
            out[f"cv_{part}_{label}_mean"] = sign * mean
            out[f"cv_{part}_{label}_sd"] = sd
    return out


# --------------------------------------------------------------------------- #
# Experiment for one split
# --------------------------------------------------------------------------- #
def run_split(split_name: str, test_size: float, X: pd.DataFrame, y: pd.Series) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_SEED)
    LOGGER.info("[%s] train=%d (pos %.3f)  test=%d (pos %.3f)", split_name,
                len(y_train), y_train.mean(), len(y_test), y_test.mean())

    pipelines = build_pipelines()
    results = dict(split=split_name, n_train=len(y_train), n_test=len(y_test),
                   models={}, search_tables={}, y_test=y_test, X_test=X_test,
                   X_train=X_train, y_train=y_train)

    for model_name, pipeline in pipelines.items():
        start = time.perf_counter()
        if model_name in SEARCH_SPACES:
            search = RandomizedSearchCV(
                pipeline, SEARCH_SPACES[model_name], n_iter=N_CONFIGURATIONS,
                scoring=SCORING, refit=PRIMARY_METRIC, cv=make_cv(),
                random_state=RANDOM_SEED, return_train_score=True, n_jobs=N_JOBS,
                error_score="raise")
            search.fit(X_train, y_train)
            fitted = search.best_estimator_
            best_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
            cv_stats = cv_summary(search.cv_results_, search.best_index_)
            table = pd.DataFrame(search.cv_results_)
            keep = [c for c in table if c.startswith("param_")] + [
                "mean_test_roc_auc", "std_test_roc_auc", "mean_train_roc_auc",
                "mean_test_balanced_accuracy", "mean_test_f1", "mean_fit_time",
                "rank_test_roc_auc"]
            table = table[keep].rename(columns=lambda c: c.replace("param_clf__", ""))
            table["train_cv_gap_auc"] = table["mean_train_roc_auc"] - table["mean_test_roc_auc"]
            results["search_tables"][model_name] = table
        else:
            # Baselines are not tuned; CV with the same folds for a like-for-like comparison.
            cv_out = cross_validate(pipeline, X_train, y_train, cv=make_cv(), scoring=SCORING,
                                    return_train_score=True, n_jobs=N_JOBS)
            fitted = clone(pipeline).fit(X_train, y_train)
            best_params = {}
            cv_stats = cv_summary(cv_out)
        elapsed = time.perf_counter() - start

        train_proba = fitted.predict_proba(X_train)[:, 1]
        test_proba = fitted.predict_proba(X_test)[:, 1]
        holdout = threshold_metrics(y_test, test_proba)
        results["models"][model_name] = dict(
            estimator=fitted, best_params=best_params, cv=cv_stats,
            train_metrics=threshold_metrics(y_train, train_proba),
            holdout=holdout, holdout_ci=bootstrap_confidence_intervals(y_test, test_proba),
            test_proba=test_proba, seconds=elapsed)
        LOGGER.info("[%s] %-20s CV AUC %.3f ± %.3f | holdout AUC %.3f | %.1fs",
                    split_name, model_name, cv_stats["cv_test_roc_auc_mean"],
                    cv_stats["cv_test_roc_auc_sd"], holdout["roc_auc"], elapsed)
    return results


def run_validation_curves(split_result: dict) -> pd.DataFrame:
    """Sweep complexity parameters around the tuned models (training data only)."""
    rows = []
    for model_name, grids in VALIDATION_CURVES.items():
        tuned = split_result["models"][model_name]["estimator"]
        for param, values in grids.items():
            train_scores, cv_scores = validation_curve(
                clone(tuned), split_result["X_train"], split_result["y_train"],
                param_name=param, param_range=values, cv=make_cv(),
                scoring=PRIMARY_METRIC, n_jobs=N_JOBS)
            for value, tr, va in zip(values, train_scores, cv_scores):
                rows.append(dict(split=split_result["split"], model=model_name,
                                 parameter=param.replace("clf__", ""),
                                 value="None" if value is None else value,
                                 train_mean=tr.mean(), train_sd=tr.std(),
                                 cv_mean=va.mean(), cv_sd=va.std()))
    return pd.DataFrame(rows)


def run_repeated_splits(all_results: list[dict], X: pd.DataFrame, y: pd.Series,
                        retune: bool = False) -> pd.DataFrame:
    """Sensitivity analysis: is the 80:20 vs 70:30 difference real or test-set noise?

    The seed-42 comparison uses a different test set for each ratio, so a
    difference mixes the effect of training size with the luck of which
    patients were held out. Here each ratio is re-split with 20 other seeds and
    the model is refitted with that ratio's tuned hyperparameters (no
    re-tuning, to keep the cost low). Caveat: hyperparameters were chosen on
    the seed-42 training set, which overlaps the new test sets, so absolute
    values are slightly optimistic; the comparison between ratios is what matters.
    """
    rows = []
    for res in all_results:
        test_size = TEST_SIZES[res["split"]]
        for seed in REPEATED_SPLIT_SEEDS:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=test_size, stratify=y, random_state=seed)
            fresh = build_pipelines()
            for model_name in ("Logistic regression", "Random Forest", "XGBoost"):
                model = fresh[model_name]
                if retune and model_name in SEARCH_SPACES:
                    # Unbiased variant: repeat the full 10-configuration search
                    # on this re-split's own training data.
                    model = RandomizedSearchCV(
                        model, SEARCH_SPACES[model_name], n_iter=N_CONFIGURATIONS,
                        scoring=PRIMARY_METRIC, cv=make_cv(), random_state=RANDOM_SEED,
                        n_jobs=N_JOBS)
                else:
                    params = res["models"][model_name]["best_params"]
                    if params:
                        model.set_params(**{f"clf__{k}": v for k, v in params.items()})
                model.fit(X_tr, y_tr)
                proba = model.predict_proba(X_te)[:, 1]
                rows.append(dict(split=res["split"], seed=seed, model=model_name,
                                 n_train=len(y_tr), retuned=bool(retune),
                                 **threshold_metrics(y_te, proba)))
    return pd.DataFrame(rows)


def plot_repeated_splits(repeated: pd.DataFrame, output_dir: Path) -> None:
    metrics = [("roc_auc", "ROC-AUC"), ("balanced_accuracy", "Balanced accuracy"),
               ("f1", "F1")]
    models = ["Logistic regression", "Random Forest", "XGBoost"]
    splits = list(TEST_SIZES)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    rng = np.random.default_rng(RANDOM_SEED)
    for ax, (metric, label) in zip(axes, metrics):
        for m_i, model_name in enumerate(models):
            for s_i, split in enumerate(splits):
                vals = repeated[(repeated.model == model_name) &
                                (repeated.split == split)][metric].to_numpy()
                x = m_i * 3 + s_i
                ax.scatter(x + rng.uniform(-0.18, 0.18, len(vals)), vals, s=14,
                           color=MODEL_COLORS[model_name], alpha=0.35 if s_i else 0.8,
                           edgecolor="none")
                ax.errorbar(x, vals.mean(), yerr=vals.std(), fmt="_", color=TEXT_PRIMARY,
                            markersize=18, capsize=3, linewidth=1.4)
        ax.set_xticks([m * 3 + s for m in range(3) for s in range(2)],
                      [f"{sp}" for _ in models for sp in splits], fontsize=8.5)
        for m_i, model_name in enumerate(models):
            ax.text(m_i * 3 + 0.5, -0.16, model_name, transform=ax.get_xaxis_transform(),
                    ha="center", fontsize=9, color=TEXT_PRIMARY)
        ax.set_ylabel(f"Holdout {label}")
        ax.set_title(label)
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"Split-ratio sensitivity: {len(REPEATED_SPLIT_SEEDS)} stratified re-splits "
                 "per ratio (tuned hyperparameters fixed; bar = mean ± SD)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig14_split_ratio_sensitivity")


# --------------------------------------------------------------------------- #
# Reporting tables
# --------------------------------------------------------------------------- #
def make_tables(all_results: list[dict]) -> dict[str, pd.DataFrame]:
    params_rows, cv_rows, holdout_rows, fit_rows = [], [], [], []
    for res in all_results:
        for model_name, info in res["models"].items():
            if info["best_params"]:
                params_rows.append(dict(split=res["split"], model=model_name,
                                        **{k: (round(v, 4) if isinstance(v, float) else v)
                                           for k, v in info["best_params"].items()}))
            cv = info["cv"]
            cv_rows.append(dict(
                split=res["split"], model=model_name,
                **{m: f"{cv[f'cv_test_{m}_mean']:.3f} ± {cv[f'cv_test_{m}_sd']:.3f}"
                   for m in ("roc_auc", "average_precision", "balanced_accuracy",
                             "f1", "recall", "precision", "brier")},
                train_fold_roc_auc=f"{cv['cv_train_roc_auc_mean']:.3f}"))
            ho, ci = info["holdout"], info["holdout_ci"]
            holdout_rows.append(dict(
                split=res["split"], model=model_name, n_test=res["n_test"],
                **{m: f"{ho[m]:.3f} [{ci[m][0]:.3f}, {ci[m][1]:.3f}]"
                   for m in ("roc_auc", "average_precision", "balanced_accuracy",
                             "f1", "recall", "specificity", "precision", "accuracy",
                             "brier")}))
            fit_rows.append(dict(
                split=res["split"], model=model_name,
                train_auc_full_fit=round(info["train_metrics"]["roc_auc"], 3),
                cv_auc=round(cv["cv_test_roc_auc_mean"], 3),
                holdout_auc=round(ho["roc_auc"], 3),
                train_minus_cv=round(info["train_metrics"]["roc_auc"] - cv["cv_test_roc_auc_mean"], 3),
                cv_minus_holdout=round(cv["cv_test_roc_auc_mean"] - ho["roc_auc"], 3),
                tuning_seconds=round(info["seconds"], 1)))
    return dict(selected_hyperparameters=pd.DataFrame(params_rows),
                cv_scores=pd.DataFrame(cv_rows),
                holdout_results=pd.DataFrame(holdout_rows),
                overfitting_summary=pd.DataFrame(fit_rows))


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_search_results(all_results: list[dict], output_dir: Path) -> None:
    """Train vs CV ROC-AUC for each of the 10 sampled configurations."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True)
    for row, res in enumerate(all_results):
        for col, model_name in enumerate(SEARCH_SPACES):
            ax = axes[row, col]
            table = res["search_tables"][model_name].sort_values(
                "mean_test_roc_auc").reset_index(drop=True)
            y_pos = np.arange(len(table))
            ax.hlines(y_pos, table["mean_test_roc_auc"], table["mean_train_roc_auc"],
                      color="#cfcfcf", linewidth=2, zorder=1)
            ax.errorbar(table["mean_test_roc_auc"], y_pos, xerr=table["std_test_roc_auc"],
                        fmt="o", color=CV_COLOR, markersize=7, capsize=2,
                        label="CV (mean ± SD)", zorder=3)
            ax.scatter(table["mean_train_roc_auc"], y_pos, color=TRAIN_COLOR, s=45,
                       label="Training folds", zorder=3)
            best = table.index[table["rank_test_roc_auc"] == 1][0]
            ax.axhspan(best - 0.45, best + 0.45, color="#fff1e8", zorder=0)
            ax.text(0.995, best, "selected", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=8, color=TEXT_SECONDARY)
            ax.set_yticks(y_pos, [f"cfg {i + 1}" for i in y_pos])
            ax.set_xlim(0.70, 1.005)
            ax.set_xlabel("ROC-AUC")
            ax.set_title(f"{model_name} — {res['split']} split")
            ax.grid(axis="y", visible=False)
            if row == 0 and col == 0:
                ax.legend(loc="lower left", fontsize=8.5)
    fig.suptitle("Hyperparameter search: training vs cross-validated ROC-AUC "
                 "(10 configurations, sorted by CV score; grey bar = generalisation gap)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig8_search_train_vs_cv")


def plot_validation_curves(curves: pd.DataFrame, output_dir: Path) -> None:
    combos = [(m, p.replace("clf__", "")) for m, g in VALIDATION_CURVES.items() for p in g]
    splits = list(TEST_SIZES)
    fig, axes = plt.subplots(len(splits), len(combos), figsize=(17, 7.5), sharey=True)
    for r, split in enumerate(splits):
        for c, (model, param) in enumerate(combos):
            ax = axes[r, c]
            sub = curves[(curves.split == split) & (curves.model == model) &
                         (curves.parameter == param)]
            x = np.arange(len(sub))
            for prefix, color, label in (("train", TRAIN_COLOR, "Training folds"),
                                         ("cv", CV_COLOR, "Validation folds")):
                ax.plot(x, sub[f"{prefix}_mean"], marker="o", color=color, linewidth=2,
                        markersize=5, label=label)
                ax.fill_between(x, sub[f"{prefix}_mean"] - sub[f"{prefix}_sd"],
                                sub[f"{prefix}_mean"] + sub[f"{prefix}_sd"],
                                color=color, alpha=0.15, linewidth=0)
            best = int(np.argmax(sub["cv_mean"].to_numpy()))
            ax.scatter([best], [sub["cv_mean"].iloc[best]], s=110, facecolor="none",
                       edgecolor=TEXT_PRIMARY, linewidth=1.3, zorder=4)
            ax.set_xticks(x, sub["value"].astype(str), fontsize=8)
            ax.set_xlabel(param)
            ax.set_title(f"{model} ({split})", fontsize=10)
            if c == 0:
                ax.set_ylabel("ROC-AUC (5-fold CV)")
            if r == 0 and c == 0:
                ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("Validation curves: model complexity vs ROC-AUC (other hyperparameters "
                 "fixed at tuned values; circle = best validation score)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig9_validation_curves")


def plot_roc_pr(all_results: list[dict], output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 10.5))
    for row, res in enumerate(all_results):
        ax_roc, ax_pr = axes[row]
        y_test = res["y_test"]
        prevalence = y_test.mean()
        for model_name in ("Logistic regression", "Random Forest", "XGBoost"):
            proba = res["models"][model_name]["test_proba"]
            fpr, tpr, _ = roc_curve(y_test, proba)
            prec, rec, _ = precision_recall_curve(y_test, proba)
            ho = res["models"][model_name]["holdout"]
            ax_roc.plot(fpr, tpr, color=MODEL_COLORS[model_name], linewidth=2,
                        label=f"{model_name} (AUC {ho['roc_auc']:.3f})")
            ax_pr.plot(rec, prec, color=MODEL_COLORS[model_name], linewidth=2,
                       label=f"{model_name} (AP {ho['average_precision']:.3f})")
        ax_roc.plot([0, 1], [0, 1], color="#9c9c9c", linestyle="--", linewidth=1,
                    label="Dummy / chance (AUC 0.500)")
        ax_pr.axhline(prevalence, color="#9c9c9c", linestyle="--", linewidth=1,
                      label=f"Dummy / prevalence (AP {prevalence:.3f})")
        ax_roc.set(xlabel="False positive rate (1 − specificity)",
                   ylabel="True positive rate (sensitivity)", xlim=(0, 1), ylim=(0, 1.01))
        ax_pr.set(xlabel="Recall (sensitivity)", ylabel="Precision", xlim=(0, 1),
                  ylim=(0, 1.01))
        ax_roc.set_title(f"({'ac'[row]}) ROC curve — {res['split']} holdout (n={res['n_test']})")
        ax_pr.set_title(f"({'bd'[row]}) Precision–recall — {res['split']} holdout")
        ax_roc.legend(loc="lower right", fontsize=8.5)
        ax_pr.legend(loc="lower left", fontsize=8.5)
        ax_roc.set_aspect("equal")
    fig.tight_layout()
    save_figure(fig, output_dir, "fig10_holdout_roc_pr")


def plot_metric_comparison(all_results: list[dict], output_dir: Path) -> None:
    metrics = ["roc_auc", "average_precision", "balanced_accuracy", "f1", "recall",
               "specificity"]
    metric_labels = ["ROC-AUC", "PR-AUC (AP)", "Balanced accuracy", "F1", "Recall",
                     "Specificity"]
    models = ["Dummy (prior)", "Logistic regression", "Random Forest", "XGBoost"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    offsets = np.linspace(-0.27, 0.27, len(models))
    for ax, res in zip(axes, all_results):
        for off, model_name in zip(offsets, models):
            info = res["models"][model_name]
            vals = np.array([info["holdout"][m] for m in metrics])
            lo = vals - np.array([info["holdout_ci"][m][0] for m in metrics])
            hi = np.array([info["holdout_ci"][m][1] for m in metrics]) - vals
            y = np.arange(len(metrics)) + off
            ax.errorbar(vals, y, xerr=[lo, hi], fmt="o", color=MODEL_COLORS[model_name],
                        markersize=6, capsize=2, linewidth=1.4, label=model_name)
        ax.set_yticks(range(len(metrics)), metric_labels)
        ax.invert_yaxis()
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("Holdout score (95% stratified bootstrap CI)")
        ax.set_title(f"{res['split']} split — test n = {res['n_test']}")
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="lower left", fontsize=8.5)
    fig.suptitle(f"Holdout performance (threshold = {DECISION_THRESHOLD}; Dummy predicts "
                 "the majority class, so its recall/F1 are 0)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig11_holdout_metric_comparison")


def plot_confusion_matrices(all_results: list[dict], output_dir: Path) -> None:
    models = ["Logistic regression", "Random Forest", "XGBoost"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#9dc8f7", "#1757ac"])
    for r, res in enumerate(all_results):
        for c, model_name in enumerate(models):
            ax = axes[r, c]
            pred = (res["models"][model_name]["test_proba"] >= DECISION_THRESHOLD).astype(int)
            cm = confusion_matrix(res["y_test"], pred, labels=[0, 1])
            row_pct = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(row_pct, cmap=cmap, vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]}\n({100 * row_pct[i, j]:.0f}%)",
                            ha="center", va="center", fontsize=11,
                            color="white" if row_pct[i, j] > 0.6 else TEXT_PRIMARY)
            ax.set_xticks([0, 1], ["Pred. 0", "Pred. 1"])
            ax.set_yticks([0, 1], ["True 0", "True 1"])
            ax.grid(False)
            ax.set_title(f"{model_name} ({res['split']})", fontsize=10)
    fig.suptitle("Holdout confusion matrices (counts and row %)", x=0.01, ha="left")
    fig.tight_layout()
    save_figure(fig, output_dir, "fig12_confusion_matrices")


def plot_permutation_importance(res: dict, output_dir: Path) -> pd.DataFrame:
    """Permutation importance on the holdout set (drop in ROC-AUC), original features."""
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    for ax, model_name in zip(axes, ("Random Forest", "XGBoost")):
        pi = permutation_importance(res["models"][model_name]["estimator"], res["X_test"],
                                    res["y_test"], scoring="roc_auc", n_repeats=30,
                                    random_state=RANDOM_SEED, n_jobs=N_JOBS)
        frame = pd.DataFrame(dict(feature=FEATURE_COLUMNS, mean=pi.importances_mean,
                                  sd=pi.importances_std)).sort_values("mean")
        frame["model"], frame["split"] = model_name, res["split"]
        rows.append(frame)
        y = np.arange(len(frame))
        ax.barh(y, frame["mean"], xerr=frame["sd"], color=MODEL_COLORS[model_name],
                height=0.65, error_kw=dict(ecolor="#666666", capsize=2, linewidth=1))
        ax.set_yticks(y, [SHORT_LABELS[f] for f in frame["feature"]])
        ax.axvline(0, color="#9c9c9c", linewidth=1)
        ax.set_xlabel("Mean decrease in holdout ROC-AUC (± SD, 30 repeats)")
        ax.set_title(f"{model_name} — {res['split']} split")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Permutation feature importance on the holdout set", x=0.01, ha="left")
    fig.tight_layout()
    save_figure(fig, output_dir, f"fig13_permutation_importance_{res['split'].replace(':', '_')}")
    return pd.concat(rows)


# =========================================================================== #
# STAGE 3 - EVALUATION, STATISTICAL COMPARISON AND DIAGNOSTICS
# =========================================================================== #

EVAL_MODELS = ["Logistic regression", "Random Forest", "XGBoost"]
ALL_MODELS = ["Dummy (prior)"] + EVAL_MODELS
REPORT_METRICS = ["accuracy", "precision", "recall", "specificity", "f1",
                  "balanced_accuracy", "roc_auc", "average_precision", "brier"]
METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
                 "specificity": "Specificity", "f1": "F1", "balanced_accuracy":
                 "Balanced accuracy", "roc_auc": "ROC-AUC", "average_precision":
                 "Average precision", "brier": "Brier score"}
MAX_TREES = 1000           # RF convergence sweep
MAX_BOOST_ROUNDS = 1000    # XGBoost convergence sweep
TARGET_SENSITIVITY = 0.85  # screening operating point (chosen on training OOF only)
N_BOOT_DIFF = 2000


# --------------------------------------------------------------------------- #
# Statistical tests
# --------------------------------------------------------------------------- #
def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def delong_test(y_true, scores_a, scores_b) -> tuple[float, float, float]:
    """Paired DeLong test for two correlated ROC-AUCs (Sun & Xu fast algorithm).

    Returns (auc_a - auc_b, z, two-sided p)."""
    y_true = np.asarray(y_true)
    pos, neg = y_true == 1, y_true == 0
    m, n = pos.sum(), neg.sum()
    aucs, v01, v10 = [], [], []
    for s in (np.asarray(scores_a), np.asarray(scores_b)):
        tx, ty, tz = _midrank(s[pos]), _midrank(s[neg]), _midrank(np.concatenate([s[pos], s[neg]]))
        aucs.append(tz[:m].sum() / (m * n) - (m + 1) / (2 * n))
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    sx, sy = np.cov(np.vstack(v01)), np.cov(np.vstack(v10))
    contrast = np.array([1, -1])
    var = contrast @ (sx / m + sy / n) @ contrast
    diff = aucs[0] - aucs[1]
    if var <= 0:
        return diff, 0.0, 1.0
    z = diff / np.sqrt(var)
    return diff, z, 2 * stats.norm.sf(abs(z))


def mcnemar_exact(y_true, pred_a, pred_b) -> tuple[int, int, float]:
    """Exact McNemar test on discordant correct/incorrect predictions."""
    correct_a, correct_b = pred_a == y_true, pred_b == y_true
    b = int((correct_a & ~correct_b).sum())   # A right, B wrong
    c = int((~correct_a & correct_b).sum())   # A wrong, B right
    p = 1.0 if b + c == 0 else stats.binomtest(min(b, c), b + c, 0.5).pvalue
    return b, c, p


def paired_bootstrap_difference(y_true, proba_a, proba_b, n_boot=N_BOOT_DIFF,
                                seed=RANDOM_SEED) -> dict:
    """95% CI of metric(A) - metric(B), resampling the same test records for both."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true)
    pos_idx, neg_idx = np.where(y == 1)[0], np.where(y == 0)[0]
    diffs = {m: [] for m in ("roc_auc", "average_precision", "balanced_accuracy",
                              "f1", "recall")}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos_idx, len(pos_idx)),
                              rng.choice(neg_idx, len(neg_idx))])
        ma, mb = fast_threshold_metrics(y[idx], proba_a[idx]), fast_threshold_metrics(y[idx], proba_b[idx])
        for metric in diffs:
            diffs[metric].append(ma[metric] - mb[metric])
    return {m: (np.mean(v), np.quantile(v, 0.025), np.quantile(v, 0.975),
                float(np.mean(np.asarray(v) <= 0))) for m, v in diffs.items()}


def corrected_resampled_ttest(diffs: np.ndarray, n_train: int, n_test: int) -> tuple[float, float]:
    """Nadeau & Bengio (2003) corrected t-test for repeated random splits.

    The naive t-test treats the 20 splits as independent, but their training sets
    overlap heavily; the (1/J + n_test/n_train) correction inflates the variance."""
    j = len(diffs)
    var = np.var(diffs, ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = diffs.mean() / np.sqrt((1 / j + n_test / n_train) * var)
    return t, 2 * stats.t.sf(abs(t), df=j - 1)


# --------------------------------------------------------------------------- #
# 1-2. Holdout metrics and paired tests
# --------------------------------------------------------------------------- #
def holdout_metric_table(results: list[dict]) -> pd.DataFrame:
    rows = []
    for res in results:
        for model_name in ALL_MODELS:
            info = res["models"][model_name]
            row = dict(split=res["split"], model=model_name, n_test=res["n_test"])
            for metric in REPORT_METRICS:
                lo, hi = info["holdout_ci"][metric]
                row[metric] = info["holdout"][metric]
                row[f"{metric}_ci"] = f"[{lo:.3f}, {hi:.3f}]"
            rows.append(row)
    return pd.DataFrame(rows)


def paired_holdout_tests(results: list[dict]) -> pd.DataFrame:
    rows = []
    pairs = [("XGBoost", "Random Forest"), ("Random Forest", "Logistic regression"),
             ("XGBoost", "Logistic regression")]
    for res in results:
        y = res["y_test"].to_numpy()
        for a, b in pairs:
            pa, pb = res["models"][a]["test_proba"], res["models"][b]["test_proba"]
            diff, z, p_delong = delong_test(y, pa, pb)
            n_ab, n_ba, p_mcnemar = mcnemar_exact(y, (pa >= .5).astype(int), (pb >= .5).astype(int))
            boot = paired_bootstrap_difference(y, pa, pb)
            rows.append(dict(
                split=res["split"], comparison=f"{a} − {b}",
                auc_diff=round(diff, 4), delong_z=round(z, 2), delong_p=round(p_delong, 3),
                auc_diff_95ci=f"[{boot['roc_auc'][1]:.3f}, {boot['roc_auc'][2]:.3f}]",
                ap_diff=round(boot["average_precision"][0], 4),
                ap_diff_95ci=f"[{boot['average_precision'][1]:.3f}, {boot['average_precision'][2]:.3f}]",
                bal_acc_diff_95ci=f"[{boot['balanced_accuracy'][1]:.3f}, {boot['balanced_accuracy'][2]:.3f}]",
                recall_diff_95ci=f"[{boot['recall'][1]:.3f}, {boot['recall'][2]:.3f}]",
                mcnemar_A_right_B_wrong=n_ab, mcnemar_A_wrong_B_right=n_ba,
                mcnemar_p=round(p_mcnemar, 3)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 3. Generalisation across repeated splits
# --------------------------------------------------------------------------- #
def repeated_split_tests(repeated: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n_total = len(X)
    for split, test_size in TEST_SIZES.items():
        n_test = int(np.ceil(n_total * test_size))   # sklearn rounds the test size up
        n_train = n_total - n_test
        sub = repeated[repeated.split == split]
        for metric in ("roc_auc", "average_precision", "balanced_accuracy", "recall"):
            wide = sub.pivot(index="seed", columns="model", values=metric)
            for a, b in [("XGBoost", "Random Forest"), ("Random Forest", "Logistic regression"),
                         ("XGBoost", "Logistic regression")]:
                d = (wide[a] - wide[b]).to_numpy()
                t, p = corrected_resampled_ttest(d, n_train, n_test)
                naive_p = stats.ttest_1samp(d, 0).pvalue
                rows.append(dict(scope=f"models within {split}", metric=metric,
                                 comparison=f"{a} − {b}", mean_diff=round(d.mean(), 4),
                                 sd_diff=round(d.std(ddof=1), 4),
                                 wins_A=f"{int((d > 0).sum())}/{len(d)}",
                                 corrected_t=round(t, 2), corrected_p=round(p, 3),
                                 naive_p=round(naive_p, 4)))
    for model_name in EVAL_MODELS:
        for metric in ("roc_auc", "average_precision", "balanced_accuracy", "recall"):
            a = repeated[(repeated.model == model_name) & (repeated.split == "80:20")][metric]
            b = repeated[(repeated.model == model_name) & (repeated.split == "70:30")][metric]
            t, p = stats.ttest_ind(a, b, equal_var=False)
            rows.append(dict(scope="80:20 vs 70:30", metric=metric, comparison=model_name,
                             mean_diff=round(a.mean() - b.mean(), 4), sd_diff=np.nan,
                             wins_A="", corrected_t=round(t, 2), corrected_p=round(p, 3),
                             naive_p=np.nan))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 4. Convergence diagnostics (training split only)
# --------------------------------------------------------------------------- #
def _fold_preprocess(X_tr, X_va):
    """Imputer fitted on the fold's training part only (same as the pipeline)."""
    imputer = build_model_preprocessor(scale=False)
    return imputer.fit_transform(X_tr), imputer.transform(X_va)


def rf_convergence(res: dict) -> pd.DataFrame:
    """ROC-AUC and log-loss vs number of trees: fit MAX_TREES once per fold and
    average the first k trees' probabilities (identical to fitting k trees with
    the same random state, because trees are grown independently)."""
    params = res["models"]["Random Forest"]["best_params"]
    X, y = res["X_train"], res["y_train"].to_numpy()
    checkpoints = np.unique(np.r_[1, 2, 5, np.linspace(10, MAX_TREES, 100).astype(int)])
    rows = []
    for fold, (tr, va) in enumerate(make_cv().split(X, y)):
        X_tr, X_va = _fold_preprocess(X.iloc[tr], X.iloc[va])
        rf = clone(res["models"]["Random Forest"]["estimator"].named_steps["clf"])
        rf.set_params(n_estimators=MAX_TREES, oob_score=False, n_jobs=N_JOBS)
        rf.fit(X_tr, y[tr])
        per_tree_tr = np.stack([t.predict_proba(X_tr.astype(np.float32))[:, 1] for t in rf.estimators_])
        per_tree_va = np.stack([t.predict_proba(X_va.astype(np.float32))[:, 1] for t in rf.estimators_])
        cum_tr = np.cumsum(per_tree_tr, axis=0) / np.arange(1, MAX_TREES + 1)[:, None]
        cum_va = np.cumsum(per_tree_va, axis=0) / np.arange(1, MAX_TREES + 1)[:, None]
        for k in checkpoints:
            p_tr, p_va = np.clip(cum_tr[k - 1], 1e-6, 1 - 1e-6), np.clip(cum_va[k - 1], 1e-6, 1 - 1e-6)
            rows.append(dict(split=res["split"], fold=fold, n_trees=k,
                             train_auc=roc_auc_score(y[tr], p_tr), val_auc=roc_auc_score(y[va], p_va),
                             train_logloss=log_loss(y[tr], p_tr), val_logloss=log_loss(y[va], p_va)))
    frame = pd.DataFrame(rows)
    frame.attrs["tuned"] = params["n_estimators"]
    return frame


def xgb_convergence(res: dict) -> pd.DataFrame:
    """Training/validation ROC-AUC and log-loss at every boosting iteration."""
    tuned = res["models"]["XGBoost"]["estimator"].named_steps["clf"]
    X, y = res["X_train"], res["y_train"].to_numpy()
    rows = []
    for fold, (tr, va) in enumerate(make_cv().split(X, y)):
        X_tr, X_va = _fold_preprocess(X.iloc[tr], X.iloc[va])
        booster = clone(tuned)   # class weight recomputed from this fold by the wrapper
        booster.set_params(n_estimators=MAX_BOOST_ROUNDS, eval_metric=["logloss", "auc"])
        booster.fit(X_tr, y[tr], eval_set=[(X_tr, y[tr]), (X_va, y[va])], verbose=False)
        hist = booster.evals_result()
        for it in range(MAX_BOOST_ROUNDS):
            rows.append(dict(split=res["split"], fold=fold, iteration=it + 1,
                             train_auc=hist["validation_0"]["auc"][it],
                             val_auc=hist["validation_1"]["auc"][it],
                             train_logloss=hist["validation_0"]["logloss"][it],
                             val_logloss=hist["validation_1"]["logloss"][it]))
    frame = pd.DataFrame(rows)
    frame.attrs["tuned"] = tuned.get_params()["n_estimators"]
    return frame


def summarise_convergence(rf_frames, xgb_frames) -> pd.DataFrame:
    rows = []
    for name, frames, x in (("Random Forest", rf_frames, "n_trees"),
                            ("XGBoost", xgb_frames, "iteration")):
        for frame in frames:
            mean = frame.groupby(x)[["train_auc", "val_auc", "train_logloss", "val_logloss"]].mean()
            tuned = frame.attrs["tuned"]
            at_tuned = mean.iloc[np.argmin(np.abs(mean.index.to_numpy() - tuned))]
            best_auc_x = mean["val_auc"].idxmax()
            best_ll_x = mean["val_logloss"].idxmin()
            # smallest size whose mean validation AUC is within 0.002 of the maximum
            plateau = mean.index[mean["val_auc"] >= mean["val_auc"].max() - 0.002][0]
            rows.append(dict(
                split=frame["split"].iloc[0], model=name, tuned_size=tuned,
                val_auc_at_tuned=round(at_tuned.val_auc, 4),
                train_auc_at_tuned=round(at_tuned.train_auc, 4),
                best_val_auc=round(mean["val_auc"].max(), 4), size_at_best_val_auc=best_auc_x,
                size_within_0_002_of_best=plateau,
                min_val_logloss=round(mean["val_logloss"].min(), 4),
                size_at_min_val_logloss=best_ll_x,
                val_auc_at_max_size=round(mean["val_auc"].iloc[-1], 4),
                train_auc_at_max_size=round(mean["train_auc"].iloc[-1], 4),
                val_logloss_at_max_size=round(mean["val_logloss"].iloc[-1], 4)))
    return pd.DataFrame(rows)


def plot_convergence(rf_frames, xgb_frames, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.2))
    for r, (rf, xgb) in enumerate(zip(rf_frames, xgb_frames)):
        split = rf["split"].iloc[0]
        panels = [(rf, "n_trees", "auc", "Random Forest", "Number of trees", "ROC-AUC"),
                  (rf, "n_trees", "logloss", "Random Forest", "Number of trees", "Log-loss"),
                  (xgb, "iteration", "auc", "XGBoost", "Boosting iteration", "ROC-AUC"),
                  (xgb, "iteration", "logloss", "XGBoost", "Boosting iteration", "Log-loss")]
        for c, (frame, x, metric, model_name, xlabel, ylabel) in enumerate(panels):
            ax = axes[r, c]
            g = frame.groupby(x)
            for part, color, label in (("train", TRAIN_COLOR, "Training folds"),
                                       ("val", CV_COLOR, "Validation folds")):
                mean, sd = g[f"{part}_{metric}"].mean(), g[f"{part}_{metric}"].std()
                ax.plot(mean.index, mean, color=color, linewidth=2, label=label)
                ax.fill_between(mean.index, mean - sd, mean + sd, color=color, alpha=0.15,
                                linewidth=0)
            tuned = frame.attrs["tuned"]
            ax.axvline(tuned, color=TEXT_PRIMARY, linestyle="--", linewidth=1)
            ax.text(tuned, 0.97, f" tuned = {tuned}", transform=ax.get_xaxis_transform(), va="top",
                    fontsize=8, color=TEXT_PRIMARY)
            val_mean = g[f"val_{metric}"].mean()
            best_x = val_mean.idxmax() if metric == "auc" else val_mean.idxmin()
            ax.scatter([best_x], [val_mean.loc[best_x]], s=90, facecolor="none",
                       edgecolor=TEXT_PRIMARY, linewidth=1.3, zorder=4)
            if x == "n_trees":
                ax.set_xscale("log")
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{model_name} — {ylabel} ({split})", fontsize=10)
            if metric == "auc":
                ax.set_ylim(0.75, 1.005)
            else:
                ax.set_ylim(0.2, 0.75)
            if r == 0 and c == 0:
                ax.legend(loc="center right", fontsize=8.5)
    fig.suptitle("Convergence diagnostics on the training split only (5-fold CV, mean ± SD; "
                 "circle = best validation value; dashed = tuned setting)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig15_convergence")


# --------------------------------------------------------------------------- #
# 5. Screening threshold from training OOF predictions
# --------------------------------------------------------------------------- #
def screening_threshold_analysis(results: list[dict]) -> pd.DataFrame:
    rows = []
    for res in results:
        X_tr, y_tr = res["X_train"], res["y_train"].to_numpy()
        y_te = res["y_test"].to_numpy()
        for model_name in EVAL_MODELS:
            estimator = res["models"][model_name]["estimator"]
            oof = cross_val_predict(clone(estimator), X_tr, y_tr, cv=make_cv(),
                                    method="predict_proba", n_jobs=N_JOBS)[:, 1]
            # highest threshold whose OOF sensitivity >= target (maximises specificity)
            candidates = np.unique(oof)[::-1]
            threshold = next(t for t in candidates if ((oof >= t) & (y_tr == 1)).sum()
                             / (y_tr == 1).sum() >= TARGET_SENSITIVITY)
            test_proba = res["models"][model_name]["test_proba"]
            for label, thr in (("default 0.50", 0.5), (f"OOF sens≥{TARGET_SENSITIVITY}", threshold)):
                pred = (test_proba >= thr).astype(int)
                m = threshold_metrics(y_te, test_proba, threshold=thr)
                rows.append(dict(split=res["split"], model=model_name, rule=label,
                                 threshold=round(float(thr), 3),
                                 TP=int(((pred == 1) & (y_te == 1)).sum()),
                                 FN=int(((pred == 0) & (y_te == 1)).sum()),
                                 FP=int(((pred == 1) & (y_te == 0)).sum()),
                                 TN=int(((pred == 0) & (y_te == 0)).sum()),
                                 **{k: round(m[k], 3) for k in ("recall", "specificity", "precision",
                                                                "f1", "balanced_accuracy", "accuracy")},
                                 flagged_per_100=round(100 * pred.mean(), 1)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 6. Error analysis and missing data
# --------------------------------------------------------------------------- #
def error_profiles(results: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Median feature values and missingness for TP / FN / FP / TN (threshold 0.5)."""
    profile_rows, overlap_rows = [], []
    for res in results:
        X_te, y_te = res["X_test"], res["y_test"].to_numpy()
        wrong = {}
        for model_name in EVAL_MODELS:
            pred = (res["models"][model_name]["test_proba"] >= 0.5).astype(int)
            outcome = np.select([(pred == 1) & (y_te == 1), (pred == 0) & (y_te == 1),
                                 (pred == 1) & (y_te == 0)], ["TP", "FN", "FP"], "TN")
            wrong[model_name] = {"FN": set(np.where(outcome == "FN")[0]),
                                 "FP": set(np.where(outcome == "FP")[0])}
            for group in ("TP", "FN", "FP", "TN"):
                mask = outcome == group
                sub = X_te[mask]
                row = dict(split=res["split"], model=model_name, group=group, n=int(mask.sum()),
                           mean_predicted_prob=round(res["models"][model_name]["test_proba"][mask].mean(), 3)
                           if mask.any() else np.nan,
                           pct_any_missing=round(100 * sub.isna().any(axis=1).mean(), 1) if mask.any() else np.nan)
                for col in FEATURE_COLUMNS:
                    row[f"median_{col}"] = round(sub[col].median(), 2) if mask.any() else np.nan
                profile_rows.append(row)
        for kind in ("FN", "FP"):
            sets = [wrong[m][kind] for m in EVAL_MODELS]
            overlap_rows.append(dict(split=res["split"], error=kind,
                                     **{f"n_{m}": len(wrong[m][kind]) for m in EVAL_MODELS},
                                     shared_by_all_three=len(set.intersection(*sets)),
                                     shared_RF_XGB=len(sets[1] & sets[2]),
                                     union=len(set.union(*sets))))
    return pd.DataFrame(profile_rows), pd.DataFrame(overlap_rows)


def missing_subgroup_performance(results: list[dict]) -> pd.DataFrame:
    """Holdout performance on complete vs incomplete records."""
    rows = []
    for res in results:
        X_te, y_te = res["X_test"], res["y_test"].to_numpy()
        groups = {"complete record": X_te.notna().all(axis=1).to_numpy(),
                  "≥1 missing value": X_te.isna().any(axis=1).to_numpy(),
                  "insulin observed": X_te["insulin"].notna().to_numpy(),
                  "insulin missing": X_te["insulin"].isna().to_numpy()}
        for model_name in EVAL_MODELS:
            proba = res["models"][model_name]["test_proba"]
            for name, mask in groups.items():
                if mask.sum() == 0 or len(np.unique(y_te[mask])) < 2:
                    LOGGER.warning("Subgroup '%s' (%s) has one class only; skipped", name, res["split"])
                    continue
                m = threshold_metrics(y_te[mask], proba[mask])
                rows.append(dict(split=res["split"], model=model_name, subgroup=name,
                                 n=int(mask.sum()), prevalence=round(y_te[mask].mean(), 3),
                                 roc_auc=round(m["roc_auc"], 3),
                                 balanced_accuracy=round(m["balanced_accuracy"], 3),
                                 recall=round(m["recall"], 3), specificity=round(m["specificity"], 3)))
    return pd.DataFrame(rows)


def imputation_sensitivity(results: list[dict]) -> pd.DataFrame:
    """CV on the training split only: does the imputation strategy matter?"""
    strategies = {
        "median + indicators (used)": lambda: SimpleImputer(strategy="median", add_indicator=True),
        "median, no indicators": lambda: SimpleImputer(strategy="median"),
        "iterative (MICE-style) + indicators": lambda: IterativeImputer(
            max_iter=10, random_state=RANDOM_SEED, add_indicator=True),
    }
    rows = []
    for res in results:
        for model_name in ("Random Forest", "XGBoost"):
            tuned_clf = res["models"][model_name]["estimator"].named_steps["clf"]
            for strat_name, factory in strategies.items():
                pipe = Pipeline([("prep", factory()), ("clf", clone(tuned_clf))])
                scores = cross_validate(pipe, res["X_train"], res["y_train"],
                                                    cv=make_cv(), scoring=["roc_auc", "average_precision"],
                                                    n_jobs=N_JOBS)
                rows.append(dict(split=res["split"], model=model_name, imputation=strat_name,
                                 cv_roc_auc=f"{scores['test_roc_auc'].mean():.3f} ± {scores['test_roc_auc'].std():.3f}",
                                 cv_ap=f"{scores['test_average_precision'].mean():.3f} ± "
                                       f"{scores['test_average_precision'].std():.3f}"))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figures specific to stage 3
# --------------------------------------------------------------------------- #
def plot_all_metrics(table: pd.DataFrame, output_dir: Path) -> None:
    metrics = ["accuracy", "precision", "recall", "f1", "balanced_accuracy", "roc_auc",
               "average_precision"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
    offsets = np.linspace(-0.27, 0.27, len(ALL_MODELS))
    for ax, split in zip(axes, TEST_SIZES):
        sub = table[table.split == split].set_index("model")
        for off, model_name in zip(offsets, ALL_MODELS):
            vals = np.array([sub.loc[model_name, m] for m in metrics])
            cis = [sub.loc[model_name, f"{m}_ci"].strip("[]").split(", ") for m in metrics]
            lo = vals - np.array([float(c[0]) for c in cis])
            hi = np.array([float(c[1]) for c in cis]) - vals
            lo, hi = np.clip(lo, 0, None), np.clip(hi, 0, None)  # CI strings are rounded
            ax.errorbar(vals, np.arange(len(metrics)) + off, xerr=[lo, hi], fmt="o",
                        color=MODEL_COLORS[model_name], markersize=6, capsize=2,
                        linewidth=1.3, label=model_name)
        ax.set_yticks(range(len(metrics)), [METRIC_LABELS[m] for m in metrics])
        ax.invert_yaxis()
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("Holdout score (95% stratified bootstrap CI)")
        ax.set_title(f"{split} split (test n = {int(sub['n_test'].iloc[0])})")
        ax.grid(axis="y", visible=False)
    axes[1].legend(loc="lower left", fontsize=8.5)
    fig.suptitle("Holdout evaluation of all classifiers (threshold 0.5). Note: the Dummy's "
                 "65% accuracy shows why accuracy is uninformative here",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig16_all_metrics_holdout")


def plot_repeated_differences(repeated: pd.DataFrame, output_dir: Path) -> None:
    """Distribution of paired per-split differences in ROC-AUC and recall."""
    pairs = [("XGBoost", "Random Forest"), ("Random Forest", "Logistic regression"),
             ("XGBoost", "Logistic regression")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    rng = np.random.default_rng(RANDOM_SEED)
    for ax, metric in zip(axes, ("roc_auc", "balanced_accuracy")):
        labels = []
        for i, (a, b) in enumerate(pairs):
            for j, split in enumerate(TEST_SIZES):
                wide = repeated[repeated.split == split].pivot(index="seed", columns="model",
                                                               values=metric)
                d = (wide[a] - wide[b]).to_numpy()
                y = i * 2.6 + j
                ax.scatter(d, y + rng.uniform(-0.18, 0.18, len(d)), s=16,
                           color=MODEL_COLORS[a], alpha=0.85 if j == 0 else 0.4, edgecolor="none")
                ax.errorbar(d.mean(), y, xerr=d.std(ddof=1), fmt="|", color=TEXT_PRIMARY,
                            markersize=16, capsize=3, linewidth=1.4)
                labels.append((y, f"{a} − {b}\n({split})"))
        ax.axvline(0, color="#9c9c9c", linewidth=1)
        ax.set_yticks([l[0] for l in labels], [l[1] for l in labels], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel(f"Paired difference in holdout {METRIC_LABELS[metric]} (per re-split)")
        ax.set_title(METRIC_LABELS[metric])
        ax.grid(axis="y", visible=False)
    fig.suptitle("Model differences over 20 stratified re-splits per ratio "
                 "(dot = one split; bar = mean ± SD; 0 = no difference)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig17_repeated_split_differences")


def plot_probability_distributions(results: list[dict], screening: pd.DataFrame,
                                   output_dir: Path) -> None:
    """Predicted probabilities by true class: where FPs and FNs come from."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
    bins = np.linspace(0, 1, 26)
    for r, res in enumerate(results):
        y = res["y_test"].to_numpy()
        for c, model_name in enumerate(EVAL_MODELS):
            ax = axes[r, c]
            proba = res["models"][model_name]["test_proba"]
            for cls, name in ((0, "Non-diabetic"), (1, "Diabetic")):
                ax.hist(proba[y == cls], bins=bins, color=CLASS_COLORS[cls], alpha=0.55,
                        label=f"True {name} (n={int((y == cls).sum())})", edgecolor="white",
                        linewidth=0.5)
            thr = screening[(screening.split == res["split"]) & (screening.model == model_name)
                            & (screening.rule != "default 0.50")]["threshold"].iloc[0]
            ax.axvline(0.5, color=TEXT_PRIMARY, linewidth=1.2)
            ax.axvline(thr, color=TEXT_PRIMARY, linewidth=1.2, linestyle="--")
            ax.text(0.5, 0.97, " 0.5", transform=ax.get_xaxis_transform(), fontsize=8, va="top")
            ax.text(thr, 0.88, f" {thr:.2f}", transform=ax.get_xaxis_transform(), fontsize=8, va="top")
            fn = int(((proba < 0.5) & (y == 1)).sum())
            fp = int(((proba >= 0.5) & (y == 0)).sum())
            ax.set_title(f"{model_name} ({res['split']}): FN = {fn}, FP = {fp}", fontsize=10)
            ax.set_xlabel("Predicted probability of diabetes")
            ax.set_ylabel("Test records")
            if r == 0 and c == 0:
                fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2,
                           bbox_to_anchor=(0.5, -0.03), fontsize=9)
    fig.suptitle("Holdout predicted probabilities by true class (solid = 0.5 threshold; "
                 f"dashed = threshold giving ≥{TARGET_SENSITIVITY:.0%} sensitivity on training OOF)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig18_probability_distributions")




# =========================================================================== #
# ORCHESTRATION
# =========================================================================== #
def run_stage1(raw: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Cleaning summary, descriptive statistics and figures 1-7."""
    table_dir = output_dir / "tables" / "cleaning_eda"
    table_dir.mkdir(parents=True, exist_ok=True)
    cleaned, log, dup_summary, origin = clean_dataset(raw)
    by_column, overall = build_change_summary(raw, cleaned, log, dup_summary)
    class_stats = describe_by_class(cleaned)
    missing_tests = missingness_vs_outcome(cleaned)

    cleaned.to_csv(output_dir / "diabetes_cleaned.csv", index=False)
    log.cell_frame().to_csv(table_dir / "change_log_cells.csv", index=False)
    log.row_frame().to_csv(table_dir / "change_log_rows.csv", index=False)
    by_column.to_csv(table_dir / "summary_changes_by_column.csv")
    overall.to_csv(table_dir / "summary_changes_overall.csv", index=False)
    class_stats.to_csv(table_dir / "descriptive_statistics_by_class.csv", index=False)
    missing_tests.to_csv(table_dir / "missingness_vs_outcome.csv", index=False)

    plot_class_distribution(raw, cleaned, output_dir)
    plot_missingness(cleaned, origin, output_dir)
    plot_missingness_cooccurrence_and_by_class(cleaned, output_dir)
    plot_feature_distributions(cleaned, output_dir)
    plot_boxplots(cleaned, output_dir, class_stats)
    assoc = plot_correlations(cleaned, output_dir)
    assoc.round(4).to_csv(table_dir / "association_with_outcome.csv", index=False)
    cleaned[FEATURE_COLUMNS + [TARGET_COLUMN]].astype(float).corr("spearman").round(3) \
        .to_csv(table_dir / "spearman_correlation_matrix.csv")
    plot_key_relationships(cleaned, output_dir)

    print("\n=== STAGE 1: overall change summary ===")
    print(overall.to_string(index=False))
    print("\n=== STAGE 1: changes by column ===")
    print(by_column.to_string())
    return cleaned


def run_stage2(X: pd.DataFrame, y: pd.Series, args, output_dir: Path) -> tuple[list, pd.DataFrame]:
    """Tuning on both splits, baselines, validation curves, figures 8-14."""
    table_dir = output_dir / "tables" / "modelling"
    table_dir.mkdir(parents=True, exist_ok=True)
    results, curves = [], []
    for split_name, test_size in TEST_SIZES.items():
        res = run_split(split_name, test_size, X, y)
        results.append(res)
        if not args.quick:
            curves.append(run_validation_curves(res))

    tables = make_tables(results)
    for name, frame in tables.items():
        frame.to_csv(table_dir / f"{name}.csv", index=False)
    for res in results:
        for model_name, table in res["search_tables"].items():
            table.round(4).to_csv(table_dir / f"search_{model_name.replace(' ', '_')}_"
                                  f"{res['split'].replace(':', '_')}.csv", index=False)
    with open(table_dir / "selected_hyperparameters.json", "w") as fh:
        json.dump({f"{r['split']} {m}": i["best_params"] for r in results
                   for m, i in r["models"].items() if i["best_params"]}, fh, indent=2, default=str)

    plot_search_results(results, output_dir)
    if curves:
        curves_frame = pd.concat(curves)
        curves_frame.round(4).to_csv(table_dir / "validation_curves.csv", index=False)
        plot_validation_curves(curves_frame, output_dir)
    plot_roc_pr(results, output_dir)
    plot_metric_comparison(results, output_dir)
    plot_confusion_matrices(results, output_dir)

    repeated = pd.DataFrame()
    if not args.quick:
        repeated = run_repeated_splits(results, X, y, retune=args.retune_repeated_splits)
        repeated.round(4).to_csv(table_dir / "repeated_splits_raw.csv", index=False)
        plot_repeated_splits(repeated, output_dir)

    for name in ("selected_hyperparameters", "cv_scores", "holdout_results", "overfitting_summary"):
        print(f"\n=== STAGE 2: {name} ===")
        print(tables[name].to_string(index=False))
    return results, repeated


def run_stage3(results: list, repeated: pd.DataFrame, X: pd.DataFrame, args,
               output_dir: Path) -> None:
    """Evaluation, statistical comparison and diagnostics, figures 13 and 15-18."""
    table_dir = output_dir / "tables" / "evaluation"
    table_dir.mkdir(parents=True, exist_ok=True)
    tables = {}
    metric_table = holdout_metric_table(results)
    tables["holdout_all_metrics"] = metric_table
    tables["paired_holdout_tests"] = paired_holdout_tests(results)
    if not repeated.empty:
        tables["repeated_split_tests"] = repeated_split_tests(repeated, X)
        tables["repeated_split_summary"] = (repeated.groupby(["model", "split"])[
            ["accuracy", "precision", "recall", "f1", "balanced_accuracy", "roc_auc",
             "average_precision"]].agg(["mean", "std"]).round(3).reset_index())
        plot_repeated_differences(repeated, output_dir)

    if not args.quick:
        LOGGER.info("Convergence diagnostics (training split only)...")
        rf_frames = [rf_convergence(res) for res in results]
        xgb_frames = [xgb_convergence(res) for res in results]
        tables["convergence_summary"] = summarise_convergence(rf_frames, xgb_frames)
        pd.concat(rf_frames).round(4).to_csv(table_dir / "convergence_rf.csv", index=False)
        pd.concat(xgb_frames).round(4).to_csv(table_dir / "convergence_xgb.csv", index=False)
        plot_convergence(rf_frames, xgb_frames, output_dir)
        tables["imputation_sensitivity_cv"] = imputation_sensitivity(results)

    screening = screening_threshold_analysis(results)
    tables["screening_thresholds"] = screening
    profiles, overlaps = error_profiles(results)
    tables["error_profiles"], tables["error_overlap"] = profiles, overlaps
    tables["missing_subgroup_performance"] = missing_subgroup_performance(results)
    tables["permutation_importance"] = pd.concat(
        [plot_permutation_importance(res, output_dir) for res in results]).round(4)
    plot_all_metrics(metric_table, output_dir)
    plot_probability_distributions(results, screening, output_dir)

    # Test-set predictions of every model, so any figure or metric can be re-derived.
    prediction_rows = []
    for res in results:
        for model_name, info in res["models"].items():
            prediction_rows.append(pd.DataFrame(dict(
                split=res["split"], model=model_name, test_index=res["y_test"].index,
                y_true=res["y_test"].to_numpy(), probability=info["test_proba"],
                predicted_at_0_5=(info["test_proba"] >= DECISION_THRESHOLD).astype(int))))
    pd.concat(prediction_rows).to_csv(table_dir / "test_predictions.csv", index=False)
    split_rows = [dict(split=r["split"], role=role, index=int(i))
                  for r in results for role, idx in (("train", r["y_train"].index),
                                                     ("test", r["y_test"].index)) for i in idx]
    pd.DataFrame(split_rows).to_csv(table_dir / "split_membership.csv", index=False)

    for name, frame in tables.items():
        frame.to_csv(table_dir / f"{name}.csv", index=False)
    show = {"holdout_all_metrics": lambda f: f[["split", "model"] + REPORT_METRICS].round(3)}
    for name in ("holdout_all_metrics", "paired_holdout_tests", "convergence_summary",
                 "screening_thresholds"):
        if name in tables:
            print(f"\n=== STAGE 3: {name} ===")
            print(show.get(name, lambda f: f)(tables[name]).to_string(index=False))


def parse_arguments(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the full MLNN 2026A diabetes analysis from the raw Excel file.")
    parser.add_argument("--input", type=Path, default=Path("MLNN_assignment_data_2026A.xlsx"),
                        help="Path to the original Excel file")
    parser.add_argument("--sheet", default="0",
                        help="Sheet name or 0-based index (default: first sheet)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"),
                        help="Directory for figures, tables and the cleaned CSV")
    parser.add_argument("--quick", action="store_true",
                        help="Skip validation curves, repeated splits, convergence and "
                             "imputation sensitivity (smoke test, ~1.5 min)")
    parser.add_argument("--retune-repeated-splits", action="store_true",
                        help="Re-run the 10-configuration search on every one of the 40 "
                             "re-splits (removes the optimistic bias; adds ~10-15 min)")
    args = parser.parse_args(argv)
    args.sheet = int(args.sheet) if str(args.sheet).isdigit() else args.sheet
    return args


def environment_summary() -> dict:
    import openpyxl
    return dict(python=platform.python_version(), platform=platform.platform(),
                numpy=np.__version__, pandas=pd.__version__, scipy=__import__("scipy").__version__,
                matplotlib=matplotlib.__version__, openpyxl=openpyxl.__version__,
                scikit_learn=sklearn.__version__, xgboost=xgboost.__version__)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    args = parse_arguments(argv)
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(RANDOM_SEED)  # every stochastic step also receives an explicit seed
    start = time.perf_counter()
    LOGGER.info("Self-check: fast bootstrap metrics match scikit-learn (max diff %.1e)",
                verify_fast_metrics())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            raw = load_raw_data(args.input, args.sheet)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            LOGGER.error("%s", exc)
            return 1
        set_plot_style()
        cleaned = run_stage1(raw, output_dir)
        X = cleaned[FEATURE_COLUMNS].astype(float)
        y = cleaned[TARGET_COLUMN].astype(int)
        results, repeated = run_stage2(X, y, args, output_dir)
        run_stage3(results, repeated, X, args, output_dir)

    # Record every warning raised during the run (not silenced, not lost).
    warning_rows = pd.DataFrame([dict(category=w.category.__name__, message=str(w.message)[:300],
                                      source=f"{Path(w.filename).name}:{w.lineno}") for w in caught])
    if not warning_rows.empty:
        warning_rows = (warning_rows.groupby(["category", "message", "source"]).size()
                        .rename("count").reset_index())
    warning_rows.to_csv(output_dir / "run_warnings.csv", index=False)
    runtime = time.perf_counter() - start
    with open(output_dir / "run_config.json", "w") as fh:
        json.dump(dict(arguments={k: str(v) for k, v in vars(args).items()},
                       random_seed=RANDOM_SEED, test_sizes=TEST_SIZES,
                       n_configurations=N_CONFIGURATIONS, n_folds=N_FOLDS,
                       primary_metric=PRIMARY_METRIC, decision_threshold=DECISION_THRESHOLD,
                       target_sensitivity=TARGET_SENSITIVITY, n_bootstrap=N_BOOTSTRAP,
                       repeated_split_seeds=list(REPEATED_SPLIT_SEEDS),
                       environment=environment_summary(), runtime_seconds=round(runtime, 1),
                       n_warnings=int(len(caught))), fh, indent=2)
    LOGGER.info("Finished in %.1f s; %d warning(s) logged to run_warnings.csv",
                runtime, len(caught))
    return 0


if __name__ == "__main__":
    sys.exit(main())
