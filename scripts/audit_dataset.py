#!/usr/bin/env python3
"""Deterministic dataset audit for ML modeling: schema, missingness, skew, duplicates, and leakage flags."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SUSPICIOUS_LEAK_TOKENS = (
    "target",
    "label",
    "outcome",
    "ground_truth",
    "post_",
    "after_",
    "future_",
    "next_",
    "leak",
)


def load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".csv", ".tsv"}:
        sep = "\t" if suffix == ".tsv" else ","
        return pd.read_csv(path, sep=sep)
    raise ValueError(f"Unsupported file format: {path.suffix}")


def audit_dataframe(
    df: pd.DataFrame,
    target: str,
    group_col: str | None = None,
    time_col: str | None = None,
) -> dict[str, Any]:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in columns: {list(df.columns)}")

    n_rows, n_cols = df.shape
    y = df[target]
    features = [c for c in df.columns if c != target]

    missing_rates = (df.isna().mean() * 100).round(3).to_dict()
    high_missing = {k: v for k, v in missing_rates.items() if v > 5.0}

    constant_cols: list[str] = []
    high_card_cols: dict[str, int] = {}
    skewed_cols: dict[str, float] = {}
    leakage_flags: list[dict[str, Any]] = []

    y_is_num = pd.api.types.is_numeric_dtype(y)
    y_num = pd.to_numeric(y, errors="coerce") if y_is_num else pd.Series(pd.factorize(y)[0], index=df.index)

    for col in features:
        s = df[col]
        nunique = int(s.nunique(dropna=True))
        if nunique <= 1:
            constant_cols.append(col)
            continue

        if pd.api.types.is_object_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(s):
            if nunique > max(50, int(0.2 * n_rows)):
                high_card_cols[col] = nunique
        elif pd.api.types.is_numeric_dtype(s):
            valid = s.dropna()
            if len(valid) > 10:
                skew_val = float(valid.skew())
                if abs(skew_val) > 2.0:
                    skewed_cols[col] = round(skew_val, 3)

            # Single-feature target correlation check
            mask = s.notna() & y_num.notna()
            if mask.sum() > 20 and s[mask].std() > 0 and y_num[mask].std() > 0:
                corr = abs(float(np.corrcoef(s[mask], y_num[mask])[0, 1]))
                if corr > 0.95:
                    leakage_flags.append(
                        {"column": col, "reason": f"extreme_target_corr={corr:.4f}"}
                    )

        lower_name = col.lower()
        if any(tok in lower_name for tok in SUSPICIOUS_LEAK_TOKENS):
            leakage_flags.append({"column": col, "reason": "suspicious_column_name"})

        # Check if numeric feature vs its rolling past mean deterministically reconstructs binary target
        if (
            pd.api.types.is_numeric_dtype(s)
            and y_num.nunique(dropna=True) == 2
            and s.notna().all()
            and len(df) >= 100
        ):
            y_bin = (y_num == y_num.max()).to_numpy()
            s_ser = s.astype(float)
            for w in (24, 48):
                if len(df) > w + 20:
                    rm = s_ser.shift(1).rolling(w).mean()
                    valid_m = rm.notna().to_numpy()
                    match_gt = float(((s_ser.to_numpy()[valid_m] > rm.to_numpy()[valid_m]) == y_bin[valid_m]).mean())
                    match_lt = 1.0 - match_gt
                    best_match = max(match_gt, match_lt)
                    if best_match > 0.98:
                        leakage_flags.append(
                            {
                                "column": col,
                                "reason": f"contemporaneous_rolling_rule_match={best_match:.4f}_window={w}",
                            }
                        )
                        break

        if s.isna().mean() > 0.02 and y_num.notna().sum() > 20:
            miss_ind = s.isna().astype(float)
            if miss_ind.std() > 0 and y_num.std() > 0:
                m_corr = abs(float(np.corrcoef(miss_ind, y_num.fillna(y_num.median()))[0, 1]))
                if m_corr > 0.15:
                    leakage_flags.append(
                        {"column": col, "reason": f"mnar_informative_missingness_corr={m_corr:.3f}"}
                    )

    dup_rows = int(df.duplicated().sum())
    dup_feat_rows = int(df[features].duplicated().sum()) if features else 0

    target_summary: dict[str, Any] = {
        "dtype": str(y.dtype),
        "missing_count": int(y.isna().sum()),
        "nunique": int(y.nunique(dropna=True)),
    }
    if y_is_num and y.nunique(dropna=True) > 20:
        target_summary.update(
            {
                "inferred_task": "regression",
                "mean": round(float(y.mean()), 5),
                "std": round(float(y.std()), 5),
                "min": round(float(y.min()), 5),
                "median": round(float(y.median()), 5),
                "max": round(float(y.max()), 5),
                "skew": round(float(y.skew()), 3),
            }
        )
    else:
        vc = y.value_counts(dropna=True, normalize=True).round(4)
        target_summary.update(
            {
                "inferred_task": "classification",
                "class_balance": {str(k): float(v) for k, v in vc.items()},
                "minority_ratio": float(vc.min()) if len(vc) else 0.0,
            }
        )

    split_recommendation = "StratifiedKFold" if target_summary["inferred_task"] == "classification" else "KFold"
    if time_col:
        split_recommendation = "TimeSeriesSplit_with_embargo"
    elif group_col:
        split_recommendation = (
            "StratifiedGroupKFold" if target_summary["inferred_task"] == "classification" else "GroupKFold"
        )

    timeline_diagnostics: dict[str, Any] = {}
    if time_col and time_col in df.columns:
        t_raw = df[time_col]
        t_vals = pd.to_numeric(t_raw, errors="coerce")
        if t_vals.isna().mean() > 0.5:
            t_vals = pd.to_datetime(t_raw, errors="coerce").astype("int64")
        diffs = t_vals.diff().dropna()
        backward_jumps = int((diffs < 0).sum())
        timeline_diagnostics = {
            "time_col": time_col,
            "backward_jumps_in_row_order": backward_jumps,
            "warning": "time_col is non-monotonic; verify physical row order before sorting" if backward_jumps > 0 else "ok",
        }

    return {
        "shape": {"rows": int(n_rows), "columns": int(n_cols)},
        "duplicate_rows": dup_rows,
        "duplicate_feature_rows": dup_feat_rows,
        "target_summary": target_summary,
        "recommended_cv": split_recommendation,
        "timeline_diagnostics": timeline_diagnostics,
        "high_missing_pct": high_missing,
        "constant_columns": constant_cols,
        "high_cardinality_columns": high_card_cols,
        "highly_skewed_columns": skewed_cols,
        "leakage_and_mnar_flags": leakage_flags,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit dataset for ML readiness and leakage risks.")
    parser.add_argument("--data", type=Path, required=True, help="Path to CSV/TSV/Parquet file.")
    parser.add_argument("--target", type=str, required=True, help="Target column name.")
    parser.add_argument("--group-col", type=str, default=None, help="Optional group/entity ID column.")
    parser.add_argument("--time-col", type=str, default=None, help="Optional timestamp/order column.")
    args = parser.parse_args()

    df = load_table(args.data)
    report = audit_dataframe(df, target=args.target, group_col=args.group_col, time_col=args.time_col)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
