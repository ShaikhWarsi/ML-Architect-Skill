#!/usr/bin/env python3
"""Leakage guard & adversarial validation between train and test/validation splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


def load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".csv", ".tsv"}:
        return pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",")
    raise ValueError(f"Unsupported format: {path.suffix}")


def run_leakage_guard(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str | None = None,
    group_col: str | None = None,
    time_col: str | None = None,
) -> dict[str, Any]:
    ignore = {target} if target else set()
    shared_cols = [c for c in train_df.columns if c in test_df.columns and c not in ignore]
    if not shared_cols:
        raise ValueError("No shared feature columns between train and test.")

    # 1. Exact feature row overlap
    train_hashes = set(pd.util.hash_pandas_object(train_df[shared_cols], index=False).tolist())
    test_hashes = pd.util.hash_pandas_object(test_df[shared_cols], index=False).tolist()
    exact_overlap_count = sum(1 for h in test_hashes if h in train_hashes)

    # 2. Group overlap
    group_overlap_count = 0
    if group_col and group_col in shared_cols:
        train_groups = set(train_df[group_col].dropna().unique())
        test_groups = set(test_df[group_col].dropna().unique())
        group_overlap_count = len(train_groups & test_groups)

    # 3. Temporal monotonicity check
    time_leak_detected = False
    time_details: dict[str, Any] = {}
    if time_col and time_col in shared_cols:
        t_train = pd.to_datetime(train_df[time_col], errors="coerce")
        t_test = pd.to_datetime(test_df[time_col], errors="coerce")
        if t_train.notna().any() and t_test.notna().any():
            train_max = t_train.max()
            test_min = t_test.min()
            time_leak_detected = bool(test_min < train_max)
            time_details = {"train_max": str(train_max), "test_min": str(test_min)}

    # 4. Adversarial Validation (train=0 vs test=1)
    adv_cols = [c for c in shared_cols if c != group_col]
    X_adv = pd.concat([train_df[adv_cols], test_df[adv_cols]], axis=0, ignore_index=True)
    y_adv = np.concatenate([np.zeros(len(train_df), dtype=int), np.ones(len(test_df), dtype=int)])

    num_cols = [c for c in adv_cols if pd.api.types.is_numeric_dtype(X_adv[c])]
    cat_cols = [c for c in adv_cols if c not in num_cols]

    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                        (
                            "enc",
                            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                        ),
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )

    clf = Pipeline(
        [
            ("pre", pre),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_depth=4, max_iter=80, learning_rate=0.08, random_state=42
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(clf, X_adv, y_adv, cv=cv, method="predict_proba")[:, 1]
    adv_auc = float(roc_auc_score(y_adv, oof_probs))

    # Top drifting features via single-feature AUCs
    drifting_features: list[dict[str, Any]] = []
    for col in num_cols:
        vals = X_adv[col].fillna(X_adv[col].median())
        if vals.nunique() > 1:
            auc = float(roc_auc_score(y_adv, vals))
            auc = max(auc, 1.0 - auc)
            if auc > 0.60:
                drifting_features.append({"feature": col, "single_feature_auc": round(auc, 4)})
    drifting_features.sort(key=lambda d: d["single_feature_auc"], reverse=True)

    status = "PASS"
    if exact_overlap_count > 0 or group_overlap_count > 0 or time_leak_detected:
        status = "FAIL_LEAKAGE"
    elif adv_auc > 0.65:
        status = "WARN_COVARIATE_SHIFT"

    return {
        "status": status,
        "exact_feature_overlap_rows": exact_overlap_count,
        "group_overlap_count": group_overlap_count,
        "time_leak_detected": time_leak_detected,
        "time_details": time_details,
        "adversarial_validation_auc": round(adv_auc, 4),
        "top_drifting_numeric_features": drifting_features[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check train/test leakage and adversarial shift.")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--target", type=str, default=None)
    parser.add_argument("--group-col", type=str, default=None)
    parser.add_argument("--time-col", type=str, default=None)
    args = parser.parse_args()

    train_df = load_table(args.train)
    test_df = load_table(args.test)
    result = run_leakage_guard(
        train_df, test_df, target=args.target, group_col=args.group_col, time_col=args.time_col
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
