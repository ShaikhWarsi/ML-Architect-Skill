#!/usr/bin/env python3
"""Leak-proof multi-fold baseline leaderboard (Dummy, Linear, LightGBM, CatBoost, XGBoost, MLP)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    root_mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold, TimeSeriesSplit
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".csv", ".tsv"}:
        return pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",")
    raise ValueError(f"Unsupported format: {path.suffix}")


def make_linear_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=30)),
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


def make_tree_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median", add_indicator=True), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                        ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


def build_models(task: str, num_cols: list[str], cat_cols: list[str], seed: int = 42) -> dict[str, Pipeline]:
    models: dict[str, Pipeline] = {}
    lin_pre = make_linear_preprocessor(num_cols, cat_cols)
    tree_pre = make_tree_preprocessor(num_cols, cat_cols)

    if task == "clf":
        models["dummy"] = Pipeline([("pre", lin_pre), ("m", DummyClassifier(strategy="prior"))])
        models["logistic"] = Pipeline([("pre", lin_pre), ("m", LogisticRegression(max_iter=1000, C=1.0))])
        models["mlp"] = Pipeline(
            [
                ("pre", lin_pre),
                ("m", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=80, early_stopping=True, random_state=seed)),
            ]
        )
        try:
            from lightgbm import LGBMClassifier

            models["lightgbm"] = Pipeline(
                [("pre", tree_pre), ("m", LGBMClassifier(n_estimators=250, learning_rate=0.05, random_state=seed, verbose=-1))]
            )
        except ImportError:
            pass
        try:
            from xgboost import XGBClassifier

            models["xgboost"] = Pipeline(
                [
                    ("pre", tree_pre),
                    ("m", XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=6, eval_metric="logloss", random_state=seed)),
                ]
            )
        except ImportError:
            pass
        try:
            from catboost import CatBoostClassifier

            models["catboost"] = Pipeline(
                [("pre", tree_pre), ("m", CatBoostClassifier(iterations=300, learning_rate=0.05, depth=6, random_seed=seed, verbose=0))]
            )
        except ImportError:
            pass
    else:
        models["dummy"] = Pipeline([("pre", lin_pre), ("m", DummyRegressor(strategy="median"))])
        models["ridge"] = Pipeline([("pre", lin_pre), ("m", Ridge(alpha=1.0))])
        models["mlp"] = Pipeline(
            [
                ("pre", lin_pre),
                ("m", MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=80, early_stopping=True, random_state=seed)),
            ]
        )
        try:
            from lightgbm import LGBMRegressor

            models["lightgbm"] = Pipeline(
                [("pre", tree_pre), ("m", LGBMRegressor(n_estimators=250, learning_rate=0.05, random_state=seed, verbose=-1))]
            )
        except ImportError:
            pass
        try:
            from xgboost import XGBRegressor

            models["xgboost"] = Pipeline(
                [("pre", tree_pre), ("m", XGBRegressor(n_estimators=250, learning_rate=0.05, max_depth=6, random_state=seed))]
            )
        except ImportError:
            pass
        try:
            from catboost import CatBoostRegressor

            models["catboost"] = Pipeline(
                [("pre", tree_pre), ("m", CatBoostRegressor(iterations=300, learning_rate=0.05, depth=6, random_seed=seed, verbose=0))]
            )
        except ImportError:
            pass

    return models


def run_benchmark(
    df: pd.DataFrame,
    target: str,
    task: str,
    n_splits: int = 5,
    group_col: str | None = None,
    time_col: str | None = None,
) -> list[dict[str, Any]]:
    if time_col and time_col in df.columns:
        df = df.sort_values(time_col).reset_index(drop=True)

    drop_cols = [target] + ([group_col] if group_col else [])
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols]
    y = df[target].to_numpy()
    groups = df[group_col].to_numpy() if group_col else None

    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    if time_col:
        splitter = TimeSeriesSplit(n_splits=n_splits)
        splits = list(splitter.split(X, y))
    elif group_col:
        splitter = StratifiedGroupKFold(n_splits=n_splits) if task == "clf" else GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(X, y, groups))
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42) if task == "clf" else KFold(
            n_splits=n_splits, shuffle=True, random_state=42
        )
        splits = list(splitter.split(X, y))

    models = build_models(task, num_cols, cat_cols)
    results: list[dict[str, Any]] = []

    for name, pipe in models.items():
        fold_scores: list[float] = []
        fold_aux: list[float] = []
        t0 = time.perf_counter()

        for tr_idx, va_idx in splits:
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            y_tr, y_va = y[tr_idx], y[va_idx]

            pipe.fit(X_tr, y_tr)
            if task == "clf":
                probs = pipe.predict_proba(X_va)
                if probs.shape[1] == 2:
                    p1 = probs[:, 1]
                    fold_scores.append(float(roc_auc_score(y_va, p1)))
                    fold_aux.append(float(brier_score_loss(y_va, p1)))
                else:
                    fold_scores.append(float(roc_auc_score(y_va, probs, multi_class="ovr")))
                    fold_aux.append(float(average_precision_score(pd.get_dummies(y_va), probs, average="macro")))
            else:
                preds = pipe.predict(X_va)
                fold_scores.append(float(root_mean_squared_error(y_va, preds)))
                fold_aux.append(float(mean_absolute_error(y_va, preds)))

        elapsed = time.perf_counter() - t0
        primary_name = "roc_auc" if task == "clf" else "rmse"
        aux_name = "brier_or_pr" if task == "clf" else "mae"

        results.append(
            {
                "model": name,
                f"{primary_name}_mean": round(float(np.mean(fold_scores)), 5),
                f"{primary_name}_std": round(float(np.std(fold_scores)), 5),
                f"{aux_name}_mean": round(float(np.mean(fold_aux)), 5),
                "wall_seconds": round(elapsed, 3),
            }
        )

    reverse = task == "clf"
    key = "roc_auc_mean" if task == "clf" else "rmse_mean"
    results.sort(key=lambda r: r[key], reverse=reverse)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leak-proof CV baseline leaderboard.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--target", type=str, required=True)
    parser.add_argument("--task", choices=["clf", "reg"], required=True)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--group-col", type=str, default=None)
    parser.add_argument("--time-col", type=str, default=None)
    args = parser.parse_args()

    df = load_table(args.data)
    res = run_benchmark(
        df, target=args.target, task=args.task, n_splits=args.splits, group_col=args.group_col, time_col=args.time_col
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
