# Regime-Aware Algorithm Selection

## 1. Decision Matrix

| Data Regime | First-Choice Models | Why & Key Inductive Bias |
| :--- | :--- | :--- |
| Tabular, $N < 1{,}000$ | `Ridge` / `LogisticRegression`, `ElasticNet`, shallow `CatBoost` (`depth=4`) | High variance risk; strong $L_2$/$L_1$ priors beat deep trees |
| Tabular, $1\text{k} \le N \le 500\text{k}$ | `LightGBM`, `CatBoost`, `XGBoost` | Axis-aligned splits handle mixed scales, missing values, and interactions fast |
| Tabular, high-cardinality categoricals | `CatBoost` (ordered target stats), OOF target-encoded `LightGBM` | Ordered target statistics prevent target-leakage overfitting |
| High-dim sparse ($D > 10\text{k}$, text/clicks) | `LogisticRegression` / `Ridge` / `SGDClassifier`, or Embedding MLP | Linear models generalize cleanly in sparse high-dim spaces |
| Time-Series (tabularized) | `LightGBM` / `CatBoost` with lag/rolling features + `SeasonalNaive` check | Tree models excel on rich exogenous + calendar + lag features |
| Images / Text / Audio | Pretrained CNN/ViT/Transformer fine-tuning (`timm`, `transformers`) | Transfer learning dominates training from scratch |
| Custom ANNs / Continual / Non-Stationary | PyTorch + `morphnn.MorphEngine` | Prevents dormant-neuron death & rank collapse; auto-sizes capacity |

## 2. Fast High-ROI Hyperparameter Priors

- **LightGBM**: Start with `learning_rate=0.03`, `num_leaves=31`, `min_child_samples=20`, `colsample_bytree=0.8`, `subsample=0.8`, `subsample_freq=1`, early stopping `100` rounds.
- **CatBoost**: Start with `learning_rate=0.03`, `depth=6`, `l2_leaf_reg=3.0`, `auto_class_weights` only if needed for unweighted ranking.
- **XGBoost**: Start with `tree_method="hist"`, `learning_rate=0.03`, `max_depth=6`, `min_child_weight=5`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0`.
- **Tabular MLP / ResNet**: `LayerNorm` + `SiLU`/`GELU` + `Dropout(0.1-0.3)` + `CosineAnnealingLR` + `AdamW(weight_decay=1e-2)` + periodic embeddings (`PeriodicEmbeddings` / Fourier features) for continuous inputs.
