---
name: ml-architect
description: >-
  End-to-end machine learning engineering playbook and deterministic toolkit for
  building maximum-accuracy, leak-free models across tabular, time-series, and
  deep learning tasks. Use this skill whenever the user asks to train a model,
  improve model accuracy, clean or preprocess data, select an ML algorithm,
  engineer features, prevent data leakage, run hyperparameter tuning, ensemble
  or calibrate predictions, debug poor generalization, or build an end-to-end ML
  pipeline—even if they do not explicitly mention "skill" or "best practices."
---

# ML Architect

Execute a disciplined, gate-driven machine learning workflow that eliminates
silent data leakage, enforces regime-appropriate algorithm selection, and
systematically pushes generalization accuracy to its ceiling.

## Non-Negotiable Principles

1. **Split before fitting anything.** Never fit imputers, scalers, encoders,
   target transformers, feature selectors, or SMOTE/resamplers on the full
   dataset. Fit strictly inside each training fold (`sklearn.pipeline.Pipeline`
   or out-of-fold loops).
2. **Baseline before complexity.** Always score a Dummy baseline and a simple
   linear/tree baseline on the exact same CV folds before tuning heavy models.
3. **Trust out-of-fold (OOF) CV, never training loss or single splits.** Never
   tune hyperparameters or select features on the final holdout test set.
4. **Optimize the real metric.** Align training loss, early stopping,
   thresholding, and calibration with the true decision metric.
5. **Measure every change.** Keep a modification only if it improves CV mean
   without blowing up fold variance.

---

## 7-Gate Execution Workflow

### Gate 0 — Problem & Metric Contract
Define the task contract before touching code:
- Task type: binary, multiclass, regression, ranking, forecasting, or continual stream.
- Primary evaluation metric (e.g., PR-AUC for rare positives, LogLoss/Brier for calibrated probabilities, MAE/Huber for heavy-tailed targets, NDCG for ranking).
- Constraints: inference latency budget, explainability needs, group/time boundaries.

Read [01-problem-and-metrics.md](./references/01-problem-and-metrics.md) when choosing metrics, losses, or handling class imbalance.

### Gate 1 — Data Hygiene & Leakage Firewall
Run the deterministic dataset audit immediately before modeling:

```bash
python skills/ml-architect/scripts/audit_dataset.py --data <path.csv> --target <target_col>
```

Check and enforce:
- **Contemporaneous & Label-Formula Firewall**: Verify every feature at row $t$ is actually known *before* target realization. Flag any feature that deterministically reconstructs the target (e.g., `x[t] > rolling_mean(x[t-w:t-1])`) as rule-recovery vs true forecasting.
- **Timeline Integrity**: Never blindly `sort_values(time_col)` without checking for backward jumps or normalization resets vs physical row order (`day`/sequence cycles).
- Exact split strategy matching data structure:
  - IID classification -> `StratifiedKFold`
  - Repeated entities/users/patients -> `StratifiedGroupKFold` or `GroupKFold`
  - Temporal order -> expanding/sliding `TimeSeriesSplit` with purge/embargo gap
- Run `leakage_guard.py` once train/test or folds are defined to detect row/group overlap and adversarial covariate shift (`OOF ROC-AUC > 0.65`):

```bash
python skills/ml-architect/scripts/leakage_guard.py --train <train.csv> --test <test.csv> --target <target_col>
```

Read [02-data-cleaning-and-splits.md](./references/02-data-cleaning-and-splits.md) for missingness handling (MCAR/MAR/MNAR), outlier treatment, distribution transforms, and adversarial validation remediation.

### Gate 2 — Baseline Ladder
Establish an honest multi-fold benchmark with zero leakage:

```bash
python skills/ml-architect/scripts/baseline_bench.py --data <train.csv> --target <target_col> --task <clf|reg>
```

Record for every baseline:
- OOF metric mean +/- std across all folds
- Calibration error (Brier / ECE for classification) or residual quantiles (regression)
- Inference latency

### Gate 3 — Regime-Aware Algorithm Selection
Select model families based on data regime, not hype:
- **Tabular ($N < 1\text{k}$)**: Regularized linear (`Ridge`/`LogisticRegression`), `ElasticNet`, `ExtraTrees`, shallow `CatBoost` with strong regularization.
- **Tabular ($1\text{k} - 500\text{k}$)**: `LightGBM`, `CatBoost`, `XGBoost` (dominate most tabular benchmarks), paired with regularized linear + Neural/TabResNet for ensemble diversity.
- **High-dimensional sparse (TF-IDF, one-hot > 10k cols)**: `LogisticRegression`/`Ridge` (`saga`/`lbfgs`), `LinearSVC`, or factorization/embedding networks.
- **Time-series**: Lag/rolling-window GBDT + statistical baselines (`SeasonalNaive`, `ETS`) + temporal transformers/TCNs for multivariate long-horizon signals.
- **Vision / Text / Audio / Continual Streams**: Pretrained backbones fine-tuned with `AdamW` + cosine warmup; use **`morphnn`** when training custom ANNs, capacity-uncertain architectures, or non-stationary/continual streams prone to dormancy and rank collapse.

Read [03-algorithm-selection.md](./references/03-algorithm-selection.md) for the full decision matrix and hyperparameter priors.

### Gate 4 — Iterative Feature Engineering
Engineer high-signal features strictly inside CV folds:
1. Missingness indicator flags (`col_isnan`) for non-random missingness.
2. Out-of-fold Bayesian-smoothed target encoding for high-cardinality categoricals.
3. Group aggregations (`mean`, `std`, `min`, `max`, `z-score` relative to entity/category).
4. Domain ratios, differences, and non-linear transforms (`log1p`, `sqrt`, cyclical `sin`/`cos` for time).
5. **Ablation pruning**: Run permutation importance or drop-column OOF check; remove features that add noise (`delta_CV <= 0`).

Read [04-feature-engineering.md](./references/04-feature-engineering.md) for exact leak-free patterns.

### Gate 5 — Accuracy Maximization Loop
Push from "good baseline" to ceiling performance:
1. **Error analysis first**: Inspect top-50 worst OOF errors and slice metrics by subgroup before tuning hyperparameters. Fix data/feature blind spots revealed by residuals.
2. **Hyperparameter Optimization (HPO)**: Use Optuna TPE with `MedianPruner` over 30-100 trials; tune regularization (`min_child_samples`, `colsample_bytree`, `subsample`, `reg_lambda`, `lr`) before depth.
3. **Diverse Ensembling**: Combine genuinely different inductive biases (e.g., `LightGBM` + `CatBoost` + `XGBoost` + `Ridge/MLP`) via out-of-fold Ridge/Logistic stacking or rank averaging.
4. **Calibration & Thresholding**: Apply Isotonic/Platt/Temperature scaling on OOF logits, then sweep decision thresholds directly against the true cost/F1/utility curve.

Read [05-max-accuracy-playbook.md](./references/05-max-accuracy-playbook.md) for stacking, pseudo-labeling, and post-processing recipes.

### Gate 6 — Deep Learning Engineering Discipline
When training neural networks (PyTorch):
1. **Sanity-check first**: Overfit a single batch of 8-32 samples to ~0 loss before scaling up.
2. **Optimizer hygiene**: Use `AdamW`, exclude `bias` and `Norm` (`LayerNorm`/`BatchNorm`/`RMSNorm`) weights from weight decay, apply cosine schedule with 5-10% linear warmup, and clip gradient norms (`max_norm=1.0`).
3. **Monitor internal health**: Track effective rank, neuron dormancy, and gradient norms—not just loss.
4. **Dynamic plasticity with `morphnn`**: Wrap training with `MorphEngine` when architecture width is uncertain, when training under tight VRAM (automatic OOM microbatching), when mixed-precision NaNs risk crashes (ring-buffer rollback), or in continual/non-stationary tasks.

Read [06-deep-learning-best-practices.md](./references/06-deep-learning-best-practices.md) for full PyTorch & `morphnn` integration patterns.

---

## Bundled Resources

### Scripts (`scripts/`)
- `scripts/audit_dataset.py` — Schema, missingness, skew, duplicates, and leakage risk scanner.
- `scripts/leakage_guard.py` — Train/test overlap, group/time leak check, and Adversarial Validation.
- `scripts/baseline_bench.py` — Leak-proof CV baseline leaderboard across Linear, GBDT, and MLP models.

### References (`references/`)
- `references/01-problem-and-metrics.md`
- `references/02-data-cleaning-and-splits.md`
- `references/03-algorithm-selection.md`
- `references/04-feature-engineering.md`
- `references/05-max-accuracy-playbook.md`
- `references/06-deep-learning-best-practices.md`
