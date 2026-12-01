# Accuracy Maximization Playbook

## 1. Error Analysis Before Tuning

1. Collect OOF predictions across all folds (`oof_preds`).
2. Sort validation rows by worst loss/residual (`|y - y_hat|` or per-sample logloss).
3. Inspect the top-50 worst errors:
   - Are labels noisy or mis-parsed?
   - Is a specific subgroup (rare category, extreme range, missing block) dominating error?
   - Add targeted features or subgroup sample handling before touching HPO.

## 2. Hyperparameter Optimization (Optuna TPE)

- Optimize **OOF CV mean** (or `mean - 0.5 * std` to penalize unstable folds).
- Use `optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1)` across folds so bad trials stop after fold 1-2.
- Tune regularization & sampling first (`learning_rate`, `colsample_bytree`, `subsample`, `min_child_samples`, `reg_lambda`), then capacity (`num_leaves` / `max_depth`).

## 3. Ensembling & Stacking

Ensembling works only when base models have **genuinely diverse errors**:
- Combine **diverse families**: e.g., `LightGBM` + `CatBoost` + `XGBoost` + `Ridge/Logistic` + `Tabular Neural Net`.
- **Rank Averaging** (for `ROC-AUC` / `PR-AUC`): average normalized percentile ranks when model probability scales differ.
- **Out-of-Fold Stacking**: fit a strongly regularized `Ridge` / `LogisticRegression(C=0.1)` meta-learner on OOF predictions of base models using the **exact same fold splits** (no leakage!).
- **Seed Averaging**: average 3-5 random seeds of the best neural/GBDT model to cut variance by ~10-20%.

## 4. Calibration & Thresholding

- Check **Brier Score** and **Expected Calibration Error (ECE)** on OOF predictions.
- If uncalibrated: fit `CalibratedClassifierCV(method="isotonic")` (if $N_{\text{val}} > 2{,}000$) or Platt scaling (`LogisticRegression` on OOF logits) strictly on OOF predictions.
- **Threshold tuning**: sweep thresholds $\tau \in [0.01, 0.99]$ on OOF probabilities to maximize F1, F$\beta$, or business net utility (never use default `0.50` blindly on imbalanced data).

## 5. High-ROI Grandmaster Mini-Hacks

1. **Shadow-Feature (Null-Importance) Pruning**: Add 3 random Gaussian/permuted shadow features; drop any real feature whose gain/permutation importance never beats the best shadow feature.
2. **Group-Relative & Detrended Features Under Drift**: When adversarial AUC $> 0.70$, replace raw drifting levels with entity/day-relative z-scores, percentile ranks, or ratios (`x / rolling_past_mean - 1`).
3. **Caruana Hill-Climbing Ensemble**: Greedily add OOF models with replacement to maximize the exact target metric (often beats equal-weight or unconstrained Ridge stacking).
4. **Logit-Space Blending & LogLoss Clipping**: Blend probabilities in logit space (`scipy.special.logit`), then clip to `[1e-6, 1 - 1e-6]` when optimizing LogLoss.
5. **Fold-Safe Pseudo-Labeling**: Add high-confidence test predictions ($p > 0.98$ or $p < 0.02$) strictly inside training folds only if OOF CV improves.
6. **Multi-Seed Bagging + SWA/EMA**: Average 3-5 seeds (or Exponential Moving Average weights in PyTorch) to cut variance free of extra hyperparameter risk.
