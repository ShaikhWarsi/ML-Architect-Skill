# Problem Framing & Metric Contract

## 1. Metric Selection Matrix

| Task | Data Condition | Recommended Primary Metric | Avoid / Watch Out |
| :--- | :--- | :--- | :--- |
| Binary Classification | Balanced, ranking matters | `ROC-AUC` | Does not measure probability calibration |
| Binary Classification | Rare positives (<5%) | `PR-AUC` (`average_precision_score`), `F2` / Recall@K | `Accuracy` & `ROC-AUC` look artificially high |
| Binary / Multiclass | Decisions depend on probabilities | `LogLoss` + `Brier Score` + `ECE` | Tree ensembles & deep nets are often overconfident |
| Multiclass | Imbalanced classes | `Macro-F1` or weighted `LogLoss` | `Micro-F1` equals accuracy and hides minority collapse |
| Regression | Normal errors, large errors costly | `RMSE` | Highly sensitive to outliers |
| Regression | Heavy-tailed / outliers | `MAE` or `Huber` (`SmoothL1`) | `RMSE` chases extreme outliers |
| Regression | Multiplicative / positive skewed | `RMSLE` (train on `log1p(y)` with MSE) | Predict `expm1(pred)` at inference |
| Ranking / RecSys | Top-k relevance | `NDCG@K`, `MAP@K` | Pointwise MSE ignores relative ordering |

## 2. Aligning Loss, Early Stopping, and Post-Processing

- **Asymmetric business costs**: If a false negative costs $C_{\text{FN}}$ and a false positive costs $C_{\text{FP}}$, train a well-calibrated probability model (`LogLoss`) and set the optimal decision threshold:
  $$\tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$$
- **Imbalanced classification**: Prefer `scale_pos_weight` / `class_weight="balanced"` only when using threshold-free rank metrics or when recalibrating probabilities afterward (weighted loss shifts predicted probabilities upward; recalibrate via Platt/Isotonic on unweighted OOF logits).
- **Target transforms**: For right-skewed regression targets ($y \ge 0$), train on `np.log1p(y)` and invert via `np.expm1(y_hat)` before computing business-unit metrics (note Jensen's inequality bias if optimizing mean vs median).
