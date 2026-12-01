# Leak-Free Feature Engineering

## 1. High-ROI Feature Families

1. **Out-of-Fold Bayesian Target Encoding** (for high-cardinality categoricals):
   $$\hat{e}_c = \frac{n_c \cdot \bar{y}_c + m \cdot \bar{y}_{\text{global}}}{n_c + m}$$
   Always compute $\bar{y}_c$ and $\bar{y}_{\text{global}}$ strictly on `train_fold` (or use `sklearn.preprocessing.TargetEncoder(cv=5, smooth="auto")` inside `Pipeline`).
2. **Frequency & Rank Encoding**: Count of each category in `train_fold`, plus normalized percentile rank.
3. **Group Aggregations & Relative Z-Scores**:
   - Group by key entity (e.g., `customer_id`, `category`, `region`) computed **strictly from `train_fold`** (or historical-only window in time series!):
     - `x - group_mean`, `x / (group_mean + eps)`, `(x - group_mean) / (group_std + eps)`.
4. **Domain Ratios & Differences**: Ratios of correlated quantities (e.g., `price / area`, `debt / income`, `clicks / impressions`).
5. **Temporal Lags & Rolling Windows (Strict Causality)**:
   - Always `shift(1)` (or `shift(horizon)`) **before** `.rolling(w).mean()` / `.ewm()`. Never include $t$ when predicting $t$.
   - Cyclical time: `sin(2 * pi * hour / 24)`, `cos(2 * pi * hour / 24)`.
6. **Row-Wise Summary Features**: `row_null_count`, `row_zero_count`, `row_max`, `row_std` across homogeneous feature blocks.

## 2. Feature Selection & Ablation Discipline

- Never add 500 synthetic features blindly. Add features in logical groups and test OOF CV delta (`mean` and `std`).
- Run **Permutation Importance** on OOF validation folds (never training folds!) and **Adversarial Validation** check to confirm engineered features do not introduce train/test drift.
- Drop any feature group whose removal improves or leaves OOF CV unchanged.
