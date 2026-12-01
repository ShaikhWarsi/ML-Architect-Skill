# Data Cleaning, Preprocessing & Leak-Proof Splitting

## 1. Split Strategy Taxonomy

Choose the split **before** looking at validation statistics or fitting any transformer:

1. **IID Tabular Classification**: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
2. **IID Tabular Regression**: `KFold` or binned-target `StratifiedKFold` (bin continuous target into 10-20 quantiles for small datasets to stabilize fold variance).
3. **Grouped / Repeated Entities** (multiple rows per user, patient, session, device): `StratifiedGroupKFold` (classification) or `GroupKFold` (regression). *Never split the same entity across train and validation.*
4. **Time-Series / Temporal Ordering**: Expanding or sliding window (`TimeSeriesSplit` with `gap >= prediction_horizon`). Never shuffle future rows into training folds.

## 2. Adversarial Validation (Detecting Train/Test Shift)

Train a classifier to predict `is_test = 1` vs `is_train = 0` using only input features:
- **OOF ROC-AUC $\approx 0.50 - 0.58$**: Train and test come from the same distribution; CV is trustworthy.
- **OOF ROC-AUC $> 0.70$**: Severe distribution shift or time/ID leakage!
  - Inspect top feature importances of the adversarial classifier.
  - Drop pure ID/timestamp artifacts causing shift, or weight/align validation splits to match the test regime.

## 3. Data Hygiene & Missingness

- **MCAR / MAR / MNAR**:
  - Always add binary missingness indicators (`add_indicator=True` in `SimpleImputer`) for features with $>1\%$ missing values—missingness itself is often predictive (MNAR).
  - For linear models & neural nets: median/constant imputation + `StandardScaler` or `QuantileTransformer(output_distribution="normal")`.
  - For GBDTs (`LightGBM`, `XGBoost`, `CatBoost`): preserve native `NaN` handling so trees learn optimal default branch directions, while still testing explicit missingness count features (`row_null_count`).
- **Outliers**:
  - Never delete validation/test outliers.
  - Clip/winsorize extreme numeric features using **train-fold** quantiles (e.g., 0.5% / 99.5%) for linear/neural models, or use `RobustScaler` + `log1p`.
- **Duplicates & Near-Duplicates**:
  - Deduplicate exact feature+target rows in training if they represent logging artifacts; verify zero exact feature overlap between train and validation splits.
