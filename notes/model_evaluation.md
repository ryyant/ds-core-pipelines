# Model Evaluation

Notes on how to score, validate, and stress-test a classifier. Grounded in what this pipeline already does (`src/model_evaluator.py`, `src/model_trainer.py`, `src/visualizer.py`).

---

## Quick Decision Guide

| Situation | Default Metric / Method |
|---|---|
| Balanced binary classification | Accuracy + ROC-AUC |
| Imbalanced binary (fraud, churn) | PR-AUC + Recall @ fixed precision |
| Multi-class | Weighted F1 + per-class confusion matrix |
| Cost-sensitive (FN ≠ FP) | Precision / Recall at chosen threshold |
| Small dataset | Stratified K-Fold CV, K = 5 or 10 |
| Time-series | TimeSeriesSplit, never shuffle |
| Random Forest sanity check | OOB score |
| Gradient boosting overfit check | Early stopping on validation set |

---

## 1. Accuracy

`(TP + TN) / total`

**How to**
- `sklearn.metrics.accuracy_score(y_true, y_pred)`
- Pipeline: `model_evaluator.py:30`

**Pros**
- Intuitive, one number
- Fine when classes are roughly balanced

**Cons**
- **Catastrophic on imbalanced data** — 99% accuracy on a 99:1 dataset = predict majority always
- Doesn't reflect class-specific performance
- Threshold-dependent (uses hard predictions)

**Use when**: balanced classes AND all errors cost the same.

---

## 2. Precision

`TP / (TP + FP)` — of everything predicted positive, how many really are?

**How to**
- `precision_score(y_true, y_pred, average="weighted")`
- Pipeline uses `weighted` averaging (`model_evaluator.py:31`)

**Pros**
- Directly answers "can I trust a positive prediction?"
- Critical when false positives are expensive (spam filter, ad targeting)

**Cons**
- Ignores false negatives entirely
- Threshold-dependent
- Can be gamed by predicting positive only when extremely confident

**Use when**: false positives are costly.

---

## 3. Recall (Sensitivity, TPR)

`TP / (TP + FN)` — of all actual positives, how many did we catch?

**How to**
- `recall_score(y_true, y_pred, average="weighted")`
- Pipeline: `model_evaluator.py:32`

**Pros**
- Directly answers "are we missing positives?"
- Critical when false negatives are costly (cancer screening, fraud)

**Cons**
- Ignores false positives — trivially 100% if you predict positive for everyone
- Threshold-dependent
- Must always be reported alongside precision

**Use when**: false negatives are costly.

---

## 4. F1 Score

`2 * (P * R) / (P + R)` — harmonic mean of precision and recall.

**How to**
- `f1_score(y_true, y_pred, average="weighted")`
- Pipeline: `model_evaluator.py:33`

**Pros**
- Single number balancing P and R
- Better than accuracy on imbalanced data
- Penalises extreme tradeoffs (P=1, R=0.01 → F1 ≈ 0.02)

**Cons**
- Equal weighting may not match business cost ratio (use F-beta if not)
- Still threshold-dependent
- Harder to interpret than P or R alone

**Use when**: imbalanced data and you want one summary metric.

---

## 5. ROC-AUC

Area under the True-Positive-Rate vs False-Positive-Rate curve, swept across thresholds.

**How to**
- `roc_auc_score(y_true, y_proba)` — needs probabilities, not hard labels
- Pipeline: `model_evaluator.py:36`, plotted in `visualizer.py` via `RocCurveDisplay`

**Pros**
- **Threshold-independent** — measures ranking quality
- 0.5 = random, 1.0 = perfect
- Robust to mild class imbalance
- Good for comparing models before choosing an operating point

**Cons**
- Misleading on severe imbalance (FPR denominator dominated by majority)
- Doesn't reflect calibration — only ranking
- Hides where on the curve the model performs

**Use when**: comparing classifiers, choosing thresholds later.

---

## 6. PR-AUC (Average Precision)

Area under the Precision-Recall curve.

**How to**
- `average_precision_score(y_true, y_proba)`

**Pros**
- More informative than ROC-AUC on heavy class imbalance
- Focuses on the minority (positive) class
- Surfaces tradeoff at every threshold

**Cons**
- Less intuitive baseline (= positive class prevalence, not 0.5)
- Still threshold-independent — pick an operating point separately

**Use when**: imbalanced data, positive class is the one you care about.

---

## 7. Confusion Matrix

A 2x2 (or N×N) grid of predicted vs actual classes.

```
                Predicted
                Pos    Neg
Actual  Pos     TP     FN
        Neg     FP     TN
```

**How to**
- `sklearn.metrics.confusion_matrix(y_true, y_pred)`
- Plot: `ConfusionMatrixDisplay.from_predictions(...)` — pipeline: `visualizer.py:57`

**Pros**
- Full picture: all four error types visible
- Lets you re-derive any metric (precision, recall, specificity, NPV)
- Per-class diagonal for multi-class diagnosis

**Cons**
- Not a single number — harder to optimise against
- Threshold-dependent for binary

**Use when**: always look at it before trusting a single-number metric.

---

## 8. Averaging Modes (Multi-class)

For precision / recall / F1 with more than 2 classes you must pick how to average.

- **`micro`** — pool TP/FP/FN across classes, then compute. Equals accuracy for single-label classification.
- **`macro`** — unweighted mean across classes. Treats every class equally regardless of size.
- **`weighted`** — mean weighted by class support. Reflects overall performance, but hides minority-class failures. **(Pipeline default.)**

**Rule**:
- Care about minority classes equally → **macro**
- Care about overall correctness → **weighted**
- Reporting accuracy-like number → **micro**

---

## 9. Cross-Validation

Split training data into K folds, train on K-1, validate on the remaining one, rotate, average.

**How to**
- `sklearn.model_selection.cross_val_score(model, X, y, cv=K, scoring="roc_auc")`
- Pipeline: `model_trainer.py:126` uses `cv` from `config.yaml`
- For classification: prefer `StratifiedKFold` (sklearn does this by default when `cv` is an int and `y` is discrete)
- For time series: `TimeSeriesSplit` — never shuffle, never look ahead
- For grouped data (same user, same session): `GroupKFold`

**Pros**
- Much lower-variance estimate than a single train/test split
- Uses all data for both training and validation
- Easy to compare models / hyperparameters

**Cons**
- K× the training cost
- Pre-processing **must be inside the fold** (fit on train fold only) or you leak
- Naive K-fold on imbalanced data can produce folds with no positives → use stratified
- Doesn't replace a held-out test set — only validates during model selection

**Use when**: always for model selection. Always.

---

## 10. Overfitting Detection

The model is too tight to training data and generalises poorly.

**Signals**
- **Train/test gap** — train F1 0.99, test F1 0.78 → overfit. Pipeline flags this (`model_evaluator.py:69`)
- **CV variance** — high std across folds means unstable model
- **Learning curves** — train score keeps rising, val score plateaus or drops (`sklearn.model_selection.learning_curve`)
- **OOB score (Random Forest only)** — out-of-bag estimate, free validation from bootstrap leftovers. Pipeline supports this (`model_trainer.py:82,99`)

**Fixes**
- Reduce capacity: shallower trees, fewer estimators, lower polynomial degree
- Regularisation: L1/L2 for linear, `min_samples_leaf` / `max_depth` for trees, `reg_alpha` / `reg_lambda` for XGBoost/LightGBM
- More data, or augmentation
- **Early stopping** — XGBoost/LightGBM/CatBoost: monitor a validation set, stop when it stops improving (`early_stopping_rounds`)
- Bagging / ensembling

---

## Common Pitfalls

- **Reporting accuracy on imbalanced data** — use F1, PR-AUC, or per-class recall instead
- **Tuning hyperparameters on the test set** — you've leaked it. Use CV on the train set, touch test once
- **Computing AUC from hard predictions** — AUC needs `predict_proba`, not `predict`
- **Non-stratified CV on imbalanced classes** — some folds may have zero positives → undefined precision/recall
- **Picking the "best" model on a single CV split** — high variance; report mean ± std across folds
- **Optimising AUC, deploying with default 0.5 threshold** — AUC is threshold-agnostic; pick a threshold from the PR or ROC curve based on cost
- **Comparing F1 across datasets** — F1 baselines depend on class balance; not directly comparable
- **Ignoring calibration** — a 0.9 score should mean ~90% true positives. Use `CalibratedClassifierCV` or reliability curves if downstream decisions need probabilities

---

## Rule of Thumb

1. Balanced binary → **Accuracy + ROC-AUC + confusion matrix**
2. Imbalanced binary → **PR-AUC + recall @ fixed precision + confusion matrix**
3. Multi-class → **Macro F1 (fairness) or weighted F1 (overall) + per-class confusion matrix**
4. Time-series → **TimeSeriesSplit + same metric as above, never K-fold**
5. Always report **CV mean ± std**, not a single split
6. Always look at the **confusion matrix** before trusting any single number
7. Pick the threshold **after** training, from the curve, based on business cost
