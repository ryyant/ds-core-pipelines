# Categorical Feature Handling

Notes on the industry-standard ways to encode categorical variables for ML models.

---

## Quick Decision Guide

| Situation | Default Choice |
|---|---|
| Low cardinality (< 10–15 unique values), linear model | One-Hot Encoding |
| Low cardinality, tree-based model | Ordinal / Label Encoding |
| Ordered categories (e.g. `low/med/high`) | Ordinal Encoding |
| High cardinality (100s–1000s) | Target / Frequency / Hash Encoding |
| Very high cardinality + neural net | Embeddings |
| Using CatBoost | Pass raw categoricals, let it handle them |
| Credit / risk scoring | Weight of Evidence (WoE) |

---

## 1. One-Hot Encoding (OHE)

Creates one binary column per category.

**How to**
- `pd.get_dummies(df, columns=[...])`
- `sklearn.preprocessing.OneHotEncoder(handle_unknown="ignore")`
- Drop one column (`drop="first"`) to avoid multicollinearity in linear models

**Pros**
- No false ordinal relationship introduced
- Works with any model (linear, tree, NN)
- Interpretable — each column is a yes/no flag

**Cons**
- Explodes dimensionality with high cardinality
- Sparse matrices → slower trees, more memory
- New categories at inference must be handled (`handle_unknown="ignore"`)
- Correlated dummy columns can hurt linear models if `drop` not applied

**Use when**: low cardinality, linear/logistic regression, SVM, KNN, neural nets.

---

## 2. Ordinal / Label Encoding

Map each category to an integer.

**How to**
- `sklearn.preprocessing.OrdinalEncoder` (for features)
- `LabelEncoder` (intended for **targets**, not features — but widely misused)
- Manual mapping for known order: `{"low": 0, "med": 1, "high": 2}`

**Pros**
- Compact — one column instead of N
- Fast and memory-efficient
- Trees split on it fine (they don't assume linearity)

**Cons**
- Implies an order that may not exist (`red=1, blue=2, green=3` is meaningless)
- Hurts linear models, KNN, SVM, neural nets — they treat the integer as numeric distance
- Random integer assignment → arbitrary tree splits

**Use when**: tree-based models (RF, XGBoost, LightGBM) OR genuinely ordinal data.

---

## 3. Target / Mean Encoding

Replace each category with the mean of the target for that category.

**How to**
- `category_encoders.TargetEncoder`
- Compute on **train only**, apply to test
- Add **smoothing** (Bayesian / prior) to shrink small-group estimates toward the global mean
- Use **K-fold** target encoding to reduce leakage

**Pros**
- Single column regardless of cardinality
- Carries predictive signal directly
- Excellent for high-cardinality features (zip code, user_id, product_id)

**Cons**
- **Target leakage** if computed naively on full data — overfits hard
- Needs smoothing for rare categories
- Distribution shift if test categories differ from train
- Less interpretable than OHE

**Use when**: high cardinality + supervised learning. Always with cross-validated encoding.

---

## 4. Frequency / Count Encoding

Replace each category with its count (or frequency) in the training set.

**How to**
- `df[col].map(df[col].value_counts())`
- `category_encoders.CountEncoder`

**Pros**
- Trivial to compute, no target leakage
- Captures "rarity" signal — sometimes predictive on its own
- Single column, scales to high cardinality

**Cons**
- Two different categories with the same count collide
- No relationship to target → may be useless
- Sensitive to train/test distribution shift

**Use when**: high cardinality and rarity itself is informative (fraud, anomaly).

---

## 5. Binary Encoding

Convert category to integer, then to binary, split bits across columns.

**How to**
- `category_encoders.BinaryEncoder`

**Pros**
- Far fewer columns than OHE for high cardinality (`log2(N)` vs `N`)
- No target leakage

**Cons**
- Bit columns are not individually interpretable
- Implies arbitrary structure based on integer assignment order
- Rarely the best choice — usually target or hash encoding wins

**Use when**: medium-high cardinality where OHE explodes but you want no target dependence.

---

## 6. Hash Encoding (Feature Hashing)

Hash category into a fixed number of buckets.

**How to**
- `sklearn.feature_extraction.FeatureHasher`
- `category_encoders.HashingEncoder`

**Pros**
- Fixed output dimension regardless of cardinality
- Handles unseen categories at inference automatically
- Memory-efficient, streaming-friendly

**Cons**
- **Hash collisions** — different categories map to the same bucket
- Not interpretable
- Lose information; choice of `n_features` is a tuning knob

**Use when**: extremely high cardinality (millions), online learning, text-like categoricals.

---

## 7. Weight of Evidence (WoE)

`WoE = ln(P(category | y=1) / P(category | y=0))`

**How to**
- `category_encoders.WOEEncoder`
- Binary classification only

**Pros**
- Industry standard in credit scoring and risk modeling
- Monotonic with target — great for logistic regression
- Naturally pairs with Information Value (IV) for feature selection

**Cons**
- Binary target only (extensions exist but uncommon)
- Same leakage risk as target encoding — needs CV or holdout
- Undefined for categories where one class is absent (needs Laplace smoothing)

**Use when**: credit scoring, churn, fraud — anywhere logistic regression + interpretability matter.

---

## 8. Embeddings (Learned)

Train a low-dim dense vector per category as part of a neural network.

**How to**
- `nn.Embedding` (PyTorch) / `tf.keras.layers.Embedding`
- Dim heuristic: `min(50, (cardinality + 1) // 2)`

**Pros**
- Captures semantic similarity between categories
- Scales to very high cardinality
- Reusable across tasks (transfer learning)

**Cons**
- Requires neural net + enough data to learn meaningful vectors
- Black box — hard to interpret
- Cold-start problem for unseen categories

**Use when**: deep learning, very high cardinality, lots of data.

---

## 9. CatBoost's Built-in Handling

CatBoost uses **ordered target statistics** — a leakage-safe target encoding done internally.

**How to**
- Pass `cat_features=[col_indices_or_names]` to `CatBoostClassifier/Regressor`
- Do **not** encode beforehand

**Pros**
- Best-in-class for mixed numeric + high-cardinality categorical data
- No manual encoding, no leakage if used correctly
- Handles missing values too

**Cons**
- Locked to CatBoost
- Slower training than LightGBM/XGBoost on pure numeric data

**Use when**: tabular data with many categoricals and you can pick the model.

---

## Common Pitfalls

- **Fitting the encoder on full data (train + test)** → leakage. Always `fit` on train, `transform` on test.
- **Using `LabelEncoder` on features** — it's for targets. Use `OrdinalEncoder` for features.
- **One-hot encoding a feature with 10,000 categories** → 10,000 sparse columns. Use target/hash instead.
- **Target encoding without smoothing or CV** → severe overfit on small groups.
- **Ignoring unseen categories at inference** → crash or silent miscoding. Always set `handle_unknown`.
- **Treating ordinal data as nominal** (e.g. OHE-ing `["low","med","high"]`) — wastes the order signal.

---

## Rule of Thumb

1. Trees + low cardinality → **Ordinal**
2. Trees + high cardinality → **Target (CV)** or **CatBoost native**
3. Linear/NN + low cardinality → **One-Hot**
4. Linear/NN + high cardinality → **Target (CV)** or **Embeddings**
5. Credit/risk → **WoE**
6. Streaming / massive cardinality → **Hash**
