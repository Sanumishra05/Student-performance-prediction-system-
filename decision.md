# 🧠 Decision Log — Student Performance Prediction

> This document records all key technical and architectural decisions made during the project, including context, alternatives considered, and rationale.

---

## DEC-001 — Problem Framing: Regression vs Classification

**Date:** June 2026  
**Status:** ✅ Accepted  
**Deciders:** ML Team

### Context
The target variable `final_score` is a continuous value (0–100). We needed to decide whether to frame this as a **regression** (predict exact score) or **classification** (predict performance band: Fail/Poor/Average/Good/Excellent) problem.

### Decision
Frame as a **Regression problem**.

### Alternatives Considered
| Option | Pros | Cons |
|--------|------|------|
| Regression | Exact score prediction, richer output, more actionable | Harder to explain to non-technical stakeholders |
| Classification | Simpler output, easy to interpret | Loses granularity, binning is arbitrary |
| Both (ensemble) | Best of both | Over-engineering for v1 |

### Rationale
Exact score prediction allows educators to identify students at precise risk thresholds. Classification bands can always be derived post-hoc from predicted scores.

---

## DEC-002 — Missing Value Strategy: Imputation vs Deletion

**Date:** June 2026  
**Status:** ✅ Accepted  
**Deciders:** Data Team

### Context
~8% of values were missing across features like `assignment_avg`, `library_visits`, and `class_participation`.

### Decision
Use **Median Imputation** via `sklearn.SimpleImputer`.

### Alternatives Considered
| Strategy | Pros | Cons |
|----------|------|------|
| Drop rows with NaN | Clean dataset | Loses 8% of data (~40 students) |
| Mean Imputation | Simple | Sensitive to outliers |
| **Median Imputation** | Robust to outliers | Slight info loss |
| KNN Imputation | Most accurate | Slower, complex |
| Model-based Imputation | Best | Overly complex for current scale |

### Rationale
Median imputation is robust against the outlier skew present in `library_visits` and `num_backlogs`. At 500 records, losing 40 rows would be statistically significant.

---

## DEC-003 — Outlier Handling: Capping vs Removal

**Date:** June 2026  
**Status:** ✅ Accepted  
**Deciders:** Data Team

### Context
IQR analysis detected outliers in `num_backlogs` (25 records), `previous_gpa`, `internal_exam` scores, and attendance.

### Decision
**Winsorize (cap) outliers** at IQR bounds rather than removing them.

### Rationale
In academic data, extreme values (e.g., a student with 10 backlogs) are real and informative — not data entry errors. Removing them would introduce selection bias toward average students.

---

## DEC-004 — Feature Scaling: StandardScaler

**Date:** June 2026  
**Status:** ✅ Accepted  
**Deciders:** ML Team

### Decision
Apply **StandardScaler** (zero mean, unit variance) to all numeric features before model training.

### Alternatives Considered
| Scaler | Best For | Drawback |
|--------|----------|----------|
| StandardScaler | Linear models, gradient descent | Sensitive to extreme outliers |
| MinMaxScaler | Bounded data | Compressed by outliers |
| RobustScaler | Heavily skewed data | Less interpretable |
| None | Tree models | Linear models fail without scaling |

### Rationale
Linear Regression, Ridge, and Lasso are scale-sensitive; StandardScaler is the standard choice. Tree-based models (Random Forest, Gradient Boosting) are scale-invariant but the same scaler is applied uniformly for pipeline consistency.

---

## DEC-005 — Model Selection Strategy

**Date:** June 2026  
**Status:** ✅ Accepted  
**Deciders:** ML Team

### Decision
Train **6 diverse models** and select the best by R² on the test set, validated with 5-Fold cross-validation.

### Models Trained
| Model | Type | Regularization |
|-------|------|----------------|
| Linear Regression | Linear | None |
| Ridge Regression | Linear | L2 |
| Lasso Regression | Linear | L1 |
| Decision Tree | Non-linear | Depth limit |
| Random Forest | Ensemble | Bagging |
| Gradient Boosting | Ensemble | Boosting |

### Rationale
Starting with a linear baseline ensures we understand the base signal before adding complexity. Ensemble methods capture non-linear interactions. Running all six enables principled comparison.

---

## DEC-006 — Primary Evaluation Metric: R² with RMSE

**Date:** June 2026  
**Status:** ✅ Accepted  
**Deciders:** ML Team

### Decision
Use **R²** as the primary ranking metric, with **RMSE** as the tiebreaker. Report MAE and MAPE as supplementary metrics.

### Alternatives Considered
| Metric | Interpretation | Weakness |
|--------|---------------|----------|
| R² | Proportion of variance explained | Can be misleading with small N |
| RMSE | Error in same units as target | Penalizes large errors heavily |
| MAE | Average absolute error | Robust to outliers |
| MAPE | Percentage error | Undefined when target = 0 |

### Rationale
R² gives educators an intuitive "how well does this explain student performance" signal. RMSE in score-point units (e.g., ±4.95 points) is directly actionable.

---

## DEC-007 — Engineered Feature: `academic_index`

**Date:** June 2026  
**Status:** ✅ Accepted  
**Deciders:** ML Team

### Decision
Create a composite `academic_index = 0.4×internal_avg + 0.3×assignment_avg + 0.3×prev_gpa×10`

### Rationale
Domain knowledge suggests that continuous academic record (GPA, internal exams, assignments) is more predictive than any single signal. The weighted composite became the **strongest single predictor (r = 0.606)** confirming the hypothesis.

---

## DEC-008 — Train/Test Split: 80/20

**Date:** June 2026  
**Status:** ✅ Accepted

### Decision
Use an **80/20 train-test split** with `random_state=42` for reproducibility.

### Rationale
At n=500, an 80/20 split gives 400 training samples (sufficient for linear models) and 100 test samples (sufficient for metric stability). A 70/30 split would leave too few training samples; 90/10 too few for reliable test metrics.

---

## DEC-009 — Validation Strategy: 5-Fold Cross-Validation

**Date:** June 2026  
**Status:** ✅ Accepted

### Decision
Use **KFold(n_splits=5, shuffle=True)** cross-validation on the training set.

### Rationale
Cross-validation prevents overfitting to a specific train/test split and provides a more reliable estimate of generalization. 5-Fold is a standard choice at this dataset size (avoids high variance from fewer folds, avoids excessive computation from more).

---

## DEC-010 — Best Model: Ridge Regression

**Date:** June 2026  
**Status:** ✅ Accepted

### Context
After training all 6 models, Ridge and Linear Regression tied on test R² (0.6333), with Ridge having a marginally higher CV R² (0.5786 vs 0.5779).

### Decision
Select **Ridge Regression** as the production model.

### Rationale
- Ridge regularization prevents coefficient explosion on correlated features (e.g., `internal_exam1` and `internal_avg` are correlated)
- Ridge is more robust when deployed on new student cohorts (new data may differ slightly from training distribution)
- Both interpretable and explainable to educators (each feature has a meaningful coefficient)
