# Product Requirements Document (PRD)
# Student Academic Performance Prediction System v2.0

## 1. Purpose

Build a machine learning system that predicts a student's final exam score (continuous, 0-100) from observable academic indicators collected during the semester. The system enables early identification of at-risk students and supports data-driven academic interventions.

## 2. Background

Version 1.0 of this system suffered from:
- Low accuracy (R2 = 0.6333) due to excessive noise in synthetic data
- Decision Tree overfitting (Train R2 near 1.0, CV R2 = 0.1846)
- No hyperparameter tuning (default sklearn parameters used)
- No fairness audit across demographic subgroups
- No model serialization for deployment

Version 2.0 addresses all of these limitations.

## 3. Requirements

### ISS-001: Dataset Generation
- Generate 1,000 student records with 13 raw features
- Include realistic inter-feature correlations
- Add controlled noise (sigma = 3.5, reduced from 8.0)
- Department-specific modifiers for realism

### ISS-002: Data Cleaning Pipeline
- IQR-based outlier capping (Winsorization)
- Median imputation for missing values
- Missingness indicator flags
- Duplicate removal

### ISS-003: Feature Engineering
- One-Hot Encoding for categorical variables (gender, department)
- 11 composite/interaction features:
  - internal_avg, internal_consistency, academic_index
  - attendance_bin, study_efficiency, engagement_score
  - backlog_penalty, high_performer_flag
  - gpa_attendance_interaction, exam_trend, total_academic_load

### ISS-004: Model Training
- Train 6 regression models:
  - Linear Regression, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting
- Hyperparameter tuning via GridSearchCV with 5-Fold CV
- StandardScaler normalization

### ISS-005: Model Evaluation
- Test metrics: RMSE, MAE, R2, MAPE
- Cross-validation R2
- Permutation Feature Importance
- Model coefficients for interpretability

### ISS-006: Fairness Audit
- Subgroup performance analysis by Gender (Male/Female)
- Subgroup performance analysis by Department (CS, IT, ECE, ME, CE)
- R2 parity threshold: within 0.05 across subgroups

### ISS-007: Model Serialization
- Serialize best model, scaler, feature names, and metrics to pickle
- Verification: reload and confirm identical predictions

### ISS-008: Visualization Dashboard
- 12-panel dark-themed dashboard
- Includes: score distribution, correlation heatmap, model comparison, residuals, feature importance, actual vs predicted

### ISS-009: Streamlit Web Application
- Interactive prediction UI
- Input sliders for all student features
- Real-time score prediction with performance band
- Student profile analysis and recommendations

## 4. Success Criteria

| Metric | Target |
|--------|--------|
| Test R2 | >= 0.85 |
| Test RMSE | <= 6.0 points |
| CV R2 | >= 0.55 |
| MAPE | <= 10% |
| Models Trained | >= 4 |
| Fairness Parity | R2 within 0.05 across subgroups |

## 5. Technology Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.x |
| Data | pandas, numpy |
| ML | scikit-learn |
| Visualization | matplotlib, seaborn |
| Web App | Streamlit |
| Report | fpdf2 |
| Serialization | pickle |

## 6. Deliverables

1. Dataset/ - Generated CSV dataset
2. Notebook/ - Complete Jupyter analysis notebook
3. Model/ - Serialized trained model pipeline
4. Streamlit_App/ - Interactive prediction web app
5. Documentation/ - PRD, Walkthrough, Dashboard, PDF Report
6. README.md - Project overview and instructions
7. requirements.txt - Python dependencies
