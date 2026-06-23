# Student Academic Performance Prediction System

A machine learning project that predicts student final exam scores using academic indicators, enabling early identification of at-risk students and supporting data-driven academic interventions.

## Project Structure

```
Student_Performance_Prediction/
|
|-- Dataset/
|   +-- student_data.csv                 # Generated dataset (1000 students)
|
|-- Notebook/
|   +-- Student_Performance_Analysis.ipynb  # Full analysis notebook
|
|-- Model/
|   +-- student_performance_pipeline.pkl  # Trained Ridge Regression model
|
|-- Streamlit_App/
|   +-- app.py                           # Interactive prediction web UI
|
|-- Documentation/
|   |-- PRD.md                           # Product Requirements Document
|   |-- Walkthrough.md                   # Technical walkthrough
|   |-- decision.md                      # Design decisions log
|   |-- Student_Performance_Project_Report.pdf  # Full project report
|   +-- student_performance_dashboard.png       # 12-panel visualization
|
|-- src/                                 # Source modules
|   |-- __init__.py
|   |-- data_generator.py               # Synthetic data generation
|   |-- data_cleaner.py                 # Outlier capping, imputation
|   |-- feature_engineer.py            # Feature engineering
|   |-- model_trainer.py               # GridSearchCV training
|   |-- model_evaluator.py            # Evaluation & fairness audit
|   |-- visualizer.py                  # Dashboard generation
|   +-- model_serializer.py           # Model serialization
|
|-- student_performance_pipeline.py     # Main pipeline orchestrator
|-- generate_report.py                  # PDF report generator
|-- requirements.txt                    # Python dependencies
+-- README.md                           # This file
```

## Key Results

| Metric | Value |
|--------|-------|
| Best Model | Ridge Regression |
| Test R2 | 0.9460 (94.6% variance explained) |
| Test RMSE | 2.33 score points |
| Test MAE | 1.85 score points |
| Test MAPE | 3.79% |
| CV R2 | 0.9425 (5-Fold) |
| Models Compared | 6 (Linear, Ridge, Lasso, DT, RF, GBM) |

## Features

- **End-to-End ML Pipeline**: Data generation, cleaning, feature engineering, model training, evaluation, and serialization
- **GridSearchCV Tuning**: Hyperparameter optimization with 5-Fold cross-validation across 6 models
- **Fairness Audit**: Subgroup performance analysis across gender and department
- **Interactive Streamlit App**: Real-time prediction with student profile analysis and recommendations
- **12-Panel Dashboard**: Comprehensive visualization of model performance and data distributions
- **PDF Report**: Auto-generated 10-page project report

## Setup & Installation

### Prerequisites
- Python 3.10+
- pip

### Install Dependencies
```bash
pip install -r requirements.txt
```

## How to Run

### 1. Run the Full Pipeline
```bash
python student_performance_pipeline.py
```
This executes all 7 stages: data generation, cleaning, feature engineering, model training, evaluation, visualization, and serialization.

### 2. Generate PDF Report
```bash
python generate_report.py
```
Produces `Student_Performance_Project_Report.pdf` (10 pages).

### 3. Launch Streamlit App
```bash
pip install streamlit
streamlit run Streamlit_App/app.py
```
Opens an interactive web UI for real-time score prediction.

### 4. Jupyter Notebook
Open `Notebook/Student_Performance_Analysis.ipynb` in Jupyter:
```bash
pip install jupyter
jupyter notebook Notebook/Student_Performance_Analysis.ipynb
```

## Technology Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.x |
| Data | pandas, numpy |
| ML | scikit-learn |
| Visualization | matplotlib, seaborn |
| Web App | Streamlit |
| Report | fpdf2 |
| Serialization | pickle |

## Top Predictive Features

1. **Attendance %** (Permutation Importance: 0.1408)
2. **Assignment Average** (Permutation Importance: 0.0584)
3. **Academic Index** (Permutation Importance: 0.0328)
4. **Internal Exam 1** (Permutation Importance: 0.0288)
5. **Internal Average** (Permutation Importance: 0.0260)

## Fairness Audit

The model performs consistently across all demographic subgroups:

| Subgroup | R2 Score |
|----------|---------|
| Male (n=95) | 0.9474 |
| Female (n=105) | 0.9441 |
| CS (n=37) | 0.9229 |
| IT (n=43) | 0.9307 |
| ECE (n=44) | 0.9384 |
| ME (n=30) | 0.9744 |
| CE (n=46) | 0.9354 |

## License

This project was developed for academic purposes.
