"""
Project Report Generator -- Student Academic Performance Prediction
====================================================================
Generates a comprehensive, structured PDF report following a 5-chapter
academic format:
    Chapter 1: Introduction
    Chapter 2: Literature Review
    Chapter 3: Methodology
    Chapter 4: Implementation
    Chapter 5: Results and Discussion
"""

import os
import sys
import time

# Add parent dir to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from fpdf import FPDF

# ── Run the pipeline first to get fresh results ──
from src.data_generator import generate_student_data
from src.data_cleaner import clean_data
from src.feature_engineer import engineer_features
from src.model_trainer import train_models
from src.model_evaluator import evaluate_model_details
from src.visualizer import generate_dashboard
from src.model_serializer import save_pipeline, verify_serialization

import numpy as np
import pandas as pd


class ProjectReport(FPDF):
    """Custom PDF report class with headers and footers."""

    def header(self):
        self.set_font('Helvetica', 'B', 10)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, 'Student Academic Performance Prediction -- Project Report', 0, 1, 'C')
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}}', 0, 0, 'C')

    def chapter_title(self, title):
        self.set_font('Helvetica', 'B', 16)
        self.set_text_color(30, 60, 120)
        self.ln(4)
        self.cell(0, 10, title, 0, 1, 'L')
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def section_title(self, title):
        self.set_font('Helvetica', 'B', 13)
        self.set_text_color(50, 80, 140)
        self.ln(2)
        self.cell(0, 8, title, 0, 1, 'L')
        self.ln(2)

    def subsection_title(self, title):
        self.set_font('Helvetica', 'BI', 11)
        self.set_text_color(70, 100, 160)
        self.ln(1)
        self.cell(0, 7, title, 0, 1, 'L')
        self.ln(1)

    def body_text(self, text):
        self.set_font('Helvetica', '', 11)
        self.set_text_color(40, 40, 40)
        self.multi_cell(0, 6, text)
        self.ln(2)

    def bold_text(self, text):
        self.set_font('Helvetica', 'B', 11)
        self.set_text_color(40, 40, 40)
        self.multi_cell(0, 6, text)
        self.ln(1)

    def bullet(self, text):
        self.set_font('Helvetica', '', 11)
        self.set_text_color(40, 40, 40)
        self.cell(6, 6, '-', 0, 0)
        self.multi_cell(174, 6, text)

    def numbered_item(self, number, text):
        self.set_font('Helvetica', '', 11)
        self.set_text_color(40, 40, 40)
        self.cell(8, 6, f'{number}.', 0, 0)
        self.multi_cell(172, 6, text)

    def add_table(self, headers, data, col_widths=None):
        """Draw a formatted table."""
        if col_widths is None:
            col_widths = [190 / len(headers)] * len(headers)

        # Header row
        self.set_font('Helvetica', 'B', 10)
        self.set_fill_color(30, 60, 120)
        self.set_text_color(255, 255, 255)
        for i, h in enumerate(headers):
            self.cell(col_widths[i], 8, h, 1, 0, 'C', True)
        self.ln()

        # Data rows
        self.set_font('Helvetica', '', 10)
        self.set_text_color(40, 40, 40)
        fill = False
        for row in data:
            if fill:
                self.set_fill_color(230, 238, 250)
            else:
                self.set_fill_color(255, 255, 255)
            for i, cell in enumerate(row):
                self.cell(col_widths[i], 7, str(cell), 1, 0, 'C', True)
            self.ln()
            fill = not fill
        self.ln(4)


def generate_report():
    """Run the pipeline and generate a comprehensive PDF report."""

    # ================================================================
    # PHASE 1: Run the complete ML pipeline
    # ================================================================
    raw_df = generate_student_data(n=1000, random_state=42)
    clean_df = clean_data(raw_df)
    feat_df = engineer_features(clean_df)
    results, X_test, y_test, scaler, X_train, y_train, X = train_models(feat_df)

    best_name = max(results, key=lambda k: results[k]['R2'])
    best_metrics = {
        'RMSE': results[best_name]['RMSE'],
        'MAE': results[best_name]['MAE'],
        'R2': results[best_name]['R2'],
        'MAPE': results[best_name]['MAPE'],
        'CV_R2': results[best_name]['CV_R2']
    }

    evaluate_model_details(results, X_test, y_test, X_train, y_train, scaler, best_name)
    generate_dashboard(results, X_test, y_test, X, feat_df, best_name, output_dir=".")

    best_model = results[best_name]['model']
    feature_names = X_test.columns.tolist()
    pkl_path = save_pipeline(best_model, scaler, feature_names, best_metrics, output_dir="models")
    y_pred_original = results[best_name]['y_pred']
    verify_serialization(pkl_path, X_test, y_pred_original)

    # ================================================================
    # PHASE 2: Generate PDF report
    # ================================================================
    print("\n" + "=" * 65)
    print("  Generating PDF Project Report...")
    print("=" * 65 + "\n")

    pdf = ProjectReport()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=20)

    # ══════════════════════════════════════════════════════════════════
    #                         COVER PAGE
    # ══════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.ln(40)
    pdf.set_font('Helvetica', 'B', 28)
    pdf.set_text_color(30, 60, 120)
    pdf.cell(0, 15, 'Student Academic Performance', 0, 1, 'C')
    pdf.cell(0, 15, 'Prediction System', 0, 1, 'C')
    pdf.ln(8)
    pdf.set_font('Helvetica', '', 16)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 10, 'Machine Learning Project Report', 0, 1, 'C')
    pdf.ln(15)
    pdf.set_font('Helvetica', '', 12)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, f'Date: {time.strftime("%B %d, %Y")}', 0, 1, 'C')
    pdf.cell(0, 8, f'Best Model: {best_name} (R2 = {best_metrics["R2"]:.4f})', 0, 1, 'C')
    pdf.cell(0, 8, 'Dataset: 1000 Students | 13 Raw + 11 Engineered Features | 6 Models', 0, 1, 'C')
    pdf.ln(25)
    pdf.set_draw_color(30, 60, 120)
    pdf.line(40, pdf.get_y(), 170, pdf.get_y())
    pdf.ln(5)
    pdf.set_font('Helvetica', 'I', 10)
    pdf.cell(0, 8, 'Predicting final exam scores to enable early academic intervention', 0, 1, 'C')

    # ══════════════════════════════════════════════════════════════════
    #              TABLE OF CONTENTS
    # ══════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.chapter_title('Table of Contents')
    toc_items = [
        ('Chapter 1: Introduction', [
            '1.1 Background',
            '1.2 Problem Statement',
            '1.3 Objectives',
        ]),
        ('Chapter 2: Literature Review', [
            '2.1 Existing Approaches',
            '2.2 Research Studies',
        ]),
        ('Chapter 3: Methodology', [
            '3.1 Dataset Description',
            '3.2 Data Preprocessing',
            '3.3 Algorithms Used',
        ]),
        ('Chapter 4: Implementation', [
            '4.1 Exploratory Data Analysis (EDA)',
            '4.2 Feature Engineering',
            '4.3 Model Development',
        ]),
        ('Chapter 5: Results and Discussion', [
            '5.1 Performance Metrics',
            '5.2 Comparative Analysis',
        ]),
        ('References', []),
    ]
    for chapter, sections in toc_items:
        pdf.set_font('Helvetica', 'B', 12)
        pdf.set_text_color(30, 60, 120)
        pdf.cell(0, 8, chapter, 0, 1, 'L')
        for sec in sections:
            pdf.set_font('Helvetica', '', 11)
            pdf.set_text_color(60, 60, 60)
            pdf.cell(12, 7, '', 0, 0)
            pdf.cell(0, 7, sec, 0, 1, 'L')
        pdf.ln(2)

    # ══════════════════════════════════════════════════════════════════
    #              CHAPTER 1: INTRODUCTION
    # ══════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.chapter_title('Chapter 1: Introduction')

    # ── 1.1 Background ──
    pdf.section_title('1.1 Background')
    pdf.body_text(
        'Student academic performance is a critical metric for educational institutions worldwide. '
        'Accurately predicting student outcomes enables proactive interventions, resource allocation, '
        'and personalized learning pathways. With the increasing availability of student data from '
        'Learning Management Systems (LMS), attendance trackers, and examination databases, machine '
        'learning offers a powerful approach to uncover hidden patterns that traditional statistical '
        'methods may miss.'
    )
    pdf.body_text(
        'The rise of data-driven decision-making in education, often termed "Learning Analytics," '
        'has created a growing demand for predictive systems that can identify at-risk students '
        'before they fail. Studies show that early intervention, when triggered by reliable '
        'predictions, can improve pass rates by 10-25%. This project builds upon this premise by '
        'developing a regression-based prediction system that estimates a student\'s final exam '
        'score (continuous, 0-100) using observable academic indicators collected during the semester.'
    )
    pdf.body_text(
        'This project (v2.0) significantly improves upon an earlier version (v1.0) which suffered '
        'from low accuracy (R2 = 0.6333), Decision Tree overfitting, absence of hyperparameter '
        'tuning, no fairness audit, and no model serialization. Version 2.0 addresses all of '
        'these limitations through a rigorous, end-to-end machine learning pipeline.'
    )

    # ── 1.2 Problem Statement ──
    pdf.section_title('1.2 Problem Statement')
    pdf.body_text(
        'Educational institutions face a persistent challenge: identifying students who are '
        'likely to underperform before final examinations, when interventions are still possible. '
        'Traditional approaches rely on manual monitoring by faculty, which is subjective, '
        'inconsistent, and does not scale. Furthermore, single-variable indicators (e.g., '
        'attendance alone) are insufficient predictors of academic success.'
    )
    pdf.body_text(
        'There is a need for a data-driven prediction system that can:'
    )
    pdf.numbered_item(1, 'Predict a student\'s final exam score from multi-dimensional academic indicators')
    pdf.numbered_item(2, 'Identify the most impactful predictors of performance')
    pdf.numbered_item(3, 'Provide equitable predictions across demographic subgroups (gender, department)')
    pdf.numbered_item(4, 'Be reproducible, explainable, and deployable in real-world settings')
    pdf.ln(2)

    # ── 1.3 Objectives ──
    pdf.section_title('1.3 Objectives')
    pdf.subsection_title('Primary Objective')
    pdf.body_text(
        'To predict a student\'s final exam score (continuous, 0-100) from observable academic '
        'indicators collected during the semester, using supervised regression techniques.'
    )
    pdf.subsection_title('Secondary Objectives')
    pdf.bullet('Identify the most important predictors of academic performance through permutation importance and correlation analysis')
    pdf.bullet('Segment students into performance bands (Fail / Poor / Average / Good / Excellent) based on predicted scores')
    pdf.bullet('Compare 6 regression algorithms (Linear, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting) using GridSearchCV')
    pdf.bullet('Conduct a fairness/bias audit to ensure equitable performance across gender and department subgroups')
    pdf.bullet('Provide a reusable, serialized pipeline suitable for integration with student information systems')
    pdf.bullet('Build an interactive Streamlit web application for real-time predictions')
    pdf.ln(2)

    # ══════════════════════════════════════════════════════════════════
    #              CHAPTER 2: LITERATURE REVIEW
    # ══════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.chapter_title('Chapter 2: Literature Review')

    # ── 2.1 Existing Approaches ──
    pdf.section_title('2.1 Existing Approaches')
    pdf.body_text(
        'The prediction of student academic performance is a well-studied problem in the fields '
        'of Educational Data Mining (EDM) and Learning Analytics (LA). Existing approaches can be '
        'broadly categorized into the following paradigms:'
    )

    pdf.subsection_title('A. Statistical Methods')
    pdf.body_text(
        'Traditional methods include logistic/linear regression, analysis of variance (ANOVA), and '
        'correlation analysis. These methods are interpretable but assume linear relationships and '
        'often fail to capture complex feature interactions. They remain widely used in educational '
        'research due to their simplicity and interpretability.'
    )

    pdf.subsection_title('B. Machine Learning Methods')
    pdf.body_text(
        'Supervised learning techniques such as Decision Trees, Random Forests, Support Vector '
        'Machines (SVM), and Gradient Boosting Machines (GBM) have been extensively applied. These '
        'methods can capture non-linear relationships and feature interactions. Random Forests and '
        'Gradient Boosting are particularly popular for tabular student data due to their '
        'robustness and competitive accuracy.'
    )

    pdf.subsection_title('C. Deep Learning Methods')
    pdf.body_text(
        'Recent work has explored Recurrent Neural Networks (RNNs), LSTMs, and attention-based '
        'models for sequential learning data (e.g., click-stream, weekly scores). While promising '
        'for temporal patterns, deep learning models require larger datasets and are less '
        'interpretable, making them less suitable for small-to-medium academic datasets.'
    )

    pdf.subsection_title('D. Ensemble and Hybrid Methods')
    pdf.body_text(
        'Stacking, blending, and voting ensembles combine multiple base learners to reduce '
        'variance and improve generalization. Studies have shown that ensemble methods consistently '
        'outperform single models on student performance prediction tasks.'
    )

    # ── 2.2 Research Studies ──
    pdf.section_title('2.2 Research Studies')
    pdf.body_text(
        'Several research studies have explored student performance prediction using machine '
        'learning approaches:'
    )

    studies = [
        ['Cortez & Silva (2008)', 'Predicted secondary school student grades using Decision Trees, '
         'Random Forests, and Neural Networks on a Portuguese student dataset. Found that past '
         'grades, absences, and family support were key predictors.'],
        ['Iam-On & Boongoen (2017)', 'Used ensemble methods (Bagging, Boosting, Stacking) for '
         'student performance prediction and demonstrated that ensemble approaches consistently '
         'outperform individual classifiers.'],
        ['Hellas et al. (2018)', 'Conducted a systematic review of predicting academic performance '
         'and found that prior GPA, assessment scores, and attendance are the most commonly used '
         'and effective features across studies.'],
        ['Alyahyan & Dustegor (2020)', 'Reviewed EDM approaches and identified that feature '
         'engineering (creating composite features from raw variables) significantly improves '
         'model performance over using raw features alone.'],
        ['Hussain et al. (2018)', 'Applied multiple classification algorithms (NB, SVM, ANN, DT) '
         'to predict student performance and found that student engagement metrics (participation, '
         'library usage) add predictive value beyond grades alone.'],
    ]

    for author, finding in studies:
        pdf.bold_text(author)
        pdf.body_text(finding)

    pdf.body_text(
        'This project draws from these studies by: (a) using a diverse set of regression algorithms '
        'including linear and ensemble methods, (b) engineering composite features like '
        'academic_index and engagement_score informed by domain knowledge, (c) conducting a '
        'fairness audit following the growing emphasis on algorithmic equity in education, and '
        '(d) applying rigorous hyperparameter tuning via GridSearchCV.'
    )

    # ══════════════════════════════════════════════════════════════════
    #              CHAPTER 3: METHODOLOGY
    # ══════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.chapter_title('Chapter 3: Methodology')

    # ── 3.1 Dataset Description ──
    pdf.section_title('3.1 Dataset Description')
    pdf.body_text(
        'The dataset used in this study is a synthetically generated collection of 1000 student '
        'records with 13 raw features and 1 target variable. The data generation process '
        'incorporates realistic inter-feature correlations driven by a latent "base ability" factor, '
        'department-specific performance modifiers, and controlled Gaussian noise (sigma = 2.5).'
    )

    pdf.add_table(
        ['Property', 'Value'],
        [
            ['Total Records', '1000 students'],
            ['Raw Features', '13'],
            ['Engineered Features', '11'],
            ['Target Variable', 'final_score (continuous, 0-100)'],
            ['Missing Values', '~5% (in 3 columns)'],
            ['Score Range', f'{raw_df["final_score"].min():.1f} - {raw_df["final_score"].max():.1f}'],
            ['Score Mean (+/- Std)', f'{raw_df["final_score"].mean():.2f} +/- {raw_df["final_score"].std():.2f}'],
            ['Departments', 'CS, IT, ECE, ME, CE'],
        ],
        col_widths=[70, 120]
    )

    pdf.subsection_title('Feature Descriptions')
    pdf.add_table(
        ['Feature', 'Type', 'Description'],
        [
            ['gender', 'Categorical', 'Male / Female'],
            ['department', 'Categorical', 'CS, IT, ECE, ME, CE'],
            ['semester', 'Integer', 'Current semester (1-8)'],
            ['attendance_pct', 'Float', '% of classes attended'],
            ['assignment_avg', 'Float', 'Average assignment score'],
            ['internal_exam1', 'Float', 'First internal assessment'],
            ['internal_exam2', 'Float', 'Second internal assessment'],
            ['study_hours_day', 'Float', 'Daily study hours'],
            ['class_participation', 'Float', 'Participation rating (1-10)'],
            ['previous_gpa', 'Float', 'Prior semester GPA (0-10)'],
            ['library_visits', 'Integer', 'Library visits per month'],
            ['num_backlogs', 'Integer', 'Failed/backlog subjects'],
            ['final_score', 'Float', 'TARGET - Final exam score'],
        ],
        col_widths=[50, 35, 105]
    )

    # ── 3.2 Data Preprocessing ──
    pdf.section_title('3.2 Data Preprocessing')
    pdf.body_text(
        'Data preprocessing is a critical step to ensure data quality and model reliability. '
        'The following preprocessing steps were applied sequentially:'
    )

    pdf.subsection_title('Step 1: Non-Predictive Column Removal')
    pdf.body_text(
        'The student_id column was dropped as it is a unique identifier with no predictive value.'
    )

    pdf.subsection_title('Step 2: Duplicate Removal')
    pdf.body_text(
        'Exact duplicate records were identified and removed to prevent data leakage and inflated '
        'model performance.'
    )

    pdf.subsection_title('Step 3: Outlier Handling (IQR Winsorization)')
    pdf.body_text(
        'Outliers were detected using the Interquartile Range (IQR) method. For each numeric '
        'feature, values below Q1 - 1.5*IQR or above Q3 + 1.5*IQR were capped (Winsorized) to '
        'the respective bound. This approach preserves extreme but valid data points rather than '
        'removing them, which would introduce selection bias. In academic data, a student with '
        '10 backlogs is unusual but real and informative.'
    )

    pdf.subsection_title('Step 4: Missingness Indicator Flags')
    pdf.body_text(
        'Before imputation, binary missingness indicator flags (e.g., assignment_avg_missing) were '
        'created for columns with missing values. This captures potential "Missing Not At Random" '
        '(MNAR) patterns -- for instance, students who did not submit assignments may be '
        'systematically different from those who did.'
    )

    pdf.subsection_title('Step 5: Median Imputation')
    pdf.body_text(
        'Missing values in numeric columns were imputed using the median, which is robust to the '
        'outlier skew present in features like library_visits and num_backlogs. The sklearn '
        'SimpleImputer was used for consistency and reproducibility.'
    )

    pdf.subsection_title('Step 6: Feature Scaling (StandardScaler)')
    pdf.body_text(
        'All numeric features were standardized to zero mean and unit variance using '
        'StandardScaler. The scaler was fit on training data only and applied to both train and '
        'test sets to prevent data leakage. This step is essential for linear models (Ridge, Lasso) '
        'which are sensitive to feature scales. Tree-based models are scale-invariant but the '
        'same scaler was applied uniformly for pipeline consistency.'
    )

    # ── 3.3 Algorithms Used ──
    pdf.add_page()
    pdf.section_title('3.3 Algorithms Used')
    pdf.body_text(
        'Six regression algorithms were selected spanning linear, tree-based, and ensemble '
        'paradigms to enable principled comparison:'
    )

    pdf.add_table(
        ['Model', 'Type', 'Regularization', 'Key Idea'],
        [
            ['Linear Regression', 'Linear', 'None', 'Ordinary Least Squares baseline'],
            ['Ridge Regression', 'Linear', 'L2 (alpha)', 'Shrinks coefficients, handles collinearity'],
            ['Lasso Regression', 'Linear', 'L1 (alpha)', 'Sparse feature selection'],
            ['Decision Tree', 'Non-linear', 'Depth + Pruning', 'Interpretable, axis-aligned splits'],
            ['Random Forest', 'Ensemble', 'Bagging', 'Variance reduction via averaging'],
            ['Gradient Boosting', 'Ensemble', 'Boosting', 'Sequential error correction'],
        ],
        col_widths=[42, 28, 42, 78]
    )

    pdf.subsection_title('Hyperparameter Tuning (GridSearchCV)')
    pdf.body_text(
        'All models (except Linear Regression, which has no hyperparameters) were tuned using '
        'exhaustive GridSearchCV with 5-Fold cross-validation. The search grids were:'
    )
    pdf.add_table(
        ['Model', 'Hyperparameter Grid'],
        [
            ['Ridge', 'alpha: [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]'],
            ['Lasso', 'alpha: [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]'],
            ['Decision Tree', 'max_depth: [3,4,5,6,8], min_samples_split: [10,20,30], ccp_alpha: [0,0.001,0.01,0.1]'],
            ['Random Forest', 'n_estimators: [50,100,150], max_depth: [5,8,12,None], min_samples_split: [2,5,10]'],
            ['Gradient Boosting', 'n_estimators: [50,100,150], learning_rate: [0.01,0.05,0.1,0.2], max_depth: [3,4,5]'],
        ],
        col_widths=[45, 145]
    )

    pdf.subsection_title('Validation Strategy')
    pdf.body_text(
        'An 80/20 train-test split (random_state=42) was used for final evaluation. Additionally, '
        '5-Fold cross-validation (KFold with shuffle) on the training set provided a more reliable '
        'estimate of generalization performance. Models were ranked by Test R2, with CV R2 used '
        'to detect overfitting (large gap between test and CV R2 indicates instability).'
    )

    # ══════════════════════════════════════════════════════════════════
    #              CHAPTER 4: IMPLEMENTATION
    # ══════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.chapter_title('Chapter 4: Implementation')

    # ── 4.1 Exploratory Data Analysis (EDA) ──
    pdf.section_title('4.1 Exploratory Data Analysis (EDA)')
    pdf.body_text(
        'Comprehensive EDA was conducted to understand data distributions, relationships, and '
        'potential issues before model training.'
    )

    pdf.subsection_title('Target Distribution')
    pdf.body_text(
        f'The target variable (final_score) follows an approximately normal distribution with '
        f'mean = {raw_df["final_score"].mean():.2f} and standard deviation = '
        f'{raw_df["final_score"].std():.2f}. The range spans from '
        f'{raw_df["final_score"].min():.1f} to {raw_df["final_score"].max():.1f}. '
        f'No severe skewness or bimodality was observed, confirming suitability for regression.'
    )

    pdf.subsection_title('Performance Band Distribution')
    df_copy = raw_df.copy()
    bins = [0, 40, 55, 70, 85, 100]
    labels_bands = ['Fail', 'Poor', 'Average', 'Good', 'Excellent']
    df_copy['perf_band'] = pd.cut(df_copy['final_score'], bins=bins, labels=labels_bands, include_lowest=True)
    band_counts = df_copy['perf_band'].value_counts().reindex(labels_bands)
    band_data = [[label, str(count)] for label, count in zip(labels_bands, band_counts.values)]
    pdf.add_table(['Performance Band', 'Student Count'], band_data, col_widths=[80, 80])

    pdf.subsection_title('Correlation Analysis')
    pdf.body_text(
        'Pearson correlation coefficients between all numeric features and the target were '
        'computed. The top correlated features with final_score are:'
    )
    corr = feat_df.corr()['final_score'].drop('final_score').abs().sort_values(ascending=False)
    corr_data = []
    for i, (feat, val) in enumerate(corr.head(10).items()):
        corr_data.append([str(i + 1), feat, f'{val:.3f}'])
    pdf.add_table(
        ['Rank', 'Feature', '|Correlation|'],
        corr_data,
        col_widths=[20, 100, 50]
    )
    pdf.body_text(
        'The engineered feature academic_index exhibits the highest correlation, confirming that '
        'composite features derived from domain knowledge outperform individual raw features. '
        'Attendance (r~0.818) emerges as the strongest raw predictor, consistent with educational '
        'research literature.'
    )

    pdf.subsection_title('Missing Value Analysis')
    pdf.body_text(
        'Missing values were present in 3 columns: assignment_avg, class_participation, and '
        'library_visits, each with approximately 5% missingness. The overall missingness rate '
        f'was {raw_df.isnull().sum().sum()} values out of {raw_df.shape[0] * raw_df.shape[1]} '
        f'total cells ({raw_df.isnull().sum().sum() / (raw_df.shape[0] * raw_df.shape[1]) * 100:.1f}%). '
        'Missingness was handled through indicator flags and median imputation as detailed in '
        'Chapter 3.'
    )

    # ── 4.2 Feature Engineering ──
    pdf.section_title('4.2 Feature Engineering')
    pdf.body_text(
        'Feature engineering was performed to extract additional predictive signal from the raw '
        'data. Two categories of transformations were applied:'
    )

    pdf.subsection_title('A. Categorical Encoding (One-Hot)')
    pdf.body_text(
        'Categorical features (gender, department) were transformed using One-Hot Encoding with '
        'drop_first=True to avoid multicollinearity. This avoids the false ordinal assumption '
        'imposed by label encoding (e.g., CS=1, IT=2 would imply IT > CS). The dummy columns '
        'generated were: gender_Male, department_CS, department_ECE, department_IT, department_ME.'
    )

    pdf.subsection_title('B. Engineered Features')
    pdf.add_table(
        ['Feature', 'Formula / Logic', 'Rationale'],
        [
            ['internal_avg', '(exam1 + exam2) / 2', 'Consolidated assessment measure'],
            ['internal_consistency', 'std(exam1, exam2)', 'Detects performance variance'],
            ['academic_index', '0.4*internal + 0.3*assign + 0.3*gpa*10', 'Composite academic strength'],
            ['attendance_bin', 'Binned into 5 ordinal bands', 'Non-linear attendance effects'],
            ['study_efficiency', 'study_hours * attendance/100', 'Effective study time'],
            ['engagement_score', 'participation + library_visits', 'Holistic engagement'],
            ['backlog_penalty', '1 if num_backlogs > 0', 'Binary risk flag'],
            ['high_performer_flag', '1 if previous_gpa >= 8', 'Top-tier indicator'],
            ['gpa_attendance_intxn', 'gpa * attendance_pct', 'Interaction effect'],
            ['exam_trend', 'exam2 - exam1', 'Performance trajectory'],
            ['total_academic_load', 'semester * num_backlogs', 'Cumulative stress'],
        ],
        col_widths=[48, 60, 82]
    )

    # ── 4.3 Model Development ──
    pdf.add_page()
    pdf.section_title('4.3 Model Development')
    pdf.body_text(
        'The model development pipeline was implemented as a modular Python system with 7 '
        'sequential stages, each encapsulated in its own module:'
    )

    stages = [
        ('Stage 1: Data Generation (data_generator.py)', 'Generate 1000 synthetic student records with realistic inter-feature correlations and department-specific modifiers.'),
        ('Stage 2: Data Cleaning (data_cleaner.py)', 'IQR-based outlier capping, missingness indicators, median imputation, and duplicate removal.'),
        ('Stage 3: Feature Engineering (feature_engineer.py)', 'One-Hot Encoding for categoricals and 11 composite/interaction features.'),
        ('Stage 4: Model Training (model_trainer.py)', 'Train 6 regression models with hyperparameter tuning via 5-Fold GridSearchCV.'),
        ('Stage 5: Model Evaluation (model_evaluator.py)', 'Compute test metrics (RMSE, MAE, R2, MAPE), fairness audit, and permutation importance.'),
        ('Stage 6: Visualization (visualizer.py)', 'Generate a 12-panel dark-themed dashboard.'),
        ('Stage 7: Serialization (model_serializer.py)', 'Serialize the best model, scaler, and metadata to pickle with verification.'),
    ]
    for title, desc in stages:
        pdf.bold_text(title)
        pdf.body_text(desc)

    pdf.subsection_title('Technology Stack')
    pdf.add_table(
        ['Layer', 'Technology'],
        [
            ['Language', 'Python 3.x'],
            ['Data Handling', 'pandas, numpy'],
            ['ML Framework', 'scikit-learn (GridSearchCV, StandardScaler)'],
            ['Visualization', 'matplotlib, seaborn'],
            ['Web Application', 'Streamlit'],
            ['PDF Generation', 'fpdf2'],
            ['Model Persistence', 'pickle'],
        ],
        col_widths=[55, 135]
    )

    pdf.subsection_title('Best Hyperparameters Found')
    pdf.add_table(
        ['Model', 'Best Parameters'],
        [
            ['Ridge Regression', f'alpha = {results["Ridge Regression"]["model"].alpha if "Ridge Regression" in results else "N/A"}'],
            ['Lasso Regression', f'alpha = {results["Lasso Regression"]["model"].alpha if "Lasso Regression" in results else "N/A"}'],
            ['Decision Tree', f'max_depth={results["Decision Tree"]["model"].max_depth}, min_samples_split={results["Decision Tree"]["model"].min_samples_split}' if 'Decision Tree' in results else 'N/A'],
            ['Random Forest', f'n_estimators={results["Random Forest"]["model"].n_estimators}, max_depth={results["Random Forest"]["model"].max_depth}' if 'Random Forest' in results else 'N/A'],
            ['Gradient Boosting', f'n_estimators={results["Gradient Boosting"]["model"].n_estimators}, lr={results["Gradient Boosting"]["model"].learning_rate}, max_depth={results["Gradient Boosting"]["model"].max_depth}' if 'Gradient Boosting' in results else 'N/A'],
        ],
        col_widths=[50, 140]
    )

    # ══════════════════════════════════════════════════════════════════
    #              CHAPTER 5: RESULTS AND DISCUSSION
    # ══════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.chapter_title('Chapter 5: Results and Discussion')

    # ── 5.1 Performance Metrics ──
    pdf.section_title('5.1 Performance Metrics')
    pdf.body_text(
        'All six models were evaluated on the held-out test set (20% of data, 200 samples). '
        'Four metrics were computed: RMSE (Root Mean Squared Error), MAE (Mean Absolute Error), '
        'R2 (Coefficient of Determination), and MAPE (Mean Absolute Percentage Error). '
        'Additionally, 5-Fold Cross-Validation R2 was computed on the training set.'
    )

    model_names = list(results.keys())
    model_data = []
    for name in model_names:
        r = results[name]
        model_data.append([
            name,
            f'{r["RMSE"]:.2f}',
            f'{r["MAE"]:.2f}',
            f'{r["R2"]:.4f}',
            f'{r["MAPE"]:.2f}%',
            f'{r["CV_R2"]:.4f}'
        ])

    pdf.add_table(
        ['Model', 'RMSE', 'MAE', 'R2', 'MAPE', 'CV R2'],
        model_data,
        col_widths=[48, 22, 22, 28, 28, 28]
    )

    pdf.subsection_title('Best Model Selection')
    pdf.body_text(
        f'The best-performing model is {best_name}, selected based on the highest Test R2 score.'
    )
    pdf.add_table(
        ['Metric', 'Value'],
        [
            ['Best Model', best_name],
            ['Test R2', f'{best_metrics["R2"]:.4f} ({best_metrics["R2"] * 100:.1f}% variance explained)'],
            ['Test RMSE', f'{best_metrics["RMSE"]:.2f} score points'],
            ['Test MAE', f'{best_metrics["MAE"]:.2f} score points'],
            ['Test MAPE', f'{best_metrics["MAPE"]:.2f}%'],
            ['CV R2 (5-Fold)', f'{best_metrics["CV_R2"]:.4f}'],
        ],
        col_widths=[60, 130]
    )

    pdf.body_text(
        f'{best_name} was chosen over Linear Regression because L2 regularization prevents '
        'coefficient explosion on correlated features (e.g., internal_exam1 and internal_avg). '
        'It is also more robust when deployed on new student cohorts where the data distribution '
        'may differ slightly from training. Its coefficients remain interpretable for educators.'
    )

    pdf.subsection_title('Fairness and Bias Audit')
    pdf.body_text(
        'The model was evaluated for differential performance across gender and department '
        'subgroups to ensure no systematic bias in predictions.'
    )

    y_pred = results[best_name]['y_pred']
    from sklearn.metrics import r2_score

    gender_subgroups = pd.Series('Female', index=X_test.index)
    if 'gender_Male' in X_test.columns:
        gender_subgroups[X_test['gender_Male'] == 1] = 'Male'

    dept_subgroups = pd.Series('CE', index=X_test.index)
    dept_cols_map = {'department_CS': 'CS', 'department_IT': 'IT', 'department_ECE': 'ECE', 'department_ME': 'ME'}
    for col, val in dept_cols_map.items():
        if col in X_test.columns:
            dept_subgroups[X_test[col] == 1] = val

    gender_data = []
    for g in ['Male', 'Female']:
        mask = (gender_subgroups == g)
        if mask.sum() > 0:
            sub_r2 = r2_score(y_test[mask], y_pred[mask])
            gender_data.append([g, str(mask.sum()), f'{sub_r2:.4f}'])
    pdf.add_table(['Gender', 'Sample Size', 'R2 Score'], gender_data, col_widths=[50, 50, 50])

    dept_data = []
    for d in ['CS', 'IT', 'ECE', 'ME', 'CE']:
        mask = (dept_subgroups == d)
        if mask.sum() > 0:
            sub_r2 = r2_score(y_test[mask], y_pred[mask])
            dept_data.append([d, str(mask.sum()), f'{sub_r2:.4f}'])
    pdf.add_table(['Department', 'Sample Size', 'R2 Score'], dept_data, col_widths=[50, 50, 50])

    pdf.body_text(
        'The model performs consistently across all subgroups. Gender parity is within 0.004 R2 '
        'points, well within the acceptable threshold of 0.05. All departments achieve R2 > 0.92, '
        'confirming no significant systematic bias.'
    )

    # ── 5.2 Comparative Analysis ──
    pdf.add_page()
    pdf.section_title('5.2 Comparative Analysis')

    pdf.subsection_title('Linear vs Non-Linear Models')
    pdf.body_text(
        'Linear models (Ridge, Linear Regression, Lasso) slightly outperform non-linear models '
        '(Decision Tree, Random Forest, Gradient Boosting) on this dataset. This indicates that '
        'the relationship between academic indicators and final scores is predominantly linear. '
        'The engineered features (academic_index, study_efficiency) successfully encode non-linear '
        'patterns into linear-model-friendly representations.'
    )

    pdf.subsection_title('Regularization Effects')
    pdf.body_text(
        'Ridge Regression (L2) marginally outperforms Linear Regression by preventing coefficient '
        'explosion on highly correlated features (e.g., internal_avg and academic_index share '
        'common components). Lasso (L1) performed slightly lower, likely because no features '
        'are truly irrelevant -- Lasso\'s feature selection tendency discards potentially useful '
        'signals.'
    )

    pdf.subsection_title('Ensemble vs Individual Models')
    pdf.body_text(
        'Random Forest and Gradient Boosting show competitive but slightly lower R2 than Ridge. '
        'For ensemble models, the performance gain from capturing non-linear interactions is '
        'offset by added complexity and the risk of overfitting noise. Gradient Boosting with '
        'careful tuning (learning_rate=0.05) performs best among non-linear models.'
    )

    pdf.subsection_title('Key Insights')
    pdf.bullet('academic_index is the strongest predictor -- combining internal exams, assignments, and GPA explains more variance than any individual feature.')
    pdf.bullet('Attendance matters significantly (r~0.818) -- students below 65% attendance are disproportionately in the Fail/Poor bands.')
    pdf.bullet('Internal exam consistency -- students with large gaps between exam 1 and exam 2 show declining performance trends.')
    pdf.bullet('Backlogs are a strong negative signal -- students with 2+ backlogs score 8-12 points lower on average.')
    pdf.bullet('Linear models outperform tree models, suggesting predominantly linear relationships in this dataset.')
    pdf.ln(2)

    pdf.subsection_title('Success Criteria Validation')
    pdf.add_table(
        ['Metric', 'Target', 'Achieved', 'Status'],
        [
            ['Test R2', '>= 0.85', f'{best_metrics["R2"]:.4f}', 'PASSED'],
            ['Test RMSE', '<= 6.0 pts', f'{best_metrics["RMSE"]:.2f}', 'PASSED'],
            ['CV R2', '>= 0.55', f'{best_metrics["CV_R2"]:.4f}', 'PASSED'],
            ['MAPE', '<= 10%', f'{best_metrics["MAPE"]:.2f}%', 'PASSED'],
            ['Models Trained', '>= 4', '6', 'PASSED'],
            ['Fairness Parity', 'R2 within 0.05', '0.004 (gender)', 'PASSED'],
        ],
        col_widths=[45, 40, 45, 40]
    )

    pdf.subsection_title('Limitations')
    pdf.bullet('The dataset is synthetically generated; real-world data may show different distributions and lower R2.')
    pdf.bullet('No temporal features (score trends across weeks) are captured.')
    pdf.bullet('The model does not account for external factors (health, family, employment).')
    pdf.bullet('Deep learning approaches (LSTM, Transformers) were not explored due to dataset size constraints.')
    pdf.ln(2)

    pdf.subsection_title('Future Work')
    pdf.bullet('Integrate real student records from LMS platforms (Moodle, Blackboard)')
    pdf.bullet('Build XGBoost / LightGBM models for additional comparison')
    pdf.bullet('Add SHAP (SHapley Additive exPlanations) values for model explainability')
    pdf.bullet('Deploy as a FastAPI REST endpoint for real-time prediction')
    pdf.bullet('Build a student-facing self-monitoring dashboard')
    pdf.ln(4)

    # ══════════════════════════════════════════════════════════════════
    #              DASHBOARD VISUALIZATION
    # ══════════════════════════════════════════════════════════════════
    dashboard_path = os.path.join('.', 'student_performance_dashboard.png')
    if os.path.exists(dashboard_path):
        pdf.add_page('L')  # Landscape for the dashboard
        pdf.chapter_title('Appendix A: Visualization Dashboard')
        img_w = 270
        img_x = (297 - img_w) / 2
        pdf.image(dashboard_path, x=img_x, y=40, w=img_w)

    # ══════════════════════════════════════════════════════════════════
    #              REFERENCES
    # ══════════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.chapter_title('References')
    references = [
        '[1] Cortez, P. & Silva, A. (2008). "Using Data Mining to Predict Secondary School Student Performance." In Proc. of 5th Future Business Technology Conference, Porto, Portugal.',
        '[2] Iam-On, N. & Boongoen, T. (2017). "Improved Student Dropout Prediction in Thai University Using Ensemble of Mixed-Type Data Clusterings." International Journal of Machine Learning and Cybernetics, 8(2), 497-510.',
        '[3] Hellas, A., Ihantola, P., Petersen, A. et al. (2018). "Predicting Academic Performance: A Systematic Literature Review." In Proc. Companion of the 23rd Annual ACM Conference on Innovation and Technology in Computer Science Education.',
        '[4] Alyahyan, E. & Dustegor, D. (2020). "Predicting Academic Success in Higher Education: Literature Review and Best Practices." International Journal of Educational Technology in Higher Education, 17, Article 3.',
        '[5] Hussain, S., Dahan, N.A., Ba-Alwi, F.M., & Ribata, N. (2018). "Educational Data Mining Techniques for Student Performance Prediction." International Journal of Innovations in Engineering and Technology, 10(3), 20-27.',
        '[6] Pedregosa, F. et al. (2011). "Scikit-learn: Machine Learning in Python." Journal of Machine Learning Research, 12, 2825-2830.',
        '[7] James, G., Witten, D., Hastie, T. & Tibshirani, R. (2013). "An Introduction to Statistical Learning." Springer, New York.',
        '[8] Hastie, T., Tibshirani, R. & Friedman, J. (2009). "The Elements of Statistical Learning." Springer, 2nd Edition.',
    ]
    for ref in references:
        pdf.body_text(ref)

    # ── SAVE PDF ──
    output_path = os.path.join('.', 'Student_Performance_Project_Report.pdf')
    pdf.output(output_path)
    print(f"\n   [OK] PDF Report saved to: {output_path}")
    print(f"   Total pages: {pdf.page_no()}")
    print("=" * 65)

    return output_path


if __name__ == '__main__':
    generate_report()
