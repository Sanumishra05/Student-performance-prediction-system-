"""
Feature Engineer — Student Academic Performance Prediction
===========================================================
Encodes categorical variables (One-Hot Encoding) and creates
engineered features for prediction.
"""

import numpy as np
import pandas as pd


def engineer_features(df):
    """
    Perform feature engineering.

    Steps:
    1. One-Hot Encoding for categorical columns (gender, department)
    2. Create composite and interaction features:
       - internal_avg (average of exam 1 and 2)
       - internal_consistency (std dev of exam 1 and 2)
       - academic_index (weighted average of internals, assignments, and GPA)
       - attendance_bin (ordinal categories)
       - study_efficiency (study hours weighted by attendance)
       - engagement_score (participation + library visits)
       - backlog_penalty (binary flag)
       - high_performer_flag (binary flag)
    3. Create new interaction and trend features:
       - gpa_attendance_interaction
       - exam_trend (exam 2 - exam 1)
       - total_academic_load (semester * num_backlogs)
    4. Print top features correlated with final_score

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned student dataset.

    Returns
    -------
    pd.DataFrame
        DataFrame with features and target.
    """
    print("[3/7] Feature Engineering...\n")
    df_feat = df.copy()

    # ── 1. One-Hot Encoding for Categoricals ──
    # Avoids false ordinal relationships from label encoding (e.g. IT > CS)
    df_feat = pd.get_dummies(df_feat, columns=['gender', 'department'], drop_first=True)
    # Convert dummy columns to integer format (0/1)
    dummy_cols = [c for c in df_feat.columns if 'gender_' in c or 'department_' in c]
    df_feat[dummy_cols] = df_feat[dummy_cols].astype(int)
    print(f"   [OK] Encoded categoricals. Dummy columns added: {dummy_cols}")

    # ── 2. Standard Engineered Features ──
    df_feat['internal_avg'] = (df_feat['internal_exam1'] + df_feat['internal_exam2']) / 2.0
    
    # Standard deviation of exam1 and exam2. Handling axis standard deviation manually or via pandas std.
    # Note: std on 2 items can result in NaN if standard division fails, fill with 0.
    df_feat['internal_consistency'] = df_feat[['internal_exam1', 'internal_exam2']].std(axis=1).fillna(0.0)
    
    df_feat['academic_index'] = (
        0.4 * df_feat['internal_avg'] +
        0.3 * df_feat['assignment_avg'] +
        0.3 * (df_feat['previous_gpa'] * 10.0)
    )
    
    df_feat['attendance_bin'] = pd.cut(
        df_feat['attendance_pct'],
        bins=[0, 50, 65, 75, 85, 100],
        labels=[0, 1, 2, 3, 4],
        include_lowest=True
    ).astype(float)
    
    df_feat['study_efficiency'] = df_feat['study_hours_day'] * (df_feat['attendance_pct'] / 100.0)
    
    df_feat['engagement_score'] = df_feat['class_participation'] + df_feat['library_visits']
    
    df_feat['backlog_penalty'] = (df_feat['num_backlogs'] > 0).astype(int)
    
    df_feat['high_performer_flag'] = (df_feat['previous_gpa'] >= 8.0).astype(int)

    # ── 3. New Interaction and Trend Features ──
    df_feat['gpa_attendance_interaction'] = df_feat['previous_gpa'] * df_feat['attendance_pct']
    df_feat['exam_trend'] = df_feat['internal_exam2'] - df_feat['internal_exam1']
    df_feat['total_academic_load'] = df_feat['semester'] * df_feat['num_backlogs']

    new_features = [
        'internal_avg', 'internal_consistency', 'academic_index',
        'attendance_bin', 'study_efficiency', 'engagement_score',
        'backlog_penalty', 'high_performer_flag', 'gpa_attendance_interaction',
        'exam_trend', 'total_academic_load'
    ]
    print(f"   [OK] Created {len(new_features)} engineered features:")
    for f in new_features:
        print(f"     + {f}")

    # ── 4. Correlation Analysis ──
    if 'final_score' in df_feat.columns:
        corr = df_feat.corr()['final_score'].drop('final_score').abs().sort_values(ascending=False)
        print(f"\n   Top 10 features by absolute correlation with final_score:")
        for feat, val in corr.head(10).items():
            print(f"     {feat:<30} r = {val:.3f}")
    print()

    return df_feat
