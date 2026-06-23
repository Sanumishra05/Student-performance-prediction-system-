"""
Data Cleaner — Student Academic Performance Prediction
=======================================================
Handles outlier capping, missing value imputation, missingness flags,
duplicate removal, and data quality reporting.
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer


def clean_data(df):
    """
    Clean the raw student dataset.

    Steps:
    1. Drop non-predictive columns (student_id)
    2. Remove duplicate records
    3. IQR-based outlier capping (Winsorization)
    4. Add missingness indicator flags (before imputation)
    5. Median imputation for missing values
    6. Data quality report

    Parameters
    ----------
    df : pd.DataFrame
        Raw student dataset.

    Returns
    -------
    pd.DataFrame
        Cleaned dataset ready for feature engineering.
    """
    print("[2/7] Data Cleaning...\n")
    df_clean = df.copy()

    # ── Step 1: Drop non-predictive columns ──
    if 'student_id' in df_clean.columns:
        df_clean.drop(columns=['student_id'], inplace=True)
        print("   [OK] Dropped 'student_id' (non-predictive)")

    # ── Step 2: Remove duplicates ──
    n_before = len(df_clean)
    df_clean.drop_duplicates(inplace=True)
    n_removed = n_before - len(df_clean)
    print(f"   [OK] Duplicates removed: {n_removed}")

    # ── Step 3: IQR-based Outlier Capping ──
    numeric_cols = df_clean.select_dtypes(include=np.number).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != 'final_score']

    outlier_report = {}
    for col in numeric_cols:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outlier_count = ((df_clean[col] < lower) | (df_clean[col] > upper)).sum()
        if outlier_count > 0:
            outlier_report[col] = outlier_count
        df_clean[col] = df_clean[col].clip(lower, upper)

    print("\n   Outlier capping (IQR Winsorization):")
    if outlier_report:
        for col, cnt in outlier_report.items():
            print(f"     {col:<25} -> {cnt} outliers capped")
    else:
        print("     No outliers detected")

    # ── Step 4: Add missingness indicator flags (before imputation) ──
    # This addresses ISS-003: if participation is MNAR, this flag captures the signal
    missing_cols = df_clean.columns[df_clean.isnull().any()].tolist()
    for col in missing_cols:
        flag_name = f'{col}_missing'
        df_clean[flag_name] = df_clean[col].isnull().astype(int)
        print(f"   [OK] Added missingness flag: '{flag_name}' "
              f"({df_clean[flag_name].sum()} missing)")

    # ── Step 5: Median Imputation ──
    num_cols_with_na = df_clean.select_dtypes(include=np.number).columns[
        df_clean.select_dtypes(include=np.number).isnull().any()
    ].tolist()

    if num_cols_with_na:
        imputer = SimpleImputer(strategy='median')
        df_clean[num_cols_with_na] = imputer.fit_transform(
            df_clean[num_cols_with_na]
        )
        print(f"\n   [OK] Median imputation applied to: {num_cols_with_na}")

    # ── Step 6: Quality Report ──
    remaining_missing = df_clean.isnull().sum().sum()
    print(f"\n   Data Quality Summary:")
    print(f"     Records          : {len(df_clean)}")
    print(f"     Features         : {df_clean.shape[1]}")
    print(f"     Missing values   : {remaining_missing}")
    print(f"     Score range      : {df_clean['final_score'].min():.1f} - "
          f"{df_clean['final_score'].max():.1f}")
    print()

    return df_clean
