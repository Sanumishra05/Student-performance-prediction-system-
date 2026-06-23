"""
Student Academic Performance Prediction Pipeline (v2.0)
=========================================================
Main orchestration entry point. Runs the end-to-end machine learning
pipeline: generation, cleaning, feature engineering, grid search training,
evaluation, bias audit, premium dashboarding, and serialization.
"""

import os
import sys
import numpy as np
import pandas as pd

# Add the parent directory to Python path if running directly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_generator import generate_student_data
from src.data_cleaner import clean_data
from src.feature_engineer import engineer_features
from src.model_trainer import train_models
from src.model_evaluator import evaluate_model_details
from src.visualizer import generate_dashboard
from src.model_serializer import save_pipeline, verify_serialization


def run_pipeline():
    """Run the complete ML pipeline."""
    # ── 1. Data Generation ──
    raw_df = generate_student_data(n=1000, random_state=42)

    # ── 2. Data Cleaning ──
    clean_df = clean_data(raw_df)

    # ── 3. Feature Engineering ──
    feat_df = engineer_features(clean_df)

    # ── 4. Model Training & Parameter Optimization ──
    results, X_test, y_test, scaler, X_train, y_train, X = train_models(feat_df)

    # ── Find the best-performing model ──
    best_name = max(results, key=lambda k: results[k]['R2'])
    best_metrics = {
        'RMSE': results[best_name]['RMSE'],
        'MAE': results[best_name]['MAE'],
        'R2': results[best_name]['R2'],
        'MAPE': results[best_name]['MAPE'],
        'CV_R2': results[best_name]['CV_R2']
    }

    # ── 5. Detailed Evaluation & Subgroup Fairness Audit ──
    evaluate_model_details(results, X_test, y_test, X_train, y_train, scaler, best_name)

    # ── 6. Visualizations (Dashboard) ──
    # Save the dashboard PNG to root directory where the original was
    generate_dashboard(results, X_test, y_test, X, feat_df, best_name, output_dir=".")

    # ── 7. Model Serialization ──
    best_model = results[best_name]['model']
    feature_names = X_test.columns.tolist()
    
    pkl_path = save_pipeline(
        best_model=best_model,
        scaler=scaler,
        feature_names=feature_names,
        metrics=best_metrics,
        output_dir="models"
    )

    # ── Verification ──
    y_pred_original = results[best_name]['y_pred']
    verification_ok = verify_serialization(pkl_path, X_test, y_pred_original)
    
    print("\n" + "=" * 65)
    if verification_ok:
        print("  [OK] Pipeline execution completed successfully with verified model serialization!")
    else:
        print("  [Warning] Pipeline completed, but verification failed.")
    print("=" * 65)


if __name__ == '__main__':
    run_pipeline()
