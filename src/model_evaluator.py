"""
Model Evaluator — Student Academic Performance Prediction
==========================================================
Identifies the best model, conducts a fairness/bias audit across subgroups,
and performs feature importance & coefficient analysis.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.inspection import permutation_importance


def evaluate_model_details(results, X_test, y_test, X_train, y_train, scaler, best_name):
    """
    Perform deep evaluation of the best model:
    1. Metrics summary
    2. Fairness/bias audit across subgroups (gender and department)
    3. Permutation feature importance analysis
    4. Coefficient analysis (if the best model is linear)

    Parameters
    ----------
    results : dict
        Results dictionary from train_models.
    X_test : pd.DataFrame
        Engineered test features.
    y_test : pd.Series
        Test target labels.
    X_train : pd.DataFrame
        Engineered train features.
    y_train : pd.Series
        Train target labels.
    scaler : StandardScaler
        Fitted scaler.
    best_name : str
        Name of the best-performing model.
    """
    print("[5/7] Model Evaluation & Fairness Audit...\n")

    best_result = results[best_name]
    best_model = best_result['model']
    y_pred = best_result['y_pred']

    print(f"   Best Model Selected: {best_name}")
    print(f"     Test R2 Score    : {best_result['R2']:.4f}")
    print(f"     Test RMSE        : {best_result['RMSE']:.2f}")
    print(f"     Test MAE         : {best_result['MAE']:.2f}")
    print(f"     Test MAPE        : {best_result['MAPE']:.2f}%\n")

    # ── 1. Fairness / Bias Audit (Resolves ISS-006) ──
    print("   Fairness & Bias Audit:")
    
    # Reconstruct gender subgroup from gender_Male (0=Female, 1=Male since Female was dropped)
    gender_subgroups = pd.Series('Female', index=X_test.index)
    if 'gender_Male' in X_test.columns:
        gender_subgroups[X_test['gender_Male'] == 1] = 'Male'
    
    # Reconstruct department subgroup (CE was dropped, so default is CE)
    dept_subgroups = pd.Series('CE', index=X_test.index)
    dept_cols = {
        'department_CS': 'CS',
        'department_IT': 'IT',
        'department_ECE': 'ECE',
        'department_ME': 'ME'
    }
    for col, val in dept_cols.items():
        if col in X_test.columns:
            dept_subgroups[X_test[col] == 1] = val

    # Gender audit
    print("     Subgroup performance (Gender):")
    for g in ['Male', 'Female']:
        mask = (gender_subgroups == g)
        if mask.sum() > 0:
            sub_r2 = r2_score(y_test[mask], y_pred[mask])
            print(f"       - {g:<10} (n={mask.sum():>3}) : R2 = {sub_r2:.4f}")
        else:
            print(f"       - {g:<10} (n=0) : No records")

    # Department audit
    print("\n     Subgroup performance (Department):")
    for d in ['CS', 'IT', 'ECE', 'ME', 'CE']:
        mask = (dept_subgroups == d)
        if mask.sum() > 0:
            sub_r2 = r2_score(y_test[mask], y_pred[mask])
            print(f"       - {d:<10} (n={mask.sum():>3}) : R2 = {sub_r2:.4f}")
        else:
            print(f"       - {d:<10} (n=0) : No records")
    print()

    # ── 2. Feature Importance (Permutation Importance) ──
    print("   Permutation Feature Importance (on Test Set):")
    X_test_scaled = scaler.transform(X_test)
    perm_importance = permutation_importance(
        best_model, X_test_scaled, y_test, n_repeats=10, random_state=42, n_jobs=-1
    )
    
    # Let's print feature importance using a standard +/- sign
    feat_names = X_test.columns.tolist()
    importance_df = pd.DataFrame({
        'Feature': feat_names,
        'Importance_Mean': perm_importance.importances_mean,
        'Importance_Std': perm_importance.importances_std
    }).sort_values(by='Importance_Mean', ascending=False)

    for idx, row in importance_df.head(6).iterrows():
        print(f"     - {row['Feature']:<30} : {row['Importance_Mean']:.4f} +/- {row['Importance_Std']:.4f}")
    print()

    # ── 3. Coefficient Analysis (for Linear Models like Ridge/Lasso) ──
    if hasattr(best_model, 'coef_'):
        print(f"   Model Coefficients ({best_name}):")
        coefs = best_model.coef_
        coef_df = pd.DataFrame({
            'Feature': feat_names,
            'Coefficient': coefs,
            'Abs_Coefficient': np.abs(coefs)
        }).sort_values(by='Abs_Coefficient', ascending=False)
        
        for idx, row in coef_df.head(6).iterrows():
            direction = "+" if row['Coefficient'] >= 0 else "-"
            print(f"     - {row['Feature']:<30} : {direction}{row['Abs_Coefficient']:.4f}")
        print()
    else:
        # For non-linear models (e.g. Random Forest, Gradient Boosting)
        if hasattr(best_model, 'feature_importances_'):
            print(f"   Model Internal Feature Importance ({best_name}):")
            importances = best_model.feature_importances_
            tree_imp_df = pd.DataFrame({
                'Feature': feat_names,
                'Importance': importances
            }).sort_values(by='Importance', ascending=False)
            
            for idx, row in tree_imp_df.head(6).iterrows():
                print(f"     - {row['Feature']:<30} : {row['Importance']:.4f}")
            print()
            
    return importance_df
