"""
Model Trainer — Student Academic Performance Prediction
========================================================
Splits, scales, and trains 6 machine learning models using GridSearchCV
for hyperparameter tuning and cross-validation.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error


def train_models(df):
    """
    Train 6 regression models with hyperparameter tuning.

    Steps:
    1. Separate features and target
    2. Perform an 80/20 train/test split with random_state=42
    3. Scale numeric features using StandardScaler (fit on train, transform both)
    4. Define parameter grids for GridSearchCV:
       - Ridge: regularization parameter alpha
       - Lasso: regularization parameter alpha
       - Decision Tree: depth and pruning (prevents overfitting - ISS-001)
       - Random Forest: estimators and depth (ISS-004)
       - Gradient Boosting: learning rate, estimators, and depth (ISS-002 / ISS-004)
    5. Perform 5-Fold Cross-Validation
    6. Evaluate and rank models based on Test R2 and CV R2

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned and engineered dataset.

    Returns
    -------
    tuple
        (results, X_test, y_test, scaler, X_train, y_train, X)
    """
    print("[4/7] Training Regression Models with GridSearchCV...\n")

    X = df.drop(columns=['final_score'])
    y = df['final_score']

    # ── 1. Train/Test Split ──
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ── 2. Feature Scaling ──
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ── 3. Model definitions and tuning grids ──
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # Dictionary of models to train
    models_to_train = {
        'Linear Regression': {
            'model': LinearRegression(),
            'grid': {}
        },
        'Ridge Regression': {
            'model': Ridge(random_state=42),
            'grid': {
                'alpha': [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
            }
        },
        'Lasso Regression': {
            'model': Lasso(random_state=42),
            'grid': {
                'alpha': [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
            }
        },
        'Decision Tree': {
            'model': DecisionTreeRegressor(random_state=42),
            'grid': {
                'max_depth': [3, 4, 5, 6, 8],
                'min_samples_split': [10, 20, 30],
                'ccp_alpha': [0.0, 0.001, 0.01, 0.1]
            }
        },
        'Random Forest': {
            'model': RandomForestRegressor(random_state=42),
            'grid': {
                'n_estimators': [50, 100, 150],
                'max_depth': [5, 8, 12, None],
                'min_samples_split': [2, 5, 10]
            }
        },
        'Gradient Boosting': {
            'model': GradientBoostingRegressor(random_state=42),
            'grid': {
                'n_estimators': [50, 100, 150],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'max_depth': [3, 4, 5]
            }
        }
    }

    results = {}

    for name, config in models_to_train.items():
        print(f"   Optimizing {name}...")
        model = config['model']
        grid = config['grid']

        if grid:
            # Run hyperparameter grid search
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=grid,
                cv=kf,
                scoring='r2',
                n_jobs=-1
            )
            grid_search.fit(X_train_scaled, y_train)
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            print(f"     Best params: {best_params}")
        else:
            best_model = model
            best_model.fit(X_train_scaled, y_train)

        # Predict and evaluate
        y_pred = best_model.predict(X_test_scaled)
        
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        mape = mean_absolute_percentage_error(y_test, y_pred) * 100
        
        # Calculate CV R2 with the tuned model
        cv_scores = cross_val_score(
            best_model, X_train_scaled, y_train, cv=kf, scoring='r2'
        )
        cv_r2 = cv_scores.mean()

        results[name] = {
            'model': best_model,
            'y_pred': y_pred,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'MAPE': mape,
            'CV_R2': cv_r2
        }
        print(f"     Metrics: RMSE={rmse:.2f} | MAE={mae:.2f} | R2={r2:.4f} | CV R2={cv_r2:.4f}\n")

    return results, X_test, y_test, scaler, X_train, y_train, X
