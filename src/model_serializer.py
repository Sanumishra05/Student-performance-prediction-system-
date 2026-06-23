"""
Model Serializer — Student Academic Performance Prediction
===========================================================
Serializes and deserializes model pipelines (model, scaler, feature metadata)
using joblib (or pickle) and runs a serialization sanity check.
"""

import os
import time
import pickle
import numpy as np


def save_pipeline(best_model, scaler, feature_names, metrics, output_dir="models"):
    """
    Serialize the trained model, scaler, feature names, and metadata.

    Parameters
    ----------
    best_model : sklearn estimator
        The trained and tuned model.
    scaler : StandardScaler
        The fitted StandardScaler.
    feature_names : list of str
        The exact ordered list of features used to train the model.
    metrics : dict
        A dictionary containing model evaluation metrics.
    output_dir : str
        The output directory to save models.

    Returns
    -------
    str
        The filepath of the saved pipeline file.
    """
    print("[7/7] Serializing Best Model Pipeline (ISS-007)...")
    os.makedirs(output_dir, exist_ok=True)
    
    filepath = os.path.join(output_dir, "student_performance_pipeline.pkl")
    
    pipeline_payload = {
        "model": best_model,
        "scaler": scaler,
        "feature_names": feature_names,
        "metrics": metrics,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    
    with open(filepath, "wb") as f:
        pickle.dump(pipeline_payload, f)
        
    print(f"   [OK] Serialized pipeline saved to: {filepath}")
    print(f"     Payload contains: model ({type(best_model).__name__}), scaler, {len(feature_names)} features, and metrics.")
    return filepath


def load_pipeline(filepath="models/student_performance_pipeline.pkl"):
    """
    Load a serialized model pipeline.

    Parameters
    ----------
    filepath : str
        The path to the .pkl file.

    Returns
    -------
    dict
        The loaded pipeline payload dictionary.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Serialized pipeline not found at {filepath}")
        
    with open(filepath, "rb") as f:
        payload = pickle.load(f)
        
    return payload


def verify_serialization(filepath, X_test, y_pred_original):
    """
    Load saved model and verify that predictions match original predictions exactly.

    Parameters
    ----------
    filepath : str
        The path to the saved pipeline file.
    X_test : pd.DataFrame
        The test features.
    y_pred_original : np.ndarray
        The original predictions.

    Returns
    -------
    bool
        True if predictions match, False otherwise.
    """
    print("   Verifying serialized pipeline...")
    try:
        payload = load_pipeline(filepath)
        loaded_model = payload["model"]
        loaded_scaler = payload["scaler"]
        loaded_features = payload["feature_names"]
        
        # Check features match
        if list(X_test.columns) != loaded_features:
            print("     [Error] Feature mismatch in loaded pipeline!")
            return False
            
        # Scale and predict
        X_test_scaled = loaded_scaler.transform(X_test)
        y_pred_loaded = loaded_model.predict(X_test_scaled)
        
        # Verify predictions match exactly
        if np.allclose(y_pred_original, y_pred_loaded, atol=1e-5):
            print("     [OK] Verification Successful: Loaded model predictions match original predictions exactly!")
            return True
        else:
            print("     [Error] Verification Failed: Predictions differ!")
            return False
            
    except Exception as e:
        print(f"     [Error] Serialization verification error: {e}")
        return False
