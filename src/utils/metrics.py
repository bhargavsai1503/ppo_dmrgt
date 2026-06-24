import numpy as np
from typing import Dict, Any
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, mean_absolute_error

def calculate_metrics(
    y_true_ret: np.ndarray, 
    y_pred_ret: np.ndarray, 
    y_true_dir: np.ndarray, 
    y_pred_dir_logits: np.ndarray
) -> Dict[str, Any]:
    """Calculate regression and classification metrics for stock return prediction.

    Args:
        y_true_ret: True next-day returns of shape (N,).
        y_pred_ret: Predicted next-day returns of shape (N,).
        y_true_dir: True direction labels (1 for positive, 0 for negative/flat) of shape (N,).
        y_pred_dir_logits: Predicted direction logits (from classification head) of shape (N,).

    Returns:
        Dict[str, Any]: A dictionary containing calculated metrics.
    """
    # 1. Regression Metrics
    rmse = np.sqrt(mean_squared_error(y_true_ret, y_pred_ret))
    mae = mean_absolute_error(y_true_ret, y_pred_ret)
    
    # 2. Classification Metrics (from the Direction classification head)
    # Convert logits to binary predictions (logit > 0 corresponds to prob > 0.5)
    y_pred_dir = (y_pred_dir_logits > 0).astype(int)
    
    accuracy = accuracy_score(y_true_dir, y_pred_dir)
    precision = precision_score(y_true_dir, y_pred_dir, zero_division=0)
    recall = recall_score(y_true_dir, y_pred_dir, zero_division=0)
    f1 = f1_score(y_true_dir, y_pred_dir, zero_division=0)
    
    # 3. Directional Accuracy (based strictly on signs of predicted vs actual returns)
    # Directional Accuracy is matching signs: sign(y_true) == sign(y_pred)
    # Treat 0 as positive for sign matching if returns are exactly zero, or strictly > 0.
    true_sign = np.where(y_true_ret > 0, 1, 0)
    pred_sign = np.where(y_pred_ret > 0, 1, 0)
    
    directional_accuracy = np.mean(true_sign == pred_sign)
    
    return {
        "rmse": float(rmse),
        "mae": float(mae),
        "classification_accuracy": float(accuracy),
        "classification_precision": float(precision),
        "classification_recall": float(recall),
        "classification_f1": float(f1),
        "directional_accuracy": float(directional_accuracy)
    }
