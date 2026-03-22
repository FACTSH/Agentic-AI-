import numpy as np
from typing import Dict


def compute_fairness_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                             y_prob: np.ndarray, sensitive_attr: np.ndarray,
                             threshold: float = 0.05) -> Dict:
    """Compute comprehensive fairness metrics.

    Args:
        y_true: Ground truth labels (0/1)
        y_pred: Binary predictions (0/1)
        y_prob: Predicted probabilities
        sensitive_attr: Binary sensitive attribute (e.g., is_male: 0/1)
        threshold: DP diff threshold for fairness flag

    Returns:
        Dict with fairness metrics and a fairness_flag
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    y_prob = np.asarray(y_prob).ravel()
    sensitive_attr = np.asarray(sensitive_attr).ravel()

    group_0 = sensitive_attr == 0
    group_1 = sensitive_attr == 1

    # Demographic Parity: difference in positive prediction rates
    rate_0 = y_pred[group_0].mean() if group_0.sum() > 0 else 0
    rate_1 = y_pred[group_1].mean() if group_1.sum() > 0 else 0
    dp_diff = abs(rate_1 - rate_0)

    # TPR per group (Equal Opportunity)
    tpr_0 = _tpr(y_true[group_0], y_pred[group_0])
    tpr_1 = _tpr(y_true[group_1], y_pred[group_1])
    tpr_diff = abs(tpr_1 - tpr_0)

    # FPR per group
    fpr_0 = _fpr(y_true[group_0], y_pred[group_0])
    fpr_1 = _fpr(y_true[group_1], y_pred[group_1])
    fpr_diff = abs(fpr_1 - fpr_0)

    # Calibration per group
    calib_0 = float(y_true[group_0].mean() - y_prob[group_0].mean()) if group_0.sum() > 0 else 0
    calib_1 = float(y_true[group_1].mean() - y_prob[group_1].mean()) if group_1.sum() > 0 else 0

    return {
        'demographic_parity_diff': float(dp_diff),
        'equalized_odds_tpr_diff': float(tpr_diff),
        'equalized_odds_fpr_diff': float(fpr_diff),
        'equal_opportunity_diff': float(tpr_diff),
        'calibration_by_group': {'group_0': calib_0, 'group_1': calib_1},
        'fairness_flag': bool(dp_diff > threshold),
    }


def _tpr(y_true, y_pred):
    positives = (y_true == 1).sum()
    if positives == 0:
        return 0.0
    return float(((y_pred == 1) & (y_true == 1)).sum() / positives)


def _fpr(y_true, y_pred):
    negatives = (y_true == 0).sum()
    if negatives == 0:
        return 0.0
    return float(((y_pred == 1) & (y_true == 0)).sum() / negatives)
