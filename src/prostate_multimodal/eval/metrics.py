"""
Evaluation metrics.
"""
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_fscore_support
import numpy as np

def auroc(y_true, y_pred):
    """
    Computes the Area Under the Receiver Operating Characteristic Curve.
    """
    return roc_auc_score(y_true, y_pred)

def f1(y_true, y_pred, threshold=0.5):
    """
    Computes the F1 score.
    """
    if hasattr(y_true, 'cpu'):
        y_true = y_true.cpu().numpy()
    if hasattr(y_pred, 'cpu'):
        y_pred = y_pred.cpu().numpy()
    y_pred_bin = (y_pred > threshold).astype(int)
    return f1_score(y_true, y_pred_bin)

def sensitivity_specificity(y_true, y_pred, threshold=0.5):
    """
    Computes sensitivity and specificity.
    """
    if hasattr(y_true, 'cpu'):
        y_true = y_true.cpu().numpy()
    if hasattr(y_pred, 'cpu'):
        y_pred = y_pred.cpu().numpy()
    y_pred_bin = (y_pred > threshold).astype(int)
    tn, fp, fn, tp = np.bincount(y_true.astype(int) * 2 + y_pred_bin, minlength=4)
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return sensitivity, specificity

def expected_calibration_error(y_true, y_pred, n_bins=10):
    """
    Computes the Expected Calibration Error (ECE).
    """
    if hasattr(y_true, 'cpu'):
        y_true = y_true.cpu().numpy()
    if hasattr(y_pred, 'cpu'):
        y_pred = y_pred.cpu().numpy()
    bin_limits = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_limits[:-1]
    bin_uppers = bin_limits[1:]

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (y_pred > bin_lower) & (y_pred <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(y_true[in_bin])
            avg_confidence_in_bin = np.mean(y_pred[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return ece
