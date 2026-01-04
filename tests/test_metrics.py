"""
Tests for evaluation metrics and ECE calculation.
"""
import numpy as np
from src.prostate_multimodal.eval.metrics import auroc, f1, sensitivity_specificity, expected_calibration_error

def test_metrics_perfect_prediction():
    """
    Tests metrics with a perfect prediction.
    """
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0.1, 0.9, 0.2, 0.8])

    assert np.isclose(auroc(y_true, y_pred), 1.0), "AUROC should be 1.0 for perfect prediction"
    assert np.isclose(f1(y_true, y_pred), 1.0), "F1 score should be 1.0 for perfect prediction"
    sens, spec = sensitivity_specificity(y_true, y_pred)
    assert np.isclose(sens, 1.0), "Sensitivity should be 1.0 for perfect prediction"
    assert np.isclose(spec, 1.0), "Specificity should be 1.0 for perfect prediction"

def test_metrics_random_prediction():
    """
    Tests metrics with a random prediction.
    """
    y_true = np.array([0, 1, 0, 1] * 25)
    y_pred = np.array([0.5] * 100)

    assert np.isclose(auroc(y_true, y_pred), 0.5), "AUROC should be 0.5 for random prediction"

def test_ece_calculation():
    """
    Tests the Expected Calibration Error calculation.
    """
    # A well-calibrated (but not perfect) case
    y_true_well = np.array([0, 1, 0, 1])
    y_pred_well = np.array([0.3, 0.7, 0.3, 0.7])
    ece_well = expected_calibration_error(y_true_well, y_pred_well, n_bins=2)

    # A poorly calibrated case
    y_true_poor = np.array([0, 1, 0, 1])
    y_pred_poor = np.array([0.9, 0.1, 0.9, 0.1]) # Confidently wrong
    ece_poor = expected_calibration_error(y_true_poor, y_pred_poor, n_bins=2)

    assert ece_poor > ece_well, "Poorly calibrated model should have higher ECE"
