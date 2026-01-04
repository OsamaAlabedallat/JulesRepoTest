"""
Calibration utilities, including reliability diagrams.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve

def plot_reliability_diagram(y_true, y_pred, n_bins=10, ax=None):
    """
    Plots a reliability diagram.
    """
    if ax is None:
        fig, ax = plt.subplots()

    prob_true, prob_pred = calibration_curve(y_true, y_pred, n_bins=n_bins, strategy='uniform')

    ax.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfectly calibrated')
    ax.plot(prob_pred, prob_true, marker='.', label='Model')

    ax.set_xlabel('Mean predicted probability')
    ax.set_ylabel('Fraction of positives')
    ax.set_title('Reliability Diagram')
    ax.legend()
    ax.grid(True)

    return ax
