import numpy as np
from src.metrics import choose_threshold, binary_metrics


def test_threshold_is_selected_from_validation_predictions():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    threshold = choose_threshold(y, p)
    assert 0.05 <= threshold <= 0.95
    assert binary_metrics(y, p, threshold)["pr_auc"] == 1.0
