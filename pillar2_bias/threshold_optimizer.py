import numpy as np
from typing import Optional


class FairnessThresholdOptimizer:
    """Wrapper around fairlearn ThresholdOptimizer for equalized odds."""

    def __init__(self, constraints="equalized_odds"):
        self.constraints = constraints
        self._optimizer = None

    def fit(self, y_prob: np.ndarray, y_true: np.ndarray,
            sensitive_features: np.ndarray):
        """Fit threshold optimizer on validation data."""
        try:
            from fairlearn.postprocessing import ThresholdOptimizer
            from sklearn.linear_model import LogisticRegression

            # Wrap probabilities in a meta-classifier
            meta_clf = LogisticRegression(max_iter=1000)
            meta_clf.fit(y_prob.reshape(-1, 1), y_true)

            self._optimizer = ThresholdOptimizer(
                estimator=meta_clf,
                constraints=self.constraints,
                predict_method="predict_proba"
            )
            self._optimizer.fit(
                X=y_prob.reshape(-1, 1),
                y=y_true,
                sensitive_features=sensitive_features
            )
        except ImportError:
            print("fairlearn not installed. Threshold optimization unavailable.")
            self._optimizer = None
        return self

    def predict(self, y_prob: np.ndarray,
                sensitive_features: np.ndarray) -> Optional[np.ndarray]:
        """Apply fairness-corrected thresholds."""
        if self._optimizer is None:
            return (y_prob >= 0.5).astype(int)
        return self._optimizer.predict(
            X=y_prob.reshape(-1, 1),
            sensitive_features=sensitive_features
        )
