import numpy as np
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression


class ModelCalibrator:
    """Per-model calibration using Platt Scaling or Isotonic Regression."""

    def __init__(self, method="platt"):
        self.method = method
        self.calibrator = None

    def fit(self, y_true: np.ndarray, y_prob: np.ndarray):
        """Fit calibrator on validation predictions."""
        if self.method == "platt":
            self.calibrator = LogisticRegression(max_iter=1000)
            self.calibrator.fit(y_prob.reshape(-1, 1), y_true)
        elif self.method == "isotonic":
            self.calibrator = IsotonicRegression(out_of_bounds="clip")
            self.calibrator.fit(y_prob, y_true)
        return self

    def calibrate(self, y_prob: np.ndarray) -> np.ndarray:
        """Apply calibration to raw probabilities."""
        if self.calibrator is None:
            return y_prob
        if self.method == "platt":
            return self.calibrator.predict_proba(y_prob.reshape(-1, 1))[:, 1]
        elif self.method == "isotonic":
            return self.calibrator.transform(y_prob)
        return y_prob

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        joblib.dump({'method': self.method, 'calibrator': self.calibrator}, path)

    def load(self, path: str):
        data = joblib.load(path)
        self.method = data['method']
        self.calibrator = data['calibrator']
        return self
