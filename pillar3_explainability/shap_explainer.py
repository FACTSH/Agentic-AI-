import numpy as np
import joblib
import os
from typing import Dict, List, Tuple, Callable, Optional


class MortalitySHAPExplainer:
    """SHAP-based feature importance explanations.

    Uses KernelExplainer for model-agnostic SHAP values.
    Falls back to basic feature importance if SHAP is unavailable.
    """

    def __init__(self, top_k: int = 5, feature_names: Optional[List[str]] = None):
        self.top_k = top_k
        self.feature_names = feature_names
        self._explainer = None
        self._background = None

    def fit(self, model_predict_fn: Callable, X_background: np.ndarray,
            feature_names: Optional[List[str]] = None):
        """Initialize SHAP explainer with background data."""
        if feature_names is not None:
            self.feature_names = feature_names
        self._background = X_background

        try:
            import shap
            # Use a small background sample for efficiency
            bg_sample = X_background[:min(100, len(X_background))]
            self._explainer = shap.KernelExplainer(model_predict_fn, bg_sample)
        except ImportError:
            print("shap not installed. Using fallback feature importance.")
            self._explainer = None

        return self

    def explain(self, X_instance: np.ndarray) -> Dict:
        """Generate SHAP explanation for a single instance.

        Returns:
            Dict with shap_values, top_k_features, base_value
        """
        if len(X_instance.shape) == 1:
            X_instance = X_instance.reshape(1, -1)

        if self._explainer is not None:
            try:
                import shap
                shap_values = self._explainer.shap_values(X_instance)
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]  # class 1 for binary
                sv = shap_values[0] if len(shap_values.shape) > 1 else shap_values

                top_k = self._get_top_k(sv)
                return {
                    'shap_values': sv.tolist(),
                    'top_k_features': top_k,
                    'base_value': float(self._explainer.expected_value)
                    if not isinstance(self._explainer.expected_value, np.ndarray)
                    else float(self._explainer.expected_value[0]),
                }
            except Exception as e:
                print(f"SHAP explanation failed: {e}")

        # Fallback: use feature magnitude as proxy
        return self._fallback_explain(X_instance)

    def _get_top_k(self, shap_values: np.ndarray) -> List[Tuple[str, float, str]]:
        """Extract top-K features by absolute SHAP value."""
        abs_vals = np.abs(shap_values)
        top_indices = np.argsort(abs_vals)[-self.top_k:][::-1]

        results = []
        for idx in top_indices:
            name = self.feature_names[idx] if self.feature_names and idx < len(self.feature_names) else f"feature_{idx}"
            value = float(shap_values[idx])
            direction = "increases risk" if value > 0 else "decreases risk"
            results.append((name, round(value, 4), direction))
        return results

    def _fallback_explain(self, X_instance: np.ndarray) -> Dict:
        """Fallback when SHAP is unavailable: use feature values as proxy."""
        values = X_instance[0] if len(X_instance.shape) > 1 else X_instance
        abs_vals = np.abs(values)
        top_indices = np.argsort(abs_vals)[-self.top_k:][::-1]

        top_k = []
        for idx in top_indices:
            name = self.feature_names[idx] if self.feature_names and idx < len(self.feature_names) else f"feature_{idx}"
            val = float(values[idx])
            direction = "high value" if val > 0 else "low value"
            top_k.append((name, round(val, 4), direction))

        return {
            'shap_values': values.tolist() if hasattr(values, 'tolist') else list(values),
            'top_k_features': top_k,
            'base_value': 0.0,
        }

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        joblib.dump({
            'top_k': self.top_k,
            'feature_names': self.feature_names,
            'background': self._background,
        }, path)

    def load(self, path: str, model_predict_fn: Optional[Callable] = None):
        data = joblib.load(path)
        self.top_k = data['top_k']
        self.feature_names = data['feature_names']
        self._background = data['background']
        if model_predict_fn is not None and self._background is not None:
            self.fit(model_predict_fn, self._background, self.feature_names)
        return self
