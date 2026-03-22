import numpy as np
from typing import Dict, Optional


class MortalityEnsemble:
    """Weighted fusion of calibrated tabular + text model predictions.

    Uses adversarial LSTM for tabular data and ClinicalBERT for text.
    Applies per-model Platt scaling before fusion.
    """

    def __init__(self, tabular_model=None, text_model=None,
                 tabular_calibrator=None, text_calibrator=None,
                 fusion_weights=None):
        self.tabular_model = tabular_model
        self.text_model = text_model
        self.tabular_calibrator = tabular_calibrator
        self.text_calibrator = text_calibrator
        self.fusion_weights = fusion_weights or {"tabular": 0.6, "text": 0.4}

    def predict(self, tabular_processed: np.ndarray,
                clinical_notes: Optional[str] = None) -> Dict:
        """Run ensemble prediction.

        Args:
            tabular_processed: Preprocessed feature vector (1, n_features) or (n_features,)
            clinical_notes: Raw clinical note text, or None

        Returns:
            Dict with mortality_probability, per-model probabilities, contributions
        """
        result = {
            'mortality_probability': None,
            'tabular_probability': None,
            'text_probability': None,
            'model_contributions': {},
            'fusion_method': 'weighted_average',
        }

        # Tabular prediction
        tab_prob = None
        if self.tabular_model is not None:
            if len(tabular_processed.shape) == 1:
                tabular_processed = tabular_processed.reshape(1, -1)
            raw_prob = self.tabular_model.predict_mortality(tabular_processed)
            tab_prob = float(raw_prob[0]) if len(raw_prob) > 0 else None

            if tab_prob is not None and self.tabular_calibrator is not None:
                tab_prob = float(self.tabular_calibrator.calibrate(
                    np.array([tab_prob])
                )[0])

            result['tabular_probability'] = tab_prob

        # Text prediction
        text_prob = None
        if self.text_model is not None and clinical_notes is not None:
            text_prob = self.text_model.predict_proba(clinical_notes)
            if text_prob is not None and self.text_calibrator is not None:
                text_prob = float(self.text_calibrator.calibrate(
                    np.array([text_prob])
                )[0])
            result['text_probability'] = text_prob

        # Weighted fusion
        if tab_prob is not None and text_prob is not None:
            w_tab = self.fusion_weights["tabular"]
            w_text = self.fusion_weights["text"]
            fused = w_tab * tab_prob + w_text * text_prob
            result['mortality_probability'] = float(fused)
            result['model_contributions'] = {
                'tabular': w_tab, 'text': w_text
            }
        elif tab_prob is not None:
            result['mortality_probability'] = float(tab_prob)
            result['model_contributions'] = {'tabular': 1.0}
            result['fusion_method'] = 'tabular_only'
        elif text_prob is not None:
            result['mortality_probability'] = float(text_prob)
            result['model_contributions'] = {'text': 1.0}
            result['fusion_method'] = 'text_only'

        return result

    def predict_batch(self, X_tabular: np.ndarray) -> np.ndarray:
        """Batch tabular-only prediction (for evaluation/training)."""
        if self.tabular_model is None:
            raise RuntimeError("No tabular model available")
        raw_probs = self.tabular_model.predict_mortality(X_tabular)
        if self.tabular_calibrator is not None:
            return self.tabular_calibrator.calibrate(raw_probs)
        return raw_probs
