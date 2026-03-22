import numpy as np
import pandas as pd
from typing import Dict, Optional, List


class CounterfactualExplainer:
    """DICE-ML counterfactual explanations.

    Generates minimal feature changes to flip the prediction.
    """

    def __init__(self, continuous_features=None, feature_names=None):
        self.continuous_features = continuous_features or ["age", "los_days"]
        self.feature_names = feature_names
        self._explainer = None
        self._available = False

    def fit(self, model, X_train: pd.DataFrame, outcome_name: str = "target"):
        """Initialize DICE explainer."""
        try:
            import dice_ml

            full_data = X_train.copy()
            dice_data = dice_ml.Data(
                dataframe=full_data,
                continuous_features=self.continuous_features,
                outcome_name=outcome_name
            )
            dice_model = dice_ml.Model(model=model, backend="sklearn")
            self._explainer = dice_ml.Dice(dice_data, dice_model)
            self._available = True
        except ImportError:
            print("dice-ml not installed. Counterfactual explanations unavailable.")
            self._available = False
        except Exception as e:
            print(f"DICE initialization failed: {e}")
            self._available = False
        return self

    def generate(self, patient_features: pd.DataFrame,
                 features_to_vary: Optional[List[str]] = None) -> Dict:
        """Generate counterfactual explanation.

        Args:
            patient_features: Single-row DataFrame with patient features
            features_to_vary: Which features to allow changes in

        Returns:
            Dict with changes, narrative, and predictions
        """
        if not self._available or self._explainer is None:
            return self._fallback(patient_features)

        if features_to_vary is None:
            features_to_vary = self.continuous_features

        try:
            cf = self._explainer.generate_counterfactuals(
                patient_features,
                total_CFs=1,
                desired_class="opposite",
                features_to_vary=features_to_vary
            )

            if cf.cf_examples_list and cf.cf_examples_list[0].final_cfs_df is not None:
                cf_df = cf.cf_examples_list[0].final_cfs_df
                original = patient_features.iloc[0]
                counterfactual = cf_df.iloc[0]

                changes = {}
                for col in features_to_vary:
                    if col in original.index and col in counterfactual.index:
                        orig_val = original[col]
                        cf_val = counterfactual[col]
                        if abs(float(orig_val) - float(cf_val)) > 0.01:
                            changes[col] = (float(orig_val), float(cf_val))

                narrative = self._build_narrative(changes)
                return {
                    'changes': changes,
                    'narrative': narrative,
                    'counterfactual_found': True,
                }
        except Exception as e:
            print(f"Counterfactual generation failed: {e}")

        return self._fallback(patient_features)

    def _build_narrative(self, changes: Dict) -> str:
        if not changes:
            return "No actionable counterfactual found."
        parts = []
        for feat, (orig, cf) in changes.items():
            direction = "reduced" if cf < orig else "increased"
            parts.append(f"{feat} {direction} from {orig:.1f} to {cf:.1f}")
        return "If " + " and ".join(parts) + ", the prediction would change."

    def _fallback(self, patient_features: pd.DataFrame) -> Dict:
        return {
            'changes': {},
            'narrative': "Counterfactual explanation unavailable.",
            'counterfactual_found': False,
        }
