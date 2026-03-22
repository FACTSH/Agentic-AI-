import numpy as np
import joblib
import os
from typing import Optional, List
from sklearn.tree import DecisionTreeClassifier


class SurrogateRuleExplainer:
    """Decision tree surrogate model for human-readable rules.

    Trains a shallow decision tree on the main model's predictions
    to extract IF-THEN clinical rules.
    """

    def __init__(self, max_depth: int = 3, feature_names: Optional[List[str]] = None):
        self.max_depth = max_depth
        self.feature_names = feature_names
        self.surrogate = None

    def fit(self, X_train: np.ndarray, model_predictions: np.ndarray,
            feature_names: Optional[List[str]] = None):
        """Train surrogate tree on main model's predictions."""
        if feature_names is not None:
            self.feature_names = feature_names
        self.surrogate = DecisionTreeClassifier(max_depth=self.max_depth, random_state=42)
        self.surrogate.fit(X_train, model_predictions)
        return self

    def get_rules(self, X_instance: np.ndarray) -> str:
        """Get the decision path rules for a specific patient."""
        if self.surrogate is None:
            return "Surrogate model not fitted."

        if len(X_instance.shape) == 1:
            X_instance = X_instance.reshape(1, -1)

        tree = self.surrogate.tree_
        node_indicator = self.surrogate.decision_path(X_instance)
        node_indices = node_indicator.indices[
            node_indicator.indptr[0]:node_indicator.indptr[1]
        ]

        rules = []
        for node_id in node_indices:
            if tree.children_left[node_id] == tree.children_right[node_id]:
                # Leaf node
                prediction = "HIGH RISK" if tree.value[node_id][0][1] > tree.value[node_id][0][0] else "LOW RISK"
                rules.append(f"THEN {prediction}")
            else:
                feature_idx = tree.feature[node_id]
                threshold = tree.threshold[node_id]
                fname = self.feature_names[feature_idx] if self.feature_names and feature_idx < len(self.feature_names) else f"feature_{feature_idx}"
                value = X_instance[0, feature_idx]
                if value <= threshold:
                    rules.append(f"IF {fname} <= {threshold:.2f}")
                else:
                    rules.append(f"IF {fname} > {threshold:.2f}")

        return " AND ".join(rules)

    def get_all_rules_text(self) -> str:
        """Get a text representation of all rules in the tree."""
        if self.surrogate is None:
            return "Surrogate model not fitted."

        from sklearn.tree import export_text
        return export_text(
            self.surrogate,
            feature_names=self.feature_names if self.feature_names else None,
            max_depth=self.max_depth
        )

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        joblib.dump({
            'surrogate': self.surrogate,
            'feature_names': self.feature_names,
            'max_depth': self.max_depth
        }, path)

    def load(self, path: str):
        data = joblib.load(path)
        self.surrogate = data['surrogate']
        self.feature_names = data['feature_names']
        self.max_depth = data['max_depth']
        return self
