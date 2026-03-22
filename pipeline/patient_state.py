from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional


@dataclass
class EnhancedPatientState:
    """Enhanced patient state vector incorporating all 4 pillars."""

    # Original agent context
    vitals: Dict = field(default_factory=dict)
    labs: Dict = field(default_factory=dict)
    demographics: Dict = field(default_factory=dict)
    comorbidities: List[str] = field(default_factory=list)

    # Pillar 1: ML prediction
    mortality_probability: Optional[float] = None
    model_contributions: Dict = field(default_factory=dict)

    # Pillar 2: Fairness
    fairness_flag: bool = False
    fairness_metrics: Dict = field(default_factory=dict)

    # Pillar 3: Explanations
    shap_top_k: List[Tuple] = field(default_factory=list)
    counterfactual: Dict = field(default_factory=dict)
    surrogate_rules: str = ""
    explanation_narrative: str = ""

    # Metadata
    prediction_confidence: Optional[float] = None
    data_quality_flags: Dict = field(default_factory=dict)

    def risk_category(self) -> str:
        """Categorize mortality risk."""
        if self.mortality_probability is None:
            return "unknown"
        if self.mortality_probability < 0.1:
            return "low"
        elif self.mortality_probability < 0.3:
            return "moderate"
        elif self.mortality_probability < 0.6:
            return "high"
        else:
            return "very_high"

    def to_agent_context(self) -> str:
        """Format as text for injection into LLM prompts."""
        lines = []

        if self.mortality_probability is not None:
            risk = self.risk_category().upper().replace("_", " ")
            lines.append(
                f"ML Mortality Risk: {self.mortality_probability:.1%} ({risk})"
            )

        if self.model_contributions:
            parts = [f"{k}: {v:.1%}" if isinstance(v, float) else f"{k}: {v}"
                     for k, v in self.model_contributions.items()]
            lines.append(f"Model Contributions: {', '.join(parts)}")

        if self.shap_top_k:
            shap_parts = []
            for name, value, direction in self.shap_top_k[:5]:
                shap_parts.append(f"{name} ({value:+.3f}, {direction})")
            lines.append(f"Key Risk Factors (SHAP): {', '.join(shap_parts)}")

        if self.counterfactual.get('counterfactual_found'):
            lines.append(f"Counterfactual: {self.counterfactual.get('narrative', '')}")

        if self.surrogate_rules:
            lines.append(f"Decision Rules: {self.surrogate_rules}")

        flag_str = "BIAS DETECTED" if self.fairness_flag else "No bias detected"
        dp = self.fairness_metrics.get('demographic_parity_diff')
        if dp is not None:
            lines.append(f"Fairness: {flag_str} (DP diff = {dp:.4f})")
        else:
            lines.append(f"Fairness: {flag_str}")

        return "\n".join(lines)

    def to_dict(self) -> Dict:
        """Convert to serializable dict."""
        return {
            'mortality_probability': self.mortality_probability,
            'risk_category': self.risk_category(),
            'fairness_flag': self.fairness_flag,
            'fairness_metrics': self.fairness_metrics,
            'shap_top_k': self.shap_top_k,
            'counterfactual': self.counterfactual,
            'surrogate_rules': self.surrogate_rules,
            'explanation_narrative': self.explanation_narrative,
            'model_contributions': self.model_contributions,
        }
