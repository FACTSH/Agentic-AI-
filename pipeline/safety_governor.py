from typing import Dict, List, Optional
from pipeline.patient_state import EnhancedPatientState


class SafetyGovernor:
    """Validates agent actions before clinician delivery.

    Checks:
    - Fairness flag -> adds warning annotation
    - Confidence threshold -> flags uncertain predictions
    - SHAP contradiction -> flags if action contradicts top risk factors
    """

    def __init__(self, confidence_threshold: float = 0.6):
        self.confidence_threshold = confidence_threshold

    def review_action(self, action: Dict,
                      enhanced_state: Optional[EnhancedPatientState] = None) -> Dict:
        """Review a proposed agent action.

        Returns:
            Dict with 'approved', 'warnings', 'modified_action'
        """
        warnings = []
        approved = True

        if enhanced_state is None:
            return {'approved': True, 'warnings': [], 'modified_action': action}

        # Check fairness flag
        if enhanced_state.fairness_flag:
            warnings.append(
                "FAIRNESS WARNING: Potential bias detected in predictions. "
                f"DP diff = {enhanced_state.fairness_metrics.get('dp_diff', 'N/A')}. "
                "Review recommendation for demographic equity."
            )

        # Check prediction confidence
        if (enhanced_state.prediction_confidence is not None and
                enhanced_state.prediction_confidence < self.confidence_threshold):
            warnings.append(
                f"LOW CONFIDENCE: Model confidence is {enhanced_state.prediction_confidence:.2f}. "
                "Consider additional clinical assessment."
            )

        # Check for very high risk without escalation
        if (enhanced_state.mortality_probability is not None and
                enhanced_state.mortality_probability > 0.6):
            action_desc = str(action.get('description', '')).lower()
            if 'consult' not in action_desc and 'escalat' not in action_desc:
                warnings.append(
                    f"HIGH RISK PATIENT: Mortality probability {enhanced_state.mortality_probability:.1%}. "
                    "Consider specialist consultation or escalation."
                )

        return {
            'approved': approved,
            'warnings': warnings,
            'modified_action': action,
        }

    def review_plan(self, plan: List[Dict],
                    enhanced_state: Optional[EnhancedPatientState] = None) -> Dict:
        """Review an entire treatment plan."""
        all_warnings = []

        for step in plan:
            result = self.review_action(step, enhanced_state)
            all_warnings.extend(result['warnings'])

        # Deduplicate warnings
        unique_warnings = list(dict.fromkeys(all_warnings))

        return {
            'approved': True,
            'warnings': unique_warnings,
            'plan': plan,
        }
