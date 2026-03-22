from typing import Dict, List, Tuple, Optional


def format_for_agent(shap_result: Optional[Dict] = None,
                     counterfactual_result: Optional[Dict] = None,
                     surrogate_rules: Optional[str] = None) -> Dict:
    """Format all explainability outputs into agent-consumable context.

    Returns a dict with structured explanations and a narrative string
    suitable for injection into LLM prompts.
    """
    result = {
        'shap_top_k': [],
        'counterfactual_summary': '',
        'decision_rules': '',
        'narrative': '',
    }

    narrative_parts = []

    # SHAP Top-K
    if shap_result and 'top_k_features' in shap_result:
        result['shap_top_k'] = shap_result['top_k_features']
        shap_lines = []
        for name, value, direction in shap_result['top_k_features']:
            shap_lines.append(f"  {name}: {value:+.4f} ({direction})")
        if shap_lines:
            narrative_parts.append("Key Risk Factors (SHAP):\n" + "\n".join(shap_lines))

    # Counterfactual
    if counterfactual_result:
        cf_narrative = counterfactual_result.get('narrative', '')
        result['counterfactual_summary'] = cf_narrative
        if cf_narrative and counterfactual_result.get('counterfactual_found', False):
            narrative_parts.append(f"Counterfactual: {cf_narrative}")

    # Surrogate rules
    if surrogate_rules:
        result['decision_rules'] = surrogate_rules
        narrative_parts.append(f"Decision Rules: {surrogate_rules}")

    result['narrative'] = "\n".join(narrative_parts) if narrative_parts else "No explanations available."

    return result
