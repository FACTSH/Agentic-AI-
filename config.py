# config.py
"""
Configuration for LLM-based agent framework
Allows easy toggling of LLM features and fallback behavior
"""

import os

# Master LLM configuration
LLM_CONFIG = {
    "use_llm": True,  # Master switch - set False to disable all LLM features
    "llm_components": {
        "assessment": True,  # Use LLM for situation assessment
        "goals": True,  # Use LLM for goal formulation
        "planning": True,  # Use LLM for treatment planning
        "tool_calling": True,  # Use LLM for dynamic tool selection
        "reasoning": True,  # Use LLM for clinical reasoning/explanations
    },
    "fallback_on_error": True,  # Automatically fallback to rules if LLM fails
    "max_retries": 3,  # Number of retries for failed LLM calls
    "timeout_seconds": 30,  # Timeout for LLM API calls (increased for reliability)
    "model": "gemini-2.5-flash",  # Default Gemini model
    "fallback_models": ["gemini-2.5-flash", "gemini-2.5-flash"],  # Models to try if primary fails
    "temperature": 0.3,  # Lower temperature for consistent medical advice
    "max_output_tokens": 2048,  # Maximum tokens in LLM response
    "max_tool_executions": 10,  # Maximum number of tools to execute per patient
}

# Clinical guidelines embedded in prompts
CLINICAL_GUIDELINES = {
    "core_principles": [
        "Patient safety is paramount - avoid nephrotoxic drugs if renal dysfunction present",
        "Use evidence-based guidelines (KDIGO for AKI, AHA/ACC for hypertension, etc.)",
        "Address highest-risk concerns first",
        "Create logical sequential steps",
        "Request specialist consult for urgent/complex cases",
        "Check lab trends before major medication decisions",
        "Calculate risk scores for objective stratification",
    ],
    "guideline_sources": {
        "AKI": "KDIGO 2012 AKI Guidelines",
        "hypertension": "AHA/ACC 2017",
        "sepsis": "Surviving Sepsis Campaign 2021",
    }
}

# 4-Pillar Pipeline configuration
PIPELINE_CONFIG = {
    "use_ml_pipeline": True,        # Master switch for ML pipeline
    "model_dir": "models/",         # Directory for saved model artifacts
    "fusion_weights": {"tabular": 0.6, "text": 0.4},
    "fairness_threshold": 0.05,     # DP diff threshold for fairness flag
    "shap_top_k": 5,                # Number of top SHAP features
    "fallback_to_apache": True,     # Use APACHE-II if pipeline fails
    "use_adversarial_debiasing": True,
}

# Safety thresholds
SAFETY_CONFIG = {
    "min_confidence_threshold": 0.5,  # Reject decisions below this confidence
    "require_consult_for_urgent": True,  # Always request consult for urgent cases
    "validate_medications": True,  # Validate medication suggestions
    "check_contraindications": True,  # Always check contraindications
}

def get_config():
    """Get current configuration, allowing environment variable overrides"""
    config = LLM_CONFIG.copy()
    
    # Allow environment variable overrides
    if os.getenv("USE_LLM") is not None:
        config["use_llm"] = os.getenv("USE_LLM").lower() == "true"
    
    if os.getenv("GEMINI_MODEL"):
        config["model"] = os.getenv("GEMINI_MODEL")
    
    return config

def is_llm_enabled(component: str = None) -> bool:
    """Check if LLM is enabled for a specific component or overall"""
    config = get_config()
    
    if not config["use_llm"]:
        return False
    
    if component is None:
        return True
    
    return config["llm_components"].get(component, False)
