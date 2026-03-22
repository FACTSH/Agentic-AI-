# tool_registry.py
"""
Tool registry for function calling with LLMs
Defines schemas for all clinical tools in OpenAPI format
"""

from typing import Dict, List

# Tool schemas for Gemini function calling
TOOL_SCHEMAS = {
    "order_labs": {
        "name": "order_labs",
        "description": "Order laboratory tests for a patient. Returns the latest values for requested tests.",
        "parameters": {
            "type": "object",
            "properties": {
                "subject_id": {
                    "type": "integer",
                    "description": "Patient subject ID"
                },
                "lab_tests": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of lab test names to order (e.g., ['Creatinine', 'BUN', 'Sodium'])"
                }
            },
            "required": ["subject_id", "lab_tests"]
        }
    },
    "get_lab_trend": {
        "name": "get_lab_trend",
        "description": "Get trend analysis for a specific lab value over time. Useful for assessing if a condition is worsening or improving.",
        "parameters": {
            "type": "object",
            "properties": {
                "subject_id": {
                    "type": "integer",
                    "description": "Patient subject ID"
                },
                "lab_name": {
                    "type": "string",
                    "description": "Name of the lab test (e.g., 'Creatinine', 'BUN')"
                }
            },
            "required": ["subject_id", "lab_name"]
        }
    },
    "search_medications": {
        "name": "search_medications",
        "description": "Search for appropriate medications given an indication, considering contraindications and renal safety. Returns list of suitable medications with dosing information.",
        "parameters": {
            "type": "object",
            "properties": {
                "indication": {
                    "type": "string",
                    "description": "Clinical indication (e.g., 'hypertension', 'tachycardia')"
                },
                "contraindications": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of patient conditions that contraindicate certain medications"
                },
                "renal_dysfunction": {
                    "type": "boolean",
                    "description": "Whether patient has renal dysfunction (affects medication selection)"
                }
            },
            "required": ["indication"]
        }
    },
    "search_guidelines": {
        "name": "search_guidelines",
        "description": "Search for relevant clinical guidelines (KDIGO, AHA/ACC, Surviving Sepsis, etc.) based on a query. Returns evidence-based recommendations.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query describing the clinical scenario (e.g., 'hypertension with AKI', 'sepsis management')"
                }
            },
            "required": ["query"]
        }
    },
    "calculate_apache_ii": {
        "name": "calculate_apache_ii",
        "description": "Calculate APACHE-II mortality risk score. Provides objective risk stratification to guide treatment aggressiveness.",
        "parameters": {
            "type": "object",
            "properties": {
                "vitals": {
                    "type": "object",
                    "description": "Patient vital signs (HR, BP_systolic, BP_diastolic, SpO2, Temperature, MAP)"
                },
                "labs": {
                    "type": "object",
                    "description": "Patient lab values (Creatinine, BUN, Sodium, Potassium, etc.)"
                },
                "age": {
                    "type": "integer",
                    "description": "Patient age in years"
                }
            },
            "required": ["vitals", "labs", "age"]
        }
    },
    "predict_mortality": {
        "name": "predict_mortality",
        "description": "ML-based mortality prediction using the 4-pillar pipeline. Returns mortality probability, SHAP explanations, fairness check, and counterfactual. Preferred over APACHE-II when available.",
        "parameters": {
            "type": "object",
            "properties": {
                "patient_snapshot": {
                    "type": "object",
                    "description": "Patient snapshot dict with subject_id, hadm_id, vitals, labs, age, gender"
                }
            },
            "required": ["patient_snapshot"]
        }
    },
    "request_consult": {
        "name": "request_consult",
        "description": "Request specialist consultation. Use for urgent/complex cases or when expert input is needed.",
        "parameters": {
            "type": "object",
            "properties": {
                "specialty": {
                    "type": "string",
                    "description": "Medical specialty (e.g., 'nephrology', 'cardiology', 'critical_care')"
                },
                "patient_summary": {
                    "type": "string",
                    "description": "Brief summary of patient condition"
                },
                "question": {
                    "type": "string",
                    "description": "Specific question or concern for the specialist"
                },
                "urgency": {
                    "type": "string",
                    "enum": ["stat", "urgent", "routine"],
                    "description": "Urgency level: 'stat' (15-30 min), 'urgent' (1-2 hours), 'routine' (4-8 hours)"
                }
            },
            "required": ["specialty", "patient_summary", "question"]
        }
    }
}

# Mapping from tool names to actual tool instances and methods
# This will be populated when agent initializes
TOOL_MAPPING = {
    "order_labs": {"tool_key": "labs", "method": "order_labs"},
    "get_lab_trend": {"tool_key": "labs", "method": "get_trend"},
    "search_medications": {"tool_key": "medications", "method": "search_medications"},
    "search_guidelines": {"tool_key": "guidelines", "method": "search"},
    "calculate_apache_ii": {"tool_key": "risk", "method": "calculate_apache_ii"},
    "request_consult": {"tool_key": "consult", "method": "request_consult"},
    "predict_mortality": {"tool_key": "mortality_prediction", "method": "predict_mortality"},
}

def get_tool_schemas_for_llm() -> List[Dict]:
    """Convert tool schemas to format expected by Gemini function calling"""
    return list(TOOL_SCHEMAS.values())

def get_tool_by_name(tool_name: str, agent_tools: Dict):
    """Get the actual tool instance and method for a given tool name"""
    if tool_name not in TOOL_MAPPING:
        return None, None
    
    mapping = TOOL_MAPPING[tool_name]
    tool_instance = agent_tools.get(mapping["tool_key"])
    method_name = mapping["method"]
    
    if tool_instance and hasattr(tool_instance, method_name):
        return tool_instance, method_name
    
    return None, None

def validate_tool_call(tool_name: str, params: Dict) -> tuple[bool, str]:
    """Validate that a tool call has required parameters"""
    # Try direct match first
    if tool_name not in TOOL_SCHEMAS:
        # Try to find by function name in mapping
        if tool_name in TOOL_MAPPING:
            # Get the actual function name from mapping
            func_name = tool_name
        else:
            # Try partial match
            func_name = None
            for func in TOOL_SCHEMAS.keys():
                if tool_name in func or func in tool_name:
                    func_name = func
                    break
        
        if not func_name:
            return False, f"Unknown tool: {tool_name}"
    else:
        func_name = tool_name
    
    schema = TOOL_SCHEMAS[func_name]
    required = schema["parameters"].get("required", [])
    
    missing = [p for p in required if p not in params]
    if missing:
        return False, f"Missing required parameters: {', '.join(missing)}"
    
    return True, ""
