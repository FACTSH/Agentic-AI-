# llm_service.py
"""
Centralized LLM service for all agent interactions
Handles Gemini API calls with retry logic, structured outputs, and fallback management
"""

import json
import os
import time
import numpy as np
from typing import Dict, List, Optional, Any
from pathlib import Path
from config import get_config, CLINICAL_GUIDELINES

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    # Look for .env in the current directory and parent directories
    env_path = Path(__file__).parent / '.env'
    load_dotenv(dotenv_path=env_path)
    DOTENV_AVAILABLE = True
except ImportError:
    DOTENV_AVAILABLE = False

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("Warning: google-generativeai not available. Install with: pip install google-generativeai")


class NumpyJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles numpy types"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


class LLMService:
    """Centralized service for LLM interactions"""

    def _get_response_text(self, response) -> Optional[str]:
        """
        Extract text from Gemini response, handling both simple and multi-part responses.

        The response.text accessor only works for simple single-Part responses.
        For multi-part responses, we need to iterate through parts.
        """
        if not response:
            return None

        try:
            # Try the simple accessor first
            return response.text
        except ValueError:
            # Handle multi-part responses
            try:
                if hasattr(response, 'parts') and response.parts:
                    # Concatenate text from all parts
                    texts = []
                    for part in response.parts:
                        if hasattr(part, 'text') and part.text:
                            texts.append(part.text)
                    return ''.join(texts) if texts else None
                elif hasattr(response, 'candidates') and response.candidates:
                    # Try accessing via candidates
                    candidate = response.candidates[0]
                    if hasattr(candidate, 'content') and hasattr(candidate.content, 'parts'):
                        texts = []
                        for part in candidate.content.parts:
                            if hasattr(part, 'text') and part.text:
                                texts.append(part.text)
                        return ''.join(texts) if texts else None
            except Exception:
                pass
            return None

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        """
        Initialize LLM service
        
        Args:
            api_key: Gemini API key (or set GEMINI_API_KEY env var)
            model: Model name (or uses config default)
        """
        self.config = get_config()
        self.model_name = model or self.config["model"]
        self.available = GEMINI_AVAILABLE
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')
        self.token_usage = {"total_tokens": 0, "calls": 0, "errors": 0}
        self.model = None
        
        if not self.available:
            print("Warning:  Gemini not available - will use rule-based fallbacks")
            return
        if not self.api_key:
            print("Warning:  GEMINI_API_KEY not found - will use rule-based fallbacks")
            self.available = False
            return
        
        # Try to initialize with primary model, fallback if needed
        try:
            genai.configure(api_key=self.api_key)
            self.model = self._initialize_model(self.model_name)
            
            if self.model:
                # Test the model with a simple call (with option to skip)
                skip_test = os.getenv('SKIP_LLM_TEST', '').lower() == 'true'
                
                if skip_test:
                    print(f"OK: LLM Service initialized (model: {self.model_name}, test skipped)")
                    self.available = True
                elif self._test_model():
                    print(f"OK: LLM Service initialized (model: {self.model_name})")
                    self.available = True
                else:
                    print(f"Warning:  Model {self.model_name} test failed, trying fallbacks...")
                    self._try_fallback_models()
            else:
                print(f"Warning:  Failed to initialize {self.model_name}")
                self._try_fallback_models()
                
        except Exception as e:
            print(f"Warning:  Failed to initialize Gemini: {e}")
            self._try_fallback_models()
    
    def _initialize_model(self, model_name: str):
        """Initialize a specific model"""
        try:
            return genai.GenerativeModel(model_name)
        except Exception as e:
            print(f"   Warning:  Could not initialize {model_name}: {e}")
            return None
    
    def _test_model(self) -> bool:
        """Test if the model works with a simple call"""
        try:
            response = self.model.generate_content(
                "Reply with only 'OK'",
                generation_config=genai.GenerationConfig(
                    temperature=0,
                    max_output_tokens=10
                )
            )

            response_text = self._get_response_text(response)
            return True
        except Exception as e:
            error_str = str(e)
            print(error_str)
            if "quota" in error_str.lower() or "429" in error_str:
                print(f"   Warning:  Model test failed: API quota exceeded")
            elif "404" in error_str or "not found" in error_str.lower():
                print(f"   Warning:  Model test failed: Model not available")
            else:
                print(f"   Warning:  Model test failed: {error_str[:100]}")
            return False
    
    def _try_fallback_models(self):
        """Try fallback models if primary fails"""
        fallback_models = self.config.get("fallback_models", ["gemini-1.5-flash"])
        
        for fallback_model in fallback_models:
            if fallback_model == self.model_name:
                continue  # Already tried this one
            
            print(f"   Trying fallback model: {fallback_model}")
            model = self._initialize_model(fallback_model)
            
            if model:
                self.model = model
                self.model_name = fallback_model
                
                if self._test_model():
                    print(f"OK: Using fallback model: {fallback_model}")
                    self.available = True
                    return
        
        print("Warning:  All models failed - will use rule-based fallbacks")
        self.available = False
    
    def _call_with_retry(self, 
                        prompt: str, 
                        generation_config: Optional[Dict] = None,
                        max_retries: Optional[int] = None,
                        timeout: Optional[int] = None) -> tuple[bool, str, Dict]:
        """
        Call Gemini API with retry logic
        
        Returns:
            (success, content, metadata)
        """
        if not self.available:
            return False, "", {"error": "LLM not available"}
        
        max_retries = max_retries or self.config["max_retries"]
        timeout = timeout or self.config["timeout_seconds"]
        
        for attempt in range(max_retries):
            try:
                config = generation_config or genai.GenerationConfig(
                    temperature=self.config["temperature"],
                    max_output_tokens=self.config["max_output_tokens"]
                )
                
                start_time = time.time()
                
                # Make API call (without request_options for compatibility)
                response = self.model.generate_content(
                    prompt, 
                    generation_config=config
                )
                
                elapsed = time.time() - start_time
                
                # Check if we exceeded our desired timeout
                if elapsed > timeout:
                    print(f"   Warning:  LLM call took {elapsed:.1f}s (timeout: {timeout}s)")
                    if attempt < max_retries - 1:
                        continue
                
                # Check if response is blocked or empty
                response_text = self._get_response_text(response)
                if not response_text:
                    error_msg = "Empty or blocked response"
                    if hasattr(response, 'prompt_feedback'):
                        error_msg = f"Blocked: {response.prompt_feedback}"

                    if attempt < max_retries - 1:
                        print(f"   Warning: {error_msg}, retrying...")
                        time.sleep(1)
                        continue
                    return False, "", {"error": error_msg, "elapsed": elapsed}

                content = response_text.strip()
                
                # Track token usage if available
                if hasattr(response, 'usage_metadata'):
                    self.token_usage["total_tokens"] += getattr(
                        response.usage_metadata, 'total_token_count', 0
                    )
                self.token_usage["calls"] += 1
                
                return True, content, {
                    "elapsed": elapsed, 
                    "attempt": attempt + 1,
                    "tokens": getattr(response.usage_metadata, 'total_token_count', 0) if hasattr(response, 'usage_metadata') else 0
                }
                
            except Exception as e:
                self.token_usage["errors"] += 1
                error_msg = str(e)
                
                # Check for specific error types
                is_rate_limit = "429" in error_msg or "quota" in error_msg.lower()
                is_timeout = "timeout" in error_msg.lower() or "deadline" in error_msg.lower()
                is_not_found = "404" in error_msg or "not found" in error_msg.lower()
                
                if attempt < max_retries - 1:
                    # Adjust wait time based on error type
                    if is_rate_limit:
                        wait_time = min(2 ** (attempt + 2), 16)  # Longer for rate limits
                        print(f"   Warning:  Rate limit exceeded, waiting {wait_time}s...")
                    elif is_timeout:
                        wait_time = 1  # Short wait for timeouts
                        print(f"   Warning:  Request timed out, retrying in {wait_time}s...")
                    elif is_not_found:
                        print(f"   Warning:  Model not found: {error_msg[:100]}")
                        return False, "", {"error": "model_not_found", "details": error_msg}
                    else:
                        wait_time = 2 ** attempt  # Standard exponential backoff
                        print(f"   Warning:  LLM call failed (attempt {attempt + 1}/{max_retries}): {error_msg[:100]}")
                        print(f"   Retrying in {wait_time}s...")
                    
                    time.sleep(wait_time)
                else:
                    print(f"   Warning:  All retry attempts exhausted: {error_msg[:100]}")
                    return False, "", {
                        "error": error_msg, 
                        "attempt": attempt + 1,
                        "is_rate_limit": is_rate_limit,
                        "is_timeout": is_timeout,
                        "is_not_found": is_not_found
                    }
        
        return False, "", {"error": "max retries exceeded"}
    
    def _convert_to_serializable(self, obj: Any) -> Any:
        """Convert numpy/pandas types to native Python types for JSON serialization"""
        if isinstance(obj, dict):
            return {k: self._convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_serializable(item) for item in obj]
        elif isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif hasattr(obj, 'item'):  # For numpy scalars
            return obj.item()
        return obj
    
    def _parse_json_response(self, content: str) -> tuple[bool, Dict]:
        """Parse JSON from LLM response, handling markdown code blocks"""
        if not content:
            return False, {}
        
        try:
            # Remove markdown code blocks if present
            if '```json' in content:
                content = content.split('```json')[1].split('```')[0].strip()
            elif '```' in content:
                parts = content.split('```')
                if len(parts) >= 2:
                    content = parts[1].strip()
            
            # Try direct parsing
            return True, json.loads(content)
            
        except json.JSONDecodeError:
            # Try to extract JSON object from text
            try:
                # Look for JSON object boundaries
                if '{' in content and '}' in content:
                    start = content.find('{')
                    end = content.rfind('}') + 1
                    json_str = content[start:end]
                    return True, json.loads(json_str)
            except Exception:
                pass
            
            return False, {}
    
    def assess_patient_situation(self, 
                                vitals: Dict, 
                                labs: Dict, 
                                comorbidities: List[str], 
                                age: int) -> tuple[bool, Dict]:
        """
        Use LLM to assess patient clinical situation
        
        Returns:
            (success, situation_dict)
        """
        if not self.available or not self.config["llm_components"]["assessment"]:
            return False, {}
        
        prompt = f"""Analyze this ICU patient and return JSON with concerns:

Patient: {age}yo, Comorbidities: {', '.join(comorbidities) if comorbidities else 'None'}
Vitals: HR {vitals.get('HR', '?')}, BP {vitals.get('BP_systolic', '?')}/{vitals.get('BP_diastolic', '?')}, SpO2 {vitals.get('SpO2', '?')}%, Temp {vitals.get('Temperature', '?')}°F
Labs: Cr {labs.get('Creatinine', '?')}, BUN {labs.get('BUN', '?')}, Na {labs.get('Sodium', '?')}, K {labs.get('Potassium', '?')}

Return ONLY this JSON structure (no markdown):
{{
  "concerns": [
    {{"type": "concern_name", "confidence": 0.85, "value": "actual_value", "severity": "stable|moderate|urgent"}}
  ],
  "severity": "stable|moderate|urgent",
  "overall_confidence": 0.82,
  "reasoning": "Brief assessment"
}}

Common concerns: hypertension, tachycardia, hypoxemia, renal_dysfunction, hyperkalemia, fever
If stable, use one concern with type "stable"."""

        success, content, metadata = self._call_with_retry(prompt, timeout=15)
        
        if not success:
            print(f"   Warning: Assessment failed: {metadata.get('error', 'Unknown error')}")
            return False, {}
        
        success_parse, result = self._parse_json_response(content)
        
        if not success_parse:
            print(f"   Warning: Failed to parse JSON response")
            print(f"   Response preview: {content[:200]}")
            return False, {}
        
        # Validate required fields
        required_fields = ['concerns', 'severity', 'overall_confidence']
        if not all(field in result for field in required_fields):
            print(f"   Warning: Missing required fields in response")
            return False, {}
        
        # Add original data to result
        result['vitals'] = vitals
        result['labs'] = labs
        result['age'] = age
        result['comorbidities'] = comorbidities
        
        return True, result
    
    def formulate_goals(self, situation: Dict) -> tuple[bool, List[str]]:
        """
        Use LLM to formulate clinical goals
        
        Returns:
            (success, goals_list)
        """
        if not self.available or not self.config["llm_components"]["goals"]:
            return False, []
        
        # Format concerns concisely
        concerns_str = ""
        if isinstance(situation.get('concerns'), list):
            concerns_list = [
                f"{c.get('type', 'unknown')} ({c.get('severity', 'unknown')})"
                for c in situation['concerns'] if isinstance(c, dict)
            ]
            concerns_str = ", ".join(concerns_list)
        
        prompt = f"""Create clinical goals for this ICU patient:

Concerns: {concerns_str}
Severity: {situation.get('severity', 'unknown')}
Age: {situation.get('age', '?')}yo, Comorbidities: {', '.join(situation.get('comorbidities', []))}

Return ONLY this JSON (no markdown):
{{
  "goals": [
    "Specific measurable goal 1",
    "Specific measurable goal 2"
  ],
  "reasoning": "Brief prioritization"
}}

Goals should be specific (e.g., "Lower BP to <140/90 over 24h"), prioritized by urgency, and achievable."""

        success, content, metadata = self._call_with_retry(prompt, timeout=15)
        
        if not success:
            return False, []
        
        success_parse, result = self._parse_json_response(content)
        
        if not success_parse or 'goals' not in result:
            return False, []
        
        goals = result.get('goals', [])
        
        # Validate goals are strings
        if isinstance(goals, list):
            goals = [str(g).strip() for g in goals if g]
            return True, goals
        
        return False, []
    
    def create_treatment_plan(self, 
                             situation: Dict, 
                             goals: List[str], 
                             available_tools: List[str]) -> tuple[bool, Dict]:
        """
        Use LLM to create treatment plan with tool calls
        
        Returns:
            (success, plan_dict)
        """
        if not self.available or not self.config["llm_components"]["planning"]:
            return False, {}
        
        # Format inputs concisely
        concerns_str = ""
        if isinstance(situation.get('concerns'), list):
            concerns_list = [
                f"{c.get('type', 'unknown')}"
                for c in situation['concerns'] if isinstance(c, dict)
            ]
            concerns_str = ", ".join(concerns_list)
        
        goals_str = "\n".join([f"{i+1}. {g}" for i, g in enumerate(goals)])
        tools_str = ", ".join(available_tools)
        
        prompt = f"""Create treatment plan for ICU patient:

Concerns: {concerns_str} (Severity: {situation.get('severity', 'unknown')})
Patient: {situation.get('age', '?')}yo

Goals:
{goals_str}

Available tools: {tools_str}

Return ONLY this JSON (no markdown, max 4 steps):
{{
  "plan": [
    {{
      "step": 1,
      "tool": "exact_tool_name",
      "action": "specific_action",
      "params": {{"param": "value"}},
      "description": "Brief description (<50 chars)",
      "reasoning": "Clinical rationale (2 sentences)",
      "confidence": 0.85
    }}
  ],
  "reasoning": "Overall approach (3 sentences)",
  "key_priorities": ["priority1", "priority2"]
}}

Keep descriptions BRIEF. Tool names must match available tools exactly."""

        success, content, metadata = self._call_with_retry(prompt, timeout=20)
        
        if not success:
            return False, {}
        
        success_parse, result = self._parse_json_response(content)
        
        if not success_parse or 'plan' not in result:
            return False, {}
        
        return True, result
    
    def select_next_tool(self, 
                        context: Dict, 
                        executed_steps: List[Dict], 
                        available_tools: List[str]) -> tuple[bool, Optional[Dict]]:
        """
        Use LLM to dynamically select next tool based on context
        
        Returns:
            (success, tool_call_dict or None if plan complete)
        """
        if not self.available or not self.config["llm_components"]["tool_calling"]:
            return False, None
        
        # Format executed steps concisely
        steps_str = "None yet"
        if executed_steps:
            steps_str = "\n".join([
                f"{i+1}. {s.get('description', 'N/A')[:50]} - {str(s.get('result', {}))[:80]}"
                for i, s in enumerate(executed_steps[-3:])  # Last 3 steps only
            ])
        
        tools_str = ", ".join(available_tools)

        # Convert context to serializable format
        serializable_context = self._convert_to_serializable(context)

        prompt = f"""Decide next action for ICU patient management:

Context: {json.dumps(serializable_context, indent=2, cls=NumpyJSONEncoder)[:500]}

Executed steps:
{steps_str}

Available tools and their EXACT action names:
- labs: action "get_trend" (params: subject_id, lab_name) - get lab value trends
- labs: action "order_labs" (params: subject_id, lab_tests) - order specific lab tests
- medications: action "search_medications" (params: condition, contraindications) - find safe medications
- guidelines: action "search" (params: query) - search clinical guidelines
- risk: action "calculate_apache_ii" (params: vitals, labs, age) - calculate APACHE-II score
- consult: action "request_consult" (params: specialty, urgency, reason) - request specialist consult

IMPORTANT: You MUST use the exact action names listed above. Do not invent new action names.

Return ONLY one of these JSONs (no markdown):

Continue:
{{
  "action": "continue",
  "tool": "labs",
  "action_name": "get_trend",
  "params": {{"subject_id": 12345, "lab_name": "Creatinine"}},
  "description": "Brief description",
  "reasoning": "Why this is next"
}}

Complete:
{{
  "action": "complete",
  "reasoning": "Why plan is complete"
}}"""

        success, content, metadata = self._call_with_retry(prompt, timeout=15)
        
        if not success:
            return False, None
        
        success_parse, result = self._parse_json_response(content)
        
        if not success_parse or 'action' not in result:
            return False, None
        
        if result.get("action") == "complete":
            return True, None
        
        return True, result
    
    def generate_reasoning(self, 
                          situation: Dict, 
                          plan: List[Dict], 
                          execution_results: Dict) -> tuple[bool, str]:
        """
        Use LLM to generate clinical reasoning explanation
        
        Returns:
            (success, reasoning_text)
        """
        if not self.available or not self.config["llm_components"]["reasoning"]:
            return False, ""
        
        # Truncate long inputs (use custom encoder for numpy types)
        situation_str = json.dumps(situation, indent=2, cls=NumpyJSONEncoder)[:800]
        plan_str = json.dumps(plan, indent=2, cls=NumpyJSONEncoder)[:800]
        results_str = json.dumps(execution_results, indent=2, cls=NumpyJSONEncoder)[:800]
        
        prompt = f"""Generate clinical reasoning for this ICU patient management:

SITUATION:
{situation_str}

PLAN:
{plan_str}

RESULTS:
{results_str}

Write 3-4 paragraphs covering:
1. Assessment rationale
2. Treatment plan reasoning
3. Key clinical decisions
4. Overall approach

Use clear, professional medical language."""

        success, content, metadata = self._call_with_retry(prompt, timeout=20)
        
        if not success:
            return False, ""
        
        return True, content
    
    def get_token_usage(self) -> Dict:
        """Get token usage statistics"""
        return self.token_usage.copy()
    
    def get_status(self) -> Dict:
        """Get detailed service status"""
        return {
            "available": self.available,
            "model": self.model_name if self.available else None,
            "api_key_configured": bool(self.api_key),
            "total_calls": self.token_usage["calls"],
            "total_errors": self.token_usage["errors"],
            "total_tokens": self.token_usage["total_tokens"],
            "success_rate": (
                (self.token_usage["calls"] - self.token_usage["errors"]) / self.token_usage["calls"]
                if self.token_usage["calls"] > 0 else 0
            )
        }
    
    def health_check(self) -> tuple[bool, str]:
        """
        Perform health check on LLM service
        
        Returns:
            (is_healthy, status_message)
        """
        if not self.available:
            return False, "LLM service not available"
        
        if not self.model:
            return False, "No model initialized"
        
        try:
            response = self.model.generate_content(
                "Health check: reply 'OK'",
                generation_config=genai.GenerationConfig(
                    temperature=0,
                    max_output_tokens=10
                )
            )
            
            response_text = self._get_response_text(response)
            if response_text:
                return True, f"Healthy (model: {self.model_name})"
            else:
                return False, "Model returned empty response"

        except Exception as e:
            return False, f"Health check failed: {str(e)[:100]}"