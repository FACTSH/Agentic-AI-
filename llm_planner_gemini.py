# llm_planner_gemini.py
import json
import os
from typing import Dict, List

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("⚠️  google-generativeai not available. Install with: pip install google-generativeai")

class GeminiPlanner:
    """Use Gemini API for treatment planning reasoning"""

    def _get_response_text(self, response):
        """
        Extract text from Gemini response, handling both simple and multi-part responses.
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
                    texts = []
                    for part in response.parts:
                        if hasattr(part, 'text') and part.text:
                            texts.append(part.text)
                    return ''.join(texts) if texts else None
                elif hasattr(response, 'candidates') and response.candidates:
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

    def __init__(self, api_key=None, model='gemini-2.5-flash'):
        """
        Get free API key from: https://aistudio.google.com/app/apikey
        
        Set as environment variable:
        export GEMINI_API_KEY='your-api-key-here'
        
        Or pass directly (not recommended for production):
        planner = GeminiPlanner(api_key='your-key')
        
        Models available:
        - gemini-1.5-flash (faster, cheaper)
        - gemini-1.5-pro (better quality)
        """
        self.model_name = model
        self.available = GEMINI_AVAILABLE
        
        if not self.available:
            return
        
        # Get API key
        api_key = api_key or os.getenv('GEMINI_API_KEY')
        if not api_key:
            print("⚠️  GEMINI_API_KEY not found. Set it with:")
            print("   export GEMINI_API_KEY='your-api-key'")
            print("   Get key from: https://aistudio.google.com/app/apikey")
            self.available = False
            return
        
        try:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(model)
            print(f"✓ Gemini API configured (model: {model})")
        except Exception as e:
            print(f"⚠️  Failed to configure Gemini: {e}")
            self.available = False
    
    def create_plan_with_llm(self, situation: Dict, goals: List[str], available_tools: List[str]) -> Dict:
        """Generate treatment plan using Gemini API"""
        
        if not self.available:
            return self._fallback_plan(situation, goals)
        
        # Create structured prompt
        prompt = self._create_prompt(situation, goals, available_tools)
        
        try:
            print(f"   🤖 Querying Gemini API ({self.model_name})...")
            
            # Call Gemini with higher token limit
            response = self.model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.3,  # Lower for consistent medical advice
                    max_output_tokens=2048  # Increased for longer responses
                )
            )
            
            # Parse response
            content = self._get_response_text(response)
            if not content:
                print("   ⚠️  Gemini returned empty response")
                return self._fallback_plan(situation, goals)
            content = content.strip()
            
            # Clean up response if it has markdown code blocks
            if '```json' in content:
                content = content.split('```json')[1].split('```')[0].strip()
            elif '```' in content:
                content = content.split('```')[1].split('```')[0].strip()
            
            # Try to parse JSON
            plan_json = json.loads(content)
            
            return {
                'success': True,
                'plan': plan_json.get('plan', []),
                'reasoning': plan_json.get('reasoning', ''),
                'key_priorities': plan_json.get('key_priorities', []),
                'llm_used': True,
                'model': self.model_name
            }
            
        except json.JSONDecodeError as e:
            print(f"   ⚠️  Gemini returned invalid JSON: {e}")
            print(f"   Response length: {len(content)} chars")
            print(f"   First 300 chars: {content[:300]}...")
            if len(content) > 300:
                print(f"   Last 100 chars: ...{content[-100:]}")
            
            # Try to be more lenient - sometimes Gemini adds text after the JSON
            try:
                # Look for complete JSON object
                if '{' in content and '}' in content:
                    start = content.find('{')
                    # Find the last closing brace
                    end = content.rfind('}') + 1
                    json_str = content[start:end]
                    plan_json = json.loads(json_str)
                    
                    print(f"   ✓ Recovered JSON after cleanup")
                    return {
                        'success': True,
                        'plan': plan_json.get('plan', []),
                        'reasoning': plan_json.get('reasoning', ''),
                        'key_priorities': plan_json.get('key_priorities', []),
                        'llm_used': True,
                        'model': self.model_name
                    }
            except:
                pass
            
            return self._fallback_plan(situation, goals)
        except Exception as e:
            print(f"   ⚠️  Gemini API call failed: {e}")
            return self._fallback_plan(situation, goals)
    
    def _create_prompt(self, situation: Dict, goals: List[str], tools: List[str]) -> str:
        """Create structured prompt for Gemini"""
        
        # Extract concern types
        if isinstance(situation['concerns'], list):
            if len(situation['concerns']) > 0 and isinstance(situation['concerns'][0], dict):
                concerns_str = ", ".join([f"{c['type']} (confidence: {c.get('confidence', 'N/A')})" 
                                         for c in situation['concerns']])
            else:
                concerns_str = ", ".join(situation['concerns'])
        else:
            concerns_str = str(situation['concerns'])
        
        goals_str = "\n".join([f"  {i+1}. {g}" for i, g in enumerate(goals)])
        tools_str = "\n".join([f"  - {t}" for t in tools])
        
        prompt = f"""
You are an ICU physician assistant creating a treatment plan. Generate a JSON response with a structured treatment plan.

PATIENT SITUATION:
- Primary Concerns: {concerns_str}
- Overall Severity: {situation['severity']}
- Patient Age: {situation['age']} years
- Comorbidities: {', '.join(situation['comorbidities'])}
- Overall Confidence: {situation.get('overall_confidence', 'N/A')}

Key Vitals:
- Heart Rate: {situation['vitals'].get('HR', 'N/A')} bpm
- Blood Pressure: {situation['vitals'].get('BP_systolic', 'N/A')}/{situation['vitals'].get('BP_diastolic', 'N/A')} mmHg
- SpO2: {situation['vitals'].get('SpO2', 'N/A')}%
- Temperature: {situation['vitals'].get('Temperature', 'N/A')}°F

Key Labs:
- Creatinine: {situation['labs'].get('Creatinine', 'N/A')} mg/dL
- BUN: {situation['labs'].get('BUN', 'N/A')} mg/dL
- Sodium: {situation['labs'].get('Sodium', 'N/A')} mEq/L
- Potassium: {situation['labs'].get('Potassium', 'N/A')} mEq/L

CLINICAL GOALS:
{goals_str}

AVAILABLE TOOLS:
{tools_str}

Tool descriptions:
- labs: Order lab tests or get lab trends
- medications: Search for appropriate medications considering contraindications
- guidelines: Search clinical guidelines (KDIGO, AHA/ACC, Surviving Sepsis, etc.)
- risk: Calculate risk scores (APACHE-II, SOFA)
- consult: Request specialist consultation

IMPORTANT CLINICAL CONSIDERATIONS:
1. Patient safety is paramount - avoid nephrotoxic drugs if renal dysfunction present
2. Use evidence-based guidelines (KDIGO for AKI, AHA/ACC for hypertension, etc.)
3. Address highest-risk concerns first
4. Create logical sequential steps
5. Request specialist consult for urgent/complex cases
6. Check lab trends before major medication decisions
7. Calculate risk scores for objective stratification

Generate a JSON response with this exact structure. Keep descriptions BRIEF (under 50 chars):
{{
  "plan": [
    {{
      "step": 1,
      "tool": "tool_name",
      "action": "specific_action",
      "description": "Brief description",
      "reasoning": "Clinical reasoning (2-3 sentences max)",
      "confidence": 0.85
    }}
  ],
  "reasoning": "Overall clinical reasoning (3-4 sentences max)",
  "key_priorities": ["priority1", "priority2"]
}}

CRITICAL: 
- Keep descriptions and reasoning CONCISE
- Limit to 3-4 plan steps maximum
- Respond ONLY with valid JSON
- No markdown, no extra text
"""
        return prompt
    
    def _fallback_plan(self, situation: Dict, goals: List[str]) -> Dict:
        """Fallback if Gemini unavailable"""
        return {
            'success': False,
            'plan': [],
            'reasoning': 'Gemini API not available - using rule-based planning',
            'key_priorities': [],
            'llm_used': False
        }
    
    def enhance_plan_reasoning(self, plan_step: Dict, situation: Dict) -> str:
        """Use Gemini to enhance reasoning for a specific plan step"""
        
        if not self.available:
            return plan_step.get('reasoning', 'No additional reasoning available')
        
        try:
            prompt = f"""
Explain the clinical reasoning for this treatment decision in 2-3 sentences:

Patient situation: {situation['concerns']}
Planned action: {plan_step['description']}

Provide brief clinical explanation referencing relevant guidelines or evidence.
"""
            
            response = self.model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(temperature=0.3)
            )

            response_text = self._get_response_text(response)
            return response_text.strip() if response_text else plan_step.get('reasoning', 'Reasoning not available')

        except Exception as e:
            return plan_step.get('reasoning', 'Reasoning not available')


def enhance_agent_with_gemini(agent, api_key=None, model='gemini-2.5-flash', use_llm=True):
    """
    Add Gemini LLM planning to existing agent
    
    Args:
        agent: The AgenticICUAgent instance
        api_key: Gemini API key (or set GEMINI_API_KEY env var)
        model: Gemini model to use (default: gemini-1.5-flash)
        use_llm: Whether to use LLM (set False to disable)
    """
    
    agent.llm_planner = GeminiPlanner(api_key=api_key, model=model)
    agent.use_llm = use_llm and agent.llm_planner.available
    
    # Save original method
    agent._create_plan_original = agent._create_plan
    
    # Replace with LLM-enhanced version
    def _create_plan_with_llm(situation, goals):
        """Try LLM first, fallback to rules"""
        
        if not agent.use_llm:
            return agent._create_plan_original(situation, goals)
        
        print("\n💭 ATTEMPTING GEMINI-BASED PLANNING...")
        
        available_tools = list(agent.tools.keys())
        llm_result = agent.llm_planner.create_plan_with_llm(situation, goals, available_tools)
        
        if llm_result['success'] and llm_result['plan']:
            print(f"   ✓ Using Gemini-generated plan (model: {llm_result.get('model', 'unknown')})")
            
            if llm_result.get('reasoning'):
                print(f"   Gemini Reasoning: {llm_result['reasoning'][:150]}...")
            
            if llm_result.get('key_priorities'):
                print(f"   Key Priorities: {', '.join(llm_result['key_priorities'])}")
            
            # Format plan to match expected structure
            formatted_plan = []
            for step in llm_result['plan']:
                formatted_plan.append({
                    'step': step.get('step', len(formatted_plan) + 1),
                    'tool': step.get('tool', 'unknown'),
                    'action': step.get('action', 'unknown'),
                    'params': step.get('params', {}),
                    'description': step.get('description', ''),
                    'reasoning': step.get('reasoning', ''),
                    'confidence': step.get('confidence', 0.5)
                })
            
            return formatted_plan if formatted_plan else agent._create_plan_original(situation, goals)
        else:
            print(f"   ⚠️  Falling back to rule-based planning")
            return agent._create_plan_original(situation, goals)
    
    agent._create_plan = _create_plan_with_llm
    
    return agent


# Example usage
if __name__ == "__main__":
    print("Gemini Planner Module")
    print("=" * 50)
    print(f"Gemini Available: {GEMINI_AVAILABLE}")
    
    if GEMINI_AVAILABLE:
        api_key = os.getenv('GEMINI_API_KEY')
        if api_key:
            print("\n✓ Gemini API key found in environment")
        else:
            print("\n✗ GEMINI_API_KEY not set")
        
        print("\nTo use this module:")
        print("1. Get free API key: https://aistudio.google.com/app/apikey")
        print("2. Set environment variable: export GEMINI_API_KEY='your-key'")
        print("3. Import and use enhance_agent_with_gemini()")
    else:
        print("\n✗ google-generativeai is not installed")
        print("\nTo install:")
        print("pip install google-generativeai")
