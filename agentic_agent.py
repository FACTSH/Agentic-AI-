# agentic_agent.py
from clinical_tools import LabOrderingTool, MedicationTool, GuidelineTool, RiskCalculatorTool, ConsultTool
from typing import Dict, List, Optional
from llm_service import LLMService
from config import get_config, is_llm_enabled
from tool_registry import get_tool_by_name, validate_tool_call

class AgenticICUAgent:
    """
    Autonomous ICU Agent that:
    1. Assesses patient situation (augmented with ML predictions)
    2. Formulates goals
    3. Creates multi-step plans (guided by SHAP features)
    4. Executes using tools
    5. Replans adaptively

    Supports optional 4-pillar pipeline integration:
    - Pillar 1: Fine-tuned ensemble (ClinicalBERT + Adversarial LSTM)
    - Pillar 2: Bias-mitigated predictions with fairness monitoring
    - Pillar 3: SHAP, counterfactual, and surrogate rule explanations
    - Pillar 4: This agent with safety governor
    """

    def __init__(
        self,
        lab_tool: LabOrderingTool,
        med_tool: MedicationTool,
        guideline_tool: GuidelineTool,
        risk_tool: RiskCalculatorTool,
        consult_tool: ConsultTool,
        llm_service: Optional[LLMService] = None,
        pipeline=None,
        safety_governor=None,
    ):
        self.tools = {
            'labs': lab_tool,
            'medications': med_tool,
            'guidelines': guideline_tool,
            'risk': risk_tool,
            'consult': consult_tool
        }

        # 4-pillar pipeline integration (optional)
        self.pipeline = pipeline
        self.safety_governor = safety_governor
        self.enhanced_state = None

        # Register ML prediction tool if pipeline available
        if self.pipeline is not None:
            from clinical_tools import MortalityPredictionTool
            self.tools['mortality_prediction'] = MortalityPredictionTool(self.pipeline)

        # Initialize LLM service if not provided
        self.llm_service = llm_service or LLMService()
        self.config = get_config()

        self.patient_context = {}
        self.plan = []
        self.executed_steps = []
        self.use_dynamic_execution = is_llm_enabled("tool_calling")
        self.llm_usage_tracking = {
            'assessment': False,
            'goals': False,
            'planning': False,
            'reasoning': False
        }
    
    def manage_patient(self, patient_snapshot: Dict) -> Dict:
        """Main agentic loop"""

        print("\n" + "="*80)
        print(f"AGENTIC ICU AGENT")
        print(f"   Patient ID: {patient_snapshot['subject_id']}")
        print("="*80)

        self.patient_context = patient_snapshot
        self.enhanced_state = None

        # PRE-STEP: Run 4-pillar ML pipeline if available
        if self.pipeline is not None and self.pipeline.ready:
            print("\n--- 4-PILLAR ML PIPELINE ---")
            try:
                self.enhanced_state = self.pipeline.predict(patient_snapshot)
                if self.enhanced_state.mortality_probability is not None:
                    risk = self.enhanced_state.risk_category().upper().replace("_", " ")
                    print(f"   ML Mortality Risk: {self.enhanced_state.mortality_probability:.1%} ({risk})")
                    if self.enhanced_state.shap_top_k:
                        print(f"   Top Risk Factors (SHAP):")
                        for name, val, direction in self.enhanced_state.shap_top_k[:3]:
                            print(f"     - {name}: {val:+.4f} ({direction})")
                    if self.enhanced_state.fairness_flag:
                        print(f"   FAIRNESS WARNING: Potential bias detected")
                    if self.enhanced_state.counterfactual.get('counterfactual_found'):
                        print(f"   Counterfactual: {self.enhanced_state.counterfactual.get('narrative', '')}")
                else:
                    print("   ML prediction unavailable, using rule-based assessment")
            except Exception as e:
                print(f"   ML pipeline error: {e}, falling back to rules")
                self.enhanced_state = None

        # STEP 1: Assess Situation
        situation = self._assess_situation(patient_snapshot)
        
        # STEP 2: Formulate Goals
        goals = self._formulate_goals(situation)
        
        # STEP 3: Create Treatment Plan
        plan = self._create_plan(situation, goals)
        
        # STEP 4: Execute Plan
        execution_results = self._execute_plan(plan)
        
        # STEP 5: Check if Replanning Needed
        if self._requires_replanning(execution_results, situation):
            print("\n🔄 REPLANNING TRIGGERED")
            new_plan = self._replan(execution_results, goals)
            execution_results.update(self._execute_plan(new_plan))
        
        # Generate explanation
        reasoning = self._explain_reasoning(situation, plan, execution_results)
        
        result = {
            'situation': situation,
            'goals': goals,
            'plan': plan,
            'execution_results': execution_results,
            'reasoning': reasoning,
            'replanned': len([s for s in self.executed_steps if 'REPLAN' in str(s)]) > 0,
            'llm_assessment': self.llm_usage_tracking['assessment'],
            'llm_goals': self.llm_usage_tracking['goals'],
            'llm_planning': self.llm_usage_tracking['planning'],
            'llm_reasoning': self.llm_usage_tracking['reasoning'],
        }

        # Add 4-pillar outputs if available
        if self.enhanced_state is not None:
            result['mortality_probability'] = self.enhanced_state.mortality_probability
            result['risk_category'] = self.enhanced_state.risk_category()
            result['fairness_flag'] = self.enhanced_state.fairness_flag
            result['fairness_metrics'] = self.enhanced_state.fairness_metrics
            result['shap_top_k'] = self.enhanced_state.shap_top_k
            result['counterfactual'] = self.enhanced_state.counterfactual
            result['explanation_narrative'] = self.enhanced_state.explanation_narrative

        return result
    
    def _assess_situation(self, snapshot: Dict) -> Dict:
        """Assess patient's clinical situation with confidence scores - LLM-first with rule fallback"""
        
        print("\n📋 SITUATION ASSESSMENT")
        
        vitals = snapshot['vitals']
        labs = snapshot['labs']
        comorbidities = snapshot.get('comorbidities', [])
        age = snapshot.get('age', 0)
        
        # Try LLM assessment first
        if is_llm_enabled("assessment") and self.llm_service.available:
            print("   🤖 Using LLM for assessment...")
            success, llm_situation = self.llm_service.assess_patient_situation(
                vitals, labs, comorbidities, age
            )
            
            if success and llm_situation:
                # Validate LLM output has required fields
                if 'concerns' in llm_situation and 'severity' in llm_situation:
                    print(f"   ✓ LLM assessment complete")
                    self.llm_usage_tracking['assessment'] = True
                    # Display concerns
                    for concern in llm_situation.get('concerns', []):
                        if isinstance(concern, dict):
                            conf = concern.get('confidence', 'N/A')
                            print(f"   ⚠ {concern.get('type', 'unknown')} [Confidence: {conf}]")
                    print(f"   Overall severity: {llm_situation.get('severity', 'unknown').upper()} "
                          f"(Confidence: {llm_situation.get('overall_confidence', 'N/A')})")
                    return llm_situation
                else:
                    print("   ⚠️  LLM assessment incomplete, falling back to rules...")
            else:
                print("   ⚠️  LLM assessment failed, falling back to rules...")
        
        # Fallback to rule-based assessment
        print("   Using rule-based assessment...")
        situation = self._assess_situation_rules(snapshot)

        # Augment with ML prediction if available
        if self.enhanced_state is not None and self.enhanced_state.mortality_probability is not None:
            ml_prob = self.enhanced_state.mortality_probability
            ml_confidence = self.enhanced_state.prediction_confidence or 0.8
            situation['concerns'].append({
                'type': 'ml_mortality_prediction',
                'confidence': round(ml_confidence, 2),
                'value': round(ml_prob, 4),
                'severity': self.enhanced_state.risk_category(),
            })
            # Upgrade severity if ML predicts high risk
            if ml_prob > 0.6 and situation['severity'] not in ['urgent', 'critical']:
                situation['severity'] = 'urgent'
            print(f"   ML Mortality: {ml_prob:.1%} (confidence: {ml_confidence:.2f})")

        return situation
    
    def _assess_situation_rules(self, snapshot: Dict) -> Dict:
        """Rule-based fallback for situation assessment"""
        concerns = []
        severity = "stable"
        
        vitals = snapshot['vitals']
        labs = snapshot['labs']
        
        # Check BP with confidence
        bp_sys = vitals.get('BP_systolic')
        if bp_sys and bp_sys > 160:
            confidence = min(0.5 + (bp_sys - 160) / 80, 1.0)
            concerns.append({
                'type': 'hypertension',
                'confidence': round(confidence, 2),
                'value': bp_sys,
                'severity': 'urgent' if bp_sys > 180 else 'moderate'
            })
            severity = "urgent" if bp_sys > 180 else "moderate"
            print(f"   ⚠ Hypertension detected (BP: {bp_sys}/{vitals.get('BP_diastolic')}) [Confidence: {confidence:.2f}]")
        
        # Check HR with confidence
        hr = vitals.get('HR')
        if hr and hr > 100:
            confidence = min(0.5 + (hr - 100) / 80, 1.0)
            concerns.append({
                'type': 'tachycardia',
                'confidence': round(confidence, 2),
                'value': hr,
                'severity': 'moderate'
            })
            print(f"   ⚠ Tachycardia detected (HR: {hr}) [Confidence: {confidence:.2f}]")
        
        # Check SpO2 with confidence
        spo2 = vitals.get('SpO2')
        if spo2 and spo2 < 92:
            confidence = min(1.0, (92 - spo2) / 10 + 0.5)
            concerns.append({
                'type': 'hypoxemia',
                'confidence': round(confidence, 2),
                'value': spo2,
                'severity': 'urgent'
            })
            severity = "urgent"
            print(f"   ⚠ Hypoxemia detected (SpO2: {spo2}%) [Confidence: {confidence:.2f}]")
        
        # Check Creatinine with confidence
        creat = labs.get('Creatinine')
        if creat and creat > 1.5:
            confidence = min(0.5 + (creat - 1.5) / 3.0, 1.0)
            concerns.append({
                'type': 'renal_dysfunction',
                'confidence': round(confidence, 2),
                'value': creat,
                'severity': 'urgent' if creat > 2.5 else 'moderate'
            })
            if creat > 2.5:
                severity = "urgent"
            print(f"   ⚠ Elevated creatinine (Creat: {creat}) [Confidence: {confidence:.2f}]")
        
        # Check comorbidities
        if 'CKD' in snapshot['comorbidities'] or 'Diabetes' in snapshot['comorbidities']:
            concerns.append({
                'type': 'chronic_conditions',
                'confidence': 1.0,
                'value': snapshot['comorbidities'],
                'severity': 'moderate'
            })
        
        if not concerns:
            concerns.append({
                'type': 'stable',
                'confidence': 0.8,
                'value': None,
                'severity': 'stable'
            })
            print(f"   ✓ Patient appears stable [Confidence: 0.80]")
        
        # Calculate overall confidence
        if concerns:
            avg_confidence = sum([c['confidence'] for c in concerns]) / len(concerns)
        else:
            avg_confidence = 0.8
        
        situation = {
            'concerns': concerns,
            'severity': severity,
            'overall_confidence': round(avg_confidence, 2),
            'vitals': vitals,
            'labs': labs,
            'age': snapshot['age'],
            'comorbidities': snapshot['comorbidities']
        }
        
        print(f"   Overall severity: {severity.upper()} (Confidence: {avg_confidence:.2f})")
        
        return situation
    
    def _formulate_goals(self, situation: Dict) -> List[str]:
        """Formulate hierarchical clinical goals - LLM-first with rule fallback"""
        
        print("\n🎯 GOAL FORMULATION")
        
        # Try LLM goal formulation first
        if is_llm_enabled("goals") and self.llm_service.available:
            print("   🤖 Using LLM for goal formulation...")
            success, llm_goals = self.llm_service.formulate_goals(situation)
            
            if success and llm_goals:
                print(f"   ✓ LLM generated {len(llm_goals)} goals")
                self.llm_usage_tracking['goals'] = True
                for i, goal in enumerate(llm_goals, 1):
                    print(f"   {i}. {goal}")
                return llm_goals
            else:
                print("   ⚠️  LLM goal formulation failed, falling back to rules...")
        
        # Fallback to rule-based goals
        print("   📐 Using rule-based goal formulation...")
        return self._formulate_goals_rules(situation)
    
    def _formulate_goals_rules(self, situation: Dict) -> List[str]:
        """Rule-based fallback for goal formulation"""
        goals = []
        concerns = situation['concerns']
        
        # Extract concern types
        concern_types = []
        for concern in concerns:
            if isinstance(concern, dict):
                concern_types.append(concern['type'])
            else:
                concern_types.append(concern)
        
        if 'hypertension' in concern_types:
            goals.append("Lower BP to < 140/90 over 24 hours")
        
        if 'renal_dysfunction' in concern_types:
            goals.append("Protect kidney function - avoid nephrotoxins")
            goals.append("Monitor renal trend closely")
        
        if 'tachycardia' in concern_types:
            goals.append("Control heart rate to < 100 bpm")
        
        if 'hypoxemia' in concern_types:
            goals.append("Improve oxygenation to SpO2 > 94%")
        
        # Always monitor
        goals.append("Continuous monitoring and prevent deterioration")
        
        for i, goal in enumerate(goals, 1):
            print(f"   {i}. {goal}")
        
        return goals
    
    def _create_plan(self, situation: Dict, goals: List[str]) -> List[Dict]:
        """Create multi-step treatment plan - LLM-first with rule fallback"""
        
        print("\n📝 TREATMENT PLANNING")
        
        # Try LLM planning first
        if is_llm_enabled("planning") and self.llm_service.available:
            print("   Using LLM for treatment planning...")
            available_tools = list(self.tools.keys())
            success, llm_result = self.llm_service.create_treatment_plan(situation, goals, available_tools)
            
            if success and llm_result and llm_result.get('plan'):
                print(f"   ✓ LLM generated plan with {len(llm_result['plan'])} steps")
                if llm_result.get('reasoning'):
                    print(f"   Reasoning: {llm_result['reasoning'][:150]}...")
                
                # Format plan to match expected structure
                formatted_plan = []
                for step in llm_result['plan']:
                    # Map tool names to our tool keys
                    tool_name = step.get('tool', '')
                    # Try direct mapping first
                    tool_key = tool_name if tool_name in self.tools else None
                    
                    # If not found, try mapping from tool registry
                    if not tool_key:
                        # Check if it's a function name that maps to a tool
                        from tool_registry import TOOL_MAPPING
                        for func_name, mapping in TOOL_MAPPING.items():
                            if func_name == tool_name or tool_name in func_name:
                                tool_key = mapping['tool_key']
                                break
                    
                    if not tool_key:
                        print(f"   ⚠️  Unknown tool '{tool_name}', skipping step")
                        continue
                    
                    formatted_step = {
                        'step': step.get('step', len(formatted_plan) + 1),
                        'tool': tool_key,
                        'action': step.get('action', ''),
                        'params': step.get('params', {}),
                        'description': step.get('description', ''),
                        'reasoning': step.get('reasoning', ''),
                        'confidence': step.get('confidence', 0.5)
                    }
                    
                    # Validate tool call
                    is_valid, error_msg = validate_tool_call(tool_name, formatted_step['params'])
                    if not is_valid:
                        print(f"   ⚠️  Invalid tool call: {error_msg}")
                        continue
                    
                    formatted_plan.append(formatted_step)
                
                if formatted_plan:
                    self.llm_usage_tracking['planning'] = True
                    for step in formatted_plan:
                        conf_str = f" [Confidence: {step.get('confidence', 'N/A')}]"
                        print(f"   Step {step['step']}: {step['description']}{conf_str}")
                        print(f"             Reasoning: {step['reasoning']}")
                    return formatted_plan
                else:
                    print("   ⚠️  No valid steps in LLM plan, falling back to rules...")
            else:
                print("  ")

        return self._create_plan_rules(situation, goals)
    
    def _create_plan_rules(self, situation: Dict, goals: List[str]) -> List[Dict]:
        """Rule-based fallback for treatment planning"""
        plan = []
        
        # Extract concern types
        concern_types = []
        for concern in situation['concerns']:
            if isinstance(concern, dict):
                concern_types.append(concern['type'])
            else:
                concern_types.append(concern)
        
        # 1. If renal concerns, check lab trends first
        renal_concern = next((c for c in situation['concerns'] if isinstance(c, dict) and c['type'] == 'renal_dysfunction'), None)
        if renal_concern and renal_concern.get('confidence', 0) > 0.6:
            plan.append({
                'step': len(plan) + 1,
                'tool': 'labs',
                'action': 'get_trend',
                'params': {
                    'subject_id': self.patient_context['subject_id'],
                    'lab_name': 'Creatinine'
                },
                'description': 'Check creatinine trend',
                'reasoning': f'Renal dysfunction detected with {renal_concern.get("confidence", 0):.2f} confidence. Need to assess if kidney function is worsening before medication decisions.',
                'confidence': renal_concern.get('confidence', 0.5)
            })
        
        # 2. Calculate risk score
        plan.append({
            'step': len(plan) + 1,
            'tool': 'risk',
            'action': 'calculate_apache_ii',
            'params': {
                'vitals': situation['vitals'],
                'labs': situation['labs'],
                'age': situation['age']
            },
            'description': 'Calculate APACHE-II mortality risk',
            'reasoning': 'Objective risk stratification guides treatment aggressiveness',
            'confidence': 0.9
        })
        
        # 3. Search safe medications
        hypertension_concern = next((c for c in situation['concerns'] if isinstance(c, dict) and c['type'] == 'hypertension'), None)
        if hypertension_concern:
            plan.append({
                'step': len(plan) + 1,
                'tool': 'medications',
                'action': 'search_medications',
                'params': {
                    'indication': 'hypertension',
                    'contraindications': situation['comorbidities'],
                    'renal_dysfunction': 'renal_dysfunction' in concern_types
                },
                'description': 'Find renal-safe BP medications',
                'reasoning': f'Hypertension detected with {hypertension_concern.get("confidence", 0):.2f} confidence. Must avoid medications that worsen kidney function if renal dysfunction present.',
                'confidence': hypertension_concern.get('confidence', 0.5)
            })
        
        # 4. Escalate if urgent
        if situation['severity'] in ['urgent', 'critical']:
            specialty = 'nephrology' if 'renal_dysfunction' in concern_types else 'critical_care'
            concern_summary = ", ".join([
                f"{c['type']}" if isinstance(c, dict) else c 
                for c in situation['concerns']
            ])
            
            plan.append({
                'step': len(plan) + 1,
                'tool': 'consult',
                'action': 'request_consult',
                'params': {
                    'specialty': specialty,
                    'patient_summary': f"Patient with {concern_summary}",
                    'question': f"Management recommendations for {situation['severity']} case?",
                    'urgency': 'urgent'
                },
                'description': f'Request urgent {specialty} consultation',
                'reasoning': f'{situation["severity"].capitalize()} severity (confidence: {situation.get("overall_confidence", 0):.2f}) requires specialist input',
                'confidence': situation.get('overall_confidence', 0.8)
            })
        
        # Add fairness documentation step if flagged
        if (self.enhanced_state is not None and self.enhanced_state.fairness_flag):
            plan.append({
                'step': len(plan) + 1,
                'tool': 'consult',
                'action': 'request_consult',
                'params': {
                    'specialty': 'ethics',
                    'patient_summary': 'ML fairness flag triggered for this patient',
                    'question': 'Review treatment plan for demographic equity',
                    'urgency': 'routine'
                },
                'description': 'Fairness review: ML bias flag triggered',
                'reasoning': f'Demographic parity diff exceeded threshold. Flagged for equity review.',
                'confidence': 0.9
            })

        for step in plan:
            conf_str = f" [Confidence: {step.get('confidence', 'N/A')}]"
            print(f"   Step {step['step']}: {step['description']}{conf_str}")
            print(f"             Reasoning: {step['reasoning']}")

        return plan

    def _execute_plan(self, plan: List[Dict]) -> Dict:
        """Execute the plan using tools - supports both static and dynamic execution"""
        
        print("\n⚙️ EXECUTING PLAN")
        print("="*80)
        
        # Use dynamic execution if enabled
        if self.use_dynamic_execution and self.llm_service.available:
            return self._execute_plan_dynamic(plan)
        else:
            return self._execute_plan_static(plan)
    
    def _execute_plan_static(self, plan: List[Dict]) -> Dict:
        """Static plan execution - execute all steps in order"""
        results = {}
        
        for step in plan:
            print(f"\n--- Step {step['step']}: {step['description']} ---")
            
            tool = self.tools.get(step['tool'])
            if not tool:
                print(f"   ⚠ Tool {step['tool']} not found")
                continue
            
            action = step['action']
            params = step.get('params', {})
            
            # Call the tool
            if hasattr(tool, action):
                result = getattr(tool, action)(**params)
                results[f"step_{step['step']}"] = {
                    'description': step['description'],
                    'result': result
                }
                self.executed_steps.append({**step, 'result': result})
            else:
                print(f"   ⚠ Tool {step['tool']} doesn't have action {action}")
        
        return results
    
    def _execute_plan_dynamic(self, plan: List[Dict]) -> Dict:
        """Dynamic plan execution - LLM decides next action based on results"""
        print("   🤖 Using dynamic LLM-driven execution...")
        
        results = {}
        executed_steps = []
        max_steps = self.config.get("max_tool_executions", 10)
        available_tools = list(self.tools.keys())
        
        # Execute initial plan steps first
        for step in plan[:2]:  # Execute first 2 steps to gather context
            print(f"\n--- Step {step['step']}: {step['description']} ---")
            
            tool = self.tools.get(step['tool'])
            if not tool:
                continue
            
            action = step['action']
            params = step.get('params', {})
            
            if hasattr(tool, action):
                result = getattr(tool, action)(**params)
                executed_steps.append({
                    'description': step['description'],
                    'result': result
                })
                results[f"step_{step['step']}"] = {
                    'description': step['description'],
                    'result': result
                }
                self.executed_steps.append({**step, 'result': result})
        
        # Now let LLM decide next actions dynamically
        step_count = len(executed_steps)
        while step_count < max_steps:
            # Build context for LLM
            context = {
                'executed_steps': executed_steps,
                'patient_context': self.patient_context
            }
            
            print(f"\n--- LLM deciding next action (step {step_count + 1}) ---")
            success, next_action = self.llm_service.select_next_tool(
                context, executed_steps, available_tools
            )
            
            if not success or not next_action:
                print("   ✓ LLM determined plan is complete")
                break
            
            # Execute the tool call
            tool_name = next_action.get('tool')
            action_name = next_action.get('action_name')
            params = next_action.get('params', {})
            
            # Map tool name to tool instance
            # First try direct tool key mapping
            tool_instance = self.tools.get(tool_name)
            method_name = action_name
            
            # If not found, try function name mapping
            if not tool_instance:
                tool_instance, method_name = get_tool_by_name(tool_name, self.tools)
            
            # If still not found, try to find by action name
            if not tool_instance:
                # Search through tools to find one with matching action
                for tool_key, tool_obj in self.tools.items():
                    if hasattr(tool_obj, action_name):
                        tool_instance = tool_obj
                        method_name = action_name
                        break
            
            if not tool_instance or not method_name:
                print(f"   ⚠️  Could not find tool: {tool_name} with action: {action_name}")
                break

            # Validate that the method exists on the tool
            if not hasattr(tool_instance, method_name):
                print(f"   ⚠️  Invalid action '{method_name}' for tool '{tool_name}'")
                print(f"      Available actions: {[m for m in dir(tool_instance) if not m.startswith('_') and callable(getattr(tool_instance, m))]}")
                break

            print(f"   → Executing: {next_action.get('description', 'Unknown action')}")

            try:
                result = getattr(tool_instance, method_name)(**params)
                executed_steps.append({
                    'description': next_action.get('description', ''),
                    'result': result
                })
                results[f"dynamic_step_{step_count + 1}"] = {
                    'description': next_action.get('description', ''),
                    'result': result
                }
                self.executed_steps.append({
                    'step': f'dynamic_{step_count + 1}',
                    'tool': tool_name,
                    'action': action_name,
                    'description': next_action.get('description', ''),
                    'result': result
                })
                step_count += 1
            except Exception as e:
                print(f"   ⚠️  Tool execution failed: {e}")
                break
        
        if step_count >= max_steps:
            print(f"   ⚠️  Reached maximum steps ({max_steps}), stopping execution")
        
        return results

    def _requires_replanning(self, execution_results: Dict, situation: Dict) -> bool:
        """Decide if situation requires replanning"""
        
        # Check if creatinine trend shows rapid worsening
        for step_key, step_data in execution_results.items():
            result = step_data.get('result', {})
            
            if isinstance(result, dict) and 'trend' in result:
                if result['trend'] == 'rapidly increasing' and 'Creatinine' in str(step_data):
                    print(f"\n⚠️  Creatinine rapidly increasing - replanning needed")
                    return True
        
        return False

    def _replan(self, execution_results: Dict, original_goals: List[str]) -> List[Dict]:
        """Create revised plan based on new information"""
        
        print("\n🔄 CREATING REVISED PLAN")
        
        new_plan = []
        
        # More conservative approach
        new_plan.append({
            'step': 'REPLAN-1',
            'tool': 'consult',
            'action': 'request_consult',
            'params': {
                'specialty': 'nephrology',
                'patient_summary': 'Rapidly worsening AKI despite initial management',
                'question': 'Is urgent dialysis indicated? Alternative BP strategies?',
                'urgency': 'stat'
            },
            'description': 'STAT nephrology consultation',
            'reasoning': 'Rapid kidney function deterioration requires immediate expert guidance'
        })
        
        return new_plan
    
    def _explain_reasoning(self, situation: Dict, plan: List[Dict], execution_results: Dict) -> str:
        """Generate human-readable explanation - LLM-first with fallback"""

        # Build ML context for LLM prompt if available
        ml_context = ""
        if self.enhanced_state is not None:
            ml_context = self.enhanced_state.to_agent_context()

        # Try LLM reasoning first
        if is_llm_enabled("reasoning") and self.llm_service.available:
            print("\nGenerating LLM reasoning...")
            # Inject ML context into situation for LLM
            augmented_situation = dict(situation)
            if ml_context:
                augmented_situation['ml_pipeline_context'] = ml_context
            success, llm_reasoning = self.llm_service.generate_reasoning(
                augmented_situation, plan, execution_results
            )

            if success and llm_reasoning:
                self.llm_usage_tracking['reasoning'] = True
                return llm_reasoning
            else:
                print("   LLM reasoning failed, using template...")

        # Fallback to template-based reasoning
        return self._explain_reasoning_template(situation, plan, execution_results)
    
    def _explain_reasoning_template(self, situation: Dict, plan: List[Dict], execution_results: Dict) -> str:
        """Template-based fallback for reasoning explanation"""
        explanation = []
        explanation.append("\n" + "="*80)
        explanation.append("AGENT REASONING SUMMARY")
        explanation.append("="*80)
        
        # Situation assessment
        explanation.append(f"\n1. SITUATION ASSESSMENT:")
        
        concern_strs = []
        for c in situation['concerns']:
            if isinstance(c, dict):
                concern_strs.append(f"{c['type']} (confidence: {c.get('confidence', 'N/A')})")
            else:
                concern_strs.append(str(c))
        
        explanation.append(f"   - Identified concerns: {', '.join(concern_strs)}")
        explanation.append(f"   - Overall severity: {situation['severity'].upper()}")
        
        if 'overall_confidence' in situation:
            explanation.append(f"   - Overall confidence: {situation['overall_confidence']:.2f}")
        
        # Planning rationale
        explanation.append(f"\n2. TREATMENT PLAN:")
        explanation.append(f"   - Created {len(plan)}-step plan based on clinical priorities")
        for step in plan:
            explanation.append(f"   - Step {step['step']}: {step['description']}")
        
        # Execution summary
        explanation.append(f"\n3. EXECUTION RESULTS:")
        for step_key, step_data in execution_results.items():
            explanation.append(f"   - {step_data['description']}: Completed")
        
        # ML Pipeline context
        if self.enhanced_state is not None and self.enhanced_state.mortality_probability is not None:
            explanation.append(f"\n4. ML PIPELINE ASSESSMENT:")
            explanation.append(f"   - {self.enhanced_state.to_agent_context()}")

        # Adaptive behavior
        step_num = 5 if self.enhanced_state else 4
        if len([s for s in self.executed_steps if 'REPLAN' in str(s)]) > 0:
            explanation.append(f"\n{step_num}. ADAPTIVE REPLANNING:")
            explanation.append(f"   - Agent detected worsening condition and revised plan")
            explanation.append(f"   - Escalated care appropriately")

        explanation.append("\n" + "="*80)

        return "\n".join(explanation)