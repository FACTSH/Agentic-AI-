"""
Enhanced Demo: Showcasing all three improvements
1. Evaluation metrics
2. Uncertainty quantification (confidence scores)
3. LLM integration (optional)
"""

from data_loader import MIMICDataLoader
from clinical_tools import LabOrderingTool, MedicationTool, GuidelineTool, RiskCalculatorTool, ConsultTool
from agentic_agent import AgenticICUAgent
from llm_planner_gemini import enhance_agent_with_gemini
from llm_service import LLMService
from config import get_config

def demo_single_patient_with_confidence():
    """Demo showing confidence scores on a single patient"""
    
    print("\n" + "="*80)
    print("DEMO 1: SINGLE PATIENT WITH CONFIDENCE SCORES")
    print("="*80)
    
    # 1. Load data
    print("\n📂 Loading MIMIC-III data...")
    data_loader = MIMICDataLoader(data_path='mimic-iii-demo/')
    data_loader.load_all_tables()
    
    # 2. Initialize tools
    print("\n🔧 Initializing clinical tools...")
    lab_tool = LabOrderingTool(data_loader)
    med_tool = MedicationTool()
    guideline_tool = GuidelineTool()
    risk_tool = RiskCalculatorTool()
    consult_tool = ConsultTool()
    
    # 3. Create agent
    print("\n🤖 Initializing agent...")
    agent = AgenticICUAgent(
        lab_tool=lab_tool,
        med_tool=med_tool,
        guideline_tool=guideline_tool,
        risk_tool=risk_tool,
        consult_tool=consult_tool
    )
    
    # 4. Select patient
    subject_id = data_loader.admissions.iloc[0]['SUBJECT_ID']
    hadm_id = data_loader.admissions.iloc[0]['HADM_ID']
    
    print(f"\n Loading patient {subject_id}...")
    patient_snapshot = data_loader.get_patient_snapshot(subject_id, hadm_id)
    
    # 5. Run agent
    print("\n" + "="*80)
    print("RUNNING AGENT WITH CONFIDENCE TRACKING")
    print("="*80)
    
    result = agent.manage_patient(patient_snapshot)

    # Save to dashboard
    try:
        from dashboard.backend.store import save_run
        save_run(patient_snapshot, result)
    except Exception:
        pass

    # 6. Display confidence information
    print("\n" + "="*80)
    print("CONFIDENCE ANALYSIS")
    print("="*80)
    
    print(f"\nOverall Assessment Confidence: {result['situation'].get('overall_confidence', 'N/A')}")
    print(f"\nDetailed Concerns:")
    for concern in result['situation']['concerns']:
        if isinstance(concern, dict):
            print(f"  • {concern['type']:20s} - Confidence: {concern.get('confidence', 'N/A'):.2f} - Severity: {concern.get('severity', 'N/A')}")
    
    print(f"\nPlan Steps with Confidence:")
    for step in result['plan']:
        conf = step.get('confidence', 'N/A')
        conf_str = f"{conf:.2f}" if isinstance(conf, float) else conf
        print(f"  Step {step['step']}: {step['description']:40s} [Confidence: {conf_str}]")
    
    return result


def demo_with_llm(use_llm=False):
    """Demo showing LLM-enhanced planning"""
    
    print("\n" + "="*80)
    print(f"DEMO 2: {'GEMINI-ENHANCED' if use_llm else 'RULE-BASED'} PLANNING")
    print("="*80)
    
    # Setup
    data_loader = MIMICDataLoader(data_path='mimic-iii-demo/')
    data_loader.load_all_tables()
    
    agent = AgenticICUAgent(
        lab_tool=LabOrderingTool(data_loader),
        med_tool=MedicationTool(),
        guideline_tool=GuidelineTool(),
        risk_tool=RiskCalculatorTool(),
        consult_tool=ConsultTool()
    )
    
    # Enhance with Gemini if requested
    if use_llm:
        print("\n🤖 Enhancing agent with Gemini API...")
        agent = enhance_agent_with_gemini(agent, model='gemini-2.5-flash', use_llm=True)
        if not agent.use_llm:
            print("   ⚠️  Gemini not available, will use rule-based planning")
    
    # Run on patient
    subject_id = data_loader.admissions.iloc[0]['SUBJECT_ID']
    hadm_id = data_loader.admissions.iloc[0]['HADM_ID']
    patient_snapshot = data_loader.get_patient_snapshot(subject_id, hadm_id)
    
    result = agent.manage_patient(patient_snapshot)

    # Save to dashboard
    try:
        from dashboard.backend.store import save_run
        save_run(patient_snapshot, result)
    except Exception:
        pass

    print(result['reasoning'])
    
    return result


def demo_full_llm():
    """Demo showing full LLM-driven workflow with token tracking"""
    
    print("\n" + "="*80)
    print("DEMO : FULL  WORKFLOW")
    print("Handles: Assessment, Goals, Planning, Dynamic Tool Calling, Reasoning")
    print("="*80)
    
    # Setup
    data_loader = MIMICDataLoader(data_path='mimic-iii-demo/')
    data_loader.load_all_tables()
    
    # Initialize LLM service
    llm_service = LLMService()
    
    if not llm_service.available:
        print("\n LLM service not available. Please set GEMINI_API_KEY environment variable.")
        print("   Get free API key: https://aistudio.google.com/app/apikey")
        return None
    
    print(f"\n✓ LLM Service initialized (model: {llm_service.model_name})")
    
    # Create agent with LLM service
    agent = AgenticICUAgent(
        lab_tool=LabOrderingTool(data_loader),
        med_tool=MedicationTool(),
        guideline_tool=GuidelineTool(),
        risk_tool=RiskCalculatorTool(),
        consult_tool=ConsultTool(),
        llm_service=llm_service
    )
    
    # Get patient
    subject_id = data_loader.admissions.iloc[0]['SUBJECT_ID']
    hadm_id = data_loader.admissions.iloc[0]['HADM_ID']
    patient_snapshot = data_loader.get_patient_snapshot(subject_id, hadm_id)
    
    print(f"\n Patient ID: {subject_id}")
    print(f"   Age: {patient_snapshot.get('age', 'N/A')}")
    print(f"   Comorbidities: {', '.join(patient_snapshot.get('comorbidities', []))}")
    
    # Run agent
    print("\n" + "="*80)
    print("RUNNING FULL LLM-DRIVEN AGENT")
    print("="*80)
    
    result = agent.manage_patient(patient_snapshot)

    # Save to dashboard
    try:
        from dashboard.backend.store import save_run
        save_run(patient_snapshot, result)
    except Exception:
        pass

    # Display token usage
    token_usage = llm_service.get_token_usage()
    
    # Display results
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    
    print("\n" + result['reasoning'])
    
    return result


def demo_evaluation():
    """Demo showing evaluation metrics"""
    
    print("\n" + "="*80)
    print("DEMO 4: COMPREHENSIVE EVALUATION")
    print("="*80)
    
    from evaluation import run_evaluation
    
    results = run_evaluation()
    
    return results


def demo_unified_pipeline(data_dir=None, model_dir="models", patient_index=0):
    """Demo showcasing the full 4-pillar unified pipeline.

    Args:
        data_dir: Path to MIMIC dataset. If None, tries 10K then demo.
        model_dir: Path to trained model artifacts.
    """
    import os

    print("\n" + "="*80)
    print("DEMO 5: UNIFIED 4-PILLAR PIPELINE")
    print("Pipeline: Fine-Tuning -> Bias Mitigation -> Explainability -> Agentic AI")
    print("="*80)

    # Determine data directory
    if data_dir is None:
        for candidate in ["mimic-iii-10k", "mimic-iii-demo/"]:
            if os.path.exists(candidate):
                data_dir = candidate
                break
    if data_dir is None:
        print("No MIMIC data found. Please provide --data_dir")
        return None

    # Load pipeline components
    print(f"\nLoading pipeline from {model_dir}...")

    from pillar1_finetuning.feature_engineering import UnifiedFeatureExtractor
    from pillar2_bias.adversarial_debiasing import AdversarialDebiasedLSTM
    from pillar1_finetuning.calibration import ModelCalibrator
    from pillar1_finetuning.ensemble import MortalityEnsemble
    from pillar2_bias.bias_monitor import BiasMonitor
    from pillar3_explainability.shap_explainer import MortalitySHAPExplainer
    from pillar3_explainability.surrogate_rules import SurrogateRuleExplainer
    from pipeline.unified_pipeline import UnifiedMortalityPipeline
    from pipeline.safety_governor import SafetyGovernor

    # Feature extractor
    extractor = UnifiedFeatureExtractor()
    extractor.load_data(data_dir)
    preprocessor_path = os.path.join(model_dir, "preprocessor.pkl")
    if os.path.exists(preprocessor_path):
        extractor.load_preprocessor(preprocessor_path)
    else:
        print("No preprocessor found. Run scripts/train_all.py first.")
        return None

    # Load metadata
    import json
    metadata_path = os.path.join(model_dir, "metadata.json")
    if os.path.exists(metadata_path):
        with open(metadata_path) as f:
            metadata = json.load(f)
        n_features = metadata.get("n_features", 14)
        feature_names = metadata.get("feature_names", [])
    else:
        n_features = 14
        feature_names = []

    # Adversarial LSTM
    adv_model = AdversarialDebiasedLSTM(n_features=n_features)
    weights_path = os.path.join(model_dir, "adversarial_lstm.weights.h5")
    if os.path.exists(weights_path) or os.path.exists(weights_path + ".npy"):
        adv_model.load(weights_path)
        print("Adversarial LSTM loaded.")
    else:
        print("No trained model found. Run scripts/train_all.py first.")
        return None

    # Calibrator
    calibrator = ModelCalibrator()
    cal_path = os.path.join(model_dir, "tabular_calibrator.pkl")
    if os.path.exists(cal_path):
        calibrator.load(cal_path)

    # Ensemble (tabular only for now)
    ensemble = MortalityEnsemble(
        tabular_model=adv_model,
        tabular_calibrator=calibrator,
    )

    # Explainability
    shap_explainer = None
    shap_path = os.path.join(model_dir, "shap_explainer.pkl")
    if os.path.exists(shap_path):
        shap_explainer = MortalitySHAPExplainer()
        shap_explainer.load(shap_path, model_predict_fn=adv_model.predict_mortality)

    surrogate = None
    surr_path = os.path.join(model_dir, "surrogate_tree.pkl")
    if os.path.exists(surr_path):
        surrogate = SurrogateRuleExplainer()
        surrogate.load(surr_path)

    # Build pipeline
    pipeline = UnifiedMortalityPipeline(
        feature_extractor=extractor,
        ensemble=ensemble,
        bias_monitor=BiasMonitor(),
        shap_explainer=shap_explainer,
        surrogate_explainer=surrogate,
    )
    safety_governor = SafetyGovernor()

    print(f"Pipeline ready: {pipeline.ready}")

    # Load MIMIC demo data for the agent's clinical tools
    demo_loader = MIMICDataLoader(data_path='mimic-iii-demo/')
    try:
        demo_loader.load_all_tables()
    except Exception:
        # If demo data not available, use 10K data path
        print("Demo data not found, agent clinical tools may have limited data.")
        demo_loader = None

    # Create agent with pipeline
    if demo_loader:
        agent = AgenticICUAgent(
            lab_tool=LabOrderingTool(demo_loader),
            med_tool=MedicationTool(),
            guideline_tool=GuidelineTool(),
            risk_tool=RiskCalculatorTool(),
            consult_tool=ConsultTool(),
            pipeline=pipeline,
            safety_governor=safety_governor,
        )
    else:
        print("Cannot initialize agent without data loader.")
        return None

    # Pick a patient
    if patient_index >= len(extractor.admissions):
        print(f"Patient index {patient_index} out of range (max {len(extractor.admissions) - 1})")
        return None
    subject_id = extractor.admissions.iloc[patient_index]["SUBJECT_ID"]
    hadm_id = extractor.admissions.iloc[patient_index]["HADM_ID"]

    print(f"\nPatient: {subject_id}, Admission: {hadm_id}")

    # Build unified snapshot
    snapshot = demo_loader.get_unified_snapshot(subject_id, hadm_id, extractor) if demo_loader else {}
    if not snapshot:
        # Fallback: build from 10K data
        snapshot = {
            'subject_id': int(subject_id),
            'hadm_id': int(hadm_id),
            'age': 65,
            'gender': 'M',
            'admission_type': 'EMERGENCY',
            'insurance': 'Medicare',
            'vitals': {'HR': 88, 'BP_systolic': 140, 'BP_diastolic': 85,
                       'SpO2': 95, 'Temperature': 98.6, 'Respiratory_Rate': 18,
                       'MAP': 103},
            'labs': {},
            'comorbidities': ['None'],
            'hospital_expire_flag': 0,
        }
        # Add tabular features
        snapshot['tabular_features'] = extractor.extract_tabular_features(subject_id, hadm_id)

    # Run agent with full pipeline
    print("\n" + "="*80)
    print("RUNNING AGENT WITH 4-PILLAR PIPELINE")
    print("="*80)

    result = agent.manage_patient(snapshot)

    # Save to dashboard
    try:
        from dashboard.backend.store import save_run
        save_run(snapshot, result)
    except Exception:
        pass

    # Display 4-pillar results
    print("\n" + "="*80)
    print("4-PILLAR RESULTS SUMMARY")
    print("="*80)

    if 'mortality_probability' in result and result['mortality_probability'] is not None:
        print(f"\n[Pillar 1] ML Mortality Probability: {result['mortality_probability']:.1%}")
        print(f"           Risk Category: {result.get('risk_category', 'N/A')}")

    if 'fairness_flag' in result:
        flag = "YES - Review needed" if result['fairness_flag'] else "No"
        print(f"\n[Pillar 2] Fairness Flag: {flag}")

    if 'shap_top_k' in result and result.get('shap_top_k'):
        print(f"\n[Pillar 3] Top Risk Factors (SHAP):")
        for name, val, direction in result['shap_top_k'][:5]:
            print(f"           {name}: {val:+.4f} ({direction})")

    if 'counterfactual' in result and result.get('counterfactual', {}).get('counterfactual_found'):
        print(f"           Counterfactual: {result['counterfactual'].get('narrative', '')}")

    print(f"\n[Pillar 4] Agent Actions: {len(result.get('plan', []))} steps executed")
    print(f"           Replanned: {result.get('replanned', False)}")

    # Safety governor review
    if safety_governor and agent.enhanced_state:
        review = safety_governor.review_plan(result.get('plan', []), agent.enhanced_state)
        if review['warnings']:
            print(f"\n[Safety Governor] Warnings:")
            for w in review['warnings']:
                print(f"  - {w}")

    print("\n" + result.get('reasoning', ''))

    return result


def main():
    """Run all demos"""
    import sys

    print("\n" + "="*80)
    print("ENHANCED AGENTIC ICU SYSTEM - COMPREHENSIVE DEMO")
    print("Showcasing: 4-Pillar Pipeline, Confidence Scores, LLM Integration")
    print("="*80)

    # Parse arguments
    args = sys.argv[1:]
    run_pipeline = '--pipeline' in args or '--all' in args
    run_llm = '--llm' in args or '--all' in args
    run_confidence = '--confidence' in args or '--all' in args

    # Default: run pipeline demo if no flags given
    if not any([run_pipeline, run_llm, run_confidence]):
        run_pipeline = True

    if run_confidence:
        print("\n\n")
        demo_single_patient_with_confidence()

    if run_llm:
        print("\n\n")
        try:
            import google.generativeai as genai
            import os

            if os.getenv('GEMINI_API_KEY'):
                print("Gemini API key detected! Running full LLM-driven workflow...")
                demo_full_llm()
            else:
                print("GEMINI_API_KEY not set. Skipping full LLM demo.")
                print("   To enable: export GEMINI_API_KEY='your-api-key'")
                demo_with_llm(use_llm=True)
        except ImportError:
            print("google-generativeai not installed. Skipping LLM demo.")

    # Parse patient index: any bare number in args (e.g. "python demo_enhanced.py --pipeline 5")
    patient_index = 0
    for a in args:
        if a.isdigit():
            patient_index = int(a)
            break

    if run_pipeline:
        print("\n\n")
        demo_unified_pipeline(patient_index=patient_index)


if __name__ == "__main__":
    main()
