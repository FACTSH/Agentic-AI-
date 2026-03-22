from data_loader import MIMICDataLoader
from clinical_tools import LabOrderingTool, MedicationTool, GuidelineTool, RiskCalculatorTool, ConsultTool
from agentic_agent import AgenticICUAgent

def main():
    """Complete demo of agentic ICU system"""
    
    print("="*80)
    print("AGENTIC ICU DECISION SUPPORT SYSTEM - DEMO")
    print("="*80)
    
    # 1. Load MIMIC-III data
    print("\n📂 LOADING DATA...")
    data_loader = MIMICDataLoader(data_path='mimic-iii-demo/')
    data_loader.load_all_tables()
    
    # 2. Initialize tools
    print("\n🔧 INITIALIZING CLINICAL TOOLS...")
    lab_tool = LabOrderingTool(data_loader)
    med_tool = MedicationTool()
    guideline_tool = GuidelineTool()
    risk_tool = RiskCalculatorTool()
    consult_tool = ConsultTool()
    print("   ✓ All tools ready")
    
    # 3. Create agent
    print("\n🤖 INITIALIZING AGENTIC AGENT...")
    agent = AgenticICUAgent(
        lab_tool=lab_tool,
        med_tool=med_tool,
        guideline_tool=guideline_tool,
        risk_tool=risk_tool,
        consult_tool=consult_tool
    )
    print("   ✓ Agent ready")
    
    # 4. Select a patient (you can change these IDs)
    subject_id = data_loader.admissions.iloc[0]['SUBJECT_ID']
    hadm_id = data_loader.admissions.iloc[0]['HADM_ID']
    
    # 5. Get patient snapshot
    print(f"\n LOADING PATIENT {subject_id}...")
    patient_snapshot = data_loader.get_patient_snapshot(subject_id, hadm_id)
    
    print(f"\nPatient Demographics:")
    print(f"   Age: {patient_snapshot['age']} years")
    print(f"   Gender: {patient_snapshot['gender']}")
    print(f"   Insurance: {patient_snapshot['insurance']}")
    
    # 6. Run the agentic system
    print("\n" + "="*80)
    print("STARTING AUTONOMOUS PATIENT MANAGEMENT")
    print("="*80)
    
    result = agent.manage_patient(patient_snapshot)
    
    # 7. Display final results
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80)
    print(result['reasoning'])
    
    print("\n" + "="*80)
    print("DEMONSTRATION COMPLETE")
    print("="*80)
    
    return result

if __name__ == "__main__":
    result = main()