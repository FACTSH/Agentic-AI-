# Agentic ICU Decision Support System

**⚠️ EDUCATIONAL PROTOTYPE - NOT FOR CLINICAL USE**

This is a college-level research project demonstrating agentic AI concepts applied to ICU patient management. It showcases autonomous planning, tool use, adaptive replanning, uncertainty quantification, and LLM integration.

## Project Overview

An autonomous agent system that:
1. **Assesses** patient clinical situations with confidence scores
2. **Formulates** hierarchical clinical goals
3. **Creates** multi-step treatment plans
4. **Executes** using specialized clinical tools
5. **Replans** adaptively based on new information
6. **Evaluates** performance against actual outcomes

## Key Features

### 1. Uncertainty Quantification
- Every assessment includes a confidence score (0-1)
- Decisions weighted by confidence levels
- Transparent about uncertainty in clinical judgments

### 2. LLM Integration (Optional)
- Can use Ollama for intelligent planning
- Falls back to rule-based planning if LLM unavailable
- Demonstrates hybrid AI approach

### 3. Comprehensive Evaluation
- AUROC for mortality prediction
- Sensitivity, specificity, accuracy metrics
- Visual performance dashboards
- Mortality stratification by risk category

### 4. Clinical Tools
- **Lab Ordering**: Request tests and analyze trends
- **Medication Search**: Find safe drugs considering contraindications
- **Guideline Lookup**: Access evidence-based protocols
- **Risk Calculation**: APACHE-II and other scores
- **Specialist Consult**: Request expert input

## Installation

```bash
# Clone repository
cd /path/to/project

# Install dependencies
pip install -r requirements.txt

# Download MIMIC-III Demo dataset
# Visit: https://physionet.org/content/mimiciii-demo/1.4/
# Extract to: mimic-iii-demo/

# (Optional) Set up Gemini API for LLM features
# 1. Get free API key: https://aistudio.google.com/app/apikey
# 2. Set environment variable: export GEMINI_API_KEY='your-key'
```

## Usage

### Quick Start - Original Demo
```bash
python demo.py
```

### Enhanced Demo - With All New Features
```bash
python demo_enhanced.py
```

This will demonstrate:
1. Single patient assessment with confidence scores
2. Rule-based planning
3. Gemini-enhanced planning (if API key set)
4. Optional full evaluation

### Run Evaluation Only
```bash
python evaluation.py
```

Generates:
- Performance metrics printed to console
- `evaluation_results.png` with visualizations

### Use Gemini Planning Separately
```python
from llm_planner_gemini import enhance_agent_with_gemini

agent = AgenticICUAgent(...)
agent = enhance_agent_with_gemini(agent, model='gemini-1.5-flash')
```

## Project Structure

```
.
├── agentic_agent.py       # Main agent with planning & replanning
├── clinical_tools.py      # Lab, medication, guideline, risk, consult tools
├── config.py              # Configuration for LLM and safety settings
├── data_loader.py         # MIMIC-III data loader
├── evaluation.py          # Evaluation framework with metrics
├── llm_planner_gemini.py  # Gemini API integration for planning
├── llm_service.py         # Centralized LLM service
├── tool_registry.py       # Tool schemas for function calling
├── demo.py                # Original demo
├── demo_enhanced.py       # Enhanced demo showcasing all features
├── requirements.txt       # Dependencies
├── QUICK_START.md         # Quick setup guide
└── README.md              # This file
```

## Key Improvements (v2.0)

### 1. Confidence Scores
Every assessment now includes confidence:
```python
{
    'type': 'hypertension',
    'confidence': 0.87,
    'value': 165,
    'severity': 'moderate'
}
```

### 2. Gemini-Based Planning
Agent can use Gemini API for intelligent planning:
```python
# Automatically tries Gemini, falls back to rules
agent = enhance_agent_with_gemini(agent)
```

### 3. Comprehensive Evaluation
```python
from evaluation import AgentEvaluator

evaluator = AgentEvaluator(data_loader, agent)
results = evaluator.evaluate_on_dataset(n_patients=50)
evaluator.plot_results(results)  # Generates visualization
```

## Evaluation Metrics

The system is evaluated on:

- **AUROC**: Area under ROC curve for mortality prediction
- **Sensitivity**: True positive rate
- **Specificity**: True negative rate  
- **PPV**: Positive predictive value
- **NPV**: Negative predictive value
- **Accuracy**: Overall correctness
- **Calibration**: Mortality rates by predicted risk category

## Known Limitations

### Clinical Limitations
- Hard-coded clinical rules (not learned from data)
- Simplified assessments (real ICU decisions are far more complex)
- Missing critical factors (volume status, hemodynamics, etc.)
- Limited medication database
- Incomplete APACHE-II calculation
- No validation against actual physician decisions

### Technical Limitations
- Small dataset (MIMIC-III demo has ~100 patients)
- Old data (2001-2012)
- No temporal reasoning across multiple timepoints
- Single patient at a time (no triage)
- Mock tool implementations (don't actually order labs/meds)

### Safety Considerations
- **NOT validated for clinical use**
- **NOT FDA cleared**
- **NO IRB approval**
- Uses default values when data missing (dangerous in real settings)
- No human-in-the-loop mechanism
- No audit trail for accountability

## Use Cases

### ✅ Appropriate Use
- Educational demonstrations
- Studying agentic AI architectures
- Research on clinical decision support
- Learning about uncertainty quantification
- Exploring LLM integration patterns

### ❌ Inappropriate Use
- Any real clinical decisions
- Production healthcare systems
- Automated patient management
- Unsupervised operation

## Future Enhancements

Potential improvements for academic extension:

1. **Multi-patient triage** - Prioritize across ICU
2. **Temporal reasoning** - Track changes over hours/days
3. **Ablation studies** - Compare components
4. **More risk scores** - SOFA, qSOFA, etc.
5. **Drug interactions** - Check medication compatibility
6. **Expanded guidelines** - More clinical protocols
7. **Better replanning** - More sophisticated triggers
8. **Human-in-loop UI** - Physician approval workflow
9. **Comparison baselines** - vs. simple rules, random
10. **Error analysis** - Categorize failure modes

## Technical Details

### Dependencies
- Python 3.8+
- pandas, numpy (data handling)
- scikit-learn (metrics)
- matplotlib (visualization)
- google-generativeai (optional, for LLM features)

### Data Source
MIMIC-III Clinical Database Demo
- Source: PhysioNet
- License: PhysioNet Credentialed Health Data License
- Citation required for academic use

## Citation

If using this project for academic work, please cite:

```
MIMIC-III Clinical Database:
Johnson, A., Pollard, T., & Mark, R. (2016). 
MIMIC-III Clinical Database (version 1.4). PhysioNet.
https://doi.org/10.13026/C2XW26
```

## License

This project is for educational purposes only.

## Contact

For questions about this project, please contact your course instructor.

---

**Disclaimer**: This system is a research prototype created for educational purposes. It has not been validated for clinical use and must not be used for actual patient care decisions. Always consult qualified healthcare professionals for medical advice.
