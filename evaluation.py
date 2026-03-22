# evaluation.py
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_curve, confusion_matrix
import matplotlib.pyplot as plt
from typing import List, Dict
from data_loader import MIMICDataLoader
from agentic_agent import AgenticICUAgent
from clinical_tools import *

class AgentEvaluator:
    """Evaluate agent performance against actual outcomes"""
    
    def __init__(self, data_loader: MIMICDataLoader, agent: AgenticICUAgent):
        self.data_loader = data_loader
        self.agent = agent
        self.results = []
    
    def evaluate_on_dataset(self, n_patients: int = 50) -> Dict:
        """Run agent on multiple patients and collect results"""
        
        print(f"\n{'='*80}")
        print(f"EVALUATING AGENT ON {n_patients} PATIENTS")
        print(f"{'='*80}\n")
        
        predictions = []
        actual_outcomes = []
        
        for idx in range(min(n_patients, len(self.data_loader.admissions))):
            admission = self.data_loader.admissions.iloc[idx]
            subject_id = admission['SUBJECT_ID']
            hadm_id = admission['HADM_ID']
            
            try:
                # Get patient data
                snapshot = self.data_loader.get_patient_snapshot(subject_id, hadm_id)
                
                # Run agent (suppress verbose output)
                print(f"Processing patient {idx+1}/{min(n_patients, len(self.data_loader.admissions))} (ID: {subject_id})...", end=" ")
                
                result = self.agent.manage_patient(snapshot)
                
                # Extract risk prediction
                risk_result = result['execution_results'].get('step_2', {}).get('result', {})
                predicted_risk = risk_result.get('risk_category', 'unknown')
                apache_score = risk_result.get('score', 0)
                
                # Get actual outcome
                actual_outcome = snapshot['hospital_expire_flag']
                
                pred_entry = {
                    'subject_id': subject_id,
                    'apache_score': apache_score,
                    'predicted_risk': predicted_risk,
                    'actual_mortality': actual_outcome,
                    'severity': result['situation']['severity'],
                    'overall_confidence': result['situation'].get('overall_confidence', 0.5),
                    'num_concerns': len(result['situation']['concerns']),
                    'ml_mortality_prob': result.get('mortality_probability'),
                    'ml_risk_category': result.get('risk_category'),
                    'fairness_flag': result.get('fairness_flag', False),
                    'gender': snapshot.get('gender', 'Unknown'),
                }
                predictions.append(pred_entry)
                
                actual_outcomes.append(actual_outcome)
                print("✓")
                
            except Exception as e:
                print(f"✗ Error: {e}")
                continue
        
        # Calculate metrics
        metrics = self._calculate_metrics(predictions)

        # If ML pipeline available, add ML-specific metrics
        if hasattr(self.agent, 'pipeline') and self.agent.pipeline and self.agent.pipeline.ready:
            ml_metrics = self._calculate_ml_metrics(predictions)
            metrics.update(ml_metrics)

        return {
            'predictions': predictions,
            'metrics': metrics
        }
    
    def _calculate_metrics(self, predictions: List[Dict]) -> Dict:
        """Calculate performance metrics"""
        
        df = pd.DataFrame(predictions)
        
        if len(df) < 10:
            return {'error': 'Insufficient data for evaluation'}
        
        # Convert risk categories to numeric for AUROC
        risk_to_score = {'low': 0, 'moderate': 1, 'high': 2, 'very_high': 3}
        severity_to_score = {'stable': 0, 'moderate': 1, 'urgent': 2, 'critical': 3}
        
        df['risk_numeric'] = df['predicted_risk'].map(risk_to_score).fillna(0)
        df['severity_numeric'] = df['severity'].map(severity_to_score).fillna(0)
        
        # Metrics
        metrics = {}
        
        # AUROC for APACHE score predicting mortality
        if df['apache_score'].notna().sum() > 0 and df['actual_mortality'].nunique() > 1:
            try:
                metrics['apache_auroc'] = roc_auc_score(
                    df['actual_mortality'], 
                    df['apache_score']
                )
            except:
                metrics['apache_auroc'] = None
        else:
            metrics['apache_auroc'] = None
        
        # AUROC for agent severity assessment
        if df['severity_numeric'].nunique() > 1 and df['actual_mortality'].nunique() > 1:
            try:
                metrics['severity_auroc'] = roc_auc_score(
                    df['actual_mortality'],
                    df['severity_numeric']
                )
            except:
                metrics['severity_auroc'] = None
        else:
            metrics['severity_auroc'] = None
        
        # Confusion matrix for risk prediction
        # Binary: high risk (high/very_high) vs low risk (low/moderate)
        df['predicted_high_risk'] = df['risk_numeric'] >= 2
        
        if df['predicted_high_risk'].notna().sum() > 0:
            cm = confusion_matrix(df['actual_mortality'], df['predicted_high_risk'])
            
            if cm.size == 4:
                tn, fp, fn, tp = cm.ravel()
                
                metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
                metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
                metrics['ppv'] = tp / (tp + fp) if (tp + fp) > 0 else 0
                metrics['npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0
                metrics['accuracy'] = (tp + tn) / (tp + tn + fp + fn)
                metrics['confusion_matrix'] = {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}
        
        # Mortality rate by predicted risk
        mortality_by_risk = df.groupby('predicted_risk')['actual_mortality'].mean()
        metrics['mortality_by_risk'] = mortality_by_risk.to_dict()
        
        # Overall statistics
        metrics['total_patients'] = len(df)
        metrics['actual_mortality_rate'] = df['actual_mortality'].mean()
        metrics['avg_confidence'] = df['overall_confidence'].mean()
        
        return metrics
    
    def _calculate_ml_metrics(self, predictions: List[Dict]) -> Dict:
        """Calculate ML pipeline-specific metrics (AUROC, fairness)."""
        df = pd.DataFrame(predictions)
        ml_metrics = {}

        # ML AUROC
        ml_probs = df['ml_mortality_prob'].dropna()
        if len(ml_probs) > 0 and df.loc[ml_probs.index, 'actual_mortality'].nunique() > 1:
            try:
                ml_metrics['ml_auroc'] = roc_auc_score(
                    df.loc[ml_probs.index, 'actual_mortality'],
                    ml_probs
                )
            except Exception:
                ml_metrics['ml_auroc'] = None
        else:
            ml_metrics['ml_auroc'] = None

        # Fairness: DP diff by gender from ML predictions
        if len(ml_probs) > 0 and 'gender' in df.columns:
            male = df[df['gender'].isin(['M', 1])]['ml_mortality_prob'].dropna()
            female = df[df['gender'].isin(['F', 0])]['ml_mortality_prob'].dropna()
            if len(male) > 0 and len(female) > 0:
                ml_metrics['ml_dp_diff'] = abs(
                    (male > 0.5).mean() - (female > 0.5).mean()
                )
            else:
                ml_metrics['ml_dp_diff'] = None

        # Fairness flags ratio
        ml_metrics['fairness_flag_rate'] = df['fairness_flag'].mean() if 'fairness_flag' in df else 0

        # ML vs APACHE comparison
        if ml_metrics.get('ml_auroc') is not None:
            apache_auroc = None
            if df['apache_score'].notna().sum() > 0 and df['actual_mortality'].nunique() > 1:
                try:
                    apache_auroc = roc_auc_score(df['actual_mortality'], df['apache_score'])
                except Exception:
                    pass
            if apache_auroc is not None:
                ml_metrics['ml_vs_apache_auroc_diff'] = ml_metrics['ml_auroc'] - apache_auroc

        return ml_metrics

    def plot_results(self, evaluation_results: Dict, save_path: str = 'evaluation_results.png'):
        """Create visualization of results"""
        
        predictions = pd.DataFrame(evaluation_results['predictions'])
        metrics = evaluation_results['metrics']
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Agentic ICU Agent - Evaluation Results', fontsize=16, fontweight='bold')
        
        # Plot 1: APACHE score vs actual mortality
        ax1 = axes[0, 0]
        died = predictions[predictions['actual_mortality'] == 1]
        survived = predictions[predictions['actual_mortality'] == 0]
        
        ax1.hist(survived['apache_score'], alpha=0.6, label='Survived', bins=10, color='green')
        ax1.hist(died['apache_score'], alpha=0.6, label='Died', bins=10, color='red')
        ax1.set_xlabel('APACHE-II Score')
        ax1.set_ylabel('Count')
        ax1.set_title('APACHE-II Score Distribution by Outcome')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Plot 2: Risk category vs mortality rate
        ax2 = axes[0, 1]
        mortality_by_risk = predictions.groupby('predicted_risk')['actual_mortality'].agg(['mean', 'count'])
        
        if len(mortality_by_risk) > 0:
            bars = mortality_by_risk['mean'].plot(kind='bar', ax=ax2, color='steelblue')
            ax2.set_ylabel('Mortality Rate')
            ax2.set_title('Mortality Rate by Predicted Risk Category')
            ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right')
            ax2.set_ylim([0, 1])
            ax2.grid(alpha=0.3, axis='y')
            
            # Add count labels on bars
            for i, (idx, row) in enumerate(mortality_by_risk.iterrows()):
                ax2.text(i, row['mean'] + 0.02, f"n={int(row['count'])}", 
                        ha='center', va='bottom', fontsize=9)
        
        # Plot 3: Classification metrics
        ax3 = axes[1, 0]
        metric_names = ['Sensitivity', 'Specificity', 'PPV', 'NPV', 'Accuracy']
        metric_values = [
            metrics.get('sensitivity', 0),
            metrics.get('specificity', 0),
            metrics.get('ppv', 0),
            metrics.get('npv', 0),
            metrics.get('accuracy', 0)
        ]
        
        colors = ['#2ecc71' if v > 0.7 else '#e74c3c' if v < 0.5 else '#f39c12' for v in metric_values]
        bars = ax3.bar(metric_names, metric_values, color=colors, alpha=0.7)
        ax3.set_ylim([0, 1])
        ax3.set_ylabel('Score')
        ax3.set_title('Classification Metrics (High Risk Prediction)')
        ax3.set_xticklabels(metric_names, rotation=45, ha='right')
        ax3.grid(alpha=0.3, axis='y')
        ax3.axhline(y=0.7, color='green', linestyle='--', alpha=0.3, label='Good (>0.7)')
        ax3.axhline(y=0.5, color='red', linestyle='--', alpha=0.3, label='Poor (<0.5)')
        
        # Add value labels on bars
        for bar, val in zip(bars, metric_values):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=9)
        
        # Plot 4: Summary statistics
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        apache_auroc = metrics.get('apache_auroc')
        severity_auroc = metrics.get('severity_auroc')
        
        ml_auroc = metrics.get('ml_auroc')
        ml_dp = metrics.get('ml_dp_diff')
        ml_section = ""
        if ml_auroc is not None:
            ml_section = f"""
ML Pipeline (4-Pillar):
  • AUROC (ML): {ml_auroc:.3f}
  • DP Diff (Fairness): {ml_dp:.3f if ml_dp is not None else 'N/A'}
  • Fairness Flag Rate: {metrics.get('fairness_flag_rate', 0)*100:.1f}%
"""
        summary_text = f"""
EVALUATION SUMMARY
{'='*50}

Dataset Statistics:
  • Total Patients: {metrics.get('total_patients', 0)}
  • Actual Mortality: {predictions['actual_mortality'].sum()} patients
  • Mortality Rate: {metrics.get('actual_mortality_rate', 0)*100:.1f}%

Model Performance:
  • AUROC (APACHE-II): {apache_auroc:.3f if apache_auroc else 'N/A'}
  • AUROC (Severity): {severity_auroc:.3f if severity_auroc else 'N/A'}
{ml_section}
Classification Metrics:
  • Sensitivity (Recall): {metrics.get('sensitivity', 0):.3f}
  • Specificity: {metrics.get('specificity', 0):.3f}
  • Accuracy: {metrics.get('accuracy', 0):.3f}
  • PPV (Precision): {metrics.get('ppv', 0):.3f}

Agent Confidence:
  • Average Confidence: {metrics.get('avg_confidence', 0):.2f}
"""
        ax4.text(0.05, 0.95, summary_text, fontsize=10, family='monospace',
                verticalalignment='top', transform=ax4.transAxes)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Evaluation plot saved to {save_path}")
        
        return fig


def run_evaluation():
    """Main evaluation script"""
    
    print("\n" + "="*80)
    print("AGENTIC ICU AGENT - COMPREHENSIVE EVALUATION")
    print("="*80)
    
    # Load data
    print("\n📂 Loading MIMIC-III data...")
    data_loader = MIMICDataLoader(data_path='mimic-iii-demo/')
    data_loader.load_all_tables()
    
    # Initialize agent
    print("\n🤖 Initializing agent...")
    from clinical_tools import LabOrderingTool, MedicationTool, GuidelineTool, RiskCalculatorTool, ConsultTool
    
    agent = AgenticICUAgent(
        lab_tool=LabOrderingTool(data_loader),
        med_tool=MedicationTool(),
        guideline_tool=GuidelineTool(),
        risk_tool=RiskCalculatorTool(),
        consult_tool=ConsultTool()
    )
    print("   ✓ Agent initialized")
    
    # Evaluate
    evaluator = AgentEvaluator(data_loader, agent)
    results = evaluator.evaluate_on_dataset(n_patients=50)
    
    # Print results
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    
    metrics = results['metrics']
    
    if 'error' in metrics:
        print(f"\n⚠ {metrics['error']}")
        return results
    
    print(f"\n Dataset Statistics:")
    print(f"  Total Patients Evaluated: {metrics.get('total_patients', 0)}")
    print(f"  Actual Mortality Rate: {metrics.get('actual_mortality_rate', 0)*100:.1f}%")
    
    print(f"\n🎯 Model Performance:")
    apache_auroc = metrics.get('apache_auroc')
    severity_auroc = metrics.get('severity_auroc')
    print(f"  AUROC (APACHE-II Score): {apache_auroc:.3f if apache_auroc else 'N/A (insufficient variation)'}")
    print(f"  AUROC (Severity Assessment): {severity_auroc:.3f if severity_auroc else 'N/A (insufficient variation)'}")
    
    print(f"\n📈 Classification Metrics (High Risk Prediction):")
    print(f"  Sensitivity (Recall): {metrics.get('sensitivity', 0):.3f}")
    print(f"  Specificity: {metrics.get('specificity', 0):.3f}")
    print(f"  Positive Predictive Value: {metrics.get('ppv', 0):.3f}")
    print(f"  Negative Predictive Value: {metrics.get('npv', 0):.3f}")
    print(f"  Accuracy: {metrics.get('accuracy', 0):.3f}")
    
    # ML Pipeline metrics
    ml_auroc = metrics.get('ml_auroc')
    if ml_auroc is not None:
        print(f"\n🧠 ML Pipeline (4-Pillar):")
        print(f"  AUROC (ML Model): {ml_auroc:.3f}")
        ml_dp = metrics.get('ml_dp_diff')
        print(f"  Demographic Parity Diff: {ml_dp:.3f if ml_dp is not None else 'N/A'}")
        print(f"  Fairness Flag Rate: {metrics.get('fairness_flag_rate', 0)*100:.1f}%")
        auroc_diff = metrics.get('ml_vs_apache_auroc_diff')
        if auroc_diff is not None:
            print(f"  ML vs APACHE-II AUROC Diff: {auroc_diff:+.3f}")

    print(f"\n🔍 Mortality Rate by Risk Category:")
    for risk, rate in metrics.get('mortality_by_risk', {}).items():
        print(f"  {risk:15s}: {rate*100:5.1f}%")

    print(f"\n💡 Agent Confidence:")
    print(f"  Average Confidence Score: {metrics.get('avg_confidence', 0):.2f}")
    
    # Plot
    evaluator.plot_results(results)
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print("="*80)
    
    return results


if __name__ == "__main__":
    results = run_evaluation()
