# clinical_tools.py
from data_loader import MIMICDataLoader
from typing import Dict, List
import numpy as np

class LabOrderingTool:
    """Tool for ordering and querying labs"""
    
    def __init__(self, data_loader: MIMICDataLoader):
        self.data_loader = data_loader
    
    def order_labs(self, subject_id: int, lab_tests: List[str]) -> Dict[str, float]:
        """Simulate ordering labs - returns latest values"""
        
        print(f"\n🔬 LAB ORDER")
        print(f"   Patient ID: {subject_id}")
        print(f"   Tests requested: {', '.join(lab_tests)}")
        
        results = {}
        
        # Simulate getting latest results
        for test in lab_tests:
            trend = self.data_loader.get_lab_trend(subject_id, test)
            if trend:
                latest_value = trend[-1][1]
                results[test] = latest_value
                print(f"   ✓ {test}: {latest_value:.2f}")
            else:
                results[test] = None
                print(f"   ⚠ {test}: No data available")
        
        return results
    
    def get_trend(self, subject_id: int, lab_name: str) -> Dict:
        """Get lab trend analysis"""
        
        print(f"\n LAB TREND ANALYSIS")
        print(f"   Patient: {subject_id}, Lab: {lab_name}")
        
        trend_data = self.data_loader.get_lab_trend(subject_id, lab_name)
        
        if len(trend_data) < 2:
            return {'status': 'insufficient_data'}
        
        values = [float(x[1]) for x in trend_data if x[1] is not None]
        
        if len(values) < 2:
            return {'status': 'insufficient_data'}
        
        # Analyze trend
        first_val = values[0]
        last_val = values[-1]
        change = last_val - first_val
        pct_change = (change / first_val) * 100 if first_val != 0 else 0
        
        if abs(pct_change) > 30:
            trend = "rapidly increasing" if change > 0 else "rapidly decreasing"
        elif abs(pct_change) > 10:
            trend = "increasing" if change > 0 else "decreasing"
        else:
            trend = "stable"
        
        result = {
            'status': 'success',
            'trend': trend,
            'first_value': first_val,
            'last_value': last_val,
            'change': change,
            'percent_change': pct_change,
            'values': values
        }
        
        print(f"   Trend: {trend}")
        print(f"   Change: {first_val:.2f} → {last_val:.2f} ({pct_change:+.1f}%)")
        
        return result


class MedicationTool:
    """Tool for searching medications"""
    
    def __init__(self):
        self.medication_db = {
            'hypertension': [
                {
                    'name': 'Amlodipine',
                    'class': 'Calcium Channel Blocker',
                    'renal_safe': True,
                    'contraindications': ['severe_aortic_stenosis'],
                    'dose': '5-10mg PO daily'
                },
                {
                    'name': 'Lisinopril',
                    'class': 'ACE Inhibitor',
                    'renal_safe': False,
                    'contraindications': ['AKI', 'pregnancy', 'angioedema'],
                    'dose': '10-40mg PO daily'
                },
                {
                    'name': 'Metoprolol',
                    'class': 'Beta Blocker',
                    'renal_safe': True,
                    'contraindications': ['asthma', 'heart_block', 'severe_bradycardia'],
                    'dose': '25-100mg PO BID'
                },
                {
                    'name': 'Hydralazine',
                    'class': 'Vasodilator',
                    'renal_safe': True,
                    'contraindications': ['CAD'],
                    'dose': '10-50mg PO QID'
                }
            ],
            'tachycardia': [
                {
                    'name': 'Metoprolol',
                    'class': 'Beta Blocker',
                    'renal_safe': True,
                    'contraindications': ['asthma', 'heart_block'],
                    'dose': '25-50mg PO/IV'
                }
            ]
        }
    
    def search_medications(
        self, 
        indication: str, 
        contraindications: List[str] = None,
        renal_dysfunction: bool = False
    ) -> List[Dict]:
        """Search for appropriate medications"""
        
        print(f"\n💊 MEDICATION SEARCH")
        print(f"   Indication: {indication}")
        print(f"   Renal dysfunction: {renal_dysfunction}")
        print(f"   Contraindications: {contraindications if contraindications else 'None'}")
        
        if indication not in self.medication_db:
            print(f"   ⚠ No medications found for {indication}")
            return []
        
        suitable_meds = []
        
        for med in self.medication_db[indication]:
            is_safe = True
            rejection_reason = None
            
            # Check renal safety
            if renal_dysfunction and not med['renal_safe']:
                is_safe = False
                rejection_reason = "not renal-safe"
            
            # Check contraindications
            if contraindications and is_safe:
                for contra in contraindications:
                    if contra in med['contraindications']:
                        is_safe = False
                        rejection_reason = f"contraindicated ({contra})"
                        break
            
            if is_safe:
                suitable_meds.append(med)
                print(f"   ✅ {med['name']} ({med['class']}) - {med['dose']}")
            else:
                print(f"   ❌ {med['name']} - {rejection_reason}")
        
        return suitable_meds


class GuidelineTool:
    """Tool for searching clinical guidelines"""
    
    def __init__(self):
        self.guidelines = {
            'hypertension_aki': {
                'title': 'Hypertension Management in Acute Kidney Injury',
                'source': 'KDIGO 2012 AKI Guidelines',
                'recommendations': [
                    'Avoid ACE inhibitors and ARBs in acute phase',
                    'Avoid NSAIDs',
                    'Monitor creatinine every 6-12 hours',
                    'Assess volume status before BP lowering',
                    'Target gradual BP reduction over 24-48 hours'
                ],
                'safe_agents': ['Calcium channel blockers', 'Beta blockers', 'Hydralazine'],
                'avoid_agents': ['ACE-I', 'ARBs', 'NSAIDs']
            },
            'hypertension_general': {
                'title': 'Hypertension Management',
                'source': 'AHA/ACC 2017',
                'target_bp': '< 130/80 mmHg',
                'first_line': ['ACE-I/ARB', 'CCB', 'Thiazide diuretic']
            },
            'sepsis': {
                'title': 'Sepsis Management',
                'source': 'Surviving Sepsis Campaign 2021',
                'initial_resuscitation': '30 mL/kg crystalloid in first 3 hours',
                'antibiotics': 'Within 1 hour of recognition',
                'vasopressors': 'Norepinephrine first-line if MAP < 65'
            }
        }
    
    def search(self, query: str) -> Dict:
        """Search for relevant guidelines"""
        
        print(f"\n📚 GUIDELINE SEARCH")
        print(f"   Query: {query}")
        
        query_lower = query.lower()
        
        # Keyword matching
        if ('aki' in query_lower or 'kidney' in query_lower or 'renal' in query_lower) and \
           ('hypertension' in query_lower or 'bp' in query_lower):
            guideline = self.guidelines['hypertension_aki']
        elif 'sepsis' in query_lower:
            guideline = self.guidelines['sepsis']
        elif 'hypertension' in query_lower:
            guideline = self.guidelines['hypertension_general']
        else:
            print(f"   ⚠ No guideline found")
            return {'error': 'No matching guideline'}
        
        print(f"   ✓ Found: {guideline['title']}")
        print(f"   Source: {guideline['source']}")
        
        return guideline


class RiskCalculatorTool:
    """Tool for calculating clinical risk scores"""
    
    def calculate_apache_ii(self, vitals: Dict, labs: Dict, age: int) -> Dict:
        """Calculate APACHE II score"""
        
        print(f"\n RISK CALCULATION: APACHE II")
        
        score = 0
        components = []
        
        # Age points
        if age >= 75:
            age_points = 6
        elif age >= 65:
            age_points = 5
        elif age >= 55:
            age_points = 3
        elif age >= 45:
            age_points = 2
        else:
            age_points = 0
        
        score += age_points
        components.append(f"Age ({age}y): +{age_points}")
        
        # Temperature (if available)
        if 'Temperature' in vitals and vitals['Temperature']:
            temp_f = vitals['Temperature']
            temp_c = (temp_f - 32) * 5/9
            if temp_c >= 41:
                temp_points = 4
            elif temp_c >= 39:
                temp_points = 3
            elif temp_c >= 38.5:
                temp_points = 1
            elif temp_c <= 30:
                temp_points = 4
            elif temp_c <= 32:
                temp_points = 3
            else:
                temp_points = 0
            
            score += temp_points
            if temp_points > 0:
                components.append(f"Temperature: +{temp_points}")
        
        # Heart Rate
        if 'HR' in vitals and vitals['HR']:
            hr = vitals['HR']
            if hr >= 180:
                hr_points = 4
            elif hr >= 140:
                hr_points = 3
            elif hr >= 110:
                hr_points = 2
            elif hr <= 39:
                hr_points = 4
            elif hr <= 54:
                hr_points = 3
            else:
                hr_points = 0
            
            score += hr_points
            if hr_points > 0:
                components.append(f"Heart Rate ({hr}): +{hr_points}")
        
        # Mean Arterial Pressure
        if 'MAP' in vitals and vitals['MAP']:
            map_val = vitals['MAP']
            if map_val >= 160:
                map_points = 4
            elif map_val >= 130:
                map_points = 3
            elif map_val >= 110:
                map_points = 2
            elif map_val <= 49:
                map_points = 4
            elif map_val <= 69:
                map_points = 2
            else:
                map_points = 0
            
            score += map_points
            if map_points > 0:
                components.append(f"MAP ({map_val:.0f}): +{map_points}")
        
        # Creatinine (if acute renal failure present)
        if 'Creatinine' in labs and labs['Creatinine']:
            creat = labs['Creatinine']
            if creat >= 3.5:
                creat_points = 8
            elif creat >= 2.0:
                creat_points = 6
            elif creat >= 1.5:
                creat_points = 4
            else:
                creat_points = 0
            
            score += creat_points
            if creat_points > 0:
                components.append(f"Creatinine ({creat:.1f}): +{creat_points}")
        
        # Interpret score
        if score < 10:
            mortality_risk = "Low (< 10%)"
            risk_category = "low"
        elif score < 15:
            mortality_risk = "Moderate (15-25%)"
            risk_category = "moderate"
        elif score < 25:
            mortality_risk = "High (40-55%)"
            risk_category = "high"
        else:
            mortality_risk = "Very High (> 75%)"
            risk_category = "very_high"
        
        result = {
            'score': score,
            'components': components,
            'mortality_risk': mortality_risk,
            'risk_category': risk_category
        }
        
        print(f"   Score: {score} points")
        print(f"   Risk: {mortality_risk}")
        for component in components:
            print(f"   - {component}")
        
        return result


class MortalityPredictionTool:
    """Tool for ML-based mortality prediction using the unified 4-pillar pipeline."""

    def __init__(self, pipeline=None):
        self.pipeline = pipeline

    def predict_mortality(self, patient_snapshot: Dict) -> Dict:
        """ML-based mortality prediction with explainability and fairness."""
        if self.pipeline is None or not self.pipeline.ready:
            return {
                'status': 'unavailable',
                'message': 'ML pipeline not initialized. Use APACHE-II fallback.',
            }

        print(f"\n🧠 ML MORTALITY PREDICTION")

        enhanced_state = self.pipeline.predict(patient_snapshot)

        result = {
            'status': 'success',
            'mortality_probability': enhanced_state.mortality_probability,
            'risk_category': enhanced_state.risk_category(),
            'shap_top_k': enhanced_state.shap_top_k,
            'fairness_flag': enhanced_state.fairness_flag,
            'fairness_metrics': enhanced_state.fairness_metrics,
            'counterfactual': enhanced_state.counterfactual,
            'surrogate_rules': enhanced_state.surrogate_rules,
            'model_contributions': enhanced_state.model_contributions,
            'explanation': enhanced_state.explanation_narrative,
        }

        if enhanced_state.mortality_probability is not None:
            risk = enhanced_state.risk_category().upper().replace("_", " ")
            print(f"   Mortality Risk: {enhanced_state.mortality_probability:.1%} ({risk})")
            if enhanced_state.shap_top_k:
                print(f"   Top Risk Factors:")
                for name, value, direction in enhanced_state.shap_top_k[:3]:
                    print(f"     - {name}: {value:+.4f} ({direction})")
            if enhanced_state.fairness_flag:
                print(f"   ⚠ FAIRNESS WARNING: Potential bias detected")
        else:
            print(f"   ⚠ Prediction unavailable")

        return result


class ConsultTool:
    """Tool for requesting specialist consultation"""
    
    def request_consult(
        self,
        specialty: str,
        patient_summary: str,
        question: str,
        urgency: str = 'routine'
    ) -> Dict:
        """Request specialist consultation"""
        
        print(f"\n👨‍⚕️ SPECIALIST CONSULT REQUEST")
        print(f"   Specialty: {specialty.upper()}")
        print(f"   Urgency: {urgency.upper()}")
        print(f"   Question: {question}")
        
        # Simulate specialist response time
        response_times = {
            'stat': '15-30 minutes',
            'urgent': '1-2 hours',
            'routine': '4-8 hours'
        }
        
        result = {
            'specialty': specialty,
            'urgency': urgency,
            'status': 'requested',
            'estimated_response': response_times.get(urgency, '4-8 hours'),
            'consult_id': f"CONSULT-{np.random.randint(1000, 9999)}"
        }
        
        print(f"   ✓ Consult requested (ID: {result['consult_id']})")
        print(f"   Expected response: {result['estimated_response']}")
        
        return result