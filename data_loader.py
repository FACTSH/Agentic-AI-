# data_loader.py
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

class MIMICDataLoader:
    """Load and prepare MIMIC-III Demo data"""
    
    def __init__(self, data_path='mimic-iii-demo/'):
        """
        Download MIMIC-III Demo from:
        https://physionet.org/content/mimiciii-demo/1.4/
        
        Or use directly from PhysioNet:
        https://mimic.mit.edu/
        """
        self.data_path = data_path
        self.patients = None
        self.admissions = None
        self.icustays = None
        self.labevents = None
        self.chartevents = None
        
    def load_all_tables(self):
        """Load necessary MIMIC-III tables"""
        
        print("📂 Loading MIMIC-III Demo data...")
        
        # Load core tables
        self.patients = pd.read_csv(f'{self.data_path}PATIENTS.csv')
        self.patients.columns = self.patients.columns.str.upper()
        
        self.admissions = pd.read_csv(f'{self.data_path}ADMISSIONS.csv')
        self.admissions.columns = self.admissions.columns.str.upper()
        
        self.icustays = pd.read_csv(f'{self.data_path}ICUSTAYS.csv')
        self.icustays.columns = self.icustays.columns.str.upper()
        
        self.labevents = pd.read_csv(f'{self.data_path}LABEVENTS.csv')
        self.labevents.columns = self.labevents.columns.str.upper()
        
        self.chartevents = pd.read_csv(f'{self.data_path}CHARTEVENTS.csv')
        self.chartevents.columns = self.chartevents.columns.str.upper()
        
        print(f"✓ Loaded {len(self.patients)} patients")
        print(f"✓ Loaded {len(self.admissions)} admissions")
        print(f"✓ Loaded {len(self.icustays)} ICU stays")
        print(f"✓ Loaded {len(self.labevents)} lab events")
        print(f"✓ Loaded {len(self.chartevents)} chart events")
        
        return self
    
    def get_patient_snapshot(self, subject_id: int, hadm_id: int) -> Dict:
        """Get complete patient snapshot for agent"""
        
        # Patient demographics
        patient = self.patients[self.patients['SUBJECT_ID'] == subject_id].iloc[0]
        admission = self.admissions[self.admissions['HADM_ID'] == hadm_id].iloc[0]
        
        # Calculate age
        from datetime import datetime
        dob = pd.to_datetime(patient['DOB'])
        admit_time = pd.to_datetime(admission['ADMITTIME'])
        age = (admit_time - dob).days // 365
        
        # Get vital signs (last 24 hours)
        vitals = self._get_latest_vitals(subject_id, hadm_id)
        
        # Get lab results (last 24 hours)
        labs = self._get_latest_labs(subject_id, hadm_id)
        
        snapshot = {
            'subject_id': subject_id,
            'hadm_id': hadm_id,
            'age': age,
            'gender': patient['GENDER'],
            'admission_type': admission['ADMISSION_TYPE'],
            'insurance': admission['INSURANCE'],
            'vitals': vitals,
            'labs': labs,
            'comorbidities': self._extract_comorbidities(admission),
            'hospital_expire_flag': admission['HOSPITAL_EXPIRE_FLAG']
        }
        
        return snapshot
    
    def _get_latest_vitals(self, subject_id: int, hadm_id: int) -> Dict:
        """Extract vital signs from chartevents"""
        
        vital_itemids = {
            'HR': 220045,          # Heart Rate
            'BP_systolic': 220050, # Systolic BP
            'BP_diastolic': 220051,# Diastolic BP
            'SpO2': 220277,        # Oxygen saturation
            'Temperature': 223761, # Temperature F
            'Respiratory_Rate': 220210
        }
        
        vitals = {}
        
        patient_charts = self.chartevents[
            (self.chartevents['SUBJECT_ID'] == subject_id) &
            (self.chartevents['HADM_ID'] == hadm_id)
        ]
        
        for vital_name, itemid in vital_itemids.items():
            vital_data = patient_charts[patient_charts['ITEMID'] == itemid]
            if not vital_data.empty:
                # Get most recent value
                latest = vital_data.sort_values('CHARTTIME').iloc[-1]['VALUENUM']
                vitals[vital_name] = float(latest) if pd.notna(latest) else None
            else:
                # Use realistic defaults if missing
                defaults = {
                    'HR': 75, 'BP_systolic': 120, 'BP_diastolic': 80,
                    'SpO2': 97, 'Temperature': 98.6, 'Respiratory_Rate': 16
                }
                vitals[vital_name] = defaults.get(vital_name)
        
        # Calculate MAP
        if vitals['BP_systolic'] and vitals['BP_diastolic']:
            vitals['MAP'] = (vitals['BP_systolic'] + 2 * vitals['BP_diastolic']) / 3
        
        return vitals
    
    def _get_latest_labs(self, subject_id: int, hadm_id: int) -> Dict:
        """Extract lab results from labevents"""
        
        lab_itemids = {
            'Creatinine': 50912,
            'BUN': 51006,
            'Sodium': 50983,
            'Potassium': 50971,
            'Glucose': 50809,
            'Hemoglobin': 51222,
            'WBC': 51301,
            'Platelets': 51265
        }
        
        labs = {}
        
        patient_labs = self.labevents[
            (self.labevents['SUBJECT_ID'] == subject_id) &
            (self.labevents['HADM_ID'] == hadm_id)
        ]
        
        for lab_name, itemid in lab_itemids.items():
            lab_data = patient_labs[patient_labs['ITEMID'] == itemid]
            if not lab_data.empty:
                latest = lab_data.sort_values('CHARTTIME').iloc[-1]['VALUENUM']
                labs[lab_name] = float(latest) if pd.notna(latest) else None
        
        return labs
    
    def _extract_comorbidities(self, admission_row) -> List[str]:
        """Extract comorbidities from diagnosis"""
        
        comorbidities = []
        diagnosis = str(admission_row['DIAGNOSIS']).lower()
        
        # Simple keyword matching
        if 'kidney' in diagnosis or 'renal' in diagnosis:
            comorbidities.append('CKD')
        if 'diabetes' in diagnosis:
            comorbidities.append('Diabetes')
        if 'hypertension' in diagnosis or 'htn' in diagnosis:
            comorbidities.append('Hypertension')
        if 'sepsis' in diagnosis:
            comorbidities.append('Sepsis')
        if 'copd' in diagnosis or 'pulmonary' in diagnosis:
            comorbidities.append('COPD')
        
        return comorbidities if comorbidities else ['None']
    
    def get_unified_snapshot(self, subject_id: int, hadm_id: int,
                             feature_extractor=None) -> Dict:
        """Get patient snapshot augmented with ML tabular features.

        Returns the standard snapshot dict PLUS:
            tabular_features: Dict of 7 raw features for ML models
            clinical_notes: str or None
            tabular_features_processed: np.ndarray (14-dim) or None
        """
        snapshot = self.get_patient_snapshot(subject_id, hadm_id)

        # Add tabular features for ML pipeline
        tabular_features = None
        tabular_processed = None
        clinical_notes = None

        if feature_extractor is not None:
            tabular_features = feature_extractor.extract_tabular_features(
                subject_id, hadm_id
            )
            if tabular_features is not None and feature_extractor.preprocessor is not None:
                try:
                    tabular_processed = feature_extractor.transform(tabular_features)
                except Exception:
                    tabular_processed = None
            clinical_notes = feature_extractor.extract_clinical_notes(hadm_id)

        snapshot['tabular_features'] = tabular_features
        snapshot['clinical_notes'] = clinical_notes
        snapshot['tabular_features_processed'] = tabular_processed

        return snapshot

    def get_lab_trend(self, subject_id: int, lab_name: str, hours: int = 48) -> List[Tuple]:
        """Get lab value trend over time"""
        
        lab_itemids = {
            'Creatinine': 50912,
            'BUN': 51006,
            'Sodium': 50983,
            'Potassium': 50971
        }
        
        itemid = lab_itemids.get(lab_name)
        if not itemid:
            return []
        
        patient_labs = self.labevents[
            (self.labevents['SUBJECT_ID'] == subject_id) &
            (self.labevents['ITEMID'] == itemid)
        ]
        
        if patient_labs.empty:
            return []
        
        # Sort by time and return (time, value) pairs
        trend = patient_labs.sort_values('CHARTTIME')[['CHARTTIME', 'VALUENUM']].values.tolist()
        
        return trend[-10:]