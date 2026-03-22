import os
import numpy as np
from typing import Dict, Optional

from pipeline.patient_state import EnhancedPatientState
from pillar1_finetuning.feature_engineering import UnifiedFeatureExtractor
from pillar1_finetuning.ensemble import MortalityEnsemble
from pillar2_bias.bias_monitor import BiasMonitor
from pillar3_explainability.shap_explainer import MortalitySHAPExplainer
from pillar3_explainability.counterfactual import CounterfactualExplainer
from pillar3_explainability.surrogate_rules import SurrogateRuleExplainer
from pillar3_explainability.explanation_formatter import format_for_agent


class UnifiedMortalityPipeline:
    """Main orchestrator connecting all 4 pillars.

    Pipeline flow:
        1. Extract features (Pillar 1)
        2. Ensemble prediction (Pillar 1)
        3. Bias check (Pillar 2)
        4. Explainability (Pillar 3)
        5. Compose EnhancedPatientState -> Agent (Pillar 4)
    """

    def __init__(self, feature_extractor: Optional[UnifiedFeatureExtractor] = None,
                 ensemble: Optional[MortalityEnsemble] = None,
                 bias_monitor: Optional[BiasMonitor] = None,
                 shap_explainer: Optional[MortalitySHAPExplainer] = None,
                 counterfactual_explainer: Optional[CounterfactualExplainer] = None,
                 surrogate_explainer: Optional[SurrogateRuleExplainer] = None):
        self.feature_extractor = feature_extractor
        self.ensemble = ensemble
        self.bias_monitor = bias_monitor or BiasMonitor()
        self.shap_explainer = shap_explainer
        self.counterfactual_explainer = counterfactual_explainer
        self.surrogate_explainer = surrogate_explainer
        self._ready = False

    @property
    def ready(self) -> bool:
        return (self.feature_extractor is not None and
                self.ensemble is not None and
                self.feature_extractor.preprocessor is not None)

    def predict(self, patient_snapshot: Dict) -> EnhancedPatientState:
        """Full pipeline: data -> prediction -> bias check -> explanation.

        Args:
            patient_snapshot: Dict from data_loader.get_patient_snapshot() or
                              get_unified_snapshot(), containing subject_id, hadm_id,
                              vitals, labs, age, gender, etc.

        Returns:
            EnhancedPatientState with all 4-pillar outputs
        """
        state = EnhancedPatientState(
            vitals=patient_snapshot.get('vitals', {}),
            labs=patient_snapshot.get('labs', {}),
            demographics={
                'age': patient_snapshot.get('age'),
                'gender': patient_snapshot.get('gender'),
            },
            comorbidities=patient_snapshot.get('comorbidities', []),
        )

        # Step 1: Extract features
        subject_id = patient_snapshot.get('subject_id')
        hadm_id = patient_snapshot.get('hadm_id')

        # Use pre-computed tabular features if available, else extract
        tabular_features = patient_snapshot.get('tabular_features')
        if tabular_features is None and self.feature_extractor is not None:
            tabular_features = self.feature_extractor.extract_tabular_features(
                subject_id, hadm_id
            )

        if tabular_features is None:
            state.data_quality_flags['no_tabular_features'] = True
            return state

        # Preprocess features
        try:
            tabular_processed = self.feature_extractor.transform(tabular_features)
        except Exception as e:
            state.data_quality_flags['preprocessing_error'] = str(e)
            return state

        # Get clinical notes if available
        clinical_notes = patient_snapshot.get('clinical_notes')
        if clinical_notes is None and self.feature_extractor is not None:
            clinical_notes = self.feature_extractor.extract_clinical_notes(hadm_id)

        # Step 2: Ensemble prediction (Pillar 1)
        if self.ensemble is not None:
            prediction = self.ensemble.predict(tabular_processed, clinical_notes)
            state.mortality_probability = prediction.get('mortality_probability')
            state.model_contributions = prediction

        # Step 3: Bias check (Pillar 2)
        gender = tabular_features.get('is_male', 0)
        if state.mortality_probability is not None:
            fairness_result = self.bias_monitor.check_prediction(
                state.mortality_probability, gender
            )
            state.fairness_flag = fairness_result.get('fairness_flag', False)
            state.fairness_metrics = fairness_result

        # Step 4: Explainability (Pillar 3)
        tabular_vec = tabular_processed[0] if len(tabular_processed.shape) > 1 else tabular_processed

        shap_result = None
        if self.shap_explainer is not None:
            shap_result = self.shap_explainer.explain(tabular_vec)
            state.shap_top_k = shap_result.get('top_k_features', [])

        cf_result = None
        if self.counterfactual_explainer is not None:
            import pandas as pd
            cf_df = pd.DataFrame([tabular_features])
            cf_result = self.counterfactual_explainer.generate(cf_df)
            state.counterfactual = cf_result

        rules = None
        if self.surrogate_explainer is not None:
            rules = self.surrogate_explainer.get_rules(tabular_vec)
            state.surrogate_rules = rules

        # Format explanations
        formatted = format_for_agent(shap_result, cf_result, rules)
        state.explanation_narrative = formatted.get('narrative', '')

        # Confidence based on model agreement
        if state.mortality_probability is not None:
            dist_from_boundary = abs(state.mortality_probability - 0.5)
            state.prediction_confidence = round(0.5 + dist_from_boundary, 2)

        return state
