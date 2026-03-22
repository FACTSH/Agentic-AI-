"""Integration tests for the 4-pillar unified pipeline."""

import os
import sys
import numpy as np

# Add parent dir to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def test_feature_engineering():
    """Test UnifiedFeatureExtractor produces correct output shape."""
    from pillar1_finetuning.feature_engineering import UnifiedFeatureExtractor, FEATURE_COLUMNS
    import pandas as pd

    # Create mock data
    features = {
        'age': 65.0, 'is_male': 1, 'los_days': 5.0,
        'admit_hour': 14, 'admit_weekday': 2,
        'ADMISSION_TYPE': 'EMERGENCY', 'INSURANCE': 'Medicare'
    }

    extractor = UnifiedFeatureExtractor()

    # Fit preprocessor on mock training data
    train_data = pd.DataFrame([features] * 10)
    extractor.fit_preprocessor(train_data)

    # Transform single instance
    result = extractor.transform(features)
    assert result.shape[1] >= 7, f"Expected >= 7 features, got {result.shape[1]}"
    print("  feature_engineering: PASSED")


def test_adversarial_lstm():
    """Test AdversarialDebiasedLSTM builds and predicts."""
    from pillar2_bias.adversarial_debiasing import AdversarialDebiasedLSTM

    model = AdversarialDebiasedLSTM(n_features=14)
    model.build()

    X = np.random.randn(10, 14).astype(np.float32)
    probs = model.predict_mortality(X)
    assert probs.shape == (10,), f"Expected shape (10,), got {probs.shape}"
    assert all(0 <= p <= 1 for p in probs), "Probabilities must be in [0, 1]"
    print("  adversarial_lstm: PASSED")


def test_calibrator():
    """Test ModelCalibrator fits and calibrates."""
    from pillar1_finetuning.calibration import ModelCalibrator

    cal = ModelCalibrator(method="platt")
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 0])
    y_prob = np.array([0.1, 0.2, 0.8, 0.7, 0.3, 0.9, 0.2, 0.1, 0.6, 0.4])

    cal.fit(y_true, y_prob)
    calibrated = cal.calibrate(y_prob)
    assert calibrated.shape == y_prob.shape
    assert all(0 <= p <= 1 for p in calibrated)
    print("  calibrator: PASSED")


def test_ensemble():
    """Test MortalityEnsemble produces correct output."""
    from pillar1_finetuning.ensemble import MortalityEnsemble
    from pillar2_bias.adversarial_debiasing import AdversarialDebiasedLSTM

    model = AdversarialDebiasedLSTM(n_features=14)
    model.build()

    ensemble = MortalityEnsemble(tabular_model=model)

    X = np.random.randn(1, 14).astype(np.float32)
    result = ensemble.predict(X)
    assert 'mortality_probability' in result
    assert result['mortality_probability'] is not None
    assert 0 <= result['mortality_probability'] <= 1
    print("  ensemble: PASSED")


def test_fairness_metrics():
    """Test fairness metric computation."""
    from pillar2_bias.fairness_metrics import compute_fairness_metrics

    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 1, 0, 1, 0, 0])
    y_prob = np.array([0.2, 0.8, 0.3, 0.7, 0.1, 0.9, 0.4, 0.4])
    sensitive = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    result = compute_fairness_metrics(y_true, y_pred, y_prob, sensitive)
    assert 'demographic_parity_diff' in result
    assert 'fairness_flag' in result
    assert isinstance(result['fairness_flag'], bool)
    print("  fairness_metrics: PASSED")


def test_bias_monitor():
    """Test BiasMonitor tracks predictions."""
    from pillar2_bias.bias_monitor import BiasMonitor

    monitor = BiasMonitor(buffer_size=10, dp_threshold=0.1)

    # Add predictions for both groups
    for _ in range(10):
        monitor.check_prediction(0.3, gender=0)
        monitor.check_prediction(0.3, gender=1)

    result = monitor.check_prediction(0.3, gender=0)
    assert 'fairness_flag' in result
    assert result['fairness_flag'] == False  # Same predictions, no bias
    print("  bias_monitor: PASSED")


def test_shap_explainer():
    """Test SHAP explainer (fallback mode)."""
    from pillar3_explainability.shap_explainer import MortalitySHAPExplainer

    feature_names = [f"f{i}" for i in range(14)]
    explainer = MortalitySHAPExplainer(top_k=5, feature_names=feature_names)

    X = np.random.randn(14).astype(np.float32)
    result = explainer.explain(X)
    assert 'top_k_features' in result
    assert len(result['top_k_features']) == 5
    print("  shap_explainer: PASSED")


def test_surrogate_rules():
    """Test surrogate decision tree."""
    from pillar3_explainability.surrogate_rules import SurrogateRuleExplainer

    feature_names = [f"f{i}" for i in range(14)]
    surrogate = SurrogateRuleExplainer(max_depth=3, feature_names=feature_names)

    X = np.random.randn(100, 14)
    y = (X[:, 0] > 0).astype(int)
    surrogate.fit(X, y, feature_names=feature_names)

    rules = surrogate.get_rules(X[0])
    assert isinstance(rules, str)
    assert len(rules) > 0
    print("  surrogate_rules: PASSED")


def test_patient_state():
    """Test EnhancedPatientState dataclass."""
    from pipeline.patient_state import EnhancedPatientState

    state = EnhancedPatientState(
        mortality_probability=0.73,
        fairness_flag=False,
        shap_top_k=[('age', 0.15, 'increases risk'), ('los_days', 0.12, 'increases risk')],
    )

    assert state.risk_category() == 'very_high'
    context = state.to_agent_context()
    assert 'ML Mortality Risk' in context
    assert 'SHAP' in context
    print("  patient_state: PASSED")


def test_safety_governor():
    """Test SafetyGovernor reviews."""
    from pipeline.safety_governor import SafetyGovernor
    from pipeline.patient_state import EnhancedPatientState

    governor = SafetyGovernor(confidence_threshold=0.6)
    state = EnhancedPatientState(
        mortality_probability=0.8,
        fairness_flag=True,
        fairness_metrics={'dp_diff': 0.08},
        prediction_confidence=0.55,
    )

    action = {'description': 'Order labs', 'tool': 'labs'}
    result = governor.review_action(action, state)
    assert len(result['warnings']) > 0  # Should have fairness + confidence + high risk warnings
    print("  safety_governor: PASSED")


def test_explanation_formatter():
    """Test explanation formatter."""
    from pillar3_explainability.explanation_formatter import format_for_agent

    shap_result = {
        'top_k_features': [('age', 0.15, 'increases risk'), ('los', 0.1, 'increases risk')]
    }
    cf_result = {
        'counterfactual_found': True,
        'narrative': 'If LOS reduced to 3 days, prediction changes.',
        'changes': {'los': (10, 3)},
    }

    result = format_for_agent(shap_result, cf_result, "IF age > 70 THEN HIGH RISK")
    assert 'SHAP' in result['narrative']
    assert 'Counterfactual' in result['narrative']
    print("  explanation_formatter: PASSED")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("Running 4-Pillar Integration Tests")
    print("="*60 + "\n")

    tests = [
        test_feature_engineering,
        test_adversarial_lstm,
        test_calibrator,
        test_ensemble,
        test_fairness_metrics,
        test_bias_monitor,
        test_shap_explainer,
        test_surrogate_rules,
        test_patient_state,
        test_safety_governor,
        test_explanation_formatter,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"  {test.__name__}: FAILED - {e}")
            failed += 1

    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)} tests")
    print("="*60)
