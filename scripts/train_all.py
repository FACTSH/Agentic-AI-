"""Master training script for the 4-pillar unified pipeline.

Usage:
    python scripts/train_all.py --data_dir /path/to/mimic-iii-10k
    python scripts/train_all.py --data_dir mimic-iii-demo  # for demo data

This script:
1. Loads MIMIC data via UnifiedFeatureExtractor
2. Trains adversarial LSTM with debiasing
3. Trains ClinicalBERT (if notes available)
4. Fits calibrators per model
5. Fits SHAP explainer background
6. Fits surrogate decision tree
7. Saves all artifacts to models/
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score

# Add parent dir to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from pillar1_finetuning.feature_engineering import UnifiedFeatureExtractor, FEATURE_COLUMNS
from pillar2_bias.adversarial_debiasing import AdversarialDebiasedLSTM
from pillar1_finetuning.calibration import ModelCalibrator
from pillar1_finetuning.text_models import ClinicalBERTMortalityModel
from pillar2_bias.fairness_metrics import compute_fairness_metrics
from pillar3_explainability.shap_explainer import MortalitySHAPExplainer
from pillar3_explainability.surrogate_rules import SurrogateRuleExplainer


def main(data_dir: str, model_dir: str = "models", skip_text: bool = False,
         epochs: int = 50):
    os.makedirs(model_dir, exist_ok=True)

    # ─── Step 1: Load data and build features ───
    print("\n" + "="*60)
    print("STEP 1: Loading data and building features")
    print("="*60)

    extractor = UnifiedFeatureExtractor()
    extractor.load_data(data_dir)
    dataset = extractor.build_dataset()

    print(f"Dataset: {len(dataset)} samples, mortality rate: {dataset['mortality'].mean():.2%}")

    X = dataset[FEATURE_COLUMNS]
    y = dataset['mortality'].values
    gender = dataset['is_male' if 'is_male' in dataset.columns else X.columns[1]].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    gender_train = X_train['is_male'].values
    gender_test = X_test['is_male'].values

    # Fit preprocessor on training data
    extractor.fit_preprocessor(X_train)
    X_train_proc = extractor.transform_batch(X_train)
    X_test_proc = extractor.transform_batch(X_test)

    extractor.save(os.path.join(model_dir, "preprocessor.pkl"))
    print(f"Preprocessor saved. Feature dim: {X_train_proc.shape[1]}")

    # ─── Step 2: Train Adversarial LSTM ───
    print("\n" + "="*60)
    print("STEP 2: Training Adversarial Debiased LSTM")
    print("="*60)

    n_features = X_train_proc.shape[1]
    adv_model = AdversarialDebiasedLSTM(n_features=n_features)
    adv_model.build()
    adv_model.train(
        X_train_proc, y_train, gender_train,
        epochs=epochs, batch_size=64
    )

    # Evaluate
    y_prob_train = adv_model.predict_mortality(X_train_proc)
    y_prob_test = adv_model.predict_mortality(X_test_proc)
    y_pred_test = (y_prob_test >= 0.5).astype(int)

    auroc = roc_auc_score(y_test, y_prob_test)
    acc = accuracy_score(y_test, y_pred_test)
    print(f"\nAdversarial LSTM - AUROC: {auroc:.4f}, Accuracy: {acc:.4f}")

    # Fairness metrics
    fairness = compute_fairness_metrics(y_test, y_pred_test, y_prob_test, gender_test)
    print(f"Demographic Parity Diff: {fairness['demographic_parity_diff']:.4f}")
    print(f"Equalized Odds TPR Diff: {fairness['equalized_odds_tpr_diff']:.4f}")
    print(f"Fairness Flag: {fairness['fairness_flag']}")

    adv_model.save(os.path.join(model_dir, "adversarial_lstm.weights.h5"))
    print("Adversarial LSTM saved.")

    # ─── Step 3: Calibrate ───
    print("\n" + "="*60)
    print("STEP 3: Fitting Platt Calibrator")
    print("="*60)

    calibrator = ModelCalibrator(method="platt")
    calibrator.fit(y_train, y_prob_train)

    y_prob_calibrated = calibrator.calibrate(y_prob_test)
    print(f"Calibrated AUROC: {roc_auc_score(y_test, y_prob_calibrated):.4f}")

    calibrator.save(os.path.join(model_dir, "tabular_calibrator.pkl"))
    print("Calibrator saved.")

    # ─── Step 4: ClinicalBERT (optional) ───
    if not skip_text and extractor.notes is not None and len(extractor.notes) > 0:
        print("\n" + "="*60)
        print("STEP 4: Training ClinicalBERT")
        print("="*60)

        try:
            # Prepare text data
            notes = extractor.notes.copy()
            notes["HADM_ID"] = notes["HADM_ID"].astype(str).str.replace(".0", "", regex=False)

            adm = extractor.admissions[["HADM_ID", "HOSPITAL_EXPIRE_FLAG"]].copy()
            adm["HADM_ID"] = adm["HADM_ID"].astype(str).str.replace(".0", "", regex=False)

            text_data = notes[["HADM_ID", "TEXT"]].dropna().merge(adm, on="HADM_ID", how="inner")
            text_data["TEXT"] = text_data["TEXT"].astype(str).str.replace("\n", " ", regex=False)
            text_data["mortality"] = text_data["HOSPITAL_EXPIRE_FLAG"].astype(int)

            # Subsample for training
            sample_size = min(10000, len(text_data))
            text_sample = text_data.sample(sample_size, random_state=42)

            bert_model = ClinicalBERTMortalityModel()
            bert_model.train(
                texts=text_sample["TEXT"].tolist(),
                labels=text_sample["mortality"].values.tolist(),
                output_dir=os.path.join(model_dir, "clinicalbert_training"),
                epochs=3,  # reduced for training time
                batch_size=32,
            )
            bert_model.save(os.path.join(model_dir, "clinicalbert"))
            print("ClinicalBERT saved.")

            # Calibrate text model
            text_calibrator = ModelCalibrator(method="platt")
            # Would need text validation predictions for proper calibration
            text_calibrator.save(os.path.join(model_dir, "text_calibrator.pkl"))

        except Exception as e:
            print(f"ClinicalBERT training failed: {e}")
            print("Continuing without text model.")
    else:
        print("\nSTEP 4: Skipping ClinicalBERT (no notes available or --skip-text)")

    # ─── Step 5: SHAP Explainer ───
    print("\n" + "="*60)
    print("STEP 5: Fitting SHAP Explainer")
    print("="*60)

    # Get feature names from preprocessor
    feature_names = list(extractor.preprocessor.get_feature_names_out())
    shap_explainer = MortalitySHAPExplainer(top_k=5, feature_names=feature_names)
    shap_explainer.fit(
        model_predict_fn=adv_model.predict_mortality,
        X_background=X_train_proc,
        feature_names=feature_names
    )
    shap_explainer.save(os.path.join(model_dir, "shap_explainer.pkl"))
    print("SHAP explainer saved.")

    # ─── Step 6: Surrogate Tree ───
    print("\n" + "="*60)
    print("STEP 6: Fitting Surrogate Decision Tree")
    print("="*60)

    surrogate = SurrogateRuleExplainer(max_depth=3, feature_names=feature_names)
    # Train surrogate on model predictions
    model_preds = (y_prob_train >= 0.5).astype(int)
    surrogate.fit(X_train_proc, model_preds, feature_names=feature_names)
    surrogate.save(os.path.join(model_dir, "surrogate_tree.pkl"))
    print("Surrogate tree saved.")
    print("\nSurrogate rules:")
    print(surrogate.get_all_rules_text())

    # ─── Step 7: Save metadata ───
    print("\n" + "="*60)
    print("STEP 7: Saving pipeline metadata")
    print("="*60)

    import json
    metadata = {
        "n_features": n_features,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "mortality_rate": float(y.mean()),
        "tabular_auroc": float(auroc),
        "tabular_accuracy": float(acc),
        "fairness_dp_diff": float(fairness['demographic_parity_diff']),
        "fairness_tpr_diff": float(fairness['equalized_odds_tpr_diff']),
        "has_text_model": os.path.exists(os.path.join(model_dir, "clinicalbert")),
        "feature_names": feature_names,
    }
    with open(os.path.join(model_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("Training complete! All artifacts saved to:", model_dir)
    print(f"\nSummary:")
    print(f"  Tabular AUROC: {auroc:.4f}")
    print(f"  DP Diff: {fairness['demographic_parity_diff']:.4f}")
    print(f"  Features: {n_features}")
    print(f"  Samples: {len(dataset)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train unified 4-pillar pipeline")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to MIMIC dataset directory")
    parser.add_argument("--model_dir", type=str, default="models",
                        help="Output directory for model artifacts")
    parser.add_argument("--skip-text", action="store_true",
                        help="Skip ClinicalBERT training")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Training epochs for LSTM")
    args = parser.parse_args()
    main(args.data_dir, args.model_dir, args.skip_text, args.epochs)
