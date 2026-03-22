import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from typing import Dict, Optional, List


NUMERIC_COLS = ["age", "is_male", "los_days", "admit_hour", "admit_weekday"]
CATEGORICAL_COLS = ["ADMISSION_TYPE", "INSURANCE"]
FEATURE_COLUMNS = NUMERIC_COLS + CATEGORICAL_COLS


class UnifiedFeatureExtractor:
    """Extracts and preprocesses features from MIMIC-III data for ML models.

    Supports both the 10K Kaggle dataset and the PhysioNet demo dataset.
    """

    def __init__(self):
        self.patients = None
        self.admissions = None
        self.notes = None
        self.preprocessor = None
        self._data_loaded = False

    def load_data(self, data_dir: str):
        """Load PATIENTS, ADMISSIONS, and optionally NOTEEVENTS CSVs.

        Auto-detects 10K Kaggle format (subdirectories with _random/_sorted suffixes)
        vs PhysioNet demo format (flat directory with standard names).
        """
        # Detect format: Kaggle 10K has subdirectories (PATIENTS/, ADMISSIONS/)
        # PhysioNet demo has flat CSVs (PATIENTS.csv, ADMISSIONS.csv)
        patients_subdir = os.path.join(data_dir, "PATIENTS")
        if os.path.isdir(patients_subdir):
            # Kaggle 10K format: subdirectories with _random/_sorted CSVs
            self.patients = self._load_kaggle_table(data_dir, "PATIENTS")
            self.admissions = self._load_kaggle_table(data_dir, "ADMISSIONS")
            self.notes = self._load_kaggle_table(data_dir, "NOTEEVENTS")
        else:
            # PhysioNet demo format: flat CSVs
            self.patients = pd.read_csv(os.path.join(data_dir, "PATIENTS.csv"), low_memory=False)
            self.admissions = pd.read_csv(os.path.join(data_dir, "ADMISSIONS.csv"), low_memory=False)
            notes_path = os.path.join(data_dir, "NOTEEVENTS.csv")
            if os.path.exists(notes_path):
                self.notes = pd.read_csv(notes_path, low_memory=False)
                if self.notes.empty or len(self.notes) == 0:
                    self.notes = None

        # Standardize column names to uppercase
        for df_attr in ['patients', 'admissions', 'notes']:
            df = getattr(self, df_attr)
            if df is not None:
                df.columns = df.columns.str.upper()
                setattr(self, df_attr, df)

        self._data_loaded = True
        n_patients = len(self.patients) if self.patients is not None else 0
        n_admissions = len(self.admissions) if self.admissions is not None else 0
        has_notes = self.notes is not None and len(self.notes) > 0
        print(f"Loaded {n_patients} patients, {n_admissions} admissions, notes={'yes' if has_notes else 'no'}")
        return self

    def _load_kaggle_table(self, base_dir: str, table_name: str) -> Optional[pd.DataFrame]:
        """Load a table from the Kaggle 10K directory structure."""
        table_dir = os.path.join(base_dir, table_name)
        if not os.path.isdir(table_dir):
            return None
        csv_files = [f for f in os.listdir(table_dir) if f.endswith('.csv')]
        if not csv_files:
            return None
        csv_path = os.path.join(table_dir, csv_files[0])
        return pd.read_csv(csv_path, low_memory=False)

    def build_dataset(self) -> pd.DataFrame:
        """Build the full feature dataset from loaded tables.

        Returns a DataFrame with feature_columns + ['mortality', 'SUBJECT_ID', 'HADM_ID'].
        """
        data = self.admissions.merge(self.patients, on="SUBJECT_ID", how="left")

        data["ADMITTIME"] = pd.to_datetime(data["ADMITTIME"], errors="coerce")
        data["DISCHTIME"] = pd.to_datetime(data["DISCHTIME"], errors="coerce")
        data["DOB"] = pd.to_datetime(data["DOB"], errors="coerce")

        # Age (year-based, matching notebook convention)
        data["age"] = data["ADMITTIME"].dt.year - data["DOB"].dt.year
        data.loc[(data["age"] < 0) | (data["age"] > 120), "age"] = np.nan
        data["age"] = data["age"].fillna(data["age"].median())

        data["is_male"] = (data["GENDER"] == "M").astype(int)

        data["los_days"] = (data["DISCHTIME"] - data["ADMITTIME"]).dt.total_seconds() / (3600 * 24)
        data["los_days"] = data["los_days"].fillna(data["los_days"].median())

        data["admit_hour"] = data["ADMITTIME"].dt.hour.fillna(-1).astype(int)
        data["admit_weekday"] = data["ADMITTIME"].dt.weekday.fillna(-1).astype(int)

        data["ADMISSION_TYPE"] = data["ADMISSION_TYPE"].fillna("UNKNOWN").astype(str)
        data["INSURANCE"] = data["INSURANCE"].fillna("UNKNOWN").astype(str)

        data["mortality"] = data["HOSPITAL_EXPIRE_FLAG"].astype(int)

        return data[FEATURE_COLUMNS + ["mortality", "SUBJECT_ID", "HADM_ID"]].dropna(
            subset=FEATURE_COLUMNS + ["mortality"]
        )

    def extract_tabular_features(self, subject_id: int, hadm_id: int) -> Optional[Dict]:
        """Extract the 7 raw tabular features for a single patient admission."""
        if not self._data_loaded:
            return None

        adm = self.admissions[self.admissions["HADM_ID"] == hadm_id]
        if adm.empty:
            return None
        adm = adm.iloc[0]

        pat = self.patients[self.patients["SUBJECT_ID"] == subject_id]
        if pat.empty:
            return None
        pat = pat.iloc[0]

        admit_time = pd.to_datetime(adm["ADMITTIME"], errors="coerce")
        disch_time = pd.to_datetime(adm["DISCHTIME"], errors="coerce")
        dob = pd.to_datetime(pat["DOB"], errors="coerce")

        age = admit_time.year - dob.year if pd.notna(admit_time) and pd.notna(dob) else 65
        if age < 0 or age > 120:
            age = 65

        is_male = 1 if pat.get("GENDER", "") == "M" else 0

        if pd.notna(admit_time) and pd.notna(disch_time):
            los_days = (disch_time - admit_time).total_seconds() / (3600 * 24)
        else:
            los_days = 5.0  # median fallback

        admit_hour = admit_time.hour if pd.notna(admit_time) else 12
        admit_weekday = admit_time.weekday() if pd.notna(admit_time) else 3

        return {
            "age": float(age),
            "is_male": int(is_male),
            "los_days": float(los_days),
            "admit_hour": int(admit_hour),
            "admit_weekday": int(admit_weekday),
            "ADMISSION_TYPE": str(adm.get("ADMISSION_TYPE", "UNKNOWN")),
            "INSURANCE": str(adm.get("INSURANCE", "UNKNOWN")),
        }

    def extract_clinical_notes(self, hadm_id: int) -> Optional[str]:
        """Extract clinical notes for an admission. Returns None if unavailable."""
        if self.notes is None or self.notes.empty:
            return None

        hadm_str = str(int(hadm_id))
        notes_col = "HADM_ID"
        patient_notes = self.notes[
            self.notes[notes_col].astype(str).str.replace(".0", "", regex=False) == hadm_str
        ]

        if patient_notes.empty:
            return None

        texts = patient_notes["TEXT"].dropna().astype(str).tolist()
        if not texts:
            return None

        # Concatenate and truncate to reasonable length
        combined = " ".join(texts).replace("\n", " ")
        return combined[:10000]

    def fit_preprocessor(self, X_df: pd.DataFrame):
        """Fit the ColumnTransformer on training data."""
        self.preprocessor = ColumnTransformer([
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS)
        ])
        self.preprocessor.fit(X_df[FEATURE_COLUMNS])
        return self

    def transform(self, features: Dict) -> np.ndarray:
        """Transform a single patient's raw features dict into the preprocessed vector."""
        if self.preprocessor is None:
            raise RuntimeError("Preprocessor not fitted. Call fit_preprocessor first.")
        df = pd.DataFrame([features])
        return self.preprocessor.transform(df[FEATURE_COLUMNS])

    def transform_batch(self, X_df: pd.DataFrame) -> np.ndarray:
        """Transform a batch DataFrame into preprocessed array."""
        if self.preprocessor is None:
            raise RuntimeError("Preprocessor not fitted. Call fit_preprocessor first.")
        return self.preprocessor.transform(X_df[FEATURE_COLUMNS])

    def save(self, path: str):
        """Save the fitted preprocessor."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        joblib.dump(self.preprocessor, path)

    def load_preprocessor(self, path: str):
        """Load a fitted preprocessor."""
        self.preprocessor = joblib.load(path)
        return self
