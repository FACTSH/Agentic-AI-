"""JSON file store for dashboard data."""
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RUNS_DIR = DATA_DIR / "runs"
PATIENTS_FILE = DATA_DIR / "patients.json"


def _ensure_dirs():
    RUNS_DIR.mkdir(parents=True, exist_ok=True)


class NumpyEncoder(json.JSONEncoder):
    """Handle numpy types in JSON serialization."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


def save_run(snapshot: dict, result: dict) -> str:
    """Save a run to disk. Returns run_id."""
    _ensure_dirs()
    subject_id = snapshot.get("subject_id", 0)
    hadm_id = snapshot.get("hadm_id", 0)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{subject_id}_{hadm_id}_{ts}"

    run_data = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "subject_id": subject_id,
        "hadm_id": hadm_id,
        "snapshot": snapshot,
        "result": result,
    }

    filepath = RUNS_DIR / f"{run_id}.json"
    # Atomic write
    fd, tmp_path = tempfile.mkstemp(dir=RUNS_DIR, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(run_data, f, indent=2, cls=NumpyEncoder)
        os.replace(tmp_path, filepath)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise

    # Update patient index
    _update_patient_index(run_data)
    return run_id


def _update_patient_index(run_data: dict):
    """Update patients.json with latest run info per patient."""
    patients = {}
    if PATIENTS_FILE.exists():
        try:
            patients = json.loads(PATIENTS_FILE.read_text())
        except (json.JSONDecodeError, OSError):
            patients = {}

    key = f"{run_data['subject_id']}_{run_data['hadm_id']}"
    snapshot = run_data.get("snapshot", {})
    result = run_data.get("result", {})

    patients[key] = {
        "subject_id": run_data["subject_id"],
        "hadm_id": run_data["hadm_id"],
        "age": snapshot.get("age"),
        "gender": snapshot.get("gender"),
        "admission_type": snapshot.get("admission_type"),
        "mortality_probability": result.get("mortality_probability"),
        "risk_category": result.get("risk_category"),
        "fairness_flag": result.get("fairness_flag"),
        "vitals": snapshot.get("vitals"),
        "run_id": run_data["run_id"],
        "timestamp": run_data["timestamp"],
    }

    fd, tmp_path = tempfile.mkstemp(dir=DATA_DIR, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(patients, f, indent=2, cls=NumpyEncoder)
        os.replace(tmp_path, PATIENTS_FILE)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def list_patients() -> list[dict]:
    """Return list of patients with their latest run summary."""
    if not PATIENTS_FILE.exists():
        return []
    try:
        patients = json.loads(PATIENTS_FILE.read_text())
        return list(patients.values())
    except (json.JSONDecodeError, OSError):
        return []


def get_patient_runs(subject_id: int, hadm_id: int) -> list[dict]:
    """Return all runs for a specific patient admission."""
    _ensure_dirs()
    prefix = f"{subject_id}_{hadm_id}_"
    runs = []
    for f in sorted(RUNS_DIR.glob(f"{prefix}*.json"), reverse=True):
        try:
            data = json.loads(f.read_text())
            runs.append({
                "run_id": data["run_id"],
                "timestamp": data["timestamp"],
                "mortality_probability": data.get("result", {}).get("mortality_probability"),
                "risk_category": data.get("result", {}).get("risk_category"),
            })
        except (json.JSONDecodeError, OSError, KeyError):
            continue
    return runs


def get_run(run_id: str) -> dict | None:
    """Read a single run file."""
    _ensure_dirs()
    filepath = RUNS_DIR / f"{run_id}.json"
    if not filepath.exists():
        return None
    try:
        return json.loads(filepath.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def get_ward_stats() -> dict:
    """Aggregate stats across all patients."""
    patients = list_patients()
    total = len(patients)
    mortalities = [
        p["mortality_probability"]
        for p in patients
        if p.get("mortality_probability") is not None
    ]
    high_risk = sum(
        1 for p in patients
        if p.get("risk_category") in ("high", "very_high")
    )
    fairness_flags = sum(
        1 for p in patients if p.get("fairness_flag")
    )

    # Count total runs
    _ensure_dirs()
    total_runs = len(list(RUNS_DIR.glob("*.json")))

    return {
        "total_patients": total,
        "total_runs": total_runs,
        "high_risk_count": high_risk,
        "avg_mortality": sum(mortalities) / len(mortalities) if mortalities else None,
        "fairness_flags": fairness_flags,
    }
