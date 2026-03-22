"""Pydantic response schemas for dashboard API."""
from pydantic import BaseModel
from typing import Optional


class PatientSummary(BaseModel):
    subject_id: int
    hadm_id: int
    age: Optional[int] = None
    gender: Optional[str] = None
    admission_type: Optional[str] = None
    mortality_probability: Optional[float] = None
    risk_category: Optional[str] = None
    fairness_flag: Optional[bool] = None
    vitals: Optional[dict] = None
    run_id: Optional[str] = None
    timestamp: Optional[str] = None


class RunDetail(BaseModel):
    run_id: str
    timestamp: str
    subject_id: int
    hadm_id: int
    snapshot: dict
    result: dict


class WardStats(BaseModel):
    total_patients: int
    total_runs: int
    high_risk_count: int
    avg_mortality: Optional[float] = None
    fairness_flags: int
