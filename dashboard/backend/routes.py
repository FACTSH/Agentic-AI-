"""FastAPI route definitions for dashboard API."""
from fastapi import APIRouter, HTTPException

from . import store

router = APIRouter(prefix="/api")


@router.get("/patients")
def get_patients():
    """List all patients with latest run summary."""
    return store.list_patients()


@router.get("/patients/{subject_id}/{hadm_id}/runs")
def get_patient_runs(subject_id: int, hadm_id: int):
    """Get run history for a specific patient admission."""
    return store.get_patient_runs(subject_id, hadm_id)


@router.get("/runs/{run_id}")
def get_run(run_id: str):
    """Get full detail of a single run."""
    data = store.get_run(run_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return data


@router.get("/stats")
def get_stats():
    """Get ward aggregate statistics."""
    return store.get_ward_stats()
