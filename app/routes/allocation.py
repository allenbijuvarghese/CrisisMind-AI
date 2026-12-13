from typing import Optional, List, Dict, Any
from fastapi import APIRouter, Depends, Query, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel

from app.database import get_db
from app.services.dataset_importer import (
    get_dataset_summary,
    get_sample_incidents,
    import_fleet_resources,
    import_hazard_zones
)
from app.services.seed_data import seed_statewide_dataset
from app.services.allocation_evaluator import AllocationBenchmarkEvaluator
from app.schemas.report import ReportCreate
from app.routes.reports import create_report

from app.services.terminal_logger import log_benchmark_summary

router = APIRouter(prefix="/api/allocation", tags=["Resource Allocation Benchmarks"])
evaluator = AllocationBenchmarkEvaluator()

class SimulateDatasetIncidentRequest(BaseModel):
    incident_id: Optional[str] = None
    district_or_town: Optional[str] = None
    disaster_type: Optional[str] = None

@router.get("/summary", summary="Inspect allocation datasets status and row counts")
def get_datasets_overview():
    """Returns row counts and metadata for all CSV files in data/ folder."""
    return get_dataset_summary()

@router.get("/benchmark", summary="Run comparative AI resource allocation benchmark")
def run_allocation_benchmark(sample_size: int = Query(100, ge=10, le=500)):
    """
    Evaluates CrisisMind AI's ResourceAllocationAgent against
    the statewide allocation ground truth benchmark dataset (data/allocation_results.csv).
    """
    results = evaluator.run_benchmark(sample_size=sample_size)
    try:
        log_benchmark_summary(results)
    except Exception as e:
        print(f"[Terminal Logger Notice]: {e}")
    return results

@router.post("/seed", summary="Import 500 fleet resources and 250 hazard zones from data/")
def seed_datasets(force: bool = Query(False), db: Session = Depends(get_db)):
    """Imports or refreshes statewide resources and hazard zones into SQLite."""
    return seed_statewide_dataset(db, force=force)

@router.get("/sample-incidents", summary="Fetch sample realistic incidents from data/incidents.csv")
def sample_incidents(
    limit: int = 15,
    district: Optional[str] = None,
    disaster_type: Optional[str] = None
):
    """Returns real Kerala disaster incidents from the 5,000 incident dataset."""
    return get_sample_incidents(limit=limit, district=district, disaster_type=disaster_type)

@router.post("/simulate-from-dataset", summary="Simulate an incident directly from data/incidents.csv")
def simulate_from_dataset(req: SimulateDatasetIncidentRequest, db: Session = Depends(get_db)):
    """
    Picks a realistic emergency incident from data/incidents.csv and feeds it
    directly into the 6-agent autonomous triage pipeline.
    """
    incidents = get_sample_incidents(
        limit=50,
        district=req.district_or_town,
        disaster_type=req.disaster_type
    )
    if not incidents:
        raise HTTPException(status_code=404, detail="No matching incident scenarios found in data/incidents.csv")

    target_inc = None
    if req.incident_id:
        for inc in incidents:
            if inc["incident_id"] == req.incident_id:
                target_inc = inc
                break
    if not target_inc:
        target_inc = incidents[0]

    rep_in = ReportCreate(
        description=f"[{target_inc['district_or_town']}]: {target_inc['description']}",
        disaster_type=target_inc["disaster_type"],
        latitude=target_inc["latitude"],
        longitude=target_inc["longitude"],
        incident_id=target_inc["incident_id"]
    )

    created_report = create_report(report_in=rep_in, db=db)
    return {
        "status": "success",
        "dataset_incident_id": target_inc["incident_id"],
        "district_or_town": target_inc["district_or_town"],
        "report_id": created_report.id,
        "disaster_type": created_report.disaster_type,
        "severity": created_report.severity,
        "priority": created_report.priority,
        "assigned_resource_id": created_report.assigned_resource_id
    }
