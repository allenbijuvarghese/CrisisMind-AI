from datetime import datetime
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from pydantic import BaseModel

from app.database import get_db
from app.models.resource import RescueResource, HazardZone
from app.models.report import EmergencyReport
from app.schemas.resource import (
    ResourceCreate,
    ResourceStatusUpdate,
    ResourceResponse,
    HazardZoneResponse,
    HazardZoneBase
)
from app.agents.resource_agent import ResourceAllocationAgent
from app.agents.route_agent import RoutePlanningAgent
from app.services.terminal_logger import log_resource_dispatch

router = APIRouter(prefix="/api", tags=["Resources & Hazards"])
resource_agent = ResourceAllocationAgent()
route_agent = RoutePlanningAgent()

class DispatchRequest(BaseModel):
    report_id: int
    resource_id: int

@router.get("/resources", response_model=List[ResourceResponse], summary="List rescue team fleet resources")
def get_resources(
    status: Optional[str] = Query(None, description="Filter by status (Available, Dispatched, etc.)"),
    resource_type: Optional[str] = Query(None, description="Filter by resource type"),
    db: Session = Depends(get_db)
):
    query = db.query(RescueResource)
    if status:
        query = query.filter(RescueResource.status == status)
    if resource_type:
        query = query.filter(RescueResource.resource_type == resource_type)
    return query.all()

@router.post("/resources", response_model=ResourceResponse, summary="Register new rescue resource")
def create_resource(res_in: ResourceCreate, db: Session = Depends(get_db)):
    res = RescueResource(**res_in.dict())
    db.add(res)
    db.commit()
    db.refresh(res)
    return res

@router.patch("/resources/{resource_id}/status", response_model=ResourceResponse, summary="Update resource status")
def update_resource_status(resource_id: int, update_in: ResourceStatusUpdate, db: Session = Depends(get_db)):
    res = db.query(RescueResource).filter(RescueResource.id == resource_id).first()
    if not res:
        raise HTTPException(status_code=404, detail="Resource not found")
    res.status = update_in.status
    if update_in.current_incident_id is not None:
        res.current_incident_id = update_in.current_incident_id
    res.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(res)
    return res

@router.get("/resources/recommend/{report_id}", summary="Get Resource Allocation Agent recommendation for an incident")
def recommend_resource_for_report(report_id: int, db: Session = Depends(get_db)):
    report = db.query(EmergencyReport).filter(EmergencyReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Incident report not found")

    resources = db.query(RescueResource).all()
    hazards = db.query(HazardZone).filter(HazardZone.is_active == 1).all()

    res_result = resource_agent.run({
        "latitude": report.latitude,
        "longitude": report.longitude,
        "predicted_disaster_type": report.disaster_type,
        "available_resources": resources
    })

    route_result = route_agent.run({
        "latitude": report.latitude,
        "longitude": report.longitude,
        "recommended_resource": res_result["output"]["recommended_resource"],
        "hazards": hazards
    })

    return {
        "report_id": report_id,
        "recommendation": res_result["output"],
        "route_plan": route_result["output"]
    }

@router.post("/dispatch", summary="Dispatch rescue team to an incident")
def dispatch_resource(req: DispatchRequest, db: Session = Depends(get_db)):
    report = db.query(EmergencyReport).filter(EmergencyReport.id == req.report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    res = db.query(RescueResource).filter(RescueResource.id == req.resource_id).first()
    if not res:
        raise HTTPException(status_code=404, detail="Resource not found")

    # Update states
    report.status = "Dispatched"
    report.assigned_resource_id = res.id
    report.analysis_notes = (report.analysis_notes or "") + f"\n[Dispatch Action]: Unit '{res.name}' deployed at {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC."
    report.updated_at = datetime.utcnow()

    res.status = "Dispatched"
    res.current_incident_id = report.id
    res.updated_at = datetime.utcnow()

    db.commit()
    db.refresh(report)
    db.refresh(res)

    try:
        log_resource_dispatch(
            resource_name=res.name,
            resource_type=res.resource_type,
            report_id=report.id,
            incident_id=report.incident_id or f"INC{report.id:05d}",
            location_str=f"({report.latitude:.4f}, {report.longitude:.4f})"
        )
    except Exception as e:
        print(f"[Terminal Logger Notice]: {e}")

    return {
        "message": f"Successfully dispatched '{res.name}' to Incident #{report.id}",
        "report": report,
        "resource": res
    }

@router.get("/hazards", response_model=List[HazardZoneResponse], summary="List active hazard zones")
def get_hazards(db: Session = Depends(get_db)):
    return db.query(HazardZone).filter(HazardZone.is_active == 1).all()

@router.post("/hazards", response_model=HazardZoneResponse, summary="Register a hazard zone")
def create_hazard(h_in: HazardZoneBase, db: Session = Depends(get_db)):
    haz = HazardZone(**h_in.dict())
    db.add(haz)
    db.commit()
    db.refresh(haz)
    return haz
