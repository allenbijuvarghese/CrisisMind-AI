import os
import uuid
import shutil
from datetime import datetime
from typing import List, Optional, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, Query, UploadFile, File
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.database import get_db
from app.models.report import EmergencyReport
from app.models.resource import RescueResource, HazardZone
from app.schemas.report import ReportCreate, ReportStatusUpdate, ReportResponse
from app.agents.orchestrator import MultiAgentOrchestrator

router = APIRouter(prefix="/api/reports", tags=["Emergency Reports"])
orchestrator = MultiAgentOrchestrator()
UPLOAD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "static", "uploads"))

@router.post("", response_model=ReportResponse, summary="Submit a citizen emergency incident report")
def create_report(
    report_in: ReportCreate,
    db: Session = Depends(get_db)
):
    """
    Submits an emergency report, triggers the autonomous multi-agent pipeline
    (Classification, Verification, Severity, Priority, Resource Allocation, and Route Planning),
    and records full explainability logs.
    """
    # Fetch existing active reports, available resources, and hazards for contextual agent reasoning
    existing_reports = db.query(EmergencyReport).filter(EmergencyReport.status != "Resolved").all()
    available_resources = db.query(RescueResource).all()
    hazards = db.query(HazardZone).filter(HazardZone.is_active == 1).all()

    # Run multi-agent assessment
    agent_decision = orchestrator.process_incident(
        description=report_in.description,
        disaster_type=report_in.disaster_type,
        latitude=report_in.latitude,
        longitude=report_in.longitude,
        existing_reports=existing_reports,
        available_resources=available_resources,
        hazards=hazards,
        incident_id=report_in.incident_id,
        image_url=report_in.image_url
    )

    db_report = EmergencyReport(
        description=report_in.description,
        disaster_type=agent_decision["disaster_type"],
        latitude=report_in.latitude,
        longitude=report_in.longitude,
        severity=agent_decision["severity"],
        priority=agent_decision["priority"],
        status="Pending", # Initial state for incoming reports in triage workflow
        analysis_notes=agent_decision["analysis_notes"],
        duplicate_of_id=agent_decision["duplicate_of_id"],
        is_fake=agent_decision["is_fake"],
        verification_score=agent_decision["verification_score"],
        assigned_resource_id=agent_decision["recommended_resource_id"],
        agent_logs=agent_decision["agent_logs"],
        route_info=agent_decision["route_info"],
        image_url=report_in.image_url,
        incident_id=report_in.incident_id,
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow()
    )

    db.add(db_report)
    db.commit()
    db.refresh(db_report)

    # Automatically generate standardized tracking ID if not explicitly provided
    if not db_report.incident_id:
        db_report.incident_id = f"INC{db_report.id:05d}"
        db.commit()
        db.refresh(db_report)

    return db_report


@router.get("", response_model=List[ReportResponse], summary="List all emergency incident reports")
def get_reports(
    status: Optional[str] = None,
    severity: Optional[str] = None,
    disaster_type: Optional[str] = None,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    """Retrieves all reports with optional filtering."""
    if hasattr(limit, "default"):
        limit = 100
    else:
        try:
            limit = int(limit)
        except (ValueError, TypeError):
            limit = 100

    query = db.query(EmergencyReport)
    if status and not hasattr(status, "default"):
        query = query.filter(EmergencyReport.status == status)
    if severity and not hasattr(severity, "default"):
        query = query.filter(EmergencyReport.severity == severity)
    if disaster_type and not hasattr(disaster_type, "default"):
        query = query.filter(EmergencyReport.disaster_type == disaster_type)

    return query.order_by(EmergencyReport.created_at.desc()).limit(limit).all()


@router.get("/stats/summary", summary="Retrieve aggregate emergency statistics")
def get_report_stats(db: Session = Depends(get_db)):
    """Computes real-time situational awareness statistics for dashboard widgets."""
    total = db.query(EmergencyReport).count()
    
    # By status
    status_counts = dict(
        db.query(EmergencyReport.status, func.count(EmergencyReport.id))
        .group_by(EmergencyReport.status)
        .all()
    )

    # By severity
    severity_counts = dict(
        db.query(EmergencyReport.severity, func.count(EmergencyReport.id))
        .group_by(EmergencyReport.severity)
        .all()
    )

    # By disaster type
    disaster_counts = dict(
        db.query(EmergencyReport.disaster_type, func.count(EmergencyReport.id))
        .group_by(EmergencyReport.disaster_type)
        .all()
    )

    # By priority
    priority_counts = dict(
        db.query(EmergencyReport.priority, func.count(EmergencyReport.id))
        .group_by(EmergencyReport.priority)
        .all()
    )

    return {
        "total_reports": total,
        "by_status": status_counts,
        "by_severity": severity_counts,
        "by_disaster_type": disaster_counts,
        "by_priority": priority_counts,
        "critical_pending": db.query(EmergencyReport).filter(
            EmergencyReport.severity == "Critical",
            EmergencyReport.status.in_(["Pending", "Verified"])
        ).count()
    }


@router.get("/{report_id}", response_model=ReportResponse, summary="Get single report details")
def get_report_by_id(report_id: int, db: Session = Depends(get_db)):
    """Fetches full details of a specific emergency report."""
    report = db.query(EmergencyReport).filter(EmergencyReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail=f"Emergency report #{report_id} not found")
    return report


@router.patch("/{report_id}/status", response_model=ReportResponse, summary="Update emergency incident lifecycle status")
def update_report_status(
    report_id: int,
    status_update: ReportStatusUpdate,
    db: Session = Depends(get_db)
):
    """
    Updates incident status (Pending, Verified, Dispatched, Resolved, Rejected).
    If dispatched, also updates the status of the associated rescue resource.
    """
    report = db.query(EmergencyReport).filter(EmergencyReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail=f"Emergency report #{report_id} not found")

    report.status = status_update.status
    if status_update.assigned_resource_id is not None:
        report.assigned_resource_id = status_update.assigned_resource_id

    if status_update.notes:
        report.analysis_notes = (report.analysis_notes or "") + f"\n[Status Update]: {status_update.notes}"

    # If status is Dispatched and resource is assigned, update resource status
    if status_update.status == "Dispatched" and report.assigned_resource_id:
        res = db.query(RescueResource).filter(RescueResource.id == report.assigned_resource_id).first()
        if res:
            res.status = "Dispatched"
            res.current_incident_id = report.id
    elif status_update.status == "Resolved" and report.assigned_resource_id:
        res = db.query(RescueResource).filter(RescueResource.id == report.assigned_resource_id).first()
        if res and res.current_incident_id == report.id:
            res.status = "Available"
            res.current_incident_id = None

    report.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(report)
    return report


@router.post("/{report_id}/re-triage", summary="Re-run Multi-Agent AI assessment on report")
def retriage_report(report_id: int, db: Session = Depends(get_db)):
    """Re-executes multi-agent evaluation on an incident with latest contextual state."""
    report = db.query(EmergencyReport).filter(EmergencyReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail=f"Report #{report_id} not found")

    existing_reports = db.query(EmergencyReport).filter(
        EmergencyReport.id != report_id,
        EmergencyReport.status != "Resolved"
    ).all()
    available_resources = db.query(RescueResource).all()
    hazards = db.query(HazardZone).filter(HazardZone.is_active == 1).all()

    decision = orchestrator.process_incident(
        description=report.description,
        disaster_type=report.disaster_type,
        latitude=report.latitude,
        longitude=report.longitude,
        existing_reports=existing_reports,
        available_resources=available_resources,
        hazards=hazards
    )

    report.disaster_type = decision["disaster_type"]
    report.severity = decision["severity"]
    report.priority = decision["priority"]
    report.analysis_notes = decision["analysis_notes"]
    report.duplicate_of_id = decision["duplicate_of_id"]
    report.is_fake = decision["is_fake"]
    report.verification_score = decision["verification_score"]
    report.assigned_resource_id = decision["recommended_resource_id"]
    report.agent_logs = decision["agent_logs"]
    report.route_info = decision["route_info"]
    report.updated_at = datetime.utcnow()

    db.commit()
    db.refresh(report)
    return report


@router.delete("/{report_id}", summary="Delete an emergency report")
def delete_report(report_id: int, db: Session = Depends(get_db)):
    """Deletes an incident report."""
    report = db.query(EmergencyReport).filter(EmergencyReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail=f"Report #{report_id} not found")
    db.delete(report)
    db.commit()
    return {"message": f"Report #{report_id} deleted successfully"}


@router.post("/upload-image", summary="Upload eyewitness incident photo evidence")
async def upload_incident_image(file: UploadFile = File(...)):
    """Uploads an eyewitness incident photo file and returns the static asset URL."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are allowed (JPEG, PNG, WEBP, etc.)")
    
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    ext = os.path.splitext(file.filename or "")[1].lower()
    if not ext:
        ext = ".jpg"
    safe_name = f"evidence_{uuid.uuid4().hex[:12]}{ext}"
    dest_path = os.path.join(UPLOAD_DIR, safe_name)
    
    with open(dest_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Autonomous Computer Vision Analysis
    vision_result = None
    try:
        from app.services.image_classifier import DisasterImageClassifier
        from app.services.terminal_logger import log_image_classification
        classifier = DisasterImageClassifier()
        vision_result = classifier.classify_image(dest_path)
        log_image_classification(vision_result)
    except Exception as e:
        print(f"[Vision AI Notice]: {e}")
        
    return {
        "image_url": f"/static/uploads/{safe_name}",
        "filename": safe_name,
        "content_type": file.content_type,
        "message": "Eyewitness photo uploaded successfully",
        "vision_analysis": vision_result
    }
