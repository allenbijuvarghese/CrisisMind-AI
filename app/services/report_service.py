"""
CrisisMind AI - Core Emergency Operations Service (Zero-API Direct Execution)
Provides standalone Python business logic for incident submission,
multi-agent triage, resource dispatch, and database interactions.
Uses 100% direct Python function calls with NO HTTP, NO REST APIs, and NO Web Server.
"""

import json
from datetime import datetime
from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models.report import EmergencyReport
from app.models.resource import RescueResource, HazardZone
from app.agents.orchestrator import MultiAgentOrchestrator
from app.agents.resource_agent import ResourceAllocationAgent
from app.agents.route_agent import RoutePlanningAgent
from app.services.terminal_logger import log_resource_dispatch

orchestrator = MultiAgentOrchestrator()
resource_agent = ResourceAllocationAgent()
route_agent = RoutePlanningAgent()


def submit_emergency_report(
    description: str,
    disaster_type: str = "Unspecified",
    latitude: float = 10.115,
    longitude: float = 76.355,
    image_url: Optional[str] = None,
    incident_id: Optional[str] = None,
    db: Optional[Session] = None
) -> EmergencyReport:
    """
    Directly processes an emergency incident through the 6-agent AI core
    and saves the resulting triage assessment into the local SQLite database.
    """
    own_session = False
    if db is None:
        db = SessionLocal()
        own_session = True

    try:
        # Fetch existing context from local database
        existing_reports = db.query(EmergencyReport).filter(EmergencyReport.status != "Resolved").all()
        available_resources = db.query(RescueResource).all()
        hazards = db.query(HazardZone).filter(HazardZone.is_active == 1).all()

        # Execute Multi-Agent Orchestration (Direct Python In-Memory Execution)
        agent_decision = orchestrator.process_incident(
            description=description,
            disaster_type=disaster_type,
            latitude=latitude,
            longitude=longitude,
            existing_reports=existing_reports,
            available_resources=available_resources,
            hazards=hazards,
            incident_id=incident_id
        )

        db_report = EmergencyReport(
            description=description,
            disaster_type=agent_decision["disaster_type"],
            latitude=latitude,
            longitude=longitude,
            severity=agent_decision["severity"],
            priority=agent_decision["priority"],
            status="Pending",
            analysis_notes=agent_decision["analysis_notes"],
            duplicate_of_id=agent_decision["duplicate_of_id"],
            is_fake=agent_decision["is_fake"],
            verification_score=agent_decision["verification_score"],
            assigned_resource_id=agent_decision["recommended_resource_id"],
            agent_logs=agent_decision["agent_logs"],
            route_info=agent_decision["route_info"],
            image_url=image_url,
            incident_id=incident_id,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow()
        )

        db.add(db_report)
        db.commit()
        db.refresh(db_report)

        if not db_report.incident_id:
            db_report.incident_id = f"INC{db_report.id:05d}"
            db.commit()
            db.refresh(db_report)

        return db_report
    finally:
        if own_session:
            db.close()


def get_all_reports(
    status: Optional[str] = None,
    severity: Optional[str] = None,
    disaster_type: Optional[str] = None,
    db: Optional[Session] = None
) -> List[EmergencyReport]:
    """Retrieves all reports stored in local SQLite database with optional filters."""
    own_session = False
    if db is None:
        db = SessionLocal()
        own_session = True

    try:
        query = db.query(EmergencyReport)
        if status:
            query = query.filter(EmergencyReport.status == status)
        if severity:
            query = query.filter(EmergencyReport.severity == severity)
        if disaster_type and disaster_type != "All":
            query = query.filter(EmergencyReport.disaster_type == disaster_type)
        return query.order_by(EmergencyReport.id.desc()).all()
    finally:
        if own_session:
            db.close()


def get_report_by_id(report_id: int, db: Optional[Session] = None) -> Optional[EmergencyReport]:
    """Retrieves a single emergency report by ID."""
    own_session = False
    if db is None:
        db = SessionLocal()
        own_session = True

    try:
        return db.query(EmergencyReport).filter(EmergencyReport.id == report_id).first()
    finally:
        if own_session:
            db.close()


def update_report_status(report_id: int, new_status: str, db: Optional[Session] = None) -> Optional[EmergencyReport]:
    """Updates the response status of an emergency report."""
    own_session = False
    if db is None:
        db = SessionLocal()
        own_session = True

    try:
        rep = db.query(EmergencyReport).filter(EmergencyReport.id == report_id).first()
        if rep:
            rep.status = new_status
            rep.updated_at = datetime.utcnow()
            db.commit()
            db.refresh(rep)
        return rep
    finally:
        if own_session:
            db.close()


def get_all_resources(db: Optional[Session] = None) -> List[RescueResource]:
    """Returns all Kerala rescue fleet units."""
    own_session = False
    if db is None:
        db = SessionLocal()
        own_session = True

    try:
        return db.query(RescueResource).order_by(RescueResource.id.asc()).all()
    finally:
        if own_session:
            db.close()


def get_active_hazards(db: Optional[Session] = None) -> List[HazardZone]:
    """Returns all active hazard corridors."""
    own_session = False
    if db is None:
        db = SessionLocal()
        own_session = True

    try:
        return db.query(HazardZone).filter(HazardZone.is_active == 1).all()
    finally:
        if own_session:
            db.close()


def dispatch_rescue_unit(report_id: int, resource_id: int, db: Optional[Session] = None) -> Dict[str, Any]:
    """
    Directly dispatches an emergency rescue unit to an incident and calculates
    hazard-avoiding route and ETA.
    """
    own_session = False
    if db is None:
        db = SessionLocal()
        own_session = True

    try:
        report = db.query(EmergencyReport).filter(EmergencyReport.id == report_id).first()
        if not report:
            raise ValueError(f"Report #{report_id} not found")

        resource = db.query(RescueResource).filter(RescueResource.id == resource_id).first()
        if not resource:
            raise ValueError(f"Resource #{resource_id} not found")

        # Update resource status
        resource.status = "Dispatched"
        resource.current_incident_id = report.id
        resource.updated_at = datetime.utcnow()

        # Update report status
        report.assigned_resource_id = resource.id
        report.status = "Dispatched"
        report.updated_at = datetime.utcnow()

        # Calculate live route avoiding hazard corridors
        hazards = db.query(HazardZone).filter(HazardZone.is_active == 1).all()
        route_result = route_agent.run({
            "latitude": report.latitude,
            "longitude": report.longitude,
            "recommended_resource": {
                "name": resource.name,
                "resource_type": resource.resource_type,
                "base_station": resource.base_station,
                "coordinates": {"lat": resource.latitude, "lon": resource.longitude}
            },
            "hazards": hazards
        })
        route_info = route_result.get("output", {})
        report.route_info = json.dumps(route_info) if isinstance(route_info, dict) else route_info
        report.analysis_notes = (report.analysis_notes or "") + f"\n[Dispatch Action]: Unit '{resource.name}' deployed at {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC."

        db.commit()
        db.refresh(report)
        db.refresh(resource)

        try:
            log_resource_dispatch(
                resource_name=resource.name,
                resource_type=resource.resource_type,
                report_id=report.id,
                incident_id=report.incident_id or f"INC{report.id:05d}",
                location_str=f"({report.latitude:.4f}, {report.longitude:.4f})"
            )
        except Exception as e:
            pass

        return {
            "status": "success",
            "message": f"Unit {resource.name} dispatched to incident {report.incident_id}",
            "report_id": report.id,
            "resource_id": resource.id,
            "resource_name": resource.name,
            "report": report,
            "resource": resource,
            "eta_minutes": route_info.get("eta_minutes"),
            "distance_km": route_info.get("distance_km")
        }
    finally:
        if own_session:
            db.close()


def get_system_summary_stats(db: Optional[Session] = None) -> Dict[str, Any]:
    """Returns summary statistics for reports, fleet, and triage categories."""
    own_session = False
    if db is None:
        db = SessionLocal()
        own_session = True

    try:
        all_reps = db.query(EmergencyReport).all()
        total_reports = len(all_reps)
        pending = sum(1 for r in all_reps if r.status == "Pending")
        dispatched = sum(1 for r in all_reps if r.status == "Dispatched")
        resolved = sum(1 for r in all_reps if r.status == "Resolved")
        critical_p1 = sum(1 for r in all_reps if "P1" in (r.priority or ""))
        fakes = sum(1 for r in all_reps if r.is_fake)

        all_res = db.query(RescueResource).all()
        total_fleet = len(all_res)
        available_fleet = sum(1 for r in all_res if r.status == "Available")

        return {
            "total_reports": total_reports,
            "pending_reports": pending,
            "dispatched_reports": dispatched,
            "resolved_reports": resolved,
            "critical_p1_reports": critical_p1,
            "fake_hoax_reports": fakes,
            "total_fleet": total_fleet,
            "available_fleet": available_fleet
        }
    finally:
        if own_session:
            db.close()
