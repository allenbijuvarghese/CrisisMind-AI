import random
from datetime import datetime
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.report import EmergencyReport
from app.models.resource import RescueResource, HazardZone
from app.schemas.report import ReportCreate
from app.routes.reports import create_report
from app.services.seed_data import seed_database_defaults

router = APIRouter(prefix="/api/simulation", tags=["Disaster Simulation"])

SIMULATION_PRESETS = [
    {
        "disaster_type": "Flood",
        "description": "Severe river breach into residential colony. Water level 6 feet. 8 elderly people stranded on rooftop, urgent rescue boat needed!",
        "latitude": 10.1150,
        "longitude": 76.3550
    },
    {
        "disaster_type": "Landslide",
        "description": "Catastrophic hill slope landslide and debris torrent! Two houses crushed by boulders, 5 people trapped under rubble, immediate search and rescue team required!",
        "latitude": 11.5350,
        "longitude": 76.1820
    },
    {
        "disaster_type": "Flood",
        "description": "Lowland settlement fully submerged under 5 feet of rising water. Pregnant woman and elderly family marooned, urgent rescue boat dispatch requested.",
        "latitude": 9.4950,
        "longitude": 76.4050
    },
    {
        "disaster_type": "Industrial Hazard",
        "description": "Severe toxic gas leak odor detected in industrial zone. Multiple residents experiencing acute respiratory distress and eye irritation.",
        "latitude": 10.0820,
        "longitude": 76.3050
    },
    {
        "disaster_type": "Landslide",
        "description": "Massive rockfall and earth slip on highway corridor. Vehicle crushed under debris, road completely blocked, 3 passengers injured requiring medical extraction.",
        "latitude": 10.0900,
        "longitude": 77.0650
    },
    {
        "disaster_type": "Medical",
        "description": "Severe highway collision between passenger bus and transport truck, 12 passengers trapped with major trauma injuries.",
        "latitude": 10.0510,
        "longitude": 76.3220
    }
]

@router.post("/trigger", summary="Trigger a simulated emergency incident")
def trigger_simulation(preset_index: int = -1, db: Session = Depends(get_db)):
    """Triggers an automated simulated disaster scenario to demonstrate live multi-agent triage."""
    seed_database_defaults(db)

    if 0 <= preset_index < len(SIMULATION_PRESETS):
        scenario = SIMULATION_PRESETS[preset_index]
    else:
        scenario = random.choice(SIMULATION_PRESETS)

    # Slight coordinate jitter for realistic distinct reports
    jitter_lat = scenario["latitude"] + random.uniform(-0.008, 0.008)
    jitter_lon = scenario["longitude"] + random.uniform(-0.008, 0.008)

    rep_in = ReportCreate(
        description=scenario["description"],
        disaster_type=scenario["disaster_type"],
        latitude=round(jitter_lat, 5),
        longitude=round(jitter_lon, 5)
    )

    created = create_report(report_in=rep_in, db=db)
    return {
        "scenario": scenario["disaster_type"],
        "message": f"Simulated {scenario['disaster_type']} incident generated and processed by Multi-Agent AI system.",
        "report_id": created.id,
        "severity": created.severity,
        "priority": created.priority,
        "status": created.status
    }

@router.post("/reset-fleet", summary="Reset resource fleet and seed demo hazards")
def reset_fleet(db: Session = Depends(get_db)):
    """Resets resource fleet availability and re-seeds baseline data."""
    # Set all dispatched resources back to Available
    resources = db.query(RescueResource).all()
    for r in resources:
        r.status = "Available"
        r.current_incident_id = None
    seed_database_defaults(db)
    db.commit()
    return {"message": "Resource fleet and hazard zones reset to active operational baseline."}
