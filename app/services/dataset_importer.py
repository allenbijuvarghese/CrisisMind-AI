import os
import csv
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
from sqlalchemy import text

from app.models.resource import RescueResource, HazardZone

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))

def ensure_columns_exist(db: Session):
    """Ensures compatible_disaster_types column exists in rescue_resources."""
    try:
        result = db.execute(text("PRAGMA table_info(rescue_resources);")).fetchall()
        cols = [r[1] for r in result]
        if "compatible_disaster_types" not in cols:
            db.execute(text("ALTER TABLE rescue_resources ADD COLUMN compatible_disaster_types VARCHAR(255);"))
            db.commit()
    except Exception as e:
        print(f"[Dataset Importer] Schema check notice: {e}")

def get_csv_path(filename: str) -> str:
    return os.path.join(DATA_DIR, filename)

def load_csv_records(filename: str) -> List[Dict[str, Any]]:
    path = get_csv_path(filename)
    if not os.path.exists(path):
        return []
    with open(path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)

def get_dataset_summary() -> Dict[str, Any]:
    """Returns metadata and statistics on the datasets in data/ folder."""
    files = [
        "resources.csv",
        "hazard_zones.csv",
        "incidents.csv",
        "sample_allocations.csv",
        "allocation_results.csv",
        "disaster_reports_dataset.csv",
        "kaggle_disaster_tweets.csv"
    ]
    summary = {}
    for fname in files:
        path = get_csv_path(fname)
        if os.path.exists(path):
            with open(path, mode="r", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, [])
                rows = list(reader)
                summary[fname] = {
                    "exists": True,
                    "total_records": len(rows),
                    "columns": header,
                    "file_size_bytes": os.path.getsize(path)
                }
        else:
            summary[fname] = {"exists": False, "total_records": 0}
    return summary

def import_fleet_resources(db: Session, force: bool = False) -> int:
    """
    Imports all 500 emergency resources from data/resources.csv into RescueResource table.
    """
    ensure_columns_exist(db)
    records = load_csv_records("resources.csv")
    if not records:
        return 0

    existing_count = db.query(RescueResource).count()
    if existing_count > 50 and not force:
        return existing_count

    if force:
        db.query(RescueResource).delete()
        db.commit()

    existing_names = set(r[0] for r in db.query(RescueResource.name).all())
    added = 0

    for r in records:
        name = r.get("resource_name", "").strip()
        if not name or name in existing_names:
            continue

        rtype = r.get("resource_type", "Ambulance").strip()
        lat = float(r.get("latitude", 10.0))
        lon = float(r.get("longitude", 76.3))
        town = r.get("district_or_town", "Kerala").strip()
        compat = r.get("compatible_disaster_types", "").strip()
        capacity = int(float(r.get("capacity_units", 4)))
        avail = int(float(r.get("available_units", 1)))
        status = "Available" if avail > 0 else "Dispatched"

        res = RescueResource(
            name=name,
            resource_type=rtype,
            latitude=lat,
            longitude=lon,
            base_station=town,
            status=status,
            capacity=capacity,
            contact_phone=f"+91-484-2{added%9000+1000}",
            compatible_disaster_types=compat
        )
        db.add(res)
        existing_names.add(name)
        added += 1

    db.commit()
    return added

def import_hazard_zones(db: Session, force: bool = False) -> int:
    """
    Imports all 250 hazard zones from data/hazard_zones.csv into HazardZone table.
    """
    records = load_csv_records("hazard_zones.csv")
    if not records:
        return 0

    existing_count = db.query(HazardZone).count()
    if existing_count > 20 and not force:
        return existing_count

    if force:
        db.query(HazardZone).delete()
        db.commit()

    existing_names = set(r[0] for r in db.query(HazardZone.name).all())
    added = 0

    risk_radius_map = {
        "Very High": 1200.0,
        "High": 850.0,
        "Medium": 500.0,
        "Low": 350.0
    }

    for r in records:
        zid = r.get("zone_id", "").strip()
        htype = r.get("hazard_type", "Flood").strip()
        town = r.get("district_or_town", "Kerala").strip()
        risk = r.get("demo_risk_level", "High").strip()
        lat = float(r.get("latitude", 10.0))
        lon = float(r.get("longitude", 76.3))

        name = f"{htype} Zone - {town} ({zid})"
        if name in existing_names:
            continue

        radius = risk_radius_map.get(risk, 600.0)
        desc = f"Active {htype} threat corridor recorded in {town}. Risk Level: {risk}. {r.get('data_status', '')}"

        haz = HazardZone(
            name=name,
            hazard_type=htype,
            latitude=lat,
            longitude=lon,
            radius_meters=radius,
            risk_level=risk,
            description=desc,
            is_active=1
        )
        db.add(haz)
        existing_names.add(name)
        added += 1

    db.commit()
    return added

def get_sample_incidents(
    limit: int = 15,
    district: Optional[str] = None,
    disaster_type: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Retrieves formatted incidents from data/incidents.csv."""
    records = load_csv_records("incidents.csv")
    filtered = []
    for r in records:
        if district and isinstance(district, str) and r.get("district_or_town", "").lower() != district.lower():
            continue
        if disaster_type and isinstance(disaster_type, str) and r.get("disaster_type", "").lower() != disaster_type.lower():
            continue
        filtered.append({
            "incident_id": r.get("incident_id"),
            "disaster_type": r.get("disaster_type"),
            "description": r.get("description"),
            "district_or_town": r.get("district_or_town"),
            "latitude": float(r.get("latitude", 0.0)),
            "longitude": float(r.get("longitude", 0.0)),
            "severity": r.get("severity"),
            "priority_score": int(r.get("priority_score", 3)),
            "status": r.get("status")
        })
        if len(filtered) >= limit:
            break
    return filtered
